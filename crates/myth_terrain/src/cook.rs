//! Offline import, construction, complete validation, and native publication.
//!
//! Runtime streaming belongs to the asset layer. This module deliberately loads
//! complete datasets for offline validation; it is not a runtime residency API.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    BuildInfo, COVR, Compression, ContainerIndex, ContainerLocation, Coverage, CoveragePage, Error,
    FourCc, HGHT, HeightPage, Layer, MAX_PAYLOAD_BYTES, MAX_ROOT_BYTES, PageCoord, PageInput,
    PageKey, PageMetadata, PagePayload, Profile, RequiredPayload, Result, Root, WGHT, WeightPage,
    decode_page, encode_container, encode_page_payload, sha256, sha256_hex,
};

const IMPORT_SAMPLE_LIMIT: usize = 16 * 1024 * 1024;
const OFFLINE_PAGE_LIMIT: usize = 65_536;
const OFFLINE_DECODED_BUDGET: usize = 512 * 1024 * 1024;

fn charge_decoded(total: &mut usize, bytes: usize) -> Result<()> {
    *total = total
        .checked_add(bytes)
        .filter(|v| *v <= OFFLINE_DECODED_BUDGET)
        .ok_or_else(|| Error::BudgetExceeded("offline decoded pages exceed 512 MiB".into()))?;
    Ok(())
}

fn payload_memory(payload: &PagePayload) -> usize {
    match payload {
        PagePayload::Height(p) => p.ticks.len() * size_of::<i64>(),
        PagePayload::Coverage(p) => p.cells.len() * size_of::<Coverage>(),
        PagePayload::Weight(p) => p.palette.len() * size_of::<u32>() + p.weights.len(),
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidAsset(message.into())
}

fn io_error(error: std::io::Error) -> Error {
    Error::Io(error)
}

fn io_at(operation: &str, path: &Path, error: &std::io::Error) -> Error {
    Error::Io(std::io::Error::new(
        error.kind(),
        format!("{operation} {}: {error}", path.display()),
    ))
}

/// Documented exchange input: row-major meter heights, cell coverage, and
/// layer-major byte weights. Geometry and weights have separate resolutions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SampleInput {
    pub tile_cells: u32,
    pub weight_cells: u32,
    pub tile_origin: [i64; 2],
    pub tile_count: [u32; 2],
    pub cell_size_m: [f64; 2],
    pub height_quantum_m: f64,
    pub heights_m: Vec<f64>,
    #[serde(default)]
    pub coverage: Vec<u8>,
    #[serde(default)]
    pub layers: Vec<Layer>,
    #[serde(default)]
    pub weights: Vec<u8>,
    #[serde(default)]
    pub dataset_id: Option<String>,
    #[serde(default)]
    pub grid_id: Option<String>,
    #[serde(default = "default_region_lod")]
    pub region_lod: u32,
}

fn default_region_lod() -> u32 {
    1
}

/// Complete offline snapshot, including the exact bytes used for source hashes.
#[derive(Debug, Clone)]
pub struct Dataset {
    pub root: Root,
    pub root_bytes: Vec<u8>,
    pub pages: BTreeMap<PageKey, PageInput>,
    published_seal: Option<[u8; 32]>,
    // Private proof for exactly these geometry inputs/outputs. Public edits
    // invalidate it by hash; content references and publication URIs are not
    // geometric dependencies and retain their own validation gates.
    derived_seal: Option<[u8; 32]>,
}

// A Dataset is editable, but source proof is only valid for the exact snapshot
// read from authenticated container indices or successfully published here.
// Keeping this seal private prevents a mutable in-memory edit from retaining
// an old source_root_sha256 while being reported as the old published source.
fn snapshot_seal(dataset: &Dataset) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(sha256(&dataset.root_bytes));
    hash.update(sha256(&dataset.root.to_json()?));
    for (key, page) in &dataset.pages {
        hash.update(key.kind.0);
        hash.update(key.coord.lod.to_le_bytes());
        hash.update(key.coord.x.to_le_bytes());
        hash.update(key.coord.z.to_le_bytes());
        hash.update((page.compression as u32).to_le_bytes());
        hash.update(page.metadata.min_height_tick.to_le_bytes());
        hash.update(page.metadata.max_height_tick.to_le_bytes());
        hash.update(page.metadata.height_error_m.to_le_bytes());
        hash.update(page.metadata.coverage_error_m.to_le_bytes());
        hash.update(sha256(&encode_page_payload(
            &dataset.root,
            *key,
            &page.payload,
        )?));
    }
    Ok(hash.finalize().into())
}

fn verify_published_source(source: &Dataset) -> Result<()> {
    if source.root_bytes.is_empty() || source.published_seal != Some(snapshot_seal(source)?) {
        return Err(invalid(
            "source snapshot digest no longer matches a published snapshot; publish edits first",
        ));
    }
    Ok(())
}

fn geometry_seal(dataset: &Dataset) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&(
        &dataset.root.profile,
        &dataset.root.grid,
        &dataset.root.base_tile_bounds,
        &dataset.root.layers,
    ))?);
    for (key, page) in &dataset.pages {
        hash.update(key.kind.0);
        hash.update(key.coord.lod.to_le_bytes());
        hash.update(key.coord.x.to_le_bytes());
        hash.update(key.coord.z.to_le_bytes());
        hash.update((page.compression as u32).to_le_bytes());
        hash.update(page.metadata.min_height_tick.to_le_bytes());
        hash.update(page.metadata.max_height_tick.to_le_bytes());
        hash.update(page.metadata.height_error_m.to_le_bytes());
        hash.update(page.metadata.coverage_error_m.to_le_bytes());
        hash.update(sha256(&encode_page_payload(
            &dataset.root,
            *key,
            &page.payload,
        )?));
    }
    Ok(hash.finalize().into())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CookRecipe {
    pub max_lod: u32,
    /// "raw" or "zstd"; compression implementation is fixed in Cargo.lock.
    pub compression: String,
    pub zstd_level: i32,
    pub algorithm: String,
}

impl Default for CookRecipe {
    fn default() -> Self {
        Self {
            max_lod: 2,
            compression: "zstd".into(),
            zstd_level: 3,
            algorithm: "nested-triangles-v1;coverage-aabb-upward-v1;zstd-0.13.3".into(),
        }
    }
}

impl CookRecipe {
    fn compression_value(&self) -> Result<Compression> {
        if self.max_lod > 30 || self.algorithm != Self::default().algorithm {
            return Err(invalid("unsupported cook recipe or LOD"));
        }
        match self.compression.as_str() {
            "raw" => Ok(Compression::Raw),
            "zstd" if (-7..=22).contains(&self.zstd_level) => Ok(Compression::Zstd),
            _ => Err(invalid("unsupported compression or ZSTD level")),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidationReport {
    pub page_coordinates: usize,
    pub payloads: usize,
    pub lod_count: u32,
    pub source_correspondence_verified: bool,
}

fn new_uuid() -> String {
    uuid::Uuid::new_v4().to_string()
}

fn key(kind: FourCc, coord: PageCoord) -> PageKey {
    PageKey { kind, coord }
}

fn coordinates(root: &Root) -> Result<Vec<PageCoord>> {
    let b = &root.base_tile_bounds;
    let mut result = Vec::new();
    for lod in 0..=root.grid.max_lod {
        let step = 1i64 << lod;
        let min_x = b.min_x.div_euclid(step);
        let min_z = b.min_z.div_euclid(step);
        let max_x = (b.max_x_exclusive - 1).div_euclid(step);
        let max_z = (b.max_z_exclusive - 1).div_euclid(step);
        let count = (i128::from(max_x) - i128::from(min_x) + 1)
            * (i128::from(max_z) - i128::from(min_z) + 1);
        if count > OFFLINE_PAGE_LIMIT as i128
            || result.len() as i128 + count > OFFLINE_PAGE_LIMIT as i128
        {
            return Err(invalid("offline tool page budget exceeded"));
        }
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                result.push(PageCoord { lod, x, z });
            }
        }
    }
    Ok(result)
}

fn bounded_size(width: usize, height: usize, planes: usize) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(planes))
        .filter(|v| *v <= IMPORT_SAMPLE_LIMIT)
        .ok_or_else(|| invalid("offline sample budget exceeded"))
}

/// Import actual sampled heights. Quantization is explicit and ties-to-even;
/// optional coverage defaults to SOLID, optional weights require one layer.
pub fn import_samples(input: &SampleInput) -> Result<Dataset> {
    let n = input.tile_cells as usize;
    let w = input.weight_cells as usize;
    if !(32..=1024).contains(&n)
        || !n.is_power_of_two()
        || !(1..=2048).contains(&w)
        || !w.is_power_of_two()
        || input.tile_count.contains(&0)
        || input.region_lod > 10
        || !input.height_quantum_m.is_finite()
        || input.height_quantum_m <= 0.0
        || input
            .cell_size_m
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(invalid("invalid sample import grid"));
    }
    let nx = (input.tile_count[0] as usize)
        .checked_mul(n)
        .ok_or_else(|| invalid("width overflow"))?;
    let nz = (input.tile_count[1] as usize)
        .checked_mul(n)
        .ok_or_else(|| invalid("depth overflow"))?;
    let wx = (input.tile_count[0] as usize)
        .checked_mul(w)
        .ok_or_else(|| invalid("weight width overflow"))?;
    let wz = (input.tile_count[1] as usize)
        .checked_mul(w)
        .ok_or_else(|| invalid("weight depth overflow"))?;
    let height_count = bounded_size(nx + 1, nz + 1, 1)?;
    let cell_count = bounded_size(nx, nz, 1)?;
    if input.heights_m.len() != height_count
        || (!input.coverage.is_empty() && input.coverage.len() != cell_count)
        || input.coverage.iter().any(|v| *v > 2)
    {
        return Err(invalid(
            "input sample/coverage dimensions or values are invalid",
        ));
    }
    let mut layers = input.layers.clone();
    if layers.is_empty() {
        layers.push(
            serde_json::from_value(serde_json::json!({
                "id": 1, "name": "ground", "material_slot": "ground", "uv_period_m": [4.0, 4.0]
            }))
            .map_err(|e| invalid(e.to_string()))?,
        );
    }
    let weight_count = bounded_size(wx + 1, wz + 1, layers.len())?;
    if (input.weights.is_empty() && layers.len() != 1)
        || (!input.weights.is_empty() && input.weights.len() != weight_count)
    {
        return Err(invalid(
            "explicit layer-major weights required for multiple layers",
        ));
    }
    // The authoring planes follow input.layers, while both canonical root
    // layers and WGHT palettes are ordered by stable ID. Preserve that mapping
    // explicitly; sorting only the metadata would silently exchange materials.
    let mut source_layer_order: Vec<_> = (0..layers.len()).collect();
    source_layer_order.sort_by_key(|&index| layers[index].id);
    layers = source_layer_order
        .iter()
        .map(|&index| layers[index].clone())
        .collect();
    let max_x = input.tile_origin[0]
        .checked_add(i64::from(input.tile_count[0]))
        .ok_or_else(|| invalid("tile X overflow"))?;
    let max_z = input.tile_origin[1]
        .checked_add(i64::from(input.tile_count[1]))
        .ok_or_else(|| invalid("tile Z overflow"))?;
    let region_size = 1i64 << input.region_lod;
    let placeholder = serde_json::json!({"uri":"pending.myth-terrain-region", "byte_length":"48", "index_byte_length":"48", "index_sha256":"0".repeat(64)});
    let mut regions = Vec::new();
    for z in input.tile_origin[1].div_euclid(region_size)..=(max_z - 1).div_euclid(region_size) {
        for x in input.tile_origin[0].div_euclid(region_size)..=(max_x - 1).div_euclid(region_size)
        {
            regions.push(
                serde_json::json!({"x":x.to_string(),"z":z.to_string(),"container":placeholder}),
            );
        }
    }
    let root_value = serde_json::json!({
        "format":"myth-terrain", "version":{"major":0,"minor":1}, "profile":"source",
        "dataset_id":input.dataset_id.clone().unwrap_or_else(new_uuid),
        "revision_id":new_uuid(), "grid_id":input.grid_id.clone().unwrap_or_else(new_uuid),
        "grid":{"tile_cells":input.tile_cells,"weight_cells":input.weight_cells,"cell_size_m":input.cell_size_m,
            "height_quantum_m":input.height_quantum_m,"region_lod":input.region_lod,"max_lod":0},
        "base_tile_bounds":{"min_x":input.tile_origin[0].to_string(),"min_z":input.tile_origin[1].to_string(),
            "max_x_exclusive":max_x.to_string(),"max_z_exclusive":max_z.to_string()},
        "layers":layers,"regions":regions,"overview":null,"build":null,
        "required_payloads":[{"kind":"COVR","payload_schema":1,"compression":0},
            {"kind":"HGHT","payload_schema":1,"compression":0},{"kind":"WGHT","payload_schema":1,"compression":0}],
        "content_refs":[],"extensions":{}
    });
    let root =
        Root::from_json(&serde_json::to_vec(&root_value).map_err(|e| invalid(e.to_string()))?)?;
    let mut ticks = Vec::with_capacity(height_count);
    for &height in &input.heights_m {
        let tick = (height / input.height_quantum_m).round_ties_even();
        if !height.is_finite() || !tick.is_finite() || tick.abs() > (1u64 << 50) as f64 {
            return Err(invalid(
                "height cannot be represented in the quantized domain",
            ));
        }
        ticks.push(tick as i64);
    }
    let mut pages = BTreeMap::new();
    for coord in coordinates(&root)? {
        let tx = (coord.x - input.tile_origin[0]) as usize;
        let tz = (coord.z - input.tile_origin[1]) as usize;
        let mut page_ticks = Vec::with_capacity((n + 1) * (n + 1));
        let mut cells = Vec::with_capacity(n * n);
        let mut weights = Vec::with_capacity(layers.len() * (w + 1) * (w + 1));
        for j in 0..=n {
            let start = (tz * n + j) * (nx + 1) + tx * n;
            page_ticks.extend_from_slice(&ticks[start..=start + n]);
        }
        for j in 0..n {
            for i in 0..n {
                cells.push(
                    match input
                        .coverage
                        .get((tz * n + j) * nx + tx * n + i)
                        .copied()
                        .unwrap_or(0)
                    {
                        0 => Coverage::Solid,
                        1 => Coverage::Hole,
                        2 => Coverage::Outside,
                        _ => unreachable!(),
                    },
                );
            }
        }
        for &source_layer in &source_layer_order {
            for j in 0..=w {
                for i in 0..=w {
                    weights.push(
                        input
                            .weights
                            .get(
                                source_layer * (wx + 1) * (wz + 1)
                                    + (tz * w + j) * (wx + 1)
                                    + tx * w
                                    + i,
                            )
                            .copied()
                            .unwrap_or(255),
                    );
                }
            }
        }
        let min = *page_ticks
            .iter()
            .min()
            .ok_or_else(|| invalid("empty height page"))?;
        let max = *page_ticks
            .iter()
            .max()
            .ok_or_else(|| invalid("empty height page"))?;
        insert_page(
            &mut pages,
            coord,
            PagePayload::Height(HeightPage { ticks: page_ticks }),
            PageMetadata {
                min_height_tick: min,
                max_height_tick: max,
                height_error_m: 0.0,
                coverage_error_m: 0.0,
            },
            Compression::Raw,
        );
        insert_page(
            &mut pages,
            coord,
            PagePayload::Coverage(CoveragePage { cells }),
            zero_metadata(),
            Compression::Raw,
        );
        insert_page(
            &mut pages,
            coord,
            PagePayload::Weight(WeightPage {
                palette: layers.iter().map(|l| l.id).collect(),
                weights,
            }),
            zero_metadata(),
            Compression::Raw,
        );
    }
    let mut dataset = Dataset {
        root,
        root_bytes: Vec::new(),
        pages,
        published_seal: None,
        derived_seal: None,
    };
    validate_dataset(&dataset, None)?;
    dataset.derived_seal = Some(geometry_seal(&dataset)?);
    Ok(dataset)
}

fn zero_metadata() -> PageMetadata {
    PageMetadata {
        min_height_tick: 0,
        max_height_tick: 0,
        height_error_m: 0.0,
        coverage_error_m: 0.0,
    }
}

fn insert_page(
    pages: &mut BTreeMap<PageKey, PageInput>,
    coord: PageCoord,
    payload: PagePayload,
    metadata: PageMetadata,
    compression: Compression,
) {
    let kind = match payload {
        PagePayload::Height(_) => HGHT,
        PagePayload::Coverage(_) => COVR,
        PagePayload::Weight(_) => WGHT,
    };
    let key = key(kind, coord);
    pages.insert(
        key,
        PageInput {
            key,
            payload,
            metadata,
            compression,
        },
    );
}

/// Export the single authoritative global sample arrays. Shared tile borders
/// are read through one canonical owner; validation rejects disagreeing copies.
pub fn export_samples(dataset: &Dataset) -> Result<SampleInput> {
    validate_dataset(dataset, None)?;
    if dataset.root.profile != Profile::Source {
        return Err(invalid(
            "editing requires a source snapshot, not a cooked terrain",
        ));
    }
    let base = Base::new(dataset)?;
    let root = &dataset.root;
    let bounds = root.base_tile_bounds;
    let tile_count = [
        u32::try_from(bounds.max_x_exclusive - bounds.min_x)
            .map_err(|_| invalid("source width"))?,
        u32::try_from(bounds.max_z_exclusive - bounds.min_z)
            .map_err(|_| invalid("source depth"))?,
    ];
    bounded_size(
        (base.max[0] - base.min[0]) as usize + 1,
        (base.max[1] - base.min[1]) as usize + 1,
        1,
    )?;
    let mut heights_m = Vec::new();
    let mut coverage = Vec::new();
    for z in base.min[1]..=base.max[1] {
        for x in base.min[0]..=base.max[0] {
            heights_m.push(base.height(x, z)? as f64 * root.grid.height_quantum_m);
        }
    }
    for z in base.min[1]..base.max[1] {
        for x in base.min[0]..base.max[0] {
            coverage.push(match base.coverage(x, z)? {
                Coverage::Solid => 0,
                Coverage::Hole => 1,
                Coverage::Outside => 2,
                Coverage::Mixed => return Err(invalid("source contains mixed coverage")),
            });
        }
    }
    let samples = bounded_size(
        (base.weight_max[0] - base.weight_min[0]) as usize + 1,
        (base.weight_max[1] - base.weight_min[1]) as usize + 1,
        1,
    )?;
    bounded_size(samples, 1, root.layers.len())?;
    let mut weights = vec![0; samples * root.layers.len()];
    let mut index = 0;
    for z in base.weight_min[1]..=base.weight_max[1] {
        for x in base.weight_min[0]..=base.weight_max[0] {
            let values = base.weight(x, z)?;
            for (layer, info) in root.layers.iter().enumerate() {
                weights[layer * samples + index] = values.get(&info.id).copied().unwrap_or(0);
            }
            index += 1;
        }
    }
    Ok(SampleInput {
        tile_cells: root.grid.tile_cells,
        weight_cells: root.grid.weight_cells,
        tile_origin: [bounds.min_x, bounds.min_z],
        tile_count,
        cell_size_m: root.grid.cell_size_m,
        height_quantum_m: root.grid.height_quantum_m,
        heights_m,
        coverage,
        layers: root.layers.clone(),
        weights,
        dataset_id: Some(root.dataset_id.clone()),
        grid_id: Some(root.grid_id.clone()),
        region_lod: root.grid.region_lod,
    })
}

struct Base<'a> {
    dataset: &'a Dataset,
    n: i64,
    w: i64,
    min: [i64; 2],
    max: [i64; 2],
    weight_min: [i64; 2],
    weight_max: [i64; 2],
}

impl<'a> Base<'a> {
    fn new(dataset: &'a Dataset) -> Result<Self> {
        let b = &dataset.root.base_tile_bounds;
        let n = i64::from(dataset.root.grid.tile_cells);
        let w = i64::from(dataset.root.grid.weight_cells);
        let mul = |a: i64, b: i64| {
            a.checked_mul(b)
                .ok_or_else(|| invalid("global grid overflow"))
        };
        Ok(Self {
            dataset,
            n,
            w,
            min: [mul(b.min_x, n)?, mul(b.min_z, n)?],
            max: [mul(b.max_x_exclusive, n)?, mul(b.max_z_exclusive, n)?],
            weight_min: [mul(b.min_x, w)?, mul(b.min_z, w)?],
            weight_max: [mul(b.max_x_exclusive, w)?, mul(b.max_z_exclusive, w)?],
        })
    }

    fn sample_address(&self, x: i64, z: i64, weight: bool) -> (PageCoord, usize) {
        let (n, min, max) = if weight {
            (self.w, self.weight_min, self.weight_max)
        } else {
            (self.n, self.min, self.max)
        };
        let x = x.clamp(min[0], max[0]);
        let z = z.clamp(min[1], max[1]);
        let tx = x.div_euclid(n).min(max[0].div_euclid(n) - 1);
        let tz = z.div_euclid(n).min(max[1].div_euclid(n) - 1);
        (
            PageCoord {
                lod: 0,
                x: tx,
                z: tz,
            },
            ((z - tz * n) * (n + 1) + (x - tx * n)) as usize,
        )
    }

    fn height(&self, x: i64, z: i64) -> Result<i64> {
        let (coord, index) = self.sample_address(x, z, false);
        match &self
            .dataset
            .pages
            .get(&key(HGHT, coord))
            .ok_or_else(|| invalid("missing base height"))?
            .payload
        {
            PagePayload::Height(page) => page
                .ticks
                .get(index)
                .copied()
                .ok_or_else(|| invalid("short base height")),
            _ => Err(invalid("wrong height payload")),
        }
    }

    fn weight(&self, x: i64, z: i64) -> Result<BTreeMap<u32, u8>> {
        let (coord, index) = self.sample_address(x, z, true);
        let samples = ((self.w + 1) * (self.w + 1)) as usize;
        match &self
            .dataset
            .pages
            .get(&key(WGHT, coord))
            .ok_or_else(|| invalid("missing base weights"))?
            .payload
        {
            PagePayload::Weight(page) => {
                let mut values = BTreeMap::new();
                for (layer, id) in page.palette.iter().enumerate() {
                    let value = *page
                        .weights
                        .get(layer * samples + index)
                        .ok_or_else(|| invalid("short weight page"))?;
                    if value != 0 {
                        values.insert(*id, value);
                    }
                }
                Ok(values)
            }
            _ => Err(invalid("wrong weights payload")),
        }
    }

    fn coverage(&self, x: i64, z: i64) -> Result<Coverage> {
        if x < self.min[0] || x >= self.max[0] || z < self.min[1] || z >= self.max[1] {
            return Ok(Coverage::Outside);
        }
        let coord = PageCoord {
            lod: 0,
            x: x.div_euclid(self.n),
            z: z.div_euclid(self.n),
        };
        let index = (z.rem_euclid(self.n) * self.n + x.rem_euclid(self.n)) as usize;
        match &self
            .dataset
            .pages
            .get(&key(COVR, coord))
            .ok_or_else(|| invalid("missing base coverage"))?
            .payload
        {
            PagePayload::Coverage(page) => page
                .cells
                .get(index)
                .copied()
                .ok_or_else(|| invalid("short coverage page")),
            _ => Err(invalid("wrong coverage payload")),
        }
    }

    fn aggregate_coverage(&self, x: i64, z: i64, step: i64) -> Result<(Coverage, f64)> {
        let x1 = x
            .checked_add(step)
            .ok_or_else(|| invalid("coverage overflow"))?;
        let z1 = z
            .checked_add(step)
            .ok_or_else(|| invalid("coverage overflow"))?;
        let mut category =
            if x < self.min[0] || z < self.min[1] || x1 > self.max[0] || z1 > self.max[1] {
                Some(Coverage::Outside)
            } else {
                None
            };
        let mut solid_bounds: Option<([i64; 3], [i64; 3])> = None;
        for bz in z.max(self.min[1])..z1.min(self.max[1]) {
            for bx in x.max(self.min[0])..x1.min(self.max[0]) {
                let cell = self.coverage(bx, bz)?;
                category = Some(match category {
                    None => cell,
                    Some(previous) if previous == cell && cell != Coverage::Mixed => cell,
                    _ => Coverage::Mixed,
                });
                if cell == Coverage::Solid {
                    for (vx, vz) in [(bx, bz), (bx + 1, bz), (bx, bz + 1), (bx + 1, bz + 1)] {
                        let p = [vx, self.height(vx, vz)?, vz];
                        if let Some((lo, hi)) = &mut solid_bounds {
                            for axis in 0..3 {
                                lo[axis] = lo[axis].min(p[axis]);
                                hi[axis] = hi[axis].max(p[axis]);
                            }
                        } else {
                            solid_bounds = Some((p, p));
                        }
                    }
                }
            }
        }
        let coverage = category.unwrap_or(Coverage::Outside);
        let error = match (coverage, solid_bounds) {
            (Coverage::Mixed, Some((lo, hi))) => {
                let g = &self.dataset.root.grid;
                let scales = [g.cell_size_m[0], g.height_quantum_m, g.cell_size_m[1]];
                let mut extents = [0.0; 3];
                for axis in 0..3 {
                    let ticks = hi[axis] - lo[axis];
                    if ticks != 0 {
                        extents[axis] = ((ticks as f64).next_up() * scales[axis]).next_up();
                    }
                }
                // Normalize before squaring to avoid overflow. Round every
                // positive operation upward, not just the final square root.
                let scale = extents.into_iter().fold(0.0, f64::max);
                if scale == 0.0 {
                    0.0
                } else {
                    let mut squares = 0.0;
                    for extent in extents {
                        if extent != 0.0 {
                            let ratio = (extent / scale).next_up();
                            squares = (squares + (ratio * ratio).next_up()).next_up();
                        }
                    }
                    (squares.sqrt().next_up() * scale).next_up()
                }
            }
            _ => 0.0,
        };
        if !error.is_finite() {
            return Err(invalid("nonfinite coverage error"));
        }
        Ok((coverage, error))
    }
}

/// Build the prescribed nested pyramid from a validated, published source.
pub fn cook(source: &Dataset, recipe: &CookRecipe) -> Result<Dataset> {
    cook_internal(source, recipe, None).map(|(dataset, _)| dataset)
}

#[derive(Debug, Clone, Default)]
pub struct CookWork {
    pub rebuilt: Vec<PageCoord>,
    pub reused: Vec<PageCoord>,
}

/// Authenticate previous snapshots and compare real source payloads. Dirty
/// source tiles propagate through closed shared edges to every ancestor LOD;
/// unaffected pages skip derivation, reduction and geometric-error scans.
pub fn cook_incremental(
    source: &Dataset,
    recipe: &CookRecipe,
    previous_source: &Dataset,
    previous: &Dataset,
) -> Result<(Dataset, CookWork)> {
    validate_dataset(source, None)?;
    verify_published_source(source)?;
    let mut expected_grid = source.root.grid.clone();
    expected_grid.max_lod = recipe.max_lod;
    let recipe_hash = sha256_hex(&serde_json::to_vec(recipe)?);
    let compatible = previous_source.root.profile == Profile::Source
        && previous.root.profile == Profile::Cooked
        && previous_source.root.dataset_id == source.root.dataset_id
        && previous_source.root.grid_id == source.root.grid_id
        && previous_source.root.grid == source.root.grid
        && previous_source.root.layers == source.root.layers
        && previous_source.root.base_tile_bounds == source.root.base_tile_bounds
        && previous.root.dataset_id == source.root.dataset_id
        && previous.root.grid_id == source.root.grid_id
        && previous.root.grid == expected_grid
        && previous.root.layers == source.root.layers
        && previous.root.base_tile_bounds == source.root.base_tile_bounds
        && previous.root.build.as_ref().is_some_and(|build| {
            build.recipe_sha256 == recipe_hash
                && build.source_root_sha256 == sha256_hex(&previous_source.root_bytes)
        });
    if !compatible {
        return cook_internal(source, recipe, None);
    }
    verify_published_source(previous_source)?;
    verify_published_source(previous)?;
    validate_dataset(previous_source, None)?;
    validate_dataset(previous, None)?;
    // A source hash written into metadata is a declaration, not proof that the
    // cached LOD0 really came from it. Compare all actual authoritative payloads.
    // External content may have been attached after cook and is validated by
    // its separate publication gate, so it is not part of this geometry test.
    for (key, page) in &previous_source.pages {
        let cached = previous
            .pages
            .get(key)
            .ok_or_else(|| invalid("incremental cache missing source page"))?;
        let same = match (&page.payload, &cached.payload) {
            (PagePayload::Weight(a), PagePayload::Weight(b)) => {
                equal_weights(a, b, previous_source.root.grid.weight_sample_count())
            }
            (a, b) => a == b,
        };
        if !same {
            return Err(invalid(
                "incremental cache LOD0 differs from authenticated source",
            ));
        }
    }
    let mut affected = BTreeSet::new();
    for (key, page) in &source.pages {
        let changed = previous_source
            .pages
            .get(key)
            .is_none_or(|old| old.payload != page.payload || old.metadata != page.metadata);
        if changed {
            for lod in 0..=recipe.max_lod {
                let span = 1i64 << lod;
                let x = key.coord.x.div_euclid(span);
                let z = key.coord.z.div_euclid(span);
                for dx in 0..=i64::from(key.coord.x.rem_euclid(span) == 0) {
                    for dz in 0..=i64::from(key.coord.z.rem_euclid(span) == 0) {
                        affected.insert(PageCoord {
                            lod,
                            x: x - dx,
                            z: z - dz,
                        });
                    }
                }
            }
        }
    }
    cook_internal(source, recipe, Some((previous, &affected)))
}

fn cook_internal(
    source: &Dataset,
    recipe: &CookRecipe,
    reuse: Option<(&Dataset, &BTreeSet<PageCoord>)>,
) -> Result<(Dataset, CookWork)> {
    validate_dataset(source, None)?;
    if source.root.profile != Profile::Source || source.root_bytes.is_empty() {
        return Err(invalid(
            "cook needs a published source with exact root bytes",
        ));
    }
    verify_published_source(source)?;
    if source.root.content_refs.iter().any(|reference| {
        !((reference.kind == crate::content::CONTENT_REF_KIND
            && reference.version == crate::content::CONTENT_VERSION)
            || (reference.kind == crate::linear_content::LINEAR_CONTENT_REF_KIND
                && reference.version == crate::linear_content::LINEAR_CONTENT_VERSION))
    }) || !source.root.extensions.is_empty()
    {
        return Err(invalid(
            "cooker cannot rewrite unknown external content or extension dependencies",
        ));
    }
    let compression = recipe.compression_value()?;
    let recipe_bytes = serde_json::to_vec(recipe).map_err(|e| invalid(e.to_string()))?;
    let mut root = source.root.clone();
    root.profile = Profile::Cooked;
    root.revision_id = new_uuid();
    root.grid.max_lod = recipe.max_lod;
    root.build = Some(BuildInfo {
        source_root_sha256: sha256_hex(&source.root_bytes),
        cooker: "myth-terrain".into(),
        cooker_version: env!("CARGO_PKG_VERSION").into(),
        recipe_sha256: sha256_hex(&recipe_bytes),
    });
    root.required_payloads = required_payloads(compression)?;
    if recipe.max_lod > root.grid.region_lod {
        root.overview = Some(serde_json::from_value(serde_json::json!({"uri":"pending-overview.myth-terrain-region","byte_length":"48","index_byte_length":"48","index_sha256":"0".repeat(64)})).map_err(|e| invalid(e.to_string()))?);
    }
    let base = Base::new(source)?;
    let mut pages = BTreeMap::new();
    let mut work = CookWork::default();
    let mut decoded_bytes = 0;
    for coord in coordinates(&root)? {
        if let Some((previous, affected)) = reuse
            && !affected.contains(&coord)
        {
            for kind in [HGHT, COVR, WGHT] {
                let page = previous
                    .pages
                    .get(&key(kind, coord))
                    .ok_or_else(|| invalid("incremental cache missing payload"))?;
                charge_decoded(&mut decoded_bytes, payload_memory(&page.payload))?;
                pages.insert(page.key, page.clone());
            }
            work.reused.push(coord);
            continue;
        }
        work.rebuilt.push(coord);
        let (height, coverage, weight, height_meta, coverage_meta) = derive_page(&base, coord)?;
        charge_decoded(
            &mut decoded_bytes,
            height.ticks.len() * 8
                + coverage.cells.len()
                + weight.weights.len()
                + weight.palette.len() * 4,
        )?;
        insert_page(
            &mut pages,
            coord,
            PagePayload::Height(height),
            height_meta,
            compression,
        );
        insert_page(
            &mut pages,
            coord,
            PagePayload::Coverage(coverage),
            coverage_meta,
            compression,
        );
        insert_page(
            &mut pages,
            coord,
            PagePayload::Weight(weight),
            zero_metadata(),
            compression,
        );
    }
    let mut result = Dataset {
        root,
        root_bytes: Vec::new(),
        pages,
        published_seal: None,
        derived_seal: None,
    };
    if reuse.is_some() {
        result.derived_seal = Some(geometry_seal(&result)?);
    }
    validate_dataset(&result, Some(source))?;
    result.derived_seal = Some(geometry_seal(&result)?);
    Ok((result, work))
}

fn required_payloads(compression: Compression) -> Result<Vec<RequiredPayload>> {
    let compression = match compression {
        Compression::Raw => 0,
        Compression::Zstd => 1,
    };
    serde_json::from_value(serde_json::json!([
        {"kind":"COVR","payload_schema":1,"compression":compression},
        {"kind":"HGHT","payload_schema":1,"compression":compression},
        {"kind":"WGHT","payload_schema":1,"compression":compression}
    ]))
    .map_err(|e| invalid(e.to_string()))
}

type DerivedPage = (
    HeightPage,
    CoveragePage,
    WeightPage,
    PageMetadata,
    PageMetadata,
);

fn derive_page(base: &Base<'_>, coord: PageCoord) -> Result<DerivedPage> {
    let n = base.n;
    let w = base.w;
    let step = 1i64 << coord.lod;
    let ox = coord
        .x
        .checked_mul(n)
        .and_then(|v| v.checked_mul(step))
        .ok_or_else(|| invalid("page coordinate overflow"))?;
    let oz = coord
        .z
        .checked_mul(n)
        .and_then(|v| v.checked_mul(step))
        .ok_or_else(|| invalid("page coordinate overflow"))?;
    let mut ticks = Vec::with_capacity(((n + 1) * (n + 1)) as usize);
    for j in 0..=n {
        for i in 0..=n {
            ticks.push(base.height(ox + i * step, oz + j * step)?);
        }
    }
    let mut min_tick = *ticks
        .iter()
        .min()
        .ok_or_else(|| invalid("empty derived height"))?;
    let mut max_tick = *ticks
        .iter()
        .max()
        .ok_or_else(|| invalid("empty derived height"))?;
    // Bounds include omitted peaks and even valid samples under holes.
    let end_x = (ox + n * step).clamp(base.min[0], base.max[0]);
    let end_z = (oz + n * step).clamp(base.min[1], base.max[1]);
    for z in oz.clamp(base.min[1], base.max[1])..=end_z {
        for x in ox.clamp(base.min[0], base.max[0])..=end_x {
            let tick = base.height(x, z)?;
            min_tick = min_tick.min(tick);
            max_tick = max_tick.max(tick);
        }
    }
    let mut cells = Vec::with_capacity((n * n) as usize);
    let mut height_error = 0f64;
    let mut coverage_error = 0f64;
    for j in 0..n {
        for i in 0..n {
            let x = ox + i * step;
            let z = oz + j * step;
            let (coverage, error) = base.aggregate_coverage(x, z, step)?;
            coverage_error = coverage_error.max(error);
            cells.push(coverage);
            if coord.lod > 0 && coverage == Coverage::Solid {
                let index = (j * (n + 1) + i) as usize;
                let h00 = i128::from(ticks[index]);
                let h10 = i128::from(ticks[index + 1]);
                let h01 = i128::from(ticks[index + (n + 1) as usize]);
                let h11 = i128::from(ticks[index + (n + 1) as usize + 1]);
                // Every coarse diagonal is a union of fine diagonals. On each fine
                // triangle the difference is affine; all extrema are at fine vertices.
                for v in 0..=step {
                    for u in 0..=step {
                        let fine = i128::from(base.height(x + u, z + v)?) * i128::from(step);
                        let coarse = if u >= v {
                            i128::from(step - u) * h00
                                + i128::from(u - v) * h10
                                + i128::from(v) * h11
                        } else {
                            i128::from(step - v) * h00
                                + i128::from(v - u) * h01
                                + i128::from(u) * h11
                        };
                        let numerator = (fine - coarse).unsigned_abs();
                        if numerator > 0 {
                            let bound = ((numerator as f64).next_up() / step as f64
                                * base.dataset.root.grid.height_quantum_m)
                                .next_up();
                            height_error = height_error.max(bound);
                        }
                    }
                }
            }
        }
    }
    if !height_error.is_finite() {
        return Err(invalid("nonfinite geometric error"));
    }
    let wx = coord
        .x
        .checked_mul(w)
        .and_then(|v| v.checked_mul(step))
        .ok_or_else(|| invalid("weight coordinate overflow"))?;
    let wz = coord
        .z
        .checked_mul(w)
        .and_then(|v| v.checked_mul(step))
        .ok_or_else(|| invalid("weight coordinate overflow"))?;
    let sample_count = ((w + 1) * (w + 1)) as usize;
    let mut planes: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    for j in 0..=w {
        for i in 0..=w {
            let values = base.weight(wx + i * step, wz + j * step)?;
            for (id, value) in values {
                if !planes.contains_key(&id) {
                    if planes.len() == 256
                        || (planes.len() + 1) * (sample_count + 4) + 4 > MAX_PAYLOAD_BYTES as usize
                    {
                        return Err(Error::BudgetExceeded(
                            "derived weight palette or byte limit".into(),
                        ));
                    }
                    planes.insert(id, vec![0; sample_count]);
                }
                planes.get_mut(&id).expect("inserted plane")[(j * (w + 1) + i) as usize] = value;
            }
        }
    }
    if planes.is_empty() {
        return Err(invalid("derived weight palette exceeds supported range"));
    }
    let palette: Vec<_> = planes.keys().copied().collect();
    let mut weights = Vec::with_capacity(palette.len() * sample_count);
    for (_, plane) in planes {
        weights.extend(plane);
    }
    Ok((
        HeightPage { ticks },
        CoveragePage { cells },
        WeightPage { palette, weights },
        PageMetadata {
            min_height_tick: min_tick,
            max_height_tick: max_tick,
            height_error_m: height_error,
            coverage_error_m: 0.0,
        },
        PageMetadata {
            coverage_error_m: coverage_error,
            ..zero_metadata()
        },
    ))
}

fn equal_weights(a: &WeightPage, b: &WeightPage, samples: usize) -> bool {
    if a.weights.len() != a.palette.len() * samples || b.weights.len() != b.palette.len() * samples
    {
        return false;
    }
    let ids: BTreeSet<_> = a.palette.iter().chain(&b.palette).copied().collect();
    ids.into_iter().all(|id| {
        let ai = a.palette.iter().position(|v| *v == id);
        let bi = b.palette.iter().position(|v| *v == id);
        (0..samples).all(|i| {
            ai.map_or(0, |p| a.weights[p * samples + i])
                == bi.map_or(0, |p| b.weights[p * samples + i])
        })
    })
}

/// Complete semantic validation. Supplying the exact source is the only way to
/// mark source correspondence as verified; a cooked package alone is insufficient.
pub fn validate_dataset(dataset: &Dataset, source: Option<&Dataset>) -> Result<ValidationReport> {
    dataset.root.validate()?;
    let coords = coordinates(&dataset.root)?;
    if dataset.pages.len() != coords.len() * 3 {
        return Err(invalid("incomplete or extra core page set"));
    }
    let mut decoded_bytes = 0;
    for page in dataset.pages.values() {
        charge_decoded(&mut decoded_bytes, payload_memory(&page.payload))?;
    }
    let inventory: BTreeSet<_> = dataset
        .pages
        .values()
        .map(|page| RequiredPayload {
            kind: page.key.kind,
            payload_schema: 1,
            compression: match page.compression {
                Compression::Raw => 0,
                Compression::Zstd => 1,
            },
        })
        .collect();
    if inventory.into_iter().collect::<Vec<_>>() != dataset.root.required_payloads {
        return Err(invalid(
            "complete payload inventory differs from root declaration",
        ));
    }
    let tile_cells = dataset.root.grid.tile_cells as usize;
    let weight_cells = dataset.root.grid.weight_cells as usize;
    let layer_ids: BTreeSet<_> = dataset.root.layers.iter().map(|l| l.id).collect();
    for coord in &coords {
        for kind in [HGHT, COVR, WGHT] {
            let page = dataset
                .pages
                .get(&key(kind, *coord))
                .ok_or_else(|| invalid("missing required page"))?;
            if page.key != key(kind, *coord) {
                return Err(invalid("page map and payload key differ"));
            }
            page.payload.validate(&dataset.root, page.key)?;
            page.metadata.validate(page.key, &dataset.root.grid)?;
            let metadata = &page.metadata;
            if !metadata.height_error_m.is_finite()
                || !metadata.coverage_error_m.is_finite()
                || metadata.height_error_m < 0.0
                || metadata.coverage_error_m < 0.0
            {
                return Err(invalid("invalid page error bounds"));
            }
            match &page.payload {
                PagePayload::Height(height_page) if kind == HGHT => {
                    if height_page.ticks.len() != (tile_cells + 1) * (tile_cells + 1)
                        || height_page
                            .ticks
                            .iter()
                            .any(|t| t.unsigned_abs() > (1u64 << 50))
                        || metadata.min_height_tick > metadata.max_height_tick
                        || metadata.coverage_error_m != 0.0
                    {
                        return Err(invalid("invalid height page"));
                    }
                }
                PagePayload::Coverage(c) if kind == COVR => {
                    if c.cells.len() != tile_cells * tile_cells
                        || (coord.lod == 0 && c.cells.contains(&Coverage::Mixed))
                        || metadata.min_height_tick != 0
                        || metadata.max_height_tick != 0
                        || metadata.height_error_m != 0.0
                    {
                        return Err(invalid("invalid coverage page"));
                    }
                }
                PagePayload::Weight(weight) if kind == WGHT => {
                    if weight.palette.is_empty()
                        || weight.palette.len() > 256
                        || weight.palette.windows(2).any(|v| v[0] >= v[1])
                        || weight.palette.iter().any(|id| !layer_ids.contains(id))
                        || weight.weights.len()
                            != weight.palette.len() * (weight_cells + 1) * (weight_cells + 1)
                    {
                        return Err(invalid("invalid weight palette or size"));
                    }
                    for i in 0..(weight_cells + 1) * (weight_cells + 1) {
                        if (0..weight.palette.len())
                            .map(|page| {
                                u32::from(
                                    weight.weights
                                        [page * (weight_cells + 1) * (weight_cells + 1) + i],
                                )
                            })
                            .sum::<u32>()
                            != 255
                        {
                            return Err(invalid("weights do not sum to 255"));
                        }
                    }
                    if metadata.min_height_tick != 0
                        || metadata.max_height_tick != 0
                        || metadata.height_error_m != 0.0
                        || metadata.coverage_error_m != 0.0
                    {
                        return Err(invalid("unexpected weight metadata"));
                    }
                }
                _ => return Err(invalid("payload kind mismatch")),
            }
        }
    }
    let base = Base::new(dataset)?;
    let needs_derivation = dataset.derived_seal != Some(geometry_seal(dataset)?);
    for coord in coords.iter().filter(|_| needs_derivation) {
        let (height, coverage, weight, hm, cm) = derive_page(&base, *coord)?;
        let height_page = &dataset.pages[&key(HGHT, *coord)];
        let c = &dataset.pages[&key(COVR, *coord)];
        let wt = &dataset.pages[&key(WGHT, *coord)];
        match &height_page.payload {
            PagePayload::Height(actual) if actual.ticks == height.ticks => {}
            _ => {
                return Err(invalid(format!(
                    "height seam or nested samples differ at {coord:?}"
                )));
            }
        }
        match &c.payload {
            PagePayload::Coverage(actual) if actual.cells == coverage.cells => {}
            _ => return Err(invalid(format!("coverage reduction differs at {coord:?}"))),
        }
        match &wt.payload {
            PagePayload::Weight(actual)
                if equal_weights(actual, &weight, (weight_cells + 1) * (weight_cells + 1)) => {}
            _ => {
                return Err(invalid(format!(
                    "weight seam or nested samples differ at {coord:?}"
                )));
            }
        }
        if height_page.metadata.min_height_tick > hm.min_height_tick
            || height_page.metadata.max_height_tick < hm.max_height_tick
            || height_page.metadata.height_error_m < hm.height_error_m
            || c.metadata.coverage_error_m < cm.coverage_error_m
            || (coord.lod == 0 && height_page.metadata.height_error_m != 0.0)
        {
            return Err(invalid(format!(
                "nonconservative bounds or error at {coord:?}"
            )));
        }
    }
    let mut source_verified = false;
    if let Some(source) = source {
        validate_dataset(source, None)?;
        verify_published_source(source)?;
        if dataset.root.profile != Profile::Cooked
            || source.root.profile != Profile::Source
            || source.root_bytes.is_empty()
        {
            return Err(invalid(
                "source/cooked profiles or exact source bytes missing",
            ));
        }
        let build = dataset
            .root
            .build
            .as_ref()
            .ok_or_else(|| invalid("missing build identity"))?;
        if build.source_root_sha256 != sha256_hex(&source.root_bytes) {
            return Err(invalid("source root digest mismatch"));
        }
        let mut cooked_grid = dataset.root.grid.clone();
        cooked_grid.max_lod = 0;
        if dataset.root.dataset_id != source.root.dataset_id
            || dataset.root.grid_id != source.root.grid_id
            || cooked_grid != source.root.grid
            || dataset.root.base_tile_bounds != source.root.base_tile_bounds
            || dataset.root.layers != source.root.layers
            || dataset.root.content_refs != source.root.content_refs
        {
            return Err(invalid(
                "source/cooked grid, domain, layers or content differ",
            ));
        }
        for (key, page) in &source.pages {
            let q = dataset
                .pages
                .get(key)
                .ok_or_else(|| invalid("missing cooked LOD0"))?;
            let equal = match (&page.payload, &q.payload) {
                (PagePayload::Height(a), PagePayload::Height(b)) => a.ticks == b.ticks,
                (PagePayload::Coverage(a), PagePayload::Coverage(b)) => a.cells == b.cells,
                (PagePayload::Weight(a), PagePayload::Weight(b)) => {
                    equal_weights(a, b, (weight_cells + 1) * (weight_cells + 1))
                }
                _ => false,
            };
            if !equal {
                return Err(invalid("cooked LOD0 differs from source"));
            }
        }
        source_verified = true;
    }
    Ok(ValidationReport {
        page_coordinates: coords.len(),
        payloads: dataset.pages.len(),
        lod_count: dataset.root.grid.max_lod + 1,
        source_correspondence_verified: source_verified,
    })
}

/// Generate a small, non-flat fixture with a hole, two ordinary Regions, and
/// (after max_lod=2 cooking) an overview. High addresses do not allocate the gap.
#[must_use]
pub fn fixture_input(high_address: bool) -> SampleInput {
    let n = 32usize;
    let w = 64usize;
    let tx = 2usize;
    let tz = 2usize;
    let origin = if high_address {
        [-1_000_000_001, 1_000_000_000]
    } else {
        [-1, 0]
    };
    let mut heights = Vec::new();
    for z in 0..=tz * n {
        for x in 0..=tx * n {
            // Integer-centimeter slope with an unsampled spike exercises true error.
            let tick = i64::from(x as u32) * 3
                + i64::from(z as u32) * 2
                + if x == 17 && z == 19 { 147 } else { 0 };
            heights.push(tick as f64 * 0.01);
        }
    }
    let mut coverage = vec![0; tx * n * tz * n];
    for z in 14..19 {
        for x in 28..35 {
            coverage[z * tx * n + x] = 1;
        }
    }
    SampleInput {
        tile_cells: n as u32,
        weight_cells: w as u32,
        tile_origin: origin,
        tile_count: [tx as u32, tz as u32],
        cell_size_m: [1.0, 1.0],
        height_quantum_m: 0.01,
        heights_m: heights,
        coverage,
        layers: Vec::new(),
        weights: Vec::new(),
        dataset_id: None,
        grid_id: None,
        region_lod: 1,
    }
}

/// Testable interruption points. They never remove or mutate an existing root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PublishFault {
    #[default]
    None,
    AfterContainers(usize),
    BeforeRootReplace,
}

#[derive(Debug, Serialize)]
pub struct PublishReport {
    pub root_path: PathBuf,
    pub containers: usize,
    pub reused_containers: usize,
    pub root_sha256: String,
}

fn location(root: &Root, coord: PageCoord) -> ContainerLocation {
    if coord.lod > root.grid.region_lod {
        ContainerLocation::Overview
    } else {
        let d = 1i64 << (root.grid.region_lod - coord.lod);
        ContainerLocation::Region {
            x: coord.x.div_euclid(d),
            z: coord.z.div_euclid(d),
        }
    }
}

fn write_synced_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io_at("create", path, &e))?;
    file.write_all(bytes)
        .map_err(|e| io_at("write", path, &e))?;
    file.sync_all().map_err(|e| io_at("flush", path, &e))
}

fn verify_existing_object(path: &Path, bytes: &[u8]) -> Result<bool> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(io_at("read existing object", path, &error)),
    };
    if file.metadata().map_err(io_error)?.len() != bytes.len() as u64 {
        return Err(invalid(
            "existing immutable object has a different length; refusing overwrite",
        ));
    }
    let mut buffer = vec![0u8; 64 * 1024];
    for expected in bytes.chunks(buffer.len()) {
        file.read_exact(&mut buffer[..expected.len()])
            .map_err(io_error)?;
        if &buffer[..expected.len()] != expected {
            return Err(invalid(
                "existing immutable object differs; refusing overwrite",
            ));
        }
    }
    if file.read(&mut buffer[..1]).map_err(io_error)? != 0 {
        return Err(invalid(
            "existing immutable object grew during verification",
        ));
    }
    Ok(true)
}

#[cfg(windows)]
fn install_without_replacement(temp: &Path, path: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    // canonicalize supplies the extended-length Windows prefix, including for
    // sandbox temp paths longer than MAX_PATH. The destination does not exist.
    let from_path = fs::canonicalize(temp)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let filename = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "publication path has no filename",
        )
    })?;
    let to_path = fs::canonicalize(parent)?.join(filename);
    let from: Vec<u16> = from_path.as_os_str().encode_wide().chain([0]).collect();
    let to: Vec<u16> = to_path.as_os_str().encode_wide().chain([0]).collect();
    if from[..from.len() - 1].contains(&0) || to[..to.len() - 1].contains(&0) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "NUL in publication path",
        ));
    }
    // Both paths are in the same directory. Flags=0 deliberately omits
    // REPLACE_EXISTING: a racing writer can never overwrite an existing object.
    // SAFETY: the arrays are live, NUL-terminated UTF-16 strings for this call.
    let moved = unsafe {
        windows_sys::Win32::Storage::FileSystem::MoveFileExW(from.as_ptr(), to.as_ptr(), 0)
    };
    if moved == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn install_without_replacement(temp: &Path, path: &Path) -> std::io::Result<()> {
    fs::hard_link(temp, path)
}

pub(crate) fn write_immutable(path: &Path, bytes: &[u8]) -> Result<bool> {
    if verify_existing_object(path, bytes)? {
        return Ok(true);
    }
    let temp = path.with_extension(format!("pending-{}", new_uuid()));
    write_synced_new(&temp, bytes)?;
    let result = install_without_replacement(&temp, path);
    let _ = fs::remove_file(&temp);
    match result {
        Ok(()) => Ok(false),
        Err(error) => {
            if verify_existing_object(path, bytes)? {
                Ok(true)
            } else {
                Err(io_at("publish immutable object", path, &error))
            }
        }
    }
}

/// Write immutable content objects first, then atomically replace the small root.
/// Existing objects and the old snapshot remain available for active readers.
pub fn publish(
    dataset: &mut Dataset,
    path: &Path,
    zstd_level: i32,
    fault: PublishFault,
) -> Result<PublishReport> {
    validate_dataset(dataset, None)?;
    dataset.derived_seal = Some(geometry_seal(dataset)?);
    if !dataset.root.extensions.is_empty() {
        return Err(Error::Unsupported(
            "publishing dependencies with unknown rewrite rules".into(),
        ));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    crate::content::validate_content_dependencies(dataset, parent)?;
    fs::create_dir_all(parent).map_err(io_error)?;
    let objects = parent.join("terrain-objects");
    fs::create_dir_all(&objects).map_err(io_error)?;
    let mut groups: BTreeMap<(bool, i64, i64), Vec<PageKey>> = BTreeMap::new();
    for p in dataset.pages.values() {
        let group = match location(&dataset.root, p.key.coord) {
            ContainerLocation::Overview => (true, 0, 0),
            ContainerLocation::Region { x, z } => (false, z, x),
        };
        groups.entry(group).or_default().push(p.key);
    }
    let mut root = dataset.root.clone();
    root.revision_id = new_uuid();
    let mut reused = 0;
    let mut count = 0;
    for ((overview, z, x), keys) in groups {
        let loc = if overview {
            ContainerLocation::Overview
        } else {
            ContainerLocation::Region { x, z }
        };
        let pages: Vec<_> = keys.iter().map(|key| dataset.pages[key].clone()).collect();
        let encoded = encode_container(&root, loc, &pages, zstd_level)?;
        let name = format!("{}.myth-terrain-region", sha256_hex(&encoded.bytes));
        let object = objects.join(&name);
        if write_immutable(&object, &encoded.bytes)? {
            reused += 1;
        }
        let reference = encoded.reference(format!("terrain-objects/{name}"));
        if overview {
            root.overview = Some(reference);
        } else {
            let region = root
                .regions
                .iter_mut()
                .find(|r| r.x == x && r.z == z)
                .ok_or_else(|| invalid("missing publication Region"))?;
            region.container = reference;
        }
        count += 1;
        if fault == PublishFault::AfterContainers(count) {
            return Err(invalid("injected interruption after immutable containers"));
        }
    }
    let bytes = root.to_json()?;
    let temp = parent.join(format!(".terrain-root-{}.pending", new_uuid()));
    write_synced_new(&temp, &bytes)?;
    // Read the prospective root through the same native decoder before commit.
    let candidate = read_dataset_with_geometry(&temp, dataset.derived_seal)?;
    validate_dataset(&candidate, None)?;
    if fault == PublishFault::BeforeRootReplace {
        let _ = fs::remove_file(&temp);
        return Err(invalid("injected interruption before root replacement"));
    }
    if let Err(error) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(io_at("replace active root", path, &error));
    }
    #[cfg(unix)]
    File::open(parent)
        .and_then(|f| f.sync_all())
        .map_err(io_error)?;
    dataset.root = root;
    dataset.root_bytes = bytes;
    dataset.published_seal = Some(snapshot_seal(dataset)?);
    Ok(PublishReport {
        root_path: path.to_path_buf(),
        containers: count,
        reused_containers: reused,
        root_sha256: sha256_hex(&dataset.root_bytes),
    })
}

fn resolve_local(parent: &Path, uri: &str) -> Result<PathBuf> {
    if uri.contains("://") {
        return Err(invalid(
            "native offline CLI only supports local file dependencies",
        ));
    }
    Ok(parent.join(uri))
}

/// Full offline read. Each payload is read with a seek and a bounded allocation;
/// it never reads an entire region into one contiguous buffer.
pub fn read_dataset(path: &Path) -> Result<Dataset> {
    read_dataset_with_geometry(path, None)
}

fn read_dataset_with_geometry(path: &Path, derived_seal: Option<[u8; 32]>) -> Result<Dataset> {
    let root_file = File::open(path).map_err(|e| io_at("open root", path, &e))?;
    if root_file.metadata().map_err(io_error)?.len() > 16 * 1024 * 1024 {
        return Err(invalid("root exceeds size limit"));
    }
    let mut root_bytes = Vec::new();
    root_file
        .take(MAX_ROOT_BYTES as u64 + 1)
        .read_to_end(&mut root_bytes)
        .map_err(io_error)?;
    let root = Root::from_json(&root_bytes)?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut references: Vec<_> = root
        .regions
        .iter()
        .map(|r| (ContainerLocation::Region { x: r.x, z: r.z }, &r.container))
        .collect();
    if let Some(reference) = &root.overview {
        references.push((ContainerLocation::Overview, reference));
    }
    let mut pages = BTreeMap::new();
    let mut decoded_bytes = 0;
    for (loc, reference) in references {
        let mut file = File::open(resolve_local(parent, &reference.uri)?).map_err(io_error)?;
        if file.metadata().map_err(io_error)?.len() != reference.byte_length {
            return Err(invalid("container file length differs"));
        }
        if reference.index_byte_length > 64 * 1024 * 1024 {
            return Err(invalid("index exceeds allocation limit"));
        }
        let mut index_bytes = vec![0; reference.index_byte_length as usize];
        file.read_exact(&mut index_bytes).map_err(io_error)?;
        let index = ContainerIndex::parse(&index_bytes, &root, reference, loc)?;
        let mut previous_end = reference.index_byte_length;
        for entry in &index.entries {
            if entry.payload_offset < previous_end {
                return Err(invalid("overlapping or out-of-order payload"));
            }
            let padding = entry.payload_offset - previous_end;
            if padding > 7 {
                return Err(invalid("excess inter-payload padding"));
            }
            let mut zeros = [0u8; 7];
            file.seek(SeekFrom::Start(previous_end)).map_err(io_error)?;
            file.read_exact(&mut zeros[..padding as usize])
                .map_err(io_error)?;
            if zeros[..padding as usize].iter().any(|b| *b != 0) {
                return Err(invalid("nonzero payload padding"));
            }
            if entry.stored_bytes > 64 * 1024 * 1024 {
                return Err(invalid("payload exceeds allocation limit"));
            }
            let memory = match entry.key.kind {
                HGHT => root.grid.height_sample_count() * 8,
                COVR => root.grid.cell_count(),
                WGHT => entry.decoded_bytes as usize,
                _ => {
                    return Err(Error::Unsupported(
                        "complete offline checking of extension payloads".into(),
                    ));
                }
            };
            charge_decoded(&mut decoded_bytes, memory)?;
            let mut stored = vec![0; entry.stored_bytes as usize];
            file.read_exact(&mut stored).map_err(io_error)?;
            let payload = decode_page(&root, entry, &stored)?;
            let compression = match entry.compression {
                0 => Compression::Raw,
                1 => Compression::Zstd,
                _ => return Err(Error::Unsupported("offline compression".into())),
            };
            let p = PageInput {
                key: entry.key,
                payload,
                metadata: entry.metadata,
                compression,
            };
            if pages.insert(entry.key, p).is_some() {
                return Err(invalid("duplicate page across containers"));
            }
            previous_end = entry.payload_offset + entry.stored_bytes;
            if pages.len() > OFFLINE_PAGE_LIMIT * 3 {
                return Err(invalid("offline read page budget exceeded"));
            }
        }
        if previous_end != reference.byte_length {
            return Err(invalid("unexpected container tail"));
        }
    }
    let mut dataset = Dataset {
        root,
        root_bytes,
        pages,
        published_seal: None,
        derived_seal,
    };
    dataset.published_seal = Some(snapshot_seal(&dataset)?);
    validate_dataset(&dataset, None)?;
    dataset.derived_seal = Some(geometry_seal(&dataset)?);
    Ok(dataset)
}
