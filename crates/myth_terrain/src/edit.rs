//! Bounded offline authoring transactions. Global arrays are authoritative;
//! tile border copies and runtime LODs are always rebuilt from those arrays.
use crate::{
    Error, HGHT, PageCoord, PageKey, Result,
    content::{ContentBake, ContentSource, bake_content, publish_content},
    cook::{
        CookRecipe, CookWork, Dataset, PublishFault, SampleInput, cook, cook_incremental,
        export_samples, import_samples, publish, read_dataset,
    },
    encode_page_payload,
    error::invalid,
    sha256_hex,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, VecDeque},
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub const MAX_EDIT_SNAPSHOT_BYTES: usize = 64 * 1024 * 1024;
const MAX_HISTORY: usize = 16;
const MAX_HISTORY_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainEditSnapshot {
    pub format: String,
    pub version: u32,
    pub input: SampleInput,
    pub recipe: CookRecipe,
    #[serde(default)]
    pub content_sources: Vec<ContentSource>,
    #[serde(default)]
    pub composition: Option<crate::linear_content::LinearContentSource>,
}
impl TerrainEditSnapshot {
    // Ownership marks the input's transition into the editor's normalized source.
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(input: SampleInput, recipe: CookRecipe) -> Result<Self> {
        let source = import_samples(&input)?;
        Ok(Self {
            format: "myth-terrain-edit".into(),
            version: 1,
            input: export_samples(&source)?,
            recipe,
            content_sources: Vec::new(),
            composition: None,
        })
    }
    pub fn from_source(path: &Path, recipe: CookRecipe) -> Result<Self> {
        let source = read_dataset(path)?;
        if !source.root.content_refs.is_empty() || !source.root.extensions.is_empty() {
            return Err(invalid(
                "terrain with baked content or extensions requires its full edit recovery snapshot",
            ));
        }
        Self::new(export_samples(&source)?, recipe)
    }
    pub fn validate(&self) -> Result<()> {
        if self.format != "myth-terrain-edit" || self.version != 1 {
            return Err(Error::Unsupported("terrain edit snapshot version".into()));
        }
        let source = import_samples(&self.input)?;
        if self.input.dataset_id.is_none()
            || self.input.grid_id.is_none()
            || self.recipe.max_lod > 30
            || self.recipe.algorithm != CookRecipe::default().algorithm
            || !matches!(self.recipe.compression.as_str(), "raw" | "zstd")
            || !(-7..=22).contains(&self.recipe.zstd_level)
            || self.content_sources.len() > 32
        {
            return Err(invalid("invalid editing recipe/source identities"));
        }
        let mut namespaces = BTreeSet::new();
        for content in &self.content_sources {
            content.canonicalized()?;
            if content.dataset_id != source.root.dataset_id
                || content.terrain_grid_id != source.root.grid_id
                || !namespaces.insert(&content.recipe.namespace)
            {
                return Err(invalid("editing content/source identity mismatch"));
            }
        }
        if let Some(composition) = &self.composition {
            composition.canonicalized()?;
        }
        Ok(())
    }
    /// Sample exchange inputs permit omitted SOLID coverage and single-layer
    /// weights. Editing always uses complete arrays and canonical layer order.
    /// Preserve authored meter values so sub-quantum brush edits accumulate;
    /// only publication quantizes them into terrain payloads.
    fn canonicalized(mut self) -> Result<Self> {
        self.validate()?;
        let source = import_samples(&self.input)?;
        let canonical = export_samples(&source)?;
        self.input.coverage = canonical.coverage;
        self.input.layers = canonical.layers;
        self.input.weights = canonical.weights;
        Ok(self)
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut writer = LimitedWriter(Vec::new());
        serde_json::to_writer(&mut writer, self)?;
        Ok(writer.0)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_EDIT_SNAPSHOT_BYTES {
            return Err(Error::BudgetExceeded("terrain edit snapshot".into()));
        }
        let value: Self = serde_json::from_slice(bytes)?;
        let value = value.canonicalized()?;
        // Expanding shorthand arrays must still respect the recovery limit.
        value.to_bytes()?;
        Ok(value)
    }
    pub fn load(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        fs::File::open(path)?
            .take(MAX_EDIT_SNAPSHOT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        atomic_write(path, &self.to_bytes()?)
    }
    pub fn digest(&self) -> Result<String> {
        Ok(sha256_hex(&self.to_bytes()?))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TerrainBrushOperation {
    HeightDelta {
        meters: f64,
    },
    /// 0=solid, 1=hole, 2=outside. Coarse mixed coverage is derived.
    Coverage {
        value: u8,
    },
    Weight {
        layer_id: u32,
        value: u8,
    },
    Distribution {
        namespace: String,
        density: u8,
        excluded: Option<bool>,
    },
}
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainBrush {
    /// Global integer base-cell address, independent of render WorldOrigin.
    pub center_base_cell: [i64; 2],
    pub radius_m: f64,
    pub operation: TerrainBrushOperation,
}

#[derive(Debug, Clone)]
pub struct TerrainEditSession {
    snapshot: TerrainEditSnapshot,
    undo: VecDeque<TerrainEditSnapshot>,
    redo: Vec<TerrainEditSnapshot>,
}
impl TerrainEditSession {
    pub fn new(snapshot: TerrainEditSnapshot) -> Result<Self> {
        let snapshot = snapshot.canonicalized()?;
        snapshot.to_bytes()?;
        Ok(Self {
            snapshot,
            undo: VecDeque::new(),
            redo: Vec::new(),
        })
    }
    #[must_use]
    pub fn snapshot(&self) -> &TerrainEditSnapshot {
        &self.snapshot
    }
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
    pub fn replace(&mut self, candidate: TerrainEditSnapshot) -> Result<bool> {
        let candidate = candidate.canonicalized()?;
        let size = candidate.to_bytes()?.len();
        if candidate == self.snapshot {
            return Ok(false);
        }
        // Account for complete source history, not just command strings.
        let mut bytes = size + self.snapshot.to_bytes()?.len();
        for old in &self.undo {
            bytes = bytes
                .checked_add(old.to_bytes()?.len())
                .ok_or_else(|| invalid("history overflow"))?;
        }
        while !self.undo.is_empty() && (bytes > MAX_HISTORY_BYTES || self.undo.len() >= MAX_HISTORY)
        {
            bytes -= self
                .undo
                .pop_front()
                .expect("nonempty history")
                .to_bytes()?
                .len();
        }
        if bytes > MAX_HISTORY_BYTES {
            return Err(Error::BudgetExceeded("terrain authoring history".into()));
        }
        self.undo
            .push_back(std::mem::replace(&mut self.snapshot, candidate));
        self.redo.clear();
        Ok(true)
    }
    pub fn undo(&mut self) -> bool {
        if let Some(previous) = self.undo.pop_back() {
            self.redo
                .push(std::mem::replace(&mut self.snapshot, previous));
            true
        } else {
            false
        }
    }
    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.redo.pop() {
            self.undo
                .push_back(std::mem::replace(&mut self.snapshot, next));
            true
        } else {
            false
        }
    }
    pub fn brush(&mut self, brush: &TerrainBrush) -> Result<bool> {
        let mut next = self.snapshot.clone();
        apply_brush(&mut next, brush)?;
        self.replace(next)
    }

    /// Builds an isolated candidate. The active root and current Scene remain
    /// untouched until the caller explicitly adopts the successful result.
    pub fn build_candidate(
        &self,
        directory: &Path,
        previous: Option<&TerrainEditCandidate>,
        fault: PublishFault,
    ) -> Result<TerrainEditCandidate> {
        self.snapshot.validate()?;
        fs::create_dir_all(directory)?;
        let directory = std::path::absolute(directory)?;
        let snapshot_digest = self.snapshot.digest()?;
        let recovery_path = directory.join(format!("{snapshot_digest}.myth-terrain-edit.json"));
        self.snapshot.save_atomic(&recovery_path)?;
        let id = uuid::Uuid::new_v4();
        let source_path = directory.join(format!("source-{id}.myth-terrain"));
        let runtime_path = directory.join(format!("candidate-{id}.myth-terrain"));
        let mut source = import_samples(&self.snapshot.input)?;
        let linear = if let Some(composition) = &self.snapshot.composition {
            let bake = crate::linear_content::bake_linear_content(&source, composition)?;
            source = bake.terrain.clone();
            Some(bake)
        } else {
            None
        };
        publish(
            &mut source,
            &source_path,
            self.snapshot.recipe.zstd_level,
            PublishFault::None,
        )?;
        let (mut runtime, work) = if let Some(previous) = previous {
            cook_incremental(
                &source,
                &self.snapshot.recipe,
                &previous.source,
                &previous.runtime,
            )?
        } else {
            let runtime = cook(&source, &self.snapshot.recipe)?;
            let rebuilt = runtime
                .pages
                .keys()
                .map(|key| key.coord)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            (
                runtime,
                CookWork {
                    rebuilt,
                    reused: Vec::new(),
                },
            )
        };
        if let Some(bake) = &linear {
            let path = crate::linear_content::publish_linear_content(
                bake,
                &directory.join("linear-content"),
            )?;
            let uri = path
                .strip_prefix(&directory)
                .map_err(|_| invalid("linear path escaped candidate"))?
                .to_string_lossy()
                .replace('\\', "/");
            runtime
                .root
                .content_refs
                .push(bake.manifest.content_ref(uri)?);
        }
        let mut content = Vec::new();
        for description in &self.snapshot.content_sources {
            let old = previous.and_then(|previous| {
                previous
                    .content
                    .iter()
                    .find(|old| old.manifest.recipe.namespace == description.recipe.namespace)
            });
            let baked = bake_content(description, &source, old)?;
            let path = publish_content(&baked, &directory.join("surface-content"))?;
            let uri = path
                .strip_prefix(&directory)
                .map_err(|_| invalid("content path escaped candidate"))?
                .to_string_lossy()
                .replace('\\', "/");
            runtime
                .root
                .content_refs
                .push(baked.manifest.content_ref(uri)?);
            content.push(baked);
        }
        let mut changed_pages = Vec::new();
        for (key, page) in &runtime.pages {
            let changed = previous
                .and_then(|old| {
                    old.runtime
                        .pages
                        .get(key)
                        .map(|old_page| (&old.runtime, old_page))
                })
                .is_none_or(|(old, old_page)| {
                    old_page.metadata != page.metadata
                        || encode_page_payload(&old.root, *key, &old_page.payload).ok()
                            != encode_page_payload(&runtime.root, *key, &page.payload).ok()
                });
            if changed {
                changed_pages.push(*key);
            }
        }
        let mut normal_tiles = BTreeSet::new();
        for key in changed_pages
            .iter()
            .filter(|key| key.kind == HGHT && key.coord.lod == 0)
        {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let coord = PageCoord {
                        lod: 0,
                        x: key.coord.x + dx,
                        z: key.coord.z + dz,
                    };
                    if runtime.root.base_tile_bounds.contains(coord.x, coord.z) {
                        normal_tiles.insert(coord);
                    }
                }
            }
        }
        let publication = publish(
            &mut runtime,
            &runtime_path,
            self.snapshot.recipe.zstd_level,
            fault,
        )?;
        Ok(TerrainEditCandidate {
            snapshot_digest,
            source_path,
            runtime_path,
            recovery_path,
            source,
            runtime,
            content,
            report: TerrainEditReport {
                cooked_rebuilt: work.rebuilt,
                cooked_reused: work.reused,
                changed_pages,
                normal_tiles: normal_tiles.into_iter().collect(),
                containers: publication.containers,
                reused_containers: publication.reused_containers,
            },
        })
    }

    /// Optional named-root publication, restricted to the candidate's directory
    /// so relative immutable dependencies retain their meaning.
    pub fn publish_candidate(
        &self,
        candidate: &TerrainEditCandidate,
        path: &Path,
        fault: PublishFault,
    ) -> Result<()> {
        if self.snapshot.digest()? != candidate.snapshot_digest {
            return Err(invalid("candidate is stale for current terrain edits"));
        }
        let absolute = std::path::absolute(path)?;
        if absolute.parent() != candidate.runtime_path.parent() {
            return Err(invalid(
                "publish destination must share candidate directory; use project relocation to move bundles",
            ));
        }
        let mut runtime = candidate.runtime.clone();
        publish(
            &mut runtime,
            &absolute,
            self.snapshot.recipe.zstd_level,
            fault,
        )?;
        Ok(())
    }
}
#[derive(Debug, Clone)]
pub struct TerrainEditReport {
    /// Actual execution counters: reused coordinates never call derive_page.
    pub cooked_rebuilt: Vec<PageCoord>,
    pub cooked_reused: Vec<PageCoord>,
    pub changed_pages: Vec<PageKey>,
    /// Pages whose normal sampling neighborhoods need refreshed source views.
    pub normal_tiles: Vec<PageCoord>,
    pub containers: usize,
    pub reused_containers: usize,
}
#[derive(Debug, Clone)]
pub struct TerrainEditCandidate {
    pub snapshot_digest: String,
    pub source_path: PathBuf,
    pub runtime_path: PathBuf,
    pub recovery_path: PathBuf,
    pub source: Dataset,
    pub runtime: Dataset,
    pub content: Vec<ContentBake>,
    pub report: TerrainEditReport,
}

fn apply_brush(snapshot: &mut TerrainEditSnapshot, brush: &TerrainBrush) -> Result<()> {
    if !brush.radius_m.is_finite() || !(0.0..=100_000.0).contains(&brush.radius_m) {
        return Err(invalid("brush radius"));
    }
    let input = &mut snapshot.input;
    let n = i64::from(input.tile_cells);
    let w = i64::from(input.weight_cells);
    let min = [
        input.tile_origin[0]
            .checked_mul(n)
            .ok_or_else(|| invalid("brush X overflow"))?,
        input.tile_origin[1]
            .checked_mul(n)
            .ok_or_else(|| invalid("brush Z overflow"))?,
    ];
    let nx = input.tile_count[0] as usize * input.tile_cells as usize;
    let nz = input.tile_count[1] as usize * input.tile_cells as usize;
    let metric = input.cell_size_m;
    let relative = [
        (i128::from(min[0]) - i128::from(brush.center_base_cell[0])) as f64,
        (i128::from(min[1]) - i128::from(brush.center_base_cell[1])) as f64,
    ];
    let inside = |x: f64, z: f64| {
        let dx = (relative[0] + x) * metric[0];
        let dz = (relative[1] + z) * metric[1];
        dx * dx + dz * dz <= brush.radius_m * brush.radius_m
    };
    match &brush.operation {
        TerrainBrushOperation::HeightDelta { meters } => {
            if !meters.is_finite() {
                return Err(invalid("nonfinite brush height"));
            }
            for z in 0..=nz {
                for x in 0..=nx {
                    if inside(x as f64, z as f64) {
                        input.heights_m[z * (nx + 1) + x] += meters;
                    }
                }
            }
        }
        TerrainBrushOperation::Coverage { value } => {
            if *value > 2 {
                return Err(invalid("invalid authored coverage"));
            }
            if input.coverage.is_empty() {
                input.coverage = vec![0; nx * nz];
            }
            for z in 0..nz {
                for x in 0..nx {
                    if inside(x as f64 + 0.5, z as f64 + 0.5) {
                        input.coverage[z * nx + x] = *value;
                    }
                }
            }
        }
        TerrainBrushOperation::Weight { layer_id, value } => {
            let selected = input
                .layers
                .iter()
                .position(|layer| layer.id == *layer_id)
                .ok_or_else(|| invalid("unknown brush layer"))?;
            if input.layers.len() == 1 && *value != 255 {
                return Err(invalid("single layer weight must remain 255"));
            }
            let wx = input.tile_count[0] as usize * w as usize;
            let wz = input.tile_count[1] as usize * w as usize;
            let samples = (wx + 1) * (wz + 1);
            for z in 0..=wz {
                for x in 0..=wx {
                    if inside(
                        x as f64 * n as f64 / w as f64,
                        z as f64 * n as f64 / w as f64,
                    ) {
                        let index = z * (wx + 1) + x;
                        let other_sum: u32 = (0..input.layers.len())
                            .filter(|layer| *layer != selected)
                            .map(|layer| u32::from(input.weights[layer * samples + index]))
                            .sum();
                        let mut remaining = 255 - u32::from(*value);
                        let mut remaining_sum = other_sum;
                        let others: Vec<_> = (0..input.layers.len())
                            .filter(|layer| *layer != selected)
                            .collect();
                        for (position, layer) in others.iter().enumerate() {
                            let prior = u32::from(input.weights[*layer * samples + index]);
                            let assigned = if position + 1 == others.len() {
                                remaining
                            } else {
                                (remaining * prior).checked_div(remaining_sum).unwrap_or(0)
                            };
                            input.weights[*layer * samples + index] = assigned as u8;
                            remaining -= assigned;
                            remaining_sum = remaining_sum.saturating_sub(prior);
                        }
                        input.weights[selected * samples + index] = *value;
                    }
                }
            }
        }
        TerrainBrushOperation::Distribution {
            namespace,
            density,
            excluded,
        } => {
            let source = snapshot
                .content_sources
                .iter_mut()
                .find(|source| source.recipe.namespace == *namespace)
                .ok_or_else(|| invalid("unknown brush content namespace"))?;
            for cell in &mut source.cells {
                let origin = [
                    i128::from(cell.cell.x) * i128::from(source.cell_span)
                        - i128::from(brush.center_base_cell[0]),
                    i128::from(cell.cell.z) * i128::from(source.cell_span)
                        - i128::from(brush.center_base_cell[1]),
                ];
                let r = cell.field_resolution as usize;
                for z in 0..r {
                    for x in 0..r {
                        let dx = (origin[0] as f64
                            + (x as f64 + 0.5) * f64::from(source.cell_span) / r as f64)
                            * metric[0];
                        let dz = (origin[1] as f64
                            + (z as f64 + 0.5) * f64::from(source.cell_span) / r as f64)
                            * metric[1];
                        if dx * dx + dz * dz <= brush.radius_m * brush.radius_m {
                            cell.density[z * r + x] = *density;
                            if let Some(excluded) = excluded {
                                cell.exclusion[z * r + x] = u8::from(*excluded);
                            }
                        }
                    }
                }
            }
        }
    }
    snapshot.validate()
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temporary = parent.join(format!(".terrain-edit-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(Into::into)
}
struct LimitedWriter(Vec<u8>);
impl Write for LimitedWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > MAX_EDIT_SNAPSHOT_BYTES.saturating_sub(self.0.len()) {
            return Err(std::io::Error::other("terrain edit snapshot limit"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
