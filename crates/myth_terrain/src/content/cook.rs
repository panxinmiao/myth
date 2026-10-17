//! Deterministic, bounded offline baking. Candidate identity is independent of
//! survival, source enumeration, worker assignment and publication order.
use super::{
    CONTENT_REF_KIND, CONTENT_VERSION, ContentCellKey, ContentInstance, ContentKind,
    ContentManifest, ContentPage, ContentPageRef, ContentPrototype, ContentRecipe,
    MAX_CONTENT_INSTANCES_PER_PAGE, MAX_CONTENT_MANIFEST_BYTES, MAX_CONTENT_PAGE_BYTES, bounded,
    canonical_uuid,
};
use crate::{
    COVR, Coverage, Error, HGHT, MAX_ADDRESS, PageCoord, PageKey, PagePayload, Result, TileBounds,
    cook::Dataset, error::invalid, parse_digest, sha256_hex,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::{Path, PathBuf},
};

pub const MAX_CONTENT_SOURCE_BYTES: usize = 64 * 1024 * 1024;
const MAX_BAKE_BYTES: usize = 512 * 1024 * 1024;
const MAX_CANDIDATES_PER_CELL: u64 = 1_048_576;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentScatterRule {
    pub id: u32,
    pub prototype_id: u32,
    pub candidate_stride: u32,
    pub slots_per_candidate: u32,
    pub density_multiplier: u8,
    pub min_normal_y: f32,
    pub scale_range: [f32; 2],
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentAuthoredInstance {
    pub id: String,
    pub prototype_id: u32,
    #[serde(with = "super::decimal_i64_pair")]
    pub position_base_cell: [i64; 2],
    /// XZ fractions in base-cell meters; Y is an offset from the exact surface.
    pub offset_m: [f64; 3],
    pub yaw_radians: f32,
    pub scale: f32,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentSourceCell {
    pub cell: ContentCellKey,
    pub field_resolution: u32,
    /// Row-major independent probability and binary exclusion rasters.
    pub density: Vec<u8>,
    pub exclusion: Vec<u8>,
    pub authored: Vec<ContentAuthoredInstance>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentSource {
    pub version: u32,
    pub dataset_id: String,
    pub terrain_grid_id: String,
    pub kind: ContentKind,
    pub cell_span: u32,
    pub recipe: ContentRecipe,
    pub prototypes: Vec<ContentPrototype>,
    pub rules: Vec<ContentScatterRule>,
    pub cells: Vec<ContentSourceCell>,
}
impl ContentSource {
    pub fn canonicalized(&self) -> Result<Self> {
        if self.version != CONTENT_VERSION {
            return Err(Error::Unsupported("content source version".into()));
        }
        canonical_uuid(&self.dataset_id)?;
        canonical_uuid(&self.terrain_grid_id)?;
        self.recipe.validate()?;
        ContentCellKey { x: 0, z: 0 }.bounds(self.cell_span)?;
        if self.prototypes.is_empty()
            || self.prototypes.len() > 256
            || self.rules.len() > 256
            || self.cells.len() > 4096
        {
            return Err(Error::BudgetExceeded("content source profile".into()));
        }
        let source_bytes = self
            .cells
            .iter()
            .try_fold(0_usize, |sum, c| {
                sum.checked_add(c.density.len())
                    .and_then(|sum| sum.checked_add(c.exclusion.len()))
                    .and_then(|sum| sum.checked_add(c.authored.len().saturating_mul(256)))
            })
            .ok_or_else(|| Error::BudgetExceeded("content source memory".into()))?;
        if source_bytes > MAX_CONTENT_SOURCE_BYTES {
            return Err(Error::BudgetExceeded("content source memory".into()));
        }
        let mut result = self.clone();
        result.prototypes.sort_by_key(|p| p.id);
        result.rules.sort_by_key(|r| r.id);
        result.cells.sort_by_key(|c| c.cell);
        let mut ids = BTreeSet::new();
        let mut slots = BTreeSet::new();
        for p in &result.prototypes {
            p.validate()?;
            if p.kind != self.kind || !ids.insert(p.id) || !slots.insert(&p.binding_slot) {
                return Err(invalid("content source prototypes"));
            }
        }
        let mut rule_ids = BTreeSet::new();
        let mut count = 0_u64;
        for r in &result.rules {
            if !rule_ids.insert(r.id)
                || !ids.contains(&r.prototype_id)
                || r.candidate_stride == 0
                || !self.cell_span.is_multiple_of(r.candidate_stride)
                || !(1..=16).contains(&r.slots_per_candidate)
                || !r.min_normal_y.is_finite()
                || !(0.0..=1.0).contains(&r.min_normal_y)
                || r.scale_range
                    .iter()
                    .any(|v| !v.is_finite() || !(0.0001..=10_000.0).contains(v))
                || r.scale_range[0] > r.scale_range[1]
            {
                return Err(invalid("invalid content scatter rule"));
            }
            count += u64::from(self.cell_span / r.candidate_stride).pow(2)
                * u64::from(r.slots_per_candidate);
        }
        if count > MAX_CANDIDATES_PER_CELL {
            return Err(Error::BudgetExceeded(
                "content candidate work per cell".into(),
            ));
        }
        if count * self.cells.len() as u64 > 64 * 1024 * 1024 {
            return Err(Error::BudgetExceeded(
                "content candidate work per bake".into(),
            ));
        }
        let mut cells = BTreeSet::new();
        let mut authored = BTreeSet::new();
        for c in &mut result.cells {
            let bounds = c.cell.bounds(self.cell_span)?;
            if !cells.insert(c.cell)
                || !(1..=256).contains(&c.field_resolution)
                || c.density.len() != (c.field_resolution as usize).pow(2)
                || c.exclusion.len() != c.density.len()
                || c.exclusion.iter().any(|v| *v > 1)
                || c.authored.len() > MAX_CONTENT_INSTANCES_PER_PAGE
            {
                return Err(invalid("content distribution cell"));
            }
            c.authored.sort_by(|a, b| a.id.cmp(&b.id));
            for a in &c.authored {
                canonical_uuid(&a.id)?;
                if !authored.insert(a.id.clone())
                    || !ids.contains(&a.prototype_id)
                    || !bounds.contains(a.position_base_cell[0], a.position_base_cell[1])
                    || a.offset_m.iter().any(|v| !v.is_finite())
                    || a.offset_m[0] < 0.0
                    || a.offset_m[2] < 0.0
                    || !a.yaw_radians.is_finite()
                    || !a.scale.is_finite()
                    || !(0.0001..=10_000.0).contains(&a.scale)
                {
                    return Err(invalid("content authored identity or cell ownership"));
                }
            }
        }
        Ok(result)
    }
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        bounded(bytes, MAX_CONTENT_SOURCE_BYTES)?;
        serde_json::from_slice::<Self>(bytes)?.canonicalized()
    }
    pub fn to_json(&self) -> Result<Vec<u8>> {
        let bytes = serde_json::to_vec(&self.canonicalized()?)?;
        bounded(&bytes, MAX_CONTENT_SOURCE_BYTES)?;
        Ok(bytes)
    }
}

#[derive(Clone, Debug)]
pub struct ContentBake {
    pub manifest: ContentManifest,
    pub pages: BTreeMap<ContentCellKey, Vec<u8>>,
    pub rebuilt_cells: Vec<ContentCellKey>,
    pub reused_cells: Vec<ContentCellKey>,
}

/// Full offline bake. A prior bake is only reused after authenticating its page
/// bytes and comparing exact local inputs, never by trusting a caller's dirty list.
pub fn bake_content(
    source: &ContentSource,
    terrain: &Dataset,
    previous: Option<&ContentBake>,
) -> Result<ContentBake> {
    let source = source.canonicalized()?;
    terrain.root.validate()?;
    if source.dataset_id != terrain.root.dataset_id
        || source.terrain_grid_id != terrain.root.grid_id
    {
        return Err(invalid("content/terrain identity mismatch"));
    }
    // URI relocation and visibility policy do not create a different object.
    // Stable prototype IDs/bindings and generation rules do affect identity.
    let semantic_prototypes: Vec<_> = source
        .prototypes
        .iter()
        .map(|p| (p.id, p.kind, &p.binding_slot, p.interactive))
        .collect();
    let recipe_hash = sha256_hex(&serde_json::to_vec(&(
        "myth-content-bake-v1",
        &source.recipe,
        &semantic_prototypes,
        &source.rules,
    ))?);
    let mut manifest = ContentManifest {
        version: CONTENT_VERSION,
        dataset_id: source.dataset_id.clone(),
        terrain_grid_id: source.terrain_grid_id.clone(),
        kind: source.kind,
        cell_span: source.cell_span,
        cell_size_m: terrain.root.grid.cell_size_m,
        recipe: source.recipe.clone(),
        recipe_hash,
        prototypes: source.prototypes.clone(),
        pages: Vec::new(),
    };
    manifest.validate()?;
    let mut result = ContentBake {
        manifest: manifest.clone(),
        pages: BTreeMap::new(),
        rebuilt_cells: Vec::new(),
        reused_cells: Vec::new(),
    };
    let mut bytes_total = 0;
    for cell in &source.cells {
        let surface = Surface::extract(terrain, cell.cell, source.cell_span)?;
        let surface_digest = surface.digest()?;
        let input_digest = sha256_hex(&serde_json::to_vec(&(
            &manifest.recipe_hash,
            cell,
            &surface_digest,
        ))?);
        let reused = previous
            .filter(|old| {
                #[allow(
                    clippy::float_cmp,
                    reason = "cached pages require exactly the same coordinate metric"
                )]
                let same_metric = old.manifest.cell_size_m == manifest.cell_size_m;
                old.manifest.recipe_hash == manifest.recipe_hash
                    && old.manifest.cell_span == manifest.cell_span
                    && old.manifest.dataset_id == manifest.dataset_id
                    && old.manifest.terrain_grid_id == manifest.terrain_grid_id
                    && same_metric
            })
            .and_then(|old| {
                old.manifest
                    .pages
                    .iter()
                    .find(|p| {
                        p.cell == cell.cell
                            && p.input_digest == input_digest
                            && p.surface_digest == surface_digest
                    })
                    .map(|p| (old, p))
            });
        let (page, bytes) = if let Some((old, reference)) = reused {
            let bytes = old
                .pages
                .get(&cell.cell)
                .ok_or_else(|| invalid("cached content page missing"))?;
            let page = ContentPage::from_json(bytes, &old.manifest, reference)?;
            result.reused_cells.push(cell.cell);
            (page, bytes.clone())
        } else {
            let page = bake_cell(&source, &manifest, cell, &surface, input_digest.clone())?;
            let bytes = page.to_json(&manifest)?;
            result.rebuilt_cells.push(cell.cell);
            (page, bytes)
        };
        bytes_total += bytes.len();
        if bytes_total > MAX_BAKE_BYTES {
            return Err(Error::BudgetExceeded("content bake total bytes".into()));
        }
        let digest = sha256_hex(&bytes);
        manifest.pages.push(ContentPageRef {
            cell: cell.cell,
            uri: format!("{digest}.myth-content-cell"),
            sha256: digest,
            bytes: bytes.len() as u64,
            instance_count: page.instances.len() as u32,
            input_digest,
            surface_digest,
        });
        result.pages.insert(cell.cell, bytes);
    }
    manifest.validate()?;
    result.manifest = manifest;
    Ok(result)
}

fn bake_cell(
    source: &ContentSource,
    manifest: &ContentManifest,
    cell: &ContentSourceCell,
    surface: &Surface,
    input_digest: String,
) -> Result<ContentPage> {
    let bounds = cell.cell.bounds(source.cell_span)?;
    let mut instances = Vec::new();
    for rule in &source.rules {
        for z in (bounds.min_z..bounds.max_z_exclusive).step_by(rule.candidate_stride as usize) {
            for x in (bounds.min_x..bounds.max_x_exclusive).step_by(rule.candidate_stride as usize)
            {
                for slot in 0..rule.slots_per_candidate {
                    let id = sha256_hex(&serde_json::to_vec(&(
                        "myth-content-candidate-v1",
                        &source.dataset_id,
                        &source.recipe.namespace,
                        source.recipe.version,
                        rule.id,
                        x,
                        z,
                        slot,
                    ))?);
                    let random = crate::sha256(&serde_json::to_vec(&(&id, source.recipe.seed))?);
                    let unit = |i: usize| {
                        f64::from(u32::from_le_bytes(
                            random[i..i + 4].try_into().expect("four bytes"),
                        )) / 4_294_967_296.0
                    };
                    // Fixed integer candidate lattice. Jitter stays strictly
                    // inside its half-open square and therefore its owner cell.
                    let dx = unit(0) * f64::from(rule.candidate_stride);
                    let dz = unit(4) * f64::from(rule.candidate_stride);
                    let local_x = (x - bounds.min_x) as f64 + dx;
                    let local_z = (z - bounds.min_z) as f64 + dz;
                    let fi = ((local_z / f64::from(source.cell_span)
                        * f64::from(cell.field_resolution)) as usize)
                        * cell.field_resolution as usize
                        + (local_x / f64::from(source.cell_span) * f64::from(cell.field_resolution))
                            as usize;
                    let chance = u32::from(cell.density[fi]) * u32::from(rule.density_multiplier);
                    let roll = u32::from_le_bytes(random[8..12].try_into().expect("four bytes"));
                    if cell.exclusion[fi] != 0
                        || u64::from(roll) * 65_025 >= u64::from(chance) * 4_294_967_296
                    {
                        continue;
                    }
                    let position = [x + dx.floor() as i64, z + dz.floor() as i64];
                    let fraction = [dx.fract(), dz.fract()];
                    let Some((height, normal)) = surface.sample(position, fraction)? else {
                        continue;
                    };
                    if normal[1] < rule.min_normal_y {
                        continue;
                    }
                    instances.push(ContentInstance {
                        object_id: id,
                        prototype_id: rule.prototype_id,
                        position_base_cell: position,
                        offset_m: [
                            fraction[0] * manifest.cell_size_m[0],
                            height,
                            fraction[1] * manifest.cell_size_m[1],
                        ],
                        normal,
                        yaw_radians: (unit(12) * std::f64::consts::TAU) as f32,
                        scale: rule.scale_range[0]
                            + (rule.scale_range[1] - rule.scale_range[0]) * unit(16) as f32,
                        authored: false,
                    });
                    if instances.len() > MAX_CONTENT_INSTANCES_PER_PAGE {
                        return Err(Error::BudgetExceeded("baked content instances".into()));
                    }
                }
            }
        }
    }
    for authored in &cell.authored {
        if authored.offset_m[0] >= manifest.cell_size_m[0]
            || authored.offset_m[2] >= manifest.cell_size_m[1]
        {
            return Err(invalid("authored offset must remain in its base cell"));
        }
        let fraction = [
            authored.offset_m[0] / manifest.cell_size_m[0],
            authored.offset_m[2] / manifest.cell_size_m[1],
        ];
        let (height, normal) = surface
            .sample(authored.position_base_cell, fraction)?
            .ok_or_else(|| invalid("authored content is over a terrain hole or outside"))?;
        let id = sha256_hex(&serde_json::to_vec(&(
            "myth-content-authored-v1",
            &source.dataset_id,
            &source.recipe.namespace,
            &authored.id,
        ))?);
        instances.push(ContentInstance {
            object_id: id,
            prototype_id: authored.prototype_id,
            position_base_cell: authored.position_base_cell,
            offset_m: [
                authored.offset_m[0],
                height + authored.offset_m[1],
                authored.offset_m[2],
            ],
            normal,
            yaw_radians: authored.yaw_radians,
            scale: authored.scale,
            authored: true,
        });
    }
    instances.sort_by(|a, b| a.object_id.cmp(&b.object_id));
    let page = ContentPage {
        version: CONTENT_VERSION,
        cell: cell.cell,
        input_digest,
        instances,
    };
    page.validate(manifest)?;
    Ok(page)
}

#[derive(Serialize)]
struct Surface {
    bounds: TileBounds,
    span: usize,
    metric: [f64; 2],
    quantum: f64,
    heights: Vec<i64>,
    coverage: Vec<u8>,
}
impl Surface {
    fn extract(terrain: &Dataset, cell: ContentCellKey, span: u32) -> Result<Self> {
        let bounds = cell.bounds(span)?;
        let n = i64::from(terrain.root.grid.tile_cells);
        let tb = terrain.root.base_tile_bounds;
        if bounds.min_x < tb.min_x * n
            || bounds.min_z < tb.min_z * n
            || bounds.max_x_exclusive > tb.max_x_exclusive * n
            || bounds.max_z_exclusive > tb.max_z_exclusive * n
        {
            return Err(invalid("content cell extends beyond terrain domain"));
        }
        let mut heights = Vec::with_capacity((span as usize + 1).pow(2));
        let mut coverage = Vec::with_capacity((span as usize).pow(2));
        for z in bounds.min_z..=bounds.max_z_exclusive {
            for x in bounds.min_x..=bounds.max_x_exclusive {
                let tx = x.div_euclid(n).min(tb.max_x_exclusive - 1);
                let tz = z.div_euclid(n).min(tb.max_z_exclusive - 1);
                let key = PageKey {
                    kind: HGHT,
                    coord: PageCoord {
                        lod: 0,
                        x: tx,
                        z: tz,
                    },
                };
                let Some(PagePayload::Height(h)) = terrain.pages.get(&key).map(|p| &p.payload)
                else {
                    return Err(invalid("content bake missing authoritative height page"));
                };
                let index = ((z - tz * n) * (n + 1) + (x - tx * n)) as usize;
                let value = *h
                    .ticks
                    .get(index)
                    .ok_or_else(|| invalid("content bake height dimensions"))?;
                if !(-MAX_ADDRESS..=MAX_ADDRESS).contains(&value) {
                    return Err(invalid("content bake height domain"));
                }
                heights.push(value);
            }
        }
        for z in bounds.min_z..bounds.max_z_exclusive {
            for x in bounds.min_x..bounds.max_x_exclusive {
                let tx = x.div_euclid(n);
                let tz = z.div_euclid(n);
                let key = PageKey {
                    kind: COVR,
                    coord: PageCoord {
                        lod: 0,
                        x: tx,
                        z: tz,
                    },
                };
                let Some(PagePayload::Coverage(c)) = terrain.pages.get(&key).map(|p| &p.payload)
                else {
                    return Err(invalid("content bake missing authoritative coverage page"));
                };
                let index = ((z - tz * n) * n + (x - tx * n)) as usize;
                let value = c
                    .cells
                    .get(index)
                    .ok_or_else(|| invalid("content bake coverage dimensions"))?;
                coverage.push(match value {
                    Coverage::Solid => 1,
                    Coverage::Hole => 2,
                    Coverage::Outside => 0,
                    Coverage::Mixed => {
                        return Err(invalid("content bake cannot sample mixed LOD0 coverage"));
                    }
                });
            }
        }
        Ok(Self {
            bounds,
            span: span as usize,
            metric: terrain.root.grid.cell_size_m,
            quantum: terrain.root.grid.height_quantum_m,
            heights,
            coverage,
        })
    }
    fn digest(&self) -> Result<String> {
        Ok(sha256_hex(&serde_json::to_vec(self)?))
    }
    fn sample(&self, position: [i64; 2], fraction: [f64; 2]) -> Result<Option<(f64, [f32; 3])>> {
        if !self.bounds.contains(position[0], position[1]) {
            return Err(invalid("content placement outside owner cell"));
        }
        let x = (position[0] - self.bounds.min_x) as usize;
        let z = (position[1] - self.bounds.min_z) as usize;
        if self.coverage[z * self.span + x] != 1 {
            return Ok(None);
        }
        let at = |dx, dz| self.heights[(z + dz) * (self.span + 1) + x + dx] as f64 * self.quantum;
        let h00 = at(0, 0);
        let h01 = at(0, 1);
        let h10 = at(1, 0);
        let h11 = at(1, 1);
        let (dx, dz) = if fraction[0] >= fraction[1] {
            (h10 - h00, h11 - h10)
        } else {
            (h11 - h01, h01 - h00)
        };
        let height = h00 + dx * fraction[0] + dz * fraction[1];
        let normal = [-dx / self.metric[0], 1.0, -dz / self.metric[1]];
        let length = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
        Ok(Some((height, normal.map(|v| (v / length) as f32))))
    }
}

/// Hash only local authoritative samples. An interior edit cannot invalidate
/// unrelated content cells merely because they share a terrain payload file.
pub fn content_surface_digest(
    terrain: &Dataset,
    cell: ContentCellKey,
    span: u32,
) -> Result<String> {
    Surface::extract(terrain, cell, span)?.digest()
}

/// Publish immutable hash-named pages and manifest, returning its absolute or
/// caller-relative path. The terrain root is published separately, last.
pub fn publish_content(bake: &ContentBake, directory: &Path) -> Result<PathBuf> {
    bake.manifest.validate()?;
    fs::create_dir_all(directory)?;
    for reference in &bake.manifest.pages {
        let bytes = bake
            .pages
            .get(&reference.cell)
            .ok_or_else(|| invalid("content bake page missing"))?;
        ContentPage::from_json(bytes, &bake.manifest, reference)?;
        let name = format!("{}.myth-content-cell", reference.sha256);
        if reference.uri != name {
            return Err(invalid("immutable content page URI must match hash"));
        }
        immutable(&directory.join(name), bytes)?;
    }
    let bytes = bake.manifest.to_json()?;
    let path = directory.join(format!("{}.myth-content", sha256_hex(&bytes)));
    immutable(&path, &bytes)?;
    Ok(path)
}
fn immutable(path: &Path, bytes: &[u8]) -> Result<()> {
    crate::cook::write_immutable(path, bytes).map(|_| ())
}

/// Strict local publication gate used by terrain `publish`: known content must
/// exist, authenticate, match this dataset, and have current local surface inputs.
pub fn validate_content_dependencies(terrain: &Dataset, parent: &Path) -> Result<()> {
    let mut total_bytes = 0_usize;
    for reference in &terrain.root.content_refs {
        if reference.kind == crate::linear_content::LINEAR_CONTENT_REF_KIND {
            crate::linear_content::validate_linear_dependency(terrain, parent, reference)?;
            continue;
        }
        if reference.kind != CONTENT_REF_KIND || reference.version != CONTENT_VERSION {
            return Err(Error::Unsupported(
                "unknown content dependency rewrite rules".into(),
            ));
        }
        let path = local_path(parent, &reference.uri)?;
        let bytes = read_bounded(&path, MAX_CONTENT_MANIFEST_BYTES)?;
        if sha256_hex(&bytes) != reference.sha256 {
            return Err(invalid("content manifest reference hash mismatch"));
        }
        let manifest = ContentManifest::from_json(&bytes)?;
        #[allow(
            clippy::float_cmp,
            reason = "published content must retain the exact terrain coordinate metric"
        )]
        let same_metric = manifest.cell_size_m == terrain.root.grid.cell_size_m;
        if manifest.dataset_id != terrain.root.dataset_id
            || manifest.terrain_grid_id != terrain.root.grid_id
            || !same_metric
            || manifest.recipe.namespace != reference.id
            || manifest.bounds()? != reference.bounds_base_cells
        {
            return Err(invalid("content manifest terrain binding mismatch"));
        }
        let folder = path.parent().unwrap_or(parent);
        let mut identities = BTreeSet::new();
        for page in &manifest.pages {
            total_bytes = total_bytes
                .checked_add(page.bytes as usize)
                .filter(|v| *v <= MAX_BAKE_BYTES)
                .ok_or_else(|| Error::BudgetExceeded("offline content dependency bytes".into()))?;
            let bytes = read_bounded(&local_path(folder, &page.uri)?, MAX_CONTENT_PAGE_BYTES)?;
            let decoded = ContentPage::from_json(&bytes, &manifest, page)?;
            for instance in decoded.instances {
                if !identities.insert(parse_digest(&instance.object_id)?) {
                    return Err(invalid("duplicate content identity across cells"));
                }
            }
            if content_surface_digest(terrain, page.cell, manifest.cell_span)?
                != page.surface_digest
            {
                return Err(invalid(
                    "stale content surface inputs; rebake before terrain publication",
                ));
            }
        }
    }
    Ok(())
}
fn local_path(parent: &Path, uri: &str) -> Result<PathBuf> {
    let path = Path::new(uri);
    if uri.contains("://")
        || path.is_absolute()
        || path
            .components()
            .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        return Err(invalid(
            "offline content dependencies must be relative local paths without traversal",
        ));
    }
    Ok(parent.join(path))
}
fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    if file.metadata()?.len() > max as u64 {
        return Err(Error::BudgetExceeded("content file bytes".into()));
    }
    let mut bytes = Vec::new();
    file.take(max as u64 + 1).read_to_end(&mut bytes)?;
    bounded(&bytes, max)?;
    Ok(bytes)
}
pub(crate) fn write_content_immutable(path: &Path, bytes: &[u8]) -> Result<()> {
    immutable(path, bytes)
}
pub(crate) fn content_local_path(parent: &Path, uri: &str) -> Result<PathBuf> {
    local_path(parent, uri)
}
pub(crate) fn read_content_bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    read_bounded(path, max)
}
