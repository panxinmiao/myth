//! P8 author-owned linear composition. Roads/river beds modify normalized
//! samples; bridge decks, water and cave walls remain independent geometry.
//! Region clipping never creates a new author identity.
use crate::{
    ContentRef, Error, HGHT, MAX_ADDRESS, PageCoord, PagePayload, Result, TileBounds, WGHT,
    content::ContentCellKey,
    cook::{Dataset, SampleInput, export_samples, import_samples},
    encode_page_payload,
    error::invalid,
    parse_digest, sha256, sha256_hex,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

pub const LINEAR_CONTENT_VERSION: u32 = 1;
pub const LINEAR_CONTENT_REF_KIND: &str = "myth.linear-content";
pub const MAX_LINEAR_JSON_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_LINEAR_PAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_VERTICES: usize = 262_144;
const MAX_WORK: u64 = 32 * 1024 * 1024;

pub type LinearRegionKey = ContentCellKey;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearKind {
    Road,
    River,
    Bridge,
    CaveWall,
}
/// Stable application-state identity for all Region fragments of one author.
/// Editing/upgrading the source is checked separately by its manifest digest.
pub fn linear_object_id(namespace: &str, author_id: &str) -> Result<String> {
    uuid(namespace)?;
    uuid(author_id)?;
    Ok(sha256_hex(&serde_json::to_vec(&(
        "myth-linear-author-v1",
        namespace,
        author_id,
    ))?))
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearPoint {
    #[serde(with = "crate::content::decimal_i64_pair")]
    pub base_cell: [i64; 2],
    pub offset_m: [f64; 3],
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearFeature {
    pub id: String,
    pub kind: LinearKind,
    pub points: Vec<LinearPoint>,
    pub width_m: f64,
    pub shoulder_m: f64,
    pub bed_depth_m: f64,
    pub wall_height_m: f64,
    pub layer_id: Option<u32>,
    pub binding_slot: String,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearContentSource {
    pub version: u32,
    pub dataset_id: String,
    pub terrain_grid_id: String,
    pub namespace: String,
    pub features: Vec<LinearFeature>,
}
fn uuid(value: &str) -> Result<()> {
    let parsed =
        ::uuid::Uuid::parse_str(value).map_err(|_| invalid("linear identity must be UUID"))?;
    if parsed.is_nil() || parsed.to_string() != value {
        return Err(invalid("linear identity must be canonical nonnil UUID"));
    }
    Ok(())
}
impl LinearContentSource {
    pub fn canonicalized(&self) -> Result<Self> {
        if self.version != LINEAR_CONTENT_VERSION {
            return Err(Error::Unsupported("linear source version".into()));
        }
        uuid(&self.dataset_id)?;
        uuid(&self.terrain_grid_id)?;
        uuid(&self.namespace)?;
        if self.features.len() > 1024 {
            return Err(Error::BudgetExceeded("linear feature count".into()));
        }
        let mut result = self.clone();
        result.features.sort_by(|a, b| a.id.cmp(&b.id));
        let mut ids = BTreeSet::new();
        let mut points = 0;
        for feature in &result.features {
            uuid(&feature.id)?;
            points += feature.points.len();
            if !ids.insert(&feature.id)
                || !(2..=4096).contains(&feature.points.len())
                || points > 16_384
                || feature.binding_slot.is_empty()
                || feature.binding_slot.len() > 256
                || [
                    feature.width_m,
                    feature.shoulder_m,
                    feature.bed_depth_m,
                    feature.wall_height_m,
                ]
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=4096.0).contains(v))
            {
                return Err(invalid("linear feature profile"));
            }
            let valid = match feature.kind {
                LinearKind::Road => {
                    feature.width_m > 0.0
                        && feature.bed_depth_m == 0.0
                        && feature.wall_height_m == 0.0
                }
                LinearKind::River => {
                    feature.width_m > 0.0
                        && feature.bed_depth_m > 0.0
                        && feature.wall_height_m == 0.0
                }
                LinearKind::Bridge => {
                    feature.width_m > 0.0
                        && feature.shoulder_m == 0.0
                        && feature.bed_depth_m == 0.0
                        && feature.wall_height_m == 0.0
                        && feature.layer_id.is_none()
                }
                LinearKind::CaveWall => {
                    feature.width_m == 0.0
                        && feature.shoulder_m == 0.0
                        && feature.bed_depth_m == 0.0
                        && feature.wall_height_m > 0.0
                        && feature.layer_id.is_none()
                }
            };
            if !valid {
                return Err(invalid("linear kind uses incompatible bake parameters"));
            }
            for point in &feature.points {
                if point
                    .base_cell
                    .iter()
                    .any(|v| !(-MAX_ADDRESS..=MAX_ADDRESS).contains(v))
                    || point
                        .offset_m
                        .iter()
                        .any(|v| !v.is_finite() || v.abs() > MAX_ADDRESS as f64)
                    || point.offset_m[0] < 0.0
                    || point.offset_m[2] < 0.0
                {
                    return Err(invalid("linear author point"));
                }
            }
        }
        Ok(result)
    }
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        limit(bytes, MAX_LINEAR_JSON_BYTES)?;
        serde_json::from_slice::<Self>(bytes)?.canonicalized()
    }
    pub fn to_json(&self) -> Result<Vec<u8>> {
        let bytes = serde_json::to_vec(&self.canonicalized()?)?;
        limit(&bytes, MAX_LINEAR_JSON_BYTES)?;
        Ok(bytes)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearMesh {
    pub author_id: String,
    pub source_segment: u32,
    pub kind: LinearKind,
    pub binding_slot: String,
    pub collidable: bool,
    #[serde(with = "crate::content::decimal_i64_pair")]
    pub origin_base_cell: [i64; 2],
    pub origin_height_m: f64,
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearRegionPage {
    pub version: u32,
    pub region: LinearRegionKey,
    pub meshes: Vec<LinearMesh>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearPageRef {
    pub region: LinearRegionKey,
    pub uri: String,
    pub sha256: String,
    #[serde(with = "crate::decimal_u64")]
    pub bytes: u64,
    pub terrain_digest: String,
    pub vertex_count: u32,
    pub triangle_count: u32,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearManifest {
    pub version: u32,
    pub dataset_id: String,
    pub terrain_grid_id: String,
    pub namespace: String,
    pub source_sha256: String,
    pub region_span: u32,
    pub cell_size_m: [f64; 2],
    pub pages: Vec<LinearPageRef>,
}
impl LinearManifest {
    pub fn validate(&self) -> Result<()> {
        if self.version != LINEAR_CONTENT_VERSION {
            return Err(Error::Unsupported("linear manifest version".into()));
        }
        uuid(&self.dataset_id)?;
        uuid(&self.terrain_grid_id)?;
        uuid(&self.namespace)?;
        parse_digest(&self.source_sha256)?;
        if self.region_span == 0
            || self.region_span > 1_048_576
            || !self.region_span.is_power_of_two()
            || self
                .cell_size_m
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0 || *v * f64::from(self.region_span) > 16_384.0)
            || self.pages.len() > 65_536
        {
            return Err(invalid("linear manifest profile"));
        }
        let mut prev = None;
        for page in &self.pages {
            region_bounds(page.region, self.region_span)?;
            if prev.is_some_and(|p| p >= page.region)
                || page.uri.is_empty()
                || page.uri.len() > 16_384
                || page.bytes == 0
                || page.bytes > MAX_LINEAR_PAGE_BYTES as u64
                || page.vertex_count as usize > MAX_VERTICES
                || page.triangle_count as usize > MAX_VERTICES
            {
                return Err(invalid("linear page directory"));
            }
            parse_digest(&page.sha256)?;
            parse_digest(&page.terrain_digest)?;
            prev = Some(page.region);
        }
        Ok(())
    }
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        limit(bytes, MAX_LINEAR_JSON_BYTES)?;
        let value: Self = serde_json::from_slice(bytes)?;
        value.validate()?;
        Ok(value)
    }
    pub fn to_json(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec(self)?;
        limit(&bytes, MAX_LINEAR_JSON_BYTES)?;
        Ok(bytes)
    }
    pub fn bounds(&self) -> Result<TileBounds> {
        let first = self
            .pages
            .first()
            .ok_or_else(|| invalid("empty linear content has no bounds"))?;
        self.pages.iter().skip(1).try_fold(
            region_bounds(first.region, self.region_span)?,
            |a, p| {
                let b = region_bounds(p.region, self.region_span)?;
                Ok(TileBounds {
                    min_x: a.min_x.min(b.min_x),
                    min_z: a.min_z.min(b.min_z),
                    max_x_exclusive: a.max_x_exclusive.max(b.max_x_exclusive),
                    max_z_exclusive: a.max_z_exclusive.max(b.max_z_exclusive),
                })
            },
        )
    }
    pub fn content_ref(&self, uri: String) -> Result<ContentRef> {
        Ok(ContentRef {
            id: self.namespace.clone(),
            kind: LINEAR_CONTENT_REF_KIND.into(),
            version: LINEAR_CONTENT_VERSION,
            required: true,
            uri,
            sha256: sha256_hex(&self.to_json()?),
            bounds_base_cells: self.bounds()?,
        })
    }
}
impl LinearRegionPage {
    pub fn validate(&self, manifest: &LinearManifest) -> Result<()> {
        if self.version != LINEAR_CONTENT_VERSION {
            return Err(Error::Unsupported("linear region page version".into()));
        }
        let bounds = region_bounds(self.region, manifest.region_span)?;
        let mut count = 0;
        let mut fragments = BTreeSet::new();
        for mesh in &self.meshes {
            uuid(&mesh.author_id)?;
            count += mesh.vertices.len();
            if mesh.vertices.len() != mesh.normals.len()
                || mesh.vertices.is_empty()
                || mesh.indices.is_empty()
                || mesh.source_segment >= 4095
                || !fragments.insert((&mesh.author_id, mesh.source_segment))
                || mesh.indices.len() % 3 != 0
                || count > MAX_VERTICES
                || mesh.indices.len() > MAX_VERTICES * 3
                || mesh
                    .indices
                    .iter()
                    .any(|i| *i as usize >= mesh.vertices.len())
                || mesh.origin_base_cell != [bounds.min_x, bounds.min_z]
                || !mesh.origin_height_m.is_finite()
                || mesh.origin_height_m.abs() > MAX_ADDRESS as f64
                || mesh.binding_slot.is_empty()
                || mesh.binding_slot.len() > 256
                || mesh.collidable != matches!(mesh.kind, LinearKind::Bridge | LinearKind::CaveWall)
            {
                return Err(invalid("linear mesh profile"));
            }
            for (vertex, normal) in mesh.vertices.iter().zip(&mesh.normals) {
                if vertex.iter().chain(normal).any(|v| !v.is_finite())
                    || vertex[0] < -0.001
                    || vertex[2] < -0.001
                    || f64::from(vertex[0])
                        > f64::from(manifest.region_span) * manifest.cell_size_m[0] + 0.001
                    || f64::from(vertex[2])
                        > f64::from(manifest.region_span) * manifest.cell_size_m[1] + 0.001
                    || (normal.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() > 0.001
                {
                    return Err(invalid(
                        "linear mesh vertices outside owner region or invalid normals",
                    ));
                }
            }
            // A vertical face exactly on a Region's maximum edge belongs to
            // the next half-open Region. Shared boundary vertices are legal;
            // duplicate nonzero-area wall faces are not.
            let max_x = (f64::from(manifest.region_span) * manifest.cell_size_m[0]) as f32;
            let max_z = (f64::from(manifest.region_span) * manifest.cell_size_m[1]) as f32;
            for triangle in mesh.indices.chunks_exact(3) {
                #[allow(
                    clippy::float_cmp,
                    reason = "half-open ownership rejects only faces exactly on the clipped boundary"
                )]
                let on_maximum_edge = triangle
                    .iter()
                    .all(|i| mesh.vertices[*i as usize][0] == max_x)
                    || triangle
                        .iter()
                        .all(|i| mesh.vertices[*i as usize][2] == max_z);
                if on_maximum_edge {
                    return Err(invalid(
                        "linear boundary face belongs to the next half-open region",
                    ));
                }
            }
        }
        Ok(())
    }
    pub fn to_json(&self, manifest: &LinearManifest) -> Result<Vec<u8>> {
        self.validate(manifest)?;
        let bytes = serde_json::to_vec(self)?;
        limit(&bytes, MAX_LINEAR_PAGE_BYTES)?;
        Ok(bytes)
    }
    pub fn from_json(
        bytes: &[u8],
        manifest: &LinearManifest,
        reference: &LinearPageRef,
    ) -> Result<Self> {
        limit(bytes, MAX_LINEAR_PAGE_BYTES)?;
        if bytes.len() as u64 != reference.bytes || sha256_hex(bytes) != reference.sha256 {
            return Err(invalid("linear region hash or length mismatch"));
        }
        let page: Self = serde_json::from_slice(bytes)?;
        page.validate(manifest)?;
        if page.region != reference.region {
            return Err(invalid("linear region directory mismatch"));
        }
        if page.meshes.iter().map(|m| m.vertices.len()).sum::<usize>()
            != reference.vertex_count as usize
            || page
                .meshes
                .iter()
                .map(|m| m.indices.len() / 3)
                .sum::<usize>()
                != reference.triangle_count as usize
        {
            return Err(invalid("linear region geometry counts mismatch"));
        }
        Ok(page)
    }
}
#[derive(Clone, Debug, Default)]
pub struct LinearBakeImpact {
    pub height_tiles: BTreeSet<PageCoord>,
    pub weight_tiles: BTreeSet<PageCoord>,
    pub geometry_regions: BTreeSet<LinearRegionKey>,
}
#[derive(Clone, Debug)]
pub struct LinearContentBake {
    pub terrain: Dataset,
    pub manifest: LinearManifest,
    pub pages: BTreeMap<LinearRegionKey, LinearRegionPage>,
    pub impact: LinearBakeImpact,
}

/// Deterministic UUID ordering defines overlap precedence. Each feature has a
/// single author-owned polyline; regions receive clipped render/collision data.
pub fn bake_linear_content(
    terrain: &Dataset,
    source: &LinearContentSource,
) -> Result<LinearContentBake> {
    let source = source.canonicalized()?;
    if source.dataset_id != terrain.root.dataset_id
        || source.terrain_grid_id != terrain.root.grid_id
    {
        return Err(invalid("linear source terrain identity mismatch"));
    }
    let mut input = export_samples(terrain)?;
    let metric = input.cell_size_m;
    let region_span = input
        .tile_cells
        .checked_shl(input.region_lod)
        .ok_or_else(|| invalid("linear region span overflow"))?;
    let mut manifest = LinearManifest {
        version: LINEAR_CONTENT_VERSION,
        dataset_id: source.dataset_id.clone(),
        terrain_grid_id: source.terrain_grid_id.clone(),
        namespace: source.namespace.clone(),
        source_sha256: sha256_hex(&source.to_json()?),
        region_span,
        cell_size_m: metric,
        pages: Vec::new(),
    };
    manifest.validate()?;
    let mut work = 0_u64;
    for feature in &source.features {
        let points = local_points(feature, metric)?;
        if matches!(feature.kind, LinearKind::Road | LinearKind::River) {
            apply_samples(&mut input, feature, &points, &mut work)?;
        }
    }
    let mut modified = import_samples(&input)?;
    modified
        .root
        .content_refs
        .clone_from(&terrain.root.content_refs);
    modified
        .root
        .extensions
        .clone_from(&terrain.root.extensions);
    let mut impact = LinearBakeImpact::default();
    for (key, page) in &modified.pages {
        if terrain
            .pages
            .get(key)
            .is_none_or(|old| old.payload != page.payload)
        {
            if key.kind == HGHT {
                impact.height_tiles.insert(key.coord);
            } else if key.kind == WGHT {
                impact.weight_tiles.insert(key.coord);
            }
        }
    }
    let mut pages: BTreeMap<LinearRegionKey, LinearRegionPage> = BTreeMap::new();
    for feature in &source.features {
        build_feature_meshes(
            &input,
            feature,
            &local_points(feature, metric)?,
            region_span,
            &mut pages,
            &mut work,
        )?;
    }
    let mut total = 0_usize;
    for (&region, page) in &pages {
        let bytes = page.to_json(&manifest)?;
        total += bytes.len();
        if total > 512 * 1024 * 1024 {
            return Err(Error::BudgetExceeded("linear bake output bytes".into()));
        }
        let digest = sha256_hex(&bytes);
        manifest.pages.push(LinearPageRef {
            region,
            uri: format!("{digest}.myth-linear-region"),
            sha256: digest,
            bytes: bytes.len() as u64,
            terrain_digest: region_terrain_digest(&modified, region, region_span)?,
            vertex_count: page.meshes.iter().map(|m| m.vertices.len() as u32).sum(),
            triangle_count: page
                .meshes
                .iter()
                .map(|m| (m.indices.len() / 3) as u32)
                .sum(),
        });
        impact.geometry_regions.insert(region);
    }
    manifest.validate()?;
    Ok(LinearContentBake {
        terrain: modified,
        manifest,
        pages,
        impact,
    })
}
fn local_points(feature: &LinearFeature, metric: [f64; 2]) -> Result<Vec<[f64; 3]>> {
    let anchor = feature.points[0].base_cell;
    let mut result = Vec::new();
    for p in &feature.points {
        if p.offset_m[0] >= metric[0] || p.offset_m[2] >= metric[1] {
            return Err(invalid("linear point offset outside base cell"));
        }
        let point = [
            (p.base_cell[0] - anchor[0]) as f64 * metric[0] + p.offset_m[0],
            p.offset_m[1],
            (p.base_cell[1] - anchor[1]) as f64 * metric[1] + p.offset_m[2],
        ];
        if point[0].abs() > 1_000_000.0 || point[2].abs() > 1_000_000.0 {
            return Err(Error::BudgetExceeded(
                "linear feature extent exceeds 1000 km profile".into(),
            ));
        }
        if let Some(previous) = result.last() {
            let previous: &[f64; 3] = previous;
            let d = (point[0] - previous[0]).hypot(point[2] - previous[2]);
            if d < 0.001 {
                return Err(invalid(
                    "linear consecutive points need nonzero horizontal segment",
                ));
            }
        }
        result.push(point);
    }
    Ok(result)
}
fn charge(work: &mut u64, n: u64) -> Result<()> {
    *work = work
        .checked_add(n)
        .filter(|v| *v <= MAX_WORK)
        .ok_or_else(|| Error::BudgetExceeded("linear bake work".into()))?;
    Ok(())
}
fn apply_samples(
    input: &mut SampleInput,
    feature: &LinearFeature,
    points: &[[f64; 3]],
    work: &mut u64,
) -> Result<()> {
    let nx = input.tile_count[0] as usize * input.tile_cells as usize;
    let nz = input.tile_count[1] as usize * input.tile_cells as usize;
    let wx = input.tile_count[0] as usize * input.weight_cells as usize;
    let wz = input.tile_count[1] as usize * input.weight_cells as usize;
    let anchor = feature.points[0].base_cell;
    let terrain_origin = [
        input.tile_origin[0] * i64::from(input.tile_cells),
        input.tile_origin[1] * i64::from(input.tile_cells),
    ];
    let radius = feature.width_m * 0.5 + feature.shoulder_m;
    let bounds = bounds_xz(points, radius);
    let relative_origin = [
        (terrain_origin[0] - anchor[0]) as f64 * input.cell_size_m[0],
        (terrain_origin[1] - anchor[1]) as f64 * input.cell_size_m[1],
    ];
    let lo = [
        ((bounds[0] - relative_origin[0]) / input.cell_size_m[0])
            .ceil()
            .max(0.) as usize,
        ((bounds[1] - relative_origin[1]) / input.cell_size_m[1])
            .ceil()
            .max(0.) as usize,
    ];
    let hi = [
        ((bounds[2] - relative_origin[0]) / input.cell_size_m[0])
            .floor()
            .max(0.)
            .min(nx as f64) as usize,
        ((bounds[3] - relative_origin[1]) / input.cell_size_m[1])
            .floor()
            .max(0.)
            .min(nz as f64) as usize,
    ];
    if lo[0] <= hi[0] && lo[1] <= hi[1] {
        charge(
            work,
            ((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * points.len()) as u64,
        )?;
        for z in lo[1]..=hi[1] {
            for x in lo[0]..=hi[0] {
                let p = [
                    relative_origin[0] + x as f64 * input.cell_size_m[0],
                    relative_origin[1] + z as f64 * input.cell_size_m[1],
                ];
                let (distance, height) = closest(points, p);
                let blend = influence(distance, feature.width_m * 0.5, feature.shoulder_m);
                if blend > 0.0 {
                    let target = height
                        - if feature.kind == LinearKind::River {
                            feature.bed_depth_m
                        } else {
                            0.0
                        };
                    let value = &mut input.heights_m[z * (nx + 1) + x];
                    *value += (target - *value) * blend;
                }
            }
        }
    }
    if let Some(layer_id) = feature.layer_id {
        let layer = input
            .layers
            .iter()
            .position(|l| l.id == layer_id)
            .ok_or_else(|| invalid("linear material layer ID is missing"))?;
        let weight_step = [
            input.cell_size_m[0] * f64::from(input.tile_cells) / f64::from(input.weight_cells),
            input.cell_size_m[1] * f64::from(input.tile_cells) / f64::from(input.weight_cells),
        ];
        let lo = [
            ((bounds[0] - relative_origin[0]) / weight_step[0])
                .ceil()
                .max(0.) as usize,
            ((bounds[1] - relative_origin[1]) / weight_step[1])
                .ceil()
                .max(0.) as usize,
        ];
        let hi = [
            ((bounds[2] - relative_origin[0]) / weight_step[0])
                .floor()
                .max(0.)
                .min(wx as f64) as usize,
            ((bounds[3] - relative_origin[1]) / weight_step[1])
                .floor()
                .max(0.)
                .min(wz as f64) as usize,
        ];
        if lo[0] <= hi[0] && lo[1] <= hi[1] {
            charge(
                work,
                ((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * points.len()) as u64,
            )?;
            let plane = (wx + 1) * (wz + 1);
            for z in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    let (distance, _) = closest(
                        points,
                        [
                            relative_origin[0] + x as f64 * weight_step[0],
                            relative_origin[1] + z as f64 * weight_step[1],
                        ],
                    );
                    let blend = influence(distance, feature.width_m * 0.5, feature.shoulder_m);
                    if blend > 0.0 {
                        let index = z * (wx + 1) + x;
                        let mut sum = 0_u16;
                        for l in 0..input.layers.len() {
                            if l != layer {
                                let value = (f64::from(input.weights[l * plane + index])
                                    * (1. - blend))
                                    .floor() as u8;
                                input.weights[l * plane + index] = value;
                                sum += u16::from(value);
                            }
                        }
                        input.weights[layer * plane + index] = (255 - sum) as u8;
                    }
                }
            }
        }
    }
    Ok(())
}
fn closest(points: &[[f64; 3]], p: [f64; 2]) -> (f64, f64) {
    let mut best = (f64::INFINITY, 0.0);
    for segment in points.windows(2) {
        let a = segment[0];
        let b = segment[1];
        let dx = b[0] - a[0];
        let dz = b[2] - a[2];
        let t = (((p[0] - a[0]) * dx + (p[1] - a[2]) * dz) / (dx * dx + dz * dz)).clamp(0., 1.);
        let distance = (p[0] - a[0] - t * dx).hypot(p[1] - a[2] - t * dz);
        if distance < best.0 {
            best = (distance, a[1] + t * (b[1] - a[1]));
        }
    }
    best
}
fn influence(distance: f64, half: f64, shoulder: f64) -> f64 {
    if distance <= half {
        1.0
    } else if shoulder > 0.0 {
        (1.0 - (distance - half) / shoulder).clamp(0., 1.)
    } else {
        0.0
    }
}
fn bounds_xz(points: &[[f64; 3]], radius: f64) -> [f64; 4] {
    points.iter().fold(
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
        |b, p| {
            [
                b[0].min(p[0] - radius),
                b[1].min(p[2] - radius),
                b[2].max(p[0] + radius),
                b[3].max(p[2] + radius),
            ]
        },
    )
}

fn build_feature_meshes(
    input: &SampleInput,
    feature: &LinearFeature,
    points: &[[f64; 3]],
    span: u32,
    pages: &mut BTreeMap<LinearRegionKey, LinearRegionPage>,
    work: &mut u64,
) -> Result<()> {
    let anchor = feature.points[0].base_cell;
    let metric = input.cell_size_m;
    let terrain_min = [
        input.tile_origin[0] * i64::from(input.tile_cells),
        input.tile_origin[1] * i64::from(input.tile_cells),
    ];
    let terrain_max = [
        terrain_min[0] + i64::from(input.tile_count[0]) * i64::from(input.tile_cells),
        terrain_min[1] + i64::from(input.tile_count[1]) * i64::from(input.tile_cells),
    ];
    let domain = [
        (terrain_min[0] - anchor[0]) as f64 * metric[0],
        (terrain_min[1] - anchor[1]) as f64 * metric[1],
        (terrain_max[0] - anchor[0]) as f64 * metric[0],
        (terrain_max[1] - anchor[1]) as f64 * metric[1],
    ];
    let edges: Vec<([f64; 3], [f64; 3])> = points
        .iter()
        .enumerate()
        .map(|(index, &p)| {
            if feature.kind == LinearKind::CaveWall {
                return (p, [p[0], p[1] + feature.wall_height_m, p[2]]);
            }
            let direction = |a: [f64; 3], b: [f64; 3]| {
                let dx = b[0] - a[0];
                let dz = b[2] - a[2];
                let length = dx.hypot(dz);
                [-dz / length, dx / length]
            };
            let before = direction(points[index.saturating_sub(1)], points[index.max(1)]);
            let after = direction(
                points[index.min(points.len() - 2)],
                points[(index + 1).min(points.len() - 1)],
            );
            let sum = [before[0] + after[0], before[1] + after[1]];
            let length = sum[0].hypot(sum[1]);
            let normal = if length > 1e-6 {
                [sum[0] / length, sum[1] / length]
            } else {
                after
            };
            let dot = (normal[0] * after[0] + normal[1] * after[1]).abs().max(0.5);
            let half = feature.width_m * 0.5 / dot;
            let y = p[1]
                + if feature.kind == LinearKind::Road {
                    0.02
                } else {
                    0.0
                };
            (
                [p[0] + normal[0] * half, y, p[2] + normal[1] * half],
                [p[0] - normal[0] * half, y, p[2] - normal[1] * half],
            )
        })
        .collect();
    for (segment, edge) in edges.windows(2).enumerate() {
        let triangles = [
            [edge[0].0, edge[1].0, edge[1].1],
            [edge[0].0, edge[1].1, edge[0].1],
        ];
        for triangle in triangles {
            let polygon = clip_rect(triangle.to_vec(), domain);
            if polygon.len() < 3 {
                continue;
            }
            let pieces = if feature.kind == LinearKind::Road {
                clip_solid_cells(input, anchor, &polygon, work)?
            } else {
                vec![polygon]
            };
            for piece in pieces {
                let bounds = bounds_xz(&piece, 0.0);
                let lo = [
                    (anchor[0] + (bounds[0] / metric[0]).floor() as i64)
                        .div_euclid(i64::from(span)),
                    (anchor[1] + (bounds[1] / metric[1]).floor() as i64)
                        .div_euclid(i64::from(span)),
                ];
                let hi = [
                    (anchor[0] + (bounds[2] / metric[0]).floor() as i64)
                        .div_euclid(i64::from(span)),
                    (anchor[1] + (bounds[3] / metric[1]).floor() as i64)
                        .div_euclid(i64::from(span)),
                ];
                charge(work, ((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1)) as u64)?;
                for z in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let key = LinearRegionKey { x, z };
                        let region = region_bounds(key, span)?;
                        let r = [
                            (region.min_x - anchor[0]) as f64 * metric[0],
                            (region.min_z - anchor[1]) as f64 * metric[1],
                            (region.max_x_exclusive - anchor[0]) as f64 * metric[0],
                            (region.max_z_exclusive - anchor[1]) as f64 * metric[1],
                        ];
                        let clipped = clip_rect(piece.clone(), r);
                        if clipped.len() < 3 {
                            continue;
                        }
                        for i in 1..clipped.len() - 1 {
                            let mut vertices = [clipped[0], clipped[i], clipped[i + 1]];
                            let mut normal = triangle_normal(vertices);
                            if normal.iter().any(|v| !v.is_finite()) {
                                continue;
                            }
                            if feature.kind != LinearKind::CaveWall && normal[1] < 0.0 {
                                vertices.swap(1, 2);
                                normal = normal.map(|v| -v);
                            }
                            let page = pages.entry(key).or_insert_with(|| LinearRegionPage {
                                version: LINEAR_CONTENT_VERSION,
                                region: key,
                                meshes: Vec::new(),
                            });
                            let mesh_index = page.meshes.iter().position(|m| {
                                m.author_id == feature.id && m.source_segment == segment as u32
                            });
                            let mesh = if let Some(index) = mesh_index {
                                &mut page.meshes[index]
                            } else {
                                page.meshes.push(LinearMesh {
                                    author_id: feature.id.clone(),
                                    source_segment: segment as u32,
                                    kind: feature.kind,
                                    binding_slot: feature.binding_slot.clone(),
                                    collidable: matches!(
                                        feature.kind,
                                        LinearKind::Bridge | LinearKind::CaveWall
                                    ),
                                    origin_base_cell: [region.min_x, region.min_z],
                                    origin_height_m: feature.points[0].offset_m[1],
                                    vertices: Vec::new(),
                                    normals: Vec::new(),
                                    indices: Vec::new(),
                                });
                                page.meshes.last_mut().expect("mesh inserted")
                            };
                            if mesh.vertices.len() + 3 > MAX_VERTICES {
                                return Err(Error::BudgetExceeded("linear region vertices".into()));
                            }
                            let base = mesh.vertices.len() as u32;
                            for p in vertices {
                                mesh.vertices.push([
                                    (p[0] - r[0]) as f32,
                                    (p[1] - mesh.origin_height_m) as f32,
                                    (p[2] - r[1]) as f32,
                                ]);
                                mesh.normals.push(normal.map(|v| v as f32));
                            }
                            mesh.indices.extend([base, base + 1, base + 2]);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
fn clip_solid_cells(
    input: &SampleInput,
    anchor: [i64; 2],
    polygon: &[[f64; 3]],
    work: &mut u64,
) -> Result<Vec<Vec<[f64; 3]>>> {
    let metric = input.cell_size_m;
    let b = bounds_xz(polygon, 0.0);
    let nx = i64::from(input.tile_count[0]) * i64::from(input.tile_cells);
    let nz = i64::from(input.tile_count[1]) * i64::from(input.tile_cells);
    let origin = [
        input.tile_origin[0] * i64::from(input.tile_cells),
        input.tile_origin[1] * i64::from(input.tile_cells),
    ];
    let lo = [
        (anchor[0] + (b[0] / metric[0]).floor() as i64).max(origin[0]),
        (anchor[1] + (b[1] / metric[1]).floor() as i64).max(origin[1]),
    ];
    let hi = [
        (anchor[0] + (b[2] / metric[0]).floor() as i64).min(origin[0] + nx - 1),
        (anchor[1] + (b[3] / metric[1]).floor() as i64).min(origin[1] + nz - 1),
    ];
    let mut output = Vec::new();
    if lo[0] > hi[0] || lo[1] > hi[1] {
        return Ok(output);
    }
    charge(work, ((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1)) as u64)?;
    for z in lo[1]..=hi[1] {
        for x in lo[0]..=hi[0] {
            let cell = ((z - origin[1]) * nx + x - origin[0]) as usize;
            if input.coverage.get(cell).copied().unwrap_or(0) != 0 {
                continue;
            }
            let min = [
                (x - anchor[0]) as f64 * metric[0],
                (z - anchor[1]) as f64 * metric[1],
            ];
            let clipped = clip_rect(
                polygon.to_vec(),
                [min[0], min[1], min[0] + metric[0], min[1] + metric[1]],
            );
            if clipped.len() >= 3 {
                output.push(clipped);
            }
        }
    }
    Ok(output)
}
fn clip_rect(mut polygon: Vec<[f64; 3]>, bounds: [f64; 4]) -> Vec<[f64; 3]> {
    for (axis, value, lower) in [
        (0, bounds[0], true),
        (2, bounds[1], true),
        (0, bounds[2], false),
        (2, bounds[3], false),
    ] {
        if polygon.is_empty() {
            break;
        }
        let mut output = Vec::new();
        let mut a = *polygon.last().expect("nonempty polygon");
        let mut inside_a = if lower {
            a[axis] >= value
        } else {
            a[axis] <= value
        };
        for b in polygon {
            let inside_b = if lower {
                b[axis] >= value
            } else {
                b[axis] <= value
            };
            if inside_a != inside_b {
                let t = (value - a[axis]) / (b[axis] - a[axis]);
                let mut point = [0.; 3];
                for i in 0..3 {
                    point[i] = a[i] + (b[i] - a[i]) * t;
                }
                point[axis] = value;
                output.push(point);
            }
            if inside_b {
                output.push(b);
            }
            a = b;
            inside_a = inside_b;
        }
        polygon = output;
    }
    polygon
}
fn triangle_normal(p: [[f64; 3]; 3]) -> [f64; 3] {
    let a = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let b = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let n = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let length = n.iter().map(|v| v * v).sum::<f64>().sqrt();
    if length < 1e-10 {
        [f64::NAN; 3]
    } else {
        n.map(|v| v / length)
    }
}
fn region_bounds(region: LinearRegionKey, span: u32) -> Result<TileBounds> {
    let x = i128::from(region.x) * i128::from(span);
    let z = i128::from(region.z) * i128::from(span);
    if x < -i128::from(MAX_ADDRESS)
        || z < -i128::from(MAX_ADDRESS)
        || x + i128::from(span) > i128::from(MAX_ADDRESS)
        || z + i128::from(span) > i128::from(MAX_ADDRESS)
    {
        return Err(invalid("linear region address"));
    }
    Ok(TileBounds {
        min_x: x as i64,
        min_z: z as i64,
        max_x_exclusive: x as i64 + i64::from(span),
        max_z_exclusive: z as i64 + i64::from(span),
    })
}
fn region_terrain_digest(terrain: &Dataset, region: LinearRegionKey, span: u32) -> Result<String> {
    region_terrain_digest_with_palette(terrain, region, span, true)
}

fn region_terrain_digest_with_palette(
    terrain: &Dataset,
    region: LinearRegionKey,
    span: u32,
    canonical: bool,
) -> Result<String> {
    let bounds = region_bounds(region, span)?;
    let n = i64::from(terrain.root.grid.tile_cells);
    let mut bytes = Vec::new();
    // Pyramid depth/compression/publication revision are not LOD0 inputs.
    let grid = &terrain.root.grid;
    bytes.extend_from_slice(&serde_json::to_vec(&(
        grid.tile_cells,
        grid.weight_cells,
        grid.cell_size_m,
        grid.height_quantum_m,
        region,
    ))?);
    for (key, page) in &terrain.pages {
        if key.coord.lod == 0 && bounds.contains(key.coord.x * n, key.coord.z * n) {
            bytes.extend_from_slice(&key.kind.0);
            bytes.extend_from_slice(&key.coord.x.to_le_bytes());
            bytes.extend_from_slice(&key.coord.z.to_le_bytes());
            // Source authoring keeps every declared layer, whereas cooking
            // drops all-zero planes from each page palette. Hash the same
            // nonzero planes in both representations. Do not expand against
            // the global layer table: page palettes are already bounded.
            let normalized;
            let payload = if canonical {
                if let PagePayload::Weight(weight) = &page.payload {
                    let count = terrain.root.grid.weight_sample_count();
                    if weight
                        .weights
                        .chunks_exact(count)
                        .any(|p| p.iter().all(|v| *v == 0))
                    {
                        let mut palette = Vec::new();
                        let mut weights = Vec::new();
                        for (id, plane) in weight
                            .palette
                            .iter()
                            .zip(weight.weights.chunks_exact(count))
                        {
                            if plane.iter().any(|v| *v != 0) {
                                palette.push(*id);
                                weights.extend_from_slice(plane);
                            }
                        }
                        normalized = PagePayload::Weight(crate::WeightPage { palette, weights });
                        &normalized
                    } else {
                        &page.payload
                    }
                } else {
                    &page.payload
                }
            } else {
                &page.payload
            };
            bytes.extend_from_slice(&sha256(&encode_page_payload(&terrain.root, *key, payload)?));
        }
    }
    Ok(sha256_hex(&bytes))
}
fn limit(bytes: &[u8], max: usize) -> Result<()> {
    if bytes.len() > max {
        Err(Error::BudgetExceeded("linear serialized bytes".into()))
    } else {
        Ok(())
    }
}

pub fn publish_linear_content(bake: &LinearContentBake, directory: &Path) -> Result<PathBuf> {
    bake.manifest.validate()?;
    fs::create_dir_all(directory)?;
    for reference in &bake.manifest.pages {
        let page = bake
            .pages
            .get(&reference.region)
            .ok_or_else(|| invalid("linear page missing"))?;
        let bytes = page.to_json(&bake.manifest)?;
        LinearRegionPage::from_json(&bytes, &bake.manifest, reference)?;
        let name = format!("{}.myth-linear-region", reference.sha256);
        if reference.uri != name {
            return Err(invalid("linear immutable URI mismatch"));
        }
        crate::content::write_content_immutable(&directory.join(name), &bytes)?;
    }
    let bytes = bake.manifest.to_json()?;
    let path = directory.join(format!("{}.myth-linear-content", sha256_hex(&bytes)));
    crate::content::write_content_immutable(&path, &bytes)?;
    Ok(path)
}
pub fn validate_linear_dependency(
    terrain: &Dataset,
    parent: &Path,
    reference: &ContentRef,
) -> Result<()> {
    if reference.kind != LINEAR_CONTENT_REF_KIND || reference.version != LINEAR_CONTENT_VERSION {
        return Err(Error::Unsupported("linear reference version".into()));
    }
    let path = crate::content::content_local_path(parent, &reference.uri)?;
    let bytes = crate::content::read_content_bounded(&path, MAX_LINEAR_JSON_BYTES)?;
    if sha256_hex(&bytes) != reference.sha256 {
        return Err(invalid("linear reference hash mismatch"));
    }
    let manifest = LinearManifest::from_json(&bytes)?;
    #[allow(
        clippy::float_cmp,
        reason = "published geometry must retain the exact terrain coordinate metric"
    )]
    let same_metric = manifest.cell_size_m == terrain.root.grid.cell_size_m;
    if manifest.dataset_id != terrain.root.dataset_id
        || manifest.terrain_grid_id != terrain.root.grid_id
        || !same_metric
        || manifest.namespace != reference.id
        || manifest.bounds()? != reference.bounds_base_cells
    {
        return Err(invalid("linear terrain binding mismatch"));
    }
    let mut total = 0_u64;
    for page in &manifest.pages {
        total += page.bytes;
        if total > 512 * 1024 * 1024 {
            return Err(Error::BudgetExceeded("linear dependency bytes".into()));
        }
        let bytes = crate::content::read_content_bounded(
            &crate::content::content_local_path(path.parent().unwrap_or(parent), &page.uri)?,
            MAX_LINEAR_PAGE_BYTES,
        )?;
        LinearRegionPage::from_json(&bytes, &manifest, page)?;
        if region_terrain_digest(terrain, page.region, manifest.region_span)? != page.terrain_digest
            // Preserve existing v1 sidecars on their exact original payloads.
            // Rebuilding an old source sidecar adopts canonical zero-plane
            // handling before its first Source -> Cooked transition.
            && region_terrain_digest_with_palette(terrain, page.region, manifest.region_span, false)?
                != page.terrain_digest
        {
            return Err(invalid(
                "stale linear composition; rebuild before publication",
            ));
        }
    }
    Ok(())
}
