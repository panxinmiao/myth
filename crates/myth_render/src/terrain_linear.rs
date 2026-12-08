//! Independently streamed road, water, bridge and wall geometry. Mesh assets
//! belong to this renderer and retire after their last GPU submission.
use crate::{
    core::ResourceManager,
    graph::extracted::{ExtractedRenderItem, ItemShaderFeatures, capture_coherent_material_facts},
    terrain::{
        TerrainFrameSnapshot, TerrainViewInput, retirement::TerrainRetirement, same_cell_size,
    },
};
use glam::{Affine3A, DVec3, Mat4, Vec3};
use myth_assets::{
    AssetServer,
    terrain::{
        TerrainLinearConfig, TerrainLinearFocus, TerrainLinearSourceLimits,
        TerrainLinearSourceRequest, TerrainLinearStats, TerrainLinearStreamer,
    },
};
use myth_core::NodeHandle;
use myth_resources::{
    BoundingBox, GeometryHandle, VertexFormat,
    geometry::{Attribute, Geometry},
};
use myth_scene::{TerrainInstance, WorldOrigin};
use myth_terrain::{
    ContentRef,
    content::ContentSuppressionSnapshot,
    linear_content::{
        LINEAR_CONTENT_REF_KIND, LinearKind, LinearMesh, LinearRegionKey, linear_object_id,
    },
};
use serde::Serialize;
use slotmap::Key as _;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

// Linear v1 carries positions/normals, not artist-authored UVs. Its renderer
// profile repeats once per 4 dataset-local metres. Reduce the integer address
// before combining the region-local float, exactly as stable_page_uv does for
// heightfields; converting a distant address to world-space f32 loses phase.
const LINEAR_UV_PERIOD_M: f64 = 4.0;
fn linear_uv_phase(cell: i64, metric: f64) -> f64 {
    let mut count = cell.unsigned_abs();
    let mut term = metric.rem_euclid(LINEAR_UV_PERIOD_M);
    let mut value = 0.;
    while count != 0 {
        if count & 1 != 0 {
            value = (value + term).rem_euclid(LINEAR_UV_PERIOD_M);
        }
        term = (term + term).rem_euclid(LINEAR_UV_PERIOD_M);
        count >>= 1;
    }
    if cell < 0 {
        (-value).rem_euclid(LINEAR_UV_PERIOD_M) / LINEAR_UV_PERIOD_M
    } else {
        value / LINEAR_UV_PERIOD_M
    }
}

fn linear_mesh_uvs(mesh: &LinearMesh, cell_size_m: [f64; 2]) -> Vec<[f32; 2]> {
    let phase = [
        linear_uv_phase(mesh.origin_base_cell[0], cell_size_m[0]),
        mesh.origin_height_m.rem_euclid(LINEAR_UV_PERIOD_M) / LINEAR_UV_PERIOD_M,
        linear_uv_phase(mesh.origin_base_cell[1], cell_size_m[1]),
    ];
    mesh.vertices
        .iter()
        .zip(&mesh.normals)
        .map(|(position, normal)| {
            // Roads, bridges and water use XZ projection. Vertical cave walls
            // use ZY for X-facing faces, XY otherwise. A change of dominant
            // face axis is an intentional projection seam, not an atlas unwrap.
            let axes = if mesh.kind == LinearKind::CaveWall {
                [
                    if normal[0].abs() > normal[2].abs() {
                        2
                    } else {
                        0
                    },
                    1,
                ]
            } else {
                [0, 2]
            };
            axes.map(|axis| (phase[axis] + f64::from(position[axis]) / LINEAR_UV_PERIOD_M) as f32)
        })
        .collect()
}

#[cfg(test)]
mod uv_tests {
    use super::*;

    fn mesh(kind: LinearKind, origin: [i64; 2], normal: [f32; 3]) -> LinearMesh {
        LinearMesh {
            author_id: String::new(),
            source_segment: 0,
            kind,
            binding_slot: String::new(),
            collidable: false,
            origin_base_cell: origin,
            origin_height_m: 1_000_000_000_000.25,
            vertices: vec![[0., 0., 0.], [1., 0., 1.], [0., 2., 0.]],
            normals: vec![normal; 3],
            indices: vec![0, 1, 2],
        }
    }

    #[test]
    fn distant_signed_linear_uvs_keep_subcell_detail_and_cross_region_phase() {
        // The exact phase of (2^49 + 3) * 1.25 is 3.75 m. Direct world f32
        // conversion loses both this phase and the one-metre vertex offset.
        for sign in [-1, 1] {
            let cell = sign * ((1_i64 << 49) + 3);
            let current = mesh(LinearKind::Bridge, [cell, -cell], [0., 1., 0.]);
            let uv = linear_mesh_uvs(&current, [1.25, 1.25]);
            let expected = if sign > 0 { 0.9375 } else { 0.0625 };
            assert_eq!(uv[0], [expected, 1. - expected]);
            assert_eq!(uv[1][0] - uv[0][0], 0.25);

            let mut boundary = current.clone();
            boundary.vertices[0][0] = 32. * 1.25;
            let mut next = current;
            next.origin_base_cell[0] += 32;
            let left = linear_mesh_uvs(&boundary, [1.25, 1.25])[0];
            let right = linear_mesh_uvs(&next, [1.25, 1.25])[0];
            assert_eq!(left[0].rem_euclid(1.), right[0].rem_euclid(1.));
            assert_eq!(left[1], right[1]);
        }
    }

    #[test]
    fn vertical_wall_uvs_preserve_height_and_both_wall_directions() {
        for normal in [[1., 0., 0.], [0., 0., -1.]] {
            let wall = mesh(LinearKind::CaveWall, [0, 0], normal);
            let uv = linear_mesh_uvs(&wall, [1., 1.]);
            assert_eq!(uv, vec![[0., 0.0625], [0.25, 0.0625], [0., 0.5625]]);
        }
    }
}

#[derive(Clone, Debug)]
pub struct TerrainLinearRenderConfig {
    pub enabled: bool,
    pub max_streams: usize,
    pub max_meshes: usize,
    pub max_gpu_bytes: u64,
    /// Linear mesh uploads shared by views of the same publication and render tick.
    pub max_upload_bytes_per_frame: u64,
    pub source: TerrainLinearSourceLimits,
    pub residency: TerrainLinearConfig,
}
impl Default for TerrainLinearRenderConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_streams: 16,
            max_meshes: 4096,
            max_gpu_bytes: 64 * 1024 * 1024,
            max_upload_bytes_per_frame: 8 * 1024 * 1024,
            source: TerrainLinearSourceLimits::default(),
            residency: TerrainLinearConfig::default(),
        }
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainLinearRenderStats {
    pub streams: usize,
    pub retiring_streams: usize,
    pub pending_manifests: usize,
    pub active_meshes: usize,
    pub drawn_meshes: usize,
    pub active_gpu_bytes: u64,
    pub retired_gpu_bytes: u64,
    pub upload_bytes_this_frame: u64,
    pub high_water_gpu_bytes: u64,
    pub author_ids: BTreeSet<String>,
    pub is_settled: bool,
    pub last_error: Option<String>,
    pub residency: Vec<TerrainLinearStats>,
    pub manifest_reservation_bytes: usize,
    pub active_cpu_geometry_bytes: u64,
    pub suppressed_meshes: usize,
}
struct DrawPlacement {
    author_id: String,
    object_id: String,
    binding_slot: String,
    origin_base_cell: [i64; 2],
    origin_height_m: f64,
}
impl DrawPlacement {
    fn new(mesh: &LinearMesh, namespace: &str) -> Self {
        Self {
            author_id: mesh.author_id.clone(),
            object_id: linear_object_id(namespace, &mesh.author_id)
                .expect("validated linear identities"),
            binding_slot: mesh.binding_slot.clone(),
            origin_base_cell: mesh.origin_base_cell,
            origin_height_m: mesh.origin_height_m,
        }
    }
}
#[derive(Clone)]
struct Draw {
    geometry: GeometryHandle,
    identity: u64,
    reader: Arc<()>,
    mesh: Arc<DrawPlacement>,
    bytes: u64,
    cpu_bytes: u64,
}
struct Entry {
    terrain_identity: u64,
    reference: ContentRef,
    instance: uuid::Uuid,
    request: Option<TerrainLinearSourceRequest>,
    stream: Option<TerrainLinearStreamer>,
    error: Option<String>,
    draws: BTreeMap<LinearRegionKey, Vec<Draw>>,
    source_config: TerrainLinearSourceLimits,
    residency_config: TerrainLinearConfig,
}

/// An immutable selection of a stream's resident registrations and suppression state.
pub(crate) struct ReadyLinearStream {
    terrain_identity: u64,
    instance: uuid::Uuid,
    draws: Vec<Draw>,
}

impl ReadyLinearStream {
    pub(crate) fn append(
        &self,
        input: &myth_assets::terrain::TerrainOwnerInput,
        assets: &AssetServer,
        frame: &mut TerrainFrameSnapshot,
        mut leases: Option<&mut Vec<Arc<()>>>,
    ) -> Result<(), String> {
        let (_, source) = input
            .current_source_with_identity(assets)
            .filter(|(identity, _)| {
                *identity == self.terrain_identity && self.instance == input.instance.instance_id
            })
            .ok_or("linear terrain source or instance changed")?;
        let translation = input
            .translation
            .filter(|_| same_cell_size(input.origin.cell_size_m, source.root.grid.cell_size_m))
            .ok_or("invalid linear terrain placement")?;
        for draw in &self.draws {
            if !TerrainLinearRenderRuntime::append(
                frame,
                input.origin,
                assets,
                input.owner,
                &input.instance,
                translation,
                &source.root,
                draw,
            ) {
                return Err("linear terrain binding or geometry generation changed".into());
            }
            if let Some(leases) = leases.as_deref_mut() {
                leases.push(Arc::clone(&draw.reader));
            }
        }
        Ok(())
    }
}
impl Entry {
    fn cancel(&mut self) {
        if let Some(r) = &self.request {
            r.cancel();
        }
        if let Some(s) = &mut self.stream {
            s.remove();
        }
    }
    fn drain(&mut self) -> bool {
        if let Some(r) = &mut self.request {
            let _ = r.poll();
        }
        if let Some(s) = &mut self.stream {
            s.poll_retired();
        }
        self.request
            .as_ref()
            .is_some_and(TerrainLinearSourceRequest::is_pending)
            || self
                .stream
                .as_ref()
                .is_some_and(TerrainLinearStreamer::is_pending)
    }
}
#[derive(Default)]
pub(crate) struct TerrainLinearRenderRuntime {
    entries: BTreeMap<(u32, NodeHandle, String), Entry>,
    retiring: Vec<Entry>,
    retired: TerrainRetirement,
    stats: TerrainLinearRenderStats,
    assets: Option<AssetServer>,
    states: BTreeMap<(uuid::Uuid, uuid::Uuid), ContentSuppressionSnapshot>,
}
impl Drop for TerrainLinearRenderRuntime {
    fn drop(&mut self) {
        // Renderer/device replacement can happen without a final empty frame.
        // GPU command buffers own submitted buffers; author AssetServer must
        // not retain the renderer's generated CPU geometries afterwards.
        if let Some(assets) = &self.assets {
            for entry in self.entries.values_mut().chain(&mut self.retiring) {
                entry.cancel();
                for draw in entry.draws.values().flatten() {
                    assets
                        .geometries
                        .remove_if_identity(draw.geometry, draw.identity);
                }
            }
        }
    }
}
impl TerrainLinearRenderRuntime {
    pub(crate) fn publish(
        &self,
        config: &TerrainLinearRenderConfig,
    ) -> BTreeMap<(u32, NodeHandle, String), ReadyLinearStream> {
        if !config.enabled
            || self.entries.len() > config.max_streams
            || self.stats.active_gpu_bytes > config.max_gpu_bytes
            || self.stats.active_meshes > config.max_meshes
        {
            return BTreeMap::new();
        }
        self.entries
            .iter()
            .filter_map(|(key, entry)| {
                if entry.source_config != config.source
                    || entry.residency_config != config.residency
                {
                    return None;
                }
                let snapshot = entry
                    .stream
                    .as_ref()?
                    .snapshot()
                    .filter(|s| s.is_current())?;
                let namespace = uuid::Uuid::parse_str(&snapshot.source.manifest.namespace).ok()?;
                let state = self.states.get(&(entry.instance, namespace));
                if state.is_some_and(|s| {
                    !s.matches_linear_manifest(entry.instance, &snapshot.source.manifest)
                }) {
                    return None;
                }
                let mut resident = snapshot
                    .pages
                    .keys()
                    .filter_map(|region| entry.draws.get(region))
                    .peekable();
                if !snapshot.pages.is_empty() && resident.peek().is_none() {
                    return None;
                }
                let mut draws = Vec::new();
                for region in resident {
                    draws.extend(
                        region
                            .iter()
                            .filter(|d| {
                                state.is_none_or(|s| !s.suppressed_ids.contains(&d.mesh.object_id))
                            })
                            .cloned(),
                    );
                }
                Some((
                    key.clone(),
                    ReadyLinearStream {
                        terrain_identity: entry.terrain_identity,
                        instance: entry.instance,
                        draws,
                    },
                ))
            })
            .collect()
    }
    pub(super) fn begin_upload_frame(&mut self) {
        self.stats.upload_bytes_this_frame = 0;
    }

    fn reset_stats(&mut self) {
        self.stats = TerrainLinearRenderStats {
            is_settled: true,
            high_water_gpu_bytes: self.stats.high_water_gpu_bytes,
            upload_bytes_this_frame: self.stats.upload_bytes_this_frame,
            ..Default::default()
        };
    }

    pub(crate) fn set_state(
        &mut self,
        state: ContentSuppressionSnapshot,
    ) -> Result<(), &'static str> {
        let key = (state.instance_id, state.namespace);
        let count = self
            .states
            .iter()
            .filter(|(old, _)| **old != key)
            .map(|(_, old)| old.suppressed_ids.len())
            .sum::<usize>();
        if state.instance_id.is_nil()
            || state.namespace.is_nil()
            || state.suppressed_ids.len() > 100_000usize.saturating_sub(count)
            || (!self.states.contains_key(&key) && self.states.len() >= 1024)
            || uuid::Uuid::parse_str(&state.dataset_id).is_err()
            || state.recipe_version == 0
            || myth_terrain::parse_digest(&state.recipe_hash).is_err()
            || state
                .suppressed_ids
                .iter()
                .any(|id| myth_terrain::parse_digest(id).is_err())
        {
            return Err("linear state identity or aggregate budget invalid");
        }
        self.states.insert(key, state);
        Ok(())
    }
    pub(crate) fn clear_state(&mut self, instance: uuid::Uuid, namespace: uuid::Uuid) {
        self.states.remove(&(instance, namespace));
    }
    pub(crate) fn stats(&self) -> TerrainLinearRenderStats {
        let mut stats = self.stats.clone();
        stats.is_settled &= stats.retired_gpu_bytes == 0
            && stats.retiring_streams == 0
            && stats.pending_manifests == 0
            && stats.last_error.is_none();
        stats
    }
    pub(crate) fn clear(&mut self, resources: &mut ResourceManager) {
        if let Some(assets) = self.assets.clone() {
            for (_, mut entry) in std::mem::take(&mut self.entries) {
                self.retire(
                    std::mem::take(&mut entry.draws)
                        .into_values()
                        .flatten()
                        .collect(),
                    &assets,
                );
                entry.cancel();
                if entry.drain() {
                    self.retiring.push(entry);
                }
            }
        }
        self.retiring.retain_mut(Entry::drain);
        self.reset_stats();
        self.retired.collect_completed(resources);
        self.refresh();
    }
    pub(crate) fn maintain(&mut self, resources: &mut ResourceManager) {
        let draining = !self.retiring.is_empty();
        self.retiring.retain_mut(Entry::drain);
        if self.retired.collect_completed(resources) || draining {
            self.refresh();
        }
    }
    pub(crate) fn fence_ready(&mut self, resources: &ResourceManager) {
        self.retired.fence_ready(resources);
    }
    fn retire(&mut self, draws: Vec<Draw>, assets: &AssetServer) {
        for draw in draws {
            self.retired.retire_geometry(
                assets,
                draw.geometry,
                draw.identity,
                draw.bytes,
                Some(draw.reader),
            );
        }
    }
    fn refresh(&mut self) {
        self.stats.streams = self.entries.len();
        self.stats.retiring_streams = self.retiring.len();
        self.stats.active_meshes = self
            .entries
            .values()
            .flat_map(|e| e.draws.values())
            .map(Vec::len)
            .sum();
        self.stats.active_gpu_bytes = self
            .entries
            .values()
            .flat_map(|e| e.draws.values())
            .flatten()
            .map(|d| d.bytes)
            .sum();
        self.stats.active_cpu_geometry_bytes = self
            .entries
            .values()
            .flat_map(|e| e.draws.values())
            .flatten()
            .map(|d| d.cpu_bytes)
            .sum();
        self.stats.retired_gpu_bytes = self.retired.geometry_bytes();
        self.stats.high_water_gpu_bytes = self
            .stats
            .high_water_gpu_bytes
            .max(self.stats.active_gpu_bytes + self.stats.retired_gpu_bytes);
        self.stats.pending_manifests = 0;
        self.stats.manifest_reservation_bytes = 0;
        for entry in self.entries.values().chain(&self.retiring) {
            if let Some(request) = &entry.request {
                self.stats.pending_manifests += usize::from(request.is_pending());
                self.stats.manifest_reservation_bytes += request.reservation_bytes();
            }
        }
    }
    pub(crate) fn prepare(
        &mut self,
        input: &TerrainViewInput<'_>,
        assets: &AssetServer,
        config: &TerrainLinearRenderConfig,
        frame: &mut TerrainFrameSnapshot,
        resources: &mut ResourceManager,
    ) {
        self.retired.collect_completed(resources);
        self.retiring.retain_mut(Entry::drain);
        self.reset_stats();
        if self
            .assets
            .as_ref()
            .is_some_and(|old| !old.same_namespace(assets))
        {
            self.clear(resources);
        }
        self.assets = Some(assets.clone());
        if !config.enabled {
            self.clear(resources);
            return;
        }
        let active_bytes = self
            .entries
            .values()
            .flat_map(|e| e.draws.values())
            .flatten()
            .map(|d| d.bytes)
            .sum::<u64>();
        let active_meshes = self
            .entries
            .values()
            .flat_map(|e| e.draws.values())
            .map(Vec::len)
            .sum::<usize>();
        if active_bytes > config.max_gpu_bytes
            || active_meshes > config.max_meshes
            || self.entries.len() > config.max_streams
        {
            self.clear(resources);
        }
        if !input.terrain.duplicate_instances.is_empty() {
            self.stats.last_error =
                Some("duplicate terrain instance identity; linear content withheld".into());
        }
        let wanted = crate::terrain::attachments::requested_streams(
            input.terrain.attachment_owners(),
            assets,
            LINEAR_CONTENT_REF_KIND,
            &mut self.stats.last_error,
        );
        for (key, mut entry) in std::mem::take(&mut self.entries) {
            if wanted
                .get(&key)
                .is_some_and(|(identity, _, reference, facts)| {
                    *identity == entry.terrain_identity
                        && *reference == &entry.reference
                        && facts.instance.instance_id == entry.instance
                        && entry.source_config == config.source
                        && entry.residency_config == config.residency
                })
            {
                self.entries.insert(key, entry);
            } else {
                self.retire(
                    std::mem::take(&mut entry.draws)
                        .into_values()
                        .flatten()
                        .collect(),
                    assets,
                );
                entry.cancel();
                if entry.drain() {
                    self.retiring.push(entry);
                }
            }
        }
        let mut allocated = self
            .entries
            .values()
            .flat_map(|e| e.draws.values())
            .flatten()
            .map(|d| d.bytes)
            .sum::<u64>()
            + self.retired.geometry_bytes();
        let mut meshes = self
            .entries
            .values()
            .flat_map(|e| e.draws.values())
            .map(Vec::len)
            .sum::<usize>();
        for (key, (terrain_identity, source, reference, facts)) in wanted {
            let instance = &facts.instance;
            if !self.entries.contains_key(&key) {
                if self.entries.len() + self.retiring.len() >= config.max_streams {
                    self.stats.last_error = Some("linear stream admission limit".into());
                    self.stats.is_settled = false;
                    continue;
                }
                let (request, error) = match TerrainLinearSourceRequest::start(
                    source.clone(),
                    reference.clone(),
                    config.source,
                ) {
                    Ok(r) => (Some(r), None),
                    Err(e) => (None, Some(e.to_string())),
                };
                self.entries.insert(
                    key.clone(),
                    Entry {
                        terrain_identity,
                        reference: reference.clone(),
                        instance: instance.instance_id,
                        request,
                        stream: None,
                        error,
                        draws: BTreeMap::new(),
                        source_config: config.source,
                        residency_config: config.residency,
                    },
                );
            }
            let mut entry = self.entries.remove(&key).unwrap();
            if let Some(result) = entry
                .request
                .as_mut()
                .and_then(TerrainLinearSourceRequest::poll)
            {
                entry.request = None;
                match result.and_then(|s| {
                    TerrainLinearStreamer::new(
                        s,
                        instance.instance_id.to_string(),
                        config.residency,
                    )
                }) {
                    Ok(s) => entry.stream = Some(s),
                    Err(e) => entry.error = Some(e.to_string()),
                }
            }
            if entry
                .request
                .as_ref()
                .is_some_and(TerrainLinearSourceRequest::is_pending)
            {
                self.stats.pending_manifests += 1;
                self.stats.is_settled = false;
            }
            if let Some(error) = &entry.error {
                self.stats.last_error = Some(error.clone());
                self.stats.is_settled = false;
            }
            let translation = facts.translation;
            let foci = translation.and_then(|translation| {
                crate::terrain_content::focuses(
                    facts.origin,
                    instance,
                    &source.root,
                    translation,
                    input.cameras,
                    |focus| TerrainLinearFocus {
                        base_cells: focus.base_cells,
                        offset_m: focus.offset_m,
                    },
                )
            });
            if translation.is_none()
                || foci.is_none()
                || !same_cell_size(facts.origin.cell_size_m, source.root.grid.cell_size_m)
            {
                if let Some(stream) = &mut entry.stream {
                    stream.clear();
                }
                let draws = std::mem::take(&mut entry.draws)
                    .into_values()
                    .flatten()
                    .collect::<Vec<_>>();
                meshes = meshes.saturating_sub(draws.len());
                self.retire(draws, assets);
                self.stats.last_error=Some("linear content requires a valid translation-only origin with matching terrain metric".into());
                self.entries.insert(key, entry);
                continue;
            }
            if let (Some(stream), Some(translation)) = (&mut entry.stream, translation) {
                if let Some(foci) = foci
                    && let Err(error) = stream.update(&foci)
                {
                    self.stats.last_error = Some(error.to_string());
                    stream.clear();
                }
                let residency = stream.stats();
                self.stats.is_settled &= residency.is_settled && residency.last_error.is_none();
                if residency.last_error.is_some() {
                    self.stats.last_error.clone_from(&residency.last_error);
                }
                self.stats.residency.push(residency);
                let snapshot = stream.snapshot().filter(|s| s.is_current());
                let desired = snapshot
                    .as_ref()
                    .map(|s| s.pages.keys().copied().collect::<BTreeSet<_>>())
                    .unwrap_or_default();
                let remove = entry
                    .draws
                    .keys()
                    .filter(|k| !desired.contains(k))
                    .copied()
                    .collect::<Vec<_>>();
                for region in remove {
                    let draws = entry.draws.remove(&region).unwrap();
                    meshes -= draws.len();
                    self.retire(draws, assets);
                }
                if let Some(snapshot) = snapshot {
                    let namespace = uuid::Uuid::parse_str(&snapshot.source.manifest.namespace)
                        .expect("validated linear namespace");
                    let state = self.states.get(&(instance.instance_id, namespace)).cloned();
                    if state.as_ref().is_some_and(|state| {
                        !state.matches_linear_manifest(
                            instance.instance_id,
                            &snapshot.source.manifest,
                        )
                    }) {
                        self.stats.last_error=Some("linear feature state source mismatch; explicitly migrate or clear state".into());
                        self.stats.is_settled = false;
                        self.entries.insert(key, entry);
                        continue;
                    }
                    for (region, page) in &snapshot.pages {
                        if !entry.draws.contains_key(region) {
                            let estimate = page
                                .meshes
                                .iter()
                                .map(|m| {
                                    m.vertices.len() as u64 * 32 + m.indices.len() as u64 * 8 + 1024
                                })
                                .sum::<u64>();
                            if meshes + page.meshes.len() > config.max_meshes
                                || allocated + estimate > config.max_gpu_bytes
                                || self.stats.upload_bytes_this_frame + estimate
                                    > config.max_upload_bytes_per_frame
                            {
                                self.stats.is_settled = false;
                                if page.meshes.len() > config.max_meshes
                                    || estimate > config.max_gpu_bytes
                                    || estimate > config.max_upload_bytes_per_frame
                                {
                                    self.stats.last_error=Some("linear region exceeds configured mesh/GPU/per-frame upload budget".into());
                                }
                                continue;
                            }
                            let mut draws = Vec::new();
                            for mesh in &page.meshes {
                                let mut geometry = Geometry::new();
                                geometry.set_attribute(
                                    "position",
                                    Attribute::new_planar(&mesh.vertices, VertexFormat::Float32x3),
                                );
                                geometry.set_attribute(
                                    "normal",
                                    Attribute::new_planar(&mesh.normals, VertexFormat::Float32x3),
                                );
                                geometry.set_attribute(
                                    "uv",
                                    Attribute::new_planar(
                                        &linear_mesh_uvs(mesh, source.root.grid.cell_size_m),
                                        VertexFormat::Float32x2,
                                    ),
                                );
                                geometry.set_indices_u32(&mesh.indices);
                                let geometry = Arc::new(geometry);
                                let (handle, identity) = assets
                                    .geometries
                                    .add_shared_with_identity(Arc::clone(&geometry));
                                if !resources
                                    .prepare_immutable_geometry(handle, &geometry, 1, identity)
                                {
                                    assets.geometries.remove_if_identity(handle, identity);
                                    entry.error = Some("linear geometry upload failed".into());
                                    break;
                                }
                                let gpu = resources.get_geometry(handle).unwrap();
                                let bytes =
                                    gpu.vertex_allocation_bytes() + gpu.index_allocation_bytes();
                                resources.retain_terrain_geometry(identity);
                                allocated += bytes;
                                self.stats.upload_bytes_this_frame += bytes;
                                draws.push(Draw {
                                    geometry: handle,
                                    identity,
                                    reader: Arc::new(()),
                                    mesh: Arc::new(DrawPlacement::new(
                                        mesh,
                                        &snapshot.source.manifest.namespace,
                                    )),
                                    bytes,
                                    cpu_bytes: (mesh.vertices.len() * 32 + mesh.indices.len() * 4)
                                        as u64,
                                });
                            }
                            if draws.len() == page.meshes.len() {
                                meshes += draws.len();
                                entry.draws.insert(*region, draws);
                            } else {
                                self.retire(draws, assets);
                                self.stats.last_error.clone_from(&entry.error);
                                self.stats.is_settled = false;
                            }
                        }
                        if input.collect_draws
                            && let Some(draws) = entry.draws.get(region)
                        {
                            for draw in draws {
                                if state.as_ref().is_some_and(|state| {
                                    state.suppressed_ids.contains(&draw.mesh.object_id)
                                }) {
                                    self.stats.suppressed_meshes += 1;
                                    continue;
                                }
                                if Self::append(
                                    frame,
                                    facts.origin,
                                    assets,
                                    key.1,
                                    instance,
                                    translation,
                                    &source.root,
                                    draw,
                                ) {
                                    self.stats.drawn_meshes += 1;
                                    self.stats.author_ids.insert(draw.mesh.author_id.clone());
                                } else {
                                    self.stats.last_error = Some(format!(
                                        "linear material binding unavailable: {}",
                                        draw.mesh.binding_slot
                                    ));
                                    self.stats.is_settled = false;
                                }
                            }
                        }
                    }
                }
            } else if entry.stream.is_some() {
                entry.error =
                    Some("linear content needs translation-only terrain ancestors".into());
            }
            self.entries.insert(key, entry);
        }
        self.refresh();
    }
    #[allow(clippy::too_many_arguments)]
    fn append(
        frame: &mut TerrainFrameSnapshot,
        origin: WorldOrigin,
        assets: &AssetServer,
        owner: NodeHandle,
        instance: &TerrainInstance,
        translation: DVec3,
        root: &myth_terrain::Root,
        draw: &Draw,
    ) -> bool {
        let Some(binding) = instance.content_bindings.get(&draw.mesh.binding_slot) else {
            return false;
        };
        let geometries = assets.geometries.read_lock();
        let materials = assets.materials.read_lock();
        let Some(geometry) = geometries.get_loaded(draw.geometry) else {
            return false;
        };
        if geometry.identity != draw.identity {
            return false;
        }
        let Some(material) = materials.get_loaded(binding.material) else {
            return false;
        };
        let Some(facts) = capture_coherent_material_facts(material, false) else {
            return false;
        };
        let mut position = [0.; 3];
        for axis in 0..2 {
            let delta = i128::from(draw.mesh.origin_base_cell[axis])
                + i128::from(instance.anchor_tile[axis]) * i128::from(root.grid.tile_cells)
                - i128::from(origin.base_cells[axis]);
            position[axis * 2] = delta as f64 * root.grid.cell_size_m[axis]
                + instance.anchor_offset_m[axis * 2]
                + translation[axis * 2];
        }
        position[1] = draw.mesh.origin_height_m + instance.anchor_offset_m[1] + translation.y
            - origin.height_m;
        let precise = DVec3::from_array(position);
        let position = Vec3::from_array(position.map(|v| v as f32));
        if !position.is_finite() || (precise - position.as_dvec3()).abs().max_element() > 0.001 {
            return false;
        }
        let world = Mat4::from_translation(position);
        let bounds = geometry
            .bounding_box
            .transform(&Affine3A::from_translation(position));
        let casts = instance.cast_shadows && facts.casts_shadows;
        if casts {
            frame.caster_bounds = Some(frame.caster_bounds.map_or(bounds, |old| BoundingBox {
                min: old.min.min(bounds.min),
                max: old.max.max(bounds.max),
            }));
        }
        frame.items.push(ExtractedRenderItem {
            node_handle: owner,
            world_matrix: world,
            geometry: draw.geometry,
            material: binding.material,
            geometry_asset_version: geometry.version,
            geometry_asset_identity: geometry.identity,
            geometry_structure_version: geometry.structure_version(),
            geometry_layout_version: geometry.layout_version(),
            geometry_topology: geometry.topology,
            geometry_index_format: geometry.index_attribute().map(|a| a.format),
            geometry_index_count: geometry.index_attribute().map_or(0, |a| a.count),
            geometry_has_morph_targets: false,
            morph: None,
            geometry_has_vertex_attributes: true,
            geometry_has_instanced_attributes: false,
            material_asset_version: material.version,
            material_asset_identity: material.identity,
            material_version: facts.material_version,
            material_gpu_scene_compatible: false,
            material_index: binding.material.data().as_ffi() as u32,
            material_classification: facts.classification,
            skeleton: None,
            item_variant_flags: 0,
            item_shader_features: if instance.receive_shadows {
                ItemShaderFeatures::RECEIVE_SHADOWS
            } else {
                ItemShaderFeatures::empty()
            },
            cast_shadows: casts,
            receive_shadows: instance.receive_shadows,
            world_aabb: bounds,
        });
        true
    }
}
