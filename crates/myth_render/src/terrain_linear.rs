//! Independently streamed road, water, bridge and wall geometry. Mesh assets
//! belong to this renderer and retire after their last GPU submission.
use crate::{
    core::ResourceManager,
    graph::extracted::{ExtractedRenderItem, ItemShaderFeatures, capture_coherent_material_facts},
    terrain::TerrainFrameSnapshot,
};
use glam::{Affine3A, DVec3, Mat4, Vec3};
use myth_assets::{
    AssetServer,
    terrain::{
        TerrainLinearConfig, TerrainLinearFocus, TerrainLinearSourceLimits,
        TerrainLinearSourceRequest, TerrainLinearStats, TerrainLinearStreamer, TerrainSource,
    },
};
use myth_core::NodeHandle;
use myth_resources::{
    BoundingBox, GeometryHandle, VertexFormat,
    geometry::{Attribute, Geometry},
};
use myth_scene::{Scene, TerrainInstance, camera::RenderCamera};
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
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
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
            source: Default::default(),
            residency: Default::default(),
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
struct Draw {
    geometry: GeometryHandle,
    mesh: DrawPlacement,
    bytes: u64,
    cpu_bytes: u64,
}
struct Entry {
    source: Arc<TerrainSource>,
    reference: ContentRef,
    instance: uuid::Uuid,
    request: Option<TerrainLinearSourceRequest>,
    stream: Option<TerrainLinearStreamer>,
    error: Option<String>,
    draws: BTreeMap<LinearRegionKey, Vec<Draw>>,
    source_config: TerrainLinearSourceLimits,
    residency_config: TerrainLinearConfig,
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
        self.request.as_ref().is_some_and(|r| r.is_pending())
            || self.stream.as_ref().is_some_and(|s| s.is_pending())
    }
}
struct Retired {
    bytes: u64,
    complete: Arc<AtomicBool>,
    _buffers: Vec<wgpu::Buffer>,
    frame: u64,
}
#[derive(Default)]
pub(crate) struct TerrainLinearRenderRuntime {
    entries: BTreeMap<(u32, NodeHandle, String), Entry>,
    retiring: Vec<Entry>,
    retired: Vec<Retired>,
    stats: TerrainLinearRenderStats,
    assets: Option<AssetServer>,
    frame: u64,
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
                    assets.geometries.remove(draw.geometry);
                }
            }
        }
    }
}
impl TerrainLinearRenderRuntime {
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
        self.stats.clone()
    }
    pub(crate) fn clear(&mut self, resources: &mut ResourceManager) {
        // The outer terrain-disabled path calls clear without prepare. Retired
        // buffers must still age while waiting for their queue completion fence.
        self.frame = self.frame.saturating_add(1);
        if let Some(assets) = self.assets.clone() {
            for (_, mut entry) in std::mem::take(&mut self.entries) {
                self.retire(
                    std::mem::take(&mut entry.draws)
                        .into_values()
                        .flatten()
                        .collect(),
                    &assets,
                    resources,
                );
                entry.cancel();
                if entry.drain() {
                    self.retiring.push(entry);
                }
            }
        }
        self.retiring.retain_mut(Entry::drain);
        let high = self.stats.high_water_gpu_bytes;
        self.stats = TerrainLinearRenderStats {
            is_settled: true,
            high_water_gpu_bytes: high,
            ..Default::default()
        };
        self.collect();
        self.refresh();
    }
    fn collect(&mut self) {
        self.retired
            .retain(|r| !r.complete.load(Ordering::Acquire) || self.frame <= r.frame + 1);
    }
    fn retire(&mut self, draws: Vec<Draw>, assets: &AssetServer, resources: &mut ResourceManager) {
        if draws.is_empty() {
            return;
        }
        let mut buffers = Vec::new();
        let mut bytes = 0;
        for draw in draws {
            bytes += draw.bytes;
            if let Some(gpu) = resources.get_geometry(draw.geometry) {
                buffers.extend(gpu.vertex_buffers.iter().cloned());
                if let Some((buffer, _, _, _)) = &gpu.index_buffer {
                    buffers.push(buffer.clone());
                }
            }
            assets.geometries.remove(draw.geometry);
        }
        let complete = Arc::new(AtomicBool::new(false));
        let fence = complete.clone();
        resources.queue.submit([]);
        resources
            .queue
            .on_submitted_work_done(move || fence.store(true, Ordering::Release));
        self.retired.push(Retired {
            bytes,
            complete,
            _buffers: buffers,
            frame: self.frame,
        });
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
        self.stats.retired_gpu_bytes = self.retired.iter().map(|r| r.bytes).sum();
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
        self.stats.is_settled &= self.retiring.is_empty()
            && self.retired.is_empty()
            && self.stats.pending_manifests == 0
            && self.stats.last_error.is_none();
    }
    pub(crate) fn prepare(
        &mut self,
        scene: &Scene,
        assets: &AssetServer,
        camera: &RenderCamera,
        config: &TerrainLinearRenderConfig,
        frame: &mut TerrainFrameSnapshot,
        resources: &mut ResourceManager,
    ) {
        self.frame += 1;
        self.collect();
        self.retiring.retain_mut(Entry::drain);
        let high = self.stats.high_water_gpu_bytes;
        self.stats = TerrainLinearRenderStats {
            is_settled: true,
            high_water_gpu_bytes: high,
            ..Default::default()
        };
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
        let mut ids = BTreeSet::new();
        let mut duplicates = BTreeSet::new();
        for (_, instance) in scene.terrain_instances.iter() {
            if !ids.insert(instance.instance_id) {
                duplicates.insert(instance.instance_id);
            }
        }
        let mut wanted = BTreeMap::new();
        for (owner, instance) in scene.terrain_instances.iter() {
            if duplicates.contains(&instance.instance_id) {
                self.stats.last_error =
                    Some("duplicate terrain instance identity; linear content withheld".into());
                continue;
            }
            if !scene.node(owner).is_some_and(|n| n.visible) {
                continue;
            }
            if let Some(source) = assets.terrain_source(instance.asset) {
                for reference in &source.root.content_refs {
                    if reference.kind == LINEAR_CONTENT_REF_KIND {
                        wanted.insert(
                            (scene.id(), owner, reference.id.clone()),
                            (source.clone(), reference.clone(), instance.clone()),
                        );
                    }
                }
            } else {
                self.stats.last_error = Some("linear terrain source is not ready".into());
            }
        }
        for (key, mut entry) in std::mem::take(&mut self.entries) {
            if wanted
                .get(&key)
                .is_some_and(|(source, reference, instance)| {
                    Arc::ptr_eq(source, &entry.source)
                        && reference == &entry.reference
                        && instance.instance_id == entry.instance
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
                    resources,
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
            + self.retired.iter().map(|r| r.bytes).sum::<u64>();
        let mut meshes = self
            .entries
            .values()
            .flat_map(|e| e.draws.values())
            .map(Vec::len)
            .sum::<usize>();
        for (key, (source, reference, instance)) in wanted {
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
                        source: source.clone(),
                        reference,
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
            if entry.request.as_ref().is_some_and(|r| r.is_pending()) {
                self.stats.pending_manifests += 1;
                self.stats.is_settled = false;
            }
            if let Some(error) = &entry.error {
                self.stats.last_error = Some(error.clone());
                self.stats.is_settled = false;
            }
            let translation = crate::terrain_content::translation(scene, key.1);
            let focus = translation.and_then(|translation| {
                crate::terrain_content::focus(
                    scene,
                    &instance,
                    &source.root,
                    translation,
                    camera.position.into(),
                )
            });
            if translation.is_none()
                || focus.is_none()
                || scene.world_origin().cell_size_m != source.root.grid.cell_size_m
            {
                if let Some(stream) = &mut entry.stream {
                    stream.clear();
                }
                let draws = std::mem::take(&mut entry.draws)
                    .into_values()
                    .flatten()
                    .collect::<Vec<_>>();
                meshes = meshes.saturating_sub(draws.len());
                self.retire(draws, assets, resources);
                self.stats.last_error=Some("linear content requires a valid translation-only origin with matching terrain metric".into());
                self.entries.insert(key, entry);
                continue;
            }
            if let (Some(stream), Some(translation)) = (&mut entry.stream, translation) {
                if let Some(focus) = focus {
                    if let Err(error) = stream.update(&[TerrainLinearFocus {
                        base_cells: focus.base_cells,
                        offset_m: focus.offset_m,
                    }]) {
                        self.stats.last_error = Some(error.to_string());
                        stream.clear();
                    }
                }
                let stats = stream.stats();
                self.stats.is_settled &= stats.is_settled && stats.last_error.is_none();
                if stats.last_error.is_some() {
                    self.stats.last_error.clone_from(&stats.last_error);
                }
                self.stats.residency.push(stats);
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
                    self.retire(draws, assets, resources);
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
                                let handle = assets.geometries.add(geometry);
                                let (asset, version, identity) =
                                    assets.geometries.get_entry_with_identity(handle).unwrap();
                                if !resources
                                    .prepare_geometry_exact(handle, &asset, version, identity)
                                {
                                    assets.geometries.remove(handle);
                                    entry.error = Some("linear geometry upload failed".into());
                                    break;
                                }
                                let gpu = resources.get_geometry(handle).unwrap();
                                let bytes = gpu
                                    .vertex_buffers
                                    .iter()
                                    .map(wgpu::Buffer::size)
                                    .sum::<u64>()
                                    + gpu.index_buffer.as_ref().map_or(0, |(b, _, _, _)| b.size());
                                allocated += bytes;
                                self.stats.upload_bytes_this_frame += bytes;
                                draws.push(Draw {
                                    geometry: handle,
                                    mesh: DrawPlacement::new(
                                        mesh,
                                        &snapshot.source.manifest.namespace,
                                    ),
                                    bytes,
                                    cpu_bytes: (mesh.vertices.len() * 32 + mesh.indices.len() * 4)
                                        as u64,
                                });
                            }
                            if draws.len() == page.meshes.len() {
                                meshes += draws.len();
                                entry.draws.insert(*region, draws);
                            } else {
                                self.retire(draws, assets, resources);
                                self.stats.last_error = entry.error.clone();
                                self.stats.is_settled = false;
                            }
                        }
                        if let Some(draws) = entry.draws.get(region) {
                            for draw in draws {
                                if state.as_ref().is_some_and(|state| {
                                    state.suppressed_ids.contains(&draw.mesh.object_id)
                                }) {
                                    self.stats.suppressed_meshes += 1;
                                    continue;
                                }
                                if self.append(
                                    frame,
                                    scene,
                                    assets,
                                    key.1,
                                    &instance,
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
        &self,
        frame: &mut TerrainFrameSnapshot,
        scene: &Scene,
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
                - i128::from(scene.world_origin().base_cells[axis]);
            position[axis * 2] = delta as f64 * root.grid.cell_size_m[axis]
                + instance.anchor_offset_m[axis * 2]
                + translation[axis * 2];
        }
        position[1] = draw.mesh.origin_height_m + instance.anchor_offset_m[1] + translation.y
            - scene.world_origin().height_m;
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
            prev_world_matrix: world,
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
