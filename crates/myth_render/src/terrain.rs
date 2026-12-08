//! Renderer-owned terrain residency. Author Scene contains only TerrainInstance.
pub(crate) mod attachments;
#[cfg(not(target_arch = "wasm32"))]
mod publication;
pub(crate) mod retirement;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use publication::ResidentTerrainView;
#[cfg(not(target_arch = "wasm32"))]
pub use publication::{ReadyTerrainPages, TerrainDemand};

use crate::{
    core::ResourceManager,
    graph::extracted::{
        ExtractedRenderItem, ExtractedScene, ItemShaderFeatures, capture_coherent_material_facts,
    },
    renderer::FrameTime,
};
use glam::{Affine3A, DVec3, Mat4, Vec3};
use myth_assets::terrain::{
    PreparedTerrainMaterial, TerrainLayerCache, prepare_terrain_cut_material_cached,
};
use myth_assets::{
    AssetServer,
    terrain::{
        PreparedTerrainCut, PreparedTerrainPatch, TerrainFocus, TerrainOwnerInput, TerrainRuntime,
        TerrainRuntimeConfig, TerrainRuntimeState, TerrainRuntimeStats,
    },
};
use myth_core::NodeHandle;
use myth_resources::{
    BoundingBox, GeometryHandle, Material, TerrainHandle,
    material::{RenderableMaterialTrait, TerrainMaterial},
};
use myth_scene::{OriginToken, Scene, SceneFrameId, camera::RenderCamera};
use myth_terrain::{PageCoord, TerrainMaterialProfile, TerrainQueryError, TerrainQueryQuality};
use serde::Serialize;
use slotmap::Key;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub(crate) fn same_cell_size(left: [f64; 2], right: [f64; 2]) -> bool {
    // Validated grid cell sizes are positive and finite, so bit equality is exact.
    left.map(f64::to_bits) == right.map(f64::to_bits)
}

/// CPU instance facts captured for the exact terrain cut drawn by this frame.
#[derive(Clone, Debug)]
pub struct ExtractedTerrainInstance {
    pub scene_id: u32,
    pub owner: NodeHandle,
    pub asset: TerrainHandle,
    pub asset_identity: u64,
    pub revision_id: String,
    pub origin_epoch: u64,
    pub cut_generation: u64,
    pub patch_count: usize,
}

/// A hit on the renderer's current LOD/morph geometry. This quality is never
/// suitable as an authoritative character collision surface.
#[derive(Clone, Debug)]
pub struct TerrainVisualHit {
    pub owner: NodeHandle,
    pub page: PageCoord,
    pub distance: f64,
    pub position: [f64; 3],
    pub normal: [f64; 3],
    pub quality: TerrainQueryQuality,
    pub revision_id: String,
    pub origin_epoch: u64,
    pub origin_token: myth_scene::OriginToken,
    pub asset: TerrainHandle,
    pub asset_identity: u64,
    instance: myth_scene::TerrainInstance,
    frame: myth_terrain::TerrainQueryFrame,
}
impl TerrainVisualHit {
    /// Reject a delayed selection after rebasing, instance removal or source replacement.
    #[must_use]
    pub fn is_current(&self, scene: &Scene, assets: &AssetServer) -> bool {
        if !self.origin_token.is_current(scene)
            || scene.terrain_instance(self.owner) != Some(&self.instance)
            || !assets
                .terrains
                .get_entry_with_identity(self.asset)
                .is_some_and(|(asset, _, identity)| {
                    identity == self.asset_identity && asset.root.revision_id == self.revision_id
                })
        {
            return false;
        }
        TerrainOwnerInput::ancestor_translation(scene, self.owner)
            .is_some_and(|translation| translation == DVec3::from_array(self.frame.translation_m))
    }
}

#[derive(Clone, Debug)]
pub struct TerrainRenderConfig {
    pub enabled: bool,
    pub content: crate::terrain_content::TerrainContentRenderConfig,
    pub linear: crate::terrain_linear::TerrainLinearRenderConfig,
    pub runtime: TerrainRuntimeConfig,
    /// Geometry allocations, including staging and retired submissions.
    pub max_gpu_geometry_bytes: u64,
    /// Surface upload bytes shared by views of the same scene publication in
    /// one render tick. A new publication or tick starts a fresh allowance.
    pub max_upload_bytes_per_frame: u64,
    pub max_gpu_texture_bytes: u64,
    pub max_gpu_material_bytes: u64,
    pub max_material_cpu_bytes: u64,
    pub material_profile: TerrainMaterialProfile,
    pub max_instances: usize,
    pub camera_focus: TerrainFocus,
    pub extra_focuses: Vec<TerrainFocus>,
}
impl Default for TerrainRenderConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            content: crate::terrain_content::TerrainContentRenderConfig::default(),
            linear: crate::terrain_linear::TerrainLinearRenderConfig::default(),
            runtime: TerrainRuntimeConfig::default(),
            max_gpu_geometry_bytes: 128 * 1024 * 1024,
            max_upload_bytes_per_frame: 16 * 1024 * 1024,
            max_gpu_texture_bytes: 256 * 1024 * 1024,
            max_gpu_material_bytes: 4 * 1024 * 1024,
            max_material_cpu_bytes: 128 * 1024 * 1024,
            material_profile: TerrainMaterialProfile::default(),
            max_instances: 16,
            camera_focus: TerrainFocus::default(),
            extra_focuses: Vec::new(),
        }
    }
}

/// Published owner facts shared by every camera maintaining this scene.
#[derive(Default)]
pub(crate) struct TerrainOwners {
    owners: BTreeMap<(u32, NodeHandle), TerrainViewOwner>,
    pub(crate) duplicate_instances: BTreeSet<uuid::Uuid>,
}

pub(crate) struct TerrainViewInput<'a> {
    pub(crate) terrain: &'a TerrainOwners,
    pub(crate) cameras: &'a [TerrainCamera],
    height: u32,
    /// The ordinary composer collects draw rows. Independent views select them from ready pages.
    pub(crate) collect_draws: bool,
}

pub(crate) struct TerrainCamera {
    #[cfg(not(target_arch = "wasm32"))]
    source: u128,
    pub(crate) position: Vec3,
    vertical_scale: f64,
}

impl TerrainCamera {
    fn new(camera: &RenderCamera) -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            source: camera.camera_id,
            position: camera.position.into(),
            vertical_scale: f64::from(camera.unjittered_projection.y_axis.y.abs()) * 0.5,
        }
    }
}

pub(crate) struct TerrainViewOwner {
    pub(crate) input: TerrainOwnerInput,
    draw_surface: bool,
}

impl TerrainOwners {
    pub(crate) fn attachment_owners(&self) -> impl Iterator<Item = &TerrainOwnerInput> {
        self.owners
            .values()
            .map(|owner| &owner.input)
            .filter(|owner| {
                !self
                    .duplicate_instances
                    .contains(&owner.instance.instance_id)
            })
    }

    pub(crate) fn capture(scene: &Scene, assets: &AssetServer) -> Self {
        let mut input = Self::default();
        if scene.terrain_instances.is_empty() {
            return input;
        }
        let legacy = scene.terrain_owners_with_generated_meshes();
        let mut identities = BTreeSet::new();
        for (owner, instance) in &scene.terrain_instances {
            if !identities.insert(instance.instance_id) {
                input.duplicate_instances.insert(instance.instance_id);
            }
            if scene.node(owner).is_some_and(|node| node.visible) {
                let key = (scene.id(), owner);
                if let Some(facts) = TerrainOwnerInput::capture(scene, owner, assets) {
                    input.owners.insert(
                        key,
                        TerrainViewOwner {
                            input: facts,
                            draw_surface: !legacy.contains(&owner),
                        },
                    );
                }
            }
        }
        input
    }
}

impl TerrainRenderConfig {
    fn is_enabled(&self) -> bool {
        self.enabled
            && self.max_instances > 0
            && self.max_gpu_geometry_bytes > 0
            && self.max_upload_bytes_per_frame > 0
    }
}

/// Only these feature switches affect which authored surfaces a view can extract.
#[derive(Clone, Copy)]
struct SurfaceFeatures {
    enabled: bool,
    content: bool,
    linear: bool,
}

impl From<&TerrainRenderConfig> for SurfaceFeatures {
    fn from(config: &TerrainRenderConfig) -> Self {
        Self {
            enabled: config.is_enabled(),
            content: config.content.enabled,
            linear: config.linear.enabled,
        }
    }
}

impl SurfaceFeatures {
    fn visit(
        self,
        scene: &Scene,
        assets: &AssetServer,
        mut select: impl FnMut(&TerrainOwnerInput, u64) -> Result<(), String>,
    ) -> Result<(), String> {
        if !self.enabled || scene.terrain_instances.is_empty() {
            return Ok(());
        }
        let legacy = scene.terrain_owners_with_generated_meshes();
        for (owner, _) in &scene.terrain_instances {
            if !scene.node(owner).is_some_and(|node| node.visible) {
                continue;
            }
            let input = TerrainOwnerInput::capture(scene, owner, assets)
                .ok_or("terrain owner disappeared during extraction")?;
            let (identity, _) = input
                .current_source_with_identity(assets)
                .ok_or("terrain source is unavailable during extraction")?;
            if !legacy.contains(&owner) {
                select(&input, identity)?;
            }
        }
        Ok(())
    }
}

/// Terrain state for one render attempt. Only live terrain views carry streaming
/// demands. Every view publishes its world origin when its draw enters the queue.
pub(crate) struct TerrainView<'a> {
    pub(crate) demand: Option<std::sync::Arc<TerrainOwners>>,
    pub(crate) publication: SceneFrameId,
    pub(crate) origin_epoch: u64,
    pub(crate) config: &'a TerrainRenderConfig,
    pub(crate) runtime: &'a mut TerrainRenderRuntime,
}

impl TerrainView<'_> {
    pub(crate) fn prepare(
        &mut self,
        assets: &AssetServer,
        time: FrameTime,
        resources: &mut ResourceManager,
        scene: &mut ExtractedScene,
        camera: &RenderCamera,
        height: u32,
    ) {
        let cameras = [TerrainCamera::new(camera)];
        let input = self.demand.as_ref().map(|terrain| TerrainViewInput {
            terrain,
            cameras: &cameras,
            height,
            collect_draws: true,
        });
        if let Some(terrain) = self.runtime.maintain(
            self.publication,
            input,
            assets,
            time,
            self.config,
            resources,
        ) {
            scene.append_terrain(terrain);
        }
    }

    pub(crate) fn commit_origin(&mut self, camera: u128, renderer_frame: u64) {
        let origin = OriginToken {
            scene_id: self.publication.scene_id(),
            epoch: self.origin_epoch,
        };
        self.runtime.commit_origin(camera, origin, renderer_frame);
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainRenderStats {
    pub instances: usize,
    pub retiring_instances: usize,
    pub active_pages: usize,
    pub staged_pages: usize,
    pub active_gpu_bytes: u64,
    pub staged_gpu_bytes: u64,
    pub retired_gpu_bytes: u64,
    pub active_texture_bytes: u64,
    pub staged_texture_bytes: u64,
    pub retired_texture_bytes: u64,
    pub gpu_material_bytes: u64,
    pub material_cpu_bytes: u64,
    pub active_lods: BTreeMap<u32, usize>,
    /// Coordinates of the exact published cuts, captured only when stats are requested.
    pub active_cuts: Vec<TerrainActiveCutStats>,
    pub morphing_pages: usize,
    /// Surface uploads charged to the current publication and render tick.
    pub upload_bytes_this_frame: u64,
    pub high_water_gpu_bytes: u64,
    pub cut_activations: u64,
    pub stale_cuts_rejected: u64,
    pub origin_resets: u64,
    pub origin_epoch: u64,
    pub is_settled: bool,
    pub last_error: Option<String>,
    pub runtime: Vec<TerrainRuntimeStats>,
    /// Cancelled workers remain admitted until their allocations are drained.
    pub retiring_runtime: Vec<TerrainRuntimeStats>,
}

/// Read-only publication evidence; owner keys are process-local diagnostics.
#[derive(Clone, Debug, Serialize)]
pub struct TerrainActiveCutStats {
    pub scene_id: u32,
    pub owner_key: u64,
    pub generation: u64,
    pub root_bounds: myth_terrain::TileBounds,
    pub pages: Vec<TerrainActiveCutPage>,
}

/// Serializable coordinates for publication diagnostics, separate from the file format.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct TerrainActiveCutPage {
    pub lod: u32,
    pub x: i64,
    pub z: i64,
}

#[derive(Clone, Default)]
pub(crate) struct TerrainFrameSnapshot {
    pub(crate) items: Vec<ExtractedRenderItem>,
    pub(crate) instances: Vec<ExtractedTerrainInstance>,
    pub(crate) caster_bounds: Option<BoundingBox>,
}

struct DrawPatch {
    geometry: GeometryHandle,
    geometry_identity: u64,
    bytes: u64,
    morph_material: Option<Arc<Material>>,
    surface: Arc<PreparedTerrainMaterial>,
    uniform: (u64, u64),
    profile: TerrainMaterialProfile,
}
struct PatchPrepareError {
    message: String,
    retire: Option<Box<DrawPatch>>,
}
impl From<String> for PatchPrepareError {
    fn from(message: String) -> Self {
        Self {
            message,
            retire: None,
        }
    }
}
impl From<&str> for PatchPrepareError {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}
struct ResidentCut {
    #[cfg(not(target_arch = "wasm32"))]
    published: parking_lot::Mutex<publication::CachedCut>,
    lease: std::sync::OnceLock<Arc<()>>,
    phase_lease: std::sync::OnceLock<Arc<()>>,
    cut: Arc<PreparedTerrainCut>,
    patches: Vec<DrawPatch>,
    started: f64,
    alpha: f32,
    previous_alpha: f32,
}
impl ResidentCut {
    fn has_settled_morph(&self) -> bool {
        self.alpha.to_bits() == 1.0_f32.to_bits()
            && self.previous_alpha.to_bits() == 1.0_f32.to_bits()
    }
}
struct StagingCut {
    cut: Arc<PreparedTerrainCut>,
    patches: Vec<DrawPatch>,
}
struct Entry {
    runtime: TerrainRuntime,
    active: Option<ResidentCut>,
    staging: Option<StagingCut>,
}
#[derive(Default)]
pub(crate) struct TerrainRenderRuntime {
    pub(crate) content: crate::terrain_content::TerrainContentRenderRuntime,
    pub(crate) linear: crate::terrain_linear::TerrainLinearRenderRuntime,
    assets: Option<AssetServer>,
    entries: BTreeMap<(u32, NodeHandle), Entry>,
    retiring_runtimes: Vec<TerrainRuntime>,
    retired: retirement::TerrainRetirement,
    layer_cache: TerrainLayerCache,
    stats: TerrainRenderStats,
    view_origins: BTreeMap<u128, (OriginToken, u64)>,
    last_origin_collection: u64,
    upload_frame: Option<(SceneFrameId, u64)>,
    #[cfg(not(target_arch = "wasm32"))]
    latest_demand: u64,
}

impl TerrainRenderRuntime {
    pub(crate) fn maintain(
        &mut self,
        publication: SceneFrameId,
        input: Option<TerrainViewInput<'_>>,
        assets: &AssetServer,
        time: FrameTime,
        config: &TerrainRenderConfig,
        resources: &mut ResourceManager,
    ) -> Option<TerrainFrameSnapshot> {
        let released = self.retired.collect_completed(resources);
        let terrain = if let Some(input) = input {
            resources.retire_removed_geometries(assets);
            Some(self.prepare(publication, &input, assets, time, config, resources))
        } else {
            if released {
                self.refresh_stats();
            }
            self.linear.maintain(resources);
            None
        };
        self.retired.fence_ready(resources);
        self.linear.fence_ready(resources);
        terrain
    }

    /// Read the currently admitted surface cuts without polling a streamer,
    /// selecting another LOD, advancing morph time or charging an upload.
    pub(crate) fn extract_surfaces(
        &self,
        scene: &Scene,
        assets: &AssetServer,
        config: &TerrainRenderConfig,
    ) -> Result<Option<TerrainFrameSnapshot>, String> {
        let mut frame = TerrainFrameSnapshot::default();
        SurfaceFeatures::from(config).visit(scene, assets, |input, _| {
            let active = self
                .entries
                .get(&(input.scene_id, input.owner))
                .and_then(|entry| entry.active.as_ref())
                .filter(|active| {
                    self.assets
                        .as_ref()
                        .is_some_and(|domain| domain.same_namespace(assets))
                        && active.cut.matches_input(input, assets)
                        && active.patches.iter().all(|patch| {
                            patch.surface.is_current() && patch.profile == config.material_profile
                        })
                })
                .ok_or("terrain surface requires a current resident cut on this renderer")?;
            if append_cut(Some(&mut frame), active, assets).is_err() {
                return Err("terrain cut assets changed during extraction".into());
            }
            Ok(())
        })?;
        Ok((!frame.instances.is_empty()).then_some(frame))
    }

    pub(crate) fn ready_attachments(
        &self,
        config: &TerrainRenderConfig,
    ) -> attachments::ReadyAttachments {
        attachments::ReadyAttachments::publish(self, config)
    }

    pub(crate) fn raycast(
        &self,
        scene: &Scene,
        assets: &AssetServer,
        origin: [f64; 3],
        direction: [f64; 3],
        maximum: f64,
    ) -> Result<Option<TerrainVisualHit>, TerrainQueryError> {
        let origin = glam::DVec3::from_array(origin);
        let direction = glam::DVec3::from_array(direction);
        if !origin.is_finite()
            || !direction.is_finite()
            || direction.length() == 0.0
            || !maximum.is_finite()
            || maximum < 0.0
        {
            return Err(TerrainQueryError::InvalidInput);
        }
        let direction = direction.normalize();
        if scene.terrain_instances.iter().any(|(owner, _)| {
            scene.node(owner).is_some_and(|node| node.visible)
                && self
                    .entries
                    .get(&(scene.id(), owner))
                    .is_none_or(|entry| entry.active.is_none())
        }) {
            return Err(TerrainQueryError::Unavailable);
        }
        let mut best: Option<TerrainVisualHit> = None;
        let mut examined = 0usize;
        for entry in self.entries.values() {
            let Some(active) = &entry.active else {
                continue;
            };
            if active.cut.scene_id != scene.id() {
                continue;
            }
            if !active.cut.is_current(scene, assets)
                || active
                    .patches
                    .iter()
                    .any(|patch| !patch.surface.is_current())
            {
                return Err(TerrainQueryError::Unavailable);
            }
            for patch in &active.cut.patches {
                let geometry = &patch.geometry;
                let position = geometry
                    .get_attribute("position")
                    .ok_or(TerrainQueryError::Unavailable)?;
                let indices = geometry
                    .index_attribute()
                    .ok_or(TerrainQueryError::Unavailable)?;
                let bytes = indices
                    .data
                    .as_ref()
                    .ok_or(TerrainQueryError::Unavailable)?;
                let index_size = match indices.format {
                    wgpu::IndexFormat::Uint16 => 2,
                    wgpu::IndexFormat::Uint32 => 4,
                };
                for triangle in bytes.chunks_exact(index_size * 3) {
                    examined += 1;
                    if examined > 1_000_000 {
                        return Err(TerrainQueryError::BudgetExceeded);
                    }
                    let mut vertices = [glam::DVec3::ZERO; 3];
                    for i in 0..3 {
                        let index = if index_size == 2 {
                            u32::from(u16::from_ne_bytes(
                                triangle[i * 2..i * 2 + 2].try_into().unwrap(),
                            ))
                        } else {
                            u32::from_ne_bytes(triangle[i * 4..i * 4 + 4].try_into().unwrap())
                        };
                        let target = position
                            .read_vec3(index)
                            .ok_or(TerrainQueryError::Unavailable)?;
                        let vertex = geometry
                            .get_attribute("terrain_morph_position")
                            .and_then(|attribute| attribute.read_vec3(index))
                            .map_or(target, |previous| previous.lerp(target, active.alpha));
                        vertices[i] = vertex.as_dvec3() + glam::DVec3::from_array(patch.offset_m);
                    }
                    let [corner, edge_corner, other_corner] = vertices;
                    let edge = edge_corner - corner;
                    let other = other_corner - corner;
                    let cross = direction.cross(other);
                    let determinant = edge.dot(cross);
                    if determinant.abs() <= 1e-14 {
                        continue;
                    }
                    let inverse = 1.0 / determinant;
                    let relative = origin - corner;
                    let edge_weight = relative.dot(cross) * inverse;
                    if !(0.0..=1.0).contains(&edge_weight) {
                        continue;
                    }
                    let relative_cross = relative.cross(edge);
                    let other_weight = direction.dot(relative_cross) * inverse;
                    if other_weight < 0.0 || edge_weight + other_weight > 1.0 {
                        continue;
                    }
                    let distance = other.dot(relative_cross) * inverse;
                    if distance < 0.0
                        || distance > maximum
                        || best.as_ref().is_some_and(|hit| distance >= hit.distance)
                    {
                        continue;
                    }
                    best = Some(TerrainVisualHit {
                        owner: active.cut.owner,
                        page: patch.coord,
                        distance,
                        position: (origin + direction * distance).to_array(),
                        normal: edge.cross(other).normalize().to_array(),
                        quality: TerrainQueryQuality::VisualLod(patch.coord.lod),
                        revision_id: active.cut.revision_id.clone(),
                        origin_epoch: active.cut.origin_epoch,
                        origin_token: scene.origin_token(),
                        asset: active.cut.instance.asset,
                        asset_identity: active.cut.asset_identity,
                        instance: active.cut.instance.clone(),
                        frame: active.cut.frame,
                    });
                }
            }
        }
        Ok(best)
    }
    pub(crate) fn stats(&self) -> TerrainRenderStats {
        let mut stats = self.stats.clone();
        stats.active_cuts = self
            .entries
            .values()
            .filter_map(|entry| entry.active.as_ref())
            .map(|active| TerrainActiveCutStats {
                scene_id: active.cut.scene_id,
                owner_key: active.cut.owner.data().as_ffi(),
                generation: active.cut.generation,
                root_bounds: active.cut.root.base_tile_bounds,
                pages: active
                    .cut
                    .patches
                    .iter()
                    .map(|patch| TerrainActiveCutPage {
                        lod: patch.coord.lod,
                        x: patch.coord.x,
                        z: patch.coord.z,
                    })
                    .collect(),
            })
            .collect();
        stats
    }
    pub(crate) fn retry(&mut self) {
        for entry in self.entries.values_mut() {
            entry.runtime.retry();
        }
    }
    pub(crate) fn camera_for_origin(
        &self,
        mut camera: RenderCamera,
        origin: OriginToken,
    ) -> RenderCamera {
        if self
            .view_origins
            .get(&camera.camera_id)
            .is_some_and(|(previous, _)| *previous != origin)
        {
            camera.camera_cut = 1;
        }
        camera
    }

    /// Commit only the origin of a view whose draw reached the queue.
    pub(crate) fn commit_origin(&mut self, view: u128, origin: OriginToken, renderer_frame: u64) {
        let previous = self.view_origins.insert(view, (origin, renderer_frame));
        if previous.is_some_and(|(previous, _)| previous != origin) {
            self.stats.origin_resets += 1;
        }
        // Owned and batched views also advance the renderer frame, including
        // when terrain residency has no work. Amortize expiry across views.
        if renderer_frame.saturating_sub(self.last_origin_collection) >= 64 {
            self.view_origins
                .retain(|_, (_, last)| renderer_frame.saturating_sub(*last) < 600);
            self.last_origin_collection = renderer_frame;
        }
        self.stats.origin_epoch = origin.epoch;
    }

    pub(crate) fn prepare(
        &mut self,
        publication: SceneFrameId,
        input: &TerrainViewInput<'_>,
        assets: &AssetServer,
        frame_time: FrameTime,
        config: &TerrainRenderConfig,
        resources: &mut ResourceManager,
    ) -> TerrainFrameSnapshot {
        // Residency tracks the current scene domain. Multiple cameras/retries
        // share this allowance until the input publication or render tick changes.
        let upload_frame = (publication, frame_time.frame_count);
        if self.upload_frame != Some(upload_frame) {
            self.stats.upload_bytes_this_frame = 0;
            self.linear.begin_upload_frame();
            self.upload_frame = Some(upload_frame);
        }
        let time = f64::from(frame_time.time);
        self.stats.last_error = None;
        self.retiring_runtimes
            .retain_mut(|runtime| !runtime.poll_cancelled());
        if let Some(old) = self
            .assets
            .as_ref()
            .filter(|old| !old.same_namespace(assets))
            .cloned()
        {
            self.retire_all(&old);
            self.content.clear();
            self.linear.clear(resources);
        }
        self.assets = Some(assets.clone());
        if !config.is_enabled() {
            self.retire_all(assets);
            self.content.clear();
            self.linear.clear(resources);
            self.refresh_stats();
            return TerrainFrameSnapshot::default();
        }
        let surface_requested = |key: &(u32, NodeHandle)| {
            input
                .terrain
                .owners
                .get(key)
                .is_some_and(|owner| owner.draw_surface)
        };
        // Preserve existing owners when the application exceeds admission limits.
        let unavailable_slots = self.retiring_runtimes.len()
            + self
                .entries
                .iter()
                .filter(|(key, entry)| !surface_requested(key) && entry.runtime.has_pending_work())
                .count();
        let available_slots = config.max_instances.saturating_sub(unavailable_slots);
        let mut live: BTreeSet<_> = self
            .entries
            .keys()
            .filter(|key| surface_requested(key))
            .copied()
            .take(available_slots)
            .collect();
        for key in input
            .terrain
            .owners
            .iter()
            .filter_map(|(key, owner)| owner.draw_surface.then_some(*key))
        {
            if live.len() < available_slots {
                live.insert(key);
            } else if !live.contains(&key) {
                self.stats.last_error = Some(
                    "terrain instance limit reached; additional instances are not admitted".into(),
                );
                break;
            }
        }
        // Inactive scene domains retire rather than accumulating unbounded
        // world caches. Returning to a scene reuses immutable asset sources.
        let mut entries = std::mem::take(&mut self.entries);
        let mut frame = TerrainFrameSnapshot::default();
        let mut focuses: smallvec::SmallVec<[_; 1]> = input
            .cameras
            .iter()
            .map(|camera| {
                let mut focus = config.camera_focus.clone();
                focus.position_m = camera.position.to_array().map(f64::from);
                focus.pixel_scale = (camera.vertical_scale * f64::from(input.height)).max(1.0);
                focus
            })
            .collect();
        focuses.extend(config.extra_focuses.iter().cloned());
        for key in live {
            let owner = &input.terrain.owners[&key].input;
            let mut entry = entries.remove(&key).unwrap_or_else(|| {
                let mut runtime = TerrainRuntime::new(assets, key.1, config.runtime.clone());
                runtime.set_publication_gate(true);
                Entry {
                    runtime,
                    active: None,
                    staging: None,
                }
            });
            entry.runtime.set_config(config.runtime.clone());
            if let Err(error) = entry.runtime.update_published(owner, &focuses) {
                self.stats.last_error = Some(error.to_string());
            }
            let ready = entry
                .runtime
                .ready_cut()
                .filter(|cut| cut.matches_input(owner, assets));
            if entry.active.as_ref().is_some_and(|active| {
                !active.cut.matches_source(owner, assets)
                    || active.patches.iter().any(|patch| {
                        !patch.surface.is_current() || patch.profile != config.material_profile
                    })
            }) && let Some(active) = entry.active.take()
            {
                self.retired.retire_cut(active, assets);
            }
            if entry.staging.as_ref().is_some_and(|staging| {
                !staging.cut.matches_input(owner, assets)
                    || staging.patches.iter().any(|patch| {
                        !patch.surface.is_current() || patch.profile != config.material_profile
                    })
                    || ready
                        .as_ref()
                        .is_none_or(|ready| ready.generation != staging.cut.generation)
            }) && let Some(staging) = entry.staging.take()
            {
                self.retired.retire_staging(staging.patches, assets);
                self.stats.stale_cuts_rejected += 1;
            }
            if let Some(ready) = ready {
                if let Some(active) = entry.active.as_mut().filter(|active| {
                    active.cut.generation == ready.generation
                        && active.cut.asset_identity == ready.asset_identity
                }) {
                    // Origin/placement-only republishing shares every page and
                    // Geometry Arc. No read or upload is needed for migration.
                    active.cut = ready;
                } else if entry.staging.is_none() {
                    entry.staging = Some(StagingCut {
                        cut: ready,
                        patches: Vec::new(),
                    });
                }
            }
            if let Some(staging) = entry.staging.as_mut() {
                let uploaded_before = staging.patches.len();
                while staging.patches.len() < staging.cut.patches.len() {
                    let patch = &staging.cut.patches[staging.patches.len()];
                    let estimate = patch.geometry_bytes as u64;
                    let occupied = self.allocated_bytes()
                        + entries.values().map(entry_bytes).sum::<u64>()
                        + entry
                            .active
                            .as_ref()
                            .map_or(0, |cut| patch_bytes(&cut.patches))
                        + patch_bytes(&staging.patches);
                    if estimate > config.max_upload_bytes_per_frame {
                        self.stats.last_error =
                            Some("one terrain page exceeds per-frame upload budget".into());
                        break;
                    }
                    if self.stats.upload_bytes_this_frame + estimate
                        > config.max_upload_bytes_per_frame
                    {
                        break;
                    }
                    if occupied.saturating_add(estimate) > config.max_gpu_geometry_bytes {
                        self.stats.last_error =
                            Some("terrain GPU budget holds the previous complete cut".into());
                        break;
                    }
                    let material_bytes = self.material_allocations()
                        + entries.values().map(entry_material_bytes).sum::<u64>()
                        + entry
                            .active
                            .as_ref()
                            .map_or(0, |cut| surface_cpu_bytes(&cut.patches))
                        + surface_cpu_bytes(&staging.patches);
                    let texture_bytes = self.texture_allocations()
                        + entries.values().map(entry_texture_bytes).sum::<u64>()
                        + entry
                            .active
                            .as_ref()
                            .map_or(0, |cut| surface_texture_bytes(&cut.patches))
                        + surface_texture_bytes(&staging.patches);
                    let uniform_bytes = self.uniform_allocations()
                        + entries.values().map(entry_uniform_bytes).sum::<u64>()
                        + entry
                            .active
                            .as_ref()
                            .map_or(0, |cut| uniform_bytes(&cut.patches))
                        + uniform_bytes(&staging.patches);
                    match prepare_patch(
                        assets,
                        resources,
                        &mut self.layer_cache,
                        &staging.cut,
                        patch,
                        config,
                        config.max_gpu_texture_bytes.saturating_sub(texture_bytes),
                        config.max_material_cpu_bytes.saturating_sub(material_bytes),
                        config.max_gpu_material_bytes.saturating_sub(uniform_bytes),
                        config
                            .max_upload_bytes_per_frame
                            .saturating_sub(self.stats.upload_bytes_this_frame),
                    ) {
                        Ok(draw) => {
                            self.stats.upload_bytes_this_frame +=
                                draw.bytes + draw.surface.upload_bytes + draw.uniform.1;
                            staging.patches.push(draw);
                        }
                        Err(error) => {
                            self.stats.last_error = Some(error.message);
                            if let Some(draw) = error.retire {
                                self.stats.upload_bytes_this_frame +=
                                    draw.bytes + draw.surface.upload_bytes + draw.uniform.1;
                                self.retired.retire_staging(vec![*draw], assets);
                            }
                            break;
                        }
                    }
                }
                // Flush uploads before activation. The same queue orders these
                // copies before every depth, color and shadow command.
                if staging.patches.len() > uploaded_before {
                    resources.queue.submit([]);
                }
                if staging.patches.len() == staging.cut.patches.len()
                    && staging.cut.matches_input(owner, assets)
                    && staging
                        .patches
                        .iter()
                        .all(|patch| patch.surface.is_current())
                {
                    let staging = entry.staging.take().unwrap();
                    if let Some(old) = entry.active.take() {
                        self.retired.retire_cut(old, assets);
                    }
                    entry.active = Some(ResidentCut {
                        #[cfg(not(target_arch = "wasm32"))]
                        published: parking_lot::Mutex::default(),
                        lease: std::sync::OnceLock::default(),
                        phase_lease: std::sync::OnceLock::default(),
                        cut: staging.cut,
                        patches: staging.patches,
                        started: time,
                        alpha: 0.0,
                        previous_alpha: 0.0,
                    });
                    self.stats.cut_activations += 1;
                }
            }
            if let Some(active) = entry.active.as_mut()
                && active.cut.matches_input(owner, assets)
            {
                self.update_morph(active, resources, time, config, || {
                    entries.values().map(entry_uniform_bytes).sum::<u64>()
                        + entry
                            .staging
                            .as_ref()
                            .map_or(0, |staging| uniform_bytes(&staging.patches))
                });
                if let Err(failure) =
                    append_cut(input.collect_draws.then_some(&mut frame), active, assets)
                {
                    self.stats.last_error =
                        Some("terrain cut assets changed before extraction".into());
                    if matches!(failure, CutExtractError::StalePage) {
                        let stale = entry.active.take().expect("selected resident cut");
                        self.retired.retire_cut(stale, assets);
                    }
                } else if active.alpha >= 1.0 {
                    if active.cut.settle_to.is_some() {
                        entry.runtime.complete_transition(active.cut.generation);
                    } else {
                        entry.runtime.acknowledge_cut(active.cut.generation);
                    }
                }
            }
            self.entries.insert(key, entry);
        }
        for (_, mut retired) in entries {
            if let Some(active) = retired.active.take() {
                self.retired.retire_cut(active, assets);
            }
            if let Some(staging) = retired.staging.take() {
                self.retired.retire_staging(staging.patches, assets);
            }
            retired.runtime.cancel_updates();
            if retired.runtime.has_pending_work() {
                self.retiring_runtimes.push(retired.runtime);
            }
        }
        self.refresh_stats();
        self.content
            .prepare(input, assets, &config.content, &mut frame);
        self.linear
            .prepare(input, assets, &config.linear, &mut frame, resources);
        frame
    }

    fn update_morph(
        &mut self,
        active: &mut ResidentCut,
        resources: &mut ResourceManager,
        time: f64,
        config: &TerrainRenderConfig,
        remaining_entry_uniforms: impl FnOnce() -> u64,
    ) {
        if active.has_settled_morph() {
            return;
        }
        let duration = active
            .cut
            .patches
            .iter()
            .map(|patch| patch.morph_duration_s)
            .fold(0.0f32, f32::max);
        let desired = if duration <= 0.0 {
            1.0
        } else {
            (((time - active.started) / f64::from(duration)).clamp(0.0, 1.0) as f32)
                .max(active.alpha)
        };
        let bytes = active
            .patches
            .iter()
            .filter(|patch| patch.morph_material.is_some())
            .map(|patch| patch.uniform.1)
            .sum::<u64>();
        if bytes == 0 {
            active.alpha = 1.0;
            active.previous_alpha = 1.0;
            return;
        }
        if [active.alpha, active.previous_alpha].partial_cmp(&[desired; 2])
            == Some(std::cmp::Ordering::Equal)
        {
            return;
        }
        if bytes
            > config
                .max_upload_bytes_per_frame
                .saturating_sub(self.stats.upload_bytes_this_frame)
        {
            return;
        }
        // Frozen recipes address their old GPU uniform by logical ID. Only a
        // published phase with outstanding readers needs a second allocation.
        let fork = active
            .phase_lease
            .get()
            .is_some_and(|lease| Arc::strong_count(lease) > 1);
        if fork {
            let allocated = self.uniform_allocations()
                + remaining_entry_uniforms()
                + uniform_bytes(&active.patches);
            if bytes > config.max_gpu_material_bytes.saturating_sub(allocated) {
                return;
            }
        }

        let mut retired = Vec::new();
        for patch in &mut active.patches {
            let Some(material) = &patch.morph_material else {
                continue;
            };
            let terrain = material
                .as_custom::<TerrainMaterial>()
                .expect("generated terrain page uses TerrainMaterial");
            if fork {
                retired.push((patch.surface.material, patch.uniform));
                terrain.fork_morph_phase(desired, active.alpha);
            } else {
                terrain.set_morph_phase(desired, active.alpha);
            }
            let uniform = terrain.uniform_buffer();
            terrain.with_uniform_bytes(&mut |bytes| {
                resources.ensure_buffer_ref(&uniform, bytes);
            });
            if fork {
                patch.uniform = (uniform.id(), uniform.size() as u64);
                resources.retain_terrain_uniform(uniform.id());
            }
        }
        if fork {
            self.retired
                .retire_uniforms(retired, active.phase_lease.take());
        }
        active.previous_alpha = active.alpha;
        active.alpha = desired;
        self.stats.upload_bytes_this_frame += bytes;
    }

    fn allocated_bytes(&self) -> u64 {
        self.entries.values().map(entry_bytes).sum::<u64>() + self.retired.geometry_bytes()
    }
    fn texture_allocations(&self) -> u64 {
        self.layer_cache.texture_bytes()
            + self.entries.values().map(entry_texture_bytes).sum::<u64>()
            + self
                .retired
                .pages()
                .map(|patch| patch.surface.texture_bytes)
                .sum::<u64>()
    }
    fn material_allocations(&self) -> u64 {
        self.layer_cache.cpu_bytes()
            + self.entries.values().map(entry_material_bytes).sum::<u64>()
            + self
                .retired
                .pages()
                .map(|patch| patch.surface.cpu_bytes)
                .sum::<u64>()
    }
    fn uniform_allocations(&self) -> u64 {
        self.entries.values().map(entry_uniform_bytes).sum::<u64>() + self.retired.uniform_bytes()
    }
    fn retire_all(&mut self, assets: &AssetServer) {
        for (_, mut entry) in std::mem::take(&mut self.entries) {
            if let Some(cut) = entry.active.take() {
                self.retired.retire_cut(cut, assets);
            }
            if let Some(cut) = entry.staging.take() {
                self.retired.retire_staging(cut.patches, assets);
            }
            entry.runtime.cancel_updates();
            if entry.runtime.has_pending_work() {
                self.retiring_runtimes.push(entry.runtime);
            }
        }
    }
    fn refresh_stats(&mut self) {
        self.stats.instances = self.entries.len();
        self.stats.retiring_instances = self.retiring_runtimes.len();
        self.stats.active_pages = 0;
        self.stats.staged_pages = 0;
        self.stats.active_gpu_bytes = 0;
        self.stats.staged_gpu_bytes = 0;
        self.stats.runtime.clear();
        self.stats.retiring_runtime = self
            .retiring_runtimes
            .iter()
            .map(TerrainRuntime::stats)
            .collect();
        self.stats.is_settled =
            self.retiring_runtimes.is_empty() && self.stats.last_error.is_none();
        self.stats.active_lods.clear();
        self.stats.morphing_pages = 0;
        self.stats.active_texture_bytes = 0;
        self.stats.staged_texture_bytes = 0;
        for entry in self.entries.values() {
            if let Some(cut) = &entry.active {
                self.stats.active_pages += cut.patches.len();
                self.stats.active_gpu_bytes += patch_bytes(&cut.patches);
                self.stats.active_texture_bytes += surface_texture_bytes(&cut.patches);
                for patch in &cut.cut.patches {
                    *self.stats.active_lods.entry(patch.coord.lod).or_default() += 1;
                }
                self.stats.is_settled &= cut.cut.settle_to.is_none();
                if cut.alpha < 1.0 {
                    self.stats.morphing_pages += cut
                        .patches
                        .iter()
                        .filter(|patch| patch.morph_material.is_some())
                        .count();
                }
            }
            if let Some(cut) = &entry.staging {
                self.stats.staged_pages += cut.cut.patches.len() - cut.patches.len();
                self.stats.staged_gpu_bytes += patch_bytes(&cut.patches);
                self.stats.staged_texture_bytes += surface_texture_bytes(&cut.patches);
                self.stats.is_settled = false;
            }
            let runtime = entry.runtime.stats();
            self.stats.is_settled &= runtime.state == TerrainRuntimeState::CpuReady
                && entry.runtime.is_settled()
                && entry.active.is_some();
            self.stats.runtime.push(runtime);
        }
        self.stats.retired_gpu_bytes = self.retired.geometry_bytes();
        self.stats.retired_texture_bytes = self
            .retired
            .pages()
            .map(|patch| patch.surface.texture_bytes)
            .sum::<u64>();
        // Shared arrays have one allocation even while several cuts reference
        // them. Attribute each to active, otherwise staging, otherwise retired
        // ownership, preserving an additive and exact retirement ledger.
        let mut shared = BTreeSet::new();
        for entry in self.entries.values() {
            if let Some(cut) = &entry.active {
                for patch in &cut.patches {
                    if shared.insert(patch.surface.shared_allocation_id()) {
                        self.stats.active_texture_bytes += patch.surface.shared_texture_bytes();
                    }
                }
            }
        }
        for entry in self.entries.values() {
            if let Some(cut) = &entry.staging {
                for patch in &cut.patches {
                    if shared.insert(patch.surface.shared_allocation_id()) {
                        self.stats.staged_texture_bytes += patch.surface.shared_texture_bytes();
                    }
                }
            }
        }
        for patch in self.retired.pages() {
            let surface = &patch.surface;
            if shared.insert(surface.shared_allocation_id()) {
                self.stats.retired_texture_bytes += surface.shared_texture_bytes();
            }
        }
        self.stats.material_cpu_bytes = self.material_allocations();
        self.stats.gpu_material_bytes = self.uniform_allocations();
        self.stats.is_settled &= self.stats.morphing_pages == 0;
        // Independent budgets share one total GPU high-water statistic.
        self.stats.high_water_gpu_bytes = self.stats.high_water_gpu_bytes.max(
            self.stats.active_gpu_bytes
                + self.stats.staged_gpu_bytes
                + self.stats.retired_gpu_bytes
                + self.stats.active_texture_bytes
                + self.stats.staged_texture_bytes
                + self.stats.retired_texture_bytes
                + self.stats.gpu_material_bytes,
        );
    }
}
impl Drop for TerrainRenderRuntime {
    fn drop(&mut self) {
        if let Some(assets) = &self.assets {
            for entry in self.entries.values() {
                for patch in entry
                    .active
                    .iter()
                    .flat_map(|cut| &cut.patches)
                    .chain(entry.staging.iter().flat_map(|cut| &cut.patches))
                {
                    assets
                        .geometries
                        .remove_if_identity(patch.geometry, patch.geometry_identity);
                }
            }
        }
    }
}

fn patch_bytes(patches: &[DrawPatch]) -> u64 {
    patches.iter().map(|patch| patch.bytes).sum()
}
fn entry_bytes(entry: &Entry) -> u64 {
    entry
        .active
        .as_ref()
        .map_or(0, |cut| patch_bytes(&cut.patches))
        + entry
            .staging
            .as_ref()
            .map_or(0, |cut| patch_bytes(&cut.patches))
}
fn surface_texture_bytes(patches: &[DrawPatch]) -> u64 {
    patches
        .iter()
        .map(|patch| patch.surface.texture_bytes)
        .sum()
}
fn surface_cpu_bytes(patches: &[DrawPatch]) -> u64 {
    patches.iter().map(|patch| patch.surface.cpu_bytes).sum()
}
fn uniform_bytes(patches: &[DrawPatch]) -> u64 {
    patches.iter().map(|patch| patch.uniform.1).sum()
}
fn entry_uniform_bytes(entry: &Entry) -> u64 {
    entry
        .active
        .as_ref()
        .map_or(0, |cut| uniform_bytes(&cut.patches))
        + entry
            .staging
            .as_ref()
            .map_or(0, |cut| uniform_bytes(&cut.patches))
}
fn entry_texture_bytes(entry: &Entry) -> u64 {
    entry
        .active
        .as_ref()
        .map_or(0, |cut| surface_texture_bytes(&cut.patches))
        + entry
            .staging
            .as_ref()
            .map_or(0, |cut| surface_texture_bytes(&cut.patches))
}
fn entry_material_bytes(entry: &Entry) -> u64 {
    entry
        .active
        .as_ref()
        .map_or(0, |cut| surface_cpu_bytes(&cut.patches))
        + entry
            .staging
            .as_ref()
            .map_or(0, |cut| surface_cpu_bytes(&cut.patches))
}
fn prepare_patch(
    assets: &AssetServer,
    resources: &mut ResourceManager,
    layer_cache: &mut TerrainLayerCache,
    cut: &PreparedTerrainCut,
    patch: &PreparedTerrainPatch,
    config: &TerrainRenderConfig,
    texture_budget: u64,
    cpu_budget: u64,
    uniform_budget: u64,
    upload_budget: u64,
) -> Result<DrawPatch, PatchPrepareError> {
    let estimate = patch.geometry_bytes as u64;
    // The material helper preflights source copies and generated atlases before
    // allocating. Propagate the remaining global allowances into that gate,
    // rather than checking only after the expensive temporary preparation.
    let mut profile = config.material_profile;
    profile.max_preparation_bytes = profile
        .max_preparation_bytes
        .min(cpu_budget)
        .min(upload_budget.saturating_sub(estimate));
    profile.max_page_texture_bytes = profile.max_page_texture_bytes.min(texture_budget);
    let surface = Arc::new(
        prepare_terrain_cut_material_cached(assets, cut, patch, profile, layer_cache)
            .map_err(|error| error.to_string())?,
    );
    let (material_asset, _, _) = assets
        .materials
        .get_entry_with_identity(surface.material)
        .filter(|(_, _, identity)| *identity == surface.material_identity())
        .ok_or("terrain generated material changed")?;
    let uniform = material_asset.data.uniform_buffer();
    let uniform_info = (uniform.id(), uniform.size() as u64);
    if surface.allocated_texture_bytes > texture_budget
        || surface.upload_bytes > cpu_budget
        || uniform_info.1 > uniform_budget
        || estimate + surface.upload_bytes + uniform_info.1 > upload_budget
    {
        return Err("terrain surface/upload budget holds the previous complete cut".into());
    }
    let limits = resources.device.limits();
    let [Some(weights), Some(albedo), Some(normal)] = surface
        .textures
        .map(|handle| crate::core::gpu::snapshot_asset_texture(assets, handle))
    else {
        return Err("terrain generated texture unavailable".into());
    };
    let textures = [weights, albedo, normal];
    for ((texture, expected_texture), expected_image) in textures
        .iter()
        .zip(surface.texture_identities())
        .zip(surface.image_identities())
    {
        if texture.texture_identity != expected_texture || texture.image_identity != expected_image
        {
            return Err("terrain generated texture or image changed".into());
        }
        if texture.extent.width > limits.max_texture_dimension_2d
            || texture.extent.height > limits.max_texture_dimension_2d
            || texture.extent.depth_or_array_layers > limits.max_texture_array_layers
        {
            return Err(
                "terrain material exceeds this device's texture dimensions or layer limit".into(),
            );
        }
    }
    let morph_material = patch
        .geometry
        .get_attribute("terrain_morph_position")
        .map(|_| Arc::clone(&material_asset));
    let (geometry, identity) = assets
        .geometries
        .add_shared_with_identity(Arc::clone(&patch.geometry));
    resources.retain_terrain_page(identity, &surface);
    resources.retain_terrain_uniform(uniform_info.0);
    let mut draw = DrawPatch {
        geometry,
        geometry_identity: identity,
        bytes: estimate,
        morph_material,
        surface,
        uniform: uniform_info,
        profile: config.material_profile,
    };
    if !resources.prepare_immutable_geometry(geometry, &patch.geometry, 1, identity) {
        return Err(PatchPrepareError {
            message: "terrain geometry upload failed".into(),
            retire: Some(Box::new(draw)),
        });
    }
    let gpu = resources.get_geometry(geometry).unwrap();
    draw.bytes = gpu.vertex_allocation_bytes() + gpu.index_allocation_bytes();
    for texture in textures {
        if !resources.prepare_exact_asset_texture(assets, texture) {
            return Err(PatchPrepareError {
                message: "terrain texture upload unavailable".into(),
                retire: Some(Box::new(draw)),
            });
        }
    }
    material_asset.data.with_uniform_bytes(&mut |bytes| {
        resources.ensure_buffer_ref(&uniform, bytes);
    });
    Ok(draw)
}

enum CutExtractError {
    StalePage,
    Unavailable,
}

fn append_cut(
    destination: Option<&mut TerrainFrameSnapshot>,
    active: &ResidentCut,
    assets: &AssetServer,
) -> Result<(), CutExtractError> {
    let mut frame = TerrainFrameSnapshot::default();
    let cut = &active.cut;
    let geometries = assets.geometries.read_lock();
    let materials = assets.materials.read_lock();
    for (patch, draw) in cut.patches.iter().zip(&active.patches) {
        let geometry = geometries
            .get_loaded(draw.geometry)
            .filter(|entry| entry.identity == draw.geometry_identity)
            .ok_or(CutExtractError::StalePage)?;
        let material = materials
            .get_loaded(draw.surface.material)
            .filter(|entry| entry.identity == draw.surface.material_identity())
            .ok_or(CutExtractError::StalePage)?;
        let Some(facts) = capture_coherent_material_facts(material, false) else {
            return Err(CutExtractError::Unavailable);
        };
        let translation = Vec3::from_array(patch.offset_m.map(|value| value as f32));
        if !translation.is_finite() {
            return Err(CutExtractError::Unavailable);
        }
        if destination.is_none() {
            continue;
        }
        let world = Mat4::from_translation(translation);
        let bounds = geometry
            .bounding_box
            .transform(&Affine3A::from_translation(translation));
        let cast_shadows = cut.instance.cast_shadows && facts.casts_shadows;
        if cast_shadows {
            frame.caster_bounds = Some(frame.caster_bounds.map_or(bounds, |old| BoundingBox {
                min: old.min.min(bounds.min),
                max: old.max.max(bounds.max),
            }));
        }
        frame.items.push(ExtractedRenderItem {
            node_handle: cut.owner,
            world_matrix: world,
            geometry: draw.geometry,
            material: draw.surface.material,
            geometry_asset_version: geometry.version,
            geometry_asset_identity: geometry.identity,
            geometry_structure_version: 0,
            geometry_layout_version: 0,
            geometry_topology: wgpu::PrimitiveTopology::TriangleList,
            geometry_index_format: None,
            geometry_index_count: 0,
            geometry_has_morph_targets: false,
            morph: None,
            geometry_has_vertex_attributes: false,
            geometry_has_instanced_attributes: false,
            material_asset_version: material.version,
            material_asset_identity: material.identity,
            material_version: facts.material_version,
            material_gpu_scene_compatible: false,
            material_index: draw.surface.material.data().as_ffi() as u32,
            material_classification: facts.classification,
            skeleton: None,
            item_variant_flags: 0,
            item_shader_features: if cut.instance.receive_shadows {
                ItemShaderFeatures::RECEIVE_SHADOWS
            } else {
                ItemShaderFeatures::empty()
            },
            cast_shadows,
            receive_shadows: cut.instance.receive_shadows,
            world_aabb: bounds,
        });
    }
    let Some(destination) = destination else {
        return Ok(());
    };
    frame.instances.push(ExtractedTerrainInstance {
        scene_id: cut.scene_id,
        owner: cut.owner,
        asset: cut.instance.asset,
        asset_identity: cut.asset_identity,
        revision_id: cut.revision_id.clone(),
        origin_epoch: cut.origin_epoch,
        cut_generation: cut.generation,
        patch_count: cut.patches.len(),
    });
    if let Some(bounds) = frame.caster_bounds {
        destination.caster_bounds =
            Some(destination.caster_bounds.map_or(bounds, |old| BoundingBox {
                min: old.min.min(bounds.min),
                max: old.max.max(bounds.max),
            }));
    }
    destination.items.extend(frame.items);
    destination.instances.extend(frame.instances);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submitted_origins_expire_even_if_views_do_not_run_terrain_residency() {
        let mut terrain = TerrainRenderRuntime::default();
        let origin = OriginToken {
            scene_id: 7,
            epoch: 3,
        };
        for view in 0_u64..1000 {
            terrain.commit_origin(u128::from(view), origin, 2 * view + 1);
        }
        let rebased = OriginToken { epoch: 4, ..origin };
        let mut camera =
            myth_scene::camera::Camera::new_perspective(45.0, 1.0, 0.1).extract_render_camera();
        camera.camera_cut = 0;
        assert_eq!(
            terrain
                .camera_for_origin(camera.with_view_identity(0), rebased)
                .camera_cut,
            0
        );
        assert_eq!(
            terrain
                .camera_for_origin(camera.with_view_identity(999), rebased)
                .camera_cut,
            1
        );
    }
}
