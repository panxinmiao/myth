//! Budgeted CPU terrain preparation for renderer-owned residency. Complete
//! immutable cuts are published; no generated Mesh or node enters Scene.
use super::{
    TerrainIoStats, TerrainMaterialPage, TerrainPage, TerrainSource, safe_terrain_error,
    same_cell_size,
    source::index_memory_reservation,
    terrain_error,
    tessellation::{
        MORPH_ENDPOINT_BYTES, MORPH_VERTEX_BYTES, MeshData, adjacent, build_meshes,
        mesh_geometry_bytes, mesh_index_capacity, mesh_vertex_capacity, mesh_workspace_bytes,
    },
};
use crate::{AssetReadCancellation, AssetServer};
use myth_core::{NodeHandle, Result};
use myth_resources::geometry::{Attribute, Geometry};
use myth_scene::{Scene, TerrainInstance, WorldOrigin};
use myth_terrain::{
    COVR, Coverage, HGHT, PageCoord, PageKey, Root, TerrainQueryFrame, TerrainWeightSource, WGHT,
    validate_weight_atlas_sources,
};
use serde::Serialize;
use std::{
    cmp::Ordering as CmpOrdering,
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Weak,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
};

#[derive(Clone, Debug, PartialEq)]
pub struct TerrainFocus {
    pub position_m: [f64; 3],
    /// Projected pixel scale, normally viewport_height/(2*tan(fov_y/2)).
    pub pixel_scale: f64,
    pub max_error_pixels: f64,
    pub load_radius_m: f64,
    pub unload_radius_m: f64,
    pub priority: u32,
}
impl Default for TerrainFocus {
    fn default() -> Self {
        Self {
            position_m: [0.0; 3],
            pixel_scale: 600.0,
            max_error_pixels: 3.0,
            load_radius_m: 16.0,
            unload_radius_m: 24.0,
            priority: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TerrainRuntimeConfig {
    pub max_pages: usize,
    pub max_material_pages: usize,
    /// Independently keep WGHT one level finer while geometry stays coarse.
    /// The bounded shader profile supports 0 or 1.
    pub material_lod_bias: u32,
    /// Active and newly prepared cuts, including retained published snapshots.
    pub max_cpu_bytes: usize,
    pub max_geometry_bytes: usize,
    pub max_index_bytes: u64,
    pub max_inflight_bytes: u64,
    pub max_request_bytes: u64,
    pub max_published_cuts: usize,
    pub max_retries: u32,
    /// Deterministic frame backoff doubles on each retry, then stops.
    pub retry_backoff_frames: u64,
    pub request_distance_m: f64,
    pub morph_duration_s: f32,
}
impl Default for TerrainRuntimeConfig {
    fn default() -> Self {
        Self {
            max_pages: 256,
            max_material_pages: 1024,
            material_lod_bias: 0,
            max_cpu_bytes: 256 * 1024 * 1024,
            max_geometry_bytes: 64 * 1024 * 1024,
            max_index_bytes: 16 * 1024 * 1024,
            max_inflight_bytes: 8 * 1024 * 1024,
            max_request_bytes: 256 * 1024 * 1024,
            max_published_cuts: 4,
            max_retries: 2,
            retry_backoff_frames: 15,
            request_distance_m: 4.0,
            morph_duration_s: 0.2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
pub enum TerrainRuntimeState {
    #[default]
    Unrequested,
    Queued,
    Reading,
    Decoding,
    CpuReady,
    Failed,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainRuntimeStats {
    pub state: TerrainRuntimeState,
    pub generation: u64,
    pub active_pages: usize,
    pub pending_pages: usize,
    pub cpu_page_bytes: usize,
    pub geometry_bytes: usize,
    pub retained_cut_bytes: usize,
    pub index_bytes: u64,
    pub read_bytes: u64,
    pub cancelled_requests: u64,
    pub stale_results: u64,
    pub retry_count: u32,
    pub last_error: Option<String>,
    pub io: TerrainIoStats,
    pub cpu_high_water_bytes: u64,
    pub inflight_high_water_bytes: u64,
    pub index_high_water_bytes: u64,
    /// Optional refinements rejected by the active cut's residency budget.
    /// A nonzero value means full coverage is ready, but target detail is not.
    pub budget_limited_refinements: usize,
}

#[derive(Clone)]
pub struct PreparedTerrainPatch {
    pub coord: PageCoord,
    pub page: Arc<TerrainPage>,
    pub geometry: Arc<Geometry>,
    pub offset_m: [f64; 3],
    pub base_cells: [i64; 2],
    pub base_height_m: f64,
    pub geometry_bytes: usize,
    pub cpu_aux_bytes: usize,
    pub morph_duration_s: f32,
    /// Original regular-grid target positions precede seam midpoint vertices.
    pub(crate) surface_positions: Arc<Vec<[f32; 3]>>,
    pub(crate) normals: Arc<Vec<[f32; 3]>>,
}

/// Authored placement and source generation of one terrain instance at publication.
pub struct TerrainOwnerInput {
    pub scene_id: u32,
    pub owner: NodeHandle,
    pub origin: WorldOrigin,
    pub instance: TerrainInstance,
    pub translation: Option<glam::DVec3>,
    source: Option<(u64, Arc<TerrainSource>)>,
}

impl TerrainOwnerInput {
    pub fn capture(scene: &Scene, owner: NodeHandle, assets: &AssetServer) -> Option<Self> {
        let instance = scene.terrain_instance(owner)?;
        let source = assets.terrain_source_with_identity(instance.asset);
        Some(Self {
            scene_id: scene.id(),
            owner,
            origin: scene.world_origin(),
            instance: instance.clone(),
            translation: Self::ancestor_translation(scene, owner),
            source,
        })
    }

    /// Authored translations are valid before the next transform propagation.
    pub fn ancestor_translation(scene: &Scene, owner: NodeHandle) -> Option<glam::DVec3> {
        let mut translation = glam::DVec3::ZERO;
        let mut ancestor = Some(owner);
        for _ in 0..scene.nodes.len() {
            let Some(handle) = ancestor else { break };
            let node = scene.node(handle)?;
            let t = &node.transform;
            if !t.position.is_finite()
                || t.scale != glam::Vec3::ONE
                || (t.rotation != glam::Quat::IDENTITY && t.rotation != -glam::Quat::IDENTITY)
            {
                return None;
            }
            translation += t.position.as_dvec3();
            ancestor = node.parent();
        }
        ancestor.is_none().then_some(translation)
    }

    fn query_frame(&self) -> Option<TerrainQueryFrame> {
        Some(TerrainQueryFrame {
            origin_base_cells: self.origin.base_cells,
            origin_height_m: self.origin.height_m,
            anchor_tile: self.instance.anchor_tile,
            anchor_offset_m: self.instance.anchor_offset_m,
            translation_m: self.translation?.to_array(),
        })
    }

    /// Check the coordinate frame used to build resident draw rows.
    #[must_use]
    pub fn matches_placement(&self, origin_epoch: u64, frame: TerrainQueryFrame) -> bool {
        self.origin.epoch == origin_epoch && self.query_frame() == Some(frame)
    }

    /// An asset can be replaced after publication while keeping its handle.
    #[must_use]
    pub fn current_source(&self, assets: &AssetServer) -> Option<&Arc<TerrainSource>> {
        self.current_source_with_identity(assets)
            .map(|(_, source)| source)
    }

    /// Check that the source binding, including an absent source, still matches publication.
    #[must_use]
    pub fn source_binding_is_current(&self, assets: &AssetServer) -> bool {
        self.source.as_ref().map(|(id, _)| *id)
            == assets
                .terrains
                .get_version_and_identity(self.instance.asset)
                .map(|(_, id)| id)
    }

    /// Borrow the captured source while its allocation is current.
    #[must_use]
    pub fn current_source_with_identity(
        &self,
        assets: &AssetServer,
    ) -> Option<(u64, &Arc<TerrainSource>)> {
        let (identity, source) = self.source.as_ref()?;
        // Asset allocation identities are unique across namespaces and replacements.
        let (_, current) = assets
            .terrains
            .get_version_and_identity(self.instance.asset)?;
        (current == *identity).then_some((*identity, source))
    }
}

#[derive(Clone)]
pub struct PreparedTerrainCut {
    pub scene_id: u32,
    pub owner: NodeHandle,
    pub asset_identity: u64,
    pub revision_id: String,
    pub root: Arc<Root>,
    pub instance: TerrainInstance,
    pub frame: TerrainQueryFrame,
    pub origin_epoch: u64,
    pub generation: u64,
    pub patches: Vec<PreparedTerrainPatch>,
    pub cpu_page_bytes: usize,
    pub geometry_bytes: usize,
    pub budget_limited_refinements: usize,
    /// False means topology lacked a safe previous surface and switched
    /// atomically. In particular a hole is never filled to manufacture a morph.
    pub morph_compatible: bool,
    /// Coarsening first uses the common refinement of both cuts while moving
    /// from the old surface to the new one, then commits this next cut.
    pub settle_to: Option<Arc<PreparedTerrainCut>>,
    pub surface_pages: Vec<Arc<TerrainMaterialPage>>,
    pub transition_from: Option<Vec<Arc<TerrainMaterialPage>>>,
}
impl PreparedTerrainCut {
    pub fn is_current(&self, scene: &Scene, assets: &AssetServer) -> bool {
        TerrainOwnerInput::capture(scene, self.owner, assets)
            .is_some_and(|input| self.matches_input(&input, assets))
    }

    #[must_use]
    pub fn matches_input(&self, input: &TerrainOwnerInput, assets: &AssetServer) -> bool {
        input.matches_placement(self.origin_epoch, self.frame) && self.matches_source(input, assets)
    }

    #[must_use]
    pub fn matches_source(&self, input: &TerrainOwnerInput, assets: &AssetServer) -> bool {
        self.scene_id == input.scene_id
            && self.owner == input.owner
            && self.instance == input.instance
            && input
                .current_source_with_identity(assets)
                .is_some_and(|(identity, source)| {
                    identity == self.asset_identity && Arc::ptr_eq(&source.root, &self.root)
                })
    }
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.cpu_page_bytes
            + self.geometry_bytes
            + self
                .patches
                .iter()
                .map(|patch| patch.cpu_aux_bytes)
                .sum::<usize>()
            + self
                .settle_to
                .as_ref()
                .map_or(0, |cut| cut.retained_bytes())
    }
}

struct Pending {
    receive: flume::Receiver<Result<PreparedTerrainCut>>,
    cancellation: AssetReadCancellation,
    stage: Arc<AtomicU8>,
    bootstrap: bool,
    meter: Arc<WorkMeter>,
}

#[derive(Default)]
struct WorkMeter {
    cpu: AtomicU64,
    inflight: AtomicU64,
    index: AtomicU64,
    pending: AtomicU64,
}
impl WorkMeter {
    fn charge(&self, cpu: usize, inflight: u64, index: u64) {
        self.cpu.fetch_max(cpu as u64, Ordering::Relaxed);
        self.inflight.fetch_max(inflight, Ordering::Relaxed);
        self.index.fetch_max(index, Ordering::Relaxed);
    }
}

pub struct TerrainRuntime {
    assets: AssetServer,
    owner: NodeHandle,
    config: TerrainRuntimeConfig,
    source: Option<Arc<TerrainSource>>,
    scene_id: Option<u32>,
    instance: Option<TerrainInstance>,
    identity: Option<u64>,
    frame: Option<TerrainQueryFrame>,
    origin_epoch: u64,
    active: Option<Arc<PreparedTerrainCut>>,
    pending: Option<Pending>,
    leases: Vec<Weak<PreparedTerrainCut>>,
    requested_focuses: Option<Vec<TerrainFocus>>,
    tick: u64,
    retry_at: u64,
    dirty: bool,
    publication_gate: bool,
    waiting_generation: Option<u64>,
    stats: TerrainRuntimeStats,
}

impl TerrainRuntime {
    #[must_use]
    pub fn new(assets: &AssetServer, owner: NodeHandle, config: TerrainRuntimeConfig) -> Self {
        Self {
            assets: assets.clone(),
            owner,
            config,
            source: None,
            scene_id: None,
            instance: None,
            identity: None,
            frame: None,
            origin_epoch: 0,
            active: None,
            pending: None,
            leases: Vec::new(),
            requested_focuses: None,
            tick: 0,
            retry_at: 0,
            dirty: true,
            publication_gate: false,
            waiting_generation: None,
            stats: TerrainRuntimeStats::default(),
        }
    }
    pub fn set_config(&mut self, config: TerrainRuntimeConfig) {
        if self.config != config {
            self.cancel();
            self.config = config;
            self.requested_focuses = None;
            self.retry();
        }
    }
    pub fn retry(&mut self) {
        self.stats.last_error = None;
        self.stats.retry_count = 0;
        self.retry_at = 0;
        self.requested_focuses = None;
        self.dirty = true;
    }
    #[must_use]
    pub fn ready_cut(&self) -> Option<Arc<PreparedTerrainCut>> {
        self.active.clone()
    }
    /// Renderer integrations acknowledge only a fully uploaded cut whose
    /// morph has reached its target. Later preparations then sample the
    /// surface that was actually displayed, even after rapid focus changes.
    pub fn set_publication_gate(&mut self, enabled: bool) {
        self.publication_gate = enabled;
        if !enabled {
            self.waiting_generation = None;
        }
    }
    pub fn acknowledge_cut(&mut self, generation: u64) -> bool {
        if self.waiting_generation == Some(generation)
            && self
                .active
                .as_ref()
                .is_some_and(|cut| cut.generation == generation && cut.settle_to.is_none())
        {
            self.waiting_generation = None;
            true
        } else {
            false
        }
    }
    #[must_use]
    pub fn is_settled(&self) -> bool {
        !self.dirty
            && self.waiting_generation.is_none()
            && self.pending.is_none()
            && self.stats.last_error.is_none()
            && self
                .active
                .as_ref()
                .is_none_or(|cut| cut.settle_to.is_none())
    }
    pub fn complete_transition(&mut self, generation: u64) -> bool {
        let next = self
            .active
            .as_ref()
            .filter(|cut| cut.generation == generation)
            .and_then(|cut| cut.settle_to.clone());
        if let Some(next) = next {
            if self.publication_gate {
                self.waiting_generation = Some(next.generation);
            }
            self.leases.push(Arc::downgrade(&next));
            self.active = Some(next);
            true
        } else {
            false
        }
    }
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.pending.is_some()
    }
    pub fn cancel_updates(&mut self) {
        self.clear();
    }
    /// Drain a cancelled worker without borrowing a removed Scene owner.
    pub fn poll_cancelled(&mut self) -> bool {
        let complete = self.pending.as_ref().is_some_and(|pending| {
            pending.cancellation.is_cancelled()
                && !matches!(pending.receive.try_recv(), Err(flume::TryRecvError::Empty))
        });
        if complete {
            let pending = self.pending.take().unwrap();
            self.stats.cpu_high_water_bytes = self
                .stats
                .cpu_high_water_bytes
                .max(pending.meter.cpu.load(Ordering::Relaxed));
            self.stats.inflight_high_water_bytes = self
                .stats
                .inflight_high_water_bytes
                .max(pending.meter.inflight.load(Ordering::Relaxed));
            self.stats.index_high_water_bytes = self
                .stats
                .index_high_water_bytes
                .max(pending.meter.index.load(Ordering::Relaxed));
            self.stats.stale_results += 1;
        }
        self.pending.is_none()
    }
    pub fn stats(&self) -> TerrainRuntimeStats {
        let mut stats = self.stats.clone();
        if let Some(active) = &self.active {
            stats.active_pages = active.patches.len();
            stats.cpu_page_bytes = active.cpu_page_bytes;
            stats.geometry_bytes = active.geometry_bytes;
            stats.budget_limited_refinements = active.budget_limited_refinements;
        }
        stats.retained_cut_bytes = self
            .leases
            .iter()
            .filter_map(Weak::upgrade)
            .map(|cut| cut.retained_bytes())
            .sum();
        if let Some(pending) = &self.pending {
            stats.pending_pages = pending.meter.pending.load(Ordering::Relaxed) as usize;
            stats.state = match pending.stage.load(Ordering::Acquire) {
                1 => TerrainRuntimeState::Reading,
                2 => TerrainRuntimeState::Decoding,
                _ => TerrainRuntimeState::Queued,
            };
            stats.cpu_high_water_bytes = stats
                .cpu_high_water_bytes
                .max(pending.meter.cpu.load(Ordering::Relaxed));
            stats.inflight_high_water_bytes = stats
                .inflight_high_water_bytes
                .max(pending.meter.inflight.load(Ordering::Relaxed));
            stats.index_high_water_bytes = stats
                .index_high_water_bytes
                .max(pending.meter.index.load(Ordering::Relaxed));
        }
        if let Some(source) = &self.source {
            stats.index_bytes = source.cached_index_bytes();
            stats.io = source.stats();
            stats.read_bytes = stats.io.bytes_read;
        }
        stats
    }
    fn cancel(&mut self) {
        if let Some(pending) = &self.pending
            && !pending.cancellation.is_cancelled()
        {
            pending.cancellation.cancel();
            self.stats.cancelled_requests += 1;
        }
    }
    pub fn clear(&mut self) {
        self.cancel();
        self.active = None;
        self.waiting_generation = None;
        self.requested_focuses = None;
        self.stats.last_error = None;
        self.stats.state = TerrainRuntimeState::Unrequested;
        self.dirty = true;
    }

    pub fn update(&mut self, scene: &Scene, focuses: &[TerrainFocus]) -> Result<()> {
        let input = TerrainOwnerInput::capture(scene, self.owner, &self.assets);
        self.update_input(scene.id(), input.as_ref(), focuses)
    }

    /// Advance preparation from one publication without reading the authoring scene.
    pub fn update_published(
        &mut self,
        input: &TerrainOwnerInput,
        focuses: &[TerrainFocus],
    ) -> Result<()> {
        self.update_input(input.scene_id, Some(input), focuses)
    }

    fn update_input(
        &mut self,
        scene_id: u32,
        input: Option<&TerrainOwnerInput>,
        focuses: &[TerrainFocus],
    ) -> Result<()> {
        self.tick = self.tick.saturating_add(1);
        validate_config(&self.config, focuses)?;
        if self.scene_id.is_some_and(|id| id != scene_id) {
            self.clear();
            return Err(terrain_error("TerrainRuntime belongs to a different Scene"));
        }
        self.scene_id = Some(scene_id);
        let Some(input) = input.filter(|input| input.owner == self.owner) else {
            self.clear();
            return Err(terrain_error("terrain instance unavailable"));
        };
        let Some(frame) = input.query_frame() else {
            self.clear();
            return Err(terrain_error(
                "terrain supports finite translation-only ancestors",
            ));
        };
        let instance = &input.instance;
        let Some((identity, source)) = input.current_source_with_identity(&self.assets) else {
            self.clear();
            return Err(terrain_error(
                "terrain runtime asset unavailable or replaced",
            ));
        };
        let source = Arc::clone(source);
        if !same_cell_size(input.origin.cell_size_m, source.root.grid.cell_size_m) {
            self.clear();
            return Err(terrain_error(
                "terrain metric differs from the Scene world-origin grid",
            ));
        }
        let epoch = input.origin.epoch;
        if self.identity != Some(identity)
            || self
                .instance
                .as_ref()
                .is_some_and(|old| old.instance_id != instance.instance_id)
        {
            self.clear();
            self.source = Some(source.clone());
            self.identity = Some(identity);
            self.stats.retry_count = 0;
        }
        if self.frame != Some(frame)
            || self.origin_epoch != epoch
            || self.instance.as_ref() != Some(instance)
        {
            self.cancel();
            self.requested_focuses = None;
            // The geometry is page-local. Rebase all placements together and
            // keep the same cut generation so GPU residency can be reused.
            if let Some(previous) = &self.active {
                let rebased = rebase_cut(previous, frame, epoch, instance)?;
                self.leases.push(Arc::downgrade(&rebased));
                self.active = Some(rebased);
            }
            self.frame = Some(frame);
            self.origin_epoch = epoch;
            self.instance = Some(instance.clone());
        }
        source.set_index_cache_budget(self.config.max_index_bytes);
        if self
            .requested_focuses
            .as_ref()
            .is_none_or(|old| focuses_changed(old, focuses, self.config.request_distance_m))
        {
            self.cancel();
            self.requested_focuses = Some(focuses.to_vec());
            self.stats.last_error = None;
            self.stats.retry_count = 0;
            self.retry_at = 0;
            self.dirty = true;
        }
        let result = self
            .pending
            .as_ref()
            .and_then(|pending| match pending.receive.try_recv() {
                Ok(result) => Some(result),
                Err(flume::TryRecvError::Empty) => None,
                Err(flume::TryRecvError::Disconnected) => Some(Err(terrain_error(
                    "terrain preparation worker disconnected",
                ))),
            });
        if let Some(result) = result {
            let pending = self.pending.take().unwrap();
            self.stats.cpu_high_water_bytes = self
                .stats
                .cpu_high_water_bytes
                .max(pending.meter.cpu.load(Ordering::Relaxed));
            self.stats.inflight_high_water_bytes = self
                .stats
                .inflight_high_water_bytes
                .max(pending.meter.inflight.load(Ordering::Relaxed));
            self.stats.index_high_water_bytes = self
                .stats
                .index_high_water_bytes
                .max(pending.meter.index.load(Ordering::Relaxed));
            if pending.cancellation.is_cancelled() {
                self.stats.stale_results += 1;
            } else {
                match result {
                    Ok(cut) if cut.matches_input(input, &self.assets) => {
                        let cut = Arc::new(cut);
                        self.stats.generation = cut
                            .settle_to
                            .as_ref()
                            .map_or(cut.generation, |next| next.generation);
                        self.leases.push(Arc::downgrade(&cut));
                        if self.publication_gate {
                            self.waiting_generation = Some(cut.generation);
                        }
                        self.active = Some(cut);
                        self.stats.state = TerrainRuntimeState::CpuReady;
                        self.stats.last_error = None;
                        self.stats.retry_count = 0;
                        self.dirty = pending.bootstrap && !focuses.is_empty();
                        return Ok(());
                    }
                    Ok(_) => {
                        self.stats.stale_results += 1;
                        self.requested_focuses = None;
                    }
                    Err(error) => {
                        self.stats.state = TerrainRuntimeState::Failed;
                        self.stats.last_error = Some(safe_terrain_error(&error, &source));
                        self.stats.retry_count += 1;
                        self.retry_at = self.tick.saturating_add(
                            self.config
                                .retry_backoff_frames
                                .saturating_mul(1u64 << self.stats.retry_count.min(16)),
                        );
                        return Err(error);
                    }
                }
            }
        }
        if self.pending.is_some() {
            return Ok(());
        }
        if self.waiting_generation.is_some() {
            return Ok(());
        }
        if self
            .active
            .as_ref()
            .is_some_and(|cut| cut.settle_to.is_some())
        {
            return Ok(());
        }
        if self.stats.last_error.is_some()
            && (self.stats.retry_count > self.config.max_retries || self.tick < self.retry_at)
        {
            return Ok(());
        }
        // A settled unchanged demand never queues repeated work.
        if !self.dirty
            && self.stats.last_error.is_none()
            && self
                .active
                .as_ref()
                .is_some_and(|cut| cut.matches_input(input, &self.assets))
        {
            return Ok(());
        }
        self.leases.retain(|lease| lease.strong_count() > 0);
        let retained: usize = self
            .leases
            .iter()
            .filter_map(Weak::upgrade)
            .map(|cut| cut.retained_bytes())
            .sum();
        if self.leases.len() >= self.config.max_published_cuts
            || retained >= self.config.max_cpu_bytes
        {
            self.stats.last_error = Some("terrain published cut pins exceed budget".into());
            self.stats.state = TerrainRuntimeState::Failed;
            return Err(terrain_error("terrain published cut pins exceed budget"));
        }
        let previous = self.active.clone();
        let bootstrap = previous.is_none();
        let worker_source = source;
        let worker_instance = instance.clone();
        let worker_focuses = if bootstrap {
            Vec::new()
        } else {
            self.requested_focuses
                .clone()
                .unwrap_or_else(|| focuses.to_vec())
        };
        let mut config = self.config.clone();
        config.max_cpu_bytes -= retained;
        let generation = self
            .stats
            .generation
            .checked_add(1)
            .ok_or_else(|| terrain_error("terrain generation exhausted"))?;
        let owner = self.owner;
        let cancellation = AssetReadCancellation::new();
        let worker_cancel = cancellation.clone();
        let stage = Arc::new(AtomicU8::new(0));
        let worker_stage = stage.clone();
        let meter = Arc::new(WorkMeter::default());
        let worker_meter = meter.clone();
        let (send, receive) = flume::bounded(1);
        crate::server::spawn_asset_task(async move {
            let result = prepare_cut(
                worker_source,
                scene_id,
                owner,
                identity,
                worker_instance,
                frame,
                epoch,
                generation,
                worker_focuses,
                config,
                previous,
                worker_cancel,
                worker_stage,
                worker_meter,
                retained,
            )
            .await;
            let _ = send.send(result);
        });
        self.pending = Some(Pending {
            receive,
            cancellation,
            stage,
            bootstrap,
            meter,
        });
        self.stats.state = TerrainRuntimeState::Queued;
        Ok(())
    }
}
impl Drop for TerrainRuntime {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn validate_config(config: &TerrainRuntimeConfig, focuses: &[TerrainFocus]) -> Result<()> {
    if config.max_pages == 0
        || config.max_material_pages == 0
        || config.material_lod_bias > 1
        || config.max_cpu_bytes == 0
        || config.max_geometry_bytes == 0
        || config.max_index_bytes == 0
        || config.max_inflight_bytes == 0
        || config.max_request_bytes == 0
        || config.max_published_cuts == 0
        || !config.request_distance_m.is_finite()
        || config.request_distance_m < 0.0
        || !config.morph_duration_s.is_finite()
        || config.morph_duration_s < 0.0
        || focuses.len() > 32
        || focuses.iter().any(|f| {
            !f.position_m.into_iter().all(f64::is_finite)
                || !f.pixel_scale.is_finite()
                || f.pixel_scale <= 0.0
                || !f.max_error_pixels.is_finite()
                || f.max_error_pixels <= 0.0
                || !f.load_radius_m.is_finite()
                || f.load_radius_m < 0.0
                || !f.unload_radius_m.is_finite()
                || f.unload_radius_m < f.load_radius_m
        })
    {
        return Err(terrain_error("invalid terrain runtime budget/focus"));
    }
    Ok(())
}
fn focuses_changed(a: &[TerrainFocus], b: &[TerrainFocus], distance: f64) -> bool {
    let selection_metrics = |focus: &TerrainFocus| {
        [
            focus.pixel_scale,
            focus.max_error_pixels,
            focus.load_radius_m,
            focus.unload_radius_m,
        ]
    };
    a.len() != b.len()
        || a.iter().zip(b).any(|(a, b)| {
            selection_metrics(a).partial_cmp(&selection_metrics(b)) != Some(CmpOrdering::Equal)
                || a.priority != b.priority
                || glam::DVec3::from_array(a.position_m)
                    .distance(glam::DVec3::from_array(b.position_m))
                    > distance
        })
}

fn placement(
    root: &Root,
    frame: TerrainQueryFrame,
    base: [i64; 2],
    height: f64,
) -> Result<[f64; 3]> {
    let mut result = [0.0; 3];
    for (axis, base_cell) in base.into_iter().enumerate() {
        let component = axis * 2;
        let delta = i128::from(base_cell)
            + i128::from(frame.anchor_tile[axis]) * i128::from(root.grid.tile_cells)
            - i128::from(frame.origin_base_cells[axis]);
        result[component] = delta as f64 * root.grid.cell_size_m[axis]
            + frame.anchor_offset_m[component]
            + frame.translation_m[component];
    }
    result[1] = height + frame.anchor_offset_m[1] + frame.translation_m[1] - frame.origin_height_m;
    if !result.into_iter().all(f64::is_finite) {
        return Err(terrain_error("non-finite terrain placement"));
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
async fn prepare_cut(
    source: Arc<TerrainSource>,
    scene_id: u32,
    owner: NodeHandle,
    asset_identity: u64,
    instance: TerrainInstance,
    frame: TerrainQueryFrame,
    origin_epoch: u64,
    generation: u64,
    focuses: Vec<TerrainFocus>,
    config: TerrainRuntimeConfig,
    previous: Option<Arc<PreparedTerrainCut>>,
    cancellation: AssetReadCancellation,
    stage: Arc<AtomicU8>,
    meter: Arc<WorkMeter>,
    retained: usize,
) -> Result<PreparedTerrainCut> {
    stage.store(1, Ordering::Release);
    let before = source.stats().bytes_read;
    let (desired, budget_limited_refinements) = select_cut(
        &source,
        frame,
        &focuses,
        &config,
        previous.as_deref(),
        cancellation.clone(),
        before,
        &meter,
        retained,
    )
    .await?;
    let mut ordered: Vec<_> = desired.iter().copied().collect();
    ordered.sort_by(|a, b| {
        priority(&source.root, frame, *b, &focuses).total_cmp(&priority(
            &source.root,
            frame,
            *a,
            &focuses,
        ))
    });
    let mut pages = BTreeMap::new();
    let mut decoded = 0usize;
    meter.pending.store(ordered.len() as u64, Ordering::Relaxed);
    for coord in ordered {
        cancelled(&cancellation)?;
        let page = if let Some(page) = previous
            .as_ref()
            .filter(|cut| Arc::ptr_eq(&cut.root, &source.root))
            .and_then(|cut| cut.patches.iter().find(|patch| patch.coord == coord))
            .map(|patch| patch.page.clone())
        {
            page
        } else {
            let location = coord.location(&source.root.grid);
            let index = source.index(location, cancellation.clone()).await?;
            let mut decode_workspace = 0u64;
            let mut inflight = 0u64;
            let mut page_bytes =
                (source.root.grid.height_sample_count() * 8 + source.root.grid.cell_count()) as u64;
            let mut transport_bytes = source
                .root
                .container(location)
                .map_or(0, |reference| reference.index_byte_length);
            for kind in [HGHT, COVR, WGHT] {
                let entry = index
                    .entries
                    .iter()
                    .find(|e| e.key == (PageKey { kind, coord }))
                    .ok_or_else(|| terrain_error("missing terrain payload"))?;
                if entry.stored_bytes > config.max_inflight_bytes
                    || entry.decoded_bytes > config.max_cpu_bytes as u64
                {
                    return Err(terrain_error(
                        "terrain single payload exceeds in-flight/decode budget",
                    ));
                }
                decode_workspace = decode_workspace.max(entry.stored_bytes + entry.decoded_bytes);
                transport_bytes = transport_bytes
                    .checked_add(entry.stored_bytes)
                    .ok_or_else(|| terrain_error("terrain transport size overflow"))?;
                inflight = inflight.max(entry.stored_bytes);
                if kind == WGHT {
                    page_bytes = page_bytes
                        .checked_add(entry.decoded_bytes.saturating_sub(4))
                        .ok_or_else(|| terrain_error("terrain page size overflow"))?;
                }
            }
            let reserved = (decoded as u64)
                .checked_add(page_bytes)
                .and_then(|v| v.checked_add(decode_workspace))
                .ok_or_else(|| terrain_error("terrain decode reservation overflow"))?;
            if reserved > config.max_cpu_bytes as u64 {
                return Err(terrain_error("terrain decode workspace exceeds CPU budget"));
            }
            if source
                .stats()
                .bytes_read
                .saturating_sub(before)
                .checked_add(transport_bytes)
                .is_none_or(|bytes| bytes > config.max_request_bytes)
            {
                return Err(terrain_error(
                    "terrain read reservation exceeds request budget",
                ));
            }
            meter.charge(
                retained + reserved as usize,
                inflight,
                source.cached_index_bytes(),
            );
            Arc::new(source.read_page(coord, cancellation.clone()).await?)
        };
        decoded = decoded
            .checked_add(page.decoded_bytes())
            .ok_or_else(|| terrain_error("terrain decoded size overflow"))?;
        if decoded > config.max_cpu_bytes
            || source.stats().bytes_read.saturating_sub(before) > config.max_request_bytes
        {
            return Err(terrain_error(
                "terrain preparation exceeds read/decoded budget",
            ));
        }
        if page.coverage.cells.contains(&Coverage::Mixed) {
            return Err(terrain_error(
                "uncertain hole coverage cannot become visible",
            ));
        }
        pages.insert(coord, page);
        meter.pending.fetch_sub(1, Ordering::Relaxed);
    }
    let mut material_coords = BTreeSet::new();
    for &coord in pages.keys() {
        if config.material_lod_bias != 0 && coord.lod > 0 {
            material_coords.extend(children(&source.root, coord)?);
        } else {
            material_coords.insert(coord);
        }
    }
    if material_coords.len() > config.max_material_pages {
        return Err(terrain_error(
            "terrain independent material pages exceed budget",
        ));
    }
    let mut material_pages = Vec::with_capacity(material_coords.len());
    meter
        .pending
        .store(material_coords.len() as u64, Ordering::Relaxed);
    for coord in material_coords {
        cancelled(&cancellation)?;
        let material_page = if let Some(page) = previous
            .as_ref()
            .and_then(|cut| cut.surface_pages.iter().find(|page| page.coord == coord))
        {
            page.clone()
        } else if let Some(page) = pages.get(&coord) {
            let bytes = page.weights.palette.len() * 4 + page.weights.weights.len();
            if decoded.saturating_add(bytes) > config.max_cpu_bytes {
                return Err(terrain_error("terrain material copy exceeds CPU budget"));
            }
            Arc::new(TerrainMaterialPage {
                coord,
                weights: Arc::new(page.weights.clone()),
            })
        } else {
            let reference = source
                .root
                .container(coord.location(&source.root.grid))
                .ok_or_else(|| terrain_error("missing independent material index"))?;
            let index_memory = index_memory_reservation(reference.index_byte_length);
            let metadata_workspace = (decoded as u64)
                .saturating_add(index_memory)
                .saturating_add(reference.index_byte_length);
            if index_memory > config.max_index_bytes
                || reference.index_byte_length > config.max_inflight_bytes
                || metadata_workspace > config.max_cpu_bytes as u64
                || source
                    .stats()
                    .bytes_read
                    .saturating_sub(before)
                    .saturating_add(reference.index_byte_length)
                    > config.max_request_bytes
            {
                return Err(terrain_error(
                    "independent material metadata exceeds budget",
                ));
            }
            meter.charge(
                retained + metadata_workspace as usize,
                reference.index_byte_length,
                source.cached_index_bytes(),
            );
            let index = source
                .index(coord.location(&source.root.grid), cancellation.clone())
                .await?;
            let entry = index
                .entries
                .iter()
                .find(|entry| entry.key == (PageKey { kind: WGHT, coord }))
                .ok_or_else(|| terrain_error("missing independent material weights"))?;
            let workspace = (decoded as u64)
                .saturating_add(entry.decoded_bytes.saturating_mul(2))
                .saturating_add(entry.stored_bytes);
            if entry.stored_bytes > config.max_inflight_bytes
                || workspace > config.max_cpu_bytes as u64
                || source
                    .stats()
                    .bytes_read
                    .saturating_sub(before)
                    .saturating_add(entry.stored_bytes)
                    > config.max_request_bytes
            {
                return Err(terrain_error(
                    "independent material read/decode exceeds budget",
                ));
            }
            meter.charge(
                retained + workspace as usize,
                entry.stored_bytes,
                source.cached_index_bytes(),
            );
            source
                .read_material_page(coord, cancellation.clone())
                .await?
        };
        decoded = decoded
            .checked_add(material_page.decoded_bytes())
            .ok_or_else(|| terrain_error("terrain material decoded size overflow"))?;
        if decoded > config.max_cpu_bytes {
            return Err(terrain_error(
                "terrain independent material CPU budget exceeded",
            ));
        }
        material_pages.push(material_page);
        meter.pending.fetch_sub(1, Ordering::Relaxed);
    }
    stage.store(2, Ordering::Release);
    cancelled(&cancellation)?;
    let n = source.root.grid.tile_cells as usize;
    let mesh_workspace = mesh_workspace_bytes(
        n,
        pages.len(),
        previous.is_some() && config.morph_duration_s > 0.0,
    )?;
    if decoded
        .checked_add(mesh_workspace)
        .is_none_or(|bytes| bytes > config.max_cpu_bytes)
    {
        return Err(terrain_error(
            "terrain mesh/morph workspace exceeds CPU budget",
        ));
    }
    meter.charge(
        retained + decoded + mesh_workspace,
        0,
        source.cached_index_bytes(),
    );
    let meshes = build_meshes(
        &source.root,
        &pages,
        config
            .max_geometry_bytes
            .min(config.max_cpu_bytes.saturating_sub(decoded)),
    )?;
    let mut patches = Vec::with_capacity(meshes.len());
    let mut geometry_bytes = 0usize;
    let mut morph_compatible = previous.is_some() && config.morph_duration_s > 0.0;
    let mut morphs = Vec::new();
    // Atomic replacement needs neither old-surface sampling nor endpoint
    // vectors. A failed endpoint also makes the entire cut atomic: discard
    // the endpoints already collected and stop doing unused work.
    if let Some(old) = previous.as_deref().filter(|_| morph_compatible) {
        morphs.reserve(meshes.len());
        for mesh in &meshes {
            if let Some(morph) = morph_positions(&source.root, mesh, old) {
                morphs.push(morph);
            } else {
                morph_compatible = false;
                morphs.clear();
                break;
            }
        }
    }
    let mut morphs = morphs.into_iter();
    for mesh in meshes {
        cancelled(&cancellation)?;
        let mut geometry = mesh.geometry(None);
        let mut bytes = mesh.bytes();
        if morph_compatible {
            let (positions, normals) = morphs.next().unwrap();
            for &position in &positions {
                let position = glam::Vec3::from_array(position);
                geometry.bounding_box.min = geometry.bounding_box.min.min(position);
                geometry.bounding_box.max = geometry.bounding_box.max.max(position);
            }
            geometry.bounding_sphere.center = geometry.bounding_box.center();
            geometry.bounding_sphere.radius = geometry.bounding_box.size().length() * 0.5;
            geometry.set_attribute(
                "terrain_morph_position",
                Attribute::new_planar(&positions, wgpu::VertexFormat::Float32x3),
            );
            geometry.set_attribute(
                "terrain_morph_normal",
                Attribute::new_planar(&normals, wgpu::VertexFormat::Float32x3),
            );
            bytes += mesh.positions.len() * MORPH_ENDPOINT_BYTES;
        }
        geometry_bytes = geometry_bytes
            .checked_add(bytes)
            .ok_or_else(|| terrain_error("terrain geometry size overflow"))?;
        if geometry_bytes > config.max_geometry_bytes
            || geometry_bytes + decoded > config.max_cpu_bytes
        {
            return Err(terrain_error("terrain morph/geometry exceeds CPU budget"));
        }
        patches.push(PreparedTerrainPatch {
            coord: mesh.coord,
            page: mesh.page,
            geometry: Arc::new(geometry),
            offset_m: placement(&source.root, frame, mesh.base_cells, mesh.base_height_m)?,
            base_cells: mesh.base_cells,
            base_height_m: mesh.base_height_m,
            geometry_bytes: bytes,
            cpu_aux_bytes: (mesh.positions.capacity() + mesh.normals.capacity())
                * size_of::<[f32; 3]>(),
            morph_duration_s: if morph_compatible {
                config.morph_duration_s
            } else {
                0.0
            },
            surface_positions: Arc::new(mesh.positions),
            normals: Arc::new(mesh.normals),
        });
    }
    let mut candidate = PreparedTerrainCut {
        scene_id,
        owner,
        asset_identity,
        revision_id: source.root.revision_id.clone(),
        root: source.root.clone(),
        instance,
        frame,
        origin_epoch,
        generation,
        patches,
        cpu_page_bytes: decoded,
        geometry_bytes,
        budget_limited_refinements,
        morph_compatible,
        settle_to: None,
        surface_pages: material_pages,
        transition_from: previous
            .as_ref()
            .filter(|_| config.morph_duration_s > 0.0)
            .map(|cut| cut.surface_pages.clone()),
    };
    candidate.cpu_page_bytes = cut_page_bytes(&candidate);
    if candidate.retained_bytes() > config.max_cpu_bytes {
        return Err(terrain_error(
            "terrain material field pins exceed CPU budget",
        ));
    }
    if let Some(previous) = previous
        .as_deref()
        .filter(|previous| config.morph_duration_s > 0.0 && has_coarsening(previous, &candidate))
    {
        // Moving the focus can refine one region while coarsening another.
        // Keep the finer topology in each region, rather than making an old
        // coarse patch cover arbitrarily many new material pages.
        let common_pages = common_refinement_pages(previous, &candidate);
        if common_pages.len() > config.max_pages {
            return Err(terrain_error(
                "terrain transition common refinement exceeds page budget",
            ));
        }
        // Reserve both published stages and their temporary endpoint
        // vectors before allocating either coarsening mesh. The currently
        // visible cut is already charged separately by the caller.
        let common_vertices = common_pages
            .len()
            .checked_mul((n + 1) * (n + 1) + 4 * n)
            .ok_or_else(|| terrain_error("terrain transition vertex overflow"))?;
        let common_indices = common_pages
            .len()
            .checked_mul(6 * n * n + 12 * n)
            .ok_or_else(|| terrain_error("terrain transition index overflow"))?;
        let new_vertices: usize = candidate
            .patches
            .iter()
            .map(|p| p.surface_positions.len())
            .sum();
        let final_geometry: usize = candidate
            .patches
            .iter()
            .map(|p| {
                p.surface_positions.len() * MORPH_VERTEX_BYTES
                    + p.geometry
                        .index_attribute()
                        .map_or(0, |i| i.count as usize * 4)
            })
            .sum();
        let common_geometry = common_vertices * MORPH_VERTEX_BYTES + common_indices * 4;
        let stage_geometry = common_geometry
            .checked_add(final_geometry)
            .ok_or_else(|| terrain_error("terrain transition geometry overflow"))?;
        let working = candidate
            .retained_bytes()
            .checked_add(previous.cpu_page_bytes)
            .and_then(|v| v.checked_add(candidate.cpu_page_bytes))
            .and_then(|v| v.checked_add(stage_geometry))
            .and_then(|v| v.checked_add((common_vertices + new_vertices) * 49))
            // Tessellation vectors, shared normals and endpoint samples
            // coexist while the immutable common mesh is assembled.
            .and_then(|v| v.checked_add(common_vertices * 192 + common_indices * 8))
            .ok_or_else(|| terrain_error("terrain coarsening reservation overflow"))?;
        if working > config.max_cpu_bytes || stage_geometry > config.max_geometry_bytes {
            return Err(terrain_error("two-phase terrain workspace exceeds budget"));
        }
        meter.charge(retained + working, 0, source.cached_index_bytes());
        if let Some(transition) = coarsening_transition(
            previous,
            candidate.clone(),
            &common_pages,
            common_geometry,
            config.morph_duration_s,
        )? {
            let bytes = transition.retained_bytes();
            if bytes > config.max_cpu_bytes {
                return Err(terrain_error(
                    "two-phase terrain transition exceeds CPU budget",
                ));
            }
            meter.charge(retained + bytes, 0, source.cached_index_bytes());
            validate_cut_material_fields(&transition)?;
            return Ok(transition);
        }
    }
    validate_cut_material_fields(&candidate)?;
    Ok(candidate)
}

/// Reject a structurally unrenderable field before publication. Renderer byte
/// and texture-dimension budgets remain its responsibility; the fixed shader
/// source/layer bounds and complete field coverage are known here. This does
/// not allocate the RGBA atlases or leave a published cut waiting for an ack
/// that its renderer can never produce.
fn validate_cut_material_fields(cut: &PreparedTerrainCut) -> Result<()> {
    let current: Vec<_> = cut
        .surface_pages
        .iter()
        .map(|page| TerrainWeightSource {
            coord: page.coord,
            weights: &page.weights,
        })
        .collect();
    let previous: Vec<_> = cut
        .transition_from
        .iter()
        .filter(|_| cut.morph_compatible)
        .flatten()
        .map(|page| TerrainWeightSource {
            coord: page.coord,
            weights: &page.weights,
        })
        .collect();
    for patch in &cut.patches {
        validate_weight_atlas_sources(&cut.root, patch.coord, &current, &previous, 4)
            .map_err(terrain_error)?;
    }
    if let Some(next) = &cut.settle_to {
        validate_cut_material_fields(next)?;
    }
    Ok(())
}

/// Pages can be pinned by the geometry, the current material field, and the
/// previous material field. Count each allocation once within this cut.
fn cut_page_bytes(cut: &PreparedTerrainCut) -> usize {
    let mut seen = BTreeSet::new();
    let geometry = cut
        .patches
        .iter()
        .map(|patch| &patch.page)
        .filter(|page| seen.insert(Arc::as_ptr(page) as usize))
        .map(|page| page.decoded_bytes())
        .sum::<usize>();
    let mut seen = BTreeSet::new();
    geometry
        + cut
            .surface_pages
            .iter()
            .chain(cut.transition_from.iter().flatten())
            .filter(|page| seen.insert(Arc::as_ptr(&page.weights) as usize))
            .map(|page| page.decoded_bytes())
            .sum::<usize>()
}

fn rebase_cut(
    cut: &PreparedTerrainCut,
    frame: TerrainQueryFrame,
    epoch: u64,
    instance: &TerrainInstance,
) -> Result<Arc<PreparedTerrainCut>> {
    let mut rebased = cut.clone();
    rebased.frame = frame;
    rebased.origin_epoch = epoch;
    rebased.instance = instance.clone();
    for patch in &mut rebased.patches {
        patch.offset_m = placement(&cut.root, frame, patch.base_cells, patch.base_height_m)?;
    }
    rebased.settle_to = cut
        .settle_to
        .as_ref()
        .map(|next| rebase_cut(next, frame, epoch, instance))
        .transpose()?;
    Ok(Arc::new(rebased))
}

fn has_coarsening(old: &PreparedTerrainCut, new: &PreparedTerrainCut) -> bool {
    old.patches.iter().any(|old| {
        new.patches.iter().any(|new| {
            old.coord.lod < new.coord.lod
                && old
                    .coord
                    .x
                    .div_euclid(1i64 << (new.coord.lod - old.coord.lod))
                    == new.coord.x
                && old
                    .coord
                    .z
                    .div_euclid(1i64 << (new.coord.lod - old.coord.lod))
                    == new.coord.z
        })
    })
}

/// Dyadic quadtree pages are either disjoint or nested. Removing every page
/// with a finer descendant in either cut leaves exactly their common cover.
/// Rebuild seams for this cover: an existing mesh's neighbour topology may no
/// longer match after combining the two independently balanced cuts.
fn common_refinement_pages(
    old: &PreparedTerrainCut,
    new: &PreparedTerrainCut,
) -> BTreeMap<PageCoord, Arc<TerrainPage>> {
    let mut pages: BTreeMap<_, _> = old
        .patches
        .iter()
        .chain(&new.patches)
        .map(|patch| (patch.coord, patch.page.clone()))
        .collect();
    let coords: Vec<_> = pages.keys().copied().collect();
    pages.retain(|coarse, _| {
        !coords.iter().any(|fine| {
            fine.lod < coarse.lod
                && fine.x.div_euclid(1i64 << (coarse.lod - fine.lod)) == coarse.x
                && fine.z.div_euclid(1i64 << (coarse.lod - fine.lod)) == coarse.z
        })
    });
    pages
}

fn clone_geometry(geometry: &Geometry) -> Geometry {
    let mut result = Geometry::new();
    for (name, attribute) in geometry.attributes() {
        result.set_attribute(name, attribute.clone());
    }
    *result.index_attribute_mut() = geometry.index_attribute().cloned();
    result.bounding_box = geometry.bounding_box;
    result.bounding_sphere = geometry.bounding_sphere;
    result
}

fn referenced_vertices(geometry: &Geometry, count: usize) -> Vec<bool> {
    let mut referenced = vec![false; count];
    if let Some(data) = geometry
        .index_attribute()
        .and_then(|index| index.data.as_ref())
    {
        for bytes in data.chunks_exact(4) {
            referenced[u32::from_le_bytes(bytes.try_into().unwrap()) as usize] = true;
        }
    }
    referenced
}

type SurfacePositionsAndNormals = (Vec<[f32; 3]>, Vec<[f32; 3]>);

fn mapped_patch_surface(
    root: &Root,
    patch: &PreparedTerrainPatch,
    target: &PreparedTerrainCut,
) -> Option<SurfacePositionsAndNormals> {
    let mut positions = (*patch.surface_positions).clone();
    let mut normals = (*patch.normals).clone();
    let referenced = referenced_vertices(&patch.geometry, positions.len());
    for i in 0..positions.len() {
        if !referenced[i] {
            continue;
        }
        let key = [
            patch.base_cells[0]
                + (f64::from(positions[i][0]) / root.grid.cell_size_m[0]).round() as i64,
            patch.base_cells[1]
                + (f64::from(positions[i][2]) / root.grid.cell_size_m[1]).round() as i64,
        ];
        let (y, normal) = sample_cut_vertex(target, key)?;
        positions[i][1] = (y - patch.base_height_m) as f32;
        normals[i] = normal;
    }
    Some((positions, normals))
}

fn install_morph(geometry: &mut Geometry, from: &[[f32; 3]], normals: &[[f32; 3]]) {
    geometry.set_attribute(
        "terrain_morph_position",
        Attribute::new_planar(from, wgpu::VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "terrain_morph_normal",
        Attribute::new_planar(normals, wgpu::VertexFormat::Float32x3),
    );
    for &position in from {
        let position = glam::Vec3::from_array(position);
        geometry.bounding_box.min = geometry.bounding_box.min.min(position);
        geometry.bounding_box.max = geometry.bounding_box.max.max(position);
    }
    geometry.bounding_sphere.center = geometry.bounding_box.center();
    geometry.bounding_sphere.radius = geometry.bounding_box.size().length() * 0.5;
}

fn coarsening_transition(
    previous: &PreparedTerrainCut,
    mut candidate: PreparedTerrainCut,
    common_pages: &BTreeMap<PageCoord, Arc<TerrainPage>>,
    common_geometry_budget: usize,
    duration: f32,
) -> Result<Option<PreparedTerrainCut>> {
    let mut transition = candidate.clone();
    transition.patches.clear();
    transition.geometry_bytes = 0;
    transition.morph_compatible = true;
    for mut mesh in build_meshes(&candidate.root, common_pages, common_geometry_budget)? {
        let Some((from_positions, from_normals)) =
            morph_positions(&candidate.root, &mesh, previous)
        else {
            return Ok(None);
        };
        let Some((positions, normals)) = morph_positions(&candidate.root, &mesh, &candidate) else {
            return Ok(None);
        };
        mesh.positions = positions;
        mesh.normals = normals;
        let mut geometry = mesh.geometry(None);
        install_morph(&mut geometry, &from_positions, &from_normals);
        let bytes = mesh.positions.len() * MORPH_VERTEX_BYTES
            + geometry
                .index_attribute()
                .map_or(0, |indices| indices.count as usize * 4);
        let patch = PreparedTerrainPatch {
            coord: mesh.coord,
            page: mesh.page,
            geometry: Arc::new(geometry),
            geometry_bytes: bytes,
            cpu_aux_bytes: (mesh.positions.capacity() + mesh.normals.capacity())
                * size_of::<[f32; 3]>(),
            surface_positions: Arc::new(mesh.positions),
            normals: Arc::new(mesh.normals),
            morph_duration_s: duration,
            base_cells: mesh.base_cells,
            base_height_m: mesh.base_height_m,
            offset_m: placement(
                &candidate.root,
                candidate.frame,
                mesh.base_cells,
                mesh.base_height_m,
            )?,
        };
        transition.geometry_bytes += bytes;
        transition.patches.push(patch);
    }
    // The second stage begins at the fully coarsened first-stage surface.
    for patch in &mut candidate.patches {
        let Some((positions, normals)) = mapped_patch_surface(&candidate.root, patch, &transition)
        else {
            return Ok(None);
        };
        let mut geometry = clone_geometry(&patch.geometry);
        install_morph(&mut geometry, &positions, &normals);
        patch.geometry = Arc::new(geometry);
        patch.morph_duration_s = duration;
        patch.geometry_bytes = patch.surface_positions.len() * MORPH_VERTEX_BYTES
            + patch
                .geometry
                .index_attribute()
                .map_or(0, |indices| indices.count as usize * 4);
    }
    candidate.geometry_bytes = candidate
        .patches
        .iter()
        .map(|patch| patch.geometry_bytes)
        .sum();
    candidate.morph_compatible = true;
    // Stage one already reached this material field. A duplicate previous
    // field adds no transition and can exceed the bounded atlas source count.
    candidate.transition_from = None;
    candidate.cpu_page_bytes = cut_page_bytes(&candidate);
    candidate.generation = candidate
        .generation
        .checked_add(1)
        .ok_or_else(|| terrain_error("terrain transition generation exhausted"))?;
    transition.cpu_page_bytes = cut_page_bytes(&transition);
    transition.settle_to = Some(Arc::new(candidate));
    Ok(Some(transition))
}

fn cancelled(token: &AssetReadCancellation) -> Result<()> {
    if token.is_cancelled() {
        Err(terrain_error("terrain preparation cancelled"))
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
async fn select_cut(
    source: &TerrainSource,
    frame: TerrainQueryFrame,
    focuses: &[TerrainFocus],
    config: &TerrainRuntimeConfig,
    previous: Option<&PreparedTerrainCut>,
    token: AssetReadCancellation,
    initial_read_bytes: u64,
    meter: &WorkMeter,
    retained: usize,
) -> Result<(BTreeSet<PageCoord>, usize)> {
    let root = &source.root;
    let bounds = root
        .base_tile_bounds
        .at_lod(root.grid.max_lod)
        .map_err(terrain_error)?;
    if bounds.count().map_err(terrain_error)? as usize > config.max_pages {
        return Err(terrain_error("coarsest terrain cover exceeds page budget"));
    }
    let mut cut = BTreeSet::new();
    for z in bounds.min_z..bounds.max_z_exclusive {
        for x in bounds.min_x..bounds.max_x_exclusive {
            cut.insert(PageCoord {
                lod: root.grid.max_lod,
                x,
                z,
            });
        }
    }
    let mut selection = CutSelection {
        source,
        config,
        previous,
        token,
        initial_read_bytes,
        meter,
        retained,
        metadata: BTreeMap::new(),
    };
    // Coverage is authoritative. Build its entire balanced closure before
    // spending any budget on optional distance or screen-error refinement.
    if !selection.close_required(&mut cut).await? {
        return Err(terrain_error(
            "terrain mandatory coverage closure exceeds residency budget",
        ));
    }
    let mandatory_material_pages = cut.iter().try_fold(0usize, |count, &coord| {
        let pages = if config.material_lod_bias != 0 && coord.lod > 0 {
            children(root, coord)?.len()
        } else {
            1
        };
        count
            .checked_add(pages)
            .ok_or_else(|| terrain_error("terrain material page count overflow"))
    })?;
    if mandatory_material_pages > config.max_material_pages {
        return Err(terrain_error(
            "terrain mandatory coverage material pages exceed budget",
        ));
    }
    if !selection.fits(&cut).await? {
        return Err(terrain_error(
            "terrain mandatory coverage closure exceeds residency budget",
        ));
    }
    let mut rejected = BTreeSet::new();
    loop {
        cancelled(&selection.token)?;
        let mut best = None;
        for &coord in &cut {
            if coord.lod == 0 || rejected.contains(&coord) {
                continue;
            }
            let metadata = selection.metadata(coord).await?;
            let previously_refined = previous.is_some_and(|cut| {
                cut.patches
                    .iter()
                    .any(|patch| descendant_of(patch.coord, coord))
            });
            for focus in focuses {
                let distance = page_distance(root, frame, coord, focus.position_m);
                let radius = if previously_refined {
                    focus.unload_radius_m
                } else {
                    focus.load_radius_m
                };
                let error = metadata.height_error_m * focus.pixel_scale / distance.max(1.0);
                let threshold =
                    focus.max_error_pixels * if previously_refined { 0.75 } else { 1.0 };
                if distance > radius && error <= threshold {
                    continue;
                }
                let urgency = (error / threshold).max(radius / distance.max(1.0));
                let rank = (focus.priority, urgency, -distance);
                if best
                    .as_ref()
                    .is_none_or(|(_, old): &(PageCoord, (u32, f64, f64))| {
                        rank.0
                            .cmp(&old.0)
                            .then_with(|| rank.1.total_cmp(&old.1))
                            .then_with(|| rank.2.total_cmp(&old.2))
                            .is_gt()
                    })
                {
                    best = Some((coord, rank));
                }
            }
        }
        let Some((coord, _)) = best else {
            break;
        };
        // A split includes all children and every required balancing split.
        // Rejecting that transaction leaves the verified parent cover intact.
        let mut proposal = cut.clone();
        proposal.remove(&coord);
        proposal.extend(children(root, coord)?);
        if selection.close_required(&mut proposal).await? && selection.fits(&proposal).await? {
            cut = proposal;
            // A new balanced cut can share work with previously rejected
            // splits. Only refusals against the final cut count as degraded.
            rejected.clear();
        } else {
            rejected.insert(coord);
        }
    }
    Ok((cut, rejected.len()))
}

fn descendant_of(fine: PageCoord, coarse: PageCoord) -> bool {
    fine.lod < coarse.lod
        && fine.x.div_euclid(1i64 << (coarse.lod - fine.lod)) == coarse.x
        && fine.z.div_euclid(1i64 << (coarse.lod - fine.lod)) == coarse.z
}

#[derive(Clone, Copy)]
struct SelectionMetadata {
    height_error_m: f64,
    coverage_error_m: f64,
    page_bytes: usize,
    weight_bytes: usize,
    decode_workspace: usize,
    inflight_bytes: u64,
}

struct CutSelection<'a> {
    source: &'a TerrainSource,
    config: &'a TerrainRuntimeConfig,
    previous: Option<&'a PreparedTerrainCut>,
    token: AssetReadCancellation,
    initial_read_bytes: u64,
    meter: &'a WorkMeter,
    retained: usize,
    metadata: BTreeMap<PageCoord, SelectionMetadata>,
}

impl CutSelection<'_> {
    async fn metadata(&mut self, coord: PageCoord) -> Result<SelectionMetadata> {
        if let Some(metadata) = self.metadata.get(&coord) {
            return Ok(*metadata);
        }
        cancelled(&self.token)?;
        let root = &self.source.root;
        let reference = root
            .container(coord.location(&root.grid))
            .ok_or_else(|| terrain_error("missing terrain index"))?;
        let index_memory = index_memory_reservation(reference.index_byte_length);
        if index_memory > self.config.max_index_bytes
            || reference.index_byte_length > self.config.max_inflight_bytes
        {
            return Err(terrain_error(
                "terrain index exceeds metadata/in-flight budget",
            ));
        }
        if self
            .source
            .stats()
            .bytes_read
            .saturating_sub(self.initial_read_bytes)
            .checked_add(reference.index_byte_length)
            .is_none_or(|bytes| bytes > self.config.max_request_bytes)
        {
            return Err(terrain_error(
                "terrain metadata request exceeds read budget",
            ));
        }
        let workspace = reference.index_byte_length.saturating_add(index_memory);
        if workspace > self.config.max_cpu_bytes as u64 {
            return Err(terrain_error(
                "terrain metadata decode workspace exceeds CPU budget",
            ));
        }
        self.meter.charge(
            self.retained + workspace as usize,
            reference.index_byte_length,
            self.source.cached_index_bytes(),
        );
        let index = self
            .source
            .index(coord.location(&root.grid), self.token.clone())
            .await?;
        self.meter
            .index
            .fetch_max(self.source.cached_index_bytes(), Ordering::Relaxed);
        let entry = |kind| {
            index
                .entries
                .iter()
                .find(|entry| entry.key == (PageKey { kind, coord }))
                .ok_or_else(|| terrain_error("missing terrain selection metadata"))
        };
        let height = entry(HGHT)?;
        let coverage = entry(COVR)?;
        let weights = entry(WGHT)?;
        let weight_bytes = usize::try_from(weights.decoded_bytes.saturating_sub(4))
            .map_err(|_| terrain_error("terrain weight reservation overflow"))?;
        let mut decode_workspace = workspace;
        let mut inflight_bytes = 0;
        for entry in [height, coverage, weights] {
            decode_workspace =
                decode_workspace.max(entry.stored_bytes.saturating_add(entry.decoded_bytes));
            inflight_bytes = inflight_bytes.max(entry.stored_bytes);
        }
        // The independent WGHT decoder owns both encoded and decoded data.
        decode_workspace = decode_workspace.max(
            weights
                .stored_bytes
                .saturating_add(weights.decoded_bytes.saturating_mul(2)),
        );
        let metadata = SelectionMetadata {
            height_error_m: height.metadata.height_error_m,
            coverage_error_m: coverage.metadata.coverage_error_m,
            page_bytes: root.grid.height_sample_count() * 8 + root.grid.cell_count() + weight_bytes,
            weight_bytes,
            decode_workspace: usize::try_from(decode_workspace)
                .map_err(|_| terrain_error("terrain decode reservation overflow"))?,
            inflight_bytes,
        };
        self.metadata.insert(coord, metadata);
        Ok(metadata)
    }

    fn topology_fits(&self, pages: usize) -> Result<bool> {
        Ok(pages <= self.config.max_pages
            && mesh_geometry_bytes(
                self.source.root.grid.tile_cells as usize,
                pages,
                self.previous.is_some() && self.config.morph_duration_s > 0.0,
            )? <= self.config.max_geometry_bytes)
    }

    async fn close_required(&mut self, cut: &mut BTreeSet<PageCoord>) -> Result<bool> {
        loop {
            if !self.topology_fits(cut.len())? {
                return Ok(false);
            }
            let mut required = None;
            for &coord in cut.iter() {
                if coord.lod > 0 && self.metadata(coord).await?.coverage_error_m > 0.0 {
                    required = Some(coord);
                    break;
                }
            }
            let root = &self.source.root;
            let required = required.or_else(|| {
                cut.iter().find_map(|a| {
                    cut.iter()
                        .any(|b| {
                            a.lod > b.lod + 1 && adjacent(*a, *b, i64::from(root.grid.tile_cells))
                        })
                        .then_some(*a)
                })
            });
            let Some(coord) = required else {
                return Ok(true);
            };
            cut.remove(&coord);
            cut.extend(children(root, coord)?);
        }
    }

    async fn fits(&mut self, cut: &BTreeSet<PageCoord>) -> Result<bool> {
        if !self.topology_fits(cut.len())? {
            return Ok(false);
        }
        let n = self.source.root.grid.tile_cells as usize;
        let morph = self.previous.is_some() && self.config.morph_duration_s > 0.0;
        let mut decoded = 0usize;
        let mut decode_workspace = 0usize;
        let mut material_coords = BTreeSet::new();
        for &coord in cut {
            let metadata = self.metadata(coord).await?;
            if metadata.inflight_bytes > self.config.max_inflight_bytes {
                return Ok(false);
            }
            decoded = decoded
                .checked_add(metadata.page_bytes)
                .ok_or_else(|| terrain_error("terrain selection page reservation overflow"))?;
            decode_workspace = decode_workspace.max(metadata.decode_workspace);
            if self.config.material_lod_bias != 0 && coord.lod > 0 {
                material_coords.extend(children(&self.source.root, coord)?);
            } else {
                material_coords.insert(coord);
            }
        }
        if material_coords.len() > self.config.max_material_pages {
            return Ok(false);
        }
        for coord in material_coords {
            let metadata = self.metadata(coord).await?;
            if metadata.inflight_bytes > self.config.max_inflight_bytes {
                return Ok(false);
            }
            decoded = decoded
                .checked_add(metadata.weight_bytes)
                .ok_or_else(|| terrain_error("terrain selection material reservation overflow"))?;
            decode_workspace = decode_workspace.max(metadata.decode_workspace);
        }
        let workspace = mesh_workspace_bytes(n, cut.len(), morph)?.max(decode_workspace);
        if decoded
            .checked_add(workspace)
            .is_none_or(|bytes| bytes > self.config.max_cpu_bytes)
        {
            return Ok(false);
        }
        let old_weights = if morph {
            self.previous.map_or(0, |cut| {
                cut.surface_pages
                    .iter()
                    .map(|page| page.decoded_bytes())
                    .sum()
            })
        } else {
            0
        };
        let page_bytes = decoded
            .checked_add(old_weights)
            .ok_or_else(|| terrain_error("terrain selection field reservation overflow"))?;
        let geometry = mesh_geometry_bytes(n, cut.len(), morph)?;
        let vertices = mesh_vertex_capacity(n, cut.len())?;
        let retained = page_bytes
            .checked_add(geometry)
            .and_then(|bytes| bytes.checked_add(vertices * 24))
            .ok_or_else(|| terrain_error("terrain selection retained reservation overflow"))?;
        if retained > self.config.max_cpu_bytes {
            return Ok(false);
        }
        if let Some(previous) = self.previous.filter(|_| morph) {
            let coarsening = previous
                .patches
                .iter()
                .any(|old| cut.iter().any(|&new| descendant_of(old.coord, new)));
            if coarsening {
                let mut common: BTreeSet<_> = previous
                    .patches
                    .iter()
                    .map(|patch| patch.coord)
                    .chain(cut.iter().copied())
                    .collect();
                let coords: Vec<_> = common.iter().copied().collect();
                common.retain(|coarse| !coords.iter().any(|&fine| descendant_of(fine, *coarse)));
                if common.len() > self.config.max_pages {
                    return Ok(false);
                }
                let common_vertices = mesh_vertex_capacity(n, common.len())?;
                let common_indices = mesh_index_capacity(n, common.len())?;
                let stage_geometry = mesh_geometry_bytes(n, common.len(), true)?
                    .checked_add(geometry)
                    .ok_or_else(|| {
                        terrain_error("terrain selection transition geometry overflow")
                    })?;
                // Match the existing two-phase preparation reservation. The
                // caller already removed every live old cut from max_cpu_bytes.
                let working = retained
                    .checked_add(previous.cpu_page_bytes)
                    .and_then(|bytes| bytes.checked_add(page_bytes))
                    .and_then(|bytes| bytes.checked_add(stage_geometry))
                    .and_then(|bytes| bytes.checked_add((common_vertices + vertices) * 49))
                    .and_then(|bytes| bytes.checked_add(common_vertices * 192 + common_indices * 8))
                    .ok_or_else(|| {
                        terrain_error("terrain selection transition workspace overflow")
                    })?;
                if stage_geometry > self.config.max_geometry_bytes
                    || working > self.config.max_cpu_bytes
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}
fn children(root: &Root, coord: PageCoord) -> Result<Vec<PageCoord>> {
    let mut result = Vec::with_capacity(4);
    for z in 0..2 {
        for x in 0..2 {
            let child = PageCoord {
                lod: coord.lod - 1,
                x: coord.x * 2 + x,
                z: coord.z * 2 + z,
            };
            if root.contains_page(child).map_err(terrain_error)? {
                result.push(child);
            }
        }
    }
    Ok(result)
}
fn page_distance(
    root: &Root,
    frame: TerrainQueryFrame,
    coord: PageCoord,
    position: [f64; 3],
) -> f64 {
    let size = i64::from(root.grid.tile_cells) << coord.lod;
    let base = [coord.x * size, coord.z * size];
    let offset = placement(root, frame, base, 0.0).unwrap_or([f64::INFINITY; 3]);
    let dx = (offset[0] - position[0])
        .max(0.0)
        .max(position[0] - offset[0] - size as f64 * root.grid.cell_size_m[0]);
    let dz = (offset[2] - position[2])
        .max(0.0)
        .max(position[2] - offset[2] - size as f64 * root.grid.cell_size_m[1]);
    dx.hypot(dz)
}
fn priority(
    root: &Root,
    frame: TerrainQueryFrame,
    coord: PageCoord,
    focuses: &[TerrainFocus],
) -> f64 {
    focuses
        .iter()
        .map(|focus| {
            f64::from(focus.priority) * 1e9
                + 1e6 / (1.0 + page_distance(root, frame, coord, focus.position_m))
        })
        .fold(0.0, f64::max)
}

fn morph_positions(
    root: &Arc<Root>,
    mesh: &MeshData,
    previous: &PreparedTerrainCut,
) -> Option<SurfacePositionsAndNormals> {
    if !Arc::ptr_eq(&previous.root, root) {
        return None;
    }
    let mut positions = mesh.positions.clone();
    let mut normals = mesh.normals.clone();
    let mut referenced = vec![false; positions.len()];
    for &vertex in &mesh.indices {
        referenced[vertex as usize] = true;
    }
    for (i, key) in mesh.keys.iter().enumerate() {
        if !referenced[i] {
            continue;
        }
        let (y, normal) = sample_cut_vertex(previous, *key)?;
        positions[i][1] = (y - mesh.base_height_m) as f32;
        normals[i] = normal;
    }
    Some((positions, normals))
}

fn sample_cut_vertex(previous: &PreparedTerrainCut, key: [i64; 2]) -> Option<(f64, [f32; 3])> {
    let tile_cells = previous.root.grid.tile_cells;
    let cells_per_side = tile_cells as usize;
    let stride = cells_per_side + 1;
    for old in previous.patches.iter().filter(|patch| {
        let size = i64::from(tile_cells) << patch.coord.lod;
        key[0] >= patch.base_cells[0]
            && key[0] <= patch.base_cells[0] + size
            && key[1] >= patch.base_cells[1]
            && key[1] <= patch.base_cells[1] + size
    }) {
        let step = (1i64 << old.coord.lod) as f64;
        let local_x = (i128::from(key[0]) - i128::from(old.base_cells[0])) as f64 / step;
        let local_z = (i128::from(key[1]) - i128::from(old.base_cells[1])) as f64 / step;
        let x0 = (local_x.floor() as usize).min(cells_per_side - 1);
        let z0 = (local_z.floor() as usize).min(cells_per_side - 1);
        for z in [z0, z0.saturating_sub(1)] {
            for x in [x0, x0.saturating_sub(1)] {
                if local_x < x as f64
                    || local_x > x as f64 + 1.0
                    || local_z < z as f64
                    || local_z > z as f64 + 1.0
                    || old.page.coverage.cells[z * cells_per_side + x] != Coverage::Solid
                {
                    continue;
                }
                let fx = local_x - x as f64;
                let fz = local_z - z as f64;
                let first_vertex = z * stride + x;
                let (indices, weights) = if fx >= fz {
                    (
                        [first_vertex, first_vertex + 1, first_vertex + stride + 1],
                        [1.0 - fx, fx - fz, fz],
                    )
                } else {
                    (
                        [
                            first_vertex,
                            first_vertex + stride,
                            first_vertex + stride + 1,
                        ],
                        [1.0 - fz, fz - fx, fx],
                    )
                };
                let mut height = old.base_height_m;
                let mut normal = glam::DVec3::ZERO;
                for corner in 0..3 {
                    height +=
                        f64::from(old.surface_positions[indices[corner]][1]) * weights[corner];
                    normal += glam::Vec3::from_array(old.normals[indices[corner]]).as_dvec3()
                        * weights[corner];
                }
                return Some((height, normal.normalize_or_zero().as_vec3().to_array()));
            }
        }
    }
    None
}
