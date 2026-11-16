//! Unified Pipeline Cache
//!
//! Central owner of **all** `wgpu::RenderPipeline` and `wgpu::ComputePipeline`
//! instances. Pipelines are stored in contiguous `Vec`s and addressed through
//! lightweight [`RenderPipelineId`] / [`ComputePipelineId`] handles.
//!
//! # Two-Level Caching (L1 / L2)
//!
//! Material-driven geometry pipelines benefit from the existing **L1 fast cache**
//! (`FastPipelineKey` → `RenderPipelineId`) that avoids rebuilding the full
//! descriptor key every frame. L1 keys are cheap `Copy` structs based on
//! resource handles and version counters.
//!
//! All pipeline families share the **L2 canonical cache** keyed by the full
//! state descriptor (`GraphicsPipelineKey`, `FullscreenPipelineKey`,
//! `ComputePipelineKey`, `SimpleGeometryPipelineKey`). The L2 maps retain the
//! complete canonical key and use `Eq` after hashing, so a hash collision can
//! never alias distinct physical pipeline state. Keys are cloned only when a
//! cold pipeline is published.
//!
//! # Shader Modules
//!
//! Shader module caching has been extracted into [`ShaderManager`] to decouple
//! concerns. `PipelineCache` depends on `ShaderManager` for module lookup but
//! does not own the module cache.
//!
//! [`ShaderManager`]: super::shader_manager::ShaderManager

#[cfg(not(target_arch = "wasm32"))]
use super::background::{
    BackgroundCompiler, BackgroundPipelineKey, PendingPipeline, PipelineCompletion, PipelineJob,
    PreparedRenderPipeline,
};
#[cfg(feature = "debug_view")]
use myth_scene::DebugViewMode;
use rustc_hash::FxHashMap;
#[cfg(not(target_arch = "wasm32"))]
use rustc_hash::FxHashSet;
use smallvec::SmallVec;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::gpu::{BindingInterfaceId, GpuGlobalState, Tracked};
use crate::graph::extracted::{ItemShaderFeatures, SceneFeatures};
use crate::pipeline::pipeline_id::{ComputePipelineId, RenderPipelineId};
use crate::pipeline::pipeline_key::{
    ComputePipelineKey, FullscreenPipelineKey, GraphicsPipelineKey, PipelineFlags,
    SimpleGeometryPipelineKey,
};
use crate::pipeline::shader_gen::ShaderCompilationOptions;
use crate::pipeline::shader_manager::{ShaderManager, ShaderSource};
use crate::pipeline::vertex::GeneratedVertexLayout;
use myth_assets::{GeometryHandle, MaterialHandle};
use myth_resources::uniforms::{clustered_lighting_structs_wgsl, scene_lighting_structs_wgsl};

// ─── L1 Fast Keys ────────────────────────────────────────────────────────────

/// L1 fast key for material-driven geometry pipelines.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Copy)]
pub struct FastPipelineKey {
    pub material_handle: MaterialHandle,
    pub material_asset_version: u32,
    pub material_asset_identity: u64,
    pub material_version: u64,
    pub geometry_handle: GeometryHandle,
    pub geometry_asset_version: u32,
    pub geometry_asset_identity: u64,
    pub geometry_version: u64,
    pub vertex_layout_id: u64,
    pub instance_variants: u32,
    pub item_shader_features: ItemShaderFeatures,
    pub shader_source_identity: u64,
    pub global_layout_id: u64,
    pub global_binding_interface_id: BindingInterfaceId,
    pub material_layout_id: u64,
    pub material_binding_interface_id: BindingInterfaceId,
    pub object_layout_id: u64,
    pub object_binding_interface_id: BindingInterfaceId,
    pub scene_variants: SceneFeatures,
    pub scene_defines_hash: u64,
    pub taa_enabled: bool,
    pub pipeline_settings_version: u64,
    /// Canonical material-pipeline debug specialization.
    ///
    /// [`DebugViewMode::None`] represents both the final image and every
    /// post-process debug overlay because those modes do not change the main
    /// material shader. Material-override modes retain their exact value.
    #[cfg(feature = "debug_view")]
    pub debug_view_mode: DebugViewMode,
}

#[cfg(feature = "debug_view")]
#[inline]
#[must_use]
pub(crate) const fn canonical_material_debug_view_mode(mode: DebugViewMode) -> DebugViewMode {
    if mode.is_material_override() {
        mode
    } else {
        DebugViewMode::None
    }
}

/// L1 fast key for shadow depth-only pipelines.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Copy)]
pub struct FastShadowPipelineKey {
    pub material_handle: MaterialHandle,
    pub material_asset_version: u32,
    pub material_asset_identity: u64,
    pub material_version: u64,
    pub geometry_handle: GeometryHandle,
    pub geometry_asset_version: u32,
    pub geometry_asset_identity: u64,
    pub geometry_version: u64,
    pub vertex_layout_id: u64,
    pub instance_variants: u32,
    pub item_shader_features: ItemShaderFeatures,
    pub shader_source_identity: u64,
    pub shadow_global_layout_id: u64,
    pub material_layout_id: u64,
    pub material_binding_interface_id: BindingInterfaceId,
    pub object_layout_id: u64,
    pub object_binding_interface_id: BindingInterfaceId,
    pub pipeline_settings_version: u64,
}

// ─── Pipeline Cache ──────────────────────────────────────────────────────────

/// The physical pipeline and its stable opaque draw-order group. Forward depth
/// can combine pipelines that used different tests against prefilled depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScenePipeline {
    pub(crate) physical: RenderPipelineId,
    pub(crate) sort_group: u32,
}

/// Compilation policy for material, prepass and shadow geometry pipelines.
///
/// Background mode moves native driver PSO creation off the renderer thread.
/// Shader generation and layout preparation remain on the renderer thread.
/// Web targets retain synchronous compilation because WGPU handles cannot be
/// sent to a native worker there. Other pipeline families remain synchronous.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PipelineCompilationMode {
    #[default]
    Synchronous,
    Background,
}

/// Readiness of the background geometry-pipeline compiler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCompilationStatus {
    /// Exact canonical requests currently queued or being compiled.
    pub pending: usize,
    /// Distinct requests deferred by the bounded queue during this frame.
    pub deferred: usize,
    /// Failed canonical requests, or a failed compiler worker.
    pub failed: usize,
    /// Successful background PSOs accepted during this cache's lifetime.
    pub completed: u64,
    /// Cumulative worker `create_render_pipeline` wall time for accepted PSOs.
    pub create_ns: u64,
}

impl PipelineCompilationStatus {
    #[must_use]
    pub const fn all_ready(self) -> bool {
        self.pending == 0 && self.deferred == 0 && self.failed == 0
    }
}

/// Central pipeline storage and deduplication cache.
///
/// Alongside every compiled pipeline, the cache can optionally store the
/// pipeline's [`Tracked<wgpu::BindGroupLayout>`] array.  This allows
/// downstream code (e.g. RDG pass nodes) to look up layouts by pipeline
/// ID without holding onto layout objects themselves, enabling stateless
/// pass-node designs.
pub struct PipelineCache {
    compilation_mode: PipelineCompilationMode,
    #[cfg(not(target_arch = "wasm32"))]
    background: Option<BackgroundCompiler>,
    #[cfg(not(target_arch = "wasm32"))]
    background_generation: Arc<AtomicU64>,
    #[cfg(not(target_arch = "wasm32"))]
    next_background_ticket: u64,
    #[cfg(not(target_arch = "wasm32"))]
    pending: FxHashMap<BackgroundPipelineKey, PendingPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    deferred: FxHashSet<BackgroundPipelineKey>,
    #[cfg(not(target_arch = "wasm32"))]
    failed: FxHashSet<BackgroundPipelineKey>,
    #[cfg(not(target_arch = "wasm32"))]
    background_failed: bool,
    #[cfg(not(target_arch = "wasm32"))]
    background_completed: u64,
    #[cfg(not(target_arch = "wasm32"))]
    background_create_ns: u64,
    /// Driver compilation reuse within this device's lifetime; never persisted.
    driver_cache: Option<wgpu::PipelineCache>,
    // ---- Storage (contiguous, indexed by Id) ----
    render_pipelines: Vec<wgpu::RenderPipeline>,
    compute_pipelines: Vec<wgpu::ComputePipeline>,

    /// Per-render-pipeline tracked bind-group layouts (parallel to `render_pipelines`).
    /// An entry is `None` if the caller did not register layouts for that pipeline.
    render_layouts: Vec<Option<SmallVec<[Tracked<wgpu::BindGroupLayout>; 4]>>>,
    /// Per-compute-pipeline tracked bind-group layouts.
    compute_layouts: Vec<Option<SmallVec<[Tracked<wgpu::BindGroupLayout>; 4]>>>,

    // ---- L2 canonical lookups (complete full-state key → Id) ----
    graphics_lookup: FxHashMap<GraphicsPipelineKey, RenderPipelineId>,
    fullscreen_lookup: FxHashMap<FullscreenPipelineKey, RenderPipelineId>,
    simple_geometry_lookup: FxHashMap<SimpleGeometryPipelineKey, RenderPipelineId>,
    compute_lookup: FxHashMap<ComputePipelineKey, ComputePipelineId>,

    // ---- L1 fast lookups (handle+version → Id) ----
    fast_cache: FxHashMap<(FastPipelineKey, bool), ScenePipeline>,
    opaque_sort_groups: FxHashMap<GraphicsPipelineKey, u32>,
    fast_shadow_cache: FxHashMap<FastShadowPipelineKey, RenderPipelineId>,
}

impl Default for PipelineCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            compilation_mode: PipelineCompilationMode::Synchronous,
            #[cfg(not(target_arch = "wasm32"))]
            background: None,
            #[cfg(not(target_arch = "wasm32"))]
            background_generation: Arc::new(AtomicU64::new(1)),
            #[cfg(not(target_arch = "wasm32"))]
            next_background_ticket: 0,
            #[cfg(not(target_arch = "wasm32"))]
            pending: FxHashMap::default(),
            #[cfg(not(target_arch = "wasm32"))]
            deferred: FxHashSet::default(),
            #[cfg(not(target_arch = "wasm32"))]
            failed: FxHashSet::default(),
            #[cfg(not(target_arch = "wasm32"))]
            background_failed: false,
            #[cfg(not(target_arch = "wasm32"))]
            background_completed: 0,
            #[cfg(not(target_arch = "wasm32"))]
            background_create_ns: 0,
            driver_cache: None,
            render_pipelines: Vec::with_capacity(64),
            compute_pipelines: Vec::with_capacity(8),
            render_layouts: Vec::with_capacity(64),
            compute_layouts: Vec::with_capacity(8),
            graphics_lookup: FxHashMap::default(),
            fullscreen_lookup: FxHashMap::default(),
            simple_geometry_lookup: FxHashMap::default(),
            compute_lookup: FxHashMap::default(),
            fast_cache: FxHashMap::default(),
            opaque_sort_groups: FxHashMap::default(),
            fast_shadow_cache: FxHashMap::default(),
        }
    }

    pub(crate) fn compilation_mode(&self) -> PipelineCompilationMode {
        self.compilation_mode
    }

    /// Select compilation for geometry requests. Existing synchronous entry
    /// points always retain their blocking contract. Changing mode invalidates
    /// only main L1 sort records; already compiled physical PSOs remain usable.
    pub fn set_compilation_mode(&mut self, mode: PipelineCompilationMode) {
        // The scheduling policy also determines the transparent sort group.
        // Keep both on the synchronous path when no worker exists on the target.
        let mode = if cfg!(target_arch = "wasm32") {
            PipelineCompilationMode::Synchronous
        } else {
            mode
        };
        if self.compilation_mode == mode {
            return;
        }
        self.compilation_mode = mode;
        self.fast_cache.clear();
        #[cfg(not(target_arch = "wasm32"))]
        if mode == PipelineCompilationMode::Background {
            self.background_failed = false;
            self.ensure_background_worker();
        }
    }

    /// Poll completed native geometry pipelines without waiting. Call once at
    /// the start of each renderer frame, before collecting readiness requests.
    pub fn begin_frame(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.deferred.clear();
            self.poll_background();
        }
    }

    #[must_use]
    pub fn compilation_status(&self) -> PipelineCompilationStatus {
        #[cfg(not(target_arch = "wasm32"))]
        {
            PipelineCompilationStatus {
                pending: self.pending.len(),
                deferred: self.deferred.len(),
                failed: self.failed.len().max(usize::from(
                    self.background_failed
                        && self.compilation_mode == PipelineCompilationMode::Background,
                )),
                completed: self.background_completed,
                create_ns: self.background_create_ns,
            }
        }
        #[cfg(target_arch = "wasm32")]
        PipelineCompilationStatus::default()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_background_worker(&mut self) {
        if self.background.is_some() || self.background_failed {
            return;
        }
        match BackgroundCompiler::new() {
            Ok(worker) => self.background = Some(worker),
            Err(error) => self.fail_background_worker(&format!("could not spawn worker: {error}")),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fail_background_worker(&mut self, reason: &str) {
        if !self.background_failed {
            log::error!("Background pipeline compiler failed: {reason}");
        }
        self.background_failed = true;
        // A lost executor says nothing about the validity of these descriptors.
        // Drop its endpoints without waiting. Synchronous callers can rebuild.
        self.pending.clear();
        self.deferred.clear();
        self.background = None;
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn can_queue_background(&mut self, key: &BackgroundPipelineKey) -> bool {
        if self.pending.contains_key(key) || self.failed.contains(key) {
            return false;
        }
        self.ensure_background_worker();
        if self.background_failed {
            return false;
        }
        let worker = self
            .background
            .as_ref()
            .expect("compiler was not initialized");
        if worker.jobs.is_disconnected() {
            self.fail_background_worker("request channel disconnected");
            return false;
        }
        if self.pending.len() >= super::background::PIPELINE_JOB_CAPACITY || worker.jobs.is_full() {
            self.deferred.insert(key.clone());
            return false;
        }
        true
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn queue_background(&mut self, key: BackgroundPipelineKey, pipeline: PreparedRenderPipeline) {
        self.next_background_ticket = self
            .next_background_ticket
            .checked_add(1)
            .expect("background pipeline ticket exhausted");
        let ticket = self.next_background_ticket;
        let (reply, completion) = flume::bounded(1);
        let job = PipelineJob {
            key: key.clone(),
            generation: self.background_generation.load(Ordering::Acquire),
            current_generation: Arc::clone(&self.background_generation),
            ticket,
            pipeline,
            reply,
        };
        match self
            .background
            .as_ref()
            .expect("compiler was not initialized")
            .jobs
            .try_send(job)
        {
            Ok(()) => {
                self.deferred.remove(&key);
                assert!(
                    self.pending
                        .insert(key, PendingPipeline { ticket, completion })
                        .is_none()
                );
            }
            Err(flume::TrySendError::Full(_)) => {
                self.deferred.insert(key);
            }
            Err(flume::TrySendError::Disconnected(_)) => {
                self.fail_background_worker("request channel disconnected while queueing");
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn accept_background_completion(&mut self, completion: PipelineCompletion) {
        if completion.generation != self.background_generation.load(Ordering::Acquire)
            || self
                .pending
                .get(&completion.key)
                .map(|pending| pending.ticket)
                != Some(completion.ticket)
        {
            return;
        }
        self.pending.remove(&completion.key);
        match completion.result {
            Ok(pipeline) => {
                self.background_completed = self.background_completed.saturating_add(1);
                self.background_create_ns = self
                    .background_create_ns
                    .saturating_add(completion.create_ns);
                let id = self.push_render_pipeline(pipeline);
                match completion.key {
                    BackgroundPipelineKey::Graphics(key) => {
                        assert!(self.graphics_lookup.insert(key, id).is_none());
                    }
                    BackgroundPipelineKey::SimpleGeometry(key) => {
                        assert!(self.simple_geometry_lookup.insert(key, id).is_none());
                    }
                }
            }
            Err(error) => {
                log::error!(
                    "Background pipeline compilation failed: {error}; key={:?}",
                    completion.key,
                );
                self.failed.insert(completion.key);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_background(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut ready = SmallVec::<[PipelineCompletion; 4]>::new();
        let mut disconnected = false;
        // At most PIPELINE_JOB_CAPACITY entries per renderer. Each owns an
        // independent reply so an idle auxiliary view cannot stall this one.
        for pending in self.pending.values() {
            match pending.completion.try_recv() {
                Ok(completion) => ready.push(completion),
                Err(flume::TryRecvError::Empty) => {}
                Err(flume::TryRecvError::Disconnected) => disconnected = true,
            }
        }
        // A hash-map iteration must not choose physical publication order:
        // preserve deterministic request order among this frame's ready jobs.
        ready.sort_unstable_by_key(|completion| completion.ticket);
        for completion in ready {
            self.accept_background_completion(completion);
        }
        if disconnected
            || self
                .background
                .as_ref()
                .is_some_and(|worker| worker.jobs.is_disconnected())
        {
            self.fail_background_worker("request or completion channel disconnected");
        }
    }

    /// The explicit synchronous API may encounter a request queued earlier by
    /// background mode. Consume that single compilation instead of creating a
    /// second PSO or later publishing two IDs for one canonical key.
    #[cfg(not(target_arch = "wasm32"))]
    fn finish_pending(&mut self, key: &BackgroundPipelineKey) {
        self.poll_background();
        if let Some(pending) = self.pending.get(key) {
            // This receiver has no sender on the cache. If the worker dies or
            // the queued job is dropped, recv returns an error rather than
            // waiting forever on an otherwise ownerless completion channel.
            match pending.completion.recv() {
                Ok(completion) => self.accept_background_completion(completion),
                Err(_) => {
                    self.fail_background_worker(
                        "completion channel disconnected during synchronous join",
                    );
                }
            }
        }
        assert!(
            !self.failed.contains(key),
            "requested pipeline failed background compilation"
        );
    }

    // ── Pipeline Retrieval (execute-phase, O(1)) ─────────────────────────────

    /// Retrieve a render pipeline by handle. **Panics** if the id is invalid.
    #[inline]
    #[must_use]
    pub fn get_render_pipeline(&self, id: RenderPipelineId) -> &wgpu::RenderPipeline {
        &self.render_pipelines[id.index()]
    }

    /// Retrieve a compute pipeline by handle. **Panics** if the id is invalid.
    #[inline]
    #[must_use]
    pub fn get_compute_pipeline(&self, id: ComputePipelineId) -> &wgpu::ComputePipeline {
        &self.compute_pipelines[id.index()]
    }

    /// Look up a fullscreen pipeline by its canonical descriptor without
    /// creating any WGPU objects.
    ///
    /// Deferred RDG nodes use this before creating bind-group and pipeline
    /// layouts so a cache hit remains a pure ID lookup during prepare.
    #[inline]
    #[must_use]
    pub fn get_fullscreen_pipeline_id(
        &self,
        canonical_key: &FullscreenPipelineKey,
    ) -> Option<RenderPipelineId> {
        self.fullscreen_lookup.get(canonical_key).copied()
    }

    /// Look up a compute pipeline by its canonical descriptor without
    /// creating any WGPU objects.
    ///
    /// Deferred RDG nodes use this to recover the tracked layouts registered
    /// alongside an existing L2 pipeline instead of recreating compatible
    /// physical layouts on an L1 miss.
    #[inline]
    #[must_use]
    pub fn get_compute_pipeline_id(
        &self,
        canonical_key: &ComputePipelineKey,
    ) -> Option<ComputePipelineId> {
        self.compute_lookup.get(canonical_key).copied()
    }

    // ── Layout Registration & Retrieval ──────────────────────────────────────

    /// Associate tracked bind-group layouts with an existing render pipeline.
    ///
    /// Call this immediately after `get_or_create_*` to enable downstream code
    /// to retrieve layouts via [`get_tracked_layout`](Self::get_tracked_layout)
    /// using only the [`RenderPipelineId`].
    pub fn register_render_layouts(
        &mut self,
        id: RenderPipelineId,
        layouts: SmallVec<[Tracked<wgpu::BindGroupLayout>; 4]>,
    ) {
        let idx = id.index();
        if idx >= self.render_layouts.len() {
            self.render_layouts.resize_with(idx + 1, || None);
        }
        self.render_layouts[idx] = Some(layouts);
    }

    /// Associate tracked bind-group layouts with an existing compute pipeline.
    pub fn register_compute_layouts(
        &mut self,
        id: ComputePipelineId,
        layouts: SmallVec<[Tracked<wgpu::BindGroupLayout>; 4]>,
    ) {
        let idx = id.index();
        if idx >= self.compute_layouts.len() {
            self.compute_layouts.resize_with(idx + 1, || None);
        }
        self.compute_layouts[idx] = Some(layouts);
    }

    /// Retrieve a tracked bind-group layout for a render pipeline.
    ///
    /// **Panics** if no layouts were registered for `id`, or if `group_index`
    /// is out of range.
    #[inline]
    #[must_use]
    pub fn get_tracked_layout(
        &self,
        id: RenderPipelineId,
        group_index: usize,
    ) -> &Tracked<wgpu::BindGroupLayout> {
        self.render_layouts[id.index()]
            .as_ref()
            .expect("No layouts registered for this pipeline")
            .get(group_index)
            .expect("group_index out of range")
    }

    /// Retrieve a tracked bind-group layout for a compute pipeline.
    #[inline]
    #[must_use]
    pub fn get_tracked_compute_layout(
        &self,
        id: ComputePipelineId,
        group_index: usize,
    ) -> &Tracked<wgpu::BindGroupLayout> {
        self.compute_layouts[id.index()]
            .as_ref()
            .expect("No layouts registered for this compute pipeline")
            .get(group_index)
            .expect("group_index out of range")
    }

    // ── Cache Invalidation ───────────────────────────────────────────────────

    /// Clears **all** cached pipelines.
    ///
    /// The `ShaderManager` module cache is *not* affected — shader source code
    /// is independent of these settings.
    #[deprecated(note = "Prefer targeted invalidation via version increments")]
    pub fn clear(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Reuse the one worker: old queued jobs observe this generation
            // before compilation, and any running old result is ignored.
            self.background_generation.fetch_add(1, Ordering::AcqRel);
            self.pending.clear();
            self.deferred.clear();
            self.failed.clear();
            self.background_failed = false;
        }
        self.driver_cache = None;
        self.render_pipelines.clear();
        self.render_layouts.clear();
        self.compute_layouts.clear();
        self.compute_pipelines.clear();
        self.graphics_lookup.clear();
        self.fullscreen_lookup.clear();
        self.simple_geometry_lookup.clear();
        self.compute_lookup.clear();
        self.fast_cache.clear();
        self.opaque_sort_groups.clear();
        self.fast_shadow_cache.clear();
    }

    // ── L1 Fast Cache (material geometry pipelines) ──────────────────────────

    #[must_use]
    pub fn get_pipeline_fast(&self, fast_key: FastPipelineKey) -> Option<RenderPipelineId> {
        self.get_scene_pipeline_fast(fast_key, false)
            .map(|pipeline| pipeline.physical)
    }

    pub(crate) fn get_scene_pipeline_fast(
        &self,
        fast_key: FastPipelineKey,
        forward_opaque_depth: bool,
    ) -> Option<ScenePipeline> {
        self.fast_cache
            .get(&(fast_key, forward_opaque_depth))
            .copied()
    }

    pub fn insert_pipeline_fast(&mut self, fast_key: FastPipelineKey, id: RenderPipelineId) {
        self.insert_scene_pipeline_fast(
            fast_key,
            false,
            ScenePipeline {
                physical: id,
                sort_group: id.0,
            },
        );
    }

    pub(crate) fn insert_scene_pipeline_fast(
        &mut self,
        fast_key: FastPipelineKey,
        forward_opaque_depth: bool,
        pipeline: ScenePipeline,
    ) {
        self.fast_cache
            .insert((fast_key, forward_opaque_depth), pipeline);
    }

    pub(crate) fn reserve_scene_pipeline_order(
        &mut self,
        mut canonical: GraphicsPipelineKey,
        opaque_hdr: bool,
        prefilled_compare: Option<wgpu::CompareFunction>,
    ) {
        if !opaque_hdr && self.compilation_mode == PipelineCompilationMode::Synchronous {
            return;
        }
        if let Some(compare) = prefilled_compare.filter(|_| opaque_hdr) {
            canonical.depth_compare = compare;
            canonical.flags.remove(PipelineFlags::DEPTH_WRITE);
        }
        // Reserve in deterministic request order, before asynchronous completion
        // can change physical creation order or coplanar opaque draw order.
        let next =
            u32::try_from(self.opaque_sort_groups.len()).expect("too many opaque sort groups");
        self.opaque_sort_groups.entry(canonical).or_insert(next);
    }

    pub(crate) fn scene_pipeline_order(
        &mut self,
        physical: RenderPipelineId,
        mut canonical: GraphicsPipelineKey,
        opaque_hdr: bool,
        prefilled_compare: Option<wgpu::CompareFunction>,
    ) -> ScenePipeline {
        self.reserve_scene_pipeline_order(canonical.clone(), opaque_hdr, prefilled_compare);
        if !opaque_hdr && self.compilation_mode == PipelineCompilationMode::Synchronous {
            return ScenePipeline {
                physical,
                sort_group: physical.0,
            };
        }
        if let Some(compare) = prefilled_compare.filter(|_| opaque_hdr) {
            canonical.depth_compare = compare;
            canonical.flags.remove(PipelineFlags::DEPTH_WRITE);
        }
        ScenePipeline {
            physical,
            sort_group: self.opaque_sort_groups[&canonical],
        }
    }

    #[must_use]
    pub fn get_shadow_pipeline_fast(
        &self,
        fast_key: FastShadowPipelineKey,
    ) -> Option<RenderPipelineId> {
        self.fast_shadow_cache.get(&fast_key).copied()
    }

    pub fn insert_shadow_pipeline_fast(
        &mut self,
        fast_key: FastShadowPipelineKey,
        id: RenderPipelineId,
    ) {
        self.fast_shadow_cache.insert(fast_key, id);
    }

    // ── L2 Canonical: Material Geometry Pipeline ─────────────────────────────

    /// Look up or create a material-driven geometry pipeline.
    ///
    /// This is the main entry point for post-DPE scene draw preparation.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn get_or_create_graphics(
        &mut self,
        device: &wgpu::Device,
        shader_manager: &mut ShaderManager,
        shader_source: ShaderSource<'_>,
        canonical_key: &GraphicsPipelineKey,
        options: &ShaderCompilationOptions,
        vertex_layout: &GeneratedVertexLayout,
        material_layout: &wgpu::BindGroupLayout,
        material_binding_wgsl: &str,
        object_layout: &wgpu::BindGroupLayout,
        object_binding_wgsl: &str,
        gpu_world: &GpuGlobalState,
        screen_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> RenderPipelineId {
        #[cfg(not(target_arch = "wasm32"))]
        self.finish_pending(&BackgroundPipelineKey::Graphics(canonical_key.clone()));
        self.create_or_queue_graphics(
            device,
            shader_manager,
            shader_source,
            canonical_key,
            options,
            vertex_layout,
            material_layout,
            material_binding_wgsl,
            object_layout,
            object_binding_wgsl,
            gpu_world,
            screen_bind_group_layout,
            false,
        )
        .expect("synchronous pipeline creation did not publish a result")
    }

    /// Request a geometry pipeline without waiting for native background PSO
    /// creation. `None` means this exact request is not ready for drawing.
    #[allow(clippy::too_many_arguments)]
    pub fn request_graphics(
        &mut self,
        device: &wgpu::Device,
        shader_manager: &mut ShaderManager,
        shader_source: ShaderSource<'_>,
        canonical_key: &GraphicsPipelineKey,
        options: &ShaderCompilationOptions,
        vertex_layout: &GeneratedVertexLayout,
        material_layout: &wgpu::BindGroupLayout,
        material_binding_wgsl: &str,
        object_layout: &wgpu::BindGroupLayout,
        object_binding_wgsl: &str,
        gpu_world: &GpuGlobalState,
        screen_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Option<RenderPipelineId> {
        if self.compilation_mode == PipelineCompilationMode::Synchronous
            || cfg!(target_arch = "wasm32")
        {
            return Some(self.get_or_create_graphics(
                device,
                shader_manager,
                shader_source,
                canonical_key,
                options,
                vertex_layout,
                material_layout,
                material_binding_wgsl,
                object_layout,
                object_binding_wgsl,
                gpu_world,
                screen_bind_group_layout,
            ));
        }
        self.create_or_queue_graphics(
            device,
            shader_manager,
            shader_source,
            canonical_key,
            options,
            vertex_layout,
            material_layout,
            material_binding_wgsl,
            object_layout,
            object_binding_wgsl,
            gpu_world,
            screen_bind_group_layout,
            true,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn create_or_queue_graphics(
        &mut self,
        device: &wgpu::Device,
        shader_manager: &mut ShaderManager,
        shader_source: ShaderSource<'_>,
        canonical_key: &GraphicsPipelineKey,
        options: &ShaderCompilationOptions,
        vertex_layout: &GeneratedVertexLayout,
        material_layout: &wgpu::BindGroupLayout,
        material_binding_wgsl: &str,
        object_layout: &wgpu::BindGroupLayout,
        object_binding_wgsl: &str,
        gpu_world: &GpuGlobalState,
        screen_bind_group_layout: &wgpu::BindGroupLayout,
        background: bool,
    ) -> Option<RenderPipelineId> {
        if let Some(&id) = self.graphics_lookup.get(canonical_key) {
            return Some(id);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let background_key = BackgroundPipelineKey::Graphics(canonical_key.clone());
        #[cfg(not(target_arch = "wasm32"))]
        if background && !self.can_queue_background(&background_key) {
            return None;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = background;

        // Compile shader via ShaderManager
        let binding_code = format!(
            "{}\n{}\n{}",
            gpu_world.binding_wgsl, material_binding_wgsl, object_binding_wgsl
        );

        let mut opts = options.clone();
        opts.inject_code("vertex_input_code", &vertex_layout.vertex_input_code);
        opts.inject_code("binding_code", binding_code);
        opts.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());
        opts.inject_code(
            "clustered_lighting_structs",
            clustered_lighting_structs_wgsl(),
        );

        let (shader_module, needs_screen_group) = shader_manager.get_or_compile_geometry(
            device,
            shader_source,
            &opts,
            canonical_key
                .flags
                .contains(PipelineFlags::OPTIONAL_SCREEN_GROUP),
        );
        let bind_group_layouts = [
            Some(&gpu_world.layout),
            Some(material_layout),
            Some(object_layout),
            Some(screen_bind_group_layout),
        ];
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Render Pipeline Layout"),
            bind_group_layouts: if needs_screen_group {
                &bind_group_layouts
            } else {
                &bind_group_layouts[..3]
            },
            immediate_size: 0,
        });

        let vertex_buffers_layout: Vec<_> =
            vertex_layout.buffers.iter().map(|l| l.as_wgpu()).collect();

        let color_targets: Vec<Option<wgpu::ColorTargetState>> = canonical_key
            .color_targets
            .iter()
            .map(|target| {
                Some(wgpu::ColorTargetState {
                    format: target.format,
                    blend: target.blend.as_ref().map(|bk| wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: bk.color.src_factor,
                            dst_factor: bk.color.dst_factor,
                            operation: bk.color.operation,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: bk.alpha.src_factor,
                            dst_factor: bk.alpha.dst_factor,
                            operation: bk.alpha.operation,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::from_bits_retain(target.write_mask),
                })
            })
            .collect();

        let descriptor = wgpu::RenderPipelineDescriptor {
            label: Some("Scene Render Pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: shader_module,
                entry_point: Some("vs_main"),
                buffers: &vertex_buffers_layout,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader_module,
                entry_point: Some("fs_main"),
                targets: &color_targets,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: canonical_key.topology,
                front_face: canonical_key.front_face,
                cull_mode: canonical_key.cull_mode,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: canonical_key.depth_format,
                depth_write_enabled: Some(canonical_key.flags.contains(PipelineFlags::DEPTH_WRITE)),
                depth_compare: Some(canonical_key.depth_compare),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: canonical_key.depth_bias.constant,
                    slope_scale: f32::from_bits(canonical_key.depth_bias.slope_scale_bits),
                    clamp: f32::from_bits(canonical_key.depth_bias.clamp_bits),
                },
            }),
            multisample: wgpu::MultisampleState {
                count: canonical_key.sample_count,
                mask: !0,
                alpha_to_coverage_enabled: canonical_key
                    .flags
                    .contains(PipelineFlags::ALPHA_TO_COVERAGE),
            },
            multiview_mask: None,
            cache: self.driver_cache(device),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if background {
            let prepared = PreparedRenderPipeline::from_descriptor(device, &descriptor);
            self.queue_background(background_key, prepared);
            return None;
        }
        let pipeline = device.create_render_pipeline(&descriptor);
        let id = self.push_render_pipeline(pipeline);
        self.graphics_lookup.insert(canonical_key.clone(), id);
        Some(id)
    }

    // ── L2 Canonical: Fullscreen / Post-Process Pipeline ─────────────────────

    /// Look up or create a fullscreen / post-processing render pipeline.
    ///
    /// The caller must supply the pre-created `pipeline_layout` because
    /// bind-group layouts vary widely across post-processing passes.
    ///
    /// Primitive state uses the topology selected by the canonical key with
    /// no culling, CCW front faces, and no vertex buffers.
    pub fn get_or_create_fullscreen(
        &mut self,
        device: &wgpu::Device,
        shader_module: &wgpu::ShaderModule,
        pipeline_layout: &wgpu::PipelineLayout,
        canonical_key: &FullscreenPipelineKey,
        label: &str,
    ) -> RenderPipelineId {
        self.get_or_create_fullscreen_with_options(
            device,
            shader_module,
            pipeline_layout,
            canonical_key,
            &wgpu::PipelineCompilationOptions::default(),
            label,
        )
    }

    /// Look up or create a fullscreen pipeline with fragment-stage WGSL
    /// override constants.
    ///
    /// `canonical_key` must be constructed with
    /// [`FullscreenPipelineKey::with_compilation_options`] using the same
    /// options so distinct specializations cannot collide in the L2 cache.
    pub fn get_or_create_fullscreen_with_options(
        &mut self,
        device: &wgpu::Device,
        shader_module: &wgpu::ShaderModule,
        pipeline_layout: &wgpu::PipelineLayout,
        canonical_key: &FullscreenPipelineKey,
        compilation_options: &wgpu::PipelineCompilationOptions<'_>,
        label: &str,
    ) -> RenderPipelineId {
        if let Some(&id) = self.fullscreen_lookup.get(canonical_key) {
            return id;
        }

        // Rebuild wgpu types from key mirrors
        let color_targets: Vec<Option<wgpu::ColorTargetState>> = canonical_key
            .color_targets
            .iter()
            .map(|ct| {
                Some(wgpu::ColorTargetState {
                    format: ct.format,
                    blend: ct.blend.map(|bk| wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: bk.color.src_factor,
                            dst_factor: bk.color.dst_factor,
                            operation: bk.color.operation,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: bk.alpha.src_factor,
                            dst_factor: bk.alpha.dst_factor,
                            operation: bk.alpha.operation,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::from_bits_truncate(ct.write_mask),
                })
            })
            .collect();

        let depth_stencil = canonical_key
            .depth_stencil
            .map(|dk| wgpu::DepthStencilState {
                format: dk.format,
                depth_write_enabled: dk.depth_write_enabled,
                depth_compare: dk.depth_compare,
                stencil: wgpu::StencilState {
                    front: wgpu::StencilFaceState {
                        compare: dk.stencil.front.compare,
                        fail_op: dk.stencil.front.fail_op,
                        depth_fail_op: dk.stencil.front.depth_fail_op,
                        pass_op: dk.stencil.front.pass_op,
                    },
                    back: wgpu::StencilFaceState {
                        compare: dk.stencil.back.compare,
                        fail_op: dk.stencil.back.fail_op,
                        depth_fail_op: dk.stencil.back.depth_fail_op,
                        pass_op: dk.stencil.back.pass_op,
                    },
                    read_mask: dk.stencil.read_mask,
                    write_mask: dk.stencil.write_mask,
                },
                bias: wgpu::DepthBiasState {
                    constant: dk.bias.constant,
                    slope_scale: f32::from_bits(dk.bias.slope_scale_bits),
                    clamp: f32::from_bits(dk.bias.clamp_bits),
                },
            });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader_module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader_module,
                entry_point: Some("fs_main"),
                targets: &color_targets,
                compilation_options: compilation_options.clone(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: canonical_key.topology,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: wgpu::MultisampleState {
                count: canonical_key.multisample.count,
                mask: canonical_key.multisample.mask,
                alpha_to_coverage_enabled: canonical_key.multisample.alpha_to_coverage_enabled,
            },
            multiview_mask: None,
            cache: self.driver_cache(device),
        });

        let id = self.push_render_pipeline(pipeline);
        self.fullscreen_lookup.insert(canonical_key.clone(), id);
        id
    }

    // ── L2 Canonical: Simple Geometry Pipeline (Prepass, Shadow) ──────────

    /// Look up or create a simplified geometry pipeline (prepass or shadow).
    ///
    /// These passes render actual meshes with vertex input but skip complex
    /// material/lighting state. The caller supplies pre-compiled shader module,
    /// pipeline layout, and vertex buffer layouts.
    pub fn get_or_create_simple_geometry(
        &mut self,
        device: &wgpu::Device,
        shader_module: &wgpu::ShaderModule,
        pipeline_layout: &wgpu::PipelineLayout,
        canonical_key: &SimpleGeometryPipelineKey,
        label: &str,
        vertex_buffers: &[wgpu::VertexBufferLayout<'_>],
    ) -> RenderPipelineId {
        #[cfg(not(target_arch = "wasm32"))]
        self.finish_pending(&BackgroundPipelineKey::SimpleGeometry(
            canonical_key.clone(),
        ));
        self.create_or_queue_simple_geometry(
            device,
            shader_module,
            pipeline_layout,
            canonical_key,
            label,
            vertex_buffers,
            false,
        )
        .expect("synchronous pipeline creation did not publish a result")
    }

    /// Request a geometry pipeline without waiting for native background PSO
    /// creation. `None` means this exact request is not ready for drawing.
    #[allow(clippy::too_many_arguments)]
    pub fn request_simple_geometry(
        &mut self,
        device: &wgpu::Device,
        shader_module: &wgpu::ShaderModule,
        pipeline_layout: &wgpu::PipelineLayout,
        canonical_key: &SimpleGeometryPipelineKey,
        label: &str,
        vertex_buffers: &[wgpu::VertexBufferLayout<'_>],
    ) -> Option<RenderPipelineId> {
        if self.compilation_mode == PipelineCompilationMode::Synchronous
            || cfg!(target_arch = "wasm32")
        {
            return Some(self.get_or_create_simple_geometry(
                device,
                shader_module,
                pipeline_layout,
                canonical_key,
                label,
                vertex_buffers,
            ));
        }
        self.create_or_queue_simple_geometry(
            device,
            shader_module,
            pipeline_layout,
            canonical_key,
            label,
            vertex_buffers,
            true,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn create_or_queue_simple_geometry(
        &mut self,
        device: &wgpu::Device,
        shader_module: &wgpu::ShaderModule,
        pipeline_layout: &wgpu::PipelineLayout,
        canonical_key: &SimpleGeometryPipelineKey,
        label: &str,
        vertex_buffers: &[wgpu::VertexBufferLayout<'_>],
        background: bool,
    ) -> Option<RenderPipelineId> {
        if let Some(&id) = self.simple_geometry_lookup.get(canonical_key) {
            return Some(id);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let background_key = BackgroundPipelineKey::SimpleGeometry(canonical_key.clone());
        #[cfg(not(target_arch = "wasm32"))]
        if background && !self.can_queue_background(&background_key) {
            return None;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = background;

        // Rebuild wgpu types from key mirrors
        let color_targets: Vec<Option<wgpu::ColorTargetState>> = canonical_key
            .color_targets
            .iter()
            .map(|ct| {
                Some(wgpu::ColorTargetState {
                    format: ct.format,
                    blend: ct.blend.map(|bk| wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: bk.color.src_factor,
                            dst_factor: bk.color.dst_factor,
                            operation: bk.color.operation,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: bk.alpha.src_factor,
                            dst_factor: bk.alpha.dst_factor,
                            operation: bk.alpha.operation,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::from_bits_truncate(ct.write_mask),
                })
            })
            .collect();

        let dk = &canonical_key.depth_stencil;
        let depth_stencil = Some(wgpu::DepthStencilState {
            format: dk.format,
            depth_write_enabled: dk.depth_write_enabled,
            depth_compare: dk.depth_compare,
            stencil: wgpu::StencilState {
                front: wgpu::StencilFaceState {
                    compare: dk.stencil.front.compare,
                    fail_op: dk.stencil.front.fail_op,
                    depth_fail_op: dk.stencil.front.depth_fail_op,
                    pass_op: dk.stencil.front.pass_op,
                },
                back: wgpu::StencilFaceState {
                    compare: dk.stencil.back.compare,
                    fail_op: dk.stencil.back.fail_op,
                    depth_fail_op: dk.stencil.back.depth_fail_op,
                    pass_op: dk.stencil.back.pass_op,
                },
                read_mask: dk.stencil.read_mask,
                write_mask: dk.stencil.write_mask,
            },
            bias: wgpu::DepthBiasState {
                constant: dk.bias.constant,
                slope_scale: f32::from_bits(dk.bias.slope_scale_bits),
                clamp: f32::from_bits(dk.bias.clamp_bits),
            },
        });

        let descriptor = wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader_module,
                entry_point: Some("vs_main"),
                buffers: vertex_buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader_module,
                entry_point: Some("fs_main"),
                targets: &color_targets,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: canonical_key.topology,
                front_face: canonical_key.front_face,
                cull_mode: canonical_key.cull_mode,
                ..Default::default()
            },
            depth_stencil,
            multisample: wgpu::MultisampleState {
                count: canonical_key.sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: self.driver_cache(device),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if background {
            let prepared = PreparedRenderPipeline::from_descriptor(device, &descriptor);
            self.queue_background(background_key, prepared);
            return None;
        }
        let pipeline = device.create_render_pipeline(&descriptor);
        let id = self.push_render_pipeline(pipeline);
        self.simple_geometry_lookup
            .insert(canonical_key.clone(), id);
        Some(id)
    }

    // ── L2 Canonical: Compute Pipeline ───────────────────────────────────────

    /// Look up or create a compute pipeline.
    pub fn get_or_create_compute(
        &mut self,
        device: &wgpu::Device,
        shader_module: &wgpu::ShaderModule,
        pipeline_layout: &wgpu::PipelineLayout,
        canonical_key: &ComputePipelineKey,
        compilation_options: &wgpu::PipelineCompilationOptions<'_>,
        label: &str,
    ) -> ComputePipelineId {
        if let Some(&id) = self.compute_lookup.get(canonical_key) {
            return id;
        }

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(pipeline_layout),
            module: shader_module,
            entry_point: Some(canonical_key.entry_point),
            compilation_options: compilation_options.clone(),
            cache: self.driver_cache(device),
        });

        let id = self.push_compute_pipeline(pipeline);
        self.compute_lookup.insert(canonical_key.clone(), id);
        id
    }

    // ── Stats ────────────────────────────────────────────────────────────────

    /// Number of cached render pipelines.
    #[must_use]
    pub fn render_pipeline_count(&self) -> usize {
        self.render_pipelines.len()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn fast_pipeline_count(&self) -> usize {
        self.fast_cache.len()
    }

    #[cfg(test)]
    pub(crate) fn fast_pipeline_keys(&self) -> impl Iterator<Item = (FastPipelineKey, bool)> + '_ {
        self.fast_cache.keys().copied()
    }

    /// Number of cached compute pipelines.
    #[must_use]
    pub fn compute_pipeline_count(&self) -> usize {
        self.compute_pipelines.len()
    }

    // ── Internal helpers ─────────────────────────────────────────────────────

    #[cfg(feature = "rdg_bench_support")]
    pub(crate) fn driver_cache_created(&self) -> bool {
        self.driver_cache.is_some()
    }

    fn driver_cache(&mut self, device: &wgpu::Device) -> Option<&wgpu::PipelineCache> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        Some(self.driver_cache.get_or_insert_with(|| {
            // SAFETY: data=None imports no untrusted or foreign cache bytes.
            // WGPU permits sharing this handle across pipeline creation calls.
            unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("Myth In-Memory Pipeline Cache"),
                    data: None,
                    fallback: true,
                })
            }
        }))
    }

    fn push_render_pipeline(&mut self, pipeline: wgpu::RenderPipeline) -> RenderPipelineId {
        let id = RenderPipelineId(self.render_pipelines.len() as u32);
        self.render_pipelines.push(pipeline);
        self.render_layouts.push(None);
        id
    }

    fn push_compute_pipeline(&mut self, pipeline: wgpu::ComputePipeline) -> ComputePipelineId {
        let id = ComputePipelineId(self.compute_pipelines.len() as u32);
        self.compute_pipelines.push(pipeline);
        self.compute_layouts.push(None);
        id
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PipelineCache {
    fn drop(&mut self) {
        // Jobs retain only this generation token, never the cache or its
        // renderer. Cancel queued work before dropping the private receivers.
        self.background_generation.fetch_add(1, Ordering::AcqRel);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod background_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod driver_cache_tests;
