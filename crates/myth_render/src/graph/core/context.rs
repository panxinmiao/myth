use crate::core::ResourceManager;
use crate::core::WgpuContext;
use crate::core::binding::{
    BindGroupKey, GlobalBindGroupCache, PreparedBindGroupId, PreparedBindGroupStore,
};
use crate::core::gpu::{
    BufferUploadContext, CommonSampler, GlobalStateResolver, MipmapGenerator,
    MipmapRequestResolver, PhysicalImageGenerationKey, SamplerRegistry, SystemTextures, Tracked,
};
use crate::graph::asset_frame::{GeometryFrameResolver, ObjectInterfaceResolver};
use crate::graph::frame::{DrawPlanStore, PreparedDrawStore, PreparedSourceId, RenderLists};
use crate::graph::material_plan::MaterialPlanResolver;
use crate::graph::scene_pipeline_coordinator::{
    coordinate_scene_pipelines, finalize_live_draw_plans, gather_live_pipeline_recipes,
};
use crate::graph::scene_pipeline_prepare::{
    PrepassPipelineL1Key, ScenePipelinePrepareStore, SceneRecipeOrdinal, ShadowPipelineLayoutId,
};
use crate::graph::{ExtractedScene, RenderState};
use crate::pipeline::ComputePipelineId;
use crate::pipeline::RenderPipelineId;
use crate::pipeline::{PipelineCache, ShaderManager};
use myth_assets::AssetServer;
use myth_scene::RenderCamera;
use smallvec::SmallVec;
use wgpu::{Device, TextureView};

#[cfg(debug_assertions)]
use super::access_validation::LogicalResourceAccessValidator;
use super::allocator::{SubViewKey, TransientPool};
#[cfg(feature = "3dgs")]
use super::gaussian::GaussianFrameResolver;
#[cfg(feature = "3dgs")]
use super::graph::{FrameOwnerId, FrameOwnerResolver};
use super::graph::{
    MipmapEncodeCoordinator, PersistentBufferCommitGroupId, PersistentBufferCommitTracker,
    PersistentBufferUploadPreparer, PersistentBufferWriteCoverage,
};
use super::persistent::HistoryRegistry;
use super::persistent_buffer::PersistentBufferResolver;
use super::queue_write::RdgQueueWrites;
use super::scene_submission::{
    SceneSubmissionPlanId, SceneSubmissionResolver, SceneSubmissionStore,
};
#[cfg(debug_assertions)]
use super::types::ErasedResourceNodeId;
use super::types::{
    BufferNodeId, GraphAttemptId, GraphResourceType, RenderTargetOps, ResourceNodeId,
    ResourceRecord, TextureNodeId,
};
use super::{AssetTextureImportId, AssetTextureResolver, SceneBufferResolver};
#[cfg(feature = "rdg_bench_support")]
use super::{RdgDetailPhase, RdgDiagnosticsRecorder};

// ─── Legacy/template pre-RDG compatibility context ─────────────────────────

/// Compatibility context for template/custom code that explicitly prepares a
/// pipeline before graph compilation.
///
/// Built-in runtime Features do not use this path: they return lightweight
/// snapshots during graph construction and perform physical work through
/// [`PrepareContext`] only after DPE. Calling a `*_with_extract` template API
/// intentionally opts out of that demand-driven boundary. The context remains
/// available for source compatibility and provides full access to:
///
/// - Create / cache `wgpu::BindGroupLayout`s
/// - Compile pipelines via [`PipelineCache`]
/// - Upload non-transient GPU data (uniform buffers, noise textures, etc.)
///
/// New code should prefer logical graph inputs plus deferred prepare.
pub struct ExtractContext<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub pipeline_cache: &'a mut PipelineCache,
    pub shader_manager: &'a mut ShaderManager,
    // pub sampler_registry: &'a mut SamplerRegistry,
    pub resource_manager: &'a mut ResourceManager,
    pub wgpu_ctx: &'a WgpuContext,
    pub render_lists: &'a mut RenderLists,
    pub extracted_scene: &'a ExtractedScene,
    pub render_state: &'a RenderState,
    pub assets: &'a AssetServer,
    pub render_camera: &'a RenderCamera,
}

// ─── Prepare Context (Post-Compile Deferred Preparation) ─────────────────────

/// Narrow scene-draw capability available only after DPE.
///
/// The source lists and extracted items are immutable products of the central
/// cull path. The mutable store owns only graph-attempt draw commands and their
/// exact physical-resource clones. Keeping this partition separate avoids
/// exposing the monolithic ResourceManager to a live Feature node.
pub(crate) struct SceneDrawPrepareContext<'a> {
    pub(crate) render_lists: &'a RenderLists,
    pub(crate) extracted_scene: &'a ExtractedScene,
    pub(crate) prepared_draws: &'a PreparedDrawStore,
    pub(crate) geometry_frames: GeometryFrameResolver<'a>,
    pub(crate) material_frames: MaterialPlanResolver<'a>,
    pub(crate) object_interfaces: ObjectInterfaceResolver<'a>,
    pub(crate) depth_format: wgpu::TextureFormat,
    pub(crate) pipeline_settings_version: u64,
    pub(crate) scene_submissions: &'a mut SceneSubmissionStore,
    scene_pipeline_prepare: &'a mut ScenePipelinePrepareStore,
    #[cfg(feature = "rdg_bench_support")]
    rdg_diagnostics: &'a RdgDiagnosticsRecorder,
}

impl<'a> SceneDrawPrepareContext<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        render_lists: &'a RenderLists,
        extracted_scene: &'a ExtractedScene,
        prepared_draws: &'a PreparedDrawStore,
        geometry_frames: GeometryFrameResolver<'a>,
        material_frames: MaterialPlanResolver<'a>,
        object_interfaces: ObjectInterfaceResolver<'a>,
        depth_format: wgpu::TextureFormat,
        pipeline_settings_version: u64,
        scene_submissions: &'a mut SceneSubmissionStore,
        scene_pipeline_prepare: &'a mut ScenePipelinePrepareStore,
        #[cfg(feature = "rdg_bench_support")] rdg_diagnostics: &'a RdgDiagnosticsRecorder,
    ) -> Self {
        Self {
            render_lists,
            extracted_scene,
            prepared_draws,
            geometry_frames,
            material_frames,
            object_interfaces,
            depth_format,
            pipeline_settings_version,
            scene_submissions,
            scene_pipeline_prepare,
            #[cfg(feature = "rdg_bench_support")]
            rdg_diagnostics,
        }
    }

    /// Register one exact Prepass recipe without exposing the Direct backend
    /// plan identity or command store to the Feature.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_prepass_recipe(
        &mut self,
        submission: SceneSubmissionPlanId,
        intent_index: usize,
        prepared_source: PreparedSourceId,
        key: PrepassPipelineL1Key,
        cached: Option<RenderPipelineId>,
        material_index: u32,
        distance_sq: f32,
    ) {
        assert!(
            self.scene_submissions.is_live(submission),
            "dead scene submission cannot gather a Prepass recipe"
        );
        let draw_plan = self
            .scene_submissions
            .cpu_direct_plan(submission)
            .expect("Prepass recipe requires a CpuDirect cohort");
        self.scene_pipeline_prepare.push_prepass_compact(
            draw_plan,
            SceneRecipeOrdinal::new(draw_plan.index(), intent_index),
            prepared_source,
            key,
            cached,
            material_index,
            distance_sq,
        );
    }

    /// Retain one physical Shadow Group 0 layout exactly once for this
    /// attempt. Later Shadow recipes carry only the returned Copy ID.
    pub(crate) fn intern_shadow_pipeline_layout(
        &mut self,
        layout: &Tracked<wgpu::BindGroupLayout>,
    ) -> ShadowPipelineLayoutId {
        self.scene_pipeline_prepare.intern_shadow_layout(layout)
    }

    /// Whether this live semantic submission contains a CpuDirect cohort and
    /// therefore still needs the per-source recipe gather. A pure
    /// GPU-indirect plan is finalized by its typed coordinator after the
    /// common prepare barrier; Hybrid plans intentionally participate in both.
    #[inline]
    #[must_use]
    pub(crate) fn submission_is_cpu_direct(&self, submission: SceneSubmissionPlanId) -> bool {
        self.scene_submissions.cpu_direct_plan(submission).is_some()
    }

    /// Resolve the one live Shadow Group 0 layout registered by the deferred
    /// VP producer. GPU-indirect Shadow pipeline finalization uses this exact
    /// physical ABI after all pass prepare callbacks have completed.
    #[must_use]
    pub(crate) fn registered_shadow_pipeline_layout(
        &self,
    ) -> Option<&Tracked<wgpu::BindGroupLayout>> {
        let id = self.scene_pipeline_prepare.registered_shadow_layout()?;
        Some(self.scene_pipeline_prepare.shadow_layout(id))
    }

    /// Publish only coordinator-accepted Prepass results into Feature-owned
    /// cross-frame L1 state.
    pub(crate) fn publish_prepass_pipeline_l1(
        &self,
        cache: &mut rustc_hash::FxHashMap<PrepassPipelineL1Key, RenderPipelineId>,
    ) {
        cache.extend(self.scene_pipeline_prepare.prepass_publications());
    }

    /// Close the serial Gather -> Plan -> Coordinate transaction for every
    /// DPE-live CPU-direct plan. Pass nodes have already contributed their
    /// Feature-owned recipes; this is the sole physical pipeline-cache writer
    /// for the transaction.
    #[allow(clippy::too_many_arguments)]
    fn coordinate_pipeline_recipes(
        &mut self,
        draw_plans: &DrawPlanStore,
        gpu_world: Option<&crate::core::gpu::GpuGlobalState>,
        wgpu_ctx: &WgpuContext,
        system_textures: &SystemTextures,
        pipeline_cache: &mut PipelineCache,
        shader_manager: &mut ShaderManager,
        camera: &RenderCamera,
    ) {
        {
            #[cfg(feature = "rdg_bench_support")]
            let _timing = self
                .rdg_diagnostics
                .detail_timer(RdgDetailPhase::PipelineGather);
            gather_live_pipeline_recipes(
                self.scene_pipeline_prepare,
                self.scene_submissions.forward_opaque_depth,
                draw_plans,
                self.prepared_draws,
                self.geometry_frames,
                self.material_frames,
                self.object_interfaces,
                self.render_lists,
                self.extracted_scene,
                gpu_world,
                wgpu_ctx,
                shader_manager,
                camera,
            );
        }
        {
            #[cfg(feature = "rdg_bench_support")]
            let _timing = self
                .rdg_diagnostics
                .detail_timer(RdgDetailPhase::PipelineCoordinate);
            coordinate_scene_pipelines(
                self.scene_pipeline_prepare,
                draw_plans.plan_count(),
                self.prepared_draws,
                self.geometry_frames,
                self.material_frames,
                self.object_interfaces,
                self.render_lists,
                self.extracted_scene,
                gpu_world,
                wgpu_ctx,
                system_textures,
                pipeline_cache,
                shader_manager,
                camera,
            );
        }
    }

    /// Freeze contiguous immutable Direct streams after every Feature has
    /// accepted coordinator results into its cross-frame L1 state.
    fn finalize_direct_streams(&self, draw_plans: &mut DrawPlanStore) {
        finalize_live_draw_plans(
            self.scene_pipeline_prepare,
            draw_plans,
            self.geometry_frames,
        );
    }
}

/// Context available during the RDG **prepare** phase.
///
/// After the render graph has been compiled and transient resources allocated,
/// each live pass's [`crate::graph::core::PassNode::prepare`] receives this
/// context. This is the
/// first phase in which feature-specific heavy work is allowed: lazy pipeline
/// creation, persistent buffer upload, and bind-group assembly all happen here
/// so dead-pass elimination can suppress them completely.
///
/// Topology, resource descriptors, and dependency edges must already be final;
/// prepare may materialize an approved plan but must never mutate the graph.
/// Passes build bind groups through
/// [`PrepareContext::build_bind_group`], which centralizes cache-key
/// construction and safe logical-size truncation for RDG buffers.
pub struct PrepareContext<'a> {
    /// Transient resource view resolver.
    pub views: ViewResolver<'a>,
    /// GPU device for creating bind groups and sub-views.
    pub device: &'a wgpu::Device,
    /// Owner-thread raw CPU-to-GPU writes for unmanaged physical resources.
    /// Use [`Self::write_buffer`] for RDG-managed buffers. Submission remains
    /// Composer-owned.
    pub queue_writes: RdgQueueWrites<'a>,
    /// Pass whose `prepare` / `finalize_prepare` callback is currently active.
    /// Logical uploads require this pass to be the destination's producer.
    pub(crate) current_pass_index: Option<usize>,
    /// Cached pipelines and their tracked bind-group layouts. Mutable only so
    /// surviving passes can lazily compile missing variants.
    pub pipeline_cache: &'a mut PipelineCache,
    /// Shader-module cache used by lazy pipeline preparation.
    pub shader_manager: &'a mut ShaderManager,
    /// CPU asset storage used by live nodes that defer GPU materialization of
    /// an already-resolved logical asset until after DPE.
    pub assets: &'a AssetServer,
    pub(crate) frame_assets: crate::graph::asset_frame::RenderAssetSource<'a>,
    /// Narrow persistent upload/source-resolution capability. This does not
    /// expose the monolithic ResourceManager to pass preparation.
    pub uploads: BufferUploadContext<'a>,
    /// Immutable culled scene inputs plus the backend-neutral submission writer.
    /// Only live draw Features use this capability.
    pub(crate) scene_draws: SceneDrawPrepareContext<'a>,
    /// Shared mipmap encoder state. Live producers pre-warm their required
    /// format pipeline here so execute remains command-recording only.
    pub mipmap_generator: &'a mut MipmapGenerator,
    /// Frame-owned physical mipmap attempts addressed by Copy batch IDs.
    pub(crate) mipmap_requests: MipmapRequestResolver<'a>,
    /// Exact-version Gaussian CPU assets owned by GraphStorage for this
    /// attempt. Available only to live Gaussian preparation.
    #[cfg(feature = "3dgs")]
    pub(crate) gaussian_frames: GaussianFrameResolver<'a>,
    /// Drop-aware graph-attempt owners addressed by Copy IDs. Prepare-time
    /// access uses the same attempt/index/type validation as execute.
    #[cfg(feature = "3dgs")]
    pub(crate) frame_owners: FrameOwnerResolver<'a>,
    /// Immutable lookup capability for scene-level global binding state.
    /// Snapshots carry only a lightweight key; live feature nodes resolve the
    /// physical layout and WGSL interface through this capability on L1 miss.
    pub global_states: GlobalStateResolver<'a>,
    /// Shared sampler registry (persistent, immutable during prepare).
    pub sampler_registry: &'a SamplerRegistry,
    /// System fallback textures and Group 3 bind-group infrastructure.
    pub system_textures: &'a SystemTextures,
    /// Mutable cross-frame reuse layer. Kept private so pass code cannot clear
    /// or mutate the cache outside the prepared-bind-group builder contract.
    pub(crate) global_bind_group_cache: &'a mut GlobalBindGroupCache,
    /// Drop-aware ownership for the exact bind groups used by this graph
    /// attempt. Nodes receive only generational IDs into this store.
    pub(crate) prepared_bind_groups: &'a mut PreparedBindGroupStore,
    /// Narrow writer for the unique packed upload owned by each live
    /// persistent-Buffer transaction.
    pub(crate) persistent_buffer_uploads: PersistentBufferUploadPreparer<'a>,
}

impl PrepareContext<'_> {
    /// Stages CPU data into one version-0 logical RDG buffer node.
    ///
    /// Validation uses the logical [`super::types::BufferDesc`], never the
    /// pooled physical allocation. This prevents a usage-superset backing or
    /// its power-of-two padding from granting undeclared `COPY_DST` capability
    /// or address space. Explicit `mutate` / `replace` versions are rejected
    /// because all prepare copies execute before the pass timeline and cannot
    /// express version-relative ordering.
    ///
    /// Empty `data` is a no-op.
    ///
    /// # Panics
    ///
    /// For a non-empty write, panics if called outside a pass's `prepare` or
    /// `finalize_prepare`, if `id` is stale, foreign, not declared by the
    /// preparing pass in debug builds, or if that pass is not the resource's
    /// producer. Also panics when `id` has a non-zero SSA version, lacks
    /// logical `COPY_DST`, has an unaligned offset or
    /// payload size, or exceeds the logical buffer size.
    #[inline]
    #[track_caller]
    pub fn write_buffer(&self, id: BufferNodeId, offset: wgpu::BufferAddress, data: &[u8]) {
        if data.is_empty() {
            return;
        }

        let size = wgpu::BufferAddress::try_from(data.len())
            .expect("RDG logical buffer-write payload exceeds the addressable GPU range");
        let resource = logical_buffer_upload_resource(&self.views, id);
        validate_logical_buffer_copy(resource, self.current_pass_index, offset, size);
        self.queue_writes
            .write_unmanaged_buffer(self.views.get_buffer(id), offset, data);
    }

    /// Fills attempt-owned staging memory for one version-0 logical RDG buffer
    /// node without allowing the write-only view to escape the owner thread.
    ///
    /// Logical producer identity, usage, range, and SSA-version validation
    /// occurs before physical resolution. A missing active producer pass or
    /// invalid logical/physical usage, alignment, range, or SSA version returns
    /// `None`, matching [`wgpu::Queue::write_buffer_with`]. Stale, foreign, or
    /// wrong-class IDs still panic; undeclared pass access panics in debug
    /// builds.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn with_buffer_write<R, F>(
        &self,
        id: BufferNodeId,
        offset: wgpu::BufferAddress,
        size: wgpu::BufferSize,
        fill: F,
    ) -> Option<R>
    where
        F: for<'staging> FnOnce(wgpu::WriteOnly<'staging, [u8]>) -> R,
    {
        let resource = logical_buffer_upload_resource(&self.views, id);
        if !logical_buffer_copy_is_valid(resource, self.current_pass_index, offset, size.get()) {
            return None;
        }

        self.queue_writes
            .with_unmanaged_buffer_write(self.views.get_buffer(id), offset, size, fill)
    }

    #[cfg(feature = "3dgs")]
    #[must_use]
    pub(crate) fn resolve_owned_shared_state<T>(&self, id: FrameOwnerId<T>) -> &T
    where
        T: std::any::Any + Send + Sync,
    {
        self.frame_owners.resolve(id)
    }

    /// Create and fill the exact graph-attempt staging Buffer for one atomic
    /// persistent-Buffer commit group.
    ///
    /// The commit-group ID remains the only handle carried into execute.
    pub(crate) fn stage_persistent_buffer_upload(
        &mut self,
        group: PersistentBufferCommitGroupId,
        buffer: wgpu::Buffer,
        coverage: PersistentBufferWriteCoverage,
    ) {
        self.persistent_buffer_uploads
            .stage_buffer(group, buffer, coverage);
    }

    /// Run the single-threaded M6 coordinator after all live pass nodes have
    /// gathered recipes. Keeping this inside the existing context preserves
    /// the exact attempt capabilities across both prepare barriers.
    pub(crate) fn coordinate_scene_draws(
        &mut self,
        draw_plans: &DrawPlanStore,
        global_state_key: Option<crate::core::gpu::GlobalStateKey>,
        wgpu_ctx: &WgpuContext,
        camera: &RenderCamera,
    ) {
        let gpu_world = global_state_key.and_then(|key| self.global_states.get(key));
        self.scene_draws.coordinate_pipeline_recipes(
            draw_plans,
            gpu_world,
            wgpu_ctx,
            self.system_textures,
            self.pipeline_cache,
            self.shader_manager,
            camera,
        );
    }

    pub(crate) fn finalize_scene_draws(&self, draw_plans: &mut DrawPlanStore) {
        self.scene_draws.finalize_direct_streams(draw_plans);
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ClusteredScreenBindings {
    pub light_metadata: Option<BufferNodeId>,
    pub lights: Option<BufferNodeId>,
    pub params: Option<BufferNodeId>,
    pub records: Option<BufferNodeId>,
    pub light_indices: Option<BufferNodeId>,
    pub atmosphere_transmittance: Option<TextureNodeId>,
    pub atmosphere_bake_params: Option<BufferNodeId>,
}

impl ClusteredScreenBindings {
    #[must_use]
    pub fn is_complete(self) -> bool {
        matches!(
            (self.params, self.records, self.light_indices),
            (Some(_), Some(_), Some(_))
        )
    }
}

pub struct ViewResolver<'a> {
    pub(crate) resource_attempt: GraphAttemptId,
    pub(crate) resources: &'a [ResourceRecord],
    pub(crate) pool: &'a mut TransientPool,
    #[cfg(debug_assertions)]
    pub(crate) logical_access_validation: &'a LogicalResourceAccessValidator,
    pub persistent_resources: &'a HistoryRegistry,
    pub(crate) persistent_buffers: PersistentBufferResolver<'a>,
    pub(crate) asset_textures: AssetTextureResolver<'a>,
    pub(crate) scene_buffers: SceneBufferResolver<'a>,
}

#[inline]
fn common_sampler_resource_id(sampler: CommonSampler) -> u64 {
    0x434f_4d4d_4f4e_0000 | sampler as u64
}

/// Explicit binding wrapper for raw buffers that are not RDG-managed.
///
/// Callers must provide a stable `resource_id` for cache-key construction.
/// Use this path sparingly: `BufferNodeId` remains the preferred API because
/// it applies logical-size truncation automatically for pooled transient
/// buffers.
#[derive(Clone, Copy)]
pub struct RawBufferBinding<'a> {
    buffer: &'a wgpu::Buffer,
    resource_id: u64,
    size: Option<wgpu::BufferSize>,
}

impl<'a> RawBufferBinding<'a> {
    #[must_use]
    pub fn new(buffer: &'a wgpu::Buffer, resource_id: u64, size: Option<wgpu::BufferSize>) -> Self {
        Self {
            buffer,
            resource_id,
            size,
        }
    }

    #[must_use]
    pub fn whole(buffer: &'a wgpu::Buffer, resource_id: u64) -> Self {
        Self::new(buffer, resource_id, None)
    }
}

/// Explicit binding wrapper for raw texture views that are not stored as
/// `Tracked<wgpu::TextureView>`.
#[derive(Clone, Copy)]
pub struct RawTextureViewBinding<'a> {
    view: &'a wgpu::TextureView,
    resource_id: u64,
}

impl<'a> RawTextureViewBinding<'a> {
    #[must_use]
    pub const fn new(view: &'a wgpu::TextureView, resource_id: u64) -> Self {
        Self { view, resource_id }
    }
}

/// Explicit binding wrapper for raw samplers that do not come from the
/// shared sampler registry.
#[derive(Clone, Copy)]
pub struct RawSamplerBinding<'a> {
    sampler: &'a wgpu::Sampler,
    resource_id: u64,
}

impl<'a> RawSamplerBinding<'a> {
    #[must_use]
    pub const fn new(sampler: &'a wgpu::Sampler, resource_id: u64) -> Self {
        Self {
            sampler,
            resource_id,
        }
    }
}

/// Unified binding descriptor used by [`BindGroupBuilder`] to hide the
/// differences between RDG-managed and raw WGPU resources.
///
/// `Tracked*` and `Raw*` variants do not carry logical RDG provenance. Debug
/// validation therefore scopes groups containing their buffer/view variants to
/// the pass that built them. Logical RDG buffers must use [`GraphBinding::Buffer`]
/// or [`BindGroupBuilder::bind_buffer_range`]; custom RDG texture views must use
/// [`BindGroupBuilder::bind_graph_texture_view`] or
/// [`BindGroupBuilder::bind_graph_texture_view_with_id`] so their SSA provenance
/// remains explicit and safe to share across passes.
#[derive(Clone, Copy)]
pub enum GraphBinding<'a> {
    Buffer(BufferNodeId),
    Texture(TextureNodeId),
    TrackedBuffer(&'a Tracked<wgpu::Buffer>),
    TrackedTextureView(&'a Tracked<wgpu::TextureView>),
    TrackedSampler(&'a Tracked<wgpu::Sampler>),
    RawBuffer(RawBufferBinding<'a>),
    RawTextureView(RawTextureViewBinding<'a>),
    Sampler(RawSamplerBinding<'a>),
    CommonSampler(CommonSampler),
}

/// Fluent bind-group builder for live RDG prepare.
///
/// The critical safety property lives in [`Self::bind_buffer`]: binding a
/// `BufferNodeId` always resolves through an internal logical binding path that
/// truncates the physical pooled allocation to the resource's logical size.
/// This prevents shaders from reading stale bytes past the logical end of a
/// transient power-of-two buffer allocation.
pub struct BindGroupBuilder<'ctx, 'frame> {
    views: &'ctx ViewResolver<'frame>,
    cache: &'ctx mut GlobalBindGroupCache,
    prepared: &'ctx mut PreparedBindGroupStore,
    device: &'ctx wgpu::Device,
    sampler_registry: &'ctx SamplerRegistry,
    layout: &'ctx wgpu::BindGroupLayout,
    label: Option<&'static str>,
    key: BindGroupKey,
    entries: SmallVec<[wgpu::BindGroupEntry<'ctx>; 8]>,
    #[cfg(debug_assertions)]
    logical_dependencies: SmallVec<[ErasedResourceNodeId; 8]>,
    #[cfg(debug_assertions)]
    has_opaque_resource_origin: bool,
}

#[inline]
fn push_buffer_binding_identity(
    key: &mut BindGroupKey,
    binding: u32,
    resource_id: u64,
    offset: u64,
    size: Option<wgpu::BufferSize>,
) {
    key.push_buffer_entry(
        binding,
        resource_id,
        offset,
        size.map(wgpu::BufferSize::get),
    );
}

struct KeyedBufferBinding<'a> {
    resource_id: u64,
    binding: wgpu::BufferBinding<'a>,
}

impl<'a> KeyedBufferBinding<'a> {
    #[inline]
    fn push_key_entry(&self, key: &mut BindGroupKey, binding: u32) {
        push_buffer_binding_identity(
            key,
            binding,
            self.resource_id,
            self.binding.offset,
            self.binding.size,
        );
    }

    #[inline]
    fn into_resource(self) -> wgpu::BindingResource<'a> {
        wgpu::BindingResource::Buffer(self.binding)
    }
}

fn keyed_screen_buffer_binding<'a>(
    views: &'a ViewResolver<'_>,
    graph_buffer: Option<BufferNodeId>,
    fallback: &'a Tracked<wgpu::Buffer>,
) -> KeyedBufferBinding<'a> {
    graph_buffer.map_or_else(
        || KeyedBufferBinding {
            resource_id: fallback.id(),
            binding: wgpu::BufferBinding {
                buffer: fallback,
                offset: 0,
                size: None,
            },
        },
        |id| KeyedBufferBinding {
            resource_id: views.get_physical_buffer_uid(id),
            binding: views.get_buffer_binding(id),
        },
    )
}

impl<'ctx, 'frame> BindGroupBuilder<'ctx, 'frame> {
    fn new(
        views: &'ctx ViewResolver<'frame>,
        cache: &'ctx mut GlobalBindGroupCache,
        prepared: &'ctx mut PreparedBindGroupStore,
        device: &'ctx wgpu::Device,
        sampler_registry: &'ctx SamplerRegistry,
        layout: &'ctx Tracked<wgpu::BindGroupLayout>,
        label: Option<&'static str>,
    ) -> Self {
        Self {
            views,
            cache,
            prepared,
            device,
            sampler_registry,
            layout,
            label,
            key: BindGroupKey::new(layout.id()),
            entries: SmallVec::new(),
            #[cfg(debug_assertions)]
            logical_dependencies: SmallVec::new(),
            #[cfg(debug_assertions)]
            has_opaque_resource_origin: false,
        }
    }

    #[cfg(debug_assertions)]
    #[inline]
    fn record_logical_dependency(&mut self, id: ErasedResourceNodeId) {
        if !self.logical_dependencies.contains(&id) {
            self.logical_dependencies.push(id);
        }
    }

    #[cfg(debug_assertions)]
    #[inline]
    fn with_opaque_resource_origin(mut self) -> Self {
        self.has_opaque_resource_origin = true;
        self
    }

    #[cfg(not(debug_assertions))]
    #[inline]
    fn with_opaque_resource_origin(self) -> Self {
        self
    }

    fn push_entry(
        mut self,
        binding: u32,
        resource_id: u64,
        resource: wgpu::BindingResource<'ctx>,
    ) -> Self {
        self.key.push_resource_entry(binding, resource_id);
        self.entries
            .push(wgpu::BindGroupEntry { binding, resource });
        self
    }

    #[must_use]
    pub fn bind_graph_binding(self, binding: u32, resource: GraphBinding<'ctx>) -> Self {
        match resource {
            GraphBinding::Buffer(id) => self.bind_buffer(binding, id),
            GraphBinding::Texture(id) => self.bind_texture(binding, id),
            GraphBinding::TrackedBuffer(buffer) => self.bind_tracked_buffer(binding, buffer),
            GraphBinding::TrackedTextureView(view) => self.bind_tracked_texture_view(binding, view),
            GraphBinding::TrackedSampler(sampler) => self.bind_tracked_sampler(binding, sampler),
            GraphBinding::RawBuffer(buffer) => self.bind_raw_buffer(binding, buffer),
            GraphBinding::RawTextureView(view) => self.bind_raw_texture_view(binding, view),
            GraphBinding::Sampler(sampler) => self.bind_raw_sampler(binding, sampler),
            GraphBinding::CommonSampler(sampler) => self.bind_common_sampler(binding, sampler),
        }
    }

    #[must_use]
    pub fn bind_resource<R>(self, binding: u32, resource: R) -> Self
    where
        R: BindableResource<'ctx, 'frame>,
    {
        resource.add_to_builder(binding, self)
    }

    /// Binds an RDG buffer with automatic logical-size truncation.
    #[must_use]
    pub fn bind_buffer(mut self, binding: u32, id: BufferNodeId) -> Self {
        #[cfg(debug_assertions)]
        self.record_logical_dependency(id.erase());
        let views = self.views;
        let resource_id = views.get_physical_buffer_uid(id);
        let buffer_binding = views.get_buffer_binding(id);
        let size = buffer_binding.size;
        let resource = wgpu::BindingResource::Buffer(buffer_binding);
        push_buffer_binding_identity(&mut self.key, binding, resource_id, 0, size);
        self.entries
            .push(wgpu::BindGroupEntry { binding, resource });
        self
    }

    /// Binds a logical RDG buffer range.
    ///
    /// This is primarily used by dynamic uniform bindings: the bind group
    /// describes one element while `set_bind_group` supplies the aligned
    /// per-dispatch offset. Range metadata participates in the cache key, so
    /// two bindings of the same physical allocation cannot alias incorrectly.
    #[must_use]
    pub fn bind_buffer_range(
        mut self,
        binding: u32,
        id: BufferNodeId,
        offset: u64,
        size: wgpu::BufferSize,
    ) -> Self {
        #[cfg(debug_assertions)]
        self.record_logical_dependency(id.erase());
        let views = self.views;
        #[cfg(debug_assertions)]
        views.logical_access_validation.validate(id.erase());
        let (_, resource) = resolve_buffer_resource(views.resources, views.resource_attempt, id);
        let end = offset
            .checked_add(size.get())
            .expect("RDG buffer binding range overflow");
        assert!(
            end <= resource.buffer_desc().logical_size,
            "RDG buffer binding range exceeds logical resource size"
        );

        push_buffer_binding_identity(
            &mut self.key,
            binding,
            views.get_physical_buffer_uid(id),
            offset,
            Some(size),
        );
        self.entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: views.get_buffer(id),
                offset,
                size: Some(size),
            }),
        });
        self
    }

    #[must_use]
    pub fn bind_texture(self, binding: u32, id: TextureNodeId) -> Self {
        #[cfg(debug_assertions)]
        let mut this = self;
        #[cfg(not(debug_assertions))]
        let this = self;
        #[cfg(debug_assertions)]
        this.record_logical_dependency(id.erase());
        let views = this.views;
        let view = views.get_texture_view(id);
        this.push_entry(binding, view.id(), wgpu::BindingResource::TextureView(view))
    }

    /// Binds a custom view derived from an RDG texture while preserving the
    /// exact logical SSA dependency for cross-phase validation.
    ///
    /// Use this instead of [`Self::bind_tracked_texture_view`] for mip, layer,
    /// dimension, or usage-specific views created from `PrepareContext::views`.
    #[must_use]
    #[inline]
    pub fn bind_graph_texture_view(
        mut self,
        binding: u32,
        id: TextureNodeId,
        view: &'ctx Tracked<wgpu::TextureView>,
    ) -> Self {
        #[cfg(debug_assertions)]
        self.record_logical_dependency(id.erase());
        #[cfg(not(debug_assertions))]
        let _ = id;
        self.key.push_resource_entry(binding, view.id());
        self.entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        });
        self
    }

    /// Binds a tracked buffer without logical RDG provenance.
    ///
    /// Debug validation owner-scopes groups using this path. Buffers obtained
    /// from an RDG [`BufferNodeId`] must use [`Self::bind_buffer`] or
    /// [`Self::bind_buffer_range`] so their logical origin and logical bounds
    /// are preserved.
    #[must_use]
    pub fn bind_tracked_buffer_with_size(
        mut self,
        binding: u32,
        buffer: &'ctx Tracked<wgpu::Buffer>,
        size: Option<wgpu::BufferSize>,
    ) -> Self {
        #[cfg(debug_assertions)]
        {
            self.has_opaque_resource_origin = true;
        }
        push_buffer_binding_identity(&mut self.key, binding, buffer.id(), 0, size);
        self.entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size,
            }),
        });
        self
    }

    #[must_use]
    pub fn bind_tracked_buffer(self, binding: u32, buffer: &'ctx Tracked<wgpu::Buffer>) -> Self {
        self.bind_tracked_buffer_with_size(binding, buffer, None)
    }

    /// Binds a tracked texture view without logical RDG provenance.
    ///
    /// Debug validation owner-scopes groups using this path. Views derived from
    /// an RDG [`TextureNodeId`] must use
    /// [`Self::bind_graph_texture_view`] so prepared-bind-group provenance is
    /// not erased.
    #[must_use]
    pub fn bind_tracked_texture_view(
        self,
        binding: u32,
        view: &'ctx Tracked<wgpu::TextureView>,
    ) -> Self {
        self.with_opaque_resource_origin().push_entry(
            binding,
            view.id(),
            wgpu::BindingResource::TextureView(view),
        )
    }

    #[must_use]
    pub fn bind_tracked_sampler(self, binding: u32, sampler: &'ctx Tracked<wgpu::Sampler>) -> Self {
        self.push_entry(
            binding,
            sampler.id(),
            wgpu::BindingResource::Sampler(sampler),
        )
    }

    /// Binds a raw buffer without logical RDG provenance.
    ///
    /// Debug validation owner-scopes groups using this path. Buffers obtained
    /// from an RDG [`BufferNodeId`] must use [`Self::bind_buffer`] or
    /// [`Self::bind_buffer_range`] so their logical origin and logical bounds
    /// are preserved.
    #[must_use]
    pub fn bind_raw_buffer(mut self, binding: u32, raw: RawBufferBinding<'ctx>) -> Self {
        #[cfg(debug_assertions)]
        {
            self.has_opaque_resource_origin = true;
        }
        push_buffer_binding_identity(&mut self.key, binding, raw.resource_id, 0, raw.size);
        self.entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: raw.buffer,
                offset: 0,
                size: raw.size,
            }),
        });
        self
    }

    /// Binds a raw texture view without logical RDG provenance.
    ///
    /// Debug validation owner-scopes groups using this path. Raw views derived
    /// from an RDG [`TextureNodeId`] must use
    /// [`Self::bind_graph_texture_view_with_id`] so their logical origin is
    /// preserved.
    #[must_use]
    pub fn bind_raw_texture_view(self, binding: u32, raw: RawTextureViewBinding<'ctx>) -> Self {
        self.with_opaque_resource_origin().push_entry(
            binding,
            raw.resource_id,
            wgpu::BindingResource::TextureView(raw.view),
        )
    }

    /// Binds a raw texture view with explicit cache identity but no logical RDG
    /// provenance.
    ///
    /// Debug validation owner-scopes groups using this path. Views derived from
    /// an RDG [`TextureNodeId`] must use
    /// [`Self::bind_graph_texture_view_with_id`] instead.
    #[must_use]
    pub fn bind_texture_view_with_id(
        self,
        binding: u32,
        view: &'ctx wgpu::TextureView,
        resource_id: u64,
    ) -> Self {
        self.bind_raw_texture_view(binding, RawTextureViewBinding::new(view, resource_id))
    }

    /// Binds a custom raw view derived from an RDG texture while preserving
    /// the exact logical SSA dependency for cross-phase validation.
    #[must_use]
    #[inline]
    pub fn bind_graph_texture_view_with_id(
        mut self,
        binding: u32,
        id: TextureNodeId,
        view: &'ctx wgpu::TextureView,
        resource_id: u64,
    ) -> Self {
        #[cfg(debug_assertions)]
        self.record_logical_dependency(id.erase());
        #[cfg(not(debug_assertions))]
        let _ = id;
        self.key.push_resource_entry(binding, resource_id);
        self.entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        });
        self
    }

    #[must_use]
    pub fn bind_raw_sampler(self, binding: u32, raw: RawSamplerBinding<'ctx>) -> Self {
        self.push_entry(
            binding,
            raw.resource_id,
            wgpu::BindingResource::Sampler(raw.sampler),
        )
    }

    #[must_use]
    pub fn bind_sampler_by_id(self, binding: u32, index: usize) -> Self {
        let sampler = self
            .sampler_registry
            .get_sampler_by_index(index)
            .expect("Sampler not found");
        let resource = wgpu::BindingResource::Sampler(sampler);
        let resource_id = 0x434f_4d4d_4f4e_0000 | index as u64;
        self.push_entry(binding, resource_id, resource)
    }

    #[must_use]
    pub fn bind_common_sampler(self, binding: u32, sampler: CommonSampler) -> Self {
        let resource_id = common_sampler_resource_id(sampler);
        let resource = wgpu::BindingResource::Sampler(self.sampler_registry.get_common(sampler));
        self.push_entry(binding, resource_id, resource)
    }

    /// Builds or reuses a cached bind group and returns a Copy ID into the
    /// current graph attempt's destructor-aware ownership store.
    #[must_use]
    pub fn build(self) -> PreparedBindGroupId {
        let Self {
            #[cfg(debug_assertions)]
            views,
            cache,
            prepared,
            device,
            layout,
            label,
            key,
            entries,
            #[cfg(debug_assertions)]
            logical_dependencies,
            #[cfg(debug_assertions)]
            has_opaque_resource_origin,
            ..
        } = self;

        let id = prepared.get_or_create(cache, key, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label,
                layout,
                entries: &entries,
            })
        });
        #[cfg(debug_assertions)]
        if has_opaque_resource_origin {
            views
                .logical_access_validation
                .register_opaque_prepared_bind_group_dependencies(id, logical_dependencies);
        } else {
            views
                .logical_access_validation
                .register_prepared_bind_group_dependencies(id, logical_dependencies);
        }
        id
    }
}

/// Trait implemented by resources that can append themselves to a
/// [`BindGroupBuilder`].
pub trait BindableResource<'ctx, 'frame>: Sized {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame>;
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for GraphBinding<'ctx> {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_graph_binding(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for BufferNodeId {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_buffer(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for TextureNodeId {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_texture(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for &'ctx Tracked<wgpu::Buffer> {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_tracked_buffer(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for &'ctx Tracked<wgpu::TextureView> {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_tracked_texture_view(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for &'ctx Tracked<wgpu::Sampler> {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_tracked_sampler(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for RawBufferBinding<'ctx> {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_raw_buffer(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for RawTextureViewBinding<'ctx> {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_raw_texture_view(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for RawSamplerBinding<'ctx> {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_raw_sampler(binding, self)
    }
}

impl<'ctx, 'frame> BindableResource<'ctx, 'frame> for CommonSampler {
    fn add_to_builder(
        self,
        binding: u32,
        builder: BindGroupBuilder<'ctx, 'frame>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        builder.bind_common_sampler(binding, self)
    }
}

#[macro_export]
macro_rules! myth_bind_group {
    ($ctx:expr, $layout:expr, $label:expr, [ $( $binding:expr => $res:expr ),* $(,)? ]) => {{
        let builder = $ctx.build_bind_group($layout, $label);
        $(
            let builder = builder.bind_resource($binding, $res);
        )*
        builder.build()
    }};
}

impl<'frame> PrepareContext<'frame> {
    /// Starts a cached bind-group build using RDG-safe resource resolution.
    #[must_use]
    pub fn build_bind_group<'ctx>(
        &'ctx mut self,
        layout: &'ctx Tracked<wgpu::BindGroupLayout>,
        label: Option<&'static str>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        let Self {
            views,
            device,
            sampler_registry,
            global_bind_group_cache,
            prepared_bind_groups,
            ..
        } = self;
        BindGroupBuilder::new(
            views,
            global_bind_group_cache,
            prepared_bind_groups,
            device,
            sampler_registry,
            layout,
            label,
        )
    }

    pub fn build_render_pipeline_bind_group<'ctx>(
        &'ctx mut self,
        pipeline_id: RenderPipelineId,
        group_index: usize,
        label: Option<&'static str>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        let layout = self
            .pipeline_cache
            .get_tracked_layout(pipeline_id, group_index);
        let Self {
            views,
            device,
            sampler_registry,
            global_bind_group_cache,
            prepared_bind_groups,
            ..
        } = self;
        BindGroupBuilder::new(
            views,
            global_bind_group_cache,
            prepared_bind_groups,
            device,
            sampler_registry,
            layout,
            label,
        )
    }

    pub fn build_compute_pipeline_bind_group<'ctx>(
        &'ctx mut self,
        pipeline_id: ComputePipelineId,
        group_index: usize,
        label: Option<&'static str>,
    ) -> BindGroupBuilder<'ctx, 'frame> {
        let layout = self
            .pipeline_cache
            .get_tracked_compute_layout(pipeline_id, group_index);
        let Self {
            views,
            device,
            sampler_registry,
            global_bind_group_cache,
            prepared_bind_groups,
            ..
        } = self;
        BindGroupBuilder::new(
            views,
            global_bind_group_cache,
            prepared_bind_groups,
            device,
            sampler_registry,
            layout,
            label,
        )
    }
}

#[track_caller]
fn validate_resource_node<T: GraphResourceType>(
    resources: &[ResourceRecord],
    attempt: GraphAttemptId,
    id: ResourceNodeId<T>,
    operation: &str,
) -> usize {
    assert_eq!(
        id.erase().attempt(),
        attempt,
        "RDG {operation} received a stale or foreign resource-node ID"
    );
    let index = id.index() as usize;
    assert!(
        index < resources.len(),
        "RDG {operation} received an out-of-bounds resource-node ID"
    );
    assert_eq!(
        resources[index].class(),
        T::CLASS,
        "RDG {operation} received a resource-node ID with the wrong class"
    );
    index
}

#[inline]
fn logical_buffer_upload_resource<'a>(
    views: &'a ViewResolver<'_>,
    id: BufferNodeId,
) -> &'a ResourceRecord {
    let index = validate_resource_node(
        views.resources,
        views.resource_attempt,
        id,
        "logical buffer upload",
    );
    #[cfg(debug_assertions)]
    views.logical_access_validation.validate(id.erase());
    &views.resources[index]
}

#[inline]
pub(super) fn logical_buffer_copy_is_valid(
    resource: &ResourceRecord,
    current_pass_index: Option<usize>,
    destination_offset: wgpu::BufferAddress,
    size: wgpu::BufferAddress,
) -> bool {
    let desc = resource.buffer_desc();
    resource.ssa_version() == 0
        && current_pass_index.is_some_and(|pass_index| resource.producer == Some(pass_index))
        && desc.usage.contains(wgpu::BufferUsages::COPY_DST)
        && destination_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        && size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        && destination_offset
            .checked_add(size)
            .is_some_and(|end| end <= desc.logical_size)
}

#[inline]
#[track_caller]
fn validate_logical_buffer_copy(
    resource: &ResourceRecord,
    current_pass_index: Option<usize>,
    destination_offset: wgpu::BufferAddress,
    size: wgpu::BufferAddress,
) {
    let desc = resource.buffer_desc();
    assert_eq!(
        resource.ssa_version(),
        0,
        "RDG prepare upload cannot target explicit mutate/replace buffer version '{}' because prepare copies execute before the pass timeline",
        resource.name,
    );
    let current_pass_index =
        current_pass_index.expect("RDG logical buffer upload issued outside pass preparation");
    assert_eq!(
        resource.producer,
        Some(current_pass_index),
        "RDG prepare upload to '{}' must be issued by that logical resource's producer pass",
        resource.name,
    );
    assert!(
        desc.usage.contains(wgpu::BufferUsages::COPY_DST),
        "RDG logical buffer-write destination '{}' is missing COPY_DST usage; pooled physical capabilities do not extend its logical descriptor",
        resource.name,
    );
    assert_eq!(
        destination_offset % wgpu::COPY_BUFFER_ALIGNMENT,
        0,
        "RDG logical buffer-write destination offset is not COPY_BUFFER_ALIGNMENT aligned"
    );
    assert_eq!(
        size % wgpu::COPY_BUFFER_ALIGNMENT,
        0,
        "RDG logical buffer-write size is not COPY_BUFFER_ALIGNMENT aligned"
    );
    assert!(
        destination_offset
            .checked_add(size)
            .is_some_and(|end| end <= desc.logical_size),
        "RDG logical buffer write exceeds '{}' logical size",
        resource.name,
    );
}

#[must_use]
fn resolve_root_id<T: GraphResourceType>(
    resources: &[ResourceRecord],
    attempt: GraphAttemptId,
    mut id: ResourceNodeId<T>,
) -> ResourceNodeId<T> {
    let mut remaining = resources.len().saturating_add(1);
    loop {
        let index = validate_resource_node(resources, attempt, id, "resource resolution");
        let Some(parent) = resources[index].alias_of else {
            return id;
        };
        remaining = remaining
            .checked_sub(1)
            .filter(|&remaining| remaining != 0)
            .expect("RDG resource alias chain contains a cycle");
        id = ResourceNodeId::from_erased(parent);
    }
}

#[inline]
fn resolve_texture_resource(
    resources: &[ResourceRecord],
    attempt: GraphAttemptId,
    id: TextureNodeId,
) -> (TextureNodeId, &ResourceRecord) {
    let root_id = resolve_root_id(resources, attempt, id);
    let res = &resources[root_id.index() as usize];
    (root_id, res)
}

#[inline]
fn resolve_buffer_resource(
    resources: &[ResourceRecord],
    attempt: GraphAttemptId,
    id: BufferNodeId,
) -> (BufferNodeId, &ResourceRecord) {
    let root_id = resolve_root_id(resources, attempt, id);
    let res = &resources[root_id.index() as usize];
    (root_id, res)
}

#[inline]
fn is_graph_resource_allocated<T: GraphResourceType>(
    resources: &[ResourceRecord],
    attempt: GraphAttemptId,
    persistent_resources: &HistoryRegistry,
    persistent_buffers: PersistentBufferResolver<'_>,
    asset_textures: AssetTextureResolver<'_>,
    scene_buffers: SceneBufferResolver<'_>,
    id: ResourceNodeId<T>,
) -> bool {
    let root_id = resolve_root_id(resources, attempt, id);
    let res = &resources[root_id.index() as usize];
    if let Some(id) = res.asset_texture_import_id() {
        return asset_textures.view(id).is_some();
    }
    if let Some(id) = res.persistent_texture_id() {
        return persistent_resources.is_texture_materialized(id);
    }
    if let Some(id) = res.persistent_buffer_id() {
        return persistent_buffers.is_materialized(id);
    }
    if let Some(id) = res.scene_buffer_import_id() {
        return scene_buffers.buffer(id).is_some();
    }
    res.is_external || res.physical_index.is_some()
}

impl ViewResolver<'_> {
    #[must_use]
    pub(crate) fn asset_texture_import_id(
        &self,
        id: TextureNodeId,
    ) -> Option<AssetTextureImportId> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);
        res.asset_texture_import_id()
    }

    /// Resolve a virtual [`TextureNodeId`] to its physical [`Tracked<TextureView>`].
    ///
    /// Eagerly imported and late-bound external views use the non-owning
    /// backing recorded on their logical root. Persistent and asset imports
    /// resolve through their materialized registries. A transient resource's
    /// **default** view is obtained from the pool.
    #[must_use]
    pub fn get_texture_view(&self, id: TextureNodeId) -> &Tracked<wgpu::TextureView> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.asset_texture_import_id() {
                return self
                    .asset_textures
                    .view(id)
                    .expect("live Asset Texture import did not materialize its view");
            }
            if let Some(id) = res.persistent_texture_id() {
                return self.persistent_resources.get_texture_view(id);
            }
            let ptr = res
                .external_texture_ptr()
                .expect("External texture missing view pointer!");
            unsafe { &*ptr }
        } else {
            let physical_index = res.physical_index.expect("No physical memory!");
            self.pool.get_tracked_view(physical_index)
        }
    }

    /// Resolve a tracked view without panicking when a drifted logical asset
    /// snapshot deliberately produced no physical view.
    #[must_use]
    pub fn try_get_tracked_texture_view(
        &self,
        id: TextureNodeId,
    ) -> Option<&Tracked<wgpu::TextureView>> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.asset_texture_import_id() {
                return self.asset_textures.view(id);
            }
            if let Some(id) = res.persistent_texture_id() {
                return Some(self.persistent_resources.get_texture_view(id));
            }
            let ptr = res.external_texture_ptr()?;
            Some(unsafe { &*ptr })
        } else {
            res.physical_index
                .map(|physical_index| self.pool.get_tracked_view(physical_index))
        }
    }

    /// Returns the physical-texture allocation UID for the given node.
    ///
    /// Useful for dirty-checking: if the UID hasn't changed between frames,
    /// the physical texture is the same and derived state can be reused.
    #[must_use]
    pub fn get_physical_texture_uid(&self, id: TextureNodeId) -> u64 {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);
        if res.is_external {
            return self.get_texture_view(id).id();
        }
        let physical_index = res.physical_index.expect("No physical memory!");
        self.pool.get_uid(physical_index)
    }

    /// Returns the raw `wgpu::Texture` handle for the given node.
    ///
    /// Useful for passes that need to create custom views (e.g. Bloom mip chain).
    #[must_use]
    pub fn get_texture(&self, id: TextureNodeId) -> &wgpu::Texture {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);
        if res.is_external {
            return self.get_texture_view(id).texture();
        }
        let physical_index = res.physical_index.expect("No physical memory!");
        self.pool.get_texture(physical_index)
    }

    /// Lazily creates and caches a sub-view for a transient resource.
    ///
    /// Typical use: obtaining a `DepthOnly` aspect view from the combined
    /// depth-stencil texture for bind-group sampling.
    pub fn get_or_create_sub_view(
        &mut self,
        id: TextureNodeId,
        key: &SubViewKey,
    ) -> &Tracked<wgpu::TextureView> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);
        assert!(
            res.asset_texture_import_id().is_none(),
            "asset texture sub-views require an explicit GraphStorage-owned view slot"
        );
        let physical_index = res.physical_index.expect("No physical memory!");
        self.pool.get_or_create_sub_view(physical_index, key)
    }

    #[must_use]
    pub fn get_sub_view(
        &self,
        id: TextureNodeId,
        key: &SubViewKey,
    ) -> Option<&Tracked<wgpu::TextureView>> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);
        if res.asset_texture_import_id().is_some() {
            return None;
        }
        let physical_index = res.physical_index.expect("No physical memory!");
        self.pool.get_sub_view(physical_index, key)
    }

    /// Resolve a virtual [`BufferNodeId`] to its tracked physical buffer.
    ///
    /// Its size and usage may be supersets of the logical
    /// [`BufferDesc`](super::types::BufferDesc)
    /// because transient allocations are pooled. The raw handle must not be
    /// used to infer upload permission or logical range; use
    /// [`PrepareContext::write_buffer`] during prepare.
    #[must_use]
    pub(crate) fn get_tracked_buffer(&self, id: BufferNodeId) -> &Tracked<wgpu::Buffer> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_buffer_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.persistent_buffer_id() {
                return self
                    .persistent_buffers
                    .buffer(id)
                    .expect("live persistent Buffer import did not materialize its buffer");
            }
            if let Some(id) = res.scene_buffer_import_id() {
                return self
                    .scene_buffers
                    .buffer(id)
                    .expect("live Scene Buffer import did not materialize its buffer");
            }
            let ptr = res
                .external_buffer_ptr()
                .expect("External buffer missing pointer!");
            unsafe { &*ptr }
        } else {
            let physical_index = res.physical_index.expect("No physical memory!");
            self.pool.get_tracked_buffer(physical_index)
        }
    }

    /// Returns the raw `wgpu::Buffer` handle for the given node.
    ///
    /// Physical usage and size may exceed the logical descriptor. During
    /// prepare, upload RDG buffers through [`PrepareContext::write_buffer`]
    /// rather than passing this handle to the unmanaged queue-write escape
    /// hatch.
    #[must_use]
    pub(crate) fn get_buffer(&self, id: BufferNodeId) -> &wgpu::Buffer {
        self.get_tracked_buffer(id)
    }

    /// Returns the physical-buffer allocation UID for the given node.
    #[must_use]
    pub fn get_physical_buffer_uid(&self, id: BufferNodeId) -> u64 {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_buffer_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            self.get_tracked_buffer(id).id()
        } else {
            let physical_index = res.physical_index.expect("No physical memory!");
            self.pool.get_buffer_uid(physical_index)
        }
    }

    /// Return the exact graph-attempt physical identity of a persistent
    /// Buffer import. Ordinary transient/external buffers intentionally have
    /// no such token.
    #[must_use]
    pub(crate) fn persistent_buffer_physical_token(
        &self,
        id: BufferNodeId,
    ) -> Option<super::persistent_buffer::PersistentBufferPhysicalToken> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_buffer_resource(self.resources, self.resource_attempt, id);
        let persistent = res.persistent_buffer_id()?;
        self.persistent_buffers
            .materialization(persistent)
            .map(|materialization| materialization.token)
    }

    /// Returns a buffer binding truncated to the resource's logical size.
    #[must_use]
    pub(crate) fn get_buffer_binding(&self, id: BufferNodeId) -> wgpu::BufferBinding<'_> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_buffer_resource(self.resources, self.resource_attempt, id);
        let desc = res.buffer_desc();
        let size = desc.logical_binding_size().unwrap_or_else(|| {
            panic!(
                "Buffer '{}' has zero logical size and cannot be bound",
                res.name
            )
        });

        wgpu::BufferBinding {
            buffer: self.get_buffer(id),
            offset: 0,
            size: Some(size),
        }
    }

    /// Returns `true` if the resource has a physical GPU allocation.
    ///
    /// Raw external resources are always backed by caller-provided memory;
    /// logical persistent resources count only after post-DPE materialization;
    /// transient resources require a compiler-assigned pool slot. Dead
    /// resources return `false`, allowing prepare to skip unnecessary work.
    #[inline]
    #[must_use]
    pub fn is_resource_allocated<T: GraphResourceType>(&self, id: ResourceNodeId<T>) -> bool {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        is_graph_resource_allocated(
            self.resources,
            self.resource_attempt,
            self.persistent_resources,
            self.persistent_buffers,
            self.asset_textures,
            self.scene_buffers,
            id,
        )
    }
}

// ─── PrepareContext Helpers ────────────────────────────────────────────────────

/// Build the screen / transient bind group (Group 3), returning a frame-owned
/// generational ID.
///
/// Encapsulates key construction and cache lookup for the screen bind group
/// used by Opaque, Transparent, and SimpleForward passes.
pub fn build_screen_bind_group(
    ctx: &mut PrepareContext<'_>,
    transmission_input: Option<TextureNodeId>,
    ssao_input: Option<TextureNodeId>,
    shadow_input: Option<TextureNodeId>,
    shadow_cube_input: Option<TextureNodeId>,
    clustered: ClusteredScreenBindings,
) -> PreparedBindGroupId {
    let use_clustered_layout = clustered.is_complete();
    #[cfg(debug_assertions)]
    let logical_dependencies = {
        let mut dependencies = SmallVec::<[ErasedResourceNodeId; 8]>::new();
        for dependency in [
            transmission_input.map(super::types::ResourceNodeId::erase),
            ssao_input.map(super::types::ResourceNodeId::erase),
            shadow_input.map(super::types::ResourceNodeId::erase),
            shadow_cube_input.map(super::types::ResourceNodeId::erase),
            clustered
                .light_metadata
                .map(super::types::ResourceNodeId::erase),
            clustered.lights.map(super::types::ResourceNodeId::erase),
            clustered
                .atmosphere_transmittance
                .map(super::types::ResourceNodeId::erase),
            clustered
                .atmosphere_bake_params
                .map(super::types::ResourceNodeId::erase),
        ]
        .into_iter()
        .flatten()
        {
            if !dependencies.contains(&dependency) {
                dependencies.push(dependency);
            }
        }
        if use_clustered_layout {
            for dependency in [
                clustered.params.map(super::types::ResourceNodeId::erase),
                clustered.records.map(super::types::ResourceNodeId::erase),
                clustered
                    .light_indices
                    .map(super::types::ResourceNodeId::erase),
            ]
            .into_iter()
            .flatten()
            {
                if !dependencies.contains(&dependency) {
                    dependencies.push(dependency);
                }
            }
        }
        dependencies
    };

    let d2array_key = SubViewKey {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    };
    if let Some(id) = shadow_input {
        ctx.views.get_or_create_sub_view(id, &d2array_key);
    }

    let cube_key = SubViewKey {
        dimension: Some(wgpu::TextureViewDimension::CubeArray),
        ..Default::default()
    };
    let PrepareContext {
        views,
        global_bind_group_cache: cache,
        prepared_bind_groups: prepared,
        device,
        system_textures: sys,
        sampler_registry,
        ..
    } = ctx;
    let device = *device;

    if let Some(id) = shadow_cube_input {
        views.get_or_create_sub_view(id, &cube_key);
    }

    let transmission_view =
        transmission_input.map_or(&sys.black_hdr, |id| views.get_texture_view(id));
    let ssao_view = ssao_input.map_or(&sys.white_r8, |id| views.get_texture_view(id));
    let shadow_view = shadow_input.map_or(&sys.depth_d2array, |id| {
        views
            .get_sub_view(id, &d2array_key)
            .expect("Group 3 D2Array shadow view must exist")
    });
    let shadow_cube_view = shadow_cube_input.map_or(&sys.depth_cube_array, |id| {
        views
            .get_sub_view(id, &cube_key)
            .expect("Group 3 cube-array shadow view must exist")
    });
    let atmosphere_transmittance_view = clustered
        .atmosphere_transmittance
        .map_or(&sys.white_2d, |id| views.get_texture_view(id));

    let layout = if use_clustered_layout {
        &sys.screen_layout_clustered
    } else {
        &sys.screen_layout
    };

    let light_metadata =
        keyed_screen_buffer_binding(views, clustered.light_metadata, &sys.light_metadata);
    let light_storage = keyed_screen_buffer_binding(views, clustered.lights, &sys.light_storage);
    let ltc_table = keyed_screen_buffer_binding(views, None, &sys.ltc_table);
    let shadow_raw_sampler = sampler_registry.get_common(CommonSampler::NearestClamp);
    let atmosphere_bake_params = keyed_screen_buffer_binding(
        views,
        clustered.atmosphere_bake_params,
        &sys.atmosphere_bake_params,
    );

    let (entry_recipe_bytes, resource_word_count) = if use_clustered_layout {
        (17, 38)
    } else {
        (14, 26)
    };
    let mut key =
        BindGroupKey::with_capacities(layout.id(), entry_recipe_bytes, resource_word_count);
    key.push_resource_entry(0, transmission_view.id());
    key.push_resource_entry(1, sys.screen_sampler.id());
    key.push_resource_entry(2, ssao_view.id());
    key.push_resource_entry(3, shadow_view.id());
    key.push_resource_entry(4, shadow_cube_view.id());
    key.push_resource_entry(5, sys.shadow_compare_sampler.id());
    light_metadata.push_key_entry(&mut key, 6);
    light_storage.push_key_entry(&mut key, 7);
    key.push_resource_entry(11, atmosphere_transmittance_view.id());
    atmosphere_bake_params.push_key_entry(&mut key, 12);
    key.push_resource_entry(13, sys.blue_noise.id());
    key.push_resource_entry(14, sys.blue_noise_sampler.id());
    ltc_table.push_key_entry(&mut key, 15);
    key.push_resource_entry(16, common_sampler_resource_id(CommonSampler::NearestClamp));

    if !use_clustered_layout {
        let id = prepared.get_or_create(cache, key, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Screen BindGroup (Group 3)"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(transmission_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sys.screen_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(ssao_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(shadow_cube_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&sys.shadow_compare_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: light_metadata.into_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: light_storage.into_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(atmosphere_transmittance_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: atmosphere_bake_params.into_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(&sys.blue_noise),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::Sampler(&sys.blue_noise_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: ltc_table.into_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: wgpu::BindingResource::Sampler(shadow_raw_sampler),
                    },
                ],
            })
        });
        #[cfg(debug_assertions)]
        views
            .logical_access_validation
            .register_prepared_bind_group_dependencies(id, logical_dependencies.clone());
        return id;
    }

    let cluster_params =
        keyed_screen_buffer_binding(views, clustered.params, &sys.clustered_params);
    let cluster_records =
        keyed_screen_buffer_binding(views, clustered.records, &sys.clustered_records);
    let cluster_light_indices =
        keyed_screen_buffer_binding(views, clustered.light_indices, &sys.clustered_light_indices);

    cluster_params.push_key_entry(&mut key, 8);
    cluster_records.push_key_entry(&mut key, 9);
    cluster_light_indices.push_key_entry(&mut key, 10);

    let id = prepared.get_or_create(cache, key, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Screen BindGroup (Group 3)"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(transmission_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sys.screen_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(ssao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(shadow_cube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&sys.shadow_compare_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: light_metadata.into_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: light_storage.into_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: cluster_params.into_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: cluster_records.into_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: cluster_light_indices.into_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(atmosphere_transmittance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: atmosphere_bake_params.into_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&sys.blue_noise),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::Sampler(&sys.blue_noise_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: ltc_table.into_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: wgpu::BindingResource::Sampler(shadow_raw_sampler),
                },
            ],
        })
    });
    #[cfg(debug_assertions)]
    views
        .logical_access_validation
        .register_prepared_bind_group_dependencies(id, logical_dependencies);
    id
}

// ─── Execute Context ──────────────────────────────────────────────────────────

/// Immutable context available during the RDG **execute** phase.
///
/// Provides read-only access to the compiled render graph, physical resource
/// pool, pipeline cache, scene submissions, and any external views injected before
/// execution.
pub struct ExecuteContext<'a> {
    pub(crate) resource_attempt: GraphAttemptId,
    pub(crate) resources: &'a [ResourceRecord],
    pub(crate) pool: &'a TransientPool,
    #[cfg(debug_assertions)]
    pub(crate) logical_access_validation: &'a LogicalResourceAccessValidator,
    pub persistent_resources: &'a HistoryRegistry,
    pub(crate) persistent_buffers: PersistentBufferResolver<'a>,
    pub(crate) persistent_buffer_commits: PersistentBufferCommitTracker<'a>,
    pub(crate) asset_textures: AssetTextureResolver<'a>,
    pub(crate) scene_buffers: SceneBufferResolver<'a>,
    pub device: &'a Device,
    pub pipeline_cache: &'a PipelineCache,
    pub(crate) prepared_bind_groups: &'a PreparedBindGroupStore,
    #[cfg(feature = "3dgs")]
    pub(crate) frame_owners: FrameOwnerResolver<'a>,

    // ─── Scene Data (Phase 3: full RDG integration) ──────────────────
    /// Shared mipmap generator used by logical and compatibility mip nodes.
    pub mipmap_generator: &'a MipmapGenerator,
    /// Frame-owned physical mipmap attempts addressed by Copy batch IDs.
    pub(crate) mipmap_requests: MipmapRequestResolver<'a>,
    /// Attempt-scoped physical generation coordinator shared by logical and
    /// compatibility mipmap nodes.
    pub(crate) mipmap_encode_coordinator: &'a MipmapEncodeCoordinator,

    /// Backend-neutral, attempt-scoped scene submissions.
    ///
    /// Scene-drawing passes (opaque, transparent, shadow, prepass,
    /// simple-forward) resolve an opaque plan to a draw stream here. The
    /// current direct backend borrows its original command slice without an
    /// intermediate allocation or copy.
    pub(crate) scene_submissions: SceneSubmissionResolver<'a>,

    /// Graph-attempt-owned scene-global bind group, present only when at least
    /// one DPE-live pass explicitly demanded the frame's GlobalState plan.
    /// Shadow and local-Group-0-only graphs deliberately leave this absent.
    pub global_bind_group: Option<&'a wgpu::BindGroup>,

    /// Index of the currently executing pass within the compiled execution
    /// queue timeline. Used by [`ExecuteContext::get_color_attachment`] and
    /// [`ExecuteContext::get_depth_stencil_attachment`] to auto-deduce
    /// `LoadOp` / `StoreOp`.
    pub current_timeline_index: usize,
    /// Original graph pass index for the currently executing queue entry.
    ///
    /// Unlike the compacted timeline index, this identity can be compared
    /// directly with [`ResourceRecord::producer`] to distinguish a full
    /// replacement's initializing write from later attachment reads.
    pub(crate) current_pass_index: usize,
}

impl ExecuteContext<'_> {
    /// Whether this attempt's exact CPU-direct opaque cohort can be encoded.
    /// Call immediately before drawing. Unsupported GPU ownership, auxiliary
    /// material MRTs, stale tickets or already-confirmed cohorts return false.
    #[must_use]
    pub fn can_encode_opaque_replacement(&self, id: crate::OpaqueDrawReplacementId) -> bool {
        self.scene_submissions
            .replacement_can_encode(id, self.current_pass_index)
    }
    /// Confirm only after every replacement command was successfully encoded.
    /// Scene visibility and shadow commands stay intact. The subsequent opaque
    /// color pass suppresses this exact cohort. With explicit depth ownership,
    /// confirmation also retires its deferred native depth fallback.
    #[must_use]
    pub fn confirm_opaque_replacement(&self, id: crate::OpaqueDrawReplacementId) -> bool {
        self.scene_submissions
            .confirm_replacement(id, self.current_pass_index)
    }

    #[cfg(feature = "3dgs")]
    #[must_use]
    pub(crate) fn resolve_owned_shared_state<T>(&self, id: FrameOwnerId<T>) -> &T
    where
        T: std::any::Any + Send + Sync,
    {
        self.frame_owners.resolve(id)
    }

    /// Resolve the prepare-owned packed upload for this exact transaction.
    #[must_use]
    pub(crate) fn resolve_persistent_buffer_upload(
        &self,
        id: PersistentBufferCommitGroupId,
    ) -> &wgpu::Buffer {
        self.persistent_buffer_commits.resolve_staging(id)
    }

    /// Acknowledge exact Full/Delta coverage for a staged copy transaction.
    #[inline]
    pub(crate) fn mark_persistent_buffer_commit_group_encoded_with_coverage(
        &self,
        id: PersistentBufferCommitGroupId,
        coverage: PersistentBufferWriteCoverage,
    ) {
        self.persistent_buffer_commits
            .mark_encoded_with_coverage(id, coverage);
    }

    /// Claim the right to record one physical mipmap generation in this graph
    /// attempt. A false result means an earlier node in the serial execution
    /// queue has already recorded the same generation.
    #[must_use]
    pub(crate) fn try_claim_mipmap_encoding(&self, generation: PhysicalImageGenerationKey) -> bool {
        self.mipmap_encode_coordinator.try_claim(generation)
    }

    /// Resolve a frame-owned bind-group ID for the duration of one execute
    /// call. Invalid or cross-attempt IDs fail deterministically instead of
    /// becoming dangling WGPU references.
    #[must_use]
    pub fn resolve_prepared_bind_group(&self, id: PreparedBindGroupId) -> &wgpu::BindGroup {
        let bind_group = self
            .prepared_bind_groups
            .resolve(id)
            .expect("prepared bind-group ID does not belong to this graph attempt");
        #[cfg(debug_assertions)]
        self.logical_access_validation
            .validate_prepared_bind_group(id);
        bind_group
    }

    #[must_use]
    pub(crate) fn asset_texture_import_id(
        &self,
        id: TextureNodeId,
    ) -> Option<AssetTextureImportId> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);
        res.asset_texture_import_id()
    }

    /// Resolve a virtual [`TextureNodeId`] to its physical [`TextureView`].
    ///
    /// Eagerly imported and late-bound external views use the non-owning
    /// backing recorded on their logical root. Persistent and asset imports
    /// resolve through their materialized registries. Transient views come
    /// from the physical pool.
    #[must_use]
    pub fn get_texture_view(&self, id: TextureNodeId) -> &TextureView {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.asset_texture_import_id() {
                return self
                    .asset_textures
                    .view(id)
                    .expect("live Asset Texture import did not materialize its view");
            }
            if let Some(id) = res.persistent_texture_id() {
                return self.persistent_resources.get_texture_view(id);
            }
            let ptr = res
                .external_texture_ptr()
                .expect("External texture missing view pointer!");
            unsafe { &*ptr }
        } else {
            let physical_index = res
                .physical_index
                .expect("Transient resource has no physical memory assigned!");
            self.pool.get_view(physical_index)
        }
    }

    /// Returns the [`Tracked<TextureView>`] for cache-key use during execute.
    #[must_use]
    pub fn get_tracked_texture_view(&self, id: TextureNodeId) -> &Tracked<wgpu::TextureView> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.asset_texture_import_id() {
                return self
                    .asset_textures
                    .view(id)
                    .expect("live Asset Texture import did not materialize its view");
            }
            if let Some(id) = res.persistent_texture_id() {
                return self.persistent_resources.get_texture_view(id);
            }
            let ptr = res
                .external_texture_ptr()
                .expect("External texture missing view pointer!");

            (unsafe { &*ptr }) as _
        } else {
            let physical_index = res
                .physical_index
                .expect("Resource has no physical memory!");
            self.pool.get_tracked_view(physical_index)
        }
    }

    /// Returns the raw [`wgpu::Texture`] handle for the given node.
    ///
    /// Useful for passes that need to create custom views at execute time
    /// (e.g. per-layer shadow map views from a 2D-array texture).
    #[must_use]
    pub fn get_texture(&self, id: TextureNodeId) -> &wgpu::Texture {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.asset_texture_import_id() {
                return self
                    .asset_textures
                    .view(id)
                    .expect("live Asset Texture import did not materialize its view")
                    .texture();
            }
            if let Some(id) = res.persistent_texture_id() {
                return self.persistent_resources.get_texture_view(id).texture();
            }
            let ptr = res
                .external_texture_ptr()
                .expect("External texture missing view pointer!");
            let tracked_view = unsafe { &*ptr };
            tracked_view.texture()
        } else {
            let physical_index = res
                .physical_index
                .expect("Transient resource has no physical memory assigned!");
            self.pool.get_texture(physical_index)
        }
    }

    /// Safely resolve a [`TextureNodeId`] to its physical [`TextureView`].
    ///
    /// Returns `None` if the resource was culled by the graph compiler
    /// (i.e. it has no consumers and no physical allocation).  Passes
    /// should use this for optional MRT targets that may have been
    /// optimized out.
    #[must_use]
    pub fn try_get_texture_view(&self, id: TextureNodeId) -> Option<&TextureView> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.asset_texture_import_id() {
                return self.asset_textures.view(id).map(|view| &**view);
            }
            if let Some(id) = res.persistent_texture_id() {
                return Some(&**self.persistent_resources.get_texture_view(id));
            }
            let ptr = res.external_texture_ptr()?;
            let tracked = unsafe { &*ptr };
            Some(&**tracked) // Deref Tracked 获得 wgpu::TextureView
        } else {
            res.physical_index.map(|idx| self.pool.get_view(idx))
        }
    }

    #[must_use]
    pub fn try_get_base_mip_view(&self, id: TextureNodeId) -> Option<&TextureView> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_texture_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.asset_texture_import_id() {
                return self.asset_textures.view(id).map(|view| &**view);
            }
            if let Some(id) = res.persistent_texture_id() {
                return Some(&**self.persistent_resources.get_texture_view(id));
            }
            let ptr = res.external_texture_ptr()?;
            let tracked = unsafe { &*ptr };
            Some(&**tracked) // Deref Tracked 获得 wgpu::TextureView
        } else {
            res.physical_index
                .map(|idx| self.pool.get_base_mip_view(idx))
        }
    }

    /// Returns the tracked buffer handle for the given node.
    #[must_use]
    pub fn get_tracked_buffer(&self, id: BufferNodeId) -> &Tracked<wgpu::Buffer> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_buffer_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            if let Some(id) = res.persistent_buffer_id() {
                return self
                    .persistent_buffers
                    .buffer(id)
                    .expect("live persistent Buffer import did not materialize its buffer");
            }
            if let Some(id) = res.scene_buffer_import_id() {
                return self
                    .scene_buffers
                    .buffer(id)
                    .expect("live Scene Buffer import did not materialize its buffer");
            }
            let ptr = res
                .external_buffer_ptr()
                .expect("External buffer missing pointer!");
            unsafe { &*ptr }
        } else {
            let physical_index = res
                .physical_index
                .expect("Transient resource has no physical memory assigned!");
            self.pool.get_tracked_buffer(physical_index)
        }
    }

    /// Returns the raw [`wgpu::Buffer`] handle for the given node.
    #[must_use]
    pub fn get_buffer(&self, id: BufferNodeId) -> &wgpu::Buffer {
        self.get_tracked_buffer(id)
    }

    /// Returns a buffer binding truncated to the resource's logical size.
    #[must_use]
    pub fn get_buffer_binding(&self, id: BufferNodeId) -> wgpu::BufferBinding<'_> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_buffer_resource(self.resources, self.resource_attempt, id);
        let desc = res.buffer_desc();
        let size = desc.logical_binding_size().unwrap_or_else(|| {
            panic!(
                "Buffer '{}' has zero logical size and cannot be bound",
                res.name
            )
        });

        wgpu::BufferBinding {
            buffer: self.get_buffer(id),
            offset: 0,
            size: Some(size),
        }
    }

    /// Returns a buffer slice truncated to the resource's logical size.
    #[must_use]
    pub fn get_buffer_slice(&self, id: BufferNodeId) -> wgpu::BufferSlice<'_> {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_buffer_resource(self.resources, self.resource_attempt, id);
        self.get_buffer(id).slice(0..res.buffer_desc().logical_size)
    }

    /// Returns the physical-buffer allocation UID for the given node.
    #[must_use]
    pub fn get_physical_buffer_uid(&self, id: BufferNodeId) -> u64 {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        let (_, res) = resolve_buffer_resource(self.resources, self.resource_attempt, id);

        if res.is_external {
            self.get_tracked_buffer(id).id()
        } else {
            let physical_index = res
                .physical_index
                .expect("Transient resource has no physical memory assigned!");
            self.pool.get_buffer_uid(physical_index)
        }
    }

    /// Returns `true` if the resource is backed by physical GPU memory.
    ///
    /// Equivalent to [`ViewResolver::is_resource_allocated`] but
    /// available during the execute phase.
    #[inline]
    #[must_use]
    pub fn is_resource_allocated<T: GraphResourceType>(&self, id: ResourceNodeId<T>) -> bool {
        #[cfg(debug_assertions)]
        self.logical_access_validation.validate(id.erase());
        is_graph_resource_allocated(
            self.resources,
            self.resource_attempt,
            self.persistent_resources,
            self.persistent_buffers,
            self.asset_textures,
            self.scene_buffers,
            id,
        )
    }

    /// Construct a `wgpu::RenderPassColorAttachment` with explicit load
    /// semantics and automatic `StoreOp` deduction.
    ///
    /// # Load Semantics (`RenderTargetOps`)
    ///
    /// | Variant    | GPU Effect | Notes |
    /// |------------|------------|-------|
    /// | `Clear(c)` | `LoadOp::Clear(c)` | Use when a known background is required. |
    /// | `Load`     | `LoadOp::Load`     | Contents defined by an import, `mutate` predecessor, or earlier producer. |
    /// | `DontCare` | `LoadOp::DontCare` | Full-screen replace; prior contents may be discarded. |
    ///
    /// # Store Semantics (Automatic)
    ///
    /// - **`Discard`** when `last_use == current_timeline_index` and the
    ///   resource is not external.
    /// - **`Store`** otherwise.
    ///
    /// # Safety Validation
    ///
    /// Using `RenderTargetOps::Load` on a first-use resource without defined
    /// incoming contents (a transient root or full `replace` alias) will
    /// **panic**. This catches uninitialised-memory reads that would produce
    /// visual artefacts and waste GPU bandwidth.
    ///
    /// # MSAA Resolve
    ///
    /// The optional `resolve_target` specifies a single-sample texture for
    /// hardware MSAA resolve.  If the target was culled (no allocation),
    /// it is silently ignored.
    ///
    /// Returns `None` if the primary resource was culled.
    #[must_use]
    pub fn get_color_attachment(
        &self,
        id: TextureNodeId,
        ops: RenderTargetOps,
        resolve_target: Option<TextureNodeId>,
    ) -> Option<wgpu::RenderPassColorAttachment<'_>> {
        let view = self.try_get_base_mip_view(id)?;

        let index = validate_resource_node(
            self.resources,
            self.resource_attempt,
            id,
            "color attachment lookup",
        );
        let res = &self.resources[index];
        let ti = self.current_timeline_index;

        let needs_initialization =
            color_attachment_needs_initialization(res, ti, self.current_pass_index);

        // Validate: Load on a logical version without incoming contents is
        // always a bug, even if a pooled backing happens to contain old data.
        assert!(
            !(matches!(ops, RenderTargetOps::Load) && needs_initialization),
            "RDG Validation Error: LoadOp::Load on first-use resource '{name}' \
             (node {id:?}) without defined incoming contents. This reads \
             uninitialised GPU memory and wastes bandwidth. Use \
             RenderTargetOps::DontCare for full-screen replacement shaders, \
             or RenderTargetOps::Clear(color) when a specific background is \
             needed.",
            name = res.name,
        );

        // Content-preserving aliases may explicitly Load. Full replacements
        // must use Clear or DontCare because physical aliasing alone does not
        // define incoming logical contents.
        let load = ops.to_wgpu_load_op();

        let store = if res.last_use == ti && !res.is_external {
            wgpu::StoreOp::Discard
        } else {
            wgpu::StoreOp::Store
        };

        let resolve_view = resolve_target.and_then(|rt| self.try_get_base_mip_view(rt));

        Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: resolve_view,
            ops: wgpu::Operations { load, store },
            depth_slice: None,
        })
    }

    /// Auto-deduce `LoadOp` and `StoreOp` for a depth-stencil attachment.
    ///
    /// Unlike [`Self::get_color_attachment`], depth has no caller-selected
    /// load operation:
    /// - First use of a root or full `replace` alias → `Clear(clear_depth)`.
    /// - First use of a content-preserving `mutate` alias, and all subsequent
    ///   uses → `Load`.
    /// - Last use on a non-external resource → `Discard`, otherwise `Store`.
    ///
    /// Returns `None` if the resource was culled.
    #[must_use]
    pub fn get_depth_stencil_attachment(
        &self,
        id: TextureNodeId,
        clear_depth: f32,
    ) -> Option<wgpu::RenderPassDepthStencilAttachment<'_>> {
        let view = self.try_get_texture_view(id)?;
        let index = validate_resource_node(
            self.resources,
            self.resource_attempt,
            id,
            "depth attachment lookup",
        );
        let res = &self.resources[index];
        let ti = self.current_timeline_index;

        let load = depth_attachment_load_op(res, ti, self.current_pass_index, clear_depth);

        let store = if res.last_use == ti && !res.is_external {
            wgpu::StoreOp::Discard
        } else {
            wgpu::StoreOp::Store
        };

        Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations { load, store }),
            stencil_ops: None,
        })
    }
}

/// Whether an explicit color `Load` in this pass would read contents that the
/// logical version has not defined yet. External roots retain the existing
/// caller-selected load contract; aliases follow their explicit
/// mutate/replace semantics and producer identity.
#[inline]
pub(super) fn color_attachment_needs_initialization(
    resource: &ResourceRecord,
    timeline_index: usize,
    pass_index: usize,
) -> bool {
    if resource.alias_of.is_some() {
        !resource.preserves_predecessor_contents && resource.producer == Some(pass_index)
    } else {
        resource.first_use == timeline_index && !resource.is_external
    }
}

/// Resolve depth's automatic first-use policy without consulting the physical
/// allocation. Every root keeps the existing clear-on-first-use behavior. A
/// `mutate` alias loads its predecessor; a `replace` alias clears only in its
/// producer and loads the produced contents in later attachment uses.
#[inline]
pub(super) fn depth_attachment_load_op(
    resource: &ResourceRecord,
    timeline_index: usize,
    pass_index: usize,
    clear_depth: f32,
) -> wgpu::LoadOp<f32> {
    if resource.alias_of.is_some() {
        if !resource.preserves_predecessor_contents && resource.producer == Some(pass_index) {
            wgpu::LoadOp::Clear(clear_depth)
        } else {
            wgpu::LoadOp::Load
        }
    } else if resource.first_use == timeline_index {
        wgpu::LoadOp::Clear(clear_depth)
    } else {
        wgpu::LoadOp::Load
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PersistentBufferResolver, RdgQueueWrites, ViewResolver, is_graph_resource_allocated,
        logical_buffer_copy_is_valid, push_buffer_binding_identity, resolve_buffer_resource,
        resolve_texture_resource, validate_logical_buffer_copy,
    };
    use crate::core::binding::BindGroupKey;
    use crate::core::gpu::{AssetTextureMaterialization, AssetTextureSnapshot, Tracked};
    use crate::graph::core::queue_write::{RdgQueueWriteBackend, RdgQueueWriteBatch};
    use crate::graph::core::{
        BufferDesc, ExecuteContext, FrameArena, GraphStorage, HistoryRegistry, PassNode,
        PersistentBufferRegistry, RenderGraph, SubViewKey, TextureDesc, TransientPool,
    };
    use crate::settings::{RendererInitConfig, RendererSettings};
    use crate::test_support::SharedTestContext as WgpuContext;

    #[cfg(debug_assertions)]
    fn test_access_validator(
        attempt: super::super::types::GraphAttemptId,
        declared: &[super::super::types::ErasedResourceNodeId],
        resource_count: usize,
    ) -> super::super::access_validation::LogicalResourceAccessValidator {
        let mut pass = super::super::node::PassRecord::new_empty("ContextTestPass", 0);
        pass.writes.extend(declared.iter().copied());
        let mut validator =
            super::super::access_validation::LogicalResourceAccessValidator::default();
        validator.capture_before_folding(attempt, &[pass], &[], resource_count);
        validator
    }

    #[test]
    fn logical_buffer_upload_validation_uses_the_logical_contract() {
        struct MetadataPass;
        impl PassNode<'_> for MetadataPass {
            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}
        }

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let gpu_only = graph.register_buffer(
            "GpuOnly",
            BufferDesc::new(12, wgpu::BufferUsages::STORAGE),
            false,
        );
        let upload = graph.register_buffer(
            "Upload",
            BufferDesc::new(
                12,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
            false,
        );
        graph.add_pass("UploadProducer", |builder| {
            builder.write_buffer(gpu_only);
            builder.write_buffer(upload);
            (MetadataPass, ())
        });
        let version = graph.add_pass("VersionProducer", |builder| {
            let version = builder.replace_buffer(upload, "Upload_V1");
            builder.mark_side_effect();
            (MetadataPass, version)
        });
        graph.add_pass("UploadReader", |builder| {
            builder.read_buffer(upload);
            builder.mark_side_effect();
            (MetadataPass, ())
        });
        graph.compile_topology();

        let gpu_only_resource = &graph.storage.resources[gpu_only.index() as usize];
        let upload_resource = &graph.storage.resources[upload.index() as usize];
        let version_resource = &graph.storage.resources[version.index() as usize];
        let producer = upload_resource
            .producer
            .expect("logical upload fixture lost its producer");
        let reader = graph
            .storage
            .passes
            .iter()
            .position(|pass| pass.name == "UploadReader")
            .expect("logical upload fixture lost its reader");
        let version_producer = version_resource
            .producer
            .expect("logical version fixture lost its producer");

        assert_eq!(
            upload_resource.buffer_desc().physical_allocation_size(),
            BufferDesc::MIN_ALLOCATION_SIZE,
            "the fixture must leave physical padding beyond the logical range"
        );
        assert!(logical_buffer_copy_is_valid(
            upload_resource,
            Some(producer),
            0,
            12,
        ));
        assert!(
            !logical_buffer_copy_is_valid(gpu_only_resource, Some(producer), 0, 4),
            "a pooled COPY_DST-capable backing must not extend logical usage"
        );
        assert!(
            !logical_buffer_copy_is_valid(upload_resource, Some(producer), 12, 4),
            "physical POT padding must not extend the logical write range"
        );
        assert!(
            !logical_buffer_copy_is_valid(upload_resource, Some(reader), 0, 4),
            "a reader or unrelated pass must not upload to the producer's root"
        );
        assert!(
            !logical_buffer_copy_is_valid(upload_resource, None, 0, 4),
            "coordinator work outside pass preparation has no logical upload authority"
        );
        assert!(
            !logical_buffer_copy_is_valid(version_resource, Some(version_producer), 0, 4),
            "prepare cannot order an upload relative to an explicit SSA version"
        );
        assert!(!logical_buffer_copy_is_valid(
            upload_resource,
            Some(producer),
            2,
            4,
        ));
        assert!(!logical_buffer_copy_is_valid(
            upload_resource,
            Some(producer),
            0,
            2,
        ));
        assert!(!logical_buffer_copy_is_valid(
            upload_resource,
            Some(producer),
            u64::MAX - 3,
            4,
        ));

        validate_logical_buffer_copy(upload_resource, Some(producer), 0, 12);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                validate_logical_buffer_copy(gpu_only_resource, Some(producer), 0, 4);
            }))
            .is_err(),
            "the panicking write path must enforce the same logical usage"
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                validate_logical_buffer_copy(upload_resource, Some(reader), 0, 4);
            }))
            .is_err(),
            "the panicking write path must reject uploads from a reader pass"
        );
    }

    fn begin_queue_write_batch(batch: &mut RdgQueueWriteBatch, device: &wgpu::Device) {
        let encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("RDG queue-write test unified encoder"),
        });
        batch.begin(device, encoder);
    }

    fn flush_queue(device: &wgpu::Device, queue: &wgpu::Queue) {
        queue.submit([]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("RDG queue-write test flush failed");
    }

    fn submit_and_read_buffer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Buffer,
        size: u64,
    ) -> Vec<u8> {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RDG queue-write readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("RDG queue-write readback encoder"),
        });
        encoder.copy_buffer_to_buffer(source, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);

        map_read_buffer(device, &readback)
    }

    fn map_read_buffer(device: &wgpu::Device, readback: &wgpu::Buffer) -> Vec<u8> {
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).ok();
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("RDG buffer readback poll failed");
        receiver
            .recv()
            .expect("RDG buffer map callback dropped")
            .expect("RDG buffer map failed");
        let mapped = slice.get_mapped_range();
        let bytes = mapped.to_vec();
        drop(mapped);
        readback.unmap();
        bytes
    }

    fn submit_and_read_rgba8_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        extent: wgpu::Extent3d,
    ) -> Vec<u8> {
        let row_bytes = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback_size = row_bytes
            .checked_mul(u64::from(extent.height))
            .and_then(|bytes| bytes.checked_mul(u64::from(extent.depth_or_array_layers)))
            .expect("RDG texture readback size overflowed");
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RDG queue-write texture readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("RDG queue-write texture readback encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(extent.height),
                },
            },
            extent,
        );
        queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).ok();
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("RDG texture readback poll failed");
        receiver
            .recv()
            .expect("RDG texture map callback dropped")
            .expect("RDG texture map failed");
        let mapped = slice.get_mapped_range();
        let bytes = mapped.to_vec();
        drop(mapped);
        readback.unmap();
        bytes
    }

    #[test]
    fn aborted_write_buffer_does_not_reach_next_submission() {
        const SENTINEL: [u8; 16] = [0x11; 16];
        const ABORTED: [u8; 16] = [0xA5; 16];
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        for backend in [
            RdgQueueWriteBackend::UnifiedStagingBelt,
            RdgQueueWriteBackend::DeferredQueueWrites,
        ] {
            let target = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RDG aborted write_buffer target"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            context.queue.write_buffer(&target, 0, &SENTINEL);
            flush_queue(&context.device, &context.queue);

            let mut batch = RdgQueueWriteBatch::with_backend(backend);
            begin_queue_write_batch(&mut batch, &context.device);
            RdgQueueWrites::new(&batch).write_unmanaged_buffer(&target, 0, &ABORTED);
            batch.release_attempt();

            assert_eq!(
                submit_and_read_buffer(&context.device, &context.queue, &target, 16),
                SENTINEL,
                "aborted {backend:?} buffer write leaked into the next submission"
            );
        }
    }

    #[test]
    fn aborted_with_buffer_write_does_not_reach_next_submission() {
        const SENTINEL: [u8; 16] = [0x22; 16];
        const ABORTED: [u8; 16] = [0xB6; 16];
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        for backend in [
            RdgQueueWriteBackend::UnifiedStagingBelt,
            RdgQueueWriteBackend::DeferredQueueWrites,
        ] {
            let target = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RDG aborted with_buffer_write target"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            context.queue.write_buffer(&target, 0, &SENTINEL);
            flush_queue(&context.device, &context.queue);

            let mut batch = RdgQueueWriteBatch::with_backend(backend);
            begin_queue_write_batch(&mut batch, &context.device);
            {
                let writes = RdgQueueWrites::new(&batch);
                let result = writes.with_unmanaged_buffer_write(
                    &target,
                    0,
                    wgpu::BufferSize::new(16).expect("non-zero test write"),
                    |mut upload| {
                        upload.copy_from_slice(&ABORTED);
                        37_u32
                    },
                );
                assert_eq!(result, Some(37));
            }
            batch.release_attempt();

            assert_eq!(
                submit_and_read_buffer(&context.device, &context.queue, &target, 16),
                SENTINEL,
                "aborted write_buffer_with staging leaked into the next submission"
            );
        }
    }

    #[test]
    fn aborted_write_texture_does_not_reach_next_submission() {
        const ROW_BYTES: usize = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        const WIDTH: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4;
        let sentinel = [0x33_u8; ROW_BYTES];
        let aborted = [0xC7_u8; ROW_BYTES];
        let extent = wgpu::Extent3d {
            width: WIDTH,
            height: 1,
            depth_or_array_layers: 1,
        };
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        for backend in [
            RdgQueueWriteBackend::UnifiedStagingBelt,
            RdgQueueWriteBackend::DeferredQueueWrites,
        ] {
            let texture = context.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("RDG aborted write_texture target"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Uint,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let layout = wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                rows_per_image: Some(1),
            };
            context.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &sentinel,
                layout,
                extent,
            );
            flush_queue(&context.device, &context.queue);

            let mut batch = RdgQueueWriteBatch::with_backend(backend);
            begin_queue_write_batch(&mut batch, &context.device);
            {
                let writes = RdgQueueWrites::new(&batch);
                writes.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &aborted,
                    layout,
                    extent,
                );
            }
            batch.release_attempt();

            assert_eq!(
                submit_and_read_rgba8_texture(&context.device, &context.queue, &texture, extent),
                sentinel,
                "aborted texture write leaked into the next submission"
            );
        }
    }

    #[test]
    fn submitted_queue_writes_execute_before_graph_commands() {
        const SENTINEL: [u8; 16] = [0x44; 16];
        const SUBMITTED: [u8; 16] = [0xD8; 16];
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        for backend in [
            RdgQueueWriteBackend::UnifiedStagingBelt,
            RdgQueueWriteBackend::DeferredQueueWrites,
        ] {
            let target = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RDG submitted queue-write target"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            context.queue.write_buffer(&target, 0, &SENTINEL);
            flush_queue(&context.device, &context.queue);

            let readback = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RDG submitted queue-write readback"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut storage = GraphStorage::new();
            storage.queue_write_batch = RdgQueueWriteBatch::with_backend(backend);
            let arena = FrameArena::new();
            let mut graph = RenderGraph::new(&mut storage, &arena);
            graph.compile_topology();
            begin_queue_write_batch(&mut graph.storage.queue_write_batch, &context.device);
            RdgQueueWrites::new(&graph.storage.queue_write_batch)
                .write_unmanaged_buffer(&target, 0, &SUBMITTED);

            let mut encoder = graph.storage.queue_write_batch.take_unified_encoder();
            encoder.copy_buffer_to_buffer(&target, 0, &readback, 0, 16);
            graph
                .submit_command_buffer(&context.queue, encoder.finish())
                .expect("empty graph submission should accept its queue writes");

            assert_eq!(
                map_read_buffer(&context.device, &readback),
                SUBMITTED,
                "{backend:?} graph commands observed the destination before transactional uploads"
            );
        }
    }

    #[test]
    fn nested_buffer_write_preserves_queue_write_buffer_view_drop_order() {
        const OUTER: [u8; 16] = [0x59; 16];
        const NESTED: [u8; 4] = [0xE3; 4];
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        for backend in [
            RdgQueueWriteBackend::UnifiedStagingBelt,
            RdgQueueWriteBackend::DeferredQueueWrites,
        ] {
            let target = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RDG nested queue-write target"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mut batch = RdgQueueWriteBatch::with_backend(backend);
            begin_queue_write_batch(&mut batch, &context.device);
            let writes = RdgQueueWrites::new(&batch);
            let result = writes.with_unmanaged_buffer_write(
                &target,
                0,
                wgpu::BufferSize::new(16).expect("non-zero test write"),
                |mut outer| {
                    outer.copy_from_slice(&OUTER);
                    writes.write_unmanaged_buffer(&target, 4, &NESTED);
                    91_u32
                },
            );
            assert_eq!(result, Some(91));
            let encoder = batch.take_unified_encoder();
            batch.prepare_submission();
            batch.flush_pending_queue_writes(&context.queue);
            context.queue.submit([encoder.finish()]);
            batch.mark_submitted();

            assert_eq!(
                submit_and_read_buffer(&context.device, &context.queue, &target, 16),
                OUTER,
                "{backend:?} outer write_buffer_with must be ordered after writes nested in its callback"
            );
        }
    }

    #[test]
    fn panicking_buffer_fill_is_unmapped_and_not_recorded() {
        const SENTINEL: [u8; 16] = [0x6A; 16];
        const ABORTED: [u8; 16] = [0xF4; 16];
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        let target = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RDG panicking buffer-fill target"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        context.queue.write_buffer(&target, 0, &SENTINEL);
        flush_queue(&context.device, &context.queue);

        let mut batch = RdgQueueWriteBatch::new();
        begin_queue_write_batch(&mut batch, &context.device);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let writes = RdgQueueWrites::new(&batch);
            let _: Option<()> = writes.with_unmanaged_buffer_write(
                &target,
                0,
                wgpu::BufferSize::new(16).expect("non-zero test write"),
                |mut upload| {
                    upload.copy_from_slice(&ABORTED);
                    panic!("intentional queue-write fill panic");
                },
            );
        }));
        assert!(panic.is_err());
        batch.release_attempt();

        assert_eq!(
            submit_and_read_buffer(&context.device, &context.queue, &target, 16),
            SENTINEL,
            "panicking buffer fill recorded a transactional upload"
        );
    }

    #[test]
    fn caught_buffer_fill_panic_allows_same_attempt_to_submit_later_writes() {
        const SENTINEL: [u8; 32] = [0x31; 32];
        const PANICKED: [u8; 16] = [0xF1; 16];
        const SUBMITTED: [u8; 16] = [0x71; 16];
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        for backend in [
            RdgQueueWriteBackend::UnifiedStagingBelt,
            RdgQueueWriteBackend::DeferredQueueWrites,
        ] {
            let target = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RDG recovered buffer-fill target"),
                size: 32,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            context.queue.write_buffer(&target, 0, &SENTINEL);
            flush_queue(&context.device, &context.queue);

            let mut batch = RdgQueueWriteBatch::with_backend(backend);
            begin_queue_write_batch(&mut batch, &context.device);
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let writes = RdgQueueWrites::new(&batch);
                let _: Option<()> = writes.with_unmanaged_buffer_write(
                    &target,
                    0,
                    wgpu::BufferSize::new(16).expect("non-zero test write"),
                    |mut upload| {
                        upload.copy_from_slice(&PANICKED);
                        panic!("intentional recoverable queue-write fill panic");
                    },
                );
            }));
            assert!(panic.is_err());

            RdgQueueWrites::new(&batch).write_unmanaged_buffer(&target, 16, &SUBMITTED);
            let encoder = batch.take_unified_encoder();
            batch.prepare_submission();
            batch.flush_pending_queue_writes(&context.queue);
            context.queue.submit([encoder.finish()]);
            batch.mark_submitted();
            batch.release_attempt();

            let readback = submit_and_read_buffer(&context.device, &context.queue, &target, 32);
            assert_eq!(
                &readback[..16],
                &SENTINEL[..16],
                "a panicking fill was incorrectly recorded before unwinding"
            );
            assert_eq!(
                &readback[16..],
                &SUBMITTED,
                "a caught fill panic poisoned later writes in the same attempt"
            );
        }
    }

    #[test]
    fn recalled_chunks_from_a_released_belt_cannot_enter_a_later_attempt() {
        const FIRST: [u8; 16] = [0x82; 16];
        const ABORTED: [u8; 16] = [0xE2; 16];
        const FINAL: [u8; 16] = [0x42; 16];
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        let target = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RDG recalled-chunk isolation target"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut batch = RdgQueueWriteBatch::with_backend(RdgQueueWriteBackend::UnifiedStagingBelt);

        begin_queue_write_batch(&mut batch, &context.device);
        RdgQueueWrites::new(&batch).write_unmanaged_buffer(&target, 0, &FIRST);
        let first_encoder = batch.take_unified_encoder();
        batch.prepare_submission();
        batch.flush_pending_queue_writes(&context.queue);
        context.queue.submit([first_encoder.finish()]);
        batch.mark_submitted();
        batch.release_attempt();

        // The first attempt's asynchronous recall may still target the old
        // belt channel when this aborted attempt forces the belt to be replaced.
        begin_queue_write_batch(&mut batch, &context.device);
        RdgQueueWrites::new(&batch).write_unmanaged_buffer(&target, 0, &ABORTED);
        batch.release_attempt();
        context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("old staging-belt recall poll failed");

        begin_queue_write_batch(&mut batch, &context.device);
        RdgQueueWrites::new(&batch).write_unmanaged_buffer(&target, 0, &FINAL);
        let final_encoder = batch.take_unified_encoder();
        batch.prepare_submission();
        batch.flush_pending_queue_writes(&context.queue);
        context.queue.submit([final_encoder.finish()]);
        batch.mark_submitted();
        batch.release_attempt();

        assert_eq!(
            submit_and_read_buffer(&context.device, &context.queue, &target, 16),
            FINAL,
            "an old staging-belt callback contaminated a later attempt"
        );
    }

    #[test]
    fn submitted_texture_write_accepts_unaligned_rows_on_all_backends() {
        const WIDTH: u32 = 3;
        const HEIGHT: u32 = 2;
        const LAYERS: u32 = 2;
        const DENSE_ROW_BYTES: usize = (WIDTH * 4) as usize;
        const SOURCE_OFFSET: usize = 4;
        const SOURCE_ROW_BYTES: usize = 20;
        const SOURCE_ROWS_PER_IMAGE: usize = 3;
        const SOURCE_IMAGE_BYTES: usize = SOURCE_ROW_BYTES * SOURCE_ROWS_PER_IMAGE;
        const SOURCE_BYTES: usize =
            SOURCE_OFFSET + SOURCE_IMAGE_BYTES + SOURCE_ROW_BYTES + DENSE_ROW_BYTES;
        let expected_rows = std::array::from_fn::<[u8; DENSE_ROW_BYTES], 4, _>(|row| {
            std::array::from_fn(|column| {
                u8::try_from(row * DENSE_ROW_BYTES + column).expect("small texture fixture index")
            })
        });
        let mut data = [0xEE_u8; SOURCE_BYTES];
        for (source_offset, row) in [
            SOURCE_OFFSET,
            SOURCE_OFFSET + SOURCE_ROW_BYTES,
            SOURCE_OFFSET + SOURCE_IMAGE_BYTES,
            SOURCE_OFFSET + SOURCE_IMAGE_BYTES + SOURCE_ROW_BYTES,
        ]
        .into_iter()
        .zip(&expected_rows)
        {
            data[source_offset..source_offset + DENSE_ROW_BYTES].copy_from_slice(row);
        }
        let extent = wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: LAYERS,
        };
        let context = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("shared headless GPU context required");
        for backend in [
            RdgQueueWriteBackend::UnifiedStagingBelt,
            RdgQueueWriteBackend::DeferredQueueWrites,
        ] {
            let texture = context.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("RDG unaligned-row texture-write target"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Uint,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let mut storage = GraphStorage::new();
            storage.queue_write_batch = RdgQueueWriteBatch::with_backend(backend);
            let arena = FrameArena::new();
            let mut graph = RenderGraph::new(&mut storage, &arena);
            graph.compile_topology();
            begin_queue_write_batch(&mut graph.storage.queue_write_batch, &context.device);
            RdgQueueWrites::new(&graph.storage.queue_write_batch).write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data,
                wgpu::TexelCopyBufferLayout {
                    offset: SOURCE_OFFSET as u64,
                    bytes_per_row: Some(SOURCE_ROW_BYTES as u32),
                    rows_per_image: Some(SOURCE_ROWS_PER_IMAGE as u32),
                },
                extent,
            );
            let encoder = graph.storage.queue_write_batch.take_unified_encoder();
            graph
                .submit_command_buffer(&context.queue, encoder.finish())
                .expect("empty graph submission should accept its texture write");

            let readback =
                submit_and_read_rgba8_texture(&context.device, &context.queue, &texture, extent);
            let readback_row_bytes = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
            for (row_index, expected) in expected_rows.iter().enumerate() {
                let offset = row_index * readback_row_bytes;
                assert_eq!(
                    &readback[offset..offset + DENSE_ROW_BYTES],
                    expected,
                    "{backend:?} changed texture row {row_index}"
                );
            }
        }
    }

    fn unavailable_asset_snapshot() -> AssetTextureSnapshot {
        AssetTextureSnapshot {
            texture_handle: myth_assets::TextureHandle::system_reserved(9),
            image_handle: myth_assets::ImageHandle::default(),
            texture_version: 1,
            texture_identity: 11,
            image_version: 2,
            image_identity: 22,
            logical_version: 3,
            extent: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            format: wgpu::TextureFormat::Rgba8Unorm,
            dimension: wgpu::TextureDimension::D2,
            view_dimension: wgpu::TextureViewDimension::D2,
            mip_count: 1,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            generate_mipmaps: false,
        }
    }

    #[test]
    fn buffer_binding_key_tracks_logical_range() {
        let base = BindGroupKey::new(17);
        let make_key = |binding, offset, size| {
            let mut key = base.clone();
            push_buffer_binding_identity(&mut key, binding, 23, offset, size);
            key
        };
        let small = make_key(3, 0, wgpu::BufferSize::new(256));
        let same = make_key(3, 0, wgpu::BufferSize::new(256));
        let other_slot = make_key(4, 0, wgpu::BufferSize::new(256));
        let large = make_key(3, 0, wgpu::BufferSize::new(512));
        let shifted = make_key(3, 256, wgpu::BufferSize::new(256));
        let whole = make_key(3, 0, None);

        assert_eq!(small, same);
        assert_ne!(small, other_slot);
        assert_ne!(small, large);
        assert_ne!(small, shifted);
        assert_ne!(small, whole);
    }

    #[test]
    fn eager_external_imports_resolve_graph_lifetime_owners() {
        let Ok(context) = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            4,
            4,
            None,
        )) else {
            return;
        };
        let texture = context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Eager External Lifetime Texture"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = Tracked::new(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let buffer = Tracked::new(context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Eager External Lifetime Buffer"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }));
        let expected_view_id = view.id();
        let expected_buffer_id = buffer.id();

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut pool = TransientPool::new();
        {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let texture_id = graph.import_external_texture(
                "Eager_External_Texture",
                TextureDesc::new_2d(
                    4,
                    4,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::TEXTURE_BINDING,
                ),
                &view,
            );
            let buffer_id = graph.import_external_buffer(
                "Eager_External_Buffer",
                BufferDesc::new(256, wgpu::BufferUsages::STORAGE),
                &buffer,
            );

            let histories = HistoryRegistry::new();
            let persistent_buffers = PersistentBufferRegistry::new();
            let persistent_buffer_tokens = rustc_hash::FxHashMap::default();
            let persistent_buffer_resolver =
                PersistentBufferResolver::new(&persistent_buffers, &persistent_buffer_tokens);
            #[cfg(debug_assertions)]
            let logical_access_validation = test_access_validator(
                graph.storage.resource_attempt(),
                &[texture_id.erase(), buffer_id.erase()],
                graph.storage.resources.len(),
            );
            #[cfg(debug_assertions)]
            let _logical_access_scope = logical_access_validation.enter_pass(0);
            let views = ViewResolver {
                resource_attempt: graph.storage.resource_attempt(),
                resources: &graph.storage.resources,
                pool: &mut pool,
                #[cfg(debug_assertions)]
                logical_access_validation: &logical_access_validation,
                persistent_resources: &histories,
                persistent_buffers: persistent_buffer_resolver,
                asset_textures: graph.storage.asset_texture_imports.resolver(),
                scene_buffers: graph.storage.scene_buffer_imports.resolver(),
            };

            assert_eq!(
                views
                    .try_get_tracked_texture_view(texture_id)
                    .expect("eager external texture must resolve")
                    .id(),
                expected_view_id
            );
            assert_eq!(views.get_tracked_buffer(buffer_id).id(), expected_buffer_id);
            graph.finish();
        }

        assert_eq!(view.id(), expected_view_id);
        assert_eq!(buffer.id(), expected_buffer_id);
    }

    #[test]
    fn resolver_rejects_stale_and_wrong_class_ids_before_indexing() {
        let arena = FrameArena::new();
        let mut storage = GraphStorage::new();
        let stale = {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            graph.register_texture(
                "Stale",
                super::super::types::TextureDesc::new_2d(
                    1,
                    1,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::TEXTURE_BINDING,
                ),
                false,
            )
        };

        let mut graph = RenderGraph::new(&mut storage, &arena);
        let current = graph.register_texture(
            "Current",
            super::super::types::TextureDesc::new_2d(
                1,
                1,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            false,
        );
        let attempt = graph.storage.resource_attempt();

        let stale_failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            resolve_texture_resource(&graph.storage.resources, attempt, stale);
        }));
        assert!(stale_failure.is_err());

        let wrong_class = super::super::types::BufferNodeId::from_erased(current.erase());
        let class_failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            resolve_buffer_resource(&graph.storage.resources, attempt, wrong_class);
        }));
        assert!(class_failure.is_err());
    }

    #[cfg(debug_assertions)]
    #[test]
    fn view_resolver_requires_the_exact_declared_ssa_id_before_alias_resolution() {
        let arena = FrameArena::new();
        let mut storage = GraphStorage::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let original = graph.register_texture(
            "DeclaredOriginal",
            TextureDesc::new_2d(
                1,
                1,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            false,
        );
        let alias = graph.create_alias(original, "UndeclaredAlias");
        assert_eq!(
            graph.storage.resources[alias.index() as usize].alias_of,
            Some(original.erase())
        );

        let histories = HistoryRegistry::new();
        let persistent_buffers = PersistentBufferRegistry::new();
        let persistent_buffer_tokens = rustc_hash::FxHashMap::default();
        let persistent_buffer_resolver =
            PersistentBufferResolver::new(&persistent_buffers, &persistent_buffer_tokens);
        let mut pool = TransientPool::new();
        let logical_access_validation = test_access_validator(
            graph.storage.resource_attempt(),
            &[original.erase()],
            graph.storage.resources.len(),
        );
        let _logical_access_scope = logical_access_validation.enter_pass(0);
        let views = ViewResolver {
            resource_attempt: graph.storage.resource_attempt(),
            resources: &graph.storage.resources,
            pool: &mut pool,
            logical_access_validation: &logical_access_validation,
            persistent_resources: &histories,
            persistent_buffers: persistent_buffer_resolver,
            asset_textures: graph.storage.asset_texture_imports.resolver(),
            scene_buffers: graph.storage.scene_buffer_imports.resolver(),
        };

        assert!(!views.is_resource_allocated(original));
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = views.is_resource_allocated(alias);
        }));
        assert!(failure.is_err());
    }

    #[test]
    fn unavailable_asset_import_is_unallocated_and_has_no_sub_view() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let asset = graph.import_asset_texture("Unavailable_Asset", unavailable_asset_snapshot());
        let import = graph.storage.resources[asset.index() as usize]
            .asset_texture_import_id()
            .unwrap();
        let asset_textures = graph.storage.asset_texture_imports.resolver();
        let scene_buffers = graph.storage.scene_buffer_imports.resolver();
        asset_textures.materialize(import, AssetTextureMaterialization::unavailable());

        let histories = HistoryRegistry::new();
        let persistent_buffers = PersistentBufferRegistry::new();
        let persistent_buffer_tokens = rustc_hash::FxHashMap::default();
        let persistent_buffer_resolver =
            PersistentBufferResolver::new(&persistent_buffers, &persistent_buffer_tokens);
        let mut pool = TransientPool::new();
        #[cfg(debug_assertions)]
        let logical_access_validation = test_access_validator(
            graph.storage.resource_attempt(),
            &[asset.erase()],
            graph.storage.resources.len(),
        );
        #[cfg(debug_assertions)]
        let _logical_access_scope = logical_access_validation.enter_pass(0);
        let views = ViewResolver {
            resource_attempt: graph.storage.resource_attempt(),
            resources: &graph.storage.resources,
            pool: &mut pool,
            #[cfg(debug_assertions)]
            logical_access_validation: &logical_access_validation,
            persistent_resources: &histories,
            persistent_buffers: persistent_buffer_resolver,
            asset_textures,
            scene_buffers,
        };

        assert!(!views.is_resource_allocated(asset));
        assert!(!is_graph_resource_allocated(
            &graph.storage.resources,
            graph.storage.resource_attempt(),
            &histories,
            persistent_buffer_resolver,
            asset_textures,
            scene_buffers,
            asset,
        ));
        assert!(views.try_get_tracked_texture_view(asset).is_none());
        assert!(views.get_sub_view(asset, &SubViewKey::default()).is_none());
    }
}
