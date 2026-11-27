//! Frame Composer
//!
//! `FrameComposer` orchestrates the entire rendering pipeline for a single
//! frame using the Declarative Render Graph (RDG). All GPU work — compute
//! pre-processing, shadow mapping, scene rendering, post-processing, and
//! custom user hooks — flows through a single unified RDG.
//!
//! # Resource Ownership (Explicit Wiring)
//!
//! The Composer registers the late-bound external presentation output and an
//! optional one-shot capture target. Scene-level transient resources
//! (`Scene_Color_HDR`, `Scene_Depth`, LDR intermediates, MSAA attachments,
//! specular MRT, etc.) are created by their **producer passes** inside
//! `add_to_graph()`. Each pass returns typed outputs carrying `TextureNodeId`
//! values that the Composer threads to downstream consumers; the
//! [`GraphBlackboard`] exposes only the explicit cursor handed to custom
//! hooks.
//!
//! # Rendering Architecture
//!
//! The diagram shows the simplified main-colour flow; optional effects and
//! side branches are omitted.
//!
//! ```text
//! ┌────────────────────────────────────────────────────────────────┐
//! │                    Unified RDG Pipeline                        │
//! │                                                                │
//! │  HighFidelity:                                                 │
//! │  IBL → Shadow → Prepass → SSAO → Opaque →                    │
//! │  SSSS → Skybox → TransmissionCopy → Transparent →             │
//! │  [Before Hooks] →                                             │
//! │  [Bloom_System: Extract → DS_1..N → US_N..0 → Composite] →   │
//! │  ToneMap → FXAA ┬→ Present → Terminal overlays → [After]     │
//! │                 └→ Optional one-shot capture                   │
//! │                                                                │
//! │  BasicForward:                                                 │
//! │  IBL → Shadow → Skybox(prepare) →                             │
//! │  SimpleForward → [Before] ┬→ Present → Overlays → [After]    │
//! │                           └→ Optional one-shot capture         │
//! └────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Example
//!
//! ```ignore
//! let ui_pass = &mut ui_pass;
//! renderer.begin_frame(scene, camera, assets, time)?
//!     .add_custom_pass(HookStage::AfterPostProcess, move |rdg, bb| {
//!         let new_surface = rdg.add_pass("UI_Pass", |builder| {
//!             let out = builder.mutate_texture(bb.surface_out, "Surface_With_UI");
//!             (UiPassNode { pass: ui_pass, target_tex: out }, out)
//!         });
//!         GraphBlackboard { surface_out: new_surface, ..bb }
//!     })
//!     .render();
//! ```

use crate::core::binding::GlobalBindGroupCache;
use crate::core::gpu::{
    AssetTextureSnapshot, BufferUploadContext, CubeSourceType, GlobalStateKey,
    GlobalStatePhysicalFailure, GlobalStateResolver, MipmapRequestResolver, Tracked,
};
use crate::core::view::ViewTarget;
use crate::core::{GpuDrivenCapabilities, ResourceManager, WgpuContext};
use crate::graph::ExtractedScene;
use crate::graph::RdgSurfaceAcquireFailure;
use crate::graph::RenderState;
use crate::graph::core::ClusteredScreenBindings;
use crate::graph::core::GraphStorage;
#[cfg(feature = "rdg_bench_support")]
use crate::graph::core::RdgDetailPhase;
#[cfg(feature = "3dgs")]
use crate::graph::core::gaussian::GaussianFrameResolver;
#[cfg(feature = "3dgs")]
use crate::graph::core::graph::FrameOwnerResolver;
use crate::graph::core::graph::{
    FrameConfig, PersistentBufferGraphMaterializationFailure, PersistentBufferUploadPreparer,
};
use crate::graph::core::scene_submission::{
    SceneSubmissionKey, SceneSubmissionPlanId, SceneSubmissionResolver,
};
use crate::graph::core::{
    BufferDesc, BufferNodeId, CustomPassHook, ExecuteContext, FrameArena,
    GlobalStateMaterializationFailure, GlobalStateSources, GraphBlackboard, HistoryRegistry,
    HookDepthRequirement, HookStage, PersistentBufferRegistry, PersistentBufferResolver,
    PrepareContext, RdgCommandEncodingFailure, RdgComposerAttemptGuard, RdgDiagnosticsRecorder,
    RdgFramePhase, RdgGpuDrivenFailure, RdgGpuDrivenPolicySnapshot,
    RdgPostSubmitPublicationFailure, RdgQueueWrites, RdgRenderTargetKind,
    RdgRenderWorldRebuildReason, RdgResourceMaterializationFailure, RdgSceneSubmissionBackend,
    RdgSceneSubmissionFamily, RdgSceneSubmissionSelectionReason, RenderGraph,
    SceneBufferMaterializationFailure, SceneBufferSources, SceneDrawPrepareContext, TextureDesc,
    TextureNodeId, TransientPool, ViewResolver,
};
use crate::graph::extracted::SceneFeatures;
use crate::graph::frame::{RenderFrame, RenderKey, RenderLists, ShadowLightInstance};
use crate::graph::gpu_driven_policy::{
    GpuDrivenAutoDecision, GpuDrivenAutoDecisionReason, GpuDrivenAutoPolicy, GpuDrivenCoarseGate,
    GpuDrivenExactWorkload, GpuDrivenFamilyMask, GpuDrivenPolicyDomainKey,
};
use crate::graph::gpu_scene::{
    GPU_SCENE_INSTANCE_CASTS_SHADOW, GPU_SCENE_INSTANCE_MAIN_PREPASS, GPU_SCENE_INSTANCE_SHADOW_2D,
    GPU_SCENE_INSTANCE_SHADOW_CUBE, GpuScene, GpuSceneMultiBinCommitFailure,
    GpuSceneMultiBinPreflightFailure, GpuSceneMultiBinProjection, GpuSceneSelectionRejection,
};
use crate::graph::gpu_scene_submission::{
    GpuSceneMultiBinFamilyPreparePlan, GpuSceneRenderFeature, GpuSceneSubmissionFinalizeFailure,
    GpuSceneSubmissionTarget, finalize_gpu_scene_multi_bin_family,
};
#[cfg(feature = "3dgs")]
use crate::graph::passes::gaussian_splatting::{
    GaussianNativeLightingInput, GaussianPresentationSubmission, GaussianWorksetSubmission,
    MgsTargetCommit,
};
use crate::graph::passes::gpu_scene::{
    GPU_SCENE_CULL_WORKGROUP_SIZE, GPU_SCENE_INDEXED_ARGUMENT_SIZE,
    GPU_SCENE_VISIBLE_INSTANCE_SIZE, GpuSceneCullFeature, GpuSceneCullViewDescriptor,
    GpuSceneMultiBinCullDescriptor, GpuSceneTableSetPatchOutput, add_gpu_scene_table_set_patch,
};
use crate::graph::passes::ibl_compute::EnvironmentCacheSnapshot;
use crate::graph::passes::shadow::ShadowSubmissions;
use crate::graph::passes::skybox::{ProceduralSkyboxInputs, TextureSkyboxInput};
use crate::graph::passes::utils::add_msaa_resolve_pass;
use crate::graph::passes::world_marker::stage_world_marker_snapshot;
use crate::graph::passes::{
    AtmosphereFeature, BloomFeature, CasFeature, ClusteredLightingFeature, ClusteredLightingInputs,
    EnvironmentCacheFeature, EquirectToCubeFeature, FxaaFeature, HelperFeature, HelperMeshFeature,
    HiZFeature, IblComputeFeature, MipmapFeature, MsaaSyncFeature, OpaqueFeature, OutlineFeature,
    PrepassFeature, PresentFeature, ShadowFeature, SimpleForwardFeature, SkyboxFeature,
    SsaoFeature, SsgiFeature, SsrFeature, SsssFeature, TaaFeature, ToneMappingFeature,
    TransmissionCopyFeature, TransparentFeature, WorldMarkerFeature,
};
#[cfg(feature = "3dgs")]
use crate::graph::passes::{GaussianShadowRasterFeature, GaussianSplattingFeature};
use crate::pipeline::{PipelineCache, ShaderCompilationOptions, ShaderManager, ShaderSource};
use crate::renderer::FrameTime;
use crate::settings::{GpuDrivenMode, OpaqueDepthMode, RendererSettings};
use myth_assets::AssetServer;
use myth_resources::texture::TextureSource;
use myth_scene::background::BackgroundMapping;
use myth_scene::camera::RenderCamera;
use smallvec::SmallVec;

use crate::core::frame_readback::FrameReadbackQueue;

/// Select the depth/Hi-Z pair exposed after late scene passes.
///
/// The non-MSAA active depth is sampleable. Temporal resolve replaces it with
/// unjittered coverage; marker or transparent writes can advance it further.
/// Canonical Hi-Z no longer describes any of these replacement depth versions.
/// MSAA active depth is a separate render-attachment-only texture and cannot be
/// sampled without an explicit resolve/copy, so hooks keep the canonical
/// single-sample depth and its matching Hi-Z.
#[inline]
fn publish_post_transparent_depth(
    is_msaa: bool,
    canonical_depth: TextureNodeId,
    active_depth: TextureNodeId,
    canonical_hiz: Option<TextureNodeId>,
) -> (TextureNodeId, Option<TextureNodeId>) {
    if is_msaa {
        (canonical_depth, canonical_hiz)
    } else if active_depth == canonical_depth {
        (active_depth, canonical_hiz)
    } else {
        (active_depth, None)
    }
}

/// Keep the optional depth cursor and its derived Hi-Z cursor coherent after
/// one custom hook.
///
/// Blackboard options describe current availability, rather than fields in a
/// patch. A hook may therefore clear depth explicitly. When it does, or when
/// it advances depth while returning the exact previous Hi-Z ID, the old
/// derived resource is visibly stale and must not reach the next hook.
#[inline]
fn normalize_hook_cursor(
    previous_scene_depth: Option<TextureNodeId>,
    previous_scene_hiz: Option<TextureNodeId>,
    mut current: GraphBlackboard,
) -> GraphBlackboard {
    if current.scene_depth.is_none()
        || (current.scene_depth != previous_scene_depth && current.scene_hiz == previous_scene_hiz)
    {
        current.scene_hiz = None;
    }
    current
}

#[inline]
#[track_caller]
fn require_before_post_process_scene_color(scene_color: Option<TextureNodeId>) -> TextureNodeId {
    scene_color.expect("BeforePostProcess hook chain must publish scene_color")
}

fn present_then_reconfigure_if_needed<T>(
    output: T,
    reconfigure_after_present: bool,
    present: impl FnOnce(T),
    reconfigure: impl FnOnce(),
) {
    present(output);
    if reconfigure_after_present {
        reconfigure();
    }
}

pub(crate) struct ViewAttempt<'a>(pub(crate) Option<&'a mut crate::view::ViewInstance>);

impl ViewAttempt<'_> {
    fn as_mut(&mut self) -> Option<&mut crate::view::ViewInstance> {
        self.0.as_deref_mut()
    }
}

impl Drop for ViewAttempt<'_> {
    fn drop(&mut self) {
        if let Some(view) = self.0.as_mut() {
            view.abandon();
        }
    }
}

pub struct ComposerContext<'a, S = crate::scene_input::SceneInput<'a>> {
    pub wgpu_ctx: &'a mut WgpuContext,
    pub(crate) frame_readback: &'a mut FrameReadbackQueue,
    pub resource_manager: &'a mut ResourceManager,
    #[cfg(feature = "terrain")]
    pub(crate) terrain: crate::terrain::TerrainView<'a>,
    pub pipeline_cache: &'a mut PipelineCache,
    pub shader_manager: &'a mut ShaderManager,

    pub extracted_scene: &'a mut ExtractedScene,
    pub render_state: &'a RenderState,
    pub renderer_settings: &'a RendererSettings,
    pub clustered_lighting_enabled: bool,

    pub global_bind_group_cache: &'a mut GlobalBindGroupCache,

    /// CPU-only per-view draw intents and active render views.
    pub render_lists: &'a mut RenderLists,

    // External scene data
    pub scene: S,
    pub(crate) view_poses: &'a mut super::view_pose::ViewPoseHistory,
    pub(crate) view_instance: ViewAttempt<'a>,
    pub(crate) show_helpers: bool,
    pub(crate) target_generation: u64,
    pub(crate) submitted_output: &'a mut Option<crate::view::ViewOutput>,
    pub camera: RenderCamera,
    pub assets: &'a AssetServer,
    pub frame_time: FrameTime,

    pub graph_storage: &'a mut GraphStorage,
    pub(crate) rdg_diagnostics: &'a RdgDiagnosticsRecorder,
    #[cfg(feature = "rdg_bench_support")]
    pub(crate) rdg_gpu_timings: &'a mut crate::graph::core::RdgGpuTimingRecorder,
    pub transient_pool: &'a mut TransientPool,
    pub history_registry: &'a mut HistoryRegistry,
    pub(crate) persistent_buffer_registry: &'a mut PersistentBufferRegistry,
    pub(crate) gpu_scene: &'a mut GpuScene,
    pub(crate) gpu_scene_cull: &'a mut GpuSceneCullFeature,
    pub(crate) gpu_scene_render: &'a mut GpuSceneRenderFeature,
    pub(crate) gpu_driven_policy: &'a mut GpuDrivenAutoPolicy,
    // pub sampler_registry: &'a mut SamplerRegistry,
    pub frame_arena: &'a FrameArena,

    // ─── RDG Features ────────────────────────────────────────────────────
    // Post-processing
    pub fxaa_pass: &'a mut FxaaFeature,
    pub outline_pass: &'a mut OutlineFeature,
    pub outline_mask_pass: &'a mut PrepassFeature,
    pub outline_scene_depth_pass: &'a mut PrepassFeature,
    pub taa_pass: &'a mut TaaFeature,
    pub cas_pass: &'a mut CasFeature,
    pub tone_map_pass: &'a mut ToneMappingFeature,
    pub present_pass: &'a mut PresentFeature,
    pub frame_capture_present_pass: &'a mut PresentFeature,
    pub bloom_pass: &'a mut BloomFeature,
    pub ssao_pass: &'a mut SsaoFeature,
    pub hiz_pass: &'a mut HiZFeature,
    pub ssgi_pass: &'a mut SsgiFeature,
    pub ssr_pass: &'a mut SsrFeature,
    // Scene rendering
    pub prepass: &'a mut PrepassFeature,
    pub post_taa_depth_prepass: &'a mut PrepassFeature,
    pub opaque_pass: &'a mut OpaqueFeature,
    pub skybox_pass: &'a mut SkyboxFeature,
    pub transparent_pass: &'a mut TransparentFeature,
    pub transmission_copy_pass: &'a mut TransmissionCopyFeature,
    pub simple_forward_pass: &'a mut SimpleForwardFeature,
    pub(crate) world_marker_base_pass: &'a mut WorldMarkerFeature,
    pub(crate) world_marker_overlay_pass: &'a mut WorldMarkerFeature,
    pub(crate) helper_pass: &'a mut HelperFeature,
    pub(crate) helper_mesh_pass: &'a mut HelperMeshFeature,
    pub ssss_pass: &'a mut SsssFeature,
    pub msaa_sync_pass: &'a mut MsaaSyncFeature,

    // Shadow + Compute
    pub shadow_pass: &'a mut ShadowFeature,
    pub environment_cache: &'a mut EnvironmentCacheFeature,
    pub equirect_to_cube_pass: &'a mut EquirectToCubeFeature,
    pub ibl_pass: &'a mut IblComputeFeature,
    pub atmosphere_pass: &'a mut AtmosphereFeature,
    pub clustered_lighting_pass: &'a mut ClusteredLightingFeature,
    pub mipmap_pass: &'a mut MipmapFeature,

    #[cfg(feature = "3dgs")]
    // Gaussian Splatting
    pub gaussian_splatting_pass: &'a mut GaussianSplattingFeature,
    #[cfg(feature = "3dgs")]
    pub gaussian_shadow_raster_pass: &'a mut GaussianShadowRasterFeature,

    // Debug view (compile-time gated)
    #[cfg(feature = "debug_view")]
    pub debug_view_pass: &'a mut crate::graph::passes::DebugViewFeature,
}

pub struct GraphBuilderContext<'a, 'g> {
    /// Renderer-managed graph build view. Hooks may declare resources and
    /// passes, but `FrameComposer` retains compilation authority until every
    /// hook has completed.
    pub graph: &'g mut RenderGraph<'a>,
    pub frame_config: &'g FrameConfig,
    scene_local_light_count: u32,
}

impl GraphBuilderContext<'_, '_> {
    #[inline]
    pub(crate) fn new<'a, 'g>(
        graph: &'g mut RenderGraph<'a>,
        frame_config: &'g FrameConfig,
        scene_local_light_count: u32,
    ) -> GraphBuilderContext<'a, 'g> {
        GraphBuilderContext {
            graph,
            frame_config,
            scene_local_light_count,
        }
    }

    #[cfg(feature = "rdg_inspector")]
    pub fn with_group<F, R>(&mut self, group_name: &'static str, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.graph.push_group(group_name);
        let result = f(self);
        self.graph.pop_group();
        result
    }

    /// Zero-cost fallback when the inspector is disabled.
    #[cfg(not(feature = "rdg_inspector"))]
    #[inline]
    pub fn with_group<F, R>(&mut self, _group_name: &'static str, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        f(self)
    }

    /// Returns the logical descriptor of an RDG buffer visible to the current
    /// graph build. User hooks can use this to size derived transient buffers
    /// without reaching into renderer internals.
    #[inline]
    #[must_use]
    pub fn buffer_desc(&self, id: BufferNodeId) -> BufferDesc {
        self.graph.buffer_desc(id)
    }

    /// Returns the extracted CPU local-light count for the current frame.
    /// This is the authoritative emptiness check for local-light hooks; the
    /// imported storage buffer may still be a one-slot dummy allocation.
    #[inline]
    #[must_use]
    pub const fn scene_local_light_count(&self) -> u32 {
        self.scene_local_light_count
    }
}

#[derive(Debug, Clone, Copy)]
enum TextureSkyboxSourcePlan {
    Asset {
        owner_plan: crate::graph::asset_texture_batch::AssetTextureBatchId,
        snapshot: AssetTextureSnapshot,
    },
    Attachment {
        source: TextureSource,
        logical_version: u64,
    },
}

#[derive(Debug, Clone, Copy)]
enum TextureSkyboxSourceRequest {
    Asset(crate::graph::asset_texture_batch::AssetTextureBatchId),
    Attachment {
        source: TextureSource,
        logical_version: u64,
    },
}

#[inline]
fn skybox_mapping_accepts(
    mapping: BackgroundMapping,
    view_dimension: wgpu::TextureViewDimension,
) -> bool {
    matches!(
        (mapping, view_dimension),
        (BackgroundMapping::Cube, wgpu::TextureViewDimension::Cube)
            | (
                BackgroundMapping::Equirectangular | BackgroundMapping::Planar,
                wgpu::TextureViewDimension::D2
            )
    )
}

#[inline]
fn filterable_asset_texture_supported(
    device: &wgpu::Device,
    snapshot: AssetTextureSnapshot,
) -> bool {
    let features = snapshot
        .format
        .guaranteed_format_features(device.features());
    features
        .flags
        .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
        && features.allowed_usages.contains(snapshot.usage)
}

#[inline]
fn asset_world_marker_atlas_supported(
    device: &wgpu::Device,
    snapshot: AssetTextureSnapshot,
) -> bool {
    snapshot.view_dimension == wgpu::TextureViewDimension::D2
        && filterable_asset_texture_supported(device, snapshot)
}

#[derive(Clone, Copy)]
pub struct GpuLightBuffers {
    pub light_metadata: BufferNodeId,
    pub light_storage: BufferNodeId,
    pub indirect_count_buffer: Option<BufferNodeId>,
}

fn import_scene_lighting(
    ctx: &mut GraphBuilderContext<'_, '_>,
    extracted_scene: &ExtractedScene,
) -> GpuLightBuffers {
    GpuLightBuffers {
        light_metadata: ctx.graph.import_scene_light_metadata_buffer(
            "Scene_Local_Light_Metadata",
            &extracted_scene.local_light_metadata_buffer,
        ),
        light_storage: ctx.graph.import_scene_light_storage_buffer(
            "Scene_Local_Lights",
            &extracted_scene.local_light_storage_buffer,
        ),
        indirect_count_buffer: None,
    }
}

type TransparentOrderProvider<'a> = Box<
    dyn for<'view> FnOnce(
            Option<&'view myth_scene::Scene>,
            crate::ExtractedTransparentOrderView<'view>,
        ) -> crate::TransparentOrderCohort
        + 'a,
>;

/// Frame Composer
///
/// Holds all context references needed to render a single frame and provides
/// a fluent API for injecting custom RDG passes via hooks.
///
pub struct FrameComposer<'a, S = crate::scene_input::SceneInput<'a>> {
    transparent_order: Option<crate::TransparentOrderCohort>,
    transparent_order_provider: Option<TransparentOrderProvider<'a>>,
    transparent_companions: Vec<crate::TransparentCompanion>,
    opaque_replacements: Vec<crate::OpaqueDrawReplacementCohort>,
    ctx: ComposerContext<'a, S>,
    frame_config: FrameConfig,
    #[allow(clippy::type_complexity)]
    gpu_local_light_hook: Option<
        Box<dyn for<'g> FnMut(&mut GraphBuilderContext<'a, 'g>) -> Option<GpuLightBuffers> + 'a>,
    >,
    hooks: smallvec::SmallVec<[(HookStage, HookDepthRequirement, Option<CustomPassHook<'a>>); 4]>,
    #[cfg(test)]
    forced_surface_acquisition_failure: Option<RdgSurfaceAcquireFailure>,
    // Declared last so hook captures and every other Composer field are
    // released before the terminal attempt snapshot is published.
    _attempt_guard: RdgComposerAttemptGuard<'a>,
}

fn classify_surface_acquisition_failure(
    result: &wgpu::CurrentSurfaceTexture,
) -> Option<RdgSurfaceAcquireFailure> {
    match result {
        wgpu::CurrentSurfaceTexture::Timeout => Some(RdgSurfaceAcquireFailure::Timeout),
        wgpu::CurrentSurfaceTexture::Occluded => Some(RdgSurfaceAcquireFailure::Occluded),
        wgpu::CurrentSurfaceTexture::Outdated => Some(RdgSurfaceAcquireFailure::Outdated),
        wgpu::CurrentSurfaceTexture::Lost => Some(RdgSurfaceAcquireFailure::Lost),
        wgpu::CurrentSurfaceTexture::Validation => Some(RdgSurfaceAcquireFailure::Validation),
        wgpu::CurrentSurfaceTexture::Success(_) | wgpu::CurrentSurfaceTexture::Suboptimal(_) => {
            None
        }
    }
}

#[derive(Clone, Copy)]
enum RenderTargetFormatContract {
    /// Swap-chain textures may expose the configured sRGB view over the
    /// corresponding linear physical format.
    SurfaceViewFamily,
    /// Headless textures declare no alternate view formats, so their physical
    /// format must exactly match the logical graph descriptor.
    Exact,
}

#[inline]
fn render_target_matches_desc(
    texture: &wgpu::Texture,
    desc: TextureDesc,
    format_contract: RenderTargetFormatContract,
) -> bool {
    render_target_metadata_matches_desc(
        wgpu::Extent3d {
            width: texture.width(),
            height: texture.height(),
            depth_or_array_layers: texture.depth_or_array_layers(),
        },
        texture.mip_level_count(),
        texture.sample_count(),
        texture.dimension(),
        texture.format(),
        desc,
        format_contract,
    )
}

#[inline]
fn render_target_metadata_matches_desc(
    size: wgpu::Extent3d,
    mip_level_count: u32,
    sample_count: u32,
    dimension: wgpu::TextureDimension,
    format: wgpu::TextureFormat,
    desc: TextureDesc,
    format_contract: RenderTargetFormatContract,
) -> bool {
    let format_matches = match format_contract {
        RenderTargetFormatContract::SurfaceViewFamily => {
            format.add_srgb_suffix() == desc.format.add_srgb_suffix()
        }
        RenderTargetFormatContract::Exact => format == desc.format,
    };
    size == desc.size
        && mip_level_count == desc.mip_level_count
        && sample_count == desc.sample_count
        && dimension == desc.dimension
        && format_matches
}

#[inline]
fn gpu_scene_binding_sized_buffer_supported(
    limits: &wgpu::Limits,
    size: Option<u64>,
    max_binding_size: u64,
) -> bool {
    size.is_some_and(|size| size != 0 && size <= limits.max_buffer_size && size <= max_binding_size)
}

#[inline]
fn checked_align_up_u64(value: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
}

/// Device-independent workload facts for one M7.4 multi-bin view family.
///
/// The four table sizes are the exact logical images requested from the
/// persistent-buffer registry. `visible_view_stride_bytes` is the authority's
/// already storage-aligned packed partition span for one view. Keeping this
/// hand-off `Copy` lets capability selection stay a pure preflight: it neither
/// mutates the GPU Scene authority nor allocates graph resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuSceneMultiBinWorkloadFacts {
    pub(crate) instance_table_bytes: u64,
    pub(crate) geometry_table_bytes: u64,
    pub(crate) material_table_bytes: u64,
    pub(crate) batch_table_bytes: u64,
    pub(crate) instance_slot_span: u32,
    pub(crate) batch_slot_span: u32,
    pub(crate) active_bin_count: u32,
    pub(crate) visible_view_stride_bytes: u64,
    pub(crate) view_count: u32,
}

// These are the fixed CPU/WGSL records consumed by the M7.4 Cull layout.
// Keep the constants beside the capability contract until the production
// composer owns the descriptor and can source them from the shared ABI types.
const GPU_SCENE_MULTI_BIN_ACTIVE_BATCH_SIZE: u64 = 16;
const GPU_SCENE_MULTI_BIN_VIEW_PARAM_SIZE: u64 = 96;
const GPU_SCENE_MULTI_BIN_DOMAIN_UNIFORM_SIZE: u64 = 32;
const GPU_SCENE_MULTI_BIN_BINDING_COUNT: u32 = 7;
const GPU_SCENE_MULTI_BIN_STORAGE_BINDING_COUNT: u32 = 6;

/// Validate the complete portable M7.4 Cull/Draw resource envelope without
/// creating a buffer, node, pipeline, or authority revision.
///
/// All four persistent tables are storage-table ABIs, so each member must be
/// legal both as a physical buffer and as one storage binding. The current Cull
/// shader binds Instance and Batch directly; applying the same contract to
/// Geometry and Material preserves a coherent four-table capability tier for
/// their downstream consumers.
#[inline]
pub(crate) fn gpu_scene_multi_bin_workload_supported(
    capabilities: &GpuDrivenCapabilities,
    facts: GpuSceneMultiBinWorkloadFacts,
) -> bool {
    if !capabilities.supports_indirect_primitives()
        || facts.instance_slot_span == 0
        || facts.batch_slot_span == 0
        || facts.active_bin_count == 0
        || facts.active_bin_count > facts.batch_slot_span
        || facts.view_count == 0
        || facts.visible_view_stride_bytes == 0
        || facts.visible_view_stride_bytes > u64::from(u32::MAX)
    {
        return false;
    }

    let limits = capabilities.device_limits();
    let storage_alignment = u64::from(limits.min_storage_buffer_offset_alignment);
    if storage_alignment == 0
        || !facts
            .visible_view_stride_bytes
            .is_multiple_of(storage_alignment)
        || !facts
            .visible_view_stride_bytes
            .is_multiple_of(GPU_SCENE_VISIBLE_INSTANCE_SIZE)
    {
        return false;
    }

    // Use the same u32 index domain as WGSL before widening to bytes. This
    // rejects a view-major sparse argument index that would wrap even if its
    // eventual u64 allocation happened to fit the device limit.
    let Some(argument_record_count) = facts.batch_slot_span.checked_mul(facts.view_count) else {
        return false;
    };
    let Some(visible_bytes) = facts
        .visible_view_stride_bytes
        .checked_mul(u64::from(facts.view_count))
    else {
        return false;
    };
    let Some(argument_bytes) =
        u64::from(argument_record_count).checked_mul(GPU_SCENE_INDEXED_ARGUMENT_SIZE)
    else {
        return false;
    };
    let Some(active_batch_bytes) =
        u64::from(facts.active_bin_count).checked_mul(GPU_SCENE_MULTI_BIN_ACTIVE_BATCH_SIZE)
    else {
        return false;
    };
    let Some(view_param_bytes) =
        u64::from(facts.view_count).checked_mul(GPU_SCENE_MULTI_BIN_VIEW_PARAM_SIZE)
    else {
        return false;
    };
    let workgroups_x = facts
        .instance_slot_span
        .max(facts.active_bin_count)
        .div_ceil(GPU_SCENE_CULL_WORKGROUP_SIZE);

    let max_storage_binding = limits.max_storage_buffer_binding_size;
    let max_uniform_binding = limits.max_uniform_buffer_binding_size;
    let uniform_alignment = u64::from(limits.min_uniform_buffer_offset_alignment);
    let Some(view_param_offset) = checked_align_up_u64(active_batch_bytes, storage_alignment)
    else {
        return false;
    };
    let Some(domain_uniform_offset) = view_param_offset
        .checked_add(view_param_bytes)
        .and_then(|end| checked_align_up_u64(end, uniform_alignment))
    else {
        return false;
    };
    let Some(cull_parameter_bytes) =
        domain_uniform_offset.checked_add(GPU_SCENE_MULTI_BIN_DOMAIN_UNIFORM_SIZE)
    else {
        return false;
    };
    if cull_parameter_bytes > limits.max_buffer_size {
        return false;
    }
    let persistent_table_bytes = [
        facts.instance_table_bytes,
        facts.geometry_table_bytes,
        facts.material_table_bytes,
        facts.batch_table_bytes,
    ];
    // The coherent Patch transaction uses one concatenated mapped staging
    // buffer so its four member copies share one publication gate. Validate
    // that physical allocation here; checking each destination alone would
    // allow prepare to exceed `max_buffer_size` on a cold/full replay.
    let Some(coherent_patch_bytes) = persistent_table_bytes
        .iter()
        .try_fold(0u64, |total, &size| total.checked_add(size))
    else {
        return false;
    };
    if coherent_patch_bytes > limits.max_buffer_size {
        return false;
    }
    let transient_storage_bytes = [
        visible_bytes,
        argument_bytes,
        active_batch_bytes,
        view_param_bytes,
    ];

    // Portable multi-bin indirect records always keep `first_instance = 0`.
    // Exact visible subranges are selected through Group 2 instead, so this
    // tier deliberately has no `INDIRECT_FIRST_INSTANCE` feature dependency.
    persistent_table_bytes.into_iter().all(|size| {
        gpu_scene_binding_sized_buffer_supported(limits, Some(size), max_storage_binding)
    }) && transient_storage_bytes.into_iter().all(|size| {
        gpu_scene_binding_sized_buffer_supported(limits, Some(size), max_storage_binding)
    }) && gpu_scene_binding_sized_buffer_supported(
        limits,
        Some(GPU_SCENE_MULTI_BIN_DOMAIN_UNIFORM_SIZE),
        max_uniform_binding,
    ) && limits.max_bind_groups >= 4
        && limits.max_bindings_per_bind_group >= GPU_SCENE_MULTI_BIN_BINDING_COUNT
        && limits.max_storage_buffers_per_shader_stage >= GPU_SCENE_MULTI_BIN_STORAGE_BINDING_COUNT
        && limits.max_uniform_buffers_per_shader_stage >= 1
        && limits.max_compute_invocations_per_workgroup >= GPU_SCENE_CULL_WORKGROUP_SIZE
        && limits.max_compute_workgroup_size_x >= GPU_SCENE_CULL_WORKGROUP_SIZE
        && limits.max_compute_workgroup_size_y >= 1
        && limits.max_compute_workgroup_size_z >= 1
        && workgroups_x <= limits.max_compute_workgroups_per_dimension
        && facts.view_count <= limits.max_compute_workgroups_per_dimension
}

#[inline]
fn gpu_scene_multi_bin_family_supported(
    capabilities: &GpuDrivenCapabilities,
    projection: GpuSceneMultiBinProjection,
    view_count: usize,
) -> bool {
    if view_count == 0 {
        return true;
    }
    let Ok(view_count) = u32::try_from(view_count) else {
        return false;
    };
    let tables = projection.table_set;
    gpu_scene_multi_bin_workload_supported(
        capabilities,
        GpuSceneMultiBinWorkloadFacts {
            instance_table_bytes: tables.instance_logical_bytes,
            geometry_table_bytes: tables.geometry_logical_bytes,
            material_table_bytes: tables.material_logical_bytes,
            batch_table_bytes: tables.batch_logical_bytes,
            instance_slot_span: tables.instance_slot_span,
            batch_slot_span: tables.batch_slot_span,
            active_bin_count: projection.bin_count,
            visible_view_stride_bytes: tables.visible_view_stride,
            view_count,
        },
    )
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct GpuSceneShadowFamilyWorkload {
    d2_view_count: usize,
    cube_view_count: usize,
}

/// Count the exact packed Cull families without allocating a Shadow snapshot.
/// The point-light classification intentionally mirrors `ShadowFeature::extract`.
fn gpu_scene_shadow_family_workload(
    render_lists: &RenderLists,
    extracted_scene: &ExtractedScene,
) -> GpuSceneShadowFamilyWorkload {
    let mut workload = GpuSceneShadowFamilyWorkload::default();
    for view in &render_lists.active_views {
        let ViewTarget::ShadowLight { light_id, .. } = view.target else {
            continue;
        };
        let is_point = extracted_scene
            .lights
            .get(view.light_buffer_index)
            .is_some_and(|light| light.id == light_id && light.uses_cube_shadow());
        if is_point {
            workload.cube_view_count += 1;
        } else {
            workload.d2_view_count += 1;
        }
    }
    workload
}

#[inline]
const fn auto_selection_reason(
    reason: GpuDrivenAutoDecisionReason,
) -> RdgSceneSubmissionSelectionReason {
    match reason {
        GpuDrivenAutoDecisionReason::SmallWorkload => {
            RdgSceneSubmissionSelectionReason::AutoSmallWorkload
        }
        GpuDrivenAutoDecisionReason::CostModel => RdgSceneSubmissionSelectionReason::AutoCostModel,
        GpuDrivenAutoDecisionReason::Hysteresis => {
            RdgSceneSubmissionSelectionReason::AutoHysteresis
        }
        GpuDrivenAutoDecisionReason::LowConfidence => {
            RdgSceneSubmissionSelectionReason::AutoLowConfidence
        }
    }
}

#[inline]
fn selected_family_backend(
    selected: bool,
    selected_members: u32,
    total_members: u32,
    has_work: bool,
) -> RdgSceneSubmissionBackend {
    if !has_work {
        return RdgSceneSubmissionBackend::Inactive;
    }
    if !selected {
        return RdgSceneSubmissionBackend::CpuDirect;
    }
    if selected_members < total_members {
        RdgSceneSubmissionBackend::Hybrid
    } else {
        RdgSceneSubmissionBackend::GpuDriven
    }
}

/// Families whose complete semantic CPU domain is represented by the exact
/// retained GPU recipe. This is stronger than merely selecting a family: Auto
/// may retain only high-reuse cohorts and must keep the complement on CPU.
#[inline]
fn complete_gpu_family_ownership(
    selected_families: GpuDrivenFamilyMask,
    projection: Option<GpuSceneMultiBinProjection>,
    synopsis: crate::graph::gpu_driven_policy::GpuDrivenWorkloadSynopsis,
) -> GpuDrivenFamilyMask {
    let Some(projection) = projection else {
        return GpuDrivenFamilyMask::empty();
    };
    let mut complete = GpuDrivenFamilyMask::empty();
    if selected_families.contains(GpuDrivenFamilyMask::MAIN_PREPASS)
        && projection.candidate_count == synopsis.opaque_item_count
    {
        complete.insert(GpuDrivenFamilyMask::MAIN_PREPASS);
    }
    if projection.covers_complete_shadow_domain {
        complete |=
            selected_families & (GpuDrivenFamilyMask::SHADOW_2D | GpuDrivenFamilyMask::SHADOW_CUBE);
    }
    complete
}

fn gpu_scene_capability_families(
    capabilities: &GpuDrivenCapabilities,
    projection: GpuSceneMultiBinProjection,
    shadows: GpuSceneShadowFamilyWorkload,
) -> GpuDrivenFamilyMask {
    let mut families = GpuDrivenFamilyMask::empty();
    if gpu_scene_multi_bin_family_supported(capabilities, projection, 1) {
        families.insert(GpuDrivenFamilyMask::MAIN_PREPASS);
    }
    if shadows.d2_view_count != 0
        && gpu_scene_multi_bin_family_supported(capabilities, projection, shadows.d2_view_count)
    {
        families.insert(GpuDrivenFamilyMask::SHADOW_2D);
    }
    if shadows.cube_view_count != 0
        && gpu_scene_multi_bin_family_supported(capabilities, projection, shadows.cube_view_count)
    {
        families.insert(GpuDrivenFamilyMask::SHADOW_CUBE);
    }
    families
}

#[inline]
#[cfg(test)]
fn resolve_gpu_scene_shadow_ownership(
    mode: GpuDrivenMode,
    has_shadow_work: bool,
    covers_complete_domain: bool,
    workload_supported: bool,
) -> Result<bool, RdgGpuDrivenFailure> {
    if mode == GpuDrivenMode::Off || !has_shadow_work {
        return Ok(false);
    }
    if !covers_complete_domain {
        return if mode == GpuDrivenMode::Required {
            Err(RdgGpuDrivenFailure::UnsupportedShadowDomain)
        } else {
            Ok(false)
        };
    }
    if !workload_supported {
        return if mode == GpuDrivenMode::Required {
            Err(RdgGpuDrivenFailure::WorkloadExceedsDeviceLimits)
        } else {
            Ok(false)
        };
    }
    Ok(true)
}

const fn selection_failure_reason(reason: GpuSceneSelectionRejection) -> RdgGpuDrivenFailure {
    match reason {
        GpuSceneSelectionRejection::Skinned => RdgGpuDrivenFailure::SkinnedGeometry,
        GpuSceneSelectionRejection::MorphTargets => RdgGpuDrivenFailure::MorphTargets,
        GpuSceneSelectionRejection::InstancedVertexAttributes => {
            RdgGpuDrivenFailure::InstancedVertexAttributes
        }
        GpuSceneSelectionRejection::IncompatibleMaterial => {
            RdgGpuDrivenFailure::IncompatibleMaterial
        }
        GpuSceneSelectionRejection::NonIndexed => RdgGpuDrivenFailure::NonIndexedGeometry,
        GpuSceneSelectionRejection::EmptyIndexBuffer => RdgGpuDrivenFailure::EmptyIndexBuffer,
        GpuSceneSelectionRejection::EmptyVertexBuffers => RdgGpuDrivenFailure::EmptyVertexBuffers,
        GpuSceneSelectionRejection::UnsupportedTopology => RdgGpuDrivenFailure::UnsupportedTopology,
        GpuSceneSelectionRejection::NonFiniteTransform => RdgGpuDrivenFailure::NonFiniteTransform,
        GpuSceneSelectionRejection::NonInvertibleTransform => {
            RdgGpuDrivenFailure::NonInvertibleTransform
        }
        GpuSceneSelectionRejection::NonFiniteBounds => RdgGpuDrivenFailure::NonFiniteBounds,
        GpuSceneSelectionRejection::ConflictingGeometryEpoch => {
            RdgGpuDrivenFailure::ConflictingGeometryEpoch
        }
        GpuSceneSelectionRejection::ConflictingMaterialEpoch => {
            RdgGpuDrivenFailure::ConflictingMaterialEpoch
        }
        GpuSceneSelectionRejection::GenerationExhausted => RdgGpuDrivenFailure::GenerationExhausted,
        GpuSceneSelectionRejection::DuplicateInstance => RdgGpuDrivenFailure::DuplicateInstance,
        GpuSceneSelectionRejection::TooManyCandidates => RdgGpuDrivenFailure::TooManyCandidates,
    }
}

#[inline]
const fn multi_bin_preflight_failure_reason(
    reason: GpuSceneMultiBinPreflightFailure,
) -> RdgGpuDrivenFailure {
    match reason {
        GpuSceneMultiBinPreflightFailure::Domain(reason) => selection_failure_reason(reason),
        GpuSceneMultiBinPreflightFailure::RenderWorldDrift => {
            RdgGpuDrivenFailure::SubmissionDescriptorDrift
        }
        GpuSceneMultiBinPreflightFailure::InvalidVisibleStride
        | GpuSceneMultiBinPreflightFailure::InvalidStorageAlignment
        | GpuSceneMultiBinPreflightFailure::LayoutOverflow => {
            RdgGpuDrivenFailure::WorkloadExceedsDeviceLimits
        }
    }
}

#[inline]
fn record_gpu_scene_recipe_diagnostics(diagnostics: &RdgDiagnosticsRecorder, gpu_scene: &GpuScene) {
    let stats = gpu_scene.recipe_stats();
    diagnostics.update_render_world(|snapshot| {
        snapshot.gpu_members_reused = stats.members_reused;
        snapshot.gpu_members_examined = stats.members_examined;
        snapshot.gpu_members_updated = stats.members_updated;
        snapshot.gpu_members_rebuilt = stats.members_rebuilt;
        snapshot.retained_bytes = snapshot
            .retained_bytes
            .saturating_add(u64::try_from(stats.retained_bytes).unwrap_or(u64::MAX));
        if stats.full_rebuild_reason.is_some() && snapshot.rebuild_reason.is_none() {
            snapshot.rebuild_reason = Some(RdgRenderWorldRebuildReason::ConsumerRevisionGap);
        }
    });
}

#[inline]
const fn multi_bin_commit_failure_reason(
    reason: GpuSceneMultiBinCommitFailure,
) -> RdgGpuDrivenFailure {
    match reason {
        GpuSceneMultiBinCommitFailure::StalePreflight
        | GpuSceneMultiBinCommitFailure::SceneDrift => {
            RdgGpuDrivenFailure::SubmissionDescriptorDrift
        }
    }
}

const fn finalize_failure_reason(reason: GpuSceneSubmissionFinalizeFailure) -> RdgGpuDrivenFailure {
    match reason {
        GpuSceneSubmissionFinalizeFailure::DescriptorDrift => {
            RdgGpuDrivenFailure::SubmissionDescriptorDrift
        }
        GpuSceneSubmissionFinalizeFailure::RepresentativeDrift => {
            RdgGpuDrivenFailure::RepresentativeDrift
        }
        GpuSceneSubmissionFinalizeFailure::GeometryUnavailable => {
            RdgGpuDrivenFailure::GeometryUnavailable
        }
        GpuSceneSubmissionFinalizeFailure::GeometryDrift => RdgGpuDrivenFailure::GeometryDrift,
        GpuSceneSubmissionFinalizeFailure::MaterialUnavailable => {
            RdgGpuDrivenFailure::MaterialUnavailable
        }
        GpuSceneSubmissionFinalizeFailure::MaterialDrift => RdgGpuDrivenFailure::MaterialDrift,
        GpuSceneSubmissionFinalizeFailure::GlobalStateUnavailable => {
            RdgGpuDrivenFailure::GlobalStateUnavailable
        }
        GpuSceneSubmissionFinalizeFailure::UnsupportedMaterialState => {
            RdgGpuDrivenFailure::UnsupportedMaterialState
        }
        GpuSceneSubmissionFinalizeFailure::BatchPublicationRejected => {
            RdgGpuDrivenFailure::ImmutableBatchPublicationRejected
        }
    }
}

fn outline_screen_bounds(
    scene: &crate::graph::extracted::ExtractedScene,
    lists: &crate::graph::frame::RenderLists,
    camera: &RenderCamera,
    width: u32,
    height: u32,
) -> [f32; 4] {
    let full = [0.0, 0.0, width as f32, height as f32];
    if lists.outline.is_empty() {
        return full;
    }
    let view_projection = camera.unjittered_projection * camera.view_matrix;
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for intent in &lists.outline {
        let Some(source) = lists.extracted_source(intent.source) else {
            return full;
        };
        let item = &scene.render_items[source.index()];
        // CPU bounds may not tightly track vertex shader deformation. The mask
        // still uses the real deformation; conservatively search the full grid.
        if item
            .item_shader_features
            .contains(crate::graph::extracted::ItemShaderFeatures::HAS_SKINNING)
            || item.geometry_has_morph_targets
            || item.geometry_has_instanced_attributes
            || !item.world_aabb.is_finite()
        {
            return full;
        }
        let min = item.world_aabb.min;
        let max = item.world_aabb.max;
        for x in [min.x, max.x] {
            for y in [min.y, max.y] {
                for z in [min.z, max.z] {
                    let clip = view_projection * glam::Vec4::new(x, y, z, 1.0);
                    if !clip.is_finite() || clip.w <= 0.00001 || clip.z > clip.w {
                        return full;
                    }
                    let ndc = clip.truncate() / clip.w;
                    let px = (ndc.x * 0.5 + 0.5) * width as f32;
                    let py = (0.5 - ndc.y * 0.5) * height as f32;
                    bounds[0] = bounds[0].min(px);
                    bounds[1] = bounds[1].min(py);
                    bounds[2] = bounds[2].max(px);
                    bounds[3] = bounds[3].max(py);
                }
            }
        }
    }
    bounds
}

#[allow(private_bounds)]
impl<'a, S: crate::scene_input::ComposerScene> FrameComposer<'a, S> {
    /// Creates a new frame composer.
    pub(crate) fn new(ctx: ComposerContext<'a, S>, size: (u32, u32)) -> Self {
        let frame_config = FrameConfig {
            width: size.0,
            height: size.1,
            depth_format: ctx.wgpu_ctx.depth_format,
            msaa_samples: ctx.wgpu_ctx.msaa_samples,
            surface_format: ctx.wgpu_ctx.surface_view_format,
            hdr_format: crate::HDR_TEXTURE_FORMAT,
        };

        Self {
            _attempt_guard: RdgComposerAttemptGuard::new(ctx.rdg_diagnostics),
            ctx,
            frame_config,
            gpu_local_light_hook: None,
            transparent_order: None,
            transparent_order_provider: None,
            transparent_companions: Vec::new(),
            opaque_replacements: Vec::new(),
            hooks: smallvec::SmallVec::new(),
            #[cfg(test)]
            forced_surface_acquisition_failure: None,
        }
    }

    /// Test-only acquisition seam. It exercises the exact early-return path
    /// without requiring a platform window surface to fail nondeterministically.
    #[cfg(test)]
    pub(crate) fn with_forced_surface_acquisition_failure(
        mut self,
        reason: RdgSurfaceAcquireFailure,
    ) -> Self {
        self.forced_surface_acquisition_failure = Some(reason);
        self
    }

    /// Adds transparent draws of the published meshes for this view.
    ///
    /// Copies the request list. Stale, unavailable, hidden, duplicate and
    /// non-blended entries never draw. Only Blend and BlendMask materials
    /// without transmission are admitted. The ordinary draw is retained.
    /// The ordering provider identifies the additional draw by its source
    /// node and geometry with the companion's material handle.
    #[must_use]
    pub fn with_transparent_companions(mut self, companions: &[crate::TransparentCompanion]) -> Self {
        self.transparent_companions.extend_from_slice(companions);
        self
    }

    /// Install an already ordered application cohort for this view only.
    /// A scene mismatch is rejected before any GPU preparation. Invisible or
    /// stale leaf/material/geometry identities never enter the accepted stream.
    #[must_use]
    pub fn with_transparent_order(mut self, cohort: crate::TransparentOrderCohort) -> Self {
        assert!(
            self.transparent_order_provider.is_none(),
            "transparent ordering already has a provider"
        );
        assert_eq!(
            cohort.scene_id,
            self.ctx.scene.id(),
            "transparent cohort belongs to another scene"
        );
        self.transparent_order = Some(cohort);
        self
    }

    /// Generate a cohort once, after this view's ordinary Cull and physical
    /// preparation have accepted its transparent commands. The provider sees
    /// the published Scene and sealed material ordering facts; it cannot make
    /// a hidden, stale or unavailable draw live. It runs at most once after
    /// target acquisition and draw preparation; encoding/submission may still
    /// fail afterward. Mutually exclusive with an eagerly supplied cohort.
    #[must_use]
    pub fn with_transparent_order_provider<F>(self, provider: F) -> Self
    where
        F: for<'view> FnOnce(crate::TransparentOrderView<'view>) -> crate::TransparentOrderCohort
            + 'a,
    {
        self.set_transparent_order_provider(Box::new(move |scene, view| {
            provider(crate::TransparentOrderView {
                scene: scene.expect("transparent ordering providers require a live publication"),
                camera: view.camera,
                draws: view.draws,
            })
        }))
    }

    pub(crate) fn with_extracted_transparent_order_provider<F>(self, provider: F) -> Self
    where
        F: for<'view> FnOnce(
                crate::ExtractedTransparentOrderView<'view>,
            ) -> crate::TransparentOrderCohort
            + 'a,
    {
        self.set_transparent_order_provider(Box::new(move |_, view| provider(view)))
    }

    fn set_transparent_order_provider(mut self, provider: TransparentOrderProvider<'a>) -> Self {
        assert!(
            self.transparent_order.is_none() && self.transparent_order_provider.is_none(),
            "transparent ordering already configured"
        );
        self.transparent_order_provider = Some(provider);
        self
    }

    /// Register a view-local opaque color replacement. The custom pass must
    /// run at BeforeOpaque, check ExecuteContext::can_encode_opaque_replacement,
    /// encode all replacement draws, and then confirm that ticket. Unsupported
    /// GPU-owned cohorts and frames with auxiliary opaque MRTs stay ordinary.
    /// Nodes, picking, shadows and source ownership stay intact. The default
    /// retains native prepass draws; explicit depth-only ownership defers them
    /// with an exact native depth fallback when no replacement confirms.
    #[must_use]
    pub fn with_opaque_draw_replacement(
        mut self,
        cohort: crate::OpaqueDrawReplacementCohort,
    ) -> Self {
        assert_eq!(
            cohort.scene_id,
            self.ctx.scene.id(),
            "opaque replacement belongs to another scene"
        );
        assert!(
            self.ctx.wgpu_ctx.render_path.supports_post_processing()
                && self.frame_config.msaa_samples == 1,
            "opaque replacements require HighFidelity single-sample attachments"
        );
        self.opaque_replacements.push(cohort);
        self
    }

    /// Returns a reference to the wgpu device.
    #[inline]
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.ctx.wgpu_ctx.device
    }

    /// Returns a reference to the resource manager.
    ///
    /// Useful for user-land passes that need to resolve engine resources
    /// (e.g. texture handles) before the RDG prepare phase.
    #[inline]
    #[must_use]
    pub fn resource_manager(&self) -> &ResourceManager {
        self.ctx.resource_manager
    }

    /// Registers a custom pass hook that will be invoked during graph building.
    ///
    /// The closure receives a mutable reference to the [`RenderGraph`] and
    /// the [`GraphBlackboard`] containing the frame's well-known resource slots.
    /// It must return an (optionally updated) [`GraphBlackboard`] — the Rust
    /// type system enforces that every hook path returns a valid blackboard.
    /// Hooks are build-only: they may inspect the graph and declare resources
    /// or passes, while `FrameComposer` compiles the completed topology after
    /// every hook has returned.
    /// [`HookStage::BeforePostProcess`] runs on both render paths; BasicForward
    /// supplies its completed LDR scene colour and no built-in depth or Hi-Z.
    ///
    /// Hooks registered with [`HookStage::AfterPostProcess`] run after all
    /// built-in post-processing (Bloom, ToneMap, FXAA) and are typically used
    /// for UI rendering.
    ///
    /// # Example
    ///
    /// ```ignore
    /// composer
    ///     .add_custom_pass(HookStage::AfterPostProcess, |rdg, bb| {
    ///         let new_surface = rdg.add_pass("MyPass", |builder| {
    ///             let out = builder.mutate_texture(bb.surface_out, "Surface_MyPass");
    ///             (MyPassNode { target: out }, out)
    ///         });
    ///         GraphBlackboard { surface_out: new_surface, ..bb }
    ///     })
    ///     .render();
    /// ```
    #[inline]
    #[must_use]
    pub fn add_custom_pass<F>(self, stage: HookStage, hook: F) -> Self
    where
        F: FnOnce(&mut RenderGraph<'a>, GraphBlackboard) -> GraphBlackboard + 'a,
    {
        self.add_custom_pass_with_depth(stage, HookDepthRequirement::OutputGrid, hook)
    }

    /// Color-only and UI hooks can request `None` to avoid post-TAA depth work.
    #[must_use]
    pub fn add_custom_pass_with_depth<F>(
        mut self,
        stage: HookStage,
        depth: HookDepthRequirement,
        hook: F,
    ) -> Self
    where
        F: FnOnce(&mut RenderGraph<'a>, GraphBlackboard) -> GraphBlackboard + 'a,
    {
        assert!(
            !matches!(
                stage,
                HookStage::BeforeOpaque
                    | HookStage::BeforeTransparent
                    | HookStage::AfterTransparentDepth(_)
            ) || self.ctx.wgpu_ctx.render_path.supports_post_processing(),
            "transparent hooks require the HighFidelity render path"
        );
        assert!(
            !matches!(stage, HookStage::AfterTransparentDepth(_))
                || self.frame_config.msaa_samples == 1,
            "transparent sort-depth hooks require single-sample attachments"
        );
        assert!(
            !matches!(stage, HookStage::BeforeOpaque) || self.frame_config.msaa_samples == 1,
            "before-opaque hooks require single-sample attachments"
        );
        assert!(
            depth != HookDepthRequirement::OpaqueDepthAttachment
                || stage == HookStage::BeforeOpaque,
            "incremental opaque depth attachments are only available before opaque"
        );
        self.hooks.push((stage, depth, Some(Box::new(hook))));
        self
    }

    /// Registers a hook that can inject an optional GPU-generated local-light
    /// track before clustered lighting and forward shading are wired.
    #[inline]
    #[must_use]
    pub fn inject_gpu_local_lights<F>(mut self, hook: F) -> Self
    where
        F: for<'g> FnMut(&mut GraphBuilderContext<'a, 'g>) -> Option<GpuLightBuffers> + 'a,
    {
        self.gpu_local_light_hook = Some(Box::new(hook));
        self
    }

    /// Executes the full rendering pipeline.
    ///
    /// In **windowed mode** the result is presented to the swap-chain surface.
    /// In **headless mode** the result is written to the offscreen render target
    /// (available for readback via
    /// [`Renderer::readback_pixels`](crate::Renderer::readback_pixels)).
    ///
    /// # Architecture
    ///
    /// Renderer-owned terrain streaming runs before logical compilation so
    /// the main and shadow views use the resident casters for this attempt.
    /// Stream uploads can remain resident if surface acquisition later fails.
    ///
    /// 1. **Build Logical RDG** — collect CPU draw intents, register resources,
    ///    wire passes, and run DPE/topological compilation
    /// 2. **Acquire Render Target** — wait for the swap-chain only after the
    ///    CPU graph is ready, then late-bind its physical view
    /// 3. **Materialize & Execute** — allocate transients, prepare, record, and
    ///    submit only when target acquisition succeeded
    /// 4. **Present** — present swap-chain (windowed only)
    ///
    /// Consumes `self`; the composer cannot be reused after render.
    pub fn render(self) {
        self.render_impl(None);
    }

    pub(crate) fn render_with_output(self) -> Option<crate::view::ViewOutput> {
        let mut output = None;
        self.render_impl(Some(&mut output));
        output
    }

    fn render_impl(mut self, view_output_receipt: Option<&mut Option<crate::view::ViewOutput>>) {
        let rdg_diagnostics = self.ctx.rdg_diagnostics;
        let view_format = self.ctx.wgpu_ctx.surface_view_format;

        // A missing target is known without waiting and should not spend CPU
        // building a graph. Surface availability itself is intentionally not
        // queried until logical compilation has completed.
        if self.ctx.wgpu_ctx.surface.is_none() && self.ctx.wgpu_ctx.headless_texture.is_none() {
            rdg_diagnostics.enter_phase(RdgFramePhase::AcquireTarget);
            if rdg_diagnostics.mark_no_render_target() {
                log::error!("No render target available (neither surface nor headless texture)");
            }
            return;
        }

        // A composer can be abandoned without consuming its published terrain
        // demand. Build the shadow views only after all resident casters are known.
        rdg_diagnostics.enter_phase(RdgFramePhase::Maintenance);
        #[cfg(feature = "terrain")]
        self.ctx.terrain.prepare(
            self.ctx.assets,
            self.ctx.frame_time,
            self.ctx.resource_manager,
            self.ctx.extracted_scene,
        );
        RenderFrame::prepare_views(
            self.ctx.extracted_scene,
            &self.ctx.camera,
            self.ctx.render_lists,
            self.ctx.wgpu_ctx.size(),
        );
        let extracted = &mut *self.ctx.extracted_scene;
        if let Some(companions) = self.ctx.scene.take_extracted_transparent_companions() {
            extracted.install_captured_transparent_companions(companions);
        } else {
            extracted.transparent_companions =
                extracted.capture_transparent_companions(self.ctx.assets, &self.transparent_companions);
        }
        let live_scene = self.ctx.scene.live_scene();
        let world_marker_batches =
            live_scene.map_or(&[][..], myth_scene::Scene::world_marker_batches);
        let helper_batches = live_scene.map_or(&[][..], myth_scene::Scene::helper_batches);

        // ━━━ 1. Build CPU-only Logical RDG ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        rdg_diagnostics.enter_phase(RdgFramePhase::Cull);

        // ━━━ 2a. Select backend ownership, then collect CPU intents ━━━━━━
        //
        // Reset retained intent/interner state before the pre-frustum
        // selector publishes its fixed-state representative. A selected GPU
        // batch then skips duplicate CPU opaque culling and source capture;
        // transparent and independently-fallback Shadow intents remain CPU-owned.
        self.ctx.render_lists.begin_intent_collection();

        // M7.5 keeps Off as a strict zero-planning baseline, preserves
        // Required as the all-or-nothing correctness oracle, and makes Auto a
        // submission-transactional family/cohort policy. Auto's cheap synopsis
        // may reject tiny/stable CPU workloads before O(N) preflight.
        let mode = self.ctx.renderer_settings.gpu_driven;
        #[cfg(feature = "terrain")]
        let mode = if self.ctx.extracted_scene.has_terrain_items() {
            if mode == GpuDrivenMode::Required {
                log::error!("terrain currently requires the Direct scene-submission backend");
                rdg_diagnostics.mark_gpu_driven_failed(RdgGpuDrivenFailure::UnsupportedRenderPath);
                return;
            }
            GpuDrivenMode::Off
        } else {
            mode
        };
        let is_high_fidelity = self.ctx.wgpu_ctx.render_path.supports_post_processing();
        let msaa_samples = self.ctx.wgpu_ctx.msaa_samples;
        let is_msaa = msaa_samples > 1;

        let ssao = self
            .ctx
            .scene
            .pass_settings()
            .ssao
            .as_deref()
            .filter(|_| is_high_fidelity);
        let ssao_enabled = ssao.is_some();
        self.ctx.extracted_scene.set_ssao_enabled(ssao_enabled);
        let ssgi_enabled = is_high_fidelity
            && self
                .ctx
                .extracted_scene
                .scene_variants
                .contains(SceneFeatures::USE_SSGI);
        let ssr_enabled = is_high_fidelity
            && self
                .ctx
                .extracted_scene
                .scene_variants
                .contains(SceneFeatures::USE_SSR);
        let needs_scene_hiz = ssgi_enabled || ssr_enabled;

        let needs_feature_id =
            is_high_fidelity && live_scene.is_some_and(|scene| scene.ssss.enabled);

        #[cfg(feature = "debug_view")]
        let (dbg_needs_normal, dbg_needs_velocity, ssr_trace_diagnostics) = {
            use crate::graph::render_state::DebugViewTarget;
            let target = DebugViewTarget::from_mode(self.ctx.camera.debug_view.mode);
            (
                target == DebugViewTarget::SceneNormal,
                target == DebugViewTarget::Velocity,
                target == DebugViewTarget::SsrTraceDebug,
            )
        };

        #[cfg(not(feature = "debug_view"))]
        let (dbg_needs_normal, dbg_needs_velocity, ssr_trace_diagnostics) = (false, false, false);

        // TAA is a path-effective capability, not just a camera request.
        // Keep this gate local even though Renderer already normalizes its
        // camera snapshot so no alternate construction path can plan history
        // that this topology will never import, resolve, or submit.
        let taa_enabled = is_high_fidelity && self.ctx.camera.aa_mode.is_taa();
        let needs_normal =
            ssao_enabled || ssgi_enabled || ssr_enabled || needs_feature_id || dbg_needs_normal;
        let needs_velocity = taa_enabled || ssgi_enabled || ssr_enabled || dbg_needs_velocity;
        // Built-in auxiliary attachments, prefilled custom depth and independent
        // MSAA depth can be decided before the GPU policy prices view reuse.
        let can_use_forward_depth = is_high_fidelity
            && self.ctx.renderer_settings.opaque_depth == OpaqueDepthMode::Auto
            && !is_msaa
            && !needs_normal
            && !needs_velocity
            && !self.ctx.shader_manager.has_template_overrides()
            && self
                .opaque_replacements
                .iter()
                .all(|cohort| cohort.owns_depth())
            && !self.hooks.iter().any(|(stage, requirement, _)| {
                *stage == HookStage::BeforeOpaque
                    && *requirement == HookDepthRequirement::OutputGrid
            });
        let mut synopsis = self.ctx.extracted_scene.gpu_driven_workload_synopsis();
        let mut gpu_scene_preflight = None;
        let mut selection_projection = None;
        let mut selected_families = GpuDrivenFamilyMask::empty();
        let mut shadow_workload = GpuSceneShadowFamilyWorkload::default();
        let mut selection_reason = match mode {
            GpuDrivenMode::Off => RdgSceneSubmissionSelectionReason::ModeOff,
            GpuDrivenMode::Required => RdgSceneSubmissionSelectionReason::Required,
            GpuDrivenMode::Auto => RdgSceneSubmissionSelectionReason::NotEvaluated,
        };
        let mut gpu_policy_submission_token = None;
        let mut policy_minimum_cohort_members = 0;
        let mut policy_exact_evaluated = false;
        let mut gpu_recipe_evaluated = false;

        #[cfg(feature = "rdg_bench_support")]
        let backend_selection_timing =
            rdg_diagnostics.detail_timer(RdgDetailPhase::GpuBackendSelection);
        match mode {
            // No capability query, shadow scan, policy lookup, preflight, or
            // GPU Scene state access is allowed in the CpuDirect baseline.
            GpuDrivenMode::Off => {}
            GpuDrivenMode::Required => {
                debug_assert!(self.ctx.extracted_scene.gpu_driven_facts_captured());
                policy_minimum_cohort_members = 1;
                policy_exact_evaluated = true;
                let capabilities = self.ctx.wgpu_ctx.gpu_driven_capabilities();
                if !capabilities.supports_indirect_primitives() {
                    rdg_diagnostics.mark_gpu_driven_failed(RdgGpuDrivenFailure::UnsupportedDevice);
                    return;
                }
                let storage_alignment = u64::from(
                    capabilities
                        .device_limits()
                        .min_storage_buffer_offset_alignment,
                );
                gpu_recipe_evaluated = true;
                let preflight = match self.ctx.gpu_scene.preflight_multi_bin_scene(
                    self.ctx.extracted_scene,
                    GPU_SCENE_VISIBLE_INSTANCE_SIZE,
                    storage_alignment,
                ) {
                    Ok(preflight) => preflight,
                    Err(reason) => {
                        record_gpu_scene_recipe_diagnostics(rdg_diagnostics, self.ctx.gpu_scene);
                        rdg_diagnostics
                            .mark_gpu_driven_failed(multi_bin_preflight_failure_reason(reason));
                        return;
                    }
                };
                let has_shadow_casters = self.ctx.gpu_scene.preflight_has_shadow_casters();
                if has_shadow_casters {
                    shadow_workload = gpu_scene_shadow_family_workload(
                        self.ctx.render_lists,
                        self.ctx.extracted_scene,
                    );
                    synopsis.shadow_2d_view_count =
                        u32::try_from(shadow_workload.d2_view_count).unwrap_or(u32::MAX);
                    synopsis.shadow_cube_view_count =
                        u32::try_from(shadow_workload.cube_view_count).unwrap_or(u32::MAX);
                }
                let has_shadow_work =
                    shadow_workload.d2_view_count != 0 || shadow_workload.cube_view_count != 0;
                if let Some(preflight) = preflight {
                    let capability_families = gpu_scene_capability_families(
                        capabilities,
                        preflight.projection,
                        shadow_workload,
                    );
                    if !capability_families.contains(GpuDrivenFamilyMask::MAIN_PREPASS) {
                        record_gpu_scene_recipe_diagnostics(rdg_diagnostics, self.ctx.gpu_scene);
                        rdg_diagnostics.mark_gpu_driven_failed(
                            RdgGpuDrivenFailure::WorkloadExceedsDeviceLimits,
                        );
                        return;
                    }
                    selected_families.insert(GpuDrivenFamilyMask::MAIN_PREPASS);
                    if has_shadow_work && !preflight.projection.covers_complete_shadow_domain {
                        record_gpu_scene_recipe_diagnostics(rdg_diagnostics, self.ctx.gpu_scene);
                        rdg_diagnostics
                            .mark_gpu_driven_failed(RdgGpuDrivenFailure::UnsupportedShadowDomain);
                        return;
                    }
                    if shadow_workload.d2_view_count != 0 {
                        if !capability_families.contains(GpuDrivenFamilyMask::SHADOW_2D) {
                            record_gpu_scene_recipe_diagnostics(
                                rdg_diagnostics,
                                self.ctx.gpu_scene,
                            );
                            rdg_diagnostics.mark_gpu_driven_failed(
                                RdgGpuDrivenFailure::WorkloadExceedsDeviceLimits,
                            );
                            return;
                        }
                        selected_families.insert(GpuDrivenFamilyMask::SHADOW_2D);
                    }
                    if shadow_workload.cube_view_count != 0 {
                        if !capability_families.contains(GpuDrivenFamilyMask::SHADOW_CUBE) {
                            record_gpu_scene_recipe_diagnostics(
                                rdg_diagnostics,
                                self.ctx.gpu_scene,
                            );
                            rdg_diagnostics.mark_gpu_driven_failed(
                                RdgGpuDrivenFailure::WorkloadExceedsDeviceLimits,
                            );
                            return;
                        }
                        selected_families.insert(GpuDrivenFamilyMask::SHADOW_CUBE);
                    }
                    selection_projection = Some(preflight.projection);
                    gpu_scene_preflight = Some(preflight);
                } else {
                    if has_shadow_work {
                        record_gpu_scene_recipe_diagnostics(rdg_diagnostics, self.ctx.gpu_scene);
                        rdg_diagnostics
                            .mark_gpu_driven_failed(RdgGpuDrivenFailure::UnsupportedShadowDomain);
                        return;
                    }
                    // A transparent-only scene has no opaque semantic domain.
                    selection_reason = RdgSceneSubmissionSelectionReason::NoWork;
                }
            }
            GpuDrivenMode::Auto => {
                debug_assert!(self.ctx.extracted_scene.gpu_driven_facts_captured());
                let capabilities = self.ctx.wgpu_ctx.gpu_driven_capabilities();
                if capabilities.supports_indirect_primitives() {
                    if synopsis.shadow_caster_count != 0 {
                        shadow_workload = gpu_scene_shadow_family_workload(
                            self.ctx.render_lists,
                            self.ctx.extracted_scene,
                        );
                        synopsis.shadow_2d_view_count =
                            u32::try_from(shadow_workload.d2_view_count).unwrap_or(u32::MAX);
                        synopsis.shadow_cube_view_count =
                            u32::try_from(shadow_workload.cube_view_count).unwrap_or(u32::MAX);
                    }
                    let domain = GpuDrivenPolicyDomainKey {
                        scene_id: self.ctx.extracted_scene.scene_id,
                        camera_id: self.ctx.camera.camera_id,
                        render_path: self.ctx.wgpu_ctx.render_path,
                        msaa_samples: self.ctx.wgpu_ctx.msaa_samples,
                        viewport_width: self.frame_config.width,
                        viewport_height: self.frame_config.height,
                        pipeline_epoch: self.ctx.wgpu_ctx.pipeline_settings_version,
                    };
                    match self.ctx.gpu_driven_policy.coarse_gate(domain, synopsis) {
                        GpuDrivenCoarseGate::Decide(decision) => {
                            debug_assert!(decision.families.is_empty());
                            debug_assert!(decision.minimum_cohort_members >= 1);
                            selected_families = decision.families;
                            selection_reason = auto_selection_reason(decision.reason);
                            gpu_policy_submission_token = Some(decision.token);
                            policy_minimum_cohort_members = decision.minimum_cohort_members;
                        }
                        GpuDrivenCoarseGate::EvaluateExact {
                            minimum_cohort_members,
                        } => {
                            policy_exact_evaluated = true;
                            policy_minimum_cohort_members = minimum_cohort_members;
                            let storage_alignment = u64::from(
                                capabilities
                                    .device_limits()
                                    .min_storage_buffer_offset_alignment,
                            );
                            gpu_recipe_evaluated = true;
                            let (preflight, preflight_failure) =
                                match self.ctx.gpu_scene.preflight_multi_bin_cohorts(
                                    self.ctx.extracted_scene,
                                    GPU_SCENE_VISIBLE_INSTANCE_SIZE,
                                    storage_alignment,
                                    minimum_cohort_members,
                                ) {
                                    Ok(preflight) => (preflight, None),
                                    Err(reason) => {
                                        (None, Some(multi_bin_preflight_failure_reason(reason)))
                                    }
                                };
                            let exact = if let Some(preflight) = preflight {
                                let projection = preflight.projection;
                                selection_projection = Some(projection);
                                let capability_families = gpu_scene_capability_families(
                                    capabilities,
                                    projection,
                                    shadow_workload,
                                );
                                let selected_index_work = if synopsis.supported_opaque_count == 0 {
                                    0
                                } else {
                                    synopsis
                                        .indexed_primitive_count
                                        .saturating_mul(u64::from(projection.candidate_count))
                                        / u64::from(synopsis.supported_opaque_count)
                                };
                                GpuDrivenExactWorkload {
                                    candidate_count: projection.candidate_count,
                                    bin_count: projection.bin_count,
                                    unique_geometry_count: projection.unique_geometry_count,
                                    unique_material_count: projection.unique_material_count,
                                    shadow_candidate_count: projection.shadow_candidate_count,
                                    instance_slot_span: projection.table_set.instance_slot_span,
                                    batch_slot_span: projection.table_set.batch_slot_span,
                                    dirty_candidate_count: synopsis
                                        .transform_changed_count
                                        .min(projection.candidate_count),
                                    indexed_primitive_count: selected_index_work,
                                    // Unknown material eligibility can only add a prepass.
                                    main_submission_count: 1 + u32::from(
                                        is_high_fidelity && !can_use_forward_depth,
                                    ),
                                    shadow_2d_view_count: u32::try_from(
                                        shadow_workload.d2_view_count,
                                    )
                                    .unwrap_or(u32::MAX),
                                    shadow_cube_view_count: u32::try_from(
                                        shadow_workload.cube_view_count,
                                    )
                                    .unwrap_or(u32::MAX),
                                    viewport_pixels: u64::from(self.frame_config.width)
                                        .saturating_mul(u64::from(self.frame_config.height)),
                                    capability_families,
                                }
                            } else {
                                // No retained cohort or a typed preflight
                                // rejection has no safe GPU family. Still
                                // issue a transactional policy decision so a
                                // previously selected family is disabled only
                                // after this CPU fallback frame is submitted.
                                GpuDrivenExactWorkload::default()
                            };
                            let decision: GpuDrivenAutoDecision = self
                                .ctx
                                .gpu_driven_policy
                                .evaluate_exact(domain, synopsis, exact, minimum_cohort_members);
                            debug_assert_eq!(
                                decision.minimum_cohort_members,
                                minimum_cohort_members
                            );
                            selected_families = decision.families;
                            selection_reason = if let Some(reason) = preflight_failure {
                                debug_assert!(selected_families.is_empty());
                                RdgSceneSubmissionSelectionReason::Unsupported(reason)
                            } else {
                                auto_selection_reason(decision.reason)
                            };
                            gpu_policy_submission_token = Some(decision.token);
                            if !selected_families.is_empty() {
                                gpu_scene_preflight = preflight;
                                debug_assert!(gpu_scene_preflight.is_some());
                            }
                        }
                    }
                } else {
                    selection_reason = RdgSceneSubmissionSelectionReason::Unsupported(
                        RdgGpuDrivenFailure::UnsupportedDevice,
                    );
                }
            }
        }
        #[cfg(feature = "rdg_bench_support")]
        drop(backend_selection_timing);

        // This is the first persistent GPU Scene mutation. Main and Shadow
        // capability gates have already passed, and the retained preflight is
        // consumed exactly once into the shared four-table revision.
        let gpu_scene_projection = gpu_scene_preflight.map(|preflight| preflight.projection);
        let gpu_scene_selected = if let Some(preflight) = gpu_scene_preflight {
            #[cfg(feature = "rdg_bench_support")]
            let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::GpuSceneCommit);
            if let Err(reason) = self.ctx.gpu_scene.commit_multi_bin_selection_with_families(
                self.ctx.extracted_scene,
                preflight,
                selected_families,
                f64::from(self.ctx.frame_time.time),
                self.ctx.render_lists,
            ) {
                record_gpu_scene_recipe_diagnostics(rdg_diagnostics, self.ctx.gpu_scene);
                rdg_diagnostics.mark_gpu_driven_failed(multi_bin_commit_failure_reason(reason));
                return;
            }
            true
        } else {
            false
        };
        if gpu_recipe_evaluated {
            record_gpu_scene_recipe_diagnostics(rdg_diagnostics, self.ctx.gpu_scene);
        }
        let selected_candidate_count =
            selection_projection.map_or(0, |projection| projection.candidate_count);
        let selected_shadow_candidate_count =
            selection_projection.map_or(0, |projection| projection.shadow_candidate_count);

        #[cfg(feature = "rdg_bench_support")]
        let cpu_intent_timing = rdg_diagnostics.detail_timer(RdgDetailPhase::CpuIntentCollection);
        if mode == GpuDrivenMode::Off || selected_families.is_empty() {
            crate::graph::culling::collect_draw_intents(
                self.ctx.extracted_scene,
                self.ctx.render_lists,
                &self.ctx.camera,
                false,
                false,
            );
        } else {
            let complete_families =
                complete_gpu_family_ownership(selected_families, selection_projection, synopsis);
            let complete_main_item_domain = complete_families
                .contains(GpuDrivenFamilyMask::MAIN_PREPASS)
                && selected_candidate_count == synopsis.extracted_item_count;
            crate::graph::culling::collect_draw_intents_with_gpu_complement(
                self.ctx.extracted_scene,
                self.ctx.render_lists,
                &self.ctx.camera,
                selected_families,
                complete_families,
                complete_main_item_domain,
            );
        }
        crate::graph::culling::collect_transparent_companion_intents(
            self.ctx.extracted_scene,
            self.ctx.render_lists,
            &self.ctx.camera,
        );
        #[cfg(feature = "rdg_bench_support")]
        if live_scene.is_some() && self.ctx.frame_time.frame_count % 120 == 0 {
            // Included in CPU-intent timing; sampled frames are explicitly tagged.
            rdg_diagnostics.record_mesh_cohorts(super::mesh_cohort_census::capture(
                self.ctx.extracted_scene,
                self.ctx.render_lists,
                self.ctx.assets,
            ));
        }
        // Selection is presentation-only and is collected independently of
        // CPU/GPU ownership of the main scene. Expand a root once so the whole
        // device forms one mask, including animated child meshes.
        if let Some(scene) =
            live_scene.filter(|scene| scene.outline.enabled && !scene.outline.targets.is_empty())
        {
            let mut selected = rustc_hash::FxHashSet::default();
            let mut pending = scene.outline.targets.clone();
            while let Some(handle) = pending.pop() {
                if let Some(node) = scene.node(handle)
                    && selected.insert(handle)
                {
                    pending.extend_from_slice(node.children());
                }
            }
            let nodes: Vec<_> = selected.into_iter().collect();
            crate::graph::culling::collect_outline_draw_intents(
                self.ctx.extracted_scene,
                self.ctx.render_lists,
                &self.ctx.camera,
                &nodes,
            );
        }
        let outline_enabled = !self.ctx.render_lists.outline.is_empty();
        if outline_enabled && !self.ctx.wgpu_ctx.render_path.supports_post_processing() {
            crate::graph::culling::collect_outline_occlusion_draw_intents(
                self.ctx.extracted_scene,
                self.ctx.render_lists,
                &self.ctx.camera,
            );
        }
        let outline_pixel_bounds = outline_screen_bounds(
            self.ctx.extracted_scene,
            self.ctx.render_lists,
            &self.ctx.camera,
            self.frame_config.width,
            self.frame_config.height,
        );
        #[cfg(feature = "rdg_bench_support")]
        drop(cpu_intent_timing);

        rdg_diagnostics.record_gpu_driven_policy(RdgGpuDrivenPolicySnapshot {
            extracted_item_count: synopsis.extracted_item_count,
            supported_opaque_count: synopsis.supported_opaque_count,
            retained_candidate_count: selected_candidate_count,
            retained_bin_count: selection_projection.map_or(0, |projection| projection.bin_count),
            dirty_candidate_count: synopsis
                .transform_changed_count
                .min(selected_candidate_count),
            shadow_2d_view_count: synopsis.shadow_2d_view_count,
            shadow_cube_view_count: synopsis.shadow_cube_view_count,
            instance_slot_span: selection_projection
                .map_or(0, |projection| projection.table_set.instance_slot_span),
            batch_slot_span: selection_projection
                .map_or(0, |projection| projection.table_set.batch_slot_span),
            minimum_cohort_members: policy_minimum_cohort_members,
            indexed_primitive_count: synopsis.indexed_primitive_count,
            exact_evaluated: policy_exact_evaluated,
        });
        let diagnostic_reason = selection_reason;
        let main_backend = if mode == GpuDrivenMode::Off {
            RdgSceneSubmissionBackend::CpuDirect
        } else {
            selected_family_backend(
                selected_families.contains(GpuDrivenFamilyMask::MAIN_PREPASS),
                selected_candidate_count,
                synopsis.opaque_item_count,
                synopsis.opaque_item_count != 0,
            )
        };
        rdg_diagnostics.record_scene_submission_selection(
            RdgSceneSubmissionFamily::MainPrepass,
            main_backend,
            diagnostic_reason,
        );
        for (family, policy_family, view_count) in [
            (
                RdgSceneSubmissionFamily::Shadow2D,
                GpuDrivenFamilyMask::SHADOW_2D,
                shadow_workload.d2_view_count,
            ),
            (
                RdgSceneSubmissionFamily::ShadowCube,
                GpuDrivenFamilyMask::SHADOW_CUBE,
                shadow_workload.cube_view_count,
            ),
        ] {
            let backend = if mode == GpuDrivenMode::Off {
                RdgSceneSubmissionBackend::CpuDirect
            } else {
                selected_family_backend(
                    selected_families.contains(policy_family),
                    selected_shadow_candidate_count,
                    synopsis.shadow_caster_count,
                    view_count != 0 && synopsis.shadow_caster_count != 0,
                )
            };
            rdg_diagnostics.record_scene_submission_selection(family, backend, diagnostic_reason);
        }

        rdg_diagnostics.enter_phase(RdgFramePhase::BuildGraph);

        // ━━━ 2b. Build Unified RDG ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        // Declared before `graph` so every early-return path drops the graph
        // (and invalidates its stored raw external-view pointers) before the
        // physical views.
        let frame_capture_requested = self.ctx.frame_readback.has_pending();
        let frame_capture_texture = frame_capture_requested.then(|| {
            self.ctx
                .wgpu_ctx
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("One-shot Final LDR Capture"),
                    size: wgpu::Extent3d {
                        width: self.frame_config.width,
                        height: self.frame_config.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: view_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
        });
        let frame_capture_view_tracked = frame_capture_texture.as_ref().map(|texture| {
            Tracked::with_id(
                texture.create_view(&wgpu::TextureViewDescriptor::default()),
                0,
            )
        });
        let surface_view_tracked;
        let mut graph = RenderGraph::from_started_renderer_attempt(
            self.ctx.graph_storage,
            self.ctx.frame_arena,
            rdg_diagnostics,
        );
        graph.storage.scene_submissions.opaque_replacements.capture(
            std::mem::take(&mut self.opaque_replacements),
            self.ctx.extracted_scene,
            self.ctx.render_lists,
            selected_families.contains(GpuDrivenFamilyMask::MAIN_PREPASS),
        );
        let global_state_key =
            GlobalStateKey::new(self.ctx.render_state.id, self.ctx.extracted_scene.scene_id);
        graph.capture_global_state_plan(
            global_state_key,
            GlobalStateSources {
                camera: self.ctx.render_state.uniforms(),
                environment: &self.ctx.extracted_scene.environment_uniforms_buffer,
                directional_lights: &self.ctx.extracted_scene.directional_light_storage_buffer,
            },
        );
        let frame_assets = match self.ctx.scene.extracted_assets() {
            Some(assets) => crate::graph::asset_frame::RenderAssetSource::Extracted(assets),
            None => crate::graph::asset_frame::RenderAssetSource::Live(self.ctx.assets),
        };
        graph.storage.geometry_frames.capture_visible(
            frame_assets,
            self.ctx.extracted_scene,
            self.ctx.render_lists,
        );
        let geometry_eligibility = graph
            .storage
            .geometry_frames
            .eligibility(self.ctx.extracted_scene, self.ctx.render_lists);
        graph.storage.material_plans.capture(
            frame_assets,
            self.ctx.extracted_scene,
            self.ctx.render_lists,
            geometry_eligibility,
            &mut graph.storage.asset_texture_plans,
        );

        let mut gpu_scene_publication_probe = None;
        let mut gpu_scene_publication_acknowledger = None;
        let gpu_scene_topology = if gpu_scene_selected {
            let Ok((tables, acknowledger)) = self.ctx.gpu_scene.plan_table_set_with_acknowledger(
                self.ctx.persistent_buffer_registry,
                self.ctx.resource_manager.frame_index(),
            ) else {
                rdg_diagnostics.mark_gpu_driven_failed(RdgGpuDrivenFailure::PersistentPlanRejected);
                return;
            };
            gpu_scene_publication_acknowledger = Some(acknowledger);
            let (patched, publication_probe) = add_gpu_scene_table_set_patch(&mut graph, &tables);
            gpu_scene_publication_probe = Some(publication_probe);
            let projection =
                gpu_scene_projection.expect("selected GPU Scene lost its mutation-free projection");
            debug_assert_eq!(
                patched.instance_slot_span,
                projection.table_set.instance_slot_span
            );
            debug_assert_eq!(
                patched.batch_slot_span,
                projection.table_set.batch_slot_span
            );
            let main_culled = selected_families
                .contains(GpuDrivenFamilyMask::MAIN_PREPASS)
                .then(|| {
                    let frustum_planes = std::array::from_fn(|index| {
                        self.ctx.camera.frustum.planes()[index].to_array()
                    });
                    let views =
                        graph.alloc_slice(&[GpuSceneCullViewDescriptor::new(frustum_planes)]);
                    self.ctx.gpu_scene_cull.add_multi_bin_to_graph(
                        &mut graph,
                        patched.instances,
                        patched.batches,
                        "GpuScene_Cull",
                        GpuSceneMultiBinCullDescriptor::new(
                            self.ctx.extracted_scene.scene_id,
                            patched.instance_slot_span,
                            patched.batch_slot_span,
                            projection.storage_alignment,
                            projection.table_set.visible_view_stride,
                            views,
                            patched.active_batches,
                        )
                        .with_required_instance_flags(GPU_SCENE_INSTANCE_MAIN_PREPASS),
                    )
                });
            Some((patched, main_culled))
        } else {
            None
        };

        let surface_desc = TextureDesc::new_2d(
            self.frame_config.width,
            self.frame_config.height,
            view_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );

        let surface_out = graph.import_late_external_texture("Surface_View", surface_desc);
        let frame_capture_out = frame_capture_requested.then(|| {
            graph.import_late_external_texture(
                "Frame_Capture_View",
                TextureDesc::new_2d(
                    self.frame_config.width,
                    self.frame_config.height,
                    view_format,
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                ),
            )
        });

        let mut graph_ctx = GraphBuilderContext::new(
            &mut graph,
            &self.frame_config,
            self.ctx.extracted_scene.local_light_count() as u32,
        );

        // ── 2c. Register Resources ──────────────────────────────────────
        // Only the swapchain surface is truly external.
        // Scene colour and depth are transient — owned and aliased by the RDG.

        let forward_opaque_depth = can_use_forward_depth
            && self
                .ctx
                .render_lists
                .opaque
                .iter()
                .map(|intent| intent.source)
                .chain(self.ctx.render_lists.gpu_opaque_representatives())
                .all(|source| {
                    self.ctx
                        .render_lists
                        .extracted_source(source)
                        .and_then(|source| {
                            self.ctx.extracted_scene.render_items.get(source.index())
                        })
                        .is_some_and(|item| {
                            item.material_classification.contains(
                            crate::graph::extracted::MaterialClassification::FORWARD_OPAQUE_DEPTH)
                        })
                });
        graph_ctx
            .graph
            .storage
            .scene_submissions
            .forward_opaque_depth = forward_opaque_depth;
        let prepass_snapshot = (is_high_fidelity && !forward_opaque_depth).then(|| {
            self.ctx.prepass.extract(
                GlobalStateKey::new(self.ctx.render_state.id, self.ctx.extracted_scene.scene_id),
                needs_normal,
                needs_feature_id,
                needs_velocity,
            )
        });

        // Shadow classification is pure CPU work. Capture it once before
        // Gaussian planning so native Gaussian caster families can consume
        // the exact same per-layer view identities and projection facts as
        // the mesh shadow graph. The snapshot remains arena-owned and is
        // handed to the ordinary ShadowFeature later without reclassification.
        let shadow_snapshot = self.ctx.extracted_scene.has_shadow_casters().then(|| {
            self.ctx.shadow_pass.extract(
                self.ctx.render_lists,
                self.ctx.extracted_scene,
                self.ctx.frame_arena,
            )
        });

        #[cfg(feature = "3dgs")]
        let gaussian_workset_commit = self.ctx.gaussian_splatting_pass.workset_commit_handle();
        #[cfg(feature = "3dgs")]
        self.ctx
            .gaussian_splatting_pass
            .begin_shadow_projection_cache_frame(
                self.ctx.persistent_buffer_registry,
                self.ctx.resource_manager.frame_index(),
            );
        #[cfg(feature = "3dgs")]
        let gaussian_pick_sample = is_high_fidelity
            .then(|| {
                self.ctx.gaussian_splatting_pass.begin_visual_pick_sample(
                    self.ctx.extracted_scene.scene_id,
                    &self.ctx.camera,
                    glam::UVec2::new(self.frame_config.width, self.frame_config.height),
                )
            })
            .flatten();
        #[cfg(feature = "3dgs")]
        let mut gaussian_residency_attempt = live_scene.map(|_| {
            self.ctx.gaussian_splatting_pass.begin_residency_attempt(
                self.ctx.resource_manager.frame_index(),
                f64::from(self.ctx.frame_time.time),
            )
        });
        #[cfg(feature = "3dgs")]
        let mut gaussian_workset_submission = GaussianWorksetSubmission::empty(
            self.ctx.resource_manager.frame_index(),
            self.ctx.extracted_scene.scene_id,
            self.ctx.camera.camera_id,
        );
        #[cfg(feature = "3dgs")]
        let mut gaussian_presentation_submission = GaussianPresentationSubmission::empty(
            self.ctx.resource_manager.frame_index(),
            self.ctx.extracted_scene.scene_id,
            self.ctx.camera.camera_id,
        );
        #[cfg(feature = "3dgs")]
        let mut gaussian_mgs_target_commits: Vec<MgsTargetCommit> = Vec::new();
        #[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
        let mut gaussian_visible_sample = None;
        #[cfg(feature = "3dgs-sog")]
        if live_scene.is_some() && !is_high_fidelity {
            self.ctx
                .gaussian_splatting_pass
                .begin_streamed_view_demands(
                    self.ctx.assets,
                    self.ctx.extracted_scene.scene_id,
                    self.ctx.camera.camera_id,
                    self.ctx.resource_manager.frame_index(),
                );
        }
        #[cfg(feature = "3dgs")]
        let gaussian_snapshot = if live_scene.is_some() && is_high_fidelity {
            let attempt = gaussian_residency_attempt
                .as_ref()
                .expect("Gaussian residency attempt must exist");
            let extract = self.ctx.gaussian_splatting_pass.extract(
                self.ctx.extracted_scene,
                self.ctx.assets,
                &self.ctx.camera,
                glam::UVec2::new(self.frame_config.width, self.frame_config.height),
                &self.ctx.wgpu_ctx.device,
                &attempt.view(),
                self.ctx.resource_manager.frame_index(),
                gaussian_pick_sample.as_ref(),
                shadow_snapshot,
            );
            if let Some(extract) = extract {
                let has_gpu_work = extract.has_gpu_work();
                gaussian_workset_submission = extract.workset_submission();
                gaussian_presentation_submission = extract.presentation_submission();
                gaussian_mgs_target_commits.extend_from_slice(extract.mgs_target_commits());
                #[cfg(feature = "rdg_bench_support")]
                {
                    gaussian_visible_sample = extract.visible_sample();
                }
                has_gpu_work.then(|| {
                    GaussianSplattingFeature::stage_snapshot(
                        &mut graph_ctx,
                        self.ctx.shader_manager,
                        extract,
                        attempt.view(),
                        GlobalStateKey::new(
                            self.ctx.render_state.id,
                            self.ctx.extracted_scene.scene_id,
                        ),
                        self.ctx
                            .gaussian_splatting_pass
                            .shadow_projection_cache_enabled(),
                    )
                })
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(feature = "3dgs")]
        let gaussian_residency_ready = gaussian_snapshot.map(|snapshot| {
            GaussianSplattingFeature::add_frame_residency_to_graph(&mut graph_ctx, snapshot)
        });
        #[cfg(feature = "3dgs")]
        let gaussian_shadow_projection =
            gaussian_snapshot
                .zip(gaussian_residency_ready)
                .and_then(|(snapshot, ready)| {
                    self.ctx
                        .gaussian_splatting_pass
                        .add_shadow_projection_to_graph(
                            &mut graph_ctx,
                            snapshot,
                            ready,
                            self.ctx.persistent_buffer_registry,
                            self.ctx.resource_manager.frame_index(),
                        )
                });
        #[cfg(all(
            feature = "3dgs",
            feature = "rdg_bench_support",
            not(target_arch = "wasm32")
        ))]
        let gaussian_shadow_atlas_readback = gaussian_shadow_projection
            .filter(|projection| !projection.views.is_empty())
            .and_then(|_| {
                self.ctx
                    .gaussian_shadow_raster_pass
                    .begin_atlas_readback_sample(self.ctx.frame_time.frame_count)
            });
        #[cfg(feature = "3dgs")]
        self.ctx
            .gaussian_splatting_pass
            .finish_shadow_projection_cache_frame(self.ctx.persistent_buffer_registry);
        #[cfg(feature = "3dgs")]
        let gaussian_shadow_cache_publication = self
            .ctx
            .gaussian_splatting_pass
            .shadow_projection_cache_publication_handle();
        let taa_snapshot = if taa_enabled {
            // External shader code and GPU-generated lighting may change with
            // time without publishing any CPU scene/material version. Hooks
            // supported here run after TAA and never enter its clean history.
            let static_evidence = if !self.ctx.shader_manager.has_template_overrides()
                && self.gpu_local_light_hook.is_none()
                && let Some(scene) = live_scene
            {
                super::passes::taa_stability::signature(
                    scene,
                    self.ctx.assets,
                    self.ctx.extracted_scene,
                    self.ctx.renderer_settings,
                    ssao.map(|settings| settings.stamp),
                )
                .map(std::sync::Arc::new)
            } else {
                None
            };
            let settings = self
                .ctx
                .camera
                .aa_mode
                .taa_settings()
                .expect("TAA settings must exist when TAA is enabled");
            let state = self.ctx.render_state.uniforms().read();
            let reproject_sky = !matches!(
                self.ctx.extracted_scene.background,
                myth_scene::background::BackgroundMode::Color(_)
                    | myth_scene::background::BackgroundMode::Texture {
                        mapping: BackgroundMapping::Planar,
                        ..
                    }
            );
            Some(
                self.ctx
                    .taa_pass
                    .extract_with_static_scene(
                        self.ctx.history_registry,
                        self.ctx.scene.id(),
                        &self.ctx.camera,
                        settings.feedback_weight,
                        self.ctx.render_state.temporal_serial(),
                        self.ctx.resource_manager.frame_index(),
                        (self.frame_config.width, self.frame_config.height),
                        self.frame_config.depth_format,
                        static_evidence.as_ref().map(|evidence| evidence.signature),
                    )
                    .with_static_evidence(static_evidence)
                    .with_camera_history(
                        &self.ctx.camera,
                        state.prev_unjittered_view_projection,
                        state.prev_jitter,
                        reproject_sky,
                    ),
            )
        } else {
            None
        };

        let ssgi_snapshot = live_scene.filter(|_| ssgi_enabled).map(|scene| {
            self.ctx.ssgi_pass.extract(
                self.ctx.history_registry,
                self.ctx.scene.id(),
                &self.ctx.camera,
                self.ctx.render_state.temporal_serial(),
                self.ctx.resource_manager.frame_index(),
                &scene.ssgi.uniforms,
                (self.frame_config.width, self.frame_config.height),
                taa_snapshot
                    .as_ref()
                    .and_then(super::passes::taa::TaaSnapshot::previous_color),
                GlobalStateKey::new(self.ctx.render_state.id, self.ctx.extracted_scene.scene_id),
            )
        });

        let ssr_snapshot = live_scene.filter(|_| ssr_enabled).map(|scene| {
            self.ctx
                .ssr_pass
                .extract(
                    self.ctx.history_registry,
                    self.ctx.scene.id(),
                    &self.ctx.camera,
                    self.ctx.render_state.temporal_serial(),
                    &scene.ssr.uniforms,
                    (self.frame_config.width, self.frame_config.height),
                    self.ctx.resource_manager.frame_index(),
                    self.ctx.render_state.temporal_serial() as u32,
                    ssr_trace_diagnostics,
                    GlobalStateKey::new(
                        self.ctx.render_state.id,
                        self.ctx.extracted_scene.scene_id,
                    ),
                )
                .with_camera_history(
                    self.ctx
                        .render_state
                        .uniforms()
                        .read()
                        .prev_unjittered_view_projection,
                )
                .with_taa_reactivity(taa_enabled)
        });

        let clustered_snapshot = self.ctx.clustered_lighting_pass.extract(
            self.ctx.render_state,
            &self.ctx.camera,
            self.ctx.extracted_scene,
            self.ctx
                .wgpu_ctx
                .device
                .limits()
                .max_storage_buffer_binding_size,
            GlobalStateKey::new(self.ctx.render_state.id, self.ctx.extracted_scene.scene_id),
            self.ctx.clustered_lighting_enabled,
            self.ctx.extracted_scene.local_light_count() as u32,
        );

        // let needs_normal = ssao_enabled || needs_feature_id;
        let needs_skybox = self.ctx.extracted_scene.background.needs_skybox_pass();
        let skybox_global_state_key =
            GlobalStateKey::new(self.ctx.render_state.id, self.ctx.extracted_scene.scene_id);
        let skybox_color_format = if is_high_fidelity {
            crate::HDR_TEXTURE_FORMAT
        } else {
            self.frame_config.surface_format
        };
        let texture_skybox_request = if needs_skybox
            && let myth_scene::background::BackgroundMode::Texture {
                source, mapping, ..
            } = &self.ctx.extracted_scene.background
        {
            match *source {
                TextureSource::Asset(handle) => Some((
                    *mapping,
                    TextureSkyboxSourceRequest::Asset(
                        graph_ctx.graph.storage.asset_texture_plans.request(handle),
                    ),
                )),
                TextureSource::Attachment(_, _) => {
                    let logical = self
                        .ctx
                        .resource_manager
                        .snapshot_texture_source(self.ctx.assets, *source);
                    (logical.ready && skybox_mapping_accepts(*mapping, logical.view_dimension))
                        .then_some((
                            *mapping,
                            TextureSkyboxSourceRequest::Attachment {
                                source: *source,
                                logical_version: logical.version,
                            },
                        ))
                }
            }
        } else {
            None
        };

        let world_marker_atlas_requests = world_marker_batches
            .iter()
            .map(|batch| {
                batch
                    .enabled
                    .then_some(batch.atlas)
                    .flatten()
                    .map(|handle| graph_ctx.graph.storage.asset_texture_plans.request(handle))
            })
            .collect::<Vec<_>>();

        let tone_lut_request = self
            .ctx
            .scene
            .pass_settings()
            .tone_lut
            .filter(|_| is_high_fidelity)
            .map(|handle| graph_ctx.graph.storage.asset_texture_plans.request(handle));
        // Seal one Texture -> Image selection before publishing consumer edges.
        graph_ctx
            .graph
            .storage
            .asset_texture_plans
            .capture_requested(frame_assets);
        {
            let storage = &mut *graph_ctx.graph.storage;
            storage.material_plans.finalize_texture_snapshots(
                frame_assets,
                self.ctx.extracted_scene,
                self.ctx.render_lists,
                &storage.asset_texture_plans,
            );
        }
        let draw_texture_dependencies = graph_ctx
            .graph
            .storage
            .material_plans
            .take_topology_recipes();
        let texture_skybox_plan = texture_skybox_request.and_then(|(mapping, request)| {
            let (source_plan, logical_version, view_dimension) = match request {
                TextureSkyboxSourceRequest::Asset(id) => {
                    let snapshot = graph_ctx
                        .graph
                        .storage
                        .asset_texture_plans
                        .state(id)?
                        .ready?;
                    if !filterable_asset_texture_supported(&self.ctx.wgpu_ctx.device, snapshot) {
                        return None;
                    }
                    (
                        TextureSkyboxSourcePlan::Asset {
                            owner_plan: id,
                            snapshot,
                        },
                        snapshot.logical_version,
                        snapshot.view_dimension,
                    )
                }
                TextureSkyboxSourceRequest::Attachment {
                    source,
                    logical_version,
                } => {
                    let logical = self
                        .ctx
                        .resource_manager
                        .snapshot_texture_source(self.ctx.assets, source);
                    if !logical.ready || logical.version != logical_version {
                        return None;
                    }
                    (
                        TextureSkyboxSourcePlan::Attachment {
                            source,
                            logical_version,
                        },
                        logical_version,
                        logical.view_dimension,
                    )
                }
            };
            if !skybox_mapping_accepts(mapping, view_dimension) {
                return None;
            }
            Some((
                self.ctx.skybox_pass.extract_texture(
                    self.ctx.scene.pass_settings().sky,
                    mapping,
                    logical_version,
                    skybox_global_state_key,
                    skybox_color_format,
                    self.frame_config.depth_format,
                    self.frame_config.msaa_samples,
                ),
                source_plan,
            ))
        });
        let world_marker_atlas_plans = world_marker_atlas_requests
            .iter()
            .map(|request| {
                let owner_plan = (*request)?;
                let snapshot = graph_ctx
                    .graph
                    .storage
                    .asset_texture_plans
                    .state(owner_plan)?
                    .ready?;
                asset_world_marker_atlas_supported(&self.ctx.wgpu_ctx.device, snapshot)
                    .then_some((owner_plan, snapshot))
            })
            .collect::<Vec<_>>();
        let gradient_skybox_snapshot = matches!(
            &self.ctx.extracted_scene.background,
            myth_scene::background::BackgroundMode::Gradient { .. }
        )
        .then(|| {
            self.ctx.skybox_pass.extract_gradient(
                self.ctx.scene.pass_settings().sky,
                skybox_global_state_key,
                skybox_color_format,
                self.frame_config.depth_format,
                self.frame_config.msaa_samples,
            )
        });
        let procedural_environment_snapshot =
            if let myth_scene::background::BackgroundMode::Procedural(params) =
                &self.ctx.extracted_scene.background
            {
                Some(
                    self.ctx
                        .resource_manager
                        .snapshot_procedural_environment(self.ctx.assets, params),
                )
            } else {
                None
            };
        let procedural_skybox_snapshot = if let (
            myth_scene::background::BackgroundMode::Procedural(params),
            Some(environment),
        ) = (
            &self.ctx.extracted_scene.background,
            procedural_environment_snapshot,
        ) {
            Some(self.ctx.skybox_pass.extract_procedural(
                params,
                environment,
                skybox_global_state_key,
                skybox_color_format,
                self.frame_config.depth_format,
                self.frame_config.msaa_samples,
            ))
        } else {
            None
        };
        let atmosphere_snapshot = if let (
            myth_scene::background::BackgroundMode::Procedural(params),
            Some(environment),
        ) = (
            &self.ctx.extracted_scene.background,
            procedural_environment_snapshot,
        ) {
            Some(self.ctx.atmosphere_pass.extract(
                self.ctx.shader_manager,
                self.ctx.scene.id(),
                params,
                environment,
            ))
        } else {
            None
        };
        let atmosphere_cache_snapshot = atmosphere_snapshot.map(|snapshot| {
            self.ctx.atmosphere_pass.plan_luts(
                self.ctx.history_registry,
                &snapshot,
                self.ctx.resource_manager.frame_index(),
            )
        });
        let ssss_enabled = live_scene.is_some_and(|scene| scene.ssss.enabled);
        let has_transmission = self.ctx.render_lists.use_transmission;
        let has_active_environment = matches!(
            self.ctx.extracted_scene.background,
            myth_scene::background::BackgroundMode::Procedural(_)
        ) || self.ctx.extracted_scene.envvironment.has_env_map();
        // let fxaa_enabled = self.ctx.wgpu_ctx.fxaa_enabled && is_high_fidelity;
        // let taa_enabled = self.ctx.wgpu_ctx.taa_enabled && is_high_fidelity;

        // Assigned at the post-compile acquisition barrier. The presentation
        // owner remains outside the execution scope and is consumed only after
        // both the graph and its late-bound view have been explicitly dropped.
        let surface_output;
        let mut reconfigure_after_present = false;
        let mut deferred_after_submit_panic = None;
        // Up to five semantic families can exist in one frame: Main,
        // Prepass, post-TAA depth, Shadow2D, and ShadowCube. Per-view submissions
        // live in the FrameArena rather than spilling this fixed family list.
        let mut gpu_scene_family_prepare_plans =
            SmallVec::<[GpuSceneMultiBinFamilyPreparePlan<'a>; 5]>::new();
        {
            let scene_id = self.ctx.scene.id();
            let scene_gpu_environment = has_active_environment
                .then(|| self.ctx.resource_manager.gpu_environment(scene_id).copied())
                .flatten()
                .map(|mut environment| {
                    let source_matches = match environment.source_type {
                        CubeSourceType::Procedural => procedural_environment_snapshot
                            .is_some_and(|snapshot| snapshot.matches_gpu_environment(&environment)),
                        CubeSourceType::Equirectangular | CubeSourceType::Cubemap => {
                            environment.source_key.is_some_and(|source| {
                                let logical = self
                                    .ctx
                                    .resource_manager
                                    .snapshot_texture_source(self.ctx.assets, source);
                                let dimension_matches = match environment.source_type {
                                    CubeSourceType::Equirectangular => {
                                        logical.view_dimension == wgpu::TextureViewDimension::D2
                                    }
                                    CubeSourceType::Cubemap => {
                                        logical.view_dimension == wgpu::TextureViewDimension::Cube
                                    }
                                    CubeSourceType::Procedural => unreachable!(),
                                };
                                logical.ready == environment.source_ready
                                    && logical.version == environment.source_version
                                    && dimension_matches
                            })
                        }
                    };
                    if !source_matches {
                        // Asset readiness/version changed after begin-frame.
                        // Treat this attempt as pending so the cache coordinator
                        // preserves the last submitted Base/PMREM publication.
                        environment.source_ready = false;
                    }
                    environment
                });
            let environment_shader_identities = scene_gpu_environment.map(|environment| {
                let shader_options = ShaderCompilationOptions::default();
                let base_shader_identity = match environment.source_type {
                    CubeSourceType::Procedural => atmosphere_snapshot
                        .expect("procedural environment requires an atmosphere snapshot")
                        .procedural_base_shader_identity(),
                    CubeSourceType::Equirectangular => {
                        self.ctx.shader_manager.pipeline_shader_hash(
                            ShaderSource::File("entry/utility/equirect_to_cube"),
                            &shader_options,
                        )
                    }
                    CubeSourceType::Cubemap => self.ctx.shader_manager.pipeline_shader_hash(
                        ShaderSource::File("entry/utility/cube_to_cube"),
                        &shader_options,
                    ),
                };
                let ibl_shader_identity = self
                    .ctx
                    .shader_manager
                    .pipeline_shader_hash(ShaderSource::File("entry/utility/ibl"), &shader_options);

                (base_shader_identity, ibl_shader_identity)
            });
            let source_conversion_snapshot = scene_gpu_environment
                .zip(environment_shader_identities)
                .and_then(|(environment, (base_shader_identity, _))| {
                    self.ctx
                        .equirect_to_cube_pass
                        .extract(&environment, base_shader_identity)
                });
            let environment_cache_snapshot = scene_gpu_environment
                .zip(environment_shader_identities)
                .map(
                    |(environment, (base_shader_identity, ibl_shader_identity))| {
                        let (procedural_sun, procedural_moon) =
                            match &self.ctx.extracted_scene.background {
                                myth_scene::background::BackgroundMode::Procedural(params) => {
                                    (Some(params.sun_direction), Some(params.moon_direction))
                                }
                                _ => (None, None),
                            };

                        self.ctx.environment_cache.extract(
                            self.ctx.history_registry,
                            scene_id,
                            self.ctx.assets,
                            &environment,
                            self.ctx.resource_manager.frame_index(),
                            base_shader_identity,
                            ibl_shader_identity,
                            procedural_sun,
                            procedural_moon,
                            self.ctx
                                .wgpu_ctx
                                .device
                                .limits()
                                .min_uniform_buffer_offset_alignment,
                        )
                    },
                );

            let environment_base = environment_cache_snapshot
                .and_then(EnvironmentCacheSnapshot::base_texture)
                .map(|texture| {
                    graph_ctx
                        .graph
                        .import_persistent_texture("Scene_Environment_BaseCube", texture)
                });
            let environment_pmrem = environment_cache_snapshot
                .and_then(EnvironmentCacheSnapshot::pmrem_texture)
                .map(|texture| {
                    let node = graph_ctx
                        .graph
                        .import_persistent_texture("Scene_Environment_PMREM", texture);
                    let valid = environment_cache_snapshot
                        .and_then(|snapshot| snapshot.pmrem_plan)
                        .is_some_and(|plan| plan.valid);
                    (node, texture, valid)
                });

            let env_dependency_pmrem = environment_pmrem.map(|(node, _, _)| node);
            let environment_pmrem_max_mip_level = environment_cache_snapshot
                .filter(|snapshot| snapshot.pmrem_plan.is_some())
                .map(|snapshot| snapshot.pmrem_mip_level_count.saturating_sub(1) as f32);
            let mut procedural_skybox_inputs = None;
            let mut texture_skybox_input = None;
            let mut atmosphere_transmittance = None;
            let mut atmosphere_bake_params = None;

            let mipmap_snapshot = self.ctx.mipmap_pass.extract(self.ctx.resource_manager);
            let mut world_marker_atlases = Vec::with_capacity(world_marker_atlas_plans.len());
            for plan in world_marker_atlas_plans.iter().copied() {
                let Some((owner_plan, snapshot)) = plan else {
                    world_marker_atlases.push(None);
                    continue;
                };
                let imported = graph_ctx.graph.import_planned_asset_texture(
                    "WorldMarker_Atlas_Texture",
                    owner_plan,
                    snapshot,
                );
                let ready =
                    if let Some(ready) = graph_ctx.graph.planned_asset_texture_ready(owner_plan) {
                        ready
                    } else {
                        let needs_mipmap_generation = snapshot.mip_count > 1
                            && !self
                                .ctx
                                .resource_manager
                                .asset_snapshot_mipmaps_submitted(snapshot);
                        let ready = MipmapFeature::add_asset_texture_to_graph(
                            &mut graph_ctx,
                            imported,
                            needs_mipmap_generation,
                        );
                        graph_ctx
                            .graph
                            .set_planned_asset_texture_ready(owner_plan, ready);
                        ready
                    };
                world_marker_atlases.push(Some(ready));
            }
            let world_marker_view_projection =
                self.ctx.camera.unjittered_projection * self.ctx.camera.view_matrix;
            let world_marker_viewport =
                glam::UVec2::new(self.frame_config.width, self.frame_config.height);
            let world_marker_batch_visibility = world_marker_batches
                .iter()
                .zip(world_marker_atlas_plans.iter())
                .map(|(batch, plan)| batch.enabled && (batch.atlas.is_none() || plan.is_some()))
                .collect::<Vec<_>>();
            let world_marker_layout = myth_scene::layout_world_markers_with_visibility(
                &self.ctx.camera,
                world_marker_viewport,
                world_marker_batches,
                &world_marker_batch_visibility,
            );
            let helper_needs_depth = self.ctx.show_helpers
                && helper_batches.iter().any(|batch| {
                    batch.enabled
                        && batch.depth_mode == myth_gizmos::HelperDepthMode::Scene
                        && !batch.primitives.is_empty()
                });
            let hook_needs_depth = self.hooks.iter().any(|(stage, depth, _)| {
                *stage != HookStage::BeforeOpaque && *depth == HookDepthRequirement::OutputGrid
            });
            #[cfg(feature = "3dgs")]
            let gaussian_needs_depth = gaussian_snapshot.is_some();
            #[cfg(not(feature = "3dgs"))]
            let gaussian_needs_depth = false;
            #[cfg(feature = "debug_view")]
            let debug_needs_depth = matches!(
                self.ctx.camera.debug_view.mode,
                myth_scene::camera::DebugViewMode::Depth
            );
            #[cfg(not(feature = "debug_view"))]
            let debug_needs_depth = false;
            let needs_post_taa_depth = taa_enabled
                && (!self.ctx.render_lists.transparent.is_empty()
                    || !world_marker_layout.is_empty()
                    || helper_needs_depth
                    || hook_needs_depth
                    || gaussian_needs_depth
                    || outline_enabled
                    || debug_needs_depth);
            // Register every lazy material import before its draw consumers.
            // The import store coordinates repeated exact snapshots into one
            // optional Mipmap SSA chain; each canonical submission receives only
            // the roots or aliases sampled by its own source list.
            for plan in draw_texture_dependencies.iter() {
                graph_ctx
                    .graph
                    .begin_scene_submission_texture_dependencies(plan.key.into());
                for &planned in draw_texture_dependencies.textures(plan) {
                    let snapshot = planned.snapshot;
                    let imported = graph_ctx.graph.import_planned_asset_texture(
                        "Material_Asset_Texture",
                        planned.owner_plan,
                        snapshot,
                    );
                    let ready = if let Some(ready) = graph_ctx
                        .graph
                        .planned_asset_texture_ready(planned.owner_plan)
                    {
                        ready
                    } else {
                        let needs_mipmap_generation = snapshot.mip_count > 1
                            && !self
                                .ctx
                                .resource_manager
                                .asset_snapshot_mipmaps_submitted(snapshot);
                        let ready = MipmapFeature::add_asset_texture_to_graph(
                            &mut graph_ctx,
                            imported,
                            needs_mipmap_generation,
                        );
                        graph_ctx
                            .graph
                            .set_planned_asset_texture_ready(planned.owner_plan, ready);
                        ready
                    };
                    graph_ctx
                        .graph
                        .push_scene_submission_texture_dependency(ready);
                }
                graph_ctx
                    .graph
                    .finish_scene_submission_texture_dependencies(plan.key.into());
            }
            graph_ctx
                .graph
                .storage
                .material_plans
                .recycle_topology_recipes(draw_texture_dependencies);

            // Texture producers are registered before the GPU submission so
            // its logical descriptor inherits the exact normalized Opaque
            // material dependency set, just like the CpuDirect backend.
            let mut diagnostic_main_submissions = [None; 2];
            let gpu_opaque_submission =
                gpu_scene_topology.as_ref().and_then(|(patched, culled)| {
                    let culled = culled.as_ref()?;
                    let first = culled
                        .view_batch(0, 0)
                        .expect("selected GPU Scene Cull lost its first batch");
                    let indirect_span = u64::from(patched.batch_slot_span)
                        .checked_mul(GPU_SCENE_INDEXED_ARGUMENT_SIZE)
                        .expect("GPU Scene main argument window overflowed");
                    let reserve = if self.ctx.render_lists.opaque.is_empty() {
                        RenderGraph::reserve_gpu_scene_multi_bin_submission
                    } else {
                        RenderGraph::reserve_hybrid_gpu_scene_multi_bin_submission
                    };
                    let submission = reserve(
                        graph_ctx.graph,
                        SceneSubmissionKey::Opaque,
                        patched.candidates[0].representative,
                        patched.instances,
                        patched.instances,
                        culled.visible_instances,
                        culled.indirect_arguments,
                        first.indirect_offset,
                        0,
                        indirect_span,
                    );
                    let submissions = graph_ctx.graph.alloc_slice(&[submission]);
                    gpu_scene_family_prepare_plans.push(GpuSceneMultiBinFamilyPreparePlan {
                        submissions,
                        candidates: patched.candidates,
                        instance_table: patched.instances,
                        culled: *culled,
                        target: GpuSceneSubmissionTarget::Main { global_state_key },
                    });
                    Some(submission)
                });
            let gpu_prepass_submission = if prepass_snapshot.is_some() {
                gpu_scene_topology.as_ref().and_then(|(patched, culled)| {
                    let culled = culled.as_ref()?;
                    let key = SceneSubmissionKey::Prepass {
                        unjittered: false,
                        needs_normal,
                        needs_feature_id,
                        needs_velocity,
                    };
                    let first = culled
                        .view_batch(0, 0)
                        .expect("selected GPU Scene Cull lost its first batch");
                    let indirect_span = u64::from(patched.batch_slot_span)
                        .checked_mul(GPU_SCENE_INDEXED_ARGUMENT_SIZE)
                        .expect("GPU Scene prepass argument window overflowed");
                    let reserve = if self.ctx.render_lists.opaque.is_empty() {
                        RenderGraph::reserve_gpu_scene_multi_bin_submission
                    } else {
                        RenderGraph::reserve_hybrid_gpu_scene_multi_bin_submission
                    };
                    let submission = reserve(
                        graph_ctx.graph,
                        key,
                        patched.candidates[0].representative,
                        patched.instances,
                        patched.instances,
                        culled.visible_instances,
                        culled.indirect_arguments,
                        first.indirect_offset,
                        0,
                        indirect_span,
                    );
                    let submissions = graph_ctx.graph.alloc_slice(&[submission]);
                    gpu_scene_family_prepare_plans.push(GpuSceneMultiBinFamilyPreparePlan {
                        submissions,
                        candidates: patched.candidates,
                        instance_table: patched.instances,
                        culled: *culled,
                        target: GpuSceneSubmissionTarget::Prepass {
                            global_state_key,
                            unjittered: false,
                            needs_normal,
                            needs_feature_id,
                            needs_velocity,
                        },
                    });
                    Some(submission)
                })
            } else {
                None
            };

            // The temporally resolved image and subsequent mesh/marker/splat
            // layers use an unjittered projection. Re-rasterize opaque depth in
            // that grid, reusing the GPU cull streams and CPU complement. A
            // shifted depth lookup cannot reconstruct silhouette coverage.
            let gpu_post_taa_depth_submission = if needs_post_taa_depth {
                gpu_scene_topology.as_ref().and_then(|(patched, culled)| {
                    let culled = culled.as_ref()?;
                    let key = SceneSubmissionKey::Prepass {
                        unjittered: true,
                        needs_normal: false,
                        needs_feature_id: false,
                        needs_velocity: false,
                    };
                    let first = culled
                        .view_batch(0, 0)
                        .expect("selected GPU Scene Cull lost its first batch");
                    let indirect_span = u64::from(patched.batch_slot_span)
                        .checked_mul(GPU_SCENE_INDEXED_ARGUMENT_SIZE)
                        .expect("GPU Scene post-TAA depth argument window overflowed");
                    let reserve = if self.ctx.render_lists.opaque.is_empty() {
                        RenderGraph::reserve_gpu_scene_multi_bin_submission
                    } else {
                        RenderGraph::reserve_hybrid_gpu_scene_multi_bin_submission
                    };
                    let submission = reserve(
                        graph_ctx.graph,
                        key,
                        patched.candidates[0].representative,
                        patched.instances,
                        patched.instances,
                        culled.visible_instances,
                        culled.indirect_arguments,
                        first.indirect_offset,
                        0,
                        indirect_span,
                    );
                    let submissions = graph_ctx.graph.alloc_slice(&[submission]);
                    gpu_scene_family_prepare_plans.push(GpuSceneMultiBinFamilyPreparePlan {
                        submissions,
                        candidates: patched.candidates,
                        instance_table: patched.instances,
                        culled: *culled,
                        target: GpuSceneSubmissionTarget::Prepass {
                            global_state_key,
                            unjittered: true,
                            needs_normal: false,
                            needs_feature_id: false,
                            needs_velocity: false,
                        },
                    });
                    Some(submission)
                })
            } else {
                None
            };

            if let Some((_, source)) = texture_skybox_plan {
                texture_skybox_input = Some(match source {
                    TextureSkyboxSourcePlan::Asset {
                        owner_plan,
                        snapshot,
                    } => {
                        let imported = graph_ctx.graph.import_planned_asset_texture(
                            "Skybox_Asset_Texture",
                            owner_plan,
                            snapshot,
                        );
                        let mip_ready = if let Some(ready) =
                            graph_ctx.graph.planned_asset_texture_ready(owner_plan)
                        {
                            ready
                        } else {
                            let needs_mipmap_generation = snapshot.mip_count > 1
                                && !self
                                    .ctx
                                    .resource_manager
                                    .asset_snapshot_mipmaps_submitted(snapshot);
                            let ready = MipmapFeature::add_asset_texture_to_graph(
                                &mut graph_ctx,
                                imported,
                                needs_mipmap_generation,
                            );
                            graph_ctx
                                .graph
                                .set_planned_asset_texture_ready(owner_plan, ready);
                            ready
                        };
                        TextureSkyboxInput::Graph(mip_ready)
                    }
                    TextureSkyboxSourcePlan::Attachment {
                        source,
                        logical_version,
                    } => TextureSkyboxInput::Attachment {
                        source,
                        logical_version,
                    },
                });
            }

            let mipmap_batch = graph_ctx
                .graph
                .stage_mipmap_requests(mipmap_snapshot.into_requests());
            let mipmap_generator = self.ctx.mipmap_pass.generator_mut();

            // ── 2c. Wire Compute + Shadow Passes ───────────────────────────
            graph_ctx.with_group("Compute", |c| {
                if let Some(batch) = mipmap_batch {
                    MipmapFeature::add_to_graph(c, batch);
                }

                // Visual atmosphere generation is independent from Environment
                // cache readiness. Pending optional star/moon assets therefore
                // suppress only Base/PMREM publication, not the live sky.
                if let (Some(snapshot), Some(cache)) =
                    (atmosphere_snapshot, atmosphere_cache_snapshot)
                {
                    let base_writer = environment_cache_snapshot
                        .filter(|environment| environment.source_type == CubeSourceType::Procedural)
                        .and_then(|environment| environment.base_plan)
                        .and_then(|plan| plan.commit.map(|token| (token, environment_base)))
                        .and_then(|(token, base)| base.map(|base| (token, base)));
                    let atmosphere_output = self.ctx.atmosphere_pass.add_to_graph(
                        c,
                        &snapshot,
                        &cache,
                        base_writer.map(|(_, base)| base),
                    );
                    procedural_skybox_inputs = Some(ProceduralSkyboxInputs {
                        sky_view: atmosphere_output.sky_view,
                        transmittance: atmosphere_output.transmittance,
                        bake_params: atmosphere_output.bake_params,
                    });
                    atmosphere_transmittance = Some(atmosphere_output.transmittance);
                    atmosphere_bake_params = Some(atmosphere_output.bake_params);
                    if let Some((token, base)) = base_writer {
                        c.graph.register_cache_commit(token, &[base]);
                    }
                }

                if let (Some(snapshot), Some(base_cube)) =
                    (environment_cache_snapshot, environment_base)
                {
                    let base_plan = snapshot
                        .base_plan
                        .expect("ready environment cache snapshot must plan a base cube");
                    match snapshot.source_type {
                        CubeSourceType::Procedural => {}
                        CubeSourceType::Equirectangular | CubeSourceType::Cubemap => {
                            if let Some(token) = base_plan.commit {
                                self.ctx.equirect_to_cube_pass.add_to_graph(
                                    c,
                                    source_conversion_snapshot.expect(
                                        "ready texture environment must have a source snapshot",
                                    ),
                                    base_cube,
                                );
                                c.graph.register_cache_commit(token, &[base_cube]);
                            }
                        }
                    }

                    if let (Some(pmrem_plan), Some((pmrem, _, _))) =
                        (snapshot.pmrem_plan, environment_pmrem)
                        && let Some(token) = pmrem_plan.commit
                    {
                        self.ctx
                            .ibl_pass
                            .add_to_graph(c, snapshot, base_cube, pmrem);
                        c.graph.register_cache_commit(token, &[pmrem]);
                    }
                }
            });

            let mut diagnostic_shadow_submissions = None;
            let shadow_atlas_extra_usage = {
                #[cfg(all(
                    feature = "3dgs",
                    feature = "rdg_bench_support",
                    not(target_arch = "wasm32")
                ))]
                {
                    if gaussian_shadow_atlas_readback.is_some() {
                        wgpu::TextureUsages::COPY_SRC
                    } else {
                        wgpu::TextureUsages::empty()
                    }
                }
                #[cfg(not(all(
                    feature = "3dgs",
                    feature = "rdg_bench_support",
                    not(target_arch = "wasm32")
                )))]
                {
                    wgpu::TextureUsages::empty()
                }
            };
            let shadow_output = if let Some(snapshot) = shadow_snapshot {
                let shadow_submissions = if selected_families
                    .intersects(GpuDrivenFamilyMask::SHADOW_2D | GpuDrivenFamilyMask::SHADOW_CUBE)
                {
                    let (patched, _) = gpu_scene_topology
                        .as_ref()
                        .expect("GPU Shadow ownership lost the selected GPU Scene topology");
                    let projection = gpu_scene_projection
                        .expect("GPU Shadow ownership lost its workload projection");
                    let d2 = if selected_families.contains(GpuDrivenFamilyMask::SHADOW_2D) {
                        add_gpu_scene_shadow_family(
                            graph_ctx.graph,
                            self.ctx.gpu_scene_cull,
                            self.ctx.render_lists,
                            snapshot.d2_lights,
                            patched,
                            projection,
                            self.ctx.extracted_scene.scene_id,
                            GPU_SCENE_INSTANCE_CASTS_SHADOW | GPU_SCENE_INSTANCE_SHADOW_2D,
                            "GpuScene_Shadow_2D_Cull",
                            &mut gpu_scene_family_prepare_plans,
                        )
                    } else {
                        reserve_cpu_shadow_family(graph_ctx.graph, snapshot.d2_lights)
                    };
                    let cube = if selected_families.contains(GpuDrivenFamilyMask::SHADOW_CUBE) {
                        add_gpu_scene_shadow_family(
                            graph_ctx.graph,
                            self.ctx.gpu_scene_cull,
                            self.ctx.render_lists,
                            snapshot.cube_lights,
                            patched,
                            projection,
                            self.ctx.extracted_scene.scene_id,
                            GPU_SCENE_INSTANCE_CASTS_SHADOW | GPU_SCENE_INSTANCE_SHADOW_CUBE,
                            "GpuScene_Shadow_Cube_Cull",
                            &mut gpu_scene_family_prepare_plans,
                        )
                    } else {
                        reserve_cpu_shadow_family(graph_ctx.graph, snapshot.cube_lights)
                    };
                    ShadowSubmissions { d2, cube }
                } else {
                    ShadowSubmissions {
                        d2: reserve_cpu_shadow_family(graph_ctx.graph, snapshot.d2_lights),
                        cube: reserve_cpu_shadow_family(graph_ctx.graph, snapshot.cube_lights),
                    }
                };
                diagnostic_shadow_submissions = Some(shadow_submissions);
                graph_ctx.with_group("Shadow", |c| {
                    self.ctx.shadow_pass.add_to_graph(
                        c,
                        snapshot,
                        Some(shadow_submissions),
                        shadow_atlas_extra_usage,
                    )
                })
            } else {
                crate::graph::passes::shadow::ShadowOutput {
                    shadow_2d: None,
                    shadow_cube: None,
                }
            };
            #[cfg(feature = "3dgs")]
            let shadow_output = graph_ctx.with_group("Gaussian_Shadow_Raster", |c| {
                self.ctx.gaussian_shadow_raster_pass.add_to_graph(
                    c,
                    gaussian_shadow_projection,
                    shadow_output,
                    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
                    gaussian_shadow_atlas_readback.as_ref(),
                )
            });

            // ── 2d. Wire Scene Rendering Passes (explicit data-flow) ──────
            //
            // Each pass's `add_to_graph` creates its own transient resources
            // internally and returns typed output structs.  The Composer
            // threads `TextureNodeId` values from producer to consumer —
            // no blackboard lookups remain for mutable resources.

            // Preserve the complete cursor returned by BeforePostProcess so
            // AfterPostProcess observes every updated slot. Each render path
            // overwrites the renderer-owned surface cursor after Present.
            let mut post_scene_blackboard;
            // BasicForward keeps its public blackboard contract (no canonical
            // single-sample depth), while native helpers can sample its 1x/MSAA
            // attachment directly after presentation.
            let helper_scene_depth;

            // Debug view: capture intermediate texture IDs for safe resolution.
            #[cfg(feature = "debug_view")]
            let mut dbg_normals: Option<crate::graph::core::TextureNodeId> = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_velocity: Option<crate::graph::core::TextureNodeId> = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_ssao: Option<crate::graph::core::TextureNodeId> = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_ssgi_raw: Option<crate::graph::core::TextureNodeId> = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_ssgi_denoised: Option<crate::graph::core::TextureNodeId> = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_ssr_raw: Option<crate::graph::core::TextureNodeId> = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_ssr_resolved: Option<crate::graph::core::TextureNodeId> = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_ssr_trace_diagnostic: Option<
                crate::graph::core::TextureNodeId,
            > = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_clustered_params: Option<crate::graph::core::BufferNodeId> = None;
            #[cfg(feature = "debug_view")]
            let mut dbg_clustered_records: Option<crate::graph::core::BufferNodeId> = None;

            // Final surface handle, materialized by the unified PresentPass and
            // optionally advanced by terminal surface overlays.
            let mut current_surface;

            if is_high_fidelity {
                // ────────────────────────────────────────────────────────────
                // HighFidelity pipeline: separate passes, explicit wiring.
                // ────────────────────────────────────────────────────────────

                // ── Scene Rendering Group ──────────────────────────────────

                // let taa_enabled = self.ctx.camera.aa_mode.is_taa();

                let cas_enabled = if let Some(s) = self.ctx.camera.aa_mode.taa_settings() {
                    s.sharpen_intensity > 0.0
                } else {
                    false
                };

                let fxaa_enabled = self.ctx.camera.aa_mode.is_fxaa();

                let (mut active_color, scene_depth, scene_hiz) =
                    graph_ctx.with_group("Scene", |c| {
                        let scene_lights = c.with_group("Scene_Lighting", |c| {
                            import_scene_lighting(c, self.ctx.extracted_scene)
                        });
                        let injected_gpu_lights = self
                            .gpu_local_light_hook
                            .as_mut()
                            .and_then(|hook| c.with_group("Inject_GPU_Local_Lights", |c| hook(c)));
                        let clustered_out = self.ctx.clustered_lighting_pass.add_to_graph(
                            c,
                            clustered_snapshot,
                            ClusteredLightingInputs {
                                cpu_light_metadata_buffer: scene_lights.light_metadata,
                                cpu_light_data_buffer: scene_lights.light_storage,
                                injected_gpu_lights,
                            },
                        );
                        let scene_lighting = ClusteredScreenBindings {
                            light_metadata: Some(clustered_out.final_light_metadata_buffer),
                            lights: Some(clustered_out.final_light_data_buffer),
                            params: self
                                .ctx
                                .clustered_lighting_enabled
                                .then_some(clustered_out.params_buffer),
                            records: if self.ctx.clustered_lighting_enabled {
                                clustered_out.cluster_records
                            } else {
                                None
                            },
                            light_indices: if self.ctx.clustered_lighting_enabled {
                                clustered_out.light_indices
                            } else {
                                None
                            },
                            atmosphere_transmittance,
                            atmosphere_bake_params,
                        };

                        #[cfg(feature = "debug_view")]
                        {
                            dbg_clustered_params = Some(clustered_out.params_buffer);
                            dbg_clustered_records = clustered_out.cluster_records;
                        }

                        let (prepass_out, deferred_depth) = if let Some(snapshot) = prepass_snapshot {
                            let submission = gpu_prepass_submission.unwrap_or_else(|| {
                                c.graph.reserve_scene_submission(SceneSubmissionKey::Prepass {
                                    unjittered: false, needs_normal, needs_feature_id, needs_velocity,
                                })
                            });
                            diagnostic_main_submissions[0] = Some(submission);
                            let defer = c.graph.storage.scene_submissions.opaque_replacements.configure_depth_only(
                                submission, !needs_normal && !needs_feature_id && !needs_velocity && !is_msaa
                                    && self.hooks.iter().any(|(stage, _, hook)| *stage == HookStage::BeforeOpaque && hook.is_some()),
                            );
                            (self.ctx.prepass.add_to_graph(c, submission, snapshot), defer.then_some(submission))
                        } else {
                            let desc = c.frame_config.create_depth_desc(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
                            let scene_depth = c.graph.register_texture("Scene_Depth", desc, false);
                            (crate::graph::passes::prepass::PrepassOutputs {
                                scene_depth, scene_normals: None, feature_id: None, velocity_buffer: None,
                            }, None)
                        };

                        let scene_depth = prepass_out.scene_depth;

                        // 2. SSAO
                        let ssao_output = if let Some(settings) = ssao {
                            let viewport = self.ctx.render_state.uniforms().read().viewport;
                            let snapshot = super::passes::ssao::SsaoSnapshot::for_view(
                                settings.uniforms,
                                viewport,
                                self.ctx.resource_manager.frame_index() as u32,
                                GlobalStateKey::new(
                                    self.ctx.render_state.id,
                                    self.ctx.extracted_scene.scene_id,
                                ),
                            );
                            Some(
                                self.ctx.ssao_pass.add_to_graph(
                                    c,
                                    snapshot,
                                    scene_depth,
                                    prepass_out
                                        .scene_normals
                                        .expect("SSAO requires scene normals from Prepass"),
                                ),
                            )
                        } else {
                            None
                        };

                        // Early opaque-color hooks share the native prepass
                        // depth and one explicitly initialized HDR attachment.
                        let early_color=if self.hooks.iter().any(|(s,_,h)|*s==HookStage::BeforeOpaque&&h.is_some()) {
                            let color=crate::graph::passes::opaque::OpaqueFeature::initialize_color(
                                c,self.ctx.extracted_scene.background.clear_color(),forward_opaque_depth.then_some(scene_depth));
                            let mut cursor=GraphBlackboard {
                                scene_color:Some(color),scene_depth:Some(scene_depth),scene_hiz:None,
                                environment_base_cube:environment_base,environment_pmrem:env_dependency_pmrem,
                                environment_pmrem_max_mip_level,atmosphere_transmittance,atmosphere_bake_params,surface_out,
                            };
                            for (stage,_,hook) in &mut self.hooks {
                                if *stage==HookStage::BeforeOpaque && let Some(hook)=hook.take() {
                                    let previous_depth=cursor.scene_depth;
                                    let previous_hiz=cursor.scene_hiz;
                                    cursor=normalize_hook_cursor(previous_depth,previous_hiz,hook(c.graph,cursor));
                                }
                            }
                            let color=cursor.scene_color.expect("before-opaque hooks must retain HDR color");
                            let depth=cursor.scene_depth.expect("before-opaque hooks must retain native depth");
                            let desc=c.graph.texture_desc(color);
                            assert!(desc.size.width==self.frame_config.width && desc.size.height==self.frame_config.height
                                && desc.size.depth_or_array_layers==1 && desc.format==crate::HDR_TEXTURE_FORMAT
                                && desc.sample_count==1 && desc.mip_level_count==1,
                                "before-opaque color must retain the single-sample HDR frame descriptor");
                            assert_eq!(c.graph.texture_desc(depth),c.graph.texture_desc(scene_depth),
                                "before-opaque depth must retain the native descriptor");
                            Some((color,depth))
                        } else {None};

                        // A depth-writing early hook advances the canonical
                        // depth for Opaque, Hi-Z and all later sampled consumers.
                        let scene_depth=early_color.map_or(scene_depth,|(_,depth)|depth);
                        let scene_depth = if let Some(prepass_submission) = deferred_depth {
                            PrepassFeature::add_deferred_depth_fill(c, prepass_submission, global_state_key, scene_depth)
                        } else {
                            scene_depth
                        };

                        // 3. Opaque
                        let opaque_submission = gpu_opaque_submission.unwrap_or_else(|| {
                            c.graph.reserve_scene_submission(SceneSubmissionKey::Opaque)
                        });
                        diagnostic_main_submissions[1] = Some(opaque_submission);
                        let opaque_out = self.ctx.opaque_pass.add_to_graph(
                            c,
                            opaque_submission,
                            global_state_key,
                            scene_depth,
                            self.ctx.extracted_scene.background.clear_color(),
                            early_color.map(|(color,_)|color),
                            ssss_enabled || ssr_enabled,
                            ssgi_enabled || ssr_enabled,
                            ssr_enabled,
                            ssao_output,
                            shadow_output.shadow_2d,
                            shadow_output.shadow_cube,
                            // env_dependency_base,
                            env_dependency_pmrem,
                            scene_lighting,
                        );

                        let scene_depth = if forward_opaque_depth { opaque_out.active_depth } else { scene_depth };
                        let mut active_color = opaque_out.active_color;
                        // This SSA version may be extended by native marker
                        // depth for GS/transparent occlusion. Screen-space
                        // effects above the late scene passes consume the
                        // canonical depth; publication below selects the newest
                        // sampleable version for hooks and later consumers.
                        let mut active_depth = opaque_out.active_depth;

                        let scene_hiz =
                            needs_scene_hiz.then(|| self.ctx.hiz_pass.add_to_graph(c, scene_depth));

                        // 4. SSSS
                        if ssss_enabled {
                            let ssss_snapshot = self
                                .ctx
                                .ssss_pass
                                .extract(self.ctx.frame_arena, &self.ctx.assets.sss_registry);

                            if is_msaa {
                                let hdr_desc = TextureDesc::new_2d(
                                    c.frame_config.width,
                                    c.frame_config.height,
                                    crate::HDR_TEXTURE_FORMAT,
                                    wgpu::TextureUsages::RENDER_ATTACHMENT
                                        | wgpu::TextureUsages::TEXTURE_BINDING
                                        | wgpu::TextureUsages::COPY_SRC,
                                );
                                // If MSAA is enabled, resolve the opaque output to an intermediate non-MSAA texture for SSSS input.
                                active_color = add_msaa_resolve_pass(c, active_color, hdr_desc);
                            }

                            active_color = self.ctx.ssss_pass.add_to_graph(
                                c,
                                ssss_snapshot,
                                active_color,
                                scene_depth,
                                prepass_out.scene_normals.unwrap(),
                                prepass_out.feature_id.unwrap(),
                                opaque_out.specular_mrt.unwrap(),
                            );

                            if is_msaa {
                                // If MSAA is enabled, synchronize the SSSS output back to an MSAA texture for downstream passes (Skybox, Transparent) that expect MSAA input.
                                // This avoids redundant MSAA resolve + re-multisample operations.
                                let snapshot = self
                                    .ctx
                                    .msaa_sync_pass
                                    .extract(self.frame_config.msaa_samples);
                                active_color =
                                    self.ctx
                                        .msaa_sync_pass
                                        .add_to_graph(c, snapshot, active_color);
                            }
                        }

                        // 5. Skybox
                        if needs_skybox {
                            let draw = if let Some((snapshot, _)) = texture_skybox_plan {
                                texture_skybox_input.map(|input| {
                                    self.ctx.skybox_pass.texture_draw_request(snapshot, input)
                                })
                            } else if let Some(snapshot) = procedural_skybox_snapshot {
                                procedural_skybox_inputs.map(|inputs| {
                                    self.ctx
                                        .skybox_pass
                                        .procedural_draw_request(snapshot, inputs)
                                })
                            } else if let Some(snapshot) = gradient_skybox_snapshot {
                                Some(self.ctx.skybox_pass.gradient_draw_request(snapshot))
                            } else {
                                None
                            };
                            if let Some(draw) = draw {
                                active_color =
                                    draw.add_to_graph(c, active_color, opaque_out.active_depth);
                            }
                        }

                        if ssgi_enabled {
                            let ssgi_out = self.ctx.ssgi_pass.add_to_graph(
                                c,
                                ssgi_snapshot
                                    .expect("SSGI snapshot missing")
                                    .with_followup_resolve(ssr_enabled || taa_enabled),
                                active_color,
                                scene_depth,
                                scene_hiz.expect("SSGI requires Hi-Z pyramid"),
                                prepass_out
                                    .scene_normals
                                    .expect("SSGI requires scene normals from Prepass"),
                                prepass_out
                                    .velocity_buffer
                                    .expect("SSGI requires motion vectors from Prepass"),
                                opaque_out
                                    .material_mrt
                                    .expect("SSGI requires opaque material MRT"),
                                env_dependency_pmrem,
                            );

                            #[cfg(feature = "debug_view")]
                            {
                                dbg_ssgi_raw = Some(ssgi_out.raw_indirect);
                                dbg_ssgi_denoised = Some(ssgi_out.clean_indirect);
                            }

                            active_color = ssgi_out.merged_color;
                        }

                        if ssr_enabled {
                            let ssr_out = self.ctx.ssr_pass.add_to_graph(
                                c,
                                ssr_snapshot.expect("SSR snapshot missing"),
                                active_color,
                                scene_depth,
                                scene_hiz.expect("SSR requires Hi-Z pyramid"),
                                prepass_out
                                    .scene_normals
                                    .expect("SSR requires scene normals from Prepass"),
                                prepass_out
                                    .velocity_buffer
                                    .expect("SSR requires motion vectors from Prepass"),
                                opaque_out
                                    .material_mrt
                                    .expect("SSR requires opaque material MRT"),
                                opaque_out
                                    .specular_mrt
                                    .expect("SSR requires opaque specular MRT"),
                                opaque_out
                                    .reflectance_mrt
                                    .expect("SSR requires reflectance MRT"),
                                opaque_out
                                    .indirect_specular_mrt
                                    .expect("SSR requires indirect specular MRT"),
                            );

                            #[cfg(feature = "debug_view")]
                            {
                                dbg_ssr_raw = Some(ssr_out.raw_reflection);
                                dbg_ssr_resolved = Some(ssr_out.clean_reflection);
                                dbg_ssr_trace_diagnostic = ssr_out.raw_diagnostic;
                            }

                            active_color = ssr_out.merged_color;
                        }

                        // ── 6. TAA Resolve ────────────────────────────────────────────
                        // Resolve temporal anti-aliasing before bloom/tone-mapping.
                        // The resolved colour replaces post_transparent_color for
                        // downstream post-processing.
                        if taa_enabled && let Some(velocity) = prepass_out.velocity_buffer {
                            c.with_group("TAA_System", |c| {
                                active_color = self.ctx.taa_pass.add_to_graph(
                                    c,
                                    taa_snapshot
                                        .expect("TAA snapshot missing")
                                        .with_cas_output(cas_enabled)
                                        .with_ssr_reactivity(ssr_enabled),
                                    active_color,
                                    velocity,
                                    scene_depth,
                                );

                                // ── 6b. CAS (Contrast Adaptive Sharpening) ────────────
                                // Recover fine detail lost to temporal filtering.
                                if cas_enabled {
                                    let taa_settings = self
                                        .ctx
                                        .camera
                                        .aa_mode
                                        .taa_settings()
                                        .expect("CAS requires TAA settings");
                                    let snapshot = self.ctx.cas_pass.extract(
                                        taa_settings.sharpen_intensity,
                                        self.frame_config.hdr_format,
                                    );
                                    active_color =
                                        self.ctx.cas_pass.add_to_graph(c, snapshot, active_color);
                                }
                            });

                            if needs_post_taa_depth {
                                let depth_submission = gpu_post_taa_depth_submission
                                    .unwrap_or_else(|| {
                                        c.graph.reserve_scene_submission(
                                            SceneSubmissionKey::Prepass {
                                                unjittered: true,
                                                needs_normal: false,
                                                needs_feature_id: false,
                                                needs_velocity: false,
                                            },
                                        )
                                    });
                                let depth_snapshot = self
                                    .ctx
                                    .post_taa_depth_prepass
                                    .extract_unjittered_depth(global_state_key);
                                active_depth = self
                                    .ctx
                                    .post_taa_depth_prepass
                                    .add_to_graph(c, depth_submission, depth_snapshot)
                                    .scene_depth;
                            }
                        }

                        // Gaussian's opaque-depth samples must use the same
                        // projection as its late rasterization; marker writes
                        // below extend active_depth without changing this base.
                        #[cfg(feature = "3dgs")]
                        let gaussian_opaque_depth = if taa_enabled {
                            active_depth
                        } else {
                            scene_depth
                        };

                        // PlayCanvas-style annotation Base: full-opacity HDR
                        // colour plus reverse-Z depth before Gaussian work.
                        // Foreground splats subsequently cover the marker;
                        // splats behind its anchor fail their depth test.
                        if let Some(marker_snapshot) = stage_world_marker_snapshot(
                            c,
                            true,
                            None,
                            world_marker_batches,
                            &world_marker_layout,
                            &world_marker_atlases,
                            world_marker_view_projection,
                            world_marker_viewport,
                            crate::HDR_TEXTURE_FORMAT,
                            Some(self.frame_config.depth_format),
                            self.frame_config.msaa_samples,
                        ) {
                            let marker_outputs = self.ctx.world_marker_base_pass.add_base_to_graph(
                                c,
                                marker_snapshot,
                                active_color,
                                active_depth,
                            );
                            active_color = marker_outputs.color;
                            active_depth = marker_outputs.depth;
                        }

                        #[cfg(feature = "3dgs")]
                        if let Some(snapshot) = gaussian_snapshot {
                            // 7a. Gaussian Splatting
                            c.with_group("3D_Gaussian_Splatting", |c| {
                                let gaussian_outputs =
                                    self.ctx.gaussian_splatting_pass.add_to_graph(
                                        c,
                                        snapshot,
                                        gaussian_residency_ready.expect(
                                            "staged Gaussian snapshot missing residency producer",
                                        ),
                                        active_color,
                                        active_depth,
                                        gaussian_opaque_depth,
                                        GaussianNativeLightingInput::new(
                                            shadow_output.shadow_2d,
                                            shadow_output.shadow_cube,
                                            env_dependency_pmrem,
                                            scene_lighting,
                                        ),
                                    );
                                active_color = gaussian_outputs.color;
                                // Auxiliary surface nodes are already owned by the graph.
                                let _ = gaussian_outputs.native_surface;
                            });
                        }

                        // Custom effects may write the current HDR/depth before
                        // native transmission and transparent surfaces consume it.
                        let mut transparent_cursor = GraphBlackboard {
                            scene_color: Some(active_color),
                            scene_depth: Some(active_depth),
                            scene_hiz: None,
                            environment_base_cube: environment_base,
                            environment_pmrem: env_dependency_pmrem,
                            environment_pmrem_max_mip_level,
                            atmosphere_transmittance,
                            atmosphere_bake_params,
                            surface_out,
                        };
                        for (stage, _, hook_opt) in &mut self.hooks {
                            if *stage == HookStage::BeforeTransparent
                                && let Some(hook) = hook_opt.take()
                            {
                                let previous_depth = transparent_cursor.scene_depth;
                                let previous_hiz = transparent_cursor.scene_hiz;
                                transparent_cursor = normalize_hook_cursor(
                                    previous_depth,
                                    previous_hiz,
                                    hook(c.graph, transparent_cursor),
                                );
                            }
                        }
                        active_color = transparent_cursor.scene_color.unwrap_or(active_color);
                        active_depth = transparent_cursor.scene_depth.unwrap_or(active_depth);

                        // 7. Transmission Copy
                        let mut transmission_tex = if has_transmission {
                            Some(
                                self.ctx
                                    .transmission_copy_pass
                                    .add_to_graph(c, active_color),
                            )
                        } else {
                            None
                        };

                        // 8. Transparent. Optional sort-depth hooks partition
                        // the finalized queue without changing its native keys.
                        let mut cutoffs = self
                            .hooks
                            .iter()
                            .filter_map(|(stage, _, _)| {
                                if let HookStage::AfterTransparentDepth(cutoff) = stage {
                                    Some(*cutoff)
                                } else {
                                    None
                                }
                            })
                            .collect::<Vec<_>>();
                        cutoffs.sort_unstable();
                        cutoffs.dedup();
                        let segmented = !cutoffs.is_empty();
                        let mut range_start = 0;
                        for cutoff in cutoffs {
                            let range_end = RenderKey::transparent(
                                crate::pipeline::RenderPipelineId(0),
                                0,
                                0.,
                                Some(cutoff as f32),
                            )
                            .bits();
                            let outputs = self
                                .ctx
                                .transparent_pass
                                .add_range_to_graph_with_depth_access(
                                    c,
                                    global_state_key,
                                    active_color,
                                    active_depth,
                                    transmission_tex,
                                    ssao_output,
                                    shadow_output.shadow_2d,
                                    shadow_output.shadow_cube,
                                    scene_lighting,
                                    !self.ctx.render_lists.transparent.is_empty(),
                                    self.ctx.render_lists.transparent_writes_depth,
                                    Some(range_start..range_end),
                                );
                            active_color = outputs.color;
                            active_depth = outputs.active_depth;
                            let mut cursor = GraphBlackboard {
                                scene_color: Some(active_color),
                                scene_depth: Some(active_depth),
                                scene_hiz: None,
                                environment_base_cube: environment_base,
                                environment_pmrem: env_dependency_pmrem,
                                environment_pmrem_max_mip_level,
                                atmosphere_transmittance,
                                atmosphere_bake_params,
                                surface_out,
                            };
                            for (stage, _, hook_opt) in &mut self.hooks {
                                if *stage == HookStage::AfterTransparentDepth(cutoff)
                                    && let Some(hook) = hook_opt.take()
                                {
                                    let previous_depth = cursor.scene_depth;
                                    let previous_hiz = cursor.scene_hiz;
                                    cursor = normalize_hook_cursor(
                                        previous_depth,
                                        previous_hiz,
                                        hook(c.graph, cursor),
                                    );
                                }
                            }
                            active_color = cursor.scene_color.unwrap_or(active_color);
                            active_depth = cursor.scene_depth.unwrap_or(active_depth);
                            // The next transparent segment must refract the
                            // current scene, including the intervening hook.
                            if has_transmission {
                                transmission_tex = Some(
                                    self.ctx
                                        .transmission_copy_pass
                                        .add_to_graph(c, active_color),
                                );
                            }
                            range_start = range_end;
                        }
                        let transparent_outputs = self
                            .ctx
                            .transparent_pass
                            .add_range_to_graph_with_depth_access(
                                c,
                                global_state_key,
                                active_color,
                                active_depth,
                                transmission_tex,
                                ssao_output,
                                shadow_output.shadow_2d,
                                shadow_output.shadow_cube,
                                scene_lighting,
                                !self.ctx.render_lists.transparent.is_empty(),
                                self.ctx.render_lists.transparent_writes_depth,
                                segmented.then_some(range_start..u64::MAX),
                            );
                        active_color = transparent_outputs.color;
                        active_depth = transparent_outputs.active_depth;

                        let (published_depth, published_hiz) = publish_post_transparent_depth(
                            is_msaa,
                            scene_depth,
                            active_depth,
                            scene_hiz,
                        );

                        // Capture intermediate IDs for debug view resolution.
                        #[cfg(feature = "debug_view")]
                        {
                            dbg_normals = prepass_out.scene_normals;
                            dbg_velocity = prepass_out.velocity_buffer;
                            dbg_ssao = ssao_output;
                        }

                        (active_color, published_depth, published_hiz)
                    });

                // ── Before-Post-Process Hooks ──────────────────────────────
                let mut blackboard = GraphBlackboard {
                    scene_color: Some(active_color),
                    scene_depth: Some(scene_depth),
                    scene_hiz,
                    environment_base_cube: environment_base,
                    environment_pmrem: env_dependency_pmrem,
                    environment_pmrem_max_mip_level,
                    atmosphere_transmittance,
                    atmosphere_bake_params,
                    surface_out,
                };
                let outline_scene_depth = Some(scene_depth);
                for (stage, _, hook_opt) in &mut self.hooks {
                    if *stage == HookStage::BeforePostProcess
                        && let Some(hook) = hook_opt.take()
                    {
                        let previous_depth = blackboard.scene_depth;
                        let previous_hiz = blackboard.scene_hiz;
                        blackboard = normalize_hook_cursor(
                            previous_depth,
                            previous_hiz,
                            hook(graph_ctx.graph, blackboard),
                        );
                    }
                }
                active_color = require_before_post_process_scene_color(blackboard.scene_color);

                let outline_mask_depth = outline_enabled.then(|| {
                    self.ctx.outline_mask_pass.add_outline_mask_to_graph(
                        &mut graph_ctx,
                        GlobalStateKey::new(
                            self.ctx.render_state.id,
                            self.ctx.extracted_scene.scene_id,
                        ),
                    )
                });

                // ── Post-Processing Group ──────────────────────────────────
                // Every stage renders into a transient LDR target.  The unified
                // PresentPass appended below is the sole writer of the surface,
                // so no post-process pass needs to know whether it happens to be
                // the final stage.
                #[cfg_attr(not(feature = "debug_view"), allow(unused_mut))]
                let mut current_target = graph_ctx.with_group("PostProcess", |ctx| {
                    // Bloom (internally flattened into Bloom_System subgroup)
                    let settings = self.ctx.scene.pass_settings();
                    if let Some(snapshot) = settings.bloom {
                        active_color =
                            self.ctx
                                .bloom_pass
                                .add_to_graph(ctx, snapshot, active_color);
                    }

                    // ToneMapping: HDR → LDR, into a transient target.
                    let lut = tone_lut_request.and_then(|id| {
                        let snapshot = ctx.graph.storage.asset_texture_plans.state(id)?.ready?;
                        if snapshot.view_dimension != wgpu::TextureViewDimension::D3
                            || !filterable_asset_texture_supported(
                                &self.ctx.wgpu_ctx.device,
                                snapshot,
                            )
                        {
                            return None;
                        }
                        // Share another consumer's mip-ready node. Grading only samples level zero.
                        Some(
                            ctx.graph
                                .planned_asset_texture_ready(id)
                                .unwrap_or_else(|| {
                                    ctx.graph.import_planned_asset_texture(
                                        "ToneMap_LUT",
                                        id,
                                        snapshot,
                                    )
                                }),
                        )
                    });
                    let snapshot = crate::graph::passes::tone_mapping::ToneMappingSnapshot {
                        mode: settings.tone_mode,
                        output_format: self.frame_config.surface_format,
                        global_state_key: GlobalStateKey::new(
                            self.ctx.render_state.id,
                            self.ctx.extracted_scene.scene_id,
                        ),
                        uniforms: settings.tone_uniforms,
                        lut,
                    };
                    active_color = self
                        .ctx
                        .tone_map_pass
                        .add_to_graph(ctx, snapshot, active_color);

                    // Selection annotations stay out of TAA history and bloom,
                    // retain stable LDR color, and can be smoothed by FXAA.
                    if let (Some(mask), Some(depth)) = (outline_mask_depth, outline_scene_depth) {
                        let settings = &live_scene
                            .expect("outline draws require a live selection")
                            .outline;
                        let snapshot = self.ctx.outline_pass.extract(
                            settings.color,
                            settings.width,
                            settings.depth_bias,
                            self.frame_config.surface_format,
                        );
                        let snapshot = snapshot.with_pixel_bounds(outline_pixel_bounds);
                        active_color = self.ctx.outline_pass.add_to_graph(
                            ctx,
                            snapshot,
                            active_color,
                            mask,
                            depth,
                        );
                    }

                    // FXAA: anti-alias the LDR result into a second transient
                    // target.
                    if fxaa_enabled {
                        let fxaa_settings = self
                            .ctx
                            .camera
                            .aa_mode
                            .fxaa_settings()
                            .expect("FXAA settings must exist when FXAA is enabled");
                        let snapshot = self
                            .ctx
                            .fxaa_pass
                            .extract(fxaa_settings.quality(), self.frame_config.surface_format);
                        active_color = self.ctx.fxaa_pass.add_to_graph(ctx, snapshot, active_color);
                    }

                    active_color
                });

                // ── Debug View Override ────────────────────────────────────
                // Resolve the semantic DebugViewMode to a concrete
                // TextureNodeId, then blit it onto the surface.  Targets
                // whose producer was disabled (e.g. SSAO off) safely
                // resolve to None — no pass is injected.
                // Material-override modes are handled separately via shader
                // defines and do not use this post-process path.
                #[cfg(feature = "debug_view")]
                {
                    use crate::graph::render_state::DebugViewTarget;
                    let target = DebugViewTarget::from_mode(self.ctx.camera.debug_view.mode);
                    let source: Option<crate::graph::core::TextureNodeId> = match target {
                        DebugViewTarget::SceneNormal => dbg_normals,
                        DebugViewTarget::Velocity => dbg_velocity,
                        DebugViewTarget::SsaoRaw => dbg_ssao,
                        DebugViewTarget::SceneDepth | DebugViewTarget::ClusterHeatmap => {
                            blackboard.scene_depth
                        }
                        DebugViewTarget::SsgiRaw => dbg_ssgi_raw,
                        DebugViewTarget::SsgiDenoised => dbg_ssgi_denoised,
                        DebugViewTarget::SsrRaw => dbg_ssr_raw,
                        DebugViewTarget::SsrResolved => dbg_ssr_resolved,
                        DebugViewTarget::SsrTraceDebug => dbg_ssr_trace_diagnostic,
                        DebugViewTarget::None => None,
                    };

                    if let Some(src) = source
                        && let Some(snapshot) = self.ctx.debug_view_pass.extract(
                            &self.ctx.camera,
                            self.frame_config.surface_format,
                            target,
                        )
                    {
                        let clustered = if target == DebugViewTarget::ClusterHeatmap {
                            ClusteredScreenBindings {
                                light_metadata: None,
                                lights: None,
                                params: dbg_clustered_params,
                                records: dbg_clustered_records,
                                light_indices: None,
                                atmosphere_transmittance: None,
                                atmosphere_bake_params: None,
                            }
                        } else {
                            ClusteredScreenBindings::default()
                        };

                        current_target = self.ctx.debug_view_pass.add_to_graph(
                            &mut graph_ctx,
                            snapshot,
                            src,
                            current_target,
                            clustered,
                        );
                    }
                }

                // ── Present ────────────────────────────────────────────────
                // Forward the final LDR target onto the swap-chain surface.  In
                // the common case (target already matches the surface format and
                // size) the graph compiler folds this blit away, rewiring the
                // last real pass to target the surface directly.
                if let Some(capture_out) = frame_capture_out {
                    self.ctx.frame_capture_present_pass.add_capture_to_graph(
                        &mut graph_ctx,
                        current_target,
                        capture_out,
                    );
                }
                // Materialize the post-processed image on the external surface
                // before a load-preserving overlay mutates it. If the overlay
                // precedes Present, the Present-fold optimization can retarget
                // only that final load pass to an uninitialized swap-chain
                // image, losing the scene underneath the marker.
                current_surface =
                    self.ctx
                        .present_pass
                        .add_to_graph(&mut graph_ctx, current_target, surface_out);

                // Myth's stable-UI adaptation of the PlayCanvas Overlay: draw
                // the faint, depth-free layer after post-processing and after
                // Present so its opacity is exposure-independent, TAA cannot
                // smear it, and the surface already contains the scene. It is
                // deliberately scheduled after the capture branch; callers
                // that require marker-free captures must also suppress Base
                // submission for that capture frame.
                if let Some(marker_snapshot) = stage_world_marker_snapshot(
                    &mut graph_ctx,
                    false,
                    None,
                    world_marker_batches,
                    &world_marker_layout,
                    &world_marker_atlases,
                    world_marker_view_projection,
                    world_marker_viewport,
                    self.frame_config.surface_format,
                    None,
                    1,
                ) {
                    current_surface = self.ctx.world_marker_overlay_pass.add_overlay_to_graph(
                        &mut graph_ctx,
                        marker_snapshot,
                        current_surface,
                    );
                }

                post_scene_blackboard = GraphBlackboard {
                    scene_color: Some(active_color),
                    surface_out: current_surface,
                    ..blackboard
                };
                helper_scene_depth = post_scene_blackboard.scene_depth;
            } else {
                // BasicForward pipeline: single-pass LDR rendering.

                let (mut scene_color, basic_depth) = graph_ctx.with_group("BasicForward", |c| {
                    let scene_lights = c.with_group("Scene_Lighting", |c| {
                        import_scene_lighting(c, self.ctx.extracted_scene)
                    });
                    let injected_gpu_lights = self
                        .gpu_local_light_hook
                        .as_mut()
                        .and_then(|hook| c.with_group("Inject_GPU_Local_Lights", |c| hook(c)));
                    let clustered_out = self.ctx.clustered_lighting_pass.add_to_graph(
                        c,
                        clustered_snapshot,
                        ClusteredLightingInputs {
                            cpu_light_metadata_buffer: scene_lights.light_metadata,
                            cpu_light_data_buffer: scene_lights.light_storage,
                            injected_gpu_lights,
                        },
                    );
                    let scene_lighting = ClusteredScreenBindings {
                        light_metadata: Some(clustered_out.final_light_metadata_buffer),
                        lights: Some(clustered_out.final_light_data_buffer),
                        params: self
                            .ctx
                            .clustered_lighting_enabled
                            .then_some(clustered_out.params_buffer),
                        records: if self.ctx.clustered_lighting_enabled {
                            clustered_out.cluster_records
                        } else {
                            None
                        },
                        light_indices: if self.ctx.clustered_lighting_enabled {
                            clustered_out.light_indices
                        } else {
                            None
                        },
                        atmosphere_transmittance,
                        atmosphere_bake_params,
                    };
                    let skybox = if needs_skybox {
                        if let Some((snapshot, _)) = texture_skybox_plan {
                            texture_skybox_input.map(|input| {
                                self.ctx.skybox_pass.texture_draw_request(snapshot, input)
                            })
                        } else if let Some(snapshot) = procedural_skybox_snapshot {
                            procedural_skybox_inputs.map(|inputs| {
                                self.ctx
                                    .skybox_pass
                                    .procedural_draw_request(snapshot, inputs)
                            })
                        } else if let Some(snapshot) = gradient_skybox_snapshot {
                            Some(self.ctx.skybox_pass.gradient_draw_request(snapshot))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let opaque_submission = gpu_opaque_submission.unwrap_or_else(|| {
                        c.graph.reserve_scene_submission(SceneSubmissionKey::Opaque)
                    });
                    diagnostic_main_submissions[0] = Some(opaque_submission);
                    self.ctx.simple_forward_pass.add_to_graph(
                        c,
                        opaque_submission,
                        global_state_key,
                        self.ctx.extracted_scene.background.clear_color(),
                        skybox,
                        shadow_output.shadow_2d,
                        shadow_output.shadow_cube,
                        env_dependency_pmrem,
                        scene_lighting,
                    )
                });

                helper_scene_depth = Some(basic_depth);

                // BasicForward has no built-in post-processing chain, but its
                // completed LDR scene is still the BeforePostProcess boundary.
                // Preserve the same one-shot hook ordering and blackboard
                // cursor semantics as HighFidelity before capture/present.
                let mut blackboard = GraphBlackboard {
                    scene_color: Some(scene_color),
                    scene_depth: None,
                    scene_hiz: None,
                    environment_base_cube: environment_base,
                    environment_pmrem: env_dependency_pmrem,
                    environment_pmrem_max_mip_level,
                    atmosphere_transmittance,
                    atmosphere_bake_params,
                    surface_out,
                };
                for (stage, _, hook_opt) in &mut self.hooks {
                    if *stage == HookStage::BeforePostProcess
                        && let Some(hook) = hook_opt.take()
                    {
                        let previous_depth = blackboard.scene_depth;
                        let previous_hiz = blackboard.scene_hiz;
                        blackboard = normalize_hook_cursor(
                            previous_depth,
                            previous_hiz,
                            hook(graph_ctx.graph, blackboard),
                        );
                    }
                }
                scene_color = require_before_post_process_scene_color(blackboard.scene_color);

                // BasicForward can opt into selection without enabling HDR or
                // other post effects. Rasterize a single-sample depth only while
                // selection needs occlusion, including when main color uses MSAA.
                if outline_enabled {
                    let key = GlobalStateKey::new(
                        self.ctx.render_state.id,
                        self.ctx.extracted_scene.scene_id,
                    );
                    let depth = self
                        .ctx
                        .outline_scene_depth_pass
                        .add_outline_occlusion_to_graph(&mut graph_ctx, key);
                    let mask = self
                        .ctx
                        .outline_mask_pass
                        .add_outline_mask_to_graph(&mut graph_ctx, key);
                    let settings = &live_scene
                        .expect("outline draws require a live selection")
                        .outline;
                    let snapshot = self.ctx.outline_pass.extract(
                        settings.color,
                        settings.width,
                        settings.depth_bias,
                        self.frame_config.surface_format,
                    );
                    let snapshot = snapshot.with_pixel_bounds(outline_pixel_bounds);
                    scene_color = self.ctx.outline_pass.add_to_graph(
                        &mut graph_ctx,
                        snapshot,
                        scene_color,
                        mask,
                        depth,
                    );
                }

                // ── Present ────────────────────────────────────────────────
                // Forward the rendered LDR image onto the swap-chain surface
                // (folded away at compile time in the common case).
                if let Some(capture_out) = frame_capture_out {
                    self.ctx.frame_capture_present_pass.add_capture_to_graph(
                        &mut graph_ctx,
                        scene_color,
                        capture_out,
                    );
                }
                current_surface =
                    self.ctx
                        .present_pass
                        .add_to_graph(&mut graph_ctx, scene_color, surface_out);

                // BasicForward has no split scene depth into which a Base can
                // safely write.  Preserve the public primitive's visibility
                // with one full-opacity, depth-free LDR layer instead of
                // rendering only the normal 25% discovery overlay. As in the
                // HighFidelity path, mutate the already materialized external
                // surface so a load operation cannot be folded onto an empty
                // swap-chain image.
                if let Some(marker_snapshot) = stage_world_marker_snapshot(
                    &mut graph_ctx,
                    false,
                    Some(1.0),
                    world_marker_batches,
                    &world_marker_layout,
                    &world_marker_atlases,
                    world_marker_view_projection,
                    world_marker_viewport,
                    self.frame_config.surface_format,
                    None,
                    1,
                ) {
                    current_surface = self.ctx.world_marker_overlay_pass.add_overlay_to_graph(
                        &mut graph_ctx,
                        marker_snapshot,
                        current_surface,
                    );
                }

                post_scene_blackboard = GraphBlackboard {
                    scene_color: Some(scene_color),
                    surface_out: current_surface,
                    ..blackboard
                };
            }

            // Shared terminal editing layer on both render paths. Use this
            // frame's clean camera after Present has materialized the scene.
            // The earlier final-LDR capture and all temporal-history writers
            // remain independent; custom UI hooks consume the helper surface.
            if self.ctx.show_helpers
                && let Some(view) = myth_gizmos::HelperView::new(
                    self.ctx.camera.unjittered_projection * self.ctx.camera.view_matrix,
                    glam::Vec2::new(
                        self.frame_config.width as f32,
                        self.frame_config.height as f32,
                    ),
                )
            {
                post_scene_blackboard.surface_out = self.ctx.helper_mesh_pass.add_to_graph(
                    &mut graph_ctx,
                    &view,
                    helper_batches,
                    post_scene_blackboard.surface_out,
                );
                post_scene_blackboard.surface_out = self.ctx.helper_pass.add_to_graph(
                    &mut graph_ctx,
                    &view,
                    helper_batches,
                    post_scene_blackboard.surface_out,
                    helper_scene_depth,
                );
            }

            // ── After-Post-Process Hooks (UI, debug overlays) ──────────────
            {
                for (stage, _, hook_opt) in &mut self.hooks {
                    if *stage == HookStage::AfterPostProcess
                        && let Some(hook) = hook_opt.take()
                    {
                        let previous_depth = post_scene_blackboard.scene_depth;
                        let previous_hiz = post_scene_blackboard.scene_hiz;
                        post_scene_blackboard = normalize_hook_cursor(
                            previous_depth,
                            previous_hiz,
                            hook(&mut graph, post_scene_blackboard),
                        );
                    }
                }
            }

            // ━━━ 3. Compile & Execute RDG ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            // Logical topology, DPE, lifetimes, and submission demand are all
            // CPU-only and intentionally complete before waiting for a
            // swap-chain image.
            graph.compile_topology_for_composer();

            let mut gpu_scene_live_submission = false;
            for submission in diagnostic_main_submissions.into_iter().flatten() {
                let (cpu, gpu) = graph
                    .storage
                    .scene_submissions
                    .live_backend_presence(submission)
                    .expect("main diagnostics retained a stale scene submission");
                gpu_scene_live_submission |= gpu;
                rdg_diagnostics.record_live_scene_submissions(
                    RdgSceneSubmissionFamily::MainPrepass,
                    RdgSceneSubmissionBackend::CpuDirect,
                    u32::from(cpu),
                );
                rdg_diagnostics.record_live_scene_submissions(
                    RdgSceneSubmissionFamily::MainPrepass,
                    RdgSceneSubmissionBackend::GpuDriven,
                    u32::from(gpu),
                );
            }
            if let Some(submissions) = diagnostic_shadow_submissions {
                for (family, family_submissions) in [
                    (RdgSceneSubmissionFamily::Shadow2D, submissions.d2),
                    (RdgSceneSubmissionFamily::ShadowCube, submissions.cube),
                ] {
                    for &submission in family_submissions {
                        let (cpu, gpu) = graph
                            .storage
                            .scene_submissions
                            .live_backend_presence(submission)
                            .expect("shadow diagnostics retained a stale scene submission");
                        gpu_scene_live_submission |= gpu;
                        rdg_diagnostics.record_live_scene_submissions(
                            family,
                            RdgSceneSubmissionBackend::CpuDirect,
                            u32::from(cpu),
                        );
                        rdg_diagnostics.record_live_scene_submissions(
                            family,
                            RdgSceneSubmissionBackend::GpuDriven,
                            u32::from(gpu),
                        );
                    }
                }
            }

            // ━━━ 3a. Acquire and Late-bind Render Target ━━━━━━━━━━━━━━━
            rdg_diagnostics.enter_phase(RdgFramePhase::AcquireTarget);

            #[cfg(test)]
            if let Some(reason) = self.forced_surface_acquisition_failure {
                rdg_diagnostics.mark_surface_acquisition_failed(reason);
                return;
            }

            if let Some(surface) = &self.ctx.wgpu_ctx.surface {
                let (output, suboptimal) = match surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
                    wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
                    failure => {
                        let reason = classify_surface_acquisition_failure(&failure)
                            .expect("successful surface acquisition entered the failure branch");
                        match reason {
                            RdgSurfaceAcquireFailure::Outdated => {
                                if let Some(config) = &self.ctx.wgpu_ctx.config {
                                    surface.configure(&self.ctx.wgpu_ctx.device, config);
                                }
                            }
                            RdgSurfaceAcquireFailure::Lost => {
                                // Surface recreation needs the frontend-owned window handle.
                                // Publish a lock-free request for AppRunner to service before
                                // the next frame rather than retrying this dead surface forever.
                                self.ctx.wgpu_ctx.request_surface_recreation();
                            }
                            RdgSurfaceAcquireFailure::Timeout
                            | RdgSurfaceAcquireFailure::Occluded
                            | RdgSurfaceAcquireFailure::Validation => {}
                        }
                        if rdg_diagnostics.mark_surface_acquisition_failed(reason) {
                            match reason {
                                RdgSurfaceAcquireFailure::Timeout => {
                                    log::trace!(
                                        "Skipped frame: timed out acquiring swap-chain surface"
                                    );
                                }
                                RdgSurfaceAcquireFailure::Occluded => {
                                    log::debug!("Skipped frame: swap-chain surface is occluded");
                                }
                                RdgSurfaceAcquireFailure::Outdated => {
                                    log::debug!(
                                        "Skipped frame: reconfigured outdated swap-chain surface"
                                    );
                                }
                                RdgSurfaceAcquireFailure::Lost => {
                                    log::warn!(
                                        "Skipped frame: lost swap-chain surface must be recreated by the application"
                                    );
                                }
                                RdgSurfaceAcquireFailure::Validation => {
                                    log::error!(
                                        "Validation error while acquiring swap-chain surface"
                                    );
                                }
                            }
                        }
                        return;
                    }
                };

                if !render_target_matches_desc(
                    &output.texture,
                    surface_desc,
                    RenderTargetFormatContract::SurfaceViewFamily,
                ) {
                    drop(output);
                    if let Some(config) = &self.ctx.wgpu_ctx.config {
                        surface.configure(&self.ctx.wgpu_ctx.device, config);
                    }
                    if rdg_diagnostics
                        .mark_surface_acquisition_failed(RdgSurfaceAcquireFailure::Outdated)
                    {
                        log::warn!(
                            "Acquired swap-chain target no longer matches the compiled RDG descriptor"
                        );
                    }
                    return;
                }

                rdg_diagnostics.mark_target_acquired(RdgRenderTargetKind::Surface, suboptimal);
                if suboptimal {
                    reconfigure_after_present = true;
                    log::debug!(
                        "Acquired suboptimal swap-chain surface; reconfiguring after present"
                    );
                }
                surface_view_tracked = Tracked::with_id(
                    output.texture.create_view(&wgpu::TextureViewDescriptor {
                        format: Some(view_format),
                        ..Default::default()
                    }),
                    0,
                );
                surface_output = Some(output);
            } else if let Some(texture) = &self.ctx.wgpu_ctx.headless_texture {
                if !render_target_matches_desc(
                    texture,
                    surface_desc,
                    RenderTargetFormatContract::Exact,
                ) {
                    rdg_diagnostics.mark_resource_materialization_failed(
                        RdgResourceMaterializationFailure::RenderTargetDescriptorDrift,
                    );
                    return;
                }
                rdg_diagnostics.mark_target_acquired(RdgRenderTargetKind::Headless, false);
                surface_view_tracked = Tracked::with_id(
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        format: Some(view_format),
                        ..Default::default()
                    }),
                    0,
                );
                surface_output = None;
            } else {
                unreachable!("render-target presence was checked before graph construction");
            }

            // SAFETY: both physical views were declared before `graph`, so
            // every early return drops the graph first; the success path also
            // drops it explicitly before either view below.
            unsafe {
                graph.bind_late_external_texture(surface_out, &surface_view_tracked);
            }
            if let Some(capture_out) = frame_capture_out {
                // SAFETY: the capture view was declared before `graph`, so
                // every early return drops the graph first; the success path
                // also drops it explicitly below.
                unsafe {
                    graph.bind_late_external_texture(
                        capture_out,
                        frame_capture_view_tracked.as_ref().unwrap(),
                    );
                }
            }
            graph.materialize_transient_resources(
                self.ctx.transient_pool,
                &self.ctx.wgpu_ctx.device,
            );
            let (scene_buffers, global_buffers) = {
                let resource_manager = &mut *self.ctx.resource_manager;
                let mut uploads = BufferUploadContext::new(
                    &self.ctx.wgpu_ctx.device,
                    &self.ctx.wgpu_ctx.queue,
                    resource_manager.frame_index,
                    &mut resource_manager.resources,
                    &resource_manager.internal_textures,
                );
                let scene_buffers = {
                    #[cfg(feature = "rdg_bench_support")]
                    let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::SceneBuffers);
                    graph.materialize_live_scene_buffers(
                        SceneBufferSources {
                            light_metadata: &self.ctx.extracted_scene.local_light_metadata_buffer,
                            light_storage: &self.ctx.extracted_scene.local_light_storage_buffer,
                        },
                        &mut uploads,
                    )
                };
                let global_buffers = if scene_buffers.is_ok() {
                    #[cfg(feature = "rdg_bench_support")]
                    let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::GlobalBuffers);
                    graph.materialize_live_global_state(
                        GlobalStateSources {
                            camera: self.ctx.render_state.uniforms(),
                            environment: &self.ctx.extracted_scene.environment_uniforms_buffer,
                            directional_lights: &self
                                .ctx
                                .extracted_scene
                                .directional_light_storage_buffer,
                        },
                        &mut uploads,
                        #[cfg(feature = "rdg_bench_support")]
                        Some(rdg_diagnostics),
                    )
                } else {
                    Ok(())
                };
                (scene_buffers, global_buffers)
            };
            if let Err(reason) = scene_buffers {
                let reason = match reason {
                    SceneBufferMaterializationFailure::SnapshotDrift => {
                        RdgResourceMaterializationFailure::SceneBufferSnapshotDrift
                    }
                    SceneBufferMaterializationFailure::ConflictingPhysicalState => {
                        RdgResourceMaterializationFailure::IncompatibleSceneBufferPhysicalState
                    }
                    SceneBufferMaterializationFailure::Unavailable => {
                        RdgResourceMaterializationFailure::IncompleteSceneBufferBatch
                    }
                };
                rdg_diagnostics.mark_resource_materialization_failed(reason);
                return;
            }
            if let Err(reason) = global_buffers {
                let reason = match reason {
                    GlobalStateMaterializationFailure::SnapshotDrift => {
                        RdgResourceMaterializationFailure::GlobalStateSnapshotDrift
                    }
                    GlobalStateMaterializationFailure::ConflictingPhysicalState => {
                        RdgResourceMaterializationFailure::IncompatibleGlobalStatePhysicalState
                    }
                    GlobalStateMaterializationFailure::Unavailable => {
                        RdgResourceMaterializationFailure::IncompleteGlobalStateBatch
                    }
                };
                rdg_diagnostics.mark_resource_materialization_failed(reason);
                return;
            }
            {
                #[cfg(feature = "rdg_bench_support")]
                let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::PersistentTextures);
                graph.materialize_live_persistent_textures(
                    self.ctx.history_registry,
                    &self.ctx.wgpu_ctx.device,
                );
            }
            let persistent_buffers = if graph.has_persistent_buffer_imports() {
                #[cfg(feature = "rdg_bench_support")]
                let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::PersistentBuffers);
                graph.materialize_live_persistent_buffers(
                    self.ctx.persistent_buffer_registry,
                    &self.ctx.wgpu_ctx.device,
                )
            } else {
                Ok(())
            };
            if let Err(reason) = persistent_buffers {
                let reason = match reason {
                    PersistentBufferGraphMaterializationFailure::Registry(
                        crate::graph::core::PersistentBufferMaterializationFailure::CapacityOverflow,
                    ) => RdgResourceMaterializationFailure::PersistentBufferCapacityOverflow,
                    PersistentBufferGraphMaterializationFailure::Registry(
                        crate::graph::core::PersistentBufferMaterializationFailure::ExceedsDeviceLimit,
                    ) => RdgResourceMaterializationFailure::PersistentBufferExceedsDeviceLimit,
                    PersistentBufferGraphMaterializationFailure::PartialCommitGroup
                    | PersistentBufferGraphMaterializationFailure::InvalidLiveBufferHasNoCommit => {
                        RdgResourceMaterializationFailure::PersistentBufferIncompleteWriteBatch
                    }
                    PersistentBufferGraphMaterializationFailure::Registry(
                        crate::graph::core::PersistentBufferMaterializationFailure::UnknownOrRetired
                        | crate::graph::core::PersistentBufferMaterializationFailure::StalePlan,
                    )
                    | PersistentBufferGraphMaterializationFailure::PublishedBufferHasLiveWriter => {
                        RdgResourceMaterializationFailure::PersistentBufferStateDrift
                    }
                };
                rdg_diagnostics.mark_resource_materialization_failed(reason);
                return;
            }
            {
                #[cfg(feature = "rdg_bench_support")]
                let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::AssetTexture);
                #[cfg(feature = "rdg_bench_support")]
                let asset_texture_bench = crate::core::gpu::AssetTextureBenchScope::begin();
                graph.materialize_live_asset_textures(frame_assets, self.ctx.resource_manager);
                #[cfg(feature = "rdg_bench_support")]
                rdg_diagnostics.record_asset_texture(asset_texture_bench.finish());
            }

            // Group 0 keeps a stable layout/WGSL interface, but its PMREM
            // physical view is selected only after DPE has decided whether a
            // same-frame cache writer is live and materialized. The graph read
            // edge on `env_dependency_pmrem` orders that writer before every
            // scene pass using this refreshed bind group.
            {
                #[cfg(feature = "rdg_bench_support")]
                let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::GlobalBindGroup);
                let pmrem_override = environment_pmrem.and_then(|(node, texture, valid)| {
                    let live =
                        graph.storage.resources[node.index() as usize].first_use != usize::MAX;
                    if !(valid || live)
                        || !self
                            .ctx
                            .history_registry
                            .is_texture_materialized(texture.id)
                    {
                        return None;
                    }
                    Some(self.ctx.history_registry.get_texture_view(texture.id))
                });
                if let Some(key) = graph.global_state_allowed_key() {
                    let [camera, environment, directional_lights] = graph
                        .materialized_global_buffer_tokens()
                        .expect("DPE-live global state lacks its atomic buffer batch");
                    let finalize_result: Result<u32, GlobalStatePhysicalFailure> =
                        self.ctx.resource_manager.prepare_global_from_materialized(
                            key,
                            &camera,
                            &environment,
                            &directional_lights,
                            pmrem_override,
                        );
                    if finalize_result.is_err() {
                        rdg_diagnostics.mark_resource_materialization_failed(
                            RdgResourceMaterializationFailure::IncompatibleGlobalStatePhysicalState,
                        );
                        return;
                    }
                    let bind_group = self
                        .ctx
                        .resource_manager
                        .get_global_state(key.render_state_id(), key.scene_id())
                        .expect("finalized global state was not published")
                        .bind_group
                        .clone();
                    graph.stage_finalized_global_bind_group(key, &bind_group);
                }
            }

            // ─── 3a. Materialize the DPE-live central source union ───────
            //
            // Draw-plan demand marks are the sole liveness authority. Main,
            // Prepass, and any number of shadow views share one source slot;
            // dead plan branches never allocate model data, geometry, object
            // bindings, or pipelines.
            {
                #[cfg(feature = "rdg_bench_support")]
                let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::LiveSourceUnion);
                let storage = &mut *graph.storage;
                let any_gpu_submission_live = storage.scene_submissions.has_live_gpu_plan();
                storage.scene_source_prepare.select_live_sources_with_gpu(
                    self.ctx.render_lists,
                    storage.draw_plans.live_keys(),
                    self.ctx
                        .render_lists
                        .gpu_opaque_representatives()
                        .filter(|_| any_gpu_submission_live),
                );
            }
            {
                #[cfg(feature = "rdg_bench_support")]
                let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::MaterialPlan);
                let storage = &mut *graph.storage;
                storage.material_plans.prepare_live(
                    frame_assets,
                    &mut storage.asset_texture_plans,
                    self.ctx.resource_manager,
                    storage.scene_source_prepare.live_sources(),
                );
                #[cfg(feature = "rdg_bench_support")]
                rdg_diagnostics
                    .record_material_preparation(storage.material_plans.preparation_snapshot());
            }
            {
                #[cfg(feature = "rdg_bench_support")]
                let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::Geometry);
                graph.storage.geometry_frames.capture_live(
                    frame_assets,
                    self.ctx.extracted_scene,
                    self.ctx.render_lists,
                    graph.storage.scene_source_prepare.live_sources(),
                );
                graph.storage.geometry_frames.prepare_live(
                    frame_assets,
                    self.ctx.resource_manager,
                    &mut graph.storage.draw_plans,
                );
            }
            {
                let storage = &mut *graph.storage;
                {
                    #[cfg(feature = "rdg_bench_support")]
                    let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::SourceGather);
                    storage.scene_source_prepare.gather(
                        self.ctx.extracted_scene,
                        self.ctx.render_lists,
                        storage.geometry_frames.resolver(),
                        storage.material_plans.resolver(),
                    );
                }
                {
                    #[cfg(feature = "rdg_bench_support")]
                    let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::SourcePlan);
                    storage.scene_source_prepare.plan();
                }
                {
                    #[cfg(feature = "rdg_bench_support")]
                    let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::SourceMaterialize);
                    storage.scene_source_prepare.materialize(
                        &self.ctx.scene,
                        self.ctx.extracted_scene,
                        self.ctx.resource_manager,
                        self.ctx.view_poses,
                        storage.geometry_frames.resolver(),
                    );
                }
                #[cfg(feature = "rdg_bench_support")]
                rdg_diagnostics.record_source_model_preparation(
                    storage.scene_source_prepare.model_preparation_counts(),
                );
                {
                    #[cfg(feature = "rdg_bench_support")]
                    let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::SourceFinalize);
                    storage.scene_source_prepare.finalize(
                        storage.material_plans.resolver(),
                        self.ctx.resource_manager,
                        &mut storage.object_interfaces,
                        &mut storage.prepared_draws,
                        &mut storage.draw_plans,
                    );
                }
            }

            rdg_diagnostics.enter_phase(RdgFramePhase::PreparePasses);

            // ─── 3b. RDG Prepare: live-pass deferred preparation ───────────
            //
            // Only the swapchain surface is truly external — all other textures
            // (scene_color, scene_depth, etc.) are RDG transient resources.

            #[cfg(feature = "rdg_bench_support")]
            let mut gpu_timing_sample = self.ctx.rdg_gpu_timings.begin_sample(
                self.ctx.frame_time.frame_count,
                graph.storage.execution_queue.len(),
            );
            {
                let finalized_global_state_key = graph.finalized_global_state_key();
                #[cfg(feature = "3dgs")]
                let frame_owner_attempt = graph.storage.resource_attempt();
                let unified_encoder = self.ctx.wgpu_ctx.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("Unified Encoder"),
                    },
                );
                #[cfg(feature = "rdg_bench_support")]
                let unified_encoder = {
                    let mut unified_encoder = unified_encoder;
                    if let Some(sample) = gpu_timing_sample.as_mut() {
                        // This must remain the first command in the unified
                        // encoder. Prepare records every RDG staging-belt copy
                        // after it, allowing execute to close one exact upload
                        // prefix before timing individual live passes.
                        sample.write_start(&mut unified_encoder);
                    }
                    unified_encoder
                };
                graph
                    .storage
                    .queue_write_batch
                    .begin(&self.ctx.wgpu_ctx.device, unified_encoder);
                let mut prepare_ctx = PrepareContext {
                    views: ViewResolver {
                        resource_attempt: graph.storage.resource_attempt(),
                        resources: &graph.storage.resources,
                        pool: self.ctx.transient_pool,
                        #[cfg(debug_assertions)]
                        logical_access_validation: &graph.storage.logical_access_validation,
                        persistent_resources: self.ctx.history_registry,
                        persistent_buffers: PersistentBufferResolver::new(
                            self.ctx.persistent_buffer_registry,
                            &graph.storage.persistent_buffer_materializations,
                        ),
                        asset_textures: graph.storage.asset_texture_imports.resolver(),
                        scene_buffers: graph.storage.scene_buffer_imports.resolver(),
                    },
                    device: &self.ctx.wgpu_ctx.device,
                    queue_writes: RdgQueueWrites::new(&graph.storage.queue_write_batch),
                    current_pass_index: None,
                    pipeline_cache: self.ctx.pipeline_cache,
                    shader_manager: self.ctx.shader_manager,
                    assets: self.ctx.assets,
                    uploads: crate::core::gpu::BufferUploadContext::new(
                        &self.ctx.wgpu_ctx.device,
                        &self.ctx.wgpu_ctx.queue,
                        self.ctx.resource_manager.frame_index,
                        &mut self.ctx.resource_manager.resources,
                        &self.ctx.resource_manager.internal_textures,
                    ),
                    scene_draws: SceneDrawPrepareContext::new(
                        self.ctx.render_lists,
                        self.ctx.extracted_scene,
                        &graph.storage.prepared_draws,
                        graph.storage.geometry_frames.resolver(),
                        graph.storage.material_plans.resolver(),
                        graph.storage.object_interfaces.resolver(),
                        self.ctx.wgpu_ctx.depth_format,
                        self.ctx.wgpu_ctx.pipeline_settings_version,
                        &mut graph.storage.scene_submissions,
                        &mut graph.storage.scene_pipeline_prepare,
                        #[cfg(feature = "rdg_bench_support")]
                        rdg_diagnostics,
                    ),
                    mipmap_generator,
                    mipmap_requests: MipmapRequestResolver::new(&graph.storage.mipmap_batches),
                    #[cfg(feature = "3dgs")]
                    gaussian_frames: GaussianFrameResolver::new(
                        &graph.storage.gaussian_frame_batches,
                    ),
                    #[cfg(feature = "3dgs")]
                    frame_owners: FrameOwnerResolver::new(
                        frame_owner_attempt,
                        &graph.storage.frame_drop_owners,
                    ),
                    global_states: GlobalStateResolver::new(
                        &self.ctx.resource_manager.bind_groups,
                        finalized_global_state_key,
                    ),
                    sampler_registry: &self.ctx.resource_manager.sampler_registry,
                    system_textures: &self.ctx.resource_manager.system_textures,
                    global_bind_group_cache: self.ctx.global_bind_group_cache,
                    prepared_bind_groups: &mut graph.storage.prepared_bind_groups,
                    persistent_buffer_uploads: PersistentBufferUploadPreparer::new(
                        &mut graph.storage.persistent_buffer_commit_groups,
                    ),
                };

                for &pass_idx in &graph.storage.execution_queue {
                    prepare_ctx.current_pass_index = Some(pass_idx);
                    #[cfg(debug_assertions)]
                    let _logical_access_scope =
                        graph.storage.logical_access_validation.enter_pass(pass_idx);
                    #[cfg(feature = "rdg_bench_support")]
                    let prepare_name = graph.storage.passes[pass_idx].name;
                    // SAFETY: RenderGraph still owns the live FrameArena and
                    // the execution queue is traversed sequentially, so this
                    // pass has no competing mutable reference.
                    let pass = unsafe { graph.storage.passes[pass_idx].get_pass_mut() };
                    #[cfg(feature = "rdg_bench_support")]
                    let prepare_started = web_time::Instant::now();
                    pass.prepare(&mut prepare_ctx);
                    #[cfg(feature = "rdg_bench_support")]
                    rdg_diagnostics.record_pass_prepare(
                        pass_idx,
                        prepare_name,
                        prepare_started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    );
                    rdg_diagnostics.record_prepared_pass();
                }
                prepare_ctx.current_pass_index = None;

                // ─── 3c. Gather barrier + typed scene coordinators ─────────
                //
                // All live nodes have now emitted immutable recipes. The
                // serial owner restores semantic order, exact-deduplicates
                // canonical requests, creates only cold physical pipelines,
                // and assigns Copy IDs before Feature L1 publication.
                rdg_diagnostics.enter_phase(RdgFramePhase::FinalizeDrawPlans);
                #[cfg(debug_assertions)]
                prepare_ctx
                    .views
                    .logical_access_validation
                    .assert_inactive();
                prepare_ctx.coordinate_scene_draws(
                    &graph.storage.draw_plans,
                    finalized_global_state_key,
                    self.ctx.wgpu_ctx,
                    &self.ctx.camera,
                );
                for plan in gpu_scene_family_prepare_plans {
                    if let Err(reason) = finalize_gpu_scene_multi_bin_family(
                        &mut prepare_ctx,
                        &mut graph.storage.draw_plans,
                        self.ctx.gpu_scene_render,
                        plan,
                        self.ctx.wgpu_ctx,
                        &self.ctx.camera,
                    ) {
                        rdg_diagnostics.mark_gpu_driven_failed(finalize_failure_reason(reason));
                        return;
                    }
                }

                {
                    #[cfg(feature = "rdg_bench_support")]
                    let _timing =
                        rdg_diagnostics.detail_timer(RdgDetailPhase::PipelineFeatureFinalize);
                    for &pass_idx in &graph.storage.execution_queue {
                        prepare_ctx.current_pass_index = Some(pass_idx);
                        #[cfg(debug_assertions)]
                        let _logical_access_scope =
                            graph.storage.logical_access_validation.enter_pass(pass_idx);
                        // SAFETY: This is the second serial barrier over the same
                        // live arena nodes; no competing mutable reference exists.
                        let pass = unsafe { graph.storage.passes[pass_idx].get_pass_mut() };
                        pass.finalize_prepare(&mut prepare_ctx);
                    }
                    prepare_ctx.current_pass_index = None;
                }

                // Execute will consume only these immutable, contiguous
                // Direct streams. No shader/cache/asset lookup occurs here.
                {
                    #[cfg(debug_assertions)]
                    prepare_ctx
                        .views
                        .logical_access_validation
                        .assert_inactive();
                    #[cfg(feature = "rdg_bench_support")]
                    let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::PipelineFinalize);
                    prepare_ctx.finalize_scene_draws(&mut graph.storage.draw_plans);
                }
            }

            if let Some(provider) = self.transparent_order_provider.take() {
                // Only detached providers need an index into the sealed
                // items. The live provider already has the published Scene.
                let mut sources = Vec::new();
                let draws = graph.storage.draw_plans.accepted_transparent_draws(
                    self.ctx.render_lists,
                    self.ctx.extracted_scene,
                    graph.storage.material_plans.resolver(),
                    live_scene.is_none().then_some(&mut sources),
                );
                let cohort = provider(
                    live_scene,
                    crate::ExtractedTransparentOrderView {
                        frame: self.ctx.scene.frame_id(),
                        camera: &self.ctx.camera,
                        draws: &draws,
                        sources: &sources,
                        extracted: self.ctx.extracted_scene,
                    },
                );
                assert_eq!(
                    cohort.scene_id,
                    self.ctx.scene.id(),
                    "transparent cohort belongs to another scene"
                );
                self.transparent_order = Some(cohort);
            }
            if let Some(cohort) = self.transparent_order.as_ref() {
                graph.storage.draw_plans.apply_transparent_order(
                    cohort,
                    self.ctx.render_lists,
                    self.ctx.extracted_scene,
                );
            }

            graph
                .storage
                .scene_submissions
                .assert_all_live_finalized(&graph.storage.draw_plans);
            graph
                .storage
                .scene_submissions
                .validate_opaque_depth_ownership(&graph.storage.draw_plans);

            #[cfg(feature = "3dgs")]
            if let Some(snapshot) = gaussian_snapshot {
                graph.release_gaussian_frame_batch(snapshot.batch_id());
            }

            // Execute consumes only finalized DrawCommands. Release exact CPU
            // asset/interface owners as soon as every live plan is baked;
            // DrawPlanStore continues to own the physical WGPU handles.
            graph.storage.sample_retained_capacity();
            graph.storage.release_prepare_owners();

            rdg_diagnostics.enter_phase(RdgFramePhase::RecordCommands);

            // ─── 3d. Execute ───────────────────────────────────────────────

            // Queue-write copies were recorded first during prepare. Taking
            // the encoder finishes/unmaps their staging belt before execute
            // appends graph commands to the same command buffer.
            let mut encoder = graph.storage.queue_write_batch.take_unified_encoder();
            #[cfg(feature = "rdg_bench_support")]
            if let Some(sample) = gpu_timing_sample.as_mut() {
                sample.write_upload_prefix_end(&mut encoder);
            }

            {
                // Pass storage is frozen from topology compilation through
                // execution. Keep a direct pointer so the immutable execution
                // facades may borrow their disjoint graph-owned stores while
                // each arena-backed PassNode is visited mutably exactly once.
                let passes = graph.storage.passes.as_mut_ptr();
                let finalized_global_bind_group = graph.finalized_global_bind_group().cloned();
                let scene_submissions = SceneSubmissionResolver::new(
                    &graph.storage.scene_submissions,
                    &graph.storage.draw_plans,
                )
                .with_prepared_bind_groups(&graph.storage.prepared_bind_groups);
                #[cfg(feature = "rdg_bench_support")]
                let scene_submissions = scene_submissions.with_diagnostics(rdg_diagnostics);
                #[cfg(debug_assertions)]
                let scene_submissions = scene_submissions
                    .with_logical_access_validation(&graph.storage.logical_access_validation);
                let mut execute_ctx = ExecuteContext {
                    resource_attempt: graph.storage.resource_attempt(),
                    resources: &graph.storage.resources,
                    pool: self.ctx.transient_pool,
                    #[cfg(debug_assertions)]
                    logical_access_validation: &graph.storage.logical_access_validation,
                    persistent_resources: self.ctx.history_registry,
                    persistent_buffers: PersistentBufferResolver::new(
                        self.ctx.persistent_buffer_registry,
                        &graph.storage.persistent_buffer_materializations,
                    ),
                    persistent_buffer_commits: graph.persistent_buffer_commit_tracker(),
                    asset_textures: graph.storage.asset_texture_imports.resolver(),
                    scene_buffers: graph.storage.scene_buffer_imports.resolver(),
                    device: &self.ctx.wgpu_ctx.device,
                    pipeline_cache: self.ctx.pipeline_cache,
                    prepared_bind_groups: &graph.storage.prepared_bind_groups,
                    #[cfg(feature = "3dgs")]
                    frame_owners: graph.storage.frame_owner_resolver(),
                    mipmap_generator: &*mipmap_generator,
                    mipmap_requests: MipmapRequestResolver::new(&graph.storage.mipmap_batches),
                    mipmap_encode_coordinator: &graph.storage.mipmap_encode_coordinator,
                    scene_submissions,
                    global_bind_group: finalized_global_bind_group.as_ref(),
                    current_timeline_index: 0,
                    current_pass_index: 0,
                };

                for (timeline_index, &pass_idx) in graph.storage.execution_queue.iter().enumerate()
                {
                    execute_ctx.current_timeline_index = timeline_index;
                    execute_ctx.current_pass_index = pass_idx;
                    #[cfg(debug_assertions)]
                    let _logical_access_scope =
                        graph.storage.logical_access_validation.enter_pass(pass_idx);
                    // SAFETY: topology compilation freezes `passes`; every
                    // execution-queue index is valid and visited serially.
                    let pass = unsafe { &mut *passes.add(pass_idx) };
                    #[cfg(debug_assertions)]
                    encoder.push_debug_group(pass.name);
                    // SAFETY: The graph/arena remain alive for the complete
                    // execute phase and each queue entry is visited serially.
                    unsafe { pass.get_pass_mut() }.execute(&execute_ctx, &mut encoder);
                    rdg_diagnostics.record_executed_pass();
                    #[cfg(feature = "rdg_bench_support")]
                    if let Some(sample) = gpu_timing_sample.as_mut() {
                        sample.write_pass_end(&mut encoder, pass.name);
                    }
                    #[cfg(debug_assertions)]
                    encoder.pop_debug_group();
                }
            }
            let frame_readback_recorded = frame_capture_texture.as_ref().is_some_and(|target| {
                self.ctx.frame_readback.record_pending(
                    &self.ctx.wgpu_ctx.device,
                    &mut encoder,
                    target,
                    self.frame_config.width,
                    self.frame_config.height,
                    target.format(),
                    view_format,
                )
            });
            #[cfg(feature = "rdg_bench_support")]
            if let Some(sample) = gpu_timing_sample.as_ref() {
                sample.encode_resolve(&mut encoder);
            }

            // ━━━ 4. Submit & Present ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            rdg_diagnostics.enter_phase(RdgFramePhase::Submit);
            rdg_diagnostics.preflight_queue_submission();
            let command_buffer = {
                #[cfg(feature = "rdg_bench_support")]
                let _timing = rdg_diagnostics.detail_timer(RdgDetailPhase::EncoderFinish);
                encoder.finish()
            };
            let Ok(submission_receipt) =
                graph.submit_command_buffer(&self.ctx.wgpu_ctx.queue, command_buffer)
            else {
                if frame_readback_recorded {
                    self.ctx.frame_readback.rollback_recorded();
                }
                rdg_diagnostics.mark_command_encoding_failed(
                    RdgCommandEncodingFailure::PersistentBufferWriteBatchIncomplete,
                );
                return;
            };
            // Queue acceptance is an irreversible external fact. Record it
            // before any post-submit publication or user-defined callback can
            // fail so diagnostics can never misclassify this attempt as
            // abandoned before submission.
            rdg_diagnostics.mark_queue_submitted();
            rdg_diagnostics.enter_post_submit_publication();

            // Consume the exact one-shot receipt before any engine-owned
            // post-submit work can panic. The aggregate is complete-forward:
            // independent graph publications and every live hook still run if
            // one registry drifts or a public hook unwinds.
            let persistent_buffers_published;
            match graph.publish_submitted_graph(
                submission_receipt,
                self.ctx.persistent_buffer_registry,
                self.ctx.history_registry,
                mipmap_batch,
            ) {
                Ok(publications) => {
                    persistent_buffers_published = match publications.persistent_buffers {
                        Ok(()) => true,
                        Err(reason) => {
                            log::error!(
                                "submitted persistent Buffer state could not be published: {reason:?}"
                            );
                            rdg_diagnostics.mark_post_submit_publication_failed(
                                RdgPostSubmitPublicationFailure::PersistentBufferStateDrift,
                            );
                            false
                        }
                    };
                    if let Some(Err(reason)) = publications.mipmap_batch {
                        log::error!(
                            "submitted asset mipmap batch could not be published: {reason:?}"
                        );
                        rdg_diagnostics.mark_post_submit_publication_failed(
                            RdgPostSubmitPublicationFailure::MipmapStateDrift,
                        );
                    }
                    if let Err(reason) = publications.histories {
                        log::error!("submitted history state could not be published: {reason:?}");
                        rdg_diagnostics.mark_post_submit_publication_failed(
                            RdgPostSubmitPublicationFailure::HistoryStateDrift,
                        );
                    }
                    match publications.cache_publications {
                        Ok(receipts) => self.ctx.environment_cache.observe_publications(&receipts),
                        Err(reason) => {
                            log::error!(
                                "submitted persistent cache state could not be published: {reason:?}"
                            );
                            rdg_diagnostics.mark_post_submit_publication_failed(
                                RdgPostSubmitPublicationFailure::CacheStateDrift,
                            );
                        }
                    }
                    if let Some(deferred_panic) = publications.after_submit_panic {
                        log::error!(
                            "{} RenderGraph after_submit hook(s) panicked; first failure was in {}",
                            deferred_panic.panic_count,
                            deferred_panic.first_pass_name,
                        );
                        rdg_diagnostics.mark_post_submit_publication_failed(
                            RdgPostSubmitPublicationFailure::AfterSubmitHookPanicked,
                        );
                        deferred_after_submit_panic = Some(deferred_panic);
                    }
                }
                Err(reason) => {
                    persistent_buffers_published = false;
                    log::error!("submitted RenderGraph rejected its exact receipt: {reason:?}");
                    rdg_diagnostics.mark_post_submit_publication_failed(
                        RdgPostSubmitPublicationFailure::InvalidSubmissionAuthority,
                    );
                }
            }

            if frame_readback_recorded {
                self.ctx.frame_readback.commit_recorded();
            }
            // Queue acceptance is the transactional boundary for retained
            // world-transform and emitted morph history. Publish/commit both
            // immediately after graph-owned publication, before timing,
            // policy, or other fallible/debug-only post-submit bookkeeping.
            // The actual RenderWorld settle remains deferred
            // until the next extraction because graph payloads still borrow
            // its records.
            self.ctx.extracted_scene.mark_world_history_submitted();
            self.ctx.render_state.mark_submitted();
            #[cfg(feature = "terrain")]
            self.ctx.terrain.commit_origin(
                self.ctx.camera.camera_id,
                self.ctx.resource_manager.frame_index(),
            );
            if let Some(view) = self.ctx.view_instance.as_mut() {
                view.commit();
                let kind = if self.ctx.wgpu_ctx.is_headless() {
                    crate::view::ViewOutputKind::RetainedTexture
                } else {
                    crate::view::ViewOutputKind::SurfaceTransient
                };
                view.publish_output(
                    self.ctx.scene.frame_id(),
                    self.ctx.target_generation,
                    self.frame_config.width,
                    self.frame_config.height,
                    kind,
                );
                let submitted = view.output();
                *self.ctx.submitted_output = submitted;
                if let Some(receipt) = view_output_receipt {
                    *receipt = submitted;
                }
            } else {
                *self.ctx.submitted_output = None;
            }
            self.ctx.extracted_scene.commit_prepared_draw_history(
                &self.ctx.scene,
                self.ctx.view_poses,
                self.ctx.render_lists,
                &graph.storage.draw_plans,
            );
            self.ctx.view_poses.finish_morph_submission();
            #[cfg(not(target_arch = "wasm32"))]
            self.ctx
                .view_poses
                .commit_owned_skeleton_membership(self.ctx.scene.owned_skeleton_membership());
            #[cfg(feature = "3dgs")]
            let gaussian_residency_committed = if let Some(attempt) =
                gaussian_residency_attempt.take()
            {
                match attempt.commit_submitted() {
                    Ok(_) => true,
                    Err(reason) => {
                        log::error!(
                            "submitted Gaussian residency transaction could not be published: {reason}"
                        );
                        rdg_diagnostics.mark_post_submit_publication_failed(
                            RdgPostSubmitPublicationFailure::RendererStateDrift,
                        );
                        false
                    }
                }
            } else {
                false
            };
            #[cfg(feature = "3dgs")]
            if gaussian_residency_committed {
                let mgs_target_tokens = gaussian_mgs_target_commits
                    .iter()
                    .map(MgsTargetCommit::token)
                    .collect::<Vec<_>>();
                let mgs_target_validity = self
                    .ctx
                    .assets
                    .validate_myth_gaussian_stream_gpu_demands(&mgs_target_tokens);
                gaussian_workset_commit
                    .commit_mgs_targets(&gaussian_mgs_target_commits, &mgs_target_validity);
                gaussian_workset_commit.commit_presentation(&gaussian_presentation_submission);
            }
            #[cfg(feature = "3dgs")]
            gaussian_workset_commit.commit(gaussian_workset_submission);
            #[cfg(feature = "3dgs")]
            if let Some(sample) = gaussian_pick_sample {
                sample.map_after_submit();
            }
            #[cfg(all(
                feature = "3dgs",
                feature = "rdg_bench_support",
                not(target_arch = "wasm32")
            ))]
            if let Some(sample) = gaussian_shadow_atlas_readback.as_ref() {
                sample.map_after_submit();
            }
            #[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
            if let Some(sample) = gaussian_visible_sample.as_ref() {
                sample.map_after_submit();
            }
            #[cfg(feature = "rdg_bench_support")]
            if let Some(sample) = gpu_timing_sample.take() {
                sample.map_after_submit();
            }
            if let Some(token) = gpu_policy_submission_token {
                let committed = self.ctx.gpu_driven_policy.commit_submitted(token);
                if !committed {
                    log::error!("submitted GPU-driven Auto decision lost its policy epoch/state");
                    rdg_diagnostics.mark_post_submit_publication_failed(
                        RdgPostSubmitPublicationFailure::RendererStateDrift,
                    );
                }
            }
            #[cfg(feature = "3dgs")]
            if persistent_buffers_published {
                gaussian_shadow_cache_publication
                    .observe_submitted(self.ctx.persistent_buffer_registry);
            }

            // `ResourceKind::External` stores a raw pointer to this view.
            // Make the unsafe lifetime contract explicit instead of relying on
            // incidental local drop order, then release the view before present.
            drop(graph);
            if persistent_buffers_published && let Some(probe) = gpu_scene_publication_probe {
                // Generic publication success means every *live* commit group
                // was published; a fully DPE-dead group is intentionally
                // skipped. The exact four-table probe is the authority for
                // whether GPU Scene may drain its dirty/quarantine journals.
                if let Some(acknowledger) = gpu_scene_publication_acknowledger.as_mut() {
                    let _ = acknowledger.acknowledge_if_published(
                        self.ctx.persistent_buffer_registry,
                        &probe,
                        gpu_scene_live_submission,
                    );
                } else {
                    log::error!("submitted GPU Scene publication probe lost its acknowledger");
                    rdg_diagnostics.mark_post_submit_publication_failed(
                        RdgPostSubmitPublicationFailure::RendererStateDrift,
                    );
                }
            }
            drop(surface_view_tracked);
        };

        if let Some(output) = surface_output {
            rdg_diagnostics.enter_present_after_submit();
            present_then_reconfigure_if_needed(
                output,
                reconfigure_after_present,
                |output| {
                    output.present();
                    rdg_diagnostics.mark_presented();
                },
                || {
                    if let (Some(surface), Some(config)) =
                        (&self.ctx.wgpu_ctx.surface, &self.ctx.wgpu_ctx.config)
                    {
                        surface.configure(&self.ctx.wgpu_ctx.device, config);
                    }
                },
            );
        }
        rdg_diagnostics.mark_completed();
        if let Some(deferred_panic) = deferred_after_submit_panic {
            std::panic::resume_unwind(deferred_panic.payload);
        }
    }
}

fn add_gpu_scene_shadow_family<'a>(
    graph: &mut RenderGraph<'a>,
    cull_feature: &'a GpuSceneCullFeature,
    render_lists: &RenderLists,
    lights: &'a [ShadowLightInstance],
    patched: &GpuSceneTableSetPatchOutput<'a>,
    projection: GpuSceneMultiBinProjection,
    active_scene_id: u32,
    required_instance_flags: u32,
    pass_name: &'static str,
    prepare_plans: &mut SmallVec<[GpuSceneMultiBinFamilyPreparePlan<'a>; 5]>,
) -> &'a [SceneSubmissionPlanId] {
    if lights.is_empty() {
        return graph.alloc_slice(&[]);
    }

    let views = graph.alloc_slice_fill_with(lights.len(), |light_index| {
        let light = &lights[light_index];
        let frustum_planes = std::array::from_fn(|index| light.frustum.planes()[index].to_array());
        GpuSceneCullViewDescriptor::new(frustum_planes)
    });

    let culled = cull_feature.add_multi_bin_to_graph(
        graph,
        patched.instances,
        patched.batches,
        pass_name,
        GpuSceneMultiBinCullDescriptor::new(
            active_scene_id,
            patched.instance_slot_span,
            patched.batch_slot_span,
            projection.storage_alignment,
            projection.table_set.visible_view_stride,
            views,
            patched.active_batches,
        )
        .with_required_instance_flags(required_instance_flags),
    );
    let indirect_span = u64::from(patched.batch_slot_span)
        .checked_mul(GPU_SCENE_INDEXED_ARGUMENT_SIZE)
        .expect("GPU Scene Shadow argument window overflowed");
    let reserve_submission =
        |graph: &mut RenderGraph<'a>, view_index: usize| -> SceneSubmissionPlanId {
            let light = &lights[view_index];
            let view_index = u32::try_from(view_index)
                .expect("validated GPU Scene Shadow view index exceeds u32");
            let first = culled
                .view_batch(view_index, 0)
                .expect("packed GPU Scene Shadow Cull lost its first batch");
            let indirect_window_start = u64::from(view_index)
                .checked_mul(indirect_span)
                .expect("GPU Scene Shadow argument window base overflowed");
            let key = SceneSubmissionKey::Shadow {
                light_id: light.light_id,
                layer_index: light.view_layer_index,
            };
            let has_cpu_cohort = render_lists
                .shadow_queues
                .get(&(light.light_id, light.view_layer_index))
                .is_some_and(|queue| !queue.is_empty());
            if has_cpu_cohort {
                graph.reserve_hybrid_gpu_scene_multi_bin_submission(
                    key,
                    patched.candidates[0].representative,
                    patched.instances,
                    patched.instances,
                    culled.visible_instances,
                    culled.indirect_arguments,
                    first.indirect_offset,
                    indirect_window_start,
                    indirect_span,
                )
            } else {
                graph.reserve_gpu_scene_multi_bin_submission(
                    key,
                    patched.candidates[0].representative,
                    patched.instances,
                    patched.instances,
                    culled.visible_instances,
                    culled.indirect_arguments,
                    first.indirect_offset,
                    indirect_window_start,
                    indirect_span,
                )
            }
        };

    // Reserve view zero first, then initialize the exact-size arena slice
    // with that valid ID before overwriting the remaining slots in place.
    // This keeps arbitrary light counts off the heap while exposing the same
    // contiguous submission slice expected by ShadowPass.
    let first_submission = reserve_submission(graph, 0);
    let submissions = graph.alloc_slice_fill_copy_mut(lights.len(), first_submission);
    for (view_index, submission) in submissions.iter_mut().enumerate().skip(1) {
        *submission = reserve_submission(graph, view_index);
    }
    let submissions: &'a [SceneSubmissionPlanId] = submissions;
    prepare_plans.push(GpuSceneMultiBinFamilyPreparePlan {
        submissions,
        candidates: patched.candidates,
        instance_table: patched.instances,
        culled,
        target: GpuSceneSubmissionTarget::Shadow,
    });
    submissions
}

fn reserve_cpu_shadow_family<'a>(
    graph: &mut RenderGraph<'a>,
    lights: &'a [ShadowLightInstance],
) -> &'a [SceneSubmissionPlanId] {
    if lights.is_empty() {
        return graph.alloc_slice(&[]);
    }
    let reserve = |graph: &mut RenderGraph<'a>, index: usize| {
        let light = &lights[index];
        graph.reserve_scene_submission(SceneSubmissionKey::Shadow {
            light_id: light.light_id,
            layer_index: light.view_layer_index,
        })
    };
    let first = reserve(graph, 0);
    let submissions = graph.alloc_slice_fill_copy_mut(lights.len(), first);
    for (index, submission) in submissions.iter_mut().enumerate().skip(1) {
        *submission = reserve(graph, index);
    }
    submissions
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;

    fn gpu_driven_capabilities(
        limits: wgpu::Limits,
        indirect_first_instance: bool,
    ) -> GpuDrivenCapabilities {
        let features = if indirect_first_instance {
            wgpu::Features::INDIRECT_FIRST_INSTANCE
        } else {
            wgpu::Features::empty()
        };
        let downlevel = wgpu::DownlevelCapabilities {
            flags: wgpu::DownlevelFlags::COMPUTE_SHADERS
                | wgpu::DownlevelFlags::INDIRECT_EXECUTION
                | wgpu::DownlevelFlags::VERTEX_STORAGE,
            ..Default::default()
        };
        GpuDrivenCapabilities::from_parts(features, features, downlevel, limits.clone(), limits)
    }

    fn one_multi_bin_family() -> GpuSceneMultiBinWorkloadFacts {
        GpuSceneMultiBinWorkloadFacts {
            instance_table_bytes: 256,
            geometry_table_bytes: 256,
            material_table_bytes: 256,
            batch_table_bytes: 256,
            instance_slot_span: 1,
            batch_slot_span: 1,
            active_bin_count: 1,
            visible_view_stride_bytes: 256,
            view_count: 1,
        }
    }

    #[test]
    fn late_target_descriptor_enforces_shape_and_backend_format_contract() {
        let desc = TextureDesc::new_2d(
            1280,
            720,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );

        assert!(render_target_metadata_matches_desc(
            desc.size,
            1,
            1,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Bgra8Unorm,
            desc,
            RenderTargetFormatContract::SurfaceViewFamily,
        ));
        assert!(!render_target_metadata_matches_desc(
            desc.size,
            1,
            1,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Bgra8Unorm,
            desc,
            RenderTargetFormatContract::Exact,
        ));
        assert!(!render_target_metadata_matches_desc(
            wgpu::Extent3d {
                width: 1920,
                height: 1080,
                depth_or_array_layers: 1,
            },
            1,
            1,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Bgra8Unorm,
            desc,
            RenderTargetFormatContract::SurfaceViewFamily,
        ));
        assert!(!render_target_metadata_matches_desc(
            desc.size,
            2,
            1,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Bgra8Unorm,
            desc,
            RenderTargetFormatContract::SurfaceViewFamily,
        ));
        assert!(!render_target_metadata_matches_desc(
            desc.size,
            1,
            4,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Bgra8Unorm,
            desc,
            RenderTargetFormatContract::SurfaceViewFamily,
        ));
        assert!(!render_target_metadata_matches_desc(
            desc.size,
            1,
            1,
            wgpu::TextureDimension::D3,
            wgpu::TextureFormat::Bgra8Unorm,
            desc,
            RenderTargetFormatContract::SurfaceViewFamily,
        ));
        assert!(!render_target_metadata_matches_desc(
            desc.size,
            1,
            1,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Rgba8Unorm,
            desc,
            RenderTargetFormatContract::SurfaceViewFamily,
        ));
    }

    #[test]
    fn multi_bin_preflight_accepts_boundaries_and_rejects_invalid_families() {
        let capabilities = gpu_driven_capabilities(wgpu::Limits::default(), false);
        assert!(gpu_scene_multi_bin_workload_supported(
            &capabilities,
            one_multi_bin_family(),
        ));

        let facts = GpuSceneMultiBinWorkloadFacts {
            instance_table_bytes: 512,
            geometry_table_bytes: 256,
            material_table_bytes: 256,
            batch_table_bytes: 512,
            instance_slot_span: 65,
            batch_slot_span: 3,
            active_bin_count: 2,
            visible_view_stride_bytes: 512,
            view_count: 2,
        };
        let exact_limits = wgpu::Limits {
            max_bind_groups: 4,
            max_bindings_per_bind_group: 7,
            max_storage_buffers_per_shader_stage: 6,
            max_uniform_buffers_per_shader_stage: 1,
            max_compute_invocations_per_workgroup: 64,
            max_compute_workgroup_size_x: 64,
            max_compute_workgroup_size_y: 1,
            max_compute_workgroup_size_z: 1,
            max_compute_workgroups_per_dimension: 2,
            max_buffer_size: 1536,
            max_storage_buffer_binding_size: 1024,
            max_uniform_buffer_binding_size: 32,
            min_storage_buffer_offset_alignment: 256,
            ..wgpu::Limits::default()
        };
        assert!(gpu_scene_multi_bin_workload_supported(
            &gpu_driven_capabilities(exact_limits.clone(), false),
            facts,
        ));

        let below_buffer = wgpu::Limits {
            max_buffer_size: 1535,
            ..exact_limits.clone()
        };
        assert!(!gpu_scene_multi_bin_workload_supported(
            &gpu_driven_capabilities(below_buffer, false),
            facts,
        ));
        let below_storage_binding = wgpu::Limits {
            max_storage_buffer_binding_size: 1023,
            ..exact_limits.clone()
        };
        assert!(!gpu_scene_multi_bin_workload_supported(
            &gpu_driven_capabilities(below_storage_binding, false),
            facts,
        ));
        let below_uniform_binding = wgpu::Limits {
            max_uniform_buffer_binding_size: 31,
            ..exact_limits.clone()
        };
        assert!(!gpu_scene_multi_bin_workload_supported(
            &gpu_driven_capabilities(below_uniform_binding, false),
            facts,
        ));
        let below_layout = wgpu::Limits {
            max_bindings_per_bind_group: 6,
            ..exact_limits.clone()
        };
        assert!(!gpu_scene_multi_bin_workload_supported(
            &gpu_driven_capabilities(below_layout, false),
            facts,
        ));
        let below_storage_slots = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 5,
            ..exact_limits.clone()
        };
        assert!(!gpu_scene_multi_bin_workload_supported(
            &gpu_driven_capabilities(below_storage_slots, false),
            facts,
        ));
        let below_group_2_contract = wgpu::Limits {
            max_bind_groups: 3,
            ..exact_limits.clone()
        };
        assert!(!gpu_scene_multi_bin_workload_supported(
            &gpu_driven_capabilities(below_group_2_contract, false),
            facts,
        ));
        let below_dispatch = wgpu::Limits {
            max_compute_workgroups_per_dimension: 1,
            ..exact_limits
        };
        assert!(!gpu_scene_multi_bin_workload_supported(
            &gpu_driven_capabilities(below_dispatch, false),
            facts,
        ));

        let limits = wgpu::Limits {
            max_buffer_size: 4096,
            max_storage_buffer_binding_size: 4096,
            ..wgpu::Limits::default()
        };
        let bounded_capabilities = gpu_driven_capabilities(limits, false);

        let mut overflow = one_multi_bin_family();
        overflow.batch_slot_span = u32::MAX;
        overflow.view_count = 2;
        assert!(!gpu_scene_multi_bin_workload_supported(
            &bounded_capabilities,
            overflow,
        ));

        for member in 0..4 {
            let mut oversized = one_multi_bin_family();
            match member {
                0 => oversized.instance_table_bytes = 4097,
                1 => oversized.geometry_table_bytes = 4097,
                2 => oversized.material_table_bytes = 4097,
                3 => oversized.batch_table_bytes = 4097,
                _ => unreachable!(),
            }
            assert!(!gpu_scene_multi_bin_workload_supported(
                &bounded_capabilities,
                oversized,
            ));
        }

        let mut aggregate_oversized = one_multi_bin_family();
        aggregate_oversized.instance_table_bytes = 1025;
        aggregate_oversized.geometry_table_bytes = 1024;
        aggregate_oversized.material_table_bytes = 1024;
        aggregate_oversized.batch_table_bytes = 1024;
        assert!(
            [
                aggregate_oversized.instance_table_bytes,
                aggregate_oversized.geometry_table_bytes,
                aggregate_oversized.material_table_bytes,
                aggregate_oversized.batch_table_bytes,
            ]
            .into_iter()
            .all(|size| size <= 4096),
            "the aggregate regression must keep every destination individually legal"
        );
        assert!(!gpu_scene_multi_bin_workload_supported(
            &bounded_capabilities,
            aggregate_oversized,
        ));
    }

    #[test]
    fn portable_multi_view_shadow_does_not_require_indirect_first_instance() {
        let mut facts = one_multi_bin_family();
        facts.instance_slot_span = 1024;
        facts.batch_slot_span = 8;
        facts.active_bin_count = 6;
        facts.visible_view_stride_bytes = 8192;
        facts.view_count = 6;

        let portable = gpu_driven_capabilities(wgpu::Limits::default(), false);
        assert!(!portable.supports_indirect_first_instance());
        assert!(gpu_scene_multi_bin_workload_supported(&portable, facts));
    }

    #[test]
    fn shadow_preflight_fallback_is_scoped_and_required_is_typed() {
        assert_eq!(
            resolve_gpu_scene_shadow_ownership(GpuDrivenMode::Auto, true, true, false),
            Ok(false),
        );
        assert_eq!(
            resolve_gpu_scene_shadow_ownership(GpuDrivenMode::Required, true, true, false),
            Err(RdgGpuDrivenFailure::WorkloadExceedsDeviceLimits),
        );
        assert_eq!(
            resolve_gpu_scene_shadow_ownership(GpuDrivenMode::Auto, true, false, false),
            Ok(false),
        );
        assert_eq!(
            resolve_gpu_scene_shadow_ownership(GpuDrivenMode::Required, true, false, false),
            Err(RdgGpuDrivenFailure::UnsupportedShadowDomain),
        );
        assert_eq!(
            resolve_gpu_scene_shadow_ownership(GpuDrivenMode::Required, false, false, false),
            Ok(false),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{
        normalize_hook_cursor, present_then_reconfigure_if_needed, publish_post_transparent_depth,
        require_before_post_process_scene_color,
    };
    use crate::graph::core::{GraphBlackboard, TextureNodeId};

    #[test]
    fn rect_area_shadow_views_count_against_the_cube_submission_budget() {
        use crate::core::view::RenderView;
        use crate::graph::extracted::{ExtractedLight, ExtractedScene};
        use crate::graph::frame::RenderLists;
        use glam::{Mat4, Vec3};

        let mut scene = ExtractedScene::new();
        scene.lights.push(ExtractedLight {
            id: 42,
            color: Vec3::ONE,
            intensity: 1.0,
            distance_decay: 0.0,
            flags: 0,
            cast_shadows: true,
            kind: myth_scene::Light::new_rect_area(Vec3::ONE, 1.0, 2.0, 2.0, 10.0).kind,
            position: Vec3::ZERO,
            direction: Vec3::NEG_Z,
            area_half_width: Vec3::X,
            area_half_height: Vec3::Y,
            shadow: None,
        });
        let mut lists = RenderLists::new();
        for face in 0..6 {
            lists.active_views.push(RenderView::new_shadow(
                42,
                face,
                0,
                "AreaShadow",
                Mat4::IDENTITY,
                myth_scene::camera::Frustum::default(),
                (512, 512),
                None,
            ));
        }
        let workload = super::gpu_scene_shadow_family_workload(&lists, &scene);
        assert_eq!(workload.cube_view_count, 6);
        assert_eq!(workload.d2_view_count, 0);
    }

    fn hook_cursor(
        scene_depth: Option<TextureNodeId>,
        scene_hiz: Option<TextureNodeId>,
    ) -> GraphBlackboard {
        GraphBlackboard {
            scene_color: Some(TextureNodeId::for_test(0, 0)),
            scene_depth,
            scene_hiz,
            environment_base_cube: None,
            environment_pmrem: None,
            environment_pmrem_max_mip_level: None,
            atmosphere_transmittance: None,
            atmosphere_bake_params: None,
            surface_out: TextureNodeId::for_test(1, 0),
        }
    }

    #[test]
    fn suboptimal_surface_reconfigures_only_after_present() {
        use std::cell::RefCell;

        let events = RefCell::new(Vec::new());
        present_then_reconfigure_if_needed(
            (),
            true,
            |()| events.borrow_mut().push("present"),
            || events.borrow_mut().push("reconfigure"),
        );
        assert_eq!(*events.borrow(), ["present", "reconfigure"]);

        events.borrow_mut().clear();
        present_then_reconfigure_if_needed(
            (),
            false,
            |()| events.borrow_mut().push("present"),
            || events.borrow_mut().push("reconfigure"),
        );
        assert_eq!(*events.borrow(), ["present"]);
    }

    #[test]
    fn non_msaa_depth_publication_keeps_matching_hiz_until_depth_advances() {
        let canonical = TextureNodeId::for_test(0, 0);
        let advanced = TextureNodeId::for_test(1, 0);
        let canonical_hiz = TextureNodeId::for_test(2, 0);

        assert_eq!(
            publish_post_transparent_depth(false, canonical, canonical, Some(canonical_hiz)),
            (canonical, Some(canonical_hiz))
        );
        assert_eq!(
            publish_post_transparent_depth(false, canonical, advanced, Some(canonical_hiz)),
            (advanced, None),
            "late marker/transparent aliases invalidate Hi-Z built from canonical depth"
        );
    }

    #[test]
    fn msaa_depth_publication_keeps_sampleable_canonical_pair() {
        let canonical = TextureNodeId::for_test(0, 0);
        let multisampled_active = TextureNodeId::for_test(1, 0);
        let canonical_hiz = TextureNodeId::for_test(2, 0);

        assert_eq!(
            publish_post_transparent_depth(
                true,
                canonical,
                multisampled_active,
                Some(canonical_hiz),
            ),
            (canonical, Some(canonical_hiz)),
            "render-attachment-only MSAA depth must not escape as sampleable blackboard depth"
        );
    }

    #[test]
    fn hook_cursor_clears_hiz_when_depth_becomes_unavailable() {
        let depth = TextureNodeId::for_test(2, 0);
        let hiz = TextureNodeId::for_test(3, 0);
        let previous = hook_cursor(Some(depth), Some(hiz));
        let current = GraphBlackboard {
            scene_depth: None,
            ..previous
        };

        assert_eq!(
            normalize_hook_cursor(previous.scene_depth, previous.scene_hiz, current).scene_hiz,
            None,
            "Hi-Z cannot remain published without its exact source depth"
        );
    }

    #[test]
    fn hook_cursor_keeps_unchanged_depth_hiz_pair() {
        let depth = TextureNodeId::for_test(2, 0);
        let hiz = TextureNodeId::for_test(3, 0);
        let previous = hook_cursor(Some(depth), Some(hiz));

        assert_eq!(
            normalize_hook_cursor(previous.scene_depth, previous.scene_hiz, previous).scene_hiz,
            Some(hiz)
        );
    }

    #[test]
    fn hook_cursor_clears_inherited_hiz_after_depth_advances() {
        let depth = TextureNodeId::for_test(2, 0);
        let advanced_depth = TextureNodeId::for_test(4, 0);
        let hiz = TextureNodeId::for_test(3, 0);
        let previous = hook_cursor(Some(depth), Some(hiz));
        let current = GraphBlackboard {
            scene_depth: Some(advanced_depth),
            ..previous
        };

        assert_eq!(
            normalize_hook_cursor(previous.scene_depth, previous.scene_hiz, current).scene_hiz,
            None,
            "an inherited Hi-Z describes the previous logical depth version"
        );
    }

    #[test]
    fn hook_cursor_keeps_explicit_new_depth_hiz_pair() {
        let depth = TextureNodeId::for_test(2, 0);
        let advanced_depth = TextureNodeId::for_test(4, 0);
        let hiz = TextureNodeId::for_test(3, 0);
        let advanced_hiz = TextureNodeId::for_test(5, 0);
        let previous = hook_cursor(Some(depth), Some(hiz));
        let current = GraphBlackboard {
            scene_depth: Some(advanced_depth),
            scene_hiz: Some(advanced_hiz),
            ..previous
        };

        assert_eq!(
            normalize_hook_cursor(previous.scene_depth, previous.scene_hiz, current).scene_hiz,
            Some(advanced_hiz),
            "a hook may publish an explicit depth/Hi-Z replacement pair"
        );
    }

    #[test]
    fn hook_cursor_accepts_pair_when_depth_was_previously_unavailable() {
        let depth = TextureNodeId::for_test(2, 0);
        let hiz = TextureNodeId::for_test(3, 0);
        let previous = hook_cursor(None, None);
        let current = GraphBlackboard {
            scene_depth: Some(depth),
            scene_hiz: Some(hiz),
            ..previous
        };

        assert_eq!(
            normalize_hook_cursor(previous.scene_depth, previous.scene_hiz, current).scene_hiz,
            Some(hiz),
            "a BasicForward hook may publish an explicit depth/Hi-Z pair"
        );
    }

    #[test]
    #[should_panic(expected = "BeforePostProcess hook chain must publish scene_color")]
    fn before_post_process_rejects_a_missing_final_scene_color() {
        let _ = require_before_post_process_scene_color(None);
    }
}
