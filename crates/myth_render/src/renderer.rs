//! Rendering System
//!
//! The main [`Renderer`] struct orchestrating GPU rendering operations.

#[cfg(not(target_arch = "wasm32"))]
use crate::core::context::PreparedWindowSurface;
use crate::scene_input::{
    ComposerScene, ExtractedSceneSettings, ExtractedViewInputs, SceneInput, ScenePassSettings,
};
use crate::view::{PreparedViewCamera, ViewInstance, ViewOutput};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use smallvec::SmallVec;
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(feature = "terrain")]
mod terrain_views;

fn next_backend_identity() -> u64 {
    static NEXT_BACKEND: AtomicU32 = AtomicU32::new(1);
    u64::from(
        NEXT_BACKEND
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("renderer backend identity exhausted"),
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "renderer/pipeline_compilation_tests.rs"]
mod pipeline_compilation_tests;

#[cfg(test)]
#[path = "renderer/multiview_tests.rs"]
mod multiview_tests;

#[cfg(test)]
#[path = "renderer/outline_tests.rs"]
mod outline_tests;

use crate::core::binding::GlobalBindGroupCache;
use crate::core::gpu::Tracked;
#[cfg(not(target_arch = "wasm32"))]
use crate::graph::asset_frame::RetainedSceneAssets;
use crate::graph::asset_frame::{ExtractedAssetBatch, ExtractedAssets, ExtractedMaterialRecipes};
use crate::graph::composer::ComposerContext;
use crate::graph::core::allocator::TransientPool;
use crate::graph::core::arena::FrameArena;
use crate::graph::core::graph::{GraphStorage, RdgRetainedCapacityStats};
use crate::graph::core::persistent::TEMPORAL_DOMAIN_TTL_FRAMES;
use crate::graph::core::{
    HistoryRegistry, PersistentBufferRegistry, RdgDiagnosticsRecorder, RdgFrameDiagnostics,
    RdgFramePhase, RdgRenderWorldRebuildReason, RdgRenderWorldSnapshot, RdgRendererAttemptGuard,
};
#[cfg(feature = "rdg_bench_support")]
use crate::graph::core::{RdgGpuFrameTimings, RdgGpuTimingRecorder};
#[cfg(not(target_arch = "wasm32"))]
use crate::graph::extracted::{
    ExtractedScene, MaterialFactScratch, OwnedRenderScene, OwnedRenderSceneCursor,
};
use crate::graph::frame::{RenderFrameFeatureConfig, RenderLists};
use crate::graph::gpu_driven_policy::GpuDrivenAutoPolicy;
use crate::graph::gpu_scene::GpuScene;
use crate::graph::gpu_scene_capacity::GpuSceneCapacityLedger;
use crate::graph::gpu_scene_submission::GpuSceneRenderFeature;
#[cfg(feature = "debug_view")]
use crate::graph::passes::DebugViewFeature;
use crate::graph::passes::gpu_scene::GpuSceneCullFeature;
use crate::graph::passes::{
    AtmosphereFeature, BloomFeature, CasFeature, ClusteredLightingFeature, EnvironmentCacheFeature,
    EquirectToCubeFeature, FxaaFeature, HelperFeature, HelperMeshFeature, HiZFeature,
    IblComputeFeature, MipmapFeature, MsaaSyncFeature, OpaqueFeature, OutlineFeature,
    PrepassFeature, PresentFeature, ShadowFeature, SimpleForwardFeature, SkyboxFeature,
    SsaoFeature, SsgiFeature, SsrFeature, SsssFeature, TaaFeature, ToneMappingFeature,
    TransmissionCopyFeature, TransparentFeature, WorldMarkerFeature,
};
#[cfg(all(
    feature = "3dgs",
    feature = "rdg_bench_support",
    not(target_arch = "wasm32")
))]
use crate::graph::passes::{
    GaussianShadowAtlasReadback, GaussianShadowAtlasReadbackError,
    GaussianShadowAtlasReadbackRequestId,
};
#[cfg(feature = "3dgs")]
use crate::graph::passes::{GaussianShadowRasterFeature, GaussianSplattingFeature};
use crate::graph::render_world::RenderWorldFullRebuildReason;
use crate::graph::view_pose::ExtractedSkinPoses;
#[cfg(not(target_arch = "wasm32"))]
use crate::graph::view_pose::FrozenSkinPoses;
use myth_assets::AssetServer;
use myth_core::Result;
use myth_resources::AntiAliasingMode;
use myth_resources::uniforms::GpuLightStorage;
use myth_scene::Scene;
use myth_scene::background::BackgroundMode;
#[cfg(feature = "debug_view")]
use myth_scene::camera::DebugViewMode;
use myth_scene::camera::{Frustum, RenderCamera};

use crate::core::frame_readback::FrameReadbackQueue;
use crate::core::{
    FrameReadback, FrameReadbackError, FrameReadbackRequestId, GpuDrivenCapabilities,
    ResourceManager, WgpuContext,
};
use crate::graph::extracted::SceneFeatures;
#[cfg(feature = "3dgs")]
use crate::graph::passes::GaussianShadowProjectionCacheStats;
use crate::graph::{FrameComposer, RenderFrame};
use crate::pipeline::{
    ColorTargetKey, ComputePipelineId, ComputePipelineKey, DepthStencilKey, FullscreenPipelineKey,
    MultisampleKey, PipelineCache, PipelineCompilationMode, PipelineCompilationStatus,
    RenderPipelineId, ShaderCompilationOptions, ShaderManager, ShaderSource,
};
#[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
use crate::settings::GaussianVisibleWorksetDiagnostics;
use crate::settings::{
    ClusteredShadingMode, GpuDrivenMode, RenderPath, RendererInitConfig, RendererSettings,
};
#[cfg(feature = "3dgs")]
use crate::settings::{
    GaussianRadialViewCoverageStats, GaussianResidencyStats, GaussianStreamingPresentationStats,
    GaussianWorksetStats,
};
#[cfg(feature = "3dgs")]
use crate::visual_picker::{
    VisualPickError, VisualPickOptions, VisualPickRequestId, VisualPickStatus,
};

#[cfg(all(
    feature = "3dgs",
    feature = "rdg_bench_support",
    not(target_arch = "wasm32")
))]
const GAUSSIAN_SHADOW_PROJECTION_CACHE_ENV: &str = "MYTH_GAUSSIAN_SHADOW_PROJECTION_CACHE";

#[cfg(all(
    feature = "3dgs",
    feature = "rdg_bench_support",
    not(target_arch = "wasm32")
))]
fn gaussian_shadow_projection_cache_opt_in(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| {
        matches!(
            value.to_string_lossy().trim().to_ascii_lowercase().as_str(),
            "on" | "1" | "true" | "enabled"
        )
    })
}

#[cfg(feature = "3dgs")]
fn gaussian_shadow_projection_cache_enabled_from_environment() -> bool {
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    {
        let value = std::env::var_os(GAUSSIAN_SHADOW_PROJECTION_CACHE_ENV);
        gaussian_shadow_projection_cache_opt_in(value.as_deref())
    }
    #[cfg(not(all(feature = "rdg_bench_support", not(target_arch = "wasm32"))))]
    {
        false
    }
}

#[inline]
fn rdg_render_world_rebuild_reason(
    reason: RenderWorldFullRebuildReason,
) -> Option<RdgRenderWorldRebuildReason> {
    Some(match reason {
        RenderWorldFullRebuildReason::None => return None,
        RenderWorldFullRebuildReason::Cold | RenderWorldFullRebuildReason::SceneInitial => {
            RdgRenderWorldRebuildReason::InitialMaterialization
        }
        RenderWorldFullRebuildReason::SceneChanged => {
            RdgRenderWorldRebuildReason::SceneIdentityDrift
        }
        RenderWorldFullRebuildReason::SceneExplicit => {
            RdgRenderWorldRebuildReason::ExplicitInvalidation
        }
        RenderWorldFullRebuildReason::SceneOverflow => {
            RdgRenderWorldRebuildReason::MutationOverflow
        }
        RenderWorldFullRebuildReason::SceneUntrackedStorage => {
            RdgRenderWorldRebuildReason::UntrackedSceneStorage
        }
        RenderWorldFullRebuildReason::SceneCursorOrIdentityDrift => {
            RdgRenderWorldRebuildReason::MutationCursorDrift
        }
        RenderWorldFullRebuildReason::SceneUntrackedHierarchy => {
            RdgRenderWorldRebuildReason::UntrackedHierarchy
        }
        RenderWorldFullRebuildReason::TopologyChanged => {
            RdgRenderWorldRebuildReason::TopologyChanged
        }
        RenderWorldFullRebuildReason::AssetAuthorityDrift => {
            RdgRenderWorldRebuildReason::AssetAuthorityDrift
        }
        RenderWorldFullRebuildReason::AssetEpochFallback => {
            RdgRenderWorldRebuildReason::AssetEpochChanged
        }
        RenderWorldFullRebuildReason::GpuFactsUpgrade => {
            RdgRenderWorldRebuildReason::GpuFactProfileChanged
        }
        RenderWorldFullRebuildReason::JournalOverflow => {
            RdgRenderWorldRebuildReason::ConsumerJournalOverflow
        }
    })
}

fn build_pipeline_layout(
    device: &wgpu::Device,
    bind_group_layouts: &[&Tracked<wgpu::BindGroupLayout>],
    label: &str,
) -> (
    wgpu::PipelineLayout,
    SmallVec<[Tracked<wgpu::BindGroupLayout>; 4]>,
) {
    let raw_layouts = bind_group_layouts
        .iter()
        .map(|layout| {
            let raw_layout: &wgpu::BindGroupLayout = layout;
            Some(raw_layout)
        })
        .collect::<Vec<_>>();
    let tracked_layouts = bind_group_layouts
        .iter()
        .map(|layout| (*layout).clone())
        .collect::<SmallVec<[Tracked<wgpu::BindGroupLayout>; 4]>>();
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &raw_layouts,
        immediate_size: 0,
    });

    (pipeline_layout, tracked_layouts)
}

#[cfg(feature = "debug_view")]
#[inline]
fn camera_with_debug_view_override(
    mut camera: RenderCamera,
    debug_view_mode_override: Option<DebugViewMode>,
) -> RenderCamera {
    if let Some(mode) = debug_view_mode_override {
        camera.debug_view.mode = mode;
    }
    camera
}

/// Resolve camera state against the selected render path before any frame
/// extraction observes it.
///
/// `BasicForward` has no temporal resolve. Feeding it a TAA camera unchanged
/// would therefore rasterize a jittered frame that is presented directly, and
/// would keep TAA-specific pipeline/history state alive despite never building
/// a TAA pass. It also has no post-process debug-overlay stage. Preserve the
/// caller-owned camera and downgrade only this copied render snapshot to the
/// capabilities provided by the path. Material-override debug modes remain
/// available because they are resolved by the scene shaders themselves.
#[inline]
fn camera_for_render_path(mut camera: RenderCamera, render_path: RenderPath) -> RenderCamera {
    if render_path.supports_post_processing() {
        if camera.aa_mode.is_taa() {
            // Both opaque TAA rasterization and the later unjittered depth
            // share CPU/GPU visibility. Expand the clean clip rectangle by
            // this frame's jitter so neither grid loses edge-only geometry.
            let extent = glam::Vec2::ONE + camera.jitter.abs();
            let clip_scale =
                glam::Mat4::from_scale(glam::Vec3::new(extent.x.recip(), extent.y.recip(), 1.0));
            camera.frustum = Frustum::from_matrix(
                clip_scale * camera.unjittered_projection * camera.view_matrix,
            );
        }
        return camera;
    }

    #[cfg(feature = "debug_view")]
    if camera.debug_view.mode.is_post_process() {
        camera.debug_view.mode = DebugViewMode::None;
    }

    if camera.aa_mode.is_taa() {
        camera.aa_mode = AntiAliasingMode::None;
        camera.jitter = glam::Vec2::ZERO;
        camera.projection_matrix = camera.unjittered_projection;
        camera.view_projection_matrix = camera.unjittered_projection * camera.view_matrix;
        camera.frustum = Frustum::from_matrix(camera.view_projection_matrix);
    }
    camera
}

/// O(1) pipeline/module ownership counts for correlating diagnostic attempts.
/// Counts include all views using this renderer, not only its main surface.
#[cfg(feature = "rdg_bench_support")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RdgPipelineCacheSnapshot {
    render_pipeline_count: usize,
    compute_pipeline_count: usize,
    shader_module_count: usize,
    pipeline_settings_version: u64,
    driver_cache_created: bool,
    mipmap_pipeline_count: usize,
    mipmap_pipeline_builds: u64,
    mipmap_shader_builds: u64,
    mipmap_last_pipeline_format: Option<wgpu::TextureFormat>,
    mipmap_pipeline_factory_ns: u64,
    mipmap_static_resource_factory_ns: u64,
}

#[cfg(feature = "rdg_bench_support")]
impl RdgPipelineCacheSnapshot {
    #[must_use]
    pub const fn render_pipeline_count(self) -> usize {
        self.render_pipeline_count
    }

    #[must_use]
    pub const fn compute_pipeline_count(self) -> usize {
        self.compute_pipeline_count
    }

    #[must_use]
    pub const fn shader_module_count(self) -> usize {
        self.shader_module_count
    }

    #[must_use]
    pub const fn pipeline_settings_version(self) -> u64 {
        self.pipeline_settings_version
    }

    #[must_use]
    pub const fn driver_cache_created(self) -> bool {
        self.driver_cache_created
    }
    /// MipmapGenerator owns a separate per-format factory, outside PipelineCache.
    pub const fn mipmap_pipeline_count(self) -> usize {
        self.mipmap_pipeline_count
    }
    pub const fn mipmap_pipeline_builds(self) -> u64 {
        self.mipmap_pipeline_builds
    }
    pub const fn mipmap_shader_builds(self) -> u64 {
        self.mipmap_shader_builds
    }
    pub const fn mipmap_last_pipeline_format(self) -> Option<wgpu::TextureFormat> {
        self.mipmap_last_pipeline_format
    }
    /// Cumulative CPU factory wall time, including pipeline-layout creation.
    pub const fn mipmap_pipeline_factory_ns(self) -> u64 {
        self.mipmap_pipeline_factory_ns
    }
    /// Cumulative shader/layout/sampler factory wall time.
    pub const fn mipmap_static_resource_factory_ns(self) -> u64 {
        self.mipmap_static_resource_factory_ns
    }
}

/// The main renderer responsible for GPU rendering operations.
///
/// The renderer manages the complete rendering pipeline including:
/// - GPU context (device, queue, surface)
/// - Resource management (buffers, textures, bind groups)
/// - Pipeline caching (shader compilation, PSO creation)
/// - Frame rendering (scene extraction, command submission)
///
/// # Lifecycle
///
/// 1. Create with [`Renderer::new`] (no GPU resources allocated)
/// 2. Initialize GPU with [`Renderer::init`]
/// 3. Render frames with [`Renderer::begin_frame`]
/// 4. Clean up with [`Renderer::maybe_prune`]
pub struct Renderer {
    backend_id: u64,
    target_generation: u64,
    submitted_output: Option<ViewOutput>,
    legacy_show_helpers: bool,
    size: (u32, u32),
    init_config: RendererInitConfig,
    settings: RendererSettings,
    surface_present_mode_override: Option<wgpu::PresentMode>,
    #[cfg(feature = "terrain")]
    terrain_config: crate::terrain::TerrainRenderConfig,
    /// Persistent renderer-wide override applied to the copied camera snapshot
    /// before render-path capability resolution. `Some(DebugViewMode::None)`
    /// deliberately forces the final image and is distinct from clearing the
    /// override.
    #[cfg(feature = "debug_view")]
    debug_view_mode_override: Option<DebugViewMode>,
    #[cfg(feature = "3dgs")]
    gaussian_shadow_projection_cache_enabled: bool,
    pipeline_compilation_mode: PipelineCompilationMode,
    context: Option<RendererState>,
}

/// Shared inputs for successive independently extracted views. Each view's
/// submission history stays in its own RenderFrame.
#[derive(Default)]
struct ViewExtractionCache {
    material_recipes: ExtractedMaterialRecipes,
    skin_poses: ExtractedSkinPoses,
    environment_textures: crate::graph::asset_frame::RetainedTextureSelection,
}

/// Internal renderer state
struct RendererState {
    #[cfg(feature = "terrain")]
    terrain_runtime: crate::terrain::TerrainRenderRuntime,
    wgpu_ctx: WgpuContext,
    frame_readback: FrameReadbackQueue,
    resource_manager: ResourceManager,
    pipeline_cache: PipelineCache,
    shader_manager: ShaderManager,

    render_frame: Box<RenderFrame>,
    view_extraction_cache: ViewExtractionCache,
    active_view: Option<u128>,
    dormant_views: rustc_hash::FxHashMap<u128, Box<DormantViewState>>,
    // Only a tentative scene or asset rebind needs a second domain for this view.
    displaced_views: rustc_hash::FxHashMap<u128, Box<DormantViewState>>,
    /// Render lists (separated from `render_frame` to avoid borrow conflicts)
    render_lists: RenderLists,
    // /// Frame blackboard (cross-pass transient data communication, cleared each frame)
    // blackboard: FrameBlackboard,
    global_bind_group_cache: GlobalBindGroupCache,

    // ===== RDG (Declarative Render Graph) =====
    /// Renderer-attempt lifecycle lives beside GraphStorage so Composer can
    /// retain a shared, non-atomic guard while RenderGraph exclusively borrows
    /// topology storage for the frame lifetime.
    pub(crate) rdg_diagnostics: RdgDiagnosticsRecorder,
    #[cfg(feature = "rdg_bench_support")]
    pub(crate) rdg_gpu_timings: RdgGpuTimingRecorder,
    pub(crate) graph_storage: GraphStorage,
    // pub(crate) sampler_registry: SamplerRegistry,
    pub(crate) transient_pool: TransientPool,
    pub(crate) history_registry: HistoryRegistry,
    pub(crate) persistent_buffer_registry: PersistentBufferRegistry,
    pub(crate) gpu_scene_capacity: GpuSceneCapacityLedger,
    /// Becomes sticky after the first valid Auto/Required renderer attempt.
    /// Fresh CPU-only renderers can then skip every GPU Scene maintenance
    /// scan, while a later switch to Off still ages previously retained state.
    gpu_scene_maintenance_armed: bool,
    /// Persistent CPU authority and static backend state for the first
    /// executable GPU-driven scene-submission slice.
    pub(crate) gpu_scene: GpuScene,
    pub(crate) gpu_scene_cull: GpuSceneCullFeature,
    pub(crate) gpu_scene_render: GpuSceneRenderFeature,
    /// Fixed-capacity, submission-transactional Auto backend policy.
    pub(crate) gpu_driven_policy: GpuDrivenAutoPolicy,
    pub(crate) frame_arena: FrameArena,

    // Post-processing passes
    pub(crate) fxaa_pass: FxaaFeature,
    pub(crate) outline_pass: OutlineFeature,
    pub(crate) outline_mask_pass: PrepassFeature,
    pub(crate) outline_scene_depth_pass: PrepassFeature,
    pub(crate) taa_pass: TaaFeature,
    pub(crate) cas_pass: CasFeature,
    pub(crate) tone_map_pass: ToneMappingFeature,
    pub(crate) present_pass: PresentFeature,
    /// Lazily materialized fullscreen resources for the one-shot final-LDR
    /// capture branch. The empty feature itself owns no GPU allocation.
    pub(crate) frame_capture_present_pass: PresentFeature,
    pub(crate) bloom_pass: BloomFeature,
    pub(crate) ssao_pass: SsaoFeature,
    pub(crate) hiz_pass: HiZFeature,
    pub(crate) ssgi_pass: SsgiFeature,
    pub(crate) ssr_pass: SsrFeature,

    // Scene rendering passes
    pub(crate) prepass: PrepassFeature,
    pub(crate) post_taa_depth_prepass: PrepassFeature,
    pub(crate) opaque_pass: OpaqueFeature,
    pub(crate) skybox_pass: SkyboxFeature,
    pub(crate) transparent_pass: TransparentFeature,
    pub(crate) transmission_copy_pass: TransmissionCopyFeature,
    pub(crate) simple_forward_pass: SimpleForwardFeature,
    pub(crate) world_marker_base_pass: WorldMarkerFeature,
    pub(crate) world_marker_overlay_pass: WorldMarkerFeature,
    pub(crate) helper_pass: HelperFeature,
    pub(crate) helper_mesh_pass: HelperMeshFeature,
    pub(crate) ssss_pass: SsssFeature,
    pub(crate) msaa_sync_pass: MsaaSyncFeature,

    // Shadow + Compute passes (migrated from old system)
    pub(crate) shadow_pass: ShadowFeature,
    pub(crate) environment_cache: EnvironmentCacheFeature,
    pub(crate) equirect_to_cube_pass: EquirectToCubeFeature,
    pub(crate) ibl_pass: IblComputeFeature,
    pub(crate) atmosphere_pass: AtmosphereFeature,
    pub(crate) clustered_lighting_pass: ClusteredLightingFeature,
    pub(crate) mipmap_pass: MipmapFeature,

    #[cfg(feature = "3dgs")]
    // Gaussian Splatting
    pub(crate) gaussian_splatting_pass: GaussianSplattingFeature,
    #[cfg(feature = "3dgs")]
    pub(crate) gaussian_shadow_raster_pass: GaussianShadowRasterFeature,

    // Debug view (compile-time gated)
    #[cfg(feature = "debug_view")]
    pub(crate) debug_view_pass: DebugViewFeature,

    /// Cached staging buffer for synchronous `readback_pixels()`.
    /// Re-used across calls when the required size has not changed.
    cached_readback_buffer: Option<wgpu::Buffer>,
    /// Size (in bytes) of the cached readback buffer.
    cached_readback_buffer_size: u64,
}

/// Only additional views allocate this retained state. GPU Scene recipes carry
/// previous transforms, so they must follow the view together with CPU history.
struct DormantViewState {
    last_used_frame: u64,
    frame: Box<RenderFrame>,
    active_views: Vec<crate::core::RenderView>,
    gpu_scene: GpuScene,
    capacity: GpuSceneCapacityLedger,
    render: GpuSceneRenderFeature,
    cull: GpuSceneCullFeature,
    policy: GpuDrivenAutoPolicy,
}

impl Default for DormantViewState {
    fn default() -> Self {
        Self {
            last_used_frame: 0,
            frame: Box::new(RenderFrame::new()),
            active_views: Vec::new(),
            gpu_scene: GpuScene::new(),
            capacity: GpuSceneCapacityLedger::new(),
            render: GpuSceneRenderFeature::new(),
            cull: GpuSceneCullFeature::new(),
            policy: GpuDrivenAutoPolicy::new(),
        }
    }
}

impl DormantViewState {
    fn swap_active(&mut self, state: &mut RendererState) {
        std::mem::swap(&mut self.frame, &mut state.render_frame);
        std::mem::swap(&mut self.active_views, &mut state.render_lists.active_views);
        std::mem::swap(&mut self.gpu_scene, &mut state.gpu_scene);
        std::mem::swap(&mut self.capacity, &mut state.gpu_scene_capacity);
        std::mem::swap(&mut self.render, &mut state.gpu_scene_render);
        std::mem::swap(&mut self.cull, &mut state.gpu_scene_cull);
        std::mem::swap(&mut self.policy, &mut state.gpu_driven_policy);
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FrameTime {
    pub time: f32,
    pub delta_time: f32,
    pub frame_count: u64,
}

/// Producer-side scratch for publishing views before a renderer is borrowed.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct OwnedViewExtractor {
    material_facts: MaterialFactScratch,
    material_recipes: ExtractedMaterialRecipes,
    skins: FrozenSkinPoses,
    retained: Option<Box<RetainedSceneExtraction>>,
    profile_capture: bool,
    last_profile: Option<OwnedViewCaptureProfile>,
}

/// Opt-in breakdown of an owned scene publication on the producer.
#[cfg(not(target_arch = "wasm32"))]
pub struct OwnedViewCaptureProfile {
    pub scene_rows: std::time::Duration,
    pub companions: std::time::Duration,
    pub asset_selection: std::time::Duration,
    pub skin_poses: std::time::Duration,
    pub rebuilt_rows: u32,
    pub rebuild_reason: Option<RdgRenderWorldRebuildReason>,
    pub refreshed_shared_materials: u32,
    pub rebuilt_material_recipes: u32,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct RetainedSceneExtraction {
    namespace: Option<AssetServer>,
    scene: ExtractedScene,
    previous: Option<OwnedRenderSceneCursor>,
    assets: RetainedSceneAssets,
}

#[cfg(not(target_arch = "wasm32"))]
impl OwnedViewExtractor {
    /// Sample CPU timings for successful captures when diagnostics are active.
    pub fn profile_capture(&mut self, enabled: bool) {
        self.profile_capture = enabled;
        self.last_profile = None;
    }

    pub fn last_capture_profile(&self) -> Option<&OwnedViewCaptureProfile> {
        self.last_profile.as_ref()
    }

    /// Share unchanged source rows between publications. Each packet can still
    /// recover the complete scene for a new renderer or after a skipped frame.
    pub fn enable_scene_stream(&mut self) {
        self.retained.get_or_insert_with(Default::default);
    }

    /// Retains the mesh data, material recipes, texture generations and scene
    /// settings selected by this publication. The renderer resolves the camera
    /// for its own target and may consume the packet after the world advances.
    /// Supports the detached view restrictions of [`Renderer::extract_view`],
    /// including skinning and CPU-backed morph targets. A full snapshot can cross a native thread.
    pub fn capture(
        &mut self,
        frame: &myth_scene::SceneFrame<'_>,
        sample: &myth_scene::CameraSample,
        assets: &AssetServer,
        frame_time: FrameTime,
    ) -> Result<OwnedViewSnapshot> {
        self.capture_with_transparent_companions(frame, sample, assets, frame_time, &[])
    }

    /// Captures a view with additional transparent mesh draws.
    /// Their materials and textures are sealed along with the ordinary view.
    pub fn capture_with_transparent_companions(
        &mut self,
        frame: &myth_scene::SceneFrame<'_>,
        sample: &myth_scene::CameraSample,
        assets: &AssetServer,
        frame_time: FrameTime,
        companions: &[crate::TransparentCompanion],
    ) -> Result<OwnedViewSnapshot> {
        #[cfg(feature = "terrain")]
        if !frame.scene().terrain_instances.is_empty() {
            return Err(myth_core::Error::General(
                "extract terrain with published pages or use Renderer::capture_resident_view"
                    .into(),
            ));
        }
        self.capture_inputs(
            frame,
            sample,
            assets,
            frame_time,
            companions,
            #[cfg(feature = "terrain")]
            None,
        )
    }

    fn capture_inputs(
        &mut self,
        frame: &myth_scene::SceneFrame<'_>,
        sample: &myth_scene::CameraSample,
        assets: &AssetServer,
        frame_time: FrameTime,
        companions: &[crate::TransparentCompanion],
        #[cfg(feature = "terrain")] terrain: Option<Box<crate::terrain::ResidentTerrainView>>,
    ) -> Result<OwnedViewSnapshot> {
        #[cfg(feature = "rdg_bench_support")]
        let started = web_time::Instant::now();
        ExtractedViewInputs::validate(frame.scene()).map_err(myth_core::Error::General)?;
        let capture_started = self.profile_capture.then(std::time::Instant::now);
        let (scene, next_cursor) = if let Some(retained) = self.retained.as_mut() {
            if retained
                .namespace
                .as_ref()
                .is_none_or(|old| !old.same_namespace(assets))
            {
                **retained = RetainedSceneExtraction {
                    namespace: Some(assets.clone()),
                    ..Default::default()
                };
            }
            let previous = retained.previous.take();
            let (scene, cursor) = OwnedRenderScene::capture_retained(
                frame,
                &mut retained.scene,
                assets,
                f64::from(frame_time.time),
                previous,
            )
            .map_err(myth_core::Error::General)?;
            (scene, Some(cursor))
        } else {
            let scene = OwnedRenderScene::capture(frame, assets, &mut self.material_facts)
                .map_err(myth_core::Error::General)?;
            (scene, None)
        };
        let rows_done = self.profile_capture.then(std::time::Instant::now);
        let (items, retained_assets) = match self.retained.as_deref_mut() {
            Some(retained) => (
                retained.scene.render_items.as_slice(),
                Some(&mut retained.assets),
            ),
            None => (scene.direct_items().expect("direct scene capture"), None),
        };
        let companions = OwnedRenderScene::capture_transparent_companions(items, assets, companions);
        let companions_done = self.profile_capture.then(std::time::Instant::now);
        // The receiving renderer chooses the path after this snapshot crosses threads.
        let settings = ScenePassSettings::capture(frame.scene(), assets, RenderPath::HighFidelity);
        let extra_draws = [
            companions.as_slice(),
            #[cfg(feature = "terrain")]
            terrain
                .as_ref()
                .map_or(&[][..], |view| view.attachment_frame().items.as_slice()),
        ];
        let selected =
            if let Some((cache, cursor)) = retained_assets.zip(next_cursor) {
                ExtractedAssets::capture_retained(
                    assets,
                    items,
                    &extra_draws,
                    settings.view_textures(frame.scene()),
                    &mut self.material_recipes,
                    cache,
                    cursor.asset_shape(),
                )
            } else {
                ExtractedAssets::capture(
                    assets,
                    items,
                    &extra_draws,
                    settings.view_textures(frame.scene()),
                    &mut self.material_recipes,
                    None,
                )
            }
            .map_err(myth_core::Error::General)?;
        // Page recipes belong to the render-side publication and can precede
        // the current live morph phase. Keep that choice across extraction.
        #[cfg(feature = "terrain")]
        let selected = if let Some(view) = &terrain {
            view.merge_assets(selected)
                .map_err(myth_core::Error::General)?
        } else {
            selected
        };
        let assets_done = self.profile_capture.then(std::time::Instant::now);
        let skins = self.skins.capture(
            frame,
            items.iter().filter_map(|item| item.skeleton),
        );
        if let (Some(start), Some(rows_done), Some(companions_done), Some(assets_done)) =
            (capture_started, rows_done, companions_done, assets_done)
        {
            let stats = self.retained.as_ref().map(|retained| retained.scene.owned_capture_stats());
            let (refreshed_shared_materials, rebuilt_material_recipes) = self.material_recipes.work();
            self.last_profile = Some(OwnedViewCaptureProfile {
                scene_rows: rows_done.duration_since(start),
                companions: companions_done.duration_since(rows_done),
                asset_selection: assets_done.duration_since(companions_done),
                skin_poses: assets_done.elapsed(),
                rebuilt_rows: stats.as_ref().map_or(0, |stats| stats.items_rebuilt),
                rebuild_reason: stats.and_then(|stats| rdg_render_world_rebuild_reason(stats.full_rebuild_reason)),
                refreshed_shared_materials,
                rebuilt_material_recipes,
            });
        }
        if let Some(retained) = self.retained.as_mut() {
            retained.previous = next_cursor;
        }
        Ok(OwnedViewSnapshot {
            sample: *sample,
            frame_time,
            scene,
            skins,
            inputs: {
                let inputs = ExtractedViewInputs::new(frame.id(), settings, selected, companions);
                #[cfg(feature = "terrain")]
                let inputs = inputs.with_resident_terrain(terrain);
                inputs
            },
            namespace: assets.clone(),
            hierarchy: frame.scene().last_transform_update_stats(),
            mutation_journal_bytes: frame
                .scene()
                .render_mutation_journal_stats()
                .estimated_retained_bytes,
            #[cfg(feature = "rdg_bench_support")]
            extract_elapsed_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
        })
    }
}

/// A transferable render publication, independent of the authoring scene,
/// view history and render target. Mesh-only publications can cross devices.
/// A terrain publication retains the selected surface generations in the originating
/// renderer's asset namespace until submission or cancellation.
#[cfg(not(target_arch = "wasm32"))]
#[must_use = "submit or drop the render publication"]
pub struct OwnedViewSnapshot {
    sample: myth_scene::CameraSample,
    frame_time: FrameTime,
    scene: OwnedRenderScene,
    skins: FrozenSkinPoses,
    inputs: ExtractedViewInputs,
    // Keep the storage domain alive and distinguish a new asset namespace
    // from an old one with coincident handles. Draws use the captured inputs.
    namespace: AssetServer,
    hierarchy: myth_scene::TransformUpdateStats,
    mutation_journal_bytes: usize,
    #[cfg(feature = "rdg_bench_support")]
    extract_elapsed_ns: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl OwnedViewSnapshot {
    #[must_use]
    pub fn frame_id(&self) -> myth_scene::SceneFrameId {
        self.inputs.frame_id()
    }

    #[must_use]
    pub const fn frame_time(&self) -> FrameTime {
        self.frame_time
    }
}

#[cfg(not(target_arch = "wasm32"))]
const _: fn() = || {
    fn assert_transferable<T: Send + 'static>() {}
    assert_transferable::<OwnedViewSnapshot>();
};

/// The configured window surface identified by one renderer generation.
///
/// Capture this token on the renderer's owner thread and carry it alongside
/// the snapshot request. Resizing, suspending or replacing the surface
/// invalidates earlier tokens. Reconfiguring the attached surface at the same
/// extent, including a present-mode change, preserves its token.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotSurfaceTarget {
    backend: u64,
    generation: u64,
    size: (u32, u32),
}

#[cfg(not(target_arch = "wasm32"))]
impl SnapshotSurfaceTarget {
    /// Monotonic generation within the renderer.
    #[must_use]
    pub const fn generation(self) -> u64 {
        self.generation
    }

    /// Configured surface extent in pixels.
    #[must_use]
    pub const fn size(self) -> (u32, u32) {
        self.size
    }
}

/// A window renderer configuration and its already configured swapchain.
#[cfg(not(target_arch = "wasm32"))]
#[must_use = "install the window renderer on its rendering thread"]
pub struct WindowRendererSeed {
    context: WgpuContext,
    settings: RendererSettings,
    init: RendererInitConfig,
    size: (u32, u32),
    present_mode: Option<wgpu::PresentMode>,
    compilation: PipelineCompilationMode,
}

#[cfg(not(target_arch = "wasm32"))]
const _: fn() = || {
    fn assert_send<T: Send + 'static>() {}
    assert_send::<WindowRendererSeed>();
};

/// A render attempt whose scene and mesh asset inputs have already been extracted.
/// It retains the ordinary renderer's per-view caches until submission or abandonment.
#[must_use = "render or drop the extracted attempt"]
pub struct ExtractedView<'r>(FrameComposer<'r, ExtractedSceneSettings<'r>>);

impl<'r> ExtractedView<'r> {
    /// Supplies a custom order using the sealed publication and accepted
    /// transparent draws. The provider runs at most once before encoding.
    /// It can reorder submitted draws using owned application data.
    #[must_use]
    pub fn with_transparent_order_provider<F>(self, provider: F) -> Self
    where
        F: for<'view> FnOnce(
                crate::ExtractedTransparentOrderView<'view>,
            ) -> crate::TransparentOrderCohort
            + 'r,
    {
        Self(self.0.with_extracted_transparent_order_provider(provider))
    }

    /// Builds the ordinary render graph, prepares its live resources, and submits it.
    pub fn render(self) {
        self.0.render();
    }

    /// Renders the view and returns the output published by this submission.
    ///
    /// Returns `None` if this attempt did not submit, even when an earlier
    /// attempt left an image in the target. Surface outputs describe a frame
    /// already presented by the renderer.
    #[must_use]
    pub fn render_with_output(self) -> Option<ViewOutput> {
        self.0.render_with_output()
    }

    #[cfg(all(test, feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    fn render_with_acquire_timeout(self) -> Option<ViewOutput> {
        Self(self.0.with_forced_surface_acquisition_failure(
            crate::graph::core::RdgSurfaceAcquireFailure::Timeout,
        ))
        .render_with_output()
    }

    /// Adds a graph pass to this extracted view. Capture any pass inputs in
    /// the hook. The detached view provides no live authoring Scene to passes.
    pub fn add_custom_pass(
        self,
        stage: crate::graph::core::HookStage,
        hook: impl FnOnce(
            &mut crate::graph::core::RenderGraph<'r>,
            crate::graph::core::GraphBlackboard,
        ) -> crate::graph::core::GraphBlackboard
        + 'r,
    ) -> Self {
        Self(self.0.add_custom_pass(stage, hook))
    }

    /// Adds an extracted-view graph hook with an explicit depth requirement.
    /// The same render path and attachment restrictions as
    /// [`FrameComposer::add_custom_pass_with_depth`] apply.
    pub fn add_custom_pass_with_depth(
        self,
        stage: crate::graph::core::HookStage,
        depth: crate::graph::core::HookDepthRequirement,
        hook: impl FnOnce(
            &mut crate::graph::core::RenderGraph<'r>,
            crate::graph::core::GraphBlackboard,
        ) -> crate::graph::core::GraphBlackboard
        + 'r,
    ) -> Self {
        Self(self.0.add_custom_pass_with_depth(stage, depth, hook))
    }

    /// Registers opaque color replacement for an extracted view using the
    /// ordinary composer's submission and depth rules.
    #[must_use]
    pub fn with_opaque_draw_replacement(self, cohort: crate::OpaqueDrawReplacementCohort) -> Self {
        Self(self.0.with_opaque_draw_replacement(cohort))
    }
}

struct PendingView<'v> {
    view: crate::graph::composer::ViewAttempt<'v>,
    camera: RenderCamera,
    inputs: Option<ExtractedViewInputs>,
    #[cfg(feature = "rdg_bench_support")]
    extract_elapsed_ns: u64,
}

/// A publication extracted into the ordinary RenderWorld of each requested view.
/// No authoring world or source asset borrow crosses this boundary. Each view
/// retains its own history; graph storage and submission stay on the renderer.
#[must_use = "render the extracted views or drop them to abandon their attempts"]
pub struct ExtractedViews<'r, 'v> {
    renderer: &'r mut Renderer,
    views: Vec<PendingView<'v>>,
    next: usize,
    hierarchy: myth_scene::TransformUpdateStats,
    mutation_journal_bytes: usize,
    frame_time: FrameTime,
}

impl ExtractedViews<'_, '_> {
    /// Submit the remaining views in extraction order.
    pub fn render(mut self) {
        while let Some(view) = self.next_view() {
            view.render();
        }
    }

    /// Yield the next available view in extraction order.
    pub fn next_view(&mut self) -> Option<ExtractedView<'_>> {
        let index = (self.next..self.views.len()).find(|&i| self.views[i].inputs.is_some())?;
        self.next = index + 1;
        self.take_view(index)
    }

    /// Borrows the shared headless target if it still holds this output.
    ///
    /// Use the receipt from [`ExtractedView::render_with_output`] and submit
    /// any GPU copy before rendering another view in the batch.
    #[must_use]
    pub fn headless_output(&self, output: ViewOutput) -> Option<&wgpu::Texture> {
        if self.renderer.is_output_current(output) {
            self.renderer.headless_texture()
        } else {
            None
        }
    }

    /// Reads the current headless output and waits for the transfer to finish.
    /// A stale receipt or a surface output returns `Ok(None)`.
    pub fn readback_output(&mut self, output: ViewOutput) -> Result<Option<Vec<u8>>> {
        if self.headless_output(output).is_none() {
            return Ok(None);
        }
        self.renderer.readback_pixels().map(Some)
    }

    /// Begin submission for the view at this extraction index. Each index is
    /// available once. Dropping the result abandons that view's submission.
    pub fn take_view(&mut self, index: usize) -> Option<ExtractedView<'_>> {
        let pending = self.views.get_mut(index)?;
        let inputs = pending.inputs.take()?;
        let view = pending
            .view
            .0
            .as_deref_mut()
            .expect("batch uses explicit views");
        let key = view.id().as_u128();
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        let trace = self
            .renderer
            .timeline_keys(inputs.frame_id(), key, self.frame_time);
        let state = self
            .renderer
            .context
            .as_mut()
            .expect("batch borrows an initialized renderer");
        // No previous graph may refer to state being switched or scratch being reset.
        state.graph_storage.clear();
        state.activate_view(key);
        state
            .rdg_diagnostics
            .start_renderer_attempt(self.frame_time.frame_count);
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        state.rdg_diagnostics.attach_timeline(trace);
        let world_stats = state.render_frame.last_render_world_sync_stats();
        state
            .rdg_diagnostics
            .record_render_world(render_world_snapshot(
                self.hierarchy,
                self.mutation_journal_bytes,
                world_stats,
            ));
        #[cfg(feature = "rdg_bench_support")]
        {
            state
                .rdg_diagnostics
                .record_extract_preparation(world_stats.preparation);
            state
                .rdg_diagnostics
                .record_deferred_extract_elapsed(pending.extract_elapsed_ns);
            state
                .rdg_gpu_timings
                .poll(&state.wgpu_ctx.device, self.frame_time.frame_count);
        }
        state.begin_graph(self.renderer.settings.gpu_driven, self.frame_time);
        state.set_view_msaa(&pending.camera);
        // Upload allocators, GPU cache ages and temporal liveness advance in
        // actual submission order, including when the caller reorders views.
        state.resource_manager.next_frame();
        let mut camera = pending.camera;
        state.render_frame.render_state.update(
            inputs.frame_id().scene_id(),
            &camera,
            self.frame_time,
            state.resource_manager.frame_index(),
            state.wgpu_ctx.size(),
        );
        if state.render_frame.render_state.temporal_serial() == 1 {
            camera.camera_cut = 1;
        }
        let Ok(composer) = self.renderer.compose_view(
            crate::graph::composer::ViewAttempt(Some(view)),
            camera,
            self.frame_time,
            #[cfg(feature = "terrain")]
            None,
            |_, namespace, cache, _| {
                Ok::<_, std::convert::Infallible>((inputs.with_skins(&cache.skin_poses), namespace))
            },
        );
        Some(ExtractedView(composer))
    }
}

impl Drop for ExtractedViews<'_, '_> {
    fn drop(&mut self) {
        self.renderer
            .context
            .as_mut()
            .expect("batch owns renderer")
            .settle_view_rebinds();
    }
}

impl RendererState {
    fn activate_view(&mut self, view_key: u128) {
        if self.active_view != Some(view_key) {
            if let Some(previous) = self.active_view {
                let mut next = self.dormant_views.remove(&view_key).unwrap_or_default();
                next.swap_active(self);
                next.last_used_frame = self.resource_manager.frame_index();
                self.dormant_views.insert(previous, next);
            }
            self.active_view = Some(view_key);
        }
    }

    fn bind_view_domain(
        &mut self,
        assets: &AssetServer,
        scene_id: u32,
        committed_scene: Option<u32>,
    ) {
        let current = &self.render_frame.asset_namespace;
        let new_namespace = current
            .as_ref()
            .is_some_and(|old| !old.same_namespace(assets));
        let rebind = current.is_some() && committed_scene.is_some_and(|old| old != scene_id);
        if rebind || new_namespace {
            let mut displaced = Box::<DormantViewState>::default();
            displaced.swap_active(self);
            if committed_scene.is_some() {
                let key = self.active_view.expect("explicit view has a domain");
                let old = self.displaced_views.insert(key, displaced);
                debug_assert!(old.is_none());
            } else {
                displaced
                    .gpu_scene
                    .reset_residency(&mut self.persistent_buffer_registry);
            }
        }
        if self.render_frame.asset_namespace.is_none() {
            self.render_frame.asset_namespace = Some(assets.clone());
        }
    }

    /// Settle completed attempts before the next extraction or cache retirement.
    /// A fresh candidate has its own RenderState. Only a successful GPU submission
    /// sets its normal temporal commit marker, including when a graph has no draws.
    fn settle_view_rebinds(&mut self) {
        if self.displaced_views.is_empty() {
            return;
        }
        let mut displaced = std::mem::take(&mut self.displaced_views);
        for (key, mut old) in displaced.drain() {
            if self.active_view == Some(key) {
                if !self.render_frame.render_state.was_submitted() {
                    self.graph_storage.clear();
                    old.swap_active(self);
                }
            } else {
                let candidate = self
                    .dormant_views
                    .get_mut(&key)
                    .expect("rebound view is retained");
                if !candidate.frame.render_state.was_submitted() {
                    old.last_used_frame = candidate.last_used_frame;
                    std::mem::swap(candidate, &mut old);
                }
            }
            old.gpu_scene
                .reset_residency(&mut self.persistent_buffer_registry);
        }
        self.displaced_views = displaced;
    }

    fn begin_graph(&mut self, mode: GpuDrivenMode, frame_time: FrameTime) {
        if mode != GpuDrivenMode::Off {
            self.gpu_scene_maintenance_armed = true;
        }
        if self.gpu_scene_maintenance_armed {
            self.gpu_scene.maintain_residency(
                &mut self.persistent_buffer_registry,
                f64::from(frame_time.time),
            );
        }
        if self.gpu_scene_maintenance_armed || self.gpu_scene_capacity.has_queued_maintenance() {
            self.gpu_scene_capacity
                .maintain(&mut self.gpu_scene, &mut self.gpu_scene_render);
        }
        // Reset the arena in O(1) — all previous PassNodes are trivially
        // forgotten (no Drop needed).
        self.frame_arena.reset();

        // Advance the bind-group cache's frame counter for TTL tracking.
        self.global_bind_group_cache.begin_frame();
        self.pipeline_cache.begin_frame();
    }

    fn set_view_msaa(&mut self, camera: &RenderCamera) {
        let requested_msaa = camera.aa_mode.msaa_sample_count();
        if self.wgpu_ctx.msaa_samples != requested_msaa {
            self.wgpu_ctx.msaa_samples = requested_msaa;
            self.wgpu_ctx.pipeline_settings_version += 1;
        }
    }
}

fn render_world_snapshot(
    hierarchy_stats: myth_scene::TransformUpdateStats,
    mutation_journal_bytes: usize,
    render_world_stats: crate::graph::render_world::RenderWorldSyncStats,
) -> RdgRenderWorldSnapshot {
    let retained_bytes = render_world_stats
        .retained_bytes
        .saturating_add(hierarchy_stats.retained_bytes)
        .saturating_add(mutation_journal_bytes);
    RdgRenderWorldSnapshot {
        scene_id: Some(render_world_stats.scene_id),
        revision: render_world_stats.revision,
        resident_scene_count: render_world_stats.resident_domain_count,
        mutation_count: render_world_stats.mutation_count,
        hierarchy_dirty_roots_examined: u32::try_from(hierarchy_stats.dirty_roots_examined)
            .unwrap_or(u32::MAX),
        hierarchy_dirty_parent_links_examined: u32::try_from(
            hierarchy_stats.dirty_root_parent_links_examined,
        )
        .unwrap_or(u32::MAX),
        hierarchy_nodes_visited: u32::try_from(hierarchy_stats.visited_nodes).unwrap_or(u32::MAX),
        hierarchy_nodes_updated: u32::try_from(hierarchy_stats.updated_world_matrices)
            .unwrap_or(u32::MAX),
        hierarchy_full_traversal: hierarchy_stats.full_traversal,
        render_item_count: render_world_stats.item_count,
        render_items_reused: render_world_stats.items_reused,
        render_items_examined: render_world_stats.items_examined,
        render_items_added: render_world_stats.items_added,
        render_items_updated: render_world_stats.items_updated,
        render_items_removed: render_world_stats.items_removed,
        render_items_rebuilt: render_world_stats.items_rebuilt,
        shadow_casters_examined: render_world_stats.shadow_casters_examined,
        shadow_aggregate_rebuilt: render_world_stats.shadow_union_rebuilt,
        submitted_history_settled: render_world_stats.submitted_history_settled,
        retained_bytes: u64::try_from(retained_bytes).unwrap_or(u64::MAX),
        rebuild_reason: rdg_render_world_rebuild_reason(render_world_stats.full_rebuild_reason),
        ..RdgRenderWorldSnapshot::default()
    }
}

fn max_extracted_light_count(device: &wgpu::Device) -> usize {
    let max_storage_binding_size = device.limits().max_storage_buffer_binding_size as usize;
    let max_gpu_light_count = max_storage_binding_size / std::mem::size_of::<GpuLightStorage>();
    let max_view_position_count = max_storage_binding_size / std::mem::size_of::<[f32; 4]>();
    max_gpu_light_count.min(max_view_position_count)
}

impl Renderer {
    /// Phase 1: Create configuration (no GPU resources yet).
    ///
    /// This only stores the render settings. GPU resources are
    /// allocated when [`init`](Self::init) is called.
    ///
    /// # Arguments
    ///
    /// * `init_config` - Static GPU/device configuration (consumed at init time)
    /// * `settings` - Runtime rendering settings (can be changed later via [`update_settings`](Self::update_settings))
    #[must_use]
    pub fn new(init_config: RendererInitConfig, settings: RendererSettings) -> Self {
        Self {
            backend_id: next_backend_identity(),
            target_generation: 1,
            submitted_output: None,
            legacy_show_helpers: true,
            init_config,
            settings,
            surface_present_mode_override: None,
            #[cfg(feature = "terrain")]
            terrain_config: crate::terrain::TerrainRenderConfig::default(),
            #[cfg(feature = "debug_view")]
            debug_view_mode_override: None,
            #[cfg(feature = "3dgs")]
            gaussian_shadow_projection_cache_enabled:
                gaussian_shadow_projection_cache_enabled_from_environment(),
            pipeline_compilation_mode: PipelineCompilationMode::Synchronous,
            context: None,
            size: (0, 0),
        }
    }

    /// Override the surface's present mode independently of logical VSync.
    ///
    /// `None` preserves the default AutoVsync/AutoNoVsync policy. The override
    /// survives initialization, runtime VSync changes, resize and surface recovery.
    /// Headless views have no surface and are unaffected. Explicit modes must be
    /// supported by the surface; the Auto modes always provide a supported fallback.
    pub fn set_surface_present_mode_override(&mut self, mode: Option<wgpu::PresentMode>) {
        if self.surface_present_mode_override == mode {
            return;
        }
        self.surface_present_mode_override = mode;
        if let Some(state) = &mut self.context {
            state.wgpu_ctx.set_present_mode(mode.unwrap_or_else(|| {
                if self.settings.vsync {
                    wgpu::PresentMode::AutoVsync
                } else {
                    wgpu::PresentMode::AutoNoVsync
                }
            }));
        }
    }

    /// Select how CPU-direct scene graphics pipelines are prepared. Background
    /// requests never block submission on PSO creation; platforms without a
    /// native compilation worker retain synchronous preparation. Fullscreen,
    /// compute and custom application passes keep their own preparation policy.
    pub fn set_pipeline_compilation_mode(&mut self, mode: PipelineCompilationMode) {
        self.pipeline_compilation_mode = mode;
        if let Some(state) = &mut self.context {
            state.pipeline_cache.set_compilation_mode(mode);
        }
    }

    /// Readiness of the engine's requested scene graphics pipelines after the
    /// most recent attempt. A submitted graph may omit sources whose pipelines
    /// are pending; loading covers and one-shot views must check this status.
    #[must_use]
    pub fn pipeline_compilation_status(&self) -> PipelineCompilationStatus {
        self.context
            .as_ref()
            .map_or_else(PipelineCompilationStatus::default, |state| {
                state.pipeline_cache.compilation_status()
            })
    }

    /// Returns the current surface size in pixels as `(width, height)`.
    #[inline]
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Phase 2: Initialize GPU context with window handle.
    ///
    /// This method:
    /// 1. Creates the wgpu instance and adapter
    /// 2. Requests a device with required features/limits
    /// 3. Configures the surface for presentation
    /// 4. Initializes resource manager and pipeline cache
    pub async fn init<W>(&mut self, window: W, width: u32, height: u32) -> Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        if self.context.is_some() {
            return Ok(());
        }

        self.size = (width, height);

        let wgpu_ctx =
            WgpuContext::new(window, &self.init_config, &self.settings, width, height).await?;

        self.assemble_state(wgpu_ctx);
        log::info!("Renderer initialized (windowed)");
        Ok(())
    }

    /// Initialize from an unconfigured surface made by the window's event thread.
    /// Request the adapter, device and swapchain on this renderer's thread.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn init_with_prepared_surface(
        &mut self,
        prepared: PreparedWindowSurface,
        width: u32,
        height: u32,
    ) -> Result<()> {
        if self.context.is_some() {
            return Err(myth_core::Error::General(
                "cannot initialize an already initialized renderer with a prepared surface".into(),
            ));
        }
        if width == 0 || height == 0 {
            return Err(myth_core::Error::General(
                "a prepared window surface requires a nonzero extent".into(),
            ));
        }
        let wgpu_ctx = WgpuContext::new_with_prepared_surface(
            prepared,
            &self.init_config,
            &self.settings,
            width,
            height,
        )
        .await?;
        self.size = (width, height);
        self.assemble_state(wgpu_ctx);
        log::info!("Renderer initialized (windowed)");
        Ok(())
    }

    /// Phase 2 (headless): Initialize GPU context without a window.
    ///
    /// Creates an offscreen render target of the specified dimensions. No
    /// window surface is created, making this suitable for server-side
    /// rendering, automated testing, and GPU readback workflows.
    ///
    /// # Arguments
    ///
    /// * `width` — Render target width in pixels.
    /// * `height` — Render target height in pixels.
    /// * `format` — Desired pixel format. Pass `None` for the default
    ///   `Rgba8Unorm` (sRGB). Use `Some(Rgba16Float)` for HDR readback.
    pub async fn init_headless(
        &mut self,
        width: u32,
        height: u32,
        format: Option<myth_resources::PixelFormat>,
    ) -> Result<()> {
        if self.context.is_some() {
            return Ok(());
        }

        self.size = (width, height);

        let wgpu_format = format.map(|f| f.to_wgpu(myth_resources::ColorSpace::Srgb));

        let wgpu_ctx = WgpuContext::new_headless(
            &self.init_config,
            &self.settings,
            width,
            height,
            wgpu_format,
        )
        .await?;

        self.assemble_state(wgpu_ctx);
        log::info!("Renderer initialized (headless {width}×{height})");
        Ok(())
    }

    /// Transfer the swapchain to a new render owner. This renderer retains
    /// the same device and queue for GPU resources and independent offscreen
    /// views, and may receive the window surface back after pending work drains.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn lend_window_renderer(&mut self) -> Result<WindowRendererSeed> {
        if self.snapshot_surface_target().is_none() {
            return Err(myth_core::Error::General("no drawable window surface to lend".into()));
        }
        let context = self.context.as_mut().unwrap().wgpu_ctx.lend_window()?;
        self.reset_surface_identity();
        Ok(WindowRendererSeed {
            context,
            settings: self.settings.clone(),
            init: self.init_config.clone(),
            size: self.size,
            present_mode: self.surface_present_mode_override,
            compilation: self.pipeline_compilation_mode,
        })
    }

    /// Construct the destination render caches on the thread that will own them.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_window_renderer_seed(seed: WindowRendererSeed) -> Self {
        let mut owner = Self::new(seed.init, seed.settings);
        owner.size = seed.size;
        owner.surface_present_mode_override = seed.present_mode;
        owner.pipeline_compilation_mode = seed.compilation;
        owner.assemble_state(seed.context);
        owner
    }

    /// Lift the current swapchain after its last frame. Reattachment uses
    /// `resume_with_prepared_surface` on the renderer with the same device.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn take_prepared_window_surface(&mut self) -> Option<PreparedWindowSurface> {
        let surface = self.context.as_mut()?.wgpu_ctx
            .take_prepared_surface(self.init_config.backends)?;
        self.reset_surface_identity();
        Some(surface)
    }

    /// A frame acquisition has reported that the attached surface is lost.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn window_surface_needs_recovery(&self) -> bool {
        self.context
            .as_ref()
            .is_some_and(|state| state.wgpu_ctx.surface_recreation_required())
    }

    /// Ask the platform owner to recreate a lost transferred surface.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn request_window_surface_recovery(&self) {
        if let Some(state) = &self.context {
            state.wgpu_ctx.request_surface_recreation();
        }
    }

    /// The explicit platform present mode, if one is active.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn window_present_mode_override(&self) -> Option<wgpu::PresentMode> {
        self.surface_present_mode_override
    }

    /// Creates a retained offscreen rendering backend on the same GPU device.
    ///
    /// The view owns its target, resource caches, render graph and temporal
    /// history. It inherits the current renderer settings but does not follow
    /// later settings changes automatically. Its `Rgba8UnormSrgb` target can be
    /// sampled directly by UI rendered on the parent device; no GPU readback or
    /// second adapter/device is needed. Keep the returned renderer across frames.
    /// Gamma-space UI shaders (including myth_egui) must sample an explicitly
    /// created `Rgba8Unorm` view of this target to avoid a second sRGB decode.
    /// Its render attachment continues to use `Rgba8UnormSrgb`.
    ///
    /// Render ordinary `ViewInstance`s in any order from one shared
    /// `SceneFrame`. Simulation is owned by the caller, while every view
    /// maintains its own successfully submitted history. Editing helpers are
    /// an explicit view setting; the legacy entry point omits them here.
    ///
    /// Returns an error before allocating GPU resources if this renderer is not
    /// initialized, an extent is zero, or it exceeds the device's 2D texture limit.
    pub fn create_offscreen_view(&self, width: u32, height: u32) -> Result<Self> {
        let state = self
            .context
            .as_ref()
            .ok_or(myth_core::RenderError::NotInitialized)?;
        let wgpu_ctx = state.wgpu_ctx.create_offscreen_view(
            &self.init_config,
            &self.settings,
            width,
            height,
        )?;
        let mut view = Self::new(self.init_config.clone(), self.settings.clone());
        #[cfg(feature = "3dgs")]
        {
            view.gaussian_shadow_projection_cache_enabled =
                self.gaussian_shadow_projection_cache_enabled;
        }
        view.size = (width, height);
        view.assemble_state(wgpu_ctx);
        view.legacy_show_helpers = false;
        Ok(view)
    }

    /// Assembles the internal renderer state from a fully initialised GPU context.
    fn assemble_state(&mut self, mut wgpu_ctx: WgpuContext) {
        if let Some(mode) = self.surface_present_mode_override {
            wgpu_ctx.set_present_mode(mode);
        }
        self.backend_id = next_backend_identity();
        self.target_generation = self
            .target_generation
            .checked_add(1)
            .expect("target generation exhausted");
        self.submitted_output = None;
        let resource_manager = ResourceManager::new(
            wgpu_ctx.device.clone(),
            wgpu_ctx.queue.clone(),
            self.settings.anisotropy_clamp,
        );

        let render_frame = Box::new(RenderFrame::new());
        let global_bind_group_cache = GlobalBindGroupCache::new();

        let shadow_pass = ShadowFeature::new(&wgpu_ctx.device);
        let environment_cache = EnvironmentCacheFeature::new();
        let equirect_to_cube_pass = EquirectToCubeFeature::new();
        let ibl_pass = IblComputeFeature::new();
        let mipmap_pass = MipmapFeature::new(&wgpu_ctx.device);
        #[cfg(feature = "rdg_bench_support")]
        let rdg_gpu_timings = RdgGpuTimingRecorder::new(&wgpu_ctx.device, &wgpu_ctx.queue);
        #[cfg(feature = "3dgs")]
        let gaussian_splatting_pass = GaussianSplattingFeature::with_policies(
            &wgpu_ctx.device,
            self.settings.gaussian_residency,
            self.settings.gaussian_compositing_domain,
            self.settings.gaussian_workset,
            self.settings.gaussian_lod,
            self.gaussian_shadow_projection_cache_enabled,
        );
        #[cfg(feature = "3dgs")]
        let gaussian_shadow_raster_pass = GaussianShadowRasterFeature::new();

        let mut pipeline_cache = PipelineCache::new();
        pipeline_cache.set_compilation_mode(self.pipeline_compilation_mode);
        self.context = Some(RendererState {
            #[cfg(feature = "terrain")]
            terrain_runtime: crate::terrain::TerrainRenderRuntime::default(),
            wgpu_ctx,
            frame_readback: FrameReadbackQueue::default(),
            resource_manager,
            pipeline_cache,
            shader_manager: ShaderManager::new(),

            render_frame,
            view_extraction_cache: ViewExtractionCache::default(),
            active_view: None,
            dormant_views: rustc_hash::FxHashMap::default(),
            displaced_views: rustc_hash::FxHashMap::default(),
            render_lists: RenderLists::new(),
            global_bind_group_cache,

            rdg_diagnostics: RdgDiagnosticsRecorder::default(),
            #[cfg(feature = "rdg_bench_support")]
            rdg_gpu_timings,
            graph_storage: GraphStorage::new(),
            transient_pool: TransientPool::new(),
            history_registry: HistoryRegistry::new(),
            persistent_buffer_registry: PersistentBufferRegistry::new(),
            gpu_scene_capacity: GpuSceneCapacityLedger::new(),
            gpu_scene_maintenance_armed: false,
            gpu_scene: GpuScene::new(),
            gpu_scene_cull: GpuSceneCullFeature::new(),
            gpu_scene_render: GpuSceneRenderFeature::new(),
            gpu_driven_policy: GpuDrivenAutoPolicy::new(),
            frame_arena: FrameArena::new(),
            fxaa_pass: FxaaFeature::new(),
            outline_pass: OutlineFeature::new(),
            outline_mask_pass: PrepassFeature::new(),
            outline_scene_depth_pass: PrepassFeature::new(),
            taa_pass: TaaFeature::new(),
            cas_pass: CasFeature::new(),
            tone_map_pass: ToneMappingFeature::new(),
            present_pass: PresentFeature::new(),
            frame_capture_present_pass: PresentFeature::new(),
            bloom_pass: BloomFeature::new(),
            ssao_pass: SsaoFeature::new(),
            hiz_pass: HiZFeature::new(),
            ssgi_pass: SsgiFeature::new(),
            ssr_pass: SsrFeature::new(),

            prepass: PrepassFeature::new(),
            post_taa_depth_prepass: PrepassFeature::new(),
            opaque_pass: OpaqueFeature::new(),
            skybox_pass: SkyboxFeature::new(),
            transparent_pass: TransparentFeature::new(),
            transmission_copy_pass: TransmissionCopyFeature::new(),
            simple_forward_pass: SimpleForwardFeature::new(),
            world_marker_base_pass: WorldMarkerFeature::new_base(),
            world_marker_overlay_pass: WorldMarkerFeature::new_overlay(),
            helper_pass: HelperFeature::new(),
            helper_mesh_pass: HelperMeshFeature::new(),
            ssss_pass: SsssFeature::new(),
            msaa_sync_pass: MsaaSyncFeature::new(),

            shadow_pass,
            environment_cache,
            equirect_to_cube_pass,
            ibl_pass,
            atmosphere_pass: AtmosphereFeature::new(),
            clustered_lighting_pass: ClusteredLightingFeature::new(),
            mipmap_pass,

            #[cfg(feature = "3dgs")]
            gaussian_splatting_pass,
            #[cfg(feature = "3dgs")]
            gaussian_shadow_raster_pass,

            #[cfg(feature = "debug_view")]
            debug_view_pass: DebugViewFeature::new(),

            cached_readback_buffer: None,
            cached_readback_buffer_size: 0,
        });
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if self.size == (width, height) {
            return;
        }
        self.target_generation = self
            .target_generation
            .checked_add(1)
            .expect("target generation exhausted");
        self.submitted_output = None;
        self.size = (width, height);
        if let Some(state) = &mut self.context {
            state.wgpu_ctx.resize(width, height);
            // Invalidate all cached bind groups — texture views are now stale.
            state.global_bind_group_cache.clear();
        }
    }

    /// Detaches the platform surface while preserving the GPU device and all
    /// renderer-owned caches. Headless renderers are unaffected.
    pub fn suspend_surface(&mut self) {
        if let Some(state) = &mut self.context {
            state.wgpu_ctx.suspend_surface();
        }
    }

    /// Reattaches a platform surface after suspension without rebuilding the
    /// renderer or GPU device.
    pub fn resume_surface<W>(&mut self, window: W) -> Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        let state = self
            .context
            .as_mut()
            .ok_or(myth_core::RenderError::NotInitialized)?;
        state.wgpu_ctx.resume_surface(window)?;
        self.reset_surface_identity();
        Ok(())
    }

    /// Attach a replacement from the same factory after detaching the old
    /// window surface. This also clears the Lost flag after successful recovery.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn resume_with_prepared_surface(&mut self, prepared: PreparedWindowSurface) -> Result<()> {
        let state = self
            .context
            .as_mut()
            .ok_or(myth_core::RenderError::NotInitialized)?;
        state.wgpu_ctx.resume_with_prepared_surface(prepared)?;
        self.reset_surface_identity();
        Ok(())
    }

    /// Recreates a surface that the backend reported as lost.
    ///
    /// Returns `true` when recovery work was required. Frontends should call
    /// this at a safe point before beginning the next frame.
    pub fn recover_surface_if_needed<W>(&mut self, window: W) -> Result<bool>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        let state = self
            .context
            .as_mut()
            .ok_or(myth_core::RenderError::NotInitialized)?;
        if !state.wgpu_ctx.surface_recreation_required() {
            return Ok(false);
        }
        state.wgpu_ctx.resume_surface(window)?;
        self.reset_surface_identity();
        Ok(true)
    }

    fn reset_surface_identity(&mut self) {
        self.backend_id = next_backend_identity();
        self.target_generation = self
            .target_generation
            .checked_add(1)
            .expect("target generation exhausted");
        self.submitted_output = None;
    }

    /// Begins building a new frame for rendering.
    ///
    /// Returns a [`FrameComposer`] that provides a chainable API for
    /// configuring the render pipeline via custom pass hooks.
    ///
    /// # Usage
    ///
    /// ```rust,ignore
    /// // Method 1: Use default built-in passes
    /// if let Some(composer) = renderer.begin_frame(scene, camera, assets, time) {
    ///     composer.render();
    /// }
    ///
    /// // Method 2: With custom hooks (e.g., UI overlay)
    /// let ui_pass = &mut ui_pass;
    /// if let Some(composer) = renderer.begin_frame(scene, camera, assets, time) {
    ///     composer
    ///         .add_custom_pass(HookStage::AfterPostProcess, move |graph, bb| {
    ///             let new_surface = graph.add_pass("UI_Pass", |builder| {
    ///                 let out = builder.mutate_texture(bb.surface_out, "Surface_With_UI");
    ///                 (UiPassNode { pass: ui_pass, target_tex: out }, out)
    ///             });
    ///             GraphBlackboard { surface_out: new_surface, ..bb }
    ///         })
    ///         .render();
    /// }
    /// ```
    ///
    /// # Returns
    ///
    /// Returns `Some(FrameComposer)` if frame preparation succeeds,
    /// or `None` if rendering should be skipped (e.g., window size is 0).
    pub fn begin_frame<'a>(
        &'a mut self,
        scene: &'a mut Scene,
        camera: RenderCamera,
        assets: &'a AssetServer,
        frame_time: FrameTime,
    ) -> Option<FrameComposer<'a>> {
        let input = SceneInput::owned(scene.publish_frame(), assets, self.settings.path);
        self.begin_published_frame(input, None, camera, assets, frame_time)
    }

    /// Render a persistent view from a publication shared with other views.
    /// No scene update, animation step, or author-camera mutation occurs here.
    /// Terrain owners and their source generations are selected here. Calling
    /// the composer's render method advances terrain streaming and checks that
    /// the selected sources still exist. Dropping the composer skips this work.
    pub fn begin_view<'a>(
        &'a mut self,
        frame: &'a myth_scene::SceneFrame<'_>,
        view: &'a mut ViewInstance,
        sample: &myth_scene::CameraSample,
        assets: &'a AssetServer,
        frame_time: FrameTime,
    ) -> Option<FrameComposer<'a>> {
        let Some(camera) = self.prepare_view_camera(view, sample, frame.scene().id(), self.size)
        else {
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            myth_core::frame_timeline::mark(
                self.timeline_keys(frame.id(), view.id().as_u128(), frame_time),
                "skip",
                "ViewCameraUnavailable",
            );
            return None;
        };
        self.begin_prepared_view(frame, view, camera, assets, frame_time)
    }

    /// Extracts a view into this renderer's ordinary RenderWorld.
    ///
    /// The returned attempt borrows only the renderer and its view. The caller
    /// can release the scene publication, edit the world or its assets, then
    /// render the extracted version. Dropping the attempt abandons the view
    /// without advancing its submitted history.
    #[cfg_attr(
        not(target_arch = "wasm32"),
        doc = "On native targets, [`crate::NativeFramePipeline`] can update the world for the next frame while this view renders."
    )]
    ///
    /// Views of the same scene publication share its current skeletal pose.
    /// Each view keeps the last submitted pose of the skeletons and morph meshes it drew.
    /// High-fidelity TAA resolves with this view's jitter and last submitted color and depth.
    /// Gaussian instances retain their transforms, source generations and decoded
    /// pages. The receiving view selects its LOD, GPU budget and sort order.
    /// Successive extractions reuse unchanged material parameters and pipeline
    /// state. Each extraction selects the texture and image versions it needs.
    /// CPU-direct meshes can use skinning and morph targets with CPU-backed
    /// geometry and built-in or explicitly opted-in custom materials.
    /// Blended materials use the ordinary transparent order unless an extracted
    /// ordering provider is supplied. Transmission draws sample the receiving view's color.
    /// Material textures, the color-grading LUT and joint transforms may change after this call.
    /// The view freezes asset-backed environment maps and procedural sky textures.
    /// Attachment-backed sky and IBL inputs belong to the originating renderer's live view.
    /// Bloom, SSAO, SSSS, SSGI and SSR use captured parameters.
    /// The receiving renderer supplies the sampling phase and temporal histories.
    /// Formal terrain surfaces use this renderer's current complete cut and morph
    /// phase. Streamed attachments use resident geometry and content cells.
    /// A live view prepares cold terrain surfaces and attachments.
    /// Use [`Self::begin_view`] for the full compositor and scene-aware hooks.
    pub fn extract_view<'r>(
        &'r mut self,
        frame: &myth_scene::SceneFrame<'_>,
        view: &'r mut ViewInstance,
        sample: &myth_scene::CameraSample,
        assets: &AssetServer,
        frame_time: FrameTime,
    ) -> Result<ExtractedView<'r>> {
        self.extract_view_with_transparent_companions(frame, view, sample, assets, frame_time, &[])
    }

    /// Extracts a detached view with additional transparent mesh draws.
    /// As with ordinary draws, the companion asset generations are sealed
    /// before returning. Subsequent asset edits cannot change these draws.
    pub fn extract_view_with_transparent_companions<'r>(
        &'r mut self,
        frame: &myth_scene::SceneFrame<'_>,
        view: &'r mut ViewInstance,
        sample: &myth_scene::CameraSample,
        assets: &AssetServer,
        frame_time: FrameTime,
        companions: &[crate::TransparentCompanion],
    ) -> Result<ExtractedView<'r>> {
        ExtractedViewInputs::validate(frame.scene()).map_err(myth_core::Error::General)?;
        #[cfg(feature = "terrain")]
        let terrain = self.extract_terrain_surfaces(frame.scene(), assets)?;
        let camera = self.resolve_view_camera(view, sample, frame.id().scene_id())?;
        #[cfg(feature = "terrain")]
        let surface_rows = terrain.surface_rows();
        #[cfg(feature = "terrain")]
        let terrain = terrain
            .select(frame.scene(), assets, camera.position.into())
            .map_err(myth_core::Error::General)?;
        self.start_view::<true, _, _>(
            SceneInput::borrowed(frame, assets, self.settings.path),
            Some(view),
            camera,
            assets,
            frame_time,
            #[cfg(feature = "terrain")]
            terrain,
            |scene, items, namespace, cache, _resources| {
                let companions = items.capture_transparent_companions(assets, companions);
                let versions = ExtractedAssets::capture(
                    assets,
                    &items.render_items,
                    &[&companions],
                    scene.settings.view_textures(&scene),
                    &mut cache.material_recipes,
                    None,
                )?;
                #[cfg(feature = "terrain")]
                versions.require_resident_surfaces(
                    &items.terrain_items()[..surface_rows],
                    _resources,
                )?;
                cache.skin_poses.capture(frame);
                let settings = ExtractedViewInputs::new(
                    frame.id(),
                    scene.settings,
                    versions,
                    companions,
                )
                .with_skins(&cache.skin_poses);
                Ok((settings, namespace))
            },
        )
        .map_err(myth_core::Error::General)?
        .map(ExtractedView)
        .ok_or_else(|| myth_core::Error::General("renderer or target is unavailable".into()))
    }

    /// Captures the current window target for an owned snapshot request.
    ///
    /// A zero-size, suspended surface or one reported lost during acquisition
    /// has no token. Recover a lost surface before querying again.
    ///
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn snapshot_surface_target(&self) -> Option<SnapshotSurfaceTarget> {
        let gpu = &self.context.as_ref()?.wgpu_ctx;
        let config = gpu.config.as_ref()?;
        if gpu.surface.is_none()
            || gpu.surface_recreation_required()
            || self.size.0 == 0
            || self.size.1 == 0
            || self.size != (config.width, config.height)
        {
            return None;
        }
        Some(SnapshotSurfaceTarget {
            backend: self.backend_id,
            generation: self.target_generation,
            size: self.size,
        })
    }

    /// Prepares an owned view for the exact window target in the request.
    ///
    /// Uses the same scene features and submission policy as the
    /// headless owned snapshot API. The camera uses the validated target
    /// extent. Stale targets are rejected before preparing the view.
    /// Rendering returns a transient receipt after the call to present a
    /// successful frame. Acquisition or pre-submit failure produces no
    /// receipt and leaves the submitted history intact.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn begin_snapshot_surface_view<'r>(
        &'r mut self,
        view: &'r mut ViewInstance,
        target: SnapshotSurfaceTarget,
        packet: OwnedViewSnapshot,
    ) -> Result<ExtractedView<'r>> {
        if self.snapshot_surface_target() != Some(target) {
            return Err(myth_core::Error::General(
                "owned surface target is stale or unavailable".into(),
            ));
        }
        self.begin_snapshot_for_target(view, packet)
    }

    /// Prepares an owned view for an initialized headless renderer.
    ///
    /// Rejects an older publication than the view last submitted for the
    /// same scene on this backend. A new view or a restart of the view
    /// sequence resets the frontier and transform history. Camera projection
    /// and GPU limits are resolved on this renderer. Dropping the attempt
    /// discards its submission.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn begin_snapshot_view<'r>(
        &'r mut self,
        view: &'r mut ViewInstance,
        packet: OwnedViewSnapshot,
    ) -> Result<ExtractedView<'r>> {
        if self.headless_texture().is_none() || self.size.0 == 0 || self.size.1 == 0 {
            return Err(myth_core::Error::General(
                "owned views require an initialized headless target".into(),
            ));
        }
        self.begin_snapshot_for_target(view, packet)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn begin_snapshot_for_target<'r>(
        &'r mut self,
        view: &'r mut ViewInstance,
        packet: OwnedViewSnapshot,
    ) -> Result<ExtractedView<'r>> {
        #[cfg(feature = "terrain")]
        self.validate_resident_surfaces(&packet)?;
        let id = packet.frame_id();
        if view.backend_matches(self.backend_id)
            && view.last_submitted_scene_frame().is_some_and(|submitted| {
                submitted.scene_id() == id.scene_id() && submitted.publication() > id.publication()
            })
        {
            return Err(myth_core::Error::General(
                "owned view publication is older than the last submission".into(),
            ));
        }
        let camera = self.resolve_view_camera(view, &packet.sample, id.scene_id())?;
        #[cfg(feature = "debug_view")]
        let camera = camera_with_debug_view_override(camera, self.debug_view_mode_override);
        let view_key = view.id().as_u128();
        let committed_scene = view.committed_scene();
        let reset_history = view.last_submitted_scene_frame().is_none();
        let attempt = crate::graph::composer::ViewAttempt(Some(view));
        let frame_time = packet.frame_time;
        #[cfg(feature = "frame_timeline")]
        let trace = self.timeline_keys(id, view_key, frame_time);
        let state = self.context.as_mut().expect("validated snapshot target");
        state.graph_storage.clear();
        state.settle_view_rebinds();
        state.activate_view(view_key);
        state.bind_view_domain(&packet.namespace, id.scene_id(), committed_scene);
        if reset_history {
            state.render_frame.extracted_scene.reset_owned_history();
        }
        #[cfg(feature = "terrain")]
        let camera = state
            .terrain_runtime
            .camera_for_origin(camera, packet.inputs.origin_token());
        let mut camera = camera_for_render_path(camera, state.wgpu_ctx.render_path);
        state
            .rdg_diagnostics
            .start_renderer_attempt(frame_time.frame_count);
        #[cfg(feature = "frame_timeline")]
        state.rdg_diagnostics.attach_timeline(trace);
        #[cfg(feature = "rdg_bench_support")]
        state
            .rdg_gpu_timings
            .poll(&state.wgpu_ctx.device, frame_time.frame_count);
        state.begin_graph(self.settings.gpu_driven, frame_time);
        state.set_view_msaa(&camera);
        let frame_attempt = RdgRendererAttemptGuard::new(&state.rdg_diagnostics);
        frame_attempt.enter_phase(RdgFramePhase::Extract);
        state.resource_manager.next_frame();
        let live_skeletons = state
            .view_extraction_cache
            .skin_poses
            .install_frozen(id, packet.skins);
        let size = state.wgpu_ctx.size();
        state.render_frame.install_owned_inputs(
            packet.scene,
            &camera,
            frame_time,
            max_extracted_light_count(&state.wgpu_ctx.device),
            self.settings.clustered_shading,
            (self.settings.gpu_driven != GpuDrivenMode::Off).then_some(packet.inputs.assets()),
        );
        // Keep the residency lease in the composer through submission or cancellation.
        let inputs = packet.inputs;
        #[cfg(feature = "terrain")]
        if let Some(terrain) = &inputs.terrain {
            state
                .render_frame
                .extracted_scene
                .append_ready_terrain(terrain.frames());
        }
        state.render_frame.render_state.update(
            id.scene_id(),
            &camera,
            frame_time,
            state.resource_manager.frame_index(),
            size,
        );
        if state.render_frame.render_state.temporal_serial() == 1 {
            camera.camera_cut = 1;
        }
        state
            .rdg_diagnostics
            .record_render_world(render_world_snapshot(
                packet.hierarchy,
                packet.mutation_journal_bytes,
                state.render_frame.last_render_world_sync_stats(),
            ));
        #[cfg(feature = "rdg_bench_support")]
        state
            .rdg_diagnostics
            .record_deferred_extract_elapsed(packet.extract_elapsed_ns);
        frame_attempt.hand_off();
        let Ok(composer) = self.compose_view(
            attempt,
            camera,
            frame_time,
            #[cfg(feature = "terrain")]
            None,
            |_, namespace, cache, _| {
                Ok::<_, std::convert::Infallible>((
                    inputs
                        .with_owned_skeleton_membership(live_skeletons)
                        .with_skins(&cache.skin_poses),
                    namespace,
                ))
            },
        );
        Ok(ExtractedView(composer))
    }

    /// Extract all requested views of one publication before
    /// building the first render graph. Input and submission order may differ.
    /// The returned batch exclusively owns access to this renderer and its
    /// view attempts until it is submitted or abandoned. The scene and asset
    /// server can be updated immediately after this call.
    ///
    /// Accepts the same scene and camera features as [`Self::extract_view`].
    /// If any extraction fails, no view submits or advances its history.
    pub fn extract_views<'r, 'v, 'camera>(
        &'r mut self,
        frame: &myth_scene::SceneFrame<'_>,
        views: impl IntoIterator<Item = (&'v mut ViewInstance, &'camera myth_scene::CameraSample)>,
        assets: &AssetServer,
        frame_time: FrameTime,
    ) -> Result<ExtractedViews<'r, 'v>> {
        ExtractedViewInputs::validate(frame.scene()).map_err(myth_core::Error::General)?;
        #[cfg(feature = "terrain")]
        let terrain = self.extract_terrain_surfaces(frame.scene(), assets)?;
        if self.size.0 == 0 || self.size.1 == 0 {
            return Err(myth_core::Error::General(
                "renderer or target is unavailable".into(),
            ));
        }
        let state = self
            .context
            .as_mut()
            .ok_or_else(|| myth_core::Error::General("renderer or target is unavailable".into()))?;
        state.settle_view_rebinds();
        state.graph_storage.clear();
        let views = views.into_iter();
        let mut batch = ExtractedViews {
            renderer: self,
            views: Vec::with_capacity(views.size_hint().0),
            next: 0,
            hierarchy: frame.scene().last_transform_update_stats(),
            mutation_journal_bytes: frame
                .scene()
                .render_mutation_journal_stats()
                .estimated_retained_bytes,
            frame_time,
        };
        let renderer = &mut *batch.renderer;
        let mut batch_assets = ExtractedAssetBatch::default();
        let settings = ScenePassSettings::capture(frame.scene(), assets, renderer.settings.path);
        for (view, sample) in views {
            #[cfg(feature = "rdg_bench_support")]
            let started = web_time::Instant::now();
            let camera = renderer.resolve_view_camera(view, sample, frame.id().scene_id())?;
            let key = view.id().as_u128();
            let committed_scene = view.committed_scene();
            let attempt = crate::graph::composer::ViewAttempt(Some(view));
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            let trace = renderer.timeline_keys(frame.id(), key, frame_time);
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            myth_core::frame_timeline::mark(trace, "begin", "ExtractView");
            let state = renderer.context.as_mut().expect("checked renderer above");
            state.activate_view(key);
            state.bind_view_domain(assets, frame.id().scene_id(), committed_scene);
            #[cfg(feature = "debug_view")]
            let camera = camera_with_debug_view_override(camera, renderer.debug_view_mode_override);
            #[cfg(feature = "terrain")]
            let camera = state
                .terrain_runtime
                .camera_for_origin(camera, frame.scene().origin_token());
            let camera = camera_for_render_path(camera, state.wgpu_ctx.render_path);
            // Independent views consume the already selected scene and surface resources.
            // The normal RenderWorld still resolves all meshes, lights, shadow
            // views and material generations for this camera.
            let config = RenderFrameFeatureConfig {
                clustered_shading: renderer.settings.clustered_shading,
                gpu_driven: renderer.settings.gpu_driven,
                render_path: state.wgpu_ctx.render_path,
                msaa_samples: camera.aa_mode.msaa_sample_count(),
            };
            state.render_frame.extract_world_inputs(
                frame.scene(),
                &frame.mutations(),
                &camera,
                assets,
                frame_time,
                max_extracted_light_count(&state.wgpu_ctx.device),
                config,
            );
            #[cfg(feature = "terrain")]
            if let Some(terrain) = terrain
                .clone()
                .select(frame.scene(), assets, camera.position.into())
                .map_err(myth_core::Error::General)?
            {
                state.render_frame.extracted_scene.append_terrain(terrain);
            }
            let inputs = ExtractedAssets::capture(
                assets,
                &state.render_frame.extracted_scene.render_items,
                &[],
                settings.view_textures(frame.scene()),
                &mut state.view_extraction_cache.material_recipes,
                Some(&mut batch_assets),
            )
            .and_then(|versions| {
                #[cfg(feature = "terrain")]
                versions.require_resident_surfaces(
                    &state.render_frame.extracted_scene.terrain_items()[..terrain.surface_rows()],
                    &state.resource_manager,
                )?;
                state.view_extraction_cache.skin_poses.capture(frame);
                Ok::<_, String>(ExtractedViewInputs::new(
                    frame.id(),
                    settings.clone(),
                    versions,
                    Vec::new(),
                ))
            });
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            myth_core::frame_timeline::mark(trace, "end", "ExtractView");
            batch.views.push(PendingView {
                view: attempt,
                camera,
                inputs: Some(inputs.map_err(myth_core::Error::General)?),
                #[cfg(feature = "rdg_bench_support")]
                extract_elapsed_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
            });
        }
        Ok(batch)
    }

    fn resolve_view_camera(
        &self,
        view: &mut ViewInstance,
        sample: &myth_scene::CameraSample,
        scene_id: u32,
    ) -> Result<RenderCamera> {
        view.bind_backend(self.backend_id);
        view.prepare(sample, scene_id, self.size.0, self.size.1)
            .ok_or_else(|| myth_core::Error::General("view camera is unavailable".into()))
    }

    /// Resolve a view camera before applying a presentation-specific clip-space
    /// transform. The returned token identifies this exact preparation and
    /// target generation; it does not commit history. Re-preparing the same
    /// view supersedes previous tokens, even for the same scene and camera.
    pub fn prepare_view_camera(
        &self,
        view: &mut ViewInstance,
        sample: &myth_scene::CameraSample,
        scene_id: u32,
        size: (u32, u32),
    ) -> Option<PreparedViewCamera> {
        view.prepare_for_backend(
            sample,
            scene_id,
            size,
            self.backend_id,
            self.target_generation,
        )
    }

    /// Advanced form for an already prepared view camera, e.g. a center-panel
    /// clip-space mapping. Rejects superseded, abandoned, or target/backend-
    /// invalidated preparations without committing history. Rejection of an
    /// older token preserves any newer pending preparation on the same view.
    pub fn begin_prepared_view<'a>(
        &'a mut self,
        frame: &'a myth_scene::SceneFrame<'_>,
        view: &'a mut ViewInstance,
        camera: PreparedViewCamera,
        assets: &'a AssetServer,
        frame_time: FrameTime,
    ) -> Option<FrameComposer<'a>> {
        let Some(camera) = view.accept_prepared(
            camera,
            frame.scene().id(),
            self.backend_id,
            self.target_generation,
        ) else {
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            myth_core::frame_timeline::mark(
                self.timeline_keys(frame.id(), view.id().as_u128(), frame_time),
                "skip",
                "PreparedViewRejected",
            );
            return None;
        };
        self.begin_published_frame(
            SceneInput::borrowed(frame, assets, self.settings.path),
            Some(view),
            camera,
            assets,
            frame_time,
        )
    }

    /// Whether a retained output descriptor still identifies this backend's
    /// current image. Resizing or rendering another view invalidates old tokens.
    #[must_use]
    pub fn is_output_current(&self, output: ViewOutput) -> bool {
        output.kind == crate::view::ViewOutputKind::RetainedTexture
            && self
                .submitted_output
                .is_some_and(|current| current.same_frame(output))
            && output.target_generation == self.target_generation
    }

    /// Single-view convenience form which retains its publication through
    /// composition. Use `begin_view` to share one publication across views.
    pub fn begin_view_frame<'a>(
        &'a mut self,
        scene: &'a mut Scene,
        view: &'a mut ViewInstance,
        sample: &myth_scene::CameraSample,
        assets: &'a AssetServer,
        frame_time: FrameTime,
    ) -> Option<FrameComposer<'a>> {
        self.begin_owned_view(scene.publish_frame(), view, sample, assets, frame_time)
    }

    /// Transfers a publication into a single view's composition. This lets a
    /// caller sample the already-published scene before returning its composer,
    /// without flushing the scene again or borrowing a local publication guard.
    pub fn begin_owned_view<'a>(
        &'a mut self,
        frame: myth_scene::SceneFrame<'a>,
        view: &'a mut ViewInstance,
        sample: &myth_scene::CameraSample,
        assets: &'a AssetServer,
        frame_time: FrameTime,
    ) -> Option<FrameComposer<'a>> {
        let Ok(camera) = self.resolve_view_camera(view, sample, frame.id().scene_id()) else {
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            myth_core::frame_timeline::mark(
                self.timeline_keys(frame.id(), view.id().as_u128(), frame_time),
                "skip",
                "ViewCameraUnavailable",
            );
            return None;
        };
        self.begin_published_frame(
            SceneInput::owned(frame, assets, self.settings.path),
            Some(view),
            camera,
            assets,
            frame_time,
        )
    }

    #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
    fn timeline_keys(
        &self,
        frame: myth_scene::SceneFrameId,
        view: u128,
        time: FrameTime,
    ) -> myth_core::frame_timeline::FrameKeys {
        myth_core::frame_timeline::FrameKeys {
            tick: Some(time.frame_count),
            renderer: Some(self.backend_id),
            scene: Some(frame.scene_id()),
            publication: Some(frame.publication()),
            view: Some(view),
            target_generation: Some(self.target_generation),
            attempt: None,
        }
    }

    #[allow(clippy::large_types_passed_by_value)] // Own the adjustable snapshot through frame composition.
    fn begin_published_frame<'a>(
        &'a mut self,
        scene: SceneInput<'a>,
        view_instance: Option<&'a mut ViewInstance>,
        camera: RenderCamera,
        assets: &'a AssetServer,
        frame_time: FrameTime,
    ) -> Option<FrameComposer<'a>> {
        let Ok(attempt) = self.start_view::<false, _, _>(
            scene,
            view_instance,
            camera,
            assets,
            frame_time,
            #[cfg(feature = "terrain")]
            None,
            |scene, _, _, _, _| Ok::<_, std::convert::Infallible>((scene, assets)),
        );
        attempt
    }

    #[allow(clippy::large_types_passed_by_value)]
    fn start_view<'r, 'scene, const INDEPENDENT: bool, S: ComposerScene, E>(
        &'r mut self,
        mut scene: SceneInput<'scene>,
        view_instance: Option<&'r mut ViewInstance>,
        camera: RenderCamera,
        assets: &AssetServer,
        frame_time: FrameTime,
        #[cfg(feature = "terrain")] terrain: Option<crate::terrain::TerrainFrameSnapshot>,
        finish_extract: impl FnOnce(
            SceneInput<'scene>,
            &crate::graph::extracted::ExtractedScene,
            &'r AssetServer,
            &'r mut ViewExtractionCache,
            &ResourceManager,
        ) -> std::result::Result<(S, &'r AssetServer), E>,
    ) -> std::result::Result<Option<FrameComposer<'r, S>>, E> {
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        let view_key = view_instance.as_ref().map_or(0, |view| view.id().as_u128());
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        let trace_keys = self.timeline_keys(scene.frame_id(), view_key, frame_time);
        // Own cancellation before any fallible target/backend preparation.
        // The guard moves into the composer only after construction succeeds.
        let view_attempt = crate::graph::composer::ViewAttempt(view_instance);
        if self.size.0 == 0 || self.size.1 == 0 {
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            myth_core::frame_timeline::mark(trace_keys, "skip", "ZeroSize");
            return Ok(None);
        }

        #[cfg(feature = "debug_view")]
        let camera = camera_with_debug_view_override(camera, self.debug_view_mode_override);
        let Some(state) = self.context.as_mut() else {
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            myth_core::frame_timeline::mark(trace_keys, "skip", "NoContext");
            return Ok(None);
        };
        #[cfg(feature = "terrain")]
        let camera = state
            .terrain_runtime
            .camera_for_origin(camera, scene.origin_token());
        let mut camera = camera_for_render_path(camera, state.wgpu_ctx.render_path);
        #[cfg(feature = "rdg_bench_support")]
        state
            .rdg_gpu_timings
            .poll(&state.wgpu_ctx.device, frame_time.frame_count);

        // ── Frame Arena Lifecycle ───────────────────────────────────────
        // Invalidate every raw NodeSlot before resetting the arena that owns
        // its pointee. This also makes an abandoned Composer or a later surface
        // acquisition failure leave an empty, safe graph inspection state.
        state
            .rdg_diagnostics
            .start_renderer_attempt(frame_time.frame_count);
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        state.rdg_diagnostics.attach_timeline(trace_keys);
        // Invalidate every arena node before GPU Scene maintenance can clear
        // or shrink slices borrowed by the previous graph's pass payloads.
        state.graph_storage.clear();
        // Preserve per-view CPU history by moving retained caches, never
        // cloning scene tables. The common one-view path does not allocate a
        // map entry or scan objects for this switch.
        #[cfg(any(not(feature = "frame_timeline"), target_arch = "wasm32"))]
        let view_key = view_attempt
            .0
            .as_ref()
            .map_or(0, |view| view.id().as_u128());
        state.settle_view_rebinds();
        state.activate_view(view_key);
        // The live composer keeps its existing per-(scene, camera) temporal cache.
        // An independently extracted attempt can be abandoned after its scene has advanced.
        let committed_scene = if INDEPENDENT {
            view_attempt
                .0
                .as_deref()
                .and_then(ViewInstance::committed_scene)
        } else {
            None
        };
        state.bind_view_domain(assets, scene.id(), committed_scene);
        state.begin_graph(self.settings.gpu_driven, frame_time);
        state.set_view_msaa(&camera);
        let frame_attempt = RdgRendererAttemptGuard::new(&state.rdg_diagnostics);

        // ── Phase 1: Extract a CPU-only frame snapshot ─────────────────

        frame_attempt.enter_phase(RdgFramePhase::Extract);

        let surface_size = state.wgpu_ctx.size();
        let max_extracted_lights = max_extracted_light_count(&state.wgpu_ctx.device);
        let feature_config = RenderFrameFeatureConfig {
            clustered_shading: self.settings.clustered_shading,
            gpu_driven: self.settings.gpu_driven,
            render_path: state.wgpu_ctx.render_path,
            msaa_samples: state.wgpu_ctx.msaa_samples,
        };
        if !INDEPENDENT {
            scene.freeze_environment_textures(
                assets,
                &mut state.view_extraction_cache.environment_textures,
            );
        }
        #[cfg(feature = "terrain")]
        let terrain_input = (!INDEPENDENT).then(|| {
            crate::terrain::TerrainViewInput::capture(
                &scene,
                assets,
                &camera,
                surface_size.1,
                &self.terrain_config,
            )
        });
        state.render_frame.extract_published(
            &mut state.resource_manager,
            &scene,
            &scene.mutations(),
            &camera,
            assets,
            frame_time,
            surface_size,
            max_extracted_lights,
            feature_config,
        );
        #[cfg(feature = "terrain")]
        if let Some(terrain) = terrain {
            state.render_frame.extracted_scene.append_terrain(terrain);
        }
        // New/retired namespace or view caches have no committed frame. Keep
        // the cut asserted through failed attempts, regardless of camera age.
        if state.render_frame.render_state.temporal_serial() == 1 {
            camera.camera_cut = 1;
        }
        let render_world_stats = state.render_frame.last_render_world_sync_stats();
        #[cfg(feature = "rdg_bench_support")]
        state
            .rdg_diagnostics
            .record_extract_preparation(render_world_stats.preparation);
        state
            .rdg_diagnostics
            .record_render_world(render_world_snapshot(
                scene.last_transform_update_stats(),
                scene
                    .render_mutation_journal_stats()
                    .estimated_retained_bytes,
                render_world_stats,
            ));

        frame_attempt.hand_off();
        self.compose_view(
            view_attempt,
            camera,
            frame_time,
            #[cfg(feature = "terrain")]
            terrain_input,
            |items, namespace, cache, resources| {
                finish_extract(scene, items, namespace, cache, resources)
            },
        )
        .map(Some)
    }

    fn compose_view<'r, S: ComposerScene, E>(
        &'r mut self,
        view_attempt: crate::graph::composer::ViewAttempt<'r>,
        camera: RenderCamera,
        frame_time: FrameTime,
        #[cfg(feature = "terrain")] terrain_input: Option<crate::terrain::TerrainViewInput>,
        inputs: impl FnOnce(
            &crate::graph::extracted::ExtractedScene,
            &'r AssetServer,
            &'r mut ViewExtractionCache,
            &ResourceManager,
        ) -> std::result::Result<(S, &'r AssetServer), E>,
    ) -> std::result::Result<FrameComposer<'r, S>, E> {
        let state = self
            .context
            .as_mut()
            .expect("extracted view has a renderer");
        let frame_attempt = RdgRendererAttemptGuard::new(&state.rdg_diagnostics);
        frame_attempt.enter_phase(RdgFramePhase::Maintenance);

        let clustered_lighting_enabled = state
            .render_frame
            .extracted_scene
            .scene_variants
            .contains(SceneFeatures::USE_CLUSTERED_SHADING);

        // ── Phase 2: Cross-frame feature maintenance ───────────────────
        //
        // No Feature performs physical preparation here. Composer snapshots
        // drive live-node prepare after DPE; this block only advances cache
        // maintenance.
        {
            let environment_cache_frame = state.resource_manager.frame_index();
            let retired_environment_scenes = state
                .environment_cache
                .maintain(&mut state.history_registry, environment_cache_frame);
            for retired_scene_id in retired_environment_scenes {
                state
                    .resource_manager
                    .remove_scene_global_states(retired_scene_id);
            }
            state
                .atmosphere_pass
                .maintain(&mut state.history_registry, environment_cache_frame);
        }

        let (mut scene, assets) = inputs(
            &state.render_frame.extracted_scene,
            state
                .render_frame
                .asset_namespace
                .as_ref()
                .expect("view has an asset namespace"),
            &mut state.view_extraction_cache,
            &state.resource_manager,
        )?;
        state.render_frame.pass_settings = scene
            .take_pass_settings()
            .for_view(state.wgpu_ctx.render_path, state.wgpu_ctx.msaa_samples);
        let world = &state.render_frame.extracted_scene;
        let published_mip = if world.envvironment.has_env_map()
            || matches!(world.background, BackgroundMode::Procedural(_))
        {
            state.environment_cache
                .published_pmrem_mip_level_count_for_assets(scene.id(), assets, &state.history_registry)
                .map(|count| count.saturating_sub(1) as f32)
        } else {
            None
        };
        RenderFrame::prepare_environment(
            &mut state.render_frame.extracted_scene,
            &mut state.resource_manager,
            scene.frame_assets(assets),
            published_mip,
        );
        state
            .render_frame
            .extracted_scene
            .set_post_process_variants(&state.render_frame.pass_settings);
        frame_attempt.enter_phase(RdgFramePhase::AwaitingRender);
        let ctx = ComposerContext {
            wgpu_ctx: &mut state.wgpu_ctx,
            frame_readback: &mut state.frame_readback,
            resource_manager: &mut state.resource_manager,
            #[cfg(feature = "terrain")]
            terrain: crate::terrain::TerrainView {
                demand: terrain_input,
                publication: scene.frame_id(),
                origin_epoch: state.render_frame.pass_settings.origin_epoch,
                config: &self.terrain_config,
                runtime: &mut state.terrain_runtime,
            },
            pipeline_cache: &mut state.pipeline_cache,
            shader_manager: &mut state.shader_manager,

            extracted_scene: &mut state.render_frame.extracted_scene,
            pass_settings: &state.render_frame.pass_settings,
            render_state: &state.render_frame.render_state,
            view_poses: &mut state.render_frame.view_poses,
            show_helpers: view_attempt
                .0
                .as_ref()
                .map_or(self.legacy_show_helpers, |view| view.show_helpers),
            view_instance: view_attempt,
            target_generation: self.target_generation,
            submitted_output: &mut self.submitted_output,
            renderer_settings: &self.settings,
            clustered_lighting_enabled,

            global_bind_group_cache: &mut state.global_bind_group_cache,

            render_lists: &mut state.render_lists,

            // blackboard: &mut state.blackboard,
            scene,
            camera,
            assets,
            frame_time,

            graph_storage: &mut state.graph_storage,
            rdg_diagnostics: &state.rdg_diagnostics,
            #[cfg(feature = "rdg_bench_support")]
            rdg_gpu_timings: &mut state.rdg_gpu_timings,
            transient_pool: &mut state.transient_pool,
            history_registry: &mut state.history_registry,
            persistent_buffer_registry: &mut state.persistent_buffer_registry,
            gpu_scene: &mut state.gpu_scene,
            gpu_scene_cull: &mut state.gpu_scene_cull,
            gpu_scene_render: &mut state.gpu_scene_render,
            gpu_driven_policy: &mut state.gpu_driven_policy,
            // sampler_registry: &mut state.sampler_registry,
            frame_arena: &state.frame_arena,
            fxaa_pass: &mut state.fxaa_pass,
            outline_pass: &mut state.outline_pass,
            outline_mask_pass: &mut state.outline_mask_pass,
            outline_scene_depth_pass: &mut state.outline_scene_depth_pass,
            taa_pass: &mut state.taa_pass,
            cas_pass: &mut state.cas_pass,
            tone_map_pass: &mut state.tone_map_pass,
            present_pass: &mut state.present_pass,
            frame_capture_present_pass: &mut state.frame_capture_present_pass,
            bloom_pass: &mut state.bloom_pass,
            ssao_pass: &mut state.ssao_pass,
            hiz_pass: &mut state.hiz_pass,
            ssgi_pass: &mut state.ssgi_pass,
            ssr_pass: &mut state.ssr_pass,

            prepass: &mut state.prepass,
            post_taa_depth_prepass: &mut state.post_taa_depth_prepass,
            opaque_pass: &mut state.opaque_pass,
            skybox_pass: &mut state.skybox_pass,
            transparent_pass: &mut state.transparent_pass,
            transmission_copy_pass: &mut state.transmission_copy_pass,
            simple_forward_pass: &mut state.simple_forward_pass,
            world_marker_base_pass: &mut state.world_marker_base_pass,
            world_marker_overlay_pass: &mut state.world_marker_overlay_pass,
            helper_pass: &mut state.helper_pass,
            helper_mesh_pass: &mut state.helper_mesh_pass,
            ssss_pass: &mut state.ssss_pass,
            msaa_sync_pass: &mut state.msaa_sync_pass,

            shadow_pass: &mut state.shadow_pass,
            environment_cache: &mut state.environment_cache,
            equirect_to_cube_pass: &mut state.equirect_to_cube_pass,
            ibl_pass: &mut state.ibl_pass,
            atmosphere_pass: &mut state.atmosphere_pass,
            clustered_lighting_pass: &mut state.clustered_lighting_pass,
            mipmap_pass: &mut state.mipmap_pass,

            #[cfg(feature = "3dgs")]
            gaussian_splatting_pass: &mut state.gaussian_splatting_pass,
            #[cfg(feature = "3dgs")]
            gaussian_shadow_raster_pass: &mut state.gaussian_shadow_raster_pass,

            #[cfg(feature = "debug_view")]
            debug_view_pass: &mut state.debug_view_pass,
        };

        // Return FrameComposer, defer Surface acquisition to render() call
        let composer = FrameComposer::new(ctx, self.size);
        frame_attempt.hand_off();
        Ok(composer)
    }

    /// Performs periodic resource cleanup.
    ///
    /// Should be called after each frame to release unused GPU resources.
    /// Uses internal heuristics to avoid expensive cleanup every frame.
    pub fn maybe_prune(&mut self) {
        if let Some(state) = &mut self.context {
            state.settle_view_rebinds();
            state.render_frame.maybe_prune(&mut state.resource_manager);
            // Evict stale bind groups that haven't been touched recently.
            state.global_bind_group_cache.garbage_collect();

            // Feature maps own logical history-domain liveness; retiring one
            // atomically removes its set and both physical banks. RenderState
            // is touched for every active camera, so with the same TTL it can
            // never expire while an associated feature history remains live.
            let current_frame = state.resource_manager.frame_index();
            state.dormant_views.retain(|_, cached| {
                if current_frame.saturating_sub(cached.last_used_frame) > TEMPORAL_DOMAIN_TTL_FRAMES
                {
                    cached
                        .gpu_scene
                        .reset_residency(&mut state.persistent_buffer_registry);
                    false
                } else {
                    true
                }
            });
            let taa_domains = state.taa_pass.garbage_collect(
                &mut state.history_registry,
                current_frame,
                TEMPORAL_DOMAIN_TTL_FRAMES,
            );
            let ssr_domains = state.ssr_pass.garbage_collect(
                &mut state.history_registry,
                current_frame,
                TEMPORAL_DOMAIN_TTL_FRAMES,
            );
            let ssgi_domains = state.ssgi_pass.garbage_collect(
                &mut state.history_registry,
                current_frame,
                TEMPORAL_DOMAIN_TTL_FRAMES,
            );
            let view_domains = state
                .render_frame
                .render_state
                .garbage_collect_temporal_views(current_frame, TEMPORAL_DOMAIN_TTL_FRAMES);

            if taa_domains + ssr_domains + ssgi_domains + view_domains > 0 {
                log::debug!(
                    "Temporal GC: retired {taa_domains} TAA, {ssr_domains} SSR, {ssgi_domains} SSGI, and {view_domains} previous-view domains"
                );
            }
        }
    }

    // === Runtime Settings API ===

    /// Returns the current [`RenderPath`].
    #[inline]
    pub fn render_path(&self) -> &RenderPath {
        &self.settings.path
    }

    /// Returns a reference to the current runtime renderer settings.
    #[inline]
    pub fn settings(&self) -> &RendererSettings {
        &self.settings
    }

    /// Returns the last submitted Gaussian source-residency snapshot.
    ///
    /// `None` means the renderer has not been initialized. Before the first
    /// submitted frame, an initialized renderer returns the all-zero snapshot.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn gaussian_residency_stats(&self) -> Option<GaussianResidencyStats> {
        self.context
            .as_ref()
            .map(|state| state.gaussian_splatting_pass.residency_stats())
    }

    /// Returns the Gaussian workset snapshot for the last submitted view.
    ///
    /// The counters are pre-cull unless [`GaussianWorksetStats::visible_splats`]
    /// explicitly contains an asynchronous GPU sample. `None` means the
    /// renderer has not been initialized.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn gaussian_workset_stats(&self) -> Option<GaussianWorksetStats> {
        self.context
            .as_ref()
            .map(|state| state.gaussian_splatting_pass.workset_stats())
    }

    /// Returns native Gaussian shadow-projection cache telemetry for the last
    /// submitted frame. `None` means the renderer is not initialized.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn gaussian_shadow_projection_cache_stats(
        &self,
    ) -> Option<GaussianShadowProjectionCacheStats> {
        self.context.as_ref().map(|state| {
            state
                .gaussian_splatting_pass
                .shadow_projection_cache_stats()
        })
    }

    /// Enables or disables persistent native Gaussian shadow projections.
    ///
    /// The cache is disabled by default. Enabling it is an explicit
    /// performance opt-in; the next eligible frame starts cold. Disabling it
    /// retires every owned persistent buffer immediately through the render
    /// graph registry, while the following frame drops any attempt-scoped
    /// references retained by the previous graph.
    #[cfg(feature = "3dgs")]
    pub fn set_gaussian_shadow_projection_cache_enabled(&mut self, enabled: bool) {
        self.gaussian_shadow_projection_cache_enabled = enabled;
        if let Some(state) = self.context.as_mut() {
            state
                .gaussian_splatting_pass
                .set_shadow_projection_cache_enabled(
                    &mut state.persistent_buffer_registry,
                    enabled,
                );
        }
    }

    /// Returns the configured native Gaussian shadow-projection cache state.
    ///
    /// This is available before GPU initialization and therefore reports the
    /// same value that the next initialized Gaussian feature will receive.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub const fn gaussian_shadow_projection_cache_enabled(&self) -> bool {
        self.gaussian_shadow_projection_cache_enabled
    }

    /// Requests one readback of the next submitted native Gaussian shadow
    /// atlas pair. At most one request may be active at a time.
    ///
    /// The copy is appended after the final Gaussian 2D/cube raster aliases
    /// and therefore includes mesh and Gaussian casters. The facility
    /// creates no staging GPU allocation and leaves shadow textures without
    /// `COPY_SRC` while no request is active. A submitted frame with no
    /// Gaussian shadow views leaves the request pending for the next
    /// qualifying frame.
    #[cfg(all(
        feature = "3dgs",
        feature = "rdg_bench_support",
        not(target_arch = "wasm32")
    ))]
    pub fn request_gaussian_shadow_atlas_readback(
        &mut self,
    ) -> std::result::Result<GaussianShadowAtlasReadbackRequestId, GaussianShadowAtlasReadbackError>
    {
        let state = self
            .context
            .as_mut()
            .ok_or(GaussianShadowAtlasReadbackError::NotInitialized)?;
        let _ = state.wgpu_ctx.device.poll(wgpu::PollType::Poll);
        state.gaussian_shadow_raster_pass.request_atlas_readback()
    }

    /// Polls and consumes an on-demand Gaussian shadow-atlas readback without
    /// blocking. Call [`Self::poll_device`] while waiting for GPU mapping.
    #[cfg(all(
        feature = "3dgs",
        feature = "rdg_bench_support",
        not(target_arch = "wasm32")
    ))]
    pub fn try_take_gaussian_shadow_atlas_readback(
        &mut self,
        request: GaussianShadowAtlasReadbackRequestId,
    ) -> std::result::Result<Option<GaussianShadowAtlasReadback>, GaussianShadowAtlasReadbackError>
    {
        let state = self
            .context
            .as_mut()
            .ok_or(GaussianShadowAtlasReadbackError::NotInitialized)?;
        let _ = state.wgpu_ctx.device.poll(wgpu::PollType::Poll);
        state
            .gaussian_shadow_raster_pass
            .try_take_atlas_readback(request)
    }

    /// Returns the maximum legal active splats in one Gaussian view workset.
    ///
    /// This is a policy-independent capability of the current logical device
    /// and the renderer's portable sort ABI. It is not clamped by
    /// [`crate::settings::GaussianWorksetPolicy::max_active_splats`] and does
    /// not depend on a scene or submitted frame. The value remains stable for
    /// the lifetime of the initialized device; zero means that no non-empty
    /// workset is legal. Returns `None` before renderer initialization.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn gaussian_workset_device_capacity_splats(&self) -> Option<u32> {
        self.context.as_ref().map(|state| {
            GaussianSplattingFeature::workset_device_capacity_splats(&state.wgpu_ctx.device)
        })
    }

    /// Returns normalized streaming presentation state for the last submitted
    /// Gaussian view.
    ///
    /// The normalized snapshot covers MGS and Streamed SOG. Publication is
    /// transactional with successful queue submission; abandoned graph
    /// attempts do not replace it. A Region's `first_draw_submitted_frame`
    /// therefore records a queue-submission boundary, not completion of GPU
    /// execution and not proof that visible pixels reached the display.
    /// `None` means the renderer has not been initialized.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn gaussian_streaming_presentation_stats(
        &self,
    ) -> Option<GaussianStreamingPresentationStats> {
        self.context
            .as_ref()
            .map(|state| state.gaussian_splatting_pass.presentation_stats())
    }

    /// Returns low-cardinality radial coverage for the last successfully
    /// submitted Gaussian view. Querying this snapshot never expands public
    /// per-Region telemetry and never performs a GPU readback.
    #[cfg(feature = "3dgs")]
    #[must_use]
    pub fn gaussian_radial_view_coverage_stats(&self) -> Option<GaussianRadialViewCoverageStats> {
        self.context
            .as_ref()
            .map(|state| state.gaussian_splatting_pass.radial_view_coverage_stats())
    }

    /// Queues an asynchronous visual pick against a subsequent submitted view.
    ///
    /// `physical_pixel` uses the renderer target's top-left origin. The first
    /// provider is the Gaussian runtime; the API remains scene-generic so mesh
    /// and application providers can join the same contract later.
    #[cfg(feature = "3dgs")]
    pub fn request_visual_pick(
        &self,
        physical_pixel: glam::UVec2,
        options: VisualPickOptions,
    ) -> std::result::Result<VisualPickRequestId, VisualPickError> {
        if !self.settings.path.supports_post_processing() {
            return Err(VisualPickError::RendererUnavailable);
        }
        let state = self
            .context
            .as_ref()
            .ok_or(VisualPickError::RendererUnavailable)?;
        state.gaussian_splatting_pass.request_visual_pick(
            &state.wgpu_ctx.device,
            physical_pixel,
            glam::UVec2::new(self.size.0, self.size.1),
            options,
        )
    }

    /// Polls a visual-pick request without blocking GPU progress.
    ///
    /// A ready result is consumed. Late results are validated against the
    /// current scene node and exact Gaussian asset allocation before release.
    #[cfg(feature = "3dgs")]
    pub fn try_resolve_visual_pick(
        &self,
        request: VisualPickRequestId,
        scene: &Scene,
        assets: &AssetServer,
    ) -> std::result::Result<VisualPickStatus, VisualPickError> {
        let state = self
            .context
            .as_ref()
            .ok_or(VisualPickError::RendererUnavailable)?;
        state
            .gaussian_splatting_pass
            .try_resolve_visual_pick(request, scene, assets)
    }

    /// Cancels one queued, in-flight, or completed visual-pick request.
    ///
    /// Callers that abandon a request should cancel it so the bounded request
    /// queue cannot be occupied by an unconsumed result.
    #[cfg(feature = "3dgs")]
    pub fn cancel_visual_pick(
        &self,
        request: VisualPickRequestId,
    ) -> std::result::Result<(), VisualPickError> {
        let state = self
            .context
            .as_ref()
            .ok_or(VisualPickError::RendererUnavailable)?;
        state.gaussian_splatting_pass.cancel_visual_pick(request)
    }

    /// Invalidates every visual-pick request without allocating picker GPU state.
    ///
    /// Frontends use this at scene-continuity boundaries such as suspension.
    #[cfg(feature = "3dgs")]
    pub fn invalidate_visual_picks(&self) {
        if let Some(state) = &self.context {
            state.gaussian_splatting_pass.invalidate_visual_picks();
        }
    }

    /// Returns the latest asynchronously completed post-cull Gaussian sample.
    ///
    /// Sampling is opt-in through
    /// [`crate::settings::GaussianWorksetPolicy::visible_stats_sample_interval`].
    /// The returned snapshot retains the submitted frame identity of the GPU
    /// result and may lag the current frame; no call blocks for completion.
    #[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
    #[must_use]
    pub fn gaussian_visible_workset_stats(&self) -> Option<GaussianWorksetStats> {
        self.context
            .as_ref()
            .and_then(|state| state.gaussian_splatting_pass.visible_workset_stats())
    }

    /// Returns asynchronous Gaussian visible-count recorder health and its latest result.
    ///
    /// `None` means the renderer has not been initialized. Unlike the latest
    /// sample shortcut, an initialized recorder can report health before its
    /// first GPU mapping completes.
    #[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
    #[must_use]
    pub fn gaussian_visible_workset_diagnostics(
        &self,
    ) -> Option<GaussianVisibleWorksetDiagnostics> {
        self.context
            .as_ref()
            .map(|state| state.gaussian_splatting_pass.visible_workset_diagnostics())
    }

    /// Returns a reference to the init-time configuration.
    #[inline]
    pub fn init_config(&self) -> &RendererInitConfig {
        &self.init_config
    }

    /// Applies new runtime settings, performing an internal diff to update
    /// only the parts that actually changed.
    ///
    /// This is the **single entry point** for all runtime configuration
    /// changes. Callers (UI panels, scripting layers, etc.) should maintain
    /// their own [`RendererSettings`] instance, mutate it, and pass it here.
    pub fn update_settings(&mut self, new_settings: RendererSettings) {
        if self.settings == new_settings {
            return;
        }

        let old = std::mem::replace(&mut self.settings, new_settings);

        if let Some(state) = &mut self.context {
            // VSync
            if old.vsync != self.settings.vsync {
                if let Some(mode) = self.surface_present_mode_override {
                    state.wgpu_ctx.set_present_mode(mode);
                } else {
                    state.wgpu_ctx.set_vsync(self.settings.vsync);
                }
            }

            // Render path
            if old.path != self.settings.path {
                state.wgpu_ctx.render_path = self.settings.path;
                state.wgpu_ctx.pipeline_settings_version += 1;
                state.gpu_driven_policy.bump_epoch();
                #[cfg(feature = "3dgs")]
                if old.path.supports_post_processing()
                    && !self.settings.path.supports_post_processing()
                {
                    state.gaussian_splatting_pass.invalidate_visual_picks();
                }
                log::info!("RenderPath changed to {:?}", self.settings.path);
            }

            // Anisotropy
            if old.anisotropy_clamp != self.settings.anisotropy_clamp {
                state
                    .resource_manager
                    .set_global_anisotropy(self.settings.anisotropy_clamp);
                log::info!(
                    "Anisotropy clamp changed to {}",
                    self.settings.anisotropy_clamp
                );
            }

            if old.clustered_shading != self.settings.clustered_shading {
                state.wgpu_ctx.pipeline_settings_version += 1;
                log::info!(
                    "Clustered shading mode changed to {:?}",
                    self.settings.clustered_shading
                );
            }

            if old.opaque_depth != self.settings.opaque_depth {
                // The number of main-view submissions is part of the GPU
                // policy's cost model. Reprice after an explicit topology change.
                state.gpu_driven_policy.bump_epoch();
            }

            if old.gpu_driven != self.settings.gpu_driven {
                state.gpu_driven_policy.bump_epoch();
                if self.settings.gpu_driven == GpuDrivenMode::Off {
                    // Runtime disable is the one transition that drains the
                    // previous GPU attempt scratch immediately. Regular frame
                    // maintenance continues to age retained authority and the
                    // capacity ledger while the mode remains Off.
                    state.gpu_scene.clear_frame_scratch();
                    state.gpu_scene_render.clear_finalization_scratch();
                }
                log::info!(
                    "GPU-driven scene-submission policy changed to {:?}",
                    self.settings.gpu_driven
                );
            }

            #[cfg(feature = "3dgs")]
            if old.gaussian_residency != self.settings.gaussian_residency {
                state
                    .gaussian_splatting_pass
                    .set_residency_policy(self.settings.gaussian_residency);
                log::info!(
                    "Gaussian residency policy changed to {:?}",
                    self.settings.gaussian_residency
                );
            }

            #[cfg(feature = "3dgs")]
            if old.gaussian_compositing_domain != self.settings.gaussian_compositing_domain {
                state
                    .gaussian_splatting_pass
                    .set_compositing_domain(self.settings.gaussian_compositing_domain);
                log::info!(
                    "Gaussian compositing domain changed to {:?}",
                    self.settings.gaussian_compositing_domain
                );
            }

            #[cfg(feature = "3dgs")]
            if old.gaussian_workset != self.settings.gaussian_workset {
                state
                    .gaussian_splatting_pass
                    .set_workset_policy(&state.wgpu_ctx.device, self.settings.gaussian_workset);
            }

            #[cfg(feature = "3dgs")]
            if old.gaussian_lod != self.settings.gaussian_lod {
                state
                    .gaussian_splatting_pass
                    .set_lod_policy(self.settings.gaussian_lod);
            }
        }
    }

    /// Sets the runtime clustered-lighting routing mode.
    pub fn set_clustered_shading_mode(&mut self, mode: ClusteredShadingMode) {
        if self.settings.clustered_shading != mode {
            let mut new = self.settings.clone();
            new.clustered_shading = mode;
            self.update_settings(new);
        }
    }

    /// Sets the GPU-driven scene-submission policy.
    pub fn set_gpu_driven_mode(&mut self, mode: GpuDrivenMode) {
        if self.settings.gpu_driven != mode {
            let mut new = self.settings.clone();
            new.gpu_driven = mode;
            self.update_settings(new);
        }
    }

    /// Switches the active render path at runtime.
    ///
    /// Convenience wrapper around [`update_settings`](Self::update_settings)
    /// for changing only the render path.
    pub fn set_render_path(&mut self, path: RenderPath) {
        if self.settings.path != path {
            let mut new = self.settings.clone();
            new.path = path;
            self.update_settings(new);
        }
    }

    /// Sets a persistent renderer-wide debug-view override.
    ///
    /// The override takes precedence over every incoming camera until
    /// [`clear_debug_view_mode_override`](Self::clear_debug_view_mode_override)
    /// is called. Passing [`DebugViewMode::None`] keeps the override active and
    /// deliberately forces the final image; it does not restore per-camera
    /// control.
    ///
    /// When set to anything other than `None`, the FrameComposer will
    /// either replace the post-process output with a fullscreen
    /// visualisation of the selected intermediate texture (post-process
    /// modes), or inject shader defines to short-circuit PBR lighting
    /// and output raw material attributes (material-override modes).
    /// Post-process modes are path-effective only on
    /// [`RenderPath::HighFidelity`]; material-override modes remain available
    /// on both render paths.
    ///
    /// This method is valid before [`init`](Self::init); the override is
    /// applied once rendering begins.
    #[cfg(feature = "debug_view")]
    pub fn set_debug_view_mode(&mut self, mode: DebugViewMode) {
        self.debug_view_mode_override = Some(mode);
    }

    /// Clears the renderer-wide debug-view override.
    ///
    /// Subsequent frames once again use each incoming camera's
    /// [`DebugViewSettings`](myth_scene::camera::DebugViewSettings). This is
    /// intentionally separate from `set_debug_view_mode(DebugViewMode::None)`,
    /// which forces the final image for all cameras.
    #[cfg(feature = "debug_view")]
    pub fn clear_debug_view_mode_override(&mut self) {
        self.debug_view_mode_override = None;
    }

    /// Returns the configured renderer-wide debug-view override.
    ///
    /// `Some(DebugViewMode::None)` means that an override is active and forces
    /// the final image. `None` means that incoming cameras retain authority.
    #[cfg(feature = "debug_view")]
    #[must_use]
    pub const fn debug_view_mode_override(&self) -> Option<DebugViewMode> {
        self.debug_view_mode_override
    }

    /// Returns the configured override, or the last resolved per-frame mode.
    ///
    /// Before the first frame and without an override this returns
    /// [`DebugViewMode::None`]. A post-process override can be returned here
    /// even while `BasicForward` filters it from the effective frame snapshot;
    /// use [`debug_view_mode_override`](Self::debug_view_mode_override) to
    /// distinguish renderer configuration from per-camera state explicitly.
    #[cfg(feature = "debug_view")]
    #[must_use]
    pub fn debug_view_mode(&self) -> DebugViewMode {
        self.debug_view_mode_override
            .or_else(|| {
                self.context
                    .as_ref()
                    .map(|s| s.render_frame.render_state.debug_view_mode)
            })
            .unwrap_or_default()
    }

    // === Public Methods: For External Plugins (e.g., UI Pass) ===

    /// Returns a reference to the wgpu Device.
    ///
    /// Useful for external plugins to initialize GPU resources.
    pub fn device(&self) -> Option<&wgpu::Device> {
        self.context.as_ref().map(|s| &s.wgpu_ctx.device)
    }

    /// Returns a reference to the wgpu Queue.
    ///
    /// Useful for external plugins to submit commands.
    pub fn queue(&self) -> Option<&wgpu::Queue> {
        self.context.as_ref().map(|s| &s.wgpu_ctx.queue)
    }

    /// Returns the surface/render-target texture format.
    ///
    /// In windowed mode this is the swap-chain format; in headless mode it
    /// is the offscreen texture format. Returns `None` before initialisation.
    pub fn surface_format(&self) -> Option<wgpu::TextureFormat> {
        self.context
            .as_ref()
            .map(|s| s.wgpu_ctx.surface_view_format)
    }

    /// Returns a reference to the `WgpuContext`.
    ///
    /// For external plugins that need access to low-level GPU resources.
    /// Only available after renderer initialization.
    pub fn wgpu_ctx(&self) -> Option<&WgpuContext> {
        self.context.as_ref().map(|s| &s.wgpu_ctx)
    }

    /// Snapshot retained pipeline/module counts without traversing resources.
    /// A count increase proves creation, but does not isolate driver CPU time.
    #[cfg(feature = "rdg_bench_support")]
    #[must_use]
    pub fn rdg_pipeline_cache_snapshot(&self) -> Option<RdgPipelineCacheSnapshot> {
        self.context.as_ref().map(|state| RdgPipelineCacheSnapshot {
            render_pipeline_count: state.pipeline_cache.render_pipeline_count(),
            compute_pipeline_count: state.pipeline_cache.compute_pipeline_count(),
            shader_module_count: state.shader_manager.module_count(),
            pipeline_settings_version: state.wgpu_ctx.pipeline_settings_version,
            driver_cache_created: state.pipeline_cache.driver_cache_created(),
            mipmap_pipeline_count: state.mipmap_pass.generator().bench_snapshot().0,
            mipmap_pipeline_builds: state.mipmap_pass.generator().bench_snapshot().1,
            mipmap_shader_builds: state.mipmap_pass.generator().bench_snapshot().2,
            mipmap_last_pipeline_format: state.mipmap_pass.generator().bench_snapshot().3,
            mipmap_pipeline_factory_ns: state.mipmap_pass.generator().bench_snapshot().4,
            mipmap_static_resource_factory_ns: state.mipmap_pass.generator().bench_snapshot().5,
        })
    }

    /// Returns the immutable GPU-driven capability snapshot captured during
    /// device initialization, or `None` before initialization.
    #[inline]
    #[must_use]
    pub fn gpu_driven_capabilities(&self) -> Option<&GpuDrivenCapabilities> {
        self.context
            .as_ref()
            .map(|state| state.wgpu_ctx.gpu_driven_capabilities())
    }

    /// Returns a reference to the GPU resource manager.
    pub fn resource_manager(&self) -> Option<&ResourceManager> {
        self.context.as_ref().map(|s| &s.resource_manager)
    }

    /// Returns the maximum mip level of the scene's currently published
    /// environment PMREM.
    ///
    /// This reports persistent-cache publication truth rather than the
    /// desired size of a pending replacement source. External graph passes
    /// can therefore keep roughness-to-LOD mapping consistent with the
    /// logical PMREM resource exposed through
    /// [`GraphBlackboard`](crate::graph::core::GraphBlackboard).
    #[must_use]
    pub fn published_environment_max_mip_level(&self, scene_id: u32) -> Option<f32> {
        self.context.as_ref().and_then(|state| {
            state
                .environment_cache
                .published_pmrem_mip_level_count(scene_id, &state.history_registry)
                .map(|mip_count| mip_count.saturating_sub(1) as f32)
        })
    }

    /// Returns the latest terminal Render Graph attempt diagnostics.
    ///
    /// This includes submitted frames, target-acquisition failures, and
    /// abandoned composers. Zero-sized or uninitialized Renderer calls do not
    /// create an RDG attempt and therefore leave this snapshot unchanged.
    #[must_use]
    pub fn latest_rdg_diagnostics(&self) -> Option<RdgFrameDiagnostics> {
        self.context
            .as_ref()
            .and_then(|state| state.rdg_diagnostics.latest())
    }

    /// Returns the pass names from the latest compiled RDG execution queue.
    ///
    /// This benchmark-only diagnostic exposes the demand-pruned queue rather
    /// than every pass that was declared while building the graph. It is
    /// intended for deterministic probes which must prove that a feature's
    /// production passes were live without enabling the interactive RDG
    /// inspector. The returned names remain valid for the lifetime of the
    /// process because pass labels are static strings.
    #[cfg(feature = "rdg_bench_support")]
    #[must_use]
    pub fn latest_rdg_execution_pass_names(&self) -> Option<Vec<&'static str>> {
        self.context.as_ref().map(|state| {
            state
                .graph_storage
                .execution_queue
                .iter()
                .map(|&pass_index| state.graph_storage.passes[pass_index].name)
                .collect()
        })
    }

    /// Returns every logical resource label declared by the latest RDG graph.
    ///
    /// This benchmark-only snapshot complements
    /// [`Self::latest_rdg_execution_pass_names`]. Deterministic probes use it
    /// to prove that a disabled feature did not even declare its transient
    /// resources, which a pass-only topology check cannot establish. Labels
    /// are static and the returned order is the graph's declaration order.
    #[cfg(feature = "rdg_bench_support")]
    #[must_use]
    pub fn latest_rdg_resource_names(&self) -> Option<Vec<&'static str>> {
        self.context.as_ref().map(|state| {
            state
                .graph_storage
                .resources
                .iter()
                .map(|resource| resource.name)
                .collect()
        })
    }

    /// Returns the latest asynchronously completed RDG GPU timestamp sample.
    ///
    /// The sample normally trails the current renderer frame by several frames;
    /// [`RdgGpuFrameTimings::sample_lag`] exposes that delay explicitly.
    #[cfg(feature = "rdg_bench_support")]
    #[must_use]
    pub fn latest_rdg_gpu_timings(&self) -> Option<&RdgGpuFrameTimings> {
        self.context
            .as_ref()
            .and_then(|state| state.rdg_gpu_timings.latest())
    }

    /// Changes the non-blocking GPU timestamp sampling cadence. Zero disables
    /// sampling, which is also the default. Returns false before renderer
    /// initialization.
    #[cfg(feature = "rdg_bench_support")]
    pub fn set_rdg_gpu_timing_sample_interval(&mut self, interval: u64) -> bool {
        let Some(state) = self.context.as_mut() else {
            return false;
        };
        state.rdg_gpu_timings.set_sample_interval(interval);
        true
    }

    /// Whether the active adapter/device enabled the optional timestamp tier.
    #[cfg(feature = "rdg_bench_support")]
    #[must_use]
    pub fn rdg_gpu_timings_supported(&self) -> bool {
        self.context
            .as_ref()
            .is_some_and(|state| state.rdg_gpu_timings.supported())
    }

    /// Returns the accounted CPU backing capacity retained by the RDG between
    /// attempts, including topology, attempt stores, and renderer-owned GPU
    /// Scene authority/finalization storage. Hash-table bytes are stable
    /// estimates rather than allocator-exact data.
    #[must_use]
    pub fn rdg_retained_capacity_stats(&self) -> Option<RdgRetainedCapacityStats> {
        self.context.as_ref().map(|state| {
            state
                .graph_storage
                .retained_capacity_stats()
                .with_gpu_scene_capacity(
                    GpuSceneCapacityLedger::authority_usage(&state.gpu_scene),
                    GpuSceneCapacityLedger::scratch_usage(
                        &state.gpu_scene,
                        &state.gpu_scene_render,
                    ),
                    state.gpu_scene_capacity.stats(),
                )
        })
    }

    /// Requests pressure-driven retained-capacity maintenance. GraphStorage
    /// and renderer-owned GPU Scene storage each select at most one eligible
    /// family under the same hysteretic policy; deallocation is deferred to
    /// their shared next-frame maintenance boundary.
    pub fn request_rdg_retained_capacity_trim(&mut self) {
        if let Some(state) = &mut self.context {
            state.graph_storage.request_retained_capacity_trim();
            state.gpu_scene_capacity.request_trim();
        }
    }

    /// Dumps a compact, human-oriented Mermaid view of the latest Render Graph.
    ///
    /// Lazy Asset Texture inputs are aggregated by consumer. Use
    /// [`dump_graph_mermaid_with_mode`](Self::dump_graph_mermaid_with_mode)
    /// with [`MermaidDumpMode::Full`](crate::graph::MermaidDumpMode::Full) for
    /// exact per-resource topology.
    pub fn dump_graph_mermaid(&self) -> Option<String> {
        self.context
            .as_ref()
            .map(|s| s.graph_storage.dump_mermaid())
    }

    /// Dumps the current Render Graph using the requested level of detail.
    ///
    /// Compact mode aggregates high-cardinality lazy Asset Texture inputs;
    /// Full mode preserves every logical resource edge for exact inspection.
    pub fn dump_graph_mermaid_with_mode(
        &self,
        mode: crate::graph::MermaidDumpMode,
    ) -> Option<String> {
        self.context
            .as_ref()
            .map(|s| s.graph_storage.dump_mermaid_with_mode(mode))
    }

    // === Custom Shader Registration API ===

    /// Registers a custom WGSL shader template with the given name.
    ///
    /// The source string is pre-processed by the minijinja template engine at
    /// compile time, so `{$ include "chunks/camera_uniforms.wgsl" $}` and
    /// similar directives are fully supported.
    ///
    /// # Usage
    ///
    /// ```rust,ignore
    /// renderer.register_shader_template(
    ///     "custom_unlit",
    ///     include_str!("shaders/custom_unlit.wgsl"),
    /// );
    /// ```
    ///
    /// After registration, any named template lookup that resolves
    /// `custom_unlit` through the standard shader template system will use this
    /// exact template source.
    ///
    /// This API is the low-level raw-template escape hatch. For typical
    /// custom materials, prefer `#[myth_material(shader = "...", shader_src = ...)]`,
    /// which lets the engine supply the standard material prelude automatically.
    ///
    /// # Panics
    ///
    /// Panics if the renderer has not been initialized via [`init`](Self::init).
    pub fn register_shader_template(&mut self, name: &str, source: &str) {
        let state = self
            .context
            .as_mut()
            .expect("Renderer must be initialized before registering shader templates");
        state.shader_manager.register_template(name, source);
    }

    /// Compiles or retrieves a cached compute pipeline from the renderer's
    /// standard shader template system.
    ///
    /// Use [`register_shader_template`](Self::register_shader_template) first
    /// when `source` is [`ShaderSource::File`] and you want that named lookup
    /// to resolve to a registered custom template.
    /// This keeps standalone examples on the same shader compilation and cache
    /// path as engine-owned passes. The provided tracked bind-group layouts are
    /// also registered into [`PipelineCache`] so later RDG code can look them
    /// up by pipeline ID instead of carrying layouts through user state.
    pub(crate) fn get_or_create_compute_pipeline(
        &mut self,
        source: ShaderSource<'_>,
        shader_options: &ShaderCompilationOptions,
        bind_group_layouts: &[&Tracked<wgpu::BindGroupLayout>],
        label: &str,
    ) -> ComputePipelineId {
        let state = self
            .context
            .as_mut()
            .expect("Renderer must be initialized before creating compute pipelines");

        let compilation_options = wgpu::PipelineCompilationOptions::default();
        let layout_label = format!("{label} Layout");
        let (module, shader_hash) =
            state
                .shader_manager
                .get_or_compile(&state.wgpu_ctx.device, source, shader_options);
        let (pipeline_layout, tracked_layouts) =
            build_pipeline_layout(&state.wgpu_ctx.device, bind_group_layouts, &layout_label);

        let pipeline_id = state.pipeline_cache.get_or_create_compute(
            &state.wgpu_ctx.device,
            module,
            &pipeline_layout,
            &ComputePipelineKey::new(shader_hash).with_compilation_options(&compilation_options),
            &compilation_options,
            label,
        );
        state
            .pipeline_cache
            .register_compute_layouts(pipeline_id, tracked_layouts);
        pipeline_id
    }

    /// Compiles or retrieves a cached fullscreen render pipeline from the
    /// renderer's standard shader template system.
    ///
    /// This helper is intended for post-processing and fullscreen user passes.
    /// It hides shader compilation, pipeline-layout creation, and pipeline-key
    /// construction behind the same template system used by engine-owned
    /// passes, while also registering tracked bind-group layouts in
    /// [`PipelineCache`] for later lookup by pipeline ID.
    pub(crate) fn get_or_create_fullscreen_pipeline(
        &mut self,
        source: ShaderSource<'_>,
        shader_options: &ShaderCompilationOptions,
        bind_group_layouts: &[&Tracked<wgpu::BindGroupLayout>],
        color_targets: &[wgpu::ColorTargetState],
        depth_stencil: Option<wgpu::DepthStencilState>,
        multisample: wgpu::MultisampleState,
        label: &str,
    ) -> RenderPipelineId {
        let state = self
            .context
            .as_mut()
            .expect("Renderer must be initialized before creating render pipelines");

        let layout_label = format!("{label} Layout");
        let (module, shader_hash) =
            state
                .shader_manager
                .get_or_compile(&state.wgpu_ctx.device, source, shader_options);
        let (pipeline_layout, tracked_layouts) =
            build_pipeline_layout(&state.wgpu_ctx.device, bind_group_layouts, &layout_label);
        let key = FullscreenPipelineKey {
            shader_hash,
            compilation_hash: 0,
            color_targets: color_targets
                .iter()
                .cloned()
                .map(ColorTargetKey::from)
                .collect(),
            depth_stencil: depth_stencil.map(DepthStencilKey::from),
            multisample: MultisampleKey::from(multisample),
            topology: wgpu::PrimitiveTopology::TriangleList,
        };

        let pipeline_id = state.pipeline_cache.get_or_create_fullscreen(
            &state.wgpu_ctx.device,
            module,
            &pipeline_layout,
            &key,
            label,
        );
        state
            .pipeline_cache
            .register_render_layouts(pipeline_id, tracked_layouts);
        pipeline_id
    }

    /// Returns `true` if the renderer is in headless (offscreen) mode.
    #[inline]
    #[must_use]
    pub fn is_headless(&self) -> bool {
        self.context
            .as_ref()
            .is_some_and(|s| s.wgpu_ctx.is_headless())
    }

    /// Reads back the current headless render target as raw pixel data.
    ///
    /// The returned `Vec<u8>` contains tightly-packed pixel data whose per-pixel
    /// byte count matches the headless texture format (e.g. 4 bytes for RGBA8,
    /// 8 bytes for RGBA16Float). Row ordering is top-to-bottom.
    /// This reads the presentation target, including native helpers and UI.
    /// Use [`Self::request_frame_readback`] for a final-LDR capture before
    /// those terminal overlays, or disable helpers for a clean direct readback.
    ///
    /// A staging buffer is cached internally and re-used across calls as long
    /// as the required size has not changed, eliminating per-frame allocation.
    ///
    /// This method submits a GPU copy command and blocks the calling thread
    /// until the transfer completes.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The renderer has not been initialised
    /// - No headless render target exists (windowed mode)
    /// - The GPU buffer mapping fails
    pub fn readback_pixels(&mut self) -> Result<Vec<u8>> {
        let state = self
            .context
            .as_mut()
            .ok_or(myth_core::RenderError::NotInitialized)?;

        let texture = state
            .wgpu_ctx
            .headless_texture
            .as_ref()
            .ok_or(myth_core::RenderError::NoHeadlessTarget)?;

        let width = state.wgpu_ctx.target_width;
        let height = state.wgpu_ctx.target_height;
        let format = state.wgpu_ctx.surface_view_format;

        let bytes_per_pixel = format.block_copy_size(None).ok_or_else(|| {
            myth_core::RenderError::ReadbackFailed(format!(
                "unsupported readback format: {format:?}"
            ))
        })?;

        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let buffer_size = u64::from(padded_bytes_per_row) * u64::from(height);

        // Re-use the cached buffer when the required capacity matches.
        if state.cached_readback_buffer_size != buffer_size {
            state.cached_readback_buffer = Some(state.wgpu_ctx.device.create_buffer(
                &wgpu::BufferDescriptor {
                    label: Some("Readback Buffer"),
                    size: buffer_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                },
            ));
            state.cached_readback_buffer_size = buffer_size;
        }

        let readback_buffer = state.cached_readback_buffer.as_ref().unwrap();

        let mut encoder =
            state
                .wgpu_ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Readback Encoder"),
                });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        state
            .wgpu_ctx
            .queue
            .submit(std::iter::once(encoder.finish()));

        // Block until the GPU finishes the copy and the buffer is mappable.
        let buffer_slice = readback_buffer.slice(..);

        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).ok();
        });
        state
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| myth_core::RenderError::ReadbackFailed(e.to_string()))?;

        rx.recv()
            .map_err(|e| myth_core::RenderError::ReadbackFailed(e.to_string()))?
            .map_err(|e| myth_core::RenderError::ReadbackFailed(e.to_string()))?;

        // Strip per-row padding and produce a tightly-packed pixel buffer.
        let mapped = buffer_slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((width * height * bytes_per_pixel) as usize);
        for row in 0..height {
            let start = (row * padded_bytes_per_row) as usize;
            let end = start + unpadded_bytes_per_row as usize;
            pixels.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        readback_buffer.unmap();

        Ok(pixels)
    }

    /// Creates a [`ReadbackStream`] backed by the headless render target.
    ///
    /// The stream pre-allocates `buffer_count` staging buffers that rotate in
    /// a ring, enabling fully non-blocking GPU→CPU readback suitable for
    /// video recording and AI training-data pipelines.
    ///
    /// # Errors
    ///
    /// Returns an error if the renderer is not initialised or not in headless
    /// mode, or if the texture format does not support readback.
    pub fn create_readback_stream(
        &self,
        buffer_count: usize,
        max_stash_size: usize,
    ) -> Result<crate::core::ReadbackStream> {
        let state = self
            .context
            .as_ref()
            .ok_or(myth_core::RenderError::NotInitialized)?;

        if state.wgpu_ctx.headless_texture.is_none() {
            return Err(myth_core::RenderError::NoHeadlessTarget.into());
        }

        let width = state.wgpu_ctx.target_width;
        let height = state.wgpu_ctx.target_height;
        let format = state.wgpu_ctx.surface_view_format;

        let stream = crate::core::ReadbackStream::new(
            &state.wgpu_ctx.device,
            width,
            height,
            format,
            buffer_count,
            max_stash_size,
        )?;

        Ok(stream)
    }

    /// Drives pending GPU callbacks without blocking.
    ///
    /// Call this once per frame in a readback-stream loop so that `map_async`
    /// callbacks fire and frames become available via
    /// [`ReadbackStream::try_recv`].
    pub fn poll_device(&self) {
        if let Some(state) = &self.context {
            let _ = state.wgpu_ctx.device.poll(wgpu::PollType::Poll);
        }
    }

    /// Requests a copy of the next frame that reaches the GPU submission
    /// queue. At most one request may be active at a time.
    ///
    /// Windowed frames are copied from an on-demand final-LDR target, avoiding
    /// any dependency on swap-chain copy usages. No capture texture or
    /// readback buffer exists while this facility is idle. Hooks that render
    /// only after the final-LDR present boundary are outside the capture.
    /// Native editing helpers are also excluded, on both render paths.
    pub fn request_frame_readback(
        &mut self,
    ) -> std::result::Result<FrameReadbackRequestId, FrameReadbackError> {
        let state = self
            .context
            .as_mut()
            .ok_or(FrameReadbackError::NotInitialized)?;
        let _ = state.wgpu_ctx.device.poll(wgpu::PollType::Poll);
        let target_format = state
            .wgpu_ctx
            .config
            .as_ref()
            .map(|config| config.format)
            .or_else(|| {
                state
                    .wgpu_ctx
                    .headless_texture
                    .as_ref()
                    .map(wgpu::Texture::format)
            });
        if self.size.0 == 0
            || self.size.1 == 0
            || !target_format.is_some_and(crate::core::frame_readback::supports_rgba8_readback)
        {
            return Err(FrameReadbackError::UnsupportedTarget);
        }
        state.frame_readback.request()
    }

    /// Cancels an active one-shot frame readback.
    pub fn cancel_frame_readback(&mut self, request: FrameReadbackRequestId) -> bool {
        self.context
            .as_mut()
            .is_some_and(|state| state.frame_readback.cancel(request))
    }

    /// Returns whether an active frame-readback request has reached a GPU
    /// submission.
    ///
    /// `false` means the request is still waiting for the next successfully
    /// submitted frame. If frame acquisition or graph execution fails, the
    /// request remains pending and this method continues to return `false`.
    /// Completed, cancelled, or unrelated request IDs return
    /// [`FrameReadbackError::UnknownRequest`].
    pub fn frame_readback_was_submitted(
        &self,
        request: FrameReadbackRequestId,
    ) -> std::result::Result<bool, FrameReadbackError> {
        let state = self
            .context
            .as_ref()
            .ok_or(FrameReadbackError::NotInitialized)?;
        state.frame_readback.was_submitted(request)
    }

    /// Polls one frame-readback request without blocking.
    pub fn try_take_frame_readback(
        &mut self,
        request: FrameReadbackRequestId,
    ) -> std::result::Result<Option<FrameReadback>, FrameReadbackError> {
        let state = self
            .context
            .as_mut()
            .ok_or(FrameReadbackError::NotInitialized)?;
        let _ = state.wgpu_ctx.device.poll(wgpu::PollType::Poll);
        state.frame_readback.try_take(request)
    }

    /// Returns a reference to the headless render target texture, if present.
    #[must_use]
    pub fn headless_texture(&self) -> Option<&wgpu::Texture> {
        self.context
            .as_ref()
            .and_then(|s| s.wgpu_ctx.headless_texture.as_ref())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(all(
        feature = "3dgs",
        feature = "rdg_bench_support",
        not(target_arch = "wasm32")
    ))]
    include!("renderer/gaussian_publication_tests.rs");
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    include!("renderer/render_publication_tests.rs");
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    include!("renderer/overlay_publication_tests.rs");
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    include!("renderer/skin_publication_tests.rs");
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    include!("renderer/tone_mapping_publication_tests.rs");
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    include!("renderer/morph_publication_tests.rs");
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    include!("renderer/native_pipeline_tests.rs");
    include!("terrain_tests.rs");
    include!("opaque_replacement_gpu_tests.rs");
    use super::*;

    use crate::graph::core::scene_submission::SceneSubmissionPlanId;
    use crate::graph::core::{
        ExecuteContext, GraphBlackboard, HookStage, PassNode, RdgAttemptOutcome, RdgFramePhase,
        RdgGpuDrivenFailure, RdgPostSubmitPublicationFailure, RdgResourceMaterializationFailure,
        RdgSceneSubmissionBackend, RdgSceneSubmissionFamily, RdgSceneSubmissionSelectionReason,
        RdgSurfaceAcquireFailure, ResourceClass, TextureDesc,
    };
    use crate::test_support::SharedTestContext;
    use glam::{Affine3A, Mat4, Quat, Vec2, Vec3, Vec4};
    use myth_assets::{AssetServer, MaterialHandle, SceneExt, TextureHandle};
    use myth_core::NodeHandle;
    #[cfg(feature = "3dgs")]
    use myth_resources::gaussian_splat::{
        GaussianAsset, GaussianAssetSettings, GaussianCodebookQ16Page, GaussianCodebookQ16Tables,
        GaussianColorSpace, GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage,
        GaussianPageEncoding, GaussianPageId, GaussianShTable, GaussianSourceBasis,
    };
    use myth_resources::geometry::{Attribute, Geometry, VertexFormat};
    use myth_resources::image::{ColorSpace, Image, ImageDimension, PixelFormat};
    use myth_resources::material::{AlphaMode, PhysicalFeatures, PhysicalMaterial, UnlitMaterial};
    use myth_resources::texture::{Texture, TextureSource};
    use myth_scene::background::BackgroundMode;
    use myth_scene::camera::Camera;
    use myth_scene::skeleton::Skeleton;
    use myth_scene::{BindMode, Light, Scene, WorldMarker, WorldMarkerBatch};

    #[cfg(all(
        feature = "3dgs",
        feature = "rdg_bench_support",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn gaussian_shadow_projection_cache_environment_is_strict_opt_in() {
        use std::ffi::OsStr;

        assert!(!gaussian_shadow_projection_cache_opt_in(None));
        for value in ["on", "1", "true", "enabled", " TRUE ", "Enabled"] {
            assert!(gaussian_shadow_projection_cache_opt_in(Some(OsStr::new(
                value
            ))));
        }
        for value in ["", "0", "false", "off", "disabled", "yes", "garbage"] {
            assert!(!gaussian_shadow_projection_cache_opt_in(Some(OsStr::new(
                value
            ))));
        }
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_shadow_projection_cache_public_toggle_is_available_before_init() {
        let mut renderer =
            Renderer::new(RendererInitConfig::default(), RendererSettings::default());
        renderer.set_gaussian_shadow_projection_cache_enabled(false);
        assert!(!renderer.gaussian_shadow_projection_cache_enabled());
        renderer.set_gaussian_shadow_projection_cache_enabled(true);
        assert!(renderer.gaussian_shadow_projection_cache_enabled());
        assert!(renderer.context.is_none());
    }

    struct DepthOnlyTestRoot;

    impl PassNode<'_> for DepthOnlyTestRoot {
        fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}
    }

    struct PanickingAfterSubmitTestRoot;

    impl PassNode<'_> for PanickingAfterSubmitTestRoot {
        fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

        fn after_submit(&mut self) {
            panic!("intentional after_submit integration-test panic");
        }
    }

    struct ObservingAfterSubmitTestRoot<'a>(&'a std::sync::atomic::AtomicUsize);

    impl<'a> PassNode<'a> for ObservingAfterSubmitTestRoot<'a> {
        fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

        fn after_submit(&mut self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    struct MaterialEpochGateTestRoot<'a> {
        drift_material: Option<MaterialHandle>,
        opaque_submission: SceneSubmissionPlanId,
        prepass_submission: SceneSubmissionPlanId,
        opaque_command_count: &'a std::sync::atomic::AtomicUsize,
        prepass_command_count: &'a std::sync::atomic::AtomicUsize,
    }

    impl<'a> PassNode<'a> for MaterialEpochGateTestRoot<'a> {
        fn prepare(&mut self, ctx: &mut crate::graph::core::PrepareContext<'_>) {
            let Some(material_handle) = self.drift_material else {
                return;
            };
            let material = ctx
                .assets
                .materials
                .get(material_handle)
                .expect("test material missing during live prepare");
            let physical = material
                .as_physical()
                .expect("epoch-drift test requires a physical material");
            let previous_epoch = material.as_renderable().version();
            physical.enable_feature(PhysicalFeatures::CLEARCOAT);
            assert_ne!(
                material.as_renderable().version(),
                previous_epoch,
                "the test seam must mutate the physical material interior epoch"
            );
        }

        fn execute(&self, ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {
            let opaque_stream = ctx.scene_submissions.stream(self.opaque_submission);
            let prepass_stream = ctx.scene_submissions.stream(self.prepass_submission);
            self.opaque_command_count.store(
                ctx.scene_submissions.commands(opaque_stream).len(),
                std::sync::atomic::Ordering::Relaxed,
            );
            self.prepass_command_count.store(
                ctx.scene_submissions.commands(prepass_stream).len(),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    fn scene_submission_for_test_pass(
        graph: &crate::graph::core::RenderGraph<'_>,
        pass_name: &str,
    ) -> SceneSubmissionPlanId {
        let pass_index = graph
            .storage
            .passes
            .iter()
            .position(|pass| pass.name == pass_name)
            .unwrap_or_else(|| panic!("{pass_name} missing during graph construction"));
        *graph
            .storage
            .pass_scene_submission_demands(pass_index)
            .first()
            .unwrap_or_else(|| panic!("{pass_name} has no scene submission demand"))
    }

    fn init_shared_headless_renderer(
        renderer: &mut Renderer,
        width: u32,
        height: u32,
        format: Option<PixelFormat>,
    ) {
        if renderer.context.is_some() {
            return;
        }

        renderer.size = (width, height);
        let target_format = format.map(|format| format.to_wgpu(ColorSpace::Srgb));
        let wgpu_ctx = pollster::block_on(SharedTestContext::new_headless(
            &renderer.init_config,
            &renderer.settings,
            width,
            height,
            target_format,
        ))
        .expect("headless renderer init failed");
        renderer.assemble_state(wgpu_ctx);
    }

    fn init_headless_renderer() -> Renderer {
        let mut renderer =
            Renderer::new(RendererInitConfig::default(), RendererSettings::default());
        init_shared_headless_renderer(&mut renderer, 128, 128, None);
        renderer
    }

    #[test]
    fn prepared_view_rejects_stale_target_and_backend_without_committing_another_attempt() {
        let mut renderer = init_headless_renderer();
        let mut other_backend = renderer.create_offscreen_view(128, 128).unwrap();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let frame = scene.publish_frame();
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        let sample = camera.sample();
        let mut view = ViewInstance::new();
        let time = FrameTime::default();

        let old = renderer
            .prepare_view_camera(&mut view, &sample, frame.scene().id(), (128, 128))
            .unwrap();
        let current = renderer
            .prepare_view_camera(&mut view, &sample, frame.scene().id(), (128, 128))
            .unwrap();
        assert!(
            renderer
                .begin_prepared_view(&frame, &mut view, old, &assets, time)
                .is_none()
        );
        assert_eq!(view.submission_serial(), 0);
        // Same-size resize is a true no-op and must preserve this preparation.
        renderer.resize(128, 128);
        renderer
            .begin_prepared_view(&frame, &mut view, current, &assets, time)
            .expect("rejecting an old token must leave the latest attempt usable")
            .render();
        assert_eq!(view.submission_serial(), 1);
        let output = view.output().unwrap();
        assert!(renderer.is_output_current(output));

        let before_resize = renderer
            .prepare_view_camera(&mut view, &sample, frame.scene().id(), (128, 128))
            .unwrap();
        let pending_jitter = before_resize.jitter;
        renderer.resize(160, 96);
        assert!(!renderer.is_output_current(output));
        assert!(
            renderer
                .begin_prepared_view(&frame, &mut view, before_resize, &assets, time)
                .is_none()
        );
        assert!(
            !view.commit(),
            "a stale target cannot commit its pending camera"
        );
        assert_eq!(view.submission_serial(), 1);
        // Panel size may be smaller than the target: validity checks target
        // generation, not equality with the prepared camera's raster extent.
        let retry = renderer
            .prepare_view_camera(&mut view, &sample, frame.scene().id(), (128, 128))
            .unwrap();
        assert_eq!(retry.jitter, pending_jitter);
        renderer
            .begin_prepared_view(&frame, &mut view, retry, &assets, time)
            .unwrap()
            .render();
        assert_eq!(view.submission_serial(), 2);

        let first_backend = renderer
            .prepare_view_camera(&mut view, &sample, frame.scene().id(), (128, 128))
            .unwrap();
        let second_backend = other_backend
            .prepare_view_camera(&mut view, &sample, frame.scene().id(), (128, 128))
            .unwrap();
        assert!(
            renderer
                .begin_prepared_view(&frame, &mut view, first_backend, &assets, time)
                .is_none()
        );
        assert_eq!(view.submission_serial(), 2);
        other_backend
            .begin_prepared_view(&frame, &mut view, second_backend, &assets, time)
            .expect("rejecting the old backend must preserve the new backend attempt")
            .render();
        assert_eq!(view.submission_serial(), 3);
        assert!(other_backend.is_output_current(view.output().unwrap()));

        let abandoned = other_backend
            .prepare_view_camera(&mut view, &sample, frame.scene().id(), (128, 128))
            .unwrap();
        view.abandon();
        assert!(
            other_backend
                .begin_prepared_view(&frame, &mut view, abandoned, &assets, time)
                .is_none()
        );
        assert!(!view.commit());
        assert_eq!(view.submission_serial(), 3);
    }

    #[test]
    fn uninitialized_backend_cancels_a_prepared_view_on_early_exit() {
        let mut renderer =
            Renderer::new(RendererInitConfig::default(), RendererSettings::default());
        renderer.resize(128, 128);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let frame = scene.publish_frame();
        let sample = Camera::new_perspective(60.0, 1.0, 0.1).sample();
        let mut view = ViewInstance::new();
        let camera = renderer
            .prepare_view_camera(&mut view, &sample, frame.scene().id(), (128, 128))
            .unwrap();
        assert!(
            renderer
                .begin_prepared_view(&frame, &mut view, camera, &assets, FrameTime::default())
                .is_none()
        );
        assert!(
            !view.commit(),
            "failure before Composer construction must abandon the attempt"
        );
        assert_eq!(view.submission_serial(), 0);
    }

    #[test]
    fn offscreen_view_rejects_uninitialized_and_invalid_extents() {
        let renderer = Renderer::new(RendererInitConfig::default(), RendererSettings::default());
        assert!(matches!(
            renderer.create_offscreen_view(64, 64),
            Err(myth_core::Error::Render(
                myth_core::RenderError::NotInitialized
            ))
        ));
        let renderer = init_headless_renderer();
        let limit = renderer.device().unwrap().limits().max_texture_dimension_2d;
        for (width, height) in [(0, 64), (64, 0), (limit + 1, 64), (64, limit + 1)] {
            assert!(renderer.create_offscreen_view(width, height).is_err());
        }
        assert_eq!(renderer.size(), (128, 128));
    }

    #[test]
    fn offscreen_view_shares_device_but_isolates_targets_settings_and_frame_state() {
        let parent = init_headless_renderer();
        let mut observer = parent.create_offscreen_view(64, 32).unwrap();
        assert_eq!(observer.size(), (64, 32));
        assert_eq!(observer.settings(), parent.settings());
        assert_eq!(
            observer.surface_format(),
            Some(wgpu::TextureFormat::Rgba8UnormSrgb)
        );
        assert!(
            observer
                .headless_texture()
                .unwrap()
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC)
        );
        assert_ne!(
            parent
                .context
                .as_ref()
                .unwrap()
                .render_frame
                .render_state
                .id,
            observer
                .context
                .as_ref()
                .unwrap()
                .render_frame
                .render_state
                .id
        );

        // Using a child texture in a parent-device binding is the contract
        // needed by an immediate-mode UI, and fails wgpu validation if the
        // constructor accidentally requested a second logical device.
        let device = parent.device().unwrap();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("offscreen shared-device regression"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let texture_view =
            observer
                .headless_texture()
                .unwrap()
                .create_view(&wgpu::TextureViewDescriptor {
                    format: Some(wgpu::TextureFormat::Rgba8Unorm),
                    ..Default::default()
                });
        let _binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("offscreen shared-device regression"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&texture_view),
            }],
        });
        let settings = RendererSettings {
            path: RenderPath::BasicForward,
            ..observer.settings().clone()
        };
        observer.update_settings(settings);
        observer.resize(48, 24);
        assert_eq!(parent.size(), (128, 128));
        assert_eq!(parent.settings().path, RenderPath::HighFidelity);
        assert_eq!(observer.size(), (48, 24));
        assert_eq!(observer.headless_texture().unwrap().width(), 48);
    }

    #[test]
    fn published_views_preserve_incremental_morph_and_explicit_helper_state() {
        let mut parent = init_headless_renderer();
        let mut observer = parent.create_offscreen_view(64, 64).unwrap();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let node = spawn_test_morph_box_with_delta(&mut scene, &assets, Vec3::new(0.2, 0.0, 0.0));
        scene.replace_helper_batches(vec![helper_test_batch()]);
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0)));
        let sample = camera.sample();
        let mut main_view = ViewInstance::new();
        let mut monitor_view = ViewInstance::new();
        monitor_view.show_helpers = false;

        for (frame_index, weight, previous) in [(0, 1.0, 1.0), (1, 0.5, 1.0), (2, 0.25, 0.5)] {
            scene.set_morph_weights(node, vec![weight]);
            scene
                .edit_node(node)
                .set_position(frame_index as f32 * 0.1, 0.0, 0.0);
            scene.prepare_render();
            let cursor = scene.render_mutations().cursor;
            let entries = scene.render_mutations().entries.len();
            let full_rebuild = scene.render_mutations().requires_full_rebuild;

            let frame = scene.publish_frame();
            let time = FrameTime {
                frame_count: frame_index,
                ..FrameTime::default()
            };
            // Swap order every frame: both consumers read one immutable input.
            if frame_index % 2 == 0 {
                observer
                    .begin_view(&frame, &mut monitor_view, &sample, &assets, time)
                    .unwrap()
                    .render();
                parent
                    .begin_view(&frame, &mut main_view, &sample, &assets, time)
                    .unwrap()
                    .render();
            } else {
                parent
                    .begin_view(&frame, &mut main_view, &sample, &assets, time)
                    .unwrap()
                    .render();
                observer
                    .begin_view(&frame, &mut monitor_view, &sample, &assets, time)
                    .unwrap()
                    .render();
            }
            let pending = frame.mutations();
            assert_eq!(pending.cursor, cursor, "view changed the scene journal");
            assert_eq!(
                pending.entries.len(),
                entries,
                "view drained the scene journal"
            );
            assert_eq!(pending.requires_full_rebuild, full_rebuild);
            assert_eq!(frame.scene().helper_batches().len(), 1);
            assert!(!execution_contains_pass(
                observer.context.as_ref().unwrap(),
                "Helper_Overlay"
            ));
            assert!(execution_contains_pass(
                observer.context.as_ref().unwrap(),
                "TAA_Resolve"
            ));

            drop(frame);
            assert!(scene.render_mutations().entries.is_empty());
            assert!(execution_contains_pass(
                parent.context.as_ref().unwrap(),
                "Helper_Overlay"
            ));
            for renderer in [&parent, &observer] {
                let uniforms = renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .render_frame
                    .view_poses
                    .morph_buffer(node)
                    .unwrap()
                    .read();
                assert!((uniforms.weights[0].x - weight).abs() <= f32::EPSILON);
                assert!(
                    (uniforms.prev_weights[0].x - previous).abs() <= f32::EPSILON,
                    "a view consumed another view's Morph history"
                );
            }
            if frame_index > 0 {
                for renderer in [&parent, &observer] {
                    let stats = renderer
                        .context
                        .as_ref()
                        .unwrap()
                        .render_frame
                        .last_render_world_sync_stats();
                    assert_eq!(
                        stats.full_rebuild_reason,
                        RenderWorldFullRebuildReason::None
                    );
                    assert_eq!(stats.items_updated, 1);
                }
            }
        }
        assert_eq!(observer.readback_pixels().unwrap().len(), 64 * 64 * 4);
        assert_eq!(parent.readback_pixels().unwrap().len(), 128 * 128 * 4);
    }

    fn init_headless_gpu_renderer(path: RenderPath, mode: GpuDrivenMode) -> Renderer {
        init_headless_gpu_renderer_with_features(path, mode, wgpu::Features::empty())
    }

    fn init_headless_gpu_renderer_with_features(
        path: RenderPath,
        mode: GpuDrivenMode,
        required_features: wgpu::Features,
    ) -> Renderer {
        let mut renderer = Renderer::new(
            RendererInitConfig {
                required_features,
                ..RendererInitConfig::default()
            },
            RendererSettings {
                path,
                gpu_driven: mode,
                ..RendererSettings::default()
            },
        );
        pollster::block_on(renderer.init_headless(128, 128, None))
            .expect("headless GPU-driven renderer init failed");
        renderer
    }

    fn init_headless_basic_forward_gpu_renderer(mode: GpuDrivenMode) -> Renderer {
        init_headless_gpu_renderer(RenderPath::BasicForward, mode)
    }
    fn init_headless_renderer_with_model_capacity(initial_capacity: usize) -> Renderer {
        let mut renderer = init_headless_renderer();
        let anisotropy_clamp = renderer.settings.anisotropy_clamp;
        let state = renderer.context.as_mut().expect("renderer state missing");
        state.resource_manager = ResourceManager::new_with_model_capacity(
            state.wgpu_ctx.device.clone(),
            state.wgpu_ctx.queue.clone(),
            anisotropy_clamp,
            initial_capacity,
        );
        renderer
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_workset_device_capacity_is_initialized_and_policy_independent() {
        let mut settings = RendererSettings::default();
        settings.gaussian_workset.max_active_splats = 1;
        let mut renderer = Renderer::new(RendererInitConfig::default(), settings);

        assert_eq!(renderer.gaussian_workset_device_capacity_splats(), None);
        init_shared_headless_renderer(&mut renderer, 1, 1, None);

        let device_capacity = renderer
            .gaussian_workset_device_capacity_splats()
            .expect("initialized renderer must expose its Gaussian workset device capacity");
        assert!(
            device_capacity > renderer.settings().gaussian_workset.max_active_splats,
            "a small configured workset budget must not truncate the device capability"
        );

        let mut updated = renderer.settings().clone();
        updated.gaussian_workset.max_active_splats = 2;
        renderer.update_settings(updated);
        assert_eq!(
            renderer.gaussian_workset_device_capacity_splats(),
            Some(device_capacity),
            "runtime policy updates must not change the immutable device capability"
        );
    }

    fn make_camera() -> RenderCamera {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0)));
        camera.extract_render_camera()
    }

    fn make_taa_camera() -> RenderCamera {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        camera.set_viewport_size(128.0, 128.0);
        camera.set_aa_mode(AntiAliasingMode::taa());
        camera.step_frame();
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0)));
        camera.extract_render_camera()
    }

    #[test]
    fn taa_culling_frustum_keeps_both_raster_grids_at_viewport_edges() {
        let base = make_taa_camera();
        let projections = [
            base.unjittered_projection,
            glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 100.0, 0.1),
        ];
        for projection in projections {
            for jitter in [Vec2::new(0.007, -0.006), Vec2::new(-0.007, 0.006)] {
                let mut camera = base;
                camera.unjittered_projection = projection;
                camera.jitter = jitter;
                camera.projection_matrix =
                    glam::Mat4::from_translation(jitter.extend(0.0)) * projection;
                camera.view_projection_matrix = camera.projection_matrix * camera.view_matrix;
                camera.frustum = Frustum::from_matrix(camera.view_projection_matrix);
                let clean_vp = projection * camera.view_matrix;
                let clean_frustum = Frustum::from_matrix(clean_vp);
                let clean_inverse = clean_vp.inverse();
                let effective = camera_for_render_path(camera, RenderPath::HighFidelity);

                assert_eq!(effective.projection_matrix, camera.projection_matrix);
                assert_eq!(
                    effective.view_projection_matrix,
                    camera.view_projection_matrix
                );
                assert_eq!(effective.jitter, camera.jitter);
                assert_eq!(effective.camera_cut, camera.camera_cut);
                for axis in 0..2 {
                    let offset = jitter[axis];
                    let mut clip = Vec3::new(0.0, 0.0, 0.5);
                    clip[axis] = offset.signum() * (1.0 - offset.abs() * 0.5);
                    let clean_edge = clean_inverse.project_point3(clip);
                    assert!(clean_frustum.intersects_sphere(clean_edge, 0.0));
                    assert!(
                        !camera.frustum.intersects_sphere(clean_edge, 0.0),
                        "fixture must expose geometry culled by the jittered-only frustum"
                    );
                    assert!(effective.frustum.intersects_sphere(clean_edge, 0.0));

                    clip[axis] = -offset.signum() * (1.0 + offset.abs() * 0.5);
                    let jittered_edge = clean_inverse.project_point3(clip);
                    assert!(!clean_frustum.intersects_sphere(jittered_edge, 0.0));
                    assert!(camera.frustum.intersects_sphere(jittered_edge, 0.0));
                    assert!(effective.frustum.intersects_sphere(jittered_edge, 0.0));

                    clip[axis] = 1.1;
                    assert!(
                        !effective
                            .frustum
                            .intersects_sphere(clean_inverse.project_point3(clip), 0.0,)
                    );
                }
            }
        }
    }

    #[test]
    fn one_shot_frame_readback_is_submission_bound_and_tightly_packed() {
        let mut renderer =
            Renderer::new(RendererInitConfig::default(), RendererSettings::default());
        init_shared_headless_renderer(&mut renderer, 65, 3, None);
        let request = renderer.request_frame_readback().unwrap();
        assert_eq!(renderer.frame_readback_was_submitted(request), Ok(false));
        assert_eq!(
            renderer.request_frame_readback(),
            Err(FrameReadbackError::Busy)
        );

        let assets = AssetServer::new();
        let mut scene = Scene::new();
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        assert_eq!(renderer.frame_readback_was_submitted(request), Ok(true));
        let state = renderer.context.as_ref().unwrap();
        let capture_pass = state
            .graph_storage
            .passes
            .iter()
            .find(|pass| pass.name == "Frame_Capture_Pass")
            .expect("capture pass must be declared");
        assert!(
            !capture_pass.is_pure_forwarding,
            "the capture consumer must never be folded into its source"
        );
        assert!(execution_contains_pass(state, "Frame_Capture_Pass"));
        assert!(
            execution_contains_pass(state, "Present_Pass"),
            "the original present consumer must remain live beside capture"
        );
        renderer
            .context
            .as_ref()
            .unwrap()
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let frame = renderer
            .try_take_frame_readback(request)
            .unwrap()
            .expect("submitted frame readback must complete");
        assert_eq!((frame.width, frame.height), (65, 3));
        assert_eq!(
            frame.pixel_format,
            crate::core::FrameReadbackPixelFormat::Rgba8
        );
        assert_eq!(
            frame.color_space,
            crate::core::FrameReadbackColorSpace::Srgb
        );
        assert_eq!(frame.pixels.len(), 65 * 3 * 4);
        let presented_pixels = renderer
            .readback_pixels()
            .expect("headless present target readback must succeed");
        assert_eq!(
            frame.pixels, presented_pixels,
            "the non-foldable capture consumer and the original present consumer must receive the same final-LDR pixels"
        );
        assert_eq!(
            renderer.try_take_frame_readback(request),
            Err(FrameReadbackError::UnknownRequest)
        );
        assert_eq!(
            renderer.frame_readback_was_submitted(request),
            Err(FrameReadbackError::UnknownRequest)
        );
    }

    #[test]
    fn pending_frame_readback_can_be_cancelled_without_a_submission() {
        let mut renderer = init_headless_renderer();
        let request = renderer.request_frame_readback().unwrap();
        let assets = AssetServer::new();
        let mut scene = Scene::new();

        drop(
            renderer
                .begin_frame(&mut scene, make_camera(), &assets, FrameTime::default())
                .expect("frame composer must exist"),
        );

        assert_eq!(renderer.frame_readback_was_submitted(request), Ok(false));
        assert_eq!(renderer.try_take_frame_readback(request), Ok(None));
        assert!(renderer.cancel_frame_readback(request));
        assert_eq!(
            renderer.try_take_frame_readback(request),
            Err(FrameReadbackError::UnknownRequest)
        );

        let next = renderer
            .request_frame_readback()
            .expect("cancelling an unsubmitted request must release the slot");
        assert_ne!(next, request);
        assert!(renderer.cancel_frame_readback(next));
    }

    #[test]
    fn cancelling_a_submitted_mapping_immediately_admits_a_replacement() {
        let mut renderer =
            Renderer::new(RendererInitConfig::default(), RendererSettings::default());
        init_shared_headless_renderer(&mut renderer, 65, 3, None);
        let assets = AssetServer::new();
        let mut scene = Scene::new();

        let cancelled = renderer.request_frame_readback().unwrap();
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        assert!(renderer.cancel_frame_readback(cancelled));
        assert_eq!(
            renderer.try_take_frame_readback(cancelled),
            Err(FrameReadbackError::UnknownRequest)
        );

        let replacement = renderer
            .request_frame_readback()
            .expect("cancelling a pending map must release the logical slot immediately");
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);
        renderer
            .context
            .as_ref()
            .unwrap()
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let frame = renderer
            .try_take_frame_readback(replacement)
            .unwrap()
            .expect("replacement readback must complete normally");
        assert_eq!((frame.width, frame.height), (65, 3));

        // A late callback from the cancelled mapping is detached from the
        // active state machine and cannot overwrite or resurrect request A.
        renderer
            .context
            .as_ref()
            .unwrap()
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::Poll)
            .unwrap();
        assert_eq!(
            renderer.try_take_frame_readback(cancelled),
            Err(FrameReadbackError::UnknownRequest)
        );
    }

    fn make_shadow_camera() -> RenderCamera {
        let eye = Vec3::new(4.5, 3.5, 6.5);
        let target = Vec3::new(0.0, -0.35, 0.0);
        let world = Mat4::look_at_rh(eye, target, Vec3::Y).inverse();
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        camera.update_view_projection(&Affine3A::from_mat4(world));
        camera.extract_render_camera()
    }

    /// Build a two-bin shadowed scene. Receiver and caster deliberately use
    /// distinct Geometry/Material identities so Main, Prepass, 2D Shadow and
    /// Cube Shadow all exercise the M7.4 multi-bin stream.
    fn make_gpu_scene_shadow_fixture(cast_shadows: bool) -> (AssetServer, Scene) {
        let assets = AssetServer::new();
        let receiver_geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
        let receiver_material = assets
            .materials
            .add(PhysicalMaterial::new(Vec4::new(0.72, 0.64, 0.55, 1.0)));
        let caster_geometry = assets.geometries.add(Geometry::new_box(0.9, 1.45, 0.9));
        let caster_material = assets
            .materials
            .add(PhysicalMaterial::new(Vec4::new(0.42, 0.55, 0.78, 1.0)));
        let mut scene = Scene::new();

        let receiver = scene.spawn(receiver_geometry, receiver_material, &assets);
        scene
            .edit_node(receiver)
            .set_position(0.0, -1.0, 0.0)
            .set_scale_xyz(6.0, 0.12, 6.0)
            .set_cast_shadows(false)
            .set_receive_shadows(true);

        let caster = scene.spawn(caster_geometry, caster_material, &assets);
        scene
            .edit_node(caster)
            .set_position(-0.35, -0.15, 0.0)
            .set_scale_xyz(1.0, 1.0, 1.0)
            .set_cast_shadows(cast_shadows)
            .set_receive_shadows(true);

        let mut directional = Light::new_directional(Vec3::new(1.0, 0.94, 0.86), 1.0);
        directional.cast_shadows = cast_shadows;
        if let Some(shadow) = directional.shadow.as_mut() {
            shadow.map_size = 256;
            shadow.normal_bias = 0.0;
        }
        let directional = scene.add_light(directional);
        scene
            .edit_node(directional)
            .set_position(-4.0, 6.0, -4.0)
            .look_at(Vec3::new(-0.2, -0.8, 0.0));

        // Keep a real cube-family producer in the graph without filling the
        // receiver's directional shadow with a second direct-light term.
        let mut point = Light::new_point(Vec3::new(0.55, 0.72, 1.0), 0.0, 9.0);
        point.cast_shadows = cast_shadows;
        if let Some(shadow) = point.shadow.as_mut() {
            shadow.map_size = 32;
            shadow.normal_bias = 0.0;
        }
        let point = scene.add_light(point);
        scene.edit_node(point).set_position(-2.0, 1.8, 2.4);
        scene.update_matrix_world();

        (assets, scene)
    }

    /// Two distinct textured bins whose solid texels make both material
    /// bindings observable in a headless readback.
    fn make_gpu_scene_textured_fixture() -> (AssetServer, Scene, [TextureHandle; 2]) {
        let assets = AssetServer::new();
        let mut textures = Vec::with_capacity(2);
        for (label, rgba) in [
            ("GPU Scene Red", [224, 24, 16, 255]),
            ("GPU Scene Blue", [16, 48, 224, 255]),
        ] {
            let image = assets.images.add(Image::new(
                8,
                8,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(rgba.repeat(8 * 8)),
            ));
            let mut texture = Texture::new_2d(Some(label), image);
            texture.color_space = ColorSpace::Linear;
            texture.generate_mipmaps = true;
            textures.push(assets.textures.add(texture));
        }
        let textures: [TextureHandle; 2] = textures
            .try_into()
            .expect("textured GPU Scene fixture must create two textures");

        let mut scene = Scene::new();
        let left = scene.spawn_box(
            1.0,
            1.0,
            1.0,
            UnlitMaterial::new(Vec4::ONE).with_map(textures[0]),
            &assets,
        );
        scene.edit_node(left).set_position(-0.7, 0.0, 0.0);
        let right = scene.spawn_box(
            0.75,
            1.25,
            0.8,
            UnlitMaterial::new(Vec4::ONE).with_map(textures[1]),
            &assets,
        );
        scene.edit_node(right).set_position(0.7, 0.0, 0.0);
        scene.update_matrix_world();

        (assets, scene, textures)
    }

    fn spawn_test_morph_box(scene: &mut Scene, assets: &AssetServer) -> NodeHandle {
        spawn_test_morph_box_with_delta(scene, assets, Vec3::ZERO)
    }

    fn spawn_test_morph_box_with_delta(
        scene: &mut Scene,
        assets: &AssetServer,
        position_delta: Vec3,
    ) -> NodeHandle {
        spawn_test_morph_box_with_deltas(scene, assets, &[position_delta])
    }

    fn spawn_test_morph_box_with_deltas(
        scene: &mut Scene,
        assets: &AssetServer,
        position_deltas: &[Vec3],
    ) -> NodeHandle {
        assert!(!position_deltas.is_empty());
        let mut geometry = Geometry::new_box(1.0, 1.0, 1.0);
        let vertex_count = geometry
            .get_attribute("position")
            .expect("box position attribute missing")
            .count as usize;
        for &position_delta in position_deltas {
            geometry.add_morph_attribute(
                "position",
                Attribute::new_planar(&vec![position_delta; vertex_count], VertexFormat::Float32x3),
            );
        }
        geometry.build_morph_storage_buffers();
        assert!(geometry.has_morph_targets());
        let mesh_node = scene.spawn(geometry, PhysicalMaterial::new(Vec4::ONE), assets);
        scene
            .meshes
            .get_mut(mesh_node)
            .expect("morph mesh missing")
            .init_morph_targets(position_deltas.len() as u32, vertex_count as u32);
        mesh_node
    }

    #[cfg(feature = "debug_view")]
    fn rgb_energy(pixels: &[u8]) -> u64 {
        pixels
            .chunks_exact(4)
            .map(|pixel| u64::from(pixel[0]) + u64::from(pixel[1]) + u64::from(pixel[2]))
            .sum()
    }

    fn assert_local_light_buffers_unmaterialized(state: &RendererState) {
        let scene = &state.render_frame.extracted_scene;
        for (id, handle) in [
            (
                scene.local_light_metadata_buffer.id(),
                scene.local_light_metadata_buffer.gpu_handle(),
            ),
            (
                scene.local_light_storage_buffer.id(),
                scene.local_light_storage_buffer.gpu_handle(),
            ),
        ] {
            assert!(
                handle.is_none(),
                "pre-graph frame exit must not assign a local-light GPU handle"
            );
            assert!(
                state
                    .resource_manager
                    .get_gpu_buffer_by_cpu_id(id)
                    .is_none(),
                "pre-graph frame exit must not create a local-light physical buffer"
            );
        }
    }

    fn global_buffer_ids(state: &RendererState) -> [u64; 3] {
        [
            state.render_frame.render_state.uniforms().id(),
            state
                .render_frame
                .extracted_scene
                .environment_uniforms_buffer
                .id(),
            state
                .render_frame
                .extracted_scene
                .directional_light_storage_buffer
                .id(),
        ]
    }

    fn assert_global_state_unmaterialized(state: &RendererState, scene_id: u32) {
        for cpu_id in global_buffer_ids(state) {
            assert!(
                state
                    .resource_manager
                    .get_gpu_buffer_by_cpu_id(cpu_id)
                    .is_none(),
                "pre-graph frame exit must not create a Group 0 physical buffer"
            );
        }
        assert!(
            state
                .resource_manager
                .get_global_state(state.render_frame.render_state.id, scene_id)
                .is_none(),
            "pre-graph frame exit must not create a persistent Group 0 state"
        );
    }

    #[cfg(feature = "3dgs")]
    fn tiny_gaussian_asset() -> GaussianAsset {
        tiny_packed_gaussian_asset()
    }

    #[cfg(feature = "3dgs")]
    fn tiny_packed_gaussian_asset() -> GaussianAsset {
        let splat = GaussianPackedV1Splat::try_from_components(
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [1.0; 3],
            1.0,
        )
        .unwrap();
        let table = std::sync::Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let encoding = GaussianPageEncoding::MythPackedV1(
            GaussianPackedV1Page::new(vec![splat], table, None).unwrap(),
        );
        let page = GaussianPage::new(
            GaussianPageId::new(0),
            0,
            Vec3::splat(-0.5),
            Vec3::splat(0.5),
            0,
            encoding,
        )
        .unwrap();
        GaussianAsset::new(
            vec![page],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap()
    }

    #[cfg(feature = "3dgs")]
    fn two_page_unbatchable_gaussian_asset() -> GaussianAsset {
        let make_page = |page_index: u32, point_offset: u64, x: f32| {
            let splat = GaussianPackedV1Splat::try_from_components(
                [x, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0; 3],
                1.0,
            )
            .unwrap();
            // Distinct table owners deliberately keep the two CPU pages out
            // of the indexed PackedV1 batching fast path.
            let table = std::sync::Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
            let encoding = GaussianPageEncoding::MythPackedV1(
                GaussianPackedV1Page::new(vec![splat], table, None).unwrap(),
            );
            GaussianPage::new(
                GaussianPageId::new(page_index),
                point_offset,
                Vec3::splat(-1.0),
                Vec3::splat(1.0),
                0,
                encoding,
            )
            .unwrap()
        };
        GaussianAsset::new(
            vec![make_page(0, 0, -0.25), make_page(1, 1, 0.25)],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap()
    }

    #[cfg(feature = "3dgs")]
    fn tiny_codebook_q16_gaussian_asset() -> GaussianAsset {
        let tables = std::sync::Arc::new(
            GaussianCodebookQ16Tables::new(
                vec![0.0; 256],
                vec![0.0; 256],
                Vec::new(),
                Vec::new(),
                0,
                0,
            )
            .unwrap(),
        );
        let stream = vec![
            u32::from_le_bytes([0, 0, 0, 0]),
            u32::from_le_bytes([128, 128, 128, 252]),
            u32::from_le_bytes([0, 0, 0, 255]),
        ];
        let encoding = GaussianPageEncoding::CodebookQ16(
            GaussianCodebookQ16Page::new(vec![[0.0; 3]], stream, tables).unwrap(),
        );
        let page = GaussianPage::new(
            GaussianPageId::new(0),
            0,
            Vec3::splat(-0.5),
            Vec3::splat(0.5),
            0,
            encoding,
        )
        .unwrap();
        GaussianAsset::new(
            vec![page],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap()
    }

    #[cfg(feature = "3dgs")]
    fn codebook_q16_sh3_oracle_assets() -> (GaussianAsset, GaussianAsset) {
        const SH3_AC_COEFFICIENTS: usize = 15;
        const PALETTE_COUNT: usize = u16::MAX as usize + 1;

        let mut scale_codebook = vec![-2.0; 256];
        scale_codebook[1] = -2.0;
        scale_codebook[2] = -1.5;
        scale_codebook[3] = -2.5;
        let mut sh0_codebook = vec![0.0; 256];
        sh0_codebook[10] = 0.25;
        sh0_codebook[20] = 0.125;
        sh0_codebook[30] = -0.0625;
        let mut sh_n_codebook = vec![0.0; 256];
        for (index, value) in [
            (1, 0.03125),
            (2, -0.03125),
            (3, 0.015_625),
            (4, -0.015_625),
            (5, 0.007_812_5),
            (6, -0.007_812_5),
        ] {
            sh_n_codebook[index] = value;
        }
        let mut sh_centroids = vec![0; PALETTE_COUNT * SH3_AC_COEFFICIENTS];
        for (label, phase) in [(1usize, 0usize), (u16::MAX as usize, 1usize)] {
            for coefficient in 0..SH3_AC_COEFFICIENTS {
                let base = 1 + (coefficient + phase) % 6;
                sh_centroids[label * SH3_AC_COEFFICIENTS + coefficient] = u32::from_le_bytes([
                    base as u8,
                    (1 + base % 6) as u8,
                    (1 + (base + 1) % 6) as u8,
                    0,
                ]);
            }
        }
        let tables = std::sync::Arc::new(
            GaussianCodebookQ16Tables::new(
                scale_codebook,
                sh0_codebook,
                sh_n_codebook,
                sh_centroids,
                3,
                PALETTE_COUNT as u32,
            )
            .unwrap(),
        );
        let word = |bytes| u32::from_le_bytes(bytes);
        let mut stream = Vec::new();
        for (quaternion, opacity, label) in [
            ([96, 128, 160, 252], 255, 1_u16),
            ([112, 144, 176, 255], 255, u16::MAX),
            ([128, 128, 128, 252], 0, 1_u16),
        ] {
            stream.extend_from_slice(&[
                word([1, 2, 3, 0]),
                word(quaternion),
                word([10, 20, 30, opacity]),
                u32::from(label),
            ]);
        }
        let codebook_encoding = GaussianPageEncoding::CodebookQ16(
            GaussianCodebookQ16Page::new(
                vec![[-0.45, 0.0, 0.0], [0.45, 0.0, 0.0], [0.0, 0.0, 0.0]],
                stream,
                tables,
            )
            .unwrap(),
        );
        let packed_encoding = GaussianPageEncoding::MythPackedV1(
            codebook_encoding.transcode_to_myth_packed_v1().unwrap(),
        );
        let make_asset = |encoding| {
            GaussianAsset::new(
                vec![
                    GaussianPage::new(
                        GaussianPageId::new(0),
                        0,
                        Vec3::new(-0.5, 0.0, 0.0),
                        Vec3::new(0.5, 0.0, 0.0),
                        0,
                        encoding,
                    )
                    .unwrap(),
                ],
                GaussianSourceBasis::try_from_signed_axes([-1, 2, -3]).unwrap(),
                GaussianAssetSettings::default(),
            )
            .unwrap()
        };
        (make_asset(codebook_encoding), make_asset(packed_encoding))
    }

    #[expect(
        clippy::large_types_passed_by_value,
        reason = "Mirrors begin_frame's owned per-frame camera snapshot"
    )]
    fn render_frame(
        renderer: &mut Renderer,
        scene: &mut Scene,
        camera: RenderCamera,
        assets: &AssetServer,
        frame_index: u64,
    ) {
        renderer
            .begin_frame(
                scene,
                camera,
                assets,
                FrameTime {
                    time: frame_index as f32 / 60.0,
                    delta_time: 1.0 / 60.0,
                    frame_count: frame_index,
                },
            )
            .expect("frame composer must exist")
            .render();
    }

    #[test]
    fn gpu_scene_maintenance_is_zero_cost_until_armed_or_explicitly_requested() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();

        drop(
            renderer
                .begin_frame(&mut scene, make_camera(), &assets, FrameTime::default())
                .expect("fresh Off composer missing"),
        );
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert!(!state.gpu_scene_maintenance_armed);
            assert_eq!(state.gpu_scene_capacity.stats().attempts, 0);
        }

        renderer.request_rdg_retained_capacity_trim();
        drop(
            renderer
                .begin_frame(
                    &mut scene,
                    make_camera(),
                    &assets,
                    FrameTime {
                        frame_count: 1,
                        ..FrameTime::default()
                    },
                )
                .expect("explicit-maintenance composer missing"),
        );
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert!(!state.gpu_scene_maintenance_armed);
            assert_eq!(state.gpu_scene_capacity.stats().attempts, 1);
            assert!(!state.gpu_scene_capacity.has_queued_maintenance());
        }

        drop(
            renderer
                .begin_frame(
                    &mut scene,
                    make_camera(),
                    &assets,
                    FrameTime {
                        frame_count: 2,
                        ..FrameTime::default()
                    },
                )
                .expect("post-request Off composer missing"),
        );
        assert_eq!(
            renderer
                .context
                .as_ref()
                .expect("renderer state missing")
                .gpu_scene_capacity
                .stats()
                .attempts,
            1,
            "a consumed request must restore the pristine Off fast path"
        );

        renderer.set_gpu_driven_mode(GpuDrivenMode::Auto);
        drop(
            renderer
                .begin_frame(
                    &mut scene,
                    make_camera(),
                    &assets,
                    FrameTime {
                        time: f32::NAN,
                        frame_count: 3,
                        ..FrameTime::default()
                    },
                )
                .expect("Auto composer missing"),
        );
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert!(state.gpu_scene_maintenance_armed);
            assert_eq!(state.gpu_scene_capacity.stats().attempts, 2);
        }

        renderer.set_gpu_driven_mode(GpuDrivenMode::Off);
        drop(
            renderer
                .begin_frame(
                    &mut scene,
                    make_camera(),
                    &assets,
                    FrameTime {
                        time: 1.0,
                        frame_count: 4,
                        ..FrameTime::default()
                    },
                )
                .expect("armed Off composer missing"),
        );
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(state.gpu_scene_maintenance_armed);
        assert_eq!(
            state.gpu_scene_capacity.stats().attempts,
            3,
            "Off must continue aging state after a real GPU Scene attempt"
        );
    }

    #[test]
    fn abandoned_composer_is_transactional_across_diagnostics_assets_and_history() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let image_handle = assets.images.add(Image::new(
            8,
            8,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![192; 8 * 8 * 4]),
        ));
        let mut texture = Texture::new_2d(Some("Abandoned Frame Texture"), image_handle);
        texture.generate_mipmaps = true;
        let texture_handle = assets.textures.add(texture);
        let mesh_node = spawn_test_morph_box(&mut scene, &assets);
        let (geometry_handle, material_handle, morph_buffer_id) = {
            let mesh = scene.meshes.get_mut(mesh_node).expect("test mesh missing");
            mesh.set_morph_target_influence(0, 1.0);
            (mesh.geometry, mesh.material, mesh.morph_uniforms.id())
        };
        assets
            .materials
            .get(material_handle)
            .expect("test material missing")
            .as_physical()
            .expect("test material must be physical")
            .set_map(Some(texture_handle));
        let initial_pipeline_count = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .pipeline_cache
            .render_pipeline_count();

        let composer = renderer
            .begin_frame(
                &mut scene,
                make_camera(),
                &assets,
                FrameTime {
                    frame_count: 23,
                    ..FrameTime::default()
                },
            )
            .expect("frame composer missing");
        drop(composer);

        let diagnostics = renderer
            .latest_rdg_diagnostics()
            .expect("abandoned composer diagnostics missing");
        assert_eq!(diagnostics.renderer_frame(), Some(23));
        assert_eq!(diagnostics.outcome(), RdgAttemptOutcome::Abandoned);
        assert_eq!(diagnostics.phase(), RdgFramePhase::AwaitingRender);
        assert_eq!(diagnostics.declared_passes(), 0);
        assert_eq!(diagnostics.live_passes(), None);
        assert_eq!(diagnostics.prepared_passes(), 0);
        assert_eq!(diagnostics.executed_passes(), 0);
        assert!(!diagnostics.queue_submitted());
        assert_local_light_buffers_unmaterialized(
            renderer.context.as_ref().expect("renderer state missing"),
        );
        assert_global_state_unmaterialized(
            renderer.context.as_ref().expect("renderer state missing"),
            scene.id(),
        );
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(state.render_lists.opaque.is_empty());
        assert!(
            state
                .resource_manager
                .get_geometry(geometry_handle)
                .is_none()
        );
        assert!(
            state
                .resource_manager
                .get_material(material_handle)
                .is_none()
        );
        assert!(
            state
                .resource_manager
                .get_texture_image(texture_handle)
                .is_none()
        );
        assert!(
            state
                .resource_manager
                .get_gpu_buffer_by_cpu_id(morph_buffer_id)
                .is_none()
        );
        assert!(!state.mipmap_pass.generator_initialized());
        assert_eq!(state.prepass.cached_pipeline_count(), 0);
        assert_eq!(
            state.pipeline_cache.render_pipeline_count(),
            initial_pipeline_count
        );
        let unsubmitted = scene
            .meshes
            .get(mesh_node)
            .expect("test mesh missing")
            .morph_uniforms();
        assert!(unsubmitted.weights[0].x.abs() <= f32::EPSILON);
        drop(unsubmitted);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 24);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(
            state
                .resource_manager
                .get_geometry(geometry_handle)
                .is_some()
        );
        assert!(
            state
                .resource_manager
                .get_material(material_handle)
                .is_some()
        );
        assert!(
            state
                .resource_manager
                .get_texture_image(texture_handle)
                .expect("submitted texture missing")
                .mipmaps_submitted()
        );
        let submitted = state
            .render_frame
            .view_poses
            .morph_buffer(mesh_node)
            .expect("submitted view Morph pose missing")
            .read();
        assert!((submitted.weights[0].x - 1.0).abs() <= f32::EPSILON);
        assert!((submitted.prev_weights[0].x - 1.0).abs() <= f32::EPSILON);
    }

    #[test]
    fn after_submit_panic_preserves_submission_and_completes_remaining_hooks() {
        let mut renderer = Renderer::new(
            RendererInitConfig::default(),
            RendererSettings {
                path: RenderPath::BasicForward,
                gpu_driven: GpuDrivenMode::Off,
                ..RendererSettings::default()
            },
        );
        init_shared_headless_renderer(&mut renderer, 1, 1, None);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let completed_hooks = std::sync::atomic::AtomicUsize::new(0);
        let history_desc = TextureDesc::new_2d(
            1,
            1,
            crate::HDR_TEXTURE_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (history_set, history_plan) = {
            let histories = &mut renderer
                .context
                .as_mut()
                .expect("renderer state missing")
                .history_registry;
            let set = histories.create_set();
            (set, histories.plan_set(set, [history_desc], 1, false))
        };

        let render_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            renderer
                .begin_frame(
                    &mut scene,
                    make_camera(),
                    &assets,
                    FrameTime {
                        frame_count: 25,
                        ..FrameTime::default()
                    },
                )
                .expect("after-submit panic frame composer missing")
                .add_custom_pass(HookStage::AfterPostProcess, |graph, blackboard| {
                    let history = graph.import_persistent_texture(
                        "After_Submit_Panic_History",
                        history_plan.next[0],
                    );
                    graph.add_pass("Panicking_After_Submit", |builder| {
                        builder.write_texture(history);
                        (PanickingAfterSubmitTestRoot, ())
                    });
                    graph.add_pass("Observing_After_Submit", |builder| {
                        builder.read_texture(history);
                        builder.mark_side_effect();
                        (ObservingAfterSubmitTestRoot(&completed_hooks), ())
                    });
                    graph.register_history_commit(history_plan.commit, &[history]);
                    blackboard
                })
                .render();
        }));

        let panic_payload = render_result.expect_err("the original hook panic must resume");
        assert_eq!(
            panic_payload.downcast_ref::<&'static str>().copied(),
            Some("intentional after_submit integration-test panic"),
            "the Composer must resume the first hook's original panic payload"
        );
        assert_eq!(
            completed_hooks.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "a panicking hook must not strand later live-pass mirrors"
        );
        let diagnostics = renderer
            .latest_rdg_diagnostics()
            .expect("after-submit panic diagnostics missing");
        assert_eq!(diagnostics.renderer_frame(), Some(25));
        assert_eq!(
            diagnostics.outcome(),
            RdgAttemptOutcome::PostSubmitPublicationFailed(
                RdgPostSubmitPublicationFailure::AfterSubmitHookPanicked,
            )
        );
        assert!(diagnostics.queue_submitted());
        assert!(diagnostics.panicked());
        assert_eq!(diagnostics.phase(), RdgFramePhase::Complete);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert!(execution_contains_pass(state, "Panicking_After_Submit"));
            assert!(execution_contains_pass(state, "Observing_After_Submit"));
        }
        assert!(
            renderer
                .context
                .as_mut()
                .expect("renderer state missing")
                .history_registry
                .plan_set(history_set, [history_desc], 2, false)
                .valid,
            "graph-owned history must publish before after_submit hooks run"
        );
    }

    #[test]
    fn surface_acquisition_failure_does_not_advance_render_world_transform_history() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let mesh_node = scene.spawn_box(1.0, 1.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        let baseline_world = {
            let state = renderer.context.as_ref().expect("renderer state missing");
            let item = state
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .find(|item| item.node_handle == mesh_node)
                .expect("baseline render-world item missing");
            assert_eq!(item.prev_world_matrix, item.world_matrix);
            item.world_matrix
        };
        assert!(
            renderer
                .latest_rdg_diagnostics()
                .expect("baseline diagnostics missing")
                .queue_submitted()
        );

        scene.edit_node(mesh_node).set_position(2.0, 0.0, 0.0);
        scene.update_matrix_world();
        renderer
            .begin_frame(
                &mut scene,
                make_camera(),
                &assets,
                FrameTime {
                    frame_count: 1,
                    ..FrameTime::default()
                },
            )
            .expect("surface-failure frame composer missing")
            .with_forced_surface_acquisition_failure(RdgSurfaceAcquireFailure::Timeout)
            .render();

        let failed = renderer
            .latest_rdg_diagnostics()
            .expect("surface-failure diagnostics missing");
        assert_eq!(
            failed.outcome(),
            RdgAttemptOutcome::SurfaceAcquisitionFailed(RdgSurfaceAcquireFailure::Timeout)
        );
        assert!(!failed.queue_submitted());
        assert_eq!(failed.render_world().submitted_history_settled(), 0);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            let item = state
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .find(|item| item.node_handle == mesh_node)
                .expect("failed-frame render-world item missing");
            assert_eq!(item.prev_world_matrix, baseline_world);
            assert_ne!(item.world_matrix, baseline_world);
        }

        // The acquisition failure must not publish the moved transform. The
        // next extraction therefore still renders motion from the last frame
        // that actually reached queue submission.
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 2);
        let submitted = renderer
            .latest_rdg_diagnostics()
            .expect("recovery diagnostics missing");
        assert!(submitted.queue_submitted());
        assert_eq!(submitted.render_world().submitted_history_settled(), 0);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            let item = state
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .find(|item| item.node_handle == mesh_node)
                .expect("recovery render-world item missing");
            assert_eq!(item.prev_world_matrix, baseline_world);
            assert_ne!(item.world_matrix, baseline_world);
        }

        // Settlement is deliberately replayed at the next extraction, after
        // the submitted graph no longer borrows the render-world records.
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 3);
        let settled = renderer
            .latest_rdg_diagnostics()
            .expect("settlement diagnostics missing");
        assert!(settled.queue_submitted());
        assert_eq!(settled.render_world().submitted_history_settled(), 1);
        let state = renderer.context.as_ref().expect("renderer state missing");
        let item = state
            .render_frame
            .extracted_scene
            .render_items
            .iter()
            .find(|item| item.node_handle == mesh_node)
            .expect("settled render-world item missing");
        assert_eq!(item.prev_world_matrix, item.world_matrix);
        assert_ne!(item.world_matrix, baseline_world);

        let settled_world = item.world_matrix;
        scene.edit_node(mesh_node).set_position(4.0, 0.0, 0.0);
        scene.update_matrix_world();
        let abandoned = renderer
            .begin_frame(
                &mut scene,
                make_camera(),
                &assets,
                FrameTime {
                    time: 4.0 / 60.0,
                    delta_time: 1.0 / 60.0,
                    frame_count: 4,
                },
            )
            .expect("abandoned transform frame composer missing");
        drop(abandoned);

        let diagnostics = renderer
            .latest_rdg_diagnostics()
            .expect("abandoned transform diagnostics missing");
        assert_eq!(diagnostics.outcome(), RdgAttemptOutcome::Abandoned);
        assert!(!diagnostics.queue_submitted());
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            let item = state
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .find(|item| item.node_handle == mesh_node)
                .expect("abandoned-frame render-world item missing");
            assert_eq!(item.prev_world_matrix, settled_world);
            assert_ne!(item.world_matrix, settled_world);
        }

        // Dropping a fully composed CPU graph is the other unsubmitted-frame
        // boundary. It must preserve the same baseline and retained delta as
        // target acquisition failure.
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 5);
        let state = renderer.context.as_ref().expect("renderer state missing");
        let item = state
            .render_frame
            .extracted_scene
            .render_items
            .iter()
            .find(|item| item.node_handle == mesh_node)
            .expect("post-abandon render-world item missing");
        assert_eq!(item.prev_world_matrix, settled_world);
        assert_ne!(item.world_matrix, settled_world);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 6);
        let diagnostics = renderer
            .latest_rdg_diagnostics()
            .expect("post-abandon settlement diagnostics missing");
        assert_eq!(diagnostics.render_world().submitted_history_settled(), 1);
        let state = renderer.context.as_ref().expect("renderer state missing");
        let item = state
            .render_frame
            .extracted_scene
            .render_items
            .iter()
            .find(|item| item.node_handle == mesh_node)
            .expect("post-abandon settled render-world item missing");
        assert_eq!(item.prev_world_matrix, item.world_matrix);
        assert_ne!(item.world_matrix, settled_world);
    }

    #[test]
    fn pre_materialization_exits_publish_zero_work_and_preserve_warm_state() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();

        renderer
            .begin_frame(
                &mut scene,
                make_camera(),
                &assets,
                FrameTime {
                    frame_count: 31,
                    ..FrameTime::default()
                },
            )
            .expect("frame composer missing")
            .with_forced_surface_acquisition_failure(RdgSurfaceAcquireFailure::Timeout)
            .render();

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_global_state_unmaterialized(state, scene.id());
        assert_local_light_buffers_unmaterialized(state);
        let diagnostics = renderer
            .latest_rdg_diagnostics()
            .expect("surface-failure diagnostics missing");
        assert_eq!(
            diagnostics.outcome(),
            RdgAttemptOutcome::SurfaceAcquisitionFailed(RdgSurfaceAcquireFailure::Timeout)
        );
        assert_eq!(diagnostics.phase(), RdgFramePhase::AcquireTarget);
        assert!(diagnostics.declared_passes() > 0);
        assert!(diagnostics.live_passes().is_some());
        assert_eq!(diagnostics.prepared_passes(), 0);
        assert_eq!(diagnostics.executed_passes(), 0);
        assert_eq!(diagnostics.target(), None);
        assert!(!diagnostics.queue_submitted());

        let mut renderer = init_headless_renderer();
        let mut scene = Scene::new();
        renderer.size.0 += 1;
        renderer
            .begin_frame(
                &mut scene,
                make_camera(),
                &assets,
                FrameTime {
                    frame_count: 32,
                    ..FrameTime::default()
                },
            )
            .expect("frame composer missing")
            .render();
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_global_state_unmaterialized(state, scene.id());
        assert_local_light_buffers_unmaterialized(state);
        let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
        assert_eq!(
            diagnostics.outcome(),
            RdgAttemptOutcome::ResourceMaterializationFailed(
                RdgResourceMaterializationFailure::RenderTargetDescriptorDrift,
            )
        );
        assert_eq!(diagnostics.prepared_passes(), 0);
        assert_eq!(diagnostics.executed_passes(), 0);
        assert!(!diagnostics.queue_submitted());

        let mut renderer = init_headless_renderer();
        let mut scene = Scene::new();
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        let before = global_buffer_ids(renderer.context.as_ref().unwrap()).map(|cpu_id| {
            let gpu = renderer
                .context
                .as_ref()
                .unwrap()
                .resource_manager
                .get_gpu_buffer_by_cpu_id(cpu_id)
                .expect("warm global buffer missing");
            (gpu.id, gpu.last_uploaded_version, gpu.last_used_frame)
        });
        renderer.context.as_mut().unwrap().wgpu_ctx.headless_texture = None;
        renderer
            .begin_frame(
                &mut scene,
                make_camera(),
                &assets,
                FrameTime {
                    frame_count: 1,
                    ..FrameTime::default()
                },
            )
            .expect("frame composer missing")
            .render();
        let after = global_buffer_ids(renderer.context.as_ref().unwrap()).map(|cpu_id| {
            let gpu = renderer
                .context
                .as_ref()
                .unwrap()
                .resource_manager
                .get_gpu_buffer_by_cpu_id(cpu_id)
                .expect("warm global buffer missing after no-target attempt");
            (gpu.id, gpu.last_uploaded_version, gpu.last_used_frame)
        });
        assert_eq!(after, before);
        let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
        assert_eq!(diagnostics.outcome(), RdgAttemptOutcome::NoRenderTarget);
        assert_eq!(diagnostics.declared_passes(), 0);
        assert_eq!(diagnostics.live_passes(), None);
        assert_eq!(diagnostics.prepared_passes(), 0);
        assert_eq!(diagnostics.executed_passes(), 0);
        assert!(!diagnostics.queue_submitted());
    }

    fn local_light_storage_state(state: &RendererState) -> (u64, u64, u64, u64) {
        let cpu = &state
            .render_frame
            .extracted_scene
            .local_light_storage_buffer;
        let stamp = cpu.stamp();
        let gpu = state
            .resource_manager
            .get_gpu_buffer_by_cpu_id(stamp.id)
            .expect("local-light storage physical buffer missing");
        let logical_size = state
            .graph_storage
            .resources
            .iter()
            .find(|resource| resource.name == "Scene_Local_Lights")
            .expect("logical scene-light storage import missing")
            .buffer_desc()
            .logical_size;
        assert_eq!(logical_size, stamp.size as u64);
        assert_eq!(gpu.last_uploaded_version, stamp.version);
        (gpu.id, gpu.size, logical_size, stamp.version)
    }

    #[test]
    fn local_light_resize_reuses_physical_high_water_with_exact_logical_ranges() {
        let mut renderer = Renderer::new(
            RendererInitConfig::default(),
            RendererSettings {
                path: RenderPath::BasicForward,
                ..RendererSettings::default()
            },
        );
        init_shared_headless_renderer(&mut renderer, 128, 128, None);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let mut lights = (0..4)
            .map(|_| scene.add_light(Light::new_point(Vec3::ONE, 1.0, 100.0)))
            .collect::<Vec<_>>();

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        let four =
            local_light_storage_state(renderer.context.as_ref().expect("renderer state missing"));
        let element_size = std::mem::size_of::<myth_resources::uniforms::GpuLightStorage>() as u64;
        assert_eq!(four.2, 4 * element_size);

        for light in lights.drain(1..) {
            scene.remove_node(light);
        }
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);
        let one =
            local_light_storage_state(renderer.context.as_ref().expect("renderer state missing"));
        assert_eq!(one.2, element_size);
        assert_eq!(one.0, four.0, "shrinking must retain physical identity");
        assert_eq!(one.1, four.1, "shrinking must retain high-water capacity");

        lights.extend((0..3).map(|_| scene.add_light(Light::new_point(Vec3::ONE, 1.0, 100.0))));
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 2);
        let four_again =
            local_light_storage_state(renderer.context.as_ref().expect("renderer state missing"));
        assert_eq!(four_again.2, four.2);
        assert_eq!(four_again.0, four.0);
        assert_eq!(four_again.1, four.1);
        assert!(one.3 > four.3);
        assert!(four_again.3 > one.3);
    }

    fn published_pmrem_view_id(state: &RendererState, scene_id: u32) -> Option<u64> {
        state
            .environment_cache
            .published_pmrem_view(scene_id, &state.history_registry)
            .map(Tracked::id)
    }

    fn graph_contains_pass(state: &RendererState, name: &str) -> bool {
        state
            .graph_storage
            .passes
            .iter()
            .any(|pass| pass.name == name)
    }

    fn execution_contains_pass(state: &RendererState, name: &str) -> bool {
        state
            .graph_storage
            .execution_queue
            .iter()
            .any(|&index| state.graph_storage.passes[index].name == name)
    }

    #[test]
    fn force_on_gpu_only_lights_use_clustered_passes_and_material_pipeline() {
        use crate::graph::composer::GpuLightBuffers;
        use crate::graph::core::{BufferDesc, PrepareContext};
        use myth_resources::uniforms::LightBufferMetadata;

        // Supply a valid GPU light list through the public injection seam,
        // without adding a CPU light that could accidentally enable clustering.
        struct GpuOnlyLightFixture(GpuLightBuffers);

        impl PassNode<'_> for GpuOnlyLightFixture {
            fn prepare(&mut self, ctx: &mut PrepareContext<'_>) {
                let metadata = LightBufferMetadata {
                    total_light_count: 1,
                    active_local_light_count: 1,
                    ..Default::default()
                };
                let light = GpuLightStorage {
                    color: Vec3::ONE,
                    intensity: 10.0,
                    position: Vec3::new(0.0, 0.0, 2.0),
                    range: 5.0,
                    decay: 2.0,
                    light_type: 1,
                    shadow_layer_index: -1,
                    point_shadow_index: -1,
                    ..Default::default()
                };
                ctx.write_buffer(self.0.light_metadata, 0, bytemuck::bytes_of(&metadata));
                ctx.write_buffer(self.0.light_storage, 0, bytemuck::bytes_of(&light));
                ctx.write_buffer(
                    self.0.indirect_count_buffer.unwrap(),
                    0,
                    bytemuck::bytes_of(&1_u32),
                );
            }

            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}
        }

        let mut renderer = Renderer::new(
            RendererInitConfig::default(),
            RendererSettings {
                path: RenderPath::HighFidelity,
                gpu_driven: GpuDrivenMode::Off,
                clustered_shading: ClusteredShadingMode::ForceOn,
                ..Default::default()
            },
        );
        init_shared_headless_renderer(&mut renderer, 128, 128, Some(PixelFormat::Rgba8Unorm));
        let context = &renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx;
        eprintln!(
            "G10_FORCE_ON_CAP supported=true adapter={:?} features={:?}",
            context.adapter_info(),
            context.device.features()
        );
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene
            .background
            .set_mode(BackgroundMode::Color(Vec4::new(0.0, 0.0, 0.0, 1.0)));
        scene.environment.ambient = Vec3::ZERO;
        scene.bloom.enabled = false;
        scene.ssao.enabled = false;
        scene.ssgi.enabled = false;
        scene.ssr.enabled = false;
        scene.spawn_box(1.0, 1.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);
        scene.update_matrix_world();

        // One existing journey now also checks actual shading and reuse.
        // Delay path assertions until all readbacks have been collected: the
        // old non-clustered fallback can still illuminate the object, so a RED
        // path failure must not be mislabeled as an image failure.
        let mut images = Vec::new();
        let mut observed_paths = Vec::new();
        for (frame, injected) in [true, false, true].into_iter().enumerate() {
            renderer
                .begin_frame(
                    &mut scene,
                    make_camera(),
                    &assets,
                    FrameTime {
                        frame_count: frame as u64,
                        ..Default::default()
                    },
                )
                .expect("GPU-only frame composer missing")
                .inject_gpu_local_lights(move |ctx| {
                    if !injected {
                        return None;
                    }
                    Some(ctx.graph.add_pass("GPU_Only_Light_Fixture", |builder| {
                        let storage_usage =
                            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                        let buffers = GpuLightBuffers {
                            light_metadata: builder.create_buffer(
                                "GPU_Only_Metadata",
                                BufferDesc::new(
                                    std::mem::size_of::<LightBufferMetadata>() as u64,
                                    storage_usage | wgpu::BufferUsages::UNIFORM,
                                ),
                            ),
                            light_storage: builder.create_buffer(
                                "GPU_Only_Light",
                                BufferDesc::new(
                                    std::mem::size_of::<GpuLightStorage>() as u64,
                                    storage_usage,
                                ),
                            ),
                            indirect_count_buffer: Some(builder.create_buffer(
                                "GPU_Only_Count",
                                BufferDesc::new(4, storage_usage),
                            )),
                        };
                        (GpuOnlyLightFixture(buffers), buffers)
                    }))
                })
                .render();

            let state = renderer.context.as_ref().expect("renderer state missing");
            state
                .wgpu_ctx
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("GPU-only clustered frame did not complete");
            assert_eq!(state.render_frame.extracted_scene.local_light_count(), 0);
            let cpu_variant = state
                .render_frame
                .extracted_scene
                .scene_variants
                .contains(SceneFeatures::USE_CLUSTERED_SHADING);
            let cluster_passes = ["Cluster_Light_View_Pass", "Cluster_Cull_Pass"]
                .iter()
                .all(|name| execution_contains_pass(state, name));
            let injection_live = execution_contains_pass(state, "GPU_Only_Light_Fixture");
            let dispatch_args_live = execution_contains_pass(state, "Cluster_Light_Dispatch_Args");
            let merged = execution_contains_pass(state, "Merge_Local_Lights");
            let keys: Vec<_> = state.pipeline_cache.fast_pipeline_keys().collect();
            let material_pipeline = !keys.is_empty()
                && keys.iter().all(|&(key, forward_depth)| {
                    key.scene_variants
                        .contains(SceneFeatures::USE_CLUSTERED_SHADING)
                        && state
                            .pipeline_cache
                            .get_scene_pipeline_fast(key, forward_depth)
                            .is_some()
                });
            observed_paths.push((
                cpu_variant,
                cluster_passes,
                material_pipeline,
                injection_live,
                dispatch_args_live,
                merged,
            ));
            let diagnostics = renderer
                .latest_rdg_diagnostics()
                .expect("diagnostics missing");
            assert!(diagnostics.queue_submitted());
            assert_eq!(diagnostics.outcome(), RdgAttemptOutcome::Submitted);
            eprintln!(
                "G10_FORCE_ON_FRAME frame={frame} injected={injected} cpu_local_lights=0 cpu_variant={cpu_variant} cluster_passes={cluster_passes} material_pipeline={material_pipeline} queue_submitted={} outcome={:?}",
                diagnostics.queue_submitted(),
                diagnostics.outcome()
            );
            // readback_pixels submits one separate copy command buffer. Three
            // rendered frames therefore mean six queue submissions in total.
            let pixels = renderer
                .readback_pixels()
                .expect("GPU-only light readback failed");
            assert_eq!(pixels.len(), 128 * 128 * 4);
            let energy: u64 = pixels
                .chunks_exact(4)
                .map(|pixel| u64::from(pixel[0]) + u64::from(pixel[1]) + u64::from(pixel[2]))
                .sum();
            eprintln!(
                "G10_FORCE_ON_IMAGE frame={frame} bytes={} rgb_energy={energy}",
                pixels.len()
            );
            images.push(pixels);
        }

        // Adapter-local on/off controls, no brittle exact color snapshot.
        // Both injected frames must restore visible illumination after a
        // submitted empty-light frame, without a CPU light enabling the path.
        for lit_frame in [0, 2] {
            let changed = images[lit_frame]
                .chunks_exact(4)
                .zip(images[1].chunks_exact(4))
                .filter(|(lit, dark)| {
                    let lit_sum = u16::from(lit[0]) + u16::from(lit[1]) + u16::from(lit[2]);
                    let dark_sum = u16::from(dark[0]) + u16::from(dark[1]) + u16::from(dark[2]);
                    lit_sum > dark_sum + 9
                })
                .count();
            eprintln!(
                "G10_FORCE_ON_IMAGE_COMPARE lit_frame={lit_frame} control_frame=1 brighter_pixels={changed}"
            );
            assert!(
                changed > 64,
                "GPU-only injected light must illuminate the mesh after removal/reuse; frame {lit_frame}, brighter pixels {changed}"
            );
        }
        // Source 86cd6325's actual ForceOn contract, after image evidence.
        // This is the expected RED on the old CPU-count gate; the fallback
        // image can remain correct while the forced execution path is wrong.
        for (
            frame,
            (
                cpu_variant,
                cluster_passes,
                material_pipeline,
                injection_live,
                dispatch_args_live,
                merged,
            ),
        ) in observed_paths.into_iter().enumerate()
        {
            let injected = frame != 1;
            assert!(cpu_variant, "ForceOn lost its CPU feature at frame {frame}");
            assert!(
                cluster_passes,
                "ForceOn omitted real cluster execution at frame {frame}"
            );
            assert!(
                material_pipeline,
                "the physical material did not compile its clustered variant at frame {frame}"
            );
            assert_eq!(
                injection_live, injected,
                "injected producer liveness at frame {frame}"
            );
            assert_eq!(
                dispatch_args_live, injected,
                "indirect cluster dispatch args at frame {frame}"
            );
            assert!(!merged, "zero CPU lights must not request a CPU/GPU merge");
        }
        eprintln!(
            "G10_FORCE_ON_DONE rendered_frames=3 readback_images=3 render_submissions=3 readback_copy_submissions=3"
        );
    }

    fn helper_test_batch() -> myth_gizmos::HelperBatch {
        let mut batch = myth_gizmos::HelperBatch::default();
        batch.quad(
            [
                Vec3::new(-0.5, -0.5, 0.0),
                Vec3::new(0.5, -0.5, 0.0),
                Vec3::new(0.5, 0.5, 0.0),
                Vec3::new(-0.5, 0.5, 0.0),
            ],
            Vec4::new(1.0, 0.75, 0.18, 0.04),
        );
        batch.line(
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec4::new(1.0, 0.0, 0.0, 0.5),
            16.0,
        );
        batch
    }

    #[test]
    fn scene_helpers_obey_reverse_z_and_msaa_without_changing_overlay_or_capture() {
        use myth_gizmos::{HelperBatch, HelperDepthMode};
        for path in [RenderPath::BasicForward, RenderPath::HighFidelity] {
            for aa in [AntiAliasingMode::None, AntiAliasingMode::msaa()] {
                let mut renderer = init_headless_gpu_renderer(path, GpuDrivenMode::Off);
                let assets = AssetServer::new();
                let mut scene = Scene::new();
                scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(Vec4::ONE), &assets);
                let mut camera = make_camera();
                camera.aa_mode = aa;
                render_frame(&mut renderer, &mut scene, camera, &assets, 0);
                let baseline = renderer.readback_pixels().unwrap();
                let center = (64 * 128 + 64) * 4;
                let mut behind = HelperBatch {
                    depth_mode: HelperDepthMode::Scene,
                    ..Default::default()
                };
                behind.line(
                    Vec3::new(-2.0, 0.0, -1.0),
                    Vec3::new(2.0, 0.0, -1.0),
                    Vec4::new(1.0, 0.0, 0.0, 1.0),
                    8.0,
                );
                scene.replace_helper_batches(vec![behind.clone()]);
                render_frame(&mut renderer, &mut scene, camera, &assets, 1);
                let hidden = renderer.readback_pixels().unwrap();
                assert_eq!(
                    &hidden[center..center + 4],
                    &baseline[center..center + 4],
                    "opaque cube must occlude rear helper in {path:?}/{aa:?}"
                );
                assert!(
                    hidden
                        .chunks_exact(4)
                        .any(|pixel| pixel[0] > 220 && pixel[1] < 10 && pixel[2] < 10),
                    "unobstructed portions of the rear line must still render"
                );
                let mut front = HelperBatch {
                    depth_mode: HelperDepthMode::Scene,
                    ..Default::default()
                };
                front.point(Vec3::new(0.0, 0.0, 2.0), Vec4::new(0.0, 1.0, 0.0, 1.0), 8.0);
                scene.replace_helper_batches(vec![behind.clone(), front]);
                render_frame(&mut renderer, &mut scene, camera, &assets, 2);
                let near = renderer.readback_pixels().unwrap();
                assert!(
                    near[center + 1] > 220 && near[center] < 10,
                    "near helper must pass reverse-Z comparison in {path:?}/{aa:?}"
                );
                let mut overlay = HelperBatch::default();
                overlay.point(
                    Vec3::new(0.0, 0.0, -3.0),
                    Vec4::new(0.0, 0.0, 1.0, 1.0),
                    8.0,
                );
                scene.replace_helper_batches(vec![overlay, behind]);
                let request = renderer.request_frame_readback().unwrap();
                render_frame(&mut renderer, &mut scene, camera, &assets, 3);
                let presented = renderer.readback_pixels().unwrap();
                assert!(
                    presented[center + 2] > 220 && presented[center] < 10,
                    "overlay handles must ignore opaque scene depth"
                );
                renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .wgpu_ctx
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                let clean = renderer.try_take_frame_readback(request).unwrap().unwrap();
                assert_eq!(
                    clean.pixels, baseline,
                    "scene-depth helpers outside the cube and overlay handles must stay outside clean scene capture"
                );
            }
        }
    }

    #[test]
    fn helper_quad_is_double_sided_and_clips_across_eye_and_near_planes() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let mut frame = 0;
        // Camera is at (0,0,5), looking towards -Z. Every case covers the
        // viewport, including when all corners are off screen or two are behind
        // the eye. Do not discard such faces because their center/corners fail
        // ordinary point projection.
        for corners in [
            [
                Vec3::new(-10.0, -10.0, 4.8),
                Vec3::new(10.0, -10.0, 4.8),
                Vec3::new(10.0, 10.0, 4.8),
                Vec3::new(-10.0, 10.0, 4.8),
            ],
            [
                Vec3::new(-1.0, -1.0, 3.5),
                Vec3::new(1.0, -1.0, 5.5),
                Vec3::new(1.0, 1.0, 5.5),
                Vec3::new(-1.0, 1.0, 3.5),
            ],
        ] {
            let mut previous = None;
            for corners in [corners, [corners[3], corners[2], corners[1], corners[0]]] {
                let mut batch = myth_gizmos::HelperBatch::default();
                batch.quad(corners, Vec4::new(1.0, 0.0, 0.0, 0.12));
                scene.replace_helper_batches(vec![batch]);
                render_frame(&mut renderer, &mut scene, make_camera(), &assets, frame);
                frame += 1;
                let pixels = renderer.readback_pixels().unwrap();
                assert!(
                    pixels
                        .chunks_exact(4)
                        .all(|p| p[0] > 30 && p[0] < 150 && p[1] == 0 && p[2] == 0),
                    "clipped face must cover the viewport once, with no opaque patch or diagonal seam"
                );
                if let Some(previous) = previous {
                    assert_eq!(
                        pixels, previous,
                        "back face must remain visible from inside the box"
                    );
                }
                previous = Some(pixels);
            }
        }
    }

    #[test]
    fn helper_surface_uses_private_nearest_depth_and_keeps_overlay_above_it() {
        use myth_gizmos::{HelperBatch, HelperDepthMode};
        for path in [RenderPath::BasicForward, RenderPath::HighFidelity] {
            let mut renderer = init_headless_gpu_renderer(path, GpuDrivenMode::Off);
            let assets = AssetServer::new();
            let mut scene = Scene::new();
            let quad = |z| {
                [
                    Vec3::new(-1.0, -1.0, z),
                    Vec3::new(1.0, -1.0, z),
                    Vec3::new(1.0, 1.0, z),
                    Vec3::new(-1.0, 1.0, z),
                ]
            };
            let mut near = HelperBatch {
                depth_mode: HelperDepthMode::Surface,
                ..Default::default()
            };
            near.quad(quad(1.0), Vec4::new(1.0, 0.0, 0.0, 0.2));
            let mut far = HelperBatch {
                depth_mode: HelperDepthMode::Surface,
                ..Default::default()
            };
            far.quad(quad(0.0), Vec4::new(0.0, 0.0, 1.0, 0.6));
            scene.replace_helper_batches(vec![near.clone()]);
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
            let baseline = renderer.readback_pixels().unwrap();
            let center = (64 * 128 + 64) * 4;
            assert!(baseline[center] > 50 && baseline[center + 2] == 0);
            for (frame, batches) in [
                vec![near.clone(), far.clone()],
                vec![far.clone(), near.clone()],
            ]
            .into_iter()
            .enumerate()
            {
                scene.replace_helper_batches(batches);
                render_frame(
                    &mut renderer,
                    &mut scene,
                    make_camera(),
                    &assets,
                    frame as u64 + 1,
                );
                let pixels = renderer.readback_pixels().unwrap();
                assert_eq!(
                    &pixels[center..center + 4],
                    &baseline[center..center + 4],
                    "rear surface must not accumulate alpha in {path:?}"
                );
            }
            let mut overlay = HelperBatch::default();
            overlay.point(
                Vec3::new(0.0, 0.0, -2.0),
                Vec4::new(0.0, 1.0, 0.0, 1.0),
                8.0,
            );
            scene.replace_helper_batches(vec![overlay, near, far]);
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 3);
            let pixels = renderer.readback_pixels().unwrap();
            assert!(
                pixels[center + 1] > 200 && pixels[center] < 10,
                "interactive overlay must ignore private depth"
            );
            let request = renderer.request_frame_readback().unwrap();
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 4);
            renderer
                .context
                .as_ref()
                .unwrap()
                .wgpu_ctx
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let capture = renderer.try_take_frame_readback(request).unwrap().unwrap();
            assert!(
                capture.pixels[center..center + 3].iter().all(|v| *v == 0),
                "private surfaces and overlays must not enter clean captures"
            );
            scene.replace_helper_batches(Vec::new());
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 5);
            assert!(!graph_contains_pass(
                renderer.context.as_ref().unwrap(),
                "Helper_Overlay"
            ));
        }
    }

    #[test]
    fn retained_helper_surface_draws_meshes_and_preserves_geometry_across_style_changes() {
        use myth_gizmos::{HelperBatch, HelperMeshFace, HelperMeshInstance, RetainedHelperMesh};
        for path in [RenderPath::BasicForward, RenderPath::HighFidelity] {
            let mut renderer = init_headless_gpu_renderer(path, GpuDrivenMode::Off);
            let assets = AssetServer::new();
            let mut scene = Scene::new();
            let mesh = RetainedHelperMesh::new(vec![HelperMeshFace {
                origin: [-1.0, -1.0, 0.0, 0.0],
                edge_u: [2.0, 0.0, 0.0, 0.0],
                edge_v: [0.0, 2.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0, 0.0],
            }])
            .unwrap();
            let mut instance = HelperMeshInstance {
                mesh,
                transform: Mat4::IDENTITY,
                color: Vec4::new(1.0, 0.0, 0.0, 0.3),
                wireframe: false,
                line_width: 2.0,
            };
            let batch = |instance| HelperBatch {
                meshes: vec![instance],
                ..Default::default()
            };
            scene.replace_helper_batches(vec![batch(instance.clone())]);
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
            let surface = renderer.readback_pixels().unwrap();
            let center = (64 * 128 + 64) * 4;
            assert!(
                surface[center] > 40 && surface[center + 1] == 0,
                "retained surface must fill its interior"
            );
            let stamps = renderer
                .context
                .as_ref()
                .unwrap()
                .helper_mesh_pass
                .geometry_stamps();
            assert_eq!(stamps.len(), 1);
            let gpu_stamp = |renderer: &Renderer| {
                let gpu = renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .resource_manager
                    .get_gpu_buffer_by_cpu_id(stamps[0].id)
                    .unwrap();
                (gpu.id, gpu.last_uploaded_version)
            };
            let uploaded = gpu_stamp(&renderer);
            instance.wireframe = true;
            instance.color = Vec4::new(0.0, 1.0, 0.0, 0.5);
            scene.replace_helper_batches(vec![batch(instance.clone())]);
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);
            let wire = renderer.readback_pixels().unwrap();
            assert_eq!(
                &wire[center..center + 3],
                &[0, 0, 0],
                "wireframe must not fill the interior or show a diagonal"
            );
            assert!(wire.chunks_exact(4).any(|p| p[1] > 40));
            assert_eq!(
                renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .helper_mesh_pass
                    .geometry_stamps(),
                stamps
            );
            assert_eq!(
                gpu_stamp(&renderer),
                uploaded,
                "style changes must not re-upload immutable geometry"
            );
            instance.transform = Mat4::from_translation(Vec3::new(0.1, 0.0, 0.0));
            instance.wireframe = false;
            scene.replace_helper_batches(vec![batch(instance)]);
            let capture = renderer.request_frame_readback().unwrap();
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 2);
            renderer
                .context
                .as_ref()
                .unwrap()
                .wgpu_ctx
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let capture = renderer.try_take_frame_readback(capture).unwrap().unwrap();
            assert!(capture.pixels[center..center + 3].iter().all(|v| *v == 0));
            assert_eq!(
                gpu_stamp(&renderer),
                uploaded,
                "TRS must not re-upload immutable geometry"
            );
            scene.replace_helper_batches(vec![]);
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 3);
            assert!(
                renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .helper_mesh_pass
                    .geometry_stamps()
                    .is_empty()
            );
        }
    }

    #[test]
    fn helper_overlay_shader_preserves_scene_and_excludes_one_shot_capture() {
        for (path, aa_mode) in [
            (RenderPath::BasicForward, AntiAliasingMode::None),
            (RenderPath::HighFidelity, AntiAliasingMode::msaa_fxaa()),
            (RenderPath::HighFidelity, AntiAliasingMode::taa_fxaa()),
        ] {
            let mut renderer = init_headless_gpu_renderer(path, GpuDrivenMode::Off);
            let assets = AssetServer::new();
            let mut scene = Scene::new();
            scene
                .background
                .set_mode(BackgroundMode::Color(Vec4::new(0.02, 0.1, 0.4, 1.0)));
            let mut camera = make_camera();
            camera.aa_mode = aa_mode;
            render_frame(&mut renderer, &mut scene, camera, &assets, 0);
            let baseline = renderer.readback_pixels().unwrap();

            scene.replace_helper_batches(vec![helper_test_batch()]);
            // No capture consumer: exercise the Present-folded path and its
            // load-preserving overlay on an already initialized surface.
            render_frame(&mut renderer, &mut scene, camera, &assets, 1);
            let without_capture = renderer.readback_pixels().unwrap();
            let center = (64 * 128 + 64) * 4;
            assert!(
                without_capture[center] > baseline[center] + 30,
                "{path:?}: helper shader did not draw red"
            );
            assert!(
                without_capture[center + 2] < baseline[center + 2],
                "{path:?}: straight-alpha helper did not blend"
            );
            assert_eq!(
                &without_capture[..4],
                &baseline[..4],
                "{path:?}: overlay lost the scene underneath"
            );

            let request = renderer.request_frame_readback().unwrap();
            let after_called = std::cell::Cell::new(false);
            renderer
                .begin_frame(
                    &mut scene,
                    camera,
                    &assets,
                    FrameTime {
                        frame_count: 2,
                        ..Default::default()
                    },
                )
                .unwrap()
                .add_custom_pass(HookStage::AfterPostProcess, |_graph, blackboard| {
                    after_called.set(true);
                    blackboard
                })
                .render();
            assert!(
                after_called.get(),
                "custom UI must observe the helper output"
            );

            let state = renderer.context.as_ref().unwrap();
            let position = |name: &str| {
                state
                    .graph_storage
                    .execution_queue
                    .iter()
                    .position(|&i| state.graph_storage.passes[i].name == name)
                    .unwrap_or_else(|| panic!("{path:?}: {name} must execute"))
            };
            assert!(position("Frame_Capture_Pass") < position("Helper_Overlay"));
            assert!(position("Present_Pass") < position("Helper_Overlay"));
            if path == RenderPath::HighFidelity {
                assert!(position("ToneMap_Pass") < position("Helper_Overlay"));
                assert!(position("FXAA_Pass") < position("Helper_Overlay"));
                if aa_mode.is_taa() {
                    assert!(position("TAA_Resolve") < position("Helper_Overlay"));
                }
            } else {
                assert!(position("SimpleForward_Pass") < position("Helper_Overlay"));
            }
            let helper_index = state
                .graph_storage
                .passes
                .iter()
                .position(|pass| pass.name == "Helper_Overlay")
                .unwrap();
            let reads = state.graph_storage.pass_reads(helper_index);
            assert_eq!(
                reads.len(),
                1,
                "always-visible helpers must not read scene depth/history"
            );
            state
                .wgpu_ctx
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();

            let captured = renderer.try_take_frame_readback(request).unwrap().unwrap();
            let presented = renderer.readback_pixels().unwrap();
            assert!(
                captured
                    .pixels
                    .iter()
                    .zip(&baseline)
                    .all(|(&a, &b)| a.abs_diff(b) <= 1),
                "{path:?}: helpers leaked into the clean capture or TAA history"
            );
            assert_eq!(
                presented, without_capture,
                "{path:?}: capture changed terminal helper pixels"
            );

            scene.clear_helper_batches();
            render_frame(&mut renderer, &mut scene, camera, &assets, 3);
            let cleared = renderer.readback_pixels().unwrap();
            assert!(
                cleared
                    .iter()
                    .zip(&baseline)
                    .all(|(&a, &b)| a.abs_diff(b) <= 1),
                "{path:?}: helpers left temporal feedback after removal"
            );
        }
    }

    #[test]
    fn helper_overlay_uses_same_frame_clean_camera_and_refreshes_uploaded_geometry() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.replace_helper_batches(vec![helper_test_batch()]);
        let mut camera = make_taa_camera();
        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        let clean = renderer.readback_pixels().unwrap();

        camera.projection_matrix.w_axis.x += 0.75;
        camera.view_projection_matrix = camera.projection_matrix * camera.view_matrix;
        camera.jitter = Vec2::new(0.75, 0.0);
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        assert_eq!(
            renderer.readback_pixels().unwrap(),
            clean,
            "TAA jitter must not move helper pixels"
        );

        // A real clean-camera change must take effect in the very next frame.
        camera.view_matrix = Mat4::from_translation(Vec3::new(0.0, -1.0, -5.0));
        camera.position = glam::Vec3A::new(0.0, 1.0, 5.0);
        camera.view_projection_matrix = camera.projection_matrix * camera.view_matrix;
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        let moved = renderer.readback_pixels().unwrap();
        let center = (64 * 128 + 64) * 4;
        assert_eq!(&moved[center..center + 3], &[0, 0, 0]);
        assert!(
            moved.chunks_exact(4).any(|pixel| pixel[0] > 100),
            "updated helper geometry must still draw"
        );

        // Grow beyond the original allocation, proving storage-buffer
        // recreation also refreshes the retained bind group.
        scene.edit_helper_batches(|batches| {
            for i in 0..128 {
                let x = (i % 16) as f32 * 0.05;
                batches[0].point(Vec3::new(x, 1.0, 0.0), Vec4::new(0.0, 1.0, 0.0, 1.0), 4.0);
            }
        });
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        let grown = renderer.readback_pixels().unwrap();
        assert!(
            grown[center + 1] > 200,
            "grown helper storage must bind the recreated buffer"
        );
    }

    #[test]
    fn empty_disabled_and_culled_helpers_leave_gpu_state_cold() {
        for path in [RenderPath::BasicForward, RenderPath::HighFidelity] {
            let mut renderer = init_headless_gpu_renderer(path, GpuDrivenMode::Off);
            let assets = AssetServer::new();
            let mut scene = Scene::new();
            let mut disabled = helper_test_batch();
            disabled.enabled = false;
            let mut behind = myth_gizmos::HelperBatch::default();
            behind.line(
                Vec3::new(-1.0, 0.0, 10.0),
                Vec3::new(1.0, 0.0, 10.0),
                Vec4::ONE,
                4.0,
            );
            for (frame, batches) in [
                vec![],
                vec![myth_gizmos::HelperBatch::default()],
                vec![disabled],
                vec![behind],
            ]
            .into_iter()
            .enumerate()
            {
                scene.replace_helper_batches(batches);
                render_frame(
                    &mut renderer,
                    &mut scene,
                    make_camera(),
                    &assets,
                    frame as u64,
                );
                let state = renderer.context.as_ref().unwrap();
                assert!(!graph_contains_pass(state, "Helper_Overlay"));
                assert!(!state.helper_pass.is_materialized());
            }
        }
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn world_marker_layers_compile_and_bracket_gaussian_rendering() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.add(tiny_gaussian_asset());
        let atlas_image = assets.images.add(Image::new(
            8,
            8,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some([255_u8, 255, 255, 255].repeat(8 * 8)),
        ));
        let mut atlas_texture = Texture::new_2d(Some("WorldMarker Test Atlas"), atlas_image);
        atlas_texture.color_space = ColorSpace::Srgb;
        let atlas = assets.textures.add(atlas_texture);
        let mut scene = Scene::new();
        scene.add_gaussian_asset("marker-occlusion-cloud", cloud);
        // Empty transparent passes are culled; exercise the depth dependency
        // with a real transparent draw instead of relying on an empty pass.
        let glass =
            UnlitMaterial::new(Vec4::new(0.4, 0.7, 1.0, 0.5)).with_alpha_mode(AlphaMode::Blend);
        glass.set_depth_write(false);
        scene.spawn_box(1.0, 1.0, 1.0, glass, &assets);
        scene.update_matrix_world();
        let mut marker = WorldMarker::new(42, Vec3::ZERO, Vec2::splat(24.0));
        marker.color = Vec4::new(1.0, 0.1, 0.05, 1.0);
        scene.replace_world_marker_batches(vec![WorldMarkerBatch {
            atlas: Some(atlas),
            declutter: false,
            markers: vec![marker],
            ..Default::default()
        }]);
        scene.replace_helper_batches(vec![helper_test_batch()]);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        let state = renderer.context.as_ref().expect("renderer state missing");
        for pass in [
            "WorldMarker_Base",
            "GS_Render",
            "GS_Composite",
            "Transparent_Pass",
            "WorldMarker_Overlay",
            "Helper_Overlay",
        ] {
            assert!(execution_contains_pass(state, pass), "{pass} must execute");
        }
        let position = |name: &str| {
            state
                .graph_storage
                .execution_queue
                .iter()
                .position(|&index| state.graph_storage.passes[index].name == name)
                .unwrap_or_else(|| panic!("{name} missing from execution queue"))
        };
        assert!(position("WorldMarker_Base") < position("GS_Render"));
        assert!(position("GS_Composite") < position("WorldMarker_Overlay"));
        assert!(position("WorldMarker_Overlay") < position("Helper_Overlay"));
        let read_names = |pass_name: &str| {
            let pass_index = state
                .graph_storage
                .passes
                .iter()
                .position(|pass| pass.name == pass_name)
                .unwrap_or_else(|| panic!("{pass_name} missing from graph"));
            state
                .graph_storage
                .pass_reads(pass_index)
                .iter()
                .map(|read| state.graph_storage.resources[read.index() as usize].name)
                .collect::<Vec<_>>()
        };
        assert!(
            read_names("GS_Render").contains(&"WorldMarker_Base_Depth"),
            "Gaussian depth testing must consume the marker-active depth SSA version"
        );
        assert!(
            read_names("GS_Composite").contains(&"WorldMarker_Base_Color"),
            "Gaussian compositing must relay marker Base colour"
        );
        assert!(
            read_names("Transparent_Pass").contains(&"WorldMarker_Base_Depth"),
            "transparent rendering must consume the exact marker-active depth SSA version"
        );
        assert!(
            read_names("WorldMarker_Overlay").contains(&"Surface_Present"),
            "the load-preserving overlay must consume a materialized surface version"
        );
        assert_eq!(
            read_names("Helper_Overlay"),
            ["WorldMarker_Overlay_Color"],
            "editing helpers must preserve markers without reading Gaussian depth"
        );
        assert!(
            state.resource_manager.get_texture_image(atlas).is_some(),
            "the live marker atlas must use the graph-owned asset texture path"
        );
    }

    #[test]
    fn world_markers_fall_back_to_one_full_opacity_layer_in_basic_forward() {
        let mut renderer = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.replace_world_marker_batches(vec![WorldMarkerBatch {
            markers: vec![WorldMarker::new(7, Vec3::ZERO, Vec2::splat(24.0))],
            ..Default::default()
        }]);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(!graph_contains_pass(state, "WorldMarker_Base"));
        assert!(execution_contains_pass(state, "WorldMarker_Overlay"));
    }

    #[test]
    fn basic_forward_downgrades_taa_before_extract_and_does_not_plan_history() {
        let mut renderer = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let requested_camera = make_taa_camera();
        assert!(requested_camera.aa_mode.is_taa());
        assert_ne!(requested_camera.jitter, Vec2::ZERO);
        assert!(
            !requested_camera
                .projection_matrix
                .abs_diff_eq(requested_camera.unjittered_projection, 1.0e-7),
            "the regression fixture must carry a genuinely jittered projection"
        );

        render_frame(&mut renderer, &mut scene, requested_camera, &assets, 0);

        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            let uniforms = state.render_frame.render_state.uniforms().read();
            assert_eq!(uniforms.jitter, Vec2::ZERO);
            assert!(
                uniforms
                    .projection_matrix
                    .abs_diff_eq(requested_camera.unjittered_projection, 1.0e-7),
                "BasicForward must rasterize with the clean projection"
            );
            assert!(
                uniforms.view_projection.abs_diff_eq(
                    requested_camera.unjittered_projection * requested_camera.view_matrix,
                    1.0e-7,
                ),
                "BasicForward must publish a clean view-projection snapshot"
            );
            assert!(execution_contains_pass(state, "SimpleForward_Pass"));
            for pass in [
                "Pre_Pass",
                "TAA_Resolve",
                "CAS_Pass",
                "ToneMap_Pass",
                "FXAA_Pass",
            ] {
                assert!(
                    !graph_contains_pass(state, pass),
                    "BasicForward must not declare unsupported pass {pass}"
                );
            }
        }

        let state = renderer.context.as_mut().expect("renderer state missing");
        let retired = state
            .taa_pass
            .garbage_collect(&mut state.history_registry, u64::MAX, 0);
        assert_eq!(
            retired, 0,
            "BasicForward must not create or refresh a TAA history domain"
        );
    }

    #[cfg(feature = "debug_view")]
    #[test]
    fn debug_view_authority_survives_init_path_changes_and_explicit_clear() {
        use myth_scene::camera::DebugViewMode;

        let assert_rendered_mode = |renderer: &Renderer, expected: DebugViewMode| {
            assert_eq!(
                renderer
                    .latest_rdg_diagnostics()
                    .expect("frame diagnostics missing")
                    .outcome(),
                RdgAttemptOutcome::Submitted,
                "debug authority must be checked after an actual submission"
            );
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert_eq!(state.render_frame.render_state.debug_view_mode, expected);
            assert_eq!(
                state.render_frame.render_state.debug_view_scale.to_bits(),
                7.5_f32.to_bits()
            );
            assert_eq!(
                graph_contains_pass(state, "DebugView_Pass"),
                expected.is_post_process()
            );
            assert_eq!(
                execution_contains_pass(state, "DebugView_Pass"),
                expected.is_post_process()
            );
            let defines = &state.render_frame.extracted_scene.scene_defines;
            assert_eq!(
                defines.contains("DEBUG_VIEW_ALBEDO"),
                expected == DebugViewMode::Albedo
            );
            assert_eq!(
                defines.contains("DEBUG_VIEW_ROUGHNESS"),
                expected == DebugViewMode::Roughness
            );
        };
        let mut renderer = Renderer::new(
            RendererInitConfig::default(),
            RendererSettings {
                path: RenderPath::HighFidelity,
                gpu_driven: GpuDrivenMode::Off,
                ..RendererSettings::default()
            },
        );
        // The old setter silently discards configuration before initialization.
        renderer.set_debug_view_mode(DebugViewMode::Depth);
        init_shared_headless_renderer(&mut renderer, 128, 128, None);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.spawn_box(1.0, 1.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);
        scene.update_matrix_world();
        let mut camera = make_camera();
        camera.debug_view.mode = DebugViewMode::Albedo;
        camera.debug_view.custom_scale = 7.5;

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        assert_rendered_mode(&renderer, DebugViewMode::Depth);

        // An initialized setter must survive the next camera extraction too.
        renderer.set_debug_view_mode(DebugViewMode::Roughness);
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        assert_rendered_mode(&renderer, DebugViewMode::Roughness);

        renderer.set_render_path(RenderPath::BasicForward);
        renderer.set_debug_view_mode(DebugViewMode::Depth);
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        assert_rendered_mode(&renderer, DebugViewMode::None);
        renderer.set_render_path(RenderPath::HighFidelity);
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        assert_rendered_mode(&renderer, DebugViewMode::Depth);

        renderer.set_render_path(RenderPath::BasicForward);
        renderer.set_debug_view_mode(DebugViewMode::Roughness);
        render_frame(&mut renderer, &mut scene, camera, &assets, 4);
        assert_rendered_mode(&renderer, DebugViewMode::Roughness);
        renderer.set_render_path(RenderPath::HighFidelity);
        renderer.set_debug_view_mode(DebugViewMode::None);
        render_frame(&mut renderer, &mut scene, camera, &assets, 5);
        assert_rendered_mode(&renderer, DebugViewMode::None);

        // Clearing an explicit None restores incoming-camera authority.
        renderer.clear_debug_view_mode_override();
        render_frame(&mut renderer, &mut scene, camera, &assets, 6);
        assert_rendered_mode(&renderer, DebugViewMode::Albedo);
        renderer.set_debug_view_mode(DebugViewMode::Depth);
        render_frame(&mut renderer, &mut scene, camera, &assets, 7);
        assert_rendered_mode(&renderer, DebugViewMode::Depth);
        renderer.clear_debug_view_mode_override();
        render_frame(&mut renderer, &mut scene, camera, &assets, 8);
        assert_rendered_mode(&renderer, DebugViewMode::Albedo);
        assert_eq!(camera.debug_view.mode, DebugViewMode::Albedo);
        assert_eq!(camera.debug_view.custom_scale.to_bits(), 7.5_f32.to_bits());
    }

    #[cfg(feature = "debug_view")]
    #[test]
    fn cpu_main_pipeline_l1_canonicalizes_post_process_debug_modes() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.spawn_box(1.0, 1.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);
        let mut camera = make_camera();

        // Start cold in a post-process mode. This proves that both recipe
        // construction and the later cold-source matcher use the same
        // canonical key; a half-fix would reject the first pipeline request.
        camera.debug_view.mode = DebugViewMode::SsgiRaw;
        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        let baseline = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .pipeline_cache
            .fast_pipeline_count();
        assert!(baseline > 0, "the cold main pipeline was not published");
        assert!(execution_contains_pass(
            renderer.context.as_ref().expect("renderer state missing"),
            "Opaque_Pass"
        ));

        let mut frame_index = 1;
        for &mode in DebugViewMode::ALL {
            if mode.is_material_override() || mode == DebugViewMode::SsgiRaw {
                continue;
            }
            camera.debug_view.mode = mode;
            render_frame(&mut renderer, &mut scene, camera, &assets, frame_index);
            frame_index += 1;
            assert_eq!(
                renderer
                    .context
                    .as_ref()
                    .expect("renderer state missing")
                    .pipeline_cache
                    .fast_pipeline_count(),
                baseline,
                "post-process mode {mode:?} fragmented the main-material L1 cache"
            );
        }

        let mut expected = baseline;
        for mode in [
            DebugViewMode::Albedo,
            DebugViewMode::Roughness,
            DebugViewMode::Metalness,
        ] {
            camera.debug_view.mode = mode;
            render_frame(&mut renderer, &mut scene, camera, &assets, frame_index);
            frame_index += 1;
            expected += 1;
            assert_eq!(
                renderer
                    .context
                    .as_ref()
                    .expect("renderer state missing")
                    .pipeline_cache
                    .fast_pipeline_count(),
                expected,
                "material mode {mode:?} must retain its shader specialization"
            );
        }

        camera.debug_view.mode = DebugViewMode::None;
        render_frame(&mut renderer, &mut scene, camera, &assets, frame_index);
        assert_eq!(
            renderer
                .context
                .as_ref()
                .expect("renderer state missing")
                .pipeline_cache
                .fast_pipeline_count(),
            expected,
            "returning to the final image must reuse the original canonical entry"
        );
    }

    #[cfg(feature = "debug_view")]
    #[test]
    fn gpu_driven_main_pipeline_l1_canonicalizes_post_process_debug_modes() {
        let mut renderer =
            init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Required);
        if !renderer
            .gpu_driven_capabilities()
            .is_some_and(GpuDrivenCapabilities::supports_indirect_primitives)
        {
            return;
        }
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.spawn_box(1.0, 1.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);
        let mut camera = make_camera();
        camera.debug_view.mode = DebugViewMode::SsgiRaw;

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        let baseline = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .pipeline_cache
            .fast_pipeline_count();
        assert!(baseline > 0, "the GPU-driven main L1 was not published");
        let main = renderer
            .latest_rdg_diagnostics()
            .expect("RDG diagnostics missing")
            .scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
        assert_eq!(main.live_backend(), RdgSceneSubmissionBackend::GpuDriven);

        for (frame_index, mode) in [
            DebugViewMode::Depth,
            DebugViewMode::Normal,
            DebugViewMode::SsrResolved,
            DebugViewMode::None,
        ]
        .into_iter()
        .enumerate()
        {
            camera.debug_view.mode = mode;
            render_frame(
                &mut renderer,
                &mut scene,
                camera,
                &assets,
                frame_index as u64 + 1,
            );
            assert_eq!(
                renderer
                    .context
                    .as_ref()
                    .expect("renderer state missing")
                    .pipeline_cache
                    .fast_pipeline_count(),
                baseline,
                "GPU-driven post-process mode {mode:?} fragmented the main L1 cache"
            );
        }
    }

    #[test]
    fn high_fidelity_preserves_taa_and_builds_its_temporal_chain() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let requested_camera = make_taa_camera();

        render_frame(&mut renderer, &mut scene, requested_camera, &assets, 0);

        let state = renderer.context.as_ref().expect("renderer state missing");
        let uniforms = state.render_frame.render_state.uniforms().read();
        assert_eq!(uniforms.jitter, requested_camera.jitter);
        assert_eq!(
            uniforms.projection_matrix,
            requested_camera.projection_matrix
        );
        drop(uniforms);
        let pass_position = |name: &str| {
            state
                .graph_storage
                .execution_queue
                .iter()
                .position(|&index| state.graph_storage.passes[index].name == name)
                .unwrap_or_else(|| panic!("HighFidelity TAA must execute {name}"))
        };
        for pass in ["Pre_Pass", "TAA_Resolve", "CAS_Pass", "ToneMap_Pass"] {
            assert!(
                execution_contains_pass(state, pass),
                "HighFidelity TAA must execute {pass}"
            );
        }
        assert!(pass_position("Pre_Pass") < pass_position("TAA_Resolve"));
        assert!(pass_position("TAA_Resolve") < pass_position("CAS_Pass"));
        assert!(pass_position("CAS_Pass") < pass_position("ToneMap_Pass"));
    }

    #[test]
    fn switching_to_basic_forward_stops_refreshing_taa_history() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let requested_camera = make_taa_camera();

        render_frame(&mut renderer, &mut scene, requested_camera, &assets, 0);
        let last_taa_frame = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .resource_manager
            .frame_index();

        renderer.set_render_path(RenderPath::BasicForward);
        render_frame(&mut renderer, &mut scene, requested_camera, &assets, 1);

        let state = renderer.context.as_mut().expect("renderer state missing");
        assert!(!graph_contains_pass(state, "TAA_Resolve"));
        let retired = state.taa_pass.garbage_collect(
            &mut state.history_registry,
            last_taa_frame + TEMPORAL_DOMAIN_TTL_FRAMES + 1,
            TEMPORAL_DOMAIN_TTL_FRAMES,
        );
        assert_eq!(
            retired, 1,
            "an unsupported BasicForward frame must not refresh the previous TAA domain TTL"
        );
    }

    #[test]
    fn high_fidelity_before_hook_cursor_reaches_after_hooks_without_fallbacks() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let camera = make_camera();
        #[cfg(feature = "debug_view")]
        let camera = {
            let mut camera = camera;
            camera.debug_view.mode = myth_scene::camera::DebugViewMode::Depth;
            camera
        };
        let input_color = std::cell::Cell::new(None);
        let input_depth = std::cell::Cell::new(None);
        let second_before_called = std::cell::Cell::new(false);
        let after_called = std::cell::Cell::new(false);
        let input_color_for_first = &input_color;
        let input_depth_for_first = &input_depth;
        let input_color_for_second = &input_color;
        let input_depth_for_second = &input_depth;
        let input_color_for_after = &input_color;
        let input_depth_for_after = &input_depth;
        let second_before_called_ref = &second_before_called;
        let after_called_ref = &after_called;

        renderer
            .begin_frame(&mut scene, camera, &assets, FrameTime::default())
            .expect("HighFidelity frame composer must exist")
            // Register After first to prove stage ordering is independent of
            // registration order.
            .add_custom_pass(HookStage::AfterPostProcess, move |_graph, blackboard| {
                after_called_ref.set(true);
                let original_color = input_color_for_after
                    .get()
                    .expect("first BeforePostProcess hook did not observe scene color");
                let original_depth = input_depth_for_after
                    .get()
                    .expect("first BeforePostProcess hook did not observe scene depth");
                assert!(
                    blackboard.scene_color.is_some_and(|color| color != original_color),
                    "AfterPostProcess must receive the built-in LDR color, not the pre-tone-map HDR cursor"
                );
                assert_eq!(
                    blackboard.scene_depth, None,
                    "a cleared scene-depth cursor must not resurrect {original_depth:?} after post-processing"
                );
                assert_eq!(blackboard.scene_hiz, None);
                assert_eq!(blackboard.environment_base_cube, Some(original_depth));
                assert_eq!(blackboard.environment_pmrem, Some(original_color));
                assert_eq!(blackboard.environment_pmrem_max_mip_level, Some(7.0));
                assert_eq!(blackboard.atmosphere_transmittance, Some(original_depth));
                blackboard
            })
            .add_custom_pass(HookStage::BeforePostProcess, move |_graph, blackboard| {
                let color = blackboard
                    .scene_color
                    .expect("HighFidelity must publish HDR scene color");
                let depth = blackboard
                    .scene_depth
                    .expect("HighFidelity must publish sampleable scene depth");
                input_color_for_first.set(Some(color));
                input_depth_for_first.set(Some(depth));
                GraphBlackboard {
                    scene_depth: None,
                    // Deliberately retain the inherited value. Cursor
                    // normalization must clear it when depth is withdrawn.
                    scene_hiz: blackboard.scene_hiz,
                    // These typed IDs are opaque propagation sentinels in this
                    // test; no pass consumes them under the substituted roles.
                    environment_base_cube: Some(depth),
                    environment_pmrem: Some(color),
                    environment_pmrem_max_mip_level: Some(7.0),
                    atmosphere_transmittance: Some(depth),
                    ..blackboard
                }
            })
            .add_custom_pass(HookStage::BeforePostProcess, move |_graph, blackboard| {
                second_before_called_ref.set(true);
                let color = input_color_for_second
                    .get()
                    .expect("first BeforePostProcess hook did not record scene color");
                let depth = input_depth_for_second
                    .get()
                    .expect("first BeforePostProcess hook did not record scene depth");
                assert_eq!(blackboard.scene_depth, None);
                assert_eq!(blackboard.scene_hiz, None);
                assert_eq!(blackboard.environment_base_cube, Some(depth));
                assert_eq!(blackboard.environment_pmrem, Some(color));
                assert_eq!(blackboard.environment_pmrem_max_mip_level, Some(7.0));
                assert_eq!(blackboard.atmosphere_transmittance, Some(depth));
                blackboard
            })
            .render();

        assert!(
            second_before_called.get(),
            "the second BeforePostProcess hook was skipped"
        );
        assert!(after_called.get(), "the AfterPostProcess hook was skipped");
        assert_eq!(
            renderer
                .latest_rdg_diagnostics()
                .expect("frame diagnostics missing")
                .outcome(),
            RdgAttemptOutcome::Submitted,
            "the cursor regression graph must reach queue submission"
        );
        #[cfg(feature = "debug_view")]
        assert!(
            !graph_contains_pass(
                renderer.context.as_ref().expect("renderer state missing"),
                "DebugView_Pass"
            ),
            "a cleared scene-depth cursor must disable the depth debug-view branch"
        );
    }

    #[test]
    #[should_panic(expected = "BeforePostProcess hook chain must publish scene_color")]
    fn high_fidelity_rejects_missing_final_before_scene_color() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();

        renderer
            .begin_frame(&mut scene, make_camera(), &assets, FrameTime::default())
            .expect("HighFidelity frame composer must exist")
            .add_custom_pass(HookStage::BeforePostProcess, |_graph, blackboard| {
                GraphBlackboard {
                    scene_color: None,
                    ..blackboard
                }
            })
            .render();
    }

    #[test]
    #[should_panic(expected = "BeforePostProcess hook chain must publish scene_color")]
    fn basic_forward_rejects_missing_final_before_scene_color() {
        let mut renderer = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();

        renderer
            .begin_frame(&mut scene, make_camera(), &assets, FrameTime::default())
            .expect("BasicForward frame composer must exist")
            .add_custom_pass(HookStage::BeforePostProcess, |_graph, blackboard| {
                GraphBlackboard {
                    scene_color: None,
                    ..blackboard
                }
            })
            .render();
    }

    #[test]
    fn basic_forward_runs_before_post_process_hooks_and_publishes_their_scene_color() {
        let mut renderer = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let surface_format = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .surface_view_format;
        let capture_request = renderer
            .request_frame_readback()
            .expect("BasicForward frame capture must be supported");
        let before_called = std::cell::Cell::new(false);
        let before_scene_color = std::cell::Cell::new(None);
        let after_scene_color = std::cell::Cell::new(None);
        let events = std::cell::RefCell::new(Vec::new());
        let before_called_ref = &before_called;
        let before_scene_color_ref = &before_scene_color;
        let before_scene_color_after_ref = &before_scene_color;
        let after_scene_color_ref = &after_scene_color;
        let before_events = &events;
        let after_events = &events;

        renderer
            .begin_frame(&mut scene, make_camera(), &assets, FrameTime::default())
            .expect("BasicForward frame composer must exist")
            // Register After first to prove stage ordering is independent of
            // registration order.
            .add_custom_pass(HookStage::AfterPostProcess, move |graph, blackboard| {
                after_events.borrow_mut().push("after");
                let expected = before_scene_color_after_ref
                    .get()
                    .expect("BeforePostProcess hook did not publish scene color");
                assert_eq!(
                    blackboard.scene_color,
                    Some(expected),
                    "AfterPostProcess must receive the color returned by the before hook"
                );
                let present_index = graph
                    .storage
                    .passes
                    .iter()
                    .position(|pass| pass.name == "Present_Pass")
                    .expect("Present must be declared before AfterPostProcess hooks");
                let capture_index = graph
                    .storage
                    .passes
                    .iter()
                    .position(|pass| pass.name == "Frame_Capture_Pass")
                    .expect("frame capture must be declared before AfterPostProcess hooks");
                assert_eq!(
                    graph.storage.pass_reads(present_index),
                    &[expected.erase()],
                    "Present must consume the color returned by the before hook"
                );
                assert_eq!(
                    graph.storage.pass_reads(capture_index),
                    &[expected.erase()],
                    "frame capture must consume the color returned by the before hook"
                );
                after_scene_color_ref.set(blackboard.scene_color);
                blackboard
            })
            .add_custom_pass(HookStage::BeforePostProcess, move |graph, blackboard| {
                before_events.borrow_mut().push("before");
                before_called_ref.set(true);
                assert!(
                    graph
                        .storage
                        .passes
                        .iter()
                        .any(|pass| pass.name == "SimpleForward_Pass"),
                    "SimpleForward must be declared before its scene hook"
                );
                assert!(
                    graph
                        .storage
                        .passes
                        .iter()
                        .all(|pass| pass.name != "Present_Pass"),
                    "BeforePostProcess must run before Present is declared"
                );
                let input = blackboard
                    .scene_color
                    .expect("BasicForward must publish its LDR scene color");
                assert_eq!(
                    graph.texture_desc(input).format,
                    surface_format,
                    "BasicForward must publish scene color in the surface format"
                );
                assert!(
                    blackboard.scene_depth.is_none(),
                    "BasicForward has no separately published sampleable scene depth"
                );
                assert!(
                    blackboard.scene_hiz.is_none(),
                    "BasicForward does not build a scene Hi-Z pyramid"
                );
                let output = graph.add_pass("Basic_Before_Post_Process_Hook", |builder| {
                    let output = builder.mutate_texture(input, "Basic_Before_Post_Process_Color");
                    (DepthOnlyTestRoot, output)
                });
                before_scene_color_ref.set(Some(output));
                GraphBlackboard {
                    scene_color: Some(output),
                    ..blackboard
                }
            })
            .render();

        assert_eq!(
            renderer.frame_readback_was_submitted(capture_request),
            Ok(true),
            "the requested frame capture must reach submission"
        );
        assert!(
            before_called.get(),
            "BasicForward silently skipped its BeforePostProcess hook"
        );
        assert_eq!(
            after_scene_color.get(),
            before_scene_color.get(),
            "the scene-color cursor returned by the before hook must reach later hooks"
        );
        assert_eq!(
            events.borrow().as_slice(),
            &["before", "after"],
            "hook stages must execute in pipeline order, not registration order"
        );
        let state = renderer.context.as_ref().expect("renderer state missing");
        let pass_position = |name: &str| {
            state
                .graph_storage
                .execution_queue
                .iter()
                .position(|&index| state.graph_storage.passes[index].name == name)
                .unwrap_or_else(|| panic!("{name} missing from execution queue"))
        };
        assert!(
            pass_position("SimpleForward_Pass") < pass_position("Basic_Before_Post_Process_Hook"),
            "the before-post-process hook must consume the completed BasicForward scene"
        );
        assert!(
            execution_contains_pass(state, "Frame_Capture_Pass"),
            "the capture consumer must remain live beside presentation"
        );
        assert!(
            renderer.cancel_frame_readback(capture_request),
            "the submitted test capture must remain cancellable"
        );
    }

    #[test]
    fn empty_and_disabled_world_markers_create_no_render_passes() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert!(!graph_contains_pass(state, "WorldMarker_Base"));
            assert!(!graph_contains_pass(state, "WorldMarker_Overlay"));
        }

        scene.replace_world_marker_batches(vec![WorldMarkerBatch {
            enabled: false,
            markers: vec![WorldMarker::new(7, Vec3::ZERO, Vec2::splat(24.0))],
            ..Default::default()
        }]);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert!(!graph_contains_pass(state, "WorldMarker_Base"));
            assert!(!graph_contains_pass(state, "WorldMarker_Overlay"));
        }

        let image = assets.images.add(Image::new(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![255; 4]),
        ));
        let missing_atlas = assets
            .textures
            .add(Texture::new_2d(Some("Removed Marker Atlas"), image));
        assert!(assets.textures.remove(missing_atlas).is_some());
        scene.replace_world_marker_batches(vec![WorldMarkerBatch {
            atlas: Some(missing_atlas),
            markers: vec![WorldMarker::new(8, Vec3::ZERO, Vec2::splat(24.0))],
            ..Default::default()
        }]);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 2);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(!graph_contains_pass(state, "WorldMarker_Base"));
        assert!(!graph_contains_pass(state, "WorldMarker_Overlay"));
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_extract_and_dead_path_keep_all_gpu_caches_cold() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.add(tiny_gaussian_asset());
        let mut scene = Scene::new();
        scene.add_gaussian_asset("extract-only-a", cloud);
        scene.add_gaussian_asset("extract-only-b", cloud);
        let camera = make_camera();

        drop(
            renderer
                .begin_frame(&mut scene, camera, &assets, FrameTime::default())
                .expect("Gaussian extraction frame must exist"),
        );

        let state = renderer.context.as_mut().expect("renderer state missing");
        assert!(state.gaussian_splatting_pass.cache_is_empty());
        let attempt = state
            .gaussian_splatting_pass
            .begin_residency_attempt(0, 0.0);
        #[cfg(feature = "3dgs-sog")]
        let mut demands = state.gaussian_splatting_pass.streamed_view_demands(
            state.render_frame.extracted_scene.scene_id,
            camera.camera_id,
            0,
        );
        let extract = state.gaussian_splatting_pass.extract(
            &state.render_frame.extracted_scene,
            &assets,
            &Default::default(),
            #[cfg(feature = "3dgs-sog")]
            &mut demands,
            &camera,
            glam::UVec2::new(
                state.wgpu_ctx.target_width.max(1),
                state.wgpu_ctx.target_height.max(1),
            ),
            &state.wgpu_ctx.device,
            &attempt.view(),
            0,
            None,
            None,
        );

        let extract = extract.expect("the visible loaded cloud must be extracted");
        assert_eq!(
            extract.asset_count(),
            1,
            "two instances of one exact asset version share one frame owner"
        );
        assert_eq!(extract.plan_asset_indices(), [0, 0]);
        assert_eq!(extract.asset_version(0), 1);
        assert!(
            state.gaussian_splatting_pass.cache_is_empty(),
            "extract must not create layouts, pipelines, or cloud GPU buffers"
        );
        drop(extract);

        let mut basic_forward = Renderer::new(
            RendererInitConfig::default(),
            RendererSettings {
                path: RenderPath::BasicForward,
                ..RendererSettings::default()
            },
        );
        init_shared_headless_renderer(&mut basic_forward, 128, 128, None);
        render_frame(&mut basic_forward, &mut scene, camera, &assets, 0);
        let state = basic_forward
            .context
            .as_ref()
            .expect("renderer state missing");
        assert!(state.gaussian_splatting_pass.cache_is_empty());
        assert!(!graph_contains_pass(state, "GS_Compute"));
        assert!(!graph_contains_pass(state, "GS_Render"));
        assert!(!graph_contains_pass(state, "GS_Composite"));
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_residency_reuses_metadata_and_replaces_exact_resources() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.add(tiny_gaussian_asset());
        let mut scene = Scene::new();
        let cloud_node = scene.add_gaussian_asset("live-cache", cloud);
        let camera = make_camera();

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);

        let (first_static, first_cloud) = {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert!(graph_contains_pass(state, "GS_Compute"));
            assert!(graph_contains_pass(state, "GS_Render"));
            assert!(graph_contains_pass(state, "GS_Composite"));
            assert!(state.gaussian_splatting_pass.static_cache_is_initialized());
            assert_eq!(state.gaussian_splatting_pass.asset_cache_len(), 1);
            assert!(
                state
                    .graph_storage
                    .gaussian_frame_batches
                    .iter()
                    .all(Option::is_none),
                "exact-version asset owners must be released after live prepare"
            );
            assert_eq!(
                renderer
                    .gaussian_residency_stats()
                    .unwrap()
                    .uploaded_units(),
                1
            );
            (
                state.gaussian_splatting_pass.static_cache_identity(),
                state
                    .gaussian_splatting_pass
                    .asset_cache_identity(cloud)
                    .expect("live prepare must upload the cloud"),
            )
        };

        render_frame(&mut renderer, &mut scene, camera, &assets, 1);

        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert_eq!(
                state.gaussian_splatting_pass.static_cache_identity(),
                first_static,
                "a stable second frame must reuse every Gaussian layout and pipeline"
            );
            assert_eq!(
                state.gaussian_splatting_pass.asset_cache_identity(cloud),
                Some(first_cloud),
                "a stable asset version must reuse both persistent cloud buffers"
            );
        }
        let warm_stats = renderer.gaussian_residency_stats().unwrap();
        assert_eq!(warm_stats.cache_miss_units(), 0);
        assert_eq!(warm_stats.uploaded_units(), 0);

        let metadata_only = assets
            .gaussian_assets
            .get(cloud)
            .expect("Gaussian test asset missing")
            .with_color_space(GaussianColorSpace::SrgbRec709Display);
        assert_eq!(assets.gaussian_assets.update(cloud, metadata_only), Some(2));
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        let metadata_replacement = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .gaussian_splatting_pass
            .asset_cache_identity(cloud)
            .expect("metadata replacement must keep the cloud live");
        assert_eq!(metadata_replacement.0, 2);
        assert_eq!(
            (metadata_replacement.1, metadata_replacement.2),
            (first_cloud.1, first_cloud.2),
            "metadata-only replacement must reuse encoded source GPU buffers"
        );
        assert_eq!(
            renderer
                .gaussian_residency_stats()
                .unwrap()
                .uploaded_units(),
            0
        );

        assets
            .gaussian_assets
            .insert_ready(cloud, tiny_gaussian_asset());
        assert_eq!(assets.gaussian_assets.get_version(cloud), Some(1));
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        let replacement = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .gaussian_splatting_pass
            .asset_cache_identity(cloud)
            .expect("replacement cloud must be uploaded");
        assert_eq!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .gaussian_splatting_pass
                .static_cache_identity(),
            first_static
        );
        assert_ne!(
            (replacement.1, replacement.2),
            (first_cloud.1, first_cloud.2),
            "same handle/version with a new encoded source identity must rebuild cloud buffers"
        );
        assert_eq!(
            renderer
                .gaussian_residency_stats()
                .unwrap()
                .uploaded_units(),
            1
        );

        let mut constrained = renderer.settings().clone();
        constrained.gaussian_residency.gpu_source_budget_bytes = 1;
        renderer.update_settings(constrained);
        scene.edit_node(cloud_node).set_visible(false);
        render_frame(&mut renderer, &mut scene, camera, &assets, 4);
        let retired = renderer.gaussian_residency_stats().unwrap();
        assert_eq!(retired.resident_units(), 0);
        assert_eq!(retired.evicted_units(), 1);
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .gaussian_splatting_pass
                .static_cache_is_initialized(),
            "residency eviction must not discard cross-cloud static pipelines"
        );
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_shadow_projection_transitions_from_transient_to_cached_production_work() {
        let mut renderer = init_headless_renderer();
        renderer.set_gaussian_shadow_projection_cache_enabled(false);
        assert!(!renderer.gaussian_shadow_projection_cache_enabled());
        renderer.set_gaussian_shadow_projection_cache_enabled(true);
        assert!(renderer.gaussian_shadow_projection_cache_enabled());
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.add(tiny_gaussian_asset());
        let mut scene = Scene::new();
        let cloud_node = scene.add_gaussian_asset("shared-shadow-residency", cloud);
        let cap_dropped_peer = scene.add_gaussian_asset("shadow-outside-main-cap", cloud);
        assert!(scene.set_gaussian_cast_shadows(cloud_node, true));
        assert!(scene.set_gaussian_cast_shadows(cap_dropped_peer, true));
        let mut settings = renderer.settings().clone();
        settings.gaussian_workset.max_active_splats = 1;
        renderer.update_settings(settings);

        let mut directional = Light::new_directional(Vec3::ONE, 1.0);
        directional.cast_shadows = true;
        if let Some(shadow) = directional.shadow.as_mut() {
            shadow.map_size = 64;
            shadow.cascade_count = 3;
        }
        let directional = scene.add_light(directional);
        scene
            .edit_node(directional)
            .set_position(-2.0, 3.0, -2.0)
            .look_at(Vec3::ZERO);

        let mut point = Light::new_point(Vec3::ONE, 1.0, 20.0);
        point.cast_shadows = true;
        if let Some(shadow) = point.shadow.as_mut() {
            shadow.map_size = 32;
        }
        let point = scene.add_light(point);
        scene.edit_node(point).set_position(2.0, 2.0, 2.0);

        let mut spot = Light::new_spot(Vec3::ONE, 1.0, 20.0, 0.35, 0.7);
        spot.cast_shadows = true;
        if let Some(shadow) = spot.shadow.as_mut() {
            shadow.map_size = 32;
        }
        let spot = scene.add_light(spot);
        scene
            .edit_node(spot)
            .set_position(-2.0, 2.0, 2.0)
            .look_at(Vec3::ZERO);

        let camera = make_camera();
        renderer
            .context
            .as_mut()
            .expect("renderer state missing")
            .gaussian_splatting_pass
            .force_shadow_projection_live_for_test(true);
        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("cold rooted Gaussian shadow projection GPU work failed");
        let cold_residency = renderer.gaussian_residency_stats().unwrap();
        let cold_workset = renderer.gaussian_workset_stats().unwrap();
        assert_eq!(cold_residency.requested_units(), 1);
        assert_eq!(cold_residency.uploaded_units(), 1);
        assert_eq!(cold_workset.candidate_splats(), 2);
        assert_eq!(cold_workset.selected_splats(), 1);
        let cold_state = renderer.context.as_ref().expect("renderer state missing");
        assert!(graph_contains_pass(cold_state, "GS_Shadow_Projection"));
        assert!(
            execution_contains_pass(cold_state, "GS_Shadow_Projection"),
            "the upload frame must execute the conservative transient projection path"
        );
        assert!(
            cold_state
                .gaussian_splatting_pass
                .shadow_projection_prepared_dispatches_for_test()
                > 0,
            "the cold-frame upload must be visible to production shadow prepare"
        );
        assert!(renderer.latest_rdg_diagnostics().unwrap().queue_submitted());

        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("rooted Gaussian shadow projection GPU work failed");
        let warm_residency = renderer.gaussian_residency_stats().unwrap();
        let warm_workset = renderer.gaussian_workset_stats().unwrap();
        let state = renderer.context.as_ref().expect("renderer state missing");
        let shadow_view_buffers = state
            .graph_storage
            .resources
            .iter()
            .filter(|resource| resource.name == "GS_Shadow_Splats")
            .count();
        assert!(
            shadow_view_buffers >= 2,
            "the production graph must reference the page from multiple shadow views"
        );
        assert!(graph_contains_pass(state, "GS_Shadow_Projection"));
        assert!(
            execution_contains_pass(state, "GS_Shadow_Projection"),
            "the first fully-resident frame must build persistent projection payloads"
        );
        assert_eq!(
            state
                .gaussian_splatting_pass
                .shadow_projection_compute_passes_for_test(),
            1,
            "ten ready shadow views must encode one shared compute pass"
        );
        let cache_fill = renderer
            .gaussian_shadow_projection_cache_stats()
            .expect("Gaussian shadow cache stats missing");
        assert_eq!(cache_fill.view_count, 10);
        assert_eq!(cache_fill.hit_views, 0);
        assert_eq!(cache_fill.miss_views, cache_fill.eligible_views);
        assert_eq!(cache_fill.projected_views, cache_fill.view_count);
        assert!(renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
        assert_eq!(
            warm_residency.requested_units(),
            1,
            "main and every shadow view must collapse to one physical residency request"
        );
        assert_eq!(warm_residency.uploaded_units(), 0);
        assert_eq!(warm_residency.cache_miss_units(), 0);
        assert_eq!(
            (
                warm_workset.workset_count(),
                warm_workset.candidate_splats(),
                warm_workset.selected_splats(),
            ),
            (
                cold_workset.workset_count(),
                cold_workset.candidate_splats(),
                cold_workset.selected_splats(),
            ),
            "shadow projection must not enter main-camera workset telemetry"
        );

        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("cached Gaussian shadow frame failed");
        let cached = renderer.context.as_ref().expect("renderer state missing");
        assert!(
            !graph_contains_pass(cached, "GS_Shadow_Projection"),
            "an all-hit frame must not create a Gaussian projection pass"
        );
        assert!(
            !execution_contains_pass(cached, "GS_Shadow_Projection"),
            "an all-hit frame must execute raster directly from persistent imports"
        );
        assert_eq!(
            cached
                .gaussian_splatting_pass
                .shadow_projection_prepared_dispatches_for_test(),
            0,
            "an all-hit frame must prepare zero projection dispatches"
        );
        let cache_hit = renderer
            .gaussian_shadow_projection_cache_stats()
            .expect("Gaussian shadow cache stats missing");
        assert_eq!(cache_hit.hit_views, cache_hit.eligible_views);
        assert_eq!(cache_hit.miss_views, 0);
        assert_eq!(cache_hit.rebuild_views, 0);
        assert_eq!(cache_hit.projected_views, 0);
        assert_eq!(cache_hit.entry_count, cache_hit.view_count);

        scene
            .edit_node(spot)
            .set_position(-2.5, 2.0, 2.0)
            .look_at(Vec3::ZERO);
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("dirty-spot Gaussian shadow frame failed");
        let dirty = renderer.context.as_ref().expect("renderer state missing");
        assert!(execution_contains_pass(dirty, "GS_Shadow_Projection"));
        assert!(
            dirty
                .gaussian_splatting_pass
                .shadow_projection_prepared_dispatches_for_test()
                > 0,
            "the dirty spot view must retain its compact producer closure"
        );
        let dirty_cache = renderer
            .gaussian_shadow_projection_cache_stats()
            .expect("Gaussian shadow cache stats missing");
        assert_eq!(dirty_cache.miss_views_by_family, [0, 1, 0]);
        assert_eq!(dirty_cache.rebuild_views_by_family, [0, 1, 0]);
        assert_eq!(dirty_cache.miss_views, 1);
        assert_eq!(dirty_cache.hit_views + 1, dirty_cache.eligible_views);
        assert_eq!(dirty_cache.projected_views, 1);

        renderer.set_gaussian_shadow_projection_cache_enabled(false);
        assert!(!renderer.gaussian_shadow_projection_cache_enabled());
        let retired = renderer
            .gaussian_shadow_projection_cache_stats()
            .expect("Gaussian shadow cache stats missing after disable");
        assert!(!retired.enabled);
        assert_eq!(retired.entry_count, 0);
        assert_eq!(retired.logical_bytes, 0);
        assert_eq!(retired.physical_bytes, 0);

        render_frame(&mut renderer, &mut scene, camera, &assets, 4);
        let disabled_state = renderer.context.as_ref().expect("renderer state missing");
        assert!(
            disabled_state
                .graph_storage
                .persistent_buffer_materializations
                .is_empty(),
            "the first disabled graph must retain no cache materialization"
        );
        assert!(
            disabled_state
                .graph_storage
                .persistent_buffer_commit_groups
                .is_empty(),
            "the first disabled graph must publish no cache resources"
        );
        let disabled = renderer
            .gaussian_shadow_projection_cache_stats()
            .expect("Gaussian shadow cache stats missing on disabled frame");
        assert!(!disabled.enabled);
        assert_eq!(disabled.entry_count, 0);
        assert_eq!(disabled.logical_bytes, 0);
        assert_eq!(disabled.physical_bytes, 0);
        assert_eq!(disabled.hit_views, 0);
        assert_eq!(disabled.projected_views, disabled.view_count);

        renderer.set_gaussian_shadow_projection_cache_enabled(true);
        render_frame(&mut renderer, &mut scene, camera, &assets, 5);
        let reenabled = renderer
            .gaussian_shadow_projection_cache_stats()
            .expect("Gaussian shadow cache stats missing after re-enable");
        assert!(reenabled.enabled);
        assert_eq!(reenabled.hit_views, 0, "re-enabled cache must start cold");
        assert_eq!(reenabled.miss_views, reenabled.eligible_views);
        assert_eq!(reenabled.projected_views, reenabled.view_count);
        assert_eq!(reenabled.entry_count, reenabled.eligible_views);
    }

    #[cfg(all(
        feature = "3dgs",
        feature = "rdg_bench_support",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn gaussian_shadow_atlas_readback_captures_cached_final_aliases_without_idle_overhead() {
        let mut renderer = init_headless_renderer();
        renderer.set_gaussian_shadow_projection_cache_enabled(true);
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.add(tiny_gaussian_asset());
        let mut scene = Scene::new();
        let cloud_node = scene.add_gaussian_asset("shadow-readback", cloud);
        assert!(scene.set_gaussian_cast_shadows(cloud_node, true));

        let mut directional = Light::new_directional(Vec3::ONE, 1.0);
        directional.cast_shadows = true;
        if let Some(shadow) = directional.shadow.as_mut() {
            shadow.map_size = 64;
            shadow.cascade_count = 2;
        }
        let directional = scene.add_light(directional);
        scene
            .edit_node(directional)
            .set_position(-2.0, 3.0, -2.0)
            .look_at(Vec3::ZERO);

        let mut point = Light::new_point(Vec3::ONE, 1.0, 20.0);
        point.cast_shadows = true;
        if let Some(shadow) = point.shadow.as_mut() {
            shadow.map_size = 32;
        }
        let point = scene.add_light(point);
        scene.edit_node(point).set_position(2.0, 2.0, 2.0);

        renderer
            .context
            .as_mut()
            .expect("renderer state missing")
            .gaussian_splatting_pass
            .force_shadow_projection_live_for_test(true);
        let camera = make_camera();
        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        let idle_state = renderer.context.as_ref().expect("renderer state missing");
        for name in ["Shadow_2D_Array", "Shadow_Cube_Array"] {
            let desc = idle_state
                .graph_storage
                .resources
                .iter()
                .find(|resource| resource.name == name)
                .unwrap_or_else(|| panic!("idle {name} descriptor missing"))
                .texture_desc();
            assert!(
                !desc.usage.contains(wgpu::TextureUsages::COPY_SRC),
                "idle shadow atlas must not carry benchmark copy usage"
            );
        }

        let request = renderer
            .request_gaussian_shadow_atlas_readback()
            .expect("shadow-atlas readback request failed");
        assert_eq!(
            renderer.request_gaussian_shadow_atlas_readback(),
            Err(GaussianShadowAtlasReadbackError::Busy)
        );
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        let captured_state = renderer.context.as_ref().expect("renderer state missing");
        assert!(graph_contains_pass(
            captured_state,
            "GS_Shadow_Atlas_Readback"
        ));
        assert!(execution_contains_pass(
            captured_state,
            "GS_Shadow_Atlas_Readback"
        ));
        assert!(
            !execution_contains_pass(captured_state, "GS_Shadow_Projection"),
            "the actual readback must cover the static all-hit cache path"
        );
        for name in ["Shadow_2D_Array", "Shadow_Cube_Array"] {
            let desc = captured_state
                .graph_storage
                .resources
                .iter()
                .find(|resource| resource.name == name)
                .unwrap_or_else(|| panic!("captured {name} descriptor missing"))
                .texture_desc();
            assert!(desc.usage.contains(wgpu::TextureUsages::COPY_SRC));
        }
        captured_state
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Gaussian shadow-atlas readback poll failed");
        let readback = renderer
            .try_take_gaussian_shadow_atlas_readback(request)
            .expect("Gaussian shadow-atlas readback failed")
            .expect("submitted Gaussian shadow-atlas readback is not ready");
        assert_eq!(readback.submitted_frame, 2);
        let d2 = readback.shadow_2d.expect("2D shadow atlas missing");
        assert_eq!((d2.width, d2.height, d2.layers), (64, 64, 2));
        assert_eq!(d2.depth_bytes.len(), 64 * 64 * 2 * 4);
        let cube = readback.shadow_cube.expect("cube shadow atlas missing");
        assert_eq!((cube.width, cube.height, cube.layers), (32, 32, 6));
        assert_eq!(cube.depth_bytes.len(), 32 * 32 * 6 * 4);
        for (name, bytes) in [("2D", &d2.depth_bytes), ("cube", &cube.depth_bytes)] {
            let depths = bytes.chunks_exact(4).map(|bytes| {
                f32::from_le_bytes(bytes.try_into().expect("Depth32Float texel is four bytes"))
            });
            assert!(
                depths
                    .clone()
                    .all(|depth| depth.is_finite() && (0.0..=1.0).contains(&depth)),
                "{name} atlas contains an invalid depth"
            );
            assert!(
                depths.into_iter().any(|depth| depth < 1.0),
                "{name} atlas did not capture any caster depth"
            );
        }
        assert_eq!(
            renderer.try_take_gaussian_shadow_atlas_readback(request),
            Err(GaussianShadowAtlasReadbackError::UnknownRequest)
        );
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_shadow_projection_waits_for_the_complete_cold_page_closure() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let cloud = assets
            .gaussian_assets
            .add(two_page_unbatchable_gaussian_asset());
        let mut scene = Scene::new();
        let cloud_node = scene.add_gaussian_asset("atomic-shadow-closure", cloud);
        assert!(scene.set_gaussian_cast_shadows(cloud_node, true));

        let mut settings = renderer.settings().clone();
        settings.gaussian_workset.max_active_splats = 2;
        // The residency domain permits one oversized unit to make progress,
        // but must defer the second unit after spending this attempt's budget.
        settings.gaussian_residency.upload_budget_bytes_per_frame = 1;
        renderer.update_settings(settings);

        let mut point = Light::new_point(Vec3::ONE, 1.0, 20.0);
        point.cast_shadows = true;
        if let Some(shadow) = point.shadow.as_mut() {
            shadow.map_size = 32;
        }
        let point = scene.add_light(point);
        scene.edit_node(point).set_position(0.0, 0.0, 0.0);

        renderer
            .context
            .as_mut()
            .expect("renderer state missing")
            .gaussian_splatting_pass
            .force_shadow_projection_live_for_test(true);
        let camera = make_camera();

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("partial-closure Gaussian shadow frame failed");
        let first = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(
            renderer
                .gaussian_residency_stats()
                .unwrap()
                .uploaded_units(),
            1
        );
        assert_eq!(
            first
                .gaussian_splatting_pass
                .shadow_projection_prepared_dispatches_for_test(),
            0,
            "one missing source page must suppress every point-shadow face"
        );
        assert_eq!(
            first
                .gaussian_splatting_pass
                .shadow_projection_compute_passes_for_test(),
            0,
            "zero ready shadow views must encode no compute pass"
        );
        let point_faces = first
            .graph_storage
            .resources
            .iter()
            .filter(|resource| resource.name == "GS_Shadow_Splats")
            .count();
        assert!(
            point_faces >= 2,
            "the atomic-closure test must cover at least two point-shadow faces"
        );

        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("complete-closure Gaussian shadow frame failed");
        let second = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(
            renderer
                .gaussian_residency_stats()
                .unwrap()
                .uploaded_units(),
            1
        );
        assert_eq!(
            second
                .gaussian_splatting_pass
                .shadow_projection_prepared_dispatches_for_test(),
            point_faces * 2,
            "every point-shadow face must become ready atomically with both source pages"
        );
        assert_eq!(
            second
                .gaussian_splatting_pass
                .shadow_projection_compute_passes_for_test(),
            1,
            "six ready point faces must encode one shared compute pass"
        );
        assert!(execution_contains_pass(second, "GS_Shadow_Projection"));
        assert!(renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_renderer_executes_both_source_encodings_in_one_mixed_appearance_workset() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let packed = assets.gaussian_assets.add(tiny_packed_gaussian_asset());
        let codebook_q16 = assets
            .gaussian_assets
            .add(tiny_codebook_q16_gaussian_asset());
        let mut scene = Scene::new();
        scene.add_gaussian_asset("packed", packed);
        scene.add_gaussian_asset("codebook-q16", codebook_q16);

        for (frame, domain) in [
            crate::settings::GaussianCompositingDomain::ReferenceEncoded,
            crate::settings::GaussianCompositingDomain::LinearLight,
        ]
        .into_iter()
        .enumerate()
        {
            let mut settings = renderer.settings().clone();
            settings.gaussian_compositing_domain = domain;
            renderer.update_settings(settings);
            render_frame(
                &mut renderer,
                &mut scene,
                make_camera(),
                &assets,
                frame as u64,
            );

            let state = renderer.context.as_ref().expect("renderer state missing");
            assert_eq!(state.gaussian_splatting_pass.asset_cache_len(), 2);
            assert!(state.gaussian_splatting_pass.static_cache_is_initialized());
            let workset_stats = renderer.gaussian_workset_stats().unwrap();
            assert_eq!(workset_stats.workset_count(), 1);
            assert_eq!(workset_stats.candidate_splats(), 2);
            assert_eq!(workset_stats.selected_splats(), 2);
        }
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn codebook_q16_sh3_gpu_decode_matches_the_packed_cpu_oracle() {
        let (codebook, packed) = codebook_q16_sh3_oracle_assets();
        let render = |asset: GaussianAsset| {
            let mut renderer = init_headless_renderer();
            let assets = AssetServer::new();
            let cloud = assets.gaussian_assets.add(asset);
            let mut scene = Scene::new();
            let node = scene.add_gaussian_asset("codebook-q16-oracle", cloud);
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
            assert_eq!(
                renderer
                    .gaussian_workset_stats()
                    .expect("Gaussian workset stats missing")
                    .selected_splats(),
                3
            );
            let baseline_pixels = renderer
                .readback_pixels()
                .expect("Gaussian oracle readback failed");
            assert!(baseline_pixels.chunks_exact(4).any(|p| p[..3] != [0, 0, 0]));

            // G11 clip journey: off -> exclude all -> off, with actual pixels.
            scene
                .edit_gaussian_instance(node, |instance| {
                    instance.clip = Some(
                        myth_scene::GaussianClip::new(Vec3::splat(10.0), Vec3::splat(11.0))
                            .unwrap(),
                    );
                })
                .unwrap();
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);
            let excluded_pixels = renderer.readback_pixels().unwrap();
            assert!(
                excluded_pixels.chunks_exact(4).all(|p| p[..3] == [0, 0, 0]),
                "excluding every center must remove rendered Gaussian pixels"
            );
            scene
                .edit_gaussian_instance(node, |instance| instance.clip = None)
                .unwrap();
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 2);
            let restored_pixels = renderer.readback_pixels().unwrap();
            assert!(
                restored_pixels
                    .iter()
                    .zip(&baseline_pixels)
                    .all(|(a, b)| a.abs_diff(*b) <= 1),
                "removing clip must restore the unclipped image"
            );

            // Keep canonical +X. With the reflected source basis this selects
            // the encoded negative-X center and must draw in the right half.
            scene
                .edit_gaussian_instance(node, |instance| {
                    instance.clip = Some(
                        myth_scene::GaussianClip::new(
                            Vec3::new(0.1, -1.0, -1.0),
                            Vec3::new(1.0, 1.0, 1.0),
                        )
                        .unwrap(),
                    );
                })
                .unwrap();
            render_frame(&mut renderer, &mut scene, make_camera(), &assets, 3);
            let partial_pixels = renderer.readback_pixels().unwrap();
            let mut left_energy = 0_u64;
            let mut right_energy = 0_u64;
            for (index, pixel) in partial_pixels.chunks_exact(4).enumerate() {
                let energy = pixel[..3]
                    .iter()
                    .map(|&channel| u64::from(channel))
                    .sum::<u64>();
                if index % 128 < 64 {
                    left_energy += energy;
                } else {
                    right_energy += energy;
                }
            }
            let baseline_energy = baseline_pixels
                .chunks_exact(4)
                .flat_map(|pixel| &pixel[..3])
                .map(|&channel| u64::from(channel))
                .sum::<u64>();
            assert!(
                right_energy > 0 && right_energy > left_energy,
                "canonical positive-X clip must retain the right splat after source reflection"
            );
            assert!(
                left_energy + right_energy < baseline_energy,
                "partial clipping must remove visible contribution, not merely repack its bounds"
            );
            baseline_pixels
        };

        let codebook_pixels = render(codebook);
        let packed_pixels = render(packed);
        assert_eq!(codebook_pixels.len(), packed_pixels.len());
        assert!(
            codebook_pixels
                .chunks_exact(4)
                .any(|pixel| pixel[..3] != [0, 0, 0]),
            "the SH3 oracle fixture did not produce visible colour"
        );
        let mut maximum_error = 0_u8;
        let mut total_error = 0_u64;
        for (actual, expected) in codebook_pixels.iter().zip(&packed_pixels) {
            let error = actual.abs_diff(*expected);
            maximum_error = maximum_error.max(error);
            total_error += u64::from(error);
        }
        let mean_error = total_error as f64 / codebook_pixels.len() as f64;
        // KHR's unrenormalized 3-sigma support exposes a handful of additional
        // low-coverage edge pixels. Their two quantized decode paths can differ
        // by several display-code values while remaining identical everywhere
        // that contributes material coverage.
        assert!(
            maximum_error <= 6 && mean_error <= 0.003,
            "Codebook-Q16 SH3 GPU decode diverged from its packed CPU oracle: max={maximum_error}, mean={mean_error}"
        );
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_visual_pick_is_on_demand_and_revalidates_asset_authority() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.add(tiny_gaussian_asset());
        let mut scene = Scene::new();
        let node = scene.add_gaussian_asset("pickable", cloud);
        scene.update_matrix_world();
        let camera = make_camera();

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        assert!(
            renderer
                .context
                .as_ref()
                .expect("renderer state missing")
                .gaussian_splatting_pass
                .visual_picker_is_cold(),
            "ordinary Gaussian frames must not initialize picker GPU resources"
        );
        renderer.invalidate_visual_picks();
        assert!(
            renderer
                .context
                .as_ref()
                .expect("renderer state missing")
                .gaussian_splatting_pass
                .visual_picker_is_cold(),
            "invalidating a cold picker must not allocate GPU resources"
        );

        let request = renderer
            .request_visual_pick(glam::UVec2::new(64, 64), VisualPickOptions::default())
            .expect("center visual pick must queue");
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("visual-pick GPU wait failed");
        let VisualPickStatus::Ready(result) = renderer
            .try_resolve_visual_pick(request, &scene, &assets)
            .expect("visual pick must resolve")
        else {
            panic!("center visual pick must hit the Gaussian");
        };
        assert_eq!(
            result.coverage,
            crate::visual_picker::VisualPickCoverage::GAUSSIAN
        );
        let hit = result.hit.expect("center visual pick must contain a hit");
        assert_eq!(hit.node, node);
        assert_eq!(hit.domain, myth_scene::SceneHitDomain::Gaussian);
        assert_eq!(
            hit.quality,
            myth_scene::SceneHitQuality::RenderedDepthApproximation
        );

        let stale_request = renderer
            .request_visual_pick(glam::UVec2::new(64, 64), VisualPickOptions::default())
            .expect("second visual pick must queue");
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("visual-pick GPU wait failed");
        assets
            .gaussian_assets
            .update(cloud, tiny_gaussian_asset())
            .expect("test Gaussian replacement failed");
        assert_eq!(
            renderer.try_resolve_visual_pick(stale_request, &scene, &assets),
            Err(VisualPickError::Stale)
        );

        // G11 clip-only edit: submitted pick data must lose authority before resolve.
        let clip_request = renderer
            .request_visual_pick(glam::UVec2::new(64, 64), VisualPickOptions::default())
            .expect("pick before clip-only edit must queue");
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .wgpu_ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("clip-authority GPU wait failed");
        scene
            .edit_gaussian_instance(node, |instance| {
                instance.clip = Some(
                    myth_scene::GaussianClip::new(Vec3::splat(10.0), Vec3::splat(11.0)).unwrap(),
                );
            })
            .unwrap();
        assert_eq!(
            renderer.try_resolve_visual_pick(clip_request, &scene, &assets),
            Err(VisualPickError::Stale)
        );
        scene
            .edit_gaussian_instance(node, |instance| instance.clip = None)
            .unwrap();

        let invalidated_request = renderer
            .request_visual_pick(glam::UVec2::new(64, 64), VisualPickOptions::default())
            .expect("request before invalidation must queue");
        renderer.invalidate_visual_picks();
        assert_eq!(
            renderer.try_resolve_visual_pick(invalidated_request, &scene, &assets),
            Err(VisualPickError::Stale)
        );
        let cancelled_request = renderer
            .request_visual_pick(glam::UVec2::new(64, 64), VisualPickOptions::default())
            .expect("new picker epoch must accept requests");
        renderer
            .cancel_visual_pick(cancelled_request)
            .expect("queued request must cancel");
        assert_eq!(
            renderer.try_resolve_visual_pick(cancelled_request, &scene, &assets),
            Err(VisualPickError::UnknownRequest)
        );
    }

    #[test]
    fn inactive_and_pending_environment_sources_preserve_fallback_or_last_publication() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let camera = make_camera();

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);

        let state = renderer.context.as_ref().expect("renderer state missing");
        let scene_id = scene.id();
        assert!(
            state.resource_manager.gpu_environment(scene_id).is_none(),
            "a color background without IBL must not create scene environment metadata"
        );
        assert!(
            !state.environment_cache.has_scene_state(scene_id),
            "an inactive environment must not create a logical cache domain"
        );
        assert!(
            published_pmrem_view_id(state, scene_id).is_none(),
            "an inactive environment must not materialize a persistent PMREM"
        );

        let global_state = state
            .resource_manager
            .get_global_state(state.render_frame.render_state.id, scene_id)
            .expect("global state missing after render");
        let resource_ids = global_state.resource_ids.as_slice();
        let black_cube_id = state.resource_manager.system_textures.black_cube.id();
        assert_eq!(black_cube_id, resource_ids[3]);

        scene.background.set_mode(BackgroundMode::gradient(
            Vec4::new(0.1, 0.2, 0.3, 1.0),
            Vec4::new(0.01, 0.02, 0.03, 1.0),
        ));
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(state.resource_manager.gpu_environment(scene_id).is_none());
        assert!(!state.environment_cache.has_scene_state(scene_id));
        assert!(published_pmrem_view_id(state, scene_id).is_none());

        let background_texture = assets.checkerboard(16, 2);
        scene
            .background
            .set_mode(BackgroundMode::planar(background_texture, 1.0));
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(state.resource_manager.gpu_environment(scene_id).is_none());
        assert!(!state.environment_cache.has_scene_state(scene_id));
        assert!(published_pmrem_view_id(state, scene_id).is_none());

        scene.environment.set_base_cube_size(16);
        scene.environment.set_pmrem_size(8);
        scene
            .environment
            .set_env_map(Some(TextureSource::Attachment(
                u64::MAX,
                wgpu::TextureViewDimension::D2,
            )));
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        let state = renderer.context.as_ref().expect("renderer state missing");
        let pending = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("configured pending environment metadata missing");
        assert!(!pending.source_ready);
        assert!(state.environment_cache.has_scene_state(scene_id));
        assert!(published_pmrem_view_id(state, scene_id).is_none());
        let global = state
            .resource_manager
            .get_global_state(state.render_frame.render_state.id, scene_id)
            .expect("global state missing for pending source");
        assert_eq!(
            global.resource_ids.as_slice()[3],
            state.resource_manager.system_textures.black_cube.id()
        );

        scene.environment.set_env_map(None::<TextureSource>);
        scene.background.set_mode(BackgroundMode::procedural());
        render_frame(&mut renderer, &mut scene, camera, &assets, 4);
        let published = published_pmrem_view_id(
            renderer.context.as_ref().expect("renderer state missing"),
            scene_id,
        )
        .expect("procedural environment must publish a PMREM");
        if let BackgroundMode::Procedural(params) = &mut scene.background.mode {
            params.set_starbox_texture(Some(TextureSource::Attachment(
                u64::MAX,
                wgpu::TextureViewDimension::D2,
            )));
        }
        render_frame(&mut renderer, &mut scene, camera, &assets, 5);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(
            !state
                .resource_manager
                .gpu_environment(scene_id)
                .expect("procedural metadata missing")
                .source_ready
        );
        assert_eq!(published_pmrem_view_id(state, scene_id), Some(published));
        assert!(graph_contains_pass(state, "Atmosphere_SkyView"));
        assert!(!graph_contains_pass(state, "Atmosphere_SkyToCube"));
        assert!(!graph_contains_pass(state, "IBL_Compute"));
    }

    #[test]
    fn one_pixel_pmrem_is_published_even_though_its_max_mip_is_zero() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.environment.set_base_cube_size(4);
        scene.environment.set_pmrem_size(1);
        scene.background.set_mode(BackgroundMode::procedural());

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);

        assert_eq!(
            renderer.published_environment_max_mip_level(scene.id()),
            Some(0.0),
            "max mip zero is valid metadata for a published 1×1 PMREM"
        );
        let state = renderer.context.as_ref().expect("renderer state missing");
        let global = state
            .resource_manager
            .get_global_state(state.render_frame.render_state.id, scene.id())
            .expect("global state missing");
        assert_ne!(
            global.resource_ids.as_slice()[3],
            state.resource_manager.system_textures.black_cube.id(),
            "PMREM availability must not be inferred from max_mip > 0"
        );
    }

    #[test]
    fn environment_domain_reuses_before_ttl_then_retires_and_recreates_atomically() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.environment.set_base_cube_size(16);
        scene.environment.set_pmrem_size(8);
        scene.background.set_mode(BackgroundMode::procedural());
        let camera = make_camera();

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);

        let scene_id = scene.id();
        let state = renderer.context.as_ref().expect("renderer state missing");
        let active_env = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("active scene environment metadata missing");
        assert_eq!(16, active_env.base_cube_size);
        assert_eq!(8, active_env.pmrem_size);
        assert!(active_env.source_ready);
        let last_active_frame = active_env.last_used_frame;
        let active_source_version = active_env.source_version;
        let pmrem_id = published_pmrem_view_id(state, scene_id)
            .expect("active environment must publish a PMREM");

        scene
            .background
            .set_mode(BackgroundMode::color(0.02, 0.03, 0.04));
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);

        let state = renderer.context.as_ref().expect("renderer state missing");
        let dormant_env = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("environment should remain available until TTL pruning");
        assert_eq!(
            last_active_frame, dormant_env.last_used_frame,
            "an inactive environment must not refresh its cache lifetime"
        );

        let global_state = state
            .resource_manager
            .get_global_state(state.render_frame.render_state.id, scene_id)
            .expect("global state missing after disabling environment");
        let black_cube_id = state.resource_manager.system_textures.black_cube.id();
        assert_eq!(black_cube_id, global_state.resource_ids.as_slice()[3]);
        assert!(!graph_contains_pass(state, "Skybox_Pass"));
        assert_eq!(Some(pmrem_id), published_pmrem_view_id(state, scene_id));
        assert!(state.environment_cache.has_scene_state(scene_id));
        assert!(
            state.atmosphere_pass.has_scene_state(scene_id),
            "procedural LUTs should remain reusable until their feature TTL expires"
        );

        scene.background.set_mode(BackgroundMode::procedural());
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        let state = renderer.context.as_ref().expect("renderer state missing");
        let reenabled = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("re-enabled environment metadata missing");
        assert!(reenabled.last_used_frame > last_active_frame);
        assert_eq!(published_pmrem_view_id(state, scene_id), Some(pmrem_id));

        scene
            .background
            .set_mode(BackgroundMode::color(0.02, 0.03, 0.04));
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);

        let state = renderer.context.as_mut().expect("renderer state missing");
        for _ in 0..121 {
            state.resource_manager.next_frame();
        }
        let current_frame = state.resource_manager.frame_index();
        let retired = state
            .environment_cache
            .maintain(&mut state.history_registry, current_frame);
        state
            .atmosphere_pass
            .maintain(&mut state.history_registry, current_frame);
        assert_eq!(vec![scene_id], retired);
        state.resource_manager.remove_scene_global_states(scene_id);
        state.resource_manager.prune(1);
        assert!(state.resource_manager.gpu_environment(scene_id).is_none());
        assert!(!state.environment_cache.has_scene_state(scene_id));
        assert!(!state.atmosphere_pass.has_scene_state(scene_id));
        assert!(published_pmrem_view_id(state, scene_id).is_none());
        assert_ne!(0, active_source_version);

        scene.environment.set_base_cube_size(32);
        scene.environment.set_pmrem_size(16);
        scene.background.set_mode(BackgroundMode::procedural());
        render_frame(&mut renderer, &mut scene, camera, &assets, 4);
        let state = renderer.context.as_ref().expect("renderer state missing");
        let recreated = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("retired environment must be recreated");
        assert_eq!((recreated.base_cube_size, recreated.pmrem_size), (32, 16));
        assert!(recreated.source_ready);
        assert_ne!(published_pmrem_view_id(state, scene_id), Some(pmrem_id));
    }

    #[test]
    fn environment_content_changes_reuse_views_while_spec_changes_reallocate() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.environment.set_base_cube_size(16);
        scene.environment.set_pmrem_size(8);
        let attachment_id = 0xCAFE_BABE;

        {
            let state = renderer.context.as_mut().expect("renderer state missing");
            let texture = state
                .wgpu_ctx
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Environment Attachment Revision Test"),
                    size: wgpu::Extent3d {
                        width: 4,
                        height: 4,
                        depth_or_array_layers: 6,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("Environment Attachment Revision Test Cube View"),
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            });
            state
                .resource_manager
                .register_internal_texture_direct(attachment_id, view);
        }
        scene
            .environment
            .set_env_map(Some(TextureSource::Attachment(
                attachment_id,
                wgpu::TextureViewDimension::Cube,
            )));
        let camera = make_camera();

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);

        let scene_id = scene.id();
        let state = renderer.context.as_ref().expect("renderer state missing");
        let initial_source_version = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("environment metadata missing")
            .source_version;
        let initial_revision = state
            .resource_manager
            .get_internal_texture_revision(attachment_id)
            .expect("attachment revision missing");
        let initial_pmrem_id =
            published_pmrem_view_id(state, scene_id).expect("initial PMREM must be published");

        let state = renderer.context.as_mut().expect("renderer state missing");
        assert!(
            state
                .resource_manager
                .mark_internal_texture_dirty(attachment_id)
        );
        let dirty_revision = state
            .resource_manager
            .get_internal_texture_revision(attachment_id)
            .expect("dirty attachment revision missing");
        assert_ne!(initial_revision, dirty_revision);

        render_frame(&mut renderer, &mut scene, camera, &assets, 1);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_ne!(
            initial_source_version,
            state
                .resource_manager
                .gpu_environment(scene_id)
                .expect("updated environment metadata missing")
                .source_version,
            "an in-place attachment update must invalidate derived environment contents"
        );
        assert_eq!(
            Some(initial_pmrem_id),
            published_pmrem_view_id(state, scene_id),
            "content-only attachment updates should reuse the PMREM allocation"
        );

        let after_dirty_version = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("updated environment metadata missing")
            .source_version;
        scene
            .environment
            .set_env_map(Some(assets.checkerboard(32, 4)));
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_ne!(
            state
                .resource_manager
                .gpu_environment(scene_id)
                .expect("switched environment metadata missing")
                .source_version,
            after_dirty_version
        );
        assert_eq!(
            published_pmrem_view_id(state, scene_id),
            Some(initial_pmrem_id)
        );

        scene.environment.set_base_cube_size(32);
        scene.environment.set_pmrem_size(16);
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        let state = renderer.context.as_ref().expect("renderer state missing");
        let resized = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("resized environment metadata missing");
        assert_eq!((resized.base_cube_size, resized.pmrem_size), (32, 16));
        assert_ne!(
            published_pmrem_view_id(state, scene_id),
            Some(initial_pmrem_id)
        );
    }

    #[test]
    fn procedural_environment_rebake_policy_distinguishes_small_large_and_source_changes() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.environment.set_base_cube_size(16);
        scene.environment.set_pmrem_size(8);
        scene.background.set_mode(BackgroundMode::procedural());
        let camera = make_camera();

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);

        let scene_id = scene.id();
        let state = renderer.context.as_ref().expect("renderer state missing");
        let initial_env = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("scene environment metadata missing after first render");
        let initial_source_version = initial_env.source_version;
        let initial_last_used_frame = initial_env.last_used_frame;
        let initial_pmrem_id = published_pmrem_view_id(state, scene_id)
            .expect("initial persistent PMREM must be published");
        let render_state_id = state.render_frame.render_state.id;
        let initial_bind_group_id = state
            .resource_manager
            .get_global_state(render_state_id, scene_id)
            .expect("global state missing after first render")
            .bind_group_id;

        let (initial_sun_direction, initial_moon_direction) =
            if let BackgroundMode::Procedural(params) = &scene.background.mode {
                (params.sun_direction, params.moon_direction)
            } else {
                panic!("expected procedural background");
            };

        if let BackgroundMode::Procedural(params) = &mut scene.background.mode {
            let slight_rotation = Quat::from_rotation_x(0.1_f32.to_radians());
            params.set_sun_direction((slight_rotation * initial_sun_direction).normalize());
            params.set_moon_direction((slight_rotation * initial_moon_direction).normalize());
        }

        render_frame(&mut renderer, &mut scene, camera, &assets, 1);

        let state = renderer.context.as_ref().expect("renderer state missing");
        let after_small_rotation = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("scene environment metadata missing after small sun rotation");
        let after_small_source_version = after_small_rotation.source_version;
        let after_small_bind_group_id = state
            .resource_manager
            .get_global_state(render_state_id, scene_id)
            .expect("global state missing after small sun rotation")
            .bind_group_id;

        assert_ne!(
            initial_source_version, after_small_source_version,
            "the CPU snapshot must still describe the current celestial directions"
        );
        assert!(after_small_rotation.last_used_frame > initial_last_used_frame);
        assert_eq!(
            Some(initial_pmrem_id),
            published_pmrem_view_id(state, scene_id)
        );
        assert_eq!(initial_bind_group_id, after_small_bind_group_id);
        assert!(
            !graph_contains_pass(state, "Atmosphere_SkyToCube")
                && !graph_contains_pass(state, "IBL_Compute"),
            "sub-threshold sun/moon motion must not schedule base or PMREM rewrites"
        );

        if let BackgroundMode::Procedural(params) = &mut scene.background.mode {
            let larger_rotation = Quat::from_rotation_x(1.0_f32.to_radians());
            params.set_moon_direction((larger_rotation * initial_moon_direction).normalize());
        }

        render_frame(&mut renderer, &mut scene, camera, &assets, 2);

        let state = renderer.context.as_ref().expect("renderer state missing");
        let after_large_rotation = state
            .resource_manager
            .gpu_environment(scene_id)
            .expect("scene environment metadata missing after large sun rotation");
        assert_ne!(
            after_small_source_version,
            after_large_rotation.source_version
        );
        assert_eq!(
            Some(initial_pmrem_id),
            published_pmrem_view_id(state, scene_id)
        );
        assert!(
            graph_contains_pass(state, "Atmosphere_SkyToCube")
                && graph_contains_pass(state, "IBL_Compute"),
            "moon motion beyond the threshold should rewrite base and PMREM in the same physical views"
        );

        let after_large_source_version = after_large_rotation.source_version;
        let starbox = assets.checkerboard(32, 8);
        if let BackgroundMode::Procedural(params) = &mut scene.background.mode {
            params.set_starbox_texture(Some(starbox.into()));
            params.set_star_intensity(2.0);
        }
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_ne!(
            state
                .resource_manager
                .gpu_environment(scene_id)
                .expect("updated environment metadata missing")
                .source_version,
            after_large_source_version
        );
        assert_eq!(
            published_pmrem_view_id(state, scene_id),
            Some(initial_pmrem_id)
        );
        assert!(graph_contains_pass(state, "Atmosphere_SkyToCube"));
        assert!(graph_contains_pass(state, "IBL_Compute"));
    }

    #[test]
    fn tone_mapping_rejects_non_3d_lut_without_stale_state() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let image = Image::new(
            2,
            2,
            2,
            ImageDimension::D3,
            PixelFormat::Rgba8Unorm,
            Some(vec![64; 2 * 2 * 2 * 4]),
        );
        let image_handle = assets.images.add(image);
        let mut texture = Texture::new_3d(Some("ToneMap Previous LUT"), image_handle);
        texture.color_space = ColorSpace::Linear;
        let valid_lut = assets.textures.add(texture);
        let invalid_lut = assets.checkerboard(8, 2);
        let mut scene = Scene::new();
        scene.tone_mapping.set_lut_texture(Some(valid_lut));
        let camera = make_camera();

        render_frame(&mut renderer, &mut scene, camera, &assets, 0);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(state.tone_map_pass.has_lut_pipeline());

        scene.tone_mapping.set_lut_texture(Some(invalid_lut));
        scene
            .tone_mapping
            .set_mode(myth_resources::tone_mapping::ToneMappingMode::Linear);
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(graph_contains_pass(state, "ToneMap_Pass"));
        assert!(
            state.tone_map_pass.has_base_pipeline(),
            "an invalid replacement LUT must select the current no-LUT mode instead of reusing stale state"
        );
    }

    #[test]
    fn visible_material_texture_routes_first_frame_mipmaps_before_opaque_draw() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let image_handle = assets.images.add(Image::new(
            8,
            8,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![144; 8 * 8 * 4]),
        ));
        let mut texture = Texture::new_2d(Some("Visible Material Mip Test"), image_handle);
        texture.color_space = ColorSpace::Linear;
        texture.generate_mipmaps = true;
        let texture_handle = assets.textures.add(texture);
        let material = PhysicalMaterial::new(Vec4::ONE);
        material.set_map(Some(texture_handle));
        let mut scene = Scene::new();
        scene.spawn_box(1.0, 1.0, 1.0, material, &assets);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);

        let state = renderer.context.as_ref().expect("renderer state missing");
        let gpu_image = state
            .resource_manager
            .get_texture_image(texture_handle)
            .expect("the visible material must materialize its texture");
        let physical_image_id = gpu_image.id;
        assert_eq!(gpu_image.mip_level_count, 4);
        assert!(gpu_image.mipmaps_submitted());
        assert!(state.mipmap_pass.generator_initialized());
        assert_eq!(
            state
                .graph_storage
                .passes
                .iter()
                .filter(|pass| pass.name == "Asset_Mipmap_Generation")
                .count(),
            0,
            "planned material mip work must be owned directly by its optional mip chain"
        );
        assert_eq!(
            state
                .graph_storage
                .passes
                .iter()
                .filter(|pass| pass.name == "Asset_Texture_Upload")
                .count(),
            0,
            "lazy Asset Texture imports must not allocate proxy upload passes"
        );
        assert_eq!(
            state
                .graph_storage
                .passes
                .iter()
                .filter(|pass| pass.name == "Asset_Texture_Mipmap_Generation")
                .count(),
            1
        );
        assert!(!graph_contains_pass(state, "Skybox_Pass"));

        let execution_names: Vec<_> = state
            .graph_storage
            .execution_queue
            .iter()
            .map(|&index| state.graph_storage.passes[index].name)
            .collect();
        let mipmap = execution_names
            .iter()
            .position(|&name| name == "Asset_Texture_Mipmap_Generation")
            .expect("logical material mipmap producer missing from execution queue");
        let opaque = execution_names
            .iter()
            .position(|&name| name == "Opaque_Pass")
            .expect("opaque consumer missing from execution queue");
        assert!(mipmap < opaque);
        assert!(
            state
                .graph_storage
                .mipmap_batches
                .iter()
                .all(Option::is_none),
            "submitted mipmap batches must release their physical owners"
        );

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(!graph_contains_pass(state, "Asset_Mipmap_Generation"));
        assert!(!graph_contains_pass(
            state,
            "Asset_Texture_Mipmap_Generation"
        ));
        assert_eq!(
            state
                .graph_storage
                .passes
                .iter()
                .filter(|pass| pass.name == "Asset_Texture_Upload")
                .count(),
            0,
            "the stable exact import must remain a resource, not a proxy pass"
        );
        assert_eq!(
            state
                .resource_manager
                .get_texture_image(texture_handle)
                .expect("material texture must remain resident")
                .id,
            physical_image_id
        );
    }

    #[test]
    fn prepass_only_live_graph_does_not_derive_a_dead_main_pipeline() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let image = assets.images.add(Image::new(
            4,
            4,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![192; 4 * 4 * 4]),
        ));
        let texture = assets
            .textures
            .add(Texture::new_2d(Some("Prepass DrawPlan Texture"), image));
        let material = PhysicalMaterial::new(Vec4::ONE);
        material.set_map(Some(texture));
        let mut scene = Scene::new();
        scene.spawn_box(1.0, 1.0, 1.0, material, &assets);
        // Request a prepass; DPE can still discard SSAO and the unused color path.
        scene.ssao.set_enabled(true);
        let camera = make_camera();
        let initial_main_l1_count = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .pipeline_cache
            .fast_pipeline_count();

        renderer
            .begin_frame(&mut scene, camera, &assets, FrameTime::default())
            .expect("frame composer must exist")
            .add_custom_pass(HookStage::BeforePostProcess, |graph, blackboard| {
                let depth = blackboard
                    .scene_depth
                    .expect("HighFidelity graph must publish Prepass depth");
                let output = graph.add_pass("Depth_Only_Test_Root", |builder| {
                    builder.read_texture(depth);
                    let output = builder.create_texture(
                        "Depth_Only_Test_Output",
                        TextureDesc::new_2d(
                            128,
                            128,
                            crate::HDR_TEXTURE_FORMAT,
                            wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                        ),
                    );
                    (DepthOnlyTestRoot, output)
                });
                GraphBlackboard {
                    scene_color: Some(output),
                    ..blackboard
                }
            })
            .render();

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(execution_contains_pass(state, "Pre_Pass"));
        assert!(execution_contains_pass(state, "Depth_Only_Test_Root"));
        assert!(!execution_contains_pass(state, "Opaque_Pass"));
        assert!(!execution_contains_pass(state, "Asset_Texture_Upload"));
        assert!(
            state.resource_manager.get_texture_image(texture).is_some(),
            "the live Prepass must materialize its lazy material texture import"
        );
        assert!(state.prepass.cached_pipeline_count() > 0);
        assert_eq!(
            state.pipeline_cache.fast_pipeline_count(),
            initial_main_l1_count,
            "a dead Opaque DrawPlan must not derive or cache a main pipeline"
        );
        assert_eq!(
            state.resource_manager.model_allocator.len(),
            1,
            "the visible source must still be materialized for the live Prepass plan"
        );
    }

    #[test]
    fn same_handle_asset_reloads_refresh_gpu_state_and_l1_without_duplicate_l2_pipelines() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.ssao.set_enabled(true);
        let mesh_node = scene.spawn_box(
            1.0,
            1.0,
            1.0,
            PhysicalMaterial::new(Vec4::new(0.7, 0.7, 0.7, 1.0)),
            &assets,
        );
        let (geometry_handle, material_handle) = {
            let mesh = scene.meshes.get(mesh_node).expect("test mesh missing");
            (mesh.geometry, mesh.material)
        };
        let camera = make_camera();

        // Warm every steady-state L1/L2 path before recording the baseline.
        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);

        let (
            initial_geometry_identity,
            initial_geometry_layout,
            initial_vertex_buffers,
            initial_material_identity,
            initial_material_layout,
            initial_material_bind_group,
            initial_prepass_l1_count,
            initial_l2_count,
        ) = {
            let state = renderer.context.as_ref().expect("renderer state missing");
            let geometry = state
                .resource_manager
                .get_geometry(geometry_handle)
                .expect("GPU geometry missing");
            let material = state
                .resource_manager
                .get_material(material_handle)
                .expect("GPU material missing");
            (
                geometry.asset_identity,
                geometry.layout_id,
                geometry.vertex_buffer_ids.clone(),
                material.asset_identity,
                material.layout_id,
                material.bind_group_id,
                state.prepass.cached_pipeline_count(),
                state.pipeline_cache.render_pipeline_count(),
            )
        };

        assets.geometries.insert_ready(
            geometry_handle,
            myth_resources::Geometry::new_box(1.0, 1.0, 1.0),
        );
        let (_, reloaded_geometry_version, reloaded_geometry_identity) = assets
            .geometries
            .get_entry_with_identity(geometry_handle)
            .expect("reloaded geometry missing");
        assert_eq!(reloaded_geometry_version, 1);
        assert_ne!(reloaded_geometry_identity, initial_geometry_identity);

        render_frame(&mut renderer, &mut scene, camera, &assets, 2);

        let state = renderer.context.as_ref().expect("renderer state missing");
        let geometry = state
            .resource_manager
            .get_geometry(geometry_handle)
            .expect("reloaded GPU geometry missing");
        assert_eq!(geometry.asset_identity, reloaded_geometry_identity);
        assert_ne!(geometry.vertex_buffer_ids, initial_vertex_buffers);
        assert_eq!(geometry.layout_id, initial_geometry_layout);
        assert_eq!(
            state.prepass.cached_pipeline_count(),
            initial_prepass_l1_count + 1,
            "exact geometry identity must specialize the persistent Prepass L1"
        );
        assert_eq!(
            state.pipeline_cache.render_pipeline_count(),
            initial_l2_count,
            "an equivalent replacement should reuse canonical physical pipelines"
        );

        assets.materials.insert_ready(
            material_handle,
            myth_resources::Material::from(PhysicalMaterial::new(Vec4::new(0.7, 0.7, 0.7, 1.0))),
        );
        let (_, reloaded_material_version, reloaded_material_identity) = assets
            .materials
            .get_entry_with_identity(material_handle)
            .expect("reloaded material missing");
        assert_eq!(reloaded_material_version, 1);
        assert_ne!(reloaded_material_identity, initial_material_identity);

        render_frame(&mut renderer, &mut scene, camera, &assets, 3);

        let state = renderer.context.as_ref().expect("renderer state missing");
        let material = state
            .resource_manager
            .get_material(material_handle)
            .expect("reloaded GPU material missing");
        assert_eq!(material.asset_identity, reloaded_material_identity);
        assert_ne!(material.bind_group_id, initial_material_bind_group);
        assert_eq!(material.layout_id, initial_material_layout);
        assert_eq!(
            state.prepass.cached_pipeline_count(),
            initial_prepass_l1_count + 2,
            "exact material identity must specialize the persistent Prepass L1"
        );
        assert_eq!(
            state.pipeline_cache.render_pipeline_count(),
            initial_l2_count,
            "the canonical L2 must still deduplicate equivalent replacement state"
        );
    }

    #[test]
    fn offscreen_draw_sources_do_not_materialize_gpu_assets() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let image = assets.images.add(Image::new(
            8,
            8,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![91; 8 * 8 * 4]),
        ));
        let mut texture_asset = Texture::new_2d(Some("offscreen material texture"), image);
        texture_asset.generate_mipmaps = true;
        let texture = assets.textures.add(texture_asset);
        let material = PhysicalMaterial::new(Vec4::new(0.6, 0.6, 0.6, 1.0));
        material.set_map(Some(texture));
        let mesh_node = scene.spawn_box(1.0, 1.0, 1.0, material, &assets);
        scene
            .edit_node(mesh_node)
            .set_position(1_000_000.0, 0.0, 0.0);
        scene.update_matrix_world();
        let (geometry_handle, material_handle) = {
            let mesh = scene.meshes.get(mesh_node).expect("test mesh missing");
            (mesh.geometry, mesh.material)
        };

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(state.render_lists.opaque.is_empty());
        assert!(state.render_lists.transparent.is_empty());
        assert_eq!(state.resource_manager.model_allocator.len(), 0);
        assert!(
            state
                .resource_manager
                .get_geometry(geometry_handle)
                .is_none()
        );
        assert!(
            state
                .resource_manager
                .get_material(material_handle)
                .is_none()
        );
        assert!(state.resource_manager.get_texture_image(texture).is_none());
        assert!(!graph_contains_pass(state, "Asset_Texture_Upload"));
        assert!(!graph_contains_pass(
            state,
            "Asset_Texture_Mipmap_Generation"
        ));
    }

    #[test]
    fn transparent_depth_write_summary_tracks_visible_current_frame_intents() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let material =
            UnlitMaterial::new(Vec4::new(0.4, 0.7, 1.0, 0.5)).with_alpha_mode(AlphaMode::Blend);
        assert!(material.settings().depth_write);
        let mesh_node = scene.spawn_box(1.0, 1.0, 1.0, material, &assets);
        let material_handle = scene
            .meshes
            .get(mesh_node)
            .expect("transparent test mesh missing")
            .material;

        let render_ordered = |renderer: &mut Renderer,
                              scene: &mut Scene,
                              frame_count: u64,
                              visible: bool,
                              change_live_alpha: bool| {
            let calls = std::cell::Cell::new(0);
            renderer
                .begin_frame(scene, make_camera(), &assets, FrameTime { frame_count, ..FrameTime::default() })
                .unwrap()
                .with_transparent_order_provider(|view| {
                    calls.set(calls.get() + 1);
                    assert_eq!(view.draws.len(), usize::from(visible));
                    if visible {
                        assert_eq!(view.draws[0].draw.node, mesh_node);
                        assert_eq!(view.draws[0].draw.material, material_handle);
                        assert_eq!(view.draws[0].alpha_mode, AlphaMode::Blend);
                        assert_eq!(view.draws[0].transparent_sort_bias, None);
                    }
                    if change_live_alpha {
                        let material = assets.materials.get(material_handle).unwrap();
                        material.as_unlit().unwrap().set_alpha_mode(AlphaMode::Mask);
                        assert!(!material.is_transparent());
                        assert_eq!(view.draws[0].alpha_mode, AlphaMode::Blend,
                            "provider facts remain the accepted sealed recipe after a live owner changes");
                    }
                    crate::TransparentOrderCohort::new(view.scene.id(), Vec::new()).unwrap()
                })
                .render();
            assert_eq!(
                calls.get(),
                1,
                "one provider call per completed preparation"
            );
            assert!(renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
        };
        render_ordered(&mut renderer, &mut scene, 0, true, false);
        let writer_physical_texture_count;
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert_eq!(state.render_lists.transparent.len(), 1);
            assert!(state.render_lists.transparent_writes_depth);
            let transparent_depth = state
                .graph_storage
                .resources
                .iter()
                .find(|resource| resource.name == "Scene_Depth_Transparent")
                .expect("Composer must declare the exact transparent depth mutation");
            let depth_root = &state.graph_storage.resources[transparent_depth
                .alias_of
                .expect("transparent depth output must alias its input root")
                .index() as usize];
            assert!(
                transparent_depth.physical_index.is_some(),
                "the live transparent depth output must be materialized"
            );
            assert_eq!(
                transparent_depth.physical_index, depth_root.physical_index,
                "the logical depth successor must not allocate another GPU texture"
            );
            writer_physical_texture_count = state
                .graph_storage
                .resources
                .iter()
                .filter(|resource| resource.class() == ResourceClass::Texture)
                .filter(|resource| !resource.is_external)
                .filter_map(|resource| resource.physical_index)
                .collect::<std::collections::BTreeSet<_>>()
                .len();
        }

        scene
            .edit_node(mesh_node)
            .set_position(1_000_000.0, 0.0, 0.0);
        scene.update_matrix_world();
        render_ordered(&mut renderer, &mut scene, 1, false, false);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert!(state.render_lists.transparent.is_empty());
            assert!(!state.render_lists.transparent_writes_depth);
            assert!(
                state
                    .graph_storage
                    .resources
                    .iter()
                    .all(|resource| resource.name != "Scene_Depth_Transparent"),
                "culled intents must not force a depth alias"
            );
        }

        assets
            .materials
            .get(material_handle)
            .expect("transparent test material missing")
            .as_unlit()
            .expect("transparent test material changed type")
            .set_depth_write(false);
        scene.edit_node(mesh_node).set_position(0.0, 0.0, 0.0);
        scene.update_matrix_world();
        render_ordered(&mut renderer, &mut scene, 2, true, true);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert_eq!(state.render_lists.transparent.len(), 1);
            assert!(!state.render_lists.transparent_writes_depth);
            assert!(
                state
                    .graph_storage
                    .resources
                    .iter()
                    .all(|resource| resource.name != "Scene_Depth_Transparent"),
                "read-only transparent materials must preserve the input depth ID"
            );
            let read_only_physical_texture_count = state
                .graph_storage
                .resources
                .iter()
                .filter(|resource| resource.class() == ResourceClass::Texture)
                .filter(|resource| !resource.is_external)
                .filter_map(|resource| resource.physical_index)
                .collect::<std::collections::BTreeSet<_>>()
                .len();
            assert_eq!(
                writer_physical_texture_count, read_only_physical_texture_count,
                "the depth-writing topology must not increase physical texture count"
            );
        }
        render_ordered(&mut renderer, &mut scene, 3, false, false);
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .render_lists
                .transparent
                .is_empty(),
            "the next extraction observes the new opaque mask lane"
        );
    }

    #[test]
    fn same_version_asset_replacement_after_extract_fails_the_graph_attempt_closed() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let mesh_node = scene.spawn_box(1.0, 1.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);
        let (geometry_handle, material_handle) = {
            let mesh = scene.meshes.get(mesh_node).expect("test mesh missing");
            (mesh.geometry, mesh.material)
        };
        let camera = make_camera();

        let composer = renderer
            .begin_frame(&mut scene, camera, &assets, FrameTime::default())
            .expect("frame composer must exist");
        assets.geometries.insert_ready(
            geometry_handle,
            myth_resources::Geometry::new_box(1.0, 1.0, 1.0),
        );
        assert_eq!(assets.geometries.get_version(geometry_handle), Some(1));
        composer.render();

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(
            state.render_lists.opaque.len(),
            1,
            "culling must retain the coherently extracted intent; the graph-build geometry qualification gate is the fail-closed asset-identity boundary"
        );
        assert_eq!(state.resource_manager.model_allocator.len(), 0);
        assert!(
            state
                .resource_manager
                .get_geometry(geometry_handle)
                .is_none()
        );
        assert!(
            state
                .resource_manager
                .get_material(material_handle)
                .is_none(),
            "a geometry generation rejected by the front-door qualification gate must suppress material preparation for that draw source"
        );

        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        let old_gpu_material_identity = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .resource_manager
            .get_material(material_handle)
            .expect("material should recover on the next frame")
            .asset_identity;

        let composer = renderer
            .begin_frame(
                &mut scene,
                camera,
                &assets,
                FrameTime {
                    frame_count: 2,
                    ..FrameTime::default()
                },
            )
            .expect("frame composer must exist");
        assets.materials.insert_ready(
            material_handle,
            myth_resources::Material::from(PhysicalMaterial::new(Vec4::ONE)),
        );
        let (_, replacement_version, replacement_identity) = assets
            .materials
            .get_entry_with_identity(material_handle)
            .expect("replacement material missing");
        assert_eq!(replacement_version, 1);
        assert_ne!(replacement_identity, old_gpu_material_identity);
        composer.render();

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(
            state.render_lists.opaque.len(),
            1,
            "culling must retain the coherently extracted intent; MaterialPlan capture is the fail-closed asset-identity boundary"
        );
        assert_eq!(state.resource_manager.model_allocator.len(), 0);
        assert_eq!(
            state
                .resource_manager
                .get_material(material_handle)
                .expect("the previous persistent GPU material may remain cached")
                .asset_identity,
            old_gpu_material_identity,
            "the stale graph attempt must not publish the replacement into mixed old/new state"
        );

        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(state.render_lists.opaque.len(), 1);
        assert_eq!(
            state
                .resource_manager
                .get_material(material_handle)
                .expect("replacement material should recover on the next extraction")
                .asset_identity,
            replacement_identity
        );
    }

    #[test]
    fn post_prepass_material_epoch_drift_rejects_shared_direct_streams_and_l1() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.ssao.set_enabled(true);
        let mesh = scene.spawn_box(1.0, 1.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);
        let material_handle = scene.meshes.get(mesh).expect("test mesh missing").material;
        let captured_epoch = assets
            .materials
            .get(material_handle)
            .expect("test material missing")
            .as_renderable()
            .version();
        let initial_prepass_l1_count = renderer
            .context
            .as_ref()
            .expect("renderer state missing")
            .prepass
            .cached_pipeline_count();
        let drifted_opaque_command_count = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let drifted_prepass_command_count = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let drifted_opaque_command_count_ref = &drifted_opaque_command_count;
        let drifted_prepass_command_count_ref = &drifted_prepass_command_count;

        renderer
            .begin_frame(&mut scene, make_camera(), &assets, FrameTime::default())
            .expect("frame composer must exist")
            .add_custom_pass(HookStage::BeforePostProcess, move |graph, blackboard| {
                let scene_depth = blackboard
                    .scene_depth
                    .expect("HighFidelity graph must publish Prepass depth");
                let opaque_submission = scene_submission_for_test_pass(graph, "Opaque_Pass");
                let prepass_submission = scene_submission_for_test_pass(graph, "Pre_Pass");
                graph.add_pass("Material_Epoch_Drift_Test", |builder| {
                    builder.read_texture(scene_depth);
                    builder.mark_side_effect();
                    (
                        MaterialEpochGateTestRoot {
                            drift_material: Some(material_handle),
                            opaque_submission,
                            prepass_submission,
                            opaque_command_count: drifted_opaque_command_count_ref,
                            prepass_command_count: drifted_prepass_command_count_ref,
                        },
                        (),
                    )
                });
                blackboard
            })
            .render();

        let state = renderer.context.as_ref().expect("renderer state missing");
        let execution_names: Vec<_> = state
            .graph_storage
            .execution_queue
            .iter()
            .map(|&index| state.graph_storage.passes[index].name)
            .collect();
        let prepass_position = execution_names
            .iter()
            .position(|&name| name == "Pre_Pass")
            .expect("Prepass must remain DPE-live");
        let drift_position = execution_names
            .iter()
            .position(|&name| name == "Material_Epoch_Drift_Test")
            .expect("the side-effect epoch-drift pass must remain DPE-live");
        assert!(
            prepass_position < drift_position,
            "the test mutation must occur after Prepass gathered its recipe"
        );
        assert!(
            execution_names.contains(&"Opaque_Pass"),
            "the shared Opaque plan must remain DPE-live"
        );
        assert_ne!(
            assets
                .materials
                .get(material_handle)
                .expect("test material missing after drift")
                .as_renderable()
                .version(),
            captured_epoch
        );
        assert_eq!(
            state.prepass.cached_pipeline_count(),
            initial_prepass_l1_count,
            "a rejected final epoch must not publish the speculative Prepass pipeline into L1"
        );
        assert_eq!(
            drifted_opaque_command_count.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the final source gate must fail the Opaque stream closed"
        );
        assert_eq!(
            drifted_prepass_command_count.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the final source gate must fail the already-gathered Prepass stream closed"
        );

        let recovered_opaque_command_count = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let recovered_prepass_command_count = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let recovered_opaque_command_count_ref = &recovered_opaque_command_count;
        let recovered_prepass_command_count_ref = &recovered_prepass_command_count;
        renderer
            .begin_frame(
                &mut scene,
                make_camera(),
                &assets,
                FrameTime {
                    frame_count: 1,
                    ..FrameTime::default()
                },
            )
            .expect("recovery frame composer must exist")
            .add_custom_pass(HookStage::BeforePostProcess, move |graph, blackboard| {
                let scene_depth = blackboard
                    .scene_depth
                    .expect("HighFidelity graph must publish Prepass depth");
                let opaque_submission = scene_submission_for_test_pass(graph, "Opaque_Pass");
                let prepass_submission = scene_submission_for_test_pass(graph, "Pre_Pass");
                graph.add_pass("Material_Epoch_Recovery_Probe", |builder| {
                    builder.read_texture(scene_depth);
                    builder.mark_side_effect();
                    (
                        MaterialEpochGateTestRoot {
                            drift_material: None,
                            opaque_submission,
                            prepass_submission,
                            opaque_command_count: recovered_opaque_command_count_ref,
                            prepass_command_count: recovered_prepass_command_count_ref,
                        },
                        (),
                    )
                });
                blackboard
            })
            .render();

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(
            state.prepass.cached_pipeline_count() > initial_prepass_l1_count,
            "the next coherent attempt must publish the recovered Prepass L1"
        );
        assert_eq!(
            recovered_opaque_command_count.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        assert_eq!(
            recovered_prepass_command_count.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
    }

    #[test]
    fn compact_frame_source_history_maps_back_to_the_nonzero_extracted_item() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        spawn_test_morph_box(&mut scene, &assets);
        spawn_test_morph_box(&mut scene, &assets);
        let mut nodes = scene
            .meshes
            .iter()
            .map(|(node, _)| node)
            .collect::<Vec<_>>();
        nodes.sort_unstable_by_key(|node| crate::graph::render_world::node_order(*node));
        let [culled_node, visible_node] = nodes.as_slice() else {
            panic!("expected exactly two test meshes");
        };
        let (culled_node, visible_node) = (*culled_node, *visible_node);
        scene
            .edit_node(culled_node)
            .set_position(1_000_000.0, 0.0, 0.0);
        for (node, influence) in [(culled_node, 0.25), (visible_node, 1.0)] {
            let mesh = scene.meshes.get_mut(node).expect("test mesh missing");
            mesh.set_morph_target_influence(0, influence);
        }
        scene.update_matrix_world();

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert_eq!(state.render_frame.extracted_scene.render_items.len(), 2);
            assert_eq!(state.render_lists.frame_source_count(), 1);
            let extracted = state
                .render_lists
                .extracted_source(crate::graph::frame::FrameSourceId::from_index(0))
                .expect("visible frame source mapping missing");
            assert_eq!(extracted.index(), 1);
            assert_eq!(
                state.render_frame.extracted_scene.render_items[extracted.index()].node_handle,
                visible_node
            );
        }

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);
        let state = renderer.context.as_ref().unwrap();
        let visible = state
            .render_frame
            .view_poses
            .morph_buffer(visible_node)
            .expect("visible view Morph pose missing")
            .read();
        assert!((visible.prev_weights[0].x - 1.0).abs() <= f32::EPSILON);
        drop(visible);

        assert!(
            state
                .render_frame
                .view_poses
                .morph_buffer(culled_node)
                .is_none()
        );
    }

    #[test]
    fn morph_velocity_pipeline_compiles_and_submits_in_the_default_feature_set() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let mesh_node =
            spawn_test_morph_box_with_delta(&mut scene, &assets, Vec3::new(0.5, 0.0, 0.0));
        scene
            .meshes
            .get_mut(mesh_node)
            .expect("morph mesh missing")
            .set_morph_target_influence(0, 1.0);
        scene.update_matrix_world();

        render_frame(&mut renderer, &mut scene, make_taa_camera(), &assets, 0);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(execution_contains_pass(state, "Pre_Pass"));
        assert!(
            state
                .graph_storage
                .resources
                .iter()
                .any(|resource| resource.name == "Velocity_Buffer")
                && execution_contains_pass(state, "TAA_Resolve"),
            "the smoke test must compile the morph + velocity shader variant"
        );
    }

    #[cfg(feature = "debug_view")]
    #[test]
    fn morph_velocity_fast_and_previous_only_paths_reach_the_velocity_buffer() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        // Target 0 deliberately has no delta. Driving targets 1 and 2 proves
        // that the shader consumes packed indices rather than the
        // zero-initialized default slot value.
        let mesh_node = spawn_test_morph_box_with_deltas(
            &mut scene,
            &assets,
            &[
                Vec3::ZERO,
                Vec3::new(0.5, 0.0, 0.0),
                Vec3::new(-0.5, 0.0, 0.0),
            ],
        );
        scene.update_matrix_world();

        let mut camera = make_camera();
        camera.debug_view.mode = DebugViewMode::Velocity;
        camera.debug_view.custom_scale = 100.0;

        scene
            .meshes
            .get_mut(mesh_node)
            .expect("morph mesh missing")
            .set_morph_target_influence(1, 1.0);
        render_frame(&mut renderer, &mut scene, camera, &assets, 0);

        // The ordered index sets match, so this frame must take the shared
        // fetch fast path while using the independently packed prev weight.
        scene
            .meshes
            .get_mut(mesh_node)
            .expect("morph mesh missing")
            .set_morph_target_influence(1, 0.5);
        render_frame(&mut renderer, &mut scene, camera, &assets, 1);
        let fast_transition_energy = rgb_energy(
            &renderer
                .readback_pixels()
                .expect("fast velocity transition readback failed"),
        );

        // An identical current/previous pair provides the adapter-local
        // zero-motion control for the fast path.
        render_frame(&mut renderer, &mut scene, camera, &assets, 2);
        let fast_steady_energy = rgb_energy(
            &renderer
                .readback_pixels()
                .expect("fast steady velocity readback failed"),
        );

        assert!(
            fast_transition_energy > fast_steady_energy.saturating_add(1_024),
            "a same-index morph transition must survive the shared-fetch path: \
             transition RGB energy {fast_transition_energy}, steady RGB energy \
             {fast_steady_energy}"
        );

        // Both sides are nonempty and disjoint. This exercises both loops in
        // the independent-index shader path, rather than only the 1→0 edge.
        {
            let mesh = scene.meshes.get_mut(mesh_node).expect("morph mesh missing");
            mesh.set_morph_target_influence(1, 0.0);
            mesh.set_morph_target_influence(2, 0.5);
        }
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        let disjoint_transition_energy = rgb_energy(
            &renderer
                .readback_pixels()
                .expect("disjoint velocity transition readback failed"),
        );

        render_frame(&mut renderer, &mut scene, camera, &assets, 4);
        let disjoint_steady_energy = rgb_energy(
            &renderer
                .readback_pixels()
                .expect("disjoint steady velocity readback failed"),
        );

        assert!(
            disjoint_transition_energy > disjoint_steady_energy.saturating_add(1_024),
            "an A→B morph transition must survive both independent target loops: \
             transition RGB energy {disjoint_transition_energy}, steady RGB energy \
             {disjoint_steady_energy}"
        );

        // This transition is the critical slow-path case: the current active
        // set is empty, while the last submitted frame still contains target
        // 2. The shader must fetch that nonzero previous index independently.
        scene
            .meshes
            .get_mut(mesh_node)
            .expect("morph mesh missing")
            .set_morph_target_influence(2, 0.0);
        render_frame(&mut renderer, &mut scene, camera, &assets, 5);
        let previous_only_energy = rgb_energy(
            &renderer
                .readback_pixels()
                .expect("previous-only velocity readback failed"),
        );

        render_frame(&mut renderer, &mut scene, camera, &assets, 6);
        let empty_steady_energy = rgb_energy(
            &renderer
                .readback_pixels()
                .expect("empty steady velocity readback failed"),
        );

        assert!(
            previous_only_energy > empty_steady_energy.saturating_add(1_024),
            "a 1→0 morph transition must survive the independent previous-target loop: \
             transition RGB energy {previous_only_energy}, steady RGB energy \
             {empty_steady_energy}"
        );
    }

    #[test]
    fn group2_recipe_matrix_shares_rigid_l0_without_erasing_morph_or_skin_bindings() {
        let mut renderer = init_headless_renderer();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let box_node = scene.spawn_box(1.0, 1.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);
        let material = scene
            .meshes
            .get(box_node)
            .expect("box mesh missing")
            .material;
        let sphere_node = scene.spawn_sphere(0.5, material, &assets);
        scene.edit_node(box_node).set_position(-0.75, 0.0, 0.0);
        scene.edit_node(sphere_node).set_position(0.75, 0.0, 0.0);
        scene.update_matrix_world();
        for node in [box_node, sphere_node] {
            assert!(
                !scene
                    .meshes
                    .get(node)
                    .expect("rigid mesh missing")
                    .morph_uniforms
                    .is_initialized(),
                "a rigid mesh must not allocate its unused morph uniform"
            );
        }

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(state.render_lists.opaque.len(), 2);
        assert_eq!(state.resource_manager.rigid_object_bind_group_l0_len(), 1);
        assert_eq!(
            state.resource_manager.cached_object_bind_group_ids().len(),
            1
        );
        assert!(
            state.resource_manager.rigid_object_bind_group_l0_hits() > 0,
            "the second distinct rigid mesh must share the first model-only Group 2"
        );
        for node in [box_node, sphere_node] {
            assert!(
                !scene
                    .meshes
                    .get(node)
                    .expect("rigid mesh missing")
                    .morph_uniforms
                    .is_initialized(),
                "a rigid render must not initialize its unused morph uniform"
            );
        }
        let hits_before = state.resource_manager.rigid_object_bind_group_l0_hits();
        let uploads_before = state.resource_manager.model_buffer_upload_count();
        let bind_groups_before = state.resource_manager.cached_object_bind_group_ids();

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(
            state.resource_manager.rigid_object_bind_group_l0_hits() > hits_before,
            "the stable rigid source must bypass ResourceBuilder on its warm frame"
        );
        assert_eq!(
            state.resource_manager.cached_object_bind_group_ids(),
            bind_groups_before,
            "an L0 hit must retain the exact persistent BindGroup owner"
        );
        assert_eq!(
            state.resource_manager.model_buffer_upload_count(),
            uploads_before,
            "an identical static model stream must not enqueue a redundant queue write"
        );
        let warm_model_buffer = state
            .resource_manager
            .get_gpu_buffer_by_cpu_id(state.resource_manager.model_buffer_id())
            .expect("warm model buffer missing");
        assert_eq!(
            warm_model_buffer.last_used_frame,
            state.resource_manager.frame_index(),
            "a no-upload flush must still keep the model buffer live for resources-first pruning"
        );

        // The owning exact-key entry is intentionally not touched on every
        // rigid L0 hit. Pruning must first fold the shortcut's liveness back
        // into that owner rather than evicting a still-live bind group.
        let state = renderer.context.as_mut().expect("renderer state missing");
        state.resource_manager.prune(0);
        assert_eq!(
            state.resource_manager.cached_object_bind_group_ids(),
            bind_groups_before,
            "an L0-only warm hit must keep its exact owner alive across pruning"
        );
        assert_eq!(state.resource_manager.rigid_object_bind_group_l0_len(), 1);

        let morph_node = spawn_test_morph_box(&mut scene, &assets);
        scene.edit_node(morph_node).set_position(-1.5, 0.0, 0.0);

        let skinned_node =
            scene.spawn_box(0.5, 0.5, 0.5, PhysicalMaterial::new(Vec4::ONE), &assets);
        scene.edit_node(skinned_node).set_position(0.0, 0.0, 0.0);
        let bone = scene.create_node();
        let skeleton = Skeleton::new(
            "Group2 Recipe Matrix Skeleton",
            vec![bone],
            vec![Affine3A::IDENTITY],
            0,
        );
        let skin_buffer_id = skeleton.joint_matrices.id();
        let skeleton_key = scene.add_skeleton(skeleton);
        scene.bind_skeleton(skinned_node, skeleton_key, BindMode::Attached);
        assert!(
            !scene
                .meshes
                .get(skinned_node)
                .expect("skinned mesh missing")
                .morph_uniforms
                .is_initialized(),
            "binding a skeleton alone must not eagerly allocate a morph uniform"
        );

        let stale_node = scene.spawn_box(0.5, 0.5, 0.5, PhysicalMaterial::new(Vec4::ONE), &assets);
        scene.edit_node(stale_node).set_position(1.5, 0.0, 0.0);
        let stale_skeleton = scene.add_skeleton(Skeleton::new(
            "Removed Group2 Recipe Skeleton",
            vec![bone],
            vec![Affine3A::IDENTITY],
            0,
        ));
        assert!(scene.skeleton_pool.remove(stale_skeleton).is_some());
        scene.bind_skeleton(stale_node, stale_skeleton, BindMode::Attached);
        scene.update_matrix_world();

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 2);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(state.resource_manager.rigid_object_bind_group_l0_len(), 1);
        assert!(
            !scene
                .meshes
                .get(skinned_node)
                .expect("skinned mesh missing")
                .morph_uniforms
                .is_initialized(),
            "a skin-only draw must not allocate an unused morph uniform"
        );
        assert!(
            !scene
                .meshes
                .get(stale_node)
                .expect("stale-skeleton mesh missing")
                .morph_uniforms
                .is_initialized(),
            "a missing skeleton falls back to rigid and must remain lazy"
        );
        let morph_buffer_id = state
            .render_frame
            .view_poses
            .morph_buffer(morph_node)
            .expect("view morph history missing")
            .id();
        for buffer_id in [morph_buffer_id, skin_buffer_id] {
            assert!(
                state
                    .resource_manager
                    .get_gpu_buffer_by_cpu_id(buffer_id)
                    .is_some(),
                "morph and skin recipes must preserve their required Group 2 bindings"
            );
        }
        let stale_item = state
            .render_frame
            .extracted_scene
            .render_items
            .iter()
            .find(|item| item.node_handle == stale_node)
            .expect("stale-skeleton item missing");
        assert!(stale_item.skeleton.is_none());
        assert_eq!(stale_item.item_variant_flags & (1 << 1), 0);
        assert!(!stale_item.item_shader_defines().contains("HAS_SKINNING"));
    }

    #[test]
    fn model_buffer_resize_and_ttl_recreation_never_leave_stale_object_bindings() {
        let mut renderer = init_headless_renderer_with_model_capacity(4);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let mesh_node = scene.spawn_box(
            1.0,
            1.0,
            1.0,
            PhysicalMaterial::new(Vec4::new(0.5, 0.5, 0.5, 1.0)),
            &assets,
        );
        let template = scene
            .meshes
            .get(mesh_node)
            .expect("test mesh missing")
            .clone();

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(state.render_lists.opaque.len(), 1);
        let old_object_bind_group_ids = state.resource_manager.cached_object_bind_group_ids();
        assert!(
            !old_object_bind_group_ids.is_empty(),
            "the first submitted draw must populate the persistent object cache"
        );
        let model_buffer = state
            .resource_manager
            .get_gpu_buffer_by_cpu_id(state.resource_manager.model_buffer_id())
            .expect("model buffer missing");
        let old_model_physical_id = model_buffer.id;
        let old_model_size = model_buffer.size;
        let old_upload_count = state.resource_manager.model_buffer_upload_count();
        assert!(
            state
                .resource_manager
                .rigid_object_bind_group_l0_contains_model(old_model_physical_id)
        );

        for index in 0..4 {
            let node = scene.add_mesh(template.clone());
            // Identical model payloads intentionally share one uniform slot;
            // distinct visible transforms must exceed the four-slot arena.
            let offset = (index + 1) as f32 * 0.125;
            scene
                .edit_node(node)
                .set_position(offset, offset * 0.5, 0.0);
        }
        scene.update_matrix_world();

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);

        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(state.render_lists.opaque.len(), 5);
        let model_buffer = state
            .resource_manager
            .get_gpu_buffer_by_cpu_id(state.resource_manager.model_buffer_id())
            .expect("resized model buffer missing");
        assert!(model_buffer.size > old_model_size);
        assert_ne!(model_buffer.id, old_model_physical_id);
        assert!(
            state.resource_manager.model_buffer_upload_count() > old_upload_count,
            "a resized and expanded model stream must upload the new exact payload"
        );
        assert!(
            !state
                .resource_manager
                .rigid_object_bind_group_l0_contains_model(old_model_physical_id),
            "model-buffer resize must invalidate non-owning L0 entries"
        );
        for old_object_bind_group_id in &old_object_bind_group_ids {
            assert!(
                state
                    .resource_manager
                    .get_cached_bind_group(*old_object_bind_group_id)
                    .is_none(),
                "resizing must evict every object BindGroup that owns the old buffer"
            );
        }

        let stride = crate::core::gpu::ModelBufferAllocator::uniform_stride().get();
        assert!(
            state.render_lists.opaque.len() as u64 * stride <= model_buffer.size,
            "every live source model range must fit the final physical buffer"
        );
        let new_object_bind_group_ids = state.resource_manager.cached_object_bind_group_ids();
        assert!(!new_object_bind_group_ids.is_empty());
        assert!(
            new_object_bind_group_ids
                .iter()
                .all(|id| !old_object_bind_group_ids.contains(id))
        );
        let resized_physical_id = model_buffer.id;
        let resized_bind_group_id = new_object_bind_group_ids[0];

        let state = renderer.context.as_mut().expect("renderer state missing");
        let logical_id = state.resource_manager.model_buffer_id();
        state.resource_manager.next_frame();
        state.resource_manager.prune(0);
        assert!(
            state
                .resource_manager
                .get_gpu_buffer_by_cpu_id(logical_id)
                .is_none()
        );
        assert!(
            state
                .resource_manager
                .get_cached_bind_group(resized_bind_group_id)
                .is_none()
        );
        assert_eq!(state.resource_manager.rigid_object_bind_group_l0_len(), 0);

        state.resource_manager.flush_model_buffers();
        let recreated = state
            .resource_manager
            .get_gpu_buffer_by_cpu_id(logical_id)
            .expect("model buffer must be recreated before the next prepare");
        assert_ne!(recreated.id, resized_physical_id);
        let recreated_physical_id = recreated.id;
        assert_eq!(state.resource_manager.rigid_object_bind_group_l0_len(), 0);
        for stale_bind_group_id in old_object_bind_group_ids
            .iter()
            .copied()
            .chain(std::iter::once(resized_bind_group_id))
        {
            assert!(
                state
                    .resource_manager
                    .get_cached_bind_group(stale_bind_group_id)
                    .is_none(),
                "recreating the model buffer must not revive a stale object BindGroup"
            );
        }

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 2);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert_eq!(state.resource_manager.rigid_object_bind_group_l0_len(), 1);
        assert!(
            state
                .resource_manager
                .rigid_object_bind_group_l0_contains_model(recreated_physical_id),
            "the first post-recreation draw must publish only the new physical generation"
        );
        assert!(
            !state
                .resource_manager
                .rigid_object_bind_group_l0_contains_model(old_model_physical_id)
                && !state
                    .resource_manager
                    .rigid_object_bind_group_l0_contains_model(resized_physical_id),
            "old model-buffer generations must never reappear in the rigid shortcut"
        );
        let post_recreation_bind_group_ids = state.resource_manager.cached_object_bind_group_ids();
        assert!(
            post_recreation_bind_group_ids.iter().all(|id| {
                !old_object_bind_group_ids.contains(id) && *id != resized_bind_group_id
            }),
            "post-recreation draws must create a fresh exact BindGroup owner"
        );
    }

    #[test]
    fn gpu_driven_unsupported_morph_reports_typed_required_failure() {
        // An unsupported morph source falls back before adding GPU topology
        // in Auto, while Required fails with a stable typed reason.
        let auto_assets = AssetServer::new();
        let mut auto_scene = Scene::new();
        spawn_test_morph_box(&mut auto_scene, &auto_assets);
        let mut auto = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Auto);
        render_frame(&mut auto, &mut auto_scene, make_camera(), &auto_assets, 0);
        let auto_state = auto.context.as_ref().expect("renderer state missing");
        assert!(!graph_contains_pass(auto_state, "GpuScene_Patch"));
        assert!(!graph_contains_pass(auto_state, "GpuScene_Cull"));
        assert_eq!(
            auto.latest_rdg_diagnostics().unwrap().outcome(),
            RdgAttemptOutcome::Submitted
        );

        let required_assets = AssetServer::new();
        let mut required_scene = Scene::new();
        spawn_test_morph_box(&mut required_scene, &required_assets);
        let mut required = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Required);
        render_frame(
            &mut required,
            &mut required_scene,
            make_camera(),
            &required_assets,
            0,
        );
        let outcome = required.latest_rdg_diagnostics().unwrap().outcome();
        if required
            .gpu_driven_capabilities()
            .is_some_and(GpuDrivenCapabilities::supports_indirect_primitives)
        {
            assert_eq!(
                outcome,
                RdgAttemptOutcome::GpuDrivenFailed(RdgGpuDrivenFailure::MorphTargets)
            );
        } else {
            assert_eq!(
                outcome,
                RdgAttemptOutcome::GpuDrivenFailed(RdgGpuDrivenFailure::UnsupportedDevice)
            );
        }
    }

    #[test]
    fn gpu_driven_required_basic_forward_closes_patch_cull_indirect_and_warm_publication() {
        let mut renderer = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Required);
        if !renderer
            .gpu_driven_capabilities()
            .is_some_and(GpuDrivenCapabilities::supports_indirect_primitives)
        {
            return;
        }
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let color = Vec4::new(0.7, 0.2, 0.1, 1.0);
        scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(color), &assets);

        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        {
            let state = renderer.context.as_ref().expect("renderer state missing");
            assert_eq!(
                renderer.latest_rdg_diagnostics().unwrap().outcome(),
                RdgAttemptOutcome::Submitted
            );
            assert!(execution_contains_pass(state, "GpuScene_Patch"));
            assert!(execution_contains_pass(state, "GpuScene_Cull"));
            assert!(execution_contains_pass(state, "SimpleForward_Pass"));
            let main = renderer
                .latest_rdg_diagnostics()
                .expect("RDG diagnostics missing")
                .scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
            assert_eq!(
                main.selected_backend(),
                RdgSceneSubmissionBackend::GpuDriven
            );
            assert_eq!(
                main.selection_reason(),
                RdgSceneSubmissionSelectionReason::Required
            );
            assert_eq!(main.live_backend(), RdgSceneSubmissionBackend::GpuDriven);
            let policy = renderer
                .latest_rdg_diagnostics()
                .expect("RDG diagnostics missing")
                .gpu_driven_policy();
            assert_eq!(policy.extracted_item_count(), 1);
            assert_eq!(policy.retained_candidate_count(), 1);
            assert_eq!(policy.retained_bin_count(), 1);
            assert_eq!(policy.minimum_cohort_members(), 1);
            assert!(policy.exact_evaluated());
        }

        // The exact submitted table revision is acknowledged in the same
        // frame. A stable warm frame imports it read-only but still executes
        // Cull and the indirect draw.
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 1);
        let state = renderer.context.as_ref().expect("renderer state missing");
        assert!(!execution_contains_pass(state, "GpuScene_Patch"));
        assert!(execution_contains_pass(state, "GpuScene_Cull"));
    }

    #[test]
    fn gpu_driven_packed_shadow_families_match_cpu_and_change_lit_pixels() {
        // The portable tier binds each visible partition as an exact Group 2
        // range and keeps every indirect `first_instance` at zero.
        let mut gpu_renderer =
            init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Required);
        if !gpu_renderer
            .gpu_driven_capabilities()
            .is_some_and(GpuDrivenCapabilities::supports_indirect_primitives)
        {
            return;
        }
        let (gpu_assets, mut gpu_scene) = make_gpu_scene_shadow_fixture(true);

        render_frame(
            &mut gpu_renderer,
            &mut gpu_scene,
            make_shadow_camera(),
            &gpu_assets,
            0,
        );
        {
            let state = gpu_renderer
                .context
                .as_ref()
                .expect("renderer state missing");
            assert_eq!(
                gpu_renderer.latest_rdg_diagnostics().unwrap().outcome(),
                RdgAttemptOutcome::Submitted
            );
            assert!(execution_contains_pass(state, "GpuScene_Patch"));
            assert!(execution_contains_pass(state, "GpuScene_Cull"));
            assert!(execution_contains_pass(state, "GpuScene_Shadow_2D_Cull"));
            assert!(execution_contains_pass(state, "GpuScene_Shadow_Cube_Cull"));
            assert!(execution_contains_pass(state, "Shadow_2D_Pass"));
            assert!(execution_contains_pass(state, "Shadow_Cube_Pass"));
            assert_eq!(state.gpu_scene.active_batch_descriptors().len(), 2);
            assert_eq!(
                state
                    .graph_storage
                    .passes
                    .iter()
                    .filter(|pass| pass.name == "GpuScene_Shadow_2D_Cull")
                    .count(),
                1,
                "all directional/spot views must share one packed 2D-family Cull"
            );
            assert_eq!(
                state
                    .graph_storage
                    .passes
                    .iter()
                    .filter(|pass| pass.name == "GpuScene_Shadow_Cube_Cull")
                    .count(),
                1,
                "all point-light faces must share one packed cube-family Cull"
            );
        }
        let gpu_pixels = gpu_renderer
            .readback_pixels()
            .expect("GPU-driven shadow readback failed");

        // The retained CpuDirect renderer remains the executable oracle for
        // both shadow-map rasterization and final shadow sampling.
        let mut cpu_renderer =
            init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let (cpu_assets, mut cpu_scene) = make_gpu_scene_shadow_fixture(true);
        render_frame(
            &mut cpu_renderer,
            &mut cpu_scene,
            make_shadow_camera(),
            &cpu_assets,
            0,
        );
        let cpu_pixels = cpu_renderer
            .readback_pixels()
            .expect("CpuDirect shadow readback failed");
        assert_eq!(gpu_pixels, cpu_pixels);

        // Prove that the fixture observes projected shadowing rather than
        // merely executing equivalent but visually unused shadow passes.
        let mut unshadowed_renderer =
            init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let (unshadowed_assets, mut unshadowed_scene) = make_gpu_scene_shadow_fixture(false);
        render_frame(
            &mut unshadowed_renderer,
            &mut unshadowed_scene,
            make_shadow_camera(),
            &unshadowed_assets,
            0,
        );
        let unshadowed_pixels = unshadowed_renderer
            .readback_pixels()
            .expect("unshadowed oracle readback failed");
        let changed_pixels = cpu_pixels
            .chunks_exact(4)
            .zip(unshadowed_pixels.chunks_exact(4))
            .filter(|(shadowed, unshadowed)| shadowed[..3] != unshadowed[..3])
            .count();
        assert!(
            changed_pixels >= 32,
            "shadow-enabled fixture changed only {changed_pixels} pixels"
        );
    }

    #[test]
    fn gpu_driven_multi_bin_textures_retain_all_producers_and_match_cpu() {
        let mut gpu_renderer = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Required);
        if !gpu_renderer
            .gpu_driven_capabilities()
            .is_some_and(GpuDrivenCapabilities::supports_indirect_primitives)
        {
            return;
        }
        let (gpu_assets, mut gpu_scene, gpu_textures) = make_gpu_scene_textured_fixture();

        render_frame(
            &mut gpu_renderer,
            &mut gpu_scene,
            make_camera(),
            &gpu_assets,
            0,
        );
        let gpu_state = gpu_renderer
            .context
            .as_ref()
            .expect("renderer state missing");
        assert!(execution_contains_pass(gpu_state, "GpuScene_Patch"));
        assert!(execution_contains_pass(gpu_state, "GpuScene_Cull"));
        assert_eq!(gpu_state.gpu_scene.active_batch_descriptors().len(), 2);
        assert_eq!(
            gpu_state.render_lists.gpu_opaque_representatives().count(),
            2
        );
        for texture in gpu_textures {
            let image = gpu_state
                .resource_manager
                .get_texture_image(texture)
                .expect("every live GPU-driven material texture must be resident");
            assert_eq!(image.mip_level_count, 4);
            assert!(image.mipmaps_submitted());
        }
        let execution_names: Vec<_> = gpu_state
            .graph_storage
            .execution_queue
            .iter()
            .map(|&index| gpu_state.graph_storage.passes[index].name)
            .collect();
        let forward = execution_names
            .iter()
            .position(|&name| name == "SimpleForward_Pass")
            .expect("GPU-driven forward consumer missing");
        let mipmap_positions: Vec<_> = execution_names
            .iter()
            .enumerate()
            .filter_map(|(index, &name)| {
                (name == "Asset_Texture_Mipmap_Generation").then_some(index)
            })
            .collect();
        assert_eq!(mipmap_positions.len(), 2);
        assert!(mipmap_positions.into_iter().all(|index| index < forward));
        let gpu_pixels = gpu_renderer
            .readback_pixels()
            .expect("textured multi-bin GPU Scene readback failed");
        let red_pixels = gpu_pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[0] > pixel[1].saturating_add(48) && pixel[0] > pixel[2])
            .count();
        let blue_pixels = gpu_pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[2] > pixel[1].saturating_add(48) && pixel[2] > pixel[0])
            .count();
        assert!(
            red_pixels >= 32,
            "red texture affected only {red_pixels} pixels"
        );
        assert!(
            blue_pixels >= 32,
            "blue texture affected only {blue_pixels} pixels"
        );

        let mut cpu_renderer = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Off);
        let (cpu_assets, mut cpu_scene, _) = make_gpu_scene_textured_fixture();
        render_frame(
            &mut cpu_renderer,
            &mut cpu_scene,
            make_camera(),
            &cpu_assets,
            0,
        );
        let cpu_pixels = cpu_renderer
            .readback_pixels()
            .expect("textured multi-bin CpuDirect readback failed");
        assert_eq!(gpu_pixels, cpu_pixels);
    }
    #[test]
    fn taa_depth_is_demand_driven_and_cas_isolates_history() {
        use crate::graph::core::HookDepthRequirement;
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let camera = make_taa_camera();
        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        let state = renderer.context.as_ref().unwrap();
        assert!(execution_contains_pass(state, "TAA_Resolve"));
        assert!(!graph_contains_pass(state, "Transparent_Pass"));
        assert!(!graph_contains_pass(state, "Post_TAA_Depth_Prepass"));
        assert!(
            state
                .graph_storage
                .resources
                .iter()
                .all(|r| r.name != "TAA_Resolved"),
            "CAS already allocates an isolated output, so no full-size TAA copy is needed"
        );

        renderer
            .begin_frame(&mut scene, camera, &assets, FrameTime::default())
            .unwrap()
            .add_custom_pass_with_depth(
                HookStage::BeforePostProcess,
                HookDepthRequirement::None,
                |_, cursor| cursor,
            )
            .render();
        assert!(!graph_contains_pass(
            renderer.context.as_ref().unwrap(),
            "Post_TAA_Depth_Prepass"
        ));

        let mut unsharpened = camera;
        unsharpened.aa_mode = AntiAliasingMode::TAA(myth_resources::TaaSettings {
            sharpen_intensity: 0.0,
            ..Default::default()
        });
        render_frame(&mut renderer, &mut scene, unsharpened, &assets, 2);
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .graph_storage
                .resources
                .iter()
                .any(|r| r.name == "TAA_Resolved"),
            "without CAS, retain isolation before possible in-place writers"
        );

        // Legacy hooks retain the output-grid contract even if their callback
        // happens not to use it this frame.
        renderer
            .begin_frame(&mut scene, camera, &assets, FrameTime::default())
            .unwrap()
            .add_custom_pass(HookStage::BeforePostProcess, |_, cursor| cursor)
            .render();
        assert!(graph_contains_pass(
            renderer.context.as_ref().unwrap(),
            "Post_TAA_Depth_Prepass"
        ));

        let mut batch = helper_test_batch();
        batch.depth_mode = myth_gizmos::HelperDepthMode::Scene;
        scene.replace_helper_batches(vec![batch]);
        render_frame(&mut renderer, &mut scene, camera, &assets, 3);
        assert!(execution_contains_pass(
            renderer.context.as_ref().unwrap(),
            "Post_TAA_Depth_Prepass"
        ));

        // The optional post-TAA depth raster is decided after Auto preflight.
        // Exercise the actual backend and image: no copied policy formula or
        // assertion of an internal submission-count field stands in for this.
        let mut completed_cases = 0;
        let mut total_frames = 0;
        for candidates in [32, 48] {
            let mut auto =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Auto);
            let supported = auto.gpu_driven_capabilities().is_some_and(
                crate::core::context::GpuDrivenCapabilities::supports_indirect_primitives,
            );
            if !supported {
                eprintln!(
                    "E11_AUTO_DEPTH_SKIPPED reason=indirect_primitives_unavailable original_off_journey_completed=true"
                );
                return;
            }
            eprintln!("E11_AUTO_DEPTH_SUPPORTED candidates={candidates} indirect_primitives=true");
            let cohort_assets = AssetServer::new();
            let geometry = cohort_assets
                .geometries
                .add(Geometry::new_box(2.5, 2.5, 2.5));
            let material = cohort_assets.materials.add(
                PhysicalMaterial::new(Vec4::new(0.0, 0.0, 0.0, 1.0))
                    .with_emissive(Vec3::new(0.8, 0.1, 0.05), 1.0)
                    .with_roughness(1.0),
            );
            let mut cohort = Scene::new();
            cohort.ssao.set_enabled(false);
            cohort.ssgi.set_enabled(false);
            cohort.ssr.set_enabled(false);
            cohort.bloom.set_enabled(false);
            cohort
                .tone_mapping
                .set_mode(myth_resources::tone_mapping::ToneMappingMode::Linear);
            cohort.environment.set_ambient_light(Vec3::ZERO);
            cohort.environment.set_intensity(0.0);
            for _ in 0..candidates {
                let node = cohort.spawn(geometry, material, &cohort_assets);
                cohort
                    .edit_node(node)
                    .set_cast_shadows(false)
                    .set_receive_shadows(false);
            }
            // render_frame calls begin_frame directly, so settle the fixture
            // transforms before expecting visible pixels or backend work.
            cohort.update_matrix_world();
            let camera = make_taa_camera();
            let expected_backend = if candidates == 32 {
                RdgSceneSubmissionBackend::CpuDirect
            } else {
                RdgSceneSubmissionBackend::GpuDriven
            };
            let mut baseline: Option<Vec<u8>> = None;
            let mut renderer_frame = 0;
            // Four submitted frames cover the three-entry confirmation plus
            // one stable frame. Once selected, helper demand is an immediate
            // graph transition and needs one observed frame in each direction.
            for (phase, (optional_depth, phase_frames)) in
                [(false, 4), (true, 1), (false, 1)].into_iter().enumerate()
            {
                if optional_depth {
                    // These real primitives lie inside the opaque box. A
                    // scene-depth helper must execute but remain occluded.
                    // Missing/wrong output-grid depth would change its color.
                    let mut helper = helper_test_batch();
                    helper.depth_mode = myth_gizmos::HelperDepthMode::Scene;
                    cohort.replace_helper_batches(vec![helper]);
                } else {
                    cohort.replace_helper_batches(Vec::new());
                }
                for _ in 0..phase_frames {
                    render_frame(
                        &mut auto,
                        &mut cohort,
                        camera,
                        &cohort_assets,
                        renderer_frame,
                    );
                    renderer_frame += 1;
                    total_frames += 1;
                    let diagnostics = auto
                        .latest_rdg_diagnostics()
                        .expect("Auto depth diagnostics");
                    assert_eq!(diagnostics.outcome(), RdgAttemptOutcome::Submitted);
                    assert!(diagnostics.queue_submitted());
                    let state = auto.context.as_ref().unwrap();
                    assert_eq!(
                        execution_contains_pass(state, "Post_TAA_Depth_Prepass"),
                        optional_depth
                    );
                    if optional_depth {
                        assert!(execution_contains_pass(state, "Helper_Overlay"));
                    }
                }
                let pixels = auto
                    .readback_pixels()
                    .expect("Auto depth real image readback");
                assert_eq!(pixels.len(), 128 * 128 * 4);
                assert!(
                    pixels
                        .chunks_exact(4)
                        .filter(|pixel| pixel[0] > pixel[2].saturating_add(32))
                        .count()
                        > 1_000,
                    "Auto depth fixture must contain the visible emissive box"
                );
                if let Some(reference) = &baseline {
                    let mean = pixels
                        .chunks_exact(4)
                        .zip(reference.chunks_exact(4))
                        .flat_map(|(actual, expected)| {
                            (0..3).map(move |channel| actual[channel].abs_diff(expected[channel]))
                        })
                        .map(f32::from)
                        .sum::<f32>()
                        / (128.0 * 128.0 * 3.0);
                    assert!(
                        mean <= 1.0,
                        "occluded depth helper changed scene color: mean delta {mean}"
                    );
                } else {
                    baseline = Some(pixels);
                }
                let diagnostics = auto.latest_rdg_diagnostics().unwrap();
                let family =
                    diagnostics.scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
                let live_backend = family.live_backend();
                eprintln!(
                    "E11_AUTO_DEPTH_OBSERVED candidates={candidates} phase={phase} optional_depth={optional_depth} backend={live_backend:?} render_frames={phase_frames} readbacks=1 queue_submitted=true"
                );
                assert_eq!(
                    live_backend, expected_backend,
                    "E11_AUTO_DEPTH_BACKEND: Auto must not credit an optional raster before its demand is known"
                );
                if expected_backend == RdgSceneSubmissionBackend::GpuDriven {
                    // The existing summary reports the main/prepass pair; the
                    // optional depth raster is checked in the live queue above.
                    assert!(family.live_gpu_submissions() >= 2);
                    assert_eq!(family.live_cpu_submissions(), 0);
                } else {
                    assert_eq!(family.live_gpu_submissions(), 0);
                }
                completed_cases += 1;
            }
        }
        eprintln!(
            "E11_AUTO_DEPTH_DONE cases={completed_cases} added_render_frames={total_frames} added_readbacks={completed_cases} cpu_cohort=32 gpu_cohort=48"
        );
    }

    #[test]
    fn empty_transparent_msaa_keeps_the_final_resolve() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene
            .background
            .set_mode(BackgroundMode::Color(Vec4::new(0.1, 0.3, 0.6, 1.0)));
        let mut camera = make_camera();
        camera.aa_mode = AntiAliasingMode::msaa_fxaa();
        render_frame(&mut renderer, &mut scene, camera, &assets, 0);
        assert!(execution_contains_pass(
            renderer.context.as_ref().unwrap(),
            "Transparent_Pass"
        ));
        let pixels = renderer.readback_pixels().unwrap();
        assert!(pixels.chunks_exact(4).any(|pixel| pixel[2] > pixel[0]));
    }
}
