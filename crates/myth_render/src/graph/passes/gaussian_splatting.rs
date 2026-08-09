//! RDG Gaussian Splatting Pass — 3D Gaussian Splatting Rendering
//!
//! Implements Myth's 3DGS path in three explicit stages:
//!
//! 1. Preprocess — project 3D Gaussians to 2D screen-space splats, evaluate
//!    SH colour, cull invisible points, and emit linear view-depth keys.
//! 2. Portable GPU radix sort — build per-workgroup histograms, scan them with
//!    a hierarchical Blelloch prefix sum, then stably scatter front-to-back.
//! 3. Render — draw storage-buffer-pulled triangle strips into an isolated
//!    accumulation target in the selected view compositing domain, then
//!    resolve that layer into Myth's linear-HDR scene colour.
//!
//! All Gaussian instances append into one per-view transient workset. The
//! workset is globally sorted and rendered with one indirect draw, so
//! overlapping instances have point-level depth order instead of relying on
//! instance bounds. Source pages remain independently resident and instances
//! retain their own transforms and appearance encodings during preprocess.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use glam::{Mat4, UVec2, Vec2, Vec3, Vec3A, Vec4};
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::{CommonSampler, GlobalStateKey, Tracked};
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::gaussian::{GaussianFrameAsset, GaussianFrameBatchId};
use crate::graph::core::graph::FrameOwnerId;
use crate::graph::core::{
    BufferDesc, BufferNodeId, ExecuteContext, PassNode, PrepareContext, RawBufferBinding,
    RdgQueueWrites, RenderTargetOps, TextureDesc, TextureNodeId,
};
use crate::graph::extracted::ExtractedScene;
use crate::graph::gaussian_render_domain::{
    GaussianGpuPage, GaussianPageRequest, GaussianPhysicalBufferCharge, GaussianPhysicalBufferId,
    GaussianRenderAttempt, GaussianRenderAttemptView, GaussianRenderDomain,
    GaussianResidencyTelemetry, GaussianSharedTableIdentity, GaussianSourceKind,
    ResolvedGaussianResidencyPolicy,
};
#[cfg(feature = "3dgs-sog")]
use crate::graph::gaussian_streaming::{
    GaussianStreamingPlan, GaussianStreamingPolicy, GaussianStreamingPolicyError,
    GaussianStreamingSceneInput, GaussianStreamingView, plan_streamed_sog_scene_lods,
};
use crate::graph::myth_gaussian_streaming::{
    MythGaussianStreamingPolicy, MythGaussianStreamingView, plan_myth_gaussian_stream_lods,
};
use crate::pipeline::{
    ColorTargetKey, ComputePipelineId, ComputePipelineKey, DepthStencilKey, FullscreenPipelineKey,
    MultisampleKey, PipelineCache, RenderPipelineId, ShaderCompilationOptions, ShaderManager,
    ShaderSource,
};
use crate::settings::GaussianStreamingRegionStatsProvider;
#[cfg(feature = "rdg_bench_support")]
use crate::settings::GaussianVisibleWorksetDiagnostics;
use crate::settings::{
    GaussianBudgetStrategy, GaussianCompositingDomain, GaussianLodPolicy,
    GaussianRadialViewCoverage, GaussianRadialViewCoverageConfidence,
    GaussianRadialViewCoverageStats, GaussianResidencyPolicy, GaussianResidencyStats,
    GaussianStreamingPresentationStats, GaussianStreamingRegionKey, GaussianStreamingRegionStats,
    GaussianStreamingRegionStatsStorage, GaussianStreamingRepresentationKey,
    GaussianStreamingSourceKind, GaussianStreamingSourceStats, GaussianWorksetPolicy,
    GaussianWorksetStats,
};
use crate::visual_picker::{
    VisualPickCoverage, VisualPickError, VisualPickOptions, VisualPickRequestId, VisualPickResult,
    VisualPickStatus,
};
use myth_assets::AssetServer;
#[cfg(feature = "3dgs-sog")]
use myth_assets::loaders::streamed_sog::{
    StreamedSogChunkId, StreamedSogLeaf, StreamedSogManifest, StreamedSogRange, StreamedSogRangeId,
};
use myth_assets::mgs::{
    MythGaussianStreamDemandState, MythGaussianStreamDemandToken, MythGaussianStreamPageSnapshot,
    MythGaussianStreamRepresentationDemand, MythGaussianStreamSnapshot,
};
#[cfg(feature = "3dgs-sog")]
use myth_assets::{StreamedSogChunkDemand, StreamedSogPayloadId, StreamedSogSnapshot};
use myth_gaussian::stream::{
    GaussianRegionId, GaussianRegionSelection, GaussianRepresentation, GaussianRepresentationId,
    GaussianStream, GaussianStreamBounds, GaussianStreamSpan,
};
use myth_resources::GaussianAssetHandle;
#[cfg(test)]
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAssetSettings, GaussianShTable, GaussianSourceBasis,
};
use myth_resources::gaussian_splat::{
    GaussianAppearanceEncoding, GaussianAsset, GaussianCodebookQ16Page, GaussianPackedV1Page,
    GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding, GaussianPageId,
    GaussianSourcePageKey, Splat2D,
};
use myth_scene::{
    GaussianLodConstraint, GaussianPresentation, GaussianRadialDotShape,
    GaussianRadialRevealFinish, GaussianRadialRevealMode, GaussianRadialTintBlend, GaussianReveal,
    NodeHandle, RenderCamera, Scene, SceneHit, SceneHitDomain, SceneHitQuality, SceneHitSource,
};

const PREPROCESS_WG_SIZE: u32 = 256;

const SORT_WG_SIZE_X: u32 = 16;
const SORT_WG_SIZE_Y: u32 = 16;
const SORT_THREADS_PER_WG: usize = (SORT_WG_SIZE_X * SORT_WG_SIZE_Y) as usize;
const SORT_ITEMS_PER_THREAD: usize = 8;
const SORT_KEYS_PER_WG: usize = SORT_THREADS_PER_WG * SORT_ITEMS_PER_THREAD;
const SORT_RADIX_BITS: u32 = 4;
const SORT_RADIX_SIZE: usize = 1 << SORT_RADIX_BITS;
const SORT_PASSES: usize = 32 / SORT_RADIX_BITS as usize;
const SORT_SCAN_ITEMS_PER_WG: usize = SORT_THREADS_PER_WG * 2;
const SORT_MAX_SCAN_LEVELS: usize = 4;
#[cfg(test)]
const SORT_PIPELINE_COUNT: usize =
    SORT_PASSES * 2 + SORT_MAX_SCAN_LEVELS + (SORT_MAX_SCAN_LEVELS - 1);

const _: () = {
    assert!(SORT_SCAN_ITEMS_PER_WG == SORT_THREADS_PER_WG * 2);
    assert!(SORT_SCAN_ITEMS_PER_WG.is_power_of_two());
    assert!(SORT_THREADS_PER_WG.is_multiple_of(32));
    assert!(SORT_RADIX_SIZE <= SORT_THREADS_PER_WG);
    assert!(SORT_RADIX_SIZE.is_power_of_two());
    assert!(SORT_PASSES.is_multiple_of(2));
};

const SPLAT_VERTEX_COUNT: u32 = 4;
// Keep streamed region culling conservative with the low-pass footprint in
// `gaussian_preprocess.wgsl`. The shader applies the kernel even when
// mip-splatting opacity compensation is disabled.
const STREAMED_FRUSTUM_MIN_VARIANCE_PIXELS_SQ: f64 = 0.025;
const STREAMED_FRUSTUM_MAX_FOOTPRINT_PIXELS: f64 = 1024.0;
// Static page ids are dense and every page is non-empty. Because one asset is
// capped at u32::MAX splats, u32::MAX can never be a real page index and is a
// stable residency key for the optional whole-asset PackedV1 fast path.
const BATCHED_STATIC_PAGE_ID: GaussianPageId = GaussianPageId::new(u32::MAX);
const SORT_DISPATCH_INDIRECT_OFFSET: u64 = std::mem::size_of::<[u32; 3]>() as u64;
const GS_ACCUMULATION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const GS_PICK_ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const GS_PICK_READBACK_SLOTS: usize = 4;
static NEXT_GAUSSIAN_PICKER_ID: AtomicU64 = AtomicU64::new(1);
const GS_PICK_READBACK_BYTES_PER_ROW: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
const GS_PICK_READBACK_SIZE: u64 = GS_PICK_READBACK_BYTES_PER_ROW as u64;
const MGS_INSTANCE_STATE_TTL_FRAMES: u64 = 600;
const GAUSSIAN_SH4_CONSTANTS_WGSL: &str = include_str!(
    "../../pipeline/shaders/entry/utility/3dgs/gaussian_preprocess_sh4_constants.wgsl"
);
const GAUSSIAN_SH4_EVALUATION_WGSL: &str = include_str!(
    "../../pipeline/shaders/entry/utility/3dgs/gaussian_preprocess_sh4_evaluation.wgsl"
);

#[cfg(feature = "3dgs-sog")]
const STREAMED_EVALUATION_INTERVAL_FRAMES: u64 = 10;
#[cfg(feature = "3dgs-sog")]
const STREAMED_CAMERA_MOVE_THRESHOLD: f32 = 1.0;
#[cfg(feature = "3dgs-sog")]
const STREAMED_CAMERA_ROTATION_DOT_THRESHOLD: f32 = 0.999_847_7; // cos(1 degree)
#[cfg(feature = "3dgs-sog")]
const STREAMED_FOV_RELATIVE_THRESHOLD: f32 = 0.02;
#[cfg(feature = "3dgs-sog")]
const STREAMED_INSTANCE_STATE_TTL_FRAMES: u64 = 600;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCompositeSettings {
    flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuRelightingCompositeSettings {
    flags: [u32; 4],
    relighting: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GaussianRelightingCompositeInput {
    texture: TextureNodeId,
    blend: f32,
    brightness: f32,
    background: f32,
}

impl GaussianRelightingCompositeInput {
    pub(crate) fn new(
        texture: TextureNodeId,
        blend: f32,
        brightness: f32,
        background: f32,
    ) -> Self {
        Self {
            texture,
            blend,
            brightness,
            background,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuRenderSettings {
    gaussian_scaling: f32,
    max_sh_deg: u32,
    mip_splatting: u32,
    kernel_size: f32,
    scene_extent: f32,
    appearance_encoding_flag: u32,
    compositing_domain_flag: u32,
    pick_token: u32,
    active_splat_capacity: u32,
    total_splats: u32,
    presentation_flags: u32,
    reveal_phase: f32,
    reveal_center_radius: [f32; 4],
    reveal_up_band_width: [f32; 4],
    reveal_tint_strength: [f32; 4],
    reveal_shape: [f32; 4],
    reveal_band_widths: [f32; 4],
    reveal_extra: [f32; 4],
    model_matrix: [f32; 16],
    model_inv_matrix: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuPickSettings {
    pixel_ndc: [f32; 2],
    viewport_size: [f32; 2],
    alpha_threshold: f32,
    _pad0: u32,
    physical_pixel: [u32; 2],
}

/// Per-instance, per-frame selection for one immutable source page.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuPageDispatch {
    source_start: u32,
    source_count: u32,
    selected_count: u32,
    sampling_stride: u32,
}

const GPU_PAGE_DISPATCH_SIZE: u64 = std::mem::size_of::<GpuPageDispatch>() as u64;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSortInfos {
    keys_size: u32,
    max_workgroups: u32,
    scan_levels: u32,
    dispatch_x: u32,
    dispatch_y: u32,
    dispatch_z: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuDrawIndirect {
    vertex_count: u32,
    instance_count: u32,
    base_vertex: u32,
    base_instance: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianPreprocessPipelineKey {
    global_layout_id: u64,
    shader_identity: u64,
    sort_config: GaussianSortConfig,
    source_kind: GaussianSourceKind,
    presentation_kind: GaussianPresentationKind,
    degree_four: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianSortPipelineKey {
    shader_identity: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianRenderPipelineKey {
    shader_identity: u64,
    depth_format: wgpu::TextureFormat,
    msaa_samples: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianPickPipelineKey {
    shader_identity: u64,
    depth_format: wgpu::TextureFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianCompositePipelineKey {
    shader_identity: u64,
    color_format: wgpu::TextureFormat,
    msaa_samples: u32,
    relighting: bool,
}

#[derive(Clone, Copy, Debug)]
struct SortBufferLayout {
    key_capacity: usize,
    max_workgroups: usize,
    histogram_words: usize,
    internal_buffer_words: usize,
    scan_level_count: usize,
    scan_workgroups: [u32; SORT_MAX_SCAN_LEVELS],
}

impl SortBufferLayout {
    fn for_key_count(key_count: usize) -> Self {
        let key_capacity = key_count.max(1);
        let max_workgroups = key_capacity.div_ceil(SORT_KEYS_PER_WG);
        let histogram_words = SORT_RADIX_SIZE
            .checked_mul(max_workgroups)
            .expect("Gaussian sort histogram size overflow");

        let mut scan_workgroups = [0; SORT_MAX_SCAN_LEVELS];
        let mut scan_level_count = 0;
        let mut level_words = histogram_words;
        let mut internal_buffer_words = histogram_words;

        loop {
            assert!(
                scan_level_count < SORT_MAX_SCAN_LEVELS,
                "Gaussian sort prefix scan exceeds supported hierarchy depth"
            );
            let workgroups = level_words.div_ceil(SORT_SCAN_ITEMS_PER_WG);
            scan_workgroups[scan_level_count] =
                u32::try_from(workgroups).expect("Gaussian sort scan dispatch exceeds u32");
            scan_level_count += 1;
            internal_buffer_words = internal_buffer_words
                .checked_add(workgroups)
                .expect("Gaussian sort scratch size overflow");

            if workgroups == 1 {
                break;
            }
            level_words = workgroups;
        }

        Self {
            key_capacity,
            max_workgroups,
            histogram_words,
            internal_buffer_words,
            scan_level_count,
            scan_workgroups,
        }
    }
}

fn validate_sort_layout(device: &wgpu::Device, sort_layout: SortBufferLayout) {
    let limits = device.limits();
    assert!(
        sort_layout.max_workgroups <= limits.max_compute_workgroups_per_dimension as usize,
        "Gaussian active workset requires {} sort workgroups, exceeding the device limit of {}",
        sort_layout.max_workgroups,
        limits.max_compute_workgroups_per_dimension
    );
    let key_buffer_size = sort_layout
        .key_capacity
        .checked_mul(std::mem::size_of::<u32>())
        .expect("Gaussian sort key buffer size overflow");
    let internal_buffer_size = sort_layout
        .internal_buffer_words
        .checked_mul(std::mem::size_of::<u32>())
        .expect("Gaussian sort scratch buffer size overflow");
    assert!(
        key_buffer_size <= limits.max_storage_buffer_binding_size as usize,
        "Gaussian sort key buffer ({key_buffer_size} bytes) exceeds the device storage binding limit ({})",
        limits.max_storage_buffer_binding_size
    );
    assert!(
        internal_buffer_size <= limits.max_storage_buffer_binding_size as usize,
        "Gaussian sort scratch buffer ({internal_buffer_size} bytes) exceeds the device storage binding limit ({})",
        limits.max_storage_buffer_binding_size
    );
}

/// Compatibility shell carried through the deferred Gaussian plan. The
/// portable sorter deliberately has one device-independent configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct GaussianSortConfig;

impl GaussianSortConfig {
    fn for_device(_device: &wgpu::Device) -> Self {
        Self
    }

    const fn keys_per_wg_u32() -> u32 {
        SORT_KEYS_PER_WG as u32
    }

    fn buffer_layout(key_count: usize) -> SortBufferLayout {
        SortBufferLayout::for_key_count(key_count)
    }
}

fn build_sort_shader_options() -> ShaderCompilationOptions {
    let mut options = ShaderCompilationOptions::default();
    options.add_define("SORT_WG_SIZE_X", &SORT_WG_SIZE_X.to_string());
    options.add_define("SORT_WG_SIZE_Y", &SORT_WG_SIZE_Y.to_string());
    options.add_define("SORT_THREADS_PER_WG", &SORT_THREADS_PER_WG.to_string());
    options.add_define("SORT_ITEMS_PER_THREAD", &SORT_ITEMS_PER_THREAD.to_string());
    options.add_define("SORT_RADIX_BITS", &SORT_RADIX_BITS.to_string());
    options.add_define("SORT_RADIX_SIZE", &SORT_RADIX_SIZE.to_string());
    options.add_define(
        "SORT_SCAN_ITEMS_PER_WG",
        &SORT_SCAN_ITEMS_PER_WG.to_string(),
    );
    options
}

fn create_sort_pipelines(
    device: &wgpu::Device,
    shader_manager: &mut ShaderManager,
    pipeline_cache: &mut PipelineCache,
    sort_layout: &wgpu::BindGroupLayout,
) -> GaussianSortPipelines {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("GS Sort Pipeline Layout"),
        bind_group_layouts: &[Some(sort_layout)],
        immediate_size: 0,
    });
    let make_pipeline = |pipeline_cache: &mut PipelineCache,
                         module: &wgpu::ShaderModule,
                         shader_hash: u128,
                         entry_point: &'static str,
                         label: &str| {
        let compilation_options = wgpu::PipelineCompilationOptions::default();
        let canonical = ComputePipelineKey::new(shader_hash).with_entry_point(entry_point);
        pipeline_cache.get_or_create_compute(
            device,
            module,
            &pipeline_layout,
            &canonical,
            &compilation_options,
            label,
        )
    };

    // Generate pass constants directly into distinct WGSL modules. In
    // particular, do not use pipeline override values here: Safari/WebKit can
    // incorrectly reuse a specialization across pipelines from one module.
    let mut radix_passes = Vec::with_capacity(SORT_PASSES);
    for pass in 0..SORT_PASSES {
        let mut options = build_sort_shader_options();
        options.add_define(
            "SORT_RADIX_SHIFT",
            &(u32::try_from(pass).expect("Gaussian radix pass exceeds u32") * SORT_RADIX_BITS)
                .to_string(),
        );
        options.add_define(
            "SORT_WRITE_KEYS",
            &u32::from(pass + 1 != SORT_PASSES).to_string(),
        );
        options.add_define("SORT_SCAN_LEVEL", "0");
        let (module, shader_hash) = shader_manager.get_or_compile(
            device,
            ShaderSource::File("entry/utility/3dgs/gs_radix_sort"),
            &options,
        );
        radix_passes.push(GaussianRadixPassPipelines {
            histogram: make_pipeline(
                pipeline_cache,
                module,
                shader_hash,
                "block_histogram",
                &format!("GS Sort Histogram {pass}"),
            ),
            scatter: make_pipeline(
                pipeline_cache,
                module,
                shader_hash,
                "ranked_scatter",
                &format!("GS Sort Scatter {pass}"),
            ),
        });
    }

    let mut prefix_scan = Vec::with_capacity(SORT_MAX_SCAN_LEVELS);
    let mut prefix_add = Vec::with_capacity(SORT_MAX_SCAN_LEVELS.saturating_sub(1));
    for level in 0..SORT_MAX_SCAN_LEVELS {
        let mut options = build_sort_shader_options();
        options.add_define("SORT_RADIX_SHIFT", "0");
        options.add_define("SORT_WRITE_KEYS", "1");
        options.add_define(
            "SORT_SCAN_LEVEL",
            &u32::try_from(level)
                .expect("Gaussian scan level exceeds u32")
                .to_string(),
        );
        let (module, shader_hash) = shader_manager.get_or_compile(
            device,
            ShaderSource::File("entry/utility/3dgs/gs_radix_sort"),
            &options,
        );
        prefix_scan.push(make_pipeline(
            pipeline_cache,
            module,
            shader_hash,
            "prefix_scan",
            &format!("GS Sort Prefix Scan {level}"),
        ));
        if level + 1 < SORT_MAX_SCAN_LEVELS {
            prefix_add.push(make_pipeline(
                pipeline_cache,
                module,
                shader_hash,
                "prefix_add",
                &format!("GS Sort Prefix Add {level}"),
            ));
        }
    }

    GaussianSortPipelines {
        radix_passes: radix_passes
            .try_into()
            .unwrap_or_else(|_| unreachable!("Gaussian radix pass count is fixed")),
        prefix_scan: prefix_scan
            .try_into()
            .unwrap_or_else(|_| unreachable!("Gaussian prefix scan level count is fixed")),
        prefix_add: prefix_add
            .try_into()
            .unwrap_or_else(|_| unreachable!("Gaussian prefix add level count is fixed")),
    }
}

#[derive(Clone, Copy)]
struct GaussianRadixPassPipelines {
    histogram: ComputePipelineId,
    scatter: ComputePipelineId,
}

/// Maximum legal active-key count for one view workset.
///
/// The projected splat buffer is only one constraint. Radix depths/indices use
/// the exact active capacity, while the internal histogram grows with the
/// number of workgroups. Validate all three buffer shapes against both WebGPU
/// limits so a legal `Splat2D` allocation cannot produce an illegal sort
/// binding or indirect dispatch later in graph preparation.
fn view_workset_device_capacity(
    device: &wgpu::Device,
    sort_config: GaussianSortConfig,
    configured_budget: u32,
) -> u32 {
    view_workset_device_capacity_for_limits(&device.limits(), sort_config, configured_budget)
}

fn view_workset_device_capacity_for_limits(
    limits: &wgpu::Limits,
    _sort_config: GaussianSortConfig,
    configured_budget: u32,
) -> u32 {
    view_workset_capacity_for_limits(limits, sort_config, configured_budget)
}

/// Maximum active-key count that the current Gaussian workset ABI can legally
/// allocate and dispatch on a logical device, independent of runtime policy.
fn view_workset_legal_capacity_for_limits(
    limits: &wgpu::Limits,
    sort_config: GaussianSortConfig,
) -> u32 {
    view_workset_capacity_for_limits(limits, sort_config, u32::MAX)
}

fn view_workset_capacity_for_limits(
    limits: &wgpu::Limits,
    sort_config: GaussianSortConfig,
    upper_bound: u32,
) -> u32 {
    let storage_limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    let splat_size = std::mem::size_of::<Splat2D>() as u64;
    let splat_limit = storage_limit / splat_size;
    let dispatch_limit = u64::from(limits.max_compute_workgroups_per_dimension)
        .saturating_mul(u64::from(GaussianSortConfig::keys_per_wg_u32()));
    let mut low = 0_u64;
    let mut high = u64::from(upper_bound).min(splat_limit).min(dispatch_limit);

    while low < high {
        let candidate = low + (high - low).div_ceil(2);
        let layout = GaussianSortConfig::buffer_layout(candidate as usize);
        let key_bytes =
            (layout.key_capacity as u64).saturating_mul(std::mem::size_of::<u32>() as u64);
        let internal_bytes =
            (layout.internal_buffer_words as u64).saturating_mul(std::mem::size_of::<u32>() as u64);
        if key_bytes <= storage_limit && internal_bytes <= storage_limit {
            low = candidate;
        } else {
            high = candidate - 1;
        }
    }

    low as u32
}

fn valid_lod_policy(policy: GaussianLodPolicy) -> bool {
    policy.target_error_pixels.is_finite()
        && policy.target_error_pixels > 0.0
        && policy.fallback_lod_base_distance.is_finite()
        && policy.fallback_lod_base_distance > 0.0
        && policy.fallback_lod_multiplier.is_finite()
        && policy.fallback_lod_multiplier >= 1.2
        && policy.behind_penalty.is_finite()
        && policy.behind_penalty >= 1.0
        && policy.projected_error_hysteresis_ratio.is_finite()
        && policy.projected_error_hysteresis_ratio >= 0.0
        && policy.projected_error_hysteresis_ratio < 1.0
        && u64::from(policy.visibility_grace_frames) <= MGS_INSTANCE_STATE_TTL_FRAMES
        && policy.progressive_bootstrap_max_error_pixels.is_finite()
        && policy.progressive_bootstrap_max_error_pixels >= policy.target_error_pixels
}

fn myth_streaming_policy_from_lod(
    policy: GaussianLodPolicy,
) -> Option<MythGaussianStreamingPolicy> {
    valid_lod_policy(policy).then_some(MythGaussianStreamingPolicy {
        target_error_pixels: policy.target_error_pixels,
        fallback_lod_base_distance: policy.fallback_lod_base_distance,
        fallback_lod_multiplier: policy.fallback_lod_multiplier,
        behind_penalty: policy.behind_penalty,
        splat_budget: policy.scene_splat_budget,
    })
}

#[cfg(feature = "3dgs-sog")]
fn streaming_policy_from_lod(policy: GaussianLodPolicy) -> Option<GaussianStreamingPolicy> {
    valid_lod_policy(policy).then_some(GaussianStreamingPolicy {
        lod_base_distance: policy.fallback_lod_base_distance,
        lod_multiplier: policy.fallback_lod_multiplier,
        behind_penalty: policy.behind_penalty,
        splat_budget: policy.scene_splat_budget,
    })
}

#[cfg(feature = "3dgs-sog")]
fn scaled_streaming_policy(
    policy: GaussianStreamingPolicy,
    budget_scale: f32,
) -> GaussianStreamingPolicy {
    let budget_scale = budget_scale.clamp(0.01, 100.0);
    GaussianStreamingPolicy {
        lod_base_distance: policy.lod_base_distance * budget_scale,
        lod_multiplier: (policy.lod_multiplier * budget_scale.powf(-0.2)).max(1.2),
        ..policy
    }
}

/// PlayCanvas-style dead-zone controller for distance-optimal LOD pressure.
///
/// This is deliberately driven by the planner's optimal count, not GPU cull
/// utilization: camera/frustum visibility is already part of LOD evaluation,
/// while a post-cull counter would make quality react to transient projection
/// details and require readback. The wide dead zone and blended inverse-square
/// correction prevent complete-level LOD quantization from oscillating.
#[cfg(feature = "3dgs-sog")]
fn adjusted_streaming_budget_scale(current: f32, optimal: u64, budget: u64) -> f32 {
    if optimal == 0 || budget == 0 {
        return current;
    }
    let ratio = optimal as f64 / budget as f64;
    if (0.6..=1.4).contains(&ratio) {
        return current;
    }
    let inverse_correction = 1.0 / ratio.sqrt();
    let blended = f64::from(current) * (1.0 + (inverse_correction - 1.0) * 0.3);
    blended.clamp(0.01, 100.0) as f32
}

#[cfg(feature = "3dgs-sog")]
struct StreamedWorksetPlanningResult {
    plans: Vec<GaussianStreamingPlan>,
    next_budget_scale: f32,
    budget_scale_update: bool,
}

/// Plans one view-domain workset against its physical and application caps.
#[cfg(feature = "3dgs-sog")]
fn plan_streamed_sog_workset_lods(
    inputs: &[GaussianStreamingSceneInput<'_>],
    fixed_splat_count: u64,
    device_capacity: u64,
    policy: GaussianStreamingPolicy,
    budget_scale: f32,
) -> Result<StreamedWorksetPlanningResult, GaussianStreamingPolicyError> {
    let scaled_policy = scaled_streaming_policy(policy, budget_scale);
    let distance_policy = GaussianStreamingPolicy {
        splat_budget: 0,
        ..scaled_policy
    };
    let distance_plan = plan_streamed_sog_scene_lods(inputs, 0, distance_policy)?;
    let mut adaptive_optimal_count = 0_u64;
    let mut pinned_occupancy = 0_u64;
    let mut has_adaptive_input = false;
    for (input, plan) in inputs.iter().zip(distance_plan.instances()) {
        let target = if input.coarsest_only {
            &mut pinned_occupancy
        } else {
            has_adaptive_input = true;
            &mut adaptive_optimal_count
        };
        *target = target
            .checked_add(plan.streaming_splat_count())
            .expect("controller subsets cannot exceed the validated scene total");
    }
    let device_stream_cap = device_capacity.saturating_sub(fixed_splat_count).max(1);
    let stream_budget = if policy.splat_budget == 0 {
        device_stream_cap
    } else {
        policy
            .splat_budget
            .saturating_sub(fixed_splat_count)
            .max(1)
            .min(device_stream_cap)
    };
    let workset_policy = GaussianStreamingPolicy {
        splat_budget: fixed_splat_count.saturating_add(stream_budget),
        ..scaled_policy
    };
    let scene_plan = plan_streamed_sog_scene_lods(inputs, fixed_splat_count, workset_policy)?;
    let budget_satisfied = scene_plan.budget_satisfied();
    let plans = scene_plan.into_instances();
    // A complete coarsest LOD is the indivisible forward-progress floor. Once
    // it exceeds capacity, freeze the controller instead of drifting to clamp.
    let adaptive_budget = stream_budget.saturating_sub(pinned_occupancy).max(1);
    let budget_scale_update = budget_satisfied && has_adaptive_input;
    let next_budget_scale = if budget_scale_update {
        adjusted_streaming_budget_scale(budget_scale, adaptive_optimal_count, adaptive_budget)
    } else {
        budget_scale
    };

    Ok(StreamedWorksetPlanningResult {
        plans,
        next_budget_scale,
        budget_scale_update,
    })
}

#[inline]
fn gaussian_source_kind(page: &GaussianPage) -> GaussianSourceKind {
    match page.encoding() {
        GaussianPageEncoding::MythPackedV1(_) => GaussianSourceKind::MythPackedV1,
        GaussianPageEncoding::CodebookQ16(_) => GaussianSourceKind::CodebookQ16,
    }
}

#[inline]
fn dispatch_source_asset<'a>(
    frame_asset: &'a GaussianFrameAsset,
    plan: &GaussianPageDispatchPlan,
) -> &'a GaussianAsset {
    if frame_asset.mgs.is_some() {
        return frame_asset.mgs_page_asset(plan.mgs_page_index);
    }
    #[cfg(feature = "3dgs-sog")]
    if frame_asset.stream.is_some() {
        return frame_asset.stream_payload_asset(plan.stream_payload_index);
    }
    &frame_asset.asset
}

#[inline]
fn dispatch_source_page<'a>(
    frame_asset: &'a GaussianFrameAsset,
    plan: &GaussianPageDispatchPlan,
) -> &'a GaussianPage {
    if frame_asset.mgs.is_some() {
        return frame_asset.mgs_page(plan.mgs_page_index);
    }
    #[cfg(feature = "3dgs-sog")]
    if frame_asset.stream.is_some() {
        return frame_asset.stream_page(plan.stream_payload_index, plan.frame_page_index);
    }
    &frame_asset.asset.pages()[plan.frame_page_index as usize]
}

#[cfg(feature = "3dgs-sog")]
fn streamed_instance_view(
    model_matrix: Mat4,
    source_to_render_local: Mat4,
    camera: &RenderCamera,
) -> Option<(Mat4, GaussianStreamingView)> {
    // LOD distance and leaf culling must use the same asset-owned source basis
    // that is baked into the effective preprocess model matrix.
    let source_to_world = model_matrix * source_to_render_local;
    let determinant = source_to_world.determinant();
    if !source_to_world.is_finite() || !determinant.is_finite() || determinant.abs() <= 1e-12 {
        return None;
    }
    let world_to_source = source_to_world.inverse();
    let camera_world = camera.view_matrix.inverse();
    let world_forward = camera_world.transform_vector3(-Vec3::Z).normalize_or_zero();
    let source_forward = world_to_source
        .transform_vector3(world_forward)
        .normalize_or_zero();
    if source_forward == Vec3::ZERO {
        return None;
    }

    let projection = camera.unjittered_projection;
    let tan_half_horizontal_fov = projection.x_axis.x.abs().recip();
    let tan_half_vertical_fov = projection.y_axis.y.abs().recip();
    let uniform_scale = source_to_world
        .x_axis
        .truncate()
        .length()
        .max(source_to_world.y_axis.truncate().length())
        .max(source_to_world.z_axis.truncate().length());
    if !tan_half_horizontal_fov.is_finite()
        || !tan_half_vertical_fov.is_finite()
        || !uniform_scale.is_finite()
        || tan_half_horizontal_fov <= 0.0
        || tan_half_vertical_fov <= 0.0
        || uniform_scale <= 0.0
    {
        return None;
    }

    let camera_position = Vec3::from(camera.position);
    let view = GaussianStreamingView {
        position: world_to_source.transform_point3(camera_position),
        forward: source_forward,
        tan_half_vertical_fov,
        tan_half_horizontal_fov,
        uniform_scale,
    };
    Some((source_to_world, view))
}

fn myth_streamed_instance_view(
    model_matrix: Mat4,
    source_to_render_local: Mat4,
    camera: &RenderCamera,
    viewport: UVec2,
) -> Option<(Mat4, MythGaussianStreamingView)> {
    let source_to_world = model_matrix * source_to_render_local;
    let determinant = source_to_world.determinant();
    if !source_to_world.is_finite() || !determinant.is_finite() || determinant.abs() <= 1e-12 {
        return None;
    }
    let world_to_source = source_to_world.inverse();
    let camera_world = camera.view_matrix.inverse();
    let world_forward = camera_world.transform_vector3(-Vec3::Z).normalize_or_zero();
    let source_forward = world_to_source
        .transform_vector3(world_forward)
        .normalize_or_zero();
    if source_forward == Vec3::ZERO {
        return None;
    }

    let projection = camera.unjittered_projection;
    let uniform_scale = source_to_world
        .x_axis
        .truncate()
        .length()
        .max(source_to_world.y_axis.truncate().length())
        .max(source_to_world.z_axis.truncate().length());
    let perspective = projection.w_axis.w.abs() <= f32::EPSILON;
    let (tan_half_horizontal_fov, tan_half_vertical_fov, orthographic_scale) = if perspective {
        (
            projection.x_axis.x.abs().recip(),
            projection.y_axis.y.abs().recip(),
            None,
        )
    } else {
        (
            0.414_213_57,
            0.414_213_57,
            Some(viewport.y.max(1) as f32 * projection.y_axis.y.abs() * uniform_scale * 0.5),
        )
    };
    if !tan_half_horizontal_fov.is_finite()
        || !tan_half_vertical_fov.is_finite()
        || !uniform_scale.is_finite()
        || tan_half_horizontal_fov <= 0.0
        || tan_half_vertical_fov <= 0.0
        || uniform_scale <= 0.0
    {
        return None;
    }

    Some((
        source_to_world,
        MythGaussianStreamingView {
            position: world_to_source.transform_point3(Vec3::from(camera.position)),
            forward: source_forward,
            tan_half_vertical_fov,
            tan_half_horizontal_fov,
            viewport_height: viewport.y.max(1),
            uniform_scale,
            orthographic_pixels_per_source_unit: orthographic_scale,
        },
    ))
}

const RADIAL_COVERAGE_MIN_PROJECTIVE_DEPTH: f32 = 0.001;
const RADIAL_COVERAGE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

fn radial_presentation_identity(reveal: GaussianRadialRevealPlan) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for word in [
        reveal.center_source.x.to_bits(),
        reveal.center_source.y.to_bits(),
        reveal.center_source.z.to_bits(),
        reveal.end_radius.to_bits(),
        u32::from((reveal.flags & GAUSSIAN_RADIAL_FLAG_DELAYED_DUAL_WAVE) != 0),
    ] {
        hash ^= u64::from(word);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn clip_view_depth_segment(
    depth_a: f32,
    depth_b: f32,
    min_depth: f32,
    max_depth: f32,
) -> Option<(f32, f32)> {
    if !depth_a.is_finite() || !depth_b.is_finite() {
        return None;
    }
    let delta = depth_b - depth_a;
    let mut start = 0.0_f32;
    let mut end = 1.0_f32;
    if delta.abs() <= f32::EPSILON {
        return (depth_a >= min_depth && depth_a <= max_depth).then_some((start, end));
    }
    let near_t = (min_depth - depth_a) / delta;
    if delta > 0.0 {
        start = start.max(near_t);
    } else {
        end = end.min(near_t);
    }
    if max_depth.is_finite() {
        let far_t = (max_depth - depth_a) / delta;
        if delta > 0.0 {
            end = end.min(far_t);
        } else {
            start = start.max(far_t);
        }
    }
    if start > end || end < 0.0 || start > 1.0 {
        return None;
    }
    start = start.max(0.0);
    end = end.min(1.0);
    (start <= end).then_some((start, end))
}

fn projected_source_direction_pixels(
    source_to_view: Mat4,
    source_point: Vec3,
    source_direction: Vec3,
    projection: Mat4,
    viewport: UVec2,
    perspective: bool,
) -> Option<Vec2> {
    let view_point = source_to_view.transform_point3(source_point);
    let view_direction = source_to_view.transform_vector3(source_direction);
    if !view_point.is_finite() || !view_direction.is_finite() {
        return None;
    }
    let focal = Vec2::new(
        viewport.x as f32 * projection.x_axis.x.abs() * 0.5,
        viewport.y as f32 * projection.y_axis.y.abs() * 0.5,
    );
    let derivative = if perspective {
        let depth = (-view_point.z).max(RADIAL_COVERAGE_MIN_PROJECTIVE_DEPTH);
        let depth_derivative = -view_direction.z;
        let depth_squared = depth * depth;
        Vec2::new(
            focal.x * (view_direction.x * depth - view_point.x * depth_derivative) / depth_squared,
            focal.y * (view_direction.y * depth - view_point.y * depth_derivative) / depth_squared,
        )
    } else {
        Vec2::new(focal.x * view_direction.x, focal.y * view_direction.y)
    };
    derivative.is_finite().then_some(derivative)
}

#[allow(clippy::too_many_arguments)]
fn radial_region_view_submission(
    handle: GaussianAssetHandle,
    source_identity: u64,
    instance: NodeHandle,
    presentation: GaussianPresentationPlan,
    bounds: GaussianStreamBounds,
    source_to_world: Mat4,
    camera: &RenderCamera,
    viewport: UVec2,
    evidence_index: u32,
) -> Option<GaussianRadialRegionViewSubmission> {
    let GaussianPresentationPlan::RadialReveal(reveal) = presentation else {
        return None;
    };
    if reveal.flags & GAUSSIAN_RADIAL_FLAG_DELAYED_DUAL_WAVE == 0
        || !reveal.center_source.is_finite()
        || !reveal.end_radius.is_finite()
        || reveal.end_radius <= 0.0
        || viewport.x == 0
        || viewport.y == 0
    {
        return None;
    }
    let min = Vec3::from_array(bounds.min());
    let max = Vec3::from_array(bounds.max());
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(max.x, max.y, max.z),
    ];
    let source_to_view = camera.view_matrix * source_to_world;
    if !source_to_view.is_finite() {
        return None;
    }
    let projection = camera.unjittered_projection;
    let perspective = projection.w_axis.w.abs() <= f32::EPSILON;
    let min_depth = camera.near.max(RADIAL_COVERAGE_MIN_PROJECTIVE_DEPTH);
    let max_depth = if perspective {
        f32::INFINITY
    } else {
        camera.far.max(min_depth)
    };
    let mut clipped_source = [Vec3::ZERO; 32];
    let mut clipped_count = 0_usize;
    let mut near_or_far_clipped = false;
    let mut append = |point: Vec3| {
        if clipped_count < clipped_source.len() && point.is_finite() {
            clipped_source[clipped_count] = point;
            clipped_count += 1;
        }
    };
    for corner in corners {
        let depth = -source_to_view.transform_point3(corner).z;
        if depth >= min_depth && depth <= max_depth {
            append(corner);
        } else {
            near_or_far_clipped = true;
        }
    }
    for (a, b) in RADIAL_COVERAGE_EDGES {
        let source_a = corners[a];
        let source_b = corners[b];
        let depth_a = -source_to_view.transform_point3(source_a).z;
        let depth_b = -source_to_view.transform_point3(source_b).z;
        let Some((start, end)) = clip_view_depth_segment(depth_a, depth_b, min_depth, max_depth)
        else {
            continue;
        };
        if start > 0.0 || end < 1.0 {
            near_or_far_clipped = true;
        }
        append(source_a.lerp(source_b, start));
        append(source_a.lerp(source_b, end));
    }
    if clipped_count == 0 {
        return None;
    }

    let mut raw_min = Vec2::splat(f32::INFINITY);
    let mut raw_max = Vec2::splat(f32::NEG_INFINITY);
    let mut visible_source_sum = Vec3::ZERO;
    let mut visible_source_count = 0_u32;
    let mut all_source_sum = Vec3::ZERO;
    for source_point in clipped_source.iter().copied().take(clipped_count) {
        let clip = projection * source_to_view.transform_point3(source_point).extend(1.0);
        if !clip.is_finite() || clip.w.abs() <= f32::EPSILON {
            continue;
        }
        let ndc = clip.truncate() / clip.w;
        if !ndc.is_finite() {
            continue;
        }
        let pixel = Vec2::new(
            (ndc.x * 0.5 + 0.5) * viewport.x as f32,
            (0.5 - ndc.y * 0.5) * viewport.y as f32,
        );
        raw_min = raw_min.min(pixel);
        raw_max = raw_max.max(pixel);
        all_source_sum += source_point;
        if (-1.0..=1.0).contains(&ndc.x) && (-1.0..=1.0).contains(&ndc.y) {
            visible_source_sum += source_point;
            visible_source_count = visible_source_count.saturating_add(1);
        }
    }
    if !raw_min.is_finite() || !raw_max.is_finite() {
        return None;
    }
    let viewport_max = Vec2::new(viewport.x as f32, viewport.y as f32);
    let rect_min = raw_min.clamp(Vec2::ZERO, viewport_max);
    let rect_max = raw_max.clamp(Vec2::ZERO, viewport_max);
    let rect_size = (rect_max - rect_min).max(Vec2::ZERO);
    if !rect_size.is_finite() || rect_size.x <= 0.0 || rect_size.y <= 0.0 {
        return None;
    }
    let side_clipped = raw_min != rect_min || raw_max != rect_max;
    let representative = if visible_source_count != 0 {
        visible_source_sum / visible_source_count as f32
    } else {
        all_source_sum / clipped_count as f32
    };
    if !representative.is_finite() {
        return None;
    }
    let radial = (representative - reveal.center_source).normalize_or_zero();
    let radial_pixels = projected_source_direction_pixels(
        source_to_view,
        representative,
        radial,
        projection,
        viewport,
        perspective,
    )
    .map_or(0.0, Vec2::length);
    let mut jacobian_frobenius_squared = 0.0_f32;
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        let derivative = projected_source_direction_pixels(
            source_to_view,
            representative,
            axis,
            projection,
            viewport,
            perspective,
        )?;
        jacobian_frobenius_squared += derivative.length_squared();
    }
    let isotropic_pixels = (jacobian_frobenius_squared / 3.0).sqrt();
    let radial_pixels_per_source_unit = radial_pixels.max(isotropic_pixels * 0.25);
    if !radial_pixels_per_source_unit.is_finite() || radial_pixels_per_source_unit <= 0.0 {
        return None;
    }
    let nearest = Vec3::new(
        reveal.center_source.x.clamp(min.x, max.x),
        reveal.center_source.y.clamp(min.y, max.y),
        reveal.center_source.z.clamp(min.z, max.z),
    );
    let radial_min = (nearest - reveal.center_source).length();
    let radial_max = corners.into_iter().fold(0.0_f32, |distance, corner| {
        distance.max((corner - reveal.center_source).length())
    });
    if !radial_min.is_finite() || !radial_max.is_finite() || radial_max < radial_min {
        return None;
    }
    Some(GaussianRadialRegionViewSubmission {
        handle,
        source_identity,
        instance,
        presentation_identity: radial_presentation_identity(reveal),
        end_radius: reveal.end_radius,
        viewport: viewport.to_array(),
        perspective,
        rect_min: rect_min.to_array(),
        rect_max: rect_max.to_array(),
        radial_min,
        radial_max,
        radial_pixels_per_source_unit,
        confidence: if near_or_far_clipped || side_clipped || radial == Vec3::ZERO {
            GaussianRadialViewCoverageConfidence::Conservative
        } else {
            GaussianRadialViewCoverageConfidence::High
        },
        evidence_index,
    })
}

struct MythStreamRegionVisibility {
    active: Vec<bool>,
    planned: Vec<bool>,
}

fn myth_stream_bounds_intersect_view(
    bounds: GaussianStreamBounds,
    source_to_world: Mat4,
    presentation_bounds: GaussianStreamingPresentationBounds,
    camera: &RenderCamera,
    frustum_margin: Option<StreamedFrustumMarginProfile>,
) -> bool {
    let source_min = Vec3::from_array(bounds.min());
    let source_max = Vec3::from_array(bounds.max());
    let (min, max) = match presentation_bounds {
        GaussianStreamingPresentationBounds::Baseline => {
            transformed_streamed_aabb(source_min, source_max, source_to_world)
        }
        GaussianStreamingPresentationBounds::WorldExpansion(expansion) => {
            let (mut min, mut max) =
                transformed_streamed_aabb(source_min, source_max, source_to_world);
            min -= expansion;
            max += expansion;
            (min, max)
        }
        GaussianStreamingPresentationBounds::GridSweep {
            center_source,
            swept_radius_source,
        } => {
            let baseline = transformed_streamed_aabb(source_min, source_max, source_to_world);
            if streamed_aabb_intersects_frustum(camera, baseline.0, baseline.1, frustum_margin) {
                return true;
            }
            let Some(bounds) = grid_streamed_leaf_swept_world_bounds(
                source_min,
                source_max,
                source_to_world,
                center_source,
                swept_radius_source,
            ) else {
                return false;
            };
            bounds
        }
    };
    streamed_aabb_intersects_frustum(camera, min, max, frustum_margin)
}

fn myth_stream_region_visibility(
    stream: &GaussianStream,
    active_representations: &[Option<GaussianRepresentationId>],
    reference_representations: &[Option<GaussianRepresentationId>],
    source_to_world: Mat4,
    presentation_bounds: GaussianStreamingPresentationBounds,
    camera: &RenderCamera,
    viewport: UVec2,
    kernel_size: f32,
) -> MythStreamRegionVisibility {
    let frustum_margin = streamed_frustum_margin_profile(camera, viewport, kernel_size);
    let mut active_visibility = Vec::with_capacity(stream.regions().len());
    let mut planned_visibility = Vec::with_capacity(stream.regions().len());
    let intersects = |bounds| {
        myth_stream_bounds_intersect_view(
            bounds,
            source_to_world,
            presentation_bounds,
            camera,
            frustum_margin,
        )
    };
    for (region_index, region) in stream.regions().iter().enumerate() {
        if let GaussianRegionSelection::AlwaysResident { representation } = region.selection() {
            // Residency is unconditional, but submission is not. Schema 0.11
            // gives even an always-resident Representation an exact support
            // bound, so keeping an off-screen bootstrap Page in preprocess and
            // sort would throw away that contract's runtime value.
            let visible = stream
                .representation(*representation)
                .map(GaussianRepresentation::bounds)
                .is_some_and(intersects);
            active_visibility.push(visible);
            planned_visibility.push(visible);
            continue;
        }
        let active = active_representations.get(region_index).copied().flatten();
        let planned = reference_representations
            .get(region_index)
            .copied()
            .flatten();
        let active_bounds = active.map(|representation| {
            stream
                .representation(representation)
                .map(GaussianRepresentation::bounds)
        });
        let planned_bounds = planned.map(|representation| {
            stream
                .representation(representation)
                .map(GaussianRepresentation::bounds)
        });
        // Current active spans determine this frame's candidate visibility.
        // Planned support independently determines whether the target must be
        // requested; conflating the two can starve a non-nested LOD transition.
        active_visibility.push(
            myth_stream_effective_representation_bounds(
                active_bounds.flatten(),
                planned_bounds.flatten(),
            )
            .is_some_and(intersects),
        );
        planned_visibility.push(
            myth_stream_effective_representation_bounds(
                planned_bounds.flatten(),
                active_bounds.flatten(),
            )
            .is_some_and(intersects),
        );
    }
    MythStreamRegionVisibility {
        active: active_visibility,
        planned: planned_visibility,
    }
}

fn reconcile_myth_stream_region_visibility(
    stream: &GaussianStream,
    active_representations: &[Option<GaussianRepresentationId>],
    desired_representations: &mut [Option<GaussianRepresentationId>],
    transition: &mut [Option<GaussianRepresentationId>],
    source_to_world: Mat4,
    presentation_bounds: GaussianStreamingPresentationBounds,
    camera: &RenderCamera,
    viewport: UVec2,
    kernel_size: f32,
) -> MythStreamRegionVisibility {
    let mut visibility = myth_stream_region_visibility(
        stream,
        active_representations,
        transition,
        source_to_world,
        presentation_bounds,
        camera,
        viewport,
        kernel_size,
    );

    // Representation bounds need not be nested. If a progressive
    // coarse tier misses the view but the final desired tier intersects
    // it, skip that coarse step. Conversely, retain a visible active
    // tier instead of atomically switching to an off-screen target.
    let frustum_margin = streamed_frustum_margin_profile(camera, viewport, kernel_size);
    for region_index in 0..desired_representations.len() {
        let Some(desired) = desired_representations[region_index] else {
            continue;
        };
        let active = active_representations.get(region_index).copied().flatten();
        let planned_visible = visibility
            .planned
            .get(region_index)
            .copied()
            .unwrap_or(false);
        let active_visible = active.is_some()
            && visibility
                .active
                .get(region_index)
                .copied()
                .unwrap_or(false);
        if active.is_none() && !planned_visible {
            let desired_visible = stream
                .representation(desired)
                .map(GaussianRepresentation::bounds)
                .is_some_and(|bounds| {
                    myth_stream_bounds_intersect_view(
                        bounds,
                        source_to_world,
                        presentation_bounds,
                        camera,
                        frustum_margin,
                    )
                });
            if desired_visible {
                transition[region_index] = Some(desired);
                // With no active Representation both visibility roles
                // fall back to the newly selected desired bounds.
                visibility.active[region_index] = true;
                visibility.planned[region_index] = true;
            }
        } else if active_visible && !planned_visible {
            let desired_visible = stream
                .representation(desired)
                .map(GaussianRepresentation::bounds)
                .is_some_and(|bounds| {
                    myth_stream_bounds_intersect_view(
                        bounds,
                        source_to_world,
                        presentation_bounds,
                        camera,
                        frustum_margin,
                    )
                });
            let reconciled = myth_stream_reconcile_visible_active(
                active,
                active_visible,
                planned_visible,
                desired,
                desired_visible,
                &mut desired_representations[region_index],
                &mut transition[region_index],
            );
            debug_assert!(reconciled);
            // The replacement target is known visible: either the final
            // desired Representation or the already-visible active tier.
            visibility.planned[region_index] = true;
        }
    }
    visibility
}

fn myth_stream_effective_representation_bounds(
    primary: Option<GaussianStreamBounds>,
    secondary: Option<GaussianStreamBounds>,
) -> Option<GaussianStreamBounds> {
    // Active physical spans and planned demand retain independent visibility
    // during asynchronous transitions. The other role is used only before
    // the primary role has selected a Representation.
    primary.or(secondary)
}

fn myth_stream_reconcile_visible_active(
    active: Option<GaussianRepresentationId>,
    active_visible: bool,
    planned_visible: bool,
    final_desired: GaussianRepresentationId,
    final_desired_visible: bool,
    desired: &mut Option<GaussianRepresentationId>,
    transition: &mut Option<GaussianRepresentationId>,
) -> bool {
    let Some(active) = active.filter(|_| active_visible && !planned_visible) else {
        return false;
    };
    if final_desired_visible {
        // Progressive authored tiers need not have nested support. If the
        // intermediate target is off-screen but the final camera result is
        // visible, skip directly to that result instead of false-settling on
        // the current active tier forever.
        *desired = Some(final_desired);
        *transition = Some(final_desired);
        return true;
    }
    // No demand is issued for an off-screen target. Publish the retained,
    // visible active tier as the post-visibility desired result as well, so
    // presentation telemetry and the reference domain cannot wait forever on
    // work the planner deliberately suppressed. The pre-budget camera choice
    // was recorded before visibility reconciliation and remains available for
    // the next frame's hysteresis decision.
    *desired = Some(active);
    *transition = Some(active);
    true
}

fn append_myth_stream_reference_representation(
    snapshot: &MythGaussianStreamSnapshot,
    representation: GaussianRepresentationId,
    active: bool,
    streaming_region_index: u32,
    reference_offset: u64,
    reference_count: u64,
    output: &mut Vec<MythStreamedPagePlan>,
) {
    if !active {
        return;
    }
    let descriptor = snapshot
        .manifest()
        .representation(representation)
        .expect("active MGS representation vanished from a validated manifest");
    let representation_count = descriptor.splat_count();
    let mut representation_offset = 0_u64;
    for span_id in descriptor.spans() {
        let span = snapshot
            .manifest()
            .span(*span_id)
            .expect("active MGS span vanished from a validated manifest");
        let physical = snapshot
            .page(span.page())
            .expect("active MGS representation references a non-ready physical page");
        output.push(MythStreamedPagePlan {
            page_index: span.page().index(),
            source_page_key: physical.key(),
            point_count: u32::try_from(physical.page().point_count())
                .expect("MGS physical page exceeds the u32 runtime ABI"),
            source_start: span.first_splat(),
            source_count: span.splat_count(),
            source_kind: gaussian_source_kind(physical.page()),
            reference_offset,
            reference_count,
            representation_offset,
            representation_count,
            streaming_region_index,
        });
        representation_offset = representation_offset
            .checked_add(u64::from(span.splat_count()))
            .expect("MGS representation-domain offset overflowed u64");
    }
    debug_assert_eq!(representation_offset, representation_count);
}

fn myth_stream_region_reference_count(
    stream: &GaussianStream,
    region: GaussianRegionId,
    desired: Option<GaussianRepresentationId>,
) -> u64 {
    let selection = stream
        .region(region)
        .expect("MGS Region vanished from a validated manifest")
        .selection();
    match selection {
        GaussianRegionSelection::AlwaysResident { representation } => stream
            .representation(*representation)
            .expect("always-resident MGS representation vanished")
            .splat_count(),
        GaussianRegionSelection::Adaptive { representations } => desired
            .and_then(|representation| stream.representation(representation))
            .map_or_else(
                || {
                    // A validated planner normally selects one desired tier for
                    // every adaptive Region. Retain a deterministic, active-free
                    // fallback for defensive snapshots instead of deriving the
                    // quota from a transient active/target Representation.
                    representations
                        .iter()
                        .map(|representation| {
                            stream
                                .representation(*representation)
                                .expect("adaptive MGS representation vanished")
                                .splat_count()
                        })
                        .max()
                        .expect("validated adaptive MGS Region has no representations")
                },
                GaussianRepresentation::splat_count,
            ),
    }
}

fn myth_stream_progressive_representation(
    stream: &GaussianStream,
    region: GaussianRegionId,
    active: Option<GaussianRepresentationId>,
    active_gpu_resident: bool,
    desired: GaussianRepresentationId,
    desired_closure_warm: bool,
    reference_pixels_per_source_unit: f64,
    bootstrap_max_error_pixels: f32,
) -> GaussianRepresentationId {
    let Some(region) = stream.region(region) else {
        return desired;
    };
    let GaussianRegionSelection::Adaptive { representations } = region.selection() else {
        return desired;
    };
    let Some(desired_slot) = representations
        .iter()
        .position(|representation| *representation == desired)
    else {
        return desired;
    };
    let allowed = &representations[desired_slot..];
    let smallest_allowed = allowed
        .iter()
        .copied()
        .min_by_key(|representation| {
            stream
                .representation(*representation)
                .map_or(u64::MAX, GaussianRepresentation::splat_count)
        })
        .unwrap_or(desired);
    let bootstrap = || {
        if desired_closure_warm {
            // Re-establish the exact camera-selected closure through the
            // normal demand/commit transaction. Its CPU and GPU resources are
            // already complete for this source generation, so replaying the
            // authored coarse ladder would only introduce a visual pop.
            return desired;
        }
        let Some(desired_error) = stream
            .representation(desired)
            .and_then(GaussianRepresentation::geometric_error)
        else {
            return smallest_allowed;
        };
        let desired_projected_error = f64::from(desired_error) * reference_pixels_per_source_unit;
        let error_ceiling = f64::from(bootstrap_max_error_pixels);
        if !desired_projected_error.is_finite()
            || desired_projected_error > error_ceiling
            || !reference_pixels_per_source_unit.is_finite()
            || reference_pixels_per_source_unit <= 0.0
        {
            // A scene-budget decision may itself exceed the presentation
            // ceiling. Never select a tier finer than that budgeted desired
            // Representation; request it directly instead.
            return desired;
        }
        allowed
            .iter()
            .rev()
            .copied()
            .find(|representation| {
                stream
                    .representation(*representation)
                    .and_then(GaussianRepresentation::geometric_error)
                    .is_some_and(|error| {
                        f64::from(error) * reference_pixels_per_source_unit <= error_ceiling
                    })
            })
            .unwrap_or(desired)
    };
    let Some(active) = active else {
        return bootstrap();
    };
    if !active_gpu_resident {
        // Grace preserves logical state, not physical residency. Recover a
        // warm desired closure directly, or use the same error-bounded cold
        // bootstrap as a Region with no active Representation.
        return bootstrap();
    }
    let Some(active_slot) = representations
        .iter()
        .position(|representation| *representation == active)
    else {
        return smallest_allowed;
    };
    if desired_slot < active_slot {
        representations[active_slot - 1]
    } else {
        // Coarsening is allowed to converge immediately: it reduces work and
        // does not delay the first useful image. Finer movement remains one
        // authored tier per atomic publication.
        desired
    }
}

fn myth_stream_hysteretic_desired(
    stream: &GaussianStream,
    region: GaussianRegionId,
    camera_desired: GaussianRepresentationId,
    previous_desired: Option<GaussianRepresentationId>,
    pixels_per_source_unit: f64,
    target_error_pixels: f32,
    hysteresis_ratio: f32,
) -> GaussianRepresentationId {
    let Some(previous_desired) = previous_desired else {
        return camera_desired;
    };
    if previous_desired == camera_desired
        || hysteresis_ratio <= 0.0
        || !hysteresis_ratio.is_finite()
        || !pixels_per_source_unit.is_finite()
        || pixels_per_source_unit <= 0.0
        || !target_error_pixels.is_finite()
        || target_error_pixels <= 0.0
    {
        return camera_desired;
    }
    let Some(region) = stream.region(region) else {
        return camera_desired;
    };
    let GaussianRegionSelection::Adaptive { representations } = region.selection() else {
        return camera_desired;
    };
    let Some(previous_slot) = representations
        .iter()
        .position(|representation| *representation == previous_desired)
    else {
        return camera_desired;
    };
    let Some(camera_slot) = representations
        .iter()
        .position(|representation| *representation == camera_desired)
    else {
        return camera_desired;
    };
    if previous_slot.abs_diff(camera_slot) != 1 {
        // Policy, constraint, or scene-budget changes may legitimately move by
        // more than one authored tier. Never let temporal history delay those
        // decisive changes.
        return camera_desired;
    }
    let coarser = representations[previous_slot.max(camera_slot)];
    let Some(coarser_error) = stream
        .representation(coarser)
        .and_then(GaussianRepresentation::geometric_error)
    else {
        // Distance-fallback Regions have no stable projected-error boundary.
        return camera_desired;
    };
    let projected_error = f64::from(coarser_error) * pixels_per_source_unit;
    if !projected_error.is_finite() {
        return camera_desired;
    }
    let target = f64::from(target_error_pixels);
    let ratio = f64::from(hysteresis_ratio);
    let coarsen_threshold = target * (1.0 - ratio);
    let refine_threshold = target * (1.0 + ratio);
    if previous_slot < camera_slot {
        // The camera crossed toward a coarser tier. Keep the prior fine tier
        // until the coarser tier is comfortably below the nominal threshold.
        if projected_error <= coarsen_threshold {
            camera_desired
        } else {
            previous_desired
        }
    } else {
        // The camera crossed toward a finer tier. Keep the prior coarse tier
        // until its projected error is clearly above the nominal threshold.
        if projected_error >= refine_threshold {
            camera_desired
        } else {
            previous_desired
        }
    }
}

fn myth_stream_next_budget_coarsening(
    stream: &GaussianStream,
    region: GaussianRegionId,
    current: GaussianRepresentationId,
) -> Option<(GaussianRepresentationId, u64, u64)> {
    let region = stream.region(region).expect("budgeted MGS Region vanished");
    let GaussianRegionSelection::Adaptive { representations } = region.selection() else {
        return None;
    };
    let current_slot = representations
        .iter()
        .position(|representation| *representation == current)
        .expect("budgeted MGS Representation does not belong to its Region");
    let current_count = stream
        .representation(current)
        .expect("budgeted MGS Representation vanished")
        .splat_count();
    representations
        .iter()
        .copied()
        .skip(current_slot + 1)
        .find_map(|candidate| {
            let candidate_count = stream
                .representation(candidate)
                .expect("coarser MGS Representation vanished")
                .splat_count();
            (candidate_count < current_count).then_some((candidate, current_count, candidate_count))
        })
}

fn myth_stream_representation_page_keys(
    snapshot: &MythGaussianStreamSnapshot,
    representation: GaussianRepresentationId,
) -> Option<Vec<GaussianSourcePageKey>> {
    let descriptor = snapshot.manifest().representation(representation)?;
    descriptor
        .spans()
        .iter()
        .map(|span_id| {
            let span = snapshot.manifest().span(*span_id)?;
            snapshot
                .page(span.page())
                .map(MythGaussianStreamPageSnapshot::key)
        })
        .collect()
}

fn myth_stream_representation_key(
    stream: &GaussianStream,
    representation: GaussianRepresentationId,
) -> GaussianStreamingRepresentationKey {
    let descriptor = stream
        .representation(representation)
        .expect("MGS logical representation vanished from a validated manifest");
    GaussianStreamingRepresentationKey::new(representation.index(), descriptor.level())
}

fn myth_stream_demand_page_keys(
    snapshot: &MythGaussianStreamSnapshot,
    demand: &MythGaussianStreamRepresentationDemand,
) -> Option<Arc<[GaussianSourcePageKey]>> {
    demand
        .pages()
        .iter()
        .all(|page| snapshot.page(*page).is_some())
        .then(|| Arc::clone(demand.page_keys()))
}

fn append_myth_stream_residency_touches(
    snapshot: &MythGaussianStreamSnapshot,
    handle: GaussianAssetHandle,
    pages: &[myth_gaussian::stream::GaussianStreamPageId],
    claimed: &mut FxHashSet<(GaussianAssetHandle, GaussianSourcePageKey)>,
    output: &mut Vec<MythStreamedPagePlan>,
) -> bool {
    let mut complete = true;
    for page_id in pages {
        let Some(physical) = snapshot.page(*page_id) else {
            complete = false;
            continue;
        };
        if !claimed.insert((handle, physical.key())) {
            continue;
        }
        output.push(MythStreamedPagePlan {
            page_index: page_id.index(),
            source_page_key: physical.key(),
            point_count: u32::try_from(physical.page().point_count())
                .expect("MGS physical page exceeds the u32 runtime ABI"),
            source_start: 0,
            source_count: 0,
            source_kind: gaussian_source_kind(physical.page()),
            reference_offset: 0,
            reference_count: 0,
            representation_offset: 0,
            representation_count: 0,
            streaming_region_index: u32::MAX,
        });
    }
    complete
}

fn merge_myth_stream_segments(mut pages: Vec<MythStreamedPagePlan>) -> Vec<MythStreamedPagePlan> {
    pages.sort_unstable_by(|left, right| {
        (
            left.source_page_key,
            left.source_start,
            left.reference_offset,
            left.representation_offset,
            left.streaming_region_index,
        )
            .cmp(&(
                right.source_page_key,
                right.source_start,
                right.reference_offset,
                right.representation_offset,
                right.streaming_region_index,
            ))
    });
    let mut merged: Vec<MythStreamedPagePlan> = Vec::with_capacity(pages.len());
    for mut page in pages {
        if let Some(previous) = merged.last_mut()
            && previous.source_page_key == page.source_page_key
            && previous.streaming_region_index == page.streaming_region_index
        {
            debug_assert_eq!(previous.point_count, page.point_count);
            debug_assert_eq!(previous.source_kind, page.source_kind);
            let previous_end = previous
                .source_start
                .checked_add(previous.source_count)
                .expect("MGS stream segment end overflowed u32");
            let page_end = page
                .source_start
                .checked_add(page.source_count)
                .expect("MGS stream segment end overflowed u32");
            if page.source_start < previous_end {
                if page_end <= previous_end {
                    // The physical splats already have a deterministic owner:
                    // sorting by reference offset makes the earliest logical
                    // interval win an exact overlap.
                    continue;
                }
                let covered_prefix = previous_end - page.source_start;
                page.source_start = previous_end;
                page.source_count = page_end - previous_end;
                page.representation_offset = page
                    .representation_offset
                    .checked_add(u64::from(covered_prefix))
                    .expect("trimmed MGS representation offset overflowed u64");
            }
            let previous_representation_end = previous
                .representation_offset
                .checked_add(u64::from(previous.source_count))
                .expect("MGS representation segment end overflowed u64");
            if page.source_start == previous_end
                && page.reference_offset == previous.reference_offset
                && page.reference_count == previous.reference_count
                && page.representation_count == previous.representation_count
                && page.representation_offset == previous_representation_end
            {
                previous.source_count = previous
                    .source_count
                    .checked_add(page.source_count)
                    .expect("merged MGS stream segment overflowed u32");
                continue;
            }
        }
        merged.push(page);
    }
    merged
}

#[cfg(feature = "3dgs-sog")]
fn streamed_leaf_visibility(
    snapshot: &StreamedSogSnapshot,
    source_to_world: Mat4,
    presentation_bounds: GaussianStreamingPresentationBounds,
    camera: &RenderCamera,
    viewport: UVec2,
    kernel_size: f32,
) -> Vec<bool> {
    streamed_manifest_leaf_visibility(
        snapshot.manifest(),
        source_to_world,
        presentation_bounds,
        camera,
        viewport,
        kernel_size,
    )
}

#[cfg(feature = "3dgs-sog")]
fn streamed_manifest_leaf_visibility(
    manifest: &StreamedSogManifest,
    source_to_world: Mat4,
    presentation_bounds: GaussianStreamingPresentationBounds,
    camera: &RenderCamera,
    viewport: UVec2,
    kernel_size: f32,
) -> Vec<bool> {
    let frustum_margin = streamed_frustum_margin_profile(camera, viewport, kernel_size);
    manifest
        .leaves()
        .iter()
        .map(|leaf| {
            let (min, max) = match presentation_bounds {
                GaussianStreamingPresentationBounds::Baseline => {
                    transformed_streamed_bounds(leaf.bounds(), source_to_world)
                }
                GaussianStreamingPresentationBounds::WorldExpansion(expansion) => {
                    let (mut min, mut max) =
                        transformed_streamed_bounds(leaf.bounds(), source_to_world);
                    // Radial reveal never enlarges a splat, but its
                    // lift/oscillation translates centers.
                    min -= expansion;
                    max += expansion;
                    (min, max)
                }
                GaussianStreamingPresentationBounds::GridSweep {
                    center_source,
                    swept_radius_source,
                } => {
                    let baseline_bounds =
                        transformed_streamed_bounds(leaf.bounds(), source_to_world);
                    if streamed_aabb_intersects_frustum(
                        camera,
                        baseline_bounds.0,
                        baseline_bounds.1,
                        frustum_margin,
                    ) {
                        // Keep final-view leaves warm during the reveal so the
                        // exact baseline endpoint does not introduce an LOD
                        // request/pop. This is the unexpanded baseline set,
                        // not the previous blanket endRadius expansion.
                        return true;
                    }
                    let Some(bounds) = grid_streamed_leaf_swept_world_bounds(
                        Vec3::from(leaf.bounds().min()),
                        Vec3::from(leaf.bounds().max()),
                        source_to_world,
                        center_source,
                        swept_radius_source,
                    ) else {
                        return false;
                    };
                    bounds
                }
            };
            streamed_aabb_intersects_frustum(camera, min, max, frustum_margin)
        })
        .collect()
}

fn streamed_aabb_intersects_frustum(
    camera: &RenderCamera,
    min: Vec3,
    max: Vec3,
    margin_profile: Option<StreamedFrustumMarginProfile>,
) -> bool {
    let Some((min, max)) = finite_streamed_aabb_for_frustum(min, max) else {
        // A finite source AABB and affine transform can still overflow f32 in
        // world space. Treat an unrepresentable bound as visible: rejecting it
        // here would turn numeric range into camera-dependent data loss.
        return true;
    };
    let Some(margin_profile) = margin_profile else {
        // The screen-space support could not be represented conservatively in
        // world-space f32. Keep the region rather than turning a numeric
        // boundary into missing streamed data.
        return true;
    };
    let Some(margin) = streamed_frustum_world_margin(margin_profile, min, max) else {
        return true;
    };
    let expanded_min = min - Vec3::splat(margin);
    let expanded_max = max + Vec3::splat(margin);
    let Some((expanded_min, expanded_max)) =
        finite_streamed_aabb_for_frustum(expanded_min, expanded_max)
    else {
        return true;
    };
    streamed_gaussian_aabb_intersects_view(camera, expanded_min, expanded_max)
}

fn streamed_gaussian_aabb_intersects_view(camera: &RenderCamera, min: Vec3, max: Vec3) -> bool {
    // Gaussian preprocess deliberately admits centers between the camera and
    // its near plane because their projected footprint can still cover the
    // viewport. Test only the four side planes here; the camera plane below
    // rejects wholly-behind regions without reintroducing the mesh near-plane
    // policy.
    for plane in &camera.frustum.planes()[..4] {
        let p = Vec3::new(
            if plane.x >= 0.0 { max.x } else { min.x },
            if plane.y >= 0.0 { max.y } else { min.y },
            if plane.z >= 0.0 { max.z } else { min.z },
        );
        let distance = f64::from(plane.x) * f64::from(p.x)
            + f64::from(plane.y) * f64::from(p.y)
            + f64::from(plane.z) * f64::from(p.z)
            + f64::from(plane.w);
        if distance < 0.0 {
            return false;
        }
    }

    let camera_to_world = camera.view_matrix.inverse();
    let forward = camera_to_world
        .transform_vector3(-Vec3::Z)
        .normalize_or_zero();
    let camera_position = Vec3::from(camera.position);
    if !forward.is_finite() || forward == Vec3::ZERO || !camera_position.is_finite() {
        return true;
    }
    let depth_vertex = |maximize: bool| {
        let pick = |normal: f32, low: f32, high: f32| {
            if (normal >= 0.0) == maximize {
                high
            } else {
                low
            }
        };
        let point = Vec3::new(
            pick(forward.x, min.x, max.x),
            pick(forward.y, min.y, max.y),
            pick(forward.z, min.z, max.z),
        );
        let delta = point - camera_position;
        f64::from(forward.x) * f64::from(delta.x)
            + f64::from(forward.y) * f64::from(delta.y)
            + f64::from(forward.z) * f64::from(delta.z)
    };
    if depth_vertex(true) <= 0.0 {
        return false;
    }

    // The perspective projection is reverse-Z with an infinite far plane.
    // Orthographic preprocess retains the near-side footprint but still
    // rejects centers beyond its finite far distance.
    let is_orthographic = camera.unjittered_projection.w_axis.w.abs() > f32::EPSILON;
    !is_orthographic || !camera.far.is_finite() || depth_vertex(false) <= f64::from(camera.far)
}

fn finite_streamed_aabb_for_frustum(min: Vec3, max: Vec3) -> Option<(Vec3, Vec3)> {
    (min.is_finite() && max.is_finite()).then_some((min, max))
}

#[derive(Clone, Copy)]
enum StreamedFrustumMarginProfile {
    Perspective {
        world_per_distance: f64,
        camera_position: [f64; 3],
    },
    Orthographic {
        world_margin: f32,
    },
}

fn streamed_frustum_margin_profile(
    camera: &RenderCamera,
    viewport: UVec2,
    kernel_size: f32,
) -> Option<StreamedFrustumMarginProfile> {
    if !kernel_size.is_finite() || kernel_size < 0.0 || viewport.x == 0 || viewport.y == 0 {
        return None;
    }

    // The vertex kernel has local radius two. This bounds both the low-pass
    // variance and the shader's 0.025 minimum minor eigenvalue. The original
    // 3D finite support is already present in the Region AABB.
    let variance = f64::from(kernel_size) * 0.25 + STREAMED_FRUSTUM_MIN_VARIANCE_PIXELS_SQ;
    let max_footprint =
        STREAMED_FRUSTUM_MAX_FOOTPRINT_PIXELS.min(f64::from(viewport.x.min(viewport.y)));
    let pixel_margin = (2.0 * std::f64::consts::SQRT_2 * variance.sqrt()).min(max_footprint);

    let projection = camera.unjittered_projection;
    let focal_x = f64::from(projection.x_axis.x.abs()) * f64::from(viewport.x) * 0.5;
    let focal_y = f64::from(projection.y_axis.y.abs()) * f64::from(viewport.y) * 0.5;
    let focal = focal_x.min(focal_y);
    if !focal.is_finite() || focal <= 0.0 || !pixel_margin.is_finite() {
        return None;
    }

    if projection.w_axis.w.abs() <= f32::EPSILON {
        let camera_position = Vec3::from(camera.position).to_array().map(f64::from);
        let world_per_distance = pixel_margin / focal;
        (world_per_distance.is_finite() && world_per_distance >= 0.0).then_some(
            StreamedFrustumMarginProfile::Perspective {
                world_per_distance,
                camera_position,
            },
        )
    } else {
        let world_margin = pixel_margin / focal;
        (world_margin.is_finite() && world_margin <= f64::from(f32::MAX)).then_some(
            StreamedFrustumMarginProfile::Orthographic {
                world_margin: world_margin as f32,
            },
        )
    }
}

fn streamed_frustum_world_margin(
    profile: StreamedFrustumMarginProfile,
    min: Vec3,
    max: Vec3,
) -> Option<f32> {
    let world_margin = match profile {
        StreamedFrustumMarginProfile::Perspective {
            world_per_distance,
            camera_position,
        } => {
            let farthest_axis_delta = std::array::from_fn::<_, 3, _>(|axis| {
                (f64::from(min[axis]) - camera_position[axis])
                    .abs()
                    .max((f64::from(max[axis]) - camera_position[axis]).abs())
            });
            // The L1 norm is a cheap conservative upper bound on Euclidean
            // distance. This runs once per streamed Region during LOD evaluation,
            // so avoid introducing another square root into the hot traversal.
            let farthest_distance_upper =
                farthest_axis_delta[0] + farthest_axis_delta[1] + farthest_axis_delta[2];
            world_per_distance * farthest_distance_upper
        }
        StreamedFrustumMarginProfile::Orthographic { world_margin } => {
            return Some(world_margin);
        }
    };
    (world_margin.is_finite() && world_margin <= f64::from(f32::MAX)).then_some(world_margin as f32)
}

fn grid_streamed_leaf_swept_world_bounds(
    source_min: Vec3,
    source_max: Vec3,
    source_to_world: Mat4,
    center_source: Vec3,
    swept_radius_source: f32,
) -> Option<(Vec3, Vec3)> {
    let closest = center_source.clamp(source_min, source_max);
    let delta = closest - center_source;
    let distance_sq = f64::from(delta.x) * f64::from(delta.x)
        + f64::from(delta.y) * f64::from(delta.y)
        + f64::from(delta.z) * f64::from(delta.z);
    let radius = f64::from(swept_radius_source);
    if distance_sq > radius * radius {
        return None;
    }

    // Any affected grid block lies inside this conservative source-space
    // cube. Clipping the leaf before transforming avoids the previous
    // endRadius-sized expansion on every leaf, while retaining every possible
    // source endpoint.
    let saturating_bound = |center: f32, offset: f32| {
        (f64::from(center) + f64::from(offset)).clamp(-f64::from(f32::MAX), f64::from(f32::MAX))
            as f32
    };
    let swept_min = Vec3::new(
        saturating_bound(center_source.x, -swept_radius_source),
        saturating_bound(center_source.y, -swept_radius_source),
        saturating_bound(center_source.z, -swept_radius_source),
    );
    let swept_max = Vec3::new(
        saturating_bound(center_source.x, swept_radius_source),
        saturating_bound(center_source.y, swept_radius_source),
        saturating_bound(center_source.z, swept_radius_source),
    );
    let clipped_min = source_min.max(swept_min);
    let clipped_max = source_max.min(swept_max);
    let (mut world_min, mut world_max) =
        transformed_streamed_aabb(clipped_min, clipped_max, source_to_world);
    let center_world = source_to_world.transform_point3(center_source);
    if center_world.is_finite() {
        // An affine transform maps every center-to-source flight path to the
        // line segment between these endpoints. Their AABB union therefore
        // conservatively contains the complete animated sweep.
        world_min = world_min.min(center_world);
        world_max = world_max.max(center_world);
    } else {
        // A non-finite animated center is clipped by preprocess. Retain the
        // original leaf endpoint bounds needed after its landing transition.
        (world_min, world_max) = transformed_streamed_aabb(source_min, source_max, source_to_world);
    }
    Some((world_min, world_max))
}

#[cfg(feature = "3dgs-sog")]
fn transformed_streamed_bounds(
    bounds: myth_assets::loaders::streamed_sog::StreamedSogBounds,
    transform: Mat4,
) -> (Vec3, Vec3) {
    transformed_streamed_aabb(
        Vec3::from(bounds.min()),
        Vec3::from(bounds.max()),
        transform,
    )
}

fn transformed_streamed_aabb(source_min: Vec3, source_max: Vec3, transform: Mat4) -> (Vec3, Vec3) {
    let mut world_min = Vec3::splat(f32::INFINITY);
    let mut world_max = Vec3::splat(f32::NEG_INFINITY);
    for x in [source_min.x, source_max.x] {
        for y in [source_min.y, source_max.y] {
            for z in [source_min.z, source_max.z] {
                let corner = transform.transform_point3(Vec3::new(x, y, z));
                world_min = world_min.min(corner);
                world_max = world_max.max(corner);
            }
        }
    }
    (world_min, world_max)
}

#[cfg(feature = "3dgs-sog")]
fn streamed_model_signature(model: Mat4) -> [u32; 16] {
    model.to_cols_array().map(f32::to_bits)
}

#[cfg(feature = "3dgs-sog")]
fn streamed_camera_orientation_changed(
    cached_forward: Vec3,
    cached_up: Vec3,
    camera_forward: Vec3,
    camera_up: Vec3,
) -> bool {
    !camera_forward.is_finite()
        || camera_forward == Vec3::ZERO
        || !camera_up.is_finite()
        || camera_up == Vec3::ZERO
        || cached_forward.dot(camera_forward) < STREAMED_CAMERA_ROTATION_DOT_THRESHOLD
        || cached_up.dot(camera_up) < STREAMED_CAMERA_ROTATION_DOT_THRESHOLD
}

#[cfg(feature = "3dgs-sog")]
fn streamed_evaluation_required(
    state: Option<&StreamedGaussianInstanceState>,
    pending: &PendingStreamedInstance,
    asset_version: u32,
    leaf_count: usize,
    policy: GaussianStreamingPolicy,
    camera_position: Vec3,
    camera_forward: Vec3,
    camera_up: Vec3,
    frame_epoch: u64,
) -> bool {
    let Some(cache) = state.and_then(|state| state.evaluation.as_ref()) else {
        return true;
    };
    if cache.asset_version != asset_version
        || cache.model_signature != streamed_model_signature(pending.model_matrix)
        || cache.lod_constraint != pending.lod_constraint
        || cache.presentation_bounds_signature != pending.presentation_bounds.signature()
        || cache.viewport != pending.viewport
        || cache.kernel_size_bits != pending.kernel_size.to_bits()
        || cache.policy != policy
        || cache.leaves.len() != leaf_count
    {
        return true;
    }
    let camera_moved =
        cache.camera_position.distance(camera_position) > STREAMED_CAMERA_MOVE_THRESHOLD;
    let camera_rotated = streamed_camera_orientation_changed(
        cache.camera_forward,
        cache.camera_up,
        camera_forward,
        camera_up,
    );
    let relative_change = |current: f32, previous: f32| {
        (current - previous).abs() / previous.abs().max(f32::EPSILON)
            > STREAMED_FOV_RELATIVE_THRESHOLD
    };
    let camera_changed = camera_moved
        || camera_rotated
        || relative_change(
            pending.view.tan_half_vertical_fov,
            cache.tan_half_vertical_fov,
        )
        || relative_change(
            pending.view.tan_half_horizontal_fov,
            cache.tan_half_horizontal_fov,
        );
    camera_changed
        || frame_epoch.saturating_sub(cache.frame_epoch) >= STREAMED_EVALUATION_INTERVAL_FRAMES
}

#[cfg(feature = "3dgs-sog")]
fn streamed_transition_candidate(
    state: StreamedLeafState,
    leaf: &StreamedSogLeaf,
    desired: StreamedSogRangeId,
) -> Option<StreamedSogRangeId> {
    let Some(active) = state.active else {
        return leaf.coarsest_lod().map(StreamedSogRange::id);
    };
    if active == desired {
        return None;
    }
    if desired.lod_level() < active.lod_level() {
        return (0..active.lod_level())
            .rev()
            .find_map(|lod| leaf.lod(lod))
            .map(StreamedSogRange::id);
    }
    Some(desired)
}

/// Updates one leaf exactly once for the frame. A target becomes active only
/// after an earlier successful submission published that exact transition;
/// an abandoned extraction can therefore never advance Progressive state.
#[cfg(feature = "3dgs-sog")]
fn update_streamed_leaf_state(
    state: &mut StreamedLeafState,
    leaf: &StreamedSogLeaf,
    desired: StreamedSogRangeId,
    progressive: bool,
    target_was_submitted: impl FnOnce(StreamedSogRangeId) -> bool,
) {
    let candidate = if progressive {
        streamed_transition_candidate(*state, leaf, desired)
    } else {
        (state.active != Some(desired)).then_some(desired)
    };
    if state.target != candidate {
        state.target = candidate;
    }
    if let Some(target) = state.target
        && target_was_submitted(target)
    {
        state.active = Some(target);
        state.target = None;
    }
}

#[cfg(feature = "3dgs-sog")]
fn streamed_ready_fallback(
    leaf: &StreamedSogLeaf,
    active: StreamedSogRangeId,
    mut is_ready: impl FnMut(StreamedSogRangeId) -> bool,
) -> Option<StreamedSogRangeId> {
    // Recovery may only preserve or reduce quality. In particular, a
    // CoarsestOnly instance must never borrow a finer tier merely because
    // another view kept that Page resident.
    for lod in active.lod_level() + 1..leaf.lods().len() as u32 {
        if let Some(range) = leaf.lod(lod)
            && is_ready(range.id())
        {
            return Some(range.id());
        }
    }
    None
}

#[cfg(feature = "3dgs-sog")]
fn streamed_recovery_fallback(
    leaf: &StreamedSogLeaf,
    active: StreamedSogRangeId,
    mut is_gpu_resident: impl FnMut(StreamedSogRangeId) -> bool,
    mut is_cpu_ready: impl FnMut(StreamedSogRangeId) -> bool,
) -> Option<(StreamedSogRangeId, bool)> {
    streamed_ready_fallback(leaf, active, &mut is_gpu_resident)
        .map(|fallback| (fallback, true))
        .or_else(|| {
            streamed_ready_fallback(leaf, active, &mut is_cpu_ready)
                .map(|fallback| (fallback, false))
        })
}

#[cfg(feature = "3dgs-sog")]
fn streamed_payload_is_gpu_resident(
    snapshot: &StreamedSogSnapshot,
    id: StreamedSogPayloadId,
    resident_page_keys: &[GaussianSourcePageKey],
) -> bool {
    snapshot.payload(id).is_some_and(|payload| {
        payload
            .pages()
            .all(|segment| resident_page_keys.binary_search(&segment.key()).is_ok())
    })
}

#[cfg(feature = "3dgs-sog")]
fn streamed_representation_key(
    manifest: &StreamedSogManifest,
    range: StreamedSogRangeId,
) -> GaussianStreamingRepresentationKey {
    let index = range
        .leaf()
        .index()
        .checked_mul(manifest.lod_levels())
        .and_then(|base| base.checked_add(range.lod_level()))
        .expect("Streamed SOG Representation identity exceeds u32");
    GaussianStreamingRepresentationKey::new(index, range.lod_level())
}

#[cfg(feature = "3dgs-sog")]
fn append_streamed_payload_segments(
    snapshot: &StreamedSogSnapshot,
    id: StreamedSogPayloadId,
    streaming_region_index: u32,
    output: &mut Vec<StreamedPageSegment>,
) {
    let Some(payload_index) = snapshot.payload_index(id) else {
        return;
    };
    let payload_index =
        u32::try_from(payload_index).expect("Gaussian stream payload index exceeds u32");
    let payload = snapshot
        .payload_at(payload_index as usize)
        .expect("indexed Gaussian stream payload vanished");
    for segment in payload.pages() {
        output.push(StreamedPageSegment {
            payload_index,
            page_index: segment.physical_page_index(),
            source_page_key: segment.key(),
            point_count: u32::try_from(segment.page().point_count())
                .expect("Gaussian physical stream page exceeds u32"),
            source_start: segment.source_start(),
            source_count: segment.count(),
            source_kind: gaussian_source_kind(segment.page()),
            streaming_region_index,
        });
    }
}

#[cfg(feature = "3dgs-sog")]
fn merge_streamed_active_segments(mut segments: Vec<StreamedPageSegment>) -> Vec<StreamedPagePlan> {
    segments.sort_unstable_by(|left, right| {
        (
            left.source_page_key,
            left.source_start,
            left.streaming_region_index,
        )
            .cmp(&(
                right.source_page_key,
                right.source_start,
                right.streaming_region_index,
            ))
    });
    let mut merged: Vec<StreamedPagePlanBuilder> = Vec::with_capacity(segments.len());
    for segment in segments {
        if let Some(previous) = merged.last_mut()
            && previous.source_page_key == segment.source_page_key
        {
            debug_assert_eq!(previous.point_count, segment.point_count);
            debug_assert_eq!(previous.source_kind, segment.source_kind);
            debug_assert_eq!(previous.page_index, segment.page_index);
            let previous_end = previous
                .source_start
                .checked_add(previous.source_count)
                .expect("Gaussian stream segment end overflowed u32");
            let segment_end = segment
                .source_start
                .checked_add(segment.source_count)
                .expect("Gaussian stream segment end overflowed u32");
            if segment.source_start <= previous_end {
                previous.source_count = previous_end.max(segment_end) - previous.source_start;
                // The sorted union owns every physical splat exactly once.
                // A later Region receives evidence only for the suffix that
                // was not already claimed by an earlier segment.
                let newly_owned_start = previous_end.max(segment.source_start);
                if segment.streaming_region_index != u32::MAX && newly_owned_start < segment_end {
                    previous.evidence_spans.push(StreamedRegionEvidenceSpan {
                        region_index: segment.streaming_region_index,
                        source_start: newly_owned_start,
                        source_count: segment_end - newly_owned_start,
                    });
                }
                continue;
            }
        }
        let mut evidence_spans = Vec::new();
        if segment.streaming_region_index != u32::MAX {
            evidence_spans.push(StreamedRegionEvidenceSpan {
                region_index: segment.streaming_region_index,
                source_start: segment.source_start,
                source_count: segment.source_count,
            });
        }
        merged.push(StreamedPagePlanBuilder {
            payload_index: segment.payload_index,
            page_index: segment.page_index,
            source_page_key: segment.source_page_key,
            point_count: segment.point_count,
            source_start: segment.source_start,
            source_count: segment.source_count,
            source_kind: segment.source_kind,
            evidence_spans,
        });
    }
    merged
        .into_iter()
        .map(|page| StreamedPagePlan {
            payload_index: page.payload_index,
            page_index: page.page_index,
            source_page_key: page.source_page_key,
            point_count: page.point_count,
            source_start: page.source_start,
            source_count: page.source_count,
            source_kind: page.source_kind,
            evidence_spans: page.evidence_spans.into(),
        })
        .collect()
}

#[cfg(feature = "3dgs-sog")]
fn selected_streamed_span_count(
    dispatch_start: u32,
    dispatch_count: u32,
    selected_count: u32,
    span: StreamedRegionEvidenceSpan,
) -> u32 {
    if dispatch_count == 0 || selected_count == 0 {
        return 0;
    }
    debug_assert!(selected_count <= dispatch_count);
    let dispatch_end = dispatch_start
        .checked_add(dispatch_count)
        .expect("Gaussian stream dispatch end overflowed u32");
    let span_end = span
        .source_start
        .checked_add(span.source_count)
        .expect("Gaussian stream evidence span end overflowed u32");
    let overlap_start = dispatch_start.max(span.source_start);
    let overlap_end = dispatch_end.min(span_end);
    if overlap_start >= overlap_end {
        return 0;
    }
    // Both factors are u32, so their product fits u64 exactly. Keep this hot
    // high-cardinality accounting path off software-emulated u128 division.
    let relative_start = u64::from(overlap_start - dispatch_start);
    let relative_end = u64::from(overlap_end - dispatch_start);
    let selected = u64::from(selected_count);
    let source = u64::from(dispatch_count);
    u32::try_from(relative_end * selected / source - relative_start * selected / source)
        .expect("Gaussian stream evidence count exceeds u32")
}

#[cfg(feature = "3dgs-sog")]
fn attribute_streamed_dispatch_evidence(
    dispatch_start: u32,
    dispatch_count: u32,
    selected_count: u32,
    evidence_base: u32,
    spans: &[StreamedRegionEvidenceSpan],
    selected_splats: &mut [u64],
) -> u32 {
    let mut attributed_selected_splats = 0_u32;
    for &span in spans {
        let selected =
            selected_streamed_span_count(dispatch_start, dispatch_count, selected_count, span);
        let evidence_index = evidence_base
            .checked_add(span.region_index)
            .expect("SSOG rebased evidence index exceeds u32");
        let region_total = selected_splats
            .get_mut(evidence_index as usize)
            .expect("SSOG presentation evidence escaped its extraction frame");
        *region_total = region_total.saturating_add(u64::from(selected));
        attributed_selected_splats = attributed_selected_splats
            .checked_add(selected)
            .expect("SSOG dispatch evidence exceeds u32");
    }
    attributed_selected_splats
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Default)]
struct StreamDemandAccumulator {
    references: u32,
    priority: f32,
}

#[cfg(feature = "3dgs-sog")]
fn add_stream_chunk_demand(
    demands: &mut [(StreamedSogChunkId, StreamDemandAccumulator)],
    manifest: &StreamedSogManifest,
    range: StreamedSogRangeId,
    priority: f32,
) {
    let Some(chunk) = manifest
        .leaf(range.leaf())
        .and_then(|leaf| leaf.lod(range.lod_level()))
        .filter(|candidate| candidate.id() == range)
        .map(StreamedSogRange::chunk)
    else {
        return;
    };
    let Some((stored_chunk, demand)) = demands.get_mut(chunk.index() as usize) else {
        return;
    };
    debug_assert_eq!(*stored_chunk, chunk);
    demand.references = demand.references.saturating_add(1);
    demand.priority = demand.priority.max(priority);
}

/// Whether fully active indexed PackedV1 pages can share one GPU dispatch.
///
/// This fast path coalesces all CPU pages into one upload/residency unit when
/// they share one appearance table and the combined compact source fits one
/// storage-buffer binding. It is valid on the cold frame as well as warm ones.
fn can_batch_packed_asset(
    device: &wgpu::Device,
    sort_config: GaussianSortConfig,
    configured_budget: u32,
    asset: &GaussianAsset,
) -> bool {
    if asset.pages().len() < 2
        || usize::try_from(view_workset_device_capacity(
            device,
            sort_config,
            configured_budget,
        ))
        .expect("Gaussian device workset capacity exceeds usize")
            < asset.num_points()
        || asset.num_points().div_ceil(PREPROCESS_WG_SIZE as usize)
            > device.limits().max_compute_workgroups_per_dimension as usize
    {
        return false;
    }

    let binding_limit = device
        .limits()
        .max_buffer_size
        .min(device.limits().max_storage_buffer_binding_size);
    let mut shared_table = None;
    let mut source_bytes = 8usize * std::mem::size_of::<u32>();

    for page in asset.pages() {
        let GaussianPageEncoding::MythPackedV1(packed) = page.encoding() else {
            return false;
        };
        let Some(indices) = packed.sh_indices() else {
            return false;
        };
        if let Some(table) = shared_table {
            if !Arc::ptr_eq(table, packed.sh_table()) {
                return false;
            }
        } else {
            shared_table = Some(packed.sh_table());
        }
        let Some(next_bytes) = source_bytes
            .checked_add(std::mem::size_of_val(packed.splats()))
            .and_then(|bytes| bytes.checked_add(std::mem::size_of_val(indices)))
        else {
            return false;
        };
        source_bytes = next_bytes;
    }

    let Some(table) = shared_table else {
        return false;
    };
    source_bytes as u64 <= binding_limit && table.resident_bytes() as u64 <= binding_limit
}

fn page_active_splat_count(
    point_offset: u64,
    point_count: u32,
    total_splats: u64,
    active_capacity: u32,
) -> u32 {
    if total_splats == 0 || active_capacity == 0 {
        return 0;
    }
    if u64::from(active_capacity) >= total_splats {
        return point_count;
    }
    let capacity = u128::from(active_capacity);
    let total = u128::from(total_splats);
    let start = u128::from(point_offset) * capacity / total;
    let end = u128::from(point_offset + u64::from(point_count)) * capacity / total;
    u32::try_from(end - start).expect("Gaussian page active count exceeds u32")
}

fn reference_interval_active_splat_count(
    reference_offset: u64,
    reference_count: u64,
    total_reference_splats: u64,
    active_capacity: u32,
) -> u64 {
    if total_reference_splats == 0 || active_capacity == 0 || reference_count == 0 {
        return 0;
    }
    if u64::from(active_capacity) >= total_reference_splats {
        return reference_count;
    }
    let capacity = u128::from(active_capacity);
    let total = u128::from(total_reference_splats);
    let start = u128::from(reference_offset) * capacity / total;
    let end = u128::from(
        reference_offset
            .checked_add(reference_count)
            .expect("Gaussian reference interval overflowed u64"),
    ) * capacity
        / total;
    u64::try_from(end - start).expect("Gaussian reference quota exceeds u64")
}

fn page_workset_splat_counts(
    strategy: GaussianBudgetStrategy,
    reference_offset: u64,
    reference_count: u64,
    reference_source_offset: u64,
    reference_source_count: u64,
    candidate_offset: u64,
    point_count: u32,
    reference_splats: u64,
    candidate_splats: u64,
    hard_capacity: u32,
) -> (u32, u32) {
    let group_quota = reference_interval_active_splat_count(
        reference_offset,
        reference_count,
        reference_splats,
        hard_capacity,
    );
    let source_quota = group_quota.min(reference_source_count);
    let preserved = page_active_splat_count(
        reference_source_offset,
        point_count,
        reference_source_count,
        u32::try_from(source_quota).expect("Gaussian reference source quota exceeds u32"),
    );
    let selected = match strategy {
        GaussianBudgetStrategy::PreserveReferenceDensity => preserved,
        GaussianBudgetStrategy::FillVisible => page_active_splat_count(
            candidate_offset,
            point_count,
            candidate_splats,
            hard_capacity,
        ),
    };
    (preserved, selected)
}

const fn workset_hard_capacity(device_capacity: u64, scene_splat_budget: u64) -> u64 {
    if scene_splat_budget == 0 {
        device_capacity
    } else if scene_splat_budget < device_capacity {
        scene_splat_budget
    } else {
        device_capacity
    }
}

const fn gcd_u32(mut left: u32, mut right: u32) -> u32 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

fn nested_sampling_stride(page_count: u32) -> u32 {
    if page_count <= 1 {
        return 1;
    }

    // Start near the golden-ratio conjugate of the Page population. Walking
    // to the next coprime value produces one deterministic permutation of the
    // complete Page; every smaller workset is then a strict prefix of it.
    let mut stride = u32::try_from(u64::from(page_count) * 40_503 / 65_536)
        .expect("Gaussian nested sampling stride exceeds u32")
        .clamp(1, page_count - 1);
    while gcd_u32(stride, page_count) != 1 {
        stride += 1;
        if stride == page_count {
            stride = 1;
        }
    }
    stride
}

#[cfg(test)]
fn nested_selected_source_index(ordinal: u32, page_count: u32) -> u32 {
    assert!(ordinal < page_count);
    ordinal * nested_sampling_stride(page_count) % page_count
}

#[cfg(all(test, feature = "3dgs-sog"))]
fn compact_selected_source_index(ordinal: u32, page_count: u32, selected_count: u32) -> u32 {
    assert!(selected_count > 0 && selected_count <= page_count);
    if selected_count == page_count {
        ordinal
    } else {
        ((ordinal + 1) * page_count - 1) / selected_count
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment > 0);
    value.div_ceil(alignment) * alignment
}

fn pack_page_dispatch_settings<I>(dispatches: I, stride: u64) -> Vec<u8>
where
    I: ExactSizeIterator<Item = (u32, u32, u32, u32)>,
{
    let packed_size = stride
        .checked_mul(dispatches.len() as u64)
        .and_then(|size| usize::try_from(size).ok())
        .expect("Gaussian page dispatch settings exceed host capacity");
    let mut packed = vec![0u8; packed_size];
    for (index, (source_start, source_count, selected_count, sampling_stride)) in
        dispatches.enumerate()
    {
        let offset = usize::try_from(stride)
            .expect("Gaussian page dispatch stride exceeds host capacity")
            .checked_mul(index)
            .expect("Gaussian page dispatch offset overflowed usize");
        let settings = GpuPageDispatch {
            source_start,
            source_count,
            selected_count,
            sampling_stride,
        };
        packed[offset..offset + std::mem::size_of::<GpuPageDispatch>()]
            .copy_from_slice(bytemuck::bytes_of(&settings));
    }
    packed
}

/// Builds a bounded page-local appearance table for an indexed packed page.
///
/// This is used when the shared CPU table cannot fit one device storage-buffer
/// binding. Records referenced more than once in the page remain deduplicated.
fn localize_packed_sh_table(page: &GaussianPackedV1Page) -> (Vec<u32>, Vec<u32>) {
    let indices = page
        .sh_indices()
        .expect("only indexed packed pages require SH table localization");
    let stride = page.sh_table().words_per_record() as usize;
    let source_words = page.sh_table().words();
    let mut remap = FxHashMap::default();
    let mut local_words = Vec::new();
    let mut local_indices = Vec::with_capacity(indices.len());

    for &source_index in indices {
        let local_index = if let Some(&local_index) = remap.get(&source_index) {
            local_index
        } else {
            let local_index = u32::try_from(remap.len())
                .expect("Gaussian page-local SH record count exceeds u32");
            let start = source_index as usize * stride;
            local_words.extend_from_slice(&source_words[start..start + stride]);
            remap.insert(source_index, local_index);
            local_index
        };
        local_indices.push(local_index);
    }

    (local_words, local_indices)
}

#[derive(Clone, Copy)]
struct GaussianSortPipelines {
    radix_passes: [GaussianRadixPassPipelines; SORT_PASSES],
    prefix_scan: [ComputePipelineId; SORT_MAX_SCAN_LEVELS],
    prefix_add: [ComputePipelineId; SORT_MAX_SCAN_LEVELS - 1],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
enum GaussianPresentationKind {
    #[default]
    None = 0,
    RadialReveal = 1,
    GridReveal = 2,
}

impl GaussianPresentationKind {
    const ALL: [Self; 3] = [Self::None, Self::RadialReveal, Self::GridReveal];

    const fn index(self) -> usize {
        self as usize
    }
}

fn record_gaussian_preprocess_pipeline_demand(
    sh_degree: u32,
    source_kind: GaussianSourceKind,
    presentation_kind: GaussianPresentationKind,
    radial_reveal_demand: &mut [bool; 2],
    grid_reveal_demand: &mut [bool; 2],
    degree_four_demand: &mut [bool; 3],
) {
    if sh_degree == 4 {
        debug_assert_eq!(source_kind, GaussianSourceKind::MythPackedV1);
        degree_four_demand[presentation_kind.index()] = true;
        return;
    }
    match presentation_kind {
        GaussianPresentationKind::None => {}
        GaussianPresentationKind::RadialReveal => {
            radial_reveal_demand[source_kind.index()] = true;
        }
        GaussianPresentationKind::GridReveal => {
            grid_reveal_demand[source_kind.index()] = true;
        }
    }
}

const GAUSSIAN_RADIAL_FLAG_DELAYED_DUAL_WAVE: u32 = 1 << 0;
const GAUSSIAN_RADIAL_FLAG_SPHERICAL_DOTS: u32 = 1 << 1;
const GAUSSIAN_RADIAL_FLAG_CLAMP_DOTS_TO_SOURCE: u32 = 1 << 2;
const GAUSSIAN_RADIAL_FLAG_ADDITIVE_TINT: u32 = 1 << 3;
const GAUSSIAN_RADIAL_FLAG_RESTORE_ACTIVE: u32 = 1 << 4;

#[derive(Clone, Copy, Debug, PartialEq)]
struct GaussianRadialRevealPlan {
    /// The public API is expressed in canonical Gaussian render-local space.
    /// Signed source-basis permutations are inverted once on the CPU so the
    /// preprocess shader can apply the effect directly to decoded positions.
    center_source: Vec3,
    up_source: Vec3,
    dot_radius: f32,
    end_radius: f32,
    restore_radius: f32,
    band_width: f32,
    shape_band_width: f32,
    dot_keep_fraction: f32,
    lift_height: f32,
    dot_parameter: f32,
    oscillation: f32,
    effect_phase: f32,
    dot_tint_linear: Vec3,
    dot_tint_strength: f32,
    lift_tint_linear: Vec3,
    lift_tint_strength: f32,
    flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct GaussianGridRevealPlan {
    /// The public API is expressed in canonical Gaussian render-local space.
    /// The signed source-basis transform is inverted once on the CPU so the
    /// preprocess shader can animate decoded source positions directly.
    center_source: Vec3,
    effect_time: f32,
    progress: f32,
    block_count: u32,
    block_size: f32,
    delay: f32,
    duration: f32,
    dot_size: f32,
    move_tint_linear: Vec3,
    move_tint_intensity: f32,
    land_tint_linear: Vec3,
    land_duration: f32,
    end_radius: f32,
    swept_radius: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum GaussianPresentationPlan {
    #[default]
    None,
    RadialReveal(GaussianRadialRevealPlan),
    GridReveal(GaussianGridRevealPlan),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum GaussianStreamingPresentationBounds {
    #[default]
    Baseline,
    WorldExpansion(Vec3),
    GridSweep {
        center_source: Vec3,
        swept_radius_source: f32,
    },
}

#[cfg(feature = "3dgs-sog")]
impl GaussianStreamingPresentationBounds {
    fn signature(self) -> [u32; 6] {
        match self {
            Self::Baseline => [0; 6],
            Self::WorldExpansion(expansion) => [
                1,
                expansion.x.to_bits(),
                expansion.y.to_bits(),
                expansion.z.to_bits(),
                0,
                0,
            ],
            Self::GridSweep {
                center_source,
                swept_radius_source,
            } => [
                2,
                center_source.x.to_bits(),
                center_source.y.to_bits(),
                center_source.z.to_bits(),
                swept_radius_source.to_bits(),
                0,
            ],
        }
    }
}

impl GaussianPresentationPlan {
    const fn kind(self) -> GaussianPresentationKind {
        match self {
            Self::None => GaussianPresentationKind::None,
            Self::RadialReveal(_) => GaussianPresentationKind::RadialReveal,
            Self::GridReveal(_) => GaussianPresentationKind::GridReveal,
        }
    }
}

#[derive(Clone, Copy)]
struct GaussianPreprocessPipelines {
    baseline: [ComputePipelineId; 2],
    radial_reveal: [Option<ComputePipelineId>; 2],
    grid_reveal: [Option<ComputePipelineId>; 2],
    degree_four: [Option<ComputePipelineId>; 3],
}

impl GaussianPreprocessPipelines {
    fn select(
        self,
        source_kind: GaussianSourceKind,
        presentation_kind: GaussianPresentationKind,
        sh_degree: u32,
    ) -> ComputePipelineId {
        if sh_degree == 4 {
            assert_eq!(
                source_kind,
                GaussianSourceKind::MythPackedV1,
                "degree-four Gaussians require the exact MythPacked preprocess path"
            );
            return self.degree_four[presentation_kind.index()]
                .expect("GS degree-four preprocess pipeline was not prepared");
        }
        let index = source_kind.index();
        match presentation_kind {
            GaussianPresentationKind::None => self.baseline[index],
            GaussianPresentationKind::RadialReveal => self.radial_reveal[index]
                .expect("GS radial-reveal preprocess pipeline was not prepared"),
            GaussianPresentationKind::GridReveal => self.grid_reveal[index]
                .expect("GS grid-reveal preprocess pipeline was not prepared"),
        }
    }
}

#[derive(Clone, Copy)]
struct GaussianInstancePlan {
    workset_index: u32,
    asset_index: u32,
    node_handle: NodeHandle,
    handle: GaussianAssetHandle,
    pick_token: u32,
    num_points: u32,
    active_capacity: u32,
    page_plan_start: u32,
    page_plan_count: u32,
    sh_degree: u32,
    mip_splatting: bool,
    kernel_size: f32,
    scene_extent: f32,
    appearance_encoding_flag: u32,
    compositing_domain_flag: u32,
    presentation: GaussianPresentationPlan,
    lod_constraint: GaussianLodConstraint,
    source_to_world: [f32; 16],
    node_model_signature: [u32; 16],
}

/// One camera-dependent projected-splat domain.
///
/// Source pages from every referenced instance append into the same buffers;
/// consequently `active_capacity` is a view-workset cap, not a per-instance
/// allowance. The workset remains RDG-transient because its splats contain
/// screen-space projection and camera-dependent SH colour.
#[derive(Clone, Copy)]
struct GaussianViewWorksetPlan {
    reference_count: u64,
    candidate_count: u64,
    device_capacity: u32,
    preserve_capacity: u32,
    active_capacity: u32,
    instance_plan_start: u32,
    instance_plan_count: u32,
    sort_layout: SortBufferLayout,
}

#[derive(Clone, Copy)]
struct GaussianPageDispatchPlan {
    /// Keep the complete visible MGS active closure even at zero draw quota.
    /// This frame-local marker does not retain off-screen representations.
    retain_active_closure: bool,
    instance_plan_index: u32,
    asset_index: u32,
    /// Frame-owner lookup. This is deliberately distinct from residency key.
    frame_page_index: u32,
    /// Dense MGS physical-page ID. Static and Streamed SOG plans leave this at
    /// zero and use their existing frame-owner lookup.
    mgs_page_index: u32,
    #[cfg(feature = "3dgs-sog")]
    /// Index into the frame's exact streamed payload snapshot. Static pages do
    /// not consult this field.
    stream_payload_index: u32,
    source_page_key: GaussianSourcePageKey,
    batched: bool,
    source_kind: GaussianSourceKind,
    /// Full physical page size used to validate/reuse its resident GPU buffer.
    point_count: u32,
    /// Page-local interval consumed by this dispatch. A zero count is a pure
    /// residency prefetch and is never executed.
    source_start: u32,
    source_count: u32,
    /// Candidate offset in the owning instance's stable logical order.
    ///
    /// Upload-priority ordering may differ from source ordering, so global
    /// budget distribution cannot derive this value from page-plan position.
    selection_offset: u64,
    /// Stable offset in the post-LOD domain before Region visibility.
    reference_offset: u64,
    /// Size of the logical quota group containing this dispatch.
    ///
    /// Static and SSOG dispatches use one Page as the group. MGS dispatches
    /// use the camera-budgeted desired Region population, which is independent
    /// of the transient active/target Representation used for presentation.
    reference_count: u64,
    /// Offset of this Page interval in the active source selected for the
    /// quota group. For MGS this is the active Representation-local prefix.
    reference_source_offset: u64,
    /// Population of the active source selected for the quota group.
    reference_source_count: u64,
    /// Zero retains the legacy evenly spaced selector. MGS active tiers use a
    /// coprime affine permutation so selection changes are nested prefixes.
    sampling_stride: u32,
    selected_count: u32,
    /// Index into the submission-transactional streaming Region telemetry.
    /// Non-streamed pages and explicit residency-only touches use `u32::MAX`.
    streaming_region_index: u32,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StreamedGaussianInstanceKey {
    scene_id: u32,
    camera_id: u128,
    node_handle: NodeHandle,
    handle: GaussianAssetHandle,
    source_identity: u64,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StreamedLeafState {
    active: Option<StreamedSogRangeId>,
    target: Option<StreamedSogRangeId>,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Default)]
struct StreamedGaussianInstanceState {
    leaves: Vec<StreamedLeafState>,
    last_seen_epoch: u64,
    evaluation: Option<StreamedEvaluationCache>,
    physical_plan: Option<CachedStreamedPhysicalPlan>,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug)]
struct CachedStreamedLeafSelection {
    visible: bool,
    desired: Option<StreamedSogRangeId>,
    world_distance: f32,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Debug)]
struct StreamedEvaluationCache {
    frame_epoch: u64,
    asset_version: u32,
    model_signature: [u32; 16],
    lod_constraint: GaussianLodConstraint,
    presentation_bounds_signature: [u32; 6],
    camera_position: Vec3,
    camera_forward: Vec3,
    camera_up: Vec3,
    tan_half_vertical_fov: f32,
    tan_half_horizontal_fov: f32,
    viewport: UVec2,
    kernel_size_bits: u32,
    policy: GaussianStreamingPolicy,
    leaves: Vec<CachedStreamedLeafSelection>,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Debug, PartialEq, Eq)]
struct CachedStreamedPhysicalPlanKey {
    evaluation_frame_epoch: u64,
    source_identity: u64,
    cache_revision: u64,
    resident_page_keys: Arc<[GaussianSourcePageKey]>,
    committed_plan_revision: u64,
    committed_state_live: bool,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone)]
struct CachedStreamedPhysicalPlan {
    key: CachedStreamedPhysicalPlanKey,
    regions: Arc<[GaussianStreamedRegionSubmission]>,
    pages: Arc<[StreamedPagePlan]>,
    chunk_demands: Arc<[StreamedSogChunkDemand]>,
    num_points: u32,
}

#[cfg(feature = "3dgs-sog")]
fn intern_cached_streamed_regions(
    previous: Option<&CachedStreamedPhysicalPlan>,
    rebuilt: Vec<GaussianStreamedRegionSubmission>,
) -> Arc<[GaussianStreamedRegionSubmission]> {
    if let Some(previous) =
        previous.filter(|previous| previous.regions.as_ref() == rebuilt.as_slice())
    {
        Arc::clone(&previous.regions)
    } else {
        rebuilt.into()
    }
}

#[cfg(feature = "3dgs-sog")]
fn cached_streamed_physical_plan_matches(
    cached: &CachedStreamedPhysicalPlan,
    evaluation_frame_epoch: u64,
    source_identity: u64,
    cache_revision: u64,
    resident_page_keys: &[GaussianSourcePageKey],
    committed_plan_revision: u64,
    committed_state_live: bool,
) -> bool {
    cached.key.evaluation_frame_epoch == evaluation_frame_epoch
        && cached.key.source_identity == source_identity
        && cached.key.cache_revision == cache_revision
        && cached.key.committed_plan_revision == committed_plan_revision
        && cached.key.committed_state_live == committed_state_live
        && cached.key.resident_page_keys.as_ref() == resident_page_keys
}

#[cfg(feature = "3dgs-sog")]
fn cached_streamed_region_replay(
    cached: &CachedStreamedPhysicalPlan,
    source_index: u32,
    evidence_base: u32,
    streamed_instance_index: u32,
    instance_key: StreamedGaussianInstanceKey,
    lod_constraint: GaussianLodConstraint,
    snapshot: Option<StreamedSogSnapshot>,
) -> GaussianStreamingRegionReplay {
    let region_count = u32::try_from(cached.regions.len())
        .expect("cached SSOG presentation Region count exceeds u32");
    let _ = evidence_base
        .checked_add(region_count)
        .expect("cached SSOG evidence range exceeds u32");
    GaussianStreamingRegionReplay {
        source_index,
        evidence_base,
        streamed_instance_index,
        instance_key,
        committed_plan_revision: cached.key.committed_plan_revision,
        committed_state_live: cached.key.committed_state_live,
        cache_revision: cached.key.cache_revision,
        resident_page_keys: Arc::clone(&cached.key.resident_page_keys),
        lod_constraint,
        lod_levels: snapshot
            .as_ref()
            .map_or(0, |snapshot| snapshot.manifest().lod_levels()),
        snapshot,
        regions: Arc::clone(&cached.regions),
    }
}

#[cfg(feature = "3dgs-sog")]
#[derive(Debug, Default)]
struct StreamedSceneEvaluationState {
    instance_keys: FxHashSet<StreamedGaussianInstanceKey>,
    static_splat_count: u64,
    environment_splat_count: u64,
    last_seen_epoch: u64,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug)]
struct StreamedBudgetScaleState {
    scale: f32,
    last_seen_epoch: u64,
}

#[cfg(feature = "3dgs-sog")]
impl Default for StreamedBudgetScaleState {
    fn default() -> Self {
        Self {
            scale: 1.0,
            last_seen_epoch: 0,
        }
    }
}

#[cfg(feature = "3dgs-sog")]
struct PendingStreamedInstance {
    key: StreamedGaussianInstanceKey,
    asset_index: u32,
    model_matrix: Mat4,
    source_to_world: Mat4,
    presentation: GaussianPresentationPlan,
    presentation_bounds: GaussianStreamingPresentationBounds,
    lod_constraint: GaussianLodConstraint,
    view: GaussianStreamingView,
    viewport: UVec2,
    kernel_size: f32,
    distance_sq: f32,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy)]
struct StreamedPageSegment {
    payload_index: u32,
    page_index: u32,
    source_page_key: GaussianSourcePageKey,
    point_count: u32,
    source_start: u32,
    source_count: u32,
    source_kind: GaussianSourceKind,
    streaming_region_index: u32,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StreamedRegionEvidenceSpan {
    region_index: u32,
    source_start: u32,
    source_count: u32,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone)]
struct StreamedPagePlan {
    payload_index: u32,
    page_index: u32,
    source_page_key: GaussianSourcePageKey,
    point_count: u32,
    source_start: u32,
    source_count: u32,
    source_kind: GaussianSourceKind,
    evidence_spans: Arc<[StreamedRegionEvidenceSpan]>,
}

#[cfg(feature = "3dgs-sog")]
struct StreamedPagePlanBuilder {
    payload_index: u32,
    page_index: u32,
    source_page_key: GaussianSourcePageKey,
    point_count: u32,
    source_start: u32,
    source_count: u32,
    source_kind: GaussianSourceKind,
    evidence_spans: Vec<StreamedRegionEvidenceSpan>,
}

struct OrderedGaussianPlan {
    plan: GaussianInstancePlan,
    /// Post-LOD desired population before source-level visibility rejection.
    reference_count: u64,
    /// View-global reference-domain prefix assigned by stable instance identity.
    reference_offset: u64,
    distance_sq: f32,
    #[cfg(feature = "3dgs-sog")]
    streamed_pages: Option<Arc<[StreamedPagePlan]>>,
    #[cfg(feature = "3dgs-sog")]
    streamed_evidence_base: u32,
    mgs_pages: Option<Vec<MythStreamedPagePlan>>,
}

#[derive(Clone, Copy)]
struct MythStreamedPagePlan {
    page_index: u32,
    source_page_key: GaussianSourcePageKey,
    point_count: u32,
    source_start: u32,
    source_count: u32,
    source_kind: GaussianSourceKind,
    /// Stable instance-local Region offset before visibility rejection.
    reference_offset: u64,
    /// Desired Region population, independent of active/target tier.
    reference_count: u64,
    /// Active Representation-local prefix for this physical interval.
    representation_offset: u64,
    /// Active Representation population used to distribute the Region quota.
    representation_count: u64,
    /// Submission telemetry owner. Residency-only target touches use
    /// `u32::MAX` because they never establish draw evidence.
    streaming_region_index: u32,
}

fn stable_reference_instance_offsets(instances: &[(NodeHandle, u64)]) -> Vec<u64> {
    let mut stable_order = (0..instances.len()).collect::<Vec<_>>();
    stable_order.sort_unstable_by_key(|index| instances[*index].0);
    let mut offsets = vec![0_u64; instances.len()];
    let mut reference_offset = 0_u64;
    for index in stable_order {
        offsets[index] = reference_offset;
        reference_offset = reference_offset
            .checked_add(instances[index].1)
            .expect("Gaussian stable reference instance prefix overflowed u64");
    }
    offsets
}

fn assign_stable_reference_instance_offsets(plans: &mut [OrderedGaussianPlan]) {
    let instances = plans
        .iter()
        .map(|plan| (plan.plan.node_handle, plan.reference_count))
        .collect::<Vec<_>>();
    for (plan, offset) in plans
        .iter_mut()
        .zip(stable_reference_instance_offsets(&instances))
    {
        plan.reference_offset = offset;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MythStreamedGaussianInstanceKey {
    scene_id: u32,
    camera_id: u128,
    node_handle: NodeHandle,
    handle: GaussianAssetHandle,
    source_identity: u64,
}

#[derive(Clone)]
struct MythStreamedLogicalRepresentation {
    generation: u64,
    representation: GaussianRepresentationId,
    demand: MythGaussianStreamRepresentationDemand,
}

#[derive(Clone, Default)]
struct MythStreamedLogicalRegionState {
    active: Option<MythStreamedLogicalRepresentation>,
    target: Option<MythStreamedLogicalRepresentation>,
    /// Last pre-budget camera+hysteresis choice for this view/instance Region.
    /// This is planner history only; it neither owns a demand lease nor implies
    /// that the Representation was selected by the scene budget or presented.
    last_temporal_desired: Option<GaussianRepresentationId>,
    /// Extract/planner-owned epoch of the latest visible active or planned
    /// Representation. Unlike presentation evidence, this also covers a cold
    /// target that is still decoding or uploading.
    last_visible_epoch: Option<u64>,
    /// Queue-submission-owned presentation lifecycle. Keeping this beside the
    /// source-local dense Region state avoids a per-Region timeline hash in
    /// the steady MGS commit path.
    first_draw_submitted_frame: Option<u64>,
    last_presented_epoch: Option<u64>,
}

fn myth_stream_visibility_grace_retains(
    has_active_or_target: bool,
    last_visible_epoch: Option<u64>,
    frame_epoch: u64,
    visibility_grace_frames: u64,
) -> bool {
    visibility_grace_frames != 0
        && has_active_or_target
        && last_visible_epoch.is_some_and(|last_visible| {
            frame_epoch.saturating_sub(last_visible) <= visibility_grace_frames
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MythStreamHysteresisIdentity {
    lod_constraint: GaussianLodConstraint,
    target_error_pixels: u32,
    fallback_lod_base_distance: u32,
    fallback_lod_multiplier: u32,
    behind_penalty: u32,
    projected_error_hysteresis_ratio: u32,
    scene_splat_budget: u64,
}

impl MythStreamHysteresisIdentity {
    fn new(lod_constraint: GaussianLodConstraint, policy: GaussianLodPolicy) -> Self {
        Self {
            lod_constraint,
            target_error_pixels: policy.target_error_pixels.to_bits(),
            fallback_lod_base_distance: policy.fallback_lod_base_distance.to_bits(),
            fallback_lod_multiplier: policy.fallback_lod_multiplier.to_bits(),
            behind_penalty: policy.behind_penalty.to_bits(),
            projected_error_hysteresis_ratio: policy.projected_error_hysteresis_ratio.to_bits(),
            scene_splat_budget: policy.scene_splat_budget,
        }
    }
}

struct MythStreamedGaussianInstanceState {
    incarnation: u64,
    regions: Vec<MythStreamedLogicalRegionState>,
    hysteresis_identity: MythStreamHysteresisIdentity,
    last_seen_epoch: u64,
}

#[derive(Default)]
struct MythStreamedLogicalState {
    generation_clock: u64,
    incarnation_clock: u64,
    instances: FxHashMap<MythStreamedGaussianInstanceKey, MythStreamedGaussianInstanceState>,
}

fn observe_myth_stream_instance(
    logical: &Arc<Mutex<MythStreamedLogicalState>>,
    key: MythStreamedGaussianInstanceKey,
    region_count: usize,
    frame_epoch: u64,
    hysteresis_identity: MythStreamHysteresisIdentity,
) -> (
    u64,
    Vec<Option<GaussianRepresentationId>>,
    Vec<Option<GaussianRepresentationId>>,
) {
    let mut logical = logical.lock();
    let reset = logical
        .instances
        .get(&key)
        .is_none_or(|instance| instance.regions.len() != region_count);
    let retired = if reset {
        logical.incarnation_clock = logical
            .incarnation_clock
            .checked_add(1)
            .expect("MGS logical instance incarnation clock exhausted");
        let incarnation = logical.incarnation_clock;
        logical.instances.insert(
            key,
            MythStreamedGaussianInstanceState {
                incarnation,
                regions: vec![MythStreamedLogicalRegionState::default(); region_count],
                hysteresis_identity,
                last_seen_epoch: frame_epoch,
            },
        )
    } else {
        None
    };
    let instance = logical
        .instances
        .get_mut(&key)
        .expect("observed MGS logical instance vanished");
    instance.last_seen_epoch = frame_epoch;
    if instance.hysteresis_identity != hysteresis_identity {
        // Selection policy/constraint changes must get one stateless plan.
        // Keep active/target leases intact so the normal transaction can move
        // from the currently presented tier without replaying cold bootstrap.
        for region in &mut instance.regions {
            region.last_temporal_desired = None;
        }
        instance.hysteresis_identity = hysteresis_identity;
    }
    let active = instance
        .regions
        .iter()
        .map(|region| region.active.as_ref().map(|active| active.representation))
        .collect();
    let last_temporal_desired = instance
        .regions
        .iter()
        .map(|region| region.last_temporal_desired)
        .collect();
    let incarnation = instance.incarnation;
    drop(logical);
    // Demand leases may re-enter Asset source/cache state on Drop. Never run
    // that path while the renderer's logical instance mutex is held.
    drop(retired);
    (incarnation, active, last_temporal_desired)
}

fn record_myth_stream_temporal_desired(
    logical: &Arc<Mutex<MythStreamedLogicalState>>,
    key: MythStreamedGaussianInstanceKey,
    incarnation: u64,
    hysteresis_identity: MythStreamHysteresisIdentity,
    desired: &[Option<GaussianRepresentationId>],
) -> bool {
    let mut logical = logical.lock();
    let Some(instance) = logical.instances.get_mut(&key) else {
        return false;
    };
    if instance.incarnation != incarnation
        || instance.hysteresis_identity != hysteresis_identity
        || instance.regions.len() != desired.len()
    {
        return false;
    }
    for (region, desired) in instance.regions.iter_mut().zip(desired) {
        region.last_temporal_desired = *desired;
    }
    true
}

#[derive(Clone, Copy)]
struct MythStreamTargetUpdate {
    region: GaussianRegionId,
    target: Option<GaussianRepresentationId>,
    clear_active: bool,
    visible_epoch: Option<u64>,
}

fn mgs_target_requires_request(
    active: Option<GaussianRepresentationId>,
    current: Option<(GaussianRepresentationId, bool)>,
    desired: Option<GaussianRepresentationId>,
) -> bool {
    desired.is_some()
        && active != desired
        && current.is_none_or(|(representation, retry_ready)| {
            Some(representation) != desired || retry_ready
        })
}

fn mgs_target_install_window_is_current(
    expected: Option<(u64, MythGaussianStreamDemandToken)>,
    current: Option<(u64, MythGaussianStreamDemandToken)>,
) -> bool {
    expected == current
}

fn update_myth_stream_targets(
    logical: &Arc<Mutex<MythStreamedLogicalState>>,
    assets: &AssetServer,
    key: MythStreamedGaussianInstanceKey,
    incarnation: u64,
    region_count: usize,
    updates: &[MythStreamTargetUpdate],
) -> (Vec<MythStreamedLogicalRegionState>, Vec<String>) {
    let mut requests = Vec::new();
    let mut errors = Vec::new();
    let mut retired = Vec::new();
    let no_requests_snapshot;
    {
        let mut logical = logical.lock();
        let Some(instance) = logical.instances.get_mut(&key) else {
            return (
                vec![MythStreamedLogicalRegionState::default(); region_count],
                vec!["MGS logical instance vanished before target planning".to_owned()],
            );
        };
        if instance.incarnation != incarnation || instance.regions.len() != region_count {
            return (
                vec![MythStreamedLogicalRegionState::default(); region_count],
                vec!["MGS logical instance changed during target planning".to_owned()],
            );
        }
        for update in updates {
            let region_index = update.region.index() as usize;
            let Some(region) = instance.regions.get_mut(region_index) else {
                errors.push(format!(
                    "MGS logical Region {} vanished before target planning",
                    update.region.index()
                ));
                continue;
            };
            if let Some(visible_epoch) = update.visible_epoch {
                region.last_visible_epoch = Some(visible_epoch);
            }
            if update.clear_active {
                retired.extend(region.active.take());
                retired.extend(region.target.take());
                continue;
            }
            if update.target.is_none()
                || region.active.as_ref().map(|active| active.representation) == update.target
            {
                retired.extend(region.target.take());
                continue;
            }
            if !mgs_target_requires_request(
                region.active.as_ref().map(|active| active.representation),
                region
                    .target
                    .as_ref()
                    .map(|target| (target.representation, target.demand.retry_ready())),
                update.target,
            ) {
                continue;
            }
            requests.push((
                region_index,
                update.target.expect("non-empty MGS target vanished"),
                region
                    .target
                    .as_ref()
                    .map(|target| (target.generation, target.demand.token())),
            ));
        }
        no_requests_snapshot = requests.is_empty().then(|| instance.regions.clone());
    }
    drop(retired);
    if let Some(snapshot) = no_requests_snapshot {
        return (snapshot, errors);
    }

    let mut demands = Vec::with_capacity(requests.len());
    for (region_index, representation, expected_target) in requests {
        match assets.request_myth_gaussian_stream_representation(key.handle, representation) {
            Ok(demand) => {
                demands.push((region_index, representation, expected_target, demand));
            }
            Err(error) => errors.push(format!(
                "MGS Region {region_index} demand was rejected: {error}"
            )),
        }
    }

    let mut logical = logical.lock();
    let mut generated_demands = Vec::with_capacity(demands.len());
    for (region_index, representation, expected_target, demand) in demands {
        logical.generation_clock = logical
            .generation_clock
            .checked_add(1)
            .expect("MGS logical target generation clock exhausted");
        generated_demands.push((
            region_index,
            representation,
            expected_target,
            logical.generation_clock,
            demand,
        ));
    }
    let Some(instance) = logical.instances.get_mut(&key) else {
        errors.push("MGS logical instance vanished while creating target demands".to_owned());
        let result = (
            vec![MythStreamedLogicalRegionState::default(); region_count],
            errors,
        );
        drop(logical);
        drop(generated_demands);
        return result;
    };
    if instance.incarnation != incarnation || instance.regions.len() != region_count {
        errors.push("MGS logical instance changed while creating target demands".to_owned());
        let result = (
            vec![MythStreamedLogicalRegionState::default(); region_count],
            errors,
        );
        drop(logical);
        drop(generated_demands);
        return result;
    }
    let mut retired = Vec::new();
    let mut rejected_demands = Vec::new();
    for (region_index, representation, expected_target, generation, demand) in generated_demands {
        let Some(region) = instance.regions.get_mut(region_index) else {
            errors.push(format!(
                "MGS logical Region {region_index} vanished while creating target demand"
            ));
            rejected_demands.push(demand);
            continue;
        };
        if region.active.as_ref().map(|active| active.representation) == Some(representation) {
            retired.extend(region.target.take());
            rejected_demands.push(demand);
            continue;
        }
        let current_target = region
            .target
            .as_ref()
            .map(|target| (target.generation, target.demand.token()));
        if mgs_target_install_window_is_current(expected_target, current_target) {
            let replacement = MythStreamedLogicalRepresentation {
                generation,
                representation,
                demand,
            };
            retired.extend(region.target.replace(replacement));
        } else {
            // Another planner/commit won the unlocked request window. Do not
            // overwrite it with a stale result.
            rejected_demands.push(demand);
        }
    }
    let regions = instance.regions.clone();
    drop(logical);
    drop(retired);
    drop(rejected_demands);
    (regions, errors)
}

struct PendingMythStreamedInstance {
    key: MythStreamedGaussianInstanceKey,
    asset_index: u32,
    node_handle: NodeHandle,
    model_matrix: Mat4,
    source_to_world: Mat4,
    presentation: GaussianPresentationPlan,
    presentation_bounds: GaussianStreamingPresentationBounds,
    lod_constraint: GaussianLodConstraint,
    view: MythGaussianStreamingView,
    distance_sq: f32,
}

struct EvaluatedMythStreamedInstance {
    pending: PendingMythStreamedInstance,
    snapshot: MythGaussianStreamSnapshot,
    resident_page_keys: Arc<[GaussianSourcePageKey]>,
    incarnation: u64,
    hysteresis_identity: MythStreamHysteresisIdentity,
    active: Vec<Option<GaussianRepresentationId>>,
    temporal_desired: Vec<Option<GaussianRepresentationId>>,
    desired: Vec<Option<GaussianRepresentationId>>,
    transition: Vec<Option<GaussianRepresentationId>>,
    reference_distances: Vec<f32>,
    reference_pixels_per_source_unit: Vec<f64>,
    active_visibility: Vec<bool>,
    planned_visibility: Vec<bool>,
    logical_regions: Vec<MythStreamedLogicalRegionState>,
}

/// Renderer-owned Region activation published only after the source demand is
/// still live and the complete target closure committed to GPU residency.
#[derive(Clone, Debug)]
pub(crate) struct MgsTargetCommit {
    key: MythStreamedGaussianInstanceKey,
    incarnation: u64,
    region: GaussianRegionId,
    generation: u64,
    token: MythGaussianStreamDemandToken,
    page_keys: Arc<[GaussianSourcePageKey]>,
}

impl MgsTargetCommit {
    #[must_use]
    pub(crate) const fn token(&self) -> MythGaussianStreamDemandToken {
        self.token
    }
}

#[derive(Default)]
struct GaussianPresentationAttemptEvidence {
    /// SSOG Page-owned dispatch attribution computed after workset sampling.
    /// This is immutable by the time the graph sees the submission.
    precomputed_selected_splats: Arc<[u64]>,
    execution_region_count: usize,
    /// Execution-confirmed evidence for paths whose dispatches retain one
    /// logical Region owner (currently MGS). SSOG dispatches use `u32::MAX`
    /// and therefore never acquire this lock in the dispatch loop.
    submitted_selected_splats: Mutex<Vec<u64>>,
}

impl GaussianPresentationAttemptEvidence {
    fn with_region_count(region_count: usize) -> Self {
        Self {
            precomputed_selected_splats: Arc::default(),
            execution_region_count: region_count,
            submitted_selected_splats: Mutex::new(vec![0; region_count]),
        }
    }

    #[cfg(feature = "3dgs-sog")]
    fn with_precomputed_selected_splats(
        selected_splats: Vec<u64>,
        execution_region_count: usize,
    ) -> Self {
        debug_assert!(execution_region_count <= selected_splats.len());
        Self {
            precomputed_selected_splats: selected_splats.into(),
            execution_region_count,
            submitted_selected_splats: Mutex::new(vec![0; execution_region_count]),
        }
    }

    fn record_draw(evidence: &mut [u64], region_index: u32, selected_splats: u32) {
        if region_index == u32::MAX || selected_splats == 0 {
            return;
        }
        let Some(total) = evidence.get_mut(region_index as usize) else {
            debug_assert!(
                false,
                "Gaussian presentation evidence index escaped its frame"
            );
            return;
        };
        *total = total.saturating_add(u64::from(selected_splats));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GaussianPresentationTimelineKey {
    scene_id: u32,
    camera_id: u128,
    node_handle: NodeHandle,
    handle: GaussianAssetHandle,
    source_identity: u64,
    incarnation: u64,
    region: GaussianStreamingRegionKey,
}

#[derive(Clone, Copy, Debug)]
struct GaussianPresentationTimelineState {
    first_draw_submitted_frame: u64,
    last_seen_frame: u64,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug, Default)]
struct GaussianCommittedStreamedRegionState {
    target: Option<GaussianStreamingRepresentationKey>,
    gpu_resident: bool,
    first_draw_submitted_frame: Option<u64>,
    last_seen_frame: u64,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Debug, Default)]
struct GaussianCommittedStreamedInstanceState {
    regions: Vec<GaussianCommittedStreamedRegionState>,
    last_seen_frame: u64,
    plan_revision: u64,
    replay_freshness: Option<GaussianCommittedStreamedReplayFreshness>,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Debug)]
struct GaussianCommittedStreamedReplayFreshness {
    regions: Arc<[GaussianStreamedRegionSubmission]>,
    last_seen_frame: u64,
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianStreamedInstanceSubmission {
    key: StreamedGaussianInstanceKey,
    region_count: u32,
}

/// Compact frame-owned SSOG Region plan. Source/instance/timeline identity is
/// carried once by [`GaussianStreamingRegionReplay`], while immutable Page
/// closures remain in its exact [`StreamedSogSnapshot`]. This deliberately
/// avoids cloning several `Arc<[GaussianSourcePageKey]>` values per leaf.
#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianStreamedRegionSubmission {
    streamed_region_index: u32,
    authored_representation_count: u32,
    active: Option<StreamedSogPayloadId>,
    desired: Option<StreamedSogPayloadId>,
    transition_target: Option<StreamedSogPayloadId>,
    recovering: bool,
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "CPU readiness, page-key aliasing, and recovery are independent snapshot facts"
)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct GaussianStreamingRegionSubmission {
    source_index: u32,
    timeline_key: GaussianPresentationTimelineKey,
    lod_constraint: GaussianLodConstraint,
    authored_representation_count: u32,
    active: Option<GaussianStreamingRepresentationKey>,
    desired: Option<GaussianStreamingRepresentationKey>,
    transition_target: Option<GaussianStreamingRepresentationKey>,
    transition_cpu_ready: bool,
    transition_page_keys: Arc<[GaussianSourcePageKey]>,
    desired_cpu_ready: bool,
    desired_uses_active_page_keys: bool,
    active_page_keys: Arc<[GaussianSourcePageKey]>,
    desired_page_keys: Arc<[GaussianSourcePageKey]>,
    recovering: bool,
    evidence_index: u32,
    #[cfg(feature = "3dgs-sog")]
    streamed_instance_index: u32,
    #[cfg(feature = "3dgs-sog")]
    streamed_region_index: u32,
}

#[derive(Clone, Copy)]
enum GaussianStreamingRegionViewSubmission<'a> {
    Direct(&'a GaussianStreamingRegionSubmission),
    #[cfg(feature = "3dgs-sog")]
    Streamed {
        region: &'a GaussianStreamedRegionSubmission,
        replay: &'a GaussianStreamingRegionReplay,
    },
}

#[derive(Clone, Copy)]
struct GaussianStreamingRegionView<'a> {
    submission: GaussianStreamingRegionViewSubmission<'a>,
    source_index: u32,
    evidence_index: u32,
    #[cfg(feature = "3dgs-sog")]
    streamed_instance_index: u32,
}

impl<'a> GaussianStreamingRegionView<'a> {
    fn direct(submission: &'a GaussianStreamingRegionSubmission) -> Self {
        Self {
            submission: GaussianStreamingRegionViewSubmission::Direct(submission),
            source_index: submission.source_index,
            evidence_index: submission.evidence_index,
            #[cfg(feature = "3dgs-sog")]
            streamed_instance_index: submission.streamed_instance_index,
        }
    }

    fn timeline_key(self) -> GaussianPresentationTimelineKey {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => submission.timeline_key,
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => {
                GaussianPresentationTimelineKey {
                    scene_id: replay.instance_key.scene_id,
                    camera_id: replay.instance_key.camera_id,
                    node_handle: replay.instance_key.node_handle,
                    handle: replay.instance_key.handle,
                    source_identity: replay.instance_key.source_identity,
                    incarnation: 0,
                    region: if region.streamed_region_index == 0 {
                        GaussianStreamingRegionKey::Environment
                    } else {
                        GaussianStreamingRegionKey::Spatial(region.streamed_region_index - 1)
                    },
                }
            }
        }
    }

    fn lod_constraint(self) -> GaussianLodConstraint {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => submission.lod_constraint,
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { replay, .. } => replay.lod_constraint,
        }
    }

    fn authored_representation_count(self) -> u32 {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => {
                submission.authored_representation_count
            }
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, .. } => {
                region.authored_representation_count
            }
        }
    }

    fn active(self) -> Option<GaussianStreamingRepresentationKey> {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => submission.active,
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => region
                .active
                .map(|payload| streamed_payload_representation_key(replay.lod_levels, payload)),
        }
    }

    fn desired(self) -> Option<GaussianStreamingRepresentationKey> {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => submission.desired,
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => region
                .desired
                .map(|payload| streamed_payload_representation_key(replay.lod_levels, payload)),
        }
    }

    fn transition_target(self) -> Option<GaussianStreamingRepresentationKey> {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => {
                submission.transition_target
            }
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => region
                .transition_target
                .map(|payload| streamed_payload_representation_key(replay.lod_levels, payload)),
        }
    }

    fn transition_page_keys(self) -> Option<&'a [GaussianSourcePageKey]> {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => submission
                .transition_cpu_ready
                .then_some(&submission.transition_page_keys),
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => region
                .transition_target
                .and_then(|payload| streamed_replay_payload_page_keys(replay, payload)),
        }
    }

    fn transition_cpu_ready(self) -> bool {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => {
                submission.transition_cpu_ready
            }
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => {
                region.transition_target.is_some_and(|payload| {
                    streamed_replay_payload_page_keys(replay, payload).is_some()
                })
            }
        }
    }

    fn desired_page_keys(self) -> Option<&'a [GaussianSourcePageKey]> {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => {
                if !submission.desired_cpu_ready {
                    None
                } else if submission.desired_uses_active_page_keys {
                    Some(&submission.active_page_keys)
                } else {
                    Some(&submission.desired_page_keys)
                }
            }
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => region
                .desired
                .and_then(|payload| streamed_replay_payload_page_keys(replay, payload)),
        }
    }

    fn desired_cpu_ready(self) -> bool {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => {
                submission.desired_cpu_ready
            }
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => {
                region.desired.is_some_and(|payload| {
                    streamed_replay_payload_page_keys(replay, payload).is_some()
                })
            }
        }
    }

    fn active_page_keys(self) -> Option<&'a [GaussianSourcePageKey]> {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => submission
                .active
                .is_some()
                .then_some(&submission.active_page_keys),
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, replay } => region
                .active
                .and_then(|payload| streamed_replay_payload_page_keys(replay, payload)),
        }
    }

    fn recovering(self) -> bool {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => submission.recovering,
            #[cfg(feature = "3dgs-sog")]
            GaussianStreamingRegionViewSubmission::Streamed { region, .. } => region.recovering,
        }
    }

    #[cfg(feature = "3dgs-sog")]
    fn streamed_region_index(self) -> u32 {
        match self.submission {
            GaussianStreamingRegionViewSubmission::Direct(submission) => {
                submission.streamed_region_index
            }
            GaussianStreamingRegionViewSubmission::Streamed { region, .. } => {
                region.streamed_region_index
            }
        }
    }
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Debug)]
struct GaussianStreamingRegionReplay {
    source_index: u32,
    evidence_base: u32,
    streamed_instance_index: u32,
    instance_key: StreamedGaussianInstanceKey,
    committed_plan_revision: u64,
    committed_state_live: bool,
    cache_revision: u64,
    resident_page_keys: Arc<[GaussianSourcePageKey]>,
    lod_constraint: GaussianLodConstraint,
    /// Exact frame-owned CPU payload snapshot used only through the successful
    /// queue commit. Committed replay fingerprints intentionally omit it so a
    /// public telemetry snapshot cannot pin decoded SSOG chunks.
    snapshot: Option<StreamedSogSnapshot>,
    /// Retained separately so tests and lazy public normalization do not need
    /// to keep the decoded payload snapshot alive.
    lod_levels: u32,
    regions: Arc<[GaussianStreamedRegionSubmission]>,
}

#[cfg(feature = "3dgs-sog")]
fn streamed_payload_representation_key(
    lod_levels: u32,
    payload: StreamedSogPayloadId,
) -> GaussianStreamingRepresentationKey {
    match payload {
        StreamedSogPayloadId::Environment => GaussianStreamingRepresentationKey::new(u32::MAX, 0),
        StreamedSogPayloadId::Range(range) => {
            let index = range
                .leaf()
                .index()
                .checked_mul(lod_levels)
                .and_then(|base| base.checked_add(range.lod_level()))
                .expect("Streamed SOG Representation identity exceeds u32");
            GaussianStreamingRepresentationKey::new(index, range.lod_level())
        }
    }
}

#[cfg(feature = "3dgs-sog")]
fn streamed_replay_payload_page_keys(
    replay: &GaussianStreamingRegionReplay,
    payload: StreamedSogPayloadId,
) -> Option<&[GaussianSourcePageKey]> {
    replay
        .snapshot
        .as_ref()
        .unwrap_or_else(|| {
            panic!("production SSOG presentation replay lost its frame-owned payload snapshot")
        })
        .payload(payload)
        .map(|payload| payload.page_keys().as_ref())
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Debug)]
struct GaussianCommittedStreamingRegionReplay {
    source_index: u32,
    evidence_base: u32,
    streamed_instance_index: u32,
    committed_plan_revision: u64,
    committed_state_live: bool,
    cache_revision: u64,
    resident_page_keys: Arc<[GaussianSourcePageKey]>,
    lod_constraint: GaussianLodConstraint,
    regions: Arc<[GaussianStreamedRegionSubmission]>,
}

#[cfg(feature = "3dgs-sog")]
impl From<&GaussianStreamingRegionReplay> for GaussianCommittedStreamingRegionReplay {
    fn from(replay: &GaussianStreamingRegionReplay) -> Self {
        Self {
            source_index: replay.source_index,
            evidence_base: replay.evidence_base,
            streamed_instance_index: replay.streamed_instance_index,
            committed_plan_revision: replay.committed_plan_revision,
            committed_state_live: replay.committed_state_live,
            cache_revision: replay.cache_revision,
            resident_page_keys: Arc::clone(&replay.resident_page_keys),
            lod_constraint: replay.lod_constraint,
            regions: Arc::clone(&replay.regions),
        }
    }
}

#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Debug)]
struct GaussianCommittedStreamedPresentationReplay {
    submitted_frame: u64,
    scene_id: u32,
    camera_id: u128,
    sources: Arc<[GaussianStreamingSourceSubmission]>,
    streamed_instances: Arc<[GaussianStreamedInstanceSubmission]>,
    streamed_region_replays: Arc<[GaussianCommittedStreamingRegionReplay]>,
    selected_splats: Arc<[u64]>,
}

#[cfg(feature = "3dgs-sog")]
struct GaussianStreamingRegionViews<'a> {
    direct: &'a [GaussianStreamingRegionSubmission],
    replays: &'a [GaussianStreamingRegionReplay],
    direct_index: usize,
    replay_index: usize,
    replay_region_index: usize,
}

#[cfg(feature = "3dgs-sog")]
impl<'a> Iterator for GaussianStreamingRegionViews<'a> {
    type Item = GaussianStreamingRegionView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        while self
            .replays
            .get(self.replay_index)
            .is_some_and(|replay| self.replay_region_index >= replay.regions.len())
        {
            self.replay_index += 1;
            self.replay_region_index = 0;
        }
        let direct = self.direct.get(self.direct_index);
        let replay = self.replays.get(self.replay_index);
        if direct.is_some_and(|direct| {
            replay.is_none_or(|replay| direct.source_index <= replay.source_index)
        }) {
            self.direct_index += 1;
            return direct.map(GaussianStreamingRegionView::direct);
        }
        let replay = replay?;
        let submission = &replay.regions[self.replay_region_index];
        let local_evidence_index = self.replay_region_index;
        self.replay_region_index += 1;
        Some(GaussianStreamingRegionView {
            submission: GaussianStreamingRegionViewSubmission::Streamed {
                region: submission,
                replay,
            },
            source_index: replay.source_index,
            evidence_index: replay
                .evidence_base
                .checked_add(
                    u32::try_from(local_evidence_index)
                        .expect("cached SSOG local evidence index exceeds u32"),
                )
                .expect("cached SSOG evidence index exceeds u32"),
            streamed_instance_index: replay.streamed_instance_index,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianStreamingSourceSubmission {
    handle: GaussianAssetHandle,
    source_identity: u64,
    kind: GaussianStreamingSourceKind,
    region_start: u32,
    region_count: u32,
}

/// Frame-owned projected support for one potentially drawn radial Region.
/// The successful submission boundary filters it through `evidence_index`
/// before publishing the low-cardinality instance aggregate.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GaussianRadialRegionViewSubmission {
    handle: GaussianAssetHandle,
    source_identity: u64,
    instance: NodeHandle,
    presentation_identity: u64,
    end_radius: f32,
    viewport: [u32; 2],
    perspective: bool,
    rect_min: [f32; 2],
    rect_max: [f32; 2],
    radial_min: f32,
    radial_max: f32,
    radial_pixels_per_source_unit: f32,
    confidence: GaussianRadialViewCoverageConfidence,
    evidence_index: u32,
}

#[cfg(feature = "3dgs-sog")]
fn assign_presentation_source_region_ranges(
    sources: &mut [GaussianStreamingSourceSubmission],
    direct_region_counts: &[u32],
    streamed_region_replays: &[GaussianStreamingRegionReplay],
) {
    assert_eq!(sources.len(), direct_region_counts.len());
    let mut replay_region_counts = vec![0_u32; sources.len()];
    for replay in streamed_region_replays {
        let count = u32::try_from(replay.regions.len())
            .expect("cached SSOG presentation Region count exceeds u32");
        let source_count = replay_region_counts
            .get_mut(replay.source_index as usize)
            .expect("cached SSOG Region replay escaped its source");
        *source_count = source_count
            .checked_add(count)
            .expect("cached SSOG source Region count exceeds u32");
    }
    let mut region_start = 0_u32;
    for (source_index, source) in sources.iter_mut().enumerate() {
        source.region_start = region_start;
        source.region_count = direct_region_counts[source_index]
            .checked_add(replay_region_counts[source_index])
            .expect("Gaussian presentation Region count exceeds u32");
        region_start = region_start
            .checked_add(source.region_count)
            .expect("Gaussian presentation Region prefix exceeds u32");
    }
}

#[derive(Clone)]
pub(crate) struct GaussianPresentationSubmission {
    submitted_frame: u64,
    scene_id: u32,
    camera_id: u128,
    camera_cut: bool,
    sources: Arc<[GaussianStreamingSourceSubmission]>,
    regions: Arc<[GaussianStreamingRegionSubmission]>,
    radial_view_regions: Arc<[GaussianRadialRegionViewSubmission]>,
    #[cfg(feature = "3dgs-sog")]
    streamed_instances: Arc<[GaussianStreamedInstanceSubmission]>,
    #[cfg(feature = "3dgs-sog")]
    streamed_region_replays: Arc<[GaussianStreamingRegionReplay]>,
    evidence: Arc<GaussianPresentationAttemptEvidence>,
}

impl GaussianPresentationSubmission {
    pub(crate) fn empty(submitted_frame: u64, scene_id: u32, camera_id: u128) -> Self {
        Self {
            submitted_frame,
            scene_id,
            camera_id,
            camera_cut: false,
            sources: Arc::default(),
            regions: Arc::default(),
            radial_view_regions: Arc::default(),
            #[cfg(feature = "3dgs-sog")]
            streamed_instances: Arc::default(),
            #[cfg(feature = "3dgs-sog")]
            streamed_region_replays: Arc::default(),
            evidence: Arc::new(GaussianPresentationAttemptEvidence::default()),
        }
    }

    fn region_count(&self) -> usize {
        self.regions.len() + {
            #[cfg(feature = "3dgs-sog")]
            {
                self.streamed_region_replays
                    .iter()
                    .map(|replay| replay.regions.len())
                    .sum::<usize>()
            }
            #[cfg(not(feature = "3dgs-sog"))]
            {
                0
            }
        }
    }

    #[cfg(feature = "3dgs-sog")]
    fn region_views(&self) -> GaussianStreamingRegionViews<'_> {
        GaussianStreamingRegionViews {
            direct: &self.regions,
            replays: &self.streamed_region_replays,
            direct_index: 0,
            replay_index: 0,
            replay_region_index: 0,
        }
    }
}

#[derive(Debug)]
struct GaussianRadialViewCoverageAccumulator {
    handle: GaussianAssetHandle,
    source_identity: u64,
    instance: NodeHandle,
    presentation_identity: u64,
    end_radius: f32,
    viewport: [u32; 2],
    perspective: bool,
    rect_min: Vec2,
    rect_max: Vec2,
    summed_rect_area: f64,
    radial_min: f32,
    radial_max: f32,
    weighted_log_pixels_per_source_unit: f64,
    selected_splat_weight: f64,
    contributing_region_instances: u32,
    confidence: GaussianRadialViewCoverageConfidence,
}

impl GaussianRadialViewCoverageAccumulator {
    fn matches(&self, region: GaussianRadialRegionViewSubmission) -> bool {
        self.handle == region.handle
            && self.source_identity == region.source_identity
            && self.instance == region.instance
            && self.presentation_identity == region.presentation_identity
            && self.viewport == region.viewport
            && self.perspective == region.perspective
    }

    fn observe(&mut self, region: GaussianRadialRegionViewSubmission, selected_splats: u64) {
        let rect_min = Vec2::from_array(region.rect_min);
        let rect_max = Vec2::from_array(region.rect_max);
        let rect_size = (rect_max - rect_min).max(Vec2::ZERO);
        let rect_area = f64::from(rect_size.x) * f64::from(rect_size.y);
        let weight = selected_splats.max(1) as f64;
        self.rect_min = self.rect_min.min(rect_min);
        self.rect_max = self.rect_max.max(rect_max);
        self.summed_rect_area += rect_area;
        self.radial_min = self.radial_min.min(region.radial_min);
        self.radial_max = self.radial_max.max(region.radial_max);
        self.weighted_log_pixels_per_source_unit +=
            f64::from(region.radial_pixels_per_source_unit).ln() * weight;
        self.selected_splat_weight += weight;
        self.contributing_region_instances = self.contributing_region_instances.saturating_add(1);
        self.confidence = self.confidence.min(region.confidence);
    }

    fn finish(self) -> Option<GaussianRadialViewCoverage> {
        let union_size = (self.rect_max - self.rect_min).max(Vec2::ZERO);
        let viewport_area = f64::from(self.viewport[0]) * f64::from(self.viewport[1]);
        let projected_area = self
            .summed_rect_area
            .min(f64::from(union_size.x) * f64::from(union_size.y))
            .min(viewport_area);
        let radial_span = self.radial_max - self.radial_min;
        let radial_pixels_per_source_unit =
            (self.weighted_log_pixels_per_source_unit / self.selected_splat_weight).exp();
        if !projected_area.is_finite()
            || projected_area <= 0.0
            || !radial_span.is_finite()
            || radial_span <= 0.0
            || !radial_pixels_per_source_unit.is_finite()
            || radial_pixels_per_source_unit <= 0.0
        {
            return None;
        }
        let confidence = if self.contributing_region_instances < 2 {
            GaussianRadialViewCoverageConfidence::Low
        } else {
            self.confidence
        };
        Some(GaussianRadialViewCoverage {
            handle: self.handle,
            source_identity: self.source_identity,
            instance: self.instance,
            presentation_identity: self.presentation_identity,
            end_radius: self.end_radius,
            viewport: self.viewport,
            perspective: self.perspective,
            projected_area_physical_pixels: projected_area as f32,
            visible_radial_span: radial_span,
            radial_pixels_per_source_unit: radial_pixels_per_source_unit as f32,
            contributing_region_instances: self.contributing_region_instances,
            confidence,
        })
    }
}

fn radial_view_coverage_stats(
    submission: &GaussianPresentationSubmission,
    executed_selected_splats: &[u64],
) -> GaussianRadialViewCoverageStats {
    let mut accumulators: Vec<GaussianRadialViewCoverageAccumulator> = Vec::new();
    for region in submission.radial_view_regions.iter().copied() {
        let selected_splats = submission
            .evidence
            .precomputed_selected_splats
            .get(region.evidence_index as usize)
            .copied()
            .unwrap_or_default()
            .saturating_add(
                executed_selected_splats
                    .get(region.evidence_index as usize)
                    .copied()
                    .unwrap_or_default(),
            );
        if selected_splats == 0 {
            continue;
        }
        if let Some(accumulator) = accumulators
            .iter_mut()
            .find(|accumulator| accumulator.matches(region))
        {
            accumulator.observe(region, selected_splats);
            continue;
        }
        let rect_min = Vec2::from_array(region.rect_min);
        let rect_max = Vec2::from_array(region.rect_max);
        let rect_size = (rect_max - rect_min).max(Vec2::ZERO);
        let rect_area = f64::from(rect_size.x) * f64::from(rect_size.y);
        let weight = selected_splats as f64;
        accumulators.push(GaussianRadialViewCoverageAccumulator {
            handle: region.handle,
            source_identity: region.source_identity,
            instance: region.instance,
            presentation_identity: region.presentation_identity,
            end_radius: region.end_radius,
            viewport: region.viewport,
            perspective: region.perspective,
            rect_min,
            rect_max,
            summed_rect_area: rect_area,
            radial_min: region.radial_min,
            radial_max: region.radial_max,
            weighted_log_pixels_per_source_unit: f64::from(region.radial_pixels_per_source_unit)
                .ln()
                * weight,
            selected_splat_weight: weight,
            contributing_region_instances: 1,
            confidence: region.confidence,
        });
    }
    GaussianRadialViewCoverageStats {
        submitted_frame: submission.submitted_frame,
        scene_id: submission.scene_id,
        camera_id: submission.camera_id,
        camera_cut: submission.camera_cut,
        views: Arc::new(
            accumulators
                .into_iter()
                .filter_map(GaussianRadialViewCoverageAccumulator::finish)
                .collect(),
        ),
    }
}

/// Submission-transactional CPU telemetry for one rendered view.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GaussianWorksetSubmission {
    stats: GaussianWorksetStats,
    #[cfg(feature = "3dgs-sog")]
    next_budget_scale: f32,
    #[cfg(feature = "3dgs-sog")]
    budget_scale_update: bool,
}

#[derive(Clone, Copy)]
struct GaussianPickRequest {
    id: VisualPickRequestId,
    pixel: UVec2,
    options: VisualPickOptions,
}

#[derive(Clone, Copy)]
struct GaussianPickProvenance {
    node: NodeHandle,
    asset: GaussianAssetHandle,
    version: u32,
    identity: u64,
    source_identity: u64,
    model_signature: [u32; 16],
    presentation: GaussianPresentationPlan,
    lod_constraint: GaussianLodConstraint,
}

#[derive(Clone, Copy)]
struct GaussianRawVisualHit {
    hit: SceneHit,
    scene_id: u32,
    model_signature: [u32; 16],
    presentation: GaussianPresentationPlan,
    lod_constraint: GaussianLodConstraint,
}

enum GaussianPickLifecycle {
    Queued,
    InFlight,
    Ready(Box<Result<Option<GaussianRawVisualHit>, VisualPickError>>),
}

struct GaussianPickReadbackSlot {
    buffer: wgpu::Buffer,
    encoded: bool,
}

struct GaussianPickerState {
    epoch: u64,
    next_serial: u64,
    requests: FxHashMap<VisualPickRequestId, GaussianPickLifecycle>,
    queued: VecDeque<GaussianPickRequest>,
    available: Vec<GaussianPickReadbackSlot>,
    slot_count: usize,
}

impl Default for GaussianPickerState {
    fn default() -> Self {
        Self {
            epoch: 1,
            next_serial: 1,
            requests: FxHashMap::default(),
            queued: VecDeque::new(),
            available: Vec::new(),
            slot_count: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct GaussianPickFrame {
    scene_id: u32,
    viewport: UVec2,
    pixel_ndc: Vec2,
    inverse_view_projection: Mat4,
    ray_origin: Vec3A,
    preflight_error: Option<VisualPickError>,
}

struct GaussianPickSampleInner {
    state: Arc<Mutex<GaussianPickerState>>,
    pending_count: Arc<AtomicUsize>,
    request: GaussianPickRequest,
    frame: GaussianPickFrame,
    slot: Mutex<Option<GaussianPickReadbackSlot>>,
    provenance: Mutex<Vec<GaussianPickProvenance>>,
}

impl Drop for GaussianPickSampleInner {
    fn drop(&mut self) {
        let Some(mut slot) = self.slot.get_mut().take() else {
            return;
        };
        slot.encoded = false;
        let mut state = self.state.lock();
        if matches!(
            state.requests.get(&self.request.id),
            Some(GaussianPickLifecycle::InFlight)
        ) {
            state
                .requests
                .insert(self.request.id, GaussianPickLifecycle::Queued);
            state.queued.push_front(self.request);
            self.pending_count.fetch_add(1, Ordering::Release);
        }
        state.available.push(slot);
    }
}

#[derive(Clone)]
pub(crate) struct GaussianPickSample {
    inner: Arc<GaussianPickSampleInner>,
}

impl GaussianPickSample {
    fn register_instance(&self, provenance: GaussianPickProvenance) -> u32 {
        if self.inner.frame.preflight_error.is_some() {
            return 0;
        }
        let mut entries = self.inner.provenance.lock();
        let token = u32::try_from(entries.len() + 1)
            .expect("Gaussian visual-pick instance count exceeds u32");
        entries.push(provenance);
        token
    }

    fn has_provenance(&self) -> bool {
        self.inner.frame.preflight_error.is_none() && !self.inner.provenance.lock().is_empty()
    }

    fn settings(&self) -> GpuPickSettings {
        GpuPickSettings {
            pixel_ndc: self.inner.frame.pixel_ndc.to_array(),
            viewport_size: self.inner.frame.viewport.as_vec2().to_array(),
            alpha_threshold: self.inner.request.options.alpha_threshold.max(1.0 / 255.0),
            _pad0: 0,
            physical_pixel: self.inner.request.pixel.to_array(),
        }
    }

    fn encode(
        &self,
        ctx: &ExecuteContext,
        encoder: &mut wgpu::CommandEncoder,
        pick_texture: TextureNodeId,
    ) {
        let mut slot = self.inner.slot.lock();
        let slot = slot
            .as_mut()
            .expect("Gaussian visual-pick sample was mapped before execute");
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: ctx.get_texture(pick_texture),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &slot.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(GS_PICK_READBACK_BYTES_PER_ROW),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        slot.encoded = true;
    }

    pub(crate) fn map_after_submit(&self) {
        let Some(mut slot) = self.inner.slot.lock().take() else {
            return;
        };
        if let Some(error) = self.inner.frame.preflight_error {
            slot.encoded = false;
            self.publish(Box::new(Err(error)), Some(slot));
            return;
        }
        if !slot.encoded {
            self.publish(Box::new(Ok(None)), Some(slot));
            return;
        }

        slot.encoded = false;
        let inner = Arc::clone(&self.inner);
        let readback = slot.buffer.clone();
        readback
            .slice(0..std::mem::size_of::<[u32; 2]>() as u64)
            .map_async(wgpu::MapMode::Read, move |map_result| {
                if map_result.is_err() {
                    let mut state = inner.state.lock();
                    if matches!(
                        state.requests.get(&inner.request.id),
                        Some(GaussianPickLifecycle::InFlight)
                    ) {
                        state.requests.insert(
                            inner.request.id,
                            GaussianPickLifecycle::Ready(Box::new(Err(
                                VisualPickError::ReadbackFailed,
                            ))),
                        );
                    }
                    state.slot_count = state.slot_count.saturating_sub(1);
                    return;
                }

                let mapped = slot
                    .buffer
                    .slice(0..std::mem::size_of::<[u32; 2]>() as u64)
                    .get_mapped_range();
                let words = bytemuck::cast_slice::<u8, u32>(&mapped);
                let resolved = resolve_gaussian_pick(&inner, words[0], f32::from_bits(words[1]));
                drop(mapped);
                slot.buffer.unmap();

                let mut state = inner.state.lock();
                if matches!(
                    state.requests.get(&inner.request.id),
                    Some(GaussianPickLifecycle::InFlight)
                ) {
                    state.requests.insert(
                        inner.request.id,
                        GaussianPickLifecycle::Ready(Box::new(resolved)),
                    );
                }
                state.available.push(slot);
            });
    }

    fn publish(
        &self,
        result: Box<Result<Option<GaussianRawVisualHit>, VisualPickError>>,
        slot: Option<GaussianPickReadbackSlot>,
    ) {
        let mut state = self.inner.state.lock();
        if matches!(
            state.requests.get(&self.inner.request.id),
            Some(GaussianPickLifecycle::InFlight)
        ) {
            state
                .requests
                .insert(self.inner.request.id, GaussianPickLifecycle::Ready(result));
        }
        if let Some(slot) = slot {
            state.available.push(slot);
        }
    }
}

fn resolve_gaussian_pick(
    inner: &GaussianPickSampleInner,
    token: u32,
    depth: f32,
) -> Result<Option<GaussianRawVisualHit>, VisualPickError> {
    if token == 0 {
        return Ok(None);
    }
    if !depth.is_finite() || !(0.0..=1.0).contains(&depth) {
        return Err(VisualPickError::ReadbackFailed);
    }
    let provenance = inner
        .provenance
        .lock()
        .get(token.saturating_sub(1) as usize)
        .copied()
        .ok_or(VisualPickError::ReadbackFailed)?;
    let homogeneous = inner.frame.inverse_view_projection
        * Vec4::new(inner.frame.pixel_ndc.x, inner.frame.pixel_ndc.y, depth, 1.0);
    if !homogeneous.is_finite() || homogeneous.w.abs() <= f32::EPSILON {
        return Err(VisualPickError::ReadbackFailed);
    }
    let world_position = homogeneous.truncate() / homogeneous.w;
    if !world_position.is_finite() {
        return Err(VisualPickError::ReadbackFailed);
    }
    let distance = (Vec3A::from(world_position) - inner.frame.ray_origin).length();
    if !distance.is_finite() {
        return Err(VisualPickError::ReadbackFailed);
    }

    Ok(Some(GaussianRawVisualHit {
        hit: SceneHit {
            node: provenance.node,
            world_position,
            world_normal: None,
            distance,
            domain: SceneHitDomain::Gaussian,
            source: SceneHitSource::Gaussian {
                asset: provenance.asset,
                version: provenance.version,
                identity: provenance.identity,
                source_identity: provenance.source_identity,
            },
            quality: SceneHitQuality::RenderedDepthApproximation,
        },
        scene_id: inner.frame.scene_id,
        model_signature: provenance.model_signature,
        presentation: provenance.presentation,
        lod_constraint: provenance.lod_constraint,
    }))
}

#[derive(Debug, Default)]
struct GaussianSubmittedWorksetState {
    stats: GaussianWorksetStats,
    presentation_stats: GaussianStreamingPresentationStats,
    radial_view_coverage_stats: GaussianRadialViewCoverageStats,
    presentation_timelines:
        FxHashMap<GaussianPresentationTimelineKey, GaussianPresentationTimelineState>,
    #[cfg(feature = "3dgs-sog")]
    streamed_committed_instances:
        Arc<FxHashMap<StreamedGaussianInstanceKey, GaussianCommittedStreamedInstanceState>>,
    #[cfg(feature = "3dgs-sog")]
    streamed_presentation_replay: Option<GaussianCommittedStreamedPresentationReplay>,
    #[cfg(feature = "3dgs-sog")]
    streamed_budget_scales: FxHashMap<(u32, u128), StreamedBudgetScaleState>,
}

#[derive(Clone)]
pub(crate) struct GaussianWorksetCommitHandle {
    state: Arc<Mutex<GaussianSubmittedWorksetState>>,
    mgs_instances: Arc<Mutex<MythStreamedLogicalState>>,
    residency: GaussianRenderDomain<GaussianGpuPage>,
}

fn committed_presentation_timeline(
    timelines: &mut FxHashMap<GaussianPresentationTimelineKey, GaussianPresentationTimelineState>,
    key: GaussianPresentationTimelineKey,
    submitted_frame: u64,
    draw_submitted: bool,
) -> (bool, Option<u64>) {
    let stale = timelines.get(&key).is_some_and(|timeline| {
        submitted_frame.saturating_sub(timeline.last_seen_frame) > MGS_INSTANCE_STATE_TTL_FRAMES
    });
    if stale {
        timelines.remove(&key);
    }
    let had_prior_draw = timelines.contains_key(&key);
    let first_draw_submitted_frame = if draw_submitted {
        let timeline = timelines
            .entry(key)
            .or_insert(GaussianPresentationTimelineState {
                first_draw_submitted_frame: submitted_frame,
                last_seen_frame: submitted_frame,
            });
        timeline.last_seen_frame = submitted_frame;
        Some(timeline.first_draw_submitted_frame)
    } else {
        timelines.get_mut(&key).map(|timeline| {
            timeline.last_seen_frame = submitted_frame;
            timeline.first_draw_submitted_frame
        })
    };
    (had_prior_draw, first_draw_submitted_frame)
}

fn reusable_snapshot_vec<T>(slot: &mut Arc<Vec<T>>, required_capacity: usize) -> Vec<T> {
    let mut values = Arc::try_unwrap(std::mem::take(slot))
        .unwrap_or_else(|_| Vec::with_capacity(required_capacity));
    values.clear();
    values.reserve(required_capacity);
    values
}

#[derive(Clone, Copy)]
struct GaussianStreamingSourceAccumulator {
    cpu_ready_region_instances: u32,
    gpu_resident_region_instances: u32,
    draw_submitted_region_instances: u32,
    recovering_region_instances: u32,
    submitted_selected_splats: u64,
    first_draw_submitted_frame: Option<u64>,
    lod_settled: bool,
}

impl Default for GaussianStreamingSourceAccumulator {
    fn default() -> Self {
        Self {
            cpu_ready_region_instances: 0,
            gpu_resident_region_instances: 0,
            draw_submitted_region_instances: 0,
            recovering_region_instances: 0,
            submitted_selected_splats: 0,
            first_draw_submitted_frame: None,
            lod_settled: true,
        }
    }
}

const LAZY_REGION_TRANSITION_CPU_READY: u16 = 1 << 0;
const LAZY_REGION_TRANSITION_GPU_RESIDENT: u16 = 1 << 1;
const LAZY_REGION_DESIRED_CPU_READY: u16 = 1 << 2;
const LAZY_REGION_DESIRED_GPU_RESIDENT: u16 = 1 << 3;
const LAZY_REGION_ACTIVE_GPU_RESIDENT: u16 = 1 << 4;
const LAZY_REGION_RECOVERING: u16 = 1 << 5;
const LAZY_REGION_DRAW_SUBMITTED: u16 = 1 << 6;
const LAZY_REGION_LOD_SETTLED: u16 = 1 << 7;
const LAZY_REGION_HAS_FIRST_DRAW: u16 = 1 << 8;

#[derive(Clone, Copy)]
struct GaussianLazyRegionOutcome {
    first_draw_submitted_frame: u64,
    flags: u16,
}

impl GaussianLazyRegionOutcome {
    fn flag(self, flag: u16) -> bool {
        self.flags & flag != 0
    }

    fn first_draw_submitted_frame(self) -> Option<u64> {
        self.flag(LAZY_REGION_HAS_FIRST_DRAW)
            .then_some(self.first_draw_submitted_frame)
    }
}

/// Compact normalized MGS Region facts retained by public telemetry. Page
/// closures and demand objects are deliberately excluded so an unqueried
/// snapshot remains substantially smaller than eager public Region records.
#[derive(Clone, Copy)]
struct GaussianLazyMgsRegionRecord {
    source_index: u32,
    instance: NodeHandle,
    region: GaussianStreamingRegionKey,
    lod_constraint: GaussianLodConstraint,
    authored_representation_count: u32,
    active: Option<GaussianStreamingRepresentationKey>,
    desired: Option<GaussianStreamingRepresentationKey>,
    transition_target: Option<GaussianStreamingRepresentationKey>,
    submitted_selected_splats: u64,
    outcome: GaussianLazyRegionOutcome,
}

impl GaussianLazyMgsRegionRecord {
    fn materialize(self) -> GaussianStreamingRegionStats {
        GaussianStreamingRegionStats {
            source_index: self.source_index,
            instance: self.instance,
            region: self.region,
            lod_constraint: self.lod_constraint,
            authored_representation_count: self.authored_representation_count,
            active: self.active,
            desired: self.desired,
            transition_target: self.transition_target,
            transition_cpu_ready: self.outcome.flag(LAZY_REGION_TRANSITION_CPU_READY),
            transition_gpu_resident: self.outcome.flag(LAZY_REGION_TRANSITION_GPU_RESIDENT),
            desired_cpu_ready: self.outcome.flag(LAZY_REGION_DESIRED_CPU_READY),
            desired_gpu_resident: self.outcome.flag(LAZY_REGION_DESIRED_GPU_RESIDENT),
            active_gpu_resident: self.outcome.flag(LAZY_REGION_ACTIVE_GPU_RESIDENT),
            recovering: self.outcome.flag(LAZY_REGION_RECOVERING),
            draw_submitted: self.outcome.flag(LAZY_REGION_DRAW_SUBMITTED),
            submitted_selected_splats: self.submitted_selected_splats,
            first_draw_submitted_frame: self.outcome.first_draw_submitted_frame(),
            lod_settled: self.outcome.flag(LAZY_REGION_LOD_SETTLED),
        }
    }
}

#[cfg(feature = "3dgs-sog")]
struct GaussianLazyStreamedRegionBatch {
    source_index: u32,
    instance: NodeHandle,
    lod_constraint: GaussianLodConstraint,
    lod_levels: u32,
    evidence_base: u32,
    regions: Arc<[GaussianStreamedRegionSubmission]>,
    outcomes: Arc<[GaussianLazyRegionOutcome]>,
}

/// Owns only compact normalized streaming facts. In particular it does not
/// retain MGS Page closures, the frame's [`StreamedSogSnapshot`], or decoded
/// SSOG chunks after submission.
struct GaussianLazyRegionStatsProvider {
    region_count: usize,
    mgs_regions: Arc<[GaussianLazyMgsRegionRecord]>,
    #[cfg(feature = "3dgs-sog")]
    selected_splats: Arc<[u64]>,
    #[cfg(feature = "3dgs-sog")]
    batches: Arc<[GaussianLazyStreamedRegionBatch]>,
}

impl GaussianStreamingRegionStatsProvider for GaussianLazyRegionStatsProvider {
    fn region_count(&self) -> usize {
        self.region_count
    }

    fn materialize(&self) -> Vec<GaussianStreamingRegionStats> {
        let mut materialized = Vec::with_capacity(self.region_count);
        materialized.extend(
            self.mgs_regions
                .iter()
                .copied()
                .map(GaussianLazyMgsRegionRecord::materialize),
        );
        #[cfg(feature = "3dgs-sog")]
        for batch in self.batches.iter() {
            debug_assert_eq!(batch.regions.len(), batch.outcomes.len());
            for (local_index, (&region, &outcome)) in
                batch.regions.iter().zip(batch.outcomes.iter()).enumerate()
            {
                let selected_index = batch
                    .evidence_base
                    .checked_add(
                        u32::try_from(local_index)
                            .expect("SSOG lazy Region evidence index exceeds u32"),
                    )
                    .expect("SSOG lazy Region evidence index exceeds u32");
                materialized.push(GaussianStreamingRegionStats {
                    source_index: batch.source_index,
                    instance: batch.instance,
                    region: if region.streamed_region_index == 0 {
                        GaussianStreamingRegionKey::Environment
                    } else {
                        GaussianStreamingRegionKey::Spatial(region.streamed_region_index - 1)
                    },
                    lod_constraint: batch.lod_constraint,
                    authored_representation_count: region.authored_representation_count,
                    active: region.active.map(|payload| {
                        streamed_payload_representation_key(batch.lod_levels, payload)
                    }),
                    desired: region.desired.map(|payload| {
                        streamed_payload_representation_key(batch.lod_levels, payload)
                    }),
                    transition_target: region.transition_target.map(|payload| {
                        streamed_payload_representation_key(batch.lod_levels, payload)
                    }),
                    transition_cpu_ready: outcome.flag(LAZY_REGION_TRANSITION_CPU_READY),
                    transition_gpu_resident: outcome.flag(LAZY_REGION_TRANSITION_GPU_RESIDENT),
                    desired_cpu_ready: outcome.flag(LAZY_REGION_DESIRED_CPU_READY),
                    desired_gpu_resident: outcome.flag(LAZY_REGION_DESIRED_GPU_RESIDENT),
                    active_gpu_resident: outcome.flag(LAZY_REGION_ACTIVE_GPU_RESIDENT),
                    recovering: outcome.flag(LAZY_REGION_RECOVERING),
                    draw_submitted: outcome.flag(LAZY_REGION_DRAW_SUBMITTED),
                    submitted_selected_splats: self.selected_splats[selected_index as usize],
                    first_draw_submitted_frame: outcome.first_draw_submitted_frame(),
                    lod_settled: outcome.flag(LAZY_REGION_LOD_SETTLED),
                });
            }
        }
        debug_assert_eq!(materialized.len(), self.region_count);
        materialized
    }
}

#[cfg(feature = "3dgs-sog")]
fn arc_slice_matches<T: PartialEq>(left: &Arc<[T]>, right: &Arc<[T]>) -> bool {
    Arc::ptr_eq(left, right) || left.as_ref() == right.as_ref()
}

#[cfg(feature = "3dgs-sog")]
fn streamed_replay_source_membership_matches(
    replay: &GaussianStreamingRegionReplay,
    source_resident_page_keys: &[Option<Arc<[GaussianSourcePageKey]>>],
) -> bool {
    let Some(resident) = source_resident_page_keys
        .get(replay.source_index as usize)
        .and_then(Option::as_ref)
    else {
        return replay.resident_page_keys.is_empty();
    };
    arc_slice_matches(&replay.resident_page_keys, resident)
}

/// Validates the dense extraction topology before any committed lifecycle is
/// mutated. The check uses dense coverage vectors rather than a Region hash,
/// and accepts MGS-only, SSOG-only, and the production MGS-prefix/SSOG-suffix
/// mixed layout.
fn dense_streaming_presentation_topology_is_complete(
    submission: &GaussianPresentationSubmission,
) -> bool {
    let region_count = submission.region_count();
    if submission.evidence.execution_region_count != submission.regions.len()
        || (!submission.evidence.precomputed_selected_splats.is_empty()
            && submission.evidence.precomputed_selected_splats.len() != region_count)
    {
        return false;
    }

    let mut source_region_counts = vec![0_u32; submission.sources.len()];
    let mut evidence_coverage = vec![false; region_count];
    let mut prior_direct_source = None;
    for region in submission.regions.iter() {
        let source_index = region.source_index as usize;
        let Some(source) = submission.sources.get(source_index) else {
            return false;
        };
        if !matches!(source.kind, GaussianStreamingSourceKind::MythGaussianStream)
            || prior_direct_source.is_some_and(|prior| region.source_index < prior)
            || region.timeline_key.scene_id != submission.scene_id
            || region.timeline_key.camera_id != submission.camera_id
            || region.timeline_key.handle != source.handle
            || region.timeline_key.source_identity != source.source_identity
            || !matches!(
                region.timeline_key.region,
                GaussianStreamingRegionKey::Spatial(_)
            )
        {
            return false;
        }
        prior_direct_source = Some(region.source_index);
        let Some(count) = source_region_counts.get_mut(source_index) else {
            return false;
        };
        *count = match count.checked_add(1) {
            Some(count) => count,
            None => return false,
        };
        let Some(covered) = evidence_coverage.get_mut(region.evidence_index as usize) else {
            return false;
        };
        if *covered || region.evidence_index as usize >= submission.regions.len() {
            return false;
        }
        *covered = true;
    }

    #[cfg(feature = "3dgs-sog")]
    {
        if submission.streamed_instances.len() != submission.streamed_region_replays.len() {
            return false;
        }
        let mut instance_coverage = vec![false; submission.streamed_instances.len()];
        let mut prior_replay_source = None;
        for replay in submission.streamed_region_replays.iter() {
            let source_index = replay.source_index as usize;
            let Some(source) = submission.sources.get(source_index) else {
                return false;
            };
            let Some(instance) = submission
                .streamed_instances
                .get(replay.streamed_instance_index as usize)
            else {
                return false;
            };
            let Some(instance_seen) =
                instance_coverage.get_mut(replay.streamed_instance_index as usize)
            else {
                return false;
            };
            if *instance_seen
                || !matches!(source.kind, GaussianStreamingSourceKind::StreamedSog)
                || prior_replay_source.is_some_and(|prior| replay.source_index < prior)
                || replay.instance_key != instance.key
                || replay.instance_key.scene_id != submission.scene_id
                || replay.instance_key.camera_id != submission.camera_id
                || replay.instance_key.handle != source.handle
                || replay.instance_key.source_identity != source.source_identity
                || !replay
                    .regions
                    .windows(2)
                    .all(|pair| pair[0].streamed_region_index < pair[1].streamed_region_index)
                || replay
                    .regions
                    .iter()
                    .any(|region| region.streamed_region_index >= instance.region_count)
            {
                return false;
            }
            *instance_seen = true;
            prior_replay_source = Some(replay.source_index);
            let Ok(replay_region_count) = u32::try_from(replay.regions.len()) else {
                return false;
            };
            let Some(count) = source_region_counts.get_mut(source_index) else {
                return false;
            };
            *count = match count.checked_add(replay_region_count) {
                Some(count) => count,
                None => return false,
            };
            let Some(evidence_end) = replay.evidence_base.checked_add(replay_region_count) else {
                return false;
            };
            let Some(coverage) =
                evidence_coverage.get_mut(replay.evidence_base as usize..evidence_end as usize)
            else {
                return false;
            };
            if coverage.iter().any(|covered| *covered) {
                return false;
            }
            coverage.fill(true);
        }
        if instance_coverage.iter().any(|covered| !*covered) {
            return false;
        }
    }

    let mut saw_streamed_sog = false;
    for source in submission.sources.iter() {
        match source.kind {
            GaussianStreamingSourceKind::MythGaussianStream if saw_streamed_sog => return false,
            GaussianStreamingSourceKind::MythGaussianStream => {}
            GaussianStreamingSourceKind::StreamedSog => saw_streamed_sog = true,
        }
    }
    if saw_streamed_sog && submission.evidence.precomputed_selected_splats.len() != region_count {
        return false;
    }

    let mut expected_region_start = 0_u32;
    for (source, &region_count) in submission.sources.iter().zip(&source_region_counts) {
        if source.region_start != expected_region_start || source.region_count != region_count {
            return false;
        }
        expected_region_start = match expected_region_start.checked_add(region_count) {
            Some(start) => start,
            None => return false,
        };
    }
    expected_region_start as usize == region_count
        && evidence_coverage.iter().all(|covered| *covered)
}

#[cfg(feature = "3dgs-sog")]
fn streamed_presentation_replay_topology_is_complete(
    submission: &GaussianPresentationSubmission,
) -> bool {
    dense_streaming_presentation_topology_is_complete(submission)
        && submission.regions.is_empty()
        && submission.evidence.execution_region_count == 0
        && !submission.streamed_region_replays.is_empty()
        && submission
            .sources
            .iter()
            .all(|source| matches!(source.kind, GaussianStreamingSourceKind::StreamedSog))
        && submission.evidence.precomputed_selected_splats.len() == submission.region_count()
}

#[cfg(feature = "3dgs-sog")]
fn streamed_presentation_replay_matches(
    cached: &GaussianCommittedStreamedPresentationReplay,
    submission: &GaussianPresentationSubmission,
    source_resident_page_keys: &[Option<Arc<[GaussianSourcePageKey]>>],
) -> bool {
    submission.submitted_frame >= cached.submitted_frame
        && cached.submitted_frame.saturating_add(1) >= submission.submitted_frame
        && cached.scene_id == submission.scene_id
        && cached.camera_id == submission.camera_id
        && cached.sources.as_ref() == submission.sources.as_ref()
        && cached.streamed_instances.as_ref() == submission.streamed_instances.as_ref()
        && arc_slice_matches(
            &cached.selected_splats,
            &submission.evidence.precomputed_selected_splats,
        )
        && cached.streamed_region_replays.len() == submission.streamed_region_replays.len()
        && cached
            .streamed_region_replays
            .iter()
            .zip(submission.streamed_region_replays.iter())
            .all(|(cached, current)| {
                cached.source_index == current.source_index
                    && cached.evidence_base == current.evidence_base
                    && cached.streamed_instance_index == current.streamed_instance_index
                    && cached.committed_plan_revision == current.committed_plan_revision
                    && cached.committed_state_live == current.committed_state_live
                    && cached.cache_revision == current.cache_revision
                    && arc_slice_matches(&cached.resident_page_keys, &current.resident_page_keys)
                    && cached.lod_constraint == current.lod_constraint
                    && Arc::ptr_eq(&cached.regions, &current.regions)
                    && streamed_replay_source_membership_matches(current, source_resident_page_keys)
            })
}

#[cfg(feature = "3dgs-sog")]
fn materialize_streamed_replay_freshness(instance: &mut GaussianCommittedStreamedInstanceState) {
    let Some(freshness) = instance.replay_freshness.take() else {
        return;
    };
    for submitted in freshness.regions.iter() {
        let committed = instance
            .regions
            .get_mut(submitted.streamed_region_index as usize)
            .expect("cached SSOG replay Region escaped its committed instance");
        committed.last_seen_frame = committed.last_seen_frame.max(freshness.last_seen_frame);
    }
}

#[cfg(feature = "3dgs-sog")]
fn committed_streamed_region_last_seen_frame(
    instance: &GaussianCommittedStreamedInstanceState,
    region_index: usize,
) -> u64 {
    let committed = instance
        .regions
        .get(region_index)
        .expect("SSOG Region escaped its committed instance");
    let replay_last_seen = instance
        .replay_freshness
        .as_ref()
        .filter(|freshness| {
            freshness
                .regions
                .binary_search_by_key(&(region_index as u32), |region| {
                    region.streamed_region_index
                })
                .is_ok()
        })
        .map_or(0, |freshness| freshness.last_seen_frame);
    committed.last_seen_frame.max(replay_last_seen)
}

fn mgs_presentation_instance_key(
    timeline: GaussianPresentationTimelineKey,
) -> MythStreamedGaussianInstanceKey {
    MythStreamedGaussianInstanceKey {
        scene_id: timeline.scene_id,
        camera_id: timeline.camera_id,
        node_handle: timeline.node_handle,
        handle: timeline.handle,
        source_identity: timeline.source_identity,
    }
}

/// Commits MGS presentation lifecycles through the existing dense logical
/// instance table. Hash lookup occurs twice per instance batch (validation and
/// mutation), never once per Region.
fn commit_dense_mgs_regions(
    logical: &mut MythStreamedLogicalState,
    submission: &GaussianPresentationSubmission,
    source_resident_page_keys: &[Option<Arc<[GaussianSourcePageKey]>>],
    executed_selected_splats: &[u64],
    source_accumulators: &mut [GaussianStreamingSourceAccumulator],
) -> Option<Vec<GaussianLazyMgsRegionRecord>> {
    if executed_selected_splats.len() != submission.regions.len() {
        return None;
    }

    let mut batches = Vec::new();
    let mut batch_start = 0_usize;
    while batch_start < submission.regions.len() {
        let first = &submission.regions[batch_start];
        let key = mgs_presentation_instance_key(first.timeline_key);
        let incarnation = first.timeline_key.incarnation;
        let mut batch_end = batch_start + 1;
        while let Some(region) = submission.regions.get(batch_end) {
            if mgs_presentation_instance_key(region.timeline_key) != key
                || region.timeline_key.incarnation != incarnation
            {
                break;
            }
            batch_end += 1;
        }
        let instance = logical.instances.get(&key)?;
        if instance.incarnation != incarnation {
            return None;
        }
        let mut prior_region_index = None;
        for region in &submission.regions[batch_start..batch_end] {
            let GaussianStreamingRegionKey::Spatial(region_index) = region.timeline_key.region
            else {
                return None;
            };
            if region_index as usize >= instance.regions.len()
                || prior_region_index.is_some_and(|prior| region_index <= prior)
            {
                return None;
            }
            prior_region_index = Some(region_index);
        }
        batches.push((batch_start, batch_end, key, incarnation));
        batch_start = batch_end;
    }

    let mut records = Vec::with_capacity(submission.regions.len());
    for (batch_start, batch_end, key, incarnation) in batches {
        let instance = logical.instances.get_mut(&key)?;
        debug_assert_eq!(instance.incarnation, incarnation);
        for region in &submission.regions[batch_start..batch_end] {
            let GaussianStreamingRegionKey::Spatial(region_index) = region.timeline_key.region
            else {
                unreachable!("validated MGS presentation Region changed identity");
            };
            let committed = &mut instance.regions[region_index as usize];
            if committed
                .last_presented_epoch
                .is_some_and(|last_presented| {
                    submission.submitted_frame.saturating_sub(last_presented)
                        > MGS_INSTANCE_STATE_TTL_FRAMES
                })
            {
                committed.first_draw_submitted_frame = None;
            }

            let submitted_selected_splats = submission
                .evidence
                .precomputed_selected_splats
                .get(region.evidence_index as usize)
                .copied()
                .unwrap_or_default()
                .saturating_add(executed_selected_splats[region.evidence_index as usize]);
            let draw_submitted = submitted_selected_splats != 0;
            let had_prior_draw = committed.first_draw_submitted_frame.is_some();
            if draw_submitted && committed.first_draw_submitted_frame.is_none() {
                committed.first_draw_submitted_frame = Some(submission.submitted_frame);
            }
            committed.last_presented_epoch = Some(submission.submitted_frame);
            let first_draw_submitted_frame = committed.first_draw_submitted_frame;

            let resident_page_keys = source_resident_page_keys
                .get(region.source_index as usize)
                .and_then(Option::as_deref)
                .unwrap_or_default();
            let closure_is_resident = |page_keys: &[GaussianSourcePageKey]| {
                page_keys.is_empty()
                    || page_keys
                        .iter()
                        .all(|key| resident_page_keys.binary_search(key).is_ok())
            };
            let active_gpu_resident =
                region.active.is_some() && closure_is_resident(region.active_page_keys.as_ref());
            let desired_gpu_resident = region.desired.is_some()
                && region.desired_cpu_ready
                && closure_is_resident(if region.desired_uses_active_page_keys {
                    region.active_page_keys.as_ref()
                } else {
                    region.desired_page_keys.as_ref()
                });
            let transition_gpu_resident = region.transition_target.is_some()
                && region.transition_cpu_ready
                && closure_is_resident(region.transition_page_keys.as_ref());
            let recovering = had_prior_draw
                && (region.recovering
                    || (region.active.is_none() && region.transition_target.is_some()));
            let lod_settled = region.active.is_some()
                && region.active == region.desired
                && region.transition_target.is_none()
                && !recovering
                && active_gpu_resident;

            let aggregate = source_accumulators.get_mut(region.source_index as usize)?;
            aggregate.cpu_ready_region_instances = aggregate
                .cpu_ready_region_instances
                .saturating_add(u32::from(region.desired_cpu_ready));
            aggregate.gpu_resident_region_instances = aggregate
                .gpu_resident_region_instances
                .saturating_add(u32::from(desired_gpu_resident));
            aggregate.draw_submitted_region_instances = aggregate
                .draw_submitted_region_instances
                .saturating_add(u32::from(draw_submitted));
            aggregate.recovering_region_instances = aggregate
                .recovering_region_instances
                .saturating_add(u32::from(recovering));
            aggregate.submitted_selected_splats = aggregate
                .submitted_selected_splats
                .saturating_add(submitted_selected_splats);
            aggregate.first_draw_submitted_frame = match (
                aggregate.first_draw_submitted_frame,
                first_draw_submitted_frame,
            ) {
                (Some(current), Some(candidate)) => Some(current.min(candidate)),
                (None, candidate) => candidate,
                (current, None) => current,
            };
            aggregate.lod_settled &= lod_settled;

            let flags = (LAZY_REGION_TRANSITION_CPU_READY * u16::from(region.transition_cpu_ready))
                | (LAZY_REGION_TRANSITION_GPU_RESIDENT * u16::from(transition_gpu_resident))
                | (LAZY_REGION_DESIRED_CPU_READY * u16::from(region.desired_cpu_ready))
                | (LAZY_REGION_DESIRED_GPU_RESIDENT * u16::from(desired_gpu_resident))
                | (LAZY_REGION_ACTIVE_GPU_RESIDENT * u16::from(active_gpu_resident))
                | (LAZY_REGION_RECOVERING * u16::from(recovering))
                | (LAZY_REGION_DRAW_SUBMITTED * u16::from(draw_submitted))
                | (LAZY_REGION_LOD_SETTLED * u16::from(lod_settled))
                | (LAZY_REGION_HAS_FIRST_DRAW * u16::from(first_draw_submitted_frame.is_some()));
            records.push(GaussianLazyMgsRegionRecord {
                source_index: region.source_index,
                instance: region.timeline_key.node_handle,
                region: region.timeline_key.region,
                lod_constraint: region.lod_constraint,
                authored_representation_count: region.authored_representation_count,
                active: region.active,
                desired: region.desired,
                transition_target: region.transition_target,
                submitted_selected_splats,
                outcome: GaussianLazyRegionOutcome {
                    first_draw_submitted_frame: first_draw_submitted_frame.unwrap_or_default(),
                    flags,
                },
            });
        }
    }
    Some(records)
}

fn build_streaming_source_stats(
    state: &mut GaussianSubmittedWorksetState,
    submission: &GaussianPresentationSubmission,
    source_accumulators: Vec<GaussianStreamingSourceAccumulator>,
) -> Vec<GaussianStreamingSourceStats> {
    let mut sources = reusable_snapshot_vec(
        &mut state.presentation_stats.sources,
        submission.sources.len(),
    );
    for (source, aggregate) in submission.sources.iter().zip(source_accumulators) {
        sources.push(GaussianStreamingSourceStats {
            handle: source.handle,
            source_identity: source.source_identity,
            kind: source.kind,
            demanded_region_instances: source.region_count,
            cpu_ready_region_instances: aggregate.cpu_ready_region_instances,
            gpu_resident_region_instances: aggregate.gpu_resident_region_instances,
            draw_submitted_region_instances: aggregate.draw_submitted_region_instances,
            recovering_region_instances: aggregate.recovering_region_instances,
            submitted_selected_splats: aggregate.submitted_selected_splats,
            first_draw_submitted_frame: aggregate.first_draw_submitted_frame,
            lod_settled: source.region_count != 0 && aggregate.lod_settled,
            region_start: source.region_start,
            region_count: source.region_count,
        });
    }
    sources
}

#[cfg(not(feature = "3dgs-sog"))]
fn commit_dense_streaming_presentation(
    state: &mut GaussianSubmittedWorksetState,
    logical: Option<&mut MythStreamedLogicalState>,
    submission: &GaussianPresentationSubmission,
    source_resident_page_keys: &[Option<Arc<[GaussianSourcePageKey]>>],
    executed_selected_splats: &[u64],
) -> bool {
    if !dense_streaming_presentation_topology_is_complete(submission)
        || submission
            .sources
            .iter()
            .any(|source| !matches!(source.kind, GaussianStreamingSourceKind::MythGaussianStream))
    {
        return false;
    }
    let mut source_accumulators =
        vec![GaussianStreamingSourceAccumulator::default(); submission.sources.len()];
    let mgs_regions = if submission.regions.is_empty() {
        Vec::new()
    } else {
        let Some(logical) = logical else {
            return false;
        };
        let Some(regions) = commit_dense_mgs_regions(
            logical,
            submission,
            source_resident_page_keys,
            executed_selected_splats,
            &mut source_accumulators,
        ) else {
            return false;
        };
        regions
    };
    let sources = build_streaming_source_stats(state, submission, source_accumulators);
    let provider = GaussianLazyRegionStatsProvider {
        region_count: submission.region_count(),
        mgs_regions: mgs_regions.into(),
    };
    state.presentation_stats = GaussianStreamingPresentationStats {
        submitted_frame: submission.submitted_frame,
        scene_id: submission.scene_id,
        camera_id: submission.camera_id,
        sources: Arc::new(sources),
        regions: GaussianStreamingRegionStatsStorage::lazy(Arc::new(provider)),
    };
    true
}

/// Commits the production MGS/SSOG topology without expanding compact Region
/// facts into public telemetry records. Pure SSOG may additionally install an
/// exact replay fingerprint; mixed frames stay dense/lazy but recompute their
/// two transport lifecycles independently.
#[cfg(feature = "3dgs-sog")]
fn commit_dense_streaming_presentation(
    state: &mut GaussianSubmittedWorksetState,
    logical: Option<&mut MythStreamedLogicalState>,
    submission: &GaussianPresentationSubmission,
    source_resident_page_keys: &[Option<Arc<[GaussianSourcePageKey]>>],
    executed_selected_splats: &[u64],
) -> bool {
    if !dense_streaming_presentation_topology_is_complete(submission)
        || submission.streamed_region_replays.iter().any(|replay| {
            replay.snapshot.is_none()
                && replay.regions.iter().any(|region| {
                    region.active.is_some()
                        || region.desired.is_some()
                        || region.transition_target.is_some()
                })
        })
    {
        return false;
    }

    let mut source_accumulators =
        vec![GaussianStreamingSourceAccumulator::default(); submission.sources.len()];
    let mgs_regions = if submission.regions.is_empty() {
        Vec::new()
    } else {
        let Some(logical) = logical else {
            return false;
        };
        let Some(regions) = commit_dense_mgs_regions(
            logical,
            submission,
            source_resident_page_keys,
            executed_selected_splats,
            &mut source_accumulators,
        ) else {
            return false;
        };
        regions
    };

    let mut streamed_instance_states = {
        let committed = Arc::make_mut(&mut state.streamed_committed_instances);
        if submission.submitted_frame.is_multiple_of(64) {
            committed.retain(|_, instance| {
                submission
                    .submitted_frame
                    .saturating_sub(instance.last_seen_frame)
                    <= STREAMED_INSTANCE_STATE_TTL_FRAMES
            });
        }
        submission
            .streamed_instances
            .iter()
            .map(|instance| {
                let mut committed_instance = committed.remove(&instance.key).unwrap_or_default();
                materialize_streamed_replay_freshness(&mut committed_instance);
                committed_instance.regions.resize(
                    instance.region_count as usize,
                    GaussianCommittedStreamedRegionState::default(),
                );
                committed_instance.last_seen_frame = submission.submitted_frame;
                committed_instance
            })
            .collect::<Vec<_>>()
    };
    let mut streamed_plan_changed = vec![false; streamed_instance_states.len()];
    let mut batches = Vec::with_capacity(submission.streamed_region_replays.len());
    let mut streamed_lifecycle_changed = false;

    for replay in submission.streamed_region_replays.iter() {
        let resident_page_keys = source_resident_page_keys
            .get(replay.source_index as usize)
            .and_then(Option::as_deref)
            .unwrap_or_default();
        let instance = streamed_instance_states
            .get_mut(replay.streamed_instance_index as usize)
            .expect("SSOG replay escaped its dense committed instance table");
        let mut outcomes = Vec::with_capacity(replay.regions.len());

        for (local_index, region) in replay.regions.iter().enumerate() {
            let evidence_index = replay
                .evidence_base
                .checked_add(
                    u32::try_from(local_index)
                        .expect("SSOG local presentation evidence index exceeds u32"),
                )
                .expect("SSOG presentation evidence index exceeds u32");
            let submitted_selected_splats =
                submission.evidence.precomputed_selected_splats[evidence_index as usize];
            let draw_submitted = submitted_selected_splats != 0;
            let committed = instance
                .regions
                .get_mut(region.streamed_region_index as usize)
                .expect("SSOG presentation Region escaped its committed instance");
            if submission
                .submitted_frame
                .saturating_sub(committed.last_seen_frame)
                > STREAMED_INSTANCE_STATE_TTL_FRAMES
            {
                *committed = GaussianCommittedStreamedRegionState::default();
            }
            let had_prior_draw = committed.first_draw_submitted_frame.is_some();
            if draw_submitted && committed.first_draw_submitted_frame.is_none() {
                committed.first_draw_submitted_frame = Some(submission.submitted_frame);
                streamed_lifecycle_changed = true;
            }
            committed.last_seen_frame = submission.submitted_frame;
            let first_draw_submitted_frame = committed.first_draw_submitted_frame;

            let payload_readiness = |payload: Option<StreamedSogPayloadId>| {
                let page_keys = replay.snapshot.as_ref().and_then(|snapshot| {
                    payload.and_then(|payload| {
                        snapshot
                            .payload(payload)
                            .map(|payload| payload.page_keys().as_ref())
                    })
                });
                let cpu_ready = page_keys.is_some();
                let gpu_resident = page_keys.is_some_and(|page_keys| {
                    page_keys
                        .iter()
                        .all(|key| resident_page_keys.binary_search(key).is_ok())
                });
                (cpu_ready, gpu_resident)
            };
            let (_, active_gpu_resident) = payload_readiness(region.active);
            let (desired_cpu_ready, desired_gpu_resident) = payload_readiness(region.desired);
            let (transition_cpu_ready, transition_gpu_resident) =
                payload_readiness(region.transition_target);
            let recovering = had_prior_draw
                && (region.recovering
                    || (region.active.is_none() && region.transition_target.is_some()));
            let lod_settled = region.active.is_some()
                && region.active == region.desired
                && region.transition_target.is_none()
                && !recovering
                && active_gpu_resident;
            let transition_target = region
                .transition_target
                .map(|payload| streamed_payload_representation_key(replay.lod_levels, payload));
            if committed.target != transition_target
                || committed.gpu_resident != transition_gpu_resident
            {
                streamed_plan_changed[replay.streamed_instance_index as usize] = true;
            }
            committed.target = transition_target;
            committed.gpu_resident = transition_gpu_resident;

            let aggregate = source_accumulators
                .get_mut(replay.source_index as usize)
                .expect("SSOG presentation Region escaped its source");
            aggregate.cpu_ready_region_instances = aggregate
                .cpu_ready_region_instances
                .saturating_add(u32::from(desired_cpu_ready));
            aggregate.gpu_resident_region_instances = aggregate
                .gpu_resident_region_instances
                .saturating_add(u32::from(desired_gpu_resident));
            aggregate.draw_submitted_region_instances = aggregate
                .draw_submitted_region_instances
                .saturating_add(u32::from(draw_submitted));
            aggregate.submitted_selected_splats = aggregate
                .submitted_selected_splats
                .saturating_add(submitted_selected_splats);
            aggregate.first_draw_submitted_frame = match (
                aggregate.first_draw_submitted_frame,
                first_draw_submitted_frame,
            ) {
                (Some(current), Some(candidate)) => Some(current.min(candidate)),
                (None, candidate) => candidate,
                (current, None) => current,
            };
            aggregate.lod_settled &= lod_settled;

            let flags = (LAZY_REGION_TRANSITION_CPU_READY * u16::from(transition_cpu_ready))
                | (LAZY_REGION_TRANSITION_GPU_RESIDENT * u16::from(transition_gpu_resident))
                | (LAZY_REGION_DESIRED_CPU_READY * u16::from(desired_cpu_ready))
                | (LAZY_REGION_DESIRED_GPU_RESIDENT * u16::from(desired_gpu_resident))
                | (LAZY_REGION_ACTIVE_GPU_RESIDENT * u16::from(active_gpu_resident))
                | (LAZY_REGION_RECOVERING * u16::from(recovering))
                | (LAZY_REGION_DRAW_SUBMITTED * u16::from(draw_submitted))
                | (LAZY_REGION_LOD_SETTLED * u16::from(lod_settled))
                | (LAZY_REGION_HAS_FIRST_DRAW * u16::from(first_draw_submitted_frame.is_some()));
            outcomes.push(GaussianLazyRegionOutcome {
                first_draw_submitted_frame: first_draw_submitted_frame.unwrap_or_default(),
                flags,
            });
        }

        batches.push(GaussianLazyStreamedRegionBatch {
            source_index: replay.source_index,
            instance: replay.instance_key.node_handle,
            lod_constraint: replay.lod_constraint,
            lod_levels: replay.lod_levels,
            evidence_base: replay.evidence_base,
            regions: Arc::clone(&replay.regions),
            outcomes: outcomes.into(),
        });
    }

    {
        let committed = Arc::make_mut(&mut state.streamed_committed_instances);
        for ((submitted_instance, mut committed_instance), plan_changed) in submission
            .streamed_instances
            .iter()
            .zip(streamed_instance_states)
            .zip(streamed_plan_changed)
        {
            if plan_changed {
                committed_instance.plan_revision = committed_instance
                    .plan_revision
                    .checked_add(1)
                    .expect("SSOG committed plan revision overflowed u64");
            }
            committed.insert(submitted_instance.key, committed_instance);
        }
    }

    let sources = build_streaming_source_stats(state, submission, source_accumulators);

    let region_count = submission.region_count();
    let selected_splats = if submission.evidence.precomputed_selected_splats.is_empty() {
        vec![0; region_count].into()
    } else {
        Arc::clone(&submission.evidence.precomputed_selected_splats)
    };
    let provider = GaussianLazyRegionStatsProvider {
        region_count,
        mgs_regions: mgs_regions.into(),
        selected_splats,
        batches: batches.into(),
    };
    state.presentation_stats = GaussianStreamingPresentationStats {
        submitted_frame: submission.submitted_frame,
        scene_id: submission.scene_id,
        camera_id: submission.camera_id,
        sources: Arc::new(sources),
        regions: GaussianStreamingRegionStatsStorage::lazy(Arc::new(provider)),
    };
    state.streamed_presentation_replay = (!streamed_lifecycle_changed
        && streamed_presentation_replay_topology_is_complete(submission)
        && submission.streamed_region_replays.iter().all(|replay| {
            streamed_replay_source_membership_matches(replay, source_resident_page_keys)
        }))
    .then(|| GaussianCommittedStreamedPresentationReplay {
        submitted_frame: submission.submitted_frame,
        scene_id: submission.scene_id,
        camera_id: submission.camera_id,
        sources: Arc::clone(&submission.sources),
        streamed_instances: Arc::clone(&submission.streamed_instances),
        streamed_region_replays: submission
            .streamed_region_replays
            .iter()
            .map(GaussianCommittedStreamingRegionReplay::from)
            .collect::<Vec<_>>()
            .into(),
        selected_splats: Arc::clone(&submission.evidence.precomputed_selected_splats),
    });
    true
}

impl GaussianWorksetCommitHandle {
    /// Publishes CPU-known workset telemetry and the next adaptive LOD scale.
    /// This handle is cloned before graph nodes borrow the Feature, allowing
    /// the queue-submission boundary to remain transactional without extending
    /// a second mutable Feature borrow across RDG execution.
    pub(crate) fn commit(&self, submission: GaussianWorksetSubmission) {
        let mut state = self.state.lock();
        state.stats = submission.stats;
        #[cfg(feature = "3dgs-sog")]
        if submission.budget_scale_update {
            let key = (submission.stats.scene_id, submission.stats.camera_id);
            let scale_state = state.streamed_budget_scales.entry(key).or_default();
            scale_state.scale = submission.next_budget_scale;
            scale_state.last_seen_epoch = submission.stats.submitted_frame;
        }
    }

    /// Commits renderer-owned MGS Region targets after demand and residency
    /// validation at the queue-submission boundary.
    ///
    /// Physical membership is captured once per source and logical state is
    /// locked once for the whole batch. Large multi-Region MGS frames therefore
    /// avoid two lock acquisitions per completed target transition.
    pub(crate) fn commit_mgs_targets(
        &self,
        commits: &[MgsTargetCommit],
        demand_validity: &[bool],
    ) -> usize {
        assert_eq!(commits.len(), demand_validity.len());
        if commits.is_empty() {
            return 0;
        }

        let mut resident_sources = Vec::new();
        for (commit, demand_valid) in commits.iter().zip(demand_validity) {
            if !*demand_valid
                || commit.page_keys.is_empty()
                || resident_sources.iter().any(
                    |(handle, source_identity, _): &(
                        GaussianAssetHandle,
                        u64,
                        Option<Arc<[GaussianSourcePageKey]>>,
                    )| {
                        *handle == commit.key.handle
                            && *source_identity == commit.key.source_identity
                    },
                )
            {
                continue;
            }
            resident_sources.push((
                commit.key.handle,
                commit.key.source_identity,
                self.residency.source_resident_page_keys_snapshot(
                    commit.key.handle,
                    commit.key.source_identity,
                ),
            ));
        }

        let mut logical = self.mgs_instances.lock();
        let mut retired = Vec::new();
        let mut committed = 0;
        for (commit, demand_valid) in commits.iter().zip(demand_validity) {
            if !*demand_valid {
                continue;
            }
            if !commit.page_keys.is_empty() {
                let closure_is_resident = resident_sources
                    .iter()
                    .find(|(handle, source_identity, _)| {
                        *handle == commit.key.handle
                            && *source_identity == commit.key.source_identity
                    })
                    .and_then(|(_, _, pages)| pages.as_deref())
                    .is_some_and(|pages| {
                        commit
                            .page_keys
                            .iter()
                            .all(|page| pages.binary_search(page).is_ok())
                    });
                if !closure_is_resident {
                    continue;
                }
            }
            let Some(instance) = logical.instances.get_mut(&commit.key) else {
                continue;
            };
            if instance.incarnation != commit.incarnation {
                continue;
            }
            let Some(region) = instance.regions.get_mut(commit.region.index() as usize) else {
                continue;
            };
            let valid = region.target.as_ref().is_some_and(|target| {
                target.generation == commit.generation && target.demand.token() == commit.token
            });
            if !valid {
                continue;
            }
            retired.extend(region.active.take());
            region.active = region.target.take();
            committed += 1;
        }
        drop(logical);
        drop(retired);
        committed
    }

    /// Publishes per-source and per-Region presentation evidence only at the
    /// successful queue-submission boundary.
    pub(crate) fn commit_presentation(&self, submission: &GaussianPresentationSubmission) {
        // Residency is physical-source state, not Region state. Snapshot each
        // source once so neither SSOG nor MGS locks and probes the domain for
        // every demanded Region closure. The domain reuses a versioned sorted
        // Arc until physical membership actually changes.
        let source_resident_page_keys = submission
            .sources
            .iter()
            .map(|source| {
                self.residency
                    .source_resident_page_keys_snapshot(source.handle, source.source_identity)
            })
            .collect::<Vec<_>>();
        let evidence = (submission.evidence.execution_region_count != 0)
            .then(|| submission.evidence.submitted_selected_splats.lock());
        let radial_view_coverage_stats = radial_view_coverage_stats(
            submission,
            evidence.as_deref().map(Vec::as_slice).unwrap_or_default(),
        );
        let mut logical = (!submission.regions.is_empty()).then(|| self.mgs_instances.lock());
        let mut state = self.state.lock();
        state.radial_view_coverage_stats = radial_view_coverage_stats;
        #[cfg(feature = "3dgs-sog")]
        let can_replay_committed_presentation = state
            .streamed_presentation_replay
            .as_ref()
            .is_some_and(|cached| {
                state.presentation_stats.submitted_frame == cached.submitted_frame
                    && streamed_presentation_replay_matches(
                        cached,
                        submission,
                        &source_resident_page_keys,
                    )
                    && submission.streamed_region_replays.iter().all(|replay| {
                        if !replay.committed_state_live {
                            return false;
                        }
                        let Some(instance_submission) = submission
                            .streamed_instances
                            .get(replay.streamed_instance_index as usize)
                        else {
                            return false;
                        };
                        let Some(committed) = state
                            .streamed_committed_instances
                            .get(&instance_submission.key)
                        else {
                            return false;
                        };
                        committed.plan_revision == replay.committed_plan_revision
                            && committed.regions.len() == instance_submission.region_count as usize
                            && submission
                                .submitted_frame
                                .saturating_sub(committed.last_seen_frame)
                                <= STREAMED_INSTANCE_STATE_TTL_FRAMES
                    })
            });
        #[cfg(feature = "3dgs-sog")]
        if can_replay_committed_presentation {
            let committed = Arc::make_mut(&mut state.streamed_committed_instances);
            if submission.submitted_frame.is_multiple_of(64) {
                committed.retain(|_, instance| {
                    submission
                        .submitted_frame
                        .saturating_sub(instance.last_seen_frame)
                        <= STREAMED_INSTANCE_STATE_TTL_FRAMES
                });
            }
            for replay in submission.streamed_region_replays.iter() {
                let instance_submission =
                    &submission.streamed_instances[replay.streamed_instance_index as usize];
                let instance = committed
                    .get_mut(&instance_submission.key)
                    .expect("cached SSOG commit replay lost its committed instance");
                instance.last_seen_frame = submission.submitted_frame;
                match instance.replay_freshness.as_mut() {
                    Some(freshness) if Arc::ptr_eq(&freshness.regions, &replay.regions) => {
                        freshness.last_seen_frame = submission.submitted_frame;
                    }
                    _ => {
                        instance.replay_freshness =
                            Some(GaussianCommittedStreamedReplayFreshness {
                                regions: Arc::clone(&replay.regions),
                                last_seen_frame: submission.submitted_frame,
                            });
                    }
                }
            }
            let cached = state
                .streamed_presentation_replay
                .as_mut()
                .expect("validated SSOG commit replay disappeared");
            cached.submitted_frame = submission.submitted_frame;
            state.presentation_stats = GaussianStreamingPresentationStats {
                submitted_frame: submission.submitted_frame,
                scene_id: submission.scene_id,
                camera_id: submission.camera_id,
                sources: Arc::clone(&state.presentation_stats.sources),
                regions: Arc::clone(&state.presentation_stats.regions),
            };
            return;
        }
        #[cfg(feature = "3dgs-sog")]
        {
            state.streamed_presentation_replay = None;
        }
        let executed_selected_splats = evidence
            .as_ref()
            .map(|evidence| evidence.as_slice())
            .unwrap_or_default();
        if commit_dense_streaming_presentation(
            &mut state,
            logical.as_deref_mut(),
            submission,
            &source_resident_page_keys,
            executed_selected_splats,
        ) {
            return;
        }
        drop(logical);
        // Only malformed or test-only synthetic topologies reach the generic
        // defensive path. Its hash timeline is collected lazily and is absent from
        // production MGS, SSOG, and mixed steady-state commits.
        if submission.submitted_frame.is_multiple_of(64) {
            state.presentation_timelines.retain(|_, timeline| {
                submission
                    .submitted_frame
                    .saturating_sub(timeline.last_seen_frame)
                    <= MGS_INSTANCE_STATE_TTL_FRAMES
            });
        }
        #[cfg(feature = "3dgs-sog")]
        let mut streamed_instance_states = {
            let committed = Arc::make_mut(&mut state.streamed_committed_instances);
            if submission.submitted_frame.is_multiple_of(64) {
                committed.retain(|_, instance| {
                    submission
                        .submitted_frame
                        .saturating_sub(instance.last_seen_frame)
                        <= STREAMED_INSTANCE_STATE_TTL_FRAMES
                });
            }
            submission
                .streamed_instances
                .iter()
                .map(|instance| {
                    let mut committed_instance =
                        committed.remove(&instance.key).unwrap_or_default();
                    materialize_streamed_replay_freshness(&mut committed_instance);
                    committed_instance.regions.resize(
                        instance.region_count as usize,
                        GaussianCommittedStreamedRegionState::default(),
                    );
                    committed_instance.last_seen_frame = submission.submitted_frame;
                    committed_instance
                })
                .collect::<Vec<_>>()
        };
        #[cfg(feature = "3dgs-sog")]
        let mut streamed_plan_changed = vec![false; streamed_instance_states.len()];

        let submission_region_count = submission.region_count();
        let mut regions = GaussianStreamingRegionStatsStorage::reusable_vec(
            &mut state.presentation_stats.regions,
            submission_region_count,
        );
        let mut sources = reusable_snapshot_vec(
            &mut state.presentation_stats.sources,
            submission.sources.len(),
        );
        let mut source_accumulators =
            vec![GaussianStreamingSourceAccumulator::default(); submission.sources.len()];
        #[cfg(feature = "3dgs-sog")]
        let mut streamed_lifecycle_changed = false;
        #[cfg(feature = "3dgs-sog")]
        let submitted_regions = submission.region_views();
        #[cfg(not(feature = "3dgs-sog"))]
        let submitted_regions = submission
            .regions
            .iter()
            .map(GaussianStreamingRegionView::direct);
        for region in submitted_regions {
            let executed_selected_splats = evidence
                .as_deref()
                .and_then(|evidence| evidence.get(region.evidence_index as usize))
                .copied()
                .unwrap_or_default();
            let submitted_selected_splats = submission
                .evidence
                .precomputed_selected_splats
                .get(region.evidence_index as usize)
                .copied()
                .unwrap_or_default()
                .saturating_add(executed_selected_splats);
            let draw_submitted = submitted_selected_splats != 0;
            let timeline_key = region.timeline_key();
            let lod_constraint = region.lod_constraint();
            let authored_representation_count = region.authored_representation_count();
            let active = region.active();
            let desired = region.desired();
            let transition_target = region.transition_target();
            let transition_cpu_ready = region.transition_cpu_ready();
            let transition_page_keys = region.transition_page_keys();
            let desired_cpu_ready = region.desired_cpu_ready();
            let desired_page_keys = region.desired_page_keys();
            let active_page_keys = region.active_page_keys();
            #[cfg(feature = "3dgs-sog")]
            let mut streamed_region_state =
                (region.streamed_instance_index != u32::MAX).then(|| {
                    streamed_instance_states
                        .get_mut(region.streamed_instance_index as usize)
                        .and_then(|instance| {
                            instance
                                .regions
                                .get_mut(region.streamed_region_index() as usize)
                        })
                        .expect("SSOG presentation Region escaped its committed instance")
                });
            #[cfg(feature = "3dgs-sog")]
            let (had_prior_draw, first_draw_submitted_frame) =
                if let Some(committed) = streamed_region_state.as_deref_mut() {
                    if submission
                        .submitted_frame
                        .saturating_sub(committed.last_seen_frame)
                        > STREAMED_INSTANCE_STATE_TTL_FRAMES
                    {
                        *committed = GaussianCommittedStreamedRegionState::default();
                    }
                    let had_prior_draw = committed.first_draw_submitted_frame.is_some();
                    if draw_submitted && committed.first_draw_submitted_frame.is_none() {
                        committed.first_draw_submitted_frame = Some(submission.submitted_frame);
                        streamed_lifecycle_changed = true;
                    }
                    committed.last_seen_frame = submission.submitted_frame;
                    (had_prior_draw, committed.first_draw_submitted_frame)
                } else {
                    committed_presentation_timeline(
                        &mut state.presentation_timelines,
                        timeline_key,
                        submission.submitted_frame,
                        draw_submitted,
                    )
                };
            #[cfg(not(feature = "3dgs-sog"))]
            let (had_prior_draw, first_draw_submitted_frame) = committed_presentation_timeline(
                &mut state.presentation_timelines,
                timeline_key,
                submission.submitted_frame,
                draw_submitted,
            );
            let resident_page_keys = source_resident_page_keys
                .get(region.source_index as usize)
                .and_then(Option::as_ref);
            let closure_is_resident = |page_keys: &[GaussianSourcePageKey]| {
                if page_keys.is_empty() {
                    true
                } else {
                    resident_page_keys.is_some_and(|resident| {
                        page_keys
                            .iter()
                            .all(|key| resident.binary_search(key).is_ok())
                    })
                }
            };
            let active_gpu_resident =
                active.is_some() && active_page_keys.is_some_and(&closure_is_resident);
            let desired_gpu_resident = desired.is_some()
                && desired_cpu_ready
                && desired_page_keys.is_some_and(&closure_is_resident);
            let transition_gpu_resident = transition_target.is_some()
                && transition_cpu_ready
                && transition_page_keys.is_some_and(&closure_is_resident);
            let recovering = had_prior_draw
                && (region.recovering() || (active.is_none() && transition_target.is_some()));
            let lod_settled = active.is_some()
                && active == desired
                && transition_target.is_none()
                && !recovering
                && active_gpu_resident;
            #[cfg(feature = "3dgs-sog")]
            if let Some(committed) = streamed_region_state {
                if committed.target != transition_target
                    || committed.gpu_resident != transition_gpu_resident
                {
                    streamed_plan_changed[region.streamed_instance_index as usize] = true;
                }
                committed.target = transition_target;
                committed.gpu_resident = transition_gpu_resident;
            }
            let region_stats = GaussianStreamingRegionStats {
                source_index: region.source_index,
                instance: timeline_key.node_handle,
                region: timeline_key.region,
                lod_constraint,
                authored_representation_count,
                active,
                desired,
                transition_target,
                transition_cpu_ready,
                transition_gpu_resident,
                desired_cpu_ready,
                desired_gpu_resident,
                active_gpu_resident,
                recovering,
                draw_submitted,
                submitted_selected_splats,
                first_draw_submitted_frame,
                lod_settled,
            };
            let source_accumulator = source_accumulators
                .get_mut(region.source_index as usize)
                .expect("Gaussian presentation Region escaped its source");
            source_accumulator.cpu_ready_region_instances = source_accumulator
                .cpu_ready_region_instances
                .saturating_add(u32::from(region_stats.desired_cpu_ready));
            source_accumulator.gpu_resident_region_instances = source_accumulator
                .gpu_resident_region_instances
                .saturating_add(u32::from(region_stats.desired_gpu_resident));
            source_accumulator.draw_submitted_region_instances = source_accumulator
                .draw_submitted_region_instances
                .saturating_add(u32::from(region_stats.draw_submitted));
            source_accumulator.recovering_region_instances = source_accumulator
                .recovering_region_instances
                .saturating_add(u32::from(region_stats.recovering));
            source_accumulator.submitted_selected_splats = source_accumulator
                .submitted_selected_splats
                .saturating_add(region_stats.submitted_selected_splats);
            source_accumulator.first_draw_submitted_frame = match (
                source_accumulator.first_draw_submitted_frame,
                region_stats.first_draw_submitted_frame,
            ) {
                (Some(current), Some(candidate)) => Some(current.min(candidate)),
                (None, candidate) => candidate,
                (current, None) => current,
            };
            source_accumulator.lod_settled &= region_stats.lod_settled;
            regions.push(region_stats);
        }
        #[cfg(feature = "3dgs-sog")]
        {
            let committed = Arc::make_mut(&mut state.streamed_committed_instances);
            for ((submission, mut committed_instance), plan_changed) in submission
                .streamed_instances
                .iter()
                .zip(streamed_instance_states)
                .zip(streamed_plan_changed)
            {
                if plan_changed {
                    committed_instance.plan_revision = committed_instance
                        .plan_revision
                        .checked_add(1)
                        .expect("SSOG committed plan revision overflowed u64");
                }
                committed.insert(submission.key, committed_instance);
            }
        }
        drop(evidence);

        for (source, aggregate) in submission.sources.iter().zip(source_accumulators) {
            sources.push(GaussianStreamingSourceStats {
                handle: source.handle,
                source_identity: source.source_identity,
                kind: source.kind,
                demanded_region_instances: source.region_count,
                cpu_ready_region_instances: aggregate.cpu_ready_region_instances,
                gpu_resident_region_instances: aggregate.gpu_resident_region_instances,
                draw_submitted_region_instances: aggregate.draw_submitted_region_instances,
                recovering_region_instances: aggregate.recovering_region_instances,
                submitted_selected_splats: aggregate.submitted_selected_splats,
                first_draw_submitted_frame: aggregate.first_draw_submitted_frame,
                lod_settled: source.region_count != 0 && aggregate.lod_settled,
                region_start: source.region_start,
                region_count: source.region_count,
            });
        }
        #[cfg(feature = "3dgs-sog")]
        let streamed_presentation_replay = (!streamed_lifecycle_changed
            && streamed_presentation_replay_topology_is_complete(submission)
            && submission.streamed_region_replays.iter().all(|replay| {
                streamed_replay_source_membership_matches(replay, &source_resident_page_keys)
            }))
        .then(|| GaussianCommittedStreamedPresentationReplay {
            submitted_frame: submission.submitted_frame,
            scene_id: submission.scene_id,
            camera_id: submission.camera_id,
            sources: Arc::clone(&submission.sources),
            streamed_instances: Arc::clone(&submission.streamed_instances),
            streamed_region_replays: submission
                .streamed_region_replays
                .iter()
                .map(GaussianCommittedStreamingRegionReplay::from)
                .collect::<Vec<_>>()
                .into(),
            selected_splats: Arc::clone(&submission.evidence.precomputed_selected_splats),
        });
        state.presentation_stats = GaussianStreamingPresentationStats {
            submitted_frame: submission.submitted_frame,
            scene_id: submission.scene_id,
            camera_id: submission.camera_id,
            sources: Arc::new(sources),
            regions: GaussianStreamingRegionStatsStorage::eager(regions),
        };
        #[cfg(feature = "3dgs-sog")]
        {
            state.streamed_presentation_replay = streamed_presentation_replay;
        }
    }
}

#[cfg(feature = "rdg_bench_support")]
const GAUSSIAN_VISIBLE_READBACK_SLOTS: usize = 4;
#[cfg(feature = "rdg_bench_support")]
const GAUSSIAN_VISIBLE_READBACK_WORKSETS: usize = 1;
#[cfg(feature = "rdg_bench_support")]
const GAUSSIAN_VISIBLE_READBACK_SIZE: u64 =
    (GAUSSIAN_VISIBLE_READBACK_WORKSETS * std::mem::size_of::<u32>()) as u64;

#[cfg(feature = "rdg_bench_support")]
struct GaussianVisibleReadbackSlot {
    buffer: wgpu::Buffer,
    stats: GaussianWorksetStats,
    sample_sequence: u64,
    workset_count: u32,
    encoded: bool,
}

#[cfg(feature = "rdg_bench_support")]
struct GaussianVisibleReadbackState {
    available: Vec<GaussianVisibleReadbackSlot>,
    latest: Option<GaussianWorksetStats>,
    latest_sample_sequence: Option<u64>,
    next_sample_sequence: u64,
    dropped_samples: u64,
    map_errors: u64,
}

#[cfg(feature = "rdg_bench_support")]
struct GaussianVisibleReadbackRecorder {
    state: Arc<Mutex<GaussianVisibleReadbackState>>,
}

#[cfg(feature = "rdg_bench_support")]
impl GaussianVisibleReadbackRecorder {
    fn new(device: &wgpu::Device) -> Self {
        let mut available = Vec::with_capacity(GAUSSIAN_VISIBLE_READBACK_SLOTS);
        for _ in 0..GAUSSIAN_VISIBLE_READBACK_SLOTS {
            available.push(GaussianVisibleReadbackSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Gaussian Visible Count Readback"),
                    size: GAUSSIAN_VISIBLE_READBACK_SIZE,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                stats: GaussianWorksetStats::default(),
                sample_sequence: 0,
                workset_count: 0,
                encoded: false,
            });
        }
        Self {
            state: Arc::new(Mutex::new(GaussianVisibleReadbackState {
                available,
                latest: None,
                latest_sample_sequence: None,
                next_sample_sequence: 0,
                dropped_samples: 0,
                map_errors: 0,
            })),
        }
    }

    fn begin_sample(
        &self,
        interval: u64,
        stats: GaussianWorksetStats,
    ) -> Option<GaussianVisibleReadbackSample> {
        if interval == 0
            || !stats.submitted_frame.is_multiple_of(interval)
            || stats.workset_count == 0
        {
            return None;
        }
        debug_assert!(stats.workset_count as usize <= GAUSSIAN_VISIBLE_READBACK_WORKSETS);
        let mut shared = self.state.lock();
        let Some(mut slot) = shared.available.pop() else {
            shared.dropped_samples = shared.dropped_samples.saturating_add(1);
            return None;
        };
        slot.sample_sequence = shared.next_sample_sequence;
        shared.next_sample_sequence = shared
            .next_sample_sequence
            .checked_add(1)
            .expect("Gaussian visible sample sequence exhausted u64");
        slot.stats = stats;
        slot.workset_count = stats.workset_count;
        slot.encoded = false;
        drop(shared);
        Some(GaussianVisibleReadbackSample {
            inner: Arc::new(GaussianVisibleReadbackSampleInner {
                state: Arc::clone(&self.state),
                slot: Mutex::new(Some(slot)),
            }),
        })
    }

    fn latest(&self) -> Option<GaussianWorksetStats> {
        self.state.lock().latest
    }

    fn diagnostics(&self) -> GaussianVisibleWorksetDiagnostics {
        let state = self.state.lock();
        GaussianVisibleWorksetDiagnostics {
            latest: state.latest,
            dropped_samples: state.dropped_samples,
            map_errors: state.map_errors,
        }
    }
}

#[cfg(feature = "rdg_bench_support")]
struct GaussianVisibleReadbackSampleInner {
    state: Arc<Mutex<GaussianVisibleReadbackState>>,
    slot: Mutex<Option<GaussianVisibleReadbackSlot>>,
}

#[cfg(feature = "rdg_bench_support")]
impl Drop for GaussianVisibleReadbackSampleInner {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.get_mut().take() {
            self.state.lock().available.push(slot);
        }
    }
}

#[cfg(feature = "rdg_bench_support")]
#[derive(Clone)]
pub(crate) struct GaussianVisibleReadbackSample {
    inner: Arc<GaussianVisibleReadbackSampleInner>,
}

#[cfg(feature = "rdg_bench_support")]
impl GaussianVisibleReadbackSample {
    fn encode(
        &self,
        ctx: &ExecuteContext,
        encoder: &mut wgpu::CommandEncoder,
        worksets: &[GaussianViewWorksetComputeState],
    ) {
        let mut slot_guard = self.inner.slot.lock();
        let slot = slot_guard
            .as_mut()
            .expect("Gaussian visible-count sample was mapped before execute");
        debug_assert_eq!(slot.workset_count as usize, worksets.len());
        for (index, workset) in worksets.iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                ctx.get_buffer(workset.buffers.sort_infos_buf),
                0,
                &slot.buffer,
                (index * std::mem::size_of::<u32>()) as u64,
                std::mem::size_of::<u32>() as u64,
            );
        }
        slot.encoded = true;
    }

    pub(crate) fn map_after_submit(&self) {
        let Some(mut slot) = self.inner.slot.lock().take() else {
            return;
        };
        let state = Arc::clone(&self.inner.state);
        if !slot.encoded {
            let mut shared = state.lock();
            shared.dropped_samples = shared.dropped_samples.saturating_add(1);
            slot.workset_count = 0;
            shared.available.push(slot);
            return;
        }
        slot.encoded = false;
        let byte_size = u64::from(slot.workset_count) * std::mem::size_of::<u32>() as u64;
        let readback = slot.buffer.clone();
        readback
            .slice(0..byte_size)
            .map_async(wgpu::MapMode::Read, move |result| {
                let mut shared = state.lock();
                if result.is_ok() {
                    let mapped = slot.buffer.slice(0..byte_size).get_mapped_range();
                    let counts = bytemuck::cast_slice::<u8, u32>(&mapped);
                    slot.stats.visible_splats =
                        Some(counts.iter().map(|&count| u64::from(count)).sum::<u64>());
                    drop(mapped);
                    slot.buffer.unmap();
                    if shared
                        .latest_sample_sequence
                        .is_none_or(|latest| latest < slot.sample_sequence)
                    {
                        shared.latest = Some(slot.stats);
                        shared.latest_sample_sequence = Some(slot.sample_sequence);
                    }
                } else {
                    shared.map_errors = shared.map_errors.saturating_add(1);
                    // wgpu-core has already returned the native map state to
                    // Idle, but wgpu's public API map context retains the
                    // requested range after a failed callback. Calling unmap
                    // would therefore report NotMapped, while reusing the
                    // handle would panic as already mapped. Retire this rare
                    // failed slot; diagnostics make the shrinking ring and
                    // map error fail-closed in benchmark gates.
                    return;
                }
                slot.workset_count = 0;
                shared.available.push(slot);
            });
    }
}

impl GaussianWorksetSubmission {
    pub(crate) fn empty(submitted_frame: u64, scene_id: u32, camera_id: u128) -> Self {
        Self {
            stats: GaussianWorksetStats {
                submitted_frame,
                scene_id,
                camera_id,
                ..GaussianWorksetStats::default()
            },
            #[cfg(feature = "3dgs-sog")]
            next_budget_scale: 1.0,
            #[cfg(feature = "3dgs-sog")]
            budget_scale_update: false,
        }
    }

    fn reference_only(
        submitted_frame: u64,
        scene_id: u32,
        camera_id: u128,
        reference_splats: u64,
        device_capacity: u32,
    ) -> Self {
        let mut submission = Self::empty(submitted_frame, scene_id, camera_id);
        submission.stats.reference_splats = reference_splats;
        submission.stats.capacity_splats = u64::from(device_capacity);
        submission
    }

    fn from_worksets(
        submitted_frame: u64,
        scene_id: u32,
        camera_id: u128,
        worksets: &[GaussianViewWorksetPlan],
        #[cfg(feature = "3dgs-sog")] next_budget_scale: f32,
        #[cfg(feature = "3dgs-sog")] budget_scale_update: bool,
    ) -> Self {
        debug_assert!(
            worksets.len() <= 1,
            "the Gaussian path submits at most one view-domain workset"
        );
        let mut submission = Self::empty(submitted_frame, scene_id, camera_id);
        #[cfg(feature = "3dgs-sog")]
        {
            submission.next_budget_scale = next_budget_scale;
            submission.budget_scale_update = budget_scale_update;
        }

        submission.stats.workset_count =
            u32::try_from(worksets.len()).expect("Gaussian view-workset count exceeds u32");
        if let Some(workset) = worksets.first() {
            let selected = u64::from(workset.active_capacity);
            let preserve_selected = u64::from(workset.preserve_capacity);
            submission.stats.reference_splats = workset.reference_count;
            submission.stats.candidate_splats = workset.candidate_count;
            submission.stats.preserve_selected_splats = preserve_selected;
            submission.stats.refilled_splats = selected.saturating_sub(preserve_selected);
            submission.stats.selected_splats = selected;
            submission.stats.capacity_splats = u64::from(workset.device_capacity);
            // The portable sorter allocates exact key ranges and bounds-checks
            // inactive lanes in its final workgroup, so it has no padded slots.
            submission.stats.radix_sort_padding_splats = 0;
            submission.stats.dropped_splats = workset.candidate_count.saturating_sub(selected);
        }
        submission
    }
}

#[derive(Clone)]
struct ReusableGaussianTable {
    identity: GaussianSharedTableIdentity,
    buffer: Arc<Tracked<wgpu::Buffer>>,
    size: u64,
}

struct GaussianReusableTableRegistryEntry {
    identity: GaussianSharedTableIdentity,
    reference_count: usize,
    reusable: Option<ReusableGaussianTable>,
}

/// Frame-local shared-table registry addressed first by dense asset index and
/// then by a tiny sorted native identity table. Typical MGS assets have one SH
/// table, so lookup is a single comparison without hashing or allocation.
struct GaussianReusableTableRegistry {
    by_asset: Vec<Vec<GaussianReusableTableRegistryEntry>>,
}

impl GaussianReusableTableRegistry {
    fn new(asset_count: usize) -> Self {
        Self {
            by_asset: (0..asset_count).map(|_| Vec::new()).collect(),
        }
    }

    const fn identity_key(identity: GaussianSharedTableIdentity) -> (usize, u64) {
        (identity.source_kind.index(), identity.table_identity)
    }

    fn entry_index(
        entries: &[GaussianReusableTableRegistryEntry],
        identity: GaussianSharedTableIdentity,
    ) -> Result<usize, usize> {
        entries.binary_search_by_key(&Self::identity_key(identity), |entry| {
            Self::identity_key(entry.identity)
        })
    }

    fn observe(
        &mut self,
        asset_index: u32,
        identity: GaussianSharedTableIdentity,
        count_reference: bool,
    ) {
        let entries = &mut self.by_asset[asset_index as usize];
        match Self::entry_index(entries, identity) {
            Ok(index) => {
                if count_reference {
                    entries[index].reference_count =
                        entries[index].reference_count.saturating_add(1);
                }
            }
            Err(index) => entries.insert(
                index,
                GaussianReusableTableRegistryEntry {
                    identity,
                    reference_count: usize::from(count_reference),
                    reusable: None,
                },
            ),
        }
    }

    fn should_probe(&self, asset_index: u32, identity: GaussianSharedTableIdentity) -> bool {
        let entries = &self.by_asset[asset_index as usize];
        Self::entry_index(entries, identity).is_ok_and(|index| {
            entries[index].reference_count >= 2 && entries[index].reusable.is_none()
        })
    }

    fn reusable(
        &self,
        asset_index: u32,
        identity: GaussianSharedTableIdentity,
    ) -> Option<ReusableGaussianTable> {
        let entries = self.by_asset.get(asset_index as usize)?;
        let index = Self::entry_index(entries, identity).ok()?;
        entries[index].reusable.clone()
    }

    fn install(
        &mut self,
        asset_index: u32,
        identity: GaussianSharedTableIdentity,
        reusable: ReusableGaussianTable,
    ) {
        let entries = &mut self.by_asset[asset_index as usize];
        let index = match Self::entry_index(entries, identity) {
            Ok(index) => index,
            Err(index) => {
                entries.insert(
                    index,
                    GaussianReusableTableRegistryEntry {
                        identity,
                        reference_count: 0,
                        reusable: None,
                    },
                );
                index
            }
        };
        if entries[index].reusable.is_none() {
            entries[index].reusable = Some(reusable);
        }
    }
}

#[inline]
const fn gaussian_warm_batch_preserves_request_accounting(
    streamed: bool,
    fully_resident: bool,
) -> bool {
    streamed || !fully_resident
}

fn gaussian_page_upload_request(
    frame_asset: &GaussianFrameAsset,
    plan: &GaussianPageDispatchPlan,
    device_limits: &wgpu::Limits,
    table_binding_limit: u64,
    reusable_tables: &GaussianReusableTableRegistry,
) -> Result<(Option<ReusableGaussianTable>, u64), GaussianGpuPageCreationError> {
    let asset = dispatch_source_asset(frame_asset, plan);
    if plan.batched {
        return Ok((None, GaussianComputeResources::batched_upload_bytes(asset)));
    }

    let source_page = dispatch_source_page(frame_asset, plan);
    #[cfg(feature = "3dgs-sog")]
    if frame_asset.stream.is_none() && frame_asset.mgs.is_none() {
        assert_eq!(
            GaussianSourcePageKey::from(source_page.id()),
            plan.source_page_key
        );
    }
    #[cfg(not(feature = "3dgs-sog"))]
    if frame_asset.mgs.is_none() {
        assert_eq!(
            GaussianSourcePageKey::from(source_page.id()),
            plan.source_page_key
        );
    }
    let reusable_table =
        GaussianComputeResources::shared_table_identity(table_binding_limit, source_page)
            .and_then(|identity| reusable_tables.reusable(plan.asset_index, identity));
    GaussianComputeResources::validate_codebook_q16_gpu_buffer_limits(
        device_limits,
        source_page,
        reusable_table.is_some(),
    )?;
    let upload_bytes = GaussianComputeResources::page_upload_upper_bound(
        table_binding_limit,
        source_page,
        reusable_table.is_some(),
    );
    Ok((reusable_table, upload_bytes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GaussianGpuSourceBufferKind {
    Points,
    Tables,
}

impl std::fmt::Display for GaussianGpuSourceBufferKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Points => "point",
            Self::Tables => "table",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GaussianGpuPageCreationError {
    ExceedsMaxBufferSize {
        buffer: GaussianGpuSourceBufferKind,
        required_bytes: u64,
        max_buffer_size: u64,
    },
    ExceedsMaxStorageBufferBindingSize {
        buffer: GaussianGpuSourceBufferKind,
        required_bytes: u64,
        max_storage_buffer_binding_size: u64,
    },
}

impl std::fmt::Display for GaussianGpuPageCreationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::ExceedsMaxBufferSize {
                buffer,
                required_bytes,
                max_buffer_size,
            } => write!(
                formatter,
                "Gaussian Codebook-Q16 {buffer} buffer requires {required_bytes} bytes, exceeding device max_buffer_size {max_buffer_size}"
            ),
            Self::ExceedsMaxStorageBufferBindingSize {
                buffer,
                required_bytes,
                max_storage_buffer_binding_size,
            } => write!(
                formatter,
                "Gaussian Codebook-Q16 {buffer} buffer requires {required_bytes} bytes, exceeding device max_storage_buffer_binding_size {max_storage_buffer_binding_size}"
            ),
        }
    }
}

impl std::error::Error for GaussianGpuPageCreationError {}

fn validate_gaussian_storage_buffer_limit(
    limits: &wgpu::Limits,
    buffer: GaussianGpuSourceBufferKind,
    required_bytes: u64,
) -> Result<(), GaussianGpuPageCreationError> {
    if required_bytes > limits.max_buffer_size {
        return Err(GaussianGpuPageCreationError::ExceedsMaxBufferSize {
            buffer,
            required_bytes,
            max_buffer_size: limits.max_buffer_size,
        });
    }
    if required_bytes > limits.max_storage_buffer_binding_size {
        return Err(
            GaussianGpuPageCreationError::ExceedsMaxStorageBufferBindingSize {
                buffer,
                required_bytes,
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            },
        );
    }
    Ok(())
}

pub(crate) struct GaussianExtract {
    assets: Vec<GaussianFrameAsset>,
    worksets: Vec<GaussianViewWorksetPlan>,
    plans: Vec<GaussianInstancePlan>,
    page_plans: Vec<GaussianPageDispatchPlan>,
    compositing_domain: GaussianCompositingDomain,
    sort_config: GaussianSortConfig,
    page_dispatch_stride: u64,
    residency_request_epoch: u64,
    workset_submission: GaussianWorksetSubmission,
    presentation_submission: GaussianPresentationSubmission,
    mgs_target_commits: Vec<MgsTargetCommit>,
    pick_sample: Option<GaussianPickSample>,
    #[cfg(feature = "rdg_bench_support")]
    visible_sample: Option<GaussianVisibleReadbackSample>,
}

impl GaussianExtract {
    #[must_use]
    pub(crate) const fn workset_submission(&self) -> GaussianWorksetSubmission {
        self.workset_submission
    }

    #[must_use]
    pub(crate) const fn has_gpu_work(&self) -> bool {
        !self.worksets.is_empty() || !self.page_plans.is_empty()
    }

    #[must_use]
    pub(crate) fn mgs_target_commits(&self) -> &[MgsTargetCommit] {
        &self.mgs_target_commits
    }

    #[must_use]
    pub(crate) fn presentation_submission(&self) -> GaussianPresentationSubmission {
        self.presentation_submission.clone()
    }

    #[cfg(feature = "rdg_bench_support")]
    #[must_use]
    pub(crate) fn visible_sample(&self) -> Option<GaussianVisibleReadbackSample> {
        self.visible_sample.clone()
    }
}

#[cfg(test)]
impl GaussianExtract {
    pub(crate) fn asset_count(&self) -> usize {
        self.assets.len()
    }

    pub(crate) fn plan_asset_indices(&self) -> Vec<u32> {
        self.plans.iter().map(|plan| plan.asset_index).collect()
    }

    pub(crate) fn asset_version(&self, index: usize) -> u32 {
        self.assets[index].version
    }
}

#[derive(Clone, Copy)]
struct GaussianPickSnapshot {
    sample: FrameOwnerId<GaussianPickSample>,
    settings: GpuPickSettings,
}

#[derive(Clone, Copy)]
pub(crate) struct GaussianSnapshot<'a> {
    batch: GaussianFrameBatchId,
    worksets: &'a [GaussianViewWorksetPlan],
    plans: &'a [GaussianInstancePlan],
    page_plans: &'a [GaussianPageDispatchPlan],
    compositing_domain: GaussianCompositingDomain,
    sort_config: GaussianSortConfig,
    page_dispatch_stride: u64,
    residency_request_epoch: u64,
    presentation_evidence: FrameOwnerId<Arc<GaussianPresentationAttemptEvidence>>,
    global_state_key: GlobalStateKey,
    pick_sample: Option<GaussianPickSnapshot>,
    #[cfg(feature = "rdg_bench_support")]
    visible_sample: Option<FrameOwnerId<GaussianVisibleReadbackSample>>,
}

impl GaussianSnapshot<'_> {
    #[must_use]
    pub(crate) const fn has_worksets(self) -> bool {
        !self.worksets.is_empty()
    }

    #[must_use]
    pub(crate) const fn batch_id(self) -> GaussianFrameBatchId {
        self.batch
    }
}

#[derive(Clone, Copy)]
struct GaussianViewWorksetBuffers {
    splat_buf: BufferNodeId,
    sort_infos_buf: BufferNodeId,
    sort_dispatch_buf: BufferNodeId,
    sort_internal_buf: BufferNodeId,
    sort_depths_a_buf: BufferNodeId,
    sort_depths_b_buf: BufferNodeId,
    sort_indices_a_buf: BufferNodeId,
    sort_indices_b_buf: BufferNodeId,
    draw_indirect_buf: BufferNodeId,
    sort_layout: SortBufferLayout,
    sort_infos_init: GpuSortInfos,
    draw_indirect_init: GpuDrawIndirect,
}

#[derive(Clone, Copy)]
struct GaussianViewWorksetComputeState {
    buffers: GaussianViewWorksetBuffers,
    plan: GaussianViewWorksetPlan,
    preprocess_bg2: Option<PreparedBindGroupId>,
    sort_bg_a_to_b: Option<PreparedBindGroupId>,
    sort_bg_b_to_a: Option<PreparedBindGroupId>,
}

#[derive(Clone, Copy)]
struct GaussianInstanceComputeState {
    plan: GaussianInstancePlan,
    render_settings_buf: BufferNodeId,
    preprocess_bg3: Option<PreparedBindGroupId>,
}

#[derive(Clone, Copy)]
struct PageComputeState {
    plan: GaussianPageDispatchPlan,
    dispatch_dynamic_offset: u32,
    preprocess_bg1: Option<PreparedBindGroupId>,
}

/// Orders residency requests without changing the instance-contiguous page
/// layout consumed by compute dispatch. Rendered pages retain their existing
/// priority and stable order. Pure prefetch pages then take one turn per source
/// so one large streamed asset cannot consume the complete per-attempt upload
/// budget before another visible source gets its first page. The first source
/// rotates by frame epoch so a repeatedly failing Page cannot permanently own
/// the first speculative reservation.
fn gaussian_residency_request_order(
    requests: impl IntoIterator<Item = (usize, u32, bool)>,
    source_count: usize,
    round_robin_epoch: u64,
) -> Vec<usize> {
    const NONE: usize = usize::MAX;

    #[derive(Clone, Copy)]
    struct PrefetchBucket {
        head: usize,
        tail: usize,
    }

    #[derive(Clone, Copy)]
    struct PrefetchRequest {
        page_index: usize,
        next: usize,
    }

    let requests = requests.into_iter();
    let (lower_bound, upper_bound) = requests.size_hint();
    let request_capacity = upper_bound.unwrap_or(lower_bound);
    let mut ordered = Vec::with_capacity(request_capacity);
    let mut prefetch_requests: Vec<PrefetchRequest> = Vec::new();
    let mut prefetch_buckets = Vec::new();
    let mut prefetch_source_order = Vec::new();
    for (page_index, source_index, prefetch) in requests {
        if !prefetch {
            ordered.push(page_index);
            continue;
        }
        if prefetch_buckets.is_empty() {
            prefetch_requests.reserve(request_capacity.saturating_sub(ordered.len()));
            prefetch_source_order.reserve(source_count);
            prefetch_buckets = vec![
                PrefetchBucket {
                    head: NONE,
                    tail: NONE,
                };
                source_count
            ];
        }
        let source_index = source_index as usize;
        let bucket = prefetch_buckets
            .get_mut(source_index)
            .expect("Gaussian residency request escaped its dense source table");
        let request_index = prefetch_requests.len();
        prefetch_requests.push(PrefetchRequest {
            page_index,
            next: NONE,
        });
        if bucket.head == NONE {
            bucket.head = request_index;
            prefetch_source_order.push(source_index);
        } else {
            prefetch_requests[bucket.tail].next = request_index;
        }
        bucket.tail = request_index;
    }

    // Source indices are dense frame-asset indices. `prefetch_source_order`
    // retains first occurrence while the intrusive request links retain page
    // priority, so no per-frame hash table or per-source queue is needed.
    let bucket_count = prefetch_source_order.len();
    let bucket_start = usize::try_from(round_robin_epoch % bucket_count.max(1) as u64)
        .expect("prefetch bucket rotation exceeds usize");
    let mut remaining = prefetch_requests.len();
    while remaining != 0 {
        for offset in 0..bucket_count {
            let source_index = prefetch_source_order[(bucket_start + offset) % bucket_count];
            let bucket = &mut prefetch_buckets[source_index];
            if bucket.head != NONE {
                let request = prefetch_requests[bucket.head];
                bucket.head = request.next;
                ordered.push(request.page_index);
                remaining -= 1;
            }
        }
    }
    ordered
}

fn gaussian_page_residency_request_order<'a>(
    pages: impl IntoIterator<Item = &'a GaussianPageDispatchPlan>,
    source_count: usize,
    round_robin_epoch: u64,
) -> Vec<usize> {
    gaussian_residency_request_order(
        pages
            .into_iter()
            .enumerate()
            .filter_map(|(page_index, plan)| {
                if !plan.retain_active_closure
                    && !gaussian_page_requires_residency_request(
                        plan.source_count,
                        plan.selected_count,
                    )
                {
                    return None;
                }
                Some((page_index, plan.asset_index, plan.source_count == 0))
            }),
        source_count,
        round_robin_epoch,
    )
}

const fn gaussian_page_requires_residency_request(source_count: u32, selected_count: u32) -> bool {
    source_count == 0 || selected_count != 0
}

#[derive(Clone, Copy)]
struct GaussianViewWorksetRenderState {
    buffers: GaussianViewWorksetBuffers,
    render_bg: Option<PreparedBindGroupId>,
}

#[derive(Clone, Copy)]
struct GaussianViewWorksetPickState {
    buffers: GaussianViewWorksetBuffers,
    pick_bg: Option<PreparedBindGroupId>,
}

struct GaussianComputeResources {
    preprocess_pipelines: [Option<ComputePipelineId>; 2],
    preprocess_pipeline_keys: [Option<GaussianPreprocessPipelineKey>; 2],
    radial_reveal_pipelines: [Option<ComputePipelineId>; 2],
    radial_reveal_pipeline_keys: [Option<GaussianPreprocessPipelineKey>; 2],
    grid_reveal_pipelines: [Option<ComputePipelineId>; 2],
    grid_reveal_pipeline_keys: [Option<GaussianPreprocessPipelineKey>; 2],
    degree_four_pipelines: [Option<ComputePipelineId>; 3],
    degree_four_pipeline_keys: [Option<GaussianPreprocessPipelineKey>; 3],
    sort_pipelines: Option<GaussianSortPipelines>,
    sort_pipeline_key: Option<GaussianSortPipelineKey>,
    preprocess_layout_g1: Option<Tracked<wgpu::BindGroupLayout>>,
    preprocess_layout_g2: Option<Tracked<wgpu::BindGroupLayout>>,
    preprocess_layout_g3: Option<Tracked<wgpu::BindGroupLayout>>,
    sort_layout: Option<Tracked<wgpu::BindGroupLayout>>,
    residency: GaussianRenderDomain<GaussianGpuPage>,
}

struct GaussianRenderResources {
    pipeline: Option<RenderPipelineId>,
    pipeline_key: Option<GaussianRenderPipelineKey>,
    render_layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

struct GaussianPickResources {
    pipeline: Option<RenderPipelineId>,
    pipeline_key: Option<GaussianPickPipelineKey>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

struct GaussianVisualPicker {
    identity: u64,
    resources: GaussianPickResources,
    state: Arc<Mutex<GaussianPickerState>>,
    pending_count: Arc<AtomicUsize>,
}

impl Default for GaussianVisualPicker {
    fn default() -> Self {
        let identity = NEXT_GAUSSIAN_PICKER_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("Gaussian visual-picker identity space exhausted");
        Self {
            identity,
            resources: GaussianPickResources {
                pipeline: None,
                pipeline_key: None,
                layout: None,
            },
            state: Arc::new(Mutex::new(GaussianPickerState::default())),
            pending_count: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl GaussianVisualPicker {
    fn request(
        &self,
        device: &wgpu::Device,
        pixel: UVec2,
        viewport: UVec2,
        options: VisualPickOptions,
    ) -> Result<VisualPickRequestId, VisualPickError> {
        options.validate()?;
        if viewport.x == 0 || viewport.y == 0 || pixel.x >= viewport.x || pixel.y >= viewport.y {
            return Err(VisualPickError::InvalidPixel);
        }

        let mut state = self.state.lock();
        if state.requests.len() >= GS_PICK_READBACK_SLOTS {
            return Err(VisualPickError::QueueFull);
        }
        while state.slot_count < GS_PICK_READBACK_SLOTS {
            state.available.push(GaussianPickReadbackSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Gaussian Visual Pick Readback"),
                    size: GS_PICK_READBACK_SIZE,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                encoded: false,
            });
            state.slot_count += 1;
        }

        let id = VisualPickRequestId {
            picker: self.identity,
            epoch: state.epoch,
            serial: state.next_serial,
        };
        state.next_serial = state
            .next_serial
            .checked_add(1)
            .expect("visual-pick request identity space exhausted");
        let request = GaussianPickRequest { id, pixel, options };
        state.requests.insert(id, GaussianPickLifecycle::Queued);
        state.queued.push_back(request);
        self.pending_count.fetch_add(1, Ordering::Release);
        Ok(id)
    }

    fn begin_sample(
        &self,
        scene_id: u32,
        camera: &RenderCamera,
        viewport: UVec2,
    ) -> Option<GaussianPickSample> {
        if self.pending_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let (request, slot) = {
            let mut state = self.state.lock();
            if state.available.is_empty() || state.queued.is_empty() {
                return None;
            }
            let request = state
                .queued
                .pop_front()
                .expect("non-empty Gaussian visual-pick queue lost its front");
            let slot = state
                .available
                .pop()
                .expect("available Gaussian visual-pick slot vanished");
            state
                .requests
                .insert(request.id, GaussianPickLifecycle::InFlight);
            let previous = self.pending_count.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(
                previous > 0,
                "Gaussian visual-pick pending count underflowed"
            );
            (request, slot)
        };

        let invalid_pixel = viewport.x == 0
            || viewport.y == 0
            || request.pixel.x >= viewport.x
            || request.pixel.y >= viewport.y;
        let pixel_ndc = if invalid_pixel {
            Vec2::ZERO
        } else {
            Vec2::new(
                (request.pixel.x as f32 + 0.5) * 2.0 / viewport.x as f32 - 1.0,
                1.0 - (request.pixel.y as f32 + 0.5) * 2.0 / viewport.y as f32,
            )
        };
        let inverse_view_projection = camera.view_projection_matrix.inverse();
        let near_point = unproject_pick_point(inverse_view_projection, pixel_ndc, 1.0);
        let perspective = camera.projection_matrix.w_axis.w.abs() <= f32::EPSILON;
        let ray_origin = if perspective {
            Some(camera.position)
        } else {
            near_point
        };
        let preflight_error = if invalid_pixel {
            Some(VisualPickError::InvalidPixel)
        } else if !inverse_view_projection.is_finite() || ray_origin.is_none() {
            Some(VisualPickError::RendererUnavailable)
        } else {
            None
        };

        Some(GaussianPickSample {
            inner: Arc::new(GaussianPickSampleInner {
                state: Arc::clone(&self.state),
                pending_count: Arc::clone(&self.pending_count),
                request,
                frame: GaussianPickFrame {
                    scene_id,
                    viewport,
                    pixel_ndc,
                    inverse_view_projection,
                    ray_origin: ray_origin.unwrap_or(Vec3A::ZERO),
                    preflight_error,
                },
                slot: Mutex::new(Some(slot)),
                provenance: Mutex::new(Vec::new()),
            }),
        })
    }

    fn invalidate(&self) {
        let mut state = self.state.lock();
        let queued = state.queued.len();
        state.queued.clear();
        if queued > 0 {
            let previous = self.pending_count.fetch_sub(queued, Ordering::AcqRel);
            debug_assert!(
                previous >= queued,
                "Gaussian visual-pick pending count underflowed during invalidation"
            );
        }
        state.requests.clear();
        state.epoch = state
            .epoch
            .checked_add(1)
            .expect("visual-pick generation space exhausted");
        state.next_serial = 1;
    }

    fn cancel(&self, request: VisualPickRequestId) -> Result<(), VisualPickError> {
        if request.picker != self.identity {
            return Err(VisualPickError::UnknownRequest);
        }
        let mut state = self.state.lock();
        if request.epoch != state.epoch {
            return Err(VisualPickError::Stale);
        }
        let lifecycle = state
            .requests
            .remove(&request)
            .ok_or(VisualPickError::UnknownRequest)?;
        if matches!(lifecycle, GaussianPickLifecycle::Queued) {
            let position = state
                .queued
                .iter()
                .position(|queued| queued.id == request)
                .expect("queued Gaussian visual-pick request lost its queue entry");
            state.queued.remove(position);
            let previous = self.pending_count.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(
                previous > 0,
                "Gaussian visual-pick pending count underflowed"
            );
        }
        Ok(())
    }

    fn try_resolve(
        &self,
        request: VisualPickRequestId,
        scene: &Scene,
        assets: &AssetServer,
    ) -> Result<VisualPickStatus, VisualPickError> {
        if request.picker != self.identity {
            return Err(VisualPickError::UnknownRequest);
        }
        let ready = {
            let mut state = self.state.lock();
            match state.requests.get(&request) {
                None if request.epoch != state.epoch => {
                    return Err(VisualPickError::Stale);
                }
                None => return Err(VisualPickError::UnknownRequest),
                Some(GaussianPickLifecycle::Queued | GaussianPickLifecycle::InFlight) => {
                    return Ok(VisualPickStatus::Pending);
                }
                Some(GaussianPickLifecycle::Ready(_)) => {}
            }
            match state
                .requests
                .remove(&request)
                .expect("ready Gaussian visual-pick request vanished")
            {
                GaussianPickLifecycle::Ready(result) => (*result)?,
                GaussianPickLifecycle::Queued | GaussianPickLifecycle::InFlight => unreachable!(),
            }
        };

        let Some(raw) = ready else {
            return Ok(VisualPickStatus::Ready(VisualPickResult {
                hit: None,
                coverage: VisualPickCoverage::GAUSSIAN,
            }));
        };
        validate_gaussian_pick(&raw, scene, assets)?;
        Ok(VisualPickStatus::Ready(VisualPickResult {
            hit: Some(raw.hit),
            coverage: VisualPickCoverage::GAUSSIAN,
        }))
    }
}

fn unproject_pick_point(inverse_view_projection: Mat4, ndc: Vec2, depth: f32) -> Option<Vec3A> {
    let homogeneous = inverse_view_projection * Vec4::new(ndc.x, ndc.y, depth, 1.0);
    if !homogeneous.is_finite() || homogeneous.w.abs() <= f32::EPSILON {
        return None;
    }
    let point = homogeneous.truncate() / homogeneous.w;
    point.is_finite().then(|| Vec3A::from(point))
}

fn validate_gaussian_pick(
    raw: &GaussianRawVisualHit,
    scene: &Scene,
    assets: &AssetServer,
) -> Result<(), VisualPickError> {
    if scene.id() != raw.scene_id {
        return Err(VisualPickError::Stale);
    }
    let node = scene
        .nodes
        .get(raw.hit.node)
        .ok_or(VisualPickError::Stale)?;
    let instance = scene
        .gaussian_instance(raw.hit.node)
        .ok_or(VisualPickError::Stale)?;
    if !node.visible
        || Some(instance.asset) != gaussian_hit_asset(raw.hit)
        || instance.lod_constraint != raw.lod_constraint
    {
        return Err(VisualPickError::Stale);
    }
    if matrix_signature(Mat4::from(*node.world_matrix())) != raw.model_signature {
        return Err(VisualPickError::Stale);
    }
    let SceneHitSource::Gaussian {
        asset: asset_handle,
        version,
        identity,
        source_identity,
    } = raw.hit.source
    else {
        return Err(VisualPickError::Stale);
    };
    let (asset, current_version, current_identity) = assets
        .gaussian_assets
        .get_entry_with_identity(asset_handle)
        .ok_or(VisualPickError::Stale)?;
    if current_version != version
        || current_identity != identity
        || asset.source_identity() != source_identity
    {
        return Err(VisualPickError::Stale);
    }
    let current_presentation = gaussian_presentation_plan(
        instance.presentation,
        Mat4::from(asset.source_to_render_local_transform()),
    );
    if current_presentation != raw.presentation {
        return Err(VisualPickError::Stale);
    }
    Ok(())
}

fn gaussian_hit_asset(hit: SceneHit) -> Option<GaussianAssetHandle> {
    match hit.source {
        SceneHitSource::Gaussian { asset, .. } => Some(asset),
        _ => None,
    }
}

fn matrix_signature(matrix: Mat4) -> [u32; 16] {
    matrix.to_cols_array().map(f32::to_bits)
}

const fn appearance_encoding_flag(encoding: GaussianAppearanceEncoding) -> u32 {
    match encoding {
        GaussianAppearanceEncoding::Gamma22 => 0,
        GaussianAppearanceEncoding::Linear => 1,
    }
}

const fn compositing_domain_flag(domain: GaussianCompositingDomain) -> u32 {
    match domain {
        GaussianCompositingDomain::ReferenceEncoded => 0,
        GaussianCompositingDomain::LinearLight => 1,
    }
}

fn gaussian_presentation_plan(
    presentation: GaussianPresentation,
    source_to_render_local: Mat4,
) -> GaussianPresentationPlan {
    match presentation.reveal {
        GaussianReveal::None => GaussianPresentationPlan::None,
        GaussianReveal::Radial(reveal)
            if reveal.progress() >= 1.0
                && matches!(reveal.finish(), GaussianRadialRevealFinish::RestoreBaseline) =>
        {
            // Some radial profiles, notably the delayed dual wave, model a
            // temporary presentation and return to the exact source once its
            // restore front reaches the authored end radius. Selecting None
            // here also returns to the hot baseline pipeline.
            GaussianPresentationPlan::None
        }
        GaussianReveal::Radial(reveal) => {
            // GaussianSourceBasis is a signed permutation today. Performing
            // the inverse here nevertheless preserves the public contract if
            // its representation later becomes a more general rigid basis.
            let render_local_to_source = source_to_render_local.inverse();
            let center_source = render_local_to_source.transform_point3(reveal.center());
            let up_source = render_local_to_source
                .transform_vector3(Vec3::Y)
                .normalize_or_zero();
            debug_assert!(center_source.is_finite());
            debug_assert!(up_source.is_finite() && up_source.length_squared() > 0.0);
            let mut flags = 0;
            let (restore_radius, effect_phase) = match reveal.mode() {
                GaussianRadialRevealMode::CompactBand => (0.0, reveal.progress()),
                GaussianRadialRevealMode::DelayedDualWave(_) => {
                    flags |= GAUSSIAN_RADIAL_FLAG_DELAYED_DUAL_WAVE;
                    let restore_radius = reveal.restore_radius();
                    if restore_radius.is_some() {
                        flags |= GAUSSIAN_RADIAL_FLAG_RESTORE_ACTIVE;
                    }
                    (restore_radius.unwrap_or(0.0), reveal.effect_time())
                }
            };
            let dot_parameter = match reveal.dot_shape() {
                GaussianRadialDotShape::ScaledSource => reveal.dot_scale(),
                GaussianRadialDotShape::Spherical { clamp_to_source } => {
                    flags |= GAUSSIAN_RADIAL_FLAG_SPHERICAL_DOTS;
                    if clamp_to_source {
                        flags |= GAUSSIAN_RADIAL_FLAG_CLAMP_DOTS_TO_SOURCE;
                    }
                    reveal.dot_size()
                }
            };
            if matches!(reveal.tint_blend(), GaussianRadialTintBlend::Additive) {
                flags |= GAUSSIAN_RADIAL_FLAG_ADDITIVE_TINT;
            }
            GaussianPresentationPlan::RadialReveal(GaussianRadialRevealPlan {
                center_source,
                up_source,
                dot_radius: reveal.radius(),
                end_radius: reveal.end_radius(),
                restore_radius,
                band_width: reveal.visual_band_width(),
                shape_band_width: reveal.shape_band_width(),
                dot_keep_fraction: reveal.dot_keep_fraction(),
                lift_height: reveal.lift_height(),
                dot_parameter,
                oscillation: reveal.oscillation(),
                effect_phase,
                dot_tint_linear: reveal.dot_tint(),
                dot_tint_strength: reveal.dot_tint_strength(),
                lift_tint_linear: reveal.lift_tint(),
                lift_tint_strength: reveal.lift_tint_strength(),
                flags,
            })
        }
        GaussianReveal::Grid(reveal) if reveal.progress() >= 1.0 => {
            // Match the script reference disabling its specialization at
            // completion. This selects the exact hot baseline pipeline and
            // restores source position, covariance, opacity, and colour.
            GaussianPresentationPlan::None
        }
        GaussianReveal::Grid(reveal) => {
            // A cubic grid is invariant under the signed axis permutations
            // used by GaussianSourceBasis, so converting its center is
            // sufficient to preserve canonical render-local behavior.
            let render_local_to_source = source_to_render_local.inverse();
            let center_source = render_local_to_source.transform_point3(reveal.center());
            debug_assert!(center_source.is_finite());
            GaussianPresentationPlan::GridReveal(GaussianGridRevealPlan {
                center_source,
                effect_time: reveal.effect_time(),
                progress: reveal.progress(),
                block_count: reveal.block_count(),
                block_size: reveal.block_size(),
                delay: reveal.delay(),
                duration: reveal.duration(),
                dot_size: reveal.dot_size(),
                move_tint_linear: reveal.move_tint(),
                move_tint_intensity: reveal.move_tint_intensity(),
                land_tint_linear: reveal.land_tint(),
                land_duration: reveal.land_duration(),
                end_radius: reveal.end_radius(),
                swept_radius: reveal.swept_radius(),
            })
        }
    }
}

fn gaussian_streaming_presentation_bounds(
    presentation: GaussianPresentationPlan,
    source_to_world: Mat4,
) -> GaussianStreamingPresentationBounds {
    match presentation {
        GaussianPresentationPlan::None => GaussianStreamingPresentationBounds::Baseline,
        GaussianPresentationPlan::RadialReveal(reveal) => {
            let max_displacement = reveal.lift_height + reveal.oscillation;
            GaussianStreamingPresentationBounds::WorldExpansion(
                (source_to_world.transform_vector3(reveal.up_source) * max_displacement).abs(),
            )
        }
        GaussianPresentationPlan::GridReveal(reveal) => {
            GaussianStreamingPresentationBounds::GridSweep {
                center_source: reveal.center_source,
                swept_radius_source: reveal.swept_radius,
            }
        }
    }
}

struct GaussianCompositeResources {
    pipeline: Option<RenderPipelineId>,
    pipeline_key: Option<GaussianCompositePipelineKey>,
    composite_layout: Option<Tracked<wgpu::BindGroupLayout>>,
    relighting_pipeline: Option<RenderPipelineId>,
    relighting_pipeline_key: Option<GaussianCompositePipelineKey>,
    relighting_layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

pub struct GaussianSplattingFeature {
    compute: GaussianComputeResources,
    render: GaussianRenderResources,
    picker: GaussianVisualPicker,
    composite: GaussianCompositeResources,
    // Queue-submission transactional mailbox, not a parallel splat-work lock.
    submitted_worksets: Arc<Mutex<GaussianSubmittedWorksetState>>,
    compositing_domain: GaussianCompositingDomain,
    workset_policy: GaussianWorksetPolicy,
    workset_policy_warning_emitted: bool,
    #[cfg(feature = "rdg_bench_support")]
    visible_readback: Option<GaussianVisibleReadbackRecorder>,
    mgs_streaming_policy: MythGaussianStreamingPolicy,
    lod_policy: GaussianLodPolicy,
    mgs_instances: Arc<Mutex<MythStreamedLogicalState>>,
    #[cfg(feature = "3dgs-sog")]
    streaming_policy: GaussianStreamingPolicy,
    lod_policy_warning_emitted: bool,
    #[cfg(feature = "3dgs-sog")]
    streamed_instances: FxHashMap<StreamedGaussianInstanceKey, StreamedGaussianInstanceState>,
    #[cfg(feature = "3dgs-sog")]
    streamed_scenes: FxHashMap<(u32, u128), StreamedSceneEvaluationState>,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GaussianStaticCacheIdentity {
    preprocess_pipelines: [Option<usize>; 2],
    sort_pipelines: Option<[usize; SORT_PIPELINE_COUNT]>,
    render_pipeline: Option<usize>,
    composite_pipeline: Option<usize>,
    layout_ids: [Option<u64>; 6],
}

impl Default for GaussianSplattingFeature {
    fn default() -> Self {
        Self::new()
    }
}

impl GaussianSplattingFeature {
    #[must_use]
    pub fn new() -> Self {
        Self::with_residency_policy(GaussianResidencyPolicy::default())
    }

    #[must_use]
    pub(crate) fn with_residency_policy(policy: GaussianResidencyPolicy) -> Self {
        Self {
            compute: GaussianComputeResources {
                preprocess_pipelines: [None; 2],
                preprocess_pipeline_keys: [None; 2],
                radial_reveal_pipelines: [None; 2],
                radial_reveal_pipeline_keys: [None; 2],
                grid_reveal_pipelines: [None; 2],
                grid_reveal_pipeline_keys: [None; 2],
                degree_four_pipelines: [None; 3],
                degree_four_pipeline_keys: [None; 3],
                sort_pipelines: None,
                sort_pipeline_key: None,
                preprocess_layout_g1: None,
                preprocess_layout_g2: None,
                preprocess_layout_g3: None,
                sort_layout: None,
                residency: GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::from(policy)),
            },
            render: GaussianRenderResources {
                pipeline: None,
                pipeline_key: None,
                render_layout: None,
            },
            picker: GaussianVisualPicker::default(),
            composite: GaussianCompositeResources {
                pipeline: None,
                pipeline_key: None,
                composite_layout: None,
                relighting_pipeline: None,
                relighting_pipeline_key: None,
                relighting_layout: None,
            },
            submitted_worksets: Arc::new(Mutex::new(GaussianSubmittedWorksetState::default())),
            compositing_domain: GaussianCompositingDomain::default(),
            workset_policy: GaussianWorksetPolicy::default(),
            workset_policy_warning_emitted: false,
            #[cfg(feature = "rdg_bench_support")]
            visible_readback: None,
            mgs_streaming_policy: myth_streaming_policy_from_lod(GaussianLodPolicy::default())
                .expect("default Gaussian LOD policy must be valid"),
            lod_policy: GaussianLodPolicy::default(),
            mgs_instances: Arc::new(Mutex::new(MythStreamedLogicalState::default())),
            #[cfg(feature = "3dgs-sog")]
            streaming_policy: streaming_policy_from_lod(GaussianLodPolicy::default())
                .expect("default Gaussian LOD policy must be valid"),
            lod_policy_warning_emitted: false,
            #[cfg(feature = "3dgs-sog")]
            streamed_instances: FxHashMap::default(),
            #[cfg(feature = "3dgs-sog")]
            streamed_scenes: FxHashMap::default(),
        }
    }

    #[must_use]
    pub(crate) fn with_runtime_policies(
        device: &wgpu::Device,
        residency: GaussianResidencyPolicy,
        compositing_domain: GaussianCompositingDomain,
        workset: GaussianWorksetPolicy,
    ) -> Self {
        let mut feature = Self::with_residency_policy(residency);
        feature.set_compositing_domain(compositing_domain);
        feature.set_workset_policy(device, workset);
        feature
    }

    #[must_use]
    pub(crate) fn with_policies(
        device: &wgpu::Device,
        residency: GaussianResidencyPolicy,
        compositing_domain: GaussianCompositingDomain,
        workset: GaussianWorksetPolicy,
        lod: GaussianLodPolicy,
    ) -> Self {
        let mut feature =
            Self::with_runtime_policies(device, residency, compositing_domain, workset);
        feature.set_lod_policy(lod);
        feature
    }

    /// Captures only graph-shaping metadata plus exact-version Arc owners.
    /// No WGPU resource is created or uploaded here.
    #[must_use]
    #[allow(
        clippy::redundant_else,
        reason = "the 3dgs-sog lane materializes streaming metadata in the matching branch"
    )]
    pub(crate) fn extract(
        &mut self,
        scene: &ExtractedScene,
        assets: &AssetServer,
        camera: &RenderCamera,
        viewport: UVec2,
        device: &wgpu::Device,
        residency: &GaussianRenderAttemptView<GaussianGpuPage>,
        frame_epoch: u64,
        pick_sample: Option<&GaussianPickSample>,
    ) -> Option<GaussianExtract> {
        #[cfg(not(feature = "3dgs-sog"))]
        let _ = residency;
        #[cfg(feature = "3dgs-sog")]
        {
            // This call is authoritative even when the scene contains no
            // visible streamed instance. Repeating it for another view in the
            // same renderer frame is intentionally idempotent.
            let _ = assets.begin_streamed_sog_demand_epoch(frame_epoch);
            self.streamed_instances.retain(|_, state| {
                frame_epoch.saturating_sub(state.last_seen_epoch)
                    <= STREAMED_INSTANCE_STATE_TTL_FRAMES
            });
            self.streamed_scenes.retain(|_, state| {
                frame_epoch.saturating_sub(state.last_seen_epoch)
                    <= STREAMED_INSTANCE_STATE_TTL_FRAMES
            });
        }

        #[cfg(feature = "3dgs-sog")]
        let scene_evaluation_key = (scene.scene_id, camera.camera_id);
        #[cfg(feature = "3dgs-sog")]
        let (mut next_budget_scale, committed_streamed_instances) = {
            let mut submitted_worksets = self.submitted_worksets.lock();
            submitted_worksets
                .streamed_budget_scales
                .retain(|_, state| {
                    frame_epoch.saturating_sub(state.last_seen_epoch)
                        <= STREAMED_INSTANCE_STATE_TTL_FRAMES
                });
            let budget_scale = submitted_worksets
                .streamed_budget_scales
                .get(&scene_evaluation_key)
                .copied()
                .unwrap_or_default()
                .scale;
            (
                budget_scale,
                submitted_worksets.streamed_committed_instances.clone(),
            )
        };
        #[cfg(feature = "3dgs-sog")]
        let mut budget_scale_update = false;

        let sort_config = GaussianSortConfig::for_device(device);
        let mut frame_assets = Vec::new();
        let mut asset_indices = FxHashMap::default();
        let mut ordered_plans: Vec<OrderedGaussianPlan> = Vec::new();
        let mut pending_mgs = Vec::new();
        let mut static_candidate_count = 0_u64;
        #[cfg(feature = "3dgs-sog")]
        let mut pending_streamed = Vec::new();

        for instance in scene.gaussian_instances() {
            if !instance.visible {
                continue;
            }
            let asset_handle = instance.asset_handle;
            // Capture one exact asset version per handle for the whole graph.
            // A concurrent replacement between two instances must not make one
            // frame contain two versions that compete for the same cache slot.
            let asset_index = if let Some(&index) = asset_indices.get(&asset_handle) {
                index
            } else {
                let Some((cloud, version, identity)) =
                    assets.gaussian_assets.get_entry_with_identity(asset_handle)
                else {
                    continue;
                };
                if cloud.is_streaming_metadata() {
                    if let Some(mgs) = assets
                        .myth_gaussian_stream_snapshot(asset_handle)
                        .filter(|snapshot| snapshot.source_identity() == cloud.source_identity())
                    {
                        let index = u32::try_from(frame_assets.len())
                            .expect("Gaussian frame asset count exceeds u32");
                        frame_assets.push(GaussianFrameAsset {
                            handle: asset_handle,
                            version,
                            identity,
                            batched: false,
                            fully_resident: false,
                            asset: cloud.clone(),
                            mgs: Some(mgs),
                            #[cfg(feature = "3dgs-sog")]
                            stream: None,
                        });
                        asset_indices.insert(asset_handle, index);
                        index
                    } else {
                        #[cfg(not(feature = "3dgs-sog"))]
                        {
                            continue;
                        }
                        #[cfg(feature = "3dgs-sog")]
                        {
                            let Some(stream) = assets.streamed_sog_snapshot(asset_handle) else {
                                continue;
                            };
                            if stream.source_identity() != cloud.source_identity() {
                                continue;
                            }
                            let index = u32::try_from(frame_assets.len())
                                .expect("Gaussian frame asset count exceeds u32");
                            frame_assets.push(GaussianFrameAsset {
                                handle: asset_handle,
                                // GPU replacement authority is the top-level
                                // AssetStorage generation, never cache_revision().
                                version,
                                identity,
                                batched: false,
                                fully_resident: false,
                                asset: cloud.clone(),
                                mgs: None,
                                stream: Some(stream),
                            });
                            asset_indices.insert(asset_handle, index);
                            index
                        }
                    }
                } else {
                    let index = u32::try_from(frame_assets.len())
                        .expect("Gaussian frame asset count exceeds u32");
                    let batched = can_batch_packed_asset(
                        device,
                        sort_config,
                        self.workset_policy.max_active_splats,
                        &cloud,
                    );
                    let fully_resident = if batched {
                        self.compute.residency.source_has_resident_pages(
                            asset_handle,
                            cloud.source_identity(),
                            [BATCHED_STATIC_PAGE_ID.into()],
                        )
                    } else {
                        self.compute.residency.source_has_resident_pages(
                            asset_handle,
                            cloud.source_identity(),
                            cloud.pages().iter().map(|page| page.id().into()),
                        )
                    };
                    frame_assets.push(GaussianFrameAsset {
                        handle: asset_handle,
                        version,
                        identity,
                        batched,
                        fully_resident,
                        asset: cloud.clone(),
                        mgs: None,
                        #[cfg(feature = "3dgs-sog")]
                        stream: None,
                    });
                    asset_indices.insert(asset_handle, index);
                    index
                }
            };
            let cloud = frame_assets[asset_index as usize].asset.clone();

            if let Some(mgs) = frame_assets[asset_index as usize].mgs.as_ref() {
                let source_to_render_local = Mat4::from(cloud.source_to_render_local_transform());
                let Some((source_to_world, view)) = myth_streamed_instance_view(
                    instance.world_matrix,
                    source_to_render_local,
                    camera,
                    viewport,
                ) else {
                    continue;
                };
                let presentation =
                    gaussian_presentation_plan(instance.presentation, source_to_render_local);
                let world_center = source_to_world.transform_point3(cloud.center());
                pending_mgs.push(PendingMythStreamedInstance {
                    key: MythStreamedGaussianInstanceKey {
                        scene_id: scene.scene_id,
                        camera_id: camera.camera_id,
                        node_handle: instance.node_handle,
                        handle: asset_handle,
                        source_identity: mgs.source_identity(),
                    },
                    asset_index,
                    node_handle: instance.node_handle,
                    model_matrix: instance.world_matrix,
                    source_to_world,
                    presentation,
                    presentation_bounds: gaussian_streaming_presentation_bounds(
                        presentation,
                        source_to_world,
                    ),
                    lod_constraint: instance.lod_constraint,
                    view,
                    distance_sq: Vec3::from(camera.position).distance_squared(world_center),
                });
                continue;
            }

            #[cfg(feature = "3dgs-sog")]
            if let Some(snapshot) = frame_assets[asset_index as usize].stream.as_ref() {
                let source_to_render_local = Mat4::from(cloud.source_to_render_local_transform());
                let Some((source_to_world, view)) =
                    streamed_instance_view(instance.world_matrix, source_to_render_local, camera)
                else {
                    continue;
                };
                let presentation =
                    gaussian_presentation_plan(instance.presentation, source_to_render_local);
                let local_center = cloud.center();
                let world_center = source_to_world.transform_point3(local_center);
                pending_streamed.push(PendingStreamedInstance {
                    key: StreamedGaussianInstanceKey {
                        scene_id: scene.scene_id,
                        camera_id: camera.camera_id,
                        node_handle: instance.node_handle,
                        handle: asset_handle,
                        source_identity: snapshot.source_identity(),
                    },
                    asset_index,
                    model_matrix: instance.world_matrix,
                    source_to_world,
                    presentation,
                    presentation_bounds: gaussian_streaming_presentation_bounds(
                        presentation,
                        source_to_world,
                    ),
                    lod_constraint: instance.lod_constraint,
                    view,
                    viewport,
                    kernel_size: cloud.settings().kernel_size,
                    distance_sq: Vec3::from(camera.position).distance_squared(world_center),
                });
                continue;
            }

            let num_points = u32::try_from(cloud.num_points())
                .expect("Gaussian asset exceeds u32 point capacity");
            let settings = cloud.settings();
            let model_matrix = instance.world_matrix;
            let source_to_render_local = Mat4::from(cloud.source_to_render_local_transform());
            let source_to_world = model_matrix * source_to_render_local;
            let presentation =
                gaussian_presentation_plan(instance.presentation, source_to_render_local);
            let local_center = cloud.center();
            let world_center = Vec3A::from(source_to_world.transform_point3(local_center));
            let distance_sq = camera.position.distance_squared(world_center);
            let appearance_encoding_flag = appearance_encoding_flag(settings.appearance_encoding);
            static_candidate_count = static_candidate_count.saturating_add(u64::from(num_points));

            ordered_plans.push(OrderedGaussianPlan {
                plan: GaussianInstancePlan {
                    workset_index: 0,
                    asset_index,
                    node_handle: instance.node_handle,
                    handle: asset_handle,
                    pick_token: 0,
                    num_points,
                    // Assigned from the complete view workset.
                    active_capacity: 0,
                    page_plan_start: 0,
                    page_plan_count: 0,
                    sh_degree: cloud.sh_degree(),
                    mip_splatting: settings.mip_splatting,
                    kernel_size: settings.kernel_size,
                    scene_extent: cloud.scene_extent().max(1e-5),
                    appearance_encoding_flag,
                    compositing_domain_flag: compositing_domain_flag(self.compositing_domain),
                    presentation,
                    lod_constraint: instance.lod_constraint,
                    source_to_world: source_to_world.to_cols_array(),
                    node_model_signature: matrix_signature(model_matrix),
                },
                reference_count: u64::from(num_points),
                reference_offset: 0,
                distance_sq,
                #[cfg(feature = "3dgs-sog")]
                streamed_pages: None,
                #[cfg(feature = "3dgs-sog")]
                streamed_evidence_base: 0,
                mgs_pages: None,
            });
        }

        // Hidden/removed/replaced instances in the currently extracted view
        // release their logical active/target leases immediately. States for
        // other views retain the bounded TTL because those views may be
        // submitted on a different cadence.
        let current_mgs_keys = pending_mgs
            .iter()
            .map(|pending| pending.key)
            .collect::<FxHashSet<_>>();
        let mut logical = self.mgs_instances.lock();
        let retired_keys = logical
            .instances
            .iter()
            .filter_map(|(key, state)| {
                let keep = if key.scene_id == scene.scene_id && key.camera_id == camera.camera_id {
                    current_mgs_keys.contains(key)
                } else {
                    frame_epoch.saturating_sub(state.last_seen_epoch)
                        <= MGS_INSTANCE_STATE_TTL_FRAMES
                };
                (!keep).then_some(*key)
            })
            .collect::<Vec<_>>();
        let retired_instances = retired_keys
            .into_iter()
            .filter_map(|key| logical.instances.remove(&key))
            .collect::<Vec<_>>();
        drop(logical);
        drop(retired_instances);

        // AssetServer owns transport/decode/cache state. The renderer owns the
        // logical active and target Representation independently for every
        // (scene, camera, instance, source-generation) tuple. Physical Page
        // residency below remains keyed by source identity and is therefore
        // shared across those logical consumers.
        pending_mgs.sort_unstable_by(|left, right| {
            left.distance_sq
                .total_cmp(&right.distance_sq)
                .then_with(|| left.asset_index.cmp(&right.asset_index))
                .then_with(|| left.node_handle.cmp(&right.node_handle))
        });
        let mgs_scene_budget = self.mgs_streaming_policy.splat_budget;
        let mut mgs_fixed_occupancy = static_candidate_count;
        let mut evaluated_mgs = Vec::with_capacity(pending_mgs.len());
        let mut mgs_resident_page_key_snapshots =
            vec![None::<Arc<[GaussianSourcePageKey]>>; frame_assets.len()];
        for pending in pending_mgs {
            let frame_asset = &frame_assets[pending.asset_index as usize];
            let snapshot = frame_asset
                .mgs
                .as_ref()
                .expect("pending MGS instance lost its frame snapshot")
                .clone();
            let resident_page_keys = if let Some(snapshot) =
                &mgs_resident_page_key_snapshots[pending.asset_index as usize]
            {
                Arc::clone(snapshot)
            } else {
                residency.observe_source(
                    frame_asset.handle,
                    frame_asset.version,
                    frame_asset.residency_identity(),
                );
                let snapshot = residency
                    .source_resident_page_keys_snapshot(frame_asset.handle)
                    .unwrap_or_default();
                mgs_resident_page_key_snapshots[pending.asset_index as usize] =
                    Some(Arc::clone(&snapshot));
                snapshot
            };
            let mut policy = self.mgs_streaming_policy;
            policy.splat_budget = 0;
            let reference_visibility = vec![false; snapshot.manifest().regions().len()];
            let plan = match plan_myth_gaussian_stream_lods(
                snapshot.manifest(),
                pending.view,
                &reference_visibility,
                0,
                matches!(pending.lod_constraint, GaussianLodConstraint::CoarsestOnly),
                policy,
            ) {
                Ok(plan) => plan,
                Err(error) => {
                    log::warn!("Skipping invalid Myth Gaussian Stream frame plan: {error}");
                    continue;
                }
            };
            mgs_fixed_occupancy = mgs_fixed_occupancy.saturating_add(plan.always_resident_splats());
            let region_count = snapshot.manifest().regions().len();
            let mut desired = vec![None; region_count];
            let mut reference_distances = vec![f32::INFINITY; region_count];
            let mut reference_pixels_per_source_unit = vec![0.0; region_count];
            for selection in plan.selections() {
                if let Some(representation) = selection.reference_budgeted() {
                    let region_index = selection.region().index() as usize;
                    desired[region_index] = Some(representation);
                    reference_distances[region_index] = selection.reference_world_distance();
                    reference_pixels_per_source_unit[region_index] =
                        selection.reference_pixels_per_source_unit();
                }
            }
            let hysteresis_identity =
                MythStreamHysteresisIdentity::new(pending.lod_constraint, self.lod_policy);
            let (incarnation, active, previous_desired) = observe_myth_stream_instance(
                &self.mgs_instances,
                pending.key,
                snapshot.manifest().regions().len(),
                frame_epoch,
                hysteresis_identity,
            );
            if !matches!(pending.lod_constraint, GaussianLodConstraint::CoarsestOnly) {
                for (region_index, camera_desired) in desired.iter_mut().enumerate() {
                    let Some(selected) = *camera_desired else {
                        continue;
                    };
                    *camera_desired = Some(myth_stream_hysteretic_desired(
                        snapshot.manifest(),
                        GaussianRegionId::new(region_index as u32),
                        selected,
                        previous_desired.get(region_index).copied().flatten(),
                        reference_pixels_per_source_unit[region_index],
                        self.lod_policy.target_error_pixels,
                        self.lod_policy.projected_error_hysteresis_ratio,
                    ));
                }
            }
            let temporal_desired = desired.clone();
            evaluated_mgs.push(EvaluatedMythStreamedInstance {
                pending,
                snapshot,
                resident_page_keys,
                incarnation,
                hysteresis_identity,
                active,
                temporal_desired,
                transition: Vec::new(),
                desired,
                reference_distances,
                reference_pixels_per_source_unit,
                active_visibility: Vec::new(),
                planned_visibility: Vec::new(),
                logical_regions: Vec::new(),
            });
        }

        // Apply the optional scene budget to Region-instance decisions, not to
        // a source-global aggregate. Two instances of the same source may
        // therefore keep different levels while sharing every common Page.
        if mgs_scene_budget != 0 {
            let mut adaptive_occupancy = evaluated_mgs.iter().fold(0_u64, |total, evaluated| {
                evaluated
                    .desired
                    .iter()
                    .flatten()
                    .fold(total, |total, representation| {
                        total.saturating_add(
                            evaluated
                                .snapshot
                                .manifest()
                                .representation(*representation)
                                .expect("planned MGS representation vanished")
                                .splat_count(),
                        )
                    })
            });
            let mut coarsening_order = evaluated_mgs
                .iter()
                .enumerate()
                .flat_map(|(instance_index, evaluated)| {
                    evaluated.desired.iter().enumerate().filter_map(
                        move |(region_index, desired)| {
                            desired.is_some().then_some((
                                instance_index,
                                GaussianRegionId::new(region_index as u32),
                                evaluated.reference_distances[region_index],
                            ))
                        },
                    )
                })
                .collect::<Vec<_>>();
            coarsening_order.sort_unstable_by(
                |(left_instance, left_region, left_distance),
                 (right_instance, right_region, right_distance)| {
                    right_distance
                        .total_cmp(left_distance)
                        .then_with(|| left_instance.cmp(right_instance))
                        .then_with(|| left_region.cmp(right_region))
                },
            );
            while mgs_fixed_occupancy.saturating_add(adaptive_occupancy) > mgs_scene_budget {
                let mut changed = false;
                for (instance_index, region_id, _) in &coarsening_order {
                    let evaluated = &mut evaluated_mgs[*instance_index];
                    let region_index = region_id.index() as usize;
                    let Some(current) = evaluated.desired[region_index] else {
                        continue;
                    };
                    let Some((next, current_count, next_count)) =
                        myth_stream_next_budget_coarsening(
                            evaluated.snapshot.manifest(),
                            *region_id,
                            current,
                        )
                    else {
                        continue;
                    };
                    evaluated.desired[region_index] = Some(next);
                    adaptive_occupancy =
                        adaptive_occupancy.saturating_sub(current_count - next_count);
                    changed = true;
                    if mgs_fixed_occupancy.saturating_add(adaptive_occupancy) <= mgs_scene_budget {
                        break;
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        // Persist the pre-budget camera+hysteresis choice. Dynamic pressure
        // from static content, always-resident Regions, or other instances may
        // coarsen the final desired tier above, but must not seed temporal
        // history after that pressure disappears. The final post-budget
        // `desired` remains authoritative for quota, transition, and demand.
        for evaluated in &evaluated_mgs {
            let recorded = record_myth_stream_temporal_desired(
                &self.mgs_instances,
                evaluated.pending.key,
                evaluated.incarnation,
                evaluated.hysteresis_identity,
                &evaluated.temporal_desired,
            );
            debug_assert!(recorded);
        }

        // Progressive startup is evaluated per Region-instance. A missing
        // active closure begins at the coarsest authored tier; once that tier
        // has been successfully published, refinement advances one tier at a
        // time. Adaptive may target the final camera result immediately.
        for evaluated in &mut evaluated_mgs {
            evaluated.transition = evaluated.desired.clone();
            for region_index in 0..evaluated.desired.len() {
                let Some(desired) = evaluated.desired[region_index] else {
                    continue;
                };
                let region_id = GaussianRegionId::new(region_index as u32);
                let active = evaluated.active.get(region_index).copied().flatten();
                let active_gpu_resident = active.is_some_and(|representation| {
                    myth_stream_representation_page_keys(&evaluated.snapshot, representation)
                        .is_some_and(|keys| {
                            keys.is_empty()
                                || keys.iter().all(|key| {
                                    evaluated.resident_page_keys.binary_search(key).is_ok()
                                })
                        })
                });
                let desired_closure_warm =
                    myth_stream_representation_page_keys(&evaluated.snapshot, desired).is_some_and(
                        |keys| {
                            keys.is_empty()
                                || keys.iter().all(|key| {
                                    evaluated.resident_page_keys.binary_search(key).is_ok()
                                })
                        },
                    );
                let transition = match evaluated.pending.lod_constraint {
                    GaussianLodConstraint::Progressive => myth_stream_progressive_representation(
                        evaluated.snapshot.manifest(),
                        region_id,
                        active,
                        active_gpu_resident,
                        desired,
                        desired_closure_warm,
                        evaluated.reference_pixels_per_source_unit[region_index],
                        self.lod_policy.progressive_bootstrap_max_error_pixels,
                    ),
                    GaussianLodConstraint::Adaptive | GaussianLodConstraint::CoarsestOnly => {
                        desired
                    }
                    _ => desired,
                };
                evaluated.transition[region_index] = Some(transition);
            }

            let kernel_size = frame_assets[evaluated.pending.asset_index as usize]
                .asset
                .settings()
                .kernel_size;
            let visibility = reconcile_myth_stream_region_visibility(
                evaluated.snapshot.manifest(),
                &evaluated.active,
                &mut evaluated.desired,
                &mut evaluated.transition,
                evaluated.pending.source_to_world,
                evaluated.pending.presentation_bounds,
                camera,
                viewport,
                kernel_size,
            );
            evaluated.active_visibility = visibility.active;
            evaluated.planned_visibility = visibility.planned;

            let visibility_grace_frames = u64::from(self.lod_policy.visibility_grace_frames);
            let grace_regions = (visibility_grace_frames != 0).then(|| {
                self.mgs_instances
                    .lock()
                    .instances
                    .get(&evaluated.pending.key)
                    .filter(|instance| instance.incarnation == evaluated.incarnation)
                    .map(|instance| instance.regions.clone())
                    .unwrap_or_default()
            });
            let mut target_updates = Vec::new();
            for region_index in 0..evaluated.snapshot.manifest().regions().len() {
                let region_id = GaussianRegionId::new(region_index as u32);
                let GaussianRegionSelection::Adaptive { .. } = evaluated
                    .snapshot
                    .manifest()
                    .region(region_id)
                    .expect("planned MGS Region vanished")
                    .selection()
                else {
                    continue;
                };
                let active_visible = evaluated
                    .active
                    .get(region_index)
                    .copied()
                    .flatten()
                    .is_some()
                    && evaluated.active_visibility[region_index];
                let planned_visible = evaluated.planned_visibility[region_index];
                if !active_visible && !planned_visible {
                    let retain_warm_state = grace_regions
                        .as_ref()
                        .and_then(|regions| regions.get(region_index))
                        .is_some_and(|state| {
                            myth_stream_visibility_grace_retains(
                                state.active.is_some() || state.target.is_some(),
                                state.last_visible_epoch,
                                frame_epoch,
                                visibility_grace_frames,
                            )
                        });
                    if retain_warm_state {
                        // Drawing still stops because both visibility roles
                        // are false. Keeping the leases lets a frustum-edge
                        // Region reuse its resident active tier on re-entry.
                        continue;
                    }
                    target_updates.push(MythStreamTargetUpdate {
                        region: region_id,
                        target: None,
                        clear_active: true,
                        visible_epoch: None,
                    });
                    continue;
                }
                target_updates.push(MythStreamTargetUpdate {
                    region: region_id,
                    target: evaluated.transition[region_index],
                    clear_active: false,
                    visible_epoch: Some(frame_epoch),
                });
            }
            let (logical_regions, errors) = update_myth_stream_targets(
                &self.mgs_instances,
                assets,
                evaluated.pending.key,
                evaluated.incarnation,
                evaluated.snapshot.manifest().regions().len(),
                &target_updates,
            );
            evaluated.logical_regions = logical_regions;
            for error in errors {
                log::warn!("Myth Gaussian Stream Region demand was rejected: {error}");
            }
        }

        let mut mgs_target_commits = Vec::new();
        let mut presentation_sources = Vec::new();
        let mut presentation_source_indices = FxHashMap::default();
        let mut presentation_region_buckets: Vec<Vec<GaussianStreamingRegionSubmission>> =
            Vec::new();
        let mut presentation_radial_view_regions = Vec::new();
        #[cfg(feature = "3dgs-sog")]
        let mut presentation_streamed_instances = Vec::new();
        #[cfg(feature = "3dgs-sog")]
        let mut presentation_streamed_region_replays = Vec::new();
        let mut presentation_evidence_count = 0_u32;
        let mut claimed_mgs_prefetch_pages = FxHashSet::default();

        for evaluated in evaluated_mgs {
            let EvaluatedMythStreamedInstance {
                pending,
                snapshot,
                resident_page_keys,
                incarnation,
                hysteresis_identity: _,
                active: _,
                temporal_desired: _,
                desired,
                transition: _,
                reference_distances: _,
                reference_pixels_per_source_unit: _,
                active_visibility,
                planned_visibility,
                logical_regions,
            } = evaluated;
            let frame_asset = &frame_assets[pending.asset_index as usize];
            let source_key = (frame_asset.handle, snapshot.source_identity());
            let source_index = if let Some(index) = presentation_source_indices.get(&source_key) {
                *index
            } else {
                let index = u32::try_from(presentation_sources.len())
                    .expect("Gaussian presentation source count exceeds u32");
                presentation_source_indices.insert(source_key, index);
                presentation_sources.push(GaussianStreamingSourceSubmission {
                    handle: frame_asset.handle,
                    source_identity: snapshot.source_identity(),
                    kind: GaussianStreamingSourceKind::MythGaussianStream,
                    region_start: 0,
                    region_count: 0,
                });
                presentation_region_buckets.push(Vec::new());
                index
            };
            let mut pages = Vec::new();
            let mut reference_count = 0_u64;
            for (region_index, region) in snapshot.manifest().regions().iter().enumerate() {
                let region_id = GaussianRegionId::new(region_index as u32);
                let desired_representation = desired[region_index];
                let region_reference_offset = reference_count;
                let region_reference_count = myth_stream_region_reference_count(
                    snapshot.manifest(),
                    region_id,
                    desired_representation,
                );
                reference_count = reference_count
                    .checked_add(region_reference_count)
                    .expect("MGS canonical reference-domain offset overflowed u64");
                match region.selection() {
                    GaussianRegionSelection::AlwaysResident { representation } => {
                        let visible = active_visibility
                            .get(region_index)
                            .copied()
                            .unwrap_or(false);
                        let page_keys =
                            myth_stream_representation_page_keys(&snapshot, *representation);
                        let gpu_resident = page_keys.as_ref().is_some_and(|keys| {
                            keys.is_empty()
                                || keys
                                    .iter()
                                    .all(|key| resident_page_keys.binary_search(key).is_ok())
                        });
                        let evidence_index = if visible {
                            let index = presentation_evidence_count;
                            presentation_evidence_count = presentation_evidence_count
                                .checked_add(1)
                                .expect("Gaussian presentation Region count exceeds u32");
                            let representation_key = myth_stream_representation_key(
                                snapshot.manifest(),
                                *representation,
                            );
                            let page_keys_arc: Arc<[GaussianSourcePageKey]> =
                                page_keys.clone().unwrap_or_default().into();
                            presentation_region_buckets[source_index as usize].push(
                                GaussianStreamingRegionSubmission {
                                    source_index,
                                    timeline_key: GaussianPresentationTimelineKey {
                                        scene_id: pending.key.scene_id,
                                        camera_id: pending.key.camera_id,
                                        node_handle: pending.key.node_handle,
                                        handle: pending.key.handle,
                                        source_identity: pending.key.source_identity,
                                        incarnation,
                                        region: GaussianStreamingRegionKey::Spatial(
                                            region_id.index(),
                                        ),
                                    },
                                    lod_constraint: pending.lod_constraint,
                                    authored_representation_count: 1,
                                    active: gpu_resident.then_some(representation_key),
                                    desired: Some(representation_key),
                                    transition_target: (!gpu_resident)
                                        .then_some(representation_key),
                                    transition_cpu_ready: !gpu_resident && page_keys.is_some(),
                                    transition_page_keys: if gpu_resident {
                                        Arc::default()
                                    } else {
                                        Arc::clone(&page_keys_arc)
                                    },
                                    desired_cpu_ready: page_keys.is_some(),
                                    desired_uses_active_page_keys: false,
                                    active_page_keys: if gpu_resident {
                                        Arc::clone(&page_keys_arc)
                                    } else {
                                        Arc::default()
                                    },
                                    desired_page_keys: page_keys_arc,
                                    recovering: false,
                                    evidence_index: index,
                                    #[cfg(feature = "3dgs-sog")]
                                    streamed_instance_index: u32::MAX,
                                    #[cfg(feature = "3dgs-sog")]
                                    streamed_region_index: u32::MAX,
                                },
                            );
                            index
                        } else {
                            u32::MAX
                        };
                        if visible
                            && gpu_resident
                            && let Some(bounds) = snapshot
                                .manifest()
                                .representation(*representation)
                                .map(GaussianRepresentation::bounds)
                            && let Some(coverage) = radial_region_view_submission(
                                frame_asset.handle,
                                snapshot.source_identity(),
                                pending.node_handle,
                                pending.presentation,
                                bounds,
                                pending.source_to_world,
                                camera,
                                viewport,
                                evidence_index,
                            )
                        {
                            presentation_radial_view_regions.push(coverage);
                        }
                        append_myth_stream_reference_representation(
                            &snapshot,
                            *representation,
                            visible && gpu_resident,
                            evidence_index,
                            region_reference_offset,
                            region_reference_count,
                            &mut pages,
                        );
                        if visible && !gpu_resident {
                            let descriptor = snapshot
                                .manifest()
                                .representation(*representation)
                                .expect("always-resident MGS representation vanished");
                            let page_ids = descriptor
                                .spans()
                                .iter()
                                .filter_map(|span_id| snapshot.manifest().span(*span_id))
                                .map(GaussianStreamSpan::page)
                                .collect::<Vec<_>>();
                            append_myth_stream_residency_touches(
                                &snapshot,
                                frame_asset.handle,
                                &page_ids,
                                &mut claimed_mgs_prefetch_pages,
                                &mut pages,
                            );
                        }
                    }
                    GaussianRegionSelection::Adaptive { representations } => {
                        let logical = &logical_regions[region_index];
                        let active = logical.active.as_ref();
                        let target = logical.target.as_ref();
                        let active_visible = active.is_some()
                            && active_visibility
                                .get(region_index)
                                .copied()
                                .unwrap_or(false);
                        let planned_visible = planned_visibility
                            .get(region_index)
                            .copied()
                            .unwrap_or(false);
                        let demanded = active_visible || planned_visible;
                        let active_page_keys = active.and_then(|active| {
                            (active.demand.state() == MythGaussianStreamDemandState::CpuReady)
                                .then(|| myth_stream_demand_page_keys(&snapshot, &active.demand))
                                .flatten()
                        });
                        let active_gpu_resident = active_page_keys.as_ref().is_some_and(|keys| {
                            keys.is_empty()
                                || keys
                                    .iter()
                                    .all(|key| resident_page_keys.binary_search(key).is_ok())
                        });
                        let target_page_keys = target.and_then(|target| {
                            (target.demand.state() == MythGaussianStreamDemandState::CpuReady)
                                .then(|| myth_stream_demand_page_keys(&snapshot, &target.demand))
                                .flatten()
                        });
                        let recovering = active_visible && active.is_some() && !active_gpu_resident;
                        let presented_active = active.filter(|_| active_gpu_resident);
                        let presentation_target = target.or(if recovering { active } else { None });
                        let presentation_target_page_keys = if target.is_some() {
                            target_page_keys.clone()
                        } else if recovering {
                            active_page_keys.clone()
                        } else {
                            None
                        };
                        let evidence_index = if demanded {
                            let index = presentation_evidence_count;
                            presentation_evidence_count = presentation_evidence_count
                                .checked_add(1)
                                .expect("Gaussian presentation Region count exceeds u32");

                            let desired_page_keys =
                                desired_representation.and_then(|representation| {
                                    myth_stream_representation_page_keys(&snapshot, representation)
                                        .map(Into::into)
                                });
                            let desired_cpu_ready = desired_page_keys.is_some();
                            presentation_region_buckets[source_index as usize].push(
                                GaussianStreamingRegionSubmission {
                                    source_index,
                                    timeline_key: GaussianPresentationTimelineKey {
                                        scene_id: pending.key.scene_id,
                                        camera_id: pending.key.camera_id,
                                        node_handle: pending.key.node_handle,
                                        handle: pending.key.handle,
                                        source_identity: pending.key.source_identity,
                                        incarnation,
                                        region: GaussianStreamingRegionKey::Spatial(
                                            region_id.index(),
                                        ),
                                    },
                                    lod_constraint: pending.lod_constraint,
                                    authored_representation_count: u32::try_from(
                                        representations.len(),
                                    )
                                    .expect("MGS Region representation count exceeds u32"),
                                    active: presented_active.map(|active| {
                                        myth_stream_representation_key(
                                            snapshot.manifest(),
                                            active.representation,
                                        )
                                    }),
                                    desired: desired_representation.map(|representation| {
                                        myth_stream_representation_key(
                                            snapshot.manifest(),
                                            representation,
                                        )
                                    }),
                                    transition_target: presentation_target.map(|target| {
                                        myth_stream_representation_key(
                                            snapshot.manifest(),
                                            target.representation,
                                        )
                                    }),
                                    transition_cpu_ready: presentation_target_page_keys.is_some(),
                                    transition_page_keys: presentation_target_page_keys
                                        .clone()
                                        .unwrap_or_default(),
                                    desired_cpu_ready,
                                    desired_uses_active_page_keys: false,
                                    active_page_keys: if presented_active.is_some() {
                                        active_page_keys.clone().unwrap_or_default()
                                    } else {
                                        Arc::default()
                                    },
                                    desired_page_keys: desired_page_keys.unwrap_or_default(),
                                    recovering,
                                    evidence_index: index,
                                    #[cfg(feature = "3dgs-sog")]
                                    streamed_instance_index: u32::MAX,
                                    #[cfg(feature = "3dgs-sog")]
                                    streamed_region_index: u32::MAX,
                                },
                            );
                            index
                        } else {
                            u32::MAX
                        };

                        if active_visible
                            && let Some(active) = presented_active
                            && let Some(bounds) = snapshot
                                .manifest()
                                .representation(active.representation)
                                .map(GaussianRepresentation::bounds)
                            && let Some(coverage) = radial_region_view_submission(
                                frame_asset.handle,
                                snapshot.source_identity(),
                                pending.node_handle,
                                pending.presentation,
                                bounds,
                                pending.source_to_world,
                                camera,
                                viewport,
                                evidence_index,
                            )
                        {
                            presentation_radial_view_regions.push(coverage);
                        }

                        let reference_representation = active
                            .map(|active| active.representation)
                            .or_else(|| target.map(|target| target.representation))
                            .or(desired_representation);
                        if let Some(reference_representation) = reference_representation {
                            append_myth_stream_reference_representation(
                                &snapshot,
                                reference_representation,
                                active_visible && active_gpu_resident,
                                evidence_index,
                                region_reference_offset,
                                region_reference_count,
                                &mut pages,
                            );
                        }

                        if active_visible && !active_gpu_resident {
                            let recover_active = target
                                .map(|target| target.representation)
                                .is_none_or(|target| {
                                    active.is_some_and(|active| active.representation == target)
                                });
                            if recover_active
                                && let Some(active) = active
                                && active.demand.state() == MythGaussianStreamDemandState::CpuReady
                            {
                                append_myth_stream_residency_touches(
                                    &snapshot,
                                    frame_asset.handle,
                                    active.demand.pages(),
                                    &mut claimed_mgs_prefetch_pages,
                                    &mut pages,
                                );
                            }
                        }

                        if planned_visible
                            && let Some(target) = target
                            && target.demand.state() == MythGaussianStreamDemandState::CpuReady
                            && let Some(page_keys) =
                                myth_stream_demand_page_keys(&snapshot, &target.demand)
                        {
                            let complete = append_myth_stream_residency_touches(
                                &snapshot,
                                frame_asset.handle,
                                target.demand.pages(),
                                &mut claimed_mgs_prefetch_pages,
                                &mut pages,
                            );
                            if complete {
                                mgs_target_commits.push(MgsTargetCommit {
                                    key: pending.key,
                                    incarnation,
                                    region: region_id,
                                    generation: target.generation,
                                    token: target.demand.token(),
                                    page_keys,
                                });
                            }
                        }
                    }
                }
            }

            let pages = merge_myth_stream_segments(pages);
            let num_points_u64 = pages.iter().fold(0_u64, |total, page| {
                total.saturating_add(u64::from(page.source_count))
            });
            let Ok(num_points) = u32::try_from(num_points_u64) else {
                log::warn!("Skipping MGS instance whose active selection exceeds u32 splats");
                continue;
            };
            static_candidate_count = static_candidate_count.saturating_add(num_points_u64);
            let metadata = &frame_asset.asset;
            let settings = metadata.settings();
            ordered_plans.push(OrderedGaussianPlan {
                plan: GaussianInstancePlan {
                    workset_index: 0,
                    asset_index: pending.asset_index,
                    node_handle: pending.node_handle,
                    handle: frame_asset.handle,
                    pick_token: 0,
                    num_points,
                    active_capacity: 0,
                    page_plan_start: 0,
                    page_plan_count: 0,
                    sh_degree: metadata.sh_degree(),
                    mip_splatting: settings.mip_splatting,
                    kernel_size: settings.kernel_size,
                    scene_extent: metadata.scene_extent().max(1e-5),
                    appearance_encoding_flag: appearance_encoding_flag(
                        settings.appearance_encoding,
                    ),
                    compositing_domain_flag: compositing_domain_flag(self.compositing_domain),
                    presentation: pending.presentation,
                    lod_constraint: pending.lod_constraint,
                    source_to_world: pending.source_to_world.to_cols_array(),
                    node_model_signature: matrix_signature(pending.model_matrix),
                },
                reference_count,
                reference_offset: 0,
                distance_sq: pending.distance_sq,
                #[cfg(feature = "3dgs-sog")]
                streamed_pages: None,
                #[cfg(feature = "3dgs-sog")]
                streamed_evidence_base: 0,
                mgs_pages: Some(pages),
            });
        }

        #[cfg(feature = "3dgs-sog")]
        let presentation_execution_evidence_count = presentation_evidence_count;

        #[cfg(feature = "3dgs-sog")]
        {
            // Static candidates occupy the single view-domain workset before
            // streamed LODs.
            let device_capacity = u64::from(view_workset_device_capacity(
                device,
                sort_config,
                self.workset_policy.max_active_splats,
            ));
            // The environment payload is rendered once per streamed instance
            // and cannot change LOD. Count it together with static splats as
            // fixed occupancy so leaf selection respects both the physical
            // workset capacity and the application scene budget.
            let mut environment_candidate_count = 0_u64;
            for pending in &pending_streamed {
                let frame_asset = &frame_assets[pending.asset_index as usize];
                let snapshot = frame_asset
                    .stream
                    .as_ref()
                    .expect("pending streamed instance lost its frame snapshot");
                if let Some(environment) = snapshot.payload(StreamedSogPayloadId::Environment) {
                    environment_candidate_count =
                        environment_candidate_count.saturating_add(environment.range_count());
                }
            }
            let fixed_candidate_count =
                static_candidate_count.saturating_add(environment_candidate_count);
            let current_instance_keys: FxHashSet<_> =
                pending_streamed.iter().map(|pending| pending.key).collect();
            let scene_changed =
                self.streamed_scenes
                    .get(&scene_evaluation_key)
                    .is_none_or(|cached| {
                        cached.static_splat_count != static_candidate_count
                            || cached.environment_splat_count != environment_candidate_count
                            || cached.instance_keys != current_instance_keys
                    });
            let camera_position = Vec3::from(camera.position);
            let camera_to_world = camera.view_matrix.inverse();
            let camera_forward = camera_to_world
                .transform_vector3(-Vec3::Z)
                .normalize_or_zero();
            let camera_up = camera_to_world
                .transform_vector3(Vec3::Y)
                .normalize_or_zero();
            let evaluation_required = !pending_streamed.is_empty()
                && (scene_changed
                    || pending_streamed.iter().any(|pending| {
                        let frame_asset = &frame_assets[pending.asset_index as usize];
                        let leaf_count = frame_asset
                            .stream
                            .as_ref()
                            .expect("pending streamed instance lost its frame snapshot")
                            .manifest()
                            .leaves()
                            .len();
                        streamed_evaluation_required(
                            self.streamed_instances.get(&pending.key),
                            pending,
                            frame_asset.version,
                            leaf_count,
                            self.streaming_policy,
                            camera_position,
                            camera_forward,
                            camera_up,
                            frame_epoch,
                        )
                    }));

            if evaluation_required {
                let visible_masks = pending_streamed
                    .iter()
                    .map(|pending| {
                        let snapshot = frame_assets[pending.asset_index as usize]
                            .stream
                            .as_ref()
                            .expect("pending streamed instance lost its frame snapshot");
                        streamed_leaf_visibility(
                            snapshot,
                            pending.source_to_world,
                            pending.presentation_bounds,
                            camera,
                            pending.viewport,
                            pending.kernel_size,
                        )
                    })
                    .collect::<Vec<_>>();
                let inputs = pending_streamed
                    .iter()
                    .zip(&visible_masks)
                    .map(|(pending, visible_leaves)| {
                        let snapshot = frame_assets[pending.asset_index as usize]
                            .stream
                            .as_ref()
                            .expect("pending streamed instance lost its frame snapshot");
                        GaussianStreamingSceneInput {
                            manifest: snapshot.manifest(),
                            view: pending.view,
                            visible_leaves,
                            coarsest_only: matches!(
                                pending.lod_constraint,
                                GaussianLodConstraint::CoarsestOnly
                            ),
                        }
                    })
                    .collect::<Vec<_>>();
                match plan_streamed_sog_workset_lods(
                    &inputs,
                    fixed_candidate_count,
                    device_capacity,
                    self.streaming_policy,
                    next_budget_scale,
                ) {
                    Ok(scene_plan) => {
                        next_budget_scale = scene_plan.next_budget_scale;
                        budget_scale_update = scene_plan.budget_scale_update;
                        for (pending, plan) in pending_streamed.iter().zip(scene_plan.plans) {
                            let frame_asset = &frame_assets[pending.asset_index as usize];
                            let snapshot = frame_asset
                                .stream
                                .as_ref()
                                .expect("pending streamed instance lost its frame snapshot");
                            let leaves = snapshot
                                .manifest()
                                .leaves()
                                .iter()
                                .zip(plan.selections())
                                .map(|(leaf, selection)| CachedStreamedLeafSelection {
                                    visible: selection.visible,
                                    desired: selection.budgeted_lod.map(|lod| {
                                        leaf.lod(lod)
                                            .expect(
                                                "planner returned an unavailable Streamed SOG LOD",
                                            )
                                            .id()
                                    }),
                                    world_distance: selection.world_distance,
                                })
                                .collect();
                            self.streamed_instances
                                .entry(pending.key)
                                .or_default()
                                .evaluation = Some(StreamedEvaluationCache {
                                frame_epoch,
                                asset_version: frame_asset.version,
                                model_signature: streamed_model_signature(pending.model_matrix),
                                lod_constraint: pending.lod_constraint,
                                presentation_bounds_signature: pending
                                    .presentation_bounds
                                    .signature(),
                                camera_position,
                                camera_forward,
                                camera_up,
                                tan_half_vertical_fov: pending.view.tan_half_vertical_fov,
                                tan_half_horizontal_fov: pending.view.tan_half_horizontal_fov,
                                viewport: pending.viewport,
                                kernel_size_bits: pending.kernel_size.to_bits(),
                                // Store the application policy, not the
                                // adaptive scale. Scale advances at the next
                                // normal 10-frame evaluation instead of
                                // forcing a new LOD transaction every frame.
                                policy: self.streaming_policy,
                                leaves,
                            });
                        }
                        self.streamed_scenes.insert(
                            scene_evaluation_key,
                            StreamedSceneEvaluationState {
                                instance_keys: current_instance_keys,
                                static_splat_count: static_candidate_count,
                                environment_splat_count: environment_candidate_count,
                                last_seen_epoch: frame_epoch,
                            },
                        );
                    }
                    Err(error) => {
                        log::warn!("Skipping invalid Streamed SOG frame plan: {error}");
                    }
                }
            } else if pending_streamed.is_empty() {
                self.streamed_scenes.insert(
                    scene_evaluation_key,
                    StreamedSceneEvaluationState {
                        instance_keys: current_instance_keys,
                        static_splat_count: static_candidate_count,
                        environment_splat_count: environment_candidate_count,
                        last_seen_epoch: frame_epoch,
                    },
                );
            }
            if let Some(cached) = self.streamed_scenes.get_mut(&scene_evaluation_key) {
                cached.last_seen_epoch = frame_epoch;
            }

            let mut demands: FxHashMap<
                GaussianAssetHandle,
                Vec<(StreamedSogChunkId, StreamDemandAccumulator)>,
            > = FxHashMap::default();
            let mut resident_page_key_snapshots: FxHashMap<
                (GaussianAssetHandle, u64),
                Arc<[GaussianSourcePageKey]>,
            > = FxHashMap::default();
            for pending in pending_streamed {
                let frame_asset = &frame_assets[pending.asset_index as usize];
                let snapshot = frame_asset
                    .stream
                    .as_ref()
                    .expect("streamed frame asset lost its exact snapshot")
                    .clone();
                let aggregated_source_demands =
                    demands.entry(frame_asset.handle).or_insert_with(|| {
                        snapshot
                            .manifest()
                            .chunks()
                            .iter()
                            .map(|chunk| (chunk.id(), StreamDemandAccumulator::default()))
                            .collect()
                    });
                residency.observe_source(
                    frame_asset.handle,
                    frame_asset.version,
                    frame_asset.residency_identity(),
                );
                let source_key = (frame_asset.handle, snapshot.source_identity());
                // One physical-membership snapshot answers every Environment
                // and leaf closure query for this source. Hotel-scale SSOG
                // manifests have thousands of logical Regions but only a
                // comparatively small set of resident physical Pages.
                let resident_page_keys = resident_page_key_snapshots
                    .entry(source_key)
                    .or_insert_with(|| {
                        residency
                            .source_resident_page_keys_snapshot(frame_asset.handle)
                            .unwrap_or_default()
                    });
                let source_index = if let Some(index) = presentation_source_indices.get(&source_key)
                {
                    *index
                } else {
                    let index = u32::try_from(presentation_sources.len())
                        .expect("Gaussian presentation source count exceeds u32");
                    presentation_source_indices.insert(source_key, index);
                    presentation_sources.push(GaussianStreamingSourceSubmission {
                        handle: frame_asset.handle,
                        source_identity: snapshot.source_identity(),
                        kind: GaussianStreamingSourceKind::StreamedSog,
                        region_start: 0,
                        region_count: 0,
                    });
                    presentation_region_buckets.push(Vec::new());
                    index
                };
                let state = self.streamed_instances.entry(pending.key).or_default();
                state.last_seen_epoch = frame_epoch;
                let Some(evaluation) = state.evaluation.as_ref() else {
                    continue;
                };
                let evaluation_frame_epoch = evaluation.frame_epoch;
                if state.leaves.len() != snapshot.manifest().leaves().len() {
                    state.leaves =
                        vec![StreamedLeafState::default(); snapshot.manifest().leaves().len()];
                }
                debug_assert_eq!(evaluation.leaves.len(), state.leaves.len());
                let streamed_instance_index = u32::try_from(presentation_streamed_instances.len())
                    .expect("SSOG presentation instance count exceeds u32");
                presentation_streamed_instances.push(GaussianStreamedInstanceSubmission {
                    key: pending.key,
                    // Slot zero is reserved for the optional Environment;
                    // spatial leaf `n` occupies slot `n + 1`.
                    region_count: u32::try_from(state.leaves.len())
                        .expect("SSOG presentation Region count exceeds u32")
                        .checked_add(1)
                        .expect("SSOG presentation Region count exceeds u32"),
                });
                let committed_instance = committed_streamed_instances.get(&pending.key);
                let committed_state_live = committed_instance.is_some_and(|state| {
                    frame_epoch.saturating_sub(state.last_seen_frame)
                        <= STREAMED_INSTANCE_STATE_TTL_FRAMES
                });
                let committed_plan_revision =
                    committed_instance.map_or(0, |state| state.plan_revision);
                let cached_plan = state
                    .physical_plan
                    .as_ref()
                    .filter(|cached| {
                        cached_streamed_physical_plan_matches(
                            cached,
                            evaluation_frame_epoch,
                            snapshot.source_identity(),
                            snapshot.cache_revision(),
                            resident_page_keys,
                            committed_plan_revision,
                            committed_state_live,
                        )
                    })
                    .cloned();

                if let Some(cached) = cached_plan {
                    let evidence_base = presentation_evidence_count;
                    let cached_region_count = u32::try_from(cached.regions.len())
                        .expect("cached SSOG presentation Region count exceeds u32");
                    let replay = cached_streamed_region_replay(
                        &cached,
                        source_index,
                        evidence_base,
                        streamed_instance_index,
                        pending.key,
                        pending.lod_constraint,
                        Some(snapshot.clone()),
                    );
                    presentation_evidence_count = presentation_evidence_count
                        .checked_add(cached_region_count)
                        .expect("Gaussian presentation Region count exceeds u32");
                    presentation_streamed_region_replays.push(replay);
                    for demand in cached.chunk_demands.iter() {
                        let destination = aggregated_source_demands
                            .get_mut(demand.chunk.index() as usize)
                            .expect("cached SSOG chunk demand escaped its manifest");
                        debug_assert_eq!(destination.0, demand.chunk);
                        destination.1.references =
                            destination.1.references.saturating_add(demand.references);
                        destination.1.priority = destination.1.priority.max(demand.priority);
                    }
                    if !cached.pages.is_empty() {
                        let metadata = &frame_asset.asset;
                        let settings = metadata.settings();
                        ordered_plans.push(OrderedGaussianPlan {
                            plan: GaussianInstancePlan {
                                workset_index: 0,
                                asset_index: pending.asset_index,
                                node_handle: pending.key.node_handle,
                                handle: frame_asset.handle,
                                pick_token: 0,
                                num_points: cached.num_points,
                                active_capacity: 0,
                                page_plan_start: 0,
                                page_plan_count: 0,
                                sh_degree: metadata.sh_degree(),
                                mip_splatting: settings.mip_splatting,
                                kernel_size: settings.kernel_size,
                                scene_extent: metadata.scene_extent().max(1e-5),
                                appearance_encoding_flag: appearance_encoding_flag(
                                    settings.appearance_encoding,
                                ),
                                compositing_domain_flag: compositing_domain_flag(
                                    self.compositing_domain,
                                ),
                                presentation: pending.presentation,
                                lod_constraint: pending.lod_constraint,
                                source_to_world: pending.source_to_world.to_cols_array(),
                                node_model_signature: matrix_signature(pending.model_matrix),
                            },
                            reference_count: u64::from(cached.num_points),
                            reference_offset: 0,
                            distance_sq: pending.distance_sq,
                            streamed_pages: Some(Arc::clone(&cached.pages)),
                            streamed_evidence_base: evidence_base,
                            mgs_pages: None,
                        });
                    }
                    continue;
                }

                let evidence_base = presentation_evidence_count;
                let mut cached_regions = Vec::with_capacity(state.leaves.len().saturating_add(1));
                let mut instance_chunk_demands = snapshot
                    .manifest()
                    .chunks()
                    .iter()
                    .map(|chunk| (chunk.id(), StreamDemandAccumulator::default()))
                    .collect::<Vec<_>>();

                let mut active_segments = Vec::new();
                let mut target_segments = Vec::new();
                if snapshot.manifest().environment().is_some() {
                    let environment_active = streamed_payload_is_gpu_resident(
                        &snapshot,
                        StreamedSogPayloadId::Environment,
                        resident_page_keys,
                    );
                    let evidence_index = presentation_evidence_count;
                    let instance_evidence_index = evidence_index
                        .checked_sub(evidence_base)
                        .expect("SSOG Environment preceded its evidence base");
                    presentation_evidence_count = presentation_evidence_count
                        .checked_add(1)
                        .expect("Gaussian presentation Region count exceeds u32");
                    cached_regions.push(GaussianStreamedRegionSubmission {
                        streamed_region_index: 0,
                        authored_representation_count: 1,
                        active: environment_active.then_some(StreamedSogPayloadId::Environment),
                        desired: Some(StreamedSogPayloadId::Environment),
                        transition_target: (!environment_active)
                            .then_some(StreamedSogPayloadId::Environment),
                        recovering: false,
                    });
                    append_streamed_payload_segments(
                        &snapshot,
                        StreamedSogPayloadId::Environment,
                        if environment_active {
                            instance_evidence_index
                        } else {
                            u32::MAX
                        },
                        if environment_active {
                            &mut active_segments
                        } else {
                            &mut target_segments
                        },
                    );
                }

                for leaf_index in 0..state.leaves.len() {
                    let leaf = &snapshot.manifest().leaves()[leaf_index];
                    let selection = evaluation.leaves[leaf_index];
                    if !selection.visible {
                        continue;
                    }
                    let desired = selection
                        .desired
                        .expect("visible streamed leaf must have a desired LOD");
                    let leaf_state = &mut state.leaves[leaf_index];
                    update_streamed_leaf_state(
                        leaf_state,
                        leaf,
                        desired,
                        matches!(pending.lod_constraint, GaussianLodConstraint::Progressive),
                        |target| {
                            committed_instance.is_some_and(|instance| {
                                let region_index = leaf_index + 1;
                                let committed = &instance.regions[region_index];
                                frame_epoch.saturating_sub(
                                    committed_streamed_region_last_seen_frame(
                                        instance,
                                        region_index,
                                    ),
                                ) <= STREAMED_INSTANCE_STATE_TTL_FRAMES
                                    && committed.gpu_resident
                                    && committed.target
                                        == Some(streamed_representation_key(
                                            snapshot.manifest(),
                                            target,
                                        ))
                            }) && streamed_payload_is_gpu_resident(
                                &snapshot,
                                StreamedSogPayloadId::Range(target),
                                resident_page_keys,
                            )
                        },
                    );

                    let evidence_index = presentation_evidence_count;
                    let instance_evidence_index = evidence_index
                        .checked_sub(evidence_base)
                        .expect("SSOG spatial Region preceded its evidence base");
                    presentation_evidence_count = presentation_evidence_count
                        .checked_add(1)
                        .expect("Gaussian presentation Region count exceeds u32");
                    let logical_active = leaf_state.active;
                    let mut presented_active = None;
                    let mut recovering = false;
                    let priority = (1.0 + selection.world_distance.max(0.0)).recip();
                    if let Some(active) = logical_active {
                        add_stream_chunk_demand(
                            &mut instance_chunk_demands,
                            snapshot.manifest(),
                            active,
                            priority,
                        );
                        let active_id = StreamedSogPayloadId::Range(active);
                        let cpu_payload_available = snapshot.payload(active_id).is_some();
                        let resident_for_draw = cpu_payload_available
                            && streamed_payload_is_gpu_resident(
                                &snapshot,
                                active_id,
                                resident_page_keys,
                            );
                        if resident_for_draw {
                            presented_active = Some(active);
                            append_streamed_payload_segments(
                                &snapshot,
                                active_id,
                                instance_evidence_index,
                                &mut active_segments,
                            );
                        } else {
                            recovering = true;
                            // Re-establish an evicted logical active atomically;
                            // never expose only the subset uploaded this frame.
                            if cpu_payload_available {
                                append_streamed_payload_segments(
                                    &snapshot,
                                    active_id,
                                    u32::MAX,
                                    &mut target_segments,
                                );
                            }
                            if let Some((fallback, fallback_resident)) = streamed_recovery_fallback(
                                leaf,
                                active,
                                |range| {
                                    streamed_payload_is_gpu_resident(
                                        &snapshot,
                                        StreamedSogPayloadId::Range(range),
                                        resident_page_keys,
                                    )
                                },
                                |range| {
                                    snapshot
                                        .payload(StreamedSogPayloadId::Range(range))
                                        .is_some()
                                },
                            ) {
                                add_stream_chunk_demand(
                                    &mut instance_chunk_demands,
                                    snapshot.manifest(),
                                    fallback,
                                    priority,
                                );
                                let fallback_id = StreamedSogPayloadId::Range(fallback);
                                if fallback_resident {
                                    presented_active = Some(fallback);
                                }
                                append_streamed_payload_segments(
                                    &snapshot,
                                    fallback_id,
                                    if fallback_resident {
                                        instance_evidence_index
                                    } else {
                                        u32::MAX
                                    },
                                    if fallback_resident {
                                        &mut active_segments
                                    } else {
                                        &mut target_segments
                                    },
                                );
                            }
                        }
                    }
                    if let Some(target) = leaf_state.target {
                        add_stream_chunk_demand(
                            &mut instance_chunk_demands,
                            snapshot.manifest(),
                            target,
                            priority,
                        );
                        append_streamed_payload_segments(
                            &snapshot,
                            StreamedSogPayloadId::Range(target),
                            u32::MAX,
                            &mut target_segments,
                        );
                    }

                    // Public `active` describes the Representation actually
                    // selected for this submitted frame. During recovery that
                    // may be a resident fallback while the renderer restores
                    // the instance's preferred logical active closure.
                    let transition = leaf_state
                        .target
                        .or_else(|| recovering.then_some(logical_active).flatten());
                    cached_regions.push(GaussianStreamedRegionSubmission {
                        streamed_region_index: u32::try_from(leaf_index)
                            .expect("Streamed SOG leaf index exceeds u32")
                            .checked_add(1)
                            .expect("Streamed SOG Region index exceeds u32"),
                        authored_representation_count: u32::try_from(
                            leaf.lods().iter().flatten().count(),
                        )
                        .expect("Streamed SOG authored LOD count exceeds u32"),
                        active: presented_active.map(StreamedSogPayloadId::Range),
                        desired: Some(StreamedSogPayloadId::Range(desired)),
                        transition_target: transition.map(StreamedSogPayloadId::Range),
                        recovering,
                    });
                }

                let mut streamed_pages = merge_streamed_active_segments(active_segments);
                let num_points_u64 = streamed_pages
                    .iter()
                    .try_fold(0_u64, |total, page| {
                        total.checked_add(u64::from(page.source_count))
                    })
                    .expect("active Streamed SOG interval total overflowed u64");
                let num_points = u32::try_from(num_points_u64)
                    .expect("active Streamed SOG instance exceeds u32 point capacity");

                // Active dispatches already touch their physical page. Add at
                // most one zero-dispatch prefetch for every other target page.
                let mut requested_keys: FxHashSet<_> = streamed_pages
                    .iter()
                    .map(|page| page.source_page_key)
                    .collect();
                target_segments.sort_unstable_by_key(|page| page.source_page_key);
                for target in target_segments {
                    if requested_keys.insert(target.source_page_key) {
                        streamed_pages.push(StreamedPagePlan {
                            payload_index: target.payload_index,
                            page_index: target.page_index,
                            source_page_key: target.source_page_key,
                            point_count: target.point_count,
                            source_start: 0,
                            source_count: 0,
                            source_kind: target.source_kind,
                            evidence_spans: Arc::default(),
                        });
                    }
                }

                let streamed_pages: Arc<[StreamedPagePlan]> = streamed_pages.into();
                let instance_chunk_demands = instance_chunk_demands
                    .into_iter()
                    .filter(|(_, demand)| demand.references != 0)
                    .map(|(chunk, demand)| StreamedSogChunkDemand {
                        chunk,
                        references: demand.references,
                        priority: demand.priority,
                    })
                    .collect::<Vec<_>>();
                for demand in &instance_chunk_demands {
                    let destination = aggregated_source_demands
                        .get_mut(demand.chunk.index() as usize)
                        .expect("SSOG chunk demand escaped its manifest");
                    debug_assert_eq!(destination.0, demand.chunk);
                    destination.1.references =
                        destination.1.references.saturating_add(demand.references);
                    destination.1.priority = destination.1.priority.max(demand.priority);
                }

                debug_assert_eq!(
                    cached_regions.len(),
                    presentation_evidence_count.saturating_sub(evidence_base) as usize
                );
                // A camera/evaluation revision may invalidate physical Pages
                // without changing the normalized logical Region plan. Keep
                // the exact prior Arc in that case so the transactional
                // presentation replay can remain on its zero-fill fast path.
                // Ordered equality is deterministic and intentionally avoids
                // a hash in this per-view extraction hot path.
                let cached_regions =
                    intern_cached_streamed_regions(state.physical_plan.as_ref(), cached_regions);
                let cached = CachedStreamedPhysicalPlan {
                    key: CachedStreamedPhysicalPlanKey {
                        evaluation_frame_epoch,
                        source_identity: snapshot.source_identity(),
                        cache_revision: snapshot.cache_revision(),
                        resident_page_keys: Arc::clone(resident_page_keys),
                        committed_plan_revision,
                        committed_state_live,
                    },
                    regions: cached_regions,
                    pages: streamed_pages,
                    chunk_demands: instance_chunk_demands.into(),
                    num_points,
                };
                presentation_streamed_region_replays.push(cached_streamed_region_replay(
                    &cached,
                    source_index,
                    evidence_base,
                    streamed_instance_index,
                    pending.key,
                    pending.lod_constraint,
                    Some(snapshot.clone()),
                ));
                state.physical_plan = Some(cached.clone());

                if !cached.pages.is_empty() {
                    let metadata = &frame_asset.asset;
                    let settings = metadata.settings();
                    ordered_plans.push(OrderedGaussianPlan {
                        plan: GaussianInstancePlan {
                            workset_index: 0,
                            asset_index: pending.asset_index,
                            node_handle: pending.key.node_handle,
                            handle: frame_asset.handle,
                            pick_token: 0,
                            num_points,
                            // Assigned from the complete view workset.
                            active_capacity: 0,
                            page_plan_start: 0,
                            page_plan_count: 0,
                            sh_degree: metadata.sh_degree(),
                            mip_splatting: settings.mip_splatting,
                            kernel_size: settings.kernel_size,
                            scene_extent: metadata.scene_extent().max(1e-5),
                            appearance_encoding_flag: appearance_encoding_flag(
                                settings.appearance_encoding,
                            ),
                            compositing_domain_flag: compositing_domain_flag(
                                self.compositing_domain,
                            ),
                            presentation: pending.presentation,
                            lod_constraint: pending.lod_constraint,
                            source_to_world: pending.source_to_world.to_cols_array(),
                            node_model_signature: matrix_signature(pending.model_matrix),
                        },
                        reference_count: u64::from(num_points),
                        reference_offset: 0,
                        distance_sq: pending.distance_sq,
                        streamed_pages: Some(Arc::clone(&cached.pages)),
                        streamed_evidence_base: evidence_base,
                        mgs_pages: None,
                    });
                }
            }

            for (handle, source_demands) in demands {
                let source_demands = source_demands
                    .into_iter()
                    .filter(|(_, demand)| demand.references != 0)
                    .map(|(chunk, demand)| StreamedSogChunkDemand {
                        chunk,
                        references: demand.references,
                        priority: demand.priority,
                    })
                    .collect::<Vec<_>>();
                let _ =
                    assets.submit_streamed_sog_chunk_demands(handle, frame_epoch, &source_demands);
            }
        }

        #[cfg(feature = "3dgs-sog")]
        presentation_streamed_region_replays.sort_by_key(|replay| replay.source_index);
        #[cfg(feature = "3dgs-sog")]
        assign_presentation_source_region_ranges(
            &mut presentation_sources,
            &presentation_region_buckets
                .iter()
                .map(|bucket| {
                    u32::try_from(bucket.len())
                        .expect("Gaussian presentation Region count exceeds u32")
                })
                .collect::<Vec<_>>(),
            &presentation_streamed_region_replays,
        );
        let mut presentation_regions = Vec::new();
        #[cfg(not(feature = "3dgs-sog"))]
        let mut region_start = 0_u32;
        for (source_index, (source, bucket)) in presentation_sources
            .iter_mut()
            .zip(presentation_region_buckets)
            .enumerate()
        {
            #[cfg(not(feature = "3dgs-sog"))]
            {
                let _ = source_index;
                source.region_start = region_start;
                source.region_count = u32::try_from(bucket.len())
                    .expect("Gaussian presentation Region count exceeds u32");
                region_start = region_start
                    .checked_add(source.region_count)
                    .expect("Gaussian presentation Region prefix exceeds u32");
            }
            #[cfg(feature = "3dgs-sog")]
            let _ = (source_index, source);
            presentation_regions.extend(bucket);
        }
        let presentation_submission = GaussianPresentationSubmission {
            submitted_frame: frame_epoch,
            scene_id: scene.scene_id,
            camera_id: camera.camera_id,
            camera_cut: camera.camera_cut != 0,
            sources: presentation_sources.into(),
            regions: presentation_regions.into(),
            radial_view_regions: presentation_radial_view_regions.into(),
            #[cfg(feature = "3dgs-sog")]
            streamed_instances: presentation_streamed_instances.into(),
            #[cfg(feature = "3dgs-sog")]
            streamed_region_replays: presentation_streamed_region_replays.into(),
            evidence: Arc::new(GaussianPresentationAttemptEvidence::with_region_count(
                presentation_evidence_count as usize,
            )),
        };

        // Camera distance remains useful for upload priority, but it must not
        // define the sampling domain: two instances crossing in depth would
        // otherwise exchange their quota rounding and sampled source prefix.
        assign_stable_reference_instance_offsets(&mut ordered_plans);
        ordered_plans.sort_by(|left, right| {
            left.distance_sq
                .partial_cmp(&right.distance_sq)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if ordered_plans.is_empty() {
            if presentation_submission.sources.is_empty() {
                return None;
            }
            let device_capacity = view_workset_device_capacity(
                device,
                sort_config,
                self.workset_policy.max_active_splats,
            );
            return Some(GaussianExtract {
                assets: frame_assets,
                worksets: Vec::new(),
                plans: Vec::new(),
                page_plans: Vec::new(),
                compositing_domain: self.compositing_domain,
                sort_config,
                page_dispatch_stride: align_up(
                    GPU_PAGE_DISPATCH_SIZE,
                    u64::from(device.limits().min_uniform_buffer_offset_alignment)
                        .max(GPU_PAGE_DISPATCH_SIZE),
                ),
                residency_request_epoch: frame_epoch,
                workset_submission: GaussianWorksetSubmission::reference_only(
                    frame_epoch,
                    scene.scene_id,
                    camera.camera_id,
                    0,
                    device_capacity,
                ),
                presentation_submission,
                mgs_target_commits,
                pick_sample: None,
                #[cfg(feature = "rdg_bench_support")]
                visible_sample: None,
            });
        }

        if let Some(sample) = pick_sample {
            for ordered in &mut ordered_plans {
                let frame_asset = &frame_assets[ordered.plan.asset_index as usize];
                ordered.plan.pick_token = sample.register_instance(GaussianPickProvenance {
                    node: ordered.plan.node_handle,
                    asset: frame_asset.handle,
                    version: frame_asset.version,
                    identity: frame_asset.identity,
                    source_identity: frame_asset.asset.source_identity(),
                    model_signature: ordered.plan.node_model_signature,
                    presentation: ordered.plan.presentation,
                    lod_constraint: ordered.plan.lod_constraint,
                });
            }
        }

        let candidate_count = ordered_plans
            .iter()
            .try_fold(0_u64, |total, ordered| {
                total.checked_add(u64::from(ordered.plan.num_points))
            })
            .expect("Gaussian view-workset candidate count overflowed u64");
        let reference_count = ordered_plans
            .iter()
            .try_fold(0_u64, |total, ordered| {
                total.checked_add(ordered.reference_count)
            })
            .expect("Gaussian view-workset reference count overflowed u64");
        let has_prefetch_pages = ordered_plans.iter().any(|ordered| {
            ordered
                .mgs_pages
                .as_ref()
                .is_some_and(|pages| pages.iter().any(|page| page.source_count == 0))
                || {
                    #[cfg(feature = "3dgs-sog")]
                    {
                        ordered
                            .streamed_pages
                            .as_ref()
                            .is_some_and(|pages| pages.iter().any(|page| page.source_count == 0))
                    }
                    #[cfg(not(feature = "3dgs-sog"))]
                    {
                        false
                    }
                }
        });
        // Candidate population may temporarily exceed the desired reference
        // population while an active fine Representation remains visible
        // until its coarser target commits atomically. Page quotas below bind
        // either population to the same hard capacity without feeding that
        // transient active count back into the stable reference domain.
        let device_capacity = u64::from(view_workset_device_capacity(
            device,
            sort_config,
            self.workset_policy.max_active_splats,
        ));
        let device_capacity_u32 =
            u32::try_from(device_capacity).expect("Gaussian device workset capacity exceeds u32");
        // Publish the real post-LOD reference population when Region
        // visibility rejects every candidate. With no explicit residency
        // prefetch, Composer recognizes the empty GPU payload and stages no
        // Gaussian pass; zero-dispatch closures continue below.
        if candidate_count == 0 && !has_prefetch_pages {
            if reference_count == 0 {
                return None;
            }
            return Some(GaussianExtract {
                assets: frame_assets,
                worksets: Vec::new(),
                plans: Vec::new(),
                page_plans: Vec::new(),
                compositing_domain: self.compositing_domain,
                sort_config,
                page_dispatch_stride: align_up(
                    GPU_PAGE_DISPATCH_SIZE,
                    u64::from(device.limits().min_uniform_buffer_offset_alignment)
                        .max(GPU_PAGE_DISPATCH_SIZE),
                ),
                residency_request_epoch: frame_epoch,
                workset_submission: GaussianWorksetSubmission::reference_only(
                    frame_epoch,
                    scene.scene_id,
                    camera.camera_id,
                    reference_count,
                    device_capacity_u32,
                ),
                presentation_submission,
                mgs_target_commits,
                pick_sample: None,
                #[cfg(feature = "rdg_bench_support")]
                visible_sample: None,
            });
        }
        // Preserve the public non-zero scene-budget contract as an additional
        // workset ceiling. Only zero changes semantics: it no longer causes the
        // LOD planner itself to coarsen to the device-derived capacity.
        let hard_capacity =
            workset_hard_capacity(device_capacity, self.mgs_streaming_policy.splat_budget);
        let hard_capacity_u32 =
            u32::try_from(hard_capacity).expect("Gaussian hard workset capacity exceeds u32");
        let fill_capacity = candidate_count.min(hard_capacity);
        let sampling_required = match self.workset_policy.budget_strategy {
            GaussianBudgetStrategy::PreserveReferenceDensity => reference_count > hard_capacity,
            GaussianBudgetStrategy::FillVisible => candidate_count > hard_capacity,
        };
        for ordered in &ordered_plans {
            let frame_asset = &mut frame_assets[ordered.plan.asset_index as usize];
            if frame_asset.batched && sampling_required {
                // The whole-asset path may only dispatch a fully selected
                // source. Fall back to the original bounded pages for this
                // view, and recompute both upload priority and table reuse from
                // the actual packing mode used by the page plans below.
                frame_asset.batched = false;
                frame_asset.fully_resident = self.compute.residency.source_has_resident_pages(
                    frame_asset.handle,
                    frame_asset.residency_identity(),
                    frame_asset
                        .asset
                        .pages()
                        .iter()
                        .map(|page| page.id().into()),
                );
            }
        }

        let mut worksets = Vec::new();
        let mut plans = Vec::with_capacity(ordered_plans.len());
        let mut page_plans = Vec::new();
        #[cfg(feature = "3dgs-sog")]
        let mut streamed_dispatch_evidence = Vec::new();
        let workset_index = 0;
        let instance_plan_start = 0;
        let workset_page_start = 0;
        for ordered in ordered_plans {
            #[cfg(feature = "3dgs-sog")]
            let streamed_evidence_base = ordered.streamed_evidence_base;
            let instance_reference_offset = ordered.reference_offset;
            let mut plan = ordered.plan;
            plan.workset_index = workset_index;
            let instance_plan_index =
                u32::try_from(plans.len()).expect("Gaussian instance plan count exceeds u32");
            plan.page_plan_start =
                u32::try_from(page_plans.len()).expect("Gaussian page plan count exceeds u32");

            if let Some(mgs_pages) = ordered.mgs_pages {
                let mut selection_offset = 0_u64;
                for page in mgs_pages {
                    page_plans.push(GaussianPageDispatchPlan {
                        retain_active_closure: true,
                        instance_plan_index,
                        asset_index: plan.asset_index,
                        frame_page_index: 0,
                        mgs_page_index: page.page_index,
                        #[cfg(feature = "3dgs-sog")]
                        stream_payload_index: 0,
                        source_page_key: page.source_page_key,
                        batched: false,
                        source_kind: page.source_kind,
                        point_count: page.point_count,
                        source_start: page.source_start,
                        source_count: page.source_count,
                        selection_offset,
                        reference_offset: instance_reference_offset
                            .checked_add(page.reference_offset)
                            .expect("MGS global reference offset overflowed u64"),
                        reference_count: page.reference_count,
                        reference_source_offset: page.representation_offset,
                        reference_source_count: page.representation_count,
                        sampling_stride: nested_sampling_stride(page.source_count),
                        selected_count: page.source_count,
                        streaming_region_index: page.streaming_region_index,
                    });
                    selection_offset = selection_offset
                        .checked_add(u64::from(page.source_count))
                        .expect("MGS streamed selection offset overflowed u64");
                }
                debug_assert_eq!(selection_offset, u64::from(plan.num_points));
                plan.page_plan_count = u32::try_from(page_plans.len())
                    .expect("Gaussian page plan count exceeds u32")
                    - plan.page_plan_start;
                plans.push(plan);
                continue;
            }

            #[cfg(feature = "3dgs-sog")]
            if let Some(streamed_pages) = ordered.streamed_pages {
                let mut selection_offset = 0_u64;
                for page in streamed_pages.iter() {
                    let dispatch_index = page_plans.len();
                    page_plans.push(GaussianPageDispatchPlan {
                        retain_active_closure: false,
                        instance_plan_index,
                        asset_index: plan.asset_index,
                        frame_page_index: page.page_index,
                        mgs_page_index: 0,
                        stream_payload_index: page.payload_index,
                        source_page_key: page.source_page_key,
                        batched: false,
                        source_kind: page.source_kind,
                        point_count: page.point_count,
                        source_start: page.source_start,
                        source_count: page.source_count,
                        selection_offset,
                        reference_offset: instance_reference_offset
                            .checked_add(selection_offset)
                            .expect("streamed global reference offset overflowed u64"),
                        reference_count: u64::from(page.source_count),
                        reference_source_offset: 0,
                        reference_source_count: u64::from(page.source_count),
                        sampling_stride: 0,
                        // Reassigned across the complete view workset below.
                        selected_count: page.source_count,
                        // SSOG draw ownership is physical-Page based. Region
                        // evidence is attributed from `evidence_spans` once
                        // budget sampling has assigned the dispatch count.
                        streaming_region_index: u32::MAX,
                    });
                    if !page.evidence_spans.is_empty() {
                        streamed_dispatch_evidence.push((
                            dispatch_index,
                            streamed_evidence_base,
                            Arc::clone(&page.evidence_spans),
                        ));
                    }
                    selection_offset = selection_offset
                        .checked_add(u64::from(page.source_count))
                        .expect("Gaussian streamed selection offset overflowed u64");
                }
                debug_assert_eq!(selection_offset, u64::from(plan.num_points));
                plan.page_plan_count = u32::try_from(page_plans.len())
                    .expect("Gaussian page plan count exceeds u32")
                    - plan.page_plan_start;
                plans.push(plan);
                continue;
            }

            let asset = &frame_assets[plan.asset_index as usize].asset;
            // A whole-asset dispatch is safe only when no global workset
            // sampling is required. Sampled pages rely on the shader's
            // <=65,536-point overflow bound, while a batched asset may be
            // millions of points.
            if frame_assets[plan.asset_index as usize].batched {
                page_plans.push(GaussianPageDispatchPlan {
                    retain_active_closure: false,
                    instance_plan_index,
                    asset_index: plan.asset_index,
                    frame_page_index: 0,
                    mgs_page_index: 0,
                    #[cfg(feature = "3dgs-sog")]
                    stream_payload_index: 0,
                    source_page_key: BATCHED_STATIC_PAGE_ID.into(),
                    batched: true,
                    source_kind: GaussianSourceKind::MythPackedV1,
                    point_count: plan.num_points,
                    source_start: 0,
                    source_count: plan.num_points,
                    selection_offset: 0,
                    reference_offset: instance_reference_offset,
                    reference_count: u64::from(plan.num_points),
                    reference_source_offset: 0,
                    reference_source_count: u64::from(plan.num_points),
                    sampling_stride: 0,
                    selected_count: plan.num_points,
                    streaming_region_index: u32::MAX,
                });
            } else {
                let source_to_world = Mat4::from_cols_array(&plan.source_to_world);
                let mut append_page = |page_index: usize, page: &GaussianPage| {
                    let point_count = u32::try_from(page.point_count())
                        .expect("Gaussian page point count exceeds u32");
                    page_plans.push(GaussianPageDispatchPlan {
                        retain_active_closure: false,
                        instance_plan_index,
                        asset_index: plan.asset_index,
                        frame_page_index: u32::try_from(page_index)
                            .expect("Gaussian page index exceeds u32"),
                        mgs_page_index: 0,
                        #[cfg(feature = "3dgs-sog")]
                        stream_payload_index: 0,
                        source_page_key: page.id().into(),
                        batched: false,
                        source_kind: gaussian_source_kind(page),
                        point_count,
                        source_start: 0,
                        source_count: point_count,
                        selection_offset: page.point_offset(),
                        reference_offset: instance_reference_offset
                            .checked_add(page.point_offset())
                            .expect("static global reference offset overflowed u64"),
                        reference_count: u64::from(point_count),
                        reference_source_offset: 0,
                        reference_source_count: u64::from(point_count),
                        sampling_stride: 0,
                        selected_count: point_count,
                        streaming_region_index: u32::MAX,
                    });
                };
                if frame_assets[plan.asset_index as usize].fully_resident {
                    for (page_index, page) in asset.pages().iter().enumerate() {
                        append_page(page_index, page);
                    }
                } else {
                    let mut page_order: Vec<_> = asset
                        .pages()
                        .iter()
                        .enumerate()
                        .map(|(page_index, page)| {
                            let local = page.aabb_min() * 0.5 + page.aabb_max() * 0.5;
                            let distance = camera.position.distance_squared(Vec3A::from(
                                source_to_world.transform_point3(local),
                            ));
                            (page_index, distance)
                        })
                        .collect();
                    page_order.sort_unstable_by(|left, right| {
                        left.1
                            .total_cmp(&right.1)
                            .then_with(|| left.0.cmp(&right.0))
                    });
                    for (page_index, _) in page_order {
                        append_page(page_index, &asset.pages()[page_index]);
                    }
                }
            }
            plan.page_plan_count = u32::try_from(page_plans.len())
                .expect("Gaussian page plan count exceeds u32")
                - plan.page_plan_start;
            plans.push(plan);
        }
        let instance_plan_end = plans.len();
        let mut instance_offset = 0_u64;
        let mut preserve_selected_total = 0_u64;
        let mut selected_total = 0_u64;
        for instance in &mut plans[instance_plan_start as usize..instance_plan_end] {
            let page_start = instance.page_plan_start as usize;
            let page_end = page_start + instance.page_plan_count as usize;
            let mut instance_selected = 0_u64;
            for page in &mut page_plans[page_start..page_end] {
                let candidate_offset = instance_offset
                    .checked_add(page.selection_offset)
                    .expect("Gaussian global selection offset overflowed u64");
                let (preserve_selected, selected) = page_workset_splat_counts(
                    self.workset_policy.budget_strategy,
                    page.reference_offset,
                    page.reference_count,
                    page.reference_source_offset,
                    page.reference_source_count,
                    candidate_offset,
                    page.source_count,
                    reference_count,
                    candidate_count,
                    hard_capacity_u32,
                );
                preserve_selected_total = preserve_selected_total
                    .checked_add(u64::from(preserve_selected))
                    .expect("Gaussian preserved selection count overflowed u64");
                page.selected_count = selected;
                assert!(
                    !page.batched || page.selected_count == page.source_count,
                    "a batched Gaussian dispatch must never enter the sampled-page shader path"
                );
                instance_selected = instance_selected
                    .checked_add(u64::from(page.selected_count))
                    .expect("Gaussian instance selected count overflowed u64");
            }
            instance.active_capacity = u32::try_from(instance_selected)
                .expect("Gaussian instance selected count exceeds u32");
            selected_total = selected_total
                .checked_add(instance_selected)
                .expect("Gaussian view-workset selected count overflowed u64");
            instance_offset = instance_offset
                .checked_add(u64::from(instance.num_points))
                .expect("Gaussian instance prefix overflowed u64");
        }
        debug_assert_eq!(instance_offset, candidate_count);
        debug_assert!(preserve_selected_total <= hard_capacity);
        if matches!(
            self.workset_policy.budget_strategy,
            GaussianBudgetStrategy::FillVisible
        ) {
            debug_assert_eq!(selected_total, fill_capacity);
        } else {
            debug_assert_eq!(selected_total, preserve_selected_total);
        }
        debug_assert_eq!(
            page_plans[workset_page_start..]
                .iter()
                .map(|page| u64::from(page.source_count))
                .sum::<u64>(),
            candidate_count
        );

        #[cfg(feature = "3dgs-sog")]
        let presentation_submission = {
            let mut precomputed_selected_splats = vec![0_u64; presentation_evidence_count as usize];
            for (dispatch_index, evidence_base, spans) in streamed_dispatch_evidence {
                let dispatch = &page_plans[dispatch_index];
                let attributed_selected_splats = attribute_streamed_dispatch_evidence(
                    dispatch.source_start,
                    dispatch.source_count,
                    dispatch.selected_count,
                    evidence_base,
                    &spans,
                    &mut precomputed_selected_splats,
                );
                assert_eq!(
                    attributed_selected_splats, dispatch.selected_count,
                    "SSOG Page-owned dispatch evidence must partition every selected splat"
                );
            }
            let mut presentation_submission = presentation_submission;
            presentation_submission.evidence = Arc::new(
                GaussianPresentationAttemptEvidence::with_precomputed_selected_splats(
                    precomputed_selected_splats,
                    presentation_execution_evidence_count as usize,
                ),
            );
            presentation_submission
        };

        let preserve_capacity = u32::try_from(preserve_selected_total)
            .expect("Gaussian preserve-reference capacity exceeds u32");
        let active_capacity =
            u32::try_from(selected_total).expect("Gaussian selected capacity exceeds u32");
        if active_capacity != 0 {
            let sort_layout = GaussianSortConfig::buffer_layout(active_capacity as usize);
            validate_sort_layout(device, sort_layout);
            worksets.push(GaussianViewWorksetPlan {
                reference_count,
                candidate_count,
                device_capacity: device_capacity_u32,
                preserve_capacity,
                active_capacity,
                instance_plan_start,
                instance_plan_count: u32::try_from(instance_plan_end)
                    .expect("Gaussian instance plan count exceeds u32")
                    - instance_plan_start,
                sort_layout,
            });
        }

        let workset_submission = if worksets.is_empty() {
            GaussianWorksetSubmission::reference_only(
                frame_epoch,
                scene.scene_id,
                camera.camera_id,
                reference_count,
                device_capacity_u32,
            )
        } else {
            GaussianWorksetSubmission::from_worksets(
                frame_epoch,
                scene.scene_id,
                camera.camera_id,
                &worksets,
                #[cfg(feature = "3dgs-sog")]
                next_budget_scale,
                #[cfg(feature = "3dgs-sog")]
                budget_scale_update,
            )
        };
        #[cfg(feature = "rdg_bench_support")]
        let visible_sample = self.visible_readback.as_ref().and_then(|recorder| {
            recorder.begin_sample(
                self.workset_policy.visible_stats_sample_interval,
                workset_submission.stats,
            )
        });
        Some(GaussianExtract {
            assets: frame_assets,
            worksets,
            plans,
            page_plans,
            compositing_domain: self.compositing_domain,
            sort_config,
            page_dispatch_stride: align_up(
                GPU_PAGE_DISPATCH_SIZE,
                u64::from(device.limits().min_uniform_buffer_offset_alignment)
                    .max(GPU_PAGE_DISPATCH_SIZE),
            ),
            residency_request_epoch: frame_epoch,
            workset_submission,
            presentation_submission,
            mgs_target_commits,
            pick_sample: pick_sample
                .filter(|sample| sample.has_provenance())
                .cloned(),
            #[cfg(feature = "rdg_bench_support")]
            visible_sample,
        })
    }

    pub(crate) fn stage_snapshot<'a>(
        ctx: &mut GraphBuilderContext<'a, '_>,
        extract: GaussianExtract,
        residency: GaussianRenderAttemptView<GaussianGpuPage>,
        global_state_key: GlobalStateKey,
    ) -> GaussianSnapshot<'a> {
        let batch = ctx
            .graph
            .stage_gaussian_frame_batch(extract.assets, residency)
            .expect("non-empty Gaussian extract must own at least one asset");
        let worksets = ctx.graph.alloc_slice(&extract.worksets);
        let plans = ctx.graph.alloc_slice(&extract.plans);
        let page_plans = ctx.graph.alloc_slice(&extract.page_plans);
        let presentation_evidence = ctx
            .graph
            .stage_owned_shared_state(Arc::clone(&extract.presentation_submission.evidence));
        let pick_sample = extract.pick_sample.map(|sample| {
            let settings = sample.settings();
            GaussianPickSnapshot {
                sample: ctx.graph.stage_owned_shared_state(sample),
                settings,
            }
        });
        #[cfg(feature = "rdg_bench_support")]
        let visible_sample = extract
            .visible_sample
            .map(|sample| ctx.graph.stage_owned_shared_state(sample));
        GaussianSnapshot {
            batch,
            worksets,
            plans,
            page_plans,
            compositing_domain: extract.compositing_domain,
            sort_config: extract.sort_config,
            page_dispatch_stride: extract.page_dispatch_stride,
            residency_request_epoch: extract.residency_request_epoch,
            presentation_evidence,
            global_state_key,
            pick_sample,
            #[cfg(feature = "rdg_bench_support")]
            visible_sample,
        }
    }

    #[must_use]
    pub(crate) fn begin_residency_attempt(
        &self,
        frame_index: u64,
        elapsed_seconds: f64,
    ) -> GaussianRenderAttempt<GaussianGpuPage> {
        self.compute
            .residency
            .begin_attempt(frame_index, elapsed_seconds)
    }

    /// Changes the desired residency policy. Existing legal pages remain
    /// published until the next submitted transaction applies maintenance.
    pub(crate) fn set_residency_policy(&self, policy: GaussianResidencyPolicy) {
        self.compute
            .residency
            .set_policy(ResolvedGaussianResidencyPolicy::from(policy));
    }

    /// Changes the view-wide Gaussian accumulation domain. Source residency
    /// and workset capacity are unaffected; the next frame converts every
    /// visible asset into the selected domain before the shared global sort.
    pub(crate) fn set_compositing_domain(&mut self, domain: GaussianCompositingDomain) {
        self.compositing_domain = domain;
    }

    /// Applies a validated per-view workset limit. A zero runtime value keeps
    /// the last legal policy so an accidental UI/script edit cannot blank all
    /// Gaussian worksets.
    pub(crate) fn set_workset_policy(
        &mut self,
        device: &wgpu::Device,
        policy: GaussianWorksetPolicy,
    ) {
        #[cfg(not(feature = "rdg_bench_support"))]
        let _ = device;
        if policy.max_active_splats > 0 {
            if self.workset_policy != policy {
                #[cfg(feature = "3dgs-sog")]
                let capacity_changed =
                    self.workset_policy.max_active_splats != policy.max_active_splats;
                self.workset_policy = policy;
                #[cfg(feature = "3dgs-sog")]
                if capacity_changed {
                    self.streamed_scenes.clear();
                    for state in self.streamed_instances.values_mut() {
                        state.evaluation = None;
                    }
                    self.submitted_worksets
                        .lock()
                        .streamed_budget_scales
                        .clear();
                }
            }
            #[cfg(feature = "rdg_bench_support")]
            if policy.visible_stats_sample_interval > 0 && self.visible_readback.is_none() {
                self.visible_readback = Some(GaussianVisibleReadbackRecorder::new(device));
            }
            self.workset_policy_warning_emitted = false;
        } else if !self.workset_policy_warning_emitted {
            log::warn!(
                "Ignoring invalid Gaussian workset policy: max_active_splats must be non-zero"
            );
            self.workset_policy_warning_emitted = true;
        }
    }

    /// Applies a validated out-of-core Gaussian LOD policy. Invalid runtime settings keep
    /// the last valid policy so one bad UI/script value cannot blank a frame.
    pub(crate) fn set_lod_policy(&mut self, policy: GaussianLodPolicy) {
        if let Some(mgs_policy) = myth_streaming_policy_from_lod(policy) {
            self.mgs_streaming_policy = mgs_policy;
            self.lod_policy = policy;
            #[cfg(feature = "3dgs-sog")]
            {
                let policy = streaming_policy_from_lod(policy)
                    .expect("shared Gaussian streaming validation diverged");
                if self.streaming_policy != policy {
                    self.streaming_policy = policy;
                    self.streamed_scenes.clear();
                    for state in self.streamed_instances.values_mut() {
                        state.evaluation = None;
                    }
                    self.submitted_worksets
                        .lock()
                        .streamed_budget_scales
                        .clear();
                }
            }
            self.lod_policy_warning_emitted = false;
        } else if !self.lod_policy_warning_emitted {
            log::warn!(
                "Ignoring invalid Gaussian LOD policy: target error and fallback base distance must be positive, fallback LOD multiplier at least 1.2, behind penalty at least one, bootstrap error finite and no smaller than target error, and visibility grace bounded by the MGS state TTL"
            );
            self.lod_policy_warning_emitted = true;
        }
    }

    #[must_use]
    pub(crate) fn residency_stats(&self) -> GaussianResidencyStats {
        let telemetry: GaussianResidencyTelemetry = self.compute.residency.telemetry();
        GaussianResidencyStats {
            submitted_frame: telemetry.frame,
            resident_units: telemetry.resident_pages,
            resident_source_bytes: telemetry.resident_bytes,
            requested_units: telemetry.requested_pages,
            requested_upload_bytes: telemetry.requested_bytes,
            cache_miss_units: telemetry.missing_pages,
            cache_miss_bytes: telemetry.missing_bytes,
            uploaded_units: telemetry.uploaded_pages,
            uploaded_bytes: telemetry.uploaded_bytes,
            deferred_units: telemetry
                .missing_pages
                .saturating_sub(telemetry.uploaded_pages),
            deferred_bytes: telemetry
                .missing_bytes
                .saturating_sub(telemetry.uploaded_bytes),
            evicted_units: telemetry.evicted_pages,
            evicted_bytes: telemetry.evicted_bytes,
            over_budget: telemetry.over_budget,
        }
    }

    #[must_use]
    pub(crate) fn workset_stats(&self) -> GaussianWorksetStats {
        self.submitted_worksets.lock().stats
    }

    /// Returns the policy-independent single-view workset ceiling for the
    /// current logical device and portable Gaussian sorter ABI.
    #[must_use]
    pub(crate) fn workset_device_capacity_splats(device: &wgpu::Device) -> u32 {
        view_workset_legal_capacity_for_limits(
            &device.limits(),
            GaussianSortConfig::for_device(device),
        )
    }

    #[must_use]
    pub(crate) fn presentation_stats(&self) -> GaussianStreamingPresentationStats {
        self.submitted_worksets.lock().presentation_stats.clone()
    }

    #[must_use]
    pub(crate) fn radial_view_coverage_stats(&self) -> GaussianRadialViewCoverageStats {
        self.submitted_worksets
            .lock()
            .radial_view_coverage_stats
            .clone()
    }

    #[cfg(feature = "rdg_bench_support")]
    #[must_use]
    pub(crate) fn visible_workset_stats(&self) -> Option<GaussianWorksetStats> {
        self.visible_readback
            .as_ref()
            .and_then(GaussianVisibleReadbackRecorder::latest)
    }

    #[cfg(feature = "rdg_bench_support")]
    pub(crate) fn visible_workset_diagnostics(&self) -> GaussianVisibleWorksetDiagnostics {
        self.visible_readback.as_ref().map_or_else(
            GaussianVisibleWorksetDiagnostics::default,
            GaussianVisibleReadbackRecorder::diagnostics,
        )
    }

    #[must_use]
    pub(crate) fn workset_commit_handle(&self) -> GaussianWorksetCommitHandle {
        GaussianWorksetCommitHandle {
            state: Arc::clone(&self.submitted_worksets),
            mgs_instances: Arc::clone(&self.mgs_instances),
            residency: self.compute.residency.clone(),
        }
    }

    pub(crate) fn request_visual_pick(
        &self,
        device: &wgpu::Device,
        pixel: UVec2,
        viewport: UVec2,
        options: VisualPickOptions,
    ) -> Result<VisualPickRequestId, VisualPickError> {
        self.picker.request(device, pixel, viewport, options)
    }

    pub(crate) fn begin_visual_pick_sample(
        &self,
        scene_id: u32,
        camera: &RenderCamera,
        viewport: UVec2,
    ) -> Option<GaussianPickSample> {
        self.picker.begin_sample(scene_id, camera, viewport)
    }

    pub(crate) fn try_resolve_visual_pick(
        &self,
        request: VisualPickRequestId,
        scene: &Scene,
        assets: &AssetServer,
    ) -> Result<VisualPickStatus, VisualPickError> {
        self.picker.try_resolve(request, scene, assets)
    }

    pub(crate) fn invalidate_visual_picks(&self) {
        self.picker.invalidate();
    }

    pub(crate) fn cancel_visual_pick(
        &self,
        request: VisualPickRequestId,
    ) -> Result<(), VisualPickError> {
        self.picker.cancel(request)
    }

    #[cfg(test)]
    pub(crate) fn cache_is_empty(&self) -> bool {
        self.compute
            .preprocess_pipelines
            .iter()
            .all(Option::is_none)
            && self
                .compute
                .preprocess_pipeline_keys
                .iter()
                .all(Option::is_none)
            && self
                .compute
                .radial_reveal_pipelines
                .iter()
                .all(Option::is_none)
            && self
                .compute
                .radial_reveal_pipeline_keys
                .iter()
                .all(Option::is_none)
            && self
                .compute
                .grid_reveal_pipelines
                .iter()
                .all(Option::is_none)
            && self
                .compute
                .grid_reveal_pipeline_keys
                .iter()
                .all(Option::is_none)
            && self
                .compute
                .degree_four_pipelines
                .iter()
                .all(Option::is_none)
            && self
                .compute
                .degree_four_pipeline_keys
                .iter()
                .all(Option::is_none)
            && self.compute.sort_pipelines.is_none()
            && self.compute.sort_pipeline_key.is_none()
            && self.compute.preprocess_layout_g1.is_none()
            && self.compute.preprocess_layout_g2.is_none()
            && self.compute.preprocess_layout_g3.is_none()
            && self.compute.sort_layout.is_none()
            && self.compute.residency.resident_pages() == 0
            && self.render.pipeline.is_none()
            && self.render.pipeline_key.is_none()
            && self.render.render_layout.is_none()
            && self.picker.resources.pipeline.is_none()
            && self.picker.resources.pipeline_key.is_none()
            && self.picker.resources.layout.is_none()
            && self.composite.pipeline.is_none()
            && self.composite.pipeline_key.is_none()
            && self.composite.composite_layout.is_none()
            && self.composite.relighting_pipeline.is_none()
            && self.composite.relighting_pipeline_key.is_none()
            && self.composite.relighting_layout.is_none()
    }

    #[cfg(test)]
    pub(crate) fn visual_picker_is_cold(&self) -> bool {
        let state = self.picker.state.lock();
        self.picker.resources.pipeline.is_none()
            && self.picker.resources.pipeline_key.is_none()
            && self.picker.resources.layout.is_none()
            && self.picker.pending_count.load(Ordering::Acquire) == 0
            && state.slot_count == 0
            && state.requests.is_empty()
            && state.queued.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn static_cache_identity(&self) -> GaussianStaticCacheIdentity {
        let sort_pipelines = self.compute.sort_pipelines.map(|pipelines| {
            let mut identities = [0; SORT_PIPELINE_COUNT];
            let mut cursor = 0;
            for pass in pipelines.radix_passes {
                identities[cursor] = pass.histogram.index();
                identities[cursor + 1] = pass.scatter.index();
                cursor += 2;
            }
            for pipeline in pipelines.prefix_scan {
                identities[cursor] = pipeline.index();
                cursor += 1;
            }
            for pipeline in pipelines.prefix_add {
                identities[cursor] = pipeline.index();
                cursor += 1;
            }
            identities
        });
        GaussianStaticCacheIdentity {
            preprocess_pipelines: self
                .compute
                .preprocess_pipelines
                .map(|pipeline| pipeline.map(ComputePipelineId::index)),
            sort_pipelines,
            render_pipeline: self.render.pipeline.map(RenderPipelineId::index),
            composite_pipeline: self.composite.pipeline.map(RenderPipelineId::index),
            layout_ids: [
                self.compute.preprocess_layout_g1.as_ref().map(Tracked::id),
                self.compute.preprocess_layout_g2.as_ref().map(Tracked::id),
                self.compute.preprocess_layout_g3.as_ref().map(Tracked::id),
                self.compute.sort_layout.as_ref().map(Tracked::id),
                self.render.render_layout.as_ref().map(Tracked::id),
                self.composite.composite_layout.as_ref().map(Tracked::id),
            ],
        }
    }

    #[cfg(test)]
    pub(crate) fn static_cache_is_initialized(&self) -> bool {
        let identity = self.static_cache_identity();
        identity.preprocess_pipelines.iter().all(Option::is_some)
            && identity.sort_pipelines.is_some()
            && identity.render_pipeline.is_some()
            && identity.composite_pipeline.is_some()
            && identity.layout_ids.iter().all(Option::is_some)
    }

    #[cfg(test)]
    pub(crate) fn asset_cache_identity(
        &self,
        handle: GaussianAssetHandle,
    ) -> Option<(u32, u64, u64)> {
        let page = self
            .compute
            .residency
            .resident_payload(handle, GaussianPageId::new(0).into())?;
        Some((
            self.compute.residency.source_version(handle)?,
            page.source_points.id(),
            page.source_tables.id(),
        ))
    }

    #[cfg(test)]
    pub(crate) fn asset_cache_len(&self) -> usize {
        self.compute.residency.source_count()
    }
}

impl GaussianComputeResources {
    fn ensure_layouts(&mut self, device: &wgpu::Device) {
        use crate::core::gpu::binding_layout::{buffer, storage_buffer, uniform_buffer};

        if self.preprocess_layout_g1.is_some() {
            return;
        }

        let cs = wgpu::ShaderStages::COMPUTE;

        self.preprocess_layout_g1 = Some(Tracked::new(device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("GS Preprocess G1 (Packed Gaussians + SH + Packed Splats)"),
                entries: &[
                    storage_buffer(0, cs, true),
                    storage_buffer(1, cs, true),
                    storage_buffer(2, cs, false),
                    buffer(
                        3,
                        cs,
                        wgpu::BufferBindingType::Uniform,
                        true,
                        wgpu::BufferSize::new(GPU_PAGE_DISPATCH_SIZE),
                    ),
                ],
            },
        )));

        self.preprocess_layout_g2 = Some(Tracked::new(device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("GS Preprocess G2 (Sort Front Buffers)"),
                entries: &[
                    storage_buffer(0, cs, false),
                    storage_buffer(1, cs, false),
                    storage_buffer(2, cs, false),
                ],
            },
        )));

        self.preprocess_layout_g3 = Some(Tracked::new(device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("GS Preprocess G3 (Render Settings)"),
                entries: &[uniform_buffer(0, cs)],
            },
        )));

        self.sort_layout = Some(Tracked::new(device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("GS Sort"),
                entries: &[
                    storage_buffer(0, cs, true),
                    storage_buffer(1, cs, false),
                    storage_buffer(2, cs, true),
                    storage_buffer(3, cs, false),
                    storage_buffer(4, cs, true),
                    storage_buffer(5, cs, false),
                ],
            },
        )));
    }

    fn ensure_pipelines(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        global_state_key: GlobalStateKey,
        sort_config: GaussianSortConfig,
        radial_reveal_demand: [bool; 2],
        grid_reveal_demand: [bool; 2],
        degree_four_demand: [bool; 3],
    ) -> (GaussianPreprocessPipelines, GaussianSortPipelines) {
        self.ensure_layouts(ctx.device);
        let (global_layout, global_layout_id, global_binding_wgsl) = {
            let global = ctx
                .global_states
                .get(global_state_key)
                .expect("GS preprocess requires a global render-state bind group");
            (
                global.layout.clone(),
                global.layout_id,
                global.binding_wgsl.clone(),
            )
        };

        let mut preprocess_base_options = ShaderCompilationOptions::default();
        preprocess_base_options.add_define(
            "GS_SORT_KEYS_PER_WG",
            &GaussianSortConfig::keys_per_wg_u32().to_string(),
        );
        preprocess_base_options.inject_code("binding_code", global_binding_wgsl.as_str());
        preprocess_base_options.inject_code(
            "scene_lighting_structs",
            myth_resources::uniforms::scene_lighting_structs_wgsl(),
        );
        // Keep the established SH0-3 shader source free of SH4 constants,
        // coefficient loads and per-splat degree-four control flow.
        preprocess_base_options.inject_code("sh4_constants", "");
        preprocess_base_options.inject_code("sh4_evaluation", "");
        let preprocess_options = GaussianSourceKind::ALL.map(|source_kind| {
            let mut options = preprocess_base_options.clone();
            options.add_define("GS_SOURCE_ENCODING", &(source_kind as u32).to_string());
            options.add_define(
                "GS_PRESENTATION_MODE",
                &(GaussianPresentationKind::None as u32).to_string(),
            );
            options
        });
        let preprocess_keys: [GaussianPreprocessPipelineKey; 2] = std::array::from_fn(|index| {
            let source_kind = GaussianSourceKind::ALL[index];
            GaussianPreprocessPipelineKey {
                global_layout_id,
                shader_identity: ctx.shader_manager.pipeline_shader_hash(
                    ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                    &preprocess_options[index],
                ),
                sort_config,
                source_kind,
                presentation_kind: GaussianPresentationKind::None,
                degree_four: false,
            }
        });
        let preprocess_needs_rebuild = preprocess_keys.iter().enumerate().any(|(index, key)| {
            self.preprocess_pipelines[index].is_none()
                || self.preprocess_pipeline_keys[index] != Some(*key)
        });
        if preprocess_needs_rebuild {
            let preprocess_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("GS Preprocess Pipeline Layout"),
                        bind_group_layouts: &[
                            Some(&global_layout),
                            self.preprocess_layout_g1.as_deref(),
                            self.preprocess_layout_g2.as_deref(),
                            self.preprocess_layout_g3.as_deref(),
                        ],
                        immediate_size: 0,
                    });
            let preprocess_labels = [
                "GS MythPackedV1 Preprocess Pipeline",
                "GS Codebook Q16 Preprocess Pipeline",
            ];
            for (index, source_kind) in GaussianSourceKind::ALL.into_iter().enumerate() {
                let preprocess_key = preprocess_keys[index];
                let index = source_kind.index();
                if self.preprocess_pipelines[index].is_some()
                    && self.preprocess_pipeline_keys[index] == Some(preprocess_key)
                {
                    continue;
                }
                let (preprocess_module, preprocess_shader_hash) =
                    ctx.shader_manager.get_or_compile(
                        ctx.device,
                        ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                        &preprocess_options[index],
                    );
                let compilation_options = wgpu::PipelineCompilationOptions::default();
                let canonical_key = ComputePipelineKey::new(preprocess_shader_hash);
                let pipeline_id = ctx.pipeline_cache.get_or_create_compute(
                    ctx.device,
                    preprocess_module,
                    &preprocess_layout,
                    &canonical_key,
                    &compilation_options,
                    preprocess_labels[index],
                );
                self.preprocess_pipelines[index] = Some(pipeline_id);
                self.preprocess_pipeline_keys[index] = Some(preprocess_key);
            }
        }

        // Keep the hot baseline identical to the existing encoding-specialized
        // path. Reveal variants are compiled only for encodings actually
        // referenced by a revealing instance in this graph attempt.
        let radial_reveal_options = GaussianSourceKind::ALL.map(|source_kind| {
            let mut options = preprocess_base_options.clone();
            options.add_define("GS_SOURCE_ENCODING", &(source_kind as u32).to_string());
            options.add_define(
                "GS_PRESENTATION_MODE",
                &(GaussianPresentationKind::RadialReveal as u32).to_string(),
            );
            options
        });
        let radial_reveal_keys: [GaussianPreprocessPipelineKey; 2] = std::array::from_fn(|index| {
            let source_kind = GaussianSourceKind::ALL[index];
            GaussianPreprocessPipelineKey {
                global_layout_id,
                shader_identity: ctx.shader_manager.pipeline_shader_hash(
                    ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                    &radial_reveal_options[index],
                ),
                sort_config,
                source_kind,
                presentation_kind: GaussianPresentationKind::RadialReveal,
                degree_four: false,
            }
        });
        let radial_reveal_needs_rebuild =
            radial_reveal_keys.iter().enumerate().any(|(index, key)| {
                radial_reveal_demand[index]
                    && (self.radial_reveal_pipelines[index].is_none()
                        || self.radial_reveal_pipeline_keys[index] != Some(*key))
            });
        if radial_reveal_needs_rebuild {
            let preprocess_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("GS Radial Reveal Preprocess Pipeline Layout"),
                        bind_group_layouts: &[
                            Some(&global_layout),
                            self.preprocess_layout_g1.as_deref(),
                            self.preprocess_layout_g2.as_deref(),
                            self.preprocess_layout_g3.as_deref(),
                        ],
                        immediate_size: 0,
                    });
            let labels = [
                "GS MythPackedV1 Radial Reveal Preprocess Pipeline",
                "GS Codebook Q16 Radial Reveal Preprocess Pipeline",
            ];
            for (source_kind, key) in GaussianSourceKind::ALL.into_iter().zip(radial_reveal_keys) {
                let index = source_kind.index();
                if !radial_reveal_demand[index]
                    || (self.radial_reveal_pipelines[index].is_some()
                        && self.radial_reveal_pipeline_keys[index] == Some(key))
                {
                    continue;
                }
                let (preprocess_module, preprocess_shader_hash) =
                    ctx.shader_manager.get_or_compile(
                        ctx.device,
                        ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                        &radial_reveal_options[index],
                    );
                let compilation_options = wgpu::PipelineCompilationOptions::default();
                let canonical_key = ComputePipelineKey::new(preprocess_shader_hash);
                let pipeline = ctx.pipeline_cache.get_or_create_compute(
                    ctx.device,
                    preprocess_module,
                    &preprocess_layout,
                    &canonical_key,
                    &compilation_options,
                    labels[index],
                );
                self.radial_reveal_pipelines[index] = Some(pipeline);
                self.radial_reveal_pipeline_keys[index] = Some(key);
            }
        }

        let grid_reveal_options = GaussianSourceKind::ALL.map(|source_kind| {
            let mut options = preprocess_base_options.clone();
            options.add_define("GS_SOURCE_ENCODING", &(source_kind as u32).to_string());
            options.add_define(
                "GS_PRESENTATION_MODE",
                &(GaussianPresentationKind::GridReveal as u32).to_string(),
            );
            options
        });
        let grid_reveal_keys: [GaussianPreprocessPipelineKey; 2] = std::array::from_fn(|index| {
            let source_kind = GaussianSourceKind::ALL[index];
            GaussianPreprocessPipelineKey {
                global_layout_id,
                shader_identity: ctx.shader_manager.pipeline_shader_hash(
                    ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                    &grid_reveal_options[index],
                ),
                sort_config,
                source_kind,
                presentation_kind: GaussianPresentationKind::GridReveal,
                degree_four: false,
            }
        });
        let grid_reveal_needs_rebuild = grid_reveal_keys.iter().enumerate().any(|(index, key)| {
            grid_reveal_demand[index]
                && (self.grid_reveal_pipelines[index].is_none()
                    || self.grid_reveal_pipeline_keys[index] != Some(*key))
        });
        if grid_reveal_needs_rebuild {
            let preprocess_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("GS Grid Reveal Preprocess Pipeline Layout"),
                        bind_group_layouts: &[
                            Some(&global_layout),
                            self.preprocess_layout_g1.as_deref(),
                            self.preprocess_layout_g2.as_deref(),
                            self.preprocess_layout_g3.as_deref(),
                        ],
                        immediate_size: 0,
                    });
            let labels = [
                "GS MythPackedV1 Grid Reveal Preprocess Pipeline",
                "GS Codebook Q16 Grid Reveal Preprocess Pipeline",
            ];
            for (source_kind, key) in GaussianSourceKind::ALL.into_iter().zip(grid_reveal_keys) {
                let index = source_kind.index();
                if !grid_reveal_demand[index]
                    || (self.grid_reveal_pipelines[index].is_some()
                        && self.grid_reveal_pipeline_keys[index] == Some(key))
                {
                    continue;
                }
                let (preprocess_module, preprocess_shader_hash) =
                    ctx.shader_manager.get_or_compile(
                        ctx.device,
                        ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                        &grid_reveal_options[index],
                    );
                let compilation_options = wgpu::PipelineCompilationOptions::default();
                let canonical_key = ComputePipelineKey::new(preprocess_shader_hash);
                let pipeline = ctx.pipeline_cache.get_or_create_compute(
                    ctx.device,
                    preprocess_module,
                    &preprocess_layout,
                    &canonical_key,
                    &compilation_options,
                    labels[index],
                );
                self.grid_reveal_pipelines[index] = Some(pipeline);
                self.grid_reveal_pipeline_keys[index] = Some(key);
            }
        }

        // Degree four has an exact MythPacked/f16 wire path and a dedicated
        // shader variant. It is compiled lazily only when a selected SH4 Page
        // needs the corresponding presentation mode. The normal variants above
        // retain their pre-SH4 constants, coefficient loads and control flow.
        let degree_four_options = GaussianPresentationKind::ALL.map(|presentation_kind| {
            let mut options = preprocess_base_options.clone();
            options.add_define(
                "GS_SOURCE_ENCODING",
                &(GaussianSourceKind::MythPackedV1 as u32).to_string(),
            );
            options.add_define(
                "GS_PRESENTATION_MODE",
                &(presentation_kind as u32).to_string(),
            );
            options.inject_code("sh4_constants", GAUSSIAN_SH4_CONSTANTS_WGSL);
            options.inject_code("sh4_evaluation", GAUSSIAN_SH4_EVALUATION_WGSL);
            options
        });
        let degree_four_keys: [GaussianPreprocessPipelineKey; 3] =
            std::array::from_fn(|index| GaussianPreprocessPipelineKey {
                global_layout_id,
                shader_identity: ctx.shader_manager.pipeline_shader_hash(
                    ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                    &degree_four_options[index],
                ),
                sort_config,
                source_kind: GaussianSourceKind::MythPackedV1,
                presentation_kind: GaussianPresentationKind::ALL[index],
                degree_four: true,
            });
        let degree_four_needs_rebuild = degree_four_keys.iter().enumerate().any(|(index, key)| {
            degree_four_demand[index]
                && (self.degree_four_pipelines[index].is_none()
                    || self.degree_four_pipeline_keys[index] != Some(*key))
        });
        if degree_four_needs_rebuild {
            let preprocess_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("GS SH4 Preprocess Pipeline Layout"),
                        bind_group_layouts: &[
                            Some(&global_layout),
                            self.preprocess_layout_g1.as_deref(),
                            self.preprocess_layout_g2.as_deref(),
                            self.preprocess_layout_g3.as_deref(),
                        ],
                        immediate_size: 0,
                    });
            let labels = [
                "GS MythPackedV1 SH4 Preprocess Pipeline",
                "GS MythPackedV1 SH4 Radial Reveal Preprocess Pipeline",
                "GS MythPackedV1 SH4 Grid Reveal Preprocess Pipeline",
            ];
            for index in 0..GaussianPresentationKind::ALL.len() {
                let key = degree_four_keys[index];
                if !degree_four_demand[index]
                    || (self.degree_four_pipelines[index].is_some()
                        && self.degree_four_pipeline_keys[index] == Some(key))
                {
                    continue;
                }
                let (preprocess_module, preprocess_shader_hash) =
                    ctx.shader_manager.get_or_compile(
                        ctx.device,
                        ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                        &degree_four_options[index],
                    );
                let canonical_key = ComputePipelineKey::new(preprocess_shader_hash);
                let pipeline = ctx.pipeline_cache.get_or_create_compute(
                    ctx.device,
                    preprocess_module,
                    &preprocess_layout,
                    &canonical_key,
                    &wgpu::PipelineCompilationOptions::default(),
                    labels[index],
                );
                self.degree_four_pipelines[index] = Some(pipeline);
                self.degree_four_pipeline_keys[index] = Some(key);
            }
        }

        let sort_options = build_sort_shader_options();
        let sort_key = GaussianSortPipelineKey {
            shader_identity: ctx.shader_manager.pipeline_shader_hash(
                ShaderSource::File("entry/utility/3dgs/gs_radix_sort"),
                &sort_options,
            ),
        };

        if self.sort_pipelines.is_none() || self.sort_pipeline_key != Some(sort_key) {
            let sort_layout = self
                .sort_layout
                .clone()
                .expect("GS sort layout missing after prepare");
            self.sort_pipelines = Some(create_sort_pipelines(
                ctx.device,
                ctx.shader_manager,
                ctx.pipeline_cache,
                &sort_layout,
            ));
            self.sort_pipeline_key = Some(sort_key);
        }

        (
            GaussianPreprocessPipelines {
                baseline: self.preprocess_pipelines.map(|pipeline| {
                    pipeline.expect("GS preprocess pipeline missing after prepare")
                }),
                radial_reveal: self.radial_reveal_pipelines,
                grid_reveal: self.grid_reveal_pipelines,
                degree_four: self.degree_four_pipelines,
            },
            self.sort_pipelines
                .expect("GS sort pipelines missing after prepare"),
        )
    }

    fn create_source_buffer(
        device: &wgpu::Device,
        queue_writes: &RdgQueueWrites<'_>,
        label: &str,
        words: &[u32],
    ) -> (Arc<Tracked<wgpu::Buffer>>, u64) {
        let size = std::mem::size_of_val(words).max(4) as u64;
        let buffer = Self::create_empty_source_buffer(device, label, size);
        if !words.is_empty() {
            queue_writes.write_buffer(&buffer, 0, bytemuck::cast_slice(words));
        }
        (buffer, size)
    }

    fn create_empty_source_buffer(
        device: &wgpu::Device,
        label: &str,
        size: u64,
    ) -> Arc<Tracked<wgpu::Buffer>> {
        Arc::new(Tracked::new(device.create_buffer(
            &wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )))
    }

    fn table_binding_limit(limits: &wgpu::Limits) -> u64 {
        limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
    }

    fn codebook_q16_table_word_count(codebook_q16: &GaussianCodebookQ16Page) -> usize {
        8 + codebook_q16.tables().scale_codebook().len()
            + codebook_q16.tables().sh0_codebook().len()
            + codebook_q16.tables().sh_n_codebook().len()
            + codebook_q16.tables().sh_centroids().len()
    }

    fn shared_table_identity(
        table_binding_limit: u64,
        page: &GaussianPage,
    ) -> Option<GaussianSharedTableIdentity> {
        match page.encoding() {
            GaussianPageEncoding::MythPackedV1(packed) => {
                let localized = packed.sh_indices().is_some()
                    && packed.sh_table().resident_bytes() as u64 > table_binding_limit;
                (!localized).then_some(GaussianSharedTableIdentity {
                    source_kind: GaussianSourceKind::MythPackedV1,
                    table_identity: packed.sh_table().identity(),
                })
            }
            GaussianPageEncoding::CodebookQ16(codebook_q16) => Some(GaussianSharedTableIdentity {
                source_kind: GaussianSourceKind::CodebookQ16,
                table_identity: codebook_q16.tables().identity(),
            }),
        }
    }

    fn point_buffer_size(page: &GaussianPage) -> u64 {
        let header = 8usize * std::mem::size_of::<u32>();
        let bytes = match page.encoding() {
            GaussianPageEncoding::MythPackedV1(packed) => header
                .saturating_add(std::mem::size_of_val(packed.splats()))
                .saturating_add(packed.sh_indices().map_or(0, std::mem::size_of_val)),
            GaussianPageEncoding::CodebookQ16(codebook_q16) => header
                .saturating_add(std::mem::size_of_val(codebook_q16.positions()))
                .saturating_add(std::mem::size_of_val(codebook_q16.point_stream())),
        };
        u64::try_from(bytes.max(4)).unwrap_or(u64::MAX)
    }

    fn table_buffer_upper_bound(table_binding_limit: u64, page: &GaussianPage) -> u64 {
        let bytes = match page.encoding() {
            GaussianPageEncoding::MythPackedV1(packed) => {
                if packed.sh_indices().is_some()
                    && packed.sh_table().resident_bytes() as u64 > table_binding_limit
                {
                    page.point_count()
                        .saturating_mul(packed.sh_table().words_per_record() as usize)
                        .saturating_mul(std::mem::size_of::<u32>())
                } else {
                    packed.sh_table().resident_bytes()
                }
            }
            GaussianPageEncoding::CodebookQ16(codebook_q16) => {
                Self::codebook_q16_table_word_count(codebook_q16)
                    .saturating_mul(std::mem::size_of::<u32>())
            }
        };
        u64::try_from(bytes.max(4)).unwrap_or(u64::MAX)
    }

    fn validate_codebook_q16_gpu_buffer_limits(
        limits: &wgpu::Limits,
        page: &GaussianPage,
        table_is_resident: bool,
    ) -> Result<(), GaussianGpuPageCreationError> {
        if !matches!(page.encoding(), GaussianPageEncoding::CodebookQ16(_)) {
            return Ok(());
        }
        validate_gaussian_storage_buffer_limit(
            limits,
            GaussianGpuSourceBufferKind::Points,
            Self::point_buffer_size(page),
        )?;
        if !table_is_resident {
            let bytes = match page.encoding() {
                GaussianPageEncoding::CodebookQ16(codebook_q16) => {
                    Self::codebook_q16_table_word_count(codebook_q16)
                        .saturating_mul(std::mem::size_of::<u32>())
                }
                GaussianPageEncoding::MythPackedV1(_) => unreachable!(),
            };
            validate_gaussian_storage_buffer_limit(
                limits,
                GaussianGpuSourceBufferKind::Tables,
                u64::try_from(bytes.max(4)).unwrap_or(u64::MAX),
            )?;
        }
        Ok(())
    }

    fn page_upload_upper_bound(
        table_binding_limit: u64,
        page: &GaussianPage,
        table_is_resident: bool,
    ) -> u64 {
        Self::point_buffer_size(page).saturating_add(if table_is_resident {
            0
        } else {
            Self::table_buffer_upper_bound(table_binding_limit, page)
        })
    }

    fn batched_upload_bytes(asset: &GaussianAsset) -> u64 {
        let GaussianPageEncoding::MythPackedV1(first) = asset.pages()[0].encoding() else {
            unreachable!("batchable Gaussian asset changed encoding");
        };
        let source_bytes = 8usize
            .saturating_mul(std::mem::size_of::<u32>())
            .saturating_add(
                asset
                    .num_points()
                    .saturating_mul(std::mem::size_of::<GaussianPackedV1Splat>()),
            )
            .saturating_add(
                asset
                    .num_points()
                    .saturating_mul(std::mem::size_of::<u32>()),
            );
        u64::try_from(source_bytes.max(4))
            .unwrap_or(u64::MAX)
            .saturating_add(first.sh_table().resident_bytes().max(4) as u64)
    }

    fn create_batched_gpu_page(
        device: &wgpu::Device,
        queue_writes: &RdgQueueWrites<'_>,
        asset: &GaussianAsset,
    ) -> GaussianGpuPage {
        let total_points =
            u32::try_from(asset.num_points()).expect("Gaussian asset exceeds the u32 source ABI");
        let GaussianPageEncoding::MythPackedV1(first) = asset.pages()[0].encoding() else {
            unreachable!("batchable PackedV1 asset changed encoding");
        };
        let words_per_splat =
            std::mem::size_of::<GaussianPackedV1Splat>() / std::mem::size_of::<u32>();
        debug_assert_eq!(words_per_splat, 6);
        let geometry_word_count = asset
            .num_points()
            .checked_mul(words_per_splat)
            .expect("Gaussian packed batch geometry size overflowed usize");
        let indices_offset = 8usize
            .checked_add(geometry_word_count)
            .expect("Gaussian packed batch index offset overflowed usize");
        let source_word_count = indices_offset
            .checked_add(asset.num_points())
            .expect("Gaussian packed batch source size overflowed usize");
        let source_points_size = u64::try_from(
            source_word_count
                .checked_mul(std::mem::size_of::<u32>())
                .expect("Gaussian packed batch source byte size overflowed usize"),
        )
        .expect("Gaussian packed batch source byte size exceeds u64");
        let source_points = Self::create_empty_source_buffer(
            device,
            "GS MythPackedV1 Batched Points",
            source_points_size,
        );
        let header = [
            total_points,
            0,
            0,
            first.sh_table().words_per_record(),
            1,
            u32::try_from(indices_offset).expect("Gaussian packed batch word offset exceeds u32"),
            0,
            0,
        ];
        queue_writes.write_buffer(&source_points, 0, bytemuck::cast_slice(&header));

        let mut write_offset = std::mem::size_of_val(&header) as u64;
        for page in asset.pages() {
            let GaussianPageEncoding::MythPackedV1(packed) = page.encoding() else {
                unreachable!("batchable PackedV1 asset changed encoding");
            };
            let geometry = bytemuck::cast_slice(packed.splats());
            queue_writes.write_buffer(&source_points, write_offset, geometry);
            write_offset += geometry.len() as u64;
        }
        debug_assert_eq!(write_offset, indices_offset as u64 * 4);
        for page in asset.pages() {
            let GaussianPageEncoding::MythPackedV1(packed) = page.encoding() else {
                unreachable!("batchable PackedV1 asset changed encoding");
            };
            let indices = bytemuck::cast_slice(
                packed
                    .sh_indices()
                    .expect("batchable PackedV1 page lost its indices"),
            );
            queue_writes.write_buffer(&source_points, write_offset, indices);
            write_offset += indices.len() as u64;
        }
        debug_assert_eq!(write_offset, source_points_size);

        let (source_tables, source_tables_size) = Self::create_source_buffer(
            device,
            queue_writes,
            "GS MythPackedV1 Batched SH",
            first.sh_table().words(),
        );
        GaussianGpuPage {
            source_kind: GaussianSourceKind::MythPackedV1,
            point_count: total_points,
            source_points,
            source_tables,
            source_points_size,
            source_tables_size,
            shared_table_identity: Some(GaussianSharedTableIdentity {
                source_kind: GaussianSourceKind::MythPackedV1,
                table_identity: first.sh_table().identity(),
            }),
        }
    }

    fn create_gpu_page(
        device: &wgpu::Device,
        limits: &wgpu::Limits,
        table_binding_limit: u64,
        queue_writes: &RdgQueueWrites<'_>,
        page: &GaussianPage,
        reusable_table: Option<&ReusableGaussianTable>,
    ) -> Result<GaussianGpuPage, GaussianGpuPageCreationError> {
        Self::validate_codebook_q16_gpu_buffer_limits(limits, page, reusable_table.is_some())?;
        let point_count =
            u32::try_from(page.point_count()).expect("Gaussian page exceeds the u32 source ABI");
        let shared_table_identity = Self::shared_table_identity(table_binding_limit, page);
        if let (Some(expected), Some(reusable)) = (shared_table_identity, reusable_table) {
            assert_eq!(expected, reusable.identity);
        }

        Ok(match page.encoding() {
            GaussianPageEncoding::MythPackedV1(packed) => {
                let localize_table = shared_table_identity.is_none();
                let (localized_table_words, localized_indices) = if localize_table {
                    let (words, indices) = localize_packed_sh_table(packed);
                    (Some(words), Some(indices))
                } else {
                    (None, None)
                };
                let page_indices = localized_indices.as_deref().or_else(|| packed.sh_indices());
                let geometry_words: &[u32] = bytemuck::cast_slice(packed.splats());
                let header_words = 8usize;
                let indices_offset = header_words + geometry_words.len();
                let mut point_words =
                    Vec::with_capacity(indices_offset + page_indices.map_or(0, <[u32]>::len));
                point_words.extend_from_slice(&[
                    point_count,
                    0,
                    0,
                    packed.sh_table().words_per_record(),
                    u32::from(page_indices.is_some()),
                    u32::try_from(indices_offset)
                        .expect("Gaussian packed page word offset exceeds u32"),
                    0,
                    0,
                ]);
                point_words.extend_from_slice(geometry_words);
                if let Some(indices) = page_indices {
                    point_words.extend_from_slice(indices);
                }
                let (source_points, source_points_size) = Self::create_source_buffer(
                    device,
                    queue_writes,
                    "GS MythPackedV1 Points",
                    &point_words,
                );
                let (source_tables, source_tables_size) = if let Some(table) = reusable_table {
                    (table.buffer.clone(), table.size)
                } else if let Some(words) = localized_table_words.as_deref() {
                    Self::create_source_buffer(
                        device,
                        queue_writes,
                        "GS MythPackedV1 Page-local SH",
                        words,
                    )
                } else {
                    Self::create_source_buffer(
                        device,
                        queue_writes,
                        "GS MythPackedV1 SH",
                        packed.sh_table().words(),
                    )
                };
                GaussianGpuPage {
                    source_kind: GaussianSourceKind::MythPackedV1,
                    point_count,
                    source_points,
                    source_tables,
                    source_points_size,
                    source_tables_size,
                    shared_table_identity,
                }
            }
            GaussianPageEncoding::CodebookQ16(codebook_q16) => {
                let header_words = 8usize;
                let positions: &[u32] = bytemuck::cast_slice(codebook_q16.positions());
                let stream_offset = header_words + positions.len();
                let mut point_words =
                    Vec::with_capacity(stream_offset + codebook_q16.point_stream().len());
                point_words.extend_from_slice(&[
                    point_count,
                    0,
                    0,
                    codebook_q16.point_stride_words(),
                    header_words as u32,
                    u32::try_from(stream_offset)
                        .expect("Codebook-Q16 point stream word offset exceeds u32"),
                    0,
                    0,
                ]);
                point_words.extend_from_slice(positions);
                point_words.extend_from_slice(codebook_q16.point_stream());
                let (source_points, source_points_size) = Self::create_source_buffer(
                    device,
                    queue_writes,
                    "GS Codebook Q16 Points",
                    &point_words,
                );
                let (source_tables, source_tables_size) = if let Some(table) = reusable_table {
                    (table.buffer.clone(), table.size)
                } else {
                    let tables = codebook_q16.tables();
                    let scale_offset = header_words;
                    let sh0_offset = scale_offset + tables.decoded_scale_codebook().len();
                    let sh_n_offset = sh0_offset + tables.sh0_codebook().len();
                    let centroid_offset = sh_n_offset + tables.sh_n_codebook().len();
                    let mut words =
                        Vec::with_capacity(centroid_offset + tables.sh_centroids().len());
                    words.extend_from_slice(&[
                        tables.sh_degree(),
                        tables.palette_count(),
                        ((tables.sh_degree() + 1).pow(2) - 1),
                        scale_offset as u32,
                        sh0_offset as u32,
                        sh_n_offset as u32,
                        centroid_offset as u32,
                        0,
                    ]);
                    words.extend(
                        tables
                            .decoded_scale_codebook()
                            .iter()
                            .map(|value| value.to_bits()),
                    );
                    words.extend(tables.sh0_codebook().iter().map(|value| value.to_bits()));
                    words.extend(tables.sh_n_codebook().iter().map(|value| value.to_bits()));
                    words.extend_from_slice(tables.sh_centroids());
                    Self::create_source_buffer(
                        device,
                        queue_writes,
                        "GS Codebook Q16 Tables",
                        &words,
                    )
                };
                GaussianGpuPage {
                    source_kind: GaussianSourceKind::CodebookQ16,
                    point_count,
                    source_points,
                    source_tables,
                    source_points_size,
                    source_tables_size,
                    shared_table_identity,
                }
            }
        })
    }

    fn physical_charges(page: &GaussianGpuPage) -> [GaussianPhysicalBufferCharge; 2] {
        [
            GaussianPhysicalBufferCharge::new(
                GaussianPhysicalBufferId::new(page.source_points.id()),
                page.source_points_size,
            ),
            GaussianPhysicalBufferCharge::new(
                GaussianPhysicalBufferId::new(page.source_tables.id()),
                page.source_tables_size,
            ),
        ]
    }

    #[must_use]
    fn render_settings(plan: &GaussianInstancePlan) -> GpuRenderSettings {
        let source_to_world = Mat4::from_cols_array(&plan.source_to_world);
        let (
            presentation_flags,
            reveal_phase,
            reveal_center_radius,
            reveal_up_band_width,
            reveal_tint_strength,
            reveal_shape,
            reveal_band_widths,
            reveal_extra,
        ) = match plan.presentation {
            GaussianPresentationPlan::None => (
                0, 0.0, [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4],
            ),
            GaussianPresentationPlan::RadialReveal(reveal) => (
                reveal.flags,
                reveal.effect_phase,
                [
                    reveal.center_source.x,
                    reveal.center_source.y,
                    reveal.center_source.z,
                    reveal.dot_radius,
                ],
                [
                    reveal.up_source.x,
                    reveal.up_source.y,
                    reveal.up_source.z,
                    reveal.restore_radius,
                ],
                [
                    reveal.dot_tint_linear.x,
                    reveal.dot_tint_linear.y,
                    reveal.dot_tint_linear.z,
                    reveal.dot_tint_strength,
                ],
                [
                    reveal.lift_height,
                    reveal.dot_parameter,
                    reveal.oscillation,
                    reveal.band_width,
                ],
                [reveal.shape_band_width, reveal.dot_keep_fraction, 0.0, 0.0],
                [
                    reveal.lift_tint_linear.x,
                    reveal.lift_tint_linear.y,
                    reveal.lift_tint_linear.z,
                    reveal.lift_tint_strength,
                ],
            ),
            GaussianPresentationPlan::GridReveal(reveal) => (
                0,
                0.0,
                [
                    reveal.center_source.x,
                    reveal.center_source.y,
                    reveal.center_source.z,
                    reveal.effect_time,
                ],
                [
                    reveal.block_count as f32,
                    reveal.block_size,
                    reveal.delay,
                    reveal.duration,
                ],
                [
                    reveal.move_tint_linear.x,
                    reveal.move_tint_linear.y,
                    reveal.move_tint_linear.z,
                    reveal.move_tint_intensity,
                ],
                [
                    reveal.dot_size,
                    reveal.land_duration,
                    reveal.end_radius,
                    reveal.progress,
                ],
                [0.0; 4],
                [
                    reveal.land_tint_linear.x,
                    reveal.land_tint_linear.y,
                    reveal.land_tint_linear.z,
                    0.0,
                ],
            ),
        };
        GpuRenderSettings {
            gaussian_scaling: 1.0,
            max_sh_deg: plan.sh_degree,
            mip_splatting: u32::from(plan.mip_splatting),
            kernel_size: plan.kernel_size,
            scene_extent: plan.scene_extent,
            appearance_encoding_flag: plan.appearance_encoding_flag,
            compositing_domain_flag: plan.compositing_domain_flag,
            pick_token: plan.pick_token,
            active_splat_capacity: plan.active_capacity,
            total_splats: plan.num_points,
            presentation_flags,
            reveal_phase,
            reveal_center_radius,
            reveal_up_band_width,
            reveal_tint_strength,
            reveal_shape,
            reveal_band_widths,
            reveal_extra,
            model_matrix: plan.source_to_world,
            model_inv_matrix: source_to_world.inverse().to_cols_array(),
        }
    }
}

impl GaussianRenderResources {
    fn ensure_pipeline(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        depth_format: wgpu::TextureFormat,
        msaa_samples: u32,
    ) -> RenderPipelineId {
        use crate::core::gpu::binding_layout::storage_buffer;

        let shader_options = ShaderCompilationOptions::default();
        let source = ShaderSource::File("entry/utility/3dgs/gaussian_render");
        let shader_identity = ctx
            .shader_manager
            .pipeline_shader_hash(source, &shader_options);
        let key = GaussianRenderPipelineKey {
            shader_identity,
            depth_format,
            msaa_samples,
        };
        if self.pipeline_key == Some(key)
            && let Some(pipeline) = self.pipeline
        {
            return pipeline;
        }

        let layout = self.render_layout.get_or_insert_with(|| {
            Tracked::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GS Render"),
                        entries: &[
                            storage_buffer(0, wgpu::ShaderStages::VERTEX, true),
                            storage_buffer(1, wgpu::ShaderStages::VERTEX, true),
                        ],
                    }),
            )
        });
        let (module, shader_hash) =
            ctx.shader_manager
                .get_or_compile(ctx.device, source, &shader_options);
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("GS Render Pipeline Layout"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
        let target = ColorTargetKey::from(wgpu::ColorTargetState {
            format: GS_ACCUMULATION_FORMAT,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let mut canonical = FullscreenPipelineKey::fullscreen(
            shader_hash,
            smallvec::smallvec![target],
            Some(DepthStencilKey::from(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })),
        )
        .with_topology(wgpu::PrimitiveTopology::TriangleStrip);
        canonical.multisample = MultisampleKey::from(wgpu::MultisampleState {
            count: msaa_samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        });
        let pipeline = ctx.pipeline_cache.get_or_create_fullscreen(
            ctx.device,
            module,
            &pipeline_layout,
            &canonical,
            "GS Render Pipeline",
        );
        ctx.pipeline_cache
            .register_render_layouts(pipeline, smallvec::smallvec![layout.clone()]);
        self.pipeline = Some(pipeline);
        self.pipeline_key = Some(key);
        pipeline
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.render_layout
            .as_ref()
            .expect("GS render layout missing after prepare")
    }
}

impl GaussianPickResources {
    fn ensure_pipeline(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        depth_format: wgpu::TextureFormat,
    ) -> RenderPipelineId {
        use crate::core::gpu::binding_layout::{storage_buffer, texture_2d, uniform_buffer};

        let shader_options = ShaderCompilationOptions::default();
        let source = ShaderSource::File("entry/utility/3dgs/gaussian_pick");
        let shader_identity = ctx
            .shader_manager
            .pipeline_shader_hash(source, &shader_options);
        let key = GaussianPickPipelineKey {
            shader_identity,
            depth_format,
        };
        if self.pipeline_key == Some(key)
            && let Some(pipeline) = self.pipeline
        {
            return pipeline;
        }

        let layout = self.layout.get_or_insert_with(|| {
            Tracked::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GS Visual Pick"),
                        entries: &[
                            storage_buffer(0, wgpu::ShaderStages::VERTEX, true),
                            storage_buffer(1, wgpu::ShaderStages::VERTEX, true),
                            uniform_buffer(
                                2,
                                wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                            ),
                            texture_2d(
                                3,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::TextureSampleType::Depth,
                            ),
                        ],
                    }),
            )
        });
        let (module, shader_hash) =
            ctx.shader_manager
                .get_or_compile(ctx.device, source, &shader_options);
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("GS Visual Pick Pipeline Layout"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
        let target = ColorTargetKey::from(wgpu::ColorTargetState {
            format: GS_PICK_ID_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });
        let canonical = FullscreenPipelineKey::fullscreen(
            shader_hash,
            smallvec::smallvec![target],
            Some(DepthStencilKey::from(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })),
        )
        .with_topology(wgpu::PrimitiveTopology::TriangleStrip);
        let pipeline = ctx.pipeline_cache.get_or_create_fullscreen(
            ctx.device,
            module,
            &pipeline_layout,
            &canonical,
            "GS Visual Pick Pipeline",
        );
        ctx.pipeline_cache
            .register_render_layouts(pipeline, smallvec::smallvec![layout.clone()]);
        self.pipeline = Some(pipeline);
        self.pipeline_key = Some(key);
        pipeline
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.layout
            .as_ref()
            .expect("GS visual-pick layout missing after prepare")
    }
}

impl GaussianCompositeResources {
    fn ensure_pipeline(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        color_format: wgpu::TextureFormat,
        msaa_samples: u32,
        relighting: bool,
    ) -> RenderPipelineId {
        use crate::core::gpu::binding_layout::{sampler, texture_2d, uniform_buffer};

        let mut shader_options = ShaderCompilationOptions::default();
        if relighting {
            shader_options.defines.set("GS_RELIGHTING", "1");
        }
        let source = ShaderSource::File("entry/utility/3dgs/gs_composite");
        let shader_identity = ctx
            .shader_manager
            .pipeline_shader_hash(source, &shader_options);
        let key = GaussianCompositePipelineKey {
            shader_identity,
            color_format,
            msaa_samples,
            relighting,
        };
        let cached_pipeline = if relighting {
            (self.relighting_pipeline_key == Some(key)).then_some(self.relighting_pipeline)
        } else {
            (self.pipeline_key == Some(key)).then_some(self.pipeline)
        }
        .flatten();
        if let Some(pipeline) = cached_pipeline {
            return pipeline;
        }

        let layout = {
            let layout_slot = if relighting {
                &mut self.relighting_layout
            } else {
                &mut self.composite_layout
            };
            layout_slot
                .get_or_insert_with(|| {
                    let mut entries = vec![
                        texture_2d(
                            0,
                            wgpu::ShaderStages::FRAGMENT,
                            wgpu::TextureSampleType::Float { filterable: true },
                        ),
                        sampler(
                            1,
                            wgpu::ShaderStages::FRAGMENT,
                            wgpu::SamplerBindingType::Filtering,
                        ),
                        uniform_buffer(2, wgpu::ShaderStages::FRAGMENT),
                    ];
                    if relighting {
                        entries.extend([
                            texture_2d(
                                3,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::TextureSampleType::Float { filterable: true },
                            ),
                            sampler(
                                4,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::SamplerBindingType::Filtering,
                            ),
                        ]);
                    }
                    Tracked::new(ctx.device.create_bind_group_layout(
                        &wgpu::BindGroupLayoutDescriptor {
                            label: Some(if relighting {
                                "GS Composite Relighting"
                            } else {
                                "GS Composite"
                            }),
                            entries: &entries,
                        },
                    ))
                })
                .clone()
        };
        let (module, shader_hash) =
            ctx.shader_manager
                .get_or_compile(ctx.device, source, &shader_options);
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("GS Composite Pipeline Layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let target = ColorTargetKey::from(wgpu::ColorTargetState {
            format: color_format,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let mut canonical =
            FullscreenPipelineKey::fullscreen(shader_hash, smallvec::smallvec![target], None);
        canonical.multisample = MultisampleKey::from(wgpu::MultisampleState {
            count: msaa_samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        });
        let pipeline = ctx.pipeline_cache.get_or_create_fullscreen(
            ctx.device,
            module,
            &pipeline_layout,
            &canonical,
            if relighting {
                "GS Composite Relighting Pipeline"
            } else {
                "GS Composite Pipeline"
            },
        );
        ctx.pipeline_cache
            .register_render_layouts(pipeline, smallvec::smallvec![layout.clone()]);
        if relighting {
            self.relighting_pipeline = Some(pipeline);
            self.relighting_pipeline_key = Some(key);
        } else {
            self.pipeline = Some(pipeline);
            self.pipeline_key = Some(key);
        }
        pipeline
    }

    fn layout(&self, relighting: bool) -> &Tracked<wgpu::BindGroupLayout> {
        if relighting {
            self.relighting_layout
                .as_ref()
                .expect("GS relighting composite layout missing after prepare")
        } else {
            self.composite_layout
                .as_ref()
                .expect("GS composite layout missing after prepare")
        }
    }
}

impl GaussianSplattingFeature {
    #[allow(clippy::similar_names)]
    pub(crate) fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        snapshot: GaussianSnapshot<'a>,
        active_color: TextureNodeId,
        active_depth: TextureNodeId,
        scene_depth: TextureNodeId,
        relighting: Option<GaussianRelightingCompositeInput>,
    ) -> TextureNodeId {
        let GaussianSplattingFeature {
            compute,
            render,
            picker,
            composite,
            ..
        } = self;

        let workset_buffers = ctx.graph.add_pass("GS_Compute", |builder| {
            builder.demand_global_state(snapshot.global_state_key);
            if snapshot.worksets.is_empty() {
                // Zero-dispatch MGS targets still mutate the transactional GPU
                // residency domain, so the graph must retain this otherwise
                // output-free prefetch pass.
                builder.mark_side_effect();
            }
            let mut graph_buffers = Vec::with_capacity(snapshot.worksets.len());
            let mut workset_states = Vec::with_capacity(snapshot.worksets.len());
            let page_dispatch_buffer_size = snapshot
                .page_dispatch_stride
                .checked_mul(snapshot.page_plans.len().max(1) as u64)
                .expect("Gaussian page dispatch buffer size overflowed u64");
            let page_dispatch_buf = builder.create_buffer(
                "GS_Page_Dispatch",
                BufferDesc::new(
                    page_dispatch_buffer_size,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                ),
            );

            for &plan in snapshot.worksets {
                debug_assert!(u64::from(plan.active_capacity) <= plan.candidate_count);
                let instance_start = plan.instance_plan_start as usize;
                let instance_end = instance_start + plan.instance_plan_count as usize;
                debug_assert!(instance_start < instance_end);
                let upload_count = usize::try_from(plan.active_capacity.max(1))
                    .expect("Gaussian point count exceeds usize capacity");
                let sort_key_buffer_size =
                    (plan.sort_layout.key_capacity * std::mem::size_of::<u32>()) as u64;

                let splat_buf = builder.create_buffer(
                    "GS_Splats",
                    BufferDesc::new(
                        (upload_count * std::mem::size_of::<Splat2D>()) as u64,
                        wgpu::BufferUsages::STORAGE,
                    ),
                );
                let sort_infos_buf = builder.create_buffer(
                    "GS_Sort_Infos",
                    BufferDesc::new(
                        std::mem::size_of::<GpuSortInfos>() as u64,
                        wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                    ),
                );
                let sort_dispatch_buf = builder.create_buffer(
                    "GS_Sort_Dispatch",
                    BufferDesc::new(
                        std::mem::size_of::<[u32; 3]>() as u64,
                        wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::INDIRECT,
                    ),
                );
                let sort_internal_buf = builder.create_buffer(
                    "GS_Sort_Internal",
                    BufferDesc::new(
                        (plan.sort_layout.internal_buffer_words * std::mem::size_of::<u32>())
                            as u64,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    ),
                );
                let sort_depths_a_buf = builder.create_buffer(
                    "GS_Sort_Depths_A",
                    BufferDesc::new(sort_key_buffer_size, wgpu::BufferUsages::STORAGE),
                );
                let alternate_depths = builder.create_buffer(
                    "GS_Sort_Depths_B",
                    BufferDesc::new(sort_key_buffer_size, wgpu::BufferUsages::STORAGE),
                );
                let sort_indices_a_buf = builder.create_buffer(
                    "GS_Sort_Indices_A",
                    BufferDesc::new(sort_key_buffer_size, wgpu::BufferUsages::STORAGE),
                );
                let alternate_indices = builder.create_buffer(
                    "GS_Sort_Indices_B",
                    BufferDesc::new(sort_key_buffer_size, wgpu::BufferUsages::STORAGE),
                );
                let draw_indirect_buf = builder.create_buffer(
                    "GS_Draw_Indirect",
                    BufferDesc::new(
                        std::mem::size_of::<GpuDrawIndirect>() as u64,
                        wgpu::BufferUsages::INDIRECT
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                    ),
                );
                let buffers = GaussianViewWorksetBuffers {
                    splat_buf,
                    sort_infos_buf,
                    sort_dispatch_buf,
                    sort_internal_buf,
                    sort_depths_a_buf,
                    sort_depths_b_buf: alternate_depths,
                    sort_indices_a_buf,
                    sort_indices_b_buf: alternate_indices,
                    draw_indirect_buf,
                    sort_layout: plan.sort_layout,
                    sort_infos_init: GpuSortInfos {
                        keys_size: 0,
                        max_workgroups: u32::try_from(plan.sort_layout.max_workgroups)
                            .expect("Gaussian sort workgroup count exceeds u32"),
                        scan_levels: u32::try_from(plan.sort_layout.scan_level_count)
                            .expect("Gaussian sort scan level count exceeds u32"),
                        dispatch_x: 0,
                        dispatch_y: 1,
                        dispatch_z: 1,
                    },
                    draw_indirect_init: GpuDrawIndirect {
                        vertex_count: SPLAT_VERTEX_COUNT,
                        instance_count: 0,
                        base_vertex: 0,
                        base_instance: 0,
                    },
                };
                graph_buffers.push(buffers);
                workset_states.push(GaussianViewWorksetComputeState {
                    buffers,
                    plan,
                    preprocess_bg2: None,
                    sort_bg_a_to_b: None,
                    sort_bg_b_to_a: None,
                });
            }

            let instance_states = snapshot
                .plans
                .iter()
                .copied()
                .map(|plan| GaussianInstanceComputeState {
                    plan,
                    render_settings_buf: builder.create_buffer(
                        "GS_Instance_Settings",
                        BufferDesc::new(
                            std::mem::size_of::<GpuRenderSettings>() as u64,
                            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        ),
                    ),
                    preprocess_bg3: None,
                })
                .collect::<Vec<_>>();
            let graph_buffers = builder.graph.alloc_slice(&graph_buffers);
            let workset_states = builder.graph.alloc_slice_mut(&workset_states);
            let instance_states = builder.graph.alloc_slice_mut(&instance_states);
            let page_states: Vec<_> = snapshot
                .page_plans
                .iter()
                .copied()
                .enumerate()
                .map(|(index, plan)| PageComputeState {
                    plan,
                    dispatch_dynamic_offset: snapshot
                        .page_dispatch_stride
                        .checked_mul(index as u64)
                        .and_then(|offset| u32::try_from(offset).ok())
                        .expect("Gaussian page dispatch dynamic offset exceeds u32"),
                    preprocess_bg1: None,
                })
                .collect();
            let page_states = builder.graph.alloc_slice_mut(&page_states);
            (
                GaussianComputePassNode {
                    resources: compute,
                    batch: snapshot.batch,
                    global_state_key: snapshot.global_state_key,
                    sort_config: snapshot.sort_config,
                    residency_request_epoch: snapshot.residency_request_epoch,
                    presentation_evidence: snapshot.presentation_evidence,
                    preprocess_pipelines: None,
                    sort_pipelines: None,
                    worksets: workset_states,
                    instances: instance_states,
                    pages: page_states,
                    page_dispatch_buf,
                    page_dispatch_stride: snapshot.page_dispatch_stride,
                    #[cfg(feature = "rdg_bench_support")]
                    visible_sample: snapshot.visible_sample,
                },
                graph_buffers,
            )
        });

        if snapshot.worksets.is_empty() {
            return active_color;
        }

        if let Some(pick) = snapshot.pick_sample {
            let pick_color = ctx.graph.add_pass("GS_Visual_Pick", |builder| {
                for &workset in workset_buffers {
                    builder.read_buffer(workset.splat_buf);
                    builder.read_buffer(workset.sort_indices_a_buf);
                    builder.read_buffer(workset.draw_indirect_buf);
                }
                builder.read_texture(scene_depth);
                let settings_buffer = builder.create_buffer(
                    "GS_Pick_Settings",
                    BufferDesc::new(
                        std::mem::size_of::<GpuPickSettings>() as u64,
                        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    ),
                );
                let pick_color = builder.create_texture(
                    "GS_Pick_ID",
                    TextureDesc::new_2d(
                        1,
                        1,
                        GS_PICK_ID_FORMAT,
                        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    ),
                );
                let pick_depth = builder.create_texture(
                    "GS_Pick_Depth",
                    TextureDesc::new_2d(
                        1,
                        1,
                        ctx.frame_config.depth_format,
                        wgpu::TextureUsages::RENDER_ATTACHMENT,
                    ),
                );
                let worksets = workset_buffers
                    .iter()
                    .copied()
                    .map(|buffers| GaussianViewWorksetPickState {
                        buffers,
                        pick_bg: None,
                    })
                    .collect::<Vec<_>>();
                let worksets = builder.graph.alloc_slice_mut(&worksets);
                (
                    GaussianPickPassNode {
                        resources: &mut picker.resources,
                        pipeline: None,
                        depth_format: ctx.frame_config.depth_format,
                        settings: pick.settings,
                        settings_buffer,
                        worksets,
                        scene_depth,
                        pick_color,
                        pick_depth,
                    },
                    pick_color,
                )
            });
            ctx.graph.add_pass("GS_Visual_Pick_Readback", |builder| {
                builder.read_texture(pick_color);
                builder.mark_side_effect();
                (
                    GaussianPickReadbackPassNode {
                        sample: pick.sample,
                        pick_color,
                    },
                    (),
                )
            });
        }

        let gs_accumulation = ctx.graph.add_pass("GS_Render", |builder| {
            for &workset in workset_buffers {
                builder.read_buffer(workset.splat_buf);
                builder.read_buffer(workset.sort_indices_a_buf);
                builder.read_buffer(workset.draw_indirect_buf);
            }
            builder.read_texture(active_depth);

            let accumulation_desc = TextureDesc::new_2d(
                ctx.frame_config.width,
                ctx.frame_config.height,
                GS_ACCUMULATION_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            );
            let accumulation_resolved =
                builder.create_texture("GS_Accumulation", accumulation_desc);
            let accumulation_target = if ctx.frame_config.msaa_samples > 1 {
                builder.create_texture(
                    "GS_Accumulation_MSAA",
                    TextureDesc::new(
                        ctx.frame_config.width,
                        ctx.frame_config.height,
                        1,
                        1,
                        ctx.frame_config.msaa_samples,
                        wgpu::TextureDimension::D2,
                        GS_ACCUMULATION_FORMAT,
                        wgpu::TextureUsages::RENDER_ATTACHMENT,
                    ),
                )
            } else {
                accumulation_resolved
            };
            let render_states: Vec<_> = workset_buffers
                .iter()
                .copied()
                .map(|buffers| GaussianViewWorksetRenderState {
                    buffers,
                    render_bg: None,
                })
                .collect();
            let render_states = builder.graph.alloc_slice_mut(&render_states);
            (
                GaussianRenderPassNode {
                    resources: render,
                    pipeline: None,
                    msaa_samples: ctx.frame_config.msaa_samples,
                    depth_format: ctx.frame_config.depth_format,
                    worksets: render_states,
                    color_target: accumulation_target,
                    resolve_target: (ctx.frame_config.msaa_samples > 1)
                        .then_some(accumulation_resolved),
                    depth_target: active_depth,
                },
                accumulation_resolved,
            )
        });

        ctx.graph.add_pass("GS_Composite", |builder| {
            builder.read_texture(gs_accumulation);
            if let Some(relighting) = relighting {
                builder.read_texture(relighting.texture);
            }
            let composite_settings_size = if relighting.is_some() {
                std::mem::size_of::<GpuRelightingCompositeSettings>()
            } else {
                std::mem::size_of::<GpuCompositeSettings>()
            };
            let composite_settings = builder.create_buffer(
                "GS_Composite_Settings",
                BufferDesc::new(
                    composite_settings_size as u64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                ),
            );
            let color_out = builder.mutate_texture(active_color, "GS_Composite_Color");
            (
                GaussianCompositePassNode {
                    resources: composite,
                    pipeline: None,
                    msaa_samples: ctx.frame_config.msaa_samples,
                    color_format: ctx.frame_config.hdr_format,
                    settings: GpuCompositeSettings {
                        flags: [
                            compositing_domain_flag(snapshot.compositing_domain),
                            0,
                            0,
                            0,
                        ],
                    },
                    relighting_settings: relighting.map(|relighting| {
                        GpuRelightingCompositeSettings {
                            flags: [
                                compositing_domain_flag(snapshot.compositing_domain),
                                0,
                                0,
                                0,
                            ],
                            relighting: [
                                relighting.blend,
                                relighting.brightness,
                                relighting.background,
                                0.0,
                            ],
                        }
                    }),
                    accumulation_tex: gs_accumulation,
                    relighting_tex: relighting.map(|relighting| relighting.texture),
                    composite_settings_buf: composite_settings,
                    color_target: color_out,
                    composite_bg: None,
                },
                color_out,
            )
        })
    }
}

struct GaussianComputePassNode<'a> {
    resources: &'a mut GaussianComputeResources,
    batch: GaussianFrameBatchId,
    global_state_key: GlobalStateKey,
    sort_config: GaussianSortConfig,
    residency_request_epoch: u64,
    presentation_evidence: FrameOwnerId<Arc<GaussianPresentationAttemptEvidence>>,
    preprocess_pipelines: Option<GaussianPreprocessPipelines>,
    sort_pipelines: Option<GaussianSortPipelines>,
    worksets: &'a mut [GaussianViewWorksetComputeState],
    instances: &'a mut [GaussianInstanceComputeState],
    pages: &'a mut [PageComputeState],
    page_dispatch_buf: BufferNodeId,
    page_dispatch_stride: u64,
    #[cfg(feature = "rdg_bench_support")]
    visible_sample: Option<FrameOwnerId<GaussianVisibleReadbackSample>>,
}

impl<'a> PassNode<'a> for GaussianComputePassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        let mut radial_reveal_demand = [false; 2];
        let mut grid_reveal_demand = [false; 2];
        let mut degree_four_demand = [false; 3];
        for page in self.pages.iter() {
            if page.plan.source_count == 0 || page.plan.selected_count == 0 {
                continue;
            }
            let instance = &self.instances[page.plan.instance_plan_index as usize];
            record_gaussian_preprocess_pipeline_demand(
                instance.plan.sh_degree,
                page.plan.source_kind,
                instance.plan.presentation.kind(),
                &mut radial_reveal_demand,
                &mut grid_reveal_demand,
                &mut degree_four_demand,
            );
        }
        let (preprocess_pipelines, sort_pipelines) = self.resources.ensure_pipelines(
            ctx,
            self.global_state_key,
            self.sort_config,
            radial_reveal_demand,
            grid_reveal_demand,
            degree_four_demand,
        );
        self.preprocess_pipelines = Some(preprocess_pipelines);
        self.sort_pipelines = Some(sort_pipelines);

        let residency = ctx.gaussian_frames.residency(self.batch);
        let frame_assets = ctx.gaussian_frames.assets(self.batch);
        let device_limits = ctx.device.limits();
        let table_binding_limit = GaussianComputeResources::table_binding_limit(&device_limits);
        for frame_asset in frame_assets {
            residency.observe_source(
                frame_asset.handle,
                frame_asset.version,
                frame_asset.residency_identity(),
            );
        }

        // Discover table groups first, then probe residency only for physical
        // tables shared by multiple pages. The registry is dense by asset and
        // sorted by native identity, avoiding frame-local table HashMaps while
        // retaining logarithmic lookup for unusual multi-table assets.
        let mut reusable_tables = GaussianReusableTableRegistry::new(frame_assets.len());
        for (asset_index, frame_asset) in frame_assets.iter().enumerate() {
            if frame_asset.has_streamed_pages() || frame_asset.batched || frame_asset.fully_resident
            {
                continue;
            }
            let asset_index = u32::try_from(asset_index).expect("Gaussian asset index exceeds u32");
            for source_page in frame_asset.asset.pages() {
                let Some(identity) = GaussianComputeResources::shared_table_identity(
                    table_binding_limit,
                    source_page,
                ) else {
                    continue;
                };
                reusable_tables.observe(asset_index, identity, true);
            }
        }
        for page_state in self.pages.iter() {
            let frame_asset = &frame_assets[page_state.plan.asset_index as usize];
            if !frame_asset.has_streamed_pages() {
                continue;
            }
            let source_page = dispatch_source_page(frame_asset, &page_state.plan);
            if let Some(identity) =
                GaussianComputeResources::shared_table_identity(table_binding_limit, source_page)
            {
                reusable_tables.observe(page_state.plan.asset_index, identity, true);
            }
        }

        for (asset_index, frame_asset) in frame_assets.iter().enumerate() {
            if frame_asset.has_streamed_pages() || frame_asset.batched || frame_asset.fully_resident
            {
                continue;
            }
            let asset_index = u32::try_from(asset_index).expect("Gaussian asset index exceeds u32");
            for source_page in frame_asset.asset.pages() {
                let Some(identity) = GaussianComputeResources::shared_table_identity(
                    table_binding_limit,
                    source_page,
                ) else {
                    continue;
                };
                if !reusable_tables.should_probe(asset_index, identity) {
                    continue;
                }
                let Some(gpu) = residency.page(frame_asset.handle, source_page.id().into()) else {
                    continue;
                };
                if gpu.shared_table_identity == Some(identity) {
                    reusable_tables.install(
                        asset_index,
                        identity,
                        ReusableGaussianTable {
                            identity,
                            buffer: gpu.source_tables,
                            size: gpu.source_tables_size,
                        },
                    );
                }
            }
        }
        for page_state in self.pages.iter() {
            let frame_asset = &frame_assets[page_state.plan.asset_index as usize];
            if !frame_asset.has_streamed_pages() {
                continue;
            }
            let source_page = dispatch_source_page(frame_asset, &page_state.plan);
            let Some(identity) =
                GaussianComputeResources::shared_table_identity(table_binding_limit, source_page)
            else {
                continue;
            };
            if !reusable_tables.should_probe(page_state.plan.asset_index, identity) {
                continue;
            }
            let Some(gpu) = residency.page(frame_asset.handle, page_state.plan.source_page_key)
            else {
                continue;
            };
            if gpu.shared_table_identity == Some(identity) {
                reusable_tables.install(
                    page_state.plan.asset_index,
                    identity,
                    ReusableGaussianTable {
                        identity,
                        buffer: gpu.source_tables,
                        size: gpu.source_tables_size,
                    },
                );
            }
        }

        let preprocess_layout_g1 = self.resources.preprocess_layout_g1.clone().unwrap();
        let preprocess_layout_g2 = self.resources.preprocess_layout_g2.clone().unwrap();
        let preprocess_layout_g3 = self.resources.preprocess_layout_g3.clone().unwrap();
        let sort_layout = self.resources.sort_layout.clone().unwrap();

        let packed_page_dispatch = pack_page_dispatch_settings(
            self.pages.iter().map(|page| {
                (
                    page.plan.source_start,
                    page.plan.source_count,
                    page.plan.selected_count,
                    page.plan.sampling_stride,
                )
            }),
            self.page_dispatch_stride,
        );
        if !packed_page_dispatch.is_empty() {
            ctx.queue_writes.write_buffer(
                ctx.views.get_buffer(self.page_dispatch_buf),
                0,
                &packed_page_dispatch,
            );
        }

        for workset in self.worksets.iter_mut() {
            ctx.queue_writes.write_buffer(
                ctx.views.get_buffer(workset.buffers.sort_infos_buf),
                0,
                bytemuck::bytes_of(&workset.buffers.sort_infos_init),
            );
            ctx.queue_writes.write_buffer(
                ctx.views.get_buffer(workset.buffers.draw_indirect_buf),
                0,
                bytemuck::bytes_of(&workset.buffers.draw_indirect_init),
            );

            let preprocess_bg2 = ctx
                .build_bind_group(&preprocess_layout_g2, Some("GS Preprocess BG2"))
                .bind_buffer(0, workset.buffers.sort_infos_buf)
                .bind_buffer(1, workset.buffers.sort_depths_a_buf)
                .bind_buffer(2, workset.buffers.sort_indices_a_buf)
                .build();

            let sort_bg_a_to_b = ctx
                .build_bind_group(&sort_layout, Some("GS Sort BG A to B"))
                .bind_buffer(0, workset.buffers.sort_infos_buf)
                .bind_buffer(1, workset.buffers.sort_internal_buf)
                .bind_buffer(2, workset.buffers.sort_depths_a_buf)
                .bind_buffer(3, workset.buffers.sort_depths_b_buf)
                .bind_buffer(4, workset.buffers.sort_indices_a_buf)
                .bind_buffer(5, workset.buffers.sort_indices_b_buf)
                .build();
            let sort_bg_b_to_a = ctx
                .build_bind_group(&sort_layout, Some("GS Sort BG B to A"))
                .bind_buffer(0, workset.buffers.sort_infos_buf)
                .bind_buffer(1, workset.buffers.sort_internal_buf)
                .bind_buffer(2, workset.buffers.sort_depths_b_buf)
                .bind_buffer(3, workset.buffers.sort_depths_a_buf)
                .bind_buffer(4, workset.buffers.sort_indices_b_buf)
                .bind_buffer(5, workset.buffers.sort_indices_a_buf)
                .build();

            workset.preprocess_bg2 = Some(preprocess_bg2);
            workset.sort_bg_a_to_b = Some(sort_bg_a_to_b);
            workset.sort_bg_b_to_a = Some(sort_bg_b_to_a);
        }

        for instance in self.instances.iter_mut() {
            let render_settings = GaussianComputeResources::render_settings(&instance.plan);
            ctx.queue_writes.write_buffer(
                ctx.views.get_buffer(instance.render_settings_buf),
                0,
                bytemuck::bytes_of(&render_settings),
            );
            instance.preprocess_bg3 = Some(
                ctx.build_bind_group(&preprocess_layout_g3, Some("GS Preprocess BG3"))
                    .bind_buffer(0, instance.render_settings_buf)
                    .build(),
            );
        }

        // Give every rendered page first claim on the per-attempt upload
        // budget. Explicit zero-dispatch streamed targets follow in source
        // round-robin order; capacity-dropped pages remain non-speculative.
        let residency_request_order = gaussian_page_residency_request_order(
            self.pages.iter().map(|page| &page.plan),
            frame_assets.len(),
            self.residency_request_epoch,
        );
        // A fully warm source can resolve all requested Pages with one
        // attempt lock and one domain lock. The atomic batch itself has zero
        // side effects on a miss, so it also serves as the exact membership
        // probe; a separate snapshot would merely acquire both locks twice.
        let mut request_indices_by_asset = (0..frame_assets.len())
            .map(|_| Vec::new())
            .collect::<Vec<Vec<usize>>>();
        for &page_index in &residency_request_order {
            request_indices_by_asset[self.pages[page_index].plan.asset_index as usize]
                .push(page_index);
        }
        let mut warm_resident_pages = vec![None; self.pages.len()];
        for (asset_index, page_indices) in request_indices_by_asset.iter().enumerate() {
            if page_indices.len() < 2 {
                continue;
            }
            let frame_asset = &frame_assets[asset_index];
            // A programmatically packed fully-resident static asset may share
            // one SH table across several Pages. Its scalar path discovers
            // that table after the first resident Page and therefore excludes
            // the table bytes from later request records. The static discovery
            // pass above intentionally skips fully-resident assets, so an
            // eager whole-source byte calculation would count the table once
            // per Page and change request/budget telemetry. Keep this uncommon
            // already-resident case on the scalar path. Streamed sources and
            // non-fully-resident static sources pre-discover reusable tables
            // and preserve exact sequential accounting in the batch below.
            if !gaussian_warm_batch_preserves_request_accounting(
                frame_asset.has_streamed_pages(),
                frame_asset.fully_resident,
            ) {
                continue;
            }
            let mut requests = Vec::with_capacity(page_indices.len());
            let mut valid = true;
            for &page_index in page_indices {
                let plan = &self.pages[page_index].plan;
                if let Ok((_, upload_bytes)) = gaussian_page_upload_request(
                    frame_asset,
                    plan,
                    &device_limits,
                    table_binding_limit,
                    &reusable_tables,
                ) {
                    requests.push((plan.source_page_key, upload_bytes));
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }
            let Some(pages) =
                residency.request_pages_if_all_resident(frame_asset.handle, &requests)
            else {
                continue;
            };
            debug_assert_eq!(pages.len(), page_indices.len());
            for (&page_index, page) in page_indices.iter().zip(pages) {
                warm_resident_pages[page_index] = Some(page);
            }
        }
        for page_index in residency_request_order {
            let page_state = &mut self.pages[page_index];
            let residency_prefetch = page_state.plan.source_count == 0;
            let instance = &self.instances[page_state.plan.instance_plan_index as usize];
            assert_eq!(page_state.plan.asset_index, instance.plan.asset_index);
            let frame_asset = ctx
                .gaussian_frames
                .asset(self.batch, page_state.plan.asset_index);
            let page_key = page_state.plan.source_page_key;
            let gpu_page = if let Some(page) = warm_resident_pages[page_index].take() {
                page
            } else {
                let asset = dispatch_source_asset(frame_asset, &page_state.plan);
                let (reusable_table, upload_bytes) = match gaussian_page_upload_request(
                    frame_asset,
                    &page_state.plan,
                    &device_limits,
                    table_binding_limit,
                    &reusable_tables,
                ) {
                    Ok(request) => request,
                    Err(error) => {
                        log::error!("Skipping Gaussian page upload: {error}");
                        continue;
                    }
                };
                match residency.request_page(instance.plan.handle, page_key, upload_bytes) {
                    GaussianPageRequest::Resident(page) => page,
                    GaussianPageRequest::UploadAllowed { .. } => {
                        let page = if page_state.plan.batched {
                            Ok(GaussianComputeResources::create_batched_gpu_page(
                                ctx.device,
                                &ctx.queue_writes,
                                asset,
                            ))
                        } else {
                            GaussianComputeResources::create_gpu_page(
                                ctx.device,
                                &device_limits,
                                table_binding_limit,
                                &ctx.queue_writes,
                                dispatch_source_page(frame_asset, &page_state.plan),
                                reusable_table.as_ref(),
                            )
                        };
                        let page = match page {
                            Ok(page) => page,
                            Err(error) => {
                                log::error!("Skipping Gaussian page upload: {error}");
                                continue;
                            }
                        };
                        let charges = GaussianComputeResources::physical_charges(&page);
                        residency
                            .publish_page(instance.plan.handle, page_key, page.clone(), &charges)
                            .expect("reserved Gaussian page upload failed publication");
                        page
                    }
                    GaussianPageRequest::PendingUpload | GaussianPageRequest::Deferred => {
                        continue;
                    }
                }
            };
            assert_eq!(gpu_page.source_kind, page_state.plan.source_kind);
            assert_eq!(gpu_page.point_count, page_state.plan.point_count);
            if let Some(identity) = gpu_page.shared_table_identity {
                reusable_tables.install(
                    page_state.plan.asset_index,
                    identity,
                    ReusableGaussianTable {
                        identity,
                        buffer: gpu_page.source_tables.clone(),
                        size: gpu_page.source_tables_size,
                    },
                );
            }
            if residency_prefetch {
                debug_assert_eq!(page_state.plan.selected_count, 0);
                continue;
            }
            let workset = &self.worksets[instance.plan.workset_index as usize];
            debug_assert!(
                page_state
                    .plan
                    .source_start
                    .checked_add(page_state.plan.source_count)
                    .is_some_and(|end| end <= page_state.plan.point_count)
            );
            let source_points_size = wgpu::BufferSize::new(gpu_page.source_points_size);
            let source_tables_size = wgpu::BufferSize::new(gpu_page.source_tables_size);
            page_state.preprocess_bg1 = Some(
                ctx.build_bind_group(&preprocess_layout_g1, Some("GS Page Preprocess BG1"))
                    .bind_raw_buffer(
                        0,
                        RawBufferBinding::new(
                            &gpu_page.source_points,
                            gpu_page.source_points.id(),
                            source_points_size,
                        ),
                    )
                    .bind_raw_buffer(
                        1,
                        RawBufferBinding::new(
                            &gpu_page.source_tables,
                            gpu_page.source_tables.id(),
                            source_tables_size,
                        ),
                    )
                    .bind_buffer(2, workset.buffers.splat_buf)
                    .bind_buffer_range(
                        3,
                        self.page_dispatch_buf,
                        0,
                        wgpu::BufferSize::new(GPU_PAGE_DISPATCH_SIZE)
                            .expect("Gaussian page dispatch binding must be non-zero"),
                    )
                    .build(),
            );
        }
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let presentation_evidence = ctx.resolve_owned_shared_state(self.presentation_evidence);
        // MGS dispatches retain one logical Region owner. Lock their dense
        // evidence buffer once for the complete pass instead of once per Page;
        // pure SSOG submissions have no execution-owned Regions and avoid the
        // lock entirely.
        let mut submitted_selected_splats = (presentation_evidence.execution_region_count != 0)
            .then(|| presentation_evidence.submitted_selected_splats.lock());
        let preprocess_pipeline_ids = self
            .preprocess_pipelines
            .expect("GS preprocess pipelines missing");
        let sort_pipelines = self.sort_pipelines.expect("GS sort pipelines missing");
        let global_bind_group = ctx.global_bind_group.expect(
            "GS_Compute scene Global Group 0 is missing; its demand was not declared or finalized",
        );

        for workset in self.worksets.iter() {
            let preprocess_bg2 = ctx.resolve_prepared_bind_group(
                workset.preprocess_bg2.expect("GS preprocess BG2 missing"),
            );

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("GS Preprocess"),
                    timestamp_writes: None,
                });
                cpass.set_bind_group(0, global_bind_group, &[]);
                cpass.set_bind_group(2, preprocess_bg2, &[]);
                let instance_start = workset.plan.instance_plan_start as usize;
                let instance_end = instance_start + workset.plan.instance_plan_count as usize;
                for instance in &self.instances[instance_start..instance_end] {
                    let preprocess_bg3 = ctx.resolve_prepared_bind_group(
                        instance.preprocess_bg3.expect("GS preprocess BG3 missing"),
                    );
                    cpass.set_bind_group(3, preprocess_bg3, &[]);
                    let page_start = instance.plan.page_plan_start as usize;
                    let page_end = page_start + instance.plan.page_plan_count as usize;
                    for page_state in &self.pages[page_start..page_end] {
                        if page_state.plan.selected_count == 0 || page_state.plan.source_count == 0
                        {
                            continue;
                        }
                        let Some(preprocess_bg1) = page_state.preprocess_bg1 else {
                            continue;
                        };
                        let pipeline_id = preprocess_pipeline_ids.select(
                            page_state.plan.source_kind,
                            instance.plan.presentation.kind(),
                            instance.plan.sh_degree,
                        );
                        let pipeline = ctx.pipeline_cache.get_compute_pipeline(pipeline_id);
                        let preprocess_bg1 = ctx.resolve_prepared_bind_group(preprocess_bg1);
                        cpass.set_pipeline(pipeline);
                        cpass.set_bind_group(
                            1,
                            preprocess_bg1,
                            &[page_state.dispatch_dynamic_offset],
                        );
                        if page_state.plan.selected_count != 0 {
                            if let Some(evidence) = submitted_selected_splats.as_deref_mut() {
                                GaussianPresentationAttemptEvidence::record_draw(
                                    evidence,
                                    page_state.plan.streaming_region_index,
                                    page_state.plan.selected_count,
                                );
                            }
                            let workgroups =
                                page_state.plan.selected_count.div_ceil(PREPROCESS_WG_SIZE);
                            cpass.dispatch_workgroups(workgroups, 1, 1);
                        }
                    }
                }
            }

            encoder.copy_buffer_to_buffer(
                ctx.get_buffer(workset.buffers.sort_infos_buf),
                SORT_DISPATCH_INDIRECT_OFFSET,
                ctx.get_buffer(workset.buffers.sort_dispatch_buf),
                0,
                std::mem::size_of::<[u32; 3]>() as u64,
            );

            let sort_bg_a_to_b = ctx.resolve_prepared_bind_group(
                workset
                    .sort_bg_a_to_b
                    .expect("GS sort A-to-B bind group missing"),
            );
            let sort_bg_b_to_a = ctx.resolve_prepared_bind_group(
                workset
                    .sort_bg_b_to_a
                    .expect("GS sort B-to-A bind group missing"),
            );
            let sort_dispatch = ctx.get_buffer(workset.buffers.sort_dispatch_buf);
            let sort_internal = ctx.get_buffer(workset.buffers.sort_internal_buf);
            let histogram_bytes = u64::try_from(
                workset
                    .buffers
                    .sort_layout
                    .histogram_words
                    .checked_mul(std::mem::size_of::<u32>())
                    .expect("Gaussian sort histogram byte size overflow"),
            )
            .expect("Gaussian sort histogram byte size exceeds u64");

            {
                for (pass_index, radix_pass) in sort_pipelines.radix_passes.iter().enumerate() {
                    let sort_bg = if pass_index % 2 == 0 {
                        sort_bg_a_to_b
                    } else {
                        sort_bg_b_to_a
                    };

                    // The visible count is GPU-generated and can shrink between
                    // frames. Clear the whole fixed-capacity histogram so
                    // inactive workgroups never contribute stale counts.
                    encoder.clear_buffer(sort_internal, 0, Some(histogram_bytes));

                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("GS Sort Histogram"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(
                            ctx.pipeline_cache
                                .get_compute_pipeline(radix_pass.histogram),
                        );
                        cpass.set_bind_group(0, sort_bg, &[]);
                        cpass.dispatch_workgroups_indirect(sort_dispatch, 0);
                    }

                    for level in 0..workset.buffers.sort_layout.scan_level_count {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("GS Sort Prefix Scan"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(
                            ctx.pipeline_cache
                                .get_compute_pipeline(sort_pipelines.prefix_scan[level]),
                        );
                        cpass.set_bind_group(0, sort_bg_a_to_b, &[]);
                        cpass.dispatch_workgroups(
                            workset.buffers.sort_layout.scan_workgroups[level],
                            1,
                            1,
                        );
                    }
                    for level in (0..workset
                        .buffers
                        .sort_layout
                        .scan_level_count
                        .saturating_sub(1))
                        .rev()
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("GS Sort Prefix Add"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(
                            ctx.pipeline_cache
                                .get_compute_pipeline(sort_pipelines.prefix_add[level]),
                        );
                        cpass.set_bind_group(0, sort_bg_a_to_b, &[]);
                        cpass.dispatch_workgroups(
                            workset.buffers.sort_layout.scan_workgroups[level],
                            1,
                            1,
                        );
                    }

                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("GS Sort Scatter"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(
                            ctx.pipeline_cache.get_compute_pipeline(radix_pass.scatter),
                        );
                        cpass.set_bind_group(0, sort_bg, &[]);
                        cpass.dispatch_workgroups_indirect(sort_dispatch, 0);
                    }
                }
            }

            encoder.copy_buffer_to_buffer(
                ctx.get_buffer(workset.buffers.sort_infos_buf),
                0,
                ctx.get_buffer(workset.buffers.draw_indirect_buf),
                4,
                4,
            );
        }
        #[cfg(feature = "rdg_bench_support")]
        if let Some(sample_id) = self.visible_sample {
            ctx.resolve_owned_shared_state(sample_id)
                .encode(ctx, encoder, self.worksets);
        }
    }
}

struct GaussianPickPassNode<'a> {
    resources: &'a mut GaussianPickResources,
    pipeline: Option<RenderPipelineId>,
    depth_format: wgpu::TextureFormat,
    settings: GpuPickSettings,
    settings_buffer: BufferNodeId,
    worksets: &'a mut [GaussianViewWorksetPickState],
    scene_depth: TextureNodeId,
    pick_color: TextureNodeId,
    pick_depth: TextureNodeId,
}

impl<'a> PassNode<'a> for GaussianPickPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.pipeline = Some(self.resources.ensure_pipeline(ctx, self.depth_format));
        ctx.queue_writes.write_buffer(
            ctx.views.get_buffer(self.settings_buffer),
            0,
            bytemuck::bytes_of(&self.settings),
        );
        let layout = self.resources.layout().clone();
        for workset in self.worksets.iter_mut() {
            workset.pick_bg = Some(
                ctx.build_bind_group(&layout, Some("GS Visual Pick BG"))
                    .bind_buffer(0, workset.buffers.splat_buf)
                    .bind_buffer(1, workset.buffers.sort_indices_a_buf)
                    .bind_buffer(2, self.settings_buffer)
                    .bind_texture(3, self.scene_depth)
                    .build(),
            );
        }
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let color_attachment = ctx
            .get_color_attachment(
                self.pick_color,
                RenderTargetOps::Clear(wgpu::Color::TRANSPARENT),
                None,
            )
            .expect("GS visual-pick color target missing");
        let depth_attachment = ctx
            .get_depth_stencil_attachment(self.pick_depth, 0.0)
            .expect("GS visual-pick depth target missing");
        let pipeline = ctx.pipeline_cache.get_render_pipeline(
            self.pipeline
                .expect("GS visual-pick pipeline missing after prepare"),
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("GS Visual Pick"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: Some(depth_attachment),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        for workset in self.worksets.iter() {
            pass.set_bind_group(
                0,
                ctx.resolve_prepared_bind_group(
                    workset.pick_bg.expect("GS visual-pick BG missing"),
                ),
                &[],
            );
            pass.draw_indirect(ctx.get_buffer(workset.buffers.draw_indirect_buf), 0);
        }
    }
}

struct GaussianPickReadbackPassNode {
    sample: FrameOwnerId<GaussianPickSample>,
    pick_color: TextureNodeId,
}

impl PassNode<'_> for GaussianPickReadbackPassNode {
    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        ctx.resolve_owned_shared_state(self.sample)
            .encode(ctx, encoder, self.pick_color);
    }
}

struct GaussianRenderPassNode<'a> {
    resources: &'a mut GaussianRenderResources,
    pipeline: Option<RenderPipelineId>,
    depth_format: wgpu::TextureFormat,
    msaa_samples: u32,
    worksets: &'a mut [GaussianViewWorksetRenderState],
    color_target: TextureNodeId,
    resolve_target: Option<TextureNodeId>,
    depth_target: TextureNodeId,
}

impl<'a> PassNode<'a> for GaussianRenderPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.pipeline = Some(self.resources.ensure_pipeline(
            ctx,
            self.depth_format,
            self.msaa_samples,
        ));
        let layout = self.resources.layout().clone();
        for workset in self.worksets.iter_mut() {
            workset.render_bg = Some(
                ctx.build_bind_group(&layout, Some("GS Render BG"))
                    .bind_buffer(0, workset.buffers.splat_buf)
                    .bind_buffer(1, workset.buffers.sort_indices_a_buf)
                    .build(),
            );
        }
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let render_pipeline = ctx.pipeline_cache.get_render_pipeline(
            self.pipeline
                .expect("GS render pipeline missing after prepare"),
        );

        let color_attachment = ctx
            .get_color_attachment(
                self.color_target,
                RenderTargetOps::Clear(wgpu::Color::TRANSPARENT),
                self.resolve_target,
            )
            .expect("GS color target missing");
        let depth_attachment = ctx.get_depth_stencil_attachment(self.depth_target, 0.0);

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("GS Render"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: depth_attachment,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        rpass.set_pipeline(render_pipeline);

        for workset in self.worksets.iter() {
            rpass.set_bind_group(
                0,
                ctx.resolve_prepared_bind_group(workset.render_bg.expect("GS render BG missing")),
                &[],
            );
            rpass.draw_indirect(ctx.get_buffer(workset.buffers.draw_indirect_buf), 0);
        }
    }
}

struct GaussianCompositePassNode<'a> {
    resources: &'a mut GaussianCompositeResources,
    pipeline: Option<RenderPipelineId>,
    color_format: wgpu::TextureFormat,
    msaa_samples: u32,
    settings: GpuCompositeSettings,
    relighting_settings: Option<GpuRelightingCompositeSettings>,
    accumulation_tex: TextureNodeId,
    relighting_tex: Option<TextureNodeId>,
    composite_settings_buf: BufferNodeId,
    color_target: TextureNodeId,
    composite_bg: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for GaussianCompositePassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        let relighting = self.relighting_tex.is_some();
        debug_assert_eq!(relighting, self.relighting_settings.is_some());
        self.pipeline = Some(self.resources.ensure_pipeline(
            ctx,
            self.color_format,
            self.msaa_samples,
            relighting,
        ));
        let settings_bytes = self
            .relighting_settings
            .as_ref()
            .map_or_else(|| bytemuck::bytes_of(&self.settings), bytemuck::bytes_of);
        ctx.queue_writes.write_buffer(
            ctx.views.get_buffer(self.composite_settings_buf),
            0,
            settings_bytes,
        );
        let layout = self.resources.layout(relighting).clone();
        let bind_group = ctx
            .build_bind_group(&layout, Some("GS Composite BG"))
            .bind_texture(0, self.accumulation_tex)
            .bind_common_sampler(1, CommonSampler::NearestClamp)
            .bind_buffer(2, self.composite_settings_buf);
        let bind_group = if let Some(relighting_tex) = self.relighting_tex {
            bind_group
                .bind_texture(3, relighting_tex)
                .bind_common_sampler(4, CommonSampler::LinearClamp)
        } else {
            bind_group
        };
        self.composite_bg = Some(bind_group.build());
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let composite_pipeline = ctx.pipeline_cache.get_render_pipeline(
            self.pipeline
                .expect("GS composite pipeline missing after prepare"),
        );
        let color_attachment = ctx
            .get_color_attachment(self.color_target, RenderTargetOps::Load, None)
            .expect("GS composite color target missing");

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("GS Composite"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        rpass.set_pipeline(composite_pipeline);
        rpass.set_bind_group(
            0,
            ctx.resolve_prepared_bind_group(self.composite_bg.expect("GS composite BG missing")),
            &[],
        );
        rpass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HDR_TEXTURE_FORMAT;
    use crate::graph::core::graph::FrameConfig;
    use crate::graph::core::{FrameArena, GraphStorage, RenderGraph};
    use crate::settings::{RendererInitConfig, RendererSettings};
    use crate::test_support::SharedTestContext;
    use myth_gaussian::stream::{
        GaussianRegion, GaussianRepresentation, GaussianSharedTable, GaussianSharedTableId,
        GaussianSpatialIndex, GaussianSpatialNode, GaussianSpatialNodeId,
        GaussianStreamAppearanceEncoding, GaussianStreamPage, GaussianStreamPageId,
        GaussianStreamProfile, GaussianStreamResource, GaussianStreamResourceId,
        GaussianStreamSpan, GaussianStreamSpanId,
    };

    #[test]
    fn codebook_q16_storage_buffer_limits_are_checked_before_gpu_creation() {
        let limits = wgpu::Limits {
            max_buffer_size: 128,
            max_storage_buffer_binding_size: 96,
            ..wgpu::Limits::default()
        };
        assert_eq!(
            validate_gaussian_storage_buffer_limit(
                &limits,
                GaussianGpuSourceBufferKind::Points,
                96,
            ),
            Ok(())
        );
        assert_eq!(
            validate_gaussian_storage_buffer_limit(
                &limits,
                GaussianGpuSourceBufferKind::Tables,
                97,
            ),
            Err(
                GaussianGpuPageCreationError::ExceedsMaxStorageBufferBindingSize {
                    buffer: GaussianGpuSourceBufferKind::Tables,
                    required_bytes: 97,
                    max_storage_buffer_binding_size: 96,
                }
            )
        );

        let limits = wgpu::Limits {
            max_buffer_size: 80,
            max_storage_buffer_binding_size: 96,
            ..wgpu::Limits::default()
        };
        assert_eq!(
            validate_gaussian_storage_buffer_limit(
                &limits,
                GaussianGpuSourceBufferKind::Points,
                81,
            ),
            Err(GaussianGpuPageCreationError::ExceedsMaxBufferSize {
                buffer: GaussianGpuSourceBufferKind::Points,
                required_bytes: 81,
                max_buffer_size: 80,
            })
        );
    }

    fn test_storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn test_buffer(
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    async fn request_test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
        {
            Ok(adapter) => adapter,
            Err(error) => {
                eprintln!("skipping Gaussian sort GPU test: no adapter available ({error})");
                return None;
            }
        };
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("GS Sort Test Device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|error| {
                eprintln!("skipping Gaussian sort GPU test: device request failed ({error})");
            })
            .ok()
    }

    fn mgs_visibility_test_stream(
        fine_bounds: GaussianStreamBounds,
        coarse_bounds: GaussianStreamBounds,
        region_bounds: GaussianStreamBounds,
    ) -> GaussianStream {
        mgs_visibility_test_stream_with_errors(
            fine_bounds,
            coarse_bounds,
            region_bounds,
            Some(0.0),
            Some(1.0),
        )
    }

    fn mgs_visibility_test_stream_with_errors(
        fine_bounds: GaussianStreamBounds,
        coarse_bounds: GaussianStreamBounds,
        region_bounds: GaussianStreamBounds,
        fine_error: Option<f32>,
        coarse_error: Option<f32>,
    ) -> GaussianStream {
        let digest = |byte| std::iter::repeat_n(byte, 64).collect::<String>();
        let profile = GaussianStreamProfile::new(
            0,
            [1, 2, 3],
            false,
            0.0,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let resources = vec![
            GaussianStreamResource::new("fine.geometry", 96, digest('a')).unwrap(),
            GaussianStreamResource::new("fine.sh", 32, digest('b')).unwrap(),
            GaussianStreamResource::new("coarse.geometry", 48, digest('c')).unwrap(),
            GaussianStreamResource::new("coarse.sh", 16, digest('d')).unwrap(),
        ];
        let shared_tables = vec![
            GaussianSharedTable::myth_sh_f16_v1(4, GaussianStreamResourceId::new(1)),
            GaussianSharedTable::myth_sh_f16_v1(2, GaussianStreamResourceId::new(3)),
        ];
        let pages = vec![
            GaussianStreamPage::myth_packed_v1_direct(
                4,
                GaussianStreamResourceId::new(0),
                GaussianSharedTableId::new(0),
                0,
            ),
            GaussianStreamPage::myth_packed_v1_direct(
                2,
                GaussianStreamResourceId::new(2),
                GaussianSharedTableId::new(1),
                0,
            ),
        ];
        let spans = vec![
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 4),
            GaussianStreamSpan::new(GaussianStreamPageId::new(1), 0, 2),
        ];
        let representations = vec![
            GaussianRepresentation::new(
                0,
                fine_error,
                fine_bounds,
                4,
                vec![GaussianStreamSpanId::new(0)],
            ),
            GaussianRepresentation::new(
                1,
                coarse_error,
                coarse_bounds,
                2,
                vec![GaussianStreamSpanId::new(1)],
            ),
        ];
        let regions = vec![GaussianRegion::adaptive(
            region_bounds,
            vec![
                GaussianRepresentationId::new(0),
                GaussianRepresentationId::new(1),
            ],
        )];
        GaussianStream::new(
            profile,
            region_bounds,
            resources,
            shared_tables,
            pages,
            spans,
            representations,
            regions,
            GaussianSpatialIndex::new(
                GaussianSpatialNodeId::new(0),
                vec![GaussianSpatialNode::new(
                    region_bounds,
                    vec![GaussianRegionId::new(0)],
                    Vec::new(),
                )],
            ),
        )
        .unwrap()
    }

    fn mgs_three_level_visibility_test_stream(
        fine_bounds: GaussianStreamBounds,
        intermediate_bounds: GaussianStreamBounds,
        coarse_bounds: GaussianStreamBounds,
        region_bounds: GaussianStreamBounds,
    ) -> GaussianStream {
        let digest = |byte| std::iter::repeat_n(byte, 64).collect::<String>();
        let profile = GaussianStreamProfile::new(
            0,
            [1, 2, 3],
            false,
            0.0,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let resources = vec![
            GaussianStreamResource::new("fine.geometry", 96, digest('a')).unwrap(),
            GaussianStreamResource::new("fine.sh", 32, digest('b')).unwrap(),
            GaussianStreamResource::new("intermediate.geometry", 48, digest('c')).unwrap(),
            GaussianStreamResource::new("intermediate.sh", 16, digest('d')).unwrap(),
            GaussianStreamResource::new("coarse.geometry", 24, digest('e')).unwrap(),
            GaussianStreamResource::new("coarse.sh", 8, digest('f')).unwrap(),
        ];
        let shared_tables = vec![
            GaussianSharedTable::myth_sh_f16_v1(4, GaussianStreamResourceId::new(1)),
            GaussianSharedTable::myth_sh_f16_v1(2, GaussianStreamResourceId::new(3)),
            GaussianSharedTable::myth_sh_f16_v1(1, GaussianStreamResourceId::new(5)),
        ];
        let pages = vec![
            GaussianStreamPage::myth_packed_v1_direct(
                4,
                GaussianStreamResourceId::new(0),
                GaussianSharedTableId::new(0),
                0,
            ),
            GaussianStreamPage::myth_packed_v1_direct(
                2,
                GaussianStreamResourceId::new(2),
                GaussianSharedTableId::new(1),
                0,
            ),
            GaussianStreamPage::myth_packed_v1_direct(
                1,
                GaussianStreamResourceId::new(4),
                GaussianSharedTableId::new(2),
                0,
            ),
        ];
        let spans = vec![
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 4),
            GaussianStreamSpan::new(GaussianStreamPageId::new(1), 0, 2),
            GaussianStreamSpan::new(GaussianStreamPageId::new(2), 0, 1),
        ];
        let representations = vec![
            GaussianRepresentation::new(
                0,
                Some(0.0),
                fine_bounds,
                4,
                vec![GaussianStreamSpanId::new(0)],
            ),
            GaussianRepresentation::new(
                1,
                Some(1.0),
                intermediate_bounds,
                2,
                vec![GaussianStreamSpanId::new(1)],
            ),
            GaussianRepresentation::new(
                2,
                Some(2.0),
                coarse_bounds,
                1,
                vec![GaussianStreamSpanId::new(2)],
            ),
        ];
        let regions = vec![GaussianRegion::adaptive(
            region_bounds,
            vec![
                GaussianRepresentationId::new(0),
                GaussianRepresentationId::new(1),
                GaussianRepresentationId::new(2),
            ],
        )];
        GaussianStream::new(
            profile,
            region_bounds,
            resources,
            shared_tables,
            pages,
            spans,
            representations,
            regions,
            GaussianSpatialIndex::new(
                GaussianSpatialNodeId::new(0),
                vec![GaussianSpatialNode::new(
                    region_bounds,
                    vec![GaussianRegionId::new(0)],
                    Vec::new(),
                )],
            ),
        )
        .unwrap()
    }

    fn mgs_always_resident_visibility_test_stream(
        representation_bounds: GaussianStreamBounds,
        region_bounds: GaussianStreamBounds,
    ) -> GaussianStream {
        let digest = |byte| std::iter::repeat_n(byte, 64).collect::<String>();
        let profile = GaussianStreamProfile::new(
            0,
            [1, 2, 3],
            false,
            0.0,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let resources = vec![
            GaussianStreamResource::new("resident.geometry", 96, digest('a')).unwrap(),
            GaussianStreamResource::new("resident.sh", 32, digest('b')).unwrap(),
        ];
        let shared_tables = vec![GaussianSharedTable::myth_sh_f16_v1(
            4,
            GaussianStreamResourceId::new(1),
        )];
        let pages = vec![GaussianStreamPage::myth_packed_v1_direct(
            4,
            GaussianStreamResourceId::new(0),
            GaussianSharedTableId::new(0),
            0,
        )];
        let spans = vec![GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 4)];
        let representations = vec![GaussianRepresentation::new(
            0,
            Some(0.0),
            representation_bounds,
            4,
            vec![GaussianStreamSpanId::new(0)],
        )];
        let regions = vec![GaussianRegion::always_resident(
            region_bounds,
            GaussianRepresentationId::new(0),
        )];
        GaussianStream::new(
            profile,
            region_bounds,
            resources,
            shared_tables,
            pages,
            spans,
            representations,
            regions,
            GaussianSpatialIndex::empty(),
        )
        .unwrap()
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct MgsCommitTestFixture {
        _assets: AssetServer,
        handle: GaussianAssetHandle,
        source_identity: u64,
        fine: MythGaussianStreamRepresentationDemand,
        coarse: MythGaussianStreamRepresentationDemand,
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct MgsTestAssetRuntimeEntry {
        assets: AssetServer,
        path: String,
        outcome: Arc<std::sync::OnceLock<Result<GaussianAssetHandle, String>>>,
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl std::fmt::Debug for MgsTestAssetRuntimeEntry {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter
                .debug_struct("MgsTestAssetRuntimeEntry")
                .field("path", &self.path)
                .finish_non_exhaustive()
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl myth_assets::AssetSource for MgsTestAssetRuntimeEntry {
        fn uri(&self) -> std::borrow::Cow<'_, str> {
            self.outcome.get_or_init(|| {
                pollster::block_on(
                    self.assets
                        .load_myth_gaussian_stream_async(self.path.clone()),
                )
                .map_err(|error| error.to_string())
            });
            std::borrow::Cow::Borrowed("__mgs_test_runtime_entry__.ply")
        }

        fn filename(&self) -> Option<std::borrow::Cow<'_, str>> {
            Some(std::borrow::Cow::Borrowed("__mgs_test_runtime_entry__.ply"))
        }

        fn is_http(&self) -> bool {
            false
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn mgs_commit_test_fixture() -> MgsCommitTestFixture {
        let assets = AssetServer::new();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/mgs-1.0-fc/scene.mgs");
        let outcome = Arc::new(std::sync::OnceLock::new());
        // The MGS loader uses Tokio file I/O, while myth_render intentionally
        // has only pollster as a dev dependency. Enter myth_assets' native
        // asset runtime through its blocking PLY wrapper; the source URI hook
        // then polls the MGS load with a valid Tokio reactor. The deliberately
        // missing PLY is only a runtime-entry sentinel and its result is ignored.
        let _ = myth_assets::load_gaussian_ply_from_source(MgsTestAssetRuntimeEntry {
            assets: assets.clone(),
            path: path.to_string_lossy().into_owned(),
            outcome: Arc::clone(&outcome),
        });
        let handle = *outcome
            .get()
            .expect("MGS fixture runtime entry must execute")
            .as_ref()
            .unwrap_or_else(|error| panic!("MGS commit fixture must load: {error}"));
        let source_identity = assets
            .myth_gaussian_stream_snapshot(handle)
            .expect("MGS commit fixture must publish a snapshot")
            .source_identity();
        let fine = assets
            .request_myth_gaussian_stream_representation(handle, GaussianRepresentationId::new(1))
            .expect("MGS fine Representation demand must be accepted");
        let coarse = assets
            .request_myth_gaussian_stream_representation(handle, GaussianRepresentationId::new(2))
            .expect("MGS coarse Representation demand must be accepted");
        assert_ne!(fine.token(), coarse.token());
        MgsCommitTestFixture {
            _assets: assets,
            handle,
            source_identity,
            fine,
            coarse,
        }
    }

    fn mgs_test_hysteresis_identity() -> MythStreamHysteresisIdentity {
        MythStreamHysteresisIdentity::new(
            GaussianLodConstraint::Adaptive,
            GaussianLodPolicy::default(),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn mgs_commit_test_key(
        fixture: &MgsCommitTestFixture,
        camera_id: u128,
        node_id: u64,
    ) -> MythStreamedGaussianInstanceKey {
        MythStreamedGaussianInstanceKey {
            scene_id: 7,
            camera_id,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(node_id)),
            handle: fixture.handle,
            source_identity: fixture.source_identity,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn mgs_test_logical_representation(
        generation: u64,
        representation: GaussianRepresentationId,
        demand: &MythGaussianStreamRepresentationDemand,
    ) -> MythStreamedLogicalRepresentation {
        MythStreamedLogicalRepresentation {
            generation,
            representation,
            demand: demand.clone(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn mgs_test_target_commit(
        key: MythStreamedGaussianInstanceKey,
        incarnation: u64,
        region: u32,
        generation: u64,
        demand: &MythGaussianStreamRepresentationDemand,
    ) -> MgsTargetCommit {
        MgsTargetCommit {
            key,
            incarnation,
            region: GaussianRegionId::new(region),
            generation,
            token: demand.token(),
            // These tests isolate the logical CAS. Complete residency is
            // independently enforced whenever the production commit carries
            // a non-empty target closure.
            page_keys: Arc::default(),
        }
    }

    #[test]
    fn abandoned_pick_samples_do_not_exhaust_the_bounded_ring() {
        pollster::block_on(async {
            let Some((device, _queue)) = request_test_device().await else {
                return;
            };
            let picker = GaussianVisualPicker::default();
            let viewport = UVec2::new(8, 8);
            let request = picker
                .request(
                    &device,
                    UVec2::new(3, 4),
                    viewport,
                    VisualPickOptions::default(),
                )
                .expect("valid visual-pick request");
            let mut camera = myth_scene::camera::Camera::new_perspective(45.0, 1.0, 0.1);
            camera.update_view_projection(&glam::Affine3A::IDENTITY);
            let camera = camera.extract_render_camera();
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();

            for _ in 0..(GS_PICK_READBACK_SLOTS * 2) {
                let sample = picker
                    .begin_sample(1, &camera, viewport)
                    .expect("an abandoned graph must requeue its visual-pick sample");
                let composer_owner = sample.clone();
                {
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    let _sample_id = graph.stage_owned_shared_state(sample);
                }

                {
                    let state = picker.state.lock();
                    assert_eq!(state.available.len(), GS_PICK_READBACK_SLOTS - 1);
                    assert!(matches!(
                        state.requests.get(&request),
                        Some(GaussianPickLifecycle::InFlight)
                    ));
                }

                drop(composer_owner);
                let state = picker.state.lock();
                assert_eq!(state.available.len(), GS_PICK_READBACK_SLOTS);
                assert!(matches!(
                    state.requests.get(&request),
                    Some(GaussianPickLifecycle::Queued)
                ));
                assert_eq!(picker.pending_count.load(Ordering::Acquire), 1);
            }
        });
    }

    #[cfg(feature = "rdg_bench_support")]
    #[test]
    fn abandoned_visible_readback_samples_do_not_exhaust_the_bounded_ring() {
        pollster::block_on(async {
            let Some((device, _queue)) = request_test_device().await else {
                return;
            };
            let recorder = GaussianVisibleReadbackRecorder::new(&device);
            let stats = GaussianWorksetStats {
                submitted_frame: 0,
                workset_count: 1,
                ..GaussianWorksetStats::default()
            };

            for _ in 0..(GAUSSIAN_VISIBLE_READBACK_SLOTS * 2) {
                let sample = recorder
                    .begin_sample(1, stats)
                    .expect("an abandoned graph must return its visible-readback slot");
                let composer_owner = sample.clone();
                let mut storage = GraphStorage::new();
                let arena = FrameArena::new();
                {
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    let _graph_owner = graph.stage_owned_shared_state(sample);
                    assert_eq!(
                        recorder.state.lock().available.len(),
                        GAUSSIAN_VISIBLE_READBACK_SLOTS - 1
                    );
                }
                assert_eq!(
                    recorder.state.lock().available.len(),
                    GAUSSIAN_VISIBLE_READBACK_SLOTS - 1,
                    "the composer's post-submit owner still holds the slot"
                );
                drop(composer_owner);
                assert_eq!(
                    recorder.state.lock().available.len(),
                    GAUSSIAN_VISIBLE_READBACK_SLOTS
                );
            }

            assert_eq!(recorder.diagnostics().dropped_samples, 0);
        });
    }

    #[test]
    fn sort_layout_handles_empty_and_workgroup_boundaries() {
        let empty = SortBufferLayout::for_key_count(0);
        assert_eq!(empty.key_capacity, 1);
        assert_eq!(empty.max_workgroups, 1);
        assert_eq!(empty.histogram_words, SORT_RADIX_SIZE);
        assert_eq!(empty.internal_buffer_words, SORT_RADIX_SIZE + 1);
        assert_eq!(empty.scan_level_count, 1);
        assert_eq!(empty.scan_workgroups[0], 1);

        let exact = SortBufferLayout::for_key_count(SORT_KEYS_PER_WG);
        assert_eq!(exact.key_capacity, SORT_KEYS_PER_WG);
        assert_eq!(exact.max_workgroups, 1);

        let overflow = SortBufferLayout::for_key_count(SORT_KEYS_PER_WG + 1);
        assert_eq!(overflow.max_workgroups, 2);
        assert_eq!(overflow.histogram_words, SORT_RADIX_SIZE * 2);
        assert_eq!(overflow.scan_workgroups[0], 1);
    }

    #[test]
    fn sort_layout_builds_hierarchical_scan_scratch() {
        let layout = SortBufferLayout::for_key_count(310_920);
        assert_eq!(layout.key_capacity, 310_920);
        assert_eq!(layout.max_workgroups, 152);
        assert_eq!(layout.histogram_words, 2_432);
        assert_eq!(layout.scan_level_count, 2);
        assert_eq!(&layout.scan_workgroups[..2], &[5, 1]);
        assert_eq!(layout.internal_buffer_words, 2_438);

        let three_levels = SortBufferLayout::for_key_count((16_384 + 1) * SORT_KEYS_PER_WG);
        assert_eq!(three_levels.scan_level_count, 3);
        assert_eq!(&three_levels.scan_workgroups[..3], &[513, 2, 1]);
    }

    #[test]
    fn even_radix_pass_count_leaves_payload_in_front_buffer() {
        assert_eq!(SORT_PASSES, 8);
        assert_eq!(SORT_PASSES % 2, 0);
    }

    #[test]
    fn portable_shaders_do_not_use_pipeline_overrides() {
        let sort_shader =
            include_str!("../../pipeline/shaders/entry/utility/3dgs/gs_radix_sort.wgsl");
        let preprocess_shader =
            include_str!("../../pipeline/shaders/entry/utility/3dgs/gaussian_preprocess.wgsl");
        for (name, source) in [
            ("portable sort", sort_shader),
            ("Gaussian preprocess", preprocess_shader),
        ] {
            assert!(
                !source
                    .lines()
                    .any(|line| line.trim_start().starts_with("override ")),
                "{name} must not depend on WebGPU pipeline override constants"
            );
        }
    }

    #[test]
    fn gaussian_preprocess_keeps_sh4_out_of_the_sh0_through_sh3_shader() {
        let base_shader =
            include_str!("../../pipeline/shaders/entry/utility/3dgs/gaussian_preprocess.wgsl");
        assert!(!base_shader.contains("const SH_C4 = array<f32, 9>"));
        assert!(!base_shader.contains("if sh_degree > 3u"));
        assert!(base_shader.contains("{{ sh4_constants }}"));
        assert!(base_shader.contains("{{ sh4_evaluation }}"));
        assert!(GAUSSIAN_SH4_CONSTANTS_WGSL.contains("const SH_C4 = array<f32, 9>"));
        assert!(!GAUSSIAN_SH4_EVALUATION_WGSL.contains("if sh_degree > 3u"));
        for coefficient in 16..=24 {
            let lookup = format!("sh_coef(address, {coefficient}u)");
            assert_eq!(
                GAUSSIAN_SH4_EVALUATION_WGSL.matches(&lookup).count(),
                1,
                "degree-four coefficient {coefficient} must be evaluated exactly once"
            );
        }
    }

    #[test]
    fn gaussian_preprocess_demand_keeps_sh4_out_of_unused_legacy_variants() {
        let mut radial = [false; 2];
        let mut grid = [false; 2];
        let mut degree_four = [false; 3];

        record_gaussian_preprocess_pipeline_demand(
            4,
            GaussianSourceKind::MythPackedV1,
            GaussianPresentationKind::RadialReveal,
            &mut radial,
            &mut grid,
            &mut degree_four,
        );
        assert_eq!(radial, [false; 2]);
        assert_eq!(grid, [false; 2]);
        assert_eq!(degree_four, [false, true, false]);

        record_gaussian_preprocess_pipeline_demand(
            4,
            GaussianSourceKind::MythPackedV1,
            GaussianPresentationKind::GridReveal,
            &mut radial,
            &mut grid,
            &mut degree_four,
        );
        assert_eq!(radial, [false; 2]);
        assert_eq!(grid, [false; 2]);
        assert_eq!(degree_four, [false, true, true]);

        record_gaussian_preprocess_pipeline_demand(
            3,
            GaussianSourceKind::CodebookQ16,
            GaussianPresentationKind::RadialReveal,
            &mut radial,
            &mut grid,
            &mut degree_four,
        );
        assert_eq!(radial, [false, true]);
        assert_eq!(grid, [false; 2]);
        assert_eq!(degree_four, [false, true, true]);
    }

    #[test]
    fn portable_gpu_sort_matches_stable_cpu_reference() {
        pollster::block_on(async {
            // More than 32 sort workgroups forces a two-level prefix scan.
            // Repeated buckets are deliberately separated in the input to
            // verify that the scatter remains stable.
            let key_count = 70_001usize;
            let buffer_capacity = 75_003usize;
            let keys: Vec<u32> = (0..key_count)
                .map(|index| {
                    let bucket = u32::try_from(index % 4_096).unwrap();
                    bucket.wrapping_mul(0x9e37_79b9).rotate_left(bucket & 31)
                })
                .collect();
            let payloads: Vec<u32> = (0..u32::try_from(key_count).unwrap()).collect();
            let mut expected = payloads.clone();
            expected.sort_by_key(|&index| keys[index as usize]);

            let layout = SortBufferLayout::for_key_count(buffer_capacity);
            assert_eq!(layout.scan_level_count, 2);

            let Some((device, queue)) = request_test_device().await else {
                return;
            };
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("GS Sort Test Layout"),
                    entries: &[
                        test_storage_entry(0, true),
                        test_storage_entry(1, false),
                        test_storage_entry(2, true),
                        test_storage_entry(3, false),
                        test_storage_entry(4, true),
                        test_storage_entry(5, false),
                    ],
                });
            let mut shader_manager = ShaderManager::new();
            let mut pipeline_cache = PipelineCache::new();
            let pipelines = create_sort_pipelines(
                &device,
                &mut shader_manager,
                &mut pipeline_cache,
                &bind_group_layout,
            );

            let infos = GpuSortInfos {
                keys_size: u32::try_from(key_count).unwrap(),
                max_workgroups: u32::try_from(layout.max_workgroups).unwrap(),
                scan_levels: u32::try_from(layout.scan_level_count).unwrap(),
                dispatch_x: u32::try_from(key_count.div_ceil(SORT_KEYS_PER_WG)).unwrap(),
                dispatch_y: 1,
                dispatch_z: 1,
            };
            let infos_buffer = test_buffer(
                &device,
                "GS Sort Test Infos",
                std::mem::size_of::<GpuSortInfos>() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let internal_buffer = test_buffer(
                &device,
                "GS Sort Test Scratch",
                (layout.internal_buffer_words * std::mem::size_of::<u32>()) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let data_size = (buffer_capacity * std::mem::size_of::<u32>()) as u64;
            let active_data_size = (key_count * std::mem::size_of::<u32>()) as u64;
            let keys_a = test_buffer(
                &device,
                "GS Sort Test Keys A",
                data_size,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let keys_b = test_buffer(
                &device,
                "GS Sort Test Keys B",
                data_size,
                wgpu::BufferUsages::STORAGE,
            );
            let payload_a = test_buffer(
                &device,
                "GS Sort Test Payload A",
                data_size,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            );
            let payload_b = test_buffer(
                &device,
                "GS Sort Test Payload B",
                data_size,
                wgpu::BufferUsages::STORAGE,
            );
            let readback = test_buffer(
                &device,
                "GS Sort Test Readback",
                active_data_size,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );

            queue.write_buffer(&infos_buffer, 0, bytemuck::bytes_of(&infos));
            queue.write_buffer(&keys_a, 0, bytemuck::cast_slice(&keys));
            queue.write_buffer(&payload_a, 0, bytemuck::cast_slice(&payloads));

            let bind_group_a_to_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("GS Sort Test Bind Group A to B"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: infos_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: internal_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: keys_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: keys_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: payload_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: payload_b.as_entire_binding(),
                    },
                ],
            });
            let bind_group_b_to_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("GS Sort Test Bind Group B to A"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: infos_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: internal_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: keys_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: keys_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: payload_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: payload_a.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GS Sort Test Encoder"),
            });
            let histogram_bytes = (layout.histogram_words * std::mem::size_of::<u32>()) as u64;
            let sort_workgroups = u32::try_from(key_count.div_ceil(SORT_KEYS_PER_WG)).unwrap();

            for (pass_index, radix_pass) in pipelines.radix_passes.iter().enumerate() {
                let bind_group = if pass_index % 2 == 0 {
                    &bind_group_a_to_b
                } else {
                    &bind_group_b_to_a
                };
                encoder.clear_buffer(&internal_buffer, 0, Some(histogram_bytes));
                {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(pipeline_cache.get_compute_pipeline(radix_pass.histogram));
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(sort_workgroups, 1, 1);
                }
                for level in 0..layout.scan_level_count {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(
                        pipeline_cache.get_compute_pipeline(pipelines.prefix_scan[level]),
                    );
                    pass.set_bind_group(0, &bind_group_a_to_b, &[]);
                    pass.dispatch_workgroups(layout.scan_workgroups[level], 1, 1);
                }
                for level in (0..layout.scan_level_count.saturating_sub(1)).rev() {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(
                        pipeline_cache.get_compute_pipeline(pipelines.prefix_add[level]),
                    );
                    pass.set_bind_group(0, &bind_group_a_to_b, &[]);
                    pass.dispatch_workgroups(layout.scan_workgroups[level], 1, 1);
                }
                {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(pipeline_cache.get_compute_pipeline(radix_pass.scatter));
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(sort_workgroups, 1, 1);
                }
            }
            encoder.copy_buffer_to_buffer(&payload_a, 0, &readback, 0, active_data_size);
            queue.submit([encoder.finish()]);

            let slice = readback.slice(..);
            let (sender, receiver) = std::sync::mpsc::sync_channel(1);
            slice.map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("Gaussian sort GPU poll failed");
            receiver
                .recv()
                .expect("Gaussian sort readback callback dropped")
                .expect("Gaussian sort readback mapping failed");

            let mapped = slice.get_mapped_range();
            let actual: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
            drop(mapped);
            readback.unmap();

            if let Some((position, (&actual_index, &expected_index))) = actual
                .iter()
                .zip(&expected)
                .enumerate()
                .find(|(_, (actual_index, expected_index))| actual_index != expected_index)
            {
                panic!(
                    "portable GPU sort mismatch at {position}: actual index {actual_index}, expected {expected_index}, actual key {}, expected key {}",
                    keys[actual_index as usize], keys[expected_index as usize]
                );
            }
        });
    }

    struct TestRootNode;

    impl PassNode<'_> for TestRootNode {
        fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}
    }

    #[test]
    fn gaussian_composite_shader_variants_compile() {
        let gpu = pollster::block_on(SharedTestContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let mut shaders = crate::pipeline::ShaderManager::new();
        let source = ShaderSource::File("entry/utility/3dgs/gs_composite");

        shaders.get_or_compile(&gpu.device, source, &ShaderCompilationOptions::default());
        let mut relighting = ShaderCompilationOptions::default();
        relighting.defines.set("GS_RELIGHTING", "1");
        shaders.get_or_compile(&gpu.device, source, &relighting);
    }

    #[test]
    fn gaussian_preprocess_sh0_through_sh3_and_dedicated_sh4_variants_compile() {
        let gpu = pollster::block_on(SharedTestContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let mut shaders = crate::pipeline::ShaderManager::new();
        let source = ShaderSource::File("entry/utility/3dgs/gaussian_preprocess");
        let binding_code = r"
            struct TestRenderState {
                view_matrix: mat4x4<f32>,
                projection_matrix: mat4x4<f32>,
                camera_position: vec3<f32>,
                _pad0: f32,
                focal: vec2<f32>,
                viewport: vec2<f32>,
            };
            @group(0) @binding(0)
            var<uniform> u_render_state: TestRenderState;
        ";

        for presentation_kind in GaussianPresentationKind::ALL {
            for source_kind in GaussianSourceKind::ALL {
                let mut options = ShaderCompilationOptions::default();
                options.add_define("GS_SORT_KEYS_PER_WG", &SORT_KEYS_PER_WG.to_string());
                options.add_define("GS_SOURCE_ENCODING", &(source_kind as u32).to_string());
                options.add_define(
                    "GS_PRESENTATION_MODE",
                    &(presentation_kind as u32).to_string(),
                );
                options.inject_code("binding_code", binding_code);
                options.inject_code("scene_lighting_structs", "");
                options.inject_code("sh4_constants", "");
                options.inject_code("sh4_evaluation", "");
                shaders.get_or_compile(&gpu.device, source, &options);
            }
        }

        for presentation_kind in GaussianPresentationKind::ALL {
            let mut options = ShaderCompilationOptions::default();
            options.add_define("GS_SORT_KEYS_PER_WG", &SORT_KEYS_PER_WG.to_string());
            options.add_define(
                "GS_SOURCE_ENCODING",
                &(GaussianSourceKind::MythPackedV1 as u32).to_string(),
            );
            options.add_define(
                "GS_PRESENTATION_MODE",
                &(presentation_kind as u32).to_string(),
            );
            options.inject_code("binding_code", binding_code);
            options.inject_code("scene_lighting_structs", "");
            options.inject_code("sh4_constants", GAUSSIAN_SH4_CONSTANTS_WGSL);
            options.inject_code("sh4_evaluation", GAUSSIAN_SH4_EVALUATION_WGSL);
            shaders.get_or_compile(&gpu.device, source, &options);
        }

    }

    fn tiny_cloud() -> GaussianAsset {
        let splat = GaussianPackedV1Splat::try_from_components(
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [1.0; 3],
            1.0,
        )
        .unwrap();
        let table = Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let page = GaussianPage::new(
            GaussianPageId::new(0),
            0,
            Vec3::splat(-0.5),
            Vec3::splat(0.5),
            0,
            GaussianPageEncoding::MythPackedV1(
                GaussianPackedV1Page::new(vec![splat], table, None).unwrap(),
            ),
        )
        .unwrap();
        GaussianAsset::new(
            vec![page],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings {
                appearance_encoding: GaussianAppearanceEncoding::Linear,
                ..Default::default()
            },
        )
        .unwrap()
    }

    fn frame_config() -> FrameConfig {
        FrameConfig {
            width: 320,
            height: 180,
            depth_format: wgpu::TextureFormat::Depth32Float,
            msaa_samples: 1,
            surface_format: wgpu::TextureFormat::Bgra8UnormSrgb,
            hdr_format: HDR_TEXTURE_FORMAT,
        }
    }

    #[test]
    fn radial_reveal_is_converted_from_canonical_render_local_to_source_basis() {
        let mut reveal =
            myth_scene::GaussianRadialReveal::new(Vec3::new(1.0, 2.0, 3.0), 10.0).unwrap();
        reveal.set_progress(0.5).unwrap();
        reveal.set_lift_height(0.4).unwrap();
        reveal.set_oscillation(0.1).unwrap();
        let source_to_render_local =
            Mat4::from(GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL.to_affine());
        let presentation = gaussian_presentation_plan(
            GaussianPresentation::new(GaussianReveal::Radial(reveal)),
            source_to_render_local,
        );
        let GaussianPresentationPlan::RadialReveal(plan) = presentation else {
            panic!("expected radial reveal plan");
        };

        assert_eq!(plan.center_source, Vec3::new(1.0, -2.0, -3.0));
        assert_eq!(plan.up_source, -Vec3::Y);
        assert_eq!(plan.dot_radius.to_bits(), 5.0_f32.to_bits());
        assert_eq!(plan.restore_radius.to_bits(), 0.0_f32.to_bits());
        assert_eq!(plan.dot_parameter.to_bits(), reveal.dot_scale().to_bits());
        assert_eq!(
            plan.dot_keep_fraction.to_bits(),
            myth_scene::GaussianRadialReveal::DEFAULT_DOT_KEEP_FRACTION.to_bits()
        );
        assert_eq!(plan.effect_phase.to_bits(), reveal.progress().to_bits());
        assert_eq!(plan.flags, 0);
        #[cfg(feature = "3dgs-sog")]
        assert_eq!(
            gaussian_streaming_presentation_bounds(presentation, source_to_render_local),
            GaussianStreamingPresentationBounds::WorldExpansion(Vec3::new(0.0, 0.5, 0.0))
        );
    }

    #[test]
    fn delayed_dual_wave_is_packed_as_uniform_flags_and_two_independent_fronts() {
        let mut reveal =
            myth_scene::GaussianRadialReveal::delayed_dual_wave(Vec3::ZERO, 25.0).unwrap();
        reveal.set_progress(0.5).unwrap();
        reveal.set_visual_band_width(2.0).unwrap();
        reveal.set_shape_band_width(3.0).unwrap();
        reveal.set_dot_keep_fraction(0.35).unwrap();
        let presentation = gaussian_presentation_plan(
            GaussianPresentation::new(GaussianReveal::Radial(reveal)),
            Mat4::IDENTITY,
        );
        let GaussianPresentationPlan::RadialReveal(plan) = presentation else {
            panic!("active delayed dual wave must retain the radial plan");
        };

        assert_eq!(plan.dot_radius.to_bits(), 20.0_f32.to_bits());
        assert_eq!(plan.restore_radius.to_bits(), 5.0_f32.to_bits());
        assert_eq!(plan.effect_phase.to_bits(), 4.0_f32.to_bits());
        assert_eq!(plan.end_radius.to_bits(), 25.0_f32.to_bits());
        assert_eq!(plan.band_width.to_bits(), 2.0_f32.to_bits());
        assert_eq!(plan.shape_band_width.to_bits(), 3.0_f32.to_bits());
        assert_eq!(plan.dot_keep_fraction.to_bits(), 0.35_f32.to_bits());
        assert_eq!(plan.dot_parameter.to_bits(), reveal.dot_size().to_bits());
        assert_eq!(plan.dot_tint_linear, reveal.dot_tint());
        assert_eq!(plan.lift_tint_linear, reveal.lift_tint());
        assert_eq!(
            plan.flags,
            GAUSSIAN_RADIAL_FLAG_DELAYED_DUAL_WAVE
                | GAUSSIAN_RADIAL_FLAG_SPHERICAL_DOTS
                | GAUSSIAN_RADIAL_FLAG_CLAMP_DOTS_TO_SOURCE
                | GAUSSIAN_RADIAL_FLAG_ADDITIVE_TINT
                | GAUSSIAN_RADIAL_FLAG_RESTORE_ACTIVE
        );
    }

    #[test]
    fn radial_view_coverage_handles_projection_near_clip_and_nonuniform_transform() {
        let mut reveal =
            myth_scene::GaussianRadialReveal::delayed_dual_wave(Vec3::ZERO, 50.0).unwrap();
        reveal.set_progress(6.0 / 7.0).unwrap();
        let presentation = gaussian_presentation_plan(
            GaussianPresentation::new(GaussianReveal::Radial(reveal)),
            Mat4::IDENTITY,
        );
        let handle = GaussianAssetHandle::default();
        let instance = NodeHandle::from(slotmap::KeyData::from_ffi(1));
        let viewport = UVec2::new(1000, 1000);
        let bounds_at = |depth: f32| {
            GaussianStreamBounds::new([-1.0, -1.0, -depth - 1.0], [1.0, 1.0, -depth + 1.0]).unwrap()
        };
        let coverage = |camera: &RenderCamera, bounds, transform| {
            radial_region_view_submission(
                handle,
                7,
                instance,
                presentation,
                bounds,
                transform,
                camera,
                viewport,
                0,
            )
            .unwrap()
        };

        let mut perspective = myth_scene::Camera::new_perspective(45.0, 1.0, 0.1);
        perspective.update_view_projection(&glam::Affine3A::IDENTITY);
        let perspective = perspective.extract_render_camera();
        let near = coverage(&perspective, bounds_at(10.0), Mat4::IDENTITY);
        let far = coverage(&perspective, bounds_at(20.0), Mat4::IDENTITY);
        assert!(
            near.radial_pixels_per_source_unit > far.radial_pixels_per_source_unit * 1.7,
            "perspective source scale must shrink with depth"
        );
        let stretched = coverage(
            &perspective,
            bounds_at(10.0),
            Mat4::from_scale(Vec3::new(2.0, 1.0, 1.0)),
        );
        assert_ne!(
            stretched.radial_pixels_per_source_unit.to_bits(),
            near.radial_pixels_per_source_unit.to_bits(),
            "the exact source-to-view Jacobian must include nonuniform node scale"
        );

        let mut orthographic = myth_scene::Camera::new_orthographic(10.0, 1.0, 0.1, 100.0);
        orthographic.update_view_projection(&glam::Affine3A::IDENTITY);
        let orthographic = orthographic.extract_render_camera();
        let ortho_near = coverage(&orthographic, bounds_at(10.0), Mat4::IDENTITY);
        let ortho_far = coverage(&orthographic, bounds_at(20.0), Mat4::IDENTITY);
        assert!(
            (ortho_near.radial_pixels_per_source_unit - ortho_far.radial_pixels_per_source_unit)
                .abs()
                <= f32::EPSILON,
            "orthographic source scale must be independent of depth"
        );

        let crossing = coverage(
            &perspective,
            GaussianStreamBounds::new([-0.2, -0.2, -0.2], [0.2, 0.2, -0.05]).unwrap(),
            Mat4::IDENTITY,
        );
        assert_eq!(
            crossing.confidence,
            GaussianRadialViewCoverageConfidence::Conservative
        );
        assert!(
            radial_region_view_submission(
                handle,
                7,
                instance,
                presentation,
                GaussianStreamBounds::new([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]).unwrap(),
                Mat4::IDENTITY,
                &perspective,
                viewport,
                0,
            )
            .is_none(),
            "bounds wholly behind the camera must not publish coverage"
        );
    }

    #[test]
    fn radial_wave_timing_and_dot_shape_are_orthogonal() {
        let mut dual =
            myth_scene::GaussianRadialReveal::delayed_dual_wave(Vec3::ZERO, 25.0).unwrap();
        dual.set_progress(0.5).unwrap();
        dual.set_dot_shape(GaussianRadialDotShape::ScaledSource);
        dual.set_tint_blend(GaussianRadialTintBlend::Mix);
        dual.set_dot_scale(0.07).unwrap();
        let GaussianPresentationPlan::RadialReveal(dual_plan) = gaussian_presentation_plan(
            GaussianPresentation::new(GaussianReveal::Radial(dual)),
            Mat4::IDENTITY,
        ) else {
            panic!("expected delayed dual-wave plan");
        };
        assert_eq!(dual_plan.dot_parameter.to_bits(), 0.07_f32.to_bits());
        assert_eq!(
            dual_plan.flags,
            GAUSSIAN_RADIAL_FLAG_DELAYED_DUAL_WAVE | GAUSSIAN_RADIAL_FLAG_RESTORE_ACTIVE
        );

        let mut compact = myth_scene::GaussianRadialReveal::new(Vec3::ZERO, 10.0).unwrap();
        compact.set_progress(0.5).unwrap();
        compact.set_dot_size(0.02).unwrap();
        compact.set_dot_shape(GaussianRadialDotShape::Spherical {
            clamp_to_source: false,
        });
        let GaussianPresentationPlan::RadialReveal(compact_plan) = gaussian_presentation_plan(
            GaussianPresentation::new(GaussianReveal::Radial(compact)),
            Mat4::IDENTITY,
        ) else {
            panic!("expected compact radial plan");
        };
        assert_eq!(compact_plan.dot_parameter.to_bits(), 0.02_f32.to_bits());
        assert_eq!(compact_plan.flags, GAUSSIAN_RADIAL_FLAG_SPHERICAL_DOTS);
    }

    #[test]
    fn completed_radial_reveal_only_selects_baseline_when_requested() {
        let mut compact = myth_scene::GaussianRadialReveal::new(Vec3::ZERO, 10.0).unwrap();
        compact.set_progress(1.0).unwrap();
        assert!(matches!(
            gaussian_presentation_plan(
                GaussianPresentation::new(GaussianReveal::Radial(compact)),
                Mat4::IDENTITY,
            ),
            GaussianPresentationPlan::RadialReveal(_)
        ));

        compact.set_finish(GaussianRadialRevealFinish::RestoreBaseline);
        assert_eq!(
            gaussian_presentation_plan(
                GaussianPresentation::new(GaussianReveal::Radial(compact)),
                Mat4::IDENTITY,
            ),
            GaussianPresentationPlan::None
        );
    }

    #[test]
    fn grid_reveal_is_converted_from_canonical_render_local_to_source_basis() {
        let mut reveal =
            myth_scene::GaussianGridReveal::new(Vec3::new(1.0, 2.0, 3.0), 10.0).unwrap();
        reveal.set_progress(0.5).unwrap();
        reveal.set_delay(0.25).unwrap();
        reveal.set_duration(0.75).unwrap();
        reveal.set_land_duration(0.5).unwrap();
        let source_to_render_local =
            Mat4::from(GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL.to_affine());
        let presentation = gaussian_presentation_plan(
            GaussianPresentation::new(GaussianReveal::Grid(reveal)),
            source_to_render_local,
        );
        let GaussianPresentationPlan::GridReveal(plan) = presentation else {
            panic!("expected grid reveal plan");
        };

        assert_eq!(plan.center_source, Vec3::new(1.0, -2.0, -3.0));
        assert_eq!(plan.effect_time.to_bits(), 1.875_f32.to_bits());
        assert_eq!(plan.block_count, 10);
        assert_eq!(plan.block_size.to_bits(), 2.0_f32.to_bits());
        #[cfg(feature = "3dgs-sog")]
        assert_eq!(
            gaussian_streaming_presentation_bounds(presentation, source_to_render_local),
            GaussianStreamingPresentationBounds::GridSweep {
                center_source: Vec3::new(1.0, -2.0, -3.0),
                swept_radius_source: reveal.swept_radius(),
            }
        );
    }

    #[test]
    fn completed_grid_reveal_selects_the_exact_baseline_plan() {
        let mut reveal =
            myth_scene::GaussianGridReveal::new(Vec3::new(1.0, 2.0, 3.0), 10.0).unwrap();
        reveal.set_progress(1.0).unwrap();

        assert_eq!(
            gaussian_presentation_plan(
                GaussianPresentation::new(GaussianReveal::Grid(reveal)),
                Mat4::IDENTITY,
            ),
            GaussianPresentationPlan::None
        );
    }

    #[test]
    fn zero_progress_grid_reveal_stays_planned_for_streaming_prefetch() {
        let reveal = myth_scene::GaussianGridReveal::new(Vec3::new(1.0, 2.0, 3.0), 10.0)
            .expect("valid grid reveal");
        let presentation = gaussian_presentation_plan(
            GaussianPresentation::new(GaussianReveal::Grid(reveal)),
            Mat4::IDENTITY,
        );
        assert!(matches!(
            presentation,
            GaussianPresentationPlan::GridReveal(_)
        ));
        #[cfg(feature = "3dgs-sog")]
        assert_eq!(
            gaussian_streaming_presentation_bounds(presentation, Mat4::IDENTITY),
            GaussianStreamingPresentationBounds::GridSweep {
                center_source: reveal.center(),
                swept_radius_source: reveal.swept_radius(),
            },
            "progress zero must still select swept candidates for hidden-frame prefetch"
        );
    }

    #[test]
    fn active_grid_reveal_hides_outside_radius_before_shape_completion_checks() {
        let shader =
            include_str!("../../pipeline/shaders/entry/utility/3dgs/gaussian_preprocess.wgsl");
        let grid_branch = shader
            .find("GS_PRESENTATION_MODE == GS_PRESENTATION_GRID_REVEAL")
            .expect("grid reveal shader branch missing");
        let grid_shader = &shader[grid_branch..];
        let radius_guard = grid_shader
            .find("if block_distance > render_settings.reveal_shape.z")
            .expect("grid reveal end-radius guard missing");
        let landing_shape_check = grid_shader
            .find("if time_since_landing < 0.3")
            .expect("grid reveal landing-shape check missing");

        assert!(
            radius_guard < landing_shape_check,
            "outside-radius blocks must be culled before their local landing clock can restore them"
        );

        let zero_guard = grid_shader
            .find("if progress <= 0.0")
            .expect("grid reveal zero-progress guard missing");
        let baseline_guard = grid_shader
            .find("else if progress >= 1.0")
            .expect("grid reveal baseline guard missing");
        let zero_branch = &grid_shader[zero_guard..baseline_guard];
        assert!(
            zero_branch.contains("return;"),
            "progress zero must unconditionally return before block timing"
        );
    }

    #[test]
    fn spherical_dot_keep_is_stable_and_releases_the_full_restore_population() {
        let shader =
            include_str!("../../pipeline/shaders/entry/utility/3dgs/gaussian_preprocess.wgsl");
        let identity_capture = shader
            .find("let source_identity_position = source_position;")
            .expect("source-position identity capture missing");
        let position_animation = shader
            .find("source_position += up")
            .expect("radial position animation missing");
        let keep_gate = shader
            .find("if authored_keep < 1.0")
            .expect("default-compatible keep guard missing");
        let gated_shader = &shader[keep_gate..];
        let stable_hash = gated_shader
            .find("reveal_dot_identity_hash(source_identity_position, index)")
            .expect("stable position and physical-Page authored identity hash missing");

        assert!(
            identity_capture < position_animation && position_animation < keep_gate,
            "sampling identity must be captured before animated position changes"
        );
        assert!(
            gated_shader[..stable_hash].contains("radial_spherical_dots")
                && gated_shader[..stable_hash].contains("radial_shape_phase < 1.0"),
            "default keep and spherical shape guards must precede the identity hash"
        );
        let hash_call = &gated_shader[stable_hash
            ..stable_hash + "reveal_dot_identity_hash(source_identity_position, index)".len()];
        assert!(!hash_call.contains("ordinal") && !hash_call.contains("segment_index"));
        assert!(
            gated_shader.contains("+ (1.0 - authored_keep) * restore_release;"),
            "the restoring wave must monotonically release the complete source population"
        );
        let effective_keep = |authored_keep: f32, restore_release: f32| {
            authored_keep + (1.0 - authored_keep) * restore_release
        };
        assert_eq!(effective_keep(0.0, 1.0).to_bits(), 1.0_f32.to_bits());
        assert_eq!(effective_keep(0.35, 1.0).to_bits(), 1.0_f32.to_bits());
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn grid_streamed_swept_bounds_reject_distant_leaves_and_clip_candidates() {
        assert_eq!(
            grid_streamed_leaf_swept_world_bounds(
                Vec3::splat(10.0),
                Vec3::splat(11.0),
                Mat4::IDENTITY,
                Vec3::ZERO,
                2.0,
            ),
            None
        );

        let (min, max) = grid_streamed_leaf_swept_world_bounds(
            Vec3::new(-100.0, -1.0, -1.0),
            Vec3::ONE,
            Mat4::IDENTITY,
            Vec3::ZERO,
            2.0,
        )
        .expect("leaf intersects swept region");
        assert_eq!(min, Vec3::new(-2.0, -1.0, -1.0));
        assert_eq!(max, Vec3::ONE);
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn streamed_camera_cache_invalidates_on_roll_without_forward_motion() {
        assert!(streamed_camera_orientation_changed(
            -Vec3::Z,
            Vec3::Y,
            -Vec3::Z,
            Vec3::X,
        ));
        assert!(!streamed_camera_orientation_changed(
            -Vec3::Z,
            Vec3::Y,
            -Vec3::Z,
            Vec3::Y,
        ));
    }

    #[test]
    fn extreme_affine_streamed_bounds_fail_open_before_frustum_culling() {
        let (min, max) = transformed_streamed_aabb(
            Vec3::splat(f32::MAX / 2.0),
            Vec3::splat(f32::MAX),
            Mat4::from_scale(Vec3::splat(2.0)),
        );

        assert!(
            !min.is_finite() || !max.is_finite(),
            "fixture must overflow the finite world-AABB range"
        );
        assert_eq!(finite_streamed_aabb_for_frustum(min, max), None);

        let mut camera = myth_scene::Camera::new_perspective(45.0, 1.0, 0.1);
        camera.update_view_projection(&glam::Affine3A::IDENTITY);
        let camera = camera.extract_render_camera();
        let margin_profile = streamed_frustum_margin_profile(&camera, UVec2::new(1280, 720), 0.3);
        assert!(
            streamed_aabb_intersects_frustum(&camera, min, max, margin_profile),
            "unrepresentable streamed bounds must fail open instead of dropping data"
        );
    }

    #[test]
    fn streamed_frustum_culling_keeps_low_pass_support_at_the_viewport_edge() {
        let mut camera = myth_scene::Camera::new_perspective(45.0, 1.0, 0.1);
        camera.update_view_projection(&glam::Affine3A::IDENTITY);
        let camera = camera.extract_render_camera();
        let viewport = UVec2::new(1000, 1000);
        let depth = 10.0;
        let edge_x = depth / camera.unjittered_projection.x_axis.x.abs();
        let edge_point = Vec3::new(edge_x, 0.0, -depth);
        let margin_profile = streamed_frustum_margin_profile(&camera, viewport, 0.3)
            .expect("finite camera and kernel must produce a finite culling profile");
        let margin = streamed_frustum_world_margin(margin_profile, edge_point, edge_point)
            .expect("finite bounds must produce a finite culling margin");
        let just_outside = edge_point + Vec3::X * (margin * 0.5);

        assert!(!camera.frustum.intersects_box(just_outside, just_outside));
        assert!(streamed_aabb_intersects_frustum(
            &camera,
            just_outside,
            just_outside,
            Some(margin_profile),
        ));
    }

    #[test]
    fn mgs_visibility_uses_representation_bounds_per_transition_role() {
        let mut camera = myth_scene::Camera::new_perspective(45.0, 1.0, 0.1);
        camera.update_view_projection(&glam::Affine3A::IDENTITY);
        let camera = camera.extract_render_camera();
        let visible = GaussianStreamBounds::new([-1.0, -1.0, -11.0], [1.0, 1.0, -9.0]).unwrap();
        let behind = GaussianStreamBounds::new([-1.0, -1.0, 9.0], [1.0, 1.0, 11.0]).unwrap();
        let region = GaussianStreamBounds::new([-1.0, -1.0, -11.0], [1.0, 1.0, 11.0]).unwrap();
        let stream = mgs_visibility_test_stream(behind, visible, region);
        let fine = GaussianRepresentationId::new(0);
        let coarse = GaussianRepresentationId::new(1);

        let final_coarse = [Some(coarse)];
        let fine_active = [Some(fine)];
        let coarsened = myth_stream_region_visibility(
            &stream,
            &fine_active,
            &final_coarse,
            Mat4::IDENTITY,
            GaussianStreamingPresentationBounds::Baseline,
            &camera,
            UVec2::new(1000, 1000),
            0.0,
        );
        assert_eq!(coarsened.active, [false]);
        assert_eq!(coarsened.planned, [true]);

        let final_fine = [Some(fine)];
        let coarse_active = [Some(coarse)];
        let reverse = myth_stream_region_visibility(
            &stream,
            &coarse_active,
            &final_fine,
            Mat4::IDENTITY,
            GaussianStreamingPresentationBounds::Baseline,
            &camera,
            UVec2::new(1000, 1000),
            0.0,
        );
        assert_eq!(reverse.active, [true]);
        assert_eq!(reverse.planned, [false]);

        let mut desired = Some(fine);
        let mut transition = Some(fine);
        assert!(myth_stream_reconcile_visible_active(
            Some(coarse),
            reverse.active[0],
            reverse.planned[0],
            fine,
            false,
            &mut desired,
            &mut transition,
        ));
        assert_eq!(desired, Some(coarse));
        assert_eq!(transition, Some(coarse));

        let mut visible_desired = Some(coarse);
        let mut visible_transition = Some(coarse);
        assert!(!myth_stream_reconcile_visible_active(
            Some(fine),
            coarsened.active[0],
            coarsened.planned[0],
            coarse,
            true,
            &mut visible_desired,
            &mut visible_transition,
        ));
        assert_eq!(visible_desired, Some(coarse));
        assert_eq!(visible_transition, Some(coarse));

        let unplanned = myth_stream_region_visibility(
            &stream,
            &coarse_active,
            &[None],
            Mat4::IDENTITY,
            GaussianStreamingPresentationBounds::Baseline,
            &camera,
            UVec2::new(1000, 1000),
            0.0,
        );
        assert_eq!(unplanned.active, [true]);
        assert_eq!(unplanned.planned, [true]);

        assert_eq!(
            myth_stream_effective_representation_bounds(None, None),
            None,
            "an unplanned invalid stream must not fall back to Region-wide bounds"
        );

        // Exercise the actual reconciliation entry used by the planner, not a
        // test copy of its branch. Authored support bounds need not be nested.
        let three_coarse = GaussianRepresentationId::new(2);
        let intermediate = GaussianRepresentationId::new(1);
        for (fine_bounds, expected) in [(visible, fine), (behind, three_coarse)] {
            let stream =
                mgs_three_level_visibility_test_stream(fine_bounds, behind, visible, region);
            let active = [Some(three_coarse)];
            let mut desired = [Some(fine)];
            let next = myth_stream_progressive_representation(
                &stream,
                GaussianRegionId::new(0),
                active[0],
                true,
                fine,
                false,
                8.0,
                16.0,
            );
            assert_eq!(
                next, intermediate,
                "the authored middle tier is the hidden step"
            );
            let mut transition = [Some(next)];
            let visibility = reconcile_myth_stream_region_visibility(
                &stream,
                &active,
                &mut desired,
                &mut transition,
                Mat4::IDENTITY,
                GaussianStreamingPresentationBounds::Baseline,
                &camera,
                UVec2::new(1000, 1000),
                0.0,
            );
            assert_eq!(visibility.active, [true]);
            assert_eq!(visibility.planned, [true]);
            assert_eq!(
                transition,
                [Some(expected)],
                "a hidden intermediate must not permanently block a visible final tier"
            );
            assert_eq!(
                desired, transition,
                "the settled desired tier must be one the planner can actually request"
            );

            // The next planning turn must not select the hidden middle tier
            // again after the chosen target becomes active.
            let next = myth_stream_progressive_representation(
                &stream,
                GaussianRegionId::new(0),
                transition[0],
                true,
                desired[0].unwrap(),
                false,
                8.0,
                16.0,
            );
            assert_eq!(Some(next), transition[0]);
        }
    }

    #[test]
    fn mgs_direct_final_detail_transition_stays_unsettled_until_the_next_active_frame() {
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let key = MythStreamedGaussianInstanceKey {
            scene_id: 181,
            camera_id: 191,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(193)),
            handle,
            source_identity: 197,
        };
        let feature = GaussianSplattingFeature::new();
        feature.mgs_instances.lock().instances.insert(
            key,
            MythStreamedGaussianInstanceState {
                incarnation: 199,
                regions: vec![MythStreamedLogicalRegionState::default()],
                hysteresis_identity: mgs_test_hysteresis_identity(),
                last_seen_epoch: 0,
            },
        );
        let fine = GaussianStreamingRepresentationKey::new(0, 0);
        let coarse = GaussianStreamingRepresentationKey::new(2, 2);
        let submission =
            |submitted_frame,
             active,
             desired,
             transition_target,
             transition_cpu_ready,
             desired_cpu_ready,
             selected_splats| GaussianPresentationSubmission {
                submitted_frame,
                scene_id: key.scene_id,
                camera_id: key.camera_id,
                camera_cut: false,
                sources: vec![GaussianStreamingSourceSubmission {
                    handle,
                    source_identity: key.source_identity,
                    kind: GaussianStreamingSourceKind::MythGaussianStream,
                    region_start: 0,
                    region_count: 1,
                }]
                .into(),
                regions: vec![GaussianStreamingRegionSubmission {
                    source_index: 0,
                    timeline_key: GaussianPresentationTimelineKey {
                        scene_id: key.scene_id,
                        camera_id: key.camera_id,
                        node_handle: key.node_handle,
                        handle,
                        source_identity: key.source_identity,
                        incarnation: 199,
                        region: GaussianStreamingRegionKey::Spatial(0),
                    },
                    lod_constraint: GaussianLodConstraint::Progressive,
                    authored_representation_count: 3,
                    active,
                    desired,
                    transition_target,
                    transition_cpu_ready,
                    transition_page_keys: Arc::default(),
                    desired_cpu_ready,
                    desired_uses_active_page_keys: active == desired,
                    active_page_keys: Arc::default(),
                    desired_page_keys: Arc::default(),
                    recovering: false,
                    evidence_index: 0,
                    #[cfg(feature = "3dgs-sog")]
                    streamed_instance_index: u32::MAX,
                    #[cfg(feature = "3dgs-sog")]
                    streamed_region_index: u32::MAX,
                }]
                .into(),
                radial_view_regions: Arc::default(),
                #[cfg(feature = "3dgs-sog")]
                streamed_instances: Arc::default(),
                #[cfg(feature = "3dgs-sog")]
                streamed_region_replays: Arc::default(),
                evidence: mgs_presentation_test_evidence(&[selected_splats]),
            };

        let commit = feature.workset_commit_handle();
        commit.commit_presentation(&submission(
            211,
            Some(coarse),
            Some(fine),
            Some(fine),
            false,
            false,
            1,
        ));
        let refining = feature.presentation_stats();
        assert_eq!(refining.sources()[0].demanded_region_instances(), 1);
        assert_eq!(refining.sources()[0].cpu_ready_region_instances(), 0);
        assert_eq!(refining.sources()[0].gpu_resident_region_instances(), 0);
        assert_eq!(refining.sources()[0].draw_submitted_region_instances(), 1);
        assert!(!refining.sources()[0].lod_settled());
        assert_eq!(refining.regions()[0].active(), Some(coarse));
        assert_eq!(refining.regions()[0].desired(), Some(fine));
        assert_eq!(refining.regions()[0].transition_target(), Some(fine));
        assert_eq!(
            refining.regions()[0].phase(),
            crate::GaussianStreamingRegionPhase::Refining,
        );

        commit.commit_presentation(&submission(
            223,
            Some(fine),
            Some(fine),
            None,
            false,
            true,
            4,
        ));
        let settled = feature.presentation_stats();
        assert_eq!(settled.sources()[0].cpu_ready_region_instances(), 1);
        assert_eq!(settled.sources()[0].gpu_resident_region_instances(), 1);
        assert_eq!(settled.sources()[0].draw_submitted_region_instances(), 1);
        assert_eq!(settled.sources()[0].recovering_region_instances(), 0);
        assert!(!settled.sources()[0].is_recovering());
        assert!(settled.sources()[0].lod_settled());
        assert_eq!(settled.sources()[0].first_draw_submitted_frame(), Some(211));
        assert_eq!(settled.regions()[0].active(), Some(fine));
        assert_eq!(settled.regions()[0].desired(), Some(fine));
        assert_eq!(settled.regions()[0].transition_target(), None);
        assert_eq!(
            settled.regions()[0].phase(),
            crate::GaussianStreamingRegionPhase::Settled,
        );
    }

    #[test]
    fn mgs_always_resident_pages_stay_resident_but_use_representation_bounds_for_submission() {
        let mut camera = myth_scene::Camera::new_perspective(45.0, 1.0, 0.1);
        camera.update_view_projection(&glam::Affine3A::IDENTITY);
        let camera = camera.extract_render_camera();
        let visible = GaussianStreamBounds::new([-1.0, -1.0, -11.0], [1.0, 1.0, -9.0]).unwrap();
        let behind = GaussianStreamBounds::new([-1.0, -1.0, 9.0], [1.0, 1.0, 11.0]).unwrap();
        let broad_region =
            GaussianStreamBounds::new([-1.0, -1.0, -11.0], [1.0, 1.0, 11.0]).unwrap();
        let visibility_for = |representation_bounds| {
            let stream =
                mgs_always_resident_visibility_test_stream(representation_bounds, broad_region);
            myth_stream_region_visibility(
                &stream,
                &[],
                &[],
                Mat4::IDENTITY,
                GaussianStreamingPresentationBounds::Baseline,
                &camera,
                UVec2::new(1000, 1000),
                0.0,
            )
        };

        let behind_visibility = visibility_for(behind);
        assert_eq!(behind_visibility.active, [false]);
        assert_eq!(behind_visibility.planned, [false]);
        let visible_visibility = visibility_for(visible);
        assert_eq!(visible_visibility.active, [true]);
        assert_eq!(visible_visibility.planned, [true]);
    }

    #[test]
    fn streamed_gaussian_culling_keeps_near_crossing_regions_but_rejects_behind_camera() {
        let near = 0.1;
        let mut camera = myth_scene::Camera::new_perspective(45.0, 1.0, near);
        camera.update_view_projection(&glam::Affine3A::IDENTITY);
        let camera = camera.extract_render_camera();
        let margin_profile = streamed_frustum_margin_profile(&camera, UVec2::new(1000, 1000), 0.0)
            .expect("finite camera must produce a finite culling profile");
        let inside_near = Vec3::new(0.0, 0.0, -near * 0.5);

        assert!(
            !camera.frustum.intersects_box(inside_near, inside_near),
            "the mesh frustum must reject the near-side fixture"
        );
        assert!(
            streamed_aabb_intersects_frustum(
                &camera,
                inside_near,
                inside_near,
                Some(margin_profile),
            ),
            "Gaussian streaming must retain a footprint between camera and near plane"
        );
        assert!(
            !streamed_aabb_intersects_frustum(
                &camera,
                Vec3::new(0.0, 0.0, near),
                Vec3::new(0.0, 0.0, near * 2.0),
                Some(margin_profile),
            ),
            "a region wholly behind the camera cannot contribute"
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn grid_streaming_cache_signature_tracks_center_radius_and_baseline() {
        let grid = GaussianStreamingPresentationBounds::GridSweep {
            center_source: Vec3::new(1.0, 2.0, 3.0),
            swept_radius_source: 12.0,
        };
        assert_ne!(
            grid.signature(),
            GaussianStreamingPresentationBounds::GridSweep {
                center_source: Vec3::new(2.0, 2.0, 3.0),
                swept_radius_source: 12.0,
            }
            .signature()
        );
        assert_ne!(
            grid.signature(),
            GaussianStreamingPresentationBounds::GridSweep {
                center_source: Vec3::new(1.0, 2.0, 3.0),
                swept_radius_source: 13.0,
            }
            .signature()
        );
        assert_ne!(
            grid.signature(),
            GaussianStreamingPresentationBounds::Baseline.signature()
        );
    }

    #[test]
    fn gaussian_render_settings_match_wgsl_uniform_alignment() {
        assert_eq!(std::mem::size_of::<GpuRenderSettings>(), 272);
        assert_eq!(
            std::mem::offset_of!(GpuRenderSettings, presentation_flags),
            40
        );
        assert_eq!(std::mem::offset_of!(GpuRenderSettings, reveal_phase), 44);
        assert_eq!(
            std::mem::offset_of!(GpuRenderSettings, reveal_center_radius),
            48
        );
        assert_eq!(
            std::mem::offset_of!(GpuRenderSettings, reveal_up_band_width),
            64
        );
        assert_eq!(
            std::mem::offset_of!(GpuRenderSettings, reveal_tint_strength),
            80
        );
        assert_eq!(std::mem::offset_of!(GpuRenderSettings, reveal_shape), 96);
        assert_eq!(
            std::mem::offset_of!(GpuRenderSettings, reveal_band_widths),
            112
        );
        assert_eq!(std::mem::offset_of!(GpuRenderSettings, reveal_extra), 128);
        assert_eq!(std::mem::offset_of!(GpuRenderSettings, model_matrix), 144);
        assert_eq!(
            std::mem::offset_of!(GpuRenderSettings, model_inv_matrix),
            208
        );
    }

    #[test]
    fn radial_header_reuse_does_not_change_grid_uniform_packing() {
        let assets = AssetServer::new();
        let asset_handle = assets.gaussian_assets.add(tiny_cloud());
        let presentation = GaussianPresentationPlan::GridReveal(GaussianGridRevealPlan {
            center_source: Vec3::new(1.0, 2.0, 3.0),
            effect_time: 4.0,
            progress: 0.4,
            block_count: 5,
            block_size: 6.0,
            delay: 7.0,
            duration: 8.0,
            dot_size: 0.01,
            move_tint_linear: Vec3::new(9.0, 10.0, 11.0),
            move_tint_intensity: 0.5,
            land_tint_linear: Vec3::new(12.0, 13.0, 14.0),
            land_duration: 0.6,
            end_radius: 15.0,
            swept_radius: 16.0,
        });
        let mut plan = GaussianInstancePlan {
            workset_index: 0,
            asset_index: 0,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(1)),
            handle: asset_handle,
            pick_token: 0,
            num_points: 1,
            active_capacity: 1,
            page_plan_start: 0,
            page_plan_count: 1,
            sh_degree: 0,
            mip_splatting: false,
            kernel_size: 0.3,
            scene_extent: 1.0,
            appearance_encoding_flag: 1,
            compositing_domain_flag: 1,
            presentation,
            lod_constraint: GaussianLodConstraint::Adaptive,
            source_to_world: Mat4::IDENTITY.to_cols_array(),
            node_model_signature: matrix_signature(Mat4::IDENTITY),
        };

        let settings = GaussianComputeResources::render_settings(&plan);
        assert_eq!(settings.presentation_flags, 0);
        assert_eq!(settings.reveal_phase.to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            settings.reveal_center_radius.map(f32::to_bits),
            [1.0, 2.0, 3.0, 4.0].map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_up_band_width.map(f32::to_bits),
            [5.0, 6.0, 7.0, 8.0].map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_tint_strength.map(f32::to_bits),
            [9.0, 10.0, 11.0, 0.5].map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_shape.map(f32::to_bits),
            [0.01, 0.6, 15.0, 0.4].map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_band_widths.map(f32::to_bits),
            [0.0_f32; 4].map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_extra.map(f32::to_bits),
            [12.0, 13.0, 14.0, 0.0].map(f32::to_bits)
        );

        let mut reveal =
            myth_scene::GaussianRadialReveal::delayed_dual_wave(Vec3::ZERO, 25.0).unwrap();
        reveal.set_progress(0.5).unwrap();
        reveal.set_visual_band_width(2.0).unwrap();
        reveal.set_shape_band_width(3.0).unwrap();
        reveal.set_dot_keep_fraction(0.35).unwrap();
        plan.presentation = gaussian_presentation_plan(
            GaussianPresentation::new(GaussianReveal::Radial(reveal)),
            Mat4::IDENTITY,
        );
        let settings = GaussianComputeResources::render_settings(&plan);
        assert_eq!(
            settings.presentation_flags,
            GAUSSIAN_RADIAL_FLAG_DELAYED_DUAL_WAVE
                | GAUSSIAN_RADIAL_FLAG_SPHERICAL_DOTS
                | GAUSSIAN_RADIAL_FLAG_CLAMP_DOTS_TO_SOURCE
                | GAUSSIAN_RADIAL_FLAG_ADDITIVE_TINT
                | GAUSSIAN_RADIAL_FLAG_RESTORE_ACTIVE
        );
        assert_eq!(settings.reveal_phase.to_bits(), 4.0_f32.to_bits());
        assert_eq!(
            settings.reveal_center_radius.map(f32::to_bits),
            [0.0, 0.0, 0.0, 20.0].map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_up_band_width.map(f32::to_bits),
            [0.0, 1.0, 0.0, 5.0].map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_tint_strength.map(f32::to_bits),
            [0.0, 1.0, 1.0, 1.0].map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_shape.map(f32::to_bits),
            [
                reveal.lift_height(),
                reveal.dot_size(),
                reveal.oscillation(),
                reveal.band_width(),
            ]
            .map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_band_widths.map(f32::to_bits),
            [
                reveal.shape_band_width(),
                reveal.dot_keep_fraction(),
                0.0,
                0.0,
            ]
            .map(f32::to_bits)
        );
        assert_eq!(
            settings.reveal_extra.map(f32::to_bits),
            [5.0, 0.0, 0.0, 1.0].map(f32::to_bits)
        );
    }

    #[test]
    fn page_local_sh_remap_deduplicates_referenced_records() {
        let table = Arc::new(GaussianShTable::new(0, vec![10, 11, 20, 21, 30, 31]).unwrap());
        let splat = GaussianPackedV1Splat::try_from_components(
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [1.0; 3],
            1.0,
        )
        .unwrap();
        let page = GaussianPackedV1Page::new(vec![splat, splat, splat], table, Some(vec![2, 0, 2]))
            .unwrap();

        let (words, indices) = localize_packed_sh_table(&page);
        assert_eq!(words, [30, 31, 10, 11]);
        assert_eq!(indices, [0, 1, 0]);
    }

    #[test]
    fn view_workset_page_selection_preserves_exact_global_budget() {
        const INSTANCE_COUNTS: [u32; 3] = [7_000_001, 5_000_002, 8_000_000];
        const CAPACITY: u32 = 4_000_000;
        let total = INSTANCE_COUNTS.iter().map(|&count| u64::from(count)).sum();
        let mut selected = 0_u64;
        let mut instance_offset = 0_u64;
        for instance_count in INSTANCE_COUNTS {
            let mut page_offset = 0_u64;
            while page_offset < u64::from(instance_count) {
                let count = DEFAULT_GAUSSIAN_PAGE_SPLATS
                    .min((u64::from(instance_count) - page_offset) as usize)
                    as u32;
                let page_selected =
                    page_active_splat_count(instance_offset + page_offset, count, total, CAPACITY);
                assert!(page_selected <= count);
                selected += u64::from(page_selected);
                page_offset += u64::from(count);
            }
            instance_offset += u64::from(instance_count);
        }
        assert_eq!(instance_offset, total);
        assert_eq!(selected, u64::from(CAPACITY));
    }

    #[test]
    fn preserve_reference_density_leaves_region_visibility_holes_unfilled() {
        let active_intervals = [(0_u64, 20_u32), (60, 20)];
        let reference_splats = 100;
        let candidate_splats = 40;
        let hard_capacity = 40;
        let mut candidate_offset = 0_u64;
        let mut preserved = 0_u64;
        let mut filled = 0_u64;

        for (reference_offset, count) in active_intervals {
            let (page_preserved, page_selected) = page_workset_splat_counts(
                GaussianBudgetStrategy::PreserveReferenceDensity,
                reference_offset,
                u64::from(count),
                0,
                u64::from(count),
                candidate_offset,
                count,
                reference_splats,
                candidate_splats,
                hard_capacity,
            );
            let (_, page_filled) = page_workset_splat_counts(
                GaussianBudgetStrategy::FillVisible,
                reference_offset,
                u64::from(count),
                0,
                u64::from(count),
                candidate_offset,
                count,
                reference_splats,
                candidate_splats,
                hard_capacity,
            );
            assert_eq!(page_selected, page_preserved);
            preserved += u64::from(page_preserved);
            filled += u64::from(page_filled);
            candidate_offset += u64::from(count);
        }

        assert_eq!(preserved, 16);
        assert_eq!(filled, 40);
        assert_eq!(candidate_offset, candidate_splats);
    }

    #[test]
    fn preserve_reference_density_keeps_holes_across_multiple_instances() {
        let reference_offsets = [0_u64, 160];
        let mut candidate_offset = 0_u64;
        let mut preserved = 0_u64;
        let mut filled = 0_u64;
        for reference_offset in reference_offsets {
            let (page_preserved, page_filled) = page_workset_splat_counts(
                GaussianBudgetStrategy::FillVisible,
                reference_offset,
                20,
                0,
                20,
                candidate_offset,
                20,
                200,
                40,
                80,
            );
            preserved += u64::from(page_preserved);
            filled += u64::from(page_filled);
            candidate_offset += 20;
        }
        assert_eq!(preserved, 16);
        assert_eq!(filled, 40);
    }

    #[test]
    fn mgs_reference_quota_isolated_from_active_tier_transitions() {
        let selected = |reference_offset,
                        reference_count,
                        source_offset,
                        source_count,
                        page_count,
                        candidate_count| {
            page_workset_splat_counts(
                GaussianBudgetStrategy::PreserveReferenceDensity,
                reference_offset,
                reference_count,
                source_offset,
                source_count,
                0,
                page_count,
                200,
                candidate_count,
                100,
            )
            .1
        };
        let region_a_identity = |candidate_count| {
            [(0_u64, 40_u32), (40, 60)]
                .into_iter()
                .enumerate()
                .flat_map(|(page, (source_offset, page_count))| {
                    let count = selected(0, 100, source_offset, 100, page_count, candidate_count);
                    (0..count)
                        .map(move |ordinal| {
                            (page, nested_selected_source_index(ordinal, page_count))
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };

        let coarse_candidates = 101;
        let middle_candidates = 125;
        let fine_candidates = 200;
        let baseline = region_a_identity(fine_candidates);
        assert_eq!(baseline.len(), 50);
        assert_eq!(region_a_identity(coarse_candidates), baseline);
        assert_eq!(region_a_identity(middle_candidates), baseline);
        assert_eq!(region_a_identity(fine_candidates), baseline);

        let region_b_selected = |active_count, candidate_count| {
            selected(
                100,
                100,
                0,
                u64::from(active_count),
                active_count,
                candidate_count,
            )
        };
        assert_eq!(region_b_selected(1, coarse_candidates), 1);
        assert_eq!(region_b_selected(25, middle_candidates), 25);
        assert_eq!(region_b_selected(100, fine_candidates), 50);
    }

    #[test]
    fn mgs_group_quota_maps_exactly_across_pages_and_small_active_tiers() {
        let selected = |source_offset, page_count, source_count| {
            page_workset_splat_counts(
                GaussianBudgetStrategy::PreserveReferenceDensity,
                0,
                100,
                source_offset,
                source_count,
                0,
                page_count,
                100,
                source_count,
                63,
            )
            .1
        };
        assert_eq!(selected(0, 30, 80) + selected(30, 50, 80), 63);
        assert_eq!(selected(0, 17, 40) + selected(17, 23, 40), 40);
    }

    #[test]
    fn finer_active_candidate_can_exceed_desired_reference_without_exceeding_capacity() {
        let reference_splats = 100;
        let candidate_splats = 200;
        let hard_capacity = 50;
        let mut preserved = 0_u64;
        let mut filled = 0_u64;

        for (source_offset, candidate_offset) in [(0_u64, 0_u64), (100, 100)] {
            let (page_preserved, page_selected) = page_workset_splat_counts(
                GaussianBudgetStrategy::PreserveReferenceDensity,
                0,
                reference_splats,
                source_offset,
                candidate_splats,
                candidate_offset,
                100,
                reference_splats,
                candidate_splats,
                hard_capacity,
            );
            let (_, page_filled) = page_workset_splat_counts(
                GaussianBudgetStrategy::FillVisible,
                0,
                reference_splats,
                source_offset,
                candidate_splats,
                candidate_offset,
                100,
                reference_splats,
                candidate_splats,
                hard_capacity,
            );
            preserved += u64::from(page_preserved);
            filled += u64::from(page_filled);
            assert_eq!(page_selected, page_preserved);
        }

        assert_eq!(preserved, u64::from(hard_capacity));
        assert_eq!(filled, u64::from(hard_capacity));
    }

    #[test]
    fn desired_reference_weights_fill_mixed_lod_budget_without_transition_bias() {
        let a = page_workset_splat_counts(
            GaussianBudgetStrategy::PreserveReferenceDensity,
            0,
            100,
            0,
            100,
            0,
            100,
            101,
            101,
            100,
        )
        .1;
        let b = page_workset_splat_counts(
            GaussianBudgetStrategy::PreserveReferenceDensity,
            100,
            1,
            0,
            1,
            100,
            1,
            101,
            101,
            100,
        )
        .1;
        assert_eq!((a, b, a + b), (99, 1, 100));
    }

    #[test]
    fn stable_instance_reference_order_is_independent_of_camera_priority() {
        let first = NodeHandle::from(slotmap::KeyData::from_ffi(1));
        let second = NodeHandle::from(slotmap::KeyData::from_ffi(2));
        let forward = stable_reference_instance_offsets(&[(first, 40), (second, 60)]);
        let reversed = stable_reference_instance_offsets(&[(second, 60), (first, 40)]);
        assert_eq!(forward, [0, 40]);
        assert_eq!(reversed, [40, 0]);
    }

    #[test]
    fn zero_scene_budget_uses_device_workset_cap_and_nonzero_remains_additional_cap() {
        assert_eq!(workset_hard_capacity(4_000_000, 0), 4_000_000);
        assert_eq!(workset_hard_capacity(4_000_000, 2_000_000), 2_000_000);
        assert_eq!(workset_hard_capacity(4_000_000, 8_000_000), 4_000_000);
    }

    #[test]
    fn workset_stats_publish_the_reference_preserve_and_refill_funnel() {
        let workset = GaussianViewWorksetPlan {
            reference_count: 100,
            candidate_count: 40,
            device_capacity: 64,
            preserve_capacity: 16,
            active_capacity: 40,
            instance_plan_start: 0,
            instance_plan_count: 1,
            sort_layout: GaussianSortConfig::buffer_layout(40),
        };
        let submission = GaussianWorksetSubmission::from_worksets(
            7,
            3,
            11,
            &[workset],
            #[cfg(feature = "3dgs-sog")]
            1.0,
            #[cfg(feature = "3dgs-sog")]
            false,
        );
        let stats = submission.stats;

        assert_eq!(stats.reference_splats(), 100);
        assert_eq!(stats.candidate_splats(), 40);
        assert_eq!(stats.preserve_selected_splats(), 16);
        assert_eq!(stats.refilled_splats(), 24);
        assert_eq!(stats.selected_splats(), 40);
        assert_eq!(stats.capacity_splats(), 64);
        assert_eq!(stats.dropped_splats(), 0);
    }

    #[test]
    fn all_invisible_submission_publishes_reference_telemetry_without_a_workset() {
        let stats = GaussianWorksetSubmission::reference_only(7, 3, 11, 100, 64).stats;

        assert_eq!(stats.workset_count(), 0);
        assert_eq!(stats.reference_splats(), 100);
        assert_eq!(stats.candidate_splats(), 0);
        assert_eq!(stats.preserve_selected_splats(), 0);
        assert_eq!(stats.refilled_splats(), 0);
        assert_eq!(stats.selected_splats(), 0);
        assert_eq!(stats.capacity_splats(), 64);
        assert_eq!(stats.dropped_splats(), 0);
    }

    #[test]
    fn nested_page_sampling_changes_only_by_prefix_delta() {
        for page_count in [2_u32, 3, 7, 64, 257, 65_536] {
            let order = (0..page_count)
                .map(|ordinal| nested_selected_source_index(ordinal, page_count))
                .collect::<Vec<_>>();
            let mut unique = order.clone();
            unique.sort_unstable();
            assert_eq!(unique, (0..page_count).collect::<Vec<_>>());

            for selected_count in [1, page_count / 4, page_count / 2, page_count - 1]
                .into_iter()
                .filter(|count| *count > 0 && *count < page_count)
            {
                let before = order[..selected_count as usize]
                    .iter()
                    .copied()
                    .collect::<FxHashSet<_>>();
                let after = order[..selected_count as usize + 1]
                    .iter()
                    .copied()
                    .collect::<FxHashSet<_>>();
                assert!(before.is_subset(&after));
                assert_eq!(after.len() - before.len(), 1);
            }
        }
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_active_segments_merge_by_physical_page_across_regions() {
        let page_key = GaussianSourcePageKey::from(GaussianPageId::new(7));
        let segment = |source_start, source_count, streaming_region_index| StreamedPageSegment {
            payload_index: streaming_region_index,
            page_index: 0,
            source_page_key: page_key,
            point_count: 64,
            source_start,
            source_count,
            source_kind: GaussianSourceKind::MythPackedV1,
            streaming_region_index,
        };

        let merged = merge_streamed_active_segments(vec![
            segment(10, 10, 4),
            segment(0, 10, 3),
            segment(5, 10, 5),
        ]);
        assert_eq!(merged.len(), 1);
        assert_eq!((merged[0].source_start, merged[0].source_count), (0, 20));
        assert_eq!(
            merged[0].evidence_spans.as_ref(),
            &[
                StreamedRegionEvidenceSpan {
                    region_index: 3,
                    source_start: 0,
                    source_count: 10,
                },
                StreamedRegionEvidenceSpan {
                    region_index: 5,
                    source_start: 10,
                    source_count: 5,
                },
                StreamedRegionEvidenceSpan {
                    region_index: 4,
                    source_start: 15,
                    source_count: 5,
                },
            ]
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_page_owned_sampling_attributes_exact_region_evidence() {
        let dispatch_start = 0;
        let dispatch_count = 15;
        let selected_count = 6;
        let left = StreamedRegionEvidenceSpan {
            region_index: 3,
            source_start: 0,
            source_count: 10,
        };
        let right_owned_suffix = StreamedRegionEvidenceSpan {
            region_index: 4,
            source_start: 10,
            source_count: 5,
        };

        // Selected physical indices are 2, 4, 7, 9, 12 and 14. The first
        // Region deterministically owns the overlap; the second owns only the
        // newly covered suffix, so evidence partitions the physical draw.
        assert_eq!(
            selected_streamed_span_count(dispatch_start, dispatch_count, selected_count, left,),
            4
        );
        assert_eq!(
            selected_streamed_span_count(
                dispatch_start,
                dispatch_count,
                selected_count,
                right_owned_suffix,
            ),
            2
        );

        for dispatch_count in 1..64_u32 {
            for selected_count in 1..=dispatch_count {
                for source_start in 0..dispatch_count {
                    for source_count in 1..=dispatch_count - source_start {
                        let expected = (0..selected_count)
                            .map(|ordinal| {
                                compact_selected_source_index(
                                    ordinal,
                                    dispatch_count,
                                    selected_count,
                                )
                            })
                            .filter(|index| {
                                *index >= source_start && *index < source_start + source_count
                            })
                            .count() as u32;
                        let actual = selected_streamed_span_count(
                            0,
                            dispatch_count,
                            selected_count,
                            StreamedRegionEvidenceSpan {
                                region_index: 0,
                                source_start,
                                source_count,
                            },
                        );
                        assert_eq!(actual, expected);
                    }
                }
            }
        }

        assert_eq!(
            selected_streamed_span_count(
                7,
                15,
                6,
                StreamedRegionEvidenceSpan {
                    region_index: 0,
                    source_start: 7,
                    source_count: 10,
                },
            ),
            4,
            "nonzero dispatch origins must stay in physical Page coordinates"
        );

        let cached_spans: Arc<[StreamedRegionEvidenceSpan]> = vec![
            StreamedRegionEvidenceSpan {
                region_index: 0,
                source_start: 7,
                source_count: 8,
            },
            StreamedRegionEvidenceSpan {
                region_index: 1,
                source_start: 15,
                source_count: 7,
            },
        ]
        .into();
        for selected_count in 0..=15 {
            let attributed = cached_spans
                .iter()
                .copied()
                .map(|span| selected_streamed_span_count(7, 15, selected_count, span))
                .sum::<u32>();
            assert_eq!(
                attributed, selected_count,
                "a cached physical plan must recompute exact evidence for every workset capacity"
            );
        }
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_physical_plan_cache_key_tracks_every_plan_dependency() {
        let page = |index| GaussianSourcePageKey::from(GaussianPageId::new(index));
        let resident: Arc<[GaussianSourcePageKey]> = vec![page(3), page(7)].into();
        let cached = CachedStreamedPhysicalPlan {
            key: CachedStreamedPhysicalPlanKey {
                evaluation_frame_epoch: 11,
                source_identity: 13,
                cache_revision: 17,
                resident_page_keys: Arc::clone(&resident),
                committed_plan_revision: 19,
                committed_state_live: true,
            },
            regions: Arc::default(),
            pages: Arc::default(),
            chunk_demands: Arc::default(),
            num_points: 0,
        };
        let matches = |evaluation_frame_epoch,
                       source_identity,
                       cache_revision,
                       resident_page_keys: &[GaussianSourcePageKey],
                       committed_plan_revision,
                       committed_state_live| {
            cached_streamed_physical_plan_matches(
                &cached,
                evaluation_frame_epoch,
                source_identity,
                cache_revision,
                resident_page_keys,
                committed_plan_revision,
                committed_state_live,
            )
        };

        assert!(matches(11, 13, 17, &resident, 19, true));
        assert!(!matches(12, 13, 17, &resident, 19, true), "evaluation miss");
        assert!(!matches(11, 14, 17, &resident, 19, true), "source miss");
        assert!(!matches(11, 13, 18, &resident, 19, true), "publish miss");
        assert!(!matches(11, 13, 17, &[page(3)], 19, true), "eviction miss");
        assert!(
            !matches(11, 13, 17, &[page(7), page(3)], 19, true),
            "the residency snapshot is a canonical sorted membership vector"
        );
        assert!(!matches(11, 13, 17, &resident, 20, true), "transition miss");
        assert!(
            !matches(11, 13, 17, &resident, 19, false),
            "committed-state TTL expiry must invalidate the physical plan"
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_region_template_interning_reuses_only_exact_ordered_regions() {
        let page = |index| GaussianSourcePageKey::from(GaussianPageId::new(index));
        let template = |region: u32| GaussianStreamedRegionSubmission {
            streamed_region_index: region + 1,
            authored_representation_count: 3,
            active: Some(StreamedSogPayloadId::Environment),
            desired: None,
            transition_target: None,
            recovering: false,
        };
        let original_regions: Arc<[GaussianStreamedRegionSubmission]> =
            vec![template(0), template(1)].into();
        let previous = CachedStreamedPhysicalPlan {
            key: CachedStreamedPhysicalPlanKey {
                evaluation_frame_epoch: 11,
                source_identity: 17,
                cache_revision: 19,
                resident_page_keys: vec![page(2)].into(),
                committed_plan_revision: 23,
                committed_state_live: true,
            },
            regions: Arc::clone(&original_regions),
            pages: Arc::default(),
            chunk_demands: Arc::default(),
            num_points: 29,
        };

        assert!(
            !cached_streamed_physical_plan_matches(&previous, 12, 17, 19, &[page(2)], 23, true,),
            "a new evaluation epoch must rebuild the physical plan"
        );
        let interned = intern_cached_streamed_regions(
            Some(&previous),
            original_regions.iter().cloned().collect(),
        );
        assert!(
            Arc::ptr_eq(&original_regions, &interned),
            "an exact rebuilt Region vector must retain its prior Arc even when the plan key changed"
        );

        let assert_fresh = |label: &str, rebuilt: Vec<GaussianStreamedRegionSubmission>| {
            let interned = intern_cached_streamed_regions(Some(&previous), rebuilt);
            assert!(
                !Arc::ptr_eq(&original_regions, &interned),
                "{label} must not reuse the prior Region Arc"
            );
        };

        let mut changed = original_regions.to_vec();
        changed.swap(0, 1);
        assert_fresh("Region order changes", changed);

        let mut changed = original_regions.to_vec();
        changed[0].active = None;
        assert_fresh("representation changes", changed);

        let mut changed = original_regions.to_vec();
        changed[0].recovering = true;
        assert_fresh("recovery changes", changed);

        let mut changed = original_regions.to_vec();
        changed[0].streamed_region_index += 1;
        assert_fresh("dense Region identity changes", changed);
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_cached_regions_relocate_per_instance_and_source() {
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let key = StreamedGaussianInstanceKey {
            scene_id: 3,
            camera_id: 5,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(7)),
            handle,
            source_identity: 11,
        };
        let template = |region: u32| GaussianStreamedRegionSubmission {
            streamed_region_index: region + 1,
            authored_representation_count: 1,
            active: None,
            desired: None,
            transition_target: None,
            recovering: false,
        };
        let cached = CachedStreamedPhysicalPlan {
            key: CachedStreamedPhysicalPlanKey {
                evaluation_frame_epoch: 1,
                source_identity: 11,
                cache_revision: 1,
                resident_page_keys: Arc::default(),
                committed_plan_revision: 0,
                committed_state_live: false,
            },
            regions: vec![template(0), template(1)].into(),
            pages: Arc::default(),
            chunk_demands: Arc::default(),
            num_points: 0,
        };
        let submission = GaussianPresentationSubmission {
            submitted_frame: 1,
            scene_id: 3,
            camera_id: 5,
            camera_cut: false,
            sources: Arc::default(),
            regions: Arc::default(),
            radial_view_regions: Arc::default(),
            streamed_instances: Arc::default(),
            streamed_region_replays: vec![
                cached_streamed_region_replay(
                    &cached,
                    2,
                    7,
                    4,
                    key,
                    GaussianLodConstraint::Adaptive,
                    None,
                ),
                cached_streamed_region_replay(
                    &cached,
                    3,
                    20,
                    5,
                    key,
                    GaussianLodConstraint::Adaptive,
                    None,
                ),
            ]
            .into(),
            evidence: Arc::new(GaussianPresentationAttemptEvidence::default()),
        };
        assert_eq!(submission.region_count(), 4);
        assert_eq!(
            submission
                .region_views()
                .map(|region| {
                    (
                        region.source_index,
                        region.evidence_index,
                        region.streamed_instance_index,
                        region.streamed_region_index(),
                    )
                })
                .collect::<Vec<_>>(),
            vec![(2, 7, 4, 1), (2, 8, 4, 2), (3, 20, 5, 1), (3, 21, 5, 2)]
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_region_replays_remain_source_contiguous_across_hit_and_miss_batches() {
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let template = |source_index, region, evidence_index, streamed_instance_index| {
            GaussianStreamingRegionSubmission {
                source_index,
                timeline_key: GaussianPresentationTimelineKey {
                    scene_id: 3,
                    camera_id: 5,
                    node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(
                        u64::from(region) + 1,
                    )),
                    handle,
                    source_identity: 11 + u64::from(source_index),
                    incarnation: 0,
                    region: GaussianStreamingRegionKey::Spatial(region),
                },
                lod_constraint: GaussianLodConstraint::Adaptive,
                authored_representation_count: 1,
                active: None,
                desired: None,
                transition_target: None,
                transition_cpu_ready: false,
                transition_page_keys: Arc::default(),
                desired_cpu_ready: false,
                desired_uses_active_page_keys: false,
                active_page_keys: Arc::default(),
                desired_page_keys: Arc::default(),
                recovering: false,
                evidence_index,
                streamed_instance_index,
                streamed_region_index: region + 1,
            }
        };
        let cached = CachedStreamedPhysicalPlan {
            key: CachedStreamedPhysicalPlanKey {
                evaluation_frame_epoch: 1,
                source_identity: 11,
                cache_revision: 1,
                resident_page_keys: Arc::default(),
                committed_plan_revision: 0,
                committed_state_live: false,
            },
            regions: vec![
                GaussianStreamedRegionSubmission {
                    streamed_region_index: 1,
                    authored_representation_count: 1,
                    active: None,
                    desired: None,
                    transition_target: None,
                    recovering: false,
                },
                GaussianStreamedRegionSubmission {
                    streamed_region_index: 2,
                    authored_representation_count: 1,
                    active: None,
                    desired: None,
                    transition_target: None,
                    recovering: false,
                },
            ]
            .into(),
            pages: Arc::default(),
            chunk_demands: Arc::default(),
            num_points: 0,
        };

        // Pending order A, B, A is legal. Stable source grouping must keep
        // both A instances together without changing their relative order.
        let replay_key = |source_index: u32, instance: u64| StreamedGaussianInstanceKey {
            scene_id: 3,
            camera_id: 5,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(instance)),
            handle,
            source_identity: 11 + u64::from(source_index),
        };
        let mut replays = vec![
            cached_streamed_region_replay(
                &cached,
                0,
                1,
                0,
                replay_key(0, 1),
                GaussianLodConstraint::Adaptive,
                None,
            ),
            cached_streamed_region_replay(
                &cached,
                1,
                5,
                1,
                replay_key(1, 2),
                GaussianLodConstraint::Adaptive,
                None,
            ),
            cached_streamed_region_replay(
                &cached,
                0,
                3,
                2,
                replay_key(0, 3),
                GaussianLodConstraint::Adaptive,
                None,
            ),
        ];
        replays.sort_by_key(|replay| replay.source_index);
        let mut sources = vec![
            GaussianStreamingSourceSubmission {
                handle,
                source_identity: 11,
                kind: GaussianStreamingSourceKind::StreamedSog,
                region_start: 0,
                region_count: 0,
            },
            GaussianStreamingSourceSubmission {
                handle,
                source_identity: 12,
                kind: GaussianStreamingSourceKind::StreamedSog,
                region_start: 0,
                region_count: 0,
            },
        ];
        // A direct Region models a newly built miss batch sharing source A
        // with cached hit batches. Production misses are immediately Arc-ified,
        // but the iterator deliberately supports direct+replay submissions.
        let direct = vec![template(0, 9, 0, 3)];
        assign_presentation_source_region_ranges(&mut sources, &[1, 0], &replays);
        assert_eq!(
            sources
                .iter()
                .map(|source| (source.region_start, source.region_count))
                .collect::<Vec<_>>(),
            vec![(0, 5), (5, 2)]
        );
        let submission = GaussianPresentationSubmission {
            submitted_frame: 1,
            scene_id: 3,
            camera_id: 5,
            camera_cut: false,
            sources: sources.into(),
            regions: direct.into(),
            radial_view_regions: Arc::default(),
            streamed_instances: Arc::default(),
            streamed_region_replays: replays.into(),
            evidence: Arc::new(GaussianPresentationAttemptEvidence::default()),
        };
        let views = submission
            .region_views()
            .map(|region| {
                (
                    region.source_index,
                    region.evidence_index,
                    region.streamed_instance_index,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            views,
            vec![
                (0, 0, 3),
                (0, 1, 0),
                (0, 2, 0),
                (0, 3, 2),
                (0, 4, 2),
                (1, 5, 1),
                (1, 6, 1),
            ]
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_cached_page_evidence_rebases_for_multiple_instances() {
        // Cached Page spans are instance-local. The same physical plan can be
        // replayed after a different source/instance prefix without retaining
        // any evidence index from the frame that authored the cache entry.
        let cached_spans: Arc<[StreamedRegionEvidenceSpan]> = vec![
            StreamedRegionEvidenceSpan {
                region_index: 0,
                source_start: 7,
                source_count: 8,
            },
            StreamedRegionEvidenceSpan {
                region_index: 1,
                source_start: 15,
                source_count: 7,
            },
        ]
        .into();
        let mut evidence = vec![0_u64; 8];
        assert_eq!(
            attribute_streamed_dispatch_evidence(7, 15, 15, 1, &cached_spans, &mut evidence),
            15
        );
        assert_eq!(
            attribute_streamed_dispatch_evidence(7, 15, 6, 5, &cached_spans, &mut evidence),
            6
        );
        assert_eq!(evidence, vec![0, 8, 7, 0, 0, 3, 3, 0]);
    }

    fn mgs_presentation_test_evidence(
        selected_splats: &[u64],
    ) -> Arc<GaussianPresentationAttemptEvidence> {
        #[cfg(feature = "3dgs-sog")]
        let evidence = GaussianPresentationAttemptEvidence::with_precomputed_selected_splats(
            vec![0; selected_splats.len()],
            selected_splats.len(),
        );
        #[cfg(not(feature = "3dgs-sog"))]
        let evidence =
            GaussianPresentationAttemptEvidence::with_region_count(selected_splats.len());
        evidence
            .submitted_selected_splats
            .lock()
            .copy_from_slice(selected_splats);
        Arc::new(evidence)
    }

    #[test]
    fn radial_view_coverage_publishes_only_successful_drawn_low_cardinality_aggregates() {
        let handle = GaussianAssetHandle::default();
        let instance = NodeHandle::from(slotmap::KeyData::from_ffi(41));
        let region = |evidence_index, rect_min, rect_max, radial_min, radial_max, scale| {
            GaussianRadialRegionViewSubmission {
                handle,
                source_identity: 43,
                instance,
                presentation_identity: 47,
                end_radius: 50.0,
                viewport: [1000, 500],
                perspective: true,
                rect_min,
                rect_max,
                radial_min,
                radial_max,
                radial_pixels_per_source_unit: scale,
                confidence: GaussianRadialViewCoverageConfidence::High,
                evidence_index,
            }
        };
        let submission = |frame, camera_cut, selected: &[u64]| GaussianPresentationSubmission {
            submitted_frame: frame,
            scene_id: 31,
            camera_id: 37,
            camera_cut,
            sources: Arc::default(),
            regions: Arc::default(),
            radial_view_regions: vec![
                region(0, [0.0, 0.0], [100.0, 100.0], 1.0, 2.0, 10.0),
                region(1, [100.0, 0.0], [200.0, 100.0], 2.0, 4.0, 20.0),
            ]
            .into(),
            #[cfg(feature = "3dgs-sog")]
            streamed_instances: Arc::default(),
            #[cfg(feature = "3dgs-sog")]
            streamed_region_replays: Arc::default(),
            evidence: mgs_presentation_test_evidence(selected),
        };

        let feature = GaussianSplattingFeature::new();
        let unsubmitted = submission(10, false, &[5, 7]);
        assert!(feature.radial_view_coverage_stats().is_empty());

        let commit = feature.workset_commit_handle();
        commit.commit_presentation(&submission(11, false, &[5, 0]));
        let one = feature.radial_view_coverage_stats();
        assert_eq!(one.submitted_frame(), 11);
        assert_eq!(one.views().len(), 1);
        assert_eq!(one.views()[0].contributing_region_instances(), 1);
        assert_eq!(
            one.views()[0].confidence(),
            GaussianRadialViewCoverageConfidence::Low
        );

        commit.commit_presentation(&submission(12, true, &[5, 7]));
        let two = feature.radial_view_coverage_stats();
        assert_eq!(two.submitted_frame(), 12);
        assert!(two.camera_cut());
        assert_eq!(two.views().len(), 1);
        let view = two.views()[0];
        assert_eq!(view.handle(), handle);
        assert_eq!(view.source_identity(), 43);
        assert_eq!(view.instance(), instance);
        assert_eq!(view.presentation_identity(), 47);
        assert_eq!(view.viewport(), [1000, 500]);
        assert_eq!(view.contributing_region_instances(), 2);
        assert_eq!(view.visible_radial_span().to_bits(), 3.0_f32.to_bits());
        assert_eq!(
            view.projected_area_physical_pixels().to_bits(),
            20_000.0_f32.to_bits()
        );
        assert_eq!(
            view.confidence(),
            GaussianRadialViewCoverageConfidence::High
        );
        assert!(
            (10.0..20.0).contains(&view.radial_pixels_per_source_unit()),
            "selected-splat-weighted geometric scale must remain between contributors"
        );
        drop(unsubmitted);
    }

    #[test]
    fn mgs_offscreen_fine_candidate_closes_on_visible_active_without_losing_history() {
        let visible = GaussianStreamBounds::new([-1.0, -1.0, -11.0], [1.0, 1.0, -9.0]).unwrap();
        let behind = GaussianStreamBounds::new([-1.0, -1.0, 9.0], [1.0, 1.0, 11.0]).unwrap();
        let region = GaussianStreamBounds::new([-1.0, -1.0, -11.0], [1.0, 1.0, 11.0]).unwrap();
        let stream = mgs_visibility_test_stream(behind, visible, region);
        let fine = GaussianRepresentationId::new(0);
        let coarse = GaussianRepresentationId::new(1);
        let temporal_camera_desired = Some(fine);
        let mut desired = temporal_camera_desired;
        let mut transition = temporal_camera_desired;

        assert!(myth_stream_reconcile_visible_active(
            Some(coarse),
            true,
            false,
            fine,
            false,
            &mut desired,
            &mut transition,
        ));
        assert_eq!(desired, Some(coarse));
        assert_eq!(transition, Some(coarse));
        assert!(!mgs_target_requires_request(Some(coarse), None, transition,));
        assert_eq!(
            myth_stream_region_reference_count(&stream, GaussianRegionId::new(0), desired),
            2,
            "the reference domain must use the retained active tier, not the off-screen fine tier",
        );

        let mut next_desired = temporal_camera_desired;
        let mut next_transition = temporal_camera_desired;
        assert!(!myth_stream_reconcile_visible_active(
            Some(coarse),
            true,
            true,
            fine,
            true,
            &mut next_desired,
            &mut next_transition,
        ));
        assert_eq!(next_desired, Some(fine));
        assert_eq!(next_transition, Some(fine));

        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let key = MythStreamedGaussianInstanceKey {
            scene_id: 101,
            camera_id: 103,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(107)),
            handle,
            source_identity: 109,
        };
        let feature = GaussianSplattingFeature::new();
        feature.mgs_instances.lock().instances.insert(
            key,
            MythStreamedGaussianInstanceState {
                incarnation: 113,
                regions: vec![MythStreamedLogicalRegionState::default()],
                hysteresis_identity: mgs_test_hysteresis_identity(),
                last_seen_epoch: 0,
            },
        );
        let coarse_key = GaussianStreamingRepresentationKey::new(1, 1);
        let submission = |frame: u64, recovering: bool| GaussianPresentationSubmission {
            submitted_frame: frame,
            scene_id: key.scene_id,
            camera_id: key.camera_id,
            camera_cut: false,
            sources: vec![GaussianStreamingSourceSubmission {
                handle,
                source_identity: key.source_identity,
                kind: GaussianStreamingSourceKind::MythGaussianStream,
                region_start: 0,
                region_count: 1,
            }]
            .into(),
            regions: vec![GaussianStreamingRegionSubmission {
                source_index: 0,
                timeline_key: GaussianPresentationTimelineKey {
                    scene_id: key.scene_id,
                    camera_id: key.camera_id,
                    node_handle: key.node_handle,
                    handle,
                    source_identity: key.source_identity,
                    incarnation: 113,
                    region: GaussianStreamingRegionKey::Spatial(0),
                },
                lod_constraint: GaussianLodConstraint::Progressive,
                authored_representation_count: 2,
                active: (!recovering).then_some(coarse_key),
                desired: Some(coarse_key),
                transition_target: recovering.then_some(coarse_key),
                transition_cpu_ready: recovering,
                transition_page_keys: Arc::default(),
                desired_cpu_ready: true,
                desired_uses_active_page_keys: !recovering,
                active_page_keys: Arc::default(),
                desired_page_keys: Arc::default(),
                recovering,
                evidence_index: 0,
                #[cfg(feature = "3dgs-sog")]
                streamed_instance_index: u32::MAX,
                #[cfg(feature = "3dgs-sog")]
                streamed_region_index: u32::MAX,
            }]
            .into(),
            radial_view_regions: Arc::default(),
            #[cfg(feature = "3dgs-sog")]
            streamed_instances: Arc::default(),
            #[cfg(feature = "3dgs-sog")]
            streamed_region_replays: Arc::default(),
            evidence: mgs_presentation_test_evidence(&[u64::from(!recovering) * 2]),
        };

        let commit = feature.workset_commit_handle();
        commit.commit_presentation(&submission(127, false));
        let settled = feature.presentation_stats();
        assert_eq!(settled.sources()[0].demanded_region_instances(), 1);
        assert_eq!(settled.sources()[0].cpu_ready_region_instances(), 1);
        assert_eq!(settled.sources()[0].gpu_resident_region_instances(), 1);
        assert_eq!(settled.sources()[0].draw_submitted_region_instances(), 1);
        assert!(settled.sources()[0].lod_settled());
        assert_eq!(settled.regions()[0].desired(), Some(coarse_key));
        assert_eq!(settled.regions()[0].transition_target(), None);
        assert!(settled.regions()[0].desired_cpu_ready());
        assert!(settled.regions()[0].desired_gpu_resident());
        assert!(settled.regions()[0].lod_settled());

        commit.commit_presentation(&submission(131, true));
        let recovery = feature.presentation_stats();
        assert!(
            !recovery.regions.is_materialized_for_test(),
            "a source recovery query must not materialize per-Region telemetry"
        );
        assert_eq!(recovery.sources()[0].recovering_region_instances(), 1);
        assert!(recovery.sources()[0].is_recovering());
        assert!(
            !recovery.regions.is_materialized_for_test(),
            "the allocation-free recovery aggregate must preserve deferred Region telemetry"
        );
        assert!(recovery.regions()[0].recovering());
        assert!(!recovery.regions()[0].lod_settled());
        assert!(!recovery.sources()[0].lod_settled());
    }

    #[test]
    fn mgs_dense_presentation_is_lazy_and_uses_no_region_timeline_hash() {
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let key = MythStreamedGaussianInstanceKey {
            scene_id: 31,
            camera_id: 37,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(41)),
            handle,
            source_identity: 43,
        };
        let feature = GaussianSplattingFeature::new();
        feature.mgs_instances.lock().instances.insert(
            key,
            MythStreamedGaussianInstanceState {
                incarnation: 47,
                regions: vec![MythStreamedLogicalRegionState::default(); 2],
                hysteresis_identity: mgs_test_hysteresis_identity(),
                last_seen_epoch: 0,
            },
        );
        let representation = GaussianStreamingRepresentationKey::new(0, 0);
        let submission = |frame, selected_splats: &[u64]| {
            let regions = (0..2)
                .map(|region_index| GaussianStreamingRegionSubmission {
                    source_index: 0,
                    timeline_key: GaussianPresentationTimelineKey {
                        scene_id: key.scene_id,
                        camera_id: key.camera_id,
                        node_handle: key.node_handle,
                        handle: key.handle,
                        source_identity: key.source_identity,
                        incarnation: 47,
                        region: GaussianStreamingRegionKey::Spatial(region_index),
                    },
                    lod_constraint: GaussianLodConstraint::Adaptive,
                    authored_representation_count: 1,
                    active: Some(representation),
                    desired: Some(representation),
                    transition_target: None,
                    transition_cpu_ready: false,
                    transition_page_keys: Arc::default(),
                    desired_cpu_ready: true,
                    desired_uses_active_page_keys: true,
                    active_page_keys: Arc::default(),
                    desired_page_keys: Arc::default(),
                    recovering: false,
                    evidence_index: region_index,
                    #[cfg(feature = "3dgs-sog")]
                    streamed_instance_index: u32::MAX,
                    #[cfg(feature = "3dgs-sog")]
                    streamed_region_index: u32::MAX,
                })
                .collect::<Vec<_>>();
            GaussianPresentationSubmission {
                submitted_frame: frame,
                scene_id: key.scene_id,
                camera_id: key.camera_id,
                camera_cut: false,
                sources: vec![GaussianStreamingSourceSubmission {
                    handle,
                    source_identity: key.source_identity,
                    kind: GaussianStreamingSourceKind::MythGaussianStream,
                    region_start: 0,
                    region_count: 2,
                }]
                .into(),
                regions: regions.into(),
                radial_view_regions: Arc::default(),
                #[cfg(feature = "3dgs-sog")]
                streamed_instances: Arc::default(),
                #[cfg(feature = "3dgs-sog")]
                streamed_region_replays: Arc::default(),
                evidence: mgs_presentation_test_evidence(selected_splats),
            }
        };

        let commit = feature.workset_commit_handle();
        commit.commit_presentation(&submission(10, &[9, 0]));
        let first = feature.presentation_stats();
        assert!(!first.regions.is_materialized_for_test());
        assert!(
            feature
                .submitted_worksets
                .lock()
                .presentation_timelines
                .is_empty(),
            "production MGS commits must not populate the generic per-Region hash"
        );
        assert_eq!(first.sources()[0].submitted_selected_splats(), 9);
        assert_eq!(first.regions()[0].first_draw_submitted_frame(), Some(10));
        assert_eq!(first.regions()[1].first_draw_submitted_frame(), None);

        commit.commit_presentation(&submission(11, &[0, 7]));
        let second = feature.presentation_stats();
        assert!(!second.regions.is_materialized_for_test());
        assert_eq!(second.regions()[0].first_draw_submitted_frame(), Some(10));
        assert_eq!(second.regions()[1].first_draw_submitted_frame(), Some(11));
        let logical = feature.mgs_instances.lock();
        let instance = &logical.instances[&key];
        assert_eq!(instance.regions[0].first_draw_submitted_frame, Some(10));
        assert_eq!(instance.regions[1].first_draw_submitted_frame, Some(11));
        drop(logical);

        let expired = 11 + MGS_INSTANCE_STATE_TTL_FRAMES + 1;
        commit.commit_presentation(&submission(expired, &[0, 0]));
        assert_eq!(
            feature.presentation_stats().regions()[0].first_draw_submitted_frame(),
            None
        );
        assert_eq!(
            feature.presentation_stats().regions()[1].first_draw_submitted_frame(),
            None
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn mixed_mgs_ssog_commit_stays_dense_lazy_and_exact() {
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let mgs_key = MythStreamedGaussianInstanceKey {
            scene_id: 53,
            camera_id: 59,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(61)),
            handle,
            source_identity: 67,
        };
        let ssog_key = StreamedGaussianInstanceKey {
            scene_id: mgs_key.scene_id,
            camera_id: mgs_key.camera_id,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(71)),
            handle,
            source_identity: 73,
        };
        let feature = GaussianSplattingFeature::new();
        feature.mgs_instances.lock().instances.insert(
            mgs_key,
            MythStreamedGaussianInstanceState {
                incarnation: 79,
                regions: vec![MythStreamedLogicalRegionState::default()],
                hysteresis_identity: mgs_test_hysteresis_identity(),
                last_seen_epoch: 0,
            },
        );
        let representation = GaussianStreamingRepresentationKey::new(0, 0);
        let direct = GaussianStreamingRegionSubmission {
            source_index: 0,
            timeline_key: GaussianPresentationTimelineKey {
                scene_id: mgs_key.scene_id,
                camera_id: mgs_key.camera_id,
                node_handle: mgs_key.node_handle,
                handle,
                source_identity: mgs_key.source_identity,
                incarnation: 79,
                region: GaussianStreamingRegionKey::Spatial(0),
            },
            lod_constraint: GaussianLodConstraint::Adaptive,
            authored_representation_count: 1,
            active: Some(representation),
            desired: Some(representation),
            transition_target: None,
            transition_cpu_ready: false,
            transition_page_keys: Arc::default(),
            desired_cpu_ready: true,
            desired_uses_active_page_keys: true,
            active_page_keys: Arc::default(),
            desired_page_keys: Arc::default(),
            recovering: false,
            evidence_index: 0,
            streamed_instance_index: u32::MAX,
            streamed_region_index: u32::MAX,
        };
        let ssog_regions: Arc<[GaussianStreamedRegionSubmission]> =
            vec![GaussianStreamedRegionSubmission {
                streamed_region_index: 1,
                authored_representation_count: 1,
                active: None,
                desired: None,
                transition_target: None,
                recovering: false,
            }]
            .into();
        let replay = GaussianStreamingRegionReplay {
            source_index: 1,
            evidence_base: 1,
            streamed_instance_index: 0,
            instance_key: ssog_key,
            committed_plan_revision: 0,
            committed_state_live: false,
            cache_revision: 0,
            resident_page_keys: Arc::default(),
            lod_constraint: GaussianLodConstraint::Adaptive,
            snapshot: None,
            lod_levels: 1,
            regions: ssog_regions,
        };
        let evidence = Arc::new(
            GaussianPresentationAttemptEvidence::with_precomputed_selected_splats(vec![0, 3], 1),
        );
        evidence.submitted_selected_splats.lock()[0] = 5;
        let submission = GaussianPresentationSubmission {
            submitted_frame: 83,
            scene_id: mgs_key.scene_id,
            camera_id: mgs_key.camera_id,
            camera_cut: false,
            sources: vec![
                GaussianStreamingSourceSubmission {
                    handle,
                    source_identity: mgs_key.source_identity,
                    kind: GaussianStreamingSourceKind::MythGaussianStream,
                    region_start: 0,
                    region_count: 1,
                },
                GaussianStreamingSourceSubmission {
                    handle,
                    source_identity: ssog_key.source_identity,
                    kind: GaussianStreamingSourceKind::StreamedSog,
                    region_start: 1,
                    region_count: 1,
                },
            ]
            .into(),
            regions: vec![direct].into(),
            radial_view_regions: Arc::default(),
            streamed_instances: vec![GaussianStreamedInstanceSubmission {
                key: ssog_key,
                region_count: 2,
            }]
            .into(),
            streamed_region_replays: vec![replay].into(),
            evidence,
        };

        let mut malformed = submission.clone();
        malformed.evidence = Arc::new(GaussianPresentationAttemptEvidence::with_region_count(1));
        assert!(
            !dense_streaming_presentation_topology_is_complete(&malformed),
            "SSOG Regions require complete precomputed selection evidence"
        );

        feature
            .workset_commit_handle()
            .commit_presentation(&submission);
        let stats = feature.presentation_stats();
        assert!(!stats.regions.is_materialized_for_test());
        assert_eq!(
            stats
                .sources()
                .iter()
                .map(|source| source.submitted_selected_splats())
                .collect::<Vec<_>>(),
            vec![5, 3]
        );
        assert_eq!(
            stats
                .regions()
                .iter()
                .map(|region| (region.source_index(), region.submitted_selected_splats()))
                .collect::<Vec<_>>(),
            vec![(0, 5), (1, 3)]
        );
        let committed = feature.submitted_worksets.lock();
        assert!(committed.presentation_timelines.is_empty());
        assert!(
            committed.streamed_presentation_replay.is_none(),
            "mixed commits must not reuse a pure-SSOG public snapshot"
        );
        assert!(
            committed
                .streamed_committed_instances
                .contains_key(&ssog_key)
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_dense_commit_is_submission_transactional_and_expires_per_region() {
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let key = StreamedGaussianInstanceKey {
            scene_id: 7,
            camera_id: 11,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(3)),
            handle,
            source_identity: 13,
        };
        let timeline_key = GaussianPresentationTimelineKey {
            scene_id: key.scene_id,
            camera_id: key.camera_id,
            node_handle: key.node_handle,
            handle: key.handle,
            source_identity: key.source_identity,
            incarnation: 0,
            region: GaussianStreamingRegionKey::Spatial(0),
        };
        let representation = GaussianStreamingRepresentationKey::new(0, 0);
        let submission =
            |frame, selected_splats, transition_target| GaussianPresentationSubmission {
                submitted_frame: frame,
                scene_id: key.scene_id,
                camera_id: key.camera_id,
                camera_cut: false,
                sources: vec![GaussianStreamingSourceSubmission {
                    handle,
                    source_identity: key.source_identity,
                    kind: GaussianStreamingSourceKind::StreamedSog,
                    region_start: 0,
                    region_count: 1,
                }]
                .into(),
                regions: vec![GaussianStreamingRegionSubmission {
                    source_index: 0,
                    timeline_key,
                    lod_constraint: GaussianLodConstraint::Adaptive,
                    authored_representation_count: 2,
                    active: Some(representation),
                    desired: Some(representation),
                    transition_target,
                    transition_cpu_ready: transition_target.is_some(),
                    transition_page_keys: Arc::default(),
                    desired_cpu_ready: true,
                    desired_uses_active_page_keys: true,
                    active_page_keys: Arc::default(),
                    desired_page_keys: Arc::default(),
                    recovering: false,
                    evidence_index: 0,
                    streamed_instance_index: 0,
                    streamed_region_index: 1,
                }]
                .into(),
                radial_view_regions: Arc::default(),
                streamed_instances: vec![GaussianStreamedInstanceSubmission {
                    key,
                    region_count: 2,
                }]
                .into(),
                streamed_region_replays: Arc::default(),
                evidence: Arc::new(
                    GaussianPresentationAttemptEvidence::with_precomputed_selected_splats(
                        vec![selected_splats],
                        0,
                    ),
                ),
            };

        let feature = GaussianSplattingFeature::new();
        let commit = feature.workset_commit_handle();
        let unsubmitted = submission(10, 1, Some(representation));
        assert!(
            feature
                .submitted_worksets
                .lock()
                .streamed_committed_instances
                .is_empty(),
            "building an abandoned submission must not publish dense state"
        );

        commit.commit_presentation(&unsubmitted);
        let first = feature.presentation_stats();
        assert_eq!(first.regions()[0].first_draw_submitted_frame(), Some(10));
        let committed = feature.submitted_worksets.lock();
        let instance = &committed.streamed_committed_instances[&key];
        let region = &instance.regions[1];
        assert_eq!(region.target, Some(representation));
        assert!(region.gpu_resident);
        assert_eq!(instance.plan_revision, 1);
        drop(committed);

        commit.commit_presentation(&submission(11, 0, Some(representation)));
        assert_eq!(
            feature
                .submitted_worksets
                .lock()
                .streamed_committed_instances[&key]
                .plan_revision,
            1,
            "last-seen and first-draw bookkeeping must not invalidate a physical plan"
        );

        commit.commit_presentation(&submission(12, 0, None));
        assert_eq!(
            feature
                .submitted_worksets
                .lock()
                .streamed_committed_instances[&key]
                .plan_revision,
            2,
            "a committed transition change must invalidate the physical plan"
        );
        assert_eq!(
            feature.presentation_stats().regions()[0].first_draw_submitted_frame(),
            Some(10),
            "a live dense Region retains its first submitted draw"
        );

        let expired_frame = 12 + STREAMED_INSTANCE_STATE_TTL_FRAMES + 1;
        commit.commit_presentation(&submission(expired_frame, 0, None));
        assert_eq!(
            feature.presentation_stats().regions()[0].first_draw_submitted_frame(),
            None,
            "a Region returning after TTL starts a fresh presentation lifecycle"
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_commit_replay_is_exact_transactional_and_preserves_lazy_lifecycles() {
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let key = StreamedGaussianInstanceKey {
            scene_id: 17,
            camera_id: 19,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(23)),
            handle,
            source_identity: 29,
        };
        let regions: Arc<[GaussianStreamedRegionSubmission]> =
            vec![GaussianStreamedRegionSubmission {
                streamed_region_index: 1,
                authored_representation_count: 2,
                active: None,
                desired: None,
                transition_target: None,
                recovering: true,
            }]
            .into();
        let submission = |frame, selected_splats, plan_revision, committed_state_live| {
            let cached = CachedStreamedPhysicalPlan {
                key: CachedStreamedPhysicalPlanKey {
                    evaluation_frame_epoch: 31,
                    source_identity: key.source_identity,
                    cache_revision: 37,
                    resident_page_keys: Arc::default(),
                    committed_plan_revision: plan_revision,
                    committed_state_live,
                },
                regions: Arc::clone(&regions),
                pages: Arc::default(),
                chunk_demands: Arc::default(),
                num_points: 0,
            };
            GaussianPresentationSubmission {
                submitted_frame: frame,
                scene_id: key.scene_id,
                camera_id: key.camera_id,
                camera_cut: false,
                sources: vec![GaussianStreamingSourceSubmission {
                    handle,
                    source_identity: key.source_identity,
                    kind: GaussianStreamingSourceKind::StreamedSog,
                    region_start: 0,
                    region_count: 1,
                }]
                .into(),
                regions: Arc::default(),
                radial_view_regions: Arc::default(),
                streamed_instances: vec![GaussianStreamedInstanceSubmission {
                    key,
                    region_count: 2,
                }]
                .into(),
                streamed_region_replays: vec![cached_streamed_region_replay(
                    &cached,
                    0,
                    0,
                    0,
                    key,
                    GaussianLodConstraint::Adaptive,
                    None,
                )]
                .into(),
                evidence: Arc::new(
                    GaussianPresentationAttemptEvidence::with_precomputed_selected_splats(
                        vec![selected_splats],
                        0,
                    ),
                ),
            }
        };

        let feature = GaussianSplattingFeature::new();
        let commit = feature.workset_commit_handle();
        commit.commit_presentation(&submission(10, 1, 0, false));
        let first = feature.presentation_stats();
        assert!(
            !first.regions.is_materialized_for_test(),
            "the dense SSOG commit must not eagerly expand public Region records"
        );
        let first_clone = first.clone();
        assert_eq!(first_clone.sources().len(), 1);
        assert!(!first_clone.is_empty());
        assert!(
            !first.regions.is_materialized_for_test(),
            "source/header access and cloning must preserve deferred Region telemetry"
        );
        assert_eq!(first.regions()[0].first_draw_submitted_frame(), Some(10));
        assert!(
            !feature.presentation_stats().regions()[0].recovering(),
            "the first submitted draw has no prior lifecycle to recover"
        );
        assert_eq!(
            feature
                .submitted_worksets
                .lock()
                .streamed_committed_instances[&key]
                .plan_revision,
            0
        );

        // The first plan authored against committed revision 1 establishes
        // the exact replay signature. The following identical submission can
        // retain both immutable public-stat vectors.
        commit.commit_presentation(&submission(11, 1, 0, true));
        let stable_base = feature.presentation_stats();
        assert!(
            !stable_base.regions.is_materialized_for_test(),
            "the post-first-draw compact commit must remain deferred"
        );
        commit.commit_presentation(&submission(12, 1, 0, true));
        let stable_replay = feature.presentation_stats();
        assert_eq!(stable_replay.submitted_frame(), 12);
        assert!(Arc::ptr_eq(&stable_base.regions, &stable_replay.regions));
        assert!(Arc::ptr_eq(&stable_base.sources, &stable_replay.sources));
        assert!(
            !stable_replay.regions.is_materialized_for_test(),
            "an exact replay must preserve an unqueried lazy Region store"
        );
        assert!(
            stable_replay.regions()[0].recovering(),
            "the post-first-draw lifecycle must be recomputed before caching stats"
        );
        {
            let committed = feature.submitted_worksets.lock();
            let instance = &committed.streamed_committed_instances[&key];
            assert_eq!(instance.regions[1].last_seen_frame, 11);
            assert_eq!(
                committed_streamed_region_last_seen_frame(instance, 1),
                12,
                "stable replay freshness must advance without a dense Region fill"
            );
            assert_eq!(instance.plan_revision, 0);
        }

        let exact = submission(13, 1, 0, true);
        let cached_fingerprint = feature
            .submitted_worksets
            .lock()
            .streamed_presentation_replay
            .clone()
            .expect("stable SSOG presentation fingerprint must exist");
        assert!(streamed_presentation_replay_matches(
            &cached_fingerprint,
            &exact,
            &[None]
        ));

        let mut cache_changed = exact.clone();
        let mut replay = cache_changed.streamed_region_replays[0].clone();
        replay.cache_revision = replay.cache_revision.saturating_add(1);
        cache_changed.streamed_region_replays = vec![replay].into();
        assert!(
            !streamed_presentation_replay_matches(&cached_fingerprint, &cache_changed, &[None]),
            "a CPU payload-cache revision must invalidate public readiness replay"
        );

        let mut constraint_changed = exact;
        let mut replay = constraint_changed.streamed_region_replays[0].clone();
        replay.lod_constraint = GaussianLodConstraint::CoarsestOnly;
        constraint_changed.streamed_region_replays = vec![replay].into();
        assert!(
            !streamed_presentation_replay_matches(
                &cached_fingerprint,
                &constraint_changed,
                &[None]
            ),
            "an LOD constraint change must invalidate public phase replay"
        );
        commit.commit_presentation(&constraint_changed);
        let constraint_stats = feature.presentation_stats();
        assert!(!Arc::ptr_eq(
            &stable_replay.regions,
            &constraint_stats.regions
        ));
        assert_eq!(
            constraint_stats.regions()[0].lod_constraint(),
            GaussianLodConstraint::CoarsestOnly
        );

        // Building a graph attempt is not a publication boundary.
        let _aborted = submission(14, 2, 0, true);
        assert_eq!(feature.presentation_stats().submitted_frame(), 13);
        assert_eq!(
            committed_streamed_region_last_seen_frame(
                &feature
                    .submitted_worksets
                    .lock()
                    .streamed_committed_instances[&key],
                1,
            ),
            13
        );

        // A workset/evidence change must take the slow path, materialize lazy
        // freshness, and publish exact Region and source aggregates.
        commit.commit_presentation(&submission(14, 2, 0, true));
        let changed = feature.presentation_stats();
        assert!(!Arc::ptr_eq(&stable_replay.regions, &changed.regions));
        assert_eq!(changed.regions()[0].submitted_selected_splats(), 2);
        assert_eq!(changed.sources()[0].submitted_selected_splats(), 2);
        assert_eq!(changed.regions()[0].first_draw_submitted_frame(), Some(10));
        {
            let committed = feature.submitted_worksets.lock();
            let instance = &committed.streamed_committed_instances[&key];
            assert_eq!(instance.regions[1].last_seen_frame, 14);
            assert!(instance.replay_freshness.is_none());
            assert_eq!(instance.plan_revision, 0);
        }

        // A physical-plan rebuild gets a fresh Region Arc even when its
        // current values happen to compare equal. Pointer identity is the
        // cache-revision token, so it must force one exact slow publication.
        let mut rebuilt_submission = submission(15, 2, 0, true);
        let mut rebuilt_replay = rebuilt_submission.streamed_region_replays[0].clone();
        rebuilt_replay.regions = regions.iter().cloned().collect::<Vec<_>>().into();
        rebuilt_submission.streamed_region_replays = vec![rebuilt_replay].into();
        commit.commit_presentation(&rebuilt_submission);
        let rebuilt = feature.presentation_stats();
        assert!(!Arc::ptr_eq(&changed.regions, &rebuilt.regions));
        assert_eq!(rebuilt.regions()[0].submitted_selected_splats(), 2);
        assert_eq!(rebuilt.regions()[0].first_draw_submitted_frame(), Some(10));

        let expired_frame = 15 + STREAMED_INSTANCE_STATE_TTL_FRAMES + 1;
        commit.commit_presentation(&submission(expired_frame, 2, 0, false));
        assert_eq!(
            feature.presentation_stats().regions()[0].first_draw_submitted_frame(),
            Some(expired_frame),
            "TTL expiry must start a new first-draw lifecycle instead of replaying stale stats"
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn ssog_commit_replay_rejects_residency_membership_changes() {
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_cloud());
        let page = |index| GaussianSourcePageKey::from(GaussianPageId::new(index));
        let replay = GaussianStreamingRegionReplay {
            source_index: 0,
            evidence_base: 0,
            streamed_instance_index: 0,
            instance_key: StreamedGaussianInstanceKey {
                scene_id: 1,
                camera_id: 2,
                node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(3)),
                handle,
                source_identity: 4,
            },
            committed_plan_revision: 7,
            committed_state_live: true,
            cache_revision: 11,
            resident_page_keys: vec![page(3), page(5)].into(),
            lod_constraint: GaussianLodConstraint::Adaptive,
            snapshot: None,
            lod_levels: 0,
            regions: Arc::default(),
        };
        assert!(streamed_replay_source_membership_matches(
            &replay,
            &[Some(vec![page(3), page(5)].into())]
        ));
        assert!(
            !streamed_replay_source_membership_matches(
                &replay,
                &[Some(vec![page(3), page(5), page(7)].into())]
            ),
            "a Page publish must force exact residency/stat recomputation"
        );
        assert!(
            !streamed_replay_source_membership_matches(&replay, &[Some(vec![page(3)].into())]),
            "a Page eviction must force exact residency/stat recomputation"
        );
    }

    #[test]
    fn mgs_segment_merge_preserves_non_contiguous_representation_offsets() {
        let page = |source_start, representation_offset| MythStreamedPagePlan {
            page_index: 0,
            source_page_key: GaussianSourcePageKey::from(GaussianPageId::new(3)),
            point_count: 64,
            source_start,
            source_count: 10,
            source_kind: GaussianSourceKind::MythPackedV1,
            reference_offset: 0,
            reference_count: 64,
            representation_offset,
            representation_count: 64,
            streaming_region_index: u32::MAX,
        };

        let contiguous = merge_myth_stream_segments(vec![page(0, 0), page(10, 10)]);
        assert_eq!(contiguous.len(), 1);
        assert_eq!(contiguous[0].source_count, 20);

        let hole = merge_myth_stream_segments(vec![page(0, 0), page(10, 20)]);
        assert_eq!(hole.len(), 2);

        let exact_overlap = merge_myth_stream_segments(vec![page(0, 20), page(0, 0)]);
        assert_eq!(exact_overlap.len(), 1);
        assert_eq!(exact_overlap[0].source_count, 10);
        assert_eq!(exact_overlap[0].representation_offset, 0);

        let partial_overlap = merge_myth_stream_segments(vec![page(0, 0), page(5, 20)]);
        assert_eq!(partial_overlap.len(), 2);
        assert_eq!(partial_overlap[0].source_start, 0);
        assert_eq!(partial_overlap[0].source_count, 10);
        assert_eq!(partial_overlap[1].source_start, 10);
        assert_eq!(partial_overlap[1].source_count, 5);
        assert_eq!(partial_overlap[1].representation_offset, 25);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_hysteresis_history_survives_an_unchanged_selection_contract() {
        let fixture = mgs_commit_test_fixture();
        let feature = GaussianSplattingFeature::new();
        let key = mgs_commit_test_key(&fixture, 8, 1);
        let identity = mgs_test_hysteresis_identity();
        let desired = [
            Some(GaussianRepresentationId::new(0)),
            Some(GaussianRepresentationId::new(1)),
        ];

        let (incarnation, _, initial) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 1, identity);
        assert_eq!(initial, [None, None]);
        assert!(record_myth_stream_temporal_desired(
            &feature.mgs_instances,
            key,
            incarnation,
            identity,
            &desired,
        ));
        let (same_incarnation, _, retained) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 2, identity);
        assert_eq!(same_incarnation, incarnation);
        assert_eq!(retained, desired);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_hysteresis_history_resets_on_constraint_change_without_dropping_active() {
        let fixture = mgs_commit_test_fixture();
        let feature = GaussianSplattingFeature::new();
        let key = mgs_commit_test_key(&fixture, 9, 1);
        let policy = GaussianLodPolicy::default();
        let coarsest =
            MythStreamHysteresisIdentity::new(GaussianLodConstraint::CoarsestOnly, policy);
        let adaptive = MythStreamHysteresisIdentity::new(GaussianLodConstraint::Adaptive, policy);
        let coarse = GaussianRepresentationId::new(2);

        let (incarnation, _, _) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 1, coarsest);
        assert!(record_myth_stream_temporal_desired(
            &feature.mgs_instances,
            key,
            incarnation,
            coarsest,
            &[None, Some(coarse)],
        ));
        feature
            .mgs_instances
            .lock()
            .instances
            .get_mut(&key)
            .expect("constraint-history test instance must remain observed")
            .regions[1]
            .active = Some(mgs_test_logical_representation(1, coarse, &fixture.coarse));

        let (same_incarnation, active, history) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 2, adaptive);
        assert_eq!(same_incarnation, incarnation);
        assert_eq!(active, [None, Some(coarse)]);
        assert_eq!(history, [None, None]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_hysteresis_history_resets_on_target_or_preset_policy_change() {
        let fixture = mgs_commit_test_fixture();
        let feature = GaussianSplattingFeature::new();
        let key = mgs_commit_test_key(&fixture, 10, 1);
        let base_policy = GaussianLodPolicy::default();
        let base = MythStreamHysteresisIdentity::new(GaussianLodConstraint::Adaptive, base_policy);
        let coarse = Some(GaussianRepresentationId::new(2));
        let (incarnation, _, _) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 1, base);
        assert!(record_myth_stream_temporal_desired(
            &feature.mgs_instances,
            key,
            incarnation,
            base,
            &[None, coarse],
        ));

        let mut quality_policy = base_policy;
        quality_policy.target_error_pixels *= 2.0 / 3.0;
        quality_policy.fallback_lod_base_distance *= 1.5;
        quality_policy.fallback_lod_multiplier *= 1.5;
        let quality =
            MythStreamHysteresisIdentity::new(GaussianLodConstraint::Adaptive, quality_policy);
        let (_, _, after_preset) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 2, quality);
        assert_eq!(after_preset, [None, None]);
        assert!(record_myth_stream_temporal_desired(
            &feature.mgs_instances,
            key,
            incarnation,
            quality,
            &[None, coarse],
        ));

        quality_policy.projected_error_hysteresis_ratio *= 2.0;
        let changed_ratio =
            MythStreamHysteresisIdentity::new(GaussianLodConstraint::Adaptive, quality_policy);
        let (_, _, after_ratio) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 3, changed_ratio);
        assert_eq!(after_ratio, [None, None]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_hysteresis_history_resets_when_scene_budget_relaxes() {
        let fixture = mgs_commit_test_fixture();
        let feature = GaussianSplattingFeature::new();
        let key = mgs_commit_test_key(&fixture, 10, 2);
        let mut constrained_policy = GaussianLodPolicy::default();
        constrained_policy.scene_splat_budget = 2;
        let constrained =
            MythStreamHysteresisIdentity::new(GaussianLodConstraint::Adaptive, constrained_policy);
        let coarse = Some(GaussianRepresentationId::new(2));
        let (incarnation, _, _) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 1, constrained);
        assert!(record_myth_stream_temporal_desired(
            &feature.mgs_instances,
            key,
            incarnation,
            constrained,
            &[None, coarse],
        ));

        constrained_policy.scene_splat_budget = 0;
        let relaxed =
            MythStreamHysteresisIdentity::new(GaussianLodConstraint::Adaptive, constrained_policy);
        let (_, _, history) =
            observe_myth_stream_instance(&feature.mgs_instances, key, 2, 2, relaxed);
        assert_eq!(history, [None, None]);
        assert!(
            !record_myth_stream_temporal_desired(
                &feature.mgs_instances,
                key,
                incarnation,
                constrained,
                &[None, coarse],
            ),
            "an old budget contract must not overwrite relaxed-policy history"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_view_state_is_independent_per_instance_and_camera() {
        let fixture = mgs_commit_test_fixture();
        let feature = GaussianSplattingFeature::new();
        let instance_a = mgs_commit_test_key(&fixture, 11, 1);
        let instance_b = mgs_commit_test_key(&fixture, 11, 2);
        let camera_b = mgs_commit_test_key(&fixture, 12, 1);

        for key in [instance_a, instance_b, camera_b] {
            let (_, active, _) = observe_myth_stream_instance(
                &feature.mgs_instances,
                key,
                2,
                1,
                mgs_test_hysteresis_identity(),
            );
            assert_eq!(active, vec![None, None]);
        }
        let (instance_a_incarnation, _, _) = observe_myth_stream_instance(
            &feature.mgs_instances,
            instance_a,
            2,
            1,
            mgs_test_hysteresis_identity(),
        );
        assert!(record_myth_stream_temporal_desired(
            &feature.mgs_instances,
            instance_a,
            instance_a_incarnation,
            mgs_test_hysteresis_identity(),
            &[
                Some(GaussianRepresentationId::new(0)),
                Some(GaussianRepresentationId::new(1)),
            ],
        ));
        feature
            .mgs_instances
            .lock()
            .instances
            .get_mut(&instance_a)
            .expect("first MGS instance must remain observed")
            .regions[1]
            .active = Some(mgs_test_logical_representation(
            1,
            GaussianRepresentationId::new(1),
            &fixture.fine,
        ));

        let (_, active_a, desired_a) = observe_myth_stream_instance(
            &feature.mgs_instances,
            instance_a,
            2,
            2,
            mgs_test_hysteresis_identity(),
        );
        let (_, active_b, desired_b) = observe_myth_stream_instance(
            &feature.mgs_instances,
            instance_b,
            2,
            2,
            mgs_test_hysteresis_identity(),
        );
        let (_, other_camera, other_camera_desired) = observe_myth_stream_instance(
            &feature.mgs_instances,
            camera_b,
            2,
            2,
            mgs_test_hysteresis_identity(),
        );
        assert_eq!(active_a, vec![None, Some(GaussianRepresentationId::new(1))]);
        assert_eq!(active_b, vec![None, None]);
        assert_eq!(other_camera, vec![None, None]);
        assert_eq!(
            desired_a,
            vec![
                Some(GaussianRepresentationId::new(0)),
                Some(GaussianRepresentationId::new(1)),
            ]
        );
        assert_eq!(desired_b, vec![None, None]);
        assert_eq!(other_camera_desired, vec![None, None]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_target_updates_batch_regions_without_changing_demand_semantics() {
        let fixture = mgs_commit_test_fixture();
        let feature = GaussianSplattingFeature::new();
        let key = mgs_commit_test_key(&fixture, 16, 7);
        let (incarnation, _, _) = observe_myth_stream_instance(
            &feature.mgs_instances,
            key,
            2,
            1,
            mgs_test_hysteresis_identity(),
        );
        let updates = [
            MythStreamTargetUpdate {
                region: GaussianRegionId::new(0),
                target: Some(GaussianRepresentationId::new(1)),
                clear_active: false,
                visible_epoch: Some(0),
            },
            MythStreamTargetUpdate {
                region: GaussianRegionId::new(1),
                target: Some(GaussianRepresentationId::new(2)),
                clear_active: false,
                visible_epoch: Some(0),
            },
        ];
        let (regions, errors) = update_myth_stream_targets(
            &feature.mgs_instances,
            &fixture._assets,
            key,
            incarnation,
            2,
            &updates,
        );
        assert!(errors.is_empty(), "unexpected batch errors: {errors:?}");
        assert_eq!(
            regions
                .iter()
                .map(|region| region.target.as_ref().map(|target| target.representation))
                .collect::<Vec<_>>(),
            vec![
                Some(GaussianRepresentationId::new(1)),
                Some(GaussianRepresentationId::new(2)),
            ]
        );
        let tokens = regions
            .iter()
            .map(|region| region.target.as_ref().map(|target| target.demand.token()))
            .collect::<Vec<_>>();
        assert!(regions.iter().all(|region| {
            myth_stream_visibility_grace_retains(
                region.active.is_some() || region.target.is_some(),
                region.last_visible_epoch,
                24,
                24,
            )
        }));

        let refreshed_updates = updates.map(|mut update| {
            update.visible_epoch = Some(2);
            update
        });
        let (reused, errors) = update_myth_stream_targets(
            &feature.mgs_instances,
            &fixture._assets,
            key,
            incarnation,
            2,
            &refreshed_updates,
        );
        assert!(errors.is_empty(), "unexpected reuse errors: {errors:?}");
        assert_eq!(
            reused
                .iter()
                .map(|region| region.target.as_ref().map(|target| target.demand.token()))
                .collect::<Vec<_>>(),
            tokens,
            "an unchanged live target must retain its existing demand"
        );
        assert!(
            reused
                .iter()
                .all(|region| region.last_visible_epoch == Some(2)),
            "visible planning must refresh grace even when no request changes"
        );

        let (cleared, errors) = update_myth_stream_targets(
            &feature.mgs_instances,
            &fixture._assets,
            key,
            incarnation,
            2,
            &[MythStreamTargetUpdate {
                region: GaussianRegionId::new(0),
                target: None,
                clear_active: true,
                visible_epoch: None,
            }],
        );
        assert!(errors.is_empty(), "unexpected clear errors: {errors:?}");
        assert!(cleared[0].active.is_none());
        assert!(cleared[0].target.is_none());
        assert!(cleared[1].target.is_some());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_failed_target_retry_replaces_only_the_observed_lease() {
        let fixture = mgs_commit_test_fixture();
        let desired = Some(GaussianRepresentationId::new(1));
        assert!(!mgs_target_requires_request(
            None,
            Some((GaussianRepresentationId::new(1), false)),
            desired,
        ));
        assert!(mgs_target_requires_request(
            None,
            Some((GaussianRepresentationId::new(1), true)),
            desired,
        ));

        let observed = Some((17, fixture.fine.token()));
        assert!(mgs_target_install_window_is_current(observed, observed));
        assert!(!mgs_target_install_window_is_current(
            observed,
            Some((18, fixture.fine.token())),
        ));
        assert!(!mgs_target_install_window_is_current(
            observed,
            Some((17, fixture.coarse.token())),
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_target_commit_requires_matching_incarnation_generation_and_token() {
        let fixture = mgs_commit_test_fixture();
        let feature = GaussianSplattingFeature::new();
        let commit_handle = feature.workset_commit_handle();
        let key = mgs_commit_test_key(&fixture, 21, 3);
        let (incarnation, _, _) = observe_myth_stream_instance(
            &feature.mgs_instances,
            key,
            2,
            1,
            mgs_test_hysteresis_identity(),
        );
        let generation = 41;
        feature
            .mgs_instances
            .lock()
            .instances
            .get_mut(&key)
            .expect("MGS CAS instance must remain observed")
            .regions[1]
            .target = Some(mgs_test_logical_representation(
            generation,
            GaussianRepresentationId::new(1),
            &fixture.fine,
        ));

        let valid = mgs_test_target_commit(key, incarnation, 1, generation, &fixture.fine);
        let mut stale_incarnation = valid.clone();
        stale_incarnation.incarnation = incarnation + 1;
        assert_eq!(
            commit_handle.commit_mgs_targets(std::slice::from_ref(&stale_incarnation), &[true]),
            0
        );
        let mut stale_generation = valid.clone();
        stale_generation.generation = generation + 1;
        assert_eq!(
            commit_handle.commit_mgs_targets(std::slice::from_ref(&stale_generation), &[true]),
            0
        );
        let mut wrong_token = valid.clone();
        wrong_token.token = fixture.coarse.token();
        assert_eq!(
            commit_handle.commit_mgs_targets(std::slice::from_ref(&wrong_token), &[true]),
            0
        );
        {
            let logical = feature.mgs_instances.lock();
            let region = &logical.instances[&key].regions[1];
            assert!(region.active.is_none());
            assert!(region.target.is_some());
        }

        assert_eq!(
            commit_handle.commit_mgs_targets(std::slice::from_ref(&valid), &[true]),
            1
        );
        {
            let logical = feature.mgs_instances.lock();
            let region = &logical.instances[&key].regions[1];
            assert_eq!(
                region.active.as_ref().map(|active| active.representation),
                Some(GaussianRepresentationId::new(1))
            );
            assert!(region.target.is_none());
        }

        let replacement_generation = generation + 1;
        feature
            .mgs_instances
            .lock()
            .instances
            .get_mut(&key)
            .expect("MGS CAS instance must remain observed")
            .regions[1]
            .target = Some(mgs_test_logical_representation(
            replacement_generation,
            GaussianRepresentationId::new(2),
            &fixture.coarse,
        ));
        let stale_after_reset =
            mgs_test_target_commit(key, incarnation, 1, replacement_generation, &fixture.coarse);
        let (replacement_incarnation, active, _) = observe_myth_stream_instance(
            &feature.mgs_instances,
            key,
            3,
            2,
            mgs_test_hysteresis_identity(),
        );
        assert_ne!(replacement_incarnation, incarnation);
        assert_eq!(active, vec![None, None, None]);
        assert_eq!(
            commit_handle.commit_mgs_targets(std::slice::from_ref(&stale_after_reset), &[true]),
            0
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mgs_region_commits_are_independent() {
        let fixture = mgs_commit_test_fixture();
        let feature = GaussianSplattingFeature::new();
        let commit_handle = feature.workset_commit_handle();
        let key = mgs_commit_test_key(&fixture, 31, 4);
        let (incarnation, _, _) = observe_myth_stream_instance(
            &feature.mgs_instances,
            key,
            2,
            1,
            mgs_test_hysteresis_identity(),
        );
        {
            let mut logical = feature.mgs_instances.lock();
            let regions = &mut logical
                .instances
                .get_mut(&key)
                .expect("MGS Region instance must remain observed")
                .regions;
            regions[0].target = Some(mgs_test_logical_representation(
                51,
                GaussianRepresentationId::new(1),
                &fixture.fine,
            ));
            regions[1].target = Some(mgs_test_logical_representation(
                52,
                GaussianRepresentationId::new(2),
                &fixture.coarse,
            ));
        }
        let first = mgs_test_target_commit(key, incarnation, 0, 51, &fixture.fine);
        let second = mgs_test_target_commit(key, incarnation, 1, 52, &fixture.coarse);

        assert_eq!(
            commit_handle.commit_mgs_targets(&[first, second.clone()], &[true, false]),
            1
        );
        {
            let logical = feature.mgs_instances.lock();
            let regions = &logical.instances[&key].regions;
            assert_eq!(
                regions[0]
                    .active
                    .as_ref()
                    .map(|active| active.representation),
                Some(GaussianRepresentationId::new(1))
            );
            assert!(regions[0].target.is_none());
            assert!(regions[1].active.is_none());
            assert_eq!(
                regions[1]
                    .target
                    .as_ref()
                    .map(|target| target.representation),
                Some(GaussianRepresentationId::new(2))
            );
        }
        assert_eq!(
            commit_handle.commit_mgs_targets(std::slice::from_ref(&second), &[true]),
            1
        );
        let logical = feature.mgs_instances.lock();
        let regions = &logical.instances[&key].regions;
        assert_eq!(
            regions[1]
                .active
                .as_ref()
                .map(|active| active.representation),
            Some(GaussianRepresentationId::new(2))
        );
        assert!(regions[1].target.is_none());
    }

    #[test]
    fn mgs_segment_merge_never_combines_telemetry_across_regions() {
        let page =
            |source_start, _old_reference_offset, streaming_region_index| MythStreamedPagePlan {
                page_index: 0,
                source_page_key: GaussianSourcePageKey::from(GaussianPageId::new(8)),
                point_count: 64,
                source_start,
                source_count: 10,
                source_kind: GaussianSourceKind::MythPackedV1,
                reference_offset: 0,
                reference_count: 64,
                representation_offset: source_start.into(),
                representation_count: 64,
                streaming_region_index,
            };

        let same_region = merge_myth_stream_segments(vec![page(0, 0, 3), page(10, 10, 3)]);
        assert_eq!(same_region.len(), 1);
        assert_eq!(same_region[0].source_count, 20);
        assert_eq!(same_region[0].streaming_region_index, 3);

        let distinct_regions = merge_myth_stream_segments(vec![page(0, 0, 3), page(10, 10, 4)]);
        assert_eq!(distinct_regions.len(), 2);
        assert_eq!(distinct_regions[0].streaming_region_index, 3);
        assert_eq!(distinct_regions[1].streaming_region_index, 4);
    }

    #[test]
    fn reusable_table_registry_is_dense_sorted_and_preserves_probe_thresholds() {
        let first = GaussianSharedTableIdentity {
            source_kind: GaussianSourceKind::MythPackedV1,
            table_identity: 11,
        };
        let second = GaussianSharedTableIdentity {
            source_kind: GaussianSourceKind::CodebookQ16,
            table_identity: 7,
        };
        let mut registry = GaussianReusableTableRegistry::new(2);
        registry.observe(0, second, true);
        registry.observe(0, first, true);
        registry.observe(0, second, true);
        registry.observe(1, first, false);
        registry.observe(1, first, false);

        assert_eq!(registry.by_asset[0].len(), 2);
        assert!(registry.should_probe(0, second));
        assert!(!registry.should_probe(0, first));
        assert!(
            !registry.should_probe(1, first),
            "fully-resident static identities remain scalar-accounted"
        );
        assert!(registry.by_asset[0].windows(2).all(|pair| {
            GaussianReusableTableRegistry::identity_key(pair[0].identity)
                < GaussianReusableTableRegistry::identity_key(pair[1].identity)
        }));
    }

    #[test]
    fn reusable_table_registry_installs_without_discovery_and_reuses_the_first_page() {
        pollster::block_on(async {
            let Some((device, _queue)) = request_test_device().await else {
                return;
            };
            let identity = GaussianSharedTableIdentity {
                source_kind: GaussianSourceKind::MythPackedV1,
                table_identity: 13,
            };
            let buffer = Arc::new(Tracked::new(device.create_buffer(
                &wgpu::BufferDescriptor {
                    label: Some("Gaussian reusable-table registry test"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                },
            )));
            let mut registry = GaussianReusableTableRegistry::new(1);
            assert!(registry.by_asset[0].is_empty());

            registry.install(
                0,
                identity,
                ReusableGaussianTable {
                    identity,
                    buffer: Arc::clone(&buffer),
                    size: 16,
                },
            );

            let reused = registry
                .reusable(0, identity)
                .expect("the second scalar Page must reuse the first Page's table");
            assert_eq!(registry.by_asset[0].len(), 1);
            assert_eq!(reused.identity, identity);
            assert_eq!(reused.size, 16);
            assert!(Arc::ptr_eq(&reused.buffer, &buffer));
        });
    }

    #[test]
    fn residency_request_order_prioritizes_draws_and_round_robins_prefetch_sources() {
        let requests = [
            (0, 0_u32, true),
            (1, 1_u32, false),
            (2, 0_u32, true),
            (3, 0_u32, true),
            (4, 2_u32, false),
            (5, 1_u32, true),
        ];

        assert_eq!(
            gaussian_residency_request_order(requests, 3, 0),
            vec![1, 4, 0, 5, 2, 3]
        );
        assert_eq!(
            gaussian_residency_request_order(requests, 3, 1),
            vec![1, 4, 5, 0, 2, 3]
        );
        // A capacity-dropped active plan may share its physical key with an
        // explicit target touch. Only the latter remains request-authoritative
        // for the activation transaction.
        assert!(!gaussian_page_requires_residency_request(1, 0));
        assert!(gaussian_page_requires_residency_request(0, 0));
    }

    #[test]
    fn residency_request_order_preserves_first_seen_and_source_local_tie_order() {
        // Source 30 appears first even though sorting its key would put it
        // last. Repeated A, B, A input also keeps each source's original page
        // priority while interleaving one page per source.
        let requests = [
            (70, 2_u32, true),
            (71, 0_u32, true),
            (72, 2_u32, true),
            (73, 1_u32, true),
            (74, 0_u32, true),
            (75, 2_u32, true),
        ];

        assert_eq!(
            gaussian_residency_request_order(requests, 3, 0),
            vec![70, 71, 73, 72, 74, 75]
        );
        assert_eq!(
            gaussian_residency_request_order(requests, 3, 1),
            vec![71, 73, 70, 74, 72, 75]
        );
        assert_eq!(
            gaussian_residency_request_order(requests, 3, 2),
            vec![73, 70, 71, 72, 74, 75]
        );
    }

    #[test]
    fn residency_request_order_keeps_all_draws_stable_ahead_of_prefetch() {
        let requests = [
            (10, 0_u32, true),
            (11, 2_u32, false),
            (12, 1_u32, true),
            (13, 0_u32, false),
            (14, 0_u32, true),
            (15, 1_u32, false),
        ];

        assert_eq!(
            gaussian_residency_request_order(requests, 3, 0),
            vec![11, 13, 15, 10, 12, 14]
        );
        assert_eq!(
            gaussian_residency_request_order(requests, 3, 1),
            vec![11, 13, 15, 12, 10, 14]
        );
    }

    #[test]
    fn mgs_zero_quota_closure_survives_submitted_budget_and_ttl_maintenance() {
        // The two spans are one complete visible MGS active representation.
        // Keep one Region reference group as legal sampling assigns [0,4].
        let source = GaussianAssetHandle::from(slotmap::KeyData::from_ffi(71));
        for strategy in [
            GaussianBudgetStrategy::FillVisible,
            GaussianBudgetStrategy::PreserveReferenceDensity,
        ] {
            let pages = [(0_u32, 0_u64, 1_u32), (1, 1, 7)].map(|(index, offset, count)| {
                GaussianPageDispatchPlan {
                    retain_active_closure: true,
                    instance_plan_index: 0,
                    asset_index: 0,
                    frame_page_index: 0,
                    mgs_page_index: index,
                    #[cfg(feature = "3dgs-sog")]
                    stream_payload_index: 0,
                    source_page_key: GaussianPageId::new(index).into(),
                    batched: false,
                    source_kind: GaussianSourceKind::MythPackedV1,
                    point_count: count,
                    source_start: 0,
                    source_count: count,
                    selection_offset: offset,
                    reference_offset: 0,
                    reference_count: 8,
                    reference_source_offset: offset,
                    reference_source_count: 8,
                    sampling_stride: nested_sampling_stride(count),
                    selected_count: page_workset_splat_counts(
                        strategy, 0, 8, offset, 8, offset, count, 8, 8, 4,
                    )
                    .1,
                    streaming_region_index: 0,
                }
            });
            assert_eq!(pages.map(|page| page.selected_count), [0, 4]);
            for high_water in [100, 10] {
                let domain = GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(
                    high_water,
                    high_water / 2,
                    100,
                    10,
                    3.0,
                ));
                let seed = domain.begin_attempt(0, 0.0);
                seed.observe_source(source, 1, 11);
                for (index, page) in pages.iter().enumerate() {
                    seed.request_page(source, page.source_page_key, 10);
                    seed.publish_page(
                        source,
                        page.source_page_key,
                        index as u32,
                        &[GaussianPhysicalBufferCharge::new(
                            GaussianPhysicalBufferId::new(index as u64),
                            10,
                        )],
                    )
                    .unwrap();
                }
                seed.commit_submitted().unwrap();
                for frame in 1..=8 {
                    let attempt = domain.begin_attempt(frame, frame as f64);
                    attempt.observe_source(source, 1, 11);
                    // This is the SAME filtering entry used in prepare.
                    let requests = gaussian_page_residency_request_order(&pages, 1, frame);
                    for index in requests {
                        assert!(matches!(
                            attempt.request_page(source, pages[index].source_page_key, 10),
                            GaussianPageRequest::Resident(_)
                        ));
                    }
                    let telemetry = attempt.commit_submitted().unwrap();
                    assert_eq!(
                        (
                            telemetry.resident_pages,
                            telemetry.evicted_pages,
                            telemetry.uploaded_pages
                        ),
                        (2, 0, 0),
                        "zero draw quota must not release a visible atomic representation"
                    );
                }
                // No visible dispatch means no GPU pin, regardless of retained
                // CPU demand. Normal TTL/budget reclamation must still work.
                let hidden = domain.begin_attempt(9, 12.0);
                hidden.observe_source(source, 1, 11);
                let no_pages: [GaussianPageDispatchPlan; 0] = [];
                for index in gaussian_page_residency_request_order(&no_pages, 1, 9) {
                    hidden.request_page(source, pages[index].source_page_key, 10);
                }
                assert_eq!(hidden.commit_submitted().unwrap().resident_pages, 0);
            }
        }
    }

    #[test]
    fn mgs_projected_error_hysteresis_blocks_jitter_but_crosses_the_dead_band() {
        let bounds = GaussianStreamBounds::new([0.0; 3], [1.0; 3]).unwrap();
        let stream = mgs_visibility_test_stream(bounds, bounds, bounds);
        let region = GaussianRegionId::new(0);
        let fine = GaussianRepresentationId::new(0);
        let coarse = GaussianRepresentationId::new(1);
        let target = 1.5;
        let ratio = 0.1;

        assert_eq!(
            myth_stream_hysteretic_desired(
                &stream,
                region,
                coarse,
                Some(fine),
                1.49,
                target,
                ratio,
            ),
            fine,
            "a nominal fine-to-coarse crossing inside the dead band must retain fine"
        );
        assert_eq!(
            myth_stream_hysteretic_desired(
                &stream,
                region,
                coarse,
                Some(fine),
                1.34,
                target,
                ratio,
            ),
            coarse,
            "a real fine-to-coarse crossing below the lower threshold must switch"
        );
        assert_eq!(
            myth_stream_hysteretic_desired(
                &stream,
                region,
                fine,
                Some(coarse),
                1.51,
                target,
                ratio,
            ),
            coarse,
            "a nominal coarse-to-fine crossing inside the dead band must retain coarse"
        );
        assert_eq!(
            myth_stream_hysteretic_desired(
                &stream,
                region,
                fine,
                Some(coarse),
                1.66,
                target,
                ratio,
            ),
            fine,
            "a real coarse-to-fine crossing above the upper threshold must switch"
        );
    }

    #[test]
    fn mgs_scene_budget_coarsening_overrides_hysteresis_immediately() {
        let bounds = GaussianStreamBounds::new([0.0; 3], [1.0; 3]).unwrap();
        let stream = mgs_visibility_test_stream(bounds, bounds, bounds);
        let region = GaussianRegionId::new(0);
        let fine = GaussianRepresentationId::new(0);
        let coarse = GaussianRepresentationId::new(1);
        let hysteretic =
            myth_stream_hysteretic_desired(&stream, region, coarse, Some(fine), 1.49, 1.5, 0.1);
        assert_eq!(hysteretic, fine);

        let (budgeted, fine_count, coarse_count) =
            myth_stream_next_budget_coarsening(&stream, region, hysteretic)
                .expect("the test stream must provide a smaller coarse tier");
        assert_eq!(budgeted, coarse);
        assert_eq!((fine_count, coarse_count), (4, 2));
        assert!(coarse_count < fine_count);
    }

    #[test]
    fn mgs_other_instance_budget_pressure_does_not_seed_temporal_history() {
        let bounds = GaussianStreamBounds::new([0.0; 3], [1.0; 3]).unwrap();
        let stream = mgs_visibility_test_stream(bounds, bounds, bounds);
        let region = GaussianRegionId::new(0);
        let fine = GaussianRepresentationId::new(0);
        let coarse = GaussianRepresentationId::new(1);
        let assets = AssetServer::new();
        let key = MythStreamedGaussianInstanceKey {
            scene_id: 101,
            camera_id: 103,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(107)),
            handle: assets.gaussian_assets.add(tiny_cloud()),
            source_identity: 109,
        };
        let logical = Arc::new(Mutex::new(MythStreamedLogicalState::default()));
        let mut policy = GaussianLodPolicy::default();
        policy.scene_splat_budget = 6;
        let identity = MythStreamHysteresisIdentity::new(GaussianLodConstraint::Adaptive, policy);
        let apply_budget = |temporal, other_instance_occupancy: u64| {
            let temporal_count = stream
                .representation(temporal)
                .expect("temporal test Representation must exist")
                .splat_count();
            if other_instance_occupancy.saturating_add(temporal_count) <= policy.scene_splat_budget
            {
                return temporal;
            }
            let (budgeted, current_count, next_count) =
                myth_stream_next_budget_coarsening(&stream, region, temporal)
                    .expect("dynamic pressure must have a smaller tier");
            assert!(
                other_instance_occupancy
                    .saturating_add(current_count)
                    .saturating_sub(current_count - next_count)
                    <= policy.scene_splat_budget
            );
            budgeted
        };

        let (incarnation, _, first_history) =
            observe_myth_stream_instance(&logical, key, 1, 1, identity);
        let first_temporal = myth_stream_hysteretic_desired(
            &stream,
            region,
            fine,
            first_history[0],
            1.51,
            policy.target_error_pixels,
            policy.projected_error_hysteresis_ratio,
        );
        assert_eq!(first_temporal, fine);
        assert_eq!(apply_budget(first_temporal, 4), coarse);
        assert!(record_myth_stream_temporal_desired(
            &logical,
            key,
            incarnation,
            identity,
            &[Some(first_temporal)],
        ));

        let (_, _, continued_history) = observe_myth_stream_instance(&logical, key, 1, 2, identity);
        let continued_temporal = myth_stream_hysteretic_desired(
            &stream,
            region,
            fine,
            continued_history[0],
            1.51,
            policy.target_error_pixels,
            policy.projected_error_hysteresis_ratio,
        );
        assert_eq!(continued_temporal, fine);
        assert_eq!(apply_budget(continued_temporal, 4), coarse);
        assert!(record_myth_stream_temporal_desired(
            &logical,
            key,
            incarnation,
            identity,
            &[Some(continued_temporal)],
        ));

        let (_, _, recovered_history) = observe_myth_stream_instance(&logical, key, 1, 3, identity);
        let recovered_temporal = myth_stream_hysteretic_desired(
            &stream,
            region,
            fine,
            recovered_history[0],
            1.51,
            policy.target_error_pixels,
            policy.projected_error_hysteresis_ratio,
        );
        assert_eq!(recovered_temporal, fine);
        assert_eq!(
            apply_budget(recovered_temporal, 0),
            fine,
            "removing the other instance's pressure must recover fine immediately"
        );
    }

    #[test]
    fn mgs_hysteresis_is_safe_for_orthographic_and_unknown_error_regions() {
        let bounds = GaussianStreamBounds::new([0.0; 3], [1.0; 3]).unwrap();
        let stream = mgs_visibility_test_stream(bounds, bounds, bounds);
        let region = GaussianRegionId::new(0);
        let fine = GaussianRepresentationId::new(0);
        let coarse = GaussianRepresentationId::new(1);
        let mut policy = MythGaussianStreamingPolicy::default();
        policy.target_error_pixels = 1.5;
        let plan = plan_myth_gaussian_stream_lods(
            &stream,
            MythGaussianStreamingView {
                position: Vec3::new(0.5, 0.5, -2.0),
                forward: Vec3::Z,
                tan_half_vertical_fov: 1.0,
                tan_half_horizontal_fov: 1.0,
                viewport_height: 100,
                uniform_scale: 1.0,
                orthographic_pixels_per_source_unit: Some(1.49),
            },
            &[true],
            0,
            false,
            policy,
        )
        .unwrap();
        let selection = plan.selections()[0];
        assert_eq!(selection.reference_budgeted(), Some(coarse));
        assert_eq!(
            myth_stream_hysteretic_desired(
                &stream,
                region,
                coarse,
                Some(fine),
                selection.reference_pixels_per_source_unit(),
                1.5,
                0.1,
            ),
            fine,
            "orthographic zoom uses the same finite projected-error dead band"
        );

        let fallback = mgs_visibility_test_stream_with_errors(bounds, bounds, bounds, None, None);
        assert_eq!(
            myth_stream_hysteretic_desired(&fallback, region, coarse, Some(fine), 1.49, 1.5, 0.1,),
            coarse,
            "unknown authored error must retain stateless distance-fallback selection"
        );
        assert_eq!(
            myth_stream_hysteretic_desired(&stream, region, coarse, Some(fine), f64::NAN, 1.5, 0.1,),
            coarse,
            "an invalid projection scale must fail closed to camera selection"
        );
    }

    #[test]
    fn mgs_progressive_selection_bounds_cold_error_and_reuses_warm_desired() {
        let bounds = GaussianStreamBounds::new([0.0; 3], [1.0; 3]).unwrap();
        let stream = mgs_visibility_test_stream(bounds, bounds, bounds);
        let region = GaussianRegionId::new(0);
        let fine = GaussianRepresentationId::new(0);
        let coarse = GaussianRepresentationId::new(1);

        assert_eq!(
            myth_stream_progressive_representation(
                &stream, region, None, true, fine, false, 8.0, 16.0,
            ),
            coarse
        );
        assert_eq!(
            myth_stream_progressive_representation(
                &stream,
                region,
                Some(coarse),
                true,
                fine,
                false,
                8.0,
                16.0,
            ),
            fine
        );
        assert_eq!(
            myth_stream_progressive_representation(
                &stream,
                region,
                Some(fine),
                true,
                coarse,
                false,
                8.0,
                16.0,
            ),
            coarse
        );
        assert_eq!(
            myth_stream_progressive_representation(
                &stream,
                region,
                Some(fine),
                false,
                fine,
                true,
                20.0,
                16.0,
            ),
            fine,
            "evicted logical state must recover a warm desired closure directly"
        );
        assert_eq!(
            myth_stream_progressive_representation(
                &stream,
                region,
                Some(fine),
                false,
                fine,
                false,
                20.0,
                16.0,
            ),
            fine,
            "evicted logical state must still respect the cold error ceiling"
        );
        assert_eq!(
            myth_stream_progressive_representation(
                &stream,
                region,
                Some(fine),
                false,
                fine,
                false,
                8.0,
                16.0,
            ),
            coarse
        );
        assert_eq!(
            myth_stream_progressive_representation(
                &stream, region, None, true, fine, false, 20.0, 16.0,
            ),
            fine,
            "a visibly unacceptable coarse tier must be skipped"
        );
        assert_eq!(
            myth_stream_progressive_representation(
                &stream, region, None, true, fine, true, 20.0, 16.0,
            ),
            fine,
            "a complete warm desired closure must not replay the coarse ladder"
        );
        assert_eq!(
            myth_stream_progressive_representation(
                &stream, region, None, true, coarse, false, 20.0, 16.0,
            ),
            coarse,
            "the bootstrap ceiling must never override a budget-coarsened desired tier"
        );
    }

    #[test]
    fn mgs_visibility_grace_is_bounded_and_accepts_submission_epoch_zero() {
        assert!(!myth_stream_visibility_grace_retains(true, Some(0), 1, 0,));
        assert!(!myth_stream_visibility_grace_retains(false, Some(0), 1, 24,));
        assert!(!myth_stream_visibility_grace_retains(true, None, 1, 24));
        assert!(myth_stream_visibility_grace_retains(true, Some(0), 24, 24,));
        assert!(!myth_stream_visibility_grace_retains(true, Some(0), 25, 24,));
        assert!(myth_stream_visibility_grace_retains(
            true,
            Some(100),
            90,
            24,
        ));
    }

    #[test]
    fn mgs_temporal_lod_policy_rejects_unbounded_grace_and_invalid_ceiling() {
        let mut policy = GaussianLodPolicy::default();
        assert!(valid_lod_policy(policy));

        policy.visibility_grace_frames = u32::try_from(MGS_INSTANCE_STATE_TTL_FRAMES + 1).unwrap();
        assert!(!valid_lod_policy(policy));

        policy = GaussianLodPolicy::default();
        policy.projected_error_hysteresis_ratio = f32::NAN;
        assert!(!valid_lod_policy(policy));

        policy = GaussianLodPolicy::default();
        policy.projected_error_hysteresis_ratio = -0.01;
        assert!(!valid_lod_policy(policy));

        policy = GaussianLodPolicy::default();
        policy.projected_error_hysteresis_ratio = 1.0;
        assert!(!valid_lod_policy(policy));

        policy = GaussianLodPolicy::default();
        policy.progressive_bootstrap_max_error_pixels = f32::NAN;
        assert!(!valid_lod_policy(policy));

        policy.progressive_bootstrap_max_error_pixels =
            GaussianLodPolicy::default().target_error_pixels * 0.5;
        assert!(!valid_lod_policy(policy));
    }

    #[test]
    fn workset_capacity_rejects_a_radix_layout_that_exceeds_device_limits() {
        let sort_config = GaussianSortConfig;
        let minimum_layout = GaussianSortConfig::buffer_layout(1);
        let minimum_internal_bytes =
            (minimum_layout.internal_buffer_words * std::mem::size_of::<u32>()) as u64;
        assert!(
            minimum_internal_bytes > std::mem::size_of::<Splat2D>() as u64,
            "the minimum portable histogram must exercise a tighter limit than one projected splat"
        );

        let mut limits = wgpu::Limits {
            max_buffer_size: minimum_internal_bytes - 1,
            max_storage_buffer_binding_size: minimum_internal_bytes - 1,
            ..wgpu::Limits::default()
        };
        assert_eq!(
            view_workset_device_capacity_for_limits(&limits, sort_config, 1),
            0,
            "one projected splat fits, but its portable sort scratch does not"
        );

        limits.max_buffer_size = minimum_internal_bytes;
        limits.max_storage_buffer_binding_size = minimum_internal_bytes;
        assert_eq!(
            view_workset_device_capacity_for_limits(&limits, sort_config, 1),
            1
        );
    }

    #[test]
    fn workset_legal_capacity_is_independent_of_the_configured_budget() {
        let sort_config = GaussianSortConfig;
        let limits = wgpu::Limits {
            max_buffer_size: u64::from(u32::MAX),
            max_storage_buffer_binding_size: u64::from(u32::MAX),
            max_compute_workgroups_per_dimension: 2,
            ..wgpu::Limits::default()
        };
        let dispatch_capacity = 2 * sort_config.keys_per_wg_u32();

        assert_eq!(
            view_workset_legal_capacity_for_limits(&limits, sort_config),
            dispatch_capacity,
            "the policy-independent ceiling must retain the full legal dispatch range"
        );
        assert_eq!(
            view_workset_device_capacity_for_limits(&limits, sort_config, 1),
            1,
            "the effective submitted capacity remains policy-clamped"
        );
        assert_eq!(
            view_workset_device_capacity_for_limits(
                &limits,
                sort_config,
                dispatch_capacity.saturating_add(1),
            ),
            dispatch_capacity,
            "the effective capacity must still respect the device/legal ceiling"
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn streamed_budget_controller_has_a_dead_zone_and_respects_workset_cap() {
        let manifest = myth_assets::loaders::parse_streamed_sog_manifest(
            br#"{
                "version": 1,
                "count": 120,
                "counts": [100, 20],
                "lodLevels": 2,
                "filenames": ["0/meta.json", "1/meta.json"],
                "tree": {
                    "bound": { "min": [0, 0, 0], "max": [1, 1, 1] },
                    "lods": {
                        "0": { "file": 0, "offset": 0, "count": 100 },
                        "1": { "file": 1, "offset": 0, "count": 20 }
                    }
                }
            }"#,
        )
        .unwrap();
        let visible = [true];
        let inputs = [GaussianStreamingSceneInput {
            manifest: &manifest,
            view: GaussianStreamingView {
                position: Vec3::ZERO,
                forward: Vec3::Z,
                tan_half_vertical_fov: 0.414_213_57,
                tan_half_horizontal_fov: 0.414_213_57,
                uniform_scale: 1.0,
            },
            visible_leaves: &visible,
            coarsest_only: false,
        }];
        let floor_plan =
            plan_streamed_sog_workset_lods(&inputs, 0, 1, GaussianStreamingPolicy::default(), 1.0)
                .unwrap();
        assert_eq!(floor_plan.plans[0].streaming_splat_count(), 20);
        assert!(!floor_plan.budget_scale_update);
        assert_eq!(floor_plan.next_budget_scale.to_bits(), 1.0_f32.to_bits());

        let fixed_occupancy_plan = plan_streamed_sog_workset_lods(
            &inputs,
            60,
            200,
            GaussianStreamingPolicy {
                splat_budget: 100,
                ..GaussianStreamingPolicy::default()
            },
            1.0,
        )
        .unwrap();
        assert_eq!(fixed_occupancy_plan.plans[0].streaming_splat_count(), 20);
        assert!(fixed_occupancy_plan.budget_scale_update);

        let pinned_inputs = [GaussianStreamingSceneInput {
            coarsest_only: true,
            ..inputs[0]
        }];
        let pinned_plan = plan_streamed_sog_workset_lods(
            &pinned_inputs,
            0,
            200,
            GaussianStreamingPolicy::default(),
            1.0,
        )
        .unwrap();
        assert_eq!(pinned_plan.plans[0].streaming_splat_count(), 20);
        assert!(!pinned_plan.budget_scale_update);
        assert_eq!(pinned_plan.next_budget_scale.to_bits(), 1.0_f32.to_bits());

        let mixed_inputs = [pinned_inputs[0], inputs[0]];
        let mixed_plan = plan_streamed_sog_workset_lods(
            &mixed_inputs,
            0,
            200,
            GaussianStreamingPolicy::default(),
            1.0,
        )
        .unwrap();
        assert_eq!(mixed_plan.plans[0].streaming_splat_count(), 20);
        assert!(mixed_plan.budget_scale_update);
        assert!(mixed_plan.next_budget_scale > 1.0);
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn streamed_lod_switch_is_atomic_and_evicted_active_has_coarse_fallback() {
        let manifest = myth_assets::loaders::parse_streamed_sog_manifest(
            br#"{
                "version": 1,
                "count": 180,
                "counts": [100, 60, 20],
                "lodLevels": 3,
                "filenames": ["0/meta.json", "1/meta.json", "2/meta.json"],
                "tree": {
                    "bound": { "min": [0, 0, 0], "max": [1, 1, 1] },
                    "lods": {
                        "0": { "file": 0, "offset": 0, "count": 100 },
                        "1": { "file": 1, "offset": 0, "count": 60 },
                        "2": { "file": 2, "offset": 0, "count": 20 }
                    }
                }
            }"#,
        )
        .unwrap();
        let leaf = &manifest.leaves()[0];
        let fine = leaf.lod(0).unwrap().id();
        let middle = leaf.lod(1).unwrap().id();
        let coarse = leaf.lod(2).unwrap().id();
        let mut state = StreamedLeafState {
            active: Some(coarse),
            target: None,
        };

        update_streamed_leaf_state(&mut state, leaf, fine, true, |_| false);
        assert_eq!(state.active, Some(coarse));
        assert_eq!(state.target, Some(middle));

        // Re-extracting after an abandoned graph cannot publish the planned
        // tier merely because its physical Page happens to be resident.
        update_streamed_leaf_state(&mut state, leaf, fine, true, |_| false);
        assert_eq!(state.active, Some(coarse));
        assert_eq!(state.target, Some(middle));

        update_streamed_leaf_state(&mut state, leaf, fine, true, |range| range == middle);
        assert_eq!(state.active, Some(middle));
        assert_eq!(state.target, None);
        assert_eq!(
            streamed_ready_fallback(leaf, middle, |range| range == coarse),
            Some(coarse)
        );
        assert_eq!(
            streamed_ready_fallback(leaf, coarse, |range| { range == fine || range == middle }),
            None,
            "recovery must never violate a coarsest-only quality pin"
        );
        assert_eq!(
            streamed_recovery_fallback(
                leaf,
                fine,
                |range| range == coarse,
                |range| range == middle,
            ),
            Some((coarse, true)),
            "a farther resident fallback must beat a nearer CPU-only tier"
        );
        assert_eq!(
            streamed_recovery_fallback(leaf, fine, |_| false, |range| range == middle),
            Some((middle, false)),
            "the nearest CPU-ready tier remains the prefetch fallback"
        );

        let mut direct = StreamedLeafState {
            active: Some(coarse),
            target: None,
        };
        update_streamed_leaf_state(&mut direct, leaf, fine, false, |_| false);
        assert_eq!(direct.active, Some(coarse));
        assert_eq!(direct.target, Some(fine));
    }

    #[test]
    fn shared_source_page_keeps_per_instance_selection_in_frame_dispatch() {
        let source_page_key = GaussianSourcePageKey::from(GaussianPageId::new(7));
        let plan = |instance_plan_index, selected_count| GaussianPageDispatchPlan {
            retain_active_closure: false,
            instance_plan_index,
            asset_index: 0,
            frame_page_index: 7,
            mgs_page_index: 0,
            #[cfg(feature = "3dgs-sog")]
            stream_payload_index: 0,
            source_page_key,
            batched: false,
            source_kind: GaussianSourceKind::MythPackedV1,
            point_count: 64,
            source_start: 0,
            source_count: 64,
            selection_offset: 0,
            reference_offset: 0,
            reference_count: 64,
            reference_source_offset: 0,
            reference_source_count: 64,
            sampling_stride: 0,
            selected_count,
            streaming_region_index: u32::MAX,
        };
        let plans = [plan(0, 11), plan(1, 37)];

        let stride = 256;
        let packed = pack_page_dispatch_settings(
            plans.iter().map(|page| {
                (
                    page.source_start,
                    page.source_count,
                    page.selected_count,
                    page.sampling_stride,
                )
            }),
            stride,
        );
        let first = bytemuck::from_bytes::<GpuPageDispatch>(
            &packed[..std::mem::size_of::<GpuPageDispatch>()],
        );
        let second_offset = stride as usize;
        let second = bytemuck::from_bytes::<GpuPageDispatch>(
            &packed[second_offset..second_offset + std::mem::size_of::<GpuPageDispatch>()],
        );
        assert_eq!((first.selected_count, second.selected_count), (11, 37));
    }

    #[test]
    fn gaussian_pass_nodes_form_three_stage_chain() {
        let assets = AssetServer::new();
        let asset_handle = assets.gaussian_assets.add(tiny_cloud());
        let sort_config = GaussianSortConfig;
        let plan = GaussianInstancePlan {
            workset_index: 0,
            asset_index: 0,
            node_handle: NodeHandle::from(slotmap::KeyData::from_ffi(1)),
            handle: asset_handle,
            pick_token: 0,
            num_points: 1,
            active_capacity: 1,
            page_plan_start: 0,
            page_plan_count: 1,
            sh_degree: 0,
            mip_splatting: false,
            kernel_size: 0.3,
            scene_extent: 1.0,
            appearance_encoding_flag: 1,
            compositing_domain_flag: 1,
            presentation: GaussianPresentationPlan::None,
            lod_constraint: GaussianLodConstraint::Adaptive,
            source_to_world: Mat4::IDENTITY.to_cols_array(),
            node_model_signature: matrix_signature(Mat4::IDENTITY),
        };
        let mut feature = GaussianSplattingFeature::new();

        let (splat_edge, accumulation_edge) = {
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let config = frame_config();
            let active_color = graph.register_texture(
                "GS_Test_Color",
                TextureDesc::new_2d(
                    config.width,
                    config.height,
                    HDR_TEXTURE_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
                true,
            );
            let active_depth = graph.register_texture(
                "GS_Test_Depth",
                TextureDesc::new_2d(
                    config.width,
                    config.height,
                    config.depth_format,
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                ),
                true,
            );
            let plans = arena.alloc_slice_copy(&[plan]);
            let worksets = arena.alloc_slice_copy(&[GaussianViewWorksetPlan {
                reference_count: 1,
                candidate_count: 1,
                device_capacity: 1,
                preserve_capacity: 1,
                active_capacity: 1,
                instance_plan_start: 0,
                instance_plan_count: 1,
                sort_layout: GaussianSortConfig::buffer_layout(1),
            }]);
            let page_plans = arena.alloc_slice_copy(&[GaussianPageDispatchPlan {
                retain_active_closure: false,
                instance_plan_index: 0,
                asset_index: 0,
                frame_page_index: 0,
                mgs_page_index: 0,
                #[cfg(feature = "3dgs-sog")]
                stream_payload_index: 0,
                source_page_key: GaussianPageId::new(0).into(),
                batched: false,
                source_kind: GaussianSourceKind::MythPackedV1,
                point_count: 1,
                source_start: 0,
                source_count: 1,
                selection_offset: 0,
                reference_offset: 0,
                reference_count: 1,
                reference_source_offset: 0,
                reference_source_count: 1,
                sampling_stride: 0,
                selected_count: 1,
                streaming_region_index: u32::MAX,
            }]);
            let presentation_evidence = graph
                .stage_owned_shared_state(Arc::new(GaussianPresentationAttemptEvidence::default()));
            let snapshot = GaussianSnapshot {
                batch: GaussianFrameBatchId::from_index(0),
                worksets,
                plans,
                page_plans,
                compositing_domain: GaussianCompositingDomain::LinearLight,
                sort_config,
                page_dispatch_stride: 256,
                residency_request_epoch: 0,
                presentation_evidence,
                global_state_key: GlobalStateKey::new(1, 1),
                pick_sample: None,
                #[cfg(feature = "rdg_bench_support")]
                visible_sample: None,
            };
            let output = {
                let mut ctx = GraphBuilderContext::new(&mut graph, &config, 0);
                feature.add_to_graph(
                    &mut ctx,
                    snapshot,
                    active_color,
                    active_depth,
                    active_depth,
                    None,
                )
            };
            graph.add_pass("GS_Test_Root", |builder| {
                builder.read_texture(output);
                builder.mark_side_effect();
                (TestRootNode, ())
            });
            graph.compile_topology();

            let edge = |resource_name: &str| {
                let resource = graph
                    .storage
                    .resources
                    .iter()
                    .enumerate()
                    .find(|(_, resource)| resource.name == resource_name)
                    .unwrap_or_else(|| panic!("Gaussian resource '{resource_name}' missing"));
                let producer = resource
                    .1
                    .producer
                    .map(|index| graph.storage.passes[index].name);
                let consumers = graph
                    .storage
                    .resource_consumers(resource.0)
                    .map(|index| graph.storage.passes[index].name)
                    .collect::<Vec<_>>();
                (producer, consumers)
            };
            (edge("GS_Splats"), edge("GS_Accumulation"))
        };

        assert_eq!(splat_edge.0, Some("GS_Compute"));
        assert_eq!(splat_edge.1, ["GS_Render"]);
        assert_eq!(accumulation_edge.0, Some("GS_Render"));
        assert_eq!(accumulation_edge.1, ["GS_Composite"]);
        assert!(
            feature.cache_is_empty(),
            "graph construction must not initialize any physical Gaussian cache"
        );
    }
}
