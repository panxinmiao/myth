//! RDG Gaussian Splatting Pass — 3D Gaussian Splatting Rendering
//!
//! Implements Myth's 3DGS path in three explicit stages:
//!
//! 1. Preprocess — project 3D Gaussians to 2D screen-space splats, evaluate
//!    SH colour, cull invisible points, and emit reverse-Z depth keys.
//! 2. Portable GPU radix sort — build per-workgroup histograms, scan them with
//!    a hierarchical Blelloch prefix sum, then stably scatter front-to-back.
//! 3. Render — draw storage-buffer-pulled triangle strips into an isolated
//!    non-linear accumulation target, then composite that result back into
//!    Myth's linear HDR scene colour.
//!
//! Multiple compatible Gaussian instances append into one per-view transient
//! workset. The workset is globally sorted and rendered with one indirect draw,
//! so overlapping instances have point-level depth order instead of relying on
//! instance bounds. Source pages remain independently resident and instances
//! retain their own transforms and appearance settings during preprocess.

use std::sync::Arc;

#[cfg(any(test, feature = "gaussian-sog"))]
use glam::Vec3;
use glam::{Mat4, Vec3A};
use rustc_hash::FxHashMap;
#[cfg(feature = "gaussian-sog")]
use rustc_hash::FxHashSet;

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::{CommonSampler, GlobalStateKey, Tracked};
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::gaussian::{GaussianFrameBatchId, GaussianFrameCloud};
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
#[cfg(feature = "gaussian-sog")]
use crate::graph::gaussian_streaming::{
    GaussianStreamingPolicy, GaussianStreamingSceneInput, GaussianStreamingView,
    plan_streamed_sog_scene_lods,
};
use crate::pipeline::{
    ColorTargetKey, ComputePipelineId, ComputePipelineKey, DepthStencilKey, FullscreenPipelineKey,
    MultisampleKey, PipelineCache, RenderPipelineId, ShaderCompilationOptions, ShaderManager,
    ShaderSource,
};
#[cfg(feature = "gaussian-sog")]
use crate::settings::GaussianStreamingSettings;
use crate::settings::{GaussianResidencyPolicy, GaussianResidencyStats};
use myth_assets::AssetServer;
#[cfg(feature = "gaussian-sog")]
use myth_assets::gaussian_stream::{
    GaussianStreamLodDemand, GaussianStreamPayloadId, GaussianStreamSnapshot,
};
#[cfg(feature = "gaussian-sog")]
use myth_assets::loaders::streamed_sog::{StreamedSogLeaf, StreamedSogRange, StreamedSogRangeId};
use myth_resources::GaussianCloudHandle;
use myth_resources::gaussian_splat::gaussian_source_to_render_local_transform;
#[cfg(test)]
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianCloud, GaussianShTable,
};
use myth_resources::gaussian_splat::{
    GaussianAsset, GaussianLegacyPage, GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage,
    GaussianPageEncoding, GaussianPageId, GaussianSHCoefficients, GaussianSogV2Page,
    GaussianSourcePageKey, GaussianSplat, Splat2D,
};
use myth_resources::image::ColorSpace;
#[cfg(feature = "gaussian-sog")]
use myth_scene::NodeHandle;
use myth_scene::RenderCamera;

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
// Static page ids are dense and every page is non-empty. Because one asset is
// capped at u32::MAX splats, u32::MAX can never be a real page index and is a
// stable residency key for the optional whole-asset PackedV1 fast path.
const BATCHED_STATIC_PAGE_ID: GaussianPageId = GaussianPageId::new(u32::MAX);
const SORT_DISPATCH_INDIRECT_OFFSET: u64 = std::mem::size_of::<[u32; 3]>() as u64;
const GS_ACCUMULATION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[cfg(feature = "gaussian-sog")]
const STREAMED_EVALUATION_INTERVAL_FRAMES: u64 = 10;
#[cfg(feature = "gaussian-sog")]
const STREAMED_CAMERA_MOVE_THRESHOLD: f32 = 1.0;
#[cfg(feature = "gaussian-sog")]
const STREAMED_FOV_RELATIVE_THRESHOLD: f32 = 0.02;
#[cfg(feature = "gaussian-sog")]
const STREAMED_INSTANCE_STATE_TTL_FRAMES: u64 = 600;

#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_ACTIVE_SPLAT_BUDGET: usize = 4_000_000;
#[cfg(target_arch = "wasm32")]
const DEFAULT_ACTIVE_SPLAT_BUDGET: usize = 2_000_000;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCompositeSettings {
    flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuRenderSettings {
    gaussian_scaling: f32,
    max_sh_deg: u32,
    mip_splatting: u32,
    kernel_size: f32,
    scene_extent: f32,
    color_space_flag: u32,
    opacity_compensation: f32,
    _pad0: u32,
    active_splat_capacity: u32,
    total_splats: u32,
    _pad1: [u32; 2],
    model_matrix: [f32; 16],
    model_inv_matrix: [f32; 16],
}

/// Per-instance, per-frame selection for one immutable source page.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuPageDispatch {
    source_start: u32,
    source_count: u32,
    selected_count: u32,
    _pad: u32,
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
struct GaussianCompositePipelineKey {
    shader_identity: u64,
    color_format: wgpu::TextureFormat,
    msaa_samples: u32,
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

fn active_splat_capacity(device: &wgpu::Device, total_splats: usize) -> usize {
    if total_splats == 0 {
        return 0;
    }
    let limits = device.limits();
    let by_binding =
        limits.max_storage_buffer_binding_size as usize / std::mem::size_of::<Splat2D>();
    let by_buffer = usize::try_from(limits.max_buffer_size).unwrap_or(usize::MAX)
        / std::mem::size_of::<Splat2D>();
    total_splats
        .min(DEFAULT_ACTIVE_SPLAT_BUDGET)
        .min(by_binding)
        .min(by_buffer)
        .max(1)
}

fn view_workset_active_capacity(device: &wgpu::Device, candidate_count: u64) -> u32 {
    if candidate_count == 0 {
        return 0;
    }
    let limits = device.limits();
    let splat_size = std::mem::size_of::<Splat2D>() as u64;
    let by_binding = limits.max_storage_buffer_binding_size / splat_size;
    let by_buffer = limits.max_buffer_size / splat_size;
    let capacity = candidate_count
        .min(DEFAULT_ACTIVE_SPLAT_BUDGET as u64)
        .min(by_binding)
        .min(by_buffer)
        .max(1);
    u32::try_from(capacity).expect("Gaussian view-workset capacity exceeds u32")
}

#[cfg(feature = "gaussian-sog")]
fn streaming_policy_from_settings(
    settings: GaussianStreamingSettings,
) -> Option<GaussianStreamingPolicy> {
    (settings.lod_base_distance.is_finite()
        && settings.lod_base_distance > 0.0
        && settings.lod_multiplier.is_finite()
        && settings.lod_multiplier >= 1.2
        && settings.behind_penalty.is_finite()
        && settings.behind_penalty >= 1.0)
        .then_some(GaussianStreamingPolicy {
            lod_base_distance: settings.lod_base_distance,
            lod_multiplier: settings.lod_multiplier,
            behind_penalty: settings.behind_penalty,
            splat_budget: settings.scene_splat_budget,
        })
}

#[inline]
fn gaussian_source_kind(page: &GaussianPage) -> GaussianSourceKind {
    match page.encoding() {
        GaussianPageEncoding::LegacyExpanded(_) => GaussianSourceKind::LegacyExpanded,
        GaussianPageEncoding::MythPackedV1(_) => GaussianSourceKind::MythPackedV1,
        GaussianPageEncoding::SogV2Native(_) => GaussianSourceKind::SogV2Native,
    }
}

#[inline]
fn dispatch_source_asset<'a>(
    frame_cloud: &'a GaussianFrameCloud,
    plan: &GaussianPageDispatchPlan,
) -> &'a GaussianAsset {
    #[cfg(not(feature = "gaussian-sog"))]
    let _ = plan;
    #[cfg(feature = "gaussian-sog")]
    if frame_cloud.stream.is_some() {
        return frame_cloud.stream_payload_asset(plan.stream_payload_index);
    }
    &frame_cloud.asset
}

#[inline]
fn dispatch_source_page<'a>(
    frame_cloud: &'a GaussianFrameCloud,
    plan: &GaussianPageDispatchPlan,
) -> &'a GaussianPage {
    #[cfg(feature = "gaussian-sog")]
    if frame_cloud.stream.is_some() {
        return frame_cloud.stream_page(plan.stream_payload_index, plan.frame_page_index);
    }
    &frame_cloud.asset.pages()[plan.frame_page_index as usize]
}

#[cfg(feature = "gaussian-sog")]
fn streamed_instance_view(
    model_matrix: Mat4,
    camera: &RenderCamera,
) -> Option<(Mat4, GaussianStreamingView)> {
    // The preprocess shader maps original COLMAP/SOG coordinates with
    // `(x, -y, -z)` before applying the scene-node transform. LOD distance and
    // leaf culling must use exactly the same source-to-world transform.
    let source_to_world = model_matrix * Mat4::from(gaussian_source_to_render_local_transform());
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

#[cfg(feature = "gaussian-sog")]
fn streamed_leaf_visibility(
    snapshot: &GaussianStreamSnapshot,
    source_to_world: Mat4,
    camera: &RenderCamera,
) -> Vec<bool> {
    snapshot
        .manifest()
        .leaves()
        .iter()
        .map(|leaf| {
            let (min, max) = transformed_streamed_bounds(leaf.bounds(), source_to_world);
            camera.frustum.intersects_box(min, max)
        })
        .collect()
}

#[cfg(feature = "gaussian-sog")]
fn transformed_streamed_bounds(
    bounds: myth_assets::loaders::streamed_sog::StreamedSogBounds,
    transform: Mat4,
) -> (Vec3, Vec3) {
    let source_min = Vec3::from(bounds.min());
    let source_max = Vec3::from(bounds.max());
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

#[cfg(feature = "gaussian-sog")]
fn streamed_model_signature(model: Mat4) -> [u32; 16] {
    model.to_cols_array().map(f32::to_bits)
}

#[cfg(feature = "gaussian-sog")]
fn streamed_evaluation_required(
    state: Option<&StreamedGaussianInstanceState>,
    pending: &PendingStreamedInstance,
    asset_version: u32,
    leaf_count: usize,
    policy: GaussianStreamingPolicy,
    camera_position: Vec3,
    frame_epoch: u64,
) -> bool {
    let Some(cache) = state.and_then(|state| state.evaluation.as_ref()) else {
        return true;
    };
    if cache.asset_version != asset_version
        || cache.model_signature != streamed_model_signature(pending.model_matrix)
        || cache.policy != policy
        || cache.leaves.len() != leaf_count
    {
        return true;
    }
    let camera_moved =
        cache.camera_position.distance(camera_position) > STREAMED_CAMERA_MOVE_THRESHOLD;
    let relative_change = |current: f32, previous: f32| {
        (current - previous).abs() / previous.abs().max(f32::EPSILON)
            > STREAMED_FOV_RELATIVE_THRESHOLD
    };
    let camera_changed = camera_moved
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

#[cfg(feature = "gaussian-sog")]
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

/// Updates one leaf exactly once for the frame. A completed target becomes
/// active now, but a subsequent finer target is deliberately deferred until
/// the next call/frame.
#[cfg(feature = "gaussian-sog")]
fn update_streamed_leaf_state(
    state: &mut StreamedLeafState,
    leaf: &StreamedSogLeaf,
    desired: StreamedSogRangeId,
    target_is_ready: impl FnOnce(StreamedSogRangeId) -> bool,
) {
    let candidate = streamed_transition_candidate(*state, leaf, desired);
    if state.target != candidate {
        state.target = candidate;
    }
    if let Some(target) = state.target
        && target_is_ready(target)
    {
        state.active = Some(target);
        state.target = None;
        state.active_gpu_valid = true;
    }
}

#[cfg(feature = "gaussian-sog")]
fn streamed_ready_fallback(
    leaf: &StreamedSogLeaf,
    active: StreamedSogRangeId,
    mut is_ready: impl FnMut(StreamedSogRangeId) -> bool,
) -> Option<StreamedSogRangeId> {
    // Prefer the nearest coarser representation. The final reverse scan also
    // handles sparse/non-monotonic manifests defensively; validated streamed
    // sources normally keep the coarsest bootstrap range CPU-ready.
    for lod in active.lod_level() + 1..leaf.lods().len() as u32 {
        if let Some(range) = leaf.lod(lod)
            && is_ready(range.id())
        {
            return Some(range.id());
        }
    }
    leaf.lods()
        .iter()
        .rev()
        .flatten()
        .map(|range| range.id())
        .find(|range| *range != active && is_ready(*range))
}

#[cfg(feature = "gaussian-sog")]
fn streamed_payload_is_gpu_resident(
    snapshot: &GaussianStreamSnapshot,
    id: GaussianStreamPayloadId,
    residency: &GaussianRenderAttemptView<GaussianGpuPage>,
    handle: GaussianCloudHandle,
) -> bool {
    snapshot.payload(id).is_some_and(|payload| {
        payload
            .pages()
            .all(|segment| residency.page(handle, segment.key()).is_some())
    })
}

#[cfg(feature = "gaussian-sog")]
fn append_streamed_payload_segments(
    snapshot: &GaussianStreamSnapshot,
    id: GaussianStreamPayloadId,
    output: &mut Vec<StreamedPagePlan>,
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
        output.push(StreamedPagePlan {
            payload_index,
            page_index: segment.physical_page_index(),
            source_page_key: segment.key(),
            point_count: u32::try_from(segment.page().point_count())
                .expect("Gaussian physical stream page exceeds u32"),
            source_start: segment.source_start(),
            source_count: segment.count(),
            source_kind: gaussian_source_kind(segment.page()),
        });
    }
}

#[cfg(feature = "gaussian-sog")]
fn merge_streamed_active_segments(mut pages: Vec<StreamedPagePlan>) -> Vec<StreamedPagePlan> {
    pages.sort_unstable_by(|left, right| {
        (left.source_page_key, left.source_start).cmp(&(right.source_page_key, right.source_start))
    });
    let mut merged: Vec<StreamedPagePlan> = Vec::with_capacity(pages.len());
    for page in pages {
        if let Some(previous) = merged.last_mut()
            && previous.source_page_key == page.source_page_key
        {
            let previous_end = previous
                .source_start
                .checked_add(previous.source_count)
                .expect("Gaussian stream segment end overflowed u32");
            let page_end = page
                .source_start
                .checked_add(page.source_count)
                .expect("Gaussian stream segment end overflowed u32");
            if page.source_start <= previous_end {
                debug_assert_eq!(previous.point_count, page.point_count);
                debug_assert_eq!(previous.source_kind, page.source_kind);
                previous.source_count = previous_end.max(page_end) - previous.source_start;
                continue;
            }
        }
        merged.push(page);
    }
    merged
}

#[cfg(feature = "gaussian-sog")]
#[derive(Clone, Copy, Default)]
struct StreamDemandAccumulator {
    references: u32,
    priority: f32,
}

#[cfg(feature = "gaussian-sog")]
fn add_stream_demand(
    demands: &mut FxHashMap<
        GaussianCloudHandle,
        FxHashMap<StreamedSogRangeId, StreamDemandAccumulator>,
    >,
    handle: GaussianCloudHandle,
    range: StreamedSogRangeId,
    priority: f32,
) {
    let demand = demands.entry(handle).or_default().entry(range).or_default();
    demand.references = demand.references.saturating_add(1);
    demand.priority = demand.priority.max(priority);
}

/// Whether fully active indexed PackedV1 pages can share one GPU dispatch.
///
/// This fast path coalesces all CPU pages into one upload/residency unit when
/// they share one appearance table and the combined compact source fits one
/// storage-buffer binding. It is valid on the cold frame as well as warm ones.
fn can_batch_packed_asset(device: &wgpu::Device, asset: &GaussianAsset) -> bool {
    if asset.pages().len() < 2
        || active_splat_capacity(device, asset.num_points()) < asset.num_points()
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

fn align_up(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment > 0);
    value.div_ceil(alignment) * alignment
}

fn pack_page_dispatch_settings<I>(dispatches: I, stride: u64) -> Vec<u8>
where
    I: ExactSizeIterator<Item = (u32, u32, u32)>,
{
    let packed_size = stride
        .checked_mul(dispatches.len() as u64)
        .and_then(|size| usize::try_from(size).ok())
        .expect("Gaussian page dispatch settings exceed host capacity");
    let mut packed = vec![0u8; packed_size];
    for (index, (source_start, source_count, selected_count)) in dispatches.enumerate() {
        let offset = usize::try_from(stride)
            .expect("Gaussian page dispatch stride exceeds host capacity")
            .checked_mul(index)
            .expect("Gaussian page dispatch offset overflowed usize");
        let settings = GpuPageDispatch {
            source_start,
            source_count,
            selected_count,
            _pad: 0,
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

/// Remaps a legacy page to a bounded page-local SH table.
fn localize_legacy_sh_table(
    page: &GaussianLegacyPage,
) -> (Vec<GaussianSplat>, Vec<GaussianSHCoefficients>) {
    let mut remap = FxHashMap::default();
    let mut local_splats = Vec::with_capacity(page.splats().len());
    let mut local_table = Vec::new();
    for source in page.splats().iter().copied() {
        let local_index = if let Some(&local_index) = remap.get(&source.sh_idx) {
            local_index
        } else {
            let local_index = u32::try_from(remap.len())
                .expect("Gaussian page-local legacy SH record count exceeds u32");
            local_table.push(page.sh_table()[source.sh_idx as usize]);
            remap.insert(source.sh_idx, local_index);
            local_index
        };
        let mut splat = source;
        splat.sh_idx = local_index;
        local_splats.push(splat);
    }
    (local_splats, local_table)
}

#[derive(Clone, Copy)]
struct GaussianSortPipelines {
    radix_passes: [GaussianRadixPassPipelines; SORT_PASSES],
    prefix_scan: [ComputePipelineId; SORT_MAX_SCAN_LEVELS],
    prefix_add: [ComputePipelineId; SORT_MAX_SCAN_LEVELS - 1],
}

#[derive(Clone, Copy)]
struct GaussianInstancePlan {
    workset_index: u32,
    asset_index: u32,
    handle: GaussianCloudHandle,
    num_points: u32,
    active_capacity: u32,
    page_plan_start: u32,
    page_plan_count: u32,
    sh_degree: u32,
    mip_splatting: bool,
    kernel_size: f32,
    scene_extent: f32,
    color_space_flag: u32,
    opacity_compensation: f32,
    model_matrix: [f32; 16],
}

/// One camera-dependent, compatibility-homogeneous projected-splat domain.
///
/// Source pages from every referenced instance append into the same buffers;
/// consequently `active_capacity` is a view-workset cap, not a per-instance
/// allowance. The workset remains RDG-transient because its splats contain
/// screen-space projection and camera-dependent SH colour.
#[derive(Clone, Copy)]
struct GaussianViewWorksetPlan {
    color_space_flag: u32,
    candidate_count: u64,
    active_capacity: u32,
    instance_plan_start: u32,
    instance_plan_count: u32,
    sort_layout: SortBufferLayout,
}

#[derive(Clone, Copy)]
struct GaussianPageDispatchPlan {
    instance_plan_index: u32,
    asset_index: u32,
    /// Frame-owner lookup. This is deliberately distinct from residency key.
    frame_page_index: u32,
    #[cfg(feature = "gaussian-sog")]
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
    selected_count: u32,
}

#[cfg(feature = "gaussian-sog")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StreamedGaussianInstanceKey {
    scene_id: u32,
    camera_id: u128,
    node_handle: NodeHandle,
    handle: GaussianCloudHandle,
    source_identity: u64,
}

#[cfg(feature = "gaussian-sog")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StreamedLeafState {
    active: Option<StreamedSogRangeId>,
    target: Option<StreamedSogRangeId>,
    active_gpu_valid: bool,
}

#[cfg(feature = "gaussian-sog")]
#[derive(Debug, Default)]
struct StreamedGaussianInstanceState {
    leaves: Vec<StreamedLeafState>,
    environment_active: bool,
    last_seen_epoch: u64,
    evaluation: Option<StreamedEvaluationCache>,
}

#[cfg(feature = "gaussian-sog")]
#[derive(Clone, Copy, Debug)]
struct CachedStreamedLeafSelection {
    visible: bool,
    desired: Option<StreamedSogRangeId>,
    world_distance: f32,
}

#[cfg(feature = "gaussian-sog")]
#[derive(Debug)]
struct StreamedEvaluationCache {
    frame_epoch: u64,
    asset_version: u32,
    model_signature: [u32; 16],
    camera_position: Vec3,
    tan_half_vertical_fov: f32,
    tan_half_horizontal_fov: f32,
    policy: GaussianStreamingPolicy,
    leaves: Vec<CachedStreamedLeafSelection>,
}

#[cfg(feature = "gaussian-sog")]
#[derive(Debug, Default)]
struct StreamedSceneEvaluationState {
    instance_keys: FxHashSet<StreamedGaussianInstanceKey>,
    static_splat_count: u64,
    last_seen_epoch: u64,
}

#[cfg(feature = "gaussian-sog")]
struct PendingStreamedInstance {
    key: StreamedGaussianInstanceKey,
    asset_index: u32,
    model_matrix: Mat4,
    source_to_world: Mat4,
    view: GaussianStreamingView,
    distance_sq: f32,
}

#[cfg(feature = "gaussian-sog")]
#[derive(Clone, Copy)]
struct StreamedPagePlan {
    payload_index: u32,
    page_index: u32,
    source_page_key: GaussianSourcePageKey,
    point_count: u32,
    source_start: u32,
    source_count: u32,
    source_kind: GaussianSourceKind,
}

struct OrderedGaussianPlan {
    plan: GaussianInstancePlan,
    distance_sq: f32,
    #[cfg(feature = "gaussian-sog")]
    streamed_pages: Option<Vec<StreamedPagePlan>>,
}

#[derive(Clone)]
struct ReusableGaussianTable {
    identity: GaussianSharedTableIdentity,
    buffer: Arc<Tracked<wgpu::Buffer>>,
    size: u64,
}

pub(crate) struct GaussianExtract {
    assets: Vec<GaussianFrameCloud>,
    worksets: Vec<GaussianViewWorksetPlan>,
    plans: Vec<GaussianInstancePlan>,
    page_plans: Vec<GaussianPageDispatchPlan>,
    composite_settings: GpuCompositeSettings,
    sort_config: GaussianSortConfig,
    page_dispatch_stride: u64,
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
pub(crate) struct GaussianSnapshot<'a> {
    batch: GaussianFrameBatchId,
    worksets: &'a [GaussianViewWorksetPlan],
    plans: &'a [GaussianInstancePlan],
    page_plans: &'a [GaussianPageDispatchPlan],
    composite_settings: GpuCompositeSettings,
    sort_config: GaussianSortConfig,
    page_dispatch_stride: u64,
    global_state_key: GlobalStateKey,
}

impl GaussianSnapshot<'_> {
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

#[derive(Clone, Copy)]
struct GaussianViewWorksetRenderState {
    buffers: GaussianViewWorksetBuffers,
    render_bg: Option<PreparedBindGroupId>,
}

struct GaussianComputeResources {
    preprocess_pipelines: [Option<ComputePipelineId>; 3],
    preprocess_pipeline_keys: [Option<GaussianPreprocessPipelineKey>; 3],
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

struct GaussianCompositeResources {
    pipeline: Option<RenderPipelineId>,
    pipeline_key: Option<GaussianCompositePipelineKey>,
    composite_layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

pub struct GaussianSplattingFeature {
    compute: GaussianComputeResources,
    render: GaussianRenderResources,
    composite: GaussianCompositeResources,
    mixed_color_space_warned: bool,
    #[cfg(feature = "gaussian-sog")]
    streaming_policy: GaussianStreamingPolicy,
    #[cfg(feature = "gaussian-sog")]
    streaming_policy_warning_emitted: bool,
    #[cfg(feature = "gaussian-sog")]
    streamed_instances: FxHashMap<StreamedGaussianInstanceKey, StreamedGaussianInstanceState>,
    #[cfg(feature = "gaussian-sog")]
    streamed_scenes: FxHashMap<(u32, u128), StreamedSceneEvaluationState>,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GaussianStaticCacheIdentity {
    preprocess_pipelines: [Option<usize>; 3],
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
                preprocess_pipelines: [None; 3],
                preprocess_pipeline_keys: [None; 3],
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
            composite: GaussianCompositeResources {
                pipeline: None,
                pipeline_key: None,
                composite_layout: None,
            },
            mixed_color_space_warned: false,
            #[cfg(feature = "gaussian-sog")]
            streaming_policy: streaming_policy_from_settings(GaussianStreamingSettings::default())
                .expect("default Gaussian streaming settings must be valid"),
            #[cfg(feature = "gaussian-sog")]
            streaming_policy_warning_emitted: false,
            #[cfg(feature = "gaussian-sog")]
            streamed_instances: FxHashMap::default(),
            #[cfg(feature = "gaussian-sog")]
            streamed_scenes: FxHashMap::default(),
        }
    }

    #[cfg(feature = "gaussian-sog")]
    #[must_use]
    pub(crate) fn with_policies(
        residency: GaussianResidencyPolicy,
        streaming: GaussianStreamingSettings,
    ) -> Self {
        let mut feature = Self::with_residency_policy(residency);
        feature.set_streaming_policy(streaming);
        feature
    }

    /// Captures only graph-shaping metadata plus exact-version Arc owners.
    /// No WGPU resource is created or uploaded here.
    #[must_use]
    pub(crate) fn extract(
        &mut self,
        scene: &ExtractedScene,
        assets: &AssetServer,
        camera: &RenderCamera,
        device: &wgpu::Device,
        residency: &GaussianRenderAttemptView<GaussianGpuPage>,
        frame_epoch: u64,
    ) -> Option<GaussianExtract> {
        #[cfg(not(feature = "gaussian-sog"))]
        let _ = (residency, frame_epoch);
        #[cfg(feature = "gaussian-sog")]
        {
            // This call is authoritative even when the scene contains no
            // visible streamed instance. Repeating it for another view in the
            // same renderer frame is intentionally idempotent.
            let _ = assets.begin_gaussian_stream_demand_epoch(frame_epoch);
            self.streamed_instances.retain(|_, state| {
                frame_epoch.saturating_sub(state.last_seen_epoch)
                    <= STREAMED_INSTANCE_STATE_TTL_FRAMES
            });
            self.streamed_scenes.retain(|_, state| {
                frame_epoch.saturating_sub(state.last_seen_epoch)
                    <= STREAMED_INSTANCE_STATE_TTL_FRAMES
            });
        }

        let sort_config = GaussianSortConfig::for_device(device);
        let mut frame_assets = Vec::new();
        let mut asset_indices = FxHashMap::default();
        let mut ordered_plans: Vec<OrderedGaussianPlan> = Vec::new();
        #[cfg(feature = "gaussian-sog")]
        let mut pending_streamed = Vec::new();
        #[cfg(feature = "gaussian-sog")]
        let mut static_candidate_counts = [0_u64; 2];

        for instance in scene.gaussian_instances() {
            if !instance.visible {
                continue;
            }
            let cloud_handle = instance.cloud_handle;
            // Capture one exact asset version per handle for the whole graph.
            // A concurrent replacement between two instances must not make one
            // frame contain two versions that compete for the same cache slot.
            let asset_index = if let Some(&index) = asset_indices.get(&cloud_handle) {
                index
            } else {
                let Some((cloud, version)) = assets.gaussian_clouds.get_entry(cloud_handle) else {
                    continue;
                };
                if cloud.is_streaming_metadata() {
                    #[cfg(not(feature = "gaussian-sog"))]
                    continue;
                    #[cfg(feature = "gaussian-sog")]
                    {
                        let Some(stream) = assets.gaussian_stream_snapshot(cloud_handle) else {
                            continue;
                        };
                        debug_assert_eq!(stream.source_identity(), cloud.source_identity());
                        let index = u32::try_from(frame_assets.len())
                            .expect("Gaussian frame asset count exceeds u32");
                        frame_assets.push(GaussianFrameCloud {
                            handle: cloud_handle,
                            // GPU replacement authority is the top-level
                            // AssetStorage generation, never cache_revision().
                            version,
                            batched: false,
                            fully_resident: false,
                            asset: cloud.clone(),
                            stream: Some(stream),
                        });
                        asset_indices.insert(cloud_handle, index);
                        index
                    }
                } else {
                    let index = u32::try_from(frame_assets.len())
                        .expect("Gaussian frame asset count exceeds u32");
                    let batched = can_batch_packed_asset(device, &cloud);
                    let fully_resident = if batched {
                        self.compute.residency.source_has_resident_pages(
                            cloud_handle,
                            cloud.source_identity(),
                            [BATCHED_STATIC_PAGE_ID.into()],
                        )
                    } else {
                        self.compute.residency.source_has_resident_pages(
                            cloud_handle,
                            cloud.source_identity(),
                            cloud.pages().iter().map(|page| page.id().into()),
                        )
                    };
                    frame_assets.push(GaussianFrameCloud {
                        handle: cloud_handle,
                        version,
                        batched,
                        fully_resident,
                        asset: cloud.clone(),
                        #[cfg(feature = "gaussian-sog")]
                        stream: None,
                    });
                    asset_indices.insert(cloud_handle, index);
                    index
                }
            };
            let cloud = frame_assets[asset_index as usize].asset.clone();

            #[cfg(feature = "gaussian-sog")]
            if let Some(snapshot) = frame_assets[asset_index as usize].stream.as_ref() {
                let Some((source_to_world, view)) =
                    streamed_instance_view(instance.world_matrix, camera)
                else {
                    continue;
                };
                let local_center = cloud.center();
                let world_center = source_to_world.transform_point3(local_center);
                pending_streamed.push(PendingStreamedInstance {
                    key: StreamedGaussianInstanceKey {
                        scene_id: scene.scene_id,
                        camera_id: camera.camera_id,
                        node_handle: instance.node_handle,
                        handle: cloud_handle,
                        source_identity: snapshot.source_identity(),
                    },
                    asset_index,
                    model_matrix: instance.world_matrix,
                    source_to_world,
                    view,
                    distance_sq: Vec3::from(camera.position).distance_squared(world_center),
                });
                continue;
            }

            let num_points = u32::try_from(cloud.num_points())
                .expect("Gaussian asset exceeds u32 point capacity");
            let active_capacity = u32::try_from(active_splat_capacity(device, cloud.num_points()))
                .expect("Gaussian active capacity exceeds u32");
            let settings = cloud.settings();
            let model_matrix = instance.world_matrix;
            let source_to_world =
                model_matrix * Mat4::from(gaussian_source_to_render_local_transform());
            let local_center = cloud.center();
            let world_center = Vec3A::from(source_to_world.transform_point3(local_center));
            let distance_sq = camera.position.distance_squared(world_center);
            let color_space_flag = match settings.color_space {
                ColorSpace::Linear => 0,
                ColorSpace::Srgb => 1,
            };
            #[cfg(feature = "gaussian-sog")]
            {
                static_candidate_counts[color_space_flag as usize] = static_candidate_counts
                    [color_space_flag as usize]
                    .saturating_add(u64::from(num_points));
            }

            ordered_plans.push(OrderedGaussianPlan {
                plan: GaussianInstancePlan {
                    workset_index: 0,
                    asset_index,
                    handle: cloud_handle,
                    num_points,
                    active_capacity,
                    page_plan_start: 0,
                    page_plan_count: 0,
                    sh_degree: cloud.sh_degree(),
                    mip_splatting: settings.mip_splatting,
                    kernel_size: settings.kernel_size,
                    scene_extent: cloud.scene_extent().max(1e-5),
                    color_space_flag,
                    opacity_compensation: settings.opacity_compensation,
                    model_matrix: model_matrix.to_cols_array(),
                },
                distance_sq,
                #[cfg(feature = "gaussian-sog")]
                streamed_pages: None,
            });
        }

        #[cfg(feature = "gaussian-sog")]
        {
            // Static instances consume the same per-view compatibility workset
            // caps as streamed instances. Count each colour-space domain once;
            // summing a full cap per instance would make the logical LOD budget
            // disagree with the buffers and selections built later in this frame.
            let static_splat_count = static_candidate_counts
                .into_iter()
                .map(|count| u64::from(view_workset_active_capacity(device, count)))
                .sum();
            let scene_evaluation_key = (scene.scene_id, camera.camera_id);
            let current_instance_keys: FxHashSet<_> =
                pending_streamed.iter().map(|pending| pending.key).collect();
            let scene_changed =
                self.streamed_scenes
                    .get(&scene_evaluation_key)
                    .is_none_or(|cached| {
                        cached.static_splat_count != static_splat_count
                            || cached.instance_keys != current_instance_keys
                    });
            let camera_position = Vec3::from(camera.position);
            let evaluation_required = !pending_streamed.is_empty()
                && (scene_changed
                    || pending_streamed.iter().any(|pending| {
                        let frame_cloud = &frame_assets[pending.asset_index as usize];
                        let leaf_count = frame_cloud
                            .stream
                            .as_ref()
                            .expect("pending streamed instance lost its frame snapshot")
                            .manifest()
                            .leaves()
                            .len();
                        streamed_evaluation_required(
                            self.streamed_instances.get(&pending.key),
                            pending,
                            frame_cloud.version,
                            leaf_count,
                            self.streaming_policy,
                            camera_position,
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
                        streamed_leaf_visibility(snapshot, pending.source_to_world, camera)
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
                        }
                    })
                    .collect::<Vec<_>>();
                match plan_streamed_sog_scene_lods(
                    &inputs,
                    static_splat_count,
                    self.streaming_policy,
                ) {
                    Ok(scene_plan) => {
                        for (pending, plan) in
                            pending_streamed.iter().zip(scene_plan.into_instances())
                        {
                            let frame_cloud = &frame_assets[pending.asset_index as usize];
                            let snapshot = frame_cloud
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
                                asset_version: frame_cloud.version,
                                model_signature: streamed_model_signature(pending.model_matrix),
                                camera_position,
                                tan_half_vertical_fov: pending.view.tan_half_vertical_fov,
                                tan_half_horizontal_fov: pending.view.tan_half_horizontal_fov,
                                policy: self.streaming_policy,
                                leaves,
                            });
                        }
                        self.streamed_scenes.insert(
                            scene_evaluation_key,
                            StreamedSceneEvaluationState {
                                instance_keys: current_instance_keys,
                                static_splat_count,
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
                        static_splat_count,
                        last_seen_epoch: frame_epoch,
                    },
                );
            }
            if let Some(cached) = self.streamed_scenes.get_mut(&scene_evaluation_key) {
                cached.last_seen_epoch = frame_epoch;
            }

            let mut demands: FxHashMap<
                GaussianCloudHandle,
                FxHashMap<StreamedSogRangeId, StreamDemandAccumulator>,
            > = FxHashMap::default();
            for pending in pending_streamed {
                let frame_cloud = &frame_assets[pending.asset_index as usize];
                let snapshot = frame_cloud
                    .stream
                    .as_ref()
                    .expect("streamed frame cloud lost its exact snapshot")
                    .clone();
                residency.observe_source(
                    frame_cloud.handle,
                    frame_cloud.version,
                    frame_cloud.residency_identity(),
                );
                let state = self.streamed_instances.entry(pending.key).or_default();
                if frame_epoch.saturating_sub(state.last_seen_epoch) > 1 {
                    state.environment_active = false;
                    for leaf in &mut state.leaves {
                        leaf.active_gpu_valid = false;
                    }
                }
                state.last_seen_epoch = frame_epoch;
                let Some(evaluation) = state.evaluation.as_ref() else {
                    continue;
                };
                if state.leaves.len() != snapshot.manifest().leaves().len() {
                    state.leaves =
                        vec![StreamedLeafState::default(); snapshot.manifest().leaves().len()];
                    state.environment_active = false;
                }
                debug_assert_eq!(evaluation.leaves.len(), state.leaves.len());

                let mut active_segments = Vec::new();
                let mut target_segments = Vec::new();
                if snapshot.manifest().environment().is_some() {
                    if !state.environment_active {
                        state.environment_active = streamed_payload_is_gpu_resident(
                            &snapshot,
                            GaussianStreamPayloadId::Environment,
                            residency,
                            frame_cloud.handle,
                        );
                    }
                    append_streamed_payload_segments(
                        &snapshot,
                        GaussianStreamPayloadId::Environment,
                        if state.environment_active {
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
                        state.leaves[leaf_index].active_gpu_valid = false;
                        continue;
                    }
                    let desired = selection
                        .desired
                        .expect("visible streamed leaf must have a desired LOD");
                    let leaf_state = &mut state.leaves[leaf_index];
                    update_streamed_leaf_state(leaf_state, leaf, desired, |target| {
                        streamed_payload_is_gpu_resident(
                            &snapshot,
                            GaussianStreamPayloadId::Range(target),
                            residency,
                            frame_cloud.handle,
                        )
                    });

                    let priority = (1.0 + selection.world_distance.max(0.0)).recip();
                    if let Some(active) = leaf_state.active {
                        add_stream_demand(&mut demands, frame_cloud.handle, active, priority);
                        let active_id = GaussianStreamPayloadId::Range(active);
                        let cpu_payload_available = snapshot.payload(active_id).is_some();
                        let resident_for_draw = cpu_payload_available
                            && (leaf_state.active_gpu_valid
                                || streamed_payload_is_gpu_resident(
                                    &snapshot,
                                    active_id,
                                    residency,
                                    frame_cloud.handle,
                                ));
                        leaf_state.active_gpu_valid = resident_for_draw;
                        if resident_for_draw {
                            append_streamed_payload_segments(
                                &snapshot,
                                active_id,
                                &mut active_segments,
                            );
                        } else {
                            // Re-establish an evicted logical active atomically;
                            // never expose only the subset uploaded this frame.
                            if cpu_payload_available {
                                append_streamed_payload_segments(
                                    &snapshot,
                                    active_id,
                                    &mut target_segments,
                                );
                            }
                            if let Some(fallback) = streamed_ready_fallback(leaf, active, |range| {
                                snapshot
                                    .payload(GaussianStreamPayloadId::Range(range))
                                    .is_some()
                            }) {
                                add_stream_demand(
                                    &mut demands,
                                    frame_cloud.handle,
                                    fallback,
                                    priority,
                                );
                                let fallback_id = GaussianStreamPayloadId::Range(fallback);
                                append_streamed_payload_segments(
                                    &snapshot,
                                    fallback_id,
                                    if streamed_payload_is_gpu_resident(
                                        &snapshot,
                                        fallback_id,
                                        residency,
                                        frame_cloud.handle,
                                    ) {
                                        &mut active_segments
                                    } else {
                                        &mut target_segments
                                    },
                                );
                            }
                        }
                    }
                    if let Some(target) = leaf_state.target {
                        add_stream_demand(&mut demands, frame_cloud.handle, target, priority);
                        append_streamed_payload_segments(
                            &snapshot,
                            GaussianStreamPayloadId::Range(target),
                            &mut target_segments,
                        );
                    }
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
                for mut target in target_segments {
                    if requested_keys.insert(target.source_page_key) {
                        target.source_start = 0;
                        target.source_count = 0;
                        streamed_pages.push(target);
                    }
                }
                if streamed_pages.is_empty() {
                    continue;
                }

                let metadata = &frame_cloud.asset;
                let settings = metadata.settings();
                ordered_plans.push(OrderedGaussianPlan {
                    plan: GaussianInstancePlan {
                        workset_index: 0,
                        asset_index: pending.asset_index,
                        handle: frame_cloud.handle,
                        num_points,
                        // Assigned from the complete compatibility workset.
                        active_capacity: 0,
                        page_plan_start: 0,
                        page_plan_count: 0,
                        sh_degree: metadata.sh_degree(),
                        mip_splatting: settings.mip_splatting,
                        kernel_size: settings.kernel_size,
                        scene_extent: metadata.scene_extent().max(1e-5),
                        color_space_flag: match settings.color_space {
                            ColorSpace::Linear => 0,
                            ColorSpace::Srgb => 1,
                        },
                        opacity_compensation: settings.opacity_compensation,
                        // Shader performs the source `(x,-y,-z)` transform.
                        model_matrix: pending.model_matrix.to_cols_array(),
                    },
                    distance_sq: pending.distance_sq,
                    streamed_pages: Some(streamed_pages),
                });
            }

            for (handle, source_demands) in demands {
                let mut source_demands = source_demands.into_iter().collect::<Vec<_>>();
                source_demands.sort_unstable_by_key(|(range, _)| *range);
                let source_demands = source_demands
                    .into_iter()
                    .map(|(range, demand)| GaussianStreamLodDemand {
                        range,
                        references: demand.references,
                        priority: demand.priority,
                    })
                    .collect::<Vec<_>>();
                let _ = assets.submit_gaussian_stream_demands(handle, frame_epoch, &source_demands);
            }
        }

        ordered_plans.sort_by(|left, right| {
            left.distance_sq
                .partial_cmp(&right.distance_sq)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if ordered_plans.is_empty() {
            return None;
        }

        let first_color_space = ordered_plans[0].plan.color_space_flag;
        let mixed_color_space = ordered_plans
            .iter()
            .any(|ordered| ordered.plan.color_space_flag != first_color_space);
        if mixed_color_space && !self.mixed_color_space_warned {
            log::warn!(
                "Gaussian splatting accumulation expects a consistent cloud color space; mixed clouds are globally sorted only within compatible color-space worksets and composite using the nearest workset's color space"
            );
            self.mixed_color_space_warned = true;
        }

        // Keep the nearest workset first so composite behaviour for mixed
        // colour spaces remains compatible with the previous implementation.
        // `sort_by_key` is stable, retaining near-to-far instance order inside
        // each compatibility group.
        ordered_plans.sort_by_key(|ordered| {
            (
                u8::from(ordered.plan.color_space_flag != first_color_space),
                ordered.plan.color_space_flag,
            )
        });

        let mut compatibility_candidate_counts = [0_u64; 2];
        for ordered in &ordered_plans {
            let color_index = ordered.plan.color_space_flag as usize;
            compatibility_candidate_counts[color_index] = compatibility_candidate_counts
                [color_index]
                .checked_add(u64::from(ordered.plan.num_points))
                .expect("Gaussian compatibility-workset candidate count overflowed u64");
        }
        for ordered in &ordered_plans {
            let color_index = ordered.plan.color_space_flag as usize;
            let active_capacity =
                view_workset_active_capacity(device, compatibility_candidate_counts[color_index]);
            let frame_cloud = &mut frame_assets[ordered.plan.asset_index as usize];
            if frame_cloud.batched
                && compatibility_candidate_counts[color_index] > u64::from(active_capacity)
            {
                // The whole-asset path may only dispatch a fully selected
                // source. Fall back to the original bounded pages for this
                // view, and recompute both upload priority and table reuse from
                // the actual packing mode used by the page plans below.
                frame_cloud.batched = false;
                frame_cloud.fully_resident = self.compute.residency.source_has_resident_pages(
                    frame_cloud.handle,
                    frame_cloud.residency_identity(),
                    frame_cloud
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
        let mut ordered_plans = ordered_plans.into_iter().peekable();
        while let Some(color_space_flag) = ordered_plans
            .peek()
            .map(|ordered| ordered.plan.color_space_flag)
        {
            let compatibility_candidate_count =
                compatibility_candidate_counts[color_space_flag as usize];
            let compatibility_active_capacity =
                view_workset_active_capacity(device, compatibility_candidate_count);
            let workset_index =
                u32::try_from(worksets.len()).expect("Gaussian view-workset count exceeds u32");
            let instance_plan_start =
                u32::try_from(plans.len()).expect("Gaussian instance plan count exceeds u32");
            let workset_page_start = page_plans.len();
            let mut candidate_count = 0_u64;

            while ordered_plans
                .peek()
                .is_some_and(|ordered| ordered.plan.color_space_flag == color_space_flag)
            {
                let ordered = ordered_plans
                    .next()
                    .expect("peeked Gaussian instance plan vanished");
                let mut plan = ordered.plan;
                plan.workset_index = workset_index;
                let instance_plan_index =
                    u32::try_from(plans.len()).expect("Gaussian instance plan count exceeds u32");
                plan.page_plan_start =
                    u32::try_from(page_plans.len()).expect("Gaussian page plan count exceeds u32");

                #[cfg(feature = "gaussian-sog")]
                if let Some(streamed_pages) = ordered.streamed_pages {
                    let mut selection_offset = 0_u64;
                    for page in streamed_pages {
                        page_plans.push(GaussianPageDispatchPlan {
                            instance_plan_index,
                            asset_index: plan.asset_index,
                            frame_page_index: page.page_index,
                            stream_payload_index: page.payload_index,
                            source_page_key: page.source_page_key,
                            batched: false,
                            source_kind: page.source_kind,
                            point_count: page.point_count,
                            source_start: page.source_start,
                            source_count: page.source_count,
                            selection_offset,
                            // Reassigned across the complete view workset below.
                            selected_count: page.source_count,
                        });
                        selection_offset = selection_offset
                            .checked_add(u64::from(page.source_count))
                            .expect("Gaussian streamed selection offset overflowed u64");
                    }
                    debug_assert_eq!(selection_offset, u64::from(plan.num_points));
                    plan.page_plan_count = u32::try_from(page_plans.len())
                        .expect("Gaussian page plan count exceeds u32")
                        - plan.page_plan_start;
                    candidate_count = candidate_count
                        .checked_add(u64::from(plan.num_points))
                        .expect("Gaussian view-workset candidate count overflowed u64");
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
                        instance_plan_index,
                        asset_index: plan.asset_index,
                        frame_page_index: 0,
                        #[cfg(feature = "gaussian-sog")]
                        stream_payload_index: 0,
                        source_page_key: BATCHED_STATIC_PAGE_ID.into(),
                        batched: true,
                        source_kind: GaussianSourceKind::MythPackedV1,
                        point_count: plan.num_points,
                        source_start: 0,
                        source_count: plan.num_points,
                        selection_offset: 0,
                        selected_count: plan.num_points,
                    });
                } else {
                    let model_matrix = Mat4::from_cols_array(&plan.model_matrix);
                    let source_to_world =
                        model_matrix * Mat4::from(gaussian_source_to_render_local_transform());
                    let mut append_page = |page_index: usize, page: &GaussianPage| {
                        let point_count = u32::try_from(page.point_count())
                            .expect("Gaussian page point count exceeds u32");
                        page_plans.push(GaussianPageDispatchPlan {
                            instance_plan_index,
                            asset_index: plan.asset_index,
                            frame_page_index: u32::try_from(page_index)
                                .expect("Gaussian page index exceeds u32"),
                            #[cfg(feature = "gaussian-sog")]
                            stream_payload_index: 0,
                            source_page_key: page.id().into(),
                            batched: false,
                            source_kind: gaussian_source_kind(page),
                            point_count,
                            source_start: 0,
                            source_count: point_count,
                            selection_offset: page.point_offset(),
                            selected_count: point_count,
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
                candidate_count = candidate_count
                    .checked_add(u64::from(plan.num_points))
                    .expect("Gaussian view-workset candidate count overflowed u64");
                plans.push(plan);
            }

            let instance_plan_end = plans.len();
            debug_assert_eq!(candidate_count, compatibility_candidate_count);
            let active_capacity = compatibility_active_capacity;
            let mut instance_offset = 0_u64;
            let mut selected_total = 0_u64;
            for instance in &mut plans[instance_plan_start as usize..instance_plan_end] {
                let page_start = instance.page_plan_start as usize;
                let page_end = page_start + instance.page_plan_count as usize;
                let mut instance_selected = 0_u64;
                for page in &mut page_plans[page_start..page_end] {
                    page.selected_count = page_active_splat_count(
                        instance_offset
                            .checked_add(page.selection_offset)
                            .expect("Gaussian global selection offset overflowed u64"),
                        page.source_count,
                        candidate_count,
                        active_capacity,
                    );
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
            debug_assert_eq!(selected_total, u64::from(active_capacity));
            debug_assert_eq!(
                page_plans[workset_page_start..]
                    .iter()
                    .map(|page| u64::from(page.source_count))
                    .sum::<u64>(),
                candidate_count
            );

            let sort_layout = GaussianSortConfig::buffer_layout(active_capacity as usize);
            validate_sort_layout(device, sort_layout);
            worksets.push(GaussianViewWorksetPlan {
                color_space_flag,
                candidate_count,
                active_capacity,
                instance_plan_start,
                instance_plan_count: u32::try_from(instance_plan_end)
                    .expect("Gaussian instance plan count exceeds u32")
                    - instance_plan_start,
                sort_layout,
            });
        }

        Some(GaussianExtract {
            assets: frame_assets,
            worksets,
            plans,
            page_plans,
            composite_settings: GpuCompositeSettings {
                flags: [first_color_space, 0, 0, 0],
            },
            sort_config,
            page_dispatch_stride: align_up(
                GPU_PAGE_DISPATCH_SIZE,
                u64::from(device.limits().min_uniform_buffer_offset_alignment)
                    .max(GPU_PAGE_DISPATCH_SIZE),
            ),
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
        GaussianSnapshot {
            batch,
            worksets,
            plans,
            page_plans,
            composite_settings: extract.composite_settings,
            sort_config: extract.sort_config,
            page_dispatch_stride: extract.page_dispatch_stride,
            global_state_key,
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

    /// Applies a validated Streamed SOG policy. Invalid runtime settings keep
    /// the last valid policy so one bad UI/script value cannot blank a frame.
    #[cfg(feature = "gaussian-sog")]
    pub(crate) fn set_streaming_policy(&mut self, settings: GaussianStreamingSettings) {
        if let Some(policy) = streaming_policy_from_settings(settings) {
            self.streaming_policy = policy;
            self.streaming_policy_warning_emitted = false;
        } else if !self.streaming_policy_warning_emitted {
            log::warn!(
                "Ignoring invalid Gaussian streaming settings: base distance must be positive, LOD multiplier at least 1.2, and behind penalty at least one"
            );
            self.streaming_policy_warning_emitted = true;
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
            && self.composite.pipeline.is_none()
            && self.composite.pipeline_key.is_none()
            && self.composite.composite_layout.is_none()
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
    pub(crate) fn cloud_cache_identity(
        &self,
        handle: GaussianCloudHandle,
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
    pub(crate) fn cloud_cache_len(&self) -> usize {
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
    ) -> ([ComputePipelineId; 3], GaussianSortPipelines) {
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
        let preprocess_options = GaussianSourceKind::ALL.map(|source_kind| {
            let mut options = preprocess_base_options.clone();
            options.add_define("GS_SOURCE_ENCODING", &(source_kind as u32).to_string());
            options
        });
        let preprocess_keys: [GaussianPreprocessPipelineKey; 3] = std::array::from_fn(|index| {
            let source_kind = GaussianSourceKind::ALL[index];
            GaussianPreprocessPipelineKey {
                global_layout_id,
                shader_identity: ctx.shader_manager.pipeline_shader_hash(
                    ShaderSource::File("entry/utility/3dgs/gaussian_preprocess"),
                    &preprocess_options[index],
                ),
                sort_config,
                source_kind,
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
                "GS Legacy Preprocess Pipeline",
                "GS MythPackedV1 Preprocess Pipeline",
                "GS SOG v2 Preprocess Pipeline",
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
            self.preprocess_pipelines
                .map(|pipeline| pipeline.expect("GS preprocess pipeline missing after prepare")),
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

    fn table_binding_limit(device: &wgpu::Device) -> u64 {
        device
            .limits()
            .max_buffer_size
            .min(device.limits().max_storage_buffer_binding_size)
    }

    fn sog_table_word_count(sog: &GaussianSogV2Page) -> usize {
        8 + sog.tables().scale_codebook().len()
            + sog.tables().sh0_codebook().len()
            + sog.tables().sh_n_codebook().len()
            + sog.tables().sh_centroids().len()
    }

    fn shared_table_identity(
        device: &wgpu::Device,
        page: &GaussianPage,
    ) -> Option<GaussianSharedTableIdentity> {
        let table_binding_limit = Self::table_binding_limit(device);
        match page.encoding() {
            GaussianPageEncoding::LegacyExpanded(legacy) => {
                let bytes = legacy
                    .sh_table()
                    .len()
                    .saturating_mul(std::mem::size_of::<GaussianSHCoefficients>());
                (bytes as u64 <= table_binding_limit).then_some(GaussianSharedTableIdentity {
                    source_kind: GaussianSourceKind::LegacyExpanded,
                    table_identity: legacy.table_identity(),
                })
            }
            GaussianPageEncoding::MythPackedV1(packed) => {
                let localized = packed.sh_indices().is_some()
                    && packed.sh_table().resident_bytes() as u64 > table_binding_limit;
                (!localized).then_some(GaussianSharedTableIdentity {
                    source_kind: GaussianSourceKind::MythPackedV1,
                    table_identity: packed.sh_table().identity(),
                })
            }
            GaussianPageEncoding::SogV2Native(sog) => Some(GaussianSharedTableIdentity {
                source_kind: GaussianSourceKind::SogV2Native,
                table_identity: sog.tables().identity(),
            }),
        }
    }

    fn point_buffer_size(page: &GaussianPage) -> u64 {
        let header = 8usize * std::mem::size_of::<u32>();
        let bytes = match page.encoding() {
            GaussianPageEncoding::LegacyExpanded(legacy) => {
                header.saturating_add(std::mem::size_of_val(legacy.splats()))
            }
            GaussianPageEncoding::MythPackedV1(packed) => header
                .saturating_add(std::mem::size_of_val(packed.splats()))
                .saturating_add(packed.sh_indices().map_or(0, std::mem::size_of_val)),
            GaussianPageEncoding::SogV2Native(sog) => header
                .saturating_add(std::mem::size_of_val(sog.positions()))
                .saturating_add(std::mem::size_of_val(sog.point_stream())),
        };
        u64::try_from(bytes.max(4)).unwrap_or(u64::MAX)
    }

    fn table_buffer_upper_bound(device: &wgpu::Device, page: &GaussianPage) -> u64 {
        let table_binding_limit = Self::table_binding_limit(device);
        let bytes = match page.encoding() {
            GaussianPageEncoding::LegacyExpanded(legacy) => {
                let shared_bytes = legacy
                    .sh_table()
                    .len()
                    .saturating_mul(std::mem::size_of::<GaussianSHCoefficients>());
                if shared_bytes as u64 > table_binding_limit {
                    page.point_count()
                        .saturating_mul(std::mem::size_of::<GaussianSHCoefficients>())
                } else {
                    shared_bytes
                }
            }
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
            GaussianPageEncoding::SogV2Native(sog) => {
                Self::sog_table_word_count(sog).saturating_mul(std::mem::size_of::<u32>())
            }
        };
        u64::try_from(bytes.max(4)).unwrap_or(u64::MAX)
    }

    fn page_upload_upper_bound(
        device: &wgpu::Device,
        page: &GaussianPage,
        table_is_resident: bool,
    ) -> u64 {
        Self::point_buffer_size(page).saturating_add(if table_is_resident {
            0
        } else {
            Self::table_buffer_upper_bound(device, page)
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
        debug_assert!(can_batch_packed_asset(device, asset));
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
        queue_writes: &RdgQueueWrites<'_>,
        page: &GaussianPage,
        reusable_table: Option<&ReusableGaussianTable>,
    ) -> GaussianGpuPage {
        let point_count =
            u32::try_from(page.point_count()).expect("Gaussian page exceeds the u32 source ABI");
        let shared_table_identity = Self::shared_table_identity(device, page);
        if let (Some(expected), Some(reusable)) = (shared_table_identity, reusable_table) {
            assert_eq!(expected, reusable.identity);
        }

        match page.encoding() {
            GaussianPageEncoding::LegacyExpanded(legacy) => {
                let needs_page_local_table = shared_table_identity.is_none();
                let (localized_splats, localized_table) = if needs_page_local_table {
                    let (splats, table) = localize_legacy_sh_table(legacy);
                    (Some(splats), Some(table))
                } else {
                    (None, None)
                };
                let splats = localized_splats
                    .as_deref()
                    .unwrap_or_else(|| legacy.splats());
                let geometry_words: &[u32] = bytemuck::cast_slice(splats);
                let mut point_words = Vec::with_capacity(8 + geometry_words.len());
                point_words.extend_from_slice(&[point_count, 0, 0, 0, 0, 0, 0, 0]);
                point_words.extend_from_slice(geometry_words);
                let (source_points, source_points_size) = Self::create_source_buffer(
                    device,
                    queue_writes,
                    "GS Legacy Expanded Points",
                    &point_words,
                );
                let (source_tables, source_tables_size) = if let Some(table) = reusable_table {
                    (table.buffer.clone(), table.size)
                } else if let Some(table) = localized_table.as_deref() {
                    Self::create_source_buffer(
                        device,
                        queue_writes,
                        "GS Legacy Page-local SH",
                        bytemuck::cast_slice(table),
                    )
                } else {
                    Self::create_source_buffer(
                        device,
                        queue_writes,
                        "GS Legacy Expanded SH",
                        bytemuck::cast_slice(legacy.sh_table()),
                    )
                };
                GaussianGpuPage {
                    source_kind: GaussianSourceKind::LegacyExpanded,
                    point_count,
                    source_points,
                    source_tables,
                    source_points_size,
                    source_tables_size,
                    shared_table_identity,
                }
            }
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
            GaussianPageEncoding::SogV2Native(sog) => {
                let header_words = 8usize;
                let positions: &[u32] = bytemuck::cast_slice(sog.positions());
                let stream_offset = header_words + positions.len();
                let mut point_words = Vec::with_capacity(stream_offset + sog.point_stream().len());
                point_words.extend_from_slice(&[
                    point_count,
                    0,
                    0,
                    sog.point_stride_words(),
                    header_words as u32,
                    u32::try_from(stream_offset).expect("SOG point stream word offset exceeds u32"),
                    0,
                    0,
                ]);
                point_words.extend_from_slice(positions);
                point_words.extend_from_slice(sog.point_stream());
                let (source_points, source_points_size) = Self::create_source_buffer(
                    device,
                    queue_writes,
                    "GS SOG v2 Points",
                    &point_words,
                );
                let (source_tables, source_tables_size) = if let Some(table) = reusable_table {
                    (table.buffer.clone(), table.size)
                } else {
                    let tables = sog.tables();
                    let scale_offset = header_words;
                    let sh0_offset = scale_offset + tables.scale_codebook().len();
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
                    words.extend(tables.scale_codebook().iter().map(|value| value.to_bits()));
                    words.extend(tables.sh0_codebook().iter().map(|value| value.to_bits()));
                    words.extend(tables.sh_n_codebook().iter().map(|value| value.to_bits()));
                    words.extend_from_slice(tables.sh_centroids());
                    Self::create_source_buffer(device, queue_writes, "GS SOG v2 Tables", &words)
                };
                GaussianGpuPage {
                    source_kind: GaussianSourceKind::SogV2Native,
                    point_count,
                    source_points,
                    source_tables,
                    source_points_size,
                    source_tables_size,
                    shared_table_identity,
                }
            }
        }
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
    fn render_settings(plan: GaussianInstancePlan) -> GpuRenderSettings {
        let model_matrix = Mat4::from_cols_array(&plan.model_matrix);
        GpuRenderSettings {
            gaussian_scaling: 1.0,
            max_sh_deg: plan.sh_degree,
            mip_splatting: u32::from(plan.mip_splatting),
            kernel_size: plan.kernel_size,
            scene_extent: plan.scene_extent,
            color_space_flag: plan.color_space_flag,
            opacity_compensation: plan.opacity_compensation,
            _pad0: 0,
            active_splat_capacity: plan.active_capacity,
            total_splats: plan.num_points,
            _pad1: [0; 2],
            model_matrix: plan.model_matrix,
            model_inv_matrix: model_matrix.inverse().to_cols_array(),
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

impl GaussianCompositeResources {
    fn ensure_pipeline(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        color_format: wgpu::TextureFormat,
        msaa_samples: u32,
    ) -> RenderPipelineId {
        use crate::core::gpu::binding_layout::{sampler, texture_2d, uniform_buffer};

        let shader_options = ShaderCompilationOptions::default();
        let source = ShaderSource::File("entry/utility/3dgs/gs_composite");
        let shader_identity = ctx
            .shader_manager
            .pipeline_shader_hash(source, &shader_options);
        let key = GaussianCompositePipelineKey {
            shader_identity,
            color_format,
            msaa_samples,
        };
        if self.pipeline_key == Some(key)
            && let Some(pipeline) = self.pipeline
        {
            return pipeline;
        }

        let layout = self.composite_layout.get_or_insert_with(|| {
            Tracked::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GS Composite"),
                        entries: &[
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
                label: Some("GS Composite Pipeline Layout"),
                bind_group_layouts: &[Some(layout)],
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
            "GS Composite Pipeline",
        );
        ctx.pipeline_cache
            .register_render_layouts(pipeline, smallvec::smallvec![layout.clone()]);
        self.pipeline = Some(pipeline);
        self.pipeline_key = Some(key);
        pipeline
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.composite_layout
            .as_ref()
            .expect("GS composite layout missing after prepare")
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
    ) -> TextureNodeId {
        let GaussianSplattingFeature {
            compute,
            render,
            composite,
            ..
        } = self;

        let workset_buffers = ctx.graph.add_pass("GS_Compute", |builder| {
            builder.demand_global_state(snapshot.global_state_key);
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
                debug_assert!(
                    snapshot.plans[instance_start..instance_end]
                        .iter()
                        .all(|instance| instance.color_space_flag == plan.color_space_flag)
                );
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
                    preprocess_pipelines: None,
                    sort_pipelines: None,
                    worksets: workset_states,
                    instances: instance_states,
                    pages: page_states,
                    page_dispatch_buf,
                    page_dispatch_stride: snapshot.page_dispatch_stride,
                },
                graph_buffers,
            )
        });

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
            let composite_settings = builder.create_buffer(
                "GS_Composite_Settings",
                BufferDesc::new(
                    std::mem::size_of::<GpuCompositeSettings>() as u64,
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
                    settings: snapshot.composite_settings,
                    accumulation_tex: gs_accumulation,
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
    preprocess_pipelines: Option<[ComputePipelineId; 3]>,
    sort_pipelines: Option<GaussianSortPipelines>,
    worksets: &'a mut [GaussianViewWorksetComputeState],
    instances: &'a mut [GaussianInstanceComputeState],
    pages: &'a mut [PageComputeState],
    page_dispatch_buf: BufferNodeId,
    page_dispatch_stride: u64,
}

impl<'a> PassNode<'a> for GaussianComputePassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        let (preprocess_pipelines, sort_pipelines) =
            self.resources
                .ensure_pipelines(ctx, self.global_state_key, self.sort_config);
        self.preprocess_pipelines = Some(preprocess_pipelines);
        self.sort_pipelines = Some(sort_pipelines);

        let residency = ctx.gaussian_frames.residency(self.batch);
        let frame_clouds = ctx.gaussian_frames.clouds(self.batch);
        for frame_cloud in frame_clouds {
            residency.observe_source(
                frame_cloud.handle,
                frame_cloud.version,
                frame_cloud.residency_identity(),
            );
        }

        // Discover table groups first, then probe residency only for physical
        // tables shared by multiple pages. Page-local PLY/SPZ SH tables cannot
        // be reused, so locking and cloning their resident payloads is pure
        // overhead on a partially resident warm frame.
        let mut table_ref_counts = FxHashMap::default();
        for frame_cloud in frame_clouds {
            #[cfg(feature = "gaussian-sog")]
            if frame_cloud.stream.is_some() {
                continue;
            }
            if frame_cloud.batched || frame_cloud.fully_resident {
                continue;
            }
            for source_page in frame_cloud.asset.pages() {
                let Some(identity) =
                    GaussianComputeResources::shared_table_identity(ctx.device, source_page)
                else {
                    continue;
                };
                let count = table_ref_counts
                    .entry((frame_cloud.handle, identity))
                    .or_insert(0usize);
                *count = count.saturating_add(1);
            }
        }
        #[cfg(feature = "gaussian-sog")]
        for page_state in self.pages.iter() {
            let frame_cloud = &frame_clouds[page_state.plan.asset_index as usize];
            if frame_cloud.stream.is_none() {
                continue;
            }
            let source_page = dispatch_source_page(frame_cloud, &page_state.plan);
            if let Some(identity) =
                GaussianComputeResources::shared_table_identity(ctx.device, source_page)
            {
                let count = table_ref_counts
                    .entry((frame_cloud.handle, identity))
                    .or_insert(0usize);
                *count = count.saturating_add(1);
            }
        }

        let mut reusable_tables = FxHashMap::default();
        for frame_cloud in frame_clouds {
            #[cfg(feature = "gaussian-sog")]
            if frame_cloud.stream.is_some() {
                continue;
            }
            if frame_cloud.batched || frame_cloud.fully_resident {
                continue;
            }
            for source_page in frame_cloud.asset.pages() {
                let Some(identity) =
                    GaussianComputeResources::shared_table_identity(ctx.device, source_page)
                else {
                    continue;
                };
                let key = (frame_cloud.handle, identity);
                if table_ref_counts.get(&key).copied().unwrap_or_default() < 2
                    || reusable_tables.contains_key(&key)
                {
                    continue;
                }
                let Some(gpu) = residency.page(frame_cloud.handle, source_page.id().into()) else {
                    continue;
                };
                if gpu.shared_table_identity == Some(identity) {
                    reusable_tables.insert(
                        key,
                        ReusableGaussianTable {
                            identity,
                            buffer: gpu.source_tables,
                            size: gpu.source_tables_size,
                        },
                    );
                }
            }
        }
        #[cfg(feature = "gaussian-sog")]
        for page_state in self.pages.iter() {
            let frame_cloud = &frame_clouds[page_state.plan.asset_index as usize];
            if frame_cloud.stream.is_none() {
                continue;
            }
            let source_page = dispatch_source_page(frame_cloud, &page_state.plan);
            let Some(identity) =
                GaussianComputeResources::shared_table_identity(ctx.device, source_page)
            else {
                continue;
            };
            let key = (frame_cloud.handle, identity);
            if table_ref_counts.get(&key).copied().unwrap_or_default() < 2
                || reusable_tables.contains_key(&key)
            {
                continue;
            }
            let Some(gpu) = residency.page(frame_cloud.handle, page_state.plan.source_page_key)
            else {
                continue;
            };
            if gpu.shared_table_identity == Some(identity) {
                reusable_tables.insert(
                    key,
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
            let render_settings = GaussianComputeResources::render_settings(instance.plan);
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

        for page_state in self.pages.iter_mut() {
            let instance = &self.instances[page_state.plan.instance_plan_index as usize];
            assert_eq!(page_state.plan.asset_index, instance.plan.asset_index);
            let workset = &self.worksets[instance.plan.workset_index as usize];
            let frame_cloud = ctx
                .gaussian_frames
                .cloud(self.batch, page_state.plan.asset_index);
            let asset = dispatch_source_asset(frame_cloud, &page_state.plan);
            let page_key = page_state.plan.source_page_key;
            let shared_table_identity = if page_state.plan.batched {
                None
            } else {
                let source_page = dispatch_source_page(frame_cloud, &page_state.plan);
                #[cfg(feature = "gaussian-sog")]
                if frame_cloud.stream.is_none() {
                    assert_eq!(GaussianSourcePageKey::from(source_page.id()), page_key);
                }
                #[cfg(not(feature = "gaussian-sog"))]
                assert_eq!(GaussianSourcePageKey::from(source_page.id()), page_key);
                GaussianComputeResources::shared_table_identity(ctx.device, source_page)
            };
            let reusable_table = shared_table_identity.and_then(|identity| {
                reusable_tables
                    .get(&(instance.plan.handle, identity))
                    .cloned()
            });
            let upload_bytes = if page_state.plan.batched {
                GaussianComputeResources::batched_upload_bytes(asset)
            } else {
                GaussianComputeResources::page_upload_upper_bound(
                    ctx.device,
                    dispatch_source_page(frame_cloud, &page_state.plan),
                    reusable_table.is_some(),
                )
            };
            let gpu_page =
                match residency.request_page(instance.plan.handle, page_key, upload_bytes) {
                    GaussianPageRequest::Resident(page) => page,
                    GaussianPageRequest::UploadAllowed { .. } => {
                        let page = if page_state.plan.batched {
                            GaussianComputeResources::create_batched_gpu_page(
                                ctx.device,
                                &ctx.queue_writes,
                                asset,
                            )
                        } else {
                            GaussianComputeResources::create_gpu_page(
                                ctx.device,
                                &ctx.queue_writes,
                                dispatch_source_page(frame_cloud, &page_state.plan),
                                reusable_table.as_ref(),
                            )
                        };
                        let charges = GaussianComputeResources::physical_charges(&page);
                        residency
                            .publish_page(instance.plan.handle, page_key, page.clone(), &charges)
                            .expect("reserved Gaussian page upload failed publication");
                        page
                    }
                    GaussianPageRequest::PendingUpload | GaussianPageRequest::Deferred => continue,
                };
            assert_eq!(gpu_page.source_kind, page_state.plan.source_kind);
            assert_eq!(gpu_page.point_count, page_state.plan.point_count);
            if let Some(identity) = gpu_page.shared_table_identity {
                reusable_tables
                    .entry((instance.plan.handle, identity))
                    .or_insert_with(|| ReusableGaussianTable {
                        identity,
                        buffer: gpu_page.source_tables.clone(),
                        size: gpu_page.source_tables_size,
                    });
            }
            if page_state.plan.selected_count == 0 || page_state.plan.source_count == 0 {
                continue;
            }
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
                        let pipeline = ctx.pipeline_cache.get_compute_pipeline(
                            preprocess_pipeline_ids[page_state.plan.source_kind.index()],
                        );
                        let preprocess_bg1 = ctx.resolve_prepared_bind_group(preprocess_bg1);
                        cpass.set_pipeline(pipeline);
                        cpass.set_bind_group(
                            1,
                            preprocess_bg1,
                            &[page_state.dispatch_dynamic_offset],
                        );
                        let workgroups = page_state.plan.source_count.div_ceil(PREPROCESS_WG_SIZE);
                        cpass.dispatch_workgroups(workgroups, 1, 1);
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
    accumulation_tex: TextureNodeId,
    composite_settings_buf: BufferNodeId,
    color_target: TextureNodeId,
    composite_bg: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for GaussianCompositePassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.pipeline = Some(self.resources.ensure_pipeline(
            ctx,
            self.color_format,
            self.msaa_samples,
        ));
        ctx.queue_writes.write_buffer(
            ctx.views.get_buffer(self.composite_settings_buf),
            0,
            bytemuck::bytes_of(&self.settings),
        );
        let layout = self.resources.layout().clone();
        self.composite_bg = Some(
            ctx.build_bind_group(&layout, Some("GS Composite BG"))
                .bind_texture(0, self.accumulation_tex)
                .bind_common_sampler(1, CommonSampler::NearestClamp)
                .bind_buffer(2, self.composite_settings_buf)
                .build(),
        );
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

    fn tiny_cloud() -> GaussianAsset {
        GaussianAsset::from_legacy(GaussianCloud {
            gaussians: vec![GaussianSplat {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                opacity: 0,
                sh_idx: 0,
                cov: [0; 3],
            }],
            sh_coefficients: vec![GaussianSHCoefficients { data: [0; 24] }],
            sh_degree: 0,
            num_points: 1,
            aabb_min: Vec3::splat(-0.5),
            aabb_max: Vec3::splat(0.5),
            center: Vec3::ZERO,
            mip_splatting: false,
            kernel_size: 0.3,
            color_space: ColorSpace::Linear,
            opacity_compensation: 1.0,
        })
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

    #[cfg(feature = "gaussian-sog")]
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
            active_gpu_valid: true,
        };

        update_streamed_leaf_state(&mut state, leaf, fine, |_| false);
        assert_eq!(state.active, Some(coarse));
        assert_eq!(state.target, Some(middle));

        update_streamed_leaf_state(&mut state, leaf, fine, |range| range == middle);
        assert_eq!(state.active, Some(middle));
        assert_eq!(state.target, None);
        assert_eq!(
            streamed_ready_fallback(leaf, middle, |range| range == coarse),
            Some(coarse)
        );
    }

    #[test]
    fn shared_source_page_keeps_per_instance_selection_in_frame_dispatch() {
        let source_page_key = GaussianSourcePageKey::from(GaussianPageId::new(7));
        let plan = |instance_plan_index, selected_count| GaussianPageDispatchPlan {
            instance_plan_index,
            asset_index: 0,
            frame_page_index: 7,
            #[cfg(feature = "gaussian-sog")]
            stream_payload_index: 0,
            source_page_key,
            batched: false,
            source_kind: GaussianSourceKind::MythPackedV1,
            point_count: 64,
            source_start: 0,
            source_count: 64,
            selection_offset: 0,
            selected_count,
        };
        let plans = [plan(0, 11), plan(1, 37)];
        assert_eq!(plans[0].source_page_key, plans[1].source_page_key);

        let stride = 256;
        let packed = pack_page_dispatch_settings(
            plans
                .iter()
                .map(|page| (page.source_start, page.source_count, page.selected_count)),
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
        let cloud_handle = assets.gaussian_clouds.add(tiny_cloud());
        let sort_config = GaussianSortConfig;
        let plan = GaussianInstancePlan {
            workset_index: 0,
            asset_index: 0,
            handle: cloud_handle,
            num_points: 1,
            active_capacity: 1,
            page_plan_start: 0,
            page_plan_count: 1,
            sh_degree: 0,
            mip_splatting: false,
            kernel_size: 0.3,
            scene_extent: 1.0,
            color_space_flag: 0,
            opacity_compensation: 1.0,
            model_matrix: Mat4::IDENTITY.to_cols_array(),
        };
        let mut feature = GaussianSplattingFeature::new();

        let (live_gaussian_passes, splat_edge, accumulation_edge) = {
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
                color_space_flag: 0,
                candidate_count: 1,
                active_capacity: 1,
                instance_plan_start: 0,
                instance_plan_count: 1,
                sort_layout: GaussianSortConfig::buffer_layout(1),
            }]);
            let page_plans = arena.alloc_slice_copy(&[GaussianPageDispatchPlan {
                instance_plan_index: 0,
                asset_index: 0,
                frame_page_index: 0,
                #[cfg(feature = "gaussian-sog")]
                stream_payload_index: 0,
                source_page_key: GaussianPageId::new(0).into(),
                batched: false,
                source_kind: GaussianSourceKind::LegacyExpanded,
                point_count: 1,
                source_start: 0,
                source_count: 1,
                selection_offset: 0,
                selected_count: 1,
            }]);
            let snapshot = GaussianSnapshot {
                batch: GaussianFrameBatchId::from_index(0),
                worksets,
                plans,
                page_plans,
                composite_settings: GpuCompositeSettings { flags: [0; 4] },
                sort_config,
                page_dispatch_stride: 256,
                global_state_key: GlobalStateKey::new(1, 1),
            };
            let output = {
                let mut ctx = GraphBuilderContext::new(&mut graph, &config, 0);
                feature.add_to_graph(&mut ctx, snapshot, active_color, active_depth)
            };
            graph.add_pass("GS_Test_Root", |builder| {
                builder.read_texture(output);
                builder.mark_side_effect();
                (TestRootNode, ())
            });
            graph.compile_topology();

            let live_gaussian_passes = graph
                .storage
                .execution_queue
                .iter()
                .map(|&index| graph.storage.passes[index].name)
                .filter(|name| name.starts_with("GS_"))
                .filter(|&name| name != "GS_Test_Root")
                .collect::<Vec<_>>();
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
            (
                live_gaussian_passes,
                edge("GS_Splats"),
                edge("GS_Accumulation"),
            )
        };

        assert_eq!(
            live_gaussian_passes,
            ["GS_Compute", "GS_Render", "GS_Composite"]
        );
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
