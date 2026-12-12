//! [gallery]
//! bundle = "gaussian_basic"
//! name = "3D Gaussian Splatting"
//! category = "Gaussian Splatting"
//! description = "Loads and renders a 3D Gaussian Splatting asset without UI overhead."
//! order = 500
//! features = ["3dgs-npz"]
//!

#![allow(clippy::doc_link_with_quotes)]

use myth::prelude::*;
use myth_dev_utils::FpsCounter;

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[path = "support/gaussian_quality.rs"]
mod gaussian_quality;
#[allow(dead_code)]
#[path = "support/gaussian_reveal_showcase.rs"]
mod gaussian_reveal_showcase;
#[cfg(not(target_arch = "wasm32"))]
#[path = "support/gaussian_source_directory.rs"]
mod gaussian_source_directory;
#[path = "support/gaussian_streamed_framing.rs"]
mod gaussian_streamed_framing;

use gaussian_reveal_showcase::{
    CameraFraming, CameraPlacement, ShowcaseFrame, camera_placement,
    derive_resident_showcase_frame, showcase_zoom_speed,
};
use gaussian_streamed_framing::derive_myth_stream_showcase_frame;
#[cfg(feature = "3dgs-sog")]
use gaussian_streamed_framing::derive_streamed_showcase_frame;

#[cfg(not(target_arch = "wasm32"))]
use gaussian_source_directory::discover_gaussian_directory_manifest;
#[cfg(not(target_arch = "wasm32"))]
use myth::assets::{asset_diagnostic_for_log, asset_source_for_log};
#[cfg(not(target_arch = "wasm32"))]
use myth::gaussian::stream::GAUSSIAN_STREAM_FILE_SUFFIX;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read as _;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{Receiver, TryRecvError, channel};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

#[cfg(not(target_arch = "wasm32"))]
const PROBE_ENV: &str = "MYTH_GAUSSIAN_PROBE";
#[cfg(not(target_arch = "wasm32"))]
const LOAD_PROBE_ENV: &str = "MYTH_GAUSSIAN_LOAD_PROBE";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_WARMUP_FRAMES_ENV: &str = "MYTH_GAUSSIAN_PROBE_WARMUP_FRAMES";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_TRACE_FRAMES_ENV: &str = "MYTH_GAUSSIAN_PROBE_TRACE_FRAMES";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_TIMEOUT_SECS_ENV: &str = "MYTH_GAUSSIAN_PROBE_TIMEOUT_SECS";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_INSTANCES_ENV: &str = "MYTH_GAUSSIAN_PROBE_INSTANCES";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_GPU_SYNC_FRAMES_ENV: &str = "MYTH_GAUSSIAN_PROBE_GPU_SYNC_FRAMES";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_CAMERA_PATH_ENV: &str = "MYTH_GAUSSIAN_PROBE_CAMERA_PATH";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_RUNTIME_PRESET_ENV: &str = "MYTH_GAUSSIAN_PROBE_RUNTIME_PRESET";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_BUDGET_STRATEGY_ENV: &str = "MYTH_GAUSSIAN_PROBE_BUDGET_STRATEGY";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_CAMERA_MOTION_ENV: &str = "MYTH_GAUSSIAN_PROBE_CAMERA_MOTION";
#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
const PROBE_VISIBLE_STATS_ENV: &str = "MYTH_GAUSSIAN_PROBE_VISIBLE_STATS";
#[cfg(not(target_arch = "wasm32"))]
const PACKAGE_PROBE_ENV: &str = "MYTH_GAUSSIAN_PACKAGE";
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_PROBE_WARMUP_FRAMES: usize = 120;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_PROBE_TRACE_FRAMES: usize = 600;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_PROBE_TIMEOUT_SECS: u64 = 120;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_PROBE_GPU_SYNC_FRAMES: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const PROBE_STATIC_SETTLE_STABLE_FRAMES: usize = 2;
#[cfg(not(target_arch = "wasm32"))]
const PROBE_STREAM_SETTLE_STABLE_FRAMES: usize = 12;
#[cfg(not(target_arch = "wasm32"))]
const PROBE_NEAR_DISTANCE_SCALE: f32 = 1.3;
#[cfg(not(target_arch = "wasm32"))]
const PROBE_CAMERA_PATH_KIND: &str = "myth.gaussian-probe-camera-path";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_CAMERA_PATH_SCHEMA_VERSION: &str = "0.1";
#[cfg(not(target_arch = "wasm32"))]
const PROBE_CAMERA_PATH_MAX_BYTES: u64 = 4 * 1024;
#[cfg(all(feature = "3dgs-voxel", not(target_arch = "wasm32")))]
const WALK_SEED_ENV: &str = "MYTH_GAUSSIAN_WALK_SEED";
#[cfg(all(feature = "3dgs-voxel", not(target_arch = "wasm32")))]
const WALK_GATE_SPAWN_POLICY: VoxelWalkSpawnPolicy = VoxelWalkSpawnPolicy {
    search_radius: 0.25,
    max_search_samples: 10_000,
};
#[cfg(all(feature = "3dgs-voxel", not(target_arch = "wasm32")))]
const WALK_GATE_PATH_STEPS: usize = 1_800;

struct GaussianSplattingDemo {
    controls: OrbitControls,
    fps_counter: FpsCounter,
    external_cloud: Option<myth::GaussianAssetHandle>,
    external_cloud_framed: bool,
    external_load_error_reported: bool,
    #[cfg(not(target_arch = "wasm32"))]
    external_mgs_load_rx: Option<Receiver<Result<myth::GaussianAssetHandle, String>>>,
}

#[cfg(not(target_arch = "wasm32"))]
fn requested_gaussian_asset() -> Option<PathBuf> {
    let path = std::env::var_os("MYTH_GAUSSIAN_ASSET").map(PathBuf::from)?;
    Some(if path.is_dir() {
        discover_gaussian_directory_manifest(&path, false)
            .unwrap_or_else(|error| panic!("invalid MYTH_GAUSSIAN_ASSET directory: {error}"))
            .path
    } else {
        path
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn requested_gaussian_package() -> Option<String> {
    let source = std::env::var(PACKAGE_PROBE_ENV).ok()?;
    assert!(
        !source.is_empty() && source == source.trim(),
        "{PACKAGE_PROBE_ENV} must be a non-empty path or HTTP(S) URL without surrounding whitespace"
    );
    Some(source)
}

#[cfg(not(target_arch = "wasm32"))]
fn is_myth_gaussian_stream_path(path: &Path) -> bool {
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("mgs"))
        || filename.ends_with(GAUSSIAN_STREAM_FILE_SUFFIX)
}

#[cfg(all(feature = "3dgs-voxel", not(target_arch = "wasm32")))]
fn requested_voxel_asset() -> Option<PathBuf> {
    std::env::var_os("MYTH_GAUSSIAN_VOXEL").map(PathBuf::from)
}

#[cfg(all(feature = "3dgs-voxel", not(target_arch = "wasm32")))]
fn requested_walk_seed() -> Option<Vec3> {
    let raw = std::env::var(WALK_SEED_ENV).ok()?;
    let values = raw
        .split(',')
        .map(str::trim)
        .map(|value| {
            value
                .parse::<f32>()
                .unwrap_or_else(|_| panic!("{WALK_SEED_ENV} contains invalid float {value:?}"))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        values.len(),
        3,
        "{WALK_SEED_ENV} must contain exactly x,y,z"
    );
    let seed = Vec3::new(values[0], values[1], values[2]);
    assert!(seed.is_finite(), "{WALK_SEED_ENV} must be finite");
    Some(seed)
}

#[cfg(not(target_arch = "wasm32"))]
fn load_requested_gaussian_asset(assets: &AssetServer, path: &Path) -> myth::GaussianAssetHandle {
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();

    let is_sog =
        filename.eq_ignore_ascii_case("lod-meta.json") || extension.eq_ignore_ascii_case("sog");
    #[cfg(feature = "3dgs-sog")]
    if is_sog {
        return assets.load_gaussian_sog(path.to_path_buf());
    }
    #[cfg(not(feature = "3dgs-sog"))]
    assert!(
        !is_sog,
        "MYTH_GAUSSIAN_ASSET requires the 3dgs-sog feature for '{filename}'"
    );

    if extension.eq_ignore_ascii_case("npz") {
        return assets.load_gaussian_npz(path.to_path_buf());
    }
    if extension.eq_ignore_ascii_case("ply") {
        return assets.load_gaussian_ply(path.to_path_buf());
    }
    let is_spz = extension.eq_ignore_ascii_case("spz");
    #[cfg(feature = "3dgs-spz")]
    if is_spz {
        return assets.load_gaussian_spz(path.to_path_buf());
    }
    #[cfg(not(feature = "3dgs-spz"))]
    assert!(
        !is_spz,
        "MYTH_GAUSSIAN_ASSET requires the 3dgs-spz feature for '{filename}'"
    );

    panic!(
        "unsupported MYTH_GAUSSIAN_ASSET '{}'; expected .npz, .ply, .spz, .sog, lod-meta.json, or a Streamed SOG directory",
        path.display()
    );
}

#[cfg(not(target_arch = "wasm32"))]
async fn load_requested_gaussian_asset_async(
    assets: &AssetServer,
    path: &Path,
) -> myth::Result<myth::GaussianAssetHandle> {
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();

    if is_myth_gaussian_stream_path(path) {
        return assets
            .load_myth_gaussian_stream_async(path.to_path_buf())
            .await;
    }

    let is_sog =
        filename.eq_ignore_ascii_case("lod-meta.json") || extension.eq_ignore_ascii_case("sog");
    #[cfg(feature = "3dgs-sog")]
    if is_sog {
        return assets.load_gaussian_sog_async(path.to_path_buf()).await;
    }
    #[cfg(not(feature = "3dgs-sog"))]
    assert!(
        !is_sog,
        "MYTH_GAUSSIAN_ASSET requires the 3dgs-sog feature for '{filename}'"
    );

    if extension.eq_ignore_ascii_case("npz") {
        return assets.load_gaussian_npz_async(path.to_path_buf()).await;
    }
    if extension.eq_ignore_ascii_case("ply") {
        return assets.load_gaussian_ply_async(path.to_path_buf()).await;
    }
    let is_spz = extension.eq_ignore_ascii_case("spz");
    #[cfg(feature = "3dgs-spz")]
    if is_spz {
        return assets.load_gaussian_spz_async(path.to_path_buf()).await;
    }
    #[cfg(not(feature = "3dgs-spz"))]
    assert!(
        !is_spz,
        "MYTH_GAUSSIAN_ASSET requires the 3dgs-spz feature for '{filename}'"
    );

    panic!(
        "unsupported MYTH_GAUSSIAN_ASSET '{}'; expected .mgs, .myth-gaussian-stream.json, .npz, .ply, .spz, .sog, lod-meta.json, or a Streamed SOG directory",
        path.display()
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn queue_interactive_mgs_source(
    assets: AssetServer,
    source: PathBuf,
) -> Receiver<Result<myth::GaussianAssetHandle, String>> {
    let (tx, rx) = channel();
    tokio::spawn(async move {
        let diagnostic_source = source.to_string_lossy().into_owned();
        let result = assets
            .load_myth_gaussian_stream_async(source)
            .await
            .map_err(|error| asset_diagnostic_for_log(&error.to_string(), &diagnostic_source));
        let _ = tx.send(result);
    });
    rx
}

fn finish_initial_gaussian_camera_placement(
    source_label: &str,
    frame: Result<ShowcaseFrame, String>,
) -> Result<CameraPlacement, String> {
    let frame = frame.map_err(|error| format!("{source_label} framing failed: {error}"))?;
    camera_placement(frame, CameraFraming::default(), None)
        .map_err(|error| format!("{source_label} camera placement failed: {error}"))
}

fn derive_initial_gaussian_camera_placement(
    assets: &AssetServer,
    handle: myth::GaussianAssetHandle,
    asset: &myth::GaussianAsset,
) -> Option<Result<CameraPlacement, String>> {
    if let Some(snapshot) = assets.myth_gaussian_stream_snapshot(handle) {
        return Some(finish_initial_gaussian_camera_placement(
            "MGS",
            derive_myth_stream_showcase_frame(asset, snapshot.manifest()),
        ));
    }

    #[cfg(feature = "3dgs-sog")]
    if let Some(snapshot) = assets.streamed_sog_snapshot(handle) {
        return Some(finish_initial_gaussian_camera_placement(
            "Streamed SOG",
            derive_streamed_showcase_frame(asset, snapshot.manifest()),
        ));
    }

    // Streaming metadata can become visible one update before its manager
    // snapshot. That is pending bootstrap, not a terminal framing error.
    if asset.is_streaming_metadata() {
        return None;
    }
    Some(finish_initial_gaussian_camera_placement(
        "resident Gaussian",
        derive_resident_showcase_frame(asset),
    ))
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct ProbeConfig {
    warmup_frames: usize,
    trace_frames: usize,
    timeout: Duration,
    instances: usize,
    gpu_sync_frames: usize,
    runtime: ProbeRuntimeConfig,
    camera_motion: ProbeCameraMotion,
    #[cfg(feature = "rdg_bench_support")]
    visible_stats: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum ProbeCameraMotion {
    #[default]
    Orbit,
    FixedNear,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProbeRuntimeConfig {
    preset: GaussianRuntimePreset,
    budget_strategy_override: Option<GaussianBudgetStrategy>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for ProbeRuntimeConfig {
    fn default() -> Self {
        Self {
            preset: GaussianRuntimePreset::Balanced,
            budget_strategy_override: None,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProbeRuntimeTraceConfig {
    preset: GaussianRuntimePreset,
    strategy: GaussianBudgetStrategy,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct ProbeCameraPathDocument {
    kind: String,
    schema_version: String,
    target: [f32; 3],
    radius: f32,
}

#[cfg(not(target_arch = "wasm32"))]
struct ProbeCameraPath {
    target: Vec3,
    radius: f32,
}

#[cfg(not(target_arch = "wasm32"))]
impl ProbeConfig {
    fn from_env() -> myth::Result<Self> {
        Ok(Self {
            warmup_frames: read_probe_usize(
                PROBE_WARMUP_FRAMES_ENV,
                DEFAULT_PROBE_WARMUP_FRAMES,
                true,
            ),
            trace_frames: read_probe_usize(
                PROBE_TRACE_FRAMES_ENV,
                DEFAULT_PROBE_TRACE_FRAMES,
                false,
            ),
            timeout: Duration::from_secs(read_probe_u64(
                PROBE_TIMEOUT_SECS_ENV,
                DEFAULT_PROBE_TIMEOUT_SECS,
                false,
            )),
            instances: read_probe_usize(PROBE_INSTANCES_ENV, 1, false),
            gpu_sync_frames: read_probe_usize(
                PROBE_GPU_SYNC_FRAMES_ENV,
                DEFAULT_PROBE_GPU_SYNC_FRAMES,
                true,
            ),
            runtime: requested_probe_runtime_config()?,
            camera_motion: requested_probe_camera_motion()?,
            #[cfg(feature = "rdg_bench_support")]
            visible_stats: read_probe_bool(PROBE_VISIBLE_STATS_ENV, false),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Default)]
struct ProbeStreamTotals {
    #[cfg(feature = "3dgs-sog")]
    retries: u64,
    evictions: u64,
    successful_fetches: u64,
    fetched_encoded_bytes: u64,
    successful_decodes: u64,
    decoded_resident_bytes: u64,
    range_fetch_wall_time_ns: u64,
    fetch_wall_time_ns: u64,
    decode_wall_time_ns: u64,
    fetch_failures: u64,
    decode_failures: u64,
    #[cfg(feature = "3dgs-sog")]
    cancelled_requests: u64,
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_stream_totals(engine: &Engine, handle: myth::GaussianAssetHandle) -> ProbeStreamTotals {
    #[cfg(feature = "3dgs-sog")]
    if let Some(snapshot) = engine.assets.streamed_sog_snapshot(handle) {
        let stats = snapshot.stats();
        return ProbeStreamTotals {
            retries: stats.retries,
            evictions: stats.evictions,
            successful_fetches: stats.successful_fetches,
            fetched_encoded_bytes: stats.fetched_encoded_bytes,
            successful_decodes: stats.successful_decodes,
            decoded_resident_bytes: stats.decoded_resident_bytes,
            range_fetch_wall_time_ns: 0,
            fetch_wall_time_ns: stats.fetch_wall_time_ns,
            decode_wall_time_ns: stats.decode_wall_time_ns,
            fetch_failures: stats.fetch_failures,
            decode_failures: stats.decode_failures,
            cancelled_requests: stats.cancelled_requests,
        };
    }

    if let Some(snapshot) = engine.assets.myth_gaussian_stream_snapshot(handle) {
        let stats = snapshot.stats();
        return ProbeStreamTotals {
            #[cfg(feature = "3dgs-sog")]
            retries: 0,
            evictions: stats.evictions,
            successful_fetches: stats.resource_fetches,
            fetched_encoded_bytes: stats.resource_bytes,
            successful_decodes: stats.decoded_pages,
            decoded_resident_bytes: stats.decoded_resource_bytes,
            range_fetch_wall_time_ns: stats.range_fetch_wall_time_ns,
            fetch_wall_time_ns: stats.resource_fetch_wall_time_ns,
            decode_wall_time_ns: stats.page_decode_wall_time_ns,
            fetch_failures: stats
                .range_failures
                .saturating_add(stats.resource_failures)
                .saturating_add(stats.hash_failures),
            decode_failures: stats
                .decompression_failures
                .saturating_add(stats.decode_failures),
            #[cfg(feature = "3dgs-sog")]
            cancelled_requests: 0,
        };
    }

    ProbeStreamTotals::default()
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct ProbeTelemetry {
    stream_baseline: ProbeStreamTotals,
    observe_mgs: bool,
    stream_requested_peak: u32,
    stream_ready_peak: u32,
    stream_failed_peak: u32,
    stream_retries: u64,
    stream_cache_bytes_peak: u64,
    stream_evictions: u64,
    stream_successful_fetches: u64,
    stream_fetched_encoded_bytes: u64,
    stream_successful_decodes: u64,
    stream_decoded_resident_bytes: u64,
    stream_range_fetch_wall_time_ns: u64,
    stream_fetch_wall_time_ns: u64,
    stream_decode_wall_time_ns: u64,
    stream_fetch_failures: u64,
    stream_decode_failures: u64,
    stream_cancelled_requests: u64,
    gpu_source_bytes_peak: u64,
    gpu_upload_bytes: u64,
    gpu_deferred_bytes_peak: u64,
    gpu_over_budget_frames: u64,
    first_workset_submitted_frame: Option<u64>,
    last_workset_submitted_frame: Option<u64>,
    #[cfg(feature = "rdg_bench_support")]
    last_workset_visible_frame: Option<u64>,
    workset_samples: u64,
    workset_count_peak: u32,
    workset_reference_splats_peak: u64,
    workset_reference_splats_total: u128,
    workset_reference_splats_last: u64,
    workset_candidate_splats_peak: u64,
    workset_candidate_splats_total: u128,
    workset_candidate_splats_last: u64,
    workset_preserve_selected_splats_peak: u64,
    workset_preserve_selected_splats_total: u128,
    workset_preserve_selected_splats_last: u64,
    workset_refilled_splats_peak: u64,
    workset_refilled_splats_total: u128,
    workset_refilled_splats_last: u64,
    workset_selected_splats_peak: u64,
    workset_selected_splats_total: u128,
    workset_selected_splats_last: u64,
    workset_visible_samples: u64,
    workset_visible_splats_peak: u64,
    workset_visible_readback_dropped: u64,
    workset_visible_readback_errors: u64,
    workset_capacity_splats_peak: u64,
    workset_radix_sort_padding_splats_peak: u64,
    workset_dropped_splats_peak: u64,
    workset_dropped_frames: u64,
    workset_utilization_peak: f32,
    #[cfg(feature = "rdg_bench_support")]
    visible_readback_dropped_baseline: u64,
    #[cfg(feature = "rdg_bench_support")]
    visible_readback_errors_baseline: u64,
    #[cfg(feature = "rdg_bench_support")]
    rdg_extract_elapsed_ns: Vec<u64>,
    #[cfg(feature = "rdg_bench_support")]
    rdg_prepare_elapsed_ns: Vec<u64>,
    #[cfg(feature = "rdg_bench_support")]
    rdg_finalize_elapsed_ns: Vec<u64>,
    #[cfg(feature = "rdg_bench_support")]
    rdg_record_elapsed_ns: Vec<u64>,
    #[cfg(feature = "rdg_bench_support")]
    rdg_submit_elapsed_ns: Vec<u64>,
}

#[cfg(not(target_arch = "wasm32"))]
fn record_probe_splat_stage(peak: &mut u64, total: &mut u128, last: &mut u64, value: u64) {
    *peak = (*peak).max(value);
    *total = total.saturating_add(u128::from(value));
    *last = value;
}

#[cfg(not(target_arch = "wasm32"))]
impl ProbeTelemetry {
    fn begin_phase(engine: &Engine, handle: myth::GaussianAssetHandle) -> Self {
        let last_workset_submitted_frame = engine
            .renderer
            .gaussian_workset_stats()
            .map(myth::GaussianWorksetStats::submitted_frame);
        #[cfg(feature = "rdg_bench_support")]
        let last_workset_visible_frame = engine
            .renderer
            .gaussian_visible_workset_stats()
            .map(myth::GaussianWorksetStats::submitted_frame);
        #[cfg(feature = "rdg_bench_support")]
        let visible_readback = engine
            .renderer
            .gaussian_visible_workset_diagnostics()
            .unwrap_or_default();
        Self {
            stream_baseline: probe_stream_totals(engine, handle),
            observe_mgs: engine
                .assets
                .myth_gaussian_stream_snapshot(handle)
                .is_some(),
            last_workset_submitted_frame,
            #[cfg(feature = "rdg_bench_support")]
            last_workset_visible_frame,
            #[cfg(feature = "rdg_bench_support")]
            visible_readback_dropped_baseline: visible_readback.dropped_samples(),
            #[cfg(feature = "rdg_bench_support")]
            visible_readback_errors_baseline: visible_readback.map_errors(),
            ..Self::default()
        }
    }

    fn record(&mut self, engine: &Engine, handle: myth::GaussianAssetHandle) {
        #[cfg(feature = "3dgs-sog")]
        let observed_playcanvas =
            if let Some(snapshot) = engine.assets.streamed_sog_snapshot(handle) {
                let stats = snapshot.stats();
                self.stream_requested_peak = self.stream_requested_peak.max(stats.requested);
                self.stream_ready_peak = self.stream_ready_peak.max(stats.ready);
                self.stream_failed_peak = self.stream_failed_peak.max(stats.failed);
                self.stream_retries = stats.retries.saturating_sub(self.stream_baseline.retries);
                self.stream_cache_bytes_peak = self.stream_cache_bytes_peak.max(stats.cache_bytes);
                self.stream_evictions = stats
                    .evictions
                    .saturating_sub(self.stream_baseline.evictions);
                self.stream_successful_fetches = stats
                    .successful_fetches
                    .saturating_sub(self.stream_baseline.successful_fetches);
                self.stream_fetched_encoded_bytes = stats
                    .fetched_encoded_bytes
                    .saturating_sub(self.stream_baseline.fetched_encoded_bytes);
                self.stream_successful_decodes = stats
                    .successful_decodes
                    .saturating_sub(self.stream_baseline.successful_decodes);
                self.stream_decoded_resident_bytes = stats
                    .decoded_resident_bytes
                    .saturating_sub(self.stream_baseline.decoded_resident_bytes);
                self.stream_range_fetch_wall_time_ns = 0;
                self.stream_fetch_wall_time_ns = stats
                    .fetch_wall_time_ns
                    .saturating_sub(self.stream_baseline.fetch_wall_time_ns);
                self.stream_decode_wall_time_ns = stats
                    .decode_wall_time_ns
                    .saturating_sub(self.stream_baseline.decode_wall_time_ns);
                self.stream_fetch_failures = stats
                    .fetch_failures
                    .saturating_sub(self.stream_baseline.fetch_failures);
                self.stream_decode_failures = stats
                    .decode_failures
                    .saturating_sub(self.stream_baseline.decode_failures);
                self.stream_cancelled_requests = stats
                    .cancelled_requests
                    .saturating_sub(self.stream_baseline.cancelled_requests);
                true
            } else {
                false
            };
        #[cfg(not(feature = "3dgs-sog"))]
        let observed_playcanvas = false;

        if self.observe_mgs
            && !observed_playcanvas
            && let Some(snapshot) = engine.assets.myth_gaussian_stream_snapshot(handle)
        {
            let stats = snapshot.stats();
            let failures = stats
                .range_failures
                .saturating_add(stats.resource_failures)
                .saturating_add(stats.hash_failures)
                .saturating_add(stats.decompression_failures)
                .saturating_add(stats.decode_failures);
            self.stream_requested_peak = self
                .stream_requested_peak
                .max(u32::try_from(stats.resource_fetches).unwrap_or(u32::MAX));
            self.stream_ready_peak = self
                .stream_ready_peak
                .max(u32::try_from(snapshot.ready_pages().len()).unwrap_or(u32::MAX));
            self.stream_failed_peak = self
                .stream_failed_peak
                .max(u32::try_from(failures).unwrap_or(u32::MAX));
            self.stream_retries = 0;
            self.stream_cache_bytes_peak = self.stream_cache_bytes_peak.max(stats.cache_bytes);
            self.stream_evictions = stats
                .evictions
                .saturating_sub(self.stream_baseline.evictions);
            self.stream_successful_fetches = stats
                .resource_fetches
                .saturating_sub(self.stream_baseline.successful_fetches);
            self.stream_fetched_encoded_bytes = stats
                .resource_bytes
                .saturating_sub(self.stream_baseline.fetched_encoded_bytes);
            self.stream_successful_decodes = stats
                .decoded_pages
                .saturating_sub(self.stream_baseline.successful_decodes);
            self.stream_decoded_resident_bytes = stats
                .decoded_resource_bytes
                .saturating_sub(self.stream_baseline.decoded_resident_bytes);
            self.stream_range_fetch_wall_time_ns = stats
                .range_fetch_wall_time_ns
                .saturating_sub(self.stream_baseline.range_fetch_wall_time_ns);
            self.stream_fetch_wall_time_ns = stats
                .resource_fetch_wall_time_ns
                .saturating_sub(self.stream_baseline.fetch_wall_time_ns);
            self.stream_decode_wall_time_ns = stats
                .page_decode_wall_time_ns
                .saturating_sub(self.stream_baseline.decode_wall_time_ns);
            self.stream_fetch_failures = stats
                .range_failures
                .saturating_add(stats.resource_failures)
                .saturating_add(stats.hash_failures)
                .saturating_sub(self.stream_baseline.fetch_failures);
            self.stream_decode_failures = stats
                .decompression_failures
                .saturating_add(stats.decode_failures)
                .saturating_sub(self.stream_baseline.decode_failures);
            self.stream_cancelled_requests = 0;
        }

        if let Some(stats) = engine.renderer.gaussian_residency_stats() {
            self.gpu_source_bytes_peak = self
                .gpu_source_bytes_peak
                .max(stats.resident_source_bytes());
            self.gpu_upload_bytes = self.gpu_upload_bytes.saturating_add(stats.uploaded_bytes());
            self.gpu_deferred_bytes_peak = self.gpu_deferred_bytes_peak.max(stats.deferred_bytes());
            self.gpu_over_budget_frames = self
                .gpu_over_budget_frames
                .saturating_add(u64::from(stats.over_budget()));
        }

        if let Some(stats) = engine.renderer.gaussian_workset_stats() {
            let submitted_frame = stats.submitted_frame();
            if stats.workset_count() != 0 && stats.selected_splats() != 0 {
                self.first_workset_submitted_frame
                    .get_or_insert(submitted_frame);
            }
            if self.last_workset_submitted_frame != Some(submitted_frame) {
                self.last_workset_submitted_frame = Some(submitted_frame);
                self.workset_samples = self.workset_samples.saturating_add(1);
                self.workset_count_peak = self.workset_count_peak.max(stats.workset_count());
                record_probe_splat_stage(
                    &mut self.workset_reference_splats_peak,
                    &mut self.workset_reference_splats_total,
                    &mut self.workset_reference_splats_last,
                    stats.reference_splats(),
                );
                record_probe_splat_stage(
                    &mut self.workset_candidate_splats_peak,
                    &mut self.workset_candidate_splats_total,
                    &mut self.workset_candidate_splats_last,
                    stats.candidate_splats(),
                );
                record_probe_splat_stage(
                    &mut self.workset_preserve_selected_splats_peak,
                    &mut self.workset_preserve_selected_splats_total,
                    &mut self.workset_preserve_selected_splats_last,
                    stats.preserve_selected_splats(),
                );
                record_probe_splat_stage(
                    &mut self.workset_refilled_splats_peak,
                    &mut self.workset_refilled_splats_total,
                    &mut self.workset_refilled_splats_last,
                    stats.refilled_splats(),
                );
                record_probe_splat_stage(
                    &mut self.workset_selected_splats_peak,
                    &mut self.workset_selected_splats_total,
                    &mut self.workset_selected_splats_last,
                    stats.selected_splats(),
                );
                self.workset_capacity_splats_peak = self
                    .workset_capacity_splats_peak
                    .max(stats.capacity_splats());
                self.workset_radix_sort_padding_splats_peak = self
                    .workset_radix_sort_padding_splats_peak
                    .max(stats.radix_sort_padding_splats());
                self.workset_dropped_splats_peak =
                    self.workset_dropped_splats_peak.max(stats.dropped_splats());
                self.workset_dropped_frames = self
                    .workset_dropped_frames
                    .saturating_add(u64::from(stats.dropped_splats() != 0));
                self.workset_utilization_peak =
                    self.workset_utilization_peak.max(stats.utilization());
            }
        }

        #[cfg(feature = "rdg_bench_support")]
        if let Some(diagnostics) = engine.renderer.gaussian_visible_workset_diagnostics() {
            self.workset_visible_readback_dropped = diagnostics
                .dropped_samples()
                .saturating_sub(self.visible_readback_dropped_baseline);
            self.workset_visible_readback_errors = diagnostics
                .map_errors()
                .saturating_sub(self.visible_readback_errors_baseline);
            if let Some(stats) = diagnostics.latest()
                && self.last_workset_visible_frame != Some(stats.submitted_frame())
            {
                self.last_workset_visible_frame = Some(stats.submitted_frame());
                self.workset_visible_samples = self.workset_visible_samples.saturating_add(1);
                self.workset_visible_splats_peak = self
                    .workset_visible_splats_peak
                    .max(stats.visible_splats().unwrap_or_default());
            }
        }

        #[cfg(feature = "rdg_bench_support")]
        if let Some(diagnostics) = engine.renderer.latest_rdg_diagnostics() {
            use myth::renderer::graph::core::RdgFramePhase;

            self.rdg_extract_elapsed_ns
                .push(diagnostics.phase_elapsed_ns(RdgFramePhase::Extract));
            self.rdg_prepare_elapsed_ns
                .push(diagnostics.phase_elapsed_ns(RdgFramePhase::PreparePasses));
            self.rdg_finalize_elapsed_ns
                .push(diagnostics.phase_elapsed_ns(RdgFramePhase::FinalizeDrawPlans));
            self.rdg_record_elapsed_ns
                .push(diagnostics.phase_elapsed_ns(RdgFramePhase::RecordCommands));
            self.rdg_submit_elapsed_ns
                .push(diagnostics.phase_elapsed_ns(RdgFramePhase::Submit));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct ProbeTraceResult {
    frames: usize,
    wall_elapsed: Duration,
    cpu_elapsed_ns: u128,
    paced: bool,
    gpu_sync_frames: usize,
    median_ns: u64,
    p95_ns: u64,
    p99_ns: u64,
    max_ns: u64,
    telemetry: ProbeTelemetry,
}

#[cfg(not(target_arch = "wasm32"))]
fn read_probe_usize(name: &str, default: usize, allow_zero: bool) -> usize {
    let Ok(value) = std::env::var(name) else {
        return default;
    };
    let parsed = value
        .parse::<usize>()
        .unwrap_or_else(|_| panic!("{name} must be an unsigned integer, got {value:?}"));
    assert!(allow_zero || parsed > 0, "{name} must be greater than zero");
    parsed
}

#[cfg(not(target_arch = "wasm32"))]
fn read_probe_u64(name: &str, default: u64, allow_zero: bool) -> u64 {
    let Ok(value) = std::env::var(name) else {
        return default;
    };
    let parsed = value
        .parse::<u64>()
        .unwrap_or_else(|_| panic!("{name} must be an unsigned integer, got {value:?}"));
    assert!(allow_zero || parsed > 0, "{name} must be greater than zero");
    parsed
}

#[cfg(not(target_arch = "wasm32"))]
fn read_probe_bool(name: &str, default: bool) -> bool {
    let Ok(value) = std::env::var(name) else {
        return default;
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "" | "0" | "false" | "no" | "off" => false,
        _ => panic!("{name} must be a boolean (1/0, true/false, yes/no, or on/off), got {value:?}"),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_probe_runtime_config(
    preset: Option<&str>,
    budget_strategy: Option<&str>,
) -> Result<ProbeRuntimeConfig, String> {
    let preset = match preset {
        None | Some("balanced") => GaussianRuntimePreset::Balanced,
        Some("performance") => GaussianRuntimePreset::Performance,
        Some("quality") => GaussianRuntimePreset::Quality,
        Some(value) => {
            return Err(format!(
                "{PROBE_RUNTIME_PRESET_ENV} must be exactly performance, balanced, or quality; got {value:?}"
            ));
        }
    };
    let budget_strategy_override = match budget_strategy {
        None => None,
        Some("preserve-reference-density") => {
            Some(GaussianBudgetStrategy::PreserveReferenceDensity)
        }
        Some("fill-visible") => Some(GaussianBudgetStrategy::FillVisible),
        Some(value) => {
            return Err(format!(
                "{PROBE_BUDGET_STRATEGY_ENV} must be exactly preserve-reference-density or fill-visible; got {value:?}"
            ));
        }
    };
    Ok(ProbeRuntimeConfig {
        preset,
        budget_strategy_override,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn read_probe_utf8_env(name: &str) -> Result<Option<String>, String> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("{name} must contain valid UTF-8 text"))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn requested_probe_runtime_config() -> myth::Result<ProbeRuntimeConfig> {
    let preset =
        read_probe_utf8_env(PROBE_RUNTIME_PRESET_ENV).map_err(myth::errors::Error::General)?;
    let budget_strategy =
        read_probe_utf8_env(PROBE_BUDGET_STRATEGY_ENV).map_err(myth::errors::Error::General)?;
    parse_probe_runtime_config(preset.as_deref(), budget_strategy.as_deref())
        .map_err(myth::errors::Error::General)
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_probe_camera_motion(value: Option<&str>) -> Result<ProbeCameraMotion, String> {
    match value {
        None | Some("orbit") => Ok(ProbeCameraMotion::Orbit),
        Some("fixed-near") => Ok(ProbeCameraMotion::FixedNear),
        Some(value) => Err(format!(
            "{PROBE_CAMERA_MOTION_ENV} must be exactly orbit or fixed-near; got {value:?}"
        )),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn requested_probe_camera_motion() -> myth::Result<ProbeCameraMotion> {
    let value =
        read_probe_utf8_env(PROBE_CAMERA_MOTION_ENV).map_err(myth::errors::Error::General)?;
    parse_probe_camera_motion(value.as_deref()).map_err(myth::errors::Error::General)
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_camera_motion_label(motion: ProbeCameraMotion) -> &'static str {
    match motion {
        ProbeCameraMotion::Orbit => "orbit",
        ProbeCameraMotion::FixedNear => "fixed-near",
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_runtime_preset_label(preset: GaussianRuntimePreset) -> &'static str {
    match preset {
        GaussianRuntimePreset::Performance => "performance",
        GaussianRuntimePreset::Balanced => "balanced",
        GaussianRuntimePreset::Quality => "quality",
        _ => "unknown",
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_budget_strategy_label(strategy: GaussianBudgetStrategy) -> &'static str {
    match strategy {
        GaussianBudgetStrategy::PreserveReferenceDensity => "preserve-reference-density",
        GaussianBudgetStrategy::FillVisible => "fill-visible",
        _ => "unknown",
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn requested_probe_camera_path() -> myth::Result<Option<ProbeCameraPath>> {
    let Some(raw_path) = std::env::var_os(PROBE_CAMERA_PATH_ENV) else {
        return Ok(None);
    };
    if raw_path.is_empty() {
        return Err(myth::errors::Error::General(format!(
            "{PROBE_CAMERA_PATH_ENV} must identify a non-empty JSON file path"
        )));
    }
    let path = PathBuf::from(raw_path);
    let metadata = std::fs::metadata(&path).map_err(|error| {
        myth::errors::Error::General(format!(
            "Failed to inspect {PROBE_CAMERA_PATH_ENV} '{}': {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(myth::errors::Error::General(format!(
            "{PROBE_CAMERA_PATH_ENV} '{}' is not a file",
            path.display()
        )));
    }
    if metadata.len() == 0 || metadata.len() > PROBE_CAMERA_PATH_MAX_BYTES {
        return Err(myth::errors::Error::General(format!(
            "{PROBE_CAMERA_PATH_ENV} '{}' has {} bytes; expected 1..={PROBE_CAMERA_PATH_MAX_BYTES}",
            path.display(),
            metadata.len()
        )));
    }
    let file = std::fs::File::open(&path).map_err(|error| {
        myth::errors::Error::General(format!(
            "Failed to open {PROBE_CAMERA_PATH_ENV} '{}': {error}",
            path.display()
        ))
    })?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(PROBE_CAMERA_PATH_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            myth::errors::Error::General(format!(
                "Failed to read {PROBE_CAMERA_PATH_ENV} '{}': {error}",
                path.display()
            ))
        })?;
    if bytes.is_empty()
        || bytes.len() as u64 > PROBE_CAMERA_PATH_MAX_BYTES
        || bytes.len() as u64 != metadata.len()
    {
        return Err(myth::errors::Error::General(format!(
            "{PROBE_CAMERA_PATH_ENV} '{}' changed from {} to {} bytes while being read; expected a stable 1..={PROBE_CAMERA_PATH_MAX_BYTES}-byte file",
            path.display(),
            metadata.len(),
            bytes.len()
        )));
    }
    let document = serde_json::from_slice::<ProbeCameraPathDocument>(&bytes).map_err(|error| {
        myth::errors::Error::General(format!(
            "Failed to parse {PROBE_CAMERA_PATH_ENV} '{}' as strict camera-path JSON: {error}",
            path.display()
        ))
    })?;
    if document.kind != PROBE_CAMERA_PATH_KIND {
        return Err(myth::errors::Error::General(format!(
            "{PROBE_CAMERA_PATH_ENV} '{}' kind must be {PROBE_CAMERA_PATH_KIND:?}, got {:?}",
            path.display(),
            document.kind
        )));
    }
    if document.schema_version != PROBE_CAMERA_PATH_SCHEMA_VERSION {
        return Err(myth::errors::Error::General(format!(
            "{PROBE_CAMERA_PATH_ENV} '{}' schemaVersion must be {PROBE_CAMERA_PATH_SCHEMA_VERSION:?}, got {:?}",
            path.display(),
            document.schema_version
        )));
    }
    let target = Vec3::from_array(document.target);
    if !target.is_finite() {
        return Err(myth::errors::Error::General(format!(
            "{PROBE_CAMERA_PATH_ENV} '{}' target must contain exactly three finite f32 values",
            path.display()
        )));
    }
    if !document.radius.is_finite() || document.radius <= 0.0 {
        return Err(myth::errors::Error::General(format!(
            "{PROBE_CAMERA_PATH_ENV} '{}' radius must be a finite positive f32",
            path.display()
        )));
    }
    Ok(Some(ProbeCameraPath {
        target,
        radius: document.radius,
    }))
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_is_enabled() -> bool {
    read_probe_bool(PROBE_ENV, false)
}

#[cfg(not(target_arch = "wasm32"))]
fn load_probe_is_enabled() -> bool {
    read_probe_bool(LOAD_PROBE_ENV, false)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_load_probe() -> myth::Result<()> {
    let timeout = Duration::from_secs(read_probe_u64(
        PROBE_TIMEOUT_SECS_ENV,
        DEFAULT_PROBE_TIMEOUT_SECS,
        false,
    ));
    let requested_asset = requested_gaussian_asset();
    let requested_package = requested_gaussian_package();
    if requested_asset.is_some() && requested_package.is_some() {
        return Err(myth::errors::Error::General(format!(
            "MYTH_GAUSSIAN_ASSET and {PACKAGE_PROBE_ENV} are mutually exclusive"
        )));
    }
    let source = requested_asset
        .unwrap_or_else(|| PathBuf::from(format!("{ASSET_PATH}3dgs/point_cloud.npz")));
    let source_label = requested_package
        .as_deref()
        .map_or_else(|| source.display().to_string(), asset_source_for_log);
    let assets = AssetServer::new();

    // Runtime startup is harness setup, not asset-loading work, and must not
    // bias the request-to-storage-ready comparison.
    let runtime = tokio::runtime::Runtime::new().map_err(|error| {
        myth::errors::Error::General(format!(
            "Failed to create Gaussian load-probe runtime: {error}"
        ))
    })?;

    // Each load-probe process issues exactly one request against a fresh
    // AssetServer through its public async API. Start before dispatch; that API
    // returns only after the completion event has promoted the asset to storage.
    let started = Instant::now();
    let (handle, package_owner) = if let Some(package_source) = requested_package {
        let package = runtime
            .block_on(async {
                tokio::time::timeout(timeout, assets.load_gaussian_package_async(package_source))
                    .await
            })
            .map_err(|_| {
                myth::errors::Error::General(format!(
                    "Gaussian Package load probe did not reach asset storage within {:.1}s",
                    timeout.as_secs_f64()
                ))
            })??;
        (package.visual(), Some(package))
    } else {
        let handle = runtime
            .block_on(async {
                tokio::time::timeout(
                    timeout,
                    load_requested_gaussian_asset_async(&assets, &source),
                )
                .await
            })
            .map_err(|_| {
                myth::errors::Error::General(format!(
                    "Gaussian load probe did not reach asset storage within {:.1}s",
                    timeout.as_secs_f64()
                ))
            })??;
        (handle, None)
    };
    let request_ready = started.elapsed();
    let asset = assets.gaussian_assets.get(handle).ok_or_else(|| {
        myth::errors::Error::General(
            "Gaussian load probe async API returned before asset storage was ready".into(),
        )
    })?;
    let splats = asset.num_points();
    if splats == 0 {
        return Err(myth::errors::Error::General(
            "Gaussian load probe produced an empty asset".into(),
        ));
    }
    println!(
        "GAUSSIAN_LOAD_GATE version=1 source={source_label:?} package={} request_ready_ms={:.3} splats={splats} clean=true",
        package_owner.is_some(),
        request_ready.as_secs_f64() * 1_000.0,
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn set_probe_camera(scene: &mut Scene, camera: NodeHandle, position: Vec3, target: Vec3) {
    scene
        .edit_node(camera)
        .set_position(position.x, position.y, position.z)
        .look_at(target);
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_package_affine(transform: myth::GaussianPackageTransform) -> Affine3A {
    Affine3A::from_scale_rotation_translation(
        Vec3::from_array(transform.scale()),
        Quat::from_array(transform.rotation()),
        Vec3::from_array(transform.translation()),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn apply_probe_package_transform(
    scene: &mut Scene,
    node: NodeHandle,
    transform: myth::GaussianPackageTransform,
) {
    let translation = transform.translation();
    let rotation = transform.rotation();
    let scale = transform.scale();
    scene
        .edit_node(node)
        .set_position(translation[0], translation[1], translation[2])
        .set_rotation(Quat::from_array(rotation))
        .set_scale_xyz(scale[0], scale[1], scale[2]);
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_camera_position(target: Vec3, radius: f32, trace_frame: usize, frames: usize) -> Vec3 {
    let progress = if frames <= 1 {
        1.0
    } else {
        trace_frame as f32 / (frames - 1) as f32
    };
    let smooth = progress * progress * (3.0 - 2.0 * progress);
    // Keep the trace outside the asset's bounding sphere. The old 0.35x
    // endpoint placed the camera deep inside large clouds and turned the
    // benchmark into an extreme overdraw test unrelated to normal framing.
    let distance = radius * (2.8 + (PROBE_NEAR_DISTANCE_SCALE - 2.8) * smooth);
    let angle = std::f32::consts::TAU * progress;
    target
        + Vec3::new(
            angle.sin() * distance,
            radius * (0.15 + 0.2 * (angle * 0.5).sin()),
            angle.cos() * distance,
        )
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_trace_camera_position(
    target: Vec3,
    radius: f32,
    trace_frame: usize,
    frames: usize,
    motion: ProbeCameraMotion,
) -> Vec3 {
    match motion {
        ProbeCameraMotion::Orbit => probe_camera_position(target, radius, trace_frame, frames),
        // `frames <= 1` selects the near endpoint in `probe_camera_position`.
        // Repeat that exact view so A/B timing is not diluted by a moving path.
        ProbeCameraMotion::FixedNear => probe_camera_position(target, radius, 0, 1),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbeSettleSnapshot {
    stream_cache_revision: Option<u64>,
    stream_busy: bool,
    stream_failed: u64,
    stream_presentation_ready: bool,
    resident_units: u64,
    resident_source_bytes: u64,
    requested_units: u64,
    deferred_units: u64,
    over_budget: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl ProbeSettleSnapshot {
    fn is_quiet(self) -> bool {
        !self.stream_busy
            && self.stream_failed == 0
            && self.stream_presentation_ready
            && self.resident_units > 0
            && self.deferred_units == 0
    }

    fn stable_frames_required(self) -> usize {
        if self.stream_cache_revision.is_some() {
            // Streamed LOD is re-evaluated every ten submitted frames. Cross
            // that cadence before declaring the current demand stable.
            PROBE_STREAM_SETTLE_STABLE_FRAMES
        } else {
            PROBE_STATIC_SETTLE_STABLE_FRAMES
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_settle_snapshot(
    engine: &Engine,
    handle: myth::GaussianAssetHandle,
) -> Option<ProbeSettleSnapshot> {
    #[cfg(feature = "3dgs-sog")]
    let (stream_cache_revision, stream_busy, stream_failed, stream_source_identity) =
        if let Some(snapshot) = engine.assets.streamed_sog_snapshot(handle) {
            let stats = snapshot.stats();
            (
                Some(snapshot.cache_revision()),
                stats.queued != 0 || stats.loading != 0,
                u64::from(stats.failed),
                Some(snapshot.source_identity()),
            )
        } else if let Some(snapshot) = engine.assets.myth_gaussian_stream_snapshot(handle) {
            mgs_probe_settle_state(&snapshot)
        } else {
            (None, false, 0, None)
        };
    #[cfg(not(feature = "3dgs-sog"))]
    let (stream_cache_revision, stream_busy, stream_failed, stream_source_identity) = engine
        .assets
        .myth_gaussian_stream_snapshot(handle)
        .map_or((None, false, 0, None), |snapshot| {
            mgs_probe_settle_state(&snapshot)
        });

    let stream_presentation_ready = stream_source_identity.is_none_or(|source_identity| {
        probe_streaming_source(engine, handle, source_identity).is_some_and(|source| {
            source.demanded_region_instances() > 0
                && source.draw_submitted_region_instances() > 0
                && source.submitted_selected_splats() > 0
                && source.lod_settled()
        })
    });

    let residency = engine.renderer.gaussian_residency_stats()?;
    Some(ProbeSettleSnapshot {
        stream_cache_revision,
        stream_busy,
        stream_failed,
        stream_presentation_ready,
        resident_units: residency.resident_units(),
        resident_source_bytes: residency.resident_source_bytes(),
        requested_units: residency.requested_units(),
        deferred_units: residency.deferred_units(),
        over_budget: residency.over_budget(),
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_streaming_source(
    engine: &Engine,
    handle: myth::GaussianAssetHandle,
    source_identity: u64,
) -> Option<myth::GaussianStreamingSourceStats> {
    engine
        .renderer
        .gaussian_streaming_presentation_stats()?
        .sources()
        .iter()
        .copied()
        .find(|source| source.handle() == handle && source.source_identity() == source_identity)
}

#[cfg(not(target_arch = "wasm32"))]
fn mgs_probe_settle_state(
    snapshot: &myth::MythGaussianStreamSnapshot,
) -> (Option<u64>, bool, u64, Option<u64>) {
    let stats = snapshot.stats();
    let work = snapshot.work_state();
    let failures = stats
        .range_failures
        .saturating_add(stats.resource_failures)
        .saturating_add(stats.hash_failures)
        .saturating_add(stats.decompression_failures)
        .saturating_add(stats.decode_failures)
        .saturating_add(u64::from(work.failed_demands()));
    (
        Some(snapshot.cache_revision()),
        work.has_pending_work(),
        failures,
        Some(snapshot.source_identity()),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_native_package_runtime(
    engine: &Engine,
    handle: myth::GaussianAssetHandle,
    package: &myth::GaussianPackageAsset,
    source_label: &str,
    initial_settle: Duration,
    fine_settle: Duration,
) -> myth::Result<()> {
    if package.visual() != handle {
        return Err(myth::errors::Error::General(
            "Gaussian Package probe lost its active visual binding".into(),
        ));
    }
    if !package
        .document()
        .content()
        .format()
        .is_myth_gaussian_stream_packed()
    {
        return Err(myth::errors::Error::General(
            "Gaussian Package URL gate requires Packed MGS content".into(),
        ));
    }
    let provenance = package.document().provenance().ok_or_else(|| {
        myth::errors::Error::General(
            "Gaussian Package URL gate requires reproducible build provenance".into(),
        )
    })?;
    let snapshot = engine
        .assets
        .myth_gaussian_stream_snapshot(handle)
        .ok_or_else(|| {
            myth::errors::Error::General(
                "Gaussian Package URL gate did not retain an MGS runtime snapshot".into(),
            )
        })?;
    if snapshot.transport() != myth::MythGaussianStreamTransportKind::Packed {
        return Err(myth::errors::Error::General(
            "Gaussian Package URL gate resolved a non-Packed MGS transport".into(),
        ));
    }
    let stats = snapshot.stats();
    let work = snapshot.work_state();
    let failures = stats
        .range_failures
        .saturating_add(stats.resource_failures)
        .saturating_add(stats.hash_failures)
        .saturating_add(stats.decompression_failures)
        .saturating_add(stats.decode_failures)
        .saturating_add(u64::from(work.failed_demands()));
    let presentation = probe_streaming_source(engine, handle, snapshot.source_identity())
        .ok_or_else(|| {
            myth::errors::Error::General(
                "Gaussian Package URL gate never submitted its MGS source for drawing".into(),
            )
        })?;
    if failures != 0
        || stats.full_response_fallbacks != 0
        || stats.range_requests == 0
        || stats.resource_fetches == 0
        || stats.decoded_pages == 0
        || work.has_pending_work()
        || presentation.demanded_region_instances() == 0
        || presentation.cpu_ready_region_instances() != presentation.demanded_region_instances()
        || presentation.gpu_resident_region_instances() != presentation.demanded_region_instances()
        || presentation.draw_submitted_region_instances() == 0
        || presentation.submitted_selected_splats() == 0
        || !presentation.lod_settled()
    {
        return Err(myth::errors::Error::General(format!(
            "Gaussian Package URL gate did not close cleanly: range_requests={}, \
             range_failures={}, full_response_fallbacks={}, resource_fetches={}, \
             resource_failures={}, hash_failures={}, decompression_failures={}, \
             decode_failures={}, decoded_pages={}, ready_pages={}, live_demands={}, \
             queued_demands={}, in_flight_demands={}, cpu_ready_demands={}, failed_demands={}, \
             demanded_regions={}, cpu_ready_regions={}, gpu_resident_regions={}, \
             drawn_regions={}, selected_splats={}, lod_settled={}",
            stats.range_requests,
            stats.range_failures,
            stats.full_response_fallbacks,
            stats.resource_fetches,
            stats.resource_failures,
            stats.hash_failures,
            stats.decompression_failures,
            stats.decode_failures,
            stats.decoded_pages,
            snapshot.ready_pages().len(),
            work.live_demands(),
            work.queued_demands(),
            work.in_flight_demands(),
            work.cpu_ready_demands(),
            work.failed_demands(),
            presentation.demanded_region_instances(),
            presentation.cpu_ready_region_instances(),
            presentation.gpu_resident_region_instances(),
            presentation.draw_submitted_region_instances(),
            presentation.submitted_selected_splats(),
            presentation.lod_settled(),
        )));
    }
    let first_submitted_frame = presentation.first_draw_submitted_frame().ok_or_else(|| {
        myth::errors::Error::General(
            "Gaussian Package URL gate never submitted a non-empty MGS draw".into(),
        )
    })?;
    println!(
        "GAUSSIAN_PACKAGE_URL_GATE version=2 source={source_label:?} package=true \
         transport=packed initial_settle_ms={:.3} fine_settle_ms={:.3} \
         first_submitted_frame={first_submitted_frame} range_requests={} range_failures={} \
         range_fetch_wall_time_ns={} full_response_fallbacks={} resource_fetches={} \
         resource_fetch_wall_time_ns={} resource_bytes={} decoded_pages={} \
         page_decode_wall_time_ns={} decoded_cache_bytes={} packed_metadata_bytes={} ready_pages={} \
         live_demands={} cpu_ready_demands={} demanded_regions={} drawn_regions={} \
         selected_splats={} lod_settled={} package_recipe_sha256={} visual_build_key_sha256={} \
         package_build_key_sha256={} clean=true",
        initial_settle.as_secs_f64() * 1_000.0,
        fine_settle.as_secs_f64() * 1_000.0,
        stats.range_requests,
        stats.range_failures,
        stats.range_fetch_wall_time_ns,
        stats.full_response_fallbacks,
        stats.resource_fetches,
        stats.resource_fetch_wall_time_ns,
        stats.resource_bytes,
        stats.decoded_pages,
        stats.page_decode_wall_time_ns,
        stats.decoded_cache_bytes,
        stats.packed_metadata_bytes,
        snapshot.ready_pages().len(),
        work.live_demands(),
        work.cpu_ready_demands(),
        presentation.demanded_region_instances(),
        presentation.draw_submitted_region_instances(),
        presentation.submitted_selected_splats(),
        presentation.lod_settled(),
        provenance.package_build_key().package_recipe_sha256(),
        provenance.visual_build_key().sha256(),
        provenance.package_build_key().sha256(),
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn drive_probe_frame(
    engine: &mut Engine,
    camera: NodeHandle,
    position: Vec3,
    target: Vec3,
) -> myth::Result<()> {
    let scene = engine.scene_manager.active_scene_mut().ok_or_else(|| {
        myth::errors::Error::General("Gaussian probe lost its active scene".into())
    })?;
    set_probe_camera(scene, camera, position, target);
    engine.update(1.0 / 60.0);
    if !engine.render_active_scene() {
        return Err(myth::errors::Error::General(
            "Gaussian probe could not render the active scene".into(),
        ));
    }
    engine.poll_device();
    engine.maybe_prune();
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn drain_probe_gpu(engine: &Engine) -> myth::Result<()> {
    let context = engine.renderer.wgpu_ctx().ok_or_else(|| {
        myth::errors::Error::General("Gaussian probe renderer is not initialized".into())
    })?;
    // Wait for an explicit fence submission. Polling an unspecified "latest"
    // submission can race asynchronous instrumentation and block on work that
    // was not part of this probe interval.
    let encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian-probe-drain-fence"),
        });
    let fence = context.queue.submit(std::iter::once(encoder.finish()));
    let (completed_tx, completed_rx) = std::sync::mpsc::sync_channel(1);
    context.queue.on_submitted_work_done(move || {
        let _ = completed_tx.send(());
    });
    context
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(fence),
            timeout: Some(Duration::from_secs(DEFAULT_PROBE_TIMEOUT_SECS)),
        })
        .map_err(|error| {
            myth::errors::Error::General(format!("Gaussian probe GPU drain failed: {error}"))
        })?;
    completed_rx
        .recv_timeout(Duration::from_secs(DEFAULT_PROBE_TIMEOUT_SECS))
        .map_err(|error| {
            myth::errors::Error::General(format!(
                "Gaussian probe GPU completion callback failed: {error}"
            ))
        })?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn wait_for_probe_settle(
    engine: &mut Engine,
    handle: myth::GaussianAssetHandle,
    camera: NodeHandle,
    position: Vec3,
    target: Vec3,
    timeout: Duration,
    gpu_sync_frames: usize,
    telemetry: &mut ProbeTelemetry,
) -> myth::Result<Duration> {
    let started = Instant::now();
    let mut rendered_frames = 0usize;
    let mut stable_frames = 0usize;
    let mut last_quiet_snapshot = None;
    let mut last_stream_cache_revision = None;
    let mut render_next = true;
    let idle_period = Duration::from_secs_f64(1.0 / 60.0);
    loop {
        if render_next {
            drive_probe_frame(engine, camera, position, target)?;
            rendered_frames = rendered_frames.saturating_add(1);
            telemetry.record(engine, handle);
            if gpu_sync_frames != 0 && rendered_frames.is_multiple_of(gpu_sync_frames) {
                drain_probe_gpu(engine)?;
            }
        } else {
            // Asset futures must keep progressing while I/O is pending, but a
            // new Gaussian sort/render is useful only after cache state changes.
            let idle_started = Instant::now();
            engine.update(1.0 / 60.0);
            engine.poll_device();
            engine.maybe_prune();
            if let Some(remaining) = idle_period.checked_sub(idle_started.elapsed()) {
                std::thread::sleep(remaining);
            }
        }

        if let Some(error) = engine.assets.gaussian_assets.get_error(handle) {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe asset load failed: {error}"
            )));
        }
        let snapshot = probe_settle_snapshot(engine, handle);
        if let Some(snapshot) = snapshot
            && snapshot.stream_failed != 0
        {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe stream reported {} failed chunk(s)",
                snapshot.stream_failed
            )));
        }

        if render_next && snapshot.is_some_and(ProbeSettleSnapshot::is_quiet) {
            if last_quiet_snapshot == snapshot {
                stable_frames = stable_frames.saturating_add(1);
            } else {
                last_quiet_snapshot = snapshot;
                stable_frames = 1;
            }
        } else if !snapshot.is_some_and(ProbeSettleSnapshot::is_quiet) {
            stable_frames = 0;
            last_quiet_snapshot = None;
        }
        if snapshot.is_some_and(|value| stable_frames >= value.stable_frames_required()) {
            if gpu_sync_frames != 0 && !rendered_frames.is_multiple_of(gpu_sync_frames) {
                drain_probe_gpu(engine)?;
            }
            return Ok(started.elapsed());
        }

        render_next = snapshot.is_none_or(|value| {
            let cache_changed = value.stream_cache_revision != last_stream_cache_revision;
            !value.stream_busy || cache_changed
        });
        if let Some(snapshot) = snapshot {
            last_stream_cache_revision = snapshot.stream_cache_revision;
        }
        if started.elapsed() >= timeout {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe did not settle within {:.1}s",
                timeout.as_secs_f64()
            )));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_probe_trace(
    engine: &mut Engine,
    handle: myth::GaussianAssetHandle,
    camera: NodeHandle,
    target: Vec3,
    radius: f32,
    frames: usize,
    paced: bool,
    gpu_sync_frames: usize,
    camera_motion: ProbeCameraMotion,
) -> myth::Result<ProbeTraceResult> {
    #[cfg(feature = "rdg_bench_support")]
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
    let mut intervals = Vec::with_capacity(frames);
    let mut telemetry = ProbeTelemetry::begin_phase(engine, handle);
    let trace_started = Instant::now();
    let frame_period = Duration::from_secs_f64(1.0 / 60.0);
    let mut next_frame = trace_started;
    for frame in 0..frames {
        let frame_started = Instant::now();
        let position = probe_trace_camera_position(target, radius, frame, frames, camera_motion);
        drive_probe_frame(engine, camera, position, target)?;

        if let Some(error) = engine.assets.gaussian_assets.get_error(handle) {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe asset load failed: {error}"
            )));
        }
        if gpu_sync_frames != 0
            && ((frame + 1).is_multiple_of(gpu_sync_frames) || frame + 1 == frames)
        {
            // Bound the in-flight GPU window without copying an otherwise
            // unused 1280x720 render target back to the CPU.
            drain_probe_gpu(engine)?;
            engine.poll_device();
        }
        // Capture the runtime interval before reading probe-only telemetry.
        // Candidate revisions can add diagnostics without making that
        // instrumentation look like production frame-submit overhead.
        let frame_elapsed = frame_started.elapsed();
        telemetry.record(engine, handle);
        intervals.push(frame_elapsed.as_nanos() as u64);
        if paced {
            next_frame += frame_period;
            if let Some(remaining) = next_frame.checked_duration_since(Instant::now()) {
                std::thread::sleep(remaining);
            }
        }
    }
    let wall_elapsed = trace_started.elapsed();
    let cpu_elapsed_ns = intervals.iter().map(|&value| u128::from(value)).sum();
    intervals.sort_unstable();
    Ok(ProbeTraceResult {
        frames,
        wall_elapsed,
        cpu_elapsed_ns,
        paced,
        gpu_sync_frames,
        median_ns: percentile(&intervals, 0.50),
        p95_ns: percentile(&intervals, 0.95),
        p99_ns: percentile(&intervals, 0.99),
        max_ns: intervals.last().copied().unwrap_or_default(),
        telemetry,
    })
}

#[cfg(all(not(target_arch = "wasm32"), feature = "rdg_bench_support"))]
#[derive(Clone, Copy)]
struct ProbeGpuSample {
    renderer_frame: u64,
    frame_ns: u64,
    gaussian_ns: u64,
    gaussian_passes: usize,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "rdg_bench_support"))]
struct ProbeGpuTraceResult {
    samples: Vec<ProbeGpuSample>,
    dropped: u64,
    errors: u64,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "rdg_bench_support"))]
fn record_completed_gpu_sample(
    engine: &Engine,
    phase_baseline_frame: Option<u64>,
    submitted_frames: &[u64],
    samples: &mut Vec<ProbeGpuSample>,
) -> myth::Result<()> {
    let Some(timings) = engine.renderer.latest_rdg_gpu_timings() else {
        return Ok(());
    };
    if phase_baseline_frame.is_some_and(|baseline| timings.renderer_frame() <= baseline) {
        return Ok(());
    }
    if samples
        .last()
        .is_some_and(|sample| sample.renderer_frame == timings.renderer_frame())
    {
        return Ok(());
    }
    let expected_frame = submitted_frames
        .get(samples.len())
        .copied()
        .ok_or_else(|| {
            myth::errors::Error::General(format!(
                "Gaussian probe published an unexpected GPU timing for renderer frame {}",
                timings.renderer_frame()
            ))
        })?;
    if timings.renderer_frame() != expected_frame {
        return Err(myth::errors::Error::General(format!(
            "Gaussian probe GPU timing sequence folded across phases: expected renderer frame {expected_frame}, received {}",
            timings.renderer_frame()
        )));
    }
    let (gaussian_passes, gaussian_ns) = timings
        .passes()
        .iter()
        .filter(|pass| pass.name().starts_with("GS_"))
        .fold((0usize, 0u64), |(count, duration_ns), pass| {
            (
                count.saturating_add(1),
                duration_ns.saturating_add(pass.duration_ns() as u64),
            )
        });
    if gaussian_passes == 0 {
        return Err(myth::errors::Error::General(format!(
            "Gaussian probe GPU timing for measured renderer frame {} contained no GS_ passes",
            timings.renderer_frame()
        )));
    }
    samples.push(ProbeGpuSample {
        renderer_frame: timings.renderer_frame(),
        frame_ns: timings.gpu_total_ns() as u64,
        gaussian_ns,
        gaussian_passes,
    });
    Ok(())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "rdg_bench_support"))]
fn run_probe_gpu_trace(
    engine: &mut Engine,
    camera: NodeHandle,
    target: Vec3,
    radius: f32,
    frames: usize,
    camera_motion: ProbeCameraMotion,
) -> myth::Result<ProbeGpuTraceResult> {
    if !engine.renderer.rdg_gpu_timings_supported() {
        return Err(myth::errors::Error::General(
            "Gaussian probe requires GPU timestamp support for the formal GPU trace".into(),
        ));
    }

    // CPU and wall-clock phases run with RDG timing disabled. This dedicated
    // pass serializes every sampled frame, so instrumentation overhead cannot
    // leak into the CPU verdict and the four-slot asynchronous ring cannot
    // select an arbitrary subset of a moving-camera trace.
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
    let phase_baseline = engine.renderer.latest_rdg_gpu_timings();
    let (phase_baseline_frame, dropped_baseline, errors_baseline) =
        phase_baseline.map_or((None, 0, 0), |timings| {
            (
                Some(timings.renderer_frame()),
                timings.dropped_samples(),
                timings.map_errors(),
            )
        });
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(1);

    let mut submitted_frames = Vec::with_capacity(frames);
    let mut samples = Vec::with_capacity(frames);
    for frame in 0..frames {
        let position = probe_trace_camera_position(target, radius, frame, frames, camera_motion);
        drive_probe_frame(engine, camera, position, target)?;
        let submitted_frame = engine
            .renderer
            .latest_rdg_diagnostics()
            .and_then(|diagnostics| diagnostics.renderer_frame())
            .ok_or_else(|| {
                myth::errors::Error::General(
                    "Gaussian probe GPU trace did not submit a renderer frame".into(),
                )
            })?;
        if let Some(previous) = submitted_frames.last()
            && submitted_frame != previous + 1
        {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe submitted a discontinuous GPU trace: renderer frame {previous} was followed by {submitted_frame}"
            )));
        }
        submitted_frames.push(submitted_frame);
        drain_probe_gpu(engine)?;
        record_completed_gpu_sample(
            engine,
            phase_baseline_frame,
            &submitted_frames,
            &mut samples,
        )?;
    }

    // begin_frame() publishes mapped timings. Disable sampling first, then
    // render one unmeasured flush frame so the final measured completion is
    // consumed without creating a sample that could fold into the next phase.
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
    let flush_position =
        probe_trace_camera_position(target, radius, frames - 1, frames, camera_motion);
    drive_probe_frame(engine, camera, flush_position, target)?;
    drain_probe_gpu(engine)?;
    record_completed_gpu_sample(
        engine,
        phase_baseline_frame,
        &submitted_frames,
        &mut samples,
    )?;

    let final_timings = engine.renderer.latest_rdg_gpu_timings().ok_or_else(|| {
        myth::errors::Error::General(
            "Gaussian probe GPU trace completed without publishing timings".into(),
        )
    })?;
    let dropped = final_timings
        .dropped_samples()
        .saturating_sub(dropped_baseline);
    let errors = final_timings.map_errors().saturating_sub(errors_baseline);
    if samples.len() != frames || dropped != 0 || errors != 0 {
        return Err(myth::errors::Error::General(format!(
            "Gaussian probe GPU trace was incomplete: expected {frames} samples, received {}, dropped={dropped}, errors={errors}",
            samples.len()
        )));
    }
    if samples
        .windows(2)
        .any(|pair| pair[1].renderer_frame != pair[0].renderer_frame + 1)
    {
        return Err(myth::errors::Error::General(
            "Gaussian probe published discontinuous GPU timing frames".into(),
        ));
    }

    Ok(ProbeGpuTraceResult {
        samples,
        dropped,
        errors,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn percentile(sorted: &[u64], percentile: f64) -> u64 {
    let index = ((sorted.len().saturating_sub(1)) as f64 * percentile).round() as usize;
    sorted[index]
}

#[cfg(not(target_arch = "wasm32"))]
fn format_probe_budget_trace_fields(
    runtime: ProbeRuntimeTraceConfig,
    telemetry: &ProbeTelemetry,
) -> String {
    let mean = |total: u128| {
        if telemetry.workset_samples == 0 {
            0.0
        } else {
            total as f64 / telemetry.workset_samples as f64
        }
    };
    format!(
        "runtime_preset={} strategy={} workset_reference_splats_peak={} workset_reference_splats_mean={:.3} workset_reference_splats_last={} workset_candidate_splats_peak={} workset_candidate_splats_mean={:.3} workset_candidate_splats_last={} workset_preserve_selected_splats_peak={} workset_preserve_selected_splats_mean={:.3} workset_preserve_selected_splats_last={} workset_refilled_splats_peak={} workset_refilled_splats_mean={:.3} workset_refilled_splats_last={} workset_selected_splats_peak={} workset_selected_splats_mean={:.3} workset_selected_splats_last={}",
        probe_runtime_preset_label(runtime.preset),
        probe_budget_strategy_label(runtime.strategy),
        telemetry.workset_reference_splats_peak,
        mean(telemetry.workset_reference_splats_total),
        telemetry.workset_reference_splats_last,
        telemetry.workset_candidate_splats_peak,
        mean(telemetry.workset_candidate_splats_total),
        telemetry.workset_candidate_splats_last,
        telemetry.workset_preserve_selected_splats_peak,
        mean(telemetry.workset_preserve_selected_splats_total),
        telemetry.workset_preserve_selected_splats_last,
        telemetry.workset_refilled_splats_peak,
        mean(telemetry.workset_refilled_splats_total),
        telemetry.workset_refilled_splats_last,
        telemetry.workset_selected_splats_peak,
        mean(telemetry.workset_selected_splats_total),
        telemetry.workset_selected_splats_last,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn print_probe_trace(
    name: &str,
    result: &ProbeTraceResult,
    runtime: ProbeRuntimeTraceConfig,
    camera_motion: ProbeCameraMotion,
) {
    let wall_fps = result.frames as f64 / result.wall_elapsed.as_secs_f64();
    let cpu_fps = result.frames as f64 * 1_000_000_000.0 / result.cpu_elapsed_ns as f64;
    let budget_fields = format_probe_budget_trace_fields(runtime, &result.telemetry);
    let rdg_fields = format_probe_rdg_trace_fields(&result.telemetry);
    let camera_motion = probe_camera_motion_label(camera_motion);
    println!(
        "GAUSSIAN_TRACE_PHASE version=2 name={name} camera_motion={camera_motion} paced={} gpu_sync_frames={} frames={} wall_elapsed_ms={:.3} wall_fps={wall_fps:.3} cpu_fps={cpu_fps:.3} median_ms={:.3} p95_ms={:.3} p99_ms={:.3} max_ms={:.3} stream_requested_peak={} stream_ready_peak={} stream_failed_peak={} stream_retries={} stream_cache_mib_peak={:.3} stream_evictions={} stream_fetches={} stream_fetched_mib={:.3} stream_decodes={} stream_decoded_mib={:.3} stream_range_fetch_ms={:.3} stream_fetch_ms={:.3} stream_decode_ms={:.3} stream_fetch_failures={} stream_decode_failures={} stream_cancelled={} gpu_source_mib_peak={:.3} gpu_upload_mib={:.3} gpu_deferred_mib_peak={:.3} gpu_over_budget_frames={} workset_samples={} workset_count_peak={} workset_visible_samples={} workset_visible_splats_peak={} workset_visible_readback_dropped={} workset_visible_readback_errors={} workset_capacity_splats_peak={} workset_radix_sort_padding_splats_peak={} workset_dropped_splats_peak={} workset_dropped_frames={} workset_utilization_peak={:.6} {budget_fields} {rdg_fields}",
        result.paced,
        result.gpu_sync_frames,
        result.frames,
        result.wall_elapsed.as_secs_f64() * 1_000.0,
        result.median_ns as f64 / 1_000_000.0,
        result.p95_ns as f64 / 1_000_000.0,
        result.p99_ns as f64 / 1_000_000.0,
        result.max_ns as f64 / 1_000_000.0,
        result.telemetry.stream_requested_peak,
        result.telemetry.stream_ready_peak,
        result.telemetry.stream_failed_peak,
        result.telemetry.stream_retries,
        result.telemetry.stream_cache_bytes_peak as f64 / (1024.0 * 1024.0),
        result.telemetry.stream_evictions,
        result.telemetry.stream_successful_fetches,
        result.telemetry.stream_fetched_encoded_bytes as f64 / (1024.0 * 1024.0),
        result.telemetry.stream_successful_decodes,
        result.telemetry.stream_decoded_resident_bytes as f64 / (1024.0 * 1024.0),
        result.telemetry.stream_range_fetch_wall_time_ns as f64 / 1_000_000.0,
        result.telemetry.stream_fetch_wall_time_ns as f64 / 1_000_000.0,
        result.telemetry.stream_decode_wall_time_ns as f64 / 1_000_000.0,
        result.telemetry.stream_fetch_failures,
        result.telemetry.stream_decode_failures,
        result.telemetry.stream_cancelled_requests,
        result.telemetry.gpu_source_bytes_peak as f64 / (1024.0 * 1024.0),
        result.telemetry.gpu_upload_bytes as f64 / (1024.0 * 1024.0),
        result.telemetry.gpu_deferred_bytes_peak as f64 / (1024.0 * 1024.0),
        result.telemetry.gpu_over_budget_frames,
        result.telemetry.workset_samples,
        result.telemetry.workset_count_peak,
        result.telemetry.workset_visible_samples,
        result.telemetry.workset_visible_splats_peak,
        result.telemetry.workset_visible_readback_dropped,
        result.telemetry.workset_visible_readback_errors,
        result.telemetry.workset_capacity_splats_peak,
        result.telemetry.workset_radix_sort_padding_splats_peak,
        result.telemetry.workset_dropped_splats_peak,
        result.telemetry.workset_dropped_frames,
        result.telemetry.workset_utilization_peak,
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "rdg_bench_support"))]
fn format_probe_rdg_trace_fields(telemetry: &ProbeTelemetry) -> String {
    let median_ms = |samples: &[u64]| {
        let mut samples = samples.to_vec();
        samples.sort_unstable();
        percentile(&samples, 0.50) as f64 / 1_000_000.0
    };
    format!(
        "rdg_samples={} rdg_extract_median_ms={:.6} rdg_prepare_median_ms={:.6} \
         rdg_finalize_median_ms={:.6} rdg_record_median_ms={:.6} rdg_submit_median_ms={:.6}",
        telemetry.rdg_extract_elapsed_ns.len(),
        median_ms(&telemetry.rdg_extract_elapsed_ns),
        median_ms(&telemetry.rdg_prepare_elapsed_ns),
        median_ms(&telemetry.rdg_finalize_elapsed_ns),
        median_ms(&telemetry.rdg_record_elapsed_ns),
        median_ms(&telemetry.rdg_submit_elapsed_ns),
    )
}

#[cfg(all(not(target_arch = "wasm32"), not(feature = "rdg_bench_support")))]
fn format_probe_rdg_trace_fields(_telemetry: &ProbeTelemetry) -> &'static str {
    ""
}

#[cfg(all(not(target_arch = "wasm32"), feature = "rdg_bench_support"))]
fn print_probe_gpu_trace(
    name: &str,
    result: &ProbeGpuTraceResult,
    runtime: ProbeRuntimeTraceConfig,
    camera_motion: ProbeCameraMotion,
) {
    let mut frame_ns = result
        .samples
        .iter()
        .map(|sample| sample.frame_ns)
        .collect::<Vec<_>>();
    let mut gaussian_ns = result
        .samples
        .iter()
        .map(|sample| sample.gaussian_ns)
        .collect::<Vec<_>>();
    frame_ns.sort_unstable();
    gaussian_ns.sort_unstable();
    let gaussian_passes_min = result
        .samples
        .iter()
        .map(|sample| sample.gaussian_passes)
        .min()
        .expect("GPU trace requires at least one sample");
    let gaussian_passes_max = result
        .samples
        .iter()
        .map(|sample| sample.gaussian_passes)
        .max()
        .expect("GPU trace requires at least one sample");
    let first_renderer_frame = result.samples[0].renderer_frame;
    let last_renderer_frame = result.samples[result.samples.len() - 1].renderer_frame;
    let runtime_preset = probe_runtime_preset_label(runtime.preset);
    let strategy = probe_budget_strategy_label(runtime.strategy);
    let camera_motion = probe_camera_motion_label(camera_motion);
    println!(
        "GAUSSIAN_TRACE_GPU version=2 name={name} runtime_preset={runtime_preset} strategy={strategy} camera_motion={camera_motion} serialized=true samples={} first_renderer_frame={first_renderer_frame} last_renderer_frame={last_renderer_frame} contiguous=true frame_median_ms={:.3} frame_p95_ms={:.3} gaussian_median_ms={:.3} gaussian_p95_ms={:.3} gaussian_passes_min={gaussian_passes_min} gaussian_passes_max={gaussian_passes_max} dropped={} errors={}",
        frame_ns.len(),
        percentile(&frame_ns, 0.50) as f64 / 1_000_000.0,
        percentile(&frame_ns, 0.95) as f64 / 1_000_000.0,
        percentile(&gaussian_ns, 0.50) as f64 / 1_000_000.0,
        percentile(&gaussian_ns, 0.95) as f64 / 1_000_000.0,
        result.dropped,
        result.errors,
    );
}

#[cfg(all(feature = "3dgs-voxel", not(target_arch = "wasm32")))]
fn run_walk_sidecar_gate(
    source: &Path,
    gaussian_source: &Path,
    gaussian_node_to_world: Affine3A,
    requested_eye: Vec3,
) -> myth::Result<()> {
    let load_started = Instant::now();
    let collision = myth::load_voxel_collision_from_source(source.to_path_buf())?;
    let load_elapsed = load_started.elapsed();
    let descriptor = collision.descriptor();
    let generator = descriptor.generator.as_deref().unwrap_or("unknown");
    let node_count = descriptor.node_count;
    let leaf_data_count = descriptor.leaf_data_count;
    let voxel_resolution = descriptor.voxel_resolution;
    let voxel_to_world =
        gaussian_node_to_world * playcanvas_voxel_to_gaussian_render_local_transform();
    let query = TransformedCollision::new(&collision, voxel_to_world).map_err(|error| {
        myth::errors::Error::General(format!("Gaussian Walk gate transform failed: {error}"))
    })?;
    let mut walk = WalkControls::new(requested_eye, requested_eye + Vec3::NEG_Z);
    let spawn = walk
        .spawn_near_voxel(&query, requested_eye, WALK_GATE_SPAWN_POLICY)
        .map_err(|error| {
            myth::errors::Error::General(format!("Gaussian Walk gate spawn failed: {error}"))
        })?;
    let config = *walk.config();
    let capsule = VerticalCapsule {
        radius: config.capsule.radius + config.skin,
        half_height: config.capsule.half_height,
    };
    if query
        .vertical_capsule_overlap(walk.capsule_center(), capsule)
        .map_err(|error| {
            myth::errors::Error::General(format!("Gaussian Walk gate overlap failed: {error}"))
        })?
        .is_some()
    {
        return Err(myth::errors::Error::General(
            "Gaussian Walk gate spawned a penetrating capsule".into(),
        ));
    }

    let mut path_contacts = 0u64;
    let mut recovered_frames = 0u32;
    let mut stepped_frames = 0u32;
    let mut slid_frames = 0u32;
    let mut jumped_frames = 0u32;
    let mut max_spawn_distance = 0.0_f32;
    let mut navigation_target = None;
    let mut phase_start = walk.eye_position();
    let mut phase_displacements = [0.0_f32; 6];
    let mut stationary_streak = 0usize;
    let mut max_stationary_streak = 0usize;
    let mut escape_checkpoints = Vec::new();
    for step in 0..WALK_GATE_PATH_STEPS {
        let phase = (step / 300) % 6;
        if step % 300 == 0 {
            phase_start = walk.eye_position();
        }
        let movement = match phase {
            0 => Vec2::Y,
            1 => Vec2::new(1.0, 1.0),
            2 => Vec2::X,
            3 => Vec2::NEG_Y,
            4 => Vec2::new(-1.0, 1.0),
            _ => Vec2::NEG_X,
        };
        let turn_phase = step % 240;
        let look_delta_x = if (60..120).contains(&turn_phase) {
            1.5
        } else if (180..240).contains(&turn_phase) {
            -1.5
        } else {
            0.0
        };
        let update = walk
            .advance(
                &query,
                WalkCommand {
                    movement,
                    look_delta: Vec2::new(look_delta_x, 0.0),
                    speed_multiplier: 1.0,
                    vertical_movement: 0.0,
                    jump_requested: matches!(step, 240 | 840 | 1_440),
                },
                config.fixed_dt,
            )
            .map_err(|error| {
                myth::errors::Error::General(format!(
                    "Gaussian Walk long-path step {step} failed: {error}"
                ))
            })?;
        if update.mode == WalkMode::Stuck {
            return Err(myth::errors::Error::General(format!(
                "Gaussian Walk long-path step {step} entered Stuck mode"
            )));
        }
        if query
            .vertical_capsule_overlap(walk.capsule_center(), capsule)
            .map_err(|error| {
                myth::errors::Error::General(format!(
                    "Gaussian Walk long-path overlap check {step} failed: {error}"
                ))
            })?
            .is_some()
        {
            return Err(myth::errors::Error::General(format!(
                "Gaussian Walk long-path step {step} committed a penetrating capsule"
            )));
        }
        path_contacts = path_contacts.saturating_add(u64::from(update.contacts));
        recovered_frames += u32::from(update.events.contains(WalkEvents::RECOVERED));
        stepped_frames += u32::from(update.events.contains(WalkEvents::STEPPED));
        slid_frames += u32::from(update.events.contains(WalkEvents::SLID));
        jumped_frames += u32::from(update.events.contains(WalkEvents::JUMPED));
        max_spawn_distance = max_spawn_distance.max(walk.eye_position().distance(spawn));
        if update.displacement.length_squared() <= 1.0e-8 {
            stationary_streak += 1;
            max_stationary_streak = max_stationary_streak.max(stationary_streak);
            if stationary_streak == 120 {
                escape_checkpoints.push((step, movement, walk.clone()));
            }
        } else {
            stationary_streak = 0;
        }
        if step % 300 == 299 {
            let eye = walk.eye_position();
            phase_displacements[phase] =
                Vec2::new(eye.x - phase_start.x, eye.z - phase_start.z).length();
            escape_checkpoints.push((step, movement, walk.clone()));
        }
        if step == 59 {
            navigation_target = Some(walk.eye_position());
        }
    }

    if max_spawn_distance < 1.0 || jumped_frames == 0 {
        return Err(myth::errors::Error::General(format!(
            "Gaussian Walk long path lacked meaningful motion: max_distance={max_spawn_distance:.3}, jumped_frames={jumped_frames}"
        )));
    }
    if escape_checkpoints.is_empty() {
        return Err(myth::errors::Error::General(
            "Gaussian Walk gate did not capture any escape checkpoints".into(),
        ));
    }
    let mut escape_displacements = Vec::with_capacity(escape_checkpoints.len());
    let mut worst_reverse_escape = f32::INFINITY;
    let mut worst_diagonal_escape = f32::INFINITY;
    let diagonal = std::f32::consts::FRAC_1_SQRT_2;
    for (checkpoint_step, incoming, probe) in escape_checkpoints {
        let reverse = (-incoming).try_normalize().ok_or_else(|| {
            myth::errors::Error::General(format!(
                "Gaussian Walk checkpoint {checkpoint_step} has no incoming direction"
            ))
        })?;
        let commands = [
            reverse,
            Vec2::new(
                reverse.x * diagonal - reverse.y * diagonal,
                reverse.x * diagonal + reverse.y * diagonal,
            ),
            Vec2::new(
                reverse.x * diagonal + reverse.y * diagonal,
                -reverse.x * diagonal + reverse.y * diagonal,
            ),
        ];
        let mut distances = [0.0_f32; 3];
        for (direction_index, (movement, distance)) in
            commands.into_iter().zip(distances.iter_mut()).enumerate()
        {
            let mut candidate = probe.clone();
            let start = candidate.eye_position();
            for escape_step in 0..120 {
                candidate
                    .advance(
                        &query,
                        WalkCommand {
                            movement,
                            ..WalkCommand::default()
                        },
                        config.fixed_dt,
                    )
                    .map_err(|error| {
                        myth::errors::Error::General(format!(
                            "Gaussian Walk checkpoint {checkpoint_step} escape direction {direction_index} step {escape_step} failed: {error}"
                        ))
                    })?;
            }
            let end = candidate.eye_position();
            *distance = Vec2::new(end.x - start.x, end.z - start.z).length();
        }
        let best_diagonal = distances[1].max(distances[2]);
        if distances[0] < 0.5 || best_diagonal < 0.5 {
            return Err(myth::errors::Error::General(format!(
                "Gaussian Walk checkpoint {checkpoint_step} did not retain reverse and diagonal escape: distances={distances:?}"
            )));
        }
        worst_reverse_escape = worst_reverse_escape.min(distances[0]);
        worst_diagonal_escape = worst_diagonal_escape.min(best_diagonal);
        escape_displacements.push((checkpoint_step, distances));
    }
    let navigation_target = navigation_target.ok_or_else(|| {
        myth::errors::Error::General(
            "Gaussian Walk gate did not capture a navigation target".into(),
        )
    })?;
    let navigation_distance =
        Vec2::new(navigation_target.x - spawn.x, navigation_target.z - spawn.z).length();
    if navigation_distance < 0.75 {
        return Err(myth::errors::Error::General(format!(
            "Gaussian Walk navigation target was not meaningfully separated from spawn: {navigation_distance:.3}"
        )));
    }
    let path_reset = walk.reset_to_spawn().ok_or_else(|| {
        myth::errors::Error::General("Gaussian Walk gate did not retain its spawn".into())
    })?;
    if path_reset.distance(spawn) > 1.0e-4 || walk.mode() != WalkMode::Grounded {
        return Err(myth::errors::Error::General(
            "Gaussian Walk long-path reset did not restore its grounded spawn".into(),
        ));
    }

    let mut navigator = WalkTargetNavigator::new();
    navigator
        .navigate_to(navigation_target, 1.0)
        .map_err(|error| {
            myth::errors::Error::General(format!("Gaussian Walk target setup failed: {error}"))
        })?;
    let mut target_terminal = None;
    let mut target_steps = 0usize;
    for step in 0..600 {
        let target_update = navigator
            .update(
                walk.eye_position(),
                walk.view_forward(),
                walk.config(),
                config.fixed_dt,
            )
            .map_err(|error| {
                myth::errors::Error::General(format!(
                    "Gaussian Walk target update {step} failed: {error}"
                ))
            })?;
        walk.advance(&query, target_update.command, config.fixed_dt)
            .map_err(|error| {
                myth::errors::Error::General(format!(
                    "Gaussian Walk target motion {step} failed: {error}"
                ))
            })?;
        if query
            .vertical_capsule_overlap(walk.capsule_center(), capsule)
            .map_err(|error| {
                myth::errors::Error::General(format!(
                    "Gaussian Walk target overlap check {step} failed: {error}"
                ))
            })?
            .is_some()
        {
            return Err(myth::errors::Error::General(format!(
                "Gaussian Walk target step {step} committed a penetrating capsule"
            )));
        }
        target_steps = step + 1;
        if matches!(
            target_update.status,
            WalkTargetStatus::Arrived | WalkTargetStatus::Blocked
        ) {
            target_terminal = Some(target_update.status);
            break;
        }
    }
    let target_terminal = target_terminal.ok_or_else(|| {
        myth::errors::Error::General(
            "Gaussian Walk target navigation did not reach a terminal state in 600 steps".into(),
        )
    })?;
    if target_terminal != WalkTargetStatus::Arrived {
        return Err(myth::errors::Error::General(format!(
            "Gaussian Walk target expected Arrived but ended as {target_terminal:?}"
        )));
    }
    walk.reset_to_spawn().ok_or_else(|| {
        myth::errors::Error::General("Gaussian Walk target gate lost its spawn".into())
    })?;

    let jump = walk
        .advance(
            &query,
            WalkCommand {
                jump_requested: true,
                ..WalkCommand::default()
            },
            config.fixed_dt,
        )
        .map_err(|error| {
            myth::errors::Error::General(format!("Gaussian Walk gate jump failed: {error}"))
        })?;
    if !jump.events.contains(WalkEvents::JUMPED) {
        return Err(myth::errors::Error::General(
            "Gaussian Walk gate did not enter the jump path".into(),
        ));
    }
    let reset = walk.reset_to_spawn().ok_or_else(|| {
        myth::errors::Error::General("Gaussian Walk gate did not retain its spawn".into())
    })?;
    if reset.distance(spawn) > 1.0e-4
        || walk.mode() != WalkMode::Grounded
        || walk.velocity() != Vec3::ZERO
    {
        return Err(myth::errors::Error::General(
            "Gaussian Walk gate reset did not restore the grounded spawn transaction".into(),
        ));
    }

    println!(
        "GAUSSIAN_WALK_GATE version=4 gaussian_source={:?} voxel_source={:?} generator={generator:?} load_ms={:.3} voxel_resolution={voxel_resolution:.6} nodes={node_count} leaf_words={leaf_data_count} requested_eye={requested_eye:?} spawn_eye={spawn:?} path_steps={WALK_GATE_PATH_STEPS} path_contacts={path_contacts} recovered_frames={recovered_frames} stepped_frames={stepped_frames} slid_frames={slid_frames} jumped_frames={jumped_frames} max_spawn_distance={max_spawn_distance:.3} phase_displacements={phase_displacements:?} max_stationary_streak={max_stationary_streak} escape_checkpoints={} worst_reverse_escape={worst_reverse_escape:.3} worst_diagonal_escape={worst_diagonal_escape:.3} escape_displacements={escape_displacements:?} target_distance={navigation_distance:.3} target_steps={target_steps} target_terminal={target_terminal:?} clean=true",
        gaussian_source.display().to_string(),
        source.display().to_string(),
        load_elapsed.as_secs_f64() * 1_000.0,
        escape_displacements.len(),
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn run_headless_probe() -> myth::Result<()> {
    let config = ProbeConfig::from_env()?;
    let fixed_camera_path = requested_probe_camera_path()?;
    let source = requested_gaussian_asset();
    let package_source = requested_gaussian_package();
    if source.is_some() && package_source.is_some() {
        return Err(myth::errors::Error::General(format!(
            "MYTH_GAUSSIAN_ASSET and {PACKAGE_PROBE_ENV} are mutually exclusive"
        )));
    }
    if package_source.is_some() && config.instances != 1 {
        return Err(myth::errors::Error::General(format!(
            "{PACKAGE_PROBE_ENV} requires MYTH_GAUSSIAN_PROBE_INSTANCES=1"
        )));
    }
    let source_label = package_source.as_deref().map_or_else(
        || {
            source.as_deref().map_or_else(
                || "gallery-default".to_owned(),
                |path| path.display().to_string(),
            )
        },
        asset_source_for_log,
    );
    #[cfg(feature = "3dgs-voxel")]
    let walk_gate = match requested_voxel_asset() {
        Some(voxel_source) => {
            if package_source.is_some() {
                return Err(myth::errors::Error::General(format!(
                    "MYTH_GAUSSIAN_VOXEL is not accepted with {PACKAGE_PROBE_ENV}; declare \
                     collision in the Package instead"
                )));
            }
            let gaussian_source = source.clone().ok_or_else(|| {
                myth::errors::Error::General(
                    "MYTH_GAUSSIAN_VOXEL requires an explicit MYTH_GAUSSIAN_ASSET in probe mode"
                        .into(),
                )
            })?;
            if config.instances != 1 {
                return Err(myth::errors::Error::General(
                    "the Walk sidecar gate requires MYTH_GAUSSIAN_PROBE_INSTANCES=1".into(),
                ));
            }
            let walk_seed = requested_walk_seed().ok_or_else(|| {
                myth::errors::Error::General(format!(
                    "{WALK_SEED_ENV} is required when the headless probe loads MYTH_GAUSSIAN_VOXEL"
                ))
            })?;
            Some((voxel_source, gaussian_source, walk_seed))
        }
        None => None,
    };
    let renderer_settings = RendererSettings {
        vsync: false,
        ..Default::default()
    };
    let mut engine = Engine::new(RendererInitConfig::default(), renderer_settings);
    engine.apply_gaussian_runtime_preset(config.runtime.preset);
    let mut renderer_settings = engine.renderer.settings().clone();
    if let Some(strategy) = config.runtime.budget_strategy_override {
        renderer_settings.gaussian_workset.budget_strategy = strategy;
    }
    #[cfg(feature = "rdg_bench_support")]
    {
        renderer_settings
            .gaussian_workset
            .visible_stats_sample_interval = u64::from(config.visible_stats);
    }
    let runtime_trace = ProbeRuntimeTraceConfig {
        preset: config.runtime.preset,
        strategy: renderer_settings.gaussian_workset.budget_strategy,
    };
    let runtime_preset_label = probe_runtime_preset_label(runtime_trace.preset);
    let budget_strategy_label = probe_budget_strategy_label(runtime_trace.strategy);
    engine.renderer.update_settings(renderer_settings);
    pollster::block_on(engine.init_headless(1280, 720, None))?;
    #[cfg(feature = "rdg_bench_support")]
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);

    // Measure the complete request-to-ready path. Starting this clock after
    // scene setup races the background decoder and makes a single process
    // sample depend on how much loading happened during unrelated setup.
    let load_started = Instant::now();
    let (handle, external, package_owner, _io_runtime) =
        if let Some(package_source) = package_source.as_deref() {
            let runtime = tokio::runtime::Runtime::new().map_err(|error| {
                myth::errors::Error::General(format!(
                    "Failed to create Gaussian Package probe runtime: {error}"
                ))
            })?;
            let package = runtime
                .block_on(async {
                    tokio::time::timeout(
                        config.timeout,
                        engine
                            .assets
                            .load_gaussian_package_async(package_source.to_owned()),
                    )
                    .await
                })
                .map_err(|_| {
                    myth::errors::Error::General(format!(
                        "Gaussian Package probe did not bootstrap within {:.1}s",
                        config.timeout.as_secs_f64()
                    ))
                })??;
            (package.visual(), true, Some(package), Some(runtime))
        } else if let Some(path) = source
            .as_deref()
            .filter(|path| is_myth_gaussian_stream_path(path))
        {
            let runtime = tokio::runtime::Runtime::new().map_err(|error| {
                myth::errors::Error::General(format!("Failed to create MGS probe runtime: {error}"))
            })?;
            let handle = runtime
                .block_on(async {
                    tokio::time::timeout(
                        config.timeout,
                        engine
                            .assets
                            .load_myth_gaussian_stream_async(path.to_path_buf()),
                    )
                    .await
                })
                .map_err(|_| {
                    myth::errors::Error::General(format!(
                        "MGS probe did not bootstrap within {:.1}s",
                        config.timeout.as_secs_f64()
                    ))
                })??;
            (handle, true, None, Some(runtime))
        } else if let Some(path) = source.as_deref() {
            (
                load_requested_gaussian_asset(&engine.assets, path),
                true,
                None,
                None,
            )
        } else {
            let npz_path = format!("{ASSET_PATH}3dgs/point_cloud.npz");
            (engine.assets.load_gaussian_npz(npz_path), false, None, None)
        };
    let package_transform = package_owner
        .as_ref()
        .map(|package| package.document().content().resource_to_package());
    let scene = engine.scene_manager.create_active();
    let mut clouds = Vec::with_capacity(config.instances);
    for instance in 0..config.instances {
        let name = format!("gaussian_cloud_{instance}");
        let cloud = scene.add_gaussian_asset(&name, handle);
        if let Some(transform) = package_transform {
            apply_probe_package_transform(scene, cloud, transform);
        } else if !external {
            scene.edit_node(cloud).set_rotation_euler(
                std::f32::consts::FRAC_PI_2,
                0.0,
                std::f32::consts::FRAC_PI_2,
            );
        }
        clouds.push(cloud);
    }
    let camera = scene.add_camera(Camera::new_perspective(45.0, 1280.0 / 720.0, 0.1));
    let initial_position = Vec3::new(0.0, 2.0, 2.5);
    set_probe_camera(scene, camera, initial_position, Vec3::ZERO);
    scene.active_camera = Some(camera);

    while engine.assets.gaussian_assets.get(handle).is_none() {
        engine.update(1.0 / 60.0);
        if let Some(error) = engine.assets.gaussian_assets.get_error(handle) {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe asset load failed: {error}"
            )));
        }
        if load_started.elapsed() >= config.timeout {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe asset did not become ready within {:.1}s",
                config.timeout.as_secs_f64()
            )));
        }
        // A hot poll loop competes with the background decoder and turns
        // harmless foreground bookkeeping changes into false load regressions.
        std::thread::sleep(Duration::from_millis(1));
    }
    // For MGS this is the metadata bootstrap; fully resident formats complete
    // their CPU decode before the same top-level asset becomes available.
    let asset_ready = load_started.elapsed();
    let asset = engine
        .assets
        .gaussian_assets
        .get(handle)
        .expect("Gaussian asset was ready one statement earlier");
    let derived_target = if external {
        let center = asset.center();
        let render_local = asset.source_to_render_local_point(center);
        package_transform.map_or(render_local, |transform| {
            probe_package_affine(transform).transform_point3(render_local)
        })
    } else {
        Vec3::ZERO
    };
    let derived_radius = package_transform.map_or(asset.scene_extent(), |transform| {
        asset.scene_extent() * Vec3::from_array(transform.scale()).max_element()
    });
    let derived_radius = derived_radius.max(0.1);
    drop(asset);
    let (camera_mode, target, radius) = fixed_camera_path.as_ref().map_or_else(
        || ("derived", derived_target, derived_radius),
        |camera| ("fixed", camera.target, camera.radius),
    );
    println!(
        "GAUSSIAN_PROBE_CAMERA version=1 camera_mode={camera_mode} camera_target_x={} camera_target_y={} camera_target_z={} camera_radius={}",
        target.x, target.y, target.z, radius
    );
    let adapter = engine
        .renderer
        .wgpu_ctx()
        .and_then(|context| context.adapter_info())
        .ok_or_else(|| {
            myth::errors::Error::General(
                "Gaussian probe renderer did not expose its WGPU AdapterInfo".into(),
            )
        })?;
    println!(
        "GAUSSIAN_PROBE_ADAPTER {}",
        serde_json::json!({
            "profile": "myth.wgpu-adapter-info.v1",
            "name": adapter.name,
            "vendor": adapter.vendor,
            "device": adapter.device,
            "deviceType": format!("{:?}", adapter.device_type),
            "driver": adapter.driver,
            "driverInfo": adapter.driver_info,
            "backend": format!("{:?}", adapter.backend),
        })
    );
    if config.instances > 1 {
        let center = (config.instances - 1) as f32 * 0.5;
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .expect("Gaussian probe active scene disappeared");
        for (index, &cloud) in clouds.iter().enumerate() {
            let offset = index as f32 - center;
            scene.edit_node(cloud).set_position(
                offset * radius * 0.035,
                0.0,
                (index % 2) as f32 * radius * 0.015,
            );
        }
    }
    #[cfg(feature = "3dgs-sog")]
    let streamed = engine.assets.streamed_sog_snapshot(handle).is_some()
        || engine
            .assets
            .myth_gaussian_stream_snapshot(handle)
            .is_some();
    #[cfg(not(feature = "3dgs-sog"))]
    let streamed = engine
        .assets
        .myth_gaussian_stream_snapshot(handle)
        .is_some();

    let far_position = probe_camera_position(target, radius, 0, config.trace_frames);
    let mut settle_telemetry = ProbeTelemetry::begin_phase(&engine, handle);
    let initial_settle = wait_for_probe_settle(
        &mut engine,
        handle,
        camera,
        far_position,
        target,
        config.timeout,
        config.gpu_sync_frames,
        &mut settle_telemetry,
    )?;
    for frame in 0..config.warmup_frames {
        drive_probe_frame(&mut engine, camera, far_position, target)?;
        if config.gpu_sync_frames != 0 && (frame + 1).is_multiple_of(config.gpu_sync_frames) {
            drain_probe_gpu(&engine)?;
        }
    }
    if config.gpu_sync_frames != 0 && !config.warmup_frames.is_multiple_of(config.gpu_sync_frames) {
        drain_probe_gpu(&engine)?;
    }

    let camera_motion_label = probe_camera_motion_label(config.camera_motion);
    println!(
        "GAUSSIAN_TRACE_LOAD version=3 source={source_label:?} runtime_preset={runtime_preset_label} strategy={budget_strategy_label} camera_motion={camera_motion_label} asset_ready_ms={:.3} initial_settle_ms={:.3} splats={} instances={} scene_extent={derived_radius:.6} camera_mode={camera_mode} camera_target_x={} camera_target_y={} camera_target_z={} camera_radius={} warmup_frames={} trace_frames={} gpu_sync_frames={}",
        asset_ready.as_secs_f64() * 1_000.0,
        initial_settle.as_secs_f64() * 1_000.0,
        engine
            .assets
            .gaussian_assets
            .get(handle)
            .map_or(0, |asset| asset.num_points()),
        config.instances,
        target.x,
        target.y,
        target.z,
        radius,
        config.warmup_frames,
        config.trace_frames,
        config.gpu_sync_frames,
    );

    let cold = run_probe_trace(
        &mut engine,
        handle,
        camera,
        target,
        radius,
        config.trace_frames,
        streamed,
        config.gpu_sync_frames,
        config.camera_motion,
    )?;
    print_probe_trace("cold", &cold, runtime_trace, config.camera_motion);
    #[cfg(feature = "rdg_bench_support")]
    {
        let cold_gpu = run_probe_gpu_trace(
            &mut engine,
            camera,
            target,
            radius,
            config.trace_frames,
            config.camera_motion,
        )?;
        print_probe_gpu_trace("cold", &cold_gpu, runtime_trace, config.camera_motion);
    }

    let near_position =
        probe_camera_position(target, radius, config.trace_frames - 1, config.trace_frames);
    let fine_settle = wait_for_probe_settle(
        &mut engine,
        handle,
        camera,
        near_position,
        target,
        config.timeout,
        config.gpu_sync_frames,
        &mut settle_telemetry,
    )?;
    // Begin the warm pass at exactly the same far-camera sample as the cold
    // pass. Cached chunks/pages remain warm, but the measured path no longer
    // contains an unreported near-to-far teleport in its first frame.
    let warm_start_position = match config.camera_motion {
        ProbeCameraMotion::Orbit => far_position,
        ProbeCameraMotion::FixedNear => near_position,
    };
    let _warm_reset = wait_for_probe_settle(
        &mut engine,
        handle,
        camera,
        warm_start_position,
        target,
        config.timeout,
        config.gpu_sync_frames,
        &mut settle_telemetry,
    )?;
    let warm = run_probe_trace(
        &mut engine,
        handle,
        camera,
        target,
        radius,
        config.trace_frames,
        false,
        config.gpu_sync_frames,
        config.camera_motion,
    )?;
    print_probe_trace("warm", &warm, runtime_trace, config.camera_motion);
    #[cfg(feature = "rdg_bench_support")]
    {
        let warm_gpu = run_probe_gpu_trace(
            &mut engine,
            camera,
            target,
            radius,
            config.trace_frames,
            config.camera_motion,
        )?;
        print_probe_gpu_trace("warm", &warm_gpu, runtime_trace, config.camera_motion);
    }

    drive_probe_frame(&mut engine, camera, near_position, target)?;
    let visible_pixels = engine.readback_pixels()?;
    let colored_pixels = visible_pixels
        .chunks_exact(4)
        .filter(|pixel| pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0)
        .count();
    if colored_pixels == 0 {
        return Err(myth::errors::Error::General(
            "Gaussian probe final readback contained no colored pixels".into(),
        ));
    }
    if let Some(package) = package_owner.as_ref() {
        validate_native_package_runtime(
            &engine,
            handle,
            package,
            &source_label,
            initial_settle,
            fine_settle,
        )?;
    }
    {
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .expect("Gaussian probe active scene disappeared");
        for &cloud in &clouds {
            scene.edit_node(cloud).set_visible(false);
        }
    }
    drive_probe_frame(&mut engine, camera, near_position, target)?;
    let background_pixels = engine.readback_pixels()?;
    let gaussian_changed_pixels = visible_pixels
        .chunks_exact(4)
        .zip(background_pixels.chunks_exact(4))
        .filter(|(visible, background)| visible != background)
        .count();
    if gaussian_changed_pixels == 0 {
        return Err(myth::errors::Error::General(
            "Gaussian probe final readback did not differ from the hidden-cloud background".into(),
        ));
    }
    let settle_budget_fields = format_probe_budget_trace_fields(runtime_trace, &settle_telemetry);
    println!(
        "GAUSSIAN_TRACE_FINAL version=2 camera_motion={camera_motion_label} fine_settle_ms={:.3} colored_pixels={} gaussian_changed_pixels={} total_pixels={} stream_failed_peak={} stream_retries={} gpu_over_budget_frames={} workset_samples={} workset_dropped_splats_peak={} workset_dropped_frames={} {settle_budget_fields}",
        fine_settle.as_secs_f64() * 1_000.0,
        colored_pixels,
        gaussian_changed_pixels,
        visible_pixels.len() / 4,
        settle_telemetry.stream_failed_peak,
        settle_telemetry.stream_retries,
        settle_telemetry.gpu_over_budget_frames,
        settle_telemetry.workset_samples,
        settle_telemetry.workset_dropped_splats_peak,
        settle_telemetry.workset_dropped_frames,
    );

    // Keep collision I/O and spawn work outside every Gaussian load, settle,
    // trace, and readback measurement. By this point the transform system has
    // also resolved the node's final world matrix.
    #[cfg(feature = "3dgs-voxel")]
    if let Some((voxel_source, gaussian_source, walk_seed)) = walk_gate {
        let node_to_world = engine
            .scene_manager
            .active_scene()
            .and_then(|scene| scene.world_transform(clouds[0]))
            .ok_or_else(|| {
                myth::errors::Error::General(
                    "Gaussian Walk gate could not resolve the Gaussian node transform".into(),
                )
            })?;
        run_walk_sidecar_gate(&voxel_source, &gaussian_source, node_to_world, walk_seed)?;
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod probe_tests {
    use super::*;

    #[test]
    fn runtime_config_defaults_to_balanced_without_strategy_override() {
        let config = parse_probe_runtime_config(None, None).unwrap();
        assert_eq!(config, ProbeRuntimeConfig::default());
        assert_eq!(config.preset, GaussianRuntimePreset::Balanced);
        assert_eq!(config.budget_strategy_override, None);
    }

    #[test]
    fn runtime_config_accepts_fill_visible_as_an_explicit_preset_override() {
        let config = parse_probe_runtime_config(Some("balanced"), Some("fill-visible")).unwrap();
        assert_eq!(config.preset, GaussianRuntimePreset::Balanced);
        assert_eq!(
            config.budget_strategy_override,
            Some(GaussianBudgetStrategy::FillVisible)
        );

        let config =
            parse_probe_runtime_config(Some("quality"), Some("preserve-reference-density"))
                .unwrap();
        assert_eq!(config.preset, GaussianRuntimePreset::Quality);
        assert_eq!(
            config.budget_strategy_override,
            Some(GaussianBudgetStrategy::PreserveReferenceDensity)
        );
    }

    #[test]
    fn runtime_config_rejects_noncanonical_values() {
        let preset_error = parse_probe_runtime_config(Some("Balanced"), None).unwrap_err();
        assert!(preset_error.contains(PROBE_RUNTIME_PRESET_ENV));
        let strategy_error = parse_probe_runtime_config(None, Some(" fill-visible")).unwrap_err();
        assert!(strategy_error.contains(PROBE_BUDGET_STRATEGY_ENV));
        assert!(parse_probe_runtime_config(Some(""), None).is_err());
        assert!(parse_probe_runtime_config(None, Some("")).is_err());
    }

    #[test]
    fn camera_motion_is_strict_and_fixed_near_repeats_one_view() {
        assert_eq!(
            parse_probe_camera_motion(None).unwrap(),
            ProbeCameraMotion::Orbit
        );
        assert_eq!(
            parse_probe_camera_motion(Some("fixed-near")).unwrap(),
            ProbeCameraMotion::FixedNear
        );
        assert!(parse_probe_camera_motion(Some("near")).is_err());

        let target = Vec3::new(1.0, 2.0, 3.0);
        let first = probe_trace_camera_position(target, 4.0, 0, 60, ProbeCameraMotion::FixedNear);
        let last = probe_trace_camera_position(target, 4.0, 59, 60, ProbeCameraMotion::FixedNear);
        assert_eq!(first, last);
        assert_ne!(
            probe_trace_camera_position(target, 4.0, 0, 60, ProbeCameraMotion::Orbit),
            probe_trace_camera_position(target, 4.0, 59, 60, ProbeCameraMotion::Orbit),
        );
    }

    #[test]
    fn budget_trace_fields_report_the_complete_work_funnel() {
        let telemetry = ProbeTelemetry {
            workset_samples: 2,
            workset_reference_splats_peak: 100,
            workset_reference_splats_total: 180,
            workset_reference_splats_last: 80,
            workset_candidate_splats_peak: 40,
            workset_candidate_splats_total: 70,
            workset_candidate_splats_last: 30,
            workset_preserve_selected_splats_peak: 16,
            workset_preserve_selected_splats_total: 28,
            workset_preserve_selected_splats_last: 12,
            workset_refilled_splats_peak: 24,
            workset_refilled_splats_total: 42,
            workset_refilled_splats_last: 18,
            workset_selected_splats_peak: 40,
            workset_selected_splats_total: 70,
            workset_selected_splats_last: 30,
            ..Default::default()
        };
        let fields = format_probe_budget_trace_fields(
            ProbeRuntimeTraceConfig {
                preset: GaussianRuntimePreset::Balanced,
                strategy: GaussianBudgetStrategy::FillVisible,
            },
            &telemetry,
        );
        assert_eq!(
            fields,
            "runtime_preset=balanced strategy=fill-visible workset_reference_splats_peak=100 workset_reference_splats_mean=90.000 workset_reference_splats_last=80 workset_candidate_splats_peak=40 workset_candidate_splats_mean=35.000 workset_candidate_splats_last=30 workset_preserve_selected_splats_peak=16 workset_preserve_selected_splats_mean=14.000 workset_preserve_selected_splats_last=12 workset_refilled_splats_peak=24 workset_refilled_splats_mean=21.000 workset_refilled_splats_last=18 workset_selected_splats_peak=40 workset_selected_splats_mean=35.000 workset_selected_splats_last=30"
        );
    }
}

#[cfg(test)]
mod framing_tests {
    use super::*;

    #[test]
    fn initial_placement_uses_the_shared_default_metric_frame() {
        let target = Vec3::new(4.0, -2.0, 7.0);
        let placement = finish_initial_gaussian_camera_placement(
            "resident Gaussian",
            Ok(ShowcaseFrame {
                target,
                presentation_radius: 3.0,
                focus_radius: 4.0,
                root_cover_radius: 8.0,
                reveal_end_radius: 8.5,
            }),
        )
        .unwrap();
        let framing = CameraFraming::default();

        assert_eq!(placement.target, target);
        assert!(placement.home.is_finite());
        assert!(
            (placement.home.distance(target)
                - framing.distance_meters * framing.world_units_per_meter)
                .abs()
                <= 8.0 * f32::EPSILON * framing.distance_meters.max(1.0)
        );
        assert!(placement.near_plane > 0.0);
        assert!(placement.far_plane > placement.near_plane);
    }

    #[test]
    fn framing_error_keeps_transport_context_for_the_safe_camera_fallback() {
        let error = finish_initial_gaussian_camera_placement(
            "MGS",
            Err("adaptive regions contain no splats".to_string()),
        )
        .unwrap_err();

        assert_eq!(
            error,
            "MGS framing failed: adaptive regions contain no splats"
        );
    }
}

impl AppHandler for GaussianSplattingDemo {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let scene = engine.scene_manager.create_active();

        #[cfg(not(target_arch = "wasm32"))]
        let requested_asset = requested_gaussian_asset();

        // Keep the gallery's original NPZ and transform as the default. A
        // runtime path is useful for format and performance validation without
        // adding an egui layer to this example.
        #[cfg(not(target_arch = "wasm32"))]
        let (asset_handle, external_cloud, external_mgs_load_rx) =
            if let Some(path) = requested_asset.as_deref() {
                if is_myth_gaussian_stream_path(path) {
                    (
                        None,
                        None,
                        Some(queue_interactive_mgs_source(
                            engine.assets.clone(),
                            path.to_path_buf(),
                        )),
                    )
                } else {
                    let handle = load_requested_gaussian_asset(&engine.assets, path);
                    (Some(handle), Some(handle), None)
                }
            } else {
                let npz_path = format!("{ASSET_PATH}3dgs/point_cloud.npz");
                (Some(engine.assets.load_gaussian_npz(npz_path)), None, None)
            };
        #[cfg(target_arch = "wasm32")]
        let (asset_handle, external_cloud) = {
            let npz_path = format!("{}3dgs/point_cloud.npz", ASSET_PATH);
            (Some(engine.assets.load_gaussian_npz(npz_path)), None)
        };
        let cloud_node = asset_handle.map(|handle| {
            let cloud_node = scene.add_gaussian_asset("gaussian_cloud", handle);
            if external_cloud.is_none() {
                scene.edit_node(cloud_node).set_rotation_euler(
                    std::f32::consts::FRAC_PI_2,
                    0.0,
                    std::f32::consts::FRAC_PI_2,
                );
            }
            cloud_node
        });
        debug_assert_eq!(cloud_node.is_some(), asset_handle.is_some());

        // Camera — use the first camera from the training data as a starting view
        let camera_pos = Vec3::new(0.0, 2.0, 2.5);
        let target = Vec3::ZERO;

        let cam_node = scene.add_camera(Camera::new_perspective(45.0, 1280.0 / 720.0, 0.1));
        scene
            .edit_node(cam_node)
            .set_position(camera_pos.x, camera_pos.y, camera_pos.z)
            .look_at(target);
        scene.active_camera = Some(cam_node);

        Self {
            controls: OrbitControls::new(camera_pos, target),
            fps_counter: FpsCounter::new(),
            external_cloud,
            external_cloud_framed: false,
            external_load_error_reported: false,
            #[cfg(not(target_arch = "wasm32"))]
            external_mgs_load_rx,
        }
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(completion) = self.external_mgs_load_rx.as_ref().map(Receiver::try_recv) {
            match completion {
                Ok(Ok(handle)) => {
                    self.external_mgs_load_rx = None;
                    if let Some(scene) = engine.scene_manager.active_scene_mut() {
                        scene.add_gaussian_asset("gaussian_cloud", handle);
                        self.external_cloud = Some(handle);
                        self.external_cloud_framed = false;
                        log::info!("Interactive MGS source installed");
                    } else {
                        engine.assets.gaussian_assets.remove(handle);
                        log::error!("Interactive MGS source loaded without an active scene");
                        self.external_load_error_reported = true;
                    }
                }
                Ok(Err(error)) => {
                    self.external_mgs_load_rx = None;
                    log::error!("Gaussian MGS load failed: {error}");
                    self.external_load_error_reported = true;
                }
                Err(TryRecvError::Disconnected) => {
                    self.external_mgs_load_rx = None;
                    log::error!("Gaussian MGS load task ended without a result");
                    self.external_load_error_reported = true;
                }
                Err(TryRecvError::Empty) => {}
            }
        }

        let external_placement = self.external_cloud.and_then(|handle| {
            if self.external_cloud_framed {
                return None;
            }
            let asset = engine.assets.gaussian_assets.get(handle)?;
            derive_initial_gaussian_camera_placement(&engine.assets, handle, &asset)
        });

        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            match external_placement {
                Some(Ok(placement)) => {
                    let applied = scene
                        .edit_main_camera_bundle(|transform, camera| {
                            transform.position = placement.home;
                            transform.look_at(placement.target, Vec3::Y);
                            camera.set_fov(placement.fov_radians);
                            camera.set_near(placement.near_plane);
                            camera.set_far(placement.far_plane);
                        })
                        .is_some();
                    if applied {
                        self.controls = OrbitControls::new(placement.home, placement.target);
                        self.controls.enable_pan = true;
                        self.controls.zoom_speed =
                            showcase_zoom_speed(placement.min_distance, placement.max_distance);
                        self.controls.min_distance = placement.min_distance;
                        self.controls.max_distance = placement.max_distance;
                    } else {
                        log::warn!(
                            "Gaussian camera framing could not find the active camera; keeping the safe initial view"
                        );
                    }
                    self.external_cloud_framed = true;
                }
                Some(Err(error)) => {
                    log::warn!(
                        "Gaussian camera framing failed; keeping the safe initial view: {error}"
                    );
                    self.external_cloud_framed = true;
                }
                None => {}
            }

            let _ = scene.edit_main_camera_bundle(|transform, camera| {
                self.controls
                    .update(transform, &engine.input, camera.fov(), frame.dt);
            });
        }

        if !self.external_load_error_reported
            && let Some(handle) = self.external_cloud
            && let Some(error) = engine.assets.gaussian_assets.get_error(handle)
        {
            log::error!("Gaussian asset load failed: {error}");
            self.external_load_error_reported = true;
        }

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!("3D Gaussian Splatting | FPS: {fps:.2}"));
        }

        // if frame.frame_count == 10 {
        //     if let Some(dump) = engine.renderer.dump_graph_mermaid() {
        //         println!("{}", dump);
        //     }
        // }
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    if gaussian_quality::is_enabled() {
        return gaussian_quality::run();
    }

    #[cfg(not(target_arch = "wasm32"))]
    if load_probe_is_enabled() {
        return run_load_probe();
    }

    #[cfg(not(target_arch = "wasm32"))]
    if probe_is_enabled() {
        return run_headless_probe();
    }

    #[cfg(not(target_arch = "wasm32"))]
    let interactive_runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to create the Gaussian Splatting async runtime");
    #[cfg(not(target_arch = "wasm32"))]
    let _interactive_runtime_guard = interactive_runtime.enter();

    App::new()
        .with_title("Myth Engine — 3D Gaussian Splatting")
        .with_settings(RendererSettings {
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianSplattingDemo>()
}
