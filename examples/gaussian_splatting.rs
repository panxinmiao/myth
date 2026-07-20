//! [gallery]
//! name = "3D Gaussian Splatting"
//! category = "Gaussian Splatting"
//! description = "Loads and renders a 3D Gaussian Splatting asset without UI overhead."
//! order = 500
//! features = ["3dgs-npz"]
//!

#![allow(clippy::doc_link_with_quotes)]

use myth::prelude::*;
use myth_dev_utils::FpsCounter;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

#[cfg(not(target_arch = "wasm32"))]
const PROBE_ENV: &str = "MYTH_GAUSSIAN_PROBE";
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
const DEFAULT_PROBE_WARMUP_FRAMES: usize = 120;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_PROBE_TRACE_FRAMES: usize = 600;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_PROBE_TIMEOUT_SECS: u64 = 120;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_PROBE_GPU_SYNC_FRAMES: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const PROBE_SETTLE_STABLE_FRAMES: usize = 8;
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
    external_cloud: Option<myth::GaussianCloudHandle>,
    external_cloud_framed: bool,
    external_load_error_reported: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn requested_gaussian_asset() -> Option<PathBuf> {
    let path = std::env::var_os("MYTH_GAUSSIAN_ASSET").map(PathBuf::from)?;
    Some(if path.is_dir() {
        path.join("lod-meta.json")
    } else {
        path
    })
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
fn load_requested_gaussian_asset(assets: &AssetServer, path: &Path) -> myth::GaussianCloudHandle {
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();

    if filename.eq_ignore_ascii_case("lod-meta.json") || extension.eq_ignore_ascii_case("sog") {
        #[cfg(feature = "3dgs-sog")]
        {
            return assets.load_gaussian_sog(path.to_path_buf());
        }
        #[cfg(not(feature = "3dgs-sog"))]
        panic!("MYTH_GAUSSIAN_ASSET requires the 3dgs-sog feature for '{filename}'");
    }

    if extension.eq_ignore_ascii_case("npz") {
        return assets.load_gaussian_npz(path.to_path_buf());
    }
    if extension.eq_ignore_ascii_case("ply") {
        return assets.load_gaussian_ply(path.to_path_buf());
    }
    if extension.eq_ignore_ascii_case("spz") {
        #[cfg(feature = "3dgs-spz")]
        {
            return assets.load_gaussian_spz(path.to_path_buf());
        }
        #[cfg(not(feature = "3dgs-spz"))]
        panic!("MYTH_GAUSSIAN_ASSET requires the 3dgs-spz feature for '{filename}'");
    }

    panic!(
        "unsupported MYTH_GAUSSIAN_ASSET '{}'; expected .npz, .ply, .spz, .sog, lod-meta.json, or a Streamed SOG directory",
        path.display()
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct ProbeConfig {
    warmup_frames: usize,
    trace_frames: usize,
    timeout: Duration,
    instances: usize,
    gpu_sync_frames: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl ProbeConfig {
    fn from_env() -> Self {
        Self {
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
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Default)]
struct ProbeStreamTotals {
    retries: u64,
    evictions: u64,
    successful_fetches: u64,
    fetched_encoded_bytes: u64,
    successful_decodes: u64,
    decoded_resident_bytes: u64,
    fetch_wall_time_ns: u64,
    decode_wall_time_ns: u64,
    fetch_failures: u64,
    decode_failures: u64,
    cancelled_requests: u64,
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_stream_totals(engine: &Engine, handle: myth::GaussianCloudHandle) -> ProbeStreamTotals {
    #[cfg(feature = "3dgs-sog")]
    if let Some(snapshot) = engine.assets.gaussian_stream_snapshot(handle) {
        let stats = snapshot.stats();
        return ProbeStreamTotals {
            retries: stats.retries,
            evictions: stats.evictions,
            successful_fetches: stats.successful_fetches,
            fetched_encoded_bytes: stats.fetched_encoded_bytes,
            successful_decodes: stats.successful_decodes,
            decoded_resident_bytes: stats.decoded_resident_bytes,
            fetch_wall_time_ns: stats.fetch_wall_time_ns,
            decode_wall_time_ns: stats.decode_wall_time_ns,
            fetch_failures: stats.fetch_failures,
            decode_failures: stats.decode_failures,
            cancelled_requests: stats.cancelled_requests,
        };
    }

    ProbeStreamTotals::default()
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct ProbeTelemetry {
    stream_baseline: ProbeStreamTotals,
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
    stream_fetch_wall_time_ns: u64,
    stream_decode_wall_time_ns: u64,
    stream_fetch_failures: u64,
    stream_decode_failures: u64,
    stream_cancelled_requests: u64,
    gpu_source_bytes_peak: u64,
    gpu_upload_bytes: u64,
    gpu_deferred_bytes_peak: u64,
    gpu_over_budget_frames: u64,
    #[cfg(feature = "rdg_bench_support")]
    last_gpu_timing_frame: Option<u64>,
    #[cfg(feature = "rdg_bench_support")]
    gpu_frame_ns: Vec<u64>,
    #[cfg(feature = "rdg_bench_support")]
    gpu_gaussian_ns: Vec<u64>,
    #[cfg(feature = "rdg_bench_support")]
    gpu_timing_dropped: u64,
    #[cfg(feature = "rdg_bench_support")]
    gpu_timing_errors: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl ProbeTelemetry {
    fn begin_phase(engine: &Engine, handle: myth::GaussianCloudHandle) -> Self {
        Self {
            stream_baseline: probe_stream_totals(engine, handle),
            #[cfg(feature = "rdg_bench_support")]
            last_gpu_timing_frame: engine
                .renderer
                .latest_rdg_gpu_timings()
                .map(myth::renderer::graph::RdgGpuFrameTimings::renderer_frame),
            ..Self::default()
        }
    }

    fn record(&mut self, engine: &Engine, handle: myth::GaussianCloudHandle) {
        #[cfg(feature = "3dgs-sog")]
        if let Some(snapshot) = engine.assets.gaussian_stream_snapshot(handle) {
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

        #[cfg(feature = "rdg_bench_support")]
        if let Some(timings) = engine.renderer.latest_rdg_gpu_timings()
            && self.last_gpu_timing_frame != Some(timings.renderer_frame())
        {
            self.last_gpu_timing_frame = Some(timings.renderer_frame());
            self.gpu_frame_ns.push(timings.gpu_total_ns() as u64);
            self.gpu_gaussian_ns.push(
                timings
                    .passes()
                    .iter()
                    .filter(|pass| pass.name().starts_with("GS_"))
                    .map(|pass| pass.duration_ns() as u64)
                    .sum(),
            );
            self.gpu_timing_dropped = timings.dropped_samples();
            self.gpu_timing_errors = timings.map_errors();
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
fn probe_is_enabled() -> bool {
    let Ok(value) = std::env::var(PROBE_ENV) else {
        return false;
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "" | "0" | "false" | "no" | "off" => false,
        _ => panic!(
            "{PROBE_ENV} must be a boolean (1/0, true/false, yes/no, or on/off), got {value:?}"
        ),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn set_probe_camera(scene: &mut Scene, camera: NodeHandle, position: Vec3, target: Vec3) {
    scene
        .edit_node(camera)
        .set_position(position.x, position.y, position.z)
        .look_at(target);
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_camera_position(target: Vec3, radius: f32, trace_frame: usize, frames: usize) -> Vec3 {
    let progress = if frames <= 1 {
        1.0
    } else {
        trace_frame as f32 / (frames - 1) as f32
    };
    let smooth = progress * progress * (3.0 - 2.0 * progress);
    let distance = radius * (2.8 + (0.35 - 2.8) * smooth);
    let angle = std::f32::consts::TAU * progress;
    target
        + Vec3::new(
            angle.sin() * distance,
            radius * (0.15 + 0.2 * (angle * 0.5).sin()),
            angle.cos() * distance,
        )
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbeSettleSnapshot {
    stream_cache_revision: Option<u64>,
    stream_requested: u32,
    stream_ready: u32,
    stream_cache_bytes: u64,
    resident_units: u64,
    resident_source_bytes: u64,
    requested_units: u64,
    cache_miss_units: u64,
    uploaded_units: u64,
    deferred_units: u64,
    evicted_units: u64,
    over_budget: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_settle_snapshot(
    engine: &Engine,
    handle: myth::GaussianCloudHandle,
) -> Option<ProbeSettleSnapshot> {
    let mut stream_cache_revision = None;
    let mut stream_requested = 0;
    let mut stream_ready = 0;
    let mut stream_cache_bytes = 0;
    #[cfg(feature = "3dgs-sog")]
    if let Some(snapshot) = engine.assets.gaussian_stream_snapshot(handle) {
        let stats = snapshot.stats();
        if !snapshot.coarse_ready() || stats.queued != 0 || stats.loading != 0 || stats.failed != 0
        {
            return None;
        }
        stream_cache_revision = Some(snapshot.cache_revision());
        stream_requested = stats.requested;
        stream_ready = stats.ready;
        stream_cache_bytes = stats.cache_bytes;
    }

    let residency = engine.renderer.gaussian_residency_stats()?;
    (residency.resident_units() > 0).then_some(ProbeSettleSnapshot {
        stream_cache_revision,
        stream_requested,
        stream_ready,
        stream_cache_bytes,
        resident_units: residency.resident_units(),
        resident_source_bytes: residency.resident_source_bytes(),
        requested_units: residency.requested_units(),
        cache_miss_units: residency.cache_miss_units(),
        uploaded_units: residency.uploaded_units(),
        deferred_units: residency.deferred_units(),
        evicted_units: residency.evicted_units(),
        over_budget: residency.over_budget(),
    })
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
fn wait_for_probe_settle(
    engine: &mut Engine,
    handle: myth::GaussianCloudHandle,
    camera: NodeHandle,
    position: Vec3,
    target: Vec3,
    timeout: Duration,
    gpu_sync_frames: usize,
    telemetry: &mut ProbeTelemetry,
) -> myth::Result<Duration> {
    let started = Instant::now();
    let mut rendered_frames = 0usize;
    let mut last_snapshot = None;
    let mut stable_frames = 0usize;
    loop {
        drive_probe_frame(engine, camera, position, target)?;
        rendered_frames = rendered_frames.saturating_add(1);
        telemetry.record(engine, handle);

        if gpu_sync_frames != 0 && rendered_frames.is_multiple_of(gpu_sync_frames) {
            drop(engine.readback_pixels()?);
        }

        if let Some(error) = engine.assets.gaussian_clouds.get_error(handle) {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe asset load failed: {error}"
            )));
        }
        if engine.assets.gaussian_clouds.get(handle).is_some() {
            if let Some(snapshot) = probe_settle_snapshot(engine, handle) {
                if last_snapshot == Some(snapshot) {
                    stable_frames = stable_frames.saturating_add(1);
                } else {
                    last_snapshot = Some(snapshot);
                    stable_frames = 1;
                }
            } else {
                last_snapshot = None;
                stable_frames = 0;
            }
        }
        if stable_frames >= PROBE_SETTLE_STABLE_FRAMES {
            if gpu_sync_frames != 0 && !rendered_frames.is_multiple_of(gpu_sync_frames) {
                drop(engine.readback_pixels()?);
            }
            return Ok(started.elapsed());
        }
        if started.elapsed() >= timeout {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe did not settle within {:.1}s",
                timeout.as_secs_f64()
            )));
        }
        std::thread::yield_now();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_probe_trace(
    engine: &mut Engine,
    handle: myth::GaussianCloudHandle,
    camera: NodeHandle,
    target: Vec3,
    radius: f32,
    frames: usize,
    paced: bool,
    gpu_sync_frames: usize,
) -> myth::Result<ProbeTraceResult> {
    let mut intervals = Vec::with_capacity(frames);
    let mut telemetry = ProbeTelemetry::begin_phase(engine, handle);
    let trace_started = Instant::now();
    let frame_period = Duration::from_secs_f64(1.0 / 60.0);
    let mut next_frame = trace_started;
    for frame in 0..frames {
        let frame_started = Instant::now();
        let position = probe_camera_position(target, radius, frame, frames);
        drive_probe_frame(engine, camera, position, target)?;

        if let Some(error) = engine.assets.gaussian_clouds.get_error(handle) {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe asset load failed: {error}"
            )));
        }
        if gpu_sync_frames != 0
            && ((frame + 1).is_multiple_of(gpu_sync_frames) || frame + 1 == frames)
        {
            // A synchronous headless readback drains all submitted GPU work.
            // Without a bounded in-flight window an unpaced CPU loop can queue
            // thousands of transient RDG worksets and manufacture an OOM that
            // the normal windowed frame loop never exhibits.
            drop(engine.readback_pixels()?);
            engine.poll_device();
        }
        telemetry.record(engine, handle);
        intervals.push(frame_started.elapsed().as_nanos() as u64);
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

#[cfg(not(target_arch = "wasm32"))]
fn percentile(sorted: &[u64], percentile: f64) -> u64 {
    let index = ((sorted.len().saturating_sub(1)) as f64 * percentile).round() as usize;
    sorted[index]
}

#[cfg(not(target_arch = "wasm32"))]
fn print_probe_trace(name: &str, result: &ProbeTraceResult) {
    let wall_fps = result.frames as f64 / result.wall_elapsed.as_secs_f64();
    let cpu_fps = result.frames as f64 * 1_000_000_000.0 / result.cpu_elapsed_ns as f64;
    println!(
        "GAUSSIAN_TRACE_PHASE version=1 name={name} paced={} gpu_sync_frames={} frames={} wall_elapsed_ms={:.3} wall_fps={wall_fps:.3} cpu_fps={cpu_fps:.3} median_ms={:.3} p95_ms={:.3} p99_ms={:.3} max_ms={:.3} stream_requested_peak={} stream_ready_peak={} stream_failed_peak={} stream_retries={} stream_cache_mib_peak={:.3} stream_evictions={} stream_fetches={} stream_fetched_mib={:.3} stream_decodes={} stream_decoded_mib={:.3} stream_fetch_ms={:.3} stream_decode_ms={:.3} stream_fetch_failures={} stream_decode_failures={} stream_cancelled={} gpu_source_mib_peak={:.3} gpu_upload_mib={:.3} gpu_deferred_mib_peak={:.3} gpu_over_budget_frames={}",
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
        result.telemetry.stream_fetch_wall_time_ns as f64 / 1_000_000.0,
        result.telemetry.stream_decode_wall_time_ns as f64 / 1_000_000.0,
        result.telemetry.stream_fetch_failures,
        result.telemetry.stream_decode_failures,
        result.telemetry.stream_cancelled_requests,
        result.telemetry.gpu_source_bytes_peak as f64 / (1024.0 * 1024.0),
        result.telemetry.gpu_upload_bytes as f64 / (1024.0 * 1024.0),
        result.telemetry.gpu_deferred_bytes_peak as f64 / (1024.0 * 1024.0),
        result.telemetry.gpu_over_budget_frames,
    );

    #[cfg(feature = "rdg_bench_support")]
    if !result.telemetry.gpu_frame_ns.is_empty() {
        let mut frame_ns = result.telemetry.gpu_frame_ns.clone();
        let mut gaussian_ns = result.telemetry.gpu_gaussian_ns.clone();
        frame_ns.sort_unstable();
        gaussian_ns.sort_unstable();
        println!(
            "GAUSSIAN_TRACE_GPU version=1 name={name} samples={} frame_median_ms={:.3} frame_p95_ms={:.3} gaussian_median_ms={:.3} gaussian_p95_ms={:.3} dropped={} errors={}",
            frame_ns.len(),
            percentile(&frame_ns, 0.50) as f64 / 1_000_000.0,
            percentile(&frame_ns, 0.95) as f64 / 1_000_000.0,
            percentile(&gaussian_ns, 0.50) as f64 / 1_000_000.0,
            percentile(&gaussian_ns, 0.95) as f64 / 1_000_000.0,
            result.telemetry.gpu_timing_dropped,
            result.telemetry.gpu_timing_errors,
        );
    }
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
    let config = ProbeConfig::from_env();
    let source = requested_gaussian_asset();
    let source_label = source.as_deref().map_or_else(
        || "gallery-default".to_owned(),
        |path| path.display().to_string(),
    );
    #[cfg(feature = "3dgs-voxel")]
    let walk_gate = match requested_voxel_asset() {
        Some(voxel_source) => {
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
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            vsync: false,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(1280, 720, None))?;
    #[cfg(feature = "rdg_bench_support")]
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(1);

    let (handle, external) = if let Some(path) = source.as_deref() {
        (load_requested_gaussian_asset(&engine.assets, path), true)
    } else {
        let npz_path = format!("{ASSET_PATH}3dgs/point_cloud.npz");
        (engine.assets.load_gaussian_npz(npz_path), false)
    };
    let scene = engine.scene_manager.create_active();
    let mut clouds = Vec::with_capacity(config.instances);
    for instance in 0..config.instances {
        let name = format!("gaussian_cloud_{instance}");
        let cloud = scene.add_gaussian_cloud(&name, handle);
        if !external {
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

    let load_started = Instant::now();
    while engine.assets.gaussian_clouds.get(handle).is_none() {
        engine.update(1.0 / 60.0);
        if let Some(error) = engine.assets.gaussian_clouds.get_error(handle) {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe asset load failed: {error}"
            )));
        }
        if load_started.elapsed() >= config.timeout {
            return Err(myth::errors::Error::General(format!(
                "Gaussian probe asset did not reach coarse-ready within {:.1}s",
                config.timeout.as_secs_f64()
            )));
        }
        std::thread::yield_now();
    }
    let coarse_ready = load_started.elapsed();
    let asset = engine
        .assets
        .gaussian_clouds
        .get(handle)
        .expect("Gaussian asset was ready one statement earlier");
    let target = if external {
        let center = asset.center();
        myth::gaussian_source_to_render_local_point(center)
    } else {
        Vec3::ZERO
    };
    let radius = asset.scene_extent().max(0.1);
    drop(asset);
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
    let streamed = engine.assets.gaussian_stream_snapshot(handle).is_some();
    #[cfg(not(feature = "3dgs-sog"))]
    let streamed = false;

    let far_position = probe_camera_position(target, radius, 0, config.trace_frames);
    let mut settle_telemetry = ProbeTelemetry::default();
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
            drop(engine.readback_pixels()?);
        }
    }
    if config.gpu_sync_frames != 0 && !config.warmup_frames.is_multiple_of(config.gpu_sync_frames) {
        drop(engine.readback_pixels()?);
    }

    println!(
        "GAUSSIAN_TRACE_LOAD version=1 source={source_label:?} coarse_ready_ms={:.3} initial_settle_ms={:.3} splats={} instances={} scene_extent={radius:.6} warmup_frames={} trace_frames={} gpu_sync_frames={}",
        coarse_ready.as_secs_f64() * 1_000.0,
        initial_settle.as_secs_f64() * 1_000.0,
        engine
            .assets
            .gaussian_clouds
            .get(handle)
            .map_or(0, |asset| asset.num_points()),
        config.instances,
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
    )?;
    print_probe_trace("cold", &cold);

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
    let _warm_reset = wait_for_probe_settle(
        &mut engine,
        handle,
        camera,
        far_position,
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
    )?;
    print_probe_trace("warm", &warm);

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
    println!(
        "GAUSSIAN_TRACE_FINAL version=1 fine_settle_ms={:.3} colored_pixels={} gaussian_changed_pixels={} total_pixels={} stream_failed_peak={} stream_retries={} gpu_over_budget_frames={}",
        fine_settle.as_secs_f64() * 1_000.0,
        colored_pixels,
        gaussian_changed_pixels,
        visible_pixels.len() / 4,
        settle_telemetry.stream_failed_peak,
        settle_telemetry.stream_retries,
        settle_telemetry.gpu_over_budget_frames,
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

impl AppHandler for GaussianSplattingDemo {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let scene = engine.scene_manager.create_active();

        #[cfg(not(target_arch = "wasm32"))]
        let requested_asset = requested_gaussian_asset();

        // Keep the gallery's original NPZ and transform as the default. A
        // runtime path is useful for format and performance validation without
        // adding an egui layer to this example.
        #[cfg(not(target_arch = "wasm32"))]
        let (cloud_handle, external_cloud) = if let Some(path) = requested_asset.as_deref() {
            let handle = load_requested_gaussian_asset(&engine.assets, path);
            (handle, Some(handle))
        } else {
            let npz_path = format!("{ASSET_PATH}3dgs/point_cloud.npz");
            (engine.assets.load_gaussian_npz(npz_path), None)
        };
        #[cfg(target_arch = "wasm32")]
        let (cloud_handle, external_cloud) = {
            let npz_path = format!("{}3dgs/point_cloud.npz", ASSET_PATH);
            (engine.assets.load_gaussian_npz(npz_path), None)
        };
        let cloud_node = scene.add_gaussian_cloud("gaussian_cloud", cloud_handle);

        if external_cloud.is_none() {
            scene.edit_node(cloud_node).set_rotation_euler(
                std::f32::consts::FRAC_PI_2,
                0.0,
                std::f32::consts::FRAC_PI_2,
            );
        }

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
        }
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        let external_frame = self.external_cloud.and_then(|handle| {
            (!self.external_cloud_framed)
                .then(|| engine.assets.gaussian_clouds.get(handle))
                .flatten()
                .map(|asset| {
                    let source_center = asset.center();
                    let target = myth::gaussian_source_to_render_local_point(source_center);
                    let radius = asset.scene_extent().max(0.1);
                    let camera_position = target + Vec3::new(0.0, radius * 0.15, radius * 2.8);
                    (camera_position, target)
                })
        });

        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            if let Some((camera_position, target)) = external_frame
                && let Some(camera_node) = scene.active_camera
            {
                scene
                    .edit_node(camera_node)
                    .set_position(camera_position.x, camera_position.y, camera_position.z)
                    .look_at(target);
                self.controls = OrbitControls::new(camera_position, target);
                self.external_cloud_framed = true;
            }

            let _ = scene.edit_main_camera_bundle(|transform, camera| {
                self.controls
                    .update(transform, &engine.input, camera.fov(), frame.dt);
            });
        }

        if !self.external_load_error_reported
            && let Some(handle) = self.external_cloud
            && let Some(error) = engine.assets.gaussian_clouds.get_error(handle)
        {
            log::error!("Gaussian cloud load failed: {error}");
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
    #[cfg(not(target_arch = "wasm32"))]
    if probe_is_enabled() {
        return run_headless_probe();
    }

    App::new()
        .with_title("Myth Engine — 3D Gaussian Splatting")
        .with_settings(RendererSettings {
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianSplattingDemo>()
}
