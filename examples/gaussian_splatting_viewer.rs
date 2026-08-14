//! [gallery]
//! name = "3D Gaussian Splatting Viewer"
//! category = "Gaussian Splatting"
//! description = "Interactive 3DGS viewer with Free Flight and optional voxel collision navigation."
//! order = 520
//! features = ["3dgs-full"]
//!

#![allow(clippy::doc_link_with_quotes)] // Gallery metadata is parsed from this doc block.

use std::any::Any;
#[cfg(target_arch = "wasm32")]
use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};

#[cfg(target_arch = "wasm32")]
use myth::assets::{asset_diagnostic_for_log, asset_source_for_log, validate_http_asset_source};
use myth::prelude::*;
use myth::{
    GAUSSIAN_PACKAGE_VIEW_HANDOFF_FILE_SUFFIX, GaussianAsset, GaussianAssetHandle,
    GaussianPackageAsset, GaussianPackageProjection, GaussianPackageTransform, GaussianPackageView,
    GaussianPackageViewHandoff, SpzLoadOptions, SpzUntaggedSourceFrame, VoxelCollisionHandle,
};
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
#[cfg(target_arch = "wasm32")]
use myth_gaussian::stream::GaussianStreamPageCodec;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::{JsCast, closure::Closure};
use winit::event::WindowEvent;
#[cfg(target_arch = "wasm32")]
use winit::platform::web::WindowExtWebSys;

#[allow(
    dead_code,
    reason = "the Viewer reuses camera framing from the broader Reveal showcase module"
)]
#[path = "support/gaussian_reveal_showcase.rs"]
mod gaussian_reveal_showcase;
#[path = "support/gaussian_streamed_framing.rs"]
mod gaussian_streamed_framing;

use gaussian_reveal_showcase::{
    AuthoredCamera, CameraFraming, CameraFramingMode, CameraPlacement, ShowcaseFrame,
    camera_placement, derive_resident_showcase_frame, showcase_zoom_speed,
};
use gaussian_streamed_framing::{
    derive_myth_stream_showcase_frame, derive_streamed_showcase_frame,
};

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

const DEFAULT_CLOUD_NAME: &str = "point_cloud.npz";
const MGS_LOOSE_FILE_SUFFIX: &str = ".myth-gaussian-stream.json";
const MGS_PACKED_FILE_SUFFIX: &str = ".mgs";
const WALK_PICK_MAX_DISTANCE: f32 = 10_000.0;
const WALK_STREAM_SPAWN_MAX_DROP: f32 = 8.0;
const WALK_CLICK_DRAG_THRESHOLD: f32 = 10.0;
const WALK_FOV: f32 = 90.0_f32.to_radians();
const FRAME_TIMING_WINDOW: usize = 240;
const FRAME_TIMING_MIN_SAMPLES: usize = 30;
const FRAME_TIMING_REFRESH_INTERVAL: usize = 15;
#[cfg(feature = "rdg_bench_support")]
const VIEWER_VISIBLE_STATS_SAMPLE_INTERVAL: u64 = 15;
#[cfg(target_arch = "wasm32")]
const WEB_POINTER_LOCK_FAILURE_GRACE_SECONDS: f32 = 1.0;
const WALK_SPAWN_POLICY: VoxelWalkSpawnPolicy = VoxelWalkSpawnPolicy {
    search_radius: 1.0,
    max_search_samples: 10_000,
};

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
}

fn bytes_to_mib(bytes: u64) -> u64 {
    bytes / (1024 * 1024)
}

fn format_byte_size(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

fn format_splat_count(splats: impl Into<u64>) -> String {
    let splats = splats.into();
    if splats >= 1_000_000 {
        format!("{:.1}M", splats as f64 / 1_000_000.0)
    } else {
        splats.to_string()
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameTimingSummary {
    median_ms: f32,
    p95_ms: f32,
}

struct FrameTimingHistory {
    samples_ms: [f32; FRAME_TIMING_WINDOW],
    len: usize,
    next: usize,
    samples_since_refresh: usize,
    summary: Option<FrameTimingSummary>,
}

impl FrameTimingHistory {
    fn new() -> Self {
        Self {
            samples_ms: [0.0; FRAME_TIMING_WINDOW],
            len: 0,
            next: 0,
            samples_since_refresh: 0,
            summary: None,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
        self.samples_since_refresh = 0;
        self.summary = None;
    }

    fn record(&mut self, seconds: f32) {
        if !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        self.samples_ms[self.next] = seconds * 1_000.0;
        self.next = (self.next + 1) % FRAME_TIMING_WINDOW;
        self.len = self.len.saturating_add(1).min(FRAME_TIMING_WINDOW);
        self.samples_since_refresh = self.samples_since_refresh.saturating_add(1);
        if self.len >= FRAME_TIMING_MIN_SAMPLES
            && (self.summary.is_none()
                || self.samples_since_refresh >= FRAME_TIMING_REFRESH_INTERVAL)
        {
            self.refresh();
        }
    }

    fn refresh(&mut self) {
        let mut sorted = self.samples_ms[..self.len].to_vec();
        sorted.sort_unstable_by(f32::total_cmp);
        self.summary = Some(FrameTimingSummary {
            median_ms: sample_percentile(&sorted, 0.50),
            p95_ms: sample_percentile(&sorted, 0.95),
        });
        self.samples_since_refresh = 0;
    }

    const fn summary(&self) -> Option<FrameTimingSummary> {
        self.summary
    }
}

fn sample_percentile(sorted: &[f32], percentile: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f32 * percentile)
        .round()
        .clamp(0.0, (sorted.len() - 1) as f32) as usize;
    sorted[index]
}

#[derive(Debug, Clone, Copy)]
struct VisibleWorksetSample {
    splats: u64,
    frame_lag: u64,
}

fn matching_visible_sample(
    current: GaussianWorksetStats,
    completed: Option<GaussianWorksetStats>,
) -> Option<VisibleWorksetSample> {
    if let Some(splats) = current.visible_splats() {
        return Some(VisibleWorksetSample {
            splats,
            frame_lag: 0,
        });
    }
    let completed = completed?;
    if completed.scene_id() != current.scene_id()
        || completed.camera_id() != current.camera_id()
        || completed.submitted_frame() > current.submitted_frame()
    {
        return None;
    }
    Some(VisibleWorksetSample {
        splats: completed.visible_splats()?,
        frame_lag: current
            .submitted_frame()
            .saturating_sub(completed.submitted_frame()),
    })
}

fn runtime_preset_description(preset: GaussianRuntimePreset) -> &'static str {
    match preset {
        GaussianRuntimePreset::Performance => {
            "Lower resource pressure and coarser LODs; favors responsiveness over maximum detail."
        }
        GaussianRuntimePreset::Balanced => {
            "Recommended: balances screen-space detail against the device workset and caches."
        }
        GaussianRuntimePreset::Quality => {
            "Larger workset and caches with finer LODs; may reduce FPS substantially."
        }
        _ => "Application-defined Gaussian runtime policy.",
    }
}

fn budget_strategy_label(strategy: myth::renderer::GaussianBudgetStrategy) -> &'static str {
    match strategy {
        myth::renderer::GaussianBudgetStrategy::FillVisible => "Fill visible detail",
        myth::renderer::GaussianBudgetStrategy::PreserveReferenceDensity => {
            "Preserve reference density"
        }
        _ => "Application-defined selection",
    }
}

fn budget_strategy_description(strategy: myth::renderer::GaussianBudgetStrategy) -> &'static str {
    match strategy {
        myth::renderer::GaussianBudgetStrategy::FillVisible => {
            "Reuses capacity released by invisible Regions. This improves visible detail, so raw FPS may not match static formats."
        }
        myth::renderer::GaussianBudgetStrategy::PreserveReferenceDensity => {
            "Leaves invisible reference shares unused. Use this to compare formats at equivalent reference sampling density."
        }
        _ => "The application controls how Region visibility changes workset sampling.",
    }
}

struct GaussianAssetCapabilitySummary {
    label: String,
    detail: &'static str,
}

fn gaussian_asset_capability_summary(
    assets: &AssetServer,
    handle: GaussianAssetHandle,
    display_name: &str,
) -> GaussianAssetCapabilitySummary {
    if let Some(snapshot) = assets.myth_gaussian_stream_snapshot(handle) {
        let manifest = snapshot.manifest();
        let multi_lod = manifest
            .representations()
            .iter()
            .any(|representation| representation.level() > 0);
        return GaussianAssetCapabilitySummary {
            label: format!(
                "MGS · {} Regions · {}",
                manifest.regions().len(),
                if multi_lod {
                    "authored multi-LOD"
                } else {
                    "LOD0 only"
                }
            ),
            detail: "Region-aware CPU selection removes inactive spatial regions before the shared GPU workset.",
        };
    }
    if assets.streamed_sog_snapshot(handle).is_some() {
        return GaussianAssetCapabilitySummary {
            label: "Streamed SOG · chunked distance LOD".to_string(),
            detail: "Chunk visibility and distance LOD are selected before the shared GPU workset.",
        };
    }
    let format = source_filename(display_name)
        .rsplit('.')
        .next()
        .map_or_else(|| "STATIC".to_string(), str::to_ascii_uppercase);
    GaussianAssetCapabilitySummary {
        label: format!("Static {format} · full-source candidates"),
        detail: "The static source is sampled as one reference domain; camera culling happens later on the GPU.",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamingGpuPresentationPhase {
    AwaitingDemand,
    AwaitingFirstDraw,
    Recovering,
    Refining,
    LodSettled,
}

impl StreamingGpuPresentationPhase {
    const fn label(self) -> &'static str {
        match self {
            Self::AwaitingDemand => "waiting for a visible Region demand",
            Self::AwaitingFirstDraw => "GPU first draw pending",
            Self::Recovering => "Recovering",
            Self::Refining => "Refining",
            Self::LodSettled => "LOD settled",
        }
    }

    #[cfg(target_arch = "wasm32")]
    const fn as_str(self) -> &'static str {
        match self {
            Self::AwaitingDemand => "awaiting-demand",
            Self::AwaitingFirstDraw => "awaiting-first-draw",
            Self::Recovering => "recovering",
            Self::Refining => "refining",
            Self::LodSettled => "lod-settled",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StreamingPresentationTelemetry {
    presentation_submitted_frame: Option<u64>,
    demanded_regions: u32,
    cpu_ready_regions: u32,
    gpu_resident_regions: u32,
    draw_submitted_regions: u32,
    submitted_selected_splats: u64,
    first_draw_submitted_frame: Option<u64>,
    phase: StreamingGpuPresentationPhase,
}

impl StreamingPresentationTelemetry {
    const fn recovering(self) -> bool {
        matches!(self.phase, StreamingGpuPresentationPhase::Recovering)
    }

    const fn refining(self) -> bool {
        matches!(self.phase, StreamingGpuPresentationPhase::Refining)
    }

    const fn lod_settled(self) -> bool {
        matches!(self.phase, StreamingGpuPresentationPhase::LodSettled)
    }
}

fn streaming_presentation_telemetry(
    handle: GaussianAssetHandle,
    source_identity: u64,
    kind: myth::GaussianStreamingSourceKind,
    presentation: Option<&myth::GaussianStreamingPresentationStats>,
) -> StreamingPresentationTelemetry {
    let source = presentation.and_then(|presentation| {
        presentation.sources().iter().copied().find(|source| {
            source.kind() == kind
                && source.handle() == handle
                && source.source_identity() == source_identity
        })
    });
    let first_draw_submitted_frame =
        source.and_then(myth::GaussianStreamingSourceStats::first_draw_submitted_frame);
    let recovering = source.is_some_and(|source| {
        let presentation = presentation.expect("matched streaming source lost its snapshot");
        let start = source.region_start() as usize;
        let end = start.saturating_add(source.region_count() as usize);
        presentation
            .regions()
            .get(start..end)
            .is_some_and(|regions| regions.iter().any(|region| region.recovering()))
    });
    let phase = match source {
        None => StreamingGpuPresentationPhase::AwaitingDemand,
        Some(source) if source.demanded_region_instances() == 0 => {
            StreamingGpuPresentationPhase::AwaitingDemand
        }
        Some(_) if recovering => StreamingGpuPresentationPhase::Recovering,
        Some(_) if first_draw_submitted_frame.is_none() => {
            StreamingGpuPresentationPhase::AwaitingFirstDraw
        }
        // Renderer telemetry owns this decision (`active == desired` and the
        // complete active closure was GPU-resident). In particular, an LOD0 or
        // single-level source goes directly from first-draw pending to settled
        // instead of being mislabeled as permanently refining.
        Some(source) if source.lod_settled() => StreamingGpuPresentationPhase::LodSettled,
        Some(_) => StreamingGpuPresentationPhase::Refining,
    };

    StreamingPresentationTelemetry {
        presentation_submitted_frame: source.and_then(|_| {
            presentation.map(myth::GaussianStreamingPresentationStats::submitted_frame)
        }),
        demanded_regions: source.map_or(
            0,
            myth::GaussianStreamingSourceStats::demanded_region_instances,
        ),
        cpu_ready_regions: source.map_or(
            0,
            myth::GaussianStreamingSourceStats::cpu_ready_region_instances,
        ),
        gpu_resident_regions: source.map_or(
            0,
            myth::GaussianStreamingSourceStats::gpu_resident_region_instances,
        ),
        draw_submitted_regions: source.map_or(
            0,
            myth::GaussianStreamingSourceStats::draw_submitted_region_instances,
        ),
        submitted_selected_splats: source.map_or(
            0,
            myth::GaussianStreamingSourceStats::submitted_selected_splats,
        ),
        first_draw_submitted_frame,
        phase,
    }
}

#[derive(Debug, Clone, Copy)]
struct MgsViewerTelemetry {
    live_demands: u32,
    queued_demands: u32,
    in_flight_demands: u32,
    cpu_ready_demands: u32,
    failed_demands: u32,
    presentation: StreamingPresentationTelemetry,
}

impl MgsViewerTelemetry {
    const fn cpu_demand_work(self) -> bool {
        self.queued_demands != 0 || self.in_flight_demands != 0
    }
}

fn mgs_viewer_telemetry(
    handle: GaussianAssetHandle,
    snapshot: &myth::MythGaussianStreamSnapshot,
    presentation: Option<&myth::GaussianStreamingPresentationStats>,
) -> MgsViewerTelemetry {
    let work = snapshot.work_state();
    MgsViewerTelemetry {
        live_demands: work.live_demands(),
        queued_demands: work.queued_demands(),
        in_flight_demands: work.in_flight_demands(),
        cpu_ready_demands: work.cpu_ready_demands(),
        failed_demands: work.failed_demands(),
        presentation: streaming_presentation_telemetry(
            handle,
            snapshot.source_identity(),
            myth::GaussianStreamingSourceKind::MythGaussianStream,
            presentation,
        ),
    }
}

#[cfg(feature = "rdg_bench_support")]
fn enable_viewer_gaussian_diagnostics(engine: &mut Engine) {
    let mut settings = engine.renderer.settings().clone();
    settings.gaussian_workset.visible_stats_sample_interval = VIEWER_VISIBLE_STATS_SAMPLE_INTERVAL;
    engine.renderer.update_settings(settings);
}

fn format_ratio_percent(numerator: u64, denominator: u64) -> String {
    if denominator == 0 {
        return "n/a".to_string();
    }
    format!("{:.1}%", numerator as f64 * 100.0 / denominator as f64)
}

fn render_work_funnel(
    ui: &mut egui::Ui,
    stats: GaussianWorksetStats,
    completed_visible: Option<GaussianWorksetStats>,
    recorder_health: Option<(u64, u64)>,
    budget_strategy: myth::renderer::GaussianBudgetStrategy,
) {
    let visible = matching_visible_sample(stats, completed_visible);
    let reference = stats.reference_splats();
    let candidate = stats.candidate_splats();
    let preserved = stats.preserve_selected_splats();
    let refilled = stats.refilled_splats();
    let selected = stats.selected_splats();
    let capacity = stats.capacity_splats();
    let refilled_visible_capacity = matches!(
        budget_strategy,
        myth::renderer::GaussianBudgetStrategy::FillVisible
    ) && refilled > 0;
    let preserved_reference_holes = matches!(
        budget_strategy,
        myth::renderer::GaussianBudgetStrategy::PreserveReferenceDensity
    ) && selected < candidate;
    let visible_label = visible.map_or_else(
        || "pending".to_string(),
        |sample| {
            let lag = if sample.frame_lag == 0 {
                String::new()
            } else {
                format!(", {}f lag", sample.frame_lag)
            };
            format!("~{} visible{lag}", format_splat_count(sample.splats))
        },
    );

    ui.group(|ui| {
        ui.label(egui::RichText::new("Render work funnel").strong());
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("{} reference", format_splat_count(reference)))
                .on_hover_text("LOD-selected reference domain before MGS Region visibility.");
            ui.label("→");
            ui.label(format!("{} candidates", format_splat_count(candidate)))
                .on_hover_text("CPU candidates after Region visibility.");
            ui.label("→");
            ui.label(format!("{} preserved", format_splat_count(preserved)))
                .on_hover_text(
                    "Reference-domain samples that still land in active Region intervals.",
                );
            ui.label(format!("+ {} refill", format_splat_count(refilled)))
                .on_hover_text("Visibility-aware samples used to refill unused capacity.");
            ui.label("→");
            ui.label(format!("{} selected", format_splat_count(selected)))
                .on_hover_text("Splats admitted to GPU preprocess before point culling.");
            ui.label("→");
            ui.label(visible_label).on_hover_text(
                "Asynchronous post-cull GPU sample; it can trail the current workset.",
            );
        });

        if refilled_visible_capacity {
            ui.colored_label(
                egui::Color32::YELLOW,
                "Fill Visible reused capacity from rejected Regions. The visible sample density is higher, so raw FPS is not an equal-density format comparison.",
            );
        } else if preserved_reference_holes {
            ui.weak(
                "Preserve Reference Density left rejected Region shares unused. This is the fair mode for cross-format throughput comparisons.",
            );
        }

        ui.collapsing("Advanced work diagnostics", |ui| {
            egui::Grid::new("gaussian_work_funnel_diagnostics")
                .num_columns(3)
                .striped(true)
                .show(ui, |ui| {
                    ui.label("Stage");
                    ui.label("Splats");
                    ui.label("Retention");
                    ui.end_row();

                    ui.label("Reference (post-LOD)");
                    ui.label(format_splat_count(reference));
                    ui.label("100%");
                    ui.end_row();

                    ui.label("Candidate (Region-visible)");
                    ui.label(format_splat_count(candidate));
                    ui.label(format_ratio_percent(candidate, reference));
                    ui.end_row();

                    ui.label("Reference-preserved");
                    ui.label(format_splat_count(preserved));
                    ui.label(format_ratio_percent(preserved, reference));
                    ui.end_row();

                    ui.label("Visibility refill");
                    ui.label(format_splat_count(refilled));
                    ui.label(format_ratio_percent(refilled, selected));
                    ui.end_row();

                    ui.label("Selected (pre-cull)");
                    ui.label(format_splat_count(selected));
                    ui.label(format_ratio_percent(selected, capacity));
                    ui.end_row();

                    ui.label("Visible (post-cull)");
                    if let Some(sample) = visible {
                        ui.label(format_splat_count(sample.splats));
                        ui.label(format_ratio_percent(sample.splats, selected));
                    } else {
                        ui.label("unavailable");
                        ui.label("n/a");
                    }
                    ui.end_row();
                });

            ui.label(format!(
                "Configured strategy: {}",
                budget_strategy_label(budget_strategy)
            ));
            ui.weak(budget_strategy_description(budget_strategy));
            ui.label(format!(
                "Capacity / dropped: {} / {}",
                format_splat_count(capacity),
                format_splat_count(stats.dropped_splats()),
            ));
            match recorder_health {
                Some((0, 0)) => {
                    ui.weak("Post-cull recorder: healthy (diagnostic sampling enabled).");
                }
                Some((dropped, errors)) => {
                    ui.colored_label(
                        egui::Color32::YELLOW,
                        format!(
                            "Post-cull recorder: {dropped} dropped samples / {errors} map errors"
                        ),
                    );
                }
                None => {
                    ui.weak(
                        "Post-cull sampling unavailable in this build; enable rdg_bench_support for equal-work diagnostics.",
                    );
                }
            }
        });
    });
}

#[cfg(not(target_arch = "wasm32"))]
const CLOUD_PICKER_LABEL: &str = "Open Gaussian / Package / .mgs / .myth-gaussian-stream.json...";
#[cfg(target_arch = "wasm32")]
const CLOUD_PICKER_LABEL: &str = "Open a local Gaussian asset / Package manifest...";

#[cfg(not(target_arch = "wasm32"))]
const CLOUD_FILTER_EXTENSIONS: &[&str] = &["npz", "ply", "spz", "sog", "mgs", "json"];
#[cfg(target_arch = "wasm32")]
const CLOUD_FILTER_EXTENSIONS: &[&str] = &["npz", "ply", "spz", "sog", "json"];
#[cfg(not(target_arch = "wasm32"))]
const VOXEL_FILTER_EXTENSIONS: &[&str] = &["json", "zip"];
#[cfg(target_arch = "wasm32")]
const VOXEL_FILTER_EXTENSIONS: &[&str] = &["zip"];

#[derive(Debug, Clone)]
enum LoadingState {
    Idle,
    Loading(String),
    Error(String),
}

#[derive(Debug, Clone, Copy)]
enum CloudFormat {
    Npz,
    Ply,
    Spz,
    Sog,
}

impl CloudFormat {
    fn from_name(name: &str) -> Option<Self> {
        let filename = source_filename(name);
        if filename.eq_ignore_ascii_case("lod-meta.json") {
            return Some(Self::Sog);
        }
        match filename
            .rsplit('.')
            .next()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("npz") => Some(Self::Npz),
            Some("ply") => Some(Self::Ply),
            Some("spz") => Some(Self::Spz),
            Some("sog") => Some(Self::Sog),
            _ => None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn from_path(path: &Path) -> Option<Self> {
        path.file_name()
            .and_then(|name| name.to_str())
            .and_then(Self::from_name)
    }

    fn load_from_source(
        self,
        assets: &AssetServer,
        source: String,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    ) -> GaussianAssetHandle {
        match self {
            Self::Npz => assets.load_gaussian_npz(source),
            Self::Ply => assets.load_gaussian_ply(source),
            Self::Spz => {
                log_spz_source_frame(&source, spz_untagged_source_frame);
                assets.load_gaussian_spz_with_options(
                    source,
                    SpzLoadOptions {
                        untagged_source_frame: spz_untagged_source_frame,
                    },
                )
            }
            Self::Sog => assets.load_gaussian_sog(source),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn load_from_bytes(
        self,
        assets: &AssetServer,
        data: Vec<u8>,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    ) -> myth::Result<GaussianAssetHandle> {
        let cloud = match self {
            Self::Npz => myth::load_gaussian_npz(Cursor::new(data))?,
            Self::Ply => myth::load_gaussian_ply(Cursor::new(data))?,
            Self::Spz => myth::load_gaussian_spz_with_options(
                Cursor::new(data),
                SpzLoadOptions {
                    untagged_source_frame: spz_untagged_source_frame,
                },
            )?,
            Self::Sog => myth::load_gaussian_sog(Cursor::new(data))?,
        };
        Ok(assets.gaussian_assets.add(cloud))
    }
}

const fn spz_source_frame_key(frame: SpzUntaggedSourceFrame) -> &'static str {
    match frame {
        SpzUntaggedSourceFrame::OfficialRub => "official-rub",
        SpzUntaggedSourceFrame::SplatTransformRawRdf => "splat-transform-raw-rdf",
    }
}

fn log_spz_source_frame(source: &str, frame: SpzUntaggedSourceFrame) {
    log::info!(
        "Loading SPZ '{}' with explicit untagged source frame '{}'",
        source_filename(source),
        spz_source_frame_key(frame)
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NavigationMode {
    Orbit,
    Walk,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WalkInteractionMode {
    PointAndGo,
    Direct,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SceneClickMode {
    VisualSelection,
    WalkSpawn,
    WalkTarget,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum McsWalkVisualPickAction {
    Spawn,
    Target { speed_multiplier: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct McsWalkVisualPickContext {
    action: McsWalkVisualPickAction,
    gaussian_asset: GaussianAssetHandle,
    collision_epoch: u64,
}

enum ViewerWalkAdvance {
    Ready,
    Held,
    ResidentError(WalkControlsError),
    McsError(MythCollisionWalkError),
}

#[derive(Debug, Clone, Copy)]
enum NavigationAction {
    Toggle,
    PickSpawn,
    ToggleCollision,
    ReturnToCollisionSpawn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CursorCaptureState {
    Released,
    #[cfg(target_arch = "wasm32")]
    LockPending,
    CapturedFresh,
    Captured,
    ReleasePending,
}

impl CursorCaptureState {
    const fn is_captured(self) -> bool {
        matches!(self, Self::CapturedFresh | Self::Captured)
    }

    const fn is_active(self) -> bool {
        !matches!(self, Self::Released)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VoxelRequest {
    id: u64,
    cloud_dependency: Option<u64>,
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy)]
enum WebPointerLockEvent {
    Changed { locked: bool },
    Error,
}

#[cfg(target_arch = "wasm32")]
struct WebPointerLock {
    document: web_sys::Document,
    canvas: web_sys::Element,
    event_rx: Receiver<WebPointerLockEvent>,
    change_listener: Closure<dyn FnMut()>,
    error_listener: Closure<dyn FnMut()>,
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WebStreamKind {
    PlayCanvas,
    Mgs,
}

#[cfg(target_arch = "wasm32")]
impl WebStreamKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::PlayCanvas => "playcanvas",
            Self::Mgs => "mgs",
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
struct WebStreamObservation {
    #[serde(skip)]
    kind: WebStreamKind,
    transport: Option<&'static str>,
    cache_revision: u64,
    requested: u64,
    queued: u64,
    loading: u64,
    ready: u64,
    failed: u64,
    retries: u64,
    cache_bytes: u64,
    evictions: u64,
    decoded_cache_bytes: Option<u64>,
    packed_metadata_bytes: Option<u64>,
    full_response_cache_bytes: Option<u64>,
    full_response_evictions: Option<u64>,
    pending: bool,
    settled: bool,
    cpu_demand_work: bool,
    live_demands: Option<u64>,
    in_flight_demands: Option<u64>,
    cpu_ready_demands: Option<u64>,
    failed_demands: Option<u64>,
    presentation_submitted_frame: Option<u64>,
    demanded_regions: Option<u64>,
    cpu_ready_regions: Option<u64>,
    gpu_resident_regions: Option<u64>,
    draw_submitted_regions: Option<u64>,
    submitted_selected_splats: Option<u64>,
    first_draw_submitted_frame: Option<u64>,
    presentation_phase: Option<&'static str>,
    refining: Option<bool>,
    lod_settled: Option<bool>,
    range_requests: Option<u64>,
    range_fetch_wall_time_ns: Option<u64>,
    range_failures: Option<u64>,
    full_response_fallbacks: Option<u64>,
    resource_fetches: Option<u64>,
    resource_fetch_wall_time_ns: Option<u64>,
    resource_bytes: Option<u64>,
    decoded_resource_bytes: Option<u64>,
    resource_failures: Option<u64>,
    hash_failures: Option<u64>,
    decompression_failures: Option<u64>,
    decode_failures: Option<u64>,
    decoded_pages: Option<u64>,
    page_decode_wall_time_ns: Option<u64>,
    ready_myth_packed_pages: Option<u64>,
    ready_block_position_q16_pages: Option<u64>,
    ready_codebook_q16_pages: Option<u64>,
}

#[cfg(target_arch = "wasm32")]
impl WebStreamObservation {
    fn materially_matches(self, other: Self) -> bool {
        self.kind == other.kind
            && self.transport == other.transport
            && self.cache_revision == other.cache_revision
            && self.requested == other.requested
            && self.queued == other.queued
            && self.loading == other.loading
            && self.ready == other.ready
            && self.failed == other.failed
            && self.retries == other.retries
            && self.cache_bytes == other.cache_bytes
            && self.evictions == other.evictions
            && self.decoded_cache_bytes == other.decoded_cache_bytes
            && self.packed_metadata_bytes == other.packed_metadata_bytes
            && self.full_response_cache_bytes == other.full_response_cache_bytes
            && self.full_response_evictions == other.full_response_evictions
            && self.pending == other.pending
            && self.settled == other.settled
            && self.cpu_demand_work == other.cpu_demand_work
            && self.live_demands == other.live_demands
            && self.in_flight_demands == other.in_flight_demands
            && self.cpu_ready_demands == other.cpu_ready_demands
            && self.failed_demands == other.failed_demands
            && self.demanded_regions == other.demanded_regions
            && self.cpu_ready_regions == other.cpu_ready_regions
            && self.gpu_resident_regions == other.gpu_resident_regions
            && self.draw_submitted_regions == other.draw_submitted_regions
            && self.first_draw_submitted_frame == other.first_draw_submitted_frame
            && self.presentation_phase == other.presentation_phase
            && self.refining == other.refining
            && self.lod_settled == other.lod_settled
            && self.range_requests == other.range_requests
            && self.range_fetch_wall_time_ns == other.range_fetch_wall_time_ns
            && self.range_failures == other.range_failures
            && self.full_response_fallbacks == other.full_response_fallbacks
            && self.resource_fetches == other.resource_fetches
            && self.resource_fetch_wall_time_ns == other.resource_fetch_wall_time_ns
            && self.resource_bytes == other.resource_bytes
            && self.decoded_resource_bytes == other.decoded_resource_bytes
            && self.resource_failures == other.resource_failures
            && self.hash_failures == other.hash_failures
            && self.decompression_failures == other.decompression_failures
            && self.decode_failures == other.decode_failures
            && self.decoded_pages == other.decoded_pages
            && self.page_decode_wall_time_ns == other.page_decode_wall_time_ns
            && self.ready_myth_packed_pages == other.ready_myth_packed_pages
            && self.ready_block_position_q16_pages == other.ready_block_position_q16_pages
            && self.ready_codebook_q16_pages == other.ready_codebook_q16_pages
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy)]
struct WebGpuReadyGate {
    handle: GaussianAssetHandle,
    baseline_submitted_frame: Option<u64>,
    emitted: bool,
}

#[cfg(target_arch = "wasm32")]
impl WebPointerLock {
    fn install(window: &winit::window::Window) -> Result<Self, String> {
        let document = web_sys::window()
            .and_then(|window| window.document())
            .ok_or_else(|| "browser document is unavailable".to_string())?;
        let canvas = window
            .canvas()
            .ok_or_else(|| "winit Web window has no canvas".to_string())?
            .unchecked_into::<web_sys::Element>();
        let (event_tx, event_rx) = channel();

        let change_document = document.clone();
        let change_canvas = canvas.clone();
        let change_tx = event_tx.clone();
        let change_listener = Closure::<dyn FnMut()>::new(move || {
            let locked = change_document
                .pointer_lock_element()
                .is_some_and(|element| element == change_canvas);
            let _ = change_tx.send(WebPointerLockEvent::Changed { locked });
        });
        document
            .add_event_listener_with_callback(
                "pointerlockchange",
                change_listener.as_ref().unchecked_ref(),
            )
            .map_err(|error| format!("failed to observe pointerlockchange: {error:?}"))?;

        let error_listener = Closure::<dyn FnMut()>::new(move || {
            let _ = event_tx.send(WebPointerLockEvent::Error);
        });
        if let Err(error) = document.add_event_listener_with_callback(
            "pointerlockerror",
            error_listener.as_ref().unchecked_ref(),
        ) {
            let _ = document.remove_event_listener_with_callback(
                "pointerlockchange",
                change_listener.as_ref().unchecked_ref(),
            );
            return Err(format!("failed to observe pointerlockerror: {error:?}"));
        }

        Ok(Self {
            document,
            canvas,
            event_rx,
            change_listener,
            error_listener,
        })
    }

    fn is_locked(&self) -> bool {
        self.document
            .pointer_lock_element()
            .is_some_and(|element| element == self.canvas)
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for WebPointerLock {
    fn drop(&mut self) {
        let _ = self.document.remove_event_listener_with_callback(
            "pointerlockchange",
            self.change_listener.as_ref().unchecked_ref(),
        );
        let _ = self.document.remove_event_listener_with_callback(
            "pointerlockerror",
            self.error_listener.as_ref().unchecked_ref(),
        );
    }
}

#[derive(Clone)]
struct PendingCloud {
    request_id: u64,
    name: String,
    handle: GaussianAssetHandle,
}

#[derive(Clone)]
struct PendingVoxel {
    request: VoxelRequest,
    name: String,
    handle: VoxelCollisionHandle,
}

#[derive(Debug, Clone, Copy)]
enum CameraProjectionSnapshot {
    Perspective { vertical_fov_degrees: f32 },
    Orthographic { vertical_half_size: f32 },
}

impl CameraProjectionSnapshot {
    fn from_camera(camera: &Camera) -> Self {
        match camera.projection_type() {
            ProjectionType::Perspective => Self::Perspective {
                vertical_fov_degrees: camera.fov().to_degrees(),
            },
            ProjectionType::Orthographic => Self::Orthographic {
                vertical_half_size: camera.ortho_size(),
            },
        }
    }

    fn apply_to(self, camera: &mut Camera) {
        match self {
            Self::Perspective {
                vertical_fov_degrees,
            } => {
                camera.set_projection_type(ProjectionType::Perspective);
                camera.set_fov_degrees(vertical_fov_degrees);
            }
            Self::Orthographic { vertical_half_size } => {
                camera.set_projection_type(ProjectionType::Orthographic);
                camera.set_ortho_size(vertical_half_size);
            }
        }
    }

    const fn perspective_fov_radians(self) -> Option<f32> {
        match self {
            Self::Perspective {
                vertical_fov_degrees,
            } => Some(vertical_fov_degrees.to_radians()),
            Self::Orthographic { .. } => None,
        }
    }

    const fn supports_orbit_distance_zoom(self) -> bool {
        matches!(self, Self::Perspective { .. })
    }
}

fn apply_walk_projection(camera: &mut Camera) {
    // First-person navigation always relies on a perspective projection. In
    // particular, setting only `fov` leaves a Package-authored orthographic
    // camera orthographic and makes Walk/Free Flight unusable.
    camera.set_projection_type(ProjectionType::Perspective);
    camera.set_fov(WALK_FOV);
}

fn has_orbit_interaction(
    input: &myth::resources::Input,
    orbit_distance_zoom_enabled: bool,
) -> bool {
    use myth::resources::MouseButton;

    let mouse_delta = input.mouse_delta();
    let dragging = mouse_delta.is_finite()
        && mouse_delta.length_squared() > 0.0
        && (input.get_mouse_button(MouseButton::Left)
            || input.get_mouse_button(MouseButton::Right));
    let scroll = input.scroll_delta().y;
    dragging || (orbit_distance_zoom_enabled && scroll.is_finite() && scroll != 0.0)
}

fn update_orbit_camera(
    scene: &mut Scene,
    controls: &mut OrbitControls,
    input: &myth::resources::Input,
    dt: f32,
    preserve_exact_pose_until_input: &mut bool,
) -> bool {
    if *preserve_exact_pose_until_input {
        if !has_orbit_interaction(input, controls.enable_zoom) {
            return false;
        }
        *preserve_exact_pose_until_input = false;
    }

    scene
        .edit_main_camera_bundle(|transform, camera| {
            controls.update(transform, input, camera.fov(), dt);
        })
        .is_some()
}

#[derive(Debug, Clone, Copy)]
struct CameraSnapshot {
    position: Vec3,
    rotation: Quat,
    projection: CameraProjectionSnapshot,
    focus: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewerFramingSource {
    Resident,
    StreamedSog,
    MythGaussianStream,
    BoundsFallback,
}

impl ViewerFramingSource {
    const fn label(self) -> &'static str {
        match self {
            Self::Resident => "robust resident samples",
            Self::StreamedSog => "SSOG leaf metadata",
            Self::MythGaussianStream => "MGS Region metadata",
            Self::BoundsFallback => "bounds fallback",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ViewerAuthoredCamera {
    snapshot: CameraSnapshot,
    placement: AuthoredCamera,
    source_label: &'static str,
}

impl ViewerAuthoredCamera {
    fn from_snapshot(
        snapshot: CameraSnapshot,
        perspective_fallback: f32,
        source_label: &'static str,
    ) -> Self {
        let fov_radians = match snapshot.projection {
            CameraProjectionSnapshot::Perspective {
                vertical_fov_degrees,
            } => vertical_fov_degrees.to_radians(),
            CameraProjectionSnapshot::Orthographic { .. } => perspective_fallback,
        };
        Self {
            snapshot,
            placement: AuthoredCamera {
                home: snapshot.position,
                target: snapshot.focus,
                fov_radians,
            },
            source_label,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum ViewerCameraUiAction {
    #[default]
    None,
    Refit,
    CaptureAuthored,
}

#[derive(Debug, Default, Clone, Copy)]
struct ViewerUiActions {
    runtime_preset_changed: bool,
    camera: ViewerCameraUiAction,
}

fn derive_viewer_showcase_frame(
    assets: &AssetServer,
    handle: GaussianAssetHandle,
    asset: &GaussianAsset,
) -> Result<(ShowcaseFrame, ViewerFramingSource), String> {
    if let Some(snapshot) = assets.myth_gaussian_stream_snapshot(handle) {
        return derive_myth_stream_showcase_frame(asset, snapshot.manifest())
            .map(|frame| (frame, ViewerFramingSource::MythGaussianStream));
    }
    if let Some(snapshot) = assets.streamed_sog_snapshot(handle) {
        return derive_streamed_showcase_frame(asset, snapshot.manifest())
            .map(|frame| (frame, ViewerFramingSource::StreamedSog));
    }
    derive_resident_showcase_frame(asset).map(|frame| (frame, ViewerFramingSource::Resident))
}

fn bounds_fallback_showcase_frame(asset: &GaussianAsset) -> Result<ShowcaseFrame, String> {
    let target = asset.source_to_render_local_point(asset.center());
    let radius = asset.scene_extent().max(0.1);
    if !target.is_finite() || !radius.is_finite() {
        return Err("Gaussian bounds are not finite enough for camera framing".to_string());
    }
    Ok(ShowcaseFrame {
        target,
        presentation_radius: radius,
        focus_radius: radius,
        root_cover_radius: radius,
        reveal_end_radius: radius,
    })
}

fn transform_showcase_frame(
    frame: ShowcaseFrame,
    transform: Affine3A,
) -> Result<ShowcaseFrame, String> {
    let radius_scale = transform
        .matrix3
        .x_axis
        .length()
        .max(transform.matrix3.y_axis.length())
        .max(transform.matrix3.z_axis.length());
    let scale_radius = |radius: f32| radius * radius_scale;
    let transformed = ShowcaseFrame {
        target: transform.transform_point3(frame.target),
        presentation_radius: scale_radius(frame.presentation_radius),
        focus_radius: scale_radius(frame.focus_radius),
        root_cover_radius: scale_radius(frame.root_cover_radius),
        reveal_end_radius: scale_radius(frame.reveal_end_radius),
    };
    if !transformed.target.is_finite()
        || !radius_scale.is_finite()
        || radius_scale <= 0.0
        || !transformed.presentation_radius.is_finite()
        || !transformed.focus_radius.is_finite()
        || !transformed.root_cover_radius.is_finite()
        || !transformed.reveal_end_radius.is_finite()
    {
        return Err("package resourceToPackage transform cannot frame this asset".to_string());
    }
    Ok(transformed)
}

enum ViewerEvent {
    #[cfg(not(target_arch = "wasm32"))]
    CloudPathSelected {
        request_id: u64,
        path: PathBuf,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    },
    #[cfg(target_arch = "wasm32")]
    CloudBytesSelected {
        request_id: u64,
        name: String,
        data: Vec<u8>,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    },
    CloudQueued {
        request_id: u64,
        name: String,
        handle: GaussianAssetHandle,
    },
    CloudLoadError {
        request_id: u64,
        error: String,
    },
    CloudCancelled {
        request_id: u64,
    },
    PackageLoaded {
        request_id: u64,
        name: String,
        package: GaussianPackageAsset,
    },
    PackageLoadError {
        request_id: u64,
        error: String,
    },
    ViewHandoffSaveFinished {
        message: String,
        error: bool,
    },
    #[cfg(not(target_arch = "wasm32"))]
    VoxelPathSelected {
        request: VoxelRequest,
        path: PathBuf,
    },
    #[cfg(target_arch = "wasm32")]
    VoxelBytesSelected {
        request: VoxelRequest,
        name: String,
        data: Vec<u8>,
    },
    #[cfg(target_arch = "wasm32")]
    VoxelQueued {
        request: VoxelRequest,
        name: String,
        handle: VoxelCollisionHandle,
    },
    #[cfg(target_arch = "wasm32")]
    VoxelLoadError {
        request: VoxelRequest,
        error: String,
    },
    VoxelCancelled {
        request: VoxelRequest,
    },
}

struct GaussianSplattingDemo {
    ui_pass: UiPass,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    frame_timings: FrameTimingHistory,
    runtime_preset: GaussianRuntimePreset,
    spz_untagged_source_frame: SpzUntaggedSourceFrame,
    cloud_node: NodeHandle,
    active_cloud: GaussianAssetHandle,
    event_tx: Sender<ViewerEvent>,
    event_rx: Receiver<ViewerEvent>,
    request_serial: u64,
    cloud_request: Option<u64>,
    voxel_request: Option<VoxelRequest>,
    pending_cloud: Option<PendingCloud>,
    current_cloud_name: Option<String>,
    cloud_loading_state: LoadingState,
    pending_voxel: Option<PendingVoxel>,
    voxel_collision: Option<VoxelCollisionHandle>,
    package_collision_to_world: Option<Affine3A>,
    current_voxel_name: Option<String>,
    voxel_loading_state: LoadingState,
    active_package: Option<GaussianPackageAsset>,
    myth_collision_walk: Option<MythCollisionWalkSession>,
    myth_collision_epoch: u64,
    myth_collision_enable_requested: bool,
    myth_collision_spawn_candidate: Option<Vec3>,
    mcs_walk_visual_pick_action: Option<McsWalkVisualPickContext>,
    mcs_walk_visual_pick_result: Option<(McsWalkVisualPickContext, Option<SceneHit>)>,
    mcs_walk_visual_pick_cancel_requested: bool,
    deferred_cloud_releases: Vec<GaussianAssetHandle>,
    deferred_package_releases: Vec<GaussianPackageAsset>,
    package_feedback: Option<String>,
    showcase_frame: Option<ShowcaseFrame>,
    framing_source: Option<ViewerFramingSource>,
    camera_framing: CameraFraming,
    authored_camera: Option<ViewerAuthoredCamera>,
    camera_framing_feedback: Option<String>,
    preserve_exact_orbit_pose_until_input: bool,
    navigation_mode: NavigationMode,
    walk_interaction: WalkInteractionMode,
    walk_controls: Option<WalkControls>,
    walk_target: WalkTargetNavigator,
    walk_click_origin: Option<Vec2>,
    walk_click_motion: f32,
    pick_spawn_active: bool,
    visual_pick_request: Option<VisualPickRequestId>,
    selected_visual_hit: Option<SceneHit>,
    visual_selection_feedback: Option<String>,
    pending_navigation_action: Option<NavigationAction>,
    navigation_invalidated: bool,
    cursor_capture: CursorCaptureState,
    #[cfg(target_arch = "wasm32")]
    web_pointer_lock: WebPointerLock,
    #[cfg(target_arch = "wasm32")]
    web_pointer_lock_failure_since: Option<f32>,
    #[cfg(target_arch = "wasm32")]
    web_content_source: String,
    #[cfg(target_arch = "wasm32")]
    web_voxel_source: Option<String>,
    #[cfg(target_arch = "wasm32")]
    web_stream_handle: Option<GaussianAssetHandle>,
    #[cfg(target_arch = "wasm32")]
    web_stream_observation: Option<WebStreamObservation>,
    #[cfg(target_arch = "wasm32")]
    web_gpu_ready_gate: Option<WebGpuReadyGate>,
    #[cfg(target_arch = "wasm32")]
    web_walk_ready_observation: Option<VoxelCollisionHandle>,
    orbit_projection: CameraProjectionSnapshot,
    orbit_fov: f32,
    walk_ready: bool,
    collision_transform_error: Option<String>,
    walk_feedback: Option<String>,
}

impl AppHandler for GaussianSplattingDemo {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let runtime_preset = GaussianRuntimePreset::Balanced;
        engine.apply_gaussian_runtime_preset(runtime_preset);
        let wgpu_ctx = engine
            .renderer
            .wgpu_ctx()
            .expect("Renderer not initialized");
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("Expected winit window backend");
        let mut ui_pass = UiPass::new(&wgpu_ctx.device, wgpu_ctx.surface_view_format, winit_window);
        let (render_width, render_height) = engine.size();
        ui_pass.resize(
            render_width,
            render_height,
            render_pixels_per_point(engine, window),
        );
        #[cfg(feature = "rdg_bench_support")]
        enable_viewer_gaussian_diagnostics(engine);

        let scene = engine.scene_manager.create_active();
        let default_path = format!("{ASSET_PATH}3dgs/{DEFAULT_CLOUD_NAME}");
        #[cfg(target_arch = "wasm32")]
        let initial_web_launch = web_launch_sources();
        #[cfg(target_arch = "wasm32")]
        let initial_spz_untagged_source_frame = initial_web_launch.as_ref().map_or_else(
            |_| SpzUntaggedSourceFrame::default(),
            |launch| launch.spz_frame,
        );
        #[cfg(target_arch = "wasm32")]
        let initial_web_content = initial_web_launch
            .as_ref()
            .ok()
            .and_then(|launch| launch.content.clone());
        #[cfg(target_arch = "wasm32")]
        let (initial_cloud_source, initial_cloud_name, asset_handle, initial_cloud_pending) =
            if let Some(content) = initial_web_content {
                let name = source_filename(&content).to_string();
                if let Some(format) = CloudFormat::from_name(&content) {
                    let handle = format.load_from_source(
                        &engine.assets,
                        content.clone(),
                        initial_spz_untagged_source_frame,
                    );
                    (content, name, handle, true)
                } else {
                    // Package and MGS bootstrap first resolve an experience or
                    // stream manifest asynchronously. Keep the scene empty
                    // until that explicit source is queued instead of
                    // starting the bundled NPZ as an unrelated fallback.
                    (content, name, GaussianAssetHandle::default(), false)
                }
            } else if initial_web_launch.is_err() {
                (
                    default_path.clone(),
                    DEFAULT_CLOUD_NAME.to_string(),
                    GaussianAssetHandle::default(),
                    false,
                )
            } else {
                let handle = engine.assets.load_gaussian_npz(default_path.clone());
                (
                    default_path.clone(),
                    DEFAULT_CLOUD_NAME.to_string(),
                    handle,
                    true,
                )
            };
        #[cfg(not(target_arch = "wasm32"))]
        let (initial_cloud_name, asset_handle, initial_cloud_pending) = (
            DEFAULT_CLOUD_NAME.to_string(),
            engine.assets.load_gaussian_npz(default_path.clone()),
            true,
        );
        let cloud_node = scene.add_gaussian_asset("gaussian_cloud", asset_handle);

        let camera_pos = Vec3::new(0.0, 2.0, 2.5);
        let target = Vec3::ZERO;
        let cam_node = scene.add_camera(Camera::new_perspective(45.0, 1280.0 / 720.0, 0.1));
        scene
            .edit_node(cam_node)
            .set_position(camera_pos.x, camera_pos.y, camera_pos.z)
            .look_at(target);
        scene.active_camera = Some(cam_node);

        let (event_tx, event_rx) = channel();
        #[cfg(target_arch = "wasm32")]
        let web_pointer_lock = WebPointerLock::install(winit_window)
            .expect("failed to install the browser pointer-lock lifecycle");
        let demo = Self {
            ui_pass,
            controls: OrbitControls::new(camera_pos, target),
            fps_counter: FpsCounter::new(),
            frame_timings: FrameTimingHistory::new(),
            runtime_preset,
            #[cfg(target_arch = "wasm32")]
            spz_untagged_source_frame: initial_spz_untagged_source_frame,
            #[cfg(not(target_arch = "wasm32"))]
            spz_untagged_source_frame: SpzUntaggedSourceFrame::default(),
            cloud_node,
            active_cloud: asset_handle,
            event_tx,
            event_rx,
            request_serial: 0,
            cloud_request: initial_cloud_pending.then_some(0),
            voxel_request: None,
            pending_cloud: initial_cloud_pending.then(|| PendingCloud {
                request_id: 0,
                name: initial_cloud_name.clone(),
                handle: asset_handle,
            }),
            current_cloud_name: None,
            cloud_loading_state: if initial_cloud_pending {
                LoadingState::Loading(initial_cloud_name)
            } else {
                LoadingState::Idle
            },
            pending_voxel: None,
            voxel_collision: None,
            package_collision_to_world: None,
            current_voxel_name: None,
            voxel_loading_state: LoadingState::Idle,
            active_package: None,
            myth_collision_walk: None,
            myth_collision_epoch: 0,
            myth_collision_enable_requested: false,
            myth_collision_spawn_candidate: None,
            mcs_walk_visual_pick_action: None,
            mcs_walk_visual_pick_result: None,
            mcs_walk_visual_pick_cancel_requested: false,
            deferred_cloud_releases: Vec::new(),
            deferred_package_releases: Vec::new(),
            package_feedback: None,
            showcase_frame: None,
            framing_source: None,
            camera_framing: CameraFraming::default(),
            authored_camera: None,
            camera_framing_feedback: None,
            preserve_exact_orbit_pose_until_input: false,
            navigation_mode: NavigationMode::Orbit,
            walk_interaction: WalkInteractionMode::PointAndGo,
            walk_controls: None,
            walk_target: WalkTargetNavigator::new(),
            walk_click_origin: None,
            walk_click_motion: 0.0,
            pick_spawn_active: false,
            visual_pick_request: None,
            selected_visual_hit: None,
            visual_selection_feedback: None,
            pending_navigation_action: None,
            navigation_invalidated: false,
            cursor_capture: CursorCaptureState::Released,
            #[cfg(target_arch = "wasm32")]
            web_pointer_lock,
            #[cfg(target_arch = "wasm32")]
            web_pointer_lock_failure_since: None,
            #[cfg(target_arch = "wasm32")]
            web_content_source: initial_cloud_source,
            #[cfg(target_arch = "wasm32")]
            web_voxel_source: None,
            #[cfg(target_arch = "wasm32")]
            web_stream_handle: None,
            #[cfg(target_arch = "wasm32")]
            web_stream_observation: None,
            #[cfg(target_arch = "wasm32")]
            web_gpu_ready_gate: None,
            #[cfg(target_arch = "wasm32")]
            web_walk_ready_observation: None,
            orbit_projection: CameraProjectionSnapshot::Perspective {
                vertical_fov_degrees: 45.0,
            },
            orbit_fov: 45.0_f32.to_radians(),
            walk_ready: false,
            collision_transform_error: None,
            walk_feedback: None,
        };

        #[cfg(target_arch = "wasm32")]
        let mut demo = demo;
        #[cfg(target_arch = "wasm32")]
        demo.load_web_launch_sources(&engine.assets);

        demo
    }

    fn on_lifecycle_changed(
        &mut self,
        engine: &mut Engine,
        window: &dyn Window,
        event: AppLifecycleEvent,
    ) {
        if event.current == AppLifecycleState::Active {
            return;
        }
        self.ui_pass.cancel_pointer_input();
        self.cancel_visual_selection(engine, true);
        self.walk_target.cancel();
        self.clear_scene_click();
        self.pending_navigation_action = None;
        self.pick_spawn_active = false;
        self.enter_point_and_go();
        self.release_walk_cursor(window);
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("Expected winit window backend");

        if let WindowEvent::Resized(_) = event {
            let (width, height) = engine.size();
            self.ui_pass
                .resize(width, height, render_pixels_per_point(engine, window));
        }
        if matches!(event, WindowEvent::Focused(false)) {
            // A platform may stop scheduling frames immediately after focus
            // leaves, so do not defer Direct release to update().
            self.walk_target.cancel();
            self.enter_point_and_go();
            self.release_walk_cursor(window);
        }

        // Consumed egui events never enter Myth's input adapter, so buttons do
        // not become scene picks, Orbit drags, or Direct-mode capture requests.
        let consumed = self.ui_pass.handle_input(winit_window, event);

        if let WindowEvent::MouseInput {
            state,
            button: winit::event::MouseButton::Right,
            ..
        } = event
        {
            match state {
                winit::event::ElementState::Pressed
                    if !consumed
                        && self.navigation_mode == NavigationMode::Walk
                        && engine.lifecycle_state() == AppLifecycleState::Active
                        && engine.input.is_focused() =>
                {
                    // Browsers require pointer lock to be requested in the
                    // originating user-activation event. Native uses the same
                    // path so Direct consistently means "hold right button".
                    self.begin_direct_hold(window);
                }
                winit::event::ElementState::Released
                    if self.walk_interaction == WalkInteractionMode::Direct
                        || self.cursor_capture.is_active() =>
                {
                    // Handle release even when UI state changed while the
                    // button was held. It belongs to the Direct gesture that
                    // began outside UI and must never turn into a scene click.
                    self.end_direct_hold(window);
                }
                _ => {}
            }
        }

        consumed
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.frame_timings.record(frame.dt);
        #[cfg(target_arch = "wasm32")]
        self.process_web_pointer_lock_events(&mut engine.input, window, frame.time);
        if self.mcs_walk_visual_pick_cancel_requested
            || (self.mcs_walk_visual_pick_action.is_some() && self.myth_collision_walk.is_none())
        {
            let _ = self.cancel_visual_selection(engine, false);
            self.mcs_walk_visual_pick_result = None;
            self.mcs_walk_visual_pick_cancel_requested = false;
        }
        self.poll_visual_selection(engine);
        let gaussian_gpu_stats = (
            engine.renderer.gaussian_residency_stats(),
            engine.renderer.gaussian_workset_stats(),
        );
        let gaussian_presentation_stats = engine.renderer.gaussian_streaming_presentation_stats();
        #[cfg(feature = "rdg_bench_support")]
        let visible_workset_stats = engine.renderer.gaussian_visible_workset_stats();
        #[cfg(not(feature = "rdg_bench_support"))]
        let visible_workset_stats: Option<GaussianWorksetStats> = None;
        #[cfg(feature = "rdg_bench_support")]
        let visible_recorder_health = engine
            .renderer
            .gaussian_visible_workset_diagnostics()
            .map(|diagnostics| (diagnostics.dropped_samples(), diagnostics.map_errors()));
        #[cfg(not(feature = "rdg_bench_support"))]
        let visible_recorder_health: Option<(u64, u64)> = None;
        #[cfg(target_arch = "wasm32")]
        let web_gpu_stats = gaussian_gpu_stats;
        #[cfg(target_arch = "wasm32")]
        let web_adapter_info = engine
            .renderer
            .wgpu_ctx()
            .and_then(|context| context.adapter_info());
        let render_extent = engine.size();
        let click_drag_threshold =
            WALK_CLICK_DRAG_THRESHOLD * render_pixels_per_point(engine, window);

        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };

        let selection_cloud_before_load = self.active_cloud;
        self.process_load_results(scene, &engine.assets);
        let selection_cloud_changed = self.active_cloud != selection_cloud_before_load;
        #[cfg(target_arch = "wasm32")]
        {
            let cloud = scene.gaussian_asset(self.cloud_node);
            self.log_web_stream_state(cloud, &engine.assets, gaussian_presentation_stats.as_ref());
            self.log_web_gpu_state(cloud, web_gpu_stats.0, web_gpu_stats.1, web_adapter_info);
        }
        if self.navigation_invalidated {
            if self.navigation_mode == NavigationMode::Walk {
                self.degrade_to_free_flight(
                    scene,
                    "Collision data changed; continuing in Free Flight without the previous collision spawn.",
                );
            }
            self.navigation_invalidated = false;
        }

        let voxel_asset = self
            .voxel_collision
            .and_then(|handle| engine.assets.voxel_collisions.get(handle));
        let voxel_to_world = self.package_collision_to_world.or_else(|| {
            scene.world_transform(self.cloud_node).map(|node_to_world| {
                node_to_world * playcanvas_voxel_to_gaussian_render_local_transform()
            })
        });
        let walk_query =
            voxel_asset
                .as_deref()
                .zip(voxel_to_world)
                .and_then(
                    |(asset, transform)| match TransformedCollision::new(asset, transform) {
                        Ok(query) => {
                            self.collision_transform_error = None;
                            Some(query)
                        }
                        Err(error) => {
                            self.collision_transform_error = Some(error.to_string());
                            None
                        }
                    },
                );
        self.walk_ready = (walk_query.as_ref().is_some_and(walk_query_is_usable)
            || self.myth_collision_walk.is_some())
            && self.cloud_request.is_none()
            && self.voxel_request.is_none();
        if selection_cloud_changed {
            self.mcs_walk_visual_pick_result = None;
        } else {
            self.apply_mcs_walk_visual_pick_result(scene);
        }
        #[cfg(target_arch = "wasm32")]
        self.log_web_walk_readiness(walk_query.as_ref());

        let pending_navigation_action = self.pending_navigation_action.take();
        let toggle_navigation = engine.input.get_key_down(myth::resources::Key::Tab)
            || matches!(pending_navigation_action, Some(NavigationAction::Toggle));
        let toggle_collision = engine.input.get_key_down(myth::resources::Key::N)
            || matches!(
                pending_navigation_action,
                Some(NavigationAction::ToggleCollision)
            );
        let return_to_collision_spawn = matches!(
            pending_navigation_action,
            Some(NavigationAction::ReturnToCollisionSpawn)
        );
        let reset_walk = engine.input.get_key_down(myth::resources::Key::R);
        let escape_walk = engine.input.get_key_down(myth::resources::Key::Escape);
        let interaction_focus_ready =
            engine.input.is_focused() && !engine.input.focus_lost_this_frame();
        let walk_lost_focus = !interaction_focus_ready;
        let cursor_capture_continuous = match self.cursor_capture {
            CursorCaptureState::CapturedFresh => {
                self.cursor_capture = CursorCaptureState::Captured;
                false
            }
            CursorCaptureState::Captured => true,
            _ => false,
        };

        if matches!(pending_navigation_action, Some(NavigationAction::PickSpawn)) {
            self.exit_walk(scene, &mut engine.input, window);
            self.pick_spawn_active = true;
            self.walk_feedback = Some(
                "Spawn selection: click a walkable collision surface; Escape cancels.".to_string(),
            );
        }

        if escape_walk {
            if self.navigation_mode == NavigationMode::Walk {
                if self.walk_interaction == WalkInteractionMode::Direct
                    || self.cursor_capture.is_active()
                {
                    // Escape is a continuity break rather than the normal
                    // right-button release. Platforms may omit matching input
                    // releases when pointer lock ends.
                    engine.input.release_all_inputs();
                }
                self.walk_target.cancel();
                self.enter_point_and_go();
            } else if self.pick_spawn_active {
                self.pick_spawn_active = false;
                self.cancel_myth_collision_request();
                self.clear_scene_click();
                self.walk_feedback = Some("Walk spawn selection cancelled.".to_string());
            }
        }
        if self.navigation_mode == NavigationMode::Walk && walk_lost_focus {
            self.walk_target.cancel();
            self.enter_point_and_go();
        }

        if toggle_navigation {
            match self.navigation_mode {
                NavigationMode::Orbit => {
                    if self.walk_ready
                        && let Some(query) = walk_query.as_ref()
                    {
                        let origin = scene
                            .active_camera
                            .and_then(|handle| scene.node(handle))
                            .map(|camera| camera.transform.position);
                        if let Some(origin) = origin
                            && let Err(error) = self.enter_walk(scene, query, origin)
                        {
                            match self.enter_free_flight(scene) {
                                Ok(eye) => {
                                    self.walk_feedback = Some(format!(
                                        "No valid collision spawn near the camera ({error}); entered Free Flight at {eye:?}."
                                    ));
                                }
                                Err(free_error) => {
                                    self.walk_feedback = Some(format!(
                                        "First Person could not start: collision spawn failed ({error}) and Free Flight failed ({free_error})."
                                    ));
                                }
                            }
                        }
                    } else if self.walk_ready && self.myth_collision_walk.is_some() {
                        match self.enter_free_flight(scene) {
                            Ok(eye) => {
                                self.request_myth_collision_spawn(eye);
                                self.walk_feedback = Some(format!(
                                    "First Person started at {eye:?}; authenticated MCS coverage is loading a clean collision spawn."
                                ));
                            }
                            Err(error) => {
                                self.walk_feedback =
                                    Some(format!("First Person could not start: {error}."));
                            }
                        }
                    } else {
                        match self.enter_free_flight(scene) {
                            Ok(eye) => {
                                self.walk_feedback = Some(format!(
                                    "Free Flight enabled at {eye:?}; collision is unavailable. Hold right mouse for Direct movement."
                                ));
                            }
                            Err(error) => {
                                self.walk_feedback =
                                    Some(format!("First Person could not start: {error}."));
                            }
                        }
                    }
                }
                NavigationMode::Walk => self.exit_walk(scene, &mut engine.input, window),
            }
        }

        if toggle_collision && self.navigation_mode == NavigationMode::Walk {
            if self.myth_collision_enable_requested {
                self.release_myth_collision_coverage();
                self.cancel_myth_collision_request();
                self.walk_feedback = Some(
                    "Pending MCS collision enable request cancelled; Free Flight remains active."
                        .to_string(),
                );
            } else {
                let constraint = self.walk_controls.as_ref().map(WalkControls::constraint);
                match constraint {
                    Some(FirstPersonConstraint::Collision) => {
                        if let Some(walk) = self.walk_controls.as_mut() {
                            walk.enter_free_flight();
                        }
                        self.release_myth_collision_coverage();
                        self.cancel_myth_collision_request();
                        self.walk_target.cancel();
                        self.walk_feedback = Some(
                            "No-clip enabled. Hold right mouse and use WASD; Space/Q move up/down. Press N to retry collision."
                                .to_string(),
                        );
                    }
                    Some(FirstPersonConstraint::FreeFlight) => {
                        if !self.walk_ready {
                            self.walk_feedback = Some(format!(
                                "Collision remains disabled: {}",
                                self.walk_unavailable_message()
                            ));
                        } else if let (Some(walk), Some(query)) =
                            (self.walk_controls.as_mut(), walk_query.as_ref())
                        {
                            match walk.try_enable_collision(query) {
                                Ok(true) => {
                                    self.walk_feedback = Some(
                                        "Collision enabled at the current position.".to_string(),
                                    );
                                }
                                Ok(false) => {
                                    self.walk_feedback = Some(
                                        "Collision was not enabled because the character capsule overlaps solid space. Continue in No-clip or return to the safe spawn."
                                            .to_string(),
                                    );
                                }
                                Err(error) => {
                                    self.walk_feedback = Some(format!(
                                        "Collision could not be enabled ({error}); Free Flight remains active."
                                    ));
                                }
                            }
                        } else if self.myth_collision_walk.is_some()
                            && let Some(eye) =
                                self.walk_controls.as_ref().map(WalkControls::eye_position)
                        {
                            self.request_myth_collision_spawn(eye);
                            self.walk_feedback = Some(
                                "Loading authenticated MCS coverage for a clean collision spawn."
                                    .to_string(),
                            );
                        }
                    }
                    None => {}
                }
            }
        }

        let mut fatal_mcs_error = None;
        let streamed_spawn = if self.myth_collision_enable_requested
            && self.navigation_mode == NavigationMode::Walk
        {
            match (
                self.myth_collision_walk.as_mut(),
                self.walk_controls.as_mut(),
                self.myth_collision_spawn_candidate,
            ) {
                (Some(session), Some(walk), Some(candidate))
                    if walk.constraint() == FirstPersonConstraint::FreeFlight =>
                {
                    let candidates = [candidate];
                    Some(session.spawn_from_eye_candidates(
                        walk,
                        &candidates,
                        WALK_STREAM_SPAWN_MAX_DROP,
                    ))
                }
                (Some(_), Some(_), _) => {
                    self.cancel_myth_collision_request();
                    None
                }
                _ => {
                    self.cancel_myth_collision_request();
                    None
                }
            }
        } else {
            None
        };
        if let Some(streamed_spawn) = streamed_spawn {
            match streamed_spawn {
                Ok(MythCollisionWalkSpawn::Ready(eye)) => {
                    self.cancel_myth_collision_request();
                    self.walk_target.cancel();
                    self.enter_point_and_go();
                    self.voxel_loading_state = LoadingState::Idle;
                    if let Some(walk) = self.walk_controls.as_ref() {
                        let _ = scene.edit_main_camera_bundle(|transform, _| {
                            walk.apply_camera(transform);
                        });
                    }
                    self.walk_feedback =
                        Some(format!("Authenticated MCS collision enabled at {eye:?}."));
                }
                Ok(MythCollisionWalkSpawn::Held) => {}
                Err(error) => {
                    self.release_myth_collision_coverage();
                    self.cancel_myth_collision_request();
                    match error {
                        MythCollisionWalkError::Walk(error) => {
                            self.walk_feedback = Some(format!(
                                "MCS collision could not establish a clean spawn ({error}); Free Flight remains active."
                            ));
                        }
                        error => fatal_mcs_error = Some(error),
                    }
                }
            }
        }

        if return_to_collision_spawn && self.navigation_mode == NavigationMode::Walk {
            if self.walk_ready {
                let restored = self
                    .walk_controls
                    .as_mut()
                    .and_then(WalkControls::reset_to_collision_spawn);
                if let Some(eye) = restored {
                    self.walk_target.cancel();
                    self.enter_point_and_go();
                    if let Some(walk) = self.walk_controls.as_ref() {
                        let _ = scene.edit_main_camera_bundle(|transform, _| {
                            walk.apply_camera(transform);
                        });
                    }
                    self.walk_feedback = Some(format!(
                        "Returned to the safe spawn at {eye:?}; collision is enabled."
                    ));
                } else {
                    self.walk_feedback =
                        Some("This First Person session has no safe collision spawn.".to_string());
                }
            } else {
                self.walk_feedback =
                    Some("The original safe collision spawn is no longer available.".to_string());
            }
        }

        let scene_click_mode = self.scene_click_mode();
        let accepts_scene_click = interaction_focus_ready
            && !self.cursor_capture.is_active()
            && scene_click_mode != SceneClickMode::Disabled;
        let click_pixel =
            self.collect_scene_click(&engine.input, accepts_scene_click, click_drag_threshold);
        let mut visual_selection_request = None;

        if let Some(pixel) = click_pixel {
            match scene_click_mode {
                SceneClickMode::VisualSelection => {
                    visual_selection_request = Some((pixel, None));
                }
                SceneClickMode::WalkSpawn | SceneClickMode::WalkTarget => {
                    let mut ray = None;
                    let (width, height) = render_extent;
                    let viewport = Vec2::new(width as f32, height as f32);
                    let _ = scene.edit_main_camera_bundle(|_, camera| {
                        ray = camera.screen_ray(pixel, viewport);
                    });
                    let hit = walk_query.as_ref().and_then(|query| {
                        ray.and_then(|ray| {
                            query.raycast_occupied(
                                ray.origin,
                                ray.direction,
                                WALK_PICK_MAX_DISTANCE,
                            )
                        })
                    });

                    if walk_query.is_none() && self.myth_collision_walk.is_some() {
                        let action = if scene_click_mode == SceneClickMode::WalkSpawn {
                            McsWalkVisualPickAction::Spawn
                        } else {
                            self.walk_target.cancel();
                            let config = self
                                .walk_controls
                                .as_ref()
                                .map(WalkControls::config)
                                .copied()
                                .unwrap_or_default();
                            let sprint = engine.input.get_key(myth::resources::Key::ShiftLeft)
                                || engine.input.get_key(myth::resources::Key::ShiftRight);
                            let slow = engine.input.get_key(myth::resources::Key::ControlLeft)
                                || engine.input.get_key(myth::resources::Key::ControlRight);
                            let speed_multiplier = if sprint {
                                config.sprint_multiplier
                            } else if slow {
                                config.slow_multiplier
                            } else {
                                1.0
                            };
                            McsWalkVisualPickAction::Target { speed_multiplier }
                        };
                        visual_selection_request = Some((pixel, Some(action)));
                        self.walk_feedback = Some(
                            "Resolving the rendered Gaussian surface before requesting bounded MCS coverage."
                                .to_string(),
                        );
                    } else if scene_click_mode == SceneClickMode::WalkSpawn {
                        if let (Some(query), Some(hit)) = (walk_query.as_ref(), hit) {
                            let eye_height = WalkControlsConfig::default().eye_height;
                            let origin = hit.position + Vec3::Y * eye_height;
                            match self.enter_walk(scene, query, origin) {
                                Ok(_) => self.pick_spawn_active = false,
                                Err(error) => {
                                    self.walk_feedback = Some(format!(
                                        "The selected surface has no valid capsule placement nearby: {error}"
                                    ));
                                }
                            }
                        } else {
                            self.walk_feedback = Some(
                                "The click missed occupied collision data; choose a visible surface."
                                    .to_string(),
                            );
                        }
                    } else {
                        // A new gesture always replaces the old target, including a miss.
                        self.walk_target.cancel();
                        if let (Some(hit), Some(walk)) = (hit, self.walk_controls.as_ref()) {
                            let config = walk.config();
                            let sprint = engine.input.get_key(myth::resources::Key::ShiftLeft)
                                || engine.input.get_key(myth::resources::Key::ShiftRight);
                            let slow = engine.input.get_key(myth::resources::Key::ControlLeft)
                                || engine.input.get_key(myth::resources::Key::ControlRight);
                            let speed_multiplier = if sprint {
                                config.sprint_multiplier
                            } else if slow {
                                config.slow_multiplier
                            } else {
                                1.0
                            };
                            match self.walk_target.navigate_to(hit.position, speed_multiplier) {
                                Ok(()) => {
                                    self.walk_feedback = Some(format!(
                                        "Walking to selected surface ({speed_multiplier:.2}x)."
                                    ));
                                }
                                Err(error) => {
                                    self.walk_feedback =
                                        Some(format!("Walk target rejected: {error}"));
                                }
                            }
                        } else {
                            self.walk_feedback = Some(
                                "Point-and-Go click missed occupied collision data.".to_string(),
                            );
                        }
                    }
                }
                SceneClickMode::Disabled => {}
            }
        }

        if reset_walk && self.navigation_mode == NavigationMode::Walk {
            self.walk_target.cancel();
            self.enter_point_and_go();
        }

        let mut walk_error = None;
        let mut walk_query_missing = false;
        match self.navigation_mode {
            NavigationMode::Walk => {
                if reset_walk {
                    if let Some(walk) = self.walk_controls.as_mut() {
                        let _ = scene.edit_main_camera_bundle(|transform, _| {
                            if let Some(eye) = walk.reset_to_spawn() {
                                walk.apply_camera(transform);
                                self.walk_feedback = Some(format!(
                                    "First Person reset to {eye:?}; the spawn's saved collision mode was restored."
                                ));
                            }
                        });
                    } else {
                        walk_query_missing = true;
                    }
                } else if let Some(walk) = self.walk_controls.as_mut() {
                    let constraint = walk.constraint();
                    if constraint == FirstPersonConstraint::Collision
                        && walk_query.is_none()
                        && self.myth_collision_walk.is_none()
                    {
                        walk_query_missing = true;
                    } else {
                        let manual_command = WalkCommand::from_input(
                            &engine.input,
                            self.walk_interaction == WalkInteractionMode::Direct
                                && cursor_capture_continuous
                                && self.cursor_capture.is_captured(),
                            walk.config(),
                        );
                        let manual_locomotion_requested = [
                            myth::resources::Key::W,
                            myth::resources::Key::A,
                            myth::resources::Key::S,
                            myth::resources::Key::D,
                            myth::resources::Key::Space,
                            myth::resources::Key::Q,
                        ]
                        .into_iter()
                        .any(|key| engine.input.get_key(key));
                        let point_and_go_transaction = constraint
                            == FirstPersonConstraint::Collision
                            && !manual_locomotion_requested
                            && self.walk_interaction == WalkInteractionMode::PointAndGo;
                        let navigator_before =
                            point_and_go_transaction.then(|| self.walk_target.clone());
                        let feedback_before =
                            point_and_go_transaction.then(|| self.walk_feedback.clone());
                        let command = match constraint {
                            FirstPersonConstraint::FreeFlight => {
                                self.walk_target.cancel();
                                if self.walk_interaction == WalkInteractionMode::Direct {
                                    manual_command
                                } else {
                                    WalkCommand::default()
                                }
                            }
                            FirstPersonConstraint::Collision if manual_locomotion_requested => {
                                self.walk_target.cancel();
                                manual_command
                            }
                            FirstPersonConstraint::Collision => match self.walk_interaction {
                                WalkInteractionMode::Direct => manual_command,
                                WalkInteractionMode::PointAndGo => match self.walk_target.update(
                                    walk.eye_position(),
                                    walk.view_forward(),
                                    walk.config(),
                                    frame.dt,
                                ) {
                                    Ok(update) => {
                                        match update.status {
                                            WalkTargetStatus::Arrived => {
                                                self.walk_feedback =
                                                    Some("Walk target reached.".to_string());
                                            }
                                            WalkTargetStatus::Blocked => {
                                                self.walk_feedback = Some(
                                                "Walk target is blocked; WASD remains available."
                                                    .to_string(),
                                            );
                                            }
                                            WalkTargetStatus::Idle
                                            | WalkTargetStatus::Navigating => {}
                                        }
                                        update.command
                                    }
                                    Err(error) => {
                                        self.walk_target.cancel();
                                        self.walk_feedback =
                                            Some(format!("Walk target cancelled: {error}"));
                                        WalkCommand::default()
                                    }
                                },
                            },
                        };
                        let result = match constraint {
                            FirstPersonConstraint::Collision => {
                                if let Some(query) = walk_query.as_ref() {
                                    match walk.advance_colliding(query, command, frame.dt) {
                                        Ok(_) => ViewerWalkAdvance::Ready,
                                        Err(error) => ViewerWalkAdvance::ResidentError(error),
                                    }
                                } else if let Some(session) = self.myth_collision_walk.as_mut() {
                                    match session.advance(walk, command, frame.dt) {
                                        Ok(MythCollisionWalkAdvance::Ready(_)) => {
                                            ViewerWalkAdvance::Ready
                                        }
                                        Ok(MythCollisionWalkAdvance::Held) => {
                                            ViewerWalkAdvance::Held
                                        }
                                        Err(error) => ViewerWalkAdvance::McsError(error),
                                    }
                                } else {
                                    walk_query_missing = true;
                                    ViewerWalkAdvance::Held
                                }
                            }
                            FirstPersonConstraint::FreeFlight
                                if self.myth_collision_enable_requested =>
                            {
                                ViewerWalkAdvance::Held
                            }
                            FirstPersonConstraint::FreeFlight => {
                                match walk.advance_free_flight(command, frame.dt) {
                                    Ok(_) => ViewerWalkAdvance::Ready,
                                    Err(error) => ViewerWalkAdvance::ResidentError(error),
                                }
                            }
                        };
                        match result {
                            ViewerWalkAdvance::Held => {
                                if let Some(navigator) = navigator_before {
                                    self.walk_target = navigator;
                                }
                                self.walk_feedback = feedback_before.flatten().or_else(|| {
                                    Some(
                                        "Walk held while authenticated MCS coverage catches up."
                                            .to_string(),
                                    )
                                });
                            }
                            ViewerWalkAdvance::Ready => {}
                            ViewerWalkAdvance::ResidentError(error) => walk_error = Some(error),
                            ViewerWalkAdvance::McsError(MythCollisionWalkError::Walk(error)) => {
                                walk_error = Some(error)
                            }
                            ViewerWalkAdvance::McsError(error) => fatal_mcs_error = Some(error),
                        }
                        let _ = scene.edit_main_camera_bundle(|transform, _| {
                            walk.apply_camera(transform);
                        });
                    }
                } else {
                    walk_query_missing = true;
                }
            }
            NavigationMode::Orbit => {
                if !self.pick_spawn_active {
                    update_orbit_camera(
                        scene,
                        &mut self.controls,
                        &engine.input,
                        frame.dt,
                        &mut self.preserve_exact_orbit_pose_until_input,
                    );
                }
            }
        }

        if let Some(error) = walk_error {
            let restored = self
                .walk_controls
                .as_mut()
                .and_then(WalkControls::reset_to_spawn);
            if let Some(eye) = restored {
                self.walk_target.cancel();
                self.enter_point_and_go();
                if let Some(walk) = self.walk_controls.as_ref() {
                    let _ = scene.edit_main_camera_bundle(|transform, _| {
                        walk.apply_camera(transform);
                    });
                }
                self.walk_feedback = Some(format!(
                    "First Person reset to its spawn at {eye:?} after a controller error: {error}"
                ));
            } else {
                walk_query_missing = true;
            }
        }
        if let Some(error) = fatal_mcs_error {
            let message = format!(
                "Authenticated MCS collision failed ({error}); First Person continues in Free Flight. Press N to request fresh bounded coverage."
            );
            // The session has already discarded the failed active/pending
            // coverage. Keep its authenticated Package source so an explicit
            // N press can create a fresh demand; only Remove/source replacement
            // detaches that authority.
            self.cancel_myth_collision_request();
            self.voxel_loading_state = LoadingState::Error(error.to_string());
            self.degrade_to_free_flight(scene, &message);
            walk_query_missing = false;
        }
        if walk_query_missing {
            self.degrade_to_free_flight(
                scene,
                "Collision became unavailable; continuing in Free Flight.",
            );
        }

        let cursor_capture_desired = self.navigation_mode == NavigationMode::Walk
            && self.walk_interaction == WalkInteractionMode::Direct
            && interaction_focus_ready;
        if self.cursor_capture.is_active() && !cursor_capture_desired {
            self.release_walk_cursor(window);
        }

        let camera_snapshot = self.camera_snapshot(scene);
        if selection_cloud_changed {
            self.cancel_visual_selection(engine, false);
        } else if let Some((pixel, action)) = visual_selection_request {
            self.request_visual_selection(engine, pixel, render_extent, action);
        } else if self.mcs_walk_visual_pick_action.is_some() {
            // MCS navigation intentionally keeps the renderer pick alive while
            // collision coverage remains represented by a separate bounded demand.
        } else if self.scene_click_mode() != SceneClickMode::VisualSelection {
            if self.cancel_visual_selection(engine, false) {
                self.visual_selection_feedback = Some(
                    "Pending visual selection cancelled by the active navigation interaction."
                        .to_string(),
                );
            }
        }

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "3D Gaussian Splatting - {} | {} | FPS: {:.2}",
                self.display_name(),
                self.navigation_label(),
                fps
            ));
        }

        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("Expected winit window backend");
        let ui_frame = self.ui_pass.begin_frame(winit_window);
        let (ui_actions, output) = ui_frame.run(|root_ui| {
            let context = root_ui.ctx();
            self.handle_drag_and_drop(context, &engine.assets);
            self.render_ui(
                context,
                &engine.assets,
                engine.renderer.settings(),
                gaussian_gpu_stats.0,
                gaussian_gpu_stats.1,
                gaussian_presentation_stats.as_ref(),
                visible_workset_stats,
                visible_recorder_health,
                camera_snapshot,
            )
        });
        self.ui_pass.end_frame(winit_window, output);
        if ui_actions.camera != ViewerCameraUiAction::None
            && let Some(scene) = engine.scene_manager.active_scene_mut()
        {
            match ui_actions.camera {
                ViewerCameraUiAction::None => {}
                ViewerCameraUiAction::Refit => match self.apply_camera_framing(scene) {
                    Ok(()) => {
                        self.camera_framing_feedback = Some(format!(
                            "Applied {} framing.",
                            self.camera_framing.mode.label()
                        ));
                    }
                    Err(error) => {
                        self.camera_framing_feedback =
                            Some(format!("Camera refit failed: {error}"));
                    }
                },
                ViewerCameraUiAction::CaptureAuthored => {
                    match self.capture_authored_camera(scene) {
                        Ok(()) => {
                            self.camera_framing_feedback =
                                Some("Captured the current camera as Authored.".to_string());
                        }
                        Err(error) => {
                            self.camera_framing_feedback =
                                Some(format!("Camera capture failed: {error}"));
                        }
                    }
                }
            }
        }
        if ui_actions.runtime_preset_changed {
            engine.apply_gaussian_runtime_preset(self.runtime_preset);
            #[cfg(feature = "rdg_bench_support")]
            enable_viewer_gaussian_diagnostics(engine);
        }
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        use myth::renderer::graph::core::{GraphBlackboard, HookStage};

        let Some(composer) = engine.compose_frame() else {
            return;
        };
        self.ui_pass
            .resolve_textures(composer.device(), composer.resource_manager());
        let ui_pass_ref = &mut self.ui_pass;
        composer
            .add_custom_pass(HookStage::AfterPostProcess, move |rdg, bb| {
                let new_surface = rdg.add_pass("UI_Pass", |builder| {
                    let out = builder.mutate_texture(bb.surface_out, "Surface_With_UI");
                    let node = UiPassNode {
                        pass: ui_pass_ref,
                        target_tex: out,
                    };
                    (node, out)
                });
                GraphBlackboard {
                    surface_out: new_surface,
                    ..bb
                }
            })
            .render();
    }
}

impl GaussianSplattingDemo {
    fn display_name(&self) -> &str {
        self.current_cloud_name
            .as_deref()
            .or_else(|| {
                self.pending_cloud
                    .as_ref()
                    .map(|pending| pending.name.as_str())
            })
            .unwrap_or(DEFAULT_CLOUD_NAME)
    }

    fn navigation_label(&self) -> &'static str {
        match self.navigation_mode {
            NavigationMode::Orbit if self.pick_spawn_active => "Orbit / Pick Walk spawn",
            NavigationMode::Orbit => "Orbit",
            NavigationMode::Walk => match (
                self.walk_controls.as_ref().map(WalkControls::constraint),
                self.walk_interaction,
            ) {
                (Some(FirstPersonConstraint::Collision), WalkInteractionMode::PointAndGo) => {
                    "First Person / Collision / Point-and-Go"
                }
                (Some(FirstPersonConstraint::Collision), WalkInteractionMode::Direct) => {
                    "First Person / Collision / Direct"
                }
                (Some(FirstPersonConstraint::FreeFlight), WalkInteractionMode::PointAndGo) => {
                    "First Person / Free Flight / Selection"
                }
                (Some(FirstPersonConstraint::FreeFlight), WalkInteractionMode::Direct) => {
                    "First Person / Free Flight / Direct"
                }
                (None, _) => "First Person",
            },
        }
    }

    fn free_flight_active(&self) -> bool {
        self.walk_controls
            .as_ref()
            .is_some_and(|walk| walk.constraint() == FirstPersonConstraint::FreeFlight)
    }

    fn passive_interaction_label(&self) -> &'static str {
        if self.free_flight_active() {
            "Gaussian visual selection is active."
        } else {
            "Point-and-Go is active."
        }
    }

    fn scene_click_mode(&self) -> SceneClickMode {
        match self.navigation_mode {
            NavigationMode::Orbit if self.pick_spawn_active => SceneClickMode::WalkSpawn,
            NavigationMode::Orbit => SceneClickMode::VisualSelection,
            NavigationMode::Walk
                if self.walk_interaction == WalkInteractionMode::PointAndGo
                    && self.walk_controls.as_ref().is_some_and(|walk| {
                        walk.constraint() == FirstPersonConstraint::Collision
                    }) =>
            {
                SceneClickMode::WalkTarget
            }
            NavigationMode::Walk if self.walk_interaction == WalkInteractionMode::PointAndGo => {
                SceneClickMode::VisualSelection
            }
            NavigationMode::Walk => SceneClickMode::Disabled,
        }
    }

    fn scene_click_mode_label(&self) -> &'static str {
        match self.scene_click_mode() {
            SceneClickMode::VisualSelection => "Selection (rendered Gaussian)",
            SceneClickMode::WalkSpawn if self.voxel_collision.is_some() => {
                "Walk spawn (resident collision)"
            }
            SceneClickMode::WalkTarget if self.voxel_collision.is_some() => {
                "Walk target (resident collision)"
            }
            SceneClickMode::WalkSpawn => "Walk spawn (rendered hint + MCS authority)",
            SceneClickMode::WalkTarget => "Walk target (rendered hint + MCS authority)",
            SceneClickMode::Disabled => "Direct navigation (scene clicks disabled)",
        }
    }

    fn apply_mcs_walk_visual_pick_result(&mut self, scene: &mut Scene) {
        let Some((context, hit)) = self.mcs_walk_visual_pick_result.take() else {
            return;
        };
        if context.gaussian_asset != self.active_cloud
            || context.collision_epoch != self.myth_collision_epoch
        {
            self.walk_feedback = Some(
                "The visual navigation pick became stale after its Gaussian or MCS source changed."
                    .to_string(),
            );
            return;
        }
        let action = context.action;
        let hit = hit.filter(|hit| {
            hit.domain == SceneHitDomain::Gaussian
                && matches!(
                    hit.source,
                    SceneHitSource::Gaussian { asset, .. }
                        if asset == context.gaussian_asset && asset == self.active_cloud
                )
        });
        let Some(hit) = hit else {
            self.walk_feedback = Some(match action {
                McsWalkVisualPickAction::Spawn => {
                    "The rendered surface pick missed; choose a visible MCS Walk spawn surface."
                        .to_string()
                }
                McsWalkVisualPickAction::Target { .. } => {
                    "Point-and-Go pick missed the rendered Gaussian surface.".to_string()
                }
            });
            return;
        };
        if self.myth_collision_walk.is_none() {
            self.walk_feedback = Some(
                "The MCS collision source changed before the visual pick completed.".to_string(),
            );
            return;
        }

        match action {
            McsWalkVisualPickAction::Spawn => {
                if self.navigation_mode == NavigationMode::Orbit
                    && let Err(error) = self.enter_free_flight(scene)
                {
                    self.walk_feedback = Some(format!(
                        "The visual spawn was selected, but First Person could not start: {error}."
                    ));
                    return;
                }
                let candidate =
                    hit.world_position + Vec3::Y * WalkControlsConfig::default().eye_height;
                self.request_myth_collision_spawn(candidate);
                self.pick_spawn_active = false;
                self.walk_feedback = Some(format!(
                    "Rendered surface selected at {:?}; loading bounded MCS coverage for a clean spawn.",
                    hit.world_position
                ));
            }
            McsWalkVisualPickAction::Target { speed_multiplier } => {
                let collision_walk_active = self.navigation_mode == NavigationMode::Walk
                    && self
                        .walk_controls
                        .as_ref()
                        .is_some_and(|walk| walk.constraint() == FirstPersonConstraint::Collision);
                if !collision_walk_active {
                    self.walk_feedback = Some(
                        "The MCS Walk state changed before the Point-and-Go pick completed."
                            .to_string(),
                    );
                    return;
                }
                self.walk_target.cancel();
                match self
                    .walk_target
                    .navigate_to(hit.world_position, speed_multiplier)
                {
                    Ok(()) => {
                        self.walk_feedback = Some(format!(
                            "Walking to rendered surface with authenticated MCS collision ({speed_multiplier:.2}x)."
                        ));
                    }
                    Err(error) => {
                        self.walk_feedback = Some(format!("Walk target rejected: {error}"));
                    }
                }
            }
        }
    }

    fn cancel_myth_collision_request(&mut self) {
        self.myth_collision_enable_requested = false;
        self.myth_collision_spawn_candidate = None;
        self.mcs_walk_visual_pick_result = None;
        if self.mcs_walk_visual_pick_action.is_some() {
            self.mcs_walk_visual_pick_cancel_requested = true;
        }
    }

    fn request_myth_collision_spawn(&mut self, candidate: Vec3) {
        debug_assert!(candidate.is_finite());
        self.myth_collision_spawn_candidate = Some(candidate);
        self.myth_collision_enable_requested = true;
    }

    fn release_myth_collision_coverage(&mut self) {
        if let Some(session) = self.myth_collision_walk.as_mut() {
            session.release_coverage();
        }
    }

    fn detach_myth_collision(&mut self) {
        self.cancel_myth_collision_request();
        self.myth_collision_walk = None;
        self.myth_collision_epoch = self
            .myth_collision_epoch
            .checked_add(1)
            .expect("Viewer MCS collision epoch exhausted");
    }

    fn poll_visual_selection(&mut self, engine: &Engine) {
        let Some(request) = self.visual_pick_request else {
            return;
        };
        match engine.try_resolve_visual_pick(request) {
            Ok(VisualPickStatus::Ready(result)) => {
                self.visual_pick_request = None;
                if let Some(context) = self.mcs_walk_visual_pick_action.take() {
                    self.mcs_walk_visual_pick_result = Some((context, result.hit));
                    self.visual_selection_feedback = Some(format!(
                        "Rendered Gaussian pick resolved for bounded MCS navigation ({:?}).",
                        result.coverage
                    ));
                } else {
                    self.selected_visual_hit = result.hit;
                    self.visual_selection_feedback = Some(match result.hit {
                        Some(_) => format!(
                            "Visual selection ready ({:?}); it is not used as a Walk target.",
                            result.coverage
                        ),
                        None => format!(
                            "Selection missed {:?}; voxel collision was not queried.",
                            result.coverage
                        ),
                    });
                }
            }
            Ok(_) => {}
            Err(error) => {
                self.visual_pick_request = None;
                self.selected_visual_hit = None;
                let mcs_action = self.mcs_walk_visual_pick_action.take();
                self.visual_selection_feedback = Some(if mcs_action.is_some() {
                    format!("Rendered surface pick for MCS navigation did not complete: {error}.")
                } else {
                    format!("Visual selection did not complete: {error}.")
                });
            }
        }
    }

    fn cancel_visual_selection(&mut self, engine: &Engine, clear_result: bool) -> bool {
        let cancelled = if let Some(request) = self.visual_pick_request.take() {
            let _ = engine.cancel_visual_pick(request);
            true
        } else {
            false
        };
        if clear_result {
            self.selected_visual_hit = None;
            self.visual_selection_feedback = None;
        }
        self.mcs_walk_visual_pick_action = None;
        self.mcs_walk_visual_pick_result = None;
        cancelled
    }

    fn request_visual_selection(
        &mut self,
        engine: &Engine,
        pixel: Vec2,
        render_extent: (u32, u32),
        mcs_action: Option<McsWalkVisualPickAction>,
    ) {
        let _ = self.cancel_visual_selection(engine, false);
        self.selected_visual_hit = None;
        let extent = Vec2::new(render_extent.0 as f32, render_extent.1 as f32);
        if !pixel.is_finite()
            || pixel.x < 0.0
            || pixel.y < 0.0
            || pixel.x >= extent.x
            || pixel.y >= extent.y
        {
            self.visual_selection_feedback =
                Some("Selection click fell outside the render target.".to_string());
            return;
        }

        let physical_pixel = pixel.floor().as_uvec2();
        match engine.request_visual_pick(physical_pixel, VisualPickOptions::default()) {
            Ok(request) => {
                self.visual_pick_request = Some(request);
                self.mcs_walk_visual_pick_action =
                    mcs_action.map(|action| McsWalkVisualPickContext {
                        action,
                        gaussian_asset: self.active_cloud,
                        collision_epoch: self.myth_collision_epoch,
                    });
                self.mcs_walk_visual_pick_cancel_requested = false;
                self.visual_selection_feedback = None;
            }
            Err(error) => {
                self.visual_selection_feedback =
                    Some(format!("Unable to start visual selection: {error}."));
            }
        }
    }

    fn next_request_id(&mut self) -> u64 {
        self.request_serial = self
            .request_serial
            .checked_add(1)
            .expect("viewer asset request id overflowed");
        self.request_serial
    }

    #[cfg(target_arch = "wasm32")]
    fn load_web_launch_sources(&mut self, assets: &AssetServer) {
        let launch = match web_launch_sources() {
            Ok(launch) => launch,
            Err(error) => {
                log::error!(
                    "GAUSSIAN_WEB_VIEWER {}",
                    serde_json::json!({ "version": 1, "event": "launch_error", "error": error })
                );
                self.cloud_loading_state = LoadingState::Error(error);
                return;
            }
        };
        self.spz_untagged_source_frame = launch.spz_frame;

        if let Some(content) = launch.content {
            let already_queued = content == self.web_content_source && self.pending_cloud.is_some();
            if !already_queued {
                self.web_content_source.clone_from(&content);
                let name = source_filename(&content).to_string();
                let request_id = self.start_cloud_request(assets, name.clone());
                if is_package_name(&content) {
                    queue_package_source(
                        content,
                        name,
                        assets.clone(),
                        self.event_tx.clone(),
                        request_id,
                    );
                } else if is_mgs_name(&content) {
                    queue_mgs_source(
                        content,
                        name,
                        assets.clone(),
                        self.event_tx.clone(),
                        request_id,
                    );
                } else if let Some(format) = CloudFormat::from_name(&content) {
                    let handle =
                        format.load_from_source(assets, content, self.spz_untagged_source_frame);
                    self.begin_loading_cloud(assets, request_id, name, handle);
                } else {
                    let error = "content must end in .npz, .ply, .spz, .sog, lod-meta.json, .myth-gaussian.json, .mgs, or .myth-gaussian-stream.json";
                    self.log_web_asset_error("cloud", error);
                    self.finish_cloud_failure(assets, request_id, error);
                }
            }
        }

        if let Some(voxel) = launch.voxel {
            match normalize_voxel_source(voxel) {
                Ok(source) => {
                    self.web_voxel_source = Some(source.clone());
                    let name = source_filename(&source).to_string();
                    let request = self.start_voxel_request(assets, name.clone());
                    let handle = assets.load_voxel_collision(source);
                    self.begin_loading_voxel(assets, request, name, handle);
                }
                Err(error) => {
                    self.log_web_asset_error("voxel", &error);
                    self.voxel_loading_state = LoadingState::Error(error.clone());
                    self.walk_feedback = Some(error);
                }
            }
        }

        let content = web_source_display(&self.web_content_source);
        let voxel = self.web_voxel_source.as_deref().map(web_source_display);
        log::info!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "launch",
                "content": content,
                "voxel": voxel,
                "spz_frame": spz_source_frame_key(self.spz_untagged_source_frame),
            })
        );
    }

    #[cfg(target_arch = "wasm32")]
    fn log_web_stream_state(
        &mut self,
        handle: Option<GaussianAssetHandle>,
        assets: &AssetServer,
        presentation: Option<&myth::GaussianStreamingPresentationStats>,
    ) {
        if self.web_stream_handle != handle {
            self.web_stream_handle = handle;
            self.web_stream_observation = None;
        }
        let Some(handle) = handle else {
            return;
        };
        let observation = if let Some(snapshot) = assets.streamed_sog_snapshot(handle) {
            let stats = snapshot.stats();
            let pending = stats.queued != 0 || stats.loading != 0;
            let gpu = streaming_presentation_telemetry(
                handle,
                snapshot.source_identity(),
                myth::GaussianStreamingSourceKind::StreamedSog,
                presentation,
            );
            WebStreamObservation {
                kind: WebStreamKind::PlayCanvas,
                transport: None,
                cache_revision: snapshot.cache_revision(),
                requested: u64::from(stats.requested),
                queued: u64::from(stats.queued),
                loading: u64::from(stats.loading),
                ready: u64::from(stats.ready),
                failed: u64::from(stats.failed),
                retries: stats.retries,
                cache_bytes: stats.cache_bytes,
                evictions: stats.evictions,
                decoded_cache_bytes: None,
                packed_metadata_bytes: None,
                full_response_cache_bytes: None,
                full_response_evictions: None,
                pending,
                settled: gpu.lod_settled(),
                cpu_demand_work: pending,
                live_demands: None,
                in_flight_demands: None,
                cpu_ready_demands: None,
                failed_demands: None,
                presentation_submitted_frame: gpu.presentation_submitted_frame,
                demanded_regions: Some(u64::from(gpu.demanded_regions)),
                cpu_ready_regions: Some(u64::from(gpu.cpu_ready_regions)),
                gpu_resident_regions: Some(u64::from(gpu.gpu_resident_regions)),
                draw_submitted_regions: Some(u64::from(gpu.draw_submitted_regions)),
                submitted_selected_splats: Some(gpu.submitted_selected_splats),
                first_draw_submitted_frame: gpu.first_draw_submitted_frame,
                presentation_phase: Some(gpu.phase.as_str()),
                refining: Some(gpu.refining()),
                lod_settled: Some(gpu.lod_settled()),
                range_requests: None,
                range_fetch_wall_time_ns: None,
                range_failures: None,
                full_response_fallbacks: None,
                resource_fetches: None,
                resource_fetch_wall_time_ns: None,
                resource_bytes: None,
                decoded_resource_bytes: None,
                resource_failures: None,
                hash_failures: None,
                decompression_failures: None,
                decode_failures: None,
                decoded_pages: None,
                page_decode_wall_time_ns: None,
                ready_myth_packed_pages: None,
                ready_block_position_q16_pages: None,
                ready_codebook_q16_pages: None,
            }
        } else if let Some(snapshot) = assets.myth_gaussian_stream_snapshot(handle) {
            let stats = snapshot.stats();
            let mut ready_myth_packed_pages = 0_u64;
            let mut ready_block_position_q16_pages = 0_u64;
            let mut ready_codebook_q16_pages = 0_u64;
            for page_id in snapshot.ready_pages() {
                let page = snapshot
                    .manifest()
                    .page(*page_id)
                    .expect("ready MGS Page ID must resolve in its retained manifest");
                match page.codec() {
                    GaussianStreamPageCodec::MythPackedV1 => {
                        ready_myth_packed_pages += 1;
                    }
                    GaussianStreamPageCodec::MythBlockPositionQ16V1 => {
                        ready_block_position_q16_pages += 1;
                    }
                    GaussianStreamPageCodec::MythCodebookQ16V1 => {
                        ready_codebook_q16_pages += 1;
                    }
                }
            }
            let failed = stats
                .range_failures
                .saturating_add(stats.resource_failures)
                .saturating_add(stats.hash_failures)
                .saturating_add(stats.decompression_failures)
                .saturating_add(stats.decode_failures);
            let telemetry = mgs_viewer_telemetry(handle, &snapshot, presentation);
            let pending = telemetry.cpu_demand_work();
            WebStreamObservation {
                kind: WebStreamKind::Mgs,
                transport: Some(match snapshot.transport() {
                    myth::MythGaussianStreamTransportKind::Loose => "loose",
                    myth::MythGaussianStreamTransportKind::Packed => "packed",
                }),
                cache_revision: snapshot.cache_revision(),
                requested: stats.resource_fetches,
                queued: u64::from(telemetry.queued_demands),
                loading: u64::from(telemetry.in_flight_demands),
                ready: u64::try_from(snapshot.ready_pages().len()).unwrap_or(u64::MAX),
                failed,
                retries: 0,
                cache_bytes: stats.cache_bytes,
                evictions: stats.evictions,
                decoded_cache_bytes: Some(stats.decoded_cache_bytes),
                packed_metadata_bytes: Some(stats.packed_metadata_bytes),
                full_response_cache_bytes: Some(stats.full_response_cache_bytes),
                full_response_evictions: Some(stats.full_response_evictions),
                pending,
                settled: telemetry.presentation.lod_settled(),
                cpu_demand_work: pending,
                live_demands: Some(u64::from(telemetry.live_demands)),
                in_flight_demands: Some(u64::from(telemetry.in_flight_demands)),
                cpu_ready_demands: Some(u64::from(telemetry.cpu_ready_demands)),
                failed_demands: Some(u64::from(telemetry.failed_demands)),
                presentation_submitted_frame: telemetry.presentation.presentation_submitted_frame,
                demanded_regions: Some(u64::from(telemetry.presentation.demanded_regions)),
                cpu_ready_regions: Some(u64::from(telemetry.presentation.cpu_ready_regions)),
                gpu_resident_regions: Some(u64::from(telemetry.presentation.gpu_resident_regions)),
                draw_submitted_regions: Some(u64::from(
                    telemetry.presentation.draw_submitted_regions,
                )),
                submitted_selected_splats: Some(telemetry.presentation.submitted_selected_splats),
                first_draw_submitted_frame: telemetry.presentation.first_draw_submitted_frame,
                presentation_phase: Some(telemetry.presentation.phase.as_str()),
                refining: Some(telemetry.presentation.refining()),
                lod_settled: Some(telemetry.presentation.lod_settled()),
                range_requests: Some(stats.range_requests),
                range_fetch_wall_time_ns: Some(stats.range_fetch_wall_time_ns),
                range_failures: Some(stats.range_failures),
                full_response_fallbacks: Some(stats.full_response_fallbacks),
                resource_fetches: Some(stats.resource_fetches),
                resource_fetch_wall_time_ns: Some(stats.resource_fetch_wall_time_ns),
                resource_bytes: Some(stats.resource_bytes),
                decoded_resource_bytes: Some(stats.decoded_resource_bytes),
                resource_failures: Some(stats.resource_failures),
                hash_failures: Some(stats.hash_failures),
                decompression_failures: Some(stats.decompression_failures),
                decode_failures: Some(stats.decode_failures),
                decoded_pages: Some(stats.decoded_pages),
                page_decode_wall_time_ns: Some(stats.page_decode_wall_time_ns),
                ready_myth_packed_pages: Some(ready_myth_packed_pages),
                ready_block_position_q16_pages: Some(ready_block_position_q16_pages),
                ready_codebook_q16_pages: Some(ready_codebook_q16_pages),
            }
        } else {
            return;
        };
        let previous = self.web_stream_observation.replace(observation);
        // Submission frames and selected splat counts can advance every frame.
        // `materially_matches` intentionally ignores those two raw counters and
        // emits updates for lifecycle/readiness transitions instead.
        if previous.is_some_and(|value| observation.materially_matches(value)) {
            return;
        }

        let content = web_source_display(&self.web_content_source);
        let mut stream_stats =
            serde_json::to_value(observation).expect("web stream observation must serialize");
        {
            let stream_stats = stream_stats
                .as_object_mut()
                .expect("web stream observation must serialize as an object");
            stream_stats.insert("version".to_string(), serde_json::json!(1));
            stream_stats.insert("event".to_string(), serde_json::json!("stream_stats"));
            stream_stats.insert("content".to_string(), serde_json::json!(content));
            stream_stats.insert(
                "stream_kind".to_string(),
                serde_json::json!(observation.kind.as_str()),
            );
        }
        log::info!("GAUSSIAN_WEB_VIEWER {stream_stats}");
        if observation.cpu_demand_work && !previous.is_some_and(|value| value.cpu_demand_work) {
            let content = web_source_display(&self.web_content_source);
            log::info!(
                "GAUSSIAN_WEB_VIEWER {}",
                serde_json::json!({
                    "version": 1,
                    "event": "cpu_demand_work",
                    "content": content,
                    "stream_kind": observation.kind.as_str(),
                    "transport": observation.transport,
                    "queued": observation.queued,
                    "loading": observation.loading,
                    "live_demands": observation.live_demands,
                    "queued_demands": matches!(observation.kind, WebStreamKind::Mgs)
                        .then_some(observation.queued),
                    "in_flight_demands": observation.in_flight_demands,
                    "cpu_ready_demands": observation.cpu_ready_demands,
                    "failed_demands": observation.failed_demands,
                })
            );
        }
        if let Some(first_draw) = observation.first_draw_submitted_frame
            && !previous.is_some_and(|value| value.first_draw_submitted_frame == Some(first_draw))
        {
            let content = web_source_display(&self.web_content_source);
            log::info!(
                "GAUSSIAN_WEB_VIEWER {}",
                serde_json::json!({
                    "version": 1,
                    "event": "gpu_first_draw",
                    "content": content,
                    "stream_kind": observation.kind.as_str(),
                    "transport": observation.transport,
                    "first_draw_submitted_frame": first_draw,
                    "presentation_submitted_frame": observation.presentation_submitted_frame,
                    "draw_submitted_regions": observation.draw_submitted_regions,
                    "submitted_selected_splats": observation.submitted_selected_splats,
                })
            );
        }
        if observation.refining == Some(true)
            && !previous.is_some_and(|value| value.refining == Some(true))
        {
            let content = web_source_display(&self.web_content_source);
            log::info!(
                "GAUSSIAN_WEB_VIEWER {}",
                serde_json::json!({
                    "version": 1,
                    "event": "refining",
                    "content": content,
                    "stream_kind": observation.kind.as_str(),
                    "transport": observation.transport,
                    "presentation_submitted_frame": observation.presentation_submitted_frame,
                    "demanded_regions": observation.demanded_regions,
                    "cpu_ready_regions": observation.cpu_ready_regions,
                    "gpu_resident_regions": observation.gpu_resident_regions,
                    "draw_submitted_regions": observation.draw_submitted_regions,
                })
            );
        }
        if observation.lod_settled == Some(true)
            && !previous.is_some_and(|value| value.lod_settled == Some(true))
        {
            let content = web_source_display(&self.web_content_source);
            log::info!(
                "GAUSSIAN_WEB_VIEWER {}",
                serde_json::json!({
                    "version": 1,
                    "event": "lod_settled",
                    "content": content,
                    "stream_kind": observation.kind.as_str(),
                    "transport": observation.transport,
                    "first_draw_submitted_frame": observation.first_draw_submitted_frame,
                    "presentation_submitted_frame": observation.presentation_submitted_frame,
                    "demanded_regions": observation.demanded_regions,
                    "gpu_resident_regions": observation.gpu_resident_regions,
                    "draw_submitted_regions": observation.draw_submitted_regions,
                })
            );
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn log_web_gpu_state(
        &mut self,
        handle: Option<GaussianAssetHandle>,
        residency: Option<myth::GaussianResidencyStats>,
        workset: Option<myth::GaussianWorksetStats>,
        adapter: Option<&wgpu::AdapterInfo>,
    ) {
        let Some(handle) = handle else {
            self.web_gpu_ready_gate = None;
            return;
        };

        if self.web_gpu_ready_gate.map(|gate| gate.handle) != Some(handle) {
            self.web_gpu_ready_gate = Some(WebGpuReadyGate {
                handle,
                baseline_submitted_frame: workset.map(GaussianWorksetStats::submitted_frame),
                emitted: false,
            });
            // Renderer telemetry belongs to the previously submitted scene.
            // A newly installed cloud must produce a later submission before
            // this gate can attribute residency/workset state to its handle.
            return;
        }
        let gate = self
            .web_gpu_ready_gate
            .as_ref()
            .expect("Web GPU gate was initialized for the current handle");
        if gate.emitted {
            return;
        }
        let (Some(residency), Some(workset)) = (residency, workset) else {
            return;
        };
        let Some(adapter) = adapter else {
            return;
        };
        if residency.submitted_frame() != workset.submitted_frame()
            || gate
                .baseline_submitted_frame
                .is_some_and(|baseline| workset.submitted_frame() <= baseline)
            || residency.resident_units() == 0
            || residency.resident_source_bytes() == 0
            || residency.deferred_units() != 0
            || workset.workset_count() == 0
            || workset.candidate_splats() == 0
            || workset.selected_splats() == 0
            || self
                .web_stream_observation
                .is_some_and(|observation| observation.first_draw_submitted_frame.is_none())
        {
            return;
        }

        self.web_gpu_ready_gate
            .as_mut()
            .expect("Web GPU gate was initialized for the current handle")
            .emitted = true;
        let content = web_source_display(&self.web_content_source);
        log::info!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "gpu_ready",
                "content": content,
                "submitted_frame": workset.submitted_frame(),
                "resident_units": residency.resident_units(),
                "resident_source_bytes": residency.resident_source_bytes(),
                "worksets": workset.workset_count(),
                "candidate_splats": workset.candidate_splats(),
                "selected_splats": workset.selected_splats(),
                "adapter": {
                    "name": adapter.name,
                    "vendor": adapter.vendor,
                    "device": adapter.device,
                    "device_type": format!("{:?}", adapter.device_type),
                    "driver": adapter.driver,
                    "driver_info": adapter.driver_info,
                    "backend": format!("{:?}", adapter.backend),
                },
            })
        );
    }

    #[cfg(target_arch = "wasm32")]
    fn log_web_walk_readiness(
        &mut self,
        query: Option<&TransformedCollision<'_, VoxelCollisionAsset>>,
    ) {
        if !self.walk_ready {
            self.web_walk_ready_observation = None;
            return;
        }
        if self.web_walk_ready_observation == self.voxel_collision {
            return;
        }
        let Some(query) = query else {
            return;
        };
        let descriptor = query.local_query().descriptor();
        let voxel = self.web_voxel_source.as_deref().map(web_source_display);
        log::info!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "walk_ready",
                "voxel": voxel,
                "node_count": descriptor.node_count,
                "leaf_data_count": descriptor.leaf_data_count,
            })
        );
        self.web_walk_ready_observation = self.voxel_collision;
    }

    #[cfg(target_arch = "wasm32")]
    fn log_web_asset_error(&self, asset: &'static str, error: &str) {
        let content = web_source_display(&self.web_content_source);
        let voxel = self.web_voxel_source.as_deref().map(web_source_display);
        let error = self.redact_web_log_text(error);
        log::error!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "asset_error",
                "asset": asset,
                "content": content,
                "voxel": voxel,
                "error": error,
            })
        );
    }

    #[cfg(target_arch = "wasm32")]
    fn redact_web_log_text(&self, text: &str) -> String {
        let mut redacted = asset_diagnostic_for_log(text, &self.web_content_source);
        if let Some(source) = self.web_voxel_source.as_deref() {
            redacted = asset_diagnostic_for_log(&redacted, source);
        }
        redacted
    }

    // `self` supplies the URL redaction context on Web; native intentionally
    // keeps the same call path while preserving its complete local diagnostic.
    #[cfg_attr(not(target_arch = "wasm32"), allow(clippy::unused_self))]
    fn log_asset_diagnostic(&self, error: &str) {
        #[cfg(target_arch = "wasm32")]
        {
            let error = self.redact_web_log_text(error);
            log::error!("{error}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        log::error!("{error}");
    }

    fn discard_pending_cloud(&mut self, assets: &AssetServer, retain_active: bool) {
        if let Some(pending) = self.pending_cloud.take()
            && (!retain_active || pending.handle != self.active_cloud)
        {
            assets.gaussian_assets.remove(pending.handle);
        }
    }

    fn discard_pending_voxel(&mut self, assets: &AssetServer, retain_active: bool) {
        if let Some(pending) = self.pending_voxel.take()
            && (!retain_active || Some(pending.handle) != self.voxel_collision)
        {
            assets.voxel_collisions.remove(pending.handle);
        }
    }

    fn start_cloud_request(&mut self, assets: &AssetServer, label: String) -> u64 {
        let request_id = self.next_request_id();
        self.cloud_request = Some(request_id);
        self.discard_pending_cloud(assets, true);

        // Any older sidecar request belongs to the currently displayed cloud.
        // A sidecar selected after this point records this cloud request as its
        // dependency and cannot be activated unless the cloud succeeds.
        if self.voxel_request.take().is_some() {
            self.discard_pending_voxel(assets, true);
            self.voxel_loading_state = LoadingState::Idle;
        }
        self.cloud_loading_state = LoadingState::Loading(label);
        request_id
    }

    fn start_voxel_request(&mut self, assets: &AssetServer, label: String) -> VoxelRequest {
        let request = VoxelRequest {
            id: self.next_request_id(),
            cloud_dependency: self.cloud_request,
        };
        self.voxel_request = Some(request);
        self.discard_pending_voxel(assets, true);
        self.voxel_loading_state = LoadingState::Loading(label);
        self.walk_feedback = Some("Loading Walk collision sidecar...".to_string());
        request
    }

    fn begin_loading_cloud(
        &mut self,
        assets: &AssetServer,
        request_id: u64,
        name: String,
        handle: GaussianAssetHandle,
    ) {
        if self.cloud_request != Some(request_id) {
            let retained_by_current_request = self
                .pending_cloud
                .as_ref()
                .is_some_and(|pending| pending.handle == handle);
            if handle == self.active_cloud || retained_by_current_request {
                return;
            }
            if self.cloud_request.is_some() {
                // The winning request may not have published its deterministic
                // MGS/SSOG handle yet. Deleting a stale completion now could
                // invalidate the slot that request is concurrently awaiting.
                if !self.deferred_cloud_releases.contains(&handle) {
                    self.deferred_cloud_releases.push(handle);
                }
            } else {
                assets.gaussian_assets.remove(handle);
            }
            return;
        }
        self.pending_cloud = Some(PendingCloud {
            request_id,
            name: name.clone(),
            handle,
        });
        self.cloud_loading_state = LoadingState::Loading(name);
    }

    fn begin_loading_voxel(
        &mut self,
        assets: &AssetServer,
        request: VoxelRequest,
        name: String,
        handle: VoxelCollisionHandle,
    ) {
        if self.voxel_request != Some(request) {
            let retained_by_current_request = self
                .pending_voxel
                .as_ref()
                .is_some_and(|pending| pending.handle == handle);
            if Some(handle) != self.voxel_collision && !retained_by_current_request {
                assets.voxel_collisions.remove(handle);
            }
            return;
        }
        self.pending_voxel = Some(PendingVoxel {
            request,
            name: name.clone(),
            handle,
        });
        self.voxel_loading_state = LoadingState::Loading(name);
    }

    fn finish_cloud_failure(&mut self, assets: &AssetServer, request_id: u64, error: &str) {
        if self.cloud_request != Some(request_id) {
            return;
        }
        self.cloud_request = None;
        let retain_loaded_active = assets.gaussian_assets.get(self.active_cloud).is_some();
        self.discard_pending_cloud(assets, retain_loaded_active);
        self.cloud_loading_state = LoadingState::Error(error.to_string());

        if self
            .voxel_request
            .is_some_and(|request| request.cloud_dependency == Some(request_id))
        {
            self.voxel_request = None;
            self.discard_pending_voxel(assets, true);
            self.voxel_loading_state = LoadingState::Error(format!(
                "Collision was not activated because its Gaussian asset failed: {error}"
            ));
        }
    }

    fn finish_voxel_failure(&mut self, assets: &AssetServer, request: VoxelRequest, error: String) {
        if self.voxel_request != Some(request) {
            return;
        }
        self.voxel_request = None;
        self.discard_pending_voxel(assets, true);
        self.voxel_loading_state = LoadingState::Error(error);
    }

    fn cancel_navigation_interaction(&mut self) {
        self.cancel_myth_collision_request();
        self.pick_spawn_active = false;
        self.walk_target.cancel();
        self.clear_scene_click();
    }

    fn invalidate_navigation(&mut self) {
        self.navigation_invalidated = true;
        self.cancel_navigation_interaction();
    }

    fn process_load_results(&mut self, scene: &mut Scene, assets: &AssetServer) {
        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                #[cfg(not(target_arch = "wasm32"))]
                ViewerEvent::CloudPathSelected {
                    request_id,
                    path,
                    spz_untagged_source_frame,
                } => {
                    if self.cloud_request == Some(request_id) {
                        let name = display_name_from_path(&path);
                        if is_package_name(&name) {
                            queue_package_source(
                                path.to_string_lossy().into_owned(),
                                name,
                                assets.clone(),
                                self.event_tx.clone(),
                                request_id,
                            );
                        } else if is_mgs_name(&name) {
                            queue_mgs_source(
                                path.to_string_lossy().into_owned(),
                                name,
                                assets.clone(),
                                self.event_tx.clone(),
                                request_id,
                            );
                        } else if let Some(format) = CloudFormat::from_path(&path) {
                            let handle = format.load_from_source(
                                assets,
                                path.to_string_lossy().into_owned(),
                                spz_untagged_source_frame,
                            );
                            self.begin_loading_cloud(assets, request_id, name, handle);
                        } else {
                            let error =
                                format!("Unsupported Gaussian file type: {}", path.display());
                            self.finish_cloud_failure(assets, request_id, &error);
                        }
                    }
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::CloudBytesSelected {
                    request_id,
                    name,
                    data,
                    spz_untagged_source_frame,
                } => {
                    if self.cloud_request == Some(request_id) {
                        let assets = assets.clone();
                        let tx = self.event_tx.clone();
                        execute_future(async move {
                            send_cloud_from_bytes(
                                name,
                                data,
                                &assets,
                                &tx,
                                request_id,
                                spz_untagged_source_frame,
                            );
                        });
                    }
                }
                ViewerEvent::CloudQueued {
                    request_id,
                    name,
                    handle,
                } => {
                    self.begin_loading_cloud(assets, request_id, name, handle);
                }
                ViewerEvent::CloudLoadError { request_id, error } => {
                    if self.cloud_request == Some(request_id) {
                        self.log_asset_diagnostic(&error);
                        #[cfg(target_arch = "wasm32")]
                        self.log_web_asset_error("cloud", &error);
                        self.finish_cloud_failure(assets, request_id, &error);
                    }
                }
                ViewerEvent::CloudCancelled { request_id } => {
                    if self.cloud_request == Some(request_id) {
                        self.finish_cloud_failure(
                            assets,
                            request_id,
                            "Gaussian file selection was cancelled.",
                        );
                        self.cloud_loading_state = LoadingState::Idle;
                    }
                }
                ViewerEvent::PackageLoaded {
                    request_id,
                    name,
                    package,
                } => {
                    if self.cloud_request == Some(request_id) {
                        #[cfg(target_arch = "wasm32")]
                        let package_handle = package.visual();
                        self.cloud_request = None;
                        self.cloud_loading_state = LoadingState::Idle;
                        self.apply_loaded_package(scene, assets, name, package);
                        #[cfg(target_arch = "wasm32")]
                        if let Some(asset) = assets.gaussian_assets.get(package_handle) {
                            let provenance = self
                                .active_package
                                .as_ref()
                                .and_then(|package| package.document().provenance());
                            let content = web_source_display(&self.web_content_source);
                            let playcanvas_streamed =
                                assets.streamed_sog_snapshot(package_handle).is_some();
                            let myth_streamed = assets
                                .myth_gaussian_stream_snapshot(package_handle)
                                .is_some();
                            log::info!(
                                "GAUSSIAN_WEB_VIEWER {}",
                                serde_json::json!({
                                    "version": 1,
                                    "event": "cloud_ready",
                                    "content": content,
                                    "package": true,
                                    "streamed": playcanvas_streamed || myth_streamed,
                                    "mgs": myth_streamed,
                                    "points": asset.num_points(),
                                    "package_recipe_sha256": provenance.map(|value| {
                                        value.package_build_key().package_recipe_sha256()
                                    }),
                                    "visual_build_key_sha256": provenance.map(|value| {
                                        value.visual_build_key().sha256()
                                    }),
                                    "package_build_key_sha256": provenance.map(|value| {
                                        value.package_build_key().sha256()
                                    }),
                                })
                            );
                        }
                    } else if self.cloud_request.is_some() {
                        // A newer request may be resolving the same deduplicated
                        // streamed visual. Keep this stale package alive until
                        // that request settles, then release only resources not
                        // claimed by the resulting active package/cloud.
                        self.deferred_package_releases.push(package);
                    } else {
                        self.release_unclaimed_package(assets, &package);
                    }
                }
                ViewerEvent::PackageLoadError { request_id, error } => {
                    if self.cloud_request == Some(request_id) {
                        self.log_asset_diagnostic(&error);
                        #[cfg(target_arch = "wasm32")]
                        self.log_web_asset_error("cloud", &error);
                        self.finish_cloud_failure(assets, request_id, &error);
                    }
                }
                ViewerEvent::ViewHandoffSaveFinished { message, error } => {
                    if error {
                        log::error!("{message}");
                    } else {
                        log::info!("{message}");
                    }
                    self.package_feedback = Some(message);
                }
                #[cfg(not(target_arch = "wasm32"))]
                ViewerEvent::VoxelPathSelected { request, path } => {
                    if self.voxel_request == Some(request) {
                        let name = display_name_from_path(&path);
                        if is_voxel_name(&name) {
                            let handle = assets.load_voxel_collision(path);
                            self.begin_loading_voxel(assets, request, name, handle);
                        } else {
                            let error = format!(
                                "Unsupported voxel collision file '{}'; choose .voxel.json or .voxel.zip",
                                path.display()
                            );
                            self.finish_voxel_failure(assets, request, error);
                        }
                    }
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::VoxelBytesSelected {
                    request,
                    name,
                    data,
                } => {
                    if self.voxel_request == Some(request) {
                        let assets = assets.clone();
                        let tx = self.event_tx.clone();
                        execute_future(async move {
                            send_voxel_from_bytes(name, data, &assets, &tx, request);
                        });
                    }
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::VoxelQueued {
                    request,
                    name,
                    handle,
                } => {
                    self.begin_loading_voxel(assets, request, name, handle);
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::VoxelLoadError { request, error } => {
                    if self.voxel_request == Some(request) {
                        self.log_asset_diagnostic(&error);
                        #[cfg(target_arch = "wasm32")]
                        self.log_web_asset_error("voxel", &error);
                        self.finish_voxel_failure(assets, request, error);
                    }
                }
                ViewerEvent::VoxelCancelled { request } => {
                    if self.voxel_request == Some(request) {
                        self.finish_voxel_failure(
                            assets,
                            request,
                            "Voxel collision file selection was cancelled.".to_string(),
                        );
                        self.voxel_loading_state = LoadingState::Idle;
                    }
                }
            }
        }

        if let Some(pending) = self.pending_cloud.clone() {
            if let Some(asset) = assets.gaussian_assets.get(pending.handle) {
                self.pending_cloud = None;
                self.cloud_request = None;
                self.cloud_loading_state = LoadingState::Idle;
                self.apply_loaded_cloud(scene, assets, pending.name, pending.handle, &asset);
                #[cfg(target_arch = "wasm32")]
                {
                    let content = web_source_display(&self.web_content_source);
                    let playcanvas_streamed =
                        assets.streamed_sog_snapshot(pending.handle).is_some();
                    let myth_streamed = assets
                        .myth_gaussian_stream_snapshot(pending.handle)
                        .is_some();
                    log::info!(
                        "GAUSSIAN_WEB_VIEWER {}",
                        serde_json::json!({
                            "version": 1,
                            "event": "cloud_ready",
                            "content": content,
                            "streamed": playcanvas_streamed || myth_streamed,
                            "mgs": myth_streamed,
                            "points": asset.num_points(),
                        })
                    );
                }
            } else if let Some(error) = assets.gaussian_assets.get_error(pending.handle) {
                let error = format!("Failed to load '{}': {error}", pending.name);
                self.log_asset_diagnostic(&error);
                #[cfg(target_arch = "wasm32")]
                self.log_web_asset_error("cloud", &error);
                self.finish_cloud_failure(assets, pending.request_id, &error);
            }
        }

        if self.cloud_request.is_none()
            && let Some(pending) = self.pending_voxel.clone()
        {
            if assets.voxel_collisions.get(pending.handle).is_some() {
                self.pending_voxel = None;
                self.voxel_request = None;
                self.detach_myth_collision();
                let previous = self.voxel_collision.replace(pending.handle);
                self.package_collision_to_world = None;
                let collision_changed = previous != Some(pending.handle);
                if let Some(previous) = previous
                    && collision_changed
                {
                    assets.voxel_collisions.remove(previous);
                }
                if collision_changed {
                    self.cancel_navigation_interaction();
                    if self.navigation_mode == NavigationMode::Walk
                        && self.walk_controls.as_ref().is_some_and(|walk| {
                            walk.constraint() == FirstPersonConstraint::Collision
                                || walk.has_collision_spawn()
                        })
                    {
                        self.navigation_invalidated = true;
                    }
                }
                self.current_voxel_name = Some(pending.name.clone());
                self.voxel_loading_state = LoadingState::Idle;
                self.walk_feedback = Some(if self.navigation_mode == NavigationMode::Walk {
                    format!(
                        "Collision '{}' is ready. Move to clear space and press N to enable it, or return to Orbit and choose a safe spawn.",
                        pending.name
                    )
                } else {
                    format!(
                        "Collision '{}' is ready. Press Tab near the floor or choose a Walk spawn surface.",
                        pending.name
                    )
                });
                #[cfg(target_arch = "wasm32")]
                {
                    let voxel = self.web_voxel_source.as_deref().map(web_source_display);
                    log::info!(
                        "GAUSSIAN_WEB_VIEWER {}",
                        serde_json::json!({
                            "version": 1,
                            "event": "voxel_ready",
                            "voxel": voxel,
                        })
                    );
                }
            } else if let Some(error) = assets.voxel_collisions.get_error(pending.handle) {
                let error = format!("Failed to load '{}': {error}", pending.name);
                self.log_asset_diagnostic(&error);
                #[cfg(target_arch = "wasm32")]
                self.log_web_asset_error("voxel", &error);
                self.finish_voxel_failure(assets, pending.request, error);
            }
        }

        self.release_deferred_clouds_if_idle(assets);
        self.release_deferred_packages_if_idle(assets);
    }

    fn apply_loaded_cloud(
        &mut self,
        scene: &mut Scene,
        assets: &AssetServer,
        name: String,
        handle: GaussianAssetHandle,
        asset: &GaussianAsset,
    ) {
        self.apply_loaded_cloud_internal(scene, assets, name, handle, asset, None);
    }

    fn apply_loaded_cloud_internal(
        &mut self,
        scene: &mut Scene,
        assets: &AssetServer,
        name: String,
        handle: GaussianAssetHandle,
        asset: &GaussianAsset,
        replacement_package: Option<&GaussianPackageAsset>,
    ) {
        self.clear_active_package(assets, replacement_package);
        scene
            .edit_node(self.cloud_node)
            .set_position_vec(Vec3::ZERO)
            .set_rotation(Quat::IDENTITY)
            .set_scale_xyz(1.0, 1.0, 1.0);
        scene.set_gaussian_asset(self.cloud_node, handle);
        let previous_cloud = std::mem::replace(&mut self.active_cloud, handle);
        let cloud_changed = previous_cloud != handle;
        if cloud_changed {
            assets.gaussian_assets.remove(previous_cloud);
        }
        self.authored_camera = None;
        if self.camera_framing.mode == CameraFramingMode::Authored {
            self.camera_framing.mode = CameraFramingMode::MetricHero;
        }
        let (frame, framing_source, robust_warning) = match derive_viewer_showcase_frame(
            assets, handle, asset,
        ) {
            Ok((frame, source)) => (Some(frame), Some(source), None),
            Err(robust_error) => match bounds_fallback_showcase_frame(asset) {
                Ok(frame) => (
                    Some(frame),
                    Some(ViewerFramingSource::BoundsFallback),
                    Some(format!(
                        "Robust camera framing was unavailable ({robust_error}); using asset bounds."
                    )),
                ),
                Err(bounds_error) => (
                    None,
                    None,
                    Some(format!(
                        "Camera framing failed ({robust_error}; bounds fallback: {bounds_error})."
                    )),
                ),
            },
        };
        self.showcase_frame = frame;
        self.framing_source = framing_source;
        self.camera_framing_feedback = robust_warning;
        if let Err(error) = self.apply_camera_framing(scene) {
            let detail = self.camera_framing_feedback.take().map_or_else(
                || format!("Camera placement failed ({error})."),
                |detail| format!("{detail} Camera placement failed ({error})."),
            );
            self.camera_framing_feedback = Some(format!("{detail} Retaining the current camera."));
        }
        if self.navigation_mode == NavigationMode::Walk && !cloud_changed {
            let _ = scene.edit_main_camera_bundle(|_, camera| apply_walk_projection(camera));
        }
        let camera_pose = scene.main_camera_bundle().map(|(transform, _)| {
            let position = transform.position;
            (position, position + transform.rotation * Vec3::NEG_Z)
        });
        self.current_cloud_name = Some(name);

        if cloud_changed {
            self.frame_timings.clear();
            // A completed cloud replacement is the transaction boundary for
            // navigation. Picker cancellation and load failure leave the
            // previous controller untouched; a successful replacement starts
            // Free Flight from the new asset's framed camera instead of
            // reapplying a pose expressed in the old asset's coordinates.
            self.navigation_invalidated = false;
            self.cancel_navigation_interaction();
            if self.navigation_mode == NavigationMode::Walk
                && let Some((camera_position, target)) = camera_pose
            {
                let walk = WalkControls::new_free_flight(camera_position, target);
                let _ = scene.edit_main_camera_bundle(|transform, camera| {
                    apply_walk_projection(camera);
                    walk.apply_camera(transform);
                });
                self.walk_controls = Some(walk);
                self.enter_point_and_go();
            }
            self.selected_visual_hit = None;
            self.visual_selection_feedback =
                Some("Cloud changed; the previous visual selection was cleared.".to_string());
            // Collision sidecars are tied to one Gaussian asset and must never
            // be silently reused after a successful cloud replacement. A new
            // request may intentionally deduplicate to the old handle, so keep
            // that storage allocation alive until the pending request settles.
            if let Some(previous) = self.voxel_collision.take()
                && self
                    .pending_voxel
                    .as_ref()
                    .is_none_or(|pending| pending.handle != previous)
            {
                assets.voxel_collisions.remove(previous);
            }
            self.current_voxel_name = None;
            self.collision_transform_error = None;
            if self.voxel_request.is_none() {
                self.voxel_loading_state = LoadingState::Idle;
            }
            self.walk_ready = false;
            self.walk_feedback = Some(
                "Cloud changed; Free Flight remains available. Load its matching .voxel sidecar only for collision and Point-and-Go."
                    .into(),
            );
        }
    }

    fn apply_loaded_package(
        &mut self,
        scene: &mut Scene,
        assets: &AssetServer,
        name: String,
        package: GaussianPackageAsset,
    ) {
        let handle = package.visual();
        let Some(asset) = assets.gaussian_assets.get(handle) else {
            let error =
                format!("Gaussian package '{name}' completed without a resident visual asset");
            self.release_unclaimed_package(assets, &package);
            self.cloud_loading_state = LoadingState::Error(error.clone());
            self.package_feedback = Some(error);
            return;
        };

        self.apply_loaded_cloud_internal(scene, assets, name, handle, &asset, Some(&package));

        let visual_to_package =
            package_transform_affine(package.document().content().resource_to_package());
        apply_node_package_transform(
            scene,
            self.cloud_node,
            package.document().content().resource_to_package(),
        );

        let target =
            visual_to_package.transform_point3(asset.source_to_render_local_point(asset.center()));
        let scale = Vec3::from_array(package.document().content().resource_to_package().scale())
            .abs()
            .max_element();
        let scaled_radius = asset.scene_extent() * scale;
        if let Some(frame) = self.showcase_frame {
            match transform_showcase_frame(frame, visual_to_package) {
                Ok(frame) => self.showcase_frame = Some(frame),
                Err(error) => {
                    self.showcase_frame =
                        (target.is_finite() && scaled_radius.is_finite() && scaled_radius > 0.0)
                            .then_some(ShowcaseFrame {
                                target,
                                presentation_radius: scaled_radius,
                                focus_radius: scaled_radius,
                                root_cover_radius: scaled_radius,
                                reveal_end_radius: scaled_radius,
                            });
                    self.framing_source = self
                        .showcase_frame
                        .is_some()
                        .then_some(ViewerFramingSource::BoundsFallback);
                    self.camera_framing_feedback = Some(format!(
                        "Package robust frame transform failed ({error}); using transformed bounds."
                    ));
                }
            }
        }
        let default_view = package.document().default_view_id().and_then(|id| {
            package
                .document()
                .views()
                .iter()
                .find(|view| view.id() == id)
        });
        if let Some(view) = default_view {
            self.install_package_authored_view(scene, view);
        } else {
            self.authored_camera = None;
            if self.camera_framing.mode == CameraFramingMode::Authored {
                self.camera_framing.mode = CameraFramingMode::MetricHero;
            }
            if let Err(error) = self.apply_camera_framing(scene) {
                let detail = self.camera_framing_feedback.take().map_or_else(
                    || format!("Package camera placement failed ({error})."),
                    |detail| format!("{detail} Package camera placement failed ({error})."),
                );
                self.camera_framing_feedback =
                    Some(format!("{detail} Retaining the current camera."));
            }
        }
        if self.navigation_mode == NavigationMode::Walk
            && let Some((transform, _)) = scene.main_camera_bundle()
        {
            let position = transform.position;
            let target = position + transform.rotation * Vec3::NEG_Z;
            self.walk_controls = Some(WalkControls::new_free_flight(position, target));
            let _ = scene.edit_main_camera_bundle(|_, camera| apply_walk_projection(camera));
            self.enter_point_and_go();
        }

        let package_collision_handle = package
            .collision()
            .map(myth::GaussianPackageCollisionBinding::handle);
        if let Some(previous) = self.voxel_collision.take()
            && package_collision_handle != Some(previous)
        {
            assets.voxel_collisions.remove(previous);
            self.invalidate_navigation();
        }
        let myth_collision_error =
            package.myth_collision().and_then(
                |binding| match MythCollisionWalkSession::from_package(
                    assets.clone(),
                    binding,
                    Affine3A::IDENTITY,
                    MythCollisionWalkPolicy::default(),
                ) {
                    Ok(session) => {
                        self.myth_collision_walk = Some(session);
                        None
                    }
                    Err(error) => Some(error.to_string()),
                },
            );
        let collision_label = || {
            package
                .document()
                .companions()
                .iter()
                .find(|companion| companion.kind() == myth::GaussianPackageCompanionKind::Collision)
                .and_then(|companion| package.document().resource(companion.resource()))
                .map_or_else(
                    || "package collision".to_string(),
                    |resource| resource.uri().to_string(),
                )
        };
        if let Some(binding) = package.collision() {
            self.voxel_collision = Some(binding.handle());
            self.package_collision_to_world =
                Some(package_transform_affine(binding.resource_to_package()));
            self.current_voxel_name = Some(collision_label());
            self.voxel_loading_state = LoadingState::Idle;
            self.walk_feedback = Some(
                "Package collision is ready; format canonicalization and its authored resourceToPackage transform are both active."
                    .to_string(),
            );
        } else if self.myth_collision_walk.is_some() {
            self.package_collision_to_world = None;
            self.current_voxel_name = Some(collision_label());
            self.voxel_loading_state = LoadingState::Idle;
            self.walk_feedback = Some(
                "Authenticated Myth Collision Stream is ready to provide bounded Walk coverage on demand."
                    .to_string(),
            );
        } else if let Some(error) = myth_collision_error {
            self.package_collision_to_world = None;
            self.current_voxel_name = None;
            self.voxel_loading_state = LoadingState::Error(error.clone());
            self.walk_feedback = Some(format!(
                "Package collision could not start ({error}); Free Flight remains available."
            ));
        } else {
            self.package_collision_to_world = None;
            self.current_voxel_name = None;
            self.voxel_loading_state = LoadingState::Idle;
            self.walk_feedback =
                Some("Package has no collision companion; Free Flight remains available.".into());
        }

        self.package_feedback = Some(format!(
            "Loaded Myth Gaussian Package schema {}.",
            package.document().schema_version()
        ));
        self.active_package = Some(package);
    }

    fn install_package_authored_view(&mut self, scene: &mut Scene, view: &GaussianPackageView) {
        let position = Vec3::from_array(view.position());
        let rotation = Quat::from_array(view.rotation());
        let focus = view
            .focus()
            .map_or(position + rotation * Vec3::NEG_Z, Vec3::from_array);
        let projection = match view.projection() {
            GaussianPackageProjection::Perspective {
                vertical_fov_degrees,
            } => CameraProjectionSnapshot::Perspective {
                vertical_fov_degrees,
            },
            GaussianPackageProjection::Orthographic { vertical_half_size } => {
                CameraProjectionSnapshot::Orthographic { vertical_half_size }
            }
        };
        self.authored_camera = Some(ViewerAuthoredCamera::from_snapshot(
            CameraSnapshot {
                position,
                rotation,
                projection,
                focus,
            },
            self.orbit_fov,
            "Package default view",
        ));
        self.camera_framing.mode = CameraFramingMode::Authored;
        if let Err(error) = self.apply_camera_framing(scene) {
            // Keep the package-authored camera exact even if malformed bounds
            // prevent deriving Orbit limits around it.
            self.remember_orbit_projection(projection);
            self.preserve_exact_orbit_pose_until_input = true;
            if let Some(camera_node) = scene.active_camera {
                scene
                    .edit_node(camera_node)
                    .set_position_vec(position)
                    .set_rotation(rotation);
                let _ = scene.edit_main_camera_bundle(|_, camera| projection.apply_to(camera));
                self.controls = OrbitControls::new(position, focus);
                self.controls.enable_zoom = projection.supports_orbit_distance_zoom();
            }
            self.camera_framing_feedback = Some(format!(
                "Package Authored view applied, but Orbit limits could not be derived: {error}"
            ));
        }
    }

    fn apply_camera_placement(
        &mut self,
        scene: &mut Scene,
        placement: CameraPlacement,
        authored: Option<ViewerAuthoredCamera>,
    ) {
        let projection = authored.map_or(
            CameraProjectionSnapshot::Perspective {
                vertical_fov_degrees: placement.fov_radians.to_degrees(),
            },
            |authored| authored.snapshot.projection,
        );
        self.remember_orbit_projection(projection);
        self.preserve_exact_orbit_pose_until_input = authored.is_some();
        self.controls = OrbitControls::new(placement.home, placement.target);
        self.controls.enable_zoom = projection.supports_orbit_distance_zoom();
        self.controls.zoom_speed =
            showcase_zoom_speed(placement.min_distance, placement.max_distance);
        self.controls.min_distance = placement.min_distance;
        self.controls.max_distance = placement.max_distance;
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            transform.position = placement.home;
            camera.set_near(placement.near_plane);
            camera.set_far(placement.far_plane);
            if let Some(authored) = authored {
                transform.rotation = authored.snapshot.rotation;
                projection.apply_to(camera);
            } else {
                transform.look_at(placement.target, Vec3::Y);
                projection.apply_to(camera);
            }
        });
    }

    fn remember_orbit_projection(&mut self, projection: CameraProjectionSnapshot) {
        self.orbit_projection = projection;
        if let Some(fov) = projection.perspective_fov_radians() {
            self.orbit_fov = fov;
        }
    }

    fn remember_current_orbit_projection(&mut self, scene: &Scene) {
        if let Some((_, camera)) = scene.main_camera_bundle() {
            self.remember_orbit_projection(CameraProjectionSnapshot::from_camera(camera));
        }
    }

    fn apply_camera_framing(&mut self, scene: &mut Scene) -> Result<(), String> {
        let frame = self
            .showcase_frame
            .ok_or_else(|| "no Gaussian asset has a usable camera frame".to_string())?;
        let authored = (self.camera_framing.mode == CameraFramingMode::Authored)
            .then_some(self.authored_camera)
            .flatten();
        let placement = camera_placement(
            frame,
            self.camera_framing,
            authored.map(|camera| camera.placement),
        )?;
        self.apply_camera_placement(scene, placement, authored);
        Ok(())
    }

    fn capture_authored_camera(&mut self, scene: &mut Scene) -> Result<(), String> {
        let snapshot = self
            .camera_snapshot(scene)
            .ok_or_else(|| "the Viewer has no active camera to capture".to_string())?;
        self.authored_camera = Some(ViewerAuthoredCamera::from_snapshot(
            snapshot,
            self.orbit_fov,
            "Viewer captured view",
        ));
        self.camera_framing.mode = CameraFramingMode::Authored;
        self.apply_camera_framing(scene)
    }

    fn clear_active_package(
        &mut self,
        assets: &AssetServer,
        replacement: Option<&GaussianPackageAsset>,
    ) {
        self.detach_myth_collision();
        let Some(previous) = self.active_package.take() else {
            self.package_collision_to_world = None;
            return;
        };
        let keep_collision = replacement.and_then(GaussianPackageAsset::collision);
        let keep_collision_handle =
            keep_collision.map(myth::GaussianPackageCollisionBinding::handle);
        let active_collision = self.voxel_collision.take();
        if let Some(handle) = active_collision
            && keep_collision_handle != Some(handle)
        {
            assets.voxel_collisions.remove(handle);
        }
        if let Some(binding) = previous.collision()
            && active_collision != Some(binding.handle())
            && keep_collision_handle != Some(binding.handle())
        {
            assets.voxel_collisions.remove(binding.handle());
        }
        self.current_voxel_name = None;
        self.package_collision_to_world = None;
    }

    fn release_unclaimed_package(&self, assets: &AssetServer, package: &GaussianPackageAsset) {
        if package.visual() != self.active_cloud {
            assets.gaussian_assets.remove(package.visual());
        }
        if let Some(binding) = package.collision()
            && Some(binding.handle()) != self.voxel_collision
        {
            assets.voxel_collisions.remove(binding.handle());
        }
    }

    fn release_deferred_clouds_if_idle(&mut self, assets: &AssetServer) {
        if self.cloud_request.is_some() || self.deferred_cloud_releases.is_empty() {
            return;
        }

        let pending = self.pending_cloud.as_ref().map(|pending| pending.handle);
        let handles = std::mem::take(&mut self.deferred_cloud_releases);
        for handle in handles {
            if handle != self.active_cloud && Some(handle) != pending {
                assets.gaussian_assets.remove(handle);
            }
        }
    }

    fn release_deferred_packages_if_idle(&mut self, assets: &AssetServer) {
        if self.cloud_request.is_some() || self.deferred_package_releases.is_empty() {
            return;
        }

        // `cloud_request == None` is the transaction boundary: the winning
        // request has either installed its resources as active or failed. The
        // existing unclaimed-resource policy can now distinguish shared active
        // handles from resources owned only by stale completions.
        let packages = std::mem::take(&mut self.deferred_package_releases);
        for package in packages {
            self.release_unclaimed_package(assets, &package);
        }
    }

    fn enter_walk(
        &mut self,
        scene: &mut Scene,
        query: &TransformedCollision<'_, VoxelCollisionAsset>,
        spawn_origin: Vec3,
    ) -> Result<Vec3, WalkControlsError> {
        let Some(camera) = scene.active_camera.and_then(|handle| scene.node(handle)) else {
            return Err(WalkControlsError::InvalidPose);
        };
        let eye = camera.transform.position;
        let target = eye + camera.transform.rotation * Vec3::NEG_Z;
        let mut walk = WalkControls::new(eye, target);
        let spawn = walk.spawn_near_voxel(query, spawn_origin, WALK_SPAWN_POLICY)?;

        self.remember_current_orbit_projection(scene);
        let _ = scene.edit_main_camera_bundle(|_, camera| apply_walk_projection(camera));
        let _ = scene.edit_main_camera_bundle(|transform, _| walk.apply_camera(transform));

        self.walk_controls = Some(walk);
        self.navigation_mode = NavigationMode::Walk;
        self.walk_target.cancel();
        self.enter_point_and_go();
        self.pick_spawn_active = false;
        self.walk_feedback = Some(format!(
            "First Person collision enabled at {spawn:?}. Left click or WASD to move; hold right mouse for Direct look."
        ));
        Ok(spawn)
    }

    fn enter_free_flight(&mut self, scene: &mut Scene) -> Result<Vec3, WalkControlsError> {
        let Some(camera) = scene.active_camera.and_then(|handle| scene.node(handle)) else {
            return Err(WalkControlsError::InvalidPose);
        };
        let eye = camera.transform.position;
        let target = eye + camera.transform.rotation * Vec3::NEG_Z;
        let walk = WalkControls::new_free_flight(eye, target);
        let spawn = walk.eye_position();

        self.remember_current_orbit_projection(scene);
        let _ = scene.edit_main_camera_bundle(|_, camera| apply_walk_projection(camera));
        let _ = scene.edit_main_camera_bundle(|transform, _| walk.apply_camera(transform));

        self.walk_controls = Some(walk);
        self.navigation_mode = NavigationMode::Walk;
        self.walk_target.cancel();
        self.enter_point_and_go();
        self.pick_spawn_active = false;
        Ok(spawn)
    }

    fn degrade_to_free_flight(&mut self, scene: &mut Scene, message: &str) {
        self.release_myth_collision_coverage();
        self.cancel_myth_collision_request();
        let Some(walk) = self.walk_controls.as_mut() else {
            return;
        };
        let collision_spawn_became_invalid =
            walk.constraint() == FirstPersonConstraint::Collision || walk.has_collision_spawn();
        walk.enter_free_flight();
        if collision_spawn_became_invalid {
            // The previous collision spawn belongs to the unavailable query.
            // Make the current pose the new reset destination instead of
            // retaining a misleading collision recovery path. An existing
            // Free Flight session keeps its original reset pose.
            walk.commit_free_flight_spawn();
        }
        let _ = scene.edit_main_camera_bundle(|transform, _| walk.apply_camera(transform));
        self.walk_target.cancel();
        self.enter_point_and_go();
        self.walk_feedback = Some(message.to_string());
    }

    fn exit_walk(
        &mut self,
        scene: &mut Scene,
        input: &mut myth::resources::Input,
        window: &dyn Window,
    ) {
        if self.walk_interaction == WalkInteractionMode::Direct || self.cursor_capture.is_active() {
            input.release_all_inputs();
        }
        if self.navigation_mode == NavigationMode::Walk {
            self.reset_orbit_from_camera(scene);
        }
        self.navigation_mode = NavigationMode::Orbit;
        self.release_myth_collision_coverage();
        self.cancel_myth_collision_request();
        self.walk_controls = None;
        self.walk_target.cancel();
        self.enter_point_and_go();
        self.release_walk_cursor(window);
    }

    fn enter_point_and_go(&mut self) {
        self.walk_interaction = WalkInteractionMode::PointAndGo;
        #[cfg(target_arch = "wasm32")]
        {
            self.web_pointer_lock_failure_since = None;
        }
        self.clear_scene_click();
    }

    fn reset_orbit_from_camera(&mut self, scene: &mut Scene) {
        let Some(camera) = scene.active_camera.and_then(|handle| scene.node(handle)) else {
            return;
        };
        let position = camera.transform.position;
        let target = position + camera.transform.rotation * Vec3::NEG_Z;
        self.controls = OrbitControls::new(position, target);
        let orbit_projection = self.orbit_projection;
        self.controls.enable_zoom = orbit_projection.supports_orbit_distance_zoom();
        let _ = scene.edit_main_camera_bundle(|_, camera| orbit_projection.apply_to(camera));
    }

    fn begin_direct_hold(&mut self, window: &dyn Window) {
        let entering_direct = self.walk_interaction != WalkInteractionMode::Direct;
        if (entering_direct || !self.cursor_capture.is_active()) && self.capture_walk_cursor(window)
        {
            self.walk_target.cancel();
            self.clear_scene_click();
            self.walk_interaction = WalkInteractionMode::Direct;
            self.walk_feedback = Some(if self.cursor_capture.is_captured() {
                if self.free_flight_active() {
                    "Free Flight Direct: WASD moves, Space/Q rises/falls; release right mouse for visual selection."
                        .to_string()
                } else {
                    "Walk Direct: WASD moves, Space jumps; release right mouse for Point-and-Go."
                        .to_string()
                }
            } else {
                "Waiting for browser pointer lock...".to_string()
            });
        }
    }

    fn end_direct_hold(&mut self, window: &dyn Window) {
        let was_direct =
            self.walk_interaction == WalkInteractionMode::Direct || self.cursor_capture.is_active();
        self.enter_point_and_go();
        self.release_walk_cursor(window);
        if was_direct && self.navigation_mode == NavigationMode::Walk {
            self.walk_feedback = Some(format!(
                "Direct hold released; {}",
                self.passive_interaction_label()
            ));
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn process_web_pointer_lock_events(
        &mut self,
        input: &mut myth::resources::Input,
        window: &dyn Window,
        frame_time: f32,
    ) {
        if self.cursor_capture == CursorCaptureState::ReleasePending
            && !self.web_pointer_lock.is_locked()
        {
            // Browsers can omit pointerlockchange while a page is hidden.
            // Reconcile against the authoritative DOM state so a stale
            // ReleasePending cannot permanently suppress scene input.
            self.cursor_capture = CursorCaptureState::Released;
            window.set_cursor_visible(true);
        }
        while let Ok(event) = self.web_pointer_lock.event_rx.try_recv() {
            match event {
                WebPointerLockEvent::Changed { locked: true } => {
                    if !self.web_pointer_lock.is_locked() {
                        // The corresponding unlock can already have happened
                        // before this queued browser event reaches the frame.
                        continue;
                    }
                    let capture_desired = self.navigation_mode == NavigationMode::Walk
                        && self.walk_interaction == WalkInteractionMode::Direct
                        && input.is_focused();
                    if capture_desired {
                        if !self.cursor_capture.is_captured() {
                            self.cursor_capture = CursorCaptureState::CapturedFresh;
                        }
                        self.web_pointer_lock_failure_since = None;
                        window.set_cursor_visible(false);
                        self.walk_feedback = Some(if self.free_flight_active() {
                            "Free Flight Direct: WASD moves, Space/Q rises/falls; release right mouse for visual selection."
                                .to_string()
                        } else {
                            "Walk Direct: WASD moves, Space jumps; release right mouse for Point-and-Go."
                                .to_string()
                        });
                    } else {
                        // A pending browser request can complete after Escape,
                        // focus loss, or a mode transition. Never accept that
                        // stale acquisition as a new Direct-mode session.
                        let _ = window.set_cursor_capture(CursorCaptureMode::None);
                        self.cursor_capture = if self.web_pointer_lock.is_locked() {
                            CursorCaptureState::ReleasePending
                        } else {
                            CursorCaptureState::Released
                        };
                    }
                }
                WebPointerLockEvent::Changed { locked: false } => {
                    if self.web_pointer_lock.is_locked() {
                        // A newer hold acquired the lock before this queued
                        // release event was observed. Preserve the new owner.
                        continue;
                    }
                    let pending_direct_hold = self.cursor_capture
                        == CursorCaptureState::LockPending
                        && self.walk_interaction == WalkInteractionMode::Direct
                        && input.get_mouse_button(myth::resources::MouseButton::Right);
                    if pending_direct_hold {
                        // The unlock edge can belong to the preceding hold.
                        // Give the current acquisition time to produce its own
                        // change/error, but never leave LockPending immortal if
                        // the browser coalesced both edges without an error.
                        self.web_pointer_lock_failure_since
                            .get_or_insert(frame_time);
                        continue;
                    }
                    if self.cursor_capture.is_active()
                        || self.walk_interaction == WalkInteractionMode::Direct
                    {
                        let direct_button_held =
                            input.get_mouse_button(myth::resources::MouseButton::Right);
                        self.cursor_capture = CursorCaptureState::Released;
                        window.set_cursor_visible(true);
                        if direct_button_held {
                            // Escape and browser/platform lock cancellation may
                            // omit matching button/key releases. An expected
                            // right-button release has already reached Input and
                            // must not discard other buttons still being held.
                            input.release_all_inputs();
                        }
                        self.walk_target.cancel();
                        self.enter_point_and_go();
                        if direct_button_held && self.navigation_mode == NavigationMode::Walk {
                            self.walk_feedback = Some(format!(
                                "Pointer lock ended; {}",
                                self.passive_interaction_label()
                            ));
                        }
                    }
                }
                WebPointerLockEvent::Error => {
                    if self.web_pointer_lock.is_locked() {
                        // Do not let an error from an older request tear down a
                        // newer pointer-lock acquisition.
                        continue;
                    }
                    let pending_direct_hold = self.cursor_capture
                        == CursorCaptureState::LockPending
                        && self.walk_interaction == WalkInteractionMode::Direct
                        && input.get_mouse_button(myth::resources::MouseButton::Right);
                    if pending_direct_hold {
                        // pointerlockerror has no request identity. Give a
                        // newer request time to acquire before treating this
                        // potentially stale error as its rejection.
                        self.web_pointer_lock_failure_since
                            .get_or_insert(frame_time);
                        continue;
                    }
                    if self.cursor_capture.is_active() {
                        self.cursor_capture = CursorCaptureState::Released;
                        window.set_cursor_visible(true);
                        input.release_all_inputs();
                        self.walk_target.cancel();
                        self.enter_point_and_go();
                        self.walk_feedback = Some(format!(
                            "Browser pointer lock was denied; {}",
                            self.passive_interaction_label()
                        ));
                    }
                }
            }
        }

        let pending_direct_hold = self.cursor_capture == CursorCaptureState::LockPending
            && self.walk_interaction == WalkInteractionMode::Direct
            && input.get_mouse_button(myth::resources::MouseButton::Right);
        if pending_direct_hold && self.web_pointer_lock.is_locked() {
            // Reconcile from the authoritative DOM state even if a browser
            // coalesces or delays pointerlockchange delivery.
            self.cursor_capture = CursorCaptureState::CapturedFresh;
            self.web_pointer_lock_failure_since = None;
            window.set_cursor_visible(false);
        } else if pending_direct_hold
            && self
                .web_pointer_lock_failure_since
                .is_some_and(|failure_time| {
                    frame_time - failure_time >= WEB_POINTER_LOCK_FAILURE_GRACE_SECONDS
                })
        {
            self.cursor_capture = CursorCaptureState::Released;
            window.set_cursor_visible(true);
            input.release_all_inputs();
            self.walk_target.cancel();
            self.enter_point_and_go();
            self.walk_feedback = Some(format!(
                "Browser pointer lock was denied; {}",
                self.passive_interaction_label()
            ));
        }
    }

    fn capture_walk_cursor(&mut self, window: &dyn Window) -> bool {
        if self.cursor_capture.is_captured() {
            return true;
        }
        #[cfg(target_arch = "wasm32")]
        {
            if self.cursor_capture == CursorCaptureState::LockPending {
                return true;
            }
            if !self.web_pointer_lock.is_locked() {
                // Events already queued before this activation cannot belong
                // to the request about to be issued. Drain them now so an old
                // unlock/error cannot consume this user gesture.
                while self.web_pointer_lock.event_rx.try_recv().is_ok() {}
                if self.cursor_capture == CursorCaptureState::ReleasePending {
                    self.cursor_capture = CursorCaptureState::Released;
                    window.set_cursor_visible(true);
                }
            }
        }
        if self.cursor_capture == CursorCaptureState::ReleasePending {
            return false;
        }
        match window.set_cursor_capture(CursorCaptureMode::Locked) {
            Ok(()) => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    window.set_cursor_visible(false);
                    self.cursor_capture = CursorCaptureState::CapturedFresh;
                }
                #[cfg(target_arch = "wasm32")]
                {
                    self.cursor_capture = CursorCaptureState::LockPending;
                    self.web_pointer_lock_failure_since = None;
                }
                true
            }
            Err(error) => {
                self.walk_feedback = Some(format!(
                    "Pointer lock failed; keyboard movement remains available: {error}"
                ));
                false
            }
        }
    }

    fn release_walk_cursor(&mut self, window: &dyn Window) {
        if self.cursor_capture == CursorCaptureState::Released {
            return;
        }
        match window.set_cursor_capture(CursorCaptureMode::None) {
            Ok(()) => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    window.set_cursor_visible(true);
                    self.cursor_capture = CursorCaptureState::Released;
                }
                #[cfg(target_arch = "wasm32")]
                {
                    if self.cursor_capture.is_captured() || self.web_pointer_lock.is_locked() {
                        self.cursor_capture = CursorCaptureState::ReleasePending;
                    } else {
                        // This also covers cancelling a request that had not
                        // acquired the lock yet. A late acquisition is rejected
                        // by process_web_pointer_lock_events().
                        self.cursor_capture = CursorCaptureState::Released;
                        window.set_cursor_visible(true);
                    }
                }
            }
            Err(error) => {
                if self.cursor_capture != CursorCaptureState::ReleasePending {
                    log::warn!("Walk pointer release failed and will be retried: {error}");
                }
                self.cursor_capture = CursorCaptureState::ReleasePending;
            }
        }
    }

    fn clear_scene_click(&mut self) {
        self.walk_click_origin = None;
        self.walk_click_motion = 0.0;
    }

    fn collect_scene_click(
        &mut self,
        input: &myth::resources::Input,
        enabled: bool,
        drag_threshold: f32,
    ) -> Option<Vec2> {
        use myth::resources::MouseButton;

        if !enabled {
            self.clear_scene_click();
            return None;
        }
        if let Some(tap) = input.touch_tap() {
            self.clear_scene_click();
            return (tap.max_travel() <= drag_threshold).then_some(tap.position());
        }
        if input.touch_mouse_changed_this_frame() {
            // Input still synthesizes mouse edges for legacy Orbit controls,
            // but Walk consumes the explicit touch lifecycle so a two-finger
            // gesture cannot turn its compatibility mouse-up into a scene tap.
            self.clear_scene_click();
            return None;
        }
        let mouse_position = input.mouse_position();
        if input.get_mouse_button_down(MouseButton::Left) {
            self.walk_click_origin = Some(mouse_position);
            self.walk_click_motion = 0.0;
        }
        if let Some(origin) = self.walk_click_origin
            && input.get_mouse_button(MouseButton::Left)
        {
            self.walk_click_motion = self.walk_click_motion.max(mouse_position.distance(origin));
        }
        if input.get_mouse_button_up(MouseButton::Left)
            && !input.get_mouse_button(MouseButton::Left)
        {
            let origin = self.walk_click_origin.take();
            self.walk_click_motion = self.walk_click_motion.max(input.mouse_delta().length());
            let is_click = origin.is_some() && self.walk_click_motion <= drag_threshold;
            self.walk_click_motion = 0.0;
            return is_click.then_some(mouse_position);
        }
        None
    }

    fn walk_unavailable_message(&self) -> String {
        if self.cloud_request.is_some() {
            "Collision entry is paused while the Gaussian asset is loading; Free Flight remains available."
                .to_string()
        } else if self.voxel_request.is_some() {
            "Walk collision is still loading; Free Flight remains available.".to_string()
        } else if let Some(error) = &self.collision_transform_error {
            format!(
                "Walk collision transform is incompatible ({error}); Free Flight remains available"
            )
        } else if self.voxel_collision.is_none() && self.myth_collision_walk.is_none() {
            "No collision sidecar is active; First Person uses Free Flight.".to_string()
        } else {
            "Walk collision is not ready yet; Free Flight remains available.".to_string()
        }
    }

    fn remove_collision(&mut self, assets: &AssetServer) {
        self.invalidate_navigation();
        self.detach_myth_collision();
        self.voxel_request = None;
        self.discard_pending_voxel(assets, false);
        if let Some(handle) = self.voxel_collision.take() {
            assets.voxel_collisions.remove(handle);
        }
        self.package_collision_to_world = None;
        self.current_voxel_name = None;
        self.voxel_loading_state = LoadingState::Idle;
        self.walk_ready = false;
        self.collision_transform_error = None;
        self.walk_feedback = Some("Collision removed; Free Flight remains available.".to_string());
    }

    fn camera_snapshot(&self, scene: &Scene) -> Option<CameraSnapshot> {
        let (transform, camera) = scene.main_camera_bundle()?;
        let position = transform.position;
        let rotation = transform.rotation;
        let focus_distance = (self.controls.target() - position).length().max(1.0);
        let focus = position + rotation * Vec3::NEG_Z * focus_distance;
        let projection = CameraProjectionSnapshot::from_camera(camera);
        Some(CameraSnapshot {
            position,
            rotation,
            projection,
            focus,
        })
    }

    fn export_current_camera_handoff(&mut self, snapshot: CameraSnapshot) {
        let Some(package) = self.active_package.as_ref() else {
            self.package_feedback =
                Some("Load a Myth Gaussian Package before exporting a camera view.".to_string());
            return;
        };
        let projection = match snapshot.projection {
            CameraProjectionSnapshot::Perspective {
                vertical_fov_degrees,
            } => GaussianPackageProjection::perspective(vertical_fov_degrees),
            CameraProjectionSnapshot::Orthographic { vertical_half_size } => {
                GaussianPackageProjection::orthographic(vertical_half_size)
            }
        };
        let handoff = projection
            .and_then(|projection| {
                let mut view = GaussianPackageView::new(
                    "viewer-current",
                    snapshot.position.to_array(),
                    snapshot.rotation.to_array(),
                    projection,
                )?;
                view.set_label(Some("Viewer Current Camera".to_string()))?;
                view.set_focus(Some(snapshot.focus.to_array()))?;
                GaussianPackageViewHandoff::from_package(package.document(), view)
            })
            .and_then(|handoff| handoff.to_json_pretty());
        let json = match handoff {
            Ok(json) => json,
            Err(error) => {
                self.package_feedback = Some(format!(
                    "Could not capture the current camera for authoring: {error}"
                ));
                return;
            }
        };

        let tx = self.event_tx.clone();
        self.package_feedback =
            Some("Choose where to save the camera-view authoring handoff.".to_string());
        execute_future(async move {
            let target = rfd::AsyncFileDialog::new()
                .add_filter("Myth Gaussian Camera View", &["json"])
                .set_file_name(format!(
                    "viewer-current{GAUSSIAN_PACKAGE_VIEW_HANDOFF_FILE_SUFFIX}"
                ))
                .save_file()
                .await;
            let Some(target) = target else {
                let _ = tx.send(ViewerEvent::ViewHandoffSaveFinished {
                    message: "Camera-view handoff export was cancelled.".to_string(),
                    error: false,
                });
                return;
            };
            let (message, error) = match target.write(json.as_bytes()).await {
                Ok(()) => (
                    format!(
                        "Saved camera-view handoff '{}'. Apply it with `myth-3dgs build view \
                         upsert <recipe> <handoff> --output <new-recipe> --set-default`.",
                        target.file_name()
                    ),
                    false,
                ),
                Err(error) => (
                    format!(
                        "Failed to save camera-view handoff '{}': {error}",
                        target.file_name()
                    ),
                    true,
                ),
            };
            let _ = tx.send(ViewerEvent::ViewHandoffSaveFinished { message, error });
        });
    }

    fn render_ui(
        &mut self,
        ctx: &egui::Context,
        assets: &AssetServer,
        renderer_settings: &RendererSettings,
        residency_stats: Option<GaussianResidencyStats>,
        workset_stats: Option<GaussianWorksetStats>,
        presentation_stats: Option<&myth::GaussianStreamingPresentationStats>,
        visible_workset_stats: Option<GaussianWorksetStats>,
        visible_recorder_health: Option<(u64, u64)>,
        camera_snapshot: Option<CameraSnapshot>,
    ) -> ViewerUiActions {
        let previous_preset = self.runtime_preset;
        let initial_camera_framing = self.camera_framing;
        let mut camera_action = ViewerCameraUiAction::None;
        let residency = renderer_settings.gaussian_residency;
        let workset = renderer_settings.gaussian_workset;
        let lod = renderer_settings.gaussian_lod;
        let streaming_resources = assets.gaussian_streaming_resource_policy();
        let frame_timing = self.frame_timings.summary();
        let asset_capability =
            gaussian_asset_capability_summary(assets, self.active_cloud, self.display_name());
        let view_handoff_available = self
            .active_package
            .as_ref()
            .is_some_and(|package| package.document().provenance().is_some());
        let framing_controls_enabled =
            self.showcase_frame.is_some() && self.navigation_mode == NavigationMode::Orbit;
        let available = ctx.content_rect().size();
        let panel_width = (available.x - 20.0).clamp(160.0, 390.0);
        let panel_height = (available.y - 20.0).max(120.0);

        egui::Window::new("3DGS Viewer")
            .default_pos([10.0, 10.0])
            .default_width(panel_width)
            .max_width(panel_width)
            .max_height(panel_height)
            .vscroll(true)
            .show(ctx, |ui| {
                ui.label("Bundled startup asset: examples/assets/3dgs/point_cloud.npz");
                let previous_spz_frame = self.spz_untagged_source_frame;
                egui::ComboBox::from_label("Untagged SPZ source frame")
                    .selected_text(match self.spz_untagged_source_frame {
                        SpzUntaggedSourceFrame::OfficialRub => "Official RUB",
                        SpzUntaggedSourceFrame::SplatTransformRawRdf => {
                            "SplatTransform raw RDF"
                        }
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.spz_untagged_source_frame,
                            SpzUntaggedSourceFrame::OfficialRub,
                            "Official RUB",
                        );
                        ui.selectable_value(
                            &mut self.spz_untagged_source_frame,
                            SpzUntaggedSourceFrame::SplatTransformRawRdf,
                            "SplatTransform raw RDF",
                        );
                    });
                if self.spz_untagged_source_frame != previous_spz_frame {
                    log::info!(
                        "Untagged SPZ source frame set to '{}' for subsequent loads",
                        spz_source_frame_key(self.spz_untagged_source_frame)
                    );
                }
                ui.weak("Used only when an SPZ file has no concrete coordinate-system tag.");
                if ui.button(CLOUD_PICKER_LABEL).clicked() {
                    self.open_cloud_file(assets);
                }
                Self::render_loading_state(ui, "Cloud", &self.cloud_loading_state);
                ui.label(format!("Current asset: {}", self.display_name()));
                ui.label(egui::RichText::new(&asset_capability.label).strong());
                ui.weak(asset_capability.detail);
                if let Some(timing) = frame_timing {
                    ui.label(format!(
                        "Frame time: {:.2} ms median / {:.2} ms p95 (rolling {})",
                        timing.median_ms, timing.p95_ms, FRAME_TIMING_WINDOW,
                    ));
                } else {
                    ui.weak(format!(
                        "Frame time: collecting at least {FRAME_TIMING_MIN_SAMPLES} samples..."
                    ));
                }
                ui.collapsing("Camera framing", |ui| {
                    if let Some(source) = self.framing_source {
                        ui.weak(format!("Frame source: {}.", source.label()));
                    } else {
                        ui.weak("The active asset has no reusable camera frame.");
                    }
                    egui::ComboBox::from_label("Mode")
                        .selected_text(self.camera_framing.mode.label())
                        .show_ui(ui, |ui| {
                            for mode in CameraFramingMode::ALL {
                                if mode == CameraFramingMode::Authored
                                    && self.authored_camera.is_none()
                                {
                                    ui.add_enabled_ui(false, |ui| {
                                        ui.selectable_value(
                                            &mut self.camera_framing.mode,
                                            mode,
                                            mode.label(),
                                        );
                                    });
                                } else {
                                    ui.selectable_value(
                                        &mut self.camera_framing.mode,
                                        mode,
                                        mode.label(),
                                    );
                                }
                            }
                        });
                    match self.camera_framing.mode {
                        CameraFramingMode::MetricHero => {
                            ui.add(
                                egui::Slider::new(
                                    &mut self.camera_framing.distance_meters,
                                    5.0..=250.0,
                                )
                                .text("Distance")
                                .suffix(" m"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.camera_framing.world_units_per_meter,
                                    0.01..=100.0,
                                )
                                .logarithmic(true)
                                .text("World units / m"),
                            );
                            ui.small(format!(
                                "Resolved distance: {:.2} world units",
                                self.camera_framing.distance_meters
                                    * self.camera_framing.world_units_per_meter
                            ));
                        }
                        CameraFramingMode::FitContent => {
                            ui.small("Distance follows the robust content extent.");
                        }
                        CameraFramingMode::Authored => {
                            ui.small(format!(
                                "Exact rotation and projection from {}.",
                                self.authored_camera
                                    .map_or("the authored camera", |camera| camera.source_label)
                            ));
                        }
                    }
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                framing_controls_enabled,
                                egui::Button::new("Refit camera"),
                            )
                            .clicked()
                        {
                            camera_action = ViewerCameraUiAction::Refit;
                        }
                        if ui
                            .add_enabled(
                                framing_controls_enabled && camera_snapshot.is_some(),
                                egui::Button::new("Use current view as Authored"),
                            )
                            .clicked()
                        {
                            camera_action = ViewerCameraUiAction::CaptureAuthored;
                        }
                    });
                    if self.navigation_mode != NavigationMode::Orbit {
                        ui.weak("Return to Orbit before refitting or capturing a camera.");
                    }
                    ui.small(
                        "Metric Hero matches the Gallery/LOD showcase; Fit Content follows the robust frame.",
                    );
                    if let Some(message) = &self.camera_framing_feedback {
                        ui.label(message);
                    }
                });
                if let Some(snapshot) = assets.myth_gaussian_stream_snapshot(self.active_cloud) {
                    let stats = snapshot.stats();
                    let telemetry = mgs_viewer_telemetry(
                        self.active_cloud,
                        &snapshot,
                        presentation_stats,
                    );
                    ui.label(format!(
                        "MGS: {} ready pages / {} MiB CPU cache",
                        snapshot.ready_pages().len(),
                        bytes_to_mib(stats.cache_bytes),
                    ));
                    let cpu_work = if telemetry.cpu_demand_work() {
                        "working"
                    } else {
                        "idle"
                    };
                    ui.label(format!(
                        "CPU demand: {cpu_work} · {} live / {} queued / {} in-flight / {} ready / {} failed",
                        telemetry.live_demands,
                        telemetry.queued_demands,
                        telemetry.in_flight_demands,
                        telemetry.cpu_ready_demands,
                        telemetry.failed_demands,
                    ));
                    ui.label(format!(
                        "GPU presentation: {}",
                        telemetry.presentation.phase.label()
                    ));
                    ui.label(format!(
                        "Regions: {} demanded / {} CPU-ready / {} GPU-resident / {} drawn",
                        telemetry.presentation.demanded_regions,
                        telemetry.presentation.cpu_ready_regions,
                        telemetry.presentation.gpu_resident_regions,
                        telemetry.presentation.draw_submitted_regions,
                    ));
                    match telemetry.presentation.first_draw_submitted_frame {
                        Some(first_draw) => ui.weak(format!(
                            "First draw submitted at renderer frame {first_draw}; latest submitted view {} selected {} splats.",
                            telemetry
                                .presentation
                                .presentation_submitted_frame
                                .map_or_else(|| "n/a".to_string(), |frame| frame.to_string()),
                            format_splat_count(telemetry.presentation.submitted_selected_splats),
                        )),
                        None => ui.weak(
                            "The latest submitted presentation has not recorded a first draw for any currently demanded Region.",
                        ),
                    };
                    ui.label(format!(
                        "Decoded cache: {}",
                        format_byte_size(stats.decoded_cache_bytes),
                    ));
                    ui.label(format!(
                        "Packed metadata / full-response cache: {} / {}",
                        format_byte_size(stats.packed_metadata_bytes),
                        format_byte_size(stats.full_response_cache_bytes),
                    ));
                    ui.label(format!(
                        "Decoded / full-response evictions: {} / {}",
                        stats.evictions, stats.full_response_evictions,
                    ));
                    if telemetry.cpu_demand_work()
                        && telemetry.presentation.first_draw_submitted_frame.is_none()
                    {
                        ui.weak(
                            "CPU transport/decode is preparing immutable Representation demands; partial closures are never activated.",
                        );
                    } else if telemetry.presentation.recovering() {
                        ui.weak(
                            "Recovering: a complete resident fallback may remain visible while the renderer atomically restores an evicted closure.",
                        );
                    } else if telemetry.presentation.refining() {
                        ui.weak(
                            "Refining: a first draw is already submitted while one or more demanded Regions still differ from their desired GPU-resident LOD.",
                        );
                    } else if telemetry.presentation.lod_settled() {
                        ui.weak(
                            "LOD settled: every demanded Region has its desired Representation active and GPU-resident. Single-level/LOD0 sources settle here immediately after first draw.",
                        );
                    }
                } else if let Some(snapshot) = assets.streamed_sog_snapshot(self.active_cloud) {
                    let stats = snapshot.stats();
                    let presentation = streaming_presentation_telemetry(
                        self.active_cloud,
                        snapshot.source_identity(),
                        myth::GaussianStreamingSourceKind::StreamedSog,
                        presentation_stats,
                    );
                    let cpu_transport_work = stats.queued != 0 || stats.loading != 0;
                    ui.label(format!(
                        "Streamed SOG: {} ready chunks / {} MiB CPU cache",
                        stats.ready,
                        bytes_to_mib(stats.cache_bytes),
                    ));
                    ui.label(format!(
                        "CPU transport: {} · {} queued / {} loading / {} ready / {} failed",
                        if cpu_transport_work { "working" } else { "idle" },
                        stats.queued,
                        stats.loading,
                        stats.ready,
                        stats.failed,
                    ));
                    ui.label(format!(
                        "GPU presentation: {}",
                        presentation.phase.label()
                    ));
                    ui.label(format!(
                        "Regions: {} demanded / {} CPU-ready / {} GPU-resident / {} drawn",
                        presentation.demanded_regions,
                        presentation.cpu_ready_regions,
                        presentation.gpu_resident_regions,
                        presentation.draw_submitted_regions,
                    ));
                    match presentation.first_draw_submitted_frame {
                        Some(first_draw) => ui.weak(format!(
                            "First draw submitted at renderer frame {first_draw}; latest submitted view {} selected {} splats.",
                            presentation
                                .presentation_submitted_frame
                                .map_or_else(|| "n/a".to_string(), |frame| frame.to_string()),
                            format_splat_count(presentation.submitted_selected_splats),
                        )),
                        None => ui.weak(
                            "The latest submitted presentation has not recorded a first draw for any currently demanded Region.",
                        ),
                    };
                    ui.label(format!(
                        "Transport requests / retries / evictions: {} / {} / {}",
                        stats.requested, stats.retries, stats.evictions,
                    ));
                    if cpu_transport_work && presentation.first_draw_submitted_frame.is_none() {
                        ui.weak(
                            "CPU transport/decode is preparing visible SOG chunks for renderer submission.",
                        );
                    } else if presentation.recovering() {
                        ui.weak(
                            "Recovering: a complete resident fallback may remain visible while the renderer atomically restores an evicted closure.",
                        );
                    } else if presentation.refining() {
                        ui.weak(
                            "Refining: a first draw is already submitted while one or more demanded Regions still differ from their desired GPU-resident LOD.",
                        );
                    } else if presentation.lod_settled() {
                        ui.weak(
                            "LOD settled: every demanded Region has its desired Representation active and GPU-resident. Single-level sources settle here immediately after first draw.",
                        );
                    }
                }
                if ui
                    .add_enabled(
                        camera_snapshot.is_some() && view_handoff_available,
                        egui::Button::new("Export Current Camera for Authoring..."),
                    )
                    .clicked()
                    && let Some(snapshot) = camera_snapshot
                {
                    self.export_current_camera_handoff(snapshot);
                }
                ui.weak(
                    "Available for a loaded Package with build provenance. The Viewer exports a \
                     strict camera-view handoff; myth-3dgs checks its provenance/recipe binding \
                     and writes a new Build Recipe.",
                );
                if let Some(message) = &self.package_feedback {
                    ui.label(message);
                }

                ui.separator();
                egui::ComboBox::from_label("Runtime preset")
                    .selected_text(self.runtime_preset.to_string())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.runtime_preset,
                            GaussianRuntimePreset::Performance,
                            "Performance",
                        );
                        ui.selectable_value(
                            &mut self.runtime_preset,
                            GaussianRuntimePreset::Balanced,
                            "Balanced",
                        );
                        ui.selectable_value(
                            &mut self.runtime_preset,
                            GaussianRuntimePreset::Quality,
                            "Quality",
                        );
                    });
                ui.weak(runtime_preset_description(self.runtime_preset));
                ui.label(format!(
                    "Workset strategy: {}",
                    budget_strategy_label(workset.budget_strategy)
                ));
                ui.weak(budget_strategy_description(workset.budget_strategy));
                ui.label(format!(
                    "GPU source / upload: {} MiB / {} MiB per frame",
                    bytes_to_mib(residency.gpu_source_budget_bytes),
                    bytes_to_mib(residency.upload_budget_bytes_per_frame),
                ));
                ui.label(format!(
                    "Workset / MGS cache / SSOG cache: {} splats / {} MiB / {} MiB",
                    format_splat_count(workset.max_active_splats),
                    bytes_to_mib(streaming_resources.mgs.cpu_cache_budget_bytes),
                    bytes_to_mib(streaming_resources.streamed_sog.cpu_cache_budget_bytes),
                ));
                let scene_budget = if lod.scene_splat_budget == 0 {
                    "device-derived".to_string()
                } else {
                    format_splat_count(lod.scene_splat_budget)
                };
                ui.label(format!(
                    "Pre-cull scene cap / SSOG chunk jobs: {scene_budget} / {}",
                    streaming_resources
                        .streamed_sog
                        .max_concurrent_chunk_requests,
                ));
                ui.label(format!(
                    "LOD target / fallback bands: {:.2} px / {:.2} × {:.2}",
                    lod.target_error_pixels,
                    lod.fallback_lod_base_distance,
                    lod.fallback_lod_multiplier,
                ));
                if let Some(stats) = workset_stats
                    && stats.capacity_splats() > 0
                {
                    render_work_funnel(
                        ui,
                        stats,
                        visible_workset_stats,
                        visible_recorder_health,
                        workset.budget_strategy,
                    );
                }
                if let Some(stats) = residency_stats {
                    let suffix = if stats.over_budget() {
                        " (protected workset exceeds soft budget)"
                    } else {
                        ""
                    };
                    ui.label(format!(
                        "Resident Gaussian source: {} MiB{suffix}",
                        bytes_to_mib(stats.resident_source_bytes()),
                    ));
                }

                ui.separator();
                if ui
                    .button("Open matching .voxel.json / .voxel.zip...")
                    .clicked()
                {
                    self.open_voxel_file(assets);
                }
                Self::render_loading_state(ui, "Collision", &self.voxel_loading_state);
                if let Some(name) = self.current_voxel_name.clone() {
                    ui.horizontal(|ui| {
                        ui.label(format!("Active collision: {name}"));
                        if ui.small_button("Remove").clicked() {
                            self.remove_collision(assets);
                        }
                    });
                } else {
                    ui.label("Active collision: none");
                }
                if let Some(error) = &self.collision_transform_error {
                    ui.colored_label(
                        egui::Color32::RED,
                        format!("Collision transform rejected: {error}"),
                    );
                }

                ui.separator();
                ui.label(format!(
                    "Scene click mode: {}",
                    self.scene_click_mode_label()
                ));
                match self.scene_click_mode() {
                    SceneClickMode::VisualSelection => {
                        ui.label(
                            "Click selects the rendered Gaussian surface; it does not move First Person.",
                        );
                        ui.label(
                            "Coverage is Gaussian-only: opaque meshes can occlude a hit but are not returned yet.",
                        );
                    }
                    SceneClickMode::WalkSpawn | SceneClickMode::WalkTarget => {
                        if self.voxel_collision.is_some() {
                            ui.label("Clicks query the matching resident collision sidecar.");
                        } else {
                            ui.label(
                                "Rendered Gaussian depth selects only a candidate; authenticated MCS coverage remains the collision authority.",
                            );
                        }
                    }
                    SceneClickMode::Disabled => {
                        ui.label("Release Direct mode to restore selection or collision target clicks.");
                    }
                }
                if self.visual_pick_request.is_some() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(if self.mcs_walk_visual_pick_action.is_some() {
                            "Resolving rendered surface candidate for MCS navigation..."
                        } else {
                            "Resolving visual selection..."
                        });
                    });
                }
                if let Some(hit) = self.selected_visual_hit {
                    ui.label(format!(
                        "Selected {:?} node {:?} at ({:.3}, {:.3}, {:.3}), {:?}",
                        hit.domain,
                        hit.node,
                        hit.world_position.x,
                        hit.world_position.y,
                        hit.world_position.z,
                        hit.quality,
                    ));
                }
                if let Some(message) = &self.visual_selection_feedback {
                    ui.label(message);
                }

                ui.separator();
                ui.label(format!("Navigation: {}", self.navigation_label()));
                match self.navigation_mode {
                    NavigationMode::Orbit => {
                        if ui.button("Enter First Person (Tab)").clicked() {
                            self.pending_navigation_action = Some(NavigationAction::Toggle);
                        }
                        if ui
                            .add_enabled(
                                self.walk_ready,
                                egui::Button::new("Choose Walk spawn on surface"),
                            )
                            .clicked()
                        {
                            self.pending_navigation_action = Some(NavigationAction::PickSpawn);
                        }
                        if self.pick_spawn_active && ui.button("Cancel spawn selection").clicked() {
                            self.pick_spawn_active = false;
                            self.cancel_myth_collision_request();
                            self.clear_scene_click();
                        }
                    }
                    NavigationMode::Walk => {
                        if ui.button("Return to Orbit (Tab)").clicked() {
                            self.pending_navigation_action = Some(NavigationAction::Toggle);
                        }
                        let constraint = self
                            .walk_controls
                            .as_ref()
                            .map(WalkControls::constraint);
                        let toggle_label = match constraint {
                            Some(FirstPersonConstraint::Collision) => Some("Enable No-clip (N)"),
                            Some(FirstPersonConstraint::FreeFlight) => {
                                Some("Try enabling collision (N)")
                            }
                            None => None,
                        };
                        if toggle_label.is_some_and(|label| ui.button(label).clicked()) {
                            self.pending_navigation_action =
                                Some(NavigationAction::ToggleCollision);
                        }
                        if constraint == Some(FirstPersonConstraint::FreeFlight)
                            && ui.button("Return to safe spawn + collision").clicked()
                        {
                            self.pending_navigation_action =
                                Some(NavigationAction::ReturnToCollisionSpawn);
                        }
                    }
                }

                if let Some(message) = &self.walk_feedback {
                    ui.label(message);
                } else if !self.walk_ready {
                    ui.label(self.walk_unavailable_message());
                }

                ui.separator();
                match self.navigation_mode {
                    NavigationMode::Orbit => {
                        if camera_snapshot.is_some_and(|snapshot| {
                            matches!(
                                snapshot.projection,
                                CameraProjectionSnapshot::Orthographic { .. }
                            )
                        }) {
                            ui.label(
                                "Orbit: drag to rotate or pan. Wheel zoom is disabled for orthographic views.",
                            );
                        } else {
                            ui.label("Orbit: drag mouse; zoom with wheel / touchpad.");
                        }
                        if self.pick_spawn_active {
                            ui.label("Click a collision surface to enter Walk there; Escape cancels.");
                        }
                    }
                    NavigationMode::Walk => {
                        match self.walk_controls.as_ref().map(WalkControls::constraint) {
                            Some(FirstPersonConstraint::Collision) => {
                                ui.label("Point-and-Go: left click a collision surface.");
                                ui.label(
                                    "WASD moves continuously; Space jumps; Shift/Ctrl changes speed.",
                                );
                                ui.label(
                                    "Hold right mouse: Direct look; release: Point-and-Go.",
                                );
                            }
                            Some(FirstPersonConstraint::FreeFlight) => {
                                ui.label("No-clip: collision, gravity, and Point-and-Go are disabled.");
                                ui.label(
                                    "Hold right mouse: WASD moves; Space/Q rises/falls; Shift/Ctrl changes speed.",
                                );
                                ui.label(
                                    "Release right mouse to stop movement and restore Gaussian selection.",
                                );
                            }
                            None => {}
                        }
                        ui.label("N: toggle collision. Escape: release Direct mode.");
                        ui.label(
                            "R: reset to the session spawn and its saved collision mode. Tab: return to Orbit.",
                        );
                    }
                }

                #[cfg(not(target_arch = "wasm32"))]
                ui.label("Drop a Gaussian asset, Package, .mgs, .myth-gaussian-stream.json, or voxel sidecar into the window.");
                #[cfg(target_arch = "wasm32")]
                {
                    ui.label(
                        "URL launch: prefer #content=<percent-encoded asset URL>&voxel=<percent-encoded sidecar URL>. The page-query form is only suitable for asset URLs without their own query or fragment.",
                    );
                    ui.label(
                        "Untagged SPZ: &spz-frame=official-rub (default) or splat-transform-raw-rdf.",
                    );
                    ui.label(
                        "URL sidecars accept .voxel.json/.voxel.bin pairs or .voxel.zip; the browser file picker remains ZIP-only.",
                    );
                    ui.label(
                        "Loose .myth-gaussian.json packages must be served by URL so sibling resources remain resolvable; browser-picked package JSON is rejected explicitly.",
                    );
                    ui.label(
                        "Loose .myth-gaussian-stream.json must also be served by URL; browser-picked manifests are rejected explicitly.",
                    );
                    ui.label(
                        "For browser-picked .mgs, serve the packed stream by URL so the runtime can use its bounded Range transport.",
                    );
                }
            });

        if self.camera_framing != initial_camera_framing
            && framing_controls_enabled
            && camera_action == ViewerCameraUiAction::None
        {
            camera_action = ViewerCameraUiAction::Refit;
        }
        ViewerUiActions {
            runtime_preset_changed: self.runtime_preset != previous_preset,
            camera: camera_action,
        }
    }

    fn render_loading_state(ui: &mut egui::Ui, label: &str, state: &LoadingState) {
        match state {
            LoadingState::Idle => {}
            LoadingState::Loading(name) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(format!("{label}: loading {name}..."));
                });
            }
            LoadingState::Error(error) => {
                ui.colored_label(egui::Color32::RED, error);
            }
        }
    }

    fn open_cloud_file(&mut self, assets: &AssetServer) {
        let request_id = self.start_cloud_request(assets, "file selection".to_string());
        let spz_untagged_source_frame = self.spz_untagged_source_frame;
        let tx = self.event_tx.clone();
        execute_future(async move {
            let file = rfd::AsyncFileDialog::new()
                .add_filter("3D Gaussian Splatting", CLOUD_FILTER_EXTENSIONS)
                .pick_file()
                .await;
            let Some(file_handle) = file else {
                let _ = tx.send(ViewerEvent::CloudCancelled { request_id });
                return;
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = tx.send(ViewerEvent::CloudPathSelected {
                    request_id,
                    path: file_handle.path().to_path_buf(),
                    spz_untagged_source_frame,
                });
            }
            #[cfg(target_arch = "wasm32")]
            {
                let name = file_handle.file_name();
                let data = file_handle.read().await;
                let _ = tx.send(ViewerEvent::CloudBytesSelected {
                    request_id,
                    name,
                    data,
                    spz_untagged_source_frame,
                });
            }
        });
    }

    fn open_voxel_file(&mut self, assets: &AssetServer) {
        let request = self.start_voxel_request(assets, "file selection".to_string());
        let tx = self.event_tx.clone();
        execute_future(async move {
            let file = rfd::AsyncFileDialog::new()
                .add_filter("Voxel collision", VOXEL_FILTER_EXTENSIONS)
                .pick_file()
                .await;
            let Some(file_handle) = file else {
                let _ = tx.send(ViewerEvent::VoxelCancelled { request });
                return;
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = tx.send(ViewerEvent::VoxelPathSelected {
                    request,
                    path: file_handle.path().to_path_buf(),
                });
            }
            #[cfg(target_arch = "wasm32")]
            {
                let name = file_handle.file_name();
                let data = file_handle.read().await;
                let _ = tx.send(ViewerEvent::VoxelBytesSelected {
                    request,
                    name,
                    data,
                });
            }
        });
    }

    fn handle_drag_and_drop(&mut self, ctx: &egui::Context, assets: &AssetServer) {
        if ctx.input(|input| !input.raw.hovered_files.is_empty()) {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("gaussian_asset_drop_overlay"),
            ));
            let screen_rect = ctx.content_rect();
            painter.rect_filled(screen_rect, 0.0, egui::Color32::from_black_alpha(120));
            painter.text(
                screen_rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop a Gaussian asset, Myth Package/MGS, or voxel collision sidecar",
                egui::FontId::proportional(28.0),
                egui::Color32::WHITE,
            );
        }

        let mut dropped_files = ctx.input(|input| input.raw.dropped_files.clone());
        // Apply a cloud selection before its explicitly dropped sidecar so the
        // successful cloud replacement cannot invalidate the new collision.
        dropped_files.sort_by_key(|file| {
            let name = file
                .path
                .as_ref()
                .and_then(|path| path.file_name())
                .map_or_else(
                    || file.name.clone(),
                    |name| name.to_string_lossy().into_owned(),
                );
            is_voxel_name(&name)
        });
        for file in dropped_files {
            self.process_dropped_file(&file, assets);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn process_dropped_file(&mut self, file: &egui::DroppedFile, assets: &AssetServer) {
        if let Some(path) = &file.path {
            self.queue_asset_from_path(path, assets);
        } else {
            self.cloud_loading_state =
                LoadingState::Error("Dropped file did not include a filesystem path.".to_string());
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn process_dropped_file(&mut self, file: &egui::DroppedFile, assets: &AssetServer) {
        if let Some(bytes) = &file.bytes {
            let name = if file.name.is_empty() {
                "dropped_asset".to_string()
            } else {
                file.name.clone()
            };
            let tx = self.event_tx.clone();
            let assets = assets.clone();
            let data = bytes.to_vec();
            if is_voxel_name(&name) || is_voxel_binary_name(&name) {
                let request = self.start_voxel_request(&assets, name.clone());
                execute_future(async move {
                    send_voxel_from_bytes(name, data, &assets, &tx, request);
                });
            } else {
                let request_id = self.start_cloud_request(&assets, name.clone());
                let spz_untagged_source_frame = self.spz_untagged_source_frame;
                execute_future(async move {
                    send_cloud_from_bytes(
                        name,
                        data,
                        &assets,
                        &tx,
                        request_id,
                        spz_untagged_source_frame,
                    );
                });
            }
        } else {
            self.cloud_loading_state = LoadingState::Error(
                "Dropped file did not include browser-readable bytes.".to_string(),
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn queue_asset_from_path(&mut self, path: &Path, assets: &AssetServer) {
        let name = display_name_from_path(path);
        if is_voxel_name(&name) {
            let request = self.start_voxel_request(assets, name.clone());
            let handle = assets.load_voxel_collision(path.to_path_buf());
            self.begin_loading_voxel(assets, request, name, handle);
        } else if is_voxel_binary_name(&name) {
            self.walk_feedback = Some(
                "The .voxel.bin companion is resolved through its .voxel.json; drop the JSON file instead."
                    .to_string(),
            );
        } else if is_package_name(&name) {
            let request_id = self.start_cloud_request(assets, name.clone());
            queue_package_source(
                path.to_string_lossy().into_owned(),
                name,
                assets.clone(),
                self.event_tx.clone(),
                request_id,
            );
        } else if is_mgs_name(&name) {
            let request_id = self.start_cloud_request(assets, name.clone());
            queue_mgs_source(
                path.to_string_lossy().into_owned(),
                name,
                assets.clone(),
                self.event_tx.clone(),
                request_id,
            );
        } else if let Some(format) = CloudFormat::from_path(path) {
            let request_id = self.start_cloud_request(assets, name.clone());
            let handle = format.load_from_source(
                assets,
                path.to_string_lossy().to_string(),
                self.spz_untagged_source_frame,
            );
            self.begin_loading_cloud(assets, request_id, name, handle);
        } else {
            self.cloud_loading_state =
                LoadingState::Error(format!("Unsupported file type: {}", path.display()));
        }
    }
}

fn walk_query_is_usable(query: &TransformedCollision<'_, VoxelCollisionAsset>) -> bool {
    let descriptor = query.local_query().descriptor();
    if descriptor.node_count == 0 {
        return false;
    }

    // Exercise one real tree lookup after the asset and transform validators
    // have succeeded. This keeps `walk_ready` stronger than decode completion:
    // an empty collision tree is a valid container, but cannot support Walk.
    let local_probe = descriptor.grid_bounds.center();
    let world_probe = query.local_to_world().transform_point3(local_probe);
    let _ = query.is_solid_at(world_probe);
    true
}

fn source_filename(source: &str) -> &str {
    let path = if cfg!(target_arch = "wasm32")
        || source.starts_with("http://")
        || source.starts_with("https://")
    {
        source.split(['?', '#']).next().unwrap_or(source)
    } else {
        source
    };
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

#[cfg(target_arch = "wasm32")]
fn web_source_display(source: &str) -> String {
    asset_source_for_log(source)
}

fn is_voxel_name(name: &str) -> bool {
    let lower = source_filename(name).to_ascii_lowercase();
    lower.ends_with(".voxel.json") || lower.ends_with(".voxel.zip")
}

fn is_voxel_binary_name(name: &str) -> bool {
    source_filename(name)
        .to_ascii_lowercase()
        .ends_with(".voxel.bin")
}

fn is_package_name(name: impl AsRef<str>) -> bool {
    source_filename(name.as_ref())
        .to_ascii_lowercase()
        .ends_with(myth::GAUSSIAN_PACKAGE_FILE_SUFFIX)
}

fn is_loose_mgs_name(name: impl AsRef<str>) -> bool {
    source_filename(name.as_ref())
        .to_ascii_lowercase()
        .ends_with(MGS_LOOSE_FILE_SUFFIX)
}

fn is_packed_mgs_name(name: impl AsRef<str>) -> bool {
    source_filename(name.as_ref())
        .to_ascii_lowercase()
        .ends_with(MGS_PACKED_FILE_SUFFIX)
}

fn is_mgs_name(name: impl AsRef<str>) -> bool {
    is_loose_mgs_name(name.as_ref()) || is_packed_mgs_name(name)
}

fn package_transform_affine(transform: GaussianPackageTransform) -> Affine3A {
    Affine3A::from_scale_rotation_translation(
        Vec3::from_array(transform.scale()),
        Quat::from_array(transform.rotation()),
        Vec3::from_array(transform.translation()),
    )
}

fn apply_node_package_transform(
    scene: &mut Scene,
    node: NodeHandle,
    transform: GaussianPackageTransform,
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

fn queue_package_source(
    source: String,
    name: String,
    assets: AssetServer,
    tx: Sender<ViewerEvent>,
    request_id: u64,
) {
    execute_future(async move {
        match assets.load_gaussian_package_async(source).await {
            Ok(package) => {
                let _ = tx.send(ViewerEvent::PackageLoaded {
                    request_id,
                    name,
                    package,
                });
            }
            Err(error) => {
                let _ = tx.send(ViewerEvent::PackageLoadError {
                    request_id,
                    error: format!("Failed to load Gaussian package '{name}': {error}"),
                });
            }
        }
    });
}

fn queue_mgs_source(
    source: String,
    name: String,
    assets: AssetServer,
    tx: Sender<ViewerEvent>,
    request_id: u64,
) {
    execute_future(async move {
        match assets.load_myth_gaussian_stream_async(source).await {
            Ok(handle) => {
                let _ = tx.send(ViewerEvent::CloudQueued {
                    request_id,
                    name,
                    handle,
                });
            }
            Err(error) => {
                let _ = tx.send(ViewerEvent::CloudLoadError {
                    request_id,
                    error: format!("Failed to load Myth Gaussian Stream '{name}': {error}"),
                });
            }
        }
    });
}

#[cfg(target_arch = "wasm32")]
fn normalize_voxel_source(mut source: String) -> Result<String, String> {
    if is_voxel_name(&source) {
        return Ok(source);
    }
    if !is_voxel_binary_name(&source) {
        return Err(format!(
            "voxel must end in .voxel.json, .voxel.bin, or .voxel.zip: {}",
            web_source_display(&source)
        ));
    }

    // A voxel binary has no descriptor of its own. Treating a BIN URL as the
    // pair's identity lets the bounded loader fetch the same-stem JSON first,
    // validate its declared sizes, then stream the BIN into final form.
    let path_end = source.find(['?', '#']).unwrap_or(source.len());
    let suffix_start = path_end
        .checked_sub(".voxel.bin".len())
        .expect("is_voxel_binary_name proved the suffix exists");
    source.replace_range(suffix_start..path_end, ".voxel.json");
    Ok(source)
}

#[cfg(target_arch = "wasm32")]
struct WebLaunchSources {
    content: Option<String>,
    voxel: Option<String>,
    spz_frame: SpzUntaggedSourceFrame,
}

#[cfg(target_arch = "wasm32")]
fn web_launch_sources() -> Result<WebLaunchSources, String> {
    let location = web_sys::window()
        .ok_or_else(|| "browser window is unavailable".to_string())?
        .location();
    let search = location
        .search()
        .map_err(|error| format!("failed to read viewer URL query: {error:?}"))?;
    let hash = location
        .hash()
        .map_err(|error| format!("failed to read viewer URL fragment: {error:?}"))?;
    let href = location
        .href()
        .map_err(|error| format!("failed to read viewer URL: {error:?}"))?;
    let fragment_params =
        web_sys::UrlSearchParams::new_with_str(hash.strip_prefix('#').unwrap_or(&hash))
            .map_err(|error| format!("failed to parse viewer URL fragment: {error:?}"))?;
    let query_params = web_sys::UrlSearchParams::new_with_str(&search)
        .map_err(|error| format!("failed to parse viewer URL query: {error:?}"))?;
    let non_empty = |params: &web_sys::UrlSearchParams, name: &str| {
        params.get(name).filter(|value| !value.trim().is_empty())
    };
    let fragment_content = non_empty(&fragment_params, "content");
    let fragment_voxel = non_empty(&fragment_params, "voxel");
    // Unlike optional asset URLs, a present policy value must be explicit:
    // an empty/whitespace value is invalid instead of silently selecting the
    // default frame.
    let fragment_spz_frame = fragment_params.get("spz-frame");
    let from_query =
        fragment_content.is_none() && fragment_voxel.is_none() && fragment_spz_frame.is_none();
    let (content, voxel, spz_frame) = if from_query {
        (
            non_empty(&query_params, "content"),
            non_empty(&query_params, "voxel"),
            query_params.get("spz-frame"),
        )
    } else {
        (fragment_content, fragment_voxel, fragment_spz_frame)
    };
    let spz_frame = match spz_frame.as_deref() {
        None | Some("official-rub") => SpzUntaggedSourceFrame::OfficialRub,
        Some("splat-transform-raw-rdf") => SpzUntaggedSourceFrame::SplatTransformRawRdf,
        Some(value) => {
            return Err(format!(
                "invalid spz-frame '{value}'; expected official-rub or splat-transform-raw-rdf"
            ));
        }
    };
    let validate = |name: &str,
                    source: Option<String>|
     -> std::result::Result<Option<String>, String> {
        source
                .map(|source| {
                    if from_query && source.contains(['?', '#']) {
                        return Err(format!(
                            "page-query {name} cannot contain an asset query or fragment; use the URL-fragment launch form for signed sources"
                        ));
                    }
                    validate_http_asset_source(&source, &href)
                        .map_err(|error| format!("invalid {name} asset URL: {error}"))?;
                    Ok(source)
                })
                .transpose()
    };
    Ok(WebLaunchSources {
        content: validate("content", content)?,
        voxel: validate("voxel", voxel)?,
        spz_frame,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn display_name_from_path(path: &Path) -> String {
    path.file_name().map_or_else(
        || "asset".to_string(),
        |name| name.to_string_lossy().to_string(),
    )
}

#[cfg(target_arch = "wasm32")]
fn send_cloud_from_bytes(
    name: String,
    data: Vec<u8>,
    assets: &AssetServer,
    tx: &Sender<ViewerEvent>,
    request_id: u64,
    spz_untagged_source_frame: SpzUntaggedSourceFrame,
) {
    if is_package_name(&name) {
        let _ = tx.send(ViewerEvent::CloudLoadError {
            request_id,
            error: format!(
                "Browser-picked loose package '{name}' cannot resolve its declared sibling resources. Serve the package directory over HTTP and launch it with #content=<percent-encoded package URL>. The page-query form is only suitable when that URL has no query or fragment."
            ),
        });
        return;
    }
    if is_loose_mgs_name(&name) {
        let _ = tx.send(ViewerEvent::CloudLoadError {
            request_id,
            error: format!(
                "Browser-picked loose Myth Gaussian Stream '{name}' cannot resolve its declared sibling resources. Serve the stream directory over HTTP and launch it with #content=<percent-encoded manifest URL>. The page-query form is only suitable when that URL has no query or fragment."
            ),
        });
        return;
    }
    if is_packed_mgs_name(&name) {
        let _ = tx.send(ViewerEvent::CloudLoadError {
            request_id,
            error: format!(
                "Browser-picked packed Myth Gaussian Stream '{name}' is not supported by this Viewer. Serve the .mgs file over HTTP and launch it with #content=<percent-encoded MGS URL>. The page-query form is only suitable when that URL has no query or fragment."
            ),
        });
        return;
    }
    let Some(format) = CloudFormat::from_name(&name) else {
        let _ = tx.send(ViewerEvent::CloudLoadError {
            request_id,
            error: format!("Unsupported Gaussian file type: {name}"),
        });
        return;
    };
    if matches!(format, CloudFormat::Spz) {
        log_spz_source_frame(&name, spz_untagged_source_frame);
    }
    match format.load_from_bytes(assets, data, spz_untagged_source_frame) {
        Ok(handle) => {
            let _ = tx.send(ViewerEvent::CloudQueued {
                request_id,
                name,
                handle,
            });
        }
        Err(error) => {
            let _ = tx.send(ViewerEvent::CloudLoadError {
                request_id,
                error: format!("Failed to load '{name}': {error}"),
            });
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn send_voxel_from_bytes(
    name: String,
    data: Vec<u8>,
    assets: &AssetServer,
    tx: &Sender<ViewerEvent>,
    request: VoxelRequest,
) {
    if !name.to_ascii_lowercase().ends_with(".voxel.zip") {
        let _ = tx.send(ViewerEvent::VoxelLoadError {
            request,
            error: format!(
                "Web loading cannot resolve the .voxel.bin sibling for '{name}'; choose a self-contained .voxel.zip archive"
            ),
        });
        return;
    }
    match myth::decode_voxel_collision_archive(Cursor::new(data)) {
        Ok(collision) => {
            let handle = assets.voxel_collisions.add(collision);
            let _ = tx.send(ViewerEvent::VoxelQueued {
                request,
                name,
                handle,
            });
        }
        Err(error) => {
            let _ = tx.send(ViewerEvent::VoxelLoadError {
                request,
                error: format!("Failed to load '{name}': {error}"),
            });
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn execute_future<F: std::future::Future<Output = ()> + Send + 'static>(future: F) {
    tokio::spawn(future);
}

#[cfg(target_arch = "wasm32")]
fn execute_future<F: std::future::Future<Output = ()> + 'static>(future: F) {
    wasm_bindgen_futures::spawn_local(future);
}

#[cfg(test)]
mod viewer_framing_tests {
    use super::*;

    #[test]
    fn package_transform_moves_robust_target_and_uses_largest_axis_scale() {
        let frame = ShowcaseFrame {
            target: Vec3::new(1.0, 2.0, 3.0),
            presentation_radius: 2.0,
            focus_radius: 3.0,
            root_cover_radius: 4.0,
            reveal_end_radius: 5.0,
        };
        let transform = Affine3A::from_scale_rotation_translation(
            Vec3::new(2.0, 3.0, 4.0),
            Quat::from_rotation_y(0.7),
            Vec3::new(10.0, 20.0, 30.0),
        );

        let transformed = transform_showcase_frame(frame, transform).unwrap();

        assert_eq!(transformed.target, transform.transform_point3(frame.target));
        assert_eq!(transformed.presentation_radius, 8.0);
        assert_eq!(transformed.focus_radius, 12.0);
        assert_eq!(transformed.root_cover_radius, 16.0);
        assert_eq!(transformed.reveal_end_radius, 20.0);
    }

    #[test]
    fn viewer_defaults_to_the_shared_metric_hero_framing() {
        let framing = CameraFraming::default();

        assert_eq!(framing.mode, CameraFramingMode::MetricHero);
        assert_eq!(framing.distance_meters, 55.0);
        assert_eq!(framing.world_units_per_meter, 1.0);
    }

    #[test]
    fn orthographic_authored_camera_keeps_exact_projection_and_rotation() {
        let snapshot = CameraSnapshot {
            position: Vec3::new(2.0, 3.0, 4.0),
            rotation: Quat::from_rotation_x(0.25),
            projection: CameraProjectionSnapshot::Orthographic {
                vertical_half_size: 7.5,
            },
            focus: Vec3::new(0.0, 1.0, 0.0),
        };

        let authored = ViewerAuthoredCamera::from_snapshot(snapshot, 0.8, "test");

        assert_eq!(authored.snapshot.rotation, snapshot.rotation);
        assert_eq!(authored.placement.home, snapshot.position);
        assert_eq!(authored.placement.target, snapshot.focus);
        assert_eq!(authored.placement.fov_radians, 0.8);
        assert!(matches!(
            authored.snapshot.projection,
            CameraProjectionSnapshot::Orthographic {
                vertical_half_size: 7.5
            }
        ));
    }

    #[test]
    fn walk_uses_perspective_and_restores_exact_authored_orthographic_projection() {
        let mut camera = Camera::new_orthographic(7.5, 16.0 / 9.0, 0.1, 1_000.0);
        let orbit_projection = CameraProjectionSnapshot::from_camera(&camera);

        apply_walk_projection(&mut camera);

        assert!(matches!(
            camera.projection_type(),
            ProjectionType::Perspective
        ));
        assert!((camera.fov() - WALK_FOV).abs() <= f32::EPSILON);

        orbit_projection.apply_to(&mut camera);

        assert!(matches!(
            camera.projection_type(),
            ProjectionType::Orthographic
        ));
        assert!((camera.ortho_size() - 7.5).abs() <= f32::EPSILON);
    }

    #[test]
    fn authored_roll_survives_idle_scene_updates_until_real_orbit_input() {
        let mut scene = Scene::new();
        let camera = scene.add_camera(Camera::new_perspective(45.0, 16.0 / 9.0, 0.1));
        scene.active_camera = Some(camera);
        let position = Vec3::new(0.0, 0.0, 5.0);
        let authored_rotation = Quat::from_rotation_z(0.45);
        scene
            .edit_node(camera)
            .set_position_vec(position)
            .set_rotation(authored_rotation);
        let mut controls = OrbitControls::new(position, Vec3::ZERO);
        let mut preserve_exact_pose = true;
        let mut input = myth::resources::Input::new();
        input.inject_resize(1_280, 720);

        assert!(!update_orbit_camera(
            &mut scene,
            &mut controls,
            &input,
            1.0 / 60.0,
            &mut preserve_exact_pose,
        ));
        let idle_rotation = scene.node(camera).unwrap().transform.rotation;
        assert!(idle_rotation.dot(authored_rotation).abs() > 1.0 - 1.0e-6);
        assert!(preserve_exact_pose);

        input.inject_scroll(0.0, 1.0);
        assert!(update_orbit_camera(
            &mut scene,
            &mut controls,
            &input,
            1.0 / 60.0,
            &mut preserve_exact_pose,
        ));
        let interacted_rotation = scene.node(camera).unwrap().transform.rotation;
        assert!(interacted_rotation.dot(authored_rotation).abs() < 1.0 - 1.0e-3);
        assert!(!preserve_exact_pose);
    }

    #[test]
    fn orthographic_wheel_does_not_break_the_exact_authored_pose() {
        let mut scene = Scene::new();
        let camera = scene.add_camera(Camera::new_orthographic(7.5, 16.0 / 9.0, 0.1, 1_000.0));
        scene.active_camera = Some(camera);
        let position = Vec3::new(0.0, 0.0, 5.0);
        let authored_rotation = Quat::from_rotation_z(0.45);
        scene
            .edit_node(camera)
            .set_position_vec(position)
            .set_rotation(authored_rotation);
        let mut controls = OrbitControls::new(position, Vec3::ZERO);
        controls.enable_zoom = false;
        let mut preserve_exact_pose = true;
        let mut input = myth::resources::Input::new();
        input.inject_resize(1_280, 720);
        input.inject_scroll(0.0, 1.0);

        assert!(!update_orbit_camera(
            &mut scene,
            &mut controls,
            &input,
            1.0 / 60.0,
            &mut preserve_exact_pose,
        ));
        let (transform, camera) = scene.main_camera_bundle().unwrap();
        assert!(transform.rotation.dot(authored_rotation).abs() > 1.0 - 1.0e-6);
        assert!((camera.ortho_size() - 7.5).abs() <= f32::EPSILON);
        assert!(preserve_exact_pose);
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to create Tokio Runtime");

    #[cfg(not(target_arch = "wasm32"))]
    let _enter = rt.enter();

    App::new()
        .with_title("Myth Engine — 3D Gaussian Splatting")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianSplattingDemo>()
}
