//! [gallery]
//! name = "MGS Native LOD Streaming"
//! category = "Gaussian Splatting"
//! description = "Native MGS Page/Region streaming with progressive LOD, honest pipeline telemetry, and optional cinematic effects."
//! instructions = "Choose an MGS source (or an SSOG compatibility source), inspect the live pipeline, press R to replay the optional Cinematic Effect, and H to hide the UI."
//! order = 530
//! features = ["3dgs", "3dgs-sog"]
//!

#![allow(clippy::doc_link_with_quotes)]

use std::any::Any;
use std::sync::mpsc::{Receiver, Sender, channel};

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

#[cfg(target_arch = "wasm32")]
use myth::assets::validate_http_asset_source;
use myth::assets::{asset_diagnostic_for_log, asset_source_for_log};
use myth::gaussian::stream::{GaussianRegionSelection, GaussianRepresentation};
use myth::prelude::*;
use myth::resources::{GaussianAssetHandle, Input, Key, MouseButton};
use myth::{
    GaussianGridReveal, GaussianInstance, GaussianLodConstraint, GaussianPresentation,
    MythGaussianStreamTransportKind,
};
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

#[path = "support/gaussian_reveal_showcase.rs"]
mod gaussian_reveal_showcase;
#[cfg(not(target_arch = "wasm32"))]
#[path = "support/gaussian_source_directory.rs"]
mod gaussian_source_directory;
#[path = "support/gaussian_streamed_framing.rs"]
mod gaussian_streamed_framing;

use gaussian_reveal_showcase::{
    AuthoredCamera, CameraFraming, CameraFramingMode, CameraPlacement, DEFAULT_SHOWCASE_ZOOM_SPEED,
    RevealGeometry, RevealProfile, RevealTuning, SHOWCASE_FOV_DEGREES, ShowcaseFrame,
    ShowcaseUiVisibility, build_reveal_presentation, camera_placement, showcase_zoom_speed,
};
#[cfg(test)]
use gaussian_reveal_showcase::{
    CINEMATIC_CAMERA_PULL_IN, CINEMATIC_FOCUS_PHASE, GRID_FLIGHT_DURATION_SECONDS,
    GRID_LAND_DURATION_SECONDS, HERO_CAMERA_DISTANCE_METERS, SHOWCASE_CAMERA_DIRECTION,
    compact_radius_progress, grid_delay_for_duration, grid_reveal_dimensions,
};
#[cfg(not(target_arch = "wasm32"))]
use gaussian_source_directory::{
    GaussianDirectoryManifestKind, discover_gaussian_directory_manifest,
};
use gaussian_streamed_framing::{
    derive_myth_stream_showcase_frame, derive_streamed_showcase_frame,
};
use myth::gaussian::stream::GAUSSIAN_STREAM_FILE_SUFFIX;

const AUTO_ORBIT_RADIANS_PER_SECOND: f32 = 0.055;
const STREAM_STATS_REFRESH_SECONDS: f32 = 0.2;
const SSOG_MANIFEST_FILENAME: &str = "lod-meta.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamSourceKind {
    MythGaussianStream,
    StreamedSog,
}

impl StreamSourceKind {
    const fn label(self) -> &'static str {
        match self {
            Self::MythGaussianStream => "MGS Native",
            Self::StreamedSog => "SSOG Compatibility",
        }
    }

    const fn renderer_kind(self) -> GaussianStreamingSourceKind {
        match self {
            Self::MythGaussianStream => GaussianStreamingSourceKind::MythGaussianStream,
            Self::StreamedSog => GaussianStreamingSourceKind::StreamedSog,
        }
    }
}

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
}

fn bytes_to_mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn nanoseconds_to_milliseconds(nanoseconds: u64) -> f64 {
    nanoseconds as f64 / 1_000_000.0
}

fn format_splats(splats: u64) -> String {
    if splats >= 1_000_000 {
        format!("{:.2}M", splats as f64 / 1_000_000.0)
    } else if splats >= 1_000 {
        format!("{:.1}K", splats as f64 / 1_000.0)
    } else {
        splats.to_string()
    }
}

fn overlay_frame(context: &egui::Context) -> egui::Frame {
    egui::Frame::window(&context.global_style())
        .inner_margin(14)
        .corner_radius(10)
        .fill(egui::Color32::from_rgba_unmultiplied(7, 12, 25, 224))
        .stroke(egui::Stroke::new(
            1.0_f32,
            egui::Color32::from_rgba_unmultiplied(91, 180, 218, 84),
        ))
}

fn source_filename(source: &str) -> &str {
    source
        .split(['?', '#'])
        .next()
        .unwrap_or(source)
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default()
}

fn stream_source_kind(source: &str) -> Option<StreamSourceKind> {
    let filename = source_filename(source);
    let packed_mgs = filename
        .rsplit_once('.')
        .is_some_and(|(_, extension)| extension.eq_ignore_ascii_case("mgs"));
    if packed_mgs || filename.ends_with(GAUSSIAN_STREAM_FILE_SUFFIX) {
        Some(StreamSourceKind::MythGaussianStream)
    } else if filename == SSOG_MANIFEST_FILENAME {
        Some(StreamSourceKind::StreamedSog)
    } else {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn normalize_native_source(
    requested: impl AsRef<Path>,
) -> Result<(PathBuf, StreamSourceKind), String> {
    let path = requested.as_ref().to_path_buf();
    if path.is_dir() {
        let manifest = discover_gaussian_directory_manifest(&path, true)?;
        let kind = match manifest.kind {
            GaussianDirectoryManifestKind::MythGaussianStream => {
                StreamSourceKind::MythGaussianStream
            }
            GaussianDirectoryManifestKind::StreamedSog => StreamSourceKind::StreamedSog,
            GaussianDirectoryManifestKind::ResidentSog => {
                return Err(format!(
                    "'{}' is a resident SOG directory; this example requires MGS or SSOG streaming",
                    path.display()
                ));
            }
        };
        return Ok((manifest.path, kind));
    }
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            format!(
                "Gaussian stream source has no filename: '{}'",
                path.display()
            )
        })?;
    let kind = stream_source_kind(filename).ok_or_else(|| {
        format!(
            "'{}' is not a supported Gaussian stream; expected .mgs, .myth-gaussian-stream.json, a loose MGS / SSOG directory, or lod-meta.json",
            path.display()
        )
    })?;
    Ok((path, kind))
}

#[cfg(not(target_arch = "wasm32"))]
fn native_launch_source() -> Result<Option<(PathBuf, StreamSourceKind)>, String> {
    let requested = std::env::args_os()
        .nth(1)
        .or_else(|| std::env::var_os("MYTH_GAUSSIAN_ASSET"));
    requested.map(normalize_native_source).transpose()
}

#[cfg(target_arch = "wasm32")]
fn validate_web_source(source: &str) -> Result<(String, StreamSourceKind), String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("Enter an MGS or SSOG stream URL".to_string());
    }
    let kind = stream_source_kind(source).ok_or_else(|| {
        "The URL must identify .mgs, .myth-gaussian-stream.json, or lod-meta.json".to_string()
    })?;
    let location = web_sys::window()
        .ok_or_else(|| "browser window is unavailable".to_string())?
        .location();
    let href = location
        .href()
        .map_err(|error| format!("failed to read page URL: {error:?}"))?;
    validate_http_asset_source(source, &href).map_err(|error| {
        asset_diagnostic_for_log(&format!("invalid Gaussian stream URL: {error}"), source)
    })?;
    Ok((source.to_string(), kind))
}

#[cfg(target_arch = "wasm32")]
fn web_launch_source() -> Result<Option<(String, StreamSourceKind)>, String> {
    let location = web_sys::window()
        .ok_or_else(|| "browser window is unavailable".to_string())?
        .location();
    let hash = location
        .hash()
        .map_err(|error| format!("failed to read URL fragment: {error:?}"))?;
    let params = web_sys::UrlSearchParams::new_with_str(hash.strip_prefix('#').unwrap_or(&hash))
        .map_err(|error| format!("failed to parse URL fragment: {error:?}"))?;
    params
        .get("content")
        .filter(|value| !value.trim().is_empty())
        .map(|source| validate_web_source(&source))
        .transpose()
}

#[derive(Debug, Clone)]
enum ShowcasePhase {
    AwaitingSource,
    Loading,
    WaitingGpu {
        baseline_frame: Option<u64>,
    },
    Reveal {
        elapsed: f32,
    },
    Complete,
    Replay {
        baseline_frame: Option<u64>,
        stable_frames: u8,
    },
}

impl ShowcasePhase {
    fn label(&self) -> &'static str {
        match self {
            Self::AwaitingSource => "CHOOSE AN MGS STREAM",
            Self::Loading => "OPENING GAUSSIAN STREAM",
            Self::WaitingGpu { .. } => "PREPARING GPU",
            Self::Reveal { .. } => "CINEMATIC EFFECT",
            Self::Complete => "NATIVE LOD ACTIVE",
            Self::Replay { .. } => "RESETTING COARSE LOD",
        }
    }

    fn timeline_progress(&self, duration: f32) -> f32 {
        match self {
            Self::AwaitingSource => 0.0,
            Self::Loading => 0.06,
            Self::WaitingGpu { .. } => 0.18,
            Self::Reveal { elapsed } => 0.2 + 0.8 * (elapsed / duration).clamp(0.0, 1.0),
            Self::Complete => 1.0,
            Self::Replay { .. } => 0.12,
        }
    }
}

#[derive(Debug, Clone)]
enum SourceLoadState {
    Idle,
    #[cfg(not(target_arch = "wasm32"))]
    Selecting,
    Loading(String),
    Error(String),
}

#[derive(Debug, Clone)]
struct PendingSource {
    request_id: u64,
    kind: StreamSourceKind,
    handle: Option<GaussianAssetHandle>,
    label: String,
    diagnostic_source: String,
}

enum SourceEvent {
    #[cfg(not(target_arch = "wasm32"))]
    Selected { request_id: u64, path: PathBuf },
    #[cfg(not(target_arch = "wasm32"))]
    Cancelled { request_id: u64 },
    MgsLoaded {
        request_id: u64,
        handle: GaussianAssetHandle,
        label: String,
        diagnostic_source: String,
    },
    MgsLoadError {
        request_id: u64,
        diagnostic_source: String,
        error: String,
    },
}

#[derive(Debug, Clone, Copy)]
enum StreamUiDetail {
    Mgs {
        transport: MythGaussianStreamTransportKind,
        regions: u32,
        representations: u32,
        pages_total: u32,
        pages_ready: u32,
        live_demands: u32,
        queued_demands: u32,
        in_flight_demands: u32,
        cpu_ready_demands: u32,
        failed_demands: u32,
        range_requests: u64,
        resource_fetches: u64,
        decoded_pages: u64,
        fetch_wall_time_ns: u64,
        decode_wall_time_ns: u64,
        evictions: u64,
    },
    StreamedSog {
        requested: u32,
        queued: u32,
        loading: u32,
        ready: u32,
        failed: u32,
        successful_fetches: u64,
        successful_decodes: u64,
        fetch_wall_time_ns: u64,
        decode_wall_time_ns: u64,
        evictions: u64,
    },
}

#[derive(Debug, Clone, Copy)]
struct StreamUiStats {
    kind: StreamSourceKind,
    source_identity: u64,
    cache_revision: u64,
    cache_bytes: u64,
    lod_levels: u32,
    finest_splats: u64,
    coarse_splats: u64,
    single_level: bool,
    detail: StreamUiDetail,
}

#[derive(Debug, Clone, Copy, Default)]
struct SourcePresentationUiStats {
    demanded: u32,
    cpu_ready: u32,
    gpu_resident: u32,
    drawn: u32,
    selected_splats: u64,
    lod_settled: bool,
}

#[derive(Debug, Clone, Copy, Default)]
enum SourceUiAction {
    #[default]
    None,
    #[cfg(not(target_arch = "wasm32"))]
    OpenStream,
    #[cfg(not(target_arch = "wasm32"))]
    OpenFolder,
    #[cfg(target_arch = "wasm32")]
    LoadUrl,
}

#[derive(Debug, Clone, Copy, Default)]
enum CameraUiAction {
    #[default]
    None,
    Reset,
    ApplyFraming,
    CaptureAuthored,
}

#[derive(Debug, Clone, Copy, Default)]
struct UiActions {
    replay: bool,
    toggle_pause: bool,
    camera: CameraUiAction,
    reveal_profile: Option<RevealProfile>,
    refinement_lod: Option<GaussianLodConstraint>,
    source: SourceUiAction,
}

struct GaussianLodStreamingDemo {
    ui_pass: UiPass,
    ui_visibility: ShowcaseUiVisibility,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    cloud_node: Option<NodeHandle>,
    asset_handle: Option<GaussianAssetHandle>,
    asset_source_kind: Option<StreamSourceKind>,
    pending_source: Option<PendingSource>,
    source_load_state: SourceLoadState,
    request_serial: u64,
    source_event_tx: Sender<SourceEvent>,
    source_event_rx: Receiver<SourceEvent>,
    #[cfg(not(target_arch = "wasm32"))]
    picker_request: Option<u64>,
    #[cfg(target_arch = "wasm32")]
    web_source_input: String,
    source_label: String,
    phase: ShowcasePhase,
    asset_framed: bool,
    reveal_center: Vec3,
    reveal_coverage_radius: f32,
    reveal_end_radius: f32,
    reveal_style_radius: f32,
    reveal_profile: RevealProfile,
    active_lod_constraint: GaussianLodConstraint,
    refinement_lod_constraint: GaussianLodConstraint,
    showcase_frame: Option<ShowcaseFrame>,
    camera_framing: CameraFraming,
    authored_camera: Option<AuthoredCamera>,
    camera_target: Vec3,
    camera_home: Vec3,
    camera_home_target: Vec3,
    tuning: RevealTuning,
    paused: bool,
    auto_orbit: bool,
    cinematic_effect_played: bool,
    cached_stream_stats: Option<(GaussianAssetHandle, StreamSourceKind, StreamUiStats)>,
    stream_stats_refresh_remaining: f32,
    cached_residency_stats: Option<GaussianResidencyStats>,
    cached_workset_stats: Option<GaussianWorksetStats>,
    cached_source_presentation_stats: Option<SourcePresentationUiStats>,
    renderer_stats_refresh_remaining: f32,
}

impl AppHandler for GaussianLodStreamingDemo {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let wgpu_ctx = engine
            .renderer
            .wgpu_ctx()
            .expect("renderer must be initialized before the LOD showcase");
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the LOD showcase requires the winit backend");
        let mut ui_pass = UiPass::new(&wgpu_ctx.device, wgpu_ctx.surface_view_format, winit_window);
        let (width, height) = engine.size();
        ui_pass.resize(width, height, render_pixels_per_point(engine, window));

        let scene = engine.scene_manager.create_active();
        scene.background.set_mode(BackgroundMode::gradient(
            Vec4::new(0.018, 0.027, 0.055, 1.0),
            Vec4::new(0.003, 0.005, 0.012, 1.0),
        ));
        scene.tone_mapping.set_exposure(1.04);

        let camera_target = Vec3::ZERO;
        let camera_home = Vec3::new(0.0, 1.0, 4.0);
        let camera = scene.add_camera(Camera::new_perspective(
            SHOWCASE_FOV_DEGREES,
            16.0 / 9.0,
            0.05,
        ));
        scene
            .edit_node(camera)
            .set_position_vec(camera_home)
            .look_at(camera_target);
        scene.active_camera = Some(camera);

        let (source_event_tx, source_event_rx) = channel();
        #[cfg(not(target_arch = "wasm32"))]
        let (pending_source, source_load_state, source_label, phase, request_serial) =
            match native_launch_source() {
                Ok(Some((path, kind))) => {
                    let diagnostic_source = path.to_string_lossy().into_owned();
                    let label = asset_source_for_log(&diagnostic_source);
                    let handle = match kind {
                        StreamSourceKind::MythGaussianStream => {
                            queue_mgs_source(
                                diagnostic_source.clone(),
                                label.clone(),
                                engine.assets.clone(),
                                source_event_tx.clone(),
                                1,
                            );
                            None
                        }
                        StreamSourceKind::StreamedSog => {
                            Some(engine.assets.load_gaussian_sog(path))
                        }
                    };
                    (
                        Some(PendingSource {
                            request_id: 1,
                            kind,
                            handle,
                            label: label.clone(),
                            diagnostic_source,
                        }),
                        SourceLoadState::Loading(label),
                        "No active source".to_string(),
                        ShowcasePhase::Loading,
                        1,
                    )
                }
                Ok(None) => (
                    None,
                    SourceLoadState::Idle,
                    "No active source".to_string(),
                    ShowcasePhase::AwaitingSource,
                    0,
                ),
                Err(error) => (
                    None,
                    SourceLoadState::Error(error),
                    "No active source".to_string(),
                    ShowcasePhase::AwaitingSource,
                    0,
                ),
            };
        #[cfg(target_arch = "wasm32")]
        let launch = web_launch_source();
        #[cfg(target_arch = "wasm32")]
        let web_source_input = launch
            .as_ref()
            .ok()
            .and_then(Clone::clone)
            .map(|(source, _)| source)
            .unwrap_or_default();
        #[cfg(target_arch = "wasm32")]
        let (pending_source, source_load_state, source_label, phase, request_serial) = match launch
        {
            Ok(Some((source, kind))) => {
                let label = asset_source_for_log(&source);
                let handle = match kind {
                    StreamSourceKind::MythGaussianStream => {
                        queue_mgs_source(
                            source.clone(),
                            label.clone(),
                            engine.assets.clone(),
                            source_event_tx.clone(),
                            1,
                        );
                        None
                    }
                    StreamSourceKind::StreamedSog => {
                        Some(engine.assets.load_gaussian_sog(source.clone()))
                    }
                };
                (
                    Some(PendingSource {
                        request_id: 1,
                        kind,
                        handle,
                        label: label.clone(),
                        diagnostic_source: source,
                    }),
                    SourceLoadState::Loading(label),
                    "No active source".to_string(),
                    ShowcasePhase::Loading,
                    1,
                )
            }
            Ok(None) => (
                None,
                SourceLoadState::Idle,
                "No active source".to_string(),
                ShowcasePhase::AwaitingSource,
                0,
            ),
            Err(error) => (
                None,
                SourceLoadState::Error(error),
                "No active source".to_string(),
                ShowcasePhase::AwaitingSource,
                0,
            ),
        };

        let mut controls = OrbitControls::new(camera_home, camera_target);
        controls.enable_pan = true;
        controls.zoom_speed = DEFAULT_SHOWCASE_ZOOM_SPEED;

        Self {
            ui_pass,
            ui_visibility: ShowcaseUiVisibility::default(),
            controls,
            fps_counter: FpsCounter::new(),
            cloud_node: None,
            asset_handle: None,
            asset_source_kind: None,
            pending_source,
            source_load_state,
            request_serial,
            source_event_tx,
            source_event_rx,
            #[cfg(not(target_arch = "wasm32"))]
            picker_request: None,
            #[cfg(target_arch = "wasm32")]
            web_source_input,
            source_label,
            phase,
            asset_framed: false,
            reveal_center: Vec3::ZERO,
            reveal_coverage_radius: 1.0,
            reveal_end_radius: 1.0,
            reveal_style_radius: 1.0,
            reveal_profile: RevealProfile::default(),
            active_lod_constraint: GaussianLodConstraint::CoarsestOnly,
            refinement_lod_constraint: GaussianLodConstraint::Progressive,
            showcase_frame: None,
            camera_framing: CameraFraming::default(),
            authored_camera: None,
            camera_target,
            camera_home,
            camera_home_target: camera_target,
            tuning: RevealTuning::default(),
            paused: false,
            auto_orbit: true,
            cinematic_effect_played: false,
            cached_stream_stats: None,
            stream_stats_refresh_remaining: 0.0,
            cached_residency_stats: None,
            cached_workset_stats: None,
            cached_source_presentation_stats: None,
            renderer_stats_refresh_remaining: 0.0,
        }
    }

    fn on_lifecycle_changed(
        &mut self,
        _engine: &mut Engine,
        _window: &dyn Window,
        event: AppLifecycleEvent,
    ) {
        if event.current != AppLifecycleState::Active {
            self.ui_pass.cancel_pointer_input();
        }
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the LOD showcase requires the winit backend");

        if let WindowEvent::Resized(_) = event {
            let (width, height) = engine.size();
            self.ui_pass
                .resize(width, height, render_pixels_per_point(engine, window));
        }
        self.ui_pass.handle_input(winit_window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.handle_source_events(&engine.assets);

        // Presentation evidence is only part of source hand-off and the
        // WaitingGpu/Replay state machine. Once the showcase reaches its
        // steady Reveal/Complete path, do not acquire the renderer telemetry
        // lock every frame merely to obtain an unused snapshot.
        let pending_source_is_loaded = self
            .pending_source
            .as_ref()
            .and_then(|pending| pending.handle)
            .is_some_and(|handle| engine.assets.gaussian_assets.is_loaded(handle));
        let presentation_required = pending_source_is_loaded
            || matches!(
                self.phase,
                ShowcasePhase::WaitingGpu { .. } | ShowcasePhase::Replay { .. }
            );
        let mut presentation = presentation_required
            .then(|| engine.renderer.gaussian_streaming_presentation_stats())
            .flatten();
        let shortcuts_enabled =
            !self.ui_visibility.is_visible() || !self.ui_pass.wants_keyboard_input();
        if shortcuts_enabled && engine.input.get_key_down(Key::H) {
            self.ui_visibility.toggle();
        }
        let stream_stats = self.sample_stream_stats(&engine.assets, frame.dt);
        let (residency, workset, source_presentation) =
            self.sample_renderer_stats(engine, presentation.as_ref(), stream_stats, frame.dt);

        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };

        let mut presentation_frame = presentation
            .as_ref()
            .map(GaussianStreamingPresentationStats::submitted_frame);
        self.poll_pending_source(scene, &engine.assets, presentation_frame);

        let keyboard_profile = if !shortcuts_enabled {
            None
        } else if engine.input.get_key_down(Key::Key1) {
            Some(RevealProfile::CompactBand)
        } else if engine.input.get_key_down(Key::Key2) {
            Some(RevealProfile::DelayedDualWave)
        } else if engine.input.get_key_down(Key::Key3) {
            Some(RevealProfile::GridEruption)
        } else {
            None
        };
        let keyboard_profile_changed = keyboard_profile.is_some_and(|profile| {
            if profile == self.reveal_profile {
                return false;
            }
            self.reveal_profile = profile;
            true
        });
        if ((shortcuts_enabled && engine.input.get_key_down(Key::R)) || keyboard_profile_changed)
            && self.asset_framed
        {
            if presentation.is_none() {
                presentation = engine.renderer.gaussian_streaming_presentation_stats();
                presentation_frame = presentation
                    .as_ref()
                    .map(GaussianStreamingPresentationStats::submitted_frame);
            }
            self.begin_replay(scene, presentation_frame);
        }
        if shortcuts_enabled
            && engine.input.get_key_down(Key::Space)
            && matches!(self.phase, ShowcasePhase::Reveal { .. })
        {
            self.paused = !self.paused;
        }

        self.advance_showcase(scene, presentation.as_ref(), stream_stats, frame.dt);
        self.update_camera(scene, &engine.input, frame.dt);

        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the LOD showcase requires the winit backend");
        let ui_frame = self.ui_pass.begin_frame(winit_window);
        let (actions, output) = ui_frame.run(|root_ui| {
            let context = root_ui.ctx();
            if self.ui_visibility.is_visible() {
                self.render_ui(
                    context,
                    stream_stats,
                    residency,
                    workset,
                    source_presentation,
                )
            } else {
                UiActions::default()
            }
        });
        self.ui_pass.end_frame(winit_window, output);

        let ui_profile_changed = actions.reveal_profile.is_some_and(|profile| {
            if profile == self.reveal_profile {
                return false;
            }
            self.reveal_profile = profile;
            true
        });
        if (actions.replay || ui_profile_changed) && self.asset_framed {
            if presentation_frame.is_none() {
                presentation_frame = engine
                    .renderer
                    .gaussian_streaming_presentation_stats()
                    .as_ref()
                    .map(GaussianStreamingPresentationStats::submitted_frame);
            }
            self.begin_replay(scene, presentation_frame);
        }
        if actions.toggle_pause && matches!(self.phase, ShowcasePhase::Reveal { .. }) {
            self.paused = !self.paused;
        }
        match actions.camera {
            CameraUiAction::None => {}
            CameraUiAction::Reset => self.reset_camera(scene),
            CameraUiAction::ApplyFraming => {
                if let Err(error) = self.apply_camera_framing(scene) {
                    log::warn!("Could not apply Gaussian camera framing: {error}");
                }
            }
            CameraUiAction::CaptureAuthored => {
                if let Err(error) = self.capture_authored_camera(scene) {
                    log::warn!("Could not capture authored Gaussian camera: {error}");
                }
            }
        }
        if let Some(constraint) = actions.refinement_lod {
            self.refinement_lod_constraint = constraint;
            if matches!(
                self.phase,
                ShowcasePhase::Reveal { .. } | ShowcasePhase::Complete
            ) {
                self.set_lod_constraint(scene, constraint);
            }
        }

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "MGS Native LOD Streaming — {} · {} | {:.1} FPS",
                self.reveal_profile.label(),
                self.phase.label(),
                fps
            ));
        }

        match actions.source {
            SourceUiAction::None => {}
            #[cfg(not(target_arch = "wasm32"))]
            SourceUiAction::OpenStream => self.open_source_picker(false),
            #[cfg(not(target_arch = "wasm32"))]
            SourceUiAction::OpenFolder => self.open_source_picker(true),
            #[cfg(target_arch = "wasm32")]
            SourceUiAction::LoadUrl => self.load_web_source(&engine.assets),
        }
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        use myth::renderer::graph::core::{GraphBlackboard, HookStage};

        let Some(composer) = engine.compose_frame() else {
            return;
        };
        self.ui_pass
            .resolve_textures(composer.device(), composer.resource_manager());
        let ui_pass = &mut self.ui_pass;
        composer
            .add_custom_pass(HookStage::AfterPostProcess, move |rdg, blackboard| {
                let surface_out = rdg.add_pass("Gaussian_LOD_Showcase_UI", |builder| {
                    let out = builder
                        .mutate_texture(blackboard.surface_out, "Surface_With_Gaussian_LOD_UI");
                    let node = UiPassNode {
                        pass: ui_pass,
                        target_tex: out,
                    };
                    (node, out)
                });
                GraphBlackboard {
                    surface_out,
                    ..blackboard
                }
            })
            .render();
    }
}

impl GaussianLodStreamingDemo {
    fn next_request_id(&mut self) -> u64 {
        self.request_serial = self.request_serial.wrapping_add(1).max(1);
        self.request_serial
    }

    fn begin_pending_source(
        &mut self,
        assets: &AssetServer,
        request_id: u64,
        kind: StreamSourceKind,
        mut handle: Option<GaussianAssetHandle>,
        label: String,
        diagnostic_source: String,
    ) {
        if let Some(previous) = self.pending_source.take() {
            if handle.is_none()
                && previous.kind == kind
                && previous.diagnostic_source == diagnostic_source
            {
                handle = previous.handle;
            }
            if let Some(previous_handle) = previous.handle
                && Some(previous_handle) != handle
                && Some(previous_handle) != self.asset_handle
            {
                assets.gaussian_assets.remove(previous_handle);
            }
        }
        if handle == self.asset_handle && self.asset_source_kind == Some(kind) {
            self.source_label = label;
            self.source_load_state = SourceLoadState::Idle;
            return;
        }
        self.pending_source = Some(PendingSource {
            request_id,
            kind,
            handle,
            label: label.clone(),
            diagnostic_source,
        });
        self.source_load_state = SourceLoadState::Loading(label);
        if self.asset_handle.is_none() {
            self.phase = ShowcasePhase::Loading;
        }
    }

    fn begin_source_request(
        &mut self,
        assets: &AssetServer,
        request_id: u64,
        source: String,
        kind: StreamSourceKind,
    ) {
        let label = asset_source_for_log(&source);
        let handle = match kind {
            StreamSourceKind::MythGaussianStream => {
                queue_mgs_source(
                    source.clone(),
                    label.clone(),
                    assets.clone(),
                    self.source_event_tx.clone(),
                    request_id,
                );
                None
            }
            StreamSourceKind::StreamedSog => Some(assets.load_gaussian_sog(source.clone())),
        };
        self.begin_pending_source(assets, request_id, kind, handle, label, source);
    }

    fn release_unclaimed_handle(
        &self,
        assets: &AssetServer,
        handle: GaussianAssetHandle,
        diagnostic_source: &str,
    ) {
        let claimed = self.asset_handle == Some(handle)
            || self.pending_source.as_ref().is_some_and(|pending| {
                pending.handle == Some(handle)
                    || (pending.handle.is_none()
                        && pending.kind == StreamSourceKind::MythGaussianStream
                        && pending.diagnostic_source == diagnostic_source)
            });
        if !claimed {
            assets.gaussian_assets.remove(handle);
        }
    }

    fn handle_source_events(&mut self, assets: &AssetServer) {
        while let Ok(event) = self.source_event_rx.try_recv() {
            match event {
                #[cfg(not(target_arch = "wasm32"))]
                SourceEvent::Selected { request_id, path }
                    if self.picker_request == Some(request_id) =>
                {
                    self.picker_request = None;
                    match normalize_native_source(path) {
                        Ok((path, kind)) => {
                            let diagnostic_source = path.to_string_lossy().into_owned();
                            self.begin_source_request(assets, request_id, diagnostic_source, kind);
                        }
                        Err(error) => {
                            self.source_load_state = SourceLoadState::Error(error);
                            if self.asset_handle.is_none() {
                                self.phase = ShowcasePhase::AwaitingSource;
                            }
                        }
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                SourceEvent::Cancelled { request_id }
                    if self.picker_request == Some(request_id) =>
                {
                    self.picker_request = None;
                    self.source_load_state = self
                        .pending_source
                        .as_ref()
                        .map_or(SourceLoadState::Idle, |pending| {
                            SourceLoadState::Loading(pending.label.clone())
                        });
                    if self.asset_handle.is_none() {
                        self.phase = if self.pending_source.is_some() {
                            ShowcasePhase::Loading
                        } else {
                            ShowcasePhase::AwaitingSource
                        };
                    }
                }
                SourceEvent::MgsLoaded {
                    request_id,
                    handle,
                    label,
                    diagnostic_source,
                } => {
                    let matches_pending_source =
                        self.pending_source.as_ref().is_some_and(|pending| {
                            pending.kind == StreamSourceKind::MythGaussianStream
                                && pending.diagnostic_source == diagnostic_source
                                && (pending.request_id == request_id || pending.handle.is_none())
                        });
                    if matches_pending_source {
                        // Repeated requests for the same URI deduplicate to one
                        // MGS handle. A completion from the older request is
                        // therefore also a valid completion for the newer one.
                        if Some(handle) == self.asset_handle
                            && self.asset_source_kind == Some(StreamSourceKind::MythGaussianStream)
                        {
                            self.pending_source = None;
                            self.source_label = label;
                            self.source_load_state = SourceLoadState::Idle;
                        } else if let Some(pending) = self.pending_source.as_mut() {
                            pending.handle = Some(handle);
                        }
                    } else {
                        self.release_unclaimed_handle(assets, handle, &diagnostic_source);
                    }
                }
                SourceEvent::MgsLoadError {
                    request_id,
                    diagnostic_source,
                    error,
                } => {
                    let is_current = self.pending_source.as_ref().is_some_and(|pending| {
                        pending.request_id == request_id
                            && pending.kind == StreamSourceKind::MythGaussianStream
                            && pending.diagnostic_source == diagnostic_source
                            && pending.handle.is_none()
                    });
                    if is_current {
                        self.pending_source = None;
                        let error = asset_diagnostic_for_log(&error, &diagnostic_source);
                        self.source_load_state =
                            SourceLoadState::Error(format!("MGS load failed: {error}"));
                        if self.asset_handle.is_none() {
                            self.phase = ShowcasePhase::AwaitingSource;
                        }
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                SourceEvent::Selected { .. } | SourceEvent::Cancelled { .. } => {}
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_source_picker(&mut self, folder: bool) {
        if self.picker_request.is_some() {
            return;
        }
        let request_id = self.next_request_id();
        self.picker_request = Some(request_id);
        self.source_load_state = SourceLoadState::Selecting;
        let tx = self.source_event_tx.clone();
        execute_future(async move {
            let selection = if folder {
                rfd::AsyncFileDialog::new().pick_folder().await
            } else {
                rfd::AsyncFileDialog::new()
                    .add_filter("MGS stream", &["mgs", "json"])
                    .pick_file()
                    .await
            };
            let event = selection.map_or(SourceEvent::Cancelled { request_id }, |file| {
                SourceEvent::Selected {
                    request_id,
                    path: file.path().to_path_buf(),
                }
            });
            let _ = tx.send(event);
        });
    }

    #[cfg(target_arch = "wasm32")]
    fn load_web_source(&mut self, assets: &AssetServer) {
        let requested = self.web_source_input.clone();
        match validate_web_source(&requested) {
            Ok((source, kind)) => {
                let request_id = self.next_request_id();
                self.begin_source_request(assets, request_id, source, kind);
            }
            Err(error) => {
                self.source_load_state =
                    SourceLoadState::Error(asset_diagnostic_for_log(&error, requested.trim()));
                if self.asset_handle.is_none() {
                    self.phase = ShowcasePhase::AwaitingSource;
                }
            }
        }
    }

    fn sample_stream_stats(&mut self, assets: &AssetServer, dt: f32) -> Option<StreamUiStats> {
        let source = self.asset_handle.zip(self.asset_source_kind).or_else(|| {
            self.pending_source
                .as_ref()
                .and_then(|pending| pending.handle.map(|handle| (handle, pending.kind)))
        });
        let Some((handle, kind)) = source else {
            self.cached_stream_stats = None;
            self.stream_stats_refresh_remaining = 0.0;
            return None;
        };
        let source_changed =
            self.cached_stream_stats
                .as_ref()
                .is_none_or(|(cached_handle, cached_kind, _)| {
                    *cached_handle != handle || *cached_kind != kind
                });
        let telemetry_is_observed = self.ui_visibility.is_visible()
            || self.pending_source.is_some()
            || matches!(
                self.phase,
                ShowcasePhase::Loading
                    | ShowcasePhase::WaitingGpu { .. }
                    | ShowcasePhase::Replay { .. }
            );
        self.stream_stats_refresh_remaining =
            (self.stream_stats_refresh_remaining - dt.max(0.0)).max(0.0);
        if source_changed
            || (telemetry_is_observed && self.stream_stats_refresh_remaining <= f32::EPSILON)
        {
            let previous = self
                .cached_stream_stats
                .filter(|(cached_handle, cached_kind, _)| {
                    *cached_handle == handle && *cached_kind == kind
                })
                .map(|(_, _, stats)| stats);
            self.cached_stream_stats = Self::read_stream_stats(assets, handle, kind, previous)
                .map(|stats| (handle, kind, stats));
            self.stream_stats_refresh_remaining = STREAM_STATS_REFRESH_SECONDS;
        }
        self.cached_stream_stats
            .filter(|(cached_handle, cached_kind, _)| {
                *cached_handle == handle && *cached_kind == kind
            })
            .map(|(_, _, stats)| stats)
    }

    fn sample_renderer_stats(
        &mut self,
        engine: &Engine,
        presentation: Option<&GaussianStreamingPresentationStats>,
        stream: Option<StreamUiStats>,
        dt: f32,
    ) -> (
        Option<GaussianResidencyStats>,
        Option<GaussianWorksetStats>,
        Option<SourcePresentationUiStats>,
    ) {
        self.renderer_stats_refresh_remaining =
            (self.renderer_stats_refresh_remaining - dt.max(0.0)).max(0.0);
        if self.ui_visibility.is_visible() && self.renderer_stats_refresh_remaining <= f32::EPSILON
        {
            self.cached_residency_stats = engine.renderer.gaussian_residency_stats();
            self.cached_workset_stats = engine.renderer.gaussian_workset_stats();
            let source = self
                .asset_handle
                .zip(stream.map(|stream| (stream.kind, stream.source_identity)));
            self.cached_source_presentation_stats =
                source.and_then(|(handle, (kind, source_identity))| {
                    let read = |presentation: &GaussianStreamingPresentationStats| {
                        presentation.sources().iter().find_map(|source| {
                            (source.handle() == handle
                                && source.kind() == kind.renderer_kind()
                                && source.source_identity() == source_identity)
                                .then_some(SourcePresentationUiStats {
                                    demanded: source.demanded_region_instances(),
                                    cpu_ready: source.cpu_ready_region_instances(),
                                    gpu_resident: source.gpu_resident_region_instances(),
                                    drawn: source.draw_submitted_region_instances(),
                                    selected_splats: source.submitted_selected_splats(),
                                    lod_settled: source.lod_settled(),
                                })
                        })
                    };
                    presentation.map_or_else(
                        || {
                            engine
                                .renderer
                                .gaussian_streaming_presentation_stats()
                                .as_ref()
                                .and_then(read)
                        },
                        read,
                    )
                });
            self.renderer_stats_refresh_remaining = STREAM_STATS_REFRESH_SECONDS;
        }
        (
            self.cached_residency_stats,
            self.cached_workset_stats,
            self.cached_source_presentation_stats,
        )
    }

    fn read_stream_stats(
        assets: &AssetServer,
        handle: GaussianAssetHandle,
        kind: StreamSourceKind,
        previous: Option<StreamUiStats>,
    ) -> Option<StreamUiStats> {
        match kind {
            StreamSourceKind::MythGaussianStream => {
                let snapshot = assets.myth_gaussian_stream_snapshot(handle)?;
                let manifest = snapshot.manifest();
                let stats = snapshot.stats();
                let work = snapshot.work_state();
                let previous_static = previous
                    .filter(|previous| previous.source_identity == snapshot.source_identity())
                    .and_then(|previous| match previous.detail {
                        StreamUiDetail::Mgs {
                            regions,
                            representations,
                            pages_total,
                            ..
                        } => Some((
                            previous.lod_levels,
                            previous.finest_splats,
                            previous.coarse_splats,
                            regions,
                            representations,
                            pages_total,
                        )),
                        StreamUiDetail::StreamedSog { .. } => None,
                    });
                let (
                    lod_levels,
                    finest_splats,
                    coarse_splats,
                    regions,
                    representations,
                    pages_total,
                ) = previous_static.unwrap_or_else(|| {
                    let (lod_levels, finest_splats, coarse_splats) =
                        Self::mgs_lod_summary(manifest);
                    (
                        lod_levels,
                        finest_splats,
                        coarse_splats,
                        u32::try_from(manifest.regions().len()).unwrap_or(u32::MAX),
                        u32::try_from(manifest.representations().len()).unwrap_or(u32::MAX),
                        u32::try_from(manifest.pages().len()).unwrap_or(u32::MAX),
                    )
                });
                Some(StreamUiStats {
                    kind,
                    source_identity: snapshot.source_identity(),
                    cache_revision: snapshot.cache_revision(),
                    cache_bytes: stats.cache_bytes,
                    lod_levels,
                    finest_splats,
                    coarse_splats,
                    single_level: lod_levels <= 1,
                    detail: StreamUiDetail::Mgs {
                        transport: snapshot.transport(),
                        regions,
                        representations,
                        pages_total,
                        pages_ready: u32::try_from(snapshot.ready_pages().len())
                            .unwrap_or(u32::MAX),
                        live_demands: work.live_demands(),
                        queued_demands: work.queued_demands(),
                        in_flight_demands: work.in_flight_demands(),
                        cpu_ready_demands: work.cpu_ready_demands(),
                        failed_demands: work.failed_demands(),
                        range_requests: stats.range_requests,
                        resource_fetches: stats.resource_fetches,
                        decoded_pages: stats.decoded_pages,
                        fetch_wall_time_ns: stats.resource_fetch_wall_time_ns,
                        decode_wall_time_ns: stats.page_decode_wall_time_ns,
                        evictions: stats.evictions + stats.full_response_evictions,
                    },
                })
            }
            StreamSourceKind::StreamedSog => {
                let snapshot = assets.streamed_sog_snapshot(handle)?;
                let stats = snapshot.stats();
                let counts = snapshot.manifest().counts();
                let lod_levels = snapshot.manifest().lod_levels();
                Some(StreamUiStats {
                    kind,
                    source_identity: snapshot.source_identity(),
                    cache_revision: snapshot.cache_revision(),
                    cache_bytes: stats.cache_bytes,
                    lod_levels,
                    finest_splats: counts.first().copied().unwrap_or(0),
                    coarse_splats: counts.last().copied().unwrap_or(0),
                    single_level: lod_levels <= 1,
                    detail: StreamUiDetail::StreamedSog {
                        requested: stats.requested,
                        queued: stats.queued,
                        loading: stats.loading,
                        ready: stats.ready,
                        failed: stats.failed,
                        successful_fetches: stats.successful_fetches,
                        successful_decodes: stats.successful_decodes,
                        fetch_wall_time_ns: stats.fetch_wall_time_ns,
                        decode_wall_time_ns: stats.decode_wall_time_ns,
                        evictions: stats.evictions,
                    },
                })
            }
        }
    }

    fn mgs_lod_summary(manifest: &GaussianStream) -> (u32, u64, u64) {
        let mut maximum_authored_tiers = 0u32;
        let mut finest_splats = 0u64;
        let mut coarse_splats = 0u64;
        for region in manifest.regions() {
            let (finest, coarsest) = match region.selection() {
                GaussianRegionSelection::Adaptive { representations } => {
                    maximum_authored_tiers = maximum_authored_tiers
                        .max(u32::try_from(representations.len()).unwrap_or(u32::MAX));
                    let mut finest = None;
                    let mut coarsest = None;
                    for id in representations {
                        let Some(representation) = manifest.representation(*id) else {
                            continue;
                        };
                        if finest.is_none_or(|current: &GaussianRepresentation| {
                            representation.level() < current.level()
                        }) {
                            finest = Some(representation);
                        }
                        if coarsest.is_none_or(|current: &GaussianRepresentation| {
                            representation.level() > current.level()
                        }) {
                            coarsest = Some(representation);
                        }
                    }
                    (finest, coarsest)
                }
                GaussianRegionSelection::AlwaysResident { representation } => {
                    let representation = manifest.representation(*representation);
                    (representation, representation)
                }
            };
            if let Some(finest) = finest {
                finest_splats = finest_splats.saturating_add(finest.splat_count());
            }
            if let Some(coarsest) = coarsest {
                coarse_splats = coarse_splats.saturating_add(coarsest.splat_count());
            }
        }
        (maximum_authored_tiers.max(1), finest_splats, coarse_splats)
    }

    fn fail_pending_source(
        &mut self,
        assets: &AssetServer,
        pending: &PendingSource,
        error: String,
    ) {
        let is_current = self.pending_source.as_ref().is_some_and(|current| {
            current.request_id == pending.request_id
                && current.kind == pending.kind
                && current.handle == pending.handle
                && current.diagnostic_source == pending.diagnostic_source
        });
        if !is_current {
            return;
        }

        self.pending_source = None;
        if let Some(handle) = pending.handle
            && Some(handle) != self.asset_handle
        {
            assets.gaussian_assets.remove(handle);
        }
        self.source_load_state = SourceLoadState::Error(error);
        if self.asset_handle.is_none() {
            self.phase = ShowcasePhase::AwaitingSource;
        }
    }

    fn poll_pending_source(
        &mut self,
        scene: &mut Scene,
        assets: &AssetServer,
        baseline_frame: Option<u64>,
    ) {
        let Some(pending) = self.pending_source.clone() else {
            return;
        };
        let Some(handle) = pending.handle else {
            return;
        };
        if let Some(asset) = assets.gaussian_assets.get(handle) {
            let frame = match pending.kind {
                StreamSourceKind::MythGaussianStream => {
                    let Some(snapshot) = assets.myth_gaussian_stream_snapshot(handle) else {
                        return;
                    };
                    derive_myth_stream_showcase_frame(&asset, snapshot.manifest())
                }
                StreamSourceKind::StreamedSog => {
                    let Some(snapshot) = assets.streamed_sog_snapshot(handle) else {
                        return;
                    };
                    derive_streamed_showcase_frame(&asset, snapshot.manifest())
                }
            };
            let frame = match frame {
                Ok(frame) => frame,
                Err(error) => {
                    self.fail_pending_source(
                        assets,
                        &pending,
                        format!("{} framing failed: {error}", pending.kind.label()),
                    );
                    return;
                }
            };
            let focus_radius = frame.focus_radius;
            let mut next_camera_framing = self.camera_framing;
            if next_camera_framing.mode == CameraFramingMode::Authored {
                next_camera_framing.mode = CameraFramingMode::MetricHero;
            }
            let placement = match camera_placement(frame, next_camera_framing, None) {
                Ok(placement) => placement,
                Err(error) => {
                    self.fail_pending_source(
                        assets,
                        &pending,
                        format!("{} camera framing failed: {error}", pending.kind.label()),
                    );
                    return;
                }
            };

            let instance = GaussianInstance::with_lod_constraint(
                handle,
                GaussianPresentation::default(),
                GaussianLodConstraint::CoarsestOnly,
            );
            let node = if let Some(node) = self.cloud_node {
                scene.set_gaussian_instance(node, instance);
                node
            } else {
                let node = scene.add_gaussian_instance("streamed_gaussian", instance);
                self.cloud_node = Some(node);
                node
            };
            scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::CoarsestOnly);
            self.active_lod_constraint = GaussianLodConstraint::CoarsestOnly;

            self.reveal_center = frame.target;
            self.reveal_coverage_radius = frame.root_cover_radius;
            self.reveal_end_radius = frame.reveal_end_radius;
            self.reveal_style_radius = focus_radius;
            self.showcase_frame = Some(frame);
            self.authored_camera = None;
            self.camera_framing = next_camera_framing;
            self.apply_camera_placement(scene, placement);
            let previous = self.asset_handle.replace(handle);
            self.asset_source_kind = Some(pending.kind);
            self.pending_source = None;
            self.source_label = pending.label;
            self.source_load_state = SourceLoadState::Idle;
            if self
                .cached_stream_stats
                .is_some_and(|(cached_handle, cached_kind, _)| {
                    cached_handle != handle || cached_kind != pending.kind
                })
            {
                self.cached_stream_stats = None;
            }
            self.stream_stats_refresh_remaining = 0.0;
            self.cached_source_presentation_stats = None;
            self.renderer_stats_refresh_remaining = 0.0;
            self.phase = ShowcasePhase::WaitingGpu { baseline_frame };
            self.asset_framed = true;
            self.paused = false;
            self.cinematic_effect_played = false;
            if let Some(previous) = previous
                && previous != handle
            {
                assets.gaussian_assets.remove(previous);
            }
            log::info!(
                "{} metadata is ready; waiting for the coarse GPU presentation (view radius {:.3}, focus radius {:.3}, root coverage radius {:.3})",
                pending.kind.label(),
                frame.presentation_radius,
                frame.focus_radius,
                frame.root_cover_radius
            );
        } else if let Some(error) = assets.gaussian_assets.get_error(handle) {
            let error = asset_diagnostic_for_log(&error, &pending.diagnostic_source);
            self.fail_pending_source(
                assets,
                &pending,
                format!("{} load failed: {error}", pending.kind.label()),
            );
        }
    }

    fn gpu_ready_after(
        handle: GaussianAssetHandle,
        expected_kind: StreamSourceKind,
        source_identity: u64,
        baseline_frame: Option<u64>,
        presentation: Option<&GaussianStreamingPresentationStats>,
    ) -> bool {
        let Some(presentation) = presentation else {
            return false;
        };
        baseline_frame.is_none_or(|baseline| presentation.submitted_frame() > baseline)
            && presentation.sources().iter().any(|source| {
                source.handle() == handle
                    && source.source_identity() == source_identity
                    && source.kind() == expected_kind.renderer_kind()
                    && source.draw_submitted_region_instances() > 0
                    && source.submitted_selected_splats() > 0
                    && source.lod_settled()
            })
    }

    fn advance_showcase(
        &mut self,
        scene: &mut Scene,
        presentation: Option<&GaussianStreamingPresentationStats>,
        stream: Option<StreamUiStats>,
        dt: f32,
    ) {
        let source = self
            .asset_handle
            .zip(stream.map(|stream| (stream.kind, stream.source_identity)));
        let source_ready_after = |baseline_frame| {
            source.is_some_and(|(handle, (kind, source_identity))| {
                Self::gpu_ready_after(handle, kind, source_identity, baseline_frame, presentation)
            })
        };
        match self.phase.clone() {
            ShowcasePhase::WaitingGpu { baseline_frame } => {
                if source_ready_after(baseline_frame) {
                    self.finish_initial_load(scene);
                }
            }
            ShowcasePhase::Reveal { elapsed } => {
                let elapsed = if self.paused {
                    elapsed
                } else {
                    elapsed + dt.max(0.0)
                };
                let duration = self.tuning.duration(self.reveal_profile);
                let progress = (elapsed / duration).clamp(0.0, 1.0);
                self.apply_reveal(scene, progress);
                if progress >= 1.0 {
                    if let Some(node) = self.cloud_node {
                        scene.set_gaussian_presentation(node, GaussianPresentation::default());
                    }
                    self.phase = ShowcasePhase::Complete;
                    self.paused = false;
                    self.cinematic_effect_played = true;
                    log::info!(
                        "Gaussian {} reveal complete; baseline presentation restored",
                        self.reveal_profile.label()
                    );
                } else {
                    self.phase = ShowcasePhase::Reveal { elapsed };
                }
            }
            ShowcasePhase::Replay {
                baseline_frame,
                stable_frames,
            } => {
                if source_ready_after(baseline_frame) {
                    let stable_frames = stable_frames.saturating_add(1);
                    if stable_frames >= 2 {
                        self.start_reveal(scene);
                    } else {
                        self.phase = ShowcasePhase::Replay {
                            baseline_frame,
                            stable_frames,
                        };
                    }
                } else if stable_frames > 0 {
                    self.phase = ShowcasePhase::Replay {
                        baseline_frame,
                        stable_frames: 0,
                    };
                }
            }
            ShowcasePhase::AwaitingSource | ShowcasePhase::Loading | ShowcasePhase::Complete => {}
        }
    }

    fn start_reveal(&mut self, scene: &mut Scene) {
        self.set_lod_constraint(scene, self.refinement_lod_constraint);
        self.apply_reveal(scene, 0.0);
        self.phase = ShowcasePhase::Reveal { elapsed: 0.0 };
        self.paused = false;
        log::info!(
            "Coarse GPU frame is ready; {:?} LOD and {} Cinematic Effect started",
            self.refinement_lod_constraint,
            self.reveal_profile.label()
        );
    }

    fn finish_initial_load(&mut self, scene: &mut Scene) {
        self.set_lod_constraint(scene, self.refinement_lod_constraint);
        if let Some(node) = self.cloud_node {
            scene.set_gaussian_presentation(node, GaussianPresentation::default());
        }
        self.phase = ShowcasePhase::Complete;
        self.paused = false;
        log::info!(
            "Coarse GPU frame is ready; {:?} native LOD is active (Cinematic Effect remains opt-in)",
            self.refinement_lod_constraint
        );
    }

    fn begin_replay(&mut self, scene: &mut Scene, baseline_frame: Option<u64>) {
        let Some(node) = self.cloud_node else {
            return;
        };
        scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::CoarsestOnly);
        self.active_lod_constraint = GaussianLodConstraint::CoarsestOnly;
        self.apply_reveal(scene, 0.0);
        self.phase = ShowcasePhase::Replay {
            baseline_frame,
            stable_frames: 0,
        };
        self.paused = false;
        self.cinematic_effect_played = false;
    }

    fn set_lod_constraint(&mut self, scene: &mut Scene, constraint: GaussianLodConstraint) {
        if self.active_lod_constraint == constraint {
            return;
        }
        if let Some(node) = self.cloud_node {
            scene.set_gaussian_lod_constraint(node, constraint);
            self.active_lod_constraint = constraint;
        }
    }

    fn apply_reveal(&mut self, scene: &mut Scene, progress: f32) {
        let Some(node) = self.cloud_node else {
            return;
        };
        let presentation = build_reveal_presentation(
            self.reveal_profile,
            self.tuning,
            RevealGeometry {
                center: self.reveal_center,
                coverage_radius: self.reveal_coverage_radius,
                end_radius: self.reveal_end_radius,
                style_radius: self.reveal_style_radius,
            },
            progress,
        );
        scene.set_gaussian_presentation(node, presentation);
    }

    fn apply_camera_placement(&mut self, scene: &mut Scene, placement: CameraPlacement) {
        self.camera_home = placement.home;
        self.camera_home_target = placement.target;
        self.camera_target = placement.target;
        self.controls = OrbitControls::new(placement.home, placement.target);
        self.controls.enable_pan = true;
        self.controls.zoom_speed =
            showcase_zoom_speed(placement.min_distance, placement.max_distance);
        self.controls.min_distance = placement.min_distance;
        self.controls.max_distance = placement.max_distance;
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            transform.position = placement.home;
            transform.look_at(placement.target, Vec3::Y);
            camera.set_fov(placement.fov_radians);
            camera.set_near(placement.near_plane);
            camera.set_far(placement.far_plane);
        });
    }

    fn apply_camera_framing(&mut self, scene: &mut Scene) -> Result<(), String> {
        let frame = self
            .showcase_frame
            .ok_or_else(|| "no Gaussian asset has been framed".to_string())?;
        let placement = camera_placement(frame, self.camera_framing, self.authored_camera)?;
        self.apply_camera_placement(scene, placement);
        Ok(())
    }

    fn capture_authored_camera(&mut self, scene: &mut Scene) -> Result<(), String> {
        let captured = {
            let (transform, camera) = scene
                .main_camera_bundle()
                .ok_or_else(|| "the showcase has no active camera".to_string())?;
            AuthoredCamera {
                home: transform.position,
                target: self.camera_target,
                fov_radians: camera.fov(),
            }
        };
        self.authored_camera = Some(captured);
        self.camera_framing.mode = CameraFramingMode::Authored;
        self.auto_orbit = false;
        self.apply_camera_framing(scene)
    }

    fn update_camera(&mut self, scene: &mut Scene, input: &Input, dt: f32) {
        let interacting = input.get_mouse_button(MouseButton::Left)
            || input.get_mouse_button(MouseButton::Right)
            || input.scroll_delta().length_squared() > 0.0;
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            if self.auto_orbit && !interacting && self.asset_framed {
                self.controls
                    .rotate_azimuth(AUTO_ORBIT_RADIANS_PER_SECOND * dt);
            }
            self.controls.update(transform, input, camera.fov(), dt);
            self.camera_target = self.controls.target();
        });
    }

    fn reset_camera(&mut self, scene: &mut Scene) {
        self.camera_target = self.camera_home_target;
        self.controls.set_target(self.camera_home_target);
        self.controls.set_position(self.camera_home);
        let _ = scene.edit_main_camera_bundle(|transform, _| {
            transform.position = self.camera_home;
            transform.look_at(self.camera_home_target, Vec3::Y);
        });
    }

    fn render_ui(
        &mut self,
        context: &egui::Context,
        stream: Option<StreamUiStats>,
        residency: Option<GaussianResidencyStats>,
        workset: Option<GaussianWorksetStats>,
        source_presentation: Option<SourcePresentationUiStats>,
    ) -> UiActions {
        let mut actions = UiActions::default();
        let initial_tuning = self.tuning;
        let initial_camera_framing = self.camera_framing;

        egui::Window::new("Gaussian LOD title")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(20.0, 20.0))
            .default_width(410.0)
            .show(context, |ui| {
                ui.heading("MGS NATIVE STREAMING");
                ui.label(
                    egui::RichText::new(format!(
                        "Page → Region → Representation · {} Cinematic Effect",
                        self.reveal_profile.label()
                    ))
                    .color(egui::Color32::from_rgb(112, 206, 255)),
                );
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(self.phase.label())
                        .strong()
                        .color(egui::Color32::from_rgb(116, 229, 190)),
                );
                ui.small(format!("Active: {}", self.source_label));
                if let Some(kind) = self.asset_source_kind {
                    ui.small(kind.label());
                }
                ui.add_space(6.0);

                match &self.source_load_state {
                    SourceLoadState::Idle => {
                        if self.asset_handle.is_none() {
                            ui.label("Choose a native MGS source to begin.");
                            ui.small("SSOG remains available as a compatibility comparison.");
                        }
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    SourceLoadState::Selecting => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("Waiting for source selection…");
                        });
                    }
                    SourceLoadState::Loading(label) => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(format!("Loading {label}…"));
                        });
                    }
                    SourceLoadState::Error(error) => {
                        ui.colored_label(egui::Color32::from_rgb(255, 176, 96), error);
                    }
                }

                #[cfg(not(target_arch = "wasm32"))]
                {
                    let source_busy = self.picker_request.is_some();
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                !source_busy,
                                egui::Button::new("Open stream file…"),
                            )
                            .clicked()
                        {
                            actions.source = SourceUiAction::OpenStream;
                        }
                        if ui
                            .add_enabled(
                                !source_busy,
                                egui::Button::new("Open stream folder…"),
                            )
                            .clicked()
                        {
                            actions.source = SourceUiAction::OpenFolder;
                        }
                    });
                    ui.small(
                        "Folders auto-detect one loose MGS or SSOG root manifest. A launch argument or MYTH_GAUSSIAN_ASSET remains optional.",
                    );
                }
                #[cfg(target_arch = "wasm32")]
                {
                    ui.horizontal(|ui| {
                        ui.add_sized(
                            [310.0, 24.0],
                            egui::TextEdit::singleline(&mut self.web_source_input)
                                .hint_text("https://…/scene.mgs"),
                        );
                        if ui.button("Load URL").clicked()
                        {
                            actions.source = SourceUiAction::LoadUrl;
                        }
                    });
                    ui.small(
                        "Use a hosted .mgs, loose .myth-gaussian-stream.json, or SSOG lod-meta.json URL.",
                    );
                }
            });

        egui::Window::new("Gaussian LOD telemetry")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-20.0, 20.0))
            .default_width(290.0)
            .show(context, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("LIVE STREAM");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(format!("{:.1} FPS", self.fps_counter.current_fps));
                    });
                });
                ui.separator();
                if let Some(stream) = stream {
                    ui.label(
                        egui::RichText::new(stream.kind.label())
                            .strong()
                            .color(egui::Color32::from_rgb(116, 229, 190)),
                    );
                    ui.label(format!(
                        "LOD tiers  {}   coarse / fine  {} / {}",
                        stream.lod_levels,
                        format_splats(stream.coarse_splats),
                        format_splats(stream.finest_splats),
                    ));
                    if stream.single_level {
                        ui.small(match stream.kind {
                            StreamSourceKind::MythGaussianStream => {
                                "LOD0 only · native paged single-level stream"
                            }
                            StreamSourceKind::StreamedSog => {
                                "Single-level SSOG compatibility stream"
                            }
                        });
                    }
                    ui.small("FETCH  →  DECODE  →  CPU READY  →  GPU  →  DRAW");
                    match stream.detail {
                        StreamUiDetail::Mgs {
                            transport,
                            regions,
                            representations,
                            pages_total,
                            pages_ready,
                            live_demands,
                            queued_demands,
                            in_flight_demands,
                            cpu_ready_demands,
                            failed_demands,
                            range_requests,
                            resource_fetches,
                            decoded_pages,
                            fetch_wall_time_ns,
                            decode_wall_time_ns,
                            evictions,
                        } => {
                            let transport = match transport {
                                MythGaussianStreamTransportKind::Packed => "Packed .mgs",
                                MythGaussianStreamTransportKind::Loose => "Loose manifest",
                            };
                            ui.label(format!(
                                "{transport} · {regions} Regions · {representations} Reps"
                            ));
                            ui.label(format!("Pages  {pages_ready} / {pages_total} CPU-ready"));
                            ui.label(format!(
                                "Demands  {cpu_ready_demands} ready · {in_flight_demands} in-flight · {queued_demands} queued"
                            ));
                            ui.small(format!(
                                "{live_demands} live · {resource_fetches} resources / {range_requests} ranges fetched in {:.1} ms",
                                nanoseconds_to_milliseconds(fetch_wall_time_ns)
                            ));
                            ui.small(format!(
                                "{decoded_pages} Pages decoded in {:.1} ms · {evictions} evictions",
                                nanoseconds_to_milliseconds(decode_wall_time_ns)
                            ));
                            if failed_demands > 0 {
                                ui.colored_label(
                                    egui::Color32::from_rgb(255, 176, 96),
                                    format!("{failed_demands} MGS demands failed"),
                                );
                            }
                        }
                        StreamUiDetail::StreamedSog {
                            requested,
                            queued,
                            loading,
                            ready,
                            failed,
                            successful_fetches,
                            successful_decodes,
                            fetch_wall_time_ns,
                            decode_wall_time_ns,
                            evictions,
                        } => {
                            ui.label(format!(
                                "Chunks  {ready} ready · {loading} loading · {queued} queued"
                            ));
                            ui.small(format!(
                                "{requested} requested · {successful_fetches} fetched in {:.1} ms",
                                nanoseconds_to_milliseconds(fetch_wall_time_ns)
                            ));
                            ui.small(format!(
                                "{successful_decodes} decoded in {:.1} ms · {evictions} evictions",
                                nanoseconds_to_milliseconds(decode_wall_time_ns)
                            ));
                            if failed > 0 {
                                ui.colored_label(
                                    egui::Color32::from_rgb(255, 176, 96),
                                    format!("{failed} SSOG chunk requests failed"),
                                );
                            }
                        }
                    }
                    ui.label(format!(
                        "CPU cache  {:.1} MiB   revision {}",
                        bytes_to_mib(stream.cache_bytes),
                        stream.cache_revision
                    ));
                } else if self.pending_source.is_some() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        let source = self
                            .pending_source
                            .as_ref()
                            .map_or("Gaussian stream", |pending| pending.kind.label());
                        ui.label(format!("Opening {source}…"));
                    });
                } else {
                    ui.label("No active stream telemetry");
                }
                if let Some(source) = source_presentation {
                    ui.label(format!(
                        "Regions  {} demand → {} CPU → {} GPU → {} draw",
                        source.demanded, source.cpu_ready, source.gpu_resident, source.drawn
                    ));
                    ui.small(format!(
                        "{} selected splats · LOD {}",
                        format_splats(source.selected_splats),
                        if source.lod_settled {
                            "settled"
                        } else {
                            "refining"
                        }
                    ));
                }
                if let Some(residency) = residency {
                    ui.label(format!(
                        "GPU cache (global)  {:.1} MiB · {} units",
                        bytes_to_mib(residency.resident_source_bytes()),
                        residency.resident_units()
                    ));
                }
                if let Some(workset) = workset {
                    ui.label(format!(
                        "Workset (global)  {} / {} candidate splats",
                        format_splats(workset.selected_splats()),
                        format_splats(workset.candidate_splats())
                    ));
                }
                ui.small(format!(
                    "LOD constraint  {}",
                    match self.active_lod_constraint {
                        GaussianLodConstraint::Progressive => "Progressive",
                        GaussianLodConstraint::Adaptive => "Adaptive",
                        GaussianLodConstraint::CoarsestOnly => "Coarsest only",
                        _ => "Custom",
                    }
                ));

                let mut refinement_lod = self.refinement_lod_constraint;
                egui::ComboBox::from_label("Refinement mode")
                    .selected_text(match refinement_lod {
                        GaussianLodConstraint::Progressive => "Progressive (recommended)",
                        GaussianLodConstraint::Adaptive => "Adaptive",
                        _ => "Custom",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut refinement_lod,
                            GaussianLodConstraint::Progressive,
                            "Progressive (recommended)",
                        );
                        ui.selectable_value(
                            &mut refinement_lod,
                            GaussianLodConstraint::Adaptive,
                            "Adaptive",
                        );
                    });
                if refinement_lod != self.refinement_lod_constraint {
                    actions.refinement_lod = Some(refinement_lod);
                }
                ui.small(match refinement_lod {
                    GaussianLodConstraint::Progressive => {
                        "Progressive commits authored tiers in order; this is the default MGS path."
                    }
                    GaussianLodConstraint::Adaptive => {
                        "Adaptive may jump directly to the representation selected for the current view."
                    }
                    _ => "Application-defined LOD constraint.",
                });

                ui.separator();
                let mut selected_profile = self.reveal_profile;
                egui::ComboBox::from_label("Cinematic Effect")
                    .selected_text(selected_profile.label())
                    .show_ui(ui, |ui| {
                        for profile in RevealProfile::ALL {
                            ui.selectable_value(
                                &mut selected_profile,
                                profile,
                                profile.label(),
                            );
                        }
                    });
                if selected_profile != self.reveal_profile {
                    actions.reveal_profile = Some(selected_profile);
                }
                ui.small("Optional and measurable: reveal effects add shader work. 1/2/3 select · H hides UI");

                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            self.asset_framed,
                            egui::Button::new(if self.cinematic_effect_played {
                                "↻ Replay Effect  R"
                            } else {
                                "▶ Play Effect  R"
                            }),
                        )
                        .clicked()
                    {
                        actions.replay = true;
                    }
                    let pause_label = if self.paused {
                        "▶ Resume"
                    } else {
                        "Ⅱ Pause"
                    };
                    if ui
                        .add_enabled(
                            matches!(self.phase, ShowcasePhase::Reveal { .. }),
                            egui::Button::new(pause_label),
                        )
                        .clicked()
                    {
                        actions.toggle_pause = true;
                    }
                    if ui
                        .add_enabled(self.asset_framed, egui::Button::new("⌂ Camera"))
                        .clicked()
                    {
                        actions.camera = CameraUiAction::Reset;
                    }
                });
                ui.checkbox(&mut self.auto_orbit, "Cinematic auto orbit");
                ui.small("Mouse: left-drag orbit · right-drag move target · wheel zoom");
                ui.collapsing("Camera framing", |ui| {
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
                            ui.small("Reset returns to the captured Hero view.");
                        }
                    }
                    if ui
                        .add_enabled(
                            self.asset_framed,
                            egui::Button::new("Use current view as Hero"),
                        )
                        .clicked()
                    {
                        actions.camera = CameraUiAction::CaptureAuthored;
                    }
                    ui.small("Metric Hero assumes the asset uses a real-world scale.");
                });

                ui.collapsing("Advanced Cinematic Effect", |ui| {
                    match self.reveal_profile {
                        RevealProfile::CompactBand => {
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.compact_duration,
                                    2.0..=12.0,
                                )
                                .text("Duration")
                                .suffix(" s"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.compact_dot_scale,
                                    0.005..=0.12,
                                )
                                .text("Dot scale"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.compact_tint_strength,
                                    0.0..=1.0,
                                )
                                .text("Mix tint"),
                            );
                        }
                        RevealProfile::DelayedDualWave => {
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.dual_wave_duration,
                                    2.0..=12.0,
                                )
                                .text("Duration")
                                .suffix(" s"),
                            );
                            let maximum_delay =
                                (self.tuning.dual_wave_duration - 0.25).max(0.0);
                            self.tuning.wave_delay =
                                self.tuning.wave_delay.min(maximum_delay);
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.wave_delay,
                                    0.0..=maximum_delay,
                                )
                                .text("Restore delay")
                                .suffix(" s"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.dual_wave_dot_size,
                                    0.0005..=0.05,
                                )
                                .logarithmic(true)
                                .text("Dot size")
                                .suffix(" u"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.dual_wave_tint_strength,
                                    0.0..=1.0,
                                )
                                .text("Additive tint"),
                            );
                        }
                        RevealProfile::GridEruption => {
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.grid_duration,
                                    2.0..=12.0,
                                )
                                .text("Duration")
                                .suffix(" s"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.grid_block_count,
                                    GaussianGridReveal::MIN_BLOCK_COUNT
                                        ..=GaussianGridReveal::MAX_BLOCK_COUNT,
                                )
                                .text("Block count"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.grid_block_size_fraction,
                                    0.03..=0.20,
                                )
                                .text("Block / radius"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.tuning.grid_dot_size_fraction,
                                    0.00005..=0.001,
                                )
                                .logarithmic(true)
                                .text("Dot / radius"),
                            );
                        }
                    }
                    if !matches!(self.reveal_profile, RevealProfile::GridEruption) {
                        ui.add(
                            egui::Slider::new(
                                &mut self.tuning.band_width_fraction,
                                0.01..=0.12,
                            )
                            .text("Wave width"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.tuning.lift_fraction, 0.0..=0.08)
                                .text("Lift"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut self.tuning.oscillation_fraction,
                                0.0..=0.04,
                            )
                            .text("Oscillation"),
                        );
                    }
                    match self.reveal_profile {
                        RevealProfile::CompactBand => {}
                        RevealProfile::DelayedDualWave => {
                            ui.small(
                                "Native LOD streams throughout playback; the restore wave starts after the authored delay.",
                            );
                        }
                        RevealProfile::GridEruption => {
                            ui.small(
                                "Block size, dot size, and eruption delay are normalized to the active asset radius.",
                            );
                        }
                    }
                });
            });

        if self.tuning != initial_tuning {
            actions.replay = true;
        }
        if self.camera_framing != initial_camera_framing
            && self.asset_framed
            && matches!(actions.camera, CameraUiAction::None)
        {
            actions.camera = CameraUiAction::ApplyFraming;
        }
        let display_profile = actions.reveal_profile.unwrap_or(self.reveal_profile);
        egui::Window::new("Gaussian LOD timeline")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -22.0))
            .fixed_size(egui::vec2(520.0, 68.0))
            .show(context, |ui| {
                let duration = self.tuning.duration(display_profile);
                let effect_ready =
                    matches!(self.phase, ShowcasePhase::Complete) && !self.cinematic_effect_played;
                let progress = if effect_ready {
                    0.0
                } else if actions.replay || actions.reveal_profile.is_some() {
                    0.12
                } else {
                    self.phase.timeline_progress(duration)
                };
                ui.add(
                    egui::ProgressBar::new(progress)
                        .desired_width(490.0)
                        .show_percentage(),
                );
                ui.horizontal(|ui| {
                    ui.small(if effect_ready { "OPT-IN" } else { "COARSE" });
                    ui.add_space(83.0);
                    ui.small("GPU READY");
                    ui.add_space(75.0);
                    ui.small(if effect_ready {
                        "EFFECT READY"
                    } else {
                        display_profile.timeline_label()
                    });
                    ui.add_space(72.0);
                    ui.small(match self.refinement_lod_constraint {
                        GaussianLodConstraint::Progressive => "PROGRESSIVE",
                        GaussianLodConstraint::Adaptive => "ADAPTIVE",
                        _ => "CUSTOM LOD",
                    });
                });
            });

        actions
    }
}

fn queue_mgs_source(
    source: String,
    label: String,
    assets: AssetServer,
    tx: Sender<SourceEvent>,
    request_id: u64,
) {
    execute_future(async move {
        match assets.load_myth_gaussian_stream_async(source.clone()).await {
            Ok(handle) => {
                let _ = tx.send(SourceEvent::MgsLoaded {
                    request_id,
                    handle,
                    label,
                    diagnostic_source: source,
                });
            }
            Err(error) => {
                let _ = tx.send(SourceEvent::MgsLoadError {
                    request_id,
                    diagnostic_source: source,
                    error: error.to_string(),
                });
            }
        }
    });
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
mod tests {
    use super::*;

    #[test]
    fn source_classification_prefers_native_mgs_and_keeps_ssog_compatibility() {
        assert_eq!(
            stream_source_kind("scene.mgs"),
            Some(StreamSourceKind::MythGaussianStream)
        );
        assert_eq!(
            stream_source_kind("https://example.test/SCENE.myth-gaussian-stream.json?rev=4"),
            Some(StreamSourceKind::MythGaussianStream)
        );
        assert_eq!(
            stream_source_kind("https://example.test/SCENE.MGS?rev=4"),
            Some(StreamSourceKind::MythGaussianStream)
        );
        assert_eq!(
            stream_source_kind("https://example.test/ssog/lod-meta.json#asset"),
            Some(StreamSourceKind::StreamedSog)
        );
        assert_eq!(stream_source_kind("SCENE.MYTH-GAUSSIAN-STREAM.JSON"), None);
        assert_eq!(stream_source_kind("LOD-META.JSON"), None);
        assert_eq!(stream_source_kind("scene.sog"), None);
        assert_eq!(
            StreamSourceKind::MythGaussianStream.renderer_kind(),
            GaussianStreamingSourceKind::MythGaussianStream
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_source_normalization_discovers_loose_mgs_directories() {
        let directory =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mgs-1.0-fc/loose");
        let (source, kind) = normalize_native_source(&directory).unwrap();

        assert_eq!(kind, StreamSourceKind::MythGaussianStream);
        assert_eq!(source, directory.join("scene.myth-gaussian-stream.json"));
        assert_eq!(
            normalize_native_source(directory.join("scene.mgs"))
                .unwrap()
                .1,
            StreamSourceKind::MythGaussianStream
        );
        assert_eq!(
            normalize_native_source(directory.join(SSOG_MANIFEST_FILENAME))
                .unwrap()
                .1,
            StreamSourceKind::StreamedSog
        );
    }

    #[test]
    fn mgs_lod_summary_counts_authored_tiers_not_sparse_level_numbers() {
        let mut sparse: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../tests/fixtures/mgs-1.0-fc/loose/scene.myth-gaussian-stream.json"
        ))
        .unwrap();
        sparse["representations"][1]["geometricError"] = serde_json::Value::Null;
        sparse["representations"][2]["geometricError"] = serde_json::Value::Null;
        sparse["representations"][2]["level"] = serde_json::json!(7);
        let sparse = serde_json::to_vec(&sparse).unwrap();
        let manifest = myth::gaussian::stream::parse_gaussian_stream(&sparse).unwrap();

        let (tiers, finest_splats, coarse_splats) =
            GaussianLodStreamingDemo::mgs_lod_summary(&manifest);

        assert_eq!(tiers, 2);
        assert_eq!(finest_splats, 65);
        assert_eq!(coarse_splats, 3);
    }

    fn camera_test_frame() -> ShowcaseFrame {
        ShowcaseFrame {
            target: Vec3::new(3.0, 4.0, 5.0),
            presentation_radius: 24.0,
            focus_radius: 40.0,
            root_cover_radius: 120.0,
            reveal_end_radius: 130.0,
        }
    }

    #[test]
    fn metric_hero_uses_a_normalized_fixed_world_distance() {
        let frame = camera_test_frame();
        let placement = camera_placement(frame, CameraFraming::default(), None).unwrap();
        let offset = placement.home - frame.target;

        assert!((offset.length() - HERO_CAMERA_DISTANCE_METERS).abs() <= 1.0e-5);
        assert!(
            offset
                .normalize()
                .dot(SHOWCASE_CAMERA_DIRECTION.normalize())
                >= 1.0 - 1.0e-6
        );

        let scaled = CameraFraming {
            world_units_per_meter: 2.0,
            ..CameraFraming::default()
        };
        let placement = camera_placement(frame, scaled, None).unwrap();
        assert!((placement.home.distance(frame.target) - 110.0).abs() <= 1.0e-5);
    }

    #[test]
    fn fit_content_preserves_the_previous_camera_expression() {
        let frame = camera_test_frame();
        let framing = CameraFraming {
            mode: CameraFramingMode::FitContent,
            ..CameraFraming::default()
        };
        let placement = camera_placement(frame, framing, None).unwrap();
        let expected = frame.target
            + SHOWCASE_CAMERA_DIRECTION * (frame.presentation_radius * CINEMATIC_CAMERA_PULL_IN);

        assert!((placement.home - expected).length() <= f32::EPSILON);
        assert_eq!(placement.target, frame.target);
    }

    #[test]
    fn metric_hero_orbit_limits_do_not_push_large_scenes_away() {
        let frame = ShowcaseFrame {
            presentation_radius: 1_000.0,
            focus_radius: 1_500.0,
            root_cover_radius: 2_000.0,
            ..camera_test_frame()
        };
        let placement = camera_placement(frame, CameraFraming::default(), None).unwrap();
        let distance = placement.home.distance(placement.target);

        assert!(placement.min_distance <= distance);
        assert!(placement.max_distance >= distance);
        assert!(placement.far_plane >= distance + frame.root_cover_radius);
        assert!(placement.near_plane > 0.0);
        assert!(placement.near_plane < placement.far_plane);
    }

    #[test]
    fn authored_camera_is_exact_and_invalid_metric_settings_are_rejected() {
        let frame = camera_test_frame();
        let authored = AuthoredCamera {
            home: Vec3::new(-7.0, 8.0, 19.0),
            target: Vec3::new(1.0, 2.0, 3.0),
            fov_radians: 60.0_f32.to_radians(),
        };
        let framing = CameraFraming {
            mode: CameraFramingMode::Authored,
            ..CameraFraming::default()
        };
        let placement = camera_placement(frame, framing, Some(authored)).unwrap();
        assert_eq!(placement.home, authored.home);
        assert_eq!(placement.target, authored.target);
        assert_eq!(
            placement.fov_radians.to_bits(),
            authored.fov_radians.to_bits()
        );

        let invalid = CameraFraming {
            distance_meters: f32::NAN,
            ..CameraFraming::default()
        };
        assert!(camera_placement(frame, invalid, None).is_err());
        assert!(camera_placement(frame, framing, None).is_err());
    }

    #[test]
    fn compact_profile_preserves_the_cinematic_focus_checkpoint() {
        let style_radius = 190.0;
        let end_radius = 468.0;
        let focus_fraction = style_radius / end_radius;

        assert_eq!(
            compact_radius_progress(0.0, style_radius, end_radius).to_bits(),
            0.0_f32.to_bits()
        );
        assert!(
            (compact_radius_progress(CINEMATIC_FOCUS_PHASE, style_radius, end_radius)
                - focus_fraction)
                .abs()
                <= f32::EPSILON
        );
        assert_eq!(
            compact_radius_progress(1.0, style_radius, end_radius).to_bits(),
            1.0_f32.to_bits()
        );
    }

    #[test]
    fn delayed_dual_wave_clamps_its_visual_restore_delay() {
        let tuning = RevealTuning::default();
        let delay = tuning.clamped_wave_delay();

        assert_eq!(delay.to_bits(), tuning.wave_delay.to_bits());
        assert!(delay < tuning.dual_wave_duration);

        let shortened = RevealTuning {
            dual_wave_duration: 2.0,
            wave_delay: 4.0,
            ..tuning
        };
        assert_eq!(shortened.clamped_wave_delay().to_bits(), 1.9_f32.to_bits());
    }

    #[test]
    fn grid_profile_preserves_wall_time_and_outer_coverage_across_asset_scales() {
        let tuning = RevealTuning::default();
        let end_radius = 468.0;
        let delay = grid_delay_for_duration(end_radius, tuning.grid_duration);
        let completion = end_radius * delay
            + GRID_FLIGHT_DURATION_SECONDS
            + GRID_LAND_DURATION_SECONDS.max(GaussianGridReveal::LANDING_MORPH_DURATION);
        let coverage_radius = 434.0;
        let (grid_end_radius, block_size, _) =
            grid_reveal_dimensions(coverage_radius, 0.20, tuning.grid_dot_size_fraction);

        assert!(
            (completion - tuning.grid_duration).abs() <= 4.0 * f32::EPSILON * tuning.grid_duration
        );
        assert!(
            grid_end_radius - GaussianGridReveal::BLOCK_HALF_DIAGONAL * block_size
                >= coverage_radius
        );
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to create the LOD showcase async runtime");
    #[cfg(not(target_arch = "wasm32"))]
    let _runtime_guard = runtime.enter();

    App::new()
        .with_title("Myth Engine — MGS Native LOD Streaming")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianLodStreamingDemo>()
}
