//! [gallery]
//! name = "3DGS LOD Streaming Reveal"
//! category = "Gaussian Splatting"
//! description = "Cinematic coarse-to-fine Streamed SOG playback with switchable compact, dual-wave, and grid reveals."
//! instructions = "Choose a Streamed SOG source, select a Reveal profile (1/2/3), press R to replay, and H to hide the UI."
//! order = 530
//! features = ["3dgs-sog"]
//!

#![allow(clippy::doc_link_with_quotes)]

use std::any::Any;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{Receiver, Sender, channel};

#[cfg(target_arch = "wasm32")]
use myth::assets::validate_http_asset_source;
use myth::assets::{asset_diagnostic_for_log, asset_source_for_log};
use myth::prelude::*;
use myth::resources::{GaussianAssetHandle, Input, Key, MouseButton};
use myth::{GaussianGridReveal, GaussianInstance, GaussianLodConstraint, GaussianPresentation};
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

#[path = "support/gaussian_reveal_showcase.rs"]
mod gaussian_reveal_showcase;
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
use gaussian_streamed_framing::derive_streamed_showcase_frame;

const AUTO_ORBIT_RADIANS_PER_SECOND: f32 = 0.055;
const STREAM_STATS_REFRESH_SECONDS: f32 = 0.2;

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
}

fn bytes_to_mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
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

#[cfg(target_arch = "wasm32")]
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

#[cfg(not(target_arch = "wasm32"))]
fn normalize_native_source(requested: impl AsRef<Path>) -> Result<PathBuf, String> {
    let mut path = requested.as_ref().to_path_buf();
    if path.is_dir() {
        path.push("lod-meta.json");
    }
    if path
        .file_name()
        .and_then(|name| name.to_str())
        .is_none_or(|name| name != "lod-meta.json")
    {
        return Err(format!(
            "'{}' is not a Streamed SOG source; expected a directory or lod-meta.json",
            path.display()
        ));
    }
    Ok(path)
}

#[cfg(not(target_arch = "wasm32"))]
fn native_launch_source() -> Result<Option<PathBuf>, String> {
    let requested = std::env::args_os()
        .nth(1)
        .or_else(|| std::env::var_os("MYTH_GAUSSIAN_ASSET"));
    requested.map(normalize_native_source).transpose()
}

#[cfg(target_arch = "wasm32")]
fn validate_web_source(source: &str) -> Result<String, String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("Enter a Streamed SOG lod-meta.json URL".to_string());
    }
    if source_filename(source) != "lod-meta.json" {
        return Err("The URL must identify a Streamed SOG lod-meta.json".to_string());
    }
    let location = web_sys::window()
        .ok_or_else(|| "browser window is unavailable".to_string())?
        .location();
    let href = location
        .href()
        .map_err(|error| format!("failed to read page URL: {error:?}"))?;
    validate_http_asset_source(source, &href).map_err(|error| {
        asset_diagnostic_for_log(&format!("invalid Streamed SOG URL: {error}"), source)
    })?;
    Ok(source.to_string())
}

#[cfg(target_arch = "wasm32")]
fn web_launch_source() -> Result<Option<String>, String> {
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
            Self::AwaitingSource => "CHOOSE A STREAMED SOG",
            Self::Loading => "STREAMING COARSE LOD",
            Self::WaitingGpu { .. } => "PREPARING GPU",
            Self::Reveal { .. } => "REVEAL PLAYBACK",
            Self::Complete => "ADAPTIVE LOD",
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
    handle: GaussianAssetHandle,
    label: String,
    diagnostic_source: String,
}

#[cfg(not(target_arch = "wasm32"))]
enum SourcePickerEvent {
    Selected { request_id: u64, path: PathBuf },
    Cancelled { request_id: u64 },
}

#[derive(Debug, Clone, Copy, Default)]
struct StreamUiStats {
    source_identity: u64,
    cache_revision: u64,
    requested: u32,
    queued: u32,
    loading: u32,
    ready: u32,
    failed: u32,
    cache_bytes: u64,
    lod_levels: u32,
    finest_splats: u64,
    coarse_splats: u64,
}

#[derive(Debug, Clone, Copy, Default)]
enum SourceUiAction {
    #[default]
    None,
    #[cfg(not(target_arch = "wasm32"))]
    OpenManifest,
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
    source: SourceUiAction,
}

struct GaussianLodStreamingDemo {
    ui_pass: UiPass,
    ui_visibility: ShowcaseUiVisibility,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    cloud_node: Option<NodeHandle>,
    asset_handle: Option<GaussianAssetHandle>,
    pending_source: Option<PendingSource>,
    source_load_state: SourceLoadState,
    request_serial: u64,
    #[cfg(not(target_arch = "wasm32"))]
    source_event_tx: Sender<SourcePickerEvent>,
    #[cfg(not(target_arch = "wasm32"))]
    source_event_rx: Receiver<SourcePickerEvent>,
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
    showcase_frame: Option<ShowcaseFrame>,
    camera_framing: CameraFraming,
    authored_camera: Option<AuthoredCamera>,
    camera_target: Vec3,
    camera_home: Vec3,
    camera_home_target: Vec3,
    tuning: RevealTuning,
    paused: bool,
    auto_orbit: bool,
    cached_stream_stats: Option<(GaussianAssetHandle, StreamUiStats)>,
    stream_stats_refresh_remaining: f32,
    cached_residency_stats: Option<GaussianResidencyStats>,
    cached_workset_stats: Option<GaussianWorksetStats>,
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

        #[cfg(not(target_arch = "wasm32"))]
        let (source_event_tx, source_event_rx) = channel();
        #[cfg(not(target_arch = "wasm32"))]
        let (pending_source, source_load_state, source_label, phase, request_serial) =
            match native_launch_source() {
                Ok(Some(path)) => {
                    let diagnostic_source = path.to_string_lossy().into_owned();
                    let label = asset_source_for_log(&diagnostic_source);
                    let handle = engine.assets.load_gaussian_sog(path);
                    (
                        Some(PendingSource {
                            request_id: 1,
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
            .unwrap_or_default();
        #[cfg(target_arch = "wasm32")]
        let (pending_source, source_load_state, source_label, phase, request_serial) = match launch
        {
            Ok(Some(source)) => {
                let label = asset_source_for_log(&source);
                let handle = engine.assets.load_gaussian_sog(source.clone());
                (
                    Some(PendingSource {
                        request_id: 1,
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
            pending_source,
            source_load_state,
            request_serial,
            #[cfg(not(target_arch = "wasm32"))]
            source_event_tx,
            #[cfg(not(target_arch = "wasm32"))]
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
            showcase_frame: None,
            camera_framing: CameraFraming::default(),
            authored_camera: None,
            camera_target,
            camera_home,
            camera_home_target: camera_target,
            tuning: RevealTuning::default(),
            paused: false,
            auto_orbit: true,
            cached_stream_stats: None,
            stream_stats_refresh_remaining: 0.0,
            cached_residency_stats: None,
            cached_workset_stats: None,
            renderer_stats_refresh_remaining: 0.0,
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
        #[cfg(not(target_arch = "wasm32"))]
        self.handle_source_picker_events(&engine.assets);

        // Presentation evidence is only part of source hand-off and the
        // WaitingGpu/Replay state machine. Once the showcase reaches its
        // steady Reveal/Complete path, do not acquire the renderer telemetry
        // lock every frame merely to obtain an unused snapshot.
        let presentation_required = self.pending_source.is_some()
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
        let (residency, workset) = self.sample_renderer_stats(engine, frame.dt);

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
        self.ui_pass.begin_frame(winit_window);
        let context = self.ui_pass.context().clone();
        let actions = if self.ui_visibility.is_visible() {
            self.render_ui(&context, stream_stats, residency, workset)
        } else {
            UiActions::default()
        };
        self.ui_pass.end_frame(winit_window);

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

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "3DGS LOD Streaming — {} · {} | {:.1} FPS",
                self.reveal_profile.label(),
                self.phase.label(),
                fps
            ));
        }

        match actions.source {
            SourceUiAction::None => {}
            #[cfg(not(target_arch = "wasm32"))]
            SourceUiAction::OpenManifest => self.open_source_picker(false),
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
        handle: GaussianAssetHandle,
        label: String,
        diagnostic_source: String,
    ) {
        if let Some(previous) = self.pending_source.take()
            && previous.handle != handle
            && Some(previous.handle) != self.asset_handle
        {
            assets.gaussian_assets.remove(previous.handle);
        }
        if Some(handle) == self.asset_handle {
            self.source_label = label;
            self.source_load_state = SourceLoadState::Idle;
            return;
        }
        self.pending_source = Some(PendingSource {
            request_id,
            handle,
            label: label.clone(),
            diagnostic_source,
        });
        self.source_load_state = SourceLoadState::Loading(label);
        if self.asset_handle.is_none() {
            self.phase = ShowcasePhase::Loading;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn handle_source_picker_events(&mut self, assets: &AssetServer) {
        while let Ok(event) = self.source_event_rx.try_recv() {
            match event {
                SourcePickerEvent::Selected { request_id, path }
                    if self.picker_request == Some(request_id) =>
                {
                    self.picker_request = None;
                    match normalize_native_source(path) {
                        Ok(path) => {
                            let diagnostic_source = path.to_string_lossy().into_owned();
                            let label = asset_source_for_log(&diagnostic_source);
                            let handle = assets.load_gaussian_sog(path);
                            self.begin_pending_source(
                                assets,
                                request_id,
                                handle,
                                label,
                                diagnostic_source,
                            );
                        }
                        Err(error) => {
                            self.source_load_state = SourceLoadState::Error(error);
                            if self.asset_handle.is_none() {
                                self.phase = ShowcasePhase::AwaitingSource;
                            }
                        }
                    }
                }
                SourcePickerEvent::Cancelled { request_id }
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
                SourcePickerEvent::Selected { .. } | SourcePickerEvent::Cancelled { .. } => {}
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
                    .add_filter("Streamed SOG manifest", &["json"])
                    .pick_file()
                    .await
            };
            let event = selection.map_or(SourcePickerEvent::Cancelled { request_id }, |file| {
                SourcePickerEvent::Selected {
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
            Ok(source) => {
                let request_id = self.next_request_id();
                let label = asset_source_for_log(&source);
                let handle = assets.load_gaussian_sog(source.clone());
                self.begin_pending_source(assets, request_id, handle, label, source);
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
        let handle = self
            .asset_handle
            .or_else(|| self.pending_source.as_ref().map(|pending| pending.handle));
        let Some(handle) = handle else {
            self.cached_stream_stats = None;
            self.stream_stats_refresh_remaining = 0.0;
            return None;
        };
        let source_changed = self
            .cached_stream_stats
            .as_ref()
            .is_none_or(|(cached_handle, _)| *cached_handle != handle);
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
            self.cached_stream_stats =
                Self::read_stream_stats(assets, handle).map(|stats| (handle, stats));
            self.stream_stats_refresh_remaining = STREAM_STATS_REFRESH_SECONDS;
        }
        self.cached_stream_stats
            .filter(|(cached_handle, _)| *cached_handle == handle)
            .map(|(_, stats)| stats)
    }

    fn sample_renderer_stats(
        &mut self,
        engine: &Engine,
        dt: f32,
    ) -> (Option<GaussianResidencyStats>, Option<GaussianWorksetStats>) {
        self.renderer_stats_refresh_remaining =
            (self.renderer_stats_refresh_remaining - dt.max(0.0)).max(0.0);
        if self.ui_visibility.is_visible() && self.renderer_stats_refresh_remaining <= f32::EPSILON
        {
            self.cached_residency_stats = engine.renderer.gaussian_residency_stats();
            self.cached_workset_stats = engine.renderer.gaussian_workset_stats();
            self.renderer_stats_refresh_remaining = STREAM_STATS_REFRESH_SECONDS;
        }
        (self.cached_residency_stats, self.cached_workset_stats)
    }

    fn read_stream_stats(
        assets: &AssetServer,
        handle: GaussianAssetHandle,
    ) -> Option<StreamUiStats> {
        let snapshot = assets.streamed_sog_snapshot(handle)?;
        let stats = snapshot.stats();
        let counts = snapshot.manifest().counts();
        Some(StreamUiStats {
            source_identity: snapshot.source_identity(),
            cache_revision: snapshot.cache_revision(),
            requested: stats.requested,
            queued: stats.queued,
            loading: stats.loading,
            ready: stats.ready,
            failed: stats.failed,
            cache_bytes: stats.cache_bytes,
            lod_levels: snapshot.manifest().lod_levels(),
            finest_splats: counts.first().copied().unwrap_or(0),
            coarse_splats: counts.last().copied().unwrap_or(0),
        })
    }

    fn fail_pending_source(
        &mut self,
        assets: &AssetServer,
        pending: &PendingSource,
        error: String,
    ) {
        let is_current = self.pending_source.as_ref().is_some_and(|current| {
            current.request_id == pending.request_id && current.handle == pending.handle
        });
        if !is_current {
            return;
        }

        self.pending_source = None;
        if Some(pending.handle) != self.asset_handle {
            assets.gaussian_assets.remove(pending.handle);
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
        if let Some(asset) = assets.gaussian_assets.get(pending.handle) {
            let Some(snapshot) = assets.streamed_sog_snapshot(pending.handle) else {
                return;
            };
            let frame = match derive_streamed_showcase_frame(&asset, snapshot.manifest()) {
                Ok(frame) => frame,
                Err(error) => {
                    self.fail_pending_source(
                        assets,
                        &pending,
                        format!("Streamed SOG framing failed: {error}"),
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
                        format!("Streamed SOG camera framing failed: {error}"),
                    );
                    return;
                }
            };

            let instance = GaussianInstance::with_lod_constraint(
                pending.handle,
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
            let previous = self.asset_handle.replace(pending.handle);
            self.pending_source = None;
            self.source_label = pending.label;
            self.source_load_state = SourceLoadState::Idle;
            self.apply_reveal(scene, 0.0);
            self.phase = ShowcasePhase::WaitingGpu { baseline_frame };
            self.asset_framed = true;
            self.paused = false;
            if let Some(previous) = previous
                && previous != pending.handle
            {
                assets.gaussian_assets.remove(previous);
            }
            log::info!(
                "Streamed SOG metadata is ready; waiting for the coarse GPU presentation (view radius {:.3}, focus radius {:.3}, root coverage radius {:.3})",
                frame.presentation_radius,
                frame.focus_radius,
                frame.root_cover_radius
            );
        } else if let Some(error) = assets.gaussian_assets.get_error(pending.handle) {
            let error = asset_diagnostic_for_log(&error, &pending.diagnostic_source);
            self.fail_pending_source(
                assets,
                &pending,
                format!("Streamed SOG load failed: {error}"),
            );
        }
    }

    fn gpu_ready_after(
        handle: GaussianAssetHandle,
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
                    && source.kind() == GaussianStreamingSourceKind::StreamedSog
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
            .zip(stream.map(|stream| stream.source_identity));
        let source_ready_after = |baseline_frame| {
            source.is_some_and(|(handle, source_identity)| {
                Self::gpu_ready_after(handle, source_identity, baseline_frame, presentation)
            })
        };
        match self.phase.clone() {
            ShowcasePhase::WaitingGpu { baseline_frame } => {
                if source_ready_after(baseline_frame) {
                    self.start_reveal(scene);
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
                    self.set_adaptive_lod(scene, true);
                    if let Some(node) = self.cloud_node {
                        scene.set_gaussian_presentation(node, GaussianPresentation::default());
                    }
                    self.phase = ShowcasePhase::Complete;
                    self.paused = false;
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
        self.set_adaptive_lod(scene, true);
        self.apply_reveal(scene, 0.0);
        self.phase = ShowcasePhase::Reveal { elapsed: 0.0 };
        self.paused = false;
        log::info!(
            "Coarse GPU frame is ready; adaptive LOD and {} reveal started",
            self.reveal_profile.label()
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
    }

    fn set_adaptive_lod(&mut self, scene: &mut Scene, active: bool) {
        let constraint = if active {
            GaussianLodConstraint::Adaptive
        } else {
            GaussianLodConstraint::CoarsestOnly
        };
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
                ui.heading("STREAMED GAUSSIAN");
                ui.label(
                    egui::RichText::new(format!(
                        "Coarse-to-fine LOD · {}",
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
                ui.add_space(6.0);

                match &self.source_load_state {
                    SourceLoadState::Idle => {
                        if self.asset_handle.is_none() {
                            ui.label("Choose a Streamed SOG source to begin.");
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
                                egui::Button::new("Open lod-meta.json…"),
                            )
                            .clicked()
                        {
                            actions.source = SourceUiAction::OpenManifest;
                        }
                        if ui
                            .add_enabled(
                                !source_busy,
                                egui::Button::new("Open Streamed SOG folder…"),
                            )
                            .clicked()
                        {
                            actions.source = SourceUiAction::OpenFolder;
                        }
                    });
                    ui.small("A launch argument or MYTH_GAUSSIAN_ASSET remains optional.");
                }
                #[cfg(target_arch = "wasm32")]
                {
                    ui.horizontal(|ui| {
                        ui.add_sized(
                            [310.0, 24.0],
                            egui::TextEdit::singleline(&mut self.web_source_input)
                                .hint_text("https://…/lod-meta.json"),
                        );
                        if ui.button("Load URL").clicked()
                        {
                            actions.source = SourceUiAction::LoadUrl;
                        }
                    });
                    ui.small(
                        "Browser-local manifest files cannot resolve sibling chunks; host the folder and enter its lod-meta.json URL.",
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
                    ui.label(format!(
                        "LOD levels  {}   coarse / fine  {} / {}",
                        stream.lod_levels,
                        format_splats(stream.coarse_splats),
                        format_splats(stream.finest_splats),
                    ));
                    ui.label(format!(
                        "Chunks  {} ready · {} loading · {} queued",
                        stream.ready, stream.loading, stream.queued
                    ));
                    if stream.failed > 0 {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 176, 96),
                            format!("{} chunk requests failed", stream.failed),
                        );
                    }
                    ui.label(format!(
                        "CPU cache  {:.1} MiB   revision {}",
                        bytes_to_mib(stream.cache_bytes),
                        stream.cache_revision
                    ));
                    ui.small(format!("{} chunks currently requested", stream.requested));
                } else if self.pending_source.is_some() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Reading Streamed SOG manifest…");
                    });
                } else {
                    ui.label("No active stream telemetry");
                }
                if let Some(residency) = residency {
                    ui.label(format!(
                        "GPU source  {:.1} MiB · {} units",
                        bytes_to_mib(residency.resident_source_bytes()),
                        residency.resident_units()
                    ));
                }
                if let Some(workset) = workset {
                    ui.label(format!(
                        "Selected  {} / {} candidate splats",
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

                ui.separator();
                let mut selected_profile = self.reveal_profile;
                egui::ComboBox::from_label("Reveal profile")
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
                ui.small("Shortcuts: 1 Compact · 2 Dual Wave · 3 Grid · H Hide UI");

                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(self.asset_framed, egui::Button::new("↻ Replay  R"))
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

                ui.collapsing("Advanced reveal", |ui| {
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
                                "Adaptive LOD streams throughout playback; the restore wave starts after the authored delay.",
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
                let progress = if actions.replay || actions.reveal_profile.is_some() {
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
                    ui.small("COARSE");
                    ui.add_space(83.0);
                    ui.small("GPU READY");
                    ui.add_space(75.0);
                    ui.small(display_profile.timeline_label());
                    ui.add_space(72.0);
                    ui.small("ADAPTIVE LOD");
                });
            });

        actions
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn execute_future<F: std::future::Future<Output = ()> + Send + 'static>(future: F) {
    tokio::spawn(future);
}

#[cfg(test)]
mod tests {
    use super::*;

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
        .with_title("Myth Engine — 3DGS LOD Streaming Reveal")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianLodStreamingDemo>()
}
