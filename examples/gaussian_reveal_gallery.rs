//! [gallery]
//! name = "3DGS Reveal Gallery"
//! category = "Gaussian Splatting"
//! description = "Format-agnostic Radial, dual-wave, and grid Reveal playback for PLY, NPZ, SPZ, SOG, and Streamed SOG assets."
//! instructions = "Open a Gaussian asset, select Reveal profile 1/2/3, press R to replay, and H to hide the UI."
//! order = 535
//! features = ["3dgs-npz", "3dgs-spz", "3dgs-sog"]
//!

#![allow(clippy::doc_link_with_quotes)]

use std::any::Any;
use std::sync::mpsc::{Receiver, Sender, channel};

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[cfg(target_arch = "wasm32")]
use myth::assets::validate_http_asset_source;
use myth::assets::{asset_diagnostic_for_log, asset_source_for_log};
use myth::prelude::*;
use myth::resources::{GaussianAssetHandle, Input, Key, MouseButton};
use myth::{
    GaussianGridReveal, GaussianInstance, GaussianLodConstraint, GaussianPresentation,
    SpzUntaggedSourceFrame,
};
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

#[path = "support/gaussian_reveal_showcase.rs"]
mod gaussian_reveal_showcase;
#[path = "support/gaussian_reveal_source.rs"]
mod gaussian_reveal_source;
#[path = "support/gaussian_streamed_framing.rs"]
mod gaussian_streamed_framing;

use gaussian_reveal_showcase::{
    AuthoredCamera, CameraFraming, CameraFramingMode, CameraPlacement, DEFAULT_SHOWCASE_ZOOM_SPEED,
    RevealGeometry, RevealProfile, RevealTuning, SHOWCASE_FOV_DEGREES, ShowcaseFrame,
    ShowcaseUiVisibility, build_reveal_presentation, camera_placement,
    derive_resident_showcase_frame, showcase_zoom_speed,
};
use gaussian_reveal_source::GaussianFormat;
#[cfg(not(target_arch = "wasm32"))]
use gaussian_reveal_source::normalize_native_source;
use gaussian_streamed_framing::derive_streamed_showcase_frame;

const AUTO_ORBIT_RADIANS_PER_SECOND: f32 = 0.055;
const GPU_STABLE_FRAMES: u8 = 2;

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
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

#[cfg(not(target_arch = "wasm32"))]
fn native_launch_source() -> Result<Option<PathBuf>, String> {
    let requested = std::env::args_os()
        .nth(1)
        .or_else(|| std::env::var_os("MYTH_GAUSSIAN_ASSET"));
    requested.map(normalize_native_source).transpose()
}

#[cfg(target_arch = "wasm32")]
fn validate_web_source(source: &str) -> Result<(String, GaussianFormat), String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("Enter a Gaussian asset URL".to_string());
    }
    let format = GaussianFormat::from_name(source).ok_or_else(|| {
        "The URL must identify .ply, .npz, .spz, .sog, meta.json, or lod-meta.json".to_string()
    })?;
    let location = web_sys::window()
        .ok_or_else(|| "browser window is unavailable".to_string())?
        .location();
    let href = location
        .href()
        .map_err(|error| format!("failed to read page URL: {error:?}"))?;
    validate_http_asset_source(source, &href)
        .map_err(|error| asset_diagnostic_for_log(&error.to_string(), source))?;
    Ok((source.to_string(), format))
}

#[cfg(target_arch = "wasm32")]
fn web_launch_source() -> Result<Option<(String, GaussianFormat, SpzUntaggedSourceFrame)>, String> {
    let location = web_sys::window()
        .ok_or_else(|| "browser window is unavailable".to_string())?
        .location();
    let hash = location
        .hash()
        .map_err(|error| format!("failed to read URL fragment: {error:?}"))?;
    let params = web_sys::UrlSearchParams::new_with_str(hash.strip_prefix('#').unwrap_or(&hash))
        .map_err(|error| format!("failed to parse URL fragment: {error:?}"))?;
    let spz_frame = match params.get("spz-frame").as_deref() {
        None | Some("official-rub") => SpzUntaggedSourceFrame::OfficialRub,
        Some("splat-transform-raw-rdf") => SpzUntaggedSourceFrame::SplatTransformRawRdf,
        Some(value) => {
            return Err(format!(
                "invalid spz-frame '{value}'; expected official-rub or splat-transform-raw-rdf"
            ));
        }
    };
    params
        .get("content")
        .filter(|value| !value.trim().is_empty())
        .map(|source| {
            validate_web_source(&source).map(|(source, format)| (source, format, spz_frame))
        })
        .transpose()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceResidency {
    Resident,
    StreamedSog,
}

impl SourceResidency {
    const fn label(self) -> &'static str {
        match self {
            Self::Resident => "Resident · No streaming LOD",
            Self::StreamedSog => "Streamed SOG · Adaptive LOD",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveSource {
    handle: GaussianAssetHandle,
    format: GaussianFormat,
    residency: SourceResidency,
    source_identity: Option<u64>,
}

#[derive(Debug, Clone)]
struct PendingSource {
    request_id: u64,
    handle: GaussianAssetHandle,
    format: GaussianFormat,
    label: String,
    diagnostic_source: String,
}

#[derive(Debug, Clone, Copy)]
enum ShowcasePhase {
    AwaitingSource,
    PrimingGpu {
        baseline_frame: Option<u64>,
        stable_frames: u8,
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
    const fn label(self) -> &'static str {
        match self {
            Self::AwaitingSource => "CHOOSE A GAUSSIAN ASSET",
            Self::PrimingGpu { .. } => "PREPARING GPU",
            Self::Reveal { .. } => "REVEAL PLAYBACK",
            Self::Complete => "READY",
            Self::Replay { .. } => "RESETTING PRESENTATION",
        }
    }
}

#[derive(Debug, Clone)]
enum SourceLoadState {
    Idle,
    Selecting,
    Loading(String),
    Error(String),
}

#[derive(Debug)]
enum SourceEvent {
    #[cfg(not(target_arch = "wasm32"))]
    Selected {
        request_id: u64,
        path: PathBuf,
    },
    #[cfg(target_arch = "wasm32")]
    LoadedBytes {
        request_id: u64,
        name: String,
        result: Result<(GaussianAssetHandle, GaussianFormat), String>,
    },
    Cancelled {
        request_id: u64,
    },
}

#[derive(Debug, Clone, Copy, Default)]
enum SourceUiAction {
    #[default]
    None,
    OpenAsset,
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

struct GaussianRevealGallery {
    ui_pass: UiPass,
    ui_visibility: ShowcaseUiVisibility,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    cloud_node: Option<NodeHandle>,
    active_source: Option<ActiveSource>,
    pending_source: Option<PendingSource>,
    source_label: String,
    source_load_state: SourceLoadState,
    request_serial: u64,
    picker_request: Option<u64>,
    source_event_tx: Sender<SourceEvent>,
    source_event_rx: Receiver<SourceEvent>,
    #[cfg(target_arch = "wasm32")]
    web_source_input: String,
    spz_untagged_source_frame: SpzUntaggedSourceFrame,
    phase: ShowcasePhase,
    reveal_profile: RevealProfile,
    tuning: RevealTuning,
    showcase_frame: Option<ShowcaseFrame>,
    reveal_geometry: RevealGeometry,
    camera_framing: CameraFraming,
    authored_camera: Option<AuthoredCamera>,
    camera_home: Vec3,
    camera_home_target: Vec3,
    camera_target: Vec3,
    paused: bool,
    auto_orbit: bool,
}

impl AppHandler for GaussianRevealGallery {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let wgpu_ctx = engine
            .renderer
            .wgpu_ctx()
            .expect("renderer must be initialized before the Reveal Gallery");
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the Reveal Gallery requires the winit backend");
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
        let spz_untagged_source_frame = SpzUntaggedSourceFrame::default();
        #[cfg(not(target_arch = "wasm32"))]
        let launch = native_launch_source().and_then(|source| {
            source
                .map(|path| {
                    let format = GaussianFormat::from_path(&path).ok_or_else(|| {
                        format!("unsupported Gaussian source '{}'", path.display())
                    })?;
                    Ok((path, format))
                })
                .transpose()
        });
        #[cfg(target_arch = "wasm32")]
        let launch = web_launch_source();
        #[cfg(target_arch = "wasm32")]
        let spz_untagged_source_frame = launch
            .as_ref()
            .ok()
            .and_then(|launch| launch.as_ref().map(|(_, _, frame)| *frame))
            .unwrap_or_default();

        #[cfg(not(target_arch = "wasm32"))]
        let (pending_source, source_load_state, phase, request_serial) = match launch {
            Ok(Some((path, format))) => {
                let diagnostic_source = path.to_string_lossy().into_owned();
                let label = asset_source_for_log(&diagnostic_source);
                let handle =
                    format.load_from_source(&engine.assets, path, spz_untagged_source_frame);
                (
                    Some(PendingSource {
                        request_id: 1,
                        handle,
                        format,
                        label: label.clone(),
                        diagnostic_source,
                    }),
                    SourceLoadState::Loading(label),
                    ShowcasePhase::AwaitingSource,
                    1,
                )
            }
            Ok(None) => (
                None,
                SourceLoadState::Idle,
                ShowcasePhase::AwaitingSource,
                0,
            ),
            Err(error) => (
                None,
                SourceLoadState::Error(error),
                ShowcasePhase::AwaitingSource,
                0,
            ),
        };
        #[cfg(target_arch = "wasm32")]
        let web_source_input = launch
            .as_ref()
            .ok()
            .and_then(|launch| launch.as_ref().map(|(source, _, _)| source.clone()))
            .unwrap_or_default();
        #[cfg(target_arch = "wasm32")]
        let (pending_source, source_load_state, phase, request_serial) = match launch {
            Ok(Some((source, format, _))) => {
                let label = asset_source_for_log(&source);
                let handle = format.load_from_source(
                    &engine.assets,
                    source.clone(),
                    spz_untagged_source_frame,
                );
                (
                    Some(PendingSource {
                        request_id: 1,
                        handle,
                        format,
                        label: label.clone(),
                        diagnostic_source: source,
                    }),
                    SourceLoadState::Loading(label),
                    ShowcasePhase::AwaitingSource,
                    1,
                )
            }
            Ok(None) => (
                None,
                SourceLoadState::Idle,
                ShowcasePhase::AwaitingSource,
                0,
            ),
            Err(error) => (
                None,
                SourceLoadState::Error(error),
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
            active_source: None,
            pending_source,
            source_label: "No active source".to_string(),
            source_load_state,
            request_serial,
            picker_request: None,
            source_event_tx,
            source_event_rx,
            #[cfg(target_arch = "wasm32")]
            web_source_input,
            spz_untagged_source_frame,
            phase,
            reveal_profile: RevealProfile::default(),
            tuning: RevealTuning::default(),
            showcase_frame: None,
            reveal_geometry: RevealGeometry {
                center: Vec3::ZERO,
                coverage_radius: 1.0,
                end_radius: 1.0,
                style_radius: 1.0,
            },
            camera_framing: CameraFraming::default(),
            authored_camera: None,
            camera_home,
            camera_home_target: camera_target,
            camera_target,
            paused: false,
            auto_orbit: true,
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
            .expect("the Reveal Gallery requires the winit backend");
        if let WindowEvent::Resized(_) = event {
            let (width, height) = engine.size();
            self.ui_pass
                .resize(width, height, render_pixels_per_point(engine, window));
        }
        self.ui_pass.handle_input(winit_window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.handle_source_events(&engine.assets);
        let residency = engine.renderer.gaussian_residency_stats();
        let workset = engine.renderer.gaussian_workset_stats();
        let presentation = engine.renderer.gaussian_streaming_presentation_stats();
        let shortcuts_enabled =
            !self.ui_visibility.is_visible() || !self.ui_pass.wants_keyboard_input();
        if shortcuts_enabled && engine.input.get_key_down(Key::H) {
            self.ui_visibility.toggle();
        }
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };

        self.poll_pending_source(scene, &engine.assets, presentation.as_ref(), workset);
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
            && self.active_source.is_some()
        {
            self.begin_replay(scene, presentation.as_ref(), workset);
        }
        if shortcuts_enabled
            && engine.input.get_key_down(Key::Space)
            && matches!(self.phase, ShowcasePhase::Reveal { .. })
        {
            self.paused = !self.paused;
        }

        self.advance_showcase(scene, presentation.as_ref(), residency, workset, frame.dt);
        self.update_camera(scene, &engine.input, frame.dt);

        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the Reveal Gallery requires the winit backend");
        self.ui_pass.begin_frame(winit_window);
        let context = self.ui_pass.context().clone();
        let actions = if self.ui_visibility.is_visible() {
            self.render_ui(&context, residency, workset)
        } else {
            UiActions::default()
        };
        self.ui_pass.end_frame(winit_window);

        let profile_changed = actions.reveal_profile.is_some_and(|profile| {
            if profile == self.reveal_profile {
                return false;
            }
            self.reveal_profile = profile;
            true
        });
        if (actions.replay || profile_changed) && self.active_source.is_some() {
            self.begin_replay(scene, presentation.as_ref(), workset);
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

        match actions.source {
            SourceUiAction::None => {}
            SourceUiAction::OpenAsset => self.open_asset_picker(&engine.assets),
            #[cfg(not(target_arch = "wasm32"))]
            SourceUiAction::OpenFolder => self.open_folder_picker(),
            #[cfg(target_arch = "wasm32")]
            SourceUiAction::LoadUrl => self.load_web_source(&engine.assets),
        }

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "3DGS Reveal Gallery — {} · {} | {:.1} FPS",
                self.reveal_profile.label(),
                self.phase.label(),
                fps
            ));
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
                let surface_out = rdg.add_pass("Gaussian_Reveal_Gallery_UI", |builder| {
                    let out = builder
                        .mutate_texture(blackboard.surface_out, "Surface_With_Reveal_Gallery_UI");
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

impl GaussianRevealGallery {
    fn next_request_id(&mut self) -> u64 {
        self.request_serial = self.request_serial.wrapping_add(1).max(1);
        self.request_serial
    }

    fn begin_pending_source(
        &mut self,
        assets: &AssetServer,
        request_id: u64,
        handle: GaussianAssetHandle,
        format: GaussianFormat,
        label: String,
        diagnostic_source: String,
    ) {
        if let Some(previous) = self.pending_source.take()
            && previous.handle != handle
            && self
                .active_source
                .is_none_or(|active| active.handle != previous.handle)
        {
            assets.gaussian_assets.remove(previous.handle);
        }
        if self
            .active_source
            .is_some_and(|active| active.handle == handle)
        {
            self.source_label = label;
            self.source_load_state = SourceLoadState::Idle;
            return;
        }
        self.pending_source = Some(PendingSource {
            request_id,
            handle,
            format,
            label: label.clone(),
            diagnostic_source,
        });
        self.source_load_state = SourceLoadState::Loading(label);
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
                        Ok(path) => {
                            let diagnostic_source = path.to_string_lossy().into_owned();
                            if let Some(format) = GaussianFormat::from_path(&path) {
                                let label = asset_source_for_log(&diagnostic_source);
                                let handle = format.load_from_source(
                                    assets,
                                    path,
                                    self.spz_untagged_source_frame,
                                );
                                self.begin_pending_source(
                                    assets,
                                    request_id,
                                    handle,
                                    format,
                                    label,
                                    diagnostic_source,
                                );
                            }
                        }
                        Err(error) => self.source_load_state = SourceLoadState::Error(error),
                    }
                }
                #[cfg(target_arch = "wasm32")]
                SourceEvent::LoadedBytes {
                    request_id,
                    name,
                    result,
                } if self.picker_request == Some(request_id) => {
                    self.picker_request = None;
                    match result {
                        Ok((handle, format)) => self.begin_pending_source(
                            assets,
                            request_id,
                            handle,
                            format,
                            name.clone(),
                            name,
                        ),
                        Err(error) => self.source_load_state = SourceLoadState::Error(error),
                    }
                }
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
                }
                #[cfg(not(target_arch = "wasm32"))]
                SourceEvent::Selected { .. } => {}
                #[cfg(target_arch = "wasm32")]
                SourceEvent::LoadedBytes { .. } => {}
                SourceEvent::Cancelled { .. } => {}
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_asset_picker(&mut self, _assets: &AssetServer) {
        if self.picker_request.is_some() {
            return;
        }
        let request_id = self.next_request_id();
        self.picker_request = Some(request_id);
        self.source_load_state = SourceLoadState::Selecting;
        let tx = self.source_event_tx.clone();
        execute_future(async move {
            let selection = rfd::AsyncFileDialog::new()
                .add_filter(
                    "3D Gaussian Splatting",
                    &["ply", "npz", "spz", "sog", "json"],
                )
                .pick_file()
                .await;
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
    fn open_asset_picker(&mut self, assets: &AssetServer) {
        if self.picker_request.is_some() {
            return;
        }
        let request_id = self.next_request_id();
        self.picker_request = Some(request_id);
        self.source_load_state = SourceLoadState::Selecting;
        let tx = self.source_event_tx.clone();
        let assets = assets.clone();
        let spz_frame = self.spz_untagged_source_frame;
        execute_future(async move {
            let Some(file) = rfd::AsyncFileDialog::new()
                .add_filter(
                    "Self-contained Gaussian asset",
                    &["ply", "npz", "spz", "sog"],
                )
                .pick_file()
                .await
            else {
                let _ = tx.send(SourceEvent::Cancelled { request_id });
                return;
            };
            let name = file.file_name();
            let result = match GaussianFormat::from_name(&name) {
                Some(format) => format
                    .load_from_bytes(&assets, &name, file.read().await, spz_frame)
                    .map(|handle| (handle, format))
                    .map_err(|error| error.to_string()),
                None => Err(format!("Unsupported Gaussian file '{name}'")),
            };
            let _ = tx.send(SourceEvent::LoadedBytes {
                request_id,
                name,
                result,
            });
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_folder_picker(&mut self) {
        if self.picker_request.is_some() {
            return;
        }
        let request_id = self.next_request_id();
        self.picker_request = Some(request_id);
        self.source_load_state = SourceLoadState::Selecting;
        let tx = self.source_event_tx.clone();
        execute_future(async move {
            let selection = rfd::AsyncFileDialog::new().pick_folder().await;
            let event = selection.map_or(SourceEvent::Cancelled { request_id }, |folder| {
                SourceEvent::Selected {
                    request_id,
                    path: folder.path().to_path_buf(),
                }
            });
            let _ = tx.send(event);
        });
    }

    #[cfg(target_arch = "wasm32")]
    fn load_web_source(&mut self, assets: &AssetServer) {
        if self.picker_request.is_some() {
            return;
        }
        let requested = self.web_source_input.clone();
        match validate_web_source(&requested) {
            Ok((source, format)) => {
                let request_id = self.next_request_id();
                let label = asset_source_for_log(&source);
                let handle =
                    format.load_from_source(assets, source.clone(), self.spz_untagged_source_frame);
                self.begin_pending_source(assets, request_id, handle, format, label, source);
            }
            Err(error) => {
                self.source_load_state =
                    SourceLoadState::Error(asset_diagnostic_for_log(&error, requested.trim()));
            }
        }
    }

    fn fail_pending_source(
        &mut self,
        assets: &AssetServer,
        pending: &PendingSource,
        error: String,
    ) {
        if !self.pending_source.as_ref().is_some_and(|current| {
            current.request_id == pending.request_id && current.handle == pending.handle
        }) {
            return;
        }
        self.pending_source = None;
        if self
            .active_source
            .is_none_or(|active| active.handle != pending.handle)
        {
            assets.gaussian_assets.remove(pending.handle);
        }
        self.source_load_state = SourceLoadState::Error(error);
    }

    fn poll_pending_source(
        &mut self,
        scene: &mut Scene,
        assets: &AssetServer,
        presentation: Option<&GaussianStreamingPresentationStats>,
        workset: Option<GaussianWorksetStats>,
    ) {
        let Some(pending) = self.pending_source.clone() else {
            return;
        };
        if let Some(asset) = assets.gaussian_assets.get(pending.handle) {
            let residency = if asset.is_streaming_metadata() {
                SourceResidency::StreamedSog
            } else {
                SourceResidency::Resident
            };
            let (frame, source_identity) = match residency {
                SourceResidency::Resident => (derive_resident_showcase_frame(&asset), None),
                SourceResidency::StreamedSog => {
                    let Some(snapshot) = assets.streamed_sog_snapshot(pending.handle) else {
                        return;
                    };
                    (
                        derive_streamed_showcase_frame(&asset, snapshot.manifest()),
                        Some(snapshot.source_identity()),
                    )
                }
            };
            let frame = match frame {
                Ok(frame) => frame,
                Err(error) => {
                    self.fail_pending_source(
                        assets,
                        &pending,
                        format!("Gaussian framing failed: {error}"),
                    );
                    return;
                }
            };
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
                        format!("Gaussian camera framing failed: {error}"),
                    );
                    return;
                }
            };
            let constraint = match residency {
                SourceResidency::Resident => GaussianLodConstraint::Adaptive,
                SourceResidency::StreamedSog => GaussianLodConstraint::CoarsestOnly,
            };
            let instance = GaussianInstance::with_lod_constraint(
                pending.handle,
                GaussianPresentation::default(),
                constraint,
            );
            let node = if let Some(node) = self.cloud_node {
                scene.set_gaussian_instance(node, instance);
                node
            } else {
                let node = scene.add_gaussian_instance("reveal_gallery_gaussian", instance);
                self.cloud_node = Some(node);
                node
            };
            scene.set_gaussian_lod_constraint(node, constraint);
            self.showcase_frame = Some(frame);
            self.reveal_geometry = RevealGeometry {
                center: frame.target,
                coverage_radius: frame.root_cover_radius,
                end_radius: frame.reveal_end_radius,
                style_radius: frame.focus_radius,
            };
            self.authored_camera = None;
            self.camera_framing = next_camera_framing;
            self.apply_camera_placement(scene, placement);
            self.apply_reveal(scene, 0.0);

            let previous = self.active_source.replace(ActiveSource {
                handle: pending.handle,
                format: pending.format,
                residency,
                source_identity,
            });
            self.pending_source = None;
            self.source_label = pending.label;
            self.source_load_state = SourceLoadState::Idle;
            let baseline_frame = match residency {
                SourceResidency::Resident => workset.map(GaussianWorksetStats::submitted_frame),
                SourceResidency::StreamedSog => {
                    presentation.map(GaussianStreamingPresentationStats::submitted_frame)
                }
            };
            self.phase = ShowcasePhase::PrimingGpu {
                baseline_frame,
                stable_frames: 0,
            };
            self.paused = false;
            if let Some(previous) = previous
                && previous.handle != pending.handle
            {
                assets.gaussian_assets.remove(previous.handle);
            }
            log::info!(
                "{} Gaussian source installed as {}",
                pending.format.label(),
                residency.label()
            );
        } else if let Some(error) = assets.gaussian_assets.get_error(pending.handle) {
            let error = asset_diagnostic_for_log(&error, &pending.diagnostic_source);
            self.fail_pending_source(assets, &pending, format!("Gaussian load failed: {error}"));
        }
    }

    fn gpu_ready_after(
        &self,
        baseline_frame: Option<u64>,
        presentation: Option<&GaussianStreamingPresentationStats>,
        residency: Option<GaussianResidencyStats>,
        workset: Option<GaussianWorksetStats>,
    ) -> bool {
        let Some(active) = self.active_source else {
            return false;
        };
        match active.residency {
            SourceResidency::Resident => {
                let (Some(residency), Some(workset)) = (residency, workset) else {
                    return false;
                };
                residency.submitted_frame() == workset.submitted_frame()
                    && baseline_frame.is_none_or(|baseline| workset.submitted_frame() > baseline)
                    && residency.requested_units() > 0
                    && residency.resident_units() > 0
                    && residency.cache_miss_units() == 0
                    && residency.deferred_units() == 0
                    && workset.workset_count() > 0
                    && workset.candidate_splats() > 0
                    && workset.selected_splats() > 0
            }
            SourceResidency::StreamedSog => presentation.is_some_and(|presentation| {
                baseline_frame.is_none_or(|baseline| presentation.submitted_frame() > baseline)
                    && presentation.sources().iter().any(|source| {
                        source.handle() == active.handle
                            && active.source_identity == Some(source.source_identity())
                            && source.kind() == GaussianStreamingSourceKind::StreamedSog
                            && source.draw_submitted_region_instances() > 0
                            && source.submitted_selected_splats() > 0
                            && source.lod_settled()
                    })
            }),
        }
    }

    fn advance_showcase(
        &mut self,
        scene: &mut Scene,
        presentation: Option<&GaussianStreamingPresentationStats>,
        residency: Option<GaussianResidencyStats>,
        workset: Option<GaussianWorksetStats>,
        dt: f32,
    ) {
        match self.phase {
            ShowcasePhase::PrimingGpu {
                baseline_frame,
                stable_frames,
            }
            | ShowcasePhase::Replay {
                baseline_frame,
                stable_frames,
            } => {
                if self.gpu_ready_after(baseline_frame, presentation, residency, workset) {
                    let stable_frames = stable_frames.saturating_add(1);
                    if stable_frames >= GPU_STABLE_FRAMES {
                        self.start_reveal(scene);
                    } else {
                        self.phase = match self.phase {
                            ShowcasePhase::PrimingGpu { .. } => ShowcasePhase::PrimingGpu {
                                baseline_frame,
                                stable_frames,
                            },
                            ShowcasePhase::Replay { .. } => ShowcasePhase::Replay {
                                baseline_frame,
                                stable_frames,
                            },
                            _ => unreachable!(),
                        };
                    }
                } else if stable_frames > 0 {
                    self.phase = match self.phase {
                        ShowcasePhase::PrimingGpu { .. } => ShowcasePhase::PrimingGpu {
                            baseline_frame,
                            stable_frames: 0,
                        },
                        ShowcasePhase::Replay { .. } => ShowcasePhase::Replay {
                            baseline_frame,
                            stable_frames: 0,
                        },
                        _ => unreachable!(),
                    };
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
                } else {
                    self.phase = ShowcasePhase::Reveal { elapsed };
                }
            }
            ShowcasePhase::AwaitingSource | ShowcasePhase::Complete => {}
        }
    }

    fn start_reveal(&mut self, scene: &mut Scene) {
        if let (Some(node), Some(active)) = (self.cloud_node, self.active_source)
            && active.residency == SourceResidency::StreamedSog
        {
            scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::Adaptive);
        }
        self.apply_reveal(scene, 0.0);
        self.phase = ShowcasePhase::Reveal { elapsed: 0.0 };
        self.paused = false;
    }

    fn begin_replay(
        &mut self,
        scene: &mut Scene,
        presentation: Option<&GaussianStreamingPresentationStats>,
        workset: Option<GaussianWorksetStats>,
    ) {
        let (Some(node), Some(active)) = (self.cloud_node, self.active_source) else {
            return;
        };
        let constraint = match active.residency {
            SourceResidency::Resident => GaussianLodConstraint::Adaptive,
            SourceResidency::StreamedSog => GaussianLodConstraint::CoarsestOnly,
        };
        scene.set_gaussian_lod_constraint(node, constraint);
        self.apply_reveal(scene, 0.0);
        let baseline_frame = match active.residency {
            SourceResidency::Resident => workset.map(GaussianWorksetStats::submitted_frame),
            SourceResidency::StreamedSog => {
                presentation.map(GaussianStreamingPresentationStats::submitted_frame)
            }
        };
        self.phase = ShowcasePhase::Replay {
            baseline_frame,
            stable_frames: 0,
        };
        self.paused = false;
    }

    fn apply_reveal(&mut self, scene: &mut Scene, progress: f32) {
        let Some(node) = self.cloud_node else {
            return;
        };
        scene.set_gaussian_presentation(
            node,
            build_reveal_presentation(
                self.reveal_profile,
                self.tuning,
                self.reveal_geometry,
                progress,
            ),
        );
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
            if self.auto_orbit && !interacting && self.active_source.is_some() {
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
        residency: Option<GaussianResidencyStats>,
        workset: Option<GaussianWorksetStats>,
    ) -> UiActions {
        let mut actions = UiActions::default();
        let initial_tuning = self.tuning;
        let initial_camera_framing = self.camera_framing;

        egui::Window::new("Gaussian Reveal Gallery")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(20.0, 20.0))
            .default_width(420.0)
            .show(context, |ui| {
                ui.heading("GAUSSIAN REVEAL GALLERY");
                ui.label(
                    egui::RichText::new(format!(
                        "{} · {}",
                        self.phase.label(),
                        self.reveal_profile.label()
                    ))
                    .color(egui::Color32::from_rgb(112, 206, 255)),
                );
                ui.small(format!("Active: {}", self.source_label));
                if let Some(active) = self.active_source {
                    ui.small(format!(
                        "{} · {}",
                        active.format.label(),
                        active.residency.label()
                    ));
                }
                match &self.source_load_state {
                    SourceLoadState::Idle => {}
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

                let source_busy = self.picker_request.is_some();
                #[cfg(not(target_arch = "wasm32"))]
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!source_busy, egui::Button::new("Open asset…"))
                        .clicked()
                    {
                        actions.source = SourceUiAction::OpenAsset;
                    }
                    if ui
                        .add_enabled(!source_busy, egui::Button::new("Open SOG folder…"))
                        .clicked()
                    {
                        actions.source = SourceUiAction::OpenFolder;
                    }
                });
                #[cfg(target_arch = "wasm32")]
                {
                    ui.horizontal(|ui| {
                        ui.add_sized(
                            [300.0, 24.0],
                            egui::TextEdit::singleline(&mut self.web_source_input)
                                .hint_text("https://…/asset.spz"),
                        );
                        if ui
                            .add_enabled(!source_busy, egui::Button::new("Load URL"))
                            .clicked()
                        {
                            actions.source = SourceUiAction::LoadUrl;
                        }
                    });
                    if ui
                        .add_enabled(!source_busy, egui::Button::new("Open local asset…"))
                        .clicked()
                    {
                        actions.source = SourceUiAction::OpenAsset;
                    }
                    ui.small(
                        "Local files: PLY / NPZ / SPZ / bundled SOG. JSON manifests require a URL.",
                    );
                }

                egui::ComboBox::from_label("Untagged SPZ source frame")
                    .selected_text(match self.spz_untagged_source_frame {
                        SpzUntaggedSourceFrame::OfficialRub => "Official RUB",
                        SpzUntaggedSourceFrame::SplatTransformRawRdf => "SplatTransform raw RDF",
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
                ui.small("This setting applies only to subsequently loaded untagged SPZ files.");
            });

        egui::Window::new("Reveal controls")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-20.0, 20.0))
            .default_width(330.0)
            .show(context, |ui| {
                let mut selected_profile = self.reveal_profile;
                egui::ComboBox::from_label("Reveal profile")
                    .selected_text(selected_profile.label())
                    .show_ui(ui, |ui| {
                        for profile in RevealProfile::ALL {
                            ui.selectable_value(&mut selected_profile, profile, profile.label());
                        }
                    });
                if selected_profile != self.reveal_profile {
                    actions.reveal_profile = Some(selected_profile);
                }
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(self.active_source.is_some(), egui::Button::new("↻ Replay"))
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
                        .add_enabled(self.active_source.is_some(), egui::Button::new("⌂ Camera"))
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
                    if self.camera_framing.mode == CameraFramingMode::MetricHero {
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
                    }
                    if ui
                        .add_enabled(
                            self.active_source.is_some(),
                            egui::Button::new("Use current view as Hero"),
                        )
                        .clicked()
                    {
                        actions.camera = CameraUiAction::CaptureAuthored;
                    }
                });

                ui.collapsing("Reveal tuning", |ui| {
                    match self.reveal_profile {
                        RevealProfile::CompactBand => {
                            ui.add(
                                egui::Slider::new(&mut self.tuning.compact_duration, 2.0..=12.0)
                                    .text("Duration")
                                    .suffix(" s"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.tuning.compact_dot_scale, 0.005..=0.08)
                                    .text("Dot scale"),
                            );
                        }
                        RevealProfile::DelayedDualWave => {
                            ui.add(
                                egui::Slider::new(&mut self.tuning.dual_wave_duration, 2.0..=12.0)
                                    .text("Duration")
                                    .suffix(" s"),
                            );
                            let maximum_delay = (self.tuning.dual_wave_duration - 0.25).max(0.0);
                            self.tuning.wave_delay = self.tuning.wave_delay.min(maximum_delay);
                            ui.add(
                                egui::Slider::new(&mut self.tuning.wave_delay, 0.0..=maximum_delay)
                                    .text("Restore delay")
                                    .suffix(" s"),
                            );
                        }
                        RevealProfile::GridEruption => {
                            ui.add(
                                egui::Slider::new(&mut self.tuning.grid_duration, 2.0..=12.0)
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
                        }
                    }
                    if self.reveal_profile != RevealProfile::GridEruption {
                        ui.add(
                            egui::Slider::new(&mut self.tuning.band_width_fraction, 0.01..=0.12)
                                .text("Wave width"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.tuning.lift_fraction, 0.0..=0.08)
                                .text("Lift"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.tuning.oscillation_fraction, 0.0..=0.04)
                                .text("Oscillation"),
                        );
                    }
                });

                ui.separator();
                if let Some(residency) = residency {
                    ui.small(format!(
                        "GPU: {} resident / {} requested units",
                        residency.resident_units(),
                        residency.requested_units()
                    ));
                }
                if let Some(workset) = workset {
                    ui.small(format!(
                        "Splats: {} selected / {} candidates",
                        workset.selected_splats(),
                        workset.candidate_splats()
                    ));
                }
                if let Some(active) = self.active_source {
                    match active.residency {
                        SourceResidency::Resident => {
                            ui.small("Resident asset: Reveal is visual; no streaming LOD.");
                        }
                        SourceResidency::StreamedSog => {
                            ui.small("Streamed SOG: coarse bootstrap + adaptive detail.");
                        }
                    }
                }
                ui.small("1/2/3 profile · R replay · Space pause · H hide UI");
            });

        if self.tuning != initial_tuning {
            actions.replay = true;
        }
        if self.camera_framing != initial_camera_framing
            && self.active_source.is_some()
            && matches!(actions.camera, CameraUiAction::None)
        {
            actions.camera = CameraUiAction::ApplyFraming;
        }
        actions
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

#[myth::main]
fn main() -> myth::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to create the Reveal Gallery async runtime");
    #[cfg(not(target_arch = "wasm32"))]
    let _runtime_guard = runtime.enter();

    App::new()
        .with_title("Myth Engine — 3DGS Reveal Gallery")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianRevealGallery>()
}
