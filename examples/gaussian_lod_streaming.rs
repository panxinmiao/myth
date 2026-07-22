//! [gallery]
//! name = "3DGS LOD Streaming Reveal"
//! category = "Gaussian Splatting"
//! description = "Cinematic coarse-to-fine Streamed SOG playback with a radial Gaussian reveal."
//! instructions = "Choose a Streamed SOG source in the UI (or use #content=<lod-meta URL>), then press R to replay."
//! order = 530
//! features = ["3dgs-sog"]
//!

#![allow(clippy::doc_link_with_quotes)]

use std::any::Any;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{Receiver, Sender, channel};

use myth::assets::loaders::streamed_sog::StreamedSogManifest;
#[cfg(target_arch = "wasm32")]
use myth::assets::validate_http_asset_source;
use myth::assets::{asset_diagnostic_for_log, asset_source_for_log};
use myth::prelude::*;
use myth::resources::{GaussianCloudHandle, Input, Key, MouseButton};
use myth::{
    GaussianAsset, GaussianInstance, GaussianLodConstraint, GaussianPresentation,
    GaussianRadialReveal, GaussianReveal,
};
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

const REVEAL_DURATION_SECONDS: f32 = 5.5;
const AUTO_ORBIT_RADIANS_PER_SECOND: f32 = 0.055;
const CINEMATIC_FOCUS_LOW_QUANTILE: f64 = 0.10;
const CINEMATIC_VIEW_LOW_QUANTILE: f64 = 0.25;
const CINEMATIC_VIEW_HIGH_QUANTILE: f64 = 0.75;
const CINEMATIC_FOCUS_HIGH_QUANTILE: f64 = 0.90;
const CINEMATIC_FRAME_PADDING: f32 = 1.15;
const CINEMATIC_CAMERA_PULL_IN: f32 = 0.90;
const CINEMATIC_FOCUS_PHASE: f32 = 0.82;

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
            1.0,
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
            Self::Reveal { .. } => "RADIAL REVEAL",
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
    handle: GaussianCloudHandle,
    label: String,
    diagnostic_source: String,
}

#[cfg(not(target_arch = "wasm32"))]
enum SourcePickerEvent {
    Selected { request_id: u64, path: PathBuf },
    Cancelled { request_id: u64 },
}

#[derive(Debug, Clone, Copy)]
struct FramingSample {
    center: Vec3,
    weight: f64,
}

#[derive(Debug, Clone, Copy)]
struct ShowcaseFrame {
    target: Vec3,
    home: Vec3,
    presentation_radius: f32,
    focus_radius: f32,
    root_cover_radius: f32,
    reveal_end_radius: f32,
    near_plane: f32,
    far_plane: f32,
    min_distance: f32,
    max_distance: f32,
}

fn weighted_axis_quantiles(samples: &[FramingSample], axis: usize) -> Option<[f32; 5]> {
    let mut values = samples
        .iter()
        .filter(|sample| sample.weight.is_finite() && sample.weight > 0.0)
        .map(|sample| (sample.center[axis], sample.weight))
        .collect::<Vec<_>>();
    values.sort_by(|left, right| left.0.total_cmp(&right.0));
    let total = values.iter().map(|(_, weight)| *weight).sum::<f64>();
    if values.is_empty() || !total.is_finite() || total <= 0.0 {
        return None;
    }

    let targets = [
        total * CINEMATIC_FOCUS_LOW_QUANTILE,
        total * CINEMATIC_VIEW_LOW_QUANTILE,
        total * 0.5,
        total * CINEMATIC_VIEW_HIGH_QUANTILE,
        total * CINEMATIC_FOCUS_HIGH_QUANTILE,
    ];
    let fallback = values.last()?.0;
    let mut quantiles = [fallback; 5];
    let mut target_index = 0usize;
    let mut cumulative = 0.0;
    for (value, weight) in values {
        cumulative += weight;
        while target_index < targets.len() && cumulative >= targets[target_index] {
            quantiles[target_index] = value;
            target_index += 1;
        }
        if target_index == targets.len() {
            break;
        }
    }
    Some(quantiles)
}

fn vec3_distance_f64(left: Vec3, right: Vec3) -> f64 {
    (f64::from(left.x) - f64::from(right.x))
        .hypot(f64::from(left.y) - f64::from(right.y))
        .hypot(f64::from(left.z) - f64::from(right.z))
}

fn radius_f32(value: f64, label: &str) -> Result<f32, String> {
    if !value.is_finite() || value <= 0.0 || value > f64::from(f32::MAX) {
        return Err(format!(
            "Streamed SOG {label} is not representable by the camera"
        ));
    }
    Ok(value as f32)
}

fn derive_showcase_frame(
    asset: &GaussianAsset,
    manifest: &StreamedSogManifest,
) -> Result<ShowcaseFrame, String> {
    let root_target = asset.source_to_render_local_point(asset.center());
    if !root_target.is_finite() {
        return Err("Streamed SOG root center is not finite".to_string());
    }
    let root_min = asset.aabb_min();
    let root_max = asset.aabb_max();
    let root_extent_f64 = (f64::from(root_max.x) - f64::from(root_min.x))
        .hypot(f64::from(root_max.y) - f64::from(root_min.y))
        .hypot(f64::from(root_max.z) - f64::from(root_min.z))
        * 0.5;
    let root_extent = if root_extent_f64 == 0.0 {
        0.1
    } else {
        radius_f32(root_extent_f64, "root extent")?
    };
    let mut target = root_target;
    let mut presentation_radius = root_extent.max(0.1);
    let mut focus_radius = root_extent.max(0.1);

    let samples = manifest
        .leaves()
        .iter()
        .filter_map(|leaf| {
            let bounds = leaf.bounds();
            let min = Vec3::from(bounds.min());
            let max = Vec3::from(bounds.max());
            let range = leaf.lods().iter().flatten().next()?;
            let center = min * 0.5 + max * 0.5;
            (center.is_finite() && range.count() > 0).then_some(FramingSample {
                center,
                weight: range.count() as f64,
            })
        })
        .collect::<Vec<_>>();

    if samples.len() >= 2
        && let (Some(x), Some(y), Some(z)) = (
            weighted_axis_quantiles(&samples, 0),
            weighted_axis_quantiles(&samples, 1),
            weighted_axis_quantiles(&samples, 2),
        )
    {
        let focus_low_source = Vec3::new(x[0], y[0], z[0]);
        let view_low_source = Vec3::new(x[1], y[1], z[1]);
        let median_source = Vec3::new(x[2], y[2], z[2]);
        let view_high_source = Vec3::new(x[3], y[3], z[3]);
        let focus_high_source = Vec3::new(x[4], y[4], z[4]);
        let focus_low_render = asset.source_to_render_local_point(focus_low_source);
        let view_low_render = asset.source_to_render_local_point(view_low_source);
        let view_high_render = asset.source_to_render_local_point(view_high_source);
        let focus_high_render = asset.source_to_render_local_point(focus_high_source);
        let robust_target = asset.source_to_render_local_point(median_source);
        let focus_min = focus_high_render.min(focus_low_render);
        let focus_max = focus_high_render.max(focus_low_render);
        let focus_delta = (robust_target - focus_min)
            .abs()
            .max((focus_max - robust_target).abs());
        let view_min = view_high_render.min(view_low_render);
        let view_max = view_high_render.max(view_low_render);
        let view_delta = (robust_target - view_min)
            .abs()
            .max((view_max - robust_target).abs());
        let robust_focus_extent = radius_f32(
            f64::from(focus_delta.x)
                .hypot(f64::from(focus_delta.y))
                .hypot(f64::from(focus_delta.z))
                * f64::from(CINEMATIC_FRAME_PADDING),
            "cinematic focus extent",
        );
        let robust_view_extent = radius_f32(
            f64::from(view_delta.x)
                .hypot(f64::from(view_delta.y))
                .hypot(f64::from(view_delta.z))
                * f64::from(CINEMATIC_FRAME_PADDING),
            "cinematic view extent",
        );
        if robust_target.is_finite()
            && let Ok(robust_focus_extent) = robust_focus_extent
            && robust_focus_extent > 0.01
        {
            target = robust_target;
            focus_radius = robust_focus_extent.max(0.1);
            presentation_radius = robust_view_extent
                .unwrap_or(focus_radius * 0.6)
                .max(focus_radius * 0.45)
                .min(focus_radius);
        }
    }

    let root_cover_radius = radius_f32(
        (vec3_distance_f64(target, root_target) + f64::from(root_extent))
            .max(f64::from(focus_radius)),
        "root coverage radius",
    )?;
    let home =
        target + Vec3::new(0.12, 0.08, 2.35) * (presentation_radius * CINEMATIC_CAMERA_PULL_IN);
    let reveal_end_radius = root_cover_radius * 1.08;
    let near_plane = (presentation_radius * 0.002).clamp(0.01, 0.5);
    let far_plane = (home.distance(target) + root_cover_radius * 2.5).max(100.0);
    let min_distance = presentation_radius * 0.08;
    let max_distance = (root_cover_radius * 8.0).max(focus_radius * 8.0);
    if !home.is_finite()
        || home.distance_squared(target) <= f32::EPSILON
        || !reveal_end_radius.is_finite()
        || !near_plane.is_finite()
        || !far_plane.is_finite()
        || !min_distance.is_finite()
        || !max_distance.is_finite()
    {
        return Err("Streamed SOG cinematic camera parameters are not finite".to_string());
    }

    Ok(ShowcaseFrame {
        target,
        home,
        presentation_radius,
        focus_radius,
        root_cover_radius,
        reveal_end_radius,
        near_plane,
        far_plane,
        min_distance,
        max_distance,
    })
}

#[derive(Debug, Clone, Copy)]
struct RevealTuning {
    duration: f32,
    band_width_fraction: f32,
    lift_fraction: f32,
    dot_scale: f32,
    oscillation_fraction: f32,
    tint_strength: f32,
}

impl Default for RevealTuning {
    fn default() -> Self {
        Self {
            duration: REVEAL_DURATION_SECONDS,
            band_width_fraction: 0.045,
            lift_fraction: 0.022,
            dot_scale: 0.035,
            oscillation_fraction: 0.008,
            tint_strength: 0.2,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct StreamUiStats {
    coarse_ready: bool,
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
struct UiActions {
    replay: bool,
    toggle_pause: bool,
    reset_camera: bool,
    source: SourceUiAction,
}

struct GaussianLodStreamingDemo {
    ui_pass: UiPass,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    cloud_node: Option<NodeHandle>,
    cloud_handle: Option<GaussianCloudHandle>,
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
    reveal_end_radius: f32,
    reveal_effect_radius: f32,
    camera_target: Vec3,
    camera_home: Vec3,
    tuning: RevealTuning,
    paused: bool,
    auto_orbit: bool,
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
        let camera = scene.add_camera(Camera::new_perspective(48.0, 16.0 / 9.0, 0.05));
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
        controls.enable_pan = false;

        Self {
            ui_pass,
            controls,
            fps_counter: FpsCounter::new(),
            cloud_node: None,
            cloud_handle: None,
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
            reveal_end_radius: 1.0,
            reveal_effect_radius: 1.0,
            camera_target,
            camera_home,
            tuning: RevealTuning::default(),
            paused: false,
            auto_orbit: true,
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

        let residency = engine.renderer.gaussian_residency_stats();
        let workset = engine.renderer.gaussian_workset_stats();
        let stream_stats = self.stream_stats(&engine.assets);

        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };

        self.poll_pending_source(scene, &engine.assets, workset);

        if engine.input.get_key_down(Key::R) && self.asset_framed {
            self.begin_replay(scene, workset);
        }
        if engine.input.get_key_down(Key::Space)
            && matches!(self.phase, ShowcasePhase::Reveal { .. })
        {
            self.paused = !self.paused;
        }

        self.advance_showcase(scene, residency, workset, stream_stats, frame.dt);
        self.update_camera(scene, &engine.input, frame.dt);

        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the LOD showcase requires the winit backend");
        self.ui_pass.begin_frame(winit_window);
        let context = self.ui_pass.context().clone();
        let actions = self.render_ui(&context, stream_stats, residency, workset);
        self.ui_pass.end_frame(winit_window);

        if actions.replay && self.asset_framed {
            self.begin_replay(scene, workset);
        }
        if actions.toggle_pause && matches!(self.phase, ShowcasePhase::Reveal { .. }) {
            self.paused = !self.paused;
        }
        if actions.reset_camera {
            self.reset_camera(scene);
        }

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "3DGS LOD Streaming — {} | {:.1} FPS",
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
        handle: GaussianCloudHandle,
        label: String,
        diagnostic_source: String,
    ) {
        if let Some(previous) = self.pending_source.take()
            && previous.handle != handle
            && Some(previous.handle) != self.cloud_handle
        {
            assets.gaussian_clouds.remove(previous.handle);
        }
        if Some(handle) == self.cloud_handle {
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
        if self.cloud_handle.is_none() {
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
                            if self.cloud_handle.is_none() {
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
                    if self.cloud_handle.is_none() {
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
                if self.cloud_handle.is_none() {
                    self.phase = ShowcasePhase::AwaitingSource;
                }
            }
        }
    }

    fn stream_stats(&self, assets: &AssetServer) -> Option<StreamUiStats> {
        let handle = self
            .cloud_handle
            .or_else(|| self.pending_source.as_ref().map(|pending| pending.handle))?;
        let snapshot = assets.gaussian_stream_snapshot(handle)?;
        let stats = snapshot.stats();
        let counts = snapshot.manifest().counts();
        Some(StreamUiStats {
            coarse_ready: snapshot.coarse_ready(),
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
        if Some(pending.handle) != self.cloud_handle {
            assets.gaussian_clouds.remove(pending.handle);
        }
        self.source_load_state = SourceLoadState::Error(error);
        if self.cloud_handle.is_none() {
            self.phase = ShowcasePhase::AwaitingSource;
        }
    }

    fn poll_pending_source(
        &mut self,
        scene: &mut Scene,
        assets: &AssetServer,
        workset: Option<GaussianWorksetStats>,
    ) {
        let Some(pending) = self.pending_source.clone() else {
            return;
        };
        if let Some(asset) = assets.gaussian_clouds.get(pending.handle) {
            let Some(snapshot) = assets.gaussian_stream_snapshot(pending.handle) else {
                return;
            };
            let frame = match derive_showcase_frame(&asset, snapshot.manifest()) {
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
            self.reveal_center = frame.target;
            self.reveal_end_radius = frame.reveal_end_radius;
            self.reveal_effect_radius = focus_radius;
            self.camera_target = frame.target;
            self.camera_home = frame.home;
            self.controls = OrbitControls::new(self.camera_home, self.camera_target);
            self.controls.enable_pan = false;
            self.controls.min_distance = frame.min_distance;
            self.controls.max_distance = frame.max_distance;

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

            let _ = scene.edit_main_camera_bundle(|transform, camera| {
                transform.position = self.camera_home;
                transform.look_at(self.camera_target, Vec3::Y);
                camera.set_near(frame.near_plane);
                camera.set_far(frame.far_plane);
            });
            let previous = self.cloud_handle.replace(pending.handle);
            self.pending_source = None;
            self.source_label = pending.label;
            self.source_load_state = SourceLoadState::Idle;
            self.apply_reveal(scene, 0.0);
            self.phase = ShowcasePhase::WaitingGpu {
                baseline_frame: workset.map(GaussianWorksetStats::submitted_frame),
            };
            self.asset_framed = true;
            self.paused = false;
            if let Some(previous) = previous
                && previous != pending.handle
            {
                assets.gaussian_clouds.remove(previous);
            }
            log::info!(
                "Streamed SOG coarse CPU bootstrap is ready; cinematic view radius {:.3}, focus radius {:.3}, root coverage radius {:.3}",
                frame.presentation_radius,
                frame.focus_radius,
                frame.root_cover_radius
            );
        } else if let Some(error) = assets.gaussian_clouds.get_error(pending.handle) {
            let error = asset_diagnostic_for_log(&error, &pending.diagnostic_source);
            self.fail_pending_source(
                assets,
                &pending,
                format!("Streamed SOG load failed: {error}"),
            );
        }
    }

    fn gpu_ready_after(
        baseline_frame: Option<u64>,
        residency: Option<GaussianResidencyStats>,
        workset: Option<GaussianWorksetStats>,
        stream: Option<StreamUiStats>,
    ) -> bool {
        let (Some(residency), Some(workset), Some(stream)) = (residency, workset, stream) else {
            return false;
        };
        stream.coarse_ready
            && residency.submitted_frame() == workset.submitted_frame()
            && baseline_frame.is_none_or(|baseline| workset.submitted_frame() > baseline)
            && residency.requested_units() > 0
            && residency.deferred_units() == 0
            && residency.resident_units() > 0
            && residency.resident_source_bytes() > 0
            && workset.workset_count() > 0
            && workset.candidate_splats() > 0
            && workset.selected_splats() > 0
    }

    fn advance_showcase(
        &mut self,
        scene: &mut Scene,
        residency: Option<GaussianResidencyStats>,
        workset: Option<GaussianWorksetStats>,
        stream: Option<StreamUiStats>,
        dt: f32,
    ) {
        match self.phase.clone() {
            ShowcasePhase::WaitingGpu { baseline_frame } => {
                if Self::gpu_ready_after(baseline_frame, residency, workset, stream) {
                    self.start_reveal(scene);
                }
            }
            ShowcasePhase::Reveal { elapsed } => {
                let elapsed = if self.paused {
                    elapsed
                } else {
                    elapsed + dt.max(0.0)
                };
                let progress = (elapsed / self.tuning.duration).clamp(0.0, 1.0);
                self.apply_reveal(scene, progress);
                if progress >= 1.0 {
                    if let Some(node) = self.cloud_node {
                        scene.set_gaussian_presentation(node, GaussianPresentation::default());
                    }
                    self.phase = ShowcasePhase::Complete;
                    self.paused = false;
                    log::info!("Gaussian radial reveal complete; baseline presentation restored");
                } else {
                    self.phase = ShowcasePhase::Reveal { elapsed };
                }
            }
            ShowcasePhase::Replay {
                baseline_frame,
                stable_frames,
            } => {
                if Self::gpu_ready_after(baseline_frame, residency, workset, stream) {
                    let stable_frames = stable_frames.saturating_add(1);
                    if stable_frames >= 2 {
                        self.start_reveal(scene);
                    } else {
                        self.phase = ShowcasePhase::Replay {
                            baseline_frame,
                            stable_frames,
                        };
                    }
                }
            }
            ShowcasePhase::AwaitingSource | ShowcasePhase::Loading | ShowcasePhase::Complete => {}
        }
    }

    fn start_reveal(&mut self, scene: &mut Scene) {
        if let Some(node) = self.cloud_node {
            scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::Adaptive);
        }
        self.apply_reveal(scene, 0.0);
        self.phase = ShowcasePhase::Reveal { elapsed: 0.0 };
        self.paused = false;
        log::info!("Coarse GPU frame is ready; adaptive LOD and radial reveal started");
    }

    fn begin_replay(&mut self, scene: &mut Scene, workset: Option<GaussianWorksetStats>) {
        let Some(node) = self.cloud_node else {
            return;
        };
        scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::CoarsestOnly);
        self.apply_reveal(scene, 0.0);
        self.phase = ShowcasePhase::Replay {
            baseline_frame: workset.map(GaussianWorksetStats::submitted_frame),
            stable_frames: 0,
        };
        self.paused = false;
    }

    fn apply_reveal(&mut self, scene: &mut Scene, progress: f32) {
        let Some(node) = self.cloud_node else {
            return;
        };
        let end_radius = self.reveal_end_radius.max(0.1);
        let effect_radius = self.reveal_effect_radius.max(0.1).min(end_radius);
        let animation_progress = progress.clamp(0.0, 1.0);
        let focus_fraction = effect_radius / end_radius;
        let radius_progress = if animation_progress <= CINEMATIC_FOCUS_PHASE {
            focus_fraction * (animation_progress / CINEMATIC_FOCUS_PHASE)
        } else {
            let tail = ((animation_progress - CINEMATIC_FOCUS_PHASE)
                / (1.0 - CINEMATIC_FOCUS_PHASE))
                .clamp(0.0, 1.0);
            let smooth_tail = tail * tail * (3.0 - 2.0 * tail);
            focus_fraction + (1.0 - focus_fraction) * smooth_tail
        };
        let mut reveal = GaussianRadialReveal::new(self.reveal_center, end_radius)
            .expect("runtime-derived reveal bounds are finite and positive");
        reveal
            .set_progress(radius_progress.clamp(0.0, 1.0))
            .expect("animation progress is clamped");
        reveal
            .set_band_width((effect_radius * self.tuning.band_width_fraction).max(0.001))
            .expect("UI-constrained reveal band is positive");
        reveal
            .set_lift_height(effect_radius * self.tuning.lift_fraction)
            .expect("UI-constrained lift is non-negative");
        reveal
            .set_dot_scale(self.tuning.dot_scale)
            .expect("UI-constrained dot scale is normalized");
        reveal
            .set_oscillation(effect_radius * self.tuning.oscillation_fraction)
            .expect("UI-constrained oscillation is non-negative");
        reveal
            .set_tint(Vec3::new(0.22, 0.72, 1.35))
            .expect("the showcase tint is valid scene-linear RGB");
        reveal
            .set_tint_strength(self.tuning.tint_strength)
            .expect("UI-constrained tint strength is normalized");
        scene.set_gaussian_presentation(
            node,
            GaussianPresentation::new(GaussianReveal::Radial(reveal)),
        );
    }

    fn update_camera(&mut self, scene: &mut Scene, input: &Input, dt: f32) {
        let interacting = input.get_mouse_button(MouseButton::Left)
            || input.get_mouse_button(MouseButton::Right)
            || input.scroll_delta().length_squared() > 0.0;
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            self.controls.update(transform, input, camera.fov(), dt);
            if self.auto_orbit && !interacting && self.asset_framed {
                let offset = transform.position - self.camera_target;
                transform.position = self.camera_target
                    + Quat::from_rotation_y(AUTO_ORBIT_RADIANS_PER_SECOND * dt) * offset;
                transform.look_at(self.camera_target, Vec3::Y);
                self.controls.set_position(transform.position);
            }
        });
    }

    fn reset_camera(&mut self, scene: &mut Scene) {
        self.controls.set_target(self.camera_target);
        self.controls.set_position(self.camera_home);
        let _ = scene.edit_main_camera_bundle(|transform, _| {
            transform.position = self.camera_home;
            transform.look_at(self.camera_target, Vec3::Y);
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
                    egui::RichText::new("Coarse-to-fine LOD · Radial Reveal")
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
                        if self.cloud_handle.is_none() {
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

                ui.separator();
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
                        actions.reset_camera = true;
                    }
                });
                ui.checkbox(&mut self.auto_orbit, "Cinematic auto orbit");

                ui.collapsing("Advanced reveal", |ui| {
                    ui.add(
                        egui::Slider::new(&mut self.tuning.duration, 2.0..=12.0)
                            .text("Duration")
                            .suffix(" s"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.tuning.band_width_fraction, 0.01..=0.12)
                            .text("Wave width"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.tuning.lift_fraction, 0.0..=0.08).text("Lift"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.tuning.dot_scale, 0.005..=0.12)
                            .text("Dot scale"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.tuning.oscillation_fraction, 0.0..=0.04)
                            .text("Oscillation"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.tuning.tint_strength, 0.0..=1.0)
                            .text("Wave tint"),
                    );
                });
            });

        egui::Window::new("Gaussian LOD timeline")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -22.0))
            .fixed_size(egui::vec2(520.0, 68.0))
            .show(context, |ui| {
                let progress = self.phase.timeline_progress(self.tuning.duration);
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
                    ui.small("RADIAL WAVE");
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
