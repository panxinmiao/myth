//! [gallery]
//! name = "3DGS Skatepark Cinematic"
//! category = "Gaussian Splatting"
//! description = "A real-world Skatepark reconstruction staged with grid eruption, coarse-first streaming, adaptive LOD, and an SH-rich cinematic camera arc."
//! instructions = "R replay · Space pause · C cinematic/manual camera · H hide HUD"
//! order = 540
//! features = ["3dgs-sog"]
//!
//! The Skatepark capture is by Christoph Schindelar and is published through
//! SuperSplat. This example follows the staging of PlayCanvas' official
//! `lod-streaming-sh` example:
//! https://playcanvas.com/examples/#/gaussian-splatting/lod-streaming-sh
//! Capture author: https://superspl.at/user?id=schindelar3d
//!
//! Native builds accept an optional local Skatepark directory or
//! `lod-meta.json` as their first argument. Without one, the example streams
//! the capture from the default PlayCanvas URL.

#![allow(clippy::doc_link_with_quotes)]

use std::any::Any;
use std::f32::consts::{FRAC_PI_2, TAU};

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[cfg(target_arch = "wasm32")]
use myth::assets::validate_http_asset_source;
use myth::assets::{asset_diagnostic_for_log, asset_source_for_log};
use myth::prelude::*;
use myth::resources::{GaussianAssetHandle, Input, Key};
use myth::{
    GaussianGridReveal, GaussianInstance, GaussianLodConstraint, GaussianPresentation,
    GaussianReveal, ToneMappingMode,
};
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

const DEFAULT_SKATEPARK_URL: &str =
    "https://code.playcanvas.com/examples_data/example_skatepark_02/lod-meta.json";

// These are the authored PlayCanvas world-space values from `lod-streaming-sh`.
const PLAYCANVAS_CAMERA_HOME: Vec3 = Vec3::new(32.0, 2.0, 2.0);
const PLAYCANVAS_FOCUS: Vec3 = Vec3::new(0.0, 0.6, 0.0);
// Keep the final framing outside the dense perimeter foliage. A closer orbit
// position can put the camera inside foreground tree splats, which reads as
// missing scene data even after the streamed workset has fully converged.
const HERO_CAMERA_POSITION: Vec3 = Vec3::new(-15.0, 2.6, 24.0);
const HERO_CAMERA_TARGET: Vec3 = Vec3::new(-1.0, 0.8, 0.4);
const HERO_CAMERA_FOV_DEGREES: f32 = 67.0;
// PlayCanvas' default unified work buffer invokes the reveal hook in world
// space. Myth's public presentation API is node-local, so Rx(-90) converts
// the authored world center through this example's Rx(+90) node transform.
const MYTH_REVEAL_CENTER_LOCAL: Vec3 = Vec3::new(0.0, 0.0, -0.6);
const PLAYCANVAS_FOV_DEGREES: f32 = 75.0;
const REVEAL_END_RADIUS: f32 = 35.0;

const BLACK_FADE_SECONDS: f32 = 0.55;
const LOADING_SPINNER_DOTS: usize = 12;
const COARSE_ONLY_SECONDS: f32 = 1.25;
// 35 * 0.2 + 0.7 + max(0.3, 0.6), exactly matching the authored effect.
const REVEAL_SECONDS: f32 = 8.3;
const CAMERA_ARRIVAL_SECONDS: f32 = 13.0;
const MIN_LOD_SETTLE_SECONDS: f32 = 1.0;
const MAX_LOD_SETTLE_SECONDS: f32 = 3.0;
// The streamed LOD planner evaluates demand roughly every ten frames. Requiring
// twelve distinct submitted frames keeps the final view stable across at least
// one complete planner interval without assuming a particular refresh rate.
const LOD_STABLE_FRAMES: u8 = 12;
const HERO_HOLD_SECONDS: f32 = 4.5;
const MAX_SHOWCASE_SECONDS: f32 =
    CAMERA_ARRIVAL_SECONDS + MAX_LOD_SETTLE_SECONDS + HERO_HOLD_SECONDS;

#[derive(Debug, Clone, Copy)]
enum SourceOrigin {
    #[cfg(not(target_arch = "wasm32"))]
    NativeArgument,
    PlayCanvasCdn,
    #[cfg(target_arch = "wasm32")]
    WebOverride,
    Invalid,
}

impl SourceOrigin {
    const fn label(self) -> &'static str {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::NativeArgument => "Native local asset",
            Self::PlayCanvasCdn => "PlayCanvas CDN",
            #[cfg(target_arch = "wasm32")]
            Self::WebOverride => "Web #content override",
            Self::Invalid => "Invalid launch source",
        }
    }
}

#[derive(Debug)]
struct LaunchSource {
    source: String,
    origin: SourceOrigin,
}

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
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

#[cfg(not(target_arch = "wasm32"))]
fn is_http_source(source: &str) -> bool {
    let source = source.trim_start();
    source
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http:"))
        || source
            .get(..6)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https:"))
}

fn require_streamed_sog_manifest(source: &str) -> Result<(), String> {
    if !source_filename(source).eq_ignore_ascii_case("lod-meta.json") {
        return Err(format!(
            "'{source}' is not a Streamed SOG source; expected a directory or lod-meta.json"
        ));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn normalize_native_source(requested: impl AsRef<std::ffi::OsStr>) -> Result<String, String> {
    let requested = requested.as_ref().to_string_lossy().trim().to_string();
    if requested.is_empty() {
        return Err("the requested Streamed SOG source is empty".to_string());
    }
    if is_http_source(&requested) {
        return Err(
            "the optional Native argument must be a local Skatepark directory or lod-meta.json; \
             omit it to use the default PlayCanvas URL"
                .to_string(),
        );
    }

    let mut path = PathBuf::from(requested);
    if path.is_dir() {
        path.push("lod-meta.json");
    }
    let source = path.to_string_lossy().into_owned();
    require_streamed_sog_manifest(&source)?;
    Ok(source)
}

#[cfg(not(target_arch = "wasm32"))]
fn native_launch_source_from(
    requested: Option<std::ffi::OsString>,
) -> Result<LaunchSource, String> {
    if let Some(requested) = requested
        && !requested.to_string_lossy().trim().is_empty()
    {
        return Ok(LaunchSource {
            source: normalize_native_source(requested)?,
            origin: SourceOrigin::NativeArgument,
        });
    }

    Ok(LaunchSource {
        source: DEFAULT_SKATEPARK_URL.to_string(),
        origin: SourceOrigin::PlayCanvasCdn,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn native_launch_source() -> Result<LaunchSource, String> {
    native_launch_source_from(std::env::args_os().nth(1))
}

#[cfg(target_arch = "wasm32")]
fn validate_web_source(source: &str) -> Result<String, String> {
    let source = source.trim();
    require_streamed_sog_manifest(source)?;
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
fn web_launch_source() -> Result<LaunchSource, String> {
    let location = web_sys::window()
        .ok_or_else(|| "browser window is unavailable".to_string())?
        .location();
    let hash = location
        .hash()
        .map_err(|error| format!("failed to read URL fragment: {error:?}"))?;
    let params = web_sys::UrlSearchParams::new_with_str(hash.strip_prefix('#').unwrap_or(&hash))
        .map_err(|error| format!("failed to parse URL fragment: {error:?}"))?;
    let override_source = params
        .get("content")
        .filter(|value| !value.trim().is_empty());
    let (source, origin) = override_source.map_or_else(
        || {
            (
                DEFAULT_SKATEPARK_URL.to_string(),
                SourceOrigin::PlayCanvasCdn,
            )
        },
        |source| (source, SourceOrigin::WebOverride),
    );
    Ok(LaunchSource {
        source: validate_web_source(&source)?,
        origin,
    })
}

fn launch_source() -> Result<LaunchSource, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        native_launch_source()
    }
    #[cfg(target_arch = "wasm32")]
    {
        web_launch_source()
    }
}

fn smoothstep(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    value * value * (3.0 - 2.0 * value)
}

fn smooth_lerp(from: Vec3, to: Vec3, value: f32) -> Vec3 {
    from.lerp(to, smoothstep(value))
}

fn camera_track(elapsed: f32) -> (Vec3, Vec3, f32) {
    let (position, target) = if elapsed < 3.5 {
        let t = elapsed / 3.5;
        (
            smooth_lerp(PLAYCANVAS_CAMERA_HOME, Vec3::new(27.0, 2.8, 13.0), t),
            smooth_lerp(PLAYCANVAS_FOCUS, Vec3::new(0.0, 0.75, 0.5), t),
        )
    } else if elapsed < 7.5 {
        let t = (elapsed - 3.5) / 4.0;
        (
            smooth_lerp(Vec3::new(27.0, 2.8, 13.0), Vec3::new(10.0, 3.4, 28.0), t),
            smooth_lerp(Vec3::new(0.0, 0.75, 0.5), Vec3::new(-0.4, 0.85, 0.8), t),
        )
    } else if elapsed < 10.5 {
        let t = (elapsed - 7.5) / 3.0;
        (
            smooth_lerp(Vec3::new(10.0, 3.4, 28.0), Vec3::new(-15.0, 2.6, 24.0), t),
            smooth_lerp(Vec3::new(-0.4, 0.85, 0.8), Vec3::new(-1.0, 0.8, 0.4), t),
        )
    } else if elapsed < CAMERA_ARRIVAL_SECONDS {
        let t = (elapsed - 10.5) / (CAMERA_ARRIVAL_SECONDS - 10.5);
        (
            smooth_lerp(Vec3::new(-15.0, 2.6, 24.0), HERO_CAMERA_POSITION, t),
            smooth_lerp(Vec3::new(-1.0, 0.8, 0.4), HERO_CAMERA_TARGET, t),
        )
    } else {
        (HERO_CAMERA_POSITION, HERO_CAMERA_TARGET)
    };
    let fov = PLAYCANVAS_FOV_DEGREES
        + (HERO_CAMERA_FOV_DEGREES - PLAYCANVAS_FOV_DEGREES) * smoothstep((elapsed - 7.5) / 5.0);
    (position, target, fov)
}

fn overlay_frame(context: &egui::Context) -> egui::Frame {
    egui::Frame::window(&context.global_style())
        .inner_margin(14)
        .corner_radius(10)
        .fill(egui::Color32::from_rgba_unmultiplied(5, 9, 16, 218))
        .stroke(egui::Stroke::new(
            1.0_f32,
            egui::Color32::from_rgba_unmultiplied(118, 221, 255, 70),
        ))
}

fn paint_indeterminate_loading(
    context: &egui::Context,
    painter: &egui::Painter,
    content_rect: egui::Rect,
    phase_label: &str,
    source_label: &str,
) {
    context.request_repaint();
    let time = context.input(|input| input.time) as f32;
    let center = content_rect.center();

    painter.text(
        center - egui::vec2(0.0, 36.0),
        egui::Align2::CENTER_CENTER,
        "MYTH ENGINE",
        egui::FontId::proportional(28.0),
        egui::Color32::from_rgb(220, 244, 255),
    );
    painter.text(
        center,
        egui::Align2::CENTER_CENTER,
        format!("{phase_label} · {source_label}"),
        egui::FontId::proportional(13.0),
        egui::Color32::from_rgb(119, 225, 255),
    );

    let spinner_center = center + egui::vec2(0.0, 34.0);
    let head_angle = (time * 0.9).rem_euclid(1.0) * TAU;
    for index in 0..LOADING_SPINNER_DOTS {
        let angle = index as f32 * TAU / LOADING_SPINNER_DOTS as f32 - FRAC_PI_2;
        let trail = (head_angle - angle).rem_euclid(TAU) / TAU;
        let intensity = (1.0 - trail).powf(2.2);
        let offset = egui::vec2(angle.cos(), angle.sin()) * 11.0;
        let alpha = (70.0 + intensity * 185.0).round() as u8;
        painter.circle_filled(
            spinner_center + offset,
            1.8 + intensity * 1.1,
            egui::Color32::from_rgba_unmultiplied(119, 225, 255, alpha),
        );
    }

    // This is deliberately indeterminate: the HTTP asset API cannot expose a
    // trustworthy total byte count, and streamed LOD demand changes with the
    // camera. The moving segment communicates continued progress without
    // inventing a percentage.
    let track =
        egui::Rect::from_center_size(center + egui::vec2(0.0, 62.0), egui::vec2(220.0, 3.0));
    painter.rect_filled(
        track,
        2.0,
        egui::Color32::from_rgba_unmultiplied(119, 225, 255, 34),
    );
    let segment_width = 58.0;
    let travel = (time * 0.32).rem_euclid(1.0);
    let segment_center =
        track.left() - segment_width * 0.5 + travel * (track.width() + segment_width);
    let segment_left = (segment_center - segment_width * 0.5).max(track.left());
    let segment_right = (segment_center + segment_width * 0.5).min(track.right());
    if segment_right > segment_left {
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(segment_left, track.top()),
                egui::pos2(segment_right, track.bottom()),
            ),
            2.0,
            egui::Color32::from_rgb(119, 225, 255),
        );
    }
}

#[derive(Debug, Clone, Copy)]
struct StreamObservation {
    source_identity: u64,
    cache_revision: u64,
    requested_chunks: u32,
    demand_busy: bool,
    failed_chunks: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LodSettleSignature {
    cache_revision: u64,
    requested_chunks: u32,
    requested_units: u64,
    candidate_splats: u64,
    selected_splats: u64,
}

#[derive(Debug, Clone, Copy)]
struct LodSettleSample {
    submitted_frame: u64,
    signature: LodSettleSignature,
    budget_limited: bool,
}

#[derive(Debug, Clone)]
enum CinematicPhase {
    Loading,
    PrimingBaseline {
        baseline_frame: Option<u64>,
    },
    PrimingGrid {
        baseline_frame: Option<u64>,
    },
    Playing {
        elapsed: f32,
        adaptive_lod: bool,
        reveal_complete: bool,
    },
    Settling {
        elapsed: f32,
        stable_frames: u8,
        last_submitted_frame: Option<u64>,
        last_signature: Option<LodSettleSignature>,
    },
    HeroHold {
        elapsed: f32,
        started_at: f32,
    },
    Complete,
    Failed,
}

impl CinematicPhase {
    fn is_preparing(&self) -> bool {
        matches!(
            self,
            Self::Loading | Self::PrimingBaseline { .. } | Self::PrimingGrid { .. }
        )
    }

    fn label(&self) -> &'static str {
        match self {
            Self::Loading => "STREAMING SKATEPARK",
            Self::PrimingBaseline { .. } => "PREPARING COARSE LOD",
            Self::PrimingGrid { .. } => "PREPARING GRID ERUPTION",
            Self::Playing {
                adaptive_lod: false,
                ..
            } => "COARSE GRID ERUPTION",
            Self::Playing {
                adaptive_lod: true, ..
            } => "ADAPTIVE LOD · SH3",
            Self::Settling { .. } => "FINAL LOD SETTLE",
            Self::HeroHold { .. } => "HERO HOLD",
            Self::Complete => "HERO FRAME",
            Self::Failed => "ASSET UNAVAILABLE",
        }
    }

    fn progress(&self) -> f32 {
        match self {
            Self::Loading => 0.02,
            Self::PrimingBaseline { .. } => 0.04,
            Self::PrimingGrid { .. } => 0.07,
            Self::Playing { elapsed, .. } => (elapsed / MAX_SHOWCASE_SECONDS).clamp(0.0, 1.0),
            Self::Settling { elapsed, .. } => {
                ((CAMERA_ARRIVAL_SECONDS + elapsed) / MAX_SHOWCASE_SECONDS).clamp(0.0, 1.0)
            }
            Self::HeroHold {
                elapsed,
                started_at,
            } => ((started_at + elapsed) / MAX_SHOWCASE_SECONDS).clamp(0.0, 1.0),
            Self::Complete => 1.0,
            Self::Failed => 0.0,
        }
    }

    fn elapsed(&self) -> Option<f32> {
        match self {
            Self::Playing { elapsed, .. } => Some(*elapsed),
            Self::Settling { .. } | Self::HeroHold { .. } | Self::Complete => {
                Some(CAMERA_ARRIVAL_SECONDS)
            }
            Self::Loading
            | Self::PrimingBaseline { .. }
            | Self::PrimingGrid { .. }
            | Self::Failed => None,
        }
    }
}

struct GaussianCinematicReveal {
    ui_pass: UiPass,
    controls: OrbitControls,
    asset_handle: Option<GaussianAssetHandle>,
    cloud_node: Option<NodeHandle>,
    source: String,
    source_origin: SourceOrigin,
    load_error: Option<String>,
    phase: CinematicPhase,
    paused: bool,
    cinematic_camera: bool,
    show_hud: bool,
}

impl AppHandler for GaussianCinematicReveal {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let wgpu_ctx = engine
            .renderer
            .wgpu_ctx()
            .expect("renderer must be initialized before the Skatepark cinematic");
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the Skatepark cinematic requires the winit backend");
        let mut ui_pass = UiPass::new(&wgpu_ctx.device, wgpu_ctx.surface_view_format, winit_window);
        let (width, height) = engine.size();
        ui_pass.resize(width, height, render_pixels_per_point(engine, window));

        let scene = engine.scene_manager.create_active();
        // scene
        //     .background
        //     .set_mode(BackgroundMode::color(0.2, 0.2, 0.2));
        scene.tone_mapping.set_mode(ToneMappingMode::ACESFilmic);
        scene.tone_mapping.set_exposure(1.5);

        let camera = scene.add_camera(Camera::new_perspective(
            PLAYCANVAS_FOV_DEGREES,
            16.0 / 9.0,
            0.05,
        ));
        scene
            .edit_node(camera)
            .set_position_vec(PLAYCANVAS_CAMERA_HOME)
            .look_at(PLAYCANVAS_FOCUS);
        scene.active_camera = Some(camera);

        let (source, source_origin, asset_handle, load_error, phase) = match launch_source() {
            Ok(launch) => {
                log::info!(
                    "Skatepark source: {} ({})",
                    launch.origin.label(),
                    asset_source_for_log(&launch.source)
                );
                let handle = engine.assets.load_gaussian_sog(launch.source.clone());
                (
                    launch.source,
                    launch.origin,
                    Some(handle),
                    None,
                    CinematicPhase::Loading,
                )
            }
            Err(error) => (
                DEFAULT_SKATEPARK_URL.to_string(),
                SourceOrigin::Invalid,
                None,
                Some(error),
                CinematicPhase::Failed,
            ),
        };
        let mut controls = OrbitControls::new(PLAYCANVAS_CAMERA_HOME, PLAYCANVAS_FOCUS);
        controls.enable_pan = false;
        controls.min_distance = 3.0;
        controls.max_distance = 90.0;

        Self {
            ui_pass,
            controls,
            asset_handle,
            cloud_node: None,
            source,
            source_origin,
            load_error,
            phase,
            paused: false,
            cinematic_camera: true,
            show_hud: true,
        }
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the Skatepark cinematic requires the winit backend");
        if let WindowEvent::Resized(_) = event {
            let (width, height) = engine.size();
            self.ui_pass
                .resize(width, height, render_pixels_per_point(engine, window));
        }
        self.ui_pass.handle_input(winit_window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        let residency = engine.renderer.gaussian_residency_stats();
        let workset = engine.renderer.gaussian_workset_stats();
        let presentation = engine.renderer.gaussian_streaming_presentation_stats();
        let stream_observation = self
            .asset_handle
            .and_then(|handle| engine.assets.streamed_sog_snapshot(handle))
            .map(|snapshot| {
                let stats = snapshot.stats();
                StreamObservation {
                    source_identity: snapshot.source_identity(),
                    cache_revision: snapshot.cache_revision(),
                    requested_chunks: stats.requested,
                    demand_busy: stats.queued != 0 || stats.loading != 0,
                    failed_chunks: stats.failed,
                }
            });

        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        let presentation_frame = presentation
            .as_ref()
            .map(GaussianStreamingPresentationStats::submitted_frame);
        self.poll_asset(scene, &engine.assets, presentation_frame);

        if engine.input.get_key_down(Key::R) && self.cloud_node.is_some() {
            self.begin_replay(scene, presentation_frame);
        }
        if engine.input.get_key_down(Key::Space)
            && matches!(
                self.phase,
                CinematicPhase::Playing { .. }
                    | CinematicPhase::Settling { .. }
                    | CinematicPhase::HeroHold { .. }
            )
        {
            self.paused = !self.paused;
        }
        if engine.input.get_key_down(Key::C) {
            self.cinematic_camera = !self.cinematic_camera;
            if !self.cinematic_camera {
                self.seed_manual_controls(scene);
            }
        }
        if engine.input.get_key_down(Key::H) {
            self.show_hud = !self.show_hud;
        }

        self.advance_timeline(
            scene,
            residency,
            workset,
            presentation.as_ref(),
            stream_observation,
            frame.dt,
        );
        self.update_camera(scene, &engine.input, frame.dt);

        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the Skatepark cinematic requires the winit backend");
        let ui_frame = self.ui_pass.begin_frame(winit_window);
        let ((), output) = ui_frame.run(|root_ui| self.render_ui(root_ui.ctx()));
        self.ui_pass.end_frame(winit_window, output);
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
                let surface_out = rdg.add_pass("Skatepark_Cinematic_UI", |builder| {
                    let out =
                        builder.mutate_texture(blackboard.surface_out, "Surface_With_Skatepark_UI");
                    (
                        UiPassNode {
                            pass: ui_pass,
                            target_tex: out,
                        },
                        out,
                    )
                });
                GraphBlackboard {
                    surface_out,
                    ..blackboard
                }
            })
            .render();
    }
}

impl GaussianCinematicReveal {
    fn poll_asset(&mut self, scene: &mut Scene, assets: &AssetServer, baseline_frame: Option<u64>) {
        if self.cloud_node.is_some() || !matches!(self.phase, CinematicPhase::Loading) {
            return;
        }
        let Some(handle) = self.asset_handle else {
            return;
        };
        if assets.gaussian_assets.get(handle).is_some()
            && assets.streamed_sog_snapshot(handle).is_some()
        {
            let instance = GaussianInstance::with_lod_constraint(
                handle,
                GaussianPresentation::default(),
                GaussianLodConstraint::CoarsestOnly,
            );
            let node = scene.add_gaussian_instance("skatepark_streamed_sog", instance);

            // Myth decodes SOG/PLY data through Rx(180) into Gaussian render-local
            // space. PlayCanvas authors this scene with an Rx(-90) entity transform.
            // Rx(+90) on Myth's node cancels the loader basis and reproduces that
            // authored PlayCanvas world orientation, so its camera can stay in the
            // published [32, 2, 2] world position.
            scene
                .edit_node(node)
                .set_rotation(Quat::from_rotation_x(FRAC_PI_2));
            self.cloud_node = Some(node);
            self.reset_camera(scene);
            self.phase = CinematicPhase::PrimingBaseline { baseline_frame };
            log::info!("Skatepark metadata is ready; waiting for the coarse GPU presentation");
        } else if let Some(error) = assets.gaussian_assets.get_error(handle) {
            let diagnostic = asset_diagnostic_for_log(&error, &self.source);
            self.load_error = Some(format!("Streamed SOG load failed: {diagnostic}"));
            self.phase = CinematicPhase::Failed;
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

    fn lod_settle_sample(
        handle: GaussianAssetHandle,
        residency: Option<GaussianResidencyStats>,
        workset: Option<GaussianWorksetStats>,
        presentation: Option<&GaussianStreamingPresentationStats>,
        stream: Option<StreamObservation>,
    ) -> Option<LodSettleSample> {
        let (residency, workset, presentation, stream) =
            (residency?, workset?, presentation?, stream?);
        let source = presentation.sources().iter().find(|source| {
            source.handle() == handle
                && source.source_identity() == stream.source_identity
                && source.kind() == GaussianStreamingSourceKind::StreamedSog
        })?;
        if stream.demand_busy
            || stream.failed_chunks != 0
            || !source.lod_settled()
            || source.draw_submitted_region_instances() == 0
            || source.submitted_selected_splats() == 0
            || presentation.submitted_frame() != workset.submitted_frame()
            || residency.submitted_frame() != workset.submitted_frame()
            || residency.requested_units() == 0
            || residency.cache_miss_units() != 0
            || residency.deferred_units() != 0
            || residency.resident_units() == 0
            || workset.workset_count() == 0
            || workset.candidate_splats() == 0
            || workset.selected_splats() == 0
        {
            return None;
        }

        Some(LodSettleSample {
            submitted_frame: workset.submitted_frame(),
            signature: LodSettleSignature {
                cache_revision: stream.cache_revision,
                requested_chunks: stream.requested_chunks,
                requested_units: residency.requested_units(),
                candidate_splats: workset.candidate_splats(),
                selected_splats: workset.selected_splats(),
            },
            // A positive dropped count can be the correct steady state under the
            // authored 3M scene budget, so it is diagnostic rather than a gate.
            budget_limited: workset.dropped_splats() > 0,
        })
    }

    fn advance_timeline(
        &mut self,
        scene: &mut Scene,
        residency: Option<GaussianResidencyStats>,
        workset: Option<GaussianWorksetStats>,
        presentation: Option<&GaussianStreamingPresentationStats>,
        stream: Option<StreamObservation>,
        dt: f32,
    ) {
        let handle = self.asset_handle;
        let source_identity = stream.map(|stream| stream.source_identity);
        match self.phase.clone() {
            CinematicPhase::PrimingBaseline { baseline_frame } => {
                if handle
                    .zip(source_identity)
                    .is_some_and(|(handle, source_identity)| {
                        Self::gpu_ready_after(handle, source_identity, baseline_frame, presentation)
                    })
                {
                    self.apply_grid_reveal(scene, 0.0);
                    self.phase = CinematicPhase::PrimingGrid {
                        baseline_frame: presentation
                            .map(GaussianStreamingPresentationStats::submitted_frame),
                    };
                }
            }
            CinematicPhase::PrimingGrid { baseline_frame } => {
                if handle
                    .zip(source_identity)
                    .is_some_and(|(handle, source_identity)| {
                        Self::gpu_ready_after(handle, source_identity, baseline_frame, presentation)
                    })
                {
                    self.phase = CinematicPhase::Playing {
                        elapsed: 0.0,
                        adaptive_lod: false,
                        reveal_complete: false,
                    };
                    self.paused = false;
                }
            }
            CinematicPhase::Playing {
                elapsed,
                mut adaptive_lod,
                mut reveal_complete,
            } => {
                let elapsed = if self.paused {
                    elapsed
                } else {
                    (elapsed + dt.max(0.0)).min(CAMERA_ARRIVAL_SECONDS)
                };
                if !adaptive_lod && elapsed >= COARSE_ONLY_SECONDS {
                    if let Some(node) = self.cloud_node {
                        scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::Adaptive);
                    }
                    adaptive_lod = true;
                }
                if !reveal_complete {
                    if elapsed >= REVEAL_SECONDS {
                        if let Some(node) = self.cloud_node {
                            scene.set_gaussian_presentation(node, GaussianPresentation::default());
                        }
                        reveal_complete = true;
                    } else {
                        self.apply_grid_reveal(scene, (elapsed / REVEAL_SECONDS).clamp(0.0, 1.0));
                    }
                }
                if elapsed >= CAMERA_ARRIVAL_SECONDS {
                    self.phase = CinematicPhase::Settling {
                        elapsed: 0.0,
                        stable_frames: 0,
                        last_submitted_frame: workset.map(GaussianWorksetStats::submitted_frame),
                        last_signature: None,
                    };
                } else {
                    self.phase = CinematicPhase::Playing {
                        elapsed,
                        adaptive_lod,
                        reveal_complete,
                    };
                }
            }
            CinematicPhase::Settling {
                elapsed,
                stable_frames,
                last_submitted_frame,
                last_signature,
            } => {
                let dt = if self.paused { 0.0 } else { dt.max(0.0) };
                let elapsed = (elapsed + dt).min(MAX_LOD_SETTLE_SECONDS);
                let sample = handle.and_then(|handle| {
                    Self::lod_settle_sample(handle, residency, workset, presentation, stream)
                });
                let (stable_frames, last_submitted_frame, last_signature) = match sample {
                    Some(sample)
                        if last_submitted_frame
                            .is_some_and(|frame| sample.submitted_frame <= frame) =>
                    {
                        (stable_frames, last_submitted_frame, last_signature)
                    }
                    Some(sample) => {
                        let stable_frames = if last_signature == Some(sample.signature) {
                            stable_frames.saturating_add(1)
                        } else {
                            1
                        };
                        (
                            stable_frames,
                            Some(sample.submitted_frame),
                            Some(sample.signature),
                        )
                    }
                    None => (0, last_submitted_frame, None),
                };
                let settled =
                    elapsed >= MIN_LOD_SETTLE_SECONDS && stable_frames >= LOD_STABLE_FRAMES;
                let timed_out = elapsed >= MAX_LOD_SETTLE_SECONDS;
                if settled || timed_out {
                    if settled {
                        log::info!(
                            "Skatepark final LOD converged across {stable_frames} submitted frames{}",
                            if sample.is_some_and(|sample| sample.budget_limited) {
                                " (scene budget limited)"
                            } else {
                                ""
                            }
                        );
                    } else {
                        log::warn!(
                            "Skatepark final LOD settle reached its {MAX_LOD_SETTLE_SECONDS:.1}s cap; continuing to the hero hold"
                        );
                    }
                    self.phase = CinematicPhase::HeroHold {
                        elapsed: 0.0,
                        started_at: CAMERA_ARRIVAL_SECONDS + elapsed,
                    };
                } else {
                    self.phase = CinematicPhase::Settling {
                        elapsed,
                        stable_frames,
                        last_submitted_frame,
                        last_signature,
                    };
                }
            }
            CinematicPhase::HeroHold {
                elapsed,
                started_at,
            } => {
                let elapsed = if self.paused {
                    elapsed
                } else {
                    (elapsed + dt.max(0.0)).min(HERO_HOLD_SECONDS)
                };
                if elapsed >= HERO_HOLD_SECONDS {
                    self.phase = CinematicPhase::Complete;
                    self.paused = false;
                } else {
                    self.phase = CinematicPhase::HeroHold {
                        elapsed,
                        started_at,
                    };
                }
            }
            CinematicPhase::Loading | CinematicPhase::Complete | CinematicPhase::Failed => {}
        }
    }

    fn begin_replay(&mut self, scene: &mut Scene, baseline_frame: Option<u64>) {
        let Some(node) = self.cloud_node else {
            return;
        };
        scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::CoarsestOnly);
        self.apply_grid_reveal(scene, 0.0);
        self.phase = CinematicPhase::PrimingGrid { baseline_frame };
        self.paused = false;
        self.cinematic_camera = true;
        self.reset_camera(scene);
    }

    fn apply_grid_reveal(&self, scene: &mut Scene, progress: f32) {
        let Some(node) = self.cloud_node else {
            return;
        };
        let mut reveal = GaussianGridReveal::new(MYTH_REVEAL_CENTER_LOCAL, REVEAL_END_RADIUS)
            .expect("the authored Skatepark reveal bounds are finite and positive");
        reveal
            .set_progress(progress.clamp(0.0, 1.0))
            .expect("timeline progress is clamped");
        reveal
            .set_block_count(6)
            .expect("the authored block count is valid");
        reveal
            .set_block_size(4.0)
            .expect("the authored block size is valid");
        reveal
            .set_delay(0.2)
            .expect("the authored block delay is valid");
        reveal
            .set_duration(0.7)
            .expect("the authored block duration is valid");
        reveal
            .set_dot_size(0.01)
            .expect("the authored dot size is valid");
        reveal
            .set_move_tint(Vec3::new(1.0, 0.0, 1.0))
            .expect("the authored move tint is valid");
        reveal
            .set_move_tint_intensity(0.2)
            .expect("the authored move tint intensity is valid");
        reveal
            .set_land_tint(Vec3::new(2.0, 2.0, 0.0))
            .expect("the authored landing tint is valid");
        reveal
            .set_land_duration(0.6)
            .expect("the authored landing duration is valid");
        scene.set_gaussian_presentation(
            node,
            GaussianPresentation::new(GaussianReveal::Grid(reveal)),
        );
    }

    fn update_camera(&mut self, scene: &mut Scene, input: &Input, dt: f32) {
        let elapsed = self.phase.elapsed();
        let cinematic_camera = self.cinematic_camera;
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            if cinematic_camera {
                let elapsed = elapsed.unwrap_or(0.0);
                let (position, target, fov) = camera_track(elapsed);
                transform.position = position;
                transform.look_at(target, Vec3::Y);
                camera.set_fov_degrees(fov);
                self.controls.set_position(position);
                self.controls.set_target(target);
            } else {
                self.controls.update(transform, input, camera.fov(), dt);
            }
        });
    }

    fn seed_manual_controls(&mut self, scene: &mut Scene) {
        let _ = scene.edit_main_camera_bundle(|transform, _| {
            self.controls.set_position(transform.position);
            let target = self
                .phase
                .elapsed()
                .map_or(PLAYCANVAS_FOCUS, |elapsed| camera_track(elapsed).1);
            self.controls.set_target(target);
        });
    }

    fn reset_camera(&mut self, scene: &mut Scene) {
        self.controls.set_position(PLAYCANVAS_CAMERA_HOME);
        self.controls.set_target(PLAYCANVAS_FOCUS);
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            transform.position = PLAYCANVAS_CAMERA_HOME;
            transform.look_at(PLAYCANVAS_FOCUS, Vec3::Y);
            camera.set_fov_degrees(PLAYCANVAS_FOV_DEGREES);
            camera.set_near(0.05);
            camera.set_far(500.0);
        });
    }

    fn render_ui(&self, context: &egui::Context) {
        let black_alpha = match &self.phase {
            phase if phase.is_preparing() => 255,
            CinematicPhase::Playing { elapsed, .. } if *elapsed < BLACK_FADE_SECONDS => {
                ((1.0 - smoothstep(*elapsed / BLACK_FADE_SECONDS)) * 255.0) as u8
            }
            _ => 0,
        };
        if black_alpha > 0 {
            let content_rect = context.content_rect();
            let painter = context.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("skatepark_blackout"),
            ));
            painter.rect_filled(
                content_rect,
                0.0,
                egui::Color32::from_black_alpha(black_alpha),
            );
            if self.phase.is_preparing() {
                paint_indeterminate_loading(
                    context,
                    &painter,
                    content_rect,
                    self.phase.label(),
                    self.source_origin.label(),
                );
            }
        }
        if !self.show_hud {
            return;
        }

        egui::Window::new("Skatepark cinematic")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(20.0, 20.0))
            .fixed_size(egui::vec2(330.0, 116.0))
            .show(context, |ui| {
                ui.heading("SKATEPARK");
                ui.label(
                    egui::RichText::new(self.phase.label())
                        .strong()
                        .color(egui::Color32::from_rgb(119, 225, 255)),
                );
                ui.add(
                    egui::ProgressBar::new(self.phase.progress())
                        .animate(self.phase.is_preparing())
                        .desired_width(300.0),
                );
                if let Some(error) = &self.load_error {
                    ui.small(egui::RichText::new(error).color(egui::Color32::LIGHT_RED));
                } else {
                    ui.small(format!(
                        "{} · adaptive LOD · SH3",
                        self.source_origin.label()
                    ));
                }
                ui.small("R replay · Space pause · C camera · H HUD");
            });

        egui::Window::new("Skatepark credit")
            .title_bar(false)
            .frame(egui::Frame::NONE.fill(egui::Color32::from_black_alpha(108)))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-18.0, -16.0))
            .show(context, |ui| {
                ui.small(
                    egui::RichText::new("Skatepark · Christoph Schindelar · SuperSplat")
                        .color(egui::Color32::from_gray(196)),
                );
            });
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn native_launch_without_an_argument_uses_the_default_url() {
        let launch = native_launch_source_from(None).expect("the default URL should be valid");

        assert_eq!(launch.source, DEFAULT_SKATEPARK_URL);
        assert!(matches!(launch.origin, SourceOrigin::PlayCanvasCdn));
    }

    #[test]
    fn native_launch_accepts_a_local_manifest_argument() {
        let manifest = PathBuf::from("captures")
            .join("skatepark")
            .join("lod-meta.json");
        let launch = native_launch_source_from(Some(manifest.clone().into_os_string()))
            .expect("a lod-meta.json path should be accepted");

        assert_eq!(PathBuf::from(launch.source), manifest);
        assert!(matches!(launch.origin, SourceOrigin::NativeArgument));
    }

    #[test]
    fn native_launch_expands_a_local_directory_argument() {
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples");
        assert!(directory.is_dir());

        let launch = native_launch_source_from(Some(directory.clone().into_os_string()))
            .expect("a local directory should be accepted");

        assert_eq!(
            PathBuf::from(launch.source),
            directory.join("lod-meta.json")
        );
        assert!(matches!(launch.origin, SourceOrigin::NativeArgument));
    }

    #[test]
    fn native_launch_rejects_non_manifest_and_remote_arguments() {
        let non_manifest =
            native_launch_source_from(Some("skatepark.sog".into())).expect_err("wrong format");
        assert!(non_manifest.contains("expected a directory or lod-meta.json"));

        let remote = native_launch_source_from(Some(DEFAULT_SKATEPARK_URL.into()))
            .expect_err("the optional argument is local-only");
        assert!(remote.contains("must be a local Skatepark directory"));
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to create the Skatepark cinematic async runtime");
    #[cfg(not(target_arch = "wasm32"))]
    let _runtime_guard = runtime.enter();

    let mut renderer_settings = RendererSettings {
        path: RenderPath::HighFidelity,
        vsync: false,
        ..Default::default()
    };
    // Match the official PlayCanvas Skatepark preset. On the web, zero means
    // "use Myth's device-derived safe capacity"; native gets the authored 3M cap.
    renderer_settings.gaussian_lod.fallback_lod_base_distance = 15.0;
    renderer_settings.gaussian_lod.fallback_lod_multiplier = 4.0;
    renderer_settings.gaussian_lod.behind_penalty = 2.0;
    renderer_settings.gaussian_lod.scene_splat_budget = if cfg!(target_arch = "wasm32") {
        0
    } else {
        3_000_000
    };

    App::new()
        .with_title("Myth Engine — 3DGS Skatepark Cinematic")
        .with_settings(renderer_settings)
        .run::<GaussianCinematicReveal>()
}
