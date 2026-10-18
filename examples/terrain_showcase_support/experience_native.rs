//! Finite native-window settings comparison and input-capture validation.
//! App owns simulation timing and Engine::update. Measurement never waits for
//! the GPU or reads pixels; screenshots happen in separate excluded stages.
//! Stage controls use Engine Input injection, not OS keyboard/mouse operation.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use myth::{
    prelude::*,
    render::core::{FrameReadbackPixelFormat, FrameReadbackRequestId},
    resources::{ButtonState, Key, MouseButton},
};
use serde_json::{Value, json};

use super::{
    Showcase,
    graphics::{Aa, Quality},
};

static RUN_ID: OnceLock<String> = OnceLock::new();
const BRIDGE_X: f32 = 272.35947;
const PHASE_NAMES: [&str; 4] = ["high", "high-no-ssao", "low", "high-msaa4"];

fn error(message: impl std::fmt::Display) -> myth::Error {
    myth::Error::General(format!("native experience validation: {message}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Warmup,
    Measure,
    PhaseCapture,
    PanelApproach,
    PanelSettle,
    PanelHeld,
    PanelCapture,
    Release,
    LookControl,
    ResetControl,
    ResetSettle,
    TabFly,
    TabFlyRelease,
    TabReturn,
    ControlsSettle,
    ResumeWalk,
    WalkCapture,
    Jump,
    Landing,
    FinalCapture,
}

struct Capture {
    request: FrameReadbackRequestId,
    label: String,
    started: Instant,
    submitted: Option<Value>,
}

#[derive(Default)]
struct GpuSamples {
    seen: BTreeSet<u64>,
    total_ms: Vec<f64>,
    passes: BTreeMap<String, Vec<f64>>,
}

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) * 0.5
    } else {
        values[middle]
    })
}

impl GpuSamples {
    fn collect(&mut self, engine: &Engine) {
        #[cfg(feature = "rdg_bench_support")]
        if let Some(sample) = engine.renderer.latest_rdg_gpu_timings() {
            if self.seen.insert(sample.renderer_frame()) {
                self.total_ms.push(sample.gpu_total_ms());
                for pass in sample.passes() {
                    self.passes
                        .entry(pass.name().into())
                        .or_default()
                        .push(pass.duration_ms());
                }
            }
        }
        #[cfg(not(feature = "rdg_bench_support"))]
        let _ = engine;
    }
    fn snapshot(&self) -> Value {
        json!({"samples":self.total_ms.len(),"renderer_frames":self.seen,
            "median_gpu_total_ms":median(&self.total_ms),
            "passes":self.passes.iter().map(|(name,values)|(name.clone(),json!({"samples":values.len(),"median_ms":median(values)}))).collect::<BTreeMap<_,_>>(),
            "scope":"asynchronous unified-encoder interval; GPU ms is not reciprocal FPS"})
    }
}

struct Experience {
    demo: Showcase,
    stage: Stage,
    stage_started: Instant,
    stage_frames: u64,
    started: Instant,
    phase_started: Instant,
    phase: usize,
    stable_frames: u32,
    frame_count: u64,
    display_dt: f32,
    phase_start_frame: u64,
    reference_camera: Option<[f32; 16]>,
    reference_viewport: Option<(u32, u32)>,
    phase_start_player: Option<Value>,
    phase_start_streams: Option<Value>,
    phase_max_camera_difference: f32,
    phase_camera_pending_frames: u64,
    phase_status_changes: BTreeMap<String, u64>,
    phase_gpu: GpuSamples,
    phases: Vec<Value>,
    capture: Option<Capture>,
    images: Vec<Value>,
    captured: BTreeSet<String>,
    panel_before: Option<Value>,
    panel_last: Option<Value>,
    panel_input_frames: u64,
    panel_held_inputs_seen: bool,
    panel_mouse_delta_seen: bool,
    panel_camera_pending_frames: u64,
    panel_max_feet_drift: f64,
    panel_max_camera_drift: f64,
    panel_jump_seen: bool,
    release_after: Option<Value>,
    unblocked_look_changed: bool,
    unblocked_reset_changed: bool,
    unblocked_tab_fly: bool,
    unblocked_tab_character: bool,
    control_baselines: Vec<Value>,
    resumed_walk_start: Option<Value>,
    resumed_walk_end: Option<Value>,
    jump_start_y: Option<f64>,
    jumped: bool,
    landed: bool,
    maximum_jump_rise: f64,
    frames: Vec<Value>,
    failures: Vec<String>,
    done: bool,
}

fn vec_distance(a: &Value, b: &Value) -> Option<f64> {
    let (a, b) = (a.as_array()?, b.as_array()?);
    if a.len() != b.len() {
        return None;
    }
    let mut squared = 0.0;
    for (a, b) in a.iter().zip(b) {
        squared += (a.as_f64()? - b.as_f64()?).powi(2);
    }
    Some(squared.sqrt())
}

fn matrix_difference(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).into()
    } else {
        "unknown native callback panic".into()
    }
}

impl Experience {
    fn state(&self, engine: &Engine) -> Value {
        self.demo.player.as_ref().unwrap().state(engine)
    }

    fn fail(&mut self, message: impl Into<String>) {
        let message = message.into();
        if !self.failures.contains(&message) {
            self.failures.push(message);
        }
    }

    fn abort(&mut self, engine: &mut Engine, failure: String) {
        self.fail(failure);
        if let Err(failure) = self.finish(engine) {
            eprintln!("Failed to preserve native experience report: {failure}");
        }
        self.done = true;
    }

    fn next(&mut self, stage: Stage) {
        self.stage = stage;
        self.stage_started = Instant::now();
        self.stage_frames = 0;
    }

    fn streams(engine: &Engine) -> Value {
        let hf = engine.renderer.terrain_stats();
        let content = engine.renderer.terrain_content_stats();
        let linear = engine.renderer.terrain_linear_stats();
        json!({"heightfield":{"settled":hf.is_settled,"active_pages":hf.active_pages,"last_error":hf.last_error},
            "content":{"settled":content.is_settled,"draw_instances":content.draw_instances,"last_error":content.last_error},
            "linear":{"settled":linear.is_settled,"drawn_meshes":linear.drawn_meshes,"last_error":linear.last_error}})
    }

    fn healthy_ready(&self) -> bool {
        self.demo.player_active
            && self.demo.player.as_ref().is_some_and(|player| {
                player.ready() && player.camera_ready() && player.status() == "Grounded"
            })
            && self.demo.settled > 120
    }

    fn camera(engine: &Engine) -> Option<[f32; 16]> {
        let scene = engine.scene_manager.active_scene()?;
        scene
            .world_transform(scene.active_camera?)
            .map(|world| Mat4::from(world).to_cols_array())
    }

    fn configure_phase(&mut self, phase: usize) {
        self.phase = phase;
        self.phase_started = Instant::now();
        self.stable_frames = 0;
        self.phase_gpu = GpuSamples::default();
        self.phase_max_camera_difference = 0.0;
        self.phase_camera_pending_frames = 0;
        self.phase_status_changes.clear();
        self.demo.graphics.panel_open = false;
        self.demo.graphics.settings.preset(if phase == 2 {
            Quality::Low
        } else {
            Quality::High
        });
        self.demo.graphics.settings.vsync = false;
        if phase == 1 {
            self.demo.graphics.settings.ssao = false;
            self.demo.graphics.settings.quality = Quality::Custom;
        }
        if phase == 3 {
            self.demo.graphics.settings.aa = Aa::Msaa4;
            self.demo.graphics.settings.quality = Quality::Custom;
        }
        self.next(Stage::Warmup);
    }

    fn begin_phase_measurement(&mut self, engine: &Engine) -> myth::Result<()> {
        let camera = Self::camera(engine)
            .ok_or_else(|| error("active camera missing before measurement"))?;
        if self.reference_camera.is_none() {
            self.reference_camera = Some(camera);
            self.reference_viewport = Some(engine.size());
        }
        self.phase_max_camera_difference =
            matrix_difference(&camera, &self.reference_camera.unwrap());
        self.phase_start_player = Some(self.state(engine));
        self.phase_start_streams = Some(Self::streams(engine));
        self.phase_start_frame = self.frame_count;
        self.demo.graphics.start_measurement();
        self.next(Stage::Measure);
        println!(
            "Native graphics comparison {}: warming up, then 10 eligible wall-clock seconds",
            PHASE_NAMES[self.phase]
        );
        Ok(())
    }

    fn complete_phase(&mut self, engine: &mut Engine) -> myth::Result<()> {
        let player = self.state(engine);
        let result = self.demo.graphics.measurement_result();
        let snapshot = self.demo.graphics.snapshot(engine);
        let settings = &snapshot["settings"];
        let effective = &snapshot["effective"];
        let result_valid = result["frames"].as_u64().is_some_and(|n| n >= 2)
            && result["sampled_wall_seconds"]
                .as_f64()
                .is_some_and(|n| n >= 10.0)
            && result["fps"]
                .as_f64()
                .is_some_and(|n| n.is_finite() && n > 0.0)
            && result["mean_frame_ms"]
                .as_f64()
                .is_some_and(|n| n.is_finite() && n > 0.0);
        let same_player = self.phase_start_player.as_ref().is_some_and(|before| {
            vec_distance(&before["feet"], &player["feet"]).is_some_and(|distance| distance <= 0.005)
        });
        let gpu_supported = gpu_supported(engine);
        let expected_ssao = self.phase != 1 && self.phase != 2;
        // HF extraction deliberately disables SSR/SSGI with hardware MSAA
        // (frame.rs: resolve_scene_feature_variants). This phase keeps
        // High's SSAO, Bloom and shadows but must expose SSR as disabled.
        let expected_ssr = self.phase < 2;
        let gpu_pass_check = !gpu_supported
            || (!self.phase_gpu.total_ms.is_empty()
                && self.phase_gpu.passes.contains_key("SSAO_Raw") == expected_ssao
                && self.phase_gpu.passes.contains_key("TAA_Resolve") == (self.phase < 2)
                && self.phase_gpu.passes.contains_key("SSR_Trace") == expected_ssr
                && self.phase_gpu.passes.contains_key("Bloom_Extract") == (self.phase != 2)
                && self.phase_gpu.passes.contains_key("Shadow_2D_Pass") == (self.phase != 2)
                && self.phase_gpu.passes.contains_key("Cedar_Graphics_UI"));
        let gpu_pass_facts = [
            ("SSAO_Raw", expected_ssao),
            ("TAA_Resolve", self.phase < 2),
            ("SSR_Trace", expected_ssr),
            ("Bloom_Extract", self.phase != 2),
            ("Shadow_2D_Pass", self.phase != 2),
            ("Cedar_Graphics_UI", true),
        ]
        .into_iter()
        .map(|(name, expected)| {
            (
                name,
                json!({"expected":expected,"observed":self.phase_gpu.passes.contains_key(name)}),
            )
        })
        .collect::<BTreeMap<_, _>>();
        let effective_aa = engine
            .scene_manager
            .active_scene()
            .and_then(|scene| scene.main_camera_bundle())
            .is_some_and(|(_, camera)| {
                camera.aa_mode.is_taa() == (self.phase < 2)
                    && camera.aa_mode.is_fxaa() == (self.phase < 3)
                    && camera.msaa_samples() == if self.phase == 3 { 4 } else { 1 }
            });
        let checks = json!({"ten_seconds_of_real_wall_intervals":result_valid,
            "same_viewport":self.reference_viewport==Some(engine.size()),
            "same_camera":self.phase_max_camera_difference<=0.001,
            "same_grounded_character":same_player&&player["mode"]=="Grounded",
            "character_stayed_grounded":self.phase_status_changes.keys().all(|status|status=="Grounded"),
            "camera_never_pending":self.phase_camera_pending_frames==0,
            "anti_aliasing_reached_active_camera":effective_aa,
            "msaa_constraints_visible_and_effective":self.phase!=3||(settings["ssr"]==false&&settings["ssgi"]==false
                &&effective["ssr"]==false&&effective["ssgi"]==false
                &&snapshot["aa_compatibility"]["ssr_ssgi_available"]==false),
            "settings_reached_live_scene":effective["ssao"]==settings["ssao"]&&effective["ssr"]==settings["ssr"]
                && effective["ssgi"]==settings["ssgi"]&&effective["bloom"]==settings["bloom"]
                &&snapshot["renderer"]["vsync"]==false,
            "gpu_passes_match_selected_effects_when_supported":gpu_pass_check,
            "no_explicit_wait_or_readback_during_measurement":self.capture.is_none()});
        let passed = checks
            .as_object()
            .unwrap()
            .values()
            .all(|value| value == true);
        self.phases.push(json!({"name":PHASE_NAMES[self.phase],"checks":checks,"passed":passed,
            "first_engine_frame":self.phase_start_frame,"last_engine_frame":self.frame_count,
            "phase_wall_seconds_including_warmup":self.phase_started.elapsed().as_secs_f64(),
            "measurement":result,"graphics":snapshot,"gpu":self.phase_gpu.snapshot(),"gpu_supported":gpu_supported,
            "gpu_pass_expectations_and_observations":gpu_pass_facts,
            "comparison_note":if self.phase==3 {Some("High parameters with MSAA 4x: SSR and SSGI are explicitly disabled because this renderer does not support them with MSAA. This changes effect quality as well as anti-aliasing; do not interpret its FPS delta as AA cost alone.")} else {None},
            "viewport":engine.size(),"reference_camera_world":self.reference_camera,
            "maximum_camera_component_difference":self.phase_max_camera_difference,
            "camera_pending_frames":self.phase_camera_pending_frames,"player_status_frame_counts":self.phase_status_changes,
            "start_player":self.phase_start_player,"end_player":player,
            "start_streams":self.phase_start_streams,"end_streams":Self::streams(engine)}));
        if !passed {
            self.fail(format!(
                "{} graphics comparison checks failed",
                PHASE_NAMES[self.phase]
            ));
        }
        self.request_capture(engine, format!("graphics-{}", PHASE_NAMES[self.phase]))?;
        self.next(Stage::PhaseCapture);
        Ok(())
    }

    fn request_capture(&mut self, engine: &mut Engine, label: String) -> myth::Result<()> {
        if self.capture.is_some() {
            return Err(error("overlapping screenshot requests"));
        }
        self.demo.graphics.exclude_next_interval();
        self.capture = Some(Capture {
            request: engine.request_frame_readback().map_err(error)?,
            label,
            started: Instant::now(),
            submitted: None,
        });
        Ok(())
    }

    fn poll_capture(&mut self, engine: &mut Engine) -> myth::Result<()> {
        let state = self
            .capture
            .as_ref()
            .filter(|capture| capture.submitted.is_none())
            .map(|_| self.state(engine));
        let Some(capture) = &mut self.capture else {
            return Ok(());
        };
        if capture.submitted.is_none()
            && engine
                .frame_readback_was_submitted(capture.request)
                .map_err(error)?
        {
            capture.submitted = Some(
                json!({"engine_frame":self.frame_count,"stage":format!("{:?}",self.stage),
                "panel_open":self.demo.graphics.panel_open,"player_active":self.demo.player_active,"player":state,
                "graphics":self.demo.graphics.settings,"viewport":engine.size()}),
            );
        }
        // Non-blocking polling only. Extra callback frames complete mapping;
        // no wait_indefinitely, GPU synchronization or artificial display dt.
        if let Some(mut image) = engine
            .try_take_frame_readback(capture.request)
            .map_err(error)?
        {
            if image.pixel_format == FrameReadbackPixelFormat::Bgra8 {
                for pixel in image.pixels.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
            }
            let file = format!("native-experience-{}.png", capture.label);
            let colors: BTreeSet<_> = image
                .pixels
                .chunks_exact(4)
                .step_by(97)
                .map(|pixel| [pixel[0], pixel[1], pixel[2]])
                .collect();
            let valid = image.width > 0
                && image.height > 0
                && image.pixels.len() == image.width as usize * image.height as usize * 4
                && (image.width, image.height) == engine.size()
                && colors.len() > 32;
            image::save_buffer(
                self.demo.options.output.join(&file),
                &image.pixels,
                image.width,
                image.height,
                image::ColorType::Rgba8,
            )
            .map_err(error)?;
            self.images.push(json!({"label":capture.label,"file":file,"size":[image.width,image.height],"valid_pixels_and_dimensions":valid,
                "source":"engine-final-ldr-before-terminal-ui","includes_terminal_ui":false,
                "sampled_distinct_colors":colors.len(),"submitted":capture.submitted}));
            self.captured.insert(capture.label.clone());
            self.capture = None;
            self.demo.graphics.exclude_next_interval();
            if !valid {
                self.fail("screenshot pixels or actual renderer dimensions were invalid");
            }
        } else if capture.started.elapsed() > Duration::from_secs(30) {
            return Err(error("native screenshot readback timed out"));
        }
        Ok(())
    }

    fn observe_full(&mut self, engine: &Engine, state: &Value) {
        if !state["last_error"].is_null() {
            self.fail(format!(
                "character collision error: {}",
                state["last_error"]
            ));
        }
        if !state["model_error"].is_null() {
            self.fail(format!("character asset error: {}", state["model_error"]));
        }
        if state["mode"] == "Stuck" {
            self.fail("character entered Stuck mode");
        }
        if !state["follow_camera"]["last_error"].is_null() {
            self.fail(format!(
                "camera collision error: {}",
                state["follow_camera"]["last_error"]
            ));
        }
        self.frames.push(json!({"engine_frame":self.frame_count,"display_dt":self.display_dt,"stage":format!("{:?}",self.stage),
            "stage_frames":self.stage_frames,"wall_seconds":self.started.elapsed().as_secs_f64(),"player":state,
            "player_active":self.demo.player_active,"panel_open":self.demo.graphics.panel_open,"input_focused":engine.input.is_focused()}));
    }

    fn render_step(&mut self, engine: &mut Engine) -> myth::Result<()> {
        if self.started.elapsed() > Duration::from_secs(1500)
            || self.phase_started.elapsed() > Duration::from_secs(300)
        {
            self.fail(format!(
                "stage {:?}, phase {} exceeded finite validation deadline",
                self.stage, self.phase
            ));
            return self.finish(engine);
        }
        let status = self.demo.player.as_ref().unwrap().status();
        if matches!(status, "Unavailable" | "Collision unavailable" | "Stuck") {
            self.fail(format!("player status became {status}"));
        }
        for failure in [
            engine.renderer.terrain_stats().last_error,
            engine.renderer.terrain_content_stats().last_error,
            engine.renderer.terrain_linear_stats().last_error,
        ]
        .into_iter()
        .flatten()
        {
            self.fail(format!("render stream error: {failure}"));
        }
        if self.stage == Stage::Measure {
            *self.phase_status_changes.entry(status.into()).or_default() += 1;
            if !self.demo.player.as_ref().unwrap().camera_ready() {
                self.phase_camera_pending_frames += 1;
            }
            if let (Some(camera), Some(reference)) = (Self::camera(engine), self.reference_camera) {
                self.phase_max_camera_difference = self
                    .phase_max_camera_difference
                    .max(matrix_difference(&camera, &reference));
            } else {
                self.fail("active camera missing during native comparison");
            }
            if engine.size() != self.reference_viewport.unwrap() {
                self.fail("native viewport changed between comparison phases");
            }
            if self.demo.graphics.measurement_sampling() {
                self.phase_gpu.collect(engine);
            }
            if !self.demo.graphics.measurement_active() {
                self.complete_phase(engine)?;
            }
        } else if self.stage == Stage::Warmup {
            self.stable_frames = if self.healthy_ready() {
                self.stable_frames + 1
            } else {
                0
            };
            if self.stable_frames >= 30 {
                self.begin_phase_measurement(engine)?;
            }
        } else if self.stage != Stage::PhaseCapture {
            let state = self.state(engine);
            self.observe_full(engine, &state);
            match self.stage {
                Stage::PanelApproach
                    if self.stage_started.elapsed() >= Duration::from_millis(750) =>
                {
                    self.next(Stage::PanelSettle)
                }
                Stage::PanelSettle => {
                    self.stable_frames = if self.healthy_ready() {
                        self.stable_frames + 1
                    } else {
                        0
                    };
                    if self.stage_started.elapsed() >= Duration::from_secs(1)
                        && self.stable_frames >= 10
                    {
                        self.panel_before = Some(state);
                        self.demo.graphics.panel_open = true;
                        self.next(Stage::PanelHeld);
                    }
                }
                Stage::PanelHeld | Stage::PanelCapture => {
                    if state["follow_camera"]["pending"] != false {
                        self.panel_camera_pending_frames += 1;
                    }
                    let before = self.panel_before.as_ref().unwrap();
                    self.panel_max_feet_drift = self.panel_max_feet_drift.max(
                        vec_distance(&before["feet"], &state["feet"]).unwrap_or(f64::INFINITY),
                    );
                    self.panel_max_camera_drift = self.panel_max_camera_drift.max(
                        vec_distance(&before["camera_world"], &state["camera_world"])
                            .unwrap_or(f64::INFINITY),
                    );
                    self.panel_jump_seen |= state["jumped"] == true || state["mode"] != "Grounded";
                    if before["input_run_toggled"] != state["input_run_toggled"] {
                        self.fail(
                            "Shift changed selected gait while graphics panel captured input",
                        );
                    }
                    self.panel_last = Some(state);
                    if !self.demo.player_active {
                        self.fail("Tab switched to fly while graphics panel captured input");
                    }
                    if self.stage == Stage::PanelHeld
                        && self.stage_started.elapsed() >= Duration::from_secs(2)
                        && self.stage_frames >= 20
                    {
                        self.request_capture(engine, "settings-panel-scene-only".into())?;
                        self.next(Stage::PanelCapture);
                    }
                }
                Stage::Release if self.stage_started.elapsed() >= Duration::from_secs(2) => {
                    self.release_after = Some(state);
                    self.next(Stage::LookControl);
                }
                Stage::LookControl => {
                    self.unblocked_look_changed =
                        self.release_after.as_ref().is_some_and(|before| {
                            vec_distance(&before["forward"], &state["forward"])
                                .is_some_and(|difference| difference > 0.01)
                        });
                    if self.unblocked_look_changed {
                        self.control_baselines
                            .push(json!({"action":"right_mouse_orbit","player":state}));
                        self.next(Stage::ResetControl);
                    } else if self.stage_started.elapsed() > Duration::from_secs(2) {
                        self.fail("right mouse did not orbit with the panel closed");
                    }
                }
                Stage::ResetControl => {
                    self.control_baselines
                        .push(json!({"action":"R_reset_requested","player":state}));
                    self.next(Stage::ResetSettle);
                }
                Stage::ResetSettle if self.healthy_ready() => {
                    self.unblocked_reset_changed = state["feet"][0]
                        .as_f64()
                        .is_some_and(|x| (x - BRIDGE_X as f64).abs() <= 0.02)
                        && self.release_after.as_ref().is_some_and(|before| {
                            vec_distance(&before["feet"], &state["feet"])
                                .is_some_and(|difference| difference > 0.5)
                        });
                    self.control_baselines
                        .push(json!({"action":"R_reset_grounded","player":state}));
                    self.next(Stage::TabFly);
                }
                Stage::TabFly => {
                    self.unblocked_tab_fly = !self.demo.player_active;
                    self.control_baselines.push(json!({"action":"Tab_to_fly","player_active":self.demo.player_active,"camera":format!("{:?}",self.demo.camera)}));
                    self.next(Stage::TabFlyRelease);
                }
                Stage::TabFlyRelease => self.next(Stage::TabReturn),
                Stage::TabReturn => {
                    self.unblocked_tab_character = self.demo.player_active;
                    self.control_baselines.push(json!({"action":"Tab_to_character","player_active":self.demo.player_active,"camera":format!("{:?}",self.demo.camera)}));
                    self.stable_frames = 0;
                    self.next(Stage::ControlsSettle);
                }
                Stage::ControlsSettle => {
                    self.stable_frames = if self.healthy_ready() {
                        self.stable_frames + 1
                    } else {
                        0
                    };
                    if self.stable_frames >= 10 {
                        self.resumed_walk_start = Some(state);
                        self.next(Stage::ResumeWalk);
                    }
                }
                Stage::ResumeWalk => {
                    let progress = vec_distance(
                        &self.resumed_walk_start.as_ref().unwrap()["feet"],
                        &state["feet"],
                    )
                    .unwrap_or(0.0);
                    if progress > 0.75
                        && state["animation"] == "Walking_A"
                        && state["animation_active"] == true
                    {
                        self.resumed_walk_end = Some(state);
                        self.request_capture(engine, "walking-after-panel".into())?;
                        self.next(Stage::WalkCapture);
                    } else if self.stage_started.elapsed() > Duration::from_secs(10) {
                        self.fail("walking did not resume after panel closed");
                    }
                }
                Stage::Jump | Stage::Landing => {
                    self.jumped |= state["jumped"] == true;
                    self.landed |= self.jumped && state["landed"] == true;
                    if let Some(start) = self.jump_start_y {
                        self.maximum_jump_rise = self
                            .maximum_jump_rise
                            .max(state["feet"][1].as_f64().unwrap_or(start) - start);
                    }
                    if self.jumped
                        && state["mode"] == "Airborne"
                        && self.maximum_jump_rise > 0.3
                        && self.demo.player.as_ref().unwrap().camera_ready()
                        && self.capture.is_none()
                        && !self.captured.contains("airborne-after-panel")
                    {
                        self.request_capture(engine, "airborne-after-panel".into())?;
                    }
                    if self.stage == Stage::Jump {
                        self.next(Stage::Landing);
                    }
                    if self.landed
                        && state["mode"] == "Grounded"
                        && self.capture.is_none()
                        && self.stage_started.elapsed() > Duration::from_secs(1)
                    {
                        self.request_capture(engine, "landed-after-panel".into())?;
                        self.next(Stage::FinalCapture);
                    } else if self.stage_started.elapsed() > Duration::from_secs(15) {
                        self.fail("released jump did not return to Grounded");
                    }
                }
                _ => {}
            }
        }
        self.demo.render_frame(engine);
        self.poll_capture(engine)?;
        if self.capture.is_none() {
            match self.stage {
                Stage::PhaseCapture
                    if self
                        .captured
                        .contains(&format!("graphics-{}", PHASE_NAMES[self.phase])) =>
                {
                    if self.phase < 3 {
                        self.configure_phase(self.phase + 1);
                    } else {
                        self.demo.graphics.settings.preset(Quality::High);
                        self.demo.graphics.settings.vsync = false;
                        self.phase_started = Instant::now();
                        self.stable_frames = 0;
                        self.next(Stage::PanelApproach);
                    }
                }
                Stage::PanelCapture if self.captured.contains("settings-panel-scene-only") => {
                    engine.input.release_all_inputs();
                    engine.input.clear_pointer_motion();
                    self.demo.graphics.panel_open = false;
                    self.next(Stage::Release);
                }
                Stage::WalkCapture if self.captured.contains("walking-after-panel") => {
                    self.jump_start_y = self.state(engine)["feet"][1].as_f64();
                    self.next(Stage::Jump);
                }
                Stage::FinalCapture if self.captured.contains("landed-after-panel") => {
                    return self.finish(engine);
                }
                _ => {}
            }
        }
        self.stage_frames += 1;
        if !self.failures.is_empty() {
            return self.finish(engine);
        }
        Ok(())
    }

    fn finish(&mut self, engine: &mut Engine) -> myth::Result<()> {
        engine.input.release_all_inputs();
        let final_state = self.state(engine);
        let panel_spawn_difference = self
            .panel_before
            .as_ref()
            .and_then(|state| state["feet"][0].as_f64())
            .map(|x| (x - BRIDGE_X as f64).abs())
            .unwrap_or(0.0);
        let release_stable = self
            .panel_before
            .as_ref()
            .zip(self.release_after.as_ref())
            .is_some_and(|(before, after)| {
                vec_distance(&before["feet"], &after["feet"])
                    .is_some_and(|distance| distance <= 0.005)
                    && vec_distance(&before["camera_world"], &after["camera_world"])
                        .is_some_and(|distance| distance <= 0.005)
                    && after["mode"] == "Grounded"
                    && after["jump_buffered"] == false
            });
        let walking_resumed = self
            .resumed_walk_start
            .as_ref()
            .zip(self.resumed_walk_end.as_ref())
            .is_some_and(|(before, after)| {
                vec_distance(&before["feet"], &after["feet"])
                    .is_some_and(|distance| distance > 0.75)
            });
        let panel_image = self.images.iter().any(|image| {
            image["label"] == "settings-panel-scene-only"
                && image["includes_terminal_ui"] == false
                && image["submitted"]["panel_open"] == true
                && image["valid_pixels_and_dimensions"] == true
        });
        let checks = json!({"all_four_graphics_phases_passed":self.phases.len()==4&&self.phases.iter().all(|phase|phase["passed"]==true),
            "four_phase_images":PHASE_NAMES.iter().all(|name|self.captured.contains(&format!("graphics-{name}"))),
            "panel_input_gate_active_during_scene_only_capture":panel_image,
            "panel_test_started_away_from_reset_spawn":panel_spawn_difference>0.5,
            "panel_input_injection_exercised":self.panel_input_frames>=20&&self.panel_held_inputs_seen&&self.panel_mouse_delta_seen,
            "panel_prevented_walking_jump_reset_or_orbit":self.panel_max_feet_drift<=0.005&&self.panel_max_camera_drift<=0.005&&!self.panel_jump_seen,
            "panel_prevented_tab_mode_switch":self.demo.player_active&&self.panel_last.as_ref().is_some_and(|_|self.panel_max_feet_drift<=0.005),
            "panel_kept_verified_camera_coverage":self.panel_camera_pending_frames==0,
            "closing_and_releasing_inputs_did_not_stick":release_stable,
            "unblocked_orbit_reset_and_tab_baselines_work":self.unblocked_look_changed&&self.unblocked_reset_changed
                &&self.unblocked_tab_fly&&self.unblocked_tab_character,
            "walking_resumed_after_panel":walking_resumed,
            "jump_and_landing_resumed_after_panel":self.jumped&&self.landed&&self.maximum_jump_rise>0.35,
            "walking_airborne_and_landed_images":(["walking-after-panel","airborne-after-panel","landed-after-panel"].iter().all(|name|self.captured.contains(*name))),
            "all_images_have_actual_renderer_dimensions":!self.images.is_empty()&&self.images.iter().all(|image|image["valid_pixels_and_dimensions"]==true),
            "final_grounded_ready_camera_valid":final_state["mode"]=="Grounded"&&final_state["ready"]==true&&final_state["pending"]==false
                &&final_state["follow_camera"]["pending"]==false&&final_state["follow_camera"]["validated"]==true,
            "no_runtime_errors_or_stuck":self.failures.is_empty()});
        let passed = checks
            .as_object()
            .unwrap()
            .values()
            .all(|value| value == true);
        let adapter=engine.renderer.wgpu_ctx().and_then(|context|context.adapter_info()).map(|info|json!({"name":info.name,"vendor":info.vendor,"device":info.device,
            "device_type":format!("{:?}",info.device_type),"backend":format!("{:?}",info.backend),"driver":info.driver,"driver_info":info.driver_info}));
        let report = json!({"name":"Cedar Crossing native character experience and graphics comparison","run_id":RUN_ID.get(),"passed":passed,
            "checks":checks,"failures":self.failures,"map":self.demo.options.map,"character":self.demo.options.character,"headless":false,
            "host":"Myth App / actual winit native window; App advances Engine exactly once per frame",
            "input_source":"Engine Input injection; Shift is a single press/release when a stage needs a different selected gait; graphics panel opened programmatically, not OS keyboard/mouse or manual playtesting",
            "measurement_scope":"Stationary native-window wall-clock comparison with VSync off, same camera and viewport; warmup excluded; no GPU waits/readback/sleep in measurement; lightweight status/camera guards and UI remain enabled",
            "gpu_scope":"Independent asynchronous GPU samples during eligible measurement intervals; medians are encoder durations, never reciprocal FPS",
            "screenshot_scope":"Engine final-LDR scene-only pixels, before terminal AfterPostProcess UI. Screenshots are requested only after measurements or in the separate input test; non-blocking readback. The panel scene-only image verifies simulation state, not visible UI pixels.",
            "ui_visual_acceptance":"Requires separate actual native-window OS screenshot and interaction review; this finite driver validates command gating and live GPU UI pass execution, not OS F1/button automation or visible panel pixel acceptance.",
            "native_os_ui_screenshot_included":false,
            "wall_seconds":self.started.elapsed().as_secs_f64(),"adapter":adapter,"actual_renderer_size":engine.size(),"phases":self.phases,
            "panel":{"before":self.panel_before,"last_held":self.panel_last,"after_release":self.release_after,
                "input_frames":self.panel_input_frames,"all_keys_and_right_mouse_seen":self.panel_held_inputs_seen,"mouse_delta_seen":self.panel_mouse_delta_seen,
                "camera_pending_frames":self.panel_camera_pending_frames,
                "maximum_feet_drift_m":self.panel_max_feet_drift,"maximum_camera_matrix_difference":self.panel_max_camera_drift},
            "resumed_walk":{"before":self.resumed_walk_start,"after":self.resumed_walk_end},
            "unblocked_control_baselines":{"right_mouse_orbit_changed":self.unblocked_look_changed,"R_reset_changed":self.unblocked_reset_changed,
                "Tab_entered_fly":self.unblocked_tab_fly,"Tab_returned_to_character":self.unblocked_tab_character,"observations":self.control_baselines},
            "jump":{"jumped":self.jumped,"landed":self.landed,"maximum_rise_m":self.maximum_jump_rise},
            "final_player":final_state,"images":self.images,"input_test_frames":self.frames});
        std::fs::create_dir_all(&self.demo.options.output).map_err(error)?;
        let path = self
            .demo
            .options
            .output
            .join("native-experience-validation.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&report).map_err(error)?).map_err(error)?;
        self.done = true;
        println!("Native experience validation: {}", path.display());
        Ok(())
    }
}

fn gpu_supported(engine: &Engine) -> bool {
    #[cfg(feature = "rdg_bench_support")]
    {
        engine.renderer.rdg_gpu_timings_supported()
    }
    #[cfg(not(feature = "rdg_bench_support"))]
    {
        let _ = engine;
        false
    }
}

impl AppHandler for Experience {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let mut demo = Showcase::create(engine);
        demo.options.capture = false;
        demo.options.headless = false;
        demo.set_player_active(engine, true);
        demo.graphics.attach_window(engine, window);
        demo.graphics.panel_open = false;
        demo.player
            .as_mut()
            .unwrap()
            .reset(
                engine,
                Vec3::new(BRIDGE_X, 18.0, 216.0),
                Vec3::new(BRIDGE_X + 10.0, 18.0, 216.0),
            )
            .expect("bridge-center character reset");
        engine.input.release_all_inputs();
        let now = Instant::now();
        let mut result = Self {
            demo,
            stage: Stage::Warmup,
            stage_started: now,
            stage_frames: 0,
            started: now,
            phase_started: now,
            phase: 0,
            stable_frames: 0,
            frame_count: 0,
            display_dt: 0.0,
            phase_start_frame: 0,
            reference_camera: None,
            reference_viewport: None,
            phase_start_player: None,
            phase_start_streams: None,
            phase_max_camera_difference: 0.0,
            phase_camera_pending_frames: 0,
            phase_status_changes: BTreeMap::new(),
            phase_gpu: GpuSamples::default(),
            phases: Vec::new(),
            capture: None,
            images: Vec::new(),
            captured: BTreeSet::new(),
            panel_before: None,
            panel_last: None,
            panel_input_frames: 0,
            panel_held_inputs_seen: false,
            panel_mouse_delta_seen: false,
            panel_camera_pending_frames: 0,
            panel_max_feet_drift: 0.0,
            panel_max_camera_drift: 0.0,
            panel_jump_seen: false,
            release_after: None,
            unblocked_look_changed: false,
            unblocked_reset_changed: false,
            unblocked_tab_fly: false,
            unblocked_tab_character: false,
            control_baselines: Vec::new(),
            resumed_walk_start: None,
            resumed_walk_end: None,
            jump_start_y: None,
            jumped: false,
            landed: false,
            maximum_jump_rise: 0.0,
            frames: Vec::new(),
            failures: Vec::new(),
            done: false,
        };
        result.configure_phase(0);
        result
    }

    fn on_event(&mut self, _: &mut Engine, window: &dyn Window, event: &dyn std::any::Any) -> bool {
        self.demo.graphics.on_event(window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        if self.done {
            return;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.display_dt = frame.dt;
            self.frame_count = frame.frame_count;
            if !matches!(self.stage, Stage::PanelHeld | Stage::PanelCapture) {
                engine.input.release_all_inputs();
            }
            if matches!(
                self.stage,
                Stage::PanelApproach | Stage::ResumeWalk | Stage::WalkCapture
            ) {
                // These stages require walking. Match the actual persistent
                // selection with one Shift edge, then release it next frame;
                // never write the Player mode or pulse Shift every frame.
                if engine.input.is_focused() && self.demo.player.as_ref().unwrap().run_selected() {
                    engine
                        .input
                        .inject_key(Key::ShiftLeft, ButtonState::Pressed);
                }
                engine.input.inject_key(Key::W, ButtonState::Pressed);
            }
            if matches!(self.stage, Stage::PanelHeld | Stage::PanelCapture) {
                for key in [Key::W, Key::Space, Key::R, Key::Tab, Key::ShiftLeft] {
                    engine.input.inject_key(key, ButtonState::Pressed);
                }
                engine
                    .input
                    .inject_mouse_button(MouseButton::Right, ButtonState::Pressed);
                engine.input.inject_mouse_position(
                    420.0 + self.panel_input_frames as f32 * 3.0,
                    350.0 + self.panel_input_frames as f32,
                );
                self.panel_input_frames += 1;
                self.panel_held_inputs_seen |=
                    [Key::W, Key::Space, Key::R, Key::Tab, Key::ShiftLeft]
                        .iter()
                        .all(|key| engine.input.get_key(*key))
                        && engine.input.get_mouse_button(MouseButton::Right);
                self.panel_mouse_delta_seen |= engine.input.mouse_delta().length_squared() > 1.0;
            }
            if self.stage == Stage::Jump {
                engine.input.inject_key(Key::Space, ButtonState::Pressed);
            }
            if self.stage == Stage::LookControl {
                let position = engine.input.mouse_position();
                engine
                    .input
                    .inject_mouse_button(MouseButton::Right, ButtonState::Pressed);
                engine
                    .input
                    .inject_mouse_position(position.x + 100.0, position.y + 20.0);
            }
            if self.stage == Stage::ResetControl {
                engine.input.inject_key(Key::R, ButtonState::Pressed);
            }
            if matches!(self.stage, Stage::TabFly | Stage::TabReturn) {
                engine.input.inject_key(Key::Tab, ButtonState::Pressed);
            }
            self.demo.graphics.update_ui(window);
            self.demo.update(engine, frame.dt);
            let eligible = self.stage == Stage::Measure
                && self.capture.is_none()
                && self.healthy_ready()
                && window
                    .as_any()
                    .downcast_ref::<winit::window::Window>()
                    .is_some_and(|window| {
                        window.is_visible().unwrap_or(true)
                            && !window.is_minimized().unwrap_or(false)
                    });
            self.demo.graphics.observe_native_frame(engine, eligible);
            // The title stays fixed throughout all frames, including mode guards.
        }));
        if let Err(payload) = result {
            self.abort(
                engine,
                format!("native update panic: {}", panic_message(payload)),
            );
        }
    }

    fn render(&mut self, engine: &mut Engine, _: &dyn Window) {
        if !self.done {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.render_step(engine)
            })) {
                Ok(Ok(())) => {}
                Ok(Err(failure)) => self.abort(engine, failure.to_string()),
                Err(payload) => self.abort(
                    engine,
                    format!("native render panic: {}", panic_message(payload)),
                ),
            }
        }
    }

    fn should_exit(&self) -> bool {
        self.done
    }
}

pub fn run() -> myth::Result<()> {
    let options = super::options();
    if options.map.is_none() || !options.play || options.headless || options.export_map.is_some() {
        return Err(error(
            "--experience-native-capture requires native --map and play mode, without --headless or --export-map",
        ));
    }
    let run_id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(error)?
        .as_nanos()
        .to_string();
    RUN_ID
        .set(run_id.clone())
        .map_err(|_| error("native experience validation already ran in this process"))?;
    std::fs::create_dir_all(&options.output).map_err(error)?;
    App::new()
        .with_title("Cedar Crossing | Native experience validation | F1 Graphics")
        .with_inner_size(1600, 900)
        .run::<Experience>()?;
    let path = options.output.join("native-experience-validation.json");
    let report: Value =
        serde_json::from_slice(&std::fs::read(&path).map_err(error)?).map_err(error)?;
    if report["run_id"].as_str() != Some(run_id.as_str()) {
        return Err(error(
            "native window closed before the current run wrote a report",
        ));
    }
    if report["passed"] != true {
        return Err(error(format!(
            "native experience checks failed; see {}",
            path.display()
        )));
    }
    Ok(())
}
