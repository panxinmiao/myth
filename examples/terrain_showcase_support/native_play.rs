//! Finite native-window character capture through Myth's injected input.
//! The App owns simulation updates and display timing; this is not OS input.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use myth::{
    prelude::*,
    render::core::{FrameReadbackPixelFormat, FrameReadbackRequestId},
    resources::{ButtonState, Key},
};
use serde_json::{Value, json};

use super::Showcase;

static RUN_ID: OnceLock<String> = OnceLock::new();

fn error(message: impl std::fmt::Display) -> myth::Error {
    myth::Error::General(format!("native character capture: {message}"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Warmup,
    Walking,
    Running,
    Jump,
    Landing,
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Walking => "walking",
            Self::Running => "running",
            Self::Jump => "jump",
            Self::Landing => "landing",
        }
    }
}

struct Capture {
    request: FrameReadbackRequestId,
    label: &'static str,
    started: Instant,
    submitted: Option<Value>,
}

struct NativeCapture {
    demo: Showcase,
    stage: Stage,
    stage_frame: usize,
    stable_frames: usize,
    frame_dt: f32,
    engine_frame: u64,
    frames: Vec<Value>,
    images: Vec<Value>,
    captured: BTreeSet<&'static str>,
    capture: Option<Capture>,
    animation_hashes: BTreeMap<String, BTreeSet<String>>,
    walking_active: bool,
    running_active: bool,
    jumped: bool,
    landed: bool,
    jump_start_y: Option<f64>,
    failures: Vec<String>,
    started: Instant,
    done: bool,
    last_title: String,
    focus_lost_this_frame: bool,
}

impl NativeCapture {
    fn player_state(&self, engine: &Engine) -> Value {
        self.demo.player.as_ref().unwrap().state(engine)
    }

    fn fail(&mut self, message: impl Into<String>) {
        let message = message.into();
        if !self.failures.contains(&message) {
            self.failures.push(message);
        }
    }

    fn next(&mut self, stage: Stage) {
        self.stage = stage;
        self.stage_frame = 0;
    }

    fn observe(&mut self, state: &Value) {
        if !state["last_error"].is_null() {
            self.fail(format!("collision error: {}", state["last_error"]));
        }
        if !state["model_error"].is_null() {
            self.fail(format!("model error: {}", state["model_error"]));
        }
        if state["mode"] == "Stuck" {
            self.fail("controller entered Stuck mode");
        }
        self.walking_active |=
            state["animation"] == "Walking_A" && state["animation_active"] == true;
        self.running_active |=
            state["animation"] == "Running_A" && state["animation_active"] == true;
        if state["jumped"] == true {
            self.jumped = true;
            self.jump_start_y = state["feet"][1].as_f64();
        }
        self.landed |= self.jumped && state["landed"] == true;
        if let (Some(animation), Some(hash)) = (
            state["animation"].as_str(),
            state["bone_pose_hash"].as_str(),
        ) {
            self.animation_hashes
                .entry(animation.into())
                .or_default()
                .insert(hash.into());
        }
    }

    fn image_label(&self, state: &Value) -> Option<&'static str> {
        if self.capture.is_some() {
            return None;
        }
        if self.stage == Stage::Warmup
            && self.stable_frames >= 30
            && !self.captured.contains("idle")
        {
            return Some("idle");
        }
        if self.stage == Stage::Walking
            && self.stage_frame >= 15
            && state["animation"] == "Walking_A"
            && state["animation_active"] == true
            && !self.captured.contains("walking")
        {
            return Some("walking");
        }
        if self.stage == Stage::Running
            && self.stage_frame >= 15
            && state["animation"] == "Running_A"
            && state["animation_active"] == true
            && !self.captured.contains("running")
        {
            return Some("running");
        }
        let visibly_rising = self.jump_start_y.is_some_and(|start| {
            state["feet"][1]
                .as_f64()
                .is_some_and(|height| height > start + 0.35)
        });
        if self.jumped
            && visibly_rising
            && state["mode"] == "Airborne"
            && !self.captured.contains("airborne")
        {
            return Some("airborne");
        }
        if self.landed && state["mode"] == "Grounded" && !self.captured.contains("landed") {
            return Some("landed");
        }
        None
    }

    fn poll_capture(&mut self, engine: &mut Engine, state: &Value) -> myth::Result<()> {
        let Some(capture) = &mut self.capture else {
            return Ok(());
        };
        if engine
            .frame_readback_was_submitted(capture.request)
            .map_err(error)?
        {
            if capture.submitted.is_none() {
                capture.submitted = Some(json!({
                    "frame": self.frames.len(),
                    "engine_frame": self.engine_frame,
                    "stage": self.stage.name(),
                    "player": state,
                }));
            }
            // One bounded capture request per screenshot. No artificial frame
            // step or second Engine::update is used to complete GPU mapping.
            engine
                .renderer
                .device()
                .ok_or_else(|| error("native renderer has no device"))?
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(error)?;
            engine.poll_device();
        }
        if let Some(mut image) = engine
            .try_take_frame_readback(capture.request)
            .map_err(error)?
        {
            if image.pixel_format == FrameReadbackPixelFormat::Bgra8 {
                for pixel in image.pixels.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
            }
            let file = format!("native-player-{}.png", capture.label);
            image::save_buffer(
                self.demo.options.output.join(&file),
                &image.pixels,
                image.width,
                image.height,
                image::ColorType::Rgba8,
            )
            .map_err(error)?;
            self.images.push(json!({
                "label": capture.label,
                "file": file,
                "size": [image.width, image.height],
                "submitted": capture.submitted,
            }));
            self.captured.insert(capture.label);
            self.capture = None;
        } else if capture.started.elapsed() > Duration::from_secs(10) {
            return Err(error("native frame readback timed out"));
        }
        Ok(())
    }

    fn render_step(&mut self, engine: &mut Engine) -> myth::Result<()> {
        if self.started.elapsed() > Duration::from_secs(300) {
            self.fail("native character run exceeded 300 seconds");
            return self.finish(engine);
        }
        // The App already called Engine::update after the update callback, so
        // this samples evaluated skeleton TRS and the real simulation pose.
        let state = self.player_state(engine);
        let focused = engine.input.is_focused();
        let uninterrupted_focus = focused && !self.focus_lost_this_frame;
        if !uninterrupted_focus && self.stage != Stage::Warmup {
            self.fail(
                "native capture lost window focus during movement; rerun with the window focused",
            );
        }
        let terrain_before = engine.renderer.terrain_stats();
        let content_before = engine.renderer.terrain_content_stats();
        let linear_before = engine.renderer.terrain_linear_stats();
        if self.stage == Stage::Warmup {
            let stable = uninterrupted_focus
                && self.demo.player.as_ref().unwrap().ready()
                && state["pending"] == false
                && state["mode"] == "Grounded"
                && terrain_before.is_settled
                && content_before.is_settled
                && linear_before.is_settled;
            self.stable_frames = if stable { self.stable_frames + 1 } else { 0 };
        }
        if let Some(label) = self.image_label(&state).filter(|_| uninterrupted_focus) {
            self.capture = Some(Capture {
                request: engine.request_frame_readback().map_err(error)?,
                label,
                started: Instant::now(),
                submitted: None,
            });
        }
        self.demo.render_frame(engine);
        // render_frame applies the bounded model-only contact correction.
        // Store the pose that was actually rendered, including that wrapper
        // offset, rather than the pre-correction world joints from above.
        let state = self.player_state(engine);
        self.observe(&state);
        self.poll_capture(engine, &state)?;
        let terrain = engine.renderer.terrain_stats();
        let content = engine.renderer.terrain_content_stats();
        let linear = engine.renderer.terrain_linear_stats();
        for failure in [&terrain.last_error, &content.last_error, &linear.last_error]
            .into_iter()
            .flatten()
        {
            self.fail(format!("render stream error: {failure}"));
        }
        self.frames.push(json!({
            "frame": self.frames.len(),
            "engine_frame": self.engine_frame,
            "stage": self.stage.name(),
            "stage_frame": self.stage_frame,
            "display_dt": self.frame_dt,
            "wall_seconds": self.started.elapsed().as_secs_f64(),
            "input_focused": engine.input.is_focused(),
            "input_focus_lost_this_frame": self.focus_lost_this_frame,
            "player": state,
            "render": {
                "terrain": {"active_pages": terrain.active_pages, "settled": terrain.is_settled, "last_error": terrain.last_error},
                "content": {"draw_instances": content.draw_instances, "trees": content.tree_instances, "rocks": content.rock_instances, "grass": content.grass_instances, "settled": content.is_settled, "last_error": content.last_error},
                "linear": {"drawn_meshes": linear.drawn_meshes, "settled": linear.is_settled, "last_error": linear.last_error},
            },
        }));
        if !self.failures.is_empty() {
            return self.finish(engine);
        }
        // Do not consume a finite route while the ordinary input mapper is
        // ignoring an unfocused window. Initial focus acquisition can take
        // several seconds when the process is launched in the background.
        if !uninterrupted_focus {
            return Ok(());
        }
        self.stage_frame += 1;
        match self.stage {
            Stage::Warmup if self.stable_frames >= 30 && self.captured.contains("idle") => {
                self.next(Stage::Walking);
            }
            Stage::Walking if self.stage_frame >= 90 => self.next(Stage::Running),
            Stage::Running if self.stage_frame >= 90 => self.next(Stage::Jump),
            Stage::Jump if self.stage_frame >= 1 => self.next(Stage::Landing),
            Stage::Landing if self.stage_frame >= 180 && self.capture.is_none() => {
                return self.finish(engine);
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(&mut self, engine: &mut Engine) -> myth::Result<()> {
        engine.input.release_all_inputs();
        let final_state = self.player_state(engine);
        let hashes_changed = |name| {
            self.animation_hashes
                .get(name)
                .is_some_and(|hashes| hashes.len() > 1)
        };
        let checks = json!({
            "walking_animation_active": self.walking_active,
            "running_animation_active": self.running_active,
            "walking_joint_pose_changed": hashes_changed("Walking_A"),
            "running_joint_pose_changed": hashes_changed("Running_A"),
            "jumped": self.jumped,
            "landed": self.landed,
            "final_grounded": final_state["mode"] == "Grounded",
            "final_ready": final_state["ready"] == true && final_state["pending"] == false,
            "all_five_images": (["idle", "walking", "running", "airborne", "landed"].iter().all(|label| self.captured.contains(label))),
            "image_states_match_labels": self.images.iter().all(|image| {
                let state = &image["submitted"]["player"];
                match image["label"].as_str() {
                    Some("idle") => state["mode"] == "Grounded" && state["animation"] == "Idle",
                    Some("walking") => state["animation"] == "Walking_A" && state["animation_active"] == true,
                    Some("running") => state["animation"] == "Running_A" && state["animation_active"] == true,
                    Some("airborne") => state["mode"] == "Airborne",
                    Some("landed") => state["mode"] == "Grounded",
                    _ => false,
                }
            }),
            "no_runtime_errors_or_stuck": self.failures.is_empty(),
        });
        let passed = checks
            .as_object()
            .unwrap()
            .values()
            .all(|check| check == true);
        let counts: BTreeMap<_, _> = self
            .animation_hashes
            .iter()
            .map(|(name, hashes)| (name.clone(), hashes.len()))
            .collect();
        let report = json!({
            "name": "Cedar Crossing native character capture",
            "run_id": RUN_ID.get(),
            "map": self.demo.options.map,
            "headless": false,
            "host": "Myth App / winit native window",
            "input_source": "Engine Input::inject_key; no OS keyboard or mouse automation",
            "timing": "App FrameState.dt; 90 walking, 90 running, one Space press, then 180 released display frames; one Shift press/release only when the selected stage gait differs; not fixed-step display timing",
            "scope": "Native window, real showcase character input/update/render and raw engine screenshots; not manual playtesting or a performance benchmark",
            "warmup_stable_frames": self.stable_frames,
            "wall_seconds": self.started.elapsed().as_secs_f64(),
            "checks": checks,
            "failures": self.failures,
            "joint_pose_hash_counts": counts,
            "final_player": final_state,
            "images": self.images,
            "frames": self.frames,
            "passed": passed,
        });
        let path = self.demo.options.output.join("native-play-validation.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&report).map_err(error)?).map_err(error)?;
        println!("Native character capture: {}", path.display());
        self.done = true;
        Ok(())
    }
}

impl AppHandler for NativeCapture {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        let mut demo = Showcase::create(engine);
        demo.options.capture = false;
        demo.options.headless = false;
        demo.player_active = true;
        engine.input.release_all_inputs();
        Self {
            demo,
            stage: Stage::Warmup,
            stage_frame: 0,
            stable_frames: 0,
            frame_dt: 0.,
            engine_frame: 0,
            frames: Vec::new(),
            images: Vec::new(),
            captured: BTreeSet::new(),
            capture: None,
            animation_hashes: BTreeMap::new(),
            walking_active: false,
            running_active: false,
            jumped: false,
            landed: false,
            jump_start_y: None,
            failures: Vec::new(),
            started: Instant::now(),
            done: false,
            last_title: String::new(),
            focus_lost_this_frame: false,
        }
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        if self.done {
            return;
        }
        self.frame_dt = frame.dt;
        self.engine_frame = frame.frame_count;
        // Engine::update clears transient input before render_step runs. Keep
        // a loss-and-regain boundary even when the window is focused again.
        self.focus_lost_this_frame = engine.input.focus_lost_this_frame();
        // Keep this finite capture independent of any incidental user input.
        // The resulting commands still pass through the real Input mapping.
        engine.input.release_all_inputs();
        if engine.input.is_focused() && matches!(self.stage, Stage::Walking | Stage::Running) {
            engine.input.inject_key(Key::W, ButtonState::Pressed);
        }
        let desired_run = match self.stage {
            Stage::Walking => Some(false),
            Stage::Running => Some(true),
            _ => None,
        };
        // Shift selects a persistent gait. Do not press it on every running
        // frame: the next frame's normal release ends this single edge while
        // the actual Player selection remains in effect.
        if engine.input.is_focused()
            && desired_run
                .is_some_and(|desired| self.demo.player.as_ref().unwrap().run_selected() != desired)
        {
            engine
                .input
                .inject_key(Key::ShiftLeft, ButtonState::Pressed);
        }
        if engine.input.is_focused() && self.stage == Stage::Jump {
            engine.input.inject_key(Key::Space, ButtonState::Pressed);
        }
        self.demo.update(engine, frame.dt);
        let title = format!(
            "Cedar Crossing | Native character capture | {}{}",
            self.stage.name(),
            if engine.input.is_focused() {
                ""
            } else {
                " | waiting for focus"
            }
        );
        if title != self.last_title {
            window.set_title(&title);
            self.last_title = title;
        }
    }

    fn render(&mut self, engine: &mut Engine, _: &dyn Window) {
        if !self.done
            && let Err(failure) = self.render_step(engine)
        {
            self.fail(failure.to_string());
            if let Err(failure) = self.finish(engine) {
                eprintln!("Failed to save native character report: {failure}");
            }
            self.done = true;
        }
    }

    fn should_exit(&self) -> bool {
        self.done
    }
}

pub fn run() -> myth::Result<()> {
    let options = super::options();
    if options.map.is_none() || !options.play || options.export_map.is_some() {
        return Err(error(
            "native character capture requires --map and play mode",
        ));
    }
    let run_id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(error)?
        .as_nanos()
        .to_string();
    RUN_ID
        .set(run_id.clone())
        .map_err(|_| error("native character capture already ran in this process"))?;
    App::new()
        .with_title("Cedar Crossing | Native character capture")
        .with_inner_size(1600, 900)
        .run::<NativeCapture>()?;
    let path = options.output.join("native-play-validation.json");
    let report: Value =
        serde_json::from_slice(&std::fs::read(&path).map_err(error)?).map_err(error)?;
    if report["run_id"].as_str() != Some(run_id.as_str()) {
        return Err(error("window closed before this run wrote its report"));
    }
    if report["passed"] != true {
        return Err(error(format!(
            "native character checks failed; see {}",
            path.display()
        )));
    }
    Ok(())
}
