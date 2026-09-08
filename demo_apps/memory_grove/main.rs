//! Memory Grove — solid roots, an oriented Gaussian crown, and native light.
//! Keys: A awaken, L move light, P points, Space pause, 1–4 shadows, R reset.
#[path = "../../examples/support/memory_grove.rs"]
mod grove;

use grove::{GroveRig, ShadowMode};
use myth::prelude::*;
use myth::resources::Key;
use myth_dev_utils::FpsCounter;
use std::cell::RefCell;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "
export function is_mobile_device() { return /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent); }
export function prefers_reduced_motion() { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; }
export function publish_grove_state(paused, points, moving, shadows, mobile) {
  window.dispatchEvent(new CustomEvent('myth-grove-state', { detail: { paused, points, moving, shadows, mobile } }));
}
export function publish_grove_error(message) {
  window.dispatchEvent(new CustomEvent('myth-grove-error', { detail: { message } }));
}
")]
extern "C" {
    fn is_mobile_device() -> bool;
    fn prefers_reduced_motion() -> bool;
    fn publish_grove_state(paused: bool, points: bool, moving: bool, shadows: u32, mobile: bool);
    fn publish_grove_error(message: &str);
}
#[cfg(not(target_arch = "wasm32"))]
fn is_mobile_device() -> bool {
    false
}
#[cfg(not(target_arch = "wasm32"))]
fn prefers_reduced_motion() -> bool {
    false
}

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

#[derive(Clone, Copy)]
enum Command {
    Awaken,
    MoveLight,
    Points(bool),
    Pause(bool),
    Shadows(ShadowMode),
    Reset,
    #[allow(dead_code, reason = "Browser media preference changes after startup")]
    Reduced(bool),
}
thread_local! {
    static COMMANDS: RefCell<Vec<Command>> = const { RefCell::new(Vec::new()) };
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn awaken() {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Awaken));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn move_light() {
    COMMANDS.with(|q| q.borrow_mut().push(Command::MoveLight));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn set_points(enabled: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Points(enabled)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn set_motion_paused(paused: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Pause(paused)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn set_shadow_mode(index: u32) {
    COMMANDS.with(|q| {
        q.borrow_mut()
            .push(Command::Shadows(ShadowMode::from_index(index)))
    });
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn reset_view() {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Reset));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn set_reduced_motion(reduced: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Reduced(reduced)));
}

#[derive(PartialEq, Eq)]
enum LoadingState {
    Pending,
    Ready,
    Failed,
}
#[allow(
    clippy::struct_excessive_bools,
    reason = "Independent presentation, playback, light and accessibility controls"
)]
struct GroveApp {
    rig: GroveRig,
    controls: OrbitControls,
    fps: FpsCounter,
    model: PrefabHandle,
    environment: TextureHandle,
    root: Option<NodeHandle>,
    loading_state: LoadingState,
    loading_seconds: f32,
    reveal: f32,
    light_time: f32,
    moving: bool,
    points: bool,
    paused: bool,
    reduced: bool,
    shadows: ShadowMode,
}
fn orbit_controls() -> OrbitControls {
    let mut controls = OrbitControls::new(grove::CAMERA_POSITION, grove::CAMERA_TARGET);
    controls.min_distance = 8.0;
    controls.max_distance = 23.0;
    controls.min_polar_angle = 0.15;
    controls.max_polar_angle = 1.53;
    controls.min_azimuth_angle = -1.3;
    controls.max_azimuth_angle = 1.3;
    controls.enable_pan = false;
    controls.rotate_speed = 0.10;
    controls
}
impl GroveApp {
    #[cfg_attr(
        not(target_arch = "wasm32"),
        allow(
            clippy::unused_self,
            reason = "State is published only through the browser bridge"
        )
    )]
    fn publish(&self) {
        #[cfg(target_arch = "wasm32")]
        publish_grove_state(
            self.paused,
            self.points,
            self.moving,
            self.shadows.index(),
            is_mobile_device(),
        );
    }
    fn command(&mut self, scene: &mut Scene, command: Command) {
        match command {
            Command::Awaken => {
                self.points = false;
                self.reveal = if self.reduced {
                    grove::REVEAL_SECONDS
                } else {
                    0.0
                };
                self.paused = self.reduced;
            }
            Command::MoveLight => {
                if self.reduced {
                    self.light_time = if self.light_time == 0.0 { 1.0 } else { 0.0 };
                    self.shadows = ShadowMode::Natural;
                    self.rig.apply_shadows(scene, self.shadows);
                    self.rig.set_light(scene, self.light_time);
                    self.moving = false;
                    self.paused = true;
                } else {
                    self.moving = !self.moving;
                    self.light_time = 0.0;
                    if self.moving {
                        self.shadows = ShadowMode::Natural;
                        self.rig.apply_shadows(scene, self.shadows);
                        self.paused = false;
                    }
                }
            }
            Command::Points(points) => {
                self.points = points;
                self.reveal = grove::REVEAL_SECONDS;
            }
            Command::Pause(paused) => self.paused = paused,
            Command::Shadows(mode) => {
                self.shadows = mode;
                self.moving = false;
                self.light_time = 0.0;
                self.reveal = grove::REVEAL_SECONDS;
                self.points = false;
                self.rig.apply_shadows(scene, mode);
            }
            Command::Reset => {
                self.controls = orbit_controls();
                scene
                    .edit_node(self.rig.camera)
                    .set_position_vec(grove::CAMERA_POSITION)
                    .look_at(grove::CAMERA_TARGET);
                self.points = false;
                self.reveal = grove::REVEAL_SECONDS;
                self.light_time = 0.0;
                self.moving = false;
                self.shadows = ShadowMode::Natural;
                self.rig.apply_shadows(scene, self.shadows);
            }
            Command::Reduced(reduced) => {
                self.reduced = reduced;
                self.paused = reduced;
                if reduced {
                    self.reveal = grove::REVEAL_SECONDS;
                    self.moving = false;
                    self.rig.set_light(scene, 0.0);
                }
            }
        }
        self.rig
            .present(scene, self.reveal / grove::REVEAL_SECONDS, self.points);
        self.publish();
    }
    fn fail(&mut self, message: &str) {
        self.loading_state = LoadingState::Failed;
        log::error!("{message}");
        #[cfg(target_arch = "wasm32")]
        publish_grove_error(message);
    }
}
impl AppHandler for GroveApp {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let mobile = is_mobile_device();
        let reduced = prefers_reduced_motion();
        let canopy = grove::load_canopy(grove::CANOPY_BYTES, mobile)
            .expect("validated original leaf surfaces");
        log::info!(
            "Memory Grove: {} oriented native-lit Gaussian surfels; source={}",
            canopy.num_points(),
            grove::SURFELS_FILE
        );
        let canopy = engine.assets.gaussian_assets.add(canopy);
        let environment = engine
            .assets
            .load_hdr_texture(format!("{ASSET_PATH}{}", grove::ENV_FILE));
        let model = engine
            .assets
            .load_gltf(format!("{ASSET_PATH}{}", grove::MODEL_FILE));
        let scene = engine.scene_manager.create_active();
        let rig = GroveRig::new(scene, environment, canopy, 1280.0 / 720.0, mobile, false);
        rig.present(scene, if reduced { 1.0 } else { 0.0 }, false);
        Self {
            rig,
            controls: orbit_controls(),
            fps: FpsCounter::new(),
            model,
            environment,
            root: None,
            loading_state: LoadingState::Pending,
            loading_seconds: 0.0,
            reveal: if reduced { grove::REVEAL_SECONDS } else { 0.0 },
            light_time: 0.0,
            moving: false,
            points: false,
            paused: reduced,
            reduced,
            shadows: ShadowMode::Natural,
        }
    }
    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        if self.loading_state == LoadingState::Pending {
            self.loading_seconds += frame.dt;
            if self.root.is_none() {
                if let Some(prefab) = engine.assets.prefabs.get(self.model) {
                    let root = scene.instantiate(&prefab);
                    scene.update_subtree(root);
                    self.root = Some(root);
                    self.rig.apply_shadows(scene, self.shadows);
                } else if let Some(error) = engine.assets.prefabs.get_error(self.model) {
                    self.fail(&format!("Unable to load the Memory Grove tree: {error}"));
                }
            }
            if let Some(error) = engine.assets.textures.get_error(self.environment) {
                self.fail(&format!("Unable to load the Memory Grove studio: {error}"));
            }
            if self.root.is_some()
                && engine.assets.textures.is_loaded(self.environment)
                && self.loading_state == LoadingState::Pending
            {
                self.loading_state = LoadingState::Ready;
                self.publish();
                #[cfg(target_arch = "wasm32")]
                hide_loading_overlay();
            } else if self.loading_seconds > 90.0 && self.loading_state == LoadingState::Pending {
                self.fail("The tree did not finish loading. Please refresh to try again.");
            }
        }
        COMMANDS.with(|q| {
            for command in q.borrow_mut().drain(..) {
                self.command(scene, command);
            }
        });
        for (key, command) in [
            (Key::A, Command::Awaken),
            (Key::L, Command::MoveLight),
            (Key::P, Command::Points(!self.points)),
            (Key::Space, Command::Pause(!self.paused)),
            (Key::R, Command::Reset),
        ] {
            if engine.input.get_key_down(key) {
                self.command(scene, command);
            }
        }
        for (key, index) in [
            (Key::Key1, 0),
            (Key::Key2, 1),
            (Key::Key3, 2),
            (Key::Key4, 3),
        ] {
            if engine.input.get_key_down(key) {
                self.command(scene, Command::Shadows(ShadowMode::from_index(index)));
            }
        }
        if self.loading_state == LoadingState::Ready && !self.paused {
            self.reveal = (self.reveal + frame.dt).min(grove::REVEAL_SECONDS);
            if self.moving {
                self.light_time += frame.dt;
                let phase = (self.light_time / grove::LOOP_SECONDS * std::f32::consts::TAU).sin();
                self.rig.set_light(scene, phase);
            }
        }
        self.rig
            .present(scene, self.reveal / grove::REVEAL_SECONDS, self.points);
        let fov = if let Some(camera) = scene.cameras.get_mut(self.rig.camera) {
            let fov = grove::camera_fov(camera.aspect());
            if (camera.fov().to_degrees() - fov).abs() > 0.01 {
                camera.set_fov_degrees(fov);
            }
            fov
        } else {
            grove::CAMERA_FOV
        };
        if let Some(node) = scene.node_mut(self.rig.camera) {
            self.controls.update(
                &mut node.transform,
                &engine.input,
                fov.to_radians(),
                frame.dt,
            );
        }
        if let Some(fps) = self.fps.update() {
            window.set_title(&format!("Memory Grove | {fps:.0} FPS"));
        }
    }
}
#[cfg(target_arch = "wasm32")]
fn hide_loading_overlay() {
    if let Some(doc) = web_sys::window().and_then(|win| win.document())
        && let Some(element) = doc.get_element_by_id("loading-overlay")
    {
        let _ = element.class_list().add_1("fade-out");
    }
}
#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Memory Grove — Myth Engine")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            ..Default::default()
        })
        .run::<GroveApp>()
}
