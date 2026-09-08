//! Myth Orrery — an original, animated Blender artifact rendered by Myth.
//!
//! Native: cargo run -p myth_orrery --release
//! Web: cargo xtask build-app myth_orrery
//! Controls: drag / scroll to orbit, Space to pause, R to reset, 1–3 for lighting.

#[path = "../../examples/support/myth_orrery.rs"]
mod myth_orrery;

use myth::prelude::*;
use myth::resources::Key;
use myth_dev_utils::FpsCounter;
use myth_orrery::{CAMERA_POSITION, CAMERA_TARGET, OrreryRig, VisualPreset};
use std::cell::RefCell;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "
export function is_mobile_device() { return /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent); }
export function publish_showcase_state(paused, preset) {
    window.dispatchEvent(new CustomEvent('myth-showcase-state', { detail: { paused, preset } }));
}
export function publish_showcase_error(message) {
    window.dispatchEvent(new CustomEvent('myth-showcase-error', { detail: { message } }));
}
")]
extern "C" {
    fn is_mobile_device() -> bool;
    fn publish_showcase_state(paused: bool, preset: u32);
    fn publish_showcase_error(message: &str);
}

#[cfg(not(target_arch = "wasm32"))]
fn is_mobile_device() -> bool {
    false
}

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

#[derive(Clone, Copy)]
enum Command {
    Preset(VisualPreset),
    Pause(bool),
    Toggle,
    Reset,
}
thread_local! {
    static COMMANDS: RefCell<Vec<Command>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_preset(index: u32) {
    COMMANDS.with(|q| {
        q.borrow_mut()
            .push(Command::Preset(VisualPreset::from_index(index)));
    });
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn set_motion_paused(paused: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Pause(paused)));
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn toggle_animation() {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Toggle));
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn reset_view() {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Reset));
}

struct ShowcaseApp {
    rig: OrreryRig,
    controls: OrbitControls,
    fps: FpsCounter,
    preset: VisualPreset,
    paused: bool,
    model: PrefabHandle,
    environment: TextureHandle,
    root: Option<NodeHandle>,
    initial_ready: bool,
    loading_failed: bool,
    loading_seconds: f32,
}

impl ShowcaseApp {
    fn reset_camera(&mut self, scene: &mut Scene) {
        self.controls = orbit_controls();
        scene
            .edit_node(self.rig.camera)
            .set_position(CAMERA_POSITION.x, CAMERA_POSITION.y, CAMERA_POSITION.z)
            .look_at(CAMERA_TARGET);
    }

    fn command(&mut self, scene: &mut Scene, command: Command) {
        match command {
            Command::Preset(preset) => {
                self.preset = preset;
                self.rig.apply(scene, preset, false);
            }
            Command::Pause(paused) => self.paused = paused,
            Command::Toggle => self.paused = !self.paused,
            Command::Reset => self.reset_camera(scene),
        }
        if let Some(root) = self.root
            && let Some(mixer) = scene.animation_mixers.get_mut(root)
        {
            // A zero time scale keeps the current pose, including blending.
            mixer.time_scale = if self.paused { 0.0 } else { 1.0 };
        }
        #[cfg(target_arch = "wasm32")]
        publish_showcase_state(self.paused, self.preset.index());
    }

    fn fail_loading(&mut self, message: &str) {
        self.loading_failed = true;
        log::error!("{message}");
        #[cfg(target_arch = "wasm32")]
        publish_showcase_error(message);
    }
}

fn orbit_controls() -> OrbitControls {
    let mut controls = OrbitControls::new(CAMERA_POSITION, CAMERA_TARGET);
    controls.min_distance = 6.5;
    controls.max_distance = 24.0;
    controls.min_polar_angle = 0.25;
    controls.max_polar_angle = std::f32::consts::FRAC_PI_2 + 0.15;
    controls.pan_speed = 0.5;
    controls
}

impl AppHandler for ShowcaseApp {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let environment = engine
            .assets
            .load_hdr_texture(format!("{ASSET_PATH}{}", myth_orrery::ENV_FILE));
        let model = engine
            .assets
            .load_gltf(format!("{ASSET_PATH}{}", myth_orrery::MODEL_FILE));
        let scene = engine.scene_manager.create_active();
        let rig = OrreryRig::new(scene, environment, 1280.0 / 720.0, is_mobile_device());
        rig.apply(scene, VisualPreset::Cinematic, false);
        Self {
            rig,
            controls: orbit_controls(),
            fps: FpsCounter::new(),
            preset: VisualPreset::Cinematic,
            paused: false,
            model,
            environment,
            root: None,
            initial_ready: false,
            loading_failed: false,
            loading_seconds: 0.0,
        }
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        if !self.initial_ready && !self.loading_failed {
            self.loading_seconds += frame.dt;
            if self.root.is_none() {
                if let Some(prefab) = engine.assets.prefabs.get(self.model) {
                    let root = scene.instantiate(&prefab);
                    scene.update_subtree(root);
                    myth_orrery::play_animation(scene, root);
                    self.root = Some(root);
                    self.command(scene, Command::Pause(self.paused));
                } else if let Some(error) = engine.assets.prefabs.get_error(self.model) {
                    self.fail_loading(&format!("Unable to load Myth Orrery: {error}"));
                }
            }
            if let Some(error) = engine.assets.textures.get_error(self.environment) {
                self.fail_loading(&format!("Unable to load the studio environment: {error}"));
            }
            if self.root.is_some() && engine.assets.textures.is_loaded(self.environment) {
                self.initial_ready = true;
                #[cfg(target_arch = "wasm32")]
                hide_loading_overlay();
            } else if self.loading_seconds > 90.0 && !self.loading_failed {
                self.fail_loading(
                    "The Orrery assets did not finish loading. Please reload to try again.",
                );
            }
        }
        COMMANDS.with(|q| {
            for command in q.borrow_mut().drain(..) {
                self.command(scene, command);
            }
        });
        for (key, index) in [(Key::Key1, 0), (Key::Key2, 1), (Key::Key3, 2)] {
            if engine.input.get_key_down(key) {
                self.command(scene, Command::Preset(VisualPreset::from_index(index)));
            }
        }
        if engine.input.get_key_down(Key::Space) {
            self.command(scene, Command::Toggle);
        }
        if engine.input.get_key_down(Key::R) {
            self.command(scene, Command::Reset);
        }
        let fov = if let Some(camera) = scene.cameras.get_mut(self.rig.camera) {
            let fov = myth_orrery::camera_fov(camera.aspect());
            if (camera.fov().to_degrees() - fov).abs() > 0.01 {
                camera.set_fov_degrees(fov);
            }
            fov
        } else {
            myth_orrery::CAMERA_FOV
        };
        if let Some(node) = scene.node_mut(self.rig.camera) {
            self.controls
                .update(&mut node.transform, &engine.input, fov, frame.dt);
        }
        if let Some(fps) = self.fps.update() {
            window.set_title(&format!("Myth Orrery | {:?} | {:.0} FPS", self.preset, fps));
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
        .with_title("Myth Orrery — Myth Engine")
        .with_settings(RendererSettings {
            anisotropy_clamp: if is_mobile_device() { 1 } else { 4 },
            ..Default::default()
        })
        .run::<ShowcaseApp>()
}
