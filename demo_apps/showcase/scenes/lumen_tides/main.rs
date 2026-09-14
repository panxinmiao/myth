//! Lumen Tides — an original light sculpture driven by GPU clustered illumination.
use showcase::{lumen as rig, lumen_gpu as gpu_lights};

use gpu_lights::GpuLightField;
use myth::prelude::*;
use myth::render::ClusteredShadingMode;
use myth::resources::Key;
use myth_dev_utils::FpsCounter;
use rig::{LumenRig, VisualPreset};
use showcase::runtime::{ASSET_PATH, AssetLoading, is_mobile_device, prefers_reduced_motion};
use std::cell::RefCell;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "
export function publish_tides_state(paused, preset, lights, bloom, dock, count) {
 window.dispatchEvent(new CustomEvent('myth-tides-state', {detail:{paused,preset,lights,bloom,dock,count}}));
}
export function publish_tides_error(message) {
 window.dispatchEvent(new CustomEvent('myth-tides-error', {detail:{message}}));
}
")]
extern "C" {
    fn publish_tides_state(
        paused: bool,
        preset: u32,
        lights: bool,
        bloom: bool,
        dock: u32,
        count: u32,
    );
    fn publish_tides_error(message: &str);
}

#[derive(Clone, Copy)]
enum Command {
    Preset(u32),
    #[allow(dead_code, reason = "The browser bridge sets an explicit pause state")]
    Pause(bool),
    ToggleMotion,
    Lights(bool),
    Bloom(bool),
    Dock(u32),
    Reset,
}
thread_local! { static COMMANDS: RefCell<Vec<Command>> = const { RefCell::new(Vec::new()) }; }
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_preset(index: u32) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Preset(index)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn set_motion_paused(paused: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Pause(paused)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn set_local_lights(enabled: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Lights(enabled)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn set_bloom(enabled: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Bloom(enabled)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn select_view(index: u32) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Dock(index % 3)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn reset_view() {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Reset));
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "Device sizing, motion, lights, and bloom are independent controls."
)]
struct LumenApp {
    rig: LumenRig,
    field: GpuLightField,
    mobile: bool,
    controls: OrbitControls,
    fps: FpsCounter,
    preset: VisualPreset,
    paused: bool,
    lights: bool,
    bloom: bool,
    dock: u32,
    time: f32,
    model: PrefabHandle,
    environment: TextureHandle,
    root: Option<NodeHandle>,
    loading: AssetLoading,
}

fn orbit_controls(dock: u32) -> OrbitControls {
    let (position, target) = rig::camera_dock(dock);
    let mut controls = OrbitControls::new(position, target);
    controls.min_distance = 8.0;
    controls.max_distance = 36.0;
    controls.min_polar_angle = 0.15;
    controls.max_polar_angle = 1.48;
    controls.enable_pan = false;
    controls.rotate_speed = 0.08;
    controls
}

impl LumenApp {
    #[cfg_attr(
        not(target_arch = "wasm32"),
        expect(
            clippy::unused_self,
            reason = "The browser bridge publishes instance state; native publishing is a no-op."
        )
    )]
    fn publish(&self) {
        #[cfg(target_arch = "wasm32")]
        publish_tides_state(
            self.paused,
            self.preset.index(),
            self.lights,
            self.bloom,
            self.dock,
            self.field.count,
        );
    }

    fn command(&mut self, scene: &mut Scene, command: Command) {
        match command {
            Command::Preset(index) => {
                self.preset = VisualPreset::from_index(index);
                self.rig.apply(scene, self.preset, false, self.bloom);
            }
            Command::Pause(paused) => self.paused = paused,
            Command::ToggleMotion => self.paused = !self.paused,
            Command::Lights(enabled) => self.lights = enabled,
            Command::Bloom(enabled) => {
                self.bloom = enabled;
                scene.bloom.set_enabled(enabled);
            }
            Command::Dock(index) => {
                self.dock = index;
                self.controls = orbit_controls(index);
                let (position, target) = rig::camera_dock(index);
                scene
                    .edit_node(self.rig.camera)
                    .set_position_vec(position)
                    .look_at(target);
            }
            Command::Reset => self.command(scene, Command::Dock(0)),
        }
        self.publish();
    }

    fn fail_loading(&mut self, message: &str) {
        if !self.loading.fail() {
            return;
        }
        log::error!("{message}");
        #[cfg(target_arch = "wasm32")]
        publish_tides_error(message);
    }
}

impl AppHandler for LumenApp {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let environment = engine
            .assets
            .load_hdr_texture(format!("{ASSET_PATH}{}", rig::ENV_FILE));
        let model = engine
            .assets
            .load_gltf(format!("{ASSET_PATH}{}", rig::MODEL_FILE));
        let mobile = is_mobile_device();
        let (width, height) = engine.size();
        let scene = engine.scene_manager.create_active();
        let rig = LumenRig::new(
            scene,
            environment,
            width as f32 / height.max(1) as f32,
            mobile,
        );
        rig.apply(scene, VisualPreset::Tide, false, true);
        let field = GpuLightField::new(
            engine,
            gpu_lights::select_light_count(width, height, mobile),
        );
        let app = Self {
            rig,
            field,
            mobile,
            controls: orbit_controls(0),
            fps: FpsCounter::new(),
            preset: VisualPreset::Tide,
            paused: prefers_reduced_motion(),
            lights: true,
            bloom: true,
            dock: 0,
            time: 0.0,
            model,
            environment,
            root: None,
            loading: AssetLoading::default(),
        };
        app.publish();
        app
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        if self.loading.is_pending() {
            self.loading.advance(frame.dt);
            if self.root.is_none() {
                if let Some(prefab) = engine.assets.prefabs.get(self.model) {
                    let root = scene.instantiate(&prefab);
                    scene.update_subtree(root);
                    self.root = Some(root);
                } else if let Some(error) = engine.assets.prefabs.get_error(self.model) {
                    self.fail_loading(&format!("Unable to load Lumen Tides: {error}"));
                }
            }
            if let Some(error) = engine.assets.textures.get_error(self.environment) {
                self.fail_loading(&format!("Unable to load the studio environment: {error}"));
            }
            if self.root.is_some()
                && engine.assets.textures.is_loaded(self.environment)
                && self.loading.is_pending()
            {
                self.loading.ready();
                self.publish();
            } else if self.loading.timed_out() {
                self.fail_loading(
                    "The Lumen Tides assets did not finish loading. Please reload to try again.",
                );
            }
        }
        COMMANDS.with(|q| {
            for command in q.borrow_mut().drain(..) {
                self.command(scene, command);
            }
        });
        for (key, command) in [
            (Key::Key1, Command::Preset(0)),
            (Key::Key2, Command::Preset(1)),
            (Key::Space, Command::ToggleMotion),
            (Key::L, Command::Lights(!self.lights)),
            (Key::B, Command::Bloom(!self.bloom)),
            (Key::V, Command::Dock((self.dock + 1) % 3)),
            (Key::R, Command::Reset),
        ] {
            if engine.input.get_key_down(key) {
                self.command(scene, command);
            }
        }
        if !self.paused && self.loading.is_ready() {
            self.time = (self.time + frame.dt).rem_euclid(rig::DURATION);
        }
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            let fov = rig::camera_fov(camera.aspect());
            if (camera.fov().to_degrees() - fov).abs() > 0.01 {
                camera.set_fov_degrees(fov);
            }
            self.controls
                .update(transform, &engine.input, camera.fov(), frame.dt);
            rig::fit_depth_range(camera, transform.position, transform.rotation * Vec3::NEG_Z);
        });
        let (width, height) = engine.size();
        let count = gpu_lights::select_light_count(width, height, self.mobile);
        if self.field.set_count(count) {
            self.publish();
        }
        self.field.update(engine, self.time, self.preset.index());
        if let Some(fps) = self.fps.update() {
            window.set_title(&format!(
                "Lumen Tides | {} GPU lights | {fps:.0} FPS",
                self.field.count
            ));
        }
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        self.field.render(engine, self.lights);
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Lumen Tides — Myth Engine")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            clustered_shading: ClusteredShadingMode::ForceOn,
            anisotropy_clamp: if is_mobile_device() { 1 } else { 4 },
            ..Default::default()
        })
        .run::<LumenApp>()
}
