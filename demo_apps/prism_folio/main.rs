//! Prism Folio — original folded glass rendered with Myth's physical materials.
//!
//! Native: cargo run -p prism_folio --release
//! Web: cargo xtask build-app prism_folio
//! Keys: 1/2 day/dusk, Space pause, D dispersion, V detail, F page pose, R reset.

#[path = "../../examples/support/prism_folio.rs"]
mod folio;

use folio::{FolioRig, GlassMaterials, VisualPreset};
use myth::prelude::*;
use myth::resources::Key;
use myth_dev_utils::FpsCounter;
use std::cell::RefCell;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "
export function is_mobile_device() { return /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent); }
export function publish_folio_state(paused, preset, dispersion, detail) {
    window.dispatchEvent(new CustomEvent('myth-folio-state', { detail: { paused, preset, dispersion, detail } }));
}
export function publish_folio_error(message) {
    window.dispatchEvent(new CustomEvent('myth-folio-error', { detail: { message } }));
}
")]
extern "C" {
    fn is_mobile_device() -> bool;
    fn publish_folio_state(paused: bool, preset: u32, dispersion: bool, detail: bool);
    fn publish_folio_error(message: &str);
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
    ToggleMotion,
    Dispersion(bool),
    Detail(bool),
    Flip,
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
pub fn set_dispersion_enabled(enabled: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Dispersion(enabled)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn focus_detail(enabled: bool) {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Detail(enabled)));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn flip_page() {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Flip));
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn reset_view() {
    COMMANDS.with(|q| q.borrow_mut().push(Command::Reset));
}

#[derive(PartialEq, Eq)]
enum LoadingState {
    Pending,
    Ready,
    Failed,
}

struct FolioApp {
    rig: FolioRig,
    glass: GlassMaterials,
    controls: OrbitControls,
    fps: FpsCounter,
    preset: VisualPreset,
    paused: bool,
    dispersion: bool,
    detail: bool,
    pose: u32,
    model: PrefabHandle,
    environment: TextureHandle,
    root: Option<NodeHandle>,
    loading_state: LoadingState,
    loading_seconds: f32,
}

fn orbit_controls(detail: bool) -> OrbitControls {
    let (position, target) = if detail {
        (folio::DETAIL_POSITION, folio::DETAIL_TARGET)
    } else {
        (folio::CAMERA_POSITION, folio::CAMERA_TARGET)
    };
    let mut controls = OrbitControls::new(position, target);
    controls.min_distance = if detail { 5.5 } else { 9.0 };
    controls.max_distance = if detail { 10.0 } else { 19.0 };
    controls.min_polar_angle = 1.08;
    controls.max_polar_angle = 1.55;
    controls.enable_pan = false;
    controls.rotate_speed = 0.08;
    controls
}

impl FolioApp {
    fn set_camera(&mut self, scene: &mut Scene, detail: bool) {
        self.detail = detail;
        self.controls = orbit_controls(detail);
        let (position, target) = if detail {
            (folio::DETAIL_POSITION, folio::DETAIL_TARGET)
        } else {
            (folio::CAMERA_POSITION, folio::CAMERA_TARGET)
        };
        scene
            .edit_node(self.rig.camera)
            .set_position_vec(position)
            .look_at(target);
    }

    fn command(&mut self, scene: &mut Scene, command: Command) {
        match command {
            Command::Preset(preset) => {
                self.preset = preset;
                self.rig.apply(scene, preset, false);
            }
            Command::Pause(paused) => self.paused = paused,
            Command::ToggleMotion => self.paused = !self.paused,
            Command::Dispersion(enabled) => {
                self.dispersion = enabled;
                if self.root.is_some()
                    && let Err(error) = self.glass.apply(scene, enabled)
                {
                    self.fail_loading(&error);
                }
            }
            Command::Detail(enabled) => self.set_camera(scene, enabled),
            Command::Flip => {
                self.pose = (self.pose + 1) % 4;
                if let Some(root) = self.root
                    && let Err(error) = folio::play_animation(scene, root, self.pose as f32 * 2.5)
                {
                    self.fail_loading(&error);
                }
            }
            Command::Reset => self.set_camera(scene, false),
        }
        if let Some(root) = self.root
            && let Some(mixer) = scene.animation_mixers.get_mut(root)
        {
            mixer.time_scale = if self.paused { 0.0 } else { 1.0 };
        }
        #[cfg(target_arch = "wasm32")]
        publish_folio_state(
            self.paused,
            self.preset.index(),
            self.dispersion,
            self.detail,
        );
    }

    fn fail_loading(&mut self, message: &str) {
        self.loading_state = LoadingState::Failed;
        log::error!("{message}");
        #[cfg(target_arch = "wasm32")]
        publish_folio_error(message);
    }
}

impl AppHandler for FolioApp {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let environment = engine
            .assets
            .load_hdr_texture(format!("{ASSET_PATH}{}", folio::ENV_FILE));
        let model = engine
            .assets
            .load_gltf(format!("{ASSET_PATH}{}", folio::MODEL_FILE));
        let glass = GlassMaterials::new(engine);
        let scene = engine.scene_manager.create_active();
        let rig = FolioRig::new(scene, environment, 1280.0 / 720.0, is_mobile_device());
        rig.apply(scene, VisualPreset::Day, false);
        Self {
            rig,
            glass,
            controls: orbit_controls(false),
            fps: FpsCounter::new(),
            preset: VisualPreset::Day,
            paused: false,
            dispersion: true,
            detail: false,
            pose: 0,
            model,
            environment,
            root: None,
            loading_state: LoadingState::Pending,
            loading_seconds: 0.0,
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
                    if let Err(error) = self.glass.apply(scene, self.dispersion) {
                        self.fail_loading(&error);
                    }
                    if let Err(error) = folio::play_animation(scene, root, self.pose as f32 * 2.5) {
                        self.fail_loading(&error);
                    }
                    self.command(scene, Command::Pause(self.paused));
                } else if let Some(error) = engine.assets.prefabs.get_error(self.model) {
                    self.fail_loading(&format!("Unable to load Prism Folio: {error}"));
                }
            }
            if let Some(error) = engine.assets.textures.get_error(self.environment) {
                self.fail_loading(&format!("Unable to load the Folio studio: {error}"));
            }
            if self.root.is_some()
                && engine.assets.textures.is_loaded(self.environment)
                && self.loading_state == LoadingState::Pending
            {
                self.loading_state = LoadingState::Ready;
                #[cfg(target_arch = "wasm32")]
                hide_loading_overlay();
            } else if self.loading_seconds > 90.0 && self.loading_state == LoadingState::Pending {
                self.fail_loading(
                    "The Folio assets did not finish loading. Please reload to try again.",
                );
            }
        }
        COMMANDS.with(|q| {
            for command in q.borrow_mut().drain(..) {
                self.command(scene, command);
            }
        });
        for (key, index) in [(Key::Key1, 0), (Key::Key2, 1)] {
            if engine.input.get_key_down(key) {
                self.command(scene, Command::Preset(VisualPreset::from_index(index)));
            }
        }
        for (key, command) in [
            (Key::Space, Command::ToggleMotion),
            (Key::R, Command::Reset),
            (Key::D, Command::Dispersion(!self.dispersion)),
            (Key::V, Command::Detail(!self.detail)),
            (Key::F, Command::Flip),
        ] {
            if engine.input.get_key_down(key) {
                self.command(scene, command);
            }
        }
        let fov = if let Some(camera) = scene.cameras.get_mut(self.rig.camera) {
            let fov = folio::camera_fov(camera.aspect());
            if (camera.fov().to_degrees() - fov).abs() > 0.01 {
                camera.set_fov_degrees(fov);
            }
            fov
        } else {
            folio::CAMERA_FOV
        };
        if let Some(node) = scene.node_mut(self.rig.camera) {
            self.controls
                .update(&mut node.transform, &engine.input, fov, frame.dt);
            // Keep the optical backdrop behind the glass. OrbitControls limits
            // polar angle/distance; constrain azimuth here without engine changes.
            let target = self.controls.target();
            let offset = node.transform.position - target;
            let azimuth = offset.x.atan2(offset.z);
            let clamped = azimuth.clamp(-0.30, 0.42);
            if (azimuth - clamped).abs() > 0.0001 {
                let radius = Vec2::new(offset.x, offset.z).length();
                node.transform.position =
                    target + Vec3::new(radius * clamped.sin(), offset.y, radius * clamped.cos());
                node.transform.look_at(target, Vec3::Y);
                self.controls
                    .sync_pose(node.transform.position, target, Vec3::Y);
            }
        }
        if let Some(fps) = self.fps.update() {
            window.set_title(&format!("Prism Folio | {:?} | {:.0} FPS", self.preset, fps));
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
        .with_title("Prism Folio — Myth Engine")
        .with_settings(RendererSettings {
            anisotropy_clamp: if is_mobile_device() { 1 } else { 4 },
            ..Default::default()
        })
        .run::<FolioApp>()
}
