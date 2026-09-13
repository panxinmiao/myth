//! Myth Engine — Showcase Viewer
//!
//! A cinematic glTF showcase designed for hero demos and open-source launches.
//! Features visual presets (Cinematic / Studio / Daylight), auto-camera,
//! full post-processing pipeline, and an elegant web overlay.
//!
//! Native:  `cargo run -p showcase --release`
//! WASM:    `cargo xtask build-app showcase`

use showcase::runtime::{ASSET_PATH, AssetLoading, is_mobile_device};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use std::cell::RefCell;
use std::collections::HashMap;

use myth::assets::SharedPrefab;
use myth::prelude::*;
use myth_dev_utils::FpsCounter;
use myth_resources::MouseButton;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "
export function publish_portrait_error(message) {
    window.dispatchEvent(new CustomEvent('myth-portrait-error', { detail: { message } }));
}
")]
extern "C" {
    fn publish_portrait_error(message: &str);
}

// ── Constants ───────────────────────────────────────────────────────────────

const DEFAULT_MODEL: &str = portrait::MODEL_FILE;
const DEFAULT_PRESET: VisualPreset = VisualPreset::Cinematic;

// ── Visual Preset Enum ──────────────────────────────────────────────────────

pub use showcase::portrait::VisualPreset;
use showcase::portrait::{self, PortraitRig, RenderPreset};

// ── WASM ↔ JS Bridge ───────────────────────────────────────────────────────

thread_local! {
    static PRESET_COMMAND_QUEUE: RefCell<Vec<VisualPreset>> = const { RefCell::new(Vec::new()) };
}

/// Called from JavaScript to switch the active visual preset.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_preset(preset_idx: u32) {
    let preset = match preset_idx {
        0 => VisualPreset::Cinematic,
        1 => VisualPreset::Studio,
        _ => VisualPreset::Daylight,
    };
    PRESET_COMMAND_QUEUE.with(|q| q.borrow_mut().push(preset));
}

// ── Application State ───────────────────────────────────────────────────────

struct ShowcaseApp {
    cam_node_id: NodeHandle,
    rig: PortraitRig,

    controls: OrbitControls,
    fps_counter: FpsCounter,

    /// All preset parameters and per-preset resource handles.
    presets: HashMap<VisualPreset, RenderPreset>,
    current_preset: VisualPreset,

    idle_timer: f32,
    orbit_target: Vec3,

    loading_started: bool,
    model_loaded: bool,
    model_handle: Option<PrefabHandle>,
    loading: AssetLoading,
}

// ── AppHandler ──────────────────────────────────────────────────────────────

impl AppHandler for ShowcaseApp {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        engine.scene_manager.create_active();
        let scene = engine.scene_manager.active_scene_mut().unwrap();

        let mut presets = portrait::build_presets(is_mobile_device());

        // Fire-and-forget: load every preset's HDR and LUT in parallel.
        // Handles are returned immediately; the render pipeline uses fallbacks
        // until the texture data is ready.
        let mut loaded_hdrs: HashMap<&str, TextureHandle> = HashMap::new();
        let mut loaded_luts: HashMap<&str, TextureHandle> = HashMap::new();

        for config in presets.values() {
            if let Some(hdr_file) = config.hdr_filename {
                loaded_hdrs.entry(hdr_file).or_insert_with(|| {
                    let path = format!("{ASSET_PATH}envs/{hdr_file}");
                    let is_hdr = std::path::Path::new(hdr_file)
                        .extension()
                        .and_then(std::ffi::OsStr::to_str)
                        .is_some_and(|extension| {
                            extension.eq_ignore_ascii_case("hdr")
                                || extension.eq_ignore_ascii_case("exr")
                        });
                    if is_hdr {
                        engine.assets.load_hdr_texture(path)
                    } else {
                        engine.assets.load_texture(path, ColorSpace::Srgb, false)
                    }
                });
            }
            if let Some(lut_file) = config.lut_filename {
                loaded_luts.entry(lut_file).or_insert_with(|| {
                    let path = format!("{ASSET_PATH}luts/{lut_file}");
                    engine.assets.load_lut_texture(path)
                });
            }
        }

        // Bind handles to preset entries.
        for config in presets.values_mut() {
            if let Some(hdr_file) = config.hdr_filename {
                config.hdr_handle = loaded_hdrs.get(hdr_file).copied();
            }
            if let Some(lut_file) = config.lut_filename {
                config.lut_handle = loaded_luts.get(lut_file).copied();
            }
        }

        // Fallback ambient before HDR is ready.
        scene.environment.set_ambient_light(Vec3::splat(0.15));

        let rig = PortraitRig::new(scene, 1280.0 / 720.0, is_mobile_device());
        let cam_node_id = rig.camera;

        // Orbit controls.
        let initial_target = portrait::CAMERA_TARGET;
        let mut controls = OrbitControls::new(portrait::CAMERA_POSITION, initial_target);
        controls.min_distance = 0.1;
        controls.max_distance = 20.0;
        controls.max_polar_angle = std::f32::consts::FRAC_PI_2 * 1.4;
        controls.min_polar_angle = std::f32::consts::FRAC_PI_2 * 0.6;

        let app = Self {
            cam_node_id,
            rig,
            controls,
            fps_counter: FpsCounter::new(),
            presets,
            current_preset: DEFAULT_PRESET,
            idle_timer: 0.0,
            orbit_target: initial_target,
            loading_started: false,
            model_loaded: false,
            model_handle: None,
            loading: AssetLoading::default(),
        };

        app.apply_preset(scene, DEFAULT_PRESET);
        app
    }

    fn update(&mut self, engine: &mut Engine, _window: &dyn Window, frame: &FrameState) {
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };

        // 1. Kick off model loading once.
        if !self.loading_started {
            self.loading_started = true;
            let model_path = format!("{ASSET_PATH}{DEFAULT_MODEL}");
            log::info!("Loading model: {model_path}");
            self.model_handle = Some(engine.assets.load_gltf(model_path));
        }

        // 2. Check if the prefab has finished loading.
        if !self.model_loaded
            && let Some(handle) = self.model_handle
            && let Some(prefab) = engine.assets.prefabs.get(handle)
        {
            Self::instantiate_model(scene, &engine.assets, &prefab);
            self.model_loaded = true;
        }

        // 3. Smart loading overlay: hide only when critical-path assets are ready.
        if self.loading.is_pending() {
            self.loading.advance(frame.dt);
            if let Some(error) = self.initial_loading_error(&engine.assets) {
                self.fail_loading(&error);
            } else if self.check_initial_ready(&engine.assets) {
                self.loading.ready();
            } else if self.loading.timed_out() {
                self.fail_loading("Portrait assets did not finish loading within 90 seconds.");
            }
        }

        // 4. Handle preset switch commands from JS.
        PRESET_COMMAND_QUEUE.with(|q| {
            let mut queue = q.borrow_mut();
            for preset in queue.drain(..) {
                if preset != self.current_preset {
                    self.current_preset = preset;
                    self.apply_preset(scene, preset);
                }
            }
        });

        // 5. Camera controls + idle auto-rotation.
        let interacting = engine.input.get_mouse_button(MouseButton::Left)
            || engine.input.get_mouse_button(MouseButton::Right)
            || engine.input.scroll_delta().y.abs() > 0.01;

        if let Some(cam_node) = scene.node_mut(self.cam_node_id) {
            self.controls
                .update(&mut cam_node.transform, &engine.input, 45.0, frame.dt);

            if interacting {
                self.idle_timer = 0.0;
            } else {
                self.idle_timer += frame.dt;
                if self.idle_timer > 60.0 {
                    let cam_pos = cam_node.transform.position;
                    let rotated = Quat::from_axis_angle(Vec3::Y, 0.08 * frame.dt)
                        * (cam_pos - self.orbit_target)
                        + self.orbit_target;

                    self.controls.set_position(rotated);
                }
            }
        }

        self.fps_counter.update();
    }
}

// ── Preset Application ──────────────────────────────────────────────────────

impl ShowcaseApp {
    fn fail_loading(&mut self, message: &str) {
        if self.loading.fail() {
            log::error!("{message}");
            #[cfg(target_arch = "wasm32")]
            publish_portrait_error(message);
        }
    }

    fn initial_loading_error(&self, assets: &AssetServer) -> Option<String> {
        if let Some(handle) = self.model_handle
            && let Some(error) = assets.prefabs.get_error(handle)
        {
            return Some(format!("Unable to load the portrait: {error}"));
        }
        if let Some(preset) = self.presets.get(&DEFAULT_PRESET) {
            for handle in [preset.hdr_handle, preset.lut_handle].into_iter().flatten() {
                if let Some(error) = assets.textures.get_error(handle) {
                    return Some(format!("Unable to load a portrait texture: {error}"));
                }
            }
        }
        None
    }

    fn apply_preset(&self, scene: &mut Scene, preset: VisualPreset) {
        if let Some(config) = self.presets.get(&preset) {
            self.rig.apply(scene, config);
        }
    }

    /// Returns `true` when the model and the default preset's critical resources
    /// have all finished loading — i.e. the initial visual is ready to display.
    fn check_initial_ready(&self, assets: &AssetServer) -> bool {
        if !self.model_loaded {
            return false;
        }
        self.presets.get(&DEFAULT_PRESET).is_none_or(|preset| {
            [preset.hdr_handle, preset.lut_handle]
                .into_iter()
                .flatten()
                .all(|handle| assets.textures.is_loaded(handle))
        })
    }

    /// Instantiates the loaded glTF prefab, starts its first animation and
    /// applies the shared portrait skin profile.
    fn instantiate_model(scene: &mut Scene, assets: &AssetServer, prefab: &SharedPrefab) {
        let root_node = scene.instantiate(prefab);
        scene.update_subtree(root_node);

        portrait::play_animation(scene, root_node);
        if let Err(error) = portrait::apply_skin_material(scene, assets) {
            log::error!("{error}");
        }
    }
}

// ── WASM Helpers ────────────────────────────────────────────────────────────

// ── Entry Points ────────────────────────────────────────────────────────────

#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Myth Engine — Showcase")
        .with_settings(RendererSettings {
            anisotropy_clamp: if is_mobile_device() {
                1
            } else {
                portrait::DESKTOP_ANISOTROPY
            },
            ..Default::default()
        })
        .run::<ShowcaseApp>()
}
