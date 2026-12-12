//! [gallery]
//! bundle = "models"
//! name = "Skybox & Backgrounds"
//! category = "Environment"
//! description = "Compares solid, gradient, panoramic, cubemap, and procedural background modes."
//! instructions = "1 - Solid color (hardware clear)\n2 - Gradient\n3 - Planar Texture\n4 - Equirectangular HDR panorama\n5 - Cubemap Skybox\n6 - Procedural Sky (Hillaire 2020)\nH - Toggle HighFidelity/BasicForward"
//! order = 420
//!

//! Skybox / Background Demo
//!
//! Demonstrates all background modes and both rendering paths (HDR / LDR).
//!
//! # Controls
//!
//! | Key | Action |
//! |-----|--------|
//! | `1` | Solid color background (hardware clear, no skybox pass) |
//! | `2` | Gradient background (procedural sky) |
//! | `3` | Planar Texture |
//! | `4` | Equirectangular HDR panorama as skybox |
//! | `5` | Cubemap texture as skybox |
//! | `H` | Toggle HDR / LDR rendering path |
//! | Mouse drag | Orbit camera |
//! | Scroll | Zoom |

use myth::prelude::*;
use myth::resources::Key;
use myth_dev_utils::FpsCounter;

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

/// Which demo mode is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DemoMode {
    SolidColor,
    Gradient,
    Planar,
    Equirectangular,
    CubeMap,
    Procedural,
}

impl DemoMode {
    fn label(self) -> &'static str {
        match self {
            Self::SolidColor => "Solid Color",
            Self::Gradient => "Gradient",
            Self::Equirectangular => "Equirectangular HDR",
            Self::CubeMap => "Cubemap Skybox",
            Self::Planar => "Planar Texture",
            Self::Procedural => "Procedural Sky",
        }
    }
}

struct SkyboxDemo {
    cam_node: NodeHandle,
    controls: OrbitControls,
    fps_counter: FpsCounter,

    /// Current background mode
    mode: DemoMode,
    /// Active render path (cached from renderer)
    render_path: RenderPath,
    /// HDR environment texture handle (reused for equirectangular skybox)
    env_texture: TextureHandle,
    /// Cube map texture handle (if using CubeMap mode)
    cube_env_texture: TextureHandle,
    /// Deferred glTF sample shown inside the scene
    helmet_prefab: PrefabHandle,
    helmet_loaded: bool,
}

impl SkyboxDemo {
    /// Applies the current `DemoMode` to the scene background.
    fn apply_mode(&self, scene: &mut Scene) {
        scene.background.set_mode(match self.mode {
            DemoMode::SolidColor => BackgroundMode::color(0.1, 0.1, 0.15),
            DemoMode::Gradient => BackgroundMode::gradient(
                Vec4::new(0.05, 0.05, 0.25, 1.0), // deep blue top
                Vec4::new(0.7, 0.45, 0.2, 1.0),   // warm orange bottom
            ),
            DemoMode::Planar => BackgroundMode::planar(self.env_texture, 1.0),
            DemoMode::CubeMap => BackgroundMode::cubemap(self.cube_env_texture, 1.0),
            DemoMode::Equirectangular => BackgroundMode::equirectangular(self.env_texture, 1.0),
            DemoMode::Procedural => BackgroundMode::procedural_with(ProceduralSkyParams::sunset()),
        });

        scene.environment.set_env_map(match self.mode {
            DemoMode::CubeMap => Some(self.cube_env_texture),
            _ => Some(self.env_texture),
        });
    }

    fn print_help() {
        println!("╔═══════════════════════════════════════╗");
        println!("║          Skybox Demo Controls         ║");
        println!("╠═══════════════════════════════════════╣");
        println!("║  1 — Solid color (hardware clear)     ║");
        println!("║  2 — Gradient                         ║");
        println!("║  3 — Planar Texture                   ║");
        println!("║  4 — Equirectangular HDR panorama     ║");
        println!("║  5 — Cubemap Skybox                   ║");
        println!("║  6 — Procedural Sky (Hillaire 2020)   ║");
        println!("║  H — Toggle HighFidelity/BasicForward ║");
        println!("║  Mouse drag / Scroll — Orbit / Zoom   ║");
        println!("╚═══════════════════════════════════════╝");
    }
}

impl AppHandler for SkyboxDemo {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        // --- Load HDR environment texture (used for both IBL and equirectangular skybox) ---
        let env_texture = engine
            .assets
            .load_hdr_texture(format!("{}envs/blouberg_sunrise_2_1k.hdr", ASSET_PATH));

        let cube_env_texture = engine.assets.load_cube_texture(
            [
                format!("{}envs/Park2/posx.jpg", ASSET_PATH),
                format!("{}envs/Park2/negx.jpg", ASSET_PATH),
                format!("{}envs/Park2/posy.jpg", ASSET_PATH),
                format!("{}envs/Park2/negy.jpg", ASSET_PATH),
                format!("{}envs/Park2/posz.jpg", ASSET_PATH),
                format!("{}envs/Park2/negz.jpg", ASSET_PATH),
            ],
            ColorSpace::Srgb,
            true,
        );

        // --- Scene setup ---
        let scene = engine.scene_manager.create_active();
        scene.add_light(Light::new_directional(Vec3::new(1.0, 1.0, 1.0), 1.0));

        // Environment map for image-based lighting (IBL)
        scene.environment.set_env_map(Some(env_texture));
        scene.environment.set_intensity(1.0);

        scene.tone_mapping.set_mode(myth::ToneMappingMode::AgX(
            myth_resources::tone_mapping::AgxLook::Punchy,
        ));

        // Default to gradient background
        let mode = DemoMode::Gradient;

        // --- Load reference model ---
        let helmet_prefab = engine.assets.load_gltf(format!(
            "{}DamagedHelmet/glTF/DamagedHelmet.gltf",
            ASSET_PATH
        ));

        // --- Camera ---
        let cam_node = scene.add_camera(Camera::new_perspective(45.0, 1280.0 / 720.0, 0.1));
        scene
            .edit_node(cam_node)
            .set_position(0.0, 0.0, 3.5)
            .look_at(Vec3::ZERO);
        scene.active_camera = Some(cam_node);

        let render_path = engine.renderer.render_path().clone();

        Self::print_help();

        let demo = Self {
            cam_node,
            controls: OrbitControls::new(Vec3::new(0.0, 0.0, 3.5), Vec3::ZERO),
            fps_counter: FpsCounter::new(),
            mode,
            render_path,
            env_texture,
            cube_env_texture,
            helmet_prefab,
            helmet_loaded: false,
        };

        // Apply initial mode
        demo.apply_mode(scene);

        demo
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        let assets = engine.assets.clone();
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };

        if !self.helmet_loaded {
            if let Some(prefab) = assets.prefabs.get(self.helmet_prefab) {
                let node = scene.instantiate(prefab.as_ref());
                scene
                    .edit_node(node)
                    .set_scale(1.0)
                    .set_position(0.0, 0.0, 0.0);
                self.helmet_loaded = true;
            } else if let Some(err) = assets.prefabs.get_error(self.helmet_prefab) {
                eprintln!("Failed to load skybox demo helmet: {err}");
                self.helmet_loaded = true;
            }
        }

        // --- Mode switching ---
        let mut mode_changed = false;

        if engine.input.get_key_down(Key::Key1) && self.mode != DemoMode::SolidColor {
            self.mode = DemoMode::SolidColor;
            mode_changed = true;
        }
        if engine.input.get_key_down(Key::Key2) && self.mode != DemoMode::Gradient {
            self.mode = DemoMode::Gradient;
            mode_changed = true;
        }
        if engine.input.get_key_down(Key::Key3) && self.mode != DemoMode::Planar {
            self.mode = DemoMode::Planar;
            mode_changed = true;
        }
        if engine.input.get_key_down(Key::Key4) && self.mode != DemoMode::Equirectangular {
            self.mode = DemoMode::Equirectangular;
            mode_changed = true;
        }
        if engine.input.get_key_down(Key::Key5) && self.mode != DemoMode::CubeMap {
            self.mode = DemoMode::CubeMap;
            mode_changed = true;
        }
        if engine.input.get_key_down(Key::Key6) && self.mode != DemoMode::Procedural {
            self.mode = DemoMode::Procedural;
            mode_changed = true;
        }

        if mode_changed {
            self.apply_mode(scene);
            println!("[Mode] → {}", self.mode.label());
        }

        // --- HighFidelity / BasicForward toggle ---
        if engine.input.get_key_down(Key::H) {
            self.render_path = if self.render_path.supports_post_processing() {
                RenderPath::BasicForward
            } else {
                RenderPath::HighFidelity
            };
            engine.renderer.set_render_path(self.render_path);
            let path = if self.render_path.supports_post_processing() {
                "HighFidelity"
            } else {
                "BasicForward"
            };
            println!("[Path] → {path}");
        }

        // --- Orbit camera ---
        let _ = scene.edit_node_transform(self.cam_node, |transform| {
            self.controls
                .update(transform, &engine.input, 45.0, frame.dt);
        });

        // --- Title bar ---
        if let Some(fps) = self.fps_counter.update() {
            let path = if self.render_path.supports_post_processing() {
                "HighFidelity"
            } else {
                "BasicForward"
            };
            window.set_title(&format!(
                "Skybox Demo — {} | {} | FPS: {fps:.0}",
                self.mode.label(),
                path,
            ));
        }
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_settings(RendererSettings {
            path: RenderPath::BasicForward,
            vsync: false,
            ..Default::default()
        })
        .run::<SkyboxDemo>()
}
