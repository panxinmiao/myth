//! [gallery]
//! bundle = "gaussian_basic"
//! name = "3DGS LEGO Lighting & Shadows"
//! category = "Gaussian Splatting"
//! description = "Lights the bundled LEGO Gaussian asset with engine-native direct lighting and projects its shadow onto a PBR floor."
//! instructions = "Drag to orbit, scroll to zoom, and inspect the warm key light, cool fill light, and Gaussian-cast floor shadow."
//! order = 546
//! web = true
//! features = ["winit", "http", "3dgs-npz"]
//!
//! # Running
//!
//! `cargo run --example gaussian_lego_lighting --no-default-features --features "winit,http,3dgs-npz"`

use std::f32::consts::{FRAC_PI_2, PI};

use myth::prelude::*;
use myth_dev_utils::FpsCounter;

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

const LEGO_ASSET: &str = "3dgs/point_cloud.npz";
const LEGO_POSITION: Vec3 = Vec3::new(0.0, 0.50, 0.0);
const CAMERA_TARGET: Vec3 = Vec3::new(0.0, 0.68, 0.0);
const CAMERA_HOME: Vec3 = Vec3::new(3.4, 2.25, 4.8);

struct GaussianLegoLightingDemo {
    controls: OrbitControls,
    fps_counter: FpsCounter,
    lego_asset: myth::GaussianAssetHandle,
    asset_ready: bool,
    asset_failed: bool,
}

impl AppHandler for GaussianLegoLightingDemo {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let lego_asset = engine
            .assets
            .load_gaussian_npz(format!("{ASSET_PATH}{LEGO_ASSET}"));

        let scene = engine.scene_manager.create_active();
        scene.background.set_mode(BackgroundMode::gradient(
            Vec4::new(0.035, 0.055, 0.095, 1.0),
            Vec4::new(0.006, 0.008, 0.014, 1.0),
        ));
        scene
            .environment
            .set_ambient_light(Vec3::new(0.035, 0.045, 0.070));
        scene.environment.set_intensity(0.0);
        scene.tone_mapping.set_exposure(1.0);

        let lego = scene.add_gaussian_asset("lego_gaussian", lego_asset);
        scene
            .edit_node(lego)
            .set_position_vec(LEGO_POSITION)
            // The bundled NPZ uses the same authored orientation as the
            // original 3DGS example. This rotates it upright in render space.
            .set_rotation_euler(FRAC_PI_2, 0.0, FRAC_PI_2);

        let mut surface = GaussianNativeSurfaceSettings::max_density_plane();
        let material = surface.material_mut();
        material
            .set_roughness(0.58)
            .expect("LEGO roughness is valid");
        material
            .set_metalness(0.03)
            .expect("LEGO metalness is valid");
        material
            .set_baked_radiance_strength(0.32)
            .expect("LEGO baked-radiance strength is valid");
        material
            .set_direct_strength(1.0)
            .expect("LEGO direct-light strength is valid");
        material
            .set_ibl_strength(0.0)
            .expect("LEGO IBL strength is valid");
        material
            .set_ambient_strength(0.28)
            .expect("LEGO ambient strength is valid");
        // This example demonstrates LEGO -> mesh projection. Keep Gaussian
        // self-shadowing disabled and let the PBR floor receive the shadow.
        material.set_receive_shadows(false);
        assert!(scene.set_gaussian_native_surface(lego, surface));
        assert!(scene.set_gaussian_cast_shadows(lego, true));

        let floor = scene.spawn_plane(
            8.0,
            8.0,
            PhysicalMaterial::new(Vec4::new(0.32, 0.35, 0.42, 1.0))
                .with_roughness(0.86)
                .with_metalness(0.02)
                .with_side(Side::Double),
            &engine.assets,
        );
        scene
            .edit_node(floor)
            .set_rotation(Quat::from_rotation_x(-PI * 0.5))
            .set_shadows(false, true);

        // A single shadowed spot keeps this large 310k-splat example focused:
        // the LEGO casts into one 2D shadow view instead of a cascade/cube set.
        let mut key = Light::new_spot(Vec3::new(1.0, 0.77, 0.55), 18.0, 12.0, 0.20, 0.68);
        key.cast_shadows = true;
        if let Some(shadow) = key.shadow.as_mut() {
            shadow.map_size = 1024;
            shadow.normal_bias = 0.012;
        }
        let key = scene.add_light(key);
        scene
            .edit_node(key)
            .set_position(-3.4, 4.6, 3.2)
            .look_at(CAMERA_TARGET);

        let fill = scene.add_light(Light::new_point(Vec3::new(0.24, 0.48, 1.0), 3.2, 8.0));
        scene.edit_node(fill).set_position(2.4, 1.8, -2.2);

        let camera = scene.add_camera(Camera::new_perspective(46.0, 16.0 / 9.0, 0.05));
        scene
            .edit_node(camera)
            .set_position_vec(CAMERA_HOME)
            .look_at(CAMERA_TARGET);
        scene.active_camera = Some(camera);

        let mut controls = OrbitControls::new(CAMERA_HOME, CAMERA_TARGET);
        controls.min_distance = 2.0;
        controls.max_distance = 12.0;

        Self {
            controls,
            fps_counter: FpsCounter::new(),
            lego_asset,
            asset_ready: false,
            asset_failed: false,
        }
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        if !self.asset_ready
            && !self.asset_failed
            && engine.assets.gaussian_assets.get(self.lego_asset).is_some()
        {
            self.asset_ready = true;
            log::info!("Bundled LEGO Gaussian asset is ready");
        }
        if !self.asset_ready
            && !self.asset_failed
            && let Some(error) = engine.assets.gaussian_assets.get_error(self.lego_asset)
        {
            self.asset_failed = true;
            log::error!("Failed to load bundled LEGO Gaussian asset: {error}");
        }

        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            self.controls
                .update(transform, &engine.input, camera.fov(), frame.dt);
        });

        if let Some(fps) = self.fps_counter.update() {
            let state = if self.asset_ready {
                "ready"
            } else if self.asset_failed {
                "load failed"
            } else {
                "loading"
            };
            window.set_title(&format!(
                "3DGS LEGO Lighting & Shadows | {state} | FPS: {fps:.1}"
            ));
        }
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Myth Engine — 3DGS LEGO Lighting & Shadows")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: true,
            ..Default::default()
        })
        .run::<GaussianLegoLightingDemo>()
}
