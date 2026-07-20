//! [gallery]
//! name = "3D Gaussian Splatting"
//! category = "Gaussian Splatting"
//! description = "Loads and renders a 3D Gaussian Splatting asset without UI overhead."
//! order = 500
//! features = ["3dgs", "gaussian-npz"]
//!

use myth::prelude::*;
use myth_dev_utils::FpsCounter;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

struct GaussianSplattingDemo {
    controls: OrbitControls,
    fps_counter: FpsCounter,
    external_cloud: Option<myth::GaussianCloudHandle>,
    external_cloud_framed: bool,
    external_load_error_reported: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn requested_gaussian_asset() -> Option<PathBuf> {
    let path = std::env::var_os("MYTH_GAUSSIAN_ASSET").map(PathBuf::from)?;
    Some(if path.is_dir() {
        path.join("lod-meta.json")
    } else {
        path
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn load_requested_gaussian_asset(assets: &AssetServer, path: &Path) -> myth::GaussianCloudHandle {
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();

    if filename.eq_ignore_ascii_case("lod-meta.json") || extension.eq_ignore_ascii_case("sog") {
        #[cfg(feature = "gaussian-sog")]
        {
            return assets.load_gaussian_sog(path.to_path_buf());
        }
        #[cfg(not(feature = "gaussian-sog"))]
        panic!("MYTH_GAUSSIAN_ASSET requires the gaussian-sog feature for '{filename}'");
    }

    if extension.eq_ignore_ascii_case("npz") {
        return assets.load_gaussian_npz(path.to_path_buf());
    }
    if extension.eq_ignore_ascii_case("ply") {
        return assets.load_gaussian_ply(path.to_path_buf());
    }
    if extension.eq_ignore_ascii_case("spz") {
        #[cfg(feature = "gaussian-spz")]
        {
            return assets.load_gaussian_spz(path.to_path_buf());
        }
        #[cfg(not(feature = "gaussian-spz"))]
        panic!("MYTH_GAUSSIAN_ASSET requires the gaussian-spz feature for '{filename}'");
    }

    panic!(
        "unsupported MYTH_GAUSSIAN_ASSET '{}'; expected .npz, .ply, .spz, .sog, lod-meta.json, or a Streamed SOG directory",
        path.display()
    );
}

impl AppHandler for GaussianSplattingDemo {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let scene = engine.scene_manager.create_active();

        #[cfg(not(target_arch = "wasm32"))]
        let requested_asset = requested_gaussian_asset();

        // Keep the gallery's original NPZ and transform as the default. A
        // runtime path is useful for format and performance validation without
        // adding an egui layer to this example.
        #[cfg(not(target_arch = "wasm32"))]
        let (cloud_handle, external_cloud) = if let Some(path) = requested_asset.as_deref() {
            let handle = load_requested_gaussian_asset(&engine.assets, path);
            (handle, Some(handle))
        } else {
            let npz_path = format!("{}3dgs/point_cloud.npz", ASSET_PATH);
            (engine.assets.load_gaussian_npz(npz_path), None)
        };
        #[cfg(target_arch = "wasm32")]
        let (cloud_handle, external_cloud) = {
            let npz_path = format!("{}3dgs/point_cloud.npz", ASSET_PATH);
            (engine.assets.load_gaussian_npz(npz_path), None)
        };
        let _cloud_node = scene.add_gaussian_cloud("gaussian_cloud", cloud_handle);

        if external_cloud.is_none() {
            scene.edit_node(_cloud_node).set_rotation_euler(
                std::f32::consts::FRAC_PI_2,
                0.0,
                std::f32::consts::FRAC_PI_2,
            );
        }

        // Camera — use the first camera from the training data as a starting view
        let camera_pos = Vec3::new(0.0, 2.0, 2.5);
        let target = Vec3::ZERO;

        let cam_node = scene.add_camera(Camera::new_perspective(45.0, 1280.0 / 720.0, 0.1));
        scene
            .edit_node(cam_node)
            .set_position(camera_pos.x, camera_pos.y, camera_pos.z)
            .look_at(target);
        scene.active_camera = Some(cam_node);

        Self {
            controls: OrbitControls::new(camera_pos, target),
            fps_counter: FpsCounter::new(),
            external_cloud,
            external_cloud_framed: false,
            external_load_error_reported: false,
        }
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        let external_frame = self.external_cloud.and_then(|handle| {
            (!self.external_cloud_framed)
                .then(|| engine.assets.gaussian_clouds.get(handle))
                .flatten()
                .map(|asset| {
                    let source_center = asset.center();
                    let target = Vec3::new(source_center.x, -source_center.y, -source_center.z);
                    let radius = asset.scene_extent().max(0.1);
                    let camera_position = target + Vec3::new(0.0, radius * 0.15, radius * 2.8);
                    (camera_position, target)
                })
        });

        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            if let Some((camera_position, target)) = external_frame {
                if let Some(camera_node) = scene.active_camera {
                    scene
                        .edit_node(camera_node)
                        .set_position(camera_position.x, camera_position.y, camera_position.z)
                        .look_at(target);
                    self.controls = OrbitControls::new(camera_position, target);
                    self.external_cloud_framed = true;
                }
            }

            let _ = scene.edit_main_camera_bundle(|transform, camera| {
                self.controls
                    .update(transform, &engine.input, camera.fov(), frame.dt);
            });
        }

        if !self.external_load_error_reported
            && let Some(handle) = self.external_cloud
            && let Some(error) = engine.assets.gaussian_clouds.get_error(handle)
        {
            log::error!("Gaussian cloud load failed: {error}");
            self.external_load_error_reported = true;
        }

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!("3D Gaussian Splatting | FPS: {:.2}", fps));
        }

        // if frame.frame_count == 10 {
        //     if let Some(dump) = engine.renderer.dump_graph_mermaid() {
        //         println!("{}", dump);
        //     }
        // }
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Myth Engine — 3D Gaussian Splatting")
        .with_settings(RendererSettings {
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianSplattingDemo>()
}
