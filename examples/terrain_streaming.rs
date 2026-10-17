//! Native terrain streaming walkthrough and reproducible GPU validation.
//!
//! cargo run -p myth_terrain --bin myth-terrain -- fixture output/terrain-fixture
//! cargo run --example terrain_streaming --features terrain -- output/terrain-fixture/cooked.myth-terrain --validate --output output/terrain-native
//! Add --headless for an offscreen run; omit --validate for an interactive orbit view.

use myth::assets::terrain::{TerrainStreamManager, TerrainStreamStats};
use myth::prelude::*;
use myth::render::core::{FrameReadbackPixelFormat, FrameReadbackRequestId};
use myth::scene::TerrainInstance;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Clone)]
struct Options {
    root: PathBuf,
    output: PathBuf,
    headless: bool,
    validate: bool,
}
fn options() -> Options {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let root = args.first().filter(|arg| !arg.starts_with('-')).expect("usage: terrain_streaming <cooked.myth-terrain> [--headless] [--validate] [--output directory]");
    let output = args
        .iter()
        .position(|arg| arg == "--output")
        .map(|i| PathBuf::from(args.get(i + 1).expect("output directory")))
        .unwrap_or_else(|| PathBuf::from("output/terrain-streaming"));
    Options {
        root: root.into(),
        output,
        headless: args.iter().any(|arg| arg == "--headless"),
        validate: args.iter().any(|arg| arg == "--validate"),
    }
}

const PHASES: [&str; 6] = [
    "overview",
    "near-left",
    "near-right",
    "four-tile-corner",
    "far-unloaded",
    "instance-removed",
];
const FAR_PHASE: usize = 4;
const REMOVED_PHASE: usize = 5;

#[derive(Serialize)]
struct Observation {
    phase: String,
    engine_frame: u64,
    active_pages: Vec<serde_json::Value>,
    image_size: [u32; 2],
    readback_pixel_format: String,
    stats: TerrainStreamStats,
    gpu_geometry_count: usize,
    gpu_geometry_buffer_bytes: u64,
    image_sha256: String,
    image: String,
}

struct Demo {
    options: Options,
    manager: TerrainStreamManager,
    owner: NodeHandle,
    camera: NodeHandle,
    center: Vec3,
    extent: [f32; 2],
    phase: usize,
    phase_started: Instant,
    settled_frames: u32,
    capture: Option<FrameReadbackRequestId>,
    observations: Vec<Observation>,
    source_root: std::sync::Arc<myth::terrain::Root>,
    done: bool,
    controls: OrbitControls,
}

impl Demo {
    fn create(engine: &mut Engine) -> Self {
        // This historical P2 example deliberately exercises its Scene-Mesh
        // adapter. The P4 renderer-owned path is demonstrated by terrain_world.
        engine
            .renderer
            .set_terrain_config(myth::render::TerrainRenderConfig {
                enabled: false,
                ..Default::default()
            })
            .unwrap();
        let options = options();
        std::fs::create_dir_all(&options.output).expect("output directory");
        let terrain = engine
            .assets
            .load_terrain(&options.root)
            .expect("terrain root");
        let root = engine.assets.terrains.get(terrain).unwrap().root.clone();
        let n = i64::from(root.grid.tile_cells);
        let origin = [
            root.base_tile_bounds.min_x * n,
            root.base_tile_bounds.min_z * n,
        ];
        let extent = [
            ((root.base_tile_bounds.max_x_exclusive - root.base_tile_bounds.min_x) * n) as f32
                * root.grid.cell_size_m[0] as f32,
            ((root.base_tile_bounds.max_z_exclusive - root.base_tile_bounds.min_z) * n) as f32
                * root.grid.cell_size_m[1] as f32,
        ];
        let center = Vec3::new(extent[0] * 0.5, 1.0, extent[1] * 0.5);
        let scene = engine.scene_manager.create_active();
        let material = engine
            .assets
            .materials
            .add(PhysicalMaterial::new(Vec4::new(0.32, 0.56, 0.16, 1.0)));
        let mut instance = TerrainInstance::new(terrain);
        for layer in &root.layers {
            instance
                .material_bindings
                .insert(layer.material_slot.clone(), material);
        }
        let owner = scene.add_terrain_instance("Terrain", instance);
        let camera = scene.add_camera(Camera::new_perspective(50.0, 16.0 / 9.0, 0.1));
        scene.active_camera = Some(camera);
        let camera_position = center + Vec3::new(0.0, 62.0, 62.0);
        scene
            .edit_node(camera)
            .set_position_vec(camera_position)
            .look_at(center);
        // Blue geometry below the terrain makes holes visible independently of
        // terrain coverage. The box provides an occlusion/shadow reference.
        let water = scene.spawn_plane(
            extent[0],
            extent[1],
            UnlitMaterial::new(Vec4::new(0.05, 0.2, 0.65, 1.0)).with_side(Side::Double),
            &engine.assets,
        );
        scene
            .edit_node(water)
            .set_position(center.x, -3.0, center.z)
            .set_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2));
        let object = scene.spawn_box(
            4.0,
            7.0,
            4.0,
            PhysicalMaterial::new(Vec4::new(0.85, 0.3, 0.08, 1.0)),
            &engine.assets,
        );
        scene
            .edit_node(object)
            .set_position(center.x - 9.0, 5.0, center.z)
            .set_shadows(true, true);
        let mut sun = Light::new_directional(Vec3::ONE, 4.0);
        sun.cast_shadows = true;
        let sun = scene.add_light(sun);
        scene
            .edit_node(sun)
            .set_position(center.x - 40.0, 60.0, center.z + 30.0)
            .look_at(center);
        let mut manager = TerrainStreamManager::new(&engine.assets, owner, origin, 0.0);
        let debug_materials = [
            Vec4::new(0.32, 0.56, 0.16, 1.0),
            Vec4::new(0.65, 0.46, 0.18, 1.0),
            Vec4::new(0.31, 0.38, 0.5, 1.0),
        ]
        .into_iter()
        .map(|color| engine.assets.materials.add(PhysicalMaterial::new(color)))
        .collect();
        manager.set_debug_materials(debug_materials);
        Self {
            options,
            manager,
            owner,
            camera,
            center,
            extent,
            phase: 0,
            phase_started: Instant::now(),
            settled_frames: 0,
            capture: None,
            observations: Vec::new(),
            source_root: root,
            done: false,
            controls: OrbitControls::new(camera_position, center),
        }
    }

    fn advance(&mut self, engine: &mut Engine) {
        self.phase += 1;
        self.phase_started = Instant::now();
        self.settled_frames = 0;
        if self.phase == REMOVED_PHASE {
            engine
                .scene_manager
                .active_scene_mut()
                .unwrap()
                .remove_node(self.owner);
        }
        if self.phase == PHASES.len() {
            let observations = &self.observations;
            assert_eq!(observations.len(), PHASES.len());
            let near_bytes = observations[1..FAR_PHASE]
                .iter()
                .map(|o| o.stats.cpu_page_bytes)
                .max()
                .unwrap();
            assert!(
                near_bytes > observations[FAR_PHASE].stats.cpu_page_bytes,
                "fine CPU pages were not released"
            );
            assert!(
                observations[1..FAR_PHASE]
                    .iter()
                    .map(|o| o.gpu_geometry_buffer_bytes)
                    .max()
                    .unwrap()
                    > observations[FAR_PHASE].gpu_geometry_buffer_bytes,
                "fine GPU geometry cache did not shrink"
            );
            assert_eq!(observations[REMOVED_PHASE].stats.cpu_page_bytes, 0);
            assert!(
                observations[REMOVED_PHASE].gpu_geometry_buffer_bytes
                    < observations[FAR_PHASE].gpu_geometry_buffer_bytes
            );
            assert!(observations[FAR_PHASE].stats.unloaded_pages > 0);
            assert_ne!(observations[0].image_sha256, observations[1].image_sha256);
            assert_ne!(
                observations[FAR_PHASE].image_sha256, observations[REMOVED_PHASE].image_sha256,
                "same-camera removal did not change the terrain image"
            );
            std::fs::write(self.options.output.join("validation.json"), serde_json::to_vec_pretty(&serde_json::json!({
                "mode": if self.options.headless { "headless" } else { "native-winit" },
                "source": self.options.root, "source_root": self.source_root.as_ref(),
                "render_path": format!("{:?}", engine.renderer.render_path()),
                "gpu_driven": format!("{:?}", engine.renderer.settings().gpu_driven),
                "build": if cfg!(debug_assertions) { "debug" } else { "release" },
                "observations": observations,
                "checks": { "cpu_unload": true, "gpu_cache_unload": true, "instance_cleanup": true },
                "limits": "P2 prototype: fixed origin, single material, whole-cut publication; P4 seams/budgets not implemented"
            })).unwrap()).unwrap();
            println!(
                "Terrain P2 validation passed: {}",
                self.options.output.display()
            );
            self.done = true;
        }
    }

    fn update_scene(&mut self, engine: &mut Engine, dt: f32) {
        if self.done {
            return;
        }
        let scripted = self.options.validate || self.options.headless;
        if scripted {
            assert!(
                self.phase_started.elapsed() < Duration::from_secs(60),
                "terrain phase timed out: {:?}",
                self.manager.stats()
            );
        }
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        let (position, radius) = if scripted {
            match self.phase {
                0 => (self.center + Vec3::new(0.0, 62.0, 62.0), -1.0),
                1 => (
                    Vec3::new(self.extent[0] * 0.125, 48.0, self.extent[1] * 0.375),
                    12.0,
                ),
                2 => (
                    Vec3::new(self.extent[0] * 0.875, 48.0, self.extent[1] * 0.375),
                    12.0,
                ),
                3 => (
                    Vec3::new(self.center.x - 1.0, 55.0, self.center.z - 1.0),
                    12.0,
                ),
                _ => (self.center + Vec3::new(160.0, 160.0, 160.0), 12.0),
            }
        } else {
            scene.edit_main_camera_bundle(|transform, camera| {
                self.controls
                    .update(transform, &engine.input, camera.fov(), dt);
            });
            (scene.node(self.camera).unwrap().transform.position, 24.0)
        };
        if scripted {
            scene
                .edit_node(self.camera)
                .set_position_vec(position)
                .look_at(self.center);
        }
        self.manager
            .update(
                scene,
                [f64::from(position.x), f64::from(position.z)],
                radius,
            )
            .expect("terrain stream update");
        if self.manager.is_settled() || self.phase == REMOVED_PHASE {
            self.settled_frames += 1;
        } else {
            self.settled_frames = 0;
        }
    }

    fn render_frame(&mut self, engine: &mut Engine) {
        if self.done {
            return;
        }
        let scripted = self.options.validate || self.options.headless;
        let hold = if self.options.headless {
            Duration::ZERO
        } else {
            Duration::from_secs(2)
        };
        if scripted
            && self.capture.is_none()
            && self.settled_frames >= 8
            && self.phase_started.elapsed() >= hold
        {
            self.capture = Some(engine.request_frame_readback().expect("capture request"));
        }
        assert!(engine.render_active_scene(), "terrain frame render failed");
        engine.poll_device();
        if let Some(request) = self.capture {
            if let Some(mut frame) = engine
                .try_take_frame_readback(request)
                .expect("frame capture")
            {
                // Native surfaces commonly return BGRA; PNG expects RGBA.
                // Interpret the declared readback format before saving/hashing.
                if frame.pixel_format == FrameReadbackPixelFormat::Bgra8 {
                    for pixel in frame.pixels.chunks_exact_mut(4) {
                        pixel.swap(0, 2);
                    }
                }
                let path = self
                    .options
                    .output
                    .join(format!("{:02}-{}.png", self.phase, PHASES[self.phase]));
                image::save_buffer(
                    &path,
                    &frame.pixels,
                    frame.width,
                    frame.height,
                    image::ColorType::Rgba8,
                )
                .expect("save capture");
                let (gpu_geometry_count, gpu_geometry_buffer_bytes) = engine
                    .renderer
                    .resource_manager()
                    .unwrap()
                    .geometry_cache_stats();
                let observation = Observation {
                    phase: PHASES[self.phase].into(),
                    engine_frame: engine.frame_count(),
                    active_pages: self.manager.active_pages().into_iter().map(|page| {
                        serde_json::json!({ "lod": page.lod, "x": page.x.to_string(), "z": page.z.to_string() })
                    }).collect(),
                    image_size: [frame.width, frame.height],
                    readback_pixel_format: format!("{:?}", frame.pixel_format),
                    stats: self.manager.stats(),
                    gpu_geometry_count,
                    gpu_geometry_buffer_bytes,
                    image_sha256: format!("{:x}", Sha256::digest(&frame.pixels)),
                    image: path.display().to_string(),
                };
                println!("{}", serde_json::to_string(&observation).unwrap());
                self.observations.push(observation);
                self.capture = None;
                self.advance(engine);
            }
        }
    }
}

impl AppHandler for Demo {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        Self::create(engine)
    }
    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.update_scene(engine, frame.dt);
        let stats = self.manager.stats();
        window.set_title(&format!(
            "Myth Terrain | {} | {} pages | CPU {} KiB | I/O {} KiB",
            PHASES[self.phase.min(REMOVED_PHASE)],
            stats.active_pages,
            stats.cpu_page_bytes / 1024,
            stats.io.bytes_read / 1024
        ));
    }
    fn render(&mut self, engine: &mut Engine, _: &dyn Window) {
        self.render_frame(engine);
    }
    fn should_exit(&self) -> bool {
        self.done
    }
}

fn main() -> myth::Result<()> {
    env_logger::init();
    if options().headless {
        let mut engine = Engine::default();
        pollster::block_on(engine.init_headless(960, 600, None))?;
        let mut demo = Demo::create(&mut engine);
        while !demo.done {
            demo.update_scene(&mut engine, 1.0 / 60.0);
            engine.update(1.0 / 60.0);
            demo.render_frame(&mut engine);
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    } else {
        App::new()
            .with_title("Myth Terrain Streaming")
            .run::<Demo>()
    }
}
