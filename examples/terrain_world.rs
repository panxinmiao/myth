//! P3-P5 fixed-camera terrain validation. Run with --headless, --basic,
//! --high-address and --output <directory>; omit --headless for a native window.
use myth::app::{
    StreamedWalkAdvance, TerrainWalkSession, WalkCommand, WalkControls, rebase_terrain_world,
};
use myth::prelude::*;
use myth::render::core::{FrameReadbackPixelFormat, FrameReadbackRequestId};
use myth::render::{RenderPath, TerrainRenderConfig, TerrainRenderStats};
use myth::resources::{ColorSpace, Image, ImageDimension, PixelFormat, Texture};
use myth::scene::{TerrainInstance, WorldMarker, WorldMarkerBatch, WorldOrigin};
use myth::terrain::{
    Layer,
    cook::{CookRecipe, PublishFault, cook, fixture_input, import_samples, publish},
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Clone)]
struct Options {
    output: PathBuf,
    headless: bool,
    basic: bool,
    high: bool,
}
fn options() -> Options {
    let args: Vec<_> = std::env::args().collect();
    let output = args
        .iter()
        .position(|arg| arg == "--output")
        .map(|i| PathBuf::from(args.get(i + 1).expect("output directory")))
        .unwrap_or_else(|| PathBuf::from("output/terrain-world"));
    Options {
        output,
        headless: args.iter().any(|a| a == "--headless"),
        basic: args.iter().any(|a| a == "--basic"),
        high: args.iter().any(|a| a == "--high-address"),
    }
}

fn fixture(options: &Options) -> PathBuf {
    let mut input = fixture_input(false);
    input.tile_origin = if options.high {
        [-1_000_000_004, 999_999_996]
    } else {
        [-4, -4]
    };
    input.tile_count = [8, 8];
    input.layers = [
        (41, "grass", 4.0),
        (7, "sand", 8.0),
        (99, "stone", 4.0),
        (13, "path", 2.0),
    ]
    .into_iter()
    .map(|(id, name, period)| Layer {
        id,
        name: name.into(),
        material_slot: name.into(),
        uv_period_m: [period, period],
    })
    .collect();
    input.heights_m = (0..257)
        .flat_map(|z| {
            (0..257).map(move |x| {
                let x = x as f64;
                let z = z as f64;
                4.0 + 3.0 * (x * 0.037).sin() * (z * 0.031).cos() + 0.012 * x + 0.006 * z
            })
        })
        .collect();
    input.coverage = (0..256)
        .flat_map(|z| {
            (0..256).map(move |x| u8::from((92..100).contains(&x) && (92..100).contains(&z)))
        })
        .collect();
    let side = 513usize;
    input.weights = vec![0; side * side * 4];
    for z in 0..side {
        for x in 0..side {
            let xm = x as f64 * 0.5;
            let zm = z as f64 * 0.5;
            // Half-metre weight edge over an unchanged metre geometry lattice.
            let sand = ((xm - (80.25 + (zm * 0.05).sin() * 2.0)) / 0.75).clamp(0.0, 1.0) * 0.65;
            let stone = (((xm * 0.031).sin() * (zm * 0.033).cos() + 0.3) * 0.35).clamp(0.0, 0.3);
            let path = (1.0 - ((zm - 126.25) / 1.25).abs()).clamp(0.0, 1.0) * 0.85;
            let fractions = [
                (1.0 - sand - stone) * (1.0 - path),
                sand * (1.0 - path),
                stone * (1.0 - path),
                path,
            ];
            let mut remaining = 255u16;
            for layer in 0..4 {
                let value = if layer == 3 {
                    remaining as u8
                } else {
                    ((fractions[layer] * 255.0).round() as u16).min(remaining) as u8
                };
                input.weights[layer * side * side + z * side + x] = value;
                remaining -= u16::from(value);
            }
        }
    }
    let directory = options.output.join("fixture");
    std::fs::create_dir_all(&directory).unwrap();
    let mut source = import_samples(&input).expect("terrain source");
    publish(
        &mut source,
        &directory.join("source.myth-terrain"),
        3,
        PublishFault::None,
    )
    .expect("publish source");
    let mut cooked = cook(
        &source,
        &CookRecipe {
            max_lod: 3,
            ..Default::default()
        },
    )
    .expect("terrain cook");
    let root = directory.join("world.myth-terrain");
    publish(&mut cooked, &root, 3, PublishFault::None).expect("publish terrain");
    root
}

fn texture(assets: &AssetServer, color: ColorSpace, normal: bool) -> TextureHandle {
    let mut bytes = Vec::new();
    for z in 0..32 {
        for x in 0..32 {
            if normal {
                let nx = (128.0 + 18.0 * (x as f32 * 0.8).sin()) as u8;
                let ny = (128.0 + 18.0 * (z as f32 * 0.8).sin()) as u8;
                bytes.extend_from_slice(&[nx, ny, 252, 255]);
            } else {
                let value = if (x / 8 + z / 8) % 2 == 0 { 220 } else { 170 };
                bytes.extend_from_slice(&[value, value, value, 255]);
            }
        }
    }
    let image = assets.images.add(Image::new(
        32,
        32,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(bytes),
    ));
    let mut texture = Texture::new_2d(Some("terrain world detail"), image);
    texture.color_space = color;
    assets.textures.add(texture)
}

const PHASES: [&str; 8] = [
    "overview",
    "near-weight-edge",
    "mixed-lod",
    "walk-four-tile-corner",
    "before-rebase",
    "after-rebase",
    "far-unloaded",
    "removed",
];
#[derive(Serialize)]
struct Observation {
    phase: String,
    stats: TerrainRenderStats,
    author_meshes: usize,
    image: String,
    image_sha256: String,
    size: [u32; 2],
    character_eye: [f32; 3],
    collision_pages: usize,
    origin_cells: [i64; 2],
    origin_epoch: u64,
}
struct Demo {
    options: Options,
    owner: NodeHandle,
    camera: NodeHandle,
    character: NodeHandle,
    origin: [i64; 2],
    shift: Vec3,
    phase: usize,
    phase_started: Instant,
    settled: u32,
    capture: Option<FrameReadbackRequestId>,
    observations: Vec<Observation>,
    done: bool,
    walk: TerrainWalkSession,
    controls: WalkControls,
    walk_steps: u32,
    spawned: bool,
    config: TerrainRenderConfig,
    root_revision: String,
}
impl Demo {
    fn create(engine: &mut Engine) -> Self {
        let options = options();
        std::fs::create_dir_all(&options.output).unwrap();
        engine.renderer.set_render_path(if options.basic {
            RenderPath::BasicForward
        } else {
            RenderPath::HighFidelity
        });
        let path = fixture(&options);
        let terrain = engine.assets.load_terrain(path).expect("terrain root");
        let root = engine.assets.terrains.get(terrain).unwrap().root.clone();
        let origin = [
            root.base_tile_bounds.min_x * 32,
            root.base_tile_bounds.min_z * 32,
        ];
        let albedo = texture(&engine.assets, ColorSpace::Srgb, false);
        let normal = texture(&engine.assets, ColorSpace::Linear, true);
        let mut instance = TerrainInstance::new(terrain);
        for (name, color, roughness) in [
            ("grass", Vec4::new(0.18, 0.45, 0.08, 1.0), 0.92),
            ("sand", Vec4::new(0.78, 0.59, 0.27, 1.0), 0.86),
            ("stone", Vec4::new(0.27, 0.32, 0.37, 1.0), 0.55),
            ("path", Vec4::new(0.35, 0.12, 0.05, 1.0), 0.8),
        ] {
            let material = engine.assets.materials.add(
                PhysicalMaterial::new(color)
                    .with_roughness(roughness)
                    .with_map(albedo)
                    .with_normal_map(normal),
            );
            instance.material_bindings.insert(name.into(), material);
        }
        let scene = engine.scene_manager.create_active();
        scene
            .set_initial_world_origin(WorldOrigin {
                base_cells: origin,
                ..Default::default()
            })
            .unwrap();
        let owner = scene.add_terrain_instance("Terrain world", instance);
        let camera = scene.add_camera(Camera::new_perspective(50.0, 1.6, 0.1));
        scene.active_camera = Some(camera);
        let under = scene.spawn_plane(
            256.0,
            256.0,
            UnlitMaterial::new(Vec4::new(0.03, 0.15, 0.48, 1.0)).with_side(Side::Double),
            &engine.assets,
        );
        scene
            .edit_node(under)
            .set_position(128.0, -2.0, 128.0)
            .set_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2));
        let object = scene.spawn_box(
            3.0,
            8.0,
            3.0,
            PhysicalMaterial::new(Vec4::new(0.85, 0.22, 0.07, 1.0)),
            &engine.assets,
        );
        scene
            .edit_node(object)
            .set_position(70.0, 8.0, 108.0)
            .set_shadows(true, true);
        let character = scene.spawn_box(
            0.45,
            1.7,
            0.45,
            PhysicalMaterial::new(Vec4::new(0.95, 0.05, 0.02, 1.0)),
            &engine.assets,
        );
        scene
            .edit_node(character)
            .set_position(123.0, 8.0, 123.0)
            .set_shadows(true, true);
        let mut light = Light::new_directional(Vec3::ONE, 4.0);
        light.cast_shadows = true;
        let sun = scene.add_light(light);
        scene
            .edit_node(sun)
            .set_position(50.0, 150.0, 180.0)
            .look_at(Vec3::new(128.0, 0.0, 128.0));
        scene.replace_world_marker_batches(vec![WorldMarkerBatch {
            markers: vec![WorldMarker::new(
                42,
                Vec3::new(70.0, 13.0, 108.0),
                Vec2::splat(14.0),
            )],
            ..Default::default()
        }]);
        let eye = Vec3::new(123.0, 15.0, 123.0);
        let controls = WalkControls::new(eye, eye + Vec3::new(1.0, 0.0, 1.0));
        let walk = TerrainWalkSession::new(&engine.assets, owner, origin, 0.0);
        let mut config = TerrainRenderConfig::default();
        // Keep material detail one level finer than the geometric cut where
        // possible; the runtime requests only the additional WGHT payloads.
        config.runtime.material_lod_bias = 1;
        engine.renderer.set_terrain_config(config.clone()).unwrap();
        Self {
            options,
            owner,
            camera,
            character,
            origin,
            shift: Vec3::ZERO,
            phase: 0,
            phase_started: Instant::now(),
            settled: 0,
            capture: None,
            observations: Vec::new(),
            done: false,
            walk,
            controls,
            walk_steps: 0,
            spawned: false,
            config,
            root_revision: root.revision_id.clone(),
        }
    }
    fn update_scene(&mut self, engine: &mut Engine) {
        if self.done {
            return;
        }
        assert!(
            self.phase_started.elapsed() < Duration::from_secs(180),
            "phase {} timed out: {:?}",
            PHASES[self.phase],
            engine.renderer.terrain_stats()
        );
        let (eye, target, radius, error) = match self.phase {
            0 => (
                Vec3::new(128.0, 230.0, 360.0),
                Vec3::new(128.0, 4.0, 128.0),
                0.0,
                20.0,
            ),
            1 => (
                Vec3::new(80.0, 12.0, 94.0),
                Vec3::new(80.0, 5.0, 80.0),
                24.0,
                2.0,
            ),
            2 => (
                Vec3::new(165.0, 50.0, 170.0),
                Vec3::new(128.0, 4.0, 128.0),
                16.0,
                3.0,
            ),
            3 => (
                Vec3::new(127.0, 22.0, 145.0),
                Vec3::new(128.0, 6.0, 128.0),
                24.0,
                2.0,
            ),
            4 | 5 => (
                Vec3::new(80.0, 30.0, 110.0),
                Vec3::new(80.0, 4.0, 80.0),
                24.0,
                2.0,
            ),
            _ => (
                Vec3::new(128.0, 300.0, 500.0),
                Vec3::new(128.0, 4.0, 128.0),
                0.0,
                32.0,
            ),
        };
        self.config.camera_focus.load_radius_m = radius;
        self.config.camera_focus.unload_radius_m = radius + 8.0;
        self.config.camera_focus.max_error_pixels = error;
        engine
            .renderer
            .set_terrain_config(self.config.clone())
            .unwrap();
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene
            .edit_node(self.camera)
            .set_position_vec(eye - self.shift)
            .look_at(target - self.shift);
        if self.phase == 3 {
            if !self.spawned {
                self.spawned = self
                    .walk
                    .spawn(
                        scene,
                        &mut self.controls,
                        &[],
                        &[Vec3::new(123.0, 15.0, 123.0)],
                        20.0,
                        1,
                    )
                    .unwrap()
                    .is_some();
            }
            if self.spawned {
                for _ in 0..4 {
                    if self.walk_steps >= 330 {
                        break;
                    }
                    match self
                        .walk
                        .advance(
                            scene,
                            &mut self.controls,
                            &[],
                            WalkCommand {
                                movement: Vec2::Y,
                                ..Default::default()
                            },
                            1.0 / 60.0,
                        )
                        .unwrap()
                    {
                        StreamedWalkAdvance::Ready(_) => self.walk_steps += 1,
                        StreamedWalkAdvance::Pending => break,
                    }
                }
                scene
                    .edit_node(self.character)
                    .set_position_vec(self.controls.eye_position() - Vec3::Y * 0.65);
            }
        }
        let stats = engine.renderer.terrain_stats();
        assert!(
            stats.last_error.is_none(),
            "terrain world phase {} failed: {stats:?}",
            PHASES[self.phase]
        );
        if stats.is_settled
            && (self.phase != 3 || self.walk_steps >= 330)
            && stats.retired_gpu_bytes == 0
        {
            self.settled += 1;
        } else {
            self.settled = 0;
        }
    }
    fn render_frame(&mut self, engine: &mut Engine) {
        if self.done {
            return;
        }
        let hold = if self.options.headless {
            Duration::ZERO
        } else {
            Duration::from_secs(2)
        };
        if self.capture.is_none() && self.settled >= 24 && self.phase_started.elapsed() >= hold {
            self.capture = Some(engine.request_frame_readback().unwrap());
        }
        assert!(engine.render_active_scene(), "terrain world render failed");
        engine.poll_device();
        if let Some(request) = self.capture {
            if let Some(mut frame) = engine.try_take_frame_readback(request).unwrap() {
                if frame.pixel_format == FrameReadbackPixelFormat::Bgra8 {
                    for p in frame.pixels.chunks_exact_mut(4) {
                        p.swap(0, 2);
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
                .unwrap();
                let scene = engine.scene_manager.active_scene().unwrap();
                let origin = scene.world_origin();
                let observation = Observation {
                    phase: PHASES[self.phase].into(),
                    stats: engine.renderer.terrain_stats(),
                    author_meshes: scene.meshes.len(),
                    image: path.display().to_string(),
                    image_sha256: format!("{:x}", Sha256::digest(&frame.pixels)),
                    size: [frame.width, frame.height],
                    character_eye: self.controls.eye_position().to_array(),
                    collision_pages: self.walk.collision().stats().resident_pages,
                    origin_cells: origin.base_cells,
                    origin_epoch: origin.epoch,
                };
                println!(
                    "Terrain {}: {} pages, LOD {:?}, GPU geometry {} B, textures {} B, origin epoch {}",
                    observation.phase,
                    observation.stats.active_pages,
                    observation.stats.active_lods,
                    observation.stats.active_gpu_bytes,
                    observation.stats.active_texture_bytes,
                    observation.origin_epoch,
                );
                self.observations.push(observation);
                self.capture = None;
                self.phase += 1;
                self.settled = 0;
                self.phase_started = Instant::now();
                if self.phase == 5 {
                    let scene = engine.scene_manager.active_scene_mut().unwrap();
                    rebase_terrain_world(
                        scene,
                        &mut [&mut self.controls],
                        &mut [&mut self.walk],
                        &mut [],
                        [self.origin[0] + 64, self.origin[1] + 32],
                        8.0,
                    )
                    .unwrap();
                    self.shift = Vec3::new(64.0, 8.0, 32.0);
                }
                if self.phase == 7 {
                    engine
                        .scene_manager
                        .active_scene_mut()
                        .unwrap()
                        .remove_node(self.owner);
                }
                if self.phase == PHASES.len() {
                    self.finish(engine);
                }
            }
        }
    }
    fn finish(&mut self, engine: &Engine) {
        assert_eq!(self.observations.len(), 8);
        assert!(
            self.observations.iter().all(|o| o.author_meshes == 3),
            "terrain wrote temporary Scene Meshes"
        );
        assert_eq!(self.observations[7].stats.active_pages, 0);
        let removed = &self.observations[7].stats;
        assert_eq!(
            removed.active_gpu_bytes + removed.staged_gpu_bytes + removed.retired_gpu_bytes,
            0
        );
        assert_eq!(
            removed.active_texture_bytes
                + removed.staged_texture_bytes
                + removed.retired_texture_bytes
                + removed.gpu_material_bytes,
            0
        );
        assert_eq!(
            self.observations[4].stats.runtime[0].read_bytes,
            self.observations[5].stats.runtime[0].read_bytes,
            "rebasing reread unchanged terrain pages"
        );
        assert!(
            self.observations[3].character_eye[0] > 128.0
                && self.observations[3].character_eye[2] > 128.0,
            "character did not cross four-tile corner"
        );
        let max_pages = self.observations[1..6]
            .iter()
            .map(|o| o.stats.active_pages)
            .max()
            .unwrap();
        assert!(
            max_pages > self.observations[6].stats.active_pages,
            "moving away did not release fine terrain"
        );
        std::fs::write(self.options.output.join("validation.json"),serde_json::to_vec_pretty(&serde_json::json!({
            "phase":"P3-P5","root_revision":self.root_revision,"render_path":format!("{:?}",engine.renderer.render_path()),
            "high_address":self.options.high,"headless":self.options.headless,"walk_ready_steps":self.walk_steps,
            "material_lod_bias":self.config.runtime.material_lod_bias,
            "observations":self.observations,"checks":{"renderer_owned_scene_mesh_count":true,"walk_four_tile_corner":true,"fine_unload":true,"instance_retired":true},
            "limits":"Four active PBR layers; translation-only standalone terrain roots; registered participants required for rebasing. GPU-driven Required is unsupported."
        })).unwrap()).unwrap();
        self.done = true;
        println!(
            "Terrain P3-P5 world completed: {}",
            self.options.output.display()
        );
    }
}
impl AppHandler for Demo {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        Self::create(engine)
    }
    fn update(&mut self, engine: &mut Engine, window: &dyn Window, _: &FrameState) {
        self.update_scene(engine);
        let stats = engine.renderer.terrain_stats();
        window.set_title(&format!(
            "Myth Terrain P3-P5 | {} | {} pages | GPU {} KiB",
            PHASES[self.phase.min(7)],
            stats.active_pages,
            stats.active_gpu_bytes / 1024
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
            demo.update_scene(&mut engine);
            engine.update(1.0 / 60.0);
            demo.render_frame(&mut engine);
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    } else {
        App::new().with_title("Myth Terrain World").run::<Demo>()
    }
}
