//! Cedar Crossing: a photographed-material terrain showcase with independent
//! heightfield, vegetation and river/bridge streams. See docs/zh/guide/terrain-showcase.md.
//! --assets CACHE --output FOLDER [--headless|--capture] [--camera 0|1|2]
//! Interactive: right mouse look, WASD fly, Q/E down/up, Shift sprint, 1/2/3 views.
#[path = "terrain_showcase_support/haze.rs"]
mod haze;
#[path = "terrain_showcase_support/mod.rs"]
mod world;
use myth::prelude::*;
use myth::render::core::{FrameReadbackPixelFormat, FrameReadbackRequestId};
use myth::render::{RenderPath, TerrainRenderConfig};
use myth::resources::{Attribute, ImageDimension, Key, MouseButton, PixelFormat, VertexFormat};
use myth::scene::{TerrainContentPrototypeBinding, TerrainInstance, WorldOrigin};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Clone)]
struct Options {
    assets: PathBuf,
    output: PathBuf,
    headless: bool,
    capture: bool,
    camera: usize,
}
fn options() -> Options {
    let args: Vec<_> = std::env::args().collect();
    let value = |key: &str| {
        args.iter()
            .position(|s| s == key)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let headless = args.iter().any(|s| s == "--headless");
    let assets: PathBuf = value("--assets")
        .or_else(|| std::env::var("MYTH_TERRAIN_SHOWCASE_ASSETS").ok())
        .map(PathBuf::from)
        .unwrap_or_else(|| ".local-showcase/terrain-assets".into());
    // Content prototype URIs are published into sidecars. Bind them to the
    // actual asset directory, not to the caller's working directory or the
    // eventual Save As destination of the editable terrain document.
    let assets = assets.canonicalize().unwrap_or_else(|error| {
        panic!(
            "Showcase asset directory {}: {error}. Run the fetch and prepare scripts first.",
            assets.display()
        )
    });
    Options {
        assets,
        output: value("--output")
            .map(PathBuf::from)
            .unwrap_or_else(|| "output/terrain-showcase".into()),
        headless,
        capture: headless || args.iter().any(|s| s == "--capture"),
        camera: value("--camera")
            .map(|s| s.parse::<usize>().expect("camera 0-2").min(2))
            .unwrap_or(0),
    }
}
const VIEWS: [(&str, [f32; 3], [f32; 3]); 3] = [
    ("cedar-crossing", [257., 8.5, 151.], [270., 11.8, 233.]),
    ("river-walk", [297., 8.7, 174.], [269., 10., 224.]),
    ("valley-overlook", [176., 72., 147.], [270., 20., 280.]),
];
fn physical(assets: &myth::assets::AssetServer, path: &Path, id: &str) -> MaterialHandle {
    let texture = |suffix: &str, color| {
        assets.load_texture(
            path.join("textures")
                .join(format!("{id}_{suffix}_2k.jpg"))
                .to_string_lossy()
                .as_ref(),
            color,
            true,
        )
    };
    let map = texture("diff", ColorSpace::Srgb);
    let normal = texture("nor_gl", ColorSpace::Linear);
    let arm = texture("arm", ColorSpace::Linear);
    let tint = match id {
        "leafy_grass" => Vec4::new(0.45, 0.73, 0.48, 1.),
        "aerial_rocks_02" => Vec4::new(0.38, 0.43, 0.46, 1.),
        "castle_wall_varriation" => Vec4::new(0.85, 0.86, 0.85, 1.),
        "rocky_gravel" => Vec4::new(0.45, 0.48, 0.44, 1.),
        _ => Vec4::new(0.40, 0.45, 0.38, 1.),
    };
    assets.materials.add(
        PhysicalMaterial::new(tint)
            .with_map(map)
            .with_normal_map(normal)
            .with_roughness_map(arm)
            .with_roughness(0.96),
    )
}
fn bridge_detail(scene: &mut Scene, assets: &myth::assets::AssetServer, stone: MaterialHandle) {
    // Ornament and silhouette surround the P8 streamed, collidable bridge deck.
    // Kept in the author scene deliberately: this example also demonstrates
    // terrain content composition with conventional reusable scene geometry.
    let center = world::river_x(world::BRIDGE_Z) as f32;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let mut quad = |points: [[f32; 3]; 4], axes: [usize; 2]| {
        let base = positions.len() as u32;
        let normal = (Vec3::from_array(points[1]) - Vec3::from_array(points[0]))
            .cross(Vec3::from_array(points[2]) - Vec3::from_array(points[0]))
            .normalize()
            .to_array();
        for point in points {
            positions.push(point);
            normals.push(normal);
            uvs.push([point[axes[0]] / 2., point[axes[1]] / 2.]);
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    for side in [-1., 1.] {
        let z0 = world::BRIDGE_Z as f32 + side * 2.75 - 0.425;
        let z1 = z0 + 0.85;
        for segment in 0..80 {
            let x0 = -19. + segment as f32 * 38. / 80.;
            let x1 = -19. + (segment + 1) as f32 * 38. / 80.;
            let arch = |x: f32| 5.7 + 6.4 * (1. - (x / 19.).powi(2)).max(0.).sqrt();
            let (y0, y1) = (arch(x0), arch(x1));
            let (x0, x1) = (center + x0, center + x1);
            quad(
                [[x0, y0, z1], [x1, y1, z1], [x1, 13.35, z1], [x0, 13.35, z1]],
                [0, 1],
            );
            quad(
                [[x0, y0, z0], [x0, 13.35, z0], [x1, 13.35, z0], [x1, y1, z0]],
                [0, 1],
            );
            quad(
                [[x0, y0, z0], [x1, y1, z0], [x1, y1, z1], [x0, y0, z1]],
                [0, 2],
            );
            quad(
                [
                    [x0, 13.35, z0],
                    [x0, 13.35, z1],
                    [x1, 13.35, z1],
                    [x1, 13.35, z0],
                ],
                [0, 2],
            );
        }
    }
    let mut arch = Geometry::new();
    arch.set_attribute(
        "position",
        Attribute::new_planar(&positions, VertexFormat::Float32x3),
    );
    arch.set_attribute(
        "normal",
        Attribute::new_planar(&normals, VertexFormat::Float32x3),
    );
    arch.set_attribute("uv", Attribute::new_planar(&uvs, VertexFormat::Float32x2));
    arch.set_indices_u32(&indices);
    let arch = scene.add_mesh(Mesh::new(assets.geometries.add(arch), stone));
    scene.edit_node(arch).set_shadows(true, true);
    for side in [-1., 1.] {
        for segment in 0..24 {
            let x = -19. + (segment as f32 + 0.5) * (38. / 24.);
            let cap = assets
                .geometries
                .add(Geometry::new_box(38. / 24. - 0.035, 0.8, 0.7));
            let node = scene.add_mesh(Mesh::new(cap, stone));
            scene.edit_node(node).set_shadows(true, true);
            scene.edit_node(node).set_position(
                center + x,
                13.8,
                world::BRIDGE_Z as f32 + side * 2.75,
            );
        }
    }
    for x in [-18.5, 18.5] {
        for z in [-2.75, 2.75] {
            let geometry = assets.geometries.add(Geometry::new_box(1.35, 1.35, 1.35));
            let node = scene.add_mesh(Mesh::new(geometry, stone));
            scene.edit_node(node).set_shadows(true, true);
            scene
                .edit_node(node)
                .set_position(center + x, 14.05, world::BRIDGE_Z as f32 + z);
        }
    }
}

fn water_normal(assets: &myth::assets::AssetServer) -> TextureHandle {
    // A periodic normal field for small river ripples, independent of the
    // photographed stone normals used by the terrain and bridge.
    let mut pixels = Vec::with_capacity(256 * 256 * 4);
    for y in 0..256 {
        for x in 0..256 {
            let u = x as f32 / 256. * std::f32::consts::TAU;
            let v = y as f32 / 256. * std::f32::consts::TAU;
            let mut dx = 0.;
            let mut dy = 0.;
            for (i, [kx, ky]) in [
                [1., 3.],
                [3., -2.],
                [-2., 5.],
                [6., 1.],
                [-4., -7.],
                [9., -5.],
                [11., 3.],
                [-3., 13.],
            ]
            .into_iter()
            .enumerate()
            {
                let amplitude = 0.022 / Vec2::new(kx, ky).length();
                let wave = (u * kx + v * ky + i as f32 * 2.39996).cos() * amplitude;
                dx += kx * wave;
                dy += ky * wave;
            }
            let normal = Vec3::new(-dx, -dy, 1.).normalize();
            pixels.extend(
                normal
                    .to_array()
                    .map(|n| ((n * 0.5 + 0.5) * 255.).round() as u8),
            );
            pixels.push(255);
        }
    }
    let image = assets.images.add(Image::new(
        256,
        256,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(pixels),
    ));
    let mut texture = Texture::new_2d(Some("Cedar river ripples"), image);
    texture.color_space = ColorSpace::Linear;
    texture.generate_mipmaps = true;
    assets.textures.add(texture)
}

struct Showcase {
    options: Options,
    camera: NodeHandle,
    pending: Option<TerrainInstance>,
    prefabs: Vec<(world::Model, PrefabHandle)>,
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    started: Instant,
    settled: u32,
    capture: Option<FrameReadbackRequestId>,
    observations: Vec<Value>,
    timings: Vec<f64>,
    last_timing: u64,
    phase: usize,
    done: bool,
    submitted_frames: u64,
    haze: myth::renderer::graph::core::TemplateFullscreenPass,
}
impl Showcase {
    fn create(engine: &mut Engine) -> Self {
        let options = options();
        let runtime: world::RuntimeAssets = serde_json::from_slice(&std::fs::read(options.assets.join("runtime.json")).expect("Missing showcase assets. Run fetch-terrain-showcase-assets.py and prepare-terrain-showcase-assets.py; see the showcase guide.")).unwrap();
        std::fs::create_dir_all(&options.output).unwrap();
        println!("Cedar Crossing | building 512 m terrain and independent content datasets");
        let path = world::build(
            &options.output.join("terrain"),
            &options.assets,
            &runtime.models,
        );
        engine.renderer.set_render_path(RenderPath::HighFidelity);
        let haze = haze::create(engine);
        #[cfg(feature = "rdg_bench_support")]
        engine.renderer.set_rdg_gpu_timing_sample_interval(1);
        let mut config = TerrainRenderConfig::default();
        config.camera_focus.load_radius_m = 350.;
        config.camera_focus.unload_radius_m = 420.;
        config.camera_focus.max_error_pixels = 2.;
        config.runtime.max_pages = 512;
        config.runtime.max_material_pages = 1024;
        // Four 2K photographed layers share the immutable layer arrays across
        // patches. Allow the first compilation's source + packed array peak.
        config.material_profile.max_preparation_bytes = 512 * 1024 * 1024;
        config.material_profile.max_page_texture_bytes = 256 * 1024 * 1024;
        config.max_material_cpu_bytes = 384 * 1024 * 1024;
        config.max_gpu_texture_bytes = 512 * 1024 * 1024;
        config.max_upload_bytes_per_frame = 192 * 1024 * 1024;
        config.content.residency.max_pages = 512;
        config.linear.residency.load_distance_m = 350.;
        config.linear.residency.unload_distance_m = 420.;
        engine.renderer.set_terrain_config(config).unwrap();
        let handle = engine.assets.load_terrain(path).unwrap();
        let mut terrain = TerrainInstance::new(handle);
        for (slot, id) in [
            ("forest", "leafy_grass"),
            ("rock", "aerial_rocks_02"),
            ("gravel", "rocky_gravel"),
            ("mud", "brown_mud_leaves_01"),
        ] {
            terrain
                .material_bindings
                .insert(slot.into(), physical(&engine.assets, &options.assets, id));
        }
        let stone = physical(&engine.assets, &options.assets, "castle_wall_varriation");
        let dummy = engine.assets.geometries.add(Geometry::new_box(1., 1., 1.));
        let water_normal = water_normal(&engine.assets);
        let water = engine.assets.materials.add(
            // Absorbing deep-water surface: opaque dielectric participates in
            // HF SSR, with HDR reflection fallback outside the screen. This
            // is intentionally not a volume-transmission simulation.
            PhysicalMaterial::new(Vec4::new(0.009, 0.028, 0.021, 1.0))
                .with_roughness(0.12)
                .with_metalness(0.0)
                .with_ior(1.333)
                .with_normal_map(water_normal)
                .with_normal_scale(Vec2::splat(0.65))
                .with_side(Side::Double),
        );
        for (slot, material) in [
            ("water", water),
            ("bridge", stone),
            ("path", terrain.material_bindings["gravel"]),
            ("bank", terrain.material_bindings["mud"]),
        ] {
            terrain.content_bindings.insert(
                slot.into(),
                TerrainContentPrototypeBinding {
                    geometry: dummy,
                    material,
                },
            );
        }
        let prefabs = runtime
            .models
            .into_iter()
            .map(|model| {
                let prefab = engine
                    .assets
                    .load_gltf(options.assets.join(&model.file).to_string_lossy().as_ref());
                (model, prefab)
            })
            .collect();
        let sky = engine.assets.load_hdr_texture(
            options
                .assets
                .join("environment.hdr")
                .to_string_lossy()
                .as_ref(),
        );
        let scene = engine.scene_manager.create_active();
        scene
            .set_initial_world_origin(WorldOrigin {
                cell_size_m: [2., 2.],
                ..Default::default()
            })
            .unwrap();
        scene.environment.set_env_map(Some(sky));
        scene.environment.set_intensity(0.80);
        scene
            .environment
            .set_ambient_light(Vec3::new(0.020, 0.027, 0.040));
        scene
            .background
            .set_mode(BackgroundMode::equirectangular(sky, 0.95));
        scene
            .tone_mapping
            .set_mode(myth::ToneMappingMode::AgX(myth::AgxLook::Punchy));
        scene.tone_mapping.set_exposure(0.85);
        scene.ssao.set_enabled(true);
        scene.ssao.set_radius(0.8);
        scene.ssao.set_intensity(0.7);
        scene.ssr.set_enabled(true);
        scene.ssr.set_quality(myth::resources::SsrQuality::High);
        scene.ssr.set_max_distance(80.);
        scene.ssr.set_thickness(0.2);
        scene.bloom.set_enabled(true);
        scene.bloom.set_strength(0.06);
        scene.bloom.set_radius(0.003);
        let mut sun = Light::new_directional(Vec3::ONE, 4.2);
        sun.cast_shadows = true;
        let light = scene.add_light(sun);
        scene
            .edit_node(light)
            .set_position(400., 300., 140.)
            .look_at(Vec3::new(250., 10., 260.));
        bridge_detail(scene, &engine.assets, stone);
        let mut camera = Camera::new_perspective(44., 16. / 9., 0.1);
        camera.set_aa_mode(myth::AntiAliasingMode::TAA_FXAA(
            TaaSettings {
                feedback_weight: 0.93,
                sharpen_intensity: 0.2,
            },
            FxaaSettings::default(),
        ));
        let camera = scene.add_camera(camera);
        scene.active_camera = Some(camera);
        let mut demo = Self {
            phase: options.camera,
            options,
            camera,
            pending: Some(terrain),
            prefabs,
            eye: Vec3::ZERO,
            yaw: 0.,
            pitch: 0.,
            started: Instant::now(),
            settled: 0,
            capture: None,
            observations: vec![],
            timings: vec![],
            last_timing: 0,
            done: false,
            submitted_frames: 0,
            haze,
        };
        demo.view(demo.phase);
        println!("Right mouse: look | WASD: move | Q/E: down/up | Shift: sprint | 1/2/3: views");
        demo
    }
    fn view(&mut self, index: usize) {
        self.eye = Vec3::from_array(VIEWS[index].1);
        let dir = (Vec3::from_array(VIEWS[index].2) - self.eye).normalize();
        self.yaw = dir.x.atan2(dir.z);
        self.pitch = dir.y.asin();
    }
    fn forward(&self) -> Vec3 {
        Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        )
    }
    fn update(&mut self, engine: &mut Engine, dt: f32) {
        if self.done {
            return;
        }
        if self.pending.is_some() {
            for (model, handle) in &self.prefabs {
                if let Some(error) = engine.assets.prefabs.get_error(*handle) {
                    panic!("{} model failed: {error}", model.slot);
                }
            }
            if self
                .prefabs
                .iter()
                .all(|(_, h)| engine.assets.prefabs.get(*h).is_some())
                && engine.assets.loading_progress().is_idle()
            {
                let mut terrain = self.pending.take().unwrap();
                for (model, handle) in &self.prefabs {
                    let prefab = engine.assets.prefabs.get(*handle).unwrap();
                    let meshes: Vec<_> = prefab
                        .nodes
                        .iter()
                        .filter_map(|n| n.mesh.as_ref())
                        .collect();
                    assert_eq!(
                        meshes.len(),
                        1,
                        "Runtime model must have one material primitive"
                    );
                    terrain.content_bindings.insert(
                        model.slot.clone(),
                        TerrainContentPrototypeBinding {
                            geometry: meshes[0].geometry,
                            material: meshes[0].material,
                        },
                    );
                    println!("Bound {}: {} triangles", model.slot, model.triangles);
                }
                engine
                    .scene_manager
                    .active_scene_mut()
                    .unwrap()
                    .add_terrain_instance("Cedar Crossing", terrain);
                self.started = Instant::now();
            }
        }
        if !self.options.capture {
            let input = &engine.input;
            for (i, key) in [Key::Key1, Key::Key2, Key::Key3].into_iter().enumerate() {
                if input.get_key_down(key) {
                    self.view(i);
                }
            }
            if input.get_mouse_button(MouseButton::Right) {
                let delta = input.mouse_delta();
                self.yaw -= delta.x * 0.003;
                self.pitch = (self.pitch - delta.y * 0.003).clamp(-1.45, 1.45);
            }
            let axis = |a, b| f32::from(input.get_key(a)) - f32::from(input.get_key(b));
            let forward = self.forward();
            let right = forward.cross(Vec3::Y).normalize();
            let movement = forward * axis(Key::W, Key::S)
                + right * axis(Key::D, Key::A)
                + Vec3::Y * axis(Key::E, Key::Q);
            self.eye += movement.normalize_or_zero()
                * dt.min(0.1)
                * if input.get_key(Key::ShiftLeft) {
                    65.
                } else {
                    18.
                };
        }
        let target = self.eye + self.forward();
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .edit_node(self.camera)
            .set_position_vec(self.eye)
            .look_at(target);
        let terrain = engine.renderer.terrain_stats();
        let content = engine.renderer.terrain_content_stats();
        let linear = engine.renderer.terrain_linear_stats();
        assert!(
            terrain.last_error.is_none()
                && content.last_error.is_none()
                && linear.last_error.is_none(),
            "terrain: {terrain:?}, content: {content:?}, linear: {linear:?}"
        );
        if self.pending.is_none() && terrain.is_settled && content.is_settled && linear.is_settled {
            self.settled += 1;
        } else {
            self.settled = 0;
        }
        assert!(
            !self.options.capture || self.started.elapsed() < Duration::from_secs(300),
            "Showcase failed to settle: {terrain:?}; {content:?}; {linear:?}"
        );
    }
    fn render_frame(&mut self, engine: &mut Engine) {
        if self.done {
            return;
        }
        if self.options.capture
            && self.capture.is_none()
            && self.settled > 120
            && self.started.elapsed() > Duration::from_secs(3)
        {
            self.capture = Some(engine.request_frame_readback().unwrap());
        }
        haze::render(engine, &self.haze);
        engine.poll_device();
        self.submitted_frames += 1;
        if self.options.capture && self.submitted_frames.is_multiple_of(3) {
            engine
                .renderer
                .device()
                .unwrap()
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        #[cfg(feature = "rdg_bench_support")]
        if self.options.capture && self.settled > 30 {
            if let Some(t) = engine.renderer.latest_rdg_gpu_timings() {
                if t.renderer_frame() != self.last_timing {
                    self.last_timing = t.renderer_frame();
                    self.timings.push(t.gpu_total_ms());
                }
            }
        }
        if let Some(request) = self.capture {
            if let Some(mut image) = engine.try_take_frame_readback(request).unwrap() {
                if image.pixel_format == FrameReadbackPixelFormat::Bgra8 {
                    for pixel in image.pixels.chunks_exact_mut(4) {
                        pixel.swap(0, 2);
                    }
                }
                let path = self
                    .options
                    .output
                    .join(format!("{:02}-{}.png", self.phase, VIEWS[self.phase].0));
                image::save_buffer(
                    &path,
                    &image.pixels,
                    image.width,
                    image.height,
                    image::ColorType::Rgba8,
                )
                .unwrap();
                let content = engine.renderer.terrain_content_stats();
                assert!(content.tree_instances > 0 && content.rock_instances > 0);
                if self.phase < 2 {
                    assert!(
                        content.grass_instances > 0,
                        "Near views must exercise the grass stream"
                    );
                }
                self.observations.push(json!({"view": VIEWS[self.phase].0, "image": path, "size": [image.width,image.height], "eye": self.eye.to_array(), "terrain": engine.renderer.terrain_stats(), "content": content, "linear": engine.renderer.terrain_linear_stats(), "gpu_total_ms": std::mem::take(&mut self.timings)}));
                println!("Captured {}", VIEWS[self.phase].0);
                self.phase += 1;
                self.capture = None;
                self.settled = 0;
                self.started = Instant::now();
                if self.phase == VIEWS.len() {
                    engine
                        .renderer
                        .device()
                        .unwrap()
                        .poll(wgpu::PollType::wait_indefinitely())
                        .unwrap();
                    self.done = true;
                    std::fs::write(self.options.output.join("showcase.json"), serde_json::to_vec_pretty(&json!({"name":"Cedar Crossing", "extent_m":[512,512],"headless":self.options.headless,"assets": self.options.assets,"views":self.observations, "scope":"Art-directed terrain showcase; CC0 author LOD1 trees and simplified photographed grass/rocks. Production limits and visual acceptance are recorded separately in the P9 validation report."})).unwrap()).unwrap();
                } else {
                    self.view(self.phase);
                }
            }
        }
    }
}
impl AppHandler for Showcase {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        Self::create(engine)
    }
    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.update(engine, frame.dt);
        let stats = engine.renderer.terrain_content_stats();
        window.set_title(&format!(
            "Cedar Crossing | Myth Terrain | {} vegetation draws | WASD + right mouse",
            stats.draw_instances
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
        pollster::block_on(engine.init_headless(1600, 900, None))?;
        let mut demo = Showcase::create(&mut engine);
        while !demo.done {
            demo.update(&mut engine, 1. / 60.);
            engine.update(1. / 60.);
            demo.render_frame(&mut engine);
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    } else {
        App::new()
            .with_title("Cedar Crossing | Myth Terrain")
            .with_inner_size(1600, 900)
            .run::<Showcase>()
    }
}
