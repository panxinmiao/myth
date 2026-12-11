//! Cedar Crossing: a photographed-material terrain showcase with independent
//! heightfield, vegetation and river/bridge streams.
//! See the [terrain showcase guide](https://myth.panxinmiao.com/zh/docs/guide/terrain-showcase/).
//! --assets CACHE --output FOLDER [--headless|--capture] [--camera 0|1|2] [--no-ssao]
//! Native map: --features terrain,scene-io -- --headless --export-map FOLDER --assets CACHE
//! Open map: --features terrain,scene-io -- --map FOLDER/CedarCrossing.mythscene
//! Play: add --play (WASD, Shift, Space, right mouse, R reset, Tab fly).
//! Interactive: right mouse look, WASD fly, Q/E down/up, Shift sprint, 1/2/3 views.
#[path = "terrain_showcase_support/bridge.rs"]
mod bridge;
#[cfg(feature = "scene-io")]
#[path = "terrain_showcase_support/bridge_clearance.rs"]
mod bridge_clearance;
#[path = "terrain_showcase_support/experience_native.rs"]
mod experience_native;
#[path = "terrain_showcase_support/graphics.rs"]
mod graphics;
#[path = "terrain_showcase_support/haze.rs"]
mod haze;
#[cfg(feature = "scene-io")]
#[path = "terrain_showcase_support/map.rs"]
mod map;
#[path = "terrain_showcase_support/motion.rs"]
mod motion;
#[path = "terrain_showcase_support/native_play.rs"]
mod native_play;
#[path = "terrain_showcase_support/player.rs"]
mod player;
#[path = "terrain_showcase_support/player_camera.rs"]
mod player_camera;
#[path = "terrain_showcase_support/player_collision.rs"]
mod player_collision;
#[path = "terrain_showcase_support/playtest.rs"]
mod playtest;
#[path = "terrain_showcase_support/river.rs"]
mod river;
#[path = "terrain_showcase_support/mod.rs"]
mod world;
use myth::prelude::*;
use myth::render::core::{FrameReadbackPixelFormat, FrameReadbackRequestId};
use myth::render::{RenderPath, TerrainRenderConfig};
use myth::resources::{ImageDimension, Key, MouseButton, PixelFormat};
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
    ssao: bool,
    map: Option<PathBuf>,
    export_map: Option<PathBuf>,
    play: bool,
    character: PathBuf,
    movement_speed: player::PlayerSpeedSettings,
    record_controls: bool,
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
    let capture_modes = [
        "--motion-capture",
        "--play-capture",
        "--play-native-capture",
        "--experience-capture",
        "--locomotion-capture",
        "--slope-capture",
        "--gait-review-capture",
        "--experience-native-capture",
    ];
    assert!(
        capture_modes
            .iter()
            .filter(|mode| args.iter().any(|arg| arg == **mode))
            .count()
            <= 1,
        "Choose one motion or character capture mode"
    );
    let map = value("--map").map(PathBuf::from);
    let export_map = value("--export-map").map(PathBuf::from);
    let play_capture = args.iter().any(|arg| {
        matches!(
            arg.as_str(),
            "--play-capture"
                | "--play-native-capture"
                | "--experience-capture"
                | "--locomotion-capture"
                | "--slope-capture"
                | "--gait-review-capture"
                | "--experience-native-capture"
        )
    });
    let play = play_capture || args.iter().any(|arg| arg == "--play");
    assert!(
        !play || !args.iter().any(|arg| arg == "--motion-capture"),
        "--motion-capture is the free-flight check; use --play-capture for the character"
    );
    assert!(!play || map.is_some(), "--play requires a native --map");
    assert!(
        !play || play_capture || (!headless && !args.iter().any(|arg| arg == "--capture")),
        "Use --play-capture for character validation; --capture is for the authored map cameras"
    );
    assert!(
        map.is_none() || export_map.is_none(),
        "--map and --export-map are mutually exclusive"
    );
    assert!(
        (map.is_none() && export_map.is_none()) || cfg!(feature = "scene-io"),
        "Native map loading/export requires --features terrain,scene-io"
    );
    let assets: PathBuf = value("--assets")
        .or_else(|| std::env::var("MYTH_TERRAIN_SHOWCASE_ASSETS").ok())
        .map(PathBuf::from)
        .unwrap_or_else(|| ".local-showcase/terrain-assets".into());
    // Content prototype URIs are published into sidecars. Bind them to the
    // actual asset directory, not to the caller's working directory or the
    // eventual Save As destination of the editable terrain document.
    let assets = if map.is_none() {
        assets.canonicalize().unwrap_or_else(|error| {
            panic!(
                "Showcase asset directory {}: {error}. Run the fetch and prepare scripts first.",
                assets.display()
            )
        })
    } else {
        assets
    };
    let defaults = player::PlayerSpeedSettings::default();
    let speed = |flag: &str, fallback: f32| {
        value(flag).map_or(fallback, |value| {
            value
                .parse::<f32>()
                .unwrap_or_else(|_| panic!("{flag} requires a speed in m/s"))
        })
    };
    let movement_speed = player::PlayerSpeedSettings {
        walk_speed_mps: speed("--walk-speed", defaults.walk_speed_mps),
        run_speed_mps: speed("--run-speed", defaults.run_speed_mps),
    }
    .validate()
    .unwrap_or_else(|error| panic!("Character movement settings: {error}"));
    Options {
        assets,
        output: value("--output")
            .map(PathBuf::from)
            .unwrap_or_else(|| "output/terrain-showcase".into()),
        headless,
        capture: headless || args.iter().any(|s| s == "--capture"),
        camera: value("--camera")
            .map(|s| {
                s.parse::<usize>()
                    .expect("camera index must be a non-negative integer")
            })
            .unwrap_or(0),
        ssao: !args.iter().any(|s| s == "--no-ssao"),
        map,
        export_map,
        play,
        movement_speed,
        record_controls: args.iter().any(|arg| arg == "--record-controls"),
        character: value("--character").map(PathBuf::from).unwrap_or_else(|| {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"));
            let local = root.join(".local-showcase/characters/erika-archer/Mixamo-locomotion.glb");
            if local.is_file() {
                local
            } else {
                root.join("examples/assets/characters/mudeater-traveler/Traveler-locomotion.glb")
            }
        }),
    }
}
const VIEWS: [(&str, [f32; 3], [f32; 3]); 3] = [
    ("cedar-crossing", [257., 8.5, 151.], [270., 11.8, 233.]),
    ("river-walk", [297., 8.7, 174.], [269., 10., 224.]),
    ("valley-overlook", [176., 72., 147.], [270., 20., 280.]),
];

struct View {
    name: String,
    camera: NodeHandle,
    eye: Vec3,
    target: Vec3,
    near: f32,
    projection: ProjectionType,
    local_transform: Option<Transform>,
}

fn configure_renderer(engine: &mut Engine) {
    engine.renderer.set_render_path(RenderPath::HighFidelity);
    #[cfg(feature = "rdg_bench_support")]
    engine.renderer.set_rdg_gpu_timing_sample_interval(1);
    let mut config = TerrainRenderConfig::default();
    config.camera_focus.load_radius_m = 180.;
    config.camera_focus.unload_radius_m = 230.;
    config.camera_focus.max_error_pixels = 2.;
    config.runtime.max_pages = 512;
    config.runtime.max_material_pages = 1024;
    // Four 2K photographed layers share immutable arrays across patches.
    // Allow the source + packed array peak during first compilation.
    config.material_profile.detail_fade_start_m = 80.;
    config.material_profile.detail_fade_end_m = 320.;
    config.material_profile.macro_period_m = [96., 112.];
    config.material_profile.macro_strength = 0.065;
    config.material_profile.max_preparation_bytes = 512 * 1024 * 1024;
    config.material_profile.max_page_texture_bytes = 256 * 1024 * 1024;
    config.max_material_cpu_bytes = 384 * 1024 * 1024;
    config.max_gpu_texture_bytes = 512 * 1024 * 1024;
    config.max_upload_bytes_per_frame = 192 * 1024 * 1024;
    config.content.residency.max_pages = 512;
    config.linear.residency.load_distance_m = 350.;
    config.linear.residency.unload_distance_m = 420.;
    engine.renderer.set_terrain_config(config).unwrap();
}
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
        "leafy_grass" => Vec4::new(0.18, 0.30, 0.16, 1.),
        "aerial_rocks_02" => Vec4::new(0.52, 0.56, 0.55, 1.),
        "castle_wall_varriation" => Vec4::new(0.62, 0.65, 0.60, 1.),
        "rocky_gravel" => Vec4::new(0.27, 0.52, 0.80, 1.),
        _ => Vec4::new(0.30, 0.32, 0.23, 1.),
    };
    let material = PhysicalMaterial::new(tint)
        .with_map(map)
        .with_normal_map(normal)
        .with_roughness_map(arm)
        .with_metalness(0.)
        .with_normal_scale(Vec2::splat(if id == "aerial_rocks_02" {
            0.85
        } else {
            1.1
        }))
        .with_roughness(if id == "brown_mud_leaves_01" {
            0.72
        } else {
            0.94
        });
    // Terrain's base-PBR profile deliberately excludes AO. Conventional bridge
    // geometry supports the source ARM's red occlusion channel directly.
    let material = if id == "castle_wall_varriation" {
        material.with_ao_map(arm)
    } else {
        material
    };
    assets.materials.add(material)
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
                [3., 5.],
                [-4., 9.],
                [9., 7.],
                [-7., 19.],
                [13., 23.],
                [-17., 11.],
                [2., 31.],
                [23., 17.],
            ]
            .into_iter()
            .enumerate()
            {
                // Unequal directions and two-dimensional phase distortion
                // interrupt long parallel crests without creating a crossed
                // equal-amplitude grid. Integer harmonics remain periodic.
                let amplitude = 0.022 / ((1. + i as f32 * 0.31) * Vec2::new(kx, ky).length());
                let phase = i as f32 * 2.39996;
                let warp_a = u + v + phase;
                let warp_b = 2. * u - v + phase * 0.7;
                let wave = (u * kx + v * ky + phase + 1.4 * warp_a.sin() + 0.8 * warp_b.sin())
                    .cos()
                    * amplitude;
                dx += (kx + 1.4 * warp_a.cos() + 1.6 * warp_b.cos()) * wave;
                dy += (ky + 1.4 * warp_a.cos() - 0.8 * warp_b.cos()) * wave;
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
    views: Vec<View>,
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
    #[cfg(feature = "rdg_bench_support")]
    last_timing: u64,
    phase: usize,
    done: bool,
    submitted_frames: u64,
    skipped_render_frames: u64,
    haze: Option<myth::renderer::graph::core::TemplateFullscreenPass>,
    haze_near: Option<f32>,
    player: Option<player::Player>,
    player_active: bool,
    graphics: graphics::Graphics,
    last_window_title: String,
    map_migration: Option<Value>,
    recorded_controls: Vec<Value>,
    last_update_dt: f32,
}
impl Showcase {
    /// Optional native-operation evidence. Snapshot only input edges and real
    /// takeoff/contact events; normal play never builds the large player JSON.
    fn record_native_controls(&mut self, engine: &Engine, frame: &FrameState) {
        if !self.options.record_controls {
            return;
        }
        let keys: Vec<_> = [
            Key::W,
            Key::A,
            Key::S,
            Key::D,
            Key::ShiftLeft,
            Key::ShiftRight,
            Key::Space,
            Key::R,
            Key::Tab,
        ]
        .into_iter()
        .filter(|&key| engine.input.get_key_down(key) || engine.input.get_key_up(key))
        .map(|key| {
            json!({"key":format!("{key:?}"),"pressed":engine.input.get_key_down(key),
                "released":engine.input.get_key_up(key),"held":engine.input.get_key(key)})
        })
        .collect();
        let motion = self.player.as_ref().is_some_and(|player| {
            player
                .motion_events()
                .intersects(myth::app::WalkEvents::JUMPED | myth::app::WalkEvents::LANDED)
        });
        if keys.is_empty() && !motion {
            return;
        }
        if self.recorded_controls.len() == 256 {
            self.recorded_controls.remove(0);
        }
        self.recorded_controls
            .push(json!({"frame":frame.frame_count,
            "wall_seconds":self.started.elapsed().as_secs_f64(),"keys":keys,
            "player_active":self.player_active,
            "player":self.player.as_ref().map(|player|player.state(engine))}));
        self.graphics.exclude_next_interval();
        let output = self.options.output.join("controls-native.json");
        let result = serde_json::to_vec_pretty(&json!({
            "source":"Ordinary native AppHandler input; this recorder injects no keys and changes no controller or animation state.",
            "scope":"Input edges and accepted takeoff/landing events after Player update, before this frame's normal Engine animation update. Bone poses can belong to the preceding frame. Last 256 events; diagnostic IO is excluded from FPS sampling.",
            "character":self.options.character,"events":self.recorded_controls,
        })).map_err(|error| error.to_string()).and_then(|bytes| {
            std::fs::write(output,bytes).map_err(|error|error.to_string())
        });
        if let Err(error) = result {
            log::error!("Native control recording: {error}");
        }
    }

    fn create(engine: &mut Engine) -> Self {
        let options = options();
        #[cfg(feature = "scene-io")]
        if let Some(path) = &options.map {
            let path = path.canonicalize().expect("Native map file not found");
            println!("Opening native map: {}", path.display());
            let loaded = map::load(
                engine,
                &path,
                &options.output.join("bridge-clearance-cache"),
            )
            .expect("Native map loading failed");
            configure_renderer(engine);
            if !options.ssao {
                engine
                    .scene_manager
                    .active_scene_mut()
                    .unwrap()
                    .ssao
                    .set_enabled(false);
            }
            let views = loaded
                .cameras
                .into_iter()
                .map(|camera| View {
                    name: camera.name,
                    camera: camera.node,
                    eye: camera.eye,
                    target: camera.target,
                    near: camera.near,
                    projection: camera.projection,
                    local_transform: Some(camera.local_transform),
                })
                .collect();
            let mut demo = Self::ready(engine, options, views, None, vec![]);
            demo.map_migration = loaded.migration;
            return demo;
        }
        let runtime: world::RuntimeAssets = serde_json::from_slice(&std::fs::read(options.assets.join("runtime.json")).expect("Missing showcase assets. Run fetch-terrain-showcase-assets.py and prepare-terrain-showcase-assets.py; see the showcase guide.")).unwrap();
        assert!(
            matches!(runtime.preparation_version, 2 | 3),
            "Showcase assets need source-color preparation v2 or four-family forest preparation v3. Rerun the corresponding Blender preparation script; existing locked source files can be reused."
        );
        assert!(
            runtime.models.iter().any(|model| model.kind == "fern"),
            "Showcase assets need the fern/alpha update. Run the fetch and prepare scripts again; see the showcase guide."
        );
        std::fs::create_dir_all(&options.output).unwrap();
        let terrain_directory = if let Some(destination) = &options.export_map {
            assert!(
                !destination.join("CedarCrossing.mythscene").exists(),
                "Map already exists; choose a new export directory to preserve authored changes"
            );
            // P6 source manifests retain their prototype URIs independently of
            // the scene's native prototype bindings. Keep both portable.
            for model in &runtime.models {
                let target = destination.join("assets").join(&model.file);
                std::fs::create_dir_all(target.parent().unwrap()).unwrap();
                std::fs::copy(options.assets.join(&model.file), target).unwrap();
            }
            destination.join("terrain")
        } else {
            options.output.join("terrain")
        };
        println!("Cedar Crossing | building 512 m terrain and independent content datasets");
        let path = world::build(
            &terrain_directory,
            &options.assets,
            &runtime.models,
            options.export_map.as_ref().map(|_| "../assets"),
        );
        configure_renderer(engine);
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
            PhysicalMaterial::new(Vec4::new(0.008, 0.023, 0.019, 1.0))
                .with_roughness(0.19)
                .with_metalness(0.0)
                .with_ior(1.333)
                .with_normal_map(water_normal)
                .with_normal_scale(Vec2::new(1.25, 0.8))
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
                cell_size_m: [world::CELL_M, world::CELL_M],
                ..Default::default()
            })
            .unwrap();
        scene.environment.set_env_map(Some(sky));
        scene.environment.set_intensity(0.68);
        scene
            .environment
            .set_ambient_light(Vec3::new(0.020, 0.027, 0.040));
        scene
            .background
            .set_mode(BackgroundMode::equirectangular(sky, 0.95));
        scene
            .tone_mapping
            .set_mode(myth::ToneMappingMode::AgX(myth::AgxLook::Punchy));
        scene.tone_mapping.set_exposure(0.87);
        scene.ssao.set_enabled(options.ssao);
        scene.ssao.set_radius(0.8);
        scene.ssao.set_intensity(0.7);
        scene.ssr.set_enabled(true);
        scene.ssr.set_quality(myth::resources::SsrQuality::High);
        scene.ssr.set_max_distance(80.);
        scene.ssr.set_thickness(0.2);
        scene.bloom.set_enabled(true);
        scene.bloom.set_strength(0.06);
        scene.bloom.set_radius(0.003);
        let mut sun = Light::new_directional(Vec3::new(1., 0.93, 0.82), 4.6);
        sun.cast_shadows = true;
        let light = scene.add_light(sun);
        scene
            .edit_node(light)
            .set_position(125., 205., 85.)
            .look_at(Vec3::new(250., 10., 260.));
        bridge::build(scene, &engine.assets, stone);
        river::build(scene, &engine.assets);
        let mut camera = Camera::new_perspective(44., 16. / 9., 0.1);
        camera.set_aa_mode(myth::AntiAliasingMode::TAA_FXAA(
            TaaSettings {
                feedback_weight: 0.93,
                sharpen_intensity: 0.2,
            },
            FxaaSettings::default(),
        ));
        if options.export_map.is_some() {
            for (name, eye, target) in VIEWS.into_iter().skip(1) {
                let node = scene.add_camera(camera.clone());
                scene.set_name(node, name);
                scene
                    .edit_node(node)
                    .set_position_vec(Vec3::from_array(eye))
                    .look_at(Vec3::from_array(target));
            }
        }
        let camera = scene.add_camera(camera);
        scene.set_name(camera, VIEWS[0].0);
        scene.active_camera = Some(camera);
        let views = VIEWS
            .into_iter()
            .map(|(name, eye, target)| View {
                name: name.into(),
                camera,
                eye: Vec3::from_array(eye),
                target: Vec3::from_array(target),
                near: 0.1,
                projection: ProjectionType::Perspective,
                local_transform: None,
            })
            .collect();
        Self::ready(engine, options, views, Some(terrain), prefabs)
    }
    fn ready(
        engine: &mut Engine,
        options: Options,
        views: Vec<View>,
        pending: Option<TerrainInstance>,
        prefabs: Vec<(world::Model, PrefabHandle)>,
    ) -> Self {
        assert!(
            options.camera < views.len(),
            "--camera {} is out of range for {} map cameras",
            options.camera,
            views.len()
        );
        std::fs::create_dir_all(&options.output).unwrap();
        let graphics = graphics::Graphics::new(engine, None, options.output.clone())
            .expect("Graphics initialization failed");
        let mut demo = Self {
            phase: options.camera,
            camera: views[options.camera].camera,
            options,
            views,
            pending,
            prefabs,
            eye: Vec3::ZERO,
            yaw: 0.,
            pitch: 0.,
            started: Instant::now(),
            settled: 0,
            capture: None,
            observations: vec![],
            timings: vec![],
            #[cfg(feature = "rdg_bench_support")]
            last_timing: 0,
            done: false,
            submitted_frames: 0,
            skipped_render_frames: 0,
            haze: None,
            haze_near: None,
            player: None,
            player_active: false,
            graphics,
            last_window_title: String::new(),
            recorded_controls: Vec::new(),
            last_update_dt: 1. / 60.,
            map_migration: None,
        };
        demo.view(engine, demo.phase);
        if demo.options.play {
            demo.set_player_active(engine, true);
        }
        demo.graphics
            .apply(engine)
            .expect("Graphics settings failed");
        println!(
            "Fly camera: right mouse look | WASD move | Q/E down/up | hold Shift to boost | 1/2/3 views"
        );
        demo
    }
    fn set_player_active(&mut self, engine: &mut Engine, active: bool) {
        if active {
            if self.player.is_none() {
                self.player = Some(
                    player::Player::with_speed_settings(
                        engine,
                        &self.options.character,
                        self.options.movement_speed,
                    )
                    .expect("Character initialization failed"),
                );
            }
            self.camera = self.player.as_ref().unwrap().camera();
            engine
                .scene_manager
                .active_scene_mut()
                .unwrap()
                .active_camera = Some(self.camera);
            if self.haze_near != Some(0.1) {
                self.haze = Some(haze::create(engine, 0.1));
                self.haze_near = Some(0.1);
            }
            println!(
                "Character: WASD move | Shift toggle walk/run | Space jump | right mouse look | R reset | Tab fly"
            );
        } else {
            self.view(engine, self.phase);
        }
        self.player_active = active;
    }
    fn view(&mut self, engine: &mut Engine, index: usize) {
        let view = &self.views[index];
        self.phase = index;
        self.camera = view.camera;
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene.active_camera = Some(self.camera);
        scene
            .edit_node_transform(self.camera, |transform| {
                if let Some(authored) = view.local_transform {
                    transform.position = authored.position;
                    transform.rotation = authored.rotation;
                    transform.scale = authored.scale;
                } else {
                    transform.position = view.eye;
                    transform.look_at(view.target, Vec3::Y);
                }
            })
            .unwrap();
        scene.update_matrix_world();
        let world = scene.world_transform(self.camera).unwrap();
        self.eye = Vec3::from(world.translation);
        let dir = world.transform_vector3(Vec3::NEG_Z).normalize();
        self.yaw = dir.x.atan2(dir.z);
        self.pitch = dir.y.clamp(-1., 1.).asin();
        if view.projection == ProjectionType::Perspective {
            if self.haze_near != Some(view.near) {
                self.haze = Some(haze::create(engine, view.near));
                self.haze_near = Some(view.near);
            }
        } else {
            self.haze = None;
            self.haze_near = None;
        }
    }
    fn forward(&self) -> Vec3 {
        Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        )
    }
    fn update(&mut self, engine: &mut Engine, dt: f32) {
        self.last_update_dt = dt;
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
        let input_enabled = !self.graphics.blocks_input();
        if input_enabled
            && !self.options.capture
            && self.options.map.is_some()
            && engine.input.get_key_down(Key::Tab)
        {
            self.set_player_active(engine, !self.player_active);
        }
        if let Some(player) = &mut self.player {
            player
                .update(engine, dt, self.player_active, input_enabled)
                .expect("Character update failed");
            if self.player_active {
                self.camera = player.camera();
            }
        }
        if input_enabled && !self.options.capture && !self.player_active {
            let mut selected = None;
            for (i, key) in [Key::Key1, Key::Key2, Key::Key3].into_iter().enumerate() {
                if i < self.views.len() && engine.input.get_key_down(key) {
                    selected = Some(i);
                }
            }
            if let Some(index) = selected {
                self.view(engine, index);
            }
            // Read the current hierarchy before moving. Idle frames retain the
            // exact authored TRS, including camera roll and parent transforms.
            let scene = engine.scene_manager.active_scene_mut().unwrap();
            scene.update_matrix_world();
            let world = scene.world_transform(self.camera).unwrap();
            self.eye = Vec3::from(world.translation);
            let direction = world.transform_vector3(Vec3::NEG_Z).normalize();
            self.yaw = direction.x.atan2(direction.z);
            self.pitch = direction.y.clamp(-1., 1.).asin();
            let input = &engine.input;
            let delta = input.mouse_delta();
            let rotating =
                input.get_mouse_button(MouseButton::Right) && delta.length_squared() > 0.;
            if rotating {
                self.yaw -= delta.x * 0.003;
                self.pitch = (self.pitch - delta.y * 0.003).clamp(-1.45, 1.45);
            }
            let axis = |a, b| f32::from(input.get_key(a)) - f32::from(input.get_key(b));
            let forward = self.forward();
            let right = forward
                .cross(Vec3::Y)
                .try_normalize()
                .unwrap_or_else(|| world.transform_vector3(Vec3::X).normalize());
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
            if rotating || movement.length_squared() > 0. {
                let inverse_parent = scene
                    .node(self.camera)
                    .unwrap()
                    .parent()
                    .map(|parent| scene.world_transform(parent).unwrap().inverse());
                let position =
                    inverse_parent.map_or(self.eye, |inverse| inverse.transform_point3(self.eye));
                let target = self.eye + self.forward();
                let up = world.transform_vector3(Vec3::Y).normalize();
                let target =
                    inverse_parent.map_or(target, |inverse| inverse.transform_point3(target));
                let up = inverse_parent.map_or(up, |inverse| inverse.transform_vector3(up));
                scene
                    .edit_node_transform(self.camera, |transform| {
                        transform.position = position;
                        if rotating {
                            transform.look_at(target, up);
                        }
                    })
                    .unwrap();
            }
        }
        self.graphics
            .apply(engine)
            .expect("Graphics settings failed");
        self.graphics.set_player_status(if self.player_active {
            self.player.as_ref().unwrap().status()
        } else {
            "Fly camera"
        });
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
        if self.player_active
            && let Some(player) = &mut self.player
        {
            player
                .finish_presentation(engine, self.last_update_dt)
                .expect("Character visual contact failed");
        }
        #[cfg(feature = "scene-io")]
        if let Some(destination) = &self.options.export_map
            && self.settled > 120
            && self.started.elapsed() > Duration::from_secs(3)
        {
            let path = destination.join("CedarCrossing.mythscene");
            map::export(
                engine.scene_manager.active_scene().unwrap(),
                &engine.assets,
                &path,
            )
            .expect("Native map export failed");
            println!("Exported native map: {}", path.display());
            self.done = true;
            return;
        }
        if self.options.capture
            && self.options.export_map.is_none()
            && self.capture.is_none()
            && self.settled > 120
            && self.started.elapsed() > Duration::from_secs(3)
        {
            self.capture = Some(engine.request_frame_readback().unwrap());
        }
        // Surface acquisition can legitimately skip a native frame during
        // resize/minimize. Keep input and streaming alive and exclude the
        // interval from FPS instead of turning that transient into a panic.
        if !self.graphics.render(engine, self.haze.as_ref()) {
            self.skipped_render_frames += 1;
            self.graphics.exclude_next_interval();
            return;
        }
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
                let path = self.options.output.join(format!(
                    "{:02}-{}.png",
                    self.phase,
                    self.views[self.phase]
                        .name
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                            c
                        } else {
                            '_'
                        })
                        .take(80)
                        .collect::<String>()
                ));
                image::save_buffer(
                    &path,
                    &image.pixels,
                    image.width,
                    image.height,
                    image::ColorType::Rgba8,
                )
                .unwrap();
                let content = engine.renderer.terrain_content_stats();
                if self.options.map.is_none() {
                    assert!(content.tree_instances > 0 && content.rock_instances > 0);
                    if self.phase < 2 {
                        assert!(
                            content.grass_instances > 0,
                            "Near views must exercise the grass stream"
                        );
                    }
                }
                let scene = engine.scene_manager.active_scene().unwrap();
                let camera = scene.cameras.get(self.camera).unwrap();
                let world = scene.world_transform(self.camera).unwrap();
                let eye = Vec3::from(world.translation);
                let forward = world.transform_vector3(Vec3::NEG_Z).normalize();
                let perspective = camera.projection_type() == ProjectionType::Perspective;
                self.observations.push(json!({"view": self.views[self.phase].name, "image": path, "size": [image.width,image.height], "eye": eye.to_array(), "forward": forward.to_array(), "up": world.transform_vector3(Vec3::Y).normalize().to_array(), "target": if self.options.map.is_some() { eye + forward } else { self.views[self.phase].target }.to_array(), "projection": if perspective { "perspective" } else { "orthographic" }, "near": camera.near(), "fov_y_degrees": perspective.then(|| camera.fov().to_degrees()), "ssao": scene.ssao.enabled, "terrain": engine.renderer.terrain_stats(), "content": content, "linear": engine.renderer.terrain_linear_stats(), "gpu_total_ms": std::mem::take(&mut self.timings)}));
                println!("Captured {}", self.views[self.phase].name);
                self.phase += 1;
                self.capture = None;
                self.settled = 0;
                self.started = Instant::now();
                if self.phase == self.views.len() {
                    engine
                        .renderer
                        .device()
                        .unwrap()
                        .poll(wgpu::PollType::wait_indefinitely())
                        .unwrap();
                    self.done = true;
                    std::fs::write(self.options.output.join("showcase.json"), serde_json::to_vec_pretty(&json!({"name":"Cedar Crossing", "map":self.options.map,"extent_m":self.options.map.is_none().then_some([512,512]),"headless":self.options.headless,"ssao":engine.scene_manager.active_scene().unwrap().ssao.enabled,"assets": self.options.map.is_none().then_some(&self.options.assets),"views":self.observations, "scope":"Terrain showcase host with example aerial perspective. Map mode uses authored native scene state; renderer residency budgets belong to this example. Production limits and visual acceptance are recorded separately in the P9 validation report."})).unwrap()).unwrap();
                } else {
                    self.view(engine, self.phase);
                }
            }
        }
    }
}
impl AppHandler for Showcase {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let mut demo = Self::create(engine);
        demo.graphics.attach_window(engine, window);
        demo
    }
    fn on_event(&mut self, _: &mut Engine, window: &dyn Window, event: &dyn std::any::Any) -> bool {
        self.graphics.on_event(window, event)
    }
    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.graphics.update_ui(window);
        self.update(engine, frame.dt);
        self.record_native_controls(engine, frame);
        let eligible = !self.options.capture
            && self.capture.is_none()
            && self.settled > 120
            && window
                .as_any()
                .downcast_ref::<winit::window::Window>()
                .is_some_and(|window| {
                    window.is_visible().unwrap_or(true) && !window.is_minimized().unwrap_or(false)
                })
            && self
                .player
                .as_ref()
                .is_none_or(|player| player.movement_ready() && player.camera_ready());
        self.graphics.observe_native_frame(engine, eligible);
        let title = if self.player_active {
            "Cedar Crossing | Character | F1 Graphics | Tab Fly"
        } else {
            "Cedar Crossing | Fly camera | F1 Graphics | Tab Character"
        };
        if self.last_window_title != title {
            window.set_title(title);
            self.last_window_title = title.into();
        }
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
    // Native SceneIO's asynchronous filesystem needs an entered runtime. Keep
    // it alive through streaming and the native window event loop as well.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let _runtime_guard = runtime.enter();
    if std::env::args().any(|arg| arg == "--gait-review-capture") {
        playtest::run()
    } else if std::env::args().any(|arg| arg == "--locomotion-capture") {
        playtest::run_locomotion()
    } else if std::env::args().any(|arg| arg == "--experience-native-capture") {
        experience_native::run()
    } else if std::env::args().any(|arg| arg == "--play-native-capture") {
        native_play::run()
    } else if std::env::args().any(|arg| {
        matches!(
            arg.as_str(),
            "--play-capture" | "--experience-capture" | "--slope-capture"
        )
    }) {
        playtest::run()
    } else if std::env::args().any(|arg| arg == "--motion-capture") {
        motion::run()
    } else if options().headless {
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
