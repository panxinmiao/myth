//! P6-P8 executable acceptance scene. --headless / --high-address / --basic
//! --output <folder>. Native runs close after all fixed-camera captures.
use myth::app::{TerrainContentState, TerrainContentStateLimits};
use myth::prelude::*;
use myth::render::core::{FrameReadbackPixelFormat, FrameReadbackRequestId};
use myth::render::{RenderPath, TerrainRenderConfig};
use myth::scene::{TerrainContentPrototypeBinding, TerrainInstance, WorldOrigin};
use myth::terrain::{
    content::*,
    cook::{self, CookRecipe, PublishFault},
};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

struct Options {
    output: PathBuf,
    headless: bool,
    high: bool,
    basic: bool,
    settled_frames: u32,
    warmup_frames: u32,
    warmup_ms: u64,
    sleep_ms: u64,
    stationary: bool,
}
fn options() -> Options {
    let args: Vec<_> = std::env::args().collect();
    let number = |flag: &str, default| {
        args.iter().position(|s| s == flag).map_or(default, |i| {
            args.get(i + 1)
                .expect("missing numeric argument")
                .parse::<u32>()
                .expect("invalid numeric argument")
        })
    };
    let settled_frames = number("--settled-frames", 60);
    let warmup_frames = number("--warmup-frames", 20);
    assert!(settled_frames > warmup_frames && settled_frames <= 100_000);
    Options {
        output: args
            .iter()
            .position(|s| s == "--output")
            .map(|i| PathBuf::from(&args[i + 1]))
            .unwrap_or_else(|| "output/terrain-ecosystem".into()),
        headless: args.iter().any(|s| s == "--headless"),
        high: args.iter().any(|s| s == "--high-address"),
        basic: args.iter().any(|s| s == "--basic"),
        settled_frames,
        warmup_frames,
        warmup_ms: u64::from(number("--warmup-ms", 0)),
        sleep_ms: u64::from(number("--sleep-ms", 2)),
        stationary: args.iter().any(|s| s == "--stationary"),
    }
}
fn fixture(
    options: &Options,
) -> (
    PathBuf,
    Vec<ContentManifest>,
    myth::terrain::linear_content::LinearManifest,
) {
    println!("Building ecosystem fixture");
    let dir = options.output.join("fixture");
    std::fs::create_dir_all(&dir).unwrap();
    let mut input = cook::fixture_input(false);
    input.dataset_id = Some("00000000-0000-4000-8000-000000000201".into());
    input.grid_id = Some("00000000-0000-4000-8000-000000000202".into());
    input.tile_origin = if options.high {
        [1_i64 << 40, -(1_i64 << 40)]
    } else {
        [0, 0]
    };
    input.region_lod = 0;
    input.layers = vec![myth::terrain::Layer {
        id: 1,
        name: "ground".into(),
        material_slot: "ground".into(),
        uv_period_m: [4., 4.],
    }];
    input.weights = vec![255; 129 * 129];
    input.heights_m = (0..65)
        .flat_map(|z| {
            (0..65).map(move |x| {
                1.0 + 0.5 * (f64::from(x) * 0.08).sin() + 0.35 * (f64::from(z) * 0.1).cos()
            })
        })
        .collect();
    let mut recovery = myth::terrain::edit::TerrainEditSnapshot::new(
        input.clone(),
        CookRecipe {
            max_lod: 1,
            ..Default::default()
        },
    )
    .unwrap();
    input = recovery.input.clone();
    let terrain = cook::import_samples(&input).unwrap();
    use myth::terrain::linear_content::*;
    let point = |x: i64, z: i64, y: f64| LinearPoint {
        base_cell: [input.tile_origin[0] * 32 + x, input.tile_origin[1] * 32 + z],
        offset_m: [0., y, 0.],
    };
    let composition = LinearContentSource {
        version: 1,
        dataset_id: terrain.root.dataset_id.clone(),
        terrain_grid_id: terrain.root.grid_id.clone(),
        namespace: "00000000-0000-4000-8000-000000000100".into(),
        features: vec![
            LinearFeature {
                id: "00000000-0000-4000-8000-000000000101".into(),
                kind: LinearKind::Road,
                points: vec![point(2, 32, 1.5), point(32, 32, 1.5), point(62, 32, 1.5)],
                width_m: 4.,
                shoulder_m: 1.,
                bed_depth_m: 0.,
                wall_height_m: 0.,
                layer_id: Some(1),
                binding_slot: "road".into(),
            },
            LinearFeature {
                id: "00000000-0000-4000-8000-000000000102".into(),
                kind: LinearKind::River,
                points: vec![point(46, 2, 0.7), point(46, 32, 0.7), point(46, 62, 0.7)],
                width_m: 6.,
                shoulder_m: 1.,
                bed_depth_m: 1.5,
                wall_height_m: 0.,
                layer_id: Some(1),
                binding_slot: "water".into(),
            },
            LinearFeature {
                id: "00000000-0000-4000-8000-000000000103".into(),
                kind: LinearKind::Bridge,
                points: vec![point(38, 32, 5.), point(54, 32, 5.)],
                width_m: 5.,
                shoulder_m: 0.,
                bed_depth_m: 0.,
                wall_height_m: 0.,
                layer_id: None,
                binding_slot: "bridge".into(),
            },
            LinearFeature {
                id: "00000000-0000-4000-8000-000000000104".into(),
                kind: LinearKind::CaveWall,
                points: vec![
                    point(28, 14, -3.),
                    point(35, 14, -3.),
                    point(35, 19, -3.),
                    point(28, 19, -3.),
                ],
                width_m: 0.,
                shoulder_m: 0.,
                bed_depth_m: 0.,
                wall_height_m: 5.,
                layer_id: None,
                binding_slot: "wall".into(),
            },
        ],
    };
    recovery.composition = Some(composition.clone());
    let linear = bake_linear_content(&terrain, &composition).unwrap();
    let mut terrain = linear.terrain.clone();
    cook::publish(
        &mut terrain,
        &dir.join("source.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    let mut terrain = cook::cook(
        &terrain,
        &CookRecipe {
            max_lod: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let linear_path = publish_linear_content(&linear, &dir).unwrap();
    terrain.root.content_refs.push(
        linear
            .manifest
            .content_ref(linear_path.file_name().unwrap().to_str().unwrap().into())
            .unwrap(),
    );
    let mut manifests = Vec::new();
    for (index, kind, span, stride, distance, scale) in [
        (1, ContentKind::Grass, 8, 2, 70.0, [0.7, 1.3]),
        (2, ContentKind::Rock, 16, 8, 110.0, [0.6, 1.4]),
        (3, ContentKind::Tree, 32, 16, 170.0, [0.9, 1.6]),
    ] {
        let slot = format!("{kind:?}").to_lowercase();
        let source = ContentSource {
            version: CONTENT_VERSION,
            dataset_id: terrain.root.dataset_id.clone(),
            terrain_grid_id: terrain.root.grid_id.clone(),
            kind,
            cell_span: span,
            recipe: ContentRecipe {
                namespace: format!("00000000-0000-4000-8000-{index:012}"),
                version: 1,
                seed: 9012,
            },
            prototypes: vec![ContentPrototype {
                id: 1,
                kind,
                resource_uri: format!("builtin:{slot}"),
                binding_slot: slot,
                interactive: kind == ContentKind::Tree,
                load_distance_m: distance,
            }],
            rules: vec![ContentScatterRule {
                id: 1,
                prototype_id: 1,
                candidate_stride: stride,
                slots_per_candidate: 1,
                density_multiplier: 255,
                min_normal_y: 0.5,
                scale_range: scale,
            }],
            cells: (0..64 / span)
                .flat_map(|z| {
                    (0..64 / span).map(move |x| ContentSourceCell {
                        cell: ContentCellKey {
                            x: input.tile_origin[0] * 32 / i64::from(span) + i64::from(x),
                            z: input.tile_origin[1] * 32 / i64::from(span) + i64::from(z),
                        },
                        field_resolution: span,
                        density: vec![255; (span * span) as usize],
                        exclusion: (0..span)
                            .flat_map(|dz| {
                                (0..span).map(move |dx| {
                                    u8::from(
                                        (29..=35).contains(&(z * span + dz))
                                            || (42..=50).contains(&(x * span + dx)),
                                    )
                                })
                            })
                            .collect(),
                        authored: Vec::new(),
                    })
                })
                .collect(),
        };
        std::fs::write(
            dir.join(format!("{index}.myth-content-source")),
            source.to_json().unwrap(),
        )
        .unwrap();
        let bake = bake_content(&source, &terrain, None).unwrap();
        recovery.content_sources.push(source.clone());
        let manifest_path = publish_content(&bake, &dir).unwrap();
        terrain.root.content_refs.push(
            bake.manifest
                .content_ref(manifest_path.file_name().unwrap().to_str().unwrap().into())
                .unwrap(),
        );
        manifests.push(bake.manifest);
        println!("Published {kind:?} content");
    }
    let path = dir.join("ecosystem.myth-terrain");
    cook::publish(&mut terrain, &path, 3, PublishFault::None).unwrap();
    recovery
        .save_atomic(&dir.join("ecosystem.myth-terrain-edit.json"))
        .unwrap();
    println!("Published ecosystem root");
    (path, manifests, linear.manifest)
}

fn grass_geometry() -> Geometry {
    use myth::resources::VertexFormat;
    use myth::resources::geometry::Attribute;
    let positions: [[f32; 3]; 12] = [
        [-0.6, 0., 0.],
        [0.6, 0., 0.],
        [0., 1.7, 0.],
        [-0.3, 0., 0.],
        [0.9, 0., 0.],
        [0.3, 1.3, 0.],
        [0., 0., -0.6],
        [0., 0., 0.6],
        [0., 1.7, 0.],
        [0., 0., -0.9],
        [0., 0., 0.3],
        [0., 1.3, -0.3],
    ];
    let normals: [[f32; 3]; 12] = [[0., 0., 1.]; 12];
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(&positions, VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "normal",
        Attribute::new_planar(&normals, VertexFormat::Float32x3),
    );
    geometry.compute_bounding_volume();
    geometry
}
const PHASES: [&str; 9] = [
    "all-content",
    "grass-disabled",
    "tree-shadow-disabled",
    "harvested",
    "far-unloaded",
    "reloaded-state",
    "before-rebase",
    "after-rebase",
    "removed",
];
struct Demo {
    options: Options,
    owner: NodeHandle,
    other: NodeHandle,
    camera: NodeHandle,
    instance: Uuid,
    other_instance: Uuid,
    manifests: Vec<ContentManifest>,
    origin: [i64; 2],
    shift: Vec3,
    phase: usize,
    started: Instant,
    frame_started: Instant,
    rendered_frames: u64,
    stable_started: Option<Instant>,
    settled: u32,
    capture: Option<FrameReadbackRequestId>,
    linear_manifest: myth::terrain::linear_content::LinearManifest,
    observations: Vec<Value>,
    timings: Vec<Value>,
    last_timing: u64,
    config: TerrainRenderConfig,
    harvested: Option<String>,
    done: bool,
}
impl Demo {
    fn create(engine: &mut Engine) -> Self {
        let options = options();
        std::fs::create_dir_all(&options.output).unwrap();
        let (path, manifests, linear_manifest) = fixture(&options);
        engine.renderer.set_render_path(if options.basic {
            RenderPath::BasicForward
        } else {
            RenderPath::HighFidelity
        });
        #[cfg(feature = "rdg_bench_support")]
        engine.renderer.set_rdg_gpu_timing_sample_interval(1);
        let terrain = engine.assets.load_terrain(path).unwrap();
        let root = engine.assets.terrains.get(terrain).unwrap().root.clone();
        let origin = [
            root.base_tile_bounds.min_x * 32,
            root.base_tile_bounds.min_z * 32,
        ];
        let mut instance = TerrainInstance::new(terrain);
        let ground = engine
            .assets
            .materials
            .add(PhysicalMaterial::new(Vec4::new(0.32, 0.42, 0.14, 1.)).with_roughness(0.95));
        instance.material_bindings.insert("ground".into(), ground);
        for (slot, geometry, color) in [
            ("grass", grass_geometry(), Vec4::new(0.21, 0.5, 0.07, 1.)),
            (
                "rock",
                Geometry::new_box(1.8, 1.2, 1.4),
                Vec4::new(0.32, 0.34, 0.38, 1.),
            ),
            (
                "tree",
                Geometry::new_cone(2.5, 9.),
                Vec4::new(0.06, 0.25, 0.09, 1.),
            ),
        ] {
            let geometry = engine.assets.geometries.add(geometry);
            let material = engine.assets.materials.add(
                PhysicalMaterial::new(color)
                    .with_roughness(0.9)
                    .with_side(Side::Double),
            );
            instance.content_bindings.insert(
                slot.into(),
                TerrainContentPrototypeBinding { geometry, material },
            );
        }
        for (slot, color) in [
            ("road", Vec4::new(0.4, 0.27, 0.12, 1.)),
            ("water", Vec4::new(0.05, 0.35, 0.65, 0.5)),
            ("bridge", Vec4::new(0.52, 0.3, 0.08, 1.)),
            ("wall", Vec4::new(0.24, 0.22, 0.19, 1.)),
        ] {
            let geometry = engine.assets.geometries.add(Geometry::new_box(1., 1., 1.));
            let material = PhysicalMaterial::new(color)
                .with_side(Side::Double)
                .with_roughness(if slot == "water" { 0.18 } else { 0.85 });
            let material = if slot == "water" {
                material.with_alpha_mode(myth::resources::material::AlphaMode::Blend)
            } else {
                material
            };
            let material = engine.assets.materials.add(material);
            instance.content_bindings.insert(
                slot.into(),
                TerrainContentPrototypeBinding { geometry, material },
            );
        }
        let id = instance.instance_id;
        let mut other_instance = instance.clone();
        other_instance.instance_id = Uuid::new_v4();
        other_instance.anchor_offset_m[0] = 72.;
        let other_id = other_instance.instance_id;
        let scene = engine.scene_manager.create_active();
        scene
            .set_initial_world_origin(WorldOrigin {
                base_cells: origin,
                ..Default::default()
            })
            .unwrap();
        let owner = scene.add_terrain_instance("Ecosystem A", instance);
        let other = scene.add_terrain_instance("Ecosystem B", other_instance);
        let camera = scene.add_camera(Camera::new_perspective(50., 1.6, 0.1));
        scene.active_camera = Some(camera);
        let mut sun = Light::new_directional(Vec3::ONE, 4.);
        sun.cast_shadows = true;
        let light = scene.add_light(sun);
        scene
            .edit_node(light)
            .set_position(40., 100., 90.)
            .look_at(Vec3::new(65., 0., 32.));
        let mut config = TerrainRenderConfig::default();
        config.camera_focus.load_radius_m = 30.;
        config.camera_focus.unload_radius_m = 40.;
        config.content.residency.max_pages = 128;
        config.content.residency.max_cpu_bytes = 64 * 1024 * 1024;
        engine.renderer.set_terrain_config(config.clone()).unwrap();
        Self {
            options,
            owner,
            other,
            camera,
            instance: id,
            other_instance: other_id,
            manifests,
            linear_manifest,
            origin,
            shift: Vec3::ZERO,
            phase: 0,
            started: Instant::now(),
            frame_started: Instant::now(),
            rendered_frames: 0,
            stable_started: None,
            settled: 0,
            capture: None,
            observations: Vec::new(),
            timings: Vec::new(),
            last_timing: 0,
            config,
            harvested: None,
            done: false,
        }
    }
    fn update_scene(&mut self, engine: &mut Engine) {
        self.frame_started = Instant::now();
        if self.done {
            return;
        }
        assert!(
            self.started.elapsed() < Duration::from_secs(180),
            "phase {} timeout: {:?}",
            PHASES[self.phase],
            engine.renderer.terrain_content_stats()
        );
        self.config.content.grass = self.phase != 1;
        self.config.content.tree_shadows = self.phase != 2;
        engine
            .renderer
            .set_terrain_config(self.config.clone())
            .unwrap();
        let (eye, target) = if self.phase == 4 {
            (Vec3::new(700., 80., 800.), Vec3::new(700., 0., 700.))
        } else {
            (Vec3::new(65., 37., 93.), Vec3::new(65., 2., 31.))
        };
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .edit_node(self.camera)
            .set_position_vec(eye - self.shift)
            .look_at(target - self.shift);
        let stats = engine.renderer.terrain_content_stats();
        assert!(stats.last_error.is_none(), "content error {stats:?}");
        let linear = engine.renderer.terrain_linear_stats();
        assert!(
            linear.last_error.is_none(),
            "linear content error {linear:?}"
        );
        if stats.is_settled && linear.is_settled && engine.renderer.terrain_stats().is_settled {
            let stable = self.stable_started.get_or_insert_with(Instant::now);
            // Warm every phase in wall time before collecting comparable samples.
            // Short frame-count-only windows can mix adaptive GPU power states.
            if stable.elapsed() >= Duration::from_millis(self.options.warmup_ms) {
                self.settled += 1;
            }
        } else {
            self.settled = 0;
            self.stable_started = None;
        }
    }
    fn harvest(&mut self, engine: &mut Engine) {
        let object = engine
            .renderer
            .terrain_content_visible_objects()
            .iter()
            .find(|o| o.instance_id == self.instance && o.interactive)
            .expect("visible interactive tree")
            .clone();
        assert!(object.is_current(engine.scene_manager.active_scene().unwrap(), &engine.assets));
        let manifest = self
            .manifests
            .iter()
            .find(|m| m.kind == ContentKind::Tree)
            .unwrap();
        let limits = TerrainContentStateLimits::default();
        let mut state = TerrainContentState::default();
        let key = state
            .bind_manifest(self.instance, manifest, limits)
            .unwrap();
        state.suppress(&key, &object.object_id, limits).unwrap();
        let other = state
            .bind_manifest(self.other_instance, manifest, limits)
            .unwrap();
        assert!(!state.is_suppressed(&other, &object.object_id).unwrap());
        let bridge = myth::terrain::linear_content::linear_object_id(
            &self.linear_manifest.namespace,
            "00000000-0000-4000-8000-000000000103",
        )
        .unwrap();
        let linear_key = state
            .bind_linear_manifest(self.instance, &self.linear_manifest, limits)
            .unwrap();
        state.suppress(&linear_key, &bridge, limits).unwrap();
        state
            .save_atomic(self.options.output.join("world-state.json"), limits)
            .unwrap();
        drop(state);
        let restored =
            TerrainContentState::load(self.options.output.join("world-state.json"), limits)
                .unwrap();
        engine
            .renderer
            .set_terrain_content_state(restored.snapshot(&key).unwrap())
            .unwrap();
        engine
            .renderer
            .set_terrain_linear_state(restored.snapshot(&linear_key).unwrap())
            .unwrap();
        self.harvested = Some(object.object_id);
    }
    fn render_frame(&mut self, engine: &mut Engine) {
        if self.done {
            return;
        }
        if self.capture.is_none()
            && self.settled >= self.options.settled_frames
            && (self.options.headless || self.started.elapsed() >= Duration::from_secs(2))
        {
            self.capture = Some(engine.request_frame_readback().unwrap());
        }
        assert!(engine.render_active_scene());
        engine.poll_device();
        let _submission_wall_ms = self.frame_started.elapsed().as_secs_f64() * 1000.;
        self.rendered_frames += 1;
        let queue_wait_started = Instant::now();
        // Keep timestamps/readbacks close to the observed phase even when the
        // empty or grass-disabled scene can be submitted faster than the GPU.
        if self.rendered_frames.is_multiple_of(3) {
            engine
                .renderer
                .device()
                .unwrap()
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let _gpu_queue_wait_ms = queue_wait_started.elapsed().as_secs_f64() * 1000.;
        #[cfg(feature = "rdg_bench_support")]
        if self.settled >= self.options.warmup_frames {
            if let Some(t) = engine.renderer.latest_rdg_gpu_timings() {
                if t.renderer_frame() != self.last_timing {
                    self.last_timing = t.renderer_frame();
                    self.timings.push(json!({"frame":t.renderer_frame(),"lag":t.sample_lag(),"total_ms":t.gpu_total_ms(),"map_errors":t.map_errors(),"dropped_samples":t.dropped_samples(),"observed_unix_ms":SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis(),"submission_wall_ms":_submission_wall_ms,"gpu_queue_wait_ms":_gpu_queue_wait_ms,"passes":t.passes().iter().map(|p|json!({"name":p.name(),"ms":p.duration_ms()})).collect::<Vec<_>>()}));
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
                    .join(format!("{:02}-{}.png", self.phase, PHASES[self.phase]));
                image::save_buffer(
                    &path,
                    &image.pixels,
                    image.width,
                    image.height,
                    image::ColorType::Rgba8,
                )
                .unwrap();
                let stats = engine.renderer.terrain_content_stats();
                let visible = engine.renderer.terrain_content_visible_objects();
                if self.phase == 0 {
                    assert!(
                        stats.grass_instances > 0
                            && stats.tree_instances > 0
                            && stats.rock_instances > 0
                    );
                }
                let linear = engine.renderer.terrain_linear_stats();
                if self.phase == 0 {
                    assert_eq!(linear.author_ids.len(), 4);
                    assert!(linear.drawn_meshes > 0);
                }
                if (3..=7).contains(&self.phase) && self.phase != 4 {
                    assert!(
                        linear.suppressed_meshes > 0,
                        "disabled bridge state was lost"
                    );
                }
                if self.phase == 1 {
                    assert_eq!(stats.grass_instances, 0);
                }
                if (3..=7).contains(&self.phase) && self.phase != 4 {
                    let harvested = self.harvested.as_ref().unwrap();
                    assert!(
                        !visible
                            .iter()
                            .any(|o| o.instance_id == self.instance && &o.object_id == harvested)
                    );
                    assert!(
                        visible
                            .iter()
                            .any(|o| o.instance_id == self.other_instance
                                && &o.object_id == harvested)
                    );
                    assert_eq!(stats.suppressed_instances, 1);
                }
                if self.phase == 4 {
                    assert_eq!(stats.draw_instances, 0);
                    assert!(stats.residency.iter().all(|s| s.resident_pages == 0));
                }
                if self.phase == 8 {
                    assert_eq!(
                        stats.streams + stats.retiring_streams + stats.draw_instances,
                        0
                    );
                }
                if self.phase == 4 || self.phase == 8 {
                    assert_eq!(linear.active_gpu_bytes + linear.retired_gpu_bytes, 0);
                }
                assert_eq!(
                    engine.scene_manager.active_scene().unwrap().meshes.len(),
                    0,
                    "generated content mutated author scene"
                );
                self.observations.push(json!({"phase":PHASES[self.phase],"image":path,"stats":stats,"linear":linear,"terrain":engine.renderer.terrain_stats(),"timings":std::mem::take(&mut self.timings),
                "objects":visible.iter().map(|o|json!({"instance":o.instance_id.to_string(),"namespace":o.namespace.to_string(),"id":o.object_id,"position":o.position,"world_matrix":o.world_matrix,"kind":o.kind})).collect::<Vec<_>>()}));
                println!(
                    "{}: {} draws / {} shadows",
                    PHASES[self.phase], stats.draw_instances, stats.shadow_instances
                );
                self.capture = None;
                self.phase += 1;
                self.settled = 0;
                self.stable_started = None;
                self.started = Instant::now();
                if self.phase == 3 {
                    self.harvest(engine);
                }
                if self.phase == 7 {
                    myth::app::rebase_terrain_world(
                        engine.scene_manager.active_scene_mut().unwrap(),
                        &mut [],
                        &mut [],
                        &mut [],
                        [self.origin[0] + 32, self.origin[1] + 16],
                        4.,
                    )
                    .unwrap();
                    self.shift = Vec3::new(32., 4., 16.);
                }
                if self.phase == 8 {
                    let scene = engine.scene_manager.active_scene_mut().unwrap();
                    scene.remove_node(self.owner);
                    scene.remove_node(self.other);
                }
                if self.phase == PHASES.len() || self.options.stationary {
                    std::fs::write(self.options.output.join("validation.json"),serde_json::to_vec_pretty(&json!({"milestone":"P6-P8","headless":self.options.headless,"high_address":self.options.high,"basic":self.options.basic,
                    "observations":self.observations,"gpu_queue_limit_frames":3,"stationary":self.options.stationary,"settled_frames":self.options.settled_frames,"warmup_frames":self.options.warmup_frames,"warmup_ms":self.options.warmup_ms,"sleep_ms":self.options.sleep_ms,"optimized":!cfg!(debug_assertions),"checks":{"independent_content_residency":true,"harvest_restart_and_instance_isolation":!self.options.stationary,"no_generated_author_nodes":true,"unload_reload":!self.options.stationary,"owner_removal":!self.options.stationary},
                    "measurement_scope":"Fixed-camera grass on/off includes coverage/overdraw and geometry cost; GPU pass timings are not a pipeline fragment invocation counter. Prototypes are shared author-owned resources."})).unwrap()).unwrap();
                    self.done = true;
                }
            }
        }
    }
}
impl AppHandler for Demo {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        Self::create(engine)
    }
    fn update(&mut self, engine: &mut Engine, window: &dyn Window, _: &FrameState) {
        self.update_scene(engine);
        window.set_title(&format!("Myth P6-P8 | {}", PHASES[self.phase.min(8)]));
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
            engine.update(1. / 60.);
            demo.render_frame(&mut engine);
            if demo.options.sleep_ms > 0 {
                std::thread::sleep(Duration::from_millis(demo.options.sleep_ms));
            }
        }
        Ok(())
    } else {
        App::new()
            .with_title("Myth Terrain Ecosystem")
            .run::<Demo>()
    }
}
