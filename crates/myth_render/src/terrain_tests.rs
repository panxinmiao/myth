// Included inside renderer::tests to exercise the renderer's real device and
// retained caches, including their post-submission lifetime.
#[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
mod terrain_gpu {
    use super::*;
    use myth_scene::{TerrainInstance, WorldOrigin};
    use myth_terrain::cook::{
        CookRecipe, PublishFault, cook, fixture_input, import_samples, publish,
    };
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    struct Fixture(std::path::PathBuf);
    impl Fixture {
        fn new() -> Self {
            Self::with_relief(false)
        }
        fn with_relief(relief: bool) -> Self {
            Self::with_coverage(relief, myth_terrain::Coverage::Solid)
        }
        fn with_coverage(relief: bool, coverage: myth_terrain::Coverage) -> Self {
            let name = format!(
                "myth-terrain-gpu-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            );
            let path = std::env::temp_dir().join(name);
            std::fs::create_dir_all(&path).unwrap();
            let mut input = fixture_input(true);
            input.tile_origin = [-1_000_000_000, 1_000_000_000];
            input.coverage.fill(coverage as u8);
            if !relief {
                input.heights_m.fill(0.0);
            }
            let mut source = import_samples(&input).unwrap();
            publish(
                &mut source,
                &path.join("source.myth-terrain"),
                3,
                PublishFault::None,
            )
            .unwrap();
            let mut cooked = cook(&source, &CookRecipe::default()).unwrap();
            publish(
                &mut cooked,
                &path.join("world.myth-terrain"),
                3,
                PublishFault::None,
            )
            .unwrap();
            Self(path)
        }
        fn scene(&self) -> (AssetServer, Scene, NodeHandle, NodeHandle) {
            let assets = AssetServer::new();
            let terrain = assets
                .load_terrain(self.0.join("world.myth-terrain"))
                .unwrap();
            let root = assets.terrains.get(terrain).unwrap().root.clone();
            let mut scene = Scene::new();
            scene
                .set_initial_world_origin(WorldOrigin {
                    base_cells: [
                        root.base_tile_bounds.min_x * i64::from(root.grid.tile_cells),
                        root.base_tile_bounds.min_z * i64::from(root.grid.tile_cells),
                    ],
                    cell_size_m: root.grid.cell_size_m,
                    ..Default::default()
                })
                .unwrap();
            let ground = assets
                .materials
                .add(PhysicalMaterial::new(Vec4::new(0.08, 0.6, 0.12, 1.0)));
            let mut instance = TerrainInstance::new(terrain);
            instance.material_bindings.insert("ground".into(), ground);
            let owner = scene.add_terrain_instance("terrain", instance);
            let cube = scene.spawn_box(
                6.0,
                6.0,
                6.0,
                PhysicalMaterial::new(Vec4::new(0.8, 0.05, 0.04, 1.0)),
                &assets,
            );
            scene.edit_node(cube).set_position(22.0, 3.0, 25.0);
            let mut light = Light::new_directional(Vec3::ONE, 2.0);
            light.cast_shadows = true;
            light.shadow.as_mut().unwrap().map_size = 128;
            let light = scene.add_light(light);
            scene
                .edit_node(light)
                .set_position(14.0, 50.0, 35.0)
                .look_at(Vec3::new(32.0, 0.0, 24.0));
            let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
            camera.set_viewport_size(128.0, 128.0);
            camera.set_aa_mode(AntiAliasingMode::taa());
            let camera = scene.add_camera(camera);
            scene
                .edit_node(camera)
                .set_position(32.0, 27.0, 62.0)
                .look_at(Vec3::new(32.0, 0.0, 24.0));
            scene
                .background
                .set_mode(BackgroundMode::Color(Vec4::new(0.01, 0.01, 0.02, 1.0)));
            scene.update_matrix_world();
            (assets, scene, owner, camera)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn draw(
        renderer: &mut Renderer,
        scene: &mut Scene,
        camera: NodeHandle,
        assets: &AssetServer,
        index: u64,
        cut: u32,
    ) {
        scene.update_matrix_world();
        let mut snapshot = scene.camera_mut(camera).unwrap().extract_render_camera();
        snapshot.camera_cut = cut;
        render_frame(renderer, scene, snapshot, assets, index);
    }
    fn settle(
        renderer: &mut Renderer,
        scene: &mut Scene,
        camera: NodeHandle,
        assets: &AssetServer,
    ) -> u64 {
        let deadline = Instant::now() + Duration::from_secs(30);
        for index in 0..10000 {
            draw(renderer, scene, camera, assets, index, 0);
            if renderer.terrain_stats().active_pages > 0 && renderer.terrain_stats().is_settled {
                return index;
            }
            assert!(
                Instant::now() < deadline,
                "terrain GPU timeout: {:?}",
                renderer.terrain_stats()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        unreachable!()
    }

    fn green_pixels(pixels: &[u8]) -> usize {
        pixels
            .chunks_exact(4)
            .filter(|p| p[1] > p[0].saturating_add(15) && p[1] > p[2].saturating_add(15))
            .count()
    }

    fn shared_layer_textures(
        assets: &AssetServer,
        material: myth_assets::MaterialHandle,
    ) -> [myth_assets::TextureHandle; 2] {
        let mut textures = Vec::new();
        assets
            .materials
            .get(material)
            .unwrap()
            .visit_textures(&mut |source| {
                if let myth_resources::texture::TextureSource::Asset(handle) = source {
                    textures.push(*handle);
                }
            });
        assert_eq!(textures.len(), 3);
        [textures[1], textures[2]]
    }

    #[cfg(feature = "rdg_bench_support")]
    mod detached_surface {
        use super::super::render_publication::{depth_buffer, diff, read_buffer, read_depth};
        use super::*;

        fn prepare_scene(scene: &mut Scene, camera: NodeHandle) {
            scene.ssao.set_enabled(false);
            scene.bloom.set_enabled(false);
            scene
                .camera_mut(camera)
                .unwrap()
                .set_aa_mode(AntiAliasingMode::None);
        }

        fn time(tick: u64) -> FrameTime {
            FrameTime {
                time: tick as f32 / 60.0,
                delta_time: 1.0 / 60.0,
                frame_count: tick,
            }
        }

        fn image(renderer: &mut Renderer, depth: &wgpu::Buffer) -> (Vec<u8>, Vec<u8>) {
            (
                renderer.readback_pixels().unwrap(),
                read_buffer(renderer.device().unwrap(), depth),
            )
        }

        fn peak_height(renderer: &Renderer, scene: &Scene, assets: &AssetServer) -> f64 {
            renderer
                .terrain_raycast(scene, assets, [17.0, 20.0, 19.0], [0.0, -1.0, 0.0], 100.0)
                .unwrap()
                .unwrap()
                .position[1]
        }

        fn begin_lod_transition(
            renderer: &mut Renderer,
            scene: &mut Scene,
            camera: NodeHandle,
            assets: &AssetServer,
        ) -> (u64, f64) {
            let mut config = renderer.terrain_config().clone();
            config.camera_focus.load_radius_m = 100.0;
            config.camera_focus.unload_radius_m = 120.0;
            config.camera_focus.max_error_pixels = 0.001;
            config.runtime.morph_duration_s = 1.0;
            config.max_upload_bytes_per_frame = 256 * 1024;
            renderer.set_terrain_config(config.clone()).unwrap();
            let start = settle(renderer, scene, camera, assets) + 1;
            let initial = peak_height(renderer, scene, assets);
            config.camera_focus.load_radius_m = 0.0;
            config.camera_focus.unload_radius_m = 0.0;
            config.camera_focus.max_error_pixels = 1e9;
            renderer.set_terrain_config(config).unwrap();
            scene
                .edit_node(camera)
                .set_position(32.0, 27.0, 90.0)
                .look_at(Vec3::new(32.0, 0.0, 24.0));
            (start, initial)
        }

        #[test]
        fn detached_fully_holed_surface_submits_without_color_or_depth() {
            let fixture = Fixture::with_coverage(false, myth_terrain::Coverage::Hole);
            let (assets, mut scene, owner, camera) = fixture.scene();
            prepare_scene(&mut scene, camera);
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let depth = depth_buffer(&renderer);
            let tick = settle(&mut renderer, &mut scene, camera, &assets) + 1;
            let frame = scene.publish_frame();
            let eye = frame.scene().camera(camera).unwrap().sample();
            let mut detached = ViewInstance::new();
            renderer
                .extract_view(&frame, &mut detached, &eye, &assets, time(tick))
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .expect("an admitted empty surface submits");
            let empty = image(&mut renderer, &depth);
            assert_eq!(green_pixels(&empty.0), 0);
            drop(frame);

            scene.remove_node(owner);
            let frame = scene.publish_frame();
            let mut ordinary = ViewInstance::new();
            renderer
                .begin_view(&frame, &mut ordinary, &eye, &assets, time(tick + 1))
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            let removed = image(&mut renderer, &depth);
            assert_eq!(
                diff(&empty.0, &removed.0),
                0,
                "a hole must leave every color pixel intact"
            );
            assert_eq!(
                diff(&empty.1, &removed.1),
                0,
                "a hole must leave every depth pixel intact"
            );
        }

        #[test]
        fn detached_terrain_surface_retries_cold_and_replaced_generations() {
            let original = Fixture::new();
            let replacement = Fixture::with_relief(true);
            let (assets, mut scene, owner, camera) = original.scene();
            prepare_scene(&mut scene, camera);
            let second = scene.add_camera(Camera::new_perspective(60.0, 1.0, 0.1));
            prepare_scene(&mut scene, second);
            scene
                .edit_node(second)
                .set_position(44.0, 29.0, 65.0)
                .look_at(Vec3::new(20.0, 0.0, 17.0));
            let handle = scene.terrain_instance(owner).unwrap().asset;
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let mut view = ViewInstance::new();
            let mut old_image = None;
            let mut old_height = None;
            let mut producer = OwnedViewExtractor::default();
            let mut old_packet = None;
            let mut old_demand = None;
            let depth = depth_buffer(&renderer);
            let mut tick = 0;
            for generation in 0..2 {
                let ready = renderer.publish_ready_terrain().unwrap();
                if generation == 1 {
                    tokio::runtime::Runtime::new()
                        .unwrap()
                        .block_on(
                            assets.reload_terrain_async(
                                handle,
                                replacement.0.join("world.myth-terrain"),
                            ),
                        )
                        .unwrap();
                }
                let frame = scene.publish_frame();
                let eye = frame.scene().camera(camera).unwrap().sample();
                let other = frame.scene().camera(second).unwrap().sample();
                let demand = std::thread::scope(|scope| {
                    scope
                        .spawn(|| crate::TerrainDemand::capture(&frame, &assets, &[eye, other]))
                        .join()
                        .unwrap()
                        .unwrap()
                });
                assert!(crate::TerrainDemand::capture(&frame, &assets, &[]).is_err());
                assert!(
                    producer
                        .capture_with_ready_terrain(&frame, &eye, &assets, time(0), &ready, &[])
                        .is_err(),
                    "the handoff cannot supply a cold or replaced source"
                );
                drop(ready);
                let err = renderer
                    .extract_view(&frame, &mut view, &eye, &assets, time(0))
                    .err()
                    .expect("selected terrain source has no matching resident cut");
                assert!(err.to_string().contains("terrain"), "{err}");
                assert_eq!(view.submission_serial(), generation);
                if let Some(stale) = &old_demand {
                    assert!(renderer.maintain_terrain(stale, time(tick)).is_err());
                }
                let deadline = Instant::now() + Duration::from_secs(30);
                let ready = loop {
                    tick += 1;
                    let first = renderer.maintain_terrain(&demand, time(tick)).unwrap();
                    drop(first);
                    let charged = renderer.terrain_stats().upload_bytes_this_frame;
                    let ready = renderer.maintain_terrain(&demand, time(tick)).unwrap();
                    let stats = renderer.terrain_stats();
                    assert!(
                        (charged..=renderer.terrain_config().max_upload_bytes_per_frame)
                            .contains(&stats.upload_bytes_this_frame)
                    );
                    if stats.is_settled && stats.active_pages > 0 {
                        break ready;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "maintenance timed out: {stats:?}"
                    );
                    std::thread::sleep(Duration::from_millis(2));
                };
                if let Some(stale) = old_demand.replace(demand) {
                    assert!(renderer.maintain_terrain(&stale, time(tick + 1)).is_err());
                }
                let height = peak_height(&renderer, frame.scene(), &assets);
                let mut packet = |sample| {
                    producer
                        .capture_with_ready_terrain(
                            &frame,
                            sample,
                            &assets,
                            time(tick),
                            &ready,
                            &[],
                        )
                        .unwrap()
                };
                let mut owned = ViewInstance::new();
                drop(
                    renderer
                        .begin_snapshot_view(&mut owned, packet(&eye))
                        .unwrap(),
                );
                assert_eq!(
                    owned.submission_serial(),
                    0,
                    "a cancelled draw cannot commit"
                );
                renderer
                    .begin_snapshot_view(&mut owned, packet(&eye))
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                    .render_with_output()
                    .unwrap();
                let expected = image(&mut renderer, &depth);
                renderer
                    .begin_snapshot_view(&mut ViewInstance::new(), packet(&other))
                    .unwrap()
                    .render_with_output()
                    .unwrap();
                assert!(diff(&expected.0, &renderer.readback_pixels().unwrap()) > 200);
                let receipt = renderer
                    .extract_view(&frame, &mut view, &eye, &assets, time(tick))
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                    .render_with_output()
                    .expect("retry draws the new ready cut");
                assert_eq!(receipt.scene_frame, frame.id());
                let actual = image(&mut renderer, &depth);
                assert_eq!(diff(&expected.0, &actual.0), 0, "detached/owned color");
                assert_eq!(diff(&expected.1, &actual.1), 0, "detached/owned depth");
                assert!(green_pixels(&actual.0) > 200);
                if let Some(previous_image) = old_image.replace(actual) {
                    let color_changed = diff(&expected.0, &previous_image.0);
                    let depth_changed = diff(&expected.1, &previous_image.1);
                    assert!(
                        color_changed > 200 && depth_changed > 200,
                        "new relief must be visible"
                    );
                    eprintln!(
                        "terrain cold maintenance replacement: {color_changed} color pixels, {depth_changed} depth pixels"
                    );
                    assert!(height > old_height.unwrap() + 0.5);
                    renderer
                        .begin_snapshot_view(&mut ViewInstance::new(), old_packet.take().unwrap())
                        .unwrap()
                        .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                        .render_with_output()
                        .unwrap();
                    let replay = image(&mut renderer, &depth);
                    assert_eq!(diff(&previous_image.0, &replay.0), 0, "old owned color");
                    assert_eq!(diff(&previous_image.1, &replay.1), 0, "old owned depth");
                } else {
                    old_packet = Some(packet(&eye));
                }
                old_height = Some(height);
            }
            let stale = old_demand.unwrap();
            scene
                .edit_node(camera)
                .set_position(180.0, 60.0, 190.0)
                .look_at(Vec3::new(32.0, 0.0, 24.0));
            let frame = scene.publish_frame();
            let moved = frame.scene().camera(camera).unwrap().sample();
            let moved_demand = crate::TerrainDemand::capture(&frame, &assets, &[moved]).unwrap();
            renderer
                .maintain_terrain(&moved_demand, time(tick + 1))
                .unwrap();
            assert!(renderer.maintain_terrain(&stale, time(tick + 2)).is_err());
            assert!(
                renderer
                    .maintain_terrain(&moved_demand, time(tick))
                    .is_err()
            );
            drop(frame);
            scene.remove_node(owner);
            let frame = scene.publish_frame();
            let eye = frame.scene().camera(camera).unwrap().sample();
            let empty = crate::TerrainDemand::capture(&frame, &assets, &[eye]).unwrap();
            renderer.maintain_terrain(&empty, time(tick + 2)).unwrap();
            assert!(renderer.maintain_terrain(&stale, time(tick + 2)).is_err());
            assert_eq!(renderer.terrain_stats().active_pages, 0);
        }

        #[test]
        fn detached_terrain_surface_preserves_textured_pages_after_source_unload() {
            use myth_resources::{ColorSpace, Image, ImageDimension, PixelFormat, Texture};

            let fixture = Fixture::new();
            let (assets, mut scene, owner, camera) = fixture.scene();
            prepare_scene(&mut scene, camera);
            let source = scene.terrain_instance(owner).unwrap().asset;
            let source_image = assets.images.add(Image::new(
                32,
                32,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some([48, 180, 32, 255].repeat(32 * 32)),
            ));
            let mut texture = Texture::new_2d(Some("detached terrain ground"), source_image);
            texture.color_space = ColorSpace::Srgb;
            let source_texture = assets.textures.add(texture);
            let ground = assets
                .materials
                .add(PhysicalMaterial::new(Vec4::ONE).with_map(source_texture));
            scene.edit_terrain_instance(owner, |instance| {
                instance.material_bindings.insert("ground".into(), ground);
            });
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let depth = depth_buffer(&renderer);
            let tick = settle(&mut renderer, &mut scene, camera, &assets) + 1;
            let frame = scene.publish_frame();
            let id = frame.id();
            let eye = frame.scene().camera(camera).unwrap().sample();
            let mut ordinary = ViewInstance::new();
            renderer
                .begin_view(&frame, &mut ordinary, &eye, &assets, time(tick))
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render();
            let expected = image(&mut renderer, &depth);
            assert!(
                green_pixels(&expected.0) > 200,
                "authored texture must reach the terrain draw"
            );
            let mut detached = ViewInstance::new();
            let frozen = renderer
                .extract_view(&frame, &mut detached, &eye, &assets, time(tick))
                .unwrap();
            drop(frame);
            // The producer owns the scene again while the consumer still holds this view.
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    scene.remove_node(owner);
                    assets.remove_terrain(source);
                    assets.materials.remove(ground);
                    assets.textures.remove(source_texture);
                    assets.images.remove(source_image);
                });
            });
            let receipt = frozen
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .expect("frozen textured terrain submits after unload");
            assert_eq!(receipt.scene_frame, id);
            let actual = image(&mut renderer, &depth);
            assert_eq!(diff(&expected.0, &actual.0), 0, "detached terrain color");
            assert_eq!(diff(&expected.1, &actual.1), 0, "detached terrain depth");
            let next = scene.publish_frame();
            renderer
                .begin_view(&next, &mut ordinary, &eye, &assets, time(tick + 1))
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render();
            let removed = image(&mut renderer, &depth);
            assert_eq!(green_pixels(&removed.0), 0);
            assert!(
                diff(&expected.1, &removed.1) > 200,
                "the removed surface wrote depth"
            );
        }

        #[test]
        fn detached_terrain_surface_batch_replays_an_inflight_lod_transition() {
            let fixture = Fixture::with_relief(true);
            let (assets, mut scene, owner, camera) = fixture.scene();
            prepare_scene(&mut scene, camera);
            let source = scene.terrain_instance(owner).unwrap().asset;
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let depth = depth_buffer(&renderer);
            let (start, initial) = begin_lod_transition(&mut renderer, &mut scene, camera, &assets);
            let mut ordinary = ViewInstance::new();
            let mut initial_depth = None;
            let deadline = Instant::now() + Duration::from_secs(40);
            for tick in start.. {
                assert!(
                    Instant::now() < deadline,
                    "terrain did not enter a visible LOD transition"
                );
                let frame = scene.publish_frame();
                let eye = frame.scene().camera(camera).unwrap().sample();
                renderer
                    .begin_view(&frame, &mut ordinary, &eye, &assets, time(tick))
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                    .render();
                let current = peak_height(&renderer, frame.scene(), &assets);
                if initial_depth.is_none() {
                    initial_depth = Some(read_buffer(renderer.device().unwrap(), &depth));
                }
                if renderer.terrain_stats().morphing_pages == 0 || initial - current < 0.2 {
                    continue;
                }
                let expected = image(&mut renderer, &depth);
                assert!(
                    diff(initial_depth.as_ref().unwrap(), &expected.1) > 0,
                    "the stationary camera must see the partially morphed surface"
                );
                assert!(green_pixels(&expected.0) > 200);
                // Check the ordinary GPU reference against the triangulated
                // visual surface, so replaying the same wrong blend cannot pass.
                let author = frame.scene().camera(camera).unwrap();
                let camera_matrix = author.unjittered_view_projection_matrix();
                let peak = camera_matrix.project_point3(Vec3::new(17.0, current as f32, 19.0));
                let x = ((peak.x + 1.0) * 64.0).floor() as u32;
                let y = ((1.0 - peak.y) * 64.0).floor() as u32;
                assert!(x < 128 && y < 128);
                let pixel = (128 * y + x) as usize * 4;
                assert!(green_pixels(&expected.0[pixel..pixel + 4]) > 0);
                let ray = author
                    .screen_ray(
                        glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5),
                        glam::Vec2::splat(128.0),
                    )
                    .unwrap();
                let hit = renderer
                    .terrain_raycast(
                        frame.scene(),
                        &assets,
                        ray.origin.as_dvec3().to_array(),
                        ray.direction.as_dvec3().to_array(),
                        250.0,
                    )
                    .unwrap()
                    .unwrap();
                let sampled = f32::from_le_bytes(expected.1[pixel..pixel + 4].try_into().unwrap());
                let projected = camera_matrix
                    .project_point3(Vec3::from_array(hit.position.map(|v| v as f32)))
                    .z;
                assert!(
                    (sampled - projected).abs() < 2e-7,
                    "terrain depth {sampled} vs. visual ray {projected}"
                );
                let id = frame.id();
                let mut views = [ViewInstance::new(), ViewInstance::new()];
                let mut batch = renderer
                    .extract_views(
                        &frame,
                        views.iter_mut().map(|view| (view, &eye)),
                        &assets,
                        time(tick),
                    )
                    .unwrap();
                drop(frame);
                scene.remove_node(owner);
                assets.remove_terrain(source);
                for index in [1, 0] {
                    let output = batch
                        .take_view(index)
                        .unwrap()
                        .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                        .render_with_output()
                        .expect("each view replays the selected cut");
                    assert_eq!(output.scene_frame, id);
                    let actual = image(batch.renderer, &depth);
                    assert_eq!(
                        diff(&expected.0, &actual.0),
                        0,
                        "transition color for view {index}"
                    );
                    assert_eq!(
                        diff(&expected.1, &actual.1),
                        0,
                        "transition depth for view {index}"
                    );
                }
                break;
            }
        }

        fn visible_morph_tick(
            renderer: &mut Renderer,
            scene: &mut Scene,
            camera: NodeHandle,
            assets: &AssetServer,
            start: u64,
            initial: f64,
        ) -> u64 {
            let deadline = Instant::now() + Duration::from_secs(40);
            for t in start.. {
                assert!(Instant::now() < deadline, "never entered the visible morph");
                draw(renderer, scene, camera, assets, t, 0);
                let stats = renderer.terrain_stats();
                if stats.morphing_pages > 0
                    && stats.retired_gpu_bytes == 0
                    && initial - peak_height(renderer, scene, assets) > 0.2
                {
                    return t;
                }
            }
            unreachable!()
        }

        struct ReferenceView<'a> {
            view: ViewInstance,
            sample: myth_scene::CameraSample,
            assets: &'a AssetServer,
            depth: wgpu::Buffer,
        }
        impl<'a> ReferenceView<'a> {
            fn new(
                renderer: &Renderer,
                sample: myth_scene::CameraSample,
                assets: &'a AssetServer,
            ) -> Self {
                Self {
                    view: ViewInstance::new(),
                    sample,
                    assets,
                    depth: depth_buffer(renderer),
                }
            }

            fn draw(
                &mut self,
                renderer: &mut Renderer,
                frame: &myth_scene::SceneFrame<'_>,
                tick: u64,
                companions: &[crate::TransparentCompanion],
            ) -> (Vec<u8>, Vec<u8>) {
                renderer
                    .begin_view(
                        crate::ViewWorld::with_transparent_companions(frame, companions),
                        &mut self.view,
                        &self.sample,
                        self.assets,
                        time(tick),
                    )
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&self.depth))
                    .render_with_output()
                    .expect("ordinary reference draw must submit");
                image(renderer, &self.depth)
            }
        }

        #[test]
        fn owned_terrain_lease_replays_old_phases_and_retired_pages() {
            let fixture = Fixture::with_relief(true);
            let (assets, mut scene, owner, camera) = fixture.scene();
            prepare_scene(&mut scene, camera);
            let source = scene.terrain_instance(owner).unwrap().asset;
            let cube = scene.meshes.iter().next().unwrap().0;
            let transparent = |color| {
                let material = UnlitMaterial::new(color).with_alpha_mode(AlphaMode::Blend);
                material.set_depth_write(false);
                assets.materials.add(material)
            };
            scene.meshes.get_mut(cube).unwrap().material = transparent(Vec4::ZERO);
            let companions = [crate::TransparentCompanion {
                source: cube,
                material: transparent(Vec4::new(0.05, 0.2, 1.0, 0.85)),
            }];
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let (start, initial) = begin_lod_transition(&mut renderer, &mut scene, camera, &assets);
            let phase =
                visible_morph_tick(&mut renderer, &mut scene, camera, &assets, start, initial);
            let generation = renderer.terrain_stats().active_cuts[0].generation;
            let before = peak_height(&renderer, &scene, &assets);
            let mut producer = OwnedViewExtractor::default();
            producer.enable_scene_stream();
            let first = scene.publish_frame();
            let camera_sample = first.scene().camera(camera).unwrap().sample();
            let mut reference = ReferenceView::new(&renderer, camera_sample, &assets);
            let old_expected = reference.draw(&mut renderer, &first, phase, &[]);
            drop(first);
            let old_material_bytes = renderer.terrain_stats().gpu_material_bytes;
            let phase_bytes = renderer.terrain_stats().morphing_pages as u64
                * std::mem::size_of::<myth_resources::material::TerrainPbrUniforms>() as u64;
            assert!(phase_bytes > 0);
            let ready = renderer.publish_ready_terrain().unwrap();
            let tick = phase + 12;
            // The renderer samples the next morph time on a new publication. The
            // delayed extractor still selects A's ready pages for the same placement.
            let shared_frame = scene.publish_frame();
            let old_id = shared_frame.id();
            let (new_expected, advanced, [old_phase, oldest]) = std::thread::scope(|scope| {
                let (world, receive) =
                    std::sync::mpsc::sync_channel::<myth_scene::SceneFrame<'_>>(0);
                let producer = &mut producer;
                let assets = &assets;
                let worker = scope.spawn(move || {
                    let frame = receive.recv().unwrap();
                    assert!(
                        producer
                            .capture_with_ready_terrain(
                                &frame,
                                &camera_sample,
                                &AssetServer::new(),
                                time(phase),
                                &ready,
                                &[]
                            )
                            .is_err(),
                        "ready pages belong to their originating asset namespace"
                    );
                    std::array::from_fn(|_| {
                        producer
                            .capture_with_ready_terrain(
                                &frame,
                                &camera_sample,
                                assets,
                                time(phase),
                                &ready,
                                &[],
                            )
                            .unwrap()
                    })
                });
                // Only the ready pages protect A when the renderer actually draws B.
                let new_expected = reference.draw(&mut renderer, &shared_frame, tick, &[]);
                let advanced = renderer.terrain_stats();
                world.send(shared_frame).unwrap();
                // The world now belongs to the producer. Both threads can do real
                // work without sharing a Renderer or waiting to borrow it back.
                let mut empty = Scene::new();
                empty.ssao.set_enabled(false);
                renderer
                    .extract_view(
                        &empty.publish_frame(),
                        &mut ViewInstance::new(),
                        &camera_sample,
                        assets,
                        time(tick),
                    )
                    .unwrap()
                    .render_with_output()
                    .unwrap();
                (new_expected, advanced, worker.join().unwrap())
            });
            let frame = scene.publish_frame();
            let eye = frame.scene().camera(camera).unwrap().sample();
            assert!(
                diff(&old_expected.1, &new_expected.1) > 0,
                "the two morph phases must differ on the GPU"
            );

            // Use a distinct view to avoid an ordinary view's monotonic submission frontier.
            let old_output = renderer
                .begin_snapshot_view(&mut ViewInstance::new(), old_phase)
                .expect("a later phase of the same cut must preserve the selected old uniforms")
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&reference.depth))
                .render_with_output()
                .unwrap();
            assert_eq!(
                advanced.gpu_material_bytes,
                old_material_bytes + phase_bytes
            );
            assert_eq!(advanced.upload_bytes_this_frame, phase_bytes);
            eprintln!(
                "terrain lease morph active_material_bytes={old_material_bytes} cow_bytes={phase_bytes} held_material_bytes={} uploaded_bytes={}",
                advanced.gpu_material_bytes, advanced.upload_bytes_this_frame
            );
            assert_eq!(old_output.scene_frame, old_id);
            let replayed = image(&mut renderer, &reference.depth);
            let replay_delta = (
                diff(&old_expected.0, &replayed.0),
                diff(&old_expected.1, &replayed.1),
            );
            assert_eq!(
                replay_delta,
                (0, 0),
                "delayed extraction must retain phase A"
            );
            eprintln!(
                "ready terrain delayed capture A color_depth_delta={replay_delta:?}, live B color_depth_delta=({}, {})",
                diff(&new_expected.0, &replayed.0),
                diff(&new_expected.1, &replayed.1)
            );
            assert_eq!(
                renderer.terrain_stats().upload_bytes_this_frame,
                advanced.upload_bytes_this_frame
            );
            let restored = reference.draw(&mut renderer, &frame, tick, &[]);
            assert_eq!(
                diff(&new_expected.0, &restored.0),
                0,
                "new phase color after old replay"
            );
            assert_eq!(
                diff(&new_expected.1, &restored.1),
                0,
                "new phase depth after old replay"
            );
            drop(frame);
            let frame = scene.publish_frame();
            let id = frame.id();
            let expected = reference.draw(&mut renderer, &frame, tick, &companions);
            assert!(
                diff(&new_expected.0, &expected.0) > 5,
                "the companion must draw visible pixels"
            );
            assert!(green_pixels(&expected.0) > 200);
            assert_eq!(
                renderer.terrain_stats().active_cuts[0].generation,
                generation
            );
            assert!(peak_height(&renderer, frame.scene(), &assets) < before);
            let available = producer
                .capture_with_ready_terrain(
                    &frame,
                    &eye,
                    &assets,
                    time(tick),
                    &renderer.publish_ready_terrain().unwrap(),
                    &companions,
                )
                .unwrap();
            drop(frame);
            let next = scene.publish_frame();
            assert_ne!(next.id(), id);
            let newest = reference.draw(&mut renderer, &next, tick + 4, &[]);
            assert!(diff(&new_expected.1, &newest.1) > 0);
            assert_eq!(
                renderer.terrain_stats().active_cuts[0].generation,
                generation
            );
            assert_eq!(
                renderer.terrain_stats().gpu_material_bytes,
                old_material_bytes + 2 * phase_bytes,
                "two older submitted phases are still owned by packets"
            );
            let different_device = renderer
                .capture_resident_view(&mut producer, &next, &eye, &assets, time(tick + 1))
                .unwrap();
            drop(next);
            let (available, different_device) = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        scene.remove_node(owner);
                        assets.remove_terrain(source);
                        assets.materials.remove(companions[0].material);
                        (available, different_device)
                    })
                    .join()
                    .unwrap()
            });
            let mut other =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let mut cold = ViewInstance::new();
            let error = other
                .begin_snapshot_view(&mut cold, different_device)
                .err()
                .expect("another renderer has never admitted these pages");
            assert!(error.to_string().contains("terrain"), "{error}");
            assert_eq!(cold.submission_serial(), 0);
            let next = scene.publish_frame();
            let removed = reference.draw(&mut renderer, &next, tick + 1, &[]);
            assert_eq!(renderer.terrain_stats().active_pages, 0);
            assert_eq!(green_pixels(&removed.0), 0);
            assert!(diff(&expected.1, &removed.1) > 200);
            assert!(renderer.terrain_stats().retired_gpu_bytes > 0);
            let mut replay = ViewInstance::new();
            let output = renderer
                .begin_snapshot_view(&mut replay, available)
                .expect("retired surface and deleted companion material should replay")
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&reference.depth))
                .render_with_output()
                .unwrap();
            assert_eq!(output.scene_frame, id);
            let actual = image(&mut renderer, &reference.depth);
            assert_eq!(
                diff(&expected.0, &actual.0),
                0,
                "owned retired terrain color"
            );
            assert_eq!(
                diff(&expected.1, &actual.1),
                0,
                "owned retired terrain depth"
            );
            renderer
                .begin_snapshot_view(&mut ViewInstance::new(), oldest)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&reference.depth))
                .render_with_output()
                .unwrap();
            let oldest = image(&mut renderer, &reference.depth);
            assert_eq!(
                diff(&old_expected.0, &oldest.0),
                0,
                "first retired phase color after second"
            );
            assert_eq!(
                diff(&old_expected.1, &oldest.1),
                0,
                "first retired phase depth after second"
            );
            assert_eq!(replay.submission_serial(), 1);
            assert_eq!(renderer.terrain_stats().active_pages, 0);
        }

        #[test]
        fn owned_terrain_lease_holds_the_complete_phase_under_material_pressure() {
            let fixture = Fixture::with_relief(true);
            let (assets, mut scene, owner, camera) = fixture.scene();
            prepare_scene(&mut scene, camera);
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let (start, initial) = begin_lod_transition(&mut renderer, &mut scene, camera, &assets);
            let tick =
                visible_morph_tick(&mut renderer, &mut scene, camera, &assets, start, initial);
            let before = renderer.terrain_stats();
            let baseline_height = peak_height(&renderer, &scene, &assets);
            let mut config = renderer.terrain_config().clone();
            config.max_gpu_material_bytes = before.gpu_material_bytes;
            renderer.set_terrain_config(config).unwrap();
            let first = renderer.publish_ready_terrain().unwrap();
            let last = first.clone();
            scene.edit_node(owner).set_visible(false);
            let hidden = scene.publish_frame();
            let eye = hidden.scene().camera(camera).unwrap().sample();
            let hidden_packet = std::thread::scope(|scope| {
                let ready = &first;
                let assets = &assets;
                scope
                    .spawn(move || {
                        OwnedViewExtractor::default()
                            .capture_with_ready_terrain(
                                &hidden,
                                &eye,
                                assets,
                                time(tick),
                                ready,
                                &[],
                            )
                            .unwrap()
                    })
                    .join()
                    .unwrap()
            });
            scene.edit_node(owner).set_visible(true);
            let captured = renderer.terrain_stats();
            assert_eq!(captured.gpu_material_bytes, before.gpu_material_bytes);
            assert_eq!(
                captured.upload_bytes_this_frame,
                before.upload_bytes_this_frame
            );
            let mut reference = ReferenceView::new(&renderer, eye, &assets);
            let frame = scene.publish_frame();
            let held = reference.draw(&mut renderer, &frame, tick + 2, &[]);
            assert_eq!(
                peak_height(&renderer, frame.scene(), &assets),
                baseline_height,
                "a pinned phase cannot advance beyond the material budget"
            );
            let held_upload_bytes = renderer.terrain_stats().upload_bytes_this_frame;
            assert_eq!(held_upload_bytes, 0);
            assert_eq!(
                renderer.terrain_stats().gpu_material_bytes,
                before.gpu_material_bytes
            );
            drop(first);
            let still_held = reference.draw(&mut renderer, &frame, tick + 4, &[]);
            assert_eq!(diff(&held.1, &still_held.1), 0);
            assert_eq!(renderer.terrain_stats().upload_bytes_this_frame, 0);
            drop(last);
            let resumed = reference.draw(&mut renderer, &frame, tick + 6, &[]);
            assert!(peak_height(&renderer, frame.scene(), &assets) < baseline_height);
            assert!(diff(&held.1, &resumed.1) > 0);
            assert_eq!(
                renderer.terrain_stats().gpu_material_bytes,
                before.gpu_material_bytes
            );
            assert!(renderer.terrain_stats().upload_bytes_this_frame > 0);
            eprintln!(
                "terrain lease material budget={} held_upload_bytes={held_upload_bytes} resumed_upload_bytes={}",
                before.gpu_material_bytes,
                renderer.terrain_stats().upload_bytes_this_frame
            );
            renderer
                .begin_snapshot_view(&mut ViewInstance::new(), hidden_packet)
                .unwrap()
                .render_with_output()
                .unwrap();
            assert_eq!(green_pixels(&renderer.readback_pixels().unwrap()), 0);
        }

        #[test]
        fn owned_terrain_lease_reserves_retired_pages_until_final_submission() {
            let fixture = Fixture::new();
            let (assets, mut scene, owner, camera) = fixture.scene();
            prepare_scene(&mut scene, camera);
            let instance = scene.terrain_instance(owner).unwrap().clone();
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let mut index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
            let frame = scene.publish_frame();
            let eye = frame.scene().camera(camera).unwrap().sample();
            let mut reference = ReferenceView::new(&renderer, eye, &assets);
            for _ in 0..3 {
                reference.draw(&mut renderer, &frame, index, &[]);
                index += 1;
            }
            let expected = reference.draw(&mut renderer, &frame, index, &[]);
            let selected = renderer.terrain_stats();
            assert!(green_pixels(&expected.0) > 200 && selected.active_gpu_bytes > 0);
            assert_eq!(selected.retired_gpu_bytes + selected.staged_gpu_bytes, 0);
            let mut config = renderer.terrain_config().clone();
            config.max_gpu_geometry_bytes = selected.active_gpu_bytes;
            renderer.set_terrain_config(config).unwrap();
            let mut producer = OwnedViewExtractor::default();
            let [discard, abandon, submit] = std::array::from_fn(|_| {
                renderer
                    .capture_resident_view(&mut producer, &frame, &eye, &assets, time(index))
                    .unwrap()
            });
            drop(frame);
            scene.remove_node(owner);
            // Outlast the fence and the ordinary retirement delay before asking for new pages.
            for _ in 0..4 {
                draw(&mut renderer, &mut scene, camera, &assets, index, 0);
                renderer
                    .device()
                    .unwrap()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                index += 1;
            }
            let held = renderer.terrain_stats();
            assert_eq!(held.active_pages, 0);
            assert_eq!(
                held.retired_gpu_bytes, selected.active_gpu_bytes,
                "in-flight geometry left the budget"
            );
            assert_eq!(held.retired_texture_bytes, selected.active_texture_bytes);
            assert_eq!(held.gpu_material_bytes, selected.gpu_material_bytes);
            assert_eq!(green_pixels(&renderer.readback_pixels().unwrap()), 0);
            let state = renderer.context.as_mut().unwrap();
            let now = state.resource_manager.frame_index();
            let prune_at = (now + 6_600).next_multiple_of(600);
            for _ in now..prune_at {
                state.resource_manager.next_frame();
            }
            state.render_frame.maybe_prune(&mut state.resource_manager);
            scene.add_terrain_instance("next surface", instance);
            let deadline = Instant::now() + Duration::from_secs(35);
            loop {
                assert!(
                    Instant::now() < deadline,
                    "replacement did not reach admission: {:?}",
                    renderer.terrain_stats()
                );
                draw(&mut renderer, &mut scene, camera, &assets, index, 0);
                index += 1;
                let stats = renderer.terrain_stats();
                assert_eq!(
                    stats.active_gpu_bytes + stats.staged_gpu_bytes,
                    0,
                    "the retired cut owns the entire budget"
                );
                if stats.staged_pages > 0
                    && stats
                        .last_error
                        .as_deref()
                        .is_some_and(|e| e.contains("budget"))
                {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            drop(discard);
            let mut replay = ViewInstance::new();
            drop(renderer.begin_snapshot_view(&mut replay, abandon).unwrap());
            assert_eq!(replay.submission_serial(), 0);
            assert_eq!(
                renderer.terrain_stats().retired_gpu_bytes,
                selected.active_gpu_bytes
            );
            renderer
                .begin_snapshot_view(&mut replay, submit)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&reference.depth))
                .render_with_output()
                .unwrap();
            let actual = image(&mut renderer, &reference.depth);
            assert_eq!(diff(&expected.0, &actual.0), 0);
            assert_eq!(diff(&expected.1, &actual.1), 0);
            // Mesh-only submissions still pump retirement after the last terrain draw.
            let mut empty = Scene::new();
            empty.ssao.set_enabled(false);
            let empty_frame = empty.publish_frame();
            let mut maintenance = ViewInstance::new();
            for _ in 0..6 {
                renderer
                    .extract_view(&empty_frame, &mut maintenance, &eye, &assets, time(index))
                    .unwrap()
                    .render_with_output()
                    .unwrap();
                renderer
                    .device()
                    .unwrap()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                index += 1;
            }
            let released = renderer.terrain_stats();
            assert_eq!(
                released.retired_gpu_bytes, 0,
                "detached-only geometry retirement"
            );
            assert_eq!(
                released.retired_texture_bytes, 0,
                "detached-only texture retirement"
            );
            assert_eq!(
                released.gpu_material_bytes, 0,
                "detached-only uniform retirement"
            );
            let deadline = Instant::now() + Duration::from_secs(35);
            loop {
                assert!(
                    Instant::now() < deadline,
                    "last lease failed to drain: {:?}",
                    renderer.terrain_stats()
                );
                draw(&mut renderer, &mut scene, camera, &assets, index, 0);
                index += 1;
                let stats = renderer.terrain_stats();
                assert!(
                    stats.active_gpu_bytes + stats.staged_gpu_bytes + stats.retired_gpu_bytes
                        <= selected.active_gpu_bytes
                );
                if stats.retired_gpu_bytes == 0 && stats.active_pages > 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(green_pixels(&renderer.readback_pixels().unwrap()) > 200);
            eprintln!(
                "terrain lease geometry budget={} held_retired_bytes={} held_texture_bytes={} released_retired_bytes={} replacement_active_bytes={}",
                selected.active_gpu_bytes,
                held.retired_gpu_bytes,
                held.retired_texture_bytes,
                renderer.terrain_stats().retired_gpu_bytes,
                renderer.terrain_stats().active_gpu_bytes
            );
        }

        #[test]
        fn ready_terrain_packets_retain_only_the_selected_owner() {
            let fixture = Fixture::with_relief(true);
            let (assets, mut scene, first, camera) = fixture.scene();
            prepare_scene(&mut scene, camera);
            let mut instance = scene.terrain_instance(first).unwrap().clone();
            instance.instance_id = uuid::Uuid::new_v4();
            instance.anchor_offset_m[0] = 21.0;
            let second = scene.add_terrain_instance("second surface", instance);
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let tick = settle(&mut renderer, &mut scene, camera, &assets) + 1;
            let all_bytes = renderer.terrain_stats().active_gpu_bytes;
            let depth = depth_buffer(&renderer);
            let ready = renderer.publish_ready_terrain().unwrap();
            let mut producer = OwnedViewExtractor::default();
            producer.enable_scene_stream();
            let mut capture = |show_first, show_second| {
                scene.edit_node(first).set_visible(show_first);
                scene.edit_node(second).set_visible(show_second);
                let frame = scene.publish_frame();
                let eye = frame.scene().camera(camera).unwrap().sample();
                let packet = producer
                    .capture_with_ready_terrain(&frame, &eye, &assets, time(tick), &ready, &[])
                    .unwrap();
                // A borrowed view immediately reads the renderer-owned cuts. It leaves
                // them active so the same handoff can be checked for all selections.
                renderer
                    .extract_view(&frame, &mut ViewInstance::new(), &eye, &assets, time(tick))
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                    .render_with_output()
                    .unwrap();
                let rows = &renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .render_frame
                    .extracted_scene
                    .render_items;
                let material = rows
                    .iter()
                    .find(|row| row.node_handle == if show_first { first } else { second })
                    .unwrap()
                    .material;
                (
                    packet,
                    image(&mut renderer, &depth),
                    shared_layer_textures(&assets, material),
                )
            };
            let (both_packet, both_image, _) = capture(true, true);
            let (first_packet, first_image, first_layers) = capture(true, false);
            let (second_packet, second_image, second_layers) = capture(false, true);
            drop(ready);
            assert_eq!(first_layers, second_layers);
            assert!(green_pixels(&first_image.0) > 0 && green_pixels(&second_image.0) > 0);
            assert!(diff(&first_image.0, &second_image.0) > 0);
            assert!(diff(&first_image.1, &second_image.1) > 0);
            assert!(diff(&both_image.1, &first_image.1) > 0);
            assert!(diff(&both_image.1, &second_image.1) > 0);
            let state = renderer.context.as_ref().unwrap();
            let second_bytes: u64 = state
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .filter(|row| row.node_handle == second)
                .map(|row| {
                    let geometry = state.resource_manager.get_geometry(row.geometry).unwrap();
                    geometry.vertex_allocation_bytes() + geometry.index_allocation_bytes()
                })
                .sum();
            assert!(second_bytes > 0 && second_bytes < all_bytes);
            let replay = |renderer: &mut Renderer, packet| {
                renderer
                    .begin_snapshot_view(&mut ViewInstance::new(), packet)
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                    .render_with_output()
                    .unwrap();
                image(renderer, &depth)
            };
            for (packet, expected) in [(both_packet, both_image), (first_packet, first_image)] {
                let actual = replay(&mut renderer, packet);
                assert_eq!(diff(&expected.0, &actual.0), 0);
                assert_eq!(diff(&expected.1, &actual.1), 0);
            }
            scene.remove_node(first);
            scene.remove_node(second);
            for index in tick + 1..=tick + 5 {
                draw(&mut renderer, &mut scene, camera, &assets, index, 0);
                renderer.readback_pixels().unwrap();
            }
            assert_eq!(renderer.terrain_stats().active_pages, 0);
            let held = renderer.terrain_stats().retired_gpu_bytes;
            assert_eq!(
                held, second_bytes,
                "the second packet cannot pin the first owner's pages"
            );
            let actual = replay(&mut renderer, second_packet);
            assert_eq!(diff(&second_image.0, &actual.0), 0);
            assert_eq!(diff(&second_image.1, &actual.1), 0);
            eprintln!(
                "ready terrain visible owners total_bytes={all_bytes} second_bytes={second_bytes} retired_bytes={held}"
            );
        }
    }

    #[test]
    fn terrain_publication_abandon_preserves_resident_cut_and_visible_output() {
        let fixture = Fixture::new();
        let (assets, mut scene, owner, camera) = fixture.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        draw(&mut renderer, &mut scene, camera, &assets, index, 1);
        let before = renderer.readback_pixels().unwrap();
        assert!(green_pixels(&before) > 200);
        let original = renderer.terrain_stats();
        let geometry: Vec<_> = renderer
            .context
            .as_ref()
            .unwrap()
            .render_frame
            .extracted_scene
            .render_items
            .iter()
            .filter(|item| item.node_handle == owner)
            .map(|item| item.geometry)
            .collect();
        assert!(!geometry.is_empty());
        scene.remove_node(owner);
        let frame = scene.publish_frame();
        let sample = frame.scene().camera(camera).unwrap().sample();
        let mut view = ViewInstance::new();
        let time = FrameTime {
            frame_count: index + 1,
            ..Default::default()
        };
        drop(
            renderer
                .begin_view(&frame, &mut view, &sample, &assets, time)
                .unwrap(),
        );
        let cancelled = renderer.terrain_stats();
        assert_eq!(
            cancelled.active_pages, original.active_pages,
            "abandoned view retired a submitted terrain cut"
        );
        assert_eq!(cancelled.active_gpu_bytes, original.active_gpu_bytes);
        assert_eq!(
            cancelled.active_cuts[0].generation,
            original.active_cuts[0].generation
        );
        assert!(
            geometry
                .iter()
                .all(|handle| assets.geometries.get(*handle).is_some())
        );
        assert_eq!(renderer.readback_pixels().unwrap(), before);
        renderer
            .begin_view(&frame, &mut view, &sample, &assets, time)
            .unwrap()
            .render_with_output()
            .expect("consumed view submits");
        assert_eq!(renderer.terrain_stats().active_pages, 0);
        assert!(
            geometry
                .iter()
                .all(|handle| assets.geometries.get(*handle).is_none())
        );
        assert_eq!(green_pixels(&renderer.readback_pixels().unwrap()), 0);
    }

    #[test]
    fn terrain_publication_revalidates_the_selected_source_before_drawing() {
        let original = Fixture::new();
        let replacement = Fixture::with_relief(true);
        let (assets, mut scene, owner, camera) = original.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let handle = scene.terrain_instance(owner).unwrap().asset;
        let ray = |renderer: &Renderer, scene: &Scene| {
            renderer
                .terrain_raycast(scene, &assets, [17.0, 20.0, 19.0], [0.0, -1.0, 0.0], 100.0)
                .unwrap()
                .unwrap()
        };
        let old = ray(&renderer, &scene);
        assert!(green_pixels(&renderer.readback_pixels().unwrap()) > 200);
        let frame = scene.publish_frame();
        let sample = frame.scene().camera(camera).unwrap().sample();
        let mut view = ViewInstance::new();
        let pending = renderer
            .begin_view(
                &frame,
                &mut view,
                &sample,
                &assets,
                FrameTime {
                    frame_count: index,
                    ..Default::default()
                },
            )
            .unwrap();
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(assets.reload_terrain_async(handle, replacement.0.join("world.myth-terrain")))
            .unwrap();
        let new_identity = assets.terrains.get_entry_with_identity(handle).unwrap().2;
        assert_ne!(old.asset_identity, new_identity);
        pending
            .render_with_output()
            .expect("unrelated draws must still submit");
        let pixels = renderer.readback_pixels().unwrap();
        assert!(
            pixels
                .chunks_exact(4)
                .filter(|p| p[0] > p[1].saturating_add(15))
                .count()
                > 5,
            "ordinary cube must remain visible while terrain selection is stale"
        );
        assert_eq!(
            green_pixels(&pixels),
            0,
            "stale publication still drew the terrain"
        );
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .render_frame
                .extracted_scene
                .terrain_instances
                .is_empty()
        );
        drop(frame);
        settle(&mut renderer, &mut scene, camera, &assets);
        let new = ray(&renderer, &scene);
        assert_eq!(new.asset_identity, new_identity);
        assert!(
            new.position[1] > old.position[1] + 0.5,
            "replacement relief must reach the visual cut"
        );
        assert!(green_pixels(&renderer.readback_pixels().unwrap()) > 200);
    }

    #[test]
    fn terrain_publication_abandoned_origin_cut_is_retried() {
        let fixture = Fixture::new();
        let (assets, mut scene, _, camera) = fixture.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let original = renderer.terrain_stats();
        let origin = scene.world_origin();
        scene
            .rebase_world([origin.base_cells[0] + 16, origin.base_cells[1] - 8], 2.0)
            .unwrap();
        scene.update_matrix_world();
        let mut snapshot = scene.camera_mut(camera).unwrap().extract_render_camera();
        snapshot.camera_cut = 0;
        let time = FrameTime {
            frame_count: index,
            ..Default::default()
        };
        drop(
            renderer
                .begin_frame(&mut scene, snapshot, &assets, time)
                .unwrap(),
        );
        let abandoned = renderer.terrain_stats();
        assert_eq!(
            abandoned.origin_resets, original.origin_resets,
            "abandoned origin was marked submitted"
        );
        assert_eq!(abandoned.origin_epoch, original.origin_epoch);
        let output = renderer
            .begin_frame(&mut scene, snapshot, &assets, time)
            .unwrap()
            .with_forced_surface_acquisition_failure(RdgSurfaceAcquireFailure::Timeout)
            .render_with_output();
        assert!(output.is_none());
        let failed = renderer.terrain_stats();
        assert_eq!(failed.origin_resets, original.origin_resets);
        assert_eq!(failed.origin_epoch, original.origin_epoch);
        draw(&mut renderer, &mut scene, camera, &assets, index + 1, 0);
        let submitted = renderer.terrain_stats();
        assert_eq!(submitted.origin_epoch, scene.world_origin().epoch);
        assert_eq!(submitted.origin_resets, original.origin_resets + 1);
        let uniforms = renderer
            .context
            .as_ref()
            .unwrap()
            .render_frame
            .render_state
            .uniforms()
            .read();
        assert_eq!(
            uniforms.prev_view_projection, uniforms.view_projection,
            "first submitted view after rebase must cut its velocity history"
        );
    }

    #[test]
    fn terrain_publication_two_views_share_the_physical_upload_budget() {
        let fixture = Fixture::with_relief(true);
        let (assets, mut scene, _, camera) = fixture.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut config = renderer.terrain_config().clone();
        config.camera_focus.load_radius_m = 0.0;
        config.camera_focus.unload_radius_m = 0.0;
        config.camera_focus.max_error_pixels = 1e9;
        let limit = 256 * 1024;
        config.max_upload_bytes_per_frame = limit;
        renderer.set_terrain_config(config.clone()).unwrap();
        scene
            .edit_node(camera)
            .set_position(32.0, 27.0, 90.0)
            .look_at(Vec3::new(32.0, 0.0, 24.0));
        let start = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let coarse_pages = renderer.terrain_stats().active_pages;
        scene
            .edit_node(camera)
            .set_position(32.0, 27.0, 62.0)
            .look_at(Vec3::new(32.0, 0.0, 24.0));
        config.camera_focus.load_radius_m = 100.0;
        config.camera_focus.unload_radius_m = 120.0;
        config.camera_focus.max_error_pixels = 0.001;
        renderer.set_terrain_config(config).unwrap();
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let mut observed_staging = false;
        let mut undercounted_uploads = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        let resident_payload = |stats: &crate::terrain::TerrainRenderStats| {
            // Texture source bytes exclude mip levels generated on-device.
            stats.active_gpu_bytes
                + stats.staged_gpu_bytes
                + stats.retired_gpu_bytes
                + stats.material_cpu_bytes
                + stats.gpu_material_bytes
        };
        // A slow producer may keep one scene publication across several host ticks.
        let frame = scene.publish_frame();
        let sample = frame.scene().camera(camera).unwrap().sample();
        for index in start.. {
            let before = resident_payload(&renderer.terrain_stats());
            let time = FrameTime {
                time: index as f32 / 60.0,
                delta_time: 1.0 / 60.0,
                frame_count: index,
            };
            let mut first_charge = 0;
            for (i, view) in views.iter_mut().enumerate() {
                renderer
                    .begin_view(&frame, view, &sample, &assets, time)
                    .unwrap()
                    .render_with_output()
                    .expect("terrain view submitted");
                let stats = renderer.terrain_stats();
                assert!(
                    stats.active_pages >= coarse_pages,
                    "complete coarse terrain disappeared while finer pages were staging"
                );
                assert!(stats.upload_bytes_this_frame <= limit);
                observed_staging |= stats.staged_gpu_bytes > 0;
                let growth = resident_payload(&stats).saturating_sub(before);
                assert!(
                    growth <= limit,
                    "two views grew resident terrain payload by {growth} bytes in one tick under a {limit}-byte upload cap"
                );
                undercounted_uploads |= stats.upload_bytes_this_frame < growth;
                if i == 0 {
                    first_charge = stats.upload_bytes_this_frame;
                } else {
                    undercounted_uploads |= stats.upload_bytes_this_frame < first_charge;
                }
            }
            let stats = renderer.terrain_stats();
            if stats.is_settled && stats.active_pages > coarse_pages {
                assert!(
                    observed_staging,
                    "fixture must exercise a partial GPU terrain upload"
                );
                assert!(
                    !undercounted_uploads,
                    "per-tick accounting omitted a view's uploads"
                );
                break;
            }
            assert!(
                Instant::now() < deadline,
                "multi-view terrain did not refine: {stats:?}"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn formal_terrain_gpu_paths_rebase_and_retire_without_author_meshes() {
        let fixture = Fixture::new();
        for path in [RenderPath::HighFidelity, RenderPath::BasicForward] {
            let (assets, mut scene, owner, camera) = fixture.scene();
            #[cfg(feature = "3dgs")]
            {
                let cloud = assets.gaussian_assets.add(tiny_gaussian_asset());
                let cloud = scene.add_gaussian_asset("origin-test-cloud", cloud);
                scene
                    .edit_node(cloud)
                    .set_position(40.0, 5.0, 28.0)
                    .set_scale(3.0);
            }
            let author_meshes = scene.meshes.len();
            let mut renderer = init_headless_gpu_renderer(path, GpuDrivenMode::Off);
            let mut config = renderer.terrain_config().clone();
            config.camera_focus.load_radius_m = 80.0;
            config.camera_focus.unload_radius_m = 90.0;
            renderer.set_terrain_config(config).unwrap();
            let index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
            assert_eq!(scene.meshes.len(), author_meshes);
            draw(&mut renderer, &mut scene, camera, &assets, index, 1);
            let before = renderer.readback_pixels().unwrap();
            assert!(
                before
                    .chunks_exact(4)
                    .filter(|p| p[1] > p[0].saturating_add(15) && p[1] > p[2].saturating_add(15))
                    .count()
                    > 200,
                "terrain must contribute visible green pixels"
            );
            assert!(
                before
                    .chunks_exact(4)
                    .filter(|p| p[0] > p[1].saturating_add(15))
                    .count()
                    > 5,
                "ordinary object must remain visible"
            );
            let state = renderer.context.as_ref().unwrap();
            assert!(
                !state
                    .render_frame
                    .extracted_scene
                    .terrain_instances
                    .is_empty()
            );
            assert!(state.render_frame.extracted_scene.render_items.len() > author_meshes);
            if path == RenderPath::HighFidelity {
                assert!(execution_contains_pass(state, "Pre_Pass"));
                assert!(execution_contains_pass(state, "TAA_Resolve"));
            }
            #[cfg(feature = "3dgs")]
            if path == RenderPath::HighFidelity {
                assert!(execution_contains_pass(state, "GS_Render"));
            }
            let geometry: Vec<_> = state
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .filter(|item| item.node_handle == owner)
                .map(|item| item.geometry)
                .collect();
            let reads = renderer.terrain_stats().runtime[0].read_bytes;
            let hit = renderer
                .terrain_raycast(&scene, &assets, [32.0, 20.0, 28.0], [0.0, -1.0, 0.0], 100.0)
                .unwrap()
                .unwrap();
            assert!(hit.is_current(&scene, &assets));
            assert!(matches!(
                hit.quality,
                myth_terrain::TerrainQueryQuality::VisualLod(_)
            ));
            let origin = scene.world_origin();
            scene
                .rebase_world([origin.base_cells[0] + 16, origin.base_cells[1] - 8], 2.0)
                .unwrap();
            assert!(!hit.is_current(&scene, &assets));
            // Force the supplied camera cut off: the renderer must notice its
            // own view's new origin and invalidate temporal history anyway.
            draw(&mut renderer, &mut scene, camera, &assets, index + 1, 0);
            let after = renderer.readback_pixels().unwrap();
            let max_error = before
                .iter()
                .zip(&after)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            let mean_error = before
                .iter()
                .zip(&after)
                .map(|(a, b)| u64::from(a.abs_diff(*b)))
                .sum::<u64>() as f64
                / before.len() as f64;
            let acceptable = mean_error < 0.05
                && before
                    .iter()
                    .zip(&after)
                    .filter(|(a, b)| a.abs_diff(**b) > 8)
                    .count() as f64
                    / (before.len() as f64)
                    < 0.001;
            if !acceptable {
                let evidence = std::env::temp_dir().join("terrain-render-validation");
                std::fs::create_dir_all(&evidence).unwrap();
                image::save_buffer(
                    evidence.join(format!("{path:?}-before.png")),
                    &before,
                    128,
                    128,
                    image::ColorType::Rgba8,
                )
                .unwrap();
                image::save_buffer(
                    evidence.join(format!("{path:?}-after.png")),
                    &after,
                    128,
                    128,
                    image::ColorType::Rgba8,
                )
                .unwrap();
            }
            eprintln!(
                "TERRAIN_REBASE path={path:?} max={max_error} mean={mean_error} changed={} over8={}",
                before.iter().zip(&after).filter(|(a, b)| a != b).count(),
                before
                    .iter()
                    .zip(&after)
                    .filter(|(a, b)| a.abs_diff(**b) > 8)
                    .count()
            );
            assert!(
                acceptable,
                "fixed-camera rebase image changed: max={max_error}, mean={mean_error}"
            );
            let state = renderer.context.as_ref().unwrap();
            let uniforms = state.render_frame.render_state.uniforms().read();
            assert_eq!(
                uniforms.prev_view_projection, uniforms.view_projection,
                "origin migration must reset temporal camera matrices"
            );
            drop(uniforms);
            let after_geometry: Vec<_> = state
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .filter(|item| item.node_handle == owner)
                .map(|item| item.geometry)
                .collect();
            assert_eq!(
                geometry, after_geometry,
                "origin migration must retain terrain GPU geometry"
            );
            assert_eq!(
                reads,
                renderer.terrain_stats().runtime[0].read_bytes,
                "origin migration must not reread pages"
            );
            assert_eq!(scene.meshes.len(), author_meshes);
            // Removal retires queue users and then releases every generated
            // geometry, texture and material allocation, independent of TTL.
            scene.remove_node(owner);
            for i in index + 2..index + 8 {
                draw(&mut renderer, &mut scene, camera, &assets, i, 0);
                renderer.readback_pixels().unwrap();
            }
            let stats = renderer.terrain_stats();
            assert_eq!(stats.active_pages, 0);
            assert_eq!(
                stats.active_gpu_bytes + stats.staged_gpu_bytes + stats.retired_gpu_bytes,
                0
            );
            assert_eq!(
                stats.active_texture_bytes
                    + stats.staged_texture_bytes
                    + stats.retired_texture_bytes
                    + stats.gpu_material_bytes,
                0
            );
            assert!(geometry.iter().all(|handle| {
                renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .resource_manager
                    .get_geometry(*handle)
                    .is_none()
            }));
        }
    }

    #[test]
    fn terrain_rebuilds_pages_after_generated_asset_replacement() {
        use myth_resources::{
            Geometry, Image, ImageDimension, PixelFormat, Texture, texture::TextureSource,
        };

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Replacement {
            SharedImage,
            WeightTexture,
            Geometry,
            Material,
        }

        let fixture = Fixture::new();
        let (assets, mut scene, owner, camera) = fixture.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let visible_page = |renderer: &Renderer| {
            renderer
                .context
                .as_ref()
                .unwrap()
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .find(|item| item.node_handle == owner)
                .map(|item| (item.geometry, item.material))
        };
        for replacement in [
            Replacement::SharedImage,
            Replacement::WeightTexture,
            Replacement::Geometry,
            Replacement::Material,
        ] {
            let (geometry, material) = visible_page(&renderer).expect("original resident page");
            let mut textures = Vec::new();
            assets
                .materials
                .get(material)
                .unwrap()
                .visit_textures(&mut |source| {
                    if let TextureSource::Asset(handle) = source {
                        textures.push(*handle);
                    }
                });
            let weight = textures[0];
            let image = assets.textures.get(textures[1]).unwrap().image;
            let new_image = || {
                Image::new(
                    1,
                    1,
                    1,
                    ImageDimension::D2,
                    PixelFormat::Rgba8Unorm,
                    Some(vec![42; 4]),
                )
            };
            match replacement {
                Replacement::SharedImage => {
                    assets.images.update(image, new_image()).unwrap();
                }
                Replacement::WeightTexture => {
                    let independent = assets.images.add(new_image());
                    assets
                        .textures
                        .update(weight, Texture::new_2d(None, independent))
                        .unwrap();
                }
                Replacement::Geometry => {
                    assets
                        .geometries
                        .update(geometry, Geometry::default())
                        .unwrap();
                }
                Replacement::Material => {
                    assets
                        .materials
                        .update(material, PhysicalMaterial::new(Vec4::ZERO))
                        .unwrap();
                }
            }
            draw(&mut renderer, &mut scene, camera, &assets, index, 0);
            index += 1;
            assert_ne!(
                visible_page(&renderer),
                Some((geometry, material)),
                "{replacement:?} left a stale row in the cut"
            );
            for _ in 0..30 {
                draw(&mut renderer, &mut scene, camera, &assets, index, 0);
                index += 1;
                renderer.readback_pixels().unwrap();
                if visible_page(&renderer).is_some()
                    && renderer.terrain_stats().retired_gpu_bytes == 0
                {
                    break;
                }
            }
            let new_page = visible_page(&renderer).expect("rebuilt page after retirement");
            assert_ne!(new_page, (geometry, material));
            assert_eq!(renderer.terrain_stats().retired_gpu_bytes, 0);
            assert_eq!(
                assets.geometries.get(geometry).is_some(),
                replacement == Replacement::Geometry
            );
            assert_eq!(
                assets.materials.get(material).is_some(),
                replacement == Replacement::Material
            );
            assert_eq!(
                assets.textures.get(weight).is_some(),
                replacement == Replacement::WeightTexture
            );
            if replacement == Replacement::SharedImage {
                assert_eq!(
                    assets.images.get(image).unwrap().data().unwrap().as_ref(),
                    &[42; 4]
                );
            }
            assert!(green_pixels(&renderer.readback_pixels().unwrap()) > 200);
        }
    }

    #[test]
    fn terrain_shared_layer_gpu_generation_survives_other_owner_retirement() {
        use myth_resources::{ColorSpace, Image, ImageDimension, PixelFormat, Texture};
        let fixture = Fixture::new();
        let (assets, mut scene, owner, camera) = fixture.scene();
        let image = assets.images.add(Image::new(
            256,
            256,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some([48, 160, 32, 255].repeat(256 * 256)),
        ));
        let mut texture = Texture::new_2d(Some("shared terrain author map"), image);
        texture.color_space = ColorSpace::Srgb;
        let texture = assets.textures.add(texture);
        let ground = assets
            .materials
            .add(PhysicalMaterial::new(Vec4::ONE).with_map(texture));
        scene.edit_terrain_instance(owner, |instance| {
            instance.material_bindings.insert("ground".into(), ground);
        });
        let mut instance = scene.terrain_instance(owner).unwrap().clone();
        instance.instance_id = uuid::Uuid::new_v4();
        instance.anchor_offset_m[0] = 4.;
        let second = scene.add_terrain_instance("shared owner", instance);
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut config = renderer.terrain_config().clone();
        config.camera_focus.load_radius_m = 80.;
        config.camera_focus.unload_radius_m = 90.;
        config.max_gpu_texture_bytes = 8 * 1024 * 1024;
        renderer.set_terrain_config(config).unwrap();
        let index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let state = renderer.context.as_ref().unwrap();
        let mut shared = None;
        let mut observed_owners = std::collections::BTreeSet::new();
        for item in state.render_frame.extracted_scene.render_items.iter() {
            if item.node_handle != owner && item.node_handle != second {
                continue;
            }
            observed_owners.insert(item.node_handle);
            let layers = shared_layer_textures(&assets, item.material);
            if let Some(expected) = shared {
                assert_eq!(layers, expected);
            } else {
                shared = Some(layers);
            }
        }
        assert_eq!(observed_owners.len(), 2);
        let shared = shared.expect("terrain arrays visible");
        let generations = shared.map(|handle| {
            state
                .resource_manager
                .get_texture_image(handle)
                .unwrap()
                .generation_id
        });
        scene.remove_node(owner);
        // Queue-completed old surfaces must retire their WGHT only. Evicting
        // shared layer images would silently upload replacements outside the
        // terrain upload ledger; exact physical generations expose that error.
        for frame in index..index + 10 {
            draw(&mut renderer, &mut scene, camera, &assets, frame, 0);
            renderer.readback_pixels().unwrap();
            let state = renderer.context.as_ref().unwrap();
            for (handle, generation) in shared.into_iter().zip(generations) {
                assert_eq!(
                    state
                        .resource_manager
                        .get_texture_image(handle)
                        .unwrap()
                        .generation_id,
                    generation
                );
            }
            assert!(renderer.terrain_stats().last_error.is_none());
        }
        scene.remove_node(second);
        for frame in index + 10..index + 20 {
            draw(&mut renderer, &mut scene, camera, &assets, frame, 0);
            renderer.readback_pixels().unwrap();
        }
        let stats = renderer.terrain_stats();
        assert_eq!(
            stats.active_texture_bytes + stats.staged_texture_bytes + stats.retired_texture_bytes,
            0
        );
        assert_eq!(stats.material_cpu_bytes, 0);
        for handle in shared {
            assert!(
                renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .resource_manager
                    .get_texture_image(handle)
                    .is_none()
            );
            assert!(assets.textures.get(handle).is_none());
        }
        assert!(assets.images.get(image).is_some());
    }

    #[test]
    fn terrain_gpu_budget_source_identity_and_required_mode_are_explicit() {
        let fixture = Fixture::new();
        let (assets, mut scene, owner, camera) = fixture.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut config = renderer.terrain_config().clone();
        config.camera_focus.load_radius_m = 80.0;
        config.camera_focus.unload_radius_m = 90.0;
        config.max_gpu_geometry_bytes = 1;
        renderer.set_terrain_config(config.clone()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        for i in 0..10000 {
            draw(&mut renderer, &mut scene, camera, &assets, i, 0);
            if renderer
                .terrain_stats()
                .last_error
                .as_ref()
                .is_some_and(|error| error.contains("GPU budget"))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "budget admission timeout: {:?}",
                renderer.terrain_stats()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(renderer.terrain_stats().active_pages, 0);
        assert_eq!(
            renderer.terrain_stats().active_gpu_bytes + renderer.terrain_stats().staged_gpu_bytes,
            0
        );
        config.max_gpu_geometry_bytes = 128 * 1024 * 1024;
        renderer.set_terrain_config(config).unwrap();
        let index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let asset = scene.terrain_instance(owner).unwrap().asset;
        let hit = renderer
            .terrain_raycast(&scene, &assets, [32.0, 20.0, 28.0], [0.0, -1.0, 0.0], 100.0)
            .unwrap()
            .unwrap();
        scene.edit_node(owner).set_position(1.0, 0.0, 0.0);
        assert!(
            !hit.is_current(&scene, &assets),
            "an unflushed author transform edit must invalidate a delayed selection"
        );
        scene.edit_node(owner).set_position(0.0, 0.0, 0.0);
        renderer.set_gpu_driven_mode(GpuDrivenMode::Required);
        draw(&mut renderer, &mut scene, camera, &assets, index, 0);
        let diagnostic = renderer.latest_rdg_diagnostics().unwrap();
        assert!(
            format!("{diagnostic:?}").contains("UnsupportedRenderPath"),
            "Required must reject terrain instead of silently omitting it"
        );
        assets.terrains.remove(asset);
        assert!(!hit.is_current(&scene, &assets));
        assert_eq!(
            renderer
                .terrain_raycast(&scene, &assets, [32.0, 20.0, 28.0], [0.0, -1.0, 0.0], 100.0)
                .unwrap_err(),
            myth_terrain::TerrainQueryError::Unavailable
        );
        renderer.set_gpu_driven_mode(GpuDrivenMode::Off);
        draw(&mut renderer, &mut scene, camera, &assets, index + 1, 0);
        assert_eq!(renderer.terrain_stats().active_pages, 0);
    }

    #[cfg(feature = "debug_view")]
    #[test]
    fn origin_migration_produces_no_mesh_or_terrain_velocity() {
        let fixture = Fixture::new();
        let (assets, mut scene, _, camera) = fixture.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut config = renderer.terrain_config().clone();
        config.camera_focus.load_radius_m = 80.0;
        config.camera_focus.unload_radius_m = 90.0;
        renderer.set_terrain_config(config).unwrap();
        let index = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let velocity = |renderer: &mut Renderer, scene: &mut Scene, index| {
            scene.update_matrix_world();
            let mut snapshot = scene.camera_mut(camera).unwrap().extract_render_camera();
            snapshot.camera_cut = 0;
            snapshot.debug_view.mode = DebugViewMode::Velocity;
            snapshot.debug_view.custom_scale = 100.0;
            render_frame(renderer, scene, snapshot, &assets, index);
            renderer.readback_pixels().unwrap()
        };
        let before = velocity(&mut renderer, &mut scene, index);
        let origin = scene.world_origin();
        scene
            .rebase_world([origin.base_cells[0] + 16, origin.base_cells[1] - 8], 2.0)
            .unwrap();
        let after = velocity(&mut renderer, &mut scene, index + 1);
        let steady = velocity(&mut renderer, &mut scene, index + 2);
        let energy = |pixels: &[u8]| {
            pixels
                .chunks_exact(4)
                .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
                .sum::<u64>()
        };
        assert!(
            energy(&after).abs_diff(energy(&steady)) <= 512,
            "origin shift produced false velocity: migration={}, steady={}",
            energy(&after),
            energy(&steady)
        );
        assert!(energy(&after).abs_diff(energy(&before)) <= 512);
        let scene = &renderer
            .context
            .as_ref()
            .unwrap()
            .render_frame
            .extracted_scene;
        assert!(
            scene
                .render_items
                .iter()
                .enumerate()
                .all(|(index, item)| scene.previous_world_matrix(index) == Some(item.world_matrix))
        );
    }

    #[test]
    fn terrain_residency_reconstructs_after_renderer_resource_reinitialization() {
        use myth_resources::material::RenderableMaterialTrait;
        let fixture = Fixture::new();
        let (assets, mut scene, owner, camera) = fixture.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut config = renderer.terrain_config().clone();
        config.camera_focus.load_radius_m = 80.0;
        config.camera_focus.unload_radius_m = 90.0;
        renderer.set_terrain_config(config.clone()).unwrap();
        settle(&mut renderer, &mut scene, camera, &assets);
        let owned: Vec<_> = renderer
            .context
            .as_ref()
            .unwrap()
            .render_frame
            .extracted_scene
            .render_items
            .iter()
            .filter(|item| item.node_handle == owner)
            .map(|item| (item.geometry, item.material))
            .collect();
        let mut textures = Vec::new();
        for &(_, material) in &owned {
            assets
                .materials
                .get(material)
                .unwrap()
                .data
                .visit_textures(&mut |source| {
                    if let TextureSource::Asset(texture) = source {
                        textures.push(*texture);
                    }
                });
        }
        assert!(!owned.is_empty() && !textures.is_empty());
        drop(renderer);
        assert!(owned.iter().all(
            |(geometry, material)| assets.geometries.get(*geometry).is_none()
                && assets.materials.get(*material).is_none()
        ));
        assert!(
            textures
                .iter()
                .all(|texture| assets.textures.get(*texture).is_none())
        );
        // A fresh device/resource manager must reconstruct from the same
        // immutable source and author Scene; stale physical handles cannot win.
        let mut replacement =
            init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        replacement.set_terrain_config(config).unwrap();
        settle(&mut replacement, &mut scene, camera, &assets);
        let pixels = replacement.readback_pixels().unwrap();
        assert!(
            pixels
                .chunks_exact(4)
                .filter(|p| p[1] > p[0].saturating_add(15) && p[1] > p[2].saturating_add(15))
                .count()
                > 200
        );
        assert!(replacement.terrain_stats().active_gpu_bytes > 0);
        assert_eq!(scene.meshes.len(), 1);
    }

    #[test]
    fn shared_terrain_reload_during_staged_uploads_replaces_both_owners() {
        let fixture = Fixture::with_relief(true);
        let (assets, mut scene, first, camera) = fixture.scene();
        let mut instance = scene.terrain_instance(first).unwrap().clone();
        let handle = instance.asset;
        instance.instance_id = uuid::Uuid::new_v4();
        instance.anchor_offset_m[0] = 8.0;
        let second = scene.add_terrain_instance("second terrain", instance);
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut config = renderer.terrain_config().clone();
        config.camera_focus.load_radius_m = 0.0;
        config.camera_focus.unload_radius_m = 0.0;
        config.camera_focus.max_error_pixels = 1e9;
        let upload_limit = 256 * 1024;
        config.max_upload_bytes_per_frame = upload_limit;
        renderer.set_terrain_config(config.clone()).unwrap();
        let start = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let old_hit = renderer
            .terrain_raycast(&scene, &assets, [17.0, 20.0, 19.0], [0.0, -1.0, 0.0], 100.0)
            .unwrap()
            .unwrap();
        let mut expected = old_hit.asset_identity;
        config.camera_focus.load_radius_m = 100.0;
        config.camera_focus.unload_radius_m = 120.0;
        config.camera_focus.max_error_pixels = 0.001;
        renderer.set_terrain_config(config).unwrap();

        let deadline = Instant::now() + Duration::from_secs(40);
        for index in start.. {
            draw(&mut renderer, &mut scene, camera, &assets, index, 0);
            let stats = renderer.terrain_stats();
            assert!(stats.upload_bytes_this_frame <= upload_limit);
            let instances = &renderer
                .context
                .as_ref()
                .unwrap()
                .render_frame
                .extracted_scene
                .terrain_instances;
            for instance in instances {
                assert_eq!(instance.asset, handle);
                assert_eq!(instance.asset_identity, expected);
                assert_eq!(instance.revision_id, old_hit.revision_id);
            }
            if expected == old_hit.asset_identity {
                // Both complete old cuts stay visible while a finer cut is partly uploaded.
                assert!(instances.iter().any(|row| row.owner == first));
                assert!(instances.iter().any(|row| row.owner == second));
                if stats.staged_gpu_bytes > 0 && stats.staged_pages > 0 {
                    tokio::runtime::Runtime::new()
                        .unwrap()
                        .block_on(
                            assets
                                .reload_terrain_async(handle, fixture.0.join("world.myth-terrain")),
                        )
                        .unwrap();
                    expected = assets.terrains.get_entry_with_identity(handle).unwrap().2;
                    assert_ne!(expected, old_hit.asset_identity);
                    assert!(!old_hit.is_current(&scene, &assets));
                }
            } else if stats.is_settled {
                assert!(
                    instances
                        .iter()
                        .any(|row| row.owner == first && row.patch_count > 0)
                );
                assert!(
                    instances
                        .iter()
                        .any(|row| row.owner == second && row.patch_count > 0)
                );
                assert_eq!(stats.staged_gpu_bytes, 0);
                break;
            }
            assert!(
                Instant::now() < deadline,
                "expected source {expected}: {stats:?}"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn limited_uploads_and_rapid_focus_changes_preserve_visible_morph_continuity() {
        let fixture = Fixture::with_relief(true);
        let (assets, mut scene, owner, camera) = fixture.scene();
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut config = renderer.terrain_config().clone();
        config.camera_focus.load_radius_m = 100.0;
        config.camera_focus.unload_radius_m = 120.0;
        config.camera_focus.max_error_pixels = 0.001;
        config.runtime.morph_duration_s = 1.0;
        config.max_upload_bytes_per_frame = 256 * 1024;
        renderer.set_terrain_config(config.clone()).unwrap();
        let start = settle(&mut renderer, &mut scene, camera, &assets) + 1;
        let height = |renderer: &Renderer, scene: &Scene| {
            renderer
                .terrain_raycast(scene, &assets, [17.0, 20.0, 19.0], [0.0, -1.0, 0.0], 100.0)
                .unwrap()
                .unwrap()
                .position[1]
        };
        let initial = height(&renderer, &scene);
        let mut previous = initial;
        let mut min_height = initial;
        let mut morph_started = false;
        let mut measured_upload = false;
        let mut last_activation = renderer.terrain_stats().cut_activations;
        let mut staged_frames = 0;
        let mut changed_frames = 0;
        let deadline = Instant::now() + Duration::from_secs(40);
        config.camera_focus.max_error_pixels = 1e9;
        config.camera_focus.load_radius_m = 0.0;
        config.camera_focus.unload_radius_m = 0.0;
        scene
            .edit_node(camera)
            .set_position(32.0, 27.0, 90.0)
            .look_at(Vec3::new(32.0, 0.0, 24.0));
        renderer.set_terrain_config(config.clone()).unwrap();
        for frame in start..start + 500 {
            if morph_started && changed_frames < 100 {
                changed_frames += 1;
                config.camera_focus.max_error_pixels =
                    if changed_frames % 4 < 2 { 0.001 } else { 1e9 };
                renderer.set_terrain_config(config.clone()).unwrap();
                scene
                    .edit_node(camera)
                    .set_position(
                        32.0 + if changed_frames % 2 == 0 { 6.0 } else { -6.0 },
                        27.0,
                        90.0,
                    )
                    .look_at(Vec3::new(32.0, 0.0, 24.0));
            } else if changed_frames == 100 {
                config.camera_focus.max_error_pixels = 0.001;
                renderer.set_terrain_config(config.clone()).unwrap();
                changed_frames += 1;
            }
            draw(&mut renderer, &mut scene, camera, &assets, frame, 0);
            let stats = renderer.terrain_stats();
            assert!(
                stats.active_pages > 0,
                "a complete prior cut must remain visible during staged uploads"
            );
            assert!(stats.upload_bytes_this_frame <= config.max_upload_bytes_per_frame);
            staged_frames += usize::from(stats.staged_pages > 0);
            let current = height(&renderer, &scene);
            if !measured_upload
                && stats.cut_activations == last_activation
                && stats.staged_pages == 0
                && stats.morphing_pages > 0
                && current < previous - 0.001
            {
                let scene = &renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .render_frame
                    .extracted_scene;
                let mut pages = Vec::new();
                for row in scene
                    .render_items
                    .iter()
                    .filter(|row| row.node_handle == owner)
                {
                    let geometry = assets.geometries.get(row.geometry).unwrap();
                    if let Some(endpoint) = geometry.get_attribute("terrain_morph_position") {
                        assert!(geometry.get_attribute("terrain_morph_blend").is_none());
                        let material = assets.materials.get(row.material).unwrap();
                        pages.push((
                            endpoint.count,
                            material.as_renderable().uniform_buffer().size(),
                        ));
                    }
                }
                assert_eq!(pages.len(), stats.morphing_pages);
                let expected: u64 = pages.iter().map(|&(_, bytes)| bytes as u64).sum();
                assert_eq!(stats.upload_bytes_this_frame, expected);
                eprintln!(
                    "terrain morph (vertices, uniform bytes)={pages:?} upload_bytes={expected}"
                );
                measured_upload = true;
            }
            last_activation = stats.cut_activations;
            assert!(
                (current - previous).abs() < 0.12,
                "visible vertex jumped during rapid focus changes: {previous} -> {current}; {stats:?}"
            );
            morph_started |= current < initial - 0.02;
            min_height = min_height.min(current);
            previous = current;
            assert!(
                Instant::now() < deadline,
                "continuous-focus terrain did not settle: {stats:?}"
            );
            if changed_frames > 100 && stats.is_settled && (current - initial).abs() < 0.01 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            staged_frames > 0,
            "upload cap must exercise incremental staging"
        );
        assert!(
            measured_upload,
            "expected a frame uploading only page morphs"
        );
        assert!(
            min_height < initial - 0.5,
            "the fine-only peak must visibly coarsen before refinement: initial={initial} min={min_height} current={previous} changed={changed_frames} stats={:?}",
            renderer.terrain_stats()
        );
        eprintln!(
            "TERRAIN_CONTINUITY initial={initial} minimum={min_height} final={previous} staged_frames={staged_frames} focus_changes={changed_frames}"
        );
        assert!((height(&renderer, &scene) - initial).abs() < 0.01);
        assert!(renderer.terrain_stats().is_settled);
        renderer.readback_pixels().unwrap();
    }

    #[test]
    fn terrain_content_live_budget_and_visibility_changes_revoke_old_interactions() {
        use myth_scene::TerrainContentPrototypeBinding;
        use myth_terrain::content::*;
        let fixture = Fixture::new();
        let source =
            myth_terrain::cook::read_dataset(&fixture.0.join("source.myth-terrain")).unwrap();
        let base = [
            source.root.base_tile_bounds.min_x * i64::from(source.root.grid.tile_cells),
            source.root.base_tile_bounds.min_z * i64::from(source.root.grid.tile_cells),
        ];
        let description = ContentSource {
            version: CONTENT_VERSION,
            dataset_id: source.root.dataset_id.clone(),
            terrain_grid_id: source.root.grid_id.clone(),
            kind: ContentKind::Tree,
            cell_span: 16,
            recipe: ContentRecipe {
                namespace: "88888888-8888-4888-8888-888888888881".into(),
                version: 1,
                seed: 7,
            },
            prototypes: vec![ContentPrototype {
                id: 1,
                kind: ContentKind::Tree,
                resource_uri: "fixture/box".into(),
                binding_slot: "tree".into(),
                interactive: true,
                load_distance_m: 90.,
            }],
            rules: Vec::new(),
            cells: (0..2)
                .map(|x| ContentSourceCell {
                    cell: ContentCellKey {
                        x: base[0].div_euclid(16) + x,
                        z: base[1].div_euclid(16),
                    },
                    field_resolution: 1,
                    density: vec![0],
                    exclusion: vec![0],
                    authored: vec![ContentAuthoredInstance {
                        id: format!("99999999-9999-4999-8999-99999999999{}", x + 1),
                        prototype_id: 1,
                        position_base_cell: [base[0] + x * 16 + 8, base[1] + 8],
                        offset_m: [0., 3., 0.],
                        yaw_radians: 0.,
                        scale: 1.,
                    }],
                })
                .collect(),
        };
        let bake = bake_content(&description, &source, None).unwrap();
        let path = publish_content(&bake, &fixture.0.join("content")).unwrap();
        let mut runtime = cook(&source, &CookRecipe::default()).unwrap();
        runtime.root.content_refs.push(
            bake.manifest
                .content_ref(format!(
                    "content/{}",
                    path.file_name().unwrap().to_str().unwrap()
                ))
                .unwrap(),
        );
        publish(
            &mut runtime,
            &fixture.0.join("world.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let (assets, mut scene, owner, camera) = fixture.scene();
        let prototype = scene.meshes.iter().next().unwrap().1.clone();
        let mut instance = scene.terrain_instance(owner).unwrap().clone();
        instance.content_bindings.insert(
            "tree".into(),
            TerrainContentPrototypeBinding {
                geometry: prototype.geometry,
                material: prototype.material,
            },
        );
        scene.set_terrain_instance(owner, instance.clone());
        instance.instance_id = uuid::Uuid::new_v4();
        let second = scene.add_terrain_instance("second-content-owner", instance);
        scene.edit_node(second).set_position(0.0, 80.0, 0.0);
        scene
            .edit_node(camera)
            .set_position(8., 25., 8.)
            .look_at(Vec3::new(9., 0., 8.));
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut config = renderer.terrain_config().clone();
        config.content.max_streams = 2;
        config.content.residency.max_pages = 1;
        config.content.residency.load_distance_m = Some(2.);
        config.content.residency.unload_distance_m = Some(2.);
        renderer.set_terrain_config(config.clone()).unwrap();
        let settle_content = |renderer: &mut Renderer, scene: &mut Scene| {
            let deadline = Instant::now() + Duration::from_secs(30);
            for index in 0..10000 {
                draw(renderer, scene, camera, &assets, index, 0);
                let stats = renderer.terrain_content_stats();
                if stats.is_settled && stats.draw_instances == 2 {
                    return;
                }
                assert!(Instant::now() < deadline, "content timeout: {stats:?}");
                std::thread::sleep(Duration::from_millis(2));
            }
            unreachable!()
        };
        settle_content(&mut renderer, &mut scene);
        let captured = renderer.terrain_content_visible_objects()[0].clone();
        assert!(captured.is_current(&scene, &assets));
        #[cfg(feature = "rdg_bench_support")]
        let (packet, token, expected_color, expected_depth, depth, eye) = {
            use super::render_publication::{depth_buffer, read_buffer, read_depth};
            let mut capped = config.clone();
            capped.content.max_draw_instances = 1;
            renderer.set_terrain_config(capped).unwrap();
            scene.ssao.set_enabled(false);
            scene.bloom.set_enabled(false);
            let eyes = [12.0, 110.0].map(|height| {
                let mut lens = Camera::new_perspective(60.0, 1.0, 0.1);
                lens.set_aa_mode(AntiAliasingMode::None);
                let eye = scene.add_camera(lens);
                scene
                    .edit_node(eye)
                    .set_position(8., height, 14.)
                    .look_at(Vec3::new(8., if height < 80.0 { 3.0 } else { 83.0 }, 8.));
                eye
            });
            let time = FrameTime {
                frame_count: 10000,
                ..Default::default()
            };
            let frame = scene.publish_frame();
            let samples = eyes.map(|eye| frame.scene().camera(eye).unwrap().sample());
            let demand = crate::TerrainDemand::capture(&frame, &assets, &samples).unwrap();
            let pages = renderer.maintain_terrain(&demand, time).unwrap();
            let packets = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        samples.each_ref().map(|eye| {
                            OwnedViewExtractor::default()
                                .capture_with_ready_terrain(&frame, eye, &assets, time, &pages, &[])
                                .unwrap()
                        })
                    })
                    .join()
                    .unwrap()
            });
            for (packet, owner) in packets.iter().zip([owner, second]) {
                let objects = packet.terrain_content_visible_objects();
                assert_eq!(
                    objects.len(),
                    1,
                    "the published limit applies across both owners"
                );
                assert_eq!(
                    objects[0].instance_id,
                    frame.scene().terrain_instance(owner).unwrap().instance_id
                );
                assert!(objects[0].is_current(frame.scene(), &assets));
            }
            let token = packets[0].terrain_content_visible_objects()[0].clone();
            let depth = depth_buffer(&renderer);
            let mut views = [ViewInstance::new(), ViewInstance::new()];
            let mut batch = renderer
                .extract_views(&frame, views.iter_mut().zip(&samples), &assets, time)
                .unwrap();
            let mut baseline = None;
            for (index, expected_owner) in [(1, second), (0, owner)] {
                batch
                    .take_view(index)
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                    .render_with_output()
                    .unwrap();
                let scene = &batch
                    .renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .render_frame
                    .extracted_scene;
                let instances: Vec<_> = scene
                    .render_items
                    .iter()
                    .filter(|row| {
                        row.geometry == prototype.geometry
                            && (row.node_handle == owner || row.node_handle == second)
                    })
                    .map(|row| row.node_handle)
                    .collect();
                assert_eq!(
                    instances,
                    [expected_owner],
                    "batch selects resident content for its own camera"
                );
                if index == 0 {
                    baseline = Some((
                        batch.renderer.readback_pixels().unwrap(),
                        read_buffer(batch.renderer.device().unwrap(), &depth),
                    ));
                }
            }
            let (color, z) = baseline.unwrap();
            let [packet, _other] = packets;
            (packet, token, color, z, depth, samples[0])
        };
        renderer
            .set_terrain_content_state(ContentSuppressionSnapshot {
                instance_id: captured.instance_id,
                dataset_id: bake.manifest.dataset_id.clone(),
                namespace: captured.namespace,
                recipe_version: bake.manifest.recipe.version,
                recipe_hash: bake.manifest.recipe_hash.clone(),
                suppressed_ids: std::sync::Arc::new(
                    [captured.object_id.clone()].into_iter().collect(),
                ),
            })
            .unwrap();
        assert!(
            !captured.is_current(&scene, &assets),
            "suppression must revoke an interaction before the next frame"
        );
        #[cfg(feature = "rdg_bench_support")]
        {
            use super::render_publication::{diff, read_buffer, read_depth};
            assert!(!token.is_current(&scene, &assets));
            renderer
                .begin_snapshot_view(&mut ViewInstance::new(), packet)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            assert!(
                !token.is_current(&scene, &assets),
                "replay must never renew gameplay authority"
            );
            assert_eq!(
                diff(&expected_color, &renderer.readback_pixels().unwrap()),
                0,
                "suppressed historical tree color"
            );
            assert_eq!(
                diff(
                    &expected_depth,
                    &read_buffer(renderer.device().unwrap(), &depth)
                ),
                0,
                "suppressed historical tree depth"
            );
            let frame = scene.publish_frame();
            renderer
                .extract_view(
                    &frame,
                    &mut ViewInstance::new(),
                    &eye,
                    &assets,
                    FrameTime::default(),
                )
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            let color_delta = diff(&expected_color, &renderer.readback_pixels().unwrap());
            let depth_delta = diff(
                &expected_depth,
                &read_buffer(renderer.device().unwrap(), &depth),
            );
            assert!(
                color_delta > 20 && depth_delta > 20,
                "the suppressed tree must affect both color and depth ({color_delta}, {depth_delta})"
            );
            renderer.set_terrain_config(config.clone()).unwrap();
            eprintln!(
                "terrain-attachments content cameras=2 distinct_owners=2 draw_cap=1 color_pixels={color_delta} depth_pixels={depth_delta} historical_color_diff=0 historical_depth_diff=0 interaction_current=false"
            );
        }
        draw(&mut renderer, &mut scene, camera, &assets, 10001, 0);
        assert_eq!(renderer.terrain_content_stats().draw_instances, 1);
        renderer.clear_terrain_content_state(captured.instance_id, captured.namespace);
        settle_content(&mut renderer, &mut scene);
        let previous_frame = renderer.terrain_content_visible_objects()[0].clone();
        config.content.trees = false;
        renderer.set_terrain_config(config.clone()).unwrap();
        draw(&mut renderer, &mut scene, camera, &assets, 10002, 0);
        assert_eq!(renderer.terrain_content_stats().draw_instances, 0);
        assert!(!previous_frame.is_current(&scene, &assets));
        config.content.trees = true;
        config.content.max_streams = 1;
        renderer.set_terrain_config(config.clone()).unwrap();
        draw(&mut renderer, &mut scene, camera, &assets, 10003, 0);
        assert!(renderer.terrain_content_stats().streams <= 1);
        config.content.max_streams = 2;
        renderer.set_terrain_config(config).unwrap();
        settle_content(&mut renderer, &mut scene);
        let previous_focus = renderer.terrain_content_visible_objects()[0].clone();
        // Both adjacent cells enter demand, exceeding the one-cell per-stream
        // budget. The previous, still-resident page cannot authorize stale draws.
        scene
            .edit_node(camera)
            .set_position(16., 25., 8.)
            .look_at(Vec3::new(17., 0., 8.));
        draw(&mut renderer, &mut scene, camera, &assets, 10004, 0);
        let stats = renderer.terrain_content_stats();
        assert_eq!(stats.draw_instances, 0);
        assert!(
            stats
                .last_error
                .as_ref()
                .is_some_and(|e| e.contains("budget"))
        );
        assert!(!stats.is_settled && !previous_focus.is_current(&scene, &assets));
    }

    #[test]
    fn terrain_linear_gpu_resources_are_released_on_renderer_drop_and_reconstructed() {
        use myth_scene::TerrainContentPrototypeBinding;
        use myth_terrain::linear_content::{
            LinearContentSource, LinearFeature, LinearKind, LinearPoint, bake_linear_content,
            publish_linear_content,
        };
        let fixture = Fixture::new();
        let source =
            myth_terrain::cook::read_dataset(&fixture.0.join("source.myth-terrain")).unwrap();
        // Split the bridge and river into several independently uploadable regions.
        let mut samples = myth_terrain::cook::export_samples(&source).unwrap();
        samples.region_lod = 0;
        let source = import_samples(&samples).unwrap();
        let base = [
            source.root.base_tile_bounds.min_x * i64::from(source.root.grid.tile_cells),
            source.root.base_tile_bounds.min_z * i64::from(source.root.grid.tile_cells),
        ];
        let point = |x, z, y| LinearPoint {
            base_cell: [base[0] + x, base[1] + z],
            offset_m: [0., y, 0.],
        };
        let description = LinearContentSource {
            version: 1,
            dataset_id: source.root.dataset_id.clone(),
            terrain_grid_id: source.root.grid_id.clone(),
            namespace: "88888888-8888-4888-8888-888888888888".into(),
            features: vec![
                LinearFeature {
                    id: "99999999-9999-4999-8999-999999999991".into(),
                    kind: LinearKind::Bridge,
                    points: vec![point(10, 18, 8.), point(54, 18, 8.)],
                    width_m: 6.,
                    shoulder_m: 0.,
                    bed_depth_m: 0.,
                    wall_height_m: 0.,
                    layer_id: None,
                    binding_slot: "bridge".into(),
                },
                LinearFeature {
                    id: "99999999-9999-4999-8999-999999999992".into(),
                    kind: LinearKind::River,
                    points: vec![point(10, 36, 0.), point(54, 36, 0.)],
                    width_m: 8.,
                    shoulder_m: 2.,
                    bed_depth_m: 2.,
                    wall_height_m: 0.,
                    layer_id: None,
                    binding_slot: "water".into(),
                },
            ],
        };
        let mut bake = bake_linear_content(&source, &description).unwrap();
        let region_count = bake.pages.len();
        assert!(region_count > 1);
        let path = publish_linear_content(&bake, &fixture.0.join("linear")).unwrap();
        publish(
            &mut bake.terrain,
            &fixture.0.join("linear-source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut runtime = cook(&bake.terrain, &CookRecipe::default()).unwrap();
        runtime.root.content_refs.push(
            bake.manifest
                .content_ref(format!(
                    "linear/{}",
                    path.file_name().unwrap().to_str().unwrap()
                ))
                .unwrap(),
        );
        publish(
            &mut runtime,
            &fixture.0.join("world.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let (assets, mut scene, owner, camera) = fixture.scene();
        let prototype = scene.meshes.iter().next().unwrap().1.geometry;
        // Textured author bindings exercise the physical shader's UV path on
        // generated P8 geometry, including reconstruction after device teardown.
        let map_image = assets.images.add(myth_resources::Image::new(
            2,
            2,
            1,
            myth_resources::ImageDimension::D2,
            myth_resources::PixelFormat::Rgba8Unorm,
            Some(
                [
                    255, 255, 255, 255, 224, 224, 224, 255, 224, 224, 224, 255, 255, 255, 255, 255,
                ]
                .to_vec(),
            ),
        ));
        let mut map = myth_resources::Texture::new_2d(Some("linear author checker"), map_image);
        map.color_space = myth_resources::ColorSpace::Srgb;
        let map = assets.textures.add(map);
        let bridge_material = assets
            .materials
            .add(PhysicalMaterial::new(Vec4::new(0.9, 0.65, 0.02, 1.)).with_map(map));
        let water_material = assets
            .materials
            .add(PhysicalMaterial::new(Vec4::new(0.02, 0.1, 0.95, 1.)).with_map(map));
        let mut instance = scene.terrain_instance(owner).unwrap().clone();
        instance.content_bindings.insert(
            "bridge".into(),
            TerrainContentPrototypeBinding {
                geometry: prototype,
                material: bridge_material,
            },
        );
        instance.content_bindings.insert(
            "water".into(),
            TerrainContentPrototypeBinding {
                geometry: prototype,
                material: water_material,
            },
        );
        scene.set_terrain_instance(owner, instance);
        let author_meshes = scene.meshes.len();
        let settle_linear = |renderer: &mut Renderer, scene: &mut Scene| {
            let deadline = Instant::now() + Duration::from_secs(30);
            for frame in 0..10000 {
                draw(renderer, scene, camera, &assets, frame, 0);
                let stats = renderer.terrain_linear_stats();
                if stats.is_settled && stats.drawn_meshes > 0 && renderer.terrain_stats().is_settled
                {
                    return;
                }
                assert!(
                    Instant::now() < deadline,
                    "linear resource reconstruction timeout: {stats:?}"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
            unreachable!()
        };
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        // Wait until all CPU pages are available so both cameras request exactly the
        // same physical work. Raising the limit admits one region-sized upload budget.
        let mut config = renderer.terrain_config().clone();
        config.linear.max_upload_bytes_per_frame = 1;
        renderer.set_terrain_config(config.clone()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut tick = 0;
        loop {
            draw(&mut renderer, &mut scene, camera, &assets, tick, 0);
            tick += 1;
            let stats = renderer.terrain_linear_stats();
            assert_eq!(stats.active_gpu_bytes, 0);
            if stats
                .residency
                .iter()
                .any(|stream| stream.resident_pages == region_count)
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "linear inputs did not load: {stats:?}"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        // The clipped bridge and river regions each fit this allowance by themselves.
        let region_budget = 1_500;
        config.linear.max_upload_bytes_per_frame = region_budget;
        renderer.set_terrain_config(config).unwrap();
        {
            let frame = scene.publish_frame();
            let sample = frame.scene().camera(camera).unwrap().sample();
            let time = FrameTime {
                frame_count: tick,
                ..Default::default()
            };
            let mut views = [ViewInstance::new(), ViewInstance::new()];
            let mut physical_bytes = None;
            for view in &mut views {
                renderer
                    .begin_view(&frame, view, &sample, &assets, time)
                    .unwrap()
                    .render_with_output()
                    .expect("linear terrain view submitted");
                let stats = renderer.terrain_linear_stats();
                assert!(stats.active_meshes > 0 && stats.active_meshes < region_count);
                assert!(stats.active_gpu_bytes <= region_budget);
                assert_eq!(stats.upload_bytes_this_frame, stats.active_gpu_bytes);
                let partial = renderer
                    .publish_ready_terrain()
                    .unwrap()
                    .select(
                        frame.scene(),
                        &assets,
                        sample.world_matrix().translation.into(),
                    )
                    .expect("resident linear regions publish while later uploads wait")
                    .unwrap();
                assert_eq!(partial.attachment_frame().items.len(), stats.drawn_meshes);
                assert_eq!(
                    *physical_bytes.get_or_insert(stats.active_gpu_bytes),
                    stats.active_gpu_bytes,
                    "the second camera took another linear upload allowance"
                );
            }
        }
        settle_linear(&mut renderer, &mut scene);
        let owned: Vec<_> = renderer
            .context
            .as_ref()
            .unwrap()
            .render_frame
            .extracted_scene
            .render_items
            .iter()
            .filter(|item| {
                item.node_handle == owner
                    && (item.material == bridge_material || item.material == water_material)
            })
            .map(|item| item.geometry)
            .collect();
        assert!(owned.len() >= 2 && renderer.terrain_linear_stats().active_gpu_bytes > 0);
        assert_eq!(scene.meshes.len(), author_meshes);
        drop(renderer);
        assert!(
            owned
                .iter()
                .all(|handle| assets.geometries.get(*handle).is_none()),
            "renderer-owned linear Geometry must not survive device teardown in AssetServer"
        );
        assert!(assets.geometries.get(prototype).is_some());
        assert!(
            assets.materials.get(bridge_material).is_some()
                && assets.materials.get(water_material).is_some()
        );
        let mut replacement =
            init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        {
            let frame = scene.publish_frame();
            let eye = frame.scene().camera(camera).unwrap().sample();
            let demand = crate::TerrainDemand::capture(&frame, &assets, &[eye]).unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                tick += 1;
                let time = FrameTime {
                    frame_count: tick,
                    time: tick as f32 / 60.0,
                    ..Default::default()
                };
                let pages = replacement.maintain_terrain(&demand, time).unwrap();
                let linear = replacement.terrain_linear_stats();
                if linear.is_settled
                    && linear.active_gpu_bytes > 0
                    && replacement.terrain_stats().is_settled
                {
                    let packet = OwnedViewExtractor::default()
                        .capture_with_ready_terrain(&frame, &eye, &assets, time, &pages, &[])
                        .unwrap();
                    replacement
                        .begin_snapshot_view(&mut ViewInstance::new(), packet)
                        .unwrap()
                        .render_with_output()
                        .unwrap();
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "cold linear maintenance timeout: {linear:?}"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        let pixels = replacement.readback_pixels().unwrap();
        assert!(
            pixels
                .chunks_exact(4)
                .filter(|p| p[2] > p[0].saturating_add(20) && p[2] > p[1].saturating_add(20))
                .count()
                > 20,
            "recreated independent water must produce visible blue pixels"
        );
        assert!(
            pixels
                .chunks_exact(4)
                .filter(|p| p[0] > p[2].saturating_add(20) && p[1] > p[2].saturating_add(15))
                .count()
                > 20,
            "recreated bridge must produce visible warm pixels"
        );
        assert!(replacement.terrain_linear_stats().active_gpu_bytes > 0);
        assert_eq!(scene.meshes.len(), author_meshes);

        #[cfg(feature = "rdg_bench_support")]
        {
            use super::render_publication::{depth_buffer, diff, read_buffer, read_depth};
            scene.ssao.set_enabled(false);
            scene.bloom.set_enabled(false);
            scene
                .camera_mut(camera)
                .unwrap()
                .set_aa_mode(AntiAliasingMode::None);
            let depth = depth_buffer(&replacement);
            let time = FrameTime {
                frame_count: tick,
                ..Default::default()
            };
            let frame = scene.publish_frame();
            let eye = frame.scene().camera(camera).unwrap().sample();
            replacement
                .begin_view(&frame, &mut ViewInstance::new(), &eye, &assets, time)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            let reference = replacement.readback_pixels().unwrap();
            let reference_depth = read_buffer(replacement.device().unwrap(), &depth);
            let bytes = replacement.terrain_linear_stats().active_gpu_bytes;
            let bridge = replacement
                .context
                .as_ref()
                .unwrap()
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .find(|row| row.node_handle == owner && row.material == bridge_material)
                .unwrap()
                .geometry;
            let ready = replacement.publish_ready_terrain().unwrap();
            replacement
                .extract_view(&frame, &mut ViewInstance::new(), &eye, &assets, time)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            assert_eq!(
                diff(&reference, &replacement.readback_pixels().unwrap()),
                0,
                "detached linear color"
            );
            assert_eq!(
                diff(
                    &reference_depth,
                    &read_buffer(replacement.device().unwrap(), &depth)
                ),
                0,
                "detached linear depth"
            );
            let mut disabled = replacement.terrain_config().clone();
            disabled.linear.enabled = false;
            replacement.set_terrain_config(disabled).unwrap();
            replacement
                .begin_view(&frame, &mut ViewInstance::new(), &eye, &assets, time)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            let color_delta = diff(&reference, &replacement.readback_pixels().unwrap());
            let depth_delta = diff(
                &reference_depth,
                &read_buffer(replacement.device().unwrap(), &depth),
            );
            assert!(
                color_delta > 20 && depth_delta > 20,
                "linear geometry must contribute color and depth ({color_delta}, {depth_delta})"
            );
            assert_eq!(replacement.terrain_linear_stats().retired_gpu_bytes, bytes);
            let packet = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        OwnedViewExtractor::default().capture_with_ready_terrain(
                            &frame,
                            &eye,
                            &assets,
                            time,
                            &ready,
                            &[],
                        )
                    })
                    .join()
                    .unwrap()
            })
            .unwrap();
            drop(ready);
            assets
                .geometries
                .insert_ready(bridge, myth_resources::Geometry::new());
            let new_identity = assets
                .geometries
                .get_version_and_identity(bridge)
                .unwrap()
                .1;
            replacement
                .begin_snapshot_view(&mut ViewInstance::new(), packet)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            assert_eq!(
                diff(&reference, &replacement.readback_pixels().unwrap()),
                0,
                "retired linear color after same-handle replacement"
            );
            assert_eq!(
                diff(
                    &reference_depth,
                    &read_buffer(replacement.device().unwrap(), &depth)
                ),
                0,
                "retired linear depth after same-handle replacement"
            );
            let mut empty_scene = Scene::new();
            let empty = empty_scene.publish_frame();
            let deadline = Instant::now() + Duration::from_secs(15);
            while replacement.terrain_linear_stats().retired_gpu_bytes > 0 {
                assert!(
                    Instant::now() < deadline,
                    "detached submissions must drain linear retirement"
                );
                replacement
                    .extract_view(&empty, &mut ViewInstance::new(), &eye, &assets, time)
                    .unwrap()
                    .render_with_output()
                    .unwrap();
                replacement.readback_pixels().unwrap();
            }
            assert_eq!(
                assets
                    .geometries
                    .get_version_and_identity(bridge)
                    .unwrap()
                    .1,
                new_identity
            );
            eprintln!(
                "terrain-attachments linear color_pixels={color_delta} depth_pixels={depth_delta} held_bytes={bytes} detached_replay_diff=0 retired_bytes=0"
            );
        }
    }
}
