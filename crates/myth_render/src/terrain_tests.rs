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
            input.coverage.fill(0);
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
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .all(|item| item.world_matrix == item.prev_world_matrix)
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
    fn limited_uploads_and_rapid_focus_changes_preserve_visible_morph_continuity() {
        let fixture = Fixture::with_relief(true);
        let (assets, mut scene, _, camera) = fixture.scene();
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
}
