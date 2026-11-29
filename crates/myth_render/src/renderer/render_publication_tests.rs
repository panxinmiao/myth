mod render_publication {
    use super::*;
    use crate::graph::core::RenderGraph;
    use crate::renderer::pipeline_compilation_tests::CopyDepth;
    use myth_assets::{GeometryHandle, ImageHandle};
    use myth_resources::Mesh;
    use myth_scene::{CameraSample, Node};
    use slotmap::Key;

    const SIDE: u32 = 128;

    include!("temporal_publication_tests.rs");
    include!("taa_publication_tests.rs");
    include!("environment_publication_tests.rs");

    include!("mesh_backend_publication_tests.rs");
    include!("ordinary_image_publication_tests.rs");
    include!("visibility_membership_tests.rs");

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn ordinary_views_share_world_rows_and_render_the_published_uniforms() {
        use myth_resources::material::RenderableMaterialTrait;

        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.ssao.set_enabled(false);
        scene.bloom.set_enabled(false);
        scene.environment.set_ambient_light(Vec3::ONE);
        let stable = scene.spawn_box(0.8, 0.8, 0.3, PhysicalMaterial::new(Vec4::ONE), &assets);
        scene.edit_node(stable).set_position(-0.7, 0.0, 0.0);
        let red = Vec4::new(0.9, 0.03, 0.02, 1.0);
        let green = Vec4::new(0.04, 0.9, 0.1, 1.0);
        let changing = scene.spawn_box(0.8, 0.8, 0.3, PhysicalMaterial::new(red), &assets);
        scene.edit_node(changing).set_position(0.7, 0.0, 0.0);
        let owner = assets
            .materials
            .get(scene.meshes[changing].material)
            .unwrap();
        let mut view = ViewInstance::new();
        let eye = camera(0.0);
        let mut inset = renderer.create_offscreen_view(SIDE, SIDE).unwrap();
        let mut inset_view = ViewInstance::new();
        let time = FrameTime::default();
        let frame = scene.publish_frame();
        let first = renderer
            .begin_view(&frame, &mut view, &eye, &assets, time)
            .unwrap();
        let version = owner.data.version();
        owner.as_physical().unwrap().set_color(green);
        assert_eq!(owner.data.version(), version);
        first.render();
        inset
            .begin_view(&frame, &mut inset_view, &eye, &assets, time)
            .unwrap()
            .render();

        drop(frame);
        let first_color = renderer.readback_pixels().unwrap();
        assert_eq!(diff(&first_color, &inset.readback_pixels().unwrap()), 0);
        let main_rows = &renderer
            .context
            .as_ref()
            .unwrap()
            .render_frame
            .extracted_scene
            .render_items;
        let inset_rows = &inset
            .context
            .as_ref()
            .unwrap()
            .render_frame
            .extracted_scene
            .render_items;
        assert_eq!(main_rows.len(), 2);
        assert!(std::ptr::eq(&main_rows[0], &inset_rows[0]));
        assert!(std::ptr::eq(&main_rows[1], &inset_rows[1]));
        assert_eq!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .view_extraction_cache
                .scene_publication
                .lock()
                .recipe_captures(&assets),
            2
        );

        let mut extractor = OwnedViewExtractor::default();
        let world = extractor
            .extract_world(&scene.publish_frame(), &assets, time)
            .unwrap();
        owner.as_physical().unwrap().set_color(red);
        renderer
            .begin_view(&world, &mut view, &eye, &assets, time)
            .unwrap()
            .render();
        let green_frame = renderer.readback_pixels().unwrap();
        assert!(diff(&first_color, &green_frame) > 64);
        renderer
            .begin_view(&scene.publish_frame(), &mut view, &eye, &assets, time)
            .unwrap()
            .render();
        assert_eq!(diff(&first_color, &renderer.readback_pixels().unwrap()), 0);
        assert!(
            renderer
                .begin_view(&world, &mut view, &eye, &assets, time)
                .is_none()
        );
        inset
            .begin_view(&world, &mut inset_view, &eye, &assets, time)
            .unwrap()
            .render();
        assert_eq!(diff(&green_frame, &inset.readback_pixels().unwrap()), 0);
    }

    #[cfg(feature = "terrain")]
    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn detached_origin_retries_rebase_for_batch_and_owned_views() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut camera_cuts = Vec::new();
        for owned in [false, true] {
            let mut scene = Scene::new();
            scene.ssao.set_enabled(false);
            let mut author = Camera::new_perspective(45.0, 1.0, 0.1);
            author.set_aa_mode(AntiAliasingMode::None);
            let mut view = ViewInstance::new();
            let mut producer = OwnedViewExtractor::default();
            for (step, x) in [0.0, 0.1, 0.25, 0.25, 0.4].into_iter().enumerate() {
                if step == 2 {
                    scene.rebase_world([1, 0], 0.0).unwrap();
                }
                author.update_view_projection(&Affine3A::from_translation(Vec3::new(x, 0.0, 5.0)));
                let sample = author.sample();
                let frame = scene.publish_frame();
                let time = FrameTime {
                    frame_count: step as u64,
                    ..Default::default()
                };
                let submit = |attempt: ExtractedView<'_>| {
                    if step == 2 {
                        attempt.render_with_acquire_timeout()
                    } else {
                        attempt.render_with_output()
                    }
                };
                let receipt = if owned {
                    let packet = producer.capture(&frame, &sample, &assets, time).unwrap();
                    submit(renderer.begin_snapshot_view(&mut view, packet).unwrap())
                } else {
                    let mut batch = renderer
                        .extract_views(&frame, [(&mut view, &sample)], &assets, time)
                        .unwrap();
                    submit(batch.next_view().unwrap())
                };
                assert_eq!(receipt.is_some(), step != 2);
                let uniforms = renderer
                    .context
                    .as_ref()
                    .unwrap()
                    .render_frame
                    .render_state
                    .uniforms()
                    .read();
                let cut = uniforms.prev_view_projection == uniforms.view_projection;
                camera_cuts.push(cut);
            }
        }
        // Both public paths preserve ordinary camera motion and reset through
        // the failed attempt and the first successful submission after rebase.
        assert_eq!(camera_cuts, [true, false, true, true, false].repeat(2));
    }

    fn pixels(colors: [[u8; 4]; 2]) -> Vec<u8> {
        (0..16).flat_map(|i| colors[(i / 4 + i % 4) % 2]).collect()
    }

    fn texture(image: ImageHandle, filter: wgpu::FilterMode) -> Texture {
        let mut texture = Texture::new_2d(Some("PBR publication checker"), image);
        texture.color_space = ColorSpace::Linear;
        texture.generate_mipmaps = false;
        texture.sampler.mag_filter = filter;
        texture.sampler.min_filter = filter;
        texture
    }

    struct Pair {
        nodes: [NodeHandle; 2],
        geometry: GeometryHandle,
        material: MaterialHandle,
        texture: TextureHandle,
        image: ImageHandle,
    }

    impl Pair {
        fn spawn(
            scene: &mut Scene,
            assets: &AssetServer,
            parent: NodeHandle,
            geometry: Geometry,
            colors: [[u8; 4]; 2],
        ) -> Self {
            let image = assets.images.add(Image::new_dynamic(
                4,
                4,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                pixels(colors),
            ));
            let texture = assets
                .textures
                .add(texture(image, wgpu::FilterMode::Nearest));
            let geometry = assets.geometries.add(geometry);
            let material = assets
                .materials
                .add(PhysicalMaterial::new(Vec4::ONE).with_map(texture));
            let nodes = [-0.72, 0.72].map(|x| {
                let node = scene.add_mesh_to_parent(Mesh::new(geometry, material), parent);
                scene.edit_node(node).set_position(x, 0.0, 0.0);
                node
            });
            Self {
                nodes,
                geometry,
                material,
                texture,
                image,
            }
        }

        fn remove(&self, scene: &mut Scene, assets: &AssetServer) {
            // SlotMap reuses recently freed indices first.
            for &node in self.nodes.iter().rev() {
                scene.remove_node(node);
            }
            assert!(assets.geometries.remove(self.geometry).is_some());
            assert!(assets.materials.remove(self.material).is_some());
            assert!(assets.textures.remove(self.texture).is_some());
            assert!(assets.images.remove(self.image).is_some());
        }
    }

    fn assert_new_generation<K: Key>(old: K, new: K) {
        assert_eq!(old.data().as_ffi() as u32, new.data().as_ffi() as u32);
        assert_ne!(
            old, new,
            "replacement must reuse the slot with a new generation"
        );
    }

    fn advance(
        scene: &mut Scene,
        assets: &AssetServer,
        parent: NodeHandle,
        pair: &mut Pair,
        frame: u64,
    ) {
        match frame {
            0 => assets
                .materials
                .get(pair.material)
                .unwrap()
                .as_physical()
                .unwrap()
                .set_color(Vec4::new(0.42, 0.67, 0.91, 1.0)),
            1 => {
                assets
                    .images
                    .update_dynamic_data(
                        pair.image,
                        &pixels([[30, 255, 85, 255], [172, 91, 245, 255]]),
                    )
                    .unwrap();
            }
            2 => {
                scene.edit_node(parent).set_position(0.23, 0.27, 0.55);
                assets
                    .geometries
                    .insert_ready(pair.geometry, Geometry::new_box(0.76, 1.19, 0.62));
                assets
                    .textures
                    .insert_ready(pair.texture, texture(pair.image, wgpu::FilterMode::Linear));
            }
            3 => {
                pair.remove(scene, assets);
                let replacement = Pair::spawn(
                    scene,
                    assets,
                    parent,
                    Geometry::new_box(0.81, 0.67, 0.28),
                    [[225, 90, 37, 255], [35, 110, 237, 255]],
                );
                for (&old, &new) in pair.nodes.iter().zip(&replacement.nodes) {
                    assert_new_generation(old, new);
                }
                assert_new_generation(pair.geometry, replacement.geometry);
                assert_new_generation(pair.material, replacement.material);
                assert_new_generation(pair.texture, replacement.texture);
                assert_new_generation(pair.image, replacement.image);
                *pair = replacement;
            }
            4 => pair.remove(scene, assets),
            _ => unreachable!(),
        }
    }

    pub(super) fn camera(x: f32) -> CameraSample {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        camera.set_viewport_size(SIDE as f32, SIDE as f32);
        camera.set_aa_mode(AntiAliasingMode::None);
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(x, 0.0, 5.0)));
        camera.sample()
    }

    pub(super) fn depth_buffer(renderer: &Renderer) -> wgpu::Buffer {
        let target = renderer.headless_texture().unwrap();
        let pitch = (target.width() * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        renderer
            .device()
            .unwrap()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("publication depth"),
                size: u64::from(pitch) * u64::from(target.height()),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
    }

    pub(super) fn read_depth<'a>(
        buffer: &'a wgpu::Buffer,
    ) -> impl FnOnce(&mut RenderGraph<'a>, GraphBlackboard) -> GraphBlackboard + 'a {
        move |graph, output| {
            graph.add_pass("Read_Publication_Depth", |builder| {
                let depth = builder.read_texture(output.scene_depth.unwrap());
                builder.mark_side_effect();
                (CopyDepth { depth, buffer }, ())
            });
            output
        }
    }

    pub(super) fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
        let (tx, rx) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |s| tx.send(s).unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let bytes = buffer.slice(..).get_mapped_range().to_vec();
        buffer.unmap();
        bytes
    }

    struct Observation {
        color: Vec<u8>,
        depth: Vec<u8>,
        draws: u32,
        instances: u64,
        matrices: [(Mat4, Mat4); 2],
        rebuilt: u32,
        reused: u32,
    }

    fn observe(
        renderer: &mut Renderer,
        depth: &wgpu::Buffer,
        nodes: [NodeHandle; 2],
    ) -> Observation {
        let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
        assert!(diagnostics.queue_submitted());
        let submissions = diagnostics.mesh_submissions();
        let draws = submissions.cpu_indexed_draws + submissions.cpu_nonindexed_draws;
        assert!(draws > 0 && submissions.cpu_instances >= 2);
        assert_eq!(submissions.gpu_indexed_indirect_draws, 0);
        let color = renderer.readback_pixels().unwrap();
        let bytes = read_buffer(renderer.device().unwrap(), depth);
        let rw = diagnostics.render_world();
        assert_eq!(rw.render_item_count(), 2);
        let scene = &renderer
            .context
            .as_ref()
            .unwrap()
            .render_frame
            .extracted_scene;
        let matrices = nodes.map(|node| scene.test_mesh_transforms(node));
        Observation {
            color,
            depth: bytes,
            draws,
            instances: submissions.cpu_instances,
            matrices,
            rebuilt: rw.render_items_rebuilt(),
            reused: rw.render_items_reused(),
        }
    }

    pub(super) fn diff(a: &[u8], b: &[u8]) -> usize {
        assert_eq!(a.len(), (SIDE * SIDE * 4) as usize);
        assert_eq!(a.len(), b.len());
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(x, y)| x != y)
            .count()
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn camera_views_share_frozen_appearance_until_the_next_extraction() {
        use myth_resources::material::RenderableMaterialTrait;

        fn setup(colors: [[u8; 4]; 2]) -> (Scene, AssetServer, Pair) {
            let mut scene = Scene::new();
            scene.bloom.set_enabled(false);
            scene.ssao.set_enabled(false);
            scene.environment.set_ambient_light(Vec3::splat(0.8));
            let parent = scene.add_node(Node::new());
            let assets = AssetServer::new();
            let pair = Pair::spawn(
                &mut scene,
                &assets,
                parent,
                Geometry::new_box(1.0, 0.88, 0.35),
                colors,
            );
            (scene, assets, pair)
        }

        let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut ordinary = make();
        let mut candidate = make();
        let adapter = candidate.wgpu_ctx().unwrap().adapter_info().unwrap();
        assert_eq!(adapter.backend, wgpu::Backend::Vulkan);
        eprintln!("MATERIAL_ADAPTER {:?}", adapter.name);
        let taps = [&ordinary, &candidate].map(depth_buffer);
        let mut ordinary_views = [ViewInstance::new(), ViewInstance::new()];
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        // Identical cameras isolate appearance changes from the view switch.
        let eye = camera(0.0);
        let (mut scene, assets, pair) = setup([[252, 52, 28, 255], [222, 191, 46, 255]]);
        let (_, other_assets, other_pair) = setup([[101, 20, 219, 255], [129, 251, 103, 255]]);
        assert_eq!(pair.material, other_pair.material);
        assert_eq!(pair.texture, other_pair.texture);
        assert_eq!(pair.geometry, other_pair.geometry);
        let other_image = assets.images.add(Image::new_dynamic(
            4,
            4,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            pixels([[255, 61, 208, 255], [82, 94, 232, 255]]),
        ));
        let other_texture = assets
            .textures
            .add(texture(pair.image, wgpu::FilterMode::Nearest));
        let capture_count = |renderer: &Renderer, namespace: &AssetServer| {
            renderer
                .context
                .as_ref()
                .unwrap()
                .view_extraction_cache
                .scene_publication
                .lock()
                .recipe_captures(namespace)
        };
        let mut previous: Option<Observation> = None;
        let states = [
            "cold",
            "unchanged",
            "uniform",
            "pixels",
            "descriptor",
            "topology",
            "new_owner",
            "same_version_new_owner",
            "other_namespace",
        ];
        for (step, state) in states.into_iter().enumerate() {
            let frame = scene.publish_frame();
            let view = step % 2;
            let namespace = if state == "other_namespace" {
                &other_assets
            } else {
                &assets
            };
            let time = FrameTime {
                frame_count: step as u64,
                ..Default::default()
            };
            ordinary
                .begin_view(&frame, &mut ordinary_views[view], &eye, namespace, time)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[0]))
                .render();
            let expected = observe(&mut ordinary, &taps[0], pair.nodes);
            let before = capture_count(&candidate, namespace);
            let pending = candidate
                .extract_view(&frame, &mut views[view], &eye, namespace, time)
                .unwrap();

            // Write into the main world while this publication is in flight.
            match state {
                "unchanged" => {
                    let owner = assets.materials.get(pair.material).unwrap();
                    let version = owner.data.version();
                    owner
                        .as_physical()
                        .unwrap()
                        .set_color(Vec4::new(0.32, 0.61, 0.96, 1.0));
                    assert_eq!(
                        owner.data.version(),
                        version,
                        "uniform-only edit must keep the pipeline version"
                    );
                }
                "uniform" => {
                    assets
                        .images
                        .update_dynamic_data(
                            pair.image,
                            &pixels([[30, 255, 85, 255], [172, 91, 245, 255]]),
                        )
                        .unwrap();
                }
                "pixels" => assets.textures.insert_ready(
                    pair.texture,
                    texture(other_image, wgpu::FilterMode::Nearest),
                ),
                "descriptor" => assets
                    .materials
                    .get(pair.material)
                    .unwrap()
                    .as_physical()
                    .unwrap()
                    .set_map(Some(other_texture)),
                "topology" | "new_owner" => {
                    let same_version = state == "new_owner";
                    let (old, old_version, old_identity) = assets
                        .materials
                        .get_entry_with_identity(pair.material)
                        .unwrap();
                    let color = if same_version {
                        Vec4::new(0.9, 0.2, 0.45, 1.0)
                    } else {
                        Vec4::new(0.22, 0.8, 0.51, 1.0)
                    };
                    assets.materials.insert_ready(
                        pair.material,
                        PhysicalMaterial::new(color).with_map(pair.texture),
                    );
                    let (new, version, identity) = assets
                        .materials
                        .get_entry_with_identity(pair.material)
                        .unwrap();
                    assert_eq!(version, old_version);
                    assert_ne!(identity, old_identity);
                    if same_version {
                        assert_eq!(old.data.version(), new.data.version());
                        assert_eq!(
                            old.publication_gate().idle_revision(),
                            new.publication_gate().idle_revision()
                        );
                    }
                }
                _ => {}
            }
            pending
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[1]))
                .render();
            let actual = observe(&mut candidate, &taps[1], pair.nodes);
            if state == "unchanged" {
                let mut second_camera = ViewInstance::new();
                candidate
                    .extract_views(&frame, [(&mut second_camera, &eye)], namespace, time)
                    .unwrap()
                    .next_view()
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[1]))
                    .render();
                let second = observe(&mut candidate, &taps[1], pair.nodes);
                assert_eq!(
                    diff(&actual.color, &second.color),
                    0,
                    "both cameras see the same published color"
                );
            }
            let captures = capture_count(&candidate, namespace) - before;
            assert_eq!(
                captures,
                usize::from(!matches!(state, "unchanged" | "pixels" | "descriptor")),
                "{state}"
            );
            assert_eq!(diff(&actual.color, &expected.color), 0, "{state} color");
            assert_eq!(diff(&actual.depth, &expected.depth), 0, "{state} depth");
            assert_eq!((actual.draws, actual.instances), (2, 2));
            assert_eq!(views[view].output().unwrap().scene_frame, frame.id());
            let changed = previous.as_ref().map_or(0, |prev| {
                assert_eq!(diff(&prev.depth, &actual.depth), 0, "{state} geometry");
                let changed = diff(&prev.color, &actual.color);
                assert_eq!(changed > 0, state != "unchanged", "{state} visible edit");
                changed
            });
            eprintln!(
                "MATERIAL_VIEW state={state} view={view} captures={captures} changed_pixels={changed}"
            );
            if let Some(dir) = std::env::var_os("MYTH_PUBLICATION_TEST_ARTIFACTS") {
                let dir = std::path::PathBuf::from(dir);
                for (name, out) in [("ordinary", &expected), ("candidate", &actual)] {
                    std::fs::write(dir.join(format!("{state}-{name}.rgba")), &out.color).unwrap();
                    std::fs::write(dir.join(format!("{state}-{name}.depth32")), &out.depth)
                        .unwrap();
                }
            }
            previous = Some(actual);
        }
    }

    type ColorAndDepth = (Vec<u8>, Vec<u8>);

    fn changed_pixels(a: &[u8], b: &[u8]) -> usize {
        assert_eq!(a.len(), b.len());
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum EffectPreset {
        Off,
        A,
        B,
    }

    fn check_screen_effect_publication(
        mut scene: Scene,
        assets: &AssetServer,
        label: &str,
        wide_target_aa: AntiAliasingMode,
        enable: impl Fn(&mut Scene, bool),
        set_parameters: impl Fn(&Scene, EffectPreset),
        check_colors: impl Fn(u32, &[u8], &[u8], &[u8]),
    ) {
        use std::hash::{DefaultHasher, Hash, Hasher};

        struct Target {
            renderer: Renderer,
            view: ViewInstance,
            depth: wgpu::Buffer,
        }
        impl Target {
            fn new((width, height): (u32, u32)) -> Self {
                let mut renderer =
                    init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
                renderer.resize(width, height);
                let depth = depth_buffer(&renderer);
                Self {
                    renderer,
                    depth,
                    view: ViewInstance::new(),
                }
            }

            fn read(&mut self) -> ColorAndDepth {
                let expected_msaa = self
                    .view
                    .camera_settings
                    .aa_mode
                    .unwrap_or(AntiAliasingMode::None)
                    .msaa_sample_count();
                assert_eq!(
                    self.renderer
                        .context
                        .as_ref()
                        .unwrap()
                        .wgpu_ctx
                        .msaa_samples,
                    expected_msaa
                );
                (
                    self.renderer.readback_pixels().unwrap(),
                    read_buffer(self.renderer.device().unwrap(), &self.depth),
                )
            }
        }
        let configure = |scene: &mut Scene, preset| {
            enable(scene, preset != EffectPreset::Off);
            set_parameters(scene, preset);
        };
        let eye = camera(0.0);
        let sizes = [(128, 128), (192, 96)];
        let new_targets = || {
            let mut targets = sizes.map(Target::new);
            targets[1].view.camera_settings.aa_mode = Some(wide_target_aa);
            targets
        };
        let presets = [EffectPreset::Off, EffectPreset::A, EffectPreset::B];
        // Every receiver executes the same sequence, so the blue-noise frame index
        // agrees. Using one camera sample deliberately leaves its authored size unchanged.
        let time = FrameTime {
            frame_count: 87,
            ..Default::default()
        };
        let reference = {
            let mut targets = new_targets();
            presets.map(|preset| {
                configure(&mut scene, preset);
                let frame = scene.publish_frame();
                targets.each_mut().map(|target| {
                    target
                        .renderer
                        .begin_view(&frame, &mut target.view, &eye, assets, time)
                        .unwrap()
                        .add_custom_pass(HookStage::BeforePostProcess, read_depth(&target.depth))
                        .render_with_output()
                        .unwrap();
                    target.read()
                })
            })
        };
        for (i, (width, height)) in sizes.into_iter().enumerate() {
            let (disabled, weak, strong) = (&reference[0][i], &reference[1][i], &reference[2][i]);
            assert_eq!(disabled.0.len(), (width * height * 4) as usize);
            check_colors(width, &disabled.0, &weak.0, &strong.0);
            let changed = changed_pixels(&weak.0, &strong.0);
            assert!(
                changed > 0,
                "{label} must change final PBR color at {width}x{height}"
            );
            assert_eq!(
                changed_pixels(&weak.1, &strong.1),
                0,
                "{label} preserves depth"
            );
            assert_eq!(changed_pixels(&disabled.1, &strong.1), 0);
            assert!(strong.1.chunks_exact(4).any(|pixel| pixel != [0; 4]));
            let mut signature = DefaultHasher::new();
            [disabled, weak, strong].hash(&mut signature);
            eprintln!(
                "{label} {width}x{height} changed {changed} PBR pixels, color/depth hash {:016x}",
                signature.finish()
            );
        }

        let mut extractor = OwnedViewExtractor::default();
        extractor.enable_scene_stream();
        #[derive(Debug, Clone, Copy)]
        enum Path {
            Detached,
            Batch,
            Owned,
            Ordinary,
        }
        for path in [Path::Detached, Path::Batch, Path::Owned, Path::Ordinary] {
            let mut targets = new_targets();
            for (preset, expected) in presets.into_iter().zip(&reference) {
                configure(&mut scene, preset);
                let other = if preset == EffectPreset::B {
                    EffectPreset::Off
                } else {
                    EffectPreset::B
                };
                let frame = scene.publish_frame();
                match path {
                    Path::Detached => {
                        let pending = targets.each_mut().map(|target| {
                            target
                                .renderer
                                .extract_view(&frame, &mut target.view, &eye, assets, time)
                                .unwrap()
                                .add_custom_pass(
                                    HookStage::BeforePostProcess,
                                    read_depth(&target.depth),
                                )
                        });
                        drop(frame);
                        configure(&mut scene, other);
                        for attempt in pending {
                            attempt.render_with_output().unwrap();
                        }
                    }
                    Path::Batch => {
                        let pending = targets.each_mut().map(|target| {
                            (
                                target
                                    .renderer
                                    .extract_views(&frame, [(&mut target.view, &eye)], assets, time)
                                    .unwrap(),
                                &target.depth,
                            )
                        });
                        drop(frame);
                        configure(&mut scene, other);
                        for (mut batch, depth) in pending {
                            batch
                                .next_view()
                                .unwrap()
                                .add_custom_pass(HookStage::BeforePostProcess, read_depth(depth))
                                .render_with_output()
                                .unwrap();
                        }
                    }
                    Path::Owned => {
                        // Packets are single-use. Seal both from this exact publication before choosing a target.
                        let packets =
                            sizes.map(|_| extractor.capture(&frame, &eye, assets, time).unwrap());
                        drop(frame);
                        configure(&mut scene, other);
                        for (target, packet) in targets.iter_mut().zip(packets) {
                            target
                                .renderer
                                .begin_snapshot_view(&mut target.view, packet)
                                .unwrap()
                                .add_custom_pass(
                                    HookStage::BeforePostProcess,
                                    read_depth(&target.depth),
                                )
                                .render_with_output()
                                .unwrap();
                        }
                    }
                    Path::Ordinary => {
                        for target in &mut targets {
                            let pending = target
                                .renderer
                                .begin_view(&frame, &mut target.view, &eye, assets, time)
                                .unwrap();
                            set_parameters(frame.scene(), other);
                            pending
                                .add_custom_pass(
                                    HookStage::BeforePostProcess,
                                    read_depth(&target.depth),
                                )
                                .render_with_output()
                                .unwrap();
                            set_parameters(frame.scene(), preset);
                        }
                    }
                }
                for ((target, (width, height)), expected) in
                    targets.iter_mut().zip(sizes).zip(expected)
                {
                    let (color, depth) = target.read();
                    assert_eq!(
                        changed_pixels(&expected.0, &color),
                        0,
                        "{path:?} {preset:?} {width}x{height} color"
                    );
                    assert_eq!(
                        changed_pixels(&expected.1, &depth),
                        0,
                        "{path:?} {preset:?} {width}x{height} depth"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn ssao_publications_match_live_pbr_color_and_depth_at_the_receiving_extent() {
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        assert!(!scene.ssao.enabled);
        scene.bloom.set_enabled(false);
        scene.environment.set_ambient_light(Vec3::splat(0.8));
        scene.ssao.set_radius(1.2);
        scene.ssao.set_bias(0.01);
        let material = assets.materials.add(PhysicalMaterial::new(Vec4::ONE));
        // The raised block occludes ambient light at its contact with the wall.
        for (extent, z) in [
            (Vec3::new(4.0, 3.0, 0.2), -0.1),
            (Vec3::new(1.0, 1.2, 0.6), 0.3),
        ] {
            let geometry = assets
                .geometries
                .add(Geometry::new_box(extent.x, extent.y, extent.z));
            let node = scene.add_mesh(Mesh::new(geometry, material));
            scene.edit_node(node).set_position(0.0, 0.0, z);
        }
        check_screen_effect_publication(
            scene,
            &assets,
            "SSAO",
            AntiAliasingMode::None,
            |scene, enabled| scene.ssao.set_enabled(enabled),
            |scene, preset| {
                scene.ssao.uniforms.write().intensity =
                    if preset == EffectPreset::B { 5.0 } else { 0.0 }
            },
            |_, off, zero, _| assert_eq!(changed_pixels(off, zero), 0, "zero-strength SSAO"),
        );
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn ssss_publications_freeze_the_profile_and_only_scatter_the_selected_material() {
        use myth_resources::ssss::SssProfile;

        let assets = AssetServer::new();
        let profile_a = SssProfile::new(Vec3::new(0.01, 0.1, 1.0), 0.005);
        let profile_b = SssProfile::new(Vec3::new(1.0, 0.2, 0.01), 0.1);
        let id = assets.sss_registry.write().add(&profile_a).unwrap();
        let image = assets.images.add(Image::new_dynamic(
            4,
            4,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            pixels([[240, 140, 15, 255], [30, 60, 235, 255]]),
        ));
        let texture = assets
            .textures
            .add(texture(image, wgpu::FilterMode::Nearest));
        let material = || {
            PhysicalMaterial::new(Vec4::ONE)
                .with_map(texture)
                .with_roughness(0.45)
        };
        let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.35, 0.1));
        let mut scene = Scene::new();
        assert!(!scene.ssss.enabled);
        scene.bloom.set_enabled(false);
        scene.environment.set_ambient_light(Vec3::splat(0.55));
        let light = scene.add_light(Light::new_directional(Vec3::ONE, 0.7));
        scene
            .edit_node(light)
            .set_position(-2.0, 1.0, 5.0)
            .look_at(Vec3::ZERO);
        for (x, material) in [(-0.6, material().with_sss_id(id)), (0.6, material())] {
            let mesh = scene.add_mesh(Mesh::new(geometry, assets.materials.add(material)));
            scene.edit_node(mesh).set_position(x, 0.0, 2.0);
        }

        check_screen_effect_publication(
            scene,
            &assets,
            "SSSS",
            AntiAliasingMode::MSAA(4),
            |scene, enabled| scene.ssss.set_enabled(enabled),
            |_, preset| {
                let profile = if preset == EffectPreset::B {
                    &profile_b
                } else {
                    &profile_a
                };
                assets.sss_registry.write().update(id, profile);
            },
            |width, off, a, b| {
                let stride = width as usize * 4;
                let middle = stride / 2;
                let mut changed_a = 0;
                let mut changed_b = 0;
                let mut untreated = 0;
                let background = &off[..4];
                for ((off, a), b) in off
                    .chunks_exact(stride)
                    .zip(a.chunks_exact(stride))
                    .zip(b.chunks_exact(stride))
                {
                    changed_a += changed_pixels(&off[..middle], &a[..middle]);
                    changed_b += changed_pixels(&a[..middle], &b[..middle]);
                    untreated += off[middle..]
                        .chunks_exact(4)
                        .filter(|p| *p != background)
                        .count();
                    assert_eq!(
                        &off[middle..],
                        &a[middle..],
                        "profile A changed unmarked material"
                    );
                    assert_eq!(
                        &off[middle..],
                        &b[middle..],
                        "profile B changed unmarked material"
                    );
                }
                assert!(changed_a > 0 && changed_b > 0 && untreated > 0);
                eprintln!(
                    "SSSS width={width} off-to-A={changed_a} A-to-B={changed_b} unmarked-visible={untreated}"
                );
            },
        );
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn bloom_uses_extracted_settings_across_scene_edits_and_skipped_views() {
        let setup = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut live = setup();
        let mut extracted = setup();
        let live_depth = depth_buffer(&live);
        let extracted_depth = depth_buffer(&extracted);
        let device = extracted.device().unwrap().clone();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.ssao.set_enabled(false);
        scene.bloom.set_enabled(false);
        scene.spawn_box(
            1.0,
            1.0,
            0.6,
            UnlitMaterial::new(Vec4::new(3.0, 1.0, 0.3, 1.0)),
            &assets,
        );
        let eyes = [camera(0.0), camera(0.6)];
        let mut reference_views = [ViewInstance::new(), ViewInstance::new()];
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let mut owned_view = ViewInstance::new();
        let mut extractor = OwnedViewExtractor::default();
        let mut previous_reference: Option<(Vec<u8>, Vec<u8>)> = None;

        // Render disabled, weak, and strong Bloom. Edit both the scene's enable bit
        // and its uniforms while the extracted frame still awaits composition.
        for (tick, (next_enabled, next_strength)) in [(true, 0.04), (true, 0.4), (false, 0.0)]
            .into_iter()
            .enumerate()
        {
            let time = FrameTime {
                frame_count: tick as u64,
                ..Default::default()
            };
            let frame = scene.publish_frame();
            let id = frame.id();
            let mut reference = Vec::new();
            for (eye, view) in eyes.iter().zip(&mut reference_views) {
                let composer = live.begin_view(&frame, view, eye, &assets, time).unwrap();
                // A shared SceneFrame permits writing this CPU uniform between
                // begin_view and render. An ordinary view must already have captured it.
                let uniforms = &frame.scene().bloom.composite_uniforms;
                let strength = uniforms.read().bloom_strength;
                uniforms.write().bloom_strength = 0.0;
                composer
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&live_depth))
                    .render();
                uniforms.write().bloom_strength = strength;
                reference.push((
                    live.readback_pixels().unwrap(),
                    read_buffer(live.device().unwrap(), &live_depth),
                ));
            }
            assert!(
                diff(&reference[0].1, &reference[1].1) > 0,
                "distinct cameras"
            );
            if let Some((color, depth)) = previous_reference.take() {
                assert!(
                    diff(&reference[0].0, &color) > 0,
                    "Bloom edit must be visible"
                );
                assert_eq!(diff(&reference[0].1, &depth), 0, "Bloom preserves depth");
            }

            let packet = extractor.capture(&frame, &eyes[1], &assets, time).unwrap();
            let before = views.each_ref().map(|v| v.submission_serial());
            let mut batch = extracted
                .extract_views(&frame, views.iter_mut().zip(&eyes), &assets, time)
                .unwrap();
            drop(frame);
            scene.bloom.set_enabled(next_enabled);
            scene.bloom.set_strength(next_strength);

            let check_render = |i: usize, pixels: &[u8]| {
                assert_eq!(
                    diff(&reference[i].0, pixels),
                    0,
                    "frame {tick} view {i} color"
                );
                let depth = read_buffer(&device, &extracted_depth);
                assert_eq!(
                    diff(&reference[i].1, &depth),
                    0,
                    "frame {tick} view {i} depth"
                );
            };
            for i in [1, 0] {
                let view = batch.take_view(i).unwrap();
                if tick == 1 && i == 1 {
                    drop(view);
                    continue;
                }
                let output = view
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&extracted_depth))
                    .render_with_output()
                    .unwrap();
                assert_eq!(output.scene_frame, id);
                check_render(i, &batch.readback_output(output).unwrap().unwrap());
            }
            drop(batch);
            assert_eq!(views[0].submission_serial(), before[0] + 1);
            assert_eq!(
                views[1].submission_serial(),
                before[1] + u64::from(tick != 1)
            );
            let output = extracted
                .begin_snapshot_view(&mut owned_view, packet)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&extracted_depth))
                .render_with_output()
                .unwrap();
            assert_eq!(output.scene_frame, id);
            check_render(1, &extracted.readback_pixels().unwrap());
            previous_reference = Some(reference.swap_remove(0));
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn ordinary_views_keep_tone_and_gradient_until_the_next_publication() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.ssao.set_enabled(false);
        scene.bloom.set_enabled(false);
        scene
            .background
            .set_gradient_colors(Vec4::new(0.2, 0.6, 0.1, 1.0), Vec4::new(0.7, 0.1, 0.2, 1.0));
        let mut frame = scene.publish_frame();
        let eye = camera(0.0);
        let time = FrameTime::default();
        let mut first = ViewInstance::new();
        let mut second = ViewInstance::new();
        renderer
            .begin_view(&frame, &mut second, &eye, &assets, time)
            .unwrap()
            .render();
        let mut expected = renderer.readback_pixels().unwrap();
        let edits: [fn(&Scene); 2] = [
            |s| s.tone_mapping.uniforms.write().exposure = 0.2,
            |s| s.background.uniforms.write().color_top = Vec4::new(0.1, 0.2, 4.0, 1.0),
        ];
        for edit in edits {
            let pending = renderer
                .begin_view(&frame, &mut first, &eye, &assets, time)
                .unwrap();
            edit(frame.scene());
            pending.render();
            assert_eq!(
                diff(&renderer.readback_pixels().unwrap(), &expected),
                0,
                "pending view"
            );
            renderer
                .begin_view(&frame, &mut second, &eye, &assets, time)
                .unwrap()
                .render();
            assert_eq!(diff(&renderer.readback_pixels().unwrap(), &expected), 0);
            drop(frame);
            frame = scene.publish_frame();
            renderer
                .begin_view(&frame, &mut second, &eye, &assets, time)
                .unwrap()
                .render();
            let updated = renderer.readback_pixels().unwrap();
            assert!(
                diff(&expected, &updated) > 0,
                "next publication must show the edit"
            );
            expected = updated;
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn basic_forward_views_preserve_scene_color_with_bloom_enabled() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::BasicForward, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.ssao.set_enabled(false);
        scene.bloom.set_strength(0.4);
        scene.spawn_box(0.9, 1.0, 0.4, UnlitMaterial::new(Vec4::ONE), &assets);
        scene.environment.set_ambient_light(Vec3::splat(0.8));
        let id = assets
            .sss_registry
            .write()
            .add(&myth_resources::ssss::SssProfile::new(Vec3::ONE, 0.08))
            .unwrap();
        let marked = scene.spawn_box(
            0.6,
            0.8,
            0.4,
            PhysicalMaterial::new(Vec4::ONE).with_sss_id(id),
            &assets,
        );
        scene.edit_node(marked).set_position(-1.0, 0.0, 0.0);
        let eye = camera(0.0);
        let mut live = ViewInstance::new();
        let mut detached = ViewInstance::new();
        // BasicForward presents unjittered color even when the receiving view requests TAA.
        detached.camera_settings.aa_mode = Some(AntiAliasingMode::TAA(Default::default()));
        let mut baseline: Option<Vec<u8>> = None;
        for enabled in [false, true] {
            scene.bloom.set_enabled(enabled);
            let frame = scene.publish_frame();
            renderer
                .begin_view(&frame, &mut live, &eye, &assets, FrameTime::default())
                .unwrap()
                .render();
            let color = renderer.readback_pixels().unwrap();
            assert!(
                color.chunks_exact(4).any(|p| p != &color[..4]),
                "mesh is visible"
            );
            if let Some(reference) = &baseline {
                assert_eq!(diff(reference, &color), 0, "BasicForward skips Bloom");
            }
            renderer
                .extract_view(&frame, &mut detached, &eye, &assets, FrameTime::default())
                .unwrap()
                .render();
            assert_eq!(diff(&color, &renderer.readback_pixels().unwrap()), 0);
            baseline = Some(color);
        }

        // The packet is captured before its receiving render path is known.
        scene.ssao.set_enabled(true);
        scene.ssss.set_enabled(true);
        scene.ssgi.set_enabled(true);
        scene.ssr.set_enabled(true);
        let frame = scene.publish_frame();
        let mut extractor = OwnedViewExtractor::default();
        let packet = extractor
            .capture(&frame, &eye, &assets, FrameTime::default())
            .unwrap();
        renderer
            .begin_view(&frame, &mut live, &eye, &assets, FrameTime::default())
            .unwrap()
            .render_with_output()
            .unwrap();
        let ordinary = renderer.readback_pixels().unwrap();
        assert_eq!(diff(&ordinary, &baseline.unwrap()), 0);
        assert!(!graph_contains_pass(
            renderer.context.as_ref().unwrap(),
            "SSAO_Raw"
        ));
        renderer
            .extract_view(&frame, &mut detached, &eye, &assets, FrameTime::default())
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_eq!(diff(&ordinary, &renderer.readback_pixels().unwrap()), 0);
        assert!(!graph_contains_pass(
            renderer.context.as_ref().unwrap(),
            "SSR_Merge"
        ));
        renderer
            .begin_snapshot_view(&mut detached, packet)
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_eq!(diff(&ordinary, &renderer.readback_pixels().unwrap()), 0);
        let state = renderer.context.as_ref().unwrap();
        assert!(!graph_contains_pass(state, "SSAO_Raw"));
        assert!(!graph_contains_pass(state, "TAA_Resolve"));
        assert!(!graph_contains_pass(state, "SSSS_Blur_H"));
        assert!(!graph_contains_pass(state, "SSSS_Blur_V"));
        assert!(!graph_contains_pass(state, "SSGI_Raw"));
        assert!(!graph_contains_pass(state, "SSR_Merge"));
        assert!(
            !state
                .render_frame
                .extracted_scene
                .scene_variants
                .intersects(
                    crate::graph::extracted::SceneFeatures::USE_SSAO
                        | crate::graph::extracted::SceneFeatures::USE_SSS
                        | crate::graph::extracted::SceneFeatures::USE_SSGI
                        | crate::graph::extracted::SceneFeatures::USE_SSR
                )
        );
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn extracted_views_apply_their_own_msaa_in_submission_order() {
        let init = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut ordinary = init();
        let mut batched = init();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let assets = AssetServer::new();
        let object = scene.spawn_box(1.0, 1.0, 0.3, UnlitMaterial::new(Vec4::ONE), &assets);
        scene
            .edit_node(object)
            .set_rotation(glam::Quat::from_rotation_z(0.39));
        let cameras = [camera(0.0); 2];
        let mut reference = [ViewInstance::new(), ViewInstance::new()];
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        for pair in [&mut reference, &mut views] {
            pair[1].camera_settings.aa_mode = Some(AntiAliasingMode::MSAA(4));
        }
        let mut first = None;
        for (tick, order) in [[1, 0], [0, 1]].into_iter().enumerate() {
            let frame = scene.publish_frame();
            let time = FrameTime {
                frame_count: tick as u64,
                ..Default::default()
            };
            for i in order {
                ordinary
                    .begin_view(&frame, &mut reference[i], &cameras[i], &assets, time)
                    .unwrap()
                    .render();
            }
            let expected = ordinary.readback_pixels().unwrap();
            let mut batch = batched
                .extract_views(&frame, views.iter_mut().zip(&cameras), &assets, time)
                .unwrap();
            drop(frame);
            for i in order {
                batch.take_view(i).unwrap().render();
            }
            drop(batch);
            let actual = batched.readback_pixels().unwrap();
            assert_eq!(diff(&actual, &expected), 0);
            if let Some(previous) = first.replace(actual) {
                assert!(
                    diff(&previous, &expected) > 0,
                    "MSAA must change edge coverage"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn extracted_transparency_matches_live_default_and_custom_order() {
        use crate::{TransparentOrderCohort, TransparentOrderDraw, TransparentOrderEntry};

        let init = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut ordinary = init();
        let mut detached = init();
        let ordinary_depth = depth_buffer(&ordinary);
        let detached_depth = depth_buffer(&detached);
        let device = detached.device().unwrap().clone();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let assets = AssetServer::new();
        let wall = scene.spawn_box(3.0, 3.0, 0.05, UnlitMaterial::new(Vec4::ONE), &assets);
        scene.edit_node(wall).set_position(0.0, 0.0, -1.0);
        let spawn_blended = |scene: &mut Scene, color, x, z| {
            let material = UnlitMaterial::new(color);
            material.set_alpha_mode(AlphaMode::Blend);
            material.set_depth_write(false);
            let node = scene.spawn_box(1.4, 1.4, 0.05, material, &assets);
            scene.edit_node(node).set_position(x, 0.0, z);
            node
        };
        let near = spawn_blended(&mut scene, Vec4::new(1.0, 0.0, 0.0, 0.65), 0.0, 0.3);
        let far = spawn_blended(&mut scene, Vec4::new(0.0, 0.0, 1.0, 0.65), 0.0, -0.3);
        spawn_blended(&mut scene, Vec4::new(0.0, 1.0, 0.0, 0.65), 100.0, 0.0);
        let far_material = scene.mesh(far).unwrap().material;
        let camera = camera(0.0);
        let frame = scene.publish_frame();
        let frame_id = frame.id();
        let order = |scene_id, draws: &[TransparentOrderDraw]| {
            assert_eq!(draws.len(), 2);
            assert_eq!([draws[0].draw.node, draws[1].draw.node], [far, near]);
            assert!(draws.iter().all(|draw| draw.alpha_mode == AlphaMode::Blend));
            assert_eq!(draws[0].draw.material, far_material);
            TransparentOrderCohort::new(
                scene_id,
                [(&draws[1], -4.7), (&draws[0], -5.3)]
                    .map(|(draw, merge_depth)| TransparentOrderEntry {
                        draw: draw.draw,
                        merge_depth,
                    })
                    .to_vec(),
            )
            .unwrap()
        };
        let mut expected = Vec::new();
        for custom_order in [false, true] {
            let mut view = ViewInstance::new();
            let composer = ordinary
                .begin_view(&frame, &mut view, &camera, &assets, FrameTime::default())
                .unwrap();
            let composer = if custom_order {
                composer.with_transparent_order_provider(|view| {
                    order(view.frame.scene_id(), view.draws)
                })
            } else {
                composer
            };
            composer
                .add_custom_pass(HookStage::BeforePostProcess, read_depth(&ordinary_depth))
                .render();
            assert!(view.output().is_some());
            expected.push((
                ordinary.readback_pixels().unwrap(),
                read_buffer(ordinary.device().unwrap(), &ordinary_depth),
            ));
        }
        assert_ne!(
            expected[0].0, expected[1].0,
            "blending must expose the changed order"
        );
        assert_eq!(expected[0].1, expected[1].1);
        let mut shared_order_view = ViewInstance::new();
        ordinary.begin_view(&frame, &mut shared_order_view, &camera, &assets, FrameTime::default())
            .unwrap()
            .with_extracted_transparent_order_provider(|view| {
                assert_eq!(view.frame, frame_id);
                assert_eq!(view.world_transform(0).unwrap().translation.z, -0.3);
                assert_eq!(view.is_companion(0), Some(false));
                order(view.frame.scene_id(), view.draws)
            })
            .render();
        assert_eq!(ordinary.readback_pixels().unwrap(), expected[1].0);
        let census = ordinary.latest_rdg_diagnostics().unwrap().mesh_cohorts();
        assert_eq!(census.transparent_items, 2);
        assert_eq!(census.rigid_opaque_items, 1);
        assert!(
            expected[0]
                .1
                .chunks_exact(4)
                .any(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.0)
        );

        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let mut batch = detached
            .extract_views(
                &frame,
                views.iter_mut().zip([&camera, &camera]),
                &assets,
                FrameTime::default(),
            )
            .unwrap();
        drop(frame);
        assets
            .materials
            .get(far_material)
            .unwrap()
            .as_unlit()
            .unwrap()
            .set_alpha_mode(AlphaMode::Opaque);

        let mut ordered = false;
        for (index, (color, depth)) in expected.iter().enumerate() {
            let view = batch.take_view(index).unwrap();
            let view = if index == 1 {
                view.with_transparent_order_provider(|view| {
                    ordered = true;
                    assert_eq!(view.frame, frame_id);
                    order(view.frame.scene_id(), view.draws)
                })
            } else {
                view
            };
            let output = view
                .add_custom_pass(HookStage::BeforePostProcess, read_depth(&detached_depth))
                .render_with_output()
                .unwrap();
            assert_eq!(&batch.readback_output(output).unwrap().unwrap(), color);
            assert_eq!(&read_buffer(&device, &detached_depth), depth);
        }
        assert!(ordered);
        drop(batch);
        assert_eq!(detached.latest_rdg_diagnostics().unwrap().mesh_cohorts(), census);
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn published_transmission_uses_the_captured_material_and_receiving_view_color() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let assets = AssetServer::new();
        let object = scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(Vec4::ONE), &assets);
        let material = scene.mesh(object).unwrap().material;
        let eye = camera(0.0);
        let mut view = ViewInstance::new();
        let frame = scene.publish_frame();
        renderer
            .extract_view(&frame, &mut view, &eye, &assets, FrameTime::default())
            .unwrap()
            .render();
        let previous = view.output().unwrap();
        assert_eq!(previous.submission_serial, 1);
        let opaque = renderer.readback_pixels().unwrap();
        drop(frame);

        assets
            .materials
            .update(
                material,
                PhysicalMaterial::new(Vec4::ONE).with_transmission(0.5, 0.25, 2.0, Vec3::ONE),
            )
            .unwrap();
        let frame = scene.publish_frame();
        let time = FrameTime {
            frame_count: 1,
            ..Default::default()
        };
        drop(renderer.extract_view(&frame, &mut view, &eye, &assets, time).unwrap());
        assert_eq!(
            view.output().unwrap().submission_serial,
            previous.submission_serial
        );
        renderer
            .begin_view(&frame, &mut view, &eye, &assets, time)
            .unwrap()
            .render();
        let recovered = view.output().unwrap();
        let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
        assert!(diagnostics.queue_submitted());
        assert_eq!(diagnostics.mesh_submissions().cpu_instances, 1);
        assert_eq!(recovered.submission_serial, previous.submission_serial + 1);
        assert_eq!(recovered.scene_frame, frame.id());
        let glass = renderer.readback_pixels().unwrap();
        assert_ne!(glass, opaque);
        let mut producer = OwnedViewExtractor::default();
        let packet = producer.capture(&frame, &eye, &assets, time).unwrap();
        let pending = renderer.extract_view(&frame, &mut view, &eye, &assets, time).unwrap();
        drop(frame);
        assets.materials.update(material, UnlitMaterial::new(Vec4::ONE)).unwrap();
        pending.render_with_output().unwrap();
        assert_eq!(diff(&glass, &renderer.readback_pixels().unwrap()), 0);
        renderer.begin_snapshot_view(&mut view, packet).unwrap().render_with_output().unwrap();
        assert_eq!(diff(&glass, &renderer.readback_pixels().unwrap()), 0);
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn shared_pbr_keeps_the_extracted_generation_after_world_edits() {
        let make_renderer =
            || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut reference_renderer = make_renderer();
        let mut delayed = [make_renderer(), make_renderer()];
        let adapter = reference_renderer
            .wgpu_ctx()
            .unwrap()
            .adapter_info()
            .unwrap();
        assert_eq!(adapter.backend, wgpu::Backend::Vulkan);
        eprintln!("PBR_PUBLICATION_ADAPTER {:?}", adapter.name);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        scene.environment.set_ambient_light(Vec3::splat(0.8));
        let parent = scene.add_node(Node::new());
        let mut pair = Pair::spawn(
            &mut scene,
            &assets,
            parent,
            Geometry::new_box(1.0, 0.88, 0.35),
            [[245, 72, 41, 255], [240, 176, 55, 255]],
        );
        let eyes = [camera(0.0), camera(0.48)];
        let mut ref_views = [ViewInstance::new(), ViewInstance::new()];
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let mut prior: Option<Observation> = None;
        for frame in 0..=4 {
            let time = FrameTime {
                frame_count: frame,
                ..Default::default()
            };
            let nodes = pair.nodes;
            let source = scene.publish_frame();
            let frame_id = source.id();
            let mut reference = Vec::new();
            for (i, view) in ref_views.iter_mut().enumerate() {
                let depth = depth_buffer(&reference_renderer);
                reference_renderer
                    .begin_view(&source, view, &eyes[i], &assets, time)
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                    .render();
                reference.push(observe(&mut reference_renderer, &depth, nodes));
            }
            assert!(diff(&reference[0].color, &reference[1].color) > 0);
            assert!(diff(&reference[0].depth, &reference[1].depth) > 0);

            if frame == 3 {
                let serial = views[0].submission_serial();
                drop(
                    delayed[0]
                        .extract_view(&source, &mut views[0], &eyes[0], &assets, time)
                        .unwrap(),
                );
                assert_eq!(
                    views[0].submission_serial(),
                    serial,
                    "abandoning an extraction must keep prior view history"
                );
                assert!(
                    !delayed[0]
                        .latest_rdg_diagnostics()
                        .unwrap()
                        .queue_submitted()
                );
            }
            let depth_buffers = delayed.each_ref().map(depth_buffer);
            let pending: Vec<_> = delayed
                .iter_mut()
                .zip(&mut views)
                .zip(&eyes)
                .map(|((r, v), eye)| r.extract_view(&source, v, eye, &assets, time).unwrap())
                .collect();
            drop(source);
            advance(&mut scene, &assets, parent, &mut pair, frame);

            for (view, depth) in pending.into_iter().zip(&depth_buffers) {
                view.add_custom_pass(HookStage::BeforeTransparent, read_depth(depth))
                    .render();
            }
            for i in 0..2 {
                let expected = &reference[i];
                let actual = observe(&mut delayed[i], &depth_buffers[i], nodes);
                if let Some(dir) = std::env::var_os("MYTH_PUBLICATION_TEST_ARTIFACTS") {
                    let dir = std::path::PathBuf::from(dir);
                    for (name, data) in [("reference", expected), ("extracted", &actual)] {
                        let prefix = format!("{frame}-{i}-{name}");
                        std::fs::write(dir.join(format!("{prefix}.rgba")), &data.color).unwrap();
                        std::fs::write(dir.join(format!("{prefix}.depth32")), &data.depth).unwrap();
                    }
                }
                assert_eq!(views[i].output().unwrap().scene_frame, frame_id);
                assert_eq!(views[i].submission_serial(), frame + 1);
                assert_eq!(
                    diff(&expected.color, &actual.color),
                    0,
                    "color at {frame}/{i}"
                );
                assert_eq!(
                    diff(&expected.depth, &actual.depth),
                    0,
                    "depth at {frame}/{i}"
                );
                assert_eq!(
                    (actual.draws, actual.instances),
                    (expected.draws, expected.instances)
                );
                assert_eq!(
                    actual.matrices, expected.matrices,
                    "submitted transforms at {frame}/{i}"
                );
                if frame == 1 {
                    assert_eq!(
                        actual.rebuilt, 0,
                        "color-only change rebuilt the two rigid items"
                    );
                    assert_eq!(actual.reused, 2);
                }
                eprintln!(
                    "PBR_PUBLICATION frame={frame} view={i} draws={} instances={} rebuilt={} reused={}",
                    actual.draws, actual.instances, actual.rebuilt, actual.reused
                );
            }
            let current = reference.swap_remove(0);
            if let Some(last) = prior {
                let color = diff(&last.color, &current.color);
                let depth = diff(&last.depth, &current.depth);
                assert!(color > 0, "source change at {frame} must be visible in PBR");
                assert_eq!(
                    depth == 0,
                    frame <= 2,
                    "only the two appearance-only edits preserve depth"
                );
                if frame == 3 {
                    assert_eq!(current.matrices[0].1, last.matrices[0].0);
                    assert_ne!(current.matrices[0].0, current.matrices[0].1);
                }
                eprintln!("PBR_PUBLICATION_CHANGE frame={frame} color={color} depth={depth}");
            }
            prior = Some(current);
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn retained_packets_replay_stable_sparse_and_replaced_rows_on_independent_renderers() {
        let make_renderer =
            || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut reference = make_renderer();
        let mut hot = make_renderer();
        let mut cold = make_renderer();
        let (reference_depth, hot_depth, cold_depth) = (
            depth_buffer(&reference),
            depth_buffer(&hot),
            depth_buffer(&cold),
        );
        let mut reference_view = ViewInstance::new();
        let mut hot_view = ViewInstance::new();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.ssao.set_enabled(false);
        scene.bloom.set_enabled(false);
        let geometry = assets.geometries.add(Geometry::new_box(0.65, 0.75, 0.3));
        let material = assets
            .materials
            .add(UnlitMaterial::new(Vec4::new(0.9, 0.2, 0.1, 1.0)));
        let nodes = [-0.8, 0.8].map(|x| {
            let node = scene.add_mesh(Mesh::new(geometry, material));
            scene.edit_node(node).set_position(x, 0., 0.);
            node
        });
        let mut extractor = OwnedViewExtractor::default();
        extractor.enable_scene_stream();
        let eye = camera(0.);
        let mut publish = |scene: &mut Scene, nodes, tick, submit_reference| {
            let frame = scene.publish_frame();
            let time = FrameTime {
                frame_count: tick,
                ..Default::default()
            };
            let packet = extractor.capture(&frame, &eye, &assets, time).unwrap();
            let expected = if submit_reference {
                reference
                    .begin_view(&frame, &mut reference_view, &eye, &assets, time)
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&reference_depth))
                    .render_with_output()
                    .unwrap();
                Some(observe(&mut reference, &reference_depth, nodes))
            } else {
                None
            };
            (packet, expected)
        };
        let replay = |renderer: &mut Renderer, view: &mut ViewInstance, depth, packet, nodes| {
            renderer
                .begin_snapshot_view(view, packet)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(depth))
                .render_with_output()
                .unwrap();
            observe(renderer, depth, nodes)
        };
        let same_image = |expected: &Observation, actual: &Observation| {
            assert_eq!(diff(&expected.color, &actual.color), 0);
            assert_eq!(diff(&expected.depth, &actual.depth), 0);
        };

        let (first, reference_first) = publish(&mut scene, nodes, 0, true);
        same_image(
            &reference_first.unwrap(),
            &replay(&mut hot, &mut hot_view, &hot_depth, first, nodes),
        );
        let (stable, reference_stable) = publish(&mut scene, nodes, 1, true);
        scene.edit_node(nodes[0]).set_position(-0.25, 0.1, 0.35);
        let (sparse, reference_sparse) = publish(&mut scene, nodes, 2, true);
        let (cold_sparse, _) = publish(&mut scene, nodes, 3, false);
        scene.edit_node(nodes[0]).set_position(0.4, 0.5, 0.);
        let (abandoned, _) = publish(&mut scene, nodes, 4, false);
        scene.edit_node(nodes[0]).set_position(-1.3, 0., 0.);
        drop(publish(&mut scene, nodes, 5, false));
        scene.remove_node(nodes[1]);
        let replacement = scene.add_mesh(Mesh::new(geometry, material));
        assert_ne!(nodes[1], replacement);
        scene.edit_node(replacement).set_position(0.35, -0.7, 0.);
        let latest_nodes = [nodes[0], replacement];
        let (replaced, reference_replaced) = publish(&mut scene, latest_nodes, 6, true);
        for node in latest_nodes {
            scene.remove_node(node);
        }
        assets.geometries.remove(geometry);
        assets.materials.remove(material);

        let stable = replay(&mut hot, &mut hot_view, &hot_depth, stable, nodes);
        let sparse = replay(&mut hot, &mut hot_view, &hot_depth, sparse, nodes);
        same_image(&reference_stable.unwrap(), &stable);
        same_image(&reference_sparse.unwrap(), &sparse);
        assert!(diff(&stable.color, &sparse.color) > 0 && diff(&stable.depth, &sparse.depth) > 0);
        assert_eq!(sparse.matrices[0].1, stable.matrices[0].0);
        let recovered = replay(
            &mut cold,
            &mut ViewInstance::new(),
            &cold_depth,
            cold_sparse,
            nodes,
        );
        same_image(&sparse, &recovered);
        assert_eq!(recovered.matrices[0].0, recovered.matrices[0].1);
        let serial = hot_view.submission_serial();
        drop(hot.begin_snapshot_view(&mut hot_view, abandoned).unwrap());
        assert_eq!(hot_view.submission_serial(), serial);
        let replaced = replay(&mut hot, &mut hot_view, &hot_depth, replaced, latest_nodes);
        same_image(&reference_replaced.unwrap(), &replaced);
        assert!(
            diff(&sparse.color, &replaced.color) > 0 && diff(&sparse.depth, &replaced.depth) > 0
        );
        assert_eq!(replaced.matrices[0].1, sparse.matrices[0].0);
        assert_eq!(replaced.matrices[1].0, replaced.matrices[1].1);
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn owned_snapshot_crosses_threads_with_frozen_assets_and_submission_history() {
        use crate::native_pipeline::NativeRenderWorker;
        use myth_resources::material::{
            Material, MaterialPublicationGate, MaterialSettings, MaterialTrait,
            RenderableMaterialTrait, SharedStorageMaterialSources,
        };
        use myth_resources::shader_defines::ShaderDefines;
        use myth_resources::{BufferRef, ResourceBuilder, SharedBuffer, WgslStructName};
        use std::any::Any;
        use std::sync::{Arc, OnceLock};

        #[derive(Debug)]
        struct SharedColor {
            unlit: UnlitMaterial,
            color: Arc<SharedBuffer>,
        }

        impl MaterialTrait for SharedColor {
            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        impl RenderableMaterialTrait for SharedColor {
            fn supports_extracted_rendering(&self) -> bool {
                true
            }

            fn shader_name(&self) -> &'static str {
                "test/owned_view_color"
            }

            fn shader_template(&self) -> Option<&'static str> {
                static SOURCE: OnceLock<String> = OnceLock::new();
                Some(SOURCE.get_or_init(|| {
                    include_str!("../pipeline/shaders/entry/main/unlit.wgsl").replace(
                        "return pack_fragment_output(diffuse_color);",
                        "return pack_fragment_output(diffuse_color * st_color[0]);",
                    )
                }))
            }

            fn publication_gate(&self) -> &MaterialPublicationGate {
                self.unlit.publication_gate()
            }

            fn version(&self) -> u64 {
                self.unlit.version()
            }

            fn shader_defines(&self) -> ShaderDefines {
                self.unlit.shader_defines()
            }

            fn settings(&self) -> MaterialSettings {
                self.unlit.settings()
            }

            fn visit_textures(&self, visit: &mut dyn FnMut(&TextureSource)) {
                self.unlit.visit_textures(visit);
            }

            fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
                self.unlit.define_bindings(builder);
                builder.add_shared_storage_buffer(
                    "color",
                    &self.color.snapshot(),
                    true,
                    wgpu::ShaderStages::FRAGMENT,
                    Some(WgslStructName::Name("vec4<f32>".into())),
                );
            }

            fn uniform_buffer(&self) -> BufferRef {
                self.unlit.uniform_buffer()
            }

            fn with_uniform_bytes(&self, visit: &mut dyn FnMut(&[u8])) {
                self.unlit.with_uniform_bytes(visit);
            }

            fn shared_storage_sources(&self) -> Option<SharedStorageMaterialSources<'_>> {
                Some(SharedStorageMaterialSources::new(
                    self.unlit.canonical_binding_stamp()?,
                    [self.color.as_ref()],
                ))
            }
        }

        enum Request {
            Render(OwnedViewSnapshot),
            Abandon(OwnedViewSnapshot),
        }

        let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut ordinary = make();
        let ordinary_adapter = ordinary.wgpu_ctx().unwrap().adapter_info().unwrap();
        assert_eq!(ordinary_adapter.backend, wgpu::Backend::Vulkan);
        let adapter = ordinary_adapter.clone();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let parent = scene.add_node(Node::new());
        let pair = Pair::spawn(
            &mut scene,
            &assets,
            parent,
            Geometry::new_box(0.9, 0.9, 0.3),
            [[245, 72, 41, 255], [240, 176, 55, 255]],
        );
        let color = Arc::new(SharedBuffer::new(
            Arc::new(vec![[0.9f32, 0.7, 0.8, 1.0]]),
            Some("owned view color"),
        ));
        let base = UnlitMaterial::new(Vec4::ONE);
        base.set_map(Some(pair.texture));
        assets.materials.insert_ready(
            pair.material,
            Material::new_custom(SharedColor {
                unlit: base,
                color: Arc::clone(&color),
            }),
        );
        let nodes = pair.nodes;
        let worker = NativeRenderWorker::spawn(
            move || {
                let renderer = make();
                assert_eq!(
                    *renderer.wgpu_ctx().unwrap().adapter_info().unwrap(),
                    adapter
                );
                let depth = depth_buffer(&renderer);
                Ok((renderer, ViewInstance::new(), depth))
            },
            move |(renderer, view, depth), request| match request {
                Request::Render(snapshot) => {
                    let output = renderer
                        .begin_snapshot_view(view, snapshot)?
                        .add_custom_pass(HookStage::BeforeTransparent, read_depth(depth))
                        .render_with_output()
                        .expect("snapshot did not submit");
                    Ok(Some((output, observe(renderer, depth, nodes))))
                }
                Request::Abandon(snapshot) => {
                    drop(renderer.begin_snapshot_view(view, snapshot)?);
                    Ok(None)
                }
            },
        )
        .unwrap();
        let mut ordinary_view = ViewInstance::new();
        let ordinary_depth = depth_buffer(&ordinary);
        let eye = camera(0.0);
        let mut extractor = OwnedViewExtractor::default();
        extractor.profile_capture(true);
        let mut stale = None;
        let mut prior = None;
        let mut expected_serial = 0;
        for tick in 0..=5 {
            let time = FrameTime {
                frame_count: tick,
                ..FrameTime::default()
            };
            let source = scene.publish_frame();
            let id = source.id();
            let world = extractor.extract_world(&source, &assets, time).unwrap();
            if tick == 5 {
                let profile = extractor.last_capture_profile().unwrap();
                assert!(profile.examined_material_recipes > 0);
                assert_eq!(profile.rebuilt_material_recipes, 0);
            }
            let packet = world.view(&eye);
            if tick == 1 {
                stale = Some(world.view(&eye));
            }
            #[cfg(feature = "terrain")]
            if tick == 2 {
                use crate::graph::asset_frame::RenderAssetSource;
                let empty_view = || {
                    ExtractedAssets::capture(&assets, &[], &[], None, &mut Default::default())
                        .unwrap()
                };
                let pages = packet.inputs.assets();
                let joined = empty_view().include_ready([pages].into_iter()).unwrap();
                let (_, storage) = RenderAssetSource::Extracted(&joined)
                    .recipe(pair.material)
                    .unwrap();
                assert!(storage[0].same_snapshot(&color.snapshot()));
                let older = stale.as_ref().unwrap().inputs.assets();
                assert!(!older.ready_materials_current(None));
                assert!(pages.ready_materials_current(None));
                let error = empty_view()
                    .include_ready([older, pages].into_iter())
                    .err()
                    .unwrap();
                assert!(error.contains("conflicting shared storage generations"));
            }
            if tick == 3 {
                assert!(
                    worker
                        .submit(Request::Abandon(packet))
                        .unwrap()
                        .wait()
                        .unwrap()
                        .is_none()
                );
                drop(source);
                scene.edit_node(parent).set_position(0.52, -0.24, 0.35);
                continue;
            }
            ordinary
                .begin_view(&source, &mut ordinary_view, &eye, &assets, time)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&ordinary_depth))
                .render();
            let expected = observe(&mut ordinary, &ordinary_depth, nodes);
            drop(source);
            match tick {
                0 => {
                    assets
                        .images
                        .update_dynamic_data(
                            pair.image,
                            &pixels([[27, 213, 240, 255], [37, 254, 167, 255]]),
                        )
                        .unwrap();
                }
                1 => color.publish(Arc::new(vec![[1.0f32, 0.25, 0.5, 1.0]; 32])),
                2 => {
                    scene.edit_node(parent).set_position(-0.31, 0.12, 0.2);
                }
                // Only the primary color changes. The pending packet must keep its
                // bytes while the next one shares its texture and storage layout.
                4 => assets
                    .materials
                    .get(pair.material)
                    .unwrap()
                    .as_custom::<SharedColor>()
                    .unwrap()
                    .unlit
                    .set_color(Vec4::new(0.25, 0.5, 0.33, 1.0)),
                5 => pair.remove(&mut scene, &assets),
                _ => unreachable!(),
            }
            let (output, actual) = worker
                .submit(Request::Render(packet))
                .unwrap()
                .wait()
                .unwrap()
                .unwrap();
            expected_serial += 1;
            assert_eq!(output.scene_frame, id);
            assert_eq!(output.submission_serial, expected_serial);
            assert_eq!(
                actual.color, expected.color,
                "color mismatch at tick {tick}"
            );
            assert_eq!(
                actual.depth, expected.depth,
                "depth mismatch at tick {tick}"
            );
            assert_eq!(
                actual.matrices, expected.matrices,
                "pose history mismatch at tick {tick}"
            );

            if let Some(previous_color) = prior.replace(actual.color) {
                assert!(
                    diff(&previous_color, &expected.color) > 0,
                    "no visible change at tick {tick}"
                );
            }
        }
        let error = worker
            .submit(Request::Render(stale.unwrap()))
            .unwrap()
            .wait()
            .err()
            .unwrap();
        assert!(error.to_string().contains("older than the last submission"));
    }
}
