mod morph_publication {
    use super::render_publication::{camera, depth_buffer, diff, read_buffer, read_depth};
    use super::*;

    fn fixture(assets: &AssetServer) -> (Scene, NodeHandle) {
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let node = spawn_test_morph_box_with_deltas(
            &mut scene,
            assets,
            &[Vec3::new(1.25, 0.0, 0.35), Vec3::new(0.0, 1.25, -0.35)],
        );
        scene.meshes.get_mut(node).unwrap().material =
            assets.materials.add(UnlitMaterial::new(Vec4::ONE));
        (scene, node)
    }

    fn observe(renderer: &mut Renderer, depth: &wgpu::Buffer) -> (Vec<u8>, Vec<u8>) {
        (
            renderer.readback_pixels().unwrap(),
            read_buffer(renderer.device().unwrap(), depth),
        )
    }

    fn assert_pose(renderer: &Renderer, node: NodeHandle, expected: [[f32; 2]; 2]) {
        let state = renderer.context.as_ref().unwrap();
        let buffer = state.render_frame.view_poses.morph_buffer(node).unwrap();
        let uploaded = state
            .resource_manager
            .get_gpu_buffer_by_cpu_id(buffer.id())
            .unwrap();
        assert_eq!(uploaded.last_uploaded_version, buffer.version());
        let pose = buffer.read();
        let mut values = [[0.0; 2]; 2];
        for i in 0..pose.count as usize {
            values[0][pose.indices[i / 4][i % 4] as usize] = pose.weights[i / 4][i % 4];
        }
        let previous_indices = if pose.flags
            & myth_resources::uniforms::MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH
            != 0
        {
            &pose.indices
        } else {
            &pose.prev_indices
        };
        for i in 0..pose.prev_count as usize {
            values[1][previous_indices[i / 4][i % 4] as usize] = pose.prev_weights[i / 4][i % 4];
        }
        assert_eq!(values, expected, "weights packed for the submitted draw");
    }

    #[derive(Clone, Copy)]
    enum BaseStream {
        Vertex,
        StorageVertex,
        StorageIndex,
    }

    fn base_geometry(stream: BaseStream, next: bool) -> Geometry {
        // The two triangles occupy opposite sides of the screen. Only the selected
        // base stream differs between generations; target bytes and weights are identical.
        let dx = if next && !matches!(stream, BaseStream::StorageIndex) {
            1.4
        } else {
            0.0
        };
        let positions: [[f32; 3]; 6] = [
            [-1.2 + dx, -0.55, 0.0],
            [-0.2 + dx, -0.55, 0.0],
            [-0.7 + dx, 0.55, 0.0],
            [0.2 + dx, -0.55, 0.0],
            [1.2 + dx, -0.55, 0.0],
            [0.7 + dx, 0.55, 0.0],
        ];
        let mut geometry = Geometry::new();
        let mut position = Attribute::new_planar(&positions, VertexFormat::Float32x3);
        if matches!(stream, BaseStream::StorageVertex) {
            position.buffer.usage |= wgpu::BufferUsages::STORAGE;
        }
        geometry.set_attribute("position", position);
        geometry.set_attribute(
            "normal",
            Attribute::new_planar(&[Vec3::Z; 6], VertexFormat::Float32x3),
        );
        let indices = if next && matches!(stream, BaseStream::StorageIndex) {
            [3, 4, 5]
        } else {
            [0, 1, 2]
        };
        geometry.set_indices_u32(&indices);
        if matches!(stream, BaseStream::StorageIndex) {
            geometry
                .index_attribute_mut()
                .as_mut()
                .unwrap()
                .buffer
                .usage |= wgpu::BufferUsages::STORAGE;
        }
        geometry.add_morph_attribute(
            "position",
            Attribute::new_planar(&[Vec3::new(0.0, 0.25, 0.1); 6], VertexFormat::Float32x3),
        );
        geometry.build_morph_storage_buffers();
        geometry
    }

    fn assert_base_stream_survives_replay(stream: BaseStream) {
        let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let a = base_geometry(stream, false);
        let old_buffer = match stream {
            BaseStream::Vertex | BaseStream::StorageVertex => {
                &a.get_attribute("position").unwrap().buffer
            }
            BaseStream::StorageIndex => &a.index_attribute().unwrap().buffer,
        }
        .clone();
        let mut b = base_geometry(stream, true);
        let new_buffer = match stream {
            BaseStream::Vertex | BaseStream::StorageVertex => {
                &mut b.get_attribute_mut("position").unwrap().buffer
            }
            BaseStream::StorageIndex => &mut b.index_attribute_mut().as_mut().unwrap().buffer,
        };
        new_buffer.id = old_buffer.id;
        new_buffer.version = old_buffer.version.checked_add(1).unwrap();
        let node = scene.spawn(a, UnlitMaterial::new(Vec4::ONE), &assets);
        let mesh = scene.meshes.get_mut(node).unwrap();
        mesh.init_morph_targets(1, 6);
        let handle = mesh.geometry;
        scene.set_morph_weights(node, vec![0.5]);
        let eye = camera(0.0);
        let time = FrameTime::default();
        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();
        let mut capture = |scene: &mut Scene| {
            let frame = scene.publish_frame();
            let packet = producer.capture(&frame, &eye, &assets, time).unwrap();
            let mut cold = make();
            let depth = depth_buffer(&cold);
            cold.begin_view(&frame, &mut ViewInstance::new(), &eye, &assets, time)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render();
            (packet, observe(&mut cold, &depth))
        };
        let (old, reference_a) = capture(&mut scene);
        assets.geometries.insert_ready(handle, b);
        let (new, reference_b) = capture(&mut scene);
        assert!(
            diff(&reference_a.0, &reference_b.0) > 0 && diff(&reference_a.1, &reference_b.1) > 0,
            "both generations must have distinct silhouettes on a cold renderer"
        );
        scene.remove_node(node);
        assets.geometries.remove(handle);
        let mut renderer = make();
        let depth = depth_buffer(&renderer);
        for (generation, packet, reference) in [("B", new, reference_b), ("A", old, reference_a)] {
            renderer
                .begin_snapshot_view(&mut ViewInstance::new(), packet)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            let sample = observe(&mut renderer, &depth);
            assert_eq!(
                diff(&sample.0, &reference.0),
                0,
                "base stream {generation} color"
            );
            assert_eq!(
                diff(&sample.1, &reference.1),
                0,
                "base stream {generation} depth"
            );
            assert_pose(&renderer, node, [[0.5, 0.0]; 2]);
        }
    }

    #[test]
    #[ignore = "requires a native headless GPU"]
    fn morph_base_stream_default_vertex_survives_reverse_replay() {
        assert_base_stream_survives_replay(BaseStream::Vertex);
    }

    #[test]
    #[ignore = "requires a native headless GPU"]
    fn morph_base_stream_storage_vertex_survives_reverse_replay() {
        assert_base_stream_survives_replay(BaseStream::StorageVertex);
    }

    #[test]
    #[ignore = "requires a native headless GPU"]
    fn morph_base_stream_storage_index_survives_reverse_replay() {
        assert_base_stream_survives_replay(BaseStream::StorageIndex);
    }

    #[test]
    #[ignore = "requires a native headless GPU"]
    fn morph_base_stream_two_visible_generations_in_one_submission() {
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let assets = AssetServer::new();
        let left = base_geometry(BaseStream::StorageVertex, false);
        let public = left.get_attribute("position").unwrap().buffer.clone();
        let nodes = [
            (left, Vec4::new(1.0, 0.1, 0.1, 1.0)),
            (
                base_geometry(BaseStream::StorageVertex, true),
                Vec4::new(0.1, 0.1, 1.0, 1.0),
            ),
        ]
        .map(|(geometry, color)| {
            let node = scene.spawn(geometry, UnlitMaterial::new(color), &assets);
            scene.meshes.get_mut(node).unwrap().init_morph_targets(1, 6);
            scene.set_morph_weights(node, vec![0.5]);
            node
        });
        let eye = camera(0.0);
        let time = FrameTime::default();
        let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut independent = make();
        let depth = depth_buffer(&independent);
        independent
            .begin_view(
                &scene.publish_frame(),
                &mut ViewInstance::new(),
                &eye,
                &assets,
                time,
            )
            .unwrap()
            .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
            .render();
        let reference = observe(&mut independent, &depth);
        // Both triangles are visible in the reference made with unrelated buffer identities.
        assert!(
            reference
                .0
                .chunks_exact(4)
                .any(|p| p[0] > p[2].saturating_add(32))
        );
        assert!(
            reference
                .0
                .chunks_exact(4)
                .any(|p| p[2] > p[0].saturating_add(32))
        );
        let mut right = base_geometry(BaseStream::StorageVertex, true);
        let alias = &mut right.get_attribute_mut("position").unwrap().buffer;
        alias.id = public.id;
        alias.version = public.version.checked_add(1).unwrap();
        assets
            .geometries
            .insert_ready(scene.meshes[nodes[1]].geometry, right);
        let packet = OwnedViewExtractor::default()
            .capture(&scene.publish_frame(), &eye, &assets, time)
            .unwrap();
        for node in nodes {
            assets.geometries.remove(scene.meshes[node].geometry);
            scene.remove_node(node);
        }
        let mut renderer = make();
        let depth = depth_buffer(&renderer);
        renderer
            .begin_snapshot_view(&mut ViewInstance::new(), packet)
            .unwrap()
            .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
            .render_with_output()
            .unwrap();
        let actual = observe(&mut renderer, &depth);
        assert_eq!(
            diff(&actual.0, &reference.0),
            0,
            "two colored triangles must retain their own positions"
        );
        assert_eq!(diff(&actual.1, &reference.1), 0, "two depth silhouettes");
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn batched_morphs_freeze_weights_and_track_each_views_last_draw() {
        let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut ordinary = make();
        let mut extracted = make();
        let taps = [&ordinary, &extracted].map(depth_buffer);
        let assets = AssetServer::new();
        let (mut scene, node) = fixture(&assets);
        let eyes = [camera(0.0), camera(0.45)];
        let mut live = [ViewInstance::new(), ViewInstance::new()];
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let mut serials = [0; 2];
        let mut previous = [None; 2];
        let mut previous_pixels: [Option<(Vec<u8>, Vec<u8>)>; 2] = [None, None];
        let weights = [
            [0.4, 0.0],
            [0.0, 0.8],
            [0.0, 0.0],
            [0.85, 0.15],
            [0.15, 0.65],
        ];
        let submits = [
            [true, true],
            [true, false],
            [true, true],
            [false, true],
            [true, true],
        ];
        for (tick, (current, submit)) in weights.into_iter().zip(submits).enumerate() {
            scene.set_morph_weights(node, current.to_vec());
            let frame = scene.publish_frame();
            let id = frame.id();
            let time = FrameTime {
                frame_count: tick as u64,
                ..Default::default()
            };
            let mut expected = [None, None];
            for i in 0..2 {
                if submit[i] {
                    ordinary
                        .begin_view(&frame, &mut live[i], &eyes[i], &assets, time)
                        .unwrap()
                        .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[0]))
                        .render();
                    assert_pose(&ordinary, node, [current, previous[i].unwrap_or(current)]);
                    let sample = observe(&mut ordinary, &taps[0]);
                    if let Some((color, depth)) = previous_pixels[i].as_ref() {
                        assert!(
                            diff(&sample.0, color) > 0 && diff(&sample.1, depth) > 0,
                            "morph edit must reach the color and depth of view {i} at {tick}"
                        );
                    }
                    expected[i] = Some(sample);
                }
            }
            let mut batch = extracted
                .extract_views(&frame, views.iter_mut().zip(&eyes), &assets, time)
                .unwrap();
            drop(frame);
            // Advance both the author weights and the mesh's sampled pose before consumption.
            scene.set_morph_weights(node, vec![0.95, 0.95]);
            scene.sync_morph_weights();
            for i in [1, 0] {
                let view = batch.take_view(i).unwrap();
                let Some(sample) = expected[i].take() else {
                    drop(view);
                    continue;
                };
                let receipt = view
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[1]))
                    .render_with_output()
                    .unwrap();
                serials[i] += 1;
                assert_eq!(receipt.scene_frame, id);
                assert_eq!(receipt.submission_serial, serials[i]);
                assert_pose(
                    batch.renderer,
                    node,
                    [current, previous[i].unwrap_or(current)],
                );
                let actual = observe(batch.renderer, &taps[1]);
                assert_eq!(diff(&actual.0, &sample.0), 0, "view {i} color at {tick}");
                assert_eq!(diff(&actual.1, &sample.1), 0, "view {i} depth at {tick}");
                previous_pixels[i] = Some(sample);
                previous[i] = Some(current);
            }
            drop(batch);
            assert_eq!(
                views.each_ref().map(|view| view.submission_serial()),
                serials
            );
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn ordinary_transparent_companions_use_the_extracted_material_and_texture_generations() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let blend = |color| {
            let mat = UnlitMaterial::new(color);
            mat.set_alpha_mode(AlphaMode::Blend);
            mat.set_depth_write(false);
            mat
        };
        let source = scene.spawn_box(0.8, 0.8, 0.3, blend(Vec4::ZERO), &assets);
        let stable = scene.spawn_box(0.5, 0.5, 0.3, UnlitMaterial::new(Vec4::ONE), &assets);
        scene.edit_node(stable).set_position(-0.9, 0.0, 0.0);
        let red = Vec4::new(0.95, 0.02, 0.01, 0.9);
        let green = Vec4::new(0.03, 0.9, 0.1, 0.9);
        let image = |color: [u8; 4]| {
            myth_resources::Image::new(
                1,
                1,
                1,
                myth_resources::ImageDimension::D2,
                myth_resources::PixelFormat::Rgba8Unorm,
                Some(color.to_vec()),
            )
        };
        let texels = assets.images.add(image([255, 0, 0, 255]));
        let blue = assets.images.add(image([0, 0, 255, 255]));
        let texture = assets
            .textures
            .add(myth_resources::Texture::new_2d(None, texels));
        let alias = assets
            .textures
            .add(myth_resources::Texture::new_2d(None, blue));
        let alias_material = || {
            let material = blend(Vec4::ONE);
            material.set_map(Some(alias));
            material
        };
        let other_handle = assets.materials.add(alias_material());
        let handle = assets.materials.reserve();
        let request = crate::TransparentCompanion {
            source,
            material: handle,
        };
        let second = crate::TransparentCompanion {
            source: stable,
            material: handle,
        };
        let mut view = ViewInstance::new();
        let eye = camera(0.0);
        let mut sequence = 0;
        let mut draw = |scene: &mut Scene,
                        requests: &[crate::TransparentCompanion],
                        edit: &dyn Fn(),
                        expected| {
            let frame = scene.publish_frame();
            let time = FrameTime {
                frame_count: sequence,
                ..Default::default()
            };
            let attempt = renderer
                .begin_view(
                    ViewWorld::with_transparent_companions(&frame, requests),
                    &mut view,
                    &eye,
                    &assets,
                    time,
                )
                .unwrap();
            edit();
            attempt.render();
            sequence += 1;
            assert_eq!(view.submission_serial(), sequence);
            let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
            assert!(diagnostics.queue_submitted());
            assert_eq!(diagnostics.mesh_submissions().cpu_indexed_draws, expected);
            renderer.readback_pixels().unwrap()
        };
        let unchanged = || {};
        let one = [request];
        let baseline = draw(&mut scene, &[], &unchanged, 2);
        let publish_red = || assets.materials.insert_ready(handle, blend(red));
        let set_green = || {
            assets
                .materials
                .get(handle)
                .unwrap()
                .as_unlit()
                .unwrap()
                .set_color(green)
        };
        assert_eq!(draw(&mut scene, &one, &publish_red, 2), baseline);
        let red_view = draw(&mut scene, &[request, request], &unchanged, 3);
        assert_eq!(draw(&mut scene, &one, &set_green, 3), red_view);
        let green_view = draw(&mut scene, &one, &unchanged, 3);
        assert!(diff(&red_view, &green_view) > 64);
        assert_eq!(draw(&mut scene, &one, &publish_red, 3), green_view);
        assert_eq!(draw(&mut scene, &one, &unchanged, 3), red_view);
        assert_eq!(draw(&mut scene, &[], &unchanged, 2), baseline);

        let loading = assets.materials.reserve();
        let retry = [crate::TransparentCompanion {
            source,
            material: loading,
        }];
        let finish_loading = || assets.materials.insert_ready(loading, blend(red));
        assert_eq!(draw(&mut scene, &retry, &finish_loading, 2), baseline);
        assert_eq!(draw(&mut scene, &retry, &unchanged, 3), red_view);

        let material = assets.materials.get(handle).unwrap();
        let material = material.as_unlit().unwrap();
        material.set_color(Vec4::ONE);
        material.set_map(Some(texture));
        let red_texels = draw(&mut scene, &one, &unchanged, 3);
        let update_image = || assets.images.insert_ready(texels, image([0, 255, 0, 255]));
        assert_eq!(draw(&mut scene, &one, &update_image, 3), red_texels);
        let green_texels = draw(&mut scene, &one, &unchanged, 3);
        assert!(diff(&red_texels, &green_texels) > 64);
        let replace_texture = || {
            assets
                .textures
                .insert_ready(texture, myth_resources::Texture::new_2d(None, blue))
        };
        assert_eq!(draw(&mut scene, &one, &replace_texture, 3), green_texels);
        let blue_texels = draw(&mut scene, &one, &unchanged, 3);
        assert!(diff(&green_texels, &blue_texels) > 64);

        let both = draw(&mut scene, &[request, second], &unchanged, 4);
        assert_eq!(draw(&mut scene, &[request, second], &set_green, 4), both);
        let recolored = draw(&mut scene, &[request, second], &unchanged, 4);
        assert!(diff(&both, &recolored) > 64);

        // Both descriptors sample the same image generation frozen by world extraction.
        let alias_draw = [
            request,
            crate::TransparentCompanion {
                source: stable,
                material: other_handle,
            },
        ];
        let original = draw(&mut scene, &alias_draw, &unchanged, 4);
        let update_shared_image = || assets.images.insert_ready(blue, image([255, 255, 0, 255]));
        assert_eq!(
            draw(&mut scene, &alias_draw, &update_shared_image, 4),
            original
        );
        let updated = draw(&mut scene, &alias_draw, &unchanged, 4);
        assert!(diff(&original, &updated) > 64);

        // A companion sharing an ordinary mesh's selected material draws with
        // that publication. The next publication observes replacements and edits.
        scene.meshes.get_mut(stable).unwrap().material = other_handle;
        let shared_with_mesh = [crate::TransparentCompanion {
            source,
            material: other_handle,
        }];
        let prior = draw(&mut scene, &shared_with_mesh, &unchanged, 3);
        let replace_owner = || assets.materials.insert_ready(other_handle, blend(red));
        assert_eq!(
            draw(&mut scene, &shared_with_mesh, &replace_owner, 3),
            prior
        );
        let replaced = draw(&mut scene, &shared_with_mesh, &unchanged, 3);
        assert!(diff(&prior, &replaced) > 64);

        let edit_shared = || {
            assets
                .materials
                .get(other_handle)
                .unwrap()
                .as_unlit()
                .unwrap()
                .set_color(green);
        };
        assert_eq!(
            draw(&mut scene, &shared_with_mesh, &edit_shared, 3),
            replaced
        );
        let edited = draw(&mut scene, &shared_with_mesh, &unchanged, 3);
        assert!(diff(&replaced, &edited) > 64);
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn transparent_companions_keep_published_versions_and_sort_for_each_camera() {
        use crate::{TransparentCompanion, native_pipeline::NativeRenderWorker};

        let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut renderer = make();
        let worker = NativeRenderWorker::spawn(
            move || Ok((make(), [ViewInstance::new(), ViewInstance::new()])),
            |(renderer, views), (index, packet): (usize, OwnedViewSnapshot)| {
                renderer
                    .begin_snapshot_view(&mut views[index], packet)?
                    .render();
                renderer.readback_pixels()
            },
        )
        .unwrap();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let blend = |color| {
            let material = UnlitMaterial::new(color);
            material.set_alpha_mode(AlphaMode::Blend);
            material.set_depth_write(false);
            material
        };
        let image = |pixel: [u8; 4]| {
            assets.images.add(Image::new(
                1,
                1,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(pixel.to_vec()),
            ))
        };
        let texture = assets.textures.add(Texture::new_2d(None, image([255; 4])));
        let red = blend(Vec4::new(1.0, 0.0, 0.0, 0.65));
        red.set_map(Some(texture));
        let red = assets.materials.add(red);
        let blue = assets.materials.add(blend(Vec4::new(0.0, 0.0, 1.0, 0.65)));
        let draws = [(0.5, red), (-0.5, blue)].map(|(z, material)| {
            let source = scene.spawn_box(1.2, 1.2, 0.1, blend(Vec4::ZERO), &assets);
            scene.edit_node(source).set_position(0.0, 0.0, z);
            TransparentCompanion { source, material }
        });
        // An ordinary row selects the same red material as the front companion.
        let ordinary = scene.spawn_box(0.2, 0.2, 0.2, blend(Vec4::ZERO), &assets);
        scene.meshes.get_mut(ordinary).unwrap().material = red;
        scene.edit_node(ordinary).set_position(20.0, 0.0, 0.0);

        let mut back = Camera::new_perspective(45.0, 1.0, 0.1);
        back.set_viewport_size(128.0, 128.0);
        back.set_aa_mode(AntiAliasingMode::None);
        back.update_view_projection(&Affine3A::from_rotation_translation(
            Quat::from_rotation_y(std::f32::consts::PI),
            Vec3::new(0.0, 0.0, -5.0),
        ));
        let eyes = [camera(0.0), back.sample()];
        let time = FrameTime::default();
        let mut extractor = OwnedViewExtractor::default();
        let frame = scene.publish_frame();
        let world = extractor
            .extract_world_with_transparent_companions(&frame, &assets, time, &draws)
            .unwrap();
        let render = |renderer: &mut Renderer, input: ViewWorld<'_>, eye: usize| {
            renderer
                .begin_view(input, &mut ViewInstance::new(), &eyes[eye], &assets, time)
                .unwrap()
                .render();
            renderer.readback_pixels().unwrap()
        };
        let expected = [0, 1].map(|i| render(&mut renderer, (&world).into(), i));
        let center = (64 * 128 + 64) * 4;
        let red_channel = match renderer.headless_texture().unwrap().format() {
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => 2,
            _ => 0,
        };
        let blue_channel = 2 - red_channel;
        assert!(
            expected[0][center + red_channel] > expected[0][center + blue_channel],
            "front camera sees red over blue"
        );
        assert!(
            expected[1][center + blue_channel] > expected[1][center + red_channel],
            "back camera sees blue over red"
        );
        assert_eq!(
            diff(
                &render(
                    &mut renderer,
                    ViewWorld::with_transparent_companions(&frame, &draws),
                    0
                ),
                &expected[0]
            ),
            0
        );

        assets
            .materials
            .get(red)
            .unwrap()
            .as_unlit()
            .unwrap()
            .set_color(Vec4::ONE);
        assets
            .textures
            .insert_ready(texture, Texture::new_2d(None, image([0, 255, 0, 255])));
        let expanded = [
            draws[0],
            draws[1],
            TransparentCompanion {
                material: red,
                ..draws[1]
            },
        ];
        let error = extractor
            .extract_world_with_transparent_companions(&frame, &assets, time, &expanded)
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("transparent companion declarations differ")
        );
        assert!(
            renderer
                .begin_view(
                    ViewWorld::with_transparent_companions(&frame, &expanded),
                    &mut ViewInstance::new(),
                    &eyes[1],
                    &assets,
                    time
                )
                .is_none()
        );
        assert_eq!(
            diff(&render(&mut renderer, (&frame).into(), 1), &expected[1]),
            0
        );

        let reordered = [draws[1], draws[0], draws[1]];
        let same = extractor
            .extract_world_with_transparent_companions(&frame, &assets, time, &reordered)
            .unwrap();
        assert!(std::sync::Arc::ptr_eq(&world.0, &same.0));
        for (i, eye) in eyes.iter().enumerate() {
            let pixels = worker.submit((i, same.view(eye))).unwrap().wait().unwrap();
            assert_eq!(diff(&pixels, &expected[i]), 0, "worker view {i}");
        }
        drop(frame);
        let next = extractor
            .extract_world_with_transparent_companions(
                &scene.publish_frame(),
                &assets,
                time,
                &expanded,
            )
            .unwrap();
        assert_eq!(next.0.companions.len(), 3);
        assert!(diff(&render(&mut renderer, (&next).into(), 0), &expected[0]) > 64);
        worker.finish().unwrap();
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn transparent_morph_companion_draws_the_extracted_pose() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let (mut scene, node) = fixture(&assets);
        let blend = |color| {
            let material = UnlitMaterial::new(color);
            material.set_alpha_mode(AlphaMode::Blend);
            material.set_depth_write(false);
            assets.materials.add(material)
        };
        let clear = blend(Vec4::ZERO);
        let tint = blend(Vec4::new(0.2, 0.8, 1.0, 0.75));
        let wall = scene.spawn_box(0.7, 3.0, 0.1, UnlitMaterial::new(Vec4::ONE), &assets);
        scene.edit_node(wall).set_position(0.0, 0.0, 0.8);
        let requests = [crate::TransparentCompanion {
            source: node,
            material: tint,
        }];
        let depth = depth_buffer(&renderer);
        let eye = camera(0.0);
        let [mut direct, mut live, mut detached] = std::array::from_fn(|_| ViewInstance::new());
        let mut prior: Option<(Vec<u8>, Vec<u8>)> = None;
        let initial = [0.2, 0.0];
        for (tick, weights) in [initial, [0.0, 0.85]].into_iter().enumerate() {
            let time = FrameTime {
                frame_count: tick as u64,
                ..Default::default()
            };
            scene.set_morph_weights(node, weights.to_vec());
            scene.meshes.get_mut(node).unwrap().material = tint;
            renderer
                .begin_view(&scene.publish_frame(), &mut direct, &eye, &assets, time)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render();
            let reference = observe(&mut renderer, &depth);
            if let Some(old) = prior.as_ref() {
                assert!(
                    diff(&old.0, &reference.0) > 0,
                    "the transparent silhouette must move"
                );
                assert_eq!(
                    diff(&old.1, &reference.1),
                    0,
                    "transparent draws preserve the wall depth"
                );
            }
            scene.meshes.get_mut(node).unwrap().material = clear;
            let frame = scene.publish_frame();
            renderer
                .begin_view(
                    ViewWorld::with_transparent_companions(&frame, &requests),
                    &mut live,
                    &eye,
                    &assets,
                    time,
                )
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render();
            let ordinary = observe(&mut renderer, &depth);
            assert_eq!(diff(&ordinary.0, &reference.0), 0);
            assert_eq!(diff(&ordinary.1, &reference.1), 0);

            let mut checked_draws = false;
            let attempt = renderer
                .extract_view_with_transparent_companions(
                    &frame,
                    &mut detached,
                    &eye,
                    &assets,
                    time,
                    &requests,
                )
                .unwrap();
            drop(frame);
            scene.set_morph_weights(node, vec![1.0, 0.0]);
            scene.sync_morph_weights();
            attempt
                .with_transparent_order_provider(|view| {
                    // The graph releases its draw plans after submission. Inspect the
                    // finalized, physically accepted draws while the provider owns them.
                    assert_eq!(view.draws.len(), 2);
                    for (index, draw) in view.draws.iter().enumerate() {
                        assert_eq!(draw.draw.node, node);
                        let expected = if view.is_companion(index).unwrap() {
                            tint
                        } else {
                            clear
                        };
                        assert_eq!(draw.draw.material, expected);
                    }
                    assert_ne!(view.is_companion(0), view.is_companion(1));
                    checked_draws = true;
                    crate::TransparentOrderCohort::new(view.frame.scene_id(), Vec::new()).unwrap()
                })
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            assert!(checked_draws);
            let frozen = observe(&mut renderer, &depth);
            assert_eq!(diff(&frozen.0, &reference.0), 0);
            assert_eq!(diff(&frozen.1, &reference.1), 0);
            assert_pose(&renderer, node, [weights, initial]);
            prior = Some(reference);
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn retained_morphs_follow_the_parent_track_for_each_split_primitive() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let (mut scene, first) = fixture(&assets);
        let parent = scene.add_node(myth_scene::Node::new());
        scene.attach(first, parent);
        let mesh = &scene.meshes[first];
        let (geometry, material, vertices) =
            (mesh.geometry, mesh.material, mesh.morph_vertex_count());
        let make_mesh = || {
            let mut mesh = myth_resources::Mesh::new(geometry, material);
            mesh.init_morph_targets(2, vertices);
            mesh
        };
        let second = scene.add_mesh_to_parent(make_mesh(), parent);
        let control = scene.add_mesh(make_mesh());
        for (node, x) in [(first, -0.9), (second, 0.9)] {
            scene.mark_as_split_primitive(node);
            scene.edit_node(node).set_position(x, -0.55, 0.0);
        }
        scene.edit_node(control).set_position(0.0, 0.75, 0.0);
        let control_weights = [0.1, 0.2];
        scene.set_morph_weights(control, control_weights.to_vec());

        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();
        let mut view = ViewInstance::new();
        let depth = depth_buffer(&renderer);
        let eye = camera(0.0);
        let initial = [0.3, 0.0];
        let mut previous_pixels: Option<(Vec<u8>, Vec<u8>)> = None;
        for (tick, weights) in [initial, [0.0, 0.7]].into_iter().enumerate() {
            // The second tick changes only this two-primitive parent's animation track.
            scene.set_morph_weights(parent, weights.to_vec());
            let frame = scene.publish_frame();
            if tick == 0 {
                assert_eq!(
                    frame.scene().meshes[first].morph_revision(),
                    frame.scene().meshes[control].morph_revision()
                );
            }
            let packet = producer
                .capture(
                    &frame,
                    &eye,
                    &assets,
                    FrameTime {
                        frame_count: tick as u64,
                        ..Default::default()
                    },
                )
                .unwrap();
            drop(frame);
            renderer
                .begin_snapshot_view(&mut view, packet)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            for child in [first, second] {
                assert_pose(&renderer, child, [weights, initial]);
            }
            assert_pose(&renderer, control, [control_weights, control_weights]);
            let sample = observe(&mut renderer, &depth);
            if let Some(previous) = previous_pixels.as_ref() {
                assert!(
                    diff(&sample.0, &previous.0) > 0 && diff(&sample.1, &previous.1) > 0,
                    "the retained draw must move when only the parent track changes"
                );
            }
            previous_pixels = Some(sample);
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn detached_and_owned_morphs_keep_the_selected_target_geometry_after_replacement() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let depth = depth_buffer(&renderer);
        let assets = AssetServer::new();
        let (mut scene, node) = fixture(&assets);
        let geometry = scene.meshes[node].geometry;
        let eye = camera(0.0);
        let mut live = ViewInstance::new();
        let mut detached = ViewInstance::new();
        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();
        let old_weights = [0.3, 0.0];
        let new_weights = [0.8, 0.0];
        let time = FrameTime::default();
        scene.set_morph_weights(node, old_weights.to_vec());
        let frame = scene.publish_frame();
        let old = producer.capture(&frame, &eye, &assets, time).unwrap();
        renderer
            .begin_view(&frame, &mut live, &eye, &assets, time)
            .unwrap()
            .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
            .render();
        let original = observe(&mut renderer, &depth);
        let pending = renderer
            .extract_view(&frame, &mut detached, &eye, &assets, time)
            .unwrap();
        drop(frame);
        let resumed_weights = [0.6, 0.0];
        scene.set_morph_weights(node, resumed_weights.to_vec());
        let resumed = producer
            .capture(&scene.publish_frame(), &eye, &assets, time)
            .unwrap();

        let mut replacement = Geometry::new_box(1.0, 1.0, 1.0);
        let count = replacement.get_attribute("position").unwrap().count as usize;
        for delta in [Vec3::new(-1.25, 0.0, -0.35), Vec3::Y] {
            replacement.add_morph_attribute(
                "position",
                Attribute::new_planar(&vec![delta; count], VertexFormat::Float32x3),
            );
        }
        replacement.build_morph_storage_buffers();
        // Streaming assets can revise the bytes under one public buffer identity.
        let prior_geometry = assets.geometries.get(geometry).unwrap();
        let old_positions = prior_geometry.morph_position_buffer.as_ref().unwrap();
        let new_positions = replacement.morph_position_buffer.as_mut().unwrap();
        new_positions.id = old_positions.id;
        new_positions.version = old_positions.version.checked_add(1).unwrap();
        drop(prior_geometry);
        assets.geometries.insert_ready(geometry, replacement);
        scene.set_morph_weights(node, new_weights.to_vec());
        scene.sync_morph_weights();
        pending
            .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
            .render_with_output()
            .unwrap();
        let frozen = observe(&mut renderer, &depth);
        assert_eq!(diff(&frozen.0, &original.0), 0);
        assert_eq!(diff(&frozen.1, &original.1), 0);
        assert_pose(&renderer, node, [old_weights, old_weights]);

        let frame = scene.publish_frame();
        let new = producer.capture(&frame, &eye, &assets, time).unwrap();
        let failed = producer.capture(&frame, &eye, &assets, time).unwrap();
        assert!(
            renderer
                .begin_snapshot_view(&mut detached, failed)
                .unwrap()
                .render_with_acquire_timeout()
                .is_none()
        );
        assert_eq!(detached.submission_serial(), 1);
        // The failed replacement must leave the submitted weights of the old topology intact.
        renderer
            .begin_snapshot_view(&mut detached, resumed)
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_pose(&renderer, node, [resumed_weights, old_weights]);
        renderer
            .begin_view(&frame, &mut live, &eye, &assets, time)
            .unwrap()
            .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
            .render();
        let replaced = observe(&mut renderer, &depth);
        assert_pose(&renderer, node, [new_weights, new_weights]);
        assert!(diff(&replaced.0, &original.0) > 0 && diff(&replaced.1, &original.1) > 0);
        // This renderer has never uploaded A. Its draw witnesses B's actual replacement bytes.
        let mut fresh = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let fresh_depth = depth_buffer(&fresh);
        fresh
            .begin_view(&frame, &mut ViewInstance::new(), &eye, &assets, time)
            .unwrap()
            .add_custom_pass(HookStage::BeforeTransparent, read_depth(&fresh_depth))
            .render();
        let reference_b = observe(&mut fresh, &fresh_depth);
        assert_eq!(
            diff(&replaced.0, &reference_b.0),
            0,
            "replacement color with a cold GPU cache"
        );
        assert_eq!(
            diff(&replaced.1, &reference_b.1),
            0,
            "replacement depth with a cold GPU cache"
        );
        drop(frame);
        scene.remove_node(node);
        assets.geometries.remove(geometry);

        for (packet, expected, weights) in
            [(new, &replaced, new_weights), (old, &original, old_weights)]
        {
            renderer
                .begin_snapshot_view(&mut ViewInstance::new(), packet)
                .unwrap()
                .add_custom_pass(HookStage::BeforeTransparent, read_depth(&depth))
                .render_with_output()
                .unwrap();
            let actual = observe(&mut renderer, &depth);
            assert_eq!(
                diff(&actual.0, &expected.0),
                0,
                "target generation color for weights {weights:?}"
            );
            assert_eq!(
                diff(&actual.1, &expected.1),
                0,
                "target generation depth for weights {weights:?}"
            );
            assert_pose(&renderer, node, [weights, weights]);
        }
    }
}
