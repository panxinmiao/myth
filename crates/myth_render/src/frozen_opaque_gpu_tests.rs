// Included in renderer::tests to exercise the same backend and real GPU as ordinary views.
#[cfg(feature = "rdg_bench_support")]
mod frozen_opaque_gpu {
    use super::*;
    use crate::frozen_opaque::{FrozenOpaqueProducer, FrozenOpaqueWorld};
    use crate::graph::FrameComposer;
    use crate::renderer::pipeline_compilation_tests::CopyDepth;
    use myth_assets::ImageHandle;
    use myth_scene::CameraSample;
    use slotmap::Key;

    const SIDE: u32 = 128;

    fn pattern(colors: [[u8; 4]; 2]) -> Vec<u8> {
        (0..16).flat_map(|i| colors[(i / 4 + i % 4) % 2]).collect()
    }

    fn texture(image: ImageHandle, filter: wgpu::FilterMode) -> Texture {
        let mut texture = Texture::new_2d(Some("frozen opaque pattern"), image);
        texture.color_space = ColorSpace::Linear;
        texture.generate_mipmaps = false;
        texture.sampler.mag_filter = filter;
        texture.sampler.min_filter = filter;
        texture
    }

    struct Object {
        node: NodeHandle,
        image: ImageHandle,
        texture: TextureHandle,
    }

    fn spawn(scene: &mut Scene, assets: &AssetServer, x: f32, colors: [[u8; 4]; 2]) -> Object {
        let image = assets.images.add(Image::new_dynamic(
            4,
            4,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            pattern(colors),
        ));
        let texture = assets
            .textures
            .add(texture(image, wgpu::FilterMode::Nearest));
        let node = scene.spawn(
            Geometry::new_box(1.3, 1.0, 0.35),
            UnlitMaterial::new(Vec4::ONE).with_map(texture),
            assets,
        );
        scene.edit_node(node).set_position(x, 0.0, 0.0);
        Object {
            node,
            image,
            texture,
        }
    }

    fn update_in_place(scene: &mut Scene, assets: &AssetServer, object: &Object) {
        let mesh = scene.mesh(object.node).unwrap();
        let owner = assets.materials.get(mesh.material).unwrap();
        owner
            .as_unlit()
            .unwrap()
            .set_color(Vec4::new(0.62, 0.9, 0.45, 1.0));
        assets
            .images
            .update_dynamic_data(
                object.image,
                &pattern([[48, 245, 96, 255], [160, 95, 247, 255]]),
            )
            .unwrap();
        assets.textures.insert_ready(
            object.texture,
            texture(object.image, wgpu::FilterMode::Linear),
        );
        assets
            .geometries
            .insert_ready(mesh.geometry, Geometry::new_box(0.8, 1.4, 0.6));
        scene.edit_node(object.node).set_position(0.55, 0.0, 0.45);
    }

    fn assert_reused<K: Key>(old: K, new: K) {
        let a = old.data().as_ffi();
        let b = new.data().as_ffi();
        assert_eq!(a as u32, b as u32, "fixture must reuse the slot");
        assert_ne!(a, b, "replacement must have a fresh generation");
    }

    fn replace_object(scene: &mut Scene, assets: &AssetServer, old: &Object) -> Object {
        let mesh = scene.mesh(old.node).unwrap();
        let (geometry, material) = (mesh.geometry, mesh.material);
        scene.remove_node(old.node);
        assert!(assets.materials.remove(material).is_some());
        assert!(assets.geometries.remove(geometry).is_some());
        assert!(assets.textures.remove(old.texture).is_some());
        assert!(assets.images.remove(old.image).is_some());
        let new = spawn(
            scene,
            assets,
            -0.68,
            [[47, 93, 235, 255], [37, 225, 215, 255]],
        );
        assert_reused(old.node, new.node);
        assert_reused(old.texture, new.texture);
        assert_reused(old.image, new.image);
        let next_mesh = scene.mesh(new.node).unwrap();
        assert_reused(material, next_mesh.material);
        assert_reused(geometry, next_mesh.geometry);
        new
    }

    fn camera(x: f32) -> CameraSample {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        camera.set_viewport_size(SIDE as f32, SIDE as f32);
        camera.set_aa_mode(AntiAliasingMode::None);
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(x, 0.0, 5.0)));
        camera.sample()
    }

    fn depth_buffer(renderer: &Renderer) -> wgpu::Buffer {
        renderer
            .device()
            .unwrap()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("frozen opaque GPU depth"),
                size: u64::from(SIDE * SIDE * 4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
    }

    fn render_with_depth<'a>(composer: FrameComposer<'a>, buffer: &'a wgpu::Buffer) {
        composer
            .add_custom_pass(HookStage::BeforeTransparent, |graph, output| {
                graph.add_pass("Frozen_Opaque_Read_Depth", |builder| {
                    let depth = builder.read_texture(output.scene_depth.unwrap());
                    builder.mark_side_effect();
                    (CopyDepth { depth, buffer }, ())
                });
                output
            })
            .render();
    }

    struct Observation {
        color: Vec<u8>,
        depth: Vec<u8>,
        draws: u32,
        instances: u64,
        current: Mat4,
        previous: Mat4,
    }

    fn observe(renderer: &mut Renderer, depth: &wgpu::Buffer) -> Observation {
        let diagnostics = renderer
            .latest_rdg_diagnostics()
            .expect("actual render attempt");
        assert!(diagnostics.queue_submitted());
        let mesh = diagnostics.mesh_submissions();
        assert_eq!(mesh.gpu_indexed_indirect_draws, 0);
        let draws = mesh.cpu_indexed_draws + mesh.cpu_nonindexed_draws;
        assert!(draws > 0);
        assert_eq!(
            mesh.cpu_instances,
            u64::from(draws),
            "one actual instance per rigid mesh command"
        );
        let color = renderer.readback_pixels().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        depth
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |s| tx.send(s).unwrap());
        renderer
            .device()
            .unwrap()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        rx.recv().unwrap().unwrap();
        let bytes = depth.slice(..).get_mapped_range().to_vec();
        depth.unmap();
        let state = renderer.context.as_ref().unwrap();
        let [item] = state.render_frame.extracted_scene.render_items.as_slice() else {
            panic!("expected exactly one retained rigid source")
        };
        Observation {
            color,
            depth: bytes,
            draws,
            instances: mesh.cpu_instances,
            current: item.world_matrix,
            previous: item.prev_world_matrix,
        }
    }

    fn compare(frame: u64, eye: usize, reference: &Observation, frozen: &Observation) {
        if let Some(dir) = std::env::var_os("MYTH_MT1_TEST_ARTIFACTS") {
            let dir = std::path::PathBuf::from(dir);
            for (label, observation) in [("reference", reference), ("frozen", frozen)] {
                let stem = format!("{frame}-{eye}-{label}");
                std::fs::write(dir.join(format!("{stem}.rgba")), &observation.color).unwrap();
                std::fs::write(dir.join(format!("{stem}.depth32")), &observation.depth).unwrap();
            }
        }
        eprintln!(
            "MT1_PAIR frame={frame} view={eye} depth_diff={} draws={}/{} instances={}/{} current={:?}/{:?} previous={:?}/{:?}",
            mismatched_pixels(&reference.depth, &frozen.depth),
            reference.draws,
            frozen.draws,
            reference.instances,
            frozen.instances,
            reference.current.w_axis,
            frozen.current.w_axis,
            reference.previous.w_axis,
            frozen.previous.w_axis
        );
        assert_eq!(
            mismatched_pixels(&reference.color, &frozen.color),
            0,
            "color at frame {frame}, eye {eye}"
        );
        assert_eq!(
            mismatched_pixels(&reference.depth, &frozen.depth),
            0,
            "depth at frame {frame}, eye {eye}"
        );
        assert_eq!(
            (reference.draws, reference.instances),
            (frozen.draws, frozen.instances)
        );
        assert_eq!(
            (reference.current, reference.previous),
            (frozen.current, frozen.previous)
        );
        eprintln!(
            "MT1_GPU frame={frame} view={eye} draws={} instances={} color_diff=0 depth_diff=0 history_equal=true",
            frozen.draws, frozen.instances
        );
    }

    fn mismatched_pixels(a: &[u8], b: &[u8]) -> usize {
        assert_eq!(a.len(), (SIDE * SIDE * 4) as usize);
        assert_eq!(a.len(), b.len());
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(x, y)| x != y)
            .count()
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn producer_may_mutate_before_two_views_consume_the_publication() {
        let make_renderer =
            || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut reference_renderer = make_renderer();
        let mut frozen_renderer = make_renderer();
        let adapter = reference_renderer
            .wgpu_ctx()
            .unwrap()
            .adapter_info()
            .unwrap();
        assert_eq!(
            adapter.backend,
            wgpu::Backend::Vulkan,
            "fixture must run on Vulkan"
        );
        eprintln!("MT1_ADAPTER {:?}", adapter.name);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let mut object = spawn(
            &mut scene,
            &assets,
            -0.32,
            [[245, 38, 61, 255], [235, 189, 30, 255]],
        );
        let eyes = [camera(0.0), camera(0.48)];
        let mut reference_views = [ViewInstance::new(), ViewInstance::new()];
        let mut frozen_views = [ViewInstance::new(), ViewInstance::new()];
        let mut producer = FrozenOpaqueProducer::default();
        let mut consumer = FrozenOpaqueWorld::default();
        let mut prior: Option<Observation> = None;
        for frame in 0..3 {
            let time = FrameTime {
                frame_count: frame,
                ..Default::default()
            };
            let input = scene.publish_frame();
            let packet = producer
                .capture(&input, &assets, &[object.node], &eyes, time)
                .unwrap();
            let mut reference = Vec::new();
            for (index, view) in reference_views.iter_mut().enumerate() {
                let depth = depth_buffer(&reference_renderer);
                if frame == 1 && index == 0 {
                    let prior_output = view.output().unwrap();
                    drop(
                        reference_renderer
                            .begin_view(&input, view, &eyes[index], &assets, time)
                            .unwrap(),
                    );
                    assert_eq!(
                        view.output().unwrap().submission_serial,
                        prior_output.submission_serial
                    );
                }
                render_with_depth(
                    reference_renderer
                        .begin_view(&input, view, &eyes[index], &assets, time)
                        .unwrap(),
                    &depth,
                );
                reference.push(observe(&mut reference_renderer, &depth));
            }
            drop(input);
            match frame {
                0 => update_in_place(&mut scene, &assets, &object),
                1 => object = replace_object(&mut scene, &assets, &object),
                _ => scene.remove_node(object.node),
            }
            consumer.apply(&packet).unwrap();
            let publication = consumer.publish_views().unwrap();
            for (index, view) in frozen_views.iter_mut().enumerate() {
                let depth = depth_buffer(&frozen_renderer);
                if frame == 1 && index == 0 {
                    let prior_output = view.output().unwrap();
                    drop(
                        publication
                            .begin_view(&mut frozen_renderer, view, index)
                            .unwrap(),
                    );
                    assert_eq!(
                        view.output().unwrap().submission_serial,
                        prior_output.submission_serial
                    );
                    assert!(
                        !frozen_renderer
                            .latest_rdg_diagnostics()
                            .unwrap()
                            .queue_submitted()
                    );
                }
                render_with_depth(
                    publication
                        .begin_view(&mut frozen_renderer, view, index)
                        .unwrap(),
                    &depth,
                );
                assert_eq!(view.submission_serial(), frame + 1);
                compare(
                    frame,
                    index,
                    &reference[index],
                    &observe(&mut frozen_renderer, &depth),
                );
            }
            assert_eq!(
                frozen_views[0].output().unwrap().scene_frame,
                frozen_views[1].output().unwrap().scene_frame
            );
            assert!(
                mismatched_pixels(&reference[0].color, &reference[1].color) > 0,
                "different views must show different pixels"
            );
            assert!(mismatched_pixels(&reference[0].depth, &reference[1].depth) > 0);
            let current = reference.remove(0);
            if let Some(prior) = prior {
                let color_changes = mismatched_pixels(&prior.color, &current.color);
                let depth_changes = mismatched_pixels(&prior.depth, &current.depth);
                assert!(
                    color_changes > 0 && depth_changes > 0,
                    "the source changes must be visible"
                );
                if frame == 1 {
                    assert_eq!(
                        current.previous, prior.current,
                        "abandoned attempt cannot advance source history"
                    );
                    assert_ne!(current.current, current.previous);
                }
                eprintln!(
                    "MT1_CHANGE frame={frame} color_pixels={color_changes} depth_pixels={depth_changes}"
                );
            }
            prior = Some(current);
        }
    }
}
