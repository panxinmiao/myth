mod gaussian_publication {
    fn pixel_difference(a: &[u8], b: &[u8]) -> usize {
        assert_eq!(a.len(), b.len());
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    }
    use super::render_publication::camera;
    use super::*;

    #[test]
    fn retained_gaussian_sources_distinguish_equal_versions_in_two_namespaces() {
        let first = AssetServer::new();
        let second = AssetServer::new();
        let handle = first.gaussian_assets.add(tiny_gaussian_asset());
        assert_eq!(
            handle,
            second
                .gaussian_assets
                .add(two_page_unbatchable_gaussian_asset())
        );
        let mut scene = Scene::new();
        scene.add_gaussian_asset("same handle", handle);
        let frame = scene.publish_frame();
        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();
        let render_camera = Camera::new_perspective(45.0, 1.0, 0.1).extract_render_camera();
        let mut consumer = ExtractedScene::new();
        for assets in [&first, &second, &first] {
            let packet = producer
                .capture(&frame, &camera(0.0), assets, FrameTime::default())
                .unwrap();
            consumer.install_owned_inputs(&packet.world.0.scene, &render_camera, 0.0, 16, false);
            let rows = consumer.gaussian_instances();
            assert_eq!(rows[0].asset_version, 1);
            assert!(std::sync::Arc::ptr_eq(
                rows[0].asset.as_ref().unwrap(),
                &assets.gaussian_assets.get(handle).unwrap()
            ));
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn mgs_views_use_published_pages_and_their_last_submitted_selection() {
        use crate::graph::passes::gaussian_splatting::tests::{
            load_mgs_test_source, wait_for_mgs_test_demand,
        };
        use myth_gaussian::stream::GaussianRepresentationId;
        let (assets, handle) = load_mgs_test_source();
        let mut scene = Scene::new();
        scene.add_gaussian_asset("MGS", handle);
        let mut a = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut b = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut av = [ViewInstance::new(), ViewInstance::new()];
        let mut bv = [ViewInstance::new(), ViewInstance::new()];
        let eyes = [camera(2.0), camera(-3.3)];
        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();
        let frame = scene.publish_frame();
        let time = FrameTime::default();
        let cold = assets.myth_gaussian_stream_snapshot(handle).unwrap();
        let packet = producer.capture(&frame, &eyes[0], &assets, time).unwrap();
        let reference = a
            .begin_view(&frame, &mut av[0], &eyes[0], &assets, time)
            .unwrap();
        let request = |index| {
            assets
                .request_myth_gaussian_stream_representation(
                    handle,
                    GaussianRepresentationId::new(index),
                )
                .unwrap()
        };
        let coarse = request(2);
        wait_for_mgs_test_demand(&coarse);
        let middle = assets.myth_gaussian_stream_snapshot(handle).unwrap();
        drop(frame);
        let frame = scene.publish_frame();
        let middle_packets: Vec<_> = (0..3)
            .map(|_| producer.capture(&frame, &eyes[0], &assets, time).unwrap())
            .collect();
        let fine = request(1);
        wait_for_mgs_test_demand(&fine);
        let ready = assets.myth_gaussian_stream_snapshot(handle).unwrap();
        assert!(
            cold.ready_pages().len() < middle.ready_pages().len()
                && middle.ready_pages().len() < ready.ready_pages().len()
        );
        reference.render_with_output().unwrap();
        b.begin_snapshot_view(&mut bv[0], packet)
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_eq!(a.readback_pixels().unwrap(), b.readback_pixels().unwrap());
        let adaptive = |renderer: &Renderer| {
            renderer
                .gaussian_streaming_presentation_stats()
                .unwrap()
                .regions()
                .iter()
                .find(|region| region.authored_representation_count() > 1)
                .copied()
        };
        assert!(
            adaptive(&b).is_some_and(|r| !r.desired_cpu_ready()),
            "cold near camera: {:?}",
            b.gaussian_streaming_presentation_stats().unwrap().regions()
        );
        drop(frame);
        let mut results = [None, None];
        for tick in 1..=5 {
            let frame = scene.publish_frame();
            let time = FrameTime {
                frame_count: tick,
                ..Default::default()
            };
            for i in [1, 0] {
                if i == 0 && tick == 3 {
                    let old = adaptive(&b);
                    let serial = bv[i].submission_serial();
                    let cancel = producer.capture(&frame, &eyes[1], &assets, time).unwrap();
                    assert!(
                        b.begin_snapshot_view(&mut bv[i], cancel)
                            .unwrap()
                            .render_with_acquire_timeout()
                            .is_none()
                    );
                    assert_eq!(bv[i].submission_serial(), serial);
                    assert_eq!(adaptive(&b), old);
                    continue;
                }
                let packet = producer.capture(&frame, &eyes[i], &assets, time).unwrap();
                a.begin_view(&frame, &mut av[i], &eyes[i], &assets, time)
                    .unwrap()
                    .render_with_output()
                    .unwrap();
                b.begin_snapshot_view(&mut bv[i], packet)
                    .unwrap()
                    .render_with_output()
                    .unwrap();
                let (ar, br) = (adaptive(&a), adaptive(&b));
                assert_eq!(ar, br);
                let color = b.readback_pixels().unwrap();
                assert_eq!(a.readback_pixels().unwrap(), color);
                results[i] = Some((br, color));
            }
        }
        let [near, other] = results.map(Option::unwrap);
        assert!(near.0.unwrap().draw_submitted());
        let desired = |r: Option<crate::settings::GaussianStreamingRegionStats>| {
            r.and_then(|row| row.desired())
        };
        assert_ne!(desired(near.0), desired(other.0));
        let changed = near
            .1
            .chunks_exact(4)
            .zip(other.1.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(changed > 0);
        eprintln!(
            "MGS ready pages {} -> {}, adaptive views {:?} / {:?}, {changed} different pixels",
            cold.ready_pages().len(),
            ready.ready_pages().len(),
            desired(near.0),
            desired(other.0)
        );
        let frame = scene.publish_frame();
        let stale: Vec<_> = (0..5)
            .map(|_| producer.capture(&frame, &eyes[0], &assets, time).unwrap())
            .collect();
        let capped_packets: Vec<_> = (0..4)
            .map(|_| producer.capture(&frame, &eyes[0], &assets, time).unwrap())
            .collect();
        assets
            .gaussian_assets
            .update(handle, tiny_gaussian_asset())
            .unwrap();
        assert!(assets.myth_gaussian_stream_snapshot(handle).is_none());
        assert!(
            assets
                .request_myth_gaussian_stream_source_representation(
                    handle,
                    ready.source_identity(),
                    GaussianRepresentationId::new(1)
                )
                .is_err()
        );
        let mut fresh = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut fresh_view = ViewInstance::new();
        for packet in middle_packets {
            fresh
                .begin_snapshot_view(&mut fresh_view, packet)
                .unwrap()
                .render_with_output()
                .unwrap();
        }
        let coarse_splats = fresh.gaussian_workset_stats().unwrap().selected_splats();
        let expected_coarse = middle
            .manifest()
            .representation(GaussianRepresentationId::new(2))
            .unwrap()
            .splat_count();
        assert_eq!(coarse_splats, expected_coarse);
        for packet in stale {
            fresh
                .begin_snapshot_view(&mut fresh_view, packet)
                .unwrap()
                .render_with_output()
                .unwrap();
        }
        let old_color = fresh.readback_pixels().unwrap();
        let changed = old_color
            .chunks_exact(4)
            .zip(near.1.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            changed, 0,
            "fresh renderer must replay the old source's already published pages"
        );
        let mut settings = RendererSettings::default();
        settings.gaussian_workset.max_active_splats = 1;
        let mut capped = Renderer::new(RendererInitConfig::default(), settings);
        init_shared_headless_renderer(&mut capped, 128, 128, None);
        let mut view = ViewInstance::new();
        for packet in capped_packets {
            capped
                .begin_snapshot_view(&mut view, packet)
                .unwrap()
                .render_with_output()
                .unwrap();
        }
        let stats = capped.gaussian_workset_stats().unwrap();
        assert!(
            stats.selected_splats() <= 1 && stats.dropped_splats() > 0,
            "{stats:?}"
        );
        eprintln!(
            "MGS retired source, coarse {coarse_splats}, uncapped/capped selections {} / {}, dropped {}",
            fresh.gaussian_workset_stats().unwrap().selected_splats(),
            stats.selected_splats(),
            stats.dropped_splats()
        );
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn frozen_gaussian_rows_keep_their_source_and_transform_across_views() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let handle = assets.gaussian_assets.add(tiny_gaussian_asset());
        let mut scene = Scene::new();
        let node = scene.add_gaussian_asset("published splat", handle);
        let eyes = [camera(-0.45), camera(0.65)];
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let time = FrameTime::default();
        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();

        let frame = scene.publish_frame();
        let mut reference = |index: usize| {
            renderer
                .begin_view(&frame, &mut views[index], &eyes[index], &assets, time)
                .unwrap()
                .render_with_output()
                .unwrap();
            renderer.readback_pixels().unwrap()
        };
        let expected = [reference(0), reference(1)];
        assert_ne!(expected[0], expected[1]);

        let retained = producer.capture(&frame, &eyes[0], &assets, time).unwrap();
        let direct = OwnedViewExtractor::default()
            .capture(&frame, &eyes[1], &assets, time)
            .unwrap();
        let attempt = renderer
            .begin_view(&frame, &mut views[0], &eyes[0], &assets, time)
            .unwrap();
        assets
            .gaussian_assets
            .update(handle, two_page_unbatchable_gaussian_asset())
            .unwrap();
        attempt.render_with_output().unwrap();
        assert_eq!(
            pixel_difference(&renderer.readback_pixels().unwrap(), &expected[0]),
            0,
            "ordinary published Gaussian source"
        );

        assets
            .gaussian_assets
            .update(handle, tiny_gaussian_asset())
            .unwrap();
        let detached = renderer
            .extract_view(&frame, &mut views[0], &eyes[0], &assets, time)
            .unwrap();
        assets
            .gaussian_assets
            .update(handle, two_page_unbatchable_gaussian_asset())
            .unwrap();
        detached.render_with_output().unwrap();
        assert_eq!(
            pixel_difference(&renderer.readback_pixels().unwrap(), &expected[0]),
            0,
            "detached published Gaussian source"
        );

        assets
            .gaussian_assets
            .update(handle, tiny_gaussian_asset())
            .unwrap();
        let mut batch = renderer
            .extract_views(&frame, views.iter_mut().zip(&eyes), &assets, time)
            .unwrap();
        drop(frame);
        assets
            .gaussian_assets
            .update(handle, two_page_unbatchable_gaussian_asset())
            .unwrap();
        scene.edit_node(node).set_position(-1.3, 0.25, 0.0);
        for i in [1, 0] {
            let output = batch.take_view(i).unwrap().render_with_output().unwrap();
            assert_eq!(batch.readback_output(output).unwrap().unwrap(), expected[i]);
        }
        drop(batch);
        let frame = scene.publish_frame();
        let next = producer.capture(&frame, &eyes[0], &assets, time).unwrap();
        renderer
            .begin_view(&frame, &mut ViewInstance::new(), &eyes[0], &assets, time)
            .unwrap()
            .render_with_output()
            .unwrap();
        let moved = renderer.readback_pixels().unwrap();
        let changed = moved
            .chunks_exact(4)
            .zip(expected[0].chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(changed > 0);
        let last = views[0].submission_serial();
        let previous_stats = renderer.gaussian_workset_stats().unwrap();
        let retry = producer.capture(&frame, &eyes[0], &assets, time).unwrap();
        assert!(
            renderer
                .begin_snapshot_view(&mut views[0], next)
                .unwrap()
                .render_with_acquire_timeout()
                .is_none()
        );
        assert_eq!(views[0].submission_serial(), last);
        assert_eq!(renderer.gaussian_workset_stats().unwrap(), previous_stats);
        for (i, packet) in [retained, direct].into_iter().enumerate().rev() {
            renderer
                .begin_snapshot_view(&mut views[i], packet)
                .unwrap()
                .render_with_output()
                .unwrap();
            assert_eq!(renderer.readback_pixels().unwrap(), expected[i]);
        }
        renderer
            .begin_snapshot_view(&mut views[0], retry)
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_eq!(renderer.readback_pixels().unwrap(), moved);
        eprintln!(
            "Gaussian same-handle replacement and transformed source changed {changed} pixels"
        );
    }
}
