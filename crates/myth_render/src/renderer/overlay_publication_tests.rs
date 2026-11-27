#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn published_skybox_samples_the_selected_image_generation() {
    use myth_scene::background::{BackgroundMapping, BackgroundMode};
    let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
    let mut view = ViewInstance::new();
    let eye = render_publication::camera(0.0);
    let time = FrameTime::default();
    let assets = AssetServer::new();
    let image = assets.images.add(Image::solid_color([250, 10, 25, 255]));
    let texture = assets.textures.add(Texture::new_2d(None, image));
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.background.set_mode(BackgroundMode::Texture {
        source: texture.into(),
        rotation: 0.5,
        intensity: 0.8,
        mapping: BackgroundMapping::Equirectangular,
    });
    let frame = scene.publish_frame();
    renderer
        .begin_view(&frame, &mut view, &eye, &assets, time)
        .unwrap()
        .render();
    let expected = renderer.readback_pixels().unwrap();
    let mut producer = OwnedViewExtractor::default();
    let packet = producer.capture(&frame, &eye, &assets, time).unwrap();
    let pending = renderer
        .extract_view(&frame, &mut view, &eye, &assets, time)
        .unwrap();
    assets
        .images
        .insert_ready(image, Image::solid_color([5, 210, 240, 255]));
    pending.render_with_output().unwrap();
    assert_eq!(
        render_publication::diff(&expected, &renderer.readback_pixels().unwrap()),
        0
    );
    renderer
        .begin_view(&frame, &mut view, &eye, &assets, time)
        .unwrap()
        .render();
    let edited = renderer.readback_pixels().unwrap();
    let changed = expected
        .chunks_exact(4)
        .zip(edited.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("updated panorama: {changed} changed pixels");
    assert!(changed > 0);
    renderer
        .begin_snapshot_view(&mut view, packet)
        .unwrap()
        .render_with_output()
        .unwrap();
    assert_eq!(
        render_publication::diff(&expected, &renderer.readback_pixels().unwrap()),
        0
    );
}

#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn published_annotations_keep_subtrees_helper_geometry_and_atlas_pixels() {
    let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
    let mut view = ViewInstance::new();
    view.show_helpers = true;
    let camera = render_publication::camera(0.0);
    let assets = AssetServer::new();
    let image = assets.images.add(Image::solid_color([255, 0, 255, 255]));
    let atlas = assets.textures.add(Texture::new_2d(None, image));
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    let parent = scene.create_node();
    let mesh = scene.spawn_box(
        0.75,
        0.75,
        0.75,
        UnlitMaterial::new(Vec4::splat(0.45)),
        &assets,
    );
    scene.attach(mesh, parent);
    scene.edit_node(parent).set_position(0.0, 0.8, 0.0);
    let frame_time = FrameTime::default();
    let ordinary = |renderer: &mut Renderer, scene: &mut Scene, view: &mut ViewInstance| {
        renderer
            .begin_view(&scene.publish_frame(), view, &camera, &assets, frame_time)
            .unwrap()
            .render_with_output()
            .unwrap();
        renderer.readback_pixels().unwrap()
    };
    let plain = ordinary(&mut renderer, &mut scene, &mut view);
    scene.outline.enabled = true;
    scene.outline.targets.push(parent);
    let selected = ordinary(&mut renderer, &mut scene, &mut view);
    scene.replace_helper_batches(vec![helper_test_batch()]);
    let with_helpers = ordinary(&mut renderer, &mut scene, &mut view);
    scene.replace_world_marker_batches(vec![WorldMarkerBatch {
        atlas: Some(atlas),
        markers: vec![WorldMarker::new(
            3,
            Vec3::new(1.1, -0.7, 0.2),
            Vec2::splat(20.0),
        )],
        ..Default::default()
    }]);
    let annotated = ordinary(&mut renderer, &mut scene, &mut view);
    let delta = |a: &[u8], b: &[u8]| {
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    };
    for (label, a, b) in [
        ("outline", &plain, &selected),
        ("helpers", &selected, &with_helpers),
        ("atlas", &with_helpers, &annotated),
    ] {
        let count = delta(a, b);
        eprintln!("{label}: {count} changed pixels");
        assert!(count > 0, "{label} must contribute to the reference");
    }
    let mut producer = OwnedViewExtractor::default();
    producer.enable_scene_stream();
    let frame = scene.publish_frame();
    let packet = producer
        .capture(&frame, &camera, &assets, frame_time)
        .unwrap();
    let mut batch_view = ViewInstance::new();
    batch_view.show_helpers = true;
    let mut batch = renderer
        .extract_views(&frame, [(&mut batch_view, &camera)], &assets, frame_time)
        .unwrap();
    drop(frame);
    assets
        .images
        .insert_ready(image, Image::solid_color([0, 255, 255, 255]));
    scene.outline.targets.clear();
    scene.edit_helper_batches(|batches| batches[0].enabled = false);
    scene.edit_world_marker_batches(|batches| batches[0].markers.clear());
    let output = batch.take_view(0).unwrap().render_with_output().unwrap();
    assert_eq!(
        delta(&annotated, &batch.readback_output(output).unwrap().unwrap()),
        0
    );
    drop(batch);
    renderer
        .begin_snapshot_view(&mut view, packet)
        .unwrap()
        .render_with_output()
        .unwrap();
    assert_eq!(delta(&annotated, &renderer.readback_pixels().unwrap()), 0);
    assert_eq!(
        delta(&plain, &ordinary(&mut renderer, &mut scene, &mut view)),
        0
    );
}
