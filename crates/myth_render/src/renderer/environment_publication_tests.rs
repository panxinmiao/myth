#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn published_environment_freezes_ibl_moon_and_star_images_through_submission() {
    use myth_resources::image::ColorSpace;
    use myth_scene::background::ProceduralSkyParams;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Path {
        Reference,
        Ordinary,
        Detached,
        Batch,
        Owned,
    }
    let run = |path: Path, procedural: bool| {
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.environment.set_ambient_light(Vec3::ZERO);
        scene.environment.set_base_cube_size(16);
        scene.environment.set_pmrem_size(8);
        let first = assets
            .create_dynamic_texture(
                "panorama or stars",
                2,
                1,
                vec![255; 8],
                ColorSpace::Linear,
                false,
            )
            .unwrap();
        let second = assets
            .create_dynamic_texture("moon", 2, 1, vec![255; 8], ColorSpace::Linear, false)
            .unwrap();
        if procedural {
            let mut sky = ProceduralSkyParams::default();
            sky.sun_direction = Vec3::new(0.0, -0.8, 0.6);
            sky.moon_direction = Vec3::new(0.0, 0.15, -1.0).normalize();
            sky.moon_disk_size = 16.0;
            sky.moon_intensity = 0.7;
            sky.star_intensity = 1.0;
            sky.set_starbox_texture(Some(first.into()));
            sky.set_moon_albedo_texture(Some(second.into()));
            scene.background.set_mode(BackgroundMode::Procedural(sky));
            let receiver =
                scene.spawn_box(0.8, 0.8, 0.35, PhysicalMaterial::new(Vec4::ONE), &assets);
            scene.edit_node(receiver).set_position(-1.0, -0.7, 0.0);
        } else {
            scene.environment.set_env_map(Some(first));
            scene.spawn_box(
                2.0,
                2.0,
                1.0,
                PhysicalMaterial::new(Vec4::ONE).with_roughness(0.25),
                &assets,
            );
            // An ordinary material sharing the panorama must see the same
            // pixel generation as the lighting conversion in this graph.
            let shared = scene.spawn_box(
                0.55,
                0.55,
                0.3,
                PhysicalMaterial::new(Vec4::ONE).with_map(first),
                &assets,
            );
            scene.edit_node(shared).set_position(1.45, 0.0, 0.0);
        }
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let eye = camera(0.0);
        let mut view = ViewInstance::new();
        let mut extractor = OwnedViewExtractor::default();
        extractor.enable_scene_stream();
        let mut frames = Vec::new();
        let scene_id = scene.id();
        let red = [210, 9, 5, 255];
        let blue = [6, 28, 222, 255];
        let green = [7, 215, 13, 255];
        let upload = |a: [u8; 4], b: [u8; 4]| {
            assets.update_dynamic_texture(first, &a.repeat(2)).unwrap();
            assets.update_dynamic_texture(second, &b.repeat(2)).unwrap();
        };
        for (tick, (a, b)) in [(red, blue), (green, blue), (green, red)]
            .into_iter()
            .enumerate()
        {
            upload(a, b);
            let frame = scene.publish_frame();
            let time = FrameTime {
                frame_count: tick as u64,
                ..Default::default()
            };
            match path {
                Path::Reference | Path::Ordinary => {
                    let pending = renderer
                        .begin_view(&frame, &mut view, &eye, &assets, time)
                        .unwrap();
                    if path == Path::Ordinary {
                        upload(blue, green);
                    }
                    pending.render_with_output().unwrap();
                }
                Path::Detached => {
                    let pending = renderer
                        .extract_view(&frame, &mut view, &eye, &assets, time)
                        .unwrap();
                    drop(frame);
                    upload(blue, green);
                    pending.render_with_output().unwrap();
                }
                Path::Batch => {
                    let mut batch = renderer
                        .extract_views(&frame, [(&mut view, &eye)], &assets, time)
                        .unwrap();
                    drop(frame);
                    upload(blue, green);
                    batch.take_view(0).unwrap().render_with_output().unwrap();
                }
                Path::Owned => {
                    let packet = extractor.capture(&frame, &eye, &assets, time).unwrap();
                    drop(frame);
                    upload(blue, green);
                    renderer
                        .begin_snapshot_view(&mut view, packet)
                        .unwrap()
                        .render_with_output()
                        .unwrap();
                }
            }
            assert_eq!(
                renderer.published_environment_max_mip_level(scene_id),
                Some(3.0),
                "{path:?} procedural={procedural} tick={tick} PMREM"
            );
            frames.push(renderer.readback_pixels().unwrap());
        }
        frames
    };
    for procedural in [false, true] {
        let reference = run(Path::Reference, procedural);
        let main = changed_pixels(&reference[0], &reference[1]);
        let moon = changed_pixels(&reference[1], &reference[2]);
        assert!(
            main > 0,
            "the {} must affect pixels",
            if procedural { "stars" } else { "IBL lighting" }
        );
        assert_eq!(
            moon != 0,
            procedural,
            "only procedural sky samples the moon texture"
        );
        eprintln!(
            "ENV publication procedural={procedural} source_changed={main} moon_changed={moon}"
        );
        for path in [Path::Ordinary, Path::Detached, Path::Batch, Path::Owned] {
            let actual = run(path, procedural);
            for (tick, (a, b)) in actual.iter().zip(&reference).enumerate() {
                assert_eq!(
                    changed_pixels(a, b),
                    0,
                    "{path:?} procedural={procedural} tick={tick} color"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn pending_cube_and_cancelled_bake_keep_the_last_submitted_environment() {
    use myth_resources::image::{ImageDimension, PixelFormat};

    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let scene_id = scene.id();
    scene.bloom.set_enabled(false);
    scene.environment.set_ambient_light(Vec3::ZERO);
    scene.environment.set_base_cube_size(16);
    scene.environment.set_pmrem_size(8);
    scene.spawn_box(2.0, 2.0, 1.0, PhysicalMaterial::new(Vec4::ONE), &assets);
    let red = assets.images.add(Image::solid_color([225, 8, 5, 255]));
    let panorama = assets.textures.add(Texture::new_2d(None, red));
    let blue = assets.images.add(Image::new(
        2,
        2,
        6,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some([7, 17, 225, 255].repeat(24)),
    ));
    let cube = assets.textures.reserve();
    let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
    let mut view = ViewInstance::new();
    let mut extractor = OwnedViewExtractor::default();
    let eye = camera(0.0);
    let mut capture = |scene: &mut Scene| {
        extractor
            .capture(&scene.publish_frame(), &eye, &assets, FrameTime::default())
            .unwrap()
    };
    scene.environment.set_env_map(Some(panorama));
    renderer
        .begin_snapshot_view(&mut view, capture(&mut scene))
        .unwrap()
        .render_with_output()
        .unwrap();
    let red_light = renderer.readback_pixels().unwrap();
    assert_eq!(
        renderer.published_environment_max_mip_level(scene_id),
        Some(3.0)
    );

    scene.environment.set_env_map(Some(cube));
    let pending = capture(&mut scene);
    assets
        .textures
        .insert_ready(cube, Texture::new_cube(None, blue));
    renderer
        .begin_snapshot_view(&mut view, pending)
        .unwrap()
        .render_with_output()
        .unwrap();
    assert_eq!(
        changed_pixels(&red_light, &renderer.readback_pixels().unwrap()),
        0,
        "a texture that finished loading after capture cannot replace the published PMREM"
    );

    scene.environment.set_pmrem_size(16);
    let serial = view.submission_serial();
    assert!(
        renderer
            .begin_snapshot_view(&mut view, capture(&mut scene))
            .unwrap()
            .render_with_acquire_timeout()
            .is_none()
    );
    assert_eq!(view.submission_serial(), serial);
    assert_eq!(
        renderer.published_environment_max_mip_level(scene_id),
        Some(3.0)
    );
    renderer
        .begin_snapshot_view(&mut view, capture(&mut scene))
        .unwrap()
        .render_with_output()
        .unwrap();
    assert_eq!(
        renderer.published_environment_max_mip_level(scene_id),
        Some(4.0)
    );
    assert!(changed_pixels(&red_light, &renderer.readback_pixels().unwrap()) > 0);
}
