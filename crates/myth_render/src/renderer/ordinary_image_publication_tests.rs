#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn ordinary_meshes_freeze_their_sampled_image_and_descriptor_at_begin() {
    for mode in [GpuDrivenMode::Off, GpuDrivenMode::Required] {
        check_ordinary_mesh_image_publication(mode);
    }
}

fn check_ordinary_mesh_image_publication(mode: GpuDrivenMode) {
    let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, mode);
    if mode == GpuDrivenMode::Required
        && !renderer
            .gpu_driven_capabilities()
            .is_some_and(GpuDrivenCapabilities::supports_indirect_primitives)
    {
        return;
    }
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    scene.environment.set_ambient_light(Vec3::splat(0.8));
    let assets = AssetServer::new();
    let root = scene.add_node(Node::new());
    let pair = Pair::spawn(
        &mut scene,
        &assets,
        root,
        Geometry::new_box(1.1, 0.92, 0.5),
        [[225, 22, 78, 255], [91, 47, 195, 255]],
    );
    let ready = |color| {
        Image::new_dynamic(
            4,
            4,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            pixels([color, color]),
        )
    };
    let green = [[25, 235, 61, 255], [15, 123, 29, 255]];
    let blue = assets.images.add(ready([0, 38, 240, 255]));
    let pending = assets.images.reserve();
    let alternate = assets
        .textures
        .add(texture(blue, wgpu::FilterMode::Nearest));
    let eye = camera(0.0);
    let mut view = ViewInstance::new();
    let mut frames = Vec::new();
    for tick in 0..12 {
        if tick == 5 {
            assets
                .textures
                .insert_ready(pair.texture, texture(pending, wgpu::FilterMode::Nearest));
        }
        if tick == 9 {
            assets
                .materials
                .get(pair.material)
                .unwrap()
                .as_physical()
                .unwrap()
                .set_map(Some(alternate));
        }
        let frame = scene.publish_frame();
        let attempt = renderer
            .begin_view(
                &frame,
                &mut view,
                &eye,
                &assets,
                FrameTime {
                    frame_count: tick,
                    ..Default::default()
                },
            )
            .unwrap();
        match tick {
            1 => {
                assets
                    .images
                    .update_dynamic_data(pair.image, &pixels(green))
                    .unwrap();
            }
            3 => {
                assets
                    .textures
                    .insert_ready(pair.texture, texture(blue, wgpu::FilterMode::Nearest));
            }
            6 => {
                assets
                    .images
                    .insert_ready(pending, ready([251, 170, 5, 255]));
            }
            8 => {
                assets
                    .images
                    .update_dynamic_data(blue, &pixels(green))
                    .unwrap();
            }
            10 => {
                assets
                    .images
                    .update_dynamic_data(blue, &pixels([[249, 32, 75, 255]; 2]))
                    .unwrap();
            }
            _ => {}
        }
        assert!(attempt.render_with_output().is_some());
        if mode == GpuDrivenMode::Required && tick == 0 {
            assert!(
                renderer
                    .latest_rdg_diagnostics()
                    .unwrap()
                    .mesh_submissions()
                    .gpu_indexed_indirect_draws
                    > 0
            );
        }
        frames.push(renderer.readback_pixels().unwrap());
    }
    let diffs = |pairs: [(usize, usize); 4]| pairs.map(|(a, b)| diff(&frames[a], &frames[b]));
    let published = diffs([(0, 1), (2, 3), (5, 6), (9, 10)]);
    let advanced = diffs([(0, 2), (2, 4), (5, 7), (9, 11)]);
    let next_frame = diffs([(1, 2), (3, 4), (6, 7), (10, 11)]);
    eprintln!(
        "ORDINARY_IMAGES mode={mode:?} published={published:?} advanced={advanced:?} next_frame={next_frame:?}"
    );
    assert!(advanced.iter().all(|&count| count > 128));
    assert_eq!(published, [0; 4]);
    assert_eq!(next_frame, advanced);
    assert_eq!(
        diff(&frames[7], &frames[8]),
        0,
        "editing an unrelated image must preserve this view"
    );
}
