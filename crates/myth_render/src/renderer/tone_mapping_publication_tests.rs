mod tone_mapping_publication {
    use super::render_publication::{camera, diff};
    use super::*;
    use myth_assets::ImageHandle;
    use myth_scene::{CameraSample, SceneFrame};

    fn lut_image(color: [u8; 4]) -> Image {
        Image::new_dynamic(
            2,
            2,
            2,
            ImageDimension::D3,
            PixelFormat::Rgba8Unorm,
            color.repeat(8),
        )
    }

    fn lut_texture(image: ImageHandle) -> Texture {
        let mut texture = Texture::new_3d(None, image);
        texture.color_space = ColorSpace::Linear;
        texture
    }

    fn scene() -> Scene {
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        scene
            .background
            .set_gradient_colors(Vec4::ONE, Vec4::new(0.05, 0.1, 0.25, 1.0));
        scene
    }

    fn live_color(
        renderer: &mut Renderer,
        frame: &SceneFrame<'_>,
        eye: &CameraSample,
        assets: &AssetServer,
    ) -> Vec<u8> {
        renderer
            .begin_view(
                frame,
                &mut ViewInstance::new(),
                eye,
                assets,
                FrameTime::default(),
            )
            .unwrap()
            .render_with_output()
            .expect("view submitted");
        renderer.readback_pixels().unwrap()
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn tone_mapping_lut_freezes_selected_pixels_for_detached_owned_and_batched_views() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let eye = camera(0.0);
        let time = FrameTime::default();
        let mut scene = scene();
        let base = live_color(&mut renderer, &scene.publish_frame(), &eye, &assets);
        let image = assets.images.add(lut_image([255, 0, 0, 255]));
        let lut = assets.textures.add(lut_texture(image));
        scene.tone_mapping.set_lut_texture(Some(lut));
        let frame = scene.publish_frame();
        let red = live_color(&mut renderer, &frame, &eye, &assets);
        assert_ne!(&red[..4], &base[..4], "valid LUT grades the image");

        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();
        let packet = producer.capture(&frame, &eye, &assets, time).unwrap();
        let mut detached = ViewInstance::new();
        let pending = renderer
            .extract_view(&frame, &mut detached, &eye, &assets, time)
            .unwrap();
        assets
            .images
            .update_dynamic_data(image, &[0, 255, 0, 255].repeat(8))
            .unwrap();
        pending
            .render_with_output()
            .expect("detached view submitted");
        assert_eq!(diff(&renderer.readback_pixels().unwrap(), &red), 0);
        let green = live_color(&mut renderer, &frame, &eye, &assets);
        assert!(
            green
                .chunks_exact(4)
                .all(|p| p[1] > 230 && p[0] < 25 && p[2] < 25),
            "updated LUT grades the entire frame green"
        );

        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let mut batch = renderer
            .extract_views(&frame, views.iter_mut().zip([&eye; 2]), &assets, time)
            .unwrap();
        assets.textures.remove(lut).unwrap();
        assets.images.remove(image).unwrap();
        for i in [1, 0] {
            let output = batch
                .take_view(i)
                .unwrap()
                .render_with_output()
                .expect("batch view submitted");
            assert_eq!(
                diff(&batch.readback_output(output).unwrap().unwrap(), &green),
                0
            );
        }
        drop(batch);
        assert_eq!(
            diff(&live_color(&mut renderer, &frame, &eye, &assets), &base),
            0,
            "ordinary view sees deletion"
        );
        renderer
            .begin_snapshot_view(&mut ViewInstance::new(), packet)
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_eq!(
            diff(&renderer.readback_pixels().unwrap(), &red),
            0,
            "old packet rendered after both generations"
        );
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn tone_mapping_lut_uses_base_color_for_pending_invalid_and_drifted_versions() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let eye = camera(0.0);
        let time = FrameTime::default();
        let mut scene = scene();
        let base = live_color(&mut renderer, &scene.publish_frame(), &eye, &assets);
        let image = assets.images.reserve();
        let lut = assets.textures.add(lut_texture(image));
        scene.tone_mapping.set_lut_texture(Some(lut));
        let frame = scene.publish_frame();
        let mut view = ViewInstance::new();

        let pending = renderer
            .extract_view(&frame, &mut view, &eye, &assets, time)
            .unwrap();
        assets
            .images
            .insert_ready(image, lut_image([0, 255, 0, 255]));
        pending.render_with_output().unwrap();
        assert_eq!(
            diff(&renderer.readback_pixels().unwrap(), &base),
            0,
            "pending selection stays pending"
        );
        let green = live_color(&mut renderer, &frame, &eye, &assets);
        assert_ne!(&green[..4], &base[..4]);

        let next_image = assets.images.add(lut_image([255, 0, 255, 255]));
        renderer
            .begin_view(&frame, &mut view, &eye, &assets, time)
            .unwrap()
            .add_custom_pass(HookStage::BeforePostProcess, |_, cursor| {
                assets
                    .textures
                    .update(lut, lut_texture(next_image))
                    .unwrap();
                cursor
            })
            .render_with_output()
            .expect("drifted LUT must still submit a base-color frame");
        assert_eq!(
            diff(&renderer.readback_pixels().unwrap(), &base),
            0,
            "no stale or newer LUT bound after plan drift"
        );
        let magenta = live_color(&mut renderer, &frame, &eye, &assets);
        assert_ne!(&magenta[..4], &base[..4]);
        assert_ne!(
            &magenta[..4],
            &green[..4],
            "next graph selects the replacement"
        );

        let invalid = Texture::new_2d(None, next_image);
        let pending = renderer
            .begin_view(&frame, &mut view, &eye, &assets, time)
            .unwrap();
        assets.textures.update(lut, invalid).unwrap();
        pending.render_with_output().unwrap();
        assert_eq!(
            diff(&renderer.readback_pixels().unwrap(), &base),
            0,
            "ordinary graph rejects a mismatched view dimension"
        );
        renderer
            .extract_view(&frame, &mut view, &eye, &assets, time)
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_eq!(
            diff(&renderer.readback_pixels().unwrap(), &base),
            0,
            "detached invalid LUT uses the same fallback"
        );
    }
}
