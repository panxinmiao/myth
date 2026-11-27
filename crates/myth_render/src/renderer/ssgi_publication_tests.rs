#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn ssgi_publications_use_the_last_submitted_view_lighting() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Path {
        Reference,
        Ordinary,
        Detached,
        Batch,
        Owned,
    }
    fn consume<'a>(
        attempt: ExtractedView<'a>,
        cancel: bool,
        depth: &'a wgpu::Buffer,
        id: myth_scene::SceneFrameId,
    ) -> Option<ViewOutput> {
        if cancel {
            assert!(attempt.render_with_acquire_timeout().is_none());
            return None;
        }
        let output = attempt
            .add_custom_pass(HookStage::BeforePostProcess, read_depth(depth))
            .render_with_output()
            .unwrap();
        assert_eq!(output.scene_frame, id);
        Some(output)
    }

    // A bright matte panel faces the gray receiver. With the environment fallback
    // at zero, a cold render cannot inject radiance from the current frame.
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.environment.set_ambient_light(Vec3::splat(0.18));
    scene.ssgi.set_fallback_env_weight(0.0);
    scene.ssgi.set_thickness(0.25);
    scene.ssgi.set_ray_stride(0.03);
    let wall = scene.spawn_box(
        5.0,
        3.5,
        0.15,
        PhysicalMaterial::new(Vec4::splat(0.75)),
        &assets,
    );
    scene.edit_node(wall).set_position(0.0, 0.0, -0.25);
    let emitter = scene.spawn_box(
        1.8,
        2.8,
        0.16,
        PhysicalMaterial::new(Vec4::ONE).with_emissive(Vec3::new(1.0, 0.02, 0.005), 5.0),
        &assets,
    );
    scene
        .edit_node(emitter)
        .set_position(-0.9, 0.0, 0.62)
        .set_rotation(glam::Quat::from_rotation_y(0.95));
    let eyes = [camera(0.0), camera(0.6)];
    let run = |scene: &mut Scene, path: Path, zero: bool| {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let mut depth = depth_buffer(&renderer);
        let device = renderer.device().unwrap().clone();
        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();
        let mut frames = Vec::new();
        for tick in 0..10 {
            if tick == 6 {
                renderer.resize(127, 91);
                depth = depth_buffer(&renderer);
            }
            if tick == 8 || tick == 9 {
                for view in &mut views {
                    view.camera_settings.aa_mode = Some(if tick == 8 {
                        AntiAliasingMode::MSAA(4)
                    } else {
                        AntiAliasingMode::None
                    });
                }
            }
            let intensity = if zero || tick == 5 { 0.0 } else { 4.0 };
            let poison = if intensity == 0.0 { 4.0 } else { 0.0 };
            scene.ssgi.set_enabled(true);
            scene.ssgi.set_intensity(intensity);
            let frame = scene.publish_frame();
            let id = frame.id();
            let time = FrameTime {
                frame_count: tick,
                ..Default::default()
            };
            let before = views.each_ref().map(|view| view.submission_serial());
            let mut result: [Option<ColorAndDepth>; 2] = [None, None];
            let skipped = |i| i == 1 && tick == 3;
            let cancelled = |i| i == 1 && tick == 2;
            match path {
                Path::Batch => {
                    let mut batch = renderer
                        .extract_views(&frame, views.iter_mut().zip(&eyes), &assets, time)
                        .unwrap();
                    drop(frame);
                    scene.ssgi.set_enabled(false);
                    scene.ssgi.set_intensity(poison);
                    for i in [1, 0] {
                        if !skipped(i)
                            && let Some(output) =
                                consume(batch.take_view(i).unwrap(), cancelled(i), &depth, id)
                        {
                            result[i] = Some((
                                batch.readback_output(output).unwrap().unwrap(),
                                read_buffer(&device, &depth),
                            ));
                        }
                    }
                }
                Path::Owned => {
                    let packets = eyes
                        .each_ref()
                        .map(|eye| producer.capture(&frame, eye, &assets, time).unwrap());
                    drop(frame);
                    scene.ssgi.set_enabled(false);
                    scene.ssgi.set_intensity(poison);
                    for (i, packet) in packets.into_iter().enumerate().rev() {
                        if !skipped(i)
                            && consume(
                                renderer.begin_snapshot_view(&mut views[i], packet).unwrap(),
                                cancelled(i),
                                &depth,
                                id,
                            )
                            .is_some()
                        {
                            result[i] = Some((
                                renderer.readback_pixels().unwrap(),
                                read_buffer(&device, &depth),
                            ));
                        }
                    }
                }
                _ => {
                    for i in [1, 0] {
                        if skipped(i) || (cancelled(i) && path == Path::Reference) {
                            continue;
                        }
                        let uniforms = &frame.scene().ssgi.uniforms;
                        let submitted = if path == Path::Detached {
                            let attempt = renderer
                                .extract_view(&frame, &mut views[i], &eyes[i], &assets, time)
                                .unwrap();
                            uniforms.write().ray_params.x = poison;
                            consume(attempt, cancelled(i), &depth, id).is_some()
                        } else {
                            let attempt = renderer
                                .begin_view(&frame, &mut views[i], &eyes[i], &assets, time)
                                .unwrap();
                            if path == Path::Ordinary {
                                uniforms.write().ray_params.x = poison;
                            }
                            if cancelled(i) {
                                drop(attempt);
                                false
                            } else {
                                attempt
                                    .add_custom_pass(
                                        HookStage::BeforePostProcess,
                                        read_depth(&depth),
                                    )
                                    .render_with_output()
                                    .unwrap();
                                true
                            }
                        };
                        if path != Path::Reference {
                            uniforms.write().ray_params.x = intensity;
                        }
                        if submitted {
                            result[i] = Some((
                                renderer.readback_pixels().unwrap(),
                                read_buffer(&device, &depth),
                            ));
                        }
                    }
                }
            }
            for i in 0..2 {
                assert_eq!(
                    views[i].submission_serial(),
                    before[i] + u64::from(!cancelled(i) && !skipped(i)),
                    "{path:?} tick={tick} view={i}"
                );
            }
            let state = renderer.context.as_ref().unwrap();
            assert_eq!(execution_contains_pass(state, "SSGI_Merge"), tick != 8);
            assert_eq!(state.wgpu_ctx.msaa_samples, if tick == 8 { 4 } else { 1 });
            frames.push(result);
        }
        frames
    };
    let dark = run(&mut scene, Path::Reference, true);
    let expected = run(&mut scene, Path::Reference, false);
    for (tick, (actual, zero)) in expected.iter().zip(&dark).enumerate() {
        let (color, depth) = actual[0].as_ref().unwrap();
        let (control, control_depth) = zero[0].as_ref().unwrap();
        assert_eq!(changed_pixels(depth, control_depth), 0);
        let changed = changed_pixels(color, control);
        // The emissive panel is confined to the left side of camera zero.
        let width = if tick < 6 { 128 } else { 127 };
        let receiver: usize = color
            .chunks_exact(width * 4)
            .zip(control.chunks_exact(width * 4))
            .map(|(a, b)| changed_pixels(&a[width.div_ceil(2) * 4..], &b[width.div_ceil(2) * 4..]))
            .sum();
        let second = actual[1]
            .as_ref()
            .zip(zero[1].as_ref())
            .map(|(a, b)| changed_pixels(&a.0, &b.0));
        eprintln!(
            "SSGI tick={tick} history-lit pixels={changed} right-side receiver={receiver} second-view={second:?}"
        );
        if matches!(tick, 0 | 5 | 6 | 8 | 9) {
            assert_eq!(changed, 0, "cold, zero intensity, or MSAA tick {tick}");
        } else {
            assert!(
                receiver > 0,
                "history must illuminate a visible surface at tick {tick}"
            );
            if tick == 4 {
                assert!(
                    second.is_some_and(|pixels| pixels > 0),
                    "resumed second view"
                );
            }
        }
    }
    assert!(
        changed_pixels(
            &expected[1][0].as_ref().unwrap().0,
            &expected[1][1].as_ref().unwrap().0
        ) > 0
    );
    let mut signature = DefaultHasher::new();
    expected.hash(&mut signature);
    eprintln!(
        "SSGI two-view final color/depth sequence {:016x}",
        signature.finish()
    );
    for path in [Path::Detached, Path::Batch, Path::Owned, Path::Ordinary] {
        let actual = run(&mut scene, path, false);
        for (tick, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(a.is_some(), b.is_some());
                if let (Some((color, depth)), Some((expected_color, expected_depth))) = (a, b) {
                    assert_eq!(
                        changed_pixels(color, expected_color),
                        0,
                        "{path:?} tick={tick} view={i} color"
                    );
                    assert_eq!(
                        changed_pixels(depth, expected_depth),
                        0,
                        "{path:?} tick={tick} view={i} depth"
                    );
                }
            }
        }
    }
}
