#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn taa_publications_match_submitted_jitter_and_static_edge_coverage() {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Path {
        Ordinary,
        Detached,
        Batch,
        Owned,
    }
    fn submit<'a>(
        attempt: ExtractedView<'a>,
        cancel: bool,
        depth: &'a wgpu::Buffer,
    ) -> Option<ViewOutput> {
        if cancel {
            assert!(attempt.render_with_acquire_timeout().is_none());
            None
        } else {
            attempt
                .add_custom_pass(HookStage::BeforePostProcess, read_depth(depth))
                .render_with_output()
        }
    }

    let run = |path: Path, dynamic: bool| {
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        let edge = scene.spawn_box(
            1.43,
            1.71,
            0.5,
            PhysicalMaterial::new(Vec4::ONE).with_emissive(Vec3::new(0.9, 0.5, 0.18), 2.0),
            &assets,
        );
        scene
            .edit_node(edge)
            .set_rotation(glam::Quat::from_rotation_z(0.36));
        if dynamic {
            // Identical visible geometry, but the scene no longer qualifies as stationary.
            let animated = scene.create_node();
            scene.set_morph_weights(animated, vec![0.5]);
        }
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let depth = depth_buffer(&renderer);
        let device = renderer.device().unwrap().clone();
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let eyes = [camera(0.0), camera(0.65)];
        for view in &mut views {
            // The producer never sees this override; the receiver owns the jitter sequence.
            view.camera_settings.aa_mode =
                Some(AntiAliasingMode::TAA(myth_resources::TaaSettings {
                    feedback_weight: 0.55,
                    sharpen_intensity: 0.0,
                }));
        }
        let mut producer = OwnedViewExtractor::default();
        producer.enable_scene_stream();
        let mut frames = Vec::new();
        for tick in 0..17 {
            let mut eyes = eyes;
            let canceled = |i| i == 1 && tick == 11;
            let skipped = |i| i == 1 && tick == 12;
            if tick == 11 {
                let mut moved = camera(1.6);
                moved.source_id = eyes[1].source_id;
                eyes[1] = moved;
            } else if tick == 15 {
                scene.edit_node(edge).set_position(0.13, 0.04, 0.0);
            }
            let before = views.each_ref().map(|view| view.submission_serial());
            let frame = scene.publish_frame();
            let time = FrameTime {
                frame_count: tick,
                ..Default::default()
            };
            let mut outputs = [None, None];
            match path {
                Path::Batch => {
                    let mut batch = renderer
                        .extract_views(&frame, views.iter_mut().zip(&eyes), &assets, time)
                        .unwrap();
                    drop(frame);
                    for i in [1, 0] {
                        if !skipped(i)
                            && let Some(output) =
                                submit(batch.take_view(i).unwrap(), canceled(i), &depth)
                        {
                            outputs[i] = Some((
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
                    for (i, packet) in packets.into_iter().enumerate().rev() {
                        if !skipped(i)
                            && submit(
                                renderer.begin_snapshot_view(&mut views[i], packet).unwrap(),
                                canceled(i),
                                &depth,
                            )
                            .is_some()
                        {
                            outputs[i] = Some((
                                renderer.readback_pixels().unwrap(),
                                read_buffer(&device, &depth),
                            ));
                        }
                    }
                }
                Path::Ordinary | Path::Detached => {
                    for i in [1, 0] {
                        if skipped(i) || (path == Path::Ordinary && canceled(i)) {
                            continue;
                        }
                        let submitted = if path == Path::Ordinary {
                            renderer
                                .begin_view(&frame, &mut views[i], &eyes[i], &assets, time)
                                .unwrap()
                                .add_custom_pass(HookStage::BeforePostProcess, read_depth(&depth))
                                .render_with_output()
                                .is_some()
                        } else {
                            submit(
                                renderer
                                    .extract_view(&frame, &mut views[i], &eyes[i], &assets, time)
                                    .unwrap(),
                                canceled(i),
                                &depth,
                            )
                            .is_some()
                        };
                        if submitted {
                            outputs[i] = Some((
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
                    before[i] + u64::from(!canceled(i) && !skipped(i))
                );
            }
            assert!(execution_contains_pass(
                renderer.context.as_ref().unwrap(),
                "TAA_Resolve"
            ));
            frames.push(outputs);
        }
        frames
    };
    let reference = run(Path::Ordinary, false);
    let dynamic = run(Path::Ordinary, true);
    for tick in [0, 1, 8] {
        assert_eq!(
            reference[tick], dynamic[tick],
            "before the static warmup at {tick}"
        );
    }
    let coverage = changed_pixels(
        &reference[14][0].as_ref().unwrap().0,
        &dynamic[14][0].as_ref().unwrap().0,
    );
    assert!(
        coverage > 0,
        "the stationary edge must exercise progressive coverage"
    );
    eprintln!("TAA static coverage changed {coverage} pixels after warmup");
    for path in [Path::Detached, Path::Batch, Path::Owned] {
        let actual = run(path, false);
        for (tick, (actual, expected)) in actual.iter().zip(&reference).enumerate() {
            for i in 0..2 {
                match (&actual[i], &expected[i]) {
                    (Some((a, z)), Some((b, w))) => {
                        assert_eq!(
                            changed_pixels(a, b),
                            0,
                            "{path:?} tick={tick} view={i} TAA color"
                        );
                        assert_eq!(
                            changed_pixels(z, w),
                            0,
                            "{path:?} tick={tick} view={i} depth"
                        );
                    }
                    (None, None) => {}
                    _ => panic!("{path:?} tick={tick} view={i} output mismatch"),
                }
            }
        }
    }
}
