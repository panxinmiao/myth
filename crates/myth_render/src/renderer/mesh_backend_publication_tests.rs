#[test]
fn default_owned_extractor_shares_unchanged_rows_without_an_opt_in() {
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let node = scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(Vec4::ONE), &assets);
    let mut producer = OwnedViewExtractor::default();
    producer.profile_capture(true);
    let sample = camera(0.0);
    let mut packets = Vec::new();
    for step in 0..3 {
        if step == 2 {
            scene.edit_node(node).set_position(0.4, 0.0, 0.0);
        }
        let frame = scene.publish_frame();
        packets.push(producer.capture(&frame, &sample, &assets, FrameTime::default()).unwrap());
        let work = producer.last_capture_profile().unwrap();
        assert_eq!(work.rebuilt_rows, u32::from(step == 0));
        assert_eq!(work.rebuild_reason.is_some(), step == 0);
    }
}

#[test]
#[ignore = "requires a native GPU with indirect draws"]
fn published_meshes_use_the_receivers_indirect_submission() {
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    let geometry = assets.geometries.add(Geometry::new_box(1.2, 0.8, 0.4));
    let material = assets
        .materials
        .add(UnlitMaterial::new(Vec4::new(0.95, 0.47, 0.18, 1.0)));
    let node = scene.add_mesh(Mesh::new(geometry, material));
    let eyes = [camera(0.0), camera(0.62)];
    let make = |mode| init_headless_gpu_renderer(RenderPath::HighFidelity, mode);
    let mut cpu = make(GpuDrivenMode::Off);
    let mut receivers = std::array::from_fn::<_, 3, _>(|_| make(GpuDrivenMode::Required));
    if !receivers[0]
        .gpu_driven_capabilities()
        .is_some_and(GpuDrivenCapabilities::supports_indirect_primitives)
    {
        eprintln!("indirect primitives unavailable on this adapter");
        return;
    }
    let mut cpu_views = eyes.map(|_| ViewInstance::new());
    let mut views = receivers
        .each_ref()
        .map(|_| eyes.map(|_| ViewInstance::new()));
    let mut producer = OwnedViewExtractor::default();
    producer.enable_scene_stream();
    let mut previous = Vec::new();
    for tick in 0..4 {
        if tick == 1 {
            scene.edit_node(node).set_position(0.4, -0.15, 0.0);
        }
        let frame = scene.publish_frame();
        for i in [1, 0] {
            if tick == 1 && i == 1 {
                continue;
            }
            let time = FrameTime {
                frame_count: tick,
                ..Default::default()
            };
            assert!(
                cpu.begin_view(&frame, &mut cpu_views[i], &eyes[i], &assets, time)
                    .unwrap()
                    .render_with_output()
                    .is_some()
            );
            let expected = cpu.readback_pixels().unwrap();
            let mut packet = Some(producer.capture(&frame, &eyes[i], &assets, time).unwrap());
            for (path, (renderer, views)) in receivers.iter_mut().zip(&mut views).enumerate() {
                let view = &mut views[i];
                let receipt = match path {
                    0 => renderer
                        .extract_view(&frame, view, &eyes[i], &assets, time)
                        .unwrap()
                        .render_with_output(),
                    1 => renderer
                        .extract_views(&frame, [(view, &eyes[i])], &assets, time)
                        .unwrap()
                        .next_view()
                        .unwrap()
                        .render_with_output(),
                    _ => {
                        if tick == 2 && i == 0 {
                            assets
                                .geometries
                                .insert_ready(geometry, Geometry::new_box(0.48, 1.61, 0.2));
                        }
                        renderer
                            .begin_snapshot_view(view, packet.take().unwrap())
                            .unwrap()
                            .render_with_output()
                    }
                };
                let diag = renderer.latest_rdg_diagnostics().unwrap();
                assert!(receipt.is_some(), "path={path} tick={tick}: {diag:?}");
                assert_eq!(
                    diag.scene_submission_family(RdgSceneSubmissionFamily::MainPrepass)
                        .live_backend(),
                    RdgSceneSubmissionBackend::GpuDriven,
                    "path={path} tick={tick}"
                );
                assert!(diag.mesh_submissions().gpu_indexed_indirect_draws > 0);
                assert_eq!(
                    diff(&expected, &renderer.readback_pixels().unwrap()),
                    0,
                    "path={path} tick={tick} eye={i}"
                );
            }
            if i == 0 {
                if tick == 1 || tick == 3 {
                    let changed = diff(&expected, &previous);
                    assert!(changed > 100);
                    eprintln!("INDIRECT_VIEW tick={tick} changed_pixels={changed}");
                }
                previous = expected;
            }
        }
    }
}

#[cfg(feature = "debug_view")]
#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn published_debug_views_resolve_material_and_depth_on_the_receiver() {
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.spawn_box(
        1.4,
        1.0,
        0.7,
        PhysicalMaterial::new(Vec4::new(0.19, 0.82, 0.31, 1.0)),
        &assets,
    );
    let frame = scene.publish_frame();
    let mut eye = camera(0.0);
    eye.debug_view.mode = DebugViewMode::Albedo;
    let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
    let mut reference = make();
    let mut receiver = make();
    let mut live = ViewInstance::new();
    let mut views = [
        ViewInstance::new(),
        ViewInstance::new(),
        ViewInstance::new(),
    ];
    let mut producer = OwnedViewExtractor::default();
    let mut previous = Vec::new();
    for (step, mode) in [
        None,
        Some(DebugViewMode::Depth),
        Some(DebugViewMode::None),
        None,
    ]
    .into_iter()
    .enumerate()
    {
        let time = FrameTime {
            frame_count: step as u64,
            ..Default::default()
        };
        let packet = producer.capture(&frame, &eye, &assets, time).unwrap();
        for renderer in [&mut reference, &mut receiver] {
            if let Some(mode) = mode {
                renderer.set_debug_view_mode(mode);
            } else {
                renderer.clear_debug_view_mode_override();
            }
        }
        assert!(
            reference
                .begin_view(&frame, &mut live, &eye, &assets, time)
                .unwrap()
                .render_with_output()
                .is_some()
        );
        let expected = reference.readback_pixels().unwrap();
        for (path, view) in views.iter_mut().enumerate().take(2) {
            let receipt = if path == 0 {
                receiver
                    .extract_view(&frame, view, &eye, &assets, time)
                    .unwrap()
                    .render_with_output()
            } else {
                receiver
                    .extract_views(&frame, [(view, &eye)], &assets, time)
                    .unwrap()
                    .next_view()
                    .unwrap()
                    .render_with_output()
            };
            assert!(receipt.is_some());
            assert_eq!(diff(&expected, &receiver.readback_pixels().unwrap()), 0);
        }
        assert!(
            receiver
                .begin_snapshot_view(&mut views[2], packet)
                .unwrap()
                .render_with_output()
                .is_some()
        );
        assert_eq!(diff(&expected, &receiver.readback_pixels().unwrap()), 0);
        if !previous.is_empty() {
            let changed = diff(&expected, &previous);
            assert!(
                changed > 100,
                "debug override {mode:?} changed {changed} pixels"
            );
            eprintln!("PUBLISHED_DEBUG step={step} changed_pixels={changed}");
        }
        previous = expected;
    }
}

#[test]
#[ignore = "requires a native GPU with indirect draws"]
fn old_world_replay_keeps_mesh_residency_on_the_receivers_clock() {
    use crate::graph::gpu_scene::GPU_SCENE_DOMAIN_IDLE_TTL_SECONDS;

    let mut renderer = init_headless_basic_forward_gpu_renderer(GpuDrivenMode::Required);
    assert!(
        renderer
            .gpu_driven_capabilities()
            .unwrap()
            .supports_indirect_primitives()
    );
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(Vec4::ONE), &assets);
    let eye = camera(0.0);
    let mut view = ViewInstance::new();
    let mut extractor = OwnedViewExtractor::default();
    let mut publish = |time| {
        extractor
            .extract_world(
                &scene.publish_frame(),
                &assets,
                FrameTime {
                    time,
                    ..Default::default()
                },
            )
            .unwrap()
    };
    let old = publish(1_000_000.0);
    let newer = publish(1_000_000.25);
    let started_at = renderer
        .context
        .as_ref()
        .unwrap()
        .residency_epoch
        .elapsed()
        .as_secs_f64();
    renderer
        .begin_snapshot_view(&mut view, old.view(&eye))
        .unwrap()
        .render();
    let state = renderer.context.as_ref().unwrap();
    assert!(renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
    assert!(state.gpu_scene.recipe_stats().retained_bytes > 0);

    renderer.set_gpu_driven_mode(GpuDrivenMode::Off);
    drop(
        renderer
            .begin_snapshot_view(&mut view, newer.view(&eye))
            .unwrap(),
    );
    drop(
        renderer
            .begin_snapshot_view(&mut view, old.view(&eye))
            .unwrap(),
    );
    assert_eq!(view.submission_serial(), 1);
    let state = renderer.context.as_mut().unwrap();
    let now = state.residency_epoch.elapsed().as_secs_f64();
    assert!(now >= started_at);
    if now - started_at < GPU_SCENE_DOMAIN_IDLE_TTL_SECONDS {
        assert!(state.gpu_scene.recipe_stats().retained_bytes > 0);
    }
    // Advance the actual eviction pass by a full idle interval on the receiving clock.
    // The million-second world timestamp would prevent this eviction if it rebased residency.
    state.gpu_scene.maintain_residency(
        &mut state.persistent_buffer_registry,
        now + GPU_SCENE_DOMAIN_IDLE_TTL_SECONDS + 1.0,
    );
    assert_eq!(state.gpu_scene.recipe_stats().retained_bytes, 0);
}
