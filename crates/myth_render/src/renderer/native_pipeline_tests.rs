mod native_pipeline {
    use super::render_publication::{depth_buffer, read_buffer, read_depth};
    use super::skin_publication::{palette_reader, read_joint};
    use super::*;
    use crate::graph::core::RenderGraph;
    use crate::native_pipeline::{NativeFrameMode, NativeFramePipeline};
    use myth_scene::SkeletonKey;
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread::{self, ThreadId};
    use std::time::{Duration, Instant};

    mod fixture {
        include!("native_pipeline_fixture.rs");
    }
    use fixture::{
        PipelineScene, SIZE, cameras, joint_translation, rig_root_translation, views_for_tick,
    };

    const FRAMES: u64 = 8;
    const PROBE_FRAME: u64 = 2;
    const TIMEOUT: Duration = Duration::from_secs(10);

    struct OverlapTap<'a> {
        started: Instant,
        done: &'a Mutex<mpsc::Receiver<(ThreadId, Instant, Instant)>>,
    }

    impl PassNode<'_> for OverlapTap<'_> {
        fn execute(&self, _: &ExecuteContext, _: &mut wgpu::CommandEncoder) {
            let (worker, begin, end) = self
                .done
                .lock()
                .unwrap()
                .recv_timeout(TIMEOUT)
                .expect("world N+1 must finish within the render N graph");
            let render = thread::current().id();
            assert_ne!(worker, render);
            assert!(self.started <= begin && begin < end && end <= Instant::now());
            eprintln!(
                "OVERLAP render={render:?} update={worker:?} render_tick={PROBE_FRAME} update_tick={} update_begin_ns={} update_end_ns={} graph_elapsed_ns={}",
                PROBE_FRAME + 1,
                begin.duration_since(self.started).as_nanos(),
                end.duration_since(self.started).as_nanos(),
                self.started.elapsed().as_nanos()
            );
        }
    }

    /// Rendering the first view releases update 1; an actual scene behavior
    /// then waits until the last view before allowing animation/skinning to finish.
    struct BatchGraphProbe {
        release: mpsc::Sender<()>,
        acknowledged: Mutex<mpsc::Receiver<ThreadId>>,
    }

    struct BatchProbePass<'a>(&'a BatchGraphProbe, usize);

    impl PassNode<'_> for BatchProbePass<'_> {
        fn execute(&self, _: &ExecuteContext, _: &mut wgpu::CommandEncoder) {
            let worker = self
                .0
                .acknowledged
                .lock()
                .unwrap()
                .recv_timeout(TIMEOUT)
                .expect("world update must cross both submitted view graphs");
            let render = thread::current().id();
            assert_ne!(worker, render);
            eprintln!(
                "BATCH_OVERLAP render={render:?} worker={worker:?} tick=0 next=1 view={}",
                self.1
            );
        }
    }

    impl BatchGraphProbe {
        fn depth_hook<'a>(
            &'a self,
            view: usize,
            depth: &'a wgpu::Buffer,
        ) -> impl FnOnce(&mut RenderGraph<'a>, GraphBlackboard) -> GraphBlackboard + 'a {
            move |graph, output| {
                self.release.send(()).unwrap();
                graph.add_pass("Observe_Concurrent_Multiview_Update", |builder| {
                    builder.mark_side_effect();
                    (BatchProbePass(self, view), ())
                });
                read_depth(depth)(graph, output)
            }
        }
    }

    struct Sample {
        tick: u64,
        view: usize,
        serial: u64,
        publication: u64,
        color: Vec<u8>,
        depth: Vec<u8>,
        draws: u32,
        instances: u64,
        poses: Vec<[Mat4; 2]>,
    }

    struct PaletteProbe {
        keys: Vec<SkeletonKey>,
        readers: Vec<(usize, wgpu::ComputePipeline)>,
        publications: Vec<Vec<Mat4>>,
    }

    impl PaletteProbe {
        fn new(device: &wgpu::Device, keys: &[SkeletonKey]) -> Self {
            let representatives = if keys.len() == 1 {
                vec![keys[0]]
            } else {
                vec![keys[0], keys[keys.len() / 2], keys[keys.len() - 1]]
            };
            let joints: &[usize] = if keys.len() == 1 { &[0] } else { &[0, 31] };
            Self {
                keys: representatives,
                readers: joints
                    .iter()
                    .map(|&j| (j, palette_reader(device, j as u32)))
                    .collect(),
                publications: Vec::new(),
            }
        }

        // The authority for history is the published CPU pose of the world tick
        // actually submitted by this view, including after an abandoned attempt.
        fn record(&mut self, scene: &Scene, all_keys: &[SkeletonKey], tick: u64) {
            for (index, &key) in all_keys.iter().enumerate() {
                let pose = scene.skeleton_pool[key].joint_matrices.read()[0];
                let target = if all_keys.len() == 1 {
                    joint_translation(tick)
                } else {
                    rig_root_translation(index, tick)
                };
                assert!(
                    pose.w_axis.truncate().abs_diff_eq(target, 1e-5),
                    "logic-driven root {index} at tick {tick}"
                );
            }
            let mut matrices = Vec::new();
            for &key in &self.keys {
                let pose = scene.skeleton_pool[key].joint_matrices.read();
                matrices.extend(self.readers.iter().map(|(j, _)| pose[*j]));
            }
            if self.readers.len() == 2 {
                let relative: Vec<_> = matrices
                    .chunks_exact(2)
                    .map(|pair| pair[0].inverse() * pair[1])
                    .collect();
                for i in 0..relative.len() {
                    assert!(
                        relative[..i]
                            .iter()
                            .all(|other| !relative[i].abs_diff_eq(*other, 1e-5)),
                        "independent animation phases must differ"
                    );
                }
                if let Some(previous) = self.publications.last() {
                    for (pose, old) in relative.iter().zip(previous.chunks_exact(2)) {
                        assert!(
                            !pose.abs_diff_eq(old[0].inverse() * old[1], 1e-5),
                            "animation must move the joint relative to its own root"
                        );
                    }
                }
            }
            self.publications.push(matrices);
        }

        fn observe(&self, renderer: &Renderer, ticks: [u64; 2]) -> Vec<[Mat4; 2]> {
            let mut actual = Vec::new();
            for &key in &self.keys {
                for (j, reader) in &self.readers {
                    let (poses, ..) = read_joint(renderer, reader, key, None);
                    assert_eq!(
                        poses,
                        ticks.map(|t| self.publications[t as usize][actual.len()]),
                        "GPU {key:?} joint {j} current/previous ticks {ticks:?}"
                    );
                    actual.push(poses);
                }
            }
            actual
        }
    }

    #[derive(Default)]
    struct SubmittedViews {
        last: [Option<u64>; 2],
        serials: [u64; 2],
        samples: Vec<Sample>,
    }

    impl SubmittedViews {
        fn capture(
            &mut self,
            renderer: &Renderer,
            depth: &wgpu::Buffer,
            probe: &PaletteProbe,
            tick: u64,
            view_index: usize,
            output: ViewOutput,
            color: Vec<u8>,
        ) {
            let ticks = [tick, self.last[view_index].unwrap_or(tick)];
            let serial = output.submission_serial;
            let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
            assert!(diagnostics.queue_submitted());
            assert_eq!(diagnostics.render_world().render_item_count(), 1024);
            let mesh = diagnostics.mesh_submissions();
            let draws = mesh.cpu_indexed_draws + mesh.cpu_nonindexed_draws;
            let instances = mesh.cpu_instances;
            assert_eq!((draws, instances), (1024, 1024));
            let poses = probe.observe(renderer, ticks);
            let pixels = (SIZE * SIZE * 4) as usize;
            assert_eq!(color.len(), pixels);
            let pitch = (SIZE * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) as usize;
            let bytes = read_buffer(renderer.device().unwrap(), depth);
            let depth: Vec<_> = bytes
                .chunks_exact(pitch)
                .flat_map(|row| &row[..(SIZE * 4) as usize])
                .copied()
                .collect();
            assert_eq!(depth.len(), pixels);
            self.samples.push(Sample {
                tick,
                view: view_index,
                serial,
                publication: output.scene_frame.publication(),
                color,
                depth,
                draws,
                instances,
                poses,
            });
            self.last[view_index] = Some(tick);
            self.serials[view_index] += 1;
            assert_eq!(serial, self.serials[view_index]);
        }
    }

    fn run(mode: NativeFrameMode, mut world: PipelineScene, batched: bool) -> Vec<Sample> {
        let mut renderer = Renderer::new(
            RendererInitConfig::default(),
            RendererSettings {
                path: RenderPath::HighFidelity,
                gpu_driven: GpuDrivenMode::Off,
                ..Default::default()
            },
        );
        pollster::block_on(renderer.init_headless(SIZE, SIZE, None)).unwrap();
        let adapter = renderer.wgpu_ctx().unwrap().adapter_info().unwrap();
        assert_eq!(adapter.backend, wgpu::Backend::Vulkan);
        let entry = if batched { "BATCH" } else { "NATIVE" };
        eprintln!(
            "{entry}_GPU mode={mode:?} adapter={:?} backend={:?}",
            adapter.name, adapter.backend
        );
        let tap = depth_buffer(&renderer);
        let rigs = world.skeletons.len();
        #[cfg(feature = "parallel_transforms")]
        let transform_mode = world.scene.parallel_world_transforms;
        #[cfg(feature = "parallel_transforms")]
        let transform_pool = transform_mode.then(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap()
        });
        #[cfg(feature = "parallel_transforms")]
        let mut transform_jobs = 0;
        world.update(0);
        let animated = if rigs == 1 { 0 } else { rigs };
        assert_eq!(world.scene.logic_instances().len(), animated);
        assert_eq!(world.scene.animation_mixers.len(), animated);
        let mut palettes = PaletteProbe::new(renderer.device().unwrap(), &world.skeletons);
        eprintln!(
            "{entry}_ANIMATION mode={mode:?} rigs={rigs} logic={animated} mixers={animated} sampled_rigs={} joints_per_rig={}",
            palettes.keys.len(),
            palettes.readers.len()
        );
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let cameras = cameras();
        let mut submitted = SubmittedViews::default();
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel();
        let done = Mutex::new(done_rx);
        let probe = mode == NativeFrameMode::Pipelined && !batched;
        let batch_probe = mode == NativeFrameMode::Pipelined && batched;
        let (render_tx, render_rx) = mpsc::channel::<()>();
        let (ack, worker_rx) = mpsc::channel();
        let render_rx = Arc::new(Mutex::new(render_rx));
        let graph_probe = BatchGraphProbe {
            release: render_tx,
            acknowledged: Mutex::new(worker_rx),
        };
        if batch_probe {
            let (render_rx, ack) = (Arc::clone(&render_rx), ack.clone());
            let mut first = true;
            world.scene.on_update(move |_, _, _| {
                if std::mem::take(&mut first) {
                    ack.send(thread::current().id()).unwrap();
                    render_rx
                        .lock()
                        .unwrap()
                        .recv_timeout(TIMEOUT)
                        .expect("last view must enter its graph");
                }
            });
        }
        let mut pipeline = NativeFramePipeline::new(mode, world, move |world, tick| {
            let update = |world: &mut PipelineScene| {
                // Install from the world-update callback so this test is
                // independent of the process-wide Rayon worker count.
                #[cfg(feature = "parallel_transforms")]
                if let Some(pool) = &transform_pool {
                    pool.install(|| world.update(tick));
                    return;
                }
                world.update(tick);
            };
            if batch_probe && tick == 1 {
                render_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(TIMEOUT)
                    .expect("first view must enter its graph");
                update(world);
                ack.send(thread::current().id()).unwrap();
            } else if probe && tick == PROBE_FRAME + 1 {
                started_rx
                    .recv_timeout(TIMEOUT)
                    .expect("render N must enter its graph while update N+1 is active");
                let begin = Instant::now();
                update(world);
                done_tx
                    .send((thread::current().id(), begin, Instant::now()))
                    .unwrap();
            } else {
                update(world);
            }
        })
        .unwrap();
        for tick in 0..FRAMES {
            let time = FrameTime {
                frame_count: tick,
                time: tick as f32 / 60.0,
                delta_time: 1.0 / 60.0,
            };
            let world = pipeline.world_mut().unwrap();
            let frame = world.scene.publish_frame();
            #[cfg(feature = "parallel_transforms")]
            {
                transform_jobs += frame
                    .scene()
                    .last_transform_update_stats()
                    .parallel_subtree_jobs;
            }
            palettes.record(frame.scene(), &world.skeletons, tick);
            let id = frame.id();
            if batched {
                let view_ids = views.each_ref().map(|view| view.id());
                let outputs = views.each_ref().map(|v| v.output());
                if tick == 4 {
                    // Reject view 1 after the supported view 0 has been visited.
                    let mut invalid = cameras[1];
                    invalid.near = f32::NAN;
                    let [a, b] = &mut views;
                    assert!(
                        renderer
                            .extract_views(
                                &frame,
                                [(a, &cameras[0]), (b, &invalid)],
                                &world.assets,
                                time
                            )
                            .is_err()
                    );
                    assert_eq!(views.each_ref().map(|v| v.output()), outputs);
                    assert_eq!(
                        views.each_ref().map(|v| v.submission_serial()),
                        submitted.serials
                    );
                    eprintln!(
                        "BATCH_REJECT mode={mode:?} tick={tick} serials={:?}",
                        submitted.serials
                    );
                }
                let batch = renderer
                    .extract_views(&frame, views.iter_mut().zip(&cameras), &world.assets, time)
                    .unwrap();
                drop(frame);
                // Both attempts must still use the asset revision selected by Extract.
                let edited = (tick == 4).then(|| {
                    let handle = world.scene.meshes[world.meshes[0]].material;
                    let material = world.assets.materials.get(handle).unwrap();
                    let pbr = material.as_physical().unwrap();
                    let original = pbr.color();
                    pbr.set_color(Vec4::new(1.0, 0.0, 0.9, 1.0));
                    eprintln!(
                        "BATCH_ASSET_EDIT mode={mode:?} tick={tick} between_extract_and_render=true"
                    );
                    (material, original)
                });
                let render = |mut batch: crate::renderer::ExtractedViews<'_, '_>| {
                    if tick == 2 {
                        drop(batch.take_view(1).unwrap());
                        assert!(batch.take_view(1).is_none());
                    }
                    let mut previous_output = None;
                    for &v in views_for_tick(tick) {
                        let view = batch.take_view(v).unwrap();
                        let view = if batch_probe && tick == 0 {
                            view.add_custom_pass(
                                HookStage::BeforeTransparent,
                                graph_probe.depth_hook(v, &tap),
                            )
                        } else {
                            view.add_custom_pass(HookStage::BeforeTransparent, read_depth(&tap))
                        };
                        let output = view.render_with_output().unwrap();
                        assert_eq!(output.scene_frame, id);
                        assert_eq!(output.view_id, view_ids[v]);
                        if let Some(previous) = previous_output.replace(output) {
                            assert!(batch.headless_output(previous).is_none());
                            assert!(batch.readback_output(previous).unwrap().is_none());
                        }
                        let color = batch.readback_output(output).unwrap().unwrap();
                        submitted.capture(batch.renderer, &tap, &palettes, tick, v, output, color);
                    }
                    // At tick 6 view 0 submits, while view 1 is still pending when the batch drops.
                };
                if tick + 1 < FRAMES {
                    pipeline
                        .render_views_and_update_with(batch, tick + 1, render)
                        .unwrap();
                } else {
                    let mut render = render;
                    render(batch);
                }
                if let Some((material, original)) = edited {
                    material.as_physical().unwrap().set_color(original);
                }
                if tick % 4 == 2 {
                    assert_eq!(views[1].output(), outputs[1]);
                    assert_eq!(views[1].submission_serial(), submitted.serials[1]);
                    eprintln!(
                        "BATCH_ABANDON mode={mode:?} tick={tick} view=1 serial={}",
                        submitted.serials[1]
                    );
                }
                continue;
            }
            if tick % 4 == 2 {
                let before = views[1].output().unwrap();
                drop(
                    renderer
                        .extract_view(&frame, &mut views[1], &cameras[1], &world.assets, time)
                        .unwrap(),
                );
                assert_eq!(views[1].output(), Some(before));
                assert_eq!(views[1].submission_serial(), submitted.serials[1]);
                assert!(!renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
                eprintln!(
                    "NATIVE_ABANDON mode={mode:?} tick={tick} view=1 serial={}",
                    submitted.serials[1]
                );
            }
            let (&final_view, earlier) = views_for_tick(tick).split_last().unwrap();
            for &v in earlier {
                let output = renderer
                    .extract_view(&frame, &mut views[v], &cameras[v], &world.assets, time)
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&tap))
                    .render_with_output()
                    .unwrap();
                assert_eq!(output.scene_frame, id);
                assert_eq!(views[v].output(), Some(output));
                let color = renderer.readback_pixels().unwrap();
                submitted.capture(&renderer, &tap, &palettes, tick, v, output, color);
            }
            let v = final_view;
            let mut pending = renderer
                .extract_view(&frame, &mut views[v], &cameras[v], &world.assets, time)
                .unwrap();
            drop(frame);
            if probe && tick == PROBE_FRAME {
                // Start the real update from graph construction. Require it to finish
                // during graph execution, before render N can submit its GPU commands.
                pending = pending.add_custom_pass(HookStage::BeforeTransparent, |graph, output| {
                    let started = Instant::now();
                    started_tx.send(()).unwrap();
                    graph.add_pass("Observe_Concurrent_Update", |builder| {
                        builder.mark_side_effect();
                        (
                            OverlapTap {
                                started,
                                done: &done,
                            },
                            (),
                        )
                    });
                    read_depth(&tap)(graph, output)
                });
            } else {
                pending = pending.add_custom_pass(HookStage::BeforeTransparent, read_depth(&tap));
            }
            let output = if tick + 1 < FRAMES {
                pipeline
                    .render_and_update_with(pending, tick + 1, ExtractedView::render_with_output)
                    .unwrap()
            } else {
                pending.render_with_output()
            }
            .unwrap();
            assert_eq!(output.scene_frame, id);
            assert_eq!(views[v].output(), Some(output));
            let color = renderer.readback_pixels().unwrap();
            submitted.capture(&renderer, &tap, &palettes, tick, v, output, color);
        }
        pipeline.finish().unwrap();
        #[cfg(feature = "parallel_transforms")]
        {
            eprintln!(
                "WORLD_TRANSFORM_JOBS rigs={rigs} parallel={transform_mode} jobs={transform_jobs}"
            );
            if transform_mode && rigs >= 128 {
                assert!(
                    transform_jobs > 0,
                    "parallel traversal must run for {rigs} rigs"
                );
            } else {
                assert_eq!(transform_jobs, 0);
            }
        }
        assert_eq!(submitted.serials, [8, 6]);
        submitted.samples
    }

    fn changed(a: &[u8], b: &[u8]) -> usize {
        assert_eq!(a.len(), b.len());
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    }

    fn compare(rigs: usize) {
        eprintln!("NATIVE_RIGS rigs={rigs}");
        let reference = run(
            NativeFrameMode::Synchronous,
            PipelineScene::with_rigs(rigs),
            false,
        );
        for (mode, batched, label) in [
            (NativeFrameMode::Pipelined, false, "pipelined"),
            (NativeFrameMode::Synchronous, true, "batch-sync"),
            (NativeFrameMode::Pipelined, true, "batch-pipe"),
        ] {
            let candidate = run(mode, PipelineScene::with_rigs(rigs), batched);
            compare_outputs(&reference, &candidate, rigs, "synchronous", label);
        }
    }

    fn compare_outputs(
        reference: &[Sample],
        candidate: &[Sample],
        rigs: usize,
        reference_label: &str,
        label: &str,
    ) {
        assert_eq!(reference.len(), 14);
        assert_eq!(candidate.len(), reference.len());
        let mut last: [Option<&Sample>; 2] = [None, None];
        for (a, b) in reference.iter().zip(candidate) {
            let (tick, view) = (a.tick, a.view);
            assert_eq!(
                a.poses, b.poses,
                "modes must submit the same skeletal animation"
            );
            assert_eq!(
                (tick, view, a.publication, a.serial, a.draws, a.instances),
                (
                    b.tick,
                    b.view,
                    b.publication,
                    b.serial,
                    b.draws,
                    b.instances
                )
            );
            assert_eq!(
                changed(&a.color, &b.color),
                0,
                "color mismatch at {tick}/{view}"
            );
            assert_eq!(
                changed(&a.depth, &b.depth),
                0,
                "depth mismatch at {tick}/{view}"
            );
            if let Some(previous) = last[view] {
                assert!(
                    changed(&a.color, &previous.color) > 0
                        && changed(&a.depth, &previous.depth) > 0,
                    "visible animation must change the color and depth for view {view}"
                );
            }
            if let Some(other) = last[1 - view]
                && other.tick == tick
            {
                assert!(
                    changed(&a.color, &other.color) > 0 && changed(&a.depth, &other.depth) > 0,
                    "camera images must differ"
                );
            }
            let prior = last[view].map_or(tick, |p| p.tick);
            last[view] = Some(a);
            eprintln!(
                "NATIVE_VIEW tick={tick} view={view} prior={prior} serial={} publication={} draws={} instances={} color_diff=0 depth_diff=0 candidate={label}",
                a.serial, a.publication, a.draws, a.instances
            );
            if let Some(dir) = std::env::var_os("MYTH_PUBLICATION_TEST_ARTIFACTS") {
                let mut dir = std::path::PathBuf::from(dir);
                if rigs > 1 {
                    dir.push(format!("rigs-{rigs}"));
                }
                std::fs::create_dir_all(&dir).unwrap();
                for (mode, sample) in [(reference_label, a), (label, b)] {
                    let prefix = format!("{tick}-{view}-{mode}");
                    std::fs::write(dir.join(format!("{prefix}.rgba")), &sample.color).unwrap();
                    std::fs::write(dir.join(format!("{prefix}.depth32")), &sample.depth).unwrap();
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn threaded_submission_preserves_pixels_depth_and_view_history() {
        compare(1);
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn threaded_submission_preserves_independent_animated_rigs_and_view_history() {
        for rigs in [32, 128, 512] {
            compare(rigs);
        }
    }

    #[cfg(feature = "parallel_animation")]
    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn parallel_animation_sampling_preserves_multiview_pixels_depth_and_pose_history() {
        for rigs in [1, 32, 128, 512] {
            eprintln!("ANIMATION_SAMPLING rigs={rigs}");
            let make_world = || PipelineScene::with_rigs(rigs);
            let serial = run(NativeFrameMode::Pipelined, make_world(), true);
            let mut world = make_world();
            world.scene.parallel_animation_sampling = true;
            let parallel = run(NativeFrameMode::Pipelined, world, true);
            compare_outputs(
                &serial,
                &parallel,
                rigs,
                "serial-animation",
                "parallel-animation",
            );
        }
    }

    #[cfg(feature = "parallel_transforms")]
    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn parallel_world_transforms_preserve_multiview_pixels_depth_and_pose_history() {
        for rigs in [1, 32, 128, 512] {
            eprintln!("WORLD_TRANSFORMS rigs={rigs}");
            let serial = run(
                NativeFrameMode::Pipelined,
                PipelineScene::with_rigs(rigs),
                true,
            );
            let mut world = PipelineScene::with_rigs(rigs);
            world.scene.parallel_world_transforms = true;
            let parallel = run(NativeFrameMode::Pipelined, world, true);
            compare_outputs(
                &serial,
                &parallel,
                rigs,
                "serial-transforms",
                "parallel-transforms",
            );
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn abandoning_a_batch_rebind_preserves_the_last_submitted_scene_and_asset_history() {
        let mut renderer = Renderer::new(
            RendererInitConfig::default(),
            RendererSettings {
                path: RenderPath::HighFidelity,
                gpu_driven: GpuDrivenMode::Off,
                ..Default::default()
            },
        );
        pollster::block_on(renderer.init_headless(SIZE, SIZE, None)).unwrap();
        let reader = palette_reader(renderer.device().unwrap(), 0);
        let [camera, second_camera] = cameras();
        let mut invalid = second_camera;
        invalid.near = f32::NAN;
        let mut primary = ViewInstance::new();
        let mut secondary = ViewInstance::new();
        let mut a = PipelineScene::new();
        let mut b = PipelineScene::new();
        let mut mismatches = Vec::new();
        let mut submit = |renderer: &mut Renderer,
                          view: &mut ViewInstance,
                          world: &mut PipelineScene,
                          tick: u64,
                          last: Option<(Mat4, Mat4)>,
                          label| {
            world.update(tick);
            let mesh = world.meshes[1];
            let model = Mat4::from(world.scene.world_transform(mesh).unwrap());
            let joint = Mat4::from_translation(joint_translation(tick));
            let frame = world.scene.publish_frame();
            renderer
                .extract_views(
                    &frame,
                    [(view, &camera)],
                    &world.assets,
                    FrameTime::default(),
                )
                .unwrap()
                .render();
            assert!(renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
            let item = renderer
                .context
                .as_ref()
                .unwrap()
                .render_frame
                .extracted_scene
                .render_items
                .iter()
                .find(|item| item.node_handle == mesh)
                .unwrap();
            let uploaded = read_joint(renderer, &reader, world.skeletons[0], None).0;
            let (previous_model, previous_joint) = last.unwrap_or((model, joint));
            assert_eq!(item.world_matrix, model);
            assert_eq!(uploaded[0], joint);
            if item.prev_world_matrix != previous_model {
                mismatches.push((label, "previous model transform"));
            }
            if uploaded[1] != previous_joint {
                mismatches.push((label, "previous GPU joint"));
            }
            (model, joint)
        };
        let mut last = submit(&mut renderer, &mut primary, &mut a, 0, None, "A initial");
        // Use A's asset namespace for scene rebinds to isolate the source of invalidation.
        for (tick, label) in [
            (1, "dropped scene rebind"),
            (2, "late extraction failure"),
            (3, "only sibling submits"),
            (4, "dropped namespace rebind"),
            (5, "dropped single-view scene rebind"),
            (6, "batch target acquisition failure"),
            (7, "abandoned ordinary scene rebind"),
            (8, "abandoned ordinary namespace rebind"),
        ] {
            let before = primary.output();
            b.update(20 + tick);
            if tick >= 7 {
                let (scene, assets) = if tick == 7 {
                    (&mut b.scene, &a.assets)
                } else {
                    (&mut a.scene, &b.assets)
                };
                let frame = scene.publish_frame();
                drop(renderer.begin_view(&frame, &mut primary, &camera, assets, FrameTime::default()).unwrap());
            } else if tick == 4 {
                let frame = a.scene.publish_frame();
                drop(
                    renderer
                        .extract_views(
                            &frame,
                            [(&mut primary, &camera)],
                            &b.assets,
                            FrameTime::default(),
                        )
                        .unwrap(),
                );
            } else if tick == 5 {
                let frame = b.scene.publish_frame();
                drop(
                    renderer
                        .extract_view(
                            &frame,
                            &mut primary,
                            &camera,
                            &a.assets,
                            FrameTime::default(),
                        )
                        .unwrap(),
                );
            } else {
                let frame = b.scene.publish_frame();
                let targets = [
                    (&mut primary, &camera),
                    (
                        &mut secondary,
                        if tick == 2 { &invalid } else { &second_camera },
                    ),
                ];
                let result =
                    renderer.extract_views(&frame, targets, &a.assets, FrameTime::default());
                if tick == 2 {
                    assert!(result.is_err());
                } else {
                    let mut batch = result.unwrap();
                    if tick == 3 {
                        batch.take_view(1).unwrap().render();
                    } else if tick == 6 {
                        assert!(
                            batch
                                .take_view(0)
                                .unwrap()
                                .render_with_acquire_timeout()
                                .is_none()
                        );
                        assert!(batch.headless_output(before.unwrap()).is_some());
                    }
                }
            }
            if tick == 6 {
                assert!(!renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
            }
            assert_eq!(primary.output(), before);
            last = submit(&mut renderer, &mut primary, &mut a, tick, Some(last), label);
        }
        let first_b = submit(&mut renderer, &mut primary, &mut b, 25, None, "B committed");
        submit(
            &mut renderer,
            &mut primary,
            &mut b,
            26,
            Some(first_b),
            "B next",
        );
        assert!(
            mismatches.is_empty(),
            "lost committed history: {mismatches:?}"
        );
    }
}
