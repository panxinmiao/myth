mod native_pipeline {
    use super::render_publication::{depth_buffer, read_buffer, read_depth};
    use super::skin_publication::{palette_reader, read_joint};
    use super::*;
    use crate::native_pipeline::{NativeFrameMode, NativeFramePipeline};
    use myth_scene::{SceneFrameId, SkeletonKey};
    use std::sync::{Mutex, mpsc};
    use std::thread::{self, ThreadId};
    use std::time::{Duration, Instant};

    mod fixture {
        include!("native_pipeline_fixture.rs");
    }
    use fixture::{PipelineScene, SIZE, cameras, joint_translation, views_for_tick};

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

    struct Sample {
        tick: u64,
        view: usize,
        serial: u64,
        publication: u64,
        color: Vec<u8>,
        depth: Vec<u8>,
        draws: u32,
        instances: u64,
    }

    fn capture(
        renderer: &mut Renderer,
        depth: &wgpu::Buffer,
        reader: &wgpu::ComputePipeline,
        key: SkeletonKey,
        ticks: [u64; 2],
        view: &ViewInstance,
        view_index: usize,
        frame: SceneFrameId,
    ) -> Sample {
        let [tick, prior] = ticks;
        let output = view.output().unwrap();
        assert_eq!(output.scene_frame, frame);
        let serial = view.submission_serial();
        assert_eq!(serial, output.submission_serial);
        let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
        assert!(diagnostics.queue_submitted());
        assert_eq!(diagnostics.render_world().render_item_count(), 1024);
        let mesh = diagnostics.mesh_submissions();
        let draws = mesh.cpu_indexed_draws + mesh.cpu_nonindexed_draws;
        let instances = mesh.cpu_instances;
        assert!(draws > 0 && instances >= 1024);
        let (poses, ..) = read_joint(renderer, reader, key, None);
        assert_eq!(
            poses,
            ticks.map(|t| Mat4::from_translation(joint_translation(t))),
            "actual current/previous GPU palettes at {tick}/{view_index}, previous tick {prior}"
        );
        let color = renderer.readback_pixels().unwrap();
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
        Sample {
            tick,
            view: view_index,
            serial,
            publication: frame.publication(),
            color,
            depth,
            draws,
            instances,
        }
    }

    fn run(mode: NativeFrameMode) -> Vec<Sample> {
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
        eprintln!(
            "NATIVE_GPU mode={mode:?} adapter={:?} backend={:?}",
            adapter.name, adapter.backend
        );
        let tap = depth_buffer(&renderer);
        let reader = palette_reader(renderer.device().unwrap(), 0);
        let mut world = PipelineScene::new();
        world.update(0);
        let key = world.skeleton;
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let cameras = cameras();
        let mut last = [None; 2];
        let mut serials = [0; 2];
        let mut samples = Vec::new();
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel();
        let done = Mutex::new(done_rx);
        let probe = mode == NativeFrameMode::Pipelined;
        let mut pipeline = NativeFramePipeline::new(mode, world, move |world, tick| {
            if probe && tick == PROBE_FRAME + 1 {
                started_rx
                    .recv_timeout(TIMEOUT)
                    .expect("render N must enter its graph while update N+1 is active");
                let begin = Instant::now();
                world.update(tick);
                done_tx
                    .send((thread::current().id(), begin, Instant::now()))
                    .unwrap();
            } else {
                world.update(tick);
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
            let id = frame.id();
            if tick % 4 == 2 {
                let before = views[1].output().unwrap();
                drop(
                    renderer
                        .extract_view(&frame, &mut views[1], &cameras[1], &world.assets, time)
                        .unwrap(),
                );
                assert_eq!(views[1].output(), Some(before));
                assert_eq!(views[1].submission_serial(), serials[1]);
                assert!(!renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
                eprintln!(
                    "NATIVE_ABANDON mode={mode:?} tick={tick} view=1 serial={}",
                    serials[1]
                );
            }
            let (&final_view, earlier) = views_for_tick(tick).split_last().unwrap();
            for &v in earlier {
                renderer
                    .extract_view(&frame, &mut views[v], &cameras[v], &world.assets, time)
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&tap))
                    .render();
                samples.push(capture(
                    &mut renderer,
                    &tap,
                    &reader,
                    key,
                    [tick, last[v].unwrap_or(tick)],
                    &views[v],
                    v,
                    id,
                ));
                last[v] = Some(tick);
                serials[v] += 1;
                assert_eq!(views[v].submission_serial(), serials[v]);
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
            if tick + 1 < FRAMES {
                pipeline.render_and_update(pending, tick + 1).unwrap();
            } else {
                pending.render();
            }
            samples.push(capture(
                &mut renderer,
                &tap,
                &reader,
                key,
                [tick, last[v].unwrap_or(tick)],
                &views[v],
                v,
                id,
            ));
            last[v] = Some(tick);
            serials[v] += 1;
            assert_eq!(views[v].submission_serial(), serials[v]);
        }
        pipeline.finish().unwrap();
        assert_eq!(serials, [8, 6]);
        samples
    }

    fn changed(a: &[u8], b: &[u8]) -> usize {
        assert_eq!(a.len(), b.len());
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn threaded_submission_preserves_pixels_depth_and_view_history() {
        let reference = run(NativeFrameMode::Synchronous);
        let candidate = run(NativeFrameMode::Pipelined);
        assert_eq!(reference.len(), 14);
        assert_eq!(candidate.len(), reference.len());
        let mut last: [Option<&Sample>; 2] = [None, None];
        for (a, b) in reference.iter().zip(&candidate) {
            let (tick, view) = (a.tick, a.view);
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
                "NATIVE_VIEW tick={tick} view={view} prior={prior} serial={} publication={} draws={} instances={} color_diff=0 depth_diff=0",
                a.serial, a.publication, a.draws, a.instances
            );
            if let Some(dir) = std::env::var_os("MYTH_PUBLICATION_TEST_ARTIFACTS") {
                let dir = std::path::PathBuf::from(dir);
                for (mode, sample) in [("synchronous", a), ("pipelined", b)] {
                    let prefix = format!("{tick}-{view}-{mode}");
                    std::fs::write(dir.join(format!("{prefix}.rgba")), &sample.color).unwrap();
                    std::fs::write(dir.join(format!("{prefix}.depth32")), &sample.depth).unwrap();
                }
            }
        }
    }
}
