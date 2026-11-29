mod skin_publication {
    use super::render_publication::{camera, depth_buffer, diff, read_buffer, read_depth};
    use super::*;
    use myth_resources::Mesh;
    use myth_scene::SkeletonKey;

    fn skin(scene: &mut Scene, assets: &AssetServer) -> (SkeletonKey, NodeHandle) {
        let mut geometry = Geometry::new_box(0.78, 0.7, 0.4);
        let vertices = geometry.get_attribute("position").unwrap().count as usize;
        geometry.set_attribute(
            "joints",
            Attribute::new_planar(&vec![[1_u16, 0, 0, 0]; vertices], VertexFormat::Uint16x4),
        );
        geometry.set_attribute(
            "weights",
            Attribute::new_planar(
                &vec![[1.0_f32, 0.0, 0.0, 0.0]; vertices],
                VertexFormat::Float32x4,
            ),
        );
        let geometry = assets.geometries.add(geometry);
        let material = assets.materials.add(UnlitMaterial::new(Vec4::ONE));
        let root = scene.add_node(myth_scene::Node::new());
        let bones = [root, scene.add_to_parent(myth_scene::Node::new(), root)];
        let skeleton = scene.add_skeleton(Skeleton::new(
            "Shared",
            bones.to_vec(),
            vec![Affine3A::IDENTITY; 2],
            0,
        ));
        for x in [-0.64, 0.64] {
            let mesh = scene.add_mesh(Mesh::new(geometry, material));
            scene.bind_skeleton(mesh, skeleton, BindMode::Detached);
            scene.edit_node(mesh).set_position(x, 0.0, 0.0);
        }
        (skeleton, bones[1])
    }

    #[test]
    fn published_palettes_follow_mesh_rebinds_without_changing_mesh_assets() {
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let (old, _) = skin(&mut scene, &assets);
        let bones = scene.skeleton_pool[old].bones.clone();
        let replacement = scene.add_skeleton(Skeleton::new(
            "Rebound",
            bones,
            vec![Affine3A::IDENTITY; 2],
            0,
        ));
        let mut extractor = OwnedViewExtractor::default();
        let mut capture = |scene: &mut Scene| {
            extractor
                .extract_world(&scene.publish_frame(), &assets, FrameTime::default())
                .unwrap()
        };
        let before = capture(&mut scene);
        let meshes: Vec<_> = scene.skins.keys().collect();
        for mesh in meshes {
            scene.bind_skeleton(mesh, replacement, BindMode::Detached);
        }
        let after = capture(&mut scene);

        let mut installed = ExtractedSkinPoses::default();
        for (world, present, absent) in [(&after, replacement, old), (&before, old, replacement)] {
            let live = installed.install_frozen(&world.0.skins);
            assert!(live.contains(&old) && live.contains(&replacement));
            assert!(installed.get(present).is_some());
            assert!(installed.get(absent).is_none());
        }
    }

    // The palette buffers are vertex-readable storage without COPY_SRC.
    // Decode the moving joint from the actual GPU allocations used by prepare.
    // After submit, the CPU-side previous pose has already advanced.
    pub(super) fn palette_reader(device: &wgpu::Device, joint: u32) -> wgpu::ComputePipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("read submitted skin palettes"),
            source: wgpu::ShaderSource::Wgsl(
                r"
                @group(0) @binding(0) var<storage, read> current: array<mat4x4<f32>>;
                @group(0) @binding(1) var<storage, read> previous: array<mat4x4<f32>>;
                @group(0) @binding(2) var<storage, read_write> result: array<mat4x4<f32>, 2>;
                override joint_index: u32;
                @compute @workgroup_size(1) fn main() {
                    result[0] = current[joint_index];
                    result[1] = previous[joint_index];
                }
            "
                .into(),
            ),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("read submitted skin palettes"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("joint_index", f64::from(joint))],
                ..Default::default()
            },
            cache: None,
        })
    }

    pub(super) fn read_joint(
        renderer: &Renderer,
        reader: &wgpu::ComputePipeline,
        key: SkeletonKey,
    ) -> ([Mat4; 2], u64, u64, u64) {
        let state = renderer.context.as_ref().unwrap();
        let current = state.view_extraction_cache.skin_poses.get(key).unwrap();
        let pair = state
            .render_frame
            .view_poses
            .skin_buffers(key, current)
            .unwrap();
        let gpu = |id| state.resource_manager.get_gpu_buffer_by_cpu_id(id).unwrap();
        let current = gpu(pair.current.id());
        let previous = gpu(pair.previous.id());
        let (current_id, previous_id, upload_version) =
            (current.id, previous.id, current.last_uploaded_version);
        let device = renderer.device().unwrap();
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("skin probe"),
                size: 128,
                usage,
                mapped_at_creation: false,
            })
        };
        let result = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let staging = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let entries = [
            current.buffer.as_entire_binding(),
            previous.buffer.as_entire_binding(),
            result.as_entire_binding(),
        ];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("submitted palettes"),
            layout: &reader.get_bind_group_layout(0),
            entries: &std::array::from_fn::<_, 3, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: entries[i].clone(),
            }),
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(reader);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&result, 0, &staging, 0, 128);
        renderer.queue().unwrap().submit([encoder.finish()]);
        let decoded = read_buffer(device, &staging);
        let matrices = [
            bytemuck::pod_read_unaligned(&decoded[..64]),
            bytemuck::pod_read_unaligned(&decoded[64..]),
        ];
        (matrices, current_id, previous_id, upload_version)
    }

    struct Output {
        color: Vec<u8>,
        depth: Vec<u8>,
        current_id: u64,
        previous_id: u64,
        upload_version: u64,
    }

    fn observe(
        renderer: &mut Renderer,
        depth: &wgpu::Buffer,
        reader: &wgpu::ComputePipeline,
        key: SkeletonKey,
        translations: [f32; 2],
    ) -> Output {
        let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
        assert!(diagnostics.queue_submitted());
        let mesh = diagnostics.mesh_submissions();
        assert_eq!(mesh.cpu_indexed_draws + mesh.cpu_nonindexed_draws, 2);
        assert_eq!(mesh.cpu_instances, 2);
        let (matrices, current_id, previous_id, upload_version) =
            read_joint(renderer, reader, key);
        for (actual, y) in matrices.into_iter().zip(translations) {
            assert_eq!(
                actual,
                Mat4::from_translation(Vec3::new(0.0, y, 0.0)),
                "uploaded joint"
            );
        }
        let depth = read_buffer(renderer.device().unwrap(), depth);
        let color = renderer.readback_pixels().unwrap();
        Output {
            color,
            depth,
            current_id,
            previous_id,
            upload_version,
        }
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn owned_worker_freezes_skin_palettes_and_preserves_submitted_history() {
        use crate::native_pipeline::NativeRenderWorker;

        let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut ordinary = make();
        let ordinary_reader = palette_reader(ordinary.device().unwrap(), 1);
        let ordinary_depth = depth_buffer(&ordinary);
        let mut ordinary_view = ViewInstance::new();

        let assets = AssetServer::new();
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let (key, bone) = skin(&mut scene, &assets);
        let worker = NativeRenderWorker::spawn(
            move || {
                let renderer = make();
                let reader = palette_reader(renderer.device().unwrap(), 1);
                let depth = depth_buffer(&renderer);
                Ok((renderer, ViewInstance::new(), reader, depth))
            },
            move |(renderer, view, reader, depth),
                  (packet, translations): (OwnedViewSnapshot, Option<[f32; 2]>)| {
                let attempt = renderer.begin_snapshot_view(view, packet)?;
                if let Some(translations) = translations {
                    let output = attempt
                        .add_custom_pass(HookStage::BeforeTransparent, read_depth(depth))
                        .render_with_output()
                        .expect("owned skin snapshot did not submit");
                    let sample = observe(renderer, depth, reader, key, translations);
                    Ok(Some((output, sample)))
                } else {
                    drop(attempt);
                    Ok(None)
                }
            },
        )
        .unwrap();

        let other_camera = camera(0.37);
        let camera = camera(0.0);
        let empty_namespace = AssetServer::new();
        let heights = [-0.55, -0.35, -0.13, 0.12, 0.34];
        let mut extractor = OwnedViewExtractor::default();
        let mut last_submitted = None;
        let mut submission_serial = 0;
        let mut stable_current_id = None;
        for (tick, y) in heights[..4].iter().copied().enumerate() {
            scene.edit_node(bone).set_position(0.0, y, 0.0);
            let source = scene.publish_frame();
            let id = source.id();
            let time = FrameTime {
                frame_count: tick as u64,
                ..Default::default()
            };
            let first_camera = extractor
                .capture(&source, &other_camera, &assets, time)
                .unwrap();
            let translations = [y, last_submitted.unwrap_or(y)];
            let expected = (tick != 1).then(|| {
                ordinary
                    .begin_view(&source, &mut ordinary_view, &camera, &assets, time)
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&ordinary_depth))
                    .render();
                observe(
                    &mut ordinary,
                    &ordinary_depth,
                    &ordinary_reader,
                    key,
                    translations,
                )
            });
            // Both camera packets use the same publication, even when a shared
            // author buffer is overwritten between their extractions.
            source.scene().skeleton_pool[key].joint_matrices.write()[1] =
                Mat4::from_translation(Vec3::new(0.0, 0.92, 0.0));
            if tick == 2 {
                let empty = extractor
                    .capture(&source, &other_camera, &empty_namespace, time)
                    .unwrap();
                let mut installed = ExtractedSkinPoses::default();
                installed.install_frozen(&first_camera.world.0.skins);
                installed.install_frozen(&empty.world.0.skins);
                assert!(
                    installed.get(key).is_none(),
                    "this namespace contains no drawable skin"
                );
                installed.install_frozen(&first_camera.world.0.skins);
                assert_eq!(installed.get(key).unwrap().buffer.read()[1].w_axis.y, y);
            }
            let packet = extractor.capture(&source, &camera, &assets, time).unwrap();
            drop(first_camera);
            drop(source);
            // Advance the same author palette before the worker sees the packet.
            scene
                .edit_node(bone)
                .set_position(0.0, heights[tick + 1], 0.0);
            scene.update_matrix_world();
            scene.update_skeletons();
            assert_eq!(
                scene.skeleton_pool[key].joint_matrices.read()[1].w_axis.y,
                heights[tick + 1],
            );

            let result = worker
                .submit((packet, expected.as_ref().map(|_| translations)))
                .unwrap()
                .wait()
                .unwrap();
            if let Some(expected) = expected {
                let (output, actual) = result.expect("submitted frame");
                submission_serial += 1;
                assert_eq!(output.scene_frame, id);
                assert_eq!(output.submission_serial, submission_serial);
                assert_eq!(diff(&actual.color, &expected.color), 0, "color {tick}");
                assert_eq!(diff(&actual.depth, &expected.depth), 0, "depth {tick}");
                assert_eq!(
                    actual.current_id,
                    *stable_current_id.get_or_insert(actual.current_id),
                );
                last_submitted = Some(y);
            } else {
                assert!(result.is_none());
            }
        }
        assert_eq!(submission_serial, 3);
        worker.finish().unwrap();
    }

    #[test]
    #[ignore = "requires a native headless Vulkan GPU"]
    fn shared_skin_tracks_each_views_last_submission() {
        let make = || init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let mut ordinary = make();
        let mut extracted = make();
        let adapter = extracted.wgpu_ctx().unwrap().adapter_info().unwrap();
        assert_eq!(adapter.backend, wgpu::Backend::Vulkan);
        eprintln!("SKIN_GPU {:?}", adapter.name);
        let readers = [&ordinary, &extracted].map(|r| palette_reader(r.device().unwrap(), 1));
        let taps = [&ordinary, &extracted].map(depth_buffer);
        let mut reference_views = [ViewInstance::new(), ViewInstance::new()];
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        let cameras = [camera(0.0), camera(0.37)];
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        let assets = AssetServer::new();
        let (key, bone) = skin(&mut scene, &assets);
        let heights = [-0.55, -0.35, -0.13, 0.12, 0.34, 0.57, 0.82];
        let order: [&[usize]; 6] = [&[1, 0], &[0], &[0], &[0, 1], &[1], &[1, 0]];
        let mut last = [None; 2];
        let mut serials = [0_u64; 2];
        let mut last_pixels: [Option<Output>; 2] = [None, None];
        scene.edit_node(bone).set_position(0.0, heights[0], 0.0);
        for (tick, schedule) in order.into_iter().enumerate() {
            let time = FrameTime {
                frame_count: tick as u64,
                ..Default::default()
            };
            let publication = scene.publish_frame();
            let frame = publication.id();
            assert_eq!(
                publication.scene().skeleton_pool[key].joint_matrices.read()[1]
                    .w_axis
                    .y,
                heights[tick],
                "source animation did not reach the published joint"
            );
            if tick == 0 {
                // Four distinct cameras consume this publication, including the two below.
                for x in [-0.4, 0.7] {
                    let mut view = ViewInstance::new();
                    extracted
                        .begin_view(&publication, &mut view, &camera(x), &assets, time)
                        .unwrap()
                        .render();
                }
            }
            let mut reference = Vec::new();
            for &v in schedule {
                ordinary
                    .begin_view(
                        &publication,
                        &mut reference_views[v],
                        &cameras[v],
                        &assets,
                        time,
                    )
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[0]))
                    .render();
                reference.push(observe(
                    &mut ordinary,
                    &taps[0],
                    &readers[0],
                    key,
                    [heights[tick], heights[last[v].unwrap_or(tick)]],
                ));
            }
            if let Some(v) = match tick {
                2 => Some(1),
                4 => Some(0),
                _ => None,
            } {
                drop(
                    extracted
                        .extract_view(&publication, &mut views[v], &cameras[v], &assets, time)
                        .unwrap(),
                );
                assert_eq!(views[v].submission_serial(), serials[v]);
                assert!(
                    !extracted
                        .latest_rdg_diagnostics()
                        .unwrap()
                        .queue_submitted()
                );
            }
            let (&last_view, earlier) = schedule.split_last().unwrap();
            let pose_pair = |v: usize| [heights[tick], heights[last[v].unwrap_or(tick)]];
            let mut candidates = Vec::new();
            for &v in earlier {
                extracted
                    .extract_view(&publication, &mut views[v], &cameras[v], &assets, time)
                    .unwrap()
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[1]))
                    .render();
                candidates.push(observe(
                    &mut extracted,
                    &taps[1],
                    &readers[1],
                    key,
                    pose_pair(v),
                ));
            }
            let v = last_view;
            if tick == 2 {
                // One borrowed submission between extracted submissions exercises the
                // source identity and history across both public entry points.
                let pending = extracted
                    .begin_view(&publication, &mut views[v], &cameras[v], &assets, time)
                    .unwrap();
                publication.scene().skeleton_pool[key].joint_matrices.write()[1] =
                    Mat4::from_translation(Vec3::new(3.0, 3.0, 0.0));
                pending
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[1]))
                    .render();
                candidates.push(observe(
                    &mut extracted,
                    &taps[1],
                    &readers[1],
                    key,
                    pose_pair(v),
                ));
                drop(publication);
                scene
                    .edit_node(bone)
                    .set_position(0.0, heights[tick + 1], 0.0);
            } else {
                let pending = extracted
                    .extract_view(&publication, &mut views[v], &cameras[v], &assets, time)
                    .unwrap();
                drop(publication);
                scene
                    .edit_node(bone)
                    .set_position(0.0, heights[tick + 1], 0.0);
                scene.update_matrix_world();
                scene.update_skeletons();
                assert_eq!(
                    scene.skeleton_pool[key].joint_matrices.read()[1].w_axis.y,
                    heights[tick + 1]
                );
                pending
                    .add_custom_pass(HookStage::BeforeTransparent, read_depth(&taps[1]))
                    .render();
                candidates.push(observe(
                    &mut extracted,
                    &taps[1],
                    &readers[1],
                    key,
                    pose_pair(v),
                ));
            }
            assert_eq!(
                extracted
                    .context
                    .as_ref()
                    .unwrap()
                    .view_extraction_cache
                    .skin_poses
                    .table_installs,
                tick + 1,
                "each changed world palette is installed once across these cameras"
            );
            let mut shared_current = None;
            for ((&v, expected), actual) in schedule.iter().zip(reference).zip(candidates) {
                let prev = last[v].unwrap_or(tick);
                assert_eq!(
                    diff(&actual.color, &expected.color),
                    0,
                    "color at {tick}/{v}"
                );
                assert_eq!(
                    diff(&actual.depth, &expected.depth),
                    0,
                    "depth at {tick}/{v}"
                );
                if let Some(old) = &last_pixels[v] {
                    assert!(
                        diff(&actual.color, &old.color) > 0 && diff(&actual.depth, &old.depth) > 0,
                        "joint motion must change the visible mesh"
                    );
                    assert_ne!(actual.current_id, actual.previous_id);
                } else {
                    assert_eq!(actual.current_id, actual.previous_id);
                }
                if let Some(shared) = shared_current {
                    assert_eq!(
                        shared,
                        (actual.current_id, actual.upload_version),
                        "both views must share the same current GPU palette generation"
                    );
                }
                shared_current = Some((actual.current_id, actual.upload_version));
                serials[v] += 1;
                assert_eq!(views[v].submission_serial(), serials[v]);
                assert_eq!(views[v].output().unwrap().scene_frame, frame);
                eprintln!(
                    "SKIN_FRAME tick={tick} view={v} prior={prev} serial={} current_gpu={} previous_gpu={} version={} draws=2 instances=2",
                    serials[v], actual.current_id, actual.previous_id, actual.upload_version
                );
                if let Some(path) = std::env::var_os("MYTH_PUBLICATION_TEST_ARTIFACTS") {
                    let path = std::path::PathBuf::from(path);
                    for (name, out) in [("ordinary", &expected), ("candidate", &actual)] {
                        let prefix = format!("{tick}-{v}-{name}");
                        std::fs::write(path.join(format!("{prefix}.rgba")), &out.color).unwrap();
                        std::fs::write(path.join(format!("{prefix}.depth32")), &out.depth).unwrap();
                    }
                }
                last[v] = Some(tick);
                last_pixels[v] = Some(actual);
            }
        }
        assert_eq!(serials, [5, 4]);
    }
}
