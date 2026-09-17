//! Bounded, instrumented single-view workload diagnostics.
//!
//! Run with `--features rdg_bench_support,3dgs,wgpu/counters` and
//! `-- --output <new-file.json> --warmup-frames 120 --measure-frames 60`.
//! Add `--diagnostic-images` to save the already-read validation images beside
//! the output JSON, after all timed frames of their respective workload.
//! This deliberately serializes timestamp frames and is not a throughput or
//! formal non-inferiority benchmark. The extra drain submissions, timestamp
//! readbacks and final image checks belong to this probe, not normal rendering.
//! All fixtures are procedural and use APIs shared by the pre-refactor engine.
//! Allocation snapshots include the feature-gated profiler resources created at
//! initialization. Compare equally instrumented revisions, not shipping memory.

#[cfg(all(feature = "rdg_bench_support", feature = "3dgs"))]
#[path = "support/serialized_rdg_trace.rs"]
mod serialized_rdg_trace;

#[cfg(all(feature = "rdg_bench_support", feature = "3dgs"))]
mod probe {
    use std::{
        fs::OpenOptions,
        io::Write,
        path::{Path, PathBuf},
        sync::Arc,
        time::Duration,
    };

    use myth::prelude::*;
    use myth::renderer::graph::RdgSceneSubmissionFamily;
    use myth::scene::{BindMode, Skeleton};
    use myth::{
        Attribute, GaussianAsset, GaussianAssetSettings, GaussianPackedV1Page,
        GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding, GaussianPageId, GaussianShTable,
        GaussianSourceBasis, VertexFormat,
    };
    use serde_json::{Value, json};

    use super::serialized_rdg_trace::{percentile, run_serialized_gpu_trace};

    const WIDTH: u32 = 256;
    const HEIGHT: u32 = 256;
    const TARGETS: usize = 32;
    const JOINTS: usize = 64;
    const WORKLOADS: [&str; 5] = [
        "basic_rigid",
        "hf_rigid",
        "hf_taa_rigid",
        "hf_taa_pose",
        "hf_gaussian",
    ];

    struct Fixture {
        engine: Engine,
        morph: Option<NodeHandle>,
        bone: Option<NodeHandle>,
        gaussian: Option<NodeHandle>,
    }

    fn error(message: impl Into<String>) -> myth::errors::Error {
        myth::errors::Error::General(message.into())
    }

    fn gaussian_asset() -> myth::Result<GaussianAsset> {
        let mut splats = Vec::new();
        for y in -4..=4 {
            for x in -4..=4 {
                splats.push(
                    GaussianPackedV1Splat::try_from_components(
                        [x as f32 * 0.19, y as f32 * 0.19, 0.0],
                        [1.0, 0.0, 0.0, 0.0],
                        [0.10; 3],
                        0.95,
                    )
                    .map_err(|e| error(e.to_string()))?,
                );
            }
        }
        let table =
            Arc::new(GaussianShTable::new(0, vec![0; 162]).map_err(|e| error(e.to_string()))?);
        let packed =
            GaussianPackedV1Page::new(splats, table, None).map_err(|e| error(e.to_string()))?;
        let page = GaussianPage::new(
            GaussianPageId::new(0),
            0,
            Vec3::splat(-1.1),
            Vec3::splat(1.1),
            0,
            GaussianPageEncoding::MythPackedV1(packed),
        )
        .map_err(|e| error(e.to_string()))?;
        GaussianAsset::new(
            vec![page],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .map_err(|e| error(e.to_string()))
    }

    fn fixture(name: &str) -> myth::Result<Fixture> {
        let path = if name == "basic_rigid" {
            RenderPath::BasicForward
        } else {
            RenderPath::HighFidelity
        };
        let mut engine = Engine::new(
            RendererInitConfig {
                backends: Some(wgpu::Backends::DX12),
                ..Default::default()
            },
            RendererSettings {
                path,
                gpu_driven: GpuDrivenMode::Off,
                vsync: false,
                ..Default::default()
            },
        );
        pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
        let scene = engine.scene_manager.create_active();
        scene.environment.set_ambient_light(Vec3::splat(0.1));
        scene
            .background
            .set_mode(BackgroundMode::color(0.0, 0.0, 0.0));
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        // The legacy convenience path reads jitter resolution from Camera;
        // the new view path resolves it from the output. Initialize both to
        // the actual target size so this cross-revision fixture is equivalent.
        camera.set_viewport_size(WIDTH as f32, HEIGHT as f32);
        camera.set_aa_mode(if name.contains("taa") {
            AntiAliasingMode::taa()
        } else {
            AntiAliasingMode::None
        });
        let camera = scene.add_camera(camera);
        scene
            .edit_node(camera)
            .set_position(0.0, 0.0, 5.0)
            .look_at(Vec3::ZERO);
        scene.active_camera = Some(camera);
        let mut result = Fixture {
            engine,
            morph: None,
            bone: None,
            gaussian: None,
        };
        let scene = result.engine.scene_manager.active_scene_mut().unwrap();
        let assets = &result.engine.assets;
        if name == "hf_gaussian" {
            let asset = assets.gaussian_assets.add(gaussian_asset()?);
            result.gaussian = Some(scene.add_gaussian_asset("probe_gaussian", asset));
        } else if name == "hf_taa_pose" {
            let mut geometry = Geometry::new_box(0.85, 0.85, 0.85);
            let count = geometry.get_attribute("position").unwrap().count as usize;
            for index in 0..TARGETS {
                let delta = Vec3::new(0.0, 0.018 + index as f32 * 0.0004, 0.0);
                geometry.add_morph_attribute(
                    "position",
                    Attribute::new_planar(&vec![delta; count], VertexFormat::Float32x3),
                );
            }
            geometry.build_morph_storage_buffers();
            let node = scene.spawn(
                geometry,
                UnlitMaterial::new(Vec4::new(1.0, 0.03, 0.03, 1.0)),
                assets,
            );
            scene.edit_node(node).set_position(-0.85, -0.25, 0.0);
            scene
                .meshes
                .get_mut(node)
                .unwrap()
                .init_morph_targets(TARGETS as u32, count as u32);
            result.morph = Some(node);

            let mut geometry = Geometry::new_box(0.85, 0.85, 0.85);
            let count = geometry.get_attribute("position").unwrap().count as usize;
            geometry.set_attribute(
                "joints",
                Attribute::new_planar(&vec![[0_u16; 4]; count], VertexFormat::Uint16x4),
            );
            geometry.set_attribute(
                "weights",
                Attribute::new_planar(
                    &vec![[1.0_f32, 0.0, 0.0, 0.0]; count],
                    VertexFormat::Float32x4,
                ),
            );
            let node = scene.spawn(
                geometry,
                UnlitMaterial::new(Vec4::new(0.03, 1.0, 0.03, 1.0)),
                assets,
            );
            scene.edit_node(node).set_position(0.85, -0.25, 0.0);
            let bones: Vec<_> = (0..JOINTS).map(|_| scene.create_node()).collect();
            // Model a normal attached bind pose: the root follows the mesh,
            // and the remaining joints span its volume. Coincident independent
            // joints produce a point-sized skeleton AABB and identity IBMs would
            // cancel the authored mesh translation in the attached skin matrix.
            scene.attach(bones[0], node);
            let mut inverse_bind_matrices = vec![Affine3A::IDENTITY; JOINTS];
            for (index, &bone) in bones.iter().enumerate().skip(1) {
                let position = Vec3::new(
                    -0.55 + (index % 4) as f32 * (1.1 / 3.0),
                    -0.55 + ((index / 4) % 4) as f32 * (1.1 / 3.0),
                    -0.55 + ((index / 16) % 4) as f32 * (1.1 / 3.0),
                );
                scene.attach(bone, bones[0]);
                scene
                    .edit_node(bone)
                    .set_position(position.x, position.y, position.z);
                inverse_bind_matrices[index] = Affine3A::from_translation(-position);
            }
            // Establish the mesh/joint bind-world transforms before binding;
            // update() still owns all per-frame pose changes in both revisions.
            scene.update_matrix_world();
            result.bone = Some(bones[0]);
            let key =
                scene.add_skeleton(Skeleton::new("probe_skin", bones, inverse_bind_matrices, 0));
            scene.bind_skeleton(node, key, BindMode::Attached);
        } else {
            scene.spawn_box(
                1.4,
                1.4,
                1.4,
                UnlitMaterial::new(Vec4::new(0.8, 0.2, 0.08, 1.0)),
                assets,
            );
        }
        Ok(result)
    }

    fn set_pose(
        engine: &mut Engine,
        morph: Option<NodeHandle>,
        bone: Option<NodeHandle>,
        value: f32,
    ) {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        if let Some(node) = morph {
            let mesh = scene.meshes.get_mut(node).unwrap();
            for index in 0..TARGETS {
                mesh.set_morph_target_influence(index, value);
            }
        }
        if let Some(node) = bone {
            scene.edit_node(node).set_position(0.0, value * 0.6, 0.0);
        }
    }

    fn render(engine: &mut Engine) -> myth::Result<()> {
        engine.update(1.0 / 60.0);
        if !engine.render_active_scene() {
            return Err(error("active scene did not render"));
        }
        engine.poll_device();
        let facts = engine
            .renderer
            .latest_rdg_diagnostics()
            .ok_or_else(|| error("missing diagnostics"))?;
        if !facts.queue_submitted() || facts.executed_passes() == 0 {
            return Err(error("frame did not submit a nonempty graph"));
        }
        Ok(())
    }

    // These untimed allocation-accounting snapshots precede timestamp sampling
    // and image readback, but include profiler resources allocated at initialization.
    // Taking the snapshots needs no extra command buffer.
    fn drain(engine: &Engine) -> myth::Result<()> {
        engine
            .renderer
            .wgpu_ctx()
            .unwrap()
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_mins(1)),
            })
            .map_err(|e| error(e.to_string()))?;
        Ok(())
    }

    fn allocations(engine: &Engine) -> Value {
        let device = &engine.renderer.wgpu_ctx().unwrap().device;
        let report = device.generate_allocator_report().map(|report| json!({
            "total_allocated_bytes": report.total_allocated_bytes,
            "total_reserved_bytes": report.total_reserved_bytes,
            "block_count": report.blocks.len(),
            "allocations": report.allocations.iter().map(|a| json!({"name": a.name,"size": a.size})).collect::<Vec<_>>()
        }));
        let hal = device.get_internal_counters().hal;
        let counters = (hal.textures.read() > 0).then(|| json!({
            "buffers":hal.buffers.read(),"textures":hal.textures.read(),
            "texture_views":hal.texture_views.read(),"buffer_memory":hal.buffer_memory.read(),
            "texture_memory":hal.texture_memory.read(),"memory_allocations":hal.memory_allocations.read(),
            "render_pipelines":hal.render_pipelines.read(),"compute_pipelines":hal.compute_pipelines.read(),
            "query_sets":hal.query_sets.read()
        }));
        json!({"backend_allocator":report,"hal_counters":counters})
    }

    fn frame_facts(engine: &Engine) -> Value {
        let d = engine.renderer.latest_rdg_diagnostics().unwrap();
        let w = d.render_world();
        let main = d.scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
        let gaussian = engine.renderer.gaussian_residency_stats();
        json!({
            "renderer_frame":d.renderer_frame(),"queue_submitted":d.queue_submitted(),
            "declared_passes":d.declared_passes(),"folded_passes":d.folded_passes(),
            "live_passes":d.live_passes(),"executed_passes":d.executed_passes(),
            "live_cpu_draw_submissions":main.live_cpu_submissions(),"live_gpu_draw_submissions":main.live_gpu_submissions(),
            "render_items_reused":w.render_items_reused(),"render_items_examined":w.render_items_examined(),
            "render_items_rebuilt":w.render_items_rebuilt(),"render_world_retained_bytes":w.retained_bytes(),
            "hierarchy_nodes_visited":w.hierarchy_nodes_visited(),"hierarchy_full_traversal":w.hierarchy_full_traversal(),
            "gaussian_uploaded_bytes":gaussian.map(myth::GaussianResidencyStats::uploaded_bytes),
            "gaussian_source_bytes":gaussian.map(myth::GaussianResidencyStats::resident_source_bytes)
        })
    }

    fn changed_pixels(left: &[u8], right: &[u8], channel: Option<usize>) -> usize {
        left.chunks_exact(4)
            .zip(right.chunks_exact(4))
            .filter(|(a, b)| {
                let color_relevant =
                    channel.is_none_or(|c| a[c] > 60 && a[c] > a[(c + 1) % 3].saturating_add(20));
                color_relevant && (0..3).any(|i| a[i].abs_diff(b[i]) > 16)
            })
            .count()
    }

    fn pose_diagnostics(engine: &Engine, bone: Option<NodeHandle>, pixels: &[u8]) -> Value {
        let scene = engine.scene_manager.active_scene().unwrap();
        let bone_world = bone.and_then(|node| scene.node(node)).map(|node| {
            json!({
                "local_position":node.transform.position.to_array(),
                "world_matrix":Mat4::from(node.transform.world_matrix).to_cols_array()
            })
        });
        let bindings = scene.skins.iter().map(|(node, binding)| {
            let skeleton = scene.skeleton_pool.get(binding.skeleton).unwrap();
            let stamp = skeleton.joint_matrices.stamp();
            let first_joint = skeleton.joint_matrices.read().first().map(Mat4::to_cols_array);
            let gpu = engine.renderer.resource_manager()
                .and_then(|manager| manager.get_gpu_buffer_by_cpu_id(stamp.id))
                .map(|buffer|json!({"last_uploaded_version":buffer.last_uploaded_version,"size":buffer.size}));
            json!({
                "node":format!("{node:?}"),"skeleton":format!("{:?}",binding.skeleton),
                "bind_mode":format!("{:?}",binding.bind_mode),
                "bind_matrix_inv":Mat4::from(binding.bind_matrix_inv).to_cols_array(),
                "mesh_world_matrix":scene.node(node).map(|node|Mat4::from(node.transform.world_matrix).to_cols_array()),
                "joint_count":skeleton.bones.len(),"joint0":first_joint,
                "joint_buffer_id":stamp.id,"joint_buffer_version":stamp.version,"gpu_buffer":gpu,
                "local_bounds":skeleton.local_bounds().map(|bounds|json!({"min":bounds.min.to_array(),"max":bounds.max.to_array()}))
            })
        }).collect::<Vec<_>>();
        let count_channel = |channel: usize| {
            pixels
                .chunks_exact(4)
                .filter(|pixel| {
                    pixel[channel] > 60
                        && pixel[channel] > pixel[(channel + 1) % 3].saturating_add(20)
                })
                .count()
        };
        json!({
            "red_pixels":count_channel(0),"green_pixels":count_channel(1),
            "bone":bone_world,"skin_bindings":bindings,"frame":frame_facts(engine)
        })
    }

    fn write_pose_png(path: &Path, pixels: &[u8]) -> myth::Result<()> {
        use image::ImageEncoder;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| error(format!("create pose diagnostic {}: {e}", path.display())))?;
        image::codecs::png::PngEncoder::new(file)
            .write_image(pixels, WIDTH, HEIGHT, image::ExtendedColorType::Rgba8)
            .map_err(|e| error(format!("write pose diagnostic {}: {e}", path.display())))
    }

    fn run_workload(
        name: &str,
        warmup: usize,
        measure: usize,
        output: &Path,
        diagnostic_images: bool,
    ) -> myth::Result<Value> {
        let Fixture {
            mut engine,
            morph,
            bone,
            gaussian,
        } = fixture(name)?;
        let adapter = engine.renderer.wgpu_ctx().unwrap().adapter_info().map(|a| json!({
            "name":a.name,"backend":format!("{:?}",a.backend),"driver":a.driver,"driver_info":a.driver_info
        })).ok_or_else(|| error("headless adapter identity unavailable"))?;
        if !engine.renderer.rdg_gpu_timings_supported() {
            return Err(error(format!(
                "{name}: GPU timestamp support unavailable; no measurements accepted"
            )));
        }
        render(&mut engine)?;
        drain(&engine)?;
        let cold_allocations = allocations(&engine);
        for index in 0..warmup {
            set_pose(
                &mut engine,
                morph,
                bone,
                (index as f32 * 0.075).sin() * 0.4 + 0.5,
            );
            render(&mut engine)?;
        }
        drain(&engine)?;
        let warm_allocations = allocations(&engine);
        let names = engine
            .renderer
            .latest_rdg_execution_pass_names()
            .ok_or_else(|| error("missing live names"))?;
        let resources = engine
            .renderer
            .latest_rdg_resource_names()
            .ok_or_else(|| error("missing resource names"))?;
        if name.contains("taa") && !names.contains(&"TAA_Resolve") {
            return Err(error(format!("{name}: TAA resolve was not live")));
        }
        if !name.contains("taa") && names.contains(&"TAA_Resolve") {
            return Err(error(format!("{name}: unexpected TAA resolve")));
        }
        if gaussian.is_some() && !names.contains(&"GS_Compute") {
            return Err(error("Gaussian fixture did not execute Gaussian passes"));
        }
        if gaussian.is_none()
            && engine
                .renderer
                .latest_rdg_diagnostics()
                .unwrap()
                .scene_submission_family(RdgSceneSubmissionFamily::MainPrepass)
                .live_cpu_submissions()
                == 0
        {
            return Err(error(
                "mesh fixture has no live main/prepass draw submissions",
            ));
        }
        let retained = engine.renderer.rdg_retained_capacity_stats().unwrap();
        let cpu_retained = json!({
            "estimated_retained_bytes":retained.estimated_retained_bytes(),
            "estimated_topology_bytes":retained.estimated_topology_bytes(),
            "estimated_compile_scratch_bytes":retained.estimated_compile_scratch_bytes(),
            "estimated_attempt_store_bytes":retained.estimated_attempt_store_bytes(),
            "estimated_renderer_owned_bytes":retained.estimated_renderer_owned_bytes(),
            "last_attempt_active_bytes":retained.last_attempt_active_bytes()
        });
        let mut timing_names = names.clone();
        timing_names.sort_unstable();
        timing_names.dedup();
        let mut facts = Vec::with_capacity(measure);
        let mut sample_index = 0;
        let trace = run_serialized_gpu_trace(&mut engine, &timing_names, measure, |engine| {
            set_pose(
                engine,
                morph,
                bone,
                ((warmup + sample_index) as f32 * 0.075).sin() * 0.4 + 0.5,
            );
            render(engine)?;
            if sample_index < measure {
                facts.push(frame_facts(engine));
            }
            sample_index += 1;
            Ok(())
        })?;
        let mut gpu_totals = trace
            .samples
            .iter()
            .map(|sample| sample.total_ns)
            .collect::<Vec<_>>();
        gpu_totals.sort_unstable();
        // Independent, untimed image checks prove these are real rendered fixtures.
        let rendered = engine.readback_pixels()?;
        let colored = rendered
            .chunks_exact(4)
            .filter(|p| p[0].max(p[1]).max(p[2]) > 40)
            .count();
        if colored < 64 {
            return Err(error(format!(
                "{name}: image contains only {colored} nonblack pixels"
            )));
        }
        let mut pixels = json!({"colored_pixels":colored});
        if diagnostic_images {
            let path = output.with_extension(format!("{name}.png"));
            write_pose_png(&path, &rendered)?;
            pixels["diagnostic_image"] = json!(path);
        }
        if morph.is_some() {
            set_pose(&mut engine, morph, bone, 0.0);
            for _ in 0..16 {
                render(&mut engine)?;
            }
            let rest = engine.readback_pixels()?;
            let rest_diagnostics = pose_diagnostics(&engine, bone, &rest);
            set_pose(&mut engine, morph, bone, 1.0);
            for _ in 0..16 {
                render(&mut engine)?;
            }
            let posed = engine.readback_pixels()?;
            let posed_diagnostics = pose_diagnostics(&engine, bone, &posed);
            let morph_changed = changed_pixels(&rest, &posed, Some(0));
            let skin_changed = changed_pixels(&rest, &posed, Some(1));
            let pose_failed = morph_changed < 32 || skin_changed < 32;
            if diagnostic_images || pose_failed {
                // Artifacts follow the explicit output file, never the process
                // working directory (which is an immutable source snapshot).
                let rest_path = output.with_extension("pose-rest.png");
                let posed_path = output.with_extension("pose-moved.png");
                let diagnostics = json!({
                    "rest_image":rest_path,"posed_image":posed_path,
                    "rest":rest_diagnostics,"posed":posed_diagnostics
                });
                write_pose_png(&rest_path, &rest)?;
                write_pose_png(&posed_path, &posed)?;
                if pose_failed {
                    return Err(error(format!(
                        "pose images did not change: morph={morph_changed}, skin={skin_changed}; diagnostics={diagnostics}"
                    )));
                }
                pixels["pose_diagnostics"] = diagnostics;
            }
            pixels["pose_changed_pixels"] = json!(changed_pixels(&rest, &posed, None));
            pixels["morph_changed_pixels"] = json!(morph_changed);
            pixels["skin_changed_pixels"] = json!(skin_changed);
        }
        let residency = engine.renderer.gaussian_residency_stats();
        if let Some(node) = gaussian {
            engine
                .scene_manager
                .active_scene_mut()
                .unwrap()
                .edit_node(node)
                .set_visible(false);
            render(&mut engine)?;
            let hidden = engine.readback_pixels()?;
            let changed = changed_pixels(&rendered, &hidden, None);
            if changed < 64 {
                return Err(error(
                    "Gaussian hide check did not change the rendered image",
                ));
            }
            pixels["gaussian_changed_pixels"] = json!(changed);
            if residency.is_none_or(|r| r.resident_source_bytes() == 0) {
                return Err(error("Gaussian fixture has no resident source"));
            }
        }
        Ok(json!({
            "name":name,"status":"ok","adapter":adapter,"warmup_frames":warmup,"measure_frames":measure,
            "fixture":{"mesh_count":if name=="hf_taa_pose" {2} else {i32::from(gaussian.is_none())},
                "skin_joints":if bone.is_some(){JOINTS}else{0},"morph_targets":if morph.is_some(){TARGETS}else{0},
                "gaussian_splats":if gaussian.is_some(){81}else{0}},
            "gpu":{"supported":true,"samples":trace.samples.iter().map(|s|json!({
                "renderer_frame":s.renderer_frame,"total_ns":s.total_ns,"upload_prefix_ns":s.upload_prefix_ns,
                "pass_ns":s.pass_ns,"pass_present":s.pass_present
            })).collect::<Vec<_>>(),"dropped":trace.dropped,"errors":trace.errors,"pass_names":timing_names,
                "p50_ns":percentile(&gpu_totals,0.5),"p95_ns":percentile(&gpu_totals,0.95)},
            "frame_facts":facts,"execution_pass_names":names,"resource_names":resources,"pixels":pixels,
            "cold_gpu_allocations":cold_allocations,"warm_gpu_allocations":warm_allocations,"cpu_retained":cpu_retained,
            "gaussian":residency.map(|r|json!({"resident_units":r.resident_units(),"resident_source_bytes":r.resident_source_bytes(),
                "uploaded_bytes":r.uploaded_bytes(),"over_budget":r.over_budget()}))
        }))
    }

    pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
        let mut output = None;
        let mut warmup = 120_usize;
        let mut measure = 60_usize;
        let mut diagnostic_images = false;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--output" => {
                    output = Some(PathBuf::from(args.next().ok_or("missing output path")?));
                }
                "--warmup-frames" => warmup = args.next().ok_or("missing warmup count")?.parse()?,
                "--measure-frames" => {
                    measure = args.next().ok_or("missing measured count")?.parse()?;
                }
                "--diagnostic-images" => diagnostic_images = true,
                _ => return Err(format!("unknown option {arg}").into()),
            }
        }
        if warmup == 0 || measure == 0 || warmup > 100_000 || measure > 100_000 {
            return Err("frame counts must be in 1..=100000".into());
        }
        let output = output.ok_or("--output <new-file.json> is required")?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&output)?;
        let mut results = Vec::new();
        let mut failure = None;
        for name in WORKLOADS {
            eprintln!("RENDER_VIEW_WORKLOAD begin {name}");
            match run_workload(name, warmup, measure, &output, diagnostic_images) {
                Ok(result) => results.push(result),
                Err(err) => {
                    failure = Some(format!("{name}: {err}"));
                    break;
                }
            }
        }
        let report = json!({
            "schema_version":1,"status":if failure.is_some(){"failed"}else{"ok"},"failure":failure,
            "warmup_frames":warmup,"measure_frames":measure,"width":WIDTH,"height":HEIGHT,"workloads":results,
            "diagnostic_images":diagnostic_images,
            "scope":"Instrumented serialized GPU diagnostics; CPU retained counters exclude element-owned payloads; backend allocation accounting is not OS residency. Memory snapshots precede timestamp sampling and image readback, but include feature-gated profiler resources eagerly allocated at initialization. Memory deltas compare equally instrumented builds and do not describe absolute shipping memory. General queue-write bytes, queue-submit count and texture-copy count are not exposed by this probe."
        });
        serde_json::to_writer_pretty(&mut file, &report)?;
        file.write_all(b"\n")?;
        if let Some(failure) = failure {
            return Err(failure.into());
        }
        Ok(())
    }
}

#[cfg(all(feature = "rdg_bench_support", feature = "3dgs"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    probe::run()
}

#[cfg(not(all(feature = "rdg_bench_support", feature = "3dgs")))]
fn main() {
    eprintln!(
        "render_view_workload_probe requires --features rdg_bench_support,3dgs,wgpu/counters"
    );
}
