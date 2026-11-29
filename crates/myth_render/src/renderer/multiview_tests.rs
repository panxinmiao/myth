//! GPU contracts for ordinary views sharing scene publications and backends.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use glam::{Affine3A, Mat4, Vec2, Vec3, Vec4};
use myth_animation::{
    AnimationAction, AnimationClip, AnimationMixer, ClipBinding, InterpolationMode, KeyframeTrack,
    Rig, TargetPath, Track, TrackBinding, TrackData, TrackMeta,
};
use myth_assets::{AssetServer, SceneExt, storage::AssetStorage};
use myth_resources::{AntiAliasingMode, Geometry, Input, material::UnlitMaterial};
use myth_scene::{Camera, CameraSample, NodeHandle, Scene, SceneFrame};

use super::{FrameTime, Renderer};
use crate::{
    graph::core::{
        RdgSceneSubmissionBackend, RdgSceneSubmissionFamily, RdgSceneSubmissionSelectionReason,
        RdgSurfaceAcquireFailure,
    },
    settings::{GpuDrivenMode, RenderPath, RendererInitConfig, RendererSettings},
    test_support::SharedTestContext,
    view::{PresentationFit, PresentationViewport, ViewInstance, ViewOutputKind, ViewportRect},
};

fn renderer(path: RenderPath, width: u32, height: u32) -> Renderer {
    renderer_with_mode(path, width, height, GpuDrivenMode::Off)
}

fn renderer_with_mode(path: RenderPath, width: u32, height: u32, mode: GpuDrivenMode) -> Renderer {
    let mut renderer = Renderer::new(
        RendererInitConfig::default(),
        RendererSettings {
            path,
            gpu_driven: mode,
            ..RendererSettings::default()
        },
    );
    renderer.size = (width, height);
    let context = pollster::block_on(SharedTestContext::new_headless(
        &renderer.init_config,
        &renderer.settings,
        width,
        height,
        Some(wgpu::TextureFormat::Rgba8UnormSrgb),
    ))
    .expect("multi-view tests require a headless GPU");
    renderer.assemble_state(context);
    if mode == GpuDrivenMode::Required {
        let capabilities = renderer
            .gpu_driven_capabilities()
            .expect("initialized multi-view renderer must expose device capabilities");
        assert!(
            capabilities.supports_indirect_primitives(),
            "GPU-driven multi-view contract requires compute, indirect execution and vertex storage; \
             adapter tier is {:?}, downlevel flags are {:?}. This test cannot silently pass via CPU fallback.",
            capabilities.tier(),
            capabilities.downlevel().flags,
        );
    }
    renderer
}

fn camera() -> Camera {
    let mut camera = Camera::new_perspective(45.0, 1.5, 0.1);
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0)));
    camera
}

fn draw(
    renderer: &mut Renderer,
    frame: &SceneFrame<'_>,
    view: &mut ViewInstance,
    sample: &CameraSample,
    assets: &AssetServer,
    frame_count: u64,
) {
    renderer
        .begin_view(
            frame,
            view,
            sample,
            assets,
            FrameTime {
                frame_count,
                ..FrameTime::default()
            },
        )
        .expect("view composer must exist")
        .render();
    let diagnostics = renderer
        .latest_rdg_diagnostics()
        .expect("view diagnostics must exist");
    assert!(
        diagnostics.queue_submitted(),
        "the contract must exercise a real GPU submission: {:?}",
        diagnostics.outcome()
    );
    if renderer.settings.gpu_driven == GpuDrivenMode::Required {
        let main = diagnostics.scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
        assert_eq!(
            main.selected_backend(),
            RdgSceneSubmissionBackend::GpuDriven
        );
        assert_eq!(main.live_backend(), RdgSceneSubmissionBackend::GpuDriven);
        assert_eq!(
            main.selection_reason(),
            RdgSceneSubmissionSelectionReason::Required
        );
        assert!(
            executed(renderer, "GpuScene_Cull"),
            "Required must execute Cull and indirect drawing"
        );
        assert!(executed(renderer, "SimpleForward_Pass"));
        // Inspect the canonical table consumed by Patch/Cull, rather than
        // validating only the CPU extraction record that precedes it.
        let state = renderer.context.as_ref().unwrap();
        for item in state.render_frame.extracted_scene.render_items.iter() {
            let id = state
                .gpu_scene
                .instance_id(frame.scene().id(), item.node_handle)
                .expect("Required draw must retain canonical GPU instance authority");
            let record = state
                .gpu_scene
                .record(id)
                .expect("canonical GPU record must be live");
            assert_eq!(record.world_matrix, item.world_matrix.to_cols_array_2d());
            assert_eq!(
                record.previous_world_matrix,
                item.prev_world_matrix.to_cols_array_2d()
            );
            assert_eq!(record.metadata[2], frame.scene().id());
        }
    }
}

fn executed(renderer: &Renderer, name: &str) -> bool {
    let storage = &renderer.context.as_ref().unwrap().graph_storage;
    storage
        .execution_queue
        .iter()
        .any(|&index| storage.passes[index].name == name)
}

fn object_matrices(renderer: &Renderer, node: NodeHandle) -> (Mat4, Mat4) {
    let item = renderer
        .context
        .as_ref()
        .unwrap()
        .render_frame
        .extracted_scene
        .render_items
        .iter()
        .find(|item| item.node_handle == node)
        .expect("rendered object must have an extracted record");
    (item.world_matrix, item.prev_world_matrix)
}

fn jitter(renderer: &Renderer) -> Vec2 {
    renderer
        .context
        .as_ref()
        .unwrap()
        .render_frame
        .render_state
        .uniforms()
        .read()
        .jitter
}

fn add_translation_animation(scene: &mut Scene, node: NodeHandle) {
    let track = Track {
        meta: TrackMeta {
            path: vec!["animated".into()],
            target: TargetPath::Translation,
        },
        data: TrackData::Vector3(KeyframeTrack::new(
            vec![0.0, 1.0],
            vec![Vec3::ZERO, Vec3::X],
            InterpolationMode::Linear,
        )),
    };
    let mut action = AnimationAction::new(Arc::new(AnimationClip::new(
        "translation".into(),
        vec![track],
    )));
    action.clip_binding = ClipBinding {
        bindings: vec![TrackBinding {
            track_index: 0,
            bone_index: 0,
            target: TargetPath::Translation,
        }],
    };
    let mut mixer = AnimationMixer::new();
    mixer.set_rig(Rig {
        bones: vec![node],
        bone_paths: vec![vec!["animated".into()]],
    });
    mixer.add_action(action);
    mixer.play("translation");
    scene.animation_mixers.insert(node, mixer);
}

#[test]
fn same_scene_camera_supports_two_extents_aa_modes_and_either_render_order() {
    let mut main = renderer(RenderPath::HighFidelity, 96, 96);
    let mut inset = main.create_offscreen_view(64, 32).unwrap();
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let node = scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(Vec4::ONE), &assets);
    let transparent = scene.spawn_box(
        0.5,
        0.5,
        0.5,
        UnlitMaterial::new(Vec4::new(0.2, 0.7, 1., 0.5))
            .with_alpha_mode(myth_resources::AlphaMode::Blend),
        &assets,
    );
    scene.edit_node(transparent).set_position(-0.75, 0., 0.);
    add_translation_animation(&mut scene, node);
    let updates = Arc::new(AtomicUsize::new(0));
    let observed_updates = Arc::clone(&updates);
    scene.on_update(move |_, _, _| {
        observed_updates.fetch_add(1, Ordering::Relaxed);
    });
    scene.update(&Input::default(), 0.25);
    let source = camera();
    let sample = source.sample();
    let mut main_view = ViewInstance::new();
    main_view.camera_settings.aa_mode = Some(AntiAliasingMode::taa());
    let mut inset_view = ViewInstance::new();
    inset_view.camera_settings.aa_mode = Some(AntiAliasingMode::None);

    let frame = scene.publish_frame();
    let cursor = frame.mutation_cursor();
    let pending = frame.scene().render_mutation_journal_stats();
    let generation = frame.id();
    let observed_views = std::cell::RefCell::new(Vec::new());
    let order = |input: crate::TransparentOrderView<'_>| {
        assert_eq!(input.frame, generation);
        let leaf = input
            .draws
            .iter()
            .position(|draw| draw.draw.node == transparent)
            .unwrap();
        assert_eq!(input.world_transform(leaf).unwrap().translation.x, -0.75);
        observed_views.borrow_mut().push(matches!(
            &input.camera.aa_mode,
            AntiAliasingMode::TAA { .. }
        ));
        crate::TransparentOrderCohort::new(input.frame.scene_id(), Vec::new()).unwrap()
    };
    for (renderer, view) in [(&mut main, &mut main_view), (&mut inset, &mut inset_view)] {
        renderer
            .begin_view(&frame, view, &sample, &assets, FrameTime::default())
            .unwrap()
            .with_transparent_order_provider(&order)
            .render();
        assert!(renderer.latest_rdg_diagnostics().unwrap().queue_submitted());
    }

    let time = FrameTime {
        frame_count: 1,
        ..FrameTime::default()
    };
    let inset_attempt = inset
        .begin_view(&frame, &mut inset_view, &sample, &assets, time)
        .unwrap();
    let main_attempt = main
        .begin_view(&frame, &mut main_view, &sample, &assets, time)
        .unwrap();
    assert_eq!(frame.mutations().cursor, cursor);
    assert_eq!(frame.scene().render_mutation_journal_stats(), pending);
    assert_eq!(updates.load(Ordering::Relaxed), 1);
    assert!((frame.scene().animation_mixers[node].time - 0.25).abs() < f32::EPSILON);
    assert!((frame.scene().node(node).unwrap().transform.position.x - 0.25).abs() < f32::EPSILON);
    drop(frame);
    scene.edit_node(transparent).set_position(12., 0., 0.);
    inset_attempt
        .with_transparent_order_provider(&order)
        .render();
    main_attempt.with_transparent_order_provider(order).render();
    assert_eq!(*observed_views.borrow(), [true, false, false, true]);
    assert_eq!(
        object_matrices(&main, node).0,
        object_matrices(&inset, node).0
    );
    assert_ne!(jitter(&main), Vec2::ZERO);
    assert_eq!(jitter(&inset), Vec2::ZERO);
    assert_eq!(main_view.submission_serial(), 2);
    assert_eq!(inset_view.submission_serial(), 2);
    let main_output = main_view.output().unwrap();
    let inset_output = inset_view.output().unwrap();
    assert_eq!((main_output.width, main_output.height), (96, 96));
    assert_eq!((inset_output.width, inset_output.height), (64, 32));
    assert!(main.is_output_current(main_output));
    assert!(inset.is_output_current(inset_output));
    assert_eq!(source.sample().world_matrix(), sample.world_matrix());
    assert_eq!(source.sample().aspect.to_bits(), sample.aspect.to_bits());
    assert_eq!(source.sample().cut_epoch, sample.cut_epoch);
    assert!(!scene.render_mutations().requires_full_rebuild);
}

#[test]
fn one_backend_keeps_fast_and_slow_view_rigid_previous_independent() {
    assert_fast_and_slow_view_previous(GpuDrivenMode::Off);
}

#[test]
fn gpu_driven_required_keeps_interleaved_view_canonical_history_and_capacity_independent() {
    assert_fast_and_slow_view_previous(GpuDrivenMode::Required);
}

fn assert_fast_and_slow_view_previous(mode: GpuDrivenMode) {
    let mut backend = renderer_with_mode(RenderPath::BasicForward, 64, 64, mode);
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let node = scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(Vec4::ONE), &assets);
    let sample = camera().sample();
    let mut fast = ViewInstance::new();
    let fast_id = fast.id();
    let mut slow = ViewInstance::new();
    {
        let frame = scene.publish_frame();
        draw(&mut backend, &frame, &mut fast, &sample, &assets, 0);
        draw(&mut backend, &frame, &mut slow, &sample, &assets, 0);
    }
    scene.edit_node(node).set_position(0.25, 0.0, 0.0);
    {
        let frame = scene.publish_frame();
        draw(&mut backend, &frame, &mut fast, &sample, &assets, 1);
        assert_eq!(object_matrices(&backend, node).1, Mat4::IDENTITY);
    }
    scene.edit_node(node).set_position(0.5, 0.0, 0.0);
    {
        let frame = scene.publish_frame();
        draw(&mut backend, &frame, &mut fast, &sample, &assets, 2);
        assert_eq!(
            object_matrices(&backend, node).1,
            Mat4::from_translation(Vec3::new(0.25, 0.0, 0.0))
        );
        draw(&mut backend, &frame, &mut slow, &sample, &assets, 2);
        let (current, previous) = object_matrices(&backend, node);
        assert_eq!(current, Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)));
        assert_eq!(previous, Mat4::IDENTITY);
    }
    scene.edit_node(node).set_position(0.75, 0.0, 0.0);
    {
        let frame = scene.publish_frame();
        draw(&mut backend, &frame, &mut slow, &sample, &assets, 3);
        let previous = object_matrices(&backend, node).1;
        draw(&mut backend, &frame, &mut fast, &sample, &assets, 3);
        assert_eq!(object_matrices(&backend, node).1, previous);
        assert_eq!(previous, Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)));
    }
    #[allow(
        clippy::drop_non_drop,
        reason = "exercise removing the caller's fast-view handle"
    )]
    drop(fast);
    scene.edit_node(node).set_position(1.0, 0.0, 0.0);
    let frame = scene.publish_frame();
    draw(&mut backend, &frame, &mut slow, &sample, &assets, 4);
    assert_eq!(
        object_matrices(&backend, node).1,
        Mat4::from_translation(Vec3::new(0.75, 0.0, 0.0))
    );
    assert_eq!(slow.submission_serial(), 4);
    if mode == GpuDrivenMode::Required {
        let state = backend.context.as_ref().unwrap();
        assert_eq!(
            state.gpu_scene_capacity.stats().attempts,
            4,
            "slow-view capacity maintenance must count its own four attempts"
        );
        let dormant = state.dormant_views.get(&fast_id.as_u128()).unwrap();
        assert_eq!(
            dormant.capacity.stats().attempts,
            4,
            "fast-view capacity maintenance must travel with its canonical tables"
        );
        let id = dormant
            .gpu_scene
            .instance_id(frame.scene().id(), node)
            .unwrap();
        let previous_fast = dormant.gpu_scene.record(id).unwrap();
        assert_eq!(
            previous_fast.world_matrix,
            Mat4::from_translation(Vec3::new(0.75, 0.0, 0.0)).to_cols_array_2d()
        );
        assert_eq!(
            previous_fast.previous_world_matrix,
            Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)).to_cols_array_2d()
        );
        let lit_pixels = backend
            .readback_pixels()
            .expect("Required indirect image readback")
            .chunks_exact(4)
            .filter(|pixel| pixel[0] > 100 && pixel[1] > 100)
            .count();
        assert!(
            lit_pixels >= 16,
            "the canonical table must reach visible indirect pixels"
        );
    }
}

#[test]
fn abandoned_and_failed_views_do_not_advance_camera_or_output_submission() {
    let mut backend = renderer(RenderPath::HighFidelity, 64, 64);
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.spawn_box(1.0, 1.0, 1.0, UnlitMaterial::new(Vec4::ONE), &assets);
    let mut view = ViewInstance::new();
    view.camera_settings.aa_mode = Some(AntiAliasingMode::taa());
    let sample = camera().sample();
    let frame = scene.publish_frame();
    draw(&mut backend, &frame, &mut view, &sample, &assets, 0);
    let committed = view.output().unwrap();
    let submitted_jitter = jitter(&backend);
    let order_calls = std::cell::Cell::new(0);

    drop(
        backend
            .begin_view(&frame, &mut view, &sample, &assets, FrameTime::default())
            .unwrap()
            .with_transparent_order_provider(|input| {
                order_calls.set(order_calls.get() + 1);
                crate::TransparentOrderCohort::new(input.frame.scene_id(), Vec::new()).unwrap()
            }),
    );
    let attempted_jitter = jitter(&backend);
    assert_ne!(attempted_jitter, submitted_jitter);
    assert_eq!(view.submission_serial(), 1);
    assert_eq!(view.output(), Some(committed));
    assert!(backend.is_output_current(committed));
    assert_eq!(
        order_calls.get(),
        0,
        "dropped composers never run providers"
    );

    backend
        .begin_view(&frame, &mut view, &sample, &assets, FrameTime::default())
        .unwrap()
        .with_forced_surface_acquisition_failure(RdgSurfaceAcquireFailure::Timeout)
        .with_transparent_order_provider(|input| {
            order_calls.set(order_calls.get() + 1);
            crate::TransparentOrderCohort::new(input.frame.scene_id(), Vec::new()).unwrap()
        })
        .render();
    assert!(!backend.latest_rdg_diagnostics().unwrap().queue_submitted());
    assert_eq!(jitter(&backend), attempted_jitter);
    assert_eq!(view.submission_serial(), 1);
    assert_eq!(view.output(), Some(committed));
    assert!(backend.is_output_current(committed));
    assert_eq!(
        order_calls.get(),
        0,
        "failed acquisition precedes provider preparation"
    );

    backend
        .begin_view(&frame, &mut view, &sample, &assets, FrameTime::default())
        .unwrap()
        .with_transparent_order_provider(|input| {
            order_calls.set(order_calls.get() + 1);
            crate::TransparentOrderCohort::new(input.frame.scene_id(), Vec::new()).unwrap()
        })
        .render();
    assert_eq!(order_calls.get(), 1);
    assert!(backend.latest_rdg_diagnostics().unwrap().queue_submitted());
    assert_eq!(jitter(&backend), attempted_jitter);
    assert_eq!(view.submission_serial(), 2);
    assert!(!backend.is_output_current(committed));
}

#[test]
fn retained_output_can_be_presented_twice_and_rejects_replaced_targets() {
    let mut backend = renderer(RenderPath::BasicForward, 80, 40);
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let sample = camera().sample();
    let mut view = ViewInstance::new();
    let frame = scene.publish_frame();
    draw(&mut backend, &frame, &mut view, &sample, &assets, 0);
    let output = view.output().unwrap();
    assert_eq!(output.kind, ViewOutputKind::RetainedTexture);
    let presentations = [
        PresentationViewport::new(
            ViewportRect::new(Vec2::ZERO, Vec2::new(160.0, 80.0)),
            PresentationFit::Contain,
        ),
        PresentationViewport::new(
            ViewportRect::new(Vec2::new(300.0, 100.0), Vec2::new(40.0, 20.0)),
            PresentationFit::Contain,
        ),
    ];
    for presentation in presentations {
        let content = presentation.content_rect(output).unwrap();
        assert_eq!(
            presentation.map_to_output(content.min + content.size * 0.5, output),
            Some(Vec2::new(40.0, 20.0))
        );
        assert!(backend.is_output_current(output));
    }
    assert_eq!(view.submission_serial(), 1);
    assert_eq!(
        backend.latest_rdg_diagnostics().unwrap().renderer_frame(),
        Some(0)
    );

    backend.resize(40, 80);
    assert!(!backend.is_output_current(output));
    draw(&mut backend, &frame, &mut view, &sample, &assets, 1);
    let resized = view.output().unwrap();
    assert_ne!(resized.target_generation, output.target_generation);
    assert!(backend.is_output_current(resized));

    let mut other_view = ViewInstance::new();
    draw(&mut backend, &frame, &mut other_view, &sample, &assets, 2);
    assert!(!backend.is_output_current(resized));
    assert!(backend.is_output_current(other_view.output().unwrap()));
    assert_eq!(view.submission_serial(), 2);
}

fn center_pixel(renderer: &mut Renderer) -> [u8; 4] {
    let pixels = renderer
        .readback_pixels()
        .expect("GPU image readback failed");
    let (width, height) = renderer.size();
    let offset = ((height / 2 * width + width / 2) * 4) as usize;
    pixels[offset..offset + 4].try_into().unwrap()
}

fn red_pixel_count(renderer: &mut Renderer) -> usize {
    renderer
        .readback_pixels()
        .expect("GPU image readback failed")
        .chunks_exact(4)
        .filter(|pixel| pixel[0] > 100 && pixel[1] < 20)
        .count()
}

#[test]
fn different_scene_asset_namespaces_with_matching_handles_do_not_alias() {
    assert_asset_namespaces_do_not_alias(GpuDrivenMode::Off);
}

#[test]
fn gpu_driven_required_interleaved_view_namespaces_reuse_warm_tables_and_render_exact_assets() {
    assert_asset_namespaces_do_not_alias(GpuDrivenMode::Required);
}

#[test]
fn half_resolution_ssao_darkens_both_screen_contacts_without_dimming_open_ground() {
    use myth_resources::{ToneMappingMode, material::PhysicalMaterial};

    // Odd, non-square dimensions make the half-resolution AO texture differ
    // from both the framebuffer and an exact 2x downsample.
    const WIDTH: u32 = 259;
    const HEIGHT: u32 = 173;
    let mut backend = renderer(RenderPath::HighFidelity, WIDTH, HEIGHT);
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    // Ambient is irradiance; Lambert divides it by pi. Pi irradiance keeps
    // the unoccluded 0.32 albedo visibly gray rather than only 0.32/pi linear.
    scene
        .environment
        .set_ambient_light(Vec3::splat(std::f32::consts::PI));
    scene.tone_mapping.set_mode(ToneMappingMode::Linear);
    scene.tone_mapping.set_exposure(1.0);
    scene.bloom.set_enabled(false);
    let gray = || {
        PhysicalMaterial::new(Vec4::new(0.32, 0.32, 0.32, 1.0))
            .with_metalness(0.0)
            .with_roughness(1.0)
    };
    let ground = scene.spawn_box(30.0, 0.2, 30.0, gray(), &assets);
    scene.edit_node(ground).set_position(0.0, -0.1, 0.0);
    let contacts = [Vec3::new(-3.0, 0.0, -1.8), Vec3::new(3.0, 0.0, 1.8)];
    for point in contacts {
        let cube = scene.spawn_box(2.0, 2.0, 2.0, gray(), &assets);
        scene.edit_node(cube).set_position(point.x, 1.0, point.z);
    }
    scene.ssao.set_radius(1.25);
    scene.ssao.set_bias(0.01);
    scene.ssao.set_intensity(2.0);
    scene.ssao.set_sample_count(64);
    scene.prepare_render();

    let mut camera = Camera::new_perspective(50.0, WIDTH as f32 / HEIGHT as f32, 0.1);
    camera.set_aa_mode(AntiAliasingMode::None);
    let view_matrix = Mat4::look_at_rh(Vec3::new(0.0, 8.0, 11.0), Vec3::ZERO, Vec3::Y);
    camera.update_view_projection(&Affine3A::from_mat4(view_matrix.inverse()));
    let projection = camera.unjittered_view_projection_matrix();
    let sample = camera.sample();
    let mut view = ViewInstance::new();

    let mut captures = Vec::new();
    for enabled in [false, true] {
        scene.ssao.set_enabled(enabled);
        let frame = scene.publish_frame();
        draw(&mut backend, &frame, &mut view, &sample, &assets, 0);
        assert_eq!(executed(&backend, "SSAO_Raw"), enabled);
        assert_eq!(executed(&backend, "SSAO_Blur"), enabled);
        captures.push(backend.readback_pixels().expect("SSAO contact readback"));
    }
    let [unoccluded, occluded]: [Vec<u8>; 2] = captures.try_into().unwrap();

    // Projection locates authored world-space regions; expected lighting is
    // measured from the real renderer, not a second implementation of SSAO.
    let pixel = |point: Vec3| {
        let clip = projection * point.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        Vec2::new(
            (ndc.x * 0.5 + 0.5) * WIDTH as f32,
            (0.5 - ndc.y * 0.5) * HEIGHT as f32,
        )
    };
    let difference = |x: u32, y: u32| {
        let offset = ((y * WIDTH + x) * 4) as usize;
        i16::from(unoccluded[offset]) - i16::from(occluded[offset])
    };
    let mut contact_changes = Vec::new();
    for (index, center) in contacts.into_iter().enumerate() {
        let mut lower = Vec2::splat(f32::INFINITY);
        let mut upper = Vec2::splat(f32::NEG_INFINITY);
        for x in [-1.6, 1.6] {
            for z in [-1.6, 1.6] {
                let location = pixel(center + Vec3::new(x, 0.0, z));
                lower = lower.min(location);
                upper = upper.max(location);
            }
        }
        let mut darker_pixels = 0;
        let mut peak_darkening = 0;
        for y in (lower.y.floor().max(0.0) as u32)..(upper.y.ceil().min(HEIGHT as f32) as u32) {
            for x in (lower.x.floor().max(0.0) as u32)..(upper.x.ceil().min(WIDTH as f32) as u32) {
                let delta = difference(x, y);
                darker_pixels += usize::from(delta >= 4);
                peak_darkening = peak_darkening.max(delta);
            }
        }
        eprintln!(
            "SSAO contact {index}: {darker_pixels} pixels darkened by at least 4, peak {peak_darkening}"
        );
        contact_changes.push((darker_pixels, peak_darkening));
    }
    // This patch is farther than the AO radius from both cubes. Sampling one
    // clamped edge texel everywhere must not masquerade as two valid contacts.
    let open = pixel(Vec3::ZERO).round();
    let mut largest_open_change = 0;
    let mut open_range = (u8::MAX, u8::MIN);
    for y in (open.y as u32 - 2)..=(open.y as u32 + 2) {
        for x in (open.x as u32 - 2)..=(open.x as u32 + 2) {
            let offset = ((y * WIDTH + x) * 4) as usize;
            open_range.0 = open_range.0.min(unoccluded[offset]);
            open_range.1 = open_range.1.max(unoccluded[offset]);
            assert!(
                unoccluded[offset] > 100,
                "control must be lit ground, got {} at ({x}, {y})",
                unoccluded[offset]
            );
            largest_open_change = largest_open_change.max(difference(x, y).abs());
        }
    }
    eprintln!(
        "SSAO open-ground baseline range: {open_range:?}, maximum change: {largest_open_change}"
    );
    // A filtered contact need not become black: four display-code values over
    // multiple pixels are already distinct from the unchanged open control.
    // Collect both regions before asserting so a failure reports both contacts.
    for (index, (darker_pixels, peak_darkening)) in contact_changes.into_iter().enumerate() {
        assert!(
            darker_pixels >= 20 && peak_darkening >= 6,
            "screen contact {index} must receive localized AO: {darker_pixels} pixels, peak {peak_darkening}"
        );
    }
    assert!(
        largest_open_change <= 3,
        "open ground must retain its lighting, changed by {largest_open_change}"
    );
}

#[test]
fn derivative_normal_frames_match_authored_tangents_across_views_and_handedness() {
    use myth_resources::{
        Attribute, ColorSpace, Image, ImageDimension, PixelFormat, Texture, ToneMappingMode,
        VertexFormat,
        material::{PhysicalMaterial, Side},
    };
    use myth_scene::{BackgroundMode, Light};

    const WIDTH: u32 = 129;
    const HEIGHT: u32 = 97;
    let mut backend = renderer(RenderPath::HighFidelity, WIDTH, HEIGHT);
    let assets = AssetServer::new();
    // A constant, non-flat tangent normal makes frame handedness observable.
    // This is an ordinary material texture used by both real shader variants.
    let image = assets.images.add(Image::new(
        1,
        1,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(vec![179, 166, 238, 255]),
    ));
    let mut texture = Texture::new_2d(Some("known tilted tangent normal"), image);
    texture.color_space = ColorSpace::Linear;
    let normal_map = assets.textures.add(texture);
    let mut observations = Vec::new();

    for clearcoat in [false, true] {
        let material = PhysicalMaterial::new(Vec4::new(0.4, 0.4, 0.4, 1.0))
            .with_metalness(0.0)
            .with_roughness(1.0)
            .with_side(Side::Double);
        let material = if clearcoat {
            material
                .with_clearcoat(1.0, 0.45)
                .with_clearcoat_normal_map(normal_map)
        } else {
            material.with_normal_map(normal_map)
        };
        let material = assets.materials.add(material);
        for mirrored_v in [false, true] {
            for (view_index, eye) in [
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(3.5, 1.5, 4.0),
                Vec3::new(-3.0, 2.5, 3.0),
                Vec3::new(0.0, 0.0, -5.0),
            ]
            .into_iter()
            .enumerate()
            {
                let mut camera = Camera::new_perspective(50.0, WIDTH as f32 / HEIGHT as f32, 0.1);
                camera.set_aa_mode(AntiAliasingMode::None);
                camera.update_view_projection(&Affine3A::from_mat4(
                    Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y).inverse(),
                ));
                let sample = camera.sample();
                let mut captures = Vec::new();
                for authored_tangent in [true, false] {
                    let mut geometry = Geometry::new();
                    geometry.set_attribute(
                        "position",
                        Attribute::new_planar(
                            &[
                                [-2.0_f32, -2.0, 0.0],
                                [2.0, -2.0, 0.0],
                                [2.0, 2.0, 0.0],
                                [-2.0, 2.0, 0.0],
                            ],
                            VertexFormat::Float32x3,
                        ),
                    );
                    geometry.set_attribute(
                        "normal",
                        Attribute::new_planar(&[[0.0_f32, 0.0, 1.0]; 4], VertexFormat::Float32x3),
                    );
                    let uv = [[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                        .map(|[u, v]| [u, if mirrored_v { 1.0 - v } else { v }]);
                    geometry
                        .set_attribute("uv", Attribute::new_planar(&uv, VertexFormat::Float32x2));
                    if authored_tangent {
                        geometry.set_attribute(
                            "tangent",
                            Attribute::new_planar(
                                &[[1.0_f32, 0.0, 0.0, if mirrored_v { -1.0 } else { 1.0 }]; 4],
                                VertexFormat::Float32x4,
                            ),
                        );
                    }
                    geometry.set_indices(&[0, 1, 2, 0, 2, 3]);
                    let mut scene = Scene::new();
                    scene.spawn(geometry, material, &assets);
                    scene.environment.set_ambient_light(Vec3::splat(0.2));
                    scene.tone_mapping.set_mode(ToneMappingMode::Linear);
                    scene.tone_mapping.set_exposure(1.0);
                    scene.bloom.set_enabled(false);
                    scene
                        .background
                        .set_mode(BackgroundMode::Color(Vec4::new(0.0, 0.0, 0.0, 1.0)));
                    let light = scene.add_light(Light::new_directional(Vec3::ONE, 4.0));
                    scene
                        .edit_node(light)
                        .set_position(4.0, 5.0, 6.0 * eye.z.signum())
                        .look_at(Vec3::ZERO);
                    scene.prepare_render();
                    let frame = scene.publish_frame();
                    draw(
                        &mut backend,
                        &frame,
                        &mut ViewInstance::new(),
                        &sample,
                        &assets,
                        0,
                    );
                    captures.push(backend.readback_pixels().expect("normal-frame readback"));
                }
                let [authored, derivative]: [Vec<u8>; 2] = captures.try_into().unwrap();
                let mut compared = 0;
                let mut sum_error = 0_u64;
                let mut max_error = 0_u8;
                for y in 1..HEIGHT - 1 {
                    for x in 1..WIDTH - 1 {
                        let offset = ((y * WIDTH + x) * 4) as usize;
                        // Exclude the silhouette using only the authored image.
                        if [
                            offset,
                            offset - 4,
                            offset + 4,
                            offset - WIDTH as usize * 4,
                            offset + WIDTH as usize * 4,
                        ]
                        .iter()
                        .any(|&index| authored[index] <= 25)
                        {
                            continue;
                        }
                        compared += 1;
                        for channel in 0..3 {
                            let error =
                                authored[offset + channel].abs_diff(derivative[offset + channel]);
                            sum_error += u64::from(error);
                            max_error = max_error.max(error);
                        }
                    }
                }
                let mean_error = sum_error as f64 / (compared * 3).max(1) as f64;
                eprintln!(
                    "normal frame clearcoat={clearcoat} mirrored_v={mirrored_v} view={view_index}: {compared} interior pixels, mean {mean_error:.4}, max {max_error}"
                );
                observations.push((
                    clearcoat, mirrored_v, view_index, compared, mean_error, max_error,
                ));
            }
        }
    }
    // The reference is the independent authored-TANGENT shader branch, not a
    // duplicate of the derivative implementation or a WGSL string assertion.
    for (clearcoat, mirrored_v, view, compared, mean_error, max_error) in observations {
        assert!(compared >= 200, "plane must cover enough interior pixels");
        assert!(
            mean_error <= 0.35 && max_error <= 3,
            "normal-frame mismatch clearcoat={clearcoat} mirrored_v={mirrored_v} view={view}: mean {mean_error}, max {max_error}"
        );
    }
}

fn assert_asset_namespaces_do_not_alias(mode: GpuDrivenMode) {
    let mut backend = renderer_with_mode(RenderPath::BasicForward, 64, 64, mode);
    let red_assets = AssetServer::new();
    let green_assets = AssetServer::new();
    let mut red_scene = Scene::new();
    let mut green_scene = Scene::new();
    let red = red_scene.spawn_box(
        1.0,
        1.0,
        1.0,
        UnlitMaterial::new(Vec4::new(1.0, 0.0, 0.0, 1.0)),
        &red_assets,
    );
    let green = green_scene.spawn_box(
        1.0,
        1.0,
        1.0,
        UnlitMaterial::new(Vec4::new(0.0, 1.0, 0.0, 1.0)),
        &green_assets,
    );
    let red_mesh = red_scene.mesh(red).unwrap();
    let green_mesh = green_scene.mesh(green).unwrap();
    assert_eq!(red_mesh.geometry, green_mesh.geometry);
    assert_eq!(red_mesh.material, green_mesh.material);
    let red_material_identity = red_assets
        .materials
        .get_version_and_identity(red_mesh.material)
        .unwrap()
        .1;
    let green_material_identity = green_assets
        .materials
        .get_version_and_identity(green_mesh.material)
        .unwrap()
        .1;
    assert_ne!(red_material_identity, green_material_identity);
    let sample = camera().sample();
    let mut red_view = ViewInstance::new();
    let mut green_view = ViewInstance::new();
    let red_frame = red_scene.publish_frame();
    let green_frame = green_scene.publish_frame();
    for iteration in 0..2 {
        draw(
            &mut backend,
            &red_frame,
            &mut red_view,
            &sample,
            &red_assets,
            iteration,
        );
        let pixel = center_pixel(&mut backend);
        assert!(
            pixel[0] > 100 && pixel[1] < 20,
            "red namespace rendered {pixel:?}"
        );
        assert_eq!(red_view.committed_scene(), Some(red_frame.scene().id()));
        if mode == GpuDrivenMode::Required && iteration > 0 {
            assert!(
                !executed(&backend, "GpuScene_Patch"),
                "returning to a warm red view must reuse its submitted canonical table"
            );
        }
        draw(
            &mut backend,
            &green_frame,
            &mut green_view,
            &sample,
            &green_assets,
            iteration,
        );
        let pixel = center_pixel(&mut backend);
        assert!(
            pixel[1] > 100 && pixel[0] < 20,
            "green namespace rendered {pixel:?}"
        );
        assert_eq!(green_view.committed_scene(), Some(green_frame.scene().id()));
        if mode == GpuDrivenMode::Required && iteration > 0 {
            assert!(
                !executed(&backend, "GpuScene_Patch"),
                "returning to a warm green view must reuse its submitted canonical table"
            );
        }
    }
    assert_eq!(red_view.submission_serial(), 2);
    assert_eq!(green_view.submission_serial(), 2);

    // Isolate the geometry namespace: material authority, handles, public
    // versions and storage epochs remain identical. A simultaneous material
    // change would force a rebuild and could mask an incorrect geometry hit.
    let mut wider_assets = red_assets.clone();
    wider_assets.geometries = Arc::new(AssetStorage::new());
    let wider_geometry = wider_assets
        .geometries
        .add(Geometry::new_box(2.0, 2.0, 2.0));
    let source_geometry = red_frame.scene().mesh(red).unwrap().geometry;
    assert_eq!(source_geometry, wider_geometry);
    assert_eq!(
        red_assets.geometries.global_version(),
        wider_assets.geometries.global_version()
    );
    assert!(Arc::ptr_eq(&red_assets.materials, &wider_assets.materials));
    let old_stamp = red_assets
        .geometries
        .get_version_and_identity(source_geometry)
        .unwrap();
    let wider_stamp = wider_assets
        .geometries
        .get_version_and_identity(source_geometry)
        .unwrap();
    assert_eq!(old_stamp.0, wider_stamp.0);
    assert_ne!(old_stamp.1, wider_stamp.1);
    draw(
        &mut backend,
        &red_frame,
        &mut red_view,
        &sample,
        &red_assets,
        2,
    );
    let initial_pixels = red_pixel_count(&mut backend);
    draw(
        &mut backend,
        &red_frame,
        &mut red_view,
        &sample,
        &wider_assets,
        3,
    );
    let item = &backend
        .context
        .as_ref()
        .unwrap()
        .render_frame
        .extracted_scene
        .render_items[0];
    assert_eq!(item.geometry_asset_identity, wider_stamp.1);
    assert!(item.world_aabb.max.x > 0.9);
    let wider_pixels = red_pixel_count(&mut backend);
    assert!(
        wider_pixels > initial_pixels * 2,
        "namespace replacement did not render the wider geometry: {initial_pixels} -> {wider_pixels}"
    );
    draw(
        &mut backend,
        &red_frame,
        &mut red_view,
        &sample,
        &red_assets,
        4,
    );
    assert_eq!(red_pixel_count(&mut backend), initial_pixels);
}
