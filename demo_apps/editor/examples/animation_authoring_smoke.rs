//! Opt-in GPU regression for camera pose authoring through the real editor UI.
//! Run: CARGO_INCREMENTAL=0 cargo run --release -p myth_editor --example animation_authoring_smoke

use std::{collections::BTreeSet, error::Error, sync::Arc};

use glam::{Mat4, Quat, Vec3};
use myth::gizmos::{GizmoMode, GizmoSpace};
use myth::prelude::Engine;
use myth::renderer::graph::core::context::ExecuteContext;
use myth::renderer::graph::core::node::PassNode;
use myth::renderer::graph::core::types::{RenderTargetOps, TextureNodeId};
use myth::renderer::graph::core::{GraphBlackboard, HookStage};
use myth_editor::animation::authoring;
use myth_editor::animation::authoring::TrsChannels;
use myth_editor::animation::keyframes::operations as keys;
use myth_editor::animation::keyframes::operations::KeyRef;
use myth_editor::animation::pose as animation_pose;
use myth_editor::animation::pose::PoseSession;
use myth_editor::animation::runtime_sync as animation_runtime_sync;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_editor::ui;
use myth_editor::ui::DockTab;
use myth_editor::ui::InspectorTab;
use myth_editor::ui::UiInput;
use myth_editor::ui::UiState;
use myth_editor::viewport::camera as camera_editor;
use myth_editor::viewport::camera::CameraAspect;
use myth_editor::viewport::camera::CameraView;
use myth_editor::viewport::controller::Viewport;
use myth_egui::{Renderer, RendererOptions, ScreenDescriptor};
use myth_scene_io::{LoadedScene, SceneDocument, TransformDocument};

const WIDTH: u32 = 1600;
const HEIGHT: u32 = 1000;

fn main() -> Result<(), Box<dyn Error>> {
    let base = std::env::current_dir()?;
    let mut author = EditorSession::new(base.clone())?;
    let mesh = author.selected.clone().ok_or("starter mesh")?;
    let camera = author
        .document
        .active_camera
        .clone()
        .ok_or("starter camera")?;
    author.selected = Some(camera.clone());
    let original_nodes = author.document.nodes.clone();
    let original_camera = transform(&author.document, &camera).clone();
    let document = authoring::create_transform_clip(&author.document, &camera, TrsChannels::TR)?;
    author.apply_document("Create camera motion", document)?;
    let action = author.document.animation.players[&camera]
        .actions
        .keys()
        .next()
        .ok_or("new camera action")?
        .clone();
    let clip_id = author.document.animation.players[&camera].actions[&action]
        .clip
        .clone();
    let original_rest = author.document.animation.rest_transforms.clone();
    let mut authored_runtime =
        pollster::block_on(workflow::instantiate_document(&author.document, &base))?;
    let mut posed_runtime =
        pollster::block_on(workflow::instantiate_document(&author.document, &base))?;
    let mut pose = PoseSession::new(&camera, &action, 0.0);
    let identity = |runtime: &LoadedScene| {
        let node = runtime.node(&mesh).expect("starter mesh binding");
        (
            runtime.scene.id(),
            runtime
                .scene
                .mesh(node)
                .expect("starter mesh component")
                .material,
        )
    };
    let author_identity = identity(&authored_runtime);
    let posed_identity = identity(&posed_runtime);
    let assert_identities = |author: &LoadedScene, posed: &LoadedScene| {
        assert_eq!(
            identity(author),
            author_identity,
            "author scene/material identity changed"
        );
        assert_eq!(
            identity(posed),
            posed_identity,
            "pose scene/material identity changed"
        );
    };

    for (time, position) in [
        (0.0, Vec3::new(4.0, 3.0, 7.0)),
        (2.0, Vec3::new(-4.0, 2.5, 5.0)),
        (4.0, Vec3::new(0.0, 4.0, 4.5)),
    ] {
        pose.time = time;
        pose.sample(&mut posed_runtime)?;
        let displayed = animation_pose::pose_document(&author.document, &posed_runtime);
        let editor_world = Mat4::look_at_rh(position, Vec3::new(0.0, 0.65, 0.0), Vec3::Y).inverse();
        let aligned = camera_editor::align_camera_to_view(&displayed, &camera, editor_world)?;
        let captured = transform(&aligned, &camera);
        animation_pose::set_transform(&mut posed_runtime, &camera, captured)?;
        assert!(matrix(captured).abs_diff_eq(editor_world, 2.0e-5));
        let candidate = authoring::record_transform(
            &author.document,
            &camera,
            &action,
            &camera,
            time,
            captured,
            TrsChannels::TR,
        )?;
        assert_eq!(
            candidate.nodes, original_nodes,
            "recording replaced authored node transforms"
        );
        assert_eq!(
            candidate.animation.rest_transforms, original_rest,
            "recording replaced rest defaults"
        );
        let mut edited = author.clone();
        edited.apply_document(&format!("Capture camera at {time} s"), candidate)?;
        install_session(
            &mut author,
            edited,
            &mut authored_runtime,
            &mut posed_runtime,
        )?;
        pose.sample(&mut posed_runtime)?;
        assert_identities(&authored_runtime, &posed_runtime);
        let recorded = animation_pose::pose_document(&author.document, &posed_runtime);
        assert!(matrix(transform(&recorded, &camera)).abs_diff_eq(matrix(captured), 2.0e-5));
    }
    let clip = &author.document.animation.clips[&clip_id];
    assert!((clip.duration - 4.0).abs() < f32::EPSILON);
    assert_eq!(clip.tracks.len(), 2, "camera recording must remain TR");
    assert!(
        clip.tracks
            .iter()
            .all(|track| track.times == [0.0, 2.0, 4.0])
    );
    let recorded_document = author.document.clone();
    let fingerprint = myth_editor::scene::recovery::fingerprint(&author)?;
    let mut capture = Capture::new()?;
    capture.stage("authored-default", &author, &mut authored_runtime, None)?;

    pose.time = 0.0;
    pose.sample(&mut posed_runtime)?;
    let frame_zero = capture.stage("0s", &author, &mut posed_runtime, Some(&pose))?;
    pose.time = 2.0;
    pose.sample(&mut posed_runtime)?;
    let frame_two = capture.stage("2s", &author, &mut posed_runtime, Some(&pose))?;
    assert_pixels_changed(&frame_zero, &frame_two);
    pose.time = 4.0;
    pose.sample(&mut posed_runtime)?;
    let frame_four = capture.stage("4s", &author, &mut posed_runtime, Some(&pose))?;
    assert_pixels_changed(&frame_two, &frame_four);
    let last_pose = animation_pose::pose_document(&author.document, &posed_runtime);
    pose.time = 6.0;
    pose.sample(&mut posed_runtime)?;
    let held_pose = animation_pose::pose_document(&author.document, &posed_runtime);
    assert!(
        matrix(transform(&last_pose, &camera))
            .abs_diff_eq(matrix(transform(&held_pose, &camera)), 1.0e-6)
    );
    assert!(
        (pose.time - 6.0).abs() < f32::EPSILON,
        "sampling clamped the authoring cursor"
    );

    // Ending pose mode returns to the dedicated authored runtime, not the last sample.
    capture.stage("end-pose", &author, &mut authored_runtime, None)?;
    let authored_pose = animation_pose::pose_document(&author.document, &authored_runtime);
    assert!(
        matrix(transform(&authored_pose, &camera)).abs_diff_eq(matrix(&original_camera), 1.0e-6)
    );
    assert_eq!(author.document, recorded_document);
    assert_eq!(author.document.nodes, original_nodes);
    assert_eq!(
        myth_editor::scene::recovery::fingerprint(&author)?,
        fingerprint
    );
    assert_identities(&authored_runtime, &posed_runtime);

    let removed = authoring::remove_action(&author.document, &camera, &action, true)?;
    let mut edited = author.clone();
    edited.apply_document("Remove camera animation", removed)?;
    install_session(
        &mut author,
        edited,
        &mut authored_runtime,
        &mut posed_runtime,
    )?;
    assert!(!author.document.animation.clips.contains_key(&clip_id));
    assert!(
        !author.document.animation.players[&camera]
            .actions
            .contains_key(&action)
    );
    let removed_document = author.document.clone();
    capture.stage("removed", &author, &mut authored_runtime, None)?;
    assert_identities(&authored_runtime, &posed_runtime);
    let mut edited = author.clone();
    assert!(edited.undo());
    install_session(
        &mut author,
        edited,
        &mut authored_runtime,
        &mut posed_runtime,
    )?;
    assert_eq!(
        author.document, recorded_document,
        "Undo did not restore the full animation"
    );
    assert_identities(&authored_runtime, &posed_runtime);
    let mut edited = author.clone();
    assert!(edited.redo());
    install_session(
        &mut author,
        edited,
        &mut authored_runtime,
        &mut posed_runtime,
    )?;
    assert_eq!(
        author.document, removed_document,
        "Redo did not remove the same animation"
    );
    assert_identities(&authored_runtime, &posed_runtime);
    let mut edited = author.clone();
    assert!(edited.undo());
    install_session(
        &mut author,
        edited,
        &mut authored_runtime,
        &mut posed_runtime,
    )?;
    assert_eq!(author.document, recorded_document);
    pose.time = 4.0;
    pose.sample(&mut posed_runtime)?;
    let restored_pose = animation_pose::pose_document(&author.document, &posed_runtime);
    assert!(
        matrix(transform(&restored_pose, &camera))
            .abs_diff_eq(matrix(transform(&last_pose, &camera)), 1.0e-6)
    );
    let restored = capture.stage("undo-restored-4s", &author, &mut posed_runtime, Some(&pose))?;
    assert_pixels_changed(&frame_zero, &restored);
    assert_identities(&authored_runtime, &posed_runtime);

    // M3c2 edits the same author and pose runtimes. Four keys move in one
    // transaction; the original second shot now lands at 3 s instead of 2 s.
    let selection = select_keys(&author.document, &clip_id, &[1, 2]);
    let moved = keys::move_keys(&author.document, &camera, &action, &selection, 1.0)?;
    let mut edited = author.clone();
    edited.apply_document("Move camera TR keys", moved)?;
    install_session(
        &mut author,
        edited,
        &mut authored_runtime,
        &mut posed_runtime,
    )?;
    assert!(
        author.document.animation.clips[&clip_id]
            .tracks
            .iter()
            .all(|track| track.times == [0.0, 3.0, 5.0])
    );
    pose.time = 2.0;
    pose.sample(&mut posed_runtime)?;
    let moved_frame = capture.stage(
        "timeline-moved-2s",
        &author,
        &mut posed_runtime,
        Some(&pose),
    )?;
    assert_pixels_changed(&frame_two, &moved_frame);
    assert_identities(&authored_runtime, &posed_runtime);

    let clipboard = keys::copy_keys(
        &author.document,
        &camera,
        &action,
        &select_keys(&author.document, &clip_id, &[1, 2]),
    )?;
    assert_eq!(clipboard.len(), 4);
    let pasted = keys::paste_keys(&author.document, &camera, &action, &clipboard, 6.0)?;
    let mut edited = author.clone();
    edited.apply_document("Paste camera TR keys", pasted)?;
    install_session(
        &mut author,
        edited,
        &mut authored_runtime,
        &mut posed_runtime,
    )?;
    let pasted_document = author.document.clone();
    assert!(
        author.document.animation.clips[&clip_id]
            .tracks
            .iter()
            .all(|track| track.times == [0.0, 3.0, 5.0, 6.0, 8.0])
    );
    pose.time = 6.0;
    pose.sample(&mut posed_runtime)?;
    let pasted_pose = animation_pose::pose_document(&author.document, &posed_runtime);
    let pasted_frame = capture.stage(
        "timeline-pasted-6s",
        &author,
        &mut posed_runtime,
        Some(&pose),
    )?;
    assert_pixels_changed(&frame_four, &pasted_frame);
    assert_identities(&authored_runtime, &posed_runtime);

    // Removing both channels at 6 s now holds the last shot through that time.
    // Undo restores both together, and Redo removes both together again.
    let deleted = keys::delete_keys(
        &author.document,
        &camera,
        &action,
        &select_keys(&author.document, &clip_id, &[3]),
    )?;
    let mut edited = author.clone();
    edited.apply_document("Delete camera TR keys", deleted)?;
    install_session(
        &mut author,
        edited,
        &mut authored_runtime,
        &mut posed_runtime,
    )?;
    let deleted_document = author.document.clone();
    assert!(
        author.document.animation.clips[&clip_id]
            .tracks
            .iter()
            .all(|track| track.times == [0.0, 3.0, 5.0, 8.0])
    );
    pose.sample(&mut posed_runtime)?;
    let deleted_pose = animation_pose::pose_document(&author.document, &posed_runtime);
    assert!(
        matrix(transform(&deleted_pose, &camera))
            .abs_diff_eq(matrix(transform(&last_pose, &camera)), 1.0e-6)
    );
    let deleted_frame = capture.stage(
        "timeline-deleted-6s",
        &author,
        &mut posed_runtime,
        Some(&pose),
    )?;
    assert_pixels_changed(&pasted_frame, &deleted_frame);
    assert_identities(&authored_runtime, &posed_runtime);

    for (redo, label) in [
        (false, "timeline-undo-6s"),
        (true, "timeline-redo-6s"),
        (false, "timeline-restored-6s"),
    ] {
        let mut edited = author.clone();
        assert!(if redo { edited.redo() } else { edited.undo() });
        install_session(
            &mut author,
            edited,
            &mut authored_runtime,
            &mut posed_runtime,
        )?;
        assert_eq!(
            &author.document,
            if redo {
                &deleted_document
            } else {
                &pasted_document
            }
        );
        pose.sample(&mut posed_runtime)?;
        let restored_pose = animation_pose::pose_document(&author.document, &posed_runtime);
        let expected_pose = if redo { &deleted_pose } else { &pasted_pose };
        assert!(
            matrix(transform(&restored_pose, &camera))
                .abs_diff_eq(matrix(transform(expected_pose, &camera)), 1.0e-6)
        );
        let frame = capture.stage(label, &author, &mut posed_runtime, Some(&pose))?;
        assert_pixels_changed(if redo { &pasted_frame } else { &deleted_frame }, &frame);
        assert_identities(&authored_runtime, &posed_runtime);
    }
    assert_eq!(author.document.nodes, original_nodes);
    assert_eq!(author.document.animation.rest_transforms, original_rest);
    let defaults = animation_pose::pose_document(&author.document, &authored_runtime);
    assert!(matrix(transform(&defaults, &camera)).abs_diff_eq(matrix(&original_camera), 1.0e-6));
    println!(
        "Animation authoring GPU smoke passed: camera TR recording, multi-track move/copy/paste/delete/Undo/Redo, actual camera-view pixel changes, hold beyond duration, author/rest isolation and stable scene/material identities without asset reloads."
    );
    Ok(())
}

fn select_keys(document: &SceneDocument, clip: &str, indices: &[usize]) -> Vec<KeyRef> {
    document.animation.clips[clip]
        .tracks
        .iter()
        .enumerate()
        .flat_map(|(track, value)| {
            indices.iter().map(move |&key| KeyRef {
                track,
                key,
                time: value.times[key],
            })
        })
        .collect()
}

fn install_session(
    author: &mut EditorSession,
    candidate: EditorSession,
    authored_runtime: &mut LoadedScene,
    posed_runtime: &mut LoadedScene,
) -> Result<(), Box<dyn Error>> {
    // Prepare both complete updates before touching either runtime, as the app does.
    let authored =
        animation_runtime_sync::prepare(&author.document, &candidate.document, authored_runtime)?;
    let posed =
        animation_runtime_sync::prepare(&author.document, &candidate.document, posed_runtime)?;
    authored.install(authored_runtime)?;
    posed.install(posed_runtime)?;
    *author = candidate;
    Ok(())
}

fn transform<'a>(document: &'a SceneDocument, id: &str) -> &'a TransformDocument {
    &document
        .nodes
        .iter()
        .find(|node| node.id == id)
        .expect("fixture node")
        .transform
}

fn matrix(transform: &TransformDocument) -> Mat4 {
    Mat4::from_scale_rotation_translation(
        Vec3::from_array(transform.scale),
        Quat::from_array(transform.rotation),
        Vec3::from_array(transform.translation),
    )
}

struct CapturedFrame {
    pixels: Vec<u8>,
    content: egui::Rect,
}

struct Capture {
    engine: Engine,
    context: egui::Context,
    ui_renderer: Renderer,
    state: UiState,
    viewport: Viewport,
    screen: ScreenDescriptor,
    frame: u32,
}

impl Capture {
    fn new() -> Result<Self, Box<dyn Error>> {
        let mut engine = Engine::default();
        pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
        let context = egui::Context::default();
        context.set_pixels_per_point(1.0);
        ui::configure_style(&context);
        let ui_renderer = Renderer::new(
            engine.renderer.device().ok_or("headless device")?,
            engine.renderer.surface_format().ok_or("headless format")?,
            RendererOptions::default(),
        );
        let mut state = UiState::default();
        state.dock = DockTab::Animation;
        state.inspector = InspectorTab::Object;
        state.animation_authoring = true;
        state.camera_view = CameraView::ActiveScene;
        state.camera_aspect = CameraAspect::Fixed;
        Ok(Self {
            engine,
            context,
            ui_renderer,
            state,
            viewport: Viewport::default(),
            screen: ScreenDescriptor {
                size_in_pixels: [WIDTH, HEIGHT],
                pixels_per_point: 1.0,
            },
            frame: 0,
        })
    }

    fn stage(
        &mut self,
        label: &str,
        session: &EditorSession,
        loaded: &mut LoadedScene,
        pose: Option<&PoseSession>,
    ) -> Result<CapturedFrame, Box<dyn Error>> {
        self.state.workbench.revision = session.revision();
        self.state.pose = pose.cloned();
        self.state.pose_document =
            pose.map(|_| Arc::new(animation_pose::pose_document(&session.document, loaded)));
        self.viewport.set_camera_view(CameraView::ActiveScene);
        self.viewport.set_camera_aspect(CameraAspect::Fixed);
        let mut content = egui::Rect::NOTHING;
        for _ in 0..8 {
            loaded.assets.process_loading_events();
            loaded.scene.prepare_render();
            self.state.runtime_cameras = Some(camera_editor::camera_ui_snapshot(loaded));
            let before = self.state.clone();
            let mut first = None;
            let output = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(WIDTH as f32, HEIGHT as f32),
                    )),
                    time: Some(f64::from(self.frame) / 60.0),
                    predicted_dt: 1.0 / 60.0,
                    focused: true,
                    ..Default::default()
                },
                |root| {
                    let mut state = before.clone();
                    let output = ui::draw(
                        root,
                        &mut state,
                        UiInput {
                            // The posed clone belongs only to the Inspector. Authoring must always
                            // receive the persistent document or Capture could corrupt rest defaults.
                            document: &session.document,
                            selection: session.selected.as_deref(),
                            path: session.path.as_deref(),
                            dirty: session.is_dirty(),
                            busy: false,
                            playing: false,
                            can_undo: session.can_undo(),
                            can_redo: session.can_redo(),
                            error: None,
                            preview: None,
                        },
                    );
                    if first.is_none() {
                        first = Some((state, output));
                    }
                },
            );
            let (state, ui_output) = first.ok_or("editor draw pass")?;
            self.state = state;
            assert!(
                ui_output.actions.is_empty(),
                "idle pose UI emitted an action: {:?}",
                ui_output.actions
            );
            assert!(
                self.state.pending_panels().is_empty(),
                "idle authoring created a draft"
            );
            if let Some(pose) = pose {
                assert!(
                    (self.state.workbench.time - pose.time).abs() < f32::EPSILON,
                    "timeline and Inspector diverged from the pose cursor"
                );
            }
            self.viewport.update(
                loaded,
                session.selected.as_deref(),
                &session.document,
                &self.context,
                ui_output.viewport,
                [WIDTH, HEIGHT],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                false,
            );
            content = self
                .viewport
                .content_rect()
                .ok_or("camera content rectangle")?;
            let active = loaded.scene.active_camera.ok_or("active camera")?;
            let aspect = loaded.scene.cameras[active].aspect();
            assert!(
                (content.aspect_ratio() - aspect).abs() < 0.002,
                "camera lens was stretched"
            );
            assert!(
                self.viewport.camera_status().is_none(),
                "Look Through fell back to the editor camera"
            );
            let camera = self
                .viewport
                .render_camera()
                .ok_or("viewport render camera")?;
            let primitives = self
                .context
                .tessellate(output.shapes, output.pixels_per_point);
            let device = self.engine.renderer.device().ok_or("device")?;
            let queue = self.engine.renderer.queue().ok_or("queue")?;
            for (id, delta) in &output.textures_delta.set {
                self.ui_renderer.update_texture(device, queue, *id, delta);
            }
            self.ui_renderer
                .update_buffers(device, queue, &primitives, &self.screen);
            let time = self.engine.frame_time();
            self.engine
                .renderer
                .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
                .ok_or("headless composition")?
                .add_custom_pass(HookStage::AfterPostProcess, |graph, blackboard| {
                    let surface_out = graph.add_pass("Animation authoring smoke UI", |builder| {
                        let target = builder
                            .mutate_texture(blackboard.surface_out, "Animation smoke surface");
                        (
                            CaptureUiNode {
                                renderer: &self.ui_renderer,
                                primitives: &primitives,
                                screen: &self.screen,
                                target,
                            },
                            target,
                        )
                    });
                    GraphBlackboard {
                        surface_out,
                        ..blackboard
                    }
                })
                .render();
            for id in &output.textures_delta.free {
                self.ui_renderer.free_texture(id);
            }
            self.frame += 1;
        }
        let pixels = self.engine.readback_pixels()?;
        let colors: BTreeSet<_> = sample_offsets(content)
            .map(|offset| [pixels[offset], pixels[offset + 1], pixels[offset + 2]])
            .collect();
        assert!(
            colors.len() > 16,
            "camera viewport contains no rendered scene variation"
        );
        let directory = std::env::current_dir()?.join("target");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join(format!("editor-animation-authoring-{label}.png"));
        image::save_buffer(&path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
        println!(
            "{} viewport={content:?} sampled_colors={}",
            path.display(),
            colors.len()
        );
        Ok(CapturedFrame { pixels, content })
    }
}

fn sample_offsets(content: egui::Rect) -> impl Iterator<Item = usize> {
    // Inset excludes UI panels, toolbar/letterbox edges and camera frame borders.
    let rect = content.shrink(32.0);
    assert!(
        rect.width() > 100.0 && rect.height() > 100.0,
        "camera viewport is too small"
    );
    (rect.top() as u32..rect.bottom() as u32)
        .step_by(4)
        .flat_map(move |y| {
            (rect.left() as u32..rect.right() as u32)
                .step_by(4)
                .map(move |x| ((y * WIDTH + x) * 4) as usize)
        })
}

fn assert_pixels_changed(before: &CapturedFrame, after: &CapturedFrame) {
    assert_eq!(
        before.content, after.content,
        "camera comparison must use the same fixed viewport"
    );
    let mut count = 0;
    let mut changed = 0;
    for offset in sample_offsets(before.content) {
        count += 1;
        let difference: u32 = (0..3)
            .map(|channel| {
                i32::from(before.pixels[offset + channel])
                    .abs_diff(i32::from(after.pixels[offset + channel]))
            })
            .sum();
        if difference > 24 {
            changed += 1;
        }
    }
    assert!(
        changed > count / 30,
        "camera motion did not change scene pixels: {changed}/{count}; UI pixels are excluded"
    );
    println!("Camera motion changed {changed}/{count} sampled scene pixels (UI excluded).");
}

struct CaptureUiNode<'a> {
    renderer: &'a Renderer,
    primitives: &'a [egui::ClippedPrimitive],
    screen: &'a ScreenDescriptor,
    target: TextureNodeId,
}

impl<'a> PassNode<'a> for CaptureUiNode<'a> {
    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let attachment = ctx
            .get_color_attachment(self.target, RenderTargetOps::Load, None)
            .expect("animation UI color target");
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("animation authoring smoke egui"),
            color_attachments: &[Some(attachment)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.renderer
            .render(&mut pass.forget_lifetime(), self.primitives, self.screen);
    }
}
