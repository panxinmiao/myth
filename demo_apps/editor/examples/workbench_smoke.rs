//! Opt-in GPU workbench smoke using the real editor UI and material renderer.
//! Run from the workspace: cargo run -p myth_editor --example workbench_smoke

use std::collections::BTreeSet;
use std::error::Error;

use myth::gizmos::{GizmoMode, GizmoSpace};
use myth::prelude::Engine;
use myth::renderer::graph::core::context::ExecuteContext;
use myth::renderer::graph::core::node::PassNode;
use myth::renderer::graph::core::types::{RenderTargetOps, TextureNodeId};
use myth::renderer::graph::core::{GraphBlackboard, HookStage};
use myth_editor::camera_editor::{CameraAspect, CameraView};
use myth_editor::material_assets;
use myth_editor::material_editor::{self, MaterialKind};
use myth_editor::session::EditorSession;
use myth_editor::ui::{self, DockTab, InspectorTab, UiInput, UiState};
use myth_editor::viewport::Viewport;
use myth_editor::workflow;
use myth_egui::{Renderer, RendererOptions, ScreenDescriptor};
use myth_scene_io::{AssetDocument, LoadedScene, MaterialDocument};

const WIDTH: u32 = 1440;
const HEIGHT: u32 = 900;

fn main() -> Result<(), Box<dyn Error>> {
    let base = std::env::current_dir()?;
    let mut author = EditorSession::new(base.clone())?;
    for kind in [
        MaterialKind::Physical,
        MaterialKind::Phong,
        MaterialKind::Unlit,
    ] {
        let (document, id) = material_editor::create_material(&author.document, kind, None)?;
        let document = material_editor::rename_material(
            &document,
            &id,
            &format!("Unbound {} sample", kind.label()),
        )?;
        author.apply_document("Create material asset", document)?;
    }
    let selected = author.selected.as_deref().ok_or("starter mesh selection")?;
    let material_id = author
        .document
        .nodes
        .iter()
        .find(|node| node.id == selected)
        .and_then(|node| node.mesh.as_ref())
        .ok_or("selected starter mesh")?
        .material
        .clone();
    let original = author.document.clone();
    let original_fingerprint = myth_editor::recovery::fingerprint(&author)?;
    let mut author_loaded =
        pollster::block_on(workflow::instantiate_document(&author.document, &base))?;
    let mut capture = Capture::new()?;
    capture.state.dock = DockTab::Materials;
    capture.state.inspector = InspectorTab::Material;
    capture.state.selected_asset = Some(material_id.clone());
    capture.stage("material-library", &author, &mut author_loaded, false)?;

    let mut sample = pollster::block_on(material_assets::instantiate_preview(
        &author.document,
        &material_id,
        &base,
    ))?;
    capture.state.material_preview = Some(material_id.clone());
    let blue = capture.stage("material-sphere-blue", &author, &mut sample, true)?;
    let mut changed_document = author.document.clone();
    let Some(AssetDocument::Material(MaterialDocument::Physical(material))) =
        changed_document.assets.get_mut(&material_id)
    else {
        return Err("starter material must be physical".into());
    };
    material.data.parameters.color = [0.9, 0.15, 0.035, 1.0];
    material.data.parameters.roughness = 0.16;
    material.data.parameters.metalness = 0.65;
    let changed_session = EditorSession::from_document(changed_document, base.clone(), None)?;
    let mut changed_sample = pollster::block_on(material_assets::instantiate_preview(
        &changed_session.document,
        &material_id,
        &base,
    ))?;
    let orange = capture.stage(
        "material-sphere-orange",
        &changed_session,
        &mut changed_sample,
        true,
    )?;
    capture.assert_pixels_changed(&blue, &orange);
    assert_eq!(
        author.document, original,
        "isolated sample authoring must not replace the real session"
    );
    assert_eq!(
        myth_editor::recovery::fingerprint(&author)?,
        original_fingerprint
    );
    assert_eq!(
        author_loaded
            .scene
            .mesh(author_loaded.node(selected).ok_or("starter mesh")?)
            .ok_or("starter mesh component")?
            .material,
        author_loaded.bindings.assets.materials[&material_id]
    );

    capture.state.material_preview = None;
    capture.state.camera_view = CameraView::ActiveScene;
    capture.state.camera_aspect = CameraAspect::Fixed;
    capture.state.inspector = InspectorTab::Object;
    let camera_id = author
        .document
        .active_camera
        .clone()
        .ok_or("starter camera")?;
    let mut camera_document = author.document.clone();
    let camera = camera_document
        .nodes
        .iter_mut()
        .find(|node| node.id == camera_id)
        .and_then(|node| node.camera.as_mut())
        .ok_or("camera component")?;
    camera.aspect = 16.0 / 9.0;
    camera.fov_radians = 65.0_f32.to_radians();
    let mut wide_session = EditorSession::from_document(camera_document, base.clone(), None)?;
    wide_session.selected = Some(camera_id.clone());
    let mut wide = pollster::block_on(workflow::instantiate_document(
        &wide_session.document,
        &base,
    ))?;
    capture.stage("scene-camera-wide", &wide_session, &mut wide, false)?;
    let mut portrait_document = wide_session.document.clone();
    let camera = portrait_document
        .nodes
        .iter_mut()
        .find(|node| node.id == camera_id)
        .and_then(|node| node.camera.as_mut())
        .ok_or("camera component")?;
    camera.aspect = 9.0 / 16.0;
    camera.fov_radians = 35.0_f32.to_radians();
    let mut portrait_session = EditorSession::from_document(portrait_document, base.clone(), None)?;
    portrait_session.selected = Some(camera_id);
    let mut portrait = pollster::block_on(workflow::instantiate_document(
        &portrait_session.document,
        &base,
    ))?;
    capture.stage(
        "scene-camera-portrait",
        &portrait_session,
        &mut portrait,
        false,
    )?;
    assert_eq!(author.document, original);
    println!(
        "Workbench GPU smoke passed: material library, real sphere changes, authoring isolation and camera aspect samples."
    );
    Ok(())
}

struct Capture {
    engine: Engine,
    context: egui::Context,
    ui_renderer: Renderer,
    state: UiState,
    viewport: Viewport,
    screen: ScreenDescriptor,
    frame: u32,
    content: egui::Rect,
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
        Ok(Self {
            engine,
            context,
            ui_renderer,
            state: UiState::default(),
            viewport: Viewport::default(),
            screen: ScreenDescriptor {
                size_in_pixels: [WIDTH, HEIGHT],
                pixels_per_point: 1.0,
            },
            frame: 0,
            content: egui::Rect::NOTHING,
        })
    }

    fn stage(
        &mut self,
        label: &str,
        session: &EditorSession,
        loaded: &mut LoadedScene,
        material: bool,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        self.viewport.set_camera_view(if material {
            CameraView::ActiveScene
        } else {
            self.state.camera_view.clone()
        });
        self.viewport.set_camera_aspect(if material {
            CameraAspect::Fixed
        } else {
            self.state.camera_aspect
        });
        let aspect = loaded
            .scene
            .active_camera
            .and_then(|id| loaded.scene.cameras.get(id))
            .map(myth::Camera::aspect);
        if material {
            self.state.material_preview_aspect = aspect.ok_or("material camera aspect")?;
        }
        for _ in 0..8 {
            loaded.assets.process_loading_events();
            loaded.scene.prepare_render();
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
                "idle editor UI emitted an action"
            );
            assert!(
                self.state.pending_panels().is_empty(),
                "idle editor UI created a draft"
            );
            self.viewport.update(
                loaded,
                if material {
                    None
                } else {
                    session.selected.as_deref()
                },
                &session.document,
                &self.context,
                ui_output.viewport,
                [WIDTH, HEIGHT],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                false,
            );
            self.content = self.viewport.content_rect().unwrap_or(ui_output.viewport);
            if (material || self.state.camera_view == CameraView::ActiveScene)
                && let Some(aspect) = aspect
            {
                assert!(
                    (self.content.aspect_ratio() - aspect).abs() < 0.002,
                    "authored camera aspect was stretched"
                );
            }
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
                    let surface_out = graph.add_pass("Workbench smoke UI", |builder| {
                        let target = builder
                            .mutate_texture(blackboard.surface_out, "Workbench smoke surface");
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
        let colors: BTreeSet<_> = self
            .sample_offsets()
            .map(|offset| [pixels[offset], pixels[offset + 1], pixels[offset + 2]])
            .collect();
        assert!(
            colors.len() > 16,
            "material/camera viewport has no rendered variation"
        );
        let directory = std::env::current_dir()?.join("target");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join(format!("editor-workbench-{label}.png"));
        image::save_buffer(&path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
        println!(
            "{} viewport={:?} sampled_colors={}",
            path.display(),
            self.content,
            colors.len()
        );
        Ok(pixels)
    }

    fn sample_offsets(&self) -> impl Iterator<Item = usize> {
        let rect = self.content.shrink(25.0);
        (rect.top() as u32..rect.bottom() as u32)
            .step_by(4)
            .flat_map(move |y| {
                (rect.left() as u32..rect.right() as u32)
                    .step_by(4)
                    .map(move |x| ((y * WIDTH + x) * 4) as usize)
            })
    }

    fn assert_pixels_changed(&self, before: &[u8], after: &[u8]) {
        let mut count = 0;
        let mut changed = 0;
        for offset in self.sample_offsets() {
            count += 1;
            if (0..3)
                .map(|channel| {
                    i32::from(before[offset + channel]).abs_diff(i32::from(after[offset + channel]))
                })
                .sum::<u32>()
                > 24
            {
                changed += 1;
            }
        }
        assert!(
            changed > count / 30,
            "changing actual material parameters did not alter the rendered sphere: {changed}/{count}"
        );
        println!("Material parameter change affected {changed}/{count} sampled viewport pixels.");
    }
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
            .expect("workbench UI color target");
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("workbench smoke egui"),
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
