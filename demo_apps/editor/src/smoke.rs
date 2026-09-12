//! Render the actual editor UI and starter scene without creating a window.

use std::collections::BTreeSet;

use myth::gizmos::{GizmoMode, GizmoSpace};
use myth::prelude::Engine;
use myth::renderer::graph::core::context::ExecuteContext;
use myth::renderer::graph::core::node::PassNode;
use myth::renderer::graph::core::types::{RenderTargetOps, TextureNodeId};
use myth::renderer::graph::core::{GraphBlackboard, HookStage};
use myth_egui::{Renderer, RendererOptions, ScreenDescriptor};

use crate::session::EditorSession;
use crate::ui::{self, UiInput, UiState};
use crate::viewport::Viewport;
use crate::workflow;

const WIDTH: u32 = 1440;
const HEIGHT: u32 = 900;

/// An opt-in GPU smoke test, using the same document, panels and viewport as
/// the desktop application. The first three submitted frames warm up layout,
/// fonts and scene pipelines; the fourth frame is read back as a PNG.
pub fn run() -> myth::Result<()> {
    let base = std::env::current_dir().expect("editor smoke working directory");
    let session = EditorSession::new(base.clone()).expect("valid editor starter scene");
    let mut loaded = pollster::block_on(workflow::instantiate_document(
        &session.document,
        &session.asset_base,
    ))
    .expect("instantiate editor starter scene");
    let mut engine = Engine::default();
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;

    let context = egui::Context::default();
    context.set_pixels_per_point(1.0);
    ui::configure_style(&context);
    let mut state = UiState::default();
    let mut viewport = Viewport::default();
    let mut ui_renderer = Renderer::new(
        engine.renderer.device().expect("headless device"),
        engine
            .renderer
            .surface_format()
            .expect("headless target format"),
        RendererOptions::default(),
    );
    let screen = ScreenDescriptor {
        size_in_pixels: [WIDTH, HEIGHT],
        pixels_per_point: 1.0,
    };
    let screen_rect =
        egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(WIDTH as f32, HEIGHT as f32));
    let mut final_viewport = egui::Rect::NOTHING;

    for frame_index in 0..4 {
        engine.update(1.0 / 60.0);
        loaded.assets.process_loading_events();
        loaded.scene.update_matrix_world();
        let state_before = state.clone();
        let mut first_pass = None;
        let output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(screen_rect),
                time: Some(f64::from(frame_index) / 60.0),
                predicted_dt: 1.0 / 60.0,
                focused: true,
                ..Default::default()
            },
            |root| {
                let mut next_state = state_before.clone();
                let output = ui::draw(
                    root,
                    &mut next_state,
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
                    },
                );
                if first_pass.is_none() {
                    first_pass = Some((next_state, output));
                }
            },
        );
        let (next_state, ui_output) = first_pass.expect("editor UI produced a pass");
        state = next_state;
        assert!(
            ui_output.actions.is_empty(),
            "idle UI must not edit the document"
        );
        final_viewport = ui_output.viewport;
        assert!(
            final_viewport.width() >= 500.0 && final_viewport.height() >= 400.0,
            "editor panels left no usable viewport: {final_viewport:?}"
        );
        viewport.update(
            &mut loaded,
            session.selected.as_deref(),
            &session.document,
            &context,
            final_viewport,
            [WIDTH, HEIGHT],
            1.0,
            GizmoMode::Translate,
            GizmoSpace::World,
            false,
        );
        let camera = viewport.render_camera().expect("editor navigation camera");
        let primitives = context.tessellate(output.shapes, output.pixels_per_point);
        let device = engine.renderer.device().expect("headless device");
        let queue = engine.renderer.queue().expect("headless queue");
        for (id, delta) in &output.textures_delta.set {
            ui_renderer.update_texture(device, queue, *id, delta);
        }
        ui_renderer.update_buffers(device, queue, &primitives, &screen);

        let time = engine.frame_time();
        let composer = engine
            .renderer
            .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
            .expect("headless editor frame composition");
        composer
            .add_custom_pass(HookStage::AfterPostProcess, |graph, blackboard| {
                let surface_out = graph.add_pass("Editor smoke UI", |builder| {
                    let target =
                        builder.mutate_texture(blackboard.surface_out, "Editor smoke surface");
                    (
                        CaptureUiNode {
                            renderer: &ui_renderer,
                            primitives: &primitives,
                            screen: &screen,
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
        // Retain uploads across warm-up frames, and retire fonts only after
        // their final draw has reached queue submission.
        for id in &output.textures_delta.free {
            ui_renderer.free_texture(id);
        }
    }

    let pixels = engine.readback_pixels()?;
    assert_eq!(pixels.len(), (WIDTH * HEIGHT * 4) as usize);
    let colors: BTreeSet<[u8; 3]> = pixels
        .chunks_exact(4)
        .step_by(17)
        .map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    assert!(
        colors.len() > 64,
        "editor screenshot is empty or nearly monochrome ({} sampled colors)",
        colors.len()
    );
    let inset = final_viewport.shrink(40.0);
    let mut viewport_colors = BTreeSet::new();
    for y in (inset.top() as u32..inset.bottom() as u32).step_by(13) {
        for x in (inset.left() as u32..inset.right() as u32).step_by(13) {
            let offset = ((y * WIDTH + x) * 4) as usize;
            viewport_colors.insert([pixels[offset], pixels[offset + 1], pixels[offset + 2]]);
        }
    }
    assert!(
        viewport_colors.len() > 16,
        "editor viewport contains no rendered scene variation"
    );
    let directory = base.join("target");
    std::fs::create_dir_all(&directory).expect("create editor screenshot directory");
    let path = directory.join("editor-smoke.png");
    image::save_buffer(&path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("save editor screenshot");
    println!(
        "Editor GPU smoke passed: {} ({}x{}, viewport {:?}, {} sampled colors)",
        path.display(),
        WIDTH,
        HEIGHT,
        final_viewport,
        colors.len()
    );
    Ok(())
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
            .expect("editor smoke UI color target");
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("editor smoke egui"),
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
