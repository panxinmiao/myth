//! Opt-in GPU transition probe. Set MYTH_EDITOR_REGRESSION_GLB to a local model.
//! Retains one renderer, viewport camera and authoring instance across all stages.
//! Moves the imported root to [10, 0, 0] and scales it to [3, 3, 3] through the
//! same session/patch path as the Inspector. MYTH_EDITOR_REGRESSION_NODE selects
//! a different node by its full ID or exact name. MYTH_EDITOR_REGRESSION_OUTPUT_TAG
//! optionally distinguishes screenshot filenames between probes.
//! MYTH_EDITOR_REGRESSION_HISTORY enables repeated second-model import, move,
//! undo-move, undo-import cycles before Play (a number selects 1..=8 cycles).
//! The second model defaults to examples/assets/Michelle.glb; override it with
//! MYTH_EDITOR_REGRESSION_SECOND_GLB. Every step submits through the same renderer.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::PathBuf;

use myth::gizmos::{GizmoMode, GizmoSpace};
use myth::prelude::Engine;
use myth::renderer::graph::core::context::ExecuteContext;
use myth::renderer::graph::core::node::PassNode;
use myth::renderer::graph::core::types::{RenderTargetOps, TextureNodeId};
use myth::renderer::graph::core::{GraphBlackboard, HookStage};
use myth::resources::Input;
use myth_editor::animation::preview::PreviewCommand;
use myth_editor::animation::preview::PreviewController;
use myth_editor::scene::session::EditorSession;
use myth_editor::ui;
use myth_editor::ui::DockTab;
use myth_editor::ui::UiInput;
use myth_editor::ui::UiState;
use myth_editor::viewport::controller::Viewport;
use myth_editor::scene::workflow;
use myth_egui::{Renderer, RendererOptions, ScreenDescriptor};
use myth_scene_io::LoadedScene;

const WIDTH: u32 = 1440;
const HEIGHT: u32 = 900;
type ProbeResult<T> = Result<T, Box<dyn Error>>;

fn main() -> ProbeResult<()> {
    let source = PathBuf::from(
        std::env::var_os("MYTH_EDITOR_REGRESSION_GLB")
            .ok_or("Set MYTH_EDITOR_REGRESSION_GLB to a local GLB/glTF file")?,
    );
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let _entered = runtime.enter();
    let session = EditorSession::new(std::env::current_dir()?)?;
    let (mut session, mut authored) = pollster::block_on(workflow::import(session, source))?;
    let mut probe = Probe::new()?;
    let initial_root = session
        .selected
        .as_deref()
        .ok_or("Import did not select a root")?;
    let initial_bounds = authored
        .scene
        .subtree_world_bounds(authored.bindings.nodes[initial_root], &authored.assets)
        .ok_or("Imported model has no frameable bounds")?;
    probe.viewport.frame_bounds(&initial_bounds);
    probe.stage("before-edit", &session, &mut authored, None, 8)?;
    let requested_node = std::env::var("MYTH_EDITOR_REGRESSION_NODE").ok();
    let edited_node = if let Some(requested) = requested_node {
        session
            .document
            .nodes
            .iter()
            .find(|node| node.id == requested || node.name.as_deref() == Some(&requested))
            .ok_or("MYTH_EDITOR_REGRESSION_NODE did not match a node ID or name")?
            .id
            .clone()
    } else {
        session
            .selected
            .clone()
            .ok_or("Import did not select a root")?
    };
    let before = session.document.clone();
    let mut document = before.clone();
    let node = document
        .nodes
        .iter_mut()
        .find(|node| node.id == edited_node)
        .expect("selected edit target");
    node.transform.translation = [10.0, 0.0, 0.0];
    node.transform.scale = [3.0; 3];
    session.apply_document("Move and scale imported object", document)?;
    if myth_editor::scene::runtime_sync::can_patch(&before, &session.document) {
        myth_editor::scene::runtime_sync::patch(&mut authored, &before, &session.document)?;
        println!(
            "Patched authored transform: node={edited_node} translation=[10,0,0] scale=[3,3,3]"
        );
    } else {
        authored = pollster::block_on(workflow::instantiate_document(
            &session.document,
            &session.asset_base,
        ))?;
        println!(
            "Rebuilt authored transform: node={edited_node} translation=[10,0,0] scale=[3,3,3]"
        );
    }
    let root = session
        .selected
        .as_deref()
        .ok_or("Import did not select a root")?
        .to_owned();
    authored.scene.prepare_render();
    let bounds = authored
        .scene
        .subtree_world_bounds(authored.bindings.nodes[&root], &authored.assets)
        .ok_or("Imported model has no frameable bounds")?;
    probe.viewport.frame_bounds(&bounds);
    // This explicit Frame Selected follows the authored edit. Every subsequent
    // transition must retain this camera while reusing the warmed GPU caches.
    probe.baseline_view = None;
    println!("Framed edited object: root={root} bounds={bounds:?}");
    let mut author_pixels = probe.stage("author", &session, &mut authored, None, 8)?;
    if let Ok(history) = std::env::var("MYTH_EDITOR_REGRESSION_HISTORY")
        && !history.is_empty()
        && history != "0"
    {
        let cycles = history.parse::<usize>().unwrap_or(2).clamp(1, 8);
        replay_history(&mut probe, &mut session, &mut authored, cycles)?;
        author_pixels = probe.stage("history-restored", &session, &mut authored, None, 8)?;
    }
    let mut preview = pollster::block_on(workflow::instantiate_preview(
        &session.document,
        &session.asset_base,
    ))?;
    println!(
        "Retained scene IDs: author={} preview={}",
        authored.scene.id(),
        preview.scene.id()
    );
    let mut controller = PreviewController::default();
    let scene_pixels = probe.stage(
        "scene-play",
        &session,
        &mut preview,
        Some(&mut controller),
        8,
    )?;
    probe.compare("author -> scene-play", &author_pixels, &scene_pixels);
    let selected = session
        .document
        .animation
        .players
        .iter()
        .flat_map(|(player, data)| data.actions.keys().map(move |action| (player, action)))
        .next();
    if let Some((player, action)) = selected {
        controller
            .apply(
                PreviewCommand::PlayAction {
                    player: player.clone(),
                    action: action.clone(),
                },
                &mut preview,
                &Input::default(),
            )
            .map_err(std::io::Error::other)?;
        let action_pixels = probe.stage(
            "action-play",
            &session,
            &mut preview,
            Some(&mut controller),
            60,
        )?;
        probe.compare("scene-play -> action-play", &scene_pixels, &action_pixels);
        println!(
            "Action cursor: {:?}",
            controller.status(&preview).actions[player][action]
        );
    } else {
        println!("No imported animation action; action-play stage skipped.");
    }
    let restored_pixels = probe.stage("author-restored", &session, &mut authored, None, 8)?;
    probe.compare(
        "author -> author-restored",
        &author_pixels,
        &restored_pixels,
    );
    Ok(())
}

fn replay_history(
    probe: &mut Probe,
    session: &mut EditorSession,
    authored: &mut LoadedScene,
    cycles: usize,
) -> ProbeResult<()> {
    let second = std::env::var_os("MYTH_EDITOR_REGRESSION_SECOND_GLB").map_or_else(
        || {
            std::env::current_dir()
                .expect("workspace")
                .join("examples/assets/Michelle.glb")
        },
        PathBuf::from,
    );
    let initial = session.document.clone();
    for cycle in 0..cycles {
        let (next_session, next_loaded) =
            pollster::block_on(workflow::import(session.clone(), second.clone()))?;
        *session = next_session;
        *authored = next_loaded;
        let second_root = session
            .selected
            .clone()
            .ok_or("Second import did not select its root")?;
        println!("history[{cycle}] imported second root={second_root}");
        probe.stage(
            &format!("history-{cycle}-import"),
            session,
            authored,
            None,
            8,
        )?;

        let before_move = session.document.clone();
        let mut moved = before_move.clone();
        let node = moved
            .nodes
            .iter_mut()
            .find(|node| node.id == second_root)
            .expect("second model root");
        node.transform.translation = [8.0, 0.0, 1.0];
        node.transform.scale = [2.0; 3];
        session.apply_document("Move second model", moved)?;
        install_history_document(&before_move, session, authored)?;
        probe.stage(&format!("history-{cycle}-move"), session, authored, None, 8)?;

        let before_undo = session.document.clone();
        assert!(session.undo(), "second model move must be undoable");
        install_history_document(&before_undo, session, authored)?;
        assert_eq!(
            session.document, before_move,
            "undo move must keep imported content"
        );
        probe.stage(
            &format!("history-{cycle}-undo-move"),
            session,
            authored,
            None,
            8,
        )?;

        let before_remove = session.document.clone();
        assert!(session.undo(), "second model import must be undoable");
        install_history_document(&before_remove, session, authored)?;
        assert_eq!(
            session.document, initial,
            "undo import must recover the edited first model"
        );
        probe.stage(
            &format!("history-{cycle}-undo-import"),
            session,
            authored,
            None,
            8,
        )?;
    }
    Ok(())
}

fn install_history_document(
    before: &myth_scene_io::SceneDocument,
    session: &EditorSession,
    loaded: &mut LoadedScene,
) -> ProbeResult<()> {
    if myth_editor::scene::runtime_sync::can_patch(before, &session.document) {
        myth_editor::scene::runtime_sync::patch(loaded, before, &session.document)?;
        println!("history installation: patched scene={}", loaded.scene.id());
    } else {
        *loaded = pollster::block_on(workflow::instantiate_document(
            &session.document,
            &session.asset_base,
        ))?;
        println!("history installation: rebuilt scene={}", loaded.scene.id());
    }
    Ok(())
}

struct Probe {
    engine: Engine,
    context: egui::Context,
    state: UiState,
    viewport: Viewport,
    ui_renderer: Renderer,
    screen: ScreenDescriptor,
    frame: u32,
    rect: egui::Rect,
    baseline_view: Option<glam::Mat4>,
    output_tag: String,
}

impl Probe {
    fn new() -> ProbeResult<Self> {
        let mut engine = Engine::default();
        pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
        let context = egui::Context::default();
        context.set_pixels_per_point(1.0);
        ui::configure_style(&context);
        let mut state = UiState::default();
        state.dock = DockTab::Animation;
        let ui_renderer = Renderer::new(
            engine.renderer.device().expect("headless device"),
            engine.renderer.surface_format().expect("headless format"),
            RendererOptions::default(),
        );
        Ok(Self {
            engine,
            context,
            state,
            viewport: Viewport::default(),
            ui_renderer,
            screen: ScreenDescriptor {
                size_in_pixels: [WIDTH, HEIGHT],
                pixels_per_point: 1.0,
            },
            frame: 0,
            rect: egui::Rect::NOTHING,
            baseline_view: None,
            output_tag: std::env::var("MYTH_EDITOR_REGRESSION_OUTPUT_TAG")
                .unwrap_or_default()
                .chars()
                .filter(|character| {
                    character.is_ascii_alphanumeric() || matches!(character, '-' | '_')
                })
                .collect(),
        })
    }

    fn stage(
        &mut self,
        name: &str,
        session: &EditorSession,
        loaded: &mut LoadedScene,
        mut controller: Option<&mut PreviewController>,
        frames: u32,
    ) -> ProbeResult<Vec<u8>> {
        for index in 0..frames {
            let playing = controller.is_some();
            self.engine.update(1.0 / 60.0);
            loaded.assets.process_loading_events();
            if let Some(controller) = controller.as_deref_mut() {
                controller.advance(loaded, &Input::default(), 1.0 / 60.0);
            }
            loaded.scene.prepare_render();
            self.state.reconcile(&session.document);
            let status = controller
                .as_ref()
                .map(|controller| controller.status(loaded));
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
                    ..egui::RawInput::default()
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
                            playing,
                            can_undo: session.can_undo(),
                            can_redo: session.can_redo(),
                            error: None,
                            preview: status.as_ref(),
                        },
                    );
                    if first.is_none() {
                        first = Some((state, output));
                    }
                },
            );
            let (state, ui_output) = first.expect("editor UI pass");
            assert!(
                ui_output.actions.is_empty(),
                "idle diagnostic UI emitted commands"
            );
            self.state = state;
            self.rect = ui_output.viewport;
            self.viewport.update(
                loaded,
                if playing {
                    None
                } else {
                    session.selected.as_deref()
                },
                &session.document,
                &self.context,
                self.rect,
                [WIDTH, HEIGHT],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                false,
            );
            let camera = self.viewport.render_camera().expect("editor camera");
            if let Some(baseline) = self.baseline_view {
                assert!(
                    camera.view_matrix.abs_diff_eq(baseline, 1.0e-6),
                    "viewport camera moved between stages"
                );
            } else {
                self.baseline_view = Some(camera.view_matrix);
            }
            if index == 0 || index + 1 == frames {
                report_meshes(name, index, session, loaded, &camera);
            }
            let primitives = self
                .context
                .tessellate(output.shapes, output.pixels_per_point);
            let device = self.engine.renderer.device().expect("device");
            let queue = self.engine.renderer.queue().expect("queue");
            for (id, delta) in &output.textures_delta.set {
                self.ui_renderer.update_texture(device, queue, *id, delta);
            }
            self.ui_renderer
                .update_buffers(device, queue, &primitives, &self.screen);
            let time = self.engine.frame_time();
            let composer = self
                .engine
                .renderer
                .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
                .ok_or("Renderer did not begin a headless frame")?;
            composer
                .add_custom_pass(HookStage::AfterPostProcess, |graph, blackboard| {
                    let surface_out = graph.add_pass("Transition probe UI", |builder| {
                        let target = builder
                            .mutate_texture(blackboard.surface_out, "Transition probe surface");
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
            if (index == 0 || index + 1 == frames)
                && let Some(diagnostics) = self.engine.renderer.latest_rdg_diagnostics()
            {
                println!(
                    "{name}[{index}] outcome={:?} submitted={} extracted_items={} rebuild={:?}",
                    diagnostics.outcome(),
                    diagnostics.queue_submitted(),
                    diagnostics.render_world().render_item_count(),
                    diagnostics.render_world().rebuild_reason()
                );
            }
            self.frame += 1;
        }
        let pixels = self.engine.readback_pixels()?;
        let filename = if self.output_tag.is_empty() {
            format!("editor-model-{name}.png")
        } else {
            format!("editor-model-{}-{name}.png", self.output_tag)
        };
        let path = std::env::current_dir()?.join("target").join(filename);
        std::fs::create_dir_all(path.parent().expect("target directory"))?;
        image::save_buffer(&path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
        let colors: BTreeSet<_> = self
            .crop_offsets()
            .map(|offset| [pixels[offset], pixels[offset + 1], pixels[offset + 2]])
            .collect();
        println!(
            "Saved {} viewport={:?} sampled_colors={}",
            path.display(),
            self.rect,
            colors.len()
        );
        Ok(pixels)
    }

    fn crop_offsets(&self) -> impl Iterator<Item = usize> {
        let rect = self.rect.shrink(30.0);
        (rect.top() as u32..rect.bottom() as u32)
            .step_by(5)
            .flat_map(move |y| {
                (rect.left() as u32..rect.right() as u32)
                    .step_by(5)
                    .map(move |x| ((y * WIDTH + x) * 4) as usize)
            })
    }

    fn compare(&self, label: &str, before: &[u8], after: &[u8]) {
        let mut difference = 0_u64;
        let mut changed = 0_usize;
        let mut count = 0_usize;
        for offset in self.crop_offsets() {
            let delta: u64 = (0..3)
                .map(|channel| {
                    u64::from(before[offset + channel].abs_diff(after[offset + channel]))
                })
                .sum();
            difference += delta;
            changed += usize::from(delta > 24);
            count += 1;
        }
        println!(
            "{label}: viewport_mean_abs_channel_delta={:.4} materially_changed_pixels={changed}/{count}",
            difference as f64 / (count.max(1) * 3) as f64
        );
    }
}

fn report_meshes(
    name: &str,
    frame: u32,
    session: &EditorSession,
    loaded: &LoadedScene,
    camera: &myth::scene::RenderCamera,
) {
    let root = session.selected.as_deref().expect("import root");
    let prefix = format!("{root}/");
    let mut total = 0;
    let mut visible = 0;
    let mut ready = 0;
    let mut frustum = 0;
    for (id, handle) in &loaded.bindings.nodes {
        if !id.starts_with(&prefix) {
            continue;
        }
        let Some(mesh) = loaded.scene.meshes.get(*handle) else {
            continue;
        };
        total += 1;
        let node = loaded.scene.node(*handle).expect("bound node");
        if !node.visible || !mesh.visible {
            continue;
        }
        visible += 1;
        let Some(geometry) = loaded.assets.geometries.get(mesh.geometry) else {
            continue;
        };
        if loaded.assets.materials.get(mesh.material).is_none() {
            continue;
        }
        ready += 1;
        let bounds = loaded
            .scene
            .skins
            .get(*handle)
            .and_then(|skin| loaded.scene.skeleton_pool.get(skin.skeleton))
            .and_then(|skeleton| skeleton.local_bounds())
            .map_or_else(
                || geometry.bounding_box.transform(node.world_matrix()),
                |local| local.transform(node.world_matrix()),
            );
        if !bounds.is_finite() || camera.frustum.intersects_aabb(&bounds) {
            frustum += 1;
        }
    }
    println!(
        "{name}[{frame}] scene={} imported_meshes={total} visible={visible} assets_ready={ready} cpu_frustum_candidates={frustum} camera={:?}",
        loaded.scene.id(),
        camera.position
    );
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
            .expect("UI target");
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Transition probe egui"),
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
