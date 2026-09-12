//! Native frontend: execute UI commands once, then render the isolated session.
use std::any::Any;
use std::future::Future;
use std::path::PathBuf;

use egui::{Key, Modifiers};
use myth::gizmos::{GizmoMode, GizmoPhase, GizmoSpace};
use myth::prelude::*;
use myth::scene_io::{LoadedScene, Result as IoResult};
use myth_egui::{UiPass, UiPassNode};
use tokio::task::JoinHandle;
use winit::event::WindowEvent;

use crate::runtime_sync;
use crate::session::EditorSession;
use crate::ui::{self, TransformMode, TransformSpace, UiAction, UiInput, UiState};
use crate::viewport::Viewport;
use crate::workflow;

#[derive(Clone)]
enum Intent {
    New,
    Open(Option<PathBuf>),
    Exit,
}

enum TaskResult {
    Cancelled,
    Install {
        session: Box<EditorSession>,
        loaded: Box<LoadedScene>,
        saved: bool,
    },
    Preview(Box<LoadedScene>),
}

#[derive(Clone, Copy)]
enum UnsavedChoice {
    Save,
    Discard,
    Cancel,
}

pub struct EditorApp {
    session: EditorSession,
    loaded: LoadedScene,
    preview: Option<LoadedScene>,
    ui_pass: UiPass,
    ui_state: UiState,
    viewport: Viewport,
    task: Option<JoinHandle<IoResult<TaskResult>>>,
    modal: Option<Intent>,
    after_save: Option<Intent>,
    error: Option<String>,
    inspector_edit: bool,
    exit: bool,
}

impl AppHandler for EditorApp {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let native = native_window(window);
        let gpu = engine.renderer.wgpu_ctx().expect("initialized renderer");
        let ui_pass = UiPass::new(&gpu.device, gpu.surface_view_format, native);
        ui::configure_style(ui_pass.context());
        let session = EditorSession::new(std::env::current_dir().expect("working directory"))
            .expect("valid built-in editor scene");
        let loaded = pollster::block_on(workflow::instantiate_document(
            &session.document,
            &session.asset_base,
        ))
        .expect("instantiate built-in editor scene");
        let mut app = Self {
            session,
            loaded,
            preview: None,
            ui_pass,
            ui_state: UiState::default(),
            viewport: Viewport::default(),
            task: None,
            modal: None,
            after_save: None,
            error: None,
            inspector_edit: false,
            exit: false,
        };
        if let Some(path) = std::env::args_os().nth(1) {
            app.perform(Intent::Open(Some(PathBuf::from(path))));
        }
        app
    }

    fn on_event(&mut self, _engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        if matches!(event, WindowEvent::CloseRequested) {
            self.request(Intent::Exit);
            return true;
        }
        if let WindowEvent::Resized(size) = event {
            self.ui_pass
                .resize(size.width, size.height, window.scale_factor());
        }
        if let WindowEvent::DroppedFile(path) = event {
            if path.extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf")
            }) {
                self.import(Some(path.clone()));
            } else {
                self.request(Intent::Open(Some(path.clone())));
            }
            return true;
        }
        self.ui_pass.handle_input(native_window(window), event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.poll_task();
        let busy = self.task.is_some() || self.viewport.is_dragging();
        let state_before = self.ui_state.clone();
        let ui_frame = self.ui_pass.begin_frame(native_window(window));
        let ((state, output, choice), rendered) = ui_frame.run(|root| {
            // Repeat layout from the same state on egui discard passes. Only
            // the first returned action list is executed after run completes.
            let mut state = state_before.clone();
            let output = ui::draw(
                root,
                &mut state,
                UiInput {
                    document: &self.session.document,
                    selection: self.session.selected.as_deref(),
                    path: self.session.path.as_deref(),
                    dirty: self.session.is_dirty(),
                    busy,
                    playing: self.preview.is_some(),
                    can_undo: self.session.can_undo(),
                    can_redo: self.session.can_redo(),
                    error: self.error.as_deref(),
                },
            );
            let choice = self.modal.as_ref().and_then(|_| unsaved_dialog(root.ctx()));
            (state, output, choice)
        });
        self.ui_pass.end_frame(native_window(window), rendered);
        self.ui_state = state;
        if let Some(choice) = choice {
            self.resolve_unsaved(choice);
        }
        let ctx = self.ui_pass.context().clone();
        if self.modal.is_none() && self.task.is_none() && !self.viewport.is_dragging() {
            if self.inspector_edit && !output.inspector_editing {
                self.finish_inspector();
            }
            for action in output.actions {
                self.action(action, output.inspector_editing);
            }
            for action in shortcuts(&ctx, self.preview.is_some(), &mut self.ui_state) {
                self.action(action, false);
            }
        }
        self.loaded.assets.process_loading_events();
        if let Some(preview) = &mut self.preview {
            preview.assets.process_loading_events();
            preview.scene.update(&engine.input, frame.dt);
        }
        let playing = self.preview.is_some();
        let selected = (!playing)
            .then_some(self.session.selected.as_deref())
            .flatten();
        let visible = self.preview.as_mut().unwrap_or(&mut self.loaded);
        let (width, height) = engine.size();
        let view = self.viewport.update(
            visible,
            selected,
            &self.session.document,
            &ctx,
            output.viewport,
            [width, height],
            ctx.pixels_per_point(),
            match self.ui_state.mode {
                TransformMode::Translate => GizmoMode::Translate,
                TransformMode::Rotate => GizmoMode::Rotate,
                TransformMode::Scale => GizmoMode::Scale,
            },
            match self.ui_state.space {
                TransformSpace::Local => GizmoSpace::Local,
                TransformSpace::World => GizmoSpace::World,
            },
            self.task.is_none()
                && self.modal.is_none()
                && !self.inspector_edit
                && (output.viewport_interacting
                    || self.viewport.is_dragging()
                    || !output
                        .pointer_position
                        .is_some_and(|point| output.viewport.contains(point))),
        );
        if !playing && self.task.is_none() && self.modal.is_none() {
            if let Some(selection) = view.selection {
                self.session.selected = selection;
            }
            if let Some(edit) = view.transform {
                // A drag previews runtime only; Commit stores exactly one
                // authored document edit. Cancel is restored by Viewport.
                if edit.phase == GizmoPhase::Commit {
                    if let Some(handle) = self.loaded.node(&edit.node)
                        && let Ok(before) = edit.before.to_runtime()
                    {
                        self.loaded
                            .scene
                            .edit_node_transform(handle, |transform| *transform = before);
                    }
                    let mut candidate = self.session.clone();
                    let mut document = candidate.document.clone();
                    if let Some(node) = document.nodes.iter_mut().find(|node| node.id == edit.node)
                    {
                        node.transform = edit.after;
                        match candidate.apply_document("Transform object", document) {
                            Ok(_) => self.install_candidate(candidate),
                            Err(error) => self.error = Some(error.to_string()),
                        }
                    }
                }
            }
            if let Some(status) = view.status {
                self.error = Some(status);
            }
        }
        let name = self
            .session
            .path
            .as_deref()
            .and_then(|p| p.file_name())
            .map_or_else(
                || "Untitled".into(),
                |name| name.to_string_lossy().into_owned(),
            );
        window.set_title(&format!(
            "{}{} - Myth Editor{}",
            name,
            if self.session.is_dirty() { " *" } else { "" },
            if playing { " [Preview]" } else { "" }
        ));
    }

    fn should_exit(&self) -> bool {
        self.exit
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        use myth::renderer::graph::core::{GraphBlackboard, HookStage};
        let Some(camera) = self.viewport.render_camera() else {
            return;
        };
        let loaded = self.preview.as_mut().unwrap_or(&mut self.loaded);
        loaded.scene.prepare_render();
        let time = engine.frame_time();
        let Some(composer) =
            engine
                .renderer
                .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
        else {
            return;
        };
        self.ui_pass
            .resolve_textures(composer.device(), composer.resource_manager());
        let ui_pass = &mut self.ui_pass;
        composer
            .add_custom_pass(HookStage::AfterPostProcess, move |graph, blackboard| {
                let surface_out = graph.add_pass("Editor UI", |builder| {
                    let target = builder.mutate_texture(blackboard.surface_out, "Editor surface");
                    (
                        UiPassNode {
                            pass: ui_pass,
                            target_tex: target,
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
    }
}

impl EditorApp {
    fn finish_inspector(&mut self) {
        if self.inspector_edit {
            self.inspector_edit = false;
            if let Err(error) = self.session.commit_edit("Edit properties") {
                self.error = Some(error.to_string());
                let candidate = self.session.clone();
                self.rebuild(candidate);
            }
        }
    }

    fn action(&mut self, action: UiAction, editing: bool) {
        if matches!(action, UiAction::ClearError) {
            self.error = None;
            return;
        }
        if self.task.is_some() || self.modal.is_some() {
            return;
        }
        if !matches!(action, UiAction::ReplaceDocument { .. }) {
            self.finish_inspector();
        }
        if self.preview.is_some() && !matches!(action, UiAction::PlayStop | UiAction::FrameSelected)
        {
            return;
        }
        match action {
            UiAction::New => self.request(Intent::New),
            UiAction::Open => self.request(Intent::Open(None)),
            UiAction::Save => self.save(false),
            UiAction::SaveAs => self.save(true),
            UiAction::ImportGltf => self.import(None),
            UiAction::Select(selection) => self.session.selected = selection,
            UiAction::FrameSelected => self.frame_selected(),
            UiAction::PlayStop => {
                if self.preview.take().is_none() {
                    let document = self.session.document.clone();
                    let base = self.session.asset_base.clone();
                    self.spawn(async move {
                        Ok(TaskResult::Preview(Box::new(
                            workflow::instantiate_preview(&document, &base).await?,
                        )))
                    });
                }
            }
            UiAction::ReplaceDocument { label, document } => {
                let document = *document;
                if editing && !self.inspector_edit {
                    self.inspector_edit = self.session.begin_edit();
                }
                let mut candidate = self.session.clone();
                let result = if self.inspector_edit {
                    candidate.preview_document(document)
                } else {
                    candidate.apply_document(&label, document)
                };
                match result {
                    Ok(true) => self.install_candidate(candidate),
                    Ok(false) => (),
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            UiAction::Add(kind) => self.edit(|session| session.add(kind).map(|_| ())),
            UiAction::Delete => self.edit(|session| session.delete_selected().map(|_| ())),
            UiAction::Duplicate => self.edit(|session| session.duplicate_selected().map(|_| ())),
            UiAction::Undo => self.edit(|session| {
                session.undo();
                Ok(())
            }),
            UiAction::Redo => self.edit(|session| {
                session.redo();
                Ok(())
            }),
            UiAction::ClearError => (),
        }
    }

    fn edit(&mut self, edit: impl FnOnce(&mut EditorSession) -> IoResult<()>) {
        let mut candidate = self.session.clone();
        match edit(&mut candidate) {
            Ok(()) => self.install_candidate(candidate),
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn install_candidate(&mut self, candidate: EditorSession) {
        if runtime_sync::can_patch(&self.session.document, &candidate.document) {
            match runtime_sync::patch(
                &mut self.loaded,
                &self.session.document,
                &candidate.document,
            ) {
                Ok(()) => self.session = candidate,
                Err(_) => self.rebuild(candidate),
            }
        } else {
            self.rebuild(candidate);
        }
    }

    fn rebuild(&mut self, mut candidate: EditorSession) {
        // A structural edit cannot leave a text gesture open across loading.
        if self.inspector_edit {
            self.inspector_edit = false;
            if let Err(error) = candidate.commit_edit("Edit properties") {
                self.error = Some(error.to_string());
                return;
            }
            // If rebuilding fails, the original document remains editable and
            // its last valid preview still has a complete undo transaction.
            if let Err(error) = self.session.commit_edit("Edit properties") {
                self.error = Some(error.to_string());
                return;
            }
        }
        self.spawn(async move {
            let loaded =
                workflow::instantiate_document(&candidate.document, &candidate.asset_base).await?;
            Ok(TaskResult::Install {
                session: Box::new(candidate),
                loaded: Box::new(loaded),
                saved: false,
            })
        });
    }

    fn spawn(&mut self, future: impl Future<Output = IoResult<TaskResult>> + Send + 'static) {
        if self.task.is_none() {
            self.error = None;
            self.task = Some(tokio::spawn(future));
        }
    }

    fn poll_task(&mut self) {
        if !self.task.as_ref().is_some_and(JoinHandle::is_finished) {
            return;
        }
        let result = pollster::block_on(self.task.take().expect("finished task"));
        match result {
            Ok(Ok(TaskResult::Cancelled)) => self.after_save = None,
            Ok(Ok(TaskResult::Install {
                session,
                loaded,
                saved,
            })) => {
                self.viewport.cancel(&mut self.loaded);
                self.session = *session;
                self.loaded = *loaded;
                self.preview = None;
                self.inspector_edit = false;
                if saved && let Some(intent) = self.after_save.take() {
                    self.perform(intent);
                }
            }
            Ok(Ok(TaskResult::Preview(loaded))) => self.preview = Some(*loaded),
            Ok(Err(error)) => {
                self.error = Some(error.to_string());
                self.after_save = None;
            }
            Err(error) => {
                self.error = Some(format!("Editor task failed: {error}"));
                self.after_save = None;
            }
        }
    }

    fn request(&mut self, intent: Intent) {
        if self.task.is_some() {
            self.error = Some("Please wait for the current file operation to finish.".into());
            return;
        }
        self.viewport.cancel(&mut self.loaded);
        self.finish_inspector();
        if self.session.is_dirty() {
            self.modal = Some(intent);
        } else {
            self.perform(intent);
        }
    }

    fn perform(&mut self, intent: Intent) {
        match intent {
            Intent::Exit => self.exit = true,
            Intent::New => {
                self.spawn(async {
                    let session = EditorSession::new(std::env::current_dir()?)?;
                    let loaded =
                        workflow::instantiate_document(&session.document, &session.asset_base)
                            .await?;
                    Ok(TaskResult::Install {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        saved: false,
                    })
                });
            }
            Intent::Open(path) => {
                self.spawn(async move {
                    let path = if let Some(path) = path {
                        path
                    } else {
                        let Some(file) = rfd::AsyncFileDialog::new()
                            .set_title("Open Myth scene")
                            .add_filter("Myth scene", &["json"])
                            .pick_file()
                            .await
                        else {
                            return Ok(TaskResult::Cancelled);
                        };
                        file.path().to_path_buf()
                    };
                    let (session, loaded) = workflow::open(path).await?;
                    Ok(TaskResult::Install {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        saved: false,
                    })
                });
            }
        }
    }

    fn resolve_unsaved(&mut self, choice: UnsavedChoice) {
        let Some(intent) = self.modal.take() else {
            return;
        };
        match choice {
            UnsavedChoice::Cancel => (),
            UnsavedChoice::Discard => self.perform(intent),
            UnsavedChoice::Save => {
                self.after_save = Some(intent);
                self.save(false);
            }
        }
    }

    fn save(&mut self, save_as: bool) {
        let session = self.session.clone();
        self.spawn(async move {
            let path = if save_as { None } else { session.path.clone() };
            let path = if let Some(path) = path {
                path
            } else {
                let Some(file) = rfd::AsyncFileDialog::new()
                    .set_title("Save Myth scene")
                    .set_directory(&session.asset_base)
                    .set_file_name("untitled.myth-scene.json")
                    .add_filter("Myth scene", &["json"])
                    .save_file()
                    .await
                else {
                    return Ok(TaskResult::Cancelled);
                };
                file.path().to_path_buf()
            };
            let (session, loaded) = workflow::save(session, path).await?;
            Ok(TaskResult::Install {
                session: Box::new(session),
                loaded: Box::new(loaded),
                saved: true,
            })
        });
    }

    fn import(&mut self, path: Option<PathBuf>) {
        if self.task.is_some() || self.preview.is_some() || self.modal.is_some() {
            return;
        }
        self.viewport.cancel(&mut self.loaded);
        self.finish_inspector();
        let session = self.session.clone();
        self.spawn(async move {
            let path = if let Some(path) = path {
                path
            } else {
                let Some(file) = rfd::AsyncFileDialog::new()
                    .set_title("Import glTF model")
                    .add_filter("glTF model", &["glb", "gltf"])
                    .pick_file()
                    .await
                else {
                    return Ok(TaskResult::Cancelled);
                };
                file.path().to_path_buf()
            };
            let (session, loaded) = workflow::import(session, path).await?;
            Ok(TaskResult::Install {
                session: Box::new(session),
                loaded: Box::new(loaded),
                saved: false,
            })
        });
    }

    fn frame_selected(&mut self) {
        let scene = self.preview.as_ref().unwrap_or(&self.loaded);
        if let Some(node) = self
            .session
            .selected
            .as_deref()
            .and_then(|id| scene.node(id))
        {
            if let Some(bounds) = scene.scene.subtree_world_bounds(node, &scene.assets) {
                self.viewport.frame_bounds(&bounds);
            } else if let Some(node) = scene.scene.node(node) {
                let point = glam::Vec3::from(node.world_matrix().translation);
                self.viewport.frame_bounds(&myth::resources::BoundingBox {
                    min: point - glam::Vec3::splat(0.5),
                    max: point + glam::Vec3::splat(0.5),
                });
            }
        }
    }
}

fn native_window(window: &dyn Window) -> &winit::window::Window {
    window
        .as_any()
        .downcast_ref()
        .expect("editor requires native winit backend")
}

fn unsaved_dialog(ctx: &egui::Context) -> Option<UnsavedChoice> {
    let mut choice = None;
    egui::Modal::new(egui::Id::new("unsaved_scene")).show(ctx, |ui| {
        ui.heading("Save changes to this scene?");
        ui.label("Your changes will be lost if you discard them.");
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if ui.button("Save").clicked() {
                choice = Some(UnsavedChoice::Save);
            }
            if ui.button("Discard").clicked() {
                choice = Some(UnsavedChoice::Discard);
            }
            if ui.button("Cancel").clicked() {
                choice = Some(UnsavedChoice::Cancel);
            }
        });
    });
    if ctx.input(|input| input.key_pressed(Key::Escape)) {
        choice = Some(UnsavedChoice::Cancel);
    }
    choice
}

fn shortcuts(ctx: &egui::Context, playing: bool, state: &mut UiState) -> Vec<UiAction> {
    if ctx.egui_wants_keyboard_input() {
        return Vec::new();
    }
    let mut actions = Vec::new();
    ctx.input_mut(|input| {
        if !playing {
            let command_shift = Modifiers {
                shift: true,
                ..Modifiers::COMMAND
            };
            for (modifiers, key, action) in [
                (command_shift, Key::S, UiAction::SaveAs),
                (command_shift, Key::Z, UiAction::Redo),
                (Modifiers::COMMAND, Key::S, UiAction::Save),
                (Modifiers::COMMAND, Key::Z, UiAction::Undo),
                (Modifiers::COMMAND, Key::Y, UiAction::Redo),
                (Modifiers::COMMAND, Key::N, UiAction::New),
                (Modifiers::COMMAND, Key::O, UiAction::Open),
                (Modifiers::COMMAND, Key::D, UiAction::Duplicate),
                (Modifiers::NONE, Key::Delete, UiAction::Delete),
            ] {
                if input.consume_key(modifiers, key) {
                    actions.push(action);
                }
            }
        }
        if input.consume_key(Modifiers::NONE, Key::F) {
            actions.push(UiAction::FrameSelected);
        }
        if input.consume_key(Modifiers::NONE, Key::W) {
            state.mode = TransformMode::Translate;
        }
        if input.consume_key(Modifiers::NONE, Key::E) {
            state.mode = TransformMode::Rotate;
        }
        if input.consume_key(Modifiers::NONE, Key::R) {
            state.mode = TransformMode::Scale;
        }
    });
    actions
}

/// CPU/GPU viewport smoke check; this path does not need a desktop window.
pub fn smoke_test() -> myth::Result<()> {
    crate::smoke::run()
}
