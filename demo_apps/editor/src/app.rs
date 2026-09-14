//! Native frontend: execute UI commands once, then render the isolated session.
use std::any::Any;
use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{Key, Modifiers};
use myth::gizmos::{GizmoMode, GizmoPhase, GizmoSpace};
use myth::prelude::*;
use myth::resources::Input;
use myth::scene_io::{LoadedScene, Result as IoResult};
use myth_egui::{UiPass, UiPassNode};
use tokio::task::JoinHandle;
use winit::event::WindowEvent;

use crate::animation_pose::{self, PoseSession};
use crate::animation_preview::{PreviewCommand, PreviewController};
use crate::animation_workbench::WorkbenchCommand;
use crate::camera_editor::{self, CameraView};
use crate::project_assets::{self, ProjectAssetKind, ProjectIndex, ScanLimits, SceneDependency};
use crate::project_catalog::CatalogCommand;
use crate::project_config::{self, ProjectConfig};
use crate::project_panel::{ProjectCommand, ProjectView};
use crate::project_workspace::{self, WorkspaceInstall};
use crate::recovery::{self, RecoverySnapshot};
use crate::reimport;
use crate::review_panel::{self, ReviewChoice};
use crate::runtime_sync;
use crate::session::EditorSession;
use crate::source_watch::{self, MetadataSnapshot, SourceChange};
use crate::ui::{self, TransformMode, TransformSpace, UiAction, UiInput, UiState};
use crate::viewport::Viewport;
use crate::workflow;
use myth_project::{ProjectSession, SceneId};

#[derive(Clone)]
enum Intent {
    NewProject(Option<crate::showcase_scenes::ShowcaseProject>),
    OpenProject(Option<PathBuf>),
    CloseProject,
    ProjectScene(SceneId),
    NewProjectScene,
    NewEmptyProjectScene,
    AddProjectScene,
    New,
    NewEmpty,
    Showcase(crate::showcase_scenes::ShowcasePreset),
    Open(Option<PathBuf>),
    Restore(Box<RecoverySnapshot>),
    Exit,
}

impl Intent {
    fn leaves_project(&self) -> bool {
        matches!(
            self,
            Self::NewProject(_) | Self::OpenProject(_) | Self::CloseProject | Self::Exit
        )
    }
    fn replaces_scene(&self) -> bool {
        !matches!(self, Self::CloseProject)
    }
}

enum TaskResult {
    Workspace {
        install: Box<WorkspaceInstall>,
        saved: bool,
    },
    ProjectSaved {
        project: Box<ProjectSession>,
        removed: Option<SceneId>,
    },
    ProjectClosed,
    Cancelled,
    Exit(Option<String>),
    Notice(String),
    ProjectRoot {
        root: PathBuf,
        config: ProjectConfig,
        warning: Option<String>,
    },
    CleanupReview(Box<recovery::CleanupPlan>),
    CleanupComplete(recovery::CleanupReport),
    ReimportReview {
        plan: Box<reimport::ReimportPlan>,
        loaded: Option<Box<LoadedScene>>,
    },
    Reload(Box<LoadedScene>),
    Install {
        session: Box<EditorSession>,
        loaded: Box<LoadedScene>,
        saved: bool,
    },
    Preview {
        loaded: Box<LoadedScene>,
        controller: PreviewController,
    },
    MaterialPreview {
        id: String,
        loaded: Box<LoadedScene>,
    },
    Pose(Box<PoseEditing>),
    AnimationInstall {
        session: Box<EditorSession>,
        loaded: Box<LoadedScene>,
        pose: Option<Box<PoseEditing>>,
    },
}

struct PoseEditing {
    loaded: LoadedScene,
    session: PoseSession,
}

enum DeferredPreview {
    Scene(Option<PreviewCommand>),
    Pose(Box<PoseSession>),
}

struct ProjectScan {
    index: ProjectIndex,
    dependencies: Vec<SceneDependency>,
    recoveries: Vec<RecoverySnapshot>,
    notice: Option<String>,
    imports: Vec<reimport::ImportSummary>,
    source_metadata: MetadataSnapshot,
}

enum Review {
    Cleanup(Box<recovery::CleanupPlan>),
    Reimport {
        plan: Box<reimport::ReimportPlan>,
        loaded: Option<Box<LoadedScene>>,
    },
}

#[derive(Clone, Copy)]
enum UnsavedChoice {
    Save,
    Discard,
    Cancel,
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "Refresh flags, editing and exit are independent states"
)]
pub struct EditorApp {
    showcase_renderer: showcase::editor_support::lumen::LumenRenderer,
    gpu_lights: myth_gpu_lights::GpuLightRenderer,
    render_error_scene: Scene,
    project_runtime: crate::project_runtime::ProjectRuntime,
    runtime_project: Option<(PathBuf, Option<myth_project::ProjectRustSettings>)>,
    deferred_viewport: Option<(DeferredPreview, u64)>,
    project: Option<ProjectSession>,
    active_project_scene: Option<SceneId>,
    session: EditorSession,
    loaded: LoadedScene,
    preview: Option<LoadedScene>,
    pose: Option<PoseEditing>,
    material_preview: Option<LoadedScene>,
    material_preview_dirty: bool,
    preview_controller: PreviewController,
    pending_preview: Vec<PreviewCommand>,
    raw_preview_input: Input,
    preview_input_router: crate::preview_input::PreviewInputRouter,
    ui_pass: UiPass,
    ui_state: UiState,
    viewport: Viewport,
    task: Option<JoinHandle<IoResult<TaskResult>>>,
    project_task: Option<JoinHandle<IoResult<ProjectScan>>>,
    project_needs_refresh: bool,
    recovery_task: Option<JoinHandle<IoResult<Option<RecoverySnapshot>>>>,
    last_recovery_check: Instant,
    last_recovery_fingerprint: Option<String>,
    startup_dir: PathBuf,
    saved_settings: ProjectConfig,
    settings_task: Option<JoinHandle<IoResult<(PathBuf, ProjectConfig)>>>,
    settings_changed_at: Instant,
    next_settings_write: Instant,
    review: Option<Review>,
    source_metadata: Option<MetadataSnapshot>,
    watch_task: Option<JoinHandle<(MetadataSnapshot, Vec<SourceChange>)>>,
    last_watch_check: Instant,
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
        let startup_dir = std::env::current_dir().expect("working directory");
        let workspace = project_config::load_workspace(&startup_dir);
        let root = workspace
            .config
            .last_project
            .clone()
            .unwrap_or_else(|| startup_dir.clone());
        let config = project_config::load_project(&root);
        let warning = workspace.warning.or(config.warning);
        let session = EditorSession::new(root.clone()).expect("valid built-in editor scene");
        let loaded = pollster::block_on(workflow::instantiate_document(
            &session.document,
            &session.asset_base,
        ))
        .expect("instantiate built-in editor scene");
        let mut app = Self {
            showcase_renderer: showcase::editor_support::lumen::LumenRenderer::default(),
            gpu_lights: myth_gpu_lights::GpuLightRenderer::default(),
            render_error_scene: Scene::new(),
            project_runtime: crate::project_runtime::ProjectRuntime::default(),
            runtime_project: None,
            deferred_viewport: None,
            project: None,
            active_project_scene: None,
            session,
            loaded,
            preview: None,
            pose: None,
            material_preview: None,
            material_preview_dirty: false,
            preview_controller: PreviewController::default(),
            pending_preview: Vec::new(),
            raw_preview_input: Input::default(),
            preview_input_router: crate::preview_input::PreviewInputRouter::default(),
            ui_pass,
            ui_state: UiState::default(),
            viewport: Viewport::default(),
            task: None,
            project_task: None,
            project_needs_refresh: true,
            recovery_task: None,
            last_recovery_check: Instant::now(),
            last_recovery_fingerprint: None,
            startup_dir,
            saved_settings: config.config.clone(),
            settings_task: None,
            settings_changed_at: Instant::now(),
            next_settings_write: Instant::now(),
            review: None,
            source_metadata: None,
            watch_task: None,
            last_watch_check: Instant::now(),
            modal: None,
            after_save: None,
            error: None,
            inspector_edit: false,
            exit: false,
        };
        app.ui_state.project.root = app.session.asset_base.clone();
        app.ui_state.project.auto_recovery = config.config.auto_recovery;
        app.ui_state.project.recovery_keep = config.config.recovery_keep;
        app.ui_state.editor_camera = config.config.editor_camera.clone();
        app.ui_state.renderer = config.config.renderer.clone();
        app.ui_state.viewport_preferences = config.config.viewport.clone();
        if let Some(warning) = warning {
            app.error = Some(warning);
        }
        if let Some(path) = std::env::args_os().nth(1) {
            let path = PathBuf::from(path);
            app.perform(open_intent(path));
        } else if let Some(path) = workspace.config.last_manifest {
            app.perform(Intent::OpenProject(Some(path)));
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
            } else if crate::gaussian_import::GaussianImportFormat::detect(path).is_some() {
                self.import_gaussian(Some(path.clone()), crate::gaussian_import::GaussianImportFormat::Auto);
            } else {
                self.request(open_intent(path.clone()));
            }
            return true;
        }
        // egui consumes viewport clicks too. Keep an independent raw stream;
        // PreviewInputRouter grants only gestures owned by the scene image.
        crate::preview_input::process_window_event(&mut self.raw_preview_input, event);
        self.ui_pass.handle_input(native_window(window), event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.poll_task();
        self.poll_project_runtime();
        self.background_work();
        self.ui_state.observe_error(self.error.as_deref());
        if self.task.is_none() {
            self.ui_state.reconcile(&self.session.document);
        }
        if let Some(pose) = &mut self.pose {
            pose.loaded.assets.process_loading_events();
            if let Err(error) = pose.session.advance(&mut pose.loaded, frame.dt) {
                pose.session.playing = false;
                self.error = Some(error);
            }
        }
        self.ui_state.pose = self.pose.as_ref().map(|pose| pose.session.clone());
        self.ui_state.workbench.revision = self.session.revision();
        if let Some(pose) = &self.pose {
            if let Some(document) = &mut self.ui_state.pose_document {
                animation_pose::update_pose_document(Arc::make_mut(document), &pose.loaded);
            } else {
                self.ui_state.pose_document = Some(Arc::new(animation_pose::pose_document(
                    &self.session.document,
                    &pose.loaded,
                )));
            }
        } else {
            self.ui_state.pose_document = None;
        }
        let visible = self
            .material_preview
            .as_ref()
            .or(self.preview.as_ref())
            .or(self.pose.as_ref().map(|pose| &pose.loaded))
            .unwrap_or(&self.loaded);
        self.ui_state.runtime_cameras = Some(camera_editor::camera_ui_snapshot(visible));
        let preview_status = self
            .preview
            .as_ref()
            .map(|loaded| self.preview_controller.status(loaded));
        let busy = self.task.is_some() || self.viewport.is_dragging() || self.review.is_some();
        self.ui_state.project.reviewing = self.review.is_some();
        self.ui_state.project.catalog.project = self.project.clone();
        self.ui_state.project.catalog.active_scene = self.active_project_scene;
        let state_before = self.ui_state.clone();
        let ui_frame = self.ui_pass.begin_frame(native_window(window));
        let ((state, output, choice, review_choice), rendered) = ui_frame.run(|root| {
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
                    preview: preview_status.as_ref(),
                },
            );
            let choice = self.modal.as_ref().and_then(|intent| {
                unsaved_dialog(
                    root.ctx(),
                    intent.replaces_scene() && self.session.is_dirty(),
                    intent.leaves_project()
                        && self.project.as_ref().is_some_and(ProjectSession::is_dirty),
                )
            });
            let review_choice = self.review.as_ref().and_then(|review| match review {
                Review::Cleanup(plan) => review_panel::cleanup_dialog(root.ctx(), plan),
                Review::Reimport { plan, .. } => review_panel::reimport_dialog(root.ctx(), plan),
            });
            (state, output, choice, review_choice)
        });
        self.ui_pass.end_frame(native_window(window), rendered);
        if state.project.auto_recovery != self.ui_state.project.auto_recovery
            || state.project.recovery_keep != self.ui_state.project.recovery_keep
            || state.editor_camera != self.ui_state.editor_camera
            || state.renderer != self.ui_state.renderer
            || state.viewport_preferences != self.ui_state.viewport_preferences
        {
            self.settings_changed_at = Instant::now();
        }
        self.ui_state = state;
        if let Some(project) = &mut self.project
            && project.document().renderer.anisotropy_clamp
                != self.ui_state.renderer.anisotropy_clamp
        {
            project.document_mut().renderer.anisotropy_clamp =
                self.ui_state.renderer.anisotropy_clamp;
        }
        if let Some(choice) = review_choice {
            self.resolve_review(choice);
        }
        if let Some(choice) = choice {
            self.resolve_unsaved(choice);
        }
        let ctx = self.ui_pass.context().clone();
        let mut authoring_actions = Vec::new();
        for action in output.actions {
            if let UiAction::Runtime(command) = action {
                self.runtime_action(command);
            } else if let UiAction::BehaviorCode(command) = action {
                self.behavior_code_action(command);
            } else { authoring_actions.push(action); }
        }
        if self.modal.is_none()
            && self.review.is_none()
            && self.task.is_none()
            && !self.viewport.is_dragging()
        {
            if self.inspector_edit && !output.inspector_editing {
                self.finish_inspector();
            }
            for action in authoring_actions {
                self.action(action, output.inspector_editing);
            }
            let viewport_shortcuts = output.viewport_hovered
                && self.material_preview.is_none();
            for action in shortcuts(&ctx, self.preview.is_some(), viewport_shortcuts, &mut self.ui_state) {
                self.action(action, false);
            }
        }
        self.loaded.assets.process_loading_events();
        if let Some(material) = &mut self.material_preview {
            material.assets.process_loading_events();
        }
        if let Some(preview) = &mut self.preview {
            preview.assets.process_loading_events();
            let routed = self.preview_input_router.route(&self.raw_preview_input, &ctx, output.viewport,
                output.viewport_interacting, &self.ui_state.camera_view, self.ui_state.camera_aspect, preview,
                self.task.is_some() || self.modal.is_some() || self.review.is_some() || self.material_preview.is_some());
            let active_camera = preview.scene.active_camera;
            if let Some(camera) = routed.camera { preview.scene.active_camera = Some(camera); }
            self.preview_controller.advance(preview, &routed.input, frame.dt);
            for command in self.pending_preview.drain(..) {
                let discontinuity = matches!(
                    command,
                    PreviewCommand::Seek { .. } | PreviewCommand::PlayAction { .. }
                );
                if let Err(error) = self
                    .preview_controller
                    .apply(command, preview, &routed.input)
                {
                    self.error = Some(error);
                } else if discontinuity {
                    self.viewport.invalidate_scene_history();
                }
            }
            if matches!(self.ui_state.camera_view, CameraView::Camera(_)) && preview.scene.active_camera == routed.camera {
                preview.scene.active_camera = active_camera;
            }
            for diagnostic in preview.scene.drain_behavior_diagnostics() {
                self.ui_state.record_event(format!("Behavior {}: {}", diagnostic.id, diagnostic.message));
            }
        } else {
            self.preview_input_router.reset();
        }
        self.raw_preview_input.start_frame();
        let playing = self.preview.is_some();
        let material_preview_open = self.material_preview.is_some();
        let selected = (!playing && !material_preview_open)
            .then_some(self.session.selected.as_deref())
            .flatten();
        self.viewport
            .set_camera_view(if self.material_preview.is_some() {
                CameraView::ActiveScene
            } else {
                self.ui_state.camera_view.clone()
            });
        self.viewport
            .set_camera_aspect(if self.material_preview.is_some() {
                camera_editor::CameraAspect::Fixed
            } else {
                self.ui_state.camera_aspect
            });
        let pose_interactive = self.pose.as_ref().is_none_or(|pose| !pose.session.playing);
        let visible = self
            .material_preview
            .as_mut()
            .or(self.preview.as_mut())
            .or(self.pose.as_mut().map(|pose| &mut pose.loaded))
            .unwrap_or(&mut self.loaded);
        let posed_document = self.ui_state.pose_document.clone();
        let (width, height) = engine.size();
        self.viewport
            .set_editor_camera_settings(self.ui_state.editor_camera.clone());
        self.ui_state.renderer.apply(&mut engine.renderer);
        self.viewport.set_helper_visibility(
            !playing && !material_preview_open,
            self.ui_state.viewport_preferences.show_grid,
            self.ui_state.viewport_preferences.show_bounds,
        );
        let view = self.viewport.update(
            visible,
            selected,
            posed_document.as_deref().unwrap_or(&self.session.document),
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
            !material_preview_open
                && self.task.is_none()
                && self.modal.is_none()
                && self.review.is_none()
                && !self.inspector_edit
                && pose_interactive
                && (output.viewport_interacting
                    || self.viewport.is_dragging()
                    || !output
                        .pointer_position
                        .is_some_and(|point| output.viewport.contains(point))),
        );
        self.ui_state.camera_status = self.viewport.camera_status().map(str::to_owned);
        if !playing
            && self.material_preview.is_none()
            && self.task.is_none()
            && self.modal.is_none()
            && self.review.is_none()
        {
            if let Some(selection) = view.selection {
                self.session.selected = selection;
                self.ui_state.inspect_node();
            }
            if let Some(edit) = view.transform {
                // A drag previews runtime only; Commit stores exactly one
                // authored document edit. Cancel is restored by Viewport.
                if edit.phase == GizmoPhase::Commit && self.pose.is_none() {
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
            "{}{}{} - Myth Editor{}",
            name,
            if self.session.is_dirty() { " *" } else { "" },
            self.project
                .as_ref()
                .map_or_else(String::new, |project| format!(
                    " · {}{}",
                    project.document().name,
                    if project.is_dirty() { " *" } else { "" }
                )),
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
        let loaded = self
            .material_preview
            .as_mut()
            .or(self.preview.as_mut())
            .or(self.pose.as_mut().map(|pose| &mut pose.loaded))
            .unwrap_or(&mut self.loaded);
        loaded.scene.prepare_render();
        // Release the previous producer's renderer settings before activating
        // the next one; otherwise leaving Lumen could turn off Grid clustering.
        let result = if myth_gpu_lights::field_count(&loaded.scene) > 0 {
            self.showcase_renderer.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets)
                .and_then(|()| self.gpu_lights.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets))
        } else {
            self.gpu_lights.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets)
                .and_then(|()| self.showcase_renderer.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets))
        };
        let render_failed = result.is_err();
        if let Err(error) = result {
            self.error = Some(format!("Scene render extension: {error}"));
        }
        // Keep the error UI and Undo usable even if a runtime behavior corrupts
        // its renderer bindings. No failed or stale producer is injected.
        let scene = if render_failed { &mut self.render_error_scene } else { &mut loaded.scene };
        let time = engine.frame_time();
        let Some(composer) =
            engine
                .renderer
                .begin_frame(scene, camera, &loaded.assets, time)
        else {
            return;
        };
        let composer = if render_failed { composer } else { self.showcase_renderer.inject(self.gpu_lights.inject(composer)) };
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

impl Drop for EditorApp {
    fn drop(&mut self) {
        self.stop_viewport_preview();
    }
}

impl EditorApp {
    fn poll_project_runtime(&mut self) {
        let identity = self.project.as_ref().map(|project| (project.path().to_path_buf(), project.document().rust.clone()));
        if identity != self.runtime_project {
            if identity.as_ref().map(|(path, _)| path) != self.runtime_project.as_ref().map(|(path, _)| path) {
                self.ui_state.behavior_code = crate::behavior_code_editor::BehaviorCodeUiState::default();
            }
            self.project_runtime = crate::project_runtime::ProjectRuntime::default();
            self.deferred_viewport = None;
            self.ui_state.runtime.running = false;
            self.ui_state.runtime.building = false;
            self.ui_state.runtime.paused = false;
            self.ui_state.runtime.set_configuration(identity.as_ref().and_then(|(_, settings)| settings.as_ref()));
            self.ui_state.reset_behavior_catalog();
            self.runtime_project = identity;
        }
        if let Some(catalog) = self.project_runtime.poll(&mut self.ui_state.runtime)
            && let Err(error) = self.ui_state.set_behavior_catalog(catalog) {
            self.error = Some(error.to_string());
        }
        if !self.project_runtime.active() && self.task.is_none()
            && let Some((command, revision)) = self.deferred_viewport.take() {
                if revision == self.session.revision() && self.modal.is_none() && self.review.is_none() && self.ui_state.pending_panels().is_empty() {
                    match command {
                        DeferredPreview::Scene(command) => self.start_preview(command),
                        DeferredPreview::Pose(session) => self.start_pose(*session),
                    }
                } else {
                    self.ui_state.record_event("Queued viewport preview cancelled because the authoring scene or pending edits changed.");
                }
        }
    }

    fn runtime_action(&mut self, command: crate::project_runtime::RuntimeCommand) {
        use crate::project_runtime::RuntimeCommand;
        use myth_preview::HostCommand;
        match command {
            RuntimeCommand::Configure => { self.ui_state.runtime.settings_open = true; return; }
            RuntimeCommand::NewBehavior => { self.behavior_code_action(crate::behavior_code_editor::BehaviorCodeCommand::New); return; }
            RuntimeCommand::ViewProjectCode => { self.behavior_code_action(crate::behavior_code_editor::BehaviorCodeCommand::ProjectCode); return; }
            RuntimeCommand::Stop => { self.deferred_viewport = None; self.project_runtime.stop(&mut self.ui_state.runtime); return; }
            RuntimeCommand::Pause | RuntimeCommand::Resume | RuntimeCommand::Step => {
                let command = match command { RuntimeCommand::Pause => HostCommand::Pause, RuntimeCommand::Resume => HostCommand::Resume, _ => HostCommand::Step };
                if let Err(error) = self.project_runtime.control(command) { self.error = Some(error); }
                return;
            }
            _ => (),
        }
        if self.task.is_some() || self.review.is_some() || self.modal.is_some() || self.viewport.is_dragging() || self.block_unapplied() { return; }
        self.finish_inspector();
        let Some(project) = self.project.as_ref() else {
            self.error = Some("Create or open a project before configuring a Rust host.".into());
            return;
        };
        match command {
            RuntimeCommand::Initialize | RuntimeCommand::ApplyConfiguration => {
                if self.project_runtime.active() { self.error = Some("Stop the project build / preview before changing its configuration.".into()); return; }
                let result = if matches!(command, RuntimeCommand::Initialize) {
                    crate::project_runtime::initialize(project, std::path::Path::new(&self.ui_state.runtime.sdk_root))
                } else { self.ui_state.runtime.configuration() };
                match result {
                    Ok(settings) => {
                        self.edit_project(|document| document.rust = Some(settings));
                        self.poll_project_runtime();
                        self.ui_state.runtime.status = "Rust host configured. Build to discover project behaviors.".into();
                        self.ui_state.record_event("Rust project configured; save the project manifest to retain this configuration.");
                    }
                    Err(error) => self.error = Some(error),
                }
            }
            RuntimeCommand::Build | RuntimeCommand::Play => {
                let project = project.clone();
                if self.project_runtime.active() { self.error = Some("Stop the current project build / preview before starting another.".into()); return; }
                let snapshot = if matches!(command, RuntimeCommand::Play) {
                    self.stop_viewport_preview();
                    self.end_pose();
                    self.close_material_preview();
                    let (scale, rotation, translation) = self.viewport.editor_world_transform().to_scale_rotation_translation();
                    let fallback = myth_scene_io::TransformDocument { translation: translation.to_array(), rotation: rotation.to_array(), scale: scale.to_array() };
                    let request = myth_preview::PreviewRequest {
                        protocol_version: myth_preview::PROTOCOL_VERSION,
                        scene: project.root().join("pending.mythscene"),
                        asset_base: self.session.asset_base.clone(),
                        title: format!("Myth Project — {}", project.document().name),
                        renderer: myth_project::ProjectRendererSettings { anisotropy_clamp: self.ui_state.renderer.anisotropy_clamp },
                        fallback_camera: Some((self.ui_state.editor_camera.effective(None), fallback)),
                    };
                    Some((self.session.document.clone(), request))
                } else { None };
                if let Err(error) = self.project_runtime.build(&project, snapshot, &mut self.ui_state.runtime) { self.error = Some(error); }
            }
            _ => (),
        }
    }

    fn stop_viewport_preview(&mut self) {
        if let Some(mut preview) = self.preview.take() {
            preview.scene.shutdown_behaviors(&Input::default());
            self.ui_state.camera_view = CameraView::Editor;
        }
        self.pending_preview.clear();
    }

    fn behavior_code_action(&mut self, command: crate::behavior_code_editor::BehaviorCodeCommand) {
        use crate::behavior_code_editor::BehaviorCodeCommand;
        match command {
            BehaviorCodeCommand::New => {
                self.ui_state.behavior_code.creator_open = true;
                self.ui_state.behavior_code.error = None;
                return;
            }
            BehaviorCodeCommand::Build => {
                self.runtime_action(crate::project_runtime::RuntimeCommand::Build);
                return;
            }
            BehaviorCodeCommand::Configure => {
                self.runtime_action(crate::project_runtime::RuntimeCommand::Configure);
                return;
            }
            _ => (),
        }
        let result = self.run_behavior_code_command(command);
        if let Err(error) = result {
            self.ui_state.behavior_code.error = Some(error.clone());
            self.error = Some(error);
        } else {
            self.ui_state.behavior_code.error = None;
        }
        // Viewing source and creating types do not apply a scene draft or add an
        // instance; their file transactions remain separate from document Undo.
    }

    fn run_behavior_code_command(&mut self, command: crate::behavior_code_editor::BehaviorCodeCommand) -> Result<(), String> {
        use crate::behavior_code_editor::{self, BehaviorCodeCommand};
        let mut project = self.project.clone().ok_or("Create or open a project before working with Rust sources")?;
        match command {
            BehaviorCodeCommand::Create => {
                if self.task.is_some() || self.modal.is_some() || self.review.is_some()
                    || self.project_runtime.active() || self.preview.is_some() {
                    return Err("Stop the active preview or build before creating source files".into());
                }
                let spec = self.ui_state.behavior_code.spec.clone();
                spec.validate()?;
                if project.document().rust.is_none() {
                    let settings = crate::project_runtime::initialize(&project, std::path::Path::new(&self.ui_state.runtime.sdk_root))?;
                    self.edit_project(|document| document.rust = Some(settings));
                    self.poll_project_runtime();
                    project = self.project.clone().expect("configured project");
                    self.ui_state.record_event("Rust host initialized; save the project manifest to retain its configuration.");
                }
                let created = crate::behavior_sources::create(&project, &spec, self.ui_state.behavior_catalog())?;
                let mut source = behavior_code_editor::read_source(&project, &created.path, spec.display_name)?;
                source.note = Some(created.integration.unwrap_or_else(||
                    "Source created and registered. Build / refresh behaviors, then use Add behavior instance in SceneLogic. Save the project if its Rust host was just initialized.".into()));
                self.ui_state.behavior_code.source = Some(source);
                self.ui_state.behavior_code.creator_open = false;
                self.ui_state.behavior_code.viewer_open = true;
                self.ui_state.runtime.status = format!("Created {}. Build to discover the new type.", spec.type_id);
                self.ui_state.record_event(format!("Created Rust behavior source: {}", created.path.display()));
            }
            BehaviorCodeCommand::ViewType(type_id) => {
                self.ui_state.behavior_code.viewer_open = true;
                self.ui_state.behavior_code.source = None;
                let path = crate::behavior_sources::source_for(&project, &type_id, self.ui_state.behavior_catalog())?;
                self.ui_state.behavior_code.source = Some(behavior_code_editor::view_source(&project, &path, type_id)?);
            }
            BehaviorCodeCommand::ProjectCode => {
                self.ui_state.behavior_code.viewer_open = true;
                self.ui_state.behavior_code.source = None;
                let directory = crate::behavior_sources::project_code(&project)?;
                let path = [directory.join("src/behaviors.rs"), directory.join("src/main.rs"), directory.join("Cargo.toml")]
                    .into_iter().find(|path| path.is_file()).ok_or("Project registration source is missing")?;
                self.ui_state.behavior_code.source = Some(behavior_code_editor::view_source(&project, &path, "Project registration code".into())?);
            }
            BehaviorCodeCommand::Reload => {
                let current = self.ui_state.behavior_code.source.as_ref().ok_or("No source file is open")?;
                let mut source = behavior_code_editor::view_source(&project, &current.path, current.title.clone())?;
                source.note.clone_from(&current.note);
                self.ui_state.behavior_code.source = Some(source);
            }
            BehaviorCodeCommand::OpenExternally => {
                let current = self.ui_state.behavior_code.source.as_ref().ok_or("No source file is open")?;
                behavior_code_editor::open_externally(&project, &current.path)?;
                self.ui_state.record_event("Requested source opening through the system file association.");
            }
            BehaviorCodeCommand::New | BehaviorCodeCommand::Build | BehaviorCodeCommand::Configure => unreachable!("handled source command"),
        }
        Ok(())
    }

    fn catalog_action(&mut self, command: CatalogCommand) {
        if self.preview.is_some() || self.task.is_some() || self.block_unapplied() {
            return;
        }
        self.finish_inspector();
        match command {
            CatalogCommand::NewProject => self.request(Intent::NewProject(None)),
            CatalogCommand::CreateShowcase(template) => self.request(Intent::NewProject(Some(template))),
            CatalogCommand::OpenProject => self.request(Intent::OpenProject(None)),
            CatalogCommand::CloseProject => self.request(Intent::CloseProject),
            CatalogCommand::OpenScene(id) => self.request(Intent::ProjectScene(id)),
            CatalogCommand::NewScene => self.request(Intent::NewProjectScene),
            CatalogCommand::AddScene => self.request(Intent::AddProjectScene),
            CatalogCommand::SaveProject => self.save_project(),
            CatalogCommand::DuplicateScene => {
                let Some(project) = self.project.clone() else {
                    return;
                };
                let session = self.session.clone();
                self.spawn(async move {
                    let Some(path) = project_scene_destination(
                        &project,
                        "Duplicate current scene",
                        "copy.mythscene",
                    )
                    .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    let name = scene_display_name(&path);
                    let install =
                        project_workspace::duplicate_scene(project, session, name, path).await?;
                    Ok(TaskResult::Workspace {
                        install: Box::new(install),
                        saved: false,
                    })
                });
            }
            CatalogCommand::RemoveScene(id) => {
                let Some(project) = self.project.clone() else {
                    return;
                };
                self.spawn(async move {
                    let project = project_workspace::remove_catalog_scene(project, id)?;
                    Ok(TaskResult::ProjectSaved {
                        project: Box::new(project),
                        removed: Some(id),
                    })
                });
            }
            CatalogCommand::RenameScene(id, name) => self.edit_project(|document| {
                if let Some(scene) = document.scene_mut(id) {
                    scene.name = name;
                }
            }),
            CatalogCommand::RenameProject(name) => {
                self.edit_project(|document| document.name = name);
            }
            CatalogCommand::SetStartup(id) => {
                self.edit_project(|document| document.startup_scene = Some(id));
            }
        }
    }

    fn edit_project(&mut self, edit: impl FnOnce(&mut myth_project::ProjectDocument)) {
        let Some(mut project) = self.project.clone() else {
            return;
        };
        edit(project.document_mut());
        match project.document().validate() {
            Ok(()) => self.project = Some(project),
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn save_project(&mut self) {
        let Some(mut project) = self.project.clone() else {
            return;
        };
        self.spawn(async move {
            project.save().map_err(project_error)?;
            Ok(TaskResult::ProjectSaved {
                project: Box::new(project),
                removed: None,
            })
        });
    }

    fn remember_manifest(&mut self, manifest: Option<&std::path::Path>) {
        if let Err(error) = project_config::remember_manifest(
            &self.startup_dir,
            manifest,
            &self.ui_state.project.root,
        ) {
            self.error = Some(format!("Workspace selection was not saved: {error}"));
        }
    }

    fn install_scene(&mut self, session: EditorSession, loaded: LoadedScene, saved: bool) {
        if !saved
            && !session.can_undo()
            && session
                .document
                .editor_metadata
                .contains_key("myth.editor.showcase.v1")
        {
            self.ui_state.camera_view = CameraView::ActiveScene;
            self.ui_state.camera_aspect = camera_editor::CameraAspect::Fixed;
        }
        self.end_pose();
        self.viewport.cancel(&mut self.loaded);
        self.session = session;
        self.reset_source_watch();
        self.invalidate_project_dependencies();
        self.loaded = loaded;
        self.material_preview_dirty = self.ui_state.material_preview.is_some();
        self.stop_viewport_preview();
        self.pending_preview.clear();
        self.inspector_edit = false;
        self.last_recovery_fingerprint = None;
        self.settings_changed_at = Instant::now();
        self.ui_state.record_event(if saved {
            format!(
                "Saved {}",
                self.session
                    .path
                    .as_deref()
                    .map_or_else(|| "scene".into(), |p| p.display().to_string())
            )
        } else {
            "Scene transaction completed.".into()
        });
        if saved && let Some(intent) = self.after_save.take() {
            self.perform(intent);
        }
    }

    /// Finish the previous workspace write before changing its root. Failures
    /// leave the current editing session installed and remain actionable.
    fn flush_preferences(&mut self) -> impl Future<Output = IoResult<()>> + Send + 'static {
        let root = self.ui_state.project.root.clone();
        let config = self.current_settings();
        let prior = self.settings_task.take();
        async move {
            if let Some(write) = prior {
                let _ = write.await;
            }
            project_config::save_project(&root, &config)
        }
    }

    fn current_settings(&self) -> ProjectConfig {
        let mut recent_scenes = self.saved_settings.recent_scenes.clone();
        if let (Some(project), Some(scene)) = (&self.project, self.active_project_scene) {
            recent_scenes.insert(project.document().project_id, scene);
        }
        ProjectConfig {
            auto_recovery: self.ui_state.project.auto_recovery,
            recovery_keep: self.ui_state.project.recovery_keep,
            editor_camera: self.ui_state.editor_camera.clone(),
            viewport: self.ui_state.viewport_preferences.clone(),
            // Formal projects own renderer settings; keep the legacy preference
            // available when a scene is edited without a manifest.
            renderer: if self.project.is_some() {
                self.saved_settings.renderer.clone()
            } else {
                self.ui_state.renderer.clone()
            },
            recent_scenes,
            ..ProjectConfig::default()
        }
    }

    fn invalidate_project_dependencies(&mut self) {
        // A blocking scan may finish after its scene has been replaced. Drop
        // that result and its published URI rows before any relink is offered.
        if let Some(task) = self.project_task.take() {
            task.abort();
        }
        if let Some(task) = self.watch_task.take() {
            task.abort();
        }
        self.ui_state.project.dependencies = Arc::new(Vec::new());
        self.ui_state.project.imports = Arc::new(Vec::new());
        self.ui_state.project.scanning = false;
        self.project_needs_refresh = true;
    }

    fn reset_source_watch(&mut self) {
        if let Some(task) = self.watch_task.take() {
            task.abort();
        }
        self.source_metadata = None;
        self.ui_state.project.source_changes = Arc::new(Vec::new());
        self.last_watch_check = Instant::now();
    }

    fn background_work(&mut self) {
        if self.material_preview_dirty
            && self.task.is_none()
            && !self.inspector_edit
            && self.preview.is_none()
        {
            self.material_preview_dirty = false;
            if let Some(id) = self.ui_state.material_preview.clone() {
                if matches!(
                    self.session.document.assets.get(&id),
                    Some(myth::scene_io::AssetDocument::Material(_))
                ) {
                    self.start_material_preview(id);
                } else {
                    self.close_material_preview();
                }
            }
        }
        if self
            .settings_task
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
        {
            let result = pollster::block_on(self.settings_task.take().expect("finished settings"));
            match result {
                Ok(Ok((root, config))) => {
                    if root == self.ui_state.project.root {
                        self.saved_settings = config;
                    }
                    self.next_settings_write = Instant::now();
                }
                Ok(Err(error)) => {
                    self.error = Some(format!("Project settings were not saved: {error}"));
                }
                Err(error) => self.error = Some(format!("Project settings task failed: {error}")),
            }
        }
        let config = self.current_settings();
        if self.settings_task.is_none()
            && self.task.is_none()
            && config != self.saved_settings
            && self.settings_changed_at.elapsed() >= Duration::from_millis(500)
            && Instant::now() >= self.next_settings_write
        {
            let root = self.ui_state.project.root.clone();
            self.next_settings_write = Instant::now() + Duration::from_secs(30);
            self.settings_task = Some(tokio::task::spawn_blocking(move || {
                project_config::save_project(&root, &config)?;
                Ok((root, config))
            }));
        }
        if self
            .project_task
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
        {
            let result = pollster::block_on(self.project_task.take().expect("finished scan"));
            self.ui_state.project.scanning = false;
            match result {
                Ok(Ok(mut scan)) => {
                    if let Some(previous) = &self.source_metadata {
                        for (uri, current) in &mut scan.source_metadata.entries {
                            if let Some(old) = previous
                                .entries
                                .get(uri)
                                .filter(|old| old.path == current.path)
                            {
                                *current = old.clone();
                            }
                        }
                    }
                    Arc::make_mut(&mut self.ui_state.project.source_changes).retain(|change| {
                        scan.source_metadata
                            .entries
                            .get(&change.uri)
                            .is_some_and(|entry| entry.path == change.path)
                    });
                    self.source_metadata = Some(scan.source_metadata);
                    self.ui_state.project.index = Some(Arc::new(scan.index));
                    self.ui_state.project.dependencies = Arc::new(scan.dependencies);
                    self.ui_state.project.recoveries = Arc::new(scan.recoveries);
                    self.ui_state.project.imports = Arc::new(scan.imports);
                    self.ui_state.project.notice = scan.notice;
                }
                Ok(Err(error)) => self.ui_state.project.notice = Some(error.to_string()),
                Err(error) => {
                    self.ui_state.project.notice = Some(format!("Project scan failed: {error}"));
                }
            }
        }
        if self
            .recovery_task
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
        {
            let result = pollster::block_on(self.recovery_task.take().expect("finished snapshot"));
            self.ui_state.project.saving_recovery = false;
            match result {
                Ok(Ok(Some(snapshot))) => {
                    if self.ui_state.project.root.canonicalize().ok().as_ref()
                        == Some(&snapshot.manifest.project_root)
                        && snapshot.manifest.original_scene_path == self.session.path
                        && snapshot.manifest.original_asset_base == self.session.asset_base
                    {
                        self.last_recovery_fingerprint =
                            Some(snapshot.manifest.authoring_fingerprint.clone());
                        self.project_needs_refresh = true;
                    }
                    self.ui_state.record_event(format!(
                        "Recovery snapshot saved: {}",
                        snapshot.directory.display()
                    ));
                }
                Ok(Ok(None)) => (),
                Ok(Err(error)) => self.error = Some(format!("Recovery snapshot failed: {error}")),
                Err(error) => self.error = Some(format!("Recovery task failed: {error}")),
            }
        }
        let idle = self.task.is_none()
            && self.modal.is_none()
            && self.review.is_none()
            && !self.inspector_edit
            && !self.viewport.is_dragging();
        if self
            .watch_task
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
        {
            match pollster::block_on(self.watch_task.take().expect("finished source watch")) {
                Ok((snapshot, changes)) => {
                    self.source_metadata = Some(snapshot);
                    if !changes.is_empty() {
                        let pending = Arc::make_mut(&mut self.ui_state.project.source_changes);
                        for change in changes {
                            if let Some(dependency) =
                                Arc::make_mut(&mut self.ui_state.project.dependencies)
                                    .iter_mut()
                                    .find(|dep| dep.uri == change.uri)
                            {
                                use project_assets::DependencyStatus;
                                (dependency.status, dependency.detail) = match &change.after {
                                    source_watch::SourceState::Available { .. } => {
                                        (DependencyStatus::Available, None)
                                    }
                                    source_watch::SourceState::Missing => {
                                        (DependencyStatus::Missing, None)
                                    }
                                    source_watch::SourceState::Inaccessible(reason) => {
                                        (DependencyStatus::Inaccessible, Some(reason.clone()))
                                    }
                                };
                            }
                            if let Some(previous) = pending
                                .iter_mut()
                                .find(|previous| previous.uri == change.uri)
                            {
                                previous.after = change.after;
                            } else {
                                pending.push(change);
                            }
                        }
                    }
                }
                Err(error) => self.error = Some(format!("Source change check failed: {error}")),
            }
        }
        if idle
            && self.watch_task.is_none()
            && self.project_task.is_none()
            && !self.project_needs_refresh
            && self.last_watch_check.elapsed() >= Duration::from_secs(5)
            && let Some(snapshot) = self.source_metadata.clone()
        {
            self.last_watch_check = Instant::now();
            self.watch_task = Some(tokio::task::spawn_blocking(move || {
                source_watch::poll(&snapshot)
            }));
        }
        if idle && self.project_needs_refresh && self.project_task.is_none() {
            if let Some(task) = self.watch_task.take() {
                task.abort();
            }
            self.project_needs_refresh = false;
            self.ui_state.project.scanning = true;
            let root = self.ui_state.project.root.clone();
            let document = self.session.document.clone();
            let base = self.session.asset_base.clone();
            let scene_path = self.session.path.clone();
            self.project_task = Some(tokio::task::spawn_blocking(move || {
                let dependencies = project_assets::scene_file_dependencies(
                    &document,
                    &base,
                    scene_path.as_deref(),
                )?;
                let (recoveries, notice) = match recovery::list(&root) {
                    Ok(snapshots) => (snapshots, None),
                    Err(error) => (
                        Vec::new(),
                        Some(format!("Recovery discovery failed: {error}")),
                    ),
                };
                Ok(ProjectScan {
                    index: project_assets::scan_project(&root, ScanLimits::default())?,
                    source_metadata: source_watch::capture(&dependencies),
                    dependencies,
                    recoveries,
                    notice,
                    imports: reimport::imports(&document),
                })
            }));
        }
        if idle
            && self.preview.is_none()
            && self.ui_state.project.auto_recovery
            && self.session.is_dirty()
            && self.ui_state.pending_panels().is_empty()
            && self.recovery_task.is_none()
            && self.last_recovery_check.elapsed() >= Duration::from_mins(1)
        {
            self.create_recovery(false);
        }
    }

    fn create_recovery(&mut self, explicit: bool) {
        if self.recovery_task.is_some() {
            return;
        }
        self.last_recovery_check = Instant::now();
        let session = self.session.clone();
        let root = self.ui_state.project.root.clone();
        let previous = self.last_recovery_fingerprint.clone();
        self.ui_state.project.saving_recovery = true;
        self.recovery_task = Some(tokio::spawn(async move {
            // Validation, serialization and hashing of large animation clips
            // must not run on the native UI thread either.
            let fingerprint = recovery::fingerprint(&session)?;
            if !explicit && previous.as_deref() == Some(&fingerprint) {
                return Ok(None);
            }
            recovery::create(&root, &session).await.map(Some)
        }));
    }

    fn project_action(&mut self, command: ProjectCommand) {
        match command {
            ProjectCommand::Catalog(command) => {
                self.catalog_action(command);
                return;
            }
            ProjectCommand::ShowRecovery => {
                self.ui_state.dock = ui::DockTab::Project;
                self.ui_state.project.view = ProjectView::Recovery;
                self.project_needs_refresh = true;
                return;
            }
            ProjectCommand::Refresh => {
                self.project_needs_refresh = true;
                return;
            }
            ProjectCommand::ChooseRoot => {
                if self.project.is_some() {
                    self.error = Some("Close the current project before choosing a different asset folder. Project scenes resolve assets from their own directories.".into());
                    return;
                }
                let root = self.ui_state.project.root.clone();
                let startup = self.startup_dir.clone();
                let settings = self.current_settings();
                let changed = settings != self.saved_settings || self.settings_task.is_some();
                let prior_write = self.settings_task.take();
                self.spawn(async move {
                    if let Some(write) = prior_write {
                        let _ = write.await;
                    }
                    let mut warnings = Vec::new();
                    if changed && let Err(error) = project_config::save_project(&root, &settings) {
                        warnings.push(format!("Previous project settings were not saved: {error}"));
                    }
                    let Some(folder) = rfd::AsyncFileDialog::new()
                        .set_title("Choose project folder")
                        .set_directory(root)
                        .pick_folder()
                        .await
                    else {
                        return Ok(if warnings.is_empty() {
                            TaskResult::Cancelled
                        } else {
                            TaskResult::Notice(warnings.join("\n"))
                        });
                    };
                    let root = folder.path().to_path_buf();
                    let config = project_config::load_project(&root);
                    warnings.extend(config.warning);
                    if let Err(error) = project_config::remember_project(&startup, Some(&root)) {
                        warnings.push(format!("Project selection was not saved: {error}"));
                    }
                    let warning = (!warnings.is_empty()).then(|| warnings.join("\n"));
                    Ok(TaskResult::ProjectRoot {
                        root,
                        config: config.config,
                        warning,
                    })
                });
                return;
            }
            _ => {}
        }
        if self.preview.is_some() || self.block_unapplied() {
            return;
        }
        self.finish_inspector();
        match command {
            ProjectCommand::OpenScene(path) => self.request(Intent::Open(Some(path))),
            ProjectCommand::Restore(snapshot) => self.request(Intent::Restore(snapshot)),
            ProjectCommand::CreateRecovery => self.create_recovery(true),
            ProjectCommand::PlanCleanup | ProjectCommand::PlanDelete(_) => {
                if self.recovery_task.is_some() {
                    self.error = Some(
                        "Wait for the recovery snapshot to finish before cleaning history.".into(),
                    );
                    return;
                }
                let root = self.ui_state.project.root.clone();
                let session = self.session.clone();
                let keep = self.ui_state.project.recovery_keep;
                self.spawn(async move {
                    let paths = session.recovery_protected_paths()?;
                    let plan = if let ProjectCommand::PlanDelete(snapshot) = command {
                        recovery::plan_delete(&root, &paths, &snapshot)?
                    } else {
                        recovery::plan_keep_latest(&root, &paths, keep)?
                    };
                    Ok(TaskResult::CleanupReview(Box::new(plan)))
                });
            }
            ProjectCommand::PlanReimport(root) => {
                let session = self.session.clone();
                self.spawn(async move {
                    let (plan, loaded) = workflow::prepare_reimport(&session, &root).await?;
                    Ok(TaskResult::ReimportReview {
                        plan: Box::new(plan),
                        loaded: loaded.map(Box::new),
                    })
                });
            }
            ProjectCommand::RelinkImport(root) => {
                let session = self.session.clone();
                self.spawn(async move {
                    let Some(file) = rfd::AsyncFileDialog::new()
                        .set_title("Repair model source")
                        .add_filter("glTF / GLB", &["gltf", "glb"])
                        .set_directory(&session.asset_base)
                        .pick_file()
                        .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    let (session, loaded) =
                        workflow::relink_import(session, &root, file.path()).await?;
                    Ok(TaskResult::Install {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        saved: false,
                    })
                });
            }
            ProjectCommand::Import {
                path,
                kind: ProjectAssetKind::Model,
            } => self.import(Some(path)),
            ProjectCommand::Import { path, kind: ProjectAssetKind::Gaussian } => self.import_gaussian(Some(path), crate::gaussian_import::GaussianImportFormat::Auto),
            ProjectCommand::Import {
                path,
                kind: ProjectAssetKind::Lut,
            } => {
                let session = self.session.clone();
                self.spawn(async move {
                    let (session, loaded) = workflow::import_lut(session, path).await?;
                    Ok(TaskResult::Install {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        saved: false,
                    })
                });
            }
            ProjectCommand::Import {
                path,
                kind: ProjectAssetKind::Image | ProjectAssetKind::Environment,
            } => {
                let hdr = matches!(
                    path.extension()
                        .and_then(|ext| ext.to_str())
                        .map(str::to_lowercase)
                        .as_deref(),
                    Some("hdr" | "exr")
                );
                let session = self.session.clone();
                self.spawn(async move {
                    let (session, loaded) =
                        workflow::import_texture(session, path, hdr, false).await?;
                    Ok(TaskResult::Install {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        saved: false,
                    })
                });
            }
            ProjectCommand::ReloadResources => {
                let document = self.session.document.clone();
                let base = self.session.asset_base.clone();
                self.spawn(async move {
                    Ok(TaskResult::Reload(Box::new(
                        workflow::instantiate_document(&document, &base).await?,
                    )))
                });
            }
            ProjectCommand::Relink(uri) => {
                let session = self.session.clone();
                self.spawn(async move {
                    let Some(file) = rfd::AsyncFileDialog::new()
                        .set_title("Replace resource path")
                        .set_directory(&session.asset_base)
                        .pick_file()
                        .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    let (session, loaded) = workflow::relink(session, &uri, file.path()).await?;
                    Ok(TaskResult::Install {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        saved: false,
                    })
                });
            }
            _ => {}
        }
    }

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

    fn resolve_review(&mut self, choice: ReviewChoice) {
        let Some(review) = self.review.take() else {
            return;
        };
        if choice == ReviewChoice::Cancel {
            return;
        }
        let mut session = self.session.clone();
        match review {
            Review::Cleanup(plan) => {
                self.spawn(async move {
                    let paths = session.recovery_protected_paths()?;
                    let report = recovery::apply_cleanup(&plan, &paths)?;
                    Ok(TaskResult::CleanupComplete(report))
                });
            }
            Review::Reimport { plan, loaded } => {
                self.spawn(async move {
                    let document = plan.apply(&session.document)?;
                    session.apply_document("Reimport model structure", document)?;
                    let loaded = loaded.ok_or_else(|| {
                        myth::scene_io::SceneIoError::Invalid(
                            "The reimport candidate has not passed loading validation.".into(),
                        )
                    })?;
                    Ok(TaskResult::Install {
                        session: Box::new(session),
                        loaded,
                        saved: false,
                    })
                });
            }
        }
    }

    fn action(&mut self, action: UiAction, editing: bool) {
        let editing = editing && !matches!(action, UiAction::ApplyDocument { .. });
        if let UiAction::Runtime(command) = action {
            self.runtime_action(command);
            return;
        }
        if let UiAction::BehaviorCode(command) = action {
            self.behavior_code_action(command);
            return;
        }
        if matches!(action, UiAction::PlayStop) && self.preview.is_some() {
            self.stop_viewport_preview();
            self.ui_state.record_event("Viewport preview stopped; authoring state restored.");
            return;
        }
        if matches!(action, UiAction::ClearError) {
            self.error = None;
            return;
        }
        if matches!(action, UiAction::FrameSelected)
            && (self.material_preview.is_some() || self.ui_state.camera_view != CameraView::Editor)
        {
            return;
        }
        if self.task.is_some() || self.modal.is_some() || self.review.is_some() {
            return;
        }
        if let UiAction::Workbench(command) = action {
            if self.preview.is_none() && !self.block_unapplied() {
                self.workbench_action(command);
            }
            return;
        }
        if let UiAction::EditPose { node, transform } = action {
            if let Some(pose) = &mut self.pose {
                pose.session.playing = false;
                if let Err(error) =
                    animation_pose::set_transform(&mut pose.loaded, &node, &transform)
                {
                    self.error = Some(error);
                }
            }
            return;
        }
        if let UiAction::Project(command) = action {
            self.project_action(command);
            return;
        }
        if let UiAction::Content(command) = action {
            self.content_action(command);
            return;
        }
        if let UiAction::InspectBehavior(id) = action {
            if !self.block_unapplied() { self.ui_state.inspect_behavior(&id); }
            return;
        }
        if matches!(
            action,
            UiAction::Save
                | UiAction::SaveAs
                | UiAction::PlayStop
                | UiAction::Preview(PreviewCommand::PlayAction { .. })
                | UiAction::Undo
                | UiAction::Redo
                | UiAction::Delete
                | UiAction::Duplicate
                | UiAction::Add(_)
                | UiAction::AddOrbit(_)
                | UiAction::AddGpuField(_)
                | UiAction::AddShowcaseComponents(_)
                | UiAction::ImportGaussian(_)
                | UiAction::ImportGltf
                | UiAction::ImportTexture { .. }
                | UiAction::ImportEnvironment(_)
                | UiAction::ImportLut
                | UiAction::NewShowcase(_)
                | UiAction::PreviewMaterial(_)
                | UiAction::AlignCameraToView(_)
                | UiAction::ReplaceDocument { .. }
        ) && self.block_unapplied()
        {
            return;
        }
        if !matches!(action, UiAction::ReplaceDocument { .. }) {
            self.finish_inspector();
        }
        if self.preview.is_some()
            && !matches!(
                action,
                UiAction::PlayStop
                    | UiAction::FrameSelected
                    | UiAction::Preview(_)
                    | UiAction::Select(_)
            )
        {
            return;
        }
        match action {
            UiAction::Content(_) | UiAction::InspectBehavior(_) => unreachable!("handled content command"),
            UiAction::ImportGaussian(format) => self.import_gaussian(None, format),
            UiAction::AddShowcaseComponents(kind) => {
                let Some(root) = self.session.selected.clone() else {
                    self.error = Some("Select the imported model root first; components bind only within that subtree.".into());
                    return;
                };
                let session = self.session.clone();
                self.spawn(async move {
                    let (session, loaded) = crate::showcase_authoring::add_components(session, &root, kind).await?;
                    Ok(TaskResult::Install { session: Box::new(session), loaded: Box::new(loaded), saved: false })
                });
            }
            UiAction::AddOrbit(camera) => {
                let mut document = self.session.document.clone();
                match myth_scene_io::create_orbit_camera_behavior(&document, &camera, None) {
                    Ok(behavior) => {
                        let id = behavior.id.clone();
                        document.behaviors.push(behavior);
                        self.edit(|session| session.apply_document("Add Orbit controller", document).map(|_| ()));
                        self.ui_state.inspect_behavior(&id);
                    }
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            UiAction::AddGpuField(kind) => {
                use crate::gpu_lights::FieldKind;
                let result = match kind {
                    FieldKind::LumenTides => crate::gpu_lights::create_lumen(&self.session.document, &showcase::editor_support::lumen::LumenParameters::default()),
                    FieldKind::Grid | FieldKind::Volume => crate::gpu_lights::create(&self.session.document, &myth_gpu_lights::Parameters {
                        pattern: if kind == FieldKind::Grid { myth_gpu_lights::Pattern::Grid } else { myth_gpu_lights::Pattern::Volume }, ..Default::default()
                    }),
                };
                match result {
                    Ok((document, node)) => {
                        self.edit(|session| { session.apply_document("Add GPU light field", document)?; session.selected = Some(node); Ok(()) });
                        self.ui_state.inspect_node();
                    }
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            UiAction::Runtime(_) => unreachable!("handled runtime command"),
            UiAction::BehaviorCode(_) => unreachable!("handled source command"),
            UiAction::Workbench(_) | UiAction::EditPose { .. } => {
                unreachable!("handled pose command")
            }
            UiAction::Project(_) => unreachable!("handled project command"),
            UiAction::New => self.request(if self.project.is_some() {
                Intent::NewProjectScene
            } else {
                Intent::New
            }),
            UiAction::NewEmpty => self.request(if self.project.is_some() { Intent::NewEmptyProjectScene } else { Intent::NewEmpty }),
            UiAction::NewShowcase(preset) => self.request(Intent::Showcase(preset)),
            UiAction::ImportLut => self.import_lut(),
            UiAction::Open => self.request(Intent::Open(None)),
            UiAction::Save => self.save(false),
            UiAction::SaveAs => self.save(true),
            UiAction::ImportGltf => self.import(None),
            UiAction::ImportTexture { hdr, environment } => self.import_texture(hdr, environment),
            UiAction::ImportEnvironment(target) => self.import_texture_target(true, Some(target)),
            UiAction::PreviewMaterial(id) => self.start_material_preview(id),
            UiAction::CloseMaterialPreview => self.close_material_preview(),
            UiAction::AlignCameraToView(id) => {
                if self.pose.is_some() {
                    self.align_pose_camera(&id);
                    return;
                }
                match camera_editor::align_camera_to_view(
                    &self.session.document,
                    &id,
                    self.viewport.editor_world_transform(),
                ) {
                    Ok(document) => {
                        let mut candidate = self.session.clone();
                        match candidate.apply_document("Align camera to editor view", document) {
                            Ok(_) => self.install_candidate(candidate),
                            Err(error) => self.error = Some(error.to_string()),
                        }
                    }
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            UiAction::Preview(command) => {
                if self.preview.is_some() {
                    self.pending_preview.push(command);
                } else if matches!(command, PreviewCommand::PlayAction { .. }) {
                    self.start_preview(Some(command));
                }
            }
            UiAction::Select(selection) => {
                self.session.selected = selection;
                self.ui_state.inspect_node();
            }
            UiAction::FrameSelected => self.frame_selected(),
            UiAction::PlayStop => {
                self.pending_preview.clear();
                if self.preview.is_none() {
                    self.start_preview(None);
                } else {
                    self.stop_viewport_preview();
                    self.ui_state
                        .record_event("Preview stopped; authoring state restored.");
                }
            }
            UiAction::ReplaceDocument { label, document }
            | UiAction::ApplyDocument { label, document } => {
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

    fn workbench_action(&mut self, command: WorkbenchCommand) {
        match command {
            WorkbenchCommand::Inspect(_) => {}, // Consumed by the UI selection coordinator.
            WorkbenchCommand::Begin {
                player,
                action,
                time,
            } => {
                self.start_pose(PoseSession::new(player, action, time));
            }
            WorkbenchCommand::Seek(time) => {
                if let Some(pose) = &mut self.pose {
                    pose.session.time = time;
                    pose.session.playing = false;
                    if let Err(error) = pose.session.sample(&mut pose.loaded) {
                        self.error = Some(error);
                    } else {
                        self.viewport.invalidate_scene_history();
                    }
                }
            }
            WorkbenchCommand::TogglePlayback => {
                if let Some(pose) = &mut self.pose {
                    pose.session.playing = !pose.session.playing;
                }
            }
            WorkbenchCommand::End => self.end_pose(),
            WorkbenchCommand::Select(node) => {
                self.session.selected = Some(node);
                self.ui_state.inspect_node();
            }
            WorkbenchCommand::Record { target, channels } => {
                self.record_pose(&target, channels, false);
            }
            WorkbenchCommand::RecordView { target } => {
                self.record_pose(&target, crate::animation_authoring::TrsChannels::TR, true);
            }
            WorkbenchCommand::Apply { label, document } => {
                let mut candidate = self.session.clone();
                match candidate.apply_document(&label, *document) {
                    Ok(true) => self.install_animation_candidate(candidate),
                    Ok(false) => (),
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
        }
    }

    fn start_pose(&mut self, mut session: PoseSession) {
        if self.project_runtime.active() {
            self.project_runtime.stop(&mut self.ui_state.runtime);
            self.deferred_viewport = Some((DeferredPreview::Pose(Box::new(session)), self.session.revision()));
            return;
        }
        self.close_material_preview();
        let document = self.session.document.clone();
        let base = self.session.asset_base.clone();
        self.spawn(async move {
            let mut loaded = workflow::instantiate_document(&document, &base).await?;
            session
                .sample(&mut loaded)
                .map_err(myth::scene_io::SceneIoError::Invalid)?;
            Ok(TaskResult::Pose(Box::new(PoseEditing { loaded, session })))
        });
    }

    fn end_pose(&mut self) {
        if let Some(mut pose) = self.pose.take() {
            self.viewport.cancel(&mut pose.loaded);
        }
        self.ui_state.pose = None;
        self.ui_state.pose_document = None;
    }

    fn align_pose_camera(&mut self, target: &str) {
        let Some(pose) = &mut self.pose else {
            return;
        };
        let document = animation_pose::pose_document(&self.session.document, &pose.loaded);
        match camera_editor::align_camera_to_view(
            &document,
            target,
            self.viewport.editor_world_transform(),
        ) {
            Ok(aligned) => {
                let transform = &aligned
                    .nodes
                    .iter()
                    .find(|node| node.id == target)
                    .expect("aligned camera")
                    .transform;
                pose.session.playing = false;
                if let Err(error) =
                    animation_pose::set_transform(&mut pose.loaded, target, transform)
                {
                    self.error = Some(error);
                }
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn record_pose(
        &mut self,
        target: &str,
        channels: crate::animation_authoring::TrsChannels,
        from_view: bool,
    ) {
        let Some(pose) = &self.pose else {
            return;
        };
        let mut document = animation_pose::pose_document(&self.session.document, &pose.loaded);
        if from_view {
            match camera_editor::align_camera_to_view(
                &document,
                target,
                self.viewport.editor_world_transform(),
            ) {
                Ok(aligned) => document = aligned,
                Err(error) => {
                    self.error = Some(error.to_string());
                    return;
                }
            }
        }
        let Some(node) = document.nodes.iter().find(|node| node.id == target) else {
            return;
        };
        let result = crate::animation_authoring::record_transform(
            &self.session.document,
            &pose.session.player,
            &pose.session.action,
            target,
            pose.session.time,
            &node.transform,
            channels,
        );
        match result {
            Ok(document) => {
                let mut candidate = self.session.clone();
                match candidate.apply_document(
                    if from_view {
                        "Record camera view"
                    } else {
                        "Record TRS keyframes"
                    },
                    document,
                ) {
                    Ok(true) => self.install_animation_candidate(candidate),
                    Ok(false) => (),
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn install_animation_candidate(&mut self, candidate: EditorSession) {
        let resume = pose_after_animation_edit(
            &self.session.document,
            &candidate.document,
            self.pose.as_ref().map(|pose| &pose.session),
        );
        let author_update = crate::animation_runtime_sync::prepare(
            &self.session.document,
            &candidate.document,
            &self.loaded,
        );
        let pose_update = self
            .pose
            .as_ref()
            .map(|pose| {
                crate::animation_runtime_sync::prepare(
                    &self.session.document,
                    &candidate.document,
                    &pose.loaded,
                )
            })
            .transpose();
        if let (Ok(author_update), Ok(pose_update)) = (author_update, pose_update) {
            // Both complete CPU replacements are prepared before either runtime
            // is touched. Their node identities cannot change in this UI turn.
            author_update
                .install(&mut self.loaded)
                .expect("prepared author scene unchanged");
            if let (Some(update), Some(pose)) = (pose_update, &mut self.pose) {
                update
                    .install(&mut pose.loaded)
                    .expect("prepared pose scene unchanged");
            }
            self.session = candidate;
            self.viewport.invalidate_scene_history();
            self.ui_state.pose_document = None;
            match (resume, &mut self.pose) {
                (Some(mut session), Some(pose)) => {
                    if let Err(error) = session.sample(&mut pose.loaded) {
                        self.error = Some(error);
                        self.end_pose();
                    } else {
                        pose.session = session;
                    }
                }
                (Some(session), None) => self.start_pose(session),
                (None, _) => self.end_pose(),
            }
            self.ui_state.reconcile(&self.session.document);
            self.project_needs_refresh = true;
            self.ui_state
                .record_event("Animation edit applied without reloading scene assets.");
            return;
        }
        self.spawn(async move {
            let loaded =
                workflow::instantiate_document(&candidate.document, &candidate.asset_base).await?;
            let pose = if let Some(mut session) = resume {
                let mut loaded =
                    workflow::instantiate_document(&candidate.document, &candidate.asset_base)
                        .await?;
                session
                    .sample(&mut loaded)
                    .map_err(myth::scene_io::SceneIoError::Invalid)?;
                Some(Box::new(PoseEditing { loaded, session }))
            } else {
                None
            };
            Ok(TaskResult::AnimationInstall {
                session: Box::new(candidate),
                loaded: Box::new(loaded),
                pose,
            })
        });
    }

    fn start_preview(&mut self, initial_command: Option<PreviewCommand>) {
        if self.project_runtime.active() {
            self.project_runtime.stop(&mut self.ui_state.runtime);
            self.deferred_viewport = Some((DeferredPreview::Scene(initial_command), self.session.revision()));
            return;
        }
        self.end_pose();
        self.close_material_preview();
        let document = self.session.document.clone();
        let base = self.session.asset_base.clone();
        self.spawn(async move { prepare_preview(&document, &base, initial_command).await });
    }

    fn close_material_preview(&mut self) {
        self.material_preview = None;
        self.material_preview_dirty = false;
        self.ui_state.material_preview = None;
    }

    fn start_material_preview(&mut self, id: String) {
        self.end_pose();
        let document = self.session.document.clone();
        let base = self.session.asset_base.clone();
        self.spawn(async move {
            let loaded = crate::material_assets::instantiate_preview(&document, &id, &base).await?;
            Ok(TaskResult::MaterialPreview {
                id,
                loaded: Box::new(loaded),
            })
        });
    }

    fn edit(&mut self, edit: impl FnOnce(&mut EditorSession) -> IoResult<()>) {
        let mut candidate = self.session.clone();
        match edit(&mut candidate) {
            Ok(()) => {
                if self.pose.is_some() {
                    self.install_animation_candidate(candidate);
                } else {
                    self.install_candidate(candidate);
                }
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn install_candidate(&mut self, candidate: EditorSession) {
        if self.pose.is_some() {
            self.install_animation_candidate(candidate);
            return;
        }
        self.material_preview_dirty = self.ui_state.material_preview.is_some();
        if candidate.document.assets != self.session.document.assets {
            self.invalidate_project_dependencies();
        }
        match install_authoring_runtime(
            &self.session.document,
            &candidate.document,
            &mut self.loaded,
        ) {
            AuthoringRuntimeInstall::Animation => {
                self.session = candidate;
                self.viewport.invalidate_scene_history();
                self.ui_state.reconcile(&self.session.document);
                self.project_needs_refresh = true;
                self.ui_state
                    .record_event("Animation edit applied without reloading scene assets.");
            }
            AuthoringRuntimeInstall::Properties => {
                self.session = candidate;
                self.viewport.invalidate_scene_history();
            }
            AuthoringRuntimeInstall::Rebuild => self.rebuild(candidate),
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
            Ok(Ok(TaskResult::Workspace { install, saved })) => {
                if !saved {
                    self.close_material_preview();
                }
                let WorkspaceInstall {
                    project,
                    active_scene,
                    session,
                    loaded,
                } = *install;
                let changed_project = self
                    .project
                    .as_ref()
                    .is_none_or(|old| old.path() != project.path());
                if changed_project {
                    let config = project_config::load_project(project.root());
                    self.ui_state.project.root = project.root().to_path_buf();
                    self.ui_state.project.index = None;
                    self.ui_state.project.recoveries = Arc::new(Vec::new());
                    self.ui_state.project.auto_recovery = config.config.auto_recovery;
                    self.ui_state.project.recovery_keep = config.config.recovery_keep;
                    self.ui_state.editor_camera = config.config.editor_camera.clone();
                    self.ui_state.viewport_preferences = config.config.viewport.clone();
                    self.saved_settings = config.config;
                    if let Some(warning) = config.warning {
                        self.error = Some(warning);
                    }
                    self.remember_manifest(Some(project.path()));
                }
                self.ui_state.renderer.anisotropy_clamp =
                    project.document().renderer.anisotropy_clamp;
                self.project = Some(project);
                self.active_project_scene = active_scene;
                self.ui_state.dock = ui::DockTab::Project;
                self.ui_state.project.view = ProjectView::Scenes;
                self.install_scene(session, loaded, saved);
            }
            Ok(Ok(TaskResult::ProjectSaved { project, removed })) => {
                self.project = Some(*project);
                if removed.is_some() && removed == self.active_project_scene {
                    self.active_project_scene = None;
                }
                self.project_needs_refresh = true;
                self.ui_state.record_event(if removed.is_some() {
                    "Scene removed from project; its file and open authoring state were kept."
                } else {
                    "Project manifest saved; scene files were not changed."
                });
                if let Some(intent) = self.after_save.take() {
                    self.perform(intent);
                }
            }
            Ok(Ok(TaskResult::ProjectClosed)) => {
                self.saved_settings = self.current_settings();
                self.project = None;
                self.active_project_scene = None;
                self.ui_state.renderer = self.saved_settings.renderer.clone();
                self.remember_manifest(None);
                self.ui_state
                    .record_event("Project closed; the current scene remains open independently.");
            }
            Ok(Ok(TaskResult::Pose(pose))) => {
                self.end_pose();
                self.close_material_preview();
                self.pose = Some(*pose);
                self.ui_state.animation_authoring = true;
                self.ui_state.dock = ui::DockTab::Animation;
                self.ui_state.inspector = ui::InspectorTab::Object;
                self.ui_state
                    .record_event("Animation pose editing started; Capture records keyframes.");
            }
            Ok(Ok(TaskResult::AnimationInstall {
                session,
                loaded,
                pose,
            })) => {
                self.end_pose();
                self.viewport.cancel(&mut self.loaded);
                self.session = *session;
                self.loaded = *loaded;
                self.pose = pose.map(|pose| *pose);
                if self.pose.is_some() {
                    self.close_material_preview();
                }
                self.ui_state.reconcile(&self.session.document);
                self.project_needs_refresh = true;
                self.ui_state.record_event(
                    "Animation edit applied; one Undo restores the previous document.",
                );
            }
            Ok(Ok(TaskResult::Exit(warning))) => {
                if let Some(warning) = warning {
                    log::warn!("{warning}");
                    self.ui_state.record_event(warning);
                }
                self.exit = true;
            }
            Ok(Ok(TaskResult::Notice(message))) => self.error = Some(message),
            Ok(Ok(TaskResult::CleanupReview(plan))) => self.review = Some(Review::Cleanup(plan)),
            Ok(Ok(TaskResult::ReimportReview { plan, loaded })) => {
                self.review = Some(Review::Reimport { plan, loaded });
            }
            Ok(Ok(TaskResult::CleanupComplete(report))) => {
                if self.ui_state.project.recoveries.iter().any(|snapshot| {
                    report.deleted.contains(&snapshot.directory)
                        && self.last_recovery_fingerprint.as_ref()
                            == Some(&snapshot.manifest.authoring_fingerprint)
                }) {
                    self.last_recovery_fingerprint = None;
                }
                self.project_needs_refresh = true;
                self.ui_state.record_event(format!(
                    "Recovery cleanup: {} deleted, {} skipped.",
                    report.deleted.len(),
                    report.skipped.len()
                ));
                if let Some((_, reason)) = report.skipped.first() {
                    self.error = Some(format!(
                        "{} snapshots were not deleted. First reason: {reason}. Details are in Log.",
                        report.skipped.len()
                    ));
                    for (path, reason) in &report.skipped {
                        self.ui_state
                            .record_event(format!("Cleanup skipped {}: {reason}", path.display()));
                    }
                }
            }
            Ok(Ok(TaskResult::ProjectRoot {
                root,
                config,
                warning,
            })) => {
                self.invalidate_project_dependencies();
                self.ui_state.project.root = root;
                self.ui_state.project.index = None;
                self.ui_state.project.dependencies = Arc::new(Vec::new());
                self.ui_state.project.recoveries = Arc::new(Vec::new());
                self.ui_state.project.auto_recovery = config.auto_recovery;
                self.ui_state.project.recovery_keep = config.recovery_keep;
                self.ui_state.editor_camera = config.editor_camera.clone();
                self.ui_state.renderer = config.renderer.clone();
                self.ui_state.viewport_preferences = config.viewport.clone();
                self.saved_settings = config;
                self.next_settings_write = Instant::now();
                if let Some(warning) = warning {
                    self.error = Some(warning);
                }
                self.ui_state.dock = ui::DockTab::Project;
                self.ui_state.project.view = ProjectView::Files;
                self.last_recovery_fingerprint = None;
                self.project_needs_refresh = true;
            }
            Ok(Ok(TaskResult::Reload(loaded))) => {
                self.invalidate_project_dependencies();
                self.reset_source_watch();
                self.viewport.cancel(&mut self.loaded);
                self.loaded = *loaded;
                self.material_preview_dirty = self.ui_state.material_preview.is_some();
                self.project_needs_refresh = true;
                self.ui_state.record_event(
                    "Referenced resources reloaded; authored settings and history preserved.",
                );
            }
            Ok(Ok(TaskResult::Cancelled)) => self.after_save = None,
            Ok(Ok(TaskResult::Install {
                session,
                loaded,
                saved,
            })) => {
                self.active_project_scene = self.project.as_ref().and_then(|project| {
                    session
                        .path
                        .as_deref()
                        .and_then(|path| catalog_scene_for_path(project, path))
                });
                self.install_scene(*session, *loaded, saved);
            }
            Ok(Ok(TaskResult::Preview { loaded, controller })) => {
                if !loaded.behavior_diagnostics.is_empty() {
                    let missing = loaded.behavior_diagnostics.iter().map(|diagnostic| diagnostic.type_id.as_str()).collect::<Vec<_>>().join(", ");
                    self.error = Some(format!("Viewport preview skips unavailable project behaviors: {missing}. Use Play project for complete behavior execution."));
                }
                self.ui_state.camera_view = CameraView::ActiveScene;
                self.preview_controller = controller;
                self.pending_preview.clear();
                self.preview = Some(*loaded);
                self.ui_state.dock = ui::DockTab::Animation;
                self.ui_state
                    .record_event("Preview started in an isolated scene.");
            }
            Ok(Ok(TaskResult::MaterialPreview { id, loaded })) => {
                self.ui_state.material_preview_aspect = loaded
                    .scene
                    .active_camera
                    .and_then(|handle| loaded.scene.cameras.get(handle))
                    .map_or(1.0, myth::Camera::aspect);
                self.ui_state.material_preview = Some(id);
                self.material_preview = Some(*loaded);
                self.material_preview_dirty = false;
            }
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
        if self.review.is_some() {
            self.error = Some("Apply or cancel the open review before continuing.".into());
            return;
        }
        if self.block_unapplied() {
            return;
        }
        if self.task.is_some() {
            self.error = Some("Please wait for the current file operation to finish.".into());
            return;
        }
        self.viewport.cancel(&mut self.loaded);
        self.finish_inspector();
        if (intent.replaces_scene() && self.session.is_dirty())
            || (intent.leaves_project()
                && self.project.as_ref().is_some_and(ProjectSession::is_dirty))
        {
            self.modal = Some(intent);
        } else {
            self.perform(intent);
        }
    }

    fn perform(&mut self, intent: Intent) {
        self.end_pose();
        if matches!(
            &intent,
            Intent::New | Intent::NewEmpty | Intent::Showcase(_) | Intent::Open(_) | Intent::Restore(_)
        ) {
            self.close_material_preview();
        }
        match intent {
            Intent::NewProject(template) => {
                let flush = self.flush_preferences();
                let root = self.ui_state.project.root.clone();
                let renderer = myth_project::ProjectRendererSettings {
                    anisotropy_clamp: self.ui_state.renderer.anisotropy_clamp,
                };
                self.spawn(async move {
                    let Some(file) = rfd::AsyncFileDialog::new()
                        .set_title(template.map_or_else(|| "Create Myth project".into(), |template| format!("Create {} demo project in a new folder", template.label())))
                        .set_directory(root)
                        .set_file_name(template.map_or_else(|| "project.myth-project.json".into(), |template| format!("{}.myth-project.json", template.slug())))
                        .add_filter("Myth project", &["json"])
                        .save_file()
                        .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    flush.await?;
                    let path = file.path().to_path_buf();
                    let install = if let Some(template) = template {
                        Box::pin(project_workspace::create_showcase_project(
                            path,
                            crate::showcase_scenes::bundled_asset_root(),
                            template,
                            renderer,
                        ))
                        .await?
                    } else {
                        let name = scene_display_name(&path);
                        project_workspace::create_project(path, name, renderer).await?
                    };
                    Ok(TaskResult::Workspace {
                        install: Box::new(install),
                        saved: false,
                    })
                });
            }
            Intent::OpenProject(path) => {
                let flush = self.flush_preferences();
                self.spawn(async move {
                    let path = if let Some(path) = path {
                        path
                    } else {
                        let Some(file) = rfd::AsyncFileDialog::new()
                            .set_title("Open Myth project")
                            .add_filter("Myth project", &["json"])
                            .pick_file()
                            .await
                        else {
                            return Ok(TaskResult::Cancelled);
                        };
                        file.path().to_path_buf()
                    };
                    flush.await?;
                    let project = ProjectSession::open(&path).map_err(project_error)?;
                    let config = project_config::load_project(project.root());
                    let recent = config
                        .config
                        .recent_scenes
                        .get(&project.document().project_id)
                        .copied();
                    let install = project_workspace::open_project(path, recent).await?;
                    Ok(TaskResult::Workspace {
                        install: Box::new(install),
                        saved: false,
                    })
                });
            }
            Intent::CloseProject => {
                let flush = self.flush_preferences();
                self.spawn(async move {
                    flush.await?;
                    Ok(TaskResult::ProjectClosed)
                });
            }
            Intent::ProjectScene(id) => {
                let Some(project) = self.project.clone() else {
                    return;
                };
                self.spawn(async move {
                    let install = project_workspace::open_scene(project, id).await?;
                    Ok(TaskResult::Workspace {
                        install: Box::new(install),
                        saved: false,
                    })
                });
            }
            Intent::NewProjectScene | Intent::NewEmptyProjectScene => {
                let empty = matches!(intent, Intent::NewEmptyProjectScene);
                let Some(project) = self.project.clone() else {
                    return;
                };
                self.spawn(async move {
                    let Some(path) = project_scene_destination(
                        &project,
                        "Create scene in project",
                        "new.mythscene",
                    )
                    .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    let name = scene_display_name(&path);
                    let install = if empty { project_workspace::create_empty_scene(project, name, path).await? }
                        else { project_workspace::create_scene(project, name, path).await? };
                    Ok(TaskResult::Workspace {
                        install: Box::new(install),
                        saved: false,
                    })
                });
            }
            Intent::AddProjectScene => {
                let Some(project) = self.project.clone() else {
                    return;
                };
                self.spawn(async move {
                    let Some(file) = rfd::AsyncFileDialog::new()
                        .set_title("Add existing scene to project")
                        .set_directory(project.root())
                        .add_filter("Myth scene", &["mythscene", "json"])
                        .pick_file()
                        .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    let source = file.path().to_path_buf();
                    let destination = if project.relative_scene_path(&source).is_ok() {
                        None
                    } else {
                        let Some(path) = project_scene_destination(
                            &project,
                            "Copy external scene into project",
                            "imported.mythscene",
                        )
                        .await
                        else {
                            return Ok(TaskResult::Cancelled);
                        };
                        Some(path)
                    };
                    let name = scene_display_name(destination.as_deref().unwrap_or(&source));
                    let install =
                        project_workspace::add_scene(project, source, destination, name).await?;
                    Ok(TaskResult::Workspace {
                        install: Box::new(install),
                        saved: false,
                    })
                });
            }
            Intent::Exit => {
                let root = self.ui_state.project.root.clone();
                let settings = self.current_settings();
                let changed = settings != self.saved_settings || self.settings_task.is_some();
                let prior_write = self.settings_task.take();
                self.spawn(async move {
                    if let Some(write) = prior_write {
                        let _ = write.await;
                    }
                    let warning = if changed {
                        project_config::save_project(&root, &settings)
                            .err()
                            .map(|error| {
                                format!("Project settings were not saved before exit: {error}")
                            })
                    } else {
                        None
                    };
                    Ok(TaskResult::Exit(warning))
                });
            }
            Intent::Showcase(preset) => {
                let base = self.ui_state.project.root.clone();
                self.spawn(async move {
                    let document = crate::showcase_scenes::build(
                        &crate::showcase_scenes::bundled_asset_root(),
                        preset,
                    )
                    .await?;
                    let session = EditorSession::from_document(document, base, None)?;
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
            Intent::New | Intent::NewEmpty => {
                let empty = matches!(intent, Intent::NewEmpty);
                let base = self.ui_state.project.root.clone();
                self.spawn(async move {
                    let session = if empty { EditorSession::from_document(myth_scene_io::SceneDocument::new(), base, None)? }
                        else { EditorSession::new(base)? };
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
            Intent::Restore(snapshot) => {
                self.spawn(async move {
                    let (session, loaded) = recovery::restore(&snapshot).await?;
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
                            .add_filter("Myth scene", &["mythscene", "json"])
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
                let save_scene = intent.replaces_scene() && self.session.is_dirty();
                self.after_save = Some(intent);
                if save_scene {
                    self.save(false);
                } else {
                    self.save_project();
                }
            }
        }
    }

    fn save(&mut self, save_as: bool) {
        let session = self.session.clone();
        let project = self.project.clone();
        let active_scene = self.active_project_scene;
        self.spawn(async move {
            let path = if save_as { None } else { session.path.clone() };
            let path = if let Some(path) = path {
                path
            } else {
                let Some(file) = rfd::AsyncFileDialog::new()
                    .set_title("Save Myth scene")
                    .set_directory(
                        project
                            .as_ref()
                            .filter(|_| active_scene.is_some())
                            .map_or(session.asset_base.as_path(), ProjectSession::root),
                    )
                    .set_file_name("untitled.mythscene")
                    .add_filter("Myth scene", &["mythscene", "json"])
                    .save_file()
                    .await
                else {
                    return Ok(TaskResult::Cancelled);
                };
                file.path().to_path_buf()
            };
            if is_project_path(&path) {
                return Err(project_error(
                    "A scene cannot be saved over a project manifest. Choose a .mythscene file.",
                ));
            }
            if let Some(project) = project {
                if active_scene.is_some() {
                    let install =
                        project_workspace::save_scene(project, active_scene, session, path).await?;
                    return Ok(TaskResult::Workspace {
                        install: Box::new(install),
                        saved: true,
                    });
                }
                let install =
                    project_workspace::save_standalone_scene(project, session, path).await?;
                return Ok(TaskResult::Workspace {
                    install: Box::new(install),
                    saved: true,
                });
            }
            let (session, loaded) = workflow::save(session, path).await?;
            Ok(TaskResult::Install {
                session: Box::new(session),
                loaded: Box::new(loaded),
                saved: true,
            })
        });
    }

    fn content_action(&mut self, command: crate::content_library::Command) {
        use crate::content_library::Command;
        match command {
            Command::Project(command) => self.project_action(command),
            Command::ImportModel => self.import(None),
            Command::ImportGaussian => self.import_gaussian(None, crate::gaussian_import::GaussianImportFormat::Auto),
            Command::SelectNode(node) => { self.session.selected = Some(node); self.ui_state.inspect_node(); }
            Command::Inspect(id) => {
                if self.block_unapplied() { return; }
                if let Some(node) = self.session.document.nodes.iter().find(|node| node.gaussian.as_ref().is_some_and(|g| g.asset == id)) {
                    self.session.selected = Some(node.id.clone()); self.ui_state.inspect_node();
                } else {
                    self.ui_state.selected_asset = Some(id); self.ui_state.inspector = ui::InspectorTab::Material;
                }
            }
            Command::MoveToFolder { key, folder } => {
                if self.preview.is_some() || self.block_unapplied() { return; }
                match crate::content_library::move_to_folder(&self.session.document, &key, &folder) {
                    Ok(document) => self.edit(|session| session.apply_document("Move asset to collection", document).map(|_| ())),
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            Command::PlaceModel(_) | Command::PlaceGaussian(_) => {
                if self.preview.is_some() || self.block_unapplied() { return; }
                self.finish_inspector();
                self.viewport.cancel(&mut self.loaded);
                let session = self.session.clone();
                self.spawn(async move {
                    let (session, loaded) = match command {
                        Command::PlaceModel(key) => crate::content_library::place_model(session, &key).await?,
                        Command::PlaceGaussian(id) => crate::gaussian_import::instantiate_asset(session, &id).await?,
                        _ => unreachable!(),
                    };
                    Ok(TaskResult::Install { session: Box::new(session), loaded: Box::new(loaded), saved: false })
                });
            }
        }
    }

    fn import_gaussian(&mut self, path: Option<PathBuf>, format: crate::gaussian_import::GaussianImportFormat) {
        if self.block_unapplied() || self.task.is_some() || self.preview.is_some() || self.modal.is_some() || self.review.is_some() { return; }
        self.viewport.cancel(&mut self.loaded);
        self.finish_inspector();
        let session = self.session.clone();
        self.spawn(async move {
            let path = if let Some(path) = path { path } else {
                let dialog = rfd::AsyncFileDialog::new().set_title("Import 3D Gaussian asset");
                let dialog = if format == crate::gaussian_import::GaussianImportFormat::MemoryGroveSurfels {
                    dialog.add_filter("Memory Grove surfels", &["surfels", "bin"])
                } else { dialog.add_filter("3D Gaussian", &["ply", "mgs", "myth-gaussian", "surfels"]) };
                let Some(file) = dialog.pick_file().await else { return Ok(TaskResult::Cancelled); };
                file.path().to_path_buf()
            };
            let (session, loaded) = crate::gaussian_import::import(session, path, format).await?;
            Ok(TaskResult::Install { session: Box::new(session), loaded: Box::new(loaded), saved: false })
        });
    }

    fn import(&mut self, path: Option<PathBuf>) {
        if self.block_unapplied() {
            return;
        }
        if self.task.is_some()
            || self.preview.is_some()
            || self.modal.is_some()
            || self.review.is_some()
        {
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

    fn import_texture(&mut self, hdr: bool, environment: bool) {
        self.import_texture_target(
            hdr,
            environment.then_some(crate::render_settings::EnvironmentImportTarget::Both),
        );
    }

    fn import_lut(&mut self) {
        let session = self.session.clone();
        self.spawn(async move {
            let Some(file) = rfd::AsyncFileDialog::new()
                .set_title("Import and apply color LUT")
                .add_filter("3D color LUT", &["cube", "bin"])
                .pick_file()
                .await
            else {
                return Ok(TaskResult::Cancelled);
            };
            let (session, loaded) =
                workflow::import_lut(session, file.path().to_path_buf()).await?;
            Ok(TaskResult::Install {
                session: Box::new(session),
                loaded: Box::new(loaded),
                saved: false,
            })
        });
    }

    fn import_texture_target(
        &mut self,
        hdr: bool,
        environment: Option<crate::render_settings::EnvironmentImportTarget>,
    ) {
        let session = self.session.clone();
        self.spawn(async move {
            let dialog = rfd::AsyncFileDialog::new().set_title(if environment.is_some() {
                "Import HDR environment"
            } else {
                "Import texture"
            });
            let dialog = if hdr {
                dialog.add_filter("HDR image", &["hdr", "exr"])
            } else {
                dialog.add_filter("Image", &["png", "jpg", "jpeg", "webp"])
            };
            let Some(file) = dialog.pick_file().await else {
                return Ok(TaskResult::Cancelled);
            };
            let (session, loaded) = workflow::import_texture_with_target(
                session,
                file.path().to_path_buf(),
                hdr,
                environment,
            )
            .await?;
            Ok(TaskResult::Install {
                session: Box::new(session),
                loaded: Box::new(loaded),
                saved: false,
            })
        });
    }

    fn block_unapplied(&mut self) -> bool {
        let pending = self.ui_state.pending_panels();
        if pending.is_empty() {
            return false;
        }
        self.error = Some(format!(
            "Apply or revert the unapplied changes in {} before continuing.",
            pending.join(", ")
        ));
        true
    }

    fn frame_selected(&mut self) {
        let scene = self
            .preview
            .as_ref()
            .or(self.pose.as_ref().map(|pose| &pose.loaded))
            .unwrap_or(&self.loaded);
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

#[derive(Debug, PartialEq, Eq)]
enum AuthoringRuntimeInstall {
    Animation,
    Properties,
    Rebuild,
}

/// Dispatch ordinary authoring edits, including Undo after pose mode has ended.
/// This branch only updates the existing authoring runtime: restoring an action
/// must not implicitly reopen pose mode or reload the scene's source resources.
fn install_authoring_runtime(
    before: &myth_scene_io::SceneDocument,
    after: &myth_scene_io::SceneDocument,
    loaded: &mut LoadedScene,
) -> AuthoringRuntimeInstall {
    if before.animation != after.animation
        && let Ok(update) = crate::animation_runtime_sync::prepare(before, after, loaded)
    {
        return if update.install(loaded).is_ok() {
            AuthoringRuntimeInstall::Animation
        } else {
            AuthoringRuntimeInstall::Rebuild
        };
    }
    if runtime_sync::can_patch(before, after) && runtime_sync::patch(loaded, before, after).is_ok()
    {
        AuthoringRuntimeInstall::Properties
    } else {
        AuthoringRuntimeInstall::Rebuild
    }
}

fn pose_after_animation_edit(
    before: &myth_scene_io::SceneDocument,
    after: &myth_scene_io::SceneDocument,
    current: Option<&PoseSession>,
) -> Option<PoseSession> {
    // New and renamed actions have an explicit new key. Prefer it over the old
    // pose selection, including an independent Duplicate made while paused.
    let added = after
        .animation
        .players
        .iter()
        .find_map(|(player, settings)| {
            settings
                .actions
                .keys()
                .find(|action| {
                    before
                        .animation
                        .players
                        .get(player)
                        .is_none_or(|old| !old.actions.contains_key(*action))
                })
                .map(|action| {
                    PoseSession::new(
                        player.clone(),
                        action.clone(),
                        current.map_or(0.0, |pose| pose.time),
                    )
                })
        });
    let mut pose = added.or_else(|| current.cloned())?;
    if !after
        .animation
        .players
        .get(&pose.player)
        .is_some_and(|player| player.actions.contains_key(&pose.action))
    {
        return None;
    }
    pose.playing = false;
    Some(pose)
}

/// Prepare the entire preview transaction before replacing the editing scene.
/// Failed loads or invalid initial actions cannot start simulation or leave a
/// command queued for a later scene.
async fn prepare_preview(
    document: &myth::scene_io::SceneDocument,
    base: &std::path::Path,
    initial_command: Option<PreviewCommand>,
) -> IoResult<TaskResult> {
    let mut loaded = workflow::instantiate_preview(document, base).await?;
    let mut controller = PreviewController::default();
    if let Some(command) = initial_command {
        controller
            .apply(command, &mut loaded, &Input::default())
            .map_err(myth::scene_io::SceneIoError::Invalid)?;
    }
    Ok(TaskResult::Preview {
        loaded: Box::new(loaded),
        controller,
    })
}

fn native_window(window: &dyn Window) -> &winit::window::Window {
    window
        .as_any()
        .downcast_ref()
        .expect("editor requires native winit backend")
}

fn project_error(error: impl std::fmt::Display) -> myth_scene_io::SceneIoError {
    myth_scene_io::SceneIoError::Invalid(format!("Project: {error}"))
}

fn open_intent(path: PathBuf) -> Intent {
    if is_project_path(&path) {
        Intent::OpenProject(Some(path))
    } else {
        Intent::Open(Some(path))
    }
}

fn is_project_path(path: &std::path::Path) -> bool {
    path.file_name().is_some_and(|name| {
        name.to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(".myth-project.json")
    })
}

fn catalog_scene_for_path(project: &ProjectSession, path: &std::path::Path) -> Option<SceneId> {
    project_workspace::find_scene(project, path)
}

fn scene_display_name(path: &std::path::Path) -> String {
    let name = path
        .file_name()
        .map_or_else(|| "Scene".into(), |name| name.to_string_lossy());
    for suffix in [
        ".myth-project.json",
        ".myth-scene.json",
        ".mythscene.json",
        ".mythscene",
        ".scene.json",
        ".json",
    ] {
        if let Some(stem) = name.strip_suffix(suffix) {
            return stem.to_owned();
        }
    }
    name.into_owned()
}

async fn project_scene_destination(
    project: &ProjectSession,
    title: &str,
    name: &str,
) -> Option<PathBuf> {
    let scenes = project.root().join("scenes");
    rfd::AsyncFileDialog::new()
        .set_title(title)
        .set_directory(if scenes.is_dir() {
            scenes.as_path()
        } else {
            project.root()
        })
        .set_file_name(name)
        .add_filter("Myth scene", &["mythscene", "json"])
        .save_file()
        .await
        .map(|file| file.path().to_path_buf())
}

fn unsaved_dialog(
    ctx: &egui::Context,
    scene_dirty: bool,
    project_dirty: bool,
) -> Option<UnsavedChoice> {
    let mut choice = None;
    egui::Modal::new(egui::Id::new("unsaved_scene")).show(ctx, |ui| {
        ui.heading(match (scene_dirty, project_dirty) {
            (true, true) => "Save changes to the scene and project?",
            (false, true) => "Save changes to this project?",
            _ => "Save changes to this scene?",
        });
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

fn shortcuts(ctx: &egui::Context, playing: bool, viewport_active: bool, state: &mut UiState) -> Vec<UiAction> {
    if ctx.text_edit_focused() {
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
        if !playing && viewport_active {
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
        }
    });
    actions
}

/// CPU/GPU viewport smoke check; this path does not need a desktop window.
pub fn smoke_test() -> myth::Result<()> {
    crate::smoke::run()
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth::scene_io::{NodeDocument, SceneDocument};

    #[test]
    fn transform_shortcuts_require_an_editing_viewport() {
        for (playing, viewport_active, changes) in [
            (false, true, true), (false, false, false), (true, true, false),
        ] {
            let context = egui::Context::default();
            let mut state = UiState::default();
            let _ = context.run_ui(egui::RawInput {
                events: [Key::E, Key::F].into_iter().map(|key| egui::Event::Key {
                    key, physical_key: None, pressed: true, repeat: false,
                    modifiers: Modifiers::NONE,
                }).collect(),
                ..Default::default()
            }, |_| {
                let actions = shortcuts(&context, playing, viewport_active, &mut state);
                assert_eq!(state.mode == TransformMode::Rotate, changes);
                assert_eq!(actions.iter().any(|action| matches!(action, UiAction::FrameSelected)), changes);
            });
        }
    }

    #[test]
    fn timeline_focus_keeps_global_undo_redo_and_save_shortcuts_available() {
        let context = egui::Context::default();
        let mut state = UiState::default();
        for key in [Key::Z, Key::Y, Key::S] {
            let _ = context.run_ui(egui::RawInput::default(), |ui| {
                ui.allocate_response(egui::vec2(200.0, 80.0), egui::Sense::click_and_drag())
                    .request_focus();
            });
            let mut actions = Vec::new();
            let _ = context.run_ui(
                egui::RawInput {
                    modifiers: Modifiers::COMMAND,
                    events: vec![egui::Event::Key {
                        key,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: Modifiers::COMMAND,
                    }],
                    ..Default::default()
                },
                |ui| {
                    ui.allocate_response(egui::vec2(200.0, 80.0), egui::Sense::click_and_drag());
                    assert!(!context.text_edit_focused());
                    actions = shortcuts(&context, false, false, &mut state);
                },
            );
            assert!(matches!(
                (key, actions.as_slice()),
                (Key::Z, [UiAction::Undo])
                    | (Key::Y, [UiAction::Redo])
                    | (Key::S, [UiAction::Save])
            ));
        }
    }

    #[tokio::test]
    async fn authoring_dispatch_keeps_recording_and_deleted_action_undo_in_place_without_pose() {
        use crate::animation_authoring::{
            TrsChannels, create_transform_clip, record_transform, remove_action,
        };

        let mut session = EditorSession::new(PathBuf::from(".")).unwrap();
        let target = session
            .document
            .nodes
            .iter()
            .find(|node| node.name.as_deref() == Some("Box"))
            .unwrap()
            .id
            .clone();
        let document = create_transform_clip(&session.document, &target, TrsChannels::TR).unwrap();
        session
            .apply_document("Create animation", document)
            .unwrap();
        let action = session.document.animation.players[&target]
            .actions
            .keys()
            .next()
            .unwrap()
            .clone();
        let original = session.document.clone();
        let mut loaded = workflow::instantiate_document(&session.document, &session.asset_base)
            .await
            .unwrap();
        let scene_id = loaded.scene.id();
        let nodes = loaded.bindings.nodes.clone();
        let mesh = loaded.scene.mesh(nodes[&target]).unwrap();
        let (geometry, material) = (mesh.geometry, mesh.material);
        let geometry_identity = loaded
            .assets
            .geometries
            .get_entry_with_identity(geometry)
            .unwrap();
        let material_identity = loaded
            .assets
            .materials
            .get_entry_with_identity(material)
            .unwrap();
        let authored = original
            .nodes
            .iter()
            .find(|node| node.id == target)
            .unwrap()
            .transform
            .clone();

        // This is the same no-pose dispatch called by EditorApp::install_candidate.
        // It is synchronous and cannot create a new pose runtime or reopen assets.
        let install = |before: &SceneDocument, after: &SceneDocument, loaded: &mut LoadedScene| {
            assert_eq!(
                install_authoring_runtime(before, after, loaded),
                AuthoringRuntimeInstall::Animation
            );
            assert_eq!(loaded.bindings.animation, after.animation);
            assert_eq!(loaded.scene.id(), scene_id);
            assert_eq!(loaded.bindings.nodes, nodes);
            let actual_geometry = loaded
                .assets
                .geometries
                .get_entry_with_identity(geometry)
                .unwrap();
            let actual_material = loaded
                .assets
                .materials
                .get_entry_with_identity(material)
                .unwrap();
            assert!(Arc::ptr_eq(&actual_geometry.0, &geometry_identity.0));
            assert!(Arc::ptr_eq(&actual_material.0, &material_identity.0));
            assert_eq!(
                (actual_geometry.1, actual_geometry.2),
                (geometry_identity.1, geometry_identity.2)
            );
            assert_eq!(
                (actual_material.1, actual_material.2),
                (material_identity.1, material_identity.2)
            );
            assert_eq!(
                myth_scene_io::TransformDocument::from_runtime(
                    &loaded.scene.node(nodes[&target]).unwrap().transform
                )
                .unwrap(),
                authored,
                "Undo must retain the authored pose rather than sample restored startup actions"
            );
        };

        let mut recorded_pose = authored.clone();
        recorded_pose.translation = [5.0, 2.0, 3.0];
        let recorded = record_transform(
            &original,
            &target,
            &action,
            &target,
            2.0,
            &recorded_pose,
            TrsChannels::TR,
        )
        .unwrap();
        session
            .apply_document("Record pose", recorded.clone())
            .unwrap();
        install(&original, &session.document, &mut loaded);

        // End pose, then undo/redo a recorded frame through the ordinary path.
        assert!(session.undo());
        assert_eq!(session.document, original);
        install(&recorded, &session.document, &mut loaded);
        assert!(session.redo());
        assert_eq!(session.document, recorded);
        install(&original, &session.document, &mut loaded);

        // Removing the active action ends pose mode. Undo must still use the
        // animation update, despite no authoring pose remaining in the app.
        let removed = remove_action(&recorded, &target, &action, true).unwrap();
        session
            .apply_document("Delete animation", removed.clone())
            .unwrap();
        install(&recorded, &session.document, &mut loaded);
        assert!(
            loaded.scene.animation_mixers[nodes[&target]]
                .get_action(&action)
                .is_none()
        );
        assert!(session.undo());
        assert_eq!(session.document, recorded);
        install(&removed, &session.document, &mut loaded);
        assert!(
            loaded.scene.animation_mixers[nodes[&target]]
                .get_action(&action)
                .is_some()
        );
        assert!(session.redo());
        assert_eq!(session.document, removed);
        install(&recorded, &session.document, &mut loaded);
    }

    #[tokio::test]
    async fn authoring_dispatch_preserves_property_patch_and_structural_rebuild_paths() {
        let before = disabled_animation();
        let mut loaded = workflow::instantiate_document(&before, std::path::Path::new("."))
            .await
            .unwrap();
        let mut renamed = before.clone();
        renamed.nodes[0].name = Some("Camera target".into());
        assert_eq!(
            install_authoring_runtime(&before, &renamed, &mut loaded),
            AuthoringRuntimeInstall::Properties
        );
        let current = animation_pose::pose_document(&renamed, &loaded);
        let mut structural = renamed.clone();
        structural.nodes.push(NodeDocument::new("new node"));
        structural.roots.push("new node".into());
        assert_eq!(
            install_authoring_runtime(&renamed, &structural, &mut loaded),
            AuthoringRuntimeInstall::Rebuild
        );
        assert_eq!(animation_pose::pose_document(&renamed, &loaded), current);
    }

    #[test]
    fn pose_selection_follows_duplicate_and_rename_and_exits_after_removal() {
        let source = disabled_animation();
        let current = PoseSession::new("target", "Rotation", 2.0);
        let renamed =
            crate::animation_authoring::rename_action(&source, "target", "Rotation", "Camera move")
                .unwrap();
        let resumed = pose_after_animation_edit(&source, &renamed, Some(&current)).unwrap();
        assert_eq!(resumed.action, "Camera move");
        assert_eq!(resumed.time.to_bits(), current.time.to_bits());
        let duplicated =
            crate::animation_authoring::duplicate_action(&source, "target", "Rotation").unwrap();
        let resumed = pose_after_animation_edit(&source, &duplicated, Some(&current)).unwrap();
        assert_ne!(resumed.action, current.action);
        assert_eq!(resumed.time.to_bits(), current.time.to_bits());
        assert_ne!(
            duplicated.animation.players["target"].actions[&resumed.action].clip,
            source.animation.players["target"].actions["Rotation"].clip
        );
        let removed =
            crate::animation_authoring::remove_action(&source, "target", "Rotation", true).unwrap();
        assert!(pose_after_animation_edit(&source, &removed, Some(&current)).is_none());
    }

    fn disabled_animation() -> SceneDocument {
        let mut document = SceneDocument::new();
        document.nodes.push(NodeDocument::new("target"));
        document.roots.push("target".into());
        let mut document =
            crate::animation_editor::create_rotation_clip(&document, "target").unwrap();
        document
            .animation
            .players
            .get_mut("target")
            .unwrap()
            .actions
            .get_mut("Rotation")
            .unwrap()
            .enabled = false;
        document
    }

    #[tokio::test]
    async fn initial_action_is_playable_before_async_preview_is_installed() {
        let document = disabled_animation();
        let result = prepare_preview(
            &document,
            std::path::Path::new("."),
            Some(PreviewCommand::PlayAction {
                player: "target".into(),
                action: "Rotation".into(),
            }),
        )
        .await
        .unwrap();
        let TaskResult::Preview {
            mut loaded,
            mut controller,
        } = result
        else {
            panic!("expected fully prepared preview");
        };
        assert!(controller.status(&loaded).actions["target"]["Rotation"].enabled);
        controller.advance(&mut loaded, &Input::default(), 0.1);
        assert!(controller.status(&loaded).actions["target"]["Rotation"].time > 0.0);
        assert_eq!(loaded.bindings.animation, document.animation);

        let result = prepare_preview(&document, std::path::Path::new("."), None)
            .await
            .unwrap();
        let TaskResult::Preview { loaded, controller } = result else {
            panic!("expected scene preview");
        };
        assert!(!controller.status(&loaded).actions["target"]["Rotation"].enabled);
    }

    #[tokio::test]
    async fn failed_initial_action_never_returns_a_preview_to_install() {
        let document = disabled_animation();
        assert!(
            prepare_preview(
                &document,
                std::path::Path::new("."),
                Some(PreviewCommand::PlayAction {
                    player: "target".into(),
                    action: "missing".into(),
                })
            )
            .await
            .is_err()
        );

        let mut document = document;
        let clip = document.animation.clips.values_mut().next().unwrap();
        clip.duration = 0.0;
        for track in &mut clip.tracks {
            track.times.truncate(1);
            if let myth::scene_io::AnimationValues::Quaternion(values) = &mut track.values {
                values.truncate(1);
            }
        }
        document.validate().unwrap();
        let result = prepare_preview(
            &document,
            std::path::Path::new("."),
            Some(PreviewCommand::PlayAction {
                player: "target".into(),
                action: "Rotation".into(),
            }),
        )
        .await;
        assert!(
            matches!(result, Err(myth::scene_io::SceneIoError::Invalid(message)) if message.contains("no duration"))
        );
    }
}
