//! Window lifecycle, viewport input routing and frame rendering.

use super::files::{open_intent, unsaved_dialog};
use super::{EditorApp, Intent, Review};
use crate::animation::pose as animation_pose;
use crate::animation::preview::PreviewCommand;
use crate::animation::preview::PreviewController;
use crate::project::config as project_config;
use crate::scene::session::EditorSession;
use crate::scene::workflow;
use crate::ui;
use crate::ui::TransformMode;
use crate::ui::TransformSpace;
use crate::ui::UiAction;
use crate::ui::UiInput;
use crate::ui::UiState;
use crate::ui::review as review_panel;
use crate::viewport::camera as camera_editor;
use crate::viewport::camera::CameraView;
use crate::viewport::controller::Viewport;
use egui::Key;
use egui::Modifiers;
use myth::gizmos::GizmoMode;
use myth::gizmos::GizmoPhase;
use myth::gizmos::GizmoSpace;
use myth::prelude::*;
use myth::resources::Input;
use myth_egui::UiPass;
use myth_egui::UiPassNode;
use myth_project::ProjectSession;
use std::any::Any;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::event::WindowEvent;

/// Use one scene priority for camera/UI preparation, viewport updates and GPU
/// publication. A candidate must be rendered with the camera prepared for it.
pub(super) fn visible_scene<T>(
    agent_animation: Option<T>,
    agent: Option<T>,
    terrain: Option<T>,
    material: Option<T>,
    play: Option<T>,
    pose: Option<T>,
    authored: T,
) -> T {
    agent_animation
        .or(agent)
        .or(terrain)
        .or(material)
        .or(play)
        .or(pose)
        .unwrap_or(authored)
}

#[cfg(test)]
#[path = "terrain_preview_tests.rs"]
mod terrain_preview_tests;

impl AppHandler for EditorApp {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        crate::terrain_preview::configure(&mut engine.renderer)
            .expect("valid desktop terrain preview profile");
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
            terrain: super::terrain::TerrainWorkspace::default(),
            previs: super::previs::PrevisWorkspace::default(),
            agent: super::agent::AgentWorkspace::default(),
            agent_preview: None,
            agent_animation_preview: None,
            render_extension: Box::<crate::demo_support::PreviewAdapter>::default(),
            render_error_scene: Scene::new(),
            project_runtime: crate::project::runtime::ProjectRuntime::default(),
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
            preview_input_router: crate::viewport::input::PreviewInputRouter::default(),
            ui_pass,
            ui_state: UiState::default(),
            viewport: Viewport::default(),
            camera_monitor: super::camera_monitor::CameraMonitorWorkspace::default(),
            asset_library: super::asset_library::LibraryWorkspace::default(),
            asset_preview: super::asset_preview::AssetPreviewWorkspace::default(),
            material_workbench_preview:
                super::asset_preview::material::MaterialDraftPreview::default(),
            material_workbench_source: None,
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
        app.ui_state.project_manager.open = true;
        app.ui_state
            .asset_workspace
            .favorites
            .clone_from(&config.config.asset_favorites);
        app.ui_state
            .project_manager
            .recent
            .clone_from(&workspace.config.recent_projects);
        app.ui_state.project.auto_recovery = config.config.auto_recovery;
        app.ui_state.project.recovery_keep = config.config.recovery_keep;
        app.ui_state.editor_camera = config.config.editor_camera.clone();
        app.ui_state.agent.config = config.config.agent.clone();
        app.initialize_agent_connections();
        app.ui_state.renderer = config.config.renderer.clone();
        app.ui_state.viewport_preferences = config.config.viewport.clone();
        if let Some(warning) = warning {
            app.error = Some(warning);
        }
        if let Some(path) = std::env::args_os().nth(1) {
            let path = PathBuf::from(path);
            app.perform(open_intent(path));
        } else if let Some(path) = workspace.config.project_to_reopen() {
            app.perform(Intent::OpenProject(Some(path.to_path_buf())));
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
            if path.is_dir() {
                self.request(open_intent(path.clone()));
            } else if let Some(kind) = super::asset_library::import_kind(path) {
                self.begin_library_import(kind, Some(path.clone()), None);
            } else {
                self.request(open_intent(path.clone()));
            }
            return true;
        }
        // egui consumes viewport clicks too. Keep an independent raw stream;
        // PreviewInputRouter grants only gestures owned by the scene image.
        crate::viewport::input::process_window_event(&mut self.raw_preview_input, event);
        self.ui_pass.handle_input(native_window(window), event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.poll_previs();
        self.poll_task();
        self.poll_asset_library();
        if self.ui_state.material_workbench.open {
            self.sync_material_texture_picker();
        }
        self.poll_project_runtime();
        self.poll_agent(engine);
        self.background_work();
        self.ui_state.observe_error(self.error.as_deref());
        if self.task.is_none() {
            self.ui_state
                .reconcile(self.agent.document().unwrap_or(&self.session.document));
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
        self.refresh_sequence_ui();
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
        let visible = visible_scene(
            self.agent_animation_preview.as_ref(),
            self.agent_preview.as_ref(),
            self.terrain.preview.as_ref(),
            self.material_preview.as_ref(),
            self.preview.as_ref(),
            self.pose.as_ref().map(|pose| &pose.loaded),
            &self.loaded,
        );
        self.ui_state.runtime_cameras = Some(camera_editor::camera_ui_snapshot(visible));
        if self.ui_state.camera_monitor.rendered_scene != Some(visible.scene.id()) {
            self.ui_state.camera_monitor.clear_image();
        }
        self.ui_state.camera_path.refresh(
            self.agent.document().unwrap_or(&self.session.document),
            self.session.selected.as_deref(),
            self.session.revision(),
            visible.scene.id(),
        );
        let preview_status = self
            .preview
            .as_ref()
            .map(|loaded| self.preview_controller.status(loaded));
        let busy = self.task.is_some()
            || self.viewport.is_dragging()
            || self.review.is_some()
            || self.agent_reviewing();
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
                    document: self.agent_display_document(),
                    selection: self.agent_selection(),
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
            if let UiAction::Agent(command) = action {
                self.agent_action(command);
            } else if let UiAction::Previs(command) = action {
                self.previs_action(command);
            } else if let UiAction::Sequence(command) = action {
                self.sequence_action(command);
            } else if let UiAction::Runtime(command) = action {
                self.runtime_action(command);
            } else if let UiAction::BehaviorCode(command) = action {
                self.behavior_code_action(command);
            } else if self.agent_reviewing() {
                self.inspect_agent_action(action);
            } else {
                authoring_actions.push(action);
            }
        }
        if self.modal.is_none()
            && self.review.is_none()
            && self.task.is_none()
            && !self.agent_reviewing()
            && !self.viewport.is_dragging()
        {
            if self.inspector_edit && !output.inspector_editing {
                self.finish_inspector();
            }
            for action in authoring_actions {
                self.action(action, output.inspector_editing);
            }
            let viewport_shortcuts = output.viewport_hovered && self.material_preview.is_none();
            for action in shortcuts(
                &ctx,
                self.preview.is_some(),
                viewport_shortcuts,
                &mut self.ui_state,
            ) {
                self.action(action, false);
            }
            for action in group_shortcuts(
                &ctx,
                viewport_shortcuts && self.preview.is_none(),
                self.session.selected.as_deref(),
                self.ui_state.group_scope.as_deref(),
            ) {
                self.action(action, false);
            }
        }
        self.loaded.assets.process_loading_events();
        if let Some(candidate) = &mut self.terrain.preview {
            candidate.assets.process_loading_events();
        }
        if let Some(candidate) = &mut self.agent_preview {
            candidate.assets.process_loading_events();
        }
        if let Some(sample) = &mut self.agent_animation_preview {
            sample.assets.process_loading_events();
        }
        if let Some(material) = &mut self.material_preview {
            material.assets.process_loading_events();
        }
        if let Some(preview) = &mut self.preview {
            preview.assets.process_loading_events();
            let routed = self.preview_input_router.route(
                &self.raw_preview_input,
                &ctx,
                output.viewport,
                output.viewport_interacting,
                &self.ui_state.camera_view,
                self.ui_state.camera_aspect,
                preview,
                self.task.is_some()
                    || self.modal.is_some()
                    || self.review.is_some()
                    || self.material_preview.is_some(),
            );
            let active_camera = preview.scene.active_camera;
            if let Some(camera) = routed.camera {
                preview.scene.active_camera = Some(camera);
            }
            self.preview_controller
                .advance(preview, &routed.input, frame.dt);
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
                    self.camera_monitor.invalidate_history();
                }
            }
            if matches!(self.ui_state.camera_view, CameraView::Camera(_))
                && preview.scene.active_camera == routed.camera
            {
                preview.scene.active_camera = active_camera;
            }
            for diagnostic in preview.scene.drain_behavior_diagnostics() {
                self.ui_state.record_event(format!(
                    "Behavior {}: {}",
                    diagnostic.id, diagnostic.message
                ));
            }
        } else {
            self.preview_input_router.reset();
        }
        self.raw_preview_input.start_frame();
        let playing = self.preview.is_some();
        let material_preview_open = self.material_preview.is_some();
        let agent_reviewing = self.agent_reviewing();
        let agent_loading = self.agent.loading();
        let selected = (!playing && !material_preview_open && !agent_reviewing)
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
        let visible = visible_scene(
            self.agent_animation_preview.as_mut(),
            self.agent_preview.as_mut(),
            self.terrain.preview.as_mut(),
            self.material_preview.as_mut(),
            self.preview.as_mut(),
            self.pose.as_mut().map(|pose| &mut pose.loaded),
            &mut self.loaded,
        );
        let posed_document = self.ui_state.pose_document.clone();
        let (width, height) = engine.size();
        self.viewport
            .set_editor_camera_settings(self.ui_state.editor_camera.clone());
        self.ui_state.renderer.apply(&mut engine.renderer);
        self.viewport.set_helper_visibility(
            !playing && !material_preview_open && !agent_reviewing,
            self.ui_state.viewport_preferences.show_grid,
            self.ui_state.viewport_preferences.show_bounds,
        );
        self.viewport.set_scene_helper_visibility(
            self.ui_state.viewport_preferences.show_cameras,
            self.ui_state.viewport_preferences.show_lights,
        );
        self.viewport.set_camera_path(
            self.ui_state
                .viewport_preferences
                .show_camera_paths
                .then(|| self.ui_state.camera_path.path.clone())
                .flatten(),
        );
        if self.agent.document().is_some() {
            self.viewport
                .set_temporary_authoring_context(self.ui_state.group_scope.as_deref());
        } else {
            self.viewport.set_authoring_context(
                self.session.revision(),
                self.ui_state.group_scope.as_deref(),
            );
        }
        let view = self.viewport.update(
            visible,
            selected,
            posed_document
                .as_deref()
                .or(self.agent.document())
                .or(self.terrain.document.as_ref())
                .unwrap_or(&self.session.document),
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
                && !self.ui_state.terrain.pending
                && !agent_loading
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
            && !self.ui_state.terrain.pending
            && !agent_reviewing
            && self.material_preview.is_none()
            && self.task.is_none()
            && self.modal.is_none()
            && self.review.is_none()
        {
            if let Some(selection) = view.selection {
                if let (Some(id), Some(scope)) = (&selection, &self.ui_state.group_scope)
                    && crate::scene::node_policy::PolicyIndex::new(&self.session.document)
                        .is_ok_and(|policy| !policy.is_descendant_or_self(id, scope))
                {
                    self.ui_state.group_scope = None;
                }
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
        use myth::renderer::graph::core::{GraphBlackboard, HookDepthRequirement, HookStage};
        let workbench = &mut self.ui_state.material_workbench;
        if workbench.open
            && let Some(document) = &workbench.document
        {
            if self
                .material_workbench_source
                .as_ref()
                .is_none_or(|(source, base)| source != document || base != &self.session.asset_base)
            {
                self.material_workbench_preview
                    .submit(document.clone(), self.session.asset_base.clone());
                self.material_workbench_source =
                    Some((document.clone(), self.session.asset_base.clone()));
            }
            self.material_workbench_preview.render(
                &engine.renderer,
                &mut workbench.preview,
                &mut self.ui_pass,
            );
        } else if self.material_workbench_source.take().is_some() {
            self.material_workbench_preview
                .clear(&mut workbench.preview, &mut self.ui_pass);
        } else {
            workbench.preview.requested = false;
            self.material_workbench_preview.render(
                &engine.renderer,
                &mut workbench.preview,
                &mut self.ui_pass,
            );
        }
        self.asset_preview.render(
            &engine.renderer,
            self.project
                .as_ref()
                .map(myth_project::ProjectSession::root),
            &mut self.ui_state.asset_workspace,
            &mut self.ui_pass,
        );
        let Some(camera) = self.viewport.prepare_render_camera(&engine.renderer) else {
            return;
        };
        self.begin_agent_capture(engine, &camera);
        let monitor_enabled = self.preview.is_none()
            && self.material_preview.is_none()
            && self.ui_state.camera_view == CameraView::Editor;
        let loaded = visible_scene(
            self.agent_animation_preview.as_mut(),
            self.agent_preview.as_mut(),
            self.terrain.preview.as_mut(),
            self.material_preview.as_mut(),
            self.preview.as_mut(),
            self.pose.as_mut().map(|pose| &mut pose.loaded),
            &mut self.loaded,
        );
        // The update authority evaluates once. Both views then borrow exactly
        // one publication; neither rendering order nor redraw advances it.
        loaded.scene.prepare_render();
        let result =
            self.render_extension
                .prepare(&mut engine.renderer, &loaded.scene, &loaded.assets);
        let render_failed = result.is_err();
        if let Err(error) = result {
            self.error = Some(format!("Scene render extension: {error}"));
            self.agent.fail_capture(engine);
        }
        // Keep the error UI and Undo usable even if a runtime behavior corrupts
        // its renderer bindings. No failed or stale producer is injected.
        let scene = if render_failed {
            &mut self.render_error_scene
        } else {
            &mut loaded.scene
        };
        let time = engine.frame_time();
        let frame = scene.publish_frame();
        self.camera_monitor.render(
            &engine.renderer,
            &frame,
            &loaded.bindings,
            &loaded.assets,
            &mut self.ui_state.camera_monitor,
            &mut self.ui_pass,
            monitor_enabled && !render_failed,
            self.session.revision(),
            time,
        );
        let camera = if render_failed {
            let Some(camera) = self
                .viewport
                .prepare_render_camera_for_scene(&engine.renderer, frame.id().scene_id())
            else {
                return;
            };
            camera
        } else {
            camera
        };
        let Some(composer) = engine.renderer.begin_prepared_view(
            &frame,
            self.viewport.render_view_mut(),
            camera,
            &loaded.assets,
            time,
        ) else {
            return;
        };
        let composer = if render_failed {
            composer
        } else {
            self.render_extension.inject(composer)
        };
        self.ui_pass
            .resolve_textures(composer.device(), composer.resource_manager());
        let ui_pass = &mut self.ui_pass;
        composer
            .add_custom_pass_with_depth(
                HookStage::AfterPostProcess,
                HookDepthRequirement::None,
                move |graph, blackboard| {
                    let surface_out = graph.add_pass("Editor UI", |builder| {
                        let target =
                            builder.mutate_texture(blackboard.surface_out, "Editor surface");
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
                },
            )
            .render();
    }
}

impl Drop for EditorApp {
    fn drop(&mut self) {
        self.stop_viewport_preview();
    }
}

fn native_window(window: &dyn Window) -> &winit::window::Window {
    window
        .as_any()
        .downcast_ref()
        .expect("editor requires native winit backend")
}

pub(super) fn shortcuts(
    ctx: &egui::Context,
    playing: bool,
    viewport_active: bool,
    state: &mut UiState,
) -> Vec<UiAction> {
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

/// Group navigation belongs to the viewport; text and timeline widgets retain
/// their own Enter/Escape behavior. Hierarchy rows handle their focused keys.
pub(super) fn group_shortcuts(
    ctx: &egui::Context,
    viewport_active: bool,
    selected: Option<&str>,
    scope: Option<&str>,
) -> Vec<UiAction> {
    if !viewport_active || ctx.egui_wants_keyboard_input() || egui::Popup::is_any_open(ctx) {
        return Vec::new();
    }
    let mut actions = Vec::new();
    ctx.input_mut(|input| {
        if let Some(id) = selected
            && input.consume_key(Modifiers::NONE, Key::Enter)
        {
            actions.push(UiAction::EnterGroup(id.to_owned()));
        }
        if scope.is_some() && input.consume_key(Modifiers::NONE, Key::Escape) {
            actions.push(UiAction::ExitGroup);
        }
    });
    actions
}
