//! Atomic authoring edits and isolated animation, pose and material previews.

use super::{DeferredPreview, EditorApp, Intent, PoseEditing, Review, TaskResult};
use crate::animation::pose as animation_pose;
use crate::animation::pose::PoseSession;
use crate::animation::preview::PreviewCommand;
use crate::animation::preview::PreviewController;
use crate::animation::workbench::WorkbenchCommand;
use crate::scene::recovery;
use crate::scene::runtime_sync;
use crate::scene::session::EditorSession;
use crate::scene::workflow;
use crate::ui::UiAction;
use crate::ui::review::ReviewChoice;
use crate::viewport::camera as camera_editor;
use crate::viewport::camera::CameraView;
use myth::resources::Input;
use myth::scene_io::LoadedScene;
use myth::scene_io::Result as IoResult;
use std::time::Instant;

impl EditorApp {
    fn allow_group_member_edit(&mut self, node: &str) -> bool {
        let result = crate::scene::node_policy::PolicyIndex::new(&self.session.document)
            .map_err(|error| error.to_string())
            .and_then(|policy| {
                let group = policy.selection_target(node, self.ui_state.group_scope.as_deref());
                if group != node {
                    return Err(format!("Enter group '{group}' to edit its members."));
                }
                Ok(())
            });
        match result {
            Ok(()) => true,
            Err(error) => {
                self.error = Some(error);
                false
            }
        }
    }

    fn allow_transform_edit(&mut self, node: &str) -> bool {
        if !self.allow_group_member_edit(node) {
            return false;
        }
        let result = crate::scene::node_policy::PolicyIndex::new(&self.session.document)
            .map_err(|error| error.to_string())
            .and_then(|policy| {
                if let Some(owner) = policy.transform_lock_source(node) {
                    return Err(format!(
                        "Editing is locked by '{owner}'. Unlock it in the hierarchy first."
                    ));
                }
                Ok(())
            });
        match result {
            Ok(()) => true,
            Err(error) => {
                self.error = Some(error);
                false
            }
        }
    }

    pub(super) fn stop_viewport_preview(&mut self) {
        if let Some(mut preview) = self.preview.take() {
            preview.scene.shutdown_behaviors(&Input::default());
            self.ui_state.camera_view = CameraView::Editor;
        }
        self.pending_preview.clear();
    }

    pub(super) fn install_scene(
        &mut self,
        session: EditorSession,
        loaded: LoadedScene,
        saved: bool,
    ) {
        self.close_shot_preview();
        self.terrain = super::terrain::TerrainWorkspace::default();
        self.ui_state.terrain.pending = false;
        self.ui_state.terrain.bindings_target = None;
        self.sync_terrain_ui();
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
        self.viewport.invalidate_node_policy();
        if !saved && !session.can_undo() {
            self.ui_state.group_scope = None;
        }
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

    pub(super) fn finish_inspector(&mut self) {
        if self.inspector_edit {
            self.inspector_edit = false;
            if let Err(error) = self.session.commit_edit("Edit properties") {
                self.error = Some(error.to_string());
                let candidate = self.session.clone();
                self.rebuild(candidate);
            }
        }
    }

    pub(super) fn resolve_review(&mut self, choice: ReviewChoice) {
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

    pub(super) fn action(&mut self, action: UiAction, editing: bool) {
        if let UiAction::Sequence(command) = action {
            self.sequence_action(command);
            return;
        }
        if let UiAction::ProjectManager(command) = action {
            self.project_manager_action(command);
            return;
        }
        if let UiAction::Previs(command) = action {
            self.previs_action(command);
            return;
        }
        if let UiAction::Agent(command) = action {
            self.agent_action(command);
            return;
        }
        if self.agent_reviewing() {
            self.inspect_agent_action(action);
            return;
        }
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
            self.ui_state
                .record_event("Viewport preview stopped; authoring state restored.");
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
        if let UiAction::Terrain(command) = action {
            self.terrain_action(command);
            return;
        }
        if let UiAction::Workbench(command) = action {
            if self.preview.is_none() && !self.block_unapplied() {
                self.workbench_action(command);
            }
            return;
        }
        if let UiAction::EditPose { node, transform } = action {
            if !self.allow_transform_edit(&node) {
                return;
            }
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
        if let UiAction::AssetLibrary(command) = action {
            self.asset_library_action(command);
            return;
        }
        if let UiAction::MaterialTexture(command) = action {
            self.handle_material_texture(command);
            return;
        }
        if let UiAction::Character(command) = action {
            self.character_action(command);
            return;
        }
        if let UiAction::InspectBehavior(id) = action {
            if !self.block_unapplied() {
                self.ui_state.inspect_behavior(&id);
            }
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
                | UiAction::ImportGaussian(_)
                | UiAction::ImportGltf
                | UiAction::ImportTexture { .. }
                | UiAction::ImportEnvironment(_)
                | UiAction::ImportLut
                | UiAction::NewShowcase(_)
                | UiAction::AlignCameraToView(_)
                | UiAction::ReplaceDocument { .. }
                | UiAction::SetSelectAsUnit { .. }
                | UiAction::SetNodeLocked { .. }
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
                    | UiAction::EnterGroup(_)
                    | UiAction::ExitGroup
            )
        {
            return;
        }
        match action {
            UiAction::Sequence(_) => unreachable!("handled sequence command"),
            UiAction::Terrain(_) => unreachable!("handled terrain command"),
            UiAction::Previs(_) => unreachable!("handled shot command"),
            UiAction::Agent(_) => unreachable!("handled assistant command"),
            UiAction::Content(_)
            | UiAction::AssetLibrary(_)
            | UiAction::MaterialTexture(_)
            | UiAction::Character(_)
            | UiAction::InspectBehavior(_) => {
                unreachable!("handled content command")
            }
            UiAction::ImportGaussian(_) => {
                self.begin_library_import(
                    crate::assets::library::LibraryKind::Gaussian,
                    None,
                    None,
                );
            }
            UiAction::AddOrbit(camera) => {
                let mut document = self.session.document.clone();
                match myth_scene_io::create_orbit_camera_behavior(&document, &camera, None) {
                    Ok(behavior) => {
                        let id = behavior.id.clone();
                        document.behaviors.push(behavior);
                        self.edit(|session| {
                            session
                                .apply_document("Add Orbit controller", document)
                                .map(|_| ())
                        });
                        self.ui_state.inspect_behavior(&id);
                    }
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            UiAction::Runtime(_) => unreachable!("handled runtime command"),
            UiAction::BehaviorCode(_) => unreachable!("handled source command"),
            UiAction::Workbench(_) | UiAction::EditPose { .. } => {
                unreachable!("handled pose command")
            }
            UiAction::Project(_) | UiAction::ProjectManager(_) => {
                unreachable!("handled project command")
            }
            UiAction::New => self.request(if self.project.is_some() {
                Intent::NewProjectScene
            } else {
                Intent::New
            }),
            UiAction::NewEmpty => self.request(if self.project.is_some() {
                Intent::NewEmptyProjectScene
            } else {
                Intent::NewEmpty
            }),
            UiAction::NewShowcase(preset) => self.request(Intent::Showcase(preset)),
            UiAction::ImportLut => self.import_lut(),
            UiAction::Open => self.request(Intent::Open(None)),
            UiAction::Save => self.save(false),
            UiAction::SaveAs => self.save(true),
            UiAction::ImportGltf => {
                self.begin_library_import(crate::assets::library::LibraryKind::Model, None, None);
            }
            UiAction::ImportTexture {
                hdr,
                environment: _,
            } => self.begin_library_import(
                if hdr {
                    crate::assets::library::LibraryKind::Environment
                } else {
                    crate::assets::library::LibraryKind::Texture
                },
                None,
                None,
            ),
            UiAction::ImportEnvironment(target) => self.begin_library_import(
                crate::assets::library::LibraryKind::Environment,
                None,
                Some(target),
            ),
            UiAction::ChooseEnvironment(target) => {
                if !self.block_unapplied() {
                    self.ui_state.asset_workspace.selected = None;
                    self.ui_state.asset_library.choose_environment(target);
                    self.ui_state.dock = crate::ui::DockTab::Library;
                }
            }
            UiAction::LocateLibraryAsset(id) => self.locate_library_asset(&id),
            UiAction::PreviewMaterial(id) => self.ui_state.material_workbench.open_material(id),
            UiAction::CloseMaterialPreview => self.close_material_preview(),
            UiAction::AlignCameraToView(id) => {
                if !self.allow_transform_edit(&id) {
                    return;
                }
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
                if let (Some(id), Some(scope)) = (&selection, &self.ui_state.group_scope)
                    && crate::scene::node_policy::PolicyIndex::new(&self.session.document)
                        .is_ok_and(|policy| !policy.is_descendant_or_self(id, scope))
                {
                    self.ui_state.group_scope = None;
                }
                self.session.selected = selection;
                self.ui_state.inspect_node();
            }
            UiAction::SetSelectAsUnit { node, enabled } => {
                self.edit(|session| session.set_select_as_unit(&node, enabled).map(|_| ()));
            }
            UiAction::SetNodeLocked { node, locked } => {
                self.edit(|session| session.set_node_locked(&node, locked).map(|_| ()));
            }
            UiAction::EnterGroup(node) => {
                if let Ok(policy) =
                    crate::scene::node_policy::PolicyIndex::new(&self.session.document)
                    && policy.flags(&node).select_as_unit
                {
                    self.ui_state.group_scope = Some(node.clone());
                    self.session.selected = Some(node);
                    self.ui_state.inspect_node();
                }
            }
            UiAction::ExitGroup => {
                if let Some(scope) = self.ui_state.group_scope.take() {
                    self.ui_state.group_scope =
                        crate::scene::node_policy::PolicyIndex::new(&self.session.document)
                            .ok()
                            .and_then(|policy| policy.parent_group(&scope).map(str::to_owned));
                    self.session.selected = Some(scope);
                    self.ui_state.inspect_node();
                }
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
            UiAction::Delete | UiAction::Duplicate => {
                if let Some(node) = self.session.selected.clone()
                    && !self.allow_group_member_edit(&node)
                {
                    return;
                }
                if matches!(action, UiAction::Delete) {
                    self.edit(|session| session.delete_selected().map(|_| ()));
                } else {
                    self.edit(|session| session.duplicate_selected().map(|_| ()));
                }
            }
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

    pub(super) fn workbench_action(&mut self, command: WorkbenchCommand) {
        match command {
            WorkbenchCommand::Inspect(_) => {} // Consumed by the UI selection coordinator.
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
                        self.invalidate_view_history();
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
                self.record_pose(&target, crate::animation::authoring::TrsChannels::TR, true);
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

    pub(super) fn start_pose(&mut self, mut session: PoseSession) {
        if self.project_runtime.active() {
            self.project_runtime.stop(&mut self.ui_state.runtime);
            self.deferred_viewport = Some((
                DeferredPreview::Pose(Box::new(session)),
                self.session.revision(),
            ));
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

    pub(super) fn end_pose(&mut self) {
        if let Some(mut pose) = self.pose.take() {
            self.viewport.cancel(&mut pose.loaded);
        }
        self.ui_state.pose = None;
        self.ui_state.pose_document = None;
    }

    pub(super) fn align_pose_camera(&mut self, target: &str) {
        if !self.allow_transform_edit(target) {
            return;
        }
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

    pub(super) fn record_pose(
        &mut self,
        target: &str,
        channels: crate::animation::authoring::TrsChannels,
        from_view: bool,
    ) {
        if !self.allow_transform_edit(target) {
            return;
        }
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
        let result = crate::animation::authoring::record_transform(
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

    pub(super) fn install_animation_candidate(&mut self, candidate: EditorSession) {
        let resume = pose_after_animation_edit(
            &self.session.document,
            &candidate.document,
            self.pose.as_ref().map(|pose| &pose.session),
        );
        let author_update = crate::animation::runtime_sync::prepare(
            &self.session.document,
            &candidate.document,
            &self.loaded,
        );
        let pose_update = self
            .pose
            .as_ref()
            .map(|pose| {
                crate::animation::runtime_sync::prepare(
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
            self.invalidate_view_history();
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

    pub(super) fn start_preview(&mut self, initial_command: Option<PreviewCommand>) {
        if self.project_runtime.active() {
            self.project_runtime.stop(&mut self.ui_state.runtime);
            self.deferred_viewport = Some((
                DeferredPreview::Scene(initial_command),
                self.session.revision(),
            ));
            return;
        }
        self.end_pose();
        self.close_material_preview();
        let document = self.session.document.clone();
        let base = self.session.asset_base.clone();
        self.spawn(async move { prepare_preview(&document, &base, initial_command).await });
    }

    pub(super) fn close_material_preview(&mut self) {
        self.material_preview = None;
        self.material_preview_dirty = false;
        self.ui_state.material_preview = None;
    }

    pub(super) fn start_material_preview(&mut self, id: String) {
        self.end_pose();
        let document = self.session.document.clone();
        let base = self.session.asset_base.clone();
        self.spawn(async move {
            let loaded =
                crate::assets::materials::library::instantiate_preview(&document, &id, &base)
                    .await?;
            Ok(TaskResult::MaterialPreview {
                id,
                loaded: Box::new(loaded),
            })
        });
    }

    pub(super) fn edit(&mut self, edit: impl FnOnce(&mut EditorSession) -> IoResult<()>) {
        let mut candidate = self.session.clone();
        match edit(&mut candidate) {
            Ok(()) => {
                self.install_candidate(candidate);
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    pub(super) fn install_candidate(&mut self, candidate: EditorSession) {
        if only_editor_metadata_changed(&self.session.document, &candidate.document) {
            self.loaded
                .bindings
                .editor_metadata
                .clone_from(&candidate.document.editor_metadata);
            if let Some(pose) = &mut self.pose {
                pose.loaded
                    .bindings
                    .editor_metadata
                    .clone_from(&candidate.document.editor_metadata);
            }
            if let Some(document) = &mut self.ui_state.pose_document {
                std::sync::Arc::make_mut(document)
                    .editor_metadata
                    .clone_from(&candidate.document.editor_metadata);
            }
            self.session = candidate;
            self.ui_state.reconcile(&self.session.document);
            self.close_shot_preview();
            return;
        }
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
                self.invalidate_view_history();
                self.ui_state.reconcile(&self.session.document);
                self.project_needs_refresh = true;
                self.ui_state
                    .record_event("Animation edit applied without reloading scene assets.");
            }
            AuthoringRuntimeInstall::Properties => {
                self.session = candidate;
                self.invalidate_view_history();
            }
            AuthoringRuntimeInstall::Rebuild => self.rebuild(candidate),
        }
    }

    pub(super) fn rebuild(&mut self, mut candidate: EditorSession) {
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
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum AuthoringRuntimeInstall {
    Animation,
    Properties,
    Rebuild,
}

/// Dispatch ordinary authoring edits, including Undo after pose mode has ended.
/// This branch only updates the existing authoring runtime: restoring an action
/// must not implicitly reopen pose mode or reload the scene's source resources.
pub(super) fn install_authoring_runtime(
    before: &myth_scene_io::SceneDocument,
    after: &myth_scene_io::SceneDocument,
    loaded: &mut LoadedScene,
) -> AuthoringRuntimeInstall {
    if only_editor_metadata_changed(before, after) {
        loaded
            .bindings
            .editor_metadata
            .clone_from(&after.editor_metadata);
        return AuthoringRuntimeInstall::Properties;
    }
    if before.animation != after.animation
        && let Ok(update) = crate::animation::runtime_sync::prepare(before, after, loaded)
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

fn only_editor_metadata_changed(
    before: &myth_scene_io::SceneDocument,
    after: &myth_scene_io::SceneDocument,
) -> bool {
    let keys = [
        crate::previs::document::METADATA_KEY,
        crate::scene::node_policy::METADATA_KEY,
    ];
    before.editor_metadata != after.editor_metadata
        && before.format == after.format
        && before.version == after.version
        && before.nodes == after.nodes
        && before.roots == after.roots
        && before.assets == after.assets
        && before.active_camera == after.active_camera
        && before.settings == after.settings
        && before.animation == after.animation
        && before.behaviors == after.behaviors
        && before.world_markers == after.world_markers
        && before
            .editor_metadata
            .iter()
            .filter(|(key, _)| !keys.contains(&key.as_str()))
            .eq(after
                .editor_metadata
                .iter()
                .filter(|(key, _)| !keys.contains(&key.as_str())))
}

pub(super) fn pose_after_animation_edit(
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
pub(super) async fn prepare_preview(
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
