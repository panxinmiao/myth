//! Background scans, recovery, preferences and asynchronous task completion.

use super::files::catalog_scene_for_path;
use super::{EditorApp, ProjectScan, Review, TaskResult};
use crate::assets::reimport;
use crate::project::assets as project_assets;
use crate::project::assets::ScanLimits;
use crate::project::config as project_config;
use crate::project::config::ProjectConfig;
use crate::project::panel::ProjectView;
use crate::project::source_watch;
use crate::project::workspace::WorkspaceInstall;
use crate::scene::recovery;
use crate::ui;
use crate::viewport::camera::CameraView;
use myth::scene_io::Result as IoResult;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;
use tokio::task::JoinHandle;

impl EditorApp {
    /// Finish the previous workspace write before changing its root. Failures
    /// leave the current editing session installed and remain actionable.
    pub(super) fn flush_preferences(
        &mut self,
    ) -> impl Future<Output = IoResult<()>> + Send + 'static {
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

    pub(super) fn current_settings(&self) -> ProjectConfig {
        let mut recent_scenes = self.saved_settings.recent_scenes.clone();
        if let (Some(project), Some(scene)) = (&self.project, self.active_project_scene) {
            recent_scenes.insert(project.document().project_id, scene);
        }
        ProjectConfig {
            // Retain legacy data for compatibility; new model connections are
            // user preferences, independent of the project being edited.
            agent: self.saved_settings.agent.clone(),
            auto_recovery: self.ui_state.project.auto_recovery,
            recovery_keep: self.ui_state.project.recovery_keep,
            editor_camera: self.ui_state.editor_camera.clone(),
            viewport: self.ui_state.viewport_preferences.clone(),
            asset_favorites: if self.project.is_some() {
                self.ui_state.asset_workspace.favorites.clone()
            } else {
                self.saved_settings.asset_favorites.clone()
            },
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

    pub(super) fn invalidate_project_dependencies(&mut self) {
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

    pub(super) fn reset_source_watch(&mut self) {
        if let Some(task) = self.watch_task.take() {
            task.abort();
        }
        self.source_metadata = None;
        self.ui_state.project.source_changes = Arc::new(Vec::new());
        self.last_watch_check = Instant::now();
    }

    pub(super) fn background_work(&mut self) {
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

    pub(super) fn create_recovery(&mut self, explicit: bool) {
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

    pub(super) fn spawn(
        &mut self,
        future: impl Future<Output = IoResult<TaskResult>> + Send + 'static,
    ) {
        if self.task.is_none() {
            self.error = None;
            self.task = Some(tokio::spawn(future));
        }
    }

    pub(super) fn poll_task(&mut self) {
        if !self.task.as_ref().is_some_and(JoinHandle::is_finished) {
            return;
        }
        let result = pollster::block_on(self.task.take().expect("finished task"));
        let was_applying_proposal = std::mem::take(&mut self.ui_state.agent.applying_proposal);
        match result {
            Ok(Ok(TaskResult::TerrainLoaded(edits))) => {
                self.ui_state.terrain.bindings_target = None;
                self.terrain = super::terrain::TerrainWorkspace {
                    edits: Some(*edits),
                    base_revision: self.session.revision(),
                    ..Default::default()
                };
                self.ui_state.terrain.pending = true;
                self.ui_state.terrain.status =
                    "Terrain source loaded. Brush edits remain separate until preview and apply."
                        .into();
                self.sync_terrain_ui();
            }
            Ok(Ok(TaskResult::TerrainPrepared(prepared))) => self.accept_terrain_preview(*prepared),
            Ok(Ok(TaskResult::LibraryReferences {
                root,
                id,
                revision,
                report,
                confirm_trash,
            })) => {
                if self.ui_state.asset_library.root.as_ref() == Some(&root) {
                    self.ui_state.asset_library.notice = Some(report.summary());
                    self.ui_state.asset_library.trash_confirmation = if confirm_trash
                        && report.is_clear()
                        && self
                            .ui_state
                            .asset_library
                            .selected_entry()
                            .is_some_and(|entry| entry.id == id && entry.revision == revision)
                    {
                        Some((id.clone(), revision.clone()))
                    } else {
                        None
                    };
                    self.ui_state.asset_library.references =
                        Some(crate::assets::library::panel::AssetReferenceView {
                            id,
                            revision,
                            report: Arc::new(report),
                        });
                }
            }
            Ok(Ok(TaskResult::LibraryTrash { root, records })) => {
                if self.ui_state.asset_library.root.as_ref() == Some(&root) {
                    self.ui_state.asset_library.trash = Arc::new(records);
                    self.ui_state.asset_library.trash_open = true;
                }
            }
            Ok(Ok(TaskResult::Library {
                root,
                catalog,
                notice,
            })) => {
                self.accept_library_catalog(&root, *catalog);
                self.ui_state.asset_library.references = None;
                self.ui_state.asset_library.trash_confirmation = None;
                self.ui_state.asset_library.error = None;
                self.ui_state.asset_library.notice = Some(notice.clone());
                self.ui_state.record_event(notice);
                self.project_needs_refresh = true;
                self.asset_preview.invalidate(&mut self.ui_pass);
            }
            Ok(Ok(TaskResult::LibraryImported {
                root,
                catalog,
                source,
                id,
                notice,
            })) => {
                self.accept_library_catalog(&root, *catalog);
                self.ui_state.asset_library.select_source(source);
                self.update_library_source();
                self.ui_state.asset_library.reveal_entry(&id);
                if let Some(entry) = self
                    .ui_state
                    .asset_library
                    .catalog
                    .as_ref()
                    .and_then(|catalog| catalog.entries.get(&id))
                {
                    self.ui_state.asset_workspace.selected = Some(
                        self.ui_state
                            .asset_library
                            .asset_selection(&entry.id, &entry.revision),
                    );
                }
                self.ui_state.dock = crate::ui::DockTab::Library;
                self.ui_state.inspector = crate::ui::InspectorTab::Asset;
                self.ui_state.asset_library.notice = Some(notice.clone());
                self.ui_state.record_event(notice);
                self.project_needs_refresh = true;
                self.asset_preview.invalidate(&mut self.ui_pass);
            }
            Ok(Ok(TaskResult::LocalLibraries(locals))) => {
                self.ui_state.asset_library.locals = locals;
                if let crate::assets::library::local::LibrarySource::Local(id) =
                    &self.ui_state.asset_library.source
                    && self.ui_state.asset_library.locals.get(id).is_none()
                {
                    self.ui_state
                        .asset_library
                        .select_source(crate::assets::library::local::LibrarySource::Project);
                }
                self.update_library_source();
                self.refresh_asset_library();
            }
            Ok(Ok(TaskResult::AgentLibraryApply {
                session,
                loaded,
                label,
                proposal_id,
            })) => {
                self.complete_library_proposal(*session, *loaded, &label, &proposal_id);
                self.refresh_asset_library();
            }
            Ok(Ok(TaskResult::LibraryUse {
                session,
                loaded,
                asset,
            })) => {
                self.install_scene(*session, *loaded, false);
                if matches!(
                    asset.kind,
                    crate::assets::library::LibraryKind::Material
                        | crate::assets::library::LibraryKind::Texture
                        | crate::assets::library::LibraryKind::Environment
                ) {
                    self.ui_state.selected_asset = Some(asset.id);
                    self.ui_state.inspector = crate::ui::InspectorTab::Material;
                    self.ui_state.dock = crate::ui::DockTab::Assets;
                }
                if asset.kind == crate::assets::library::LibraryKind::Environment {
                    self.ui_state.inspector = crate::ui::InspectorTab::Environment;
                }
                self.refresh_asset_library();
                self.ui_state.asset_library.notice = Some("Added to the scene. Undo removes this use; the shared library entry is retained.".into());
            }
            Ok(Ok(TaskResult::Workspace { install, saved })) => {
                if !saved {
                    self.close_material_preview();
                    self.ui_state.project_manager.installed();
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
                    self.ui_state.asset_workspace.favorites = config.config.asset_favorites.clone();
                    self.saved_settings = config.config;
                    if let Some(warning) = config.warning {
                        self.error = Some(warning);
                    }
                }
                self.remember_project_selection(Some(project.path()));
                self.ui_state.renderer.anisotropy_clamp =
                    project.document().renderer.anisotropy_clamp;
                self.project = Some(project);
                self.active_project_scene = active_scene;
                self.ui_state.dock = ui::DockTab::Assets;
                self.ui_state.asset_workspace.page = crate::assets::workspace::ProjectPage::Scenes;
                self.install_scene(session, loaded, saved);
            }
            Ok(Ok(TaskResult::ProjectSaved { project, removed })) => {
                self.remember_project_selection(Some(project.path()));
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
                self.remember_project_selection(None);
                self.ui_state.project_manager.open = true;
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
                self.ui_state.asset_workspace.favorites = config.asset_favorites.clone();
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
            Ok(Ok(TaskResult::ProjectParent(path))) => {
                if let Some(draft) = &mut self.ui_state.project_manager.draft {
                    draft.parent = path.display().to_string();
                }
            }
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
                if !saved {
                    self.ui_state.project_manager.installed();
                }
                self.install_scene(*session, *loaded, saved);
            }
            Ok(Ok(TaskResult::Preview { loaded, controller })) => {
                if !loaded.behavior_diagnostics.is_empty() {
                    let missing = loaded
                        .behavior_diagnostics
                        .iter()
                        .map(|diagnostic| diagnostic.type_id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    self.error = Some(format!(
                        "Viewport preview skips unavailable project behaviors: {missing}. Use Play project for complete behavior execution."
                    ));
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
                if was_applying_proposal {
                    self.ui_state.agent.status = "Application failed; the authoring scene and proposal were retained. See the error and try again.".into();
                }
            }
            Err(error) => {
                self.error = Some(format!("Editor task failed: {error}"));
                self.after_save = None;
                if was_applying_proposal {
                    self.ui_state.agent.status =
                        "Application stopped; the authoring scene and proposal were retained."
                            .into();
                }
            }
        }
    }
}
