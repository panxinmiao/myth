//! Project catalog, behavior source and standalone preview commands.

use super::files::{open_intent, project_scene_destination, scene_display_name};
use super::{DeferredPreview, EditorApp, Intent, TaskResult, project_error};
use crate::project::assets::ProjectAssetKind;
use crate::project::catalog::CatalogCommand;
use crate::project::config as project_config;
use crate::project::panel::ProjectCommand;
use crate::project::panel::ProjectView;
use crate::project::workspace as project_workspace;
use crate::scene::recovery;
use crate::scene::workflow;
use crate::ui;

impl EditorApp {
    pub(super) fn project_manager_action(
        &mut self,
        command: crate::project::manager::ManagerCommand,
    ) {
        use crate::project::manager::ManagerCommand;
        match command {
            ManagerCommand::Show => {
                let workspace = project_config::load_workspace(&self.startup_dir);
                self.ui_state.project_manager.recent = workspace.config.recent_projects;
                self.ui_state.project_manager.notice = workspace.warning;
                self.ui_state.project_manager.open = true;
            }
            ManagerCommand::New(template) => {
                if self.task.is_some() || self.modal.is_some() {
                    return;
                }
                let parent = self
                    .project
                    .as_ref()
                    .and_then(|project| project.root().parent())
                    .unwrap_or(&self.startup_dir)
                    .to_path_buf();
                self.ui_state
                    .project_manager
                    .begin_creation(&parent, template);
            }
            ManagerCommand::Open => self.request(Intent::OpenProject(None)),
            ManagerCommand::OpenRecent(path) => self.request(Intent::OpenProject(Some(path))),
            ManagerCommand::RemoveRecent(path) => {
                match project_config::forget_recent_project(&self.startup_dir, &path) {
                    Ok(recent) => {
                        self.ui_state.project_manager.recent = recent;
                        self.ui_state.project_manager.notice =
                            Some("Removed from recent projects. Files on disk were kept.".into());
                    }
                    Err(error) => self.ui_state.project_manager.notice = Some(error.to_string()),
                }
            }
            ManagerCommand::ChooseParent => {
                if self.task.is_some() || self.modal.is_some() {
                    return;
                }
                let Some(draft) = &self.ui_state.project_manager.draft else {
                    return;
                };
                let parent = draft.parent.clone();
                self.spawn(async move {
                    Ok(
                        match rfd::AsyncFileDialog::new()
                            .set_title("Choose parent folder for the new project")
                            .set_directory(parent)
                            .pick_folder()
                            .await
                        {
                            Some(folder) => TaskResult::ProjectParent(folder.path().to_path_buf()),
                            None => TaskResult::Cancelled,
                        },
                    )
                });
            }
            ManagerCommand::Create(request) => {
                if let Err(error) = request.destination() {
                    self.ui_state.project_manager.notice = Some(error);
                    return;
                }
                self.ui_state.project_manager.notice = None;
                self.request(Intent::CreateProject(request));
            }
            ManagerCommand::CancelCreation => self.ui_state.project_manager.cancel_creation(),
            ManagerCommand::ContinueEditing => self.ui_state.project_manager.installed(),
        }
    }

    pub(super) fn poll_project_runtime(&mut self) {
        let identity = self.project.as_ref().map(|project| {
            (
                project.path().to_path_buf(),
                project.document().rust.clone(),
            )
        });
        if identity != self.runtime_project {
            if identity.as_ref().map(|(path, _)| path)
                != self.runtime_project.as_ref().map(|(path, _)| path)
            {
                self.ui_state.behavior_code =
                    crate::behavior::code_editor::BehaviorCodeUiState::default();
            }
            self.project_runtime = crate::project::runtime::ProjectRuntime::default();
            self.deferred_viewport = None;
            self.ui_state.runtime.running = false;
            self.ui_state.runtime.building = false;
            self.ui_state.runtime.paused = false;
            self.ui_state.runtime.set_configuration(
                identity
                    .as_ref()
                    .and_then(|(_, settings)| settings.as_ref()),
            );
            self.ui_state.reset_behavior_catalog();
            self.runtime_project = identity;
        }
        if let Some(catalog) = self.project_runtime.poll(&mut self.ui_state.runtime)
            && let Err(error) = self.ui_state.set_behavior_catalog(catalog)
        {
            self.error = Some(error.to_string());
        }
        if !self.project_runtime.active()
            && self.task.is_none()
            && let Some((command, revision)) = self.deferred_viewport.take()
        {
            if revision == self.session.revision()
                && self.modal.is_none()
                && self.review.is_none()
                && !self.agent_reviewing()
                && self.ui_state.pending_panels().is_empty()
            {
                match command {
                    DeferredPreview::Scene(command) => self.start_preview(command),
                    DeferredPreview::Pose(session) => self.start_pose(*session),
                }
            } else {
                self.ui_state.record_event("Queued viewport preview cancelled because the authoring scene or pending edits changed.");
            }
        }
    }

    pub(super) fn runtime_action(&mut self, command: crate::project::runtime::RuntimeCommand) {
        use crate::project::runtime::RuntimeCommand;
        use myth_preview::HostCommand;
        match command {
            RuntimeCommand::Configure => {
                self.ui_state.runtime.settings_open = true;
                return;
            }
            RuntimeCommand::NewBehavior => {
                self.behavior_code_action(crate::behavior::code_editor::BehaviorCodeCommand::New);
                return;
            }
            RuntimeCommand::ViewProjectCode => {
                self.behavior_code_action(
                    crate::behavior::code_editor::BehaviorCodeCommand::ProjectCode,
                );
                return;
            }
            RuntimeCommand::Stop => {
                self.deferred_viewport = None;
                self.project_runtime.stop(&mut self.ui_state.runtime);
                return;
            }
            RuntimeCommand::Pause | RuntimeCommand::Resume | RuntimeCommand::Step => {
                let command = match command {
                    RuntimeCommand::Pause => HostCommand::Pause,
                    RuntimeCommand::Resume => HostCommand::Resume,
                    _ => HostCommand::Step,
                };
                if let Err(error) = self.project_runtime.control(command) {
                    self.error = Some(error);
                }
                return;
            }
            _ => (),
        }
        if self.task.is_some()
            || self.review.is_some()
            || self.modal.is_some()
            || self.agent_reviewing()
            || self.viewport.is_dragging()
            || self.block_unapplied()
        {
            return;
        }
        self.finish_inspector();
        let Some(project) = self.project.as_ref() else {
            self.error = Some("Create or open a project before configuring a Rust host.".into());
            return;
        };
        match command {
            RuntimeCommand::Initialize | RuntimeCommand::ApplyConfiguration => {
                if self.project_runtime.active() {
                    self.error = Some(
                        "Stop the project build / preview before changing its configuration."
                            .into(),
                    );
                    return;
                }
                let result = if matches!(command, RuntimeCommand::Initialize) {
                    crate::project::runtime::initialize(
                        project,
                        std::path::Path::new(&self.ui_state.runtime.sdk_root),
                    )
                } else {
                    self.ui_state.runtime.configuration()
                };
                match result {
                    Ok(settings) => {
                        self.edit_project(|document| document.rust = Some(settings));
                        self.poll_project_runtime();
                        self.ui_state.runtime.status =
                            "Rust host configured. Build to discover project behaviors.".into();
                        self.ui_state.record_event("Rust project configured; save the project to retain this configuration.");
                    }
                    Err(error) => self.error = Some(error),
                }
            }
            RuntimeCommand::Build | RuntimeCommand::Play => {
                let project = project.clone();
                if self.project_runtime.active() {
                    self.error = Some(
                        "Stop the current project build / preview before starting another.".into(),
                    );
                    return;
                }
                let snapshot = if matches!(command, RuntimeCommand::Play) {
                    self.stop_viewport_preview();
                    self.end_pose();
                    self.close_material_preview();
                    let (scale, rotation, translation) = self
                        .viewport
                        .editor_world_transform()
                        .to_scale_rotation_translation();
                    let fallback = myth_scene_io::TransformDocument {
                        translation: translation.to_array(),
                        rotation: rotation.to_array(),
                        scale: scale.to_array(),
                    };
                    let request = myth_preview::PreviewRequest {
                        protocol_version: myth_preview::PROTOCOL_VERSION,
                        scene: project.root().join("pending.mythscene"),
                        asset_base: self.session.asset_base.clone(),
                        title: format!("Myth Project — {}", project.document().name),
                        renderer: myth_project::ProjectRendererSettings {
                            anisotropy_clamp: self.ui_state.renderer.anisotropy_clamp,
                        },
                        fallback_camera: Some((
                            self.ui_state.editor_camera.effective(None),
                            fallback,
                        )),
                    };
                    Some((self.session.document.clone(), request))
                } else {
                    None
                };
                if let Err(error) =
                    self.project_runtime
                        .build(&project, snapshot, &mut self.ui_state.runtime)
                {
                    self.error = Some(error);
                }
            }
            _ => (),
        }
    }

    pub(super) fn behavior_code_action(
        &mut self,
        command: crate::behavior::code_editor::BehaviorCodeCommand,
    ) {
        use crate::behavior::code_editor::BehaviorCodeCommand;
        match command {
            BehaviorCodeCommand::New => {
                self.ui_state.behavior_code.creator_open = true;
                self.ui_state.behavior_code.error = None;
                return;
            }
            BehaviorCodeCommand::Build => {
                self.runtime_action(crate::project::runtime::RuntimeCommand::Build);
                return;
            }
            BehaviorCodeCommand::Configure => {
                self.runtime_action(crate::project::runtime::RuntimeCommand::Configure);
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

    pub(super) fn run_behavior_code_command(
        &mut self,
        command: crate::behavior::code_editor::BehaviorCodeCommand,
    ) -> Result<(), String> {
        use crate::behavior::code_editor as behavior_code_editor;
        use crate::behavior::code_editor::BehaviorCodeCommand;
        let mut project = self
            .project
            .clone()
            .ok_or("Create or open a project before working with Rust sources")?;
        match command {
            BehaviorCodeCommand::Create => {
                if self.task.is_some()
                    || self.modal.is_some()
                    || self.review.is_some()
                    || self.project_runtime.active()
                    || self.preview.is_some()
                {
                    return Err(
                        "Stop the active preview or build before creating source files".into(),
                    );
                }
                let spec = self.ui_state.behavior_code.spec.clone();
                spec.validate()?;
                if project.document().rust.is_none() {
                    let settings = crate::project::runtime::initialize(
                        &project,
                        std::path::Path::new(&self.ui_state.runtime.sdk_root),
                    )?;
                    self.edit_project(|document| document.rust = Some(settings));
                    self.poll_project_runtime();
                    project = self.project.clone().expect("configured project");
                    self.ui_state.record_event(
                        "Rust host initialized; save the project to retain its configuration.",
                    );
                }
                let created = crate::behavior::sources::create(
                    &project,
                    &spec,
                    self.ui_state.behavior_catalog(),
                )?;
                let mut source =
                    behavior_code_editor::read_source(&project, &created.path, spec.display_name)?;
                source.note = Some(created.integration.unwrap_or_else(||
                    "Source created and registered. Build / refresh behaviors, then use Add behavior instance in SceneLogic. Save the project if its Rust host was just initialized.".into()));
                self.ui_state.behavior_code.source = Some(source);
                self.ui_state.behavior_code.creator_open = false;
                self.ui_state.behavior_code.viewer_open = true;
                self.ui_state.runtime.status =
                    format!("Created {}. Build to discover the new type.", spec.type_id);
                self.ui_state.record_event(format!(
                    "Created Rust behavior source: {}",
                    created.path.display()
                ));
            }
            BehaviorCodeCommand::ViewType(type_id) => {
                self.ui_state.behavior_code.viewer_open = true;
                self.ui_state.behavior_code.source = None;
                let path = crate::behavior::sources::source_for(
                    &project,
                    &type_id,
                    self.ui_state.behavior_catalog(),
                )?;
                self.ui_state.behavior_code.source =
                    Some(behavior_code_editor::view_source(&project, &path, type_id)?);
            }
            BehaviorCodeCommand::ProjectCode => {
                self.ui_state.behavior_code.viewer_open = true;
                self.ui_state.behavior_code.source = None;
                let directory = crate::behavior::sources::project_code(&project)?;
                let path = [
                    directory.join("src/behaviors.rs"),
                    directory.join("src/main.rs"),
                    directory.join("Cargo.toml"),
                ]
                .into_iter()
                .find(|path| path.is_file())
                .ok_or("Project registration source is missing")?;
                self.ui_state.behavior_code.source = Some(behavior_code_editor::view_source(
                    &project,
                    &path,
                    "Project registration code".into(),
                )?);
            }
            BehaviorCodeCommand::Reload => {
                let current = self
                    .ui_state
                    .behavior_code
                    .source
                    .as_ref()
                    .ok_or("No source file is open")?;
                let mut source = behavior_code_editor::view_source(
                    &project,
                    &current.path,
                    current.title.clone(),
                )?;
                source.note.clone_from(&current.note);
                self.ui_state.behavior_code.source = Some(source);
            }
            BehaviorCodeCommand::OpenExternally => {
                let current = self
                    .ui_state
                    .behavior_code
                    .source
                    .as_ref()
                    .ok_or("No source file is open")?;
                behavior_code_editor::open_externally(&project, &current.path)?;
                self.ui_state
                    .record_event("Requested source opening through the system file association.");
            }
            BehaviorCodeCommand::New
            | BehaviorCodeCommand::Build
            | BehaviorCodeCommand::Configure => unreachable!("handled source command"),
        }
        Ok(())
    }

    pub(super) fn catalog_action(&mut self, command: CatalogCommand) {
        if self.preview.is_some() || self.task.is_some() || self.block_unapplied() {
            return;
        }
        self.finish_inspector();
        match command {
            CatalogCommand::NewProject => self.request(Intent::NewProject(None)),
            CatalogCommand::CreateShowcase(template) => {
                self.request(Intent::NewProject(Some(template)));
            }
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
                    let install = Box::pin(project_workspace::duplicate_scene(
                        project, session, name, path,
                    ))
                    .await?;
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

    pub(super) fn edit_project(&mut self, edit: impl FnOnce(&mut myth_project::ProjectDocument)) {
        let Some(mut project) = self.project.clone() else {
            return;
        };
        edit(project.document_mut());
        match project.document().validate() {
            Ok(()) => self.project = Some(project),
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    pub(super) fn save_project(&mut self) {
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

    pub(super) fn remember_project_selection(&mut self, manifest: Option<&std::path::Path>) {
        if let Err(error) = project_config::remember_project_selection(
            &self.startup_dir,
            manifest,
            &self.ui_state.project.root,
        ) {
            self.error = Some(format!("Workspace selection was not saved: {error}"));
        }
        self.ui_state.project_manager.recent = project_config::load_workspace(&self.startup_dir)
            .config
            .recent_projects;
    }

    pub(super) fn project_action(&mut self, command: ProjectCommand) {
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
                        .set_title("Choose asset folder for standalone scenes")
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
            ProjectCommand::OpenScene(path) => self.request(open_intent(path)),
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
                kind: ProjectAssetKind::TerrainSource | ProjectAssetKind::Terrain,
            } => self.import_terrain_source(path),
            ProjectCommand::Import {
                path,
                kind: ProjectAssetKind::Model,
            } => self.begin_library_import(
                crate::assets::library::LibraryKind::Model,
                Some(path),
                None,
            ),
            ProjectCommand::Import {
                path,
                kind: ProjectAssetKind::Gaussian,
            } => self.begin_library_import(
                crate::assets::library::LibraryKind::Gaussian,
                Some(path),
                None,
            ),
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
                let kind = super::asset_library::import_kind(&path)
                    .unwrap_or(crate::assets::library::LibraryKind::Texture);
                self.begin_library_import(kind, Some(path), None);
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
}
