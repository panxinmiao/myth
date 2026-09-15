//! Scene and project file operations, asset imports and unsaved-change prompts.

use super::{EditorApp, Intent, TaskResult, UnsavedChoice, project_error};
use crate::project::config as project_config;
use crate::project::workspace as project_workspace;
use crate::scene::recovery;
use crate::scene::session::EditorSession;
use crate::scene::workflow;
use crate::ui;
use egui::Key;
use myth_project::ProjectSession;
use myth_project::SceneId;
use std::path::PathBuf;

impl EditorApp {
    pub(super) fn request(&mut self, intent: Intent) {
        if self.agent_reviewing() {
            if matches!(intent, Intent::Exit) {
                self.agent_action(crate::agent::panel::AgentCommand::Discard);
            } else {
                self.error =
                    Some("Restore the animation view and apply or discard any assistant proposal before changing scenes.".into());
                return;
            }
        }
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

    pub(super) fn perform(&mut self, intent: Intent) {
        self.end_pose();
        if matches!(
            &intent,
            Intent::New
                | Intent::NewEmpty
                | Intent::Showcase(_)
                | Intent::Open(_)
                | Intent::Restore(_)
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
                    let Some(folder) = rfd::AsyncFileDialog::new()
                        .set_title(template.map_or_else(
                            || "Create Myth project — choose or create an empty folder".into(),
                            |template| {
                                format!(
                                    "Create {} demo project — choose or create an empty folder",
                                    template.label()
                                )
                            },
                        ))
                        .set_directory(root)
                        .pick_folder()
                        .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    flush.await?;
                    let path = folder.path().to_path_buf();
                    let install = if let Some(template) = template {
                        Box::pin(project_workspace::create_showcase_project(
                            path,
                            crate::demo_support::scenes::bundled_asset_root(),
                            template,
                            renderer,
                        ))
                        .await?
                    } else {
                        let name = project_display_name(&path);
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
                        let Some(folder) = rfd::AsyncFileDialog::new()
                            .set_title("Open Myth project folder")
                            .pick_folder()
                            .await
                        else {
                            return Ok(TaskResult::Cancelled);
                        };
                        folder.path().to_path_buf()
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
                    let install = if empty {
                        project_workspace::create_empty_scene(project, name, path).await?
                    } else {
                        project_workspace::create_scene(project, name, path).await?
                    };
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
                    let document = crate::demo_support::scenes::build(
                        &crate::demo_support::scenes::bundled_asset_root(),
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
                    let session = if empty {
                        EditorSession::from_document(
                            myth_scene_io::SceneDocument::new(),
                            base,
                            None,
                        )?
                    } else {
                        EditorSession::new(base)?
                    };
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

    pub(super) fn resolve_unsaved(&mut self, choice: UnsavedChoice) {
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

    pub(super) fn save(&mut self, save_as: bool) {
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
                    "Choose a .mythscene file, rather than a project folder or manifest.",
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

    pub(super) fn content_action(&mut self, command: crate::assets::browser::Command) {
        use crate::assets::browser::Command;
        match command {
            Command::Project(command) => self.project_action(command),
            Command::ImportModel => self.import(None),
            Command::ImportGaussian => self.import_gaussian(
                None,
                crate::assets::gaussian::import::GaussianImportFormat::Auto,
            ),
            Command::SelectNode(node) => {
                self.session.selected = Some(node);
                self.ui_state.inspect_node();
            }
            Command::Inspect(id) => {
                if self.block_unapplied() {
                    return;
                }
                if let Some(node) = self
                    .session
                    .document
                    .nodes
                    .iter()
                    .find(|node| node.gaussian.as_ref().is_some_and(|g| g.asset == id))
                {
                    self.session.selected = Some(node.id.clone());
                    self.ui_state.inspect_node();
                } else {
                    self.ui_state.selected_asset = Some(id);
                    self.ui_state.inspector = ui::InspectorTab::Material;
                }
            }
            Command::MoveToFolder { key, folder } => {
                if self.preview.is_some() || self.block_unapplied() {
                    return;
                }
                match crate::assets::browser::move_to_folder(&self.session.document, &key, &folder)
                {
                    Ok(document) => self.edit(|session| {
                        session
                            .apply_document("Move asset to collection", document)
                            .map(|_| ())
                    }),
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            Command::PlaceModel(_) | Command::PlaceGaussian(_) => {
                if self.preview.is_some() || self.block_unapplied() {
                    return;
                }
                self.finish_inspector();
                self.viewport.cancel(&mut self.loaded);
                let session = self.session.clone();
                self.spawn(async move {
                    let (session, loaded) = match command {
                        Command::PlaceModel(key) => {
                            crate::assets::browser::place_model(session, &key).await?
                        }
                        Command::PlaceGaussian(id) => {
                            crate::assets::gaussian::import::instantiate_asset(session, &id).await?
                        }
                        _ => unreachable!(),
                    };
                    Ok(TaskResult::Install {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        saved: false,
                    })
                });
            }
        }
    }

    pub(super) fn import_gaussian(
        &mut self,
        path: Option<PathBuf>,
        format: crate::assets::gaussian::import::GaussianImportFormat,
    ) {
        if self.block_unapplied()
            || self.task.is_some()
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
                let dialog = rfd::AsyncFileDialog::new().set_title("Import 3D Gaussian asset");
                let dialog = if format
                    == crate::assets::gaussian::import::GaussianImportFormat::MemoryGroveSurfels
                {
                    dialog.add_filter("Memory Grove surfels", &["surfels", "bin"])
                } else {
                    dialog.add_filter("3D Gaussian", &["ply", "mgs", "myth-gaussian", "surfels"])
                };
                let Some(file) = dialog.pick_file().await else {
                    return Ok(TaskResult::Cancelled);
                };
                file.path().to_path_buf()
            };
            let (session, loaded) =
                crate::assets::gaussian::import::import(session, path, format).await?;
            Ok(TaskResult::Install {
                session: Box::new(session),
                loaded: Box::new(loaded),
                saved: false,
            })
        });
    }

    pub(super) fn import(&mut self, path: Option<PathBuf>) {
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

    pub(super) fn import_texture(&mut self, hdr: bool, environment: bool) {
        self.import_texture_target(
            hdr,
            environment.then_some(crate::ui::render_settings::EnvironmentImportTarget::Both),
        );
    }

    pub(super) fn import_lut(&mut self) {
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

    pub(super) fn import_texture_target(
        &mut self,
        hdr: bool,
        environment: Option<crate::ui::render_settings::EnvironmentImportTarget>,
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

    pub(super) fn block_unapplied(&mut self) -> bool {
        if self.agent_reviewing() {
            self.error =
                Some("Restore the animation view and apply or discard any assistant proposal before editing the scene.".into());
            return true;
        }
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

    pub(super) fn frame_selected(&mut self) {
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

pub(super) fn open_intent(path: PathBuf) -> Intent {
    if is_project_path(&path) {
        Intent::OpenProject(Some(path))
    } else {
        Intent::Open(Some(path))
    }
}

pub(super) fn is_project_path(path: &std::path::Path) -> bool {
    path.is_dir()
        || path.file_name().is_some_and(|name| {
            name.to_string_lossy()
                .to_ascii_lowercase()
                .ends_with(".myth-project.json")
        })
}

pub(super) fn project_display_name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(
        || "Myth project".into(),
        |name| name.to_string_lossy().into_owned(),
    )
}

pub(super) fn catalog_scene_for_path(
    project: &ProjectSession,
    path: &std::path::Path,
) -> Option<SceneId> {
    project_workspace::find_scene(project, path)
}

pub(super) fn scene_display_name(path: &std::path::Path) -> String {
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

pub(super) async fn project_scene_destination(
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

pub(super) fn unsaved_dialog(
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
