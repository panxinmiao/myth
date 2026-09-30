//! Project-owned catalog, background import and undoable scene use.

use std::path::PathBuf;
use std::sync::Arc;
use tokio::task::JoinHandle;

use super::{EditorApp, TaskResult};
use crate::assets::library::lifecycle;
use crate::assets::library::local::{self, LibrarySource, LocalLibraries};
use crate::assets::library::panel::{LibraryCommand, LibraryUiState};
use crate::assets::library::usage;
use crate::assets::library::{self, AssetMetadata, LibraryCatalog, LibraryKind};
use myth_scene_io::SceneIoError;
use std::collections::BTreeMap;

struct CatalogRead {
    project: Option<(PathBuf, library::Result<LibraryCatalog>)>,
    locals: BTreeMap<String, library::Result<LibraryCatalog>>,
}

#[derive(Default)]
pub(super) struct LibraryWorkspace {
    scan: Option<JoinHandle<CatalogRead>>,
    initialized: bool,
    project_error: Option<String>,
    local_catalogs: BTreeMap<String, library::Result<Arc<LibraryCatalog>>>,
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Project library: {message}"))
}

impl EditorApp {
    pub(super) fn poll_asset_library(&mut self) {
        if !self.asset_library.initialized {
            self.asset_library.initialized = true;
            match local::load_default() {
                Ok(locals) => self.ui_state.asset_library.locals = locals,
                Err(error) => self.error = Some(format!("Local library settings: {error}")),
            }
            self.refresh_asset_library();
        }
        let root = self
            .project
            .as_ref()
            .map(|project| project.root().to_path_buf());
        if root != self.ui_state.asset_library.project_root {
            let locals = self.ui_state.asset_library.locals.clone();
            self.ui_state.asset_library = LibraryUiState::default();
            self.ui_state.asset_library.locals = locals;
            self.ui_state.asset_library.project_root = root;
            self.ui_state.asset_library.source = LibrarySource::Project;
            self.asset_library.project_error = None;
            let tiles = self.ui_state.asset_workspace.tiles;
            let page = self.ui_state.asset_workspace.page;
            self.ui_state.asset_workspace = crate::assets::workspace::WorkspaceState::default();
            self.ui_state.asset_workspace.tiles = tiles;
            self.ui_state.asset_workspace.page = page;
            self.ui_state.asset_workspace.favorites = self.saved_settings.asset_favorites.clone();
            self.update_library_source();
            self.refresh_asset_library();
        }
        self.ui_state.asset_library.apply_target = self
            .session
            .selected
            .as_ref()
            .filter(|id| {
                self.session
                    .document
                    .nodes
                    .iter()
                    .any(|node| &node.id == *id && node.mesh.is_some())
            })
            .cloned();
        if self
            .asset_library
            .scan
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
        {
            match pollster::block_on(
                self.asset_library
                    .scan
                    .take()
                    .expect("finished catalog read"),
            ) {
                Ok(read) => {
                    if let Some((root, result)) = read.project
                        && self.ui_state.asset_library.project_root.as_ref() == Some(&root)
                    {
                        match result {
                            Ok(catalog) => {
                                self.ui_state.asset_library.project_catalog =
                                    Some(Arc::new(catalog));
                                self.asset_library.project_error = None;
                            }
                            Err(error) => {
                                self.ui_state.asset_library.project_catalog = None;
                                self.asset_library.project_error = Some(error);
                            }
                        }
                    }
                    self.asset_library.local_catalogs = read
                        .locals
                        .into_iter()
                        .map(|(id, result)| (id, result.map(Arc::new)))
                        .collect();
                    self.update_library_source();
                }
                Err(error) => {
                    self.ui_state.asset_library.error =
                        Some(format!("Catalog reader stopped: {error}"));
                }
            }
        }
        let current = self.ui_state.asset_workspace.selected.clone();
        let refreshed = match current.as_ref() {
            Some(crate::assets::workspace::AssetSelection::Project { id, .. }) => self
                .ui_state
                .asset_library
                .project_catalog
                .as_ref()
                .map(|catalog| {
                    catalog.entries.get(id).map(|entry| {
                        crate::assets::workspace::AssetSelection::Project {
                            id: entry.id.clone(),
                            revision: entry.revision.clone(),
                        }
                    })
                }),
            Some(crate::assets::workspace::AssetSelection::Local { library, id, .. }) => self
                .asset_library
                .local_catalogs
                .get(library)
                .and_then(|r| r.as_ref().ok())
                .map(|catalog| {
                    catalog.entries.get(id).map(|entry| {
                        crate::assets::workspace::AssetSelection::Local {
                            library: library.clone(),
                            id: entry.id.clone(),
                            revision: entry.revision.clone(),
                        }
                    })
                }),
            _ => None,
        };
        if let Some(refreshed) = refreshed {
            self.ui_state.asset_workspace.selected = refreshed;
        }
        self.ui_state.asset_library.busy = self.task.is_some() || self.asset_library.scan.is_some();
    }

    pub(super) fn library_root(&self, source: &LibrarySource) -> library::Result<PathBuf> {
        match source {
            LibrarySource::Project => self.project.as_ref().map(|project| project.root().to_path_buf())
                .ok_or_else(|| "Create or open a project first, or choose a local library as the import destination.".into()),
            LibrarySource::Local(id) => self.ui_state.asset_library.locals.get(id)
                .map(|library| library.root.clone()).ok_or_else(|| "Local library is no longer registered.".into()),
            LibrarySource::Builtin => Err("Built-in assets are read-only. Import into a project or local library.".into()),
        }
    }

    pub(super) fn library_catalog(
        &self,
        source: &LibrarySource,
    ) -> library::Result<&LibraryCatalog> {
        match source {
            LibrarySource::Project => self
                .ui_state
                .asset_library
                .project_catalog
                .as_deref()
                .ok_or_else(|| "Project library is unavailable or still loading.".into()),
            LibrarySource::Local(id) => self
                .asset_library
                .local_catalogs
                .get(id)
                .ok_or_else(|| "Local library is not loaded; refresh Asset Library.".to_owned())?
                .as_ref()
                .map(AsRef::as_ref)
                .map_err(Clone::clone),
            LibrarySource::Builtin => Err("Use the built-in library catalog.".into()),
        }
    }

    pub(super) fn update_library_source(&mut self) {
        let source = self.ui_state.asset_library.source.clone();
        self.ui_state.asset_library.root = self.library_root(&source).ok();
        self.ui_state.asset_library.catalog = match &source {
            LibrarySource::Project => self.ui_state.asset_library.project_catalog.clone(),
            LibrarySource::Local(id) => self
                .asset_library
                .local_catalogs
                .get(id)
                .and_then(|r| r.as_ref().ok())
                .cloned(),
            LibrarySource::Builtin => None,
        };
        self.ui_state.asset_library.error = match source {
            LibrarySource::Project => self.asset_library.project_error.clone(),
            LibrarySource::Local(id) => self
                .asset_library
                .local_catalogs
                .get(&id)
                .and_then(|r| r.as_ref().err())
                .cloned(),
            LibrarySource::Builtin => None,
        };
    }

    pub(super) fn accept_library_catalog(
        &mut self,
        root: &std::path::Path,
        catalog: LibraryCatalog,
    ) {
        let catalog = Arc::new(catalog);
        if self.ui_state.asset_library.project_root.as_deref() == Some(root) {
            self.ui_state.asset_library.project_catalog = Some(catalog.clone());
            self.asset_library.project_error = None;
        }
        for local in &self.ui_state.asset_library.locals.libraries {
            if local.root == root {
                self.asset_library
                    .local_catalogs
                    .insert(local.id.clone(), Ok(catalog.clone()));
            }
        }
        self.update_library_source();
    }

    pub(super) fn refresh_asset_library(&mut self) {
        self.asset_preview.invalidate(&mut self.ui_pass);
        self.ui_state.asset_workspace.thumbnails.clear();
        self.ui_state.asset_workspace.preview.texture = None;
        self.ui_state.asset_workspace.preview.key = None;
        self.ui_state.asset_workspace.preview.status = None;
        if let Some(task) = self.asset_library.scan.take() {
            task.abort();
        }
        let project = self
            .project
            .as_ref()
            .map(|project| project.root().to_path_buf());
        let locals = self.ui_state.asset_library.locals.clone();
        self.asset_library.scan = Some(tokio::task::spawn_blocking(move || {
            let project = project.map(|root| {
                let catalog = library::read_catalog(&root);
                (root, catalog)
            });
            let locals = locals
                .libraries
                .into_iter()
                .map(|local| {
                    let catalog = library::read_catalog(&local.root);
                    (local.id, catalog)
                })
                .collect();
            CatalogRead { project, locals }
        }));
        self.ui_state.asset_library.busy = true;
    }

    pub(super) fn begin_library_import(
        &mut self,
        kind: LibraryKind,
        path: Option<PathBuf>,
        target: Option<crate::ui::render_settings::EnvironmentImportTarget>,
    ) {
        if self.task.is_some() || self.preview.is_some() || self.block_unapplied() {
            return;
        }
        let color = if kind == LibraryKind::Environment {
            myth_scene_io::TextureColorSpace::Linear
        } else {
            myth_scene_io::TextureColorSpace::Srgb
        };
        self.ui_state
            .asset_library
            .begin_import(kind, color, path, target);
        self.ui_state.dock = crate::ui::DockTab::Library;
    }

    pub(super) fn locate_library_asset(&mut self, scene_id: &str) {
        if self.block_unapplied() {
            return;
        }
        let Some(binding) =
            library::environment::binding(&self.session.document.editor_metadata, scene_id)
        else {
            self.error = Some("This is a scene resource without a library entry. Import its source into Asset Library to make it reusable.".into());
            return;
        };
        self.ui_state
            .asset_library
            .select_source(LibrarySource::Project);
        self.update_library_source();
        self.ui_state.asset_library.reveal_entry(&binding.asset_id);
        self.ui_state.asset_workspace.selected =
            Some(crate::assets::workspace::AssetSelection::Project {
                id: binding.asset_id,
                revision: binding.revision,
            });
        self.ui_state.dock = crate::ui::DockTab::Library;
        self.ui_state.inspector = crate::ui::InspectorTab::Asset;
    }

    pub(super) fn asset_library_action(&mut self, command: LibraryCommand) {
        if matches!(command, LibraryCommand::Refresh) {
            // Do not let an old read overwrite the catalog published by a write.
            if self.task.is_none() {
                self.refresh_asset_library();
            }
            return;
        }
        if let LibraryCommand::SelectSource(source) = &command {
            let changed = self.ui_state.asset_library.source != *source;
            if self.ui_state.asset_library.select_source(source.clone()) {
                if changed {
                    self.ui_state.asset_workspace.selected = None;
                    self.ui_state.asset_workspace.visible_assets.clear();
                }
                self.update_library_source();
            }
            return;
        }
        let readonly = matches!(
            &command,
            LibraryCommand::References { .. } | LibraryCommand::ShowTrash
        );
        let applies_metadata = matches!(&command, LibraryCommand::UpdateMetadata { .. });
        if self.task.is_some()
            || (!readonly && self.preview.is_some())
            || self.modal.is_some()
            || self.review.is_some()
            || self.viewport.is_dragging()
        {
            return;
        }
        if applies_metadata || readonly {
            let pending: Vec<_> = self
                .ui_state
                .pending_panels()
                .into_iter()
                .filter(|panel| *panel != "Asset metadata")
                .collect();
            if self.agent_reviewing() || !pending.is_empty() {
                self.ui_state.asset_library.error = Some(format!(
                    "Apply or revert other pending edits before continuing: {}",
                    pending.join(", ")
                ));
                return;
            }
        } else if self.block_unapplied() || self.ui_state.asset_library.has_pending_changes() {
            self.ui_state.asset_library.error =
                Some("Save or reload the selected asset's metadata before continuing.".into());
            return;
        }
        match &command {
            LibraryCommand::RegisterLocal => {
                let mut locals = self.ui_state.asset_library.locals.clone();
                self.spawn(async move {
                    let Some(folder) = rfd::AsyncFileDialog::new()
                        .set_title("Register a local asset library folder")
                        .pick_folder()
                        .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    let root = folder.path().to_path_buf();
                    let name = root
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                    tokio::task::spawn_blocking(move || {
                        locals.register(&root, &name).map_err(invalid)?;
                        local::save_default(&locals).map_err(invalid)?;
                        Ok(TaskResult::LocalLibraries(locals))
                    })
                    .await
                    .map_err(|_| invalid("local library settings worker stopped"))?
                });
                return;
            }
            LibraryCommand::RelocateLocal(id) => {
                let mut locals = self.ui_state.asset_library.locals.clone();
                let id = id.clone();
                self.spawn(async move {
                    let Some(folder) = rfd::AsyncFileDialog::new()
                        .set_title("Reconnect local asset library")
                        .pick_folder()
                        .await
                    else {
                        return Ok(TaskResult::Cancelled);
                    };
                    let root = folder.path().to_path_buf();
                    tokio::task::spawn_blocking(move || {
                        locals.relocate(&id, &root).map_err(invalid)?;
                        local::save_default(&locals).map_err(invalid)?;
                        Ok(TaskResult::LocalLibraries(locals))
                    })
                    .await
                    .map_err(|_| invalid("local library settings worker stopped"))?
                });
                return;
            }
            LibraryCommand::RenameLocal { id, name } => {
                let mut locals = self.ui_state.asset_library.locals.clone();
                if let Some(library) = locals
                    .libraries
                    .iter_mut()
                    .find(|library| &library.id == id)
                {
                    library.name = name.trim().into();
                }
                self.spawn(async move {
                    tokio::task::spawn_blocking(move || {
                        local::save_default(&locals).map_err(invalid)?;
                        Ok(TaskResult::LocalLibraries(locals))
                    })
                    .await
                    .map_err(|_| invalid("local library settings worker stopped"))?
                });
                return;
            }
            LibraryCommand::UnregisterLocal(id) => {
                let mut locals = self.ui_state.asset_library.locals.clone();
                locals.unregister(id);
                self.spawn(async move {
                    tokio::task::spawn_blocking(move || {
                        local::save_default(&locals).map_err(invalid)?;
                        Ok(TaskResult::LocalLibraries(locals))
                    })
                    .await
                    .map_err(|_| invalid("local library settings worker stopped"))?
                });
                return;
            }
            _ => (),
        }
        let source = match &command {
            LibraryCommand::Import { source, .. }
            | LibraryCommand::ImportPath { source, .. }
            | LibraryCommand::Use { source, .. }
            | LibraryCommand::ApplyToSelected { source, .. }
            | LibraryCommand::UseEnvironment { source, .. } => source.clone(),
            LibraryCommand::SaveEnvironment { .. } | LibraryCommand::SaveMaterial { .. } => {
                LibrarySource::Project
            }
            _ => self.ui_state.asset_library.source.clone(),
        };
        let root = match self.library_root(&source) {
            Ok(root) => root,
            Err(error) => {
                self.ui_state.asset_library.error = Some(error);
                return;
            }
        };
        let project_root = self
            .project
            .as_ref()
            .map(|project| project.root().to_path_buf());
        let locals = self.ui_state.asset_library.locals.clone();
        self.finish_inspector();
        if let Some(task) = self.asset_library.scan.take() {
            task.abort();
        }
        self.ui_state.asset_library.busy = true;
        self.ui_state.asset_library.error = None;
        self.ui_state.asset_library.notice = None;
        let confirm_trash_requested = matches!(&command, LibraryCommand::ReviewTrash { .. });
        match command {
            LibraryCommand::Refresh
            | LibraryCommand::SelectSource(_)
            | LibraryCommand::RegisterLocal
            | LibraryCommand::UnregisterLocal(_)
            | LibraryCommand::RelocateLocal(_)
            | LibraryCommand::RenameLocal { .. } => unreachable!(),
            LibraryCommand::ImportPath {
                path,
                kind,
                color_space,
                ..
            } => {
                self.spawn(import_library_file(root, path, kind, color_space, source));
            }
            LibraryCommand::Import {
                kind, color_space, ..
            } => {
                self.spawn(async move {
                    let dialog = import_dialog(kind, "Import into asset library")?;
                    let Some(file) = dialog.pick_file().await else {
                        return Ok(TaskResult::Cancelled);
                    };
                    import_library_file(root, file.path().to_path_buf(), kind, color_space, source)
                        .await
                });
            }
            LibraryCommand::References { id, revision }
            | LibraryCommand::ReviewTrash { id, revision } => {
                let confirm_trash = confirm_trash_requested;
                let session = self.session.clone();
                let registered = self.registered_library_scenes();
                self.spawn(async move {
                    let scan_root = root.clone();
                    let scan_id = id.clone();
                    let scan_revision = revision.clone();
                    let report = tokio::task::spawn_blocking(move || {
                        let mut context = lifecycle::ReferenceContext::new(
                            &session.document,
                            &session.asset_base,
                            session.path.as_deref(),
                        );
                        context.registered_scenes = registered;
                        lifecycle::references(&scan_root, &scan_id, &scan_revision, &context)
                    })
                    .await
                    .map_err(|_| invalid("reference checker stopped"))?
                    .map_err(invalid)?;
                    Ok(TaskResult::LibraryReferences {
                        root,
                        id,
                        revision,
                        report,
                        confirm_trash,
                    })
                });
            }
            LibraryCommand::Trash { id, revision } => {
                let session = self.session.clone();
                let registered = self.registered_library_scenes();
                self.ui_state.asset_library.trash_confirmation = None;
                self.spawn(async move {
                    let stage_root = root.clone();
                    let (catalog, record) = tokio::task::spawn_blocking(move || {
                        let mut context = lifecycle::ReferenceContext::new(&session.document, &session.asset_base, session.path.as_deref());
                        context.registered_scenes = registered;
                        lifecycle::trash_entry(&stage_root, &id, &revision, &context)
                    }).await.map_err(|_| invalid("asset trash worker stopped"))?.map_err(invalid)?;
                    Ok(TaskResult::Library { root, catalog: Box::new(catalog), notice: format!("Moved {} to asset trash. Restore it from Asset trash; its payload remains available for Undo and recovery.", record.entry.metadata.name) })
                });
            }
            LibraryCommand::ShowTrash => {
                self.ui_state.asset_library.trash_open = true;
                self.spawn(async move {
                    let scan_root = root.clone();
                    let records =
                        tokio::task::spawn_blocking(move || lifecycle::list_trash(&scan_root))
                            .await
                            .map_err(|_| invalid("asset trash reader stopped"))?
                            .map_err(invalid)?;
                    Ok(TaskResult::LibraryTrash { root, records })
                });
            }
            LibraryCommand::Restore { trash_id } => {
                self.spawn(async move {
                    let stage_root = root.clone();
                    let catalog = tokio::task::spawn_blocking(move || {
                        lifecycle::restore_entry(&stage_root, &trash_id)
                    })
                    .await
                    .map_err(|_| invalid("asset restore worker stopped"))?
                    .map_err(invalid)?;
                    Ok(TaskResult::Library {
                        root,
                        catalog: Box::new(catalog),
                        notice: "Asset restored with its original ID and metadata.".into(),
                    })
                });
            }
            LibraryCommand::RenameCollection { old, new } => {
                self.spawn(async move {
                    let stage_root = root.clone();
                    let notice = format!(
                        "Renamed collection {old} to {new}. Asset identities and files were kept."
                    );
                    let catalog = tokio::task::spawn_blocking(move || {
                        lifecycle::rename_collection(&stage_root, &old, &new)
                    })
                    .await
                    .map_err(|_| invalid("collection writer stopped"))?
                    .map_err(invalid)?;
                    Ok(TaskResult::Library {
                        root,
                        catalog: Box::new(catalog),
                        notice,
                    })
                });
            }
            LibraryCommand::Reimport { id, revision } => {
                let session = self.session.clone();
                let registered = self.registered_library_scenes();
                self.spawn(async move {
                    let scan_root = root.clone();
                    let scan_id = id.clone();
                    let scan_revision = revision.clone();
                    let (report, session, registered) = tokio::task::spawn_blocking(move || {
                        let mut context = lifecycle::ReferenceContext::new(&session.document, &session.asset_base, session.path.as_deref());
                        context.registered_scenes.clone_from(&registered);
                        let report = lifecycle::references(&scan_root, &scan_id, &scan_revision, &context)?;
                        Ok::<_, String>((report, session, registered))
                    }).await.map_err(|_| invalid("reference checker stopped"))?.map_err(invalid)?;
                    if !report.is_clear() {
                        return Ok(TaskResult::LibraryReferences { root, id, revision, report, confirm_trash: false });
                    }
                    let catalog = library::read_catalog(&root).map_err(invalid)?;
                    let entry = catalog.entries.get(&id).ok_or_else(|| invalid("Asset is no longer in the library."))?;
                    let dialog = import_dialog(entry.kind, "Reimport asset as a new version")?;
                    let Some(file) = dialog.pick_file().await else { return Ok(TaskResult::Cancelled); };
                    let source = file.path().to_path_buf();
                    let stage_root = root.clone();
                    let mut staged = tokio::task::spawn_blocking(move || lifecycle::stage_replacement_file(&stage_root, &id, &revision, &source))
                        .await.map_err(|_| invalid("asset revision worker stopped"))?.map_err(invalid)?;
                    let facts = usage::validate_import(staged.entry(), staged.path()).await?;
                    staged.entry_mut().facts = facts;
                    let catalog = tokio::task::spawn_blocking(move || {
                        let mut context = lifecycle::ReferenceContext::new(&session.document, &session.asset_base, session.path.as_deref());
                        context.registered_scenes = registered;
                        staged.publish(&context)
                    }).await.map_err(|_| invalid("asset revision publisher stopped"))?.map_err(invalid)?;
                    Ok(TaskResult::Library { root, catalog: Box::new(catalog), notice: "Imported a new revision under the same asset ID. Earlier payloads were retained for Undo and recovery.".into() })
                });
            }
            LibraryCommand::UpdateMetadata {
                id,
                revision,
                metadata,
            } => {
                self.spawn(async move {
                    let stage_root = root.clone();
                    let catalog = tokio::task::spawn_blocking(move || {
                        library::update_metadata(&stage_root, &id, &revision, metadata)
                    })
                    .await
                    .map_err(|_| invalid("metadata writer stopped"))?
                    .map_err(invalid)?;
                    Ok(TaskResult::Library {
                        root,
                        catalog: Box::new(catalog),
                        notice: "Library description updated. The asset ID is unchanged.".into(),
                    })
                });
            }
            LibraryCommand::Use { id, revision, .. } => {
                let session = self.session.clone();
                self.spawn(async move {
                    let resolved = tokio::task::spawn_blocking(move || {
                        resolve_for_use(project_root.as_deref(), &source, &locals, &id, &revision)
                    })
                    .await
                    .map_err(|_| invalid("asset resolver stopped"))?
                    .map_err(invalid)?;
                    let (session, loaded, asset) = usage::instantiate(session, resolved).await?;
                    Ok(TaskResult::LibraryUse {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        asset,
                    })
                });
            }
            LibraryCommand::ApplyToSelected {
                id, revision, node, ..
            } => {
                let session = self.session.clone();
                self.spawn(async move {
                    let resolved = tokio::task::spawn_blocking(move || {
                        resolve_for_use(project_root.as_deref(), &source, &locals, &id, &revision)
                    })
                    .await
                    .map_err(|_| invalid("asset resolver stopped"))?
                    .map_err(invalid)?;
                    let (session, loaded, asset) =
                        apply_library_material(session, resolved, node).await?;
                    Ok(TaskResult::LibraryUse {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        asset,
                    })
                });
            }
            LibraryCommand::UseEnvironment {
                id,
                revision,
                target,
                ..
            } => {
                let session = self.session.clone();
                self.spawn(async move {
                    let resolved = tokio::task::spawn_blocking(move || {
                        resolve_for_use(project_root.as_deref(), &source, &locals, &id, &revision)
                    })
                    .await
                    .map_err(|_| invalid("environment resolver stopped"))?
                    .map_err(invalid)?;
                    let (session, loaded, asset) =
                        usage::apply_environment(session, resolved, target).await?;
                    Ok(TaskResult::LibraryUse {
                        session: Box::new(session),
                        loaded: Box::new(loaded),
                        asset,
                    })
                });
            }
            LibraryCommand::SaveEnvironment { asset } => {
                let document = self.session.document.clone();
                let base = self.session.asset_base.clone();
                let exported = if matches!(
                    document.assets.get(&asset),
                    Some(myth_scene_io::AssetDocument::Texture(
                        myth_scene_io::TextureDocument::Hdr { .. }
                            | myth_scene_io::TextureDocument::Native { .. }
                    ))
                ) {
                    None
                } else {
                    self.loaded
                        .bindings
                        .assets
                        .textures
                        .get(&asset)
                        .and_then(|handle| self.loaded.assets.textures.get(*handle))
                        .and_then(|texture| {
                            self.loaded.assets.images.get(texture.image).map(|image| {
                                let color = match texture.color_space {
                                    myth::resources::ColorSpace::Srgb => {
                                        myth_scene_io::TextureColorSpace::Srgb
                                    }
                                    myth::resources::ColorSpace::Linear => {
                                        myth_scene_io::TextureColorSpace::Linear
                                    }
                                };
                                (image, color)
                            })
                        })
                };
                self.spawn(async move {
                    let stage_root = root.clone();
                    let mut staged = tokio::task::spawn_blocking(move || {
                        let metadata = AssetMetadata { name: asset.clone(), ..AssetMetadata::default() };
                        if let Some((image, color)) = exported {
                            if !library::environment::is_environment_asset(&document, &asset) { return Err("This texture is not an environment resource".into()); }
                            library::stage_native_environment(&stage_root, &image, color, metadata)
                        } else { library::stage_environment(&stage_root, &document, &base, &asset, metadata) }
                    })
                        .await.map_err(|_| invalid("environment packager stopped"))?.map_err(invalid)?;
                    staged.entry.facts = usage::validate_import(&staged.entry, staged.path()).await?;
                    let catalog = tokio::task::spawn_blocking(move || staged.publish())
                        .await.map_err(|_| invalid("environment publisher stopped"))?.map_err(invalid)?;
                    Ok(TaskResult::Library { root, catalog: Box::new(catalog), notice: "Saved environment to the project library. The scene binding is unchanged.".into() })
                });
            }
            LibraryCommand::SaveMaterial { material } => {
                let document = self.session.document.clone();
                let base = self.session.asset_base.clone();
                let name = crate::assets::materials::library::material_name(&document, &material)
                    .unwrap_or(&material)
                    .to_owned();
                self.spawn(async move {
                    let stage_root = root.clone();
                    let metadata = AssetMetadata {
                        name: name.clone(),
                        collection: String::new(),
                        description: String::new(),
                        tags: Vec::new(),
                    };
                    let mut staged = tokio::task::spawn_blocking(move || {
                        library::stage_bundle(&stage_root, &document, &base, &material, metadata)
                    })
                    .await
                    .map_err(|_| invalid("material packager stopped"))?
                    .map_err(invalid)?;
                    staged.entry.facts =
                        usage::validate_import(&staged.entry, staged.path()).await?;
                    let catalog = tokio::task::spawn_blocking(move || staged.publish())
                        .await
                        .map_err(|_| invalid("material publisher stopped"))?
                        .map_err(invalid)?;
                    Ok(TaskResult::Library {
                        root,
                        catalog: Box::new(catalog),
                        notice: format!(
                            "Saved material {name} and its dependencies to the project library."
                        ),
                    })
                });
            }
        }
    }

    fn registered_library_scenes(&self) -> Vec<PathBuf> {
        self.project.as_ref().map_or_else(Vec::new, |project| {
            project
                .document()
                .scenes
                .iter()
                .map(|scene| project.root().join(&scene.path))
                .collect()
        })
    }
}

pub(super) fn import_kind(path: &std::path::Path) -> Option<LibraryKind> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "glb" | "gltf" => Some(LibraryKind::Model),
        "ply" | "mgs" | "myth-gaussian" | "surfels" => Some(LibraryKind::Gaussian),
        "hdr" | "exr" | "myth-image" => Some(LibraryKind::Environment),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tga" => Some(LibraryKind::Texture),
        _ => None,
    }
}

pub(super) fn resolve_for_use(
    project: Option<&std::path::Path>,
    source: &LibrarySource,
    locals: &LocalLibraries,
    id: &str,
    revision: &str,
) -> library::Result<library::ResolvedEntry> {
    let project = project.ok_or("Open a project before applying library assets to a scene.")?;
    match source {
        LibrarySource::Project => library::resolve_entry(project, id, revision),
        LibrarySource::Local(library_id) => local::adopt_entry(
            project,
            locals
                .get(library_id)
                .ok_or("Local library is no longer registered.")?,
            id,
            revision,
        ),
        LibrarySource::Builtin => Err("Use a built-in asset's creation command.".into()),
    }
}

fn import_dialog(kind: LibraryKind, title: &str) -> myth_scene_io::Result<rfd::AsyncFileDialog> {
    let dialog = rfd::AsyncFileDialog::new().set_title(title);
    Ok(match kind {
        LibraryKind::Model => dialog.add_filter("glTF model", &["gltf", "glb"]),
        LibraryKind::Gaussian => {
            dialog.add_filter("3D Gaussian", &["ply", "mgs", "myth-gaussian", "surfels"])
        }
        LibraryKind::Texture => dialog.add_filter(
            "Image",
            &[
                "png",
                "jpg",
                "jpeg",
                "webp",
                "bmp",
                "tga",
                "gif",
                "tif",
                "tiff",
                "myth-image",
            ],
        ),
        LibraryKind::Environment => {
            dialog.add_filter("HDR environment", &["hdr", "exr", "myth-image"])
        }
        LibraryKind::Material => {
            return Err(invalid(
                "Use Save selected material to create a material entry.",
            ));
        }
    })
}

async fn apply_library_material(
    mut original: crate::scene::session::EditorSession,
    resolved: library::ResolvedEntry,
    node: String,
) -> myth_scene_io::Result<(
    crate::scene::session::EditorSession,
    myth_scene_io::LoadedScene,
    usage::ImportedAsset,
)> {
    if resolved.entry.kind != LibraryKind::Material {
        return Err(invalid("Choose a material to apply to a mesh."));
    }
    if !original
        .document
        .nodes
        .iter()
        .any(|candidate| candidate.id == node && candidate.mesh.is_some())
    {
        return Err(invalid("The selected mesh is no longer available."));
    }
    let (imported, _, asset) = usage::instantiate(original.clone(), resolved).await?;
    let document =
        crate::assets::materials::editor::assign_material(&imported.document, &node, &asset.id)?;
    let loaded =
        crate::scene::workflow::instantiate_document(&document, &original.asset_base).await?;
    original.apply_document("Apply project material to mesh", document)?;
    Ok((original, loaded, asset))
}

async fn import_library_file(
    root: PathBuf,
    source: PathBuf,
    kind: LibraryKind,
    color_space: myth_scene_io::TextureColorSpace,
    destination: LibrarySource,
) -> myth_scene_io::Result<TaskResult> {
    let name = source
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let metadata = AssetMetadata {
        name,
        collection: String::new(),
        description: String::new(),
        tags: Vec::new(),
    };
    let stage_root = root.clone();
    let mut staged = tokio::task::spawn_blocking(move || {
        library::stage_file(&stage_root, &source, kind, metadata, color_space)
    })
    .await
    .map_err(|_| invalid("import worker stopped"))?
    .map_err(invalid)?;
    staged.entry.facts = usage::validate_import(&staged.entry, staged.path()).await?;
    let name = staged.entry.metadata.name.clone();
    let id = staged.entry.id.clone();
    let catalog = tokio::task::spawn_blocking(move || staged.publish())
        .await
        .map_err(|_| invalid("publication worker stopped"))?
        .map_err(invalid)?;
    Ok(TaskResult::LibraryImported {
        root,
        catalog: Box::new(catalog),
        source: destination,
        id,
        notice: format!(
            "Imported {name} into the asset library. Select it to preview or use it in a scene."
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::session::EditorSession;

    #[tokio::test]
    async fn applying_a_project_material_is_one_undo_and_keeps_its_payload() {
        let root =
            std::env::temp_dir().join(format!("myth-library-apply-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let original = EditorSession::new(root.clone()).unwrap();
        let before = original.document.clone();
        let node = before
            .nodes
            .iter()
            .find(|node| node.mesh.is_some())
            .unwrap();
        let node_id = node.id.clone();
        let material_id = node.mesh.as_ref().unwrap().material.clone();
        let mut staged = library::stage_bundle(
            &root,
            &before,
            &root,
            &material_id,
            AssetMetadata {
                name: "Reusable material".into(),
                ..AssetMetadata::default()
            },
        )
        .unwrap();
        staged.entry.facts = usage::validate_import(&staged.entry, staged.path())
            .await
            .unwrap();
        let id = staged.entry.id.clone();
        let catalog = staged.publish().unwrap();
        let resolved = library::resolve_entry(&root, &id, &catalog.entries[&id].revision).unwrap();
        let payload = resolved.path.clone();
        let payload_bytes = std::fs::read(&payload).unwrap();
        let (mut candidate, _, asset) =
            apply_library_material(original.clone(), resolved, node_id.clone())
                .await
                .unwrap();
        assert_eq!(original.document, before);
        assert_ne!(asset.id, material_id);
        assert_eq!(
            candidate
                .document
                .nodes
                .iter()
                .find(|node| node.id == node_id)
                .unwrap()
                .mesh
                .as_ref()
                .unwrap()
                .material,
            asset.id
        );
        assert!(candidate.undo());
        assert_eq!(candidate.document, before);
        assert!(
            !candidate.can_undo(),
            "import plus assignment must be a single authoring command"
        );
        assert_eq!(std::fs::read(payload).unwrap(), payload_bytes);
        assert_eq!(root.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            root.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-library-apply-")
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
