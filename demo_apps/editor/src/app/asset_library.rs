//! Project-owned catalog, background import and undoable scene use.

use std::path::PathBuf;
use std::sync::Arc;
use tokio::task::JoinHandle;

use super::{EditorApp, TaskResult};
use crate::assets::library::lifecycle;
use crate::assets::library::panel::{LibraryCommand, LibraryUiState};
use crate::assets::library::usage;
use crate::assets::library::{self, AssetMetadata, LibraryCatalog, LibraryKind};
use myth_scene_io::SceneIoError;

type CatalogRead = (PathBuf, library::Result<LibraryCatalog>);

#[derive(Default)]
pub(super) struct LibraryWorkspace {
    scan: Option<JoinHandle<CatalogRead>>,
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Project library: {message}"))
}

impl EditorApp {
    pub(super) fn poll_asset_library(&mut self) {
        let root = self
            .project
            .as_ref()
            .map(|project| project.root().to_path_buf());
        if root != self.ui_state.asset_library.root {
            if let Some(task) = self.asset_library.scan.take() {
                task.abort();
            }
            let open = self.ui_state.asset_library.open;
            self.ui_state.asset_library = LibraryUiState::default();
            self.ui_state.asset_library.open = open;
            self.ui_state.asset_library.root = root;
            let tiles = self.ui_state.asset_workspace.tiles;
            let page = self.ui_state.asset_workspace.page;
            self.ui_state.asset_workspace = crate::assets::workspace::WorkspaceState::default();
            self.ui_state.asset_workspace.tiles = tiles;
            self.ui_state.asset_workspace.page = page;
            if self.ui_state.asset_library.root.is_some() {
                self.ui_state.asset_workspace.favorites =
                    self.saved_settings.asset_favorites.clone();
            }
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
            let result = pollster::block_on(
                self.asset_library
                    .scan
                    .take()
                    .expect("finished catalog read"),
            );
            match result {
                Ok((root, result)) if self.ui_state.asset_library.root.as_ref() == Some(&root) => {
                    match result {
                        Ok(catalog) => {
                            self.ui_state.asset_library.catalog = Some(Arc::new(catalog));
                            self.ui_state.asset_library.error = None;
                        }
                        Err(error) => {
                            self.ui_state.asset_library.catalog = None;
                            self.ui_state.asset_library.error = Some(error);
                        }
                    }
                }
                Err(error) => {
                    self.ui_state.asset_library.error =
                        Some(format!("Catalog reader stopped: {error}"));
                }
                _ => (),
            }
        }
        if let Some(crate::assets::workspace::AssetSelection::Project { id, revision }) =
            &self.ui_state.asset_workspace.selected
            && let Some(catalog) = &self.ui_state.asset_library.catalog
        {
            let refreshed = catalog.entries.get(id).map(|entry| {
                crate::assets::workspace::AssetSelection::Project {
                    id: entry.id.clone(),
                    revision: entry.revision.clone(),
                }
            });
            if catalog
                .entries
                .get(id)
                .is_none_or(|entry| entry.revision != *revision)
            {
                self.ui_state.asset_workspace.selected = refreshed;
            }
        }
        self.ui_state.asset_library.busy = self.task.is_some() || self.asset_library.scan.is_some();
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
        if let Some(root) = self
            .project
            .as_ref()
            .map(|project| project.root().to_path_buf())
        {
            self.asset_library.scan = Some(tokio::task::spawn_blocking(move || {
                let catalog = library::read_catalog(&root);
                (root, catalog)
            }));
            self.ui_state.asset_library.busy = true;
        }
    }

    pub(super) fn asset_library_action(&mut self, command: LibraryCommand) {
        if matches!(command, LibraryCommand::Refresh) {
            // Do not let an old read overwrite the catalog published by a write.
            if self.task.is_none() {
                self.refresh_asset_library();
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
        let Some(root) = self
            .project
            .as_ref()
            .map(|project| project.root().to_path_buf())
        else {
            self.ui_state.asset_library.error =
                Some("Create or open a project before using its library.".into());
            return;
        };
        self.finish_inspector();
        if let Some(task) = self.asset_library.scan.take() {
            task.abort();
        }
        self.ui_state.asset_library.busy = true;
        self.ui_state.asset_library.error = None;
        self.ui_state.asset_library.notice = None;
        let confirm_trash_requested = matches!(&command, LibraryCommand::ReviewTrash { .. });
        match command {
            LibraryCommand::Refresh => unreachable!(),
            LibraryCommand::ImportPath {
                path,
                kind,
                color_space,
            } => {
                self.spawn(import_library_file(root, path, kind, color_space));
            }
            LibraryCommand::Import { kind, color_space } => {
                self.spawn(async move {
                    let dialog = import_dialog(kind, "Import into project library")?;
                    let Some(file) = dialog.pick_file().await else {
                        return Ok(TaskResult::Cancelled);
                    };
                    import_library_file(root, file.path().to_path_buf(), kind, color_space).await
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
            LibraryCommand::Use { id, revision } => {
                let session = self.session.clone();
                self.spawn(async move {
                    let resolved = tokio::task::spawn_blocking(move || {
                        library::resolve_entry(&root, &id, &revision)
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
            LibraryCommand::ApplyToSelected { id, revision, node } => {
                let session = self.session.clone();
                self.spawn(async move {
                    let resolved = tokio::task::spawn_blocking(move || {
                        library::resolve_entry(&root, &id, &revision)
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

fn import_dialog(kind: LibraryKind, title: &str) -> myth_scene_io::Result<rfd::AsyncFileDialog> {
    let dialog = rfd::AsyncFileDialog::new().set_title(title);
    Ok(match kind {
        LibraryKind::Model => dialog.add_filter("glTF model", &["gltf", "glb"]),
        LibraryKind::Gaussian => {
            dialog.add_filter("3D Gaussian", &["ply", "mgs", "myth-gaussian", "surfels"])
        }
        LibraryKind::Texture => dialog.add_filter("Image", &["png", "jpg", "jpeg", "webp"]),
        LibraryKind::Environment => dialog.add_filter("HDR environment", &["hdr", "exr"]),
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
    let catalog = tokio::task::spawn_blocking(move || staged.publish())
        .await
        .map_err(|_| invalid("publication worker stopped"))?
        .map_err(invalid)?;
    Ok(TaskResult::Library {
        root,
        catalog: Box::new(catalog),
        notice: format!(
            "Imported {name}. It is available to every scene and the assistant in this project."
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
