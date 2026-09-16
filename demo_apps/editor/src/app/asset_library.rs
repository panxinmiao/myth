//! Project-owned catalog, background import and undoable scene use.

use std::path::PathBuf;
use std::sync::Arc;
use tokio::task::JoinHandle;

use super::{EditorApp, TaskResult};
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
            self.refresh_asset_library();
        }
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
        self.ui_state.asset_library.busy = self.task.is_some() || self.asset_library.scan.is_some();
    }

    pub(super) fn refresh_asset_library(&mut self) {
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
        if self.task.is_some()
            || self.preview.is_some()
            || self.modal.is_some()
            || self.review.is_some()
            || self.viewport.is_dragging()
            || self.block_unapplied()
        {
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
        match command {
            LibraryCommand::Refresh => unreachable!(),
            LibraryCommand::Import { kind, color_space } => {
                self.spawn(async move {
                    let dialog = rfd::AsyncFileDialog::new().set_title("Import into project library");
                    let dialog = match kind {
                        LibraryKind::Model => dialog.add_filter("glTF model", &["gltf", "glb"]),
                        LibraryKind::Gaussian => dialog.add_filter("3D Gaussian", &["ply", "mgs", "myth-gaussian", "surfels"]),
                        LibraryKind::Texture => dialog.add_filter("Image", &["png", "jpg", "jpeg", "webp"]),
                        LibraryKind::Environment => dialog.add_filter("HDR environment", &["hdr", "exr"]),
                        LibraryKind::Material => return Err(invalid("Use Save selected material to create a material entry.")),
                    };
                    let Some(file) = dialog.pick_file().await else { return Ok(TaskResult::Cancelled) };
                    let source = file.path().to_path_buf();
                    let name = source.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                    let metadata = AssetMetadata { name, collection: String::new(), description: String::new(), tags: Vec::new() };
                    let stage_root = root.clone();
                    let mut staged = tokio::task::spawn_blocking(move || {
                        library::stage_file(&stage_root, &source, kind, metadata, color_space)
                    }).await.map_err(|_| invalid("import worker stopped"))?.map_err(invalid)?;
                    staged.entry.facts = usage::validate_import(&staged.entry, staged.path()).await?;
                    let name = staged.entry.metadata.name.clone();
                    let catalog = tokio::task::spawn_blocking(move || staged.publish())
                        .await.map_err(|_| invalid("publication worker stopped"))?.map_err(invalid)?;
                    Ok(TaskResult::Library { root, catalog: Box::new(catalog), notice: format!("Imported {name}. It is available to every scene and the assistant in this project.") })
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
}
