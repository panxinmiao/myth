//! One transaction imports/reuses a library texture and binds one material slot.

use super::{EditorApp, TaskResult};
use crate::assets::library::local::LibrarySource;
use crate::assets::library::{LibraryKind, ResolvedEntry, environment, usage};
use crate::assets::materials::editor;
use crate::assets::materials::texture_picker::{
    TexturePickerCommand, TexturePickerState, TextureSource, material_slots,
};
use crate::authoring::{MaterialTextureSlot, texture_bindings};
use crate::scene::{session::EditorSession, workflow};
use myth_scene_io::{AssetDocument, LoadedScene, Result, SceneIoError};

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Material texture: {message}"))
}

impl EditorApp {
    pub(super) fn sync_material_texture_picker(&mut self) {
        if self.ui_state.material_textures.refresh_after_bind && self.task.is_none() {
            self.ui_state.material_textures.refresh_after_bind = false;
            self.refresh_asset_library();
        }
        let root = self
            .project
            .as_ref()
            .map(|project| project.root().to_path_buf());
        let mut state = std::mem::take(&mut self.ui_state.material_textures);
        if state.scope != root {
            state = TexturePickerState::default();
            state.scope.clone_from(&root);
        }
        let mut sources = vec![(LibrarySource::Project, "Project".to_owned())];
        sources.extend(
            self.ui_state
                .asset_library
                .locals
                .libraries
                .iter()
                .map(|library| {
                    (
                        LibrarySource::Local(library.id.clone()),
                        library.name.clone(),
                    )
                }),
        );
        let mut previous = std::mem::take(&mut state.sources);
        state.sources = sources
            .into_iter()
            .map(|(source, name)| {
                let old = previous
                    .iter()
                    .position(|value| value.source == source)
                    .map(|index| previous.swap_remove(index));
                let catalog = self.library_catalog(&source);
                let source_root = self.library_root(&source).ok();
                TextureSource::update(old, source, name, source_root, catalog)
            })
            .collect();
        self.ui_state.material_textures = state;
    }

    pub(super) fn handle_material_texture(&mut self, command: TexturePickerCommand) {
        if matches!(command, TexturePickerCommand::Refresh) {
            if self.task.is_none() {
                self.refresh_asset_library();
            }
            return;
        }
        if self.task.is_some()
            || self.modal.is_some()
            || self.review.is_some()
            || self.preview.is_some()
            || self.agent_reviewing()
            || self.viewport.is_dragging()
        {
            return;
        }
        if self
            .ui_state
            .pending_panels()
            .contains(&"Material / Texture")
        {
            self.error = Some("Apply or Revert the material draft before binding a library texture. Binding creates a separate Undo step.".into());
            return;
        }
        if self.block_unapplied() {
            return;
        }
        let TexturePickerCommand::Bind {
            material,
            slot,
            source,
            id,
            revision,
            base_revision,
        } = command
        else {
            return;
        };
        if base_revision != self.session.revision() {
            self.error = Some("The scene changed. Choose the material texture again.".into());
            return;
        }
        let Some(project) = &self.project else {
            self.error = Some("Open a project before binding library textures.".into());
            return;
        };
        if let Err(error) = validate_target(&self.session.document, &material, slot) {
            self.error = Some(error.to_string());
            return;
        }
        let catalog_check = self.library_catalog(&source).and_then(|catalog| {
            let entry = catalog
                .entries
                .get(&id)
                .filter(|entry| entry.revision == revision)
                .ok_or("The library entry changed; refresh and choose its current version.")?;
            if entry.kind != LibraryKind::Texture {
                return Err("Choose a Texture asset, not a material or environment.".into());
            }
            Ok(())
        });
        if let Err(error) = catalog_check {
            self.error = Some(error);
            return;
        }
        let project = project.root().to_path_buf();
        let locals = self.ui_state.asset_library.locals.clone();
        let session = self.session.clone();
        self.ui_state.material_textures.refresh_after_bind = true;
        self.spawn(async move {
            let resolved = tokio::task::spawn_blocking(move || {
                super::asset_library::resolve_for_use(
                    Some(&project),
                    &source,
                    &locals,
                    &id,
                    &revision,
                )
            })
            .await
            .map_err(|_| invalid("library resolver stopped"))?
            .map_err(invalid)?;
            let (session, loaded) =
                bind_resolved_texture(session, resolved, &material, slot).await?;
            Ok(TaskResult::Install {
                session: Box::new(session),
                loaded: Box::new(loaded),
                saved: false,
            })
        });
    }
}

fn validate_target(
    document: &myth_scene_io::SceneDocument,
    material: &str,
    slot: MaterialTextureSlot,
) -> Result<()> {
    let Some(AssetDocument::Material(value)) = document.assets.get(material) else {
        return Err(invalid("The target material no longer exists."));
    };
    if !material_slots(value)
        .map_err(invalid)?
        .contains(&slot.name())
    {
        return Err(invalid(
            "The selected slot is not supported by this material.",
        ));
    }
    Ok(())
}

async fn bind_resolved_texture(
    mut session: EditorSession,
    resolved: ResolvedEntry,
    material: &str,
    slot: MaterialTextureSlot,
) -> Result<(EditorSession, LoadedScene)> {
    validate_target(&session.document, material, slot)?;
    if resolved.entry.kind != LibraryKind::Texture {
        return Err(invalid(
            "Only Texture library entries can be bound to material slots.",
        ));
    }
    let mut document = session.document.clone();
    let texture = if let Some(id) = environment::existing(&document, &resolved.entry) {
        id
    } else {
        let entry = resolved.entry;
        let recipe_entry = entry.clone();
        let recipe = tokio::task::spawn_blocking(move || {
            usage::texture_document(&recipe_entry, &resolved.path)
        })
        .await
        .map_err(|_| invalid("texture reader stopped"))??;
        let id = format!("library-texture-{}", uuid::Uuid::new_v4());
        document
            .assets
            .insert(id.clone(), AssetDocument::Texture(recipe));
        environment::record(&mut document, &id, &entry);
        id
    };
    texture_bindings::validate_texture(&document, &texture, slot)?;
    let mut document = editor::assign_texture(&document, material, slot.name(), Some(&texture))?;
    document.rebase_assets(&session.asset_base, &session.asset_base)?;
    // Nothing has touched the active session. Import and binding share one
    // history entry, and the runtime must load before this clone is installed.
    if !session.apply_document("Bind library texture", document)? {
        return Err(invalid(
            "This library texture is already bound to the slot.",
        ));
    }
    let loaded = workflow::instantiate_document(&session.document, &session.asset_base).await?;
    Ok((session, loaded))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::library::{self, AssetMetadata, LibraryEntry};
    use myth_scene_io::{
        GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, SceneDocument,
        TextureColorSpace, TextureSlotDocument,
    };
    use std::path::{Path, PathBuf};

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            let path = std::env::temp_dir()
                .join(format!("myth-material-texture-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
            assert!(
                self.0
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("myth-material-texture-")
            );
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn session(base: &Path) -> EditorSession {
        let mut document = SceneDocument::new();
        let mut material = MaterialDocument::physical([0.4, 0.6, 0.8, 1.0], 0.35, 0.2);
        let MaterialDocument::Physical(value) = &mut material else {
            unreachable!()
        };
        value.data.textures.insert(
            "normal_map".into(),
            TextureSlotDocument {
                offset: [0.2, 0.3],
                scale: [2.0, 3.0],
                rotation: 0.3,
                channel: 1,
                ..Default::default()
            },
        );
        value.data.texture_matrices.insert(
            "normal_map".into(),
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.2, 1.0],
        );
        document
            .assets
            .insert("material".into(), AssetDocument::Material(material));
        document.assets.insert(
            "geometry".into(),
            AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
        );
        for id in ["first", "second"] {
            let mut node = NodeDocument::new(id);
            node.mesh = Some(MeshDocument::new("geometry", "material"));
            document.nodes.push(node);
            document.roots.push(id.into());
        }
        EditorSession::from_document(document, base.to_path_buf(), None).unwrap()
    }

    fn add_texture(root: &Path, name: &str, color: TextureColorSpace) -> LibraryEntry {
        let source = root.join(format!("{name}.png"));
        image::RgbaImage::from_pixel(2, 2, image::Rgba([128, 128, 255, 255]))
            .save(&source)
            .unwrap();
        let staged = library::stage_file(
            root,
            &source,
            LibraryKind::Texture,
            AssetMetadata {
                name: name.into(),
                ..Default::default()
            },
            color,
        )
        .unwrap();
        let id = staged.entry.id.clone();
        staged.publish().unwrap().entries[&id].clone()
    }

    fn bound_texture(document: &SceneDocument, slot: &str) -> String {
        let AssetDocument::Material(MaterialDocument::Physical(value)) =
            &document.assets["material"]
        else {
            panic!("physical material")
        };
        value.data.textures[slot].asset.clone().unwrap()
    }

    #[tokio::test]
    async fn binding_one_resource_preserves_shared_material_uv_and_one_step_undo() {
        let directory = Directory::new();
        let original = session(&directory.0);
        let before = original.document.clone();
        let entry = add_texture(&directory.0, "normal", TextureColorSpace::Linear);
        let resolved = library::resolve_entry(&directory.0, &entry.id, &entry.revision).unwrap();
        let (mut changed, _) = bind_resolved_texture(
            original.clone(),
            resolved,
            "material",
            MaterialTextureSlot::NormalMap,
        )
        .await
        .unwrap();
        assert_eq!(original.document, before);
        assert!(!original.can_undo());
        assert_eq!(changed.undo_label(), Some("Bind library texture"));
        assert_eq!(
            changed.document.nodes, before.nodes,
            "both meshes retain their shared binding"
        );
        assert_eq!(changed.document.assets.len(), before.assets.len() + 1);
        let texture = bound_texture(&changed.document, "normal_map");
        assert_eq!(
            environment::binding(&changed.document.editor_metadata, &texture)
                .unwrap()
                .asset_id,
            entry.id
        );
        let mut expected_material = before.assets["material"].clone();
        let AssetDocument::Material(MaterialDocument::Physical(value)) = &mut expected_material
        else {
            panic!()
        };
        value.data.textures.get_mut("normal_map").unwrap().asset = Some(texture);
        assert_eq!(
            changed.document.assets["material"], expected_material,
            "UV transform, explicit matrix and all parameters remain exact"
        );
        let saved_path = directory.0.join("scene.mythscene");
        let (saved, _) = workflow::save(changed.clone(), saved_path.clone())
            .await
            .unwrap();
        let (reopened, _) = workflow::open(saved_path).await.unwrap();
        assert_eq!(reopened.document.assets, saved.document.assets);
        assert_eq!(reopened.document.nodes, before.nodes);
        let applied = changed.document.clone();
        assert!(changed.undo());
        assert_eq!(changed.document, before);
        assert!(
            !changed.can_undo(),
            "resource and binding must not make two history entries"
        );
        assert!(changed.redo());
        assert_eq!(changed.document, applied);
    }

    #[tokio::test]
    async fn same_library_revision_is_reused_by_another_slot_without_duplicating_texture() {
        let directory = Directory::new();
        let original = session(&directory.0);
        let entry = add_texture(&directory.0, "data", TextureColorSpace::Linear);
        let resolved = library::resolve_entry(&directory.0, &entry.id, &entry.revision).unwrap();
        let (first, _) = bind_resolved_texture(
            original,
            resolved.clone(),
            "material",
            MaterialTextureSlot::NormalMap,
        )
        .await
        .unwrap();
        let original_texture = bound_texture(&first.document, "normal_map");
        let count = first.document.assets.len();
        let (second, _) = bind_resolved_texture(
            first,
            resolved,
            "material",
            MaterialTextureSlot::RoughnessMap,
        )
        .await
        .unwrap();
        assert_eq!(second.document.assets.len(), count);
        assert_eq!(
            bound_texture(&second.document, "roughness_map"),
            original_texture
        );
    }

    #[tokio::test]
    async fn invalid_encoding_slot_kind_or_broken_image_never_changes_active_scene() {
        let directory = Directory::new();
        let original = session(&directory.0);
        let before = original.document.clone();
        let entry = add_texture(&directory.0, "color", TextureColorSpace::Srgb);
        let resolved = library::resolve_entry(&directory.0, &entry.id, &entry.revision).unwrap();
        let error = bind_resolved_texture(
            original.clone(),
            resolved.clone(),
            "material",
            MaterialTextureSlot::NormalMap,
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("Linear"));
        assert!(
            bind_resolved_texture(
                original.clone(),
                resolved.clone(),
                "missing",
                MaterialTextureSlot::Map
            )
            .await
            .is_err()
        );
        let mut wrong_kind = resolved.clone();
        wrong_kind.entry.kind = LibraryKind::Environment;
        assert!(
            bind_resolved_texture(
                original.clone(),
                wrong_kind,
                "material",
                MaterialTextureSlot::Map
            )
            .await
            .is_err()
        );
        let mut unlit = original.clone();
        unlit.document.assets.insert(
            "material".into(),
            AssetDocument::Material(MaterialDocument::unlit([1.0; 4])),
        );
        assert!(
            bind_resolved_texture(unlit, resolved, "material", MaterialTextureSlot::NormalMap)
                .await
                .is_err()
        );
        let source = directory.0.join("broken.png");
        std::fs::write(&source, b"not an image").unwrap();
        let staged = library::stage_file(
            &directory.0,
            &source,
            LibraryKind::Texture,
            AssetMetadata {
                name: "Broken texture".into(),
                ..AssetMetadata::default()
            },
            TextureColorSpace::Srgb,
        )
        .unwrap();
        let id = staged.entry.id.clone();
        let catalog = staged.publish().unwrap();
        let entry = &catalog.entries[&id];
        let broken = library::resolve_entry(&directory.0, &entry.id, &entry.revision).unwrap();
        assert!(
            bind_resolved_texture(
                original.clone(),
                broken,
                "material",
                MaterialTextureSlot::Map
            )
            .await
            .is_err()
        );
        assert_eq!(original.document, before);
        assert!(!original.can_undo());
        assert!(library::resolve_entry(&directory.0, &entry.id, "old-revision").is_err());
    }

    #[tokio::test]
    async fn local_binding_is_portable_and_undo_retains_reusable_project_copy() {
        let directory = Directory::new();
        let project = directory.0.join("project");
        let local = directory.0.join("local");
        std::fs::create_dir(&project).unwrap();
        std::fs::create_dir(&local).unwrap();
        let entry = add_texture(&local, "shared-normal", TextureColorSpace::Linear);
        let bytes = std::fs::read(local.join("shared-normal.png")).unwrap();
        let mut locals = library::local::LocalLibraries::default();
        let registered = locals.register(&local, "Shared textures").unwrap();
        let resolved = super::super::asset_library::resolve_for_use(
            Some(&project),
            &LibrarySource::Local(registered.id.clone()),
            &locals,
            &entry.id,
            &entry.revision,
        )
        .unwrap();
        let adopted = resolved.entry.id.clone();
        let original = session(&project);
        let before = original.document.clone();
        let (changed, _) = bind_resolved_texture(
            original,
            resolved,
            "material",
            MaterialTextureSlot::NormalMap,
        )
        .await
        .unwrap();
        let id = bound_texture(&changed.document, "normal_map");
        let binding = environment::binding(&changed.document.editor_metadata, &id).unwrap();
        assert_eq!(binding.asset_id, adopted);
        assert_eq!(binding.origin.unwrap().library_id, registered.id);
        assert_eq!(
            std::fs::read(local.join("shared-normal.png")).unwrap(),
            bytes
        );
        let path = project.join("portable.mythscene");
        let (mut saved, _) = workflow::save(changed, path.clone()).await.unwrap();
        // Move only a verified child of our private temporary directory.
        assert_eq!(local.parent(), Some(directory.0.as_path()));
        std::fs::rename(&local, directory.0.join("local-offline")).unwrap();
        let (reopened, _) = workflow::open(path).await.unwrap();
        assert_eq!(bound_texture(&reopened.document, "normal_map"), id);
        assert!(saved.undo());
        assert_eq!(saved.document.nodes, before.nodes);
        assert_eq!(saved.document.assets, before.assets);
        assert!(
            library::read_catalog(&project)
                .unwrap()
                .entries
                .contains_key(&adopted)
        );
    }
}
