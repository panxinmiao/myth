use super::*;
use myth_scene_io::{AssetDocument, TextureColorSpace, TextureDocument};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let root =
            std::env::temp_dir().join(format!("myth-asset-lifecycle-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn project(&self) -> PathBuf {
        let project = self.0.join("project");
        fs::create_dir(&project).unwrap();
        project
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
                .starts_with("myth-asset-lifecycle-")
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn texture(project: &Path, source: &Path) -> LibraryEntry {
    fs::write(source, b"original source").unwrap();
    let staged = stage_file(
        project,
        source,
        LibraryKind::Texture,
        AssetMetadata {
            name: "Wood".into(),
            collection: "Furniture / Chairs".into(),
            ..Default::default()
        },
        TextureColorSpace::Srgb,
    )
    .unwrap();
    staged
        .publish()
        .unwrap()
        .entries
        .into_values()
        .next()
        .unwrap()
}

fn texture_document(uri: String) -> SceneDocument {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "wood-texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri,
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    document
}

#[test]
fn references_include_unsaved_document_saved_scene_and_retained_source() {
    let directory = Directory::new();
    let project = directory.project();
    let entry = texture(&project, &directory.0.join("wood.png"));
    let source = resolve_entry(&project, &entry.id, &entry.revision)
        .unwrap()
        .path;
    let document = texture_document(source.to_string_lossy().replace('\\', "/"));
    let mut context = ReferenceContext::new(&document, &project, None);
    let report = references(&project, &entry.id, &entry.revision, &context).unwrap();
    assert_eq!(report.usages.len(), 1);
    assert!(report.usages[0].location.contains("unsaved"));
    assert_eq!(report.usages[0].assets, ["wood-texture"]);
    assert!(report.unknowns.is_empty());
    assert!(
        trash_entry(&project, &entry.id, &entry.revision, &context)
            .unwrap_err()
            .contains("blocked")
    );
    let saved = project.join("another.mythscene");
    fs::write(&saved, document.to_json().unwrap()).unwrap();
    let empty = SceneDocument::new();
    context.current.document = &empty;
    let report = references(&project, &entry.id, &entry.revision, &context).unwrap();
    assert_eq!(report.usages.len(), 1);
    let saved = crate::project::assets::ordinary_path(fs::canonicalize(saved).unwrap());
    assert_eq!(report.usages[0].scene.as_deref(), Some(saved.as_path()));
    // A meshless model source remains a dependency without any scene nodes.
    let mut retained = SceneDocument::new();
    retained.editor_metadata.insert(
        "myth.editor.content-library.v1".into(),
        serde_json::json!({
            "models": {"model:old": {"name":"source", "anchor":null, "source":source, "roots":[]}},
            "folders": {}
        }),
    );
    context.retained.push(CurrentScene {
        document: &retained,
        asset_base: &project,
        path: None,
    });
    let report = references(&project, &entry.id, &entry.revision, &context).unwrap();
    assert_eq!(report.usages.len(), 2);
    assert!(
        report
            .usages
            .iter()
            .any(|usage| usage.assets.contains(&"model:old".into()))
    );
}

#[test]
fn broken_or_missing_registered_scenes_block_mutation() {
    let directory = Directory::new();
    let project = directory.project();
    let entry = texture(&project, &directory.0.join("wood.png"));
    let empty = SceneDocument::new();
    let mut context = ReferenceContext::new(&empty, &project, None);
    fs::write(project.join("broken.mythscene"), b"not a scene").unwrap();
    context.registered_scenes.push("missing.mythscene".into());
    let report = references(&project, &entry.id, &entry.revision, &context).unwrap();
    assert_eq!(report.unknowns.len(), 2);
    assert!(report.usages.is_empty());
    assert!(!report.is_clear());
    assert!(trash_entry(&project, &entry.id, &entry.revision, &context).is_err());
    assert!(
        read_catalog(&project)
            .unwrap()
            .entries
            .contains_key(&entry.id)
    );
}

#[test]
fn unsupported_import_metadata_is_unknown_instead_of_unused() {
    let directory = Directory::new();
    let project = directory.project();
    let entry = texture(&project, &directory.0.join("wood.png"));
    let mut document = SceneDocument::new();
    document.editor_metadata.insert(
        "myth.reimport.v1".into(),
        serde_json::json!({
            "node": {"version":99,"source":"anything","root":"node"}
        }),
    );
    let context = ReferenceContext::new(&document, &project, None);
    let report = references(&project, &entry.id, &entry.revision, &context).unwrap();
    assert_eq!(report.unknowns.len(), 1);
    assert!(trash_entry(&project, &entry.id, &entry.revision, &context).is_err());
}

#[test]
fn trash_and_restore_keep_id_payload_and_external_source_intact() {
    let directory = Directory::new();
    let project = directory.project();
    let external = directory.0.join("wood.png");
    let entry = texture(&project, &external);
    let source = resolve_entry(&project, &entry.id, &entry.revision)
        .unwrap()
        .path;
    let empty = SceneDocument::new();
    let context = ReferenceContext::new(&empty, &project, None);
    let (catalog, record) = trash_entry(&project, &entry.id, &entry.revision, &context).unwrap();
    assert!(catalog.entries.is_empty());
    assert_eq!(list_trash(&project).unwrap().len(), 1);
    assert_eq!(fs::read(&source).unwrap(), b"original source");
    assert_eq!(fs::read(&external).unwrap(), b"original source");
    let restored = restore_entry(&project, &record.trash_id).unwrap();
    assert_eq!(restored.entries[&entry.id], entry);
    assert!(list_trash(&project).unwrap().is_empty());
    assert!(restore_entry(&project, &record.trash_id).is_err());
    let (_, again) = trash_entry(&project, &entry.id, &entry.revision, &context).unwrap();
    let trash = list_trash(&project).unwrap();
    assert_eq!(trash.len(), 1);
    assert_eq!(trash[0].trash_id, again.trash_id);
    assert!(
        restore_entry(&project, &record.trash_id).is_err(),
        "an older trash selection must not restore over newer metadata"
    );
}

#[test]
fn replacement_appends_version_and_keeps_old_uris_for_undo_and_recovery() {
    let directory = Directory::new();
    let project = directory.project();
    let entry = texture(&project, &directory.0.join("wood.png"));
    let old_path = resolve_entry(&project, &entry.id, &entry.revision)
        .unwrap()
        .path;
    let replacement = directory.0.join("wood-new.png");
    fs::write(&replacement, b"replacement source").unwrap();
    let empty = SceneDocument::new();
    let context = ReferenceContext::new(&empty, &project, None);
    let staged =
        stage_replacement_file(&project, &entry.id, &entry.revision, &replacement).unwrap();
    assert_eq!(staged.entry().id, entry.id);
    assert_eq!(fs::read(staged.path()).unwrap(), b"replacement source");
    let catalog = staged.publish(&context).unwrap();
    let updated = &catalog.entries[&entry.id];
    assert_eq!(updated.metadata, entry.metadata);
    assert_ne!(updated.revision, entry.revision);
    assert!(updated.source.starts_with("versions/"));
    let new_path = resolve_entry(&project, &entry.id, &updated.revision)
        .unwrap()
        .path;
    assert_ne!(new_path, old_path);
    assert_eq!(fs::read(&new_path).unwrap(), b"replacement source");
    assert_eq!(fs::read(&old_path).unwrap(), b"original source");
    assert_eq!(fs::read(&replacement).unwrap(), b"replacement source");
    // The current catalog revision still recognizes a scene using an old payload.
    let old_scene = texture_document(old_path.to_string_lossy().replace('\\', "/"));
    let report = references(
        &project,
        &entry.id,
        &updated.revision,
        &ReferenceContext::new(&old_scene, &project, None),
    )
    .unwrap();
    assert_eq!(report.usages.len(), 1);
}

#[test]
fn references_added_during_loading_and_changed_staging_leave_original_registered() {
    let directory = Directory::new();
    let project = directory.project();
    let entry = texture(&project, &directory.0.join("wood.png"));
    let old_path = resolve_entry(&project, &entry.id, &entry.revision)
        .unwrap()
        .path;
    let replacement = directory.0.join("replacement.png");
    fs::write(&replacement, b"replacement").unwrap();
    let staged =
        stage_replacement_file(&project, &entry.id, &entry.revision, &replacement).unwrap();
    let used = texture_document(old_path.to_string_lossy().replace('\\', "/"));
    assert!(
        staged
            .publish(&ReferenceContext::new(&used, &project, None))
            .unwrap_err()
            .contains("blocked")
    );
    let staged =
        stage_replacement_file(&project, &entry.id, &entry.revision, &replacement).unwrap();
    fs::write(staged.path(), b"tampered").unwrap();
    assert!(
        staged
            .publish(&ReferenceContext::new(
                &SceneDocument::new(),
                &project,
                None
            ))
            .is_err()
    );
    assert_eq!(read_catalog(&project).unwrap().entries[&entry.id], entry);
    assert_eq!(fs::read(old_path).unwrap(), b"original source");
}

#[test]
fn replacement_never_discards_concurrent_catalog_edits() {
    let directory = Directory::new();
    let project = directory.project();
    let entry = texture(&project, &directory.0.join("wood.png"));
    let replacement = directory.0.join("replacement.png");
    fs::write(&replacement, b"replacement").unwrap();
    let staged =
        stage_replacement_file(&project, &entry.id, &entry.revision, &replacement).unwrap();
    let mut metadata = entry.metadata.clone();
    metadata.name = "Renamed".into();
    let changed = update_metadata(&project, &entry.id, &entry.revision, metadata).unwrap();
    assert!(
        staged
            .publish(&ReferenceContext::new(
                &SceneDocument::new(),
                &project,
                None
            ))
            .is_err()
    );
    assert_eq!(read_catalog(&project).unwrap(), changed);
}

#[test]
fn collection_rename_preserves_ids_and_files_without_matching_similar_prefixes() {
    let directory = Directory::new();
    let project = directory.project();
    let first = texture(&project, &directory.0.join("wood.png"));
    let source = directory.0.join("other.png");
    fs::write(&source, b"other").unwrap();
    let mut second = stage_file(
        &project,
        &source,
        LibraryKind::Texture,
        AssetMetadata {
            name: "Other".into(),
            collection: "FurnitureExtra".into(),
            ..Default::default()
        },
        TextureColorSpace::Srgb,
    )
    .unwrap();
    second.entry.facts.nodes = 1;
    let before = second.publish().unwrap();
    let after = rename_collection(&project, "Furniture", "Interiors").unwrap();
    assert_eq!(
        after.entries.keys().collect::<Vec<_>>(),
        before.entries.keys().collect::<Vec<_>>()
    );
    assert_eq!(
        after.entries[&first.id].metadata.collection,
        "Interiors / Chairs"
    );
    for (id, old) in &before.entries {
        let new = &after.entries[id];
        assert_eq!(new.source, old.source);
        assert_eq!(new.files, old.files);
        if old.metadata.collection == "FurnitureExtra" {
            assert_eq!(new, old);
        }
    }
}
