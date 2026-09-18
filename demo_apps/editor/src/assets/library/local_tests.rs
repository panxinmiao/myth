use super::*;
use crate::assets::library::{AssetMetadata, LibraryKind};
use myth_scene_io::{
    AssetDocument, MaterialDocument, SceneDocument, TextureColorSpace, TextureDocument,
    TextureSlotDocument,
};

struct TestDirectory(PathBuf);
impl TestDirectory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-local-library-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn directory(&self, name: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir(&path).unwrap();
        path
    }
}
impl Drop for TestDirectory {
    fn drop(&mut self) {
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-local-library-")
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn metadata(name: &str) -> AssetMetadata {
    AssetMetadata {
        name: name.into(),
        ..Default::default()
    }
}

fn image(library: &LocalLibrary, source: &Path) -> storage::LibraryEntry {
    let staged = storage::stage_file(
        &library.root,
        source,
        LibraryKind::Texture,
        metadata("Wood"),
        TextureColorSpace::Srgb,
    )
    .unwrap();
    let id = staged.entry.id.clone();
    staged.publish().unwrap().entries.remove(&id).unwrap()
}

#[test]
fn registrations_persist_identity_and_retain_offline_roots() {
    let test = TestDirectory::new();
    let path = test.0.join("preferences/config/asset-libraries.json");
    assert_eq!(load(&path).unwrap(), LocalLibraries::default());
    assert!(!path.parent().unwrap().exists());
    let root = test.directory("library");
    let mut settings = LocalLibraries::default();
    let first = settings.register(&root, "Shared assets").unwrap();
    assert_eq!(settings.register(&root, "Duplicate").unwrap(), first);
    assert_eq!(settings.libraries.len(), 1);
    save(&path, &settings).unwrap();
    assert_eq!(load(&path).unwrap(), settings);
    let moved = test.0.join("moved");
    fs::rename(&root, &moved).unwrap();
    assert_eq!(load(&path).unwrap(), settings);
    settings.relocate(&first.id, &moved).unwrap();
    save(&path, &settings).unwrap();
    assert_eq!(load(&path).unwrap().get(&first.id).unwrap().root, moved);
    assert!(settings.unregister(&first.id));
    assert!(!settings.unregister(&first.id));
    save(&path, &settings).unwrap();
    assert!(moved.is_dir());
    assert!(load(&path).unwrap().libraries.is_empty());
}

#[test]
fn malformed_or_future_preferences_are_never_replaced() {
    let test = TestDirectory::new();
    let path = test.0.join("asset-libraries.json");
    for bytes in [
        b"not json".as_slice(),
        br#"{"version":2,"libraries":[],"future":true}"#,
    ] {
        fs::write(&path, bytes).unwrap();
        assert!(load(&path).is_err());
        assert!(save(&path, &LocalLibraries::default()).is_err());
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }
    assert!(preference_path("windows", |_| Some("relative".into())).is_err());
    let expected = test.0.join("MythEditor/asset-libraries.json");
    assert_eq!(
        preference_path("windows", |key| (key == "LOCALAPPDATA")
            .then(|| test.0.clone().into_os_string()))
        .unwrap(),
        expected
    );
}

#[test]
fn adoption_copies_gltf_dependency_closure_and_survives_source_removal() {
    let test = TestDirectory::new();
    let shared = test.directory("shared");
    let source = test.directory("source");
    let project = test.directory("project");
    let library = LocalLibraries::default()
        .register(&shared, "Props")
        .unwrap();
    fs::create_dir(source.join("textures")).unwrap();
    fs::write(source.join("mesh.bin"), [1, 2, 3, 4]).unwrap();
    fs::write(source.join("textures/color.png"), b"texture").unwrap();
    let model = source.join("chair.gltf");
    fs::write(&model, br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}],"images":[{"uri":"textures/color.png"}]}"#).unwrap();
    let mut stage = storage::stage_file(
        &shared,
        &model,
        LibraryKind::Model,
        metadata("Chair"),
        TextureColorSpace::Srgb,
    )
    .unwrap();
    stage.entry.facts.nodes = 3;
    let entry = stage
        .publish()
        .unwrap()
        .entries
        .into_values()
        .next()
        .unwrap();
    let copied = adopt_entry(&project, &library, &entry.id, &entry.revision).unwrap();
    assert_ne!(copied.entry.id, entry.id);
    assert_eq!(copied.entry.files, entry.files);
    assert_eq!(copied.entry.facts.nodes, 3);
    assert_eq!(
        copied.entry.origin,
        Some(LibraryOrigin {
            library_id: library.id.clone(),
            asset_id: entry.id.clone(),
            revision: entry.revision.clone()
        })
    );
    fs::rename(&shared, test.0.join("offline-shared")).unwrap();
    fs::rename(&source, test.0.join("offline-source")).unwrap();
    let reused = adopt_entry(&project, &library, &entry.id, &entry.revision).unwrap();
    assert_eq!(reused.entry.id, copied.entry.id);
    assert_eq!(
        fs::read(reused.path.parent().unwrap().join("mesh.bin")).unwrap(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        fs::read(reused.path.parent().unwrap().join("textures/color.png")).unwrap(),
        b"texture"
    );
    let moved = test.0.join("moved-project");
    fs::rename(&project, &moved).unwrap();
    assert!(storage::resolve_entry(&moved, &copied.entry.id, &copied.entry.revision).is_ok());
    assert_eq!(storage::read_catalog(&moved).unwrap().entries.len(), 1);
}

#[test]
fn source_revisions_are_pinned_and_new_versions_do_not_replace_old_copies() {
    let test = TestDirectory::new();
    let shared = test.directory("shared");
    let project = test.directory("project");
    let library = LocalLibraries::default()
        .register(&shared, "Materials")
        .unwrap();
    let source = test.0.join("wood.png");
    fs::write(&source, b"wood texture").unwrap();
    let entry = image(&library, &source);
    let first = adopt_entry(&project, &library, &entry.id, &entry.revision).unwrap();
    let new_catalog =
        storage::update_metadata(&shared, &entry.id, &entry.revision, metadata("Oak")).unwrap();
    let changed = &new_catalog.entries[&entry.id];
    assert_ne!(entry.revision, changed.revision);
    let second = adopt_entry(&project, &library, &changed.id, &changed.revision).unwrap();
    assert_ne!(first.entry.id, second.entry.id);
    assert_eq!(first.entry.metadata.name, "Wood");
    assert_eq!(second.entry.metadata.name, "Oak");
    assert_eq!(
        adopt_entry(&project, &library, &entry.id, &entry.revision)
            .unwrap()
            .entry
            .id,
        first.entry.id
    );
    assert_eq!(storage::read_catalog(&project).unwrap().entries.len(), 2);
    let empty_project = test.directory("empty-project");
    assert!(adopt_entry(&empty_project, &library, &entry.id, &entry.revision).is_err());
    assert!(
        storage::read_catalog(&empty_project)
            .unwrap()
            .entries
            .is_empty()
    );
}

#[test]
fn deferred_adoption_changes_neither_catalog_until_published() {
    let test = TestDirectory::new();
    let shared = test.directory("shared");
    let project = test.directory("project");
    let library = LocalLibraries::default()
        .register(&shared, "Textures")
        .unwrap();
    let source = test.0.join("wood.png");
    fs::write(&source, b"wood").unwrap();
    let entry = image(&library, &source);
    let candidate = stage_adoption(&project, &library, &entry.id, &entry.revision).unwrap();
    let path = candidate.resolved().path;
    assert!(path.is_file());
    assert!(storage::read_catalog(&project).unwrap().entries.is_empty());
    drop(candidate);
    assert!(!path.exists());
    let candidate = stage_adoption(&project, &library, &entry.id, &entry.revision).unwrap();
    let resolved = candidate.resolved();
    let published = candidate.publish().unwrap();
    assert_eq!(resolved.entry, published.entry);
    assert_ne!(resolved.path, published.path);
    assert!(!resolved.path.exists());
    assert_eq!(fs::read(published.path).unwrap(), b"wood");
}

#[test]
fn adopted_material_bundles_preserve_relative_dependency_paths() {
    let test = TestDirectory::new();
    let shared = test.directory("shared");
    let project = test.directory("project");
    let library = LocalLibraries::default()
        .register(&shared, "Materials")
        .unwrap();
    fs::write(test.0.join("wood.png"), b"wood").unwrap();
    let mut material = myth_scene_io::PhysicalMaterialDocument::default();
    material.data.textures.insert(
        "map".into(),
        TextureSlotDocument {
            asset: Some("texture".into()),
            ..Default::default()
        },
    );
    let mut scene = SceneDocument::new();
    scene.assets.insert(
        "material".into(),
        AssetDocument::Material(MaterialDocument::Physical(Box::new(material))),
    );
    scene.assets.insert(
        "texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "wood.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    let entry = storage::stage_bundle(&shared, &scene, &test.0, "material", metadata("Wood"))
        .unwrap()
        .publish()
        .unwrap()
        .entries
        .into_values()
        .next()
        .unwrap();
    let adopted = adopt_entry(&project, &library, &entry.id, &entry.revision).unwrap();
    assert_eq!(adopted.entry.files, entry.files);
    assert_eq!(adopted.entry.root_asset.as_deref(), Some("material"));
    let scene = SceneDocument::read_from_file(&adopted.path).unwrap();
    let AssetDocument::Texture(TextureDocument::Image { uri, .. }) = &scene.assets["texture"]
    else {
        panic!("image")
    };
    assert_eq!(
        fs::read(adopted.path.parent().unwrap().join(uri)).unwrap(),
        b"wood"
    );
}

#[test]
fn tampered_shared_or_adopted_files_are_not_reused() {
    let test = TestDirectory::new();
    let shared = test.directory("shared");
    let project = test.directory("project");
    let library = LocalLibraries::default()
        .register(&shared, "Textures")
        .unwrap();
    let source = test.0.join("wood.png");
    fs::write(&source, b"wood").unwrap();
    let entry = image(&library, &source);
    let adopted = adopt_entry(&project, &library, &entry.id, &entry.revision).unwrap();
    fs::write(adopted.path, b"bad!").unwrap();
    assert!(adopt_entry(&project, &library, &entry.id, &entry.revision).is_err());
    let resolved = storage::resolve_entry(&shared, &entry.id, &entry.revision).unwrap();
    fs::write(resolved.path, b"bad!").unwrap();
    let empty = test.directory("empty");
    assert!(adopt_entry(&empty, &library, &entry.id, &entry.revision).is_err());
    assert!(storage::read_catalog(&empty).unwrap().entries.is_empty());
}

#[test]
fn adding_optional_origin_keeps_legacy_entry_revision_and_json_unchanged() {
    use sha2::{Digest, Sha256};
    let test = TestDirectory::new();
    let library = LocalLibraries::default()
        .register(&test.0, "Textures")
        .unwrap();
    let source = test.0.join("wood.png");
    fs::write(&source, b"wood").unwrap();
    let entry = image(&library, &source);
    assert!(entry.origin.is_none());
    let encoded = serde_json::to_string(&entry).unwrap();
    assert!(!encoded.contains("origin"));
    let mut legacy = entry.clone();
    legacy.revision.clear();
    assert_eq!(
        entry.revision,
        format!("{:x}", Sha256::digest(serde_json::to_vec(&legacy).unwrap()))
    );
    let restored: storage::LibraryEntry = serde_json::from_str(&encoded).unwrap();
    assert_eq!(restored, entry);
}

#[test]
fn concurrent_catalog_change_aborts_staged_adoption_without_losing_other_assets() {
    let test = TestDirectory::new();
    let shared = test.directory("shared");
    let project = test.directory("project");
    let library = LocalLibraries::default()
        .register(&shared, "Textures")
        .unwrap();
    let source = test.0.join("wood.png");
    fs::write(&source, b"wood").unwrap();
    let entry = image(&library, &source);
    let candidate = stage_adoption(&project, &library, &entry.id, &entry.revision).unwrap();
    let staged_path = candidate.resolved().path;
    let project_library = LocalLibrary {
        id: uuid::Uuid::new_v4().to_string(),
        name: "Project".into(),
        root: project.clone(),
    };
    let concurrent = image(&project_library, &source);
    assert!(candidate.publish().is_err());
    assert!(!staged_path.exists());
    let catalog = storage::read_catalog(&project).unwrap();
    assert_eq!(catalog.entries.len(), 1);
    assert_eq!(catalog.entries[&concurrent.id], concurrent);
    assert!(adopt_entry(&project, &library, &entry.id, &entry.revision).is_ok());
    assert_eq!(storage::read_catalog(&project).unwrap().entries.len(), 2);
}

#[test]
fn library_identity_prevents_cross_library_deduplication() {
    let test = TestDirectory::new();
    let shared = test.directory("shared");
    let project = test.directory("project");
    let library = LocalLibraries::default()
        .register(&shared, "Textures")
        .unwrap();
    let source = test.0.join("wood.png");
    fs::write(&source, b"wood").unwrap();
    let entry = image(&library, &source);
    let first = adopt_entry(&project, &library, &entry.id, &entry.revision).unwrap();
    // The same manifest can belong to a copied/independently registered library.
    let other = LocalLibrary {
        id: uuid::Uuid::new_v4().to_string(),
        ..library
    };
    let second = adopt_entry(&project, &other, &entry.id, &entry.revision).unwrap();
    assert_ne!(first.entry.id, second.entry.id);
    assert_ne!(first.entry.origin, second.entry.origin);
    assert_eq!(storage::read_catalog(&project).unwrap().entries.len(), 2);
}

#[test]
fn source_symlink_is_never_followed_during_adoption() {
    let test = TestDirectory::new();
    let shared = test.directory("shared");
    let project = test.directory("project");
    let library = LocalLibraries::default()
        .register(&shared, "Textures")
        .unwrap();
    let source = test.0.join("wood.png");
    fs::write(&source, b"wood").unwrap();
    let entry = image(&library, &source);
    let resolved = storage::resolve_entry(&shared, &entry.id, &entry.revision).unwrap();
    fs::remove_file(&resolved.path).unwrap();
    #[cfg(windows)]
    let linked = std::os::windows::fs::symlink_file(&source, &resolved.path);
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(&source, &resolved.path);
    // Windows hosts without Developer Mode cannot create links for this test.
    if let Err(error) = linked {
        assert!(
            error.kind() == std::io::ErrorKind::PermissionDenied
                || (cfg!(windows) && error.raw_os_error() == Some(1314)),
            "{error}"
        );
        return;
    }
    assert!(adopt_entry(&project, &library, &entry.id, &entry.revision).is_err());
    assert!(storage::read_catalog(&project).unwrap().entries.is_empty());
    assert_eq!(fs::read(source).unwrap(), b"wood");
}
