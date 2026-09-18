use super::*;
use myth_scene_io::{TextureDocument, TextureSlotDocument};

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-library-storage-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-library-storage-")
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn metadata(name: &str) -> AssetMetadata {
    AssetMetadata {
        name: name.into(),
        collection: "Furniture".into(),
        description: "A reusable local asset".into(),
        tags: vec!["indoor".into()],
    }
}

fn model_file(directory: &Path, name: &str, dependencies: &[&str]) -> PathBuf {
    let path = directory.join(name);
    let buffers: Vec<_> = dependencies
        .iter()
        .map(|uri| serde_json::json!({ "uri": uri, "byteLength": 4 }))
        .collect();
    let bytes =
        serde_json::to_vec(&serde_json::json!({"asset":{"version":"2.0"},"buffers":buffers}))
            .unwrap();
    fs::write(&path, bytes).unwrap();
    path
}

fn image_stage(project: &Path, source: &Path, name: &str) -> StagedEntry {
    stage_file(
        project,
        source,
        LibraryKind::Texture,
        metadata(name),
        TextureColorSpace::Srgb,
    )
    .unwrap()
}

fn only_entry(catalog: &LibraryCatalog) -> &LibraryEntry {
    catalog.entries.values().next().unwrap()
}

#[test]
fn missing_catalog_is_read_only_and_unsupported_versions_are_preserved() {
    let test = TestDirectory::new();
    assert_eq!(read_catalog(&test.0).unwrap(), LibraryCatalog::default());
    assert_eq!(fs::read_dir(&test.0).unwrap().count(), 0);
    let store = store_directory(&test.0, true).unwrap().unwrap();
    let path = store.join("index.json");
    let future = br#"{"version":2,"revision":12,"entries":{}}"#;
    fs::write(&path, future).unwrap();
    assert!(read_catalog(&test.0).unwrap_err().contains("unsupported"));
    assert_eq!(fs::read(&path).unwrap(), future);
    fs::write(&path, br#"{"models":{}}"#).unwrap();
    assert!(
        read_catalog(&test.0)
            .unwrap_err()
            .contains("Invalid catalog JSON")
    );
}

#[test]
fn staged_copy_is_independent_and_final_facts_are_versioned() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.0.join("wood.png");
    fs::write(&source, b"source texture bytes").unwrap();
    let mut staged = image_stage(&project, &source, "Wood");
    let initial_revision = staged.entry.revision.clone();
    staged.entry.facts.bounds = Some([[-1.0; 3], [1.0; 3]]);
    staged.entry.facts.materials = 2;
    fs::write(&source, b"new source bytes").unwrap();
    assert_eq!(fs::read(staged.path()).unwrap(), b"source texture bytes");
    let catalog = staged.publish().unwrap();
    let entry = only_entry(&catalog);
    assert_ne!(entry.revision, initial_revision);
    assert_eq!(catalog.revision, 1);
    assert_eq!(fs::read(&source).unwrap(), b"new source bytes");
    let resolved = resolve_entry(&project, &entry.id, &entry.revision).unwrap();
    assert_eq!(fs::read(&resolved.path).unwrap(), b"source texture bytes");
    assert_eq!(resolved.entry.facts.materials, 2);
    let moved = test.0.join("moved-project");
    fs::rename(&project, &moved).unwrap();
    fs::remove_file(&source).unwrap();
    let moved_entry = resolve_entry(&moved, &entry.id, &entry.revision).unwrap();
    assert_eq!(fs::read(moved_entry.path).unwrap(), b"source texture bytes");
}

#[test]
fn concurrent_publication_and_stale_metadata_never_discard_other_changes() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.0.join("wood.png");
    fs::write(&source, b"image").unwrap();
    let first = image_stage(&project, &source, "First");
    let second = image_stage(&project, &source, "Second");
    let second_path = second.root.clone();
    let original = first.publish().unwrap();
    assert!(
        second
            .publish()
            .unwrap_err()
            .contains("changed during import")
    );
    assert!(!second_path.exists());
    assert_eq!(read_catalog(&project).unwrap(), original);
    let entry = only_entry(&original);
    let updated =
        update_metadata(&project, &entry.id, &entry.revision, metadata("Renamed")).unwrap();
    assert_eq!(updated.revision, 2);
    assert_ne!(only_entry(&updated).revision, entry.revision);
    assert!(
        update_metadata(
            &project,
            &entry.id,
            &entry.revision,
            metadata("Stale rename")
        )
        .unwrap_err()
        .contains("changed since")
    );
    assert!(
        resolve_entry(&project, &entry.id, &entry.revision)
            .unwrap_err()
            .contains("changed since")
    );
    assert_eq!(read_catalog(&project).unwrap(), updated);
}

#[test]
fn gltf_dependency_closure_survives_removing_the_original_directory() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.directory("source");
    fs::create_dir(source.join("textures")).unwrap();
    fs::write(source.join("geometry.bin"), [1, 2, 3, 4]).unwrap();
    fs::write(source.join("textures/color.png"), b"image").unwrap();
    let json = serde_json::json!({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"geometry.bin","byteLength":4},{"uri":"data:application/octet-stream;base64,AAAAAA==","byteLength":4}],
        "images":[{"uri":"textures/color.png"},{"uri":"data:image/png;base64,AAAA"}]
    });
    let path = source.join("chair.gltf");
    fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    let staged = stage_file(
        &project,
        &path,
        LibraryKind::Model,
        metadata("Chair"),
        TextureColorSpace::Srgb,
    )
    .unwrap();
    assert_eq!(staged.entry.files.len(), 3);
    let catalog = staged.publish().unwrap();
    // Rename the explicitly owned test folder rather than touching its files.
    fs::rename(&source, test.0.join("unavailable-source")).unwrap();
    let entry = only_entry(&catalog);
    let resolved = resolve_entry(&project, &entry.id, &entry.revision).unwrap();
    assert_eq!(model_dependencies(&resolved.path).unwrap().len(), 2);
    assert_eq!(
        fs::read(resolved.path.parent().unwrap().join("geometry.bin")).unwrap(),
        [1, 2, 3, 4]
    );
}

#[test]
fn glb_external_images_are_copied_and_malformed_chunks_fail_before_publish() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.directory("source");
    fs::write(source.join("image.png"), b"image").unwrap();
    let mut json = serde_json::to_vec(
        &serde_json::json!({"asset":{"version":"2.0"},"images":[{"uri":"image.png"}]}),
    )
    .unwrap();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let mut glb = Vec::new();
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2_u32.to_le_bytes());
    glb.extend_from_slice(&u32::try_from(20 + json.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&u32::try_from(json.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json);
    let path = source.join("chair.glb");
    fs::write(&path, &glb).unwrap();
    let staged = stage_file(
        &project,
        &path,
        LibraryKind::Model,
        metadata("Chair"),
        TextureColorSpace::Srgb,
    )
    .unwrap();
    assert_eq!(staged.entry.files.len(), 2);
    drop(staged);
    glb[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    fs::write(&path, glb).unwrap();
    assert!(
        stage_file(
            &project,
            &path,
            LibraryKind::Model,
            metadata("Broken"),
            TextureColorSpace::Srgb
        )
        .is_err()
    );
    assert!(read_catalog(&project).unwrap().entries.is_empty());
}

#[test]
fn invalid_dependency_paths_and_missing_files_leave_no_partial_asset() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.directory("source");
    for uri in [
        "../outside.bin",
        "https://example.com/a.bin",
        "file:///C:/a.bin",
        "C:/a.bin",
        "/a.bin",
        "\\\\host\\a.bin",
        "missing.bin",
        "images/../../outside.bin",
        "CON.bin",
    ] {
        let model = model_file(&source, "bad.gltf", &[uri]);
        assert!(
            stage_file(
                &project,
                &model,
                LibraryKind::Model,
                metadata("Bad"),
                TextureColorSpace::Srgb
            )
            .is_err(),
            "{uri}"
        );
        assert!(read_catalog(&project).unwrap().entries.is_empty());
        let store = project.join("assets/library");
        assert!(!fs::read_dir(store).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".staging-")
        }));
    }
}

#[test]
fn forged_manifest_cannot_omit_a_gltf_dependency_even_with_updated_hashes() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.directory("source");
    fs::write(source.join("data.bin"), [0; 4]).unwrap();
    let model = model_file(&source, "scene.gltf", &["data.bin"]);
    let staged = stage_file(
        &project,
        &model,
        LibraryKind::Model,
        metadata("Scene"),
        TextureColorSpace::Srgb,
    )
    .unwrap();
    let mut catalog = staged.publish().unwrap();
    let entry = catalog.entries.values_mut().next().unwrap();
    entry.files.retain(|f| !f.path.ends_with("data.bin"));
    entry.revision = revision(entry).unwrap();
    let id = entry.id.clone();
    let rev = entry.revision.clone();
    fs::write(
        project.join("assets/library/index.json"),
        catalog_bytes(&catalog).unwrap(),
    )
    .unwrap();
    assert!(
        resolve_entry(&project, &id, &rev)
            .unwrap_err()
            .contains("not declared")
    );
}

#[test]
fn resource_tampering_and_invalid_published_facts_are_rejected() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.0.join("wood.png");
    fs::write(&source, b"image").unwrap();
    let mut invalid = image_stage(&project, &source, "Invalid");
    invalid.entry.facts.bounds = Some([[f32::NAN; 3], [1.0; 3]]);
    assert!(invalid.publish().is_err());
    assert!(read_catalog(&project).unwrap().entries.is_empty());
    let catalog = image_stage(&project, &source, "Wood").publish().unwrap();
    let entry = only_entry(&catalog);
    let resolved = resolve_entry(&project, &entry.id, &entry.revision).unwrap();
    fs::write(resolved.path, b"other").unwrap();
    assert!(
        resolve_entry(&project, &entry.id, &entry.revision)
            .unwrap_err()
            .contains("corrupt")
    );
}

#[test]
fn same_names_are_isolated_and_dependency_changes_change_revision() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.directory("source");
    let buffer = source.join("data.bin");
    fs::write(&buffer, [1; 4]).unwrap();
    let model = model_file(&source, "scene.gltf", &["data.bin"]);
    let first = stage_file(
        &project,
        &model,
        LibraryKind::Model,
        metadata("Same name"),
        TextureColorSpace::Srgb,
    )
    .unwrap()
    .publish()
    .unwrap();
    let first_entry = only_entry(&first);
    fs::write(&buffer, [2; 4]).unwrap();
    let second = stage_file(
        &project,
        &model,
        LibraryKind::Model,
        metadata("Same name"),
        TextureColorSpace::Srgb,
    )
    .unwrap();
    assert_ne!(second.entry.id, first_entry.id);
    assert_ne!(
        second
            .entry
            .files
            .iter()
            .find(|f| f.path.ends_with("data.bin"))
            .unwrap()
            .sha256,
        first_entry
            .files
            .iter()
            .find(|f| f.path.ends_with("data.bin"))
            .unwrap()
            .sha256
    );
    assert_eq!(second.publish().unwrap().entries.len(), 2);
    let first_path = resolve_entry(&project, &first_entry.id, &first_entry.revision)
        .unwrap()
        .path;
    assert_eq!(
        fs::read(first_path.parent().unwrap().join("data.bin")).unwrap(),
        [1; 4]
    );
}

#[test]
fn material_bundle_has_only_required_assets_and_owned_files() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.directory("source");
    fs::write(source.join("wood.png"), b"image").unwrap();
    let mut material = myth_scene_io::PhysicalMaterialDocument::default();
    material.data.textures.insert(
        "map".into(),
        TextureSlotDocument {
            asset: Some("color".into()),
            ..Default::default()
        },
    );
    let mut document = SceneDocument::new();
    document.assets.insert(
        "wood".into(),
        AssetDocument::Material(MaterialDocument::Physical(Box::new(material))),
    );
    document.assets.insert(
        "color".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "wood.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    document.assets.insert(
        "unrelated".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "missing.png".into(),
            color_space: TextureColorSpace::Linear,
            mipmaps: false,
        }),
    );
    let staged = stage_bundle(
        &project,
        &document,
        &source,
        "wood",
        metadata("Wood material"),
    )
    .unwrap();
    assert_eq!(staged.entry.root_asset.as_deref(), Some("wood"));
    let bundle = SceneDocument::read_from_file(staged.path()).unwrap();
    assert!(bundle.nodes.is_empty());
    assert_eq!(bundle.assets.len(), 2);
    let AssetDocument::Texture(TextureDocument::Image { uri, .. }) = &bundle.assets["color"] else {
        panic!("image dependency")
    };
    let copied = staged.path().parent().unwrap().join(uri);
    assert_eq!(fs::read(copied).unwrap(), b"image");
    let catalog = staged.publish().unwrap();
    let entry = only_entry(&catalog);
    assert_eq!(entry.files.len(), 2);
    assert_eq!(entry.kind, LibraryKind::Material);
    assert!(resolve_entry(&project, &entry.id, &entry.revision).is_ok());
    assert_eq!(document.assets.len(), 3);
}

#[test]
fn catalog_os_lock_prevents_competing_publishers_and_survives_lockfile_reuse() {
    let test = TestDirectory::new();
    let store = store_directory(&test.0, true).unwrap().unwrap();
    let first = CatalogLock::acquire(&store).unwrap();
    assert!(CatalogLock::acquire(&store).is_err());
    drop(first);
    assert!(CatalogLock::acquire(&store).is_ok());
}

#[test]
fn library_and_source_links_are_not_followed() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let source = test.0.join("source.png");
    fs::write(&source, b"image").unwrap();
    let link = test.0.join("linked.png");
    #[cfg(windows)]
    let created = std::os::windows::fs::symlink_file(&source, &link);
    #[cfg(unix)]
    let created = std::os::unix::fs::symlink(&source, &link);
    #[cfg(not(any(windows, unix)))]
    let created: std::io::Result<()> = Err(std::io::ErrorKind::Unsupported.into());
    // Windows may withhold symlink privilege outside developer mode.
    if created.is_ok() {
        let Err(detail) = stage_file(
            &project,
            &link,
            LibraryKind::Texture,
            metadata("Linked"),
            TextureColorSpace::Srgb,
        ) else {
            panic!("expected linked source rejection")
        };
        assert!(detail.contains("Links"));
    }

    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::symlink;

        // This guard owns only the UUID-named directory created below. It also
        // cleans the genuine RED path where stage_file rejects a system alias.
        struct AliasDirectory(PathBuf);
        impl Drop for AliasDirectory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let temporary = fs::canonicalize(std::env::temp_dir()).unwrap();
        let mut parents = vec![("/tmp", "/private/tmp", PathBuf::from("/tmp"))];
        if let Ok(suffix) = temporary.strip_prefix("/private/var") {
            parents.push(("/var", "/private/var", Path::new("/var").join(suffix)));
        } else {
            eprintln!(
                "E06_LIBRARY_ALIAS_SKIPPED parent=/var reason=temp_directory_outside_private_var"
            );
        }
        let mut completed = 0;
        for (system_alias, system_target, parent) in parents {
            // Observe the OS-created link itself; never fabricate a substitute.
            let actual = fs::read_link(system_alias)
                .expect("E06_LIBRARY_ALIAS_SETUP_FAILURE: expected actual macOS system alias");
            assert_eq!(Path::new("/").join(actual), Path::new(system_target));
            let root = parent.join(format!("myth-library-alias-{}", uuid::Uuid::new_v4()));
            fs::create_dir(&root).unwrap();
            let owned = AliasDirectory(root);
            let project = owned.0.join("project");
            fs::create_dir(&project).unwrap();
            let source = owned.0.join("source.png");
            fs::write(&source, b"image").unwrap();
            let canonical_source = fs::canonicalize(&source).unwrap();
            assert!(canonical_source.starts_with(system_target));
            assert_ne!(source, canonical_source);
            eprintln!("E06_LIBRARY_ALIAS_SUPPORTED parent={system_alias} actual_system_link=true");
            let staged = stage_file(
                &project,
                &source,
                LibraryKind::Texture,
                metadata("Mac alias import"),
                TextureColorSpace::Srgb,
            )
            .unwrap_or_else(|detail| {
                panic!("E06_LIBRARY_ALIAS_IMPORT_REJECTED parent={system_alias}: {detail}")
            });
            let catalog = staged.publish().unwrap();
            let entry = only_entry(&catalog);
            let resolved = resolve_entry(&project, &entry.id, &entry.revision).unwrap();
            assert_eq!(fs::read(&resolved.path).unwrap(), b"image");
            assert!(resolved.path.starts_with(system_target));

            let linked_project = owned.0.join("linked-project");
            symlink(&project, &linked_project).unwrap();
            assert!(read_catalog(&linked_project).is_err());
            let linked_source = owned.0.join("linked-source");
            symlink(&owned.0, &linked_source).unwrap();
            assert!(source_file(&linked_source.join("source.png")).is_err());
            let empty_project = owned.0.join("empty-project");
            fs::create_dir(&empty_project).unwrap();
            symlink(project.join("assets"), empty_project.join("assets")).unwrap();
            assert!(read_catalog(&empty_project).is_err());
            assert_eq!(fs::read(&source).unwrap(), b"image");
            assert_eq!(fs::read(&resolved.path).unwrap(), b"image");
            completed += 1;
            eprintln!(
                "E06_LIBRARY_ALIAS_CASE parent={system_alias} published=true readback=true user_project_link_denied=true user_source_link_denied=true user_library_link_denied=true"
            );
        }
        assert!(completed >= 1);
        eprintln!("E06_LIBRARY_ALIAS_DONE cases={completed} actual_system_links=true");
    }
    #[cfg(not(target_os = "macos"))]
    eprintln!("E06_LIBRARY_ALIAS_SKIPPED reason=requires_real_macos_system_aliases");
}

