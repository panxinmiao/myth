use super::*;
use myth_terrain::{content::*, cook::*, edit::*};

struct Fixture {
    root: PathBuf,
    source: PathBuf,
    target: PathBuf,
    snapshot: TerrainEditSnapshot,
    candidate: TerrainEditCandidate,
}
impl Fixture {
    fn new() -> Self {
        let root =
            std::env::temp_dir().join(format!("myth-terrain-project-{}", uuid::Uuid::new_v4()));
        let source = root.join("original");
        let target = root.join("portable");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        fs::write(source.join("tree.bin"), [0u8; 12]).unwrap();
        fs::write(
            source.join("leaf.png"),
            b"independently copied image payload",
        )
        .unwrap();
        fs::write(source.join("tree.gltf"),br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"tree.bin","byteLength":12}],"images":[{"uri":"leaf.png"}]}"#).unwrap();
        let mut snapshot =
            TerrainEditSnapshot::new(fixture_input(false), CookRecipe::default()).unwrap();
        snapshot.content_sources.push(ContentSource {
            version: 1,
            dataset_id: snapshot.input.dataset_id.clone().unwrap(),
            terrain_grid_id: snapshot.input.grid_id.clone().unwrap(),
            kind: ContentKind::Tree,
            cell_span: 8,
            recipe: ContentRecipe {
                namespace: uuid::Uuid::new_v4().to_string(),
                version: 1,
                seed: 9,
            },
            prototypes: vec![ContentPrototype {
                id: 4,
                kind: ContentKind::Tree,
                resource_uri: source
                    .join("tree.gltf")
                    .to_string_lossy()
                    .replace('\\', "/"),
                binding_slot: "tree".into(),
                interactive: true,
                load_distance_m: 50.0,
            }],
            rules: vec![],
            cells: vec![ContentSourceCell {
                cell: ContentCellKey { x: 0, z: 0 },
                field_resolution: 1,
                density: vec![255],
                exclusion: vec![0],
                authored: vec![ContentAuthoredInstance {
                    id: uuid::Uuid::new_v4().to_string(),
                    prototype_id: 4,
                    position_base_cell: [2, 2],
                    offset_m: [0.25, 0.0, 0.5],
                    yaw_radians: 0.0,
                    scale: 1.0,
                }],
            }],
        });
        let candidate = TerrainEditSession::new(snapshot.clone())
            .unwrap()
            .build_candidate(&source, None, PublishFault::None)
            .unwrap();
        Self {
            root,
            source,
            target,
            snapshot,
            candidate,
        }
    }
    fn document(&self) -> SceneDocument {
        let terrain =
            myth_terrain::Root::from_json(&fs::read(&self.candidate.runtime_path).unwrap())
                .unwrap();
        let mut document = SceneDocument::new();
        document.assets.insert(
            "terrain".into(),
            AssetDocument::Terrain(myth_scene_io::TerrainSourceDocument {
                uri: self
                    .candidate
                    .runtime_path
                    .to_string_lossy()
                    .replace('\\', "/"),
                expected_revision: terrain.revision_id,
            }),
        );
        document.editor_metadata.insert(TERRAIN_EDITOR_METADATA.into(),serde_json::json!({"terrain-node":{"source_uri":self.candidate.recovery_path.to_string_lossy()}}));
        document
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn portable_terrain_closure_rebuilds_after_original_directory_disappears() {
    let fixture = Fixture::new();
    let document = fixture.document();
    let listed = dependencies(&document, &fixture.source);
    assert!(
        listed
            .iter()
            .all(|item| item.status == DependencyStatus::Available)
    );
    assert!(listed.iter().any(|item| {
        item.path
            .as_ref()
            .is_some_and(|path| path.ends_with("tree.bin"))
    }));
    assert!(listed.iter().any(|item| {
        item.path
            .as_ref()
            .is_some_and(|path| path.ends_with("leaf.png"))
    }));
    let original_terrain = read_dataset(&fixture.candidate.source_path).unwrap();
    let original = bake_content(
        &fixture.snapshot.content_sources[0],
        &original_terrain,
        None,
    )
    .unwrap();
    let candidate = package(
        &document,
        &fixture.source,
        &fixture.target.join("scene.mythscene"),
    )
    .unwrap();
    fs::remove_dir_all(&fixture.source).unwrap();
    let AssetDocument::Terrain(terrain) = &candidate.assets["terrain"] else {
        panic!("terrain asset missing")
    };
    let copied = read_dataset(Path::new(&terrain.uri)).unwrap();
    assert_eq!(copied.root.revision_id, terrain.expected_revision);
    let manifest_ref = &copied.root.content_refs[0];
    let base = Path::new(&terrain.uri).parent().unwrap();
    let manifest_bytes = fs::read(base.join(&manifest_ref.uri)).unwrap();
    assert_eq!(
        myth_terrain::sha256_hex(&manifest_bytes),
        manifest_ref.sha256
    );
    let manifest = ContentManifest::from_json(&manifest_bytes).unwrap();
    let copied_page = ContentPage::from_json(
        &fs::read(base.join(&manifest.pages[0].uri)).unwrap(),
        &manifest,
        &manifest.pages[0],
    )
    .unwrap();
    let recovery = source_metadata(&candidate)[0].1.clone();
    let recovered = TerrainEditSnapshot::load(Path::new(&recovery)).unwrap();
    let recovered_terrain = import_samples(&recovered.input).unwrap();
    let rebuilt = bake_content(&recovered.content_sources[0], &recovered_terrain, None).unwrap();
    assert_eq!(rebuilt.manifest.recipe_hash, original.manifest.recipe_hash);
    let rebuilt_page = ContentPage::from_json(
        rebuilt.pages.values().next().unwrap(),
        &rebuilt.manifest,
        &rebuilt.manifest.pages[0],
    )
    .unwrap();
    assert_eq!(
        rebuilt_page.instances[0].object_id,
        copied_page.instances[0].object_id
    );
    let model = Path::new(&recovery)
        .parent()
        .unwrap()
        .join(&recovered.content_sources[0].prototypes[0].resource_uri);
    let model_value: Value = serde_json::from_slice(&fs::read(&model).unwrap()).unwrap();
    for section in ["buffers", "images"] {
        let uri = model_value[section][0]["uri"].as_str().unwrap();
        assert!(model.parent().unwrap().join(uri).is_file());
    }
    let restored = crate::terrain::workflow::load(Path::new(&recovery)).unwrap();
    let rebuilt_candidate = restored
        .build_candidate(&fixture.target.join("rebuilt"), None, PublishFault::None)
        .unwrap();
    let rebuilt_root =
        myth_terrain::Root::from_json(&fs::read(&rebuilt_candidate.runtime_path).unwrap()).unwrap();
    let rebuilt_manifest_path = rebuilt_candidate
        .runtime_path
        .parent()
        .unwrap()
        .join(&rebuilt_root.content_refs[0].uri);
    let rebuilt_manifest =
        ContentManifest::from_json(&fs::read(&rebuilt_manifest_path).unwrap()).unwrap();
    assert!(
        rebuilt_manifest_path
            .parent()
            .unwrap()
            .join(&rebuilt_manifest.prototypes[0].resource_uri)
            .is_file()
    );
    assert!(
        dependencies(&candidate, &fixture.target)
            .iter()
            .all(|entry| entry.status == DependencyStatus::Available)
    );
}

#[test]
fn missing_dependency_does_not_publish_or_rewrite_formal_scene() {
    let fixture = Fixture::new();
    let document = fixture.document();
    let scene = fixture.target.join("scene.mythscene");
    fs::write(&scene, b"previous accepted scene").unwrap();
    fs::remove_file(fixture.source.join("tree.bin")).unwrap();
    assert!(package(&document, &fixture.source, &scene).is_err());
    assert_eq!(fs::read(&scene).unwrap(), b"previous accepted scene");
    assert!(
        dependencies(&document, &fixture.source)
            .iter()
            .any(|entry| entry.status == DependencyStatus::Inaccessible)
    );
}

#[test]
fn project_scan_identifies_runtime_and_recoverable_source_separately() {
    let fixture = Fixture::new();
    let index = super::super::assets::scan_project(&fixture.source, Default::default()).unwrap();
    assert!(
        index
            .assets
            .iter()
            .any(|asset| asset.path == fixture.candidate.runtime_path
                && asset.kind == super::super::assets::ProjectAssetKind::Terrain)
    );
    assert!(
        index
            .assets
            .iter()
            .any(|asset| asset.path == fixture.candidate.recovery_path
                && asset.kind == super::super::assets::ProjectAssetKind::TerrainSource)
    );
}

#[tokio::test]
async fn terrain_recovery_reopens_full_source_and_protects_source_only_undo_closure() {
    use crate::scene::{recovery, session::EditorSession};
    let fixture = Fixture::new();
    let session =
        EditorSession::from_document(fixture.document(), fixture.source.clone(), None).unwrap();
    let older = recovery::create(&fixture.root, &session).await.unwrap();
    let newer = recovery::create(&fixture.root, &session).await.unwrap();

    // Recovery no longer needs any original cooked pages or authoring source.
    fs::remove_dir_all(&fixture.source).unwrap();
    let (restored, _) = recovery::restore(&older).await.unwrap();
    let source = crate::terrain::workflow::source_for_node(&restored, "terrain-node").unwrap();
    assert!(source.is_file());
    let edits = crate::terrain::workflow::load(&source).unwrap();
    let rebuilt = edits
        .build_candidate(
            &fixture.target.join("recovered-edit"),
            None,
            PublishFault::None,
        )
        .unwrap();
    assert!(rebuilt.runtime_path.is_file());

    // Metadata alone (with no Terrain asset left in the active scene) is a live
    // dependency, and remains protected after it moves into Undo history.
    let mut source_only = restored.document.clone();
    source_only.assets.clear();
    let mut authoring =
        EditorSession::from_document(source_only, restored.asset_base.clone(), None).unwrap();
    authoring
        .apply_document("Remove recovered source", SceneDocument::new())
        .unwrap();
    let paths = authoring.recovery_protected_paths().unwrap();
    assert!(
        paths
            .iter()
            .any(|path| fs::canonicalize(path).ok() == fs::canonicalize(&source).ok())
    );
    let protected = recovery::plan_delete(&fixture.root, &paths, &older).unwrap();
    assert!(protected.candidates().is_empty());

    let plan = recovery::plan_delete(&fixture.root, &[], &newer).unwrap();
    assert_eq!(plan.candidates().len(), 1);
    let report = recovery::apply_cleanup(&plan, &[]).unwrap();
    assert_eq!(report.deleted, vec![newer.directory]);
    assert!(older.scene_path().is_file());
    assert!(source.is_file());
    assert!(
        rebuilt.runtime_path.is_file(),
        "cleanup must preserve separate editor candidates"
    );
}

#[tokio::test]
async fn terrain_recovery_cleanup_requires_authenticated_exact_package_allowlist() {
    use crate::scene::{recovery, session::EditorSession};
    let fixture = Fixture::new();
    let session =
        EditorSession::from_document(fixture.document(), fixture.source.clone(), None).unwrap();
    let snapshot = recovery::create(&fixture.root, &session).await.unwrap();
    let document = SceneDocument::read_from_file(snapshot.scene_path()).unwrap();
    let owned = authenticated_package_files(&document, &snapshot.directory).unwrap();
    assert!(!owned.is_empty());

    // A user file added under an otherwise recognized package is never swept.
    let manifest = owned
        .iter()
        .find(|path| path.file_name().unwrap() == "package.json")
        .unwrap();
    let extra = snapshot
        .directory
        .join(manifest.parent().unwrap())
        .join("user-note.txt");
    fs::write(&extra, b"keep user data").unwrap();
    assert!(recovery::plan_delete(&fixture.root, &[], &snapshot).is_err());
    assert_eq!(fs::read(&extra).unwrap(), b"keep user data");
    fs::remove_file(&extra).unwrap();
    let plan = recovery::plan_delete(&fixture.root, &[], &snapshot).unwrap();

    // A post-review payload edit invalidates authentication and the pending
    // deletion; no prefix of the previously inspected package may be removed.
    let leaf = owned
        .iter()
        .find(|path| path.file_name().unwrap() != "package.json")
        .unwrap();
    let leaf = snapshot.directory.join(leaf);
    let original = fs::read(&leaf).unwrap();
    let mut changed = original.clone();
    changed.push(b' ');
    fs::write(&leaf, &changed).unwrap();
    assert!(recovery::restore(&snapshot).await.is_err());
    let report = recovery::apply_cleanup(&plan, &[]).unwrap();
    assert!(report.deleted.is_empty());
    assert_eq!(report.skipped.len(), 1);
    assert!(snapshot.scene_path().is_file());
    assert!(fixture.candidate.runtime_path.is_file());
    fs::write(&leaf, original).unwrap();

    // The package manifest itself is bound to the scene, not an unauthenticated
    // invitation to delete arbitrary files placed next to a recovery.
    let manifest = snapshot.directory.join(manifest);
    let mut changed = fs::read(&manifest).unwrap();
    changed.push(b' ');
    fs::write(&manifest, changed).unwrap();
    assert!(recovery::plan_delete(&fixture.root, &[], &snapshot).is_err());
    assert!(snapshot.scene_path().is_file());
}
