//! Recovery transactions preserve formal files and reopen committed authoring.
#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};

use myth::assets::native_geometry::encode_geometry;
use myth::resources::{Geometry, Image};
use myth_editor::recovery::{self, RecoveryManifest, RecoverySnapshot};
use myth_editor::session::EditorSession;
use myth_editor::workflow;
use myth_scene_io::{
    AssetDocument, GeometryDocument, MaterialDocument, SceneDocument, TextureColorSpace,
    TextureDocument, TextureSlotDocument,
};
use sha2::{Digest, Sha256};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-recovery-test-{}",
            uuid::Uuid::new_v4()
        ));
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
                .starts_with("myth-editor-recovery-test-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn manifest_path(snapshot: &RecoverySnapshot) -> PathBuf {
    snapshot.directory.join("manifest.json")
}

fn write_manifest(snapshot: &RecoverySnapshot, manifest: &RecoveryManifest) {
    std::fs::write(
        manifest_path(snapshot),
        serde_json::to_vec_pretty(manifest).unwrap(),
    )
    .unwrap();
}

fn native_uris(document: &SceneDocument) -> Vec<String> {
    document
        .assets
        .values()
        .filter_map(|asset| match asset {
            AssetDocument::Geometry(GeometryDocument::Native { uri, .. })
            | AssetDocument::Texture(TextureDocument::Native { uri, .. }) => Some(uri.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn unsaved_recovery_is_dirty_and_does_not_change_session_or_history() {
    let directory = Directory::new();
    assert!(recovery::list(&directory.0).unwrap().is_empty());
    assert!(!directory.0.join(".myth-editor").exists());
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let selected = session.selected.clone();
    let mut edited = session.document.clone();
    edited.nodes[0].name = Some("Recovered authoring change".into());
    session
        .apply_document("Rename before recovery", edited)
        .unwrap();
    let original = session.document.clone();
    let fingerprint = recovery::fingerprint(&session).unwrap();
    let snapshot = recovery::create(&directory.0, &session).await.unwrap();
    assert_eq!(session.document, original);
    assert_eq!(session.selected, selected);
    assert!(session.path.is_none());
    assert!(session.is_dirty());
    assert_eq!(session.undo_label(), Some("Rename before recovery"));
    assert_eq!(snapshot.manifest.authoring_fingerprint, fingerprint);
    assert!(snapshot.manifest.original_scene_path.is_none());
    assert!(manifest_path(&snapshot).is_file());
    assert!(!snapshot.directory.join("manifest.pending.json").exists());
    assert_eq!(recovery::list(&directory.0).unwrap().len(), 1);

    let (restored, _) = recovery::restore(&snapshot).await.unwrap();
    assert!(restored.is_dirty());
    assert!(restored.path.is_none());
    assert!(
        !restored.can_undo(),
        "history is not a scene recovery payload"
    );
    assert_eq!(restored.document, original);
    assert_eq!(restored.selected, selected);
}

#[tokio::test]
async fn snapshot_rematerializes_native_sidecars_without_overwriting_formal_or_external_files() {
    let directory = Directory::new();
    let formal = directory.0.join("project.myth-scene.json");
    let external = directory.0.join("external.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 255]))
        .save(&external)
        .unwrap();
    let external_before = std::fs::read(&external).unwrap();
    let mut starter = EditorSession::new(directory.0.clone()).unwrap();
    let selected = starter.selected.clone().unwrap();
    let mesh = starter
        .document
        .nodes
        .iter()
        .find(|node| node.id == selected)
        .unwrap()
        .mesh
        .as_ref()
        .unwrap();
    let geometry_id = mesh.geometry.clone();
    let material_id = mesh.material.clone();
    starter.document.assets.insert(
        "owned_texture".into(),
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 4,
            squares: 2,
        }),
    );
    starter.document.assets.insert(
        "external_texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "external.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: false,
        }),
    );
    let AssetDocument::Material(MaterialDocument::Physical(material)) =
        starter.document.assets.get_mut(&material_id).unwrap()
    else {
        panic!("physical material");
    };
    material.data.textures.insert(
        "map".into(),
        TextureSlotDocument {
            asset: Some("owned_texture".into()),
            ..Default::default()
        },
    );
    let second = starter
        .document
        .nodes
        .iter_mut()
        .find(|node| node.id != selected && node.mesh.is_some())
        .unwrap();
    let second_id = second.id.clone();
    second
        .mesh
        .as_mut()
        .unwrap()
        .geometry
        .clone_from(&geometry_id);
    second
        .mesh
        .as_mut()
        .unwrap()
        .material
        .clone_from(&material_id);

    let mut runtime = workflow::instantiate_document(&starter.document, &starter.asset_base)
        .await
        .unwrap();
    runtime
        .assets
        .geometries
        .update(
            runtime.bindings.assets.geometries[&geometry_id],
            Geometry::new_box(2.0, 1.0, 1.0),
        )
        .unwrap();
    let texture = runtime
        .assets
        .textures
        .get(runtime.bindings.assets.textures["owned_texture"])
        .unwrap();
    runtime
        .assets
        .images
        .update(texture.image, Image::solid_color([12, 34, 56, 255]))
        .unwrap();
    drop(texture);
    runtime.save_to_file(&formal).unwrap();
    let document = SceneDocument::read_from_file(&formal).unwrap();
    let originals = native_uris(&document);
    assert_eq!(originals.len(), 2);
    let native_bytes: Vec<_> = originals
        .iter()
        .map(|uri| std::fs::read(directory.0.join(uri)).unwrap())
        .collect();
    let formal_before = std::fs::read(&formal).unwrap();
    let mut session =
        EditorSession::from_document(document, directory.0.clone(), Some(formal.clone())).unwrap();
    session.selected = Some(selected.clone());
    let mut authored = session.document.clone();
    authored
        .nodes
        .iter_mut()
        .find(|node| node.id == selected)
        .unwrap()
        .transform
        .translation = [3.0, 2.0, 1.0];
    session
        .apply_document("Move before recovery", authored)
        .unwrap();
    let snapshot = recovery::create(&directory.0, &session).await.unwrap();
    assert_eq!(std::fs::read(&formal).unwrap(), formal_before);
    assert_eq!(std::fs::read(&external).unwrap(), external_before);
    for (uri, bytes) in originals.iter().zip(&native_bytes) {
        assert_eq!(std::fs::read(directory.0.join(uri)).unwrap(), *bytes);
    }
    let saved = SceneDocument::read_from_file(snapshot.scene_path()).unwrap();
    for uri in native_uris(&saved) {
        let actual = std::fs::canonicalize(snapshot.directory.join(uri)).unwrap();
        assert!(actual.starts_with(&snapshot.directory));
        assert!(native_bytes.contains(&std::fs::read(actual).unwrap()));
    }

    // Only test-owned original sidecars are removed. A recovery must load its
    // copies even after those original native files have been lost.
    let root = std::fs::canonicalize(&directory.0).unwrap();
    for uri in originals {
        let file = std::fs::canonicalize(directory.0.join(uri)).unwrap();
        assert!(file.starts_with(&root));
        assert!(!file.starts_with(&snapshot.directory));
        std::fs::remove_file(file).unwrap();
    }
    let (recovered, loaded) = recovery::restore(&snapshot).await.unwrap();
    assert!(recovered.is_dirty());
    assert_eq!(recovered.path, Some(formal.clone()));
    assert_eq!(recovered.asset_base, directory.0);
    let first_mesh = loaded.scene.mesh(loaded.node(&selected).unwrap()).unwrap();
    let other_mesh = loaded.scene.mesh(loaded.node(&second_id).unwrap()).unwrap();
    assert_eq!(first_mesh.geometry, other_mesh.geometry);
    assert_eq!(first_mesh.material, other_mesh.material);
    let recovered_geometry = loaded.assets.geometries.get(first_mesh.geometry).unwrap();
    assert_eq!(
        encode_geometry(&recovered_geometry).unwrap(),
        encode_geometry(&Geometry::new_box(2.0, 1.0, 1.0)).unwrap()
    );
    let texture = loaded
        .assets
        .textures
        .get(loaded.bindings.assets.textures["owned_texture"])
        .unwrap();
    let pixels = loaded.assets.images.get(texture.image).unwrap();
    assert_eq!(pixels.data().unwrap().as_ref(), [12, 34, 56, 255]);
    assert_eq!(std::fs::read(&formal).unwrap(), formal_before);
    assert_eq!(std::fs::read(&external).unwrap(), external_before);
}

#[tokio::test]
async fn failed_snapshot_has_no_manifest_and_is_not_listed() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    session.document.assets.insert(
        "missing".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "missing-file.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: false,
        }),
    );
    assert!(recovery::create(&directory.0, &session).await.is_err());
    assert!(recovery::list(&directory.0).unwrap().is_empty());
    let partial: Vec<_> = std::fs::read_dir(directory.0.join(".myth-editor/recovery"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(
        partial.len(),
        1,
        "incomplete snapshots are retained, not deleted"
    );
    assert!(!partial[0].join("manifest.json").exists());
}

#[tokio::test]
async fn discovery_sorts_valid_snapshots_and_skips_corrupt_and_incomplete_entries() {
    let directory = Directory::new();
    let session = EditorSession::new(directory.0.clone()).unwrap();
    let older = recovery::create(&directory.0, &session).await.unwrap();
    let newer = recovery::create(&directory.0, &session).await.unwrap();
    let corrupt = recovery::create(&directory.0, &session).await.unwrap();
    let mut old_manifest = older.manifest.clone();
    old_manifest.saved_at_unix_ms = 1000;
    write_manifest(&older, &old_manifest);
    let mut new_manifest = newer.manifest.clone();
    new_manifest.saved_at_unix_ms = 2000;
    write_manifest(&newer, &new_manifest);
    // Valid JSON with different bytes must fail the committed checksum.
    let mut corrupted = std::fs::read(corrupt.scene_path()).unwrap();
    corrupted.push(b' ');
    std::fs::write(corrupt.scene_path(), corrupted).unwrap();
    let incomplete = older
        .directory
        .parent()
        .unwrap()
        .join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir(&incomplete).unwrap();
    std::fs::write(incomplete.join("manifest.pending.json"), b"partial").unwrap();
    let snapshots = recovery::list(&directory.0).unwrap();
    assert_eq!(snapshots.len(), 2);
    assert_eq!(
        snapshots[0].manifest.snapshot_id,
        newer.manifest.snapshot_id
    );
    assert_eq!(
        snapshots[1].manifest.snapshot_id,
        older.manifest.snapshot_id
    );
    assert!(recovery::restore(&corrupt).await.is_err());
    assert!(incomplete.exists());
    assert!(corrupt.directory.exists());
}

#[tokio::test]
async fn restore_reloads_metadata_and_rejects_scene_path_escape() {
    let directory = Directory::new();
    let session = EditorSession::new(directory.0.clone()).unwrap();
    let snapshot = recovery::create(&directory.0, &session).await.unwrap();
    let mut stale_ui = snapshot.clone();
    stale_ui.manifest.original_scene_path = Some(directory.0.join("must-not-be-used.json"));
    let (restored, _) = recovery::restore(&stale_ui).await.unwrap();
    assert!(restored.path.is_none());
    let mut tampered = snapshot.manifest.clone();
    tampered.scene_file = "../outside.myth-scene.json".into();
    write_manifest(&snapshot, &tampered);
    assert!(recovery::restore(&snapshot).await.is_err());
    assert!(recovery::list(&directory.0).unwrap().is_empty());
    assert!(!directory.0.join("must-not-be-used.json").exists());
}

#[tokio::test]
async fn native_paths_cannot_escape_snapshot_even_with_a_matching_scene_checksum() {
    let directory = Directory::new();
    let source = directory.0.join("outside.myth-geometry");
    std::fs::write(
        &source,
        encode_geometry(&Geometry::new_box(1.0, 1.0, 1.0)).unwrap(),
    )
    .unwrap();
    let mut document = SceneDocument::new();
    document.assets.insert(
        "geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Native {
            uri: "outside.myth-geometry".into(),
            geometry_id: "owned-geometry".into(),
        }),
    );
    let session = EditorSession::from_document(document, directory.0.clone(), None).unwrap();
    let snapshot = recovery::create(&directory.0, &session).await.unwrap();
    let mut document = SceneDocument::read_from_file(snapshot.scene_path()).unwrap();
    let AssetDocument::Geometry(GeometryDocument::Native { uri, .. }) =
        document.assets.get_mut("geometry").unwrap()
    else {
        panic!("native geometry");
    };
    *uri = source.to_string_lossy().into_owned();
    let bytes = document.to_json().unwrap().into_bytes();
    std::fs::write(snapshot.scene_path(), &bytes).unwrap();
    let mut manifest = snapshot.manifest.clone();
    manifest.scene_sha256 = format!("{:x}", Sha256::digest(&bytes));
    write_manifest(&snapshot, &manifest);
    assert!(recovery::restore(&snapshot).await.is_err());
    assert!(recovery::list(&directory.0).unwrap().is_empty());
    assert!(source.is_file());
}

#[test]
fn authoring_fingerprint_ignores_selection_but_tracks_document_and_formal_destination() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let baseline = recovery::fingerprint(&session).unwrap();
    session.selected = None;
    assert_eq!(recovery::fingerprint(&session).unwrap(), baseline);
    session.path = Some(directory.0.join("formal.json"));
    assert_ne!(recovery::fingerprint(&session).unwrap(), baseline);
    session.path = None;
    session.document.nodes[0].name = Some("A different committed name".into());
    assert_ne!(recovery::fingerprint(&session).unwrap(), baseline);
    assert!(!Path::new(&directory.0.join("formal.json")).exists());
}
