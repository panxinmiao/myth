//! Recovery transactions preserve formal files and reopen committed authoring.
#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};

use myth::assets::native_geometry::encode_geometry;
use myth::resources::{Geometry, Image};
use myth_editor::scene::recovery;
use myth_editor::scene::recovery::RecoveryManifest;
use myth_editor::scene::recovery::RecoverySnapshot;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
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
async fn native_animation_recovery_owns_restores_and_protects_its_payloads() {
    use myth_editor::animation::editor as animation_editor;
    use myth_scene_io::SceneFileDocument;
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let selected = session.selected.clone().unwrap();
    let document = animation_editor::create_rotation_clip(&session.document, &selected).unwrap();
    session
        .apply_document("Create recovery animation", document)
        .unwrap();
    let snapshot = recovery::create(&directory.0, &session).await.unwrap();
    let file = SceneFileDocument::read_from_file(snapshot.scene_path()).unwrap();
    let source = file.animation_sources().values().next().unwrap().clone();
    let payload = snapshot.directory.join(&source.uri);
    assert!(payload.is_file());
    let (restored, _) = recovery::restore(&snapshot).await.unwrap();
    assert_eq!(restored.document.animation, session.document.animation);
    let protected =
        recovery::plan_delete(&directory.0, std::slice::from_ref(&payload), &snapshot).unwrap();
    assert!(protected.candidates().is_empty());
    let plan = recovery::plan_delete(&directory.0, &[], &snapshot).unwrap();
    assert_eq!(plan.candidates().len(), 1);
    let report = recovery::apply_cleanup(&plan, &[]).unwrap();
    assert_eq!(report.deleted, vec![snapshot.directory.clone()]);
    assert!(!payload.exists());
    // Hydrated authoring/Undo snapshots own their arrays; deleting a reviewed
    // old recovery cannot remove those already loaded animation values.
    assert_eq!(restored.document.animation, session.document.animation);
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

async fn snapshot_at(root: &Path, formal_name: Option<&str>, timestamp: u64) -> RecoverySnapshot {
    let session = EditorSession::from_document(
        SceneDocument::new(),
        root.into(),
        formal_name.map(|name| root.join(name)),
    )
    .unwrap();
    let mut snapshot = recovery::create(root, &session).await.unwrap();
    snapshot.manifest.saved_at_unix_ms = timestamp;
    write_manifest(&snapshot, &snapshot.manifest);
    snapshot
}

#[tokio::test]
async fn cleanup_keeps_latest_per_formal_scene_and_all_unidentified_unsaved_scenes() {
    let directory = Directory::new();
    let formal = directory.0.join("first.json");
    std::fs::write(&formal, b"formal file must stay untouched").unwrap();
    let old_first = snapshot_at(&directory.0, Some("first.json"), 1).await;
    let middle_first = snapshot_at(&directory.0, Some("first.json"), 2).await;
    let latest_first = snapshot_at(&directory.0, Some("first.json"), 3).await;
    let old_second = snapshot_at(&directory.0, Some("second.json"), 4).await;
    let latest_second = snapshot_at(&directory.0, Some("second.json"), 5).await;
    // Identical documents, no path and the same resource base still do not prove
    // that these two snapshots belong to the same unsaved editor session.
    let unsaved_first = snapshot_at(&directory.0, None, 6).await;
    let unsaved_second = snapshot_at(&directory.0, None, 7).await;
    let store = old_first.directory.parent().unwrap();
    let incomplete = store.join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir(&incomplete).unwrap();
    std::fs::write(incomplete.join("manifest.pending.json"), b"unfinished").unwrap();
    let unknown = store.join("user-owned-directory");
    std::fs::create_dir(&unknown).unwrap();
    std::fs::write(unknown.join("notes.txt"), b"retain me").unwrap();

    assert!(recovery::plan_keep_latest(&directory.0, &[], 0).is_err());
    let plan = recovery::plan_keep_latest(&directory.0, &[], 1).unwrap();
    assert_eq!(plan.candidates().len(), 3);
    assert_eq!(plan.retained().len(), 4);
    assert!(plan.total_bytes() > 0);
    let planned: Vec<_> = plan.candidates().iter().map(|s| &s.directory).collect();
    for snapshot in [&old_first, &middle_first, &old_second] {
        assert!(planned.contains(&&snapshot.directory));
        assert!(snapshot.directory.is_dir(), "planning is read-only");
    }
    let report = recovery::apply_cleanup(&plan, &[]).unwrap();
    assert_eq!(report.deleted.len(), 3);
    assert!(report.skipped.is_empty());
    for snapshot in [
        &latest_first,
        &latest_second,
        &unsaved_first,
        &unsaved_second,
    ] {
        assert!(snapshot.directory.is_dir());
    }
    assert_eq!(recovery::list(&directory.0).unwrap().len(), 4);
    assert!(incomplete.is_dir());
    assert_eq!(
        std::fs::read(unknown.join("notes.txt")).unwrap(),
        b"retain me"
    );
    assert_eq!(
        std::fs::read(formal).unwrap(),
        b"formal file must stay untouched"
    );
}

#[tokio::test]
async fn cleanup_preserves_native_sidecars_referenced_by_current_undo_and_redo_documents() {
    let directory = Directory::new();
    let source = directory.0.join("original.myth-geometry");
    let original = encode_geometry(&Geometry::new_box(1.0, 2.0, 3.0)).unwrap();
    std::fs::write(&source, &original).unwrap();
    let mut document = SceneDocument::new();
    document.assets.insert(
        "native".into(),
        AssetDocument::Geometry(GeometryDocument::Native {
            uri: "original.myth-geometry".into(),
            geometry_id: "unique-geometry".into(),
        }),
    );
    let original_session =
        EditorSession::from_document(document, directory.0.clone(), None).unwrap();
    let snapshot = recovery::create(&directory.0, &original_session)
        .await
        .unwrap();
    let (mut session, _) = recovery::restore(&snapshot).await.unwrap();
    let paths = session.recovery_protected_paths().unwrap();
    let plan = recovery::plan_delete(&directory.0, &paths, &snapshot).unwrap();
    assert!(plan.candidates().is_empty());
    assert!(plan.retained()[0].reason.contains("history"));

    session
        .apply_document("Remove resource", SceneDocument::new())
        .unwrap();
    assert!(session.document.assets.is_empty());
    assert!(session.can_undo());
    let undo_paths = session.recovery_protected_paths().unwrap();
    assert!(
        recovery::plan_delete(&directory.0, &undo_paths, &snapshot)
            .unwrap()
            .candidates()
            .is_empty()
    );
    assert!(session.undo());
    assert!(session.can_redo());
    let redo_paths = session.recovery_protected_paths().unwrap();
    assert!(
        recovery::plan_delete(&directory.0, &redo_paths, &snapshot)
            .unwrap()
            .candidates()
            .is_empty()
    );
    // Put the native reference only into redo history, with an empty document
    // as the current state, so the redo collection is independently exercised.
    let mut empty =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    empty
        .apply_document("Add recovered resource", session.document.clone())
        .unwrap();
    assert!(empty.undo());
    assert!(empty.document.assets.is_empty());
    assert!(
        recovery::plan_delete(
            &directory.0,
            &empty.recovery_protected_paths().unwrap(),
            &snapshot
        )
        .unwrap()
        .candidates()
        .is_empty()
    );

    let plan = recovery::plan_delete(&directory.0, &[], &snapshot).unwrap();
    assert_eq!(
        plan.candidates().len(),
        1,
        "explicit deletion allows unsaved snapshots"
    );
    let saved = SceneDocument::read_from_file(snapshot.scene_path()).unwrap();
    let sidecar = snapshot.directory.join(&native_uris(&saved)[0]);
    let sidecar_before = std::fs::read(&sidecar).unwrap();
    let mut modified = sidecar_before.clone();
    modified.push(0);
    std::fs::write(&sidecar, modified).unwrap();
    let refused = recovery::apply_cleanup(&plan, &[]).unwrap();
    assert!(refused.deleted.is_empty());
    assert!(
        refused.skipped[0]
            .1
            .contains("changed after cleanup review")
    );
    assert!(snapshot.scene_path().is_file());
    std::fs::write(&sidecar, sidecar_before).unwrap();
    let report = recovery::apply_cleanup(&plan, &[]).unwrap();
    assert_eq!(report.deleted, vec![snapshot.directory.clone()]);
    assert!(!snapshot.directory.exists());
    assert_eq!(std::fs::read(source).unwrap(), original);
}

#[tokio::test]
async fn cleanup_revalidates_new_live_references_and_content_changed_since_review() {
    let directory = Directory::new();
    let snapshot = snapshot_at(&directory.0, Some("formal.json"), 1).await;
    let plan = recovery::plan_delete(&directory.0, &[], &snapshot).unwrap();
    let report = recovery::apply_cleanup(&plan, &[snapshot.scene_path()]).unwrap();
    assert!(report.deleted.is_empty());
    assert_eq!(report.skipped.len(), 1);
    assert!(snapshot.directory.is_dir());

    let mut changed = snapshot.manifest.clone();
    changed.saved_at_unix_ms = 2;
    write_manifest(&snapshot, &changed);
    let report = recovery::apply_cleanup(&plan, &[]).unwrap();
    assert!(report.deleted.is_empty());
    assert!(report.skipped[0].1.contains("changed after cleanup review"));
    assert!(snapshot.directory.is_dir());

    let fresh = recovery::plan_delete(&directory.0, &[], &snapshot).unwrap();
    std::fs::write(
        snapshot.directory.join("user-notes.txt"),
        b"added during review",
    )
    .unwrap();
    let report = recovery::apply_cleanup(&fresh, &[]).unwrap();
    assert!(report.deleted.is_empty());
    assert!(report.skipped[0].1.contains("unknown file"));
    assert!(snapshot.scene_path().is_file());
    assert!(manifest_path(&snapshot).is_file());
    assert_eq!(
        std::fs::read(snapshot.directory.join("user-notes.txt")).unwrap(),
        b"added during review"
    );
}

#[tokio::test]
async fn cleanup_rejects_other_project_targets_and_ambiguous_protection_paths() {
    let directory = Directory::new();
    let other = Directory::new();
    let snapshot = snapshot_at(&other.0, None, 1).await;
    assert!(recovery::plan_delete(&directory.0, &[], &snapshot).is_err());
    assert!(snapshot.directory.is_dir());
    let local = snapshot_at(&directory.0, None, 2).await;
    assert!(
        recovery::plan_delete(
            &directory.0,
            &[PathBuf::from("relative-resource.bin")],
            &local
        )
        .is_err()
    );
    let plan = recovery::plan_delete(&directory.0, &[], &local).unwrap();
    assert!(recovery::apply_cleanup(&plan, &[PathBuf::from("relative-resource.bin")]).is_err());
    assert!(local.directory.is_dir());
    let empty = directory.0.join("empty-project");
    std::fs::create_dir(&empty).unwrap();
    let plan = recovery::plan_keep_latest(&empty, &[], 20).unwrap();
    assert!(plan.candidates().is_empty());
    assert!(
        recovery::apply_cleanup(&plan, &[])
            .unwrap()
            .deleted
            .is_empty()
    );
    assert!(!empty.join(".myth-editor").exists());
}

#[tokio::test]
async fn cleanup_protects_resources_referenced_by_another_recovery() {
    let directory = Directory::new();
    let old = snapshot_at(&directory.0, Some("first.json"), 1).await;
    let latest = snapshot_at(&directory.0, Some("first.json"), 2).await;
    // The declaration is deliberately a direct cross-snapshot source. Discovery
    // validates the scene document without decoding external asset contents.
    let mut document = SceneDocument::read_from_file(latest.scene_path()).unwrap();
    document.assets.insert(
        "external".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: old.scene_path().to_string_lossy().into_owned(),
            color_space: TextureColorSpace::Linear,
            mipmaps: false,
        }),
    );
    let bytes = document.to_json().unwrap().into_bytes();
    std::fs::write(latest.scene_path(), &bytes).unwrap();
    let mut manifest = latest.manifest.clone();
    manifest.scene_sha256 = format!("{:x}", Sha256::digest(bytes));
    write_manifest(&latest, &manifest);
    let plan = recovery::plan_keep_latest(&directory.0, &[], 1).unwrap();
    assert!(plan.candidates().is_empty());
    assert!(
        plan.retained()
            .iter()
            .any(|retained| retained.snapshot.directory == old.directory
                && retained.reason.contains("Referenced by recovery"))
    );
    let explicit = recovery::plan_delete(&directory.0, &[], &old).unwrap();
    assert!(explicit.candidates().is_empty());
    assert!(old.directory.is_dir());
}

#[cfg(any(unix, windows))]
fn try_directory_link(target: &Path, link: &Path) -> bool {
    #[cfg(unix)]
    let result = std::os::unix::fs::symlink(target, link);
    #[cfg(windows)]
    let result = std::os::windows::fs::symlink_dir(target, link);
    match result {
        Ok(()) => true,
        #[cfg(windows)]
        Err(error) if error.raw_os_error() == Some(1314) => false,
        Err(error) => panic!("create a test-owned directory link: {error}"),
    }
}

#[cfg(any(unix, windows))]
#[tokio::test]
async fn cleanup_refuses_linked_storage_and_linked_snapshot_descendants() {
    let directory = Directory::new();
    let external = directory.0.join("link-target");
    std::fs::create_dir(&external).unwrap();
    std::fs::write(external.join("keep.txt"), b"outside snapshot").unwrap();
    let snapshot = snapshot_at(&directory.0, None, 1).await;
    let plan = recovery::plan_delete(&directory.0, &[], &snapshot).unwrap();
    let link = snapshot.directory.join("injected-link");
    if !try_directory_link(&external, &link) {
        // Windows without Developer Mode or symlink privilege cannot create the
        // test fixture; ordinary containment and stale-plan tests still run.
        return;
    }
    let report = recovery::apply_cleanup(&plan, &[]).unwrap();
    assert!(report.deleted.is_empty());
    assert!(report.skipped[0].1.contains("links or reparse points"));
    assert!(snapshot.scene_path().is_file());
    assert_eq!(
        std::fs::read(external.join("keep.txt")).unwrap(),
        b"outside snapshot"
    );
    let other = Directory::new();
    assert!(try_directory_link(
        &directory.0.join(".myth-editor"),
        &other.0.join(".myth-editor")
    ));
    assert!(recovery::plan_keep_latest(&other.0, &[], 1).is_err());
    assert!(snapshot.directory.is_dir());
}
