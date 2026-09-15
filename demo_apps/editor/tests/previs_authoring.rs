//! CPU integration coverage for Shot metadata, scene history and native assets.
#![cfg(not(target_arch = "wasm32"))]

use std::collections::BTreeSet;
use std::path::PathBuf;

use myth_editor::animation::authoring::{
    TrsChannels, create_transform_clip, record_transform, remove_action,
};
use myth_editor::animation::inspection::ActionSelection;
use myth_editor::previs::document::{self as previs, PrevisDocument, Shot};
use myth_editor::previs::proxies::{ProxyKind, add_proxy};
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{SceneDocument, TransformDocument};

struct TemporaryDirectory {
    parent: PathBuf,
    root: PathBuf,
}

impl TemporaryDirectory {
    fn new() -> Self {
        let parent = std::fs::canonicalize(std::env::temp_dir()).unwrap();
        let root = parent.join(format!("myth-previs-authoring-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        Self { parent, root }
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        // Resolve the exact generated child before recursive cleanup. A moved,
        // redirected or replaced path must never delete an unrelated directory.
        if let Ok(resolved) = std::fs::canonicalize(&self.root)
            && resolved.parent() == Some(self.parent.as_path())
            && resolved.file_name() == self.root.file_name()
            && resolved
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("myth-previs-authoring-"))
        {
            let _ = std::fs::remove_dir_all(resolved);
        }
    }
}

/// A native camera observes a proxy with a real, five-second transform action.
/// Constructing the session after setup gives each test an empty history.
fn fixture(base: PathBuf) -> (EditorSession, Shot) {
    let initial = EditorSession::new(base.clone()).unwrap();
    let camera = initial.document.active_camera.clone().unwrap();
    let (mut document, actor) =
        add_proxy(&initial.document, ProxyKind::Person, [1.0, 0.0, 0.0]).unwrap();
    document = create_transform_clip(&document, &actor, TrsChannels::TR).unwrap();
    document = record_transform(
        &document,
        &actor,
        "Transform",
        &actor,
        5.0,
        &TransformDocument {
            translation: [3.0, 0.0, -2.0],
            ..TransformDocument::default()
        },
        TrsChannels::TR,
    )
    .unwrap();
    document.editor_metadata.insert(
        "other-tool".into(),
        serde_json::json!({ "note": "preserve alongside Shots", "version": 7 }),
    );
    let shot = Shot {
        id: "shot-1a".into(),
        name: "1A — Arrival".into(),
        camera,
        actions: vec![ActionSelection {
            player: actor,
            action: "Transform".into(),
        }],
        ..Shot::default()
    };
    previs::validate_references(&document, &shot).unwrap();
    (
        EditorSession::from_document(document, base, None).unwrap(),
        shot,
    )
}

fn install_shot(session: &mut EditorSession, shot: Shot, label: &str) -> PrevisDocument {
    let metadata = PrevisDocument {
        shots: vec![shot],
        ..PrevisDocument::default()
    };
    let candidate = previs::write(&session.document, &metadata).unwrap();
    assert!(session.apply_document(label, candidate).unwrap());
    metadata
}

#[test]
fn shot_creation_and_edit_share_the_existing_scene_undo_redo_history() {
    let (mut session, mut shot) = fixture(".".into());
    let before = session.document.clone();
    assert!(!session.can_undo());
    let initial_metadata = install_shot(&mut session, shot.clone(), "Create Shot");
    let created = session.document.clone();
    assert_eq!(created.nodes, before.nodes);
    assert_eq!(created.assets, before.assets);
    assert_eq!(created.animation, before.animation);
    assert_eq!(
        created.editor_metadata["other-tool"],
        before.editor_metadata["other-tool"]
    );
    assert_eq!(session.undo_label(), Some("Create Shot"));

    shot.name = "1A — Arrival, longer hold".into();
    shot.end_frame = 144;
    let edited_metadata = install_shot(&mut session, shot, "Edit Shot");
    let edited = session.document.clone();
    assert_eq!(session.undo_label(), Some("Edit Shot"));
    assert_eq!(previs::read(&edited).unwrap(), edited_metadata);

    assert!(session.undo());
    assert_eq!(session.document, created);
    assert_eq!(previs::read(&session.document).unwrap(), initial_metadata);
    assert!(session.undo());
    assert_eq!(session.document, before);
    assert!(!session.can_undo());
    assert!(session.redo());
    assert_eq!(session.document, created);
    assert!(session.redo());
    assert_eq!(session.document, edited);
}

#[tokio::test]
async fn native_save_and_reopen_keep_shot_camera_action_and_proxy_asset_references() {
    let temporary = TemporaryDirectory::new();
    let (mut session, shot) = fixture(temporary.root.clone());
    let metadata = install_shot(&mut session, shot.clone(), "Create Shot");
    let before = session.document.clone();
    let asset_ids: BTreeSet<_> = before.assets.keys().cloned().collect();
    let path = temporary.root.join("arrival.mythscene");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    let (reopened, loaded) = workflow::open(path).await.unwrap();

    assert!(!saved.is_dirty());
    assert!(!reopened.is_dirty());
    assert_eq!(previs::read(&reopened.document).unwrap(), metadata);
    previs::validate_references(&reopened.document, &shot).unwrap();
    assert_eq!(
        reopened.document.editor_metadata["other-tool"],
        before.editor_metadata["other-tool"]
    );
    assert_eq!(reopened.document.animation, before.animation);
    assert_eq!(reopened.document.assets, saved.document.assets);
    assert_eq!(
        reopened
            .document
            .assets
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>(),
        asset_ids
    );
    assert!(loaded.node(&shot.camera).is_some());
    assert!(loaded.node(&shot.actions[0].player).is_some());
    for node in &before.nodes {
        let restored = reopened
            .document
            .nodes
            .iter()
            .find(|value| value.id == node.id)
            .unwrap();
        assert_eq!(restored.children, node.children);
        assert_eq!(restored.transform, node.transform);
        assert_eq!(restored.mesh, node.mesh);
        if let Some(mesh) = &restored.mesh {
            assert!(
                loaded
                    .bindings
                    .assets
                    .geometries
                    .contains_key(&mesh.geometry)
            );
            assert!(
                loaded
                    .bindings
                    .assets
                    .materials
                    .contains_key(&mesh.material)
            );
        }
    }
}

#[test]
fn deleted_camera_and_action_are_diagnosed_without_removing_the_shot() {
    let (mut session, shot) = fixture(".".into());
    let metadata = install_shot(&mut session, shot.clone(), "Create Shot");
    let intact = session.document.clone();

    session.selected = Some(shot.camera.clone());
    assert!(session.delete_selected().unwrap());
    let error = previs::validate_references(&session.document, &shot).unwrap_err();
    assert!(error.contains("camera"), "unexpected diagnostic: {error}");
    assert_eq!(previs::read(&session.document).unwrap(), metadata);
    // Saving structurally valid metadata is allowed while its reference is broken.
    assert_eq!(
        previs::write(&session.document, &metadata).unwrap(),
        session.document
    );
    assert!(session.undo());
    assert_eq!(session.document, intact);
    previs::validate_references(&session.document, &shot).unwrap();

    let action = &shot.actions[0];
    let candidate = remove_action(&session.document, &action.player, &action.action, true).unwrap();
    session
        .apply_document("Delete referenced action", candidate)
        .unwrap();
    let error = previs::validate_references(&session.document, &shot).unwrap_err();
    assert!(error.contains("action"), "unexpected diagnostic: {error}");
    assert_eq!(previs::read(&session.document).unwrap(), metadata);
    let serialized = serde_json::to_string(&session.document).unwrap();
    let restored = SceneDocument::from_json(&serialized).unwrap();
    assert_eq!(previs::read(&restored).unwrap(), metadata);
    assert!(previs::validate_references(&restored, &shot).is_err());
    assert!(session.undo());
    assert_eq!(session.document, intact);
    previs::validate_references(&session.document, &shot).unwrap();
}

#[test]
fn one_undo_removes_every_proxy_part_and_restores_selection_and_assets() {
    for kind in ProxyKind::ALL {
        let mut session = EditorSession::new(".".into()).unwrap();
        let before = session.document.clone();
        let previous_selection = session.selected.clone();
        let (candidate, root_id) = add_proxy(&before, kind, [2.0, 0.0, -1.0]).unwrap();
        let added_ids: BTreeSet<_> = candidate
            .nodes
            .iter()
            .filter(|node| !before.nodes.iter().any(|existing| existing.id == node.id))
            .map(|node| node.id.clone())
            .collect();
        assert!(
            added_ids.len() > 1,
            "a proxy must contain its root and visible parts"
        );
        session.apply_document("Add proxy", candidate).unwrap();
        session.selected = Some(root_id.clone());
        let added = session.document.clone();
        assert_eq!(session.undo_label(), Some("Add proxy"));

        assert!(session.undo());
        assert_eq!(session.document, before);
        assert_eq!(session.selected, previous_selection);
        assert!(!session.can_undo());
        assert!(
            session
                .document
                .nodes
                .iter()
                .all(|node| !added_ids.contains(&node.id))
        );
        assert!(session.redo());
        assert_eq!(session.document, added);
        assert_eq!(session.selected, Some(root_id));
    }
}

#[test]
fn malformed_or_future_metadata_cannot_be_replaced_or_enter_scene_history() {
    for value in [
        serde_json::json!({ "version": 2, "shots": [] }),
        serde_json::json!({ "version": 1, "shots": [{ "id": "unfinished" }] }),
        serde_json::json!({ "version": 1, "shots": [], "unknown_future_field": true }),
    ] {
        let mut document = SceneDocument::new();
        document
            .editor_metadata
            .insert(previs::METADATA_KEY.into(), value);
        let session = EditorSession::from_document(document.clone(), ".".into(), None).unwrap();
        assert!(previs::read(&session.document).is_err());
        assert!(previs::write(&session.document, &PrevisDocument::default()).is_err());
        assert_eq!(session.document, document);
        assert!(!session.can_undo());
    }
}
