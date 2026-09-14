//! Real GLB import regression: registered clips have an authored startup policy,
//! while editor transport and explicit clip preview operate on an isolated scene.
#![cfg(not(target_arch = "wasm32"))]

use std::path::PathBuf;

use myth::resources::Input;
use myth_editor::animation::preview::PreviewCommand;
use myth_editor::animation::preview::PreviewController;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{LoadedScene, TransformDocument};

async fn imported_fixture(relative_path: &str) -> (EditorSession, String) {
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let path = repository.join(relative_path);
    assert!(
        path.is_file(),
        "the versioned GLB regression fixture must exist"
    );
    let session = EditorSession::new(repository).unwrap();
    let (session, editing_runtime) = workflow::import(session, path).await.unwrap();
    let player = session.selected.clone().unwrap();
    drop(editing_runtime);
    (session, player)
}

fn poses(loaded: &LoadedScene) -> Vec<TransformDocument> {
    loaded
        .bindings
        .nodes
        .values()
        .map(|handle| {
            TransformDocument::from_runtime(&loaded.scene.node(*handle).unwrap().transform).unwrap()
        })
        .collect()
}

#[tokio::test]
async fn explicit_play_of_imported_glb_advances_without_changing_disabled_startup() {
    let (session, player) = imported_fixture("examples/assets/prism_folio/prism_folio.glb").await;
    let actions = &session.document.animation.players[&player].actions;
    assert_eq!(actions.len(), 1, "the Folio fixture has exactly one clip");
    let action = actions.keys().next().unwrap().clone();
    let authored = session.document.clone();
    let player_settings = &authored.animation.players[&player];
    let settings = &player_settings.actions[&action];
    assert!(player_settings.enabled);
    assert!(!settings.enabled);
    assert!(!settings.paused);
    assert!(settings.weight > 0.0);
    assert!(settings.time_scale > 0.0 && player_settings.time_scale > 0.0);
    let mut loaded = workflow::instantiate_preview(&authored, &session.asset_base)
        .await
        .unwrap();
    let mut controller = PreviewController::default();
    controller.reset();
    let initial = controller.status(&loaded);
    assert!(!initial.paused);
    assert!(!initial.actions[&player][&action].enabled);
    let start_time = initial.actions[&player][&action].time;
    let rest = poses(&loaded);
    for _ in 0..20 {
        controller.advance(&mut loaded, &Input::default(), 1.0 / 60.0);
    }
    assert!(
        (controller.status(&loaded).actions[&player][&action].time - start_time).abs()
            < f32::EPSILON
    );
    assert_eq!(poses(&loaded), rest);

    let seek_time = initial.actions[&player][&action].duration * 0.25;
    controller
        .apply(
            PreviewCommand::Seek {
                player: player.clone(),
                action: action.clone(),
                time: seek_time,
            },
            &mut loaded,
            &Input::default(),
        )
        .unwrap();
    let inspected = controller.status(&loaded);
    assert!(inspected.paused);
    assert!(!inspected.actions[&player][&action].enabled);
    assert!((inspected.actions[&player][&action].time - seek_time).abs() < 1.0e-5);
    assert_ne!(
        poses(&loaded),
        rest,
        "the imported GLB must actually change pose when sampled"
    );

    // Resume is a simulation transport operation. An authored disabled action
    // remains disabled until an explicit action-preview/enable command is used.
    controller
        .apply(PreviewCommand::Resume, &mut loaded, &Input::default())
        .unwrap();
    controller.advance(&mut loaded, &Input::default(), 1.0 / 30.0);
    assert!((controller.status(&loaded).actions[&player][&action].time - seek_time).abs() < 1.0e-5);
    controller
        .apply(
            PreviewCommand::PlayAction {
                player: player.clone(),
                action: action.clone(),
            },
            &mut loaded,
            &Input::default(),
        )
        .unwrap();
    let started = controller.status(&loaded);
    assert!(!started.paused);
    assert!(started.actions[&player][&action].enabled);
    assert!(
        (started.actions[&player][&action].time - seek_time).abs() < 1.0e-5,
        "explicit Play continues the inspected cursor"
    );
    let before_play = poses(&loaded);
    let dt = initial.actions[&player][&action].duration * 0.1;
    controller.advance(&mut loaded, &Input::default(), dt);
    assert!(
        (controller.status(&loaded).actions[&player][&action].time - (seek_time + dt)).abs()
            < 1.0e-4
    );
    assert_ne!(
        poses(&loaded),
        before_play,
        "the real imported animation must visibly advance"
    );
    assert_eq!(loaded.bindings.animation, authored.animation);
    assert_eq!(session.document, authored);

    let directory = Directory::new();
    let path = directory.0.join("imported.myth-scene.json");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    assert_eq!(saved.document.animation, authored.animation);
    let (reopened, _) = workflow::open(path).await.unwrap();
    assert_eq!(reopened.document.animation, authored.animation);
    assert!(!reopened.document.animation.players[&player].actions[&action].enabled);
    assert!(!reopened.is_dirty());
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-import-preview-{}",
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
                .starts_with("myth-editor-import-preview-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn selecting_one_imported_clip_solos_its_player_and_scrubbing_can_resume() {
    let (session, player) = imported_fixture("examples/assets/Michelle.glb").await;
    let authored = session.document.clone();
    assert_eq!(authored.animation.players[&player].actions.len(), 2);
    assert!(
        authored.animation.players[&player]
            .actions
            .values()
            .all(|action| !action.enabled)
    );
    let mut loaded = workflow::instantiate_preview(&authored, &session.asset_base)
        .await
        .unwrap();
    let player_handle = loaded.bindings.nodes[&player];
    let mixer = loaded
        .scene
        .animation_mixers
        .get_mut(player_handle)
        .unwrap();
    // A deliberate runtime stop must not leave the explicit Play action inert.
    mixer.time_scale = 0.0;
    mixer
        .action("SambaDance")
        .unwrap()
        .set_time_scale(0.0)
        .set_weight(0.0);
    let mut controller = PreviewController::default();
    controller
        .apply(
            PreviewCommand::PlayAction {
                player: player.clone(),
                action: "SambaDance".into(),
            },
            &mut loaded,
            &Input::default(),
        )
        .unwrap();
    controller.advance(&mut loaded, &Input::default(), 0.1);
    let dancing = controller.status(&loaded);
    assert!(!dancing.paused);
    assert!(dancing.actions[&player]["SambaDance"].enabled);
    assert!(!dancing.actions[&player]["TPose"].enabled);
    assert!((dancing.actions[&player]["SambaDance"].weight - 1.0).abs() < f32::EPSILON);
    assert!((dancing.actions[&player]["SambaDance"].time - 0.1).abs() < 1.0e-5);
    let poses_before_switch = poses(&loaded);

    controller
        .apply(
            PreviewCommand::PlayAction {
                player: player.clone(),
                action: "TPose".into(),
            },
            &mut loaded,
            &Input::default(),
        )
        .unwrap();
    controller.advance(&mut loaded, &Input::default(), 1.0 / 120.0);
    let solo = controller.status(&loaded);
    assert!(!solo.actions[&player]["SambaDance"].enabled);
    assert!(solo.actions[&player]["TPose"].enabled);
    assert_ne!(poses(&loaded), poses_before_switch);
    let duration = solo.actions[&player]["TPose"].duration;
    let seek_time = duration * 0.5;
    controller
        .apply(
            PreviewCommand::Seek {
                player: player.clone(),
                action: "TPose".into(),
                time: seek_time,
            },
            &mut loaded,
            &Input::default(),
        )
        .unwrap();
    assert!(controller.status(&loaded).paused);
    assert!(controller.status(&loaded).actions[&player]["TPose"].enabled);
    controller
        .apply(PreviewCommand::Resume, &mut loaded, &Input::default())
        .unwrap();
    controller.advance(&mut loaded, &Input::default(), duration * 0.1);
    let resumed = controller.status(&loaded);
    assert!(!resumed.paused);
    assert!((resumed.actions[&player]["TPose"].time - duration * 0.6).abs() < 1.0e-5);
    assert!(!resumed.actions[&player]["SambaDance"].enabled);
    assert_eq!(loaded.bindings.animation, authored.animation);
    assert_eq!(session.document, authored);
}

/// User-provided models stay outside the repository. Run this opt-in regression
/// with MYTH_EDITOR_REGRESSION_GLB pointing at a large animated GLB/glTF file.
#[tokio::test]
#[ignore = "requires MYTH_EDITOR_REGRESSION_GLB; exercises large-model save and recovery"]
async fn large_local_import_saves_recovers_and_keeps_authoring_during_play() {
    use myth_editor::scene::recovery;
    use sha2::{Digest, Sha256};

    let source = PathBuf::from(
        std::env::var_os("MYTH_EDITOR_REGRESSION_GLB")
            .expect("set MYTH_EDITOR_REGRESSION_GLB to an animated GLB/glTF"),
    );
    let original_source = Sha256::digest(std::fs::read(&source).unwrap());
    let directory = Directory::new();
    let session = EditorSession::new(directory.0.clone()).unwrap();
    let (mut session, mut authored_runtime) =
        workflow::import(session, source.clone()).await.unwrap();
    let player = session.selected.clone().unwrap();
    let before_edit = session.document.clone();
    let mut edited = before_edit.clone();
    let node = edited
        .nodes
        .iter_mut()
        .find(|node| node.id == player)
        .unwrap();
    node.transform.translation = [10.0, 0.0, 0.0];
    node.transform.scale = [3.0; 3];
    session
        .apply_document("Place imported model", edited)
        .unwrap();
    myth_editor::scene::runtime_sync::patch(&mut authored_runtime, &before_edit, &session.document)
        .unwrap();
    let action = session.document.animation.players[&player]
        .actions
        .keys()
        .next()
        .expect("animated model")
        .clone();
    let authored = session.document.clone();
    let poses_before = poses(&authored_runtime);
    let bounds_before = authored_runtime
        .scene
        .subtree_world_bounds(
            authored_runtime.bindings.nodes[&player],
            &authored_runtime.assets,
        )
        .expect("import has geometry");
    let scene_bytes = authored.to_json().unwrap().len();
    assert!(
        scene_bytes < 64 * 1024 * 1024,
        "scene must fit the existing IO limit: {scene_bytes}"
    );

    // Keep authoring alive during the same edit -> scene Play -> selected Play
    // transition as the desktop app; authoring and preview use separate storage.
    let mut preview = workflow::instantiate_preview(&authored, &session.asset_base)
        .await
        .unwrap();
    let mut controller = PreviewController::default();
    controller.advance(&mut preview, &Input::default(), 1.0 / 60.0);
    assert_eq!(poses(&preview), poses_before);
    controller
        .apply(
            PreviewCommand::PlayAction {
                player: player.clone(),
                action: action.clone(),
            },
            &mut preview,
            &Input::default(),
        )
        .unwrap();
    for _ in 0..60 {
        controller.advance(&mut preview, &Input::default(), 1.0 / 60.0);
    }
    preview.scene.prepare_render();
    assert!(controller.status(&preview).actions[&player][&action].time > 0.0);
    assert_ne!(poses(&preview), poses_before);
    assert_eq!(poses(&authored_runtime), poses_before);
    let bounds_after = authored_runtime
        .scene
        .subtree_world_bounds(
            authored_runtime.bindings.nodes[&player],
            &authored_runtime.assets,
        )
        .unwrap();
    assert_eq!(bounds_after.min, bounds_before.min);
    assert_eq!(bounds_after.max, bounds_before.max);

    let snapshot = recovery::create(&directory.0, &session).await.unwrap();
    assert_eq!(session.document, authored);
    let (restored, _) = recovery::restore(&snapshot).await.unwrap();
    assert_eq!(restored.document.animation, authored.animation);
    assert_eq!(restored.document.editor_metadata, authored.editor_metadata);
    assert_eq!(poses(&authored_runtime), poses_before);
    let destination = directory.0.join("large-import.myth-scene.json");
    workflow::save(session, destination.clone()).await.unwrap();
    let stored = myth_scene_io::SceneFileDocument::read_from_file(&destination).unwrap();
    let json_bytes = std::fs::metadata(&destination).unwrap().len();
    let animation_bytes: u64 = stored
        .animation_sources()
        .values()
        .map(|source| source.byte_length)
        .sum();
    println!(
        "Large model scene description: {json_bytes} bytes; animation payloads: {animation_bytes} bytes"
    );
    assert!(
        json_bytes < 2 * 1024 * 1024,
        "dense samples must not remain in scene JSON or import metadata"
    );
    assert!(!stored.animation_sources().is_empty());
    let (reopened, _) = workflow::open(destination).await.unwrap();
    assert_eq!(reopened.document.animation, authored.animation);
    assert_eq!(reopened.document.editor_metadata, authored.editor_metadata);
    assert_eq!(
        Sha256::digest(std::fs::read(source).unwrap()),
        original_source
    );
}
