//! Memory Grove uses the normal editor IO and shared project-host registries.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use myth::assets::native_gaussian::{decode_gaussian, encode_gaussian};
use myth::prelude::GaussianReveal;
use myth_editor::scene::session::EditorSession;
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_editor::scene::workflow;
use myth_scene_io::{AssetDocument, BehaviorCodec, GaussianSourceDocument, SceneDocument};
use sha2::{Digest, Sha256};
use showcase::editor_support::grove::{GroveCodec, GroveParams, GroveShadows, GroveState, TYPE_ID};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("myth-grove-io-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-grove-io-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn source(document: &SceneDocument) -> &str {
    let AssetDocument::Gaussian(GaussianSourceDocument::Native { uri }) =
        &document.assets["showcase/canopy-source"]
    else {
        panic!("expected portable native canopy")
    };
    uri
}

fn state(document: &SceneDocument, index: usize) -> GroveState {
    serde_json::from_value(document.behaviors[index].state.clone().unwrap()).unwrap()
}

#[tokio::test]
async fn full_canopy_save_moves_native_data_beside_scene_and_reopens_without_staging() {
    let root = showcase_scenes::bundled_asset_root();
    let mut document = showcase_scenes::grove::build(&root).await.unwrap();
    assert!(document.to_json().unwrap().len() < 4 * 1024 * 1024);
    assert_eq!(document.behaviors[0].type_id, TYPE_ID);
    assert_eq!(
        document
            .nodes
            .iter()
            .filter(|node| node.gaussian.is_some())
            .count(),
        1
    );
    let bytes = std::fs::read(source(&document)).unwrap();
    let native = decode_gaussian(&bytes).unwrap();
    assert_eq!(native.num_points(), 39_600);
    let reference = showcase::grove::load_canopy(showcase::grove::CANOPY_BYTES, false).unwrap();
    assert_eq!(bytes, encode_gaussian(&reference).unwrap());
    let directory = Directory::new();
    let staging = directory.0.join("temporary.myth-gaussian");
    std::fs::write(&staging, &bytes).unwrap();
    document.assets.insert(
        "showcase/canopy-source".into(),
        AssetDocument::Gaussian(GaussianSourceDocument::Native {
            uri: staging.to_string_lossy().replace('\\', "/"),
        }),
    );
    let original_dir = directory.0.join("original");
    std::fs::create_dir(&original_dir).unwrap();
    let session = EditorSession::from_document(document, root, None).unwrap();
    let (saved, _) = workflow::save(session, original_dir.join("grove.mythscene"))
        .await
        .unwrap();
    assert!(source(&saved.document).starts_with("grove.mythscene.assets/"));
    assert!(saved.document.to_json().unwrap().len() < bytes.len());
    std::fs::remove_file(staging).unwrap();
    let moved_dir = directory.0.join("moved");
    std::fs::rename(original_dir, &moved_dir).unwrap();
    let (reopened, runtime) = workflow::open(moved_dir.join("grove.mythscene"))
        .await
        .unwrap();
    assert_eq!(reopened.document, saved.document);
    let asset = runtime
        .assets
        .gaussian_assets
        .get(runtime.bindings.assets.gaussians["showcase/canopy-source"])
        .unwrap();
    assert_eq!(encode_gaussian(&asset).unwrap(), bytes);
    assert!(runtime.behavior_diagnostics.is_empty());
}

#[tokio::test]
async fn one_shot_reveal_pause_resume_snapshot_and_independent_instances() {
    let root = showcase_scenes::bundled_asset_root();
    let mut document = showcase_scenes::grove::build(&root).await.unwrap();
    document.behaviors[0].params["shadow_mode"] = serde_json::json!("off");
    document.behaviors[0].params["move_light"] = serde_json::json!(true);
    let copies: Vec<_> = document
        .nodes
        .iter()
        .cloned()
        .map(|mut node| {
            node.id.push_str("/copy");
            for child in &mut node.children {
                child.push_str("/copy");
            }
            node
        })
        .collect();
    document.nodes.extend(copies);
    document.roots.extend(
        document
            .roots
            .clone()
            .into_iter()
            .map(|id| format!("{id}/copy")),
    );
    let mut behavior = document.behaviors[0].clone();
    behavior.id.push_str("/copy");
    behavior.params["shadow_mode"] = serde_json::json!("natural");
    behavior.params["reveal_seconds"] = serde_json::json!(2.0);
    for id in behavior.node_refs.values_mut() {
        id.push_str("/copy");
    }
    document.behaviors.push(behavior);
    let mut registries = myth_scene_io::SceneRegistries::default();
    showcase::editor_support::register(&mut registries).unwrap();
    let mut runtime = document
        .instantiate_with_registries(&root, &registries)
        .await
        .unwrap();
    showcase_scenes::advance_reference(&mut runtime.scene, 1.0);
    let first = runtime.snapshot().unwrap();
    assert_eq!(state(&first, 0).reveal_time, 1.0);
    assert_eq!(state(&first, 1).reveal_time, 1.0);
    let canopy = runtime.bindings.nodes["showcase/canopy"];
    let second_canopy = runtime.bindings.nodes["showcase/canopy/copy"];
    assert_eq!(runtime.scene.gaussian_cast_shadows(canopy), Some(false));
    assert_eq!(
        runtime.scene.gaussian_cast_shadows(second_canopy),
        Some(true)
    );
    let id = &document.behaviors[0].id;
    assert!(runtime.scene.set_behavior_enabled(id, false));
    showcase_scenes::advance_reference(&mut runtime.scene, 3.0);
    let paused = runtime.snapshot().unwrap();
    assert_eq!(state(&paused, 0).reveal_time, 1.0);
    assert_eq!(state(&paused, 1).reveal_time, 2.0);
    assert!(runtime.scene.set_behavior_enabled(id, true));
    let resumed_document = runtime.snapshot().unwrap();
    let mut restored = resumed_document
        .instantiate_with_registries(&root, &registries)
        .await
        .unwrap();
    showcase_scenes::advance_reference(&mut restored.scene, 0.5);
    assert_eq!(state(&restored.snapshot().unwrap(), 0).reveal_time, 1.5);
    showcase_scenes::advance_reference(&mut restored.scene, 30.0);
    let complete = restored.snapshot().unwrap();
    assert_eq!(state(&complete, 0).reveal_time, 4.0);
    assert_eq!(state(&complete, 1).reveal_time, 2.0);
    assert!(restored.scene.behavior_diagnostics().is_empty());
    let instance = restored
        .scene
        .gaussian_instance(restored.bindings.nodes["showcase/canopy"])
        .unwrap();
    let GaussianReveal::Radial(reveal) = instance.presentation.reveal else {
        panic!("radial reveal")
    };
    assert_eq!(reveal.progress(), 1.0);
}

#[tokio::test]
async fn four_shadow_comparisons_and_points_are_editable_and_persisted() {
    let root = showcase_scenes::bundled_asset_root();
    let document = showcase_scenes::grove::build(&root).await.unwrap();
    let mut registries = myth_scene_io::SceneRegistries::default();
    showcase::editor_support::register(&mut registries).unwrap();
    for (mode, cast, receive) in [
        (GroveShadows::Natural, true, true),
        (GroveShadows::Off, false, false),
        (GroveShadows::MeshToLeaves, false, true),
        (GroveShadows::LeavesToMesh, true, false),
    ] {
        let mut changed = document.clone();
        changed.behaviors[0].params = serde_json::to_value(GroveParams {
            shadow_mode: mode,
            points: true,
            ..Default::default()
        })
        .unwrap();
        let mut runtime = changed
            .instantiate_with_registries(&root, &registries)
            .await
            .unwrap();
        showcase_scenes::advance_reference(&mut runtime.scene, 0.25);
        let canopy = runtime.bindings.nodes["showcase/canopy"];
        assert_eq!(runtime.scene.gaussian_cast_shadows(canopy), Some(cast));
        assert_eq!(
            runtime
                .scene
                .gaussian_native_material(canopy)
                .unwrap()
                .receive_shadows(),
            receive
        );
        let snapshot = runtime.snapshot().unwrap();
        assert_eq!(snapshot.behaviors[0].params, changed.behaviors[0].params);
        let GaussianReveal::Radial(reveal) = runtime
            .scene
            .gaussian_instance(canopy)
            .unwrap()
            .presentation
            .reveal
        else {
            panic!()
        };
        assert!((reveal.progress() - 1.01 / 101.0).abs() < 0.000_001);
    }
    let mut bad = document.behaviors[0].clone();
    bad.params["reveal_seconds"] = serde_json::json!(-1);
    assert!(GroveCodec.validate(&bad).is_err());
    bad = document.behaviors[0].clone();
    bad.node_refs
        .insert("unrecognized".into(), "showcase/model".into());
    assert!(GroveCodec.validate(&bad).is_err());
}

#[tokio::test]
async fn owned_gaussian_registration_and_changed_native_data_save_through_normal_io() {
    let directory = Directory::new();
    let mut runtime = SceneDocument::new()
        .instantiate(&directory.0)
        .await
        .unwrap();
    let asset = showcase::grove::load_canopy(showcase::grove::CANOPY_BYTES, false).unwrap();
    let handle = runtime.assets.gaussian_assets.add(asset.clone());
    let node = runtime.scene.add_gaussian_asset("Authored canopy", handle);
    runtime.bindings.nodes.insert("canopy".into(), node);
    runtime.register_gaussian("native", handle).unwrap();
    assert!(runtime.register_gaussian("duplicate", handle).is_err());
    assert!(runtime.snapshot().is_err());
    let path = directory.0.join("owned.mythscene");
    runtime.save_to_file(&path).unwrap();
    let first = SceneDocument::read_from_file(&path).unwrap();
    let mut settings = asset.settings();
    settings.kernel_size = 0.75;
    runtime
        .assets
        .gaussian_assets
        .update(handle, asset.with_settings(settings).unwrap());
    assert!(
        runtime.snapshot().is_err(),
        "JSON snapshot must not ignore changed native data"
    );
    runtime.save_to_file(&path).unwrap();
    let second = SceneDocument::read_from_file(&path).unwrap();
    assert_ne!(first.assets["native"], second.assets["native"]);
    let reopened = second.instantiate(&directory.0).await.unwrap();
    assert_eq!(
        reopened
            .assets
            .gaussian_assets
            .get(reopened.bindings.assets.gaussians["native"])
            .unwrap()
            .settings(),
        settings
    );
}

#[tokio::test]
async fn failed_native_write_keeps_previous_scene_and_pending_registration_for_retry() {
    let directory = Directory::new();
    let mut runtime = SceneDocument::new()
        .instantiate(&directory.0)
        .await
        .unwrap();
    let asset = showcase::grove::load_canopy(showcase::grove::CANOPY_BYTES, false).unwrap();
    let bytes = encode_gaussian(&asset).unwrap();
    let handle = runtime.assets.gaussian_assets.add(asset);
    runtime.scene.add_gaussian_asset("Canopy", handle);
    runtime.register_gaussian("native", handle).unwrap();
    let before = runtime.bindings.asset_documents.clone();
    let path = directory.0.join("scene.mythscene");
    std::fs::write(&path, "previous scene file").unwrap();
    let assets = directory.0.join("scene.mythscene.assets");
    std::fs::create_dir(&assets).unwrap();
    let digest = Sha256::digest(&bytes);
    let conflict = assets.join(format!("{digest:x}.myth-gaussian"));
    std::fs::write(&conflict, "conflicting resource").unwrap();
    assert!(runtime.save_to_file(&path).is_err());
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "previous scene file"
    );
    assert_eq!(
        std::fs::read_to_string(&conflict).unwrap(),
        "conflicting resource"
    );
    assert_eq!(runtime.bindings.asset_documents, before);
    assert!(
        runtime.snapshot().is_err(),
        "pending registration must survive a failed save"
    );
    std::fs::remove_file(&conflict).unwrap();
    runtime.save_to_file(&path).unwrap();
    assert!(runtime.snapshot().is_ok());
    assert_eq!(std::fs::read(conflict).unwrap(), bytes);
}

#[tokio::test]
async fn editing_save_keeps_absent_runtime_state_and_preserves_explicit_resume_clocks() {
    let root = showcase_scenes::bundled_asset_root();
    let document = showcase_scenes::grove::build(&root).await.unwrap();
    assert!(document.behaviors[0].state.is_none());
    let directory = Directory::new();
    let path = directory.0.join("authoring.mythscene");
    let session = EditorSession::from_document(document, root.clone(), None).unwrap();
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    assert!(saved.document.behaviors[0].state.is_none());
    let (reopened, mut loaded) = workflow::open(path).await.unwrap();
    assert!(loaded.snapshot().unwrap().behaviors[0].state.is_none());
    showcase_scenes::advance_reference(&mut loaded.scene, 0.25);
    let playing = loaded.snapshot().unwrap();
    assert_eq!(state(&playing, 0).reveal_time, 0.25);
    let mut resumed = playing.clone();
    resumed.behaviors[0].enabled = false;
    let mut restored = workflow::instantiate_preview(&resumed, &reopened.asset_base)
        .await
        .unwrap();
    assert_eq!(
        restored.snapshot().unwrap().behaviors[0].state,
        playing.behaviors[0].state
    );
}
