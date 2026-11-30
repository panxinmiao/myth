#![cfg(not(target_arch = "wasm32"))]

use myth_scene_io::{
    BehaviorDocument, BehaviorOwner, BehaviorPhase, NodeDocument, SCENE_VERSION, SceneDocument,
    SceneFileDocument,
};

fn scene() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("root"));
    document.roots.push("root".into());
    document
}

fn versioned(document: &SceneDocument, version: u32) -> serde_json::Value {
    let mut value = serde_json::to_value(document).unwrap();
    value["version"] = version.into();
    if version == 1 {
        for key in ["animation", "behaviors", "world_markers"] {
            value.as_object_mut().unwrap().remove(key);
        }
    }
    value
}

#[test]
fn both_readers_upgrade_all_previous_versions_to_current() {
    let document = scene();
    for version in 1..SCENE_VERSION {
        let json = versioned(&document, version).to_string();
        let inline = SceneDocument::from_json(&json).unwrap();
        let stored = SceneFileDocument::from_json(&json).unwrap();
        let hydrated = stored.hydrate(std::path::Path::new(".")).unwrap();
        assert_eq!(inline.version, SCENE_VERSION);
        assert_eq!(hydrated.version, SCENE_VERSION);
        assert_eq!(inline.nodes, document.nodes);
        assert_eq!(hydrated.nodes, document.nodes);
    }
    let future = versioned(&document, SCENE_VERSION + 1).to_string();
    assert!(SceneDocument::from_json(&future).is_err());
    assert!(SceneFileDocument::from_json(&future).is_err());
}

#[test]
fn affine_overrides_and_playback_settings_require_scene_v12() {
    let mut affine = versioned(&scene(), 11);
    affine["nodes"][0]["local_affine_override"] =
        serde_json::json!([1.0, 0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 1.0, 12.0, 0.0, 0.0]);
    let mut playback = versioned(&scene(), 11);
    playback["animation"]["players"] = serde_json::json!({
        "root": {
            "time_scale": 1.0,
            "enabled": true,
            "actions": {
                "walk": {
                    "clip": "walk", "targets": [], "start_time": 0.0, "time_scale": 1.0,
                    "weight": 1.0, "loop_mode": "loop", "enabled": true, "paused": false,
                    "playback_policy": "frame_crossings", "loop_limit": 2, "event_layer": 7
                }
            }
        }
    });
    for (value, field) in [
        (affine, "local affine overrides"),
        (playback, "animation playback settings"),
    ] {
        let json = value.to_string();
        for error in [
            SceneDocument::from_json(&json).unwrap_err(),
            SceneFileDocument::from_json(&json).unwrap_err(),
        ] {
            let message = error.to_string();
            assert!(
                message.contains(field) && message.contains("version 12"),
                "{error}"
            );
        }
    }
}

#[test]
fn native_gaussian_sources_cannot_claim_an_older_scene_version() {
    let document = scene();
    for version in 1..=6 {
        let mut value = versioned(&document, version);
        value["assets"]["canopy"] = serde_json::json!({
            "kind": "gaussian",
            "data": {"type": "native", "uri": "canopy.myth-gaussian"}
        });
        let json = value.to_string();
        for error in [
            SceneDocument::from_json(&json).unwrap_err(),
            SceneFileDocument::from_json(&json).unwrap_err(),
        ] {
            assert!(error.to_string().contains("version 7"), "{error}");
        }
    }
}

#[cfg(feature = "3dgs")]
#[test]
fn version_seven_accepts_native_gaussian_descriptions_without_loading_assets() {
    use myth_scene_io::{AssetDocument, GaussianSourceDocument};

    let mut document = scene();
    document.assets.insert(
        "canopy".into(),
        AssetDocument::Gaussian(GaussianSourceDocument::Native {
            uri: "not-loaded/canopy.myth-gaussian".into(),
        }),
    );
    let json = document.to_json().unwrap();
    let inline = SceneDocument::from_json(&json).unwrap();
    let stored = SceneFileDocument::from_json(&json).unwrap();
    let hydrated = stored.hydrate(std::path::Path::new(".")).unwrap();
    assert_eq!(inline.assets, document.assets);
    assert_eq!(stored.assets(), &document.assets);
    assert_eq!(hydrated.assets, document.assets);
}

#[test]
fn version_six_preserves_explicit_behavior_identity_and_settings() {
    let mut document = scene();
    let mut behavior =
        BehaviorDocument::new("project.custom", 3, serde_json::json!({"duration": 4.0}));
    behavior.id = "authored/movement".into();
    behavior.owner = BehaviorOwner::Node("root".into());
    behavior.enabled = false;
    behavior.phase = BehaviorPhase::AfterAnimation;
    behavior.state = Some(serde_json::json!({"elapsed": 1.5}));
    behavior.node_refs.insert("target".into(), "root".into());
    document.behaviors.push(behavior);
    let value = versioned(&document, 6);
    let json = value.to_string();
    let inline = SceneDocument::from_json(&json).unwrap();
    let stored = SceneFileDocument::from_json(&json).unwrap();
    let hydrated = stored.hydrate(std::path::Path::new(".")).unwrap();
    assert_eq!(inline.behaviors, document.behaviors);
    assert_eq!(hydrated.behaviors, document.behaviors);
    let reread = SceneFileDocument::from_json(&stored.to_json().unwrap())
        .unwrap()
        .hydrate(std::path::Path::new("."))
        .unwrap();
    assert_eq!(reread.behaviors, document.behaviors);

    // v6 requires explicit fields; it must never be repaired with legacy IDs.
    for key in ["id", "owner", "enabled", "phase"] {
        let mut missing = value.clone();
        missing["behaviors"][0].as_object_mut().unwrap().remove(key);
        let json = missing.to_string();
        assert!(SceneDocument::from_json(&json).is_err());
        assert!(SceneFileDocument::from_json(&json).is_err());
    }
}

#[test]
fn legacy_behavior_identity_upgrade_still_runs_for_versions_two_through_five() {
    let mut document = scene();
    document.behaviors.push(BehaviorDocument::new(
        "project.legacy",
        2,
        serde_json::json!({"speed": 1.5}),
    ));
    for version in 2..=5 {
        let mut value = versioned(&document, version);
        for key in ["id", "owner", "enabled", "phase"] {
            value["behaviors"][0].as_object_mut().unwrap().remove(key);
        }
        let json = value.to_string();
        let inline = SceneDocument::from_json(&json).unwrap();
        let hydrated = SceneFileDocument::from_json(&json)
            .unwrap()
            .hydrate(std::path::Path::new("."))
            .unwrap();
        for upgraded in [inline, hydrated] {
            assert_eq!(upgraded.version, SCENE_VERSION);
            let behavior = &upgraded.behaviors[0];
            assert_eq!(behavior.id, "legacy/behavior/0");
            assert_eq!(behavior.owner, BehaviorOwner::Scene);
            assert!(behavior.enabled);
            assert_eq!(behavior.phase, BehaviorPhase::BeforeAnimation);
            assert_eq!(behavior.params, document.behaviors[0].params);
            assert_eq!(behavior.version, 2);
        }
    }
}
