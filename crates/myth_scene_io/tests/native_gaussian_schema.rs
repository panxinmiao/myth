#![cfg(not(target_arch = "wasm32"))]

use myth_scene_io::{
    BehaviorDocument, BehaviorOwner, BehaviorPhase, NodeDocument, SCENE_VERSION, SceneDocument,
    SceneFileDocument, SceneIoError,
};

fn scene() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("root"));
    document.roots.push("root".into());
    document
}

#[test]
fn both_readers_require_the_current_scene_version() {
    let document = scene();
    let current = document.to_json().unwrap();
    assert_eq!(SceneDocument::from_json(&current).unwrap(), document);
    assert_eq!(
        SceneFileDocument::from_json(&current)
            .unwrap()
            .hydrate(std::path::Path::new("."))
            .unwrap(),
        document
    );

    let mut value = serde_json::to_value(&document).unwrap();
    for version in (0..SCENE_VERSION).chain([SCENE_VERSION + 1]) {
        value["version"] = version.into();
        let json = value.to_string();
        for error in [
            SceneDocument::from_json(&json).unwrap_err(),
            SceneFileDocument::from_json(&json).unwrap_err(),
        ] {
            assert!(
                matches!(error, SceneIoError::Unsupported(ref message)
                    if message.contains(&format!("version {version} ("))
                        && message.contains(&format!("expected myth-scene version {SCENE_VERSION}"))),
                "{error}"
            );
        }
    }
}

#[cfg(feature = "3dgs")]
#[test]
fn current_scene_accepts_native_gaussian_descriptions_without_loading_assets() {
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
fn current_scene_preserves_and_requires_explicit_behavior_identity_and_settings() {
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
    let value = serde_json::to_value(&document).unwrap();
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

    for key in ["id", "owner", "enabled", "phase"] {
        let mut missing = value.clone();
        missing["behaviors"][0].as_object_mut().unwrap().remove(key);
        let json = missing.to_string();
        assert!(SceneDocument::from_json(&json).is_err());
        assert!(SceneFileDocument::from_json(&json).is_err());
    }
}
