#![allow(clippy::float_cmp)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use myth_assets::AssetServer;
use myth_core::NodeHandle;
use myth_resources::{Input, MaterialHandle};
use myth_scene::{Scene, SceneLogic};
use myth_scene_io::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoveParams {
    speed: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoveState {
    elapsed: f32,
}

struct MoveLogic {
    target: NodeHandle,
    material: MaterialHandle,
    speed: f32,
    elapsed: f32,
}

impl SceneLogic for MoveLogic {
    fn update(&mut self, scene: &mut Scene, _input: &Input, dt: f32) {
        self.elapsed += dt;
        self.speed += dt;
        scene
            .edit_node(self.target)
            .set_position(self.elapsed * self.speed, 0.0, 0.0);
    }
}

struct MoveCodec;

fn move_values(document: &BehaviorDocument) -> Result<(MoveParams, MoveState)> {
    let params: MoveParams = serde_json::from_value(document.params.clone())?;
    let state: MoveState = document
        .state
        .clone()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or(MoveState { elapsed: 0.0 });
    if !params.speed.is_finite()
        || params.speed <= 0.0
        || !state.elapsed.is_finite()
        || state.elapsed < 0.0
    {
        return Err(SceneIoError::Invalid("invalid mover speed/state".into()));
    }
    Ok((params, state))
}

impl BehaviorCodec for MoveCodec {
    type Logic = MoveLogic;

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        move_values(document)?;
        if document.node_refs.len() != 1
            || !document.node_refs.contains_key("target")
            || document.asset_refs.len() != 1
            || document.asset_refs.get("surface").map(|value| value.kind)
                != Some(BehaviorAssetKind::Material)
        {
            return Err(SceneIoError::Invalid(
                "mover needs exactly target and material surface references".into(),
            ));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<MoveLogic> {
        let (params, state) = move_values(document)?;
        Ok(MoveLogic {
            target: context.node("target")?,
            material: context.material("surface")?,
            speed: params.speed,
            elapsed: state.elapsed,
        })
    }

    fn capture(
        &self,
        logic: &MoveLogic,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        let mut payload = BehaviorPayload::from_params(&MoveParams { speed: logic.speed })?
            .with_state(&MoveState {
                elapsed: logic.elapsed,
            })?;
        payload
            .node_refs
            .insert("target".into(), context.node_id(logic.target)?);
        payload
            .asset_refs
            .insert("surface".into(), context.material(logic.material)?);
        Ok(payload)
    }
}

fn registries() -> SceneRegistries {
    let mut registries = SceneRegistries::default();
    registries
        .behaviors
        .register("tests.move", 1, MoveCodec)
        .unwrap();
    registries
}

fn moving_document() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("target"));
    document.roots.push("target".into());
    document.assets.insert(
        "surface".into(),
        AssetDocument::Material(MaterialDocument::unlit([0.2, 0.4, 0.6, 1.0])),
    );
    document.behaviors.push(BehaviorDocument {
        id: "behavior_roundtrip-behavior-1".into(),
        owner: myth_scene_io::BehaviorOwner::default(),
        enabled: true,
        phase: myth_scene_io::BehaviorPhase::default(),
        type_id: "tests.move".into(),
        version: 1,
        params: json!({"speed": 2.0}),
        state: Some(json!({"elapsed": 0.25})),
        node_refs: BTreeMap::from([("target".into(), "target".into())]),
        asset_refs: BTreeMap::from([(
            "surface".into(),
            BehaviorAssetReference {
                asset: "surface".into(),
                kind: BehaviorAssetKind::Material,
            },
        )]),
    });
    document
}

fn move_logic(scene: &Scene) -> &MoveLogic {
    let logic = scene.logic_instances().next().unwrap();
    let any: &dyn Any = logic;
    any.downcast_ref::<MoveLogic>().unwrap()
}

#[test]
fn legacy_behavior_ids_are_deterministic_unique_and_persisted_in_version_six() {
    let mut value = serde_json::to_value(moving_document()).unwrap();
    for key in ["id", "owner", "enabled", "phase"] {
        value["behaviors"][0].as_object_mut().unwrap().remove(key);
    }
    let duplicate = value["behaviors"][0].clone();
    value["behaviors"].as_array_mut().unwrap().push(duplicate);
    for version in 2..=5 {
        value["version"] = json!(version);
        let json = serde_json::to_string(&value).unwrap();
        let first = SceneDocument::from_json(&json).unwrap();
        let second = SceneDocument::from_json(&json).unwrap();
        assert_eq!(first.version, SCENE_VERSION);
        assert_eq!(first.behaviors, second.behaviors);
        assert_ne!(first.behaviors[0].id, first.behaviors[1].id);
        assert_eq!(first.behaviors[0].owner, BehaviorOwner::Scene);
        assert_eq!(first.behaviors[0].phase, BehaviorPhase::BeforeAnimation);
        assert!(first.behaviors[0].enabled);
        assert_eq!(
            SceneDocument::from_json(&first.to_json().unwrap()).unwrap(),
            first
        );
    }
    let mut duplicate = moving_document();
    duplicate.behaviors.push(duplicate.behaviors[0].clone());
    assert!(
        duplicate
            .validate()
            .unwrap_err()
            .to_string()
            .contains("duplicate behavior")
    );
}

#[tokio::test]
async fn editing_preserves_unknown_and_disabled_instances_by_id_without_executing() {
    let mut document = moving_document();
    document.behaviors[0].owner = BehaviorOwner::Node("target".into());
    document.behaviors[0].phase = BehaviorPhase::AfterAnimation;
    document.behaviors[0].enabled = false;
    let mut unknown = BehaviorDocument::new("project.custom", 7, json!({"settings":{"gain": 3.0}}));
    unknown.owner = BehaviorOwner::Node("target".into());
    unknown.state = Some(json!({"elapsed":42}));
    document.behaviors.insert(0, unknown.clone());
    let registry = registries();
    assert!(
        document
            .instantiate_with_registries(".", &registry)
            .await
            .err()
            .unwrap()
            .to_string()
            .contains("unregistered")
    );
    let mut loaded = document
        .instantiate_for_editing(".", &registry)
        .await
        .unwrap();
    assert_eq!(loaded.behavior_diagnostics.len(), 1);
    assert_eq!(loaded.behavior_diagnostics[0].id, unknown.id);
    assert_eq!(loaded.scene.behavior_instances().len(), 1);
    loaded.scene.prepare_render();
    loaded.scene.update(&Input::default(), 2.0);
    assert_eq!(move_logic(&loaded.scene).elapsed, 0.25);
    let snapshot = loaded.snapshot().unwrap();
    assert_eq!(snapshot.behaviors, document.behaviors);
    let mut reopened = snapshot
        .instantiate_for_editing(".", &registry)
        .await
        .unwrap();
    assert_eq!(reopened.snapshot().unwrap().behaviors, document.behaviors);
    assert!(reopened.scene.remove_behavior(&document.behaviors[1].id));
    assert_eq!(reopened.snapshot().unwrap().behaviors, [unknown.clone()]);
    reopened
        .bindings
        .registries
        .behaviors
        .register(
            "project.custom",
            7,
            StartupCodec(Arc::new(AtomicUsize::new(0))),
        )
        .unwrap();
    // Installing code alone does not instantiate or discard its preserved data.
    assert_eq!(reopened.snapshot().unwrap().behaviors, [unknown]);
}

#[tokio::test]
async fn deleting_runtime_owner_removes_known_and_preserved_unknown_components() {
    let mut document = SceneDocument::new();
    document.nodes = vec![NodeDocument::new("target"), NodeDocument::new("survivor")];
    document.roots = vec!["target".into(), "survivor".into()];
    let mut registry = SceneRegistries::default();
    register_standard_behaviors(&mut registry.behaviors).unwrap();
    let known = RotatorCodec
        .descriptor()
        .unwrap()
        .create_document(BehaviorOwner::Node("target".into()))
        .unwrap();
    let mut removed = BehaviorDocument::new("project.missing", 1, json!({}));
    removed.owner = BehaviorOwner::Node("target".into());
    removed.enabled = false;
    let scene_owned = BehaviorDocument::new("project.missing", 1, json!({"scope":"scene"}));
    let mut survivor_owned = BehaviorDocument::new("project.missing", 1, json!({"scope":"node"}));
    survivor_owned.owner = BehaviorOwner::Node("survivor".into());
    document.behaviors = vec![
        removed.clone(),
        scene_owned.clone(),
        known.clone(),
        survivor_owned.clone(),
    ];
    let mut loaded = document
        .instantiate_for_editing(".", &registry)
        .await
        .unwrap();
    assert_eq!(loaded.scene.behavior_instances().len(), 1);
    assert_eq!(loaded.bindings.preserved_behavior_ids.len(), 3);
    loaded.scene.remove_node(loaded.node("target").unwrap());
    assert_eq!(loaded.scene.behavior_instances().len(), 0);
    let snapshot = loaded.snapshot().unwrap();
    assert_eq!(snapshot.behaviors, [scene_owned, survivor_owned]);
    assert_eq!(snapshot.nodes.len(), 1);
    assert_eq!(snapshot.nodes[0].id, "survivor");
    assert!(!loaded.bindings.nodes.contains_key("target"));
    assert!(!loaded.bindings.preserved_behavior_ids.contains(&removed.id));
    assert!(snapshot.behaviors.iter().all(|item| item.id != known.id));
    assert_eq!(loaded.snapshot().unwrap(), snapshot);
    let mut reopened = snapshot
        .instantiate_for_editing(".", &registry)
        .await
        .unwrap();
    assert_eq!(reopened.snapshot().unwrap(), snapshot);
}

#[tokio::test]
async fn deleting_runtime_node_keeps_unknown_external_reference_protection() {
    for owner in [BehaviorOwner::Scene, BehaviorOwner::Node("survivor".into())] {
        let mut document = SceneDocument::new();
        document.nodes = vec![NodeDocument::new("target"), NodeDocument::new("survivor")];
        document.roots = vec!["target".into(), "survivor".into()];
        let mut behavior = BehaviorDocument::new("project.missing", 1, json!({}));
        behavior.owner = owner;
        behavior.node_refs.insert("target".into(), "target".into());
        document.behaviors.push(behavior.clone());
        let mut loaded = document
            .instantiate_for_editing(".", &SceneRegistries::default())
            .await
            .unwrap();
        loaded.scene.remove_node(loaded.node("target").unwrap());
        assert!(
            loaded
                .snapshot()
                .unwrap_err()
                .to_string()
                .contains("missing node")
        );
        // A failed save cannot commit partial cleanup or lose the raw component.
        assert_eq!(loaded.bindings.behaviors, [behavior.clone()]);
        assert!(
            loaded
                .bindings
                .preserved_behavior_ids
                .contains(&behavior.id)
        );
        assert!(loaded.bindings.nodes.contains_key("target"));
    }
}

struct StartupLogic(Arc<AtomicUsize>);
impl SceneLogic for StartupLogic {
    fn on_start(&mut self, _: &mut myth_scene::BehaviorContext<'_>) -> myth_scene::BehaviorResult {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
struct StartupCodec(Arc<AtomicUsize>);
impl BehaviorCodec for StartupCodec {
    type Logic = StartupLogic;
    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()
    }
    fn restore(&self, _: &BehaviorDocument, _: &BehaviorLoadContext<'_>) -> Result<StartupLogic> {
        Ok(StartupLogic(Arc::clone(&self.0)))
    }
    fn capture(&self, _: &StartupLogic, _: &BehaviorCaptureContext<'_>) -> Result<BehaviorPayload> {
        BehaviorPayload::from_params(&json!({}))
    }
}

#[tokio::test]
async fn restore_and_render_do_not_start_behaviors_and_disabled_instances_roundtrip() {
    let starts = Arc::new(AtomicUsize::new(0));
    let mut registry = SceneRegistries::default();
    registry
        .behaviors
        .register("test.startup", 1, StartupCodec(Arc::clone(&starts)))
        .unwrap();
    let mut document = SceneDocument::new();
    let mut first = BehaviorDocument::new("test.startup", 1, json!({}));
    first.enabled = false;
    first.phase = BehaviorPhase::AfterAnimation;
    let second = BehaviorDocument::new("test.startup", 1, json!({}));
    document.behaviors = vec![first.clone(), second];
    let mut loaded = document
        .instantiate_with_registries(".", &registry)
        .await
        .unwrap();
    loaded.scene.prepare_render();
    assert_eq!(starts.load(Ordering::Relaxed), 0);
    assert_eq!(loaded.snapshot().unwrap().behaviors, document.behaviors);
    loaded.scene.update(&Input::default(), 0.0);
    assert_eq!(starts.load(Ordering::Relaxed), 1);
    loaded.scene.set_behavior_enabled(&first.id, true);
    loaded.scene.update(&Input::default(), 0.0);
    assert_eq!(starts.load(Ordering::Relaxed), 2);
}

#[test]
fn standard_catalog_is_portable_typed_and_cannot_register_code() {
    let mut registry = BehaviorRegistry::default();
    register_standard_behaviors(&mut registry).unwrap();
    let catalog = registry.catalog();
    catalog.validate().unwrap();
    let decoded: BehaviorCatalog =
        serde_json::from_str(&serde_json::to_string(&catalog).unwrap()).unwrap();
    assert_eq!(decoded, catalog);
    let rotator = decoded
        .types
        .iter()
        .find(|kind| kind.type_id == "myth.rotator")
        .unwrap();
    assert!(rotator.create_document(BehaviorOwner::Scene).is_err());
    let mut instance = rotator
        .create_document(BehaviorOwner::Node("target".into()))
        .unwrap();
    rotator.validate_document(&instance).unwrap();
    instance.params["degrees_per_second"] = json!("fast");
    assert!(rotator.validate_document(&instance).is_err());
    let follower = decoded
        .types
        .iter()
        .find(|kind| kind.type_id == "myth.follow-camera")
        .unwrap();
    let instance = follower
        .create_document(BehaviorOwner::Node("camera".into()))
        .unwrap();
    assert_eq!(instance.phase, BehaviorPhase::AfterAnimation);
    assert!(follower.validate_document(&instance).is_err());
    assert!(BehaviorRegistry::default().validate(&[instance]).is_err());
    let mut duplicate = catalog.clone();
    duplicate.types.push(duplicate.types[0].clone());
    assert!(duplicate.validate().is_err());
    let mut bad = catalog;
    bad.types[0].fields.push(BehaviorFieldDescriptor {
        name: "broken".into(),
        label: "Broken".into(),
        description: String::new(),
        kind: BehaviorFieldKind::Float {
            min: Some(f64::NAN),
            max: None,
            step: 1.0,
        },
    });
    assert!(bad.validate().is_err());
}

#[tokio::test]
async fn follow_camera_reads_animated_target_after_animation_with_parent_transform() {
    let mut document = SceneDocument::new();
    let target = NodeDocument::new("target");
    let mut parent = NodeDocument::new("camera-parent");
    parent.transform.translation = [10.0, 0.0, 0.0];
    parent.children.push("camera".into());
    let mut camera = NodeDocument::new("camera");
    camera.camera = Some(
        CameraDocument::from_runtime(&myth_scene::Camera::new_perspective(60.0, 1.0, 0.1)).unwrap(),
    );
    document.nodes = vec![target, parent, camera];
    document.roots = vec!["target".into(), "camera-parent".into()];
    document
        .animation
        .rest_transforms
        .insert("target".into(), TransformDocument::default());
    document.animation.clips.insert(
        "move".into(),
        AnimationClipDocument {
            name: "Move".into(),
            duration: 1.0,
            events: Vec::new(),
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Translation,
                source_path: vec!["target".into()],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 1.0],
                values: AnimationValues::Vector3(vec![[0.0; 3], [4.0, 0.0, 0.0]]),
            }],
        },
    );
    document.animation.players.insert(
        "target".into(),
        AnimationPlayerDocument {
            actions: BTreeMap::from([(
                "Move".into(),
                AnimationActionDocument::new("move", vec!["target".into()]),
            )]),
            ..Default::default()
        },
    );
    let mut registries = SceneRegistries::default();
    register_standard_behaviors(&mut registries.behaviors).unwrap();
    let descriptor = FollowCameraCodec.descriptor().unwrap();
    let mut behavior = descriptor
        .create_document(BehaviorOwner::Node("camera".into()))
        .unwrap();
    behavior.node_refs.insert("target".into(), "target".into());
    document.behaviors.push(behavior);
    let mut loaded = document
        .instantiate_with_registries(".", &registries)
        .await
        .unwrap();
    loaded.scene.update(&Input::default(), 0.5);
    let camera = loaded
        .scene
        .world_transform(loaded.node("camera").unwrap())
        .unwrap();
    assert!(
        glam::Vec3::from(camera.translation).abs_diff_eq(glam::Vec3::new(2.0, 2.0, 5.0), 0.0001)
    );
    assert_eq!(loaded.snapshot().unwrap().behaviors, document.behaviors);
}

#[tokio::test]
async fn live_params_state_and_references_survive_fresh_load_and_continue() {
    let document = moving_document();
    let registry = registries();
    let mut loaded = document
        .instantiate_with_registries(std::path::Path::new("."), &registry)
        .await
        .unwrap();
    let first_scene_id = loaded.scene.id();
    assert_eq!(
        move_logic(&loaded.scene).target,
        loaded.node("target").unwrap()
    );
    assert_eq!(
        move_logic(&loaded.scene).material,
        loaded.bindings.assets.materials["surface"]
    );
    loaded.scene.update(&Input::default(), 0.5);
    let snapshot = loaded.snapshot().unwrap();
    assert_eq!(snapshot.behaviors[0].params, json!({"speed": 2.5}));
    assert_eq!(snapshot.behaviors[0].state, Some(json!({"elapsed": 0.75})));

    let decoded = SceneDocument::from_json(&snapshot.to_json().unwrap()).unwrap();
    drop(loaded);
    let mut restored = decoded
        .instantiate_with_registries(std::path::Path::new("."), &registry)
        .await
        .unwrap();
    assert_ne!(restored.scene.id(), first_scene_id);
    assert_eq!(
        move_logic(&restored.scene).target,
        restored.node("target").unwrap()
    );
    assert_eq!(
        move_logic(&restored.scene).material,
        restored.bindings.assets.materials["surface"]
    );
    assert_eq!(restored.snapshot().unwrap(), snapshot);
    restored.scene.update(&Input::default(), 0.25);
    let continued = restored.snapshot().unwrap();
    assert_eq!(continued.behaviors[0].params, json!({"speed": 2.75}));
    assert_eq!(continued.behaviors[0].state, Some(json!({"elapsed": 1.0})));
    assert_eq!(
        restored
            .scene
            .node(restored.node("target").unwrap())
            .unwrap()
            .transform
            .position
            .x,
        2.75
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn native_save_keeps_cloned_registry_for_snapshot_and_requires_it_on_load() {
    let directory = std::env::temp_dir().join(format!("myth-behavior-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("behavior.myth-scene.json");
    let registry = registries();
    let mut loaded = moving_document()
        .instantiate_with_registries(&directory, &registry)
        .await
        .unwrap();
    loaded.scene.update(&Input::default(), 0.25);
    let expected = loaded.snapshot().unwrap();
    drop(registry);
    loaded.save_to_file(&path).unwrap();
    drop(loaded);
    assert!(matches!(
        SceneDocument::load_from_file(&path).await,
        Err(SceneIoError::Unsupported(_))
    ));
    let mut restored = SceneDocument::load_from_file_with_registries(&path, &registries())
        .await
        .unwrap();
    assert_eq!(restored.snapshot().unwrap(), expected);
    std::fs::remove_dir_all(&directory).unwrap();
}

#[tokio::test]
async fn unknown_type_version_schema_or_references_fail_before_missing_asset_io() {
    let mut document = moving_document();
    document.assets.insert(
        "unavailable".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "definitely-missing-behavior-input.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: false,
        }),
    );
    let error = document
        .instantiate_with_registries(std::path::Path::new("."), &SceneRegistries::default())
        .await
        .err()
        .unwrap();
    assert!(matches!(error, SceneIoError::Unsupported(_)));
    assert!(error.to_string().contains("tests.move"));

    document.behaviors[0].version = 99;
    let error = document
        .instantiate_with_registries(std::path::Path::new("."), &registries())
        .await
        .err()
        .unwrap();
    assert!(error.to_string().contains("version 99"));
    document.behaviors[0].version = 1;
    document.behaviors[0].params = json!({"speed": -1.0});
    let error = document
        .instantiate_with_registries(std::path::Path::new("."), &registries())
        .await
        .err()
        .unwrap();
    assert!(error.to_string().contains("invalid mover"));

    document.behaviors[0].params = json!({"speed": 1.0});
    document.behaviors[0]
        .node_refs
        .insert("target".into(), "removed".into());
    assert!(
        document
            .validate()
            .unwrap_err()
            .to_string()
            .contains("missing node")
    );
    document.behaviors[0]
        .node_refs
        .insert("target".into(), "target".into());
    document.behaviors[0]
        .asset_refs
        .get_mut("surface")
        .unwrap()
        .kind = BehaviorAssetKind::Texture;
    assert!(
        document
            .validate()
            .unwrap_err()
            .to_string()
            .contains("wrong-kind")
    );
}

#[tokio::test]
async fn arbitrary_callback_and_removed_behavior_target_fail_capture() {
    let mut loaded = moving_document()
        .instantiate_with_registries(std::path::Path::new("."), &registries())
        .await
        .unwrap();
    loaded.scene.on_update(|_, _, _| {});
    assert!(matches!(
        loaded.snapshot(),
        Err(SceneIoError::Unsupported(_))
    ));
    let mut loaded = moving_document()
        .instantiate_with_registries(std::path::Path::new("."), &registries())
        .await
        .unwrap();
    loaded.scene.remove_node(loaded.node("target").unwrap());
    assert!(
        loaded
            .snapshot()
            .unwrap_err()
            .to_string()
            .contains("removed node")
    );
}

struct MarkerLogic;
impl SceneLogic for MarkerLogic {
    fn update(&mut self, _: &mut Scene, _: &Input, _: f32) {}
}
struct MarkerCodec(Arc<AtomicUsize>);
impl BehaviorCodec for MarkerCodec {
    type Logic = MarkerLogic;
    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        if !document.params.is_boolean() {
            return Err(SceneIoError::Invalid("marker expects bool".into()));
        }
        Ok(())
    }
    fn restore(
        &self,
        document: &BehaviorDocument,
        _: &BehaviorLoadContext<'_>,
    ) -> Result<MarkerLogic> {
        self.0.fetch_add(1, Ordering::Relaxed);
        if document.params == json!(false) {
            return Err(SceneIoError::Invalid("factory rejected marker".into()));
        }
        Ok(MarkerLogic)
    }
    fn capture(&self, _: &MarkerLogic, _: &BehaviorCaptureContext<'_>) -> Result<BehaviorPayload> {
        BehaviorPayload::from_params(&true)
    }
}

#[test]
fn factory_batch_is_atomic_and_duplicate_registrations_do_not_replace_codecs() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut registry = BehaviorRegistry::default();
    registry
        .register("marker", 1, MarkerCodec(Arc::clone(&calls)))
        .unwrap();
    assert!(registry.register("marker", 1, MoveCodec).is_err());
    assert!(
        registry
            .register("second-name", 2, MarkerCodec(Arc::clone(&calls)))
            .is_err()
    );
    assert_eq!(registry.len(), 1);
    let mut clone = registry.clone();
    clone.register("move", 1, MoveCodec).unwrap();
    assert_eq!(registry.len(), 1);
    let first = BehaviorDocument {
        id: "behavior_roundtrip-behavior-2".into(),
        owner: myth_scene_io::BehaviorOwner::default(),
        enabled: true,
        phase: myth_scene_io::BehaviorPhase::default(),
        type_id: "marker".into(),
        version: 1,
        params: json!(true),
        state: None,
        node_refs: BTreeMap::new(),
        asset_refs: BTreeMap::new(),
    };
    let mut second = first.clone();
    second.id = "second-marker".into();
    second.params = json!(false);
    let mut scene = Scene::new();
    scene.on_update(|_, _, _| {});
    let error = registry
        .restore(
            &[first, second],
            &mut scene,
            &BTreeMap::new(),
            &ResolvedAssets::default(),
            &AssetServer::new(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("factory rejected"));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(scene.logic_instances().len(), 1);
}

#[test]
fn every_declared_runtime_reference_is_checked_before_any_factory_runs() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut registry = BehaviorRegistry::default();
    registry
        .register("marker", 1, MarkerCodec(Arc::clone(&calls)))
        .unwrap();
    let mut document = BehaviorDocument {
        id: "behavior_roundtrip-behavior-3".into(),
        owner: myth_scene_io::BehaviorOwner::default(),
        enabled: true,
        phase: myth_scene_io::BehaviorPhase::default(),
        type_id: "marker".into(),
        version: 1,
        params: json!(true),
        state: None,
        node_refs: BTreeMap::from([("unused".into(), "missing".into())]),
        asset_refs: BTreeMap::new(),
    };
    let mut scene = Scene::new();
    let server = AssetServer::new();
    let nodes = BTreeMap::new();
    let assets = ResolvedAssets::default();
    assert!(
        registry
            .restore(
                std::slice::from_ref(&document),
                &mut scene,
                &nodes,
                &assets,
                &server
            )
            .unwrap_err()
            .to_string()
            .contains("not present")
    );
    document.node_refs.clear();
    document.asset_refs.insert(
        "unused".into(),
        BehaviorAssetReference {
            asset: "missing".into(),
            kind: BehaviorAssetKind::Material,
        },
    );
    assert!(
        registry
            .restore(&[document], &mut scene, &nodes, &assets, &server)
            .unwrap_err()
            .to_string()
            .contains("missing from")
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(scene.logic_instances().len(), 0);
}

#[test]
fn checked_payload_serialization_rejects_nested_nonfinite_before_json_null() {
    #[derive(Serialize)]
    struct Nested {
        values: BTreeMap<String, Option<Vec<f64>>>,
    }
    let invalid = Nested {
        values: BTreeMap::from([("numbers".into(), Some(vec![1.0, f64::NAN]))]),
    };
    assert!(BehaviorPayload::from_params(&invalid).is_err());
    assert!(
        BehaviorPayload::from_params(&true)
            .unwrap()
            .with_state(&[f32::INFINITY])
            .is_err()
    );
    let valid = Nested {
        values: BTreeMap::from([("numbers".into(), Some(vec![1.0, 2.0]))]),
    };
    assert_eq!(
        behavior_json_value(&valid).unwrap(),
        json!({"values":{"numbers":[1.0,2.0]}})
    );
    let mut value = serde_json::to_value(&moving_document().behaviors[0]).unwrap();
    value["native_library"] = json!("unexpected");
    assert!(serde_json::from_value::<BehaviorDocument>(value).is_err());
    assert_eq!(
        BehaviorPayload::from_params(&true)
            .unwrap()
            .with_state(&Option::<u32>::None)
            .unwrap()
            .state,
        None
    );
    let mut ambiguous = moving_document().behaviors.remove(0);
    ambiguous.state = Some(serde_json::Value::Null);
    assert!(ambiguous.validate().is_err());
}
