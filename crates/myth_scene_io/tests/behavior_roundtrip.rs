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
        type_id: "marker".into(),
        version: 1,
        params: json!(true),
        state: None,
        node_refs: BTreeMap::new(),
        asset_refs: BTreeMap::new(),
    };
    let mut second = first.clone();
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
