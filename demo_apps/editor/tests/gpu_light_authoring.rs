#![allow(clippy::float_cmp)]

use std::any::Any;
use std::path::PathBuf;

use myth::prelude::*;
use myth::resources::Input;
use myth_editor::demo_support::gpu_fields as gpu_lights;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_editor_gpu_lights::{FieldLogic, Palette, Parameters, Pattern};
use myth_scene_io::{AssetDocument, BehaviorOwner, GeometryDocument, SceneDocument};
use showcase::editor_support::lumen::{LumenLogic, LumenParameters};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let root =
            std::env::temp_dir().join(format!("myth-gpu-field-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        Self(root)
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
                .starts_with("myth-gpu-field-test-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn generic(scene: &Scene) -> &FieldLogic {
    scene
        .logic_instances()
        .find_map(|logic| {
            let any: &dyn Any = logic;
            any.downcast_ref::<FieldLogic>()
        })
        .expect("registered generic field")
}

#[tokio::test]
async fn blank_scene_field_is_an_undoable_component_and_saves_without_showcase_resources() {
    let directory = Directory::new();
    for pattern in [Pattern::Grid, Pattern::Volume] {
        let original = SceneDocument::new();
        let parameters = Parameters {
            pattern,
            palette: Palette::Custom,
            color_start: [0.8, 0.1, 0.2],
            color_end: [0.1, 0.2, 0.8],
            count: 127,
            extent: [4.0, 2.0, 5.0],
            ..Parameters::default()
        };
        let (created, node) = gpu_lights::create(&original, &parameters).unwrap();
        assert_eq!(created.settings, original.settings);
        assert_eq!(created.nodes.len(), 1);
        assert_eq!(created.assets.len(), 2);
        assert_eq!(created.behaviors.len(), 1);
        assert_eq!(
            created.behaviors[0].owner,
            BehaviorOwner::Node(node.clone())
        );
        assert_eq!(
            created.behaviors[0].type_id,
            myth_editor_gpu_lights::TYPE_ID
        );
        assert!(
            created
                .nodes
                .iter()
                .all(|node| node.light.is_none() && node.camera.is_none())
        );
        let mut session =
            EditorSession::from_document(original.clone(), directory.0.clone(), None).unwrap();
        session
            .apply_document("Create GPU field", created.clone())
            .unwrap();
        session.selected = Some(node.clone());
        assert!(session.undo());
        assert_eq!(session.document, original);
        assert!(session.redo());
        assert_eq!(session.document, created);
        let mut adjusted = parameters;
        adjusted.time = 3.5;
        adjusted.speed = -2.0;
        adjusted.intensity = 3.0;
        adjusted.range = 1.5;
        let mut changed = gpu_lights::update(&session.document, &node, &adjusted).unwrap();
        changed.nodes[0].transform.translation = [2.0, 3.0, -4.0];
        changed.nodes[0].transform.scale = [0.5, 2.0, 1.5];
        session.apply_document("Edit GPU field", changed).unwrap();
        let path = directory.0.join(format!("{pattern:?}.mythscene"));
        let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
        let (reopened, mut loaded) = workflow::open(path).await.unwrap();
        assert_eq!(saved.document, reopened.document);
        assert_eq!(generic(&loaded.scene).parameters, adjusted);
        assert_eq!(
            loaded
                .scene
                .node(loaded.bindings.nodes[&node])
                .unwrap()
                .transform
                .position
                .to_array(),
            [2.0, 3.0, -4.0]
        );
        for asset in reopened.document.assets.values() {
            if let AssetDocument::Geometry(GeometryDocument::Native { uri, .. }) = asset {
                assert!(!uri.contains("myth-editor-gpu-field-assets"));
                let resolved = std::fs::canonicalize(directory.0.join(uri)).unwrap();
                assert!(resolved.starts_with(std::fs::canonicalize(&directory.0).unwrap()));
            }
        }
        loaded.scene.update(&Input::default(), 0.25);
        assert_eq!(generic(&loaded.scene).parameters.time, 3.0);
        assert_eq!(
            loaded.snapshot().unwrap().behaviors[0].params["time"],
            serde_json::json!(3.0)
        );
        let mut editable = reopened;
        editable.selected = Some(node);
        assert!(editable.delete_selected().unwrap());
        assert!(editable.document.behaviors.is_empty());
        assert!(editable.undo());
        assert_eq!(editable.document.behaviors.len(), 1);
    }
}

#[tokio::test]
async fn lumen_factory_creates_only_its_original_choreography_and_node_owned_lifecycle() {
    let directory = Directory::new();
    let original = SceneDocument::new();
    let (document, node) =
        gpu_lights::create_lumen(&original, &LumenParameters::default()).unwrap();
    assert_eq!(document.settings, original.settings);
    assert_eq!(document.nodes.len(), 1);
    assert_eq!(document.assets.len(), 2);
    assert_eq!(document.behaviors.len(), 1);
    assert_eq!(
        document.behaviors[0].owner,
        BehaviorOwner::Node(node.clone())
    );
    let parameters = LumenParameters {
        count: 512,
        time: 2.0,
        speed: 2.0,
        ..LumenParameters::default()
    };
    let document = gpu_lights::update_lumen(&document, &node, &parameters).unwrap();
    let session = EditorSession::from_document(document, directory.0.clone(), None).unwrap();
    let path = directory.0.join("lumen-field.mythscene");
    workflow::save(session, path.clone()).await.unwrap();
    let (mut session, mut loaded) = workflow::open(path).await.unwrap();
    loaded.scene.update(&Input::default(), 0.5);
    let logic = loaded
        .scene
        .logic_instances()
        .find_map(|logic| {
            let any: &dyn Any = logic;
            any.downcast_ref::<LumenLogic>()
        })
        .unwrap();
    assert_eq!(logic.parameters.count, 512);
    assert_eq!(logic.parameters.time, 3.0);
    session.selected = Some(node);
    assert!(session.delete_selected().unwrap());
    assert!(session.document.behaviors.is_empty());
    assert!(session.undo());
    workflow::instantiate_document(&session.document, &directory.0)
        .await
        .unwrap();
}

#[tokio::test]
async fn incompatible_producers_are_rejected_before_allocation_and_material_bindings_are_checked() {
    let directory = Directory::new();
    let (document, node) =
        gpu_lights::create(&SceneDocument::new(), &Parameters::default()).unwrap();
    let before = document.clone();
    assert!(gpu_lights::create(&document, &Parameters::default()).is_err());
    assert!(gpu_lights::create_lumen(&document, &LumenParameters::default()).is_err());
    assert_eq!(document, before);
    let mut duplicate = document.clone();
    let mut behavior = duplicate.behaviors[0].clone();
    behavior.id.push_str("-duplicate");
    duplicate.behaviors.push(behavior);
    assert!(gpu_lights::validate_field_count(&duplicate).is_err());
    let loaded = duplicate
        .instantiate_with_registries(&directory.0, &workflow::registries())
        .await
        .unwrap();
    let mut engine = Engine::new(RendererInitConfig::default(), RendererSettings::default());
    let mut renderer = myth_editor_gpu_lights::GpuLightRenderer::default();
    let error = renderer
        .prepare(&mut engine.renderer, &loaded.scene, &loaded.assets)
        .unwrap_err()
        .to_string();
    assert!(error.contains("one GPU light field"));
    assert!(engine.renderer.device().is_none());
    let (mut mixed, _) =
        gpu_lights::create_lumen(&SceneDocument::new(), &LumenParameters::default()).unwrap();
    mixed.nodes.extend(document.nodes.clone());
    mixed.roots.extend(document.roots.clone());
    mixed.assets.extend(document.assets.clone());
    mixed.behaviors.extend(document.behaviors.clone());
    let mixed = mixed
        .instantiate_with_registries(&directory.0, &workflow::registries())
        .await
        .unwrap();
    assert!(
        renderer
            .prepare(&mut engine.renderer, &mixed.scene, &mixed.assets)
            .unwrap_err()
            .to_string()
            .contains("Lumen Tides")
    );
    let mut broken = document;
    let geometry_id = broken
        .nodes
        .iter()
        .find(|entry| entry.id == node)
        .unwrap()
        .mesh
        .as_ref()
        .unwrap()
        .geometry
        .clone();
    broken.assets.insert(
        geometry_id,
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    assert!(
        broken
            .instantiate_with_registries(&directory.0, &workflow::registries())
            .await
            .is_err()
    );
}
