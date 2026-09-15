//! Deterministic tool replay: scene data, loading, animation and persistence.
//! These tests do not depend on a model endpoint or add a product-specific UI.
#![cfg(not(target_arch = "wasm32"))]

use std::path::PathBuf;

use myth::resources::Input;
use myth_editor::animation::preview::{PreviewCommand, PreviewController};
use myth_editor::authoring::{self, EditRequest, QueryKind, QueryRequest};
use myth_editor::scene::{session::EditorSession, workflow};
use myth_scene_io::{AnimationValues, AssetDocument, MaterialDocument, SceneDocument};
use serde_json::{Value, json};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-agent-authoring-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-agent-authoring-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn alias(value: &str) -> Value {
    json!({"type":"alias","alias":value})
}
fn id(value: &str) -> Value {
    json!({"type":"id","id":value})
}
fn request(session: &EditorSession, operations: Value) -> EditRequest {
    let mut wire = json!({"base_revision":session.revision(),"label":"Build product study"});
    wire["operations"] = operations;
    serde_json::from_value(wire).unwrap()
}
fn trs(translation: [f32; 3], scale: [f32; 3]) -> Value {
    json!({"translation":translation,"rotation":[0,0,0,1],"scale":scale})
}

#[tokio::test]
async fn product_study_from_empty_scene_loads_plays_saves_and_undoes_as_one_command() {
    let directory = Directory::new();
    let mut session =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    let original = session.document.clone();
    let original_revision = session.revision();
    let request = request(
        &session,
        json!([
            {"op":"create_node","alias":"platform","kind":"box","name":"Display platform"},
            {"op":"set_transform","node":alias("platform"),"local":trs([0.0,0.0,0.0],[4.0,0.2,4.0])},
            {"op":"create_node","alias":"product","kind":"sphere","name":"Product"},
            {"op":"set_transform","node":alias("product"),"local":trs([0.0,0.85,0.0],[1.0;3])},
            {"op":"create_material","alias":"finish","name":"Copper finish","parameters":{"type":"physical","color":[0.72,0.32,0.12,1],"roughness":0.24,"metalness":0.8}},
            {"op":"assign_material","node":alias("product"),"material":alias("finish")},
            {"op":"create_node","alias":"key","kind":"point_light","name":"Key light"},
            {"op":"set_transform","node":alias("key"),"local":trs([2.0,4.0,3.0],[1.0;3])},
            {"op":"set_light","node":alias("key"),"parameters":{"color":[1,0.92,0.82],"intensity":100,"kind":{"kind":"point","range":20},"cast_shadows":true}},
            {"op":"create_node","alias":"camera","kind":"camera","name":"Product camera"},
            {"op":"set_camera","node":alias("camera"),"parameters":{"projection":"perspective","fov_radians":0.75,"aspect":1.777_777_8,"near":0.1,"far":100,"ortho_size":10}},
            {"op":"set_transform","node":alias("camera"),"local":trs([0.0,0.85,6.0],[1.0;3])},
            {"op":"camera_look_at","node":alias("camera"),"target_world":[0,0.85,0],"up_world":[0,1,0]},
            {"op":"set_active_camera","node":alias("camera")},
            {"op":"create_trs_clip","alias":"shot","node":alias("camera"),"name":"Five second product shot","channels":["translation","rotation"]},
            {"op":"set_transform","node":alias("camera"),"local":trs([3.0,0.85,6.0],[1.0;3])},
            {"op":"camera_look_at","node":alias("camera"),"target_world":[0,0.85,0],"up_world":[0,1,0]},
            {"op":"record_trs_key","clip":alias("shot"),"node":alias("camera"),"time":5,"channels":["translation","rotation"]},
            {"op":"set_transform","node":alias("camera"),"local":trs([0.0,0.85,6.0],[1.0;3])}
        ]),
    );
    let prepared = authoring::prepare_builtin(&session, request).unwrap();
    assert_eq!(session.document, original);
    assert_eq!(session.revision(), original_revision);
    let candidate = workflow::instantiate_document(&prepared.document, &session.asset_base)
        .await
        .unwrap();
    assert_eq!(session.document, original);
    let ids = prepared.created_ids.clone();
    assert!(candidate.node(&ids["product"]).is_some());
    assert!(
        candidate
            .scene
            .subtree_world_bounds(candidate.node(&ids["product"]).unwrap(), &candidate.assets)
            .is_some()
    );
    drop(candidate);
    let expected_animation = prepared.document.animation.clone();
    assert!(
        session
            .apply_document(&prepared.label, prepared.document)
            .unwrap()
    );
    let authored = session.document.clone();

    let mut preview = workflow::instantiate_preview(&authored, &session.asset_base)
        .await
        .unwrap();
    let action = authored.animation.players[&ids["camera"]]
        .actions
        .keys()
        .next()
        .unwrap()
        .clone();
    PreviewController::default()
        .apply(
            PreviewCommand::Seek {
                player: ids["camera"].clone(),
                action,
                time: 2.5,
            },
            &mut preview,
            &Input::default(),
        )
        .unwrap();
    let sampled = preview
        .scene
        .node(preview.node(&ids["camera"]).unwrap())
        .unwrap();
    assert!((sampled.transform.position.x - 1.5).abs() < 1e-4);
    assert_eq!(session.document, authored);
    drop(preview);

    let path = directory.0.join("product.myth-scene.json");
    let (mut saved_session, saved_runtime) = workflow::save(session, path.clone()).await.unwrap();
    drop(saved_runtime);
    assert!(!saved_session.is_dirty());
    let (reopened, reopened_runtime) = workflow::open(path).await.unwrap();
    assert_eq!(reopened.document.nodes.len(), 4);
    assert_eq!(
        reopened.document.active_camera.as_deref(),
        Some(ids["camera"].as_str())
    );
    assert_eq!(reopened.document.animation, expected_animation);
    let camera = reopened
        .document
        .nodes
        .iter()
        .find(|node| node.id == ids["camera"])
        .unwrap()
        .camera
        .as_ref()
        .unwrap();
    assert!((camera.fov_radians - 0.75).abs() < f32::EPSILON);
    let AssetDocument::Material(MaterialDocument::Physical(material)) =
        &reopened.document.assets[&ids["finish"]]
    else {
        panic!("physical material");
    };
    assert!((material.data.parameters.roughness - 0.24).abs() < f32::EPSILON);
    assert!((material.data.parameters.metalness - 0.8).abs() < f32::EPSILON);
    let clip = &reopened.document.animation.clips[&ids["shot"]];
    assert!((clip.duration - 5.0).abs() < f32::EPSILON);
    let AnimationValues::Quaternion(rotations) = &clip.tracks[1].values else {
        panic!("rotation track");
    };
    let forward = glam::Quat::from_array(rotations[1]) * -glam::Vec3::Z;
    assert!(forward.abs_diff_eq(glam::Vec3::new(-3.0, 0.0, -6.0).normalize(), 1e-5));
    drop(reopened_runtime);
    assert!(saved_session.undo());
    assert_eq!(saved_session.document, original);
    assert!(!saved_session.can_undo());
    assert!(saved_session.redo());
    assert_eq!(saved_session.document.animation, expected_animation);
    assert!(
        workflow::instantiate_document(&saved_session.document, &saved_session.asset_base)
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn existing_model_source_can_be_placed_then_edited_without_rewriting_source() {
    let directory = Directory::new();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assets/prism_folio/prism_folio.glb");
    assert!(
        source.is_file(),
        "repository Prism Folio fixture is required"
    );
    let source_bytes = std::fs::read(&source).unwrap();
    let session =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    let (session, loaded) = workflow::import(session, source.clone()).await.unwrap();
    drop(loaded);
    let original = session.document.clone();
    let source_entry = myth_editor::assets::browser::entries(&session.document)
        .unwrap()
        .into_iter()
        .find(|entry| entry.category == myth_editor::assets::browser::Category::Models)
        .unwrap();
    let (mut working, placed) =
        myth_editor::assets::browser::place_model(session.clone(), &source_entry.key)
            .await
            .unwrap();
    let new_root = working.selected.clone().unwrap();
    assert_ne!(Some(&new_root), session.selected.as_ref());
    assert!(placed.node(&new_root).is_some());
    assert_eq!(session.document, original);
    drop(placed);
    let prepared = authoring::prepare_builtin(
        &working,
        request(
            &working,
            json!([
                {"op":"rename_node","node":id(&new_root),"name":"Placed product"},
                {"op":"set_transform","node":id(&new_root),"local":trs([4.0,0.0,0.0],[0.5;3])}
            ]),
        ),
    )
    .unwrap();
    assert_eq!(session.document, original);
    let loaded = workflow::instantiate_document(&prepared.document, &working.asset_base)
        .await
        .unwrap();
    assert!(loaded.node(&new_root).is_some());
    drop(loaded);
    working
        .apply_document(&prepared.label, prepared.document)
        .unwrap();
    let page = authoring::query(
        &working.document,
        &QueryRequest {
            kind: QueryKind::Nodes,
            after_id: None,
            limit: 1,
            ids: vec![new_root.clone()],
            search: None,
        },
    )
    .unwrap();
    assert_eq!(page.items[0].id(), new_root);
    let (saved, loaded) = workflow::save(working, directory.0.join("placed.myth-scene.json"))
        .await
        .unwrap();
    drop(loaded);
    let (reopened, loaded) = workflow::open(saved.path.unwrap()).await.unwrap();
    assert_eq!(
        reopened
            .document
            .nodes
            .iter()
            .find(|node| node.id == new_root)
            .unwrap()
            .name
            .as_deref(),
        Some("Placed product")
    );
    drop(loaded);
    assert_eq!(std::fs::read(source).unwrap(), source_bytes);
}

#[tokio::test]
async fn invalid_intermediate_reference_preserves_active_document_and_loaded_scene() {
    let directory = Directory::new();
    let session = EditorSession::new(directory.0.clone()).unwrap();
    let mut loaded = workflow::instantiate_document(&session.document, &session.asset_base)
        .await
        .unwrap();
    let original = session.document.clone();
    let original_runtime = loaded.snapshot().unwrap();
    let bad = request(
        &session,
        json!([
            {"op":"create_node","alias":"candidate","kind":"box","name":"Candidate"},
            {"op":"assign_material","node":alias("candidate"),"material":id("absent-material")}
        ]),
    );
    assert!(authoring::prepare_builtin(&session, bad).is_err());
    assert_eq!(session.document, original);
    assert_eq!(loaded.snapshot().unwrap(), original_runtime);
    assert!(!session.can_undo());
}

#[tokio::test]
async fn appearance_proposal_loads_saves_reopens_and_restores_in_one_undo() {
    let directory = Directory::new();
    let mut document = SceneDocument::new();
    document.assets.insert(
        "existing-environment".into(),
        AssetDocument::Texture(myth_scene_io::TextureDocument::Checkerboard {
            size: 16,
            squares: 4,
        }),
    );
    let mut session = EditorSession::from_document(document, directory.0.clone(), None).unwrap();
    let original = session.document.clone();
    let prepared = authoring::prepare_builtin(
        &session,
        request(
            &session,
            json!([
                {"op":"create_node","alias":"camera","kind":"camera","name":"Appearance camera"},
                {"op":"set_active_camera","node":alias("camera")},
                {"op":"set_environment_lighting","ambient":[0.02,0.03,0.04],"intensity":0.7,"rotation_radians":0.2},
                {"op":"set_ibl_texture","texture_id":"existing-environment"},
                {"op":"set_background","background":{"mode":"texture","texture_id":"existing-environment","mapping":"planar","intensity":0.6,"rotation_radians":-0.4}},
                {"op":"set_tone_mapping","parameters":{"mode":"aces_filmic","exposure":1.3,"gamma":1.1,"contrast":1.2,"saturation":0.8}},
                {"op":"set_bloom","parameters":{"enabled":true,"strength":0.25,"radius":0.45}},
                {"op":"set_camera_aa","node":alias("camera"),"anti_aliasing":{"mode":"taa_fxaa","feedback_weight":0.9,"sharpen_intensity":0.2,"quality":"high"}}
            ]),
        ),
    )
    .unwrap();
    let camera_id = prepared.created_ids["camera"].clone();
    let expected_settings = prepared.document.settings.clone();
    let expected_camera = prepared.document.nodes[0].camera.clone();
    let mut candidate = workflow::instantiate_document(&prepared.document, &session.asset_base)
        .await
        .unwrap();
    assert_eq!(candidate.snapshot().unwrap().settings, expected_settings);
    assert_eq!(session.document, original);
    assert!(!session.can_undo());
    drop(candidate);
    assert!(
        session
            .apply_document(&prepared.label, prepared.document)
            .unwrap()
    );
    let path = directory.0.join("appearance.myth-scene.json");
    let (mut saved, loaded) = workflow::save(session, path.clone()).await.unwrap();
    drop(loaded);
    let (reopened, mut loaded) = workflow::open(path).await.unwrap();
    assert_eq!(reopened.document.settings, expected_settings);
    assert_eq!(loaded.snapshot().unwrap().settings, expected_settings);
    assert_eq!(
        reopened
            .document
            .nodes
            .iter()
            .find(|node| node.id == camera_id)
            .unwrap()
            .camera,
        expected_camera
    );
    let page = authoring::query(
        &reopened.document,
        &QueryRequest {
            kind: QueryKind::SceneSettings,
            after_id: None,
            limit: 1,
            ids: Vec::new(),
            search: None,
        },
    )
    .unwrap();
    let query = serde_json::to_value(page).unwrap();
    assert_eq!(
        query["items"][0]["settings"]["environment"]["texture"],
        "existing-environment"
    );
    assert_eq!(
        query["items"][0]["settings"]["background"]["mapping"],
        "planar"
    );
    drop(loaded);
    assert!(saved.undo());
    assert_eq!(saved.document, original);
    assert!(!saved.can_undo());
    assert!(saved.redo());
    assert_eq!(saved.document.settings, expected_settings);
}
