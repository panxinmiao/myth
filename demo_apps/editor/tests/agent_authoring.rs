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
    // A previously bound scene resource remains valid after library classification is introduced.
    document.settings.environment.texture = Some("existing-environment".into());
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

/// Follow the same bounded inspection pages available to the agent. The action
/// identity is resolved from its binding, never inferred from a clip label.
#[allow(clippy::float_cmp)] // These are authored key times, not computed samples.
fn inspect_trs_action(
    document: &SceneDocument,
    clip_id: &str,
    node_id: &str,
    duration: f32,
    endpoints: [&myth_scene_io::TransformDocument; 2],
) -> myth_editor::animation::inspection::ActionSelection {
    use myth_editor::authoring::{AnimationInspectionPage, InspectedAnimationValue};
    use myth_scene_io::AnimationProperty;

    let inspect = |wire: Value| {
        authoring::inspect_animation(document, &serde_json::from_value(wire).unwrap()).unwrap()
    };
    let binding_page = inspect(json!({"view":"bindings","clip_id":clip_id,"limit":1}));
    assert_eq!(binding_page.clip.duration, duration);
    assert_eq!(binding_page.clip.track_count, 3);
    assert_eq!(binding_page.clip.key_count, 6);
    let AnimationInspectionPage::Bindings {
        mut bindings,
        total,
        next_offset,
        ..
    } = binding_page.page
    else {
        panic!("expected binding page");
    };
    assert_eq!(total, 1);
    assert!(next_offset.is_none());
    let selector = bindings.remove(0).selector;
    assert_eq!(selector.player, node_id);
    let mut offset = 0;
    loop {
        let page = inspect(json!({"view":"tracks","clip_id":clip_id,
            "selector":selector,"offset":offset,"limit":1}));
        let AnimationInspectionPage::Tracks {
            tracks,
            total,
            next_offset,
            ..
        } = page.page
        else {
            panic!("expected track page");
        };
        assert_eq!(total, 3);
        assert_eq!(tracks.len(), 1);
        let track = &tracks[0];
        assert_eq!(track.target_node.as_deref(), Some(node_id));
        assert_eq!(track.index, offset);
        let mut key_index = 0;
        loop {
            let page = inspect(json!({"view":"keys","clip_id":clip_id,
                "selector":selector,"track_index":track.index,
                "start_key":key_index,"limit":1}));
            let AnimationInspectionPage::Keys {
                keys,
                next_start_key,
                ..
            } = page.page
            else {
                panic!("expected key page");
            };
            assert_eq!(keys.len(), 1);
            assert_eq!(keys[0].index, key_index);
            assert_eq!(keys[0].time, [0.0, duration][key_index]);
            let expected = endpoints[key_index];
            match (&keys[0].value, track.property) {
                (InspectedAnimationValue::Vector3(value), AnimationProperty::Translation) => {
                    assert_eq!(*value, expected.translation);
                }
                (InspectedAnimationValue::Vector3(value), AnimationProperty::Scale) => {
                    assert_eq!(*value, expected.scale);
                }
                (InspectedAnimationValue::Quaternion(value), AnimationProperty::Rotation) => {
                    assert!(
                        glam::Quat::from_array(*value)
                            .dot(glam::Quat::from_array(expected.rotation))
                            .abs()
                            > 1.0 - 1e-5
                    );
                }
                _ => panic!("unexpected TRS key type"),
            }
            if let Some(next) = next_start_key {
                assert_eq!(next, key_index + 1);
                key_index = next;
            } else {
                assert_eq!(key_index, 1);
                break;
            }
        }
        if let Some(next) = next_offset {
            assert_eq!(next, offset + 1);
            offset = next;
        } else {
            assert_eq!(offset, 2);
            break;
        }
    }
    myth_editor::animation::inspection::ActionSelection {
        player: selector.player,
        action: selector.action,
    }
}

#[tokio::test]
#[allow(clippy::float_cmp)] // Requested/effective cursors are exact API values.
async fn animation_inspection_isolates_authored_camera_and_object_through_apply_save_and_undo() {
    use glam::{Mat4, Quat, Vec3};
    use myth_editor::animation::inspection::{AnimationInspection, read_nodes};
    use myth_scene_io::TransformDocument;

    let directory = Directory::new();
    let mut session =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    let empty = session.document.clone();
    let original_revision = session.revision();
    let parent = TransformDocument {
        translation: [10.0, 1.0, -3.0],
        rotation: Quat::from_rotation_y(0.25).to_array(),
        scale: [2.0; 3],
    };
    let object_start = TransformDocument {
        translation: [1.0, 0.0, 0.0],
        ..Default::default()
    };
    let object_end = TransformDocument {
        translation: [5.0, 0.0, 0.0],
        rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
        scale: [3.0; 3],
    };
    let camera_start = TransformDocument {
        translation: [0.0, 2.0, 8.0],
        ..Default::default()
    };
    let camera_end = TransformDocument {
        translation: [0.0, 4.0, 4.0],
        rotation: Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2).to_array(),
        ..Default::default()
    };
    // Authored poses differ from both clip endpoints. Saving a sampled runtime
    // would therefore be observable even when inspection ends at time zero.
    let object_authored = TransformDocument {
        translation: [7.0, 1.0, 0.0],
        scale: [0.5; 3],
        ..Default::default()
    };
    let camera_authored = TransformDocument {
        translation: [0.0, 5.0, 10.0],
        ..Default::default()
    };
    let prepared = authoring::prepare_builtin(
        &session,
        request(
            &session,
            json!([
                {"op":"create_node","alias":"stage","kind":"empty","name":"Transformed parent"},
                {"op":"set_transform","node":alias("stage"),"local":parent},
                {"op":"create_node","alias":"object","kind":"box","name":"Animated object","parent":alias("stage")},
                {"op":"set_transform","node":alias("object"),"local":object_start},
                {"op":"create_trs_clip","alias":"object_clip","node":alias("object"),"name":"Shared display label","channels":["translation","rotation","scale"]},
                {"op":"set_transform","node":alias("object"),"local":object_end},
                {"op":"record_trs_key","clip":alias("object_clip"),"node":alias("object"),"time":2,"channels":["translation","rotation","scale"]},
                {"op":"set_transform","node":alias("object"),"local":object_authored},
                {"op":"create_node","alias":"camera","kind":"camera","name":"Animated camera","parent":alias("stage")},
                {"op":"set_transform","node":alias("camera"),"local":camera_start},
                {"op":"set_active_camera","node":alias("camera")},
                {"op":"create_trs_clip","alias":"camera_clip","node":alias("camera"),"name":"Shared display label","channels":["translation","rotation","scale"]},
                {"op":"set_transform","node":alias("camera"),"local":camera_end},
                {"op":"record_trs_key","clip":alias("camera_clip"),"node":alias("camera"),"time":4,"channels":["translation","rotation","scale"]},
                {"op":"set_transform","node":alias("camera"),"local":camera_authored}
            ]),
        ),
    )
    .unwrap();
    let ids = &prepared.created_ids;
    let object_id = ids["object"].clone();
    let camera_id = ids["camera"].clone();
    let clip_ids = [ids["object_clip"].clone(), ids["camera_clip"].clone()];
    assert_ne!(clip_ids[0], clip_ids[1]);
    let authored = prepared.document.clone();
    let selections = [
        inspect_trs_action(
            &authored,
            &clip_ids[0],
            &object_id,
            2.0,
            [&object_start, &object_end],
        ),
        inspect_trs_action(
            &authored,
            &clip_ids[1],
            &camera_id,
            4.0,
            [&camera_start, &camera_end],
        ),
    ];
    let candidate = workflow::instantiate_document(&authored, &session.asset_base)
        .await
        .unwrap();
    let mut observation = workflow::instantiate_document(&authored, &session.asset_base)
        .await
        .unwrap();
    assert_ne!(candidate.scene.id(), observation.scene.id());
    let node_ids = [object_id.clone(), camera_id.clone()];
    let original_poses = read_nodes(&candidate, &node_ids).unwrap();
    assert_eq!(original_poses[0].local, object_authored);
    assert_eq!(original_poses[1].local, camera_authored);
    let parent_matrix = Mat4::from_scale_rotation_translation(
        Vec3::from_array(parent.scale),
        Quat::from_array(parent.rotation),
        Vec3::from_array(parent.translation),
    );
    let mut sampler = AnimationInspection::default();
    for time in [0.0_f32, 1.0, 2.0, 4.0, 9.0, 0.0] {
        let report = sampler.sample(&mut observation, &selections, time).unwrap();
        assert_eq!(report.requested_time, time);
        let poses = read_nodes(&observation, &node_ids).unwrap();
        for (index, (start, end, duration)) in [
            (&object_start, &object_end, 2.0),
            (&camera_start, &camera_end, 4.0),
        ]
        .into_iter()
        .enumerate()
        {
            let effective = time.min(duration);
            assert_eq!(report.actions[index].effective_time, effective);
            assert_eq!(report.actions[index].clip, clip_ids[index]);
            assert_eq!(report.actions[index].player, selections[index].player);
            assert_eq!(report.actions[index].action, selections[index].action);
            let fraction = effective / duration;
            let translation = Vec3::from_array(start.translation)
                .lerp(Vec3::from_array(end.translation), fraction);
            let rotation =
                Quat::from_array(start.rotation).slerp(Quat::from_array(end.rotation), fraction);
            let scale = Vec3::from_array(start.scale).lerp(Vec3::from_array(end.scale), fraction);
            let pose = &poses[index];
            assert!(Vec3::from_array(pose.local.translation).abs_diff_eq(translation, 1e-5));
            assert!(Vec3::from_array(pose.local.scale).abs_diff_eq(scale, 1e-5));
            assert!(Quat::from_array(pose.local.rotation).dot(rotation).abs() > 1.0 - 1e-5);
            let local_matrix = Mat4::from_scale_rotation_translation(scale, rotation, translation);
            assert!(
                Mat4::from_cols_array(&pose.world_matrix)
                    .abs_diff_eq(parent_matrix * local_matrix, 1e-4)
            );
        }
        assert_eq!(read_nodes(&candidate, &node_ids).unwrap(), original_poses);
        assert_eq!(prepared.document, authored);
        assert_eq!(observation.bindings.animation, authored.animation);
        assert_eq!(session.document, empty);
        assert_eq!(session.revision(), original_revision);
        assert!(!session.can_undo());
    }
    // Applying uses the authored proposal; the independently sampled runtime is
    // discarded and must never become the editor's authoring scene.
    drop(observation);
    assert!(
        session
            .apply_document(&prepared.label, prepared.document)
            .unwrap()
    );
    assert_eq!(session.document.nodes, authored.nodes);
    assert_eq!(session.document.animation, authored.animation);
    let path = directory.0.join("animated-study.myth-scene.json");
    let (mut saved, saved_runtime) = workflow::save(session, path.clone()).await.unwrap();
    assert_eq!(
        read_nodes(&saved_runtime, &node_ids).unwrap(),
        original_poses
    );
    let (reopened, reopened_runtime) = workflow::open(path).await.unwrap();
    assert_eq!(reopened.document.nodes, authored.nodes);
    assert_eq!(reopened.document.animation, authored.animation);
    assert_eq!(
        read_nodes(&reopened_runtime, &node_ids).unwrap(),
        original_poses
    );
    assert_eq!(
        reopened.document.active_camera.as_deref(),
        Some(camera_id.as_str())
    );

    let before_edit = saved.document.clone();
    let edit = authoring::prepare_builtin(
        &saved,
        request(
            &saved,
            json!([
                {"op":"set_transform","node":id(&camera_id),"local":trs([50.0,0.0,0.0],[1.0;3])}
            ]),
        ),
    )
    .unwrap();
    assert!(saved.apply_document(&edit.label, edit.document).unwrap());
    assert!(saved.undo());
    assert_eq!(saved.document, before_edit);
    assert_eq!(saved.document.animation, authored.animation);
    let restored = workflow::instantiate_document(&saved.document, &saved.asset_base)
        .await
        .unwrap();
    assert_eq!(read_nodes(&restored, &node_ids).unwrap(), original_poses);
    assert!(saved.undo());
    assert_eq!(saved.document, empty);
    assert!(!saved.can_undo());
    assert!(saved.redo());
    assert_eq!(saved.document.nodes, authored.nodes);
    assert_eq!(saved.document.animation, authored.animation);
}
