//! Public operation replay for protected camera and blocking revisions.

use super::*;
use crate::{previs::framing, scene::session::EditorSession};
use myth_scene_io::SceneDocument;
use serde_json::{Value, json};

fn alias(value: &str) -> Value {
    json!({"type":"alias","alias":value})
}
fn id(value: &str) -> Value {
    json!({"type":"id","id":value})
}
fn prepare_wire(
    session: &EditorSession,
    operations: Value,
    scope: Value,
) -> myth_scene_io::Result<PreparedEdit> {
    let mut wire = json!({"base_revision":session.revision(),"label":"Local photography revision"});
    wire["operations"] = operations;
    wire["scope"] = scope;
    prepare_builtin(session, serde_json::from_value(wire).unwrap())
}

fn scene() -> (EditorSession, std::collections::BTreeMap<String, String>) {
    let mut session = EditorSession::from_document(SceneDocument::new(), ".".into(), None).unwrap();
    let edit = prepare_wire(&session, json!([
        {"op":"create_proxy","alias":"person","kind":"person","name":"Person","position":[-2,0,0]},
        {"op":"create_proxy","alias":"desk","kind":"desk","name":"Desk","position":[2,0,-1]},
        {"op":"create_node","alias":"camera","kind":"camera","name":"Office camera"},
        {"op":"frame_subject","camera":alias("camera"),"subject":alias("person"),"settings":{"occupancy":0.6,"width":640,"height":360}},
        {"op":"create_trs_clip","alias":"camera_move","node":alias("camera"),"name":"Camera push","channels":["translation","rotation"]},
        {"op":"record_trs_key","clip":alias("camera_move"),"node":alias("camera"),"time":6,"channels":["translation","rotation"]},
        {"op":"create_trs_clip","alias":"person_move","node":alias("person"),"name":"Arrive at desk","channels":["translation"]},
        {"op":"upsert_trs_key","clip":alias("person_move"),"time":5,"key":{"type":"translation","value":[2,0,0]}}
    ]), Value::Null).unwrap();
    session.apply_document(&edit.label, edit.document).unwrap();
    (session, edit.created_ids)
}

#[test]
fn camera_only_framing_and_keys_preserve_blocking_and_undo_as_one_revision() {
    let (mut session, ids) = scene();
    let before = session.document.clone();
    let revision = session.revision();
    let ops = json!([
        {"op":"frame_subject","camera":id(&ids["camera"]),"subject":id(&ids["person"]),"settings":{"occupancy":0.85,"subject_to_camera":[1,0.2,2],"width":640,"height":360}},
        {"op":"record_trs_key","clip":id(&ids["camera_move"]),"node":id(&ids["camera"]),"time":8,"channels":["translation","rotation"]}
    ]);
    let edit = prepare_wire(
        &session,
        ops,
        json!({"node_ids":[ids["camera"]],"clip_ids":[ids["camera_move"]]}),
    )
    .unwrap();
    assert_eq!(session.document, before);
    assert_eq!(session.revision(), revision);
    for node in before.nodes.iter().filter(|node| node.id != ids["camera"]) {
        assert_eq!(
            Some(node),
            edit.document.nodes.iter().find(|other| other.id == node.id)
        );
    }
    assert_eq!(before.assets, edit.document.assets);
    assert_eq!(
        before.animation.clips[&ids["person_move"]],
        edit.document.animation.clips[&ids["person_move"]]
    );
    assert_eq!(before.animation.players, edit.document.animation.players);
    let report =
        framing::describe_subject(&edit.document, &ids["camera"], &ids["person"], 640, 360)
            .unwrap();
    assert!(report.fully_inside_frustum);
    let camera = &edit.document.animation.clips[&ids["camera_move"]];
    assert!(
        camera
            .tracks
            .iter()
            .all(|track| track.times == vec![0.0, 6.0, 8.0])
    );
    let after = edit.document.clone();
    session.apply_document(&edit.label, edit.document).unwrap();
    assert!(session.undo());
    assert_eq!(session.document, before);
    assert!(session.redo());
    assert_eq!(session.document, after);
}

#[test]
fn late_out_of_scope_changes_and_wrong_clip_ownership_reject_the_entire_batch() {
    let (session, ids) = scene();
    let before = session.document.clone();
    let scope = json!({"node_ids":[ids["camera"]],"clip_ids":[ids["camera_move"]]});
    for forbidden in [
        json!({"op":"rename_node","node":id(&ids["desk"]),"name":"Unexpected change"}),
        json!({"op":"create_proxy","alias":"extra","kind":"chair","name":"Extra","position":[0,0,0]}),
        json!({"op":"set_environment_lighting","ambient":[0.3,0.3,0.3],"intensity":1,"rotation_radians":0}),
        json!({"op":"upsert_trs_key","clip":id(&ids["person_move"]),"time":5,"key":{"type":"translation","value":[4,0,0]}}),
    ] {
        let ops = json!([
            {"op":"frame_subject","camera":id(&ids["camera"]),"subject":id(&ids["person"]),"settings":{"occupancy":0.8}},
            forbidden
        ]);
        assert!(
            prepare_wire(&session, ops, scope.clone())
                .unwrap_err()
                .to_string()
                .contains("scope")
        );
        assert_eq!(session.document, before);
    }
    for scope in [
        json!({"node_ids":[ids["camera"]],"clip_ids":[ids["person_move"]]}),
        json!({"node_ids":[ids["camera"],ids["camera"]],"clip_ids":[]}),
        json!({"node_ids":["missing"],"clip_ids":[]}),
        json!({"node_ids":[],"clip_ids":["missing"]}),
    ] {
        assert!(
            prepare_wire(
                &session,
                json!([{"op":"rename_node","node":id(&ids["camera"]),"name":"Updated camera"}]),
                scope
            )
            .is_err()
        );
    }
}

#[test]
fn after_human_moves_desk_agent_updates_only_the_person_endpoint() {
    let (mut session, ids) = scene();
    let human = prepare_wire(&session, json!([
        {"op":"set_transform","node":id(&ids["desk"]),"local":{"translation":[3.5,0,-1],"rotation":[0,0,0,1],"scale":[1,1,1]}}
    ]), Value::Null).unwrap();
    session.apply_document("Move desk", human.document).unwrap();
    let before = session.document.clone();
    let desk = before
        .nodes
        .iter()
        .find(|node| node.id == ids["desk"])
        .unwrap();
    let [x, y, z] = desk.transform.translation;
    let edit = prepare_wire(&session, json!([
        {"op":"upsert_trs_key","clip":id(&ids["person_move"]),"time":5,"key":{"type":"translation","value":[x,y,z+1.0]}}
    ]), json!({"node_ids":[ids["person"]],"clip_ids":[ids["person_move"]]})).unwrap();
    assert_eq!(before.nodes, edit.document.nodes);
    assert_eq!(before.assets, edit.document.assets);
    assert_eq!(
        before.animation.clips[&ids["camera_move"]],
        edit.document.animation.clips[&ids["camera_move"]]
    );
    let track = &edit.document.animation.clips[&ids["person_move"]].tracks[0];
    assert_eq!(track.times, vec![0.0, 5.0]);
    let myth_scene_io::AnimationValues::Vector3(values) = &track.values else {
        panic!("translation")
    };
    assert_eq!(values.last(), Some(&[3.5, 0.0, 0.0]));
    session.apply_document(&edit.label, edit.document).unwrap();
    assert!(session.undo());
    assert_eq!(session.document, before);
}
