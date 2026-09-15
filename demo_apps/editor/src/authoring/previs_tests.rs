//! Replay the public JSON operations; preparation remains CPU-only and atomic.

use myth_scene_io::SceneDocument;
use serde_json::{Value, json};

use super::*;
use crate::previs::document as previs;
use crate::scene::session::EditorSession;

fn session() -> EditorSession {
    let mut document = SceneDocument::new();
    document
        .editor_metadata
        .insert("other-tool".into(), json!({"keep": true}));
    EditorSession::from_document(document, ".".into(), None).unwrap()
}

fn alias(name: &str) -> Value {
    json!({"type":"alias","alias":name})
}
fn id(value: &str) -> Value {
    json!({"type":"id","id":value})
}

fn request(session: &EditorSession, operations: Vec<Value>) -> EditRequest {
    let mut value = json!({"base_revision":session.revision(), "label":"Author previs"});
    value["operations"] = Value::Array(operations);
    serde_json::from_value(value).unwrap()
}

fn parameters(camera: Value, actor: Option<Value>, name: &str) -> Value {
    let actions: Vec<Value> = actor
        .into_iter()
        .map(|player| json!({"player":player,"action":"Transform"}))
        .collect();
    let mut value = json!({"name":name,"actions":actions,"start_frame":0,"end_frame":120,"fps":24,"width":1280,"height":720});
    value["camera"] = camera;
    value
}

fn setup() -> Vec<Value> {
    vec![
        json!({"op":"create_node","alias":"camera","kind":"camera","name":"Shot camera"}),
        json!({"op":"create_proxy","alias":"actor","kind":"person","name":"Hero Proxy","position":[0,0,0]}),
        json!({"op":"create_trs_clip","alias":"motion","node":alias("actor"),"name":"Arrival","channels":["translation"]}),
        json!({"op":"upsert_trs_key","clip":alias("motion"),"time":5,"key":{"type":"translation","value":[3,0,-2]}}),
    ]
}

fn create_shot(alias_name: &str, camera: Value, actor: Option<Value>, name: &str) -> Value {
    json!({"op":"create_shot","alias":alias_name,"parameters":parameters(camera, actor, name)})
}

fn shots(document: &SceneDocument, limit: u16, after: Option<String>) -> QueryPage {
    query(
        document,
        &QueryRequest {
            kind: QueryKind::Shots,
            limit,
            after_id: after,
            ids: Vec::new(),
            search: None,
        },
    )
    .unwrap()
}

#[test]
fn wire_batch_creates_four_proxies_motion_and_shot_in_one_undo() {
    let mut session = session();
    let before = session.document.clone();
    let revision = session.revision();
    let mut operations = setup();
    for kind in ["door", "desk", "chair"] {
        operations.push(json!({"op":"create_proxy","alias":kind,"kind":kind,"name":format!("{kind} Proxy"),"position":[2,0,1]}));
    }
    operations.push(create_shot(
        "take",
        alias("camera"),
        Some(alias("actor")),
        "1A",
    ));
    let mut replacement = parameters(alias("camera"), Some(alias("actor")), "1A close coverage");
    replacement["end_frame"] = json!(144);
    operations.push(json!({"op":"update_shot","shot":alias("take"),"parameters":replacement}));
    let prepared = prepare_builtin(&session, request(&session, operations)).unwrap();
    assert_eq!(session.document, before);
    assert_eq!(session.revision(), revision);
    assert!(!session.can_undo());
    for name in ["actor", "door", "desk", "chair"] {
        let root = prepared
            .document
            .nodes
            .iter()
            .find(|node| node.id == prepared.created_ids[name])
            .unwrap();
        assert!(root.children.len() > 1);
        assert!(root.mesh.is_none());
    }
    let page = shots(&prepared.document, 25, None);
    let QueryItem::Shot {
        shot,
        reference_diagnostics,
    } = &page.items[0]
    else {
        panic!("Shot query");
    };
    assert_eq!(shot.id, prepared.created_ids["take"]);
    assert_eq!(shot.camera, prepared.created_ids["camera"]);
    assert_eq!(shot.actions[0].player, prepared.created_ids["actor"]);
    assert_eq!(shot.name, "1A close coverage");
    assert_eq!(shot.end_frame, 144);
    assert!(reference_diagnostics.is_empty());
    assert_eq!(
        prepared.document.editor_metadata["other-tool"],
        before.editor_metadata["other-tool"]
    );
    let candidate = prepared.document.clone();
    session
        .apply_document(&prepared.label, prepared.document)
        .unwrap();
    assert!(session.undo());
    assert_eq!(session.document, before);
    assert!(!session.can_undo());
    assert!(session.redo());
    assert_eq!(session.document, candidate);
}

#[test]
fn typed_aliases_and_late_failures_leave_the_original_session_untouched() {
    let session = session();
    let before = session.document.clone();
    let revision = session.revision();
    let failures = [
        json!({"op":"delete_shot","shot":alias("actor")}),
        json!({"op":"update_shot","shot":alias("camera"),"parameters":parameters(alias("camera"),None,"wrong type")}),
        json!({"op":"rename_node","node":alias("take"),"name":"Wrong type"}),
        create_shot("wrong_camera", alias("take"), None, "Alias is a Shot"),
        create_shot(
            "wrong_player",
            alias("camera"),
            Some(alias("motion")),
            "Alias is a clip",
        ),
        json!({"op":"create_proxy","alias":"take","kind":"chair","name":"Duplicate alias","position":[0,0,0]}),
    ];
    for failure in failures {
        let mut operations = setup();
        operations.push(create_shot(
            "take",
            alias("camera"),
            Some(alias("actor")),
            "1A",
        ));
        operations.push(failure);
        assert!(prepare_builtin(&session, request(&session, operations)).is_err());
        assert_eq!(session.document, before);
        assert_eq!(session.revision(), revision);
        assert!(!session.can_undo());
    }
}

#[test]
fn bounded_queries_diagnose_deleted_references_and_ids_can_repair_or_delete_shots() {
    let mut session = session();
    let mut operations = setup();
    for (name, label) in [
        ("one", "First view"),
        ("two", "Second view"),
        ("three", "Third view"),
    ] {
        operations.push(create_shot(
            name,
            alias("camera"),
            Some(alias("actor")),
            label,
        ));
    }
    let prepared = prepare_builtin(&session, request(&session, operations)).unwrap();
    let camera_id = prepared.created_ids["camera"].clone();
    let actor_id = prepared.created_ids["actor"].clone();
    let shot_id = prepared.created_ids["one"].clone();
    session
        .apply_document(&prepared.label, prepared.document)
        .unwrap();
    let intact = session.document.clone();
    let first = shots(&intact, 2, None);
    assert_eq!(first.total_matches, 3);
    assert_eq!(first.items.len(), 2);
    let last = shots(&intact, 2, first.next_after_id.clone());
    assert_eq!(last.total_matches, 3);
    assert_eq!(last.items.len(), 1);
    assert!(last.next_after_id.is_none());
    assert!(first.items.last().unwrap().id() < last.items[0].id());
    let named = query(
        &intact,
        &QueryRequest {
            kind: QueryKind::Shots,
            limit: 1,
            after_id: None,
            ids: vec![shot_id.clone()],
            search: Some("FIRST".into()),
        },
    )
    .unwrap();
    assert_eq!(named.total_matches, 1);
    assert_eq!(named.items[0].id(), shot_id);

    let deleted_camera = prepare_builtin(
        &session,
        request(
            &session,
            vec![json!({"op":"delete_node","node":id(&camera_id)})],
        ),
    )
    .unwrap();
    session
        .apply_document("Delete camera", deleted_camera.document)
        .unwrap();
    assert_eq!(
        previs::read(&session.document).unwrap(),
        previs::read(&intact).unwrap()
    );
    for item in shots(&session.document, 25, None).items {
        let QueryItem::Shot {
            reference_diagnostics,
            ..
        } = item
        else {
            panic!("Shot query");
        };
        assert!(reference_diagnostics[0].contains("camera"));
    }
    let repaired = prepare_builtin(&session, request(&session, vec![
        json!({"op":"create_node","alias":"replacement","kind":"camera","name":"Replacement camera"}),
        json!({"op":"update_shot","shot":id(&shot_id),"parameters":parameters(alias("replacement"),Some(id(&actor_id)),"Repaired view")}),
    ])).unwrap();
    let replacement_id = repaired.created_ids["replacement"].clone();
    session
        .apply_document(&repaired.label, repaired.document)
        .unwrap();
    let metadata = previs::read(&session.document).unwrap();
    let repaired_shot = metadata
        .shots
        .iter()
        .find(|shot| shot.id == shot_id)
        .unwrap();
    assert_eq!(repaired_shot.camera, replacement_id);
    previs::validate_references(&session.document, repaired_shot).unwrap();

    let no_action =
        crate::animation::authoring::remove_action(&session.document, &actor_id, "Transform", true)
            .unwrap();
    session.apply_document("Delete action", no_action).unwrap();
    let diagnostic = query(
        &session.document,
        &QueryRequest {
            kind: QueryKind::Shots,
            limit: 1,
            after_id: None,
            ids: vec![shot_id.clone()],
            search: None,
        },
    )
    .unwrap();
    let QueryItem::Shot {
        reference_diagnostics,
        ..
    } = &diagnostic.items[0]
    else {
        panic!("Shot query");
    };
    assert!(reference_diagnostics[0].contains("action"));
    let before_delete = session.document.clone();
    let deletion = prepare_builtin(
        &session,
        request(
            &session,
            vec![json!({"op":"delete_shot","shot":id(&shot_id)})],
        ),
    )
    .unwrap();
    assert_eq!(deletion.document.nodes, before_delete.nodes);
    assert_eq!(deletion.document.assets, before_delete.assets);
    assert_eq!(deletion.document.animation, before_delete.animation);
    assert_eq!(previs::read(&deletion.document).unwrap().shots.len(), 2);
}

#[test]
fn invalid_shot_parameters_limits_and_malformed_metadata_fail_atomically() {
    let session = session();
    let before = session.document.clone();
    let mut cases = Vec::new();
    for (field, value) in [
        ("fps", json!(0)),
        ("end_frame", json!(0)),
        ("end_frame", json!(36_001)),
        ("end_frame", json!(1_000_001)),
    ] {
        let mut params = parameters(alias("camera"), Some(alias("actor")), "Invalid");
        params[field] = value;
        cases.push(params);
    }
    let mut params = parameters(alias("actor"), None, "Non-camera node");
    cases.push(params);
    params = parameters(
        alias("camera"),
        Some(alias("actor")),
        "Wrong exact action key",
    );
    params["actions"][0]["action"] = json!("Arrival");
    cases.push(params);
    params = parameters(alias("camera"), Some(alias("actor")), "Duplicate player");
    params["actions"] = json!([params["actions"][0].clone(), params["actions"][0].clone()]);
    cases.push(params);
    params = parameters(alias("camera"), None, "Too many pixels");
    params["width"] = json!(4096);
    params["height"] = json!(4096);
    cases.push(params);
    for parameters in cases {
        let mut operations = setup();
        operations.push(json!({"op":"create_shot","alias":"bad","parameters":parameters}));
        assert!(prepare_builtin(&session, request(&session, operations)).is_err());
        assert_eq!(session.document, before);
    }
    let mut operations = setup();
    for index in 0..=previs::MAX_SHOTS {
        operations.push(create_shot(
            &format!("shot{index}"),
            alias("camera"),
            None,
            "Many views",
        ));
    }
    assert!(prepare_builtin(&session, request(&session, operations)).is_err());
    assert_eq!(session.document, before);
    for value in [
        json!({"version":2,"shots":[]}),
        json!({"version":1,"shots":"broken"}),
    ] {
        let mut document = before.clone();
        document
            .editor_metadata
            .insert(previs::METADATA_KEY.into(), value);
        let broken = EditorSession::from_document(document.clone(), ".".into(), None).unwrap();
        let mut operations = setup();
        operations.push(create_shot(
            "take",
            alias("camera"),
            None,
            "Cannot overwrite",
        ));
        assert!(prepare_builtin(&broken, request(&broken, operations)).is_err());
        assert!(
            query(
                &document,
                &QueryRequest {
                    kind: QueryKind::Shots,
                    limit: 25,
                    after_id: None,
                    ids: Vec::new(),
                    search: None
                }
            )
            .is_err()
        );
        assert_eq!(broken.document, document);
        assert!(!broken.can_undo());
    }
}

#[test]
fn capability_schema_advertises_strict_proxy_and_absolute_time_shot_shapes() {
    let catalog = capabilities();
    let variants = catalog.edit_request_schema["properties"]["operations"]["items"]["anyOf"]
        .as_array()
        .unwrap();
    for tag in ["create_proxy", "create_shot", "update_shot", "delete_shot"] {
        let shape = variants
            .iter()
            .find(|value| value["properties"]["op"]["const"] == tag)
            .unwrap();
        assert_eq!(shape["additionalProperties"], false);
    }
    assert!(
        catalog.query_request_schema["properties"]["kind"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("shots"))
    );
    let shot = &catalog.edit_request_schema["$defs"]["shot_parameters"];
    assert_eq!(shot["additionalProperties"], false);
    assert_eq!(shot["properties"]["actions"]["maxItems"], 16);
    assert_eq!(
        shot["properties"]["end_frame"]["maximum"],
        previs::MAX_ABSOLUTE_FRAME
    );
    assert!(shot["description"].as_str().unwrap().contains("absolute"));
    let valid = create_shot("take", id("camera"), None, "1A");
    let roundtrip: EditOperation = serde_json::from_value(valid.clone()).unwrap();
    assert_eq!(serde_json::to_value(roundtrip).unwrap(), valid);
    let mut extra = valid.clone();
    extra["parameters"]["look_at_subject"] = json!("hero");
    assert!(serde_json::from_value::<EditOperation>(extra).is_err());
    let mut incomplete = valid;
    incomplete["parameters"]
        .as_object_mut()
        .unwrap()
        .remove("fps");
    assert!(serde_json::from_value::<EditOperation>(incomplete).is_err());
    assert!(serde_json::from_value::<EditOperation>(json!({"op":"create_proxy","alias":"bad","kind":"spaceship","name":"Bad","position":[0,0,0]})).is_err());
}
