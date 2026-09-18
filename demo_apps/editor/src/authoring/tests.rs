use std::collections::BTreeMap;

use myth_scene_io::{AssetDocument, MaterialDocument, SceneDocument, TransformDocument};
use serde_json::{Value, json};

use super::*;
use crate::scene::session::EditorSession;

fn session() -> EditorSession {
    EditorSession::from_document(SceneDocument::new(), std::env::temp_dir(), None).unwrap()
}

fn request(session: &EditorSession, operations: Value) -> EditRequest {
    let mut wire = json!({"base_revision":session.revision(),"label":"Test authoring proposal"});
    wire["operations"] = operations;
    serde_json::from_value(wire).unwrap()
}

fn proposal(session: &EditorSession, operations: Value) -> PreparedEdit {
    prepare_builtin(session, request(session, operations)).unwrap()
}

fn create(alias: &str, kind: &str) -> Value {
    json!({"op":"create_node","alias":alias,"kind":kind,"name":alias})
}

fn alias(value: &str) -> Value {
    json!({"type":"alias","alias":value})
}
fn id(value: &str) -> Value {
    json!({"type":"id","id":value})
}

#[test]
fn batch_prepares_without_mutation_and_commits_as_one_undo() {
    let mut session = session();
    let original = session.document.clone();
    let revision = session.revision();
    let prepared = proposal(
        &session,
        json!([
            create("group","empty"),
            {"op":"create_node","alias":"box","kind":"box","name":"Hero box","parent":alias("group")},
            {"op":"set_transform","node":alias("box"),"local":{"translation":[1,2,3],"rotation":[0,0,0,1],"scale":[2,2,2]}},
            {"op":"create_material","alias":"paint","name":"Red paint","parameters":{"type":"physical","color":[0.8,0.1,0.1,1],"roughness":0.4,"metalness":0.2}},
            {"op":"assign_material","node":alias("box"),"material":alias("paint")}
        ]),
    );
    assert_eq!(session.document, original);
    assert_eq!(session.revision(), revision);
    assert!(!session.can_undo());
    let box_id = &prepared.created_ids["box"];
    let box_node = prepared
        .document
        .nodes
        .iter()
        .find(|node| &node.id == box_id)
        .unwrap();
    assert_eq!(
        box_node.transform,
        TransformDocument {
            translation: [1.0, 2.0, 3.0],
            scale: [2.0; 3],
            ..Default::default()
        }
    );
    assert_eq!(
        box_node.mesh.as_ref().unwrap().material,
        prepared.created_ids["paint"]
    );
    assert_eq!(
        prepared.document.roots,
        vec![prepared.created_ids["group"].clone()]
    );
    assert_eq!(prepared.summary.len(), 5);
    session
        .apply_document(&prepared.label, prepared.document)
        .unwrap();
    assert!(session.can_undo());
    assert!(session.undo());
    assert_eq!(session.document, original);
    assert!(!session.can_undo());
    assert!(session.redo());
    assert_eq!(session.document.nodes.len(), 2);
}

#[test]
fn late_failure_and_invalid_aliases_leave_source_and_history_intact() {
    let session = session();
    let original = session.document.clone();
    for operations in [
        json!([create("box","box"),{"op":"assign_material","node":alias("box"),"material":id("missing")}]),
        json!([create("box", "box"), create("box", "sphere")]),
        json!([{"op":"create_node","alias":"box","kind":"box","name":"box","parent":alias("future")},create("future","empty")]),
        json!([create("box","box"),{"op":"assign_material","node":alias("box"),"material":alias("box")}]),
        json!([create("bad/alias", "box")]),
    ] {
        assert!(prepare_builtin(&session, request(&session, operations)).is_err());
        assert_eq!(session.document, original);
        assert!(!session.can_undo());
    }
}

#[test]
fn stale_revisions_and_open_gestures_are_rejected() {
    let mut session = session();
    let old = request(&session, json!([create("box", "box")]));
    let prepared = prepare_builtin(&session, old.clone()).unwrap();
    session
        .apply_document(&prepared.label, prepared.document)
        .unwrap();
    assert!(prepare_builtin(&session, old.clone()).is_err());
    assert!(session.undo());
    assert!(prepare_builtin(&session, old).is_err());
    assert!(session.begin_edit());
    assert!(prepare_builtin(&session, request(&session, json!([create("box", "box")]))).is_err());
}

#[test]
fn transforms_require_finite_values_and_unit_quaternions() {
    let session = session();
    let mut request = request(&session, json!([create("box", "box")]));
    let transform = |local| EditOperation::SetTransform {
        node: EntityRef::Alias {
            alias: "box".into(),
        },
        local,
    };
    request.operations.push(transform(TransformDocument {
        rotation: [0.0; 4],
        ..Default::default()
    }));
    assert!(prepare_builtin(&session, request.clone()).is_err());
    *request.operations.last_mut().unwrap() = transform(TransformDocument {
        translation: [f32::NAN, 0.0, 0.0],
        ..Default::default()
    });
    assert!(prepare_builtin(&session, request).is_err());
}

#[test]
fn material_updates_keep_extensions_and_reject_implicit_type_conversion() {
    let mut session = session();
    let prepared = proposal(&session, json!([create("box", "box")]));
    let node = &prepared.document.nodes[0];
    let material_id = node.mesh.as_ref().unwrap().material.clone();
    session
        .apply_document(&prepared.label, prepared.document)
        .unwrap();
    let AssetDocument::Material(MaterialDocument::Physical(material)) =
        session.document.assets.get_mut(&material_id).unwrap()
    else {
        panic!("physical material");
    };
    material.data.parameters.clearcoat = 0.67;
    material.data.parameters.ior = 1.65;
    let prepared = proposal(
        &session,
        json!([{"op":"set_material","material":id(&material_id),"parameters":{"type":"physical","color":[0.2,0.3,0.4,1],"roughness":0.8,"metalness":0.1}}]),
    );
    let AssetDocument::Material(MaterialDocument::Physical(material)) =
        &prepared.document.assets[&material_id]
    else {
        panic!("physical material");
    };
    assert!((material.data.parameters.clearcoat - 0.67).abs() < f32::EPSILON);
    assert!((material.data.parameters.ior - 1.65).abs() < f32::EPSILON);
    assert!(prepare_builtin(&session,request(&session,json!([{"op":"set_material","material":id(&material_id),"parameters":{"type":"unlit","color":[1,1,1,1]}}]))).is_err());
}

#[test]
fn registered_behavior_defaults_and_reference_validation_are_reused() {
    let session = session();
    let attach = json!({"op":"attach_behavior","alias":"spin","type_id":"myth.rotator","version":1,"owner":{"type":"node","node":alias("box")},"node_refs":{},"asset_refs":{},"enabled":true});
    let prepared = proposal(&session, json!([create("box", "box"), attach.clone()]));
    let behavior = &prepared.document.behaviors[0];
    assert_eq!(behavior.id, prepared.created_ids["spin"]);
    assert_eq!(
        behavior.owner,
        myth_scene_io::BehaviorOwner::Node(prepared.created_ids["box"].clone())
    );
    assert!(behavior.params.is_object());
    let mut unknown = attach.clone();
    unknown["type_id"] = json!("unregistered.native.code");
    assert!(
        prepare_builtin(
            &session,
            request(&session, json!([create("box", "box"), unknown]))
        )
        .is_err()
    );
    let mut bad_reference = attach;
    bad_reference["node_refs"] = json!({"undeclared":id("missing")});
    assert!(
        prepare_builtin(
            &session,
            request(&session, json!([create("box", "box"), bad_reference]))
        )
        .is_err()
    );
}

#[test]
fn project_catalog_types_are_supported_as_data_without_execution() {
    let session = session();
    let mut descriptor = myth_scene_io::BehaviorTypeDescriptor::opaque("project.example", 1);
    descriptor.owner = myth_scene_io::BehaviorOwnerPolicy::Scene;
    descriptor.defaults = json!({"speed":1});
    let mut catalog = myth_scene_io::BehaviorCatalog::default();
    catalog.types.push(descriptor);
    let request = request(
        &session,
        json!([{"op":"attach_behavior","alias":"project","type_id":"project.example","version":1,"owner":{"type":"scene"},"node_refs":{},"asset_refs":{},"enabled":false}]),
    );
    assert!(prepare_builtin(&session, request.clone()).is_err());
    let prepared = prepare(&session, request, &catalog).unwrap();
    assert_eq!(prepared.document.behaviors[0].type_id, "project.example");
}

#[test]
fn camera_motion_roundtrips_with_rest_pose_and_key_identity() {
    let session = session();
    let prepared = proposal(
        &session,
        json!([
            create("camera","camera"),
            {"op":"set_transform","node":alias("camera"),"local":{"translation":[0,2,6],"rotation":[0,0,0,1],"scale":[1,1,1]}},
            {"op":"create_trs_clip","alias":"motion","node":alias("camera"),"name":"Five second shot","channels":["translation","rotation"]},
            {"op":"upsert_trs_key","clip":alias("motion"),"time":5,"key":{"type":"translation","value":[3,2,6]}},
            {"op":"upsert_trs_key","clip":alias("motion"),"time":5,"key":{"type":"rotation","value":[0,0,0,1]}}
        ]),
    );
    let camera = &prepared.created_ids["camera"];
    let clip = &prepared.created_ids["motion"];
    let reopened = SceneDocument::from_json(&prepared.document.to_json().unwrap()).unwrap();
    assert_eq!(reopened, prepared.document);
    assert_eq!(
        reopened.animation.rest_transforms[camera],
        TransformDocument {
            translation: [0.0, 2.0, 6.0],
            ..Default::default()
        }
    );
    assert_eq!(
        reopened.animation.clips[clip].tracks[0].times,
        vec![0.0, 5.0]
    );
    assert!((reopened.animation.clips[clip].duration - 5.0).abs() < f32::EPSILON);
    assert!(
        reopened.animation.players[camera]
            .actions
            .values()
            .all(|action| action.targets.iter().all(|target| target == camera))
    );
    let mut shared = EditorSession::from_document(reopened, std::env::temp_dir(), None).unwrap();
    let action = shared.document.animation.players[camera]
        .actions
        .values()
        .next()
        .unwrap()
        .clone();
    shared
        .document
        .animation
        .players
        .get_mut(camera)
        .unwrap()
        .actions
        .insert("Another user".into(), action);
    assert!(prepare_builtin(&shared,request(&shared,json!([{"op":"upsert_trs_key","clip":id(clip),"time":3,"key":{"type":"translation","value":[1,2,3]}}]))).is_err());
}

#[test]
fn camera_look_at_is_deterministic_and_rejects_unsupported_parent_chains() {
    let session = session();
    let operations = json!([
        create("camera","camera"),
        {"op":"set_transform","node":alias("camera"),"local":{"translation":[1,2,6],"rotation":[0,0,0,1],"scale":[1,1,1]}},
        {"op":"camera_look_at","node":alias("camera"),"target_world":[0,0,0],"up_world":[0,1,0]}
    ]);
    let prepared = proposal(&session, operations);
    let camera = &prepared.document.nodes[0];
    let forward = glam::Quat::from_array(camera.transform.rotation) * -glam::Vec3::Z;
    assert!(forward.abs_diff_eq(
        -glam::Vec3::from_array(camera.transform.translation).normalize(),
        1e-5
    ));
    let bad = json!([
        create("group","empty"),
        {"op":"set_transform","node":alias("group"),"local":{"translation":[0,0,0],"rotation":[0,0,0,1],"scale":[2,1,1]}},
        {"op":"create_node","alias":"camera","kind":"camera","name":"camera","parent":alias("group")},
        {"op":"camera_look_at","node":alias("camera"),"target_world":[0,0,0],"up_world":[0,1,0]}
    ]);
    assert!(prepare_builtin(&session, request(&session, bad)).is_err());
    assert!(prepare_builtin(&session,request(&session,json!([create("camera","camera"),{"op":"camera_look_at","node":alias("camera"),"target_world":[0,2,6],"up_world":[0,1,0]}]))).is_err());
}

#[test]
fn typed_light_and_camera_edits_preserve_unexposed_settings() {
    let session = session();
    let prepared = proposal(
        &session,
        json!([
            create("camera","camera"),create("light","point_light"),
            {"op":"set_camera","node":alias("camera"),"parameters":{"projection":"perspective","fov_radians":1,"aspect":2,"near":0.2,"far":500,"ortho_size":10}},
            {"op":"set_light","node":alias("light"),"parameters":{"color":[1,0.8,0.6],"intensity":50,"kind":{"kind":"point","range":20},"cast_shadows":true}},
            {"op":"set_active_camera","node":alias("camera")}
        ]),
    );
    let defaults = proposal(
        &session,
        json!([create("camera", "camera"), create("light", "point_light")]),
    );
    assert_eq!(
        prepared.document.nodes[0]
            .camera
            .as_ref()
            .unwrap()
            .anti_aliasing,
        defaults.document.nodes[0]
            .camera
            .as_ref()
            .unwrap()
            .anti_aliasing
    );
    assert_eq!(
        prepared.document.nodes[1].light.as_ref().unwrap().shadow,
        defaults.document.nodes[1].light.as_ref().unwrap().shadow
    );
    assert_eq!(
        prepared.document.active_camera.as_deref(),
        Some(prepared.created_ids["camera"].as_str())
    );
    assert!(prepare_builtin(&session,request(&session,json!([create("light","point_light"),{"op":"set_light","node":alias("light"),"parameters":{"color":[1,1,1],"intensity":-1,"kind":{"kind":"point","range":20},"cast_shadows":false}}]))).is_err());
}

#[test]
fn query_pages_are_stable_and_exclude_dense_animation_and_metadata() {
    let session = session();
    let prepared = proposal(
        &session,
        json!([create("camera","camera"),create("box","box"),create("light","point_light"),
        {"op":"create_trs_clip","alias":"motion","node":alias("camera"),"name":"Camera move","channels":["translation"]}]),
    );
    let query_request = QueryRequest {
        kind: QueryKind::Nodes,
        after_id: None,
        limit: 2,
        ids: Vec::new(),
        search: None,
    };
    let first = query(&prepared.document, &query_request).unwrap();
    assert_eq!(first.total_matches, 3);
    assert_eq!(first.items.len(), 2);
    let second = query(
        &prepared.document,
        &QueryRequest {
            after_id: first.next_after_id.clone(),
            ..query_request
        },
    )
    .unwrap();
    assert_eq!(second.items.len(), 1);
    assert!(second.next_after_id.is_none());
    assert!(first.items[1].id() < second.items[0].id());
    let animation = query(
        &prepared.document,
        &QueryRequest {
            kind: QueryKind::Animations,
            after_id: None,
            limit: 25,
            ids: Vec::new(),
            search: Some("move".into()),
        },
    )
    .unwrap();
    let response = serde_json::to_value(animation).unwrap();
    assert_eq!(response["items"][0]["keys"], 1);
    assert!(response["items"][0].get("values").is_none());
    assert!(response["items"][0].get("editor_metadata").is_none());
}

#[test]
fn grouped_nodes_report_root_and_explicit_part_edits_keep_their_target() {
    let empty = session();
    let prepared = proposal(
        &empty,
        json!([
            create("cabinet", "empty"),
            {"op":"create_node","alias":"door","kind":"empty","name":"Door","parent":alias("cabinet")}
        ]),
    );
    let cabinet = prepared.created_ids["cabinet"].clone();
    let door = prepared.created_ids["door"].clone();
    let mut document = prepared.document;
    crate::scene::node_policy::set_select_as_unit(&mut document, &cabinet, true).unwrap();
    let session = EditorSession::from_document(document, std::env::temp_dir(), None).unwrap();
    let result = query(
        &session.document,
        &QueryRequest {
            kind: QueryKind::Nodes,
            ids: vec![cabinet.clone(), door.clone()],
            after_id: None,
            limit: 25,
            search: None,
        },
    )
    .unwrap();
    for item in result.items {
        let QueryItem::Node {
            id,
            group_root,
            select_as_unit,
            locked,
            effective_lock_source,
            transform_lock_source,
            ..
        } = item
        else {
            panic!("expected node query");
        };
        assert_eq!(group_root.as_deref(), Some(cabinet.as_str()));
        assert_eq!(select_as_unit, id == cabinet);
        assert!(!locked);
        assert!(effective_lock_source.is_none());
        assert!(transform_lock_source.is_none());
    }

    let moved = proposal(
        &session,
        json!([{"op":"set_transform","node":id(&door),"local":{"translation":[1,2,3],"rotation":[0,0,0,1],"scale":[1,1,1]}}]),
    );
    assert_eq!(
        moved.document.nodes.iter().find(|node| node.id == cabinet),
        session
            .document
            .nodes
            .iter()
            .find(|node| node.id == cabinet)
    );
    assert_eq!(moved.summary[0].targets, vec![door.clone()]);
    let deleted = proposal(&session, json!([{"op":"delete_node","node":id(&door)}]));
    assert!(deleted.document.nodes.iter().any(|node| node.id == cabinet));
    assert!(!deleted.document.nodes.iter().any(|node| node.id == door));
    assert_eq!(session.document.nodes.len(), 2);
    assert!(!session.can_undo());
}

#[test]
fn node_queries_explain_inherited_locks_and_preparation_cannot_bypass_them() {
    let mut document = SceneDocument::new();
    let mut parent = myth_scene_io::NodeDocument::new("cabinet");
    parent.children.push("door".into());
    let mut child = myth_scene_io::NodeDocument::new("door");
    child.children.push("handle".into());
    document.nodes = vec![parent, child, myth_scene_io::NodeDocument::new("handle")];
    document.roots.push("cabinet".into());
    crate::scene::node_policy::set_select_as_unit(&mut document, "cabinet", true).unwrap();
    crate::scene::node_policy::set_locked(&mut document, "door", true).unwrap();
    let session = EditorSession::from_document(document, std::env::temp_dir(), None).unwrap();
    let before = session.document.clone();
    let page = query(
        &session.document,
        &QueryRequest {
            kind: QueryKind::Nodes,
            ids: vec![],
            after_id: None,
            limit: 25,
            search: None,
        },
    )
    .unwrap();
    let value = serde_json::to_value(page).unwrap();
    for item in value["items"].as_array().unwrap() {
        assert_eq!(item["group_root"], "cabinet");
        assert_eq!(item["locked"], item["id"] == "door");
        assert_eq!(item["transform_lock_source"], "door");
        if item["id"] == "cabinet" {
            assert!(item["effective_lock_source"].is_null());
        } else {
            assert_eq!(item["effective_lock_source"], "door");
        }
    }
    for operation in [
        json!({"op":"set_transform","node":id("cabinet"),"local":{"translation":[1,0,0],"rotation":[0,0,0,1],"scale":[1,1,1]}}),
        json!({"op":"set_transform","node":id("handle"),"local":{"translation":[1,0,0],"rotation":[0,0,0,1],"scale":[1,1,1]}}),
        json!({"op":"rename_node","node":id("handle"),"name":"Edited handle"}),
        json!({"op":"delete_node","node":id("cabinet")}),
    ] {
        assert!(prepare_builtin(&session, request(&session, json!([operation]))).is_err());
        assert_eq!(session.document, before);
        assert!(!session.can_undo());
    }
}

#[test]
fn wire_contract_rejects_unknown_fields_and_bounded_work() {
    let session = session();
    let mut wire = serde_json::to_value(request(&session, json!([create("box", "box")]))).unwrap();
    assert!(serde_json::from_value::<EditRequest>(wire.clone()).is_ok());
    wire["operations"][0]["shell"] = json!("unexpected");
    assert!(serde_json::from_value::<EditRequest>(wire).is_err());
    assert!(prepare_builtin(&session, request(&session, json!([]))).is_err());
    let request = EditRequest {
        base_revision: session.revision(),
        scope: None,
        label: "Too many".into(),
        operations: (0..=MAX_OPERATIONS)
            .map(|i| EditOperation::CreateNode {
                alias: format!("n{i}"),
                kind: NodeKind::Empty,
                name: format!("n{i}"),
                parent: None,
            })
            .collect(),
    };
    assert!(prepare_builtin(&session, request).is_err());
    let catalog = capabilities();
    let variants = catalog.edit_request_schema["properties"]["operations"]["items"]["anyOf"]
        .as_array()
        .unwrap();
    let advertised: BTreeMap<_, _> = variants
        .iter()
        .map(|variant| {
            (
                variant["properties"]["op"]["const"].as_str().unwrap(),
                variant,
            )
        })
        .collect();
    assert!(advertised.contains_key("assign_texture"));
    assert!(advertised.contains_key("camera_look_at"));
    assert_eq!(
        catalog.query_request_schema["properties"]["limit"]["maximum"],
        MAX_QUERY_LIMIT
    );
}

#[test]
fn schema_refs_resolve_and_optional_wire_fields_match_serde() {
    fn check_refs(value: &Value, root: &Value) {
        match value {
            Value::Object(fields) => {
                if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
                    assert!(reference.starts_with('#'));
                    assert!(
                        root.pointer(&reference[1..]).is_some(),
                        "missing schema {reference}"
                    );
                }
                for value in fields.values() {
                    check_refs(value, root);
                }
            }
            Value::Array(values) => {
                for value in values {
                    check_refs(value, root);
                }
            }
            _ => {}
        }
    }
    let schema = edit_request_schema();
    check_refs(&schema, &schema);
    let minimal: QueryRequest = serde_json::from_value(json!({"kind":"nodes"})).unwrap();
    assert_eq!(minimal.limit, 25);
    assert!(minimal.ids.is_empty());
    assert!(minimal.after_id.is_none());
    let minimal = create("root", "empty");
    let operation: EditOperation = serde_json::from_value(minimal).unwrap();
    assert!(matches!(
        operation,
        EditOperation::CreateNode { parent: None, .. }
    ));
    let null_parent: EditOperation = serde_json::from_value(
        json!({"op":"create_node","alias":"root","kind":"empty","name":"root","parent":null}),
    )
    .unwrap();
    assert!(matches!(
        null_parent,
        EditOperation::CreateNode { parent: None, .. }
    ));
}

#[test]
fn tool_schemas_have_explicit_value_shapes_and_typed_discriminators() {
    fn check(schema: &Value) {
        let fields = schema.as_object().expect("schema object");
        assert!(
            fields.contains_key("type")
                || fields.contains_key("anyOf")
                || fields.contains_key("$ref"),
            "provider schema has no value shape: {schema}"
        );
        assert!(!fields.contains_key("oneOf"));
        if fields.contains_key("const") {
            assert_eq!(schema["type"], "string");
            assert!(schema["const"].is_string());
        }
        for keyword in ["properties", "$defs"] {
            if let Some(children) = fields.get(keyword).and_then(Value::as_object) {
                for child in children.values() {
                    check(child);
                }
            }
        }
        for keyword in ["items", "additionalProperties"] {
            if let Some(child) = fields.get(keyword).filter(|child| child.is_object()) {
                check(child);
            }
        }
        if let Some(variants) = fields.get("anyOf").and_then(Value::as_array) {
            assert!(!variants.is_empty());
            for child in variants {
                check(child);
            }
        }
    }
    check(&edit_request_schema());
    check(&query_request_schema());
}

#[test]
fn tool_schemas_avoid_oversized_numeric_literals() {
    fn check(value: &Value) {
        match value {
            Value::Number(number) => {
                let number = number.as_f64().unwrap();
                assert!(
                    number.is_finite() && number.abs() <= 9_007_199_254_740_991.0,
                    "schema numeric literal exceeds the interoperable integer range: {number}"
                );
            }
            Value::Object(fields) => {
                for value in fields.values() {
                    check(value);
                }
            }
            Value::Array(values) => {
                for value in values {
                    check(value);
                }
            }
            _ => {}
        }
    }
    let schema = edit_request_schema();
    check(&schema);
    check(&query_request_schema());
    assert_eq!(schema["properties"]["base_revision"]["type"], "integer");
    assert_eq!(schema["properties"]["base_revision"]["minimum"], 0);
    assert!(
        schema["properties"]["base_revision"]
            .get("maximum")
            .is_none()
    );
}

#[test]
fn revision_wire_format_preserves_the_full_u64_domain() {
    for revision in [0, 1, u64::MAX - 1, u64::MAX] {
        let wire = format!(
            r#"{{"base_revision":{revision},"label":"Revision boundary","operations":[]}}"#
        );
        let request: EditRequest = serde_json::from_str(&wire).unwrap();
        assert_eq!(request.base_revision, revision);
        let round_trip: EditRequest =
            serde_json::from_str(&serde_json::to_string(&request).unwrap()).unwrap();
        assert_eq!(round_trip.base_revision, revision);
    }
    for revision in ["18446744073709551616", "-1", "1.5"] {
        let wire = format!(
            r#"{{"base_revision":{revision},"label":"Revision boundary","operations":[]}}"#
        );
        assert!(serde_json::from_str::<EditRequest>(&wire).is_err());
    }
}

#[test]
fn tagged_unions_remain_exclusive_with_any_of() {
    let schema = edit_request_schema();
    for (pointer, tag) in [
        ("/properties/operations/items/anyOf", "op"),
        ("/$defs/entity_ref/anyOf", "type"),
        ("/$defs/material/anyOf", "type"),
        ("/$defs/light/properties/kind/anyOf", "kind"),
        ("/$defs/owner/anyOf", "type"),
        ("/$defs/key/anyOf", "type"),
        ("/$defs/camera_aa/anyOf", "mode"),
        ("/$defs/background/anyOf", "mode"),
    ] {
        let variants = schema.pointer(pointer).unwrap().as_array().unwrap();
        let mut tags = std::collections::BTreeSet::new();
        for variant in variants {
            let required = variant["required"].as_array().unwrap();
            assert!(required.iter().any(|field| field == tag));
            assert!(tags.insert(variant["properties"][tag]["const"].as_str().unwrap()));
        }
        assert_eq!(tags.len(), variants.len());
    }
}

#[test]
fn behavior_params_keep_arbitrary_recursive_json_and_optional_defaults() {
    let schema = edit_request_schema();
    let operation = schema["properties"]["operations"]["items"]["anyOf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|operation| operation["properties"]["op"]["const"] == "attach_behavior")
        .unwrap();
    assert_eq!(
        operation["properties"]["params"]["$ref"],
        "#/$defs/json_value"
    );
    assert!(
        !operation["required"]
            .as_array()
            .unwrap()
            .contains(&json!("params"))
    );
    let shapes: BTreeMap<_, _> = schema["$defs"]["json_value"]["anyOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|shape| (shape["type"].as_str().unwrap(), shape))
        .collect();
    assert_eq!(
        shapes.keys().copied().collect::<Vec<_>>(),
        ["array", "boolean", "null", "number", "object", "string"]
    );
    assert_eq!(shapes["array"]["items"]["$ref"], "#/$defs/json_value");
    assert_eq!(
        shapes["object"]["additionalProperties"]["$ref"],
        "#/$defs/json_value"
    );
    for params in [
        Value::Null,
        json!(true),
        json!(-1.25),
        json!(""),
        json!([]),
        json!({}),
        json!({"custom property":[null,false,2,"text",{"nested":[1,2,3]}]}),
    ] {
        let mut wire = json!({"op":"attach_behavior","alias":"custom","type_id":"example",
            "version":1,"owner":{"type":"scene"},"node_refs":{},"asset_refs":{},"enabled":true});
        let defaults: EditOperation = serde_json::from_value(wire.clone()).unwrap();
        assert!(matches!(
            defaults,
            EditOperation::AttachBehavior { params: None, .. }
        ));
        wire["params"] = params.clone();
        let parsed: EditOperation = serde_json::from_value(wire).unwrap();
        assert_eq!(serde_json::to_value(parsed).unwrap()["params"], params);
    }
}

#[test]
fn recording_look_at_keeps_initial_keys_and_saves_the_final_authored_rest_pose() {
    let session = session();
    let prepared = proposal(
        &session,
        json!([
            create("camera","camera"),
            {"op":"set_transform","node":alias("camera"),"local":{"translation":[0,0,6],"rotation":[0,0,0,1],"scale":[1,1,1]}},
            {"op":"create_trs_clip","alias":"shot","node":alias("camera"),"name":"Shot","channels":["translation","rotation"]},
            {"op":"set_transform","node":alias("camera"),"local":{"translation":[3,0,6],"rotation":[0,0,0,1],"scale":[1,1,1]}},
            {"op":"camera_look_at","node":alias("camera"),"target_world":[0,0,0],"up_world":[0,1,0]},
            {"op":"record_trs_key","clip":alias("shot"),"node":alias("camera"),"time":5,"channels":["translation","rotation"]}
        ]),
    );
    let camera = &prepared.created_ids["camera"];
    let authored = &prepared
        .document
        .nodes
        .iter()
        .find(|node| &node.id == camera)
        .unwrap()
        .transform;
    assert_eq!(
        &prepared.document.animation.rest_transforms[camera],
        authored
    );
    assert_eq!(
        authored.translation.map(f32::to_bits),
        [3.0, 0.0, 6.0].map(f32::to_bits)
    );
    let clip = &prepared.document.animation.clips[&prepared.created_ids["shot"]];
    let myth_scene_io::AnimationValues::Vector3(positions) = &clip.tracks[0].values else {
        panic!("translation keys");
    };
    let myth_scene_io::AnimationValues::Quaternion(rotations) = &clip.tracks[1].values else {
        panic!("quaternion keys");
    };
    assert_eq!(positions.len(), 2);
    assert_eq!(rotations.len(), 2);
    assert_eq!(
        TransformDocument {
            translation: positions[0],
            rotation: rotations[0],
            ..Default::default()
        },
        TransformDocument {
            translation: [0.0, 0.0, 6.0],
            ..Default::default()
        }
    );
    let forward = glam::Quat::from_array(rotations[1]) * -glam::Vec3::Z;
    assert!(forward.abs_diff_eq(glam::Vec3::new(-3.0, 0.0, -6.0).normalize(), 1e-5));
}

#[test]
fn unique_material_preserves_textures_source_and_advanced_values_for_one_mesh() {
    let source_session = session();
    let prepared = proposal(
        &source_session,
        json!([create("first", "box"), create("second", "box")]),
    );
    let first = prepared.created_ids["first"].clone();
    let second = prepared.created_ids["second"].clone();
    let mut document = prepared.document;
    let source_id = document
        .nodes
        .iter()
        .find(|node| node.id == first)
        .unwrap()
        .mesh
        .as_ref()
        .unwrap()
        .material
        .clone();
    document
        .nodes
        .iter_mut()
        .find(|node| node.id == second)
        .unwrap()
        .mesh
        .as_mut()
        .unwrap()
        .material
        .clone_from(&source_id);
    document.assets.insert(
        "texture".into(),
        AssetDocument::Texture(myth_scene_io::TextureDocument::Checkerboard {
            size: 8,
            squares: 2,
        }),
    );
    let mut material = MaterialDocument::physical([0.1, 0.2, 0.3, 1.0], 0.4, 0.5);
    let MaterialDocument::Physical(physical) = &mut material else {
        panic!("physical material");
    };
    physical.data.parameters.clearcoat = 0.75;
    physical.data.parameters.ior = 1.7;
    physical.data.textures.insert(
        "map".into(),
        myth_scene_io::TextureSlotDocument {
            asset: Some("texture".into()),
            rotation: 0.3,
            ..Default::default()
        },
    );
    let original = AssetDocument::Material(MaterialDocument::Gltf {
        uri: "original.glb".into(),
        node_index: 7,
        overrides: Some(Box::new(material)),
    });
    document.assets.insert(source_id.clone(), original.clone());
    let mut session = EditorSession::from_document(document, std::env::temp_dir(), None).unwrap();
    let original_document = session.document.clone();
    let prepared = proposal(
        &session,
        json!([
            {"op":"make_material_unique","node":id(&first),"alias":"private"},
            {"op":"set_material","material":alias("private"),"parameters":{"type":"physical","color":[0.1,0.2,0.3,1],"roughness":0.8,"metalness":0.5}}
        ]),
    );
    let private = &prepared.created_ids["private"];
    assert_ne!(private, &source_id);
    assert_eq!(prepared.document.assets[&source_id], original);
    let mut expected = original;
    let AssetDocument::Material(MaterialDocument::Gltf {
        overrides: Some(material),
        ..
    }) = &mut expected
    else {
        panic!("source metadata");
    };
    let MaterialDocument::Physical(material) = material.as_mut() else {
        panic!("physical override");
    };
    material.data.parameters.roughness = 0.8;
    assert_eq!(prepared.document.assets[private], expected);
    assert_eq!(
        &prepared
            .document
            .nodes
            .iter()
            .find(|node| node.id == first)
            .unwrap()
            .mesh
            .as_ref()
            .unwrap()
            .material,
        private
    );
    assert_eq!(
        prepared
            .document
            .nodes
            .iter()
            .find(|node| node.id == second)
            .unwrap()
            .mesh
            .as_ref()
            .unwrap()
            .material,
        source_id
    );
    assert_eq!(session.document, original_document);
    session
        .apply_document(&prepared.label, prepared.document)
        .unwrap();
    assert!(session.undo());
    assert_eq!(session.document, original_document);
    assert!(!session.can_undo());
}

#[test]
fn deletion_removes_owned_subtree_keeps_assets_and_is_one_undo() {
    let source = session();
    let prepared = proposal(
        &source,
        json!([
            create("group","empty"),
            {"op":"create_node","alias":"child","kind":"box","name":"Child","parent":alias("group")},
            {"op":"attach_behavior","alias":"spin","type_id":"myth.rotator","version":1,"owner":{"type":"node","node":alias("child")},"node_refs":{},"asset_refs":{},"enabled":true}
        ]),
    );
    let group = prepared.created_ids["group"].clone();
    let mut session =
        EditorSession::from_document(prepared.document, std::env::temp_dir(), None).unwrap();
    let original = session.document.clone();
    let prepared = proposal(&session, json!([{"op":"delete_node","node":id(&group)}]));
    assert!(prepared.document.nodes.is_empty());
    assert!(prepared.document.roots.is_empty());
    assert!(prepared.document.behaviors.is_empty());
    assert_eq!(prepared.document.assets, original.assets);
    assert_eq!(prepared.summary[0].targets.len(), 2);
    assert_eq!(session.document, original);
    session
        .apply_document(&prepared.label, prepared.document)
        .unwrap();
    assert!(session.undo());
    assert_eq!(session.document, original);
    assert!(!session.can_undo());
}

#[test]
fn externally_referenced_node_deletion_fails_without_mutating_source() {
    let source = session();
    let prepared = proposal(
        &source,
        json!([
            create("sun","directional_light"),
            {"op":"attach_behavior","alias":"day","type_id":"myth.day-night-cycle","version":1,"owner":{"type":"scene"},"node_refs":{"sun":alias("sun")},"asset_refs":{},"enabled":true}
        ]),
    );
    let sun = prepared.created_ids["sun"].clone();
    let session =
        EditorSession::from_document(prepared.document, std::env::temp_dir(), None).unwrap();
    let original = session.document.clone();
    let request = request(
        &session,
        json!([create("candidate","box"),{"op":"delete_node","node":id(&sun)}]),
    );
    assert!(prepare_builtin(&session, request).is_err());
    assert_eq!(session.document, original);
    assert!(!session.can_undo());
}

#[test]
fn deletion_does_not_rebind_old_ids_or_aliases_to_new_nodes() {
    let session = session();
    let prepared = proposal(
        &session,
        json!([
            create("old","empty"),{"op":"delete_node","node":alias("old")},create("new","empty")
        ]),
    );
    assert_ne!(prepared.created_ids["old"], prepared.created_ids["new"]);
    assert_eq!(prepared.document.nodes.len(), 1);
    let bad = request(
        &session,
        json!([
            create("old","empty"),{"op":"delete_node","node":alias("old")},create("new","empty"),
            {"op":"rename_node","node":alias("old"),"name":"Should not reach new object"}
        ]),
    );
    assert!(prepare_builtin(&session, bad).is_err());
}

#[test]
fn first_trs_clip_keeps_final_authored_pose_separate_from_recorded_keys() {
    for existing_node in [false, true] {
        let mut source = session();
        let mut operations = Vec::new();
        let target = if existing_node {
            let mut node = myth_scene_io::NodeDocument::new("static-object");
            node.transform.translation = [1.0, 2.0, 3.0];
            source.document.nodes.push(node);
            source.document.roots.push("static-object".into());
            id("static-object")
        } else {
            operations.push(create("object", "box"));
            alias("object")
        };
        let initial = TransformDocument {
            translation: [1.0, 2.0, 3.0],
            ..Default::default()
        };
        let recorded = TransformDocument {
            translation: [4.0, 5.0, 6.0],
            ..Default::default()
        };
        let authored = TransformDocument {
            translation: [8.0, 9.0, 10.0],
            scale: [0.5; 3],
            ..Default::default()
        };
        operations.extend([
            json!({"op":"set_transform","node":target,"local":initial}),
            json!({"op":"create_trs_clip","alias":"motion","node":target,
                "name":"Object motion","channels":["translation","scale"]}),
            json!({"op":"set_transform","node":target,"local":recorded}),
            json!({"op":"record_trs_key","clip":alias("motion"),"node":target,
                "time":2,"channels":["translation","scale"]}),
            json!({"op":"set_transform","node":target,"local":authored}),
        ]);
        let original = source.document.clone();
        let prepared = proposal(&source, Value::Array(operations));
        let node = &prepared.document.nodes[0];
        assert_eq!(node.transform, authored);
        assert_eq!(
            prepared.document.animation.rest_transforms[&node.id],
            authored
        );
        let clip = &prepared.document.animation.clips[&prepared.created_ids["motion"]];
        assert_eq!(clip.tracks[0].times, [0.0, 2.0]);
        assert_eq!(
            clip.tracks[0].values,
            myth_scene_io::AnimationValues::Vector3(vec![
                initial.translation,
                recorded.translation
            ])
        );
        assert_eq!(
            clip.tracks[1].values,
            myth_scene_io::AnimationValues::Vector3(vec![initial.scale, recorded.scale])
        );
        assert_eq!(source.document, original);
        assert!(!source.can_undo());
    }
}

#[test]
fn adding_a_trs_clip_preserves_an_existing_distinct_imported_rest_pose() {
    let mut source = session();
    let mut node = myth_scene_io::NodeDocument::new("imported-joint");
    node.transform.translation = [7.0, 8.0, 9.0];
    let authored = node.transform.clone();
    let imported_rest = TransformDocument {
        translation: [-1.0, 0.0, 0.0],
        ..Default::default()
    };
    source.document.nodes.push(node);
    source.document.roots.push("imported-joint".into());
    source
        .document
        .animation
        .rest_transforms
        .insert("imported-joint".into(), imported_rest.clone());
    let original = source.document.clone();
    let prepared = proposal(
        &source,
        json!([{"op":"create_trs_clip","alias":"motion","node":id("imported-joint"),
            "name":"Additional clip","channels":["translation"]}]),
    );
    assert_eq!(prepared.document.nodes[0].transform, authored);
    assert_eq!(
        prepared.document.animation.rest_transforms["imported-joint"],
        imported_rest
    );
    assert_eq!(
        prepared.document.animation.clips[&prepared.created_ids["motion"]].tracks[0].values,
        myth_scene_io::AnimationValues::Vector3(vec![authored.translation])
    );
    assert_eq!(source.document, original);
    assert!(!source.can_undo());
}
