use myth_scene_io::{
    AssetDocument, BehaviorAssetField, BehaviorAssetKind, BehaviorAssetReference, BehaviorCatalog,
    BehaviorFieldDescriptor, BehaviorFieldKind, BehaviorNodeField, BehaviorOwner,
    BehaviorOwnerPolicy, BehaviorPhase, BehaviorTypeDescriptor, GeometryDocument, MaterialDocument,
    MeshDocument, NodeDocument, SceneDocument,
};
use serde_json::{Value, json};

use super::*;
use crate::scene::{node_policy, session::EditorSession};

fn id(value: &str) -> Value {
    json!({"type":"id","id":value})
}

fn fixture() -> (EditorSession, BehaviorCatalog) {
    let mut descriptor = BehaviorTypeDescriptor::opaque("project.motion", 7);
    descriptor.owner = BehaviorOwnerPolicy::Node;
    descriptor.defaults = json!({"speed":1.0,"tag":"retain"});
    descriptor.default_state = Some(json!({"elapsed":2.5,"private":[1,2,3]}));
    descriptor.fields = vec![BehaviorFieldDescriptor {
        name: "speed".into(),
        label: "Speed".into(),
        description: String::new(),
        kind: BehaviorFieldKind::Float {
            min: Some(-10.0),
            max: Some(10.0),
            step: 0.1,
        },
    }];
    descriptor.node_refs = vec![
        BehaviorNodeField {
            name: "target".into(),
            label: "Target".into(),
            required: true,
        },
        BehaviorNodeField {
            name: "focus".into(),
            label: "Focus".into(),
            required: false,
        },
    ];
    descriptor.asset_refs = vec![BehaviorAssetField {
        name: "surface".into(),
        label: "Surface".into(),
        required: true,
        kind: BehaviorAssetKind::Material,
    }];
    let mut document = SceneDocument::new();
    for name in ["actor", "target", "spare"] {
        document.nodes.push(NodeDocument::new(name));
        document.roots.push(name.into());
    }
    for (instance, owner, target, surface) in [
        ("first", "actor", "target", "surface"),
        ("second", "spare", "spare", "other-surface"),
    ] {
        document.assets.insert(
            surface.into(),
            AssetDocument::Material(MaterialDocument::physical([0.5; 4], 0.5, 0.0)),
        );
        let mut behavior = descriptor
            .create_document(BehaviorOwner::Node(owner.into()))
            .unwrap();
        behavior.id = instance.into();
        behavior.node_refs.insert("target".into(), target.into());
        behavior.node_refs.insert("focus".into(), owner.into());
        behavior.asset_refs.insert(
            "surface".into(),
            BehaviorAssetReference {
                asset: surface.into(),
                kind: BehaviorAssetKind::Material,
            },
        );
        document.behaviors.push(behavior);
    }
    let mut catalog = BehaviorCatalog::default();
    catalog.types.push(descriptor);
    catalog.validate().unwrap();
    (
        EditorSession::from_document(document, std::env::temp_dir(), None).unwrap(),
        catalog,
    )
}

#[allow(clippy::needless_pass_by_value)] // Test helpers intentionally accept temporary JSON values.
fn edit(source: &EditorSession, operations: Value) -> EditRequest {
    serde_json::from_value(json!({"base_revision":source.revision(),"label":"Behavior changes","operations":operations})).unwrap()
}

#[allow(clippy::needless_pass_by_value)] // Keep test cases readable with inline IDs and aliases.
fn update(behavior: Value) -> Value {
    json!({"op":"update_behavior","behavior":behavior,
        "owner":{"type":"node","node":id("spare")},
        "params":{"speed":3.0,"tag":"retain"},"node_refs":{"target":id("target")},
        "asset_refs":{"surface":id("surface")},"enabled":true,"phase":"after_animation"})
}

#[test]
fn behavior_query_exposes_exact_authored_data_and_rejects_oversized_payloads() {
    let (source, catalog) = fixture();
    let original = source.document.clone();
    let response = inspect_behavior(&source.document, &catalog, "first").unwrap();
    assert_eq!(
        response["behavior"],
        serde_json::to_value(&original.behaviors[0]).unwrap()
    );
    assert_eq!(response["document_index"], 0);
    assert_eq!(response["schema_available"], true);
    assert!(response["edit_blocked_reason"].is_null());
    assert_eq!(response["pose_source"], "authored_document");
    assert!(
        response["runtime_note"]
            .as_str()
            .unwrap()
            .contains("Play project")
    );
    assert_eq!(source.document, original);
    assert!(inspect_behavior(&source.document, &catalog, "missing").is_err());
    assert!(inspect_behavior(&source.document, &catalog, &"x".repeat(1025)).is_err());
    let mut large = original.clone();
    large.behaviors[0].state = Some(json!({"opaque":"x".repeat(MAX_BEHAVIOR_BYTES)}));
    assert!(
        inspect_behavior(&large, &catalog, "first")
            .unwrap_err()
            .to_string()
            .contains("64 KiB")
    );
    assert_eq!(
        large.behaviors[0].state.as_ref().unwrap()["opaque"]
            .as_str()
            .unwrap()
            .len(),
        MAX_BEHAVIOR_BYTES
    );
}

#[test]
fn behavior_batch_updates_copies_orders_and_removes_as_one_undo_without_changing_state() {
    let (mut source, catalog) = fixture();
    let original = source.document.clone();
    let revision = source.revision();
    let copy_only = prepare(
        &source,
        edit(
            &source,
            json!([
                {"op":"duplicate_behavior","behavior":id("first"),"alias":"copy"}
            ]),
        ),
        &catalog,
    )
    .unwrap();
    let copy = &copy_only.document.behaviors[1];
    assert!(!copy.enabled);
    assert_ne!(copy.id, "first");
    assert_eq!(copy.state, original.behaviors[0].state);
    assert_eq!(copy.params, original.behaviors[0].params);

    let prepared = prepare(&source, edit(&source, json!([
        {"op":"duplicate_behavior","behavior":id("first"),"alias":"copy"},
        update(json!({"type":"alias","alias":"copy"})),
        {"op":"reorder_behavior","behavior":{"type":"alias","alias":"copy"},"direction":"later"},
        {"op":"remove_behavior","behavior":id("first")}
    ])), &catalog).unwrap();
    let copy_id = &prepared.created_ids["copy"];
    assert_eq!(prepared.document.behaviors[0], original.behaviors[1]);
    let copy = &prepared.document.behaviors[1];
    assert_eq!(&copy.id, copy_id);
    assert_eq!(copy.type_id, original.behaviors[0].type_id);
    assert_eq!(copy.version, original.behaviors[0].version);
    assert_eq!(copy.state, original.behaviors[0].state);
    assert_eq!(copy.owner, BehaviorOwner::Node("spare".into()));
    assert_eq!(copy.phase, BehaviorPhase::AfterAnimation);
    assert!(copy.enabled);
    assert_eq!(copy.params, json!({"speed":3.0,"tag":"retain"}));
    assert_eq!(copy.node_refs.len(), 1);
    assert_eq!(copy.node_refs["target"], "target");
    assert_eq!(source.document, original);
    assert_eq!(source.revision(), revision);
    assert!(!source.can_undo());
    let candidate = prepared.document.clone();
    assert!(
        source
            .apply_document(&prepared.label, prepared.document)
            .unwrap()
    );
    assert!(source.undo());
    assert_eq!(source.document, original);
    assert!(!source.can_undo());
    assert!(source.redo());
    assert_eq!(source.document, candidate);
    let saved = SceneDocument::from_json(&source.document.to_json().unwrap()).unwrap();
    assert_eq!(saved.behaviors, candidate.behaviors);
}

#[test]
fn invalid_behavior_updates_reject_the_whole_batch_and_keep_identity_and_history() {
    let (mut source, catalog) = fixture();
    source.document.assets.insert(
        "wrong-kind".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    let original = source.document.clone();
    let mut invalid = vec![update(id("missing"))];
    for (field, value) in [
        ("params", json!({"speed":99})),
        ("node_refs", json!({})),
        ("node_refs", json!({"target":id("missing")})),
        (
            "node_refs",
            json!({"target":id("target"),"undeclared":id("spare")}),
        ),
        ("asset_refs", json!({"surface":id("missing")})),
        ("asset_refs", json!({"surface":id("wrong-kind")})),
        (
            "asset_refs",
            json!({"surface":id("surface"),"undeclared":id("surface")}),
        ),
        ("owner", json!({"type":"scene"})),
        (
            "params",
            json!({"speed":1,"tag":"x".repeat(MAX_BEHAVIOR_BYTES)}),
        ),
    ] {
        let mut operation = update(id("first"));
        operation[field] = value;
        invalid.push(operation);
    }
    invalid.push(json!({"op":"reorder_behavior","behavior":id("first"),"direction":"earlier"}));
    for operation in invalid {
        let request = edit(
            &source,
            json!([
                {"op":"remove_behavior","behavior":id("second")}, operation
            ]),
        );
        assert!(prepare(&source, request, &catalog).is_err());
        assert_eq!(source.document, original);
        assert!(!source.can_undo());
    }
    for field in ["state", "type_id", "version", "id"] {
        let mut operation = update(id("first"));
        operation[field] = json!("cannot replace identity or initial state");
        assert!(serde_json::from_value::<EditOperation>(operation).is_err());
    }
    let mut stale = edit(
        &source,
        json!([{ "op":"remove_behavior","behavior":id("first") }]),
    );
    stale.base_revision += 1;
    assert!(prepare(&source, stale, &catalog).is_err());
}

#[test]
fn unavailable_types_preserve_opaque_data_and_allow_management_but_not_configuration_edits() {
    let (source, _) = fixture();
    let catalog = BehaviorCatalog::default();
    let response = inspect_behavior(&source.document, &catalog, "first").unwrap();
    assert_eq!(response["schema_available"], false);
    assert!(
        prepare(
            &source,
            edit(&source, json!([update(id("first"))])),
            &catalog
        )
        .is_err()
    );
    let prepared = prepare(&source, edit(&source, json!([
        {"op":"duplicate_behavior","behavior":id("first"),"alias":"copy"},
        {"op":"reorder_behavior","behavior":{"type":"alias","alias":"copy"},"direction":"earlier"},
        {"op":"remove_behavior","behavior":id("first")}
    ])), &catalog).unwrap();
    let copy = &prepared.document.behaviors[0];
    assert_eq!(copy.id, prepared.created_ids["copy"]);
    assert_eq!(copy.params, source.document.behaviors[0].params);
    assert_eq!(copy.state, source.document.behaviors[0].state);
    assert_eq!(copy.node_refs, source.document.behaviors[0].node_refs);
    assert!(!copy.enabled);
}

#[test]
fn behavior_operations_obey_owner_reference_asset_and_reorder_neighbor_locks() {
    for locked in ["actor", "target", "asset-user", "parent", "child"] {
        let (mut source, catalog) = fixture();
        if locked == "asset-user" {
            source.document.assets.insert(
                "geometry".into(),
                AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
            );
            let mut mesh = NodeDocument::new(locked);
            mesh.mesh = Some(MeshDocument::new("geometry", "surface"));
            source.document.nodes.push(mesh);
            source.document.roots.push(locked.into());
        }
        if locked == "parent" {
            let mut parent = NodeDocument::new(locked);
            parent.children.push("actor".into());
            source.document.nodes.push(parent);
            source.document.roots.retain(|root| root != "actor");
            source.document.roots.push(locked.into());
        }
        if locked == "child" {
            source.document.nodes.push(NodeDocument::new(locked));
            source
                .document
                .nodes
                .iter_mut()
                .find(|node| node.id == "actor")
                .unwrap()
                .children
                .push(locked.into());
        }
        node_policy::set_locked(&mut source.document, locked, true).unwrap();
        let original = source.document.clone();
        assert!(
            inspect_behavior(&original, &catalog, "first").unwrap()["edit_blocked_reason"]
                .is_string()
        );
        for operation in [
            update(id("first")),
            json!({"op":"duplicate_behavior","behavior":id("first"),"alias":"copy"}),
            json!({"op":"remove_behavior","behavior":id("first")}),
            json!({"op":"reorder_behavior","behavior":id("first"),"direction":"later"}),
            json!({"op":"reorder_behavior","behavior":id("second"),"direction":"earlier"}),
        ] {
            assert!(
                prepare(&source, edit(&source, json!([operation])), &catalog).is_err(),
                "lock {locked}"
            );
            assert_eq!(source.document, original);
            assert!(!source.can_undo());
        }
    }
    let (mut source, catalog) = fixture();
    node_policy::set_locked(&mut source.document, "spare", true).unwrap();
    // Rebinding an initially unlocked behavior to a locked owner also fails.
    assert!(
        prepare(
            &source,
            edit(&source, json!([update(id("first"))])),
            &catalog
        )
        .is_err()
    );
}

#[test]
fn builtin_configuration_update_preserves_exact_authored_initial_state() {
    let catalog = crate::scene::workflow::builtin_behavior_catalog();
    let descriptor = catalog
        .types
        .iter()
        .find(|item| item.type_id == "myth.day-night-cycle")
        .unwrap();
    let mut behavior = descriptor.create_document(BehaviorOwner::Scene).unwrap();
    behavior.id = "clock".into();
    // The form editor normalizes these through f32; configuration tools must
    // preserve the authored initial state rather than incidentally rewriting it.
    behavior.state = Some(json!({"time_of_day":12.123456789,"day_count":7.987654321}));
    let initial_state = behavior.state.clone();
    let params = behavior.params.clone();
    let mut document = SceneDocument::new();
    document.behaviors.push(behavior);
    let source = EditorSession::from_document(document, std::env::temp_dir(), None).unwrap();
    let prepared = prepare(&source, edit(&source, json!([{
        "op":"update_behavior", "behavior":id("clock"), "owner":{"type":"scene"},
        "params":params, "node_refs":{}, "asset_refs":{}, "enabled":false, "phase":"after_animation"
    }])), &catalog).unwrap();
    assert_eq!(prepared.document.behaviors[0].state, initial_state);
    assert!(!prepared.document.behaviors[0].enabled);
    assert_eq!(
        prepared.document.behaviors[0].phase,
        BehaviorPhase::AfterAnimation
    );
    assert_eq!(source.document.behaviors[0].state, initial_state);
}

#[test]
fn locked_skin_protects_external_joint_behaviors_and_reorder_neighbors() {
    let (mut source, catalog) = fixture();
    source.document.assets.insert(
        "geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    let mut mesh = NodeDocument::new("skinned-mesh");
    mesh.mesh = Some(MeshDocument::new("geometry", "other-surface"));
    source.document.nodes.push(mesh);
    source.document.roots.push("skinned-mesh".into());
    source.document.animation.skeletons.insert(
        "skeleton".into(),
        myth_scene_io::SkeletonDocument {
            name: "Independent skeleton".into(),
            bones: vec!["actor".into()],
            inverse_bind_matrices: vec![glam::Mat4::IDENTITY.to_cols_array()],
            root_bone_index: 0,
        },
    );
    source.document.animation.skins.insert(
        "skinned-mesh".into(),
        myth_scene_io::SkinDocument {
            skeleton: "skeleton".into(),
            bind_mode: myth_scene_io::SkinBindMode::Attached,
            bind_matrix_inv: glam::Mat4::IDENTITY.to_cols_array(),
        },
    );
    // Keep the other behavior independent of the locked mesh's material so
    // only the joint dependency explains why moving its neighbor is rejected.
    source.document.behaviors[1].asset_refs.clear();
    let mut catalog = catalog;
    catalog.types[0].asset_refs[0].required = false;
    node_policy::set_locked(&mut source.document, "skinned-mesh", true).unwrap();
    source.document.validate().unwrap();
    let inspected = inspect_behavior(&source.document, &catalog, "first").unwrap();
    assert!(
        inspected["edit_blocked_reason"]
            .as_str()
            .unwrap()
            .contains("joint 'actor'")
    );
    assert!(
        inspect_behavior(&source.document, &catalog, "second").unwrap()["edit_blocked_reason"]
            .is_null()
    );
    for operation in [
        json!({"op":"remove_behavior","behavior":id("first")}),
        json!({"op":"reorder_behavior","behavior":id("second"),"direction":"earlier"}),
    ] {
        assert!(prepare(&source, edit(&source, json!([operation])), &catalog).is_err());
    }
    assert!(!source.can_undo());
}

#[test]
fn behavior_schema_matches_new_operations_and_node_only_scopes_cannot_edit_behaviors() {
    let (source, catalog) = fixture();
    let schema = edit_request_schema();
    let text = serde_json::to_string(&schema).unwrap();
    for name in [
        "update_behavior",
        "duplicate_behavior",
        "remove_behavior",
        "reorder_behavior",
    ] {
        assert!(text.contains(name));
    }
    let mut scoped = edit(&source, json!([update(id("first"))]));
    scoped.scope = Some(EditScope {
        node_ids: vec!["actor".into(), "spare".into()],
        clip_ids: vec![],
    });
    assert!(prepare(&source, scoped, &catalog).is_err());
}
