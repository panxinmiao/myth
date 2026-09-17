use super::*;
use myth_scene_io::{
    NodeDocument, SequenceSectionDocument, SequenceTrackDocument, TransformDocument,
};
use std::collections::BTreeMap;

mod gpu;

fn fixture() -> (EditorSession, String) {
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("actor"));
    document.roots.push("actor".into());
    document = crate::animation::authoring::create_clip_for_node(
        &document,
        "actor",
        myth_scene_io::AnimationProperty::Translation,
    )
    .unwrap();
    let action = document.animation.players["actor"]
        .actions
        .keys()
        .next()
        .unwrap()
        .clone();
    (
        EditorSession::from_document(document, ".".into(), None).unwrap(),
        action,
    )
}

fn sequence(action: &str) -> AnimationSequenceDocument {
    AnimationSequenceDocument {
        name: "Performance".into(),
        duration: 3.0,
        looping: false,
        tracks: vec![SequenceTrackDocument {
            id: "placement".into(),
            name: "Placement".into(),
            player: "actor".into(),
            sections: (0..3)
                .map(|index| SequenceSectionDocument {
                    id: format!("section-{index}"),
                    action: action.into(),
                    start: index as f32,
                    end: index as f32 + 1.0,
                    source_start: 0.0,
                    source_end: None,
                    speed: 1.0,
                    looping: false,
                    fade_in: 0.0,
                    fade_out: 0.0,
                })
                .collect(),
        }],
    }
}

fn request(value: Value) -> Request {
    serde_json::from_value(value).unwrap()
}

fn seed(session: &EditorSession) -> PreparedEdit {
    PreparedEdit {
        base_revision: session.revision(),
        label: "Arrange performance".into(),
        document: session.document.clone(),
        summary: Vec::new(),
        created_ids: BTreeMap::new(),
    }
}

fn walk_request(session: &EditorSession, actor: &str, destination: [f32; 3]) -> Request {
    request(
        json!({"base_revision":session.revision(),"operation":"walk_to",
        "sequence_id":"performance","name":"Approach the desk",
        "walk_motion_id":"ual1/in_place/walk","idle_motion_id":"ual1/in_place/idle",
        "walk_to":{"actor":actor,"destination":destination,"start":0.0,"speed":1.0,"transition":0.3,"idle_seconds":1.2}}),
    )
}

#[test]
fn sequence_discovery_pages_sequences_tracks_and_sections_without_dense_data() {
    let (session, action) = fixture();
    let mut document = session.document;
    for index in 0..4 {
        document
            .animation
            .sequences
            .insert(format!("sequence-{index}"), sequence(&action));
    }
    document.animation.active_sequence = Some("sequence-2".into());
    let page = query(&document, json!({"offset":1,"limit":2})).unwrap();
    assert_eq!(page["view"], "sequences");
    assert_eq!(page["total"], 4);
    assert_eq!(page["items"].as_array().unwrap().len(), 2);
    assert_eq!(page["next_offset"], 3);
    assert_eq!(page["active_sequence"], "sequence-2");
    let tracks = query(&document, json!({"sequence_id":"sequence-2","limit":1})).unwrap();
    assert_eq!(tracks["view"], "tracks");
    assert_eq!(tracks["items"][0]["id"], "placement");
    assert_eq!(tracks["items"][0]["player"], "actor");
    let sections = query(
        &document,
        json!({"sequence_id":"sequence-2","track_id":"placement","offset":1,"limit":1}),
    )
    .unwrap();
    assert_eq!(sections["view"], "sections");
    assert_eq!(sections["items"][0]["id"], "section-1");
    assert_eq!(sections["items"][0]["action"], action);
    assert_eq!(sections["next_offset"], 2);
    assert!(!sections.to_string().contains("source_path"));
    assert!(sections["items"][0].get("values").is_none());
    for args in [
        json!({"limit":0}),
        json!({"limit":33}),
        json!({"offset":4097}),
        json!({"track_id":"placement"}),
        json!({"sequence_id":"missing"}),
        json!({"sequence_id":"sequence-2","track_id":"missing"}),
        json!({"path":"x"}),
    ] {
        assert!(query(&document, args).is_err());
    }
}

#[test]
fn requests_validate_operation_fields_and_motion_semantics() {
    let (session, action) = fixture();
    for valid in [
        json!({"base_revision":0,"operation":"upsert","sequence_id":"performance","sequence":sequence(&action),"activate":true}),
        json!({"base_revision":0,"operation":"delete","sequence_id":"performance"}),
        json!({"base_revision":0,"operation":"activate","sequence_id":null}),
    ] {
        request(valid).validate().unwrap();
    }
    walk_request(&session, "actor", [2.0, 0.0, 0.0])
        .validate()
        .unwrap();
    for invalid in [
        json!({"base_revision":0,"operation":"upsert","sequence_id":"performance"}),
        json!({"base_revision":0,"operation":"delete"}),
        json!({"base_revision":0,"operation":"activate","activate":true}),
        json!({"base_revision":0,"operation":"delete","sequence_id":"performance","name":"irrelevant"}),
        json!({"base_revision":0,"operation":"upsert","sequence_id":"","sequence":sequence(&action)}),
    ] {
        assert!(request(invalid).validate().is_err());
    }
    let movement = json!({"actor":"actor","destination":[2.0,0.0,0.0],"start":0.0,"speed":1.0,"transition":0.3,"idle_seconds":1.0});
    for (walk, idle) in [
        ("ual1/root_motion/walk", "ual1/in_place/idle"),
        ("ual1/in_place/walk", "ual1/root_motion/idle"),
        ("ual1/in_place/jump", "ual1/in_place/idle"),
        ("ual1/in_place/walk", "ual1/in_place/walk"),
        ("ual1/in_place/walk", "ual1/in_place/run"),
        ("../../arbitrary.glb", "ual1/in_place/idle"),
    ] {
        let invalid = request(
            json!({"base_revision":0,"operation":"walk_to","walk_to":movement,
            "walk_motion_id":walk,"idle_motion_id":idle}),
        );
        assert!(invalid.validate().is_err(), "{walk} / {idle}");
    }
    request(
        json!({"base_revision":0,"operation":"walk_to","walk_to":movement,
        "walk_motion_id":"ual1/in_place/walk","idle_motion_id":"ual1/in_place/idle_talking"}),
    )
    .validate()
    .unwrap();
    let mut too_many = sequence(&action);
    too_many.tracks[0].sections = (0..65)
        .map(|_| too_many.tracks[0].sections[0].clone())
        .collect();
    assert!(request(json!({"base_revision":0,"operation":"upsert","sequence_id":"performance","sequence":too_many})).validate().is_err());
}

#[test]
fn model_schemas_have_object_roots_bounded_arrays_and_explicit_operations() {
    let schema = prepare_schema();
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(
        schema["properties"]["sequence"]["properties"]["tracks"]["maxItems"],
        32
    );
    assert_eq!(
        schema["properties"]["sequence"]["properties"]["tracks"]["items"]["properties"]["sections"]
            ["maxItems"],
        64
    );
    assert!(
        schema["properties"]["operation"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("walk_to"))
    );
    assert_eq!(query_schema()["type"], "object");
    assert!(
        query_schema()["required"]
            .as_array()
            .unwrap()
            .contains(&json!("base_revision"))
    );
}

#[tokio::test]
async fn generic_sequence_candidate_is_atomic_and_applies_as_one_undo() {
    let (mut authoring, action) = fixture();
    let original = authoring.document.clone();
    let revision = authoring.revision();
    let upsert = request(
        json!({"base_revision":revision,"operation":"upsert","sequence_id":"performance",
        "sequence":sequence(&action),"activate":true}),
    );
    let (candidate, _) = Box::pin(prepare_candidate(
        authoring.clone(),
        authoring.clone(),
        upsert,
        seed(&authoring),
    ))
    .await
    .unwrap();
    assert_eq!(authoring.document, original);
    assert_eq!(authoring.revision(), revision);
    assert_eq!(candidate.created_ids["sequence"], "performance");
    assert_eq!(
        candidate.document.animation.active_sequence.as_deref(),
        Some("performance")
    );
    let mut bad = sequence(&action);
    bad.tracks[0].sections[0].action = "absent".into();
    let invalid = request(
        json!({"base_revision":revision,"operation":"upsert","sequence_id":"performance","sequence":bad}),
    );
    assert!(
        Box::pin(prepare_candidate(
            authoring.clone(),
            authoring.clone(),
            invalid,
            seed(&authoring)
        ))
        .await
        .is_err()
    );
    assert_eq!(authoring.document, original);
    authoring
        .apply_document(&candidate.label, candidate.document.clone())
        .unwrap();
    assert!(authoring.undo());
    assert_eq!(authoring.document, original);
    assert!(!authoring.can_undo());
    let source = EditorSession::from_document(candidate.document, ".".into(), None).unwrap();
    let deactivate = request(
        json!({"base_revision":source.revision(),"operation":"activate","sequence_id":null}),
    );
    let (disabled, _) = Box::pin(prepare_candidate(
        source.clone(),
        source.clone(),
        deactivate,
        seed(&source),
    ))
    .await
    .unwrap();
    assert!(disabled.document.animation.active_sequence.is_none());
    assert_eq!(disabled.document.animation.sequences.len(), 1);
    assert!(!disabled.created_ids.contains_key("sequence"));
}

fn pose(loaded: &LoadedScene, id: &str) -> TransformDocument {
    TransformDocument::from_runtime(
        &loaded
            .scene
            .node(loaded.node(id).unwrap())
            .unwrap()
            .transform,
    )
    .unwrap()
}

fn compare_joint_pose(a: &LoadedScene, b: &LoadedScene, id: &str) {
    let a = pose(a, id);
    let b = pose(b, id);
    assert!(
        glam::Vec3::from_array(a.translation)
            .abs_diff_eq(glam::Vec3::from_array(b.translation), 0.0001),
        "{id}: {a:?} != {b:?}"
    );
    assert!(
        glam::Quat::from_array(a.rotation)
            .dot(glam::Quat::from_array(b.rotation))
            .abs()
            > 0.99998,
        "rotation {id}"
    );
}

#[tokio::test]
#[ignore = "requires the separately installed licensed character content pack"]
async fn installed_sequence_agent_candidates_walk_two_characters_stop_in_idle_and_apply_once() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/sequence-agent-proposal")
        .join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&directory).unwrap();
    let initial =
        EditorSession::from_document(SceneDocument::new(), directory.clone(), None).unwrap();
    let (first_actor, _, alice) = Box::pin(usage::add_character(
        initial,
        "mannequin_f",
        Some("ual1/in_place/walk"),
    ))
    .await
    .unwrap();
    let (mut baseline, _, bob) = Box::pin(usage::add_character(
        first_actor,
        "mannequin_f",
        Some("ual1/in_place/walk"),
    ))
    .await
    .unwrap();
    baseline
        .document
        .nodes
        .iter_mut()
        .find(|node| node.id == bob.root_id)
        .unwrap()
        .transform
        .translation = [0.0, 0.0, 3.0];
    let mut authoring =
        EditorSession::from_document(baseline.document, directory.clone(), None).unwrap();
    let original = authoring.document.clone();
    let first_request = walk_request(&authoring, &alice.root_id, [3.0, 0.0, 0.0]);
    let (first, _) = Box::pin(prepare_candidate(
        authoring.clone(),
        authoring.clone(),
        first_request,
        seed(&authoring),
    ))
    .await
    .unwrap();
    let first_player = first.document.animation.players[&alice.root_id].clone();
    let first_tracks = first.document.animation.sequences["performance"]
        .tracks
        .clone();
    assert_eq!(
        query(&first.document, json!({"sequence_id":"performance"})).unwrap()["total"],
        2
    );
    let mut source = authoring.clone();
    source.document = first.document.clone();
    let mut continuation = seed(&authoring);
    continuation.summary = first.summary.clone();
    let second_request = walk_request(&authoring, &bob.root_id, [-2.0, 0.0, 3.0]);
    let (second, _) = Box::pin(prepare_candidate(
        source.clone(),
        authoring.clone(),
        second_request,
        continuation,
    ))
    .await
    .unwrap();
    assert_eq!(
        second.document.animation.players[&alice.root_id],
        first_player
    );
    assert_eq!(
        &second.document.animation.sequences["performance"].tracks[..2],
        &first_tracks
    );
    assert_eq!(
        second.document.animation.sequences["performance"]
            .tracks
            .len(),
        4
    );
    assert_eq!(second.summary.len(), 2);
    let duplicate = walk_request(&authoring, &alice.root_id, [5.0, 0.0, 0.0]);
    assert!(
        Box::pin(prepare_candidate(
            source,
            authoring.clone(),
            duplicate,
            seed(&authoring)
        ))
        .await
        .is_err()
    );
    assert_eq!(authoring.document, original);
    assert_eq!(
        std::fs::read_dir(&directory).unwrap().count(),
        0,
        "candidate preparation must not write files"
    );
    let mut runtime_document = second.document.clone();
    let sequence = runtime_document.animation.sequences["performance"].clone();
    let motion_track = sequence
        .tracks
        .iter()
        .find(|track| track.player == alice.root_id && track.name == "Motion")
        .unwrap();
    let walk_section = &motion_track.sections[0];
    let idle_section = &motion_track.sections[1];
    let check_time = walk_section.end + 0.35;
    let actor_player = runtime_document
        .animation
        .players
        .get_mut(&alice.root_id)
        .unwrap();
    actor_player
        .actions
        .get_mut(&walk_section.action)
        .unwrap()
        .enabled = true;
    actor_player
        .actions
        .get_mut(&idle_section.action)
        .unwrap()
        .enabled = true;
    let idle_action = actor_player.actions[&idle_section.action].clone();
    let joints: std::collections::BTreeSet<_> = idle_action.targets.iter().cloned().collect();
    let mut played = Box::pin(workflow::instantiate_preview(&runtime_document, &directory))
        .await
        .unwrap();
    let mut elapsed = 0.0;
    while elapsed < check_time {
        let dt = (check_time - elapsed).min(1.0 / 60.0);
        played.scene.update(&myth::resources::Input::default(), dt);
        elapsed += dt;
    }
    let mut scrubbed = Box::pin(workflow::instantiate_preview(&runtime_document, &directory))
        .await
        .unwrap();
    scrubbed.scene.seek_sequence(sequence.duration).unwrap();
    scrubbed.scene.seek_sequence(0.25).unwrap();
    scrubbed.scene.seek_sequence(check_time).unwrap();
    for joint in &joints {
        compare_joint_pose(&played, &scrubbed, joint);
    }
    let mut isolated_idle = runtime_document.clone();
    isolated_idle.animation.active_sequence = None;
    for player in isolated_idle.animation.players.values_mut() {
        for action in player.actions.values_mut() {
            action.enabled = false;
        }
    }
    let idle_duration = isolated_idle.animation.clips[&idle_action.clip].duration;
    let action = isolated_idle
        .animation
        .players
        .get_mut(&alice.root_id)
        .unwrap()
        .actions
        .get_mut(&idle_section.action)
        .unwrap();
    action.enabled = true;
    action.start_time = (check_time - idle_section.start).rem_euclid(idle_duration);
    let idle_pose = Box::pin(workflow::instantiate_preview(&isolated_idle, &directory))
        .await
        .unwrap();
    for joint in &joints {
        compare_joint_pose(&played, &idle_pose, joint);
    }
    assert!(
        glam::Vec3::from_array(pose(&played, &alice.root_id).translation)
            .abs_diff_eq(glam::Vec3::new(3.0, 0.0, 0.0), 0.0002)
    );
    played.scene.seek_sequence(sequence.duration).unwrap();
    let final_pose = pose(&played, &alice.root_id);
    for _ in 0..120 {
        played
            .scene
            .update(&myth::resources::Input::default(), 1.0 / 60.0);
    }
    assert_eq!(pose(&played, &alice.root_id), final_pose);
    assert!(
        glam::Vec3::from_array(pose(&played, &bob.root_id).translation)
            .abs_diff_eq(glam::Vec3::new(-2.0, 0.0, 3.0), 0.0002)
    );
    authoring
        .apply_document(&second.label, second.document.clone())
        .unwrap();
    assert!(authoring.undo());
    assert_eq!(authoring.document, original);
    assert!(!authoring.can_undo());
    let path = directory.join("performance.myth-scene.json");
    second.document.save_to_file(&path).unwrap();
    let restored = SceneDocument::read_from_file(&path).unwrap();
    assert_eq!(restored, second.document);
    let stored: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for clip in stored["animation"]["clips"].as_object().unwrap().values() {
        assert!(clip["samples"]["uri"].as_str().is_some());
    }
}
