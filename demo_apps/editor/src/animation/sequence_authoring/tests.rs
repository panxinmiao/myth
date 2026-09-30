use super::*;
use myth::resources::Input;
use myth_scene_io::{AnimationPlayerDocument, NodeDocument, TransformDocument};

fn actor(document: &mut SceneDocument, id: &str, position: [f32; 3]) {
    let joint = format!("{id}/joint");
    let mut root = NodeDocument::new(id);
    root.transform.translation = position;
    root.children.push(joint.clone());
    document.nodes.extend([root, NodeDocument::new(&joint)]);
    document.roots.push(id.into());
    document
        .animation
        .rest_transforms
        .insert(joint.clone(), TransformDocument::default());
    let mut player = AnimationPlayerDocument::default();
    for (name, values) in [
        (
            "Walk",
            vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        ),
        ("Idle", vec![[0.0, 0.25, 0.0]; 3]),
    ] {
        let clip = format!("{id}/{name}");
        document.animation.clips.insert(
            clip.clone(),
            AnimationClipDocument {
                name: name.into(),
                duration: 1.0,
                events: Vec::new(),
                tracks: vec![AnimationTrackDocument {
                    property: AnimationProperty::Translation,
                    source_path: vec![joint.clone()],
                    interpolation: AnimationInterpolation::Linear,
                    times: vec![0.0, 0.5, 1.0],
                    values: AnimationValues::Vector3(values),
                }],
            },
        );
        let mut action = AnimationActionDocument::new(clip, vec![joint.clone()]);
        action.enabled = name == "Walk";
        player.actions.insert(name.into(), action);
    }
    document.animation.players.insert(id.into(), player);
}

fn fixture() -> SceneDocument {
    let mut document = SceneDocument::new();
    actor(&mut document, "alice", [1.0, 0.0, -2.0]);
    actor(&mut document, "bob", [-4.0, 0.0, 6.0]);
    document.validate().unwrap();
    document
}

fn request(actor: &str) -> WalkTo {
    WalkTo {
        actor: actor.into(),
        destination: [5.0, 0.0, -2.0],
        start: 0.5,
        speed: 2.0,
        transition: 0.4,
        idle_seconds: 1.5,
    }
}

fn arrange(
    document: &SceneDocument,
    id: &str,
    movement: &WalkTo,
) -> Result<(SceneDocument, WalkToReport), String> {
    walk_to(
        document,
        id,
        "Approach the desk",
        movement,
        &ActionSelection {
            player: movement.actor.clone(),
            action: "Walk".into(),
        },
        &ActionSelection {
            player: movement.actor.clone(),
            action: "Idle".into(),
        },
        Some(1.3),
    )
}

fn local(loaded: &myth_scene_io::LoadedScene, id: &str) -> TransformDocument {
    TransformDocument::from_runtime(
        &loaded
            .scene
            .node(loaded.node(id).unwrap())
            .unwrap()
            .transform,
    )
    .unwrap()
}

fn near_pose(a: &TransformDocument, b: &TransformDocument) {
    assert!(
        Vec3::from_array(a.translation).abs_diff_eq(Vec3::from_array(b.translation), 0.0002),
        "{a:?} != {b:?}"
    );
    assert!(Vec3::from_array(a.scale).abs_diff_eq(Vec3::from_array(b.scale), 0.00001));
    assert!(
        Quat::from_array(a.rotation)
            .dot(Quat::from_array(b.rotation))
            .abs()
            > 0.99999
    );
}

#[expect(
    clippy::float_cmp,
    reason = "Authored endpoints, zero tangents and copied timing must remain exact."
)]
#[test]
fn walk_to_creates_editable_tracks_and_complete_arrival_transition() {
    let source = fixture();
    let before = source.clone();
    let (candidate, report) = arrange(&source, "performance", &request("alice")).unwrap();
    assert_eq!(source, before);
    assert_eq!(
        candidate.nodes, source.nodes,
        "authoring must not move the actor to its sampled destination"
    );
    assert_eq!(
        candidate.animation.active_sequence.as_deref(),
        Some("performance")
    );
    let sequence = &candidate.animation.sequences["performance"];
    assert_eq!(sequence.tracks.len(), 2);
    assert!(!sequence.looping);
    let placement = &sequence.tracks[0].sections[0];
    assert_eq!(
        placement.start, 0.0,
        "placement explicitly holds the authored pose before departure"
    );
    assert_eq!(placement.end, report.arrival_seconds);
    let action = &candidate.animation.players["alice"].actions[&report.placement_action];
    assert!(!action.enabled);
    assert_eq!(action.targets, vec!["alice", "alice"]);
    let curve = &candidate.animation.clips[&action.clip].tracks[0];
    assert_eq!(curve.interpolation, AnimationInterpolation::CubicSpline);
    assert!(curve.times.windows(2).all(|pair| pair[0] < pair[1]));
    let AnimationValues::Vector3(values) = &curve.values else {
        panic!("placement curve")
    };
    assert_eq!(values[values.len() - 2], [5.0, 0.0, -2.0]);
    assert_eq!(
        values[values.len() - 3],
        [0.0; 3],
        "arrival velocity must be zero"
    );
    let motion = &sequence.tracks[1].sections;
    assert_eq!(motion.len(), 2);
    assert_eq!(motion[0].action, "Walk");
    assert_eq!(motion[0].start, 0.5);
    assert_eq!(motion[1].action, "Idle");
    assert!((motion[0].fade_out - motion[1].fade_in).abs() < 0.00001);
    assert!((motion[0].end - motion[1].start - motion[0].fade_out).abs() < 0.00001);
    assert_eq!(
        candidate.animation.players["bob"],
        source.animation.players["bob"]
    );
    assert_eq!(
        candidate.animation.clips.len(),
        source.animation.clips.len() + 1
    );
    assert_eq!(
        candidate.animation.clips["alice/Walk"],
        source.animation.clips["alice/Walk"]
    );
}

#[test]
fn failed_movement_edits_never_mutate_the_document() {
    let source = fixture();
    let original = source.clone();
    let mut cases = Vec::new();
    let mut bad = request("alice");
    bad.speed = 0.0;
    cases.push(bad);
    let mut bad = request("alice");
    bad.destination[1] = 1.0;
    cases.push(bad);
    let mut bad = request("alice");
    bad.destination = [1.0, 0.0, -2.0];
    cases.push(bad);
    let mut bad = request("alice");
    bad.start = 3600.0;
    cases.push(bad);
    let mut bad = request("alice");
    bad.transition = f32::NAN;
    cases.push(bad);
    cases.push(request("alice/joint"));
    for movement in cases {
        assert!(arrange(&source, "performance", &movement).is_err());
        assert_eq!(source, original);
    }
    let mut absent = source.clone();
    absent
        .animation
        .players
        .get_mut("alice")
        .unwrap()
        .actions
        .remove("Idle");
    let before = absent.clone();
    assert!(arrange(&absent, "performance", &request("alice")).is_err());
    assert_eq!(absent, before);
    let (first, _) = arrange(&source, "performance", &request("alice")).unwrap();
    let before = first.clone();
    assert!(arrange(&first, "performance", &request("alice")).is_err());
    assert_eq!(first, before);
}

#[test]
fn short_distance_has_strict_keys_and_finite_timing() {
    let source = fixture();
    let mut movement = request("alice");
    movement.destination = [1.05, 0.0, -2.0];
    movement.speed = 10.0;
    movement.transition = 2.0;
    // Avoid the representational edge of an exactly 0.05 f32 subtraction.
    movement.destination[0] += 0.00001;
    let (candidate, report) = arrange(&source, "short", &movement).unwrap();
    assert!(report.arrival_seconds > movement.start);
    assert!(report.transition_start_seconds > movement.start);
    candidate.validate().unwrap();
}

#[test]
fn hierarchy_guards_reject_tilt_nonuniform_and_animated_parents() {
    let mut tilted = fixture();
    tilted
        .nodes
        .iter_mut()
        .find(|node| node.id == "alice")
        .unwrap()
        .transform
        .rotation = Quat::from_rotation_x(0.2).to_array();
    assert!(
        arrange(&tilted, "performance", &request("alice")).is_err(),
        "walk-to must not silently straighten a tilted actor"
    );
    let mut scaled = fixture();
    scaled
        .nodes
        .iter_mut()
        .find(|node| node.id == "alice")
        .unwrap()
        .transform
        .scale = [1.0, 2.0, 1.0];
    assert!(arrange(&scaled, "performance", &request("alice")).is_err());
    let mut parented = fixture();
    let mut parent = NodeDocument::new("parent");
    parent.children.push("alice".into());
    parented.roots.retain(|id| id != "alice");
    parented.roots.push("parent".into());
    parented.nodes.push(parent);
    parented = crate::animation::authoring::create_clip_for_node(
        &parented,
        "parent",
        AnimationProperty::Translation,
    )
    .unwrap();
    assert!(arrange(&parented, "performance", &request("alice")).is_err());
}

#[test]
fn append_second_actor_keeps_first_performance_and_sequence_edits_are_undoable() {
    let source = fixture();
    let (first, _) = arrange(&source, "performance", &request("alice")).unwrap();
    let mut movement = request("bob");
    movement.destination = [-4.0, 0.0, 9.0];
    movement.start = 1.0;
    let (second, _) = arrange(&first, "performance", &movement).unwrap();
    assert_eq!(
        &second.animation.sequences["performance"].tracks[..2],
        &first.animation.sequences["performance"].tracks
    );
    assert_eq!(
        second.animation.players["alice"],
        first.animation.players["alice"]
    );
    assert_eq!(second.animation.sequences["performance"].tracks.len(), 4);
    let mut session =
        crate::scene::session::EditorSession::from_document(source.clone(), ".".into(), None)
            .unwrap();
    session
        .apply_document("Arrange both actors", second.clone())
        .unwrap();
    assert!(session.undo());
    assert_eq!(session.document, source);
    assert!(!session.can_undo());
    let disabled = activate(&second, None).unwrap();
    assert!(disabled.animation.active_sequence.is_none());
    assert_eq!(disabled.animation.sequences, second.animation.sequences);
    assert!(activate(&second, Some("missing")).is_err());
    let removed = remove(&second, "performance").unwrap();
    assert!(removed.animation.active_sequence.is_none());
    assert!(removed.animation.sequences.is_empty());
    assert_eq!(removed.animation.clips, second.animation.clips);
    assert!(remove(&second, "missing").is_err());
}

#[tokio::test]
async fn actual_scene_updates_match_nonsequential_seek_and_hold_idle_at_destination() {
    let (candidate, report) = arrange(&fixture(), "performance", &request("alice")).unwrap();
    let mut live = Box::pin(crate::scene::workflow::instantiate_preview(
        &candidate,
        std::path::Path::new("."),
    ))
    .await
    .unwrap();
    let mut scrubbed = Box::pin(crate::scene::workflow::instantiate_preview(
        &candidate,
        std::path::Path::new("."),
    ))
    .await
    .unwrap();
    let source = candidate.clone();
    let mut elapsed = 0.0;
    for target_time in [
        0.2,
        0.5,
        1.1,
        report.transition_start_seconds + 0.2,
        report.arrival_seconds + 0.1,
        report.end_seconds + 2.0,
    ] {
        while elapsed < target_time {
            let dt = (target_time - elapsed).min(1.0 / 60.0);
            live.scene.update(&Input::default(), dt);
            elapsed += dt;
        }
        scrubbed.scene.seek_sequence(target_time).unwrap();
        near_pose(&local(&live, "alice"), &local(&scrubbed, "alice"));
        near_pose(
            &local(&live, "alice/joint"),
            &local(&scrubbed, "alice/joint"),
        );
    }
    assert!(!live.scene.sequence_playing());
    assert!(
        Vec3::from_array(local(&live, "alice").translation)
            .abs_diff_eq(Vec3::new(5.0, 0.0, -2.0), 0.0002)
    );
    assert!(
        (local(&live, "alice/joint").translation[1] - 0.25).abs() < 0.0002,
        "ordinary startup Walk must not continue influencing the held Idle pose"
    );
    for time in [
        report.end_seconds,
        0.0,
        1.3,
        report.arrival_seconds,
        0.2,
        report.transition_start_seconds + 0.1,
    ] {
        scrubbed.scene.seek_sequence(time).unwrap();
        let mut fresh = Box::pin(crate::scene::workflow::instantiate_preview(
            &candidate,
            std::path::Path::new("."),
        ))
        .await
        .unwrap();
        fresh.scene.seek_sequence(time).unwrap();
        near_pose(&local(&scrubbed, "alice"), &local(&fresh, "alice"));
        near_pose(
            &local(&scrubbed, "alice/joint"),
            &local(&fresh, "alice/joint"),
        );
    }
    assert_eq!(candidate, source);
}

#[expect(
    clippy::float_cmp,
    reason = "Sequence sampling must preserve the unowned authored scale exactly."
)]
#[tokio::test]
async fn translated_yawed_scaled_parent_reaches_exact_world_destination() {
    let mut source = fixture();
    let mut parent = NodeDocument::new("parent");
    parent.transform.translation = [10.0, 0.0, 7.0];
    parent.transform.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
    parent.transform.scale = [2.0; 3];
    parent.children.push("alice".into());
    source.nodes.push(parent);
    source.roots.retain(|id| id != "alice");
    source.roots.push("parent".into());
    source
        .nodes
        .iter_mut()
        .find(|node| node.id == "alice")
        .unwrap()
        .transform
        .scale = [3.0; 3];
    let mut movement = request("alice");
    movement.destination = [12.0, 0.0, 1.0];
    let (candidate, report) = arrange(&source, "world-space", &movement).unwrap();
    assert!(
        report.source_playback_rate < 1.0,
        "world scale must enter estimated source playback rate"
    );
    let mut loaded = Box::pin(crate::scene::workflow::instantiate_preview(
        &candidate,
        std::path::Path::new("."),
    ))
    .await
    .unwrap();
    loaded.scene.seek_sequence(report.arrival_seconds).unwrap();
    let transform = &loaded
        .scene
        .node(loaded.node("alice").unwrap())
        .unwrap()
        .transform;
    let actual = transform.world_matrix().transform_point3(Vec3::ZERO);
    assert!(
        actual.abs_diff_eq(Vec3::from_array(movement.destination), 0.0002),
        "{actual:?}"
    );
    assert_eq!(local(&loaded, "alice").scale, [3.0; 3]);
}

#[tokio::test]
async fn delayed_walk_starts_from_current_authoring_pose_after_an_older_track_was_removed() {
    let mut source = fixture();
    // Deleting an old action deliberately retains its recorded rest transform.
    // The user has since moved the actor to the position in its node document.
    source
        .animation
        .rest_transforms
        .insert("alice".into(), TransformDocument::default());
    let (candidate, report) = arrange(&source, "performance", &request("alice")).unwrap();
    let mut loaded = Box::pin(crate::scene::workflow::instantiate_preview(
        &candidate,
        std::path::Path::new("."),
    ))
    .await
    .unwrap();
    loaded.scene.seek_sequence(0.2).unwrap();
    assert!(
        Vec3::from_array(local(&loaded, "alice").translation)
            .abs_diff_eq(Vec3::new(1.0, 0.0, -2.0), 0.00001),
        "a delayed departure must hold the current authored position, not an obsolete animation rest pose"
    );
    loaded.scene.seek_sequence(report.arrival_seconds).unwrap();
    assert!(
        Vec3::from_array(local(&loaded, "alice").translation)
            .abs_diff_eq(Vec3::new(5.0, 0.0, -2.0), 0.00001)
    );
}

#[tokio::test]
async fn sequence_save_load_uses_native_curves_and_restores_the_schedule() {
    let (candidate, report) = arrange(&fixture(), "performance", &request("alice")).unwrap();
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/sequence-authoring-tests")
        .join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("sequence.myth-scene.json");
    candidate.save_to_file(&path).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(json["animation"]["active_sequence"], "performance");
    for clip in json["animation"]["clips"].as_object().unwrap().values() {
        assert!(clip["samples"]["uri"].as_str().is_some());
        for track in clip["tracks"].as_array().unwrap() {
            assert!(track.get("times").is_none() && track.get("values").is_none());
        }
    }
    let restored = SceneDocument::read_from_file(&path).unwrap();
    assert_eq!(restored, candidate);
    let mut loaded = Box::pin(crate::scene::workflow::instantiate_preview(
        &restored, &folder,
    ))
    .await
    .unwrap();
    loaded
        .scene
        .seek_sequence(report.arrival_seconds + 0.2)
        .unwrap();
    assert!((local(&loaded, "alice/joint").translation[1] - 0.25).abs() < 0.00001);
    assert_eq!(loaded.scene.active_sequence(), Some("performance"));
}
