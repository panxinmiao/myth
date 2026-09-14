//! Timeline transactions preserve bindings, full samples and native persistence.
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use glam::Quat;
use myth_editor::animation::authoring::make_clip_unique;
use myth_editor::animation::pose::PoseSession;
use myth_editor::animation::keyframes::operations::KeyRef;
use myth_editor::animation::keyframes::operations::copy_keys;
use myth_editor::animation::keyframes::operations::delete_keys;
use myth_editor::animation::keyframes::operations::move_keys;
use myth_editor::animation::keyframes::operations::paste_keys;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationEventDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
    NodeDocument, SceneDocument, SceneFileDocument, TransformDocument,
};

fn document() -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut target = NodeDocument::new("target");
    target.transform.translation = [9.0, 2.0, 0.0];
    document
        .animation
        .rest_transforms
        .insert("target".into(), target.transform.clone());
    document
        .animation
        .rest_transforms
        .insert("other".into(), TransformDocument::default());
    document.nodes = vec![target, NodeDocument::new("other")];
    document.roots = vec!["target".into(), "other".into()];
    document.animation.clips.insert(
        "motion".into(),
        AnimationClipDocument {
            name: "Motion".into(),
            duration: 2.0,
            tracks: vec![
                AnimationTrackDocument {
                    property: AnimationProperty::Translation,
                    source_path: vec!["target".into()],
                    interpolation: AnimationInterpolation::Linear,
                    times: vec![0.0, 1.0, 2.0],
                    values: AnimationValues::Vector3(vec![
                        [0.0, 0.0, 0.0],
                        [2.0, 0.0, 0.0],
                        [4.0, 0.0, 0.0],
                    ]),
                },
                AnimationTrackDocument {
                    property: AnimationProperty::Rotation,
                    source_path: vec!["target".into()],
                    interpolation: AnimationInterpolation::Linear,
                    times: vec![0.0, 1.0, 2.0],
                    values: AnimationValues::Quaternion(vec![
                        Quat::IDENTITY.to_array(),
                        Quat::from_rotation_y(std::f32::consts::FRAC_PI_4).to_array(),
                        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
                    ]),
                },
            ],
            events: vec![AnimationEventDocument {
                time: 0.5,
                name: "marker".into(),
            }],
        },
    );
    let mut player = AnimationPlayerDocument::default();
    player.actions.insert(
        "Move".into(),
        AnimationActionDocument::new("motion", vec!["target".into(); 2]),
    );
    document.animation.players.insert("target".into(), player);
    document.validate().unwrap();
    document
}

fn key(document: &SceneDocument, track: usize, index: usize) -> KeyRef {
    let clip = &document.animation.players["target"].actions["Move"].clip;
    KeyRef {
        track,
        key: index,
        time: document.animation.clips[clip].tracks[track].times[index],
    }
}

fn clip(document: &SceneDocument) -> &AnimationClipDocument {
    &document.animation.clips[&document.animation.players["target"].actions["Move"].clip]
}

#[test]
fn batch_move_allows_moving_into_vacated_times_and_keeps_values_with_sorted_keys() {
    let source = document();
    let selection = [
        key(&source, 0, 1),
        key(&source, 0, 2),
        key(&source, 1, 1),
        key(&source, 1, 2),
    ];
    let moved = move_keys(&source, "target", "Move", &selection, 1.0).unwrap();
    for index in 0..2 {
        assert_eq!(clip(&moved).tracks[index].times, [0.0, 2.0, 3.0]);
        assert_eq!(
            clip(&moved).tracks[index].values,
            clip(&source).tracks[index].values
        );
    }
    assert_eq!(clip(&moved).duration, 3.0);
    assert_eq!(clip(&moved).events, clip(&source).events);
    assert_eq!(moved.animation.players, source.animation.players);
    assert_eq!(
        moved.animation.rest_transforms,
        source.animation.rest_transforms
    );
    assert_eq!(moved.nodes, source.nodes);
    assert_eq!(source, document());

    let reordered = move_keys(&source, "target", "Move", &[key(&source, 0, 0)], 3.0).unwrap();
    assert_eq!(clip(&reordered).tracks[0].times, [1.0, 2.0, 3.0]);
    assert_eq!(
        clip(&reordered).tracks[0].values,
        AnimationValues::Vector3(vec![[2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0; 3]])
    );
    assert_eq!(clip(&reordered).tracks[1], clip(&source).tracks[1]);
}

#[test]
fn collision_invalid_offsets_and_stale_selections_reject_the_complete_edit() {
    let source = document();
    let original = source.clone();
    // The first track would be valid; the second collides with a stationary key.
    let selection = [key(&source, 0, 2), key(&source, 1, 0)];
    assert!(move_keys(&source, "target", "Move", &selection, 1.0).is_err());
    for delta in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -3.0] {
        assert!(move_keys(&source, "target", "Move", &[key(&source, 0, 1)], delta).is_err());
    }
    for selection in [
        vec![],
        vec![key(&source, 0, 0); 2],
        vec![KeyRef {
            track: 9,
            key: 0,
            time: 0.0,
        }],
        vec![KeyRef {
            track: 0,
            key: 1,
            time: 0.0,
        }],
        vec![KeyRef {
            track: 0,
            key: 1,
            time: f32::NAN,
        }],
    ] {
        assert!(move_keys(&source, "target", "Move", &selection, 1.0).is_err());
        assert!(delete_keys(&source, "target", "Move", &selection).is_err());
        assert!(copy_keys(&source, "target", "Move", &selection).is_err());
    }
    assert!(move_keys(&source, "missing", "Move", &[key(&source, 0, 0)], 3.0).is_err());
    assert_eq!(source, original);

    // f32 addition can collapse distinct keys at a large destination. Reject it.
    let tiny = [key(&source, 0, 0), key(&source, 0, 1)];
    assert!(move_keys(&source, "target", "Move", &tiny, 1.0e20).is_err());
}

#[test]
fn delete_is_atomic_and_requires_one_remaining_key_per_track() {
    let source = document();
    let deleted = delete_keys(
        &source,
        "target",
        "Move",
        &[key(&source, 0, 1), key(&source, 1, 1)],
    )
    .unwrap();
    assert_eq!(clip(&deleted).tracks[0].times, [0.0, 2.0]);
    assert_eq!(clip(&deleted).tracks[1].times, [0.0, 2.0]);
    assert_eq!(clip(&deleted).duration, 2.0);
    assert_eq!(deleted.animation.players, source.animation.players);
    let all = [
        key(&source, 0, 1),
        key(&source, 1, 0),
        key(&source, 1, 1),
        key(&source, 1, 2),
    ];
    assert!(delete_keys(&source, "target", "Move", &all).is_err());
    assert_eq!(source, document());
}

#[test]
fn clipboard_keeps_cross_track_offsets_and_refuses_conflicts_or_changed_bindings() {
    let source = document();
    let clipboard = copy_keys(
        &source,
        "target",
        "Move",
        &[key(&source, 0, 1), key(&source, 1, 2)],
    )
    .unwrap();
    assert_eq!(clipboard.len(), 2);
    assert!(!clipboard.is_empty());
    assert_eq!(clipboard.origin(), 1.0);
    assert_eq!(clipboard.span(), 1.0);
    assert_eq!(clipboard.source_clip(), "motion");
    let pasted = paste_keys(&source, "target", "Move", &clipboard, 3.0).unwrap();
    assert_eq!(clip(&pasted).tracks[0].times, [0.0, 1.0, 2.0, 3.0]);
    assert_eq!(clip(&pasted).tracks[1].times, [0.0, 1.0, 2.0, 4.0]);
    assert_eq!(clip(&pasted).duration, 4.0);
    let AnimationValues::Vector3(values) = &clip(&pasted).tracks[0].values else {
        panic!("translation")
    };
    assert_eq!(values[3], [2.0, 0.0, 0.0]);
    for cursor in [0.0, 1.0, 2.0, -1.0, f32::INFINITY, f32::NAN] {
        assert!(paste_keys(&source, "target", "Move", &clipboard, cursor).is_err());
    }
    let mut rebound = source.clone();
    rebound
        .animation
        .players
        .get_mut("target")
        .unwrap()
        .actions
        .get_mut("Move")
        .unwrap()
        .targets[0] = "other".into();
    rebound.validate().unwrap();
    assert!(paste_keys(&rebound, "target", "Move", &clipboard, 3.0).is_err());
    let mut retyped = source.clone();
    retyped.animation.clips.get_mut("motion").unwrap().tracks[0].interpolation =
        AnimationInterpolation::Step;
    assert!(paste_keys(&retyped, "target", "Move", &clipboard, 3.0).is_err());
    let mut repathed = source.clone();
    repathed.animation.clips.get_mut("motion").unwrap().tracks[0].source_path =
        vec!["other".into()];
    assert!(paste_keys(&repathed, "target", "Move", &clipboard, 3.0).is_err());
    assert_eq!(source, document());
}

#[test]
fn shared_clip_can_be_copied_but_all_mutations_require_a_private_clip() {
    let mut shared = document();
    let action = shared.animation.players["target"].actions["Move"].clone();
    shared
        .animation
        .players
        .get_mut("target")
        .unwrap()
        .actions
        .insert("Other".into(), action);
    let selection = [key(&shared, 0, 1)];
    let clipboard = copy_keys(&shared, "target", "Move", &selection).unwrap();
    assert!(move_keys(&shared, "target", "Move", &selection, 3.0).is_err());
    assert!(delete_keys(&shared, "target", "Move", &selection).is_err());
    assert!(paste_keys(&shared, "target", "Move", &clipboard, 3.0).is_err());
    let unique = make_clip_unique(&shared, "target", "Move").unwrap();
    assert!(paste_keys(&unique, "target", "Move", &clipboard, 3.0).is_err());
    let private_clipboard = copy_keys(&unique, "target", "Move", &selection).unwrap();
    let pasted = paste_keys(&unique, "target", "Move", &private_clipboard, 3.0).unwrap();
    assert_eq!(
        pasted.animation.clips["motion"],
        shared.animation.clips["motion"]
    );
    assert_eq!(clip(&pasted).tracks[0].times, [0.0, 1.0, 2.0, 3.0]);
}

fn cubic_document() -> SceneDocument {
    let mut source = document();
    let clip = source.animation.clips.get_mut("motion").unwrap();
    for track in &mut clip.tracks {
        track.interpolation = AnimationInterpolation::CubicSpline;
        match &mut track.values {
            AnimationValues::Vector3(values) => {
                *values = values
                    .iter()
                    .enumerate()
                    .flat_map(|(index, value)| {
                        [[index as f32 + 0.25; 3], *value, [index as f32 + 0.75; 3]]
                    })
                    .collect();
            }
            AnimationValues::Quaternion(values) => {
                *values = values
                    .iter()
                    .enumerate()
                    .flat_map(|(index, value)| {
                        [[index as f32 + 2.0; 4], *value, [index as f32 + 3.0; 4]]
                    })
                    .collect();
            }
            AnimationValues::MorphWeights(_) => unreachable!(),
        }
    }
    clip.tracks.push(AnimationTrackDocument {
        property: AnimationProperty::Weights,
        source_path: vec!["target".into()],
        interpolation: AnimationInterpolation::CubicSpline,
        times: vec![0.0, 1.0, 2.0],
        values: AnimationValues::MorphWeights(vec![
            vec![0.1, 0.2],
            vec![0.0, 0.0],
            vec![0.3, 0.4],
            vec![0.5, 0.6],
            vec![0.25, 0.75],
            vec![0.7, 0.8],
            vec![0.9, 1.0],
            vec![1.0, 0.0],
            vec![1.1, 1.2],
        ]),
    });
    source
        .animation
        .players
        .get_mut("target")
        .unwrap()
        .actions
        .get_mut("Move")
        .unwrap()
        .targets
        .push("target".into());
    source
        .animation
        .morph_weights
        .insert("target".into(), vec![0.0; 2]);
    source.validate().unwrap();
    source
}

fn frame(track: &AnimationTrackDocument, key: usize) -> AnimationValues {
    let range = key * 3..(key + 1) * 3;
    match &track.values {
        AnimationValues::Vector3(values) => AnimationValues::Vector3(values[range].to_vec()),
        AnimationValues::Quaternion(values) => AnimationValues::Quaternion(values[range].to_vec()),
        AnimationValues::MorphWeights(values) => {
            AnimationValues::MorphWeights(values[range].to_vec())
        }
    }
}

#[test]
fn cubic_edits_preserve_entire_vector_quaternion_and_morph_samples() {
    let source = cubic_document();
    let selection: Vec<_> = (0..3).map(|track| key(&source, track, 1)).collect();
    let moved = move_keys(&source, "target", "Move", &selection, 2.0).unwrap();
    let clipboard = copy_keys(&source, "target", "Move", &selection).unwrap();
    let pasted = paste_keys(&source, "target", "Move", &clipboard, 4.0).unwrap();
    let deleted = delete_keys(&source, "target", "Move", &selection).unwrap();
    for track in 0..3 {
        assert_eq!(clip(&moved).tracks[track].times, [0.0, 2.0, 3.0]);
        assert_eq!(
            frame(&clip(&moved).tracks[track], 2),
            frame(&clip(&source).tracks[track], 1)
        );
        assert_eq!(
            frame(&clip(&moved).tracks[track], 1),
            frame(&clip(&source).tracks[track], 2)
        );
        assert_eq!(
            frame(&clip(&pasted).tracks[track], 3),
            frame(&clip(&source).tracks[track], 1)
        );
        assert_eq!(clip(&deleted).tracks[track].times, [0.0, 2.0]);
        assert_eq!(
            frame(&clip(&deleted).tracks[track], 1),
            frame(&clip(&source).tracks[track], 2)
        );
    }
    assert_eq!(
        moved.animation.morph_weights,
        source.animation.morph_weights
    );
    assert_eq!(source, cubic_document());
}

#[test]
fn morph_width_and_quaternion_validation_are_never_bypassed_by_batch_edits() {
    let source = cubic_document();
    let selection = [key(&source, 2, 1)];
    let clipboard = copy_keys(&source, "target", "Move", &selection).unwrap();
    let mut bad_width = source.clone();
    bad_width
        .animation
        .morph_weights
        .insert("target".into(), vec![0.0]);
    assert!(copy_keys(&bad_width, "target", "Move", &selection).is_err());
    assert!(move_keys(&bad_width, "target", "Move", &selection, 2.0).is_err());
    assert!(delete_keys(&bad_width, "target", "Move", &selection).is_err());
    assert!(paste_keys(&bad_width, "target", "Move", &clipboard, 4.0).is_err());

    let mut bad_rotation = source;
    let AnimationValues::Quaternion(values) = &mut bad_rotation
        .animation
        .clips
        .get_mut("motion")
        .unwrap()
        .tracks[1]
        .values
    else {
        panic!("rotation")
    };
    values[4] = [0.0; 4];
    assert!(
        move_keys(
            &bad_rotation,
            "target",
            "Move",
            &[key(&bad_rotation, 1, 1)],
            2.0
        )
        .is_err()
    );
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-keyframe-operations-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-keyframe-operations-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn cross_track_move_is_one_undo_and_native_reopen_samples_the_new_timing() {
    let directory = Directory::new();
    let source = document();
    let selection = [
        key(&source, 0, 1),
        key(&source, 0, 2),
        key(&source, 1, 1),
        key(&source, 1, 2),
    ];
    let moved = move_keys(&source, "target", "Move", &selection, 1.0).unwrap();
    let mut session =
        EditorSession::from_document(source.clone(), directory.0.clone(), None).unwrap();
    assert!(
        session
            .apply_document("Move four keys", moved.clone())
            .unwrap()
    );
    assert_eq!(session.undo_label(), Some("Move four keys"));
    session.undo();
    assert_eq!(session.document, source);
    assert!(!session.can_undo());
    session.redo();
    assert_eq!(session.document, moved);
    let path = directory.0.join("motion.mythscene");
    session.document.save_to_file(&path).unwrap();
    assert_eq!(
        SceneFileDocument::read_from_file(&path)
            .unwrap()
            .animation_sources()
            .len(),
        1
    );
    let (reopened, mut loaded) = workflow::open(path).await.unwrap();
    assert_eq!(reopened.document, moved);
    let mut pose = PoseSession::new("target", "Move", 1.0);
    pose.sample(&mut loaded).unwrap();
    let node = loaded.scene.node(loaded.bindings.nodes["target"]).unwrap();
    assert!((node.transform.position.x - 1.0).abs() < 1.0e-5);
    assert!(
        node.transform
            .rotation
            .dot(Quat::from_rotation_y(std::f32::consts::FRAC_PI_8))
            .abs()
            > 0.99999
    );
    pose.time = 2.5;
    pose.sample(&mut loaded).unwrap();
    let node = loaded.scene.node(loaded.bindings.nodes["target"]).unwrap();
    assert!((node.transform.position.x - 3.0).abs() < 1.0e-5);
    assert!(
        node.transform
            .rotation
            .dot(Quat::from_rotation_y(3.0 * std::f32::consts::FRAC_PI_8))
            .abs()
            > 0.99999
    );
    assert_eq!(reopened.document.nodes, source.nodes);
    assert_eq!(
        reopened.document.animation.rest_transforms,
        source.animation.rest_transforms
    );
}
