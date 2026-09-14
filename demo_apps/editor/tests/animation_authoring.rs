//! M3a curve edits, resource sharing and persistence through the application API.
#![cfg(not(target_arch = "wasm32"))]
// These assertions check exact authored values rather than computed samples.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use myth::resources::Input;
use myth_editor::animation::authoring::KeyValue;
use myth_editor::animation::authoring::add_track;
use myth_editor::animation::authoring::delete_key;
use myth_editor::animation::authoring::duplicate_clip;
use myth_editor::animation::authoring::make_clip_unique;
use myth_editor::animation::authoring::move_key;
use myth_editor::animation::authoring::record_node_pose_at_time;
use myth_editor::animation::authoring::remove_track;
use myth_editor::animation::authoring::set_clip_duration;
use myth_editor::animation::authoring::set_track_interpolation;
use myth_editor::animation::authoring::upsert_key;
use myth_editor::animation::preview::PreviewCommand;
use myth_editor::animation::preview::PreviewController;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationEventDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
    NodeDocument, SceneDocument, TransformDocument,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-animation-authoring-{}",
            uuid::Uuid::new_v4()
        ));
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
                .starts_with("myth-editor-animation-authoring-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn shared_scene() -> SceneDocument {
    let mut document = SceneDocument::new();
    for id in ["first", "second"] {
        document.nodes.push(NodeDocument::new(id));
        document.roots.push(id.into());
        document
            .animation
            .rest_transforms
            .insert(id.into(), TransformDocument::default());
        let mut player = AnimationPlayerDocument::default();
        player.actions.insert(
            "Move".into(),
            AnimationActionDocument::new("shared", vec![id.into()]),
        );
        document.animation.players.insert(id.into(), player);
    }
    document.animation.clips.insert(
        "shared".into(),
        AnimationClipDocument {
            name: "Shared motion".into(),
            duration: 2.0,
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Translation,
                source_path: vec!["source_node".into()],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 1.0, 2.0],
                values: AnimationValues::Vector3(vec![[0.0; 3], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]),
            }],
            events: vec![AnimationEventDocument {
                time: 1.5,
                name: "impact".into(),
            }],
        },
    );
    document.validate().unwrap();
    document
}

fn private_clip(document: &SceneDocument) -> &str {
    &document.animation.players["first"].actions["Move"].clip
}

#[tokio::test]
async fn unique_curve_edit_is_one_undo_transaction_and_survives_save_open_and_sampling() {
    let directory = Directory::new();
    let original = shared_scene();
    let mut session =
        EditorSession::from_document(original.clone(), directory.0.clone(), None).unwrap();
    let mut edited = make_clip_unique(&original, "first", "Move").unwrap();
    let id = private_clip(&edited).to_owned();
    assert_ne!(id, "shared");
    assert_eq!(
        edited.animation.players["second"].actions["Move"].clip,
        "shared"
    );
    assert_eq!(edited.animation.clips.len(), 2);
    edited = upsert_key(&edited, &id, 0, 0.5, KeyValue::Vector3([5.0, 0.0, 0.0])).unwrap();
    edited = upsert_key(&edited, &id, 0, 1.0, KeyValue::Vector3([8.0, 0.0, 0.0])).unwrap();
    edited = move_key(&edited, &id, 0, 1, 0.5, 0.75).unwrap();
    edited = delete_key(&edited, &id, 0, 3, 2.0).unwrap();
    assert_eq!(
        edited.animation.clips[&id].tracks[0].times,
        vec![0.0, 0.75, 1.0]
    );
    assert_eq!(
        edited.animation.clips["shared"],
        original.animation.clips["shared"]
    );
    assert_eq!(
        edited.animation.clips[&id].events,
        original.animation.clips["shared"].events
    );

    assert!(
        session
            .apply_document("Author private animation curve", edited.clone())
            .unwrap()
    );
    assert_eq!(session.undo_label(), Some("Author private animation curve"));
    assert!(session.undo());
    assert_eq!(session.document, original);
    assert!(
        !session.can_undo(),
        "all curve edits were committed as one command"
    );
    assert!(session.redo());
    assert_eq!(session.document, edited);
    assert!(!session.can_redo());

    let path = directory.0.join("curves.myth-scene.json");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    assert!(!saved.is_dirty());
    assert_eq!(saved.document.animation, edited.animation);
    let (reopened, authored_runtime) = workflow::open(path).await.unwrap();
    assert!(!reopened.is_dirty());
    assert_eq!(reopened.document.animation, edited.animation);
    assert_eq!(private_clip(&reopened.document), id);
    assert_eq!(
        reopened.document.animation.players["second"].actions["Move"].clip,
        "shared"
    );
    let authored_node = authored_runtime.node("first").unwrap();
    assert_eq!(
        authored_runtime
            .scene
            .node(authored_node)
            .unwrap()
            .transform
            .position
            .to_array(),
        [0.0; 3]
    );

    let mut preview = workflow::instantiate_preview(&reopened.document, &reopened.asset_base)
        .await
        .unwrap();
    let mut controller = PreviewController::default();
    for (player, expected) in [("first", 6.5_f32), ("second", 1.75_f32)] {
        controller
            .apply(
                PreviewCommand::Seek {
                    player: player.into(),
                    action: "Move".into(),
                    time: 0.875,
                },
                &mut preview,
                &Input::default(),
            )
            .unwrap();
        let node = preview.node(player).unwrap();
        let sampled = preview.scene.node(node).unwrap().transform.position.x;
        assert!(
            (sampled - expected).abs() < 1.0e-5,
            "{player}: {sampled} != {expected}"
        );
    }
    assert_eq!(reopened.document.animation, edited.animation);
}

#[test]
fn moving_onto_existing_time_merges_keys_without_changing_shared_source() {
    let original = shared_scene();
    let unique = make_clip_unique(&original, "first", "Move").unwrap();
    let id = private_clip(&unique).to_owned();
    let moved = move_key(&unique, &id, 0, 0, 0.0, 1.0).unwrap();
    assert_eq!(moved.animation.clips[&id].tracks[0].times, vec![1.0, 2.0]);
    assert_eq!(
        moved.animation.clips[&id].tracks[0].values,
        AnimationValues::Vector3(vec![[0.0; 3], [4.0, 0.0, 0.0]])
    );
    assert_eq!(
        moved.animation.clips["shared"],
        original.animation.clips["shared"]
    );
    assert_eq!(
        unique.animation.clips[&id].tracks[0].times,
        vec![0.0, 1.0, 2.0]
    );
}

#[test]
fn invalid_times_stale_keys_and_short_duration_preserve_original_document() {
    let source = shared_scene();
    let original = source.to_json().unwrap();
    for time in [-0.01, f32::NAN, f32::INFINITY] {
        assert!(upsert_key(&source, "shared", 0, time, KeyValue::Vector3([1.0; 3])).is_err());
        assert!(move_key(&source, "shared", 0, 1, 1.0, time).is_err());
        assert_eq!(source.to_json().unwrap(), original);
    }
    assert!(move_key(&source, "shared", 0, 1, 0.75, 0.5).is_err());
    assert!(delete_key(&source, "shared", 0, 1, 0.75).is_err());
    assert!(set_clip_duration(&source, "shared", 1.0).is_err());
    assert_eq!(source.to_json().unwrap(), original);
}

#[test]
fn invalid_quaternion_and_morph_arity_are_rejected_before_document_changes() {
    let mut rotations = shared_scene();
    let track = &mut rotations.animation.clips.get_mut("shared").unwrap().tracks[0];
    track.property = AnimationProperty::Rotation;
    track.values = AnimationValues::Quaternion(vec![[0.0, 0.0, 0.0, 1.0]; 3]);
    rotations.validate().unwrap();
    let original_rotation = rotations.to_json().unwrap();
    for quaternion in [[0.0; 4], [f32::NAN, 0.0, 0.0, 1.0]] {
        assert!(
            upsert_key(
                &rotations,
                "shared",
                0,
                1.0,
                KeyValue::Quaternion(quaternion)
            )
            .is_err()
        );
        assert_eq!(rotations.to_json().unwrap(), original_rotation);
    }
    let normalized = upsert_key(
        &rotations,
        "shared",
        0,
        1.0,
        KeyValue::Quaternion([0.0, 2.0, 0.0, 2.0]),
    )
    .unwrap();
    let AnimationValues::Quaternion(values) =
        &normalized.animation.clips["shared"].tracks[0].values
    else {
        panic!("rotation values");
    };
    assert!((values[1][1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1.0e-6);
    assert!((values[1][3] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1.0e-6);
    assert_eq!(rotations.to_json().unwrap(), original_rotation);

    let mut morph = shared_scene();
    for id in ["first", "second"] {
        morph
            .animation
            .morph_weights
            .insert(id.into(), vec![0.0, 0.0]);
    }
    let track = &mut morph.animation.clips.get_mut("shared").unwrap().tracks[0];
    track.property = AnimationProperty::Weights;
    track.times = vec![0.0];
    track.values = AnimationValues::MorphWeights(vec![vec![0.25, 0.75]]);
    morph.validate().unwrap();
    let original_morph = morph.to_json().unwrap();
    // A single key is deliberate: merely validating equal widths within the
    // new curve would miss a width change to the bound mesh's morph contract.
    for weights in [vec![], vec![0.5], vec![0.2, 0.3, 0.5], vec![f32::NAN, 0.0]] {
        assert!(upsert_key(&morph, "shared", 0, 0.0, KeyValue::Weights(weights)).is_err());
        assert_eq!(morph.to_json().unwrap(), original_morph);
    }
}

#[test]
fn deleting_last_key_is_rejected_without_emptying_the_track() {
    let source = shared_scene();
    let remaining = delete_key(&source, "shared", 0, 2, 2.0).unwrap();
    let remaining = delete_key(&remaining, "shared", 0, 1, 1.0).unwrap();
    let original = remaining.to_json().unwrap();
    assert!(delete_key(&remaining, "shared", 0, 0, 0.0).is_err());
    assert_eq!(remaining.to_json().unwrap(), original);
    assert_eq!(
        remaining.animation.clips["shared"].tracks[0].times,
        vec![0.0]
    );
}

#[test]
fn recording_pose_extends_duration_and_preserves_other_targets() {
    let mut source = shared_scene();
    source
        .nodes
        .iter_mut()
        .find(|node| node.id == "first")
        .unwrap()
        .transform
        .translation = [3.5, -2.0, 1.25];
    source
        .animation
        .rest_transforms
        .insert("first".into(), source.nodes[0].transform.clone());
    let unique = make_clip_unique(&source, "first", "Move").unwrap();
    let id = private_clip(&unique).to_owned();
    let recorded = record_node_pose_at_time(&unique, &id, 0, "first", 3.0).unwrap();
    assert_eq!(recorded.animation.clips[&id].duration, 3.0);
    let AnimationValues::Vector3(values) = &recorded.animation.clips[&id].tracks[0].values else {
        panic!("translation values");
    };
    assert_eq!(values.last(), Some(&[3.5, -2.0, 1.25]));
    assert_eq!(
        recorded.animation.clips["shared"],
        source.animation.clips["shared"]
    );
    assert_eq!(recorded.nodes, source.nodes);
    assert_eq!(
        recorded.animation.players["second"],
        source.animation.players["second"]
    );
}

#[test]
fn cubic_track_duplication_preserves_tangents_and_refuses_destructive_key_edits() {
    let mut source = shared_scene();
    let track = &mut source.animation.clips.get_mut("shared").unwrap().tracks[0];
    track.interpolation = AnimationInterpolation::CubicSpline;
    track.values = AnimationValues::Vector3(vec![
        [0.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0; 3],
    ]);
    source.validate().unwrap();
    let copy = duplicate_clip(&source, "shared", "copy", "Cubic copy").unwrap();
    assert_eq!(
        copy.animation.clips["copy"].tracks,
        source.animation.clips["shared"].tracks
    );
    assert_eq!(
        copy.animation.clips["copy"].events,
        source.animation.clips["shared"].events
    );
    assert_eq!(copy.animation.players, source.animation.players);
    let original = source.to_json().unwrap();
    assert!(upsert_key(&source, "shared", 0, 1.0, KeyValue::Vector3([9.0; 3])).is_err());
    assert!(move_key(&source, "shared", 0, 0, 0.0, 0.5).is_err());
    assert!(delete_key(&source, "shared", 0, 1, 1.0).is_err());
    assert!(set_track_interpolation(&source, "shared", 0, AnimationInterpolation::Linear).is_err());
    assert_eq!(source.to_json().unwrap(), original);
}

#[tokio::test]
async fn step_and_linear_interpolation_produce_distinct_runtime_samples() {
    let original = shared_scene();
    for (mode, expected) in [
        (AnimationInterpolation::Step, 0.0_f32),
        (AnimationInterpolation::Linear, 1.0_f32),
    ] {
        let edited = set_track_interpolation(&original, "shared", 0, mode).unwrap();
        let mut preview = workflow::instantiate_preview(&edited, std::path::Path::new("."))
            .await
            .unwrap();
        PreviewController::default()
            .apply(
                PreviewCommand::Seek {
                    player: "first".into(),
                    action: "Move".into(),
                    time: 0.5,
                },
                &mut preview,
                &Input::default(),
            )
            .unwrap();
        let node = preview.node("first").unwrap();
        let value = preview.scene.node(node).unwrap().transform.position.x;
        assert!((value - expected).abs() < 1.0e-5);
        assert_eq!(
            edited.animation.clips["shared"].tracks[0].interpolation,
            mode
        );
    }
    assert_eq!(original, shared_scene());
}

#[test]
fn track_structure_edits_require_private_clip_and_keep_binding_order_aligned() {
    let original = shared_scene();
    assert!(
        add_track(
            &original,
            "first",
            "Move",
            "second",
            AnimationProperty::Scale
        )
        .is_err()
    );
    assert!(remove_track(&original, "first", "Move", 0).is_err());
    let unique = make_clip_unique(&original, "first", "Move").unwrap();
    let id = private_clip(&unique).to_owned();
    let expanded = add_track(&unique, "first", "Move", "second", AnimationProperty::Scale).unwrap();
    assert_eq!(
        expanded.animation.players["first"].actions["Move"].targets,
        vec!["first", "second"]
    );
    assert_eq!(
        expanded.animation.clips[&id].tracks[1].property,
        AnimationProperty::Scale
    );
    assert!(
        add_track(
            &expanded,
            "first",
            "Move",
            "second",
            AnimationProperty::Scale
        )
        .is_err()
    );
    let removed = remove_track(&expanded, "first", "Move", 0).unwrap();
    assert_eq!(
        removed.animation.players["first"].actions["Move"].targets,
        vec!["second"]
    );
    assert_eq!(
        removed.animation.clips[&id].tracks[0].property,
        AnimationProperty::Scale
    );
    assert_eq!(
        removed.animation.clips["shared"],
        original.animation.clips["shared"]
    );
    assert_eq!(
        removed.animation.players["second"],
        original.animation.players["second"]
    );
    assert!(remove_track(&removed, "first", "Move", 0).is_err());
    assert_eq!(
        SceneDocument::from_json(&removed.to_json().unwrap()).unwrap(),
        removed
    );
    assert_eq!(original, shared_scene());
}
