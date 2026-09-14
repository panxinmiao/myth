//! Pose recording and animation lifecycle through the public editor document API.
#![cfg(not(target_arch = "wasm32"))]
// Exact equality is intentional for authored values and untouched payloads.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use glam::Quat;
use myth::prelude::Camera;
use myth::resources::Input;
use myth_editor::animation::authoring::TrsChannels;
use myth_editor::animation::authoring::clip_references;
use myth_editor::animation::authoring::create_transform_clip;
use myth_editor::animation::authoring::delete_clip;
use myth_editor::animation::authoring::duplicate_action;
use myth_editor::animation::authoring::make_clip_unique;
use myth_editor::animation::authoring::record_transform;
use myth_editor::animation::authoring::remove_action;
use myth_editor::animation::authoring::rename_action;
use myth_editor::animation::authoring::rename_clip;
use myth_editor::animation::preview::PreviewCommand;
use myth_editor::animation::preview::PreviewController;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AnimationEventDocument, AnimationInterpolation, AnimationLoopMode, AnimationProperty,
    AnimationValues, CameraDocument, NodeDocument, SceneDocument, SceneFileDocument,
    TransformDocument,
};

fn camera_scene() -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut parent = NodeDocument::new("camera-parent");
    parent.transform.translation = [10.0, 0.0, -3.0];
    parent.transform.rotation = Quat::from_rotation_y(0.35).to_array();
    parent.children.push("camera".into());
    let mut camera = NodeDocument::new("camera");
    camera.name = Some("Shot camera".into());
    camera.transform.translation = [1.0, 2.0, 3.0];
    camera.camera =
        Some(CameraDocument::from_runtime(&Camera::new_perspective(50.0, 1.5, 0.1)).unwrap());
    let mut other = NodeDocument::new("other");
    other.transform.translation = [-2.0, 0.5, 4.0];
    document.nodes = vec![parent, camera, other];
    document.roots = vec!["camera-parent".into(), "other".into()];
    document.active_camera = Some("camera".into());
    document.validate().unwrap();
    document
}

fn motion(channels: TrsChannels) -> SceneDocument {
    create_transform_clip(&camera_scene(), "camera", channels).unwrap()
}

fn clip_id(document: &SceneDocument) -> &str {
    &document.animation.players["camera"].actions["Camera motion"].clip
}

fn recorded_pose() -> TransformDocument {
    TransformDocument {
        translation: [5.0, 6.0, 7.0],
        // Deliberately non-unit input exercises recording normalization.
        rotation: [0.0, 2.0, 0.0, 2.0],
        scale: [2.0, 3.0, 4.0],
    }
}

#[test]
fn camera_creation_and_recording_keep_one_action_with_synchronous_channels() {
    let original = camera_scene();
    let mut source = create_transform_clip(&original, "camera", TrsChannels::TR).unwrap();
    assert_eq!(source.animation.players["camera"].actions.len(), 1);
    let id = clip_id(&source).to_owned();
    assert_eq!(source.animation.clips[&id].tracks.len(), 2);
    assert_eq!(
        source.animation.players["camera"].actions["Camera motion"].targets,
        vec!["camera", "camera"]
    );
    source
        .animation
        .clips
        .get_mut(&id)
        .unwrap()
        .events
        .push(AnimationEventDocument {
            time: 0.5,
            name: "shot marker".into(),
        });
    let before = source.clone();
    let result = record_transform(
        &source,
        "camera",
        "Camera motion",
        "camera",
        2.0,
        &recorded_pose(),
        TrsChannels::ALL,
    )
    .unwrap();
    let clip = &result.animation.clips[&id];
    assert_eq!(clip.duration, 2.0);
    assert_eq!(clip.events, source.animation.clips[&id].events);
    assert_eq!(clip.tracks.len(), 3);
    assert!(clip.tracks.iter().all(|track| track.times == [0.0, 2.0]));
    assert_eq!(
        clip.tracks
            .iter()
            .map(|track| track.property)
            .collect::<Vec<_>>(),
        vec![
            AnimationProperty::Translation,
            AnimationProperty::Rotation,
            AnimationProperty::Scale,
        ]
    );
    assert_eq!(
        result.animation.players["camera"].actions["Camera motion"].targets,
        vec!["camera", "camera", "camera"]
    );
    assert_eq!(
        clip.tracks[0].values,
        AnimationValues::Vector3(vec![[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]])
    );
    assert_eq!(
        clip.tracks[2].values,
        AnimationValues::Vector3(vec![[1.0; 3], [2.0, 3.0, 4.0]])
    );
    let AnimationValues::Quaternion(rotations) = &clip.tracks[1].values else {
        panic!("rotation track");
    };
    let rotation = Quat::from_array(rotations[1]);
    assert!((rotation.length() - 1.0).abs() < 1.0e-6);
    assert!(
        rotation
            .dot(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .abs()
            > 0.99999
    );
    assert_eq!(result.nodes, original.nodes);
    assert_eq!(
        result.animation.rest_transforms,
        source.animation.rest_transforms
    );
    assert_eq!(source, before);

    let replaced = record_transform(
        &result,
        "camera",
        "Camera motion",
        "camera",
        2.0,
        &TransformDocument::default(),
        TrsChannels::TR,
    )
    .unwrap();
    assert_eq!(
        replaced.animation.clips[&id].tracks[0].times,
        vec![0.0, 2.0]
    );
    assert_eq!(replaced.animation.clips[&id].tracks[2], clip.tracks[2]);
}

#[test]
fn recording_a_new_target_adds_only_its_missing_rest_default() {
    let source = motion(TrsChannels::TR);
    let result = record_transform(
        &source,
        "camera",
        "Camera motion",
        "other",
        0.0,
        &recorded_pose(),
        TrsChannels::TR,
    )
    .unwrap();
    let id = clip_id(&result);
    assert_eq!(result.animation.clips[id].tracks.len(), 4);
    assert_eq!(
        result.animation.clips[id].tracks[..2],
        source.animation.clips[id].tracks
    );
    assert_eq!(result.animation.clips[id].tracks[2].times, vec![0.0]);
    assert_eq!(
        result.animation.rest_transforms["other"],
        source.nodes[2].transform
    );
    assert_eq!(
        result.animation.rest_transforms["camera"],
        source.animation.rest_transforms["camera"]
    );
    assert_eq!(result.nodes, source.nodes);
}

#[test]
fn recording_rejects_shared_ambiguous_cubic_or_invalid_requests_atomically() {
    let source = motion(TrsChannels::ALL);
    let before = source.clone();
    for time in [-1.0, f32::NAN, f32::INFINITY] {
        assert!(
            record_transform(
                &source,
                "camera",
                "Camera motion",
                "camera",
                time,
                &recorded_pose(),
                TrsChannels::ALL
            )
            .is_err()
        );
    }
    for pose in [
        TransformDocument {
            translation: [f32::NAN; 3],
            ..Default::default()
        },
        TransformDocument {
            rotation: [0.0; 4],
            ..Default::default()
        },
        TransformDocument {
            scale: [f32::INFINITY; 3],
            ..Default::default()
        },
    ] {
        assert!(
            record_transform(
                &source,
                "camera",
                "Camera motion",
                "camera",
                1.0,
                &pose,
                TrsChannels::ALL
            )
            .is_err()
        );
    }
    assert!(
        record_transform(
            &source,
            "camera",
            "Camera motion",
            "camera",
            1.0,
            &recorded_pose(),
            TrsChannels::default()
        )
        .is_err()
    );
    assert!(
        record_transform(
            &source,
            "camera",
            "Camera motion",
            "missing",
            1.0,
            &recorded_pose(),
            TrsChannels::TR
        )
        .is_err()
    );
    assert!(create_transform_clip(&source, "camera", TrsChannels::default()).is_err());
    assert_eq!(source, before);

    let mut shared = source.clone();
    let action = shared.animation.players["camera"].actions["Camera motion"].clone();
    shared
        .animation
        .players
        .get_mut("camera")
        .unwrap()
        .actions
        .insert("Alias".into(), action);
    let shared_before = shared.clone();
    assert!(
        record_transform(
            &shared,
            "camera",
            "Camera motion",
            "camera",
            1.0,
            &recorded_pose(),
            TrsChannels::TR
        )
        .unwrap_err()
        .to_string()
        .contains("Make unique")
    );
    assert_eq!(shared, shared_before);
    let unique = make_clip_unique(&shared, "camera", "Camera motion").unwrap();
    assert!(
        record_transform(
            &unique,
            "camera",
            "Camera motion",
            "camera",
            1.0,
            &recorded_pose(),
            TrsChannels::TR
        )
        .is_ok()
    );

    let mut cubic = source.clone();
    let id = clip_id(&source).to_owned();
    let track = &mut cubic.animation.clips.get_mut(&id).unwrap().tracks[1];
    track.interpolation = AnimationInterpolation::CubicSpline;
    track.values = AnimationValues::Quaternion(vec![[0.0; 4], [0.0, 0.0, 0.0, 1.0], [0.0; 4]]);
    cubic.validate().unwrap();
    let cubic_before = cubic.clone();
    assert!(
        record_transform(
            &cubic,
            "camera",
            "Camera motion",
            "camera",
            1.0,
            &recorded_pose(),
            TrsChannels::ALL
        )
        .is_err()
    );
    assert_eq!(cubic, cubic_before);
    // An unrelated read-only channel need not prevent translation recording.
    let translated = record_transform(
        &cubic,
        "camera",
        "Camera motion",
        "camera",
        1.0,
        &recorded_pose(),
        TrsChannels {
            translation: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        translated.animation.clips[&id].tracks[1],
        cubic.animation.clips[&id].tracks[1]
    );

    let mut ambiguous = source.clone();
    let track = ambiguous.animation.clips[&id].tracks[0].clone();
    ambiguous
        .animation
        .clips
        .get_mut(&id)
        .unwrap()
        .tracks
        .push(track);
    ambiguous
        .animation
        .players
        .get_mut("camera")
        .unwrap()
        .actions
        .get_mut("Camera motion")
        .unwrap()
        .targets
        .push("camera".into());
    ambiguous.validate().unwrap();
    assert!(
        record_transform(
            &ambiguous,
            "camera",
            "Camera motion",
            "camera",
            1.0,
            &recorded_pose(),
            TrsChannels::TR
        )
        .is_err()
    );
}

#[test]
fn duplicate_and_rename_keep_bindings_and_make_a_disabled_private_copy() {
    let mut source = motion(TrsChannels::TR);
    let id = clip_id(&source).to_owned();
    let player = source.animation.players.get_mut("camera").unwrap();
    player.enabled = false;
    player.time_scale = 0.75;
    let action = player.actions.get_mut("Camera motion").unwrap();
    action.start_time = 0.25;
    action.time_scale = -2.0;
    action.weight = 0.4;
    action.loop_mode = AnimationLoopMode::PingPong;
    action.paused = true;
    let original_action = action.clone();
    let track = &mut source.animation.clips.get_mut(&id).unwrap().tracks[0];
    track.interpolation = AnimationInterpolation::CubicSpline;
    track.values =
        AnimationValues::Vector3(vec![[0.25, 0.0, 0.0], [1.0, 2.0, 3.0], [0.5, 0.0, 0.0]]);
    source
        .animation
        .clips
        .get_mut(&id)
        .unwrap()
        .events
        .push(AnimationEventDocument {
            time: 0.5,
            name: "Event".into(),
        });
    source.validate().unwrap();
    let duplicate = duplicate_action(&source, "camera", "Camera motion").unwrap();
    let copied = &duplicate.animation.players["camera"].actions["Camera motion (copy)"];
    assert!(!copied.enabled);
    let mut expected = original_action.clone();
    expected.enabled = false;
    expected.clip.clone_from(&copied.clip);
    assert_eq!(*copied, expected);
    assert_ne!(copied.clip, id);
    assert_eq!(
        duplicate.animation.clips[&copied.clip].tracks,
        source.animation.clips[&id].tracks
    );
    assert_eq!(
        duplicate.animation.clips[&copied.clip].events,
        source.animation.clips[&id].events
    );
    assert_eq!(
        duplicate.animation.players["camera"].actions["Camera motion"],
        original_action
    );
    assert!(!duplicate.animation.players["camera"].enabled);
    assert_eq!(duplicate.animation.players["camera"].time_scale, 0.75);

    let renamed = rename_action(&duplicate, "camera", "Camera motion (copy)", "镜头 B").unwrap();
    assert_eq!(
        renamed.animation.players["camera"].actions["镜头 B"],
        *copied
    );
    assert_eq!(renamed.animation.clips, duplicate.animation.clips);
    for name in ["", "   ", "bad\nname", "Camera motion"] {
        assert!(rename_action(&renamed, "camera", "镜头 B", name).is_err());
    }
    assert_eq!(
        rename_action(&renamed, "camera", "镜头 B", "镜头 B").unwrap(),
        renamed
    );
    let named = rename_clip(&renamed, &copied.clip, "Shot B").unwrap();
    assert_eq!(named.animation.players, renamed.animation.players);
    assert_eq!(named.animation.clips[&copied.clip].name, "Shot B");
    let again = duplicate_action(&duplicate, "camera", "Camera motion").unwrap();
    assert!(
        again.animation.players["camera"]
            .actions
            .contains_key("Camera motion (copy) 2")
    );
}

#[test]
fn removal_protects_shared_clips_and_preserves_empty_player_and_rest_defaults() {
    let mut source = motion(TrsChannels::TR);
    let id = clip_id(&source).to_owned();
    let mut other_action = source.animation.players["camera"].actions["Camera motion"].clone();
    other_action.targets = vec!["other".into(); 2];
    let mut other_player = source.animation.players["camera"].clone();
    other_player.actions.clear();
    other_player
        .actions
        .insert("Other shot".into(), other_action);
    source
        .animation
        .players
        .insert("other".into(), other_player);
    source
        .animation
        .rest_transforms
        .insert("other".into(), source.nodes[2].transform.clone());
    source.animation.players.get_mut("camera").unwrap().enabled = false;
    source
        .animation
        .players
        .get_mut("camera")
        .unwrap()
        .time_scale = -0.5;
    source.validate().unwrap();
    let uses = clip_references(&source, &id);
    assert_eq!(uses.len(), 2);
    assert_eq!(uses[0].player, "camera");
    assert_eq!(uses[1].action, "Other shot");
    assert!(delete_clip(&source, &id).is_err());
    let removed = remove_action(&source, "camera", "Camera motion", true).unwrap();
    assert!(removed.animation.clips.contains_key(&id));
    assert_eq!(
        removed.animation.players["other"],
        source.animation.players["other"]
    );
    assert!(removed.animation.players["camera"].actions.is_empty());
    assert!(!removed.animation.players["camera"].enabled);
    assert_eq!(removed.animation.players["camera"].time_scale, -0.5);
    let unused = remove_action(&removed, "other", "Other shot", false).unwrap();
    assert!(clip_references(&unused, &id).is_empty());
    assert!(unused.animation.clips.contains_key(&id));
    let deleted = delete_clip(&unused, &id).unwrap();
    assert!(!deleted.animation.clips.contains_key(&id));
    assert_eq!(
        deleted.animation.rest_transforms,
        source.animation.rest_transforms
    );
    assert_eq!(deleted.nodes, source.nodes);
    assert!(remove_action(&deleted, "camera", "Camera motion", true).is_err());
    assert!(delete_clip(&deleted, &id).is_err());
    let auto_deleted = remove_action(&removed, "other", "Other shot", true).unwrap();
    assert!(!auto_deleted.animation.clips.contains_key(&id));
    assert_eq!(
        auto_deleted.animation.rest_transforms,
        source.animation.rest_transforms
    );
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-animation-workbench-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-animation-workbench-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn one_pose_is_one_undo_and_native_reopen_plays_camera_translation_and_rotation() {
    let directory = Directory::new();
    let source = motion(TrsChannels::TR);
    let recorded = record_transform(
        &source,
        "camera",
        "Camera motion",
        "camera",
        2.0,
        &recorded_pose(),
        TrsChannels::TR,
    )
    .unwrap();
    let mut session =
        EditorSession::from_document(source.clone(), directory.0.clone(), None).unwrap();
    assert!(
        session
            .apply_document("Record camera pose", recorded.clone())
            .unwrap()
    );
    assert_eq!(session.undo_label(), Some("Record camera pose"));
    session.undo();
    assert_eq!(session.document, source);
    assert!(!session.can_undo());
    session.redo();
    assert_eq!(session.document, recorded);

    let path = directory.0.join("camera.mythscene");
    session.document.save_to_file(&path).unwrap();
    assert_eq!(
        SceneFileDocument::read_from_file(&path)
            .unwrap()
            .animation_sources()
            .len(),
        1
    );
    let (reopened, _) = workflow::open(path).await.unwrap();
    assert_eq!(reopened.document, recorded);
    let mut preview = workflow::instantiate_preview(&reopened.document, &directory.0)
        .await
        .unwrap();
    PreviewController::default()
        .apply(
            PreviewCommand::Seek {
                player: "camera".into(),
                action: "Camera motion".into(),
                time: 1.0,
            },
            &mut preview,
            &Input::default(),
        )
        .unwrap();
    let node = preview.scene.node(preview.node("camera").unwrap()).unwrap();
    assert!(
        node.transform
            .position
            .abs_diff_eq(glam::Vec3::new(3.0, 4.0, 5.0), 1.0e-5)
    );
    assert!(
        node.transform
            .rotation
            .dot(Quat::from_rotation_y(std::f32::consts::FRAC_PI_4))
            .abs()
            > 0.99999
    );
    assert_eq!(reopened.document.nodes, source.nodes);
    assert_eq!(
        reopened.document.animation.rest_transforms,
        source.animation.rest_transforms
    );
}
