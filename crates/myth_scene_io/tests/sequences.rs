#![allow(clippy::float_cmp)]
use myth_resources::Input;
use myth_scene_io::*;
use std::collections::BTreeMap;

fn clip(name: &str, duration: f32, values: Vec<[f32; 3]>) -> AnimationClipDocument {
    AnimationClipDocument {
        name: name.into(),
        duration,
        tracks: vec![AnimationTrackDocument {
            property: AnimationProperty::Translation,
            source_path: vec![],
            interpolation: AnimationInterpolation::Linear,
            times: (0..values.len())
                .map(|i| duration * i as f32 / (values.len() - 1) as f32)
                .collect(),
            values: AnimationValues::Vector3(values),
        }],
        events: vec![AnimationEventDocument {
            time: 0.25,
            name: "footstep".into(),
        }],
    }
}
fn section(id: &str, action: &str, start: f32, end: f32, looping: bool) -> SequenceSectionDocument {
    SequenceSectionDocument {
        id: id.into(),
        action: action.into(),
        start,
        end,
        source_start: 0.0,
        source_end: None,
        speed: 1.0,
        looping,
        fade_in: 0.0,
        fade_out: 0.0,
    }
}
fn fixture() -> SceneDocument {
    let mut doc = SceneDocument {
        nodes: ["actor", "joint", "bystander"]
            .map(NodeDocument::new)
            .to_vec(),
        ..Default::default()
    };
    doc.nodes[0].children.push("joint".into());
    doc.roots = vec!["actor".into(), "bystander".into()];
    for id in ["actor", "joint", "bystander"] {
        doc.animation
            .rest_transforms
            .insert(id.into(), TransformDocument::default());
    }
    doc.animation.clips = BTreeMap::from([
        (
            "walk".into(),
            clip("walk", 1.0, vec![[0.0; 3], [0.0, 2.0, 0.0], [0.0; 3]]),
        ),
        ("idle".into(), clip("idle", 1.0, vec![[0.0, 3.0, 0.0]; 2])),
        (
            "move".into(),
            clip("move", 4.0, vec![[0.0; 3], [4.0, 0.0, 0.0]]),
        ),
        (
            "other".into(),
            clip("other", 2.0, vec![[0.0; 3], [0.0, 0.0, 2.0]]),
        ),
    ]);
    let mut actions = BTreeMap::new();
    for (id, target) in [("walk", "joint"), ("idle", "joint"), ("move", "actor")] {
        let mut action = AnimationActionDocument::new(id, vec![target.into()]);
        action.enabled = id == "walk";
        actions.insert(id.into(), action);
    }
    doc.animation.players.insert(
        "actor".into(),
        AnimationPlayerDocument {
            actions,
            ..Default::default()
        },
    );
    doc.animation.players.insert(
        "bystander".into(),
        AnimationPlayerDocument {
            actions: BTreeMap::from([(
                "other".into(),
                AnimationActionDocument::new("other", vec!["bystander".into()]),
            )]),
            ..Default::default()
        },
    );
    let mut walk = section("walking", "walk", 0.0, 4.0, true);
    walk.fade_out = 0.5;
    let mut idle = section("arrival", "idle", 3.5, 6.0, true);
    idle.fade_in = 0.5;
    doc.animation.sequences.insert(
        "approach_desk".into(),
        AnimationSequenceDocument {
            name: "Approach desk".into(),
            duration: 6.0,
            looping: false,
            tracks: vec![
                SequenceTrackDocument {
                    id: "placement".into(),
                    name: "Path".into(),
                    player: "actor".into(),
                    sections: vec![section("path", "move", 0.0, 4.0, false)],
                },
                SequenceTrackDocument {
                    id: "motion".into(),
                    name: "Motion".into(),
                    player: "actor".into(),
                    sections: vec![walk, idle],
                },
            ],
        },
    );
    doc.animation.active_sequence = Some("approach_desk".into());
    doc
}
fn position(loaded: &LoadedScene, id: &str) -> glam::Vec3 {
    loaded
        .scene
        .node(loaded.node(id).unwrap())
        .unwrap()
        .transform
        .position
}
#[tokio::test]
async fn walking_loops_then_crossfades_to_idle_and_holds_arrival() {
    let mut loaded = fixture().instantiate(".").await.unwrap();
    for (time, x, y) in [
        (0.0, 0.0, 0.0),
        (1.25, 1.25, 1.0),
        (3.75, 3.75, 2.0),
        (4.5, 4.0, 3.0),
        (6.0, 4.0, 3.0),
        (0.25, 0.25, 1.0),
    ] {
        loaded.scene.seek_sequence(time).unwrap();
        assert!(
            (position(&loaded, "actor").x - x).abs() < 1e-5,
            "time {time}"
        );
        assert!(
            (position(&loaded, "joint").y - y).abs() < 1e-5,
            "time {time}"
        );
    }
    loaded.scene.update(&Input::default(), 10.0);
    assert_eq!(loaded.scene.sequence_time(), Some(6.0));
    assert!(!loaded.scene.sequence_playing());
    assert_eq!(position(&loaded, "joint").y, 3.0);
    loaded.scene.update(&Input::default(), 0.5);
    assert_eq!(position(&loaded, "actor").x, 4.0);
    assert_eq!(position(&loaded, "joint").y, 3.0);
    assert!(
        loaded.scene.animation_mixers[loaded.node("actor").unwrap()]
            .events()
            .is_empty()
    );
    assert_eq!(position(&loaded, "bystander").z, 0.5);
}
#[tokio::test]
async fn update_and_nonsequential_seek_match_without_advancing_other_actors() {
    let doc = fixture();
    let mut play = doc.instantiate(".").await.unwrap();
    let mut scrub = doc.instantiate(".").await.unwrap();
    for _ in 0..24 {
        play.scene.update(&Input::default(), 0.25);
        let time = play.scene.sequence_time().unwrap();
        scrub.scene.seek_sequence(6.0 - time).unwrap();
        scrub.scene.seek_sequence(time).unwrap();
        for id in ["actor", "joint"] {
            assert_eq!(position(&play, id), position(&scrub, id));
        }
        assert_eq!(position(&scrub, "bystander"), glam::Vec3::ZERO);
    }
    let states = doc.animation.players.clone();
    play.scene.set_active_sequence(None).unwrap();
    assert_eq!(play.scene.active_sequence(), None);
    assert_eq!(play.snapshot().unwrap().animation.players, states);
    assert_eq!(
        play.snapshot().unwrap().animation.active_sequence,
        doc.animation.active_sequence
    );
    play.scene
        .set_active_sequence(Some("approach_desk"))
        .unwrap();
    assert_eq!(play.scene.sequence_time(), Some(0.0));
    assert_eq!(position(&play, "joint").y, 0.0);
}
#[tokio::test]
async fn same_source_sections_keep_independent_cursors_and_exact_crop_endpoint() {
    let mut doc = fixture();
    let sequence = doc.animation.sequences.get_mut("approach_desk").unwrap();
    sequence.tracks.remove(0);
    let mut a = section("first", "walk", 0.0, 2.0, true);
    a.fade_out = 0.5;
    let mut b = section("second", "walk", 1.5, 3.5, true);
    b.source_start = 0.25;
    b.source_end = Some(0.75);
    b.fade_in = 0.5;
    sequence.tracks[0].sections = vec![a, b];
    let mut loaded = doc.instantiate(".").await.unwrap();
    loaded.scene.seek_sequence(1.75).unwrap();
    assert_eq!(position(&loaded, "joint").y, 1.5); // a=.75=>1, b=.5=>2, equal blend
    loaded.scene.seek_sequence(3.5).unwrap();
    assert_eq!(position(&loaded, "joint").y, 1.0); // held crop end .75
    loaded.scene.seek_sequence(1.75).unwrap();
    assert_eq!(position(&loaded, "joint").y, 1.5);
}
#[tokio::test]
async fn sequence_pause_loop_large_delta_and_invalid_selection_are_deterministic() {
    let mut doc = fixture();
    doc.animation
        .sequences
        .get_mut("approach_desk")
        .unwrap()
        .looping = true;
    let mut loaded = doc.instantiate(".").await.unwrap();
    loaded.scene.advance_sequence(100.25).unwrap();
    assert_eq!(loaded.scene.sequence_time(), Some(4.25));
    assert_eq!(position(&loaded, "bystander"), glam::Vec3::ZERO);
    loaded.scene.set_sequence_playing(false);
    loaded.scene.advance_sequence(1.0).unwrap();
    assert_eq!(loaded.scene.sequence_time(), Some(4.25));
    loaded.scene.seek_sequence(6.0).unwrap();
    assert_eq!(loaded.scene.sequence_time(), Some(6.0));
    assert!(loaded.scene.seek_sequence(f32::NAN).is_err());
    assert!(loaded.scene.set_active_sequence(Some("missing")).is_err());
    assert_eq!(loaded.scene.sequence_time(), Some(6.0));
}
#[test]
fn strict_sequence_validation_and_legacy_migration() {
    let doc = fixture();
    doc.validate().unwrap();
    let mut bad = doc.clone();
    bad.animation
        .sequences
        .get_mut("approach_desk")
        .unwrap()
        .tracks[1]
        .sections[1]
        .fade_in = 0.0;
    assert!(bad.validate().is_err());
    let mut bad = doc.clone();
    bad.animation
        .sequences
        .get_mut("approach_desk")
        .unwrap()
        .tracks[0]
        .sections[0]
        .speed = f32::INFINITY;
    assert!(bad.validate().is_err());
    let mut bad = doc.clone();
    bad.animation
        .sequences
        .get_mut("approach_desk")
        .unwrap()
        .tracks[0]
        .sections[0]
        .source_end = Some(9.0);
    assert!(bad.validate().is_err());
    let mut bad = doc.clone();
    bad.animation
        .sequences
        .get_mut("approach_desk")
        .unwrap()
        .tracks[0]
        .sections[0]
        .action = "missing".into();
    assert!(bad.validate().is_err());
    let mut bad = doc.clone();
    let mut track = bad.animation.sequences["approach_desk"].tracks[0].clone();
    track.id = "collision".into();
    track.sections[0].id = "collision_section".into();
    bad.animation
        .sequences
        .get_mut("approach_desk")
        .unwrap()
        .tracks
        .push(track);
    assert!(bad.validate().is_err());
    let mut wire = serde_json::to_value(&doc).unwrap();
    wire["version"] = serde_json::json!(7);
    assert!(SceneDocument::from_json(&wire.to_string()).is_err());
    wire["animation"]
        .as_object_mut()
        .unwrap()
        .remove("sequences");
    wire["animation"]
        .as_object_mut()
        .unwrap()
        .remove("active_sequence");
    let migrated = SceneDocument::from_json(&wire.to_string()).unwrap();
    assert_eq!(migrated.version, SCENE_VERSION);
    assert!(migrated.animation.sequences.is_empty());
}
#[tokio::test]
async fn native_file_roundtrip_keeps_references_without_copying_sample_data() {
    let doc = fixture();
    let directory = std::env::temp_dir().join(format!("myth-sequence-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("scene.mythscene");
    doc.save_to_file(&path).unwrap();
    let hydrated = SceneDocument::read_from_file(&path).unwrap();
    assert_eq!(hydrated.animation, doc.animation);
    let mut loaded = SceneDocument::load_from_file(&path).await.unwrap();
    loaded.scene.seek_sequence(4.5).unwrap();
    let snapshot = loaded.snapshot().unwrap();
    assert_eq!(snapshot.animation, doc.animation);
    assert_eq!(snapshot.animation.clips.len(), 4);
    let mut restored = snapshot.instantiate(&directory).await.unwrap();
    restored.scene.seek_sequence(4.5).unwrap();
    assert_eq!(position(&restored, "actor"), position(&loaded, "actor"));
    assert_eq!(position(&restored, "joint"), position(&loaded, "joint"));
    let resolved = directory.canonicalize().unwrap();
    assert!(resolved.starts_with(std::env::temp_dir().canonicalize().unwrap()));
    assert!(
        resolved
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("myth-sequence-")
    );
    std::fs::remove_dir_all(resolved).unwrap();
}
#[tokio::test]
async fn section_before_start_rest_and_gap_hold_survive_reverse_seek() {
    let mut doc = fixture();
    let seq = doc.animation.sequences.get_mut("approach_desk").unwrap();
    seq.tracks.remove(0);
    seq.tracks[0].sections = vec![
        section("late", "walk", 1.0, 2.0, false),
        section("idle", "idle", 4.0, 6.0, true),
    ];
    let mut loaded = doc.instantiate(".").await.unwrap();
    for (t, y) in [(1.5, 2.0), (3.0, 0.0), (5.0, 3.0), (0.5, 0.0), (1.5, 2.0)] {
        loaded.scene.seek_sequence(t).unwrap();
        assert_eq!(position(&loaded, "joint").y, y);
    }
}

#[tokio::test]
async fn sequence_seek_is_behavior_free_and_play_runs_after_animation_phase() {
    struct Observe {
        node: myth_core::NodeHandle,
        values: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
    }
    impl myth_scene::SceneLogic for Observe {
        fn update(&mut self, scene: &mut myth_scene::Scene, _: &Input, _: f32) {
            self.values
                .lock()
                .unwrap()
                .push(scene.node(self.node).unwrap().transform.position.y);
        }
    }
    let mut loaded = fixture().instantiate(".").await.unwrap();
    let values = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut metadata = myth_scene::BehaviorMetadata::new("observe");
    metadata.phase = myth_scene::BehaviorPhase::AfterAnimation;
    loaded
        .scene
        .add_behavior(
            metadata,
            Observe {
                node: loaded.node("joint").unwrap(),
                values: values.clone(),
            },
        )
        .unwrap();
    loaded.scene.seek_sequence(3.75).unwrap();
    loaded.scene.advance_sequence(0.25).unwrap();
    assert!(values.lock().unwrap().is_empty());
    loaded.scene.update(&Input::default(), 0.5);
    assert_eq!(*values.lock().unwrap(), vec![3.0]);
}

#[tokio::test]
async fn shared_action_mask_preserves_unowned_properties_in_same_mixer() {
    let mut doc = fixture();
    let clip = doc.animation.clips.get_mut("walk").unwrap();
    clip.tracks.push(AnimationTrackDocument {
        property: AnimationProperty::Scale,
        source_path: vec![],
        interpolation: AnimationInterpolation::Linear,
        times: vec![0.0, 1.0],
        values: AnimationValues::Vector3(vec![[1.0; 3], [2.0; 3]]),
    });
    doc.animation
        .players
        .get_mut("actor")
        .unwrap()
        .actions
        .get_mut("walk")
        .unwrap()
        .targets
        .push("joint".into());
    // Sequence uses only translation, while a free-running multi-property source
    // action still contributes Scale from the same mixer/action.
    let seq = doc.animation.sequences.get_mut("approach_desk").unwrap();
    seq.tracks[1].sections = vec![section("only_idle", "idle", 0.0, 6.0, true)];
    let mut loaded = doc.instantiate(".").await.unwrap();
    loaded.scene.update(&Input::default(), 0.5);
    let pose = loaded
        .scene
        .node(loaded.node("joint").unwrap())
        .unwrap()
        .transform;
    assert_eq!(pose.position.y, 3.0);
    assert_eq!(pose.scale, glam::Vec3::splat(1.5));
}
