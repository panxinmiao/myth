use std::sync::Arc;

use myth_animation::{
    AnimationAction, AnimationClip, ClipBinding, InterpolationMode, KeyframeTrack, MorphWeightData,
    Track, TrackBinding, TrackData, TrackMeta,
};

use super::*;

#[cfg(all(feature = "parallel_animation", not(target_arch = "wasm32")))]
#[test]
fn shared_rig_targets_keep_mixer_order_restoration_and_sequence_ownership() {
    use glam::Quat;
    use myth_animation::AnimationEvent;

    for parallel in [false, true] {
        let mut scene = Scene::new();
        scene.parallel_animation_sampling = parallel;
        let shared = scene.add_node(crate::Node::new());
        scene
            .rest_transforms
            .insert(shared, crate::Transform::default());
        scene.rest_morph_weights.insert(shared, vec![0.0]);
        let mut poses = BTreeMap::new();
        for (rotation, weight) in [
            (Quat::from_xyzw(1.0, 0.0, 0.0, 0.0), 0.25),
            (Quat::from_xyzw(0.0, 1.0, 0.0, 0.0), 0.75),
        ] {
            let owner = scene.add_node(crate::Node::new());
            let channels = [
                (
                    TargetPath::Rotation,
                    TrackData::Quaternion(KeyframeTrack::new(
                        vec![0.0, 1.0],
                        vec![rotation; 2],
                        InterpolationMode::Step,
                    )),
                ),
                (
                    TargetPath::Weights,
                    TrackData::MorphWeights(KeyframeTrack::new(
                        vec![0.0, 1.0],
                        vec![
                            MorphWeightData {
                                weights: vec![weight].into()
                            };
                            2
                        ],
                        InterpolationMode::Step,
                    )),
                ),
            ];
            let mut clip = AnimationClip::new(
                "pose".into(),
                channels
                    .into_iter()
                    .map(|(target, data)| Track {
                        meta: TrackMeta {
                            path: Vec::new(),
                            target,
                        },
                        data,
                    })
                    .collect(),
            );
            clip.events.push(AnimationEvent::new(0.125, "step"));
            let mut action = AnimationAction::new(Arc::new(clip));
            action.clip_binding.bindings = action
                .clip()
                .tracks
                .iter()
                .enumerate()
                .map(|(track_index, track)| TrackBinding {
                    track_index,
                    bone_index: 0,
                    target: track.meta.target,
                })
                .collect();
            let mut mixer = AnimationMixer::new();
            mixer.set_rig(Rig {
                bones: vec![shared],
                bone_paths: vec![vec![]],
            });
            mixer.add_action(action);
            mixer.play("pose");
            scene.animation_mixers.insert(owner, mixer);
            poses.insert(owner, (rotation, weight));
        }
        let mut order = scene.animation_mixers.keys();
        let first = order.next().unwrap();
        let last = order.next().unwrap();
        let check_pose = |s: &Scene, rotation, weight| {
            assert_eq!(s.node(shared).unwrap().transform.rotation, rotation);
            assert_eq!(s.morph_weights(shared).unwrap(), &[weight]);
        };
        scene.update_animations(0.25);
        check_pose(&scene, poses[&last].0, poses[&last].1);
        for mixer in scene.animation_mixers.values() {
            assert_eq!(mixer.events()[0].name, "step");
        }

        // Park the last writer and stop its action. Its old sample cannot be
        // applied again; resuming must still restore the previously driven TRS.
        scene.animation_mixers[last].set_pose_evaluation_enabled(false);
        scene.animation_mixers[last].stop_all();
        scene.update_animations(0.0);
        check_pose(&scene, poses[&first].0, poses[&first].1);
        scene.animation_mixers[last].set_pose_evaluation_enabled(true);
        scene.update_animations(0.0);
        check_pose(&scene, Quat::IDENTITY, poses[&first].1);

        // A sequence owns both properties. Both ordinary players continue
        // advancing their clocks without publishing their masked poses/events.
        scene.animation_mixers[last].play("pose");
        scene.animation_sequences.insert(
            "shot".into(),
            AnimationSequence {
                name: "shot".into(),
                duration: 2.0,
                looping: false,
                tracks: vec![SequenceTrack {
                    id: "track".into(),
                    name: "pose".into(),
                    player: first,
                    sections: vec![SequenceSection {
                        id: "action".into(),
                        action: "pose".into(),
                        start: 0.0,
                        end: 2.0,
                        source_start: 0.0,
                        source_end: Some(1.0),
                        speed: 1.0,
                        looping: true,
                        fade_in: 0.0,
                        fade_out: 0.0,
                    }],
                }],
            },
        );
        scene.set_active_sequence(Some("shot")).unwrap();
        scene.set_sequence_playing(true);
        scene.update_animations(1.0);
        check_pose(&scene, poses[&first].0, poses[&first].1);
        assert_eq!(scene.sequence_time(), Some(1.0));
        for mixer in scene.animation_mixers.values() {
            assert_eq!(mixer.time, 1.25);
            assert!(mixer.events().is_empty());
        }
        scene.set_active_sequence(None).unwrap();
        check_pose(&scene, poses[&last].0, poses[&last].1);
    }
}

#[test]
fn morph_rest_defaults_and_arc_sharing_survive_seek_and_sequence_switch() {
    let mut scene = Scene::new();
    let node = scene.add_node(crate::Node::new());
    scene.rest_morph_weights.insert(node, vec![0.25]);
    scene.set_morph_weights(node, vec![0.8]); // Already sampled independent pose.
    let clip = Arc::new(AnimationClip::new(
        "expression".into(),
        vec![Track {
            meta: TrackMeta {
                path: Vec::new(),
                target: TargetPath::Weights,
            },
            data: TrackData::MorphWeights(KeyframeTrack::new(
                vec![0.0, 1.0],
                vec![
                    MorphWeightData {
                        weights: vec![1.0].into()
                    };
                    2
                ],
                InterpolationMode::Linear,
            )),
        }],
    ));
    let mut action = AnimationAction::new(Arc::clone(&clip));
    action.clip_binding = ClipBinding {
        bindings: vec![TrackBinding {
            track_index: 0,
            bone_index: 0,
            target: TargetPath::Weights,
        }],
    };
    let mut player = AnimationMixer::new();
    player.set_rig(Rig {
        bones: vec![node],
        bone_paths: vec![vec![]],
    });
    player.add_action(action);
    scene.animation_mixers.insert(node, player);
    let definition = AnimationSequence {
        name: "Expression".into(),
        duration: 3.0,
        looping: false,
        tracks: vec![SequenceTrack {
            id: "face".into(),
            name: "Face".into(),
            player: node,
            sections: vec![SequenceSection {
                id: "smile".into(),
                action: "expression".into(),
                start: 1.0,
                end: 2.0,
                source_start: 0.0,
                source_end: None,
                speed: 1.0,
                looping: false,
                fade_in: 0.5,
                fade_out: 0.0,
            }],
        }],
    };
    scene
        .animation_sequences
        .insert("first".into(), definition.clone());
    scene
        .animation_sequences
        .insert("second".into(), definition);
    scene.set_active_sequence(Some("first")).unwrap();
    assert_eq!(scene.morph_weights(node), Some([0.25].as_slice()));
    let playback = scene.sequence_playback.as_ref().unwrap();
    let action = playback
        .mixer
        .get_action_by_handle(playback.tracks[0][0].handle)
        .unwrap();
    assert!(Arc::ptr_eq(action.clip(), &clip));
    scene.seek_sequence(1.25).unwrap();
    assert_eq!(scene.morph_weights(node), Some([0.625].as_slice()));
    scene.seek_sequence(3.0).unwrap();
    assert_eq!(scene.morph_weights(node), Some([1.0].as_slice()));
    scene.set_active_sequence(Some("second")).unwrap();
    assert_eq!(scene.morph_weights(node), Some([0.25].as_slice()));
    scene.seek_sequence(1.25).unwrap();
    assert_eq!(scene.morph_weights(node), Some([0.625].as_slice()));
    scene.seek_sequence(0.5).unwrap();
    assert_eq!(scene.morph_weights(node), Some([0.25].as_slice()));
}
