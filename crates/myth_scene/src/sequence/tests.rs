use std::sync::Arc;

use myth_animation::{
    AnimationAction, AnimationClip, ClipBinding, InterpolationMode, KeyframeTrack, MorphWeightData,
    Track, TrackBinding, TrackData, TrackMeta,
};

use super::*;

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
