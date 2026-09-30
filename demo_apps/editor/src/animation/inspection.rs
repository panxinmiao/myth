//! Bounded animation-only observation in an isolated, authored runtime.
//!
//! This evaluates explicit actions at a cursor, without advancing simulation,
//! executing scene behaviors, dispatching animation events or editing IO data.

use std::{collections::BTreeSet, sync::Arc};

use myth::prelude::NodeHandle;
use myth_scene_io::{LoadedScene, TransformDocument};
use serde::{Deserialize, Serialize};

use super::pose::{PoseBaseline, sample_poses};

pub const MAX_INSPECTION_ACTIONS: usize = 16;
pub const MAX_INSPECTION_NODES: usize = 32;
pub const MAX_MORPH_SUMMARY_WEIGHTS: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionSelection {
    pub player: String,
    /// Exact action key within this player; a clip's display name is not an ID.
    pub action: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SampledAction {
    pub player: String,
    pub action: String,
    pub clip: String,
    pub duration: f32,
    pub effective_time: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnimationSample {
    pub requested_time: f32,
    pub actions: Vec<SampledAction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence_time: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MorphSummary {
    pub count: usize,
    /// A bounded prefix of the runtime weights, not the complete dense payload.
    pub weights: Vec<f32>,
    pub truncated: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SampledNode {
    pub id: String,
    pub local: TransformDocument,
    /// Column-major world matrix, preserving parent scale and possible shear.
    pub world_matrix: [f32; 16],
    pub morph: Option<MorphSummary>,
}

/// Reuse this sampler for repeated inspections of the same isolated runtime.
/// The first call must receive the authored pose from `instantiate_document`,
/// never a running Play scene or a runtime already sampled by another session.
/// A replacement scene captures its own baseline automatically. Rebuild the
/// runtime after document edits; source-version ownership belongs to the host.
#[derive(Clone, Debug, Default)]
pub struct AnimationInspection {
    baseline: Option<Arc<PoseBaseline>>,
}

impl AnimationInspection {
    pub fn sample(
        &mut self,
        loaded: &mut LoadedScene,
        selections: &[ActionSelection],
        time: f32,
    ) -> Result<AnimationSample, String> {
        let (actions, handles) = validate_selections(loaded, selections, time)?;
        if self
            .baseline
            .as_ref()
            .is_none_or(|baseline| !baseline.belongs_to(loaded))
        {
            self.baseline = Some(Arc::new(PoseBaseline::capture(loaded)?));
        }
        let baseline = self
            .baseline
            .as_ref()
            .expect("captured inspection baseline");
        baseline.validate_structure(loaded)?;
        let cursors: Vec<_> = actions
            .iter()
            .zip(handles)
            .map(|(action, handle)| (handle, action.action.as_str(), action.effective_time))
            .collect();
        // All input and binding checks finish before the first runtime change.
        sample_poses(loaded, baseline, &cursors);
        Ok(AnimationSample {
            requested_time: time,
            actions,
            sequence: None,
            sequence_time: None,
        })
    }

    /// Evaluate the same scene-time schedule as Play and Shot output, without
    /// behaviors/events. Reuses this inspection's authored baseline on switches.
    pub fn sample_sequence(
        &mut self,
        loaded: &mut LoadedScene,
        sequence: &str,
        time: f32,
    ) -> Result<AnimationSample, String> {
        if !time.is_finite() || !(0.0..=1.0e6).contains(&time) {
            return Err(
                "Sequence sample time must be finite and within 0..1000000 seconds.".into(),
            );
        }
        if !loaded.bindings.animation.sequences.contains_key(sequence) {
            return Err("Sequence ID is absent from this observation.".into());
        }
        if self
            .baseline
            .as_ref()
            .is_none_or(|baseline| !baseline.belongs_to(loaded))
        {
            self.baseline = Some(Arc::new(PoseBaseline::capture(loaded)?));
        }
        let baseline = self.baseline.as_ref().expect("captured baseline");
        baseline.validate_structure(loaded)?;
        // Restore a previous clip audition or sequence before evaluating. Only
        // the private runtime changes, never loaded.bindings or SceneDocument.
        loaded.scene.set_active_sequence(None)?;
        baseline.restore(loaded);
        loaded.scene.set_active_sequence(Some(sequence))?;
        loaded.scene.seek_sequence(time)?;
        loaded.scene.set_sequence_playing(false);
        Ok(AnimationSample {
            requested_time: time,
            actions: Vec::new(),
            sequence: Some(sequence.into()),
            sequence_time: loaded.scene.sequence_time(),
        })
    }
}

fn validate_selections(
    loaded: &LoadedScene,
    selections: &[ActionSelection],
    time: f32,
) -> Result<(Vec<SampledAction>, Vec<NodeHandle>), String> {
    if !time.is_finite() || time < 0.0 {
        return Err("Animation inspection time must be finite and non-negative.".into());
    }
    if selections.is_empty() || selections.len() > MAX_INSPECTION_ACTIONS {
        return Err(format!(
            "Select 1..={MAX_INSPECTION_ACTIONS} animation actions."
        ));
    }
    let mut selected_actions = BTreeSet::new();
    let mut properties = BTreeSet::new();
    let mut actions = Vec::with_capacity(selections.len());
    let mut handles = Vec::with_capacity(selections.len());
    for selection in selections {
        if !selected_actions.insert((&selection.player, &selection.action)) {
            return Err("Select each animation action only once.".into());
        }
        let handle = loaded
            .node(&selection.player)
            .filter(|&handle| loaded.scene.node(handle).is_some())
            .ok_or("Animation player node is missing from the inspection runtime.")?;
        let action = loaded
            .bindings
            .animation
            .players
            .get(&selection.player)
            .and_then(|player| player.actions.get(&selection.action))
            .ok_or("Animation action was not found in the authored bindings.")?;
        let clip = loaded
            .bindings
            .animation
            .clips
            .get(&action.clip)
            .ok_or("Animation clip was not found in the authored bindings.")?;
        let runtime = loaded
            .scene
            .animation_mixers
            .get(handle)
            .and_then(|mixer| mixer.get_action(&selection.action))
            .ok_or("Animation action is missing from the inspection runtime.")?;
        if !clip.duration.is_finite()
            || clip.duration < 0.0
            || runtime.clip().duration.to_bits() != clip.duration.to_bits()
            || action.targets.len() != clip.tracks.len()
            || runtime.clip().tracks.len() != clip.tracks.len()
        {
            return Err(
                "Animation runtime bindings changed; rebuild the inspection runtime.".into(),
            );
        }
        for (target, track) in action.targets.iter().zip(&clip.tracks) {
            if loaded
                .node(target)
                .is_none_or(|handle| loaded.scene.node(handle).is_none())
            {
                return Err("An animation target is missing from the inspection runtime.".into());
            }
            if !properties.insert((target, track.property)) {
                return Err("Selected actions overlap on the same node and animated property. Inspect those actions separately.".into());
            }
        }
        handles.push(handle);
        actions.push(SampledAction {
            player: selection.player.clone(),
            action: selection.action.clone(),
            clip: action.clip.clone(),
            duration: clip.duration,
            effective_time: time.min(clip.duration),
        });
    }
    Ok((actions, handles))
}

/// Read sampled local transforms and derived world matrices after `sample`.
/// This never constructs a replacement scene document or changes the runtime.
pub fn read_nodes(loaded: &LoadedScene, node_ids: &[String]) -> Result<Vec<SampledNode>, String> {
    if node_ids.is_empty() || node_ids.len() > MAX_INSPECTION_NODES {
        return Err(format!("Request 1..={MAX_INSPECTION_NODES} node poses."));
    }
    let mut seen = BTreeSet::new();
    node_ids
        .iter()
        .map(|id| {
            if !seen.insert(id) {
                return Err("Node pose requests must not repeat an ID.".into());
            }
            let handle = loaded.node(id).ok_or("Sampled node ID was not found.")?;
            let node = loaded
                .scene
                .node(handle)
                .ok_or("Sampled node no longer exists.")?;
            let local = TransformDocument::from_runtime(&node.transform)
                .map_err(|_| "Sampled node transform is not finite or valid.".to_owned())?;
            let world_matrix = glam::Mat4::from(
                loaded
                    .scene
                    .world_transform(handle)
                    .ok_or("Sampled node has no world transform.")?,
            )
            .to_cols_array();
            if world_matrix.iter().any(|value| !value.is_finite()) {
                return Err("Sampled node world matrix is not finite.".into());
            }
            let morph = loaded
                .scene
                .morph_weights(handle)
                .map(|weights| {
                    if weights.iter().any(|value| !value.is_finite()) {
                        return Err("Sampled Morph weights are not finite.".to_owned());
                    }
                    Ok(MorphSummary {
                        count: weights.len(),
                        weights: weights
                            .iter()
                            .take(MAX_MORPH_SUMMARY_WEIGHTS)
                            .copied()
                            .collect(),
                        truncated: weights.len() > MAX_MORPH_SUMMARY_WEIGHTS,
                    })
                })
                .transpose()?;
            Ok(SampledNode {
                id: id.clone(),
                local,
                world_matrix,
                morph,
            })
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Exact comparisons cover authored values and explicit cursors.
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use glam::{Affine3A, Mat4, Vec3, Vec4};
    use myth::{
        resources::{Attribute, Geometry, Material, Mesh, VertexFormat},
        scene::{
            BehaviorContext, BehaviorMetadata, BehaviorPhase, BehaviorResult, BindMode, Camera,
            SceneLogic, Skeleton, SkinBinding,
        },
    };
    use myth_scene_io::{
        AnimationActionDocument, AnimationClipDocument, AnimationEventDocument,
        AnimationInterpolation, AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument,
        AnimationValues, CameraDocument, NodeDocument, SceneDocument,
    };

    use super::*;

    fn selection(player: &str, action: &str) -> ActionSelection {
        ActionSelection {
            player: player.into(),
            action: action.into(),
        }
    }

    fn clip(property: AnimationProperty, end: [f32; 3], duration: f32) -> AnimationClipDocument {
        AnimationClipDocument {
            name: "Same imported display label".into(),
            duration,
            tracks: vec![AnimationTrackDocument {
                property,
                source_path: vec!["informational-only".into()],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, duration],
                values: AnimationValues::Vector3(vec![[0.0; 3], end]),
            }],
            events: vec![AnimationEventDocument {
                time: 1.0,
                name: "must-not-dispatch".into(),
            }],
        }
    }

    fn document() -> SceneDocument {
        let mut source = SceneDocument::new();
        let mut target = NodeDocument::new("target");
        target.transform.translation = [9.0, 0.0, 0.0];
        target.children.push("camera".into());
        let mut camera = NodeDocument::new("camera");
        camera.transform.translation = [0.0, 5.0, 9.0];
        camera.camera =
            Some(CameraDocument::from_runtime(&Camera::new_perspective(45.0, 1.0, 0.1)).unwrap());
        let other = NodeDocument::new("other");
        source.nodes = vec![target, camera, other];
        source.roots = vec!["target".into(), "other".into()];
        source.active_camera = Some("camera".into());
        for node in &source.nodes {
            source
                .animation
                .rest_transforms
                .insert(node.id.clone(), node.transform.clone());
        }
        source.animation.clips.insert(
            "object-clip".into(),
            clip(AnimationProperty::Translation, [4.0, 0.0, 0.0], 2.0),
        );
        source.animation.clips.insert(
            "camera-clip".into(),
            clip(AnimationProperty::Translation, [0.0, 0.0, 8.0], 4.0),
        );
        source.animation.clips.insert(
            "other-clip".into(),
            clip(AnimationProperty::Translation, [100.0; 3], 2.0),
        );
        for (player, action, clip) in [
            ("target", "Object action", "object-clip"),
            ("camera", "Camera action", "camera-clip"),
            ("other", "Other action", "other-clip"),
        ] {
            let mut data = AnimationActionDocument::new(clip, vec![player.into()]);
            data.enabled = player == "other";
            data.paused = true;
            data.start_time = 1.0;
            data.time_scale = 0.0;
            data.weight = 0.0;
            source.animation.players.insert(
                player.into(),
                AnimationPlayerDocument {
                    enabled: player == "other",
                    time_scale: 0.0,
                    actions: std::collections::BTreeMap::from([(action.into(), data)]),
                },
            );
        }
        source.validate().unwrap();
        source
    }

    async fn load(source: &SceneDocument) -> LoadedScene {
        crate::scene::workflow::instantiate_document(source, std::path::Path::new("."))
            .await
            .unwrap()
    }

    fn node(loaded: &LoadedScene, id: &str) -> SampledNode {
        read_nodes(loaded, &[id.into()]).unwrap().remove(0)
    }

    struct CountLifecycle(Arc<AtomicUsize>);
    impl SceneLogic for CountLifecycle {
        fn on_start(&mut self, _: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn update_context(&mut self, _: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn on_stop(&mut self, _: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    #[tokio::test]
    async fn object_and_camera_actions_share_one_cursor_without_simulation_or_events() {
        let source = document();
        let original = source.clone();
        let mut loaded = load(&source).await;
        let calls = Arc::new(AtomicUsize::new(0));
        for (id, phase) in [
            ("early", BehaviorPhase::BeforeAnimation),
            ("late", BehaviorPhase::AfterAnimation),
        ] {
            let mut metadata = BehaviorMetadata::new(id);
            metadata.phase = phase;
            loaded
                .scene
                .add_behavior(metadata, CountLifecycle(calls.clone()))
                .unwrap();
        }
        let selections = [
            selection("target", "Object action"),
            selection("camera", "Camera action"),
        ];
        let mut sampler = AnimationInspection::default();
        for time in [1.0, 2.0, 7.0, 0.0] {
            let report = sampler.sample(&mut loaded, &selections, time).unwrap();
            assert_eq!(report.requested_time, time);
            assert_eq!(report.actions[0].clip, "object-clip");
            assert_eq!(report.actions[1].clip, "camera-clip");
            assert_eq!(report.actions[0].effective_time, time.min(2.0));
            assert_eq!(report.actions[1].effective_time, time.min(4.0));
            let x = time.min(2.0) * 2.0;
            let z = time.min(4.0) * 2.0;
            assert_eq!(node(&loaded, "target").local.translation, [x, 0.0, 0.0]);
            let camera = node(&loaded, "camera");
            assert_eq!(camera.local.translation, [0.0, 0.0, z]);
            assert!(
                Mat4::from_cols_array(&camera.world_matrix)
                    .abs_diff_eq(Mat4::from_translation(Vec3::new(x, 0.0, z)), 1e-6)
            );
            for selected in &selections {
                let mixer = &loaded.scene.animation_mixers[loaded.bindings.nodes[&selected.player]];
                let action = mixer.get_action(&selected.action).unwrap();
                assert!(mixer.enabled && action.enabled && action.paused);
                assert_eq!(action.weight, 1.0);
                assert_eq!(action.time_scale, 1.0);
                assert_eq!(mixer.time_scale, 1.0);
            }
            assert!(!loaded.scene.animation_mixers[loaded.bindings.nodes["other"]].enabled);
            assert!(
                loaded
                    .scene
                    .animation_mixers
                    .values()
                    .all(|mixer| mixer.events().is_empty())
            );
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            assert_eq!(loaded.bindings.animation, original.animation);
        }
        assert_eq!(source, original);
        assert_eq!(
            loaded.scene.active_camera,
            Some(loaded.bindings.nodes["camera"])
        );
    }

    #[tokio::test]
    async fn sequence_inspection_and_transport_share_time_without_pose_or_behavior_leaks() {
        use myth_scene_io::{
            AnimationSequenceDocument, SequenceSectionDocument, SequenceTrackDocument,
        };
        let mut source = document();
        source.animation.sequences.insert(
            "main".into(),
            AnimationSequenceDocument {
                name: "Scheduled motion".into(),
                duration: 5.0,
                looping: false,
                tracks: vec![SequenceTrackDocument {
                    id: "movement".into(),
                    name: "Movement".into(),
                    player: "target".into(),
                    sections: vec![SequenceSectionDocument {
                        id: "move".into(),
                        action: "Object action".into(),
                        start: 1.0,
                        end: 4.0,
                        source_start: 0.0,
                        source_end: None,
                        speed: 1.0,
                        looping: true,
                        fade_in: 0.0,
                        fade_out: 0.0,
                    }],
                }],
            },
        );
        let original = source.clone();
        let mut loaded = load(&source).await;
        let calls = Arc::new(AtomicUsize::new(0));
        loaded.scene.add_logic(CountLifecycle(calls.clone()));
        let mut sampler = AnimationInspection::default();
        sampler.sample_sequence(&mut loaded, "main", 2.25).unwrap();
        let expected = node(&loaded, "target");
        assert_eq!(expected.local.translation, [2.5, 0.0, 0.0]);
        sampler.sample_sequence(&mut loaded, "main", 5.0).unwrap();
        sampler
            .sample(
                &mut loaded,
                &[
                    selection("target", "Object action"),
                    selection("camera", "Camera action"),
                ],
                4.0,
            )
            .unwrap();
        let sample = sampler.sample_sequence(&mut loaded, "main", 2.25).unwrap();
        assert_eq!(sample.sequence.as_deref(), Some("main"));
        assert_eq!(sample.sequence_time, Some(2.25));
        assert_eq!(node(&loaded, "target"), expected);
        assert_eq!(
            node(&loaded, "camera").local,
            source
                .nodes
                .iter()
                .find(|node| node.id == "camera")
                .unwrap()
                .transform
        );
        let before_error = node(&loaded, "target");
        assert!(
            sampler
                .sample_sequence(&mut loaded, "missing", 1.0)
                .is_err()
        );
        assert!(
            sampler
                .sample_sequence(&mut loaded, "main", f32::NAN)
                .is_err()
        );
        assert_eq!(node(&loaded, "target"), before_error);
        loaded.scene.seek_sequence(1.0).unwrap();
        loaded.scene.set_sequence_playing(true);
        let mut transport = crate::animation::preview::PreviewController::for_sequence(true);
        transport.advance(&mut loaded, &myth::resources::Input::default(), 1.25);
        assert_eq!(node(&loaded, "target"), expected);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(source, original);
        assert_eq!(loaded.bindings.animation, original.animation);
    }

    #[tokio::test]
    async fn selecting_a_different_sequence_keeps_unowned_authored_pose_for_transport_and_shots() {
        use myth_scene_io::{
            AnimationSequenceDocument, SequenceSectionDocument, SequenceTrackDocument,
        };
        let mut source = document();
        // Explicit neutral animation data can legitimately differ from the
        // authored scene pose (e.g. a retained imported rest transform).
        source
            .animation
            .rest_transforms
            .insert("target".into(), TransformDocument::default());
        let make_sequence = |player: &str, action: &str| AnimationSequenceDocument {
            name: player.into(),
            duration: 4.0,
            looping: false,
            tracks: vec![SequenceTrackDocument {
                id: "track".into(),
                name: "Track".into(),
                player: player.into(),
                sections: vec![SequenceSectionDocument {
                    id: "section".into(),
                    action: action.into(),
                    start: 0.0,
                    end: 4.0,
                    source_start: 0.0,
                    source_end: None,
                    speed: 1.0,
                    looping: true,
                    fade_in: 0.0,
                    fade_out: 0.0,
                }],
            }],
        };
        source
            .animation
            .sequences
            .insert("startup".into(), make_sequence("target", "Object action"));
        source
            .animation
            .sequences
            .insert("camera".into(), make_sequence("camera", "Camera action"));
        source.animation.active_sequence = Some("startup".into());
        let mut loaded = load(&source).await;
        assert_eq!(node(&loaded, "target").local.translation, [9.0, 0.0, 0.0]);
        let mut sampler = AnimationInspection::default();
        sampler.sample_sequence(&mut loaded, "camera", 1.0).unwrap();
        assert_eq!(node(&loaded, "target").local.translation, [9.0, 0.0, 0.0]);
        sampler
            .sample_sequence(&mut loaded, "startup", 0.5)
            .unwrap();
        assert_eq!(node(&loaded, "target").local.translation, [1.0, 0.0, 0.0]);
        sampler.sample_sequence(&mut loaded, "camera", 1.0).unwrap();
        assert_eq!(node(&loaded, "target").local.translation, [9.0, 0.0, 0.0]);

        // UI audition and Shot output both initialize via this sampler, then
        // use the core's advance/seek without repeating baseline restoration.
        loaded.scene.set_sequence_playing(true);
        let mut transport = crate::animation::preview::PreviewController::for_sequence(true);
        transport.advance(&mut loaded, &myth::resources::Input::default(), 0.5);
        let mut shot = load(&source).await;
        AnimationInspection::default()
            .sample_sequence(&mut shot, "camera", 0.0)
            .unwrap();
        shot.scene.seek_sequence(1.5).unwrap();
        assert_eq!(node(&loaded, "target"), node(&shot, "target"));
        assert_eq!(node(&loaded, "camera"), node(&shot, "camera"));
        assert_eq!(node(&shot, "target").local.translation, [9.0, 0.0, 0.0]);
        assert_eq!(loaded.bindings.animation, source.animation);
        assert_eq!(shot.bindings.animation, source.animation);
    }

    #[tokio::test]
    async fn changing_the_selected_set_restores_authored_baseline_and_rebuild_refreshes_it() {
        let source = document();
        let mut loaded = load(&source).await;
        let mut sampler = AnimationInspection::default();
        sampler
            .sample(
                &mut loaded,
                &[
                    selection("target", "Object action"),
                    selection("camera", "Camera action"),
                ],
                2.0,
            )
            .unwrap();
        sampler
            .sample(&mut loaded, &[selection("camera", "Camera action")], 1.0)
            .unwrap();
        assert_eq!(node(&loaded, "target").local, source.nodes[0].transform);
        sampler
            .sample(&mut loaded, &[selection("target", "Object action")], 1.0)
            .unwrap();
        assert_eq!(node(&loaded, "camera").local, source.nodes[1].transform);
        let mut changed = source.clone();
        changed.nodes[0].transform.scale = [2.0, 3.0, 4.0];
        let mut replacement = load(&changed).await;
        sampler
            .sample(
                &mut replacement,
                &[selection("target", "Object action")],
                1.0,
            )
            .unwrap();
        assert_eq!(node(&replacement, "target").local.scale, [2.0, 3.0, 4.0]);
    }

    #[tokio::test]
    async fn overlapping_channels_and_invalid_requests_leave_the_last_sample_untouched() {
        let mut loaded = load(&document()).await;
        // Scene IO already rejects overlap across authored players. Deliberately
        // corrupt a loaded binding to also exercise this runtime preflight guard.
        loaded
            .bindings
            .animation
            .players
            .get_mut("other")
            .unwrap()
            .actions
            .get_mut("Other action")
            .unwrap()
            .targets[0] = "target".into();
        let mut sampler = AnimationInspection::default();
        let chosen = selection("target", "Object action");
        sampler
            .sample(&mut loaded, std::slice::from_ref(&chosen), 0.5)
            .unwrap();
        let before = node(&loaded, "target");
        for selections in [
            vec![],
            vec![chosen.clone(); 17],
            vec![chosen.clone(), chosen.clone()],
            vec![chosen.clone(), selection("other", "Other action")],
            vec![selection("missing", "action")],
            vec![selection("target", "missing")],
        ] {
            assert!(sampler.sample(&mut loaded, &selections, 1.0).is_err());
            assert_eq!(node(&loaded, "target"), before);
        }
        for time in [-1.0, f32::INFINITY, f32::NAN] {
            assert!(
                sampler
                    .sample(&mut loaded, std::slice::from_ref(&chosen), time)
                    .is_err()
            );
            assert_eq!(node(&loaded, "target"), before);
        }
        let action = loaded.scene.animation_mixers[loaded.bindings.nodes["target"]]
            .get_action("Object action")
            .unwrap();
        assert_eq!(action.time, 0.5);
        assert!(action.enabled && action.paused);
        assert!(
            serde_json::from_value::<ActionSelection>(
                serde_json::json!({"player":"target","action":"Object action","time":1})
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn different_properties_on_one_node_can_be_sampled_together() {
        let mut source = document();
        source.animation.clips.insert(
            "other-clip".into(),
            clip(AnimationProperty::Scale, [4.0; 3], 2.0),
        );
        source
            .animation
            .players
            .get_mut("other")
            .unwrap()
            .actions
            .get_mut("Other action")
            .unwrap()
            .targets[0] = "target".into();
        let mut loaded = load(&source).await;
        AnimationInspection::default()
            .sample(
                &mut loaded,
                &[
                    selection("target", "Object action"),
                    selection("other", "Other action"),
                ],
                1.0,
            )
            .unwrap();
        let target = node(&loaded, "target");
        assert_eq!(target.local.translation, [2.0, 0.0, 0.0]);
        assert_eq!(target.local.scale, [2.0; 3]);
    }

    #[tokio::test]
    async fn one_player_combines_actor_placement_and_joint_motion_without_order_dependence() {
        let mut source = document();
        let mut joint = NodeDocument::new("joint");
        joint.transform.translation = [0.0, 5.0, 0.0];
        source.nodes[0].children.push(joint.id.clone());
        source
            .animation
            .rest_transforms
            .insert(joint.id.clone(), joint.transform.clone());
        source.nodes.push(joint);
        source.animation.clips.insert(
            "joint-clip".into(),
            clip(AnimationProperty::Translation, [0.0, 4.0, 0.0], 4.0),
        );
        let joint_action = AnimationActionDocument::new("joint-clip", vec!["joint".into()]);
        let player = source.animation.players.get_mut("target").unwrap();
        player
            .actions
            .insert("Joint motion".into(), joint_action.clone());
        player
            .actions
            .insert("Alternative joint motion".into(), joint_action);
        source.validate().unwrap();
        let mut loaded = load(&source).await;
        let root = loaded.bindings.nodes["target"];
        let skeleton = loaded.scene.add_skeleton(Skeleton::new(
            "Actor skin",
            vec![loaded.bindings.nodes["joint"]],
            vec![Affine3A::IDENTITY],
            0,
        ));
        loaded.scene.skins.insert(
            root,
            SkinBinding {
                skeleton,
                bind_mode: BindMode::Detached,
                bind_matrix_inv: Affine3A::IDENTITY,
            },
        );
        let mut sampler = AnimationInspection::default();
        let mut selections = [
            selection("target", "Object action"),
            selection("target", "Joint motion"),
        ];
        for time in [1.0, 3.0, 0.0] {
            for _ in 0..2 {
                let report = sampler.sample(&mut loaded, &selections, time).unwrap();
                assert_eq!(report.actions.len(), 2);
                let x = time.min(2.0) * 2.0;
                assert_eq!(node(&loaded, "target").local.translation, [x, 0.0, 0.0]);
                assert_eq!(node(&loaded, "joint").local.translation, [0.0, time, 0.0]);
                let expected_joint = Mat4::from_translation(Vec3::new(x, time, 0.0));
                assert!(
                    Mat4::from_cols_array(&node(&loaded, "joint").world_matrix)
                        .abs_diff_eq(expected_joint, 1e-6)
                );
                assert!(
                    loaded.scene.skeleton_pool[skeleton].joint_matrices.read()[0]
                        .abs_diff_eq(expected_joint, 1e-6)
                );
                let mixer = &loaded.scene.animation_mixers[root];
                assert_eq!(mixer.time, time);
                assert!(mixer.events().is_empty());
                selections.reverse();
            }
        }
        let before = node(&loaded, "joint");
        for invalid in [
            vec![
                selection("target", "Joint motion"),
                selection("target", "Alternative joint motion"),
            ],
            vec![selection("target", "Joint motion"); 2],
        ] {
            assert!(sampler.sample(&mut loaded, &invalid, 2.0).is_err());
            assert_eq!(node(&loaded, "joint"), before);
        }
        sampler
            .sample(&mut loaded, &[selection("target", "Object action")], 0.5)
            .unwrap();
        assert_eq!(node(&loaded, "joint").local.translation, [0.0, 5.0, 0.0]);
        assert!(
            !loaded.scene.animation_mixers[root]
                .get_action("Joint motion")
                .unwrap()
                .enabled
        );
        assert_eq!(loaded.bindings.animation, source.animation);
    }

    #[tokio::test]
    async fn morph_and_skin_buffers_follow_the_combined_pose_and_morph_restores_on_switch() {
        let mut source = document();
        let mut loaded = load(&source).await;
        let mut geometry = Geometry::new();
        geometry.set_attribute(
            "position",
            Attribute::new_planar(
                &[[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                VertexFormat::Float32x3,
            ),
        );
        geometry.set_indices(&[0, 1, 2]);
        geometry
            .set_morph_storage_data(2, 3, Some(vec![0.1; 18]), None, None)
            .unwrap();
        geometry.compute_bounding_volume();
        let geometry = loaded.assets.geometries.add(geometry);
        let material = loaded.assets.materials.add(Material::new_unlit(Vec4::ONE));
        let mut mesh = Mesh::new(geometry, material);
        mesh.init_morph_targets(2, 3);
        let target = loaded.bindings.nodes["target"];
        let camera = loaded.bindings.nodes["camera"];
        loaded.scene.set_mesh(target, mesh);
        let skeleton = loaded.scene.add_skeleton(Skeleton::new(
            "Inspection skin",
            vec![camera],
            vec![Affine3A::IDENTITY],
            0,
        ));
        loaded.scene.skins.insert(
            target,
            SkinBinding {
                skeleton,
                bind_mode: BindMode::Detached,
                bind_matrix_inv: Affine3A::IDENTITY,
            },
        );
        source
            .animation
            .morph_weights
            .insert("target".into(), vec![0.2, 0.4]);
        source
            .animation
            .clips
            .get_mut("object-clip")
            .unwrap()
            .tracks
            .push(AnimationTrackDocument {
                property: AnimationProperty::Weights,
                source_path: vec!["target".into()],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 2.0],
                values: AnimationValues::MorphWeights(vec![vec![0.0, 0.5], vec![1.0, 1.0]]),
            });
        source
            .animation
            .players
            .get_mut("target")
            .unwrap()
            .actions
            .get_mut("Object action")
            .unwrap()
            .targets
            .push("target".into());
        source
            .animation
            .instantiate(&mut loaded.scene, &loaded.assets, &loaded.bindings.nodes)
            .unwrap();
        for node in &source.nodes {
            crate::animation::pose::set_transform(&mut loaded, &node.id, &node.transform).unwrap();
        }
        loaded.bindings.animation = source.animation.clone();
        let mut sampler = AnimationInspection::default();
        sampler
            .sample(
                &mut loaded,
                &[
                    selection("target", "Object action"),
                    selection("camera", "Camera action"),
                ],
                1.0,
            )
            .unwrap();
        assert_eq!(
            loaded.scene.mesh(target).unwrap().morph_target_influences(),
            &[0.5, 0.75]
        );
        let morph = node(&loaded, "target").morph.unwrap();
        assert_eq!(morph.weights, [0.5, 0.75]);
        assert!(!morph.truncated);
        let expected_joint = Mat4::from_translation(Vec3::new(2.0, 0.0, 2.0));
        assert!(
            loaded
                .scene
                .skeleton_pool
                .get(skeleton)
                .unwrap()
                .joint_matrices
                .read()[0]
                .abs_diff_eq(expected_joint, 1e-6)
        );
        sampler
            .sample(&mut loaded, &[selection("camera", "Camera action")], 2.0)
            .unwrap();
        assert_eq!(
            loaded.scene.mesh(target).unwrap().morph_target_influences(),
            &[0.2, 0.4]
        );
        assert_eq!(loaded.bindings.animation, source.animation);
    }

    #[tokio::test]
    async fn node_pose_reads_are_bounded_and_reject_unknown_duplicate_or_nonfinite_values() {
        let mut loaded = load(&document()).await;
        let target = loaded.bindings.nodes["target"];
        loaded
            .scene
            .set_morph_weights(target, vec![0.25; MAX_MORPH_SUMMARY_WEIGHTS + 3]);
        let morph = node(&loaded, "target").morph.unwrap();
        assert_eq!(morph.count, MAX_MORPH_SUMMARY_WEIGHTS + 3);
        assert_eq!(morph.weights.len(), MAX_MORPH_SUMMARY_WEIGHTS);
        assert!(morph.truncated);
        for ids in [
            vec![],
            vec!["target".into(); MAX_INSPECTION_NODES + 1],
            vec!["target".into(), "target".into()],
            vec!["missing".into()],
        ] {
            assert!(read_nodes(&loaded, &ids).is_err());
        }
        loaded.scene.set_morph_weights(target, vec![f32::NAN]);
        assert!(read_nodes(&loaded, &["target".into()]).is_err());
    }
}
