#![allow(clippy::float_cmp)] // Exact authored endpoints and binary-exact fixtures.

use std::sync::Arc;

use glam::{Quat, Vec3};
use myth_animation::{
    AnimationAction, AnimationClip, AnimationEvent, AnimationMixer, AnimationTarget, ClipBinding,
    EventContext, EventCursor, EventInterval, FiredEvent, InterpolationMode, KeyframeTrack,
    LoopMode, MAX_ANIMATION_EVENTS_PER_UPDATE, PlaybackPolicy, Rig, TargetPath, Track,
    TrackBinding, TrackData, TrackMeta, sample_animation_events,
    sample_animation_events_with_status,
};
use myth_core::{NodeHandle, Transform};

fn markers() -> Vec<AnimationEvent> {
    // Authored storage order deliberately differs from playback order.
    vec![
        AnimationEvent::new(0.5, "hit"),
        AnimationEvent::new(0.0, "start"),
        AnimationEvent::new(1.0, "end"),
    ]
}

fn sample(previous: f64, current: f64, mode: LoopMode, include_start: bool) -> Vec<FiredEvent> {
    let mut out = Vec::new();
    sample_animation_events(
        &markers(),
        "attack",
        EventInterval {
            previous,
            current,
            duration: 1.0,
            loop_mode: mode,
            include_start,
        },
        EventContext {
            action: None,
            layer: 2,
            instance: 17,
        },
        &mut out,
    );
    out
}

fn names(events: &[FiredEvent]) -> Vec<&str> {
    events.iter().map(|event| event.name.as_str()).collect()
}

#[test]
fn once_endpoints_order_and_source_identity() {
    let first = sample(0.0, 0.5, LoopMode::Once, true);
    assert_eq!(names(&first), ["start", "hit"]);
    assert_eq!(first[0].event_index, 1);
    assert_eq!(first[1].event_index, 0);
    assert_eq!(first[1].context.instance, 17);
    assert_eq!(first[1].context.layer, 2);
    assert_eq!(first[1].clip_name, "attack");
    assert_eq!(names(&sample(0.5, 9.0, LoopMode::Once, false)), ["end"]);
    assert!(sample(1.0, 9.0, LoopMode::Once, false).is_empty());
}

#[test]
fn full_loops_do_not_disappear_when_wrapped_times_are_equal() {
    let result = sample(0.0, 2.0, LoopMode::Loop, true);
    assert_eq!(
        names(&result),
        ["start", "hit", "start", "end", "hit", "start", "end"]
    );
    assert_eq!(result.iter().filter(|event| event.name == "hit").count(), 2);
    assert_eq!(result.last().unwrap().playback_time, 2.0);
}

#[test]
fn reverse_playback_keeps_traversal_order_across_loops() {
    let result = sample(1.1, -0.6, LoopMode::Loop, false);
    assert_eq!(
        names(&result),
        ["start", "end", "hit", "start", "end", "hit"]
    );
    assert!(
        result
            .windows(2)
            .all(|pair| pair[0].playback_time >= pair[1].playback_time)
    );
    assert_eq!(
        names(&sample(1.0, 0.0, LoopMode::Once, false)),
        ["hit", "start"]
    );
}

#[test]
fn reverse_loop_keeps_signed_zero_marker_order() {
    let mut out = Vec::new();
    sample_animation_events(
        &[
            AnimationEvent::new(-0.0, "start"),
            AnimationEvent::new(1.0, "end"),
        ],
        "attack",
        EventInterval {
            previous: 0.1,
            current: -0.1,
            duration: 1.0,
            loop_mode: LoopMode::Loop,
            include_start: false,
        },
        EventContext::default(),
        &mut out,
    );
    assert_eq!(names(&out), ["end", "start"]);
    assert!(out[0].playback_time.is_sign_positive());
    assert!(out[1].playback_time.is_sign_negative());
}

#[test]
fn ping_pong_samples_both_sides_and_turnaround_once() {
    assert_eq!(
        names(&sample(0.75, 2.75, LoopMode::PingPong, false)),
        ["end", "hit", "start", "hit"]
    );
    assert_eq!(
        names(&sample(2.75, 0.75, LoopMode::PingPong, false)),
        ["hit", "start", "hit", "end"]
    );
    assert_eq!(
        names(&sample(0.0, 1.0, LoopMode::PingPong, true)),
        ["start", "hit", "end"]
    );
    assert_eq!(names(&sample(1.0, 1.5, LoopMode::PingPong, false)), ["hit"]);
}

#[test]
fn huge_intervals_deliver_only_the_first_crossings_in_playback_order() {
    let events = markers();
    for mode in [LoopMode::Loop, LoopMode::PingPong] {
        for (current, include_start) in [(1_000_000_000_000.0, true), (-1_000_000_000_000.0, false)]
        {
            let mut out = Vec::new();
            let truncated = sample_animation_events_with_status(
                &events,
                "attack",
                EventInterval {
                    previous: 0.0,
                    current,
                    duration: 1.0,
                    loop_mode: mode,
                    include_start,
                },
                EventContext::default(),
                &mut out,
            );
            assert!(truncated);
            assert_eq!(out.len(), MAX_ANIMATION_EVENTS_PER_UPDATE);
            let short = sample(0.0, current.signum() * 2.0, mode, include_start);
            for (actual, expected) in out.iter().zip(&short) {
                assert_eq!(actual.event_index, expected.event_index);
                assert_eq!(actual.playback_time, expected.playback_time);
            }
            assert!(out.last().unwrap().playback_time.abs() < 256.0);
        }
    }
}

#[test]
fn filling_the_budget_exactly_is_not_truncation() {
    let mut cursor = EventCursor::default();
    let events = [AnimationEvent::new(0.5, "hit")];
    let context = EventContext::default();
    let mut out = Vec::new();
    cursor.begin(context, 0.0);
    cursor.sample(
        &events,
        "attack",
        256.0,
        1.0,
        LoopMode::Loop,
        context,
        &mut out,
    );
    assert_eq!(out.len(), MAX_ANIMATION_EVENTS_PER_UPDATE);
    assert!(!cursor.events_truncated());
    cursor.sample(
        &events,
        "attack",
        513.0,
        1.0,
        LoopMode::Loop,
        context,
        &mut out,
    );
    assert_eq!(out.len(), 2 * MAX_ANIMATION_EVENTS_PER_UPDATE);
    assert!(cursor.events_truncated());
    cursor.sample(
        &events,
        "attack",
        513.5,
        1.0,
        LoopMode::Loop,
        context,
        &mut out,
    );
    assert_eq!(out.len(), 2 * MAX_ANIMATION_EVENTS_PER_UPDATE + 1);
    assert_eq!(out.last().unwrap().playback_time, 513.5);
    assert!(!cursor.events_truncated());
}

#[test]
fn cursor_pause_seek_and_instance_switch_do_not_replay_old_markers() {
    let events = markers();
    let mut cursor = EventCursor::default();
    let mut out = Vec::new();
    let context = EventContext::default();
    cursor.begin(context, 0.0);
    cursor.sample(
        &events,
        "attack",
        0.0,
        1.0,
        LoopMode::Once,
        context,
        &mut out,
    );
    assert!(out.is_empty());
    cursor.sample(
        &events,
        "attack",
        0.6,
        1.0,
        LoopMode::Once,
        context,
        &mut out,
    );
    assert_eq!(names(&out), ["start", "hit"]);
    out.clear();
    cursor.sample(
        &events,
        "attack",
        0.6,
        1.0,
        LoopMode::Once,
        context,
        &mut out,
    );
    cursor.seek(context, 0.9);
    cursor.sample(
        &events,
        "attack",
        0.95,
        1.0,
        LoopMode::Once,
        context,
        &mut out,
    );
    let next = EventContext {
        instance: 1,
        ..context
    };
    cursor.sample(&events, "attack", 0.6, 1.0, LoopMode::Once, next, &mut out);
    assert!(out.is_empty());
    cursor.begin(next, 0.0);
    cursor.sample(&events, "attack", 0.6, 1.0, LoopMode::Once, next, &mut out);
    assert_eq!(names(&out), ["start", "hit"]);
    assert!(out.iter().all(|event| event.context == next));
}

#[test]
fn invalid_or_paused_intervals_are_silent() {
    assert!(sample(f64::NAN, 1.0, LoopMode::Loop, true).is_empty());
    assert!(sample(0.0, f64::INFINITY, LoopMode::Once, true).is_empty());
    assert!(sample(0.5, 0.5, LoopMode::Once, true).is_empty());
    let mut out = Vec::new();
    sample_animation_events(
        &[
            AnimationEvent::new(-0.1, "before"),
            AnimationEvent::new(1.1, "after"),
            AnimationEvent::new(f32::NAN, "nan"),
        ],
        "invalid",
        EventInterval {
            previous: 0.0,
            current: 4.0,
            duration: 1.0,
            loop_mode: LoopMode::Loop,
            include_start: true,
        },
        EventContext::default(),
        &mut out,
    );
    assert!(out.is_empty());
}

#[derive(Default)]
struct NoPose(Vec<f32>);
impl AnimationTarget for NoPose {
    fn node_children(&self, _: NodeHandle) -> Option<Vec<NodeHandle>> {
        None
    }
    fn node_name(&self, _: NodeHandle) -> Option<String> {
        None
    }
    fn node_transform(&self, _: NodeHandle) -> Option<Transform> {
        None
    }
    fn set_node_position(&mut self, _: NodeHandle, _: Vec3) {}
    fn set_node_rotation(&mut self, _: NodeHandle, _: Quat) {}
    fn set_node_scale(&mut self, _: NodeHandle, _: Vec3) {}
    fn mark_node_dirty(&mut self, _: NodeHandle) {}
    fn has_rest_transform(&self, _: NodeHandle) -> bool {
        false
    }
    fn rest_transform(&self, _: NodeHandle) -> Option<Transform> {
        None
    }
    fn store_rest_transform(&mut self, _: NodeHandle, _: Transform) {}
    fn morph_weights_mut(&mut self, _: NodeHandle) -> &mut Vec<f32> {
        &mut self.0
    }
}

fn mixer() -> AnimationMixer {
    let mut mixer = AnimationMixer::new();
    mixer.add_action(AnimationAction::new(Arc::new(AnimationClip {
        name: "attack".into(),
        duration: 1.0,
        tracks: vec![],
        events: markers(),
    })));
    mixer.action("attack").unwrap().play().set_event_layer(3);
    mixer
}

#[test]
fn frame_crossing_policy_uses_single_wrap_and_half_open_event_boundaries() {
    let mut mixer = mixer();
    let mut target = NoPose::default();
    mixer
        .action("attack")
        .unwrap()
        .set_playback_policy(myth_animation::PlaybackPolicy::FrameCrossings)
        .set_loop_limit(Some(2));
    mixer.update(3.25, &mut target);
    assert_eq!(names(mixer.events()), ["start", "hit", "end", "start"]);
    assert_eq!(mixer.get_action("attack").unwrap().completed_crossings(), 1);
    mixer.update(0.25, &mut target);
    assert!(mixer.events().is_empty()); // the current endpoint is excluded
    mixer.update(0.01, &mut target);
    assert_eq!(names(mixer.events()), ["hit"]);
    mixer.update(2.0, &mut target);
    assert_eq!(names(mixer.events()), ["end"]);
    mixer.update(0.1, &mut target);
    assert!(mixer.events().is_empty());
}

#[test]
fn mixer_shares_the_budget_between_actions_and_playback_policies() {
    let mut mixer = mixer();
    let dense = mixer.add_action(AnimationAction::new(Arc::new(AnimationClip {
        name: "dense".into(),
        duration: 1.0,
        tracks: vec![],
        events: vec![AnimationEvent::new(0.25, "dense"); MAX_ANIMATION_EVENTS_PER_UPDATE],
    })));
    mixer
        .get_control(dense)
        .unwrap()
        .set_playback_policy(PlaybackPolicy::FrameCrossings)
        .play();
    let trailing = mixer.add_action(AnimationAction::new(Arc::new(AnimationClip {
        name: "trailing".into(),
        duration: 1.0,
        tracks: vec![],
        events: markers(),
    })));
    mixer.get_control(trailing).unwrap().play();

    let mut target = NoPose::default();
    mixer.update(0.5, &mut target);
    let events = mixer.drain_events();
    assert_eq!(events.len(), MAX_ANIMATION_EVENTS_PER_UPDATE);
    assert!(mixer.events_truncated());
    assert_eq!(names(&events[..2]), ["start", "hit"]);
    for (index, event) in events[2..].iter().enumerate() {
        assert_eq!(event.context.action, Some(dense));
        assert_eq!(event.event_index, index);
    }
    assert_eq!(mixer.get_action_by_handle(trailing).unwrap().time, 0.5);

    mixer.update(0.125, &mut target);
    assert!(mixer.events().is_empty());
    assert!(!mixer.events_truncated());
    assert_eq!(mixer.get_action_by_handle(dense).unwrap().time, 0.625);
}

#[test]
fn an_extreme_action_clock_does_not_use_the_remaining_budget() {
    let mut mixer = mixer();
    let mut target = NoPose::default();
    // At 2^56 seconds, an f64 clock cannot distinguish adjacent one-second cycles.
    mixer.update(2_f32.powi(56), &mut target);
    let trailing = mixer.add_action(AnimationAction::new(Arc::new(AnimationClip {
        name: "trailing".into(),
        duration: 1.0,
        tracks: vec![],
        events: markers(),
    })));
    mixer.get_control(trailing).unwrap().play();

    mixer.update(16.0, &mut target);
    assert!(mixer.events_truncated());
    assert_eq!(mixer.events().len(), 49);
    assert!(
        mixer
            .events()
            .iter()
            .all(|event| event.context.action == Some(trailing))
    );
}

#[test]
fn mixer_muting_and_disabling_do_not_leave_stale_events() {
    let mut mixer = mixer();
    let mut target = NoPose::default();
    mixer.action("attack").unwrap().set_weight(0.0);
    mixer.update(0.6, &mut target);
    assert!(mixer.events().is_empty());
    mixer.action("attack").unwrap().set_weight(1.0);
    mixer.update(0.1, &mut target);
    assert!(mixer.events().is_empty());
    mixer.action("attack").unwrap().play();
    mixer.update(0.6, &mut target);
    assert_eq!(names(mixer.events()), ["start", "hit"]);
    mixer.enabled = false;
    mixer.update(0.1, &mut target);
    assert!(mixer.events().is_empty());
}

#[test]
fn mixer_restart_context_and_once_final_marker() {
    let mut mixer = mixer();
    let mut target = NoPose::default();
    mixer
        .action("attack")
        .unwrap()
        .set_loop_mode(LoopMode::Once);
    mixer.update(2.0, &mut target);
    assert_eq!(names(mixer.events()), ["start", "hit", "end"]);
    let previous = mixer.events()[0].context;
    assert!(previous.action.is_some());
    assert_eq!(previous.layer, 3);
    mixer.update(2.0, &mut target);
    assert!(mixer.events().is_empty());
    mixer.action("attack").unwrap().play();
    mixer.update(0.5, &mut target);
    let current = mixer.events()[0].context;
    assert_ne!(current.instance, previous.instance);
    assert_eq!(current.action, previous.action);
}

#[test]
fn mixer_ping_pong_pose_and_events_share_long_frame_interval() {
    let mut mixer = mixer();
    let mut target = NoPose::default();
    mixer
        .action("attack")
        .unwrap()
        .set_loop_mode(LoopMode::PingPong);
    mixer.update(3.25, &mut target);
    assert_eq!(
        names(mixer.events()),
        ["start", "hit", "end", "hit", "start", "hit", "end"]
    );
    assert!((mixer.get_action("attack").unwrap().time - 0.75).abs() < 1e-6);
    mixer.update(0.5, &mut target);
    assert_eq!(names(mixer.events()), ["hit"]);
    assert!((mixer.get_action("attack").unwrap().time - 0.25).abs() < 1e-6);
    mixer.action("attack").unwrap().pause();
    mixer.update(1.0, &mut target);
    assert!(mixer.events().is_empty());
}

#[test]
fn mixer_phase_is_continuous_across_loops_and_seeks_are_silent() {
    let mut mixer = mixer();
    let mut target = NoPose::default();
    mixer.update(2.25, &mut target);
    mixer.update(0.25, &mut target);
    assert_eq!(names(mixer.events()), ["hit"]);
    assert_eq!(mixer.events()[0].playback_time, 2.5);
    mixer.action("attack").unwrap().set_time(0.25);
    mixer.update(0.1, &mut target);
    assert!(mixer.events().is_empty());
    mixer.update(0.15, &mut target);
    assert_eq!(names(mixer.events()), ["hit"]);
    mixer.update(f32::NAN, &mut target);
    assert!(mixer.events().is_empty());
    assert!(mixer.time.is_finite());
}

#[test]
fn blended_actions_retain_independent_context_and_paused_pose_time() {
    let mut mixer = mixer();
    let second = mixer.add_action(AnimationAction::new(Arc::new(AnimationClip {
        name: "upper".into(),
        duration: 1.0,
        tracks: vec![],
        events: markers(),
    })));
    mixer
        .get_control(second)
        .unwrap()
        .play()
        .set_event_layer(8)
        .set_weight(0.3);
    let mut target = NoPose::default();
    mixer.update(0.5, &mut target);
    let hits: Vec<_> = mixer
        .events()
        .iter()
        .filter(|event| event.name == "hit")
        .collect();
    assert_eq!(hits.len(), 2);
    assert_ne!(hits[0].context.action, hits[1].context.action);
    assert_eq!(hits[1].context.layer, 8);
    mixer.get_control(second).unwrap().pause();
    mixer.update(0.5, &mut target);
    assert!(
        mixer
            .events()
            .iter()
            .all(|event| event.context.action != Some(second))
    );
    assert_eq!(mixer.get_action_by_handle(second).unwrap().time, 0.5);
}

#[derive(Default)]
struct PoseTarget {
    current: Transform,
    rest: Transform,
    weights: Vec<f32>,
}
impl AnimationTarget for PoseTarget {
    fn node_children(&self, _: NodeHandle) -> Option<Vec<NodeHandle>> {
        None
    }
    fn node_name(&self, _: NodeHandle) -> Option<String> {
        None
    }
    fn node_transform(&self, _: NodeHandle) -> Option<Transform> {
        Some(self.current)
    }
    fn set_node_position(&mut self, _: NodeHandle, value: Vec3) {
        self.current.position = value;
    }
    fn set_node_rotation(&mut self, _: NodeHandle, value: Quat) {
        self.current.rotation = value;
    }
    fn set_node_scale(&mut self, _: NodeHandle, value: Vec3) {
        self.current.scale = value;
    }
    fn mark_node_dirty(&mut self, _: NodeHandle) {}
    fn has_rest_transform(&self, _: NodeHandle) -> bool {
        true
    }
    fn rest_transform(&self, _: NodeHandle) -> Option<Transform> {
        Some(self.rest)
    }
    fn store_rest_transform(&mut self, _: NodeHandle, value: Transform) {
        self.rest = value;
    }
    fn morph_weights_mut(&mut self, _: NodeHandle) -> &mut Vec<f32> {
        &mut self.weights
    }
}

fn pose_mixer() -> AnimationMixer {
    let mut nodes = slotmap::SlotMap::<NodeHandle, ()>::with_key();
    let bone = nodes.insert(());
    let mut mixer = AnimationMixer::new();
    mixer.set_rig(Rig {
        bones: vec![bone],
        bone_paths: vec![vec!["bone".into()]],
    });
    let mut action = AnimationAction::new(Arc::new(AnimationClip {
        name: "move".into(),
        duration: 1.0,
        tracks: vec![Track {
            meta: TrackMeta {
                path: vec!["bone".into()],
                target: TargetPath::Translation,
            },
            data: TrackData::Vector3(KeyframeTrack::new(
                vec![0., 1.],
                vec![Vec3::ZERO, Vec3::X * 8.],
                InterpolationMode::Linear,
            )),
        }],
        events: markers(),
    }));
    action.clip_binding = ClipBinding {
        bindings: vec![TrackBinding {
            track_index: 0,
            bone_index: 0,
            target: TargetPath::Translation,
        }],
    };
    mixer.add_action(action);
    mixer.action("move").unwrap().play();
    mixer
}

#[test]
fn parked_pose_keeps_clocks_and_events_and_resumes_at_current_time() {
    let mut mixer = pose_mixer();
    let mut target = PoseTarget::default();
    mixer.update(0.25, &mut target);
    assert_eq!(target.current.position, Vec3::X * 2.);

    mixer.set_pose_evaluation_enabled(false);
    mixer.update(0.5, &mut target);
    assert_eq!(mixer.time, 0.75);
    assert_eq!(mixer.get_action("move").unwrap().time, 0.75);
    assert_eq!(names(mixer.events()), ["hit"]);
    assert_eq!(target.current.position, Vec3::X * 2.);

    mixer.set_pose_evaluation_enabled(true);
    mixer.update(0., &mut target);
    assert!(mixer.events().is_empty());
    assert_eq!(target.current.position, Vec3::X * 6.);

    mixer.enabled = false;
    mixer.update(0.25, &mut target);
    assert_eq!(mixer.time, 0.75);
    assert!(mixer.events().is_empty());
    assert_eq!(target.current.position, Vec3::X * 6.);
}

#[test]
fn stopping_while_pose_is_parked_restores_prior_influence_on_resume() {
    let mut mixer = pose_mixer();
    let mut target = PoseTarget::default();
    mixer.update(0.25, &mut target);
    mixer.set_pose_evaluation_enabled(false);
    mixer.stop_all();
    mixer.update(0.5, &mut target);
    assert_eq!(target.current.position, Vec3::X * 2.);

    mixer.set_pose_evaluation_enabled(true);
    mixer.update(0., &mut target);
    assert_eq!(target.current.position, Vec3::ZERO);
    assert!(mixer.events().is_empty());
}
