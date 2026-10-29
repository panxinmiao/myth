use std::sync::Arc;

use crate::{
    MorphWeightData,
    binding::ClipBinding,
    clip::{AnimationClip, TrackData},
    tracks::KeyframeCursor,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoopMode {
    Once,
    Loop,
    PingPong,
}

/// How an action counts loop completion. The default retains complete physical
/// cycles; `FrameCrossings` counts at most one boundary crossing per update.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PlaybackPolicy {
    #[default]
    CyclePhase,
    FrameCrossings,
}

/// Observation of the action's most recent update, not a separate clock.
/// `update_index` allows an external marker consumer to consume it only once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameCrossingStep {
    pub update_index: u64,
    pub previous: f32,
    pub current: f32,
    pub reverse: bool,
    pub just_completed: bool,
    pub finished: bool,
}

#[derive(Debug, Clone)]
// Enable/pause, ping-pong direction and first-event inclusion are independent.
#[allow(clippy::struct_excessive_bools)]
pub struct AnimationAction {
    pub(crate) clip: Arc<AnimationClip>,

    pub time: f32,
    pub time_scale: f32,
    pub weight: f32,
    pub loop_mode: LoopMode,
    pub paused: bool,
    pub enabled: bool,

    /// Opaque consumer layer identifier included in animation events.
    pub event_layer: u32,
    pub(crate) playback_instance: u64,
    pub(crate) event_start_pending: bool,
    playback_phase: Option<(f32, f64)>,
    /// Optional number of cycles for `Loop`; `None` retains unlimited playback.
    loop_limit: Option<u32>,
    playback_policy: PlaybackPolicy,
    completed_crossings: u32,
    frame_step: Option<FrameCrossingStep>,
    update_index: u64,

    /// Precomputed track-to-bone mapping (set once during binding).
    pub clip_binding: ClipBinding,

    pub(crate) track_cursors: Vec<KeyframeCursor>,

    pub(crate) ping_pong_reverse: bool,
}

impl AnimationAction {
    #[must_use]
    pub fn new(clip: Arc<AnimationClip>) -> Self {
        let track_count = clip.tracks.len();
        Self {
            clip,
            time: 0.0,
            time_scale: 1.0,
            weight: 1.0,
            loop_mode: LoopMode::Loop,
            paused: false,
            enabled: true,
            event_layer: 0,
            playback_instance: 1,
            event_start_pending: true,
            playback_phase: None,
            loop_limit: None,
            playback_policy: PlaybackPolicy::CyclePhase,
            completed_crossings: 0,
            frame_step: None,
            update_index: 0,
            // Initialize corresponding number of cursors
            clip_binding: ClipBinding {
                bindings: Vec::new(),
            },
            track_cursors: vec![KeyframeCursor::default(); track_count],
            ping_pong_reverse: false,
        }
    }

    #[must_use]
    pub fn clip(&self) -> &Arc<AnimationClip> {
        &self.clip
    }

    pub fn reset(&mut self) {
        self.playback_instance = self.playback_instance.wrapping_add(1);
        self.event_start_pending = true;
        self.playback_phase = None;
        self.completed_crossings = 0;
        self.frame_step = None;
        self.time = 0.0;
        self.paused = false;
        self.enabled = true;
        self.ping_pong_reverse = false;
        // Reset all track cursors to initial state
        for cursor in &mut self.track_cursors {
            *cursor = KeyframeCursor::default();
        }
    }

    /// Playback generation, stable across loops and changed by `reset`.
    #[must_use]
    pub fn playback_instance(&self) -> u64 {
        self.playback_instance
    }

    /// Actual unwrapped mixer phase, including completed loops. A direct seek
    /// invalidates the old phase rather than inventing elapsed time.
    #[must_use]
    pub fn playback_phase(&self) -> f64 {
        if let Some((sampled_time, phase)) = self.playback_phase
            && sampled_time.to_bits() == self.time.to_bits()
        {
            phase
        } else if self.loop_mode == LoopMode::PingPong && self.ping_pong_reverse {
            2.0 * f64::from(self.clip.duration) - f64::from(self.time)
        } else {
            f64::from(self.time)
        }
    }

    /// Completed forward cycles on the actual action clock. No auxiliary timer.
    #[must_use]
    pub fn completed_cycles(&self) -> u32 {
        let duration = f64::from(self.clip.duration);
        if duration > 0.0 && duration.is_finite() {
            (self.playback_phase() / duration).floor().max(0.0) as u32
        } else {
            0
        }
    }

    /// Limit `Loop` to this many complete cycles, holding the final frame.
    /// `None` restores unlimited loops. Zero is normalized to one cycle under
    /// the default policy, but is already complete under `FrameCrossings`.
    pub fn set_loop_limit(&mut self, cycles: Option<u32>) {
        self.loop_limit = cycles.map(|count| match self.playback_policy {
            PlaybackPolicy::CyclePhase => count.max(1),
            PlaybackPolicy::FrameCrossings => count,
        });
    }

    #[must_use]
    pub fn loop_limit(&self) -> Option<u32> {
        self.loop_limit
    }

    /// Select before playback. Ping-pong retains cycle-phase behavior under
    /// either policy. Changing policy resets its completion observations.
    pub fn set_playback_policy(&mut self, policy: PlaybackPolicy) {
        if self.playback_policy != policy {
            self.playback_policy = policy;
            self.completed_crossings = 0;
            self.frame_step = None;
        }
    }

    #[must_use]
    pub fn playback_policy(&self) -> PlaybackPolicy {
        self.playback_policy
    }

    #[must_use]
    pub fn completed_crossings(&self) -> u32 {
        self.completed_crossings
    }

    #[must_use]
    pub fn frame_crossing_step(&self) -> Option<FrameCrossingStep> {
        self.frame_step
    }

    /// Unwrapped start/end phase for the next update, shared by pose and events.
    pub(crate) fn playback_interval(&self, dt: f32) -> (f64, f64) {
        let duration = f64::from(self.clip.duration);
        let previous = self.playback_phase();
        let mut current = previous + f64::from(dt) * f64::from(self.time_scale);
        if self.loop_mode == LoopMode::Loop
            && let Some(count) = self.loop_limit
        {
            current = current.min(duration * f64::from(count));
        }
        (previous, current)
    }

    #[inline]
    #[must_use]
    pub fn is_finished(&self) -> bool {
        if self.playback_policy == PlaybackPolicy::FrameCrossings {
            match self.loop_mode {
                LoopMode::Once => return self.completed_crossings >= 1,
                LoopMode::Loop => {
                    return self
                        .loop_limit
                        .is_some_and(|n| self.completed_crossings >= n);
                }
                LoopMode::PingPong => {}
            }
        }
        self.time >= self.clip.duration
    }

    pub(crate) fn reset_event_phase(&mut self) {
        self.playback_phase = None;
        self.frame_step = None;
    }

    #[inline]
    #[must_use]
    pub fn is_at_start(&self) -> bool {
        self.time <= 0.0
    }

    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.enabled && !self.paused && self.clip.duration > 0.0
    }

    #[inline]
    pub fn stop(&mut self) {
        self.reset();
        self.enabled = false;
    }

    #[inline]
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Core logic: advance time.
    pub fn update(&mut self, dt: f32) {
        self.frame_step = None;
        if self.paused || !self.enabled {
            return;
        }

        let duration = self.clip.duration;
        if duration <= 0.0
            || !duration.is_finite()
            || !dt.is_finite()
            || !self.time.is_finite()
            || !self.time_scale.is_finite()
        {
            return;
        }
        if self.playback_policy == PlaybackPolicy::FrameCrossings
            && self.loop_mode != LoopMode::PingPong
        {
            self.update_frame_crossings(dt, duration);
            return;
        }
        let (_, current) = self.playback_interval(dt);

        // 2. Handle loop mode
        match self.loop_mode {
            LoopMode::Once => {
                // Play once, stop at end or start
                self.time = current.clamp(0.0, f64::from(duration)) as f32;
                if current >= f64::from(duration) {
                    self.time = duration;
                    self.paused = true; // Auto-pause
                } else if current < 0.0 {
                    self.time = 0.0;
                    self.paused = true;
                }
            }
            LoopMode::Loop => {
                if self
                    .loop_limit
                    .is_some_and(|count| current >= f64::from(duration) * f64::from(count))
                {
                    self.time = duration;
                    self.paused = true;
                } else {
                    self.time = current.rem_euclid(f64::from(duration)) as f32;
                }
            }
            LoopMode::PingPong => {
                let phase = current.rem_euclid(2.0 * f64::from(duration));
                self.ping_pong_reverse = phase >= f64::from(duration);
                self.time = if self.ping_pong_reverse {
                    (2.0 * f64::from(duration) - phase) as f32
                } else {
                    phase as f32
                };
            }
        }
        self.playback_phase = Some((
            self.time,
            if self.loop_mode == LoopMode::Once {
                f64::from(self.time)
            } else {
                current
            },
        ));
    }

    // Frame crossing semantics intentionally retain the raw final overshoot and
    // one-add reverse wrapping. Count completion does not implicitly pause.
    fn update_frame_crossings(&mut self, dt: f32, duration: f32) {
        self.update_index = self.update_index.wrapping_add(1);
        let previous = self.time;
        let mut just_completed = false;
        if !self.is_finished() {
            let phase = self.playback_phase() + f64::from(dt) * f64::from(self.time_scale);
            self.time += dt * self.time_scale;
            if (self.time_scale > 0.0 && self.time >= duration)
                || (self.time_scale < 0.0 && self.time < 0.0)
            {
                just_completed = true;
                self.completed_crossings += 1;
            }
            if !self.is_finished() {
                if self.time >= duration {
                    self.time %= duration;
                }
                if self.time < 0.0 {
                    self.time += duration;
                }
            }
            self.playback_phase = Some((self.time, phase));
        }
        self.frame_step = Some(FrameCrossingStep {
            update_index: self.update_index,
            previous,
            current: self.time,
            reverse: self.time_scale < 0.0,
            just_completed,
            finished: self.is_finished(),
        });
    }

    /// Gets the value of the specified track at the current time.
    pub fn sample_track(&mut self, track_index: usize) -> Option<TrackValue> {
        let track = self.clip.tracks.get(track_index)?;
        let cursor = self.track_cursors.get_mut(track_index)?;

        Some(match &track.data {
            TrackData::Vector3(t) => TrackValue::Vector3(t.sample_with_cursor(self.time, cursor)),
            TrackData::Quaternion(t) => {
                TrackValue::Quaternion(t.sample_with_cursor(self.time, cursor))
            }
            TrackData::Scalar(t) => TrackValue::Scalar(t.sample_with_cursor(self.time, cursor)),
            TrackData::MorphWeights(t) => {
                TrackValue::MorphWeight(Box::new(t.sample_with_cursor(self.time, cursor)))
            }
        })
    }
}

pub enum TrackValue {
    Vector3(glam::Vec3),
    Quaternion(glam::Quat),
    Scalar(f32),
    MorphWeight(Box<MorphWeightData>),
}

#[cfg(test)]
mod source_clock_tests {
    use super::*;
    fn action() -> AnimationAction {
        AnimationAction::new(Arc::new(AnimationClip {
            name: "clock".into(),
            duration: 1.0,
            tracks: vec![],
            events: vec![],
        }))
    }
    #[test]
    fn frame_crossings_count_updates_and_retain_terminal_overshoot() {
        let mut a = action();
        a.set_playback_policy(PlaybackPolicy::FrameCrossings);
        a.set_loop_limit(Some(2));
        a.update(3.25);
        assert_eq!((a.time, a.completed_crossings()), (0.25, 1));
        assert!(!a.is_finished());
        assert_eq!(a.completed_cycles(), 3); // physical phase remains observable
        a.update(2.0);
        assert_eq!((a.time, a.completed_crossings()), (2.25, 2));
        assert!(a.is_finished());
        assert!(!a.paused);
        assert!(a.frame_crossing_step().unwrap().just_completed);
        a.update(0.1);
        assert_eq!(a.time, 2.25);
        assert!(!a.frame_crossing_step().unwrap().just_completed);
        a.reset();
        assert_eq!(a.completed_crossings(), 0);
        assert!(a.frame_crossing_step().is_none());
    }
    #[test]
    fn frame_crossings_seeks_do_not_fabricate_completion_and_pause_has_no_step() {
        let mut a = action();
        a.set_playback_policy(PlaybackPolicy::FrameCrossings);
        a.loop_mode = LoopMode::Once;
        a.time = 1.;
        a.time_scale = 0.;
        a.update(0.2);
        assert!(!a.is_finished());
        assert_eq!(a.time, 0.);
        a.time_scale = 1.;
        a.pause();
        a.update(2.);
        assert!(a.frame_crossing_step().is_none());
        assert_eq!(a.completed_crossings(), 0);
    }
    #[test]
    fn actual_unwrapped_clock_retains_multiple_cycles() {
        let mut a = action();
        a.update(3.25);
        assert_eq!(a.time, 0.25);
        assert_eq!(a.playback_phase(), 3.25);
        assert_eq!(a.completed_cycles(), 3);
        a.time = 0.5;
        assert_eq!(a.playback_phase(), 0.5);
        assert_eq!(a.completed_cycles(), 0);
    }
    #[test]
    fn finite_loop_holds_last_frame_and_bounds_event_interval() {
        let mut a = action();
        a.set_loop_limit(Some(3));
        a.update(2.75);
        assert_eq!(a.playback_interval(10.0), (2.75, 3.0));
        a.update(10.0);
        assert_eq!(a.time, 1.0);
        assert_eq!(a.playback_phase(), 3.0);
        assert!(a.paused && a.is_finished());
        assert_eq!(a.completed_cycles(), 3);
        a.update(2.0);
        assert_eq!(a.playback_phase(), 3.0);
        a.reset();
        assert_eq!(a.loop_limit(), Some(3));
        assert_eq!(a.playback_phase(), 0.0);
        a.set_loop_limit(None);
        a.update(5.5);
        assert_eq!(a.time, 0.5);
        assert!(!a.paused);
    }
    #[test]
    fn optional_limit_leaves_once_and_ping_pong_unchanged() {
        for mode in [LoopMode::Once, LoopMode::PingPong] {
            let mut a = action();
            let mut b = action();
            a.loop_mode = mode;
            b.loop_mode = mode;
            b.set_loop_limit(Some(1));
            a.update(3.25);
            b.update(3.25);
            assert_eq!(
                (a.time, a.paused, a.playback_phase()),
                (b.time, b.paused, b.playback_phase())
            );
        }
    }

    #[test]
    fn named_actions_share_clip_but_keep_independent_clocks() {
        let mut mixer = crate::mixer::AnimationMixer::new();
        let a = action();
        let clip = a.clip().clone();
        let full = mixer.add_action(a);
        let upper = mixer.add_action_named("upper".into(), AnimationAction::new(clip.clone()));
        assert_ne!(full, upper);
        mixer.action("clock").unwrap().set_time(0.2);
        mixer.action("upper").unwrap().set_time(0.7);
        assert_eq!(mixer.get_action("clock").unwrap().time, 0.2);
        assert_eq!(mixer.get_action("upper").unwrap().time, 0.7);
        assert!(Arc::ptr_eq(
            mixer.get_action("upper").unwrap().clip(),
            &clip
        ));
    }
}
