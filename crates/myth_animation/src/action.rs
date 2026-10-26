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

    /// Unwrapped start/end phase for the next update, shared by pose and events.
    pub(crate) fn playback_interval(&self, dt: f32) -> (f64, f64) {
        let duration = f64::from(self.clip.duration);
        let previous = if let Some((sampled_time, phase)) = self.playback_phase
            && sampled_time.to_bits() == self.time.to_bits()
        {
            phase
        } else if self.loop_mode == LoopMode::PingPong && self.ping_pong_reverse {
            2.0 * duration - f64::from(self.time)
        } else {
            f64::from(self.time)
        };
        (
            previous,
            previous + f64::from(dt) * f64::from(self.time_scale),
        )
    }

    #[inline]
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.time >= self.clip.duration
    }

    pub(crate) fn reset_event_phase(&mut self) {
        self.playback_phase = None;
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
                // Standard loop: modulo
                self.time = current.rem_euclid(f64::from(duration)) as f32;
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
