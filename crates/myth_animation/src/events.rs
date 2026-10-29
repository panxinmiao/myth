//! Events sampled from the same playback interval as an animation pose.
//!
//! Mixers collect events automatically. Custom evaluators can call
//! [`sample_animation_events`] with their actual (unwrapped) playback times,
//! without introducing a second timer. Sampling reports presentation markers;
//! consumers decide what those markers mean.

// Exact half-open interval boundaries avoid losing or duplicating markers in
// adjacent samples. Epsilon comparisons would change that contract.
#![allow(clippy::float_cmp)]

use crate::{ActionHandle, FrameCrossingStep, LoopMode};

/// Sample a `FrameCrossings` action's real update. Boundaries are left-closed
/// for forward playback and right-closed for reverse playback. A crossing emits
/// at most one tail/head pair, even when a long update traversed several cycles.
/// On the completion update all remaining markers fire; later updates fire none.
/// Callers consume each step once (using its update index and playback instance).
pub fn sample_frame_crossing_events(
    events: &[AnimationEvent],
    clip_name: &str,
    step: FrameCrossingStep,
    context: EventContext,
    out: &mut Vec<FiredEvent>,
) {
    if !step.previous.is_finite()
        || !step.current.is_finite()
        || (step.finished && !step.just_completed)
    {
        return;
    }
    let mut ordered: Vec<_> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.time.is_finite())
        .collect();
    ordered.sort_by(|a, b| a.1.time.total_cmp(&b.1.time).then(a.0.cmp(&b.0)));
    if step.reverse {
        ordered.reverse();
    }
    let looping = step.just_completed && !step.finished;
    let mut emit = |predicate: &dyn Fn(f32) -> bool| {
        for &(event_index, event) in &ordered {
            if predicate(event.time) {
                out.push(FiredEvent {
                    name: event.name.clone(),
                    clip_name: clip_name.to_owned(),
                    event_index,
                    time: event.time,
                    playback_time: f64::from(event.time),
                    context,
                });
            }
        }
    };
    match (step.reverse, looping) {
        (false, false) => emit(&|t| t >= step.previous && (step.finished || t < step.current)),
        (true, false) => emit(&|t| t <= step.previous && (step.finished || t > step.current)),
        (false, true) => {
            emit(&|t| t >= step.previous);
            emit(&|t| t < step.current);
        }
        (true, true) => {
            emit(&|t| t <= step.previous);
            emit(&|t| t > step.current);
        }
    }
}

/// A single animation event defined at a specific time within a clip.
#[derive(Debug, Clone)]
pub struct AnimationEvent {
    /// Time (in seconds) within the clip at which this event fires.
    pub time: f32,
    /// User-defined event identifier.
    pub name: String,
}

impl AnimationEvent {
    #[must_use]
    pub fn new(time: f32, name: impl Into<String>) -> Self {
        Self {
            time,
            name: name.into(),
        }
    }
}

/// Consumer-owned playback identity. Action handles are scoped to one mixer.
/// Custom evaluators may leave `action` empty and supply their own instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EventContext {
    pub action: Option<ActionHandle>,
    pub layer: u32,
    /// Changes when an action is restarted, rather than on a loop boundary.
    pub instance: u64,
}

/// The interval actually traversed by a pose evaluator.
///
/// `previous` and `current` are **unwrapped** seconds. In `PingPong` mode they
/// describe a phase whose period is twice `duration`, not the reflected pose
/// time. This preserves complete loops and turnarounds even in long frames.
/// Normally the previous endpoint is excluded and the current one included.
/// Set `include_start` only for the first interval of a new playback to include
/// a marker at its starting time. Paused/zero-length intervals never emit.
#[derive(Debug, Clone, Copy)]
pub struct EventInterval {
    pub previous: f64,
    pub current: f64,
    pub duration: f32,
    pub loop_mode: LoopMode,
    pub include_start: bool,
}

/// A crossed marker, including the source marker's index. Adapters can retain
/// source-specific payloads outside the engine and look them up by this index.
#[derive(Debug, Clone)]
pub struct FiredEvent {
    /// The event identifier from the clip.
    pub name: String,
    /// The clip name that produced this event.
    pub clip_name: String,
    pub event_index: usize,
    /// Authored position in the clip, in seconds.
    pub time: f32,
    /// Unwrapped playback phase at which this occurrence was crossed.
    pub playback_time: f64,
    pub context: EventContext,
}

/// Appends every crossed marker, in playback order (including repeated loops).
/// Invalid times and markers outside the clip are ignored. This function does
/// not advance animation, choose a blend layer, or decide whether a muted layer
/// should emit; the evaluator supplies only intervals it intends to expose.
pub fn sample_animation_events(
    events: &[AnimationEvent],
    clip_name: &str,
    interval: EventInterval,
    context: EventContext,
    out: &mut Vec<FiredEvent>,
) {
    let EventInterval {
        previous,
        current,
        duration,
        loop_mode,
        include_start,
    } = interval;
    if !previous.is_finite()
        || !current.is_finite()
        || !duration.is_finite()
        || duration <= 0.0
        || previous == current
    {
        return;
    }
    let duration = f64::from(duration);
    let forward = current > previous;
    let start_pose = match loop_mode {
        LoopMode::Once => previous,
        LoopMode::Loop => previous.rem_euclid(duration),
        LoopMode::PingPong => {
            let phase = previous.rem_euclid(2.0 * duration);
            if phase <= duration {
                phase
            } else {
                2.0 * duration - phase
            }
        }
    };
    let crosses = |at: f64| {
        if forward {
            (at > previous || (include_start && at == previous)) && at <= current
        } else {
            (at < previous || (include_start && at == previous)) && at >= current
        }
    };
    let first = out.len();
    for (event_index, event) in events.iter().enumerate() {
        let at = f64::from(event.time);
        if !at.is_finite() || !(0.0..=duration).contains(&at) {
            continue;
        }
        let mut emit = |playback_time: f64| {
            // A newly started loop at zero has no preceding cycle's end.
            if playback_time == previous && at != start_pose {
                return;
            }
            if crosses(playback_time) {
                out.push(FiredEvent {
                    name: event.name.clone(),
                    clip_name: clip_name.to_owned(),
                    event_index,
                    time: event.time,
                    playback_time,
                    context,
                });
            }
        };
        if loop_mode == LoopMode::Once {
            emit(at);
            continue;
        }
        let period = if loop_mode == LoopMode::PingPong {
            2.0 * duration
        } else {
            duration
        };
        let low = previous.min(current);
        let high = previous.max(current);
        let mut repeated = |offset: f64| {
            let mut cycle = ((low - offset) / period).ceil();
            let last = ((high - offset) / period).floor();
            while cycle <= last {
                emit(cycle * period + offset);
                let next = cycle + 1.0;
                // Avoid an infinite loop beyond the integer precision of f64.
                if next == cycle {
                    break;
                }
                cycle = next;
            }
        };
        repeated(at);
        if loop_mode == LoopMode::PingPong && at > 0.0 && at < duration {
            repeated(period - at);
        }
    }
    out[first..].sort_by(|a, b| {
        let order = a.playback_time.total_cmp(&b.playback_time);
        (if forward { order } else { order.reverse() })
            .then_with(|| a.event_index.cmp(&b.event_index))
    });
}

/// Optional cursor for evaluators that expose an absolute playback clock.
/// A first sample or changed context establishes a baseline without emitting.
/// Call `begin` to deliberately include a new playback's starting marker, or
/// `seek` after a discontinuous seek to avoid replaying the skipped interval.
/// Use a distinct cursor or context for each clip/playback stream.
#[derive(Debug, Clone, Default)]
pub struct EventCursor {
    last: Option<(EventContext, f64)>,
    include_start: bool,
}

impl EventCursor {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn seek(&mut self, context: EventContext, time: f64) {
        self.last = Some((context, time));
        self.include_start = false;
    }

    pub fn begin(&mut self, context: EventContext, time: f64) {
        self.seek(context, time);
        self.include_start = true;
    }

    pub fn sample(
        &mut self,
        events: &[AnimationEvent],
        clip_name: &str,
        time: f64,
        duration: f32,
        loop_mode: LoopMode,
        context: EventContext,
        out: &mut Vec<FiredEvent>,
    ) {
        if let Some((last_context, previous)) = self.last
            && last_context == context
        {
            sample_animation_events(
                events,
                clip_name,
                EventInterval {
                    previous,
                    current: time,
                    duration,
                    loop_mode,
                    include_start: self.include_start,
                },
                context,
                out,
            );
            if time != previous {
                self.include_start = false;
            }
        } else {
            self.include_start = false;
        }
        self.last = Some((context, time));
    }
}
