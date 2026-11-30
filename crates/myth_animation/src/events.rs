//! Events sampled from the same playback interval as an animation pose.
//!
//! Mixers collect events automatically. Custom evaluators can call
//! [`sample_animation_events`] with their actual (unwrapped) playback times,
//! without introducing a second timer. Sampling reports presentation markers;
//! consumers decide what those markers mean.

// Exact half-open interval boundaries avoid losing or duplicating markers in
// adjacent samples. Epsilon comparisons would change that contract.
#![allow(clippy::float_cmp)]

use std::{cmp::Ordering, collections::BinaryHeap};

use crate::{ActionHandle, FrameCrossingStep, LoopMode};
use smallvec::SmallVec;

/// Maximum number of markers delivered by an animation sampler call or mixer update.
pub const MAX_ANIMATION_EVENTS_PER_UPDATE: usize = 256;

/// Sample a `FrameCrossings` action's real update. Boundaries are left-closed
/// for forward playback and right-closed for reverse playback. A crossing emits
/// at most one tail/head pair, even when a long update traversed several cycles.
/// The completion update includes remaining markers. Later updates fire none.
/// At most [`MAX_ANIMATION_EVENTS_PER_UPDATE`] markers are appended per call.
/// Callers consume each step once (using its update index and playback instance).
pub fn sample_frame_crossing_events(
    events: &[AnimationEvent],
    clip_name: &str,
    step: FrameCrossingStep,
    context: EventContext,
    out: &mut Vec<FiredEvent>,
) {
    sample_frame_crossing_events_with_status(events, clip_name, step, context, out);
}

/// Like [`sample_frame_crossing_events`], returning `true` if markers were dropped.
pub fn sample_frame_crossing_events_with_status(
    events: &[AnimationEvent],
    clip_name: &str,
    step: FrameCrossingStep,
    context: EventContext,
    out: &mut Vec<FiredEvent>,
) -> bool {
    sample_frame_crossing_events_with_limit(
        events,
        clip_name,
        step,
        context,
        out,
        MAX_ANIMATION_EVENTS_PER_UPDATE,
    )
}

pub(crate) fn sample_frame_crossing_events_with_limit(
    events: &[AnimationEvent],
    clip_name: &str,
    step: FrameCrossingStep,
    context: EventContext,
    out: &mut Vec<FiredEvent>,
    limit: usize,
) -> bool {
    if !step.previous.is_finite()
        || !step.current.is_finite()
        || (step.finished && !step.just_completed)
    {
        return false;
    }
    let looping = step.just_completed && !step.finished;
    let in_tail = |t: f32| {
        if step.reverse {
            t <= step.previous && (looping || step.finished || t > step.current)
        } else {
            t >= step.previous && (looping || step.finished || t < step.current)
        }
    };
    let in_head = |t: f32| {
        looping
            && (if step.reverse {
                t > step.current
            } else {
                t < step.current
            })
    };
    let mut eligible = events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.time.is_finite() && (in_tail(e.time) || in_head(e.time)));
    if limit == 0 {
        return eligible.next().is_some();
    }
    let mut ordered: SmallVec<[_; 8]> = eligible.collect();
    ordered.sort_unstable_by(|a, b| a.1.time.total_cmp(&b.1.time).then(a.0.cmp(&b.0)));
    if step.reverse {
        ordered.reverse();
    }
    let tail = ordered.iter().filter(|(_, event)| in_tail(event.time));
    let head = ordered.iter().filter(|(_, event)| in_head(event.time));
    for (count, &(event_index, event)) in tail.chain(head).enumerate() {
        if count == limit {
            return true;
        }
        out.push(FiredEvent {
            name: event.name.clone(),
            clip_name: clip_name.to_owned(),
            event_index,
            time: event.time,
            playback_time: f64::from(event.time),
            context,
        });
    }
    false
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

/// Appends crossed markers in playback order, including repeated loops, up to
/// [`MAX_ANIMATION_EVENTS_PER_UPDATE`]. Excess markers are dropped.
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
    sample_animation_events_with_status(events, clip_name, interval, context, out);
}

/// Like [`sample_animation_events`], returning `true` if markers were dropped.
pub fn sample_animation_events_with_status(
    events: &[AnimationEvent],
    clip_name: &str,
    interval: EventInterval,
    context: EventContext,
    out: &mut Vec<FiredEvent>,
) -> bool {
    sample_animation_events_with_limit(
        events,
        clip_name,
        interval,
        context,
        out,
        MAX_ANIMATION_EVENTS_PER_UPDATE,
    )
}

pub(crate) fn sample_animation_events_with_limit(
    events: &[AnimationEvent],
    clip_name: &str,
    interval: EventInterval,
    context: EventContext,
    out: &mut Vec<FiredEvent>,
    limit: usize,
) -> bool {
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
        return false;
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
    let period = if loop_mode == LoopMode::PingPong {
        2.0 * duration
    } else {
        duration
    };
    let mut pending = SmallVec::<[Occurrence; 8]>::new();
    let mut truncated = false;
    let mut repeated = |event_index: usize, at: f64, offset: f64| {
        let previous_cycle = (previous - offset) / period;
        let current_cycle = (current - offset) / period;
        let (cycle, end, increment) = if forward {
            (previous_cycle.ceil(), current_cycle.floor(), 1.0)
        } else {
            (previous_cycle.floor(), current_cycle.ceil(), -1.0)
        };
        if (end - cycle) * increment < 0.0 {
            return None;
        }
        if !cycle.is_finite() || !end.is_finite() {
            // The interval traverses more cycles than f64 can index.
            truncated = true;
            if !cycle.is_finite() {
                return None;
            }
        }
        let mut cycles = RepeatedCycles {
            cycle,
            end,
            increment,
            period,
            offset,
        };
        let eligible = |time| crosses(time) && (time != previous || at == start_pose);
        let mut playback_time = cycles.playback_time();
        if !eligible(playback_time) {
            if !cycles.advance(&mut truncated) {
                return None;
            }
            playback_time = cycles.playback_time();
            if !eligible(playback_time) {
                truncated |= playback_time == previous && cycles.has_next();
                return None;
            }
        }
        Some(Occurrence::new(
            event_index,
            playback_time,
            forward,
            Some(cycles),
        ))
    };
    if loop_mode == LoopMode::Once {
        for (event_index, event) in events.iter().enumerate() {
            let at = f64::from(event.time);
            if (0.0..=duration).contains(&at) && crosses(at) {
                if limit == 0 {
                    return true;
                }
                pending.push(Occurrence::new(event_index, at, forward, None));
            }
        }
    } else {
        for (event_index, event) in events.iter().enumerate() {
            let at = f64::from(event.time);
            if !(0.0..=duration).contains(&at) {
                continue;
            }
            if let Some(occurrence) = repeated(event_index, at, at) {
                if limit == 0 {
                    return true;
                }
                pending.push(occurrence);
            }
            if loop_mode == LoopMode::PingPong
                && at > 0.0
                && at < duration
                && let Some(occurrence) = repeated(event_index, at, period - at)
            {
                if limit == 0 {
                    return true;
                }
                pending.push(occurrence);
            }
        }
    }
    let mut emit = |occurrence: &Occurrence| {
        let event = &events[occurrence.event_index];
        out.push(FiredEvent {
            name: event.name.clone(),
            clip_name: clip_name.to_owned(),
            event_index: occurrence.event_index,
            time: event.time,
            playback_time: occurrence.playback_time,
            context,
        });
    };

    // Ordinary updates without repeats sort only the marker occurrences they crossed.
    if !pending.iter().any(Occurrence::can_advance) {
        pending.sort_unstable_by(|a, b| b.cmp(a));
        pending.iter().take(limit).for_each(emit);
        return truncated || pending.len() > limit;
    }

    // Merge the ordered occurrence streams lazily, regardless of how many
    // cycles elapsed. Only the markers to deliver are cloned.
    let mut pending = BinaryHeap::from(pending.into_vec());
    for _ in 0..limit {
        let Some(mut occurrence) = pending.pop() else {
            return truncated;
        };
        emit(&occurrence);
        if occurrence.advance(&mut truncated, &crosses) {
            pending.push(occurrence);
        }
    }
    truncated || !pending.is_empty()
}

#[derive(Clone, Copy)]
struct RepeatedCycles {
    cycle: f64,
    end: f64,
    increment: f64,
    period: f64,
    offset: f64,
}

impl RepeatedCycles {
    fn playback_time(&self) -> f64 {
        // Preserve the zero sign from ascending cycle enumeration for marker ordering.
        let cycle = if self.increment < 0.0 && self.cycle == 0.0 {
            if self.end == 0.0 { self.end } else { 0.0 }
        } else {
            self.cycle
        };
        cycle * self.period + self.offset
    }

    fn has_next(&self) -> bool {
        self.cycle != self.end
    }

    fn advance(&mut self, truncated: &mut bool) -> bool {
        if !self.has_next() {
            return false;
        }
        let next = self.cycle + self.increment;
        if next == self.cycle {
            // At extreme clocks adjacent cycle indices can alias in f64.
            *truncated = true;
            return false;
        }
        if (self.end - next) * self.increment < 0.0 {
            return false;
        }
        self.cycle = next;
        true
    }
}

struct Occurrence {
    event_index: usize,
    playback_time: f64,
    // The heap pops the greatest element, so negate the phase going forward.
    priority: f64,
    cycles: Option<RepeatedCycles>,
}

impl Occurrence {
    fn new(
        event_index: usize,
        playback_time: f64,
        forward: bool,
        cycles: Option<RepeatedCycles>,
    ) -> Self {
        Self {
            event_index,
            playback_time,
            priority: if forward {
                -playback_time
            } else {
                playback_time
            },
            cycles,
        }
    }

    fn can_advance(&self) -> bool {
        self.cycles.is_some_and(|cycles| cycles.has_next())
    }

    fn advance(&mut self, truncated: &mut bool, crosses: &impl Fn(f64) -> bool) -> bool {
        if let Some(cycles) = &mut self.cycles
            && cycles.advance(truncated)
        {
            let time = cycles.playback_time();
            if crosses(time) {
                self.playback_time = time;
                self.priority = if cycles.increment > 0.0 { -time } else { time };
                return true;
            }
        }
        false
    }
}

impl Eq for Occurrence {}

impl PartialEq for Occurrence {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl PartialOrd for Occurrence {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Occurrence {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.event_index.cmp(&self.event_index))
    }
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
    events_truncated: bool,
}

impl EventCursor {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn seek(&mut self, context: EventContext, time: f64) {
        self.last = Some((context, time));
        self.include_start = false;
        self.events_truncated = false;
    }

    pub fn begin(&mut self, context: EventContext, time: f64) {
        self.seek(context, time);
        self.include_start = true;
    }

    /// Whether the last sample dropped markers. The cursor still advanced to the sample time.
    #[must_use]
    pub fn events_truncated(&self) -> bool {
        self.events_truncated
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
            self.events_truncated = sample_animation_events_with_status(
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
            self.events_truncated = false;
        }
        self.last = Some((context, time));
    }
}
