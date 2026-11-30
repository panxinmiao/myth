use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::{SlotMap, new_key_type};

use crate::action::AnimationAction;
use crate::binding::{Rig, TargetPath};
use crate::blending::{BlendEntry, FrameBlendState};
use crate::clip::TrackData;
use crate::events::{
    EventContext, EventInterval, FiredEvent, MAX_ANIMATION_EVENTS_PER_UPDATE,
    sample_animation_events_with_limit, sample_frame_crossing_events_with_limit,
};
use crate::target::AnimationTarget;
use myth_core::NodeHandle;

const ANIMATED_TRANSLATION: u8 = 1 << 0;
const ANIMATED_ROTATION: u8 = 1 << 1;
const ANIMATED_SCALE: u8 = 1 << 2;

/// Properties exclusively owned by a scene sequence while it is active.
pub type AnimationMask = FxHashSet<(NodeHandle, TargetPath)>;

new_key_type! {
    pub struct ActionHandle;
}

/// Manages playback and blending of multiple animation actions.
///
/// The mixer drives time advancement for all active actions, accumulates
/// sampled animation data into per-node blend buffers, and applies the
/// final blended result to scene nodes once per frame.
///
/// # Rest Pose & State Restoration
///
/// The mixer tracks which nodes were animated in the previous frame. When
/// a node loses all animation influence (e.g. an action is stopped), it is
/// automatically restored to its rest pose.
///
/// # Blending
///
/// When multiple actions are active simultaneously, their contributions
/// are combined using weight-based accumulation.
/// If the total accumulated weight for a property is less than 1.0, the
/// rest pose value fills the remainder.
///
/// # Events
///
/// Animation events fired during the frame are collected and can be
/// consumed via [`drain_events`](Self::drain_events).
/// The mixer delivers up to [`MAX_ANIMATION_EVENTS_PER_UPDATE`] markers in
/// active action order. See [`events_truncated`](Self::events_truncated).
pub struct AnimationMixer {
    actions: SlotMap<ActionHandle, AnimationAction>,
    name_map: FxHashMap<String, ActionHandle>,
    active_handles: Vec<ActionHandle>,

    /// Logical skeleton for this entity, providing O(1) bone-index → node-handle lookup.
    rig: Rig,

    /// Global mixer time in seconds.
    pub time: f32,
    /// Global time scale multiplier applied to all actions.
    pub time_scale: f32,

    /// Per-frame blend accumulator (reused across frames to avoid allocation).
    blend_state: FrameBlendState,
    /// Events fired during the most recent update.
    fired_events: Vec<FiredEvent>,
    events_truncated: bool,
    /// Node handles and transform properties animated in the previous frame.
    /// Used for exact rest-pose restoration when one influence is lost.
    animated_last_frame: Vec<(NodeHandle, u8)>,

    // Temporary buffer for blended morph weights during application phase.
    morph_buffer: crate::values::MorphWeightData,

    pub enabled: bool,
    pose_evaluation_enabled: bool,
}

impl Default for AnimationMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimationMixer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            actions: SlotMap::with_key(),
            name_map: FxHashMap::default(),
            active_handles: Vec::new(),
            rig: Rig {
                bones: Vec::new(),
                bone_paths: Vec::new(),
            },
            time: 0.0,
            time_scale: 1.0,
            blend_state: FrameBlendState::new(),
            fired_events: Vec::new(),
            events_truncated: false,
            animated_last_frame: Vec::new(),
            morph_buffer: crate::values::MorphWeightData::default(),
            enabled: true,
            pose_evaluation_enabled: true,
        }
    }

    /// Sets the logical skeleton used for bone-index → node-handle lookup.
    pub fn set_rig(&mut self, rig: Rig) {
        self.rig = rig;
    }

    /// Returns a read-only reference to the mixer's rig.
    #[must_use]
    pub fn rig(&self) -> &Rig {
        &self.rig
    }

    /// Controls pose sampling and target writes independently of playback.
    ///
    /// When disabled, active action clocks and events continue advancing, while
    /// the last applied pose remains untouched. Re-enabling evaluates the current
    /// action times on the next update, including any pending rest restoration.
    /// This does not change [`Self::enabled`] or the actions' playback flags.
    pub fn set_pose_evaluation_enabled(&mut self, enabled: bool) {
        self.pose_evaluation_enabled = enabled;
    }

    #[must_use]
    pub fn pose_evaluation_enabled(&self) -> bool {
        self.pose_evaluation_enabled
    }

    /// Returns a list of all registered animation clip names.
    #[must_use]
    pub fn list_animations(&self) -> Vec<String> {
        self.name_map.keys().cloned().collect()
    }

    /// Registers an action and returns its handle.
    pub fn add_action(&mut self, action: AnimationAction) -> ActionHandle {
        let name = action.clip().name.clone();
        self.add_action_named(name, action)
    }

    /// Register an independently controlled action sharing another action's
    /// immutable clip. The alias affects lookup, never clip data or events.
    pub fn add_action_named(&mut self, name: String, action: AnimationAction) -> ActionHandle {
        let handle = self.actions.insert(action);
        self.name_map.insert(name, handle);
        handle
    }

    /// Read-only access to an action by clip name.
    #[must_use]
    pub fn get_action(&self, name: &str) -> Option<&AnimationAction> {
        let handle = *self.name_map.get(name)?;
        self.actions.get(handle)
    }

    /// Read-only access to an action by handle.
    #[must_use]
    pub fn get_action_by_handle(&self, handle: ActionHandle) -> Option<&AnimationAction> {
        self.actions.get(handle)
    }

    /// Enumerates registered authored actions, including disabled actions.
    /// Runtime handles identify entries only within this mixer.
    pub fn actions(&self) -> impl Iterator<Item = (ActionHandle, &AnimationAction)> {
        self.actions.iter()
    }

    /// Actions in the playback set, including paused or completed members.
    /// Registration alone does not make an action part of this set.
    pub fn playing_actions(&self) -> impl Iterator<Item = (ActionHandle, &AnimationAction)> {
        self.active_handles.iter().filter_map(|&handle| {
            let action = self.actions.get(handle)?;
            action.enabled.then_some((handle, action))
        })
    }

    /// Returns a chainable control wrapper for the named action.
    pub fn action(&mut self, name: &str) -> Option<ActionControl<'_>> {
        let handle = *self.name_map.get(name)?;
        Some(ActionControl {
            mixer: self,
            handle,
        })
    }

    /// Returns a control wrapper for the first registered action.
    pub fn any_action(&mut self) -> Option<ActionControl<'_>> {
        if let Some((handle, _)) = self.actions.iter().next() {
            Some(ActionControl {
                mixer: self,
                handle,
            })
        } else {
            None
        }
    }

    /// Returns a control wrapper for an existing handle.
    pub fn get_control(&mut self, handle: ActionHandle) -> Option<ActionControl<'_>> {
        if self.actions.contains_key(handle) {
            Some(ActionControl {
                mixer: self,
                handle,
            })
        } else {
            None
        }
    }

    pub fn get_control_by_name(&mut self, name: &str) -> Option<ActionControl<'_>> {
        let handle = *self.name_map.get(name)?;
        self.get_control(handle)
    }

    /// Plays the named animation, adding it to the active set.
    pub fn play(&mut self, name: &str) {
        if let Some(&handle) = self.name_map.get(name) {
            if !self.active_handles.contains(&handle) {
                self.active_handles.push(handle);
            }
            if let Some(action) = self.actions.get_mut(handle) {
                action.enabled = true;
                action.weight = 1.0;
                action.paused = false;
            }
        } else {
            log::warn!("Animation not found: {name}");
        }
    }

    /// Stops the named animation and removes it from the active set.
    pub fn stop(&mut self, name: &str) {
        if let Some(&handle) = self.name_map.get(name) {
            if let Some(action) = self.actions.get_mut(handle) {
                action.stop();
            }
            self.active_handles.retain(|&h| h != handle);
        }
    }

    /// Stops all active animations.
    pub fn stop_all(&mut self) {
        for handle in &self.active_handles {
            if let Some(action) = self.actions.get_mut(*handle) {
                action.stop();
            }
        }
        self.active_handles.clear();
    }

    /// Drains all events fired during the most recent update.
    pub fn drain_events(&mut self) -> Vec<FiredEvent> {
        std::mem::take(&mut self.fired_events)
    }

    /// Returns a read-only slice of events fired during the most recent update.
    #[must_use]
    pub fn events(&self) -> &[FiredEvent] {
        &self.fired_events
    }

    /// Whether markers were dropped during the most recent update.
    /// This flag survives draining. Dropped markers are never replayed.
    #[must_use]
    pub fn events_truncated(&self) -> bool {
        self.events_truncated
    }

    /// Advances all active actions and applies blended results to the target.
    ///
    /// This is the core per-frame entry point. The update proceeds in four phases:
    ///
    /// 1. **Time advancement**: Each active action's time is advanced. Animation
    ///    events that fall within the `[t_prev, t_curr]` window are collected.
    /// 2. **Sampling & accumulation**: Active actions sample their tracks and
    ///    accumulate weighted results into the blend buffer. Track-to-node
    ///    mapping uses [`crate::binding::ClipBinding`] + [`Rig`] for O(1) lookup.
    /// 3. **Restoration**: Properties animated last frame but absent from this
    ///    frame's blend are reset once to their rest pose.
    /// 4. **Application**: Blended values are mixed with the rest pose and
    ///    written to scene nodes.
    pub fn update(&mut self, dt: f32, target: &mut dyn AnimationTarget) {
        self.update_masked(dt, target, &AnimationMask::default());
    }

    /// Advance ordinary actions, excluding properties owned by another evaluator.
    /// Exclusion also applies to rest-pose restoration, so a relinquishing mixer
    /// cannot overwrite a sequence pose. No action playback flags are changed.
    pub fn update_masked(
        &mut self,
        dt: f32,
        target: &mut dyn AnimationTarget,
        excluded: &AnimationMask,
    ) {
        if self.sample(dt, excluded) {
            self.apply_sample(target, excluded);
        }
    }

    #[cfg(all(feature = "parallel_animation", not(target_arch = "wasm32")))]
    pub(crate) fn pose_track_count(&self, dt: f32) -> usize {
        if !self.enabled || !self.pose_evaluation_enabled || !(dt * self.time_scale).is_finite() {
            return 0;
        }
        self.active_handles
            .iter()
            .filter_map(|&handle| self.actions.get(handle))
            .filter(|action| action.enabled && action.weight > 0.0)
            .map(|action| action.clip_binding.bindings.len())
            .sum()
    }

    // Clocks, events, track cursors and blend buffers belong to this mixer.
    // An early exit must leave its last applied pose and restoration set intact.
    pub(crate) fn sample(&mut self, dt: f32, excluded: &AnimationMask) -> bool {
        self.fired_events.clear();
        self.events_truncated = false;
        if !self.enabled {
            return false;
        }

        let dt = dt * self.time_scale;
        if !dt.is_finite() {
            return false;
        }
        self.time += dt;

        // Phase 1: Advance time and collect events
        for &handle in &self.active_handles {
            if let Some(action) = self.actions.get_mut(handle) {
                let running = action.is_active();
                let emit = running && action.weight > 0.0;
                let (previous, current) = action.playback_interval(dt);
                let include_start = action.event_start_pending;
                action.update(dt);
                if previous.total_cmp(&current).is_ne() && running {
                    action.event_start_pending = false;
                }

                let remaining = MAX_ANIMATION_EVENTS_PER_UPDATE - self.fired_events.len();
                if !emit || (remaining == 0 && self.events_truncated) {
                    continue;
                }

                // Muted source actions must not emit e.g. walking footsteps
                // while the sequence is holding an idle pose. Their cursors
                // remain independent and unrelated actions keep their events.
                if !excluded.is_empty()
                    && action.clip_binding.bindings.iter().all(|binding| {
                        excluded.contains(&(self.rig.bones[binding.bone_index], binding.target))
                    })
                {
                    continue;
                }

                let clip = action.clip();
                let context = EventContext {
                    action: Some(handle),
                    layer: action.event_layer,
                    instance: action.playback_instance,
                };
                if let Some(step) = action.frame_crossing_step() {
                    self.events_truncated |= sample_frame_crossing_events_with_limit(
                        &clip.events,
                        &clip.name,
                        step,
                        context,
                        &mut self.fired_events,
                        remaining,
                    );
                    continue;
                }
                self.events_truncated |= sample_animation_events_with_limit(
                    &clip.events,
                    &clip.name,
                    EventInterval {
                        previous,
                        current,
                        duration: clip.duration,
                        loop_mode: action.loop_mode,
                        include_start,
                    },
                    context,
                    &mut self.fired_events,
                    remaining,
                );
            }
        }

        if !self.pose_evaluation_enabled {
            // Keep the last applied property set: an action may stop while
            // evaluation is parked, and must restore those properties on resume.
            return false;
        }
        self.blend_state.clear();

        // Phase 2: Sample tracks and accumulate into blend buffer (O(1) per track)
        for &handle in &self.active_handles {
            let action = match self.actions.get_mut(handle) {
                // Pausing freezes time; the current pose still contributes.
                // Removing it would restore the rest pose on the next update.
                Some(a) if a.enabled && a.weight > 0.0 => a,
                _ => continue,
            };

            let AnimationAction {
                clip,
                track_cursors,
                clip_binding,
                time,
                weight,
                ..
            } = action;

            for tb in &clip_binding.bindings {
                let track = &clip.tracks[tb.track_index];
                let cursor = &mut track_cursors[tb.track_index];
                let node_handle = self.rig.bones[tb.bone_index];
                if excluded.contains(&(node_handle, tb.target)) {
                    continue;
                }

                match (&track.data, tb.target) {
                    (TrackData::Vector3(t), TargetPath::Translation) => {
                        let val = t.sample_with_cursor(*time, cursor);
                        self.blend_state
                            .accumulate_translation(node_handle, val, *weight);
                    }
                    (TrackData::Vector3(t), TargetPath::Scale) => {
                        let val = t.sample_with_cursor(*time, cursor);
                        self.blend_state.accumulate_scale(node_handle, val, *weight);
                    }
                    (TrackData::Quaternion(t), TargetPath::Rotation) => {
                        let val = t.sample_with_cursor(*time, cursor);
                        self.blend_state
                            .accumulate_rotation(node_handle, val, *weight);
                    }
                    (TrackData::MorphWeights(t), TargetPath::Weights) => {
                        t.sample_with_cursor_into(*time, cursor, &mut self.morph_buffer);
                        self.blend_state.accumulate_morph_weights(
                            node_handle,
                            &self.morph_buffer,
                            *weight,
                        );
                    }
                    _ => {}
                }
            }
        }

        true
    }

    pub(crate) fn apply_sample(
        &mut self,
        target: &mut dyn AnimationTarget,
        excluded: &AnimationMask,
    ) {
        // Restore only properties which lost all animation influence. The old
        // restore-everything/apply-everything sequence manufactured two Scene
        // mutations per animated node even for a paused or constant pose.
        for &(node_handle, previous_properties) in &self.animated_last_frame {
            let missing_translation = previous_properties & ANIMATED_TRANSLATION != 0
                && !excluded.contains(&(node_handle, TargetPath::Translation))
                && !self
                    .blend_state
                    .has_contribution(node_handle, TargetPath::Translation);
            let missing_rotation = previous_properties & ANIMATED_ROTATION != 0
                && !excluded.contains(&(node_handle, TargetPath::Rotation))
                && !self
                    .blend_state
                    .has_contribution(node_handle, TargetPath::Rotation);
            let missing_scale = previous_properties & ANIMATED_SCALE != 0
                && !excluded.contains(&(node_handle, TargetPath::Scale))
                && !self
                    .blend_state
                    .has_contribution(node_handle, TargetPath::Scale);
            if (missing_translation || missing_rotation || missing_scale)
                && let Some(rest) = target.rest_transform(node_handle)
            {
                if missing_translation {
                    target.set_node_position(node_handle, rest.position);
                }
                if missing_rotation {
                    target.set_node_rotation(node_handle, rest.rotation);
                }
                if missing_scale {
                    target.set_node_scale(node_handle, rest.scale);
                }
                target.mark_node_dirty(node_handle);
            }
        }
        self.animated_last_frame.clear();

        // Phase 3: Apply blended results to scene nodes using rest pose as base
        for (&node_handle, props) in self.blend_state.iter_nodes() {
            let rest_transform = target.rest_transform(node_handle).unwrap_or_default();
            let mut animated_transform_properties = 0;

            for (t, entry) in props {
                match (t, entry) {
                    (TargetPath::Translation, BlendEntry::Translation { value, weight }) => {
                        animated_transform_properties |= ANIMATED_TRANSLATION;
                        if *weight < 1.0 {
                            target.set_node_position(
                                node_handle,
                                rest_transform.position.lerp(*value, *weight),
                            );
                        } else {
                            target.set_node_position(node_handle, *value);
                        }
                        target.mark_node_dirty(node_handle);
                    }
                    (TargetPath::Rotation, BlendEntry::Rotation { value, weight }) => {
                        animated_transform_properties |= ANIMATED_ROTATION;
                        if *weight < 1.0 {
                            let corrected = if rest_transform.rotation.dot(*value) < 0.0 {
                                -*value
                            } else {
                                *value
                            };
                            target.set_node_rotation(
                                node_handle,
                                rest_transform.rotation.lerp(corrected, *weight).normalize(),
                            );
                        } else {
                            target.set_node_rotation(node_handle, *value);
                        }
                        target.mark_node_dirty(node_handle);
                    }
                    (TargetPath::Scale, BlendEntry::Scale { value, weight }) => {
                        animated_transform_properties |= ANIMATED_SCALE;
                        if *weight < 1.0 {
                            target.set_node_scale(
                                node_handle,
                                rest_transform.scale.lerp(*value, *weight),
                            );
                        } else {
                            target.set_node_scale(node_handle, *value);
                        }
                        target.mark_node_dirty(node_handle);
                    }
                    (
                        TargetPath::Weights,
                        BlendEntry::MorphWeights {
                            weights,
                            total_weight,
                        },
                    ) => {
                        apply_morph_weights(target, node_handle, weights, *total_weight);
                    }
                    _ => {}
                }
            }
            if animated_transform_properties != 0 {
                self.animated_last_frame
                    .push((node_handle, animated_transform_properties));
            }
        }
    }
}

/// Applies blended morph weights to the target, mixing with the rest pose
/// when the total accumulated weight is below 1.0.
fn apply_morph_weights(
    target: &mut dyn AnimationTarget,
    node: NodeHandle,
    weights: &[f32],
    total_weight: f32,
) {
    let dst = target.morph_weights_mut(node);
    if dst.len() < weights.len() {
        dst.resize(weights.len(), 0.0);
    }
    if total_weight >= 1.0 {
        dst[..weights.len()].copy_from_slice(weights);
    } else {
        for (d, &src) in dst.iter_mut().zip(weights.iter()) {
            *d = src * total_weight;
        }
    }
}

// ============================================================================
// ActionControl — chainable builder for action state manipulation
// ============================================================================

/// Chainable wrapper for mutating an action within a mixer.
///
/// Obtained from [`AnimationMixer::action`] or [`AnimationMixer::get_control`].
/// All setter methods return `self` to support method chaining.
pub struct ActionControl<'a> {
    mixer: &'a mut AnimationMixer,
    handle: ActionHandle,
}

#[allow(clippy::return_self_not_must_use)]
#[allow(clippy::must_use_candidate)]
impl ActionControl<'_> {
    /// Starts or restarts playback from the beginning.
    pub fn play(self) -> Self {
        if !self.mixer.active_handles.contains(&self.handle) {
            self.mixer.active_handles.push(self.handle);
        }
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.reset();
            action.weight = 1.0;
        }
        self
    }

    pub fn set_loop_mode(self, mode: crate::action::LoopMode) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.loop_mode = mode;
            action.ping_pong_reverse = false;
            action.reset_event_phase();
        }
        self
    }

    pub fn set_time_scale(self, scale: f32) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.time_scale = scale;
        }
        self
    }

    /// Optional finite cycle count, consumed by the action's own mixer clock.
    pub fn set_loop_limit(self, cycles: Option<u32>) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.set_loop_limit(cycles);
        }
        self
    }

    /// Opt into a completion policy without adding a second playback clock.
    pub fn set_playback_policy(self, policy: crate::PlaybackPolicy) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.set_playback_policy(policy);
        }
        self
    }

    pub fn set_weight(self, weight: f32) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.weight = weight;
        }
        self
    }

    pub fn set_time(self, time: f32) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.time = time;
            action.event_start_pending = false;
            action.reset_event_phase();
        }
        self
    }

    pub fn set_event_layer(self, layer: u32) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.event_layer = layer;
        }
        self
    }

    pub fn resume(self) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.paused = false;
        }
        self
    }

    pub fn pause(self) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.paused = true;
        }
        self
    }

    /// Stops playback and removes the action from the active set.
    pub fn stop(self) -> Self {
        if let Some(action) = self.mixer.actions.get_mut(self.handle) {
            action.enabled = false;
            action.weight = 0.0;
        }
        self.mixer.active_handles.retain(|&h| h != self.handle);
        self
    }

    /// Starts playback with a fade-in effect over the given duration.
    pub fn fade_in(self, _duration: f32) -> Self {
        // TODO: Implement gradual weight interpolation
        self.play()
    }
}

impl std::ops::Deref for ActionControl<'_> {
    type Target = AnimationAction;
    fn deref(&self) -> &Self::Target {
        self.mixer.actions.get(self.handle).unwrap()
    }
}
