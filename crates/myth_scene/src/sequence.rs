//! Deterministic scene-level animation schedules. Clips remain shared by Arc;
//! each scheduled section owns an independent playback cursor and blend weight.

use std::collections::BTreeMap;

use myth_animation::{
    ActionHandle, AnimationMask, AnimationMixer, AnimationTarget, Rig, TargetPath,
};
use myth_core::NodeHandle;

use crate::Scene;

#[derive(Debug, Clone, PartialEq)]
pub struct AnimationSequence {
    pub name: String,
    pub duration: f32,
    pub looping: bool,
    pub tracks: Vec<SequenceTrack>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SequenceTrack {
    pub id: String,
    pub name: String,
    pub player: NodeHandle,
    pub sections: Vec<SequenceSection>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SequenceSection {
    pub id: String,
    pub action: String,
    pub start: f32,
    pub end: f32,
    pub source_start: f32,
    pub source_end: Option<f32>,
    pub speed: f32,
    pub looping: bool,
    pub fade_in: f32,
    pub fade_out: f32,
}

impl SequenceSection {
    /// Section windows are half-open. A held endpoint samples just before a
    /// loop wraps, preserving the final source pose at an exact cycle boundary.
    #[must_use]
    pub fn source_time(&self, time: f32, clip_duration: f32) -> f32 {
        let end = self.source_end.unwrap_or(clip_duration);
        let span = end - self.source_start;
        let elapsed = (time.clamp(self.start, self.end) - self.start) * self.speed;
        if !self.looping || span <= 0.0 {
            return (self.source_start + elapsed).min(end);
        }
        let phase = elapsed.rem_euclid(span);
        if time >= self.end && elapsed > 0.0 && phase <= span * 1.0e-6 {
            end
        } else {
            self.source_start + phase
        }
    }

    pub fn validate_timing(&self, duration: f32, clip_duration: f32) -> Result<(), String> {
        let source_end = self.source_end.unwrap_or(clip_duration);
        if [
            self.start,
            self.end,
            self.source_start,
            source_end,
            self.speed,
            clip_duration,
            self.fade_in,
            self.fade_out,
        ]
        .iter()
        .any(|v| !v.is_finite())
            || self.start < 0.0
            || self.end <= self.start
            || self.end > duration
            || self.source_start < 0.0
            || source_end <= self.source_start
            || source_end > clip_duration
            || self.speed <= 0.0
            || self.speed > 1000.0
            || self.fade_in < 0.0
            || self.fade_out < 0.0
            || self.fade_in + self.fade_out > self.end - self.start + 1.0e-5
        {
            return Err(format!(
                "invalid timing/crop/fades for sequence section '{}'",
                self.id
            ));
        }
        Ok(())
    }
}

struct BoundSection {
    section: SequenceSection,
    handle: ActionHandle,
    clip_duration: f32,
}

pub(crate) struct SequencePlayback {
    id: String,
    definition: AnimationSequence,
    mixer: AnimationMixer,
    tracks: Vec<Vec<BoundSection>>,
    owned: AnimationMask,
    rest_morph: BTreeMap<NodeHandle, Vec<f32>>,
    morph_sums: BTreeMap<NodeHandle, f32>,
    time: f32,
    playing: bool,
}

impl SequencePlayback {
    fn compile(id: &str, definition: &AnimationSequence, scene: &Scene) -> Result<Self, String> {
        if !definition.duration.is_finite()
            || definition.duration <= 0.0
            || definition.duration > 86_400.0
            || definition.tracks.len() > 256
        {
            return Err(
                "sequence requires a finite duration in (0, 86400] and at most 256 tracks".into(),
            );
        }
        let mut mixer = AnimationMixer::new();
        let mut rig = Rig {
            bones: Vec::new(),
            bone_paths: Vec::new(),
        };
        let mut indices = BTreeMap::new();
        let mut owned = AnimationMask::default();
        let mut tracks = Vec::new();
        let mut track_ids = std::collections::BTreeSet::new();
        let mut section_ids = std::collections::BTreeSet::new();
        let mut total_sections = 0;
        let mut total_bindings = 0;
        for track in &definition.tracks {
            if track.id.is_empty() || !track_ids.insert(&track.id) {
                return Err("sequence track IDs must be nonempty and unique".into());
            }
            total_sections += track.sections.len();
            if total_sections > 4096 {
                return Err("sequence exceeds 4096 sections".into());
            }
            let player = scene.animation_mixers.get(track.player).ok_or_else(|| {
                format!("sequence track '{}' references a missing player", track.id)
            })?;
            let mut bound = Vec::new();
            let mut track_properties = AnimationMask::default();
            let mut section_properties = Vec::new();
            for section in &track.sections {
                if section.id.is_empty() || !section_ids.insert(&section.id) {
                    return Err("sequence section IDs must be nonempty and unique".into());
                }
                let source = player.get_action(&section.action).ok_or_else(|| {
                    format!("sequence references missing action '{}'", section.action)
                })?;
                total_bindings += source.clip().tracks.len();
                if total_bindings > 1_000_000 {
                    return Err("sequence exceeds one million bound tracks".into());
                }
                if source.clip().tracks.is_empty()
                    || source.clip_binding.bindings.len() != source.clip().tracks.len()
                {
                    return Err("sequence actions require nonempty complete track bindings".into());
                }
                let mut action = source.clone();
                section.validate_timing(definition.duration, action.clip().duration)?;
                let mut properties = AnimationMask::default();
                let track_count = action.clip().tracks.len();
                for binding in &mut action.clip_binding.bindings {
                    let node = *player
                        .rig()
                        .bones
                        .get(binding.bone_index)
                        .ok_or("sequence action has an invalid rig binding")?;
                    if binding.track_index >= track_count {
                        return Err("sequence action has an invalid track binding".into());
                    }
                    if source.clip().tracks[binding.track_index].meta.target != binding.target
                        || scene.node(node).is_none()
                        || (binding.target != TargetPath::Weights
                            && !scene.rest_transforms.contains_key(node))
                    {
                        return Err("sequence requires valid target properties and authored rest transforms".into());
                    }
                    if !properties.insert((node, binding.target)) {
                        return Err("sequence action binds a node property more than once".into());
                    }
                    binding.bone_index = *indices.entry(node).or_insert_with(|| {
                        let index = rig.bones.len();
                        rig.bones.push(node);
                        rig.bone_paths.push(Vec::new());
                        index
                    });
                }
                track_properties.extend(properties.iter().copied());
                section_properties.push(properties);
                let clip_duration = action.clip().duration;
                let handle = mixer.add_action(action);
                mixer
                    .get_control(handle)
                    .expect("inserted action")
                    .play()
                    .pause()
                    .set_weight(0.0);
                bound.push(BoundSection {
                    section: section.clone(),
                    handle,
                    clip_duration,
                });
            }
            validate_transitions(&track.sections, |a, b| {
                section_properties[a] == section_properties[b]
            })?;
            if track_properties
                .iter()
                .any(|property| owned.contains(property))
            {
                return Err("sequence tracks must own disjoint node properties".into());
            }
            owned.extend(track_properties);
            tracks.push(bound);
        }
        mixer.set_rig(rig);
        let rest_morph: BTreeMap<_, _> = owned
            .iter()
            .filter(|(_, property)| *property == TargetPath::Weights)
            .map(|(node, _)| {
                (
                    *node,
                    scene
                        .rest_morph_weights
                        .get(*node)
                        .cloned()
                        .or_else(|| {
                            scene
                                .sequence_playback
                                .as_ref()
                                .and_then(|prior| prior.rest_morph.get(node))
                                .cloned()
                        })
                        .unwrap_or_else(|| scene.morph_weights(*node).unwrap_or_default().to_vec()),
                )
            })
            .collect();
        let morph_sums = rest_morph.keys().map(|node| (*node, 0.0)).collect();
        Ok(Self {
            id: id.into(),
            definition: definition.clone(),
            mixer,
            tracks,
            owned,
            rest_morph,
            morph_sums,
            time: 0.0,
            playing: true,
        })
    }

    fn restore(&self, scene: &mut Scene) {
        for &(node, property) in &self.owned {
            if let Some(rest) = scene.rest_transform(node) {
                match property {
                    TargetPath::Translation => scene.set_node_position(node, rest.position),
                    TargetPath::Rotation => scene.set_node_rotation(node, rest.rotation),
                    TargetPath::Scale => scene.set_node_scale(node, rest.scale),
                    TargetPath::Weights => {}
                }
            }
        }
        for (&node, weights) in &self.rest_morph {
            scene.set_morph_weights(node, weights.clone());
        }
    }

    fn evaluate(&mut self, scene: &mut Scene) {
        for sum in self.morph_sums.values_mut() {
            *sum = 0.0;
        }
        for track in &self.tracks {
            let active = |bound: &BoundSection| {
                self.time >= bound.section.start && self.time < bound.section.end
            };
            let has_active = track.iter().any(active);
            let held = if has_active {
                None
            } else {
                track
                    .iter()
                    .rposition(|bound| bound.section.end <= self.time)
            };
            for (index, bound) in track.iter().enumerate() {
                let section = &bound.section;
                let weight = if held == Some(index) {
                    1.0
                } else if active(bound) {
                    let fade_in = if section.fade_in > 0.0 {
                        ((self.time - section.start) / section.fade_in).min(1.0)
                    } else {
                        1.0
                    };
                    let fade_out = if section.fade_out > 0.0 {
                        ((section.end - self.time) / section.fade_out).min(1.0)
                    } else {
                        1.0
                    };
                    fade_in.min(fade_out)
                } else {
                    0.0
                };
                self.mixer
                    .get_control(bound.handle)
                    .expect("private sequence action")
                    .set_time(section.source_time(self.time, bound.clip_duration))
                    .set_weight(weight)
                    .pause();
                if weight > 0.0 && !self.morph_sums.is_empty() {
                    let action = self
                        .mixer
                        .get_action_by_handle(bound.handle)
                        .expect("private action");
                    for binding in &action.clip_binding.bindings {
                        let node = self.mixer.rig().bones[binding.bone_index];
                        if binding.target == TargetPath::Weights
                            && let Some(sum) = self.morph_sums.get_mut(&node)
                        {
                            *sum += weight;
                        }
                    }
                }
            }
        }
        self.mixer.update(0.0, scene);
        // The generic mixer assumes neutral zero morph weights. A scene
        // schedule knows authored defaults and fills their residual influence.
        for (&node, &sum) in &self.morph_sums {
            let rest = &self.rest_morph[&node];
            if sum <= 0.0 {
                scene.set_morph_weights(node, rest.clone());
            } else if sum < 1.0
                && let Some(weights) = scene.morph_weights_mut(node)
            {
                for (value, default) in weights.iter_mut().zip(rest) {
                    *value += default * (1.0 - sum);
                }
            }
        }
    }

    fn advance(&mut self, dt: f32) {
        if !self.playing {
            return;
        }
        let time = f64::from(self.time) + f64::from(dt);
        let duration = f64::from(self.definition.duration);
        if self.definition.looping {
            self.time = (time % duration) as f32;
        } else {
            self.time = time.min(duration) as f32;
            if time >= duration {
                self.playing = false;
            }
        }
    }
}

/// Validate chronological sections and explicit two-way linear crossfades.
/// Sharing this rule with Scene IO prevents authoring/runtime disagreement.
pub fn validate_transitions(
    sections: &[SequenceSection],
    same_properties: impl Fn(usize, usize) -> bool,
) -> Result<(), String> {
    if sections
        .last()
        .is_some_and(|section| section.fade_out > 0.0)
    {
        return Err("a final held section cannot fade out without a following crossfade".into());
    }
    for (index, pair) in sections.windows(2).enumerate() {
        let (left, right) = (&pair[0], &pair[1]);
        if right.start <= left.start || right.end <= left.end {
            return Err("sequence sections must be ordered by increasing start and end".into());
        }
        let overlap = left.end - right.start;
        if overlap <= 0.0 && left.fade_out > 0.0 {
            return Err("fade-out requires an overlapping following section".into());
        }
        if overlap > 0.0
            && ((left.fade_out - overlap).abs() > 1.0e-5
                || (right.fade_in - overlap).abs() > 1.0e-5
                || !same_properties(index, index + 1))
        {
            return Err("overlapping sections require matching properties and fade durations equal to their overlap".into());
        }
        if index > 0 && sections[index - 1].end > right.start {
            return Err("three simultaneous sequence sections are unsupported".into());
        }
    }
    Ok(())
}

impl Scene {
    /// Select a schedule without altering ordinary action flags. None restores
    /// authored properties and resumes the independent mixers at their cursors.
    /// Invalid selection leaves the previous playback intact.
    pub fn set_active_sequence(&mut self, id: Option<&str>) -> Result<(), String> {
        if id.is_none() && self.sequence_playback.is_none() {
            return Ok(());
        }
        let next = id
            .map(|id| {
                let definition = self
                    .animation_sequences
                    .get(id)
                    .ok_or_else(|| format!("missing sequence '{id}'"))?;
                SequencePlayback::compile(id, definition, self)
            })
            .transpose()?;
        if let Some(previous) = self.sequence_playback.take() {
            previous.restore(self);
        }
        self.sequence_playback = next;
        if let Some(mut playback) = self.sequence_playback.take() {
            playback.restore(self);
            playback.evaluate(self);
            self.sequence_playback = Some(playback);
        } else {
            self.update_animations(0.0);
        }
        self.prepare_render();
        Ok(())
    }

    #[must_use]
    pub fn active_sequence(&self) -> Option<&str> {
        self.sequence_playback.as_ref().map(|p| p.id.as_str())
    }

    #[must_use]
    pub fn sequence_time(&self) -> Option<f32> {
        self.sequence_playback.as_ref().map(|p| p.time)
    }

    #[must_use]
    pub fn sequence_playing(&self) -> bool {
        self.sequence_playback.as_ref().is_some_and(|p| p.playing)
    }

    pub fn set_sequence_playing(&mut self, playing: bool) {
        if let Some(playback) = &mut self.sequence_playback {
            playback.playing = playing;
        }
    }

    /// Exact, order-independent sampling. Time is clamped (never wrapped), and
    /// no behavior callbacks or animation events execute. Playback state stays.
    pub fn seek_sequence(&mut self, time: f32) -> Result<(), String> {
        if !time.is_finite() {
            return Err("sequence seek time must be finite".into());
        }
        let mut playback = self.sequence_playback.take().ok_or("no active sequence")?;
        playback.time = time.clamp(0.0, playback.definition.duration);
        playback.evaluate(self);
        self.sequence_playback = Some(playback);
        self.prepare_render();
        Ok(())
    }

    /// Advance only the sequence clock and pose. Ordinary mixers, behavior
    /// callbacks and events are untouched, for editor audition and shot output.
    pub fn advance_sequence(&mut self, dt: f32) -> Result<(), String> {
        if !dt.is_finite() || dt < 0.0 {
            return Err("sequence delta must be finite and nonnegative".into());
        }
        let mut playback = self.sequence_playback.take().ok_or("no active sequence")?;
        playback.advance(dt);
        playback.evaluate(self);
        self.sequence_playback = Some(playback);
        self.prepare_render();
        Ok(())
    }

    pub(crate) fn update_animations(&mut self, dt: f32) {
        let mut playback = self.sequence_playback.take();
        let mut mixers = std::mem::take(&mut self.animation_mixers);
        let no_exclusions = AnimationMask::default();
        let excluded = playback.as_ref().map_or(&no_exclusions, |p| &p.owned);
        self.update_mixers(mixers.values_mut(), dt, excluded);
        self.animation_mixers = mixers;
        if let Some(playback) = &mut playback {
            if playback.playing && dt.is_finite() && dt > 0.0 {
                playback.advance(dt);
            }
            playback.evaluate(self);
        }
        self.sequence_playback = playback;
    }

    fn update_mixers<'a>(
        &mut self,
        mixers: impl ExactSizeIterator<Item = &'a mut AnimationMixer>,
        dt: f32,
        excluded: &AnimationMask,
    ) {
        #[cfg(all(feature = "parallel_animation", not(target_arch = "wasm32")))]
        if self.parallel_animation_sampling && mixers.len() > 1 {
            myth_animation::AnimationSystem::update_parallel(mixers, self, dt, excluded);
            return;
        }
        for mixer in mixers {
            mixer.update_masked(dt, self, excluded);
        }
    }
}

#[cfg(test)]
mod tests;
