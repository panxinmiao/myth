//! Portable schedules reference actions; dense samples remain in the clip store.
use crate::{AnimationDocument, AnimationProperty, NodeId, Result, SceneIoError};
use myth_core::NodeHandle;
use myth_scene::{AnimationSequence, Scene, SequenceSection, SequenceTrack};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationSequenceDocument {
    pub name: String,
    pub duration: f32,
    #[serde(default)]
    pub looping: bool,
    pub tracks: Vec<SequenceTrackDocument>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceTrackDocument {
    pub id: String,
    pub name: String,
    pub player: NodeId,
    pub sections: Vec<SequenceSectionDocument>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceSectionDocument {
    pub id: String,
    pub action: String,
    pub start: f32,
    pub end: f32,
    #[serde(default)]
    pub source_start: f32,
    #[serde(default)]
    pub source_end: Option<f32>,
    #[serde(default = "unit_speed")]
    pub speed: f32,
    #[serde(default)]
    pub looping: bool,
    #[serde(default)]
    pub fade_in: f32,
    #[serde(default)]
    pub fade_out: f32,
}
fn unit_speed() -> f32 {
    1.0
}
fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}
impl SequenceSectionDocument {
    #[must_use]
    pub fn to_runtime(&self) -> SequenceSection {
        SequenceSection {
            id: self.id.clone(),
            action: self.action.clone(),
            start: self.start,
            end: self.end,
            source_start: self.source_start,
            source_end: self.source_end,
            speed: self.speed,
            looping: self.looping,
            fade_in: self.fade_in,
            fade_out: self.fade_out,
        }
    }
    #[must_use]
    pub fn from_runtime(section: &SequenceSection) -> Self {
        Self {
            id: section.id.clone(),
            action: section.action.clone(),
            start: section.start,
            end: section.end,
            source_start: section.source_start,
            source_end: section.source_end,
            speed: section.speed,
            looping: section.looping,
            fade_in: section.fade_in,
            fade_out: section.fade_out,
        }
    }
}
impl AnimationSequenceDocument {
    /// Inspect metadata and bindings without traversing dense keyframe arrays.
    pub fn validate(&self, animation: &AnimationDocument) -> Result<()> {
        if !self.duration.is_finite()
            || self.duration <= 0.0
            || self.duration > 86_400.0
            || self.name.len() > 1024
            || self.tracks.len() > 256
        {
            return Err(invalid(
                "sequence requires finite duration in (0, 86400], bounded name and at most 256 tracks",
            ));
        }
        let mut track_ids = BTreeSet::new();
        let mut section_ids = BTreeSet::new();
        let mut owned = BTreeSet::new();
        let mut count = 0;
        let mut bindings = 0;
        for track in &self.tracks {
            crate::document::validate_id(&track.id)?;
            if !track_ids.insert(&track.id) || track.name.len() > 1024 {
                return Err(invalid(
                    "sequence tracks require unique IDs and bounded names",
                ));
            }
            let player = animation.players.get(&track.player).ok_or_else(|| {
                invalid(format!(
                    "sequence references missing player '{}'",
                    track.player
                ))
            })?;
            count += track.sections.len();
            if count > 4096 {
                return Err(invalid("sequence exceeds 4096 sections"));
            }
            let mut track_properties = BTreeSet::new();
            let mut properties = Vec::new();
            let mut sections = Vec::new();
            for section in &track.sections {
                crate::document::validate_id(&section.id)?;
                if !section_ids.insert(&section.id) {
                    return Err(invalid("sequence section IDs must be unique"));
                }
                let action = player.actions.get(&section.action).ok_or_else(|| {
                    invalid(format!(
                        "sequence references missing action '{}'",
                        section.action
                    ))
                })?;
                let clip = animation
                    .clips
                    .get(&action.clip)
                    .ok_or_else(|| invalid("sequence action references a missing clip"))?;
                bindings += clip.tracks.len();
                if bindings > 1_000_000 {
                    return Err(invalid("sequence exceeds one million bound tracks"));
                }
                if action.targets.len() != clip.tracks.len() || clip.tracks.is_empty() {
                    return Err(invalid(
                        "sequence action requires nonempty complete track bindings",
                    ));
                }
                let runtime = section.to_runtime();
                runtime
                    .validate_timing(self.duration, clip.duration)
                    .map_err(invalid)?;
                let section_properties: BTreeSet<(&String, AnimationProperty)> = action
                    .targets
                    .iter()
                    .zip(&clip.tracks)
                    .map(|(target, track)| (target, track.property))
                    .collect();
                if section_properties.len() != clip.tracks.len() {
                    return Err(invalid(
                        "sequence action binds a node property more than once",
                    ));
                }
                track_properties.extend(section_properties.iter().copied());
                properties.push(section_properties);
                sections.push(runtime);
            }
            myth_scene::sequence::validate_transitions(&sections, |a, b| {
                properties[a] == properties[b]
            })
            .map_err(invalid)?;
            if track_properties
                .iter()
                .any(|property| owned.contains(property))
            {
                return Err(invalid("sequence tracks must own disjoint node properties"));
            }
            owned.extend(track_properties);
        }
        Ok(())
    }
    pub fn to_runtime(&self, nodes: &BTreeMap<NodeId, NodeHandle>) -> Result<AnimationSequence> {
        Ok(AnimationSequence {
            name: self.name.clone(),
            duration: self.duration,
            looping: self.looping,
            tracks: self
                .tracks
                .iter()
                .map(|track| {
                    Ok(SequenceTrack {
                        id: track.id.clone(),
                        name: track.name.clone(),
                        player: *nodes
                            .get(&track.player)
                            .ok_or_else(|| invalid("missing sequence player node"))?,
                        sections: track
                            .sections
                            .iter()
                            .map(SequenceSectionDocument::to_runtime)
                            .collect(),
                    })
                })
                .collect::<Result<_>>()?,
        })
    }
}
impl AnimationDocument {
    pub fn validate_sequences(&self) -> Result<()> {
        if self.sequences.len() > 128 {
            return Err(invalid("scene exceeds 128 animation sequences"));
        }
        if self
            .active_sequence
            .as_ref()
            .is_some_and(|id| !self.sequences.contains_key(id))
        {
            return Err(invalid("active sequence references a missing sequence"));
        }
        for (id, sequence) in &self.sequences {
            crate::document::validate_id(id)?;
            sequence.validate(self)?;
        }
        Ok(())
    }
    /// Reinstall schedules after rebuilding bindings. Playback state is ephemeral.
    pub fn install_sequences(
        &self,
        scene: &mut Scene,
        nodes: &BTreeMap<NodeId, NodeHandle>,
    ) -> Result<()> {
        self.validate_sequences()?;
        scene.set_active_sequence(None).map_err(invalid)?;
        for (id, weights) in &self.morph_weights {
            let handle = *nodes
                .get(id)
                .ok_or_else(|| invalid("missing authored morph node"))?;
            scene.rest_morph_weights.insert(handle, weights.clone());
        }
        scene.animation_sequences = self
            .sequences
            .iter()
            .map(|(id, sequence)| Ok((id.clone(), sequence.to_runtime(nodes)?)))
            .collect::<Result<_>>()?;
        if self.active_sequence.is_some() {
            scene
                .set_active_sequence(self.active_sequence.as_deref())
                .map_err(invalid)?;
        }
        Ok(())
    }
    pub(crate) fn capture_sequences(
        &mut self,
        scene: &Scene,
        nodes: &BTreeMap<NodeId, NodeHandle>,
        authored: Option<&Self>,
    ) -> Result<()> {
        let reverse: BTreeMap<_, _> = nodes.iter().map(|(id, handle)| (*handle, id)).collect();
        self.sequences = scene
            .animation_sequences
            .iter()
            .map(|(id, sequence)| {
                Ok((
                    id.clone(),
                    AnimationSequenceDocument {
                        name: sequence.name.clone(),
                        duration: sequence.duration,
                        looping: sequence.looping,
                        tracks: sequence
                            .tracks
                            .iter()
                            .map(|track| {
                                Ok(SequenceTrackDocument {
                                    id: track.id.clone(),
                                    name: track.name.clone(),
                                    player: (*reverse.get(&track.player).ok_or_else(|| {
                                        invalid("sequence references an unregistered player")
                                    })?)
                                    .clone(),
                                    sections: track
                                        .sections
                                        .iter()
                                        .map(SequenceSectionDocument::from_runtime)
                                        .collect(),
                                })
                            })
                            .collect::<Result<_>>()?,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        self.active_sequence = authored.map_or_else(
            || scene.active_sequence().map(str::to_owned),
            |a| a.active_sequence.clone(),
        );
        Ok(())
    }
}
