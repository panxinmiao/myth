//! Authored animation, skinning and morph documents.
//!
//! Clips contain portable keyframes and actions bind tracks directly to stable
//! scene NodeIds. Names are display/action labels, never node lookup keys.
//! Playback cursors, pending events and previous-frame GPU buffers are rebuilt.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use glam::{Affine3A, Mat4, Quat, Vec3};
use myth_animation::{
    AnimationAction, AnimationClip, AnimationEvent, AnimationMixer, ClipBinding, InterpolationMode,
    KeyframeTrack, LoopMode, MorphWeightData, PlaybackPolicy, Rig, TargetPath, Track, TrackBinding,
    TrackData, TrackMeta,
};
use myth_assets::AssetServer;
use myth_core::{NodeHandle, SkeletonKey};
use myth_scene::{BindMode, Scene, Skeleton, SkinBinding};
use serde::{Deserialize, Serialize};

use crate::{NodeDocument, NodeId, Result, SceneIoError, TransformDocument};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnimationDocument {
    pub skeletons: BTreeMap<String, SkeletonDocument>,
    pub skins: BTreeMap<NodeId, SkinDocument>,
    /// Authored neutral/default weights; animation samples never replace these.
    pub morph_weights: BTreeMap<NodeId, Vec<f32>>,
    pub rest_transforms: BTreeMap<NodeId, TransformDocument>,
    pub clips: BTreeMap<String, AnimationClipDocument>,
    pub players: BTreeMap<NodeId, AnimationPlayerDocument>,
    pub sequences: BTreeMap<String, crate::AnimationSequenceDocument>,
    pub active_sequence: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkeletonDocument {
    pub name: String,
    /// Joint index order, shared by the skin's vertex joint attributes.
    pub bones: Vec<NodeId>,
    /// Column-major affine 4x4 matrices in the same order as `bones`.
    pub inverse_bind_matrices: Vec<[f32; 16]>,
    pub root_bone_index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkinBindMode {
    Attached,
    Detached,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkinDocument {
    pub skeleton: String,
    pub bind_mode: SkinBindMode,
    /// Captured authored bind matrix, used by Detached mode.
    pub bind_matrix_inv: [f32; 16],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnimationProperty {
    Translation,
    Rotation,
    Scale,
    Weights,
}

impl From<AnimationProperty> for TargetPath {
    fn from(value: AnimationProperty) -> Self {
        match value {
            AnimationProperty::Translation => Self::Translation,
            AnimationProperty::Rotation => Self::Rotation,
            AnimationProperty::Scale => Self::Scale,
            AnimationProperty::Weights => Self::Weights,
        }
    }
}
impl From<TargetPath> for AnimationProperty {
    fn from(value: TargetPath) -> Self {
        match value {
            TargetPath::Translation => Self::Translation,
            TargetPath::Rotation => Self::Rotation,
            TargetPath::Scale => Self::Scale,
            TargetPath::Weights => Self::Weights,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnimationInterpolation {
    Linear,
    Step,
    CubicSpline,
}
impl From<InterpolationMode> for AnimationInterpolation {
    fn from(value: InterpolationMode) -> Self {
        match value {
            InterpolationMode::Linear => Self::Linear,
            InterpolationMode::Step => Self::Step,
            InterpolationMode::CubicSpline => Self::CubicSpline,
        }
    }
}
impl From<AnimationInterpolation> for InterpolationMode {
    fn from(value: AnimationInterpolation) -> Self {
        match value {
            AnimationInterpolation::Linear => Self::Linear,
            AnimationInterpolation::Step => Self::Step,
            AnimationInterpolation::CubicSpline => Self::CubicSpline,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "values",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum AnimationValues {
    Vector3(Vec<[f32; 3]>),
    Quaternion(Vec<[f32; 4]>),
    MorphWeights(Vec<Vec<f32>>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationTrackDocument {
    pub property: AnimationProperty,
    /// Informational source path; explicit action bindings are authoritative.
    pub source_path: Vec<String>,
    pub interpolation: AnimationInterpolation,
    pub times: Vec<f32>,
    /// Cubic values use `[in_tangent, value, out_tangent]` for each keyframe.
    pub values: AnimationValues,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationEventDocument {
    pub time: f32,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationClipDocument {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<AnimationTrackDocument>,
    pub events: Vec<AnimationEventDocument>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnimationLoopMode {
    Once,
    Loop,
    PingPong,
}
impl From<LoopMode> for AnimationLoopMode {
    fn from(value: LoopMode) -> Self {
        match value {
            LoopMode::Once => Self::Once,
            LoopMode::Loop => Self::Loop,
            LoopMode::PingPong => Self::PingPong,
        }
    }
}
impl From<AnimationLoopMode> for LoopMode {
    fn from(value: AnimationLoopMode) -> Self {
        match value {
            AnimationLoopMode::Once => Self::Once,
            AnimationLoopMode::Loop => Self::Loop,
            AnimationLoopMode::PingPong => Self::PingPong,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnimationPlaybackPolicy {
    #[default]
    CyclePhase,
    FrameCrossings,
}
impl AnimationPlaybackPolicy {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
impl From<PlaybackPolicy> for AnimationPlaybackPolicy {
    fn from(value: PlaybackPolicy) -> Self {
        match value {
            PlaybackPolicy::CyclePhase => Self::CyclePhase,
            PlaybackPolicy::FrameCrossings => Self::FrameCrossings,
        }
    }
}
impl From<AnimationPlaybackPolicy> for PlaybackPolicy {
    fn from(value: AnimationPlaybackPolicy) -> Self {
        match value {
            AnimationPlaybackPolicy::CyclePhase => Self::CyclePhase,
            AnimationPlaybackPolicy::FrameCrossings => Self::FrameCrossings,
        }
    }
}

fn is_zero_event_layer(layer: &u32) -> bool {
    *layer == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationActionDocument {
    pub clip: String,
    /// One target per track. Multiple actions may share clip data while binding
    /// to independent scene instances, including instances with duplicate names.
    pub targets: Vec<NodeId>,
    pub start_time: f32,
    pub time_scale: f32,
    pub weight: f32,
    pub loop_mode: AnimationLoopMode,
    #[serde(default, skip_serializing_if = "AnimationPlaybackPolicy::is_default")]
    pub playback_policy: AnimationPlaybackPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_limit: Option<u32>,
    #[serde(default, skip_serializing_if = "is_zero_event_layer")]
    pub event_layer: u32,
    pub enabled: bool,
    pub paused: bool,
}

impl AnimationActionDocument {
    #[must_use]
    pub fn new(clip: impl Into<String>, targets: Vec<NodeId>) -> Self {
        Self {
            clip: clip.into(),
            targets,
            start_time: 0.0,
            time_scale: 1.0,
            weight: 1.0,
            loop_mode: AnimationLoopMode::Loop,
            playback_policy: AnimationPlaybackPolicy::default(),
            loop_limit: None,
            event_layer: 0,
            enabled: true,
            paused: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnimationPlayerDocument {
    pub time_scale: f32,
    pub enabled: bool,
    /// Keys are unique runtime action names used by `AnimationMixer::play`.
    pub actions: BTreeMap<String, AnimationActionDocument>,
}
impl Default for AnimationPlayerDocument {
    fn default() -> Self {
        Self {
            time_scale: 1.0,
            enabled: true,
            actions: BTreeMap::new(),
        }
    }
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}
fn node_ref<'a>(id: &'a str, nodes: &BTreeSet<&str>) -> Result<&'a str> {
    if !nodes.contains(id) {
        return Err(invalid(format!("animation references missing node '{id}'")));
    }
    Ok(id)
}
#[allow(
    clippy::float_cmp,
    reason = "the affine row is a structural constraint, not a computed approximation"
)]
fn matrix(value: &[f32; 16]) -> Result<Affine3A> {
    if !value.iter().all(|v| v.is_finite())
        || value[3] != 0.0
        || value[7] != 0.0
        || value[11] != 0.0
        || value[15] != 1.0
    {
        return Err(invalid(
            "skin matrices must be finite affine column-major matrices",
        ));
    }
    Ok(Affine3A::from_mat4(Mat4::from_cols_array(value)))
}

impl AnimationTrackDocument {
    pub fn validate(&self) -> Result<()> {
        if self.times.is_empty()
            || self.times.len() > 1_000_000
            || self
                .times
                .iter()
                .any(|time| !time.is_finite() || *time < 0.0)
            || self.times.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid(
                "animation keyframe times must be nonempty, finite and strictly increasing",
            ));
        }
        let cubic = self.interpolation == AnimationInterpolation::CubicSpline;
        let count = self.times.len() * if cubic { 3 } else { 1 };
        match (&self.values, self.property) {
            (
                AnimationValues::Vector3(values),
                AnimationProperty::Translation | AnimationProperty::Scale,
            ) => {
                if values.len() != count || values.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(invalid("invalid vector animation keyframe values"));
                }
            }
            (AnimationValues::Quaternion(values), AnimationProperty::Rotation) => {
                if values.len() != count || values.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(invalid("invalid quaternion animation keyframe values"));
                }
                for (index, value) in values.iter().enumerate() {
                    // Cubic tangents are derivatives, not unit quaternions.
                    if (!cubic || index % 3 == 1)
                        && (Quat::from_array(*value).length_squared() - 1.0).abs() > 0.002
                    {
                        return Err(invalid("animation quaternion values must have unit length"));
                    }
                }
            }
            (AnimationValues::MorphWeights(values), AnimationProperty::Weights) => {
                let width = values.first().map_or(0, Vec::len);
                if width == 0
                    || values.len() != count
                    || values
                        .iter()
                        .any(|value| value.len() != width || value.iter().any(|v| !v.is_finite()))
                {
                    return Err(invalid(
                        "morph keyframes require consistent finite weight vectors",
                    ));
                }
            }
            _ => return Err(invalid("animation values do not match the target property")),
        }
        Ok(())
    }

    fn from_runtime(track: &Track) -> Result<Self> {
        let (times, interpolation, values) = match &track.data {
            TrackData::Vector3(data) => (
                data.times.clone(),
                data.interpolation.into(),
                AnimationValues::Vector3(data.values.iter().map(Vec3::to_array).collect()),
            ),
            TrackData::Quaternion(data) => (
                data.times.clone(),
                data.interpolation.into(),
                AnimationValues::Quaternion(data.values.iter().map(|v| v.to_array()).collect()),
            ),
            TrackData::MorphWeights(data) => (
                data.times.clone(),
                data.interpolation.into(),
                AnimationValues::MorphWeights(
                    data.values.iter().map(|v| v.weights.to_vec()).collect(),
                ),
            ),
            TrackData::Scalar(_) => {
                return Err(SceneIoError::Unsupported(
                    "scalar animation has no supported scene target property".into(),
                ));
            }
        };
        let result = Self {
            property: track.meta.target.into(),
            source_path: track.meta.path.clone(),
            interpolation,
            times,
            values,
        };
        result.validate()?;
        Ok(result)
    }

    fn to_runtime(&self) -> Track {
        let interpolation = self.interpolation.into();
        let data = match &self.values {
            AnimationValues::Vector3(values) => TrackData::Vector3(KeyframeTrack::new(
                self.times.clone(),
                values.iter().map(|v| Vec3::from_array(*v)).collect(),
                interpolation,
            )),
            AnimationValues::Quaternion(values) => TrackData::Quaternion(KeyframeTrack::new(
                self.times.clone(),
                values.iter().map(|v| Quat::from_array(*v)).collect(),
                interpolation,
            )),
            AnimationValues::MorphWeights(values) => TrackData::MorphWeights(KeyframeTrack::new(
                self.times.clone(),
                values
                    .iter()
                    .map(|v| MorphWeightData {
                        weights: v.iter().copied().collect(),
                    })
                    .collect(),
                interpolation,
            )),
        };
        Track {
            meta: TrackMeta {
                path: self.source_path.clone(),
                target: self.property.into(),
            },
            data,
        }
    }
}

impl AnimationClipDocument {
    pub fn validate(&self) -> Result<()> {
        if !self.duration.is_finite() || self.duration < 0.0 || self.tracks.len() > 100_000 {
            return Err(invalid("invalid animation duration or track budget"));
        }
        for track in &self.tracks {
            track.validate()?;
            if track.times.last().is_some_and(|time| *time > self.duration) {
                return Err(invalid("animation duration precedes its final keyframe"));
            }
        }
        if self.events.iter().any(|event| {
            !event.time.is_finite()
                || event.time < 0.0
                || event.time > self.duration
                || event.name.is_empty()
        }) {
            return Err(invalid(
                "animation events must have names and times within clip duration",
            ));
        }
        Ok(())
    }

    pub fn from_runtime(clip: &AnimationClip) -> Result<Self> {
        let result = Self {
            name: clip.name.clone(),
            duration: clip.duration,
            tracks: clip
                .tracks
                .iter()
                .map(AnimationTrackDocument::from_runtime)
                .collect::<Result<_>>()?,
            events: clip
                .events
                .iter()
                .map(|event| AnimationEventDocument {
                    time: event.time,
                    name: event.name.clone(),
                })
                .collect(),
        };
        result.validate()?;
        Ok(result)
    }

    pub fn to_runtime(&self) -> Result<AnimationClip> {
        self.validate()?;
        let mut clip = AnimationClip::new(
            self.name.clone(),
            self.tracks
                .iter()
                .map(AnimationTrackDocument::to_runtime)
                .collect(),
        );
        clip.duration = self.duration;
        clip.events = self
            .events
            .iter()
            .map(|event| AnimationEvent {
                time: event.time,
                name: event.name.clone(),
            })
            .collect();
        Ok(clip)
    }
}

impl AnimationDocument {
    #[must_use]
    pub fn authored_transform(&self, node: &str) -> Option<&TransformDocument> {
        self.rest_transforms.get(node)
    }

    pub fn validate(&self, nodes: &[NodeDocument]) -> Result<()> {
        let ids: BTreeSet<_> = nodes.iter().map(|node| node.id.as_str()).collect();
        for (id, skeleton) in &self.skeletons {
            crate::document::validate_id(id)?;
            if skeleton.bones.is_empty()
                || skeleton.bones.len() != skeleton.inverse_bind_matrices.len()
                || skeleton.root_bone_index >= skeleton.bones.len()
                || skeleton.bones.iter().collect::<BTreeSet<_>>().len() != skeleton.bones.len()
            {
                return Err(invalid(format!(
                    "invalid joint order or inverse-bind matrices for skeleton '{id}'"
                )));
            }
            for bone in &skeleton.bones {
                node_ref(bone, &ids)?;
            }
            for value in &skeleton.inverse_bind_matrices {
                matrix(value)?;
            }
        }
        for (id, skin) in &self.skins {
            node_ref(id, &ids)?;
            if !self.skeletons.contains_key(&skin.skeleton) {
                return Err(invalid(format!(
                    "skin references missing skeleton '{}'",
                    skin.skeleton
                )));
            }
            matrix(&skin.bind_matrix_inv)?;
        }
        for (id, weights) in &self.morph_weights {
            node_ref(id, &ids)?;
            if weights.iter().any(|value| !value.is_finite()) {
                return Err(invalid("morph weights contain nonfinite values"));
            }
        }
        for (id, rest) in &self.rest_transforms {
            node_ref(id, &ids)?;
            rest.validate()?;
        }
        for (id, clip) in &self.clips {
            crate::document::validate_id(id)?;
            clip.validate()?;
        }
        let mut controllers = BTreeMap::new();
        for (root, player) in &self.players {
            node_ref(root, &ids)?;
            if !player.time_scale.is_finite() {
                return Err(invalid("animation player time scale must be finite"));
            }
            for (name, action) in &player.actions {
                crate::document::validate_id(name)?;
                let clip = self.clips.get(&action.clip).ok_or_else(|| {
                    invalid(format!(
                        "action '{name}' references missing clip '{}'",
                        action.clip
                    ))
                })?;
                if action.targets.len() != clip.tracks.len()
                    || !action.start_time.is_finite()
                    || action.start_time < 0.0
                    || action.start_time > clip.duration
                    || !action.time_scale.is_finite()
                    || !action.weight.is_finite()
                    || action.weight < 0.0
                {
                    return Err(invalid(format!(
                        "invalid startup configuration/bindings for action '{name}'"
                    )));
                }
                for (target, track) in action.targets.iter().zip(&clip.tracks) {
                    node_ref(target, &ids)?;
                    if track.property != AnimationProperty::Weights
                        && !self.rest_transforms.contains_key(target)
                    {
                        return Err(invalid(format!(
                            "animated node '{target}' has no authored rest transform"
                        )));
                    }
                    if track.property == AnimationProperty::Weights
                        && !self.morph_weights.contains_key(target)
                    {
                        return Err(invalid(format!(
                            "animated morph node '{target}' has no authored default weights"
                        )));
                    }
                    if let Some(previous) = controllers.insert((target, track.property), root)
                        && previous != root
                    {
                        return Err(SceneIoError::Unsupported("multiple animation players controlling the same node property require explicit ordering".into()));
                    }
                }
            }
        }
        self.validate_sequences()?;
        Ok(())
    }

    /// Rebuilds bindings and derived buffers, then evaluates the configured start
    /// pose without advancing time or running user behavior callbacks.
    pub fn instantiate(
        &self,
        scene: &mut Scene,
        assets: &AssetServer,
        nodes: &BTreeMap<NodeId, NodeHandle>,
    ) -> Result<()> {
        let node_docs: Vec<_> = nodes.keys().map(NodeDocument::new).collect();
        self.validate(&node_docs)?;
        if nodes.values().collect::<BTreeSet<_>>().len() != nodes.len()
            || nodes.values().any(|handle| scene.node(*handle).is_none())
        {
            return Err(invalid("animation node bindings are missing or aliased"));
        }
        let mut skeleton_keys = BTreeMap::new();
        for (id, data) in &self.skeletons {
            let mut skeleton = Skeleton::new(
                &data.name,
                data.bones.iter().map(|id| nodes[id]).collect(),
                data.inverse_bind_matrices
                    .iter()
                    .map(matrix)
                    .collect::<Result<_>>()?,
                data.root_bone_index,
            );
            skeleton.id = skeleton_uuid(id);
            skeleton_keys.insert(id, scene.add_skeleton(skeleton));
        }
        for (id, data) in &self.skins {
            scene.skins.insert(
                nodes[id],
                SkinBinding {
                    skeleton: skeleton_keys[&data.skeleton],
                    bind_mode: match data.bind_mode {
                        SkinBindMode::Attached => BindMode::Attached,
                        SkinBindMode::Detached => BindMode::Detached,
                    },
                    bind_matrix_inv: matrix(&data.bind_matrix_inv)?,
                },
            );
        }
        for (id, rest) in &self.rest_transforms {
            scene.rest_transforms.insert(nodes[id], rest.to_runtime()?);
        }
        for (id, weights) in &self.morph_weights {
            validate_morph_target(scene, assets, nodes[id], weights.len())?;
            scene.rest_morph_weights.insert(nodes[id], weights.clone());
            scene.set_morph_weights(nodes[id], weights.clone());
        }
        for (root, player) in &self.players {
            let mut mixer = AnimationMixer::new();
            mixer.time_scale = player.time_scale;
            mixer.enabled = player.enabled;
            let mut rig = Rig {
                bones: Vec::new(),
                bone_paths: Vec::new(),
            };
            let mut indices = HashMap::new();
            let mut pause_after_initial_pose = Vec::new();
            for (name, data) in &player.actions {
                let mut clip = self.clips[&data.clip].to_runtime()?;
                // An action's explicit name is independent of the shared clip's label.
                clip.name.clone_from(name);
                let mut bindings = Vec::new();
                for (track_index, target) in data.targets.iter().enumerate() {
                    let handle = nodes[target];
                    let bone_index = *indices.entry(handle).or_insert_with(|| {
                        let index = rig.bones.len();
                        rig.bones.push(handle);
                        rig.bone_paths.push(vec![target.clone()]);
                        index
                    });
                    if let AnimationValues::MorphWeights(values) =
                        &self.clips[&data.clip].tracks[track_index].values
                    {
                        validate_morph_target(scene, assets, handle, values[0].len())?;
                    }
                    bindings.push(TrackBinding {
                        track_index,
                        bone_index,
                        target: clip.tracks[track_index].meta.target,
                    });
                }
                let mut action = AnimationAction::new(Arc::new(clip));
                action.clip_binding = ClipBinding { bindings };
                action.enabled = false;
                action.weight = data.weight;
                action.time = data.start_time;
                action.time_scale = data.time_scale;
                action.loop_mode = data.loop_mode.into();
                let playback_policy = data.playback_policy.into();
                let sample_paused = data.enabled
                    && playback_policy == PlaybackPolicy::FrameCrossings
                    && action.loop_mode != LoopMode::PingPong;
                action.set_playback_policy(playback_policy);
                // The runtime can keep a zero limit when switching policies.
                if playback_policy == PlaybackPolicy::CyclePhase && data.loop_limit == Some(0) {
                    action.set_playback_policy(PlaybackPolicy::FrameCrossings);
                    action.set_loop_limit(Some(0));
                    action.set_playback_policy(playback_policy);
                } else {
                    action.set_loop_limit(data.loop_limit);
                }
                action.event_layer = data.event_layer;
                let handle = mixer.add_action(action);
                if data.enabled {
                    mixer.play(name);
                    let control = mixer
                        .get_control(handle)
                        .expect("new action")
                        .set_time(data.start_time)
                        .set_time_scale(data.time_scale)
                        .set_weight(data.weight)
                        .set_loop_mode(data.loop_mode.into());
                    if sample_paused {
                        // Sample the authored pose without counting its end as a crossing.
                        control.pause();
                    }
                }
                if sample_paused != data.paused {
                    pause_after_initial_pose.push((handle, data.paused));
                }
            }
            mixer.set_rig(rig);
            mixer.update(0.0, scene);
            for (handle, paused) in pause_after_initial_pose {
                let control = mixer.get_control(handle).expect("new action");
                if paused {
                    control.pause();
                } else {
                    control.resume();
                }
            }
            scene.animation_mixers.insert(nodes[root], mixer);
        }
        if !self.sequences.is_empty() || !scene.animation_sequences.is_empty() {
            self.install_sequences(scene, nodes)?;
        }
        scene.sync_morph_weights();
        scene.update_matrix_world();
        scene.update_skeletons();
        Ok(())
    }

    /// Captures editable parameters and native clip data. Current playback time
    /// and automatically changed paused/enabled flags do not overwrite saved
    /// startup configuration. Edit `SceneBindings.animation` for startup changes.
    pub fn capture(
        scene: &Scene,
        assets: &AssetServer,
        nodes: &BTreeMap<NodeId, NodeHandle>,
        authored: Option<&Self>,
    ) -> Result<Self> {
        let reverse: HashMap<_, _> = nodes
            .iter()
            .map(|(id, handle)| (*handle, id.clone()))
            .collect();
        let id_of = |handle: NodeHandle| {
            reverse
                .get(&handle)
                .cloned()
                .ok_or_else(|| invalid("animation refers to an unregistered/missing scene node"))
        };
        let mut result = Self::default();
        if let Some(authored) = authored {
            result.clips.clone_from(&authored.clips);
        }
        let mut captured_clips = BTreeSet::new();
        let mut skeleton_ids: HashMap<SkeletonKey, String> = HashMap::new();
        for (key, skeleton) in &scene.skeleton_pool {
            let mut id = authored
                .and_then(|a| {
                    a.skeletons
                        .keys()
                        .find(|id| skeleton_uuid(id) == skeleton.id)
                })
                .cloned()
                .unwrap_or_else(|| format!("skeleton/{}", skeleton.id));
            while result.skeletons.contains_key(&id) {
                id.push_str("/copy");
            }
            result.skeletons.insert(
                id.clone(),
                SkeletonDocument {
                    name: skeleton.name.clone(),
                    bones: skeleton
                        .bones
                        .iter()
                        .map(|handle| id_of(*handle))
                        .collect::<Result<_>>()?,
                    inverse_bind_matrices: skeleton
                        .inverse_bind_matrices()
                        .iter()
                        .map(|value| Mat4::from(*value).to_cols_array())
                        .collect(),
                    root_bone_index: skeleton.root_bone_index(),
                },
            );
            skeleton_ids.insert(key, id);
        }
        for (node, skin) in &scene.skins {
            result.skins.insert(
                id_of(node)?,
                SkinDocument {
                    skeleton: skeleton_ids
                        .get(&skin.skeleton)
                        .cloned()
                        .ok_or_else(|| invalid("skin references a missing skeleton"))?,
                    bind_mode: match skin.bind_mode {
                        BindMode::Attached => SkinBindMode::Attached,
                        BindMode::Detached => SkinBindMode::Detached,
                    },
                    bind_matrix_inv: Mat4::from(skin.bind_matrix_inv).to_cols_array(),
                },
            );
        }
        for (node, transform) in &scene.rest_transforms {
            result
                .rest_transforms
                .insert(id_of(node)?, TransformDocument::from_runtime(transform)?);
        }
        let mut animated_morph_nodes = BTreeSet::new();
        for (root, mixer) in &scene.animation_mixers {
            let root_id = id_of(root)?;
            let prior_player = authored.and_then(|a| a.players.get(&root_id));
            let mut player = AnimationPlayerDocument {
                time_scale: mixer.time_scale,
                enabled: mixer.enabled,
                actions: BTreeMap::new(),
            };
            for (_, action) in mixer.actions() {
                let name = action.clip().name.clone();
                if player.actions.contains_key(&name) {
                    return Err(invalid(
                        "animation actions require unique names within a player",
                    ));
                }
                let prior_action = prior_player.and_then(|player| player.actions.get(&name));
                let mut clip = AnimationClipDocument::from_runtime(action.clip())?;
                if let Some(prior) =
                    prior_action.and_then(|a| authored.and_then(|doc| doc.clips.get(&a.clip)))
                {
                    clip.name.clone_from(&prior.name);
                }
                let clip_id = prior_action.map_or_else(
                    || {
                        format!(
                            "clip/{}",
                            uuid::Uuid::new_v5(
                                &uuid::Uuid::NAMESPACE_URL,
                                &serde_json::to_vec(&clip).expect("finite clip")
                            )
                        )
                    },
                    |a| a.clip.clone(),
                );
                if captured_clips.contains(&clip_id)
                    && result
                        .clips
                        .get(&clip_id)
                        .is_some_and(|existing| *existing != clip)
                {
                    return Err(invalid(
                        "one clip ID refers to diverging runtime clip edits",
                    ));
                }
                let mut targets = vec![None; clip.tracks.len()];
                for binding in &action.clip_binding.bindings {
                    let slot = targets
                        .get_mut(binding.track_index)
                        .ok_or_else(|| invalid("clip binding track index is out of range"))?;
                    if slot.is_some()
                        || clip.tracks[binding.track_index].property != binding.target.into()
                    {
                        return Err(invalid("duplicate or mismatched animation track binding"));
                    }
                    let handle = *mixer
                        .rig()
                        .bones
                        .get(binding.bone_index)
                        .ok_or_else(|| invalid("clip binding bone index is out of range"))?;
                    let node = id_of(handle)?;
                    if binding.target == TargetPath::Weights {
                        animated_morph_nodes.insert(node.clone());
                    } else if !result.rest_transforms.contains_key(&node) {
                        let transform = scene
                            .node(handle)
                            .ok_or_else(|| invalid("animation target missing"))?
                            .transform;
                        result
                            .rest_transforms
                            .insert(node.clone(), TransformDocument::from_runtime(&transform)?);
                    }
                    *slot = Some(node);
                }
                let targets = targets
                    .into_iter()
                    .map(|value| {
                        value.ok_or_else(|| {
                            invalid("an animation track has no explicit stable node binding")
                        })
                    })
                    .collect::<Result<_>>()?;
                result.clips.insert(clip_id.clone(), clip);
                captured_clips.insert(clip_id.clone());
                player.actions.insert(
                    name,
                    AnimationActionDocument {
                        clip: clip_id,
                        targets,
                        start_time: prior_action.map_or(0.0, |a| a.start_time),
                        time_scale: action.time_scale,
                        weight: action.weight,
                        loop_mode: action.loop_mode.into(),
                        playback_policy: action.playback_policy().into(),
                        loop_limit: action.loop_limit(),
                        event_layer: action.event_layer,
                        enabled: prior_action.map_or(action.enabled, |a| a.enabled),
                        paused: prior_action.map_or(action.paused, |a| a.paused),
                    },
                );
            }
            result.players.insert(root_id, player);
        }
        for (handle, weights) in &scene.morph_weights {
            let id = id_of(handle)?;
            let weights = if animated_morph_nodes.contains(&id) {
                authored
                    .and_then(|a| a.morph_weights.get(&id))
                    .or_else(|| scene.rest_morph_weights.get(handle))
                    .unwrap_or(weights)
            } else {
                weights
            };
            validate_morph_target(scene, assets, handle, weights.len())?;
            result.morph_weights.insert(id, weights.clone());
        }
        // Directly authored Mesh weights are also retained if no node-level owner
        // supplies them. Split primitive children inherit their parent's weights.
        for (handle, mesh) in &scene.meshes {
            if mesh.morph_target_influences().is_empty() {
                continue;
            }
            let id = id_of(handle)?;
            if result.morph_weights.contains_key(&id) {
                continue;
            }
            let inherited = scene
                .node(handle)
                .and_then(myth_scene::Node::parent)
                .is_some_and(|parent| {
                    scene.split_primitive_tags.contains_key(handle)
                        && reverse
                            .get(&parent)
                            .is_some_and(|id| result.morph_weights.contains_key(id))
                });
            if !inherited {
                result
                    .morph_weights
                    .insert(id, mesh.morph_target_influences().to_vec());
            }
        }
        let node_docs: Vec<_> = nodes.keys().map(NodeDocument::new).collect();
        result.capture_sequences(scene, nodes, authored)?;
        result.validate(&node_docs)?;
        Ok(result)
    }
}

fn skeleton_uuid(id: &str) -> uuid::Uuid {
    uuid::Uuid::new_v5(
        &uuid::Uuid::NAMESPACE_URL,
        format!("myth-scene-skeleton:{id}").as_bytes(),
    )
}

fn validate_morph_target(
    scene: &Scene,
    assets: &AssetServer,
    node: NodeHandle,
    count: usize,
) -> Result<()> {
    let meshes: Vec<_> = if let Some(mesh) = scene.mesh(node) {
        vec![mesh]
    } else {
        scene
            .node(node)
            .into_iter()
            .flat_map(myth_scene::Node::children)
            .filter(|child| scene.split_primitive_tags.contains_key(**child))
            .filter_map(|child| scene.mesh(*child))
            .collect()
    };
    if meshes.is_empty() {
        return Err(invalid(
            "morph weights target a node without morph geometry",
        ));
    }
    for mesh in meshes {
        let geometry = assets
            .geometries
            .get(mesh.geometry)
            .ok_or_else(|| SceneIoError::Asset("morph geometry is unavailable".into()))?;
        if geometry.morph_target_count() as usize != count {
            return Err(invalid(
                "morph weight count does not match geometry target count",
            ));
        }
    }
    Ok(())
}
