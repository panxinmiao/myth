//! Atomic animation document edits. Persistent node references and key/value
//! ordering are maintained together; no operation mutates its input document.

use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation, AnimationProperty,
    AnimationTrackDocument, AnimationValues, NodeId, Result, SceneDocument, SceneIoError,
    TransformDocument,
};

/// Local transform channels recorded together in one document transaction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrsChannels {
    pub translation: bool,
    pub rotation: bool,
    pub scale: bool,
}

impl TrsChannels {
    pub const ALL: Self = Self {
        translation: true,
        rotation: true,
        scale: true,
    };
    pub const TR: Self = Self {
        translation: true,
        rotation: true,
        scale: false,
    };

    #[must_use]
    pub const fn is_empty(self) -> bool {
        !self.translation && !self.rotation && !self.scale
    }

    fn properties(self) -> impl Iterator<Item = AnimationProperty> {
        [
            (self.translation, AnimationProperty::Translation),
            (self.rotation, AnimationProperty::Rotation),
            (self.scale, AnimationProperty::Scale),
        ]
        .into_iter()
        .filter_map(|(enabled, property)| enabled.then_some(property))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipReference {
    pub player: NodeId,
    pub action: String,
}

/// Action references in stable player/name order. An absent clip has no uses.
#[must_use]
pub fn clip_references(document: &SceneDocument, clip: &str) -> Vec<ClipReference> {
    document
        .animation
        .players
        .iter()
        .flat_map(|(player, value)| {
            value
                .actions
                .iter()
                .filter(move |(_, value)| value.clip == clip)
                .map(move |(action, _)| ClipReference {
                    player: player.clone(),
                    action: action.clone(),
                })
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
pub enum KeyValue {
    Vector3([f32; 3]),
    Quaternion([f32; 4]),
    Weights(Vec<f32>),
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Animation authoring: {message}"))
}

fn readonly_cubic() -> SceneIoError {
    SceneIoError::Unsupported(
        "CubicSpline keyframes and interpolation are read only; tangent editing is not available"
            .into(),
    )
}

fn validate_result(document: &SceneDocument) -> Result<()> {
    document.validate()?;
    // The IO document's structural validation checks each weight track's own
    // width. Authoring additionally checks every action target's neutral width.
    for player in document.animation.players.values() {
        for action in player.actions.values() {
            let clip = &document.animation.clips[&action.clip];
            for (track, target) in clip.tracks.iter().zip(&action.targets) {
                if let AnimationValues::MorphWeights(values) = &track.values {
                    let width = values.first().map_or(0, Vec::len);
                    if document
                        .animation
                        .morph_weights
                        .get(target)
                        .is_none_or(|weights| weights.len() != width)
                    {
                        return Err(invalid(format!(
                            "Morph target '{target}' does not have {width} authored weights"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn edit_clip(
    document: &SceneDocument,
    clip: &str,
    edit: impl FnOnce(&mut AnimationClipDocument) -> Result<()>,
) -> Result<SceneDocument> {
    document.validate()?;
    let mut candidate = document.clone();
    let value = candidate
        .animation
        .clips
        .get_mut(clip)
        .ok_or_else(|| invalid(format!("clip '{clip}' does not exist")))?;
    edit(value)?;
    validate_result(&candidate)?;
    Ok(candidate)
}

/// Copy an asset without rebinding any actions, retaining all keys, events and
/// CubicSpline tangents. The caller chooses its stable identity and display name.
pub fn duplicate_clip(
    document: &SceneDocument,
    clip: &str,
    new_id: &str,
    new_name: &str,
) -> Result<SceneDocument> {
    document.validate()?;
    if document.animation.clips.contains_key(new_id) {
        return Err(invalid(format!("clip '{new_id}' already exists")));
    }
    if new_name.trim().is_empty() {
        return Err(invalid("a duplicated clip needs a display name"));
    }
    let mut copied = document
        .animation
        .clips
        .get(clip)
        .ok_or_else(|| invalid(format!("clip '{clip}' does not exist")))?
        .clone();
    copied.name = new_name.into();
    let mut candidate = document.clone();
    candidate.animation.clips.insert(new_id.into(), copied);
    validate_result(&candidate)?;
    Ok(candidate)
}

/// Create a private clip for exactly one action. Other actions, the chosen
/// action's targets and all of its playback settings remain unchanged.
pub fn make_clip_unique(
    document: &SceneDocument,
    player: &str,
    action: &str,
) -> Result<SceneDocument> {
    let clip = action_clip(document, player, action)?;
    let source = document
        .animation
        .clips
        .get(clip)
        .ok_or_else(|| invalid("action clip is missing"))?;
    let id = format!("editor-clip-{}", uuid::Uuid::new_v4());
    let name = if source.name.is_empty() {
        "Clip (copy)".into()
    } else {
        format!("{} (copy)", source.name)
    };
    let mut candidate = duplicate_clip(document, clip, &id, &name)?;
    candidate
        .animation
        .players
        .get_mut(player)
        .expect("player was resolved")
        .actions
        .get_mut(action)
        .expect("action was resolved")
        .clip = id;
    validate_result(&candidate)?;
    Ok(candidate)
}

/// Rename the display name without changing the clip identity or its bindings.
pub fn rename_clip(document: &SceneDocument, clip: &str, new_name: &str) -> Result<SceneDocument> {
    if new_name.trim().is_empty() {
        return Err(invalid("a clip needs a display name"));
    }
    edit_clip(document, clip, |value| {
        value.name = new_name.into();
        Ok(())
    })
}

/// Change one action's name, preserving its private/shared clip and startup.
pub fn rename_action(
    document: &SceneDocument,
    player: &str,
    action: &str,
    new_name: &str,
) -> Result<SceneDocument> {
    document.validate()?;
    action_clip(document, player, action)?;
    if new_name.trim().is_empty() {
        return Err(invalid("an action needs a name"));
    }
    if action != new_name
        && document.animation.players[player]
            .actions
            .contains_key(new_name)
    {
        return Err(invalid(format!("action '{new_name}' already exists")));
    }
    let mut candidate = document.clone();
    let actions = &mut candidate
        .animation
        .players
        .get_mut(player)
        .expect("player was resolved")
        .actions;
    let value = actions.remove(action).expect("action was resolved");
    actions.insert(new_name.into(), value);
    validate_result(&candidate)?;
    Ok(candidate)
}

fn unused_action_name(
    actions: &std::collections::BTreeMap<String, AnimationActionDocument>,
    preferred: &str,
) -> String {
    if !actions.contains_key(preferred) {
        return preferred.into();
    }
    (2..=actions.len() + 2)
        .map(|index| format!("{preferred} {index}"))
        .find(|name| !actions.contains_key(name))
        .expect("bounded names outnumber occupied names")
}

/// Duplicate an action with its own complete clip. The copy starts disabled so
/// creating it cannot immediately blend a second motion into the original.
pub fn duplicate_action(
    document: &SceneDocument,
    player: &str,
    action: &str,
) -> Result<SceneDocument> {
    document.validate()?;
    let source_id = action_clip(document, player, action)?;
    let source = &document.animation.clips[source_id];
    let id = format!("editor-clip-{}", uuid::Uuid::new_v4());
    let name = if source.name.is_empty() {
        "Animation (copy)".into()
    } else {
        format!("{} (copy)", source.name)
    };
    let mut candidate = duplicate_clip(document, source_id, &id, &name)?;
    let actions = &mut candidate
        .animation
        .players
        .get_mut(player)
        .expect("player was resolved")
        .actions;
    let mut copied = actions[action].clone();
    copied.clip = id;
    copied.enabled = false;
    let name = unused_action_name(actions, &format!("{action} (copy)"));
    actions.insert(name, copied);
    validate_result(&candidate)?;
    Ok(candidate)
}

/// Remove one action. Optionally remove its clip only when this was its final
/// reference. Keep empty players and rest defaults: their settings/defaults may
/// be reused, and this operation does not garbage-collect other scene data.
pub fn remove_action(
    document: &SceneDocument,
    player: &str,
    action: &str,
    remove_unused_clip: bool,
) -> Result<SceneDocument> {
    document.validate()?;
    let clip = action_clip(document, player, action)?.to_owned();
    let mut candidate = document.clone();
    candidate
        .animation
        .players
        .get_mut(player)
        .expect("player was resolved")
        .actions
        .remove(action);
    if remove_unused_clip && clip_references(&candidate, &clip).is_empty() {
        candidate.animation.clips.remove(&clip);
    }
    validate_result(&candidate)?;
    Ok(candidate)
}

/// Delete an unused clip. Referencing actions must first be removed or rebound.
pub fn delete_clip(document: &SceneDocument, clip: &str) -> Result<SceneDocument> {
    document.validate()?;
    if !document.animation.clips.contains_key(clip) {
        return Err(invalid(format!("clip '{clip}' does not exist")));
    }
    let uses = clip_references(document, clip);
    if !uses.is_empty() {
        return Err(invalid(format!(
            "clip '{clip}' is still referenced by {} action(s); remove or rebind them first",
            uses.len()
        )));
    }
    let mut candidate = document.clone();
    candidate.animation.clips.remove(clip);
    validate_result(&candidate)?;
    Ok(candidate)
}

pub fn set_clip_duration(
    document: &SceneDocument,
    clip: &str,
    duration: f32,
) -> Result<SceneDocument> {
    edit_clip(document, clip, |value| {
        if !duration.is_finite() || duration < 0.0 {
            return Err(invalid("clip duration must be finite and nonnegative"));
        }
        if value
            .tracks
            .iter()
            .any(|track| track.times.last().is_some_and(|time| *time > duration))
            || value.events.iter().any(|event| event.time > duration)
        {
            return Err(invalid(
                "clip duration cannot truncate existing keys or events",
            ));
        }
        value.duration = duration;
        Ok(())
    })
}

pub fn set_track_interpolation(
    document: &SceneDocument,
    clip: &str,
    track: usize,
    interpolation: AnimationInterpolation,
) -> Result<SceneDocument> {
    edit_clip(document, clip, |value| {
        let track = value
            .tracks
            .get_mut(track)
            .ok_or_else(|| invalid("track no longer exists"))?;
        if track.interpolation != interpolation
            && (track.interpolation == AnimationInterpolation::CubicSpline
                || interpolation == AnimationInterpolation::CubicSpline)
        {
            return Err(readonly_cubic());
        }
        track.interpolation = interpolation;
        Ok(())
    })
}

fn validate_time(time: f32) -> Result<()> {
    if !time.is_finite() || time < 0.0 {
        return Err(invalid("key time must be finite and nonnegative"));
    }
    Ok(())
}

fn normalize_rotation(value: [f32; 4]) -> Result<[f32; 4]> {
    if !value.iter().all(|v| v.is_finite()) {
        return Err(invalid("quaternion key contains a nonfinite value"));
    }
    // Accumulate in f64 so finite large/subnormal input can be normalized.
    let length = value
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt();
    if length == 0.0 {
        return Err(invalid("a rotation key cannot be a zero quaternion"));
    }
    Ok(value.map(|v| (f64::from(v) / length) as f32))
}

fn prepare_value(track: &AnimationTrackDocument, value: KeyValue) -> Result<KeyValue> {
    match (track.property, value) {
        (AnimationProperty::Translation | AnimationProperty::Scale, KeyValue::Vector3(value)) => {
            if !value.iter().all(|v| v.is_finite()) {
                return Err(invalid("vector key contains a nonfinite value"));
            }
            Ok(KeyValue::Vector3(value))
        }
        (AnimationProperty::Rotation, KeyValue::Quaternion(value)) => {
            Ok(KeyValue::Quaternion(normalize_rotation(value)?))
        }
        (AnimationProperty::Weights, KeyValue::Weights(value)) => {
            let AnimationValues::MorphWeights(existing) = &track.values else {
                return Err(invalid("weight track has incompatible values"));
            };
            let width = existing.first().map_or(0, Vec::len);
            if value.len() != width || width == 0 || !value.iter().all(|v| v.is_finite()) {
                return Err(invalid(format!("Morph key requires {width} finite values")));
            }
            Ok(KeyValue::Weights(value))
        }
        _ => Err(invalid(
            "key value does not match the selected track property",
        )),
    }
}

fn keys(track: &AnimationTrackDocument) -> Result<Vec<(f32, KeyValue)>> {
    if track.interpolation == AnimationInterpolation::CubicSpline {
        return Err(readonly_cubic());
    }
    let values: Vec<_> = match &track.values {
        AnimationValues::Vector3(values) => values.iter().copied().map(KeyValue::Vector3).collect(),
        AnimationValues::Quaternion(values) => {
            values.iter().copied().map(KeyValue::Quaternion).collect()
        }
        AnimationValues::MorphWeights(values) => {
            values.iter().cloned().map(KeyValue::Weights).collect()
        }
    };
    Ok(track.times.iter().copied().zip(values).collect())
}

fn write_keys(track: &mut AnimationTrackDocument, keys: Vec<(f32, KeyValue)>) -> Result<()> {
    track.times = keys.iter().map(|(time, _)| *time).collect();
    track.values = match track.property {
        AnimationProperty::Translation | AnimationProperty::Scale => AnimationValues::Vector3(
            keys.into_iter()
                .map(|(_, value)| {
                    if let KeyValue::Vector3(value) = value {
                        Ok(value)
                    } else {
                        Err(invalid("vector key type mismatch"))
                    }
                })
                .collect::<Result<_>>()?,
        ),
        AnimationProperty::Rotation => AnimationValues::Quaternion(
            keys.into_iter()
                .map(|(_, value)| {
                    if let KeyValue::Quaternion(value) = value {
                        Ok(value)
                    } else {
                        Err(invalid("rotation key type mismatch"))
                    }
                })
                .collect::<Result<_>>()?,
        ),
        AnimationProperty::Weights => AnimationValues::MorphWeights(
            keys.into_iter()
                .map(|(_, value)| {
                    if let KeyValue::Weights(value) = value {
                        Ok(value)
                    } else {
                        Err(invalid("Morph key type mismatch"))
                    }
                })
                .collect::<Result<_>>()?,
        ),
    };
    Ok(())
}

#[allow(
    clippy::float_cmp,
    reason = "exact timestamps define key collisions; nearby keys must remain distinct"
)]
fn insert_key(keys: &mut Vec<(f32, KeyValue)>, time: f32, value: KeyValue) {
    // All stored times were validated, and the requested time is finite.
    let index = keys.partition_point(|(existing, _)| *existing < time);
    if keys
        .get(index)
        .is_some_and(|(existing, _)| *existing == time)
    {
        keys[index] = (time, value);
    } else {
        keys.insert(index, (time, value));
    }
}

/// Insert in strict time order, or replace the value at exactly this timestamp.
/// Keys beyond the current end extend duration without moving any other keys.
pub fn upsert_key(
    document: &SceneDocument,
    clip: &str,
    track: usize,
    time: f32,
    value: KeyValue,
) -> Result<SceneDocument> {
    validate_time(time)?;
    edit_clip(document, clip, |clip| {
        let track = clip
            .tracks
            .get_mut(track)
            .ok_or_else(|| invalid("track no longer exists"))?;
        let mut values = keys(track)?;
        let value = prepare_value(track, value)?;
        insert_key(&mut values, time, value);
        write_keys(track, values)?;
        clip.duration = clip.duration.max(time);
        Ok(())
    })
}

#[allow(
    clippy::float_cmp,
    reason = "the selected timestamp identifies the exact key in a document snapshot"
)]
fn check_selected_key(
    track: &AnimationTrackDocument,
    index: usize,
    expected_time: f32,
) -> Result<()> {
    if track
        .times
        .get(index)
        .is_none_or(|time| *time != expected_time)
    {
        return Err(invalid(
            "selected key changed or was removed; refresh the key selection",
        ));
    }
    Ok(())
}

/// Move a key with a stale-selection guard. Landing on another key replaces it
/// with the moving key's value; all other time/value pairs retain their order.
pub fn move_key(
    document: &SceneDocument,
    clip: &str,
    track: usize,
    key: usize,
    expected_time: f32,
    new_time: f32,
) -> Result<SceneDocument> {
    validate_time(new_time)?;
    edit_clip(document, clip, |clip| {
        let track = clip
            .tracks
            .get_mut(track)
            .ok_or_else(|| invalid("track no longer exists"))?;
        let mut values = keys(track)?;
        check_selected_key(track, key, expected_time)?;
        let (_, value) = values.remove(key);
        insert_key(&mut values, new_time, value);
        write_keys(track, values)?;
        clip.duration = clip.duration.max(new_time);
        Ok(())
    })
}

pub fn delete_key(
    document: &SceneDocument,
    clip: &str,
    track: usize,
    key: usize,
    expected_time: f32,
) -> Result<SceneDocument> {
    edit_clip(document, clip, |clip| {
        let track = clip
            .tracks
            .get_mut(track)
            .ok_or_else(|| invalid("track no longer exists"))?;
        let mut values = keys(track)?;
        check_selected_key(track, key, expected_time)?;
        if values.len() == 1 {
            return Err(invalid("a track must retain at least one key"));
        }
        values.remove(key);
        write_keys(track, values)
    })
}

fn authored_pose(
    document: &SceneDocument,
    target: &str,
    property: AnimationProperty,
) -> Result<KeyValue> {
    let node = document
        .nodes
        .iter()
        .find(|node| node.id == target)
        .ok_or_else(|| invalid(format!("node '{target}' does not exist")))?;
    match property {
        AnimationProperty::Translation => Ok(KeyValue::Vector3(node.transform.translation)),
        AnimationProperty::Scale => Ok(KeyValue::Vector3(node.transform.scale)),
        AnimationProperty::Rotation => Ok(KeyValue::Quaternion(node.transform.rotation)),
        AnimationProperty::Weights => {
            let weights = document
                .animation
                .morph_weights
                .get(target)
                .filter(|weights| !weights.is_empty())
                .ok_or_else(|| invalid("the selected node has no authored Morph weights"))?;
            Ok(KeyValue::Weights(weights.clone()))
        }
    }
}

pub fn record_node_pose_at_time(
    document: &SceneDocument,
    clip: &str,
    track: usize,
    target: &str,
    time: f32,
) -> Result<SceneDocument> {
    let property = document
        .animation
        .clips
        .get(clip)
        .and_then(|clip| clip.tracks.get(track))
        .ok_or_else(|| invalid("clip or track does not exist"))?
        .property;
    if !document
        .animation
        .players
        .values()
        .flat_map(|player| player.actions.values())
        .any(|action| {
            action.clip == clip && action.targets.get(track).is_some_and(|id| id == target)
        })
    {
        return Err(invalid(
            "recording requires a node bound to this clip's selected track",
        ));
    }
    upsert_key(
        document,
        clip,
        track,
        time,
        authored_pose(document, target, property)?,
    )
}

/// Record explicitly supplied local TRS into one action's private clip.
///
/// Matching channels are replaced/inserted at exactly `time`; unrelated keys,
/// targets, events and channels retain their data. Missing tracks start with the
/// node's authored pose at zero before the requested key is inserted. Existing
/// default/rest transforms are never replaced by the recorded pose. A first
/// animated target receives only a missing rest default from its authored TRS.
pub fn record_transform(
    document: &SceneDocument,
    player: &str,
    action: &str,
    target: &str,
    time: f32,
    pose: &TransformDocument,
    channels: TrsChannels,
) -> Result<SceneDocument> {
    document.validate()?;
    validate_time(time)?;
    if channels.is_empty() {
        return Err(invalid("choose at least one transform channel to record"));
    }
    let mut pose = pose.clone();
    pose.rotation = normalize_rotation(pose.rotation)?;
    pose.validate()?;
    if !document.nodes.iter().any(|node| node.id == target) {
        return Err(invalid(format!("node '{target}' does not exist")));
    }
    let clip_id = exclusive_clip(document, player, action)?;
    let source_clip = &document.animation.clips[&clip_id];
    let source_action = &document.animation.players[player].actions[action];
    let mut edits = Vec::new();
    for property in channels.properties() {
        let mut matching = source_clip
            .tracks
            .iter()
            .zip(&source_action.targets)
            .enumerate()
            .filter(|(_, (track, id))| id.as_str() == target && track.property == property);
        let existing = matching.next().map(|(index, _)| index);
        if matching.next().is_some() {
            return Err(invalid(format!(
                "multiple {property:?} tracks target '{target}'; resolve their bindings before recording"
            )));
        }
        if existing.is_some_and(|index| {
            source_clip.tracks[index].interpolation == AnimationInterpolation::CubicSpline
        }) {
            return Err(readonly_cubic());
        }
        let value = match property {
            AnimationProperty::Translation => KeyValue::Vector3(pose.translation),
            AnimationProperty::Rotation => KeyValue::Quaternion(pose.rotation),
            AnimationProperty::Scale => KeyValue::Vector3(pose.scale),
            AnimationProperty::Weights => unreachable!("TRS channel list"),
        };
        edits.push((property, existing, value));
    }

    // Clone once for the complete pose rather than once for every channel.
    let mut candidate = document.clone();
    let animation = &mut candidate.animation;
    let clip = animation
        .clips
        .get_mut(&clip_id)
        .expect("clip was resolved");
    let action = animation
        .players
        .get_mut(player)
        .expect("player was resolved")
        .actions
        .get_mut(action)
        .expect("action was resolved");
    for (property, existing, value) in edits {
        let index = if let Some(index) = existing {
            index
        } else {
            clip.tracks.push(pose_track(document, target, property)?);
            action.targets.push(target.into());
            clip.tracks.len() - 1
        };
        let track = &mut clip.tracks[index];
        let mut values = keys(track)?;
        insert_key(&mut values, time, prepare_value(track, value)?);
        write_keys(track, values)?;
    }
    clip.duration = clip.duration.max(time);
    retain_rest_pose(&mut candidate, target, AnimationProperty::Translation);
    validate_result(&candidate)?;
    Ok(candidate)
}

fn action_clip<'a>(document: &'a SceneDocument, player: &str, action: &str) -> Result<&'a str> {
    document
        .animation
        .players
        .get(player)
        .and_then(|player| player.actions.get(action))
        .map(|action| action.clip.as_str())
        .ok_or_else(|| invalid("player or action does not exist"))
}

fn exclusive_clip(document: &SceneDocument, player: &str, action: &str) -> Result<String> {
    let clip = action_clip(document, player, action)?;
    let references = document
        .animation
        .players
        .values()
        .flat_map(|player| player.actions.values())
        .filter(|action| action.clip == clip)
        .count();
    if references != 1 {
        return Err(SceneIoError::Unsupported(
            "Changing a shared clip's tracks requires Make unique for this action first".into(),
        ));
    }
    Ok(clip.into())
}

fn pose_track(
    document: &SceneDocument,
    target: &str,
    property: AnimationProperty,
) -> Result<AnimationTrackDocument> {
    let values = match authored_pose(document, target, property)? {
        KeyValue::Vector3(value) => AnimationValues::Vector3(vec![value]),
        KeyValue::Quaternion(value) => AnimationValues::Quaternion(vec![value]),
        KeyValue::Weights(value) => AnimationValues::MorphWeights(vec![value]),
    };
    Ok(AnimationTrackDocument {
        property,
        source_path: vec![target.into()],
        interpolation: AnimationInterpolation::Linear,
        times: vec![0.0],
        values,
    })
}

fn retain_rest_pose(document: &mut SceneDocument, target: &str, property: AnimationProperty) {
    if property != AnimationProperty::Weights {
        let transform = document
            .nodes
            .iter()
            .find(|node| node.id == target)
            .expect("pose target was resolved")
            .transform
            .clone();
        document
            .animation
            .rest_transforms
            .entry(target.into())
            .or_insert(transform);
    }
}

/// Add a pose track and its corresponding action target in the same transaction.
/// Track structure edits require a private clip to avoid implicit rebinding.
pub fn add_track(
    document: &SceneDocument,
    player: &str,
    action: &str,
    target: &str,
    property: AnimationProperty,
) -> Result<SceneDocument> {
    document.validate()?;
    let clip_id = exclusive_clip(document, player, action)?;
    let original_clip = document
        .animation
        .clips
        .get(&clip_id)
        .ok_or_else(|| invalid("clip is missing"))?;
    let original_action = &document.animation.players[player].actions[action];
    if original_clip
        .tracks
        .iter()
        .zip(&original_action.targets)
        .any(|(track, id)| id == target && track.property == property)
    {
        return Err(invalid(
            "this action already has a track for the node property",
        ));
    }
    let track = pose_track(document, target, property)?;
    let mut candidate = document.clone();
    candidate
        .animation
        .clips
        .get_mut(&clip_id)
        .expect("clip was resolved")
        .tracks
        .push(track);
    candidate
        .animation
        .players
        .get_mut(player)
        .expect("player was resolved")
        .actions
        .get_mut(action)
        .expect("action was resolved")
        .targets
        .push(target.into());
    retain_rest_pose(&mut candidate, target, property);
    validate_result(&candidate)?;
    Ok(candidate)
}

pub fn remove_track(
    document: &SceneDocument,
    player: &str,
    action: &str,
    track: usize,
) -> Result<SceneDocument> {
    document.validate()?;
    let clip_id = exclusive_clip(document, player, action)?;
    let mut candidate = document.clone();
    let clip = candidate
        .animation
        .clips
        .get_mut(&clip_id)
        .ok_or_else(|| invalid("clip is missing"))?;
    if track >= clip.tracks.len() {
        return Err(invalid("track no longer exists"));
    }
    if clip.tracks.len() == 1 {
        return Err(invalid("a clip must retain at least one track"));
    }
    clip.tracks.remove(track);
    candidate
        .animation
        .players
        .get_mut(player)
        .expect("player was resolved")
        .actions
        .get_mut(action)
        .expect("action was resolved")
        .targets
        .remove(track);
    // Rest defaults can be used by other actions; retaining them is intentional.
    validate_result(&candidate)?;
    Ok(candidate)
}

/// Start authoring from a node's current document pose, including nodes without
/// existing animation. Existing players and actions retain their configuration.
pub fn create_clip_for_node(
    document: &SceneDocument,
    node: &str,
    property: AnimationProperty,
) -> Result<SceneDocument> {
    document.validate()?;
    let track = pose_track(document, node, property)?;
    let name = match property {
        AnimationProperty::Translation => "Translation",
        AnimationProperty::Rotation => "Rotation",
        AnimationProperty::Scale => "Scale",
        AnimationProperty::Weights => "Morph",
    };
    let id = format!("editor-clip-{}", uuid::Uuid::new_v4());
    let mut candidate = document.clone();
    candidate.animation.clips.insert(
        id.clone(),
        AnimationClipDocument {
            name: name.into(),
            duration: 1.0,
            tracks: vec![track],
            events: Vec::new(),
        },
    );
    let player = candidate.animation.players.entry(node.into()).or_default();
    let action_name = if player.actions.contains_key(name) {
        (2..=player.actions.len() + 2)
            .map(|index| format!("{name} {index}"))
            .find(|name| !player.actions.contains_key(name))
            .expect("bounded names outnumber occupied names")
    } else {
        name.into()
    };
    player.actions.insert(
        action_name,
        AnimationActionDocument::new(id, vec![node.into()]),
    );
    retain_rest_pose(&mut candidate, node, property);
    validate_result(&candidate)?;
    Ok(candidate)
}

/// Create one clip/action with all selected local channels and an initial pose
/// at time zero. Callers normally choose TR for a camera and ALL for other nodes.
pub fn create_transform_clip(
    document: &SceneDocument,
    node: &str,
    channels: TrsChannels,
) -> Result<SceneDocument> {
    document.validate()?;
    if channels.is_empty() {
        return Err(invalid("choose at least one transform channel"));
    }
    let target = document
        .nodes
        .iter()
        .find(|target| target.id == node)
        .ok_or_else(|| invalid(format!("node '{node}' does not exist")))?;
    let tracks = channels
        .properties()
        .map(|property| pose_track(document, node, property))
        .collect::<Result<Vec<_>>>()?;
    let targets = vec![node.into(); tracks.len()];
    let name = if target.camera.is_some() {
        "Camera motion"
    } else {
        "Transform"
    };
    let id = format!("editor-clip-{}", uuid::Uuid::new_v4());
    let mut candidate = document.clone();
    candidate.animation.clips.insert(
        id.clone(),
        AnimationClipDocument {
            name: name.into(),
            duration: 1.0,
            tracks,
            events: Vec::new(),
        },
    );
    let player = candidate.animation.players.entry(node.into()).or_default();
    let action_name = unused_action_name(&player.actions, name);
    player
        .actions
        .insert(action_name, AnimationActionDocument::new(id, targets));
    retain_rest_pose(&mut candidate, node, AnimationProperty::Translation);
    validate_result(&candidate)?;
    Ok(candidate)
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use myth_scene_io::{AnimationEventDocument, AnimationPlayerDocument, NodeDocument};

    fn fixture(property: AnimationProperty) -> SceneDocument {
        let mut document = SceneDocument::new();
        for id in ["a", "b"] {
            document.nodes.push(NodeDocument::new(id));
            document.roots.push(id.into());
        }
        let values = match property {
            AnimationProperty::Translation | AnimationProperty::Scale => {
                AnimationValues::Vector3(vec![[0.0; 3], [1.0; 3], [2.0; 3]])
            }
            AnimationProperty::Rotation => {
                AnimationValues::Quaternion(vec![[0.0, 0.0, 0.0, 1.0]; 3])
            }
            AnimationProperty::Weights => {
                AnimationValues::MorphWeights(vec![vec![0.0, 0.25, 0.75]; 3])
            }
        };
        if property == AnimationProperty::Weights {
            document
                .animation
                .morph_weights
                .insert("a".into(), vec![0.0, 0.25, 0.75]);
        } else {
            document
                .animation
                .rest_transforms
                .insert("a".into(), document.nodes[0].transform.clone());
        }
        document.animation.clips.insert(
            "clip".into(),
            AnimationClipDocument {
                name: "Authored".into(),
                duration: 2.0,
                tracks: vec![AnimationTrackDocument {
                    property,
                    source_path: vec!["original".into(), "a".into()],
                    interpolation: AnimationInterpolation::Linear,
                    times: vec![0.0, 1.0, 2.0],
                    values,
                }],
                events: vec![AnimationEventDocument {
                    time: 0.5,
                    name: "event".into(),
                }],
            },
        );
        document.animation.players.insert(
            "a".into(),
            AnimationPlayerDocument {
                time_scale: 0.8,
                actions: BTreeMap::from([(
                    "Action".into(),
                    AnimationActionDocument::new("clip", vec!["a".into()]),
                )]),
                ..Default::default()
            },
        );
        document.validate().unwrap();
        document
    }

    #[test]
    fn upsert_and_crossing_moves_keep_values_attached_to_sorted_times() {
        let original = fixture(AnimationProperty::Translation);
        let before = original.clone();
        let replaced = upsert_key(&original, "clip", 0, 1.0, KeyValue::Vector3([9.0; 3])).unwrap();
        assert_eq!(
            replaced.animation.clips["clip"].tracks[0].times,
            vec![0.0, 1.0, 2.0]
        );
        let inserted = upsert_key(&replaced, "clip", 0, 0.5, KeyValue::Vector3([0.5; 3])).unwrap();
        let moved = move_key(&inserted, "clip", 0, 1, 0.5, 3.0).unwrap();
        assert_eq!(moved.animation.clips["clip"].duration, 3.0);
        assert_eq!(
            moved.animation.clips["clip"].tracks[0].times,
            vec![0.0, 1.0, 2.0, 3.0]
        );
        assert_eq!(
            moved.animation.clips["clip"].tracks[0].values,
            AnimationValues::Vector3(vec![[0.0; 3], [9.0; 3], [2.0; 3], [0.5; 3]])
        );
        let merged = move_key(&moved, "clip", 0, 1, 1.0, 2.0).unwrap();
        assert_eq!(
            merged.animation.clips["clip"].tracks[0].times,
            vec![0.0, 2.0, 3.0]
        );
        assert_eq!(
            merged.animation.clips["clip"].tracks[0].values,
            AnimationValues::Vector3(vec![[0.0; 3], [9.0; 3], [0.5; 3]])
        );
        let deleted = delete_key(&merged, "clip", 0, 1, 2.0).unwrap();
        assert_eq!(
            deleted.animation.clips["clip"].tracks[0].values,
            AnimationValues::Vector3(vec![[0.0; 3], [0.5; 3]])
        );
        assert_eq!(
            deleted.animation.clips["clip"].events,
            original.animation.clips["clip"].events
        );
        assert_eq!(original, before);
    }

    #[test]
    fn stale_indices_invalid_values_and_last_key_deletion_are_atomic_errors() {
        let original = fixture(AnimationProperty::Translation);
        let before = original.clone();
        for time in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(upsert_key(&original, "clip", 0, time, KeyValue::Vector3([0.0; 3])).is_err());
            assert!(move_key(&original, "clip", 0, 0, 0.0, time).is_err());
        }
        assert!(move_key(&original, "clip", 0, 1, 0.5, 1.25).is_err());
        assert!(delete_key(&original, "clip", 0, 9, 2.0).is_err());
        assert!(upsert_key(&original, "clip", 0, 0.0, KeyValue::Vector3([f32::NAN; 3])).is_err());
        assert!(
            upsert_key(
                &original,
                "clip",
                0,
                0.0,
                KeyValue::Quaternion([0.0, 0.0, 0.0, 1.0])
            )
            .is_err()
        );
        let two = delete_key(&original, "clip", 0, 2, 2.0).unwrap();
        let one = delete_key(&two, "clip", 0, 1, 1.0).unwrap();
        assert!(delete_key(&one, "clip", 0, 0, 0.0).is_err());
        assert_eq!(original, before);
    }

    #[test]
    fn rotation_keys_normalize_large_and_subnormal_inputs_without_nan() {
        let original = fixture(AnimationProperty::Rotation);
        for input in [
            [0.0, 2.0, 0.0, 2.0],
            [1.0e38, 0.0, 0.0, 1.0e38],
            [1.0e-40, 0.0, 0.0, 1.0e-40],
        ] {
            let edited =
                upsert_key(&original, "clip", 0, 0.0, KeyValue::Quaternion(input)).unwrap();
            let AnimationValues::Quaternion(values) =
                &edited.animation.clips["clip"].tracks[0].values
            else {
                panic!("rotation values");
            };
            assert!((glam::Quat::from_array(values[0]).length_squared() - 1.0).abs() < 1.0e-6);
            assert_eq!(values.len(), 3);
        }
        for input in [[0.0; 4], [f32::NAN; 4], [f32::INFINITY; 4]] {
            assert!(upsert_key(&original, "clip", 0, 0.0, KeyValue::Quaternion(input)).is_err());
        }
    }

    #[test]
    fn morph_edits_preserve_track_and_bound_target_arity() {
        let original = fixture(AnimationProperty::Weights);
        let edited = upsert_key(
            &original,
            "clip",
            0,
            0.5,
            KeyValue::Weights(vec![0.1, -0.2, 1.3]),
        )
        .unwrap();
        assert_eq!(
            edited.animation.clips["clip"].tracks[0].times,
            vec![0.0, 0.5, 1.0, 2.0]
        );
        for weights in [vec![], vec![0.0; 2], vec![0.0; 4], vec![f32::NAN; 3]] {
            assert!(upsert_key(&original, "clip", 0, 1.0, KeyValue::Weights(weights)).is_err());
        }
        let mut mismatched = original.clone();
        mismatched
            .animation
            .morph_weights
            .insert("a".into(), vec![0.0; 2]);
        mismatched.validate().unwrap();
        assert!(upsert_key(&mismatched, "clip", 0, 1.0, KeyValue::Weights(vec![0.0; 3])).is_err());
    }

    #[test]
    fn cubic_tangents_survive_duplication_and_readonly_edit_rejections() {
        let mut document = fixture(AnimationProperty::Translation);
        let track = &mut document.animation.clips.get_mut("clip").unwrap().tracks[0];
        track.interpolation = AnimationInterpolation::CubicSpline;
        track.values = AnimationValues::Vector3(vec![
            [3.0; 3], [0.0; 3], [4.0; 3], [5.0; 3], [1.0; 3], [6.0; 3], [7.0; 3], [2.0; 3],
            [8.0; 3],
        ]);
        document.validate().unwrap();
        let before = document.clone();
        let duplicate = duplicate_clip(&document, "clip", "copy", "Copied tangents").unwrap();
        assert_eq!(
            duplicate.animation.clips["copy"].tracks,
            document.animation.clips["clip"].tracks
        );
        assert_eq!(
            duplicate.animation.clips["copy"].events,
            document.animation.clips["clip"].events
        );
        assert_eq!(duplicate.animation.players, document.animation.players);
        assert!(matches!(
            upsert_key(&document, "clip", 0, 0.5, KeyValue::Vector3([0.0; 3])),
            Err(SceneIoError::Unsupported(_))
        ));
        assert!(matches!(
            move_key(&document, "clip", 0, 0, 0.0, 0.5),
            Err(SceneIoError::Unsupported(_))
        ));
        assert!(matches!(
            delete_key(&document, "clip", 0, 0, 0.0),
            Err(SceneIoError::Unsupported(_))
        ));
        assert!(matches!(
            set_track_interpolation(&document, "clip", 0, AnimationInterpolation::Linear),
            Err(SceneIoError::Unsupported(_))
        ));
        let unchanged =
            set_track_interpolation(&document, "clip", 0, AnimationInterpolation::CubicSpline)
                .unwrap();
        assert_eq!(unchanged, document);
        assert_eq!(document, before);
    }

    #[test]
    fn duration_protects_keys_events_and_action_start_positions() {
        let document = fixture(AnimationProperty::Translation);
        assert!(set_clip_duration(&document, "clip", 1.5).is_err());
        assert!(set_clip_duration(&document, "clip", f32::NAN).is_err());
        let mut only_early_keys = delete_key(&document, "clip", 0, 2, 2.0).unwrap();
        only_early_keys
            .animation
            .clips
            .get_mut("clip")
            .unwrap()
            .events[0]
            .time = 1.5;
        assert!(set_clip_duration(&only_early_keys, "clip", 1.2).is_err());
        only_early_keys
            .animation
            .clips
            .get_mut("clip")
            .unwrap()
            .events
            .clear();
        only_early_keys
            .animation
            .players
            .get_mut("a")
            .unwrap()
            .actions
            .get_mut("Action")
            .unwrap()
            .start_time = 1.6;
        assert!(set_clip_duration(&only_early_keys, "clip", 1.5).is_err());
        assert_eq!(
            set_clip_duration(&document, "clip", 4.0)
                .unwrap()
                .animation
                .clips["clip"]
                .duration,
            4.0
        );
        let step =
            set_track_interpolation(&document, "clip", 0, AnimationInterpolation::Step).unwrap();
        assert_eq!(
            step.animation.clips["clip"].tracks[0].values,
            document.animation.clips["clip"].tracks[0].values
        );
        assert_eq!(
            set_track_interpolation(&step, "clip", 0, AnimationInterpolation::Linear).unwrap(),
            document
        );
        assert!(
            set_track_interpolation(&step, "clip", 0, AnimationInterpolation::CubicSpline).is_err()
        );
    }

    #[test]
    fn track_structure_edits_require_unique_clip_and_keep_bindings_aligned() {
        let original = fixture(AnimationProperty::Translation);
        let mut shared = original.clone();
        let existing_action = shared.animation.players["a"].actions["Action"].clone();
        shared
            .animation
            .players
            .get_mut("a")
            .unwrap()
            .actions
            .insert("Other".into(), existing_action.clone());
        assert!(matches!(
            add_track(&shared, "a", "Action", "b", AnimationProperty::Scale),
            Err(SceneIoError::Unsupported(_))
        ));
        assert!(matches!(
            remove_track(&shared, "a", "Action", 0),
            Err(SceneIoError::Unsupported(_))
        ));
        let private = make_clip_unique(&shared, "a", "Action").unwrap();
        let new_id = &private.animation.players["a"].actions["Action"].clip;
        assert_ne!(new_id, "clip");
        assert_eq!(
            private.animation.players["a"].actions["Other"],
            existing_action
        );
        let mut expected_action = existing_action;
        expected_action.clip.clone_from(new_id);
        assert_eq!(
            private.animation.players["a"].actions["Action"],
            expected_action
        );
        let with_track = add_track(&private, "a", "Action", "b", AnimationProperty::Scale).unwrap();
        assert_eq!(
            with_track.animation.players["a"].actions["Action"].targets,
            vec!["a", "b"]
        );
        assert_eq!(
            with_track.animation.rest_transforms["a"],
            original.animation.rest_transforms["a"]
        );
        assert_eq!(
            with_track.animation.rest_transforms["b"],
            original.nodes[1].transform
        );
        assert!(add_track(&with_track, "a", "Action", "b", AnimationProperty::Scale).is_err());
        let removed = remove_track(&with_track, "a", "Action", 0).unwrap();
        assert_eq!(
            removed.animation.players["a"].actions["Action"].targets,
            vec!["b"]
        );
        assert_eq!(
            removed.animation.clips[new_id].tracks[0].property,
            AnimationProperty::Scale
        );
        assert!(remove_track(&removed, "a", "Action", 0).is_err());
        assert_eq!(
            removed.animation.clips["clip"],
            original.animation.clips["clip"]
        );
    }

    #[test]
    fn record_uses_authored_pose_and_new_clips_preserve_existing_actions() {
        let mut original = fixture(AnimationProperty::Translation);
        original.nodes[0].transform.translation = [5.0, 6.0, 7.0];
        let captured = record_node_pose_at_time(&original, "clip", 0, "a", 0.5).unwrap();
        let AnimationValues::Vector3(values) = &captured.animation.clips["clip"].tracks[0].values
        else {
            panic!("translation values");
        };
        assert_eq!(values[1], [5.0, 6.0, 7.0]);
        assert_eq!(
            captured.animation.rest_transforms,
            original.animation.rest_transforms
        );
        assert!(record_node_pose_at_time(&original, "clip", 0, "b", 0.5).is_err());
        let created = create_clip_for_node(&original, "b", AnimationProperty::Scale).unwrap();
        assert_eq!(
            created.animation.players["a"],
            original.animation.players["a"]
        );
        let created_action = &created.animation.players["b"].actions["Scale"];
        assert_eq!(created_action.targets, vec!["b"]);
        assert_eq!(
            created.animation.clips[&created_action.clip].tracks[0].values,
            AnimationValues::Vector3(vec![[1.0; 3]])
        );
        assert_eq!(created.animation.clips[&created_action.clip].duration, 1.0);
        let another = create_clip_for_node(&created, "b", AnimationProperty::Scale).unwrap();
        assert_eq!(
            another.animation.players["b"].actions["Scale"],
            *created_action
        );
        assert!(
            another.animation.players["b"]
                .actions
                .contains_key("Scale 2")
        );
        assert!(create_clip_for_node(&original, "b", AnimationProperty::Weights).is_err());
    }
}
