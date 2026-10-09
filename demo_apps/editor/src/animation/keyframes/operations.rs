//! Atomic timeline edits across multiple animation tracks.
//!
//! Key references belong to a document snapshot. Exact timestamps identify
//! collisions, matching the single-key authoring API: nearby imported samples
//! remain distinct. A failed edit never changes the supplied document.

use std::collections::{BTreeMap, BTreeSet};

use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation, AnimationProperty,
    AnimationTrackDocument, AnimationValues, Result, SceneDocument, SceneIoError,
};

/// A key's index and timestamp together reject stale selections after reordering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyRef {
    pub track: usize,
    pub key: usize,
    pub time: f32,
}

#[derive(Clone, Debug)]
struct TrackIdentity {
    index: usize,
    property: AnimationProperty,
    source_path: Vec<String>,
    interpolation: AnimationInterpolation,
    target: String,
    width: usize,
}

#[derive(Clone, Debug)]
struct CopiedTrack {
    identity: TrackIdentity,
    frames: Vec<(f32, AnimationValues)>,
}

/// Owned key samples, independent of later document edits. Cubic samples retain
/// their complete `[in tangent, value, out tangent]` payload, without normalizing
/// the tangent derivatives or otherwise changing the authored values.
#[derive(Clone, Debug)]
pub struct KeyClipboard {
    clip: String,
    track_count: usize,
    origin: f32,
    span: f32,
    count: usize,
    tracks: Vec<CopiedTrack>,
}

impl KeyClipboard {
    #[must_use]
    pub fn len(&self) -> usize {
        self.count
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[must_use]
    pub fn origin(&self) -> f32 {
        self.origin
    }

    #[must_use]
    pub fn span(&self) -> f32 {
        self.span
    }

    #[must_use]
    pub fn source_clip(&self) -> &str {
        &self.clip
    }
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Animation timeline: {message}"))
}

fn scope<'a>(
    document: &'a SceneDocument,
    player: &str,
    action: &str,
    exclusive: bool,
) -> Result<(&'a AnimationActionDocument, &'a AnimationClipDocument)> {
    document.validate()?;
    let action = document
        .animation
        .players
        .get(player)
        .and_then(|player| player.actions.get(action))
        .ok_or_else(|| invalid("player or action no longer exists"))?;
    let clip = &document.animation.clips[&action.clip];
    if exclusive && crate::animation::authoring::clip_references(document, &action.clip).len() != 1
    {
        return Err(SceneIoError::Unsupported(
            "Make unique for this action before editing keys in a shared clip".into(),
        ));
    }
    Ok((action, clip))
}

type SelectedTracks = BTreeMap<usize, BTreeSet<usize>>;

#[allow(
    clippy::float_cmp,
    reason = "exact timestamps identify a key in the selected document snapshot"
)]
fn checked_selection(clip: &AnimationClipDocument, selection: &[KeyRef]) -> Result<SelectedTracks> {
    if selection.is_empty() {
        return Err(invalid("select at least one key"));
    }
    let mut selected = SelectedTracks::new();
    for key in selection {
        let track = clip
            .tracks
            .get(key.track)
            .ok_or_else(|| invalid("selected track no longer exists"))?;
        if track
            .times
            .get(key.key)
            .is_none_or(|time| *time != key.time)
        {
            return Err(invalid(
                "selected key changed or was removed; refresh the selection",
            ));
        }
        if !selected.entry(key.track).or_default().insert(key.key) {
            return Err(invalid("the selection contains the same key twice"));
        }
    }
    Ok(selected)
}

fn value_width(track: &AnimationTrackDocument) -> usize {
    match &track.values {
        AnimationValues::Vector3(_) => 3,
        AnimationValues::Quaternion(_) => 4,
        AnimationValues::MorphWeights(values) => values.first().map_or(0, Vec::len),
    }
}

fn check_binding_width(
    document: &SceneDocument,
    action: &AnimationActionDocument,
    clip: &AnimationClipDocument,
    track_index: usize,
) -> Result<()> {
    let track = &clip.tracks[track_index];
    if track.property == AnimationProperty::Weights {
        let target = &action.targets[track_index];
        let width = value_width(track);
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
    Ok(())
}

fn stride(track: &AnimationTrackDocument) -> usize {
    if track.interpolation == AnimationInterpolation::CubicSpline {
        3
    } else {
        1
    }
}

fn reorder_values<T: Clone>(values: &[T], order: &[(f32, usize)], stride: usize) -> Vec<T> {
    order
        .iter()
        .flat_map(|(_, key)| values[key * stride..(key + 1) * stride].iter().cloned())
        .collect()
}

fn reorder_track(track: &mut AnimationTrackDocument, mut order: Vec<(f32, usize)>) -> Result<()> {
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    if order.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
        return Err(invalid(
            "two keys would occupy the same time; no keys were changed",
        ));
    }
    let stride = stride(track);
    track.values = match &track.values {
        AnimationValues::Vector3(values) => {
            AnimationValues::Vector3(reorder_values(values, &order, stride))
        }
        AnimationValues::Quaternion(values) => {
            AnimationValues::Quaternion(reorder_values(values, &order, stride))
        }
        AnimationValues::MorphWeights(values) => {
            AnimationValues::MorphWeights(reorder_values(values, &order, stride))
        }
    };
    track.times = order.into_iter().map(|(time, _)| time).collect();
    Ok(())
}

fn finite_time(time: f64) -> Result<f32> {
    let result = time as f32;
    if !result.is_finite() || time < 0.0 {
        return Err(invalid("key times must remain finite and nonnegative"));
    }
    Ok(result)
}

fn edit_selected(
    document: &SceneDocument,
    player: &str,
    action: &str,
    selection: &[KeyRef],
    edit: impl FnOnce(&mut AnimationClipDocument, &SelectedTracks) -> Result<()>,
) -> Result<SceneDocument> {
    let (action, clip) = scope(document, player, action, true)?;
    let selected = checked_selection(clip, selection)?;
    for track in selected.keys() {
        check_binding_width(document, action, clip, *track)?;
    }
    let mut candidate = document.clone();
    let clip = candidate
        .animation
        .clips
        .get_mut(&action.clip)
        .expect("action clip was validated");
    edit(clip, &selected)?;
    candidate.validate()?;
    Ok(candidate)
}

/// Shift all selected keys by one delta, retaining their relative timing.
/// Collisions with stationary keys or float precision collapse reject the whole
/// operation. Duration extends as needed and is never implicitly shortened.
pub fn move_keys(
    document: &SceneDocument,
    player: &str,
    action: &str,
    selection: &[KeyRef],
    delta: f32,
) -> Result<SceneDocument> {
    if !delta.is_finite() {
        return Err(invalid("the time offset must be finite"));
    }
    edit_selected(document, player, action, selection, |clip, selected| {
        for (track_index, selected) in selected {
            let track = &mut clip.tracks[*track_index];
            let order = track
                .times
                .iter()
                .enumerate()
                .map(|(key, time)| {
                    let time = if selected.contains(&key) {
                        finite_time(f64::from(*time) + f64::from(delta))?
                    } else {
                        *time
                    };
                    Ok((time, key))
                })
                .collect::<Result<Vec<_>>>()?;
            reorder_track(track, order)?;
            clip.duration = clip
                .duration
                .max(*track.times.last().expect("nonempty track"));
        }
        Ok(())
    })
}

/// Delete a selection atomically. Every track must retain at least one key;
/// removing an entire channel uses the separate Remove track operation.
pub fn delete_keys(
    document: &SceneDocument,
    player: &str,
    action: &str,
    selection: &[KeyRef],
) -> Result<SceneDocument> {
    edit_selected(document, player, action, selection, |clip, selected| {
        for (track_index, selected) in selected {
            let track = &mut clip.tracks[*track_index];
            if selected.len() == track.times.len() {
                return Err(invalid(
                    "each track must retain at least one key; use Remove track to delete a channel",
                ));
            }
            let order = track
                .times
                .iter()
                .enumerate()
                .filter(|(key, _)| !selected.contains(key))
                .map(|(key, time)| (*time, key))
                .collect();
            reorder_track(track, order)?;
        }
        Ok(())
    })
}

fn copy_frame(track: &AnimationTrackDocument, key: usize) -> AnimationValues {
    let stride = stride(track);
    let range = key * stride..(key + 1) * stride;
    match &track.values {
        AnimationValues::Vector3(values) => AnimationValues::Vector3(values[range].to_vec()),
        AnimationValues::Quaternion(values) => AnimationValues::Quaternion(values[range].to_vec()),
        AnimationValues::MorphWeights(values) => {
            AnimationValues::MorphWeights(values[range].to_vec())
        }
    }
}

/// Copy is read-only and therefore also works on a shared clip. The clipboard
/// stores only the selected samples, including Cubic tangents and Morph width.
pub fn copy_keys(
    document: &SceneDocument,
    player: &str,
    action: &str,
    selection: &[KeyRef],
) -> Result<KeyClipboard> {
    let (action, clip) = scope(document, player, action, false)?;
    let selected = checked_selection(clip, selection)?;
    let origin = selection
        .iter()
        .map(|key| key.time)
        .fold(f32::INFINITY, f32::min);
    let end = selection.iter().map(|key| key.time).fold(0.0, f32::max);
    let mut tracks = Vec::with_capacity(selected.len());
    for (index, keys) in selected {
        check_binding_width(document, action, clip, index)?;
        let track = &clip.tracks[index];
        tracks.push(CopiedTrack {
            identity: TrackIdentity {
                index,
                property: track.property,
                source_path: track.source_path.clone(),
                interpolation: track.interpolation,
                target: action.targets[index].clone(),
                width: value_width(track),
            },
            frames: keys
                .into_iter()
                .map(|key| (track.times[key], copy_frame(track, key)))
                .collect(),
        });
    }
    Ok(KeyClipboard {
        clip: action.clip.clone(),
        track_count: clip.tracks.len(),
        origin,
        span: end - origin,
        count: selection.len(),
        tracks,
    })
}

fn check_destination(
    document: &SceneDocument,
    action: &AnimationActionDocument,
    clip: &AnimationClipDocument,
    copied: &CopiedTrack,
) -> Result<()> {
    let source = &copied.identity;
    let track = clip
        .tracks
        .get(source.index)
        .ok_or_else(|| invalid("a copied track was removed; copy the keys again"))?;
    if track.property != source.property
        || track.interpolation != source.interpolation
        || track.source_path != source.source_path
        || action.targets[source.index] != source.target
        || value_width(track) != source.width
    {
        return Err(invalid(
            "a copied track changed its property, binding or interpolation; copy the keys again",
        ));
    }
    check_binding_width(document, action, clip, source.index)
}

#[allow(
    clippy::float_cmp,
    reason = "exact timestamp collisions preserve nearby imported samples"
)]
fn insert_frame(
    track: &mut AnimationTrackDocument,
    time: f32,
    value: &AnimationValues,
) -> Result<()> {
    let index = track.times.partition_point(|existing| *existing < time);
    if track
        .times
        .get(index)
        .is_some_and(|existing| *existing == time)
    {
        return Err(invalid(
            "paste would overwrite an existing key; choose an empty time",
        ));
    }
    let value_index = index * stride(track);
    match (&mut track.values, value) {
        (AnimationValues::Vector3(values), AnimationValues::Vector3(copied)) => {
            values.splice(value_index..value_index, copied.iter().copied());
        }
        (AnimationValues::Quaternion(values), AnimationValues::Quaternion(copied)) => {
            values.splice(value_index..value_index, copied.iter().copied());
        }
        (AnimationValues::MorphWeights(values), AnimationValues::MorphWeights(copied)) => {
            values.splice(value_index..value_index, copied.iter().cloned());
        }
        _ => return Err(invalid("copied values do not match the destination track")),
    }
    track.times.insert(index, time);
    Ok(())
}

/// Paste with the earliest copied key at `cursor`. Only the same clip and the
/// same explicit track bindings are accepted; no target matching by display name
/// or implicit channel conversion occurs. Any conflict rejects the entire paste.
pub fn paste_keys(
    document: &SceneDocument,
    player: &str,
    action: &str,
    clipboard: &KeyClipboard,
    cursor: f32,
) -> Result<SceneDocument> {
    finite_time(f64::from(cursor))?;
    let (action, clip) = scope(document, player, action, true)?;
    if action.clip != clipboard.clip {
        return Err(invalid(
            "paste requires the original clip; copy keys from this action first",
        ));
    }
    if clip.tracks.len() != clipboard.track_count {
        return Err(invalid(
            "the clip's track layout changed; copy the keys again",
        ));
    }
    for copied in &clipboard.tracks {
        check_destination(document, action, clip, copied)?;
    }
    let mut candidate = document.clone();
    let clip = candidate
        .animation
        .clips
        .get_mut(&action.clip)
        .expect("action clip was validated");
    for copied in &clipboard.tracks {
        let track = &mut clip.tracks[copied.identity.index];
        for (source_time, value) in &copied.frames {
            let time = finite_time(
                f64::from(cursor) + f64::from(*source_time) - f64::from(clipboard.origin),
            )?;
            insert_frame(track, time, value)?;
            clip.duration = clip.duration.max(time);
        }
    }
    candidate.validate()?;
    Ok(candidate)
}
