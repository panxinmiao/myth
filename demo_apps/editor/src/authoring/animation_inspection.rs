//! Read-only animation inspection over an already validated scene document.
//! Pages never clone a complete clip, track or action target array. Track/key
//! indices belong to the host's document revision, not to a persistent identity.

use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation, AnimationLoopMode,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues, Result,
    SceneDocument,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::operations::invalid;

pub const MAX_ANIMATION_PAGE: u16 = 32;
pub const MAX_MORPH_COMPONENT_PAGE: u16 = 16;
const MAX_INSPECTION_BYTES: usize = 64 * 1024;
const MAX_DISPLAY_CHARS: usize = 256;
const MAX_PATH_SEGMENTS: usize = 4;
const MAX_PATH_SEGMENT_CHARS: usize = 128;

fn default_limit() -> u16 {
    16
}
fn default_component_limit() -> u16 {
    MAX_MORPH_COMPONENT_PAGE
}

/// The action name is the complete key in this player's action map; it is not
/// the shared clip's display name or an imported source-path segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationSelector {
    pub player: String,
    pub action: String,
}

/// Inclusive key-time bounds in clip seconds. This filters authored keys; it
/// does not interpolate a pose or apply action speed/loop/startup settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationTimeRange {
    pub start: f32,
    pub end: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "view", rename_all = "snake_case", deny_unknown_fields)]
pub enum AnimationInspectionRequest {
    Bindings {
        clip_id: String,
        #[serde(default)]
        offset: usize,
        #[serde(default = "default_limit")]
        limit: u16,
    },
    Tracks {
        clip_id: String,
        /// Omit to inspect source tracks without inventing a target binding.
        #[serde(default)]
        selector: Option<AnimationSelector>,
        #[serde(default)]
        offset: usize,
        #[serde(default = "default_limit")]
        limit: u16,
    },
    Keys {
        clip_id: String,
        track_index: usize,
        #[serde(default)]
        selector: Option<AnimationSelector>,
        /// Absolute index into the original track, including with a time filter.
        #[serde(default)]
        start_key: usize,
        #[serde(default = "default_limit")]
        limit: u16,
        #[serde(default)]
        time_range: Option<AnimationTimeRange>,
        /// Morph only; all cubic lanes use this same component window.
        #[serde(default)]
        component_offset: usize,
        #[serde(default = "default_component_limit")]
        component_limit: u16,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectedAnimationClip {
    pub id: String,
    pub name: String,
    pub name_truncated: bool,
    pub duration: f32,
    pub track_count: usize,
    pub key_count: usize,
    pub event_count: usize,
    pub binding_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectedAnimationBinding {
    pub selector: AnimationSelector,
    pub player_enabled: bool,
    pub player_time_scale: f32,
    pub action_enabled: bool,
    pub action_paused: bool,
    pub action_time_scale: f32,
    pub weight: f32,
    pub start_time: f32,
    pub loop_mode: AnimationLoopMode,
    pub target_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectedAnimationTrack {
    pub index: usize,
    pub property: AnimationProperty,
    pub interpolation: AnimationInterpolation,
    pub key_count: usize,
    pub first_time: f32,
    pub last_time: f32,
    pub component_count: usize,
    /// Informational source hint only. Explicit action bindings resolve targets.
    pub source_path_tail: Vec<String>,
    pub source_path_segments: usize,
    pub source_path_truncated: bool,
    pub target_node: Option<String>,
    pub target_name: Option<String>,
    pub target_name_truncated: bool,
    pub target_morph_component_count: Option<usize>,
    pub morph_binding_compatible: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum InspectedAnimationValue {
    Vector3([f32; 3]),
    Quaternion([f32; 4]),
    /// Only the component window reported with this page, not the full vector.
    Weights(Vec<f32>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectedAnimationKey {
    pub index: usize,
    pub time: f32,
    pub value: InspectedAnimationValue,
    pub in_tangent: Option<InspectedAnimationValue>,
    pub out_tangent: Option<InspectedAnimationValue>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphComponentWindow {
    pub offset: usize,
    pub count: usize,
    pub total: usize,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "view", rename_all = "snake_case", deny_unknown_fields)]
pub enum AnimationInspectionPage {
    Bindings {
        offset: usize,
        total: usize,
        bindings: Vec<InspectedAnimationBinding>,
        next_offset: Option<usize>,
    },
    Tracks {
        offset: usize,
        total: usize,
        tracks: Vec<InspectedAnimationTrack>,
        next_offset: Option<usize>,
    },
    Keys {
        track: Box<InspectedAnimationTrack>,
        /// The full key interval matching the inclusive time filter.
        range_start_key: usize,
        range_end_key_exclusive: usize,
        keys: Vec<InspectedAnimationKey>,
        next_start_key: Option<usize>,
        components: Option<MorphComponentWindow>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationInspection {
    pub clip: InspectedAnimationClip,
    /// Present only when a caller explicitly chose this exact action binding.
    pub binding: Option<InspectedAnimationBinding>,
    pub page: AnimationInspectionPage,
    pub notes: Vec<String>,
}

type Binding<'a> = (
    &'a AnimationSelector,
    &'a AnimationPlayerDocument,
    &'a AnimationActionDocument,
);
type ClipBinding<'a> = (
    &'a str,
    &'a str,
    &'a AnimationPlayerDocument,
    &'a AnimationActionDocument,
);

fn check_id(id: &str, field: &str) -> Result<()> {
    if id.is_empty() || id.len() > 1024 || id.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{field} must be a complete stable identifier of 1..=1024 bytes"
        )));
    }
    Ok(())
}

fn clip_bindings<'a>(
    document: &'a SceneDocument,
    clip_id: &'a str,
) -> impl Iterator<Item = ClipBinding<'a>> {
    document
        .animation
        .players
        .iter()
        .flat_map(move |(player_id, player)| {
            player.actions.iter().filter_map(move |(name, action)| {
                (action.clip == clip_id).then_some((
                    player_id.as_str(),
                    name.as_str(),
                    player,
                    action,
                ))
            })
        })
}

fn binding_context<'a>(
    document: &'a SceneDocument,
    clip_id: &str,
    selector: Option<&'a AnimationSelector>,
) -> Result<Option<Binding<'a>>> {
    let Some(selector) = selector else {
        return Ok(None);
    };
    check_id(&selector.player, "selector.player")?;
    check_id(&selector.action, "selector.action")?;
    let player = document
        .animation
        .players
        .get(&selector.player)
        .ok_or_else(|| invalid("animation player does not exist"))?;
    let action = player
        .actions
        .get(&selector.action)
        .ok_or_else(|| invalid("animation action does not exist on that player"))?;
    if action.clip != clip_id {
        return Err(invalid(
            "selected action does not reference the requested clip",
        ));
    }
    Ok(Some((selector, player, action)))
}

fn binding_summary(
    selector: AnimationSelector,
    player: &AnimationPlayerDocument,
    action: &AnimationActionDocument,
) -> InspectedAnimationBinding {
    InspectedAnimationBinding {
        selector,
        player_enabled: player.enabled,
        player_time_scale: player.time_scale,
        action_enabled: action.enabled,
        action_paused: action.paused,
        action_time_scale: action.time_scale,
        weight: action.weight,
        start_time: action.start_time,
        loop_mode: action.loop_mode,
        target_count: action.targets.len(),
    }
}

fn short_text(value: &str, limit: usize) -> (String, bool) {
    let mut chars = value.chars();
    let text = chars.by_ref().take(limit).collect();
    (text, chars.next().is_some())
}

/// Constant-time cardinality checks; session validation has already established
/// sorted times and finite arrays. Reading a small page must not rescan a million
/// timestamps or clone every Morph component to validate the same track again.
fn track_shape(track: &AnimationTrackDocument) -> Result<(usize, usize)> {
    if track.times.is_empty() {
        return Err(invalid("animation track has no keys"));
    }
    let stride = if track.interpolation == AnimationInterpolation::CubicSpline {
        3
    } else {
        1
    };
    let expected = track
        .times
        .len()
        .checked_mul(stride)
        .ok_or_else(|| invalid("animation key count overflow"))?;
    let (values, width, property_matches) = match &track.values {
        AnimationValues::Vector3(values) => (
            values.len(),
            3,
            matches!(
                track.property,
                AnimationProperty::Translation | AnimationProperty::Scale
            ),
        ),
        AnimationValues::Quaternion(values) => (
            values.len(),
            4,
            track.property == AnimationProperty::Rotation,
        ),
        AnimationValues::MorphWeights(values) => (
            values.len(),
            values.first().map_or(0, Vec::len),
            track.property == AnimationProperty::Weights,
        ),
    };
    if values != expected || width == 0 || !property_matches {
        return Err(invalid(
            "animation track value shape does not match its keys/property",
        ));
    }
    Ok((stride, width))
}

fn track_summary(
    document: &SceneDocument,
    clip: &AnimationClipDocument,
    index: usize,
    binding: Option<Binding<'_>>,
) -> Result<InspectedAnimationTrack> {
    let track = clip
        .tracks
        .get(index)
        .ok_or_else(|| invalid("track_index is out of range"))?;
    let (_, width) = track_shape(track)?;
    let mut source_path_truncated = track.source_path.len() > MAX_PATH_SEGMENTS;
    let source_path_tail = track.source_path
        [track.source_path.len().saturating_sub(MAX_PATH_SEGMENTS)..]
        .iter()
        .map(|segment| {
            let (text, truncated) = short_text(segment, MAX_PATH_SEGMENT_CHARS);
            source_path_truncated |= truncated;
            text
        })
        .collect();
    let target = if let Some((_, _, action)) = binding {
        if action.targets.len() != clip.tracks.len() {
            return Err(invalid(
                "action target count does not match the clip track count",
            ));
        }
        let id = action
            .targets
            .get(index)
            .ok_or_else(|| invalid("action track target is missing"))?;
        check_id(id, "target_node")?;
        Some(
            document
                .nodes
                .iter()
                .find(|node| &node.id == id)
                .ok_or_else(|| invalid("action target node does not exist"))?,
        )
    } else {
        None
    };
    let (target_name, target_name_truncated) =
        target
            .and_then(|node| node.name.as_deref())
            .map_or((None, false), |name| {
                let (text, truncated) = short_text(name, MAX_DISPLAY_CHARS);
                (Some(text), truncated)
            });
    let target_morph_component_count = if track.property == AnimationProperty::Weights {
        target
            .and_then(|node| document.animation.morph_weights.get(&node.id))
            .map(Vec::len)
    } else {
        None
    };
    Ok(InspectedAnimationTrack {
        index,
        property: track.property,
        interpolation: track.interpolation,
        key_count: track.times.len(),
        first_time: track.times[0],
        last_time: *track.times.last().expect("nonempty keys"),
        component_count: width,
        source_path_tail,
        source_path_segments: track.source_path.len(),
        source_path_truncated,
        target_node: target.map(|node| node.id.clone()),
        target_name,
        target_name_truncated,
        target_morph_component_count,
        morph_binding_compatible: (target.is_some()
            && track.property == AnimationProperty::Weights)
            .then_some(target_morph_component_count == Some(width)),
    })
}

fn key_value(
    track: &AnimationTrackDocument,
    slot: usize,
    components: Option<&MorphComponentWindow>,
) -> Result<InspectedAnimationValue> {
    let value = match &track.values {
        AnimationValues::Vector3(values) => {
            let value = *values
                .get(slot)
                .ok_or_else(|| invalid("vector key slot is missing"))?;
            if !value.iter().all(|value| value.is_finite()) {
                return Err(invalid("vector key is not finite"));
            }
            InspectedAnimationValue::Vector3(value)
        }
        AnimationValues::Quaternion(values) => {
            let value = *values
                .get(slot)
                .ok_or_else(|| invalid("quaternion key slot is missing"))?;
            if !value.iter().all(|value| value.is_finite()) {
                return Err(invalid("quaternion key is not finite"));
            }
            // Preserve exact XYZW values and derivatives, including zero cubic
            // tangents. A tangent is never normalized as if it were a rotation.
            InspectedAnimationValue::Quaternion(value)
        }
        AnimationValues::MorphWeights(values) => {
            let window = components.ok_or_else(|| invalid("Morph component window is missing"))?;
            let value = values
                .get(slot)
                .ok_or_else(|| invalid("Morph key slot is missing"))?;
            if value.len() != window.total {
                return Err(invalid("Morph key component widths differ"));
            }
            let selected = value
                .get(window.offset..window.offset + window.count)
                .ok_or_else(|| invalid("Morph component window is out of range"))?;
            if !selected.iter().all(|value| value.is_finite()) {
                return Err(invalid("Morph key is not finite"));
            }
            InspectedAnimationValue::Weights(selected.to_vec())
        }
    };
    Ok(value)
}

struct KeyPageRequest {
    track_index: usize,
    start_key: usize,
    limit: usize,
    time_range: Option<AnimationTimeRange>,
    component_offset: usize,
    component_limit: u16,
}

fn keys_page(
    document: &SceneDocument,
    clip: &AnimationClipDocument,
    binding: Option<Binding<'_>>,
    request: &KeyPageRequest,
) -> Result<AnimationInspectionPage> {
    let summary = track_summary(document, clip, request.track_index, binding)?;
    let track = &clip.tracks[request.track_index];
    if request.start_key > track.times.len() {
        return Err(invalid("start_key exceeds the track key count"));
    }
    if request.component_limit == 0 || request.component_limit > MAX_MORPH_COMPONENT_PAGE {
        return Err(invalid("component_limit must be within 1..=16"));
    }
    let components = if track.property == AnimationProperty::Weights {
        if request.component_offset >= summary.component_count {
            return Err(invalid(
                "component_offset is out of range for this Morph track",
            ));
        }
        let count = usize::from(request.component_limit)
            .min(summary.component_count - request.component_offset);
        let end = request.component_offset + count;
        Some(MorphComponentWindow {
            offset: request.component_offset,
            count,
            total: summary.component_count,
            next_offset: (end < summary.component_count).then_some(end),
        })
    } else {
        if request.component_offset != 0 || request.component_limit != default_component_limit() {
            return Err(invalid(
                "component paging is supported only for Morph weight tracks",
            ));
        }
        None
    };
    let (range_start_key, range_end_key_exclusive) = if let Some(range) = request.time_range {
        if !range.start.is_finite()
            || !range.end.is_finite()
            || range.start < 0.0
            || range.end < range.start
        {
            return Err(invalid(
                "time_range needs finite nonnegative seconds with start <= end",
            ));
        }
        (
            track.times.partition_point(|time| *time < range.start),
            track.times.partition_point(|time| *time <= range.end),
        )
    } else {
        (0, track.times.len())
    };
    let start = request
        .start_key
        .max(range_start_key)
        .min(range_end_key_exclusive);
    let end = start
        .saturating_add(request.limit)
        .min(range_end_key_exclusive);
    let cubic = track.interpolation == AnimationInterpolation::CubicSpline;
    let stride = if cubic { 3 } else { 1 };
    let mut keys = Vec::with_capacity(end - start);
    for index in start..end {
        let time = track.times[index];
        if !time.is_finite() || time < 0.0 {
            return Err(invalid("key time is not finite/nonnegative"));
        }
        let slot = index * stride;
        keys.push(InspectedAnimationKey {
            index,
            time,
            value: key_value(track, slot + usize::from(cubic), components.as_ref())?,
            in_tangent: if cubic {
                Some(key_value(track, slot, components.as_ref())?)
            } else {
                None
            },
            out_tangent: if cubic {
                Some(key_value(track, slot + 2, components.as_ref())?)
            } else {
                None
            },
        });
    }
    Ok(AnimationInspectionPage::Keys {
        track: Box::new(summary),
        range_start_key,
        range_end_key_exclusive,
        keys,
        next_start_key: (end < range_end_key_exclusive).then_some(end),
        components,
    })
}

/// Inspect the host's current validated authoring/candidate document. The host
/// attaches its revision/proposal identity and rejects stale pagination scopes.
pub fn inspect_animation(
    document: &SceneDocument,
    request: &AnimationInspectionRequest,
) -> Result<AnimationInspection> {
    let (clip_id, selector, limit) = match request {
        AnimationInspectionRequest::Bindings { clip_id, limit, .. } => (clip_id, None, *limit),
        AnimationInspectionRequest::Tracks {
            clip_id,
            selector,
            limit,
            ..
        }
        | AnimationInspectionRequest::Keys {
            clip_id,
            selector,
            limit,
            ..
        } => (clip_id, selector.as_ref(), *limit),
    };
    check_id(clip_id, "clip_id")?;
    if limit == 0 || limit > MAX_ANIMATION_PAGE {
        return Err(invalid("animation page limit must be within 1..=32"));
    }
    let clip = document
        .animation
        .clips
        .get(clip_id)
        .ok_or_else(|| invalid("animation clip does not exist"))?;
    let binding = binding_context(document, clip_id, selector)?;
    let binding_count = clip_bindings(document, clip_id).count();
    let (name, name_truncated) = short_text(&clip.name, MAX_DISPLAY_CHARS);
    let key_count = clip.tracks.iter().try_fold(0usize, |sum, track| {
        sum.checked_add(track.times.len())
            .ok_or_else(|| invalid("clip key count overflow"))
    })?;
    let info = InspectedAnimationClip {
        id: clip_id.clone(),
        name,
        name_truncated,
        duration: clip.duration,
        track_count: clip.tracks.len(),
        key_count,
        event_count: clip.events.len(),
        binding_count,
    };
    let page = match request {
        AnimationInspectionRequest::Bindings { offset, .. } => {
            if *offset > binding_count {
                return Err(invalid("binding offset exceeds the binding count"));
            }
            let bindings = clip_bindings(document, clip_id)
                .skip(*offset)
                .take(usize::from(limit))
                .map(|(player_id, name, player, action)| {
                    check_id(player_id, "player")?;
                    check_id(name, "action")?;
                    Ok(binding_summary(
                        AnimationSelector {
                            player: player_id.into(),
                            action: name.into(),
                        },
                        player,
                        action,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let end = offset + bindings.len();
            AnimationInspectionPage::Bindings {
                offset: *offset,
                total: binding_count,
                bindings,
                next_offset: (end < binding_count).then_some(end),
            }
        }
        AnimationInspectionRequest::Tracks { offset, .. } => {
            if *offset > clip.tracks.len() {
                return Err(invalid("track offset exceeds the track count"));
            }
            let end = offset
                .saturating_add(usize::from(limit))
                .min(clip.tracks.len());
            let tracks = (*offset..end)
                .map(|index| track_summary(document, clip, index, binding))
                .collect::<Result<Vec<_>>>()?;
            AnimationInspectionPage::Tracks {
                offset: *offset,
                total: clip.tracks.len(),
                tracks,
                next_offset: (end < clip.tracks.len()).then_some(end),
            }
        }
        AnimationInspectionRequest::Keys {
            track_index,
            start_key,
            time_range,
            component_offset,
            component_limit,
            ..
        } => keys_page(
            document,
            clip,
            binding,
            &KeyPageRequest {
                track_index: *track_index,
                start_key: *start_key,
                limit: usize::from(limit),
                time_range: *time_range,
                component_offset: *component_offset,
                component_limit: *component_limit,
            },
        )?,
    };
    let response = AnimationInspection { clip: info,
        binding: binding.map(|(selector, player, action)| binding_summary(selector.clone(), player, action)), page,
        notes: vec![
            "This is authored clip data, not an interpolated pose or proof of startup playback. Times are clip seconds; transforms are local and rotations use XYZW.".into(),
            "Only an explicit player/action selector resolves target nodes. Source paths and clip display names are informational. Track/key indices and page cursors are valid only within the same document revision and proposal.".into(),
            "CubicSpline keys include exact in/value/out lanes; quaternion tangents are derivatives, not unit rotations. Morph values/tangents contain only the reported component window and are not clamped to 0..1.".into(),
            "Reading does not change curves, bindings or startup settings. Existing TRS authoring tools cannot edit shared/ambiguous clips, CubicSpline tangents or Morph tracks.".into(),
        ] };
    if serde_json::to_vec(&response).map_err(invalid)?.len() > MAX_INSPECTION_BYTES {
        return Err(invalid(
            "animation inspection exceeds 64 KiB; request a smaller page/component limit",
        ));
    }
    Ok(response)
}

/// Provider-compatible structural schema; scene identities, bounds and action
/// references are checked by `inspect_animation`, never guessed from labels.
#[must_use]
pub fn animation_inspection_schema() -> Value {
    fn object(fields: Vec<(&str, Value)>, required: &[&str]) -> Value {
        let mut value = json!({"type":"object","required":required,"additionalProperties":false});
        value["properties"] = Value::Object(
            fields
                .into_iter()
                .map(|(name, value)| (name.into(), value))
                .collect(),
        );
        value
    }
    fn optional(value: Value) -> Value {
        Value::Object(serde_json::Map::from_iter([(
            "anyOf".into(),
            Value::Array(vec![value, json!({"type":"null"})]),
        )]))
    }
    let id = || json!({"type":"string","minLength":1,"maxLength":1024});
    let offset = || json!({"type":"integer","minimum":0,"default":0});
    let limit = || json!({"type":"integer","minimum":1,"maximum":MAX_ANIMATION_PAGE,"default":16});
    let selector = || {
        optional(object(
            vec![("player", id()), ("action", id())],
            &["player", "action"],
        ))
    };
    let mut schema = json!({"anyOf":[
        object(vec![("view",json!({"type":"string","const":"bindings"})),("clip_id",id()),("offset",offset()),("limit",limit())], &["view","clip_id"]),
        object(vec![("view",json!({"type":"string","const":"tracks"})),("clip_id",id()),("selector",selector()),("offset",offset()),("limit",limit())], &["view","clip_id"]),
        object(vec![("view",json!({"type":"string","const":"keys"})),("clip_id",id()),("selector",selector()),("track_index",json!({"type":"integer","minimum":0})),("start_key",offset()),("limit",limit()),
            ("time_range",optional(object(vec![("start",json!({"type":"number","minimum":0})),("end",json!({"type":"number","minimum":0}))], &["start","end"]))),
            ("component_offset",offset()),("component_limit",json!({"type":"integer","minimum":1,"maximum":MAX_MORPH_COMPONENT_PAGE,"default":16}))], &["view","clip_id","track_index"])
    ]});
    schema["description"] = json!(
        "Read bounded animation pages. Bindings list exact player/action selectors; tracks/keys resolve targets only with an explicit selector. Offsets/start_key are absolute indices in the current revision; inclusive time_range uses clip seconds. Morph component_offset/limit select the same window for value and cubic tangents (defaults: 0/16; only Morph accepts non-default component paging). No full curves, pixels, event payloads, sampling or writes. Limit is at most 32; responses over 64 KiB require a smaller page."
    );
    schema
}

#[cfg(test)]
#[path = "animation_inspection_tests.rs"]
mod tests;
