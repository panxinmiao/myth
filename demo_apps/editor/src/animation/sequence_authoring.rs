//! CPU-only sequence edits shared by native authoring and Agent proposals.
//! Timelines contain bindings and scheduling, not copies of motion curves.

use glam::{Mat4, Quat, Vec3};
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation, AnimationLoopMode,
    AnimationProperty, AnimationSequenceDocument, AnimationTrackDocument, AnimationValues,
    SceneDocument, SequenceSectionDocument, SequenceTrackDocument,
};
use serde::{Deserialize, Serialize};

use super::inspection::ActionSelection;

pub fn upsert(
    document: &SceneDocument,
    id: &str,
    sequence: AnimationSequenceDocument,
    activate: bool,
) -> Result<SceneDocument, String> {
    let mut candidate = document.clone();
    candidate.animation.sequences.insert(id.into(), sequence);
    if activate {
        candidate.animation.active_sequence = Some(id.into());
    }
    candidate.validate().map_err(|error| error.to_string())?;
    Ok(candidate)
}

pub fn remove(document: &SceneDocument, id: &str) -> Result<SceneDocument, String> {
    let mut candidate = document.clone();
    if candidate.animation.sequences.remove(id).is_none() {
        return Err("Sequence ID was not found.".into());
    }
    if candidate.animation.active_sequence.as_deref() == Some(id) {
        candidate.animation.active_sequence = None;
    }
    // Shots deliberately preserve missing references for user repair.
    candidate.validate().map_err(|error| error.to_string())?;
    Ok(candidate)
}

pub fn activate(document: &SceneDocument, id: Option<&str>) -> Result<SceneDocument, String> {
    let mut candidate = document.clone();
    candidate.animation.active_sequence = id.map(str::to_owned);
    candidate.validate().map_err(|error| error.to_string())?;
    Ok(candidate)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WalkTo {
    /// Exact catalog character root. Descendant IDs are not placement anchors.
    pub actor: String,
    /// A desk-side stopping point in world meters, on the actor's current plane.
    pub destination: [f32; 3],
    pub start: f32,
    pub speed: f32,
    /// Deceleration and Walk -> Idle overlap, in seconds.
    pub transition: f32,
    /// Idle interval following arrival, in seconds.
    pub idle_seconds: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct WalkToReport {
    pub sequence_id: String,
    pub actor: String,
    pub placement_action: String,
    pub distance_meters: f32,
    pub arrival_seconds: f32,
    pub transition_start_seconds: f32,
    pub end_seconds: f32,
    pub source_playback_rate: f32,
}

impl WalkTo {
    pub fn validate(&self) -> Result<(), String> {
        if self.actor.is_empty()
            || self.actor.len() > 1024
            || self.actor.chars().any(char::is_control)
            || !Vec3::from_array(self.destination).is_finite()
            || self.destination.iter().any(|v| v.abs() > 1.0e6)
            || !self.start.is_finite()
            || !(0.0..=3600.0).contains(&self.start)
            || !self.speed.is_finite()
            || !(0.1..=10.0).contains(&self.speed)
            || !self.transition.is_finite()
            || !(0.05..=2.0).contains(&self.transition)
            || !self.idle_seconds.is_finite()
            || !(0.1..=600.0).contains(&self.idle_seconds)
        {
            return Err("Walk-to needs a character root, finite world destination, start 0..3600 s, speed 0.1..10 m/s, transition 0.05..2 s and idle_seconds 0.1..600 s.".into());
        }
        Ok(())
    }
}

/// Lower a known-rig, in-place walk and idle pair into ordinary editable tracks.
/// The caller imports and verifies the catalog clips before invoking this helper.
/// `nominal_speed` is an optional estimate from the paired RM clip, not foot IK.
pub fn walk_to(
    document: &SceneDocument,
    sequence_id: &str,
    name: &str,
    request: &WalkTo,
    walk: &ActionSelection,
    idle: &ActionSelection,
    nominal_speed: Option<f32>,
) -> Result<(SceneDocument, WalkToReport), String> {
    document.validate().map_err(|error| error.to_string())?;
    request.validate()?;
    if walk.player != request.actor || idle.player != request.actor || walk == idle {
        return Err(
            "Walk and Idle must be distinct bindings on the character's placement root.".into(),
        );
    }
    let node = document
        .nodes
        .iter()
        .find(|node| node.id == request.actor)
        .ok_or("Character placement root was not found.")?;
    let parent_world = parent_world(document, &request.actor)?;
    let (parent_scale, parent_rotation, _) = parent_world.to_scale_rotation_translation();
    let scale = Vec3::from_array(node.transform.scale);
    let uniform = |s: Vec3| {
        s.is_finite()
            && s.min_element() > 1e-6
            && (s.max_element() - s.min_element()) < 1e-4 * s.max_element()
    };
    if !uniform(parent_scale)
        || !uniform(scale)
        || !(parent_rotation * Vec3::Y).abs_diff_eq(Vec3::Y, 1e-4)
        || !(Quat::from_array(node.transform.rotation) * Vec3::Y).abs_diff_eq(Vec3::Y, 1e-4)
    {
        return Err("Walk-to requires an upright, uniformly and positively scaled actor hierarchy. Use explicit sequence tracks for other transforms.".into());
    }
    let start = Vec3::from_array(node.transform.translation);
    let destination_world = Vec3::from_array(request.destination);
    let start_world = parent_world.transform_point3(start);
    if (destination_world.y - start_world.y).abs() > 1e-3 {
        return Err("Choose a destination on the actor's current ground plane. Walk-to does not perform navigation or ground projection.".into());
    }
    let destination = parent_world.inverse().transform_point3(destination_world);
    let delta = destination - start;
    let distance = start_world.distance(destination_world);
    if !distance.is_finite() || !(0.05..=1000.0).contains(&distance) {
        return Err("Walk distance must be 0.05..1000 world meters.".into());
    }
    // Trapezoidal velocity: constant requested speed, then a linear slowdown.
    let transition = request.transition.min(distance / request.speed);
    let duration = distance / request.speed + transition * 0.5;
    let cruise = duration - transition;
    let arrival = request.start + duration;
    let end = arrival + request.idle_seconds;
    if end > 3600.0 {
        return Err("Walk-to sequence would exceed one hour.".into());
    }
    let mut sequence = document
        .animation
        .sequences
        .get(sequence_id)
        .cloned()
        .unwrap_or(AnimationSequenceDocument {
            name: name.into(),
            duration: end,
            looping: false,
            tracks: Vec::new(),
        });
    if sequence
        .tracks
        .iter()
        .any(|track| track.player == request.actor)
    {
        return Err("This actor already has tracks in the sequence. Edit those sections explicitly or choose another sequence; walk-to does not replace an existing performance.".into());
    }
    // Reject animated ancestors: the world-space destination must remain fixed.
    let mut ancestors = std::collections::BTreeSet::new();
    let mut current = request.actor.as_str();
    while let Some(parent) = document
        .nodes
        .iter()
        .find(|node| node.children.iter().any(|child| child == current))
    {
        ancestors.insert(parent.id.as_str());
        current = &parent.id;
    }
    if document
        .animation
        .players
        .values()
        .flat_map(|player| player.actions.values())
        .any(|action| {
            action
                .targets
                .iter()
                .any(|target| ancestors.contains(target.as_str()))
        })
    {
        return Err(
            "Walk-to requires static ancestors so the destination remains fixed in world space."
                .into(),
        );
    }
    let direction = delta.normalize();
    let heading = Quat::from_rotation_y(direction.x.atan2(direction.z));
    let velocity = delta / (duration - transition * 0.5);
    let cruise_position = start + velocity * cruise;
    let mut candidate = document.clone();
    let clip_id = format!("sequence-placement-{}", uuid::Uuid::new_v4());
    let action_name = format!("Walk placement {}", &uuid::Uuid::new_v4().to_string()[..8]);
    let mut position_times = vec![request.start, request.start + cruise, arrival];
    let mut positions = vec![
        velocity.to_array(),
        start.to_array(),
        velocity.to_array(),
        velocity.to_array(),
        cruise_position.to_array(),
        velocity.to_array(),
        [0.0; 3],
        destination.to_array(),
        [0.0; 3],
    ];
    let mut rotation_times = vec![request.start, arrival];
    let mut rotations = vec![heading.to_array(); 2];
    if request.start > 0.0 {
        // Hold the current authored placement before departure, even if an old
        // clip retains a different neutral pose. Do not rewrite that old rest.
        position_times.insert(0, 0.0);
        positions[0] = [0.0; 3];
        positions.splice(0..0, [[0.0; 3], start.to_array(), [0.0; 3]]);
        rotation_times.insert(0, 0.0);
        rotations.insert(0, node.transform.rotation);
    }
    candidate.animation.clips.insert(
        clip_id.clone(),
        AnimationClipDocument {
            name: "Walk to destination".into(),
            duration: arrival,
            tracks: vec![
                AnimationTrackDocument {
                    property: AnimationProperty::Translation,
                    source_path: Vec::new(),
                    interpolation: AnimationInterpolation::CubicSpline,
                    times: position_times,
                    values: AnimationValues::Vector3(positions),
                },
                AnimationTrackDocument {
                    property: AnimationProperty::Rotation,
                    source_path: Vec::new(),
                    interpolation: AnimationInterpolation::Step,
                    times: rotation_times,
                    values: AnimationValues::Quaternion(rotations),
                },
            ],
            events: Vec::new(),
        },
    );
    let mut placement = AnimationActionDocument::new(&clip_id, vec![request.actor.clone(); 2]);
    placement.enabled = false; // Owned by the sequence, not independent startup playback.
    placement.loop_mode = AnimationLoopMode::Once;
    candidate
        .animation
        .players
        .get_mut(&request.actor)
        .ok_or("Character has no animation player.")?
        .actions
        .insert(action_name.clone(), placement);
    candidate
        .animation
        .rest_transforms
        .entry(request.actor.clone())
        .or_insert_with(|| node.transform.clone());
    let make_section =
        |action: &str, start, end, looping, speed, fade_in, fade_out| SequenceSectionDocument {
            id: uuid::Uuid::new_v4().to_string(),
            action: action.into(),
            start,
            end,
            source_start: 0.0,
            source_end: None,
            speed,
            looping,
            fade_in,
            fade_out,
        };
    let rate = nominal_speed
        .filter(|speed| speed.is_finite() && *speed > 0.05)
        .map_or(1.0, |speed| {
            (request.speed / (speed * parent_scale.x * scale.x)).clamp(0.25, 4.0)
        });
    sequence.tracks.extend([
        SequenceTrackDocument {
            id: uuid::Uuid::new_v4().to_string(),
            name: "Placement".into(),
            player: request.actor.clone(),
            sections: vec![make_section(
                &action_name,
                0.0,
                arrival,
                false,
                1.0,
                0.0,
                0.0,
            )],
        },
        SequenceTrackDocument {
            id: uuid::Uuid::new_v4().to_string(),
            name: "Motion".into(),
            player: request.actor.clone(),
            sections: vec![
                make_section(
                    &walk.action,
                    request.start,
                    arrival,
                    true,
                    rate,
                    0.0,
                    transition,
                ),
                make_section(
                    &idle.action,
                    arrival - transition,
                    end,
                    true,
                    1.0,
                    transition,
                    0.0,
                ),
            ],
        },
    ]);
    sequence.duration = sequence.duration.max(end);
    candidate = upsert(&candidate, sequence_id, sequence, true)?;
    Ok((
        candidate,
        WalkToReport {
            sequence_id: sequence_id.into(),
            actor: request.actor.clone(),
            placement_action: action_name,
            distance_meters: distance,
            arrival_seconds: arrival,
            transition_start_seconds: arrival - transition,
            end_seconds: end,
            source_playback_rate: rate,
        },
    ))
}

fn parent_world(document: &SceneDocument, id: &str) -> Result<Mat4, String> {
    let mut parents = Vec::new();
    let mut current = id;
    while let Some(parent) = document
        .nodes
        .iter()
        .find(|node| node.children.iter().any(|child| child == current))
    {
        parents.push(parent);
        current = &parent.id;
    }
    let mut world = Mat4::IDENTITY;
    for parent in parents.into_iter().rev() {
        let transform = &parent.transform;
        world *= Mat4::from_scale_rotation_translation(
            transform.scale.into(),
            Quat::from_array(transform.rotation),
            transform.translation.into(),
        );
    }
    if !world.is_finite() || world.determinant().abs() < 1e-10 {
        return Err("Actor parent transform cannot be inverted.".into());
    }
    // Decomposition alone would overlook shear generated by ancestor scales.
    let (scale, rotation, position) = world.to_scale_rotation_translation();
    if !world.abs_diff_eq(
        Mat4::from_scale_rotation_translation(scale, rotation, position),
        1e-4,
    ) {
        return Err("Walk-to does not support sheared parent transforms.".into());
    }
    Ok(world)
}

#[cfg(test)]
mod tests;
