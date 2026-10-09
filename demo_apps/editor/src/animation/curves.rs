//! Explicit interpolation conversion and cubic value/tangent editing.
//! Tangents are derivatives per second, not normalized rotations.

use crate::animation::authoring::KeyValue;
use crate::animation::authoring::clip_references;
use myth::animation::Interpolatable;
use myth_scene_io::{
    AnimationInterpolation, AnimationTrackDocument, AnimationValues, Result, SceneDocument,
    SceneIoError,
};

fn invalid(message: &str) -> SceneIoError {
    SceneIoError::Invalid(format!("Animation curve: {message}"))
}

fn edit_track(
    document: &SceneDocument,
    clip: &str,
    track: usize,
    edit: impl FnOnce(&mut AnimationTrackDocument) -> Result<()>,
) -> Result<SceneDocument> {
    document.validate()?;
    if clip_references(document, clip).len() > 1 {
        return Err(invalid(
            "Make the clip unique before changing interpolation or tangents",
        ));
    }
    let mut candidate = document.clone();
    let track = candidate
        .animation
        .clips
        .get_mut(clip)
        .and_then(|clip| clip.tracks.get_mut(track))
        .ok_or_else(|| invalid("The selected track no longer exists"))?;
    edit(track)?;
    candidate.validate()?;
    Ok(candidate)
}

/// Conversion is deliberate and undoable: cubic creation uses flat tangents;
/// leaving cubic keeps knot values and discards tangents. Neither operation
/// claims to preserve the interpolated motion between the authored knots.
pub fn convert_interpolation(
    document: &SceneDocument,
    clip: &str,
    track: usize,
    interpolation: AnimationInterpolation,
) -> Result<SceneDocument> {
    edit_track(document, clip, track, |track| {
        let old = track.interpolation;
        if old == interpolation {
            return Ok(());
        }
        match &mut track.values {
            AnimationValues::Vector3(values) => {
                convert_values(values, old, interpolation, |_| [0.0; 3]);
            }
            AnimationValues::Quaternion(values) => {
                if interpolation == AnimationInterpolation::CubicSpline {
                    // Linear quaternion interpolation uses the shortest arc.
                    // Equivalent antipodal knots must not produce a zero cubic
                    // midpoint when flat tangents are introduced.
                    for index in 1..values.len() {
                        if glam::Quat::from_array(values[index - 1])
                            .dot(glam::Quat::from_array(values[index]))
                            < 0.0
                        {
                            values[index] = values[index].map(|value| -value);
                        }
                    }
                }
                convert_values(values, old, interpolation, |_| [0.0; 4]);
            }
            AnimationValues::MorphWeights(values) => {
                convert_values(values, old, interpolation, |value| vec![0.0; value.len()]);
            }
        }
        track.interpolation = interpolation;
        Ok(())
    })
}

fn convert_values<T: Clone>(
    values: &mut Vec<T>,
    old: AnimationInterpolation,
    new: AnimationInterpolation,
    zero: impl Fn(&T) -> T,
) {
    if old == AnimationInterpolation::CubicSpline {
        *values = values.iter().skip(1).step_by(3).cloned().collect();
    } else if new == AnimationInterpolation::CubicSpline {
        *values = values
            .iter()
            .flat_map(|value| [zero(value), value.clone(), zero(value)])
            .collect();
    }
}

/// Replace one cubic triplet; expected time guards stale numerical selections.
/// Rotation values are normalized while incoming/outgoing derivatives retain
/// their magnitudes, including valid zero quaternion tangents.
#[allow(clippy::too_many_arguments)]
pub fn set_cubic_key(
    document: &SceneDocument,
    clip: &str,
    track: usize,
    key: usize,
    expected_time: f32,
    value: KeyValue,
    incoming: KeyValue,
    outgoing: KeyValue,
) -> Result<SceneDocument> {
    edit_track(document, clip, track, |track| {
        if track.interpolation != AnimationInterpolation::CubicSpline
            || track
                .times
                .get(key)
                .is_none_or(|time| time.to_bits() != expected_time.to_bits())
        {
            return Err(invalid("The cubic key selection is stale"));
        }
        let index = key * 3;
        match (&mut track.values, incoming, value, outgoing) {
            (
                AnimationValues::Vector3(values),
                KeyValue::Vector3(input),
                KeyValue::Vector3(value),
                KeyValue::Vector3(output),
            ) => {
                values[index..index + 3].copy_from_slice(&[input, value, output]);
            }
            (
                AnimationValues::Quaternion(values),
                KeyValue::Quaternion(input),
                KeyValue::Quaternion(value),
                KeyValue::Quaternion(output),
            ) => {
                let norm = value
                    .iter()
                    .map(|value| f64::from(*value).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if !norm.is_finite() || norm == 0.0 {
                    return Err(invalid("Rotation values must be finite and nonzero"));
                }
                let value = value.map(|value| (f64::from(value) / norm) as f32);
                // Keep the edited knot in its previous quaternion hemisphere.
                // A sign change represents the same rotation; changing only
                // its value would otherwise reverse the cubic derivatives.
                let sign = if glam::Quat::from_array(values[index + 1])
                    .dot(glam::Quat::from_array(value))
                    < 0.0
                {
                    -1.0
                } else {
                    1.0
                };
                values[index..index + 3].copy_from_slice(&[
                    input.map(|value| value * sign),
                    value.map(|value| value * sign),
                    output.map(|value| value * sign),
                ]);
            }
            (
                AnimationValues::MorphWeights(values),
                KeyValue::Weights(input),
                KeyValue::Weights(value),
                KeyValue::Weights(output),
            ) => {
                let width = values[index + 1].len();
                if [input.len(), value.len(), output.len()]
                    .iter()
                    .any(|length| *length != width)
                {
                    return Err(invalid(
                        "Morph tangents and values must retain the target width",
                    ));
                }
                values[index..index + 3].clone_from_slice(&[input, value, output]);
            }
            _ => return Err(invalid("Value/tangent types must match the track")),
        }
        Ok(())
    })
}

/// Sample a component for the curve display using the engine's Hermite layout.
/// Quaternion cubic interpolation normalizes the interpolated value as runtime
/// does. Endpoint sampling holds values, never the adjacent tangent entries.
#[must_use]
pub fn cubic_component(track: &AnimationTrackDocument, time: f32, channel: usize) -> f32 {
    let component = |index: usize, channel: usize| match &track.values {
        AnimationValues::Vector3(values) => values[index][channel],
        AnimationValues::Quaternion(values) => values[index][channel],
        AnimationValues::MorphWeights(values) => values[index][channel],
    };
    let left = track
        .times
        .partition_point(|key| *key <= time)
        .saturating_sub(1);
    let right = (left + 1).min(track.times.len() - 1);
    if left == right || time <= track.times[0] {
        return component(left * 3 + 1, channel);
    }
    let span = track.times[right] - track.times[left];
    let t = if span > 1.0e-6 {
        (time - track.times[left]) / span
    } else {
        0.0
    }
    .clamp(0.0, 1.0);
    if let AnimationValues::Quaternion(values) = &track.values {
        glam::Quat::interpolate_cubic(
            &glam::Quat::from_array(values[left * 3 + 1]),
            &glam::Quat::from_array(values[left * 3 + 2]),
            &glam::Quat::from_array(values[right * 3]),
            &glam::Quat::from_array(values[right * 3 + 1]),
            t,
            span,
        )
        .to_array()[channel]
    } else {
        f32::interpolate_cubic(
            &component(left * 3 + 1, channel),
            &component(left * 3 + 2, channel),
            &component(right * 3, channel),
            &component(right * 3 + 1, channel),
            t,
            span,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::authoring as animation_authoring;
    use crate::animation::authoring::TrsChannels;
    use crate::animation::pose::PoseSession;
    use crate::scene::session::EditorSession;
    use crate::scene::workflow;
    use myth_scene_io::{NodeDocument, TransformDocument};

    fn motion() -> (SceneDocument, String, String) {
        let mut document = SceneDocument::new();
        document.nodes.push(NodeDocument::new("node"));
        document.roots.push("node".into());
        let document =
            animation_authoring::create_transform_clip(&document, "node", TrsChannels::TR).unwrap();
        let (action, binding) = document.animation.players["node"]
            .actions
            .first_key_value()
            .unwrap();
        let action = action.clone();
        let clip = binding.clip.clone();
        let pose = TransformDocument {
            translation: [2.0, 0.0, 0.0],
            ..Default::default()
        };
        let document = animation_authoring::record_transform(
            &document,
            "node",
            &action,
            "node",
            2.0,
            &pose,
            TrsChannels::TR,
        )
        .unwrap();
        (document, action, clip)
    }

    #[tokio::test]
    async fn cubic_tangents_change_runtime_motion_and_undo_preserves_knots_and_defaults() {
        let (source, action, clip) = motion();
        let cubic =
            convert_interpolation(&source, &clip, 0, AnimationInterpolation::CubicSpline).unwrap();
        let edited = set_cubic_key(
            &cubic,
            &clip,
            0,
            0,
            0.0,
            KeyValue::Vector3([0.0; 3]),
            KeyValue::Vector3([0.0; 3]),
            KeyValue::Vector3([4.0, 0.0, 0.0]),
        )
        .unwrap();
        let track = &edited.animation.clips[&clip].tracks[0];
        assert!((cubic_component(track, 1.0, 0) - 2.0).abs() < 1.0e-6);
        let mut loaded = workflow::instantiate_document(&edited, &std::env::temp_dir())
            .await
            .unwrap();
        PoseSession::new("node", &action, 1.0)
            .sample(&mut loaded)
            .unwrap();
        assert!(
            (loaded
                .scene
                .node(loaded.node("node").unwrap())
                .unwrap()
                .transform
                .position
                .x
                - 2.0)
                .abs()
                < 1.0e-6
        );
        assert_eq!(edited.nodes, source.nodes);
        assert_eq!(
            edited.animation.rest_transforms,
            source.animation.rest_transforms
        );
        let mut session =
            EditorSession::from_document(cubic.clone(), std::env::temp_dir(), None).unwrap();
        session
            .apply_document("Edit tangent", edited.clone())
            .unwrap();
        session.undo();
        assert_eq!(session.document, cubic);
        session.redo();
        assert_eq!(session.document, edited);
        let linear =
            convert_interpolation(&edited, &clip, 0, AnimationInterpolation::Linear).unwrap();
        assert_eq!(
            linear.animation.clips[&clip].tracks[0],
            source.animation.clips[&clip].tracks[0]
        );
    }

    #[test]
    fn curve_edits_reject_shared_stale_and_nonfinite_data_atomically() {
        let (source, action, clip) = motion();
        let cubic =
            convert_interpolation(&source, &clip, 0, AnimationInterpolation::CubicSpline).unwrap();
        let original = cubic.clone();
        for (time, derivative) in [(0.25, 0.0), (0.0, f32::NAN), (0.0, f32::INFINITY)] {
            assert!(
                set_cubic_key(
                    &cubic,
                    &clip,
                    0,
                    0,
                    time,
                    KeyValue::Vector3([0.0; 3]),
                    KeyValue::Vector3([derivative; 3]),
                    KeyValue::Vector3([0.0; 3])
                )
                .is_err()
            );
        }
        assert_eq!(cubic, original);
        let mut shared = cubic.clone();
        let binding = shared.animation.players["node"].actions[&action].clone();
        shared
            .animation
            .players
            .get_mut("node")
            .unwrap()
            .actions
            .insert("Shared".into(), binding);
        assert!(convert_interpolation(&shared, &clip, 0, AnimationInterpolation::Linear).is_err());
    }

    #[test]
    fn flat_rotation_conversion_preserves_antipodal_rotations_without_zero_midpoint() {
        let (mut source, _, clip) = motion();
        let AnimationValues::Quaternion(values) =
            &mut source.animation.clips.get_mut(&clip).unwrap().tracks[1].values
        else {
            unreachable!()
        };
        values[1] = values[0].map(|value| -value);
        let cubic =
            convert_interpolation(&source, &clip, 1, AnimationInterpolation::CubicSpline).unwrap();
        let track = &cubic.animation.clips[&clip].tracks[1];
        let quaternion = glam::Quat::from_array(std::array::from_fn(|channel| {
            cubic_component(track, 1.0, channel)
        }));
        assert!(quaternion.is_finite() && quaternion.dot(glam::Quat::IDENTITY).abs() > 0.99999);
        let edited = set_cubic_key(
            &cubic,
            &clip,
            1,
            0,
            0.0,
            KeyValue::Quaternion([0.0, 0.0, 0.0, 2.0]),
            KeyValue::Quaternion([0.0; 4]),
            KeyValue::Quaternion([0.0, 0.5, 0.0, 0.0]),
        )
        .unwrap();
        let AnimationValues::Quaternion(values) = &edited.animation.clips[&clip].tracks[1].values
        else {
            unreachable!()
        };
        assert_eq!(values[0].map(f32::to_bits), [0.0_f32; 4].map(f32::to_bits));
        assert_eq!(
            values[1].map(f32::to_bits),
            [0.0_f32, 0.0, 0.0, 1.0].map(f32::to_bits)
        );
        assert_eq!(
            values[2].map(f32::to_bits),
            [0.0_f32, 0.5, 0.0, 0.0].map(f32::to_bits)
        );
    }
}
