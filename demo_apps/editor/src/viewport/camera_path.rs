//! Bounded, immutable camera trajectory inspection. This uses the engine's own
//! keyframe sampler and composes the complete camera ancestor chain at each
//! time. It never seeks the editor runtime or executes scene behaviors.

use std::collections::{BTreeMap, BTreeSet};

use glam::{Mat4, Quat, Vec3, Vec4};
use myth::animation::KeyframeTrack;
use myth::gizmos::{HelperBatch, HelperDepthMode};
use myth::scene_io::{
    AnimationInterpolation, AnimationProperty, AnimationValues, NodeDocument, SceneDocument,
};

pub use crate::animation::inspection::ActionSelection as CameraPathAction;

pub const MAX_PATH_KEY_MARKERS: usize = 128;
pub const MAX_PATH_SAMPLES: usize = 257;
const MAX_SOURCE_KEYS: usize = 65_536;
const MAX_CHAIN_DEPTH: usize = 1024;

#[derive(Clone, Debug)]
pub struct MotionPathPoint {
    pub time: f32,
    pub position: Vec3,
    /// Current world viewing direction, including animated parent rotation.
    pub forward: Vec3,
    /// Step channels are discontinuous: never draw a fictitious bridge across
    /// a camera or ancestor's jump, including parent rotation/scale jumps.
    pub break_before: bool,
}

#[derive(Clone, Debug)]
pub struct CameraMotionPath {
    pub camera: String,
    pub duration: f32,
    pub actions: Vec<CameraPathAction>,
    pub points: Vec<MotionPathPoint>,
    pub keys: Vec<MotionPathPoint>,
    /// Unique source key times across the camera and its animated ancestors.
    /// More than MAX_PATH_KEY_MARKERS times are evenly reduced for display.
    pub source_key_count: usize,
}

impl CameraMotionPath {
    /// Dotted path, brighter key markers, and distinct start/end markers. The
    /// caller owns color/legend when showing multiple alternative actions.
    #[must_use]
    pub fn draw(&self, color: Vec4, pixels_per_point: f32) -> HelperBatch {
        let ppp = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
            pixels_per_point
        } else {
            1.0
        };
        let mut batch = HelperBatch {
            depth_mode: HelperDepthMode::Scene,
            ..HelperBatch::default()
        };
        for pair in self.points.windows(2) {
            if !pair[1].break_before && pair[0].position.distance_squared(pair[1].position) > 1e-12
            {
                batch.line(
                    pair[0].position.lerp(pair[1].position, 0.1),
                    pair[0].position.lerp(pair[1].position, 0.7),
                    color,
                    1.5 * ppp,
                );
            }
        }
        for key in &self.keys {
            batch.point(key.position, color, 3.0 * ppp);
            batch.line(key.position, key.position + key.forward * 0.2, color, ppp);
        }
        if let Some(start) = self.points.first() {
            batch.point(start.position, Vec4::new(0.3, 1.0, 0.6, 1.0), 4.0 * ppp);
        }
        if let Some(end) = self.points.last() {
            batch.point(end.position, Vec4::new(1.0, 0.5, 0.2, 1.0), 4.0 * ppp);
        }
        batch
    }
}

/// Explicit candidate actions that animate any TRS property on this camera or
/// an ancestor. A camera may move solely because its parent is animated.
/// Alternative actions are not combined automatically: show an action chooser
/// or separately labeled paths. Cache this result by authored document revision.
pub fn eligible_camera_path_actions(
    document: &SceneDocument,
    camera: &str,
) -> Result<Vec<CameraPathAction>, String> {
    let chain = camera_chain(document, camera)?;
    let ids: BTreeSet<_> = chain.iter().map(|node| node.id.as_str()).collect();
    let mut actions = Vec::new();
    for (player, data) in &document.animation.players {
        for (name, action) in &data.actions {
            let Some(clip) = document.animation.clips.get(&action.clip) else {
                continue;
            };
            if action
                .targets
                .iter()
                .zip(&clip.tracks)
                .any(|(target, track)| {
                    ids.contains(target.as_str()) && track.property != AnimationProperty::Weights
                })
            {
                actions.push(CameraPathAction {
                    player: player.clone(),
                    action: name.clone(),
                });
            }
        }
    }
    Ok(actions)
}

enum Channel {
    Vector(KeyframeTrack<Vec3>),
    Rotation(KeyframeTrack<Quat>),
}

struct BoundChannel {
    target: usize,
    property: AnimationProperty,
    duration: f32,
    data: Channel,
}

/// Samples explicit full-weight authoring actions on a shared clip-time axis,
/// matching AnimationInspection: startup enabled/paused/speed/loop/weight do not
/// alter this inspection, and shorter actions hold their final pose. One action
/// per player; overlapping channels fail rather than inventing a blend.
///
/// Unanimated local channels use authored transforms. Curved motion is sampled
/// by subdividing key intervals, with up to 128 exact key times and 257 total
/// points. This keeps short moves visible even when followed by a long hold.
/// Returned points are a finite approximation, not an exact spline
/// representation. No source data is changed. Rebuild/cache on revision, camera,
/// or explicit action selection.
pub fn build_camera_motion_path(
    document: &SceneDocument,
    camera: &str,
    selections: &[CameraPathAction],
) -> Result<CameraMotionPath, String> {
    if selections.is_empty() || selections.len() > 16 {
        return Err("Select 1–16 camera path actions.".into());
    }
    let chain = camera_chain(document, camera)?;
    let indices: BTreeMap<_, _> = chain
        .iter()
        .enumerate()
        .map(|(index, node)| (node.id.as_str(), index))
        .collect();
    let mut players = BTreeSet::new();
    let mut properties = BTreeSet::new();
    let mut channels = Vec::new();
    let mut key_times = Vec::new();
    let mut step_times = Vec::new();
    let mut duration = 0.0_f32;
    let mut source_keys = 0;
    for selection in selections {
        if !players.insert(&selection.player) {
            return Err("Choose at most one camera path action per player.".into());
        }
        let action = document
            .animation
            .players
            .get(&selection.player)
            .and_then(|player| player.actions.get(&selection.action))
            .ok_or("Camera path action no longer exists.")?;
        let clip = document
            .animation
            .clips
            .get(&action.clip)
            .ok_or("Camera path clip no longer exists.")?;
        if !clip.duration.is_finite()
            || clip.duration < 0.0
            || action.targets.len() != clip.tracks.len()
        {
            return Err("Camera path action has invalid duration or track bindings.".into());
        }
        let mut relevant = false;
        for (target, track) in action.targets.iter().zip(&clip.tracks) {
            let Some(&index) = indices.get(target.as_str()) else {
                continue;
            };
            if track.property == AnimationProperty::Weights {
                continue;
            }
            if !properties.insert((index, track.property)) {
                return Err("Selected camera path actions overlap on the same node and property. Inspect them separately.".into());
            }
            source_keys += track.times.len();
            if source_keys > MAX_SOURCE_KEYS {
                return Err(format!(
                    "Camera path exceeds the {MAX_SOURCE_KEYS} source-key inspection budget."
                ));
            }
            track.validate().map_err(|error| error.to_string())?;
            if track.times.last().is_some_and(|time| *time > clip.duration) {
                return Err("Camera path key exceeds its clip duration.".into());
            }
            let data = match &track.values {
                AnimationValues::Vector3(values) => Channel::Vector(KeyframeTrack::new(
                    track.times.clone(),
                    values.iter().copied().map(Vec3::from_array).collect(),
                    track.interpolation.into(),
                )),
                AnimationValues::Quaternion(values) => Channel::Rotation(KeyframeTrack::new(
                    track.times.clone(),
                    values.iter().copied().map(Quat::from_array).collect(),
                    track.interpolation.into(),
                )),
                AnimationValues::MorphWeights(_) => unreachable!("validated TRS track"),
            };
            key_times.extend(track.times.iter().copied());
            if track.interpolation == AnimationInterpolation::Step {
                step_times.extend(track.times.iter().skip(1).copied());
            }
            channels.push(BoundChannel {
                target: index,
                property: track.property,
                duration: clip.duration,
                data,
            });
            relevant = true;
        }
        if !relevant {
            return Err("Selected action does not animate this camera or its ancestors.".into());
        }
        duration = duration.max(clip.duration);
    }
    sort_times(&mut key_times);
    sort_times(&mut step_times);
    let source_key_count = key_times.len();
    if key_times.len() > MAX_PATH_KEY_MARKERS {
        key_times = (0..MAX_PATH_KEY_MARKERS)
            .map(|index| key_times[index * (key_times.len() - 1) / (MAX_PATH_KEY_MARKERS - 1)])
            .collect();
    }
    let times = subdivide_key_intervals(&key_times, duration);
    debug_assert!(times.len() <= MAX_PATH_SAMPLES);
    let mut previous = None;
    let mut points = Vec::with_capacity(times.len());
    for time in times {
        let (position, forward) = sample_pose(&chain, &channels, time)?;
        let break_before = previous.is_some_and(|last| {
            let index = step_times.partition_point(|step| *step <= last);
            step_times.get(index).is_some_and(|step| *step <= time)
        });
        points.push(MotionPathPoint {
            time,
            position,
            forward,
            break_before,
        });
        previous = Some(time);
    }
    let keys = key_times
        .into_iter()
        .map(|time| {
            let index = points
                .binary_search_by(|point| point.time.total_cmp(&time))
                .expect("key times included in bounded samples");
            points[index].clone()
        })
        .collect();
    Ok(CameraMotionPath {
        camera: camera.into(),
        duration,
        actions: selections.to_vec(),
        points,
        keys,
        source_key_count,
    })
}

fn sort_times(times: &mut Vec<f32>) {
    times.sort_unstable_by(f32::total_cmp);
    times.dedup_by(|a, b| a.to_bits() == b.to_bits());
}

fn subdivide_key_intervals(keys: &[f32], duration: f32) -> Vec<f32> {
    let mut times = Vec::with_capacity(MAX_PATH_SAMPLES);
    times.extend_from_slice(keys);
    times.extend([0.0, duration]);
    sort_times(&mut times);
    let Some((&first, &last)) = keys.first().zip(keys.last()) else {
        return times;
    };
    while times.len() < MAX_PATH_SAMPLES {
        // All channels hold outside the union's first/last key. Spending the
        // budget there can completely miss a short cubic move in a long clip.
        let midpoints: Vec<_> = times
            .windows(2)
            .filter_map(|pair| {
                let midpoint = pair[0].midpoint(pair[1]);
                (pair[0] >= first && pair[1] <= last && midpoint > pair[0] && midpoint < pair[1])
                    .then_some(midpoint)
            })
            .collect();
        if midpoints.is_empty() {
            break;
        }
        let count = midpoints.len().min(MAX_PATH_SAMPLES - times.len());
        // A partial subdivision round distributes its remaining slots across
        // the whole motion rather than always favoring the beginning.
        times.extend((0..count).map(|index| midpoints[index * midpoints.len() / count]));
        sort_times(&mut times);
    }
    times
}

fn sample_pose(
    chain: &[&NodeDocument],
    channels: &[BoundChannel],
    time: f32,
) -> Result<(Vec3, Vec3), String> {
    let mut poses: Vec<_> = chain
        .iter()
        .map(|node| {
            (
                Vec3::from_array(node.transform.translation),
                Quat::from_array(node.transform.rotation),
                Vec3::from_array(node.transform.scale),
            )
        })
        .collect();
    for channel in channels {
        let pose = &mut poses[channel.target];
        match &channel.data {
            Channel::Vector(track) if channel.property == AnimationProperty::Translation => {
                pose.0 = track.sample(time.min(channel.duration));
            }
            Channel::Vector(track) => pose.2 = track.sample(time.min(channel.duration)),
            Channel::Rotation(track) => pose.1 = track.sample(time.min(channel.duration)),
        }
    }
    let mut world = Mat4::IDENTITY;
    for (translation, rotation, scale) in poses {
        world *= Mat4::from_scale_rotation_translation(scale, rotation, translation);
    }
    let position = world.w_axis.truncate();
    if !world.is_finite() || !position.is_finite() {
        Err("Camera path sampling produced a non-finite world transform.".into())
    } else {
        let forward = world
            .transform_vector3(Vec3::NEG_Z)
            .try_normalize()
            .ok_or("Camera path has a degenerate world viewing direction.")?;
        Ok((position, forward))
    }
}

fn camera_chain<'a>(
    document: &'a SceneDocument,
    camera: &str,
) -> Result<Vec<&'a NodeDocument>, String> {
    let nodes: BTreeMap<_, _> = document
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    let camera_node = nodes
        .get(camera)
        .copied()
        .ok_or("Camera path node no longer exists.")?;
    if camera_node.camera.is_none() {
        return Err("Select a camera to show its motion path.".into());
    }
    let mut parents = BTreeMap::new();
    for node in &document.nodes {
        for child in &node.children {
            if parents.insert(child.as_str(), node.id.as_str()).is_some() {
                return Err("Camera path hierarchy has multiple parents.".into());
            }
        }
    }
    let mut chain = vec![camera_node];
    let mut seen = BTreeSet::from([camera]);
    let mut cursor = camera;
    while let Some(parent) = parents.get(cursor) {
        if chain.len() >= MAX_CHAIN_DEPTH || !seen.insert(parent) {
            return Err("Camera path hierarchy is cyclic or exceeds its depth budget.".into());
        }
        chain.push(
            nodes
                .get(parent)
                .copied()
                .ok_or("Camera path parent is missing.")?,
        );
        cursor = parent;
    }
    for node in &chain {
        node.transform
            .validate()
            .map_err(|error| error.to_string())?;
    }
    chain.reverse();
    Ok(chain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth::prelude::Camera;
    use myth::scene_io::{
        AnimationActionDocument, AnimationClipDocument, AnimationPlayerDocument,
        AnimationTrackDocument, CameraDocument,
    };

    fn fixture() -> (SceneDocument, CameraPathAction) {
        let mut document = SceneDocument::new();
        let mut parent = NodeDocument::new("rig");
        parent.transform.translation = [3.0, 0.0, 0.0];
        parent.children.push("camera".into());
        let mut camera = NodeDocument::new("camera");
        camera.transform.translation = [2.0, 0.0, 0.0];
        camera.camera =
            Some(CameraDocument::from_runtime(&Camera::new_perspective(60.0, 1.5, 0.1)).unwrap());
        document.nodes = vec![parent, camera];
        document.roots = vec!["rig".into()];
        document.animation.rest_transforms = document
            .nodes
            .iter()
            .map(|node| (node.id.clone(), node.transform.clone()))
            .collect();
        let track = AnimationTrackDocument {
            property: AnimationProperty::Translation,
            source_path: vec![],
            interpolation: AnimationInterpolation::CubicSpline,
            times: vec![0.0, 1.0],
            values: AnimationValues::Vector3(vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, -4.0, 0.0],
                [4.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]),
        };
        document.animation.clips.insert(
            "move".into(),
            AnimationClipDocument {
                name: "Move".into(),
                duration: 1.0,
                tracks: vec![track],
                events: vec![],
            },
        );
        document.animation.players.insert(
            "camera".into(),
            AnimationPlayerDocument {
                actions: BTreeMap::from([(
                    "Move".into(),
                    AnimationActionDocument::new("move", vec!["camera".into()]),
                )]),
                ..AnimationPlayerDocument::default()
            },
        );
        (
            document,
            CameraPathAction {
                player: "camera".into(),
                action: "Move".into(),
            },
        )
    }

    #[test]
    fn cubic_camera_path_uses_engine_interpolation_without_changing_document() {
        let (document, selection) = fixture();
        let before = document.clone();
        let path = build_camera_motion_path(&document, "camera", &[selection]).unwrap();
        assert_eq!(document, before);
        assert_eq!(path.source_key_count, 2);
        assert_eq!(path.keys.len(), 2);
        let middle = path
            .points
            .iter()
            .find(|point| point.time.to_bits() == 0.5_f32.to_bits())
            .unwrap();
        assert!(
            middle.position.abs_diff_eq(Vec3::new(6.0, 1.0, 0.0), 1e-5),
            "cubic tangent creates curved motion, not a straight key chord"
        );
        assert!(path.points.len() <= MAX_PATH_SAMPLES);
        assert_eq!(path.draw(Vec4::ONE, 1.0).depth_mode, HelperDepthMode::Scene);
    }

    #[tokio::test]
    async fn animated_parent_path_matches_isolated_runtime_inspection() {
        let (mut document, child_action) = fixture();
        document.nodes[0].transform.scale = [2.0, 0.5, 1.0];
        document.nodes[1].transform.rotation = Quat::from_rotation_x(0.2).to_array();
        document.animation.rest_transforms = document
            .nodes
            .iter()
            .map(|node| (node.id.clone(), node.transform.clone()))
            .collect();
        document.animation.clips.insert(
            "orbit".into(),
            AnimationClipDocument {
                name: "Orbit".into(),
                duration: 1.0,
                tracks: vec![AnimationTrackDocument {
                    property: AnimationProperty::Rotation,
                    source_path: vec![],
                    interpolation: AnimationInterpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: AnimationValues::Quaternion(vec![
                        Quat::IDENTITY.to_array(),
                        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
                    ]),
                }],
                events: vec![],
            },
        );
        document.animation.players.insert(
            "rig".into(),
            AnimationPlayerDocument {
                actions: BTreeMap::from([(
                    "Orbit".into(),
                    AnimationActionDocument::new("orbit", vec!["rig".into()]),
                )]),
                ..AnimationPlayerDocument::default()
            },
        );
        let parent_action = CameraPathAction {
            player: "rig".into(),
            action: "Orbit".into(),
        };
        let options = eligible_camera_path_actions(&document, "camera").unwrap();
        assert_eq!(options.len(), 2, "parent-only motion is discoverable");
        let selections = [child_action, parent_action];
        let path = build_camera_motion_path(&document, "camera", &selections).unwrap();
        let mut loaded =
            crate::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
                .await
                .unwrap();
        let mut inspection = crate::animation::inspection::AnimationInspection::default();
        for time in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            inspection.sample(&mut loaded, &selections, time).unwrap();
            let world = loaded
                .scene
                .node(loaded.node("camera").unwrap())
                .unwrap()
                .transform
                .world_matrix;
            let point = path
                .points
                .iter()
                .find(|point| point.time.to_bits() == time.to_bits())
                .unwrap();
            assert!(
                point
                    .position
                    .abs_diff_eq(world.translation.to_vec3(), 1e-4)
            );
            assert!(
                point
                    .forward
                    .abs_diff_eq(world.transform_vector3(Vec3::NEG_Z).normalize(), 1e-4)
            );
        }
    }

    #[test]
    fn step_tracks_break_path_instead_of_drawing_motion_between_jumps() {
        let (mut document, selection) = fixture();
        let track = &mut document.animation.clips.get_mut("move").unwrap().tracks[0];
        track.interpolation = AnimationInterpolation::Step;
        track.values = AnimationValues::Vector3(vec![[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]);
        let path = build_camera_motion_path(&document, "camera", &[selection]).unwrap();
        assert!(path.points.last().unwrap().break_before);
        assert!(
            path.points[..path.points.len() - 1]
                .iter()
                .all(|point| point.position.abs_diff_eq(Vec3::new(5.0, 0.0, 0.0), 1e-6))
        );
        for primitive in &path.draw(Vec4::ONE, 1.0).primitives {
            if let myth::gizmos::HelperPrimitive::Line { start, end, .. } = primitive {
                assert!(
                    path.keys
                        .iter()
                        .any(|key| start.abs_diff_eq(key.position, 1e-6)
                            && end.abs_diff_eq(key.position + key.forward * 0.2, 1e-6)),
                    "STEP rendering contains only key orientation ticks, no motion bridge"
                );
            }
        }
    }

    #[test]
    fn short_cubic_motion_is_not_lost_inside_a_long_clip() {
        let (mut document, selection) = fixture();
        let clip = document.animation.clips.get_mut("move").unwrap();
        clip.duration = 100.0;
        clip.tracks[0].times = vec![0.0, 0.01];
        let AnimationValues::Vector3(values) = &mut clip.tracks[0].values else {
            unreachable!()
        };
        // Keep the same arch as the 1-second fixture over a much shorter span.
        values[2] = [0.0, 400.0, 0.0];
        values[3] = [0.0, -400.0, 0.0];
        let path = build_camera_motion_path(&document, "camera", &[selection]).unwrap();
        let middle = path
            .points
            .iter()
            .find(|point| point.time.to_bits() == 0.005_f32.to_bits())
            .unwrap();
        assert!(middle.position.abs_diff_eq(Vec3::new(6.0, 1.0, 0.0), 1e-5));
        assert_eq!(
            path.points.last().unwrap().time.to_bits(),
            100.0_f32.to_bits()
        );
        assert!(path.points.len() <= MAX_PATH_SAMPLES);
    }

    #[test]
    fn dense_parent_steps_never_connect_across_omitted_key_markers() {
        let (mut document, mut selection) = fixture();
        let track = &mut document.animation.clips.get_mut("move").unwrap().tracks[0];
        track.interpolation = AnimationInterpolation::Step;
        track.property = AnimationProperty::Rotation;
        track.times = (0..1001).map(|index| index as f32 / 1000.0).collect();
        track.values = AnimationValues::Quaternion(
            track
                .times
                .iter()
                .map(|time| Quat::from_rotation_z(*time * std::f32::consts::FRAC_PI_2).to_array())
                .collect(),
        );
        let mut player = document.animation.players.remove("camera").unwrap();
        player.actions.get_mut("Move").unwrap().targets = vec!["rig".into()];
        document.animation.players.insert("rig".into(), player);
        selection.player = "rig".into();
        let path = build_camera_motion_path(&document, "camera", &[selection]).unwrap();
        assert_eq!(path.source_key_count, 1001);
        assert_eq!(path.keys.len(), MAX_PATH_KEY_MARKERS);
        assert!(path.points.len() <= MAX_PATH_SAMPLES);
        assert!(path.points.windows(2).all(
            |pair| pair[1].break_before || pair[0].position.abs_diff_eq(pair[1].position, 1e-6)
        ));
        assert!(
            path.points
                .last()
                .unwrap()
                .position
                .abs_diff_eq(Vec3::new(3.0, 2.0, 0.0), 1e-5)
        );
    }

    #[test]
    fn dense_keys_are_bounded_and_ambiguous_actions_fail_explicitly() {
        let (mut document, selection) = fixture();
        let track = &mut document.animation.clips.get_mut("move").unwrap().tracks[0];
        track.interpolation = AnimationInterpolation::Linear;
        track.times = (0..1001).map(|index| index as f32 / 1000.0).collect();
        track.values =
            AnimationValues::Vector3(track.times.iter().map(|time| [*time, 0.0, 0.0]).collect());
        let path = build_camera_motion_path(&document, "camera", std::slice::from_ref(&selection))
            .unwrap();
        assert_eq!(path.source_key_count, 1001);
        assert_eq!(path.keys.len(), MAX_PATH_KEY_MARKERS);
        assert!(path.points.len() <= MAX_PATH_SAMPLES);
        assert!(
            build_camera_motion_path(&document, "camera", &[selection.clone(), selection.clone()])
                .unwrap_err()
                .contains("one camera path action")
        );
        document
            .animation
            .players
            .insert("rig".into(), document.animation.players["camera"].clone());
        assert!(
            build_camera_motion_path(
                &document,
                "camera",
                &[
                    selection,
                    CameraPathAction {
                        player: "rig".into(),
                        action: "Move".into()
                    }
                ]
            )
            .unwrap_err()
            .contains("overlap")
        );
    }
}
