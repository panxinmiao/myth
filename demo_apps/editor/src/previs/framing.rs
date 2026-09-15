//! Deterministic photography geometry. These helpers use authored primitive
//! geometry and hierarchy transforms, never display names or proxy dimensions.
//! Projected bounds are conservative framing evidence, not an occlusion test.

use std::collections::BTreeMap;

use glam::{DMat3, DMat4, DQuat, DVec3, Mat4};
use myth_scene_io::{
    AssetDocument, CameraDocument, GeometryDocument, ProjectionDocument, SceneDocument,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FramingParameters {
    /// World direction from the subject towards the camera; not an eye position.
    pub subject_to_camera: [f32; 3],
    pub up: [f32; 3],
    /// Maximum fraction of both frame axes occupied by the projected bounds.
    pub occupancy: f32,
    pub width: u32,
    pub height: u32,
}

impl Default for FramingParameters {
    fn default() -> Self {
        Self {
            subject_to_camera: [0.0, 0.0, 1.0],
            up: [0.0, 1.0, 0.0],
            occupancy: 0.8,
            width: 1280,
            height: 720,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl WorldBounds {
    fn corners(self) -> Result<[DVec3; 8], String> {
        let min = vector(self.min);
        let max = vector(self.max);
        if !min.is_finite() || !max.is_finite() || min.cmpgt(max).any() {
            return Err("subject bounds must be finite and ordered".into());
        }
        if (max - min).max_element() <= 1e-8 {
            return Err("subject bounds have no measurable extent".into());
        }
        Ok(box_corners(min, max))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProjectedBounds {
    /// Normalized device coordinates: left/bottom are -1, right/top are +1.
    pub min: [f64; 2],
    pub max: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct FramingReport {
    pub world_bounds: WorldBounds,
    pub camera_world_position: [f64; 3],
    pub camera_world_rotation_xyzw: [f64; 4],
    pub output_aspect: f64,
    pub vertical_fov_radians: f64,
    pub near: f64,
    pub far: Option<f64>,
    /// Positive depth is in front of the camera, along its local -Z axis.
    pub camera_depth_range: [f64; 2],
    /// Absent when a corner is on or behind the eye plane: a finite projected
    /// rectangle would incorrectly imply that such a bound can be framed.
    pub projected_bounds_ndc: Option<ProjectedBounds>,
    pub frame_occupancy: Option<[f64; 2]>,
    pub all_corners_in_front: bool,
    pub clipped_by_near: bool,
    pub clipped_by_far: bool,
    pub fully_inside_frustum: bool,
    pub warnings: Vec<String>,
}

/// Fit a static subject's world AABB while preserving the selected camera's
/// lens, AA, scale, animation and every other node. Rigid camera parents may be
/// translated/rotated; scaled, reflected or sheared parents are rejected.
pub fn frame_subject(
    document: &SceneDocument,
    camera_id: &str,
    subject_id: &str,
    settings: &FramingParameters,
) -> Result<(SceneDocument, FramingReport), String> {
    document.validate().map_err(|error| error.to_string())?;
    if !settings.occupancy.is_finite() || !(0.1..=0.95).contains(&settings.occupancy) {
        return Err("framing occupancy must be within 0.1..=0.95".into());
    }
    let aspect = output_aspect(settings.width, settings.height)?;
    let worlds = hierarchy(document)?;
    let camera_index = document
        .nodes
        .iter()
        .position(|node| node.id == camera_id)
        .ok_or_else(|| format!("camera node '{camera_id}' does not exist"))?;
    let camera_node = &document.nodes[camera_index];
    let camera = camera_node
        .camera
        .as_ref()
        .ok_or_else(|| format!("node '{camera_id}' is not a camera"))?;
    perspective(camera)?;
    // Moving a camera in the subject's own branch changes the target bounds.
    if is_descendant(document, subject_id, camera_id)
        || is_descendant(document, camera_id, subject_id)
    {
        return Err("camera and subject must be in independent hierarchy branches".into());
    }
    let camera_world = worlds
        .get(camera_id)
        .ok_or_else(|| "camera has no world transform".to_owned())?
        .matrix;
    rigid_pose(camera_world)?;
    if !vector(camera_node.transform.scale).abs_diff_eq(DVec3::ONE, 1e-6) {
        return Err("framing requires unit camera scale".into());
    }
    let parent_world = document
        .nodes
        .iter()
        .find(|node| node.children.iter().any(|child| child == camera_id))
        .map_or(DMat4::IDENTITY, |parent| worlds[&parent.id].matrix);
    rigid_pose(parent_world)?;
    let bounds = authored_bounds(document, subject_id, &worlds)?;
    let corners = bounds.corners()?;
    let center = (vector(bounds.min) + vector(bounds.max)) * 0.5;
    let back = vector(settings.subject_to_camera);
    let up_hint = vector(settings.up);
    if !back.is_finite()
        || !up_hint.is_finite()
        || back.length_squared() < 1e-12
        || up_hint.length_squared() < 1e-12
    {
        return Err("framing directions must be finite and nonzero".into());
    }
    let back = back.normalize();
    let right = up_hint.normalize().cross(back);
    if right.length_squared() < 1e-10 {
        return Err("framing up and subject-to-camera directions must not be parallel".into());
    }
    let right = right.normalize();
    let up = back.cross(right).normalize();
    let tan_y = (f64::from(camera.fov_radians) * 0.5).tan();
    let tan_x = tan_y * aspect;
    let occupancy = f64::from(settings.occupancy);
    let margin = (vector(bounds.max) - vector(bounds.min))
        .length()
        .max(f64::from(camera.near))
        .max(1.0)
        * 1e-5;
    let mut distance = 0.0_f64;
    for corner in corners {
        let offset = corner - center;
        // depth = distance - offset.dot(back). Each corner independently
        // constrains the minimum distance on X, Y and the near clip plane.
        let depth_required = (offset.dot(right).abs() / (tan_x * occupancy))
            .max(offset.dot(up).abs() / (tan_y * occupancy))
            .max(f64::from(camera.near));
        distance = distance.max(offset.dot(back) + depth_required + margin);
    }
    let eye = center + back * distance;
    let orientation = DQuat::from_mat3(&DMat3::from_cols(right, up, back)).normalize();
    let target_world = DMat4::from_rotation_translation(orientation, eye);
    let local = parent_world.inverse() * target_world;
    let (translation, rotation) = rigid_pose(local)?;
    let mut candidate = document.clone();
    let transform = &mut candidate.nodes[camera_index].transform;
    transform.translation = translation.as_vec3().to_array();
    transform.rotation = rotation.as_quat().normalize().to_array();
    transform.validate().map_err(|error| error.to_string())?;
    // Recheck the actual authored f32 result rather than only the f64 solution.
    let updated_world = hierarchy(&candidate)?[camera_id].matrix;
    let mut report = describe_matrix(bounds, updated_world, camera, aspect)?;
    let fits_occupancy = report.projected_bounds_ndc.is_some_and(|rect| {
        rect.min.iter().all(|value| *value >= -occupancy - 1e-4)
            && rect.max.iter().all(|value| *value <= occupancy + 1e-4)
    });
    if !report.fully_inside_frustum || !fits_occupancy {
        return Err(
            "subject cannot fit the requested framing within the camera clip range and transform precision; adjust the lens/clip planes or scene scale"
                .into(),
        );
    }
    report.warnings.push(authored_warning().into());
    Ok((candidate, report))
}

/// Describe current authored transforms. Animation, skinning, morphs and
/// behavior evaluation require separately verified bounds from the loaded pose.
pub fn describe_subject(
    document: &SceneDocument,
    camera_id: &str,
    subject_id: &str,
    width: u32,
    height: u32,
) -> Result<FramingReport, String> {
    document.validate().map_err(|error| error.to_string())?;
    let aspect = output_aspect(width, height)?;
    let worlds = hierarchy(document)?;
    let node = document
        .nodes
        .iter()
        .find(|node| node.id == camera_id)
        .ok_or_else(|| format!("camera node '{camera_id}' does not exist"))?;
    let camera = node
        .camera
        .as_ref()
        .ok_or_else(|| format!("node '{camera_id}' is not a camera"))?;
    let bounds = authored_bounds(document, subject_id, &worlds)?;
    let mut report = describe_matrix(bounds, worlds[camera_id].matrix, camera, aspect)?;
    report.warnings.push(authored_warning().into());
    Ok(report)
}

/// A caller with loaded geometry may supply verified bounds, including a
/// sampled pose. The caller is responsible for complete/deformed world bounds.
pub fn describe_bounds(
    bounds: WorldBounds,
    camera_world: Mat4,
    camera: &CameraDocument,
    width: u32,
    height: u32,
) -> Result<FramingReport, String> {
    describe_matrix(
        bounds,
        camera_world.as_dmat4(),
        camera,
        output_aspect(width, height)?,
    )
}

fn describe_matrix(
    bounds: WorldBounds,
    camera_world: DMat4,
    camera: &CameraDocument,
    aspect: f64,
) -> Result<FramingReport, String> {
    perspective(camera)?;
    let (eye, orientation) = rigid_pose(camera_world)?;
    let inverse = camera_world.inverse();
    let tan_y = (f64::from(camera.fov_radians) * 0.5).tan();
    let tan_x = tan_y * aspect;
    let mut min_depth = f64::INFINITY;
    let mut max_depth = f64::NEG_INFINITY;
    let mut rect = ProjectedBounds {
        min: [f64::INFINITY; 2],
        max: [f64::NEG_INFINITY; 2],
    };
    let mut inside_xy = true;
    for corner in bounds.corners()? {
        let local = inverse.transform_point3(corner);
        let depth = -local.z;
        min_depth = min_depth.min(depth);
        max_depth = max_depth.max(depth);
        if depth > 0.0 {
            let projected = [local.x / (depth * tan_x), local.y / (depth * tan_y)];
            for (axis, coordinate) in projected.into_iter().enumerate() {
                rect.min[axis] = rect.min[axis].min(coordinate);
                rect.max[axis] = rect.max[axis].max(coordinate);
                inside_xy &= (-1.0..=1.0).contains(&coordinate);
            }
        } else {
            inside_xy = false;
        }
    }
    let all_corners_in_front = min_depth > 0.0;
    let near = f64::from(camera.near);
    let far = camera.far.map(f64::from);
    let clipped_by_near = min_depth < near;
    let clipped_by_far = far.is_some_and(|value| max_depth > value);
    Ok(FramingReport {
        world_bounds: bounds,
        camera_world_position: eye.to_array(),
        camera_world_rotation_xyzw: orientation.to_array(),
        output_aspect: aspect,
        vertical_fov_radians: f64::from(camera.fov_radians),
        near,
        far,
        camera_depth_range: [min_depth, max_depth],
        projected_bounds_ndc: all_corners_in_front.then_some(rect),
        frame_occupancy: all_corners_in_front.then_some([
            (rect.max[0] - rect.min[0]) * 0.5,
            (rect.max[1] - rect.min[1]) * 0.5,
        ]),
        all_corners_in_front,
        clipped_by_near,
        clipped_by_far,
        fully_inside_frustum: inside_xy && !clipped_by_near && !clipped_by_far,
        warnings: vec![
            "Conservative world bounds projection; occlusion, material transparency and pixel visibility are not evaluated."
                .into(),
        ],
    })
}

fn authored_warning() -> &'static str {
    "Authored primitive transforms only; animation and behaviors are not sampled. Sphere envelopes are conservative analytic bounds."
}

fn perspective(camera: &CameraDocument) -> Result<(), String> {
    camera.validate().map_err(|error| error.to_string())?;
    if camera.projection != ProjectionDocument::Perspective {
        return Err("photography framing currently requires a perspective camera".into());
    }
    Ok(())
}

fn output_aspect(width: u32, height: u32) -> Result<f64, String> {
    if !(64..=4096).contains(&width) || !(64..=4096).contains(&height) {
        return Err("framing output dimensions must be within 64..=4096".into());
    }
    Ok(f64::from(width) / f64::from(height))
}

fn vector(value: [f32; 3]) -> DVec3 {
    DVec3::from_array(value.map(f64::from))
}

fn box_corners(min: DVec3, max: DVec3) -> [DVec3; 8] {
    std::array::from_fn(|index| {
        DVec3::new(
            if index & 1 == 0 { min.x } else { max.x },
            if index & 2 == 0 { min.y } else { max.y },
            if index & 4 == 0 { min.z } else { max.z },
        )
    })
}

fn rigid_pose(matrix: DMat4) -> Result<(DVec3, DQuat), String> {
    let x = matrix.x_axis.truncate();
    let y = matrix.y_axis.truncate();
    let z = matrix.z_axis.truncate();
    if !matrix.is_finite()
        || x.length_squared().mul_add(1.0, -1.0).abs() > 1e-5
        || y.length_squared().mul_add(1.0, -1.0).abs() > 1e-5
        || z.length_squared().mul_add(1.0, -1.0).abs() > 1e-5
        || x.dot(y).abs() > 1e-5
        || x.dot(z).abs() > 1e-5
        || y.dot(z).abs() > 1e-5
        || (x.cross(y).dot(z) - 1.0).abs() > 1e-5
        || matrix.x_axis.w.abs() > 1e-8
        || matrix.y_axis.w.abs() > 1e-8
        || matrix.z_axis.w.abs() > 1e-8
        || (matrix.w_axis.w - 1.0).abs() > 1e-8
    {
        return Err("camera world transform and parents must be rigid: no scaling, reflection, shear, singular or non-finite transforms".into());
    }
    Ok((
        matrix.w_axis.truncate(),
        DQuat::from_mat3(&DMat3::from_cols(x, y, z)).normalize(),
    ))
}

struct WorldPose {
    matrix: DMat4,
    visible: bool,
}

fn hierarchy(document: &SceneDocument) -> Result<BTreeMap<String, WorldPose>, String> {
    let nodes: BTreeMap<_, _> = document.nodes.iter().map(|node| (&node.id, node)).collect();
    let mut result = BTreeMap::new();
    let mut pending: Vec<_> = document
        .roots
        .iter()
        .map(|id| (id, DMat4::IDENTITY))
        .collect();
    while let Some((id, parent)) = pending.pop() {
        let node = nodes
            .get(id)
            .ok_or_else(|| format!("missing node '{id}' in hierarchy"))?;
        let local = DMat4::from_scale_rotation_translation(
            vector(node.transform.scale),
            DQuat::from_array(node.transform.rotation.map(f64::from)),
            vector(node.transform.translation),
        );
        let matrix = parent * local;
        if !matrix.is_finite() {
            return Err(format!("node '{id}' world transform is non-finite"));
        }
        // Myth visibility is a per-node render flag, not inherited state.
        let visible = node.visible;
        if result
            .insert(id.clone(), WorldPose { matrix, visible })
            .is_some()
        {
            return Err("scene hierarchy is not a tree".into());
        }
        pending.extend(node.children.iter().map(|child| (child, matrix)));
    }
    Ok(result)
}

fn is_descendant(document: &SceneDocument, ancestor: &str, child: &str) -> bool {
    let mut current = child;
    loop {
        if current == ancestor {
            return true;
        }
        let Some(parent) = document
            .nodes
            .iter()
            .find(|node| node.children.iter().any(|id| id == current))
        else {
            return false;
        };
        current = &parent.id;
    }
}

fn authored_bounds(
    document: &SceneDocument,
    subject_id: &str,
    worlds: &BTreeMap<String, WorldPose>,
) -> Result<WorldBounds, String> {
    let nodes: BTreeMap<_, _> = document
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    if !nodes.contains_key(subject_id) {
        return Err(format!("subject node '{subject_id}' does not exist"));
    }
    let mut pending = vec![subject_id];
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    while let Some(id) = pending.pop() {
        let node = nodes[id];
        let pose = &worlds[id];
        pending.extend(node.children.iter().map(String::as_str));
        if !pose.visible {
            continue;
        }
        if node.gaussian.is_some() {
            return Err(format!(
                "subject node '{id}' has Gaussian geometry; verified loaded world bounds are required"
            ));
        }
        let Some(mesh) = node.mesh.as_ref().filter(|mesh| mesh.visible) else {
            continue;
        };
        if document.animation.skins.contains_key(id)
            || document.animation.morph_weights.contains_key(id)
        {
            return Err(format!(
                "subject node '{id}' has skin or morph deformation; verified loaded pose bounds are required"
            ));
        }
        let half = match document.assets.get(&mesh.geometry) {
            Some(AssetDocument::Geometry(GeometryDocument::Box { size })) => vector(*size) * 0.5,
            Some(AssetDocument::Geometry(GeometryDocument::Sphere { radius, .. })) => {
                // Row lengths give the analytic ellipsoid extents, including
                // nonuniform scale and rotated/sheared subject hierarchies.
                let matrix = pose.matrix;
                let extent = DVec3::new(
                    DVec3::new(matrix.x_axis.x, matrix.y_axis.x, matrix.z_axis.x).length(),
                    DVec3::new(matrix.x_axis.y, matrix.y_axis.y, matrix.z_axis.y).length(),
                    DVec3::new(matrix.x_axis.z, matrix.y_axis.z, matrix.z_axis.z).length(),
                ) * f64::from(*radius);
                let center = matrix.w_axis.truncate();
                min = min.min(center - extent);
                max = max.max(center + extent);
                continue;
            }
            Some(AssetDocument::Geometry(GeometryDocument::Plane { size })) => {
                DVec3::new(f64::from(size[0]) * 0.5, f64::from(size[1]) * 0.5, 0.0)
            }
            Some(AssetDocument::Geometry(
                GeometryDocument::Native { .. } | GeometryDocument::GltfPrimitive { .. },
            )) => {
                return Err(format!(
                    "subject node '{id}' uses external geometry; verified loaded world bounds are required"
                ));
            }
            _ => return Err(format!("subject node '{id}' has no supported geometry")),
        };
        for corner in box_corners(-half, half) {
            let point = pose.matrix.transform_point3(corner);
            min = min.min(point);
            max = max.max(point);
        }
    }
    if !min.is_finite() || !max.is_finite() {
        return Err("subject subtree has no visible measurable geometry".into());
    }
    let bounds = WorldBounds {
        min: min.to_array().map(|value| {
            let rounded = value as f32;
            if f64::from(rounded) > value {
                rounded.next_down()
            } else {
                rounded
            }
        }),
        max: max.to_array().map(|value| {
            let rounded = value as f32;
            if f64::from(rounded) < value {
                rounded.next_up()
            } else {
                rounded
            }
        }),
    };
    bounds.corners()?;
    Ok(bounds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use myth::prelude::Camera;
    use myth_scene_io::{MaterialDocument, MeshDocument, NodeDocument};

    fn fixture() -> SceneDocument {
        let mut document = SceneDocument::new();
        document.assets.insert(
            "box".into(),
            AssetDocument::Geometry(GeometryDocument::Box { size: [2.0; 3] }),
        );
        document.assets.insert(
            "grey".into(),
            AssetDocument::Material(MaterialDocument::physical([0.5; 4], 0.8, 0.0)),
        );
        let mut subject = NodeDocument::new("subject");
        subject.mesh = Some(MeshDocument::new("box", "grey"));
        let mut camera = NodeDocument::new("camera");
        camera.camera =
            Some(CameraDocument::from_runtime(&Camera::new_perspective(50.0, 1.5, 0.1)).unwrap());
        camera.camera.as_mut().unwrap().far = Some(100.0);
        camera.transform.translation = [0.0, 0.0, 6.0];
        document.roots = vec![subject.id.clone(), camera.id.clone()];
        document.nodes = vec![subject, camera];
        document.validate().unwrap();
        document
    }

    #[test]
    fn fits_all_corners_and_changes_only_camera_pose() {
        let document = fixture();
        let parameters = FramingParameters::default();
        let (mut candidate, report) =
            frame_subject(&document, "camera", "subject", &parameters).unwrap();
        assert!(report.fully_inside_frustum);
        assert!(report.frame_occupancy.unwrap().iter().all(|v| *v <= 0.8001));
        assert!(report.frame_occupancy.unwrap().iter().any(|v| *v > 0.799));
        assert_eq!(candidate.nodes[1].camera, document.nodes[1].camera);
        candidate.nodes[1].transform = document.nodes[1].transform.clone();
        assert_eq!(candidate, document);
    }

    #[test]
    fn hierarchy_rotation_and_nonuniform_subject_scale_affect_actual_bounds() {
        let mut document = fixture();
        document.nodes[0].transform.translation = [1.0, 0.0, 0.0];
        document.nodes[0].transform.scale = [2.0, 1.0, 0.5];
        let mut parent = NodeDocument::new("parent");
        parent.transform.translation = [4.0, 2.0, -3.0];
        parent.transform.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        parent.children.push("subject".into());
        document.nodes.push(parent);
        document.roots[0] = "parent".into();
        let (_, report) =
            frame_subject(&document, "camera", "parent", &FramingParameters::default()).unwrap();
        assert!(
            Vec3::from_array(report.world_bounds.min).abs_diff_eq(Vec3::new(3.5, 1.0, -6.0), 1e-5)
        );
        assert!(
            Vec3::from_array(report.world_bounds.max).abs_diff_eq(Vec3::new(4.5, 3.0, -2.0), 1e-5)
        );
        assert!(report.fully_inside_frustum);
    }

    #[test]
    fn narrow_output_requires_more_distance_and_uses_output_aspect() {
        let document = fixture();
        let (_, wide) = frame_subject(
            &document,
            "camera",
            "subject",
            &FramingParameters {
                width: 1920,
                height: 1080,
                ..Default::default()
            },
        )
        .unwrap();
        let (_, narrow) = frame_subject(
            &document,
            "camera",
            "subject",
            &FramingParameters {
                width: 1080,
                height: 1920,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(narrow.camera_world_position[2] > wide.camera_world_position[2]);
        assert!(narrow.fully_inside_frustum && wide.fully_inside_frustum);
        assert!((narrow.output_aspect - 1080.0 / 1920.0).abs() < 1e-12);
    }

    #[test]
    fn rotated_camera_parent_is_converted_back_to_local_trs() {
        let mut document = fixture();
        let mut parent = NodeDocument::new("rig");
        parent.transform.translation = [5.0, 1.0, -2.0];
        parent.transform.rotation = Quat::from_rotation_y(0.7).to_array();
        parent.children.push("camera".into());
        document.nodes.push(parent);
        document.roots[1] = "rig".into();
        let (candidate, report) = frame_subject(
            &document,
            "camera",
            "subject",
            &FramingParameters::default(),
        )
        .unwrap();
        assert!(report.fully_inside_frustum);
        assert!(report.camera_world_position[0].abs() < 1e-5);
        assert!(report.camera_world_position[1].abs() < 1e-5);
        assert_eq!(candidate.nodes[2], document.nodes[2]);
        assert!(
            !Vec3::from_array(candidate.nodes[1].transform.translation).abs_diff_eq(
                Vec3::from_array(report.camera_world_position.map(|v| v as f32)),
                0.1
            )
        );
        document.nodes[2].transform.scale = [2.0, 1.0, 1.0];
        assert!(
            frame_subject(
                &document,
                "camera",
                "subject",
                &FramingParameters::default()
            )
            .unwrap_err()
            .contains("rigid")
        );
        document.nodes[2].transform.scale = [0.0, 1.0, 1.0];
        assert!(
            frame_subject(
                &document,
                "camera",
                "subject",
                &FramingParameters::default()
            )
            .is_err()
        );
    }

    #[test]
    fn reports_clipping_and_behind_eye_without_a_false_finite_rectangle() {
        let document = fixture();
        let camera = document.nodes[1].camera.as_ref().unwrap();
        let bounds = WorldBounds {
            min: [-1.0; 3],
            max: [1.0; 3],
        };
        let behind = describe_bounds(bounds, Mat4::IDENTITY, camera, 1280, 720).unwrap();
        assert!(!behind.all_corners_in_front);
        assert!(!behind.fully_inside_frustum);
        assert!(behind.clipped_by_near);
        assert!(behind.projected_bounds_ndc.is_none());
        let near = describe_bounds(
            bounds,
            Mat4::from_translation(Vec3::new(0.0, 0.0, 1.05)),
            camera,
            1280,
            720,
        )
        .unwrap();
        assert!(near.all_corners_in_front && near.clipped_by_near);
        let far = describe_bounds(
            bounds,
            Mat4::from_translation(Vec3::new(0.0, 0.0, 101.0)),
            camera,
            1280,
            720,
        )
        .unwrap();
        assert!(far.clipped_by_far && !far.fully_inside_frustum);
    }

    #[test]
    fn refuses_impossible_far_clip_orthographic_and_invalid_directions() {
        let mut document = fixture();
        document.nodes[1].camera.as_mut().unwrap().far = Some(2.0);
        assert!(
            frame_subject(
                &document,
                "camera",
                "subject",
                &FramingParameters::default()
            )
            .unwrap_err()
            .contains("clip range")
        );
        document.nodes[1].camera.as_mut().unwrap().far = None;
        assert!(
            frame_subject(
                &document,
                "camera",
                "subject",
                &FramingParameters::default()
            )
            .is_ok()
        );
        let invalid = FramingParameters {
            up: [0.0, 0.0, 1.0],
            ..Default::default()
        };
        assert!(
            frame_subject(&document, "camera", "subject", &invalid)
                .unwrap_err()
                .contains("parallel")
        );
        document.nodes[1].camera.as_mut().unwrap().projection = ProjectionDocument::Orthographic;
        document.nodes[1].camera.as_mut().unwrap().far = Some(100.0);
        assert!(
            frame_subject(
                &document,
                "camera",
                "subject",
                &FramingParameters::default()
            )
            .unwrap_err()
            .contains("perspective")
        );
    }

    #[test]
    fn refuses_incomplete_external_geometry_and_hidden_subjects() {
        let mut document = fixture();
        document.assets.insert(
            "box".into(),
            AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
                uri: "model.glb".into(),
                node_index: 0,
            }),
        );
        assert!(
            frame_subject(
                &document,
                "camera",
                "subject",
                &FramingParameters::default()
            )
            .unwrap_err()
            .contains("verified loaded")
        );
        let mut document = fixture();
        document.nodes[0].visible = false;
        assert!(
            frame_subject(
                &document,
                "camera",
                "subject",
                &FramingParameters::default()
            )
            .unwrap_err()
            .contains("no visible")
        );
        document.nodes[0].visible = true;
        document.nodes[1].children.push("subject".into());
        document.roots.remove(0);
        assert!(
            frame_subject(
                &document,
                "camera",
                "subject",
                &FramingParameters::default()
            )
            .unwrap_err()
            .contains("independent")
        );
    }

    #[test]
    fn invisible_parent_does_not_hide_a_visible_child_in_myth() {
        let mut document = fixture();
        let mut parent = NodeDocument::new("group");
        parent.visible = false;
        parent.children.push("subject".into());
        document.nodes.push(parent);
        document.roots[0] = "group".into();
        let (_, report) =
            frame_subject(&document, "camera", "group", &FramingParameters::default()).unwrap();
        assert!(report.fully_inside_frustum);
        assert!(vector(report.world_bounds.min).abs_diff_eq(DVec3::splat(-1.0), 1e-5));
        assert!(vector(report.world_bounds.max).abs_diff_eq(DVec3::ONE, 1e-5));
    }

    #[test]
    fn sphere_envelope_uses_geometry_radius_and_affine_ellipsoid_extents() {
        let mut document = fixture();
        document.assets.insert(
            "box".into(),
            AssetDocument::Geometry(GeometryDocument::Sphere {
                radius: 1.0,
                width_segments: 12,
                height_segments: 8,
            }),
        );
        document.nodes[0].transform.rotation = Quat::from_rotation_y(0.7).to_array();
        let report = describe_subject(&document, "camera", "subject", 1280, 720).unwrap();
        assert!(vector(report.world_bounds.min).abs_diff_eq(DVec3::splat(-1.0), 1e-5));
        assert!(vector(report.world_bounds.max).abs_diff_eq(DVec3::ONE, 1e-5));
        document.nodes[0].transform.scale = [2.0, 1.0, 0.5];
        let report = describe_subject(&document, "camera", "subject", 1280, 720).unwrap();
        let expected_x = ((2.0_f64 * 0.7_f64.cos()).powi(2) + (0.5 * 0.7_f64.sin()).powi(2)).sqrt();
        assert!((f64::from(report.world_bounds.max[0]) - expected_x).abs() < 1e-5);
    }

    #[test]
    fn plane_bounds_match_xy_geometry_and_nonfinite_loaded_bounds_are_rejected() {
        let mut document = fixture();
        document.assets.insert(
            "box".into(),
            AssetDocument::Geometry(GeometryDocument::Plane { size: [4.0, 2.0] }),
        );
        let report = describe_subject(&document, "camera", "subject", 1280, 720).unwrap();
        assert!(vector(report.world_bounds.min).abs_diff_eq(DVec3::new(-2.0, -1.0, 0.0), 1e-10));
        assert!(vector(report.world_bounds.max).abs_diff_eq(DVec3::new(2.0, 1.0, 0.0), 1e-10));
        assert!(
            describe_bounds(
                WorldBounds {
                    min: [f32::NAN; 3],
                    max: [1.0; 3]
                },
                Mat4::IDENTITY,
                document.nodes[1].camera.as_ref().unwrap(),
                1280,
                720
            )
            .is_err()
        );
    }
}
