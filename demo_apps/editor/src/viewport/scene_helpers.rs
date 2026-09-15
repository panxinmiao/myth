//! Editor-only, depth-tested camera and light references. Geometry and picking
//! share the same compact icons; influence volumes are deliberately not handles.

use std::ops::Range;

use glam::{Mat4, Vec2, Vec3, Vec4};
use myth::gizmos::{HelperBatch, HelperDepthMode, HelperPrimitive, HelperView};
use myth::prelude::{Camera, NodeHandle};
use myth::scene::{Light, LightKind, ProjectionType};
use myth::scene_io::{LoadedScene, NodeId};

const CAMERA_COLOR: Vec4 = Vec4::new(0.35, 0.72, 1.0, 0.95);
const LIGHT_COLOR: Vec4 = Vec4::new(1.0, 0.8, 0.28, 0.95);
const SELECTED_COLOR: Vec4 = Vec4::new(1.0, 0.48, 0.12, 1.0);

struct HandleGeometry {
    node: NodeId,
    handle: NodeHandle,
    primitives: Range<usize>,
}

/// A snapshot of one editor view. Rebuild after runtime transforms change.
pub struct SceneHelpers {
    pub batch: HelperBatch,
    handles: Vec<HandleGeometry>,
    pick_radius: f32,
}

#[derive(Debug, Clone)]
pub struct SceneHelperHit {
    pub node: NodeId,
    pub handle: NodeHandle,
    /// Closest point on the helper stroke, rather than the node origin.
    pub world_position: Vec3,
    /// Distance along `HelperView::ray(pixel)`, whose origin is the near plane.
    /// Compare with the same scene raycast before selecting an occluded helper.
    pub ray_distance: f32,
    pub distance_px: f32,
}

impl SceneHelpers {
    /// Finds the closest visible-screen stroke. This CPU projection does not
    /// read GPU depth: callers compare `ray_distance` with scene surface hits.
    /// Nearly coincident strokes prefer the nearer helper, then stable node ID.
    #[must_use]
    pub fn hit_test(&self, view: HelperView, pixel: Vec2) -> Option<SceneHelperHit> {
        if !pixel.is_finite() || pixel.cmplt(Vec2::ZERO).any() || pixel.cmpgt(view.viewport()).any()
        {
            return None;
        }
        let ray = view.ray(pixel)?;
        let mut best: Option<SceneHelperHit> = None;
        for handle in &self.handles {
            for primitive in &self.batch.primitives[handle.primitives.clone()] {
                let Some((world_position, distance_px)) = stroke_hit(view, pixel, primitive) else {
                    continue;
                };
                let ray_distance = (world_position - ray.origin).dot(ray.direction);
                if distance_px > self.pick_radius || !ray_distance.is_finite() || ray_distance < 0.0
                {
                    continue;
                }
                let replace = best.as_ref().is_none_or(|old| {
                    if (distance_px - old.distance_px).abs() > 0.5 {
                        distance_px < old.distance_px
                    } else if (ray_distance - old.ray_distance).abs() > 1e-5 {
                        ray_distance < old.ray_distance
                    } else {
                        handle.node < old.node
                    }
                });
                if replace {
                    best = Some(SceneHelperHit {
                        node: handle.node.clone(),
                        handle: handle.handle,
                        world_position,
                        ray_distance,
                        distance_px,
                    });
                }
            }
        }
        best
    }
}

/// Reads current loaded components and world matrices without changing authored
/// data or camera temporal state. Call `update_matrix_world` before this method.
/// Visibility is per node, matching scene extraction (a hidden parent does not
/// hide its visible child). The owner gates this entire feature in Edit mode.
#[must_use]
pub fn build_scene_helpers(
    loaded: &LoadedScene,
    view: HelperView,
    selected: Option<&str>,
    show_cameras: bool,
    show_lights: bool,
    pixels_per_point: f32,
) -> SceneHelpers {
    let ppp = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        1.0
    };
    let mut result = SceneHelpers {
        batch: HelperBatch {
            depth_mode: HelperDepthMode::Scene,
            ..HelperBatch::default()
        },
        handles: Vec::new(),
        pick_radius: 6.0 * ppp,
    };
    for (id, &handle) in &loaded.bindings.nodes {
        let Some(node) = loaded.scene.node(handle).filter(|node| node.visible) else {
            continue;
        };
        let camera = show_cameras
            .then(|| loaded.scene.cameras.get(handle))
            .flatten();
        let light = show_lights
            .then(|| loaded.scene.lights.get(handle))
            .flatten();
        if camera.is_none() && light.is_none() {
            continue;
        }
        let world = Mat4::from(node.transform.world_matrix);
        if !world.is_finite() {
            continue;
        }
        let origin = world.w_axis.truncate();
        // Icons stay a comfortable size as the editor navigates. A valid
        // off-screen origin needs no icon, but a selected frustum may cross view.
        let size = view
            .world_units_per_pixel(origin)
            .map(|unit| unit * 12.0 * ppp);
        let selected = selected == Some(id.as_str());
        let start = result.batch.primitives.len();
        if let Some(size) = size.filter(|size| size.is_finite() && *size > 0.0) {
            if camera.is_some() {
                camera_icon(&mut result.batch, world, size, selected, ppp);
            }
            if let Some(light) = light {
                light_icon(&mut result.batch, light, world, size, selected, ppp);
            }
        }
        let end = result.batch.primitives.len();
        if start < end {
            result.handles.push(HandleGeometry {
                node: id.clone(),
                handle,
                primitives: start..end,
            });
        }
        if selected {
            if let Some(camera) = camera {
                camera_volume(&mut result.batch, camera, world, ppp);
            }
            if let Some(light) = light {
                light_volume(&mut result.batch, light, world, size.unwrap_or(0.1), ppp);
            }
        }
    }
    result
}

fn camera_icon(batch: &mut HelperBatch, world: Mat4, size: f32, selected: bool, ppp: f32) {
    let color = if selected {
        SELECTED_COLOR
    } else {
        CAMERA_COLOR
    };
    let Some(basis) = icon_transform(world, size) else {
        return;
    };
    batch.wire_box(
        Vec3::new(-0.7, -0.45, 0.0),
        Vec3::new(0.7, 0.45, 0.8),
        basis,
        color,
        1.5 * ppp,
    );
    let rear = rectangle(basis, 0.4, 0.3, 0.0);
    let front = rectangle(basis, 0.8, 0.55, -0.7);
    ring(batch, front, color, 1.5 * ppp, false);
    for i in 0..4 {
        batch.line(rear[i], front[i], color, 1.5 * ppp);
    }
    // Raised roof notch indicates camera up, even in a front view.
    for (a, b) in [
        (Vec3::new(-0.3, 0.45, 0.4), Vec3::new(0.0, 0.8, 0.4)),
        (Vec3::new(0.0, 0.8, 0.4), Vec3::new(0.3, 0.45, 0.4)),
    ] {
        batch.line(
            basis.transform_point3(a),
            basis.transform_point3(b),
            color,
            1.5 * ppp,
        );
    }
    batch.point(world.w_axis.truncate(), color, 2.0 * ppp);
}

fn light_icon(
    batch: &mut HelperBatch,
    light: &Light,
    world: Mat4,
    size: f32,
    selected: bool,
    ppp: f32,
) {
    let color = if selected {
        SELECTED_COLOR
    } else {
        LIGHT_COLOR
    };
    let origin = world.w_axis.truncate();
    let direction = world.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
    batch.point(origin, color, 2.5 * ppp);
    match &light.kind {
        LightKind::Point(_) => {
            for normal in [Vec3::X, Vec3::Y, Vec3::Z] {
                batch.circle(origin, normal, size * 0.6, color, 1.3 * ppp, 16);
                for sign in [-1.0, 1.0] {
                    batch.line(
                        origin + normal * size * 0.8 * sign,
                        origin + normal * size * 1.15 * sign,
                        color,
                        1.3 * ppp,
                    );
                }
            }
        }
        LightKind::Directional(_) => {
            batch.circle(origin, direction, size * 0.7, color, 1.5 * ppp, 16);
            arrow(batch, origin, direction, size * 2.3, color, 1.5 * ppp);
        }
        LightKind::Spot(spot) => {
            let angle = valid_cone(spot.outer_cone).unwrap_or(std::f32::consts::FRAC_PI_6);
            cone(
                batch,
                origin,
                direction,
                size * 1.8,
                angle,
                color,
                1.5 * ppp,
            );
        }
        LightKind::RectArea(_) => {
            if let Some(basis) = icon_transform(world, size) {
                ring(
                    batch,
                    rectangle(basis, 1.0, 0.65, 0.0),
                    color,
                    1.5 * ppp,
                    false,
                );
            }
            let normal = area_direction(world).unwrap_or(direction);
            arrow(batch, origin, normal, size * 1.8, color, 1.5 * ppp);
        }
    }
}

fn icon_transform(world: Mat4, size: f32) -> Option<Mat4> {
    Some(Mat4::from_cols(
        (world.x_axis.truncate().try_normalize()? * size).extend(0.0),
        (world.y_axis.truncate().try_normalize()? * size).extend(0.0),
        (world.z_axis.truncate().try_normalize()? * size).extend(0.0),
        world.w_axis,
    ))
}

fn camera_volume(batch: &mut HelperBatch, camera: &Camera, world: Mat4, ppp: f32) {
    // This is an explicitly finite section of the view volume, not a replacement
    // far clip. A dashed end indicates truncation; finite closer far planes win.
    let reach = (camera.near() + 4.0)
        .max(camera.near() * 2.0)
        .min(camera.far());
    let Some(corners) = camera_frustum_corners(camera, world, reach) else {
        return;
    };
    let near = [corners[0], corners[1], corners[2], corners[3]];
    let end = [corners[4], corners[5], corners[6], corners[7]];
    ring(batch, near, SELECTED_COLOR, ppp, false);
    ring(batch, end, SELECTED_COLOR, ppp, reach < camera.far());
    for i in 0..4 {
        batch.line(near[i], end[i], SELECTED_COLOR, ppp);
    }
}

fn camera_frustum_corners(camera: &Camera, world: Mat4, reach: f32) -> Option<[Vec3; 8]> {
    if !world.is_finite()
        || !reach.is_finite()
        || reach <= camera.near()
        || !camera.near().is_finite()
        || !camera.aspect().is_finite()
        || camera.aspect() <= 0.0
    {
        return None;
    }
    let plane = |depth: f32| {
        let height = match camera.projection_type() {
            ProjectionType::Perspective => (camera.fov() * 0.5).tan() * depth,
            // Camera::update_projection_matrix treats ortho_size as HALF height.
            ProjectionType::Orthographic => camera.ortho_size(),
        };
        rectangle(world, height * camera.aspect(), height, -depth)
    };
    let near = plane(camera.near());
    let far = plane(reach);
    let corners = [
        near[0], near[1], near[2], near[3], far[0], far[1], far[2], far[3],
    ];
    corners
        .iter()
        .all(|point| point.is_finite())
        .then_some(corners)
}

fn light_volume(batch: &mut HelperBatch, light: &Light, world: Mat4, size: f32, ppp: f32) {
    let origin = world.w_axis.truncate();
    let direction = world.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
    match &light.kind {
        LightKind::Directional(_) => arrow(
            batch,
            origin,
            direction,
            (size * 5.0).max(1.0),
            SELECTED_COLOR,
            ppp,
        ),
        LightKind::Point(point) => {
            for normal in [Vec3::X, Vec3::Y, Vec3::Z] {
                batch.circle(origin, normal, point.range, SELECTED_COLOR, ppp, 48);
            }
        }
        LightKind::Spot(spot) => {
            // Light attenuation uses radial world distance: cone boundary ends
            // on the range sphere, not on an axial plane beyond that sphere.
            if let Some(angle) = valid_cone(spot.outer_cone) {
                cone(
                    batch,
                    origin,
                    direction,
                    spot.range,
                    angle,
                    SELECTED_COLOR,
                    ppp,
                );
            }
            if let Some(angle) = valid_cone(spot.inner_cone) {
                cone(
                    batch,
                    origin,
                    direction,
                    spot.range,
                    angle,
                    Vec4::new(1.0, 0.75, 0.4, 0.6),
                    ppp,
                );
            }
        }
        LightKind::RectArea(area) => {
            if area.is_valid() {
                ring(
                    batch,
                    rectangle(world, area.width * 0.5, area.height * 0.5, 0.0),
                    SELECTED_COLOR,
                    ppp,
                    false,
                );
                if let Some(normal) = area_direction(world) {
                    arrow(
                        batch,
                        origin,
                        normal,
                        (size * 4.0).max(0.5).min(area.range),
                        SELECTED_COLOR,
                        ppp,
                    );
                }
            }
        }
    }
}

fn area_direction(world: Mat4) -> Option<Vec3> {
    // Rectangular emitter normal follows transformed XY winding. A mirrored X
    // axis flips the emitting side; a mirrored Z axis does not.
    (-world.x_axis.truncate().cross(world.y_axis.truncate())).try_normalize()
}

fn valid_cone(angle: f32) -> Option<f32> {
    (angle.is_finite() && (0.0..=std::f32::consts::FRAC_PI_2).contains(&angle)).then_some(angle)
}

fn cone(
    batch: &mut HelperBatch,
    origin: Vec3,
    direction: Vec3,
    range: f32,
    angle: f32,
    color: Vec4,
    width: f32,
) {
    if !range.is_finite() || range <= 0.0 {
        return;
    }
    let Some(direction) = direction.try_normalize() else {
        return;
    };
    let center = origin + direction * range * angle.cos();
    let radius = range * angle.sin();
    batch.circle(center, direction, radius, color, width, 32);
    let (a, b) = orthogonal_axes(direction);
    for offset in [a, b, -a, -b] {
        batch.line(origin, center + offset * radius, color, width);
    }
}

fn arrow(
    batch: &mut HelperBatch,
    origin: Vec3,
    direction: Vec3,
    length: f32,
    color: Vec4,
    width: f32,
) {
    let Some(direction) = direction.try_normalize() else {
        return;
    };
    if !length.is_finite() || length <= 0.0 {
        return;
    }
    let end = origin + direction * length;
    let (a, b) = orthogonal_axes(direction);
    batch.line(origin, end, color, width);
    for offset in [a, b, -a, -b] {
        batch.line(
            end,
            end - direction * length * 0.22 + offset * length * 0.12,
            color,
            width,
        );
    }
}

fn orthogonal_axes(normal: Vec3) -> (Vec3, Vec3) {
    let seed = if normal.x.abs() < 0.8 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let a = normal.cross(seed).normalize();
    (a, normal.cross(a))
}

fn rectangle(world: Mat4, half_width: f32, half_height: f32, z: f32) -> [Vec3; 4] {
    [
        Vec3::new(-half_width, -half_height, z),
        Vec3::new(half_width, -half_height, z),
        Vec3::new(half_width, half_height, z),
        Vec3::new(-half_width, half_height, z),
    ]
    .map(|point| world.transform_point3(point))
}

fn ring(batch: &mut HelperBatch, points: [Vec3; 4], color: Vec4, width: f32, dashed: bool) {
    for i in 0..4 {
        let start = points[i];
        let end = points[(i + 1) % 4];
        if dashed {
            for segment in (0..8).step_by(2) {
                batch.line(
                    start.lerp(end, segment as f32 / 8.0),
                    start.lerp(end, (segment + 1) as f32 / 8.0),
                    color,
                    width,
                );
            }
        } else {
            batch.line(start, end, color, width);
        }
    }
}

fn stroke_hit(view: HelperView, pixel: Vec2, primitive: &HelperPrimitive) -> Option<(Vec3, f32)> {
    match *primitive {
        HelperPrimitive::Line {
            start, end, width, ..
        } => {
            if !width.is_finite() || width <= 0.0 {
                return None;
            }
            let (a, b) = view.clip_segment_padded(start, end, width.min(256.0) * 0.5)?;
            let segment = b.truncate() - a.truncate();
            let length = segment.length_squared();
            let t = if length > 1e-8 {
                ((pixel - a.truncate()).dot(segment) / length).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let hit = a.lerp(b, t);
            Some((
                view.unproject(hit.truncate(), hit.z)?,
                hit.truncate().distance(pixel),
            ))
        }
        HelperPrimitive::Point {
            position, radius, ..
        } => {
            if !radius.is_finite() || radius <= 0.0 {
                return None;
            }
            let point = view.project(position)?;
            // HelperBatch points rasterize as screen-aligned squares. Derive
            // distance/depth from that same square, including its visible corners.
            let radius = Vec2::splat(radius.min(256.0));
            let nearest = pixel.clamp(point.truncate() - radius, point.truncate() + radius);
            Some((view.unproject(nearest, point.z)?, nearest.distance(pixel)))
        }
        HelperPrimitive::Quad { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Affine3A, Quat};
    use myth::scene_io::{CameraDocument, LightDocument, NodeDocument, SceneDocument};

    fn view() -> HelperView {
        HelperView::new(
            Mat4::perspective_infinite_reverse_rh(60_f32.to_radians(), 4.0 / 3.0, 0.1),
            Vec2::new(800.0, 600.0),
        )
        .unwrap()
    }

    #[test]
    fn perspective_and_orthographic_corners_match_runtime_projection() {
        let world = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 1.0, 0.8),
            Quat::from_rotation_y(0.4),
            Vec3::new(2.0, 3.0, -4.0),
        );
        for camera in [
            Camera::new_perspective(73.0, 1.7, 0.2),
            Camera::new_orthographic(2.5, 1.7, -0.2, 80.0),
        ] {
            let corners = camera_frustum_corners(&camera, world, 4.0).unwrap();
            let projection = camera
                .unjittered_view_projection_for_world(&Affine3A::from_mat4(world))
                .unwrap();
            for (index, corner) in corners.into_iter().enumerate() {
                let clip = projection * corner.extend(1.0);
                let expected = [
                    Vec2::new(-1.0, -1.0),
                    Vec2::new(1.0, -1.0),
                    Vec2::ONE,
                    Vec2::new(-1.0, 1.0),
                ][index % 4];
                assert!(
                    (clip.truncate() / clip.w)
                        .truncate()
                        .abs_diff_eq(expected, 1e-4)
                );
            }
        }
        let camera = Camera::new_orthographic(2.5, 2.0, 0.1, 40.0);
        let corners = camera_frustum_corners(&camera, Mat4::IDENTITY, 4.0).unwrap();
        assert!(corners[0].abs_diff_eq(Vec3::new(-5.0, -2.5, -0.1), 1e-5));
        assert!(corners[4].abs_diff_eq(Vec3::new(-5.0, -2.5, -4.0), 1e-5));
    }

    #[test]
    fn light_directions_and_cone_cutoff_follow_renderer_conventions() {
        let world = Mat4::from_scale_rotation_translation(
            Vec3::new(-2.0, 3.0, -4.0),
            Quat::from_rotation_y(0.7),
            Vec3::new(2.0, 0.0, -4.0),
        );
        let direction = world.transform_vector3(Vec3::NEG_Z).normalize();
        let origin = world.w_axis.truncate();
        let mut batch = HelperBatch::default();
        cone(&mut batch, origin, direction, 5.0, 0.4, LIGHT_COLOR, 1.0);
        for primitive in batch.primitives.iter().rev().take(4) {
            let HelperPrimitive::Line { start, end, .. } = primitive else {
                panic!("cone edge")
            };
            assert!(start.abs_diff_eq(origin, 1e-5));
            assert!(((end - origin).length() - 5.0).abs() < 1e-5);
            assert!(((end - origin).normalize().dot(direction) - 0.4_f32.cos()).abs() < 1e-5);
        }
        assert!(
            area_direction(Mat4::from_scale(Vec3::new(-2.0, 3.0, 1.0)))
                .unwrap()
                .abs_diff_eq(Vec3::Z, 1e-6)
        );
        assert!(
            area_direction(Mat4::from_scale(Vec3::new(2.0, 3.0, -1.0)))
                .unwrap()
                .abs_diff_eq(Vec3::NEG_Z, 1e-6)
        );
    }

    async fn loaded() -> LoadedScene {
        let mut document = SceneDocument::new();
        let mut parent = NodeDocument::new("hidden-parent");
        parent.visible = false;
        parent.transform.translation = [0.0, 0.0, -5.0];
        parent.children = vec!["camera".into(), "point".into()];
        let mut camera = NodeDocument::new("camera");
        camera.camera =
            Some(CameraDocument::from_runtime(&Camera::new_perspective(60.0, 1.5, 0.1)).unwrap());
        let mut point = NodeDocument::new("point");
        point.transform.translation = [2.0, 0.0, 0.0];
        point.light =
            Some(LightDocument::from_runtime(&Light::new_point(Vec3::ONE, 1.0, 3.0)).unwrap());
        document.nodes = vec![parent, camera, point];
        document.roots = vec!["hidden-parent".into()];
        crate::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn handles_follow_runtime_world_pose_visibility_and_category_switches() {
        let mut loaded = loaded().await;
        loaded.scene.update_matrix_world();
        let helpers = build_scene_helpers(&loaded, view(), Some("camera"), true, true, 1.0);
        assert_eq!(helpers.batch.depth_mode, HelperDepthMode::Scene);
        assert_eq!(
            helpers.handles.len(),
            2,
            "hidden parent does not hide child components"
        );
        let camera = loaded.node("camera").unwrap();
        let hit = helpers.hit_test(view(), Vec2::new(400.0, 300.0)).unwrap();
        assert_eq!(hit.handle, camera);
        assert_eq!(hit.node, "camera");
        assert!(hit.ray_distance > 4.0 && hit.ray_distance < 6.0);
        loaded
            .scene
            .edit_node_transform(camera, |transform| transform.position.x = -2.0);
        loaded.scene.update_matrix_world();
        let helpers = build_scene_helpers(&loaded, view(), None, true, false, 1.0);
        assert_eq!(helpers.handles.len(), 1);
        assert!(helpers.hit_test(view(), Vec2::new(400.0, 300.0)).is_none());
        let projected = view()
            .project(Vec3::new(-2.0, 0.0, -5.0))
            .unwrap()
            .truncate();
        assert_eq!(helpers.hit_test(view(), projected).unwrap().node, "camera");
        loaded.scene.edit_node(camera).set_visible(false);
        assert!(
            build_scene_helpers(&loaded, view(), None, true, false, 1.0)
                .handles
                .is_empty()
        );
        assert!(
            build_scene_helpers(&loaded, view(), None, false, false, 1.0)
                .batch
                .primitives
                .is_empty()
        );
    }

    #[tokio::test]
    async fn picking_prefers_near_coincident_handles_and_excludes_volume_lines() {
        let mut loaded = loaded().await;
        let point = loaded.node("point").unwrap();
        loaded.scene.edit_node_transform(point, |transform| {
            transform.position = Vec3::new(0.0, 0.0, 2.0);
        });
        loaded.scene.update_matrix_world();
        let helpers = build_scene_helpers(&loaded, view(), Some("camera"), true, true, 1.0);
        assert_eq!(
            helpers
                .hit_test(view(), Vec2::new(400.0, 300.0))
                .unwrap()
                .node,
            "point"
        );
        assert!(
            helpers
                .handles
                .iter()
                .all(|handle| handle.primitives.end <= helpers.batch.primitives.len())
        );
        let camera_handle = helpers
            .handles
            .iter()
            .find(|handle| handle.node == "camera")
            .unwrap();
        assert!(camera_handle.primitives.end < helpers.batch.primitives.len());
        let camera = loaded
            .scene
            .cameras
            .get(loaded.node("camera").unwrap())
            .unwrap();
        let corners = camera_frustum_corners(
            camera,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
            4.0,
        )
        .unwrap();
        let corner = view().project(corners[4]).unwrap().truncate();
        assert!(
            helpers.hit_test(view(), corner).is_none(),
            "frustum outline is not a handle"
        );
        assert!(
            helpers
                .hit_test(view(), Vec2::new(f32::NAN, 10.0))
                .is_none()
        );
    }

    #[test]
    fn stroke_projection_clips_near_plane_and_recovers_correct_world_depth() {
        let primitive = HelperPrimitive::Line {
            start: Vec3::new(-0.001, 0.0, 0.2),
            end: Vec3::new(0.02, 0.0, -3.0),
            color: CAMERA_COLOR,
            width: 1.0,
        };
        let (world, distance) = stroke_hit(view(), Vec2::new(404.0, 300.0), &primitive).unwrap();
        assert!(distance < 1.0);
        assert!(world.z <= -0.09999 && world.z >= -3.00001);
        let behind = HelperPrimitive::Point {
            position: Vec3::Z,
            color: CAMERA_COLOR,
            radius: 3.0,
        };
        assert!(stroke_hit(view(), Vec2::new(400.0, 300.0), &behind).is_none());
    }

    #[test]
    fn point_hit_matches_rendered_square_corners_and_reverse_z_depth() {
        let primitive = HelperPrimitive::Point {
            position: Vec3::new(0.0, 0.0, -5.0),
            color: CAMERA_COLOR,
            radius: 4.0,
        };
        let pixel = Vec2::new(404.0, 304.0);
        let (world, distance) = stroke_hit(view(), pixel, &primitive).unwrap();
        assert!(
            distance < 1e-6,
            "rendered square corner is inside the handle"
        );
        assert!(
            view()
                .project(world)
                .unwrap()
                .truncate()
                .abs_diff_eq(pixel, 1e-4)
        );
        assert!((world.z + 5.0).abs() < 1e-4);
    }
}
