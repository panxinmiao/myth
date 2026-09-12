//! Shadow Algorithm Tests
//!
//! Tests for:
//! - CSM cascade split computation (Practical Split Scheme)
//! - Frustum corners extraction in world space
//! - Cascade VP matrix construction correctness
//! - Texel alignment for shimmer prevention
//! - Spot light VP matrix construction

use glam::{Mat4, Vec2, Vec3, Vec3A};

use myth::prelude::AntiAliasingMode;
use myth::renderer::graph::shadow_utils::*;
use myth::scene::camera::{Frustum, RenderCamera};
use myth::scene::light::SpotLight;

const EPSILON: f32 = 1e-4;

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < EPSILON
}

// ============================================================================
// compute_cascade_splits Tests
// ============================================================================

#[test]
fn cascade_splits_last_equals_far() {
    let splits = compute_cascade_splits(4, 0.1, 100.0, 0.5);
    assert!(
        approx(splits[3], 100.0),
        "Last split should equal far plane, got {}",
        splits[3]
    );
}

#[test]
fn cascade_splits_monotonically_increasing() {
    let splits = compute_cascade_splits(4, 0.1, 100.0, 0.5);
    for i in 1..4 {
        assert!(
            splits[i] > splits[i - 1],
            "Splits should be monotonically increasing: splits[{}]={} <= splits[{}]={}",
            i,
            splits[i],
            i - 1,
            splits[i - 1]
        );
    }
}

#[test]
fn cascade_splits_lambda_0_uniform() {
    let splits = compute_cascade_splits(4, 1.0, 100.0, 0.0);
    // lambda=0 → pure uniform distribution: 1 + (100-1) * (i/4)
    let expected = [25.75, 50.5, 75.25, 100.0];
    for i in 0..4 {
        assert!(
            approx(splits[i], expected[i]),
            "splits[{i}]: expected {}, got {}",
            expected[i],
            splits[i]
        );
    }
}

#[test]
fn cascade_splits_lambda_1_logarithmic() {
    let splits = compute_cascade_splits(4, 1.0, 100.0, 1.0);
    // lambda=1 → pure logarithmic: near * (far/near)^(i/n)
    // 1.0 * 100^(1/4) ≈ 3.162, 100^(2/4) = 10, 100^(3/4) ≈ 31.62, 100^(4/4) = 100
    assert!(
        (splits[0] - 3.162).abs() < 0.01,
        "Log split[0] ≈ 3.162, got {}",
        splits[0]
    );
    assert!(
        approx(splits[1], 10.0),
        "Log split[1] = 10, got {}",
        splits[1]
    );
    assert!(
        (splits[2] - 31.62).abs() < 0.1,
        "Log split[2] ≈ 31.62, got {}",
        splits[2]
    );
    assert!(
        approx(splits[3], 100.0),
        "Log split[3] = 100, got {}",
        splits[3]
    );
}

#[test]
fn cascade_splits_single_cascade() {
    let splits = compute_cascade_splits(1, 0.1, 50.0, 0.5);
    assert!(
        approx(splits[0], 50.0),
        "Single cascade should cover entire range, got {}",
        splits[0]
    );
}

#[test]
fn cascade_splits_clamped_to_max() {
    // cascade_count > MAX_CASCADES should be clamped
    let splits = compute_cascade_splits(10, 0.1, 100.0, 0.5);
    // Should only fill first MAX_CASCADES (4) entries
    assert!(
        approx(splits[3], 100.0),
        "Should clamp to 4 cascades, last = {}",
        splits[3]
    );
}

// ============================================================================
// compute_frustum_corners_world Tests
// ============================================================================

fn make_render_camera(
    pos: Vec3,
    look_dir: Vec3,
    fov_deg: f32,
    aspect: f32,
    near: f32,
) -> RenderCamera {
    let proj = Mat4::perspective_infinite_reverse_rh(fov_deg.to_radians(), aspect, near);
    let view = Mat4::look_at_rh(pos, pos + look_dir, Vec3::Y);
    RenderCamera {
        camera_id: 0,
        view_matrix: view,
        projection_matrix: proj,
        view_projection_matrix: proj * view,
        position: Vec3A::from(pos),
        frustum: Frustum::from_matrix(proj * view),
        camera_cut: 0,
        near,
        far: f32::INFINITY,
        unjittered_projection: proj,
        jitter: Vec2::ZERO,
        aa_mode: AntiAliasingMode::None,
        #[cfg(feature = "debug_view")]
        debug_view: myth::scene::camera::DebugViewSettings::default(),
    }
}

#[test]
fn frustum_corners_count() {
    let cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 1.0, 0.1);
    let corners = compute_frustum_corners_world(&cam, 1.0, 10.0);
    assert_eq!(corners.len(), 8);
}

#[test]
fn frustum_corners_near_far_distances() {
    let cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 1.0, 0.1);
    let near = 1.0;
    let far = 10.0;
    let corners = compute_frustum_corners_world(&cam, near, far);

    // Near face corners (indices 0-3) should be at Z ≈ -near
    for (i, corner) in corners.iter().enumerate().take(4) {
        assert!(
            (corner.z - (-near)).abs() < 0.1,
            "Near corner {i} z: expected ≈{}, got {}",
            -near,
            corner.z
        );
    }

    // Far face corners (indices 4-7) should be at Z ≈ -far
    for (i, corner) in corners.iter().enumerate().skip(4) {
        assert!(
            (corner.z - (-far)).abs() < 0.1,
            "Far corner {i} z: expected ≈{}, got {}",
            -far,
            corner.z
        );
    }
}

#[test]
fn frustum_corners_symmetry() {
    let cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 1.0, 0.1);
    let corners = compute_frustum_corners_world(&cam, 1.0, 10.0);

    // Near face: corners should be symmetric about Y axis
    // corner[0] = (-w, -h, -near), corner[1] = (w, -h, -near)
    assert!(
        approx(corners[0].x, -corners[1].x),
        "Near face should be X-symmetric"
    );
    // corner[2] = (w, h, -near), corner[3] = (-w, h, -near)
    assert!(
        approx(corners[2].x, -corners[3].x),
        "Near face should be X-symmetric"
    );
}

#[test]
fn orthographic_slices_keep_constant_extents_and_tight_shadow_coverage() {
    let mut cam = make_render_camera(
        Vec3::new(3.0, 4.0, 7.0),
        Vec3::new(-0.3, -0.4, -1.0),
        60.0,
        1.0,
        0.1,
    );
    // Shifted, reverse-Z orthographic bounds exercise both the projection
    // type and its nonzero XY translation, which a FOV formula loses.
    let projection = Mat4::orthographic_rh(-7.0, 3.0, -2.0, 6.0, 30.0, 0.1);
    cam.projection_matrix = projection;
    cam.unjittered_projection = projection;
    cam.view_projection_matrix = projection * cam.view_matrix;
    cam.far = 30.0;
    let corners = compute_frustum_corners_world(&cam, 1.0, 15.0);
    let expected_xy = [
        Vec2::new(-7.0, -2.0),
        Vec2::new(3.0, -2.0),
        Vec2::new(3.0, 6.0),
        Vec2::new(-7.0, 6.0),
    ];
    for (index, corner) in corners.iter().enumerate() {
        let view_corner = cam.view_matrix.transform_point3(*corner);
        assert!(
            view_corner
                .truncate()
                .abs_diff_eq(expected_xy[index % 4], EPSILON)
        );
        assert!((view_corner.z + if index < 4 { 1.0 } else { 15.0 }).abs() < EPSILON);
        let ndc = projection.project_point3(view_corner);
        assert!((ndc.x.abs() - 1.0).abs() < EPSILON);
        assert!((ndc.y.abs() - 1.0).abs() < EPSILON);
    }

    let vp = build_cascade_vp(Vec3::new(-0.3, -1.0, -0.5), &corners, 512, 20.0);
    let projection_radius = vp.row(0).truncate().length().recip();
    // The intended box has half-extents (5, 4, 7), irrespective of its
    // distance from the camera. A radius near 10 must cover it, not near 100.
    let intended_radius = Vec3::new(5.0, 4.0, 7.0).length();
    assert!((intended_radius..intended_radius * 1.03).contains(&projection_radius));
    for corner in corners {
        let ndc = vp.project_point3(corner);
        assert!(ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0);
        assert!((0.0..=1.0).contains(&ndc.z));
    }
}

#[test]
fn asymmetric_perspective_slices_reproject_to_viewport_corners() {
    let mut cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 1.5, 0.1);
    let mut projection = cam.unjittered_projection;
    projection.z_axis.x = 0.23;
    projection.z_axis.y = -0.17;
    projection.y_axis.x = 0.08;
    cam.projection_matrix = projection;
    cam.unjittered_projection = projection;
    let corners = compute_frustum_corners_world(&cam, 1.0, 15.0);
    let expected_ndc = [
        Vec2::new(-1.0, -1.0),
        Vec2::new(1.0, -1.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(-1.0, 1.0),
    ];
    for (index, corner) in corners.iter().enumerate() {
        let ndc = projection.project_point3(*corner);
        assert!(ndc.truncate().abs_diff_eq(expected_ndc[index % 4], EPSILON));
        assert!((corner.z + if index < 4 { 1.0 } else { 15.0 }).abs() < EPSILON);
    }

    // TAA modifies only the raster projection; the CSM must remain still.
    cam.projection_matrix.z_axis.x += 0.001;
    cam.projection_matrix.z_axis.y -= 0.002;
    assert_eq!(corners, compute_frustum_corners_world(&cam, 1.0, 15.0));
}

// ============================================================================
// build_cascade_vp Tests
// ============================================================================

#[test]
fn cascade_vp_is_valid_matrix() {
    let cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 1.0, 0.1);
    let corners = compute_frustum_corners_world(&cam, 1.0, 50.0);

    let vp = build_cascade_vp(Vec3::new(0.0, -1.0, 0.0), &corners, 2048, 100.0);

    // VP matrix should not have NaN or Inf
    for i in 0..4 {
        for j in 0..4 {
            let val = vp.col(i)[j];
            assert!(!val.is_nan(), "VP contains NaN at [{i}][{j}]");
            assert!(!val.is_infinite(), "VP contains Inf at [{i}][{j}]");
        }
    }
}

#[test]
fn cascade_vp_determinant_nonzero() {
    let cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 1.0, 0.1);
    let corners = compute_frustum_corners_world(&cam, 1.0, 50.0);
    let vp = build_cascade_vp(Vec3::new(0.0, -1.0, -0.5), &corners, 2048, 100.0);

    let det = vp.determinant();
    assert!(det.abs() > 1e-10, "VP should be invertible (det={det})");
}

#[test]
fn cascade_vp_frustum_center_inside() {
    let cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 1.0, 0.1);
    let corners = compute_frustum_corners_world(&cam, 1.0, 50.0);
    let vp = build_cascade_vp(Vec3::new(0.0, -1.0, 0.0), &corners, 2048, 100.0);

    // Compute frustum center
    let center: Vec3 = corners.iter().copied().sum::<Vec3>() / 8.0;

    // Transform center through VP
    let clip = vp * glam::Vec4::new(center.x, center.y, center.z, 1.0);
    let ndc = Vec3::new(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w);

    // Center should map to near NDC center (approximately within [-1,1] x [-1,1] x [0,1])
    assert!(
        ndc.x.abs() <= 1.5 && ndc.y.abs() <= 1.5,
        "Frustum center should project near NDC center, got {ndc:?}"
    );
}

#[test]
fn cascade_projection_keeps_small_frusta_tight() {
    let cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 16.0 / 9.0, 0.1);
    for far in [4.0, 8.0, 20.0] {
        let corners = compute_frustum_corners_world(&cam, 0.1, far);
        let center = corners.iter().copied().sum::<Vec3>() / 8.0;
        let required_radius = corners
            .iter()
            .map(|corner| corner.distance(center))
            .fold(0.0_f32, f32::max);
        for direction in [Vec3::NEG_Y, Vec3::new(-0.3, -1.0, -0.6), Vec3::NEG_Z] {
            let vp = build_cascade_vp(direction, &corners, 2048, 20.0);
            let projection_radius = vp.row(0).truncate().length().recip();
            assert!(projection_radius >= required_radius - EPSILON);
            assert!(
                projection_radius <= required_radius * 1.03,
                "cascade far={far}: radius {projection_radius} wastes resolution around {required_radius}"
            );
        }
    }
}

#[test]
fn cascade_snapping_preserves_frustum_corner_coverage() {
    // A long, thin slice approaches the sphere's X boundary and makes clipping
    // from center snapping observable even with a small map.
    let corners = [
        Vec3::new(-3.0, -0.1, -0.1),
        Vec3::new(3.0, -0.1, -0.1),
        Vec3::new(3.0, 0.1, -0.1),
        Vec3::new(-3.0, 0.1, -0.1),
        Vec3::new(-3.0, -0.1, 0.1),
        Vec3::new(3.0, -0.1, 0.1),
        Vec3::new(3.0, 0.1, 0.1),
        Vec3::new(-3.0, 0.1, 0.1),
    ];
    for resolution in [1, 2, 16, 32, 512, 2048] {
        let base_vp = build_cascade_vp(Vec3::NEG_Z, &corners, resolution, 20.0);
        let texel_size = 2.0 / (base_vp.row(0).truncate().length() * resolution as f32);
        for phase in [-1.49, -0.51, -0.49, 0.0, 0.49, 0.51, 1.49] {
            let offset = Vec3::new(phase * texel_size, -phase * texel_size, 2.0);
            let moved = corners.map(|corner| corner + offset);
            let vp = build_cascade_vp(Vec3::NEG_Z, &moved, resolution, 20.0);
            for corner in moved {
                let ndc = vp.project_point3(corner);
                assert!(
                    ndc.x.abs() <= 1.0 + EPSILON
                        && ndc.y.abs() <= 1.0 + EPSILON
                        && (0.0..=1.0).contains(&ndc.z),
                    "map={resolution}, phase={phase}: frustum corner clipped at {ndc:?}"
                );
            }
        }
    }
}

#[test]
fn cascade_translation_preserves_the_shadow_texel_grid() {
    let cam = make_render_camera(Vec3::ZERO, Vec3::NEG_Z, 60.0, 16.0 / 9.0, 0.1);
    let corners = compute_frustum_corners_world(&cam, 0.1, 8.0);
    let resolution = 1024;
    let base_vp = build_cascade_vp(Vec3::NEG_Z, &corners, resolution, 20.0);
    let texel_size = 2.0 / (base_vp.row(0).truncate().length() * resolution as f32);
    let world_point = Vec3::new(0.5, 0.2, -4.0);
    let base_uv = base_vp.project_point3(world_point).truncate();

    for texel_offset in [0.2, 1.2, 2.2, -1.2] {
        let moved = corners
            .map(|corner| corner + Vec3::new(texel_offset * texel_size, -0.3 * texel_size, 0.0));
        let moved_vp = build_cascade_vp(Vec3::NEG_Z, &moved, resolution, 20.0);
        let moved_uv = moved_vp.project_point3(world_point).truncate();
        let pixel_delta = (moved_uv - base_uv) * (resolution as f32 * 0.5);
        assert!(
            (pixel_delta.x + texel_offset.round()).abs() < 0.002 && pixel_delta.y.abs() < 0.002,
            "camera shift={texel_offset} texels moved the stationary receiver by {pixel_delta:?} pixels"
        );
        assert!(
            (moved_vp.row(0).truncate().length() - base_vp.row(0).truncate().length()).abs()
                < 1.0e-6,
            "rigid camera translation changed cascade scale"
        );
    }
}

// ============================================================================
// build_spot_vp Tests
// ============================================================================

#[test]
fn spot_vp_determinant_nonzero() {
    let spot = SpotLight {
        range: 20.0,
        inner_cone: 0.3,
        outer_cone: 0.5,
    };

    let vp = build_spot_vp(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0), &spot);
    let det = vp.determinant();
    assert!(
        det.abs() > 1e-10,
        "Spot VP should be invertible (det={det})"
    );
}

#[test]
fn spot_vp_near_point_maps_correctly() {
    let spot = SpotLight {
        range: 50.0,
        inner_cone: 0.3,
        outer_cone: 0.5,
    };

    let position = Vec3::new(0.0, 10.0, 0.0);
    let direction = Vec3::NEG_Y;
    let vp = build_spot_vp(position, direction, &spot);

    // A point slightly in front of the light (by 0.1 = near distance)
    // should map to NDC z near 0 (standard-Z near plane)
    let near_point = position + direction * 0.1;
    let clip = vp * glam::Vec4::new(near_point.x, near_point.y, near_point.z, 1.0);
    let ndc_z = clip.z / clip.w;
    assert!(
        ndc_z.is_finite() && ndc_z.abs() < 0.1,
        "Near point should map near NDC z=0, got ndc_z={ndc_z}"
    );
}
