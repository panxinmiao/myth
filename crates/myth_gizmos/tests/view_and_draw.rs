//! Public-API tests: no renderer, window, scene, or Gaussian dependency.
// Vertex ABI and copied/clamped colors are exact contracts, not approximations.
#![allow(clippy::float_cmp)]
use glam::{Mat4, Vec2, Vec3, Vec4};
use myth_gizmos::*;

fn perspective(viewport: Vec2) -> HelperView {
    HelperView::new(
        Mat4::perspective_infinite_reverse_rh(
            std::f32::consts::FRAC_PI_2,
            viewport.x / viewport.y,
            0.1,
        ),
        viewport,
    )
    .unwrap()
}

fn orthographic() -> HelperView {
    HelperView::new(
        Mat4::orthographic_rh(-4.0, 4.0, -3.0, 3.0, 100.0, 0.1),
        Vec2::new(800.0, 600.0),
    )
    .unwrap()
}

fn close(actual: Vec3, expected: Vec3) {
    assert!(
        actual.distance(expected) < 2e-4,
        "{actual:?} != {expected:?}"
    );
}

fn pixel(view: HelperView, vertex: &HelperVertex) -> Vec3 {
    let p = Vec4::from_array(vertex.position);
    assert!(p.is_finite());
    assert_eq!(p.w, 1.0);
    Vec3::new(
        (p.x + 1.0) * view.viewport().x * 0.5,
        (1.0 - p.y) * view.viewport().y * 0.5,
        p.z,
    )
}

#[test]
fn reverse_z_perspective_has_near_one_and_infinite_far_zero() {
    let view = perspective(Vec2::new(800.0, 600.0));
    close(
        view.project(Vec3::new(0.0, 0.0, -0.1)).unwrap(),
        Vec3::new(400.0, 300.0, 1.0),
    );
    close(
        view.project(Vec3::new(1.0, 1.0, -2.0)).unwrap(),
        Vec3::new(550.0, 150.0, 0.05),
    );
    assert!(view.project(Vec3::NEG_Z * 1e6).unwrap().z < 1e-6);
    assert!(view.unproject(Vec2::new(400.0, 300.0), 0.0).is_none());
    let ray = view.ray(Vec2::new(400.0, 300.0)).unwrap();
    close(ray.origin, Vec3::NEG_Z * 0.1);
    close(ray.direction, Vec3::NEG_Z);
}

#[test]
fn reverse_z_orthographic_depth_and_parallel_rays() {
    let view = orthographic();
    close(
        view.project(Vec3::NEG_Z * 0.1).unwrap(),
        Vec3::new(400.0, 300.0, 1.0),
    );
    close(
        view.project(Vec3::NEG_Z * 100.0).unwrap(),
        Vec3::new(400.0, 300.0, 0.0),
    );
    let a = view.ray(Vec2::new(100.0, 200.0)).unwrap();
    let b = view.ray(Vec2::new(700.0, 400.0)).unwrap();
    close(a.direction, Vec3::NEG_Z);
    close(a.direction, b.direction);
    close(b.origin - a.origin, Vec3::new(6.0, -2.0, 0.0));
}

#[test]
fn projection_round_trips_and_pixel_scale_tracks_depth() {
    let perspective = perspective(Vec2::new(800.0, 600.0));
    let ortho = orthographic();
    for view in [perspective, ortho] {
        for point in [Vec3::new(0.2, -0.4, -2.0), Vec3::new(-1.0, 1.0, -12.0)] {
            let screen = view.project(point).unwrap();
            close(view.unproject(screen.truncate(), screen.z).unwrap(), point);
        }
    }
    let ratio = |v: HelperView| {
        v.world_units_per_pixel(Vec3::NEG_Z * 8.0).unwrap()
            / v.world_units_per_pixel(Vec3::NEG_Z * 2.0).unwrap()
    };
    assert!((ratio(perspective) - 4.0).abs() < 1e-4);
    assert!((ratio(ortho) - 1.0).abs() < 1e-4);
}

#[test]
fn invalid_matrices_viewports_and_nonfinite_coordinates_fail_closed() {
    for matrix in [
        Mat4::ZERO,
        Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0)),
        Mat4::from_cols_array(&[f32::NAN; 16]),
        Mat4::from_cols_array(&[f32::INFINITY; 16]),
    ] {
        assert!(HelperView::new(matrix, Vec2::splat(100.0)).is_none());
    }
    for viewport in [
        Vec2::ZERO,
        Vec2::new(-1.0, 1.0),
        Vec2::new(1.0, f32::NAN),
        Vec2::splat(f32::INFINITY),
    ] {
        assert!(HelperView::new(Mat4::IDENTITY, viewport).is_none());
    }
    let view = perspective(Vec2::splat(600.0));
    for point in [
        Vec3::splat(f32::NAN),
        Vec3::splat(f32::INFINITY),
        Vec3::Z,
        Vec3::NEG_Z * 0.05,
    ] {
        assert!(view.project(point).is_none());
        assert!(view.world_units_per_pixel(point).is_none());
    }
    assert!(view.ray(Vec2::splat(f32::NAN)).is_none());
    assert!(view.unproject(Vec2::ZERO, f32::NAN).is_none());
    assert!(
        view.clip_segment(Vec3::splat(f32::NAN), Vec3::NEG_Z)
            .is_none()
    );
}

#[test]
fn near_plane_crossing_with_one_endpoint_behind_camera_still_draws() {
    for view in [perspective(Vec2::new(800.0, 600.0)), orthographic()] {
        let behind = Vec3::new(-0.04, 0.0, 0.2);
        let visible = Vec3::new(0.1, 0.0, -1.0);
        assert!(view.project(behind).is_none());
        let (a, b) = view.clip_segment(behind, visible).unwrap();
        assert!((a.z - 1.0).abs() < 1e-5);
        close(b, view.project(visible).unwrap());
        let (reverse_b, reverse_a) = view.clip_segment(visible, behind).unwrap();
        close(a, reverse_a);
        close(b, reverse_b);
        let mut batch = HelperBatch::default();
        batch.line(behind, visible, Vec4::ONE, 3.0);
        let vertices = tessellate_helpers(&view, &[batch]);
        assert_eq!(vertices.len(), 6);
        for v in &vertices {
            let p = pixel(view, v);
            assert!((0.0..=1.0).contains(&p.z));
        }
    }
}

#[test]
fn segments_clip_all_six_planes_and_reject_wholly_invisible_geometry() {
    let view = orthographic();
    for (a, b, expected_a, expected_b) in [
        (
            Vec3::new(-8.0, 0.0, -1.0),
            Vec3::new(8.0, 0.0, -1.0),
            Vec2::new(0.0, 300.0),
            Vec2::new(800.0, 300.0),
        ),
        (
            Vec3::new(0.0, 6.0, -1.0),
            Vec3::new(0.0, -6.0, -1.0),
            Vec2::new(400.0, 0.0),
            Vec2::new(400.0, 600.0),
        ),
    ] {
        let (a, b) = view.clip_segment(a, b).unwrap();
        assert!(a.truncate().distance(expected_a) < 1e-3);
        assert!(b.truncate().distance(expected_b) < 1e-3);
    }
    let (near, far) = view.clip_segment(Vec3::Z, Vec3::NEG_Z * 200.0).unwrap();
    assert!((near.z - 1.0).abs() < 1e-5);
    assert!(far.z.abs() < 1e-5);
    for (a, b) in [
        (Vec3::Z, Vec3::Z * 2.0),
        (Vec3::NEG_Z * 101.0, Vec3::NEG_Z * 110.0),
        (Vec3::new(5.0, 0.0, -1.0), Vec3::new(6.0, 1.0, -1.0)),
    ] {
        assert!(view.clip_segment(a, b).is_none());
    }
}

#[test]
fn ray_plane_intersection_rejects_parallel_behind_and_nonfinite_planes() {
    let ray = HelperRay {
        origin: Vec3::Z,
        direction: Vec3::NEG_Z,
    };
    close(
        ray.intersect_plane(Vec3::ZERO, Vec3::Z).unwrap(),
        Vec3::ZERO,
    );
    for (point, normal) in [
        (Vec3::ZERO, Vec3::X),
        (Vec3::Z * 2.0, Vec3::Z),
        (Vec3::splat(f32::NAN), Vec3::Z),
        (Vec3::ZERO, Vec3::splat(f32::INFINITY)),
    ] {
        assert!(ray.intersect_plane(point, normal).is_none());
    }
}

#[test]
fn tessellation_width_and_point_diameter_are_physical_pixels_at_every_depth() {
    for dpr in [1.0, 1.5, 2.0, 3.0] {
        let view = perspective(Vec2::new(800.0, 600.0) * dpr);
        for depth in [1.0, 5.0, 50.0] {
            let mut batch = HelperBatch::default();
            batch.line(
                Vec3::new(-0.2, 0.0, -depth),
                Vec3::new(0.2, 0.0, -depth),
                Vec4::ONE,
                4.0,
            );
            batch.point(Vec3::NEG_Z * depth, Vec4::ONE, 6.0);
            let v = tessellate_helpers(&view, &[batch]);
            assert_eq!(v.len(), 12);
            assert!((pixel(view, &v[0]).distance(pixel(view, &v[1])) - 4.0).abs() < 1e-3);
            assert!((pixel(view, &v[6]).distance(pixel(view, &v[7])) - 12.0).abs() < 1e-3);
        }
    }
}

#[test]
fn width_radius_and_color_are_bounded_before_emitting_vertices() {
    let view = orthographic();
    let mut batch = HelperBatch::default();
    batch.line(
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec4::new(-1.0, 2.0, 0.5, 2.0),
        f32::MAX,
    );
    batch.point(Vec3::NEG_Z, Vec4::ONE, f32::MAX);
    let vertices = tessellate_helpers(&view, &[batch]);
    assert_eq!(vertices.len(), 12);
    assert_eq!(vertices[0].color, [0.0, 1.0, 0.5, 1.0]);
    assert!((pixel(view, &vertices[0]).distance(pixel(view, &vertices[1])) - 256.0).abs() < 1e-3);
    assert!((pixel(view, &vertices[6]).distance(pixel(view, &vertices[7])) - 512.0).abs() < 1e-3);
}

#[test]
fn malformed_primitives_do_not_poison_valid_neighbors() {
    let view = orthographic();
    let mut batch = HelperBatch::default();
    for size in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        batch.line(Vec3::NEG_Z, Vec3::new(1.0, 0.0, -1.0), Vec4::ONE, size);
        batch.point(Vec3::NEG_Z, Vec4::ONE, size);
    }
    for color in [
        Vec4::splat(f32::NAN),
        Vec4::splat(f32::INFINITY),
        Vec4::ZERO,
        Vec4::new(1.0, 1.0, 1.0, -1.0),
    ] {
        batch.point(Vec3::NEG_Z, color, 4.0);
    }
    batch.line(Vec3::NEG_Z, Vec3::NEG_Z, Vec4::ONE, 2.0);
    batch.point(Vec3::new(100.0, 0.0, -1.0), Vec4::ONE, 2.0);
    batch.point(Vec3::splat(f32::NAN), Vec4::ONE, 2.0);
    batch.point(Vec3::NEG_Z, Vec4::ONE, 2.0);
    assert_eq!(tessellate_helpers(&view, &[batch]).len(), 6);
}

#[test]
fn empty_and_disabled_batches_clear_reused_output_without_losing_capacity() {
    let view = orthographic();
    let mut batch = HelperBatch::default();
    batch.point(Vec3::NEG_Z, Vec4::ONE, 2.0);
    let mut output = tessellate_helpers(&view, &[batch.clone()]);
    let capacity = output.capacity();
    batch.enabled = false;
    tessellate_helpers_into(&view, &[batch], &mut output);
    assert!(output.is_empty());
    assert_eq!(output.capacity(), capacity);
    tessellate_helpers_into(&view, &[], &mut output);
    assert!(output.is_empty());
    assert!(tessellate_helpers(&view, &[HelperBatch::default()]).is_empty());
}

#[test]
fn builders_and_cross_batch_tessellation_obey_the_global_primitive_budget() {
    let view = orthographic();
    let point = HelperPrimitive::Point {
        position: Vec3::NEG_Z,
        color: Vec4::ONE,
        radius: 1.0,
    };
    let mut full = HelperBatch {
        enabled: true,
        depth_mode: HelperDepthMode::Overlay,
        primitives: vec![point; MAX_HELPER_PRIMITIVES],
        meshes: Vec::new(),
    };
    full.point(Vec3::NEG_Z, Vec4::ONE, 1.0)
        .line(Vec3::NEG_Z, Vec3::X, Vec4::ONE, 1.0)
        .quad([Vec3::ZERO; 4], Vec4::ONE);
    assert_eq!(full.primitives.len(), MAX_HELPER_PRIMITIVES);
    let disabled = HelperBatch {
        enabled: false,
        depth_mode: HelperDepthMode::Overlay,
        primitives: vec![point; MAX_HELPER_PRIMITIVES],
        meshes: Vec::new(),
    };
    // Public primitive storage must not bypass the global draw ceiling.
    let overflow = HelperBatch {
        enabled: true,
        depth_mode: HelperDepthMode::Overlay,
        primitives: vec![point; 17],
        meshes: Vec::new(),
    };
    let vertices = tessellate_helpers(&view, &[disabled, full, overflow]);
    assert_eq!(vertices.len(), MAX_HELPER_PRIMITIVES * 6);
}

fn face_at(z: f32) -> [Vec3; 4] {
    [
        Vec3::new(-1.0, -1.0, z),
        Vec3::new(1.0, -1.0, z),
        Vec3::new(1.0, 1.0, z),
        Vec3::new(-1.0, 1.0, z),
    ]
}

#[test]
fn quad_keeps_homogeneous_w_for_gpu_clipping_from_inside_or_outside() {
    let view = perspective(Vec2::splat(800.0));
    let crossing = [
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, -1.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-1.0, 1.0, -1.0),
    ];
    for corners in [
        face_at(-2.0),
        crossing,
        face_at(-0.2).map(|p| p * Vec3::new(10.0, 10.0, 1.0)),
    ] {
        for corners in [corners, [corners[3], corners[2], corners[1], corners[0]]] {
            let mut batch = HelperBatch::default();
            batch.quad(corners, Vec4::new(1.0, 0.5, 0.2, 0.04));
            let vertices = tessellate_helpers(&view, &[batch]);
            assert_eq!(vertices.len(), 6);
            for (vertex, index) in vertices.iter().zip([0, 1, 2, 0, 2, 3]) {
                assert_eq!(
                    vertex.position,
                    (view.view_projection() * corners[index].extend(1.0)).to_array()
                );
                assert_eq!(vertex.color, [1.0, 0.5, 0.2, 0.04]);
            }
        }
    }
}

#[test]
fn malformed_and_culled_quads_do_not_poison_neighbors() {
    let view = orthographic();
    let good = face_at(-1.0);
    let mut warped = good;
    warped[0].z += 1.0;
    let mut concave = good;
    concave[2] = Vec3::new(-0.5, -0.5, -1.0);
    let mut batch = HelperBatch::default();
    for corners in [
        [Vec3::splat(f32::NAN); 4],
        [Vec3::splat(f32::INFINITY); 4],
        [Vec3::ZERO; 4],
        [good[0], good[2], good[1], good[3]],
        warped,
        concave,
        face_at(1.0),
        face_at(-101.0),
        good.map(|p| p + Vec3::X * 100.0),
    ] {
        batch.quad(corners, Vec4::ONE);
    }
    for color in [
        Vec4::splat(f32::NAN),
        Vec4::ZERO,
        Vec4::new(1.0, 1.0, 1.0, -0.1),
    ] {
        batch.quad(good, color);
    }
    batch.quad(good, Vec4::new(-1.0, 2.0, 0.5, 2.0));
    let vertices = tessellate_helpers(&view, &[batch]);
    assert_eq!(vertices.len(), 6);
    assert!(vertices.iter().all(|v| v.color == [0.0, 1.0, 0.5, 1.0]));
}

#[test]
fn quad_submission_retains_six_vertex_budget_and_respects_disabled_batches() {
    let view = orthographic();
    let quad = HelperPrimitive::Quad {
        corners: face_at(-1.0),
        color: Vec4::ONE,
    };
    let mut batch = HelperBatch {
        enabled: false,
        depth_mode: HelperDepthMode::Overlay,
        primitives: vec![quad; MAX_HELPER_PRIMITIVES + 1],
        meshes: Vec::new(),
    };
    assert!(tessellate_helpers(&view, &[batch.clone()]).is_empty());
    batch.enabled = true;
    assert_eq!(
        tessellate_helpers(&view, &[batch]).len(),
        MAX_HELPER_PRIMITIVES * 6
    );
}

#[test]
fn geometric_builders_transform_box_edges_and_bound_work() {
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::new(2.0, 3.0, 4.0),
        glam::Quat::from_rotation_y(0.4),
        Vec3::new(1.0, 2.0, -8.0),
    );
    let mut batch = HelperBatch::default();
    batch.wire_box(-Vec3::ONE, Vec3::ONE, transform, Vec4::ONE, 2.0);
    assert_eq!(batch.primitives.len(), 12);
    for primitive in &batch.primitives {
        let HelperPrimitive::Line { start, end, .. } = *primitive else {
            panic!("box must have edges")
        };
        let a = transform.inverse().transform_point3(start);
        let b = transform.inverse().transform_point3(end);
        close(a.abs(), Vec3::ONE);
        close(b.abs(), Vec3::ONE);
        assert!((a.distance(b) - 2.0).abs() < 1e-4);
    }
    batch.clear();
    batch.axes(transform, 2.0, 2.0);
    assert_eq!(batch.primitives.len(), 3);
    batch.clear();
    batch.circle(Vec3::ZERO, Vec3::Z, 1.0, Vec4::ONE, 2.0, usize::MAX);
    assert_eq!(batch.primitives.len(), 256);
    batch.clear();
    batch.grid(transform, u32::MAX, 1.0, Vec4::ONE, 2.0);
    assert_eq!(batch.primitives.len(), 1026);
}

#[test]
fn invalid_builder_bounds_radii_normals_and_spacing_add_nothing() {
    let mut batch = HelperBatch::default();
    batch.wire_box(Vec3::ONE, Vec3::ZERO, Mat4::IDENTITY, Vec4::ONE, 1.0);
    batch.wire_box(
        Vec3::splat(f32::NAN),
        Vec3::ONE,
        Mat4::IDENTITY,
        Vec4::ONE,
        1.0,
    );
    batch.circle(Vec3::ZERO, Vec3::ZERO, 1.0, Vec4::ONE, 1.0, 32);
    for value in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        batch.circle(Vec3::ZERO, Vec3::Y, value, Vec4::ONE, 1.0, 32);
        batch.grid(Mat4::IDENTITY, 4, value, Vec4::ONE, 1.0);
    }
    assert!(batch.primitives.is_empty());
}

#[test]
fn finite_frustum_section_has_twelve_edges_for_both_projection_types() {
    for view in [perspective(Vec2::new(800.0, 600.0)), orthographic()] {
        let mut batch = HelperBatch::default();
        batch.frustum(view, 0.1, Vec4::ONE, 1.0);
        assert_eq!(batch.primitives.len(), 12);
        for primitive in batch.primitives {
            let HelperPrimitive::Line { start, end, .. } = primitive else {
                panic!("frustum must have edges")
            };
            for point in [start, end] {
                assert!(point.is_finite());
                let clip = view.view_projection() * point.extend(1.0);
                let depth = clip.z / clip.w;
                assert!((depth - 1.0).abs().min((depth - 0.1).abs()) < 1e-5);
            }
        }
    }
    for far in [-1.0, 1.0, f32::NAN, f32::INFINITY] {
        let mut batch = HelperBatch::default();
        batch.frustum(orthographic(), far, Vec4::ONE, 1.0);
        assert!(batch.primitives.is_empty());
    }
}
