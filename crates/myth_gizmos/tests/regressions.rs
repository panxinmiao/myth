use glam::{Mat4, Vec2, Vec3, Vec4};
use myth_gizmos::*;

#[test]
fn stroke_overlapping_viewport_survives_centerline_culling() {
    let view = HelperView::new(Mat4::IDENTITY, Vec2::splat(100.0)).unwrap();
    let mut batch = HelperBatch::default();
    batch.line(
        Vec3::new(1.02, -0.5, 0.5),
        Vec3::new(1.02, 0.5, 0.5),
        Vec4::ONE,
        8.0,
    );
    let vertices = tessellate_helpers(&view, &[batch]);
    assert_eq!(vertices.len(), 6);
    assert!(vertices.iter().any(|v| v.position[0] < 1.0));
}

#[test]
fn edge_on_plane_never_steals_the_front_facing_axis() {
    let view = HelperView::new(
        Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 100.0, 0.1)
            * Mat4::look_at_rh(Vec3::Z * 5.0, Vec3::ZERO, Vec3::Y),
        Vec2::splat(800.0),
    )
    .unwrap();
    let mut gizmo = Gizmo::new(GizmoConfig {
        target_id: 1,
        mode: GizmoMode::Translate,
        space: GizmoSpace::World,
        transform: GizmoTransform::default(),
        pivot: Vec3::ZERO,
        bounds: None,
        style: GizmoStyle::default(),
    })
    .unwrap();
    let point = Vec2::new(400.0, 377.6);
    assert_eq!(gizmo.hit_test(&view, point), Some(GizmoHandle::Axis(1)));
    assert!(gizmo.begin(view, point).is_some());
}

#[test]
fn subpixel_and_unbounded_viewports_are_not_validated_snapshots() {
    for extent in [f32::MIN_POSITIVE, 0.5, 65_537.0, f32::MAX] {
        assert!(HelperView::new(Mat4::IDENTITY, Vec2::splat(extent)).is_none());
    }
}
