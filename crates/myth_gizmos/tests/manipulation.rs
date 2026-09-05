//! Black-box interaction contracts; expected motion is authored in world/local
//! space and projected into pointer coordinates, never derived from tool deltas.
// Identity/cancel payloads and copied style constants must remain exact;
// numerically computed world-space motion is checked with a tolerance below.
#![allow(clippy::float_cmp)]
use glam::{Mat4, Quat, Vec2, Vec3};
use myth_gizmos::*;

fn view(eye: Vec3, perspective: bool, dpr: f32) -> HelperView {
    let projection = if perspective {
        Mat4::perspective_infinite_reverse_rh(60_f32.to_radians(), 1.0, 0.1)
    } else {
        Mat4::orthographic_rh(-4.0, 4.0, -4.0, 4.0, 100.0, 0.1)
    };
    HelperView::new(
        projection * Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y),
        Vec2::splat(800.0 * dpr),
    )
    .unwrap()
}

fn oblique() -> HelperView {
    view(Vec3::new(5.0, 4.0, 7.0), false, 1.0)
}

fn config(mode: GizmoMode) -> GizmoConfig {
    GizmoConfig {
        target_id: 42,
        mode,
        space: GizmoSpace::World,
        transform: GizmoTransform::default(),
        pivot: Vec3::ZERO,
        bounds: Some(GizmoBounds {
            minimum: -Vec3::ONE,
            maximum: Vec3::ONE,
        }),
        style: GizmoStyle {
            hit_radius_points: 2.0,
            ..GizmoStyle::default()
        },
    }
}

fn project(view: HelperView, point: Vec3) -> Vec2 {
    view.project(point).unwrap().truncate()
}

fn radius(view: HelperView, config: GizmoConfig) -> f32 {
    view.world_units_per_pixel(config.pivot).unwrap()
        * config.style.radius_points
        * config.style.pixels_per_point
}

fn axis(config: GizmoConfig, index: usize) -> Vec3 {
    let basis = [Vec3::X, Vec3::Y, Vec3::Z][index];
    if config.space == GizmoSpace::Local || config.mode == GizmoMode::Bounds {
        config.transform.rotation * basis
    } else {
        basis
    }
}

fn close(actual: Vec3, expected: Vec3) {
    assert!(
        actual.distance(expected) < 3e-4,
        "{actual:?} != {expected:?}"
    );
}

fn same_rotation(actual: Quat, expected: Quat) {
    assert!(
        actual.dot(expected).abs() > 1.0 - 1e-5,
        "{actual:?} != {expected:?}"
    );
}

fn begin(gizmo: &mut Gizmo, view: HelperView, point: Vec3, handle: GizmoHandle) -> Vec2 {
    let pointer = project(view, point);
    assert_eq!(gizmo.hit_test(&view, pointer), Some(handle));
    let event = gizmo
        .begin(view, pointer)
        .expect("visible handle should begin");
    assert_eq!(
        (event.phase, event.handle, event.target_id),
        (GizmoPhase::Begin, handle, 42)
    );
    assert!(gizmo.is_dragging());
    assert_eq!(gizmo.active_handle(), Some(handle));
    close(event.delta.translation, Vec3::ZERO);
    same_rotation(event.delta.rotation, Quat::IDENTITY);
    assert_eq!(event.delta.scale, 1.0);
    pointer
}

#[test]
fn invalid_transforms_bounds_and_style_never_create_a_gizmo() {
    let valid = config(GizmoMode::Translate);
    let mut invalid = Vec::new();
    for translation in [Vec3::splat(f32::NAN), Vec3::splat(f32::INFINITY)] {
        invalid.push(GizmoConfig {
            transform: GizmoTransform {
                translation,
                ..valid.transform
            },
            ..valid
        });
    }
    for scale in [
        Vec3::ZERO,
        Vec3::new(-1.0, 1.0, 1.0),
        Vec3::splat(f32::NAN),
        Vec3::splat(f32::INFINITY),
    ] {
        invalid.push(GizmoConfig {
            transform: GizmoTransform {
                scale,
                ..valid.transform
            },
            ..valid
        });
    }
    for rotation in [
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
        Quat::from_xyzw(0.0, 0.0, 0.0, 2.0),
        Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0),
    ] {
        invalid.push(GizmoConfig {
            transform: GizmoTransform {
                rotation,
                ..valid.transform
            },
            ..valid
        });
    }
    for (minimum, maximum) in [
        (Vec3::ONE, Vec3::ZERO),
        (Vec3::ZERO, Vec3::ONE.with_y(0.0)),
        (Vec3::splat(f32::NAN), Vec3::ONE),
        (Vec3::ZERO, Vec3::splat(f32::INFINITY)),
    ] {
        let bounds = GizmoBounds { minimum, maximum };
        assert!(!bounds.is_valid());
        invalid.push(GizmoConfig {
            bounds: Some(bounds),
            ..valid
        });
    }
    invalid.push(GizmoConfig {
        mode: GizmoMode::Bounds,
        bounds: None,
        ..valid
    });
    invalid.push(GizmoConfig {
        pivot: Vec3::splat(f32::NAN),
        ..valid
    });
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        for field in 0..7 {
            let mut style = valid.style;
            match field {
                0 => style.pixels_per_point = bad,
                1 => style.radius_points = bad,
                2 => style.line_width_points = bad,
                3 => style.hit_radius_points = bad,
                4 => style.translation_snap = bad,
                5 => style.rotation_snap_radians = bad,
                _ => style.scale_snap = bad,
            }
            invalid.push(GizmoConfig { style, ..valid });
        }
    }
    for style in [
        GizmoStyle {
            pixels_per_point: 17.0,
            ..valid.style
        },
        GizmoStyle {
            radius_points: 1025.0,
            ..valid.style
        },
        GizmoStyle {
            line_width_points: 17.0,
            ..valid.style
        },
        GizmoStyle {
            hit_radius_points: 65.0,
            ..valid.style
        },
    ] {
        invalid.push(GizmoConfig { style, ..valid });
    }
    for bad in invalid {
        assert!(!bad.is_valid(), "accepted {bad:?}");
        assert!(Gizmo::new(bad).is_none());
        let mut gizmo = Gizmo::new(valid).unwrap();
        assert_eq!(gizmo.set_config(bad), Err(GizmoConfigError::Invalid));
        assert_eq!(*gizmo.config(), valid);
    }
}

#[test]
fn axis_translation_is_absolute_in_world_and_local_space_with_snap() {
    for perspective in [false, true] {
        let view = view(Vec3::new(5.0, 4.0, 7.0), perspective, 1.0);
        for space in [GizmoSpace::World, GizmoSpace::Local] {
            for index in 0..3 {
                let mut config = config(GizmoMode::Translate);
                config.space = space;
                config.transform.rotation = Quat::from_rotation_z(0.43);
                config.transform.scale = Vec3::new(2.0, 0.5, 3.0);
                let direction = axis(config, index);
                let start = config.pivot + direction * radius(view, config);
                let mut gizmo = Gizmo::new(config).unwrap();
                begin(&mut gizmo, view, start, GizmoHandle::Axis(index as u8));
                for distance in [0.26, 0.61, -0.24, 0.0] {
                    let pointer = project(view, start + direction * distance);
                    let event = gizmo.update(pointer, false).unwrap();
                    close(event.delta.translation, direction * distance);
                    close(
                        event.delta.apply_transform(config.transform).scale,
                        config.transform.scale,
                    );
                    let snapped = gizmo.update(pointer, true).unwrap();
                    close(
                        snapped.delta.translation,
                        direction * (distance / 0.1).round() * 0.1,
                    );
                }
                let committed = gizmo.finish(true).unwrap();
                assert_eq!(committed.phase, GizmoPhase::Commit);
                assert!(!gizmo.is_dragging());
            }
        }
    }
}

#[test]
fn plane_translation_stays_in_its_world_or_local_plane_and_snaps_components() {
    for space in [GizmoSpace::World, GizmoSpace::Local] {
        for normal in 0..3 {
            let view = oblique();
            let mut config = config(GizmoMode::Translate);
            config.space = space;
            config.transform.rotation = Quat::from_rotation_z(0.3);
            let a = axis(config, (normal + 1) % 3);
            let b = axis(config, (normal + 2) % 3);
            let start = config.pivot + (a * 0.20 + b * 0.28) * radius(view, config);
            let mut gizmo = Gizmo::new(config).unwrap();
            begin(&mut gizmo, view, start, GizmoHandle::Plane(normal as u8));
            let pointer = project(view, start + a * 0.26 - b * 0.34);
            close(
                gizmo.update(pointer, false).unwrap().delta.translation,
                a * 0.26 - b * 0.34,
            );
            let snapped = gizmo.update(pointer, true).unwrap().delta.translation;
            close(snapped, a * 0.3 - b * 0.3);
            assert!(snapped.dot(axis(config, normal)).abs() < 1e-5);
        }
    }
}

#[test]
fn face_on_translation_plane_remains_available_when_normal_axis_is_end_on() {
    let view = view(Vec3::Z * 6.0, false, 1.0);
    let config = config(GizmoMode::Translate);
    let start = Vec3::new(0.20, 0.28, 0.0) * radius(view, config);
    let mut gizmo = Gizmo::new(config).unwrap();
    begin(&mut gizmo, view, start, GizmoHandle::Plane(2));
    close(
        gizmo
            .update(project(view, start + Vec3::new(0.4, -0.3, 0.0)), false)
            .unwrap()
            .delta
            .translation,
        Vec3::new(0.4, -0.3, 0.0),
    );
}

#[test]
fn rotation_tracks_multiple_full_turns_in_both_directions_and_snap_across_wrap() {
    let view = view(Vec3::Z * 6.0, false, 1.0);
    for direction in [-1.0, 1.0] {
        let mut config = config(GizmoMode::Rotate);
        // This step does not divide 360 degrees: losing a revolution changes
        // the snapped orientation, even though the raw quaternion is periodic.
        config.style.rotation_snap_radians = 37_f32.to_radians();
        let r = radius(view, config);
        let start_angle = 0.37_f32;
        let point = |angle: f32| Vec3::new(angle.cos(), angle.sin(), 0.0) * r;
        let mut gizmo = Gizmo::new(config).unwrap();
        begin(&mut gizmo, view, point(start_angle), GizmoHandle::Ring(2));
        for step in 1..=48 {
            let angle = direction * (step as f32 * 15.0).to_radians();
            let pointer = project(view, point(start_angle + angle));
            let event = gizmo.update(pointer, false).unwrap();
            same_rotation(event.delta.rotation, Quat::from_rotation_z(angle));
            let snapped = gizmo.update(pointer, true).unwrap();
            let expected = (angle / config.style.rotation_snap_radians).round()
                * config.style.rotation_snap_radians;
            same_rotation(snapped.delta.rotation, Quat::from_rotation_z(expected));
        }
        // Retracing a full turn must reduce the accumulated angle as well.
        for step in (24..48).rev() {
            let angle = direction * (step as f32 * 15.0).to_radians();
            let event = gizmo
                .update(project(view, point(start_angle + angle)), true)
                .unwrap();
            let expected = (angle / config.style.rotation_snap_radians).round()
                * config.style.rotation_snap_radians;
            same_rotation(event.delta.rotation, Quat::from_rotation_z(expected));
        }
        let cancel = gizmo.finish(false).unwrap();
        assert_eq!(cancel.phase, GizmoPhase::Cancel);
        same_rotation(cancel.delta.rotation, Quat::IDENTITY);
    }
}

#[test]
fn local_rotation_is_left_composed_about_the_explicit_world_pivot() {
    let mut config = config(GizmoMode::Rotate);
    config.space = GizmoSpace::Local;
    config.transform.rotation = Quat::from_rotation_y(0.6);
    config.transform.translation = Vec3::new(0.2, -0.4, 0.1);
    let normal = axis(config, 2);
    let view = view(normal * 6.0, false, 1.0);
    let radial = config.transform.rotation * Vec3::new(0.8, 0.6, 0.0) * radius(view, config);
    let mut gizmo = Gizmo::new(config).unwrap();
    begin(&mut gizmo, view, radial, GizmoHandle::Ring(2));
    let expected = Quat::from_axis_angle(normal, 0.7);
    let event = gizmo
        .update(project(view, expected * radial), false)
        .unwrap();
    same_rotation(event.delta.rotation, expected);
    let result = event.delta.apply_transform(config.transform);
    close(result.translation, expected * config.transform.translation);
    same_rotation(result.rotation, expected * config.transform.rotation);
    close(result.scale, config.transform.scale);
}

#[test]
fn uniform_scale_is_positive_snapped_absolute_and_dpr_independent() {
    for dpr in [1.0, 1.5, 2.0, 3.0] {
        let view = view(Vec3::Z * 6.0, false, dpr);
        let mut config = config(GizmoMode::Scale);
        config.style.pixels_per_point = dpr;
        config.style.scale_snap = 0.25;
        config.transform.translation = Vec3::X;
        config.transform.scale = Vec3::new(2.0, 0.5, 3.0);
        let mut gizmo = Gizmo::new(config).unwrap();
        let pointer = project(view, config.pivot) + Vec2::new(56.0, -56.0) * dpr;
        assert_eq!(
            gizmo.begin(view, pointer).unwrap().handle,
            GizmoHandle::UniformScale
        );
        for factor in [1.7_f32, 0.6, 2.3, 1.0] {
            let destination = pointer + Vec2::X * (factor.ln() * 160.0 * dpr);
            let delta = gizmo.update(destination, false).unwrap().delta;
            assert!((delta.scale - factor).abs() < 1e-5);
            let transformed = delta.apply_transform(config.transform);
            close(transformed.scale, config.transform.scale * factor);
            close(
                transformed.translation,
                config.transform.translation * factor,
            );
            let snapped = gizmo.update(destination, true).unwrap().delta.scale;
            assert!((snapped - (factor / 0.25).round() * 0.25).abs() < 1e-5);
        }
        for displacement in [-1e9, 1e9] {
            for snap in [false, true] {
                let delta = gizmo
                    .update(pointer + Vec2::splat(displacement).with_y(0.0), snap)
                    .unwrap()
                    .delta;
                assert!(delta.scale.is_finite() && (0.001..=1000.0).contains(&delta.scale));
                assert!(delta.apply_transform(config.transform).is_valid());
            }
        }
        assert_eq!(gizmo.finish(false).unwrap().delta.scale, 1.0);
    }
}

fn crop_config() -> GizmoConfig {
    GizmoConfig {
        transform: GizmoTransform {
            translation: Vec3::new(0.3, -0.2, 0.1),
            rotation: Quat::from_rotation_z(0.4) * Quat::from_rotation_y(-0.3),
            scale: Vec3::new(2.0, 0.5, 1.5),
        },
        bounds: Some(GizmoBounds {
            minimum: Vec3::new(-0.7, -0.9, -1.1),
            maximum: Vec3::new(0.8, 0.6, 0.9),
        }),
        ..config(GizmoMode::Bounds)
    }
}

fn face(config: GizmoConfig, index: usize, maximum: bool) -> Vec3 {
    let bounds = config.bounds.unwrap();
    let mut point = bounds.center();
    point[index] = if maximum {
        bounds.maximum[index]
    } else {
        bounds.minimum[index]
    };
    config.transform.matrix().transform_point3(point)
}

#[test]
fn transformed_crop_faces_edit_local_bounds_under_nonuniform_scale_and_restore_original() {
    for space in [GizmoSpace::Local, GizmoSpace::World] {
        for index in 0..3 {
            for maximum in [false, true] {
                let view = oblique();
                let config = GizmoConfig {
                    space,
                    ..crop_config()
                };
                let original = config.bounds.unwrap();
                let start = face(config, index, maximum);
                let mut gizmo = Gizmo::new(config).unwrap();
                begin(
                    &mut gizmo,
                    view,
                    start,
                    GizmoHandle::Face {
                        axis: index as u8,
                        maximum,
                    },
                );
                let local_distance = if maximum { 0.37 } else { -0.37 };
                let destination =
                    start + axis(config, index) * config.transform.scale[index] * local_distance;
                let event = gizmo.update(project(view, destination), false).unwrap();
                let mut expected = original;
                if maximum {
                    expected.maximum[index] += local_distance;
                } else {
                    expected.minimum[index] += local_distance;
                }
                let actual = event.delta.bounds.unwrap();
                close(actual.minimum, expected.minimum);
                close(actual.maximum, expected.maximum);
                close(event.delta.translation, Vec3::ZERO);
                close(
                    event.delta.apply_transform(config.transform).translation,
                    config.transform.translation,
                );
                close(
                    event.delta.apply_transform(config.transform).scale,
                    config.transform.scale,
                );
                // Repeating the update cannot accumulate movement.
                assert_eq!(
                    gizmo
                        .update(project(view, destination), false)
                        .unwrap()
                        .delta,
                    event.delta
                );
                let canceled = gizmo.finish(false).unwrap();
                assert_eq!(canceled.delta.bounds, Some(original));
                assert_eq!(*gizmo.config(), config);
                same_rotation(
                    canceled.delta.apply_transform(config.transform).rotation,
                    config.transform.rotation,
                );
            }
        }
    }
}

#[test]
fn crop_face_snap_uses_local_coordinates_and_cannot_invert_the_box() {
    let view = oblique();
    for maximum in [false, true] {
        let config = crop_config();
        let original = config.bounds.unwrap();
        let start = face(config, 0, maximum);
        let mut gizmo = Gizmo::new(config).unwrap();
        begin(
            &mut gizmo,
            view,
            start,
            GizmoHandle::Face { axis: 0, maximum },
        );
        let sign = if maximum { 1.0 } else { -1.0 };
        let destination = start + axis(config, 0) * config.transform.scale.x * 0.14 * sign;
        let snapped = gizmo
            .update(project(view, destination), true)
            .unwrap()
            .delta
            .bounds
            .unwrap();
        if maximum {
            assert!((snapped.maximum.x - 0.9).abs() < 1e-4);
            assert_eq!(snapped.minimum, original.minimum);
        } else {
            assert!((snapped.minimum.x + 0.8).abs() < 1e-4);
            assert_eq!(snapped.maximum, original.maximum);
        }
        // update accepts off-viewport pointer positions during captured drags.
        let beyond = start - axis(config, 0) * config.transform.scale.x * 2.0 * sign;
        let clipped = gizmo
            .update(project(view, beyond), false)
            .unwrap()
            .delta
            .bounds
            .unwrap();
        assert!(clipped.is_valid());
        assert!(clipped.maximum.x > clipped.minimum.x);
        if maximum {
            assert_eq!(clipped.minimum, original.minimum);
        } else {
            assert_eq!(clipped.maximum, original.maximum);
        }
    }
}

#[test]
fn busy_configuration_changes_and_second_begin_are_rejected_without_mutation() {
    let view = oblique();
    let config = config(GizmoMode::Translate);
    let start = Vec3::X * radius(view, config);
    let mut gizmo = Gizmo::new(config).unwrap();
    let pointer = begin(&mut gizmo, view, start, GizmoHandle::Axis(0));
    let mut replacement = config;
    replacement.target_id = 999;
    replacement.mode = GizmoMode::Scale;
    assert_eq!(
        gizmo.set_config(replacement),
        Err(GizmoConfigError::DragActive)
    );
    assert!(gizmo.begin(view, pointer).is_none());
    assert_eq!(*gizmo.config(), config);
    assert_eq!(gizmo.finish(false).unwrap().target_id, 42);
    assert_eq!(gizmo.set_config(replacement), Ok(()));
    assert_eq!(gizmo.config().target_id, 999);
    assert!(gizmo.finish(true).is_none());
    assert!(gizmo.update(pointer, false).is_none());
}

#[test]
fn view_changes_do_not_rebase_the_frozen_drag_and_cancel_allows_reconfiguration() {
    let original_view = oblique();
    let changed_view = view(Vec3::new(-4.0, 3.0, 8.0), true, 2.0);
    let config = config(GizmoMode::Translate);
    let start = Vec3::X * radius(original_view, config);
    let mut gizmo = Gizmo::new(config).unwrap();
    begin(&mut gizmo, original_view, start, GizmoHandle::Axis(0));
    let pointer = project(original_view, start + Vec3::X * 0.4);
    let expected = gizmo.update(pointer, false).unwrap();
    assert!(!gizmo.draw(&changed_view, None).primitives.is_empty());
    let _ = gizmo.hit_test(&changed_view, pointer);
    assert_eq!(gizmo.update(pointer, false).unwrap(), expected);
    assert_eq!(gizmo.finish(false).unwrap().phase, GizmoPhase::Cancel);
    gizmo.set_config(config).unwrap();
    let new_start = Vec3::X * radius(changed_view, config);
    begin(&mut gizmo, changed_view, new_start, GizmoHandle::Axis(0));
    close(
        gizmo
            .update(project(changed_view, new_start + Vec3::X * 0.2), false)
            .unwrap()
            .delta
            .translation,
        Vec3::X * 0.2,
    );
}

#[test]
fn invalid_pointer_updates_preserve_last_valid_delta_and_commit() {
    let view = oblique();
    let config = config(GizmoMode::Translate);
    let mut gizmo = Gizmo::new(config).unwrap();
    for pointer in [
        Vec2::splat(f32::NAN),
        Vec2::splat(f32::INFINITY),
        Vec2::new(-1.0, 400.0),
        Vec2::new(801.0, 400.0),
    ] {
        assert!(gizmo.hit_test(&view, pointer).is_none());
        assert!(gizmo.begin(view, pointer).is_none());
    }
    let start = Vec3::X * radius(view, config);
    begin(&mut gizmo, view, start, GizmoHandle::Axis(0));
    let last = gizmo
        .update(project(view, start + Vec3::X * 0.3), false)
        .unwrap();
    assert!(gizmo.update(Vec2::splat(f32::NAN), false).is_none());
    assert!(gizmo.update(Vec2::splat(f32::INFINITY), true).is_none());
    let commit = gizmo.finish(true).unwrap();
    assert_eq!(commit.phase, GizmoPhase::Commit);
    assert_eq!(commit.delta, last.delta);
    assert_eq!(gizmo.active_handle(), None);
    assert!(!gizmo.is_dragging());
}

fn covered(view: HelperView, vertices: &[HelperVertex], pointer: Vec2) -> bool {
    let screen = |v: HelperVertex| {
        Vec2::new(
            (v.position[0] + 1.0) * view.viewport().x * 0.5,
            (1.0 - v.position[1]) * view.viewport().y * 0.5,
        )
    };
    vertices.chunks_exact(3).any(|triangle| {
        let a = screen(triangle[0]);
        let b = screen(triangle[1]);
        let c = screen(triangle[2]);
        let cross = |a: Vec2, b: Vec2| a.x * b.y - a.y * b.x;
        let signs = [
            cross(b - a, pointer - a),
            cross(c - b, pointer - b),
            cross(a - c, pointer - c),
        ];
        signs.iter().all(|&s| s >= -1e-2) || signs.iter().all(|&s| s <= 1e-2)
    })
}

#[test]
fn hit_regions_agree_with_rendered_triangles_for_every_tool_and_dpr() {
    for dpr in [1.0, 1.5, 2.0] {
        for mode in [
            GizmoMode::Translate,
            GizmoMode::Rotate,
            GizmoMode::Scale,
            GizmoMode::Bounds,
        ] {
            let view = if mode == GizmoMode::Rotate {
                view(Vec3::Z * 6.0, false, dpr)
            } else {
                view(Vec3::new(5.0, 4.0, 7.0), false, dpr)
            };
            let mut config = if mode == GizmoMode::Bounds {
                crop_config()
            } else {
                config(mode)
            };
            config.style.pixels_per_point = dpr;
            let r = radius(view, config);
            let (pointer, handle) = match mode {
                GizmoMode::Translate => (project(view, Vec3::X * r), GizmoHandle::Axis(0)),
                GizmoMode::Rotate => (
                    project(view, Vec3::new(0.8, 0.6, 0.0) * r),
                    GizmoHandle::Ring(2),
                ),
                GizmoMode::Scale => (
                    project(view, config.pivot) + Vec2::new(56.0, -56.0) * dpr,
                    GizmoHandle::UniformScale,
                ),
                GizmoMode::Bounds => (
                    project(view, face(config, 0, true)),
                    GizmoHandle::Face {
                        axis: 0,
                        maximum: true,
                    },
                ),
            };
            let mut gizmo = Gizmo::new(config).unwrap();
            assert_eq!(gizmo.hit_test(&view, pointer), Some(handle));
            let batch = gizmo.draw(&view, Some(handle));
            let vertices = tessellate_helpers(&view, &[batch]);
            assert!(
                covered(view, &vertices, pointer),
                "{mode:?} hit has no rendered geometry at DPR {dpr}"
            );
            assert_eq!(gizmo.begin(view, pointer).unwrap().handle, handle);
            assert_eq!(
                gizmo.draw(&view, None),
                gizmo.draw(&view, Some(GizmoHandle::Axis(1)))
            );
        }
    }
}

#[test]
fn gizmo_logical_size_width_and_hit_tolerance_match_across_dpr() {
    for dpr in [1.0, 1.5, 2.0, 3.0] {
        let view = view(Vec3::Z * 6.0, false, dpr);
        let mut config = config(GizmoMode::Translate);
        config.style.pixels_per_point = dpr;
        let gizmo = Gizmo::new(config).unwrap();
        let center = project(view, config.pivot);
        let tip = center + Vec2::X * 80.0 * dpr;
        assert_eq!(gizmo.hit_test(&view, tip), Some(GizmoHandle::Axis(0)));
        let middle = center + Vec2::X * 60.0 * dpr;
        assert_eq!(
            gizmo.hit_test(&view, middle + Vec2::Y * 1.5 * dpr),
            Some(GizmoHandle::Axis(0))
        );
        assert_eq!(gizmo.hit_test(&view, middle + Vec2::Y * 3.0 * dpr), None);
        let batch = gizmo.draw(&view, None);
        let x_axis = batch
            .primitives
            .iter()
            .find(|p| matches!(p, HelperPrimitive::Line { color, .. } if *color == AXIS_COLORS[0]))
            .unwrap();
        let HelperPrimitive::Line {
            start, end, width, ..
        } = *x_axis
        else {
            unreachable!()
        };
        let logical_length = project(view, start).distance(project(view, end)) / dpr;
        assert!(
            (logical_length - 80.0).abs() < 0.01,
            "logical length {logical_length} at DPR {dpr}"
        );
        assert!((width / dpr - 2.5).abs() < 1e-6);
    }
}

#[test]
fn active_translation_and_crop_draw_follow_preview_then_restore_on_cancel() {
    for mode in [GizmoMode::Translate, GizmoMode::Bounds] {
        let view = oblique();
        let config = if mode == GizmoMode::Bounds {
            crop_config()
        } else {
            config(mode)
        };
        let mut gizmo = Gizmo::new(config).unwrap();
        let before = gizmo.draw(&view, None);
        let (start, handle) = if mode == GizmoMode::Bounds {
            (
                face(config, 0, true),
                GizmoHandle::Face {
                    axis: 0,
                    maximum: true,
                },
            )
        } else {
            (Vec3::X * radius(view, config), GizmoHandle::Axis(0))
        };
        begin(&mut gizmo, view, start, handle);
        let delta = gizmo
            .update(project(view, start + axis(config, 0) * 0.4), false)
            .unwrap()
            .delta;
        let mut expected = config;
        expected.transform = delta.apply_transform(config.transform);
        expected.pivot = delta.transform_point(config.pivot);
        expected.bounds = delta.bounds;
        // Geometry follows the same preview, while a held face is intentionally
        // stronger than a merely hovered face.
        expected.style.bounds_face_opacity[1] = expected.style.bounds_face_opacity[2];
        let expected = Gizmo::new(expected).unwrap().draw(&view, Some(handle));
        assert_eq!(gizmo.draw(&view, None), expected);
        gizmo.finish(false).unwrap();
        assert_eq!(gizmo.draw(&view, None), before);
    }
}

#[test]
fn bounds_faces_follow_transformed_planes_and_draw_before_outlines_and_handles() {
    let config = crop_config();
    let inverse = config.transform.matrix().inverse();
    let bounds = config.bounds.unwrap();
    for perspective in [false, true] {
        for eye in [Vec3::new(5.0, 4.0, 7.0), Vec3::new(-5.0, -4.0, -7.0)] {
            let view = view(eye, perspective, 2.0);
            let batch = Gizmo::new(config).unwrap().draw(&view, None);
            let mut depths = Vec::new();
            let mut planes = Vec::new();
            for primitive in &batch.primitives[..6] {
                let HelperPrimitive::Quad { corners, color } = primitive else {
                    panic!("all six fills precede outlines")
                };
                assert_eq!(color.w, 0.04);
                let local = corners.map(|p| inverse.transform_point3(p));
                for p in local {
                    for axis in 0..3 {
                        assert!(
                            (p[axis] - bounds.minimum[axis])
                                .abs()
                                .min((p[axis] - bounds.maximum[axis]).abs())
                                < 1e-5
                        );
                    }
                }
                let plane = (0..3)
                    .flat_map(|axis| [false, true].map(move |maximum| (axis, maximum)))
                    .find(|&(axis, maximum)| {
                        local.iter().all(|p| {
                            (p[axis]
                                - if maximum {
                                    bounds.maximum[axis]
                                } else {
                                    bounds.minimum[axis]
                                })
                            .abs()
                                < 1e-5
                        })
                    })
                    .unwrap();
                assert!(!planes.contains(&plane));
                planes.push(plane);
                let center = corners.iter().copied().sum::<Vec3>() * 0.25;
                let (axis_index, maximum) = plane;
                let normal = axis(config, axis_index) * if maximum { 1.0 } else { -1.0 };
                let front = normal.dot(if perspective { eye - center } else { eye }) > 0.0;
                depths.push((front, view.project(center).unwrap().z));
            }
            assert!(depths.windows(2).all(|pair| pair[0] <= pair[1]));
            assert!(
                batch.primitives[6..18]
                    .iter()
                    .all(|p| matches!(p, HelperPrimitive::Line { .. }))
            );
            assert!(
                batch.primitives[18..]
                    .iter()
                    .all(|p| matches!(p, HelperPrimitive::Point { .. }))
            );
        }
    }
}

#[test]
fn elongated_bounds_sort_exit_faces_before_entry_faces_even_when_center_depth_disagrees() {
    let eye = Vec3::new(20.0, 0.7, 3.0);
    let mut config = config(GizmoMode::Bounds);
    config.bounds = Some(GizmoBounds {
        minimum: Vec3::new(-18.0, -0.5, -1.0),
        maximum: Vec3::new(18.0, 0.5, 1.0),
    });
    for perspective in [false, true] {
        let view = view(eye, perspective, 1.0);
        let batch = Gizmo::new(config).unwrap().draw(&view, None);
        let mut fronts = Vec::new();
        for p in &batch.primitives[..6] {
            let HelperPrimitive::Quad { corners, .. } = p else {
                unreachable!()
            };
            let center = corners.iter().copied().sum::<Vec3>() * 0.25;
            let axis = (0..3)
                .find(|&a| corners.iter().all(|p| p[a] == center[a]))
                .unwrap();
            let mut normal = Vec3::ZERO;
            normal[axis] = center[axis].signum();
            fronts.push(normal.dot(if perspective { eye - center } else { eye }) > 0.0);
        }
        assert_eq!(fronts, vec![false, false, false, true, true, true]);
    }
}

#[test]
fn bounds_fill_hover_drag_and_cancel_have_distinct_opacity_without_stealing_orbit() {
    let view = oblique();
    let config = config(GizmoMode::Bounds);
    let mut gizmo = Gizmo::new(config).unwrap();
    let handle = GizmoHandle::Face {
        axis: 0,
        maximum: true,
    };
    let pointer = project(view, Vec3::X);
    assert_eq!(gizmo.hit_test(&view, pointer), Some(handle));
    // Clearly inside a visible face but far from its center and all other handles.
    let empty = project(view, Vec3::new(1.0, 0.6, 0.6));
    assert_eq!(gizmo.hit_test(&view, empty), None);
    assert!(gizmo.begin(view, empty).is_none());
    let opacities = |batch: HelperBatch| {
        batch
            .primitives
            .into_iter()
            .filter_map(|p| {
                if let HelperPrimitive::Quad { color, .. } = p {
                    Some(color.w)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(opacities(gizmo.draw(&view, None)), vec![0.04; 6]);
    let hovered = gizmo.draw(&view, Some(handle));
    assert_eq!(
        opacities(hovered.clone())
            .iter()
            .filter(|&&a| a == 0.12)
            .count(),
        1
    );
    assert_eq!(hovered.primitives.iter().filter(|p| matches!(p, HelperPrimitive::Line { width, .. } if *width == config.style.line_width_points * 1.5)).count(), 4);
    gizmo.begin(view, pointer).unwrap();
    // The active face wins even if a host supplies another hovered handle.
    let held = opacities(gizmo.draw(
        &view,
        Some(GizmoHandle::Face {
            axis: 1,
            maximum: false,
        }),
    ));
    assert_eq!(held.iter().filter(|&&a| a == 0.18).count(), 1);
    assert_eq!(held.iter().filter(|&&a| a == 0.04).count(), 5);
    gizmo.finish(false).unwrap();
    assert_eq!(opacities(gizmo.draw(&view, None)), vec![0.04; 6]);
}

#[test]
fn bounds_fill_style_is_validated_and_can_be_disabled_without_changing_hits() {
    for opacity in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
        for index in 0..3 {
            let mut config = config(GizmoMode::Bounds);
            config.style.bounds_face_opacity[index] = opacity;
            assert!(Gizmo::new(config).is_none());
        }
    }
    let mut config = config(GizmoMode::Bounds);
    config.style.bounds_face_opacity = [0.0; 3];
    let gizmo = Gizmo::new(config).unwrap();
    assert_eq!(
        gizmo.hit_test(&oblique(), project(oblique(), Vec3::X)),
        Some(GizmoHandle::Face {
            axis: 0,
            maximum: true
        })
    );
    assert!(
        tessellate_helpers(&oblique(), &[gizmo.draw(&oblique(), None)])
            .iter()
            .all(|v| v.color[3] == 1.0)
    );
}

#[test]
fn invisible_target_has_no_rendered_or_interactive_handles() {
    let view = view(Vec3::Z * 6.0, true, 1.0);
    for mode in [
        GizmoMode::Translate,
        GizmoMode::Rotate,
        GizmoMode::Scale,
        GizmoMode::Bounds,
    ] {
        let mut config = config(mode);
        config.pivot = Vec3::Z * 20.0;
        config.transform.translation = config.pivot;
        let gizmo = Gizmo::new(config).unwrap();
        assert!(tessellate_helpers(&view, &[gizmo.draw(&view, None)]).is_empty());
        assert!(gizmo.hit_test(&view, Vec2::splat(400.0)).is_none());
    }
}
