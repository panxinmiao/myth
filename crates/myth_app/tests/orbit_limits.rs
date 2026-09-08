use glam::{Quat, Vec2, Vec3};
use myth_app::OrbitControls;
use myth_core::Transform;
use myth_resources::input::{ButtonState, Input, MouseButton};

const DT: f32 = 1.0 / 60.0;
const POSITION_TOLERANCE: f32 = 1.0e-4;
const ANGLE_TOLERANCE: f32 = 2.0e-5;

struct OrbitHarness {
    controls: OrbitControls,
    transform: Transform,
    input: Input,
    cursor: Vec2,
}

impl OrbitHarness {
    fn new(controls: OrbitControls, position: Vec3) -> Self {
        let mut transform = Transform::new();
        transform.position = position;
        transform.look_at(controls.target(), controls.orbit_up());
        let mut input = Input::new();
        input.inject_resize(1_280, 720);
        let cursor = Vec2::splat(10_000.0);
        input.inject_mouse_position(cursor.x, cursor.y);
        Self {
            controls,
            transform,
            input,
            cursor,
        }
    }

    fn frame(&mut self, drag: Option<Vec2>) {
        self.input.start_frame();
        self.input.inject_mouse_button(
            MouseButton::Left,
            if drag.is_some() {
                ButtonState::Pressed
            } else {
                ButtonState::Released
            },
        );
        if let Some(delta) = drag {
            self.cursor += delta;
            self.input
                .inject_mouse_position(self.cursor.x, self.cursor.y);
        }
        self.controls
            .update(&mut self.transform, &self.input, 43.0_f32.to_radians(), DT);
    }

    fn world_angles(&self) -> (f32, f32) {
        let offset = self.transform.position - self.controls.target();
        (
            offset.x.atan2(offset.z),
            Vec2::new(offset.x, offset.z).length().atan2(offset.y),
        )
    }

    fn assert_points_at_target(&self) {
        let direction = (self.controls.target() - self.transform.position).normalize();
        let camera_forward = self.transform.rotation * Vec3::NEG_Z;
        assert!(self.transform.position.is_finite());
        assert!(self.transform.rotation.is_finite());
        assert!(camera_forward.dot(direction) > 1.0 - 1.0e-5);
    }

    fn assert_idle_pose_is_stable(&mut self, frames: usize) {
        let position = self.transform.position;
        let rotation = self.transform.rotation;
        for _ in 0..frames {
            self.frame(None);
            assert_pose_close(&self.transform, position, rotation);
        }
    }
}

fn assert_pose_close(transform: &Transform, position: Vec3, rotation: Quat) {
    assert!(transform.position.distance(position) < POSITION_TOLERANCE);
    assert!(transform.rotation.dot(rotation).abs() > 1.0 - 1.0e-5);
}

#[test]
fn folio_horizontal_drag_keeps_elevation_and_settles_at_both_azimuth_limits() {
    let position = Vec3::new(3.6, 4.8, 13.6);
    let target = Vec3::new(-0.45, 0.9, 0.0);
    let mut controls = OrbitControls::new(position, target);
    controls.min_azimuth_angle = -1.2;
    controls.max_azimuth_angle = 1.2;
    controls.min_polar_angle = 0.12;
    controls.max_polar_angle = 1.55;
    controls.rotate_speed = 0.08;
    let mut harness = OrbitHarness::new(controls, position);
    let initial_polar = harness.world_angles().1;
    let initial_radius = position.distance(target);

    // This used to climb to an overhead, self-sustaining oscillation even
    // though the drag contains no vertical motion.
    for horizontal in [-10.0, 10.0] {
        for _ in 0..360 {
            harness.frame(Some(Vec2::new(horizontal, 0.0)));
            let (azimuth, polar) = harness.world_angles();
            assert!(azimuth >= -1.2 - ANGLE_TOLERANCE);
            assert!(azimuth <= 1.2 + ANGLE_TOLERANCE);
            assert!((polar - initial_polar).abs() < ANGLE_TOLERANCE);
            assert!(
                (harness.transform.position.distance(target) - initial_radius).abs()
                    < POSITION_TOLERANCE
            );
            assert!(harness.controls.orbit_up().distance(Vec3::Y) < ANGLE_TOLERANCE);
        }
        let expected = if horizontal < 0.0 { 1.2 } else { -1.2 };
        assert!((harness.world_angles().0 - expected).abs() < ANGLE_TOLERANCE);
        harness.assert_idle_pose_is_stable(360);
    }
}

#[test]
fn angular_stops_clear_outward_motion_and_allow_immediate_reversal() {
    let position = Vec3::new(0.0, 1.0_f32.cos(), 1.0_f32.sin()) * 10.0;
    let mut controls = OrbitControls::new(position, Vec3::ZERO);
    controls.min_azimuth_angle = -1.2;
    controls.max_azimuth_angle = 1.2;
    controls.min_polar_angle = 0.12;
    controls.max_polar_angle = 1.55;
    let mut harness = OrbitHarness::new(controls, position);

    for (drag, expected_azimuth, expected_polar) in [
        (Vec2::new(-30.0, 30.0), 1.2, 0.12),
        (Vec2::new(30.0, -30.0), -1.2, 1.55),
    ] {
        for _ in 0..240 {
            harness.frame(Some(drag));
        }
        let (azimuth, polar) = harness.world_angles();
        assert!((azimuth - expected_azimuth).abs() < ANGLE_TOLERANCE);
        assert!((polar - expected_polar).abs() < ANGLE_TOLERANCE);
        harness.assert_idle_pose_is_stable(1);
        harness.frame(Some(-drag.signum()));
        let (reversed_azimuth, reversed_polar) = harness.world_angles();
        assert!(reversed_azimuth.abs() < azimuth.abs() - ANGLE_TOLERANCE);
        assert!(
            (reversed_polar - expected_polar) * drag.y.signum() > ANGLE_TOLERANCE,
            "one inward input must leave the polar stop immediately"
        );
    }
}

#[test]
fn default_poles_keep_camera_aim_and_allow_dragging_away() {
    for vertical in [40.0, -40.0] {
        let controls = OrbitControls::new(Vec3::Z * 10.0, Vec3::ZERO);
        let mut harness = OrbitHarness::new(controls, Vec3::Z * 10.0);
        for _ in 0..240 {
            harness.frame(Some(Vec2::new(0.0, vertical)));
            harness.assert_points_at_target();
        }
        let polar = harness.world_angles().1;
        if vertical > 0.0 {
            assert!(polar < 1.0e-4);
        } else {
            assert!(polar > std::f32::consts::PI - 1.0e-4);
        }
        harness.assert_idle_pose_is_stable(120);
        harness.frame(Some(Vec2::new(0.0, -vertical.signum())));
        let recovered_polar = harness.world_angles().1;
        assert!((recovered_polar - polar) * vertical.signum() > ANGLE_TOLERANCE);
        harness.assert_points_at_target();
    }
}

#[test]
fn authored_up_uses_a_stable_frame_with_bounded_azimuth() {
    let position = Vec3::new(3.0, -2.0, 7.0);
    let target = Vec3::new(-1.0, 4.0, 0.5);
    let mut authored = Transform::new();
    authored.position = position;
    authored.look_at(target, Vec3::new(0.35, 0.8, 0.48).normalize());
    let camera_up = authored.rotation * Vec3::Y;
    let backward = (position - target).normalize();
    let right = camera_up.cross(backward).normalize();
    let mut controls = OrbitControls::new_with_up(position, target, camera_up);
    controls.min_azimuth_angle = -0.4;
    controls.max_azimuth_angle = 0.4;
    controls.min_polar_angle = 0.1;
    controls.max_polar_angle = std::f32::consts::PI - 0.1;
    let mut harness = OrbitHarness::new(controls, position);
    harness.frame(None);
    assert_pose_close(&harness.transform, position, authored.rotation);

    for horizontal in [-20.0, 20.0] {
        for _ in 0..180 {
            harness.frame(Some(Vec2::new(horizontal, 0.0)));
            let offset = (harness.transform.position - target).normalize();
            let local_azimuth = offset.dot(right).atan2(offset.dot(backward));
            assert!(local_azimuth.abs() <= 0.4 + ANGLE_TOLERANCE);
            assert!(offset.dot(camera_up).abs() < ANGLE_TOLERANCE);
            assert!(harness.controls.orbit_up().distance(camera_up) < ANGLE_TOLERANCE);
            harness.assert_points_at_target();
        }
        harness.assert_idle_pose_is_stable(60);
    }
}

#[test]
fn programmatic_rotation_respects_signed_azimuth_limits() {
    let mut controls = OrbitControls::new(Vec3::Z * 10.0, Vec3::ZERO);
    controls.min_azimuth_angle = -0.7;
    controls.max_azimuth_angle = 0.4;
    let mut harness = OrbitHarness::new(controls, Vec3::Z * 10.0);
    for (radians, expected) in [(-0.3, -0.3), (-10.0, -0.7), (20.0, 0.4)] {
        harness.controls.rotate_azimuth(radians);
        harness.frame(None);
        assert!((harness.world_angles().0 - expected).abs() < ANGLE_TOLERANCE);
    }
}
