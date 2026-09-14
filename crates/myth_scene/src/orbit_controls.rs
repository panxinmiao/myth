//! Orbit Camera Controller
//!
//! Provides intuitive mouse-based camera control for 3D scene navigation.
//!
//! # Example
//!
//! ```rust,ignore
//! use myth::prelude::*;
//!
//! struct MyApp {
//!     orbit: OrbitControls,
//! }
//!
//! impl AppHandler for MyApp {
//!     fn init(engine: &mut Engine, _: &dyn Window) -> Self {
//!         let camera_pos = Vec3::new(0.0, 5.0, 10.0);
//!         let target = Vec3::ZERO;
//!         Self {
//!             orbit: OrbitControls::new(camera_pos, target),
//!         }
//!     }
//!
//!     fn update(&mut self, engine: &mut Engine, _: &dyn Window, frame: &FrameState) {
//!         if let Some(scene) = engine.scene_manager.active_scene_mut() {
//!             let _ = scene.edit_main_camera_bundle(|transform, camera| {
//!                 self.orbit.update(transform, &engine.input, camera.fov(), frame.dt);
//!             });
//!         }
//!     }
//! }
//! ```

use glam::{Mat3, Quat, Vec3};
use myth_core::Transform;
use myth_resources::BoundingBox;
use myth_resources::input::{Input, MouseButton};

/// Internal spherical coordinate representation.
#[derive(Clone, Copy, Debug)]
struct Spherical {
    pub radius: f32,
    pub phi: f32,
    pub theta: f32,
}

impl Spherical {
    fn new(radius: f32, phi: f32, theta: f32) -> Self {
        Self { radius, phi, theta }
    }

    fn set_from_vec3(&mut self, v: Vec3) {
        self.radius = v.length();
        if self.radius == 0.0 {
            self.theta = 0.0;
            self.phi = 0.0;
        } else {
            self.theta = v.x.atan2(v.z);
            self.phi = (v.y / self.radius).clamp(-1.0, 1.0).acos();
        }
    }

    fn make_safe(&mut self) {
        const EPS: f32 = 0.000_001;
        self.phi = self.phi.clamp(EPS, std::f32::consts::PI - EPS);
    }
}

/// Mouse-based orbit camera controller.
///
/// Allows users to rotate, zoom, and pan the camera around a target point
/// using mouse input.
///
/// # Controls
///
/// | Input | Action |
/// |-------|--------|
/// | Left Mouse + Drag | Rotate camera around target |
/// | Right Mouse + Drag | Pan camera and target |
/// | Scroll Wheel | Zoom in/out |
///
/// # Features
///
/// - Smooth damping for natural feel
/// - Configurable rotation/zoom/pan speeds
/// - Distance and angle constraints
///
/// # Example
///
/// ```rust,ignore
/// let mut orbit = OrbitControls::new(
///     Vec3::new(0.0, 5.0, 10.0),  // camera position
///     Vec3::ZERO,                   // look-at target
/// );
///
/// // Customize settings
/// orbit.enable_damping = true;
/// orbit.rotate_speed = 0.5;
/// orbit.min_distance = 2.0;
/// orbit.max_distance = 50.0;
///
/// // In update loop
/// orbit.update(&mut camera_transform, &input, fov, dt);
/// ```
#[allow(clippy::struct_excessive_bools)]
pub struct OrbitControls {
    /// Enable smooth damping for rotation and zoom.
    pub enable_damping: bool,
    /// Damping factor for rotation (0.0 = instant, 1.0 = no movement).
    pub damping_factor: f32,
    /// Damping factor for zoom (0.0 = instant, 1.0 = no movement).
    pub zoom_damping_factor: f32,

    /// Enable mouse wheel zoom.
    pub enable_zoom: bool,
    /// Zoom speed multiplier per normalized scroll unit.
    pub zoom_speed: f32,

    /// Enable left-click rotation.
    pub enable_rotate: bool,
    /// Rotation speed multiplier.
    pub rotate_speed: f32,

    /// Enable right-click panning.
    pub enable_pan: bool,
    /// Pan speed multiplier.
    pub pan_speed: f32,

    /// Minimum distance from target (zoom limit).
    pub min_distance: f32,
    /// Maximum distance from target (zoom limit).
    pub max_distance: f32,
    /// Minimum polar angle in radians (0 = top-down view).
    pub min_polar_angle: f32,
    /// Maximum polar angle in radians (π = bottom-up view).
    pub max_polar_angle: f32,
    /// Minimum azimuth in radians around the Orbit frame's up axis.
    /// Zero faces the frame's +Z direction; defaults to negative infinity.
    /// Bounds form a continuous, non-wrapping interval with minimum <= maximum.
    pub min_azimuth_angle: f32,
    /// Maximum azimuth in radians; defaults to positive infinity.
    pub max_azimuth_angle: f32,

    // Internal state
    target: Vec3,
    orbit_up: Vec3,
    orbit_to_world: Quat,
    spherical: Spherical,
    spherical_delta: Spherical,
    pan_offset: Vec3,
    target_radius: f32,
}

/// Platform-independent controller state, including pending damping motion.
/// Authoring codecs can store this separately from the camera node's transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitControlsState {
    pub target: Vec3,
    pub orbit_up: Vec3,
    pub orbit_to_world: Quat,
    /// Radius, polar angle, azimuth angle.
    pub spherical: Vec3,
    pub angular_delta: glam::Vec2,
    pub pan_offset: Vec3,
    pub target_radius: f32,
}

impl OrbitControls {
    /// Create a world-space orbit frame around an explicit polar axis. Unlike
    /// `new_with_up`, this keeps the requested axis fixed as the camera tilts.
    #[must_use]
    pub fn new_with_axis(camera_pos: Vec3, target: Vec3, up: Vec3) -> Self {
        let up =
            if up.is_finite() && up.length_squared().is_finite() && up.length_squared() > 1.0e-12 {
                up.normalize()
            } else {
                Vec3::Y
            };
        Self::from_frame(camera_pos, target, up, Quat::from_rotation_arc(Vec3::Y, up))
    }

    #[must_use]
    pub fn snapshot(&self) -> OrbitControlsState {
        OrbitControlsState {
            target: self.target,
            orbit_up: self.orbit_up,
            orbit_to_world: self.orbit_to_world,
            spherical: Vec3::new(
                self.spherical.radius,
                self.spherical.phi,
                self.spherical.theta,
            ),
            angular_delta: glam::Vec2::new(self.spherical_delta.phi, self.spherical_delta.theta),
            pan_offset: self.pan_offset,
            target_radius: self.target_radius,
        }
    }

    /// Restore a validated snapshot without taking an input or simulation step.
    pub fn restore(&mut self, state: OrbitControlsState) -> Result<(), &'static str> {
        if !state.target.is_finite()
            || !state.orbit_up.is_finite()
            || !state.orbit_to_world.is_finite()
            || !state.spherical.is_finite()
            || !state.angular_delta.is_finite()
            || !state.pan_offset.is_finite()
            || !state.target_radius.is_finite()
            || state.spherical.x <= 0.0
            || state.target_radius <= 0.0
            || !(0.0..=std::f32::consts::PI).contains(&state.spherical.y)
            || (state.orbit_up.length_squared() - 1.0).abs() > 0.001
            || (state.orbit_to_world.length_squared() - 1.0).abs() > 0.001
            || (state.orbit_to_world * Vec3::Y).distance_squared(state.orbit_up) > 0.001
        {
            return Err("invalid orbit control state");
        }
        self.target = state.target;
        self.orbit_up = state.orbit_up;
        self.orbit_to_world = state.orbit_to_world;
        self.spherical = Spherical::new(state.spherical.x, state.spherical.y, state.spherical.z);
        self.spherical_delta = Spherical::new(0.0, state.angular_delta.x, state.angular_delta.y);
        self.pan_offset = state.pan_offset;
        self.target_radius = state.target_radius;
        Ok(())
    }

    /// Creates a new orbit controller.
    ///
    /// # Arguments
    ///
    /// * `camera_pos` - Initial camera world position
    /// * `target` - Point to orbit around (look-at target)
    #[must_use]
    pub fn new(camera_pos: Vec3, target: Vec3) -> Self {
        Self::from_frame(camera_pos, target, Vec3::Y, Quat::IDENTITY)
    }

    /// Creates a new orbit controller whose polar axis follows `camera_up`.
    ///
    /// Unlike [`new`](Self::new), this constructor preserves the camera's
    /// authored roll and starts every valid pose away from an Orbit pole. It
    /// is intended for restoring a complete camera pose or handing a named
    /// view to interactive Orbit navigation without a first-input jump.
    #[must_use]
    pub fn new_with_up(camera_pos: Vec3, target: Vec3, camera_up: Vec3) -> Self {
        let (orbit_up, orbit_to_world) = orbit_frame(camera_pos, target, camera_up);
        Self::from_frame(camera_pos, target, orbit_up, orbit_to_world)
    }

    fn from_frame(camera_pos: Vec3, target: Vec3, orbit_up: Vec3, orbit_to_world: Quat) -> Self {
        let mut spherical = Spherical::new(1.0, 0.0, 0.0);
        spherical.set_from_vec3(orbit_to_world.inverse() * (camera_pos - target));

        Self {
            enable_damping: true,
            damping_factor: 0.05,
            zoom_damping_factor: 0.1,

            enable_zoom: true,
            zoom_speed: 1.0,

            enable_rotate: true,
            rotate_speed: 0.1,

            enable_pan: true,
            pan_speed: 1.0,

            min_distance: 0.0,
            max_distance: f32::INFINITY,
            min_polar_angle: 0.0,
            max_polar_angle: std::f32::consts::PI,
            min_azimuth_angle: f32::NEG_INFINITY,
            max_azimuth_angle: f32::INFINITY,

            target,
            orbit_up,
            orbit_to_world,
            spherical,
            spherical_delta: Spherical::new(0.0, 0.0, 0.0),
            pan_offset: Vec3::ZERO,

            // Initialize target radius = current radius
            target_radius: spherical.radius,
        }
    }

    /// Updates the camera transform based on input.
    ///
    /// Call this once per frame in your update loop.
    ///
    /// # Arguments
    ///
    /// * `transform` - Camera's transform component to modify
    /// * `input` - Current input state
    /// * `fov` - Camera field of view in radians (for pan scaling)
    /// * `dt` - Delta time in seconds
    pub fn update(&mut self, transform: &mut Transform, input: &Input, fov: f32, dt: f32) {
        let screen_height = input.screen_size().y.max(1.0);

        // Rotation
        if self.enable_rotate && input.get_mouse_button(MouseButton::Left) {
            let mouse_delta = input.mouse_delta();
            let rotate_angle_x = 2.0 * std::f32::consts::PI * mouse_delta.x / screen_height;
            let rotate_angle_y = 2.0 * std::f32::consts::PI * mouse_delta.y / screen_height;

            self.spherical_delta.theta -= rotate_angle_x * self.rotate_speed;
            self.spherical_delta.phi -= rotate_angle_y * self.rotate_speed;
        }

        // Zoom
        let scroll = input.scroll_delta();
        if self.enable_zoom && scroll.y.is_finite() && scroll.y != 0.0 {
            let zoom_exponent = (self.zoom_speed * scroll.y.abs()).min(16.0);
            let zoom_scale = 0.95f32.powf(zoom_exponent);

            if scroll.y > 0.0 {
                self.target_radius *= zoom_scale;
            } else {
                self.target_radius /= zoom_scale;
            }

            self.target_radius = self
                .target_radius
                .clamp(self.min_distance, self.max_distance);
        }

        // Panning
        if self.enable_pan && input.get_mouse_button(MouseButton::Right) {
            let mouse_delta = input.mouse_delta();
            let position = transform.position;
            let offset_dir = position - self.target;
            let target_distance = offset_dir.length();
            let target_world_height = 2.0 * target_distance * (fov * 0.5).tan();

            let pan_x = -mouse_delta.x * (target_world_height / screen_height) * self.pan_speed;
            let pan_y = mouse_delta.y * (target_world_height / screen_height) * self.pan_speed;

            let (right, up, _) = transform.rotation_basis();
            self.pan_offset += right * pan_x + up * pan_y;
        }

        let time_scale = dt * 60.0;

        // Apply panning
        self.target += self.pan_offset;
        self.pan_offset = Vec3::ZERO;

        // Apply rotation
        self.spherical.theta += self.spherical_delta.theta * time_scale;
        self.spherical.theta = self
            .spherical
            .theta
            .clamp(self.min_azimuth_angle, self.max_azimuth_angle);
        // Discard momentum into a stop so reversing the drag responds immediately.
        if (self.spherical.theta <= self.min_azimuth_angle && self.spherical_delta.theta < 0.0)
            || (self.spherical.theta >= self.max_azimuth_angle && self.spherical_delta.theta > 0.0)
        {
            self.spherical_delta.theta = 0.0;
        }
        self.spherical.phi += self.spherical_delta.phi * time_scale;
        let requested_phi = self.spherical.phi;
        self.spherical.phi = self
            .spherical
            .phi
            .clamp(self.min_polar_angle, self.max_polar_angle);
        self.spherical.make_safe();
        if ((self.spherical.phi <= self.min_polar_angle || self.spherical.phi > requested_phi)
            && self.spherical_delta.phi < 0.0)
            || ((self.spherical.phi >= self.max_polar_angle || self.spherical.phi < requested_phi)
                && self.spherical_delta.phi > 0.0)
        {
            self.spherical_delta.phi = 0.0;
        }

        // Apply zoom
        if self.enable_damping {
            let lerp_factor = 1.0 - (1.0 - self.zoom_damping_factor).powf(time_scale);
            self.spherical.radius += (self.target_radius - self.spherical.radius) * lerp_factor;
        } else {
            self.spherical.radius = self.target_radius;
        }

        self.spherical.radius = self
            .spherical
            .radius
            .clamp(self.min_distance, self.max_distance);

        // Calculate Transform
        let sin_phi_radius = self.spherical.phi.sin() * self.spherical.radius;
        let local_offset = Vec3::new(
            sin_phi_radius * self.spherical.theta.sin(),
            self.spherical.radius * self.spherical.phi.cos(),
            sin_phi_radius * self.spherical.theta.cos(),
        );
        let offset = self.orbit_to_world * local_offset;

        transform.position = self.target + offset;
        // The spherical frame supplies a stable orientation even at a pole,
        // where a look-at cross product with the up axis becomes degenerate.
        transform.rotation = self.orbit_to_world
            * Quat::from_rotation_y(self.spherical.theta)
            * Quat::from_rotation_x(self.spherical.phi - std::f32::consts::FRAC_PI_2);

        // Rotation damping decay
        if self.enable_damping {
            let damping = (1.0 - self.damping_factor).powf(time_scale);
            self.spherical_delta.theta *= damping;
            self.spherical_delta.phi *= damping;
        } else {
            self.spherical_delta.theta = 0.0;
            self.spherical_delta.phi = 0.0;
        }
    }

    /// Sets the orbit target point.
    ///
    /// The camera will orbit around this point.
    pub fn set_target(&mut self, target: Vec3) {
        self.target = target;
    }

    /// Returns the current orbit target, including any user panning.
    #[inline]
    #[must_use]
    pub const fn target(&self) -> Vec3 {
        self.target
    }

    /// Returns the stable world-space up axis used by this Orbit frame.
    #[inline]
    #[must_use]
    pub const fn orbit_up(&self) -> Vec3 {
        self.orbit_up
    }

    /// Rotates the camera around the current target without changing the
    /// pending zoom target.
    ///
    /// This is useful for application-driven auto orbit because
    /// [`set_position`](Self::set_position) intentionally resets zoom damping.
    pub fn rotate_azimuth(&mut self, radians: f32) {
        if radians.is_finite() {
            let theta = self.spherical.theta + radians;
            self.spherical.theta =
                if self.min_azimuth_angle.is_finite() || self.max_azimuth_angle.is_finite() {
                    theta.clamp(self.min_azimuth_angle, self.max_azimuth_angle)
                } else {
                    theta.rem_euclid(std::f32::consts::TAU)
                };
        }
    }

    /// Sets the camera position directly.
    ///
    /// Updates internal spherical coordinates to match the new position
    /// while keeping the current target.
    pub fn set_position(&mut self, position: Vec3) {
        let offset = self.orbit_to_world.inverse() * (position - self.target);
        self.spherical.set_from_vec3(offset);
        self.target_radius = self.spherical.radius;
    }

    /// Atomically resets the camera position, target, and Orbit frame.
    ///
    /// Pending rotation, pan, and zoom damping are cleared. Use this when an
    /// application restores an authored camera or changes the focus target.
    pub fn sync_pose(&mut self, camera_pos: Vec3, target: Vec3, camera_up: Vec3) {
        let (orbit_up, orbit_to_world) = orbit_frame(camera_pos, target, camera_up);
        self.target = target;
        self.orbit_up = orbit_up;
        self.orbit_to_world = orbit_to_world;
        self.spherical
            .set_from_vec3(orbit_to_world.inverse() * (camera_pos - target));
        self.spherical_delta = Spherical::new(0.0, 0.0, 0.0);
        self.pan_offset = Vec3::ZERO;
        self.target_radius = self.spherical.radius;
    }

    /// Frames the camera to fit a pre-computed bounding box.
    ///
    /// Positions the camera so the entire bounding box is visible,
    /// looking at its center from an appropriate distance.
    pub fn fit(&mut self, bbox: &BoundingBox) {
        let center = bbox.center();
        let radius = bbox.size().length() * 0.5;

        self.set_target(center);
        self.set_position(center + Vec3::new(0.0, 0.0, radius * 2.5));
    }
}

fn orbit_frame(camera_pos: Vec3, target: Vec3, requested_up: Vec3) -> (Vec3, Quat) {
    const EPSILON_SQUARED: f32 = 1.0e-12;

    let offset = camera_pos - target;
    let backward = if offset.is_finite() && offset.length_squared() > EPSILON_SQUARED {
        offset.normalize()
    } else {
        Vec3::Z
    };
    let requested_up =
        if requested_up.is_finite() && requested_up.length_squared() > EPSILON_SQUARED {
            requested_up.normalize()
        } else {
            Vec3::Y
        };
    let projected_up = requested_up - backward * requested_up.dot(backward);
    let orbit_up = if projected_up.length_squared() > EPSILON_SQUARED {
        projected_up.normalize()
    } else {
        let fallback = if backward.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        (fallback - backward * fallback.dot(backward)).normalize()
    };
    let right = orbit_up.cross(backward).normalize();
    let corrected_up = backward.cross(right).normalize();
    let orbit_to_world = Quat::from_mat3(&Mat3::from_cols(right, corrected_up, backward));
    (corrected_up, orbit_to_world)
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_resources::input::ButtonState;

    fn zoomed_radius(scroll_y: f32) -> f32 {
        let mut controls = OrbitControls::new(Vec3::Z * 100.0, Vec3::ZERO);
        controls.enable_damping = false;
        let mut input = Input::new();
        input.inject_scroll(0.0, scroll_y);
        let mut transform = Transform::new();
        transform.position = Vec3::Z * 100.0;

        controls.update(&mut transform, &input, 60.0_f32.to_radians(), 1.0 / 60.0);
        transform.position.length()
    }

    #[test]
    fn wheel_zoom_respects_accumulated_scroll_magnitude() {
        assert!((zoomed_radius(1.0) - 95.0).abs() <= 1.0e-5);
        assert!((zoomed_radius(2.0) - 90.25).abs() <= 1.0e-5);
    }

    #[test]
    fn target_reports_programmatic_target_changes() {
        let mut controls = OrbitControls::new(Vec3::Z, Vec3::ZERO);
        let target = Vec3::new(1.0, 2.0, 3.0);

        controls.set_target(target);

        assert_eq!(controls.target(), target);
    }

    #[test]
    fn target_reports_user_panning() {
        let mut controls = OrbitControls::new(Vec3::Z * 10.0, Vec3::ZERO);
        controls.enable_damping = false;
        let mut input = Input::new();
        input.inject_resize(1_000, 1_000);
        input.inject_mouse_position(500.0, 500.0);
        input.start_frame();
        input.inject_mouse_position(510.0, 500.0);
        input.inject_mouse_button(MouseButton::Right, ButtonState::Pressed);
        let mut transform = Transform::new();
        transform.position = Vec3::Z * 10.0;

        controls.update(&mut transform, &input, 60.0_f32.to_radians(), 1.0 / 60.0);

        assert!(controls.target().x < 0.0);
        assert_eq!(controls.target().y.to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn programmatic_azimuth_rotation_preserves_pending_zoom_damping() {
        let mut controls = OrbitControls::new(Vec3::Z * 100.0, Vec3::ZERO);
        let mut transform = Transform::new();
        transform.position = Vec3::Z * 100.0;
        let mut wheel_input = Input::new();
        wheel_input.inject_scroll(0.0, 1.0);
        controls.update(
            &mut transform,
            &wheel_input,
            60.0_f32.to_radians(),
            1.0 / 60.0,
        );
        let first_radius = transform.position.length();

        controls.rotate_azimuth(0.1);
        controls.update(
            &mut transform,
            &Input::new(),
            60.0_f32.to_radians(),
            1.0 / 60.0,
        );

        assert!(transform.position.length() < first_radius);
    }

    #[test]
    fn authored_and_default_orbit_input_preserves_pose_and_recovers_from_polar_stops() {
        // Drive the public Input API in the same journey. Accumulate both
        // observations so a RED identifies aim and damping independently.
        fn frame(
            controls: &mut OrbitControls,
            transform: &mut Transform,
            input: &mut Input,
            cursor_y: &mut f32,
            vertical_drag: Option<f32>,
        ) {
            input.start_frame();
            input.inject_mouse_button(
                MouseButton::Left,
                if vertical_drag.is_some() {
                    ButtonState::Pressed
                } else {
                    ButtonState::Released
                },
            );
            if let Some(delta) = vertical_drag {
                *cursor_y += delta;
                input.inject_mouse_position(10_000.0, *cursor_y);
            }
            controls.update(transform, input, 60.0_f32.to_radians(), 1.0 / 60.0);
        }

        fn polar_angle(transform: &Transform, controls: &OrbitControls) -> f32 {
            let offset = (transform.position - controls.target()).normalize();
            let up = controls.orbit_up();
            offset.cross(up).length().atan2(offset.dot(up))
        }

        let position = Vec3::new(3.0, -2.0, 7.0);
        let target = Vec3::new(-1.0, 4.0, 0.5);
        let requested_up = Vec3::new(0.35, 0.8, 0.48).normalize();
        let mut transform = Transform::new();
        transform.position = position;
        transform.look_at(target, requested_up);
        let expected_rotation = transform.rotation;
        let camera_up = expected_rotation * Vec3::Y;
        let mut controls = OrbitControls::new_with_up(position, target, camera_up);

        controls.update(
            &mut transform,
            &Input::new(),
            60.0_f32.to_radians(),
            1.0 / 60.0,
        );

        assert!((transform.position - position).length() <= 1.0e-5);
        assert!(transform.rotation.dot(expected_rotation).abs() >= 1.0 - 1.0e-5);
        assert!((controls.orbit_up() - camera_up).length() <= 1.0e-5);

        let mut failures = Vec::new();
        for (label, authored, minimum, maximum) in [
            ("default", false, 0.0, std::f32::consts::PI),
            ("authored", true, 0.0, std::f32::consts::PI),
            ("polar-stop", false, 0.2, 2.8),
        ] {
            for vertical in [40.0_f32, -40.0] {
                let (start, center) = if authored {
                    (position, target)
                } else {
                    (Vec3::Z * 10.0, Vec3::ZERO)
                };
                let mut controls = if authored {
                    OrbitControls::new_with_up(start, center, camera_up)
                } else {
                    OrbitControls::new(start, center)
                };
                controls.min_polar_angle = minimum;
                controls.max_polar_angle = maximum;
                let mut transform = Transform::new();
                transform.position = start;
                transform.look_at(center, controls.orbit_up());
                let radius = start.distance(center);
                let mut input = Input::new();
                input.inject_resize(1_280, 720);
                let mut cursor_y = 10_000.0;
                input.inject_mouse_position(10_000.0, cursor_y);
                let mut minimum_aim = 1.0_f32;
                for _ in 0..240 {
                    frame(
                        &mut controls,
                        &mut transform,
                        &mut input,
                        &mut cursor_y,
                        Some(vertical),
                    );
                    assert!(transform.position.is_finite() && transform.rotation.is_finite());
                    assert!((transform.position.distance(center) - radius).abs() < 1.0e-4);
                    let direction = (center - transform.position).normalize();
                    minimum_aim =
                        minimum_aim.min((transform.rotation * Vec3::NEG_Z).dot(direction));
                }
                let at_stop = polar_angle(&transform, &controls);
                let expected_stop = if vertical > 0.0 { minimum } else { maximum };
                assert!(
                    (at_stop - expected_stop).abs() < 2.0e-5,
                    "drag did not reach {label} stop"
                );
                let stopped_position = transform.position;
                let stopped_rotation = transform.rotation;
                for _ in 0..120 {
                    frame(
                        &mut controls,
                        &mut transform,
                        &mut input,
                        &mut cursor_y,
                        None,
                    );
                    assert!(transform.position.distance(stopped_position) < 1.0e-4);
                    assert!(transform.rotation.dot(stopped_rotation).abs() > 1.0 - 1.0e-5);
                }
                frame(
                    &mut controls,
                    &mut transform,
                    &mut input,
                    &mut cursor_y,
                    Some(-vertical.signum()),
                );
                let inward_angle =
                    (polar_angle(&transform, &controls) - at_stop) * vertical.signum();
                let direction = (center - transform.position).normalize();
                minimum_aim = minimum_aim.min((transform.rotation * Vec3::NEG_Z).dot(direction));
                eprintln!(
                    "G11_ORBIT_CASE frame={label} direction={vertical} minimum_aim={minimum_aim} inward_angle={inward_angle}"
                );
                if minimum_aim <= 1.0 - 1.0e-5 {
                    failures.push(format!("orientation did not track target: {label} direction={vertical} dot={minimum_aim}"));
                }
                if inward_angle <= 2.0e-5 {
                    failures.push(format!("outward damping blocked reverse input: {label} direction={vertical} angle={inward_angle}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "G11_ORBIT_BEHAVIOR_FAILURES: {failures:?}"
        );
        eprintln!("G11_ORBIT_DONE cases=6 input_updates=2167 cpu_pose_only=true");
    }


    #[test]
    fn authored_up_avoids_a_polar_start() {
        let position = Vec3::Y * 10.0;
        let target = Vec3::ZERO;
        let camera_up = Vec3::Z;
        let mut controls = OrbitControls::new_with_up(position, target, camera_up);
        let mut transform = Transform::new();
        transform.position = position;
        transform.look_at(target, camera_up);

        controls.update(
            &mut transform,
            &Input::new(),
            60.0_f32.to_radians(),
            1.0 / 60.0,
        );

        assert!(transform.position.is_finite());
        assert!(transform.rotation.is_finite());
        assert!((controls.spherical.phi - std::f32::consts::FRAC_PI_2).abs() <= 1.0e-5);
    }

    #[test]
    fn sync_pose_clears_pending_motion_and_preserves_the_new_frame() {
        let mut controls = OrbitControls::new(Vec3::Z * 10.0, Vec3::ZERO);
        controls.spherical_delta.theta = 1.0;
        controls.spherical_delta.phi = -0.5;
        controls.pan_offset = Vec3::ONE;
        controls.target_radius = 4.0;
        let position = Vec3::new(5.0, 2.0, -3.0);
        let target = Vec3::new(1.0, 1.0, 1.0);
        let camera_up = Vec3::new(-0.1, 1.0, 0.2).normalize();

        controls.sync_pose(position, target, camera_up);

        assert_eq!(controls.target(), target);
        assert_eq!(controls.spherical_delta.radius.to_bits(), 0.0_f32.to_bits());
        assert_eq!(controls.spherical_delta.phi.to_bits(), 0.0_f32.to_bits());
        assert_eq!(controls.spherical_delta.theta.to_bits(), 0.0_f32.to_bits());
        assert_eq!(controls.pan_offset, Vec3::ZERO);
        assert_eq!(
            controls.target_radius.to_bits(),
            controls.spherical.radius.to_bits()
        );
        assert!((controls.orbit_up().dot(position - target)).abs() <= 1.0e-5);
    }
}
