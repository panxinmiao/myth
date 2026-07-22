//! Target-driven input for first-person Walk controls.
//!
//! This module deliberately owns no collision or locomotion. It converts a
//! world-space destination into the same [`WalkCommand`] consumed by direct
//! keyboard/mouse control, so point-and-go navigation cannot bypass character
//! collision, gravity, or step handling.

use std::error::Error;
use std::fmt;

use glam::{Vec2, Vec3};

use crate::{WalkCommand, WalkControlsConfig};

/// Tunables for straight-line point-and-go navigation.
#[derive(Debug, Clone, Copy)]
pub struct WalkTargetNavigatorConfig {
    /// Horizontal distance at which the target is considered reached.
    pub arrival_distance: f32,
    /// Minimum progress speed before navigation is considered blocked.
    ///
    /// Runtime comparison caps this at half the requested Walk speed so a
    /// valid deliberately slow controller is not classified as blocked.
    pub blocked_speed: f32,
    /// Continuous low-progress time required to stop a blocked request.
    pub blocked_duration: f32,
    /// Maximum automatic yaw speed in radians per second.
    pub max_turn_rate: f32,
    /// Proportional gain from yaw error to requested yaw speed.
    pub turn_gain: f32,
}

impl Default for WalkTargetNavigatorConfig {
    fn default() -> Self {
        Self {
            arrival_distance: 0.5,
            blocked_speed: 0.6,
            blocked_duration: 0.75,
            max_turn_rate: 192.0_f32.to_radians(),
            turn_gain: 5.0,
        }
    }
}

impl WalkTargetNavigatorConfig {
    fn validate(self) -> Result<Self, WalkTargetNavigatorError> {
        let valid = self.arrival_distance.is_finite()
            && self.arrival_distance > 0.0
            && self.blocked_speed.is_finite()
            && self.blocked_speed >= 0.0
            && self.blocked_duration.is_finite()
            && self.blocked_duration > 0.0
            && self.max_turn_rate.is_finite()
            && self.max_turn_rate > 0.0
            && self.turn_gain.is_finite()
            && self.turn_gain > 0.0;
        valid
            .then_some(self)
            .ok_or(WalkTargetNavigatorError::InvalidConfig)
    }
}

/// State transition produced by one target-navigation update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkTargetStatus {
    /// No target is active.
    Idle,
    /// The target remains active and the command should be applied.
    Navigating,
    /// The target entered the configured arrival radius.
    Arrived,
    /// Forward progress remained below the configured threshold.
    Blocked,
}

/// Synthetic command and target state for one display frame.
#[derive(Debug, Clone, Copy)]
pub struct WalkTargetUpdate {
    pub command: WalkCommand,
    pub status: WalkTargetStatus,
}

/// Invalid point-and-go configuration, request, or camera state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkTargetNavigatorError {
    InvalidConfig,
    InvalidTarget,
    InvalidPose,
    InvalidDeltaTime,
    /// Automatic steering cannot be represented by the controller's look mapping.
    UnsupportedLookSensitivity,
}

impl fmt::Display for WalkTargetNavigatorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidConfig => "invalid Walk target navigator configuration",
            Self::InvalidTarget => "invalid Walk target position or speed multiplier",
            Self::InvalidPose => "invalid Walk target navigator pose",
            Self::InvalidDeltaTime => "invalid Walk target navigator delta time",
            Self::UnsupportedLookSensitivity => {
                "Walk target navigation requires a finite positive look sensitivity"
            }
        })
    }
}

impl Error for WalkTargetNavigatorError {}

/// Converts one active destination into turn-and-forward Walk commands.
///
/// This is direct steering rather than pathfinding. Collision remains owned by
/// [`crate::WalkControls`], and a target behind an obstacle completes as
/// [`WalkTargetStatus::Blocked`] instead of searching around it.
#[derive(Debug, Clone)]
pub struct WalkTargetNavigator {
    config: WalkTargetNavigatorConfig,
    target: Option<Vec3>,
    speed_multiplier: f32,
    yaw_rate: f32,
    progress_window_elapsed: f32,
    progress_window_start_distance: Option<f32>,
}

impl Default for WalkTargetNavigator {
    fn default() -> Self {
        Self::new()
    }
}

impl WalkTargetNavigator {
    /// Creates a navigator with conservative desktop defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::try_with_config(WalkTargetNavigatorConfig::default())
            .expect("default WalkTargetNavigatorConfig must remain valid")
    }

    /// Creates a navigator with an explicitly validated profile.
    pub fn try_with_config(
        config: WalkTargetNavigatorConfig,
    ) -> Result<Self, WalkTargetNavigatorError> {
        Ok(Self {
            config: config.validate()?,
            target: None,
            speed_multiplier: 1.0,
            yaw_rate: 0.0,
            progress_window_elapsed: 0.0,
            progress_window_start_distance: None,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &WalkTargetNavigatorConfig {
        &self.config
    }

    #[must_use]
    pub const fn target(&self) -> Option<Vec3> {
        self.target
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.target.is_some()
    }

    /// Starts or replaces a straight-line navigation request.
    pub fn navigate_to(
        &mut self,
        target: Vec3,
        speed_multiplier: f32,
    ) -> Result<(), WalkTargetNavigatorError> {
        if !target.is_finite() || !speed_multiplier.is_finite() || speed_multiplier <= 0.0 {
            return Err(WalkTargetNavigatorError::InvalidTarget);
        }
        self.target = Some(target);
        self.speed_multiplier = speed_multiplier;
        self.yaw_rate = 0.0;
        self.progress_window_elapsed = 0.0;
        self.progress_window_start_distance = None;
        Ok(())
    }

    /// Cancels the active request and clears all progress history.
    pub fn cancel(&mut self) -> bool {
        let was_active = self.target.take().is_some();
        self.yaw_rate = 0.0;
        self.progress_window_elapsed = 0.0;
        self.progress_window_start_distance = None;
        was_active
    }

    /// Generates one display-frame command from the current Walk pose.
    pub fn update(
        &mut self,
        eye_position: Vec3,
        view_forward: Vec3,
        controls: &WalkControlsConfig,
        dt: f32,
    ) -> Result<WalkTargetUpdate, WalkTargetNavigatorError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(WalkTargetNavigatorError::InvalidDeltaTime);
        }
        let Some(target) = self.target else {
            return Ok(WalkTargetUpdate {
                command: WalkCommand::default(),
                status: WalkTargetStatus::Idle,
            });
        };
        if !eye_position.is_finite() || !view_forward.is_finite() {
            return Err(WalkTargetNavigatorError::InvalidPose);
        }
        if !controls.look_sensitivity.is_finite() || controls.look_sensitivity <= 0.0 {
            return Err(WalkTargetNavigatorError::UnsupportedLookSensitivity);
        }

        let offset = Vec2::new(target.x - eye_position.x, target.z - eye_position.z);
        let distance = offset.length();
        if !distance.is_finite() {
            return Err(WalkTargetNavigatorError::InvalidPose);
        }
        if distance <= self.config.arrival_distance {
            self.cancel();
            return Ok(WalkTargetUpdate {
                command: WalkCommand::default(),
                status: WalkTargetStatus::Arrived,
            });
        }

        let forward = Vec2::new(view_forward.x, view_forward.z)
            .try_normalize()
            .ok_or(WalkTargetNavigatorError::InvalidPose)?;
        let direction = offset / distance;
        let current_yaw = (-forward.x).atan2(-forward.y);
        let target_yaw = (-direction.x).atan2(-direction.y);
        let yaw_error = wrap_angle(target_yaw - current_yaw);
        let desired_rate = (yaw_error * self.config.turn_gain)
            .clamp(-self.config.max_turn_rate, self.config.max_turn_rate);
        if dt > 0.0 {
            let smoothing = 1.0 - (-4.0 * self.config.turn_gain * dt).exp();
            self.yaw_rate += (desired_rate - self.yaw_rate) * smoothing;
        }
        let mut yaw_step = self.yaw_rate * dt;
        if yaw_step.signum() == yaw_error.signum() && yaw_step.abs() > yaw_error.abs() {
            yaw_step = yaw_error;
        }

        let alignment = yaw_error.cos().max(0.0);
        let tracking_progress = alignment >= 0.5 && dt > 0.0;
        if tracking_progress {
            if let Some(window_start) = self.progress_window_start_distance {
                // WalkControls drops frame time beyond this fixed-step budget, so
                // it cannot fairly count toward a blocked-navigation decision.
                let max_simulated_dt = controls.fixed_dt * f32::from(controls.max_substeps);
                self.progress_window_elapsed += dt.min(max_simulated_dt);
                if self.progress_window_elapsed >= self.config.blocked_duration {
                    let progress_speed = (window_start - distance)
                        / self.progress_window_elapsed.max(f32::MIN_POSITIVE);
                    let expected_speed =
                        controls.walk_speed * self.speed_multiplier * alignment.clamp(0.0, 1.0);
                    let minimum_speed = self
                        .config
                        .blocked_speed
                        .min(expected_speed * 0.5)
                        .max(f32::EPSILON);
                    if progress_speed < minimum_speed {
                        self.cancel();
                        return Ok(WalkTargetUpdate {
                            command: WalkCommand::default(),
                            status: WalkTargetStatus::Blocked,
                        });
                    }
                    self.progress_window_elapsed = 0.0;
                    self.progress_window_start_distance = Some(distance);
                }
            } else {
                // Navigation updates precede controller movement; the first
                // aligned sample is only a baseline for the command about to run.
                self.progress_window_start_distance = Some(distance);
            }
        } else {
            self.progress_window_elapsed = 0.0;
            self.progress_window_start_distance = None;
        }

        let look_delta_x = -yaw_step / controls.look_sensitivity;
        if !look_delta_x.is_finite() {
            return Err(WalkTargetNavigatorError::UnsupportedLookSensitivity);
        }
        Ok(WalkTargetUpdate {
            command: WalkCommand {
                movement: Vec2::new(0.0, alignment),
                look_delta: Vec2::new(look_delta_x, 0.0),
                speed_multiplier: self.speed_multiplier,
                vertical_movement: 0.0,
                jump_requested: false,
            },
            status: WalkTargetStatus::Navigating,
        })
    }
}

fn wrap_angle(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[cfg(test)]
mod tests {
    use super::*;

    fn navigation_status_after_one_second(
        display_dt: f32,
        configured_speed: f32,
        actual_speed: f32,
    ) -> WalkTargetStatus {
        let mut navigator = WalkTargetNavigator::new();
        navigator.navigate_to(Vec3::NEG_Z * 10.0, 1.0).unwrap();
        let controls = WalkControlsConfig {
            walk_speed: configured_speed,
            ..WalkControlsConfig::default()
        };
        let mut eye = Vec3::ZERO;
        let mut status = WalkTargetStatus::Navigating;
        let max_simulated_dt = controls.fixed_dt * f32::from(controls.max_substeps);
        let mut simulated_elapsed = 0.0;
        while simulated_elapsed < 1.0 {
            let update = navigator
                .update(eye, Vec3::NEG_Z, &controls, display_dt)
                .unwrap();
            status = update.status;
            if status != WalkTargetStatus::Navigating {
                break;
            }
            let simulated_dt = display_dt.min(max_simulated_dt);
            eye.z -= actual_speed * simulated_dt;
            simulated_elapsed += simulated_dt;
        }
        status
    }

    #[test]
    fn navigation_outcomes_do_not_depend_on_display_rate() {
        for display_dt in [1.0, 1.0 / 60.0, 1.0 / 1_000.0] {
            assert_eq!(
                navigation_status_after_one_second(display_dt, 2.0, 0.0),
                WalkTargetStatus::Blocked
            );
            assert_eq!(
                navigation_status_after_one_second(display_dt, 0.5, 0.5),
                WalkTargetStatus::Navigating
            );
        }

        let mut low_frame_rate_navigator = WalkTargetNavigator::new();
        low_frame_rate_navigator
            .navigate_to(Vec3::NEG_Z * 10.0, 1.0)
            .unwrap();
        let controls = WalkControlsConfig::default();
        for _ in 0..5 {
            assert_eq!(
                low_frame_rate_navigator
                    .update(Vec3::ZERO, Vec3::NEG_Z, &controls, 1.0)
                    .unwrap()
                    .status,
                WalkTargetStatus::Navigating
            );
        }
        assert_eq!(
            low_frame_rate_navigator
                .update(Vec3::ZERO, Vec3::NEG_Z, &controls, 1.0)
                .unwrap()
                .status,
            WalkTargetStatus::Blocked
        );

        let mut navigator = WalkTargetNavigator::new();
        navigator.navigate_to(Vec3::X, 1.0).unwrap();
        let controls = WalkControlsConfig {
            look_sensitivity: 0.0,
            ..WalkControlsConfig::default()
        };
        assert!(matches!(
            navigator.update(Vec3::ZERO, Vec3::NEG_Z, &controls, 1.0 / 60.0),
            Err(WalkTargetNavigatorError::UnsupportedLookSensitivity)
        ));
    }
}
