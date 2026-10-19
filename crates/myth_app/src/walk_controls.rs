//! Input-aware first-person controls with optional continuous capsule collision.
//!
//! The controller owns camera-relative input, fixed-step integration and camera
//! orientation. Collision-constrained motion adds recovery, sweep-and-slide,
//! explicit step-up, grounding, gravity and jumping; free-flight motion reuses
//! the same pose and input state without querying scene geometry.

use std::error::Error;
use std::fmt;

use bitflags::bitflags;
#[cfg(feature = "3dgs-voxel")]
use glam::Affine3A;
use glam::{Quat, Vec2, Vec3};
use myth_core::Transform;
use myth_resources::input::{Input, Key};
use myth_resources::{
    CapsuleCastHit, CharacterCollisionBounds, CharacterCollisionQuery,
    CharacterCollisionQueryError, VerticalCapsule,
};
#[cfg(feature = "3dgs-voxel")]
use myth_resources::{CollisionQuery, TransformedCollision, VoxelCollisionAsset};

/// Persistent movement state exposed to applications and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkMode {
    /// Supported by a walkable surface.
    Grounded,
    /// Falling or rising without walkable support.
    Airborne,
    /// Unconstrained first-person flight without gravity or collision queries.
    FreeFlight,
    /// Collision recovery failed; motion is frozen until reset or switched to Free Flight.
    Stuck,
}

/// Active locomotion constraint for the shared first-person controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstPersonConstraint {
    /// Grounded character motion backed by a [`CharacterCollisionQuery`].
    Collision,
    /// Full three-dimensional movement without gravity or collision.
    FreeFlight,
}

/// Tunable character and input profile.
#[derive(Debug, Clone, Copy)]
pub struct WalkControlsConfig {
    /// Physical capsule. Total height is `2 * (radius + half_height)`.
    pub capsule: VerticalCapsule,
    /// Extra collision clearance added to the capsule radius.
    pub skin: f32,
    /// Camera height above the physical capsule's lowest point.
    pub eye_height: f32,
    /// Normal walking speed in world units per second.
    pub walk_speed: f32,
    /// Multiplier while either Shift key is held.
    pub sprint_multiplier: f32,
    /// Multiplier while either Control key is held.
    pub slow_multiplier: f32,
    /// Radians of yaw/pitch per relative mouse pixel.
    pub look_sensitivity: f32,
    /// Symmetric vertical look limit in radians.
    pub max_pitch: f32,
    /// Downward acceleration in world units per second squared.
    pub gravity: f32,
    /// Initial upward velocity for a jump.
    pub jump_speed: f32,
    /// Maximum downward velocity magnitude.
    pub terminal_fall_speed: f32,
    /// Exponential velocity response while grounded.
    pub ground_movement_gain: f32,
    /// Exponential velocity response while airborne.
    pub air_movement_gain: f32,
    /// Maximum obstacle height considered by the transactional step path.
    pub step_height: f32,
    /// Maximum downward distance used to retain established ground support
    /// while following slopes or steps. An airborne capsule must reach ground
    /// through its vertical sweep; its extra support probe is limited to `skin`.
    pub ground_snap: f32,
    /// Minimum upward component for a surface to count as walkable.
    pub min_ground_normal_y: f32,
    /// Physics step duration. The default matches SuperSplat's 60 Hz loop.
    pub fixed_dt: f32,
    /// Maximum physics steps consumed by one display frame.
    pub max_substeps: u8,
    /// Maximum sweep-and-slide contacts resolved in one motion.
    pub move_iterations: u8,
    /// Maximum overlap translations applied before declaring the state stuck.
    pub recovery_iterations: u8,
}

impl Default for WalkControlsConfig {
    fn default() -> Self {
        Self {
            capsule: VerticalCapsule {
                radius: 0.2,
                half_height: 0.65,
            },
            skin: 0.015,
            eye_height: 1.5,
            walk_speed: 2.0,
            sprint_multiplier: 2.0,
            slow_multiplier: 0.5,
            look_sensitivity: 0.002,
            max_pitch: 89.0_f32.to_radians(),
            gravity: 9.8,
            jump_speed: 4.0,
            terminal_fall_speed: 30.0,
            ground_movement_gain: 7.0,
            air_movement_gain: 1.0,
            step_height: 0.25,
            ground_snap: 0.2,
            min_ground_normal_y: 45.0_f32.to_radians().cos(),
            fixed_dt: 1.0 / 60.0,
            max_substeps: 10,
            move_iterations: 4,
            recovery_iterations: 4,
        }
    }
}

impl WalkControlsConfig {
    fn validate(self) -> Result<Self, WalkControlsError> {
        let finite = [
            self.capsule.radius,
            self.capsule.half_height,
            self.skin,
            self.eye_height,
            self.walk_speed,
            self.sprint_multiplier,
            self.slow_multiplier,
            self.look_sensitivity,
            self.max_pitch,
            self.gravity,
            self.jump_speed,
            self.terminal_fall_speed,
            self.ground_movement_gain,
            self.air_movement_gain,
            self.step_height,
            self.ground_snap,
            self.min_ground_normal_y,
            self.fixed_dt,
        ];
        let valid = finite.into_iter().all(f32::is_finite)
            && self.capsule.radius > 0.0
            && self.capsule.half_height >= 0.0
            && self.skin > 0.0
            && self.skin < self.capsule.radius
            && self.eye_height > 0.0
            && self.walk_speed >= 0.0
            && self.sprint_multiplier > 0.0
            && self.slow_multiplier > 0.0
            && self.look_sensitivity >= 0.0
            && self.max_pitch > 0.0
            && self.max_pitch < std::f32::consts::FRAC_PI_2
            && self.gravity >= 0.0
            && self.jump_speed >= 0.0
            && self.terminal_fall_speed > 0.0
            && self.ground_movement_gain >= 0.0
            && self.air_movement_gain >= 0.0
            && self.step_height >= self.skin
            && self.ground_snap >= self.skin
            && (0.0..=1.0).contains(&self.min_ground_normal_y)
            && self.fixed_dt > 0.0
            && (1..=32).contains(&self.max_substeps)
            && (1..=4).contains(&self.move_iterations)
            && (1..=16).contains(&self.recovery_iterations);
        valid
            .then_some(self)
            .ok_or(WalkControlsError::InvalidConfig)
    }
}

/// Bounded PlayCanvas-voxel lattice search used when entering Walk mode.
///
/// The default keeps SuperSplat's five-metre outer bound but uses a deliberately
/// conservative synchronous work budget. Callers running discovery off the UI
/// thread may opt into a larger budget explicitly.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "3dgs-voxel")]
pub struct VoxelWalkSpawnPolicy {
    /// Maximum world-space distance from the requested eye position.
    pub search_radius: f32,
    /// Maximum lattice-loop and footprint-cell iterations evaluated.
    pub max_search_samples: u32,
}

#[cfg(feature = "3dgs-voxel")]
impl Default for VoxelWalkSpawnPolicy {
    fn default() -> Self {
        Self {
            search_radius: 5.0,
            max_search_samples: 50_000,
        }
    }
}

#[cfg(feature = "3dgs-voxel")]
impl VoxelWalkSpawnPolicy {
    fn validate(self) -> Result<Self, WalkControlsError> {
        (self.search_radius.is_finite()
            && self.search_radius >= 0.0
            && self.max_search_samples != 0)
            .then_some(self)
            .ok_or(WalkControlsError::InvalidPose)
    }
}

/// One display-frame command. Movement is camera-local: X is right and Y is forward.
#[derive(Debug, Clone, Copy)]
pub struct WalkCommand {
    /// Camera-local movement intent, normalized by the controller when needed.
    pub movement: Vec2,
    /// Per-frame relative mouse motion in pixels.
    pub look_delta: Vec2,
    /// Additional multiplier applied to `walk_speed`.
    pub speed_multiplier: f32,
    /// Continuous world-up movement intent used by free flight.
    ///
    /// Collision-constrained motion ignores this axis and continues to use the
    /// edge-triggered jump request below.
    pub vertical_movement: f32,
    /// Edge-triggered jump request. It is latched until a physics step runs.
    pub jump_requested: bool,
}

impl Default for WalkCommand {
    fn default() -> Self {
        Self {
            movement: Vec2::ZERO,
            look_delta: Vec2::ZERO,
            speed_multiplier: 1.0,
            vertical_movement: 0.0,
            jump_requested: false,
        }
    }
}

impl WalkCommand {
    /// Produces the standard desktop command mapping.
    #[must_use]
    pub fn from_input(input: &Input, look_enabled: bool, config: &WalkControlsConfig) -> Self {
        if !input.is_focused() {
            return Self::default();
        }

        let axis = |positive, negative| {
            f32::from(input.get_key(positive)) - f32::from(input.get_key(negative))
        };
        let movement = Vec2::new(axis(Key::D, Key::A), axis(Key::W, Key::S));
        let sprint = input.get_key(Key::ShiftLeft) || input.get_key(Key::ShiftRight);
        let slow = input.get_key(Key::ControlLeft) || input.get_key(Key::ControlRight);
        let speed_multiplier = if sprint {
            config.sprint_multiplier
        } else if slow {
            config.slow_multiplier
        } else {
            1.0
        };

        Self {
            movement,
            look_delta: if look_enabled {
                input.relative_mouse_delta()
            } else {
                Vec2::ZERO
            },
            speed_multiplier,
            vertical_movement: axis(Key::Space, Key::Q),
            jump_requested: input.get_key_down(Key::Space),
        }
    }
}

bitflags! {
    /// Events accumulated across the fixed physics steps of one display frame.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct WalkEvents: u16 {
        /// At least one initial penetration was recovered.
        const RECOVERED = 1 << 0;
        /// An explicit step-up transaction was accepted.
        const STEPPED = 1 << 1;
        /// The controller transitioned from airborne to grounded.
        const LANDED = 1 << 2;
        /// A jump was started.
        const JUMPED = 1 << 3;
        /// Horizontal motion was projected along a blocking surface.
        const SLID = 1 << 4;
        /// Upward motion contacted a ceiling.
        const HIT_CEILING = 1 << 5;
        /// Excess display-frame time was dropped by the bounded fixed-step loop.
        const DROPPED_TIME = 1 << 6;
    }
}

/// Aggregate result for one display-frame controller update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkUpdate {
    /// Net physics displacement during this display frame.
    pub displacement: Vec3,
    /// State after the last completed fixed step.
    pub mode: WalkMode,
    /// Number of collision contacts processed across all substeps.
    pub contacts: u16,
    /// State transitions and contacts observed in this display frame.
    pub events: WalkEvents,
}

impl WalkUpdate {
    fn new(mode: WalkMode) -> Self {
        Self {
            displacement: Vec3::ZERO,
            mode,
            contacts: 0,
            events: WalkEvents::empty(),
        }
    }

    fn merge(&mut self, step: Self) {
        self.contacts = self.contacts.saturating_add(step.contacts);
        self.events |= step.events;
        self.mode = step.mode;
    }
}

#[derive(Debug, Clone, Copy)]
struct WalkSpawnState {
    position: Vec3,
    yaw: f32,
    pitch: f32,
    ground_normal: Vec3,
    constraint: FirstPersonConstraint,
}

/// A controller configuration, state, and first-person camera orientation.
#[derive(Debug, Clone)]
pub struct WalkControls {
    config: WalkControlsConfig,
    position: Vec3,
    previous_position: Vec3,
    velocity: Vec3,
    yaw: f32,
    pitch: f32,
    mode: WalkMode,
    constraint: FirstPersonConstraint,
    ground_normal: Vec3,
    accumulator: f32,
    jump_queued: bool,
    spawn: Option<WalkSpawnState>,
}

impl WalkControls {
    /// Move the controller's complete position history into a new local frame.
    /// Velocity, orientation, grounded state and accumulated simulation time are
    /// invariant. The reset/spawn destination moves with the same transaction.
    pub fn rebase_local_frame(&mut self, delta_m: Vec3) -> Result<(), WalkControlsError> {
        if !delta_m.is_finite()
            || !(self.position - delta_m).is_finite()
            || !(self.previous_position - delta_m).is_finite()
            || self
                .spawn
                .is_some_and(|spawn| !(spawn.position - delta_m).is_finite())
        {
            return Err(WalkControlsError::InvalidPose);
        }
        self.position -= delta_m;
        self.previous_position -= delta_m;
        if let Some(spawn) = &mut self.spawn {
            spawn.position -= delta_m;
        }
        Ok(())
    }
    /// Creates controls with the default parameterized character profile.
    #[must_use]
    pub fn new(eye: Vec3, target: Vec3) -> Self {
        Self::try_with_config(eye, target, WalkControlsConfig::default())
            .expect("default WalkControlsConfig must remain valid")
    }

    /// Creates unconstrained first-person controls with the initial pose as
    /// the reset destination.
    ///
    /// No collision provider or Gaussian voxel sidecar is required.
    #[must_use]
    pub fn new_free_flight(eye: Vec3, target: Vec3) -> Self {
        let mut controls = Self::new(eye, target);
        controls.commit_free_flight_spawn();
        controls
    }

    /// Creates controls with an explicitly validated profile.
    pub fn try_with_config(
        eye: Vec3,
        target: Vec3,
        config: WalkControlsConfig,
    ) -> Result<Self, WalkControlsError> {
        let config = config.validate()?;
        if !eye.is_finite() || !target.is_finite() {
            return Err(WalkControlsError::InvalidPose);
        }
        let (yaw, pitch) = view_angles(eye, target).ok_or(WalkControlsError::InvalidPose)?;
        let position = eye - Vec3::Y * eye_offset(config);
        Ok(Self {
            config,
            position,
            previous_position: position,
            velocity: Vec3::ZERO,
            yaw,
            pitch: pitch.clamp(-config.max_pitch, config.max_pitch),
            mode: WalkMode::Airborne,
            constraint: FirstPersonConstraint::Collision,
            ground_normal: Vec3::Y,
            accumulator: 0.0,
            jump_queued: false,
            spawn: None,
        })
    }

    /// Returns the active profile.
    #[must_use]
    pub const fn config(&self) -> &WalkControlsConfig {
        &self.config
    }

    /// Returns the current physics state.
    #[must_use]
    pub const fn mode(&self) -> WalkMode {
        self.mode
    }

    /// Returns whether motion is collision-constrained or free flying.
    #[must_use]
    pub const fn constraint(&self) -> FirstPersonConstraint {
        self.constraint
    }

    /// Returns the current physical capsule centre.
    #[must_use]
    pub const fn capsule_center(&self) -> Vec3 {
        self.position
    }

    /// Returns current world-space velocity.
    #[must_use]
    pub const fn velocity(&self) -> Vec3 {
        self.velocity
    }

    /// Returns the most recent walkable support normal.
    #[must_use]
    pub const fn ground_normal(&self) -> Vec3 {
        self.ground_normal
    }

    /// Returns the non-interpolated eye position.
    #[must_use]
    pub fn eye_position(&self) -> Vec3 {
        self.position + Vec3::Y * eye_offset(self.config)
    }

    /// Returns the current world-space unit view direction.
    ///
    /// This is intentionally independent of the interpolated camera transform
    /// so navigation systems can derive steering directly from controller
    /// state without reaching into its yaw/pitch representation.
    #[must_use]
    pub fn view_forward(&self) -> Vec3 {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch) * Vec3::NEG_Z
    }

    /// Conservatively bounds every capsule query a display-frame transaction
    /// may issue, without mutating controller state.
    ///
    /// Streamed providers use this bound for prefetch. The runtime still
    /// checks each actual query against the authenticated tile plan, so any
    /// future controller path that exceeds this estimate fails closed rather
    /// than querying absent pages as empty space.
    pub fn streamed_frame_bounds(
        &self,
        command: WalkCommand,
        dt: f32,
    ) -> Result<CharacterCollisionBounds, WalkControlsError> {
        let substeps = self.streamed_substep_count(command, dt)?;
        let steps = f32::from(substeps);
        let capsule = inflated_capsule(self.config);
        let horizontal_speed = Vec2::new(self.velocity.x, self.velocity.z)
            .length()
            .max(self.config.walk_speed * command.speed_multiplier);
        let vertical_speed = self
            .velocity
            .y
            .abs()
            .max(self.config.jump_speed)
            .max(self.config.terminal_fall_speed);
        let recovery_margin = capsule.radius * f32::from(self.config.recovery_iterations);
        let horizontal_reach =
            steps * (horizontal_speed * self.config.fixed_dt + capsule.radius + recovery_margin);
        let upward_reach = steps
            * (vertical_speed * self.config.fixed_dt + self.config.step_height + recovery_margin);
        let downward_reach = steps
            * (vertical_speed * self.config.fixed_dt
                + self.config.step_height
                + self.config.ground_snap
                + recovery_margin);
        let vertical_extent = capsule.radius + capsule.half_height;
        let center = self.position;
        CharacterCollisionBounds::new(
            center
                - Vec3::new(
                    capsule.radius + horizontal_reach,
                    vertical_extent + downward_reach,
                    capsule.radius + horizontal_reach,
                ),
            center
                + Vec3::new(
                    capsule.radius + horizontal_reach,
                    vertical_extent + upward_reach,
                    capsule.radius + horizontal_reach,
                ),
        )
        .map_err(WalkControlsError::from)
    }

    fn streamed_substep_count(
        &self,
        command: WalkCommand,
        dt: f32,
    ) -> Result<u8, WalkControlsError> {
        validate_command(command, dt)?;
        let max_accumulator = self.config.fixed_dt * f32::from(self.config.max_substeps);
        let mut accumulator = (self.accumulator + dt).min(max_accumulator);
        let mut substeps = 0_u8;
        while accumulator + f32::EPSILON >= self.config.fixed_dt
            && substeps < self.config.max_substeps
        {
            accumulator -= self.config.fixed_dt;
            substeps += 1;
        }
        Ok(substeps)
    }

    /// Conservatively bounds a finite clean-spawn candidate search.
    pub fn streamed_spawn_bounds(
        &self,
        candidates: &[Vec3],
        max_drop: f32,
        max_candidates: u32,
    ) -> Result<CharacterCollisionBounds, WalkControlsError> {
        if !max_drop.is_finite()
            || max_drop < 0.0
            || max_candidates == 0
            || candidates.len() > max_candidates as usize
        {
            return Err(if candidates.len() > max_candidates as usize {
                WalkControlsError::SpawnSearchBudgetExceeded
            } else {
                WalkControlsError::InvalidPose
            });
        }
        let capsule = inflated_capsule(self.config);
        let mut combined: Option<CharacterCollisionBounds> = None;
        for &eye in candidates {
            if !eye.is_finite() {
                continue;
            }
            let center = eye - Vec3::Y * eye_offset(self.config);
            let bounds = CharacterCollisionBounds::closed_vertical_capsule_sweep(
                center,
                capsule,
                Vec3::NEG_Y * max_drop,
            )?
            .expanded(contact_epsilon(capsule))?;
            combined = Some(match combined {
                Some(current) => current.union(bounds)?,
                None => bounds,
            });
        }
        combined.ok_or(WalkControlsError::NoValidSpawn)
    }

    /// Commits the first already-clean grounded spawn in a finite candidate set.
    ///
    /// Unlike the legacy resident convenience search, this streamed entry does
    /// not perform hidden depenetration. Its complete query envelope is exactly
    /// representable before any candidate is tested.
    pub fn spawn_from_clean_eye_candidates<Q: CharacterCollisionQuery + ?Sized>(
        &mut self,
        collision: &Q,
        candidates: &[Vec3],
        max_drop: f32,
        max_candidates: u32,
    ) -> Result<Vec3, WalkControlsError> {
        self.streamed_spawn_bounds(candidates, max_drop, max_candidates)?;
        let capsule = inflated_capsule(self.config);
        for &eye in candidates {
            if !eye.is_finite() {
                continue;
            }
            let center = eye - Vec3::Y * eye_offset(self.config);
            match collision.vertical_capsule_overlap(center, capsule) {
                Ok(None) => {}
                Ok(Some(_))
                | Err(
                    CharacterCollisionQueryError::InitialOverlap
                    | CharacterCollisionQueryError::Unresolvable
                    | CharacterCollisionQueryError::InvalidInput,
                ) => continue,
                Err(CharacterCollisionQueryError::Unavailable) => {
                    return Err(CharacterCollisionQueryError::Unavailable.into());
                }
            }
            let hit = match collision.vertical_capsule_cast(center, capsule, Vec3::NEG_Y * max_drop)
            {
                Ok(Some(hit)) => hit,
                Ok(None)
                | Err(
                    CharacterCollisionQueryError::InitialOverlap
                    | CharacterCollisionQueryError::Unresolvable
                    | CharacterCollisionQueryError::InvalidInput,
                ) => continue,
                Err(CharacterCollisionQueryError::Unavailable) => {
                    return Err(CharacterCollisionQueryError::Unavailable.into());
                }
            };
            if !is_walkable(hit.normal, self.config) {
                continue;
            }
            let grounded = hit.center + Vec3::Y * contact_epsilon(capsule);
            match collision.vertical_capsule_overlap(grounded, capsule) {
                Ok(None) => return Ok(self.commit_grounded_spawn(grounded, hit.normal)),
                Ok(Some(_))
                | Err(
                    CharacterCollisionQueryError::InitialOverlap
                    | CharacterCollisionQueryError::Unresolvable
                    | CharacterCollisionQueryError::InvalidInput,
                ) => {}
                Err(CharacterCollisionQueryError::Unavailable) => {
                    return Err(CharacterCollisionQueryError::Unavailable.into());
                }
            }
        }
        Err(WalkControlsError::NoValidSpawn)
    }

    /// Searches the PlayCanvas voxel lattice nearest to `origin_eye` and
    /// commits the closest fully supported capsule placement.
    ///
    /// Search offsets follow the voxel's local axes and resolution before
    /// being mapped into world space. Candidates must remain within the
    /// finite collision grid, have occupied support across the complete foot
    /// disc, fit the exact runtime capsule, and finish within the requested
    /// world-space radius. Failure leaves both controller state and any prior
    /// reset spawn unchanged.
    #[cfg(feature = "3dgs-voxel")]
    pub fn spawn_near_voxel(
        &mut self,
        collision: &TransformedCollision<'_, VoxelCollisionAsset>,
        origin_eye: Vec3,
        policy: VoxelWalkSpawnPolicy,
    ) -> Result<Vec3, WalkControlsError> {
        let policy = policy.validate()?;
        if !origin_eye.is_finite() {
            return Err(WalkControlsError::InvalidPose);
        }
        let Some((position, ground_normal)) =
            find_nearby_voxel_spawn(collision, origin_eye, self.config, policy)?
        else {
            return Err(WalkControlsError::NoValidSpawn);
        };
        Ok(self.commit_grounded_spawn(position, ground_normal))
    }

    /// Restores the last successfully committed spawn pose.
    ///
    /// This is a transactional restore rather than a new collision search.
    /// Position and view orientation return to the captured pose, while all
    /// accumulated motion, interpolation time, and queued jump state are
    /// cleared. Returns the restored eye position, or `None` before the first
    /// successful spawn.
    pub fn reset_to_spawn(&mut self) -> Option<Vec3> {
        let spawn = self.spawn?;
        self.position = spawn.position;
        self.previous_position = spawn.position;
        self.velocity = Vec3::ZERO;
        self.yaw = spawn.yaw;
        self.pitch = spawn.pitch;
        self.constraint = spawn.constraint;
        self.mode = match spawn.constraint {
            FirstPersonConstraint::Collision => WalkMode::Grounded,
            FirstPersonConstraint::FreeFlight => WalkMode::FreeFlight,
        };
        self.ground_normal = spawn.ground_normal;
        self.accumulator = 0.0;
        self.jump_queued = false;
        Some(self.eye_position())
    }

    /// Returns whether the saved reset pose was validated by collision data.
    ///
    /// Applications use this provenance when replacing or removing the
    /// collision authority. A temporary no-clip controller remains in Free
    /// Flight while deliberately retaining its collision-validated reset pose.
    #[must_use]
    pub const fn has_collision_spawn(&self) -> bool {
        matches!(
            self.spawn,
            Some(WalkSpawnState {
                constraint: FirstPersonConstraint::Collision,
                ..
            })
        )
    }

    /// Restores the last spawn only when it was collision-validated.
    ///
    /// This is the deterministic recovery path exposed beside temporary
    /// no-clip: a free-flight-only controller has no safe collision spawn and
    /// therefore returns `None` without changing state.
    pub fn reset_to_collision_spawn(&mut self) -> Option<Vec3> {
        if self.spawn?.constraint != FirstPersonConstraint::Collision {
            return None;
        }
        self.reset_to_spawn()
    }

    /// Enters unconstrained flight at the current pose without replacing the
    /// last reset spawn.
    ///
    /// This transition is always safe and may be used to escape a collision
    /// state that cannot make progress. Momentum and fixed-step debt are
    /// cleared so the previous grounded or falling state cannot leak into
    /// flight.
    pub fn enter_free_flight(&mut self) {
        if self.constraint == FirstPersonConstraint::FreeFlight && self.mode == WalkMode::FreeFlight
        {
            return;
        }
        self.constraint = FirstPersonConstraint::FreeFlight;
        self.mode = WalkMode::FreeFlight;
        self.previous_position = self.position;
        self.velocity = Vec3::ZERO;
        self.ground_normal = Vec3::Y;
        self.accumulator = 0.0;
        self.jump_queued = false;
    }

    /// Captures the current pose as a free-flight reset spawn.
    ///
    /// Applications use this when entering first person without a collision
    /// sidecar. Temporary no-clip from a collision spawn should call
    /// [`Self::enter_free_flight`] instead so Reset keeps its safe grounded
    /// destination.
    pub fn commit_free_flight_spawn(&mut self) -> Vec3 {
        self.enter_free_flight();
        self.spawn = Some(WalkSpawnState {
            position: self.position,
            yaw: self.yaw,
            pitch: self.pitch,
            ground_normal: Vec3::Y,
            constraint: FirstPersonConstraint::FreeFlight,
        });
        self.eye_position()
    }

    /// Enables collision only when the current capsule is already clean.
    ///
    /// A failed overlap check leaves the complete free-flight state unchanged;
    /// the controller never teleports, performs hidden recovery, or enters
    /// [`WalkMode::Stuck`] while changing constraints. On success the capsule
    /// starts airborne with zero velocity and normal grounding takes over on
    /// the next collision-constrained step.
    pub fn try_enable_collision<Q: CharacterCollisionQuery + ?Sized>(
        &mut self,
        collision: &Q,
    ) -> Result<bool, WalkControlsError> {
        if self.constraint == FirstPersonConstraint::Collision {
            return Ok(true);
        }
        let capsule = inflated_capsule(self.config);
        if collision
            .vertical_capsule_overlap(self.position, capsule)?
            .is_some()
        {
            return Ok(false);
        }
        self.constraint = FirstPersonConstraint::Collision;
        self.mode = WalkMode::Airborne;
        self.previous_position = self.position;
        self.velocity = Vec3::ZERO;
        self.ground_normal = Vec3::Y;
        self.accumulator = 0.0;
        self.jump_queued = false;
        Ok(true)
    }

    /// Attempts ordered eye-position candidates and commits the first recoverable grounded spawn.
    ///
    /// Candidate generation remains an application/asset policy. This method
    /// never performs a hidden global search and reports failure explicitly.
    pub fn spawn_from_eye_candidates<Q, I>(
        &mut self,
        collision: &Q,
        candidates: I,
        max_drop: f32,
    ) -> Result<Vec3, WalkControlsError>
    where
        Q: CharacterCollisionQuery + ?Sized,
        I: IntoIterator<Item = Vec3>,
    {
        if !max_drop.is_finite() || max_drop < 0.0 {
            return Err(WalkControlsError::InvalidPose);
        }
        let capsule = inflated_capsule(self.config);
        for eye in candidates {
            if !eye.is_finite() {
                continue;
            }
            let initial = eye - Vec3::Y * eye_offset(self.config);
            let mut recovery_budget = RecoveryBudget::Unlimited;
            let (recovered, _) = match recover_position(
                collision,
                initial,
                capsule,
                self.config.recovery_iterations,
                &mut recovery_budget,
            ) {
                Ok(recovered) => recovered,
                Err(WalkControlsError::Collision(CharacterCollisionQueryError::Unavailable)) => {
                    return Err(WalkControlsError::Collision(
                        CharacterCollisionQueryError::Unavailable,
                    ));
                }
                Err(_) => continue,
            };
            let down = Vec3::NEG_Y * max_drop;
            let hit = match collision.vertical_capsule_cast(recovered, capsule, down) {
                Ok(Some(hit)) => hit,
                Err(CharacterCollisionQueryError::Unavailable) => {
                    return Err(WalkControlsError::Collision(
                        CharacterCollisionQueryError::Unavailable,
                    ));
                }
                Ok(None) | Err(_) => continue,
            };
            if !is_walkable(hit.normal, self.config) {
                continue;
            }
            let grounded = hit.center + Vec3::Y * contact_epsilon(capsule);
            if collision
                .vertical_capsule_overlap(grounded, capsule)?
                .is_some()
            {
                continue;
            }

            return Ok(self.commit_grounded_spawn(grounded, hit.normal));
        }
        Err(WalkControlsError::NoValidSpawn)
    }

    /// Updates collision-constrained input, physics, and the camera transform.
    pub fn update<Q: CharacterCollisionQuery + ?Sized>(
        &mut self,
        camera: &mut Transform,
        input: &Input,
        collision: &Q,
        look_enabled: bool,
        dt: f32,
    ) -> Result<WalkUpdate, WalkControlsError> {
        let command = WalkCommand::from_input(input, look_enabled, &self.config);
        let result = self.advance_colliding(collision, command, dt);
        self.apply_camera(camera);
        result
    }

    /// Updates free-flight input and the camera transform without a collision query.
    pub fn update_free_flight(
        &mut self,
        camera: &mut Transform,
        input: &Input,
        look_enabled: bool,
        dt: f32,
    ) -> Result<WalkUpdate, WalkControlsError> {
        let command = WalkCommand::from_input(input, look_enabled, &self.config);
        let result = self.advance_free_flight(command, dt);
        self.apply_camera(camera);
        result
    }

    /// Advances collision-constrained motion without depending on platform
    /// input or a camera component.
    ///
    /// This retains the original Walk API while the same controller can now be
    /// switched explicitly to free flight.
    pub fn advance<Q: CharacterCollisionQuery + ?Sized>(
        &mut self,
        collision: &Q,
        command: WalkCommand,
        dt: f32,
    ) -> Result<WalkUpdate, WalkControlsError> {
        self.advance_colliding(collision, command, dt)
    }

    /// Advances collision-constrained motion.
    pub fn advance_colliding<Q: CharacterCollisionQuery + ?Sized>(
        &mut self,
        collision: &Q,
        command: WalkCommand,
        dt: f32,
    ) -> Result<WalkUpdate, WalkControlsError> {
        if self.constraint != FirstPersonConstraint::Collision {
            return Err(WalkControlsError::ConstraintMismatch);
        }
        let mut recovery_budget = RecoveryBudget::Unlimited;
        self.advance_with(command, dt, |controls, step_command| {
            controls.fixed_step(collision, step_command, &mut recovery_budget)
        })
    }

    /// Advances collision-constrained motion while treating incomplete
    /// streamed coverage as a temporary hold rather than poisoned controller
    /// state.
    ///
    /// The regular [`Self::advance_colliding`] contract remains strict for
    /// resident providers. Stream managers use this entry point only with an
    /// immutable coverage snapshot. If that snapshot reports
    /// [`CharacterCollisionQueryError::Unavailable`], every byte of motion
    /// state and view orientation is restored and the caller receives an
    /// explicit `Pending` result; missing pages are never interpreted as air.
    pub fn advance_streamed<Q: CharacterCollisionQuery + ?Sized>(
        &mut self,
        collision: &Q,
        command: WalkCommand,
        dt: f32,
    ) -> Result<StreamedWalkAdvance, WalkControlsError> {
        if self.constraint != FirstPersonConstraint::Collision {
            return Err(WalkControlsError::ConstraintMismatch);
        }
        let substeps = self.streamed_substep_count(command, dt)?;
        let capsule = inflated_capsule(self.config);
        let mut recovery_budget = RecoveryBudget::Limited {
            remaining: f32::from(substeps)
                * capsule.radius
                * f32::from(self.config.recovery_iterations),
        };
        let before = self.clone();
        match self.advance_with(command, dt, |controls, step_command| {
            controls.fixed_step(collision, step_command, &mut recovery_budget)
        }) {
            Ok(update) => Ok(StreamedWalkAdvance::Ready(update)),
            Err(WalkControlsError::Collision(CharacterCollisionQueryError::Unavailable)) => {
                *self = before;
                Ok(StreamedWalkAdvance::Pending)
            }
            Err(error) => {
                *self = before;
                Err(error)
            }
        }
    }

    /// Advances unconstrained three-dimensional first-person motion.
    pub fn advance_free_flight(
        &mut self,
        command: WalkCommand,
        dt: f32,
    ) -> Result<WalkUpdate, WalkControlsError> {
        if self.constraint != FirstPersonConstraint::FreeFlight {
            return Err(WalkControlsError::ConstraintMismatch);
        }
        self.advance_with(command, dt, |controls, step_command| {
            Ok(controls.fixed_step_free_flight(step_command))
        })
    }

    fn advance_with(
        &mut self,
        command: WalkCommand,
        dt: f32,
        mut fixed_step: impl FnMut(&mut Self, WalkCommand) -> Result<WalkUpdate, WalkControlsError>,
    ) -> Result<WalkUpdate, WalkControlsError> {
        validate_command(command, dt)?;
        self.yaw = wrap_angle(self.yaw - command.look_delta.x * self.config.look_sensitivity);
        self.pitch = (self.pitch - command.look_delta.y * self.config.look_sensitivity)
            .clamp(-self.config.max_pitch, self.config.max_pitch);
        if self.mode == WalkMode::Stuck {
            self.previous_position = self.position;
            self.velocity = Vec3::ZERO;
            self.accumulator = 0.0;
            self.jump_queued = false;
            return Ok(WalkUpdate::new(WalkMode::Stuck));
        }
        self.jump_queued |= command.jump_requested;

        let frame_start = self.position;
        let max_accumulator = self.config.fixed_dt * f32::from(self.config.max_substeps);
        let requested_accumulator = self.accumulator + dt;
        self.accumulator = requested_accumulator.min(max_accumulator);
        let mut result = WalkUpdate::new(self.mode);
        if requested_accumulator > max_accumulator {
            result.events.insert(WalkEvents::DROPPED_TIME);
        }

        let mut substeps = 0u8;
        while self.accumulator + f32::EPSILON >= self.config.fixed_dt
            && substeps < self.config.max_substeps
        {
            let tick_start = self.position;
            self.previous_position = tick_start;
            match fixed_step(self, command) {
                Ok(step) => result.merge(step),
                Err(error) => {
                    self.position = tick_start;
                    self.previous_position = tick_start;
                    self.velocity = Vec3::ZERO;
                    self.mode = WalkMode::Stuck;
                    self.accumulator = 0.0;
                    return Err(error);
                }
            }
            self.accumulator = (self.accumulator - self.config.fixed_dt).max(0.0);
            substeps += 1;
        }

        result.displacement = self.position - frame_start;
        result.mode = self.mode;
        Ok(result)
    }

    /// Writes the interpolated first-person pose into a root/world-space camera transform.
    pub fn apply_camera(&self, camera: &mut Transform) {
        let alpha = (self.accumulator / self.config.fixed_dt).clamp(0.0, 1.0);
        // The weighted-sum form of lerp can move an idle camera by an ULP as
        // alpha changes. Difference interpolation preserves a resting pose,
        // which is also necessary for stationary temporal reconstruction.
        let center = self.previous_position + (self.position - self.previous_position) * alpha;
        camera.position = center + Vec3::Y * eye_offset(self.config);
        camera.rotation = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        camera.mark_dirty();
    }

    fn commit_grounded_spawn(&mut self, position: Vec3, ground_normal: Vec3) -> Vec3 {
        self.position = position;
        self.previous_position = position;
        self.velocity = Vec3::ZERO;
        self.mode = WalkMode::Grounded;
        self.constraint = FirstPersonConstraint::Collision;
        self.ground_normal = ground_normal;
        self.accumulator = 0.0;
        self.jump_queued = false;
        self.spawn = Some(WalkSpawnState {
            position,
            yaw: self.yaw,
            pitch: self.pitch,
            ground_normal,
            constraint: FirstPersonConstraint::Collision,
        });
        self.eye_position()
    }

    fn fixed_step_free_flight(&mut self, command: WalkCommand) -> WalkUpdate {
        let mut update = WalkUpdate::new(WalkMode::FreeFlight);
        let movement = command.movement.clamp_length_max(1.0);
        let forward = self.view_forward();
        let right = Quat::from_rotation_y(self.yaw) * Vec3::X;
        let mut direction = right * movement.x
            + forward * movement.y
            + Vec3::Y * command.vertical_movement.clamp(-1.0, 1.0);
        direction = direction.clamp_length_max(1.0);
        let desired = direction * self.config.walk_speed * command.speed_multiplier;
        let response = 1.0 - (-self.config.ground_movement_gain * self.config.fixed_dt).exp();
        self.velocity += (desired - self.velocity) * response;
        let displacement = self.velocity * self.config.fixed_dt;
        self.position += displacement;
        self.mode = WalkMode::FreeFlight;
        self.ground_normal = Vec3::Y;
        self.jump_queued = false;
        update.displacement = displacement;
        update
    }

    fn fixed_step<Q: CharacterCollisionQuery + ?Sized>(
        &mut self,
        collision: &Q,
        command: WalkCommand,
        recovery_budget: &mut RecoveryBudget,
    ) -> Result<WalkUpdate, WalkControlsError> {
        let mut update = WalkUpdate::new(self.mode);
        let capsule = inflated_capsule(self.config);
        let (mut position, recovery_count) = recover_position(
            collision,
            self.position,
            capsule,
            self.config.recovery_iterations,
            recovery_budget,
        )?;
        let clean_tick_start = position;
        if recovery_count != 0 {
            update.events.insert(WalkEvents::RECOVERED);
        }
        update.contacts = u16::from(recovery_count);

        let was_grounded = self.mode == WalkMode::Grounded;
        let mut velocity = self.velocity;
        let mut mode = self.mode;
        let mut ground_normal = self.ground_normal;
        let movement = command.movement.clamp_length_max(1.0);
        let rotation = Quat::from_rotation_y(self.yaw);
        let forward = rotation * Vec3::NEG_Z;
        let right = rotation * Vec3::X;
        let desired = (right * movement.x + forward * movement.y)
            * self.config.walk_speed
            * command.speed_multiplier;
        let gain = if was_grounded {
            self.config.ground_movement_gain
        } else {
            self.config.air_movement_gain
        };
        let response = 1.0 - (-gain * self.config.fixed_dt).exp();
        velocity.x += (desired.x - velocity.x) * response;
        velocity.z += (desired.z - velocity.z) * response;

        let jump_requested = self.jump_queued;
        self.jump_queued = false;
        let jumping = jump_requested && was_grounded;
        if jumping {
            velocity.y = self.config.jump_speed;
            mode = WalkMode::Airborne;
            update.events.insert(WalkEvents::JUMPED);
        } else if was_grounded {
            velocity.y = velocity.y.min(0.0);
        } else {
            velocity.y = (velocity.y - self.config.gravity * self.config.fixed_dt)
                .max(-self.config.terminal_fall_speed);
        }

        let horizontal = Vec3::new(velocity.x, 0.0, velocity.z) * self.config.fixed_dt;
        let horizontal_start = position;
        let direct = sweep_and_slide(
            collision,
            horizontal_start,
            capsule,
            horizontal,
            self.config.move_iterations,
            self.config.recovery_iterations,
            recovery_budget,
        )?;
        let mut horizontal_result = direct;
        if direct.recovered {
            update.events.insert(WalkEvents::RECOVERED);
        }
        if was_grounded
            && !jumping
            && horizontal.length_squared() > movement_epsilon(self.config).powi(2)
            && direct.first_hit.is_some_and(|hit| {
                horizontal_contact_blocks_progress(
                    horizontal_start,
                    horizontal,
                    direct.position,
                    hit,
                    self.config,
                )
            })
            && let Some(step) = try_step(
                collision,
                horizontal_start,
                capsule,
                horizontal,
                direct.position,
                self.config,
                recovery_budget,
            )?
        {
            horizontal_result.position = step.position;
            horizontal_result.contacts = horizontal_result.contacts.saturating_add(step.contacts);
            horizontal_result.normal_count = 0;
            horizontal_result.blocked = false;
            horizontal_result.recovered |= step.recovered;
            mode = WalkMode::Grounded;
            ground_normal = step.ground_normal;
            velocity.y = 0.0;
            update.events.insert(WalkEvents::STEPPED);
        }
        position = horizontal_result.position;
        update.contacts = update
            .contacts
            .saturating_add(u16::from(horizontal_result.contacts));
        if horizontal_result.recovered {
            update.events.insert(WalkEvents::RECOVERED);
        }
        if horizontal_result.normal_count != 0 {
            update.events.insert(WalkEvents::SLID);
        }
        project_horizontal_velocity(
            &mut velocity,
            &horizontal_result.normals[..horizontal_result.normal_count],
            self.config,
        );
        if horizontal_result.blocked && horizontal_result.normal_count == 0 {
            velocity.x = 0.0;
            velocity.z = 0.0;
        }

        let vertical = Vec3::Y * velocity.y * self.config.fixed_dt;
        let mut has_walkable_support = false;
        let vertical_result = sweep_and_slide(
            collision,
            position,
            capsule,
            vertical,
            self.config.move_iterations,
            self.config.recovery_iterations,
            recovery_budget,
        )?;
        position = vertical_result.position;
        update.contacts = update
            .contacts
            .saturating_add(u16::from(vertical_result.contacts));
        if vertical_result.recovered {
            update.events.insert(WalkEvents::RECOVERED);
        }
        for &normal in &vertical_result.normals[..vertical_result.normal_count] {
            if velocity.y < 0.0 && is_walkable(normal, self.config) {
                velocity.y = 0.0;
                mode = WalkMode::Grounded;
                ground_normal = normal;
                has_walkable_support = true;
            } else if velocity.y > 0.0 && normal.y < -self.config.min_ground_normal_y {
                velocity.y = 0.0;
                update.events.insert(WalkEvents::HIT_CEILING);
            }
        }
        if vertical_result.blocked {
            if velocity.y > 0.0 {
                update.events.insert(WalkEvents::HIT_CEILING);
            }
            velocity.y = 0.0;
        }

        if !jumping && velocity.y <= 0.0 {
            // Snap follows nearby ground after support has been established.
            // Applying that whole range while falling skips the last part of
            // the descent and reports LANDED before the vertical sweep touches.
            let snap_distance = if was_grounded || has_walkable_support {
                self.config.ground_snap
            } else {
                self.config.skin
            };
            let down = Vec3::NEG_Y * snap_distance;
            match cast_with_recovery(
                collision,
                position,
                capsule,
                down,
                self.config.recovery_iterations,
                recovery_budget,
            )? {
                MotionCast::Complete {
                    origin,
                    hit,
                    recoveries,
                } => {
                    position = origin;
                    update.contacts = update.contacts.saturating_add(u16::from(recoveries));
                    if recoveries != 0 {
                        update.events.insert(WalkEvents::RECOVERED);
                    }
                    if let Some(hit) = hit
                        && is_walkable(hit.normal, self.config)
                    {
                        // Ground clearance follows world up. Repeated normal-
                        // directed nudges drift sideways on a rotated floor.
                        let candidate = hit.center + Vec3::Y * contact_epsilon(capsule);
                        if let Some((grounded, recoveries)) = settle_motion_position(
                            collision,
                            candidate,
                            capsule,
                            self.config.recovery_iterations,
                            recovery_budget,
                        )? {
                            position = grounded;
                            velocity.y = 0.0;
                            mode = WalkMode::Grounded;
                            ground_normal = hit.normal;
                            has_walkable_support = true;
                            update.contacts = update
                                .contacts
                                .saturating_add(u16::from(recoveries).saturating_add(1));
                            if recoveries != 0 {
                                update.events.insert(WalkEvents::RECOVERED);
                            }
                        }
                    }
                }
                MotionCast::Blocked => {
                    // The pre-snap position remains the last-known-clean state.
                    // Preserve established support for this tick rather than
                    // turning a local numerical ambiguity into mode failure.
                    has_walkable_support |= was_grounded;
                }
            }
        }
        if jumping || velocity.y > 0.0 || !has_walkable_support {
            mode = WalkMode::Airborne;
        }

        // The whole tick is committed only from a clean final pose. A locally
        // irresolvable tentative state rolls back to the clean entry pose and
        // becomes blocked motion; invalid input and genuinely unresolvable
        // entry state still surface as errors before this point.
        if let Some((settled, recoveries)) = settle_motion_position(
            collision,
            position,
            capsule,
            self.config.recovery_iterations,
            recovery_budget,
        )? {
            position = settled;
            update.contacts = update.contacts.saturating_add(u16::from(recoveries));
            if recoveries != 0 {
                update.events.insert(WalkEvents::RECOVERED);
            }
        } else {
            position = clean_tick_start;
            velocity = Vec3::ZERO;
            mode = self.mode;
            ground_normal = self.ground_normal;
            update.events.remove(
                WalkEvents::STEPPED
                    | WalkEvents::LANDED
                    | WalkEvents::JUMPED
                    | WalkEvents::SLID
                    | WalkEvents::HIT_CEILING,
            );
        }

        if !was_grounded && mode == WalkMode::Grounded {
            update.events.insert(WalkEvents::LANDED);
        }
        self.position = position;
        self.velocity = velocity;
        self.mode = mode;
        self.ground_normal = ground_normal;
        update.mode = mode;
        Ok(update)
    }
}

/// Controller validation or collision failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkControlsError {
    /// The supplied profile violates controller invariants.
    InvalidConfig,
    /// Camera pose, command, time, or spawn distance was invalid.
    InvalidPose,
    /// The selected advance path does not match the active locomotion constraint.
    ConstraintMismatch,
    /// No ordered spawn candidate could be accepted and grounded.
    NoValidSpawn,
    /// The bounded voxel-lattice search exhausted its work allowance.
    SpawnSearchBudgetExceeded,
    /// Recovery remained penetrating after the configured iteration bound.
    RecoveryExhausted,
    /// The collision provider rejected or could not resolve a query.
    Collision(CharacterCollisionQueryError),
}

/// Result of one collision-stream-aware Walk transaction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StreamedWalkAdvance {
    /// Complete query coverage was pinned and motion committed normally.
    Ready(WalkUpdate),
    /// Required collision coverage was unavailable and no state was changed.
    Pending,
}

impl fmt::Display for WalkControlsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidConfig => "invalid Walk controls configuration",
            Self::InvalidPose => "invalid Walk pose, command, or delta time",
            Self::ConstraintMismatch => {
                "first-person locomotion constraint does not match the requested advance path"
            }
            Self::NoValidSpawn => "no Walk spawn candidate could be accepted and grounded",
            Self::SpawnSearchBudgetExceeded => "Walk voxel spawn search budget was exhausted",
            Self::RecoveryExhausted => "Walk collision recovery exhausted its iteration bound",
            Self::Collision(_) => "Walk collision query failed",
        })?;
        if let Self::Collision(error) = self {
            write!(formatter, ": {error}")?;
        }
        Ok(())
    }
}

impl Error for WalkControlsError {}

impl From<CharacterCollisionQueryError> for WalkControlsError {
    fn from(error: CharacterCollisionQueryError) -> Self {
        Self::Collision(error)
    }
}

#[derive(Debug, Clone, Copy)]
struct SweepResult {
    position: Vec3,
    first_hit: Option<CapsuleCastHit>,
    normals: [Vec3; 4],
    normal_count: usize,
    contacts: u8,
    recovered: bool,
    blocked: bool,
}

#[derive(Debug, Clone, Copy)]
struct StepResult {
    position: Vec3,
    ground_normal: Vec3,
    contacts: u8,
    recovered: bool,
}

fn inflated_capsule(config: WalkControlsConfig) -> VerticalCapsule {
    VerticalCapsule {
        radius: config.capsule.radius + config.skin,
        half_height: config.capsule.half_height,
    }
}

fn eye_offset(config: WalkControlsConfig) -> f32 {
    config.eye_height - (config.capsule.radius + config.capsule.half_height)
}

#[derive(Debug, Clone, Copy)]
#[cfg(feature = "3dgs-voxel")]
struct SpawnSearchBudget {
    remaining: u32,
}

#[cfg(feature = "3dgs-voxel")]
impl SpawnSearchBudget {
    fn consume(&mut self) -> Result<(), WalkControlsError> {
        if self.remaining == 0 {
            return Err(WalkControlsError::SpawnSearchBudgetExceeded);
        }
        self.remaining -= 1;
        Ok(())
    }
}

#[cfg(feature = "3dgs-voxel")]
struct VoxelSpawnSearchContext<'query, 'asset> {
    collision: &'query TransformedCollision<'asset, VoxelCollisionAsset>,
    local_to_world: Affine3A,
    world_to_local: Affine3A,
    local_down: Vec3,
    origin_eye: Vec3,
    config: WalkControlsConfig,
    search_radius: f32,
    scale: f32,
    resolution: f32,
    support_tolerance: f32,
    physical_radius_local: f32,
    footprint_cells: i32,
}

#[cfg(feature = "3dgs-voxel")]
fn find_nearby_voxel_spawn(
    collision: &TransformedCollision<'_, VoxelCollisionAsset>,
    origin_eye: Vec3,
    config: WalkControlsConfig,
    policy: VoxelWalkSpawnPolicy,
) -> Result<Option<(Vec3, Vec3)>, WalkControlsError> {
    let local_to_world = collision.local_to_world();
    let world_to_local = local_to_world.inverse();
    let scale = local_to_world.transform_vector3(Vec3::X).length();
    if !scale.is_finite() || scale <= f32::EPSILON {
        return Err(WalkControlsError::InvalidPose);
    }

    let resolution = collision.local_query().descriptor().voxel_resolution;
    let world_resolution = resolution * scale;
    if !world_resolution.is_finite() || world_resolution <= 0.0 {
        return Err(WalkControlsError::InvalidPose);
    }
    let max_cells_f32 = (policy.search_radius / world_resolution).ceil();
    if !max_cells_f32.is_finite() || max_cells_f32 > i32::MAX as f32 {
        return Err(WalkControlsError::SpawnSearchBudgetExceeded);
    }
    let max_cells = max_cells_f32 as i32;

    let physical_radius_local = config.capsule.radius / scale;
    let footprint_cells_f32 = (physical_radius_local / resolution).ceil();
    if !footprint_cells_f32.is_finite() || footprint_cells_f32 > i32::MAX as f32 {
        return Err(WalkControlsError::SpawnSearchBudgetExceeded);
    }
    let footprint_cells = footprint_cells_f32 as i32;
    let local_down = world_to_local
        .transform_vector3(Vec3::NEG_Y)
        .try_normalize()
        .ok_or(WalkControlsError::InvalidPose)?;
    let origin_eye_local = world_to_local.transform_point3(origin_eye);
    let grid = collision.local_query().descriptor().grid_bounds;
    let search_radius_local = f64::from(policy.search_radius) / f64::from(scale);
    if point_bounds_distance_squared(origin_eye_local, grid)
        > search_radius_local * search_radius_local
    {
        return Ok(None);
    }
    let mut axis_ranges = [(0, 0); 3];
    for (axis, range) in axis_ranges.iter_mut().enumerate() {
        let Some(valid_range) = lattice_axis_range(
            origin_eye_local[axis],
            grid.min[axis],
            grid.max[axis],
            resolution,
            max_cells,
        ) else {
            return Ok(None);
        };
        *range = valid_range;
    }
    let max_shell = axis_ranges.iter().fold(0_i32, |maximum, &(lower, upper)| {
        maximum.max(lower.abs()).max(upper.abs())
    });
    let inflated = inflated_capsule(config);
    let local_extent = world_to_local
        .transform_vector3(Vec3::Y * inflated.half_height)
        .abs()
        + Vec3::splat(inflated.radius / scale);
    let grid_size = grid.size();
    if (0..3).any(|axis| 2.0 * f64::from(local_extent[axis]) > f64::from(grid_size[axis])) {
        return Ok(None);
    }
    let support_tolerance = config.ground_snap.max(world_resolution);
    let mut budget = SpawnSearchBudget {
        remaining: policy.max_search_samples,
    };
    let radius_squared = f64::from(policy.search_radius).powi(2);
    let step_squared = f64::from(world_resolution).powi(2);
    let mut best: Option<(f64, Vec3, Vec3)> = None;
    let context = VoxelSpawnSearchContext {
        collision,
        local_to_world,
        world_to_local,
        local_down,
        origin_eye,
        config,
        search_radius: policy.search_radius,
        scale,
        resolution,
        support_tolerance,
        physical_radius_local,
        footprint_cells,
    };

    'shells: for shell in 0..=max_shell {
        let shell_distance = f64::from(shell) * f64::from(world_resolution);
        if best.is_some_and(|(distance_squared, _, _)| {
            shell_distance * shell_distance >= distance_squared
        }) {
            break;
        }

        let mut shell_ranges = [(0, 0); 3];
        for (axis, range) in shell_ranges.iter_mut().enumerate() {
            range.0 = (-shell).max(axis_ranges[axis].0);
            range.1 = shell.min(axis_ranges[axis].1);
            if range.0 > range.1 {
                continue 'shells;
            }
        }
        for dy in shell_ranges[1].0..=shell_ranges[1].1 {
            for dz in shell_ranges[2].0..=shell_ranges[2].1 {
                for dx in shell_ranges[0].0..=shell_ranges[0].1 {
                    budget.consume()?;
                    if dx.abs() < shell && dy.abs() < shell && dz.abs() < shell {
                        continue;
                    }

                    let delta = [f64::from(dx), f64::from(dy), f64::from(dz)];
                    let candidate_distance_squared =
                        delta.into_iter().map(|value| value * value).sum::<f64>() * step_squared;
                    if candidate_distance_squared > radius_squared
                        || best.is_some_and(|(best_distance_squared, _, _)| {
                            candidate_distance_squared >= best_distance_squared
                        })
                    {
                        continue;
                    }

                    let candidate_eye_local =
                        origin_eye_local + Vec3::new(dx as f32, dy as f32, dz as f32) * resolution;
                    let Some((position, normal)) =
                        context.validate_candidate(candidate_eye_local, &mut budget)?
                    else {
                        continue;
                    };
                    best = Some((candidate_distance_squared, position, normal));
                }
            }
        }
    }

    Ok(best.map(|(_, position, normal)| (position, normal)))
}

#[cfg(feature = "3dgs-voxel")]
impl VoxelSpawnSearchContext<'_, '_> {
    fn validate_candidate(
        &self,
        candidate_eye_local: Vec3,
        budget: &mut SpawnSearchBudget,
    ) -> Result<Option<(Vec3, Vec3)>, WalkControlsError> {
        let asset = self.collision.local_query();
        let config = self.config;
        let scale = self.scale;
        let resolution = self.resolution;
        let support_tolerance = self.support_tolerance;
        let footprint_cells = self.footprint_cells;
        let grid = asset.descriptor().grid_bounds;
        if !point_inside_half_open_bounds(candidate_eye_local, grid)
            || asset.is_solid_at(candidate_eye_local)
        {
            return Ok(None);
        }

        let capsule = inflated_capsule(config);
        let capsule_vertical_extent = capsule.half_height + capsule.radius;
        let eye_above_floor = eye_offset(config) + capsule_vertical_extent;
        let max_support_ray_local = (eye_above_floor + support_tolerance) / scale;
        let footprint_radius_squared = f64::from(self.physical_radius_local).powi(2);
        let mut lowest_floor = f32::INFINITY;
        let mut highest_floor = f32::NEG_INFINITY;

        for z in -footprint_cells..=footprint_cells {
            for x in -footprint_cells..=footprint_cells {
                budget.consume()?;
                let x_offset = x as f32 * resolution;
                let z_offset = z as f32 * resolution;
                let offset_squared = f64::from(x_offset).powi(2) + f64::from(z_offset).powi(2);
                if offset_squared > footprint_radius_squared {
                    continue;
                }

                // The support footprint is horizontal in world space, even
                // when the voxel lattice itself is tilted.
                let ray_origin = candidate_eye_local
                    + self.world_to_local.transform_vector3(Vec3::new(
                        x_offset * scale,
                        0.0,
                        z_offset * scale,
                    ));
                if !point_inside_half_open_bounds(ray_origin, grid) {
                    return Ok(None);
                }
                let Some(hit) =
                    asset.raycast_occupied(ray_origin, self.local_down, max_support_ray_local)
                else {
                    return Ok(None);
                };
                let floor_y = self.local_to_world.transform_point3(hit.position).y;
                lowest_floor = lowest_floor.min(floor_y);
                highest_floor = highest_floor.max(floor_y);
            }
        }

        let support_epsilon =
            contact_epsilon(capsule).max(world_resolution_epsilon(resolution, scale));
        if !lowest_floor.is_finite()
            || !highest_floor.is_finite()
            || highest_floor - lowest_floor > support_tolerance + support_epsilon
        {
            return Ok(None);
        }

        let candidate_eye_world = self.local_to_world.transform_point3(candidate_eye_local);
        let grounded = Vec3::new(
            candidate_eye_world.x,
            highest_floor + capsule_vertical_extent + contact_epsilon(capsule),
            candidate_eye_world.z,
        );
        let grounded_eye = grounded + Vec3::Y * eye_offset(config);
        if (grounded_eye.y - candidate_eye_world.y).abs() > support_tolerance + support_epsilon
            || f64::from(grounded_eye.distance_squared(self.origin_eye))
                > f64::from(self.search_radius).powi(2)
        {
            return Ok(None);
        }

        // On a tilted lattice the centre ray's floor height does not include
        // the bottom hemisphere's slope-dependent support offset. Start a
        // bounded distance above it, then let the exact capsule find support.
        let support_lift = if self.local_down.x == 0.0 && self.local_down.z == 0.0 {
            0.0
        } else {
            support_tolerance
        };
        let cast_start = grounded + Vec3::Y * support_lift;
        let grounded_local = self.world_to_local.transform_point3(cast_start);
        let local_extent = self
            .world_to_local
            .transform_vector3(Vec3::Y * capsule.half_height)
            .abs()
            + Vec3::splat(capsule.radius / scale);
        if !(grounded_local - local_extent).cmpge(grid.min).all()
            || !(grounded_local + local_extent).cmple(grid.max).all()
        {
            return Ok(None);
        }
        if self
            .collision
            .vertical_capsule_overlap(cast_start, capsule)?
            .is_some()
        {
            return Ok(None);
        }
        // Rays only propose a conservative height. An actual world-vertical
        // capsule cast establishes support and its walkable world-space normal.
        let Some(hit) = self.collision.vertical_capsule_cast(
            cast_start,
            capsule,
            Vec3::NEG_Y * (support_lift + support_tolerance + 2.0 * support_epsilon),
        )?
        else {
            return Ok(None);
        };
        if !is_walkable(hit.normal, config) {
            return Ok(None);
        }
        let supported = hit.center + Vec3::Y * contact_epsilon(capsule);
        if self
            .collision
            .vertical_capsule_overlap(supported, capsule)?
            .is_some()
            || f64::from(
                (supported + Vec3::Y * eye_offset(config)).distance_squared(self.origin_eye),
            ) > f64::from(self.search_radius).powi(2)
        {
            return Ok(None);
        }
        Ok(Some((supported, hit.normal)))
    }
}

#[cfg(feature = "3dgs-voxel")]
fn point_inside_half_open_bounds(point: Vec3, bounds: myth_resources::BoundingBox) -> bool {
    point.cmpge(bounds.min).all() && point.cmplt(bounds.max).all()
}

#[cfg(feature = "3dgs-voxel")]
fn point_bounds_distance_squared(point: Vec3, bounds: myth_resources::BoundingBox) -> f64 {
    let mut distance_squared = 0.0;
    for axis in 0..3 {
        let coordinate = f64::from(point[axis]);
        let minimum = f64::from(bounds.min[axis]);
        let maximum = f64::from(bounds.max[axis]);
        let distance = if coordinate < minimum {
            minimum - coordinate
        } else if coordinate > maximum {
            coordinate - maximum
        } else {
            0.0
        };
        distance_squared += distance * distance;
    }
    distance_squared
}

#[cfg(feature = "3dgs-voxel")]
fn lattice_axis_range(
    origin: f32,
    minimum: f32,
    maximum: f32,
    resolution: f32,
    max_cells: i32,
) -> Option<(i32, i32)> {
    let resolution = f64::from(resolution);
    let lower = ((f64::from(minimum) - f64::from(origin)) / resolution)
        .ceil()
        .max(-f64::from(max_cells));
    let upper = ((f64::from(maximum) - f64::from(origin)) / resolution)
        .floor()
        .min(f64::from(max_cells));
    (lower <= upper).then_some((lower as i32, upper as i32))
}

#[cfg(feature = "3dgs-voxel")]
fn world_resolution_epsilon(resolution: f32, scale: f32) -> f32 {
    (resolution * scale * 1.0e-4).max(1.0e-6)
}

fn view_angles(eye: Vec3, target: Vec3) -> Option<(f32, f32)> {
    let direction = (target - eye).try_normalize()?;
    let yaw = (-direction.x).atan2(-direction.z);
    let pitch = direction.y.asin();
    Some((yaw, pitch))
}

fn validate_command(command: WalkCommand, dt: f32) -> Result<(), WalkControlsError> {
    if !command.movement.is_finite()
        || !command.look_delta.is_finite()
        || !command.speed_multiplier.is_finite()
        || !command.vertical_movement.is_finite()
        || command.speed_multiplier < 0.0
        || !dt.is_finite()
        || dt < 0.0
    {
        return Err(WalkControlsError::InvalidPose);
    }
    Ok(())
}

#[derive(Debug)]
enum RecoveryBudget {
    Unlimited,
    Limited { remaining: f32 },
}

impl RecoveryBudget {
    fn consume(&mut self, correction: Vec3) -> Result<(), WalkControlsError> {
        let distance = correction.length();
        if !distance.is_finite() {
            return Err(WalkControlsError::Collision(
                CharacterCollisionQueryError::Unresolvable,
            ));
        }
        match self {
            Self::Unlimited => Ok(()),
            Self::Limited { remaining } if distance <= *remaining => {
                *remaining = (*remaining - distance).max(0.0);
                Ok(())
            }
            Self::Limited { .. } => Err(WalkControlsError::RecoveryExhausted),
        }
    }
}

fn recover_position<Q: CharacterCollisionQuery + ?Sized>(
    collision: &Q,
    initial: Vec3,
    capsule: VerticalCapsule,
    iterations: u8,
    recovery_budget: &mut RecoveryBudget,
) -> Result<(Vec3, u8), WalkControlsError> {
    let mut position = initial;
    let mut normals = [Vec3::ZERO; 16];
    let mut normal_count = 0usize;
    let mut visited = [Vec3::ZERO; 17];
    visited[0] = initial;
    let separation_slop = recovery_slop(capsule);
    let progress_epsilon_squared = (separation_slop * 0.05).max(1.0e-7).powi(2);

    for applied in 0..iterations {
        let Some(overlap) = collision.vertical_capsule_overlap(position, capsule)? else {
            return Ok((position, applied));
        };
        if !overlap.translation.is_finite() || !overlap.normal.is_finite() {
            return Err(WalkControlsError::Collision(
                CharacterCollisionQueryError::Unresolvable,
            ));
        }
        let Some(normal) = overlap.normal.try_normalize() else {
            return Err(WalkControlsError::Collision(
                CharacterCollisionQueryError::Unresolvable,
            ));
        };
        if overlap.translation.dot(normal) < -separation_slop {
            return Err(WalkControlsError::Collision(
                CharacterCollisionQueryError::Unresolvable,
            ));
        }
        add_contact_normal(&mut normals, &mut normal_count, normal);

        // Each MTV only describes one deepest contact. Project it into all
        // previously discovered separating half-spaces so resolving a second
        // voxel cannot push the capsule back into the first one. Requiring a
        // small positive margin prevents the next cast from observing a
        // strict initial overlap solely because of floating-point rounding.
        let mut correction = overlap.translation;
        for _ in 0..normal_count.saturating_mul(2).max(1) {
            let mut changed = false;
            for &constraint in &normals[..normal_count] {
                let separation = correction.dot(constraint);
                if separation < separation_slop {
                    correction += constraint * (separation_slop - separation);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if !correction.is_finite()
            || normals[..normal_count]
                .iter()
                .any(|normal| correction.dot(*normal) < separation_slop * 0.5)
            || correction.length_squared() <= progress_epsilon_squared
        {
            return Err(WalkControlsError::RecoveryExhausted);
        }
        recovery_budget.consume(correction)?;

        let candidate = position + correction;
        if !candidate.is_finite() {
            return Err(WalkControlsError::Collision(
                CharacterCollisionQueryError::Unresolvable,
            ));
        }
        let visited_count = usize::from(applied) + 1;
        if visited[..visited_count]
            .iter()
            .any(|previous| candidate.distance_squared(*previous) <= progress_epsilon_squared)
        {
            return Err(WalkControlsError::RecoveryExhausted);
        }
        position = candidate;
        visited[visited_count] = position;
    }
    match collision.vertical_capsule_overlap(position, capsule)? {
        None => Ok((position, iterations)),
        Some(_) => Err(WalkControlsError::RecoveryExhausted),
    }
}

#[derive(Debug, Clone, Copy)]
enum MotionCast {
    Complete {
        origin: Vec3,
        hit: Option<CapsuleCastHit>,
        recoveries: u8,
    },
    Blocked,
}

fn settle_motion_position<Q: CharacterCollisionQuery + ?Sized>(
    collision: &Q,
    candidate: Vec3,
    capsule: VerticalCapsule,
    recovery_iterations: u8,
    recovery_budget: &mut RecoveryBudget,
) -> Result<Option<(Vec3, u8)>, WalkControlsError> {
    match recover_position(
        collision,
        candidate,
        capsule,
        recovery_iterations,
        recovery_budget,
    ) {
        Ok(settled) => Ok(Some(settled)),
        Err(
            WalkControlsError::RecoveryExhausted
            | WalkControlsError::Collision(
                CharacterCollisionQueryError::InitialOverlap
                | CharacterCollisionQueryError::Unresolvable,
            ),
        ) => Ok(None),
        Err(error) => Err(error),
    }
}

fn cast_with_recovery<Q: CharacterCollisionQuery + ?Sized>(
    collision: &Q,
    origin: Vec3,
    capsule: VerticalCapsule,
    displacement: Vec3,
    recovery_iterations: u8,
    recovery_budget: &mut RecoveryBudget,
) -> Result<MotionCast, WalkControlsError> {
    match collision.vertical_capsule_cast(origin, capsule, displacement) {
        Ok(hit) => Ok(MotionCast::Complete {
            origin,
            hit,
            recoveries: 0,
        }),
        Err(CharacterCollisionQueryError::InitialOverlap) => {
            let Some((recovered, recoveries)) = settle_motion_position(
                collision,
                origin,
                capsule,
                recovery_iterations,
                recovery_budget,
            )?
            else {
                return Ok(MotionCast::Blocked);
            };
            match collision.vertical_capsule_cast(recovered, capsule, displacement) {
                Ok(hit) => Ok(MotionCast::Complete {
                    origin: recovered,
                    hit,
                    recoveries,
                }),
                Err(
                    CharacterCollisionQueryError::InitialOverlap
                    | CharacterCollisionQueryError::Unresolvable,
                ) => Ok(MotionCast::Blocked),
                Err(error) => Err(error.into()),
            }
        }
        // A motion transaction always starts from a controller position that
        // was previously clean. If a tentative cast cannot resolve its local
        // contact, rejecting that motion is safer than poisoning persistent
        // state. Truly unresolvable controller state is still reported by the
        // fixed-step entry overlap query.
        Err(CharacterCollisionQueryError::Unresolvable) => Ok(MotionCast::Blocked),
        Err(error) => Err(error.into()),
    }
}

fn sweep_and_slide<Q: CharacterCollisionQuery + ?Sized>(
    collision: &Q,
    start: Vec3,
    capsule: VerticalCapsule,
    displacement: Vec3,
    iterations: u8,
    recovery_iterations: u8,
    recovery_budget: &mut RecoveryBudget,
) -> Result<SweepResult, WalkControlsError> {
    let mut result = SweepResult {
        position: start,
        first_hit: None,
        normals: [Vec3::ZERO; 4],
        normal_count: 0,
        contacts: 0,
        recovered: false,
        blocked: false,
    };
    let mut remaining = displacement;
    let horizontal_motion = displacement.y.abs() <= movement_axis_epsilon(displacement);
    for _ in 0..iterations {
        if remaining.length_squared() <= f32::EPSILON * f32::EPSILON {
            break;
        }
        let (cast_origin, hit, recoveries) = match cast_with_recovery(
            collision,
            result.position,
            capsule,
            remaining,
            recovery_iterations,
            recovery_budget,
        )? {
            MotionCast::Complete {
                origin,
                hit,
                recoveries,
            } => (origin, hit, recoveries),
            MotionCast::Blocked => {
                result.blocked = true;
                break;
            }
        };
        result.position = cast_origin;
        result.contacts = result.contacts.saturating_add(recoveries);
        result.recovered |= recoveries != 0;
        let Some(hit) = hit else {
            result.position += remaining;
            break;
        };
        let Some(hit_normal) = hit.normal.try_normalize() else {
            return Err(WalkControlsError::Collision(
                CharacterCollisionQueryError::Unresolvable,
            ));
        };
        result.first_hit.get_or_insert(hit);
        result.contacts = result.contacts.saturating_add(1);
        add_contact_normal(&mut result.normals, &mut result.normal_count, hit_normal);

        let contact_candidate = hit.center + hit_normal * contact_epsilon(capsule);
        let Some((settled, recoveries)) = settle_motion_position(
            collision,
            contact_candidate,
            capsule,
            recovery_iterations,
            recovery_budget,
        )?
        else {
            // `cast_origin` is the last clean point owned by this transaction.
            // Rejecting the contact candidate keeps the controller usable and
            // turns an ambiguous multi-contact into ordinary blocked motion.
            result.position = cast_origin;
            result.blocked = true;
            break;
        };
        result.position = settled;
        result.contacts = result.contacts.saturating_add(recoveries);
        result.recovered |= recoveries != 0;

        remaining *= 1.0 - hit.fraction.clamp(0.0, 1.0);
        // Revisit the active contact set so projecting against a later corner
        // plane cannot push the motion back into an earlier one.
        for _ in 0..result.normal_count {
            let mut changed = false;
            for &normal in &result.normals[..result.normal_count] {
                let projection_normal = if horizontal_motion {
                    Vec3::new(normal.x, 0.0, normal.z)
                        .try_normalize()
                        .unwrap_or(Vec3::ZERO)
                } else {
                    normal
                };
                let inward = remaining.dot(projection_normal);
                if inward < 0.0 {
                    remaining -= projection_normal * inward;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if horizontal_motion {
            remaining.y = 0.0;
        }
    }
    Ok(result)
}

fn try_step<Q: CharacterCollisionQuery + ?Sized>(
    collision: &Q,
    start: Vec3,
    capsule: VerticalCapsule,
    horizontal: Vec3,
    direct_position: Vec3,
    config: WalkControlsConfig,
    recovery_budget: &mut RecoveryBudget,
) -> Result<Option<StepResult>, WalkControlsError> {
    let direction = horizontal.try_normalize().unwrap_or(Vec3::ZERO);
    let direct_progress = (direct_position - start).dot(direction);
    let up = Vec3::Y * config.step_height;
    let (step_origin, up_hit, up_recoveries) = match cast_with_recovery(
        collision,
        start,
        capsule,
        up,
        config.recovery_iterations,
        recovery_budget,
    )? {
        MotionCast::Complete {
            origin,
            hit,
            recoveries,
        } => (origin, hit, recoveries),
        MotionCast::Blocked => return Ok(None),
    };
    if up_hit.is_some() {
        return Ok(None);
    }
    let raised = step_origin + up;
    let down = Vec3::NEG_Y * (config.step_height + config.ground_snap);
    let epsilon = movement_epsilon(config);
    if horizontal.length() <= direct_progress + epsilon {
        return Ok(None);
    }

    // Search from the requested tick distance outward. A capsule sometimes
    // needs its centre just beyond the riser before a downward sweep can see a
    // walkable tread, but committing a full-radius probe unconditionally makes
    // narrow corners feel like teleports. The first clean supported landing is
    // the minimum bounded step which resolves the obstruction.
    for probe_scale in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
        let probe_displacement = horizontal + direction * capsule.radius * probe_scale;
        let forward = sweep_and_slide(
            collision,
            raised,
            capsule,
            probe_displacement,
            config.move_iterations,
            config.recovery_iterations,
            recovery_budget,
        )?;
        let required_progress = probe_displacement.length() - epsilon;
        if forward.blocked || (forward.position - raised).dot(direction) < required_progress {
            // Probe distances are ordered. Once the raised path is obstructed,
            // every farther candidate follows the same blocked prefix.
            break;
        }

        let (ground, down_recoveries) = match cast_with_recovery(
            collision,
            forward.position,
            capsule,
            down,
            config.recovery_iterations,
            recovery_budget,
        )? {
            MotionCast::Complete {
                hit: Some(hit),
                recoveries,
                ..
            } => (hit, recoveries),
            MotionCast::Complete { hit: None, .. } | MotionCast::Blocked => continue,
        };
        let grounded_candidate = ground.center + Vec3::Y * contact_epsilon(capsule);
        let Some((grounded, ground_recoveries)) = settle_motion_position(
            collision,
            grounded_candidate,
            capsule,
            config.recovery_iterations,
            recovery_budget,
        )?
        else {
            continue;
        };
        let rise = grounded.y - start.y;
        let landing_progress = (grounded - start).dot(direction);
        if !is_walkable(ground.normal, config)
            || rise <= epsilon
            || rise > config.step_height + epsilon
            || landing_progress <= direct_progress + epsilon
        {
            continue;
        }

        return Ok(Some(StepResult {
            position: grounded,
            ground_normal: ground.normal,
            contacts: forward
                .contacts
                .saturating_add(up_recoveries)
                .saturating_add(down_recoveries)
                .saturating_add(ground_recoveries)
                .saturating_add(1),
            recovered: forward.recovered
                || up_recoveries != 0
                || down_recoveries != 0
                || ground_recoveries != 0,
        }));
    }
    Ok(None)
}

fn horizontal_contact_blocks_progress(
    start: Vec3,
    requested: Vec3,
    reached: Vec3,
    hit: CapsuleCastHit,
    config: WalkControlsConfig,
) -> bool {
    let Some(direction) = requested.try_normalize() else {
        return false;
    };
    let planar_normal = Vec3::new(hit.normal.x, 0.0, hit.normal.z);
    planar_normal.dot(direction) < -movement_epsilon(config)
        && (reached - start).dot(direction) < requested.length() - movement_epsilon(config)
}

fn add_contact_normal<const N: usize>(normals: &mut [Vec3; N], count: &mut usize, normal: Vec3) {
    let Some(normal) = normal.try_normalize() else {
        return;
    };
    if !normal.is_finite()
        || normals[..*count]
            .iter()
            .any(|existing| existing.dot(normal) > 1.0 - 1.0e-4)
    {
        return;
    }
    if *count < normals.len() {
        normals[*count] = normal;
        *count += 1;
    }
}

fn project_horizontal_velocity(velocity: &mut Vec3, normals: &[Vec3], config: WalkControlsConfig) {
    let vertical = velocity.y;
    let mut horizontal = Vec3::new(velocity.x, 0.0, velocity.z);
    for _ in 0..normals.len() {
        let mut changed = false;
        for &normal in normals {
            // A walkable support plane is not a wall. Flattening even a
            // gentle floor normal into XZ removes all uphill momentum.
            if is_walkable(normal, config) {
                continue;
            }
            let Some(planar_normal) = Vec3::new(normal.x, 0.0, normal.z).try_normalize() else {
                continue;
            };
            let inward = horizontal.dot(planar_normal);
            if inward < 0.0 {
                horizontal -= planar_normal * inward;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    velocity.x = horizontal.x;
    velocity.y = vertical;
    velocity.z = horizontal.z;
}

fn is_walkable(normal: Vec3, config: WalkControlsConfig) -> bool {
    normal.is_finite() && normal.y >= config.min_ground_normal_y
}

fn movement_epsilon(config: WalkControlsConfig) -> f32 {
    (config.skin * 0.1).max(1.0e-5)
}

fn movement_axis_epsilon(displacement: Vec3) -> f32 {
    displacement.length().max(1.0) * f32::EPSILON * 8.0
}

fn contact_epsilon(capsule: VerticalCapsule) -> f32 {
    (capsule.radius * 0.005).max(1.0e-5)
}

fn recovery_slop(capsule: VerticalCapsule) -> f32 {
    contact_epsilon(capsule) * 2.0
}

fn wrap_angle(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[cfg(test)]
mod triangle_walk_tests {
    use super::*;
    use myth_resources::TriangleMeshCollider;

    #[test]
    fn idle_free_flight_camera_does_not_drift_with_interpolation_phase() {
        let controls = WalkControls::new_free_flight(
            Vec3::new(-20.1138, 4.1275, 4.9390),
            Vec3::new(-8.5338, 4.3958, -11.3653),
        );
        let mut pose = Transform::new();
        controls.apply_camera(&mut pose);
        let expected = pose.position;
        for step in 0..=256 {
            let mut phased = controls.clone();
            phased.accumulator = phased.config.fixed_dt * step as f32 / 256.0;
            phased.apply_camera(&mut pose);
            assert_eq!(pose.position, expected, "idle subframe {step}");
        }
    }

    fn flat_floor() -> TriangleMeshCollider {
        let a = Vec3::new(-5.0, 0.0, -5.0);
        let b = Vec3::new(5.0, 0.0, -5.0);
        let c = Vec3::new(5.0, 0.0, 5.0);
        let d = Vec3::new(-5.0, 0.0, 5.0);
        TriangleMeshCollider::new(vec![[a, c, b], [a, d, c]]).unwrap()
    }

    #[test]
    fn airborne_ground_snap_waits_for_contact_instead_of_skipping_the_final_descent() {
        let collision = flat_floor();
        let config = WalkControlsConfig::default();
        for clearance in [0.04, 0.10, 0.18] {
            // Start falling with the inflated capsule still above the floor.
            // Each gap fits inside ground_snap but exceeds the contact skin.
            let eye = Vec3::new(0.0, config.eye_height + config.skin + clearance, 0.0);
            let mut controls =
                WalkControls::try_with_config(eye, eye + Vec3::NEG_Z, config).unwrap();
            controls.velocity.y = -0.3;
            let before = controls.capsule_center();
            let expected_velocity = -0.3 - config.gravity * config.fixed_dt;
            let expected_descent = expected_velocity * config.fixed_dt;
            let update = controls
                .advance(&collision, WalkCommand::default(), config.fixed_dt)
                .unwrap();

            assert_eq!(controls.mode(), WalkMode::Airborne, "clearance {clearance}");
            assert!(!update.events.contains(WalkEvents::LANDED));
            assert!(
                (controls.capsule_center().y - before.y - expected_descent).abs() < 1.0e-5,
                "a fall without contact must integrate velocity, not snap to the floor"
            );
            assert!((controls.velocity().y - expected_velocity).abs() < 1.0e-5);
        }
    }

    #[test]
    fn airborne_vertical_sweep_lands_when_the_integrated_motion_reaches_the_floor() {
        let collision = flat_floor();
        let config = WalkControlsConfig::default();
        let eye = Vec3::new(0.0, config.eye_height + config.skin + 0.04, 0.0);
        let mut controls = WalkControls::try_with_config(eye, eye + Vec3::NEG_Z, config).unwrap();
        controls.velocity.y = -6.0;
        let before = controls.capsule_center();
        let update = controls
            .advance(&collision, WalkCommand::default(), config.fixed_dt)
            .unwrap();

        assert_eq!(controls.mode(), WalkMode::Grounded);
        assert!(update.events.contains(WalkEvents::LANDED));
        assert_eq!(controls.velocity().y, 0.0);
        let capsule = inflated_capsule(config);
        let clearance = controls.capsule_center().y - capsule.half_height - capsule.radius;
        assert!((0.0..0.005).contains(&clearance));
        assert!(controls.capsule_center().y < before.y);
        assert!(
            collision
                .vertical_capsule_overlap(controls.capsule_center(), capsule)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn walking_up_a_gentle_triangle_slope_preserves_grounded_forward_progress() {
        // A continuous 5.4-degree floor at scene-scale coordinates. This is
        // ordinary walkable ground, not a sequence of discrete step obstacles.
        let slope = 5.4_f32.to_radians().tan();
        let point = |x, z| Vec3::new(x, 10.0 + (x - 240.0) * slope, z);
        let a = point(220.0, 200.0);
        let b = point(290.0, 200.0);
        let c = point(290.0, 232.0);
        let d = point(220.0, 232.0);
        let collision = TriangleMeshCollider::new(vec![[a, c, b], [a, d, c]]).unwrap();
        let config = WalkControlsConfig {
            capsule: VerticalCapsule {
                radius: 0.25,
                half_height: 0.65,
            },
            skin: 0.015,
            eye_height: 1.6,
            walk_speed: 3.0,
            ..WalkControlsConfig::default()
        };
        let eye = Vec3::new(240.0, 22.0, 216.0);
        let mut controls = WalkControls::try_with_config(eye, eye + Vec3::X, config).unwrap();
        controls
            .spawn_from_clean_eye_candidates(&collision, &[eye], 25.0, 1)
            .unwrap();
        let start = controls.capsule_center();
        let mut minimum_clearance = f32::INFINITY;
        let normal = Vec3::new(-slope, 1.0, 0.0).normalize();
        for _ in 0..360 {
            assert!(matches!(
                controls
                    .advance_streamed(
                        &collision,
                        WalkCommand {
                            movement: Vec2::Y,
                            ..Default::default()
                        },
                        config.fixed_dt
                    )
                    .unwrap(),
                StreamedWalkAdvance::Ready(_)
            ));
            assert_eq!(controls.mode(), WalkMode::Grounded);
            let center = controls.capsule_center();
            assert!(
                collision
                    .vertical_capsule_overlap(center, inflated_capsule(config))
                    .unwrap()
                    .is_none()
            );
            // The lower capsule segment endpoint must remain at least one
            // inflated radius above the analytically known support plane.
            let endpoint = center - Vec3::Y * config.capsule.half_height;
            let clearance = (endpoint - point(center.x, center.z)).dot(normal)
                - (config.capsule.radius + config.skin);
            minimum_clearance = minimum_clearance.min(clearance);
        }
        let progress = controls.capsule_center().x - start.x;
        println!(
            "gentle slope: progress={progress:.6}m, final_velocity={:?}, min_clearance={minimum_clearance:.6}m",
            controls.velocity()
        );
        assert!(minimum_clearance >= -0.0001);
        assert!(
            progress > 16.0 && progress < 18.1,
            "six seconds at 3m/s should retain normal forward progress: {progress}m"
        );
    }

    #[test]
    fn a_triangle_ramp_above_the_ground_angle_limit_still_blocks_uphill_walking() {
        let mut triangles = vec![];
        for (x0, x1, slope) in [
            (220.0, 245.0, 0.0),
            (245.0, 260.0, 55.0_f32.to_radians().tan()),
        ] {
            let point = |x, z| Vec3::new(x, 10.0 + (x - 245.0) * slope, z);
            let (a, b, c, d) = (
                point(x0, 200.0),
                point(x1, 200.0),
                point(x1, 232.0),
                point(x0, 232.0),
            );
            triangles.extend([[a, c, b], [a, d, c]]);
        }
        let collision = TriangleMeshCollider::new(triangles).unwrap();
        let config = WalkControlsConfig {
            capsule: VerticalCapsule {
                radius: 0.25,
                half_height: 0.65,
            },
            skin: 0.015,
            eye_height: 1.6,
            walk_speed: 3.0,
            min_ground_normal_y: 45_f32.to_radians().cos(),
            ..Default::default()
        };
        let eye = Vec3::new(240.0, 22.0, 216.0);
        let mut controls = WalkControls::try_with_config(eye, eye + Vec3::X, config).unwrap();
        controls
            .spawn_from_clean_eye_candidates(&collision, &[eye], 25.0, 1)
            .unwrap();
        for _ in 0..360 {
            controls
                .advance_streamed(
                    &collision,
                    WalkCommand {
                        movement: Vec2::Y,
                        ..Default::default()
                    },
                    config.fixed_dt,
                )
                .unwrap();
            assert_ne!(controls.mode(), WalkMode::Stuck);
            assert!(
                collision
                    .vertical_capsule_overlap(controls.capsule_center(), inflated_capsule(config))
                    .unwrap()
                    .is_none()
            );
        }
        let end = controls.capsule_center();
        println!(
            "steep ramp: end={end:?}, velocity={:?}, mode={:?}",
            controls.velocity(),
            controls.mode()
        );
        assert!(
            end.x > 244.0 && end.x < 245.5,
            "the capsule must reach the ramp without climbing its unwalkable slope: {end:?}"
        );
        assert_eq!(controls.mode(), WalkMode::Grounded);
    }
}

#[cfg(all(test, feature = "3dgs-voxel"))]
mod tests {
    use myth_resources::{
        BoundingBox, VOXEL_LEAF_SIZE, VoxelCollisionAsset, VoxelCollisionDescriptor,
    };

    use super::*;

    const TEST_GRID_VOXELS: u32 = 8;
    const TEST_VOXEL_SIZE: f32 = 0.5;
    const SOLID_LEAF_WORD: u32 = 0xff00_0000;

    fn walk_fixture() -> VoxelCollisionAsset {
        let occupied = |x: u32, y: u32, z: u32| {
            let floor = y == 0;
            let low_step = (3..=4).contains(&x) && y == 1 && (2..=3).contains(&z);
            let wall = x == 6 && y >= 1;
            floor || low_step || wall
        };
        voxel_fixture(occupied)
    }

    fn voxel_fixture(occupied: impl Fn(u32, u32, u32) -> bool) -> VoxelCollisionAsset {
        let mut child_mask = 0u8;
        let mut children = Vec::new();
        let mut leaf_data = Vec::new();
        let mut mixed_leaves = 0u32;
        for octant in 0..8u8 {
            let origin = [
                u32::from(octant & 1) * VOXEL_LEAF_SIZE,
                u32::from((octant >> 1) & 1) * VOXEL_LEAF_SIZE,
                u32::from((octant >> 2) & 1) * VOXEL_LEAF_SIZE,
            ];
            let mut bits = 0u64;
            for local_z in 0..VOXEL_LEAF_SIZE {
                for local_y in 0..VOXEL_LEAF_SIZE {
                    for local_x in 0..VOXEL_LEAF_SIZE {
                        if occupied(
                            origin[0] + local_x,
                            origin[1] + local_y,
                            origin[2] + local_z,
                        ) {
                            let bit = local_x | (local_y << 2) | (local_z << 4);
                            bits |= 1u64 << bit;
                        }
                    }
                }
            }
            if bits == 0 {
                continue;
            }
            child_mask |= 1 << octant;
            if bits == u64::MAX {
                children.push(SOLID_LEAF_WORD);
            } else {
                let pair = leaf_data.len() / 2;
                children.push(u32::try_from(pair).unwrap());
                leaf_data.push(bits as u32);
                leaf_data.push((bits >> 32) as u32);
                mixed_leaves += 1;
            }
        }

        let mut nodes = Vec::with_capacity(1 + children.len());
        nodes.push((u32::from(child_mask) << 24) | 1);
        nodes.extend(children);
        let extent = TEST_GRID_VOXELS as f32 * TEST_VOXEL_SIZE;
        VoxelCollisionAsset::from_raw_parts(
            VoxelCollisionDescriptor {
                generator: Some("Myth Walk contract".into()),
                grid_bounds: BoundingBox {
                    min: Vec3::ZERO,
                    max: Vec3::splat(extent),
                },
                scene_bounds: BoundingBox {
                    min: Vec3::ZERO,
                    max: Vec3::splat(extent),
                },
                voxel_resolution: TEST_VOXEL_SIZE,
                leaf_size: VOXEL_LEAF_SIZE,
                tree_depth: 1,
                num_interior_nodes: 1,
                num_mixed_leaves: mixed_leaves,
                node_count: u32::try_from(nodes.len()).unwrap(),
                leaf_data_count: u32::try_from(leaf_data.len()).unwrap(),
            },
            nodes.into_boxed_slice(),
            leaf_data.into_boxed_slice(),
        )
        .unwrap()
    }

    #[test]
    fn tilted_source_frame_spawn_and_grounding_use_world_vertical() {
        // A source-local X wall becomes a gently sloping world floor under the
        // actual authored quaternion reported for the user scene. Local Y is
        // about 80 degrees from world up, so a vertical-only query is invalid.
        let asset = voxel_fixture(|x, _, _| x == 0);
        let rotation = Quat::from_array([0.53653765, 0.71454096, 0.3590097, 0.2695748]).normalize();
        let matrix =
            Affine3A::from_scale_rotation_translation(Vec3::ONE, rotation, Vec3::new(3., 2., -4.));
        let collision = TransformedCollision::new(&asset, matrix).unwrap();
        let config = WalkControlsConfig {
            capsule: VerticalCapsule {
                radius: 0.15,
                half_height: 0.3,
            },
            skin: 0.02,
            eye_height: 0.8,
            ground_snap: 0.25,
            ..WalkControlsConfig::default()
        };
        let eye = matrix.transform_point3(Vec3::new(1.7, 2., 2.));
        let target = eye + Vec3::NEG_Z;
        let mut controls = WalkControls::try_with_config(eye, target, config).unwrap();
        controls
            .spawn_from_eye_candidates(&collision, [eye], 2.)
            .unwrap();
        let floor_normal = rotation * Vec3::X;
        assert!(controls.ground_normal().dot(floor_normal) > 0.999);
        assert!(controls.ground_normal().y >= config.min_ground_normal_y);
        let spawned = controls.eye_position();
        for _ in 0..120 {
            controls
                .advance(&collision, WalkCommand::default(), config.fixed_dt)
                .unwrap();
            assert_eq!(controls.mode(), WalkMode::Grounded);
            assert!(controls.eye_position().distance(spawned) < 0.002);
        }
        for _ in 0..30 {
            controls
                .advance(
                    &collision,
                    WalkCommand {
                        movement: Vec2::Y,
                        speed_multiplier: 1.0,
                        ..WalkCommand::default()
                    },
                    config.fixed_dt,
                )
                .unwrap();
            assert_eq!(controls.mode(), WalkMode::Grounded);
            assert!(
                collision
                    .vertical_capsule_overlap(controls.capsule_center(), inflated_capsule(config))
                    .unwrap()
                    .is_none()
            );
        }
        assert!(
            controls.eye_position().distance(spawned) > 0.25,
            "walking must commit real movement"
        );
        // Legacy near-spawn must project its footprint in world XZ and verify
        // the real capsule support, instead of fabricating a local-Y floor.
        let mut near =
            WalkControls::try_with_config(spawned + Vec3::Y * 0.03, target, config).unwrap();
        near.spawn_near_voxel(
            &collision,
            spawned + Vec3::Y * 0.03,
            VoxelWalkSpawnPolicy {
                search_radius: 0.6,
                max_search_samples: 20_000,
            },
        )
        .unwrap();
        assert!(near.ground_normal().dot(floor_normal) > 0.999);
    }

    #[test]
    fn walk_path_spawn_and_reset_preserve_the_contract() {
        let collision = walk_fixture();
        let config = WalkControlsConfig {
            capsule: VerticalCapsule {
                radius: 0.2,
                half_height: 0.3,
            },
            skin: 0.02,
            eye_height: 0.8,
            walk_speed: 3.0,
            ground_movement_gain: 30.0,
            air_movement_gain: 4.0,
            step_height: 0.55,
            ground_snap: 0.25,
            ..WalkControlsConfig::default()
        };
        let initial_eye = Vec3::new(0.75, 2.5, 1.25);
        let mut controls =
            WalkControls::try_with_config(initial_eye, initial_eye + Vec3::X, config).unwrap();
        controls
            .spawn_from_eye_candidates(&collision, [initial_eye], 3.0)
            .unwrap();
        assert_eq!(controls.mode(), WalkMode::Grounded);

        let forward = WalkCommand {
            movement: Vec2::Y,
            speed_multiplier: 1.0,
            ..WalkCommand::default()
        };
        let mut stepped = false;
        let mut blocked = false;
        for _ in 0..180 {
            let update = controls
                .advance(&collision, forward, config.fixed_dt)
                .unwrap();
            stepped |= update.events.contains(WalkEvents::STEPPED);
            blocked |= update.events.contains(WalkEvents::SLID);
        }
        assert!(
            stepped,
            "the low voxel step should use the explicit step path"
        );
        assert!(blocked, "the high voxel column should block forward motion");
        assert!(controls.capsule_center().x > 2.4);
        assert!(controls.capsule_center().x < 3.0);
        assert_eq!(controls.mode(), WalkMode::Grounded);

        let before_slide = controls.capsule_center();
        let diagonal = WalkCommand {
            movement: Vec2::new(1.0, 1.0),
            speed_multiplier: 1.0,
            ..WalkCommand::default()
        };
        let mut slid = false;
        for _ in 0..45 {
            slid |= controls
                .advance(&collision, diagonal, config.fixed_dt)
                .unwrap()
                .events
                .contains(WalkEvents::SLID);
        }
        let after_slide = controls.capsule_center();
        assert!(slid);
        assert!(after_slide.z > before_slide.z + 0.2);
        assert!(after_slide.x < 3.0);

        let jump_start = controls.capsule_center().y;
        let jump_update = controls
            .advance(
                &collision,
                WalkCommand {
                    speed_multiplier: 1.0,
                    jump_requested: true,
                    ..WalkCommand::default()
                },
                config.fixed_dt,
            )
            .unwrap();
        assert!(jump_update.events.contains(WalkEvents::JUMPED));
        assert_eq!(controls.mode(), WalkMode::Airborne);
        let idle = WalkCommand {
            speed_multiplier: 1.0,
            ..WalkCommand::default()
        };
        for _ in 0..12 {
            controls.advance(&collision, idle, config.fixed_dt).unwrap();
        }
        assert!(controls.capsule_center().y > jump_start);
        let mut landed = false;
        for _ in 0..180 {
            landed |= controls
                .advance(&collision, idle, config.fixed_dt)
                .unwrap()
                .events
                .contains(WalkEvents::LANDED);
            if landed {
                break;
            }
        }
        assert!(landed);
        assert_eq!(controls.mode(), WalkMode::Grounded);
        assert!(
            collision
                .vertical_capsule_overlap(controls.capsule_center(), inflated_capsule(config))
                .unwrap()
                .is_none()
        );

        // Exercise the runtime failure mode that originally made Walk drop
        // back to Orbit: begin one tick penetrating both the floor and the
        // wall, then keep driving into that multi-contact for long enough to
        // expose recovery/cast drift. Every successful tick must publish a
        // clean capsule and horizontal contact must not inject Y velocity.
        controls.position = Vec3::new(2.9, 0.99, 0.75);
        controls.previous_position = controls.position;
        controls.velocity = Vec3::ZERO;
        controls.mode = WalkMode::Grounded;
        assert!(
            collision
                .vertical_capsule_overlap(controls.capsule_center(), inflated_capsule(config))
                .unwrap()
                .is_some()
        );
        let recovered = controls
            .advance(&collision, forward, config.fixed_dt)
            .unwrap();
        assert!(recovered.events.contains(WalkEvents::RECOVERED));
        assert!(controls.capsule_center().x < 2.9);
        assert!(controls.capsule_center().y > 0.99);
        for _ in 0..600 {
            controls
                .advance(&collision, forward, config.fixed_dt)
                .unwrap();
            assert_ne!(controls.mode(), WalkMode::Stuck);
            assert!(
                collision
                    .vertical_capsule_overlap(controls.capsule_center(), inflated_capsule(config))
                    .unwrap()
                    .is_none(),
                "a successful fixed tick must retain a clean capsule"
            );
            if controls.mode() == WalkMode::Grounded {
                assert!(controls.velocity().y.abs() <= f32::EPSILON);
            }
        }

        let local_to_world = Affine3A::from_scale_rotation_translation(
            Vec3::splat(1.25),
            Quat::from_rotation_y(0.7),
            Vec3::new(7.0, 3.0, -4.0),
        );
        let transformed = TransformedCollision::new(&collision, local_to_world).unwrap();
        let world_origin = local_to_world.transform_point3(initial_eye);
        let world_target = local_to_world.transform_point3(initial_eye + Vec3::X);
        let mut nearby = WalkControls::try_with_config(world_origin, world_target, config).unwrap();
        let spawn_eye = nearby
            .spawn_near_voxel(
                &transformed,
                world_origin,
                VoxelWalkSpawnPolicy {
                    search_radius: 3.0,
                    max_search_samples: 100_000,
                },
            )
            .unwrap();
        let local_floor = Vec3::new(initial_eye.x, TEST_VOXEL_SIZE, initial_eye.z);
        let expected_floor_y = local_to_world.transform_point3(local_floor).y;
        let expected_eye = Vec3::new(
            world_origin.x,
            expected_floor_y
                + config.eye_height
                + config.skin
                + contact_epsilon(inflated_capsule(config)),
            world_origin.z,
        );
        assert!(spawn_eye.distance(expected_eye) < 1.0e-4);
        assert!(spawn_eye.distance(world_origin) <= 3.0);
        assert_eq!(nearby.mode(), WalkMode::Grounded);

        let mut spawn_camera = Transform::new();
        nearby.apply_camera(&mut spawn_camera);
        let spawn_rotation = spawn_camera.rotation;
        nearby
            .advance(
                &transformed,
                WalkCommand {
                    look_delta: Vec2::new(80.0, -30.0),
                    jump_requested: true,
                    ..WalkCommand::default()
                },
                config.fixed_dt,
            )
            .unwrap();
        let state_before_failed_search =
            (nearby.capsule_center(), nearby.velocity(), nearby.mode());
        assert_eq!(
            nearby.spawn_near_voxel(
                &transformed,
                world_origin + Vec3::Y,
                VoxelWalkSpawnPolicy {
                    search_radius: 3.0,
                    max_search_samples: 1,
                },
            ),
            Err(WalkControlsError::SpawnSearchBudgetExceeded)
        );
        assert_eq!(
            nearby.spawn_near_voxel(
                &transformed,
                world_origin + Vec3::splat(100.0),
                VoxelWalkSpawnPolicy {
                    search_radius: 3.0,
                    max_search_samples: 1,
                },
            ),
            Err(WalkControlsError::NoValidSpawn)
        );
        assert_eq!(
            (nearby.capsule_center(), nearby.velocity(), nearby.mode()),
            state_before_failed_search
        );

        let restored_eye = nearby.reset_to_spawn().unwrap();
        assert!(restored_eye.distance(spawn_eye) < 1.0e-5);
        assert_eq!(nearby.velocity(), Vec3::ZERO);
        assert_eq!(nearby.mode(), WalkMode::Grounded);
        let mut reset_camera = Transform::new();
        nearby.apply_camera(&mut reset_camera);
        assert!(reset_camera.position.distance(spawn_eye) < 1.0e-5);
        assert!(reset_camera.rotation.dot(spawn_rotation).abs() > 1.0 - 1.0e-6);

        let oversized = WalkControlsConfig {
            capsule: VerticalCapsule {
                radius: 2.1,
                half_height: 0.0,
            },
            skin: 0.05,
            eye_height: 2.1,
            step_height: 0.1,
            ground_snap: 0.1,
            ..WalkControlsConfig::default()
        };
        let mut invalid_spawn =
            WalkControls::try_with_config(Vec3::splat(2.0), Vec3::new(2.0, 2.0, 1.0), oversized)
                .unwrap();
        assert_eq!(
            invalid_spawn.spawn_from_eye_candidates(&collision, [Vec3::splat(2.0)], 2.0),
            Err(WalkControlsError::NoValidSpawn)
        );
        assert!(invalid_spawn.capsule_center().is_finite());
        assert_eq!(invalid_spawn.mode(), WalkMode::Airborne);
    }

    #[test]
    fn free_flight_escape_and_collision_reentry_are_transactional() {
        let collision = walk_fixture();
        let config = WalkControlsConfig {
            capsule: VerticalCapsule {
                radius: 0.2,
                half_height: 0.3,
            },
            skin: 0.02,
            eye_height: 0.8,
            walk_speed: 3.0,
            ground_movement_gain: 30.0,
            ..WalkControlsConfig::default()
        };
        let initial_eye = Vec3::new(0.75, 2.5, 1.25);
        let mut controls =
            WalkControls::try_with_config(initial_eye, initial_eye + Vec3::X, config).unwrap();
        let collision_spawn = controls
            .spawn_from_eye_candidates(&collision, [initial_eye], 3.0)
            .unwrap();
        assert!(controls.has_collision_spawn());

        controls.enter_free_flight();
        assert_eq!(controls.constraint(), FirstPersonConstraint::FreeFlight);
        assert!(controls.has_collision_spawn());
        let before_flight = controls.eye_position();
        for _ in 0..30 {
            controls
                .advance_free_flight(
                    WalkCommand {
                        movement: Vec2::Y,
                        vertical_movement: 1.0,
                        ..WalkCommand::default()
                    },
                    config.fixed_dt,
                )
                .unwrap();
        }
        let after_flight = controls.eye_position();
        assert!(after_flight.x > before_flight.x);
        assert!(after_flight.y > before_flight.y);

        // Re-entry from solid space must leave every byte of locomotion state
        // under controller ownership unchanged.
        controls.position = Vec3::new(0.75, 0.4, 1.25);
        controls.previous_position = controls.position;
        controls.velocity = Vec3::new(1.0, 2.0, 3.0);
        let rejected = (
            controls.position,
            controls.previous_position,
            controls.velocity,
            controls.mode,
            controls.constraint,
            controls.accumulator,
        );
        assert!(!controls.try_enable_collision(&collision).unwrap());
        assert_eq!(
            (
                controls.position,
                controls.previous_position,
                controls.velocity,
                controls.mode,
                controls.constraint,
                controls.accumulator,
            ),
            rejected
        );

        controls.position = Vec3::new(0.75, 2.0, 1.25);
        controls.previous_position = controls.position;
        assert!(controls.try_enable_collision(&collision).unwrap());
        assert_eq!(controls.constraint(), FirstPersonConstraint::Collision);
        assert_eq!(controls.mode(), WalkMode::Airborne);

        controls.enter_free_flight();
        let restored = controls.reset_to_collision_spawn().unwrap();
        assert!(restored.distance(collision_spawn) < 1.0e-5);
        assert_eq!(controls.constraint(), FirstPersonConstraint::Collision);
        assert_eq!(controls.mode(), WalkMode::Grounded);
    }
}

#[cfg(test)]
mod core_tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    struct UnavailableQuery;

    impl CharacterCollisionQuery for UnavailableQuery {
        fn vertical_capsule_overlap(
            &self,
            _center: Vec3,
            _capsule: VerticalCapsule,
        ) -> Result<Option<myth_resources::CapsuleOverlap>, CharacterCollisionQueryError> {
            Err(CharacterCollisionQueryError::Unavailable)
        }

        fn vertical_capsule_cast(
            &self,
            _center: Vec3,
            _capsule: VerticalCapsule,
            _displacement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            Err(CharacterCollisionQueryError::Unavailable)
        }
    }

    struct DelayedUnavailableQuery {
        calls: Cell<u32>,
        fail_after: u32,
    }

    impl CharacterCollisionQuery for DelayedUnavailableQuery {
        fn vertical_capsule_overlap(
            &self,
            _center: Vec3,
            _capsule: VerticalCapsule,
        ) -> Result<Option<myth_resources::CapsuleOverlap>, CharacterCollisionQueryError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            if call >= self.fail_after {
                Err(CharacterCollisionQueryError::Unavailable)
            } else {
                Ok(None)
            }
        }

        fn vertical_capsule_cast(
            &self,
            _center: Vec3,
            _capsule: VerticalCapsule,
            _displacement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            if call >= self.fail_after {
                Err(CharacterCollisionQueryError::Unavailable)
            } else {
                Ok(None)
            }
        }
    }

    #[derive(Default)]
    struct RecordingEmptyQuery {
        query_bounds: RefCell<Vec<CharacterCollisionBounds>>,
    }

    impl RecordingEmptyQuery {
        fn record(&self, center: Vec3, capsule: VerticalCapsule, displacement: Vec3) {
            self.query_bounds.borrow_mut().push(
                CharacterCollisionBounds::closed_vertical_capsule_sweep(
                    center,
                    capsule,
                    displacement,
                )
                .unwrap(),
            );
        }
    }

    impl CharacterCollisionQuery for RecordingEmptyQuery {
        fn vertical_capsule_overlap(
            &self,
            center: Vec3,
            capsule: VerticalCapsule,
        ) -> Result<Option<myth_resources::CapsuleOverlap>, CharacterCollisionQueryError> {
            self.record(center, capsule, Vec3::ZERO);
            Ok(None)
        }

        fn vertical_capsule_cast(
            &self,
            center: Vec3,
            capsule: VerticalCapsule,
            displacement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            self.record(center, capsule, displacement);
            Ok(None)
        }
    }

    struct HugeRecoveryQuery {
        overlap_calls: Cell<u32>,
    }

    impl CharacterCollisionQuery for HugeRecoveryQuery {
        fn vertical_capsule_overlap(
            &self,
            _center: Vec3,
            _capsule: VerticalCapsule,
        ) -> Result<Option<myth_resources::CapsuleOverlap>, CharacterCollisionQueryError> {
            self.overlap_calls.set(self.overlap_calls.get() + 1);
            Ok(Some(myth_resources::CapsuleOverlap {
                translation: Vec3::X * 100.0,
                normal: Vec3::X,
            }))
        }

        fn vertical_capsule_cast(
            &self,
            _center: Vec3,
            _capsule: VerticalCapsule,
            _displacement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            Ok(None)
        }
    }

    struct OneShotRecoveryQuery {
        overlap_calls: Cell<u32>,
        correction: Vec3,
        query_bounds: RefCell<Vec<CharacterCollisionBounds>>,
    }

    impl OneShotRecoveryQuery {
        fn new(correction: Vec3) -> Self {
            Self {
                overlap_calls: Cell::new(0),
                correction,
                query_bounds: RefCell::new(Vec::new()),
            }
        }

        fn record(&self, center: Vec3, capsule: VerticalCapsule, displacement: Vec3) {
            self.query_bounds.borrow_mut().push(
                CharacterCollisionBounds::closed_vertical_capsule_sweep(
                    center,
                    capsule,
                    displacement,
                )
                .unwrap(),
            );
        }
    }

    impl CharacterCollisionQuery for OneShotRecoveryQuery {
        fn vertical_capsule_overlap(
            &self,
            center: Vec3,
            capsule: VerticalCapsule,
        ) -> Result<Option<myth_resources::CapsuleOverlap>, CharacterCollisionQueryError> {
            self.record(center, capsule, Vec3::ZERO);
            let call = self.overlap_calls.get();
            self.overlap_calls.set(call + 1);
            Ok((call == 0).then_some(myth_resources::CapsuleOverlap {
                translation: self.correction,
                normal: self.correction.normalize_or_zero(),
            }))
        }

        fn vertical_capsule_cast(
            &self,
            center: Vec3,
            capsule: VerticalCapsule,
            displacement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            self.record(center, capsule, displacement);
            Ok(None)
        }
    }

    #[test]
    fn streamed_unavailability_rolls_back_early_and_late_transactions() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let command = WalkCommand {
            movement: Vec2::Y,
            look_delta: Vec2::new(12.0, -5.0),
            speed_multiplier: 1.0,
            ..WalkCommand::default()
        };

        for (query, dt_scale) in [
            (
                DelayedUnavailableQuery {
                    calls: Cell::new(0),
                    fail_after: 0,
                },
                1.0,
            ),
            (
                DelayedUnavailableQuery {
                    calls: Cell::new(0),
                    fail_after: 4,
                },
                2.0,
            ),
        ] {
            let mut controls = WalkControls::new(eye, eye + Vec3::NEG_Z);
            let before = controls.clone();
            let fixed_dt = controls.config().fixed_dt;
            let result = controls
                .advance_streamed(&query, command, fixed_dt * dt_scale)
                .unwrap();
            assert_eq!(result, StreamedWalkAdvance::Pending);
            assert!(query.calls.get() > query.fail_after);
            assert_eq!(controls.capsule_center(), before.capsule_center());
            assert_eq!(controls.velocity(), before.velocity());
            assert_eq!(controls.mode(), before.mode());
            assert_eq!(controls.constraint(), before.constraint());
            assert_eq!(controls.ground_normal(), before.ground_normal());
            assert_eq!(controls.view_forward(), before.view_forward());
            let mut expected = before;
            assert_eq!(controls.reset_to_spawn(), expected.reset_to_spawn());
        }
    }

    #[test]
    fn streamed_spawn_search_propagates_unavailability_without_mutation() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let candidates = [eye, eye + Vec3::X];
        for clean in [false, true] {
            let mut controls = WalkControls::new(eye, eye + Vec3::NEG_Z);
            let before = controls.clone();
            let result = if clean {
                controls.spawn_from_clean_eye_candidates(
                    &UnavailableQuery,
                    &candidates,
                    4.0,
                    candidates.len() as u32,
                )
            } else {
                controls.spawn_from_eye_candidates(&UnavailableQuery, candidates, 4.0)
            };
            assert!(matches!(
                result,
                Err(WalkControlsError::Collision(
                    CharacterCollisionQueryError::Unavailable
                ))
            ));
            assert_eq!(controls.capsule_center(), before.capsule_center());
            assert_eq!(controls.velocity(), before.velocity());
            assert_eq!(controls.mode(), before.mode());
            assert_eq!(controls.view_forward(), before.view_forward());
        }
    }

    #[test]
    fn streamed_frame_bounds_enclose_every_actual_query() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let mut controls = WalkControls::new(eye, eye + Vec3::NEG_Z);
        let query = RecordingEmptyQuery::default();
        let command = WalkCommand {
            movement: Vec2::new(0.6, 0.8),
            jump_requested: true,
            speed_multiplier: 1.75,
            ..WalkCommand::default()
        };
        let dt = controls.config().fixed_dt * 3.0;
        let planned = controls.streamed_frame_bounds(command, dt).unwrap();
        assert!(matches!(
            controls.advance_streamed(&query, command, dt).unwrap(),
            StreamedWalkAdvance::Ready(_)
        ));
        let actual = query.query_bounds.borrow();
        assert!(!actual.is_empty());
        assert!(
            actual
                .iter()
                .copied()
                .all(|bounds| planned.contains(bounds))
        );
    }

    #[test]
    fn streamed_frame_bounds_enclose_under_budget_recovery_queries() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let mut controls = WalkControls::new(eye, eye + Vec3::NEG_Z);
        let query = OneShotRecoveryQuery::new(Vec3::X * 0.2);
        let command = WalkCommand {
            movement: Vec2::new(0.6, 0.8),
            speed_multiplier: 1.25,
            ..WalkCommand::default()
        };
        let dt = controls.config().fixed_dt * 2.0;
        let planned = controls.streamed_frame_bounds(command, dt).unwrap();
        assert!(matches!(
            controls.advance_streamed(&query, command, dt).unwrap(),
            StreamedWalkAdvance::Ready(_)
        ));
        let actual = query.query_bounds.borrow();
        assert!(query.overlap_calls.get() >= 2);
        assert!(!actual.is_empty());
        assert!(
            actual
                .iter()
                .copied()
                .all(|bounds| planned.contains(bounds))
        );
    }

    #[test]
    fn limited_recovery_budget_accumulates_small_corrections() {
        let mut budget = RecoveryBudget::Limited { remaining: 0.6 };
        budget.consume(Vec3::X * 0.2).unwrap();
        budget.consume(Vec3::Y * 0.2).unwrap();
        budget.consume(Vec3::Z * 0.2).unwrap();
        assert_eq!(
            budget.consume(Vec3::X * 0.01),
            Err(WalkControlsError::RecoveryExhausted)
        );
    }

    #[test]
    fn streamed_recovery_budget_rejects_large_mtv_and_rolls_back() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let mut controls = WalkControls::new(eye, eye + Vec3::NEG_Z);
        let before = controls.clone();
        let query = HugeRecoveryQuery {
            overlap_calls: Cell::new(0),
        };
        let error = controls
            .advance_streamed(&query, WalkCommand::default(), controls.config().fixed_dt)
            .unwrap_err();
        assert_eq!(error, WalkControlsError::RecoveryExhausted);
        assert_eq!(query.overlap_calls.get(), 1);
        assert_eq!(controls.capsule_center(), before.capsule_center());
        assert_eq!(controls.velocity(), before.velocity());
        assert_eq!(controls.mode(), before.mode());
        assert_eq!(controls.constraint(), before.constraint());
        assert_eq!(controls.ground_normal(), before.ground_normal());
        assert_eq!(controls.view_forward(), before.view_forward());
    }

    #[test]
    fn resident_collision_keeps_unlimited_recovery_semantics() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let mut controls = WalkControls::new(eye, eye + Vec3::NEG_Z);
        let query = OneShotRecoveryQuery::new(Vec3::X * 100.0);
        let before = controls.capsule_center();
        controls
            .advance_colliding(&query, WalkCommand::default(), controls.config().fixed_dt)
            .unwrap();
        assert!(controls.capsule_center().x > before.x + 99.0);
        assert!(query.overlap_calls.get() >= 2);
    }

    #[test]
    fn free_flight_requires_no_collision_provider() {
        let eye = Vec3::new(0.0, 1.0, 5.0);
        let mut controls = WalkControls::new_free_flight(eye, Vec3::new(0.0, 1.0, 0.0));
        assert!(!controls.has_collision_spawn());

        controls
            .advance_free_flight(
                WalkCommand {
                    movement: Vec2::Y,
                    vertical_movement: 1.0,
                    ..WalkCommand::default()
                },
                controls.config().fixed_dt,
            )
            .unwrap();

        assert_eq!(controls.constraint(), FirstPersonConstraint::FreeFlight);
        assert_eq!(controls.mode(), WalkMode::FreeFlight);
        assert!(controls.eye_position().z < eye.z);
        assert!(controls.eye_position().y > eye.y);
    }
}
