//! Third-person camera placement over independently streamed map collision.
//!
//! The controller owns the character. This module only shortens a desired view
//! boom; a pending view query cannot roll back, displace or refocus locomotion.
use myth::{math::Vec3, prelude::Engine};
use serde_json::{Value, json};

use crate::player_collision::CollisionWorld;

// At the player's 0.1m near plane and 44-degree vertical field of view this
// sphere encloses all four near-plane corners, including a 32:9 window.
const PROBE_RADIUS: f32 = 0.20;
const CONTACT_MARGIN: f32 = 0.04;
const RETURN_RATE: f32 = 6.0;

#[derive(Clone, Copy)]
pub struct CameraView {
    pub position: Vec3,
    pub target: Vec3,
    pub cut: bool,
}

pub struct FollowCamera {
    collision: CollisionWorld,
    view: Option<CameraView>,
    distance: f32,
    desired_distance: f32,
    allowed_distance: f32,
    hit_distance: Option<f32>,
    hit_normal: Option<Vec3>,
    anchor: Vec3,
    desired_eye: Vec3,
    initialized: bool,
    validated: bool,
    pending: bool,
    blocked: bool,
    anchor_blocked: bool,
    last_error: Option<String>,
    ready_frames: u64,
    pending_frames: u64,
    shortened_frames: u64,
    restoring_frames: u64,
}

impl FollowCamera {
    pub fn ready(&self) -> bool {
        self.validated && !self.pending && self.last_error.is_none()
    }
    /// Construct before instantiating the avatar, alongside its CollisionWorld.
    /// The immutable Cedar collider registration deliberately excludes meshes
    /// introduced by the player and never treats arbitrary rendering as physics.
    pub fn new(engine: &Engine) -> myth::Result<Self> {
        Ok(Self {
            collision: CollisionWorld::new(engine)?,
            view: None,
            distance: 0.0,
            desired_distance: 0.0,
            allowed_distance: 0.0,
            hit_distance: None,
            hit_normal: None,
            anchor: Vec3::ZERO,
            desired_eye: Vec3::ZERO,
            initialized: false,
            validated: false,
            pending: true,
            blocked: false,
            anchor_blocked: false,
            last_error: None,
            ready_frames: 0,
            pending_frames: 0,
            shortened_frames: 0,
            restoring_frames: 0,
        })
    }

    /// A teleport / reactivation starts a fresh view. It keeps residency, which
    /// avoids reloading terrain just because the user switched to the fly view.
    pub fn reset(&mut self) {
        self.view = None;
        self.distance = 0.0;
        self.initialized = false;
        self.validated = false;
        self.pending = true;
        self.blocked = false;
        self.anchor_blocked = false;
        self.hit_distance = None;
        self.hit_normal = None;
        self.last_error = None;
    }

    /// Diagnostic entry point: clearing the camera's HF pages must freeze only
    /// the view until its full boom becomes available again.
    pub fn clear_collision(&mut self) {
        self.collision.clear_terrain();
        self.pending = true;
        self.validated = false;
    }

    /// One final diagnostic query of the actual submitted camera sphere.
    /// This updates this rig's residency demand, so do not insert it between
    /// ordinary boom frames or use it to manufacture a missing-page transition.
    pub fn verify_endpoint(&mut self, engine: &Engine, center: Vec3) -> myth::Result<Option<bool>> {
        self.collision
            .camera_boom(engine, center, center, PROBE_RADIUS, 0.0)
            .map(|result| result.map(|boom| boom.anchor_clear))
    }

    /// `anchor` is the clean controller eye, inside its collision capsule.
    /// Desired views may be at most 8m away; the entire finite sphere sweep is
    /// authorized before narrowing it. Pending / errors hold the previous full
    /// view. Before the first verified view, the clean eye itself is the safe
    /// fallback, rather than an unqueried 4.8m location beyond an unknown wall.
    /// Contraction is immediate, release is frame-rate-independent exponential
    /// damping, and there is deliberately no wall-penetrating minimum distance.
    pub fn update(
        &mut self,
        engine: &Engine,
        anchor: Vec3,
        desired_eye: Vec3,
        target: Vec3,
        dt: f32,
        cut: bool,
    ) -> CameraView {
        self.anchor = anchor;
        self.desired_eye = desired_eye;
        self.desired_distance = anchor.distance(desired_eye);
        if !anchor.is_finite()
            || !desired_eye.is_finite()
            || !target.is_finite()
            || !dt.is_finite()
            || dt < 0.0
            || target.distance_squared(anchor) < 0.000_001
        {
            return self.hold(anchor, target, Some("invalid camera view input".into()));
        }
        let boom = match self.collision.camera_boom(
            engine,
            anchor,
            desired_eye,
            PROBE_RADIUS,
            CONTACT_MARGIN,
        ) {
            Ok(Some(boom)) => boom,
            Ok(None) => return self.hold(anchor, target, None),
            Err(failure) => return self.hold(anchor, target, Some(failure.to_string())),
        };
        self.allowed_distance = boom.distance;
        self.hit_distance = boom.hit.map(|hit| hit.distance);
        self.hit_normal = boom.hit.map(|hit| hit.normal);
        self.blocked = boom.hit.is_some();
        self.anchor_blocked = !boom.anchor_clear;
        if self.anchor_blocked {
            return self.hold(
                anchor,
                target,
                Some("camera eye anchor is obstructed".into()),
            );
        }
        let first = !self.initialized;
        let was_pending = self.pending;
        let previous_position = self.view.map(|view| view.position);
        let previous = self.distance;
        self.distance = if cut || first || boom.distance < previous {
            boom.distance
        } else {
            previous + (boom.distance - previous) * (1.0 - (-RETURN_RATE * dt).exp())
        };
        self.distance = self.distance.clamp(0.0, boom.distance);
        if self.distance + 0.001 < previous {
            self.shortened_frames += 1;
        } else if self.distance > previous + 0.001 && !cut && !first {
            self.restoring_frames += 1;
        }
        let position = anchor + (desired_eye - anchor).normalize_or_zero() * self.distance;
        let view = CameraView {
            position,
            target,
            // Normal orbit / contraction is continuous. Only a requested cut,
            // first view, or a large resume after held coverage clears history.
            cut: cut
                || first
                || (was_pending
                    && previous_position.is_some_and(|old| old.distance(position) > 2.0)),
        };
        self.view = Some(view);
        self.initialized = true;
        self.validated = true;
        self.pending = false;
        self.last_error = None;
        self.ready_frames += 1;
        view
    }

    fn hold(&mut self, anchor: Vec3, target: Vec3, failure: Option<String>) -> CameraView {
        self.pending = true;
        self.validated = false;
        self.pending_frames += 1;
        self.last_error = failure;
        if let Some(view) = self.view {
            // Freezing the target too avoids visible orbit motion towards
            // coverage that has not yet been proved complete.
            return CameraView { cut: false, ..view };
        }
        let position = if anchor.is_finite() {
            anchor
        } else {
            Vec3::ZERO
        };
        let target = if target.is_finite() && target.distance_squared(position) > 0.000_001 {
            target
        } else {
            position + Vec3::Z
        };
        let view = CameraView {
            position,
            target,
            cut: true,
        };
        self.view = Some(view);
        view
    }

    pub fn state(&self) -> Value {
        json!({
            "validated": self.validated,
            "pending": self.pending,
            "blocked": self.blocked,
            "anchor_blocked": self.anchor_blocked,
            "last_error": self.last_error,
            "anchor": self.anchor.to_array(),
            "desired_eye": self.desired_eye.to_array(),
            "position": self.view.map(|view| view.position.to_array()),
            "target": self.view.map(|view| view.target.to_array()),
            "distance_m": self.distance,
            "desired_distance_m": self.desired_distance,
            "allowed_distance_m": self.allowed_distance,
            "hit_distance_m": self.hit_distance,
            "hit_normal": self.hit_normal.map(|normal| normal.to_array()),
            "probe_radius_m": PROBE_RADIUS,
            "contact_margin_m": CONTACT_MARGIN,
            "restoration_rate_per_s": RETURN_RATE,
            "ready_frames": self.ready_frames,
            "pending_frames": self.pending_frames,
            "shortened_frames": self.shortened_frames,
            "restoring_frames": self.restoring_frames,
            "collision": self.collision.stats(),
        })
    }
}
