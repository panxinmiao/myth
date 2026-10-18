//! Bounded landing anticipation using an independent streamed collision owner.
//! Only a clone of the real controller is advanced. Its future events never
//! become player events, and unavailable preview coverage never blocks motion.
use std::time::Instant;

use myth::app::{StreamedWalkAdvance, WalkCommand, WalkControls, WalkEvents, WalkMode, WalkUpdate};
use myth::prelude::{Engine, Vec2, Vec3};
use serde_json::{Value, json};

use crate::player_collision::CollisionWorld;

const STEP: f32 = 1. / 60.;
const MAX_STEPS: usize = 8;

pub struct LandingPrediction {
    collision: CollisionWorld,
    status: &'static str,
    held: bool,
    time_to_contact: Option<f32>,
    predicted_contact_at: Option<f64>,
    accepted_time: f64,
    last_steps: usize,
    last_horizon_steps: usize,
    last_contact_horizon_steps: Option<usize>,
    last_refinement_steps: usize,
    last_transactions: usize,
    total_steps: u64,
    attempts: u64,
    pending_attempts: u64,
    error_attempts: u64,
    cancelled_previews: u64,
    last_query_ms: f64,
    maximum_query_ms: f64,
    total_query_ms: f64,
    warm_ready: bool,
    warm_position: Option<Vec3>,
    warm_accepted_time: f64,
    warm_attempts: u64,
    warm_pending_attempts: u64,
    warm_error_attempts: u64,
    last_warm_steps: usize,
    last_warm_ms: f64,
    maximum_warm_ms: f64,
    total_warm_ms: f64,
    last_error: Option<String>,
    contacts: u64,
    contact_prediction_error: Option<f64>,
    last_contact_visual: Value,
}

impl LandingPrediction {
    pub fn new(engine: &Engine) -> myth::Result<Self> {
        Ok(Self {
            collision: CollisionWorld::new(engine)?,
            status: "idle",
            held: false,
            time_to_contact: None,
            predicted_contact_at: None,
            accepted_time: 0.,
            last_steps: 0,
            last_horizon_steps: 0,
            last_contact_horizon_steps: None,
            last_refinement_steps: 0,
            last_transactions: 0,
            total_steps: 0,
            attempts: 0,
            pending_attempts: 0,
            error_attempts: 0,
            cancelled_previews: 0,
            last_query_ms: 0.,
            maximum_query_ms: 0.,
            total_query_ms: 0.,
            warm_ready: false,
            warm_position: None,
            warm_accepted_time: 0.,
            warm_attempts: 0,
            warm_pending_attempts: 0,
            warm_error_attempts: 0,
            last_warm_steps: 0,
            last_warm_ms: 0.,
            maximum_warm_ms: 0.,
            total_warm_ms: 0.,
            last_error: None,
            contacts: 0,
            contact_prediction_error: None,
            last_contact_visual: Value::Null,
        })
    }

    pub fn reset(&mut self) {
        // Keep the independent page cache warm across R/spawn resets.
        self.status = "idle";
        self.held = false;
        self.time_to_contact = None;
        self.predicted_contact_at = None;
        self.accepted_time = 0.;
        self.last_steps = 0;
        self.last_horizon_steps = 0;
        self.last_contact_horizon_steps = None;
        self.last_refinement_steps = 0;
        self.last_transactions = 0;
        self.total_steps = 0;
        self.attempts = 0;
        self.pending_attempts = 0;
        self.error_attempts = 0;
        self.cancelled_previews = 0;
        self.last_query_ms = 0.;
        self.maximum_query_ms = 0.;
        self.total_query_ms = 0.;
        self.warm_ready = false;
        self.warm_position = None;
        self.warm_accepted_time = 0.;
        self.warm_attempts = 0;
        self.warm_pending_attempts = 0;
        self.warm_error_attempts = 0;
        self.last_warm_steps = 0;
        self.last_warm_ms = 0.;
        self.maximum_warm_ms = 0.;
        self.total_warm_ms = 0.;
        self.last_error = None;
        self.contacts = 0;
        self.contact_prediction_error = None;
        self.last_contact_visual = Value::Null;
    }

    pub fn hold(&mut self) {
        // The real transaction is Pending: neither prediction time nor any
        // animation clock is advanced. The next accepted frame recomputes it.
        self.held = true;
        self.last_steps = 0;
        self.last_horizon_steps = 0;
        self.last_contact_horizon_steps = None;
        self.last_refinement_steps = 0;
        self.last_transactions = 0;
        self.last_query_ms = 0.;
        self.last_warm_steps = 0;
        self.last_warm_ms = 0.;
    }

    fn warm(&mut self, engine: &Engine, controls: &WalkControls, command: WalkCommand) {
        let center = controls.capsule_center();
        if self.warm_ready
            && self.accepted_time - self.warm_accepted_time < 0.25
            && self
                .warm_position
                .is_some_and(|old| old.distance_squared(center) < 1.)
        {
            return;
        }
        self.warm_attempts += 1;
        self.last_warm_steps = 1;
        let started = Instant::now();
        let mut future = controls.clone();
        match self.collision.advance(engine, &mut future, command, STEP) {
            Ok(StreamedWalkAdvance::Ready(_)) => {
                self.warm_ready = true;
                self.warm_position = Some(center);
                self.warm_accepted_time = self.accepted_time;
                self.status = "warmup-ready";
            }
            Ok(StreamedWalkAdvance::Pending) => {
                self.warm_ready = false;
                self.warm_pending_attempts += 1;
                self.status = "warmup-pending";
            }
            Err(failure) => {
                self.warm_ready = false;
                self.warm_error_attempts += 1;
                self.last_error = Some(failure.to_string());
                self.status = "warmup-error";
            }
        }
        self.last_warm_ms = started.elapsed().as_secs_f64() * 1000.;
        self.maximum_warm_ms = self.maximum_warm_ms.max(self.last_warm_ms);
        self.total_warm_ms += self.last_warm_ms;
        // Warmup never publishes the cloned controller's result or events.
    }

    fn advance_future(
        &mut self,
        engine: &Engine,
        future: &mut WalkControls,
        command: WalkCommand,
        steps: usize,
    ) -> Option<WalkUpdate> {
        if self.last_steps + steps > MAX_STEPS {
            self.error_attempts += 1;
            self.status = "error";
            self.last_error = Some("landing prediction exceeded its canonical-step budget".into());
            return None;
        }
        self.last_steps += steps;
        self.total_steps += steps as u64;
        self.last_transactions += 1;
        match self
            .collision
            .advance(engine, future, command, STEP * steps as f32)
        {
            Ok(StreamedWalkAdvance::Ready(update)) => {
                self.warm_ready = true;
                Some(update)
            }
            Ok(StreamedWalkAdvance::Pending) => {
                self.pending_attempts += 1;
                self.warm_ready = false;
                self.status = "pending";
                None
            }
            Err(failure) => {
                self.error_attempts += 1;
                self.warm_ready = false;
                self.last_error = Some(failure.to_string());
                self.status = "error";
                None
            }
        }
    }

    pub fn update(
        &mut self,
        engine: &Engine,
        controls: &WalkControls,
        mut command: WalkCommand,
        events: WalkEvents,
        dt: f32,
    ) -> Option<f32> {
        self.held = false;
        self.accepted_time += f64::from(dt.clamp(0., 0.1));
        self.last_steps = 0;
        self.last_horizon_steps = 0;
        self.last_contact_horizon_steps = None;
        self.last_refinement_steps = 0;
        self.last_transactions = 0;
        self.last_query_ms = 0.;
        self.last_warm_steps = 0;
        self.last_warm_ms = 0.;
        self.last_error = None;
        if events.contains(WalkEvents::LANDED) {
            self.contacts += 1;
            self.contact_prediction_error = self
                .predicted_contact_at
                .map(|predicted| self.accepted_time - predicted);
            self.time_to_contact = None;
            self.predicted_contact_at = None;
            self.last_contact_visual = Value::Null;
            self.status = "contact";
            return None;
        }
        let previous = self.time_to_contact;
        self.time_to_contact = None;
        self.predicted_contact_at = None;
        command.jump_requested = false;
        command.look_delta = Vec2::ZERO;
        if controls.mode() != WalkMode::Airborne || controls.velocity().y >= 0. {
            self.status = "idle";
            self.cancelled_previews += u64::from(previous.is_some());
            if controls.mode() == WalkMode::Grounded
                || (controls.mode() == WalkMode::Airborne && controls.velocity().y >= 0.)
            {
                // Establish independent residency before the short first jump
                // reaches its descending phase. At most one canonical step;
                // once ready, refresh at 250ms / 1m rather than every frame.
                self.warm(engine, controls, command);
            }
            return None;
        }
        self.attempts += 1;
        let mut future = controls.clone();
        let started = Instant::now();
        self.status = "ready-no-contact";
        for (horizon, steps) in [(2, 2), (4, 2), (6, 2), (7, 1), (8, 1)] {
            let before_group = future.clone();
            self.last_horizon_steps = horizon;
            let Some(update) = self.advance_future(engine, &mut future, command, steps) else {
                break;
            };
            if update.events.contains(WalkEvents::LANDED) {
                let contact_step = if steps == 2 {
                    // Refine only the first landed group. The extra canonical
                    // step is included in the same eight-step execution budget.
                    let mut refined = before_group;
                    self.last_refinement_steps = 1;
                    let Some(first) = self.advance_future(engine, &mut refined, command, 1) else {
                        break;
                    };
                    if first.events.contains(WalkEvents::LANDED) {
                        horizon - 1
                    } else {
                        horizon
                    }
                } else {
                    horizon
                };
                let time = contact_step as f32 * STEP;
                self.last_contact_horizon_steps = Some(contact_step);
                self.time_to_contact = Some(time);
                self.predicted_contact_at = Some(self.accepted_time + f64::from(time));
                self.status = "ready-contact";
                break;
            }
            if future.mode() != WalkMode::Airborne {
                break;
            }
        }
        self.last_query_ms = started.elapsed().as_secs_f64() * 1000.;
        self.maximum_query_ms = self.maximum_query_ms.max(self.last_query_ms);
        self.total_query_ms += self.last_query_ms;
        self.cancelled_previews += u64::from(previous.is_some() && self.time_to_contact.is_none());
        self.time_to_contact
    }

    pub fn observe_contact_visual(
        &mut self,
        contact: bool,
        grounding: &Value,
        physical_feet: Vec3,
    ) {
        if !contact || grounding["held"] == true || grounding["bound"] != true {
            return;
        }
        let vector = |key: &str| -> Option<Vec3> {
            let row = grounding[key].as_array()?;
            Some(Vec3::new(
                row.first()?.as_f64()? as f32,
                row.get(1)?.as_f64()? as f32,
                row.get(2)?.as_f64()? as f32,
            ))
        };
        if let (Some(distance), Some(support), Some(normal)) = (
            grounding["sample_min_plane_distance"].as_f64(),
            vector("support_point"),
            vector("support_normal"),
        ) {
            let lag = f64::from((support - physical_feet).dot(normal));
            self.last_contact_visual = json!({
                "sole_plane_distance_at_rendered_placement_m": distance,
                "rendered_placement_minus_physical_feet_along_normal_m": lag,
                "sole_plane_distance_at_physical_feet_m": distance + lag,
                "audited_sample_error_mm": grounding["sample_audit_max_error_mm"],
                "scope": "Actual evaluated sole samples relative to rendered placement and physical feet planes; the physical feet include controller skin, so this is not an independently measured geometry floor plane.",
            });
        }
    }

    pub fn state(&self) -> Value {
        json!({
            "enabled": true, "status": self.status, "held": self.held,
            "time_to_contact_seconds": self.time_to_contact,
            "step_seconds": STEP, "maximum_future_steps": MAX_STEPS,
            "last_future_steps": self.last_steps, "total_future_steps": self.total_steps,
            "last_future_horizon_steps": self.last_horizon_steps,
            "last_contact_horizon_steps": self.last_contact_horizon_steps,
            "last_refinement_steps": self.last_refinement_steps,
            "last_prediction_transactions": self.last_transactions,
            "maximum_prediction_transactions": 5,
            "last_total_canonical_step_budget": self.last_steps + self.last_warm_steps,
            "step_budget_scope": "Requested canonical fixed-step budget, including refinement and cancelled/rolled-back transactions; separate from temporal lookahead and committed player physics steps.",
            "attempts": self.attempts, "pending_attempts": self.pending_attempts,
            "error_attempts": self.error_attempts, "cancelled_previews": self.cancelled_previews,
            "last_query_ms": self.last_query_ms, "maximum_query_ms": self.maximum_query_ms,
            "total_query_ms": self.total_query_ms, "last_error": self.last_error,
            "warmup_ready_at_last_query": self.warm_ready,
            "warmup_attempts": self.warm_attempts,
            "warmup_pending_attempts": self.warm_pending_attempts,
            "warmup_error_attempts": self.warm_error_attempts,
            "last_warmup_steps": self.last_warm_steps,
            "last_warmup_query_ms": self.last_warm_ms,
            "maximum_warmup_query_ms": self.maximum_warm_ms,
            "total_warmup_query_ms": self.total_warm_ms,
            "warmup_refresh_seconds": 0.25, "warmup_refresh_distance_m": 1.,
            "actual_contacts": self.contacts,
            "last_actual_contact_minus_previous_prediction_seconds": self.contact_prediction_error,
            "last_actual_contact_visual": self.last_contact_visual,
            "pending_or_error_collision": matches!(self.status, "pending" | "error" | "warmup-pending" | "warmup-error").then(||self.collision.stats()),
            "scope": "Independent collision residency; held movement, no future jump/mouse input. Grounded/upward warmup uses at most one canonical step and never publishes contact. Downward prediction groups 2+2+2+1+1 steps, refines the first landed two-step group by one step, and reserves at most eight steps / five transactions total. Prediction never commits player motion/events; Pending/error only cancel anticipation.",
        })
    }
}
