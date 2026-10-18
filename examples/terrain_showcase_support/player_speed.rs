//! Example tuning is separate from an asset's measured source speeds/strides.
//!
//! Target speeds configure the collision controller. The locomotion mixer
//! derives its ground cadence from the resulting physical speed and the
//! original measured stride; jump, falling and landing clocks stay unchanged.
use myth::app::WalkControlsConfig;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug)]
pub struct PlayerSpeedSettings {
    pub walk_speed_mps: f32,
    pub run_speed_mps: f32,
}

impl Default for PlayerSpeedSettings {
    fn default() -> Self {
        Self {
            walk_speed_mps: 1.75,
            run_speed_mps: 6.,
        }
    }
}

impl PlayerSpeedSettings {
    /// Shared CLI/config validation, before model loading or window creation.
    pub fn validate(self) -> Result<Self, String> {
        for (name, speed) in [
            ("walk-speed", self.walk_speed_mps),
            ("run-speed", self.run_speed_mps),
        ] {
            if !speed.is_finite() || !(0.1..=12.).contains(&speed) {
                return Err(format!("--{name} must be a finite number in 0.1..12 m/s"));
            }
        }
        if self.run_speed_mps <= self.walk_speed_mps {
            return Err("--run-speed must exceed --walk-speed".into());
        }
        Ok(self)
    }

    pub(super) fn apply(
        self,
        profile: &Value,
        controls: &mut WalkControlsConfig,
    ) -> Result<ResolvedMovementSpeed, String> {
        self.validate()?;
        let source_speed = |key: &str, fallback: f32| -> Result<f32, String> {
            let Some(value) = profile["movement"].get(key) else {
                return Ok(fallback);
            };
            value
                .as_f64()
                .map(|number| number as f32)
                .filter(|number| number.is_finite() && (0.1..=12.).contains(number))
                .ok_or_else(|| format!("invalid character movement.{key}"))
        };
        let source_walk = source_speed("walk_speed_mps", controls.walk_speed)?;
        let source_run = source_speed(
            "run_speed_mps",
            controls.walk_speed * controls.sprint_multiplier,
        )?;
        if source_run <= source_walk {
            return Err("character source run speed must exceed walk speed".into());
        }
        controls.walk_speed = self.walk_speed_mps;
        controls.sprint_multiplier = self.run_speed_mps / self.walk_speed_mps;
        Ok(ResolvedMovementSpeed {
            settings: self,
            source_walk,
            source_run,
            declared_source_speeds: profile["movement"].get("walk_speed_mps").is_some()
                && profile["movement"].get("run_speed_mps").is_some(),
        })
    }
}

pub(super) struct ResolvedMovementSpeed {
    settings: PlayerSpeedSettings,
    source_walk: f32,
    source_run: f32,
    declared_source_speeds: bool,
}

impl ResolvedMovementSpeed {
    pub(super) fn state(&self) -> Value {
        json!({
            "walk_multiplier": self.settings.walk_speed_mps / self.source_walk,
            "run_multiplier": self.settings.run_speed_mps / self.source_run,
            "source_walk_speed_mps": self.source_walk,
            "source_run_speed_mps": self.source_run,
            "source_speed_reference": if self.declared_source_speeds {
                "character_profile_movement"
            } else {
                "character_profile_with_legacy_controller_defaults"
            },
            "walk_speed_mps": self.settings.walk_speed_mps,
            "run_speed_mps": self.settings.run_speed_mps,
            "ground_animation_clock": "actual_horizontal_speed_divided_by_measured_stride",
            "air_animation_timing_changed_by_speed_settings": false,
        })
    }
}
