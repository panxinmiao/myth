//! Opt-in persistence codecs for scene logic shipped with the engine.

use myth_core::NodeHandle;
use myth_scene::light::LightKind;
use myth_scene::{DayNightCycle, Scene};
use serde::{Deserialize, Serialize};

use crate::{
    BehaviorCaptureContext, BehaviorCodec, BehaviorDocument, BehaviorLoadContext, BehaviorPayload,
    Result, SceneIoError,
};

/// Authored day/night configuration. Optional light identities live in the
/// behavior document's `node_refs`, under `sun` and `moon`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DayNightCycleParams {
    pub latitude: f32,
    pub auto_tick: bool,
    /// Signed in-world hours per real-time second; negative values run backward.
    pub time_speed: f32,
    pub sun_distance: f32,
    pub moon_distance: f32,
    pub sun_day_intensity: f32,
    pub moon_night_intensity: f32,
}

impl Default for DayNightCycleParams {
    fn default() -> Self {
        Self::from_runtime(&DayNightCycle::new(12.0, 0.0))
            .expect("engine day/night defaults are valid")
    }
}

impl DayNightCycleParams {
    pub fn validate(&self) -> Result<()> {
        if ![
            self.latitude,
            self.time_speed,
            self.sun_distance,
            self.moon_distance,
            self.sun_day_intensity,
            self.moon_night_intensity,
        ]
        .iter()
        .all(|value| value.is_finite())
        {
            return Err(invalid("configuration contains nonfinite values"));
        }
        if !(-90.0..=90.0).contains(&self.latitude)
            || self.sun_distance <= 0.0
            || self.moon_distance <= 0.0
            || self.sun_day_intensity < 0.0
            || self.moon_night_intensity < 0.0
        {
            return Err(invalid(
                "latitude must be within -90..=90, distances positive, and intensities nonnegative",
            ));
        }
        Ok(())
    }

    pub fn from_runtime(cycle: &DayNightCycle) -> Result<Self> {
        let params = Self {
            latitude: cycle.latitude,
            auto_tick: cycle.auto_tick,
            time_speed: cycle.time_speed,
            sun_distance: cycle.sun_distance,
            moon_distance: cycle.moon_distance,
            sun_day_intensity: cycle.sun_day_intensity,
            moon_night_intensity: cycle.moon_night_intensity,
        };
        params.validate()?;
        Ok(params)
    }
}

/// Exact clock state, required by this codec so loading never resets moon phase
/// or resumes at an implicit default time. No frame is advanced during restore.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DayNightCycleState {
    pub time_of_day: f32,
    pub day_count: f32,
}

impl Default for DayNightCycleState {
    fn default() -> Self {
        Self::from_runtime(&DayNightCycle::new(12.0, 0.0))
            .expect("engine day/night defaults are valid")
    }
}

impl DayNightCycleState {
    pub fn validate(&self) -> Result<()> {
        if !self.time_of_day.is_finite()
            || !self.day_count.is_finite()
            || !(0.0..24.0).contains(&self.time_of_day)
        {
            return Err(invalid(
                "clock state must be finite, with time_of_day in [0, 24)",
            ));
        }
        Ok(())
    }

    pub fn from_runtime(cycle: &DayNightCycle) -> Result<Self> {
        let state = Self {
            time_of_day: cycle.time_of_day,
            day_count: cycle.day_count,
        };
        state.validate()?;
        Ok(state)
    }
}

/// Register explicitly with
/// `registry.behaviors.register("myth.day-night-cycle", 1, DayNightCycleCodec)`.
/// Default scene registries contain no executable behavior codecs.
#[derive(Debug, Clone, Copy, Default)]
pub struct DayNightCycleCodec;

impl BehaviorCodec for DayNightCycleCodec {
    type Logic = DayNightCycle;

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()?;
        decode(document)?;
        if !document.asset_refs.is_empty()
            || document
                .node_refs
                .keys()
                .any(|name| name != "sun" && name != "moon")
        {
            return Err(invalid(
                "only optional sun/moon node references are supported",
            ));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<DayNightCycle> {
        self.validate(document)?;
        let (params, state) = decode(document)?;
        let light = |name: &str| -> Result<Option<NodeHandle>> {
            if !document.node_refs.contains_key(name) {
                return Ok(None);
            }
            let handle = context.node(name)?;
            validate_light(context.scene(), handle, name)?;
            Ok(Some(handle))
        };
        Ok(DayNightCycle {
            time_of_day: state.time_of_day,
            day_count: state.day_count,
            latitude: params.latitude,
            auto_tick: params.auto_tick,
            time_speed: params.time_speed,
            sun_light_handle: light("sun")?,
            moon_light_handle: light("moon")?,
            sun_distance: params.sun_distance,
            moon_distance: params.moon_distance,
            sun_day_intensity: params.sun_day_intensity,
            moon_night_intensity: params.moon_night_intensity,
        })
    }

    fn capture(
        &self,
        logic: &DayNightCycle,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        let mut payload = BehaviorPayload::from_params(&DayNightCycleParams::from_runtime(logic)?)?
            .with_state(&DayNightCycleState::from_runtime(logic)?)?;
        for (name, handle) in [
            ("sun", logic.sun_light_handle),
            ("moon", logic.moon_light_handle),
        ] {
            if let Some(handle) = handle {
                validate_light(context.scene(), handle, name)?;
                payload
                    .node_refs
                    .insert(name.into(), context.node_id(handle)?);
            }
        }
        Ok(payload)
    }
}

fn decode(document: &BehaviorDocument) -> Result<(DayNightCycleParams, DayNightCycleState)> {
    let params: DayNightCycleParams = serde_json::from_value(document.params.clone())?;
    params.validate()?;
    let state: DayNightCycleState = serde_json::from_value(
        document
            .state
            .clone()
            .ok_or_else(|| invalid("clock state is required"))?,
    )?;
    state.validate()?;
    Ok((params, state))
}

fn validate_light(scene: &Scene, handle: NodeHandle, name: &str) -> Result<()> {
    if scene.node(handle).is_none()
        || !matches!(
            scene.light(handle).map(|light| &light.kind),
            Some(LightKind::Directional(_))
        )
    {
        return Err(invalid(format!(
            "{name} reference must point to a live directional light node"
        )));
    }
    Ok(())
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("day/night cycle: {message}"))
}
