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

    fn descriptor(&self) -> Option<crate::BehaviorTypeDescriptor> {
        Some(day_night_descriptor())
    }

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

fn field(
    name: &str,
    label: &str,
    kind: crate::BehaviorFieldKind,
) -> crate::BehaviorFieldDescriptor {
    crate::BehaviorFieldDescriptor {
        name: name.into(),
        label: label.into(),
        description: String::new(),
        kind,
    }
}

fn scalar(
    name: &str,
    label: &str,
    min: Option<f64>,
    max: Option<f64>,
    step: f64,
) -> crate::BehaviorFieldDescriptor {
    field(
        name,
        label,
        crate::BehaviorFieldKind::Float { min, max, step },
    )
}

#[must_use]
pub fn day_night_descriptor() -> crate::BehaviorTypeDescriptor {
    crate::BehaviorTypeDescriptor {
        type_id: "myth.day-night-cycle".into(),
        version: 1,
        name: "Day / night cycle".into(),
        description: "Advance the sky clock and optional directional sun and moon lights.".into(),
        owner: crate::BehaviorOwnerPolicy::Scene,
        default_phase: crate::BehaviorPhase::BeforeAnimation,
        defaults: serde_json::to_value(DayNightCycleParams::default()).expect("valid defaults"),
        default_state: Some(
            serde_json::to_value(DayNightCycleState::default()).expect("valid defaults"),
        ),
        fields: vec![
            scalar("latitude", "Latitude", Some(-90.0), Some(90.0), 0.1),
            field("auto_tick", "Advance clock", crate::BehaviorFieldKind::Bool),
            scalar("time_speed", "Hours / second", None, None, 0.01),
            scalar("sun_distance", "Sun distance", Some(0.0), None, 0.1),
            scalar("moon_distance", "Moon distance", Some(0.0), None, 0.1),
            scalar("sun_day_intensity", "Sun intensity", Some(0.0), None, 0.01),
            scalar(
                "moon_night_intensity",
                "Moon intensity",
                Some(0.0),
                None,
                0.01,
            ),
        ],
        node_refs: vec![
            crate::BehaviorNodeField {
                name: "sun".into(),
                label: "Sun light".into(),
                required: false,
            },
            crate::BehaviorNodeField {
                name: "moon".into(),
                label: "Moon light".into(),
                required: false,
            },
        ],
        asset_refs: Vec::new(),
    }
}

/// Register the shipped sample implementations explicitly. Empty default
/// registries still execute nothing, and applications may opt into only one codec.
pub fn register_standard_behaviors(registry: &mut crate::BehaviorRegistry) -> Result<()> {
    let mut staged = registry.clone();
    staged.register("myth.day-night-cycle", 1, DayNightCycleCodec)?;
    staged.register("myth.rotator", 1, RotatorCodec)?;
    staged.register("myth.follow-camera", 1, FollowCameraCodec)?;
    staged.register(crate::ORBIT_CAMERA_TYPE, 1, crate::OrbitCameraCodec)?;
    *registry = staged;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotatorParams {
    pub axis: [f32; 3],
    pub degrees_per_second: f32,
}

impl Default for RotatorParams {
    fn default() -> Self {
        Self {
            axis: [0.0, 1.0, 0.0],
            degrees_per_second: 30.0,
        }
    }
}

impl RotatorParams {
    pub fn validate(&self) -> Result<()> {
        let axis = glam::Vec3::from_array(self.axis);
        if !axis.is_finite()
            || !axis.length_squared().is_finite()
            || axis.length_squared() < 1e-12
            || !self.degrees_per_second.is_finite()
        {
            return Err(SceneIoError::Invalid(
                "rotator requires a finite nonzero axis and speed".into(),
            ));
        }
        Ok(())
    }
}

pub struct Rotator {
    pub owner: NodeHandle,
    pub params: RotatorParams,
}

impl myth_scene::SceneLogic for Rotator {
    fn update(&mut self, scene: &mut Scene, _input: &myth_resources::Input, dt: f32) {
        if scene.node(self.owner).is_none() {
            return;
        }
        let angle = (f64::from(self.params.degrees_per_second) * f64::from(dt))
            .to_radians()
            .rem_euclid(std::f64::consts::TAU) as f32;
        let delta = glam::Quat::from_axis_angle(
            glam::Vec3::from_array(self.params.axis).normalize(),
            angle,
        );
        scene.edit_node_transform(self.owner, |transform| {
            transform.rotation = (transform.rotation * delta).normalize();
        });
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RotatorCodec;

impl BehaviorCodec for RotatorCodec {
    type Logic = Rotator;
    fn descriptor(&self) -> Option<crate::BehaviorTypeDescriptor> {
        Some(crate::BehaviorTypeDescriptor {
            type_id: "myth.rotator".into(),
            version: 1,
            name: "Rotator".into(),
            description: "Rotate the owning node around a local axis, in degrees per second."
                .into(),
            owner: crate::BehaviorOwnerPolicy::Node,
            default_phase: crate::BehaviorPhase::BeforeAnimation,
            defaults: serde_json::to_value(RotatorParams::default()).expect("valid defaults"),
            default_state: None,
            fields: vec![
                field("axis", "Local axis", crate::BehaviorFieldKind::Vec3),
                scalar("degrees_per_second", "Degrees / second", None, None, 0.1),
            ],
            node_refs: Vec::new(),
            asset_refs: Vec::new(),
        })
    }
    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()?;
        let params: RotatorParams = serde_json::from_value(document.params.clone())?;
        params.validate()?;
        if !matches!(document.owner, crate::BehaviorOwner::Node(_))
            || !document.node_refs.is_empty()
            || !document.asset_refs.is_empty()
            || document.state.is_some()
        {
            return Err(SceneIoError::Invalid(
                "rotator requires a node owner and has no references or mutable state".into(),
            ));
        }
        Ok(())
    }
    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<Rotator> {
        self.validate(document)?;
        Ok(Rotator {
            owner: context.owner_node()?,
            params: serde_json::from_value(document.params.clone())?,
        })
    }
    fn capture(
        &self,
        logic: &Rotator,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        if logic.owner != context.owner_node()? {
            return Err(SceneIoError::Invalid(
                "rotator owner disagrees with runtime metadata".into(),
            ));
        }
        logic.params.validate()?;
        BehaviorPayload::from_params(&logic.params)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FollowCameraParams {
    pub offset: [f32; 3],
    pub look_at: bool,
}

impl Default for FollowCameraParams {
    fn default() -> Self {
        Self {
            offset: [0.0, 2.0, 5.0],
            look_at: true,
        }
    }
}

pub struct FollowCamera {
    pub owner: NodeHandle,
    pub target: NodeHandle,
    pub params: FollowCameraParams,
}

impl myth_scene::SceneLogic for FollowCamera {
    fn update(&mut self, scene: &mut Scene, _input: &myth_resources::Input, _dt: f32) {
        let Some(target) = scene.world_transform(self.target) else {
            return;
        };
        let Some(owner) = scene.node(self.owner) else {
            return;
        };
        let parent = owner
            .parent()
            .and_then(|parent| scene.world_transform(parent))
            .unwrap_or(glam::Affine3A::IDENTITY);
        let inverse = parent.inverse();
        if !inverse.is_finite() {
            return;
        }
        let target = glam::Vec3::from(target.translation);
        let position =
            inverse.transform_point3(target + glam::Vec3::from_array(self.params.offset));
        let target = inverse.transform_point3(target);
        let up = inverse.transform_vector3(glam::Vec3::Y).normalize_or_zero();
        if !position.is_finite() || !target.is_finite() {
            return;
        }
        scene.edit_node_transform(self.owner, |transform| {
            transform.position = position;
            if self.params.look_at
                && target.distance_squared(position) > 1e-12
                && up.length_squared() > 0.0
            {
                transform.look_at(target, up);
            }
        });
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FollowCameraCodec;

impl BehaviorCodec for FollowCameraCodec {
    type Logic = FollowCamera;
    fn descriptor(&self) -> Option<crate::BehaviorTypeDescriptor> {
        Some(crate::BehaviorTypeDescriptor {
            type_id: "myth.follow-camera".into(), version: 1, name: "Follow camera".into(),
            description: "Place the owning camera at a world-space offset from an animated target. Parent transforms are respected.".into(),
            owner: crate::BehaviorOwnerPolicy::Node, default_phase: crate::BehaviorPhase::AfterAnimation,
            defaults: serde_json::to_value(FollowCameraParams::default()).expect("valid defaults"), default_state: None,
            fields: vec![field("offset", "World offset", crate::BehaviorFieldKind::Vec3), field("look_at", "Look at target", crate::BehaviorFieldKind::Bool)],
            node_refs: vec![crate::BehaviorNodeField { name: "target".into(), label: "Follow target".into(), required: true }], asset_refs: Vec::new(),
        })
    }
    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()?;
        let params: FollowCameraParams = serde_json::from_value(document.params.clone())?;
        if !params.offset.iter().all(|value| value.is_finite())
            || !matches!(document.owner, crate::BehaviorOwner::Node(_))
            || document.node_refs.len() != 1
            || !document.node_refs.contains_key("target")
            || !document.asset_refs.is_empty()
            || document.state.is_some()
        {
            return Err(SceneIoError::Invalid(
                "follow camera requires a node owner, one target and a finite offset".into(),
            ));
        }
        Ok(())
    }
    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<FollowCamera> {
        self.validate(document)?;
        let owner = context.owner_node()?;
        let target = context.node("target")?;
        if context.scene().camera(owner).is_none() || owner == target {
            return Err(SceneIoError::Invalid(
                "follow camera owner must be a camera different from the target".into(),
            ));
        }
        // A descendant target would create feedback between camera and target poses.
        let mut ancestor = context
            .scene()
            .node(target)
            .and_then(myth_scene::Node::parent);
        while let Some(node) = ancestor {
            if node == owner {
                return Err(SceneIoError::Invalid(
                    "follow camera cannot target its own descendant".into(),
                ));
            }
            ancestor = context
                .scene()
                .node(node)
                .and_then(myth_scene::Node::parent);
        }
        Ok(FollowCamera {
            owner,
            target,
            params: serde_json::from_value(document.params.clone())?,
        })
    }
    fn capture(
        &self,
        logic: &FollowCamera,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        if logic.owner != context.owner_node()? || context.scene().camera(logic.owner).is_none() {
            return Err(SceneIoError::Invalid(
                "follow camera requires its declared camera owner".into(),
            ));
        }
        let mut payload = BehaviorPayload::from_params(&logic.params)?;
        payload
            .node_refs
            .insert("target".into(), context.node_id(logic.target)?);
        Ok(payload)
    }
}
