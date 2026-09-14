//! Saved Lantern Court bindings evaluate the viewer's original lighting curves.

use myth::prelude::{MaterialHandle, NodeHandle};
use myth::resources::Key;
use myth::scene::{BehaviorContext, BehaviorResult, SceneLogic};
use myth_scene_io::{
    BehaviorAssetField, BehaviorAssetKind, BehaviorCaptureContext, BehaviorCodec, BehaviorDocument,
    BehaviorFieldDescriptor, BehaviorFieldKind, BehaviorLoadContext, BehaviorNodeField,
    BehaviorOwnerPolicy, BehaviorPayload, BehaviorPhase, BehaviorTypeDescriptor, Result,
    SceneIoError, SceneRegistries,
};
use serde::{Deserialize, Serialize};

use crate::lantern::{self, CourtFrame, CourtMaterials, VisualPreset};

pub const TYPE_ID: &str = "showcase.lantern_sequence";
pub const LIGHT_COUNT: usize = 28;
pub const MATERIAL_COUNT: usize = 24;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "Playback, courtyard lamps, night intensity and looping are independent authoring switches"
)]
struct Params {
    running: bool,
    courtyard: bool,
    night: bool,
    loop_sequence: bool,
    speed: f32,
    start_time: f32,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    time: f32,
}

pub struct LanternSequence {
    lights: Vec<(usize, NodeHandle)>,
    lenses: Vec<NodeHandle>,
    materials: CourtMaterials,
    params: Params,
    state: State,
    has_runtime_state: bool,
}

impl LanternSequence {
    fn apply(&self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        if self
            .lights
            .iter()
            .any(|(_, node)| context.scene().light(*node).is_none())
            || self
                .lenses
                .iter()
                .any(|node| context.scene().mesh(*node).is_none())
        {
            return Err("Lantern Court has a removed light or lens binding".into());
        }
        lantern::animate_bound(
            context.scene_mut(),
            &self.lights,
            &self.lenses,
            self.materials,
            false,
            CourtFrame {
                preset: if self.params.night {
                    VisualPreset::Night
                } else {
                    VisualPreset::Dawn
                },
                time: self.state.time,
                courtyard: self.params.courtyard,
            },
        );
        Ok(())
    }
}

impl SceneLogic for LanternSequence {
    fn on_start(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        self.has_runtime_state = true;
        self.apply(context)
    }

    fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        if context.input().get_key_down(Key::G) {
            self.state.time = 0.0;
            self.params.running = true;
        }
        if context.input().get_key_down(Key::L) {
            self.params.courtyard = !self.params.courtyard;
        }
        let dt = context.dt();
        if self.params.running && dt.is_finite() && dt > 0.0 {
            // Both inputs are finite f32 values. Widen before multiplying so a
            // long suspended frame cannot poison the bounded sequence clock.
            let time = f64::from(self.state.time) + f64::from(dt) * f64::from(self.params.speed);
            self.state.time = if self.params.loop_sequence {
                time.rem_euclid(f64::from(lantern::DURATION)) as f32
            } else {
                time.min(6.0) as f32
            };
        }
        self.apply(context)
    }
}

#[must_use]
pub fn descriptor() -> BehaviorTypeDescriptor {
    let boolean = |name: &str, label: &str, description: &str| BehaviorFieldDescriptor {
        name: name.into(),
        label: label.into(),
        description: description.into(),
        kind: BehaviorFieldKind::Bool,
    };
    BehaviorTypeDescriptor {
        type_id: TYPE_ID.into(), version: 1,
        name: "Lantern Court · Lighting sequence".into(),
        description: "Original 28-lamp guide and emissive diffusers. Start time 6 reproduces the settled viewer. Set 0 to see the guide climb. G restarts the guide; L toggles the four courtyard lamps. Pause/resume the playback session without resetting time.".into(),
        owner: BehaviorOwnerPolicy::Scene,
        default_phase: BehaviorPhase::AfterAnimation,
        defaults: serde_json::json!({"running": true, "courtyard": true, "night": true, "loop_sequence": false, "speed": 1.0, "start_time": 6.0}),
        default_state: None,
        fields: vec![
            boolean("running", "Run light guide", "Advance the sequence; disabling holds its current illumination."),
            boolean("courtyard", "Courtyard lamps", "Switch only the four courtyard lamps and their visible diffusers."),
            boolean("night", "Night lamp levels", "Original Night lamp intensity and local shadows. Off uses Dawn lamp levels; environment and sun remain ordinary scene settings."),
            boolean("loop_sequence", "Loop the full sequence", "Repeat the capture's 12-second rise/fade. Off uses the viewer's one-shot guide, held at 6 seconds."),
            BehaviorFieldDescriptor { name: "speed".into(), label: "Playback speed".into(), description: "Multiplier for scene simulation time.".into(), kind: BehaviorFieldKind::Float { min: Some(0.0), max: Some(20.0), step: 0.05 } },
            BehaviorFieldDescriptor { name: "start_time".into(), label: "Start time (seconds)".into(), description: "Initial phase when no captured runtime state is present. 6 is the settled poster, 0 starts the guide.".into(), kind: BehaviorFieldKind::Float { min: Some(0.0), max: Some(12.0), step: 0.1 } },
        ],
        node_refs: (0..LIGHT_COUNT).flat_map(|index| [
            BehaviorNodeField { name: format!("light_{index:02}"), label: format!("Lamp {index:02} light"), required: true },
            BehaviorNodeField { name: format!("lens_{index:02}"), label: format!("Lamp {index:02} diffuser"), required: true },
        ]).collect(),
        asset_refs: (0..MATERIAL_COUNT).map(|index| BehaviorAssetField {
            name: format!("glow_{index:02}"), label: format!("Diffuser level {index:02}"), required: true, kind: BehaviorAssetKind::Material,
        }).collect(),
    }
}

pub struct Codec;

impl BehaviorCodec for Codec {
    type Logic = LanternSequence;

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        descriptor().validate_document(document)?;
        serde_json::from_value::<Params>(document.params.clone()).map_err(invalid)?;
        if let Some(state) = &document.state {
            let state: State = serde_json::from_value(state.clone()).map_err(invalid)?;
            if !state.time.is_finite() || !(0.0..=lantern::DURATION).contains(&state.time) {
                return Err(invalid("Lantern Court time must be in 0..=12 seconds"));
            }
        }
        if document.node_refs.len() != LIGHT_COUNT * 2
            || document.asset_refs.len() != MATERIAL_COUNT
        {
            return Err(invalid("Unexpected Lantern Court references"));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<Self::Logic> {
        self.validate(document)?;
        let params: Params = serde_json::from_value(document.params.clone()).map_err(invalid)?;
        let state = document
            .state
            .as_ref()
            .map(|value| serde_json::from_value(value.clone()).map_err(invalid))
            .transpose()?
            .unwrap_or(State {
                time: params.start_time,
            });
        let mut lights = Vec::new();
        let mut lenses = Vec::new();
        for index in 0..LIGHT_COUNT {
            let light = context.node(&format!("light_{index:02}"))?;
            let lens = context.node(&format!("lens_{index:02}"))?;
            if context.scene().light(light).is_none() || context.scene().mesh(lens).is_none() {
                return Err(invalid(format!(
                    "Lamp {index:02} must reference a light and a mesh"
                )));
            }
            lights.push((index, light));
            lenses.push(lens);
        }
        let materials: Vec<MaterialHandle> = (0..MATERIAL_COUNT)
            .map(|index| context.material(&format!("glow_{index:02}")))
            .collect::<Result<_>>()?;
        Ok(LanternSequence {
            lights,
            lenses,
            materials: CourtMaterials::from_handles(
                materials.try_into().expect("24 diffuser materials"),
            ),
            params,
            state,
            has_runtime_state: document.state.is_some(),
        })
    }

    fn capture(
        &self,
        logic: &Self::Logic,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        let mut payload = BehaviorPayload::from_params(&logic.params)?;
        if logic.has_runtime_state {
            payload = payload.with_state(&logic.state)?;
        }
        for &(index, light) in &logic.lights {
            payload
                .node_refs
                .insert(format!("light_{index:02}"), context.node_id(light)?);
        }
        for (index, &lens) in logic.lenses.iter().enumerate() {
            payload
                .node_refs
                .insert(format!("lens_{index:02}"), context.node_id(lens)?);
        }
        for (index, material) in logic.materials.handles().into_iter().enumerate() {
            payload
                .asset_refs
                .insert(format!("glow_{index:02}"), context.material(material)?);
        }
        Ok(payload)
    }
}

fn invalid(error: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(error.to_string())
}

pub fn register(registries: &mut SceneRegistries) -> Result<()> {
    registries
        .behaviors
        .register_with_descriptor(TYPE_ID, 1, Codec, descriptor())
}
