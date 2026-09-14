//! Persisted GPU light choreography, shared by editor and standalone hosts.
//!
//! Only the authored field parameters and material reference are scene data.
//! Compute pipelines and transient light buffers belong to the rendering host.

use std::any::Any;

use myth::assets::AssetServer;
use myth::prelude::*;
use myth::render::ClusteredShadingMode;
use myth::renderer::graph::composer::FrameComposer;
use myth::resources::RenderableMaterialTrait;
use myth::scene::SceneLogic;
use myth::scene_io::{
    AssetId, BehaviorAssetField, BehaviorAssetKind, BehaviorCaptureContext, BehaviorCodec,
    BehaviorDocument, BehaviorFieldDescriptor, BehaviorFieldKind, BehaviorLoadContext,
    BehaviorNodeField, BehaviorOwner, BehaviorOwnerPolicy, BehaviorPayload, BehaviorPhase,
    BehaviorTypeDescriptor, MaterialCodec, MaterialSettingsDocument, Result, SceneIoError,
    SceneRegistries, behavior_json_value,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::lumen_gpu::{DESKTOP_LIGHT_COUNT, EmitterMaterial, GpuLightField, MOBILE_LIGHT_COUNT};

pub const TYPE_ID: &str = "showcase.lumen-tides";
pub const MATERIAL_CODEC_ID: &str = "showcase.lumen-tides.emitter";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    #[default]
    Tide,
    Afterglow,
}

impl Preset {
    #[must_use]
    pub const fn index(self) -> u32 {
        match self {
            Self::Tide => 0,
            Self::Afterglow => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LumenParameters {
    pub preset: Preset,
    /// Initial/current phase of the twelve second seamless loop.
    pub time: f32,
    pub speed: f32,
    pub paused: bool,
    pub count: u32,
    pub local_lights: bool,
}

impl Default for LumenParameters {
    fn default() -> Self {
        Self {
            preset: Preset::Tide,
            time: 0.0,
            speed: 1.0,
            paused: false,
            count: DESKTOP_LIGHT_COUNT,
            local_lights: true,
        }
    }
}

impl LumenParameters {
    pub fn validate(&self) -> Result<()> {
        if !self.time.is_finite()
            || !(0.0..crate::lumen::DURATION).contains(&self.time)
            || !self.speed.is_finite()
            || self.speed.abs() > 100.0
            || !matches!(self.count, DESKTOP_LIGHT_COUNT | MOBILE_LIGHT_COUNT)
        {
            return Err(invalid(
                "Lumen Tides needs time in [0, 12), speed in [-100, 100], and 512 or 2048 lights",
            ));
        }
        Ok(())
    }
}

pub struct LumenLogic {
    pub parameters: LumenParameters,
    pub material: MaterialHandle,
    pub emitters: NodeHandle,
}

impl SceneLogic for LumenLogic {
    fn update(&mut self, _scene: &mut Scene, _input: &myth::resources::Input, dt: f32) {
        if !self.parameters.paused {
            self.parameters.time = (f64::from(self.parameters.time)
                + f64::from(dt) * f64::from(self.parameters.speed))
            .rem_euclid(f64::from(crate::lumen::DURATION))
                as f32;
            // Rounding a value immediately below the period to f32 can reach 12.
            self.parameters.time = self.parameters.time.rem_euclid(crate::lumen::DURATION);
        }
    }
}

pub struct LumenCodec;

impl BehaviorCodec for LumenCodec {
    type Logic = LumenLogic;

    fn descriptor(&self) -> Option<BehaviorTypeDescriptor> {
        let field = |name: &str, label: &str, kind| BehaviorFieldDescriptor {
            name: name.into(),
            label: label.into(),
            description: String::new(),
            kind,
        };
        Some(BehaviorTypeDescriptor {
            type_id: TYPE_ID.into(),
            version: 1,
            name: "Lumen Tides GPU field".into(),
            description: "A twelve-second GPU light sculpture. One field per scene; Bloom and architecture lighting remain ordinary scene settings.".into(),
            owner: BehaviorOwnerPolicy::Any,
            default_phase: BehaviorPhase::AfterAnimation,
            defaults: behavior_json_value(&LumenParameters::default()).expect("finite defaults"),
            default_state: None,
            fields: vec![
                field("preset", "Field palette", BehaviorFieldKind::Enum {
                    variants: vec!["tide".into(), "afterglow".into()],
                }),
                field("time", "Loop time (seconds)", BehaviorFieldKind::Float {
                    min: Some(0.0), max: Some(11.999_999), step: 0.01,
                }),
                field("speed", "Playback speed", BehaviorFieldKind::Float {
                    min: Some(-100.0), max: Some(100.0), step: 0.01,
                }),
                field("paused", "Pause motion", BehaviorFieldKind::Bool),
                field("count", "GPU lights (512 / 2048)", BehaviorFieldKind::Int {
                    min: Some(i64::from(MOBILE_LIGHT_COUNT)), max: Some(i64::from(DESKTOP_LIGHT_COUNT)),
                }),
                field("local_lights", "Local illumination", BehaviorFieldKind::Bool),
            ],
            node_refs: vec![BehaviorNodeField {
                name: "emitters".into(), label: "Emitter node".into(), required: true,
            }],
            asset_refs: vec![BehaviorAssetField {
                name: "emitters".into(), label: "Emitter material".into(),
                required: true, kind: BehaviorAssetKind::Material,
            }],
        })
    }

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()?;
        let parameters: LumenParameters = serde_json::from_value(document.params.clone())?;
        parameters.validate()?;
        let owner_matches = match &document.owner {
            BehaviorOwner::Scene => true,
            BehaviorOwner::Node(owner) => document.node_refs.get("emitters") == Some(owner),
        };
        if !owner_matches
            || document.state.is_some()
            || document.node_refs.len() != 1
            || !document.node_refs.contains_key("emitters")
            || document.asset_refs.len() != 1
            || document
                .asset_refs
                .get("emitters")
                .map(|reference| reference.kind)
                != Some(BehaviorAssetKind::Material)
        {
            return Err(invalid(
                "Lumen Tides requires a scene or emitter-node owner and 'emitters' node and material references",
            ));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<LumenLogic> {
        self.validate(document)?;
        let material = context.material("emitters")?;
        let emitters = context.node("emitters")?;
        validate_emitter(context.asset_server(), material)?;
        validate_emitter_node(context.scene(), emitters, material)?;
        Ok(LumenLogic {
            parameters: serde_json::from_value(document.params.clone())?,
            material,
            emitters,
        })
    }

    fn capture(
        &self,
        logic: &LumenLogic,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        logic.parameters.validate()?;
        validate_emitter(context.asset_server(), logic.material)?;
        validate_emitter_node(context.scene(), logic.emitters, logic.material)?;
        let mut payload = BehaviorPayload::from_params(&logic.parameters)?;
        payload
            .asset_refs
            .insert("emitters".into(), context.material(logic.material)?);
        payload
            .node_refs
            .insert("emitters".into(), context.node_id(logic.emitters)?);
        Ok(payload)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmitterParameters {
    field: [f32; 4],
    settings: MaterialSettingsDocument,
}

impl EmitterParameters {
    fn parse(value: &Value) -> Result<Self> {
        let parameters: Self = serde_json::from_value(value.clone())?;
        parameters.validate()?;
        Ok(parameters)
    }

    #[allow(
        clippy::float_cmp,
        reason = "Shader enum and light-count uniforms admit exact discrete values"
    )]
    fn validate(&self) -> Result<()> {
        let [time, preset, count, reserved] = self.field;
        if !self.field.iter().all(|value| value.is_finite())
            || !(0.0..crate::lumen::DURATION).contains(&time)
            || (preset != 0.0 && preset != 1.0)
            || (count != MOBILE_LIGHT_COUNT as f32 && count != DESKTOP_LIGHT_COUNT as f32)
            || reserved != 0.0
        {
            return Err(invalid(
                "Lumen emitter uniforms require time in [0, 12), palette 0 or 1, exactly 512 or 2048 lights, and a zero reserved field",
            ));
        }
        Ok(())
    }
}

pub struct EmitterCodec;

impl MaterialCodec for EmitterCodec {
    fn id(&self) -> &'static str {
        MATERIAL_CODEC_ID
    }
    fn version(&self) -> u32 {
        1
    }
    fn validate_parameters(&self, _version: u32, value: &Value) -> Result<()> {
        EmitterParameters::parse(value).map(|_| ())
    }
    fn supports(&self, material: &dyn RenderableMaterialTrait) -> bool {
        material.as_any().is::<EmitterMaterial>()
    }
    fn encode(
        &self,
        material: &dyn RenderableMaterialTrait,
        _texture: &mut dyn FnMut(TextureHandle) -> Result<AssetId>,
    ) -> Result<Value> {
        let material = material
            .as_any()
            .downcast_ref::<EmitterMaterial>()
            .ok_or_else(|| invalid("Lumen emitter codec received another material type"))?;
        let parameters = EmitterParameters {
            field: material.field().to_array(),
            settings: material.settings().into(),
        };
        parameters.validate()?;
        behavior_json_value(&parameters)
    }
    fn decode(
        &self,
        _version: u32,
        value: &Value,
        _texture: &mut dyn FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<Box<dyn RenderableMaterialTrait>> {
        let parameters = EmitterParameters::parse(value)?;
        let material = EmitterMaterial::default().with_field(parameters.field.into());
        *material.settings_mut() = (&parameters.settings).into();
        Ok(Box::new(material))
    }
}

pub fn register(registries: &mut SceneRegistries) -> Result<()> {
    let mut staged = registries.clone();
    staged.behaviors.register(TYPE_ID, 1, LumenCodec)?;
    staged.materials.register(EmitterCodec)?;
    *registries = staged;
    Ok(())
}

fn validate_emitter(assets: &AssetServer, material: MaterialHandle) -> Result<()> {
    if assets
        .materials
        .get(material)
        .is_none_or(|material| material.as_custom::<EmitterMaterial>().is_none())
    {
        return Err(invalid(
            "Lumen Tides requires the shared EmitterMaterial codec",
        ));
    }
    Ok(())
}

fn validate_emitter_node(scene: &Scene, node: NodeHandle, material: MaterialHandle) -> Result<()> {
    if scene
        .mesh(node)
        .is_none_or(|mesh| mesh.material != material)
    {
        return Err(invalid(
            "Lumen emitter node must use its referenced emitter material",
        ));
    }
    Ok(())
}

/// Per-host GPU cache. Scene switches invalidate bindings even when arena slots
/// are reused by a different AssetServer. No field is allocated for other scenes.
#[derive(Default)]
pub struct LumenRenderer {
    field: Option<GpuLightField>,
    identity: Option<(u32, MaterialHandle)>,
    enabled: bool,
    previous_clustered_mode: Option<ClusteredShadingMode>,
}

impl LumenRenderer {
    pub fn prepare(
        &mut self,
        renderer: &mut myth::Renderer,
        scene: &Scene,
        assets: &AssetServer,
    ) -> Result<()> {
        self.enabled = false;
        let mut fields = scene.logic_instances().filter_map(|logic| {
            let any: &dyn Any = logic;
            any.downcast_ref::<LumenLogic>()
        });
        let Some(logic) = fields.next() else {
            self.field = None;
            self.identity = None;
            self.enabled = false;
            self.restore_clustered_mode(renderer);
            return Ok(());
        };
        if fields.next().is_some() {
            self.enabled = false;
            self.restore_clustered_mode(renderer);
            return Err(invalid(
                "Only one Lumen Tides GPU field can be rendered per scene",
            ));
        }
        if let Err(error) = validate_emitter(assets, logic.material)
            .and_then(|()| validate_emitter_node(scene, logic.emitters, logic.material))
            .and_then(|()| logic.parameters.validate())
        {
            self.restore_clustered_mode(renderer);
            return Err(error);
        }
        // Meshes and CPU lights use node-local visibility in Myth. Match that
        // policy so the emitter geometry and its illumination remain aligned.
        if !scene
            .node(logic.emitters)
            .ok_or_else(|| invalid("Lumen emitter node is unavailable"))?
            .visible
        {
            self.restore_clustered_mode(renderer);
            return Ok(());
        }
        // begin_frame chooses clustering from CPU scene lights before its GPU
        // injection callback runs. Retain efficient clustering for the field,
        // then restore the host's original setting when leaving this scene.
        let mode = renderer.settings().clustered_shading;
        if self.previous_clustered_mode.is_none() || mode != ClusteredShadingMode::ForceOn {
            self.previous_clustered_mode = Some(mode);
        }
        renderer.set_clustered_shading_mode(ClusteredShadingMode::ForceOn);
        let identity = (scene.id(), logic.material);
        if self.identity != Some(identity) {
            self.field = Some(GpuLightField::for_material(
                renderer,
                logic.material,
                logic.parameters.count,
            ));
            self.identity = Some(identity);
        }
        let field = self
            .field
            .as_mut()
            .expect("field constructed for scene identity");
        field.set_count(logic.parameters.count);
        field.set_world_transform(
            scene
                .world_transform(logic.emitters)
                .map(Mat4::from)
                .ok_or_else(|| invalid("Lumen emitter transform is unavailable"))?,
        );
        field.update_assets(
            assets,
            logic.parameters.time,
            logic.parameters.preset.index(),
        );
        field.upload(renderer);
        self.enabled = logic.parameters.local_lights;
        Ok(())
    }

    #[must_use]
    pub fn inject<'a>(&'a self, composer: FrameComposer<'a>) -> FrameComposer<'a> {
        // A rejected field (including multiple instances) must install no
        // compute hook at all. Visible materials were validated by their codec.
        if !self.enabled {
            return composer;
        }
        match &self.field {
            Some(field) => field.inject(composer, self.enabled),
            None => composer,
        }
    }

    fn restore_clustered_mode(&mut self, renderer: &mut myth::Renderer) {
        if let Some(mode) = self.previous_clustered_mode.take()
            && renderer.settings().clustered_shading == ClusteredShadingMode::ForceOn
        {
            renderer.set_clustered_shading_mode(mode);
        }
    }
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}
