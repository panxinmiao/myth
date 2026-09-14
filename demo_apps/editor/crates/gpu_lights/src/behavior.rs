use std::any::Any;

use myth::assets::AssetServer;
use myth::prelude::*;
use myth::resources::Input;
use myth::scene::SceneLogic;
use myth::scene_io::{
    BehaviorAssetField, BehaviorAssetKind, BehaviorCaptureContext, BehaviorCodec, BehaviorDocument,
    BehaviorFieldDescriptor, BehaviorFieldKind, BehaviorLoadContext, BehaviorOwner,
    BehaviorOwnerPolicy, BehaviorPayload, BehaviorPhase, BehaviorTypeDescriptor, Result,
    SceneRegistries, behavior_json_value,
};

use crate::{EmitterMaterial, Parameters, TYPE_ID};

pub struct FieldLogic {
    pub parameters: Parameters,
    pub emitters: NodeHandle,
    pub material: MaterialHandle,
}

impl SceneLogic for FieldLogic {
    fn update(&mut self, _scene: &mut Scene, _input: &Input, dt: f32) {
        if !self.parameters.paused {
            self.parameters.time = ((f64::from(self.parameters.time)
                + f64::from(dt) * f64::from(self.parameters.speed))
            .rem_euclid(f64::from(crate::parameters::DURATION))
                as f32)
                .rem_euclid(crate::parameters::DURATION);
        }
    }
}

/// Includes disabled behaviors: disabling execution freezes time, while the
/// separate Local illumination setting controls whether the field emits light.
#[must_use]
pub fn field_count(scene: &Scene) -> usize {
    scene
        .logic_instances()
        .filter(|logic| {
            let any: &dyn Any = *logic;
            any.is::<FieldLogic>()
        })
        .count()
}

pub struct FieldCodec;

impl BehaviorCodec for FieldCodec {
    type Logic = FieldLogic;

    fn descriptor(&self) -> Option<BehaviorTypeDescriptor> {
        let field = |name: &str, label: &str, kind| BehaviorFieldDescriptor {
            name: name.into(),
            label: label.into(),
            description: String::new(),
            kind,
        };
        let float = |min, max, step| BehaviorFieldKind::Float {
            min: Some(min),
            max: Some(max),
            step,
        };
        Some(BehaviorTypeDescriptor {
            type_id: TYPE_ID.into(), version: 1, name: "GPU light field".into(),
            description: "A Grid or Volume of GPU point lights. One GPU light producer per scene. Node Transform moves the lights and their markers together; shadows are not generated.".into(),
            owner: BehaviorOwnerPolicy::Node,
            default_phase: BehaviorPhase::AfterAnimation,
            defaults: behavior_json_value(&Parameters::default()).expect("finite field defaults"),
            default_state: None,
            fields: vec![
                field("pattern", "Distribution", BehaviorFieldKind::Enum { variants: vec!["grid".into(), "volume".into()] }),
                field("palette", "Palette", BehaviorFieldKind::Enum { variants: vec!["warm".into(), "cool".into(), "custom".into()] }),
                field("color_start", "Custom start color (linear)", BehaviorFieldKind::Color3),
                field("color_end", "Custom end color (linear)", BehaviorFieldKind::Color3),
                field("count", "Light count", BehaviorFieldKind::Int { min: Some(1), max: Some(i64::from(crate::MAX_LIGHTS)) }),
                field("extent", "Field dimensions", BehaviorFieldKind::Vec3),
                field("time", "Loop time (seconds)", float(0.0, 11.999_999, 0.01)),
                field("speed", "Playback speed", float(-100.0, 100.0, 0.01)),
                field("paused", "Pause motion", BehaviorFieldKind::Bool),
                field("motion", "Motion amplitude", float(0.0, 1.0, 0.01)),
                field("intensity", "Intensity per light", float(0.0, 1000.0, 0.01)),
                field("range", "Light range", float(0.001, 1000.0, 0.01)),
                field("emitter_size", "Marker size", float(0.001, 1.0, 0.001)),
                field("local_lights", "Local illumination", BehaviorFieldKind::Bool),
                field("show_emitters", "Visible markers", BehaviorFieldKind::Bool),
            ],
            node_refs: vec![],
            asset_refs: vec![BehaviorAssetField { name: "emitters".into(), label: "Emitter material".into(), required: true, kind: BehaviorAssetKind::Material }],
        })
    }

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()?;
        let parameters: Parameters = serde_json::from_value(document.params.clone())?;
        parameters.validate()?;
        if !matches!(document.owner, BehaviorOwner::Node(_))
            || document.state.is_some()
            || !document.node_refs.is_empty()
            || document.asset_refs.len() != 1
            || document
                .asset_refs
                .get("emitters")
                .map(|reference| reference.kind)
                != Some(BehaviorAssetKind::Material)
        {
            return Err(crate::invalid(
                "GPU field needs an emitter mesh node owner and exactly one 'emitters' material reference",
            ));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<FieldLogic> {
        self.validate(document)?;
        let logic = FieldLogic {
            parameters: serde_json::from_value(document.params.clone())?,
            emitters: context.owner_node()?,
            material: context.material("emitters")?,
        };
        validate_bindings(context.scene(), context.asset_server(), &logic)?;
        update_bounds(context.scene(), context.asset_server(), &logic)?;
        Ok(logic)
    }

    fn capture(
        &self,
        logic: &FieldLogic,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        logic.parameters.validate()?;
        validate_bindings(context.scene(), context.asset_server(), logic)?;
        if context.owner_node()? != logic.emitters {
            return Err(crate::invalid(
                "GPU field ownership must match its emitter node",
            ));
        }
        let mut payload = BehaviorPayload::from_params(&logic.parameters)?;
        payload
            .asset_refs
            .insert("emitters".into(), context.material(logic.material)?);
        Ok(payload)
    }
}

pub(crate) fn validate_bindings(
    scene: &Scene,
    assets: &AssetServer,
    logic: &FieldLogic,
) -> Result<()> {
    let mesh = scene
        .mesh(logic.emitters)
        .filter(|mesh| mesh.material == logic.material)
        .ok_or_else(|| {
            crate::invalid("GPU field's owner must use its referenced emitter material")
        })?;
    if assets
        .materials
        .get(logic.material)
        .is_none_or(|material| material.as_custom::<EmitterMaterial>().is_none())
    {
        return Err(crate::invalid(
            "GPU field requires the registered GPU emitter material",
        ));
    }
    let geometry = assets
        .geometries
        .get(mesh.geometry)
        .ok_or_else(|| crate::invalid("GPU emitter geometry is missing"))?;
    if geometry
        .get_attribute("gpu_light_id")
        .is_none_or(|attribute| {
            attribute.format != myth::VertexFormat::Float32
                || attribute.count < crate::MAX_LIGHTS * 6
        })
    {
        return Err(crate::invalid(
            "GPU field requires its maximum-count geometry with a scalar gpu_light_id attribute",
        ));
    }
    Ok(())
}

pub fn register(registries: &mut SceneRegistries) -> Result<()> {
    let mut staged = registries.clone();
    staged.behaviors.register(TYPE_ID, 1, FieldCodec)?;
    staged.materials.register(crate::MaterialCodec)?;
    *registries = staged;
    Ok(())
}

pub(crate) fn update_bounds(scene: &Scene, assets: &AssetServer, logic: &FieldLogic) -> Result<()> {
    let handle = scene
        .mesh(logic.emitters)
        .ok_or_else(|| crate::invalid("GPU emitter mesh is missing"))?
        .geometry;
    let geometry = assets
        .geometries
        .get(handle)
        .ok_or_else(|| crate::invalid("GPU emitter geometry is missing"))?;
    let bounds = logic.parameters.bounds();
    if geometry.bounding_box.min != bounds.min || geometry.bounding_box.max != bounds.max {
        // Geometry intentionally has no Clone. Its native codec preserves all
        // vertex/index data and resource semantics without mutating shared Arcs.
        // This happens only when dimensions, marker size or motion changes.
        let bytes = myth::assets::native_geometry::encode_geometry(&geometry)
            .map_err(|error| crate::invalid(format!("GPU field bounds capture: {error}")))?;
        let mut updated = myth::assets::native_geometry::decode_geometry(&bytes)
            .map_err(|error| crate::invalid(format!("GPU field bounds restore: {error}")))?;
        updated.set_bounding_volume(bounds);
        assets.geometries.update(handle, updated).ok_or_else(|| {
            crate::invalid("GPU emitter geometry changed while updating its bounds")
        })?;
    }
    Ok(())
}
