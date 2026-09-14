//! Persistent Prism Folio optical comparison. Materials remain editable assets.

use myth::prelude::{NodeHandle, Scene};
use myth::scene::{BehaviorContext, BehaviorResult, SceneLogic};
use myth_scene_io::{
    BehaviorAssetField, BehaviorAssetKind, BehaviorCaptureContext, BehaviorCodec, BehaviorDocument,
    BehaviorFieldDescriptor, BehaviorFieldKind, BehaviorLoadContext, BehaviorNodeField,
    BehaviorOwnerPolicy, BehaviorPayload, BehaviorPhase, BehaviorTypeDescriptor, Result,
    SceneIoError, SceneRegistries,
};
use serde::{Deserialize, Serialize};

use crate::prism::GlassMaterials;

pub const TYPE_ID: &str = "showcase.prism_optics";
pub const PAGES: [&str; 3] = ["clear", "violet", "amber"];

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Params {
    dispersion: bool,
}

pub struct PrismOptics {
    pages: [NodeHandle; 3],
    glass: GlassMaterials,
    params: Params,
}

impl PrismOptics {
    fn apply(&self, scene: &mut Scene) -> BehaviorResult {
        self.glass
            .apply_nodes(scene, self.pages, self.params.dispersion)
            .map_err(Into::into)
    }
}

impl SceneLogic for PrismOptics {
    fn on_start(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        self.apply(context.scene_mut())
    }
}

#[must_use]
pub fn descriptor() -> BehaviorTypeDescriptor {
    BehaviorTypeDescriptor {
        type_id: TYPE_ID.into(),
        version: 1,
        name: "Prism Folio · Optical comparison".into(),
        description: "Select the original glass material variants. Edit their IOR, absorption, roughness and dispersion in Material Assets. Page motion is the ordinary Folio_Cycle animation.".into(),
        owner: BehaviorOwnerPolicy::Scene,
        default_phase: BehaviorPhase::BeforeAnimation,
        defaults: serde_json::json!({"dispersion": true}),
        default_state: None,
        fields: vec![BehaviorFieldDescriptor {
            name: "dispersion".into(),
            label: "Chromatic dispersion".into(),
            description: "Use the dispersive material set when playback starts; disable for the original A/B comparison.".into(),
            kind: BehaviorFieldKind::Bool,
        }],
        node_refs: PAGES.into_iter().map(|name| BehaviorNodeField {
            name: name.into(), label: format!("{name} glass page"), required: true,
        }).collect(),
        asset_refs: ["on", "off"].into_iter().flat_map(|variant| {
            PAGES.into_iter().map(move |page| BehaviorAssetField {
                name: format!("{page}_{variant}"),
                label: format!("{page} / dispersion {variant}"),
                required: true,
                kind: BehaviorAssetKind::Material,
            })
        }).collect(),
    }
}

pub struct Codec;

impl BehaviorCodec for Codec {
    type Logic = PrismOptics;

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        descriptor().validate_document(document)?;
        serde_json::from_value::<Params>(document.params.clone())
            .map_err(|error| SceneIoError::Invalid(error.to_string()))?;
        if document.state.is_some()
            || document.node_refs.len() != 3
            || document.asset_refs.len() != 6
        {
            return Err(SceneIoError::Invalid(
                "Prism optics has unexpected state or references".into(),
            ));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<Self::Logic> {
        self.validate(document)?;
        let mut pages = Vec::new();
        let mut on = Vec::new();
        let mut off = Vec::new();
        for page in PAGES {
            let node = context.node(page)?;
            if context.scene().mesh(node).is_none() {
                return Err(SceneIoError::Invalid(format!(
                    "Prism {page} reference must have a mesh"
                )));
            }
            pages.push(node);
            on.push(context.material(&format!("{page}_on"))?);
            off.push(context.material(&format!("{page}_off"))?);
        }
        Ok(PrismOptics {
            pages: pages.try_into().expect("three page bindings"),
            glass: GlassMaterials::from_handles(
                on.try_into().expect("three on materials"),
                off.try_into().expect("three off materials"),
            ),
            params: serde_json::from_value(document.params.clone())
                .map_err(|error| SceneIoError::Invalid(error.to_string()))?,
        })
    }

    fn capture(
        &self,
        logic: &Self::Logic,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        let mut payload = BehaviorPayload::from_params(&logic.params)?;
        for (index, page) in PAGES.into_iter().enumerate() {
            payload
                .node_refs
                .insert(page.into(), context.node_id(logic.pages[index])?);
            for (variant, dispersion) in [("on", true), ("off", false)] {
                payload.asset_refs.insert(
                    format!("{page}_{variant}"),
                    context.material(logic.glass.handles(dispersion)[index])?,
                );
            }
        }
        Ok(payload)
    }
}

pub fn register(registries: &mut SceneRegistries) -> Result<()> {
    registries
        .behaviors
        .register_with_descriptor(TYPE_ID, 1, Codec, descriptor())
}
