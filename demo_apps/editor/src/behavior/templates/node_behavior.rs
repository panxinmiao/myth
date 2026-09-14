//! Project-owned behavior. Edit freely, then Build / Play project in Myth Editor.
use myth_preview::myth::{
    prelude::*,
    scene::{BehaviorContext, BehaviorResult, SceneLogic},
};
use myth_preview::scene_io::*;

struct CustomBehavior {
    target: NodeHandle,
    speed: f32,
}

impl SceneLogic for CustomBehavior {
    fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        let angle = self.speed * context.dt();
        context.edit_transform(self.target, |transform| {
            transform.rotation *= Quat::from_rotation_y(angle);
        });
        Ok(())
    }
}

fn descriptor() -> BehaviorTypeDescriptor {
    BehaviorTypeDescriptor {
        type_id: __TYPE_ID__.into(),
        version: 1,
        name: __DISPLAY_NAME__.into(),
        description: "Project Rust behavior attached to an individual node.".into(),
        owner: BehaviorOwnerPolicy::Node,
        default_phase: BehaviorPhase::BeforeAnimation,
        defaults: serde_json::json!({"speed": 1.0}),
        default_state: None,
        fields: vec![BehaviorFieldDescriptor {
            name: "speed".into(),
            label: "Speed (radians / second)".into(),
            description: "Signed rotation speed around the owner's local Y axis.".into(),
            kind: BehaviorFieldKind::Float {
                min: Some(-100.0),
                max: Some(100.0),
                step: 0.05,
            },
        }],
        node_refs: vec![],
        asset_refs: vec![],
    }
}

struct Codec;

impl BehaviorCodec for Codec {
    type Logic = CustomBehavior;

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        descriptor().validate_document(document)?;
        if document
            .params
            .as_object()
            .is_none_or(|params| params.len() != 1)
            || document.state.is_some()
            || !document.node_refs.is_empty()
            || !document.asset_refs.is_empty()
        {
            return Err(SceneIoError::Invalid(
                "Unexpected behavior parameters, state or references".into(),
            ));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<CustomBehavior> {
        self.validate(document)?;
        Ok(CustomBehavior {
            target: context.owner_node()?,
            speed: document.params["speed"].as_f64().unwrap() as f32,
        })
    }

    fn capture(
        &self,
        logic: &CustomBehavior,
        _context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        BehaviorPayload::from_params(&serde_json::json!({"speed": logic.speed}))
    }
}

pub fn register(registry: &mut BehaviorRegistry) -> Result<()> {
    registry.register_with_descriptor(__TYPE_ID__, 1, Codec, descriptor())?;
    registry.set_source(__TYPE_ID__, BehaviorSource::new(__SOURCE_PATH__))?;
    Ok(())
}
