//! Project-owned behavior. Each scene component has its own elapsed state.
//! Edit freely, then Build / Play project in Myth Editor.
use myth_preview::myth::scene::{BehaviorContext, BehaviorResult, SceneLogic};
use myth_preview::scene_io::*;

struct CustomBehavior {
    rate: f64,
    elapsed: f64,
}

impl SceneLogic for CustomBehavior {
    fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        self.elapsed += f64::from(context.dt()) * self.rate;
        if !self.elapsed.is_finite() {
            return Err("Behavior elapsed time overflowed".into());
        }
        // Implement scene orchestration here using context.scene_mut().
        // Each attached instance owns its own fields; no global singleton is needed.
        Ok(())
    }
}

fn descriptor() -> BehaviorTypeDescriptor {
    BehaviorTypeDescriptor {
        type_id: __TYPE_ID__.into(),
        version: 1,
        name: __DISPLAY_NAME__.into(),
        description: "Project Rust scene behavior with independent elapsed state.".into(),
        owner: BehaviorOwnerPolicy::Scene,
        default_phase: BehaviorPhase::BeforeAnimation,
        defaults: serde_json::json!({"rate": 1.0}),
        default_state: None,
        fields: vec![BehaviorFieldDescriptor {
            name: "rate".into(),
            label: "Time scale".into(),
            description: "Elapsed seconds accumulated per simulation second.".into(),
            kind: BehaviorFieldKind::Float {
                min: Some(0.0),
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
        let valid_state = document.state.as_ref().is_none_or(|state| {
            state.as_object().is_some_and(|fields| fields.len() == 1)
                && state
                    .get("elapsed")
                    .and_then(serde_json::Value::as_f64)
                    .is_some_and(|elapsed| elapsed.is_finite() && elapsed >= 0.0)
        });
        if document
            .params
            .as_object()
            .is_none_or(|params| params.len() != 1)
            || !valid_state
            || !document.node_refs.is_empty()
            || !document.asset_refs.is_empty()
        {
            return Err(SceneIoError::Invalid(
                "Expected rate parameter and optional nonnegative elapsed state".into(),
            ));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        _context: &BehaviorLoadContext<'_>,
    ) -> Result<CustomBehavior> {
        self.validate(document)?;
        Ok(CustomBehavior {
            rate: document.params["rate"].as_f64().unwrap(),
            elapsed: document
                .state
                .as_ref()
                .and_then(|state| state["elapsed"].as_f64())
                .unwrap_or(0.0),
        })
    }

    fn capture(
        &self,
        logic: &CustomBehavior,
        _context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        BehaviorPayload::from_params(&serde_json::json!({"rate": logic.rate}))?
            .with_state(&serde_json::json!({"elapsed": logic.elapsed}))
    }
}

pub fn register(registry: &mut BehaviorRegistry) -> Result<()> {
    registry.register_with_descriptor(__TYPE_ID__, 1, Codec, descriptor())?;
    registry.set_source(__TYPE_ID__, BehaviorSource::new(__SOURCE_PATH__))?;
    Ok(())
}
