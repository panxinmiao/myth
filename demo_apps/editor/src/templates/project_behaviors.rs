//! Edit this file, then Build / Play in Myth Editor. Only the project host restarts.
use myth_preview::myth::prelude::*;
use myth_preview::myth::scene::SceneLogic;
use myth_preview::myth::resources::Input;
use myth_preview::scene_io::*;

struct ProjectSpinner {
    target: NodeHandle,
    speed: f32,
}

impl SceneLogic for ProjectSpinner {
    fn update(&mut self, scene: &mut Scene, _input: &Input, dt: f32) {
        scene.edit_node_transform(self.target, |transform| {
            transform.rotation *= Quat::from_rotation_y(self.speed * dt);
        });
    }
}

struct SpinnerCodec;

impl BehaviorCodec for SpinnerCodec {
    type Logic = ProjectSpinner;

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()?;
        let speed = document.params.get("speed").and_then(serde_json::Value::as_f64);
        if !matches!(document.owner, BehaviorOwner::Node(_))
            || !speed.is_some_and(|speed| speed.is_finite() && speed.abs() <= 100.0)
            || document.params.as_object().is_none_or(|params| params.len() != 1)
            || document.state.is_some() || !document.node_refs.is_empty() || !document.asset_refs.is_empty()
        {
            return Err(SceneIoError::Invalid("Project Spinner requires a node owner and speed in -100..100".into()));
        }
        Ok(())
    }

    fn restore(&self, document: &BehaviorDocument, context: &BehaviorLoadContext<'_>) -> Result<ProjectSpinner> {
        self.validate(document)?;
        Ok(ProjectSpinner { target: context.owner_node()?, speed: document.params["speed"].as_f64().unwrap() as f32 })
    }

    fn capture(&self, logic: &ProjectSpinner, _context: &BehaviorCaptureContext<'_>) -> Result<BehaviorPayload> {
        BehaviorPayload::from_params(&serde_json::json!({"speed": logic.speed}))
    }
}

pub fn registries() -> Result<SceneRegistries> {
    let mut registries = SceneRegistries::default();
    register_standard_behaviors(&mut registries.behaviors)?;
    showcase::editor_support::register(&mut registries)?;
    registries.behaviors.register_with_descriptor("project.spinner", 1, SpinnerCodec, BehaviorTypeDescriptor {
        type_id: "project.spinner".into(), version: 1,
        name: "Project Spinner".into(), description: "A native Rust behavior defined by this project.".into(),
        owner: BehaviorOwnerPolicy::Node, default_phase: BehaviorPhase::BeforeAnimation,
        defaults: serde_json::json!({"speed":1.0}), default_state: None,
        fields: vec![BehaviorFieldDescriptor {
            name: "speed".into(), label: "Speed (radians / second)".into(), description: "Signed local Y rotation speed.".into(),
            kind: BehaviorFieldKind::Float { min: Some(-100.0), max: Some(100.0), step: 0.05 },
        }],
        node_refs: vec![], asset_refs: vec![],
    })?;
    registries.behaviors.set_source("project.spinner", BehaviorSource::new("src/behaviors.rs"))?;
    Ok(registries)
}

// Keep this adapter when adding project behaviors: it supplies the same built-in
// scene capabilities as the editor. Generic GPU lights are provided by the host.
#[derive(Default)]
struct BuiltinRenderer(showcase::editor_support::lumen::LumenRenderer);

impl myth_preview::PreviewRenderExtension for BuiltinRenderer {
    fn prepare(&mut self, renderer: &mut myth_preview::myth::Renderer, scene: &Scene,
        assets: &myth_preview::myth::assets::AssetServer) -> myth_preview::Result<()> {
        self.0.prepare(renderer, scene, assets)?;
        Ok(())
    }

    fn inject<'a>(&'a self, frame: myth_preview::myth::renderer::graph::composer::FrameComposer<'a>)
        -> myth_preview::myth::renderer::graph::composer::FrameComposer<'a> {
        self.0.inject(frame)
    }
}

pub fn run(registries: SceneRegistries) -> myth_preview::Result<()> {
    myth_preview::run_with_extension(registries, BuiltinRenderer::default())
}
