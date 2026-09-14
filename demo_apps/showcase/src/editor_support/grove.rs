//! Persisted Memory Grove behavior shared by the editor and project hosts.
//!
//! Geometry and Gaussian data remain normal scene assets. This codec stores
//! only authored controls, independent clocks, and stable node references.

use std::collections::BTreeSet;

use myth::prelude::{NodeHandle, Scene, SceneLogic};
use myth::scene::{BehaviorContext, BehaviorResult};
use myth_scene_io::{
    BehaviorCaptureContext, BehaviorCodec, BehaviorDocument, BehaviorFieldDescriptor,
    BehaviorFieldKind, BehaviorLoadContext, BehaviorNodeField, BehaviorOwnerPolicy,
    BehaviorPayload, BehaviorPhase, BehaviorTypeDescriptor, Result, SceneIoError,
};
use serde::{Deserialize, Serialize};

use crate::grove::{GroveRig, ShadowMode};

pub const TYPE_ID: &str = "showcase.memory-grove";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroveShadows {
    Natural,
    Off,
    MeshToLeaves,
    LeavesToMesh,
}

impl From<GroveShadows> for ShadowMode {
    fn from(value: GroveShadows) -> Self {
        match value {
            GroveShadows::Natural => Self::Natural,
            GroveShadows::Off => Self::Off,
            GroveShadows::MeshToLeaves => Self::MeshToLeaves,
            GroveShadows::LeavesToMesh => Self::LeavesToMesh,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroveParams {
    pub reveal: bool,
    pub reveal_seconds: f32,
    pub points: bool,
    pub move_light: bool,
    pub light_loop_seconds: f32,
    pub shadow_mode: GroveShadows,
}

impl Default for GroveParams {
    fn default() -> Self {
        Self {
            reveal: true,
            reveal_seconds: crate::grove::REVEAL_SECONDS,
            points: false,
            move_light: false,
            light_loop_seconds: crate::grove::LOOP_SECONDS,
            shadow_mode: GroveShadows::Natural,
        }
    }
}

impl GroveParams {
    pub fn validate(&self) -> Result<()> {
        if !self.reveal_seconds.is_finite()
            || !(0.01..=3600.0).contains(&self.reveal_seconds)
            || !self.light_loop_seconds.is_finite()
            || !(0.01..=3600.0).contains(&self.light_loop_seconds)
        {
            return Err(invalid(
                "reveal and light durations must be within 0.01..=3600 seconds",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroveState {
    pub reveal_time: f32,
    pub light_time: f32,
}

impl GroveState {
    fn validate(self, params: &GroveParams) -> Result<()> {
        if !self.reveal_time.is_finite()
            || !(0.0..=params.reveal_seconds).contains(&self.reveal_time)
            || !self.light_time.is_finite()
            || !(0.0..params.light_loop_seconds).contains(&self.light_time)
        {
            return Err(invalid(
                "playback clocks are outside their authored durations",
            ));
        }
        Ok(())
    }
}

pub struct GroveBehavior {
    pub params: GroveParams,
    pub state: GroveState,
    rig: GroveRig,
    root: NodeHandle,
    stage: Option<NodeHandle>,
    has_runtime_state: bool,
}

impl GroveBehavior {
    fn present(&self, scene: &mut Scene) {
        let progress = if self.params.reveal {
            self.state.reveal_time / self.params.reveal_seconds
        } else {
            1.0
        };
        self.rig.present(scene, progress, self.params.points);
        if self.params.move_light {
            let phase = (self.state.light_time / self.params.light_loop_seconds
                * std::f32::consts::TAU)
                .sin();
            self.rig.set_light(scene, phase);
        }
    }
}

impl SceneLogic for GroveBehavior {
    fn on_start(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        self.has_runtime_state = true;
        let meshes = descendant_meshes(context.scene(), self.root);
        self.rig.apply_shadows_to(
            context.scene_mut(),
            self.params.shadow_mode.into(),
            &meshes,
            self.stage,
        );
        self.present(context.scene_mut());
        Ok(())
    }

    fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        let dt = context.dt();
        if dt.is_finite() && dt > 0.0 {
            if self.params.reveal {
                self.state.reveal_time =
                    (self.state.reveal_time + dt).min(self.params.reveal_seconds);
            }
            if self.params.move_light {
                // Reducing dt first prevents overflow and keeps saved clocks bounded.
                self.state.light_time = (self.state.light_time
                    + dt.rem_euclid(self.params.light_loop_seconds))
                .rem_euclid(self.params.light_loop_seconds);
            }
        }
        self.present(context.scene_mut());
        Ok(())
    }
}

fn descendant_meshes(scene: &Scene, root: NodeHandle) -> Vec<NodeHandle> {
    let mut pending = vec![root];
    let mut visited = std::collections::HashSet::new();
    let mut meshes = Vec::new();
    while let Some(handle) = pending.pop() {
        if !visited.insert(handle) {
            continue;
        }
        if let Some(node) = scene.node(handle) {
            pending.extend_from_slice(node.children());
            if scene.meshes.contains_key(handle) {
                meshes.push(handle);
            }
        }
    }
    meshes
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GroveCodec;

impl BehaviorCodec for GroveCodec {
    type Logic = GroveBehavior;

    fn descriptor(&self) -> Option<BehaviorTypeDescriptor> {
        Some(descriptor())
    }

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()?;
        let (params, state) = decode(document)?;
        params.validate()?;
        state.validate(&params)?;
        let required: BTreeSet<_> = ["root", "camera", "canopy", "key"].into_iter().collect();
        if !document.asset_refs.is_empty()
            || !required
                .iter()
                .all(|name| document.node_refs.contains_key(*name))
            || document
                .node_refs
                .keys()
                .any(|name| !required.contains(name.as_str()) && name != "stage")
        {
            return Err(invalid(
                "requires root, camera, canopy and key node references, optional stage, and no asset references",
            ));
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<GroveBehavior> {
        self.validate(document)?;
        let (params, state) = decode(document)?;
        let root = context.node("root")?;
        let camera = context.node("camera")?;
        let canopy = context.node("canopy")?;
        let key = context.node("key")?;
        let backdrop = document
            .node_refs
            .contains_key("stage")
            .then(|| context.node("stage"))
            .transpose()?;
        if context.scene().cameras.get(camera).is_none()
            || context.scene().gaussian_instance(canopy).is_none()
            || context.scene().light(key).is_none()
        {
            return Err(invalid(
                "camera, canopy and key must contain camera, Gaussian and light components",
            ));
        }
        if let Some(backdrop) = backdrop
            && !descendant_meshes(context.scene(), root).contains(&backdrop)
        {
            return Err(invalid(
                "stage must be a mesh inside the referenced model root",
            ));
        }
        Ok(GroveBehavior {
            params,
            state,
            rig: GroveRig::from_nodes(camera, canopy, key, false),
            root,
            stage: backdrop,
            has_runtime_state: document.state.is_some(),
        })
    }

    fn capture(
        &self,
        logic: &GroveBehavior,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        logic.params.validate()?;
        logic.state.validate(&logic.params)?;
        let mut payload = BehaviorPayload::from_params(&logic.params)?;
        if logic.has_runtime_state {
            payload = payload.with_state(&logic.state)?;
        }
        for (name, handle) in [
            ("root", logic.root),
            ("camera", logic.rig.camera),
            ("canopy", logic.rig.canopy),
            ("key", logic.rig.key),
        ] {
            payload
                .node_refs
                .insert(name.into(), context.node_id(handle)?);
        }
        if let Some(stage) = logic.stage {
            payload
                .node_refs
                .insert("stage".into(), context.node_id(stage)?);
        }
        Ok(payload)
    }
}

fn decode(document: &BehaviorDocument) -> Result<(GroveParams, GroveState)> {
    let params = serde_json::from_value(document.params.clone())
        .map_err(|error| invalid(error.to_string()))?;
    let state = document
        .state
        .clone()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| invalid(error.to_string()))?
        .unwrap_or_default();
    Ok((params, state))
}

#[must_use]
pub fn descriptor() -> BehaviorTypeDescriptor {
    let mut descriptor = BehaviorTypeDescriptor::opaque(TYPE_ID, 1);
    descriptor.name = "Memory Grove / Canopy and light".into();
    descriptor.description = "One-shot leaf reveal, point comparison, moving key light and four shadow comparisons. Model meshes are scoped to the referenced root.".into();
    descriptor.owner = BehaviorOwnerPolicy::Scene;
    descriptor.default_phase = BehaviorPhase::AfterAnimation;
    descriptor.defaults =
        serde_json::to_value(GroveParams::default()).expect("finite showcase defaults");
    descriptor.fields = vec![
        field(
            "reveal",
            "Reveal on play",
            "A single reveal; once complete the exact formed canopy remains.",
            BehaviorFieldKind::Bool,
        ),
        field(
            "reveal_seconds",
            "Reveal duration",
            "Seconds from the first leaf points to the formed canopy.",
            duration(),
        ),
        field(
            "points",
            "Show points",
            "Compare sparse spherical points with formed oriented leaves.",
            BehaviorFieldKind::Bool,
        ),
        field(
            "move_light",
            "Move key light",
            "Move the key through the reference light arc.",
            BehaviorFieldKind::Bool,
        ),
        field(
            "light_loop_seconds",
            "Light loop duration",
            "Seconds per complete key-light oscillation.",
            duration(),
        ),
        field(
            "shadow_mode",
            "Shadow comparison",
            "Natural, no shadows, meshes onto leaves, or leaves onto meshes.",
            BehaviorFieldKind::Enum {
                variants: ["natural", "off", "mesh_to_leaves", "leaves_to_mesh"]
                    .map(str::to_owned)
                    .into(),
            },
        ),
    ];
    descriptor.node_refs = [
        ("root", "Model root", true),
        ("camera", "Scene camera", true),
        ("canopy", "Leaf canopy", true),
        ("key", "Key light", true),
        ("stage", "Backdrop (never casts)", false),
    ]
    .map(|(name, label, required)| BehaviorNodeField {
        name: name.into(),
        label: label.into(),
        required,
    })
    .into();
    descriptor
}

fn field(
    name: &str,
    label: &str,
    description: &str,
    kind: BehaviorFieldKind,
) -> BehaviorFieldDescriptor {
    BehaviorFieldDescriptor {
        name: name.into(),
        label: label.into(),
        description: description.into(),
        kind,
    }
}

fn duration() -> BehaviorFieldKind {
    BehaviorFieldKind::Float {
        min: Some(0.01),
        max: Some(3600.0),
        step: 0.1,
    }
}

pub fn register(registries: &mut myth_scene_io::SceneRegistries) -> Result<()> {
    registries.behaviors.register(TYPE_ID, 1, GroveCodec)
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(format!("Memory Grove: {}", message.into()))
}
