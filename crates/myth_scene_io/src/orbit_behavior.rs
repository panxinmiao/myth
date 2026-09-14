//! Serializable, node-owned Orbit camera behavior using the same controller as
//! native applications. Input is supplied by the host; no window dependency.

use glam::{Affine3A, Quat, Vec2, Vec3};
use myth_core::{NodeHandle, Transform};
use myth_scene::orbit_controls::{OrbitControls, OrbitControlsState};
use myth_scene::{BehaviorContext, BehaviorResult, SceneLogic};
use serde::{Deserialize, Serialize};

use crate::{
    BehaviorCaptureContext, BehaviorCodec, BehaviorDocument, BehaviorFieldDescriptor,
    BehaviorFieldKind, BehaviorLoadContext, BehaviorOwner, BehaviorPayload, BehaviorPhase,
    BehaviorTypeDescriptor, Result, SceneDocument, SceneIoError,
};

pub const ORBIT_CAMERA_TYPE: &str = "myth.orbit-camera";

/// Angles in the authoring form are degrees; distance and target use world units.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrbitCameraParams {
    /// World target, or a world-space offset when the optional target node is set.
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub enable_rotate: bool,
    pub enable_pan: bool,
    pub enable_zoom: bool,
    pub rotate_speed: f32,
    pub pan_speed: f32,
    pub zoom_speed: f32,
    pub enable_damping: bool,
    pub damping_factor: f32,
    pub zoom_damping_factor: f32,
    pub min_distance: f32,
    pub max_distance: f32,
    pub min_polar_degrees: f32,
    pub max_polar_degrees: f32,
    pub limit_azimuth: bool,
    pub min_azimuth_degrees: f32,
    pub max_azimuth_degrees: f32,
}

impl Default for OrbitCameraParams {
    fn default() -> Self {
        Self {
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            enable_rotate: true,
            enable_pan: true,
            enable_zoom: true,
            rotate_speed: 0.1,
            pan_speed: 1.0,
            zoom_speed: 1.0,
            enable_damping: true,
            damping_factor: 0.05,
            zoom_damping_factor: 0.1,
            min_distance: 0.01,
            max_distance: 100_000.0,
            min_polar_degrees: 0.0,
            max_polar_degrees: 180.0,
            limit_azimuth: false,
            min_azimuth_degrees: -180.0,
            max_azimuth_degrees: 180.0,
        }
    }
}

impl OrbitCameraParams {
    pub fn validate(&self) -> Result<()> {
        let up = Vec3::from_array(self.up);
        if !self.target.iter().chain(&self.up).all(|v| v.is_finite())
            || ![
                self.rotate_speed,
                self.pan_speed,
                self.zoom_speed,
                self.damping_factor,
                self.zoom_damping_factor,
                self.min_distance,
                self.max_distance,
                self.min_polar_degrees,
                self.max_polar_degrees,
                self.min_azimuth_degrees,
                self.max_azimuth_degrees,
            ]
            .iter()
            .all(|v| v.is_finite())
            || !up.length_squared().is_finite()
            || up.length_squared() < 1.0e-12
            || self.rotate_speed < 0.0
            || self.pan_speed < 0.0
            || self.zoom_speed < 0.0
            || !(0.0..=1.0).contains(&self.damping_factor)
            || !(0.0..=1.0).contains(&self.zoom_damping_factor)
            || self.min_distance <= 0.0
            || self.max_distance < self.min_distance
            || !(0.0..=180.0).contains(&self.min_polar_degrees)
            || !(self.min_polar_degrees..=180.0).contains(&self.max_polar_degrees)
            || self.min_azimuth_degrees > self.max_azimuth_degrees
        {
            return Err(invalid(
                "requires finite target/up, nonnegative speeds, positive ordered distance limits, and ordered angle limits",
            ));
        }
        Ok(())
    }

    fn controls(&self, position: Vec3, target: Vec3) -> OrbitControls {
        let mut controls =
            OrbitControls::new_with_axis(position, target, Vec3::from_array(self.up));
        controls.enable_rotate = self.enable_rotate;
        controls.enable_pan = self.enable_pan;
        controls.enable_zoom = self.enable_zoom;
        controls.rotate_speed = self.rotate_speed;
        controls.pan_speed = self.pan_speed;
        controls.zoom_speed = self.zoom_speed;
        controls.enable_damping = self.enable_damping;
        controls.damping_factor = self.damping_factor;
        controls.zoom_damping_factor = self.zoom_damping_factor;
        controls.min_distance = self.min_distance;
        controls.max_distance = self.max_distance;
        controls.min_polar_angle = self.min_polar_degrees.to_radians();
        controls.max_polar_angle = self.max_polar_degrees.to_radians();
        if self.limit_azimuth {
            controls.min_azimuth_angle = self.min_azimuth_degrees.to_radians();
            controls.max_azimuth_angle = self.max_azimuth_degrees.to_radians();
        }
        controls
    }
}

/// Exact orbit frame and damping continuation. The node already stores the
/// visible camera transform; the last position detects external animation edits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrbitCameraState {
    pub target: [f32; 3],
    pub orbit_up: [f32; 3],
    pub orbit_to_world: [f32; 4],
    pub spherical: [f32; 3],
    pub angular_delta: [f32; 2],
    pub pan_offset: [f32; 3],
    pub target_radius: f32,
    pub anchor_target: [f32; 3],
    pub last_position: [f32; 3],
}

impl OrbitCameraState {
    fn controller_state(&self) -> OrbitControlsState {
        OrbitControlsState {
            target: Vec3::from_array(self.target),
            orbit_up: Vec3::from_array(self.orbit_up),
            orbit_to_world: Quat::from_array(self.orbit_to_world),
            spherical: Vec3::from_array(self.spherical),
            angular_delta: Vec2::from_array(self.angular_delta),
            pan_offset: Vec3::from_array(self.pan_offset),
            target_radius: self.target_radius,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self
            .anchor_target
            .iter()
            .chain(&self.last_position)
            .all(|v| v.is_finite())
        {
            return Err(invalid("state contains a nonfinite camera or target"));
        }
        OrbitControls::new(Vec3::Z, Vec3::ZERO)
            .restore(self.controller_state())
            .map_err(invalid)
    }

    fn capture(controls: &OrbitControls, anchor: Vec3, position: Vec3) -> Self {
        let state = controls.snapshot();
        Self {
            target: state.target.to_array(),
            orbit_up: state.orbit_up.to_array(),
            orbit_to_world: state.orbit_to_world.to_array(),
            spherical: state.spherical.to_array(),
            angular_delta: state.angular_delta.to_array(),
            pan_offset: state.pan_offset.to_array(),
            target_radius: state.target_radius,
            anchor_target: anchor.to_array(),
            last_position: position.to_array(),
        }
    }
}

pub struct OrbitCamera {
    pub owner: NodeHandle,
    pub target_node: Option<NodeHandle>,
    pub params: OrbitCameraParams,
    controls: Option<OrbitControls>,
    state: Option<OrbitCameraState>,
}

impl SceneLogic for OrbitCamera {
    fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
        // Inactive cameras must not react to the same mouse gesture. A paused
        // host does not call update; zero-time pose evaluation is also inert.
        let dt = context.dt();
        if context.scene().active_camera != Some(self.owner)
            || !dt.is_finite()
            || dt <= 0.0
            || !context.input().is_focused()
            || context.input().focus_lost_this_frame()
        {
            return Ok(());
        }
        let camera = context
            .scene()
            .camera(self.owner)
            .ok_or("Orbit owner is no longer a camera")?;
        let fov = camera.fov();
        let ortho_size = (camera.projection_type()
            == myth_scene::camera::ProjectionType::Orthographic)
            .then(|| camera.ortho_size());
        let world = context
            .world_transform(self.owner)
            .ok_or("Orbit camera was removed")?;
        let position = Vec3::from(world.translation);
        let mut anchor = Vec3::from_array(self.params.target);
        if let Some(target) = self.target_node {
            anchor += Vec3::from(
                context
                    .world_transform(target)
                    .ok_or("Orbit target was removed")?
                    .translation,
            );
        }
        let parent_node = context
            .scene()
            .node(self.owner)
            .and_then(myth_scene::Node::parent);
        let parent = parent_node
            .and_then(|node| context.world_transform(node))
            .unwrap_or(Affine3A::IDENTITY);
        let inverse = parent.inverse();
        if !position.is_finite() || !anchor.is_finite() || !inverse.is_finite() {
            return Err("Orbit camera requires finite, invertible parent transforms".into());
        }
        if self.controls.is_none() {
            let mut controls = self.params.controls(position, anchor);
            if let Some(state) = &self.state {
                controls.restore(state.controller_state())?;
            }
            self.controls = Some(controls);
        }
        let controls = self.controls.as_mut().expect("initialized above");
        if let Some(state) = &self.state {
            let previous = Vec3::from_array(state.last_position);
            let movement = anchor - Vec3::from_array(state.anchor_target);
            // A moving target carries the orbit and any accumulated user pan.
            controls.set_target(controls.target() + movement);
            if position.distance_squared(previous) > 1.0e-8 {
                // Another behavior/animation authored a new camera pose. Rebase
                // without snapping back to an earlier controller position.
                *controls = self.params.controls(position, controls.target());
            }
        }
        let mut pose = Transform::new();
        pose.position = position;
        let (_, rotation, _) = world.to_scale_rotation_translation();
        pose.rotation = rotation.normalize();
        let old_radius = controls
            .snapshot()
            .spherical
            .x
            .max(self.params.min_distance);
        let pan_fov = ortho_size.map_or(fov, |half_height| 2.0 * (half_height / old_radius).atan());
        // Pointer deltas describe one observed gesture, not all the time a
        // suspended host missed. Bound its integration so dt * 60 and pending
        // damping cannot overflow after a long frame; scene clocks keep dt.
        controls.update(&mut pose, context.input(), pan_fov, dt.min(1.0));
        let new_ortho_size =
            ortho_size.map(|size| size * controls.snapshot().spherical.x / old_radius);
        let local_position = inverse.transform_point3(pose.position);
        let local_target = inverse.transform_point3(pose.position + pose.rotation * Vec3::NEG_Z);
        let local_up = inverse
            .transform_vector3(pose.rotation * Vec3::Y)
            .normalize_or_zero();
        if !local_position.is_finite()
            || !local_target.is_finite()
            || !local_up.is_finite()
            || new_ortho_size.is_some_and(|size| !size.is_finite() || size <= 0.0)
            || local_position.distance_squared(local_target) <= 1.0e-12
            || local_up.length_squared() <= 1.0e-12
        {
            return Err("Orbit camera produced an invalid pose".into());
        }
        context
            .scene_mut()
            .edit_camera_bundle(self.owner, |transform, camera| {
                transform.position = local_position;
                transform.look_at(local_target, local_up);
                if let Some(size) = new_ortho_size {
                    camera.set_ortho_size_continuous(size);
                }
            });
        self.state = Some(OrbitCameraState::capture(controls, anchor, pose.position));
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OrbitCameraCodec;

impl BehaviorCodec for OrbitCameraCodec {
    type Logic = OrbitCamera;

    fn descriptor(&self) -> Option<BehaviorTypeDescriptor> {
        Some(orbit_camera_descriptor())
    }

    fn validate(&self, document: &BehaviorDocument) -> Result<()> {
        document.validate()?;
        let params: OrbitCameraParams = serde_json::from_value(document.params.clone())?;
        params.validate()?;
        if !matches!(document.owner, BehaviorOwner::Node(_))
            || document.node_refs.keys().any(|key| key != "target")
            || !document.asset_refs.is_empty()
        {
            return Err(invalid(
                "requires a camera node owner and at most one optional target node",
            ));
        }
        if let Some(state) = &document.state {
            serde_json::from_value::<OrbitCameraState>(state.clone())?.validate()?;
        }
        Ok(())
    }

    fn restore(
        &self,
        document: &BehaviorDocument,
        context: &BehaviorLoadContext<'_>,
    ) -> Result<OrbitCamera> {
        self.validate(document)?;
        let owner = context.owner_node()?;
        if context.scene().camera(owner).is_none() {
            return Err(invalid("owner must have a camera component"));
        }
        let target_node = document
            .node_refs
            .contains_key("target")
            .then(|| context.node("target"))
            .transpose()?;
        let mut ancestor = target_node;
        while let Some(node) = ancestor {
            if node == owner {
                return Err(invalid(
                    "target cannot be the camera or one of its descendants",
                ));
            }
            ancestor = context
                .scene()
                .node(node)
                .and_then(myth_scene::Node::parent);
        }
        Ok(OrbitCamera {
            owner,
            target_node,
            params: serde_json::from_value(document.params.clone())?,
            controls: None,
            state: document
                .state
                .clone()
                .map(serde_json::from_value)
                .transpose()?,
        })
    }

    fn capture(
        &self,
        logic: &OrbitCamera,
        context: &BehaviorCaptureContext<'_>,
    ) -> Result<BehaviorPayload> {
        if logic.owner != context.owner_node()? {
            return Err(invalid("owner disagrees with runtime metadata"));
        }
        logic.params.validate()?;
        let mut payload = BehaviorPayload::from_params(&logic.params)?;
        if let Some(state) = &logic.state {
            state.validate()?;
            payload = payload.with_state(state)?;
        }
        if let Some(target) = logic.target_node {
            payload
                .node_refs
                .insert("target".into(), context.node_id(target)?);
        }
        Ok(payload)
    }
}

#[must_use]
pub fn orbit_camera_descriptor() -> BehaviorTypeDescriptor {
    let mut fields = vec![
        field(
            "target",
            "World target / target offset",
            BehaviorFieldKind::Vec3,
        ),
        field("up", "World up axis", BehaviorFieldKind::Vec3),
    ];
    for (key, label) in [
        ("enable_rotate", "Rotate: left drag"),
        ("enable_pan", "Pan: right drag"),
        ("enable_zoom", "Zoom: wheel"),
        ("enable_damping", "Smooth damping"),
        ("limit_azimuth", "Limit azimuth"),
    ] {
        fields.push(field(key, label, BehaviorFieldKind::Bool));
    }
    for (key, label, min, max, step) in [
        ("rotate_speed", "Rotation speed", Some(0.0), None, 0.01),
        ("pan_speed", "Pan speed", Some(0.0), None, 0.05),
        ("zoom_speed", "Zoom speed", Some(0.0), None, 0.05),
        (
            "damping_factor",
            "Rotation damping",
            Some(0.0),
            Some(1.0),
            0.01,
        ),
        (
            "zoom_damping_factor",
            "Zoom damping",
            Some(0.0),
            Some(1.0),
            0.01,
        ),
        ("min_distance", "Minimum distance", Some(0.0001), None, 0.1),
        ("max_distance", "Maximum distance", Some(0.0001), None, 1.0),
        (
            "min_polar_degrees",
            "Minimum polar angle (degrees)",
            Some(0.0),
            Some(180.0),
            1.0,
        ),
        (
            "max_polar_degrees",
            "Maximum polar angle (degrees)",
            Some(0.0),
            Some(180.0),
            1.0,
        ),
        (
            "min_azimuth_degrees",
            "Minimum azimuth (degrees)",
            None,
            None,
            1.0,
        ),
        (
            "max_azimuth_degrees",
            "Maximum azimuth (degrees)",
            None,
            None,
            1.0,
        ),
    ] {
        fields.push(field(
            key,
            label,
            BehaviorFieldKind::Float { min, max, step },
        ));
    }
    BehaviorTypeDescriptor {
        type_id: ORBIT_CAMERA_TYPE.into(), version: 1, name: "Orbit camera".into(),
        description: "Control the active scene camera with left drag, right drag and wheel. Runs after animation, respects camera parents and follows an optional target node.".into(),
        owner: crate::BehaviorOwnerPolicy::Node, default_phase: BehaviorPhase::AfterAnimation,
        defaults: serde_json::to_value(OrbitCameraParams::default()).expect("finite defaults"),
        default_state: None, fields,
        node_refs: vec![crate::BehaviorNodeField { name: "target".into(), label: "Optional target node".into(), required: false }],
        asset_refs: Vec::new(),
    }
}

/// Prepare a controller for an authored camera, with a target in its current
/// viewing direction (or an explicitly selected target node). Does not mutate
/// the scene, so an editor can add it as one undoable document transaction.
pub fn create_orbit_camera_behavior(
    document: &SceneDocument,
    camera: &str,
    target: Option<&str>,
) -> Result<BehaviorDocument> {
    document.validate()?;
    let node = document
        .nodes
        .iter()
        .find(|node| node.id == camera)
        .ok_or_else(|| invalid("camera node was not found"))?;
    if node.camera.is_none() {
        return Err(invalid("select a camera node"));
    }
    if document.behaviors.iter().any(|behavior| {
        behavior.type_id == ORBIT_CAMERA_TYPE
            && behavior.owner == BehaviorOwner::Node(camera.into())
    }) {
        return Err(invalid("this camera already has an Orbit controller"));
    }
    let world = document_world(document, camera)?;
    let position = Vec3::from(world.translation);
    let forward = world.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
    if !position.is_finite() || forward.length_squared() < 1.0e-12 {
        return Err(invalid("camera pose is degenerate"));
    }
    let mut behavior =
        orbit_camera_descriptor().create_document(BehaviorOwner::Node(camera.into()))?;
    let mut params = OrbitCameraParams::default();
    if let Some(target) = target {
        let mut ancestor = Some(target);
        while let Some(id) = ancestor {
            if id == camera {
                return Err(invalid("target cannot be the camera or its descendant"));
            }
            ancestor = document
                .nodes
                .iter()
                .find(|node| node.children.iter().any(|child| child == id))
                .map(|node| node.id.as_str());
        }
        let _ = document_world(document, target)?;
        behavior.node_refs.insert("target".into(), target.into());
    } else {
        let distance = position.length().max(1.0);
        params.target = (position + forward * distance).to_array();
    }
    behavior.params = serde_json::to_value(params)?;
    Ok(behavior)
}

fn document_world(document: &SceneDocument, id: &str) -> Result<Affine3A> {
    let mut current = Some(id);
    let mut world = Affine3A::IDENTITY;
    while let Some(id) = current {
        let node = document
            .nodes
            .iter()
            .find(|node| node.id == id)
            .ok_or_else(|| invalid("referenced node was not found"))?;
        let transform = &node.transform;
        world = Affine3A::from_scale_rotation_translation(
            Vec3::from_array(transform.scale),
            Quat::from_array(transform.rotation),
            Vec3::from_array(transform.translation),
        ) * world;
        current = document
            .nodes
            .iter()
            .find(|candidate| candidate.children.contains(&node.id))
            .map(|node| node.id.as_str());
    }
    Ok(world)
}

fn field(name: &str, label: &str, kind: BehaviorFieldKind) -> BehaviorFieldDescriptor {
    BehaviorFieldDescriptor {
        name: name.into(),
        label: label.into(),
        description: String::new(),
        kind,
    }
}
fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(format!("orbit camera: {}", message.into()))
}
