//! Example-owned, collision-constrained adventurer and a following camera.
//!
//! Locomotion owns only the outer placement node. Imported animation stays
//! below it, so clip playback cannot become a second movement authority.
use std::path::{Path, PathBuf};

use myth::app::{
    StreamedWalkAdvance, WalkCommand, WalkControls, WalkControlsConfig, WalkEvents, WalkMode,
};
use myth::prelude::*;
use myth::resources::{Key, MouseButton, VerticalCapsule};
use serde_json::{Value, json};

use crate::player_camera::FollowCamera;
use crate::player_collision::{CollisionWorld, SpawnOutcome};

#[path = "player_locomotion.rs"]
mod locomotion;
use locomotion::Locomotion;
#[path = "player_grounding.rs"]
mod grounding;
use grounding::Grounding;
#[path = "player_landing.rs"]
mod landing;
use landing::LandingPrediction;
#[path = "player_speed.rs"]
mod speed;
pub use speed::PlayerSpeedSettings;
use speed::ResolvedMovementSpeed;

const SPAWN_EYE: Vec3 = Vec3::new(240., 22., 216.);
const SPAWN_TARGET: Vec3 = Vec3::new(272.359, 22., 216.);
const MODEL_SCALE: f32 = 0.729_756;

fn error(message: impl std::fmt::Display) -> myth::Error {
    myth::Error::General(format!("showcase player: {message}"))
}

fn config() -> WalkControlsConfig {
    WalkControlsConfig {
        capsule: VerticalCapsule {
            radius: 0.25,
            half_height: 0.65,
        },
        eye_height: 1.6,
        skin: 0.015,
        walk_speed: 1.8,
        sprint_multiplier: 4.2 / 1.8,
        step_height: 0.25,
        min_ground_normal_y: 45_f32.to_radians().cos(),
        fixed_dt: 1. / 60.,
        gravity: 18.,
        jump_speed: 5.4,
        // Limit the following camera's vertical orbit. It stays above the
        // character's support rather than passing below the feet when looking up.
        max_pitch: 0.9,
        ..Default::default()
    }
}

pub struct Player {
    collision: CollisionWorld,
    follow_camera: FollowCamera,
    controls: WalkControls,
    movement_speed: ResolvedMovementSpeed,
    prefab: PrefabHandle,
    model_path: PathBuf,
    model_scale: f32,
    model_name: String,
    air_animations: bool,
    placement: Option<NodeHandle>,
    model_root: Option<NodeHandle>,
    mesh_nodes: Vec<NodeHandle>,
    camera: NodeHandle,
    camera_initialized: bool,
    was_active: bool,
    sprint_toggled: bool,
    spawn_eye: Vec3,
    spawn_target: Vec3,
    spawned: bool,
    spawn_blocked: bool,
    pending: bool,
    last_error: Option<String>,
    jump_buffered: bool,
    locomotion: Locomotion,
    landing_prediction: Option<LandingPrediction>,
    grounding: Option<Grounding>,
    facing_yaw: f32,
    displacement: Vec3,
    events: WalkEvents,
    contacts: u16,
    total_contacts: u64,
    accepted_frames: u64,
    pending_frames: u64,
    fall_velocity: f32,
    last_impact_speed: f32,
    camera_height: Option<f32>,
}

impl Player {
    pub fn with_speed_settings(
        engine: &mut Engine,
        model: &Path,
        speed_settings: PlayerSpeedSettings,
    ) -> myth::Result<Self> {
        speed_settings.validate().map_err(error)?;
        // Capture explicitly supported map colliders before creating any
        // additional character meshes in the same scene.
        let collision = CollisionWorld::new(engine)?;
        let follow_camera = FollowCamera::new(engine)?;
        if !model.is_file() {
            return Err(error(format!("model does not exist: {}", model.display())));
        }
        let prefab = engine.assets.load_gltf(model.to_string_lossy().as_ref());
        let profile_path = model
            .parent()
            .unwrap_or(Path::new("."))
            .join("character-profile.json");
        let profile: Value = if profile_path.is_file() {
            serde_json::from_slice(&std::fs::read(&profile_path)?).map_err(error)?
        } else {
            Value::Null
        };
        let mut movement = config();
        let movement_speed = speed_settings
            .apply(&profile, &mut movement)
            .map_err(error)?;
        let controls =
            WalkControls::try_with_config(SPAWN_EYE, SPAWN_TARGET, movement).map_err(error)?;
        let model_scale = profile["scale"]
            .as_f64()
            .map(|value| value as f32)
            .unwrap_or_else(|| {
                if model
                    .file_name()
                    .is_some_and(|name| name == "Knight-locomotion.glb")
                {
                    MODEL_SCALE
                } else {
                    1.
                }
            });
        if !model_scale.is_finite() || model_scale <= 0. || model_scale > 10. {
            return Err(error("invalid character scale"));
        }
        let model_name = profile["name"]
            .as_str()
            .unwrap_or("Showcase character")
            .to_owned();
        let locomotion = Locomotion::new(&profile).map_err(error)?;
        let landing_prediction = locomotion
            .uses_native_timing()
            .then(|| LandingPrediction::new(engine))
            .transpose()?;
        let grounding = Grounding::load(model)?;
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| error("no active map"))?;
        let mut camera = Camera::new_perspective(44., 16. / 9., 0.1);
        camera.set_aa_mode(myth::AntiAliasingMode::TAA_FXAA(
            TaaSettings {
                feedback_weight: 0.93,
                sharpen_intensity: 0.2,
            },
            FxaaSettings::default(),
        ));
        let camera = scene.add_camera(camera);
        scene.set_name(camera, "Player follow camera");
        let forward = controls.view_forward();
        scene
            .edit_node(camera)
            .set_position_vec(SPAWN_EYE - forward * 4.8 + Vec3::Y * 2.)
            .look_at(SPAWN_EYE + forward * 0.8);
        Ok(Self {
            collision,
            follow_camera,
            controls,
            movement_speed,
            prefab,
            model_path: model.to_path_buf(),
            model_scale,
            model_name,
            air_animations: false,
            placement: None,
            model_root: None,
            mesh_nodes: Vec::new(),
            camera,
            camera_initialized: false,
            was_active: false,
            sprint_toggled: false,
            spawn_eye: SPAWN_EYE,
            spawn_target: SPAWN_TARGET,
            spawned: false,
            spawn_blocked: false,
            pending: true,
            last_error: None,
            jump_buffered: false,
            locomotion,
            landing_prediction,
            grounding,
            facing_yaw: std::f32::consts::FRAC_PI_2,
            displacement: Vec3::ZERO,
            events: WalkEvents::empty(),
            contacts: 0,
            total_contacts: 0,
            accepted_frames: 0,
            pending_frames: 0,
            fall_velocity: 0.,
            last_impact_speed: 0.,
            camera_height: None,
        })
    }

    pub fn camera(&self) -> NodeHandle {
        self.camera
    }

    pub fn ready(&self) -> bool {
        self.spawned && self.model_root.is_some() && self.last_error.is_none()
    }
    pub fn movement_ready(&self) -> bool {
        self.ready() && !self.pending
    }

    pub fn run_selected(&self) -> bool {
        self.sprint_toggled
    }

    pub fn motion_events(&self) -> WalkEvents {
        self.events
    }

    pub fn status(&self) -> &'static str {
        if self.last_error.is_some() {
            "Collision unavailable"
        } else if self.spawn_blocked {
            "Spawn position blocked | R to retry"
        } else if self.pending || !self.ready() {
            "Collision loading"
        } else {
            match self.controls.mode() {
                WalkMode::Grounded if self.sprint_toggled => "Grounded | Run mode",
                WalkMode::Grounded => "Grounded | Walk mode",
                WalkMode::Airborne if self.sprint_toggled => "Airborne | Run mode",
                WalkMode::Airborne => "Airborne | Walk mode",
                WalkMode::Stuck => "Stuck",
                WalkMode::FreeFlight => "Free flight",
            }
        }
    }
    pub fn camera_ready(&self) -> bool {
        self.follow_camera.ready()
    }
    pub fn clear_camera_collision(&mut self) {
        self.follow_camera.clear_collision();
    }
    pub fn camera_probe(
        &mut self,
        engine: &mut Engine,
        anchor: Vec3,
        desired: Vec3,
        target: Vec3,
        dt: f32,
        cut: bool,
    ) -> myth::Result<Value> {
        let view = self
            .follow_camera
            .update(engine, anchor, desired, target, dt, cut);
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| error("active map disappeared"))?;
        let camera = scene
            .camera_mut(self.camera)
            .ok_or_else(|| error("player camera disappeared"))?;
        if view.cut {
            camera.mark_camera_cut();
        } else {
            camera.mark_next_view_update_continuous();
        }
        scene
            .edit_node(self.camera)
            .set_position_vec(view.position)
            .look_at(view.target);
        scene.active_camera = Some(self.camera);
        Ok(self.follow_camera.state())
    }
    pub fn camera_endpoint_clear(
        &mut self,
        engine: &Engine,
        center: Vec3,
        _radius: f32,
    ) -> myth::Result<Option<bool>> {
        self.follow_camera.verify_endpoint(engine, center)
    }

    pub fn obstacle_targets(&self, engine: &Engine) -> myth::Result<Vec<Value>> {
        self.collision.obstacle_targets(engine)
    }

    pub fn reset(&mut self, _engine: &Engine, eye: Vec3, target: Vec3) -> myth::Result<()> {
        self.controls =
            WalkControls::try_with_config(eye, target, *self.controls.config()).map_err(error)?;
        self.spawn_eye = eye;
        self.spawn_target = target;
        self.spawned = false;
        self.spawn_blocked = false;
        self.pending = true;
        self.last_error = None;
        self.jump_buffered = false;
        self.sprint_toggled = false;
        self.camera_initialized = false;
        self.follow_camera.reset();
        self.camera_height = None;
        self.locomotion.reset();
        if let Some(prediction) = &mut self.landing_prediction {
            prediction.reset();
        }
        self.fall_velocity = 0.;
        self.last_impact_speed = 0.;
        self.displacement = Vec3::ZERO;
        self.events = WalkEvents::empty();
        self.contacts = 0;
        self.total_contacts = 0;
        self.accepted_frames = 0;
        self.pending_frames = 0;
        let forward = self.controls.view_forward();
        self.facing_yaw = forward.x.atan2(forward.z);
        Ok(())
    }

    pub fn clear_collision(&mut self) {
        self.collision.clear_terrain();
        self.pending = true;
        if let Some(prediction) = &mut self.landing_prediction {
            prediction.hold();
        }
    }

    /// Diagnostic/authoring spawn in empty air, using the same subsequent
    /// streamed sweeps and gravity as walking off a ledge. No ground teleport.
    pub fn drop_from(&mut self, engine: &Engine, eye: Vec3, target: Vec3) -> myth::Result<()> {
        self.reset(engine, eye, target)?;
        self.spawned = true;
        Ok(())
    }

    pub fn update(
        &mut self,
        engine: &mut Engine,
        dt: f32,
        active: bool,
        input_enabled: bool,
    ) -> myth::Result<()> {
        if let Some(failure) = engine.assets.prefabs.get_error(self.prefab) {
            return Err(error(format!("{}: {failure}", self.model_path.display())));
        }
        if active && !self.was_active {
            // Returning from the authored fly cameras is a view cut; only
            // consecutive player-follow frames are continuous camera motion.
            self.camera_initialized = false;
            self.follow_camera.reset();
            self.camera_height = None;
        }
        self.was_active = active;
        let movement_input_enabled = active
            && input_enabled
            && engine.input.is_focused()
            && !engine.input.focus_lost_this_frame();
        if movement_input_enabled && engine.input.get_key_down(Key::R) {
            self.reset(engine, self.spawn_eye, self.spawn_target)?;
        } else if movement_input_enabled
            && (engine.input.get_key_down(Key::ShiftLeft)
                || engine.input.get_key_down(Key::ShiftRight))
        {
            // One edge changes the selected gait. Holding either Shift,
            // repeated platform key-downs and releasing it do not change it.
            self.sprint_toggled = !self.sprint_toggled;
        }
        let mut command = if movement_input_enabled {
            WalkCommand::from_input(&engine.input, false, self.controls.config())
        } else {
            WalkCommand::default()
        };
        if movement_input_enabled {
            let slow =
                engine.input.get_key(Key::ControlLeft) || engine.input.get_key(Key::ControlRight);
            command.speed_multiplier = if self.sprint_toggled {
                self.controls.config().sprint_multiplier
            } else if slow {
                self.controls.config().slow_multiplier
            } else {
                1.
            };
        }
        // The showcase uses ordinary right-button mouse deltas instead of
        // requiring cursor lock. Movement and jump mapping remain shared.
        if movement_input_enabled && engine.input.get_mouse_button(MouseButton::Right) {
            command.look_delta = engine.input.mouse_delta();
        }
        self.jump_buffered |= command.jump_requested;
        command.jump_requested = movement_input_enabled && self.jump_buffered;
        self.displacement = Vec3::ZERO;
        self.events = WalkEvents::empty();
        self.contacts = 0;

        if !self.spawned {
            if !self.spawn_blocked {
                match self
                    .collision
                    .spawn(engine, &mut self.controls, &[self.spawn_eye])
                {
                    Ok(SpawnOutcome::Spawned) => {
                        self.spawned = true;
                        self.pending = false;
                        self.last_error = None;
                    }
                    Ok(SpawnOutcome::Pending) => {
                        self.pending = true;
                    }
                    Ok(SpawnOutcome::Rejected) => {
                        // An occupied candidate is a completed spawn decision,
                        // not a provider failure or a request to keep loading.
                        // Hold the reset transaction until R/external reset
                        // supplies another explicit attempt.
                        self.spawn_blocked = true;
                        self.pending = true;
                        self.last_error = None;
                    }
                    Err(failure) => {
                        self.hold_collision_error(failure);
                        self.hold_animation(engine, true);
                        return Ok(());
                    }
                }
            }
        } else {
            match self
                .collision
                .advance(engine, &mut self.controls, command, dt)
            {
                Ok(StreamedWalkAdvance::Pending) => self.pending = true,
                Ok(StreamedWalkAdvance::Ready(update)) => {
                    self.pending = false;
                    self.last_error = None;
                    self.displacement = update.displacement;
                    self.events = update.events;
                    self.contacts = update.contacts;
                    self.total_contacts += u64::from(update.contacts);
                    self.accepted_frames += 1;
                    if update.events.contains(WalkEvents::LANDED) {
                        self.last_impact_speed = self.fall_velocity.abs();
                    }
                    self.fall_velocity = self.controls.velocity().y;
                    if command.jump_requested {
                        // Controls retains a request until a fixed step runs;
                        // only the host's copy is consumed by an accepted frame.
                        self.jump_buffered = false;
                    }
                }
                Err(failure) => {
                    self.hold_collision_error(failure);
                    self.hold_animation(engine, true);
                    return Ok(());
                }
            }
        }
        if self.pending {
            self.pending_frames += 1;
            if let Some(prediction) = &mut self.landing_prediction {
                prediction.hold();
            }
        }
        self.instantiate_ready_model(engine)?;
        self.hold_animation(engine, self.pending || !self.spawned);
        if self.spawned && !self.pending {
            let preview = if self.air_animations {
                self.landing_prediction.as_mut().and_then(|prediction| {
                    prediction.update(engine, &self.controls, command, self.events, dt)
                })
            } else {
                None
            };
            self.update_placement(engine, dt, preview)?;
            if active {
                self.update_camera(engine, dt)?;
            }
        }
        Ok(())
    }

    fn hold_collision_error(&mut self, failure: myth::Error) {
        // CollisionWorld leaves the complete controller transaction unchanged
        // on failure. Keep its visible placement/camera too, expose the error,
        // and let the next frame retry or R request a clean spawn.
        self.pending = true;
        self.pending_frames += 1;
        self.last_error = Some(failure.to_string());
        if let Some(prediction) = &mut self.landing_prediction {
            prediction.hold();
        }
    }

    fn hold_animation(&mut self, engine: &mut Engine, held: bool) {
        if let Some(scene) = engine.scene_manager.active_scene_mut()
            && let Some(mixer) = self
                .model_root
                .and_then(|root| scene.animation_mixers.get_mut(root))
        {
            self.locomotion.hold(mixer, held);
        }
    }

    fn feet(&self) -> Vec3 {
        let capsule = self.controls.config().capsule;
        self.controls.capsule_center() - Vec3::Y * (capsule.radius + capsule.half_height)
    }

    fn instantiate_ready_model(&mut self, engine: &mut Engine) -> myth::Result<()> {
        if !self.spawned || self.model_root.is_some() {
            return Ok(());
        }
        let assets = engine.assets.clone();
        let Some(prefab) = assets.prefabs.get(self.prefab) else {
            return Ok(());
        };
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| error("active map disappeared"))?;
        let placement = scene.create_node_with_name("Player placement");
        scene.push_root_node(placement);
        scene
            .edit_node_transform(placement, |transform| {
                transform.position = self.feet();
                transform.rotation = Quat::from_rotation_y(self.facing_yaw);
            })
            .ok_or_else(|| error("character placement could not be created"))?;
        let model_root = scene.instantiate(prefab.as_ref());
        scene.attach(model_root, placement);
        scene.set_name(model_root, &self.model_name);
        scene.edit_node(model_root).set_scale(self.model_scale);
        let mut stack = vec![model_root];
        while let Some(node) = stack.pop() {
            if let Some(value) = scene.node(node) {
                stack.extend_from_slice(value.children());
            }
            if scene.mesh(node).is_some() {
                self.mesh_nodes.push(node);
                scene.edit_node(node).set_shadows(true, true);
            }
        }
        let mixer = scene
            .animation_mixers
            .get_mut(model_root)
            .ok_or_else(|| error("character animation mixer missing"))?;
        self.air_animations = self.locomotion.bind(mixer).map_err(error)?;
        if let Some(grounding) = self.grounding.as_mut() {
            grounding.bind(scene, model_root, &self.mesh_nodes)?;
        }
        self.placement = Some(placement);
        self.model_root = Some(model_root);
        Ok(())
    }

    /// Complete visual contact after the host's one ordinary animation update.
    /// This only adjusts the imported model wrapper and refreshes derived skin
    /// transforms; it never advances simulation or changes capsule placement.
    pub fn finish_presentation(&mut self, engine: &mut Engine, dt: f32) -> myth::Result<()> {
        let physical_feet = self.feet();
        let (Some(root), Some(placement), Some(grounding)) =
            (self.model_root, self.placement, self.grounding.as_mut())
        else {
            return Ok(());
        };
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| error("active map disappeared during contact presentation"))?;
        grounding.finish(
            scene,
            root,
            placement,
            self.controls.mode(),
            self.controls.ground_normal(),
            self.pending || !self.spawned,
            dt,
        )?;
        if let Some(prediction) = &mut self.landing_prediction {
            prediction.observe_contact_visual(
                self.events.contains(WalkEvents::LANDED),
                &grounding.state(),
                physical_feet,
            );
        }
        Ok(())
    }

    fn update_placement(
        &mut self,
        engine: &mut Engine,
        dt: f32,
        landing_preview_ttc: Option<f32>,
    ) -> myth::Result<()> {
        let horizontal = Vec3::new(self.displacement.x, 0., self.displacement.z);
        // Display updates can run faster than the fixed physics loop. A frame
        // with no completed substep has zero displacement, not zero speed.
        let velocity = self.controls.velocity();
        let speed = Vec3::new(velocity.x, 0., velocity.z).length();
        if horizontal.length_squared() > 0.000_001 {
            // This asset faces +Z. Collision displacement, rather than input,
            // determines heading and prevents running in place into a wall.
            self.facing_yaw = horizontal.x.atan2(horizontal.z);
        }
        let mut presentation = Transform::default();
        self.controls.apply_camera(&mut presentation);
        let rendered_feet = presentation.position - Vec3::Y * self.controls.config().eye_height;
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| error("active map disappeared"))?;
        if let Some(placement) = self.placement {
            scene
                .edit_node_transform(placement, |transform| {
                    transform.position = rendered_feet;
                    transform.rotation = transform.rotation.slerp(
                        Quat::from_rotation_y(self.facing_yaw),
                        1. - (-14. * dt).exp(),
                    );
                })
                .ok_or_else(|| error("character placement disappeared"))?;
        }
        if let Some(root) = self.model_root {
            let mixer = scene
                .animation_mixers
                .get_mut(root)
                .ok_or_else(|| error("character animation mixer disappeared"))?;
            self.locomotion.update(
                mixer,
                dt,
                speed,
                velocity.y,
                self.controls.mode(),
                self.events,
                self.last_impact_speed,
                self.controls.config().walk_speed,
                self.controls.config().walk_speed * self.controls.config().sprint_multiplier,
                landing_preview_ttc,
            );
        }
        Ok(())
    }

    fn update_camera(&mut self, engine: &mut Engine, dt: f32) -> myth::Result<()> {
        let eye = self.controls.eye_position();
        let mut presentation = Transform::default();
        self.controls.apply_camera(&mut presentation);
        let visual_eye = presentation.position;
        let height = self
            .camera_height
            .map_or(visual_eye.y, |previous| {
                previous + (visual_eye.y - previous) * (1. - (-9. * dt).exp())
            })
            .clamp(visual_eye.y - 0.65, visual_eye.y + 0.65);
        self.camera_height = Some(height);
        let follow_eye = Vec3::new(visual_eye.x, height, visual_eye.z);
        let forward = self.controls.view_forward();
        let camera_eye = follow_eye - forward * 4.8 + Vec3::Y * 1.2;
        let target = visual_eye + forward * 0.8 - Vec3::Y * 0.2;
        let view = self.follow_camera.update(
            engine,
            eye,
            camera_eye,
            target,
            dt,
            !self.camera_initialized,
        );
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| error("active map disappeared"))?;
        let camera = scene
            .camera_mut(self.camera)
            .ok_or_else(|| error("player camera disappeared"))?;
        if !view.cut {
            camera.mark_next_view_update_continuous();
        } else {
            camera.mark_camera_cut();
        }
        self.camera_initialized = true;
        scene
            .edit_node(self.camera)
            .set_position_vec(view.position)
            .look_at(view.target);
        scene.active_camera = Some(self.camera);
        Ok(())
    }

    pub fn state(&self, engine: &Engine) -> Value {
        let scene = engine.scene_manager.active_scene();
        let meshes: Vec<_> = self
            .mesh_nodes
            .iter()
            .map(|&node| {
                json!({
                    "node": format!("{node:?}"),
                    "present": scene.is_some_and(|scene| scene.mesh(node).is_some()),
                    "skinned": scene.is_some_and(|scene| scene.skins.get(node).is_some()),
                })
            })
            .collect();
        let mixer = scene.and_then(|scene| {
            self.model_root
                .and_then(|root| scene.animation_mixers.get(root))
        });
        let action = mixer.and_then(|mixer| mixer.get_action(self.locomotion.clip_for_label()));
        let placement = scene.and_then(|scene| {
            self.placement
                .and_then(|root| scene.node(root))
                .map(|node| node.transform.position.to_array())
        });
        let camera_world = scene
            .and_then(|scene| scene.world_transform(self.camera))
            .map(|world| Mat4::from(world).to_cols_array());
        // Summarize evaluated local joint TRS, excluding outer placement. A
        // changing hash therefore proves animation changed the skeleton rather
        // than merely moving the character through the world.
        let mut bone_hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut bone_count = 0;
        let mut bone_samples = Vec::new();
        let mut pose_joints = Vec::new();
        if let Some(scene) = scene
            && let Some(skeleton) = self.mesh_nodes.iter().find_map(|&node| {
                scene
                    .skins
                    .get(node)
                    .and_then(|skin| scene.skeleton_pool.get(skin.skeleton))
            })
        {
            bone_count = skeleton.bones.len();
            for (index, &bone) in skeleton.bones.iter().enumerate() {
                if let Some(node) = scene.node(bone) {
                    let pose = &node.transform;
                    for value in pose
                        .position
                        .to_array()
                        .into_iter()
                        .chain(pose.rotation.to_array())
                        .chain(pose.scale.to_array())
                    {
                        for byte in value.to_bits().to_le_bytes() {
                            bone_hash =
                                (bone_hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
                        }
                    }
                    if [0, bone_count / 4, bone_count / 2, bone_count * 3 / 4].contains(&index) {
                        bone_samples.push(json!({
                            "joint": index,
                            "translation": pose.position.to_array(),
                            "rotation": pose.rotation.to_array(),
                        }));
                    }
                    let name = scene.name(bone).unwrap_or("");
                    let lower = name.to_ascii_lowercase();
                    let major_joint = [
                        "hips", "pelvis", "spine", "chest", "neck", "head", "thigh", "upperleg",
                        "upleg", "lowerleg", "leg", "shin", "calf", "foot", "toe", "arm", "hand",
                    ]
                    .iter()
                    .any(|part| lower.contains(part));
                    let detail_joint = [
                        "finger", "thumb", "index", "middle", "ring", "pinky", "eye", "jaw",
                        "hair", "ik", "twist", "helper",
                    ]
                    .iter()
                    .any(|part| lower.contains(part));
                    if major_joint && !detail_joint {
                        pose_joints.push(json!({
                            "name": name,
                            "local_rotation": pose.rotation.to_array(),
                            "world_position": scene.world_transform(bone).map(|world| Mat4::from(world).transform_point3(Vec3::ZERO).to_array()),
                            "role": if lower.contains("foot") { "foot" } else if lower.contains("toe") { "toe" } else if lower.contains("hips") || lower.contains("pelvis") { "hips" } else { "joint" },
                        }));
                    }
                }
            }
        }
        let mut state = json!({
            "ready": self.ready(),
            "spawned": self.spawned,
            "pending": self.pending,
            "last_error": self.last_error,
            "eye": self.controls.eye_position().to_array(),
            "center": self.controls.capsule_center().to_array(),
            "feet": self.feet().to_array(),
            "forward": self.controls.view_forward().to_array(),
            "velocity": self.controls.velocity().to_array(),
            "ground_normal": self.controls.ground_normal().to_array(),
            "mode": format!("{:?}", self.controls.mode()),
            "displacement": self.displacement.to_array(),
            "events": format!("{:?}", self.events),
            "event_bits": self.events.bits(),
            "jumped": self.events.contains(WalkEvents::JUMPED),
            "landed": self.events.contains(WalkEvents::LANDED),
            "contacts": self.contacts,
            "total_contacts": self.total_contacts,
            "accepted_frames": self.accepted_frames,
            "pending_frames": self.pending_frames,
            "jump_buffered": self.jump_buffered,
            "input_run_toggled": self.sprint_toggled,
            "placement_feet": placement,
            "camera_world": camera_world,
            "animation": self.locomotion.label(),
            "animation_time": action.map(|action| action.time),
            "animation_active": action.is_some_and(|action| action.is_active()),
            "model": self.model_path,
            "model_scale": self.model_scale,
            "model_error": engine.assets.prefabs.get_error(self.prefab).map(|failure| failure.to_string()),
            "mesh_count": meshes.len(),
            "skin_mesh_count": meshes.iter().filter(|mesh| mesh["skinned"] == true).count(),
            "bone_count": bone_count,
            "bone_pose_hash": (bone_count > 0).then(|| format!("{bone_hash:016x}")),
            "bone_pose_samples": bone_samples,
            "meshes": meshes,
            "capsule": {"radius": self.controls.config().capsule.radius, "half_height": self.controls.config().capsule.half_height, "eye_height": self.controls.config().eye_height},
            "collision": self.collision.stats(),
        });
        state["model_name"] = json!(self.model_name);
        state["animation_clip"] = json!(self.locomotion.clip_for_label());
        state["animation_pose_joints"] = json!(pose_joints);
        state["animation_blend"] = self.locomotion.state(mixer);
        state["grounding"] = self
            .grounding
            .as_ref()
            .map_or_else(|| json!({"enabled": false}), Grounding::state);
        state["air_animations"] = json!(self.air_animations);
        state["last_impact_speed"] = json!(self.last_impact_speed);
        state["locomotion"] = json!({"walk_speed":self.controls.config().walk_speed,"run_speed":self.controls.config().walk_speed*self.controls.config().sprint_multiplier,"gravity":self.controls.config().gravity,"jump_speed":self.controls.config().jump_speed});
        state["movement_speed"] = self.movement_speed.state();
        state["follow_camera"] = self.follow_camera.state();
        state["landing_prediction"] = self
            .landing_prediction
            .as_ref()
            .map_or_else(|| json!({"enabled":false}), LandingPrediction::state);
        state
    }
}
