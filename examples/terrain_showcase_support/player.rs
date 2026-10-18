//! Example-owned, collision-constrained knight and a following camera.
//!
//! Locomotion owns only the outer placement node. Imported animation stays
//! below it, so clip playback cannot become a second movement authority.
use std::path::{Path, PathBuf};

use myth::app::{StreamedWalkAdvance, WalkCommand, WalkControls, WalkControlsConfig, WalkEvents};
use myth::prelude::*;
use myth::resources::{Key, MouseButton, VerticalCapsule};
use serde_json::{Value, json};

use crate::player_collision::CollisionWorld;

const SPAWN_EYE: Vec3 = Vec3::new(240., 22., 216.);
const SPAWN_TARGET: Vec3 = Vec3::new(272.359, 22., 216.);
const MODEL_SCALE: f32 = 0.729_756;
const IDLE: &str = "Idle";
const WALK: &str = "Walking_A";
const RUN: &str = "Running_A";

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
        walk_speed: 3.,
        sprint_multiplier: 2.,
        step_height: 0.25,
        min_ground_normal_y: 45_f32.to_radians().cos(),
        fixed_dt: 1. / 60.,
        // Limit the following camera's vertical orbit. It stays above the
        // character's support rather than passing below the feet when looking up.
        max_pitch: 0.45,
        ..Default::default()
    }
}

pub struct Player {
    collision: CollisionWorld,
    controls: WalkControls,
    prefab: PrefabHandle,
    model_path: PathBuf,
    placement: Option<NodeHandle>,
    model_root: Option<NodeHandle>,
    mesh_nodes: Vec<NodeHandle>,
    camera: NodeHandle,
    camera_initialized: bool,
    was_active: bool,
    spawn_eye: Vec3,
    spawn_target: Vec3,
    spawned: bool,
    pending: bool,
    last_error: Option<String>,
    jump_buffered: bool,
    animation: &'static str,
    facing_yaw: f32,
    displacement: Vec3,
    events: WalkEvents,
    contacts: u16,
    total_contacts: u64,
    accepted_frames: u64,
    pending_frames: u64,
}

impl Player {
    pub fn new(engine: &mut Engine, model: &Path) -> myth::Result<Self> {
        // Capture explicitly supported map colliders before creating any
        // additional character meshes in the same scene.
        let collision = CollisionWorld::new(engine)?;
        if !model.is_file() {
            return Err(error(format!("model does not exist: {}", model.display())));
        }
        let controls =
            WalkControls::try_with_config(SPAWN_EYE, SPAWN_TARGET, config()).map_err(error)?;
        let prefab = engine.assets.load_gltf(model.to_string_lossy().as_ref());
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
            controls,
            prefab,
            model_path: model.to_path_buf(),
            placement: None,
            model_root: None,
            mesh_nodes: Vec::new(),
            camera,
            camera_initialized: false,
            was_active: false,
            spawn_eye: SPAWN_EYE,
            spawn_target: SPAWN_TARGET,
            spawned: false,
            pending: true,
            last_error: None,
            jump_buffered: false,
            animation: IDLE,
            facing_yaw: std::f32::consts::FRAC_PI_2,
            displacement: Vec3::ZERO,
            events: WalkEvents::empty(),
            contacts: 0,
            total_contacts: 0,
            accepted_frames: 0,
            pending_frames: 0,
        })
    }

    pub fn camera(&self) -> NodeHandle {
        self.camera
    }

    pub fn ready(&self) -> bool {
        self.spawned && self.model_root.is_some() && self.last_error.is_none()
    }

    pub fn obstacle_targets(&self, engine: &Engine) -> myth::Result<Vec<Value>> {
        self.collision.obstacle_targets(engine)
    }

    pub fn reset(&mut self, _engine: &Engine, eye: Vec3, target: Vec3) -> myth::Result<()> {
        self.controls = WalkControls::try_with_config(eye, target, config()).map_err(error)?;
        self.spawn_eye = eye;
        self.spawn_target = target;
        self.spawned = false;
        self.pending = true;
        self.last_error = None;
        self.jump_buffered = false;
        self.camera_initialized = false;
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
    }

    pub fn update(&mut self, engine: &mut Engine, dt: f32, active: bool) -> myth::Result<()> {
        if let Some(failure) = engine.assets.prefabs.get_error(self.prefab) {
            return Err(error(format!("{}: {failure}", self.model_path.display())));
        }
        if active && !self.was_active {
            // Returning from the authored fly cameras is a view cut; only
            // consecutive player-follow frames are continuous camera motion.
            self.camera_initialized = false;
        }
        self.was_active = active;
        if active && engine.input.get_key_down(Key::R) {
            self.reset(engine, self.spawn_eye, self.spawn_target)?;
        }
        let mut command = if active {
            WalkCommand::from_input(&engine.input, false, self.controls.config())
        } else {
            WalkCommand::default()
        };
        // The showcase uses ordinary right-button mouse deltas instead of
        // requiring cursor lock. Movement and jump mapping remain shared.
        if active && engine.input.get_mouse_button(MouseButton::Right) {
            command.look_delta = engine.input.mouse_delta();
        }
        self.jump_buffered |= command.jump_requested;
        command.jump_requested = active && self.jump_buffered;
        self.displacement = Vec3::ZERO;
        self.events = WalkEvents::empty();
        self.contacts = 0;

        if !self.spawned {
            match self
                .collision
                .spawn(engine, &mut self.controls, &[self.spawn_eye])
            {
                Ok(spawn) => {
                    self.spawned = spawn.is_some();
                    self.pending = !self.spawned;
                    if self.spawned {
                        self.last_error = None;
                    }
                }
                Err(failure) => {
                    self.hold_collision_error(failure);
                    return Ok(());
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
                    if command.jump_requested {
                        // Controls retains a request until a fixed step runs;
                        // only the host's copy is consumed by an accepted frame.
                        self.jump_buffered = false;
                    }
                }
                Err(failure) => {
                    self.hold_collision_error(failure);
                    return Ok(());
                }
            }
        }
        if self.pending {
            self.pending_frames += 1;
        }
        self.instantiate_ready_model(engine)?;
        if self.spawned && !self.pending {
            self.update_placement(engine)?;
            if active {
                self.update_camera(engine)?;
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
        for name in [IDLE, WALK, RUN] {
            if !prefab.animations.iter().any(|clip| clip.name == name) {
                return Err(error(format!("character has no {name} animation")));
            }
        }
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
        scene.set_name(model_root, "KayKit knight");
        scene.edit_node(model_root).set_scale(MODEL_SCALE);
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
        mixer.stop_all();
        mixer.play(IDLE);
        self.animation = IDLE;
        self.placement = Some(placement);
        self.model_root = Some(model_root);
        Ok(())
    }

    fn update_placement(&mut self, engine: &mut Engine) -> myth::Result<()> {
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
        let desired_animation = if speed < 0.08 {
            IDLE
        } else if speed > self.controls.config().walk_speed * 1.1 {
            RUN
        } else {
            WALK
        };
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| error("active map disappeared"))?;
        if let Some(placement) = self.placement {
            scene
                .edit_node_transform(placement, |transform| {
                    transform.position = self.feet();
                    transform.rotation = Quat::from_rotation_y(self.facing_yaw);
                })
                .ok_or_else(|| error("character placement disappeared"))?;
        }
        if desired_animation != self.animation
            && let Some(root) = self.model_root
        {
            let mixer = scene
                .animation_mixers
                .get_mut(root)
                .ok_or_else(|| error("character animation mixer disappeared"))?;
            mixer.stop(self.animation);
            mixer.play(desired_animation);
            self.animation = desired_animation;
        }
        Ok(())
    }

    fn update_camera(&mut self, engine: &mut Engine) -> myth::Result<()> {
        let eye = self.controls.eye_position();
        let forward = self.controls.view_forward();
        let camera_eye = eye - forward * 4.8 + Vec3::Y * 2.;
        let target = eye + forward * 0.8;
        let scene = engine
            .scene_manager
            .active_scene_mut()
            .ok_or_else(|| error("active map disappeared"))?;
        let camera = scene
            .camera_mut(self.camera)
            .ok_or_else(|| error("player camera disappeared"))?;
        if self.camera_initialized {
            camera.mark_next_view_update_continuous();
        } else {
            camera.mark_camera_cut();
            self.camera_initialized = true;
        }
        scene
            .edit_node(self.camera)
            .set_position_vec(camera_eye)
            .look_at(target);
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
        let action = scene
            .and_then(|scene| {
                self.model_root
                    .and_then(|root| scene.animation_mixers.get(root))
            })
            .and_then(|mixer| mixer.get_action(self.animation));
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
                }
            }
        }
        json!({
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
            "placement_feet": placement,
            "camera_world": camera_world,
            "animation": self.animation,
            "animation_time": action.map(|action| action.time),
            "animation_active": action.is_some_and(|action| action.is_active()),
            "model": self.model_path,
            "model_scale": MODEL_SCALE,
            "model_error": engine.assets.prefabs.get_error(self.prefab).map(|failure| failure.to_string()),
            "mesh_count": meshes.len(),
            "skin_mesh_count": meshes.iter().filter(|mesh| mesh["skinned"] == true).count(),
            "bone_count": bone_count,
            "bone_pose_hash": (bone_count > 0).then(|| format!("{bone_hash:016x}")),
            "bone_pose_samples": bone_samples,
            "meshes": meshes,
            "capsule": {"radius": self.controls.config().capsule.radius, "half_height": self.controls.config().capsule.half_height, "eye_height": self.controls.config().eye_height},
            "collision": self.collision.stats(),
        })
    }
}
