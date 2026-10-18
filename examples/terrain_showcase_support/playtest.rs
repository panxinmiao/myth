//! Bounded character validation through the real showcase input/update path.
//! Input is injected into Myth, rather than sent to the operating system.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

use myth::{
    prelude::*,
    render::core::FrameReadbackPixelFormat,
    resources::{ButtonState, CharacterCollisionQuery, Key, TriangleMeshCollider, VerticalCapsule},
};
use serde_json::{Value, json};

use super::Showcase;

const DT: f32 = 1. / 60.;
const BRIDGE_X: f32 = 272.359_47;
const BRIDGE_Y: f64 = 13.4;
const SKIN: f64 = 0.015;
// Observable controller fields captured immediately before the actual spawn
// update, including immediately after a reset. Private accumulator state is
// not exported and is not claimed as independently observed by this harness.
const SPAWN_TRANSACTION_KEYS: &[&str] = &[
    "eye",
    "center",
    "feet",
    "forward",
    "velocity",
    "ground_normal",
    "mode",
    "accepted_frames",
];

fn error(message: impl std::fmt::Display) -> myth::Error {
    myth::Error::General(format!("character validation: {message}"))
}

fn vector(state: &Value, key: &str) -> myth::Result<[f64; 3]> {
    let row = state[key]
        .as_array()
        .ok_or_else(|| error(format!("missing {key} vector")))?;
    if row.len() != 3 {
        return Err(error(format!("invalid {key} vector")));
    }
    let mut result = [0.; 3];
    for (target, value) in result.iter_mut().zip(row) {
        *target = value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| error(format!("nonfinite {key}")))?;
    }
    Ok(result)
}

fn mode(state: &Value) -> &str {
    state["mode"].as_str().unwrap_or("Missing")
}

fn animation_action<'a>(state: &'a Value, role: &str) -> Option<&'a Value> {
    state["animation_blend"]["actions"]
        .as_array()?
        .iter()
        .find(|action| action["role"] == role)
}

fn native_landing_duration(state: &Value) -> Option<f64> {
    (state["animation_blend"]["native_timing"] == true)
        .then(|| animation_action(state, "Jump_Land")?["duration"].as_f64())
        .flatten()
        .filter(|duration| duration.is_finite() && *duration > 0.)
}

fn vec3(value: &Value, key: &str) -> myth::Result<Vec3> {
    Ok(Vec3::from_array(
        vector(value, key)?.map(|number| number as f32),
    ))
}

fn object_matrix(target: &Value) -> myth::Result<Mat4> {
    let values = target["world_matrix"]
        .as_array()
        .ok_or_else(|| error("obstacle target has no source world matrix"))?;
    if values.len() != 16 {
        return Err(error("invalid obstacle world matrix"));
    }
    let mut columns = [0.; 16];
    for (target, value) in columns.iter_mut().zip(values) {
        *target = value
            .as_f64()
            .ok_or_else(|| error("invalid obstacle transform scalar"))? as f32;
    }
    let matrix = Mat4::from_cols_array(&columns);
    if !matrix.is_finite() || matrix.determinant().abs() < 0.000_001 {
        return Err(error("singular obstacle transform"));
    }
    Ok(matrix)
}

fn capsule(state: &Value) -> myth::Result<VerticalCapsule> {
    let radius = state["capsule"]["radius"]
        .as_f64()
        .ok_or_else(|| error("missing capsule radius"))? as f32;
    let half_height = state["capsule"]["half_height"]
        .as_f64()
        .ok_or_else(|| error("missing capsule half height"))? as f32;
    Ok(VerticalCapsule {
        radius,
        half_height,
    })
}

// Independent analytic distance for a segment and an axis-aligned box. Each
// interval between face crossings is a quadratic, so its minimum is finite.
fn segment_box_distance(a: [f64; 3], b: [f64; 3], low: [f64; 3], high: [f64; 3]) -> f64 {
    let direction = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let mut cuts = vec![0., 1.];
    for axis in 0..3 {
        if direction[axis].abs() > 1e-12 {
            for face in [low[axis], high[axis]] {
                let time = (face - a[axis]) / direction[axis];
                if (0.0..1.0).contains(&time) {
                    cuts.push(time);
                }
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    let distance = |time: f64| -> f64 {
        (0..3)
            .map(|axis| {
                let point = a[axis] + direction[axis] * time;
                let delta = (low[axis] - point).max(0.).max(point - high[axis]);
                delta * delta
            })
            .sum()
    };
    let mut result = f64::INFINITY;
    for interval in cuts.windows(2) {
        let middle = (interval[0] + interval[1]) * 0.5;
        let mut numerator = 0.;
        let mut denominator = 0.;
        for axis in 0..3 {
            let point = a[axis] + direction[axis] * middle;
            let face = if point < low[axis] {
                Some(low[axis])
            } else if point > high[axis] {
                Some(high[axis])
            } else {
                None
            };
            if let Some(face) = face {
                numerator += (a[axis] - face) * direction[axis];
                denominator += direction[axis] * direction[axis];
            }
        }
        let stationary = if denominator > 0. {
            (-numerator / denominator).clamp(interval[0], interval[1])
        } else {
            middle
        };
        result = result
            .min(distance(interval[0]))
            .min(distance(interval[1]))
            .min(distance(stationary));
    }
    result.sqrt()
}

fn trunk_distance(target: &Value, state: &Value) -> myth::Result<f64> {
    let world = object_matrix(target)?;
    let scales = [
        world.x_axis.truncate().length(),
        world.y_axis.truncate().length(),
        world.z_axis.truncate().length(),
    ];
    if (scales[0] - scales[1]).abs() > 0.000_1 || (scales[0] - scales[2]).abs() > 0.000_1 {
        return Err(error(
            "trunk verification requires the authored uniform scale",
        ));
    }
    let shape = capsule(state)?;
    let center = vec3(state, "center")?;
    let inverse = world.inverse();
    let a = inverse
        .transform_point3(center - Vec3::Y * shape.half_height)
        .to_array()
        .map(f64::from);
    let b = inverse
        .transform_point3(center + Vec3::Y * shape.half_height)
        .to_array()
        .map(f64::from);
    Ok(segment_box_distance(
        a,
        b,
        vector(target, "local_min")?,
        vector(target, "local_max")?,
    ) * f64::from(scales[0]))
}

/// Read the actual bark cross-section near a standing capsule, rather than
/// the centre or radius of a mature tree's complete branch/canopy bounds.
fn source_trunk_section(target: &Value, triangles: &[[Vec3; 3]]) -> myth::Result<(Vec3, Vec3)> {
    let world = object_matrix(target)?;
    let base = world.transform_point3(Vec3::new(0., vec3(target, "local_min")?.y, 0.));
    let levels = [base.y + 0.5, base.y + 1., base.y + 1.5];
    let mut low = Vec3::splat(f32::INFINITY);
    let mut high = Vec3::splat(f32::NEG_INFINITY);
    for triangle in triangles {
        for level in levels {
            for edge in 0..3 {
                let a = triangle[edge];
                let b = triangle[(edge + 1) % 3];
                let dy = b.y - a.y;
                if dy.abs() < 0.000_001 {
                    continue;
                }
                let t = (level - a.y) / dy;
                if (0. ..=1.).contains(&t) {
                    let point = a.lerp(b, t);
                    low = low.min(point);
                    high = high.max(point);
                }
            }
        }
    }
    if !low.is_finite() || !high.is_finite() || high.x <= low.x || high.z <= low.z {
        return Err(error("source trunk has no usable 0.5..1.5 m bark section"));
    }
    Ok((low, high))
}

fn subset(value: &Value, keys: &[&str]) -> Value {
    let mut result = serde_json::Map::new();
    for &key in keys {
        if let Some(field) = value.get(key) {
            result.insert(key.into(), field.clone());
        }
    }
    result.into()
}

fn compact_state(state: &Value, detailed: bool) -> Value {
    let mut state = state.clone();
    if let Some(camera_collision) = state
        .get_mut("follow_camera")
        .and_then(|camera| camera.get_mut("collision"))
    {
        let wrapped = json!({"collision":camera_collision.take()});
        *camera_collision = compact_state(&wrapped, false)["collision"].clone();
    }
    if let Some(fields) = state.as_object_mut() {
        fields.remove("meshes");
        fields.remove("model");
        if !detailed {
            fields.remove("bone_pose_samples");
        }
    }
    let collision = &state["collision"];
    let surfaces: Vec<_> = collision["surfaces"].as_array().into_iter().flatten().map(|row| json!({
        "kind": row["kind"],
        "residency": subset(&row["residency"], &["resident_pages", "resident_instances", "pending_pages", "loaded_pages", "unloaded_pages", "last_error"]),
    })).collect();
    let mut summary = subset(
        collision,
        &[
            "pending_sources",
            "registered_masonry_meshes",
            "cached_masonry_triangles",
            "transaction_triangles",
            "max_query_triangles",
            "query_high_water_triangles",
            "query_count",
            "query_triangles",
            "query_triangle_candidates",
            "triangle_budget_per_query",
            "nearby_obstacle_instances",
            "ready_frames",
            "pending_frames",
            "spawn_rejected",
            "rejected_spawns",
            "last_error",
        ],
    );
    summary["terrain"] = subset(
        &collision["terrain"],
        &[
            "resident_pages",
            "pending_pages",
            "loaded_pages",
            "cancelled_requests",
            "last_error",
        ],
    );
    summary["linear"] = subset(
        &collision["linear"],
        &[
            "resident_pages",
            "resident_meshes",
            "pending_pages",
            "loaded_pages",
            "last_error",
        ],
    );
    summary["surfaces"] = json!(surfaces);
    state["collision"] = summary;
    state
}

/// Compare evaluated joint transforms rather than names of requested clips.
/// Removing placement translation separates limb motion from world travel.
fn pose_delta(previous: &Value, current: &Value, dt: f32) -> Option<Value> {
    let previous_joints = previous["animation_pose_joints"].as_array()?;
    let joints = current["animation_pose_joints"].as_array()?;
    let before_placement = vec3(previous, "placement_feet").ok()?;
    let placement = vec3(current, "placement_feet").ok()?;
    let mut maximum_position = 0_f64;
    let mut maximum_angle = 0_f64;
    let mut position_joint = "";
    let mut angle_joint = "";
    let mut paired = 0;
    for joint in joints {
        let name = joint["name"].as_str()?;
        let before = previous_joints
            .iter()
            .find(|row| row["name"].as_str() == Some(name))?;
        let position = vec3(joint, "world_position").ok()? - placement;
        let before_position = vec3(before, "world_position").ok()? - before_placement;
        let delta = f64::from(position.distance(before_position));
        let rotation = joint["local_rotation"].as_array()?;
        let before_rotation = before["local_rotation"].as_array()?;
        if rotation.len() != 4 || before_rotation.len() != 4 {
            return None;
        }
        let values = rotation
            .iter()
            .map(Value::as_f64)
            .collect::<Option<Vec<_>>>()?;
        let previous_values = before_rotation
            .iter()
            .map(Value::as_f64)
            .collect::<Option<Vec<_>>>()?;
        let norm = values.iter().map(|value| value * value).sum::<f64>().sqrt();
        let previous_norm = previous_values
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if !position.is_finite()
            || !before_position.is_finite()
            || !norm.is_finite()
            || !previous_norm.is_finite()
            || (norm - 1.).abs() > 0.01
            || (previous_norm - 1.).abs() > 0.01
        {
            return None;
        }
        let dot = values
            .iter()
            .zip(previous_values)
            .map(|(left, right)| left * right)
            .sum::<f64>()
            / (norm * previous_norm);
        let angle = 2. * dot.abs().clamp(0., 1.).acos().to_degrees();
        if delta > maximum_position {
            maximum_position = delta;
            position_joint = name;
        }
        if angle > maximum_angle {
            maximum_angle = angle;
            angle_joint = name;
        }
        paired += 1;
    }
    (paired >= 10).then(|| {
        json!({
            "paired_joints": paired,
            "maximum_placement_relative_position_delta_m": maximum_position,
            "maximum_local_rotation_delta_degrees": maximum_angle,
            "position_joint": position_joint,
            "rotation_joint": angle_joint,
            "position_delta_per_60hz_frame_m": maximum_position / (f64::from(dt) * 60.),
            "rotation_delta_per_60hz_frame_degrees": maximum_angle / (f64::from(dt) * 60.),
        })
    })
}

struct Harness {
    engine: Engine,
    demo: Showcase,
    frames: Vec<Value>,
    screenshots: Vec<Value>,
    checks: Vec<Value>,
    scenarios: Vec<Value>,
    started: Instant,
}

impl Harness {
    fn state(&self) -> Value {
        self.demo.player.as_ref().unwrap().state(&self.engine)
    }

    fn wait_gpu(&self) -> myth::Result<()> {
        self.engine
            .renderer
            .device()
            .unwrap()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(error)?;
        Ok(())
    }

    // Read local TRS for every bound bone, rather than relying on the display
    // pose hash or a few named foot joints. No simulation/update occurs here.
    fn contact_snapshot(&self) -> Value {
        let state = self.state();
        let mut bones = BTreeMap::new();
        let mut mixers = BTreeMap::new();
        let mut wrapper = Value::Null;
        if let Some(scene) = self.engine.scene_manager.active_scene() {
            for (root, mixer) in &scene.animation_mixers {
                let actions: BTreeMap<_, _> = mixer
                    .actions()
                    .map(|(handle, action)| {
                        (
                            format!("{handle:?}"),
                            json!({"time":action.time,"time_scale":action.time_scale,
                        "weight":action.weight,"enabled":action.enabled,"paused":action.paused,
                        "loop_mode":format!("{:?}",action.loop_mode)}),
                        )
                    })
                    .collect();
                mixers.insert(
                    format!("{root:?}"),
                    json!({"time":mixer.time,"time_scale":mixer.time_scale,
                    "enabled":mixer.enabled,"registered_actions":actions}),
                );
            }
            for (_, skin) in &scene.skins {
                if let Some(skeleton) = scene.skeleton_pool.get(skin.skeleton) {
                    for &bone in &skeleton.bones {
                        if let Some(node) = scene.node(bone) {
                            let pose = &node.transform;
                            bones.insert(format!("{bone:?}"), json!({
                                "position":pose.position.to_array(),
                                "rotation":pose.rotation.to_array(),"scale":pose.scale.to_array(),
                            }));
                        }
                    }
                }
            }
            if let Some(placement) = scene.find_node_by_name("Player placement")
                && let Some(node) = scene.node(placement)
                && let Some(root) = node.children().first().and_then(|&root| scene.node(root))
            {
                wrapper = json!({"position":root.transform.position.to_array(),
                    "rotation":root.transform.rotation.to_array(),"scale":root.transform.scale.to_array()});
            }
        }
        let bone_trs_finite = bones.values().all(|pose| {
            ["position", "rotation", "scale"].iter().all(|key| {
                pose[*key].as_array().is_some_and(|values| {
                    values
                        .iter()
                        .all(|value| value.as_f64().is_some_and(f64::is_finite))
                })
            })
        });
        json!({"controller":subset(&state,&["center","eye","feet","forward","velocity",
            "ground_normal","mode","events","event_bits","displacement","contacts",
            "total_contacts","jumped","landed","accepted_frames","pending_frames",
            "ready","spawned","pending","placement_feet","camera_world"]),
            "bone_local_trs":bones,"bone_local_trs_finite":bone_trs_finite,
            "actual_mixer_actions":mixers,
            "wrapper":wrapper,"grounding":state["grounding"]})
    }

    fn check(&mut self, name: &str, passed: bool, observed: Value, expected: &str) {
        self.checks.push(
            json!({"name": name, "passed": passed, "observed": observed, "expected": expected}),
        );
    }

    fn step(&mut self, scenario: &str, image_name: Option<&str>) -> myth::Result<Value> {
        self.step_dt(scenario, image_name, DT)
    }

    fn step_dt(
        &mut self,
        scenario: &str,
        image_name: Option<&str>,
        dt: f32,
    ) -> myth::Result<Value> {
        let spawn_before = (!self.demo.player.as_ref().unwrap().ready()).then(|| self.state());
        self.demo.update(&mut self.engine, dt);
        self.engine.update(dt);
        let state = self.finish_frame(scenario, image_name, dt)?;
        if state["collision"]["spawn_rejected"] == true {
            self.frames.last_mut().unwrap()["spawn_rejection_before_update"] = spawn_before.map_or(Value::Null, |before| json!({
                "controller":subset(&before,SPAWN_TRANSACTION_KEYS),
                "presentation":subset(&before,&["placement_feet","camera_world"]),
                "actual_animation_actions":before["animation_blend"]["actions"],
                "spawned":before["spawned"],
                "capture_point":"Immediately before Showcase::update, after any caller reset; not the previous rendered candidate's state. Observable fields only, not private controller accumulator state.",
            }));
        }
        Ok(state)
    }

    /// Capture a frame after the owning host has completed exactly one engine
    /// update. Isolated camera probes deliberately do not advance WalkControls.
    fn finish_frame(
        &mut self,
        scenario: &str,
        image_name: Option<&str>,
        dt: f32,
    ) -> myth::Result<Value> {
        let request = image_name
            .map(|_| self.engine.request_frame_readback())
            .transpose()
            .map_err(error)?;
        let contact_before = std::env::args()
            .any(|arg| arg == "--slope-capture")
            .then(|| self.contact_snapshot());
        self.demo.render_frame(&mut self.engine);
        let contact_evidence = contact_before.map(|before| {
            let after = self.contact_snapshot();
            let bound = after["grounding"]["bound"] == true;
            let wrapper_y_only = !bound || (before["wrapper"]["position"][0] == after["wrapper"]["position"][0]
                && before["wrapper"]["position"][2] == after["wrapper"]["position"][2]
                && before["wrapper"]["rotation"] == after["wrapper"]["rotation"]
                && before["wrapper"]["scale"] == after["wrapper"]["scale"]);
            let pending_held = after["controller"]["pending"] != true || !bound
                || (after["grounding"]["held"] == true
                    && before["grounding"]["offset"] == after["grounding"]["offset"]
                    && before["wrapper"] == after["wrapper"]);
            json!({"bound":bound,"bone_count":after["bone_local_trs"].as_object().map_or(0,|rows|rows.len()),
                "controller_unchanged":before["controller"]==after["controller"],
                "all_bone_local_trs_finite":before["bone_local_trs_finite"]==true&&after["bone_local_trs_finite"]==true,
                "all_bone_local_trs_unchanged":before["bone_local_trs"]==after["bone_local_trs"],
                "actual_mixer_actions_unchanged":before["actual_mixer_actions"]==after["actual_mixer_actions"],
                "wrapper_y_only":wrapper_y_only,"pending_visual_held":pending_held,
                "before_wrapper":before["wrapper"],"after_wrapper":after["wrapper"],
                "scope":"Immediately around normal render_frame/finish_presentation, after the single ordinary Engine update. All bound local bone TRS and real action time/weight/state are compared exactly; private controller accumulator state is not exported."})
        });
        if request.is_some() || self.frames.len().is_multiple_of(3) {
            self.wait_gpu()?;
        }
        self.engine.poll_device();
        let state = self.state();
        let image_name = match image_name {
            Some("long-frame") if state["pending"] == true => Some("long-frame-pending"),
            Some("long-frame") => Some("long-frame-resolved"),
            other => other,
        };
        let terrain = self.engine.renderer.terrain_stats();
        let content = self.engine.renderer.terrain_content_stats();
        let linear = self.engine.renderer.terrain_linear_stats();
        let frame = self.frames.len();
        self.frames.push(json!({
            "frame": frame,
            "scenario": scenario,
            "display_dt": dt,
            "wall_seconds": self.started.elapsed().as_secs_f64(),
            "player": compact_state(&state, image_name.is_some()),
            "render": {
                "terrain": {"active_pages": terrain.active_pages, "settled": terrain.is_settled, "last_error": terrain.last_error},
                "content": {"draw_instances": content.draw_instances, "trees": content.tree_instances, "rocks": content.rock_instances, "grass": content.grass_instances, "resident_pages": content.residency.iter().map(|row| row.resident_pages).sum::<usize>(), "pending_pages": content.residency.iter().map(|row| row.pending_pages).sum::<usize>(), "settled": content.is_settled, "last_error": content.last_error},
                "linear": {"drawn_meshes": linear.drawn_meshes, "settled": linear.is_settled, "last_error": linear.last_error},
            },
        }));
        if let Some(evidence) = contact_evidence {
            self.frames.last_mut().unwrap()["visual_contact_invariance"] = evidence;
        }
        if let (Some(request), Some(image_name)) = (request, image_name) {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut image = loop {
                if let Some(image) = self
                    .engine
                    .try_take_frame_readback(request)
                    .map_err(error)?
                {
                    break image;
                }
                if Instant::now() > deadline {
                    return Err(error("submitted character screenshot did not complete"));
                }
                self.engine.poll_device();
                std::thread::sleep(Duration::from_millis(1));
            };
            if image.pixel_format == FrameReadbackPixelFormat::Bgra8 {
                for pixel in image.pixels.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
            }
            let filename = format!("play-{frame:05}-{image_name}.png");
            image::save_buffer(
                self.demo.options.output.join(&filename),
                &image.pixels,
                image.width,
                image.height,
                image::ColorType::Rgba8,
            )
            .map_err(error)?;
            self.screenshots.push(json!({"frame": frame, "scenario": scenario, "display_dt": dt, "file": filename, "size": [image.width, image.height], "player": compact_state(&state, true)}));
        }
        std::thread::sleep(Duration::from_millis(2));
        Ok(state)
    }

    fn settle(&mut self, scenario: &str) -> myth::Result<Value> {
        self.engine.input.release_all_inputs();
        let start = Instant::now();
        let mut stable = 0;
        for _ in 0..1800 {
            let state = self.step(scenario, None)?;
            if state["spawned"] == false && state["collision"]["spawn_rejected"] == true {
                return Err(error(format!(
                    "{scenario}: initial spawn candidate was rejected; this is not a streaming wait"
                )));
            }
            let ready = self.demo.player.as_ref().unwrap().ready()
                && state["pending"] == false
                && mode(&state) == "Grounded"
                && self.engine.renderer.terrain_stats().is_settled
                && self.engine.renderer.terrain_content_stats().is_settled
                && self.engine.renderer.terrain_linear_stats().is_settled;
            stable = if ready { stable + 1 } else { 0 };
            if stable >= 30 && self.demo.settled > 120 {
                return self.step(scenario, Some("settled"));
            }
            if start.elapsed() > Duration::from_secs(180) {
                break;
            }
        }
        Err(error(format!(
            "player/render streams failed to settle in {scenario}"
        )))
    }

    fn reset(&mut self, scenario: &str, eye: Vec3, target: Vec3) -> myth::Result<Value> {
        self.engine.input.release_all_inputs();
        self.demo
            .player
            .as_mut()
            .unwrap()
            .reset(&self.engine, eye, target)?;
        self.settle(scenario)
    }

    fn frames(
        &mut self,
        scenario: &str,
        count: usize,
        keys: &[Key],
        running: bool,
        images: &[(usize, &str)],
    ) -> myth::Result<Vec<Value>> {
        self.engine.input.release_all_inputs();
        for &key in keys {
            self.engine.input.inject_key(key, ButtonState::Pressed);
        }
        self.select_running_input(running);
        let mut states = Vec::with_capacity(count);
        for frame in 0..count {
            let image = images
                .iter()
                .find(|(index, _)| *index == frame)
                .map(|(_, name)| *name);
            states.push(self.step(scenario, image)?);
            // The desired mode is selected through a real one-frame edge;
            // releasing the key must preserve it for the remaining frames.
            self.engine
                .input
                .inject_key(Key::ShiftLeft, ButtonState::Released);
        }
        for &key in keys {
            self.engine.input.inject_key(key, ButtonState::Released);
        }
        Ok(states)
    }

    fn select_running_input(&mut self, running: bool) {
        self.engine
            .input
            .inject_key(Key::ShiftLeft, ButtonState::Released);
        self.engine
            .input
            .inject_key(Key::ShiftRight, ButtonState::Released);
        if self.demo.player.as_ref().unwrap().run_selected() != running {
            self.engine
                .input
                .inject_key(Key::ShiftLeft, ButtonState::Pressed);
        }
    }

    fn check_character_ready(&mut self, state: &Value) -> myth::Result<()> {
        let model = &self.demo.options.character;
        let profile_path = model
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join("character-profile.json");
        let profile: Value = if profile_path.is_file() {
            serde_json::from_slice(&std::fs::read(&profile_path)?).map_err(error)?
        } else {
            Value::Null
        };
        let knight = model
            .file_name()
            .is_some_and(|name| name == "Knight-locomotion.glb");
        let expected_skin = profile["verification"]["skin_mesh_count"]
            .as_u64()
            .or(knight.then_some(6));
        let expected_bones = profile["verification"]["bone_count"]
            .as_u64()
            .or(knight.then_some(41));
        let expected_meshes = profile["verification"]["mesh_count"]
            .as_u64()
            .or(knight.then_some(8));
        let profile_name = profile["name"].as_str();
        let expected_air = profile["clips"]["airborne"].is_string();
        self.check(
            "character-ready-and-skinned",
            state["ready"] == true && expected_skin.is_some() && expected_bones.is_some()
                && state["skin_mesh_count"].as_u64() == expected_skin
                && state["bone_count"].as_u64() == expected_bones
                && expected_meshes.is_none_or(|count| state["mesh_count"] == count)
                && profile_name.is_none_or(|name| state["model_name"] == name)
                && (!expected_air || state["air_animations"] == true),
            json!({
                "actual": subset(state, &["ready", "model_name", "mesh_count", "skin_mesh_count", "bone_count", "air_animations"]),
                "profile": profile_path, "expected_name": profile_name,
                "expected_skin_mesh_count": expected_skin, "expected_bone_count": expected_bones,
                "expected_mesh_count": expected_meshes, "six_clip_profile": expected_air,
                "legacy_knight_fallback": knight,
            }),
            "ready character's actual imported mesh/skin/joint counts match the verified asset profile; six-clip profiles have real takeoff, airborne and landing clips (legacy Knight: 8 meshes, 6 skins, 41 joints)",
        );
        let settings = self.demo.options.movement_speed;
        let walk = f64::from(settings.walk_speed_mps);
        let run = f64::from(settings.run_speed_mps);
        self.check("character-configured-movement-after-reset",
                state["locomotion"]["walk_speed"].as_f64().is_some_and(|actual| (actual-walk).abs()<0.0001)
                    && state["locomotion"]["run_speed"].as_f64().is_some_and(|actual| (actual-run).abs()<0.0001)
                    && state["movement_speed"]["source_walk_speed_mps"].as_f64().is_some_and(|actual| profile["movement"]["walk_speed_mps"].as_f64().is_none_or(|source| (actual-source).abs()<0.0001))
                    && state["movement_speed"]["source_run_speed_mps"].as_f64().is_some_and(|actual| profile["movement"]["run_speed_mps"].as_f64().is_none_or(|source| (actual-source).abs()<0.0001)),
                json!({"expected_walk_speed_mps":walk,"expected_run_speed_mps":run,"actual_controller":state["locomotion"],"speed_settings":state["movement_speed"],"asset_source_movement":profile["movement"]}),
                "the real controller retains configured showcase speeds through spawn/reset while the source profile speeds remain unchanged as reference data; ground cadence follows physical speed and the original stride");
        Ok(())
    }

    fn bridge_traverse(&mut self) -> myth::Result<()> {
        let initial = self.reset(
            "bridge-spawn",
            Vec3::new(240., 22., 216.),
            Vec3::new(BRIDGE_X, 22., 216.),
        )?;
        self.check_character_ready(&initial)?;
        let mut states = self.frames(
            "bridge-walk",
            600,
            &[Key::W],
            false,
            &[(300, "walking-approach"), (599, "walking-on-deck")],
        )?;
        states.extend(self.frames(
            "bridge-run",
            700,
            &[Key::W],
            true,
            &[(200, "running-bridge-center"), (699, "running-east-bank")],
        )?);
        states.extend(self.frames("bridge-stop", 60, &[], false, &[(59, "stopped-east-bank")])?);
        let final_state = states.last().unwrap();
        let final_feet = vector(final_state, "feet")?;
        self.check(
            "bridge-traversal-reaches-east-bank",
            final_feet[0] > 300.,
            json!({"start": initial["feet"], "end": final_feet}),
            "feet X advances from 240 to greater than 300 metres",
        );
        let mut deck_heights = Vec::new();
        for state in &states {
            let feet = vector(state, "feet")?;
            if (260.0..=285.0).contains(&feet[0])
                && mode(state) == "Grounded"
                && state["pending"] == false
            {
                deck_heights.push(feet[1]);
            }
        }
        let max_error = deck_heights
            .iter()
            .map(|height| (height - BRIDGE_Y - SKIN).abs())
            .fold(0.0, f64::max);
        self.check("bridge-deck-grounded-support", !deck_heights.is_empty() && max_error < 0.1, json!({"samples": deck_heights.len(), "min_feet_y": deck_heights.iter().copied().reduce(f64::min), "max_feet_y": deck_heights.iter().copied().reduce(f64::max), "expected_y": BRIDGE_Y + SKIN, "max_error_m": max_error}), "Grounded bridge-centre samples at 13.4 m deck + 0.015 m skin, within 0.1 m");
        self.check(
            "bridge-traversal-never-stuck",
            states.iter().all(|state| mode(state) != "Stuck"),
            json!({"stuck_frames": states.iter().filter(|state| mode(state) == "Stuck").count()}),
            "no Stuck controller frame",
        );
        for clip in ["Walking_A", "Running_A"] {
            let hashes: BTreeSet<_> = states
                .iter()
                .filter(|state| state["animation"] == clip && state["animation_active"] == true)
                .filter_map(|state| state["bone_pose_hash"].as_str())
                .collect();
            self.check(
                &format!("{clip}-evaluates-skeleton"),
                hashes.len() > 1,
                json!({"clip": clip, "distinct_evaluated_bone_poses": hashes.len()}),
                "active named animation changes actual imported joint TRS across frames",
            );
        }
        self.scenarios.push(json!({"name": "bridge-traverse", "initial": compact_state(&initial, true), "final": compact_state(final_state, true), "walk_frames": 600, "run_frames": 700, "stop_frames": 60}));
        Ok(())
    }

    fn parapet(&mut self) -> myth::Result<()> {
        let initial = self.reset(
            "parapet-spawn",
            Vec3::new(BRIDGE_X, 18., 216.),
            Vec3::new(BRIDGE_X, 18., 217.),
        )?;
        let states = self.frames(
            "parapet-walk",
            180,
            &[Key::W],
            false,
            &[(45, "approaching-parapet"), (179, "blocked-by-parapet")],
        )?;
        let start = vector(&initial, "feet")?;
        let mut maximum_z = start[2];
        let mut distance = 0.0_f64;
        for state in &states {
            let feet = vector(state, "feet")?;
            maximum_z = maximum_z.max(feet[2]);
            distance = distance.max((feet[0] - start[0]).hypot(feet[2] - start[2]));
        }
        let contacts: u64 = states
            .iter()
            .map(|state| state["contacts"].as_u64().unwrap_or(0))
            .sum();
        self.check("parapet-blocks-capsule", maximum_z <= 218.5 - 0.25 + 0.1 && distance < 2.5 && contacts > 0, json!({"max_feet_z": maximum_z, "max_horizontal_distance_m": distance, "contacts": contacts}), "Z <= 218.35 m, travel < 2.5 m, and actual collision contacts");
        self.check(
            "parapet-never-stuck",
            states.iter().all(|state| mode(state) != "Stuck"),
            json!({"stuck_frames": states.iter().filter(|state| mode(state) == "Stuck").count()}),
            "blocking is resolved without Stuck mode",
        );
        self.scenarios.push(json!({"name": "parapet", "initial": compact_state(&initial, true), "final": compact_state(states.last().unwrap(), true)}));
        Ok(())
    }

    fn jump(&mut self) -> myth::Result<()> {
        let initial = self.reset(
            "jump-spawn",
            Vec3::new(BRIDGE_X, 18., 216.),
            Vec3::new(BRIDGE_X, 18., 217.),
        )?;
        let mut states =
            self.frames("jump-press", 1, &[Key::Space], false, &[(0, "jump-start")])?;
        states.extend(self.frames(
            "jump-release",
            180,
            &[],
            false,
            &[(23, "jump-apex"), (179, "jump-landed")],
        )?);
        self.check_jump("bridge-jump", &initial, &states)?;
        self.check_jump_experience("bridge-jump", &initial, &states)?;
        Ok(())
    }

    fn check_jump_experience(
        &mut self,
        name: &str,
        initial: &Value,
        states: &[Value],
    ) -> myth::Result<()> {
        let Some(takeoff) = states.iter().position(|state| state["jumped"] == true) else {
            self.check(
                &format!("{name}-timing"),
                false,
                json!({"jumped": false}),
                "a real jump has observable takeoff and landing",
            );
            return Ok(());
        };
        let landing = states
            .iter()
            .enumerate()
            .skip(takeoff + 1)
            .find_map(|(index, state)| (state["landed"] == true).then_some(index));
        let accepted = landing.map(|landing| {
            states[takeoff..landing]
                .iter()
                .filter(|state| state["pending"] == false)
                .count()
        });
        let airtime = accepted.map(|count| count as f64 * f64::from(DT));
        let start_y = vector(initial, "feet")?[1];
        let mut rise = 0_f64;
        for state in states {
            rise = rise.max(vector(state, "feet")?[1] - start_y);
        }
        self.check(
            &format!("{name}-timing"),
            airtime.is_some_and(|time| (0.50..=0.68).contains(&time)) && (0.75..=0.90).contains(&rise),
            json!({"apex_rise_m": rise, "accepted_airtime_s": airtime, "takeoff_frame": takeoff, "landing_frame": landing, "gravity_m_per_s2": 18., "initial_up_speed_m_per_s": 5.4}),
            "approximately 0.8m apex and 0.6s airtime, allowing the shared 60Hz integration and ordinary ground-snap distance",
        );
        if initial["air_animations"] == true {
            let wrong_air: Vec<_> = states
                .iter()
                .enumerate()
                .filter(|(_, state)| {
                    mode(state) == "Airborne"
                        && state["pending"] == false
                        && !matches!(
                            state["animation"].as_str(),
                            Some("Jump_Start" | "Jump_Idle")
                        )
                })
                .map(|(index, state)| json!({"frame": index, "animation": state["animation"]}))
                .collect();
            self.check(&format!("{name}-airborne-animation"), wrong_air.is_empty(), json!({"wrong_airborne_clip_frames": wrong_air}), "every committed airborne frame uses the imported takeoff or airborne pose, never Idle");
            for clip in ["Jump_Start", "Jump_Idle", "Jump_Land"] {
                let hashes: BTreeSet<_> = states
                    .iter()
                    .filter(|state| state["animation"] == clip && state["animation_active"] == true)
                    .filter_map(|state| state["bone_pose_hash"].as_str())
                    .collect();
                self.check(&format!("{name}-{clip}-evaluates-skeleton"), hashes.len() > 1,
                    json!({"clip": clip, "distinct_evaluated_bone_poses": hashes.len()}),
                    "the real named jump-phase animation changes evaluated imported joint transforms");
            }
        }
        self.check_native_air_timing(name, initial, states, f64::from(DT), true)?;
        Ok(())
    }

    fn check_native_air_timing(
        &mut self,
        name: &str,
        initial: &Value,
        states: &[Value],
        display_dt: f64,
        require_takeoff: bool,
    ) -> myth::Result<()> {
        let directory = self
            .demo
            .options
            .character
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let profile_path = directory.join("character-profile.json");
        let profile: Value = if profile_path.is_file() {
            serde_json::from_slice(&std::fs::read(&profile_path)?).map_err(error)?
        } else {
            Value::Null
        };
        if profile["animation"]["native_timing"] != true
            && initial["animation_blend"]["native_timing"] != true
        {
            return Ok(());
        }
        let source_path = directory.join("source-manifest.json");
        let source: Value = if source_path.is_file() {
            serde_json::from_slice(&std::fs::read(&source_path)?).map_err(error)?
        } else {
            Value::Null
        };
        let jumped = states.iter().position(|state| state["jumped"] == true);
        let landed = states.iter().position(|state| state["landed"] == true);
        self.check(
            &format!("{name}-native-air-events-observed"),
            initial["air_animations"] == true
                && profile["animation"]["native_timing"] == true
                && initial["animation_blend"]["native_timing"] == true
                && landed.is_some()
                && (!require_takeoff || jumped.is_some_and(|jumped| Some(jumped) < landed)),
            json!({"takeoff_frame":jumped,"landing_frame":landed,
                "takeoff_required":require_takeoff,"profile":profile_path}),
            "the native timing policy is active and the requested real physical takeoff/contact events are captured; absence of a required event is not a timing pass",
        );
        let Some(landing) = landed else {
            return Ok(());
        };
        self.check_native_contact(name, states, landing, display_dt)?;
        for (role, profile_role, event, end) in [
            ("Jump_Start", "jump_start", jumped, landing),
            ("Jump_Land", "land", Some(landing), states.len()),
        ] {
            if role == "Jump_Start" && !require_takeoff {
                continue;
            }
            let Some(start) = event else {
                continue;
            };
            if start >= end {
                self.check(
                    &format!("{name}-{role}-native-capture-window"),
                    false,
                    json!({"event_frame":start,"window_end":end}),
                    "the real phase event precedes the end of its captured action window",
                );
                continue;
            }
            let expected_name = profile["clips"][profile_role].as_str().unwrap_or(role);
            let declared_duration = profile["durations_seconds"][expected_name].as_f64();
            let source_clip = &source["clips"][profile_role];
            let source_duration = source_clip["range_frames"][0]
                .as_f64()
                .zip(source_clip["range_frames"][1].as_f64())
                .zip(source_clip["source"]["fps"].as_f64())
                .and_then(|((start, end), fps)| {
                    let duration = (end - start) / fps;
                    (fps > 0. && duration.is_finite() && duration > 0.).then_some(duration)
                });
            let committed: Vec<_> = states[start..end]
                .iter()
                .enumerate()
                .filter(|(_, state)| state["pending"] == false)
                .collect();
            let rows: Vec<_> = committed
                .iter()
                .filter_map(|(index, state)| {
                    animation_action(state, role).map(|action| (start + *index, *state, action))
                })
                .collect();
            let duration = rows
                .first()
                .and_then(|(_, _, action)| action["duration"].as_f64())
                .unwrap_or(0.);
            let metadata_matches = duration > 0.
                && declared_duration.is_some_and(|declared| (declared - duration).abs() < 0.0001)
                && (!source_path.is_file()
                    || source_duration.is_some_and(|source| (source - duration).abs() < 0.0001));
            let wrong_rates: Vec<_> = rows
                .iter()
                .filter(|(_, state, action)| {
                    state["animation_blend"]["native_timing"] != true
                        || action["name"] != expected_name
                        || action["enabled"] != true
                        || action["loop_mode"] != "Once"
                        || !action["time_scale"]
                            .as_f64()
                            .is_some_and(|rate| (rate - 1.).abs() < 0.00001)
                        || !action["time"].as_f64().is_some_and(|time| {
                            time.is_finite() && time >= 0. && time <= duration + 0.0001
                        })
                })
                .map(|(index, _, action)| json!({"frame":index,"action":action}))
                .collect();
            let mut maximum_clock_step_error = 0_f64;
            let mut clock_samples = 0_usize;
            for pair in rows.windows(2) {
                if let (Some(previous), Some(current)) =
                    (pair[0].2["time"].as_f64(), pair[1].2["time"].as_f64())
                {
                    maximum_clock_step_error = maximum_clock_step_error
                        .max((current - (previous + display_dt).min(duration)).abs());
                    clock_samples += 1;
                }
            }
            let first_visible = rows.iter().find(|(_, _, action)| {
                action["weight"]
                    .as_f64()
                    .is_some_and(|weight| weight > 0.00001)
            });
            let terminal_visible = rows.iter().find(|(_, state, action)| {
                action["time"]
                    .as_f64()
                    .is_some_and(|time| time >= duration - 0.0001)
                    && action["paused"] == true
                    && action["weight"]
                        .as_f64()
                        .is_some_and(|weight| weight >= 0.02)
                    && state["bone_pose_hash"].is_string()
            });
            let first_time = first_visible.and_then(|(_, _, action)| action["time"].as_f64());
            self.check(
                &format!("{name}-{role}-native-rate-and-complete-clip"),
                metadata_matches
                    && !rows.is_empty()
                    && rows.len() == committed.len()
                    && wrong_rates.is_empty()
                    && maximum_clock_step_error < 0.0002
                    && first_time.is_some_and(|time| time <= display_dt + 0.0002)
                    && terminal_visible.is_some(),
                json!({"role":role,"actual_clip":expected_name,"imported_duration_s":duration,
                    "profile_duration_s":declared_duration,"source_segment_duration_s":source_duration,
                    "source_manifest":source_path,"source_frame_range":source_clip["range_frames"],
                    "first_contributing_time_s":first_time,
                    "terminal_contributing_frame":terminal_visible.map(|(index,_,_)|index),
                    "committed_frames":committed.len(),"actual_action_rows":rows.len(),
                    "clock_step_samples":clock_samples,"maximum_1x_clock_step_error_s":maximum_clock_step_error,
                    "invalid_actual_actions":wrong_rates.iter().take(8).collect::<Vec<_>>() }),
                "the actual enabled Once action starts at contact/takeoff, advances at 1x accepted display time, matches the declared clip interval, and retains at least 2% actual contribution in the evaluated imported pose at its paused final frame; this is runtime time/contribution coverage, not source-pose fidelity or animation naturalness",
            );
            if role == "Jump_Land" {
                let fade = profile["animation"]["landing_blend_out_seconds"]
                    .as_f64()
                    .unwrap_or(0.18)
                    .min(duration);
                let early_drop: Vec<_> = rows
                    .iter()
                    .filter(|(_, _, action)| {
                        action["time"].as_f64().is_some_and(|time| {
                            time > 0.2 && time < duration - fade - display_dt
                        }) && !action["weight"].as_f64().is_some_and(|weight| weight >= 0.2)
                    })
                    .map(|(index, _, action)| json!({"frame":index,"time":action["time"],"weight":action["weight"]}))
                    .collect();
                let handoff = terminal_visible.and_then(|(terminal, _, _)| {
                    rows.iter().find(|(index, state, action)| {
                        let gait_weight: f64 = state["animation_blend"]["actions"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter(|action| {
                                action["enabled"] == true
                                    && matches!(
                                        action["role"].as_str(),
                                        Some("Idle" | "Walking_A" | "Running_A")
                                    )
                            })
                            .filter_map(|action| action["weight"].as_f64())
                            .sum();
                        index > terminal
                            && mode(state) == "Grounded"
                            && action["weight"]
                                .as_f64()
                                .is_some_and(|weight| weight < 0.02)
                            && gait_weight > 0.98
                            && state["bone_pose_hash"].is_string()
                    })
                });
                self.check(
                    &format!("{name}-native-landing-recovery-and-handoff"),
                    terminal_visible.is_some() && early_drop.is_empty() && handoff.is_some(),
                    json!({"source_or_profile_duration_s":source_duration.or(declared_duration),
                        "tail_blend_seconds":fade,"terminal_frame":terminal_visible.map(|(index,_,_)|index),
                        "recovered_gait_frame":handoff.map(|(index,_,_)|index),
                        "premature_recovery_contribution_drop":early_drop.iter().take(8).collect::<Vec<_>>() }),
                    "actual landing contribution remains present through recovery before the final source tail, reaches its final evaluated frame, then returns to the actual idle/walk/run contributions; missing tail or missing handoff is a failure, not an inferred pass",
                );
            }
        }
        Ok(())
    }

    fn check_native_contact(
        &mut self,
        name: &str,
        states: &[Value],
        landing: usize,
        display_dt: f64,
    ) -> myth::Result<()> {
        let contact = &states[landing];
        if contact["grounding"]["bound"] != true {
            self.check(
                &format!("{name}-native-visible-contact"),
                true,
                json!({"status":"skipped","reason":"No hash-bound skinned-sole contract; joint origins cannot measure visible contact."}),
                "visible contact requires evaluated sole geometry for this exact model",
            );
            self.checks.last_mut().unwrap()["skipped"] = json!(true);
            return Ok(());
        }
        let previews: Vec<_> = states[..landing]
            .iter()
            .enumerate()
            .filter(|(_, state)| {
                state["animation_blend"]["landing_preview_active"] == true
                    && state["pending"] == false
            })
            .collect();
        let prediction_error =
            contact["landing_prediction"]["last_actual_contact_minus_previous_prediction_seconds"]
                .as_f64();
        let prepared_source = prediction_error
            .is_some_and(|error| error.is_finite() && error.abs() <= 2. * f64::from(DT) + 0.0001)
            && !previews.is_empty()
            && previews.iter().all(|(_, state)| {
                let prediction = &state["landing_prediction"];
                mode(state) == "Airborne"
                    && state["landed"] == false
                    && prediction["status"] == "ready-contact"
                    && prediction["last_future_steps"]
                        .as_u64()
                        .is_some_and(|steps| (1..=8).contains(&steps))
                    && animation_action(state, "Jump_Land").is_some_and(|action| {
                        action["paused"] == true
                            && action["enabled"] == true
                            && action["time"]
                                .as_f64()
                                .is_some_and(|time| time.abs() < 0.0001)
                            && action["weight"].as_f64().is_some_and(|weight| weight > 0.)
                    })
            });
        self.check(
            &format!("{name}-native-contact-anticipated-without-false-event"),
            prepared_source,
            json!({"preview_frames":previews.len(),
                "first_preview_frame":previews.first().map(|(index,_)|index),
                "last_preview_frame":previews.last().map(|(index,_)|index),
                "actual_contact_frame":landing,"final_prediction":contact["landing_prediction"]}),
            "an independently covered controller preview prepares the actual paused first landing pose while the real player is still airborne, predicts contact within two fixed steps, and does not manufacture the physical LANDED event",
        );
        // The renderer intentionally interpolates one fixed physics step in
        // the past. Separate that placement delay from a tucked animation
        // continuing to float above its own placement after physical contact.
        let interpolation_frames = (f64::from(DT) / display_dt).ceil() as usize;
        let review_frames = (0.1 / display_dt).ceil() as usize + interpolation_frames;
        let mut rows = Vec::new();
        for (offset, state) in states.iter().skip(landing).take(review_frames).enumerate() {
            if state["pending"] == true || mode(state) != "Grounded" {
                continue;
            }
            let grounding = &state["grounding"];
            let feet = vector(state, "feet")?;
            let support = vector(grounding, "support_point")?;
            let normal = vector(grounding, "support_normal")?;
            let animation_gap = grounding["sample_min_plane_distance"].as_f64();
            let placement_gap: f64 = (0..3)
                .map(|axis| (support[axis] - feet[axis]) * normal[axis])
                .sum();
            let physical_gap = animation_gap.map(|gap| gap + placement_gap);
            rows.push(json!({"frames_after_contact":offset,
                "animation_sole_gap_m":animation_gap,"interpolated_placement_gap_m":placement_gap,
                "sole_gap_above_physical_support_m":physical_gap}));
        }
        let animation_aligned = !rows.is_empty()
            && rows.iter().all(|row| {
                row["animation_sole_gap_m"]
                    .as_f64()
                    .is_some_and(|gap| gap.is_finite() && (-0.001..=0.035).contains(&gap))
            });
        let settled: Vec<_> = rows
            .iter()
            .filter(|row| {
                row["frames_after_contact"].as_u64().unwrap_or(0) >= interpolation_frames as u64
            })
            .collect();
        let physical_aligned = !settled.is_empty()
            && settled.iter().all(|row| {
                row["sole_gap_above_physical_support_m"]
                    .as_f64()
                    .is_some_and(|gap| gap.is_finite() && (-0.002..=0.035).contains(&gap))
            });
        self.check(
            &format!("{name}-native-visible-contact"),
            animation_aligned && physical_aligned,
            json!({"physical_contact_frame":landing,"allowed_render_interpolation_frames":interpolation_frames,
                "maximum_contact_gap_m":0.035,"evaluated_sole_rows":rows}),
            "actual skinned soles are within 35mm of their placement at contact and reach the actual physical support within one normal fixed-step render interpolation delay; no-penetration alone cannot pass a floating landing",
        );
        Ok(())
    }

    fn check_jump(&mut self, name: &str, initial: &Value, states: &[Value]) -> myth::Result<()> {
        let start_y = vector(initial, "feet")?[1];
        let mut maximum_y = start_y;
        for state in states {
            maximum_y = maximum_y.max(vector(state, "feet")?[1]);
        }
        let jumped = states.iter().any(|state| state["jumped"] == true);
        let airborne = states.iter().any(|state| mode(state) == "Airborne");
        let landed = states.iter().any(|state| state["landed"] == true);
        let final_state = states.last().unwrap();
        let final_y = vector(final_state, "feet")?[1];
        self.check(name, jumped && airborne && landed && maximum_y - start_y > 0.4 && mode(final_state) == "Grounded" && (final_y - start_y).abs() < 0.1 && states.iter().all(|state| mode(state) != "Stuck"), json!({"jumped": jumped, "airborne": airborne, "landed": landed, "rise_m": maximum_y - start_y, "final_mode": mode(final_state), "final_height_error_m": final_y - start_y}), "JUMPED -> Airborne -> LANDED, rise > 0.4 m, then Grounded at the original support");
        self.scenarios.push(json!({"name": name, "initial": compact_state(initial, true), "final": compact_state(final_state, true), "maximum_feet_y": maximum_y}));
        Ok(())
    }

    fn pending_transaction(&mut self) -> myth::Result<()> {
        let initial = self.reset(
            "pending-spawn",
            Vec3::new(BRIDGE_X, 18., 216.),
            Vec3::new(BRIDGE_X, 18., 217.),
        )?;
        let frozen = subset(
            &initial,
            &[
                "center",
                "eye",
                "forward",
                "velocity",
                "mode",
                "placement_feet",
                "camera_world",
            ],
        );
        self.demo.player.as_mut().unwrap().clear_collision();
        let after_clear = self.state();
        let mut states = self.frames(
            "pending-input",
            1,
            &[Key::W, Key::Space],
            false,
            &[(0, "pending-input")],
        )?;
        states.extend(self.frames(
            "pending-recovery",
            240,
            &[],
            false,
            &[(25, "buffered-jump"), (239, "restored-and-landed")],
        )?);
        let pending: Vec<_> = states
            .iter()
            .filter(|state| state["pending"] == true)
            .collect();
        let all_frozen = pending.iter().all(|state| {
            subset(
                state,
                &[
                    "center",
                    "eye",
                    "forward",
                    "velocity",
                    "mode",
                    "placement_feet",
                    "camera_world",
                ],
            ) == frozen
        });
        let buffered = pending.iter().any(|state| state["jump_buffered"] == true);
        self.check("missing-page-transaction-freezes-state", !pending.is_empty() && all_frozen && buffered, json!({"pending_frames": pending.len(), "strict_controls_and_presentation_match": all_frozen, "jump_buffer_observed": buffered, "before": frozen, "after_clear_collision": compact_state(&after_clear, true)}), "real collision-manager clear causes Pending; center/eye/forward/velocity/mode/placement/camera remain exactly unchanged, and jump is buffered");
        self.check_jump("buffered-jump-after-page-recovery", &initial, &states)?;
        self.check("pending-jump-buffer-consumed", states.last().unwrap()["jump_buffered"] == false && states.last().unwrap()["pending"] == false, subset(states.last().unwrap(), &["pending", "jump_buffered", "jumped", "landed", "mode"]), "source pages recover, accepted movement consumes the buffered jump, then landing completes");
        Ok(())
    }

    fn source_obstacle_triangles(&self, target: &Value) -> myth::Result<Vec<[Vec3; 3]>> {
        let slot = target["prototype_slot"]
            .as_str()
            .ok_or_else(|| error("missing obstacle prototype slot"))?;
        let scene = self.engine.scene_manager.active_scene().unwrap();
        let binding = scene
            .terrain_instances
            .iter()
            .find_map(|(_, instance)| instance.content_bindings.get(slot))
            .ok_or_else(|| error("obstacle target is not bound to the map"))?;
        let geometry = self
            .engine
            .assets
            .geometries
            .get(binding.geometry)
            .ok_or_else(|| error("obstacle source geometry unavailable"))?;
        let positions = geometry
            .get_attribute("position")
            .ok_or_else(|| error("obstacle source has no positions"))?;
        if geometry.topology != wgpu::PrimitiveTopology::TriangleList
            || geometry.has_morph_targets()
            || positions.format != wgpu::VertexFormat::Float32x3
        {
            return Err(error("unsupported obstacle source geometry"));
        }
        let world = object_matrix(target)?;
        let indices = geometry.index_attribute();
        let count = indices.map_or(positions.count, |indices| indices.count);
        let start = geometry.draw_range.start.min(count);
        let end = geometry.draw_range.end.min(count);
        if (end - start) % 3 != 0 || (end - start) / 3 > 8192 {
            return Err(error("obstacle verification triangle budget exceeded"));
        }
        let point = |element: u32| -> myth::Result<Vec3> {
            let vertex = if let Some(indices) = indices {
                let data = indices
                    .data
                    .as_ref()
                    .ok_or_else(|| error("obstacle indices lack CPU data"))?;
                let width = match indices.format {
                    wgpu::IndexFormat::Uint16 => 2,
                    wgpu::IndexFormat::Uint32 => 4,
                };
                let offset = element as usize * width;
                let bytes = data
                    .get(offset..offset + width)
                    .ok_or_else(|| error("obstacle index out of range"))?;
                if width == 2 {
                    u32::from(u16::from_ne_bytes(bytes.try_into().unwrap()))
                } else {
                    u32::from_ne_bytes(bytes.try_into().unwrap())
                }
            } else {
                element
            };
            let position = positions
                .read_vec3(vertex)
                .ok_or_else(|| error("obstacle source vertex unavailable"))?;
            Ok(world.transform_point3(position))
        };
        let mut triangles = Vec::new();
        for element in (start..end).step_by(3) {
            let triangle = [point(element)?, point(element + 1)?, point(element + 2)?];
            if (triangle[1] - triangle[0])
                .cross(triangle[2] - triangle[0])
                .length_squared()
                > 0.
            {
                triangles.push(triangle);
            }
        }
        Ok(triangles)
    }

    fn obstacle_spawn(
        &mut self,
        kind: &str,
        eye: Vec3,
        target: Vec3,
    ) -> myth::Result<Option<Value>> {
        self.engine.input.release_all_inputs();
        self.demo
            .player
            .as_mut()
            .unwrap()
            .reset(&self.engine, eye, target)?;
        let mut stable = 0;
        for _ in 0..360 {
            let state = self.step(&format!("{kind}-candidate-spawn"), None)?;
            if !state["last_error"].is_null() || !state["collision"]["last_error"].is_null() {
                return Err(error(format!(
                    "{kind} candidate provider error: player={}, collision={}",
                    state["last_error"], state["collision"]["last_error"]
                )));
            }
            if state["collision"]["spawn_rejected"] == true {
                // The source is complete but this candidate is occupied. The
                // typed result is recorded independently from provider errors;
                // the bounded caller can now supply another explicit reset.
                return Ok(None);
            }
            let ready =
                state["ready"] == true && state["pending"] == false && mode(&state) == "Grounded";
            stable = if ready { stable + 1 } else { 0 };
            if stable >= 12 {
                return self
                    .step(
                        &format!("{kind}-candidate-spawn"),
                        Some(if kind == "rock" {
                            "rock-spawn"
                        } else {
                            "trunk-spawn"
                        }),
                    )
                    .map(Some);
            }
        }
        Err(error(format!(
            "{kind} candidate spawn never obtained complete collision coverage"
        )))
    }

    fn obstacle(&mut self, kind: &str, family: Option<&str>) -> myth::Result<()> {
        let label = family.map_or(kind, |family| family.trim_end_matches('-'));
        self.reset(
            &format!("{label}-target-discovery"),
            Vec3::new(240., 22., 216.),
            Vec3::new(BRIDGE_X, 22., 216.),
        )?;
        let mut targets = self
            .demo
            .player
            .as_ref()
            .unwrap()
            .obstacle_targets(&self.engine)?;
        targets.retain(|target| {
            target["kind"] == kind
                && target["ready"] == true
                && target["current"] == true
                && family.is_none_or(|family| {
                    target["prototype_slot"]
                        .as_str()
                        .is_some_and(|slot| slot.starts_with(family))
                })
        });
        let road = Vec3::new(240., 0., 216.);
        let score = |target: &Value| -> f64 {
            let center = vector(target, "center").unwrap_or([f64::INFINITY; 3]);
            let low = vector(target, "min").unwrap_or([0.; 3]);
            let high = vector(target, "max").unwrap_or([0.; 3]);
            (center[0] - 240.).hypot(center[2] - 216.)
                + if target["collision_shape"] == "source_trunk_triangles" {
                    0.
                } else {
                    (high[1] - low[1] - 2.).abs() * 3.
                }
        };
        targets.sort_by(|a, b| score(a).total_cmp(&score(b)));
        let available = targets.len();
        self.scenarios.push(json!({"name": format!("{label}-current-source-candidates"), "required_family":family, "available": available, "sample": targets.iter().take(8).collect::<Vec<_>>(), "maximum_spawn_attempts": 4}));
        let mut attempts = Vec::new();
        let mut selected = None;
        // Four attempts per kind bounds the combined rock/tree search to eight.
        for target in targets
            .into_iter()
            .filter(|target| {
                let Ok(low) = vector(target, "min") else {
                    return false;
                };
                let Ok(high) = vector(target, "max") else {
                    return false;
                };
                let Ok(center) = vector(target, "center") else {
                    return false;
                };
                let height = high[1] - low[1];
                let width = (high[0] - low[0]).max(high[2] - low[2]);
                let source_trunk = target["collision_shape"] == "source_trunk_triangles";
                height > 0.8
                    && height < if source_trunk { 50. } else { 9. }
                    && width < if source_trunk { 50. } else { 9. }
                    && low[1] < 40.
                    && !((center[2] - 216.).abs() < 7. && (230.0..315.0).contains(&center[0]))
            })
            .take(4)
        {
            let low = vec3(&target, "min")?;
            let high = vec3(&target, "max")?;
            let center = vec3(&target, "center")?;
            let world = object_matrix(&target)?;
            let source_trunk = target["collision_shape"] == "source_trunk_triangles";
            let source_triangles = (kind == "rock" || source_trunk)
                .then(|| self.source_obstacle_triangles(&target))
                .transpose()?;
            let section = source_trunk
                .then(|| source_trunk_section(&target, source_triangles.as_ref().unwrap()))
                .transpose()?;
            let toward_road =
                Vec3::new(road.x - center.x, 0., road.z - center.z).normalize_or_zero();
            let (aim, outward, extent) = if let Some((section_low, section_high)) = section {
                let aim = (section_low + section_high) * 0.5;
                let toward_road = Vec3::new(road.x - aim.x, 0., road.z - aim.z).normalize_or_zero();
                let outward = if toward_road.length_squared() > 0.5 {
                    toward_road
                } else {
                    Vec3::X
                };
                let extent = (section_high.x - section_low.x) * outward.x.abs() * 0.5
                    + (section_high.z - section_low.z) * outward.z.abs() * 0.5;
                (aim, outward, extent)
            } else if kind == "tree" {
                let local_low = vec3(&target, "local_min")?;
                let local_high = vec3(&target, "local_max")?;
                let scale = world.x_axis.truncate().length();
                let local_aim = Vec3::new(
                    (local_low.x + local_high.x) * 0.5,
                    (local_low.y + 0.9 / scale).min(local_high.y),
                    (local_low.z + local_high.z) * 0.5,
                );
                let candidates = [
                    world.x_axis.truncate(),
                    -world.x_axis.truncate(),
                    world.z_axis.truncate(),
                    -world.z_axis.truncate(),
                ];
                let outward = candidates
                    .into_iter()
                    .map(|normal| Vec3::new(normal.x, 0., normal.z).normalize_or_zero())
                    .max_by(|a, b| a.dot(toward_road).total_cmp(&b.dot(toward_road)))
                    .unwrap();
                (
                    world.transform_point3(local_aim),
                    outward,
                    (local_high.x - local_low.x).max(local_high.z - local_low.z) * scale * 0.5,
                )
            } else {
                let outward = if toward_road.x.abs() > toward_road.z.abs() {
                    Vec3::X * toward_road.x.signum()
                } else {
                    Vec3::Z * toward_road.z.signum()
                };
                let extent = (high.x - low.x) * outward.x.abs() * 0.5
                    + (high.z - low.z) * outward.z.abs() * 0.5;
                (center, outward, extent)
            };
            let stand_off = extent + 1.5;
            let eye = Vec3::new(
                aim.x + outward.x * stand_off,
                if source_trunk {
                    aim.y + 4.
                } else {
                    high.y + 4.
                },
                aim.z + outward.z * stand_off,
            );
            let look = Vec3::new(aim.x, eye.y, aim.z);
            let initial = match self.obstacle_spawn(label, eye, look) {
                Ok(Some(state)) => state,
                Ok(None) => {
                    attempts.push(json!({"source":target,"spawn_eye":eye.to_array(),
                        "typed_spawn_rejected":true,"spawned":compact_state(&self.state(),true)}));
                    continue;
                }
                Err(failure) => {
                    attempts.push(json!({"source": target, "spawn_eye": eye.to_array(), "failure": failure.to_string()}));
                    continue;
                }
            };
            let feet = vec3(&initial, "feet")?;
            let current = self
                .demo
                .player
                .as_ref()
                .unwrap()
                .obstacle_targets(&self.engine)?
                .into_iter()
                .any(|row| {
                    row["object_id"] == target["object_id"]
                        && row["namespace"] == target["namespace"]
                        && row["source_revision"] == target["source_revision"]
                        && row["ready"] == true
                        && row["current"] == true
                });
            let vertical_overlap = high.y - feet.y > 0.7 && feet.y > low.y - 1.5;
            let direction = -outward;
            let collider = source_triangles
                .map(TriangleMeshCollider::new)
                .transpose()
                .map_err(error)?;
            let mut reference = Value::Null;
            let route_hits_wall = if let Some(collider) = &collider {
                let shape = capsule(&initial)?;
                if collider
                    .vertical_capsule_overlap(vec3(&initial, "center")?, shape)
                    .map_err(error)?
                    .is_some()
                {
                    false
                } else if let Some(hit) = collider
                    .vertical_capsule_cast(vec3(&initial, "center")?, shape, direction * 9.)
                    .map_err(error)?
                {
                    reference = json!({"distance_m": hit.distance, "normal": hit.normal.to_array(), "capsule_center": hit.center.to_array(), "triangles": collider.triangle_count()});
                    let route_distance =
                        initial["locomotion"]["walk_speed"].as_f64().unwrap_or(0.) as f32 * 3.;
                    hit.distance > 0.2
                        && hit.distance < 6_f32.min(route_distance - 0.25)
                        && hit.normal.y.abs() < 0.65
                } else {
                    false
                }
            } else {
                true
            };
            if !current || !vertical_overlap || !route_hits_wall {
                attempts.push(json!({"source": target, "spawn_eye": eye.to_array(), "spawned": compact_state(&initial, true), "selected": false, "reason": {"source_still_current": current, "body_overlaps_source_height": vertical_overlap, "actual_source_cast_hits_steep_face": route_hits_wall}, "source_cast": reference}));
                continue;
            }
            attempts.push(json!({"source": target, "spawn_eye": eye.to_array(), "spawned": compact_state(&initial, true), "selected": true, "source_cast": reference}));
            selected = Some((target, initial, direction, aim, collider, section));
            break;
        }
        let Some((target, initial, direction, aim, collider, section)) = selected else {
            self.check(
                &format!("{label}-reachable-source-selected"),
                false,
                json!({"available_current_targets": available, "attempts": attempts.len()}),
                "select a current, reachable obstacle through finite normal spawn transactions",
            );
            self.scenarios.push(json!({"name": format!("{label}-obstacle-search"), "required_family":family, "available_current_targets": available, "attempts": attempts}));
            return Ok(());
        };
        let motion_trace_start = self.frames.len();
        let states = self.frames(
            &format!("{label}-obstacle-walk"),
            180,
            &[Key::W],
            false,
            &[
                (
                    0,
                    if kind == "rock" {
                        "rock-approach"
                    } else {
                        "trunk-approach"
                    },
                ),
                (
                    90,
                    if kind == "rock" {
                        "rock-contact"
                    } else {
                        "trunk-contact"
                    },
                ),
                (
                    179,
                    if kind == "rock" {
                        "rock-resolved"
                    } else {
                        "trunk-blocked"
                    },
                ),
            ],
        )?;
        let start = vec3(&initial, "center")?;
        let final_state = states.last().unwrap();
        let final_center = vec3(final_state, "center")?;
        let center_plane = Vec3::new(aim.x - start.x, 0., aim.z - start.z).dot(direction);
        let mut maximum_progress = 0.0_f32;
        let mut maximum_overlap = 0.0_f32;
        let mut overlap_frames = 0;
        let mut source_contact_frames = 0;
        let mut source_slide_frames = 0;
        let mut source_slide_lateral_travel = 0.0_f32;
        let mut maximum_lateral = 0.0_f32;
        let mut minimum_trunk_distance = f64::INFINITY;
        let shape = capsule(&initial)?;
        let lateral = Vec3::new(-direction.z, 0., direction.x);
        let mut previous_center = start;
        for (index, state) in states.iter().enumerate() {
            let center = vec3(state, "center")?;
            maximum_progress = maximum_progress.max((center - start).dot(direction));
            maximum_lateral = maximum_lateral.max((center - start).dot(lateral).abs());
            if let Some(collider) = &collider {
                let overlap = collider
                    .vertical_capsule_overlap(center, shape)
                    .map_err(error)?;
                if let Some(overlap) = overlap {
                    overlap_frames += 1;
                    maximum_overlap = maximum_overlap.max(overlap.translation.length());
                }
                // Query only the chosen source shape in the requested travel
                // direction. Ground contacts cannot satisfy this observation.
                let hit = collider
                    .vertical_capsule_cast(center, shape, direction * 0.35)
                    .map_err(error)?;
                let source_contact = hit.is_some_and(|hit| {
                    hit.distance <= 0.08
                        && hit.normal.y.abs() < 0.7072
                        && hit.normal.dot(direction) < -0.05
                });
                let slid = state["event_bits"].as_u64().unwrap_or(0) & 16 != 0;
                let lateral_step = (center - previous_center).dot(lateral);
                if source_contact {
                    source_contact_frames += 1;
                    if slid {
                        source_slide_frames += 1;
                        source_slide_lateral_travel += lateral_step.abs();
                    }
                }
                self.frames[motion_trace_start + index]["obstacle_source_probe"] = json!({
                    "source_object_id": target["object_id"],
                    "query": "replay of recorded capsule pose against unchanged selected source; canonical cast along requested input, 0.35 m maximum",
                    "source_cast": hit.map(|hit| json!({"distance_m": hit.distance, "normal": hit.normal.to_array(), "center": hit.center.to_array()})),
                    "near_blocking_source_surface": source_contact,
                    "slid_event": slid,
                    "lateral_step_m": lateral_step,
                    "lateral_from_spawn_m": (center - start).dot(lateral),
                    "surface_overlap": overlap.is_some(),
                    "overlap_depth_m": overlap.map_or(0., |overlap| overlap.translation.length()),
                });
            } else {
                minimum_trunk_distance =
                    minimum_trunk_distance.min(trunk_distance(&target, state)?);
            }
            previous_center = center;
        }
        let tail_start = vec3(&states[states.len() - 30], "center")?;
        let tail_travel =
            Vec2::new(final_center.x - tail_start.x, final_center.z - tail_start.z).length();
        let contacts: u64 = states
            .iter()
            .map(|state| state["contacts"].as_u64().unwrap_or(0))
            .sum();
        let final_progress = (final_center - start).dot(direction);
        let blocked = contacts > 0
            && final_progress > 0.2
            && maximum_progress < center_plane - 0.05
            && maximum_progress < 8.
            && tail_travel < 0.25
            && mode(final_state) == "Grounded"
            && states
                .iter()
                .all(|state| mode(state) != "Stuck" && state["last_error"].is_null());
        let verification = if let Some(collider) = &collider {
            let hit = collider
                .vertical_capsule_cast(final_center, shape, direction * 0.25)
                .map_err(error)?;
            let near = hit.is_some_and(|hit| hit.distance < 0.15 && hit.normal.y.abs() < 0.7072);
            let trunk_exit_plane = section.map(|(low, high)| {
                center_plane
                    + (high.x - low.x) * direction.x.abs() * 0.5
                    + (high.z - low.z) * direction.z.abs() * 0.5
                    + shape.radius
            });
            // A narrow trunk's near-contact arc is much shorter than a rock's.
            // Require actual selected-source SLID/contact and meaningful
            // capsule-scale sideways travel, followed by passing the complete
            // observed bark section. Merely remaining nonpenetrating is not
            // evidence that this source caused the movement to resolve.
            let lateral_threshold = if section.is_some() {
                shape.radius * 0.5
            } else {
                0.3
            };
            let passed_trunk = trunk_exit_plane.is_none_or(|exit| final_progress > exit);
            let slid_around = source_slide_frames > 0
                && source_slide_lateral_travel > lateral_threshold
                && maximum_lateral > lateral_threshold
                && passed_trunk;
            let safe = overlap_frames == 0
                && mode(final_state) == "Grounded"
                && states
                    .iter()
                    .all(|state| mode(state) != "Stuck" && state["last_error"].is_null());
            let stopped_at_source = blocked && near;
            let details = json!({
                "resolution": if slid_around { "source-confirmed sliding around original obstacle" } else if stopped_at_source { "stopped at selected source surface" } else { "unverified" },
                "source_contact_frames": source_contact_frames,
                "source_slide_frames": source_slide_frames,
                "lateral_travel_during_source_sliding_m": source_slide_lateral_travel,
                "maximum_lateral_offset_m": maximum_lateral,
                "source_slide_lateral_threshold_m":lateral_threshold,
                "trunk_section_exit_plane_including_capsule_radius_m":trunk_exit_plane,
                "passed_complete_trunk_section":passed_trunk,
                "source_overlap_frames": overlap_frames,
                "maximum_surface_overlap_m": maximum_overlap,
                "unconstrained_intended_travel_m": initial["locomotion"]["walk_speed"].as_f64().unwrap_or(0.) * 3.,
                "maximum_progress_m": maximum_progress,
                "final_progress_m": final_progress,
                "target_center_plane_m": center_plane,
                "last_30_frames_horizontal_travel_m": tail_travel,
                "final_source_cast": hit.map(|hit| json!({"distance_m": hit.distance, "normal": hit.normal.to_array(), "center": hit.center.to_array()})),
                "source_triangles": collider.triangle_count(),
                "acceptance": "stopping or source-confirmed sliding is valid; a character that safely slides around a curved rock or trunk need not remain in final contact or behind its centre plane",
            });
            self.check(&format!("{label}-source-resolves-walking"), safe && source_contact_frames > 0 && (stopped_at_source || slid_around), details.clone(), "actual input movement stops at the selected source or records selected-source contact with SLID and sideways travel: rocks retain >0.3m; source trunks require >half the physical capsule radius plus passing their complete 0.5..1.5m bark section including capsule clearance. Every recorded capsule remains nonpenetrating, without Stuck/provider error");
            self.check(&format!("{label}-exact-source-surface-clearance"), overlap_frames == 0 && source_contact_frames > 0, details.clone(), "selected-source casts observe actual blocking contact during the path and every recorded capsule remains clear of the true source triangle surface");
            details
        } else {
            self.check(&format!("{label}-source-blocks-walking"), blocked, json!({"contacts": contacts, "unconstrained_intended_travel_m": initial["locomotion"]["walk_speed"].as_f64().unwrap_or(0.)*3., "maximum_progress_m": maximum_progress, "final_progress_m": final_progress, "target_center_plane_m": center_plane, "last_30_frames_horizontal_travel_m": tail_travel}), "actual input-driven advance approaches the chosen source, is blocked before its centre, and settles without Stuck/provider errors");
            let final_distance = trunk_distance(&target, final_state)?;
            let details = json!({"physical_capsule_radius_m": shape.radius, "minimum_axis_segment_to_obb_m": minimum_trunk_distance, "final_axis_segment_to_obb_m": final_distance});
            self.check("trunk-independent-obb-clearance", minimum_trunk_distance >= f64::from(shape.radius) - 0.02 && final_distance <= f64::from(shape.radius) + 0.12, details.clone(), "independent segment-to-OBB distance preserves capsule radius and ends within contact clearance of the explicit trunk proxy");
            details
        };
        self.scenarios.push(json!({"name": format!("{label}-obstacle"), "required_family":family, "source": target, "available_current_targets": available, "search_attempts": attempts, "initial": compact_state(&initial, true), "final": compact_state(final_state, true), "verification": verification, "oracle_scope": if collider.is_some() { "same canonical CharacterCollisionQuery applied to selected original rock/bark triangles verifies adapter registration and placement; not an independent proof of the core collision algorithm. Foliage is nonblocking." } else { "independent analytic vertical-capsule axis segment to transformed legacy trunk-box distance; leaves and branches are not colliders" }}));
        Ok(())
    }

    fn long_frame(&mut self) -> myth::Result<()> {
        let initial = self.reset(
            "long-frame-spawn",
            Vec3::new(BRIDGE_X, 18., 216.),
            Vec3::new(BRIDGE_X + 1., 18., 216.),
        )?;
        let frozen_keys = [
            "center",
            "eye",
            "forward",
            "velocity",
            "mode",
            "placement_feet",
            "camera_world",
        ];
        let frozen = subset(&initial, &frozen_keys);
        let accepted_before = initial["accepted_frames"].as_u64().unwrap_or(0);
        self.engine.input.release_all_inputs();
        self.engine.input.inject_key(Key::W, ButtonState::Pressed);
        self.select_running_input(true);
        let mut attempts = Vec::new();
        let mut pending_frames = 0;
        let mut pending_unchanged = true;
        let mut resolved = None;
        for attempt in 0..120 {
            // One legal 100 ms display frame requests six ordinary fixed
            // steps. Pending retries retain that same command and frame delta;
            // stop immediately after the first accepted transaction.
            let state = self.step_dt("long-frame-sprint", Some("long-frame"), 0.1)?;
            self.engine
                .input
                .inject_key(Key::ShiftLeft, ButtonState::Released);
            let pending = state["pending"] == true;
            let unchanged = subset(&state, &frozen_keys) == frozen
                && state["accepted_frames"].as_u64() == Some(accepted_before);
            if pending {
                pending_frames += 1;
                pending_unchanged &= unchanged;
            }
            attempts.push(json!({"attempt": attempt, "display_dt": 0.1, "pending": pending, "pending_state_unchanged": pending.then_some(unchanged), "state": compact_state(&state, true)}));
            if !state["last_error"].is_null() {
                break;
            }
            if !pending {
                resolved = Some(state);
                break;
            }
        }
        self.engine.input.release_all_inputs();
        self.check(
            "long-frame-pending-freezes-transaction",
            pending_unchanged,
            json!({"pending_frames": pending_frames, "strict_state_match": pending_unchanged, "before": frozen}),
            "each real Pending retry preserves center/eye/forward/velocity/mode/placement/camera and does not accept a display frame",
        );
        let mut forward_progress = 0.0;
        let mut no_dropped_time = false;
        let mut one_accepted_frame = false;
        let mut query_max = None;
        let mut query_count = None;
        let mut grounded = false;
        let mut no_error = false;
        if let Some(state) = &resolved {
            let before = vector(&initial, "center")?;
            let after = vector(state, "center")?;
            forward_progress = after[0] - before[0];
            no_dropped_time = state["event_bits"]
                .as_u64()
                .is_some_and(|bits| bits & 64 == 0);
            one_accepted_frame = state["accepted_frames"].as_u64() == Some(accepted_before + 1);
            query_max = state["collision"]["max_query_triangles"].as_u64();
            query_count = state["collision"]["query_count"].as_u64();
            grounded = mode(state) == "Grounded";
            no_error = state["last_error"].is_null() && state["collision"]["last_error"].is_null();
        }
        self.check(
            "long-frame-100ms-sprint-resolves",
            resolved.is_some() && grounded && no_error && forward_progress > 0.
                && no_dropped_time && one_accepted_frame,
            json!({"display_dt": 0.1, "expected_fixed_substeps_from_timing": 6, "measured_fixed_substeps": Value::Null, "fixed_dt": DT, "ready_observed": resolved.is_some(), "forward_progress_m": forward_progress, "final_velocity": resolved.as_ref().map(|state| &state["velocity"]), "grounded": grounded, "no_provider_error": no_error, "no_dropped_time": no_dropped_time, "exactly_one_accepted_display_frame": one_accepted_frame}),
            "the first Ready 100 ms sprint transaction advances while Grounded, without Stuck/provider errors or DROPPED_TIME; it is not replaced by a smaller display delta",
        );
        self.check(
            "long-frame-query-triangle-budget",
            query_max.is_some_and(|count| count < 8192)
                && query_count.is_some_and(|count| count > 0),
            json!({"max_query_triangles": query_max, "query_count": query_count, "budget": 8192}),
            "the accepted long frame performs actual capsule queries, each below the unchanged 8192-triangle budget",
        );
        self.scenarios.push(json!({
            "name": "long-frame-sprint",
            "initial": compact_state(&initial, true),
            "display_dt": 0.1,
            "default_display_dt": DT,
            "expected_fixed_substeps_from_timing": 6,
            "measured_fixed_substeps": Value::Null,
            "fixed_substep_evidence": "six is the timing expectation for a 100 ms display delta and the configured 1/60 s physics step, not a measured counter; accepted transaction count, physical displacement/velocity and no DROPPED_TIME are recorded; collision query_count is not a substep count",
            "maximum_pending_retries": 120,
            "pending_frames": pending_frames,
            "attempts": attempts,
            "resolved": resolved.as_ref().map(|state| compact_state(state, true)),
            "scope": "actual normal input/provider transaction with a legal 100 ms display delta; no reduced delta, disabled collision, substep reduction or extra accepted-motion retry",
        }));
        Ok(())
    }

    fn high_refresh_walk(&mut self) -> myth::Result<()> {
        const DISPLAY_DT: f32 = 1. / 120.;
        const WARMUP_FRAMES: usize = 30;
        const OBSERVED_FRAMES: usize = 120;
        let initial = self.reset(
            "120hz-walk-spawn",
            Vec3::new(BRIDGE_X, 18., 216.),
            Vec3::new(BRIDGE_X + 1., 18., 216.),
        )?;
        self.engine.input.release_all_inputs();
        self.engine.input.inject_key(Key::W, ButtonState::Pressed);
        // Let grounded acceleration settle before measuring the one-second
        // walking interval. Display updates still use the unmodified 60 Hz
        // physics accumulator, including updates with no completed substep.
        let mut previous = initial.clone();
        for _ in 0..WARMUP_FRAMES {
            previous = self.step_dt("120hz-walk-accelerate", None, DISPLAY_DT)?;
        }
        let measured_initial = previous.clone();
        let mut states = Vec::with_capacity(OBSERVED_FRAMES);
        let mut no_substep_frames = 0;
        let mut no_substep_animation_advances = 0;
        let mut moving_frames = 0;
        for frame in 0..OBSERVED_FRAMES {
            let image = match frame {
                0 => Some("120hz-walk-pair-0"),
                1 => Some("120hz-walk-pair-1"),
                119 => Some("120hz-walk-end"),
                _ => None,
            };
            let state = self.step_dt("120hz-walk-observe", image, DISPLAY_DT)?;
            let velocity = vector(&state, "velocity")?;
            let horizontal_speed = velocity[0].hypot(velocity[2]);
            let displacement = vector(&state, "displacement")?;
            let zero_motion = displacement.iter().all(|component| component.abs() < 1e-7);
            let animation_advanced = state["animation_time"].is_number()
                && state["animation_time"] != previous["animation_time"]
                && state["bone_pose_hash"].is_string()
                && state["bone_pose_hash"] != previous["bone_pose_hash"];
            if state["pending"] == false && horizontal_speed > 0.2 {
                if zero_motion {
                    no_substep_frames += 1;
                    if animation_advanced {
                        no_substep_animation_advances += 1;
                    }
                } else {
                    moving_frames += 1;
                }
            }
            if let Some(record) = self.frames.last_mut() {
                record["high_refresh_observation"] = json!({
                    "horizontal_velocity_m_per_s": horizontal_speed,
                    "zero_physics_displacement": zero_motion,
                    "animation_time_and_bones_advanced": animation_advanced,
                });
            }
            previous = state.clone();
            states.push(state);
        }
        self.engine.input.release_all_inputs();
        let final_state = states.last().unwrap();
        let hashes: BTreeSet<_> = states
            .iter()
            .filter_map(|state| state["bone_pose_hash"].as_str())
            .collect();
        let clip_failures: Vec<_> = states.iter().enumerate().filter(|(_, state)| {
            state["animation"] != "Walking_A" || state["animation_active"] != true
        }).map(|(frame, state)| json!({"observed_frame": frame, "animation": state["animation"], "active": state["animation_active"], "velocity": state["velocity"], "displacement": state["displacement"]})).collect();
        self.check(
            "120hz-walk-continuous-clip",
            clip_failures.is_empty() && hashes.len() > 1,
            json!({"display_dt": DISPLAY_DT, "observed_frames": OBSERVED_FRAMES, "wrong_clip_or_inactive_frames": clip_failures.len(), "failure_samples": clip_failures.iter().take(8).collect::<Vec<_>>(), "distinct_evaluated_bone_poses": hashes.len()}),
            "every observed ordinary-W display frame keeps Walking_A active, without Idle/Running switches, and actual joint transforms change",
        );
        self.check(
            "120hz-zero-substep-animation-continues",
            no_substep_frames > 0 && no_substep_animation_advances > 0 && moving_frames > 0,
            json!({"accepted_zero_displacement_frames_with_nonzero_velocity": no_substep_frames, "those_frames_with_animation_time_and_bone_changes": no_substep_animation_advances, "accepted_moving_frames": moving_frames}),
            "the 120 Hz sequence contains both moving fixed-step frames and accepted zero-displacement frames with nonzero committed velocity; animation time and skeleton keep advancing on zero-displacement frames",
        );
        let start = vector(&measured_initial, "center")?;
        let end = vector(final_state, "center")?;
        let elapsed = f64::from(DISPLAY_DT) * OBSERVED_FRAMES as f64;
        let progress = end[0] - start[0];
        let speed = progress / elapsed;
        let expected_walk_speed = measured_initial["locomotion"]["walk_speed"]
            .as_f64()
            .ok_or_else(|| error("player state has no authoritative walk speed"))?;
        let safe = states.iter().all(|state| {
            mode(state) == "Grounded"
                && state["pending"] == false
                && state["last_error"].is_null()
                && state["collision"]["last_error"].is_null()
        });
        self.check(
            "120hz-walk-grounded-progress",
            safe && (expected_walk_speed * 0.933_333..=expected_walk_speed * 1.05).contains(&speed) && (end[2] - start[2]).abs() < 0.1,
            json!({"elapsed_display_seconds": elapsed, "forward_progress_m": progress, "effective_speed_m_per_s": speed, "authoritative_walk_speed_m_per_s": expected_walk_speed, "lateral_drift_m": end[2] - start[2], "all_grounded_ready_without_errors": safe}),
            "one observed second of ordinary W advances near the authoritative ordinary walking speed on the bridge, remaining Grounded/Ready and free of collision errors",
        );
        self.scenarios.push(json!({
            "name": "120hz-ordinary-walk",
            "display_dt": DISPLAY_DT,
            "fixed_dt": DT,
            "warmup_frames": WARMUP_FRAMES,
            "observed_frames": OBSERVED_FRAMES,
            "input": "W only; no sprint modifier",
            "initial": compact_state(&initial, true),
            "measured_initial": compact_state(&measured_initial, true),
            "final": compact_state(final_state, true),
            "scope": "display cadence differs from fixed physics cadence; zero-displacement accepted frames must preserve the locomotion clip and keep evaluating its skeleton",
        }));
        Ok(())
    }

    fn bridge_seams(&mut self) -> myth::Result<()> {
        self.reset(
            "seams-warmup",
            Vec3::new(BRIDGE_X, 22., 216.),
            Vec3::new(BRIDGE_X + 1., 22., 216.),
        )?;
        for (label, x) in [
            ("west-outside", BRIDGE_X - 19.5),
            ("west-seam", BRIDGE_X - 19.),
            ("west-inside", BRIDGE_X - 18.5),
            ("east-inside", BRIDGE_X + 18.5),
            ("east-seam", BRIDGE_X + 19.),
            ("east-outside", BRIDGE_X + 19.5),
        ] {
            self.engine.input.release_all_inputs();
            self.demo.player.as_mut().unwrap().reset(
                &self.engine,
                Vec3::new(x, 22., 216.),
                Vec3::new(x + 1., 22., 216.),
            )?;
            let mut states = vec![];
            for frame in 0..240 {
                let image = if frame >= 236 {
                    Some(format!("{label}-{}", frame - 236))
                } else {
                    None
                };
                let state = self.step(label, image.as_deref())?;
                if frame >= 120 {
                    states.push(state);
                }
            }
            let changes = states
                .windows(2)
                .filter(|pair| {
                    pair[0]["mode"] != pair[1]["mode"] || pair[0]["pending"] != pair[1]["pending"]
                })
                .count();
            let min = states
                .iter()
                .filter_map(|s| s["feet"][1].as_f64())
                .fold(f64::INFINITY, f64::min);
            let max = states
                .iter()
                .filter_map(|s| s["feet"][1].as_f64())
                .fold(f64::NEG_INFINITY, f64::max);
            self.check(&format!("{label}-idle-stable"),changes==0&&max-min<0.002&&states.iter().all(|s|mode(s)=="Grounded"&&s["pending"]==false&&s["last_error"].is_null()),json!({"mode_or_pending_changes":changes,"feet_height_range_m":[min,max],"pending_frames":states.iter().filter(|s|s["pending"]==true).count(),"airborne_frames":states.iter().filter(|s|mode(s)=="Airborne").count()}),"stationary capsule at bridge entrance remains Grounded, ready, and vertically stable after warmup");
        }
        Ok(())
    }

    fn bridge_seams_variable_dt(&mut self) -> myth::Result<()> {
        for (label, x) in [
            ("west-seam-variable-dt", BRIDGE_X - 19.),
            ("east-seam-variable-dt", BRIDGE_X + 19.),
        ] {
            let initial =
                self.reset(label, Vec3::new(x, 22., 216.), Vec3::new(x + 1., 22., 216.))?;
            self.engine.input.release_all_inputs();
            let mut states = Vec::new();
            for frame in 0..120 {
                let dt = if frame % 2 == 0 { 0.1 } else { 1. / 120. };
                let image = [0, 1, 2, 118, 119]
                    .contains(&frame)
                    .then(|| format!("{label}-{frame:03}"));
                states.push(self.step_dt(label, image.as_deref(), dt)?);
            }
            let observed = &states[20..];
            let pending = observed
                .iter()
                .filter(|state| state["pending"] == true)
                .count();
            let mode_changes = observed
                .windows(2)
                .filter(|pair| {
                    pair[0]["mode"] != pair[1]["mode"] || pair[0]["pending"] != pair[1]["pending"]
                })
                .count();
            let loaded = |state: &Value| {
                state["collision"]["terrain"]["loaded_pages"]
                    .as_u64()
                    .unwrap_or(0)
            };
            let cancelled = |state: &Value| {
                state["collision"]["terrain"]["cancelled_requests"]
                    .as_u64()
                    .unwrap_or(0)
            };
            let loaded_delta =
                loaded(observed.last().unwrap()).saturating_sub(loaded(&observed[0]));
            let cancelled_delta =
                cancelled(observed.last().unwrap()).saturating_sub(cancelled(&observed[0]));
            let minimum = observed
                .iter()
                .filter_map(|state| state["feet"][1].as_f64())
                .fold(f64::INFINITY, f64::min);
            let maximum = observed
                .iter()
                .filter_map(|state| state["feet"][1].as_f64())
                .fold(f64::NEG_INFINITY, f64::max);
            let safe = observed.iter().all(|state| {
                mode(state) == "Grounded"
                    && state["pending"] == false
                    && state["last_error"].is_null()
                    && state["collision"]["last_error"].is_null()
            });
            self.check(
                &format!("{label}-residency-stable"),
                safe && pending == 0 && mode_changes == 0 && maximum - minimum < 0.002
                    && loaded_delta == 0 && cancelled_delta == 0,
                json!({
                    "display_deltas_seconds": [0.1, 1. / 120.], "frames": 120,
                    "initial": compact_state(&initial, true), "warmup_frames": 20,
                    "observed_frames": observed.len(), "pending_frames": pending,
                    "mode_or_pending_changes": mode_changes, "feet_height_range_m": [minimum, maximum],
                    "additional_loaded_pages_after_warmup": loaded_delta,
                    "additional_cancelled_requests_after_warmup": cancelled_delta,
                    "collision_before": observed[0]["collision"]["terrain"],
                    "collision_after": observed.last().unwrap()["collision"]["terrain"],
                }),
                "stationary bridge-entrance capsule remains Grounded/Ready after 20 warmup frames while alternating legal 100ms and 120Hz display deltas; no repeated HF loads/cancellations or vertical jitter",
            );
            self.scenarios.push(json!({
                "name": label, "initial": compact_state(&initial, true),
                "final": compact_state(states.last().unwrap(), true),
                "display_deltas_seconds": [0.1, 1. / 120.], "frames": 120,
                "scope": "variable query-envelope size while completely stationary; input is released",
            }));
        }
        Ok(())
    }

    fn landing_preview_turn(&mut self) -> myth::Result<()> {
        let name = "landing-preview-turn";
        let initial = self.reset(
            "landing-turn-spawn",
            Vec3::new(BRIDGE_X, 18., 216.),
            Vec3::new(BRIDGE_X + 1., 18., 216.),
        )?;
        self.engine.input.inject_key(Key::W, ButtonState::Pressed);
        for _ in 0..30 {
            self.step("landing-turn-approach", None)?;
        }
        self.engine
            .input
            .inject_key(Key::Space, ButtonState::Pressed);
        let recovery_frames = native_landing_duration(&initial)
            .map(|duration| (duration / f64::from(DT)).ceil() as usize)
            .unwrap_or(60);
        let forward = vector(&initial, "forward")?;
        let right = [-forward[2], 0., forward[0]];
        let mut states = Vec::new();
        let mut turn_frame = None;
        let mut landing_frame = None;
        for frame in 0..240 {
            if frame == 1 {
                self.engine
                    .input
                    .inject_key(Key::Space, ButtonState::Released);
            }
            self.demo.update(&mut self.engine, DT);
            self.engine.update(DT);
            let physical = self.state();
            let ready_to_turn = turn_frame.is_none()
                && physical["pending"] == false
                && mode(&physical) == "Airborne"
                && physical["landed"] == false
                && physical["animation_blend"]["landing_preview_active"] == true
                && animation_action(&physical, "Jump_Land").is_some_and(|action| {
                    action["enabled"] == true
                        && action["paused"] == true
                        && action["time"]
                            .as_f64()
                            .is_some_and(|time| time.abs() < 0.0001)
                        && action["weight"]
                            .as_f64()
                            .is_some_and(|weight| weight > 0.02)
                });
            if physical["landed"] == true && landing_frame.is_none() {
                landing_frame = Some(frame);
            }
            let after_landing = landing_frame.map(|landing| frame - landing);
            let image = if ready_to_turn {
                Some("landing-turn-before-input")
            } else if turn_frame.is_some_and(|turn| frame == turn + 1) {
                Some("landing-turn-first-response")
            } else if after_landing == Some(0) {
                Some("landing-turn-contact")
            } else if after_landing == Some(6) {
                Some("landing-turn-contact-plus100ms")
            } else if after_landing == Some(24) {
                Some("landing-turn-lateral-motion")
            } else if after_landing == Some(recovery_frames + 45) {
                Some("landing-turn-recovered")
            } else {
                None
            };
            let state = self.finish_frame(name, image, DT)?;
            states.push(state);
            if ready_to_turn {
                // The input edge follows an actually evaluated, contributing
                // paused landing pose. No clock, collision cache or controller
                // is changed to force the forecast to cancel on a flat deck.
                turn_frame = Some(frame);
                self.engine.input.inject_key(Key::W, ButtonState::Released);
                self.engine.input.inject_key(Key::D, ButtonState::Pressed);
            }
            if after_landing == Some(24) {
                self.engine.input.release_all_inputs();
            }
            if after_landing.is_some_and(|offset| offset >= recovery_frames + 45) {
                break;
            }
        }
        self.engine.input.release_all_inputs();
        let jump_count = states
            .iter()
            .filter(|state| state["jumped"] == true)
            .count();
        let landing_count = states
            .iter()
            .filter(|state| state["landed"] == true)
            .count();
        let turn_before_contact = turn_frame
            .zip(landing_frame)
            .is_some_and(|(turn, landing)| {
                turn < landing
                    && states[turn..landing]
                        .iter()
                        .all(|state| mode(state) == "Airborne" && state["landed"] == false)
            });
        let physical_contact = landing_frame.is_some_and(|landing| {
            let state = &states[landing];
            mode(state) == "Grounded"
                && vector(state, "feet").is_ok_and(|feet| (feet[1] - BRIDGE_Y - SKIN).abs() < 0.035)
                && vector(state, "velocity").is_ok_and(|velocity| velocity[1].abs() < 0.01)
        });
        self.check(
            "landing-turn-real-preview-precedes-physical-contact",
            turn_before_contact && jump_count == 1 && landing_count == 1 && physical_contact,
            json!({"turn_frame":turn_frame,"physical_contact_frame":landing_frame,
                "jump_count":jump_count,"landing_count":landing_count,
                "input_edge":"Release W and press D after the recorded turn frame; no synthetic cancellation",
                "turn_state":turn_frame.map(|frame|compact_state(&states[frame],true)),
                "contact_state":landing_frame.map(|frame|compact_state(&states[frame],true))}),
            "a real contributing paused first landing pose is observed before W-to-D input; the player remains airborne until one actual contact on the known bridge deck, and missing preview activation is a failure",
        );
        let mut lateral_displacement = 0.;
        let mut airborne_lateral_speed = 0_f64;
        if let Some((turn, landing)) = turn_frame
            .zip(landing_frame)
            .filter(|(turn, landing)| turn < landing)
        {
            let start = vector(&states[turn], "feet")?;
            let end = vector(&states[(landing + 24).min(states.len() - 1)], "feet")?;
            lateral_displacement = (0..3)
                .map(|axis| (end[axis] - start[axis]) * right[axis])
                .sum();
            for state in &states[turn + 1..landing] {
                if state["pending"] == false {
                    let velocity = vector(state, "velocity")?;
                    let lateral = (0..3).map(|axis| velocity[axis] * right[axis]).sum::<f64>();
                    airborne_lateral_speed = airborne_lateral_speed.max(lateral);
                }
            }
        }
        self.check(
            "landing-turn-input-changes-actual-motion",
            turn_before_contact && airborne_lateral_speed > 0.01 && lateral_displacement > 0.12
                && states.iter().all(|state|mode(state)!="Stuck" && state["last_error"].is_null()),
            json!({"airborne_lateral_speed_mps":airborne_lateral_speed,
                "lateral_travel_through_contact_plus400ms_m":lateral_displacement,
                "reference_right":right}),
            "D changes the real airborne velocity toward the initial right direction and produces over 12cm lateral travel through 400ms after contact; air steering is gradual, not an instantaneous 90-degree velocity snap",
        );
        self.check_jump(name, &initial, &states)?;
        self.check_native_air_timing(name, &initial, &states, f64::from(DT), true)?;
        self.scenarios.push(json!({"name":name,"first_frame":self.frames.len()-states.len(),
            "display_hz":60,"captured_frames":states.len(),"turn_frame":turn_frame,
            "landing_frame":landing_frame,"final":states.last().map(|state|compact_state(state,true)),
            "scope":"One initial reset, ordinary W approach and one Space pulse; W changes to D only after real landing anticipation contributes. No teleport, cache clear, clip assignment or forced cancellation during the jump. Every display frame records actual state; event screenshots show the input edge, contact, lateral travel and full native recovery. A same-floor turn may legitimately retain its contact prediction."}));
        Ok(())
    }

    fn high_drop(
        &mut self,
        label: &str,
        eye_height: f32,
        require_terminal: bool,
    ) -> myth::Result<()> {
        self.reset(
            "drop-warmup",
            Vec3::new(BRIDGE_X, 18., 216.),
            Vec3::new(BRIDGE_X + 1., 18., 216.),
        )?;
        self.engine.input.release_all_inputs();
        self.demo.player.as_mut().unwrap().drop_from(
            &self.engine,
            Vec3::new(BRIDGE_X, eye_height, 216.),
            Vec3::new(BRIDGE_X + 1., eye_height, 216.),
        )?;
        let initial = self.state();
        let initial_eye = vector(&initial, "eye")?;
        let initial_center = vector(&initial, "center")?;
        let mut states = Vec::new();
        let mut landing_capture = false;
        let mut previous_landed = false;
        let capture_frames = 240
            + native_landing_duration(&initial)
                .map(|duration| (duration / f64::from(DT)).ceil() as usize)
                .unwrap_or(0);
        for frame in 0..capture_frames {
            let image = if previous_landed && !landing_capture {
                landing_capture = true;
                Some(format!("{label}-landing"))
            } else if frame == 45 {
                Some(format!("{label}-airborne"))
            } else if frame == capture_frames - 1 {
                Some(format!("{label}-settled"))
            } else {
                None
            };
            let state = self.step(label, image.as_deref())?;
            previous_landed = state["landed"] == true;
            states.push(state);
        }
        let final_state = states.last().unwrap();
        let final_feet = vector(final_state, "feet")?;
        let mut accepted_steps = 0usize;
        let mut airborne_frames = 0usize;
        let mut maximum_ballistic_error = 0_f64;
        let mut maximum_acceleration_error = 0_f64;
        let mut acceleration_samples = 0usize;
        let mut maximum_fall_speed = 0_f64;
        let mut terminal_frames = 0usize;
        let mut maximum_single_drop = 0_f64;
        let mut minimum_feet = f64::INFINITY;
        let mut monotone = true;
        let mut previous_center = initial_center;
        let mut previous_air_velocity: Option<f64> = None;
        let mut landing_seen = false;
        for state in &states {
            let center = vector(state, "center")?;
            let feet = vector(state, "feet")?;
            minimum_feet = minimum_feet.min(feet[1]);
            maximum_single_drop = maximum_single_drop.max(previous_center[1] - center[1]);
            monotone &= center[1] <= previous_center[1] + 0.002;
            previous_center = center;
            if state["pending"] == true {
                continue;
            }
            accepted_steps += 1;
            let velocity = vector(state, "velocity")?[1];
            maximum_fall_speed = maximum_fall_speed.max(-velocity);
            if mode(state) == "Airborne" {
                airborne_frames += 1;
                if velocity <= -29.999 {
                    terminal_frames += 1;
                }
                if velocity > -29.9 && !landing_seen {
                    let time = accepted_steps as f64 * f64::from(DT);
                    let expected_y = initial_eye[1] - 0.5 * 18. * time * (time + f64::from(DT));
                    maximum_ballistic_error =
                        maximum_ballistic_error.max((vector(state, "eye")?[1] - expected_y).abs());
                    if let Some(previous) = previous_air_velocity {
                        let acceleration = (velocity - previous) / f64::from(DT);
                        maximum_acceleration_error =
                            maximum_acceleration_error.max((acceleration + 18.).abs());
                        acceleration_samples += 1;
                    }
                }
                previous_air_velocity = Some(velocity);
            }
            landing_seen |= state["landed"] == true;
        }
        let landing = states.iter().position(|state| state["landed"] == true);
        let no_error = states.iter().all(|state| {
            mode(state) != "Stuck"
                && state["last_error"].is_null()
                && state["collision"]["last_error"].is_null()
        });
        self.check(
            &format!("{label}-continuous-physical-fall"),
            airborne_frames > 20 && landing.is_some() && no_error && monotone
                && maximum_single_drop <= 30. * f64::from(DT) + 0.03
                && minimum_feet >= BRIDGE_Y - 0.02 && mode(final_state) == "Grounded"
                && (final_feet[1] - BRIDGE_Y - SKIN).abs() < 0.05,
            json!({
                "initial_eye": initial_eye, "airborne_frames": airborne_frames,
                "landing_frame": landing, "maximum_single_frame_drop_m": maximum_single_drop,
                "minimum_feet_y": minimum_feet, "final_feet": final_feet,
                "monotone_descent": monotone, "last_impact_speed": final_state["last_impact_speed"],
                "no_collision_errors_or_stuck": no_error,
            }),
            "real Airborne -> LANDED -> Grounded fall, with bounded consecutive displacements, no teleport through the deck and final support at 13.4m + skin",
        );
        self.check(
            &format!("{label}-gravity-and-terminal-speed"),
            acceleration_samples > 20 && maximum_acceleration_error < 0.03
                && maximum_ballistic_error < 0.035 && maximum_fall_speed <= 30.001
                && maximum_fall_speed > 20. && (!require_terminal || terminal_frames > 5),
            json!({
                "gravity_m_per_s2": 18., "terminal_speed_m_per_s": 30.,
                "acceleration_samples": acceleration_samples,
                "maximum_measured_acceleration_error_m_per_s2": maximum_acceleration_error,
                "maximum_ballistic_eye_position_error_m": maximum_ballistic_error,
                "maximum_fall_speed_m_per_s": maximum_fall_speed,
                "terminal_speed_frames": terminal_frames, "terminal_clamp_required": require_terminal,
                "ballistic_oracle": "before terminal speed: y0 - g*t*(t+fixed_dt)/2, v0=0, accepted 60Hz integration steps; pending frames do not consume simulation time",
            }),
            "measured acceleration follows 18m/s² and the independent semi-implicit ballistic trajectory, speed never exceeds 30m/s; the 70m case sustains the actual terminal clamp",
        );
        if initial["air_animations"] == true {
            let wrong_air = states
                .iter()
                .filter(|state| {
                    mode(state) == "Airborne"
                        && state["pending"] == false
                        && state["animation"] != "Jump_Idle"
                })
                .count();
            self.check(&format!("{label}-fall-animation"), wrong_air == 0,
                json!({"committed_airborne_frames_without_Jump_Idle": wrong_air}),
                "falling without jump input uses the airborne clip on every committed airborne frame");
            for clip in ["Jump_Idle", "Jump_Land"] {
                let hashes: BTreeSet<_> = states
                    .iter()
                    .filter(|state| state["animation"] == clip && state["animation_active"] == true)
                    .filter_map(|state| state["bone_pose_hash"].as_str())
                    .collect();
                self.check(
                    &format!("{label}-{clip}-evaluates-skeleton"),
                    hashes.len() > 1,
                    json!({"clip": clip, "distinct_evaluated_bone_poses": hashes.len()}),
                    "fall and landing presentation evaluates changing imported joint transforms",
                );
            }
        }
        self.check_native_air_timing(label, &initial, &states, f64::from(DT), false)?;
        self.scenarios.push(json!({
            "name": label, "initial": compact_state(&initial, true), "final": compact_state(final_state, true),
            "display_frames": capture_frames, "initial_eye_height_m": eye_height,
            "scope": "diagnostic placement in clean air, followed by the normal streamed Player/WalkControls update path; no keys or ground-height teleport",
        }));
        Ok(())
    }

    fn camera_frame(
        &mut self,
        label: &str,
        anchor: Vec3,
        desired: Vec3,
        target: Vec3,
        cut: bool,
        image: Option<&str>,
    ) -> myth::Result<Value> {
        self.demo.last_update_dt = DT;
        self.demo.player.as_mut().unwrap().camera_probe(
            &mut self.engine,
            anchor,
            desired,
            target,
            DT,
            cut,
        )?;
        // This case isolates the camera. It neither injects movement nor
        // advances the player a second time. Normal animation/render updates
        // still run exactly once through Engine::update.
        self.engine.update(DT);
        self.finish_frame(label, image, DT)
    }

    fn camera_wait(
        &mut self,
        label: &str,
        anchor: Vec3,
        desired: Vec3,
        target: Vec3,
        cut: bool,
    ) -> myth::Result<(Value, Vec<Value>)> {
        let mut states = Vec::new();
        for _ in 0..240 {
            let state = self.camera_frame(label, anchor, desired, target, cut, None)?;
            let ready = state["follow_camera"]["validated"] == true
                && state["follow_camera"]["pending"] == false
                && state["follow_camera"]["last_error"].is_null();
            states.push(state.clone());
            if ready {
                return Ok((state, states));
            }
            if !state["follow_camera"]["last_error"].is_null() {
                return Err(error(format!(
                    "{label}: {}",
                    state["follow_camera"]["last_error"]
                )));
            }
        }
        Err(error(format!(
            "{label}: camera coverage did not become ready"
        )))
    }

    fn camera_obstruction(&mut self) -> myth::Result<()> {
        let initial = self.reset(
            "camera-under-bridge-spawn",
            Vec3::new(BRIDGE_X + 14., 9., 216.),
            Vec3::new(BRIDGE_X + 13., 9., 216.),
        )?;
        self.engine.input.release_all_inputs();
        let anchor = vec3(&initial, "eye")?;
        let desired_open = anchor + Vec3::new(-4.8, 2., 0.);
        let desired_blocked = anchor + Vec3::new(4.8, 2., 0.);
        let target = anchor - Vec3::X * 0.8 - Vec3::Y * 0.2;
        let frozen_keys = [
            "center",
            "eye",
            "forward",
            "velocity",
            "mode",
            "placement_feet",
            "accepted_frames",
        ];
        let physical_before = subset(&initial, &frozen_keys);
        let (open, mut all_states) =
            self.camera_wait("camera-open-boom", anchor, desired_open, target, true)?;
        self.camera_frame(
            "camera-open-boom",
            anchor,
            desired_open,
            target,
            false,
            Some("camera-open-boom"),
        )?;
        let (blocked, blocked_attempts) = self.camera_wait(
            "camera-boom-obstructed",
            anchor,
            desired_blocked,
            target,
            false,
        )?;
        all_states.extend(blocked_attempts);
        self.camera_frame(
            "camera-boom-obstructed",
            anchor,
            desired_blocked,
            target,
            false,
            Some("camera-arch-obstruction"),
        )?;
        let blocked_view = &blocked["follow_camera"];
        let blocked_distance = blocked_view["distance_m"].as_f64().unwrap_or(f64::INFINITY);
        let allowed = blocked_view["allowed_distance_m"]
            .as_f64()
            .unwrap_or(f64::NEG_INFINITY);
        let desired_distance = blocked_view["desired_distance_m"].as_f64().unwrap_or(0.);
        self.check(
            "camera-solid-arch-shortens-sphere-boom",
            open["follow_camera"]["blocked"] == false && blocked_view["blocked"] == true
                && blocked_view["anchor_blocked"] == false && blocked_distance < desired_distance - 0.1
                && (blocked_distance - allowed).abs() < 0.000_1
                && blocked_view["hit_normal"].is_array(),
            json!({"open": open["follow_camera"], "blocked": blocked_view}),
            "the actual bridge arch obstructs the full 0.20m sphere boom, immediately constraining the camera to contact distance minus its 0.04m margin",
        );

        let (first_free, recovery_attempts) =
            self.camera_wait("camera-turn-away", anchor, desired_open, target, false)?;
        all_states.extend(recovery_attempts);
        let first_free_distance = first_free["follow_camera"]["distance_m"]
            .as_f64()
            .unwrap_or(0.);
        let mut previous_distance = first_free_distance;
        let mut monotone_restoration = true;
        let mut recovery = Vec::new();
        for frame in 0..90 {
            let image = match frame {
                0 => Some("camera-restoring"),
                89 => Some("camera-restored"),
                _ => None,
            };
            let state = self.camera_frame(
                "camera-boom-restoration",
                anchor,
                desired_open,
                target,
                false,
                image,
            )?;
            let distance = state["follow_camera"]["distance_m"]
                .as_f64()
                .unwrap_or(f64::NEG_INFINITY);
            monotone_restoration &= distance + 0.000_01 >= previous_distance;
            previous_distance = distance;
            recovery.push(state.clone());
            all_states.push(state);
        }
        let restored = recovery.last().unwrap();
        let full_distance = f64::from(desired_open.distance(anchor));
        self.check(
            "camera-release-restores-smoothly",
            first_free["follow_camera"]["blocked"] == false
                && first_free_distance > blocked_distance + 0.001
                && first_free_distance < full_distance - 0.01 && monotone_restoration
                && (previous_distance - full_distance).abs() < 0.05,
            json!({"blocked_distance_m": blocked_distance, "first_free_distance_m": first_free_distance,
                "final_distance_m": previous_distance, "desired_distance_m": full_distance,
                "monotone_restoration": monotone_restoration, "restoration_display_frames": 90}),
            "turning to a genuinely clear boom restores distance over multiple frames, monotonically converging to the desired position without an immediate release snap",
        );

        let view_before = subset(&restored["follow_camera"], &["position", "target"]);
        let world_before = restored["camera_world"].clone();
        self.demo.player.as_mut().unwrap().clear_camera_collision();
        let (recovered, missing_attempts) = self.camera_wait(
            "camera-missing-page-hold",
            anchor,
            desired_open,
            target,
            false,
        )?;
        let pending: Vec<_> = missing_attempts
            .iter()
            .filter(|state| state["follow_camera"]["pending"] == true)
            .collect();
        let frozen = pending.iter().all(|state| {
            subset(&state["follow_camera"], &["position", "target"]) == view_before
                && state["camera_world"] == world_before
        });
        self.check(
            "camera-missing-coverage-holds-complete-view",
            !pending.is_empty() && frozen && recovered["follow_camera"]["validated"] == true,
            json!({"pending_frames": pending.len(), "strict_position_target_world_match": frozen,
                "view_before": view_before, "final": recovered["follow_camera"]}),
            "clearing only camera HF residency causes real Pending, freezes position, target and submitted world transform exactly, then recovers complete boom coverage",
        );
        all_states.extend(missing_attempts);
        let motion_unchanged = all_states
            .iter()
            .all(|state| subset(state, &frozen_keys) == physical_before);
        self.check("camera-does-not-mutate-player-motion", motion_unchanged,
            json!({"strict_physical_state_unchanged": motion_unchanged, "physical_before": physical_before, "probe_display_frames": all_states.len()}),
            "camera collision, restoration and independent page demand cannot change controller pose, velocity, mode, visible placement or accepted movement transactions");
        let endpoint = vec3(&recovered["follow_camera"], "position")?;
        let endpoint_clear = self.demo.player.as_mut().unwrap().camera_endpoint_clear(
            &self.engine,
            endpoint,
            0.2,
        )?;
        self.check("camera-submitted-sphere-is-clear", endpoint_clear == Some(true),
            json!({"position": endpoint.to_array(), "radius_m": 0.2, "complete_live_query_clear": endpoint_clear}),
            "one final query against current HF/P8/masonry/P6 confirms the actual submitted near-plane sphere is clear; this diagnostic runs after all boom transitions");
        self.scenarios.push(json!({
            "name": "camera-obstruction", "initial": compact_state(&initial, true),
            "obstructed": compact_state(&blocked, true), "final": compact_state(&recovered, true),
            "scope": "fixed actual player eye under the east arch; isolated camera probes use its existing independently streamed collision world and normal rendering, without injecting a second player motion update. The riverbed is a collision test surface, not swimming or water physics.",
        }));
        Ok(())
    }

    fn shift_toggle_input(&mut self) -> myth::Result<()> {
        let initial = self.reset(
            "shift-toggle-spawn",
            Vec3::new(258., 18., 216.),
            Vec3::new(278., 18., 216.),
        )?;
        self.engine.input.inject_key(Key::W, ButtonState::Pressed);
        // Simultaneous left/right Shift edges are one request, not two.
        self.engine
            .input
            .inject_key(Key::ShiftLeft, ButtonState::Pressed);
        self.engine
            .input
            .inject_key(Key::ShiftRight, ButtonState::Pressed);
        let first = self.step("shift-toggle-first-press", None)?;
        let mut held = Vec::new();
        for _ in 0..30 {
            // Model OS repeated Pressed events while the keys remain held.
            self.engine
                .input
                .inject_key(Key::ShiftLeft, ButtonState::Pressed);
            self.engine
                .input
                .inject_key(Key::ShiftRight, ButtonState::Pressed);
            held.push(self.step("shift-toggle-held-repeat", None)?);
        }
        self.engine
            .input
            .inject_key(Key::ShiftLeft, ButtonState::Released);
        self.engine
            .input
            .inject_key(Key::ShiftRight, ButtonState::Released);
        let mut released = Vec::new();
        for _ in 0..90 {
            released.push(self.step("shift-toggle-released-running", None)?);
        }
        self.engine
            .input
            .inject_key(Key::ShiftRight, ButtonState::Pressed);
        let second = self.step("shift-toggle-second-press", None)?;
        self.engine
            .input
            .inject_key(Key::ShiftRight, ButtonState::Released);
        let mut walking = Vec::new();
        for _ in 0..90 {
            walking.push(self.step("shift-toggle-released-walking", None)?);
        }
        self.engine.input.release_all_inputs();
        let run = released.last().unwrap();
        let walk = walking.last().unwrap();
        let run_velocity = vector(run, "velocity")?;
        let walk_velocity = vector(walk, "velocity")?;
        let expected = self.demo.options.movement_speed;
        self.check("shift-toggle-hold-and-repeat-change-only-once",
            initial["input_run_toggled"]==false && first["input_run_toggled"]==true
                && held.iter().all(|state|state["input_run_toggled"]==true),
            json!({"default_after_reset":initial["input_run_toggled"],"after_both_shift_press_edges":first["input_run_toggled"],
                "held_updates_with_repeated_pressed_events":held.len(),"every_held_update_kept_run":held.iter().all(|state|state["input_run_toggled"]==true)}),
            "the default mode is Walk; simultaneous left/right Shift edges select Run once, and thirty updates with held keys/repeated Pressed events never toggle it again");
        self.check("shift-toggle-release-keeps-real-running",
            released.iter().all(|state|state["input_run_toggled"]==true)
                && (run_velocity[0].hypot(run_velocity[2])-f64::from(expected.run_speed_mps)).abs()<0.025
                && run["animation"]=="Running_A" && run["bone_pose_hash"]!=released[0]["bone_pose_hash"],
            json!({"released_updates":released.len(),"held_shift_during_observation":false,
                "actual_run_velocity_mps":run_velocity[0].hypot(run_velocity[2]),"expected_run_speed_mps":expected.run_speed_mps,
                "actual_action":animation_action(run,"Running_A"),"final_selected_running":run["input_run_toggled"]}),
            "releasing both Shift keys preserves Run through ninety ordinary W updates; actual physical velocity reaches configured run speed and the imported run pose continues changing");
        self.check("shift-toggle-second-press-restores-real-walking",
            second["input_run_toggled"]==false && walking.iter().all(|state|state["input_run_toggled"]==false)
                && (walk_velocity[0].hypot(walk_velocity[2])-f64::from(expected.walk_speed_mps)).abs()<0.025
                && walk["animation"]=="Walking_A" && walk["bone_pose_hash"]!=walking[0]["bone_pose_hash"],
            json!({"after_second_right_shift_press":second["input_run_toggled"],"released_updates":walking.len(),
                "actual_walk_velocity_mps":walk_velocity[0].hypot(walk_velocity[2]),"expected_walk_speed_mps":expected.walk_speed_mps,
                "actual_action":animation_action(walk,"Walking_A"),"final_selected_running":walk["input_run_toggled"]}),
            "a second Shift press returns to Walk and releasing it keeps Walk; actual physical velocity and changing imported gait settle to the configured walking mode");
        self.engine.input.inject_focus(false);
        self.engine
            .input
            .inject_key(Key::ShiftLeft, ButtonState::Pressed);
        let unfocused = self.step("shift-toggle-unfocused-edge", None)?;
        self.engine.input.inject_focus(true);
        let regained = self.step("shift-toggle-regained-with-held-key", None)?;
        self.engine.input.inject_focus(false);
        self.engine.input.inject_focus(true);
        self.engine
            .input
            .inject_key(Key::ShiftRight, ButtonState::Pressed);
        let transient_loss = self.step("shift-toggle-loss-and-regain-same-frame", None)?;
        self.engine.input.release_all_inputs();
        self.check("shift-toggle-focus-boundaries-ignore-edges",
            [&unfocused,&regained,&transient_loss].into_iter().all(|state|state["input_run_toggled"]==false),
            json!({"unfocused_press_selected_run":unfocused["input_run_toggled"],
                "regained_while_shift_held_selected_run":regained["input_run_toggled"],
                "loss_regain_same_frame_selected_run":transient_loss["input_run_toggled"]}),
            "an unfocused Shift press, focus regain while it remains held, and a loss/regain boundary in one update never change the selected gait");
        self.scenarios.push(json!({"name":"shift-toggle-real-input",
            "initial":compact_state(&initial,true),"released_running":compact_state(run,true),"released_walking":compact_state(walk,true),
            "scope":"Real Input::inject_key/focus through ordinary Showcase::update and rendering. No direct controller, animation, speed or selected-mode mutation. Separate continuous-route checks compare actual animation clocks and unchanged source stride to physical travel. This is not OS/native input or native F1 panel-event verification."}));
        Ok(())
    }

    fn continuous_locomotion(&mut self, display_hz: u32) -> myth::Result<()> {
        let prefix = format!("locomotion-{display_hz}hz");
        let initial = self.reset(
            &format!("{prefix}-spawn"),
            Vec3::new(258., 18., 216.),
            Vec3::new(278., 18., 216.),
        )?;
        self.check_character_ready(&initial)?;
        let source_profile_path = self
            .demo
            .options
            .character
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join("character-profile.json");
        let source_profile: Value = if source_profile_path.is_file() {
            serde_json::from_slice(&std::fs::read(&source_profile_path)?).map_err(error)?
        } else {
            Value::Null
        };
        let dt = 1. / display_hz as f32;
        let native_recovery_end = native_landing_duration(&initial)
            .map(|duration| (duration * f64::from(display_hz)).ceil() as usize);
        let native_recovery_tail = native_landing_duration(&initial).map(|duration| {
            let fade = initial["animation_blend"]["landing_blend_out_seconds"]
                .as_f64()
                .unwrap_or(0.18);
            ((duration - fade).max(0.) * f64::from(display_hz)).ceil() as usize
        });
        let grounding_contract_path = self
            .demo
            .options
            .character
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join("foot-contact.json");
        let grounding_contract: Option<Value> = grounding_contract_path
            .is_file()
            .then(|| std::fs::read(&grounding_contract_path))
            .transpose()?
            .map(|bytes| serde_json::from_slice(&bytes))
            .transpose()
            .map_err(error)?;
        let mut grounded_contact_frames = 0_usize;
        let mut contact_failures = Vec::new();
        let mut contact_pending_holds = 0_usize;
        let mut maximum_required_offset = 0_f64;
        let mut maximum_visual_offset = 0_f64;
        let mut maximum_visual_offset_delta_60hz = 0_f64;
        let mut minimum_contact_residual = f64::INFINITY;
        // Counts are authored at 60 Hz and scaled to keep the same wall-time
        // sequence. Only the Space pulse is one display frame at every rate.
        let phases: [(&str, u32, &[Key], bool); 14] = [
            ("idle", 30, &[], false),
            ("walk", 160, &[Key::W], false),
            ("run", 120, &[Key::W], true),
            ("walk-again", 80, &[Key::W], false),
            ("stop", 60, &[], false),
            ("jump-approach", 60, &[Key::W], false),
            ("rapid-run-1", 3, &[Key::W], true),
            ("rapid-walk-1", 3, &[Key::W], false),
            ("rapid-run-2", 3, &[Key::W], true),
            ("rapid-walk-2", 3, &[Key::W], false),
            ("jump-press", 1, &[Key::W, Key::Space], false),
            ("moving-air-and-land", 120, &[Key::W], false),
            ("resume-walk", 60, &[Key::W], false),
            ("final-stop", 60, &[], false),
        ];
        let first_frame = self.frames.len();
        let mut held: Vec<Key> = Vec::new();
        let mut previous = initial.clone();
        let mut states = Vec::new();
        let mut pose_samples = Vec::new();
        let mut missing_pose_frames = Vec::new();
        let mut jump_frame = None;
        let mut landing_frame = None;
        let mut apex_seen = false;
        let mut landed_while_moving = false;
        let mut last_stage = "spawn";
        let mut foot_tracks: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        let mut wraps = Vec::new();
        let mut contribution_failures = Vec::new();
        let mut maximum_contribution_error = 0_f64;
        let mut minimum_contribution = f64::INFINITY;
        let mut maximum_contribution = f64::NEG_INFINITY;
        let mut interrupted_reversals = Vec::new();
        let mut rapid_contributions = Vec::new();
        let pending_frozen_keys = [
            "center",
            "eye",
            "feet",
            "forward",
            "velocity",
            "ground_normal",
            "mode",
            "placement_feet",
            "accepted_frames",
            "bone_pose_hash",
            "camera_world",
        ];
        let mut pending_started: Option<(usize, Instant)> = None;
        let mut pending_streak = 0_usize;
        let mut maximum_pending_streak = 0_usize;
        let mut maximum_pending_wall_seconds = 0_f64;
        let mut pending_contract_valid = true;
        let mut pending_evidence = Vec::new();
        let mut pending_recoveries = Vec::new();
        let mut steady_gaits: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
        for (stage, nominal_frames, keys, running) in phases {
            // Preserve held inputs across adjacent stages. Releasing all keys
            // each display frame would manufacture fresh key-down edges.
            for &key in &held {
                if !keys.contains(&key) {
                    self.engine.input.inject_key(key, ButtonState::Released);
                }
            }
            for &key in keys {
                if !held.contains(&key) {
                    self.engine.input.inject_key(key, ButtonState::Pressed);
                }
            }
            held = keys.to_vec();
            self.select_running_input(running);
            let count = if stage == "jump-press" {
                1
            } else {
                (nominal_frames * display_hz).div_ceil(60).max(1)
            };
            let scenario = format!("{prefix}-{stage}");
            for local_frame in 0..count {
                self.demo.update(&mut self.engine, dt);
                self.engine.update(dt);
                // Physical events are available before render; the final
                // recorded pose below is read after prepare/render as usual.
                let physical = self.state();
                let frame = states.len();
                if physical["jumped"] == true {
                    jump_frame = Some(frame);
                }
                if jump_frame.is_some() && physical["landed"] == true {
                    landing_frame = Some(frame);
                    let velocity = vector(&physical, "velocity")?;
                    landed_while_moving = velocity[0].hypot(velocity[2]) > 0.5;
                }
                let just_apex = jump_frame.is_some()
                    && !apex_seen
                    && mode(&physical) == "Airborne"
                    && physical["velocity"][1].as_f64().unwrap_or(0.) <= 0.;
                apex_seen |= just_apex;
                let after_landing = landing_frame.map(|landing| frame - landing);
                let image = if display_hz == 60 {
                    match (stage, local_frame) {
                        ("walk", 120) => Some("walk-steady"),
                        ("run", 4) => Some("walk-to-run-067ms"),
                        ("run", 100) => Some("run-steady"),
                        ("walk-again", 4) => Some("run-to-walk-067ms"),
                        ("stop", 59) => Some("stopped"),
                        ("rapid-walk-1", 0) => Some("rapid-run-to-walk-reversal"),
                        ("rapid-run-2", 0) => Some("rapid-walk-to-run-reversal"),
                        ("resume-walk", 30) => Some("walk-resumed"),
                        ("final-stop", 59) => Some("final-stopped"),
                        _ if physical["jumped"] == true => Some("moving-takeoff"),
                        _ if just_apex => Some("moving-apex"),
                        _ if after_landing == Some(0) => Some("moving-contact"),
                        _ if after_landing == Some(6) => Some("moving-contact-plus100ms"),
                        _ if after_landing == Some(14) => Some("moving-contact-plus233ms"),
                        _ if native_recovery_tail
                            .is_some_and(|offset| after_landing == Some(offset)) =>
                        {
                            Some("moving-native-recovery-tail")
                        }
                        _ if native_recovery_end
                            .is_some_and(|offset| after_landing == Some(offset)) =>
                        {
                            Some("moving-native-recovery-end")
                        }
                        _ => None,
                    }
                } else if stage == "run" && local_frame == count - 1 {
                    Some("run-steady")
                } else if after_landing == Some(display_hz as usize / 10) {
                    Some("moving-contact-plus100ms")
                } else if native_recovery_tail.is_some_and(|offset| after_landing == Some(offset)) {
                    Some("moving-native-recovery-tail")
                } else if native_recovery_end.is_some_and(|offset| after_landing == Some(offset)) {
                    Some("moving-native-recovery-end")
                } else {
                    None
                };
                // Keep named event stills and fill every other 60 Hz frame
                // between them. The uninterrupted 30 fps sequence can then
                // expose transition defects which isolated poses miss.
                let image_name = image.map(|label| format!("{prefix}-{label}")).or_else(|| {
                    (display_hz == 60 && frame.is_multiple_of(2))
                        .then(|| format!("{prefix}-film-{frame:05}"))
                });
                let state = self.finish_frame(&scenario, image_name.as_deref(), dt)?;
                self.engine
                    .input
                    .inject_key(Key::ShiftLeft, ButtonState::Released);
                if matches!(stage, "walk" | "run")
                    && local_frame >= display_hz
                    && state["pending"] == false
                    && previous["pending"] == false
                    && mode(&state) == "Grounded"
                    && mode(&previous) == "Grounded"
                {
                    let role = if stage == "walk" {
                        "Walking_A"
                    } else {
                        "Running_A"
                    };
                    let action = animation_action(&state, role);
                    let previous_action = animation_action(&previous, role);
                    let velocity = vector(&state, "velocity")?;
                    let feet = vector(&state, "feet")?;
                    let previous_feet = vector(&previous, "feet")?;
                    let time = action.and_then(|action| action["time"].as_f64());
                    let previous_time = previous_action.and_then(|action| action["time"].as_f64());
                    let duration = action.and_then(|action| action["duration"].as_f64());
                    let cycles = time
                        .zip(previous_time)
                        .zip(duration)
                        .filter(|((time, before), duration)| {
                            time.is_finite()
                                && before.is_finite()
                                && duration.is_finite()
                                && *duration > 0.
                        })
                        .map(|((time, before), duration)| {
                            (time - before).rem_euclid(duration) / duration
                        });
                    steady_gaits.entry(stage).or_default().push(json!({
                        "sequence_frame":frame,"display_dt_seconds":dt,
                        "horizontal_velocity_mps":velocity[0].hypot(velocity[2]),
                        "horizontal_travel_m":(feet[0]-previous_feet[0]).hypot(feet[2]-previous_feet[2]),
                        "actual_action_cycle_advance":cycles,
                        "previous_action_time":previous_time,"action":action,
                    }));
                }
                if let Some(contract) = &grounding_contract {
                    let grounding = &state["grounding"];
                    let offset = grounding["offset"].as_f64();
                    if let (Some(offset), Some(previous_offset)) =
                        (offset, previous["grounding"]["offset"].as_f64())
                    {
                        maximum_visual_offset_delta_60hz = maximum_visual_offset_delta_60hz
                            .max((offset - previous_offset).abs() / (f64::from(dt) * 60.));
                    }
                    if state["pending"] == true {
                        contact_pending_holds += 1;
                        if grounding["offset"] != previous["grounding"]["offset"]
                            || grounding["held"] != true
                        {
                            contact_failures.push(json!({"sequence_frame":frame,"stage":stage,
                                "reason":"Pending changed the visual lift or failed to hold it",
                                "previous":previous["grounding"],"current":grounding}));
                        }
                    } else if state["ready"] == true && mode(&state) == "Grounded" {
                        grounded_contact_frames += 1;
                        let required = grounding["required_offset"].as_f64();
                        let residual = grounding["sample_min_plane_distance"].as_f64();
                        let audited_error_m = contract["max_support_error_mm"]
                            .as_f64()
                            .map(|value| value / 1000.);
                        let clearance = grounding["clearance"].as_f64();
                        let valid = grounding["enabled"] == true
                            && grounding["bound"] == true
                            && grounding["limited"] == false
                            && grounding["held"] == false
                            && offset.is_some_and(|value| {
                                value.is_finite() && (0. ..=0.180_001).contains(&value)
                            })
                            && required.is_some_and(|value| value.is_finite() && value >= 0.)
                            && residual.is_some_and(|value| value.is_finite() && value >= -0.001)
                            && audited_error_m
                                .zip(clearance)
                                .is_some_and(|(audit, clearance)| {
                                    audit.is_finite()
                                        && audit >= 0.
                                        && clearance.is_finite()
                                        && clearance + 0.000_001 >= 0.001 + audit
                                })
                            && grounding["sample_count"].as_u64().is_some_and(|count| {
                                count >= 8
                                    && Some(count as usize)
                                        == contract["points"].as_array().map(Vec::len)
                            })
                            && grounding["source_point_count"] == contract["source_point_count"];
                        if !valid {
                            contact_failures.push(json!({"sequence_frame":frame,"stage":stage,
                                "reason":"Ready grounded sole samples violate the bounded visual-contact contract",
                                "grounding":grounding}));
                        }
                        if let Some(value) = required {
                            maximum_required_offset = maximum_required_offset.max(value);
                        }
                        if let Some(value) = offset {
                            maximum_visual_offset = maximum_visual_offset.max(value);
                        }
                        if let Some(value) = residual {
                            minimum_contact_residual = minimum_contact_residual.min(value);
                        }
                    }
                }
                if state["pending"] == true {
                    pending_started.get_or_insert_with(|| (frame, Instant::now()));
                    pending_streak += 1;
                    maximum_pending_streak = maximum_pending_streak.max(pending_streak);
                    let collision = &state["collision"];
                    let source_pending = collision["pending_sources"].as_u64().unwrap_or(0) > 0
                        || collision["terrain"]["pending_pages"].as_u64().unwrap_or(0) > 0
                        || collision["linear"]["pending_pages"].as_u64().unwrap_or(0) > 0
                        || collision["surfaces"].as_array().is_some_and(|rows| {
                            rows.iter().any(|row| {
                                row["residency"]["pending_pages"].as_u64().unwrap_or(0) > 0
                            })
                        });
                    let physical_frozen = subset(&state, &pending_frozen_keys)
                        == subset(&previous, &pending_frozen_keys);
                    let actual_actions_frozen = state["animation_blend"]["actions"]
                        == previous["animation_blend"]["actions"];
                    pending_contract_valid &= source_pending
                        && physical_frozen
                        && actual_actions_frozen
                        && state["animation_blend"]["held"] == true;
                    pending_evidence.push(json!({"sequence_frame":frame,"stage":stage,
                        "pending_streak_frames":pending_streak,"source_pending_explained":source_pending,
                        "strict_physical_pose_camera_frozen":physical_frozen,
                        "actual_mixer_actions_frozen":actual_actions_frozen,
                        "collision_sources":subset(collision,&["pending_sources","terrain","linear","surfaces"])}));
                } else if let Some((first_pending_frame, started)) = pending_started.take() {
                    let elapsed = started.elapsed().as_secs_f64();
                    let transaction_resumed = state["accepted_frames"].as_u64().unwrap_or(0)
                        > previous["accepted_frames"].as_u64().unwrap_or(u64::MAX);
                    pending_contract_valid &= transaction_resumed;
                    maximum_pending_wall_seconds = maximum_pending_wall_seconds.max(elapsed);
                    pending_recoveries.push(
                        json!({"first_pending_sequence_frame":first_pending_frame,
                        "first_ready_sequence_frame":frame,"pending_display_frames":pending_streak,
                        "wall_seconds_after_first_pending_observation":elapsed,
                        "accepted_transaction_resumed":transaction_resumed,
                        "resumed_accepted_frames":state["accepted_frames"]}),
                    );
                    pending_streak = 0;
                }
                // Inspect the actual engine mixer actions, not Locomotion's
                // own weights/weight_sum mirror. Paused enabled actions still
                // contribute their held pose in AnimationMixer::update.
                let actions = state["animation_blend"]["actions"].as_array();
                let mut contribution = 0_f64;
                let mut contribution_valid = actions.is_some_and(|rows| rows.len() >= 3);
                for action in actions.into_iter().flatten() {
                    if let Some(weight) = action["weight"].as_f64() {
                        contribution_valid &= weight.is_finite() && weight >= 0.;
                        if action["enabled"] == true {
                            contribution += weight;
                        }
                    } else {
                        contribution_valid = false;
                    }
                    contribution_valid &= action["enabled"].is_boolean();
                }
                let contribution_error = (contribution - 1.).abs();
                maximum_contribution_error = maximum_contribution_error.max(contribution_error);
                minimum_contribution = minimum_contribution.min(contribution);
                maximum_contribution = maximum_contribution.max(contribution);
                if !contribution_valid || contribution_error > 0.000_1 {
                    contribution_failures.push(json!({"sequence_frame":frame,"stage":stage,
                        "sum_of_actual_enabled_action_weights":contribution,"actions":actions}));
                }
                if stage.starts_with("rapid-") {
                    rapid_contributions.push(json!({"sequence_frame":frame,"stage":stage,
                        "sum_of_actual_enabled_action_weights":contribution,"actions":actions}));
                }
                if local_frame == 0 && matches!(stage, "rapid-walk-1" | "rapid-walk-2") {
                    let before = previous["animation_blend"]["actions"].as_array();
                    let weight = |role: &str| {
                        before
                            .into_iter()
                            .flatten()
                            .find(|row| row["role"] == role)
                            .filter(|row| row["enabled"] == true)
                            .and_then(|row| row["weight"].as_f64())
                            .unwrap_or(0.)
                    };
                    let walk = weight("Walking_A");
                    let run = weight("Running_A");
                    if walk > 0.005 && run > 0.005 {
                        interrupted_reversals.push(json!({"sequence_frame":frame,"stage":stage,
                            "actual_previous_walk_weight":walk,"actual_previous_run_weight":run,
                            "sum_after_input_reversal":contribution}));
                    }
                }
                if let Some(mut delta) = pose_delta(&previous, &state, dt) {
                    delta["frame"] = json!(self.frames.len() - 1);
                    delta["sequence_frame"] = json!(frame);
                    delta["stage"] = json!(stage);
                    delta["stage_changed"] = json!(stage != last_stage);
                    delta["landed"] = state["landed"].clone();
                    delta["jumped"] = state["jumped"].clone();
                    pose_samples.push(delta);
                } else {
                    missing_pose_frames.push(self.frames.len() - 1);
                }
                if let Some(joints) = state["animation_pose_joints"].as_array() {
                    let placement = vec3(&state, "placement_feet")?;
                    for joint in joints {
                        let name = joint["name"].as_str().unwrap_or("");
                        let lower = name.to_ascii_lowercase();
                        if lower.contains("foot") || lower.contains("toe") {
                            let world = vec3(joint, "world_position")?;
                            foot_tracks.entry(name.into()).or_default().push(json!({
                                "sequence_frame":frame,"stage":stage,"mode":state["mode"],
                                "world_position":world.to_array(),
                                "height_above_placement_m":world.y-placement.y,
                            }));
                        }
                    }
                }
                if let (Some(before), Some(actions)) = (
                    previous["animation_blend"]["actions"].as_array(),
                    state["animation_blend"]["actions"].as_array(),
                ) {
                    for action in actions {
                        let role = action["role"].as_str().unwrap_or("");
                        if !matches!(role, "Walking_A" | "Running_A")
                            || action["weight"].as_f64().unwrap_or(0.) < 0.65
                        {
                            continue;
                        }
                        if let Some(old) = before.iter().find(|old| old["role"] == role)
                            && let (Some(old_time), Some(time), Some(duration)) = (
                                old["time"].as_f64(),
                                action["time"].as_f64(),
                                action["duration"].as_f64(),
                            )
                            && old_time > duration * 0.7
                            && time < duration * 0.3
                        {
                            wraps.push(json!({"role":role,"sequence_frame":frame,
                                "previous_time":old_time,"time":time,"duration":duration,
                                "evaluated_pose_delta":pose_samples.last()}));
                        }
                    }
                }
                previous = state.clone();
                states.push(state);
                last_stage = stage;
            }
        }
        self.engine.input.release_all_inputs();
        let end = states.last().unwrap();
        let healthy = states.iter().all(|state| {
            state["last_error"].is_null()
                && mode(state) != "Stuck"
                && state["follow_camera"]["last_error"].is_null()
        });
        let bounded_pending = pending_contract_valid
            && pending_started.is_none()
            && maximum_pending_streak <= 60
            && maximum_pending_wall_seconds <= 1.;
        let start_x = vector(&initial, "feet")?[0];
        let end_feet = vector(end, "feet")?;
        let final_velocity = vector(end, "velocity")?;
        self.check(&format!("{prefix}-continuous-route"),
            healthy && bounded_pending && end_feet[0] > start_x + 15. && end_feet[0] < BRIDGE_X as f64 + 18.
                && (end_feet[2]-216.).abs()<0.1 && mode(end)=="Grounded"
                && final_velocity[0].hypot(final_velocity[2])<0.08,
            json!({"start_feet":initial["feet"],"end_feet":end_feet,"final_velocity":final_velocity,
                "frames":states.len(),"healthy_all_frames":healthy,"display_hz":display_hz,
                "pending_display_frames":pending_evidence.len(),"pending_contract_valid":pending_contract_valid,
                "all_pending_recovered":pending_started.is_none(),
                "maximum_pending_streak_display_frames":maximum_pending_streak,
                "maximum_pending_wall_seconds_after_first_observation":maximum_pending_wall_seconds,
                "pending_recoveries":pending_recoveries,"pending_source_and_hold_evidence":pending_evidence}),
            "one uninterrupted input route reaches the same bridge destination and stops without Stuck or provider errors. Initial streaming-demand expansion may Pending only with explicit source evidence, strict physical/placement/camera/evaluated-bone/actual-action hold and complete recovery within both 60 display frames and 1 observed wall second per streak");
        for (stage, role, configured_speed, stride_key) in [
            (
                "walk",
                "Walking_A",
                self.demo.options.movement_speed.walk_speed_mps,
                "walk_meters_per_cycle",
            ),
            (
                "run",
                "Running_A",
                self.demo.options.movement_speed.run_speed_mps,
                "run_meters_per_cycle",
            ),
        ] {
            let samples = steady_gaits.get(stage).map_or(&[][..], Vec::as_slice);
            let expected_speed = f64::from(configured_speed);
            let elapsed: f64 = samples
                .iter()
                .filter_map(|row| row["display_dt_seconds"].as_f64())
                .sum();
            let travel: f64 = samples
                .iter()
                .filter_map(|row| row["horizontal_travel_m"].as_f64())
                .sum();
            let measured_speed = travel / elapsed;
            let velocity_matches = samples.iter().all(|row| {
                row["horizontal_velocity_mps"]
                    .as_f64()
                    .is_some_and(|speed| (speed - expected_speed).abs() < 0.025)
            });
            self.check(&format!("{prefix}-{stage}-actual-steady-speed"),
                samples.len()>=display_hz as usize/2 && elapsed>0.4 && velocity_matches && (measured_speed-expected_speed).abs()<0.04,
                json!({"configured_speed_mps":expected_speed,"ready_grounded_samples":samples.len(),
                    "observed_seconds":elapsed,"physical_feet_travel_m":travel,"travel_divided_by_time_mps":measured_speed,
                    "all_actual_horizontal_velocities_within_0025_mps":velocity_matches,
                    "sample_scope":"Only continuous W after one full second in a mode selected by a Shift press/release; no held sprint modifier, reset, velocity injection or animation assignment."}),
                "actual collision-constrained feet travel divided by elapsed display time and every observed steady velocity match the configured walk/run speed; configuration echoes alone cannot satisfy this check");
            let stride = source_profile["animation"][stride_key]
                .as_f64()
                .filter(|value| value.is_finite() && *value > 0.);
            let clip_name = source_profile["clips"][stage].as_str();
            let source_duration = clip_name
                .and_then(|name| source_profile["durations_seconds"][name].as_f64())
                .filter(|value| value.is_finite() && *value > 0.);
            if let Some((stride, source_duration)) = stride.zip(source_duration) {
                let expected_scale = expected_speed * source_duration / stride;
                let cycles: f64 = samples
                    .iter()
                    .filter_map(|row| row["actual_action_cycle_advance"].as_f64())
                    .sum();
                let animation_stride_travel = cycles * stride;
                let observed_clock_scale = cycles * source_duration / elapsed;
                // Ground acceleration converges exponentially: the beginning
                // of this observed window may still be just below the target.
                // Compare each real action's cadence to that frame's physical
                // speed, while the separate travel/velocity check above still
                // requires the configured steady speed. Keep the aggregate
                // actual-clock / physical-distance constraint below as well.
                let velocity_cadence_errors: Vec<_> = samples
                    .iter()
                    .filter_map(|row| {
                        row["horizontal_velocity_mps"]
                            .as_f64()
                            .zip(row["action"]["time_scale"].as_f64())
                            .map(|(speed, scale)| (scale - speed * source_duration / stride).abs())
                    })
                    .collect();
                let maximum_velocity_cadence_error = velocity_cadence_errors
                    .iter()
                    .copied()
                    .fold(0_f64, f64::max);
                let action_valid = samples.iter().all(|row| {
                    let action = &row["action"];
                    action["role"] == role
                        && action["enabled"] == true
                        && action["paused"] == false
                        && action["loop_mode"] == "Loop"
                        && action["weight"]
                            .as_f64()
                            .is_some_and(|weight| weight > 0.98)
                        && action["duration"]
                            .as_f64()
                            .is_some_and(|duration| (duration - source_duration).abs() < 0.0001)
                        && action["time_scale"]
                            .as_f64()
                            .zip(row["horizontal_velocity_mps"].as_f64())
                            .is_some_and(|(scale, speed)| {
                                (scale - speed * source_duration / stride).abs() < 0.0001
                            })
                        && row["actual_action_cycle_advance"]
                            .as_f64()
                            .is_some_and(|cycles| cycles.is_finite() && cycles >= 0.)
                });
                self.check(&format!("{prefix}-{stage}-actual-animation-stride-sync"),
                    samples.len()>=display_hz as usize/2 && elapsed>0.4 && action_valid
                        && (observed_clock_scale-expected_scale).abs()<0.005
                        && (animation_stride_travel-travel).abs()<(expected_speed*f64::from(DT)*1.1).max(0.025),
                    json!({"source_profile":source_profile_path,"source_stride_m":stride,"source_clip_duration_seconds":source_duration,
                        "source_speed_at_1x_mps":stride/source_duration,"configured_speed_mps":expected_speed,
                        "expected_ground_playback_scale":expected_scale,"observed_action_clock_scale":observed_clock_scale,
                        "actual_action_cycles_including_wraps":cycles,"animation_cycles_times_source_stride_m":animation_stride_travel,
                        "actual_physical_feet_travel_m":travel,"distance_difference_m":animation_stride_travel-travel,
                        "observed_seconds":elapsed,"samples":samples.len(),"all_actual_actions_valid":action_valid,
                        "maximum_actual_speed_to_cadence_scale_error":maximum_velocity_cadence_error,
                        "per_frame_cadence_oracle":"actual action time_scale versus that frame's physical horizontal velocity times unchanged source duration divided by unchanged source stride, tolerance 0.0001; the separate steady speed and aggregate actual-clock/travel constraints remain required",
                        "air_timing_scope":"Ground cadence is explicitly tuned; separate native takeoff/airborne/landing checks still require their original 1x timing."}),
                    "the actual enabled dominant gait clock, including clip wraps, advances by physical distance divided by the unchanged source stride; imported duration remains unchanged and playback accelerates with the configured speed");
            } else {
                self.check(&format!("{prefix}-{stage}-actual-animation-stride-sync"),true,
                    json!({"status":"skipped","reason":"Selected legacy/custom character lacks a declared measured stride and source clip duration; velocity/travel checks still run."}),
                    "an independent stride-sync check requires the selected source's declared stride and duration");
                self.checks.last_mut().unwrap()["skipped"] = json!(true);
            }
        }
        self.check_jump(&format!("{prefix}-moving-jump"), &initial, &states)?;
        let jump_count = states
            .iter()
            .filter(|state| state["jumped"] == true)
            .count();
        let landed_count = states
            .iter()
            .filter(|state| state["landed"] == true)
            .count();
        let after = landing_frame.map(|landing| &states[landing..]);
        let moving_after_contact = after.is_some_and(|rows| {
            rows.iter().take(display_hz as usize / 2).all(|state| {
                vector(state, "velocity").is_ok_and(|velocity| velocity[0].hypot(velocity[2]) > 0.5)
            })
        });
        self.check(&format!("{prefix}-landing-preserves-movement"),
            jump_count==1 && landed_count==1 && landed_while_moving && moving_after_contact,
            json!({"jump_count":jump_count,"landing_count":landed_count,"jump_frame":jump_frame,
                "landing_frame":landing_frame,"moving_at_contact":landed_while_moving,
                "kept_moving_first_half_second":moving_after_contact}),
            "a single Space pulse produces one takeoff and one landing; held W continues driving the physical capsule through and after contact, without an artificial landing pause");
        self.check_native_air_timing(&prefix, &initial, &states, f64::from(dt), true)?;
        let position_max = pose_samples
            .iter()
            .filter_map(|row| row["position_delta_per_60hz_frame_m"].as_f64())
            .fold(0_f64, f64::max);
        let rotation_max = pose_samples
            .iter()
            .filter_map(|row| row["rotation_delta_per_60hz_frame_degrees"].as_f64())
            .fold(0_f64, f64::max);
        self.check(&format!("{prefix}-evaluated-pose-no-large-discontinuity"),
            missing_pose_frames.is_empty() && !pose_samples.is_empty() && position_max<0.65 && rotation_max<70.,
            json!({"evaluated_pose_pairs":pose_samples.len(),"missing_or_invalid_pose_frames":missing_pose_frames,
                "maximum_position_delta_per_60hz_frame_m":position_max,
                "maximum_rotation_delta_per_60hz_frame_degrees":rotation_max}),
            "at least ten actual imported joints have finite world positions and normalized local quaternions every frame; placement-relative limb steps stay below 0.65m / 70 degrees per equivalent 60Hz frame. These loose limits detect broken poses or snaps, not animation quality or foot locking");
        let walk_wraps = wraps
            .iter()
            .filter(|row| row["role"] == "Walking_A")
            .count();
        let run_wraps = wraps
            .iter()
            .filter(|row| row["role"] == "Running_A")
            .count();
        self.check(&format!("{prefix}-real-gait-cycle-boundaries-observed"),walk_wraps>0 && run_wraps>0,
            json!({"walk_wraps":walk_wraps,"run_wraps":run_wraps,"boundaries":wraps}),
            "both dominant evaluated gait actions cross real clip loop boundaries; joint-pose discontinuity checks include those frames instead of validating only an interior pose");
        self.check(&format!("{prefix}-interrupted-blends-retain-unit-contribution"),
            contribution_failures.is_empty() && !interrupted_reversals.is_empty(),
            json!({"observed_frames":states.len(),"invalid_contribution_frames":contribution_failures.len(),
                "failure_samples":contribution_failures.iter().take(8).collect::<Vec<_>>(),
                "minimum_sum_of_actual_enabled_action_weights":minimum_contribution,
                "maximum_sum_of_actual_enabled_action_weights":maximum_contribution,
                "maximum_unit_sum_error":maximum_contribution_error,
                "reversals_before_previous_blend_finished":interrupted_reversals,
                "rapid_phase_actual_actions":rapid_contributions}),
            "four real Shift press/release pulses reverse the selected mode after 50ms nominal segments (rounded up at 30Hz); at least one reversal occurs while actual walk and run actions still both contribute, and every actual mixer weight remains finite/nonnegative with enabled contributions summing to one within 0.0001. Evaluated joint checks also cover all reversal frames");
        if grounding_contract.is_some() {
            self.check(&format!("{prefix}-evaluated-sole-contact-no-penetration"),
                grounded_contact_frames>0 && contact_failures.is_empty(),
                json!({"contract":grounding_contract_path,"ready_grounded_frames":grounded_contact_frames,
                    "checked_pending_offset_holds":contact_pending_holds,
                    "invalid_contact_frames":contact_failures.len(),
                    "failure_samples":contact_failures.iter().take(8).collect::<Vec<_>>(),
                    "maximum_required_world_y_lift_m":maximum_required_offset,
                    "maximum_applied_world_y_lift_m":maximum_visual_offset,
                    "maximum_world_y_lift_delta_per_equivalent_60hz_frame_m":maximum_visual_offset_delta_60hz,
                    "minimum_evaluated_sample_plane_distance_m":minimum_contact_residual,
                    "sample_audit_max_error_mm":grounding_contract.as_ref().map(|contract|&contract["max_support_error_mm"])}),
                "the hash-bound sole contract is enabled/bound on every ready grounded frame; actual skinned samples stay at least -1mm above the physical support plane with clearance covering 1mm plus audited sampling error, no lift limiting and a finite 0..0.18m wrapper-Y lift. Pending freezes this offset exactly. This whole-model visual penetration correction is not per-foot IK, foot locking or a foot-sliding acceptance claim");
        } else {
            self.check(&format!("{prefix}-evaluated-sole-contact-no-penetration"),true,
                json!({"status":"skipped","contract":grounding_contract_path,
                    "reason":"This custom or legacy character has no audited, hash-bound foot-contact.json. Do not infer sole-contact support or absence of penetration from joint origins."}),
                "sole-contact validation requires the exact model's audited skinned-sole sidecar; profiles without one are explicitly skipped");
            self.checks.last_mut().unwrap()["skipped"] = json!(true);
        }
        self.scenarios.push(json!({"name":prefix,"display_hz":display_hz,"display_dt":dt,
            "first_frame":first_frame,"last_frame":self.frames.len()-1,
            "continuous_film": (display_hz == 60).then(|| json!({
                "image_hz":30,"route_frames":states.len(),"expected_film_frames":states.len().div_ceil(2),
                "selection":"all screenshots in this route at even (frame - first_frame); named event stills may replace the film filename at the same frame"})),
            "initial":compact_state(&initial,true),"final":compact_state(end,true),
            "input_stages_nominal_60hz_frames":phases.iter().map(|(stage,frames,_,running)|json!({"stage":stage,"frames":frames,"selected_running":running})).collect::<Vec<_>>(),
            "pose_deltas":pose_samples,"foot_joint_tracks":foot_tracks,
            "steady_gait_observations":steady_gaits,
            "foot_track_scope":"Actual evaluated foot/toe joint origins, not sole contact points. No authored contact intervals or validated sole markers are assumed; heights and world trajectories are diagnostic evidence for visual review, not a foot-sliding or IK pass claim.",
            "scope":"Exactly one reset before this sequence. No teleport, direct clip assignment or controller mutation during it. Held keys persist across adjacent phases; only the target key changes create edges. Frame deltas vary between runs, not within this run. GPU frame readbacks are scene-only and are not an FPS benchmark."}));
        Ok(())
    }

    fn isolated_portraits(&mut self) -> myth::Result<()> {
        self.engine.input.release_all_inputs();
        let before = self.state();
        let feet = vec3(&before, "feet")?;
        let anchor = feet + Vec3::Y * 1.6;
        let target = feet + Vec3::Y;
        let physical_keys = [
            "center",
            "eye",
            "feet",
            "forward",
            "velocity",
            "mode",
            "placement_feet",
            "accepted_frames",
            "pending_frames",
            "jump_buffered",
        ];
        let physical_before = subset(&before, &physical_keys);
        let mut views = Vec::new();
        let mut physical_unchanged = true;
        for (label, offset) in [
            ("portrait-front-fullbody", Vec3::new(3., 1.4, 0.)),
            ("portrait-front-three-quarter", Vec3::new(2.3, 1.4, 1.3)),
        ] {
            let desired = feet + offset;
            let (_, coverage_frames) = self.camera_wait(label, anchor, desired, target, true)?;
            physical_unchanged &= coverage_frames
                .iter()
                .all(|state| subset(state, &physical_keys) == physical_before);
            // Isolate the portrait camera from normal Player::update, which
            // would restore the follow view. Each camera_frame still advances
            // Engine once, evaluates the idle skeleton and renders normally.
            for _ in 0..30 {
                let state = self.camera_frame(label, anchor, desired, target, false, None)?;
                physical_unchanged &= subset(&state, &physical_keys) == physical_before;
            }
            let state = self.camera_frame(label, anchor, desired, target, false, Some(label))?;
            physical_unchanged &= subset(&state, &physical_keys) == physical_before;
            let endpoint = vec3(&state["follow_camera"], "position")?;
            let mut endpoint_clear = self.demo.player.as_mut().unwrap().camera_endpoint_clear(
                &self.engine,
                endpoint,
                0.2,
            )?;
            let mut pending_endpoint_verification_frames = 0;
            while endpoint_clear.is_none() && pending_endpoint_verification_frames < 240 {
                // Verification owns a point-residency demand. Running another
                // boom probe here would replace it and can repeatedly cancel
                // the pages this exact endpoint needs. Keep the camera/player
                // fixed while ordinary Engine/render updates complete loading.
                self.engine.update(DT);
                let pending_state =
                    self.finish_frame(&format!("{label}-endpoint-verification"), None, DT)?;
                physical_unchanged &= subset(&pending_state, &physical_keys) == physical_before;
                pending_endpoint_verification_frames += 1;
                endpoint_clear = self.demo.player.as_mut().unwrap().camera_endpoint_clear(
                    &self.engine,
                    endpoint,
                    0.2,
                )?;
            }
            views.push(json!({"name":label,"anchor":anchor.to_array(),
                "desired":desired.to_array(),"target":target.to_array(),
                "actual_view":state["follow_camera"],"endpoint_sphere_radius_m":0.2,
                "endpoint_sphere_clear":endpoint_clear,"coverage_frames":coverage_frames.len(),
                "pending_endpoint_verification_frames":pending_endpoint_verification_frames,
                "endpoint_verification_retry_budget_frames":240,
                "temporal_settle_frames":30,"player":compact_state(&state,true)}));
        }
        let clear = views.iter().all(|view| {
            view["endpoint_sphere_clear"] == true
                && view["actual_view"]["validated"] == true
                && view["actual_view"]["pending"] == false
                && view["actual_view"]["last_error"].is_null()
        });
        self.check("portraits-complete-clear-views-preserve-player",
            physical_unchanged && clear,
            json!({"strict_physical_state_unchanged":physical_unchanged,"physical_before":physical_before,
                "both_actual_endpoint_spheres_clear":clear,"views":views}),
            "two actual scene portraits validate complete camera coverage and clear 0.20m endpoint spheres, settle 30 temporal frames and preserve the final controller/placement state exactly; only the camera and ordinary idle pose advance");
        self.scenarios.push(json!({"name":"isolated-character-portraits","views":views,
            "scope":"After all continuous input routes and key release. Two isolated front/three-quarter camera probes at the existing final bridge position, under the same scene lighting and graphics settings. No reset, movement input, teleport or Player::update occurs here. Each frame owns exactly one Engine::update and normal scene rendering. These are model/boots/material visual review images, not evidence of an input sequence or a new gameplay camera mode."}));
        Ok(())
    }

    /// Continuous footage for human motion review. This deliberately exercises
    /// only the native ground clips, so a three-clip source cannot appear to
    /// have passed an airborne-animation acceptance check.
    fn gait_review(&mut self) -> myth::Result<()> {
        let initial = self.reset(
            "gait-review-spawn",
            Vec3::new(258., 18., 216.),
            Vec3::new(278., 18., 216.),
        )?;
        self.check_character_ready(&initial)?;
        let first_frame = self.frames.len();
        let mut held: Vec<Key> = Vec::new();
        let mut sample = 0_usize;
        let mut changed: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut unsafe_frames = Vec::new();
        let mut final_state = initial.clone();
        for (stage, count, keys, running) in [
            ("idle", 60, &[][..], false),
            ("walk", 240, &[Key::W][..], false),
            ("run", 180, &[Key::W][..], true),
            ("walk-again", 120, &[Key::W][..], false),
            ("stop", 90, &[][..], false),
        ] {
            for &key in &held {
                if !keys.contains(&key) {
                    self.engine.input.inject_key(key, ButtonState::Released);
                }
            }
            for &key in keys {
                if !held.contains(&key) {
                    self.engine.input.inject_key(key, ButtonState::Pressed);
                }
            }
            held = keys.to_vec();
            self.select_running_input(running);
            for _ in 0..count {
                let label = format!("gait-review-{sample:05}");
                let image = sample.is_multiple_of(2).then_some(label.as_str());
                let state = self.step(&format!("gait-review-{stage}"), image)?;
                self.engine
                    .input
                    .inject_key(Key::ShiftLeft, ButtonState::Released);
                if state["last_error"].is_string() || state["mode"] == "Stuck" {
                    unsafe_frames.push(sample);
                }
                if let (Some(role), Some(hash)) = (
                    state["animation"].as_str(),
                    state["bone_pose_hash"].as_str(),
                ) {
                    changed
                        .entry(role.to_owned())
                        .or_default()
                        .insert(hash.to_owned());
                }
                final_state = state;
                sample += 1;
            }
        }
        self.engine.input.release_all_inputs();
        let start = vector(&initial, "feet")?;
        let end = vector(&final_state, "feet")?;
        let velocity = vector(&final_state, "velocity")?;
        self.check("gait-review-continuous-movement-and-stop",
            unsafe_frames.is_empty() && end[0] > start[0] + 7.
                && (end[2]-start[2]).abs()<0.1 && mode(&final_state)=="Grounded"
                && velocity[0].hypot(velocity[2])<0.08,
            json!({"start_feet":start,"end_feet":end,"unsafe_frames":unsafe_frames,
                "final_velocity":velocity,"frames":sample}),
            "one uninterrupted input route moves along the bridge and stops without Stuck or collision errors; motion naturalness requires review of the continuous footage");
        self.check("gait-review-evaluates-native-ground-clips",
            ["Idle", "Walking_A", "Running_A"].iter().all(|role| changed.get(*role).is_some_and(|hashes| hashes.len()>1)),
            json!({"distinct_evaluated_joint_hashes":changed.iter().map(|(name,hashes)|(name,hashes.len())).collect::<BTreeMap<_,_>>()}),
            "idle, walk and run each change actual imported joint poses; this is not a source-pose fidelity or visual-quality assertion");
        self.scenarios.push(json!({"name":"continuous-native-gait-review",
            "first_frame":first_frame,"last_frame":self.frames.len()-1,
            "display_hz":60,"image_hz":30,"duration_seconds":sample as f64/60.,
            "initial":compact_state(&initial,true),"final":compact_state(&final_state,true),
            "scope":"Native ground-animation review only. Exactly one initial reset, continuous held input through idle/walk/run/walk/stop, and one normal Engine update per display frame. Every second frame is read back for a 30fps film. No jump, falling or landing animation is exercised or accepted. Review the film and independent source/export pose audit; these checks cannot establish naturalness."}));
        Ok(())
    }

    fn slope_route(&mut self, side: &str, x: f32, z: f32, display_hz: u32) -> myth::Result<()> {
        let prefix = format!("slope-{side}-{display_hz}hz");
        // The height estimate only proposes an initial spawn above a natural
        // slope. After reset, every position/contact comes from normal input.
        let eye_y = (super::world::height(f64::from(x), f64::from(z)) as f32 + 12.).max(24.);
        let initial = self.reset(
            &format!("{prefix}-spawn"),
            Vec3::new(x, eye_y, z),
            Vec3::new(x - 10., eye_y, z),
        )?;
        self.check_character_ready(&initial)?;
        let first = self.frames.len();
        let dt = 1. / display_hz as f32;
        let phases: [(&str, u32, &[Key], bool); 12] = [
            ("walk-forward", 45, &[Key::W], false),
            ("run-forward", 60, &[Key::W], true),
            ("run-reverse", 60, &[Key::S], true),
            ("walk-reverse", 45, &[Key::S], false),
            ("cross-left", 60, &[Key::A], false),
            ("cross-right", 60, &[Key::D], false),
            ("run-turn", 60, &[Key::W, Key::D], true),
            ("stop", 45, &[], false),
            ("jump", 1, &[Key::Space], false),
            ("land", 90, &[], false),
            ("walk-return", 60, &[Key::S], false),
            ("final-stop", 30, &[], false),
        ];
        let mut held = Vec::new();
        let mut previous = initial.clone();
        let mut limited = Vec::new();
        let mut slope_frames = 0;
        let mut pending = 0;
        let mut pending_valid = true;
        let mut recovered = false;
        let mut maximum_required = 0_f64;
        let mut minimum_residual = f64::INFINITY;
        let mut invalid = Vec::new();
        let mut maximum_travel = 0_f64;
        for (stage, nominal, keys, running) in phases {
            for &key in &held {
                if !keys.contains(&key) {
                    self.engine.input.inject_key(key, ButtonState::Released);
                }
            }
            for &key in keys {
                if !held.contains(&key) {
                    self.engine.input.inject_key(key, ButtonState::Pressed);
                }
            }
            held = keys.to_vec();
            self.select_running_input(running);
            // One documented source-cache eviction exercises real missing-page
            // holds. It does not change controls, transforms or animation data.
            if stage == "cross-left" {
                self.demo.player.as_mut().unwrap().clear_collision();
            }
            let count = if stage == "jump" {
                1
            } else {
                (nominal * display_hz).div_ceil(60)
            };
            for local in 0..count {
                let image = (local == count - 1).then(|| format!("{prefix}-{stage}"));
                let state = self.step_dt(&format!("{prefix}-{stage}"), image.as_deref(), dt)?;
                self.engine
                    .input
                    .inject_key(Key::ShiftLeft, ButtonState::Released);
                let grounding = &state["grounding"];
                let offset = grounding["offset"].as_f64();
                let required = grounding["required_offset"].as_f64();
                let residual = grounding["sample_min_plane_distance"].as_f64();
                let feet = vector(&state, "feet")?;
                let start = vector(&initial, "feet")?;
                maximum_travel = maximum_travel.max((feet[0] - start[0]).hypot(feet[2] - start[2]));
                if state["pending"] == true {
                    pending += 1;
                    let keys = &[
                        "center",
                        "eye",
                        "feet",
                        "velocity",
                        "mode",
                        "placement_feet",
                        "camera_world",
                        "bone_pose_hash",
                        "accepted_frames",
                    ];
                    pending_valid &= subset(&state, keys) == subset(&previous, keys)
                        && grounding["held"] == true
                        && grounding["offset"] == previous["grounding"]["offset"];
                } else {
                    recovered |= previous["pending"] == true && state["ready"] == true;
                    if mode(&state) == "Grounded" {
                        let normal = vector(&state, "ground_normal")?;
                        slope_frames += usize::from(normal[1] < 0.9);
                        maximum_required = maximum_required.max(required.unwrap_or(0.));
                        minimum_residual = minimum_residual.min(residual.unwrap_or(f64::INFINITY));
                        let is_limited = grounding["limited"] == true;
                        let valid = grounding["bound"] == true
                            && grounding["held"] == false
                            && offset
                                .is_some_and(|v| v.is_finite() && (0. ..=0.180_001).contains(&v))
                            && required.is_some_and(|v| v.is_finite() && v >= 0.)
                            && residual.is_some_and(|v| v.is_finite())
                            && required.is_some_and(|v| {
                                if is_limited { v > 0.18 } else { v <= 0.180_001 }
                            })
                            && (!is_limited || offset.is_some_and(|v| (v - 0.18).abs() < 0.000_01))
                            && (is_limited || residual.is_some_and(|v| v >= -0.001));
                        if !valid {
                            invalid.push(json!({"frame":self.frames.len()-1,"stage":stage,"grounding":grounding}));
                        }
                        if is_limited {
                            limited.push(json!({"frame":self.frames.len()-1,"stage":stage,
                            "feet":state["feet"],"normal":state["ground_normal"],"required_offset":required,
                            "offset":offset,"residual":residual,"animation":state["animation"]}));
                        }
                    }
                }
                if mode(&state) == "Stuck"
                    || !state["last_error"].is_null()
                    || !state["collision"]["last_error"].is_null()
                {
                    invalid.push(json!({"frame":self.frames.len()-1,"mode":state["mode"],"error":state["last_error"],"collision_error":state["collision"]["last_error"]}));
                }
                previous = state;
            }
        }
        self.engine.input.release_all_inputs();
        let invariance: Vec<_> = self.frames[first..]
            .iter()
            .map(|frame| &frame["visual_contact_invariance"])
            .collect();
        let invariant = !invariance.is_empty()
            && invariance.iter().all(|row| {
                row["bound"] == true
                    && row["bone_count"].as_u64().is_some_and(|n| n >= 10)
                    && row["controller_unchanged"] == true
                    && row["all_bone_local_trs_unchanged"] == true
                    && row["all_bone_local_trs_finite"] == true
                    && row["actual_mixer_actions_unchanged"] == true
                    && row["wrapper_y_only"] == true
                    && row["pending_visual_held"] == true
            });
        let invariant_observed = json!({"compared_frames":invariance.len(),"failures":invariance.iter().filter(|row|
            row["controller_unchanged"]!=true||row["all_bone_local_trs_unchanged"]!=true||row["all_bone_local_trs_finite"]!=true
                ||row["actual_mixer_actions_unchanged"]!=true||row["wrapper_y_only"]!=true||row["pending_visual_held"]!=true).take(8).collect::<Vec<_>>()});
        let route = &self.frames[first..];
        let jump_pulse = route
            .iter()
            .position(|frame| frame["scenario"] == format!("{prefix}-jump"));
        let takeoff = jump_pulse.and_then(|pulse| {
            route
                .iter()
                .enumerate()
                .skip(pulse)
                .find_map(|(index, frame)| (frame["player"]["jumped"] == true).then_some(index))
        });
        let contact = takeoff.and_then(|jump| {
            route
                .iter()
                .enumerate()
                .skip(jump + 1)
                .find_map(|(index, frame)| (frame["player"]["landed"] == true).then_some(index))
        });
        let airborne = takeoff.zip(contact).is_some_and(|(jump, land)| {
            route[jump..=land]
                .iter()
                .any(|frame| mode(&frame["player"]) == "Airborne")
        });
        let jump_valid = takeoff.is_some()
            && contact.is_some()
            && airborne
            && mode(&previous) == "Grounded"
            && previous["pending"] == false
            && previous["ready"] == true;
        let jump_observed = json!({"space_pulse_frame":jump_pulse.map(|index|first+index),
            "actual_takeoff_frame":takeoff.map(|index|first+index),
            "actual_contact_frame":contact.map(|index|first+index),
            "airborne_between_takeoff_and_contact":airborne,
            "jumped_event_count_after_space":jump_pulse.map(|pulse|route[pulse..].iter().filter(|frame|frame["player"]["jumped"]==true).count()),
            "landed_event_count_after_takeoff":takeoff.map(|jump|route[jump..].iter().filter(|frame|frame["player"]["landed"]==true).count()),
            "takeoff_to_contact_seconds":takeoff.zip(contact).map(|(jump,land)|route[jump+1..=land].iter().map(|frame|frame["display_dt"].as_f64().unwrap_or(0.)).sum::<f64>()),
            "maximum_feet_height_after_takeoff":takeoff.map(|jump|route[jump..contact.map_or(route.len(),|land|land+1)].iter().filter_map(|frame|frame["player"]["feet"][1].as_f64()).fold(f64::NEG_INFINITY,f64::max)),
            "takeoff_feet":takeoff.map(|index|&route[index]["player"]["feet"]),
            "contact_feet":contact.map(|index|&route[index]["player"]["feet"]),
            "final_mode":previous["mode"],"final_ready":previous["ready"],"final_pending":previous["pending"]});
        self.check(&format!("{prefix}-bounded-presentation"),invalid.is_empty()&&slope_frames>10&&maximum_travel>2.,
            json!({"grounded_slope_frames":slope_frames,"maximum_travel_m":maximum_travel,
                "maximum_required_offset_m":maximum_required,"minimum_plane_residual_m":minimum_residual,
                "limited_frames":limited.len(),"limited_samples":limited.iter().take(12).collect::<Vec<_>>(),
                "invalid_frames":invalid.iter().take(12).collect::<Vec<_>>()}),
            "real input reaches walkable slopes; all Ready contact calculations remain finite and wrapper lift stays within 18cm. Limited frames report their residual explicitly and are NOT accepted as sole clearance, per-foot contact or absence of penetration");
        self.check(&format!("{prefix}-render-is-observation-only-for-physics-and-animation"),invariant,
            invariant_observed,
            "around finish_presentation, exported controller state/events, every bound bone local TRS and actual mixer clocks/weights remain exactly equal; only model-wrapper Y and derived world/skin transforms may change");
        self.check(&format!("{prefix}-real-missing-page-hold-and-recovery"),pending>0&&pending_valid&&recovered&&previous["pending"]==false,
            json!({"pending_frames":pending,"strict_exported_pose_and_offset_held":pending_valid,"recovered_ready":recovered}),
            "a source cache eviction yields genuine Pending with frozen exported physical pose, animated pose, camera and visual offset, then resumes through ordinary streaming");
        self.check(&format!("{prefix}-actual-jump-airborne-landing"),jump_valid,jump_observed,
            "after the Space input pulse, a real JUMPED event precedes observable Airborne and a later LANDED event; the route finishes Ready/Grounded. A zero-substep display frame may defer takeoff to the next fixed step; sending Space alone cannot pass");
        self.scenarios.push(json!({"name":prefix,"display_hz":display_hz,"first_frame":first,"last_frame":self.frames.len()-1,
            "initial":compact_state(&initial,true),"final":compact_state(&previous,true),
            "limited_rows":limited,"maximum_required_offset_m":maximum_required,
            "scope":"One initial reset from a source-height estimate, followed exclusively by W/S/A/D, one-frame Shift selection edges, stop and Space. One source-cache eviction exercises actual missing-page behavior. No teleport, force pose, controller mutation, bone changes or animation clock assignment in the route; input harness, not OS input or a naturalness/clearance acceptance."}));
        Ok(())
    }

    fn validate(&mut self) -> myth::Result<()> {
        if std::env::args().any(|arg| arg == "--slope-capture") {
            for hz in [60, 30, 120] {
                self.slope_route("west", 178., 270., hz)?;
                self.slope_route("east", 366., 322., hz)?;
            }
            let exceed: Vec<_> = self.frames.iter().filter(|frame|
                frame["player"]["grounding"]["required_offset"].as_f64().is_some_and(|v|v>0.5)).map(|frame|
                json!({"frame":frame["frame"],"scenario":frame["scenario"],"feet":frame["player"]["feet"],
                    "grounding":frame["player"]["grounding"]})).collect();
            self.check("slope-route-exercises-former-fatal-lift",!exceed.is_empty(),
                json!({"frames_above_old_0_5m_fatal_threshold":exceed.len(),"samples":exceed.iter().take(8).collect::<Vec<_>>()}),
                "the actual input route reaches a finite support-plane requirement above the former 0.5m panic threshold; merely staying on flat bridge ground cannot pass");
            return self.wait_gpu();
        }
        if std::env::args().any(|arg| arg == "--gait-review-capture") {
            self.gait_review()?;
            return self.wait_gpu();
        }
        if std::env::args().any(|arg| arg == "--locomotion-capture") {
            self.shift_toggle_input()?;
            for hz in [60, 30, 120] {
                self.continuous_locomotion(hz)?;
            }
            self.engine.input.release_all_inputs();
            self.isolated_portraits()?;
            return self.wait_gpu();
        }
        if std::env::args().any(|arg| arg == "--experience-capture") {
            self.bridge_seams()?;
            self.bridge_seams_variable_dt()?;
            let state = self.state();
            self.check_character_ready(&state)?;
            self.jump()?;
            self.landing_preview_turn()?;
            self.high_drop("high-drop-30m", 30., false)?;
            self.high_drop("terminal-drop-70m", 70., true)?;
            self.camera_obstruction()?;
            self.engine.input.release_all_inputs();
            return self.wait_gpu();
        }
        self.bridge_traverse()?;
        self.parapet()?;
        self.jump()?;
        self.pending_transaction()?;
        let mature_tree_families: Vec<_> = ["tree-fir-mature-", "tree-broadleaf-"]
            .into_iter()
            .filter(|family| {
                self.engine
                    .scene_manager
                    .active_scene()
                    .is_some_and(|scene| {
                        scene.terrain_instances.iter().any(|(_, instance)| {
                            instance
                                .content_bindings
                                .keys()
                                .any(|slot| slot.starts_with(*family))
                        })
                    })
            })
            .collect();
        let mut obstacle_cases = vec![("rock", None)];
        if mature_tree_families.is_empty() {
            obstacle_cases.push(("tree", None));
        } else {
            obstacle_cases.extend(
                mature_tree_families
                    .into_iter()
                    .map(|family| ("tree", Some(family))),
            );
        }
        for (kind, family) in obstacle_cases {
            let label = family.map_or(kind, |family| family.trim_end_matches('-'));
            if let Err(failure) = self.obstacle(kind, family) {
                self.check(
                    &format!("{label}-obstacle-validation-completed"),
                    false,
                    json!({"required_family":family,"error": failure.to_string()}),
                    "bounded candidate search and complete current-source obstacle validation",
                );
            }
        }
        self.long_frame()?;
        self.high_refresh_walk()?;
        self.engine.input.release_all_inputs();
        self.wait_gpu()
    }
}

/// Run the current player/controller/collision providers with real engine input.
/// The caller retains the same entered Tokio runtime as the normal showcase.
pub fn run_locomotion() -> myth::Result<()> {
    run()
}

pub fn run() -> myth::Result<()> {
    let options = super::options();
    if options.map.is_none() || !options.play {
        return Err(error("--play-capture requires a native --map"));
    }
    let mut engine = Engine::default();
    let gait_review = std::env::args().any(|arg| arg == "--gait-review-capture");
    let (width, height) = if gait_review {
        (1280, 720)
    } else {
        (1600, 900)
    };
    pollster::block_on(engine.init_headless(width, height, None))?;
    let mut demo = Showcase::create(&mut engine);
    demo.options.capture = false;
    demo.options.headless = true;
    demo.player_active = true;
    if demo.player.is_none() {
        return Err(error("play-capture has no player"));
    }
    let mut harness = Harness {
        engine,
        demo,
        frames: vec![],
        screenshots: vec![],
        checks: vec![],
        scenarios: vec![],
        started: Instant::now(),
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| harness.validate()));
    let failure = match result {
        Ok(Ok(())) => None,
        Ok(Err(error)) => Some(error.to_string()),
        Err(panic) => Some(
            panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    panic
                        .downcast_ref::<&str>()
                        .map(|message| (*message).to_owned())
                })
                .unwrap_or_else(|| "validation panicked".into()),
        ),
    };
    let rejected_spawn_evidence: Vec<_> = harness.frames.iter().enumerate()
        .filter(|(_,frame)|frame["player"]["collision"]["spawn_rejected"]==true)
        .map(|(index,frame)| {
            let state=&frame["player"];
            let before=&frame["spawn_rejection_before_update"];
            let controller_unchanged=before["controller"].is_object()
                && subset(state,SPAWN_TRANSACTION_KEYS)==before["controller"];
            let previous_actions=before["actual_animation_actions"].as_array();
            let animation_held=previous_actions.is_some_and(|actions|actions.is_empty()
                || (state["animation_blend"]["held"]==true
                    && state["animation_blend"]["actions"]==before["actual_animation_actions"]));
            let existing_presentation=before["presentation"]["placement_feet"].is_array();
            let presentation_unchanged=!existing_presentation
                || subset(state,&["placement_feet","camera_world"])==before["presentation"];
            let zero_displacement=vector(state,"displacement").is_ok_and(|delta|delta==[0.;3]);
            let no_provider_error=state["last_error"].is_null()&&state["collision"]["last_error"].is_null();
            let recovery=harness.frames.iter().skip(index+1).find(|later| {
                later["scenario"]==frame["scenario"] && later["player"]["spawned"]==true
                    && later["player"]["pending"]==false && later["player"]["ready"]==true
                    && later["player"]["last_error"].is_null()&&later["player"]["collision"]["last_error"].is_null()
            });
            let valid=state["spawned"]==false&&state["pending"]==true&&state["ready"]==false
                && before["spawned"]==false&&controller_unchanged&&zero_displacement
                && state["event_bits"]==0&&state["contacts"]==0&&no_provider_error
                && animation_held&&presentation_unchanged&&recovery.is_some();
            json!({"frame":frame["frame"],"scenario":frame["scenario"],"valid":valid,
                "unspawned_pending":state["spawned"]==false&&state["pending"]==true,
                "observable_reset_controller_transaction_unchanged":controller_unchanged,
                "zero_displacement":zero_displacement,"no_provider_error":no_provider_error,
                "existing_animation_held":animation_held,"existing_presentation_unchanged":presentation_unchanged,
                "rejected_spawns":state["collision"]["rejected_spawns"],
                "before_update_evidence":before,"recovered_candidate_frame":recovery.map(|row|&row["frame"]),
                "scope":"Observable controller fields and any existing evaluated actions/placement/camera are compared with the snapshot captured immediately before the spawn update, including after reset. Private controller accumulator state is not exported or independently observed. Recovery requires a later Ready spawn in this same candidate-search scenario."})
        }).collect();
    if !rejected_spawn_evidence.is_empty() {
        harness.check("occupied-spawn-rejection-holds-and-next-candidate-recovers",
            rejected_spawn_evidence.iter().all(|row|row["valid"]==true),
            json!({"typed_rejected_frames":rejected_spawn_evidence.len(),"frames":rejected_spawn_evidence}),
            "an occupied candidate is a typed rejection, never a provider error: it remains unspawned/pending with zero movement/events, preserves the observable pre-update reset transaction and any existing animated presentation, and a subsequent explicit candidate reset reaches Ready in the same search; genuine provider errors remain globally fatal");
    }
    let collision_errors: Vec<_> = harness
        .frames
        .iter()
        .filter(|frame| !frame["player"]["last_error"].is_null() || !frame["player"]["collision"]["last_error"].is_null())
        .map(|frame| json!({"frame": frame["frame"], "error": frame["player"]["last_error"],"collision_error":frame["player"]["collision"]["last_error"]}))
        .collect();
    harness.check(
        "collision-providers-no-errors",
        collision_errors.is_empty(),
        json!({"error_frames": collision_errors.len(), "samples": collision_errors.iter().take(8).collect::<Vec<_>>()}),
        "no collision error, including safe Pending holds during warmup or recovery",
    );
    let camera_errors: Vec<_> = harness.frames.iter().filter(|frame| {
        !frame["player"]["follow_camera"]["last_error"].is_null()
    }).map(|frame| json!({"frame": frame["frame"], "error": frame["player"]["follow_camera"]["last_error"]})).collect();
    harness.check("camera-providers-no-errors", camera_errors.is_empty(),
        json!({"error_frames": camera_errors.len(), "samples": camera_errors.iter().take(8).collect::<Vec<_>>()}),
        "camera coverage may legitimately be Pending, but no source, query or obstructed-anchor error is hidden");
    let passed = failure.is_none()
        && !harness.checks.is_empty()
        && harness.checks.iter().all(|check| check["passed"] == true);
    let locomotion = std::env::args().any(|arg| arg == "--locomotion-capture");
    let slope = std::env::args().any(|arg| arg == "--slope-capture");
    let output = harness.demo.options.output.join(if gait_review {
        "gait-review.json"
    } else if locomotion {
        "locomotion-validation.json"
    } else if slope {
        "slope-validation.json"
    } else {
        "play-validation.json"
    });
    let experience = std::env::args().any(|arg| arg == "--experience-capture");
    let map_migration = harness.demo.map_migration.clone();
    let graphics = harness.demo.graphics.snapshot(&harness.engine);
    let scope = if slope {
        "Two natural valley slopes, each at 60/30/120Hz. One initial source-height spawn estimate, ordinary W/S/A/D and Shift-toggle walk/run, turning/stopping and Space jump/landing. One documented real source-cache eviction per route proves Pending hold/recovery. Exact exported controller/events, every bound bone local TRS and actual action clocks/weights are compared immediately before and after normal finish_presentation. Finite whole-model lift is limited to 18cm; larger local-plane requirements and unresolved negative residuals are explicitly recorded and are not accepted as per-foot contact or absence of terrain penetration. Source-plane approximation stability only, not naturalness, full foot IK, OS/manual operation or an FPS benchmark. Original map remains unchanged; known Cedar bridge-clearance migration is reported separately."
    } else if gait_review {
        "Continuous native idle/walk/run/walk/stop footage at 60Hz simulation with 30fps engine readbacks. No jump or landing animation acceptance. Human visual review and an independent source/export pose audit are required; collision and pose-change checks cannot establish naturalness. Not OS input or an FPS benchmark."
    } else if locomotion {
        "Three uninterrupted walk/run/walk/stop/rapid-Shift-reversals/moving-jump/landing-resume/stop routes at 60, 30 and 120 Hz. Each route resets only before its initial settle and preserves held key states throughout adjacent phases. Actual steady feet travel/time and velocity are checked against configured speeds, and actual dominant gait clock advances including wraps are compared with travel divided by unchanged source stride; tuned ground playback is distinct from native 1x air timing. Two rapid Shift on/off rounds interrupt unfinished blends; actual enabled mixer action contributions are summed independently of the presentation's mirror weights. Physical travel, jump/contact and continued movement are checked independently of requested clip names. Actual evaluated named joint world positions and local quaternions are sampled after rendering; loose delta limits detect broken poses, not naturalness. Real dominant gait loop boundaries and foot/toe joint trajectories are recorded. Foot joint origins are not verified sole contact markers, so this report makes no foot locking or foot-slide threshold claim. Selected raw GPU screenshots require visual review. This is not an FPS benchmark, OS/manual input playtest, complete gameplay acceptance or an independent validation of the collision algorithm. The original map remains unchanged; any known Cedar bridge-clearance derivation is recorded separately."
    } else if experience {
        "Six fixed-step bridge-entrance idle positions; two alternating 100ms/120Hz idle sequences with actual HF loads/cancellations; profile-driven imported rig counts; jump timing and animated takeoff/airborne/landing phases; real 30m drop and 70m terminal-speed drop; current-source sphere-boom arch obstruction, immediate contraction, damped release and strict independent camera-page hold/recovery. Camera probes isolate view updates and do not advance player motion. Actual raw GPU screenshots. Original map remains unchanged; recognized original Cedar terrain may be replaced only in memory by the recorded derived bridge-clearance cache. This is not an FPS benchmark, swimming, complete gameplay acceptance or OS/manual input playtest."
    } else {
        "Bridge traversal, masonry parapet blocking, jumping, real missing-page transaction recovery, selected source-triangle rock and mature fir/broadleaf trunk contact/slide resolution when those families are bound by the map (legacy maps retain explicit trunk-box clearance), a legal 100 ms sprint display frame and 120 Hz ordinary walking across zero-substep display updates. Source triangle checks replay recorded capsule poses with the canonical collision query to validate adapter registration/placement, not the underlying algorithm independently; mature trunks are approached using their actual 0.5..1.5m bark cross-section. Required bound families without a reachable current source fail explicitly. Original map unchanged; any known Cedar bridge-clearance derivation is recorded separately. Selected raw GPU screenshots; all simulation steps and display deltas recorded. This is not a performance baseline, complete gameplay acceptance or an OS/manual playtest."
    };
    std::fs::write(&output, serde_json::to_vec_pretty(&json!({
        "name": if slope { "Cedar Crossing slope presentation safety validation" } else if gait_review { "Cedar Crossing native gait visual review" } else if locomotion { "Cedar Crossing continuous character locomotion validation" } else if experience { "Cedar Crossing character experience validation" } else { "Cedar Crossing grounded character validation" },
        "map": harness.demo.options.map,
        "map_migration": map_migration,
        "graphics": graphics,
        "character": harness.demo.options.character,
        "headless": true,
        "input_source": "Myth Input::inject_key -> Showcase::update -> Player -> shared WalkControls and current collision providers; no OS input automation",
        "scope": scope,
        "fixed_dt": (!locomotion&&!slope).then_some(DT),
        "display_rates_hz": (locomotion||slope).then_some([60, 30, 120]),
        "physics_fixed_dt": DT,
        "passed": passed,
        "visual_quality_accepted": false,
        "failure": failure,
        "checks": harness.checks,
        "scenarios": harness.scenarios,
        "screenshots": harness.screenshots,
        "frames": harness.frames,
    })).map_err(error)?).map_err(error)?;
    println!("Character validation: {}", output.display());
    if !passed {
        return Err(error(format!(
            "one or more player checks failed; see {}",
            output.display()
        )));
    }
    Ok(())
}
