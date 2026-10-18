//! Bounded character validation through the real showcase input/update path.
//! Input is injected into Myth, rather than sent to the operating system.

use std::{
    collections::BTreeSet,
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
        self.demo.update(&mut self.engine, dt);
        self.engine.update(dt);
        self.finish_frame(scenario, image_name, dt)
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
        self.demo.render_frame(&mut self.engine);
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
        images: &[(usize, &str)],
    ) -> myth::Result<Vec<Value>> {
        self.engine.input.release_all_inputs();
        for &key in keys {
            self.engine.input.inject_key(key, ButtonState::Pressed);
        }
        let mut states = Vec::with_capacity(count);
        for frame in 0..count {
            let image = images
                .iter()
                .find(|(index, _)| *index == frame)
                .map(|(_, name)| *name);
            states.push(self.step(scenario, image)?);
        }
        for &key in keys {
            self.engine.input.inject_key(key, ButtonState::Released);
        }
        Ok(states)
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
            &[(300, "walking-approach"), (599, "walking-on-deck")],
        )?;
        states.extend(self.frames(
            "bridge-run",
            700,
            &[Key::W, Key::ShiftLeft],
            &[(200, "running-bridge-center"), (699, "running-east-bank")],
        )?);
        states.extend(self.frames("bridge-stop", 60, &[], &[(59, "stopped-east-bank")])?);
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
        let mut states = self.frames("jump-press", 1, &[Key::Space], &[(0, "jump-start")])?;
        states.extend(self.frames(
            "jump-release",
            180,
            &[],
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
            &[(0, "pending-input")],
        )?;
        states.extend(self.frames(
            "pending-recovery",
            240,
            &[],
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

    fn source_rock(&self, target: &Value) -> myth::Result<TriangleMeshCollider> {
        let slot = target["prototype_slot"]
            .as_str()
            .ok_or_else(|| error("missing rock prototype slot"))?;
        let scene = self.engine.scene_manager.active_scene().unwrap();
        let binding = scene
            .terrain_instances
            .iter()
            .find_map(|(_, instance)| instance.content_bindings.get(slot))
            .ok_or_else(|| error("rock target is not bound to the map"))?;
        let geometry = self
            .engine
            .assets
            .geometries
            .get(binding.geometry)
            .ok_or_else(|| error("rock source geometry unavailable"))?;
        let positions = geometry
            .get_attribute("position")
            .ok_or_else(|| error("rock source has no positions"))?;
        if geometry.topology != wgpu::PrimitiveTopology::TriangleList
            || geometry.has_morph_targets()
            || positions.format != wgpu::VertexFormat::Float32x3
        {
            return Err(error("unsupported rock source geometry"));
        }
        let world = object_matrix(target)?;
        let indices = geometry.index_attribute();
        let count = indices.map_or(positions.count, |indices| indices.count);
        let start = geometry.draw_range.start.min(count);
        let end = geometry.draw_range.end.min(count);
        if (end - start) % 3 != 0 || (end - start) / 3 > 8192 {
            return Err(error("rock verification triangle budget exceeded"));
        }
        let point = |element: u32| -> myth::Result<Vec3> {
            let vertex = if let Some(indices) = indices {
                let data = indices
                    .data
                    .as_ref()
                    .ok_or_else(|| error("rock indices lack CPU data"))?;
                let width = match indices.format {
                    wgpu::IndexFormat::Uint16 => 2,
                    wgpu::IndexFormat::Uint32 => 4,
                };
                let offset = element as usize * width;
                let bytes = data
                    .get(offset..offset + width)
                    .ok_or_else(|| error("rock index out of range"))?;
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
                .ok_or_else(|| error("rock source vertex unavailable"))?;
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
        TriangleMeshCollider::new(triangles).map_err(error)
    }

    fn obstacle_spawn(&mut self, kind: &str, eye: Vec3, target: Vec3) -> myth::Result<Value> {
        self.engine.input.release_all_inputs();
        self.demo
            .player
            .as_mut()
            .unwrap()
            .reset(&self.engine, eye, target)?;
        let mut stable = 0;
        for _ in 0..360 {
            let state = self.step(&format!("{kind}-candidate-spawn"), None)?;
            if !state["last_error"].is_null() {
                return Err(error(format!(
                    "{kind} candidate provider error: {}",
                    state["last_error"]
                )));
            }
            let ready =
                state["ready"] == true && state["pending"] == false && mode(&state) == "Grounded";
            stable = if ready { stable + 1 } else { 0 };
            if stable >= 12 {
                return self.step(
                    &format!("{kind}-candidate-spawn"),
                    Some(if kind == "rock" {
                        "rock-spawn"
                    } else {
                        "trunk-spawn"
                    }),
                );
            }
        }
        Err(error(format!(
            "{kind} candidate spawn never obtained complete collision coverage"
        )))
    }

    fn obstacle(&mut self, kind: &str) -> myth::Result<()> {
        self.reset(
            &format!("{kind}-target-discovery"),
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
            target["kind"] == kind && target["ready"] == true && target["current"] == true
        });
        let road = Vec3::new(240., 0., 216.);
        let score = |target: &Value| -> f64 {
            let center = vector(target, "center").unwrap_or([f64::INFINITY; 3]);
            let low = vector(target, "min").unwrap_or([0.; 3]);
            let high = vector(target, "max").unwrap_or([0.; 3]);
            (center[0] - 240.).hypot(center[2] - 216.) + (high[1] - low[1] - 2.).abs() * 3.
        };
        targets.sort_by(|a, b| score(a).total_cmp(&score(b)));
        let available = targets.len();
        self.scenarios.push(json!({"name": format!("{kind}-current-source-candidates"), "available": available, "sample": targets.iter().take(8).collect::<Vec<_>>(), "maximum_spawn_attempts": 4}));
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
                height > 0.8
                    && height < 9.
                    && width < 9.
                    && center[1] < 40.
                    && !((center[2] - 216.).abs() < 7. && (230.0..315.0).contains(&center[0]))
            })
            .take(4)
        {
            let low = vec3(&target, "min")?;
            let high = vec3(&target, "max")?;
            let center = vec3(&target, "center")?;
            let world = object_matrix(&target)?;
            let toward_road =
                Vec3::new(road.x - center.x, 0., road.z - center.z).normalize_or_zero();
            let (aim, outward, extent) = if kind == "tree" {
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
                high.y + 4.,
                aim.z + outward.z * stand_off,
            );
            let look = Vec3::new(aim.x, eye.y, aim.z);
            let initial = match self.obstacle_spawn(kind, eye, look) {
                Ok(state) => state,
                Err(failure) => {
                    attempts.push(json!({"source": target, "spawn_eye": eye.to_array(), "failure": failure.to_string()}));
                    self.scenarios.push(json!({"name": format!("{kind}-obstacle-search"), "available_current_targets": available, "attempts": attempts}));
                    return Err(failure);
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
            let collider = if kind == "rock" {
                Some(self.source_rock(&target)?)
            } else {
                None
            };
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
                    hit.distance > 0.2 && hit.distance < 6. && hit.normal.y.abs() < 0.65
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
            selected = Some((target, initial, direction, aim, collider));
            break;
        }
        let Some((target, initial, direction, aim, collider)) = selected else {
            self.check(
                &format!("{kind}-reachable-source-selected"),
                false,
                json!({"available_current_targets": available, "attempts": attempts.len()}),
                "select a current, reachable obstacle through finite normal spawn transactions",
            );
            self.scenarios.push(json!({"name": format!("{kind}-obstacle-search"), "available_current_targets": available, "attempts": attempts}));
            return Ok(());
        };
        let motion_trace_start = self.frames.len();
        let states = self.frames(
            &format!("{kind}-obstacle-walk"),
            180,
            &[Key::W],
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
                self.frames[motion_trace_start + index]["rock_source_probe"] = json!({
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
            let slid_around = source_slide_frames > 0
                && source_slide_lateral_travel > 0.3
                && maximum_lateral > 0.3;
            let safe = overlap_frames == 0
                && mode(final_state) == "Grounded"
                && states
                    .iter()
                    .all(|state| mode(state) != "Stuck" && state["last_error"].is_null());
            let stopped_at_source = blocked && near;
            let details = json!({
                "resolution": if slid_around { "source-confirmed sliding around irregular rock" } else if stopped_at_source { "stopped at selected rock surface" } else { "unverified" },
                "source_contact_frames": source_contact_frames,
                "source_slide_frames": source_slide_frames,
                "lateral_travel_during_source_sliding_m": source_slide_lateral_travel,
                "maximum_lateral_offset_m": maximum_lateral,
                "source_overlap_frames": overlap_frames,
                "maximum_surface_overlap_m": maximum_overlap,
                "unconstrained_intended_travel_m": 9.,
                "maximum_progress_m": maximum_progress,
                "final_progress_m": final_progress,
                "target_center_plane_m": center_plane,
                "last_30_frames_horizontal_travel_m": tail_travel,
                "final_source_cast": hit.map(|hit| json!({"distance_m": hit.distance, "normal": hit.normal.to_array(), "center": hit.center.to_array()})),
                "source_triangles": collider.triangle_count(),
                "acceptance": "stopping or source-confirmed sliding is valid; a character that safely slides around a curved rock need not remain in final contact or behind its centre plane",
            });
            self.check("rock-source-resolves-walking", safe && source_contact_frames > 0 && (stopped_at_source || slid_around), details.clone(), "actual input movement stops at the selected source or records SLID with >0.3 m lateral travel while that same source surface is near; no penetration or Stuck/provider error");
            self.check("rock-exact-source-surface-clearance", overlap_frames == 0 && source_contact_frames > 0, details.clone(), "selected-source casts observe actual blocking contact during the path and every recorded capsule remains clear of the true source triangle surface");
            details
        } else {
            self.check(&format!("{kind}-source-blocks-walking"), blocked, json!({"contacts": contacts, "unconstrained_intended_travel_m": 9., "maximum_progress_m": maximum_progress, "final_progress_m": final_progress, "target_center_plane_m": center_plane, "last_30_frames_horizontal_travel_m": tail_travel}), "actual input-driven advance approaches the chosen source, is blocked before its centre, and settles without Stuck/provider errors");
            let final_distance = trunk_distance(&target, final_state)?;
            let details = json!({"physical_capsule_radius_m": shape.radius, "minimum_axis_segment_to_obb_m": minimum_trunk_distance, "final_axis_segment_to_obb_m": final_distance});
            self.check("trunk-independent-obb-clearance", minimum_trunk_distance >= f64::from(shape.radius) - 0.02 && final_distance <= f64::from(shape.radius) + 0.12, details.clone(), "independent segment-to-OBB distance preserves capsule radius and ends within contact clearance of the explicit trunk proxy");
            details
        };
        self.scenarios.push(json!({"name": format!("{kind}-obstacle"), "source": target, "available_current_targets": available, "search_attempts": attempts, "initial": compact_state(&initial, true), "final": compact_state(final_state, true), "verification": verification, "oracle_scope": if kind == "rock" { "same canonical CharacterCollisionQuery applied to selected original triangles verifies adapter registration and placement; not an independent proof of the core collision algorithm" } else { "independent analytic vertical-capsule axis segment to transformed trunk-box distance; leaves and branches are not colliders" }}));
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
        self.engine
            .input
            .inject_key(Key::ShiftLeft, ButtonState::Pressed);
        let mut attempts = Vec::new();
        let mut pending_frames = 0;
        let mut pending_unchanged = true;
        let mut resolved = None;
        for attempt in 0..120 {
            // One legal 100 ms display frame requests six ordinary fixed
            // steps. Pending retries retain that same command and frame delta;
            // stop immediately after the first accepted transaction.
            let state = self.step_dt("long-frame-sprint", Some("long-frame"), 0.1)?;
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
        for frame in 0..240 {
            let image = if previous_landed && !landing_capture {
                landing_capture = true;
                Some(format!("{label}-landing"))
            } else if frame == 45 {
                Some(format!("{label}-airborne"))
            } else if frame == 239 {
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
        self.scenarios.push(json!({
            "name": label, "initial": compact_state(&initial, true), "final": compact_state(final_state, true),
            "display_frames": 240, "initial_eye_height_m": eye_height,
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

    fn validate(&mut self) -> myth::Result<()> {
        if std::env::args().any(|arg| arg == "--experience-capture") {
            self.bridge_seams()?;
            self.bridge_seams_variable_dt()?;
            let state = self.state();
            self.check_character_ready(&state)?;
            self.jump()?;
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
        for kind in ["rock", "tree"] {
            if let Err(failure) = self.obstacle(kind) {
                self.check(
                    &format!("{kind}-obstacle-validation-completed"),
                    false,
                    json!({"error": failure.to_string()}),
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
pub fn run() -> myth::Result<()> {
    let options = super::options();
    if options.map.is_none() || !options.play {
        return Err(error("--play-capture requires a native --map"));
    }
    let mut engine = Engine::default();
    pollster::block_on(engine.init_headless(1600, 900, None))?;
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
    let collision_errors: Vec<_> = harness
        .frames
        .iter()
        .filter(|frame| !frame["player"]["last_error"].is_null())
        .map(|frame| json!({"frame": frame["frame"], "error": frame["player"]["last_error"]}))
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
    let output = harness.demo.options.output.join("play-validation.json");
    let experience = std::env::args().any(|arg| arg == "--experience-capture");
    let map_migration = harness.demo.map_migration.clone();
    let graphics = harness.demo.graphics.snapshot(&harness.engine);
    let scope = if experience {
        "Six fixed-step bridge-entrance idle positions; two alternating 100ms/120Hz idle sequences with actual HF loads/cancellations; profile-driven imported rig counts; jump timing and animated takeoff/airborne/landing phases; real 30m drop and 70m terminal-speed drop; current-source sphere-boom arch obstruction, immediate contraction, damped release and strict independent camera-page hold/recovery. Camera probes isolate view updates and do not advance player motion. Actual raw GPU screenshots. Original map remains unchanged; recognized original Cedar terrain may be replaced only in memory by the recorded derived bridge-clearance cache. This is not an FPS benchmark, swimming, complete gameplay acceptance or OS/manual input playtest."
    } else {
        "Bridge traversal, masonry parapet blocking, jumping, real missing-page transaction recovery, selected source-triangle rock contact/slide resolution, explicit trunk-box clearance, a legal 100 ms sprint display frame and 120 Hz ordinary walking across zero-substep display updates. Rock checks replay recorded capsule poses with the canonical collision query to validate adapter registration/placement, not the underlying algorithm independently. Original map unchanged; any known Cedar bridge-clearance derivation is recorded separately. Selected raw GPU screenshots; all simulation steps and display deltas recorded. This is not a performance baseline, complete gameplay acceptance or an OS/manual playtest."
    };
    std::fs::write(&output, serde_json::to_vec_pretty(&json!({
        "name": if experience { "Cedar Crossing character experience validation" } else { "Cedar Crossing grounded character validation" },
        "map": harness.demo.options.map,
        "map_migration": map_migration,
        "graphics": graphics,
        "character": harness.demo.options.character,
        "headless": true,
        "input_source": "Myth Input::inject_key -> Showcase::update -> Player -> shared WalkControls and current collision providers; no OS input automation",
        "scope": scope,
        "fixed_dt": DT,
        "passed": passed,
        "failure": failure,
        "checks": harness.checks,
        "scenarios": harness.scenarios,
        "screenshots": harness.screenshots,
        "frames": harness.frames,
    })).map_err(error)?).map_err(error)?;
    println!("Character validation: {}", output.display());
    if !passed {
        return Err(error(
            "one or more player checks failed; see play-validation.json",
        ));
    }
    Ok(())
}
