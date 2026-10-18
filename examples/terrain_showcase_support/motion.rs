//! Deterministic camera movement through the showcase's real input/update path.
//! This is a headless input harness, not OS keyboard or mouse automation.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    time::{Duration, Instant},
};

use myth::{
    prelude::*,
    render::core::FrameReadbackPixelFormat,
    resources::{ButtonState, Key},
    terrain::content::ContentKind,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::Showcase;

const DT: f32 = 1. / 60.;
const FRAMES_PER_LEG: usize = 90;
const LEGS: [(&str, Key); 4] = [("W", Key::W), ("D", Key::D), ("S", Key::S), ("A", Key::A)];

#[derive(Default)]
struct Visible {
    groups: BTreeMap<String, BTreeSet<String>>,
    positions: BTreeMap<String, [f32; 3]>,
    current: BTreeMap<String, usize>,
}

fn kind_name(kind: ContentKind) -> &'static str {
    match kind {
        ContentKind::Grass => "grass",
        ContentKind::Rock => "rock",
        ContentKind::Tree => "tree",
    }
}

fn visible(engine: &Engine) -> Visible {
    let mut result = Visible::default();
    let scene = engine.scene_manager.active_scene().unwrap();
    for object in engine.renderer.terrain_content_visible_objects() {
        let group = format!("{}:{}", kind_name(object.kind), object.namespace);
        let identity = format!(
            "{}/{}/{}",
            object.instance_id, object.namespace, object.object_id
        );
        result
            .groups
            .entry(group.clone())
            .or_default()
            .insert(identity.clone());
        result.positions.insert(identity, object.position);
        if object.is_current(scene, &engine.assets) {
            *result.current.entry(group).or_default() += 1;
        }
    }
    result
}

fn identities(current: &Visible, previous: &Visible) -> Value {
    let groups: BTreeSet<_> = current
        .groups
        .keys()
        .chain(previous.groups.keys())
        .collect();
    let empty = BTreeSet::new();
    let rows: Vec<_> = groups
        .into_iter()
        .map(|group| {
            let now = current.groups.get(group).unwrap_or(&empty);
            let before = previous.groups.get(group).unwrap_or(&empty);
            let mut digest = Sha256::new();
            for id in now {
                digest.update((id.len() as u64).to_le_bytes());
                digest.update(id.as_bytes());
            }
            json!({
                "group": group,
                "count": now.len(),
                "current_count": current.current.get(group).copied().unwrap_or(0),
                "retained": now.intersection(before).count(),
                "added": now.difference(before).count(),
                "removed": before.difference(now).count(),
                "ordered_ids_sha256": format!("{:x}", digest.finalize()),
                "sample_ids": now.iter().take(4).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!(rows)
}

fn wait_gpu(engine: &Engine) -> myth::Result<()> {
    engine
        .renderer
        .device()
        .unwrap()
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| myth::Error::General(format!("motion capture GPU wait: {error}")))?;
    Ok(())
}

fn pose(engine: &Engine, demo: &Showcase) -> Value {
    let scene = engine.scene_manager.active_scene().unwrap();
    let transform = scene.world_transform(demo.camera).unwrap();
    json!({
        "eye": Vec3::from(transform.translation).to_array(),
        "forward": transform.transform_vector3(Vec3::NEG_Z).normalize().to_array(),
        "up": transform.transform_vector3(Vec3::Y).normalize().to_array(),
        "world_matrix": transform.to_cols_array(),
        "world_origin_epoch": scene.world_origin().epoch,
    })
}

fn error(error: impl std::fmt::Display) -> myth::Error {
    myth::Error::General(format!("motion capture: {error}"))
}

/// Run a bounded WASD loop using the map loader and normal showcase frame path.
///
/// Keep the caller's entered Tokio runtime alive, as in the regular example.
/// Every motion frame has an unmodified engine readback available, so a newly
/// detected empty stream can save the exact affected frame. Periodic and
/// anomalous frames are retained as PNGs; all frames have statistics in JSON.
pub fn run() -> myth::Result<()> {
    let options = super::options();
    if options.map.is_none() || options.export_map.is_some() {
        return Err(error(
            "--motion-capture requires --map and cannot export a map",
        ));
    }
    let mut engine = Engine::default();
    pollster::block_on(engine.init_headless(1600, 900, None))?;
    let mut demo = Showcase::create(&mut engine);
    demo.options.capture = false;
    demo.options.headless = true;
    engine.input.release_all_inputs();

    let warmup_start = Instant::now();
    let mut warmup_frames = 0_u64;
    loop {
        demo.update(&mut engine, DT);
        engine.update(DT);
        demo.render_frame(&mut engine);
        warmup_frames += 1;
        if warmup_frames.is_multiple_of(3) {
            wait_gpu(&engine)?;
        }
        if demo.settled > 120 && warmup_start.elapsed() > Duration::from_secs(3) {
            break;
        }
        if warmup_start.elapsed() > Duration::from_secs(300) {
            return Err(error(
                "all three terrain streams failed to settle during warmup",
            ));
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    wait_gpu(&engine)?;
    let baseline = visible(&engine);
    let mut previous = visible(&engine);
    let mut previous_epoch = engine
        .scene_manager
        .active_scene()
        .unwrap()
        .world_origin()
        .epoch;
    let mut known_positions = baseline.positions.clone();
    let warmup = json!({
        "frames": warmup_frames,
        "wall_seconds": warmup_start.elapsed().as_secs_f64(),
        "pose": pose(&engine, &demo),
        "terrain": engine.renderer.terrain_stats(),
        "content": engine.renderer.terrain_content_stats(),
        "linear": engine.renderer.terrain_linear_stats(),
        "visible": identities(&baseline, &Visible::default()),
    });

    let start = Instant::now();
    let mut frames = Vec::new();
    let mut anomalies = Vec::new();
    let mut images = Vec::new();
    for (leg, (name, key)) in LEGS.into_iter().enumerate() {
        engine.input.inject_key(key, ButtonState::Pressed);
        for leg_frame in 0..FRAMES_PER_LEG {
            let frame = leg * FRAMES_PER_LEG + leg_frame;
            // Engine::update clears transient edges after scene logic; held
            // keys remain pressed across frames until the matching release.
            demo.update(&mut engine, DT);
            engine.update(DT);
            let request = engine.request_frame_readback().map_err(error)?;
            demo.render_frame(&mut engine);
            wait_gpu(&engine)?;
            engine.poll_device();

            let content = engine.renderer.terrain_content_stats();
            let terrain = engine.renderer.terrain_stats();
            let linear = engine.renderer.terrain_linear_stats();
            let current = visible(&engine);
            let resident_pages: usize =
                content.residency.iter().map(|row| row.resident_pages).sum();
            let missing_groups: Vec<_> = baseline
                .groups
                .iter()
                .filter(|(group, initial)| {
                    resident_pages > 0
                        && !initial.is_empty()
                        && current.groups.get(*group).is_none_or(BTreeSet::is_empty)
                })
                .map(|(group, _)| group.clone())
                .collect();
            let epoch = engine
                .scene_manager
                .active_scene()
                .unwrap()
                .world_origin()
                .epoch;
            let mut changed_positions = Vec::new();
            if epoch != previous_epoch {
                known_positions.clear();
            }
            for (id, position) in &current.positions {
                if let Some(before) = known_positions.get(id)
                    && Vec3::from_array(*before).distance(Vec3::from_array(*position)) > 0.000_1
                {
                    changed_positions.push(id.clone());
                }
                known_positions.insert(id.clone(), *position);
            }
            let anomalous = !missing_groups.is_empty() || !changed_positions.is_empty();
            if anomalous {
                anomalies.push(json!({
                    "frame": frame,
                    "missing_groups": missing_groups,
                    "changed_position_count": changed_positions.len(),
                    "changed_position_sample": changed_positions.iter().take(4).collect::<Vec<_>>(),
                }));
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut readback = loop {
                if let Some(image) = engine.try_take_frame_readback(request).map_err(error)? {
                    break image;
                }
                if Instant::now() >= deadline {
                    return Err(error("submitted motion frame readback did not complete"));
                }
                engine.poll_device();
                std::thread::sleep(Duration::from_millis(1));
            };
            let image = if frame.is_multiple_of(15)
                || frame + 1 == LEGS.len() * FRAMES_PER_LEG
                || anomalous
            {
                if readback.pixel_format == FrameReadbackPixelFormat::Bgra8 {
                    for pixel in readback.pixels.chunks_exact_mut(4) {
                        pixel.swap(0, 2);
                    }
                }
                let filename = format!("motion-{frame:05}.png");
                image::save_buffer(
                    demo.options.output.join(&filename),
                    &readback.pixels,
                    readback.width,
                    readback.height,
                    image::ColorType::Rgba8,
                )
                .map_err(error)?;
                images.push(json!({"frame": frame, "file": filename, "size": [readback.width, readback.height]}));
                Some(filename)
            } else {
                None
            };
            frames.push(json!({
                "frame": frame,
                "renderer_submission": demo.submitted_frames,
                "leg": name,
                "leg_frame": leg_frame,
                "simulation_seconds": (frame + 1) as f64 * f64::from(DT),
                "wall_seconds": start.elapsed().as_secs_f64(),
                "pose": pose(&engine, &demo),
                "terrain": terrain,
                "content": content,
                "linear": linear,
                "visible": identities(&current, &previous),
                "missing_groups": missing_groups,
                "changed_position_count": changed_positions.len(),
                "image": image,
            }));
            previous = current;
            previous_epoch = epoch;
            std::thread::sleep(Duration::from_millis(2));
        }
        engine.input.inject_key(key, ButtonState::Released);
    }
    engine.input.release_all_inputs();
    let passed = anomalies.is_empty();
    let output = demo.options.output.join("showcase-motion.json");
    std::fs::write(
        &output,
        serde_json::to_vec_pretty(&json!({
            "name": "Cedar Crossing WASD continuity capture",
            "map": demo.options.map,
            "headless": true,
            "input_source": "Engine Input::inject_key; same Showcase update path as interactive WASD; no OS input automation",
            "scope": "Bounded 27 m per-leg loop at the authored camera; frame readback synchronizes the GPU. Residency/identity continuity evidence, not a performance benchmark or manual playtest.",
            "fixed_dt": DT,
            "frames_per_leg": FRAMES_PER_LEG,
            "sequence": ["W", "D", "S", "A"],
            "warmup": warmup,
            "frames": frames,
            "images": images,
            "anomalies": anomalies,
            "passed": passed,
        }))
        .map_err(error)?,
    )
    .map_err(error)?;
    println!("Motion capture: {}", Path::new(&output).display());
    if !passed {
        return Err(error(
            "stream/identity continuity anomaly; see showcase-motion.json",
        ));
    }
    Ok(())
}
