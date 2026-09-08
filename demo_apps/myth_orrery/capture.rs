//! Scene adapter for the shared `hero_capture` renderer.
//! Keep camera, materials and lighting in the same rig as the interactive app.

#[path = "../../examples/support/myth_orrery.rs"]
mod rig;

use myth::prelude::*;
use rig::{OrreryRig, VisualPreset};
use std::time::{Duration, Instant};

pub const SOURCE_FILES: &[&str] = &[
    "demo_apps/myth_orrery/capture.rs",
    "examples/support/myth_orrery.rs",
];
pub const ASSET_FILES: &[&str] = &[rig::MODEL_FILE, rig::ENV_FILE];

/// Load and pose this scene, returning the duration of its repeatable motion.
pub fn prepare(
    engine: &mut Engine,
    assets: &std::path::Path,
    aspect: f32,
    preset: &str,
    transparent: bool,
    time: f32,
    timeout: f32,
) -> Result<f32, Box<dyn std::error::Error>> {
    let preset = match preset {
        "cinematic" | "0" => VisualPreset::from_index(0),
        "studio" | "1" => VisualPreset::from_index(1),
        "daylight" | "2" => VisualPreset::from_index(2),
        _ => return Err(format!("Unknown Myth Orrery preset: {preset}").into()),
    };
    let environment = engine.assets.load_hdr_texture(assets.join(rig::ENV_FILE));
    let model = engine.assets.load_gltf(assets.join(rig::MODEL_FILE));
    {
        let scene = engine.scene_manager.create_active();
        let rig = OrreryRig::new(scene, environment, aspect, false);
        rig.apply(scene, preset, transparent);
    }
    let started = Instant::now();
    let prefab = loop {
        engine.update(0.0);
        if let Some(error) = engine.assets.prefabs.get_error(model) {
            return Err(format!("Orrery model failed to load: {error}").into());
        }
        if let Some(error) = engine.assets.textures.get_error(environment) {
            return Err(format!("Studio HDR failed to load: {error}").into());
        }
        if let Some(prefab) = engine.assets.prefabs.get(model)
            && engine.assets.textures.is_loaded(environment)
        {
            break prefab;
        }
        if started.elapsed().as_secs_f32() > timeout {
            return Err(format!("Asset loading timed out after {timeout} seconds").into());
        }
        std::thread::sleep(Duration::from_millis(4));
    };
    let scene = engine
        .scene_manager
        .active_scene_mut()
        .ok_or("Missing capture scene")?;
    let root = scene.instantiate(&prefab);
    scene.update_subtree(root);
    let name = rig::play_animation(scene, root).ok_or("Orrery model contains no animation")?;
    let mixer = scene
        .animation_mixers
        .get_mut(root)
        .ok_or("Missing animation mixer")?;
    let duration = mixer
        .get_action(&name)
        .ok_or("Missing animation action")?
        .clip()
        .duration;
    if !duration.is_finite() || duration <= 0.0 {
        return Err("Orrery animation has no finite duration".into());
    }
    if let Some(action) = mixer.action(&name) {
        action.set_time(time.rem_euclid(duration));
    }
    println!("Animation: {name}, duration: {duration:.3}s");
    Ok(duration)
}
