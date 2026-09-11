//! Headless adapter for Lantern Court; uses the exact same real lights as the app.
#[path = "rig.rs"]
mod rig;

use myth::prelude::*;
use rig::{CourtMaterials, CourtRig, VisualPreset};
use std::time::{Duration, Instant};

pub const SOURCE_FILES: &[&str] = &[
    "demo_apps/showcase/scenes/lantern_court/capture.rs",
    "demo_apps/showcase/scenes/lantern_court/rig.rs",
];
pub const ASSET_FILES: &[&str] = &[rig::MODEL_FILE, rig::ENV_FILE];

pub fn prepare(
    engine: &mut Engine,
    assets: &std::path::Path,
    aspect: f32,
    preset: &str,
    transparent: bool,
    time: f32,
    timeout: f32,
) -> Result<crate::CaptureScene, Box<dyn std::error::Error>> {
    let preset = match preset {
        "night" => VisualPreset::from_index(0),
        "dawn" => VisualPreset::from_index(1),
        _ => return Err(format!("Unknown Lantern Court preset: {preset}").into()),
    };
    let materials = CourtMaterials::new(engine);
    let environment = engine.assets.load_hdr_texture(assets.join(rig::ENV_FILE));
    let model = engine.assets.load_gltf(assets.join(rig::MODEL_FILE));
    let mut rig = {
        let scene = engine.scene_manager.create_active();
        let rig = CourtRig::new(scene, environment, aspect, false, materials);
        rig.apply(scene, preset, transparent);
        rig
    };
    let started = Instant::now();
    let prefab = loop {
        engine.update(0.0);
        if let Some(error) = engine.assets.prefabs.get_error(model) {
            return Err(format!("Lantern Court model failed to load: {error}").into());
        }
        if let Some(error) = engine.assets.textures.get_error(environment) {
            return Err(format!("Court HDR failed to load: {error}").into());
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
    rig.bind(scene)?;
    rig.animate(scene, preset, time, true);
    println!(
        "Lantern guide: {} local lights, duration: {:.3}s",
        28,
        rig::DURATION
    );
    Ok(crate::CaptureScene {
        duration: rig::DURATION,
        render: None,
        update: Box::new(move |engine, time| {
            if let Some(scene) = engine.scene_manager.active_scene_mut() {
                rig.animate(scene, preset, time, true);
            }
        }),
    })
}
