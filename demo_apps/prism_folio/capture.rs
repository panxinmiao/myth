//! Scene adapter for the shared `hero_capture` renderer.
//! Keep camera, materials and lighting in the same rig as the interactive app.

#[path = "../../examples/support/prism_folio.rs"]
mod rig;

use myth::prelude::*;
use rig::{FolioRig, VisualPreset};
use std::time::{Duration, Instant};

pub const SOURCE_FILES: &[&str] = &[
    "demo_apps/prism_folio/capture.rs",
    "examples/support/prism_folio.rs",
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
        "day" => VisualPreset::from_index(0),
        "dusk" => VisualPreset::from_index(1),
        _ => return Err(format!("Unknown Myth Folio preset: {preset}").into()),
    };
    let glass = rig::GlassMaterials::new(engine);
    let environment = engine.assets.load_hdr_texture(assets.join(rig::ENV_FILE));
    let model = engine.assets.load_gltf(assets.join(rig::MODEL_FILE));
    {
        let scene = engine.scene_manager.create_active();
        let rig = FolioRig::new(scene, environment, aspect, false);
        rig.apply(scene, preset, transparent);
    }
    let started = Instant::now();
    let prefab = loop {
        engine.update(0.0);
        if let Some(error) = engine.assets.prefabs.get_error(model) {
            return Err(format!("Folio model failed to load: {error}").into());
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
    glass.apply(scene, true)?;
    let duration = rig::play_animation(scene, root, time)?;
    println!("Animation: {}, duration: {duration:.3}s", rig::ANIMATION);
    Ok(duration)
}
