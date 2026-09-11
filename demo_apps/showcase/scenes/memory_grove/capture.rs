//! Scene adapter for deterministic original Memory Grove media.
#[path = "rig.rs"]
mod rig;

use myth::prelude::*;
use std::time::{Duration, Instant};

pub const SOURCE_FILES: &[&str] = &[
    "demo_apps/showcase/scenes/memory_grove/capture.rs",
    "demo_apps/showcase/scenes/memory_grove/rig.rs",
];
pub const ASSET_FILES: &[&str] = &[rig::MODEL_FILE, rig::SURFELS_FILE, rig::ENV_FILE];

pub fn prepare(
    engine: &mut Engine,
    assets: &std::path::Path,
    aspect: f32,
    preset: &str,
    transparent: bool,
    time: f32,
    timeout: f32,
) -> Result<crate::CaptureScene, Box<dyn std::error::Error>> {
    if preset != "canopy" {
        return Err(format!("Unknown Memory Grove preset: {preset}").into());
    }
    let source = std::fs::read(assets.join(rig::SURFELS_FILE))?;
    let canopy = engine
        .assets
        .gaussian_assets
        .add(rig::load_canopy(&source, false)?);
    let environment = engine.assets.load_hdr_texture(assets.join(rig::ENV_FILE));
    let model = engine.assets.load_gltf(assets.join(rig::MODEL_FILE));
    let scene = engine.scene_manager.create_active();
    let grove = rig::GroveRig::new(scene, environment, canopy, aspect, false, transparent);
    let started = Instant::now();
    let prefab = loop {
        engine.update(0.0);
        if let Some(error) = engine.assets.prefabs.get_error(model) {
            return Err(format!("Memory Grove model failed to load: {error}").into());
        }
        if let Some(error) = engine.assets.textures.get_error(environment) {
            return Err(format!("Memory Grove HDR failed to load: {error}").into());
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
    grove.apply_shadows(scene, rig::ShadowMode::Natural);
    grove.capture_time(scene, time);
    Ok(crate::CaptureScene {
        duration: rig::LOOP_SECONDS,
        render: None,
        update: Box::new(move |engine, time| {
            if let Some(scene) = engine.scene_manager.active_scene_mut() {
                grove.capture_time(scene, time);
            }
        }),
    })
}
