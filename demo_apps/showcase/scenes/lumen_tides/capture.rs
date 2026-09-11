//! Uses the same GPU producer, visible markers and absolute clock as the app.
#[path = "gpu_lights.rs"]
mod gpu_lights;
#[path = "rig.rs"]
mod rig;

use myth::prelude::*;
use myth::render::ClusteredShadingMode;
use std::{
    cell::RefCell,
    rc::Rc,
    time::{Duration, Instant},
};

pub const SOURCE_FILES: &[&str] = &[
    "crates/myth_render/src/graph/frame.rs",
    "demo_apps/showcase/scenes/lumen_tides/capture.rs",
    "demo_apps/showcase/scenes/lumen_tides/rig.rs",
    "demo_apps/showcase/scenes/lumen_tides/gpu_lights.rs",
    "demo_apps/showcase/scenes/lumen_tides/field.wgsl",
    "demo_apps/showcase/scenes/lumen_tides/emitters.wgsl",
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
    let (preset, lights, bloom) = match preset {
        "tide" => (rig::VisualPreset::Tide, true, true),
        "afterglow" => (rig::VisualPreset::Afterglow, true, true),
        "tide-unlit" | "tide_unlit" => (rig::VisualPreset::Tide, false, true),
        "tide-no-bloom" | "tide_no_bloom" => (rig::VisualPreset::Tide, true, false),
        _ => return Err(format!("Unknown Lumen Tides preset: {preset}").into()),
    };
    engine
        .renderer
        .set_clustered_shading_mode(ClusteredShadingMode::ForceOn);
    let environment = engine.assets.load_hdr_texture(assets.join(rig::ENV_FILE));
    let model = engine.assets.load_gltf(assets.join(rig::MODEL_FILE));
    let scene = engine.scene_manager.create_active();
    let rig = rig::LumenRig::new(scene, environment, aspect, false);
    rig.apply(scene, preset, transparent, bloom);
    let (width, height) = engine.size();
    let count = gpu_lights::select_light_count(width, height, false);
    let mut field = gpu_lights::GpuLightField::new(engine, count);
    let started = Instant::now();
    let prefab = loop {
        engine.update(0.0);
        if let Some(error) = engine.assets.prefabs.get_error(model) {
            return Err(format!("Lumen Tides model failed: {error}").into());
        }
        if let Some(error) = engine.assets.textures.get_error(environment) {
            return Err(format!("Lumen Tides HDR failed: {error}").into());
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
        .ok_or("Missing Lumen Tides capture scene")?;
    let root = scene.instantiate(&prefab);
    scene.update_subtree(root);
    field.update(engine, time, preset.index());
    let field = Rc::new(RefCell::new(field));
    let update_field = Rc::clone(&field);
    println!(
        "Lumen Tides: {count} GPU lights, 12 second loop, local illumination={lights}, bloom={bloom}"
    );
    Ok(crate::CaptureScene {
        duration: rig::DURATION,
        update: Box::new(move |engine, time| {
            update_field
                .borrow_mut()
                .update(engine, time, preset.index())
        }),
        render: Some(Box::new(move |engine| {
            field.borrow().render(engine, lights)
        })),
    })
}
