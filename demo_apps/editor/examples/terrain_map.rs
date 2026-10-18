//! Open a native scene through the editor workflow and capture its cameras.
//!
//! cargo run --release -p myth_editor --example terrain_map --
//! --scene MAP.mythscene --output DIRECTORY [--require-streaming]
//!
//! Uses the editor's desktop terrain profile and waits for terrain, vegetation
//! and linear content to settle. No procedural scene construction, custom
//! render extension, Play mode or edits are performed.

use std::{
    error::Error,
    path::PathBuf,
    time::{Duration, Instant},
};

use myth::prelude::Engine;
use myth_editor::{scene::workflow, terrain_preview};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Outcome<T> = Result<T, Box<dyn Error>>;
const WIDTH: u32 = 1600;
const HEIGHT: u32 = 900;

struct Options {
    scene: PathBuf,
    output: PathBuf,
    require_streaming: bool,
}

fn main() -> Outcome<()> {
    let Some(options) = options()? else {
        return Ok(());
    };
    let runtime = tokio::runtime::Runtime::new()?;
    let _entered = runtime.enter();
    let source_bytes = std::fs::read(&options.scene)?;
    let source_sha256 = format!("{:x}", Sha256::digest(&source_bytes));
    let (session, mut loaded) = pollster::block_on(workflow::open(options.scene.clone()))?;
    let cameras: Vec<_> = session
        .document
        .nodes
        .iter()
        .filter(|node| node.camera.is_some())
        .map(|node| {
            (
                node.id.clone(),
                node.name.clone(),
                node.transform.clone(),
                node.camera.clone(),
            )
        })
        .collect();
    if cameras.is_empty() {
        return Err("Scene needs at least one authored camera".into());
    }
    if !session
        .document
        .nodes
        .iter()
        .any(|node| node.terrain.is_some())
    {
        return Err("Scene has no terrain instance".into());
    }
    let mut engine = Engine::default();
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
    terrain_preview::configure(&mut engine.renderer)?;
    std::fs::create_dir_all(&options.output)?;
    let mut observations = Vec::<Value>::new();
    let mut frame_count = 0_u64;
    let mut content_loaded = 0_u64;
    let mut content_unloaded = 0_u64;
    let mut vegetation_seen = [false; 3];
    let mut linear_seen = false;
    for (index, (id, name, transform, authored_camera)) in cameras.iter().enumerate() {
        let handle = loaded.node(id).ok_or("Camera binding is missing")?;
        loaded.scene.active_camera = Some(handle);
        loaded
            .scene
            .cameras
            .get_mut(handle)
            .ok_or("Camera component is missing")?
            .set_viewport_size(WIDTH as f32, HEIGHT as f32);
        let started = Instant::now();
        let mut settled_frames = 0;
        loop {
            loaded.assets.process_loading_events();
            loaded.scene.prepare_render();
            let camera = loaded
                .scene
                .cameras
                .get_mut(handle)
                .ok_or("Camera is missing")?;
            camera.step_frame();
            let camera = camera.extract_render_camera();
            let mut time = engine.frame_time();
            time.time = frame_count as f32 / 60.;
            time.delta_time = 1. / 60.;
            time.frame_count = frame_count;
            engine
                .renderer
                .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
                .ok_or("Headless render frame is unavailable")?
                .render();
            engine.poll_device();
            frame_count += 1;
            if frame_count.is_multiple_of(3) {
                engine
                    .renderer
                    .device()
                    .ok_or("GPU device is unavailable")?
                    .poll(wgpu::PollType::wait_indefinitely())?;
            }
            let terrain = engine.renderer.terrain_stats();
            let content = engine.renderer.terrain_content_stats();
            let linear = engine.renderer.terrain_linear_stats();
            if terrain.last_error.is_some()
                || content.last_error.is_some()
                || linear.last_error.is_some()
            {
                return Err(
                    format!("Streaming failed: {terrain:?}; {content:?}; {linear:?}").into(),
                );
            }
            if loaded.assets.loading_progress().is_idle()
                && terrain.active_pages > 0
                && terrain.is_settled
                && content.is_settled
                && linear.is_settled
            {
                settled_frames += 1;
            } else {
                settled_frames = 0;
            }
            if settled_frames > 120 && started.elapsed() > Duration::from_secs(3) {
                let pixels = engine.readback_pixels()?;
                let image = options.output.join(format!("{index:02}-map-camera.png"));
                image::save_buffer(&image, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
                let loaded_pages = content
                    .residency
                    .iter()
                    .map(|stream| stream.loaded_pages)
                    .sum::<u64>();
                let unloaded_pages = content
                    .residency
                    .iter()
                    .map(|stream| stream.unloaded_pages)
                    .sum::<u64>();
                content_loaded = content_loaded.max(loaded_pages);
                content_unloaded = content_unloaded.max(unloaded_pages);
                vegetation_seen[0] |= content.tree_instances > 0;
                vegetation_seen[1] |= content.rock_instances > 0;
                vegetation_seen[2] |= content.grass_instances > 0;
                linear_seen |= linear.active_meshes > 0;
                observations.push(json!({
                    "camera_id": id, "camera_name": name,
                    "transform": transform, "camera": authored_camera,
                    "image": image, "size": [WIDTH, HEIGHT],
                    "rgba_sha256": format!("{:x}", Sha256::digest(&pixels)),
                    "terrain": terrain, "content": content, "linear": linear,
                }));
                println!("Captured camera {id}: {}", image.display());
                break;
            }
            if started.elapsed() > Duration::from_secs(300) {
                return Err(format!(
                    "Camera {id} did not settle: {terrain:?}; {content:?}; {linear:?}"
                )
                .into());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    let streaming_verified = content_loaded > 0
        && content_unloaded > 0
        && vegetation_seen.into_iter().all(|seen| seen)
        && linear_seen;
    let report = json!({
        "scene": std::path::absolute(&options.scene)?, "scene_sha256": source_sha256,
        "loader": "myth_editor::scene::workflow::open",
        "terrain_profile": "myth_editor::terrain_preview::desktop_config",
        "render_path": format!("{:?}", engine.renderer.render_path()),
        "custom_render_extensions": false, "source_unchanged": std::fs::read(&options.scene)? == source_bytes,
        "camera_count": cameras.len(), "submitted_frames": frame_count,
        "content_loaded_pages": content_loaded, "content_unloaded_pages": content_unloaded,
        "trees_rocks_grass_seen": vegetation_seen, "linear_content_seen": linear_seen,
        "streaming_verified": streaming_verified, "views": observations,
    });
    let report_path = options.output.join("terrain-map-validation.json");
    std::fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    if options.require_streaming && !streaming_verified {
        return Err(format!("Expected visible trees, rocks, grass, linear content and page load/unload evidence; inspect {}", report_path.display()).into());
    }
    println!("Completed: {}", report_path.display());
    Ok(())
}

fn options() -> Outcome<Option<Options>> {
    let mut args = std::env::args_os().skip(1);
    let mut scene = None;
    let mut output = None;
    let mut require_streaming = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--help" | "-h") => {
                println!(
                    "Usage: terrain_map --scene MAP.mythscene --output DIRECTORY [--require-streaming]"
                );
                return Ok(None);
            }
            Some("--scene") => {
                scene = Some(PathBuf::from(args.next().ok_or("Missing --scene value")?))
            }
            Some("--output") => {
                output = Some(PathBuf::from(args.next().ok_or("Missing --output value")?))
            }
            Some("--require-streaming") => require_streaming = true,
            _ => return Err(format!("Unknown argument: {}", arg.to_string_lossy()).into()),
        }
    }
    Ok(Some(Options {
        scene: scene.ok_or("--scene is required")?,
        output: output.ok_or("--output is required")?,
        require_streaming,
    }))
}
