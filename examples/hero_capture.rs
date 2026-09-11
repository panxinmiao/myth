//! Deterministic headless capture shared by showcase scene adapters.
//!
//! cargo run --release --example hero_capture -- --frames 1 --size 768 --time 3 --opaque
//! cargo run --release --example hero_capture -- --output target/hero_frames --transparent
//!
//! Options also accept HERO_* environment variables. Output frames are overwritten
//! individually; this tool never recursively removes an existing output directory.

#[path = "../demo_apps/showcase/scenes/lantern_court/capture.rs"]
mod lantern_court;
#[path = "../demo_apps/showcase/scenes/lumen_tides/capture.rs"]
mod lumen_tides;
#[cfg(feature = "3dgs")]
#[path = "../demo_apps/showcase/scenes/memory_grove/capture.rs"]
mod memory_grove;
#[path = "../demo_apps/showcase/scenes/myth_orrery/capture.rs"]
mod myth_orrery;
#[path = "../demo_apps/showcase/scenes/prism_folio/capture.rs"]
mod prism_folio;

use myth::prelude::*;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

type SceneUpdate = Box<dyn FnMut(&mut Engine, f32)>;
type SceneRender = Box<dyn FnMut(&mut Engine)>;

/// Scene-owned procedural motion, evaluated at absolute capture time before
/// the engine updates transforms, animation and rendering resources.
pub struct CaptureScene {
    pub duration: f32,
    pub update: SceneUpdate,
    /// Optional scene-owned RDG injection, shared with the interactive viewer.
    pub render: Option<SceneRender>,
}

impl CaptureScene {
    fn animation(duration: f32) -> Self {
        Self {
            duration,
            update: Box::new(|_, _| {}),
            render: None,
        }
    }

    fn render(&mut self, engine: &mut Engine) {
        if let Some(render) = self.render.as_mut() {
            render(engine);
        } else {
            engine.render_active_scene();
        }
    }
}

struct Options {
    scene: String,
    width: u32,
    height: u32,
    frames: usize,
    fps: f32,
    time: f32,
    output: PathBuf,
    transparent: bool,
    preset: String,
    warmup: usize,
    timeout: f32,
}

impl Options {
    fn parse() -> Result<Option<Self>, Box<dyn std::error::Error>> {
        let value =
            |name: &str, fallback: &str| std::env::var(name).unwrap_or_else(|_| fallback.into());
        let size: u32 = value("HERO_SIZE", "1024").parse()?;
        let mut options = Self {
            scene: value("HERO_SCENE", "myth_orrery"),
            width: value("HERO_WIDTH", &size.to_string()).parse()?,
            height: value("HERO_HEIGHT", &size.to_string()).parse()?,
            frames: value("HERO_FRAMES", "0").parse()?,
            fps: value("HERO_FPS", "30").parse()?,
            time: value("HERO_TIME", "0").parse()?,
            output: value("HERO_OUTPUT", "target/hero_frames").into(),
            transparent: value("HERO_TRANSPARENT", "true") != "false",
            preset: value("HERO_PRESET", ""),
            warmup: value("HERO_WARMUP", "16").parse()?,
            timeout: value("HERO_TIMEOUT", "90").parse()?,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--help" || arg == "-h" {
                println!(
                    "hero_capture [--scene myth_orrery|prism_folio|lantern_court|memory_grove|lumen_tides] [--size N | --width W --height H] [--frames N] [--fps N]\n             [--time SECONDS] [--output DIR] [--transparent | --opaque]\n             [--preset NAME (Orrery: cinematic|studio|daylight; Folio: day|dusk; Court: night|dawn; Grove: canopy; Tides: tide|afterglow|tide-unlit|tide-no-bloom)] [--warmup N] [--timeout SECONDS]\nMemory Grove requires --features 3dgs; Lumen Tides requires --features gltf-meshopt when building. Each scene has its own adapter and presets. Frames 0 captures one animation loop. Options also use HERO_* environment variables."
                );
                return Ok(None);
            }
            if arg == "--transparent" {
                options.transparent = true;
                continue;
            }
            if arg == "--opaque" {
                options.transparent = false;
                continue;
            }
            let next = args
                .next()
                .ok_or_else(|| format!("Missing value for {arg}"))?;
            match arg.as_str() {
                "--scene" => options.scene = next,
                "--size" => {
                    options.width = next.parse()?;
                    options.height = options.width;
                }
                "--width" => options.width = next.parse()?,
                "--height" => options.height = next.parse()?,
                "--frames" => options.frames = next.parse()?,
                "--fps" => options.fps = next.parse()?,
                "--time" => options.time = next.parse()?,
                "--output" => options.output = next.into(),
                "--preset" => options.preset = next,
                "--warmup" => options.warmup = next.parse()?,
                "--timeout" => options.timeout = next.parse()?,
                _ => return Err(format!("Unknown option: {arg}").into()),
            }
        }
        if options.preset.is_empty() {
            options.preset = match options.scene.as_str() {
                "prism_folio" => "day",
                "lantern_court" => "night",
                "lumen_tides" => "tide",
                "memory_grove" => "canopy",
                _ => "cinematic",
            }
            .into();
        }
        // Normalize the original numeric preset aliases for capture provenance.
        if options.scene == "myth_orrery" {
            options.preset = match options.preset.as_str() {
                "0" => "cinematic".into(),
                "1" => "studio".into(),
                "2" => "daylight".into(),
                _ => options.preset,
            };
        }
        if !(1..=8192).contains(&options.width) || !(1..=8192).contains(&options.height) {
            return Err("Capture dimensions must be between 1 and 8192".into());
        }
        if !options.fps.is_finite()
            || !(1.0..=240.0).contains(&options.fps)
            || !options.time.is_finite()
            || options.time < 0.0
            || !options.timeout.is_finite()
            || options.timeout <= 0.0
        {
            return Err(
                "FPS must be 1–240; time must be nonnegative; timeout must be positive".into(),
            );
        }
        Ok(Some(options))
    }
}

/// Register each scene's adapter and the files that determine its appearance.
/// Source and runtime asset hashes let the encoder reject outdated captures.
fn source_inputs(options: &Options) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let (sources, assets) = match options.scene.as_str() {
        "myth_orrery" => (myth_orrery::SOURCE_FILES, myth_orrery::ASSET_FILES),
        "prism_folio" => (prism_folio::SOURCE_FILES, prism_folio::ASSET_FILES),
        "lantern_court" => (lantern_court::SOURCE_FILES, lantern_court::ASSET_FILES),
        "lumen_tides" => (lumen_tides::SOURCE_FILES, lumen_tides::ASSET_FILES),
        #[cfg(feature = "3dgs")]
        "memory_grove" => (memory_grove::SOURCE_FILES, memory_grove::ASSET_FILES),
        #[cfg(not(feature = "3dgs"))]
        "memory_grove" => {
            return Err("Memory Grove capture requires cargo build --release --example hero_capture --features 3dgs".into());
        }
        _ => {
            return Err(format!(
                "Unknown scene: {} (available: myth_orrery, prism_folio, lantern_court, memory_grove, lumen_tides)",
                options.scene
            )
            .into());
        }
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let paths = [root.join("examples/hero_capture.rs")]
        .into_iter()
        .chain(sources.iter().map(|path| root.join(path)))
        .chain(
            assets
                .iter()
                .map(|path| PathBuf::from(ASSET_PATH).join(path)),
        );
    let mut inputs = Vec::new();
    for path in paths {
        let path = std::fs::canonicalize(path)?;
        let digest = Sha256::digest(std::fs::read(&path)?);
        inputs.push(serde_json::json!({
            "path": path.to_string_lossy(), "sha256": format!("{digest:x}")
        }));
    }
    Ok(serde_json::Value::Array(inputs))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let Some(options) = Options::parse()? else {
        return Ok(());
    };
    let inputs = source_inputs(&options)?;
    std::fs::create_dir_all(&options.output)?;
    // A failed rerender must not leave an old success marker beside mixed frames.
    match std::fs::remove_file(options.output.join("capture.json")) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let mut engine = Engine::default();
    pollster::block_on(engine.init_headless(options.width, options.height, None))?;
    println!("Loading showcase: {}", options.scene);
    let mut capture_scene = match options.scene.as_str() {
        "myth_orrery" => CaptureScene::animation(myth_orrery::prepare(
            &mut engine,
            std::path::Path::new(ASSET_PATH),
            options.width as f32 / options.height as f32,
            &options.preset,
            options.transparent,
            options.time,
            options.timeout,
        )?),
        "prism_folio" => CaptureScene::animation(prism_folio::prepare(
            &mut engine,
            std::path::Path::new(ASSET_PATH),
            options.width as f32 / options.height as f32,
            &options.preset,
            options.transparent,
            options.time,
            options.timeout,
        )?),
        "lantern_court" => lantern_court::prepare(
            &mut engine,
            std::path::Path::new(ASSET_PATH),
            options.width as f32 / options.height as f32,
            &options.preset,
            options.transparent,
            options.time,
            options.timeout,
        )?,
        "lumen_tides" => lumen_tides::prepare(
            &mut engine,
            std::path::Path::new(ASSET_PATH),
            options.width as f32 / options.height as f32,
            &options.preset,
            options.transparent,
            options.time,
            options.timeout,
        )?,
        #[cfg(feature = "3dgs")]
        "memory_grove" => memory_grove::prepare(
            &mut engine,
            std::path::Path::new(ASSET_PATH),
            options.width as f32 / options.height as f32,
            &options.preset,
            options.transparent,
            options.time,
            options.timeout,
        )?,
        _ => unreachable!("scene registry checked before initializing the GPU"),
    };
    let duration = capture_scene.duration;
    if !duration.is_finite() || duration <= 0.0 {
        return Err("Scene capture duration must be finite and positive".into());
    }
    let loop_frames = (duration * options.fps).round().max(1.0) as usize;
    let frames = if options.frames == 0 {
        loop_frames
    } else {
        options.frames.min(loop_frames)
    };
    // Let GPU uploads, PMREM and temporal history settle at the requested pose.
    (capture_scene.update)(&mut engine, options.time);
    for _ in 0..options.warmup.max(1) {
        engine.update(0.0);
        capture_scene.render(&mut engine);
    }
    println!(
        "Capturing {frames} frames, {}×{}, {} fps, start {:.3}s",
        options.width, options.height, options.fps, options.time
    );
    for index in 0..frames {
        capture_scene.render(&mut engine);
        let mut pixels = engine.readback_pixels()?;
        // An opaque export has no compositing coverage; remove rounding residue
        // from the render target's alpha channel before writing its RGBA image.
        if !options.transparent {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel[3] = 255;
            }
        }
        image::save_buffer(
            options.output.join(format!("frame_{index:04}.png")),
            &pixels,
            options.width,
            options.height,
            image::ColorType::Rgba8,
        )?;
        if (index + 1) % 30 == 0 {
            println!("  {}/{frames}", index + 1);
        }
        if index + 1 < frames {
            (capture_scene.update)(&mut engine, options.time + (index + 1) as f32 / options.fps);
            engine.update(1.0 / options.fps);
        }
    }
    if source_inputs(&options)? != inputs {
        return Err("Capture sources changed while rendering; rerender before encoding".into());
    }
    let manifest = serde_json::json!({
        "schema_version": 2, "scene": options.scene, "source_inputs": inputs, "frames": frames, "fps": options.fps,
        "width": options.width, "height": options.height, "start_time": options.time,
        "loop_seconds": duration, "transparent": options.transparent,
        "preset": options.preset, "warmup": options.warmup.max(1), "pattern": "frame_%04d.png"
    });
    std::fs::write(
        options.output.join("capture.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!("Done: {}", options.output.display());
    Ok(())
}
