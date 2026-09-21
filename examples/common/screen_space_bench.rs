//! Deterministic, headless cost measurement of the example's actual scene.
//!
//! Build in release mode with `rdg_bench_support`, then pass:
//! `--headless-bench --resolution 1080p --path both --tag baseline`.
//! The interactive AppHandler update is intentionally not called: authored
//! object/light transforms stay frozen while the camera follows the chosen path.

use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use myth::prelude::*;
use myth::resources::texture::TextureSource;
use myth_render::graph::core::{RdgAttemptOutcome, RdgFramePhase, RdgGpuFrameTimings};
use serde_json::{Value, json};

const DT: f32 = 1.0 / 60.0;
const YAW_PERIOD_FRAMES: usize = 180;
const YAW_AMPLITUDE_DEGREES: f32 = 6.0;
const ASSET_SETTLE_FRAMES: u64 = 120;

pub fn requested() -> bool {
    std::env::args().any(|arg| arg == "--headless-bench")
}

struct Options {
    width: u32,
    height: u32,
    frames: usize,
    warmup: usize,
    paths: Vec<&'static str>,
    tag: String,
    output: PathBuf,
    ssgi_luma_phi: Option<f32>,
    capture_series: usize,
}

impl Options {
    fn parse() -> Result<Self> {
        let mut options = Self {
            width: 1920,
            height: 1080,
            frames: 180,
            warmup: 120,
            paths: vec!["static", "yaw"],
            tag: "baseline".into(),
            output: PathBuf::from("target/screen-space-bench"),
            ssgi_luma_phi: None,
            capture_series: 0,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--headless-bench" {
                continue;
            }
            let value = args
                .next()
                .with_context(|| format!("missing value for {arg}"))?;
            match arg.as_str() {
                "--resolution" => {
                    let size = match value.as_str() {
                        "1080p" => "1920x1080",
                        "4k" => "3840x2160",
                        custom => custom,
                    };
                    let (width, height) = size
                        .split_once('x')
                        .context("expected 1080p, 4k or WIDTHxHEIGHT")?;
                    options.width = width.parse()?;
                    options.height = height.parse()?;
                    ensure!(
                        options.width > 0 && options.height > 0,
                        "resolution must be nonzero"
                    );
                }
                "--frames" => options.frames = value.parse()?,
                "--warmup" => options.warmup = value.parse()?,
                "--tag" => options.tag = value,
                "--output" => options.output = value.into(),
                "--ssgi-luma-phi" => options.ssgi_luma_phi = Some(value.parse()?),
                "--capture-series" => options.capture_series = value.parse()?,
                "--path" => {
                    options.paths = match value.as_str() {
                        "static" => vec!["static"],
                        "yaw" => vec!["yaw"],
                        "moving-light" => vec!["moving-light"],
                        "both" => vec!["static", "yaw"],
                        _ => bail!("expected --path static, yaw, moving-light or both"),
                    }
                }
                _ => bail!("unknown benchmark option {arg}"),
            }
        }
        ensure!(
            options
                .ssgi_luma_phi
                .is_none_or(|v| v.is_finite() && v > 0.0),
            "SSGI luma phi must be finite and positive"
        );
        ensure!(
            options.capture_series <= 512,
            "diagnostic series is limited to 512 frames"
        );
        ensure!(
            options.frames > 0 && options.warmup > 0,
            "frame counts must be nonzero"
        );
        ensure!(
            options
                .tag
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "_-".contains(c)),
            "tag must contain only letters, digits, '_' or '-'"
        );
        Ok(options)
    }
}

struct CpuSample {
    frame: u64,
    camera_step: usize,
    update_ms: f64,
    render_ms: f64,
    frame_ms: f64,
    completion_wait_ms: f64,
    phases_ms: Vec<f64>,
}

fn wait_gpu(engine: &Engine) -> Result<()> {
    engine
        .renderer
        .device()
        .context("missing device")?
        .poll(wgpu::PollType::wait_indefinitely())?;
    Ok(())
}

fn render_frame(
    engine: &mut Engine,
    base_rotation: Quat,
    path: &str,
    step: usize,
) -> Result<CpuSample> {
    let started = Instant::now();
    if path == "yaw" {
        let angle = YAW_AMPLITUDE_DEGREES.to_radians()
            * (TAU * (step % YAW_PERIOD_FRAMES) as f32 / YAW_PERIOD_FRAMES as f32).sin();
        engine
            .scene_manager
            .active_scene_mut()
            .context("missing scene")?
            .edit_main_camera_bundle(|transform, _| {
                transform.rotation = Quat::from_rotation_y(angle) * base_rotation;
            });
    }
    engine.update(DT);
    let update_ms = started.elapsed().as_secs_f64() * 1000.0;
    let render_started = Instant::now();
    ensure!(engine.render_active_scene(), "frame submission failed");
    let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
    let frame_ms = started.elapsed().as_secs_f64() * 1000.0;
    let diagnostics = engine
        .renderer
        .latest_rdg_diagnostics()
        .context("missing RDG diagnostics")?;
    ensure!(
        diagnostics.outcome() == RdgAttemptOutcome::Submitted
            && diagnostics.queue_submitted()
            && !diagnostics.panicked(),
        "unsuccessful RDG attempt: {:?}",
        diagnostics.outcome()
    );
    let frame = diagnostics
        .renderer_frame()
        .context("missing renderer frame")?;
    let phases_ms = RdgFramePhase::ALL
        .iter()
        .map(|&phase| diagnostics.phase_elapsed_ns(phase) as f64 / 1_000_000.0)
        .collect();
    // Keep one frame in flight. This wait is explicitly outside every CPU
    // frame/submit timer; these are costs, not interactive FPS measurements.
    let wait_started = Instant::now();
    wait_gpu(engine)?;
    Ok(CpuSample {
        frame,
        camera_step: step,
        update_ms,
        render_ms,
        frame_ms,
        completion_wait_ms: wait_started.elapsed().as_secs_f64() * 1000.0,
        phases_ms,
    })
}

fn assets_ready(engine: &Engine) -> Result<bool> {
    let scene = engine
        .scene_manager
        .active_scene()
        .context("missing scene")?;
    let Some(TextureSource::Asset(handle)) = scene.environment.source_env_map() else {
        bail!("benchmark expects the example's asset-backed environment");
    };
    if let Some(error) = engine.assets.textures.get_error(*handle) {
        bail!("environment asset failed: {error}");
    }
    if let Some(texture) = engine.assets.textures.get(*handle)
        && let Some(error) = engine.assets.images.get_error(texture.image)
    {
        bail!("environment image failed: {error}");
    }
    let loaded = engine
        .assets
        .textures
        .get(*handle)
        .and_then(|texture| engine.assets.images.get(texture.image))
        .is_some_and(|image| image.width > 1 && image.height > 1 && image.data().is_some());
    Ok(loaded
        && engine.assets.loading_progress().is_idle()
        && engine
            .renderer
            .published_environment_max_mip_level(scene.id())
            .is_some())
}

fn verify_passes(engine: &Engine, example: &str) -> Result<Vec<&'static str>> {
    let names = engine
        .renderer
        .latest_rdg_execution_pass_names()
        .context("missing live pass list")?;
    let required: &[&str] = match example {
        "ssr_showroom" => &[
            "SSR_Trace",
            "SSR_Temporal",
            "SSR_Resolve",
            "SSR_Merge",
            "TAA_Resolve",
            "FXAA_Pass",
        ],
        "ssgi_cornell" => &[
            "SSGI_Raw",
            "SSGI_Temporal",
            "SSGI_ATrous_Step_1",
            "SSGI_ATrous_Step_2",
            "SSGI_ATrous_Step_4",
            "SSGI_ATrous_Step_8",
            "SSGI_Merge",
            "TAA_Resolve",
            "FXAA_Pass",
        ],
        _ => bail!("unknown example {example}"),
    };
    for name in required {
        ensure!(
            names.contains(name),
            "expected pass {name} is absent: {names:?}"
        );
    }
    ensure!(
        !names
            .iter()
            .any(|name| name.contains("PMREM") || name.contains("Equirectangular")),
        "environment bake still active: {names:?}"
    );
    Ok(names)
}

fn distribution(values: impl IntoIterator<Item = f64>) -> Value {
    let mut values: Vec<_> = values.into_iter().collect();
    values.sort_by(f64::total_cmp);
    let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize];
    json!({"count": values.len(), "min": at(0.0), "p10": at(0.1), "median": at(0.5), "p90": at(0.9), "max": at(1.0)})
}

fn run_case<T>(
    example: &str,
    create_scene: &impl Fn(&mut Engine) -> T,
    update_scene: &impl Fn(&mut Engine, &mut T, f32),
    options: &Options,
    path: &str,
) -> Result<()> {
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            vsync: false,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(options.width, options.height, None))?;
    ensure!(
        engine.renderer.rdg_gpu_timings_supported(),
        "GPU timestamp queries unsupported; no GPU benchmark was recorded"
    );
    let adapter = engine
        .renderer
        .wgpu_ctx()
        .and_then(|ctx| ctx.adapter_info())
        .context("missing adapter metadata")?;
    let adapter_json = json!({"name": adapter.name, "backend": format!("{:?}", adapter.backend), "driver": adapter.driver, "driver_info": adapter.driver_info, "device_type": format!("{:?}", adapter.device_type)});
    println!(
        "BENCH {example} {}x{} {path}, adapter={adapter_json}",
        options.width, options.height
    );
    let mut demo = create_scene(&mut engine);
    let scene = engine
        .scene_manager
        .active_scene()
        .context("scene constructor did not create a scene")?;
    let (transform, camera) = scene
        .main_camera_bundle()
        .context("example has no camera")?;
    let base_rotation = transform.rotation;
    ensure!(
        matches!(camera.aa_mode, AntiAliasingMode::TAA_FXAA(..)),
        "example must use TAA + FXAA"
    );
    match example {
        // The showroom starts from Ultra, then customizes thickness to 0.01;
        // the setter correctly changes its UI quality label to Custom.
        "ssr_showroom" => {
            let mut expected = myth::resources::SsrSettings::default();
            expected.set_quality(SsrQuality::Ultra);
            expected.set_thickness(0.01);
            let actual = scene.ssr.uniforms();
            let expected = expected.uniforms();
            ensure!(
                scene.ssr.enabled
                    && actual.ray_params == expected.ray_params
                    && actual.frame_params == expected.frame_params
                    && actual.denoise_params == expected.denoise_params,
                "expected showroom Ultra parameters with thickness 0.01"
            );
        }
        "ssgi_cornell" => ensure!(
            scene.ssgi.enabled && scene.ssgi.quality() == SsgiQuality::Ultra,
            "SSGI Ultra must be enabled"
        ),
        _ => unreachable!(),
    }
    ensure!(
        example == "ssgi_cornell" || (options.ssgi_luma_phi.is_none() && path != "moving-light"),
        "SSGI/light diagnostics require the Cornell example"
    );
    if let Some(phi) = options.ssgi_luma_phi {
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .ssgi
            .set_luma_phi(phi);
    }
    let scene = engine.scene_manager.active_scene().unwrap();
    let (_, camera) = scene.main_camera_bundle().unwrap();
    let settings = json!({"aa": format!("{:?}", camera.aa_mode), "ssr": format!("{:?}", scene.ssr), "ssgi": format!("{:?}", scene.ssgi)});
    let mut render = |engine: &mut Engine, path: &str, step: usize| {
        if path == "moving-light" {
            update_scene(engine, &mut demo, (step + 1) as f32 * DT);
        }
        render_frame(engine, base_rotation, path, step)
    };
    let ready_started = Instant::now();
    let mut loading_frames = 0;
    loop {
        render(&mut engine, "static", 0)?;
        loading_frames += 1;
        if assets_ready(&engine)? {
            break;
        }
        ensure!(
            ready_started.elapsed() < Duration::from_secs(60),
            "assets/PMREM not ready after 60 seconds"
        );
    }
    // Async loading must not change TAA Halton / SSR-SSGI random phases between
    // baseline and candidate. Start path warmup at the same renderer serial.
    ensure!(
        engine.frame_count() <= ASSET_SETTLE_FRAMES,
        "asset preparation exceeded deterministic startup budget"
    );
    while engine.frame_count() < ASSET_SETTLE_FRAMES {
        render(&mut engine, "static", 0)?;
    }
    for step in 0..options.warmup {
        render(&mut engine, path, step)?;
    }
    let live_passes = verify_passes(&engine, example)?;
    println!(
        "READY loading_frames={loading_frames} warmup={} live_passes={live_passes:?}",
        options.warmup
    );
    ensure!(
        engine.renderer.set_rdg_gpu_timing_sample_interval(1),
        "cannot enable GPU timing"
    );
    let mut cpu = BTreeMap::new();
    let mut gpu = BTreeMap::new();
    for index in 0..options.frames {
        let sample = render(&mut engine, path, options.warmup + index)?;
        ensure!(
            verify_passes(&engine, example)? == live_passes,
            "live pass set changed during sampling"
        );
        cpu.insert(sample.frame, sample);
        if let Some(sample) = engine.renderer.latest_rdg_gpu_timings() {
            gpu.insert(sample.renderer_frame(), sample.clone());
        }
    }
    // Polling happens at begin_frame. One unsampled drain frame recovers the
    // last completed timestamp without adding it to the measured frame set.
    engine.renderer.set_rdg_gpu_timing_sample_interval(0);
    render(&mut engine, path, options.warmup + options.frames)?;
    if let Some(sample) = engine.renderer.latest_rdg_gpu_timings() {
        gpu.insert(sample.renderer_frame(), sample.clone());
    }
    gpu.retain(|frame, _| cpu.contains_key(frame));
    let missing = cpu.len() - gpu.len();
    ensure!(
        missing == 0,
        "{missing} of {} GPU samples were missing",
        cpu.len()
    );
    let prefix = options.output.join(format!(
        "{}-{example}-{}x{}-{path}",
        options.tag, options.width, options.height
    ));
    let mut csv = BufWriter::new(File::create(prefix.with_extension("csv"))?);
    writeln!(
        csv,
        "renderer_frame,camera_step,cpu_update_ms,cpu_render_ms,cpu_frame_ms,cpu_submit_ms,gpu_encoder_ms,gpu_upload_prefix_ms,completion_wait_ms,sample_lag,dropped_samples,map_errors"
    )?;
    let mut passes_csv = BufWriter::new(File::create(prefix.with_extension("passes.csv"))?);
    writeln!(passes_csv, "renderer_frame,pass,gpu_ms")?;
    let mut phases_csv = BufWriter::new(File::create(prefix.with_extension("cpu-phases.csv"))?);
    writeln!(phases_csv, "renderer_frame,phase,cpu_ms")?;
    let mut pass_samples: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let submit_index = RdgFramePhase::ALL
        .iter()
        .position(|phase| *phase == RdgFramePhase::Submit)
        .unwrap();
    for (&frame, c) in &cpu {
        let g = &gpu[&frame];
        ensure!(
            g.passes()
                .iter()
                .map(|pass| pass.name())
                .eq(live_passes.iter().copied()),
            "timed pass set differs from live graph"
        );
        writeln!(
            csv,
            "{frame},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{}",
            c.camera_step,
            c.update_ms,
            c.render_ms,
            c.frame_ms,
            c.phases_ms[submit_index],
            g.gpu_total_ms(),
            g.upload_prefix_ms(),
            c.completion_wait_ms,
            g.sample_lag(),
            g.dropped_samples(),
            g.map_errors()
        )?;
        for pass in g.passes() {
            writeln!(
                passes_csv,
                "{frame},{},{:.6}",
                pass.name(),
                pass.duration_ms()
            )?;
            pass_samples
                .entry(pass.name())
                .or_default()
                .push(pass.duration_ms());
        }
        for (phase, elapsed) in RdgFramePhase::ALL.iter().zip(&c.phases_ms) {
            writeln!(phases_csv, "{frame},{phase:?},{elapsed:.6}")?;
        }
    }
    csv.flush()?;
    passes_csv.flush()?;
    phases_csv.flush()?;
    let pixels = engine.readback_pixels()?;
    ensure!(
        pixels
            .chunks_exact(4)
            .any(|pixel| pixel[0].max(pixel[1]).max(pixel[2]) > 32),
        "output is empty or black"
    );
    image::save_buffer(
        prefix.with_extension("png"),
        &pixels,
        options.width,
        options.height,
        image::ColorType::Rgba8,
    )?;
    let drops = gpu
        .values()
        .map(RdgGpuFrameTimings::dropped_samples)
        .max()
        .unwrap_or(0);
    let errors = gpu
        .values()
        .map(RdgGpuFrameTimings::map_errors)
        .max()
        .unwrap_or(0);
    let summary = json!({
        "example": example, "tag": options.tag, "resolution": [options.width, options.height], "path": path,
        "build": if cfg!(debug_assertions) { "debug" } else { "release" },
        "adapter": adapter_json, "settings": settings,
        "gpu_scope": "unified RDG encoder upload-prefix through final live pass; excludes queue-owned uploads, timestamp readback, image readback and presentation",
        "cpu_scope": "camera + Engine::update + render_active_scene; Submit phase includes encoder finish and queue submission; completion wait excluded",
        "synchronization": "one frame in flight, GPU completion wait after each CPU interval; cost baseline, not interactive throughput",
        "scene_animation": if path == "moving-light" { "authored point-light animation at fixed 1/60 seconds; camera frozen" } else { "frozen at authored constructor transforms; interactive update is not invoked" },
        "diagnostic_ssgi_luma_phi": options.ssgi_luma_phi,
        "camera": {"dt_seconds": DT, "yaw_amplitude_degrees": YAW_AMPLITUDE_DEGREES, "yaw_period_frames": YAW_PERIOD_FRAMES, "first_sample_step": options.warmup},
        "loading_frames": loading_frames, "asset_settle_frames": ASSET_SETTLE_FRAMES, "warmup_frames": options.warmup, "requested_samples": options.frames, "received_samples": gpu.len(),
        "missing_samples": missing, "dropped_samples": drops, "map_errors": errors,
        "sample_lag_frames": distribution(gpu.values().map(|sample| sample.sample_lag() as f64)),
        "gpu_encoder_ms": distribution(gpu.values().map(RdgGpuFrameTimings::gpu_total_ms)),
        "gpu_upload_prefix_ms": distribution(gpu.values().map(RdgGpuFrameTimings::upload_prefix_ms)),
        "cpu_frame_ms": distribution(cpu.values().map(|sample| sample.frame_ms)),
        "cpu_submit_ms": distribution(cpu.values().map(|sample| sample.phases_ms[submit_index])),
        "completion_wait_ms": distribution(cpu.values().map(|sample| sample.completion_wait_ms)),
        "passes_ms": pass_samples.iter().map(|(name, samples)| ((*name).to_owned(), distribution(samples.iter().copied()))).collect::<BTreeMap<_, _>>(),
        "gpu_memory": {"measurement": "unavailable", "note": "RDG CPU retained capacities are not GPU memory or VRAM measurements"},
    });
    std::fs::write(
        prefix.with_extension("json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    println!(
        "RESULT {example} {}x{} {path}: GPU {} ms; CPU {} ms; submit {} ms; lag {}; drops={drops} errors={errors}; {}",
        options.width,
        options.height,
        summary["gpu_encoder_ms"]["median"],
        summary["cpu_frame_ms"]["median"],
        summary["cpu_submit_ms"]["median"],
        summary["sample_lag_frames"]["median"],
        prefix.display()
    );
    ensure!(
        drops == 0 && errors == 0,
        "timestamp loss/error: see saved report"
    );
    // Diagnostic readbacks are deliberately after every timed frame. They must
    // never be interpreted as throughput or included in the cost distributions.
    if options.capture_series > 0 {
        let directory = prefix.with_extension("series");
        std::fs::create_dir_all(&directory)?;
        let mut frames = BufWriter::new(File::create(directory.join("frames.csv"))?);
        writeln!(
            frames,
            "capture_index,renderer_frame,camera_step,scene_time_seconds"
        )?;
        for index in 0..options.capture_series {
            let step = options.warmup + options.frames + 1 + index;
            let sample = render(&mut engine, path, step)?;
            ensure!(
                verify_passes(&engine, example)? == live_passes,
                "diagnostic pass set changed"
            );
            image::save_buffer(
                directory.join(format!("frame-{index:04}.png")),
                &engine.readback_pixels()?,
                options.width,
                options.height,
                image::ColorType::Rgba8,
            )?;
            writeln!(
                frames,
                "{index},{},{step},{:.9}",
                sample.frame,
                (step + 1) as f32 * DT
            )?;
        }
        frames.flush()?;
        println!(
            "SERIES {} frames: {}",
            options.capture_series,
            directory.display()
        );
    }
    Ok(())
}

// The shared module is compiled separately by each example. Cornell uses the
// animation callback; the showroom uses this simpler entry point.
#[allow(dead_code)]
pub fn run<T>(example: &str, create_scene: impl Fn(&mut Engine) -> T) -> Result<()> {
    run_with_scene_update(example, create_scene, |_, _, _| {})
}

pub fn run_with_scene_update<T>(
    example: &str,
    create_scene: impl Fn(&mut Engine) -> T,
    update_scene: impl Fn(&mut Engine, &mut T, f32),
) -> Result<()> {
    let options = Options::parse()?;
    std::fs::create_dir_all(&options.output)?;
    for path in &options.paths {
        run_case(example, &create_scene, &update_scene, &options, path)?;
    }
    Ok(())
}
