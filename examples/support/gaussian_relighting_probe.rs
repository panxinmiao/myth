//! Native-only milestone probe for the Gaussian relighting branch.

use myth::prelude::*;

use super::serialized_rdg_trace::{SerializedGpuTrace, percentile, run_serialized_gpu_trace};
use super::{
    build_gaussian_sculpture, build_procedural_proxy_geometries, install_procedural_proxy,
};

const ENABLE_ENV: &str = "MYTH_GAUSSIAN_RELIGHTING_PROBE";
const SHADOWS_ENV: &str = "MYTH_GAUSSIAN_RELIGHTING_PROBE_SHADOWS";
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const TEXTURE_SCALE: f32 = 0.75;
const WARMUP_FRAMES: usize = 120;
const TRACE_FRAMES: usize = 600;
const SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_CASCADES: u32 = 4;
const PASS_NAMES: [&str; 3] = ["GS_Relighting_Proxy", "GS_Composite", "Shadow_2D_Pass"];

#[derive(Clone, Copy)]
enum ShadowSelection {
    Off,
    On,
    Both,
}

impl ShadowSelection {
    fn from_env() -> Self {
        let Ok(value) = std::env::var(SHADOWS_ENV) else {
            return Self::Both;
        };
        match value.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => Self::Off,
            "1" | "true" | "yes" | "on" => Self::On,
            "both" => Self::Both,
            _ => panic!("{SHADOWS_ENV} must be off, on, or both; got {value:?}"),
        }
    }

    fn values(self) -> &'static [bool] {
        match self {
            Self::Off => &[false],
            Self::On => &[true],
            Self::Both => &[false, true],
        }
    }
}

struct ProbeScene {
    sun: NodeHandle,
}

struct TraceSummary {
    total_p50_ns: u64,
    total_p95_ns: u64,
    pass_p50_ns: [u64; PASS_NAMES.len()],
    pass_p95_ns: [u64; PASS_NAMES.len()],
    pass_samples: [usize; PASS_NAMES.len()],
}

pub(crate) fn is_enabled() -> bool {
    let Ok(value) = std::env::var(ENABLE_ENV) else {
        return false;
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "" | "0" | "false" | "no" | "off" => false,
        _ => panic!("{ENABLE_ENV} must be a boolean; got {value:?}"),
    }
}

fn setup() -> myth::Result<(Engine, ProbeScene)> {
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            vsync: false,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);

    let gaussian = build_gaussian_sculpture();
    let cloud = engine.assets.gaussian_clouds.add(gaussian);
    let proxy_material = engine
        .assets
        .materials
        .add(Material::from(PhysicalMaterial::new(Vec4::new(
            0.5, 0.5, 0.5, 1.0,
        ))));
    let proxy_geometries = build_procedural_proxy_geometries(&engine.assets);

    let scene = engine.scene_manager.create_active();
    scene.background.set_mode(BackgroundMode::gradient(
        Vec4::new(0.025, 0.038, 0.075, 1.0),
        Vec4::new(0.003, 0.005, 0.012, 1.0),
    ));
    scene.tone_mapping.set_exposure(1.05);
    scene.add_gaussian_cloud("relighting_probe_cloud", cloud);
    install_procedural_proxy(scene, proxy_geometries, proxy_material);
    scene.edit_gaussian_relighting_settings(|settings| {
        settings.set_enabled(false);
        settings.set_blend(0.9).expect("probe blend is valid");
        settings
            .set_brightness(2.0)
            .expect("probe brightness is valid");
        settings
            .set_background(0.45)
            .expect("probe background is valid");
        settings
            .set_texture_scale(TEXTURE_SCALE)
            .expect("probe texture scale is valid");
    });

    let mut directional = Light::new_directional(Vec3::new(1.0, 0.90, 0.76), 2.4);
    directional.cast_shadows = false;
    if let Some(shadow) = &mut directional.shadow {
        shadow.map_size = SHADOW_MAP_SIZE;
        shadow.cascade_count = SHADOW_CASCADES;
        shadow.max_shadow_distance = 30.0;
        shadow.normal_bias = 0.015;
    }
    let sun = scene.add_light(directional);
    scene.edit_node(sun).set_rotation_euler(-0.75, 0.58, 0.18);

    let warm = scene.add_light(Light::new_point(Vec3::new(1.0, 0.22, 0.055), 7.0, 7.5));
    scene
        .edit_node(warm)
        .set_position_vec(Vec3::new(2.6, 1.2, 0.8));
    let cool = scene.add_light(Light::new_point(Vec3::new(0.055, 0.32, 1.0), 5.74, 7.5));
    scene
        .edit_node(cool)
        .set_position_vec(Vec3::new(-2.2, 0.4, -1.5));

    let camera_target = Vec3::new(0.0, 0.15, 0.0);
    let camera_home = Vec3::new(3.7, 2.25, 4.45);
    let camera = scene.add_camera(Camera::new_perspective(
        48.0,
        WIDTH as f32 / HEIGHT as f32,
        0.05,
    ));
    scene
        .edit_node(camera)
        .set_position_vec(camera_home)
        .look_at(camera_target);
    scene.active_camera = Some(camera);
    Ok((engine, ProbeScene { sun }))
}

fn set_phase(engine: &mut Engine, probe: &ProbeScene, enabled: bool, shadows: bool) {
    let scene = engine
        .scene_manager
        .active_scene_mut()
        .expect("relighting probe active scene disappeared");
    scene.edit_gaussian_relighting_settings(|settings| settings.set_enabled(enabled));
    scene
        .light_mut(probe.sun)
        .expect("relighting probe sun disappeared")
        .cast_shadows = shadows;
}

fn render_frame(engine: &mut Engine) -> myth::Result<()> {
    engine.update(1.0 / 60.0);
    if !engine.render_active_scene() {
        return Err(myth::errors::Error::General(
            "relighting probe could not render its active scene".into(),
        ));
    }
    engine.poll_device();
    engine.maybe_prune();
    Ok(())
}

fn summarize(trace: &SerializedGpuTrace) -> TraceSummary {
    let mut total = trace
        .samples
        .iter()
        .map(|sample| sample.total_ns)
        .collect::<Vec<_>>();
    total.sort_unstable();
    let mut pass_p50_ns = [0; PASS_NAMES.len()];
    let mut pass_p95_ns = [0; PASS_NAMES.len()];
    let mut pass_samples = [0; PASS_NAMES.len()];
    for index in 0..PASS_NAMES.len() {
        let mut values = trace
            .samples
            .iter()
            .map(|sample| sample.pass_ns[index])
            .collect::<Vec<_>>();
        values.sort_unstable();
        pass_p50_ns[index] = percentile(&values, 0.50);
        pass_p95_ns[index] = percentile(&values, 0.95);
        pass_samples[index] = trace
            .samples
            .iter()
            .filter(|sample| sample.pass_present[index])
            .count();
    }
    TraceSummary {
        total_p50_ns: percentile(&total, 0.50),
        total_p95_ns: percentile(&total, 0.95),
        pass_p50_ns,
        pass_p95_ns,
        pass_samples,
    }
}

fn trace_phase(
    engine: &mut Engine,
    probe: &ProbeScene,
    enabled: bool,
    shadows: bool,
) -> myth::Result<(SerializedGpuTrace, TraceSummary)> {
    set_phase(engine, probe, enabled, shadows);
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
    for _ in 0..WARMUP_FRAMES {
        render_frame(engine)?;
    }
    let trace = run_serialized_gpu_trace(engine, &PASS_NAMES, TRACE_FRAMES, render_frame)?;
    let summary = summarize(&trace);
    Ok((trace, summary))
}

fn print_trace(label: &str, shadows: bool, trace: &SerializedGpuTrace, summary: &TraceSummary) {
    let first_frame = trace.samples[0].renderer_frame;
    let last_frame = trace.samples[trace.samples.len() - 1].renderer_frame;
    println!(
        "GAUSSIAN_RELIGHTING_GPU version=1 phase={label} shadows={shadows} serialized=true warmup_frames={WARMUP_FRAMES} samples={} first_renderer_frame={first_frame} last_renderer_frame={last_frame} contiguous=true total_p50_ms={:.3} total_p95_ms={:.3} relighting_p50_ms={:.3} relighting_p95_ms={:.3} relighting_samples={} composite_p50_ms={:.3} composite_p95_ms={:.3} composite_samples={} shadow_2d_p50_ms={:.3} shadow_2d_p95_ms={:.3} shadow_2d_samples={} dropped={} errors={}",
        trace.samples.len(),
        summary.total_p50_ns as f64 / 1_000_000.0,
        summary.total_p95_ns as f64 / 1_000_000.0,
        summary.pass_p50_ns[0] as f64 / 1_000_000.0,
        summary.pass_p95_ns[0] as f64 / 1_000_000.0,
        summary.pass_samples[0],
        summary.pass_p50_ns[1] as f64 / 1_000_000.0,
        summary.pass_p95_ns[1] as f64 / 1_000_000.0,
        summary.pass_samples[1],
        summary.pass_p50_ns[2] as f64 / 1_000_000.0,
        summary.pass_p95_ns[2] as f64 / 1_000_000.0,
        summary.pass_samples[2],
        trace.dropped,
        trace.errors,
    );
}

fn validate_pass_contract(
    enabled: bool,
    shadows: bool,
    summary: &TraceSummary,
) -> myth::Result<()> {
    let expected_relighting = if enabled { TRACE_FRAMES } else { 0 };
    // Shadow rendering is a scene-light contract, not a relighting-owned
    // branch. Keep it live in both A/B arms so the incremental total isolates
    // the proxy/composite work while the exact shadow timing remains visible.
    let expected_shadow = if shadows { TRACE_FRAMES } else { 0 };
    if summary.pass_samples[0] != expected_relighting
        || summary.pass_samples[1] != TRACE_FRAMES
        || summary.pass_samples[2] != expected_shadow
    {
        return Err(myth::errors::Error::General(format!(
            "relighting probe pass contract failed: enabled={enabled}, shadows={shadows}, relighting={}/{expected_relighting}, composite={}/{TRACE_FRAMES}, shadow={}/{expected_shadow}",
            summary.pass_samples[0], summary.pass_samples[1], summary.pass_samples[2]
        )));
    }
    Ok(())
}

fn run_presentation_quality_gate(engine: &mut Engine, probe: &ProbeScene) -> myth::Result<()> {
    const SETTLE_FRAMES: usize = 8;
    let mut capture = |enabled| -> myth::Result<Vec<u8>> {
        set_phase(engine, probe, enabled, false);
        for _ in 0..SETTLE_FRAMES {
            render_frame(engine)?;
        }
        engine.readback_pixels()
    };
    let off = capture(false)?;
    let on = capture(true)?;
    if off.len() != on.len() || !off.len().is_multiple_of(4) {
        return Err(myth::errors::Error::General(format!(
            "relighting presentation captures have incompatible byte counts: off={}, on={}",
            off.len(),
            on.len()
        )));
    }

    let mut changed_rgb_pixels = 0_usize;
    let mut alpha_mismatches = 0_usize;
    let mut absolute_rgb_delta = 0_u64;
    let mut maximum_channel_delta = 0_u8;
    for (off_pixel, on_pixel) in off.chunks_exact(4).zip(on.chunks_exact(4)) {
        let mut pixel_changed = false;
        for channel in 0..3 {
            let delta = off_pixel[channel].abs_diff(on_pixel[channel]);
            pixel_changed |= delta != 0;
            absolute_rgb_delta += u64::from(delta);
            maximum_channel_delta = maximum_channel_delta.max(delta);
        }
        changed_rgb_pixels += usize::from(pixel_changed);
        alpha_mismatches += usize::from(off_pixel[3] != on_pixel[3]);
    }
    let total_pixels = off.len() / 4;
    if changed_rgb_pixels == 0 || changed_rgb_pixels == total_pixels || alpha_mismatches != 0 {
        return Err(myth::errors::Error::General(format!(
            "relighting presentation contract failed: changed_rgb_pixels={changed_rgb_pixels}/{total_pixels}, alpha_mismatches={alpha_mismatches}"
        )));
    }
    let mean_absolute_rgb_delta = absolute_rgb_delta as f64 / (total_pixels as f64 * 3.0 * 255.0);
    println!(
        "GAUSSIAN_RELIGHTING_QUALITY version=1 stage=post_tonemap_rgba8 settle_frames={SETTLE_FRAMES} total_pixels={total_pixels} changed_rgb_pixels={changed_rgb_pixels} unchanged_rgb_pixels={} changed_fraction={:.6} mean_absolute_rgb_delta={mean_absolute_rgb_delta:.8} maximum_channel_delta={maximum_channel_delta} alpha_mismatches={alpha_mismatches} clean=true",
        total_pixels - changed_rgb_pixels,
        changed_rgb_pixels as f64 / total_pixels as f64,
    );
    Ok(())
}

pub(crate) fn run() -> myth::Result<()> {
    let selection = ShadowSelection::from_env();
    let (mut engine, probe) = setup()?;
    let adapter = engine
        .renderer
        .wgpu_ctx()
        .and_then(|context| context.adapter_info())
        .ok_or_else(|| {
            myth::errors::Error::General("relighting probe has no GPU adapter identity".into())
        })?;
    let adapter_name = adapter.name.clone();
    let backend = adapter.backend;
    let scaled_width = ((WIDTH as f32 * TEXTURE_SCALE).round() as u32).max(1);
    let scaled_height = ((HEIGHT as f32 * TEXTURE_SCALE).round() as u32).max(1);
    let pixels = u64::from(scaled_width) * u64::from(scaled_height);
    let color_bytes = pixels * 8;
    let depth_bytes = pixels * 4;
    let shadow_bytes = u64::from(SHADOW_MAP_SIZE).pow(2) * u64::from(SHADOW_CASCADES) * 4;
    println!(
        "GAUSSIAN_RELIGHTING_RT version=1 adapter={adapter_name:?} backend={backend:?} viewport={}x{} texture_scale={TEXTURE_SCALE:.2} relighting={}x{} color_format=Rgba16Float color_bytes={color_bytes} depth_format=Depth32Float depth_bytes={depth_bytes} total_bytes={} shadow_map_size={SHADOW_MAP_SIZE} shadow_cascades={SHADOW_CASCADES} directional_shadow_bytes={shadow_bytes}",
        WIDTH,
        HEIGHT,
        scaled_width,
        scaled_height,
        color_bytes + depth_bytes,
    );

    for &shadows in selection.values() {
        let (off_trace, off) = trace_phase(&mut engine, &probe, false, shadows)?;
        validate_pass_contract(false, shadows, &off)?;
        print_trace("off", shadows, &off_trace, &off);
        let (on_trace, on) = trace_phase(&mut engine, &probe, true, shadows)?;
        validate_pass_contract(true, shadows, &on)?;
        print_trace("on", shadows, &on_trace, &on);
        println!(
            "GAUSSIAN_RELIGHTING_INCREMENTAL version=1 shadows={shadows} total_p50_ms={:.3} total_p95_ms={:.3} clean=true",
            (on.total_p50_ns as f64 - off.total_p50_ns as f64) / 1_000_000.0,
            (on.total_p95_ns as f64 - off.total_p95_ns as f64) / 1_000_000.0,
        );
    }
    run_presentation_quality_gate(&mut engine, &probe)?;
    Ok(())
}
