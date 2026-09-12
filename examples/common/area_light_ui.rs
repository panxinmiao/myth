//! Small UI adapter shared by the rectangular-light examples.

use std::any::Any;

use myth::prelude::*;
use myth::render::ClusteredShadingMode;
use myth_egui::{UiPass, egui};

pub fn new_ui(engine: &Engine, window: &dyn Window) -> UiPass {
    let ctx = engine.renderer.wgpu_ctx().expect("initialized renderer");
    let mut ui = UiPass::new(&ctx.device, ctx.surface_view_format, winit_window(window));
    resize_ui(&mut ui, engine, window);
    ui
}

pub fn winit_window(window: &dyn Window) -> &winit::window::Window {
    window.as_any().downcast_ref().expect("winit window")
}

fn resize_ui(ui: &mut UiPass, engine: &Engine, window: &dyn Window) {
    let (width, height) = engine.size();
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    ui.resize(width, height, width as f32 / logical_width.max(1.0));
}

pub fn on_event(ui: &mut UiPass, engine: &Engine, window: &dyn Window, event: &dyn Any) -> bool {
    let Some(event) = event.downcast_ref::<winit::event::WindowEvent>() else {
        return false;
    };
    if matches!(event, winit::event::WindowEvent::Resized(_)) {
        resize_ui(ui, engine, window);
    }
    ui.handle_input(winit_window(window), event)
}

pub fn apply_clustered(engine: &mut Engine, enabled: bool) {
    let mode = if enabled {
        ClusteredShadingMode::ForceOn
    } else {
        ClusteredShadingMode::ForceOff
    };
    if engine.renderer.settings().clustered_shading != mode {
        let mut settings = engine.renderer.settings().clone();
        settings.clustered_shading = mode;
        engine.renderer.update_settings(settings);
    }
}

pub fn panel(context: &egui::Context, title: &'static str, contents: impl FnOnce(&mut egui::Ui)) {
    egui::Window::new(title)
        // Leave room for gallery navigation and keep narrow-screen artwork
        // visible; all controls remain available by expanding the title bar.
        .default_pos(egui::pos2(18.0, 68.0))
        .default_open(context.content_rect().width() >= 700.0)
        .default_width(252.0)
        .resizable(false)
        .frame(
            egui::Frame::window(&context.global_style())
                .fill(egui::Color32::from_rgba_unmultiplied(12, 17, 24, 235)),
        )
        .show(context, contents);
}

/// Native-only deterministic capture of the same scene used by the app. The
/// caller supplies its normal render path, including any GPU light injection.
#[cfg(not(target_arch = "wasm32"))]
pub fn capture_if_requested(
    prepare: impl FnOnce(&mut Engine, f32) -> Box<dyn FnMut(&mut Engine)>,
) -> myth::Result<bool> {
    use std::path::PathBuf;

    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if !arguments.iter().any(|argument| argument == "--capture") {
        return Ok(false);
    }
    let mut path = None;
    let mut time = 4.0_f32;
    let mut args = arguments.iter();
    while let Some(argument) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| myth::Error::General(format!("Missing value for {argument}")))?;
        match argument.as_str() {
            "--capture" => path = Some(PathBuf::from(value)),
            "--time" => {
                time = value.parse().map_err(|_| {
                    myth::Error::General("Capture time must be a finite nonnegative number".into())
                })?;
            }
            _ => {
                return Err(myth::Error::General(format!(
                    "Unknown capture option: {argument}"
                )));
            }
        }
    }
    if !time.is_finite() || time < 0.0 {
        return Err(myth::Error::General(
            "Capture time must be finite and nonnegative".into(),
        ));
    }
    let path = path.expect("--capture was parsed");
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(myth::AssetError::from)?;
    }
    let (width, height) = (1280, 800);
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            clustered_shading: ClusteredShadingMode::ForceOn,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(width, height, None))?;
    let mut render = prepare(&mut engine, time);
    if let Some(scene) = engine.scene_manager.active_scene_mut() {
        let _ = scene.edit_main_camera_bundle(|_, camera| {
            camera.set_aspect(width as f32 / height as f32);
        });
    }
    // Four warmup frames and one captured frame, all at exactly the same time.
    for _ in 0..5 {
        engine.update(0.0);
        render(&mut engine);
    }
    let pixels = engine.readback_pixels()?;
    image::save_buffer_with_format(
        &path,
        &pixels,
        width,
        height,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|error| myth::Error::General(format!("Failed to save capture: {error}")))?;
    println!(
        "Saved {} ({width}x{height}, time {time:.3}s, no UI)",
        path.display()
    );
    Ok(true)
}
