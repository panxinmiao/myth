//! Native window acceptance. Run explicitly on an interactive Windows desktop.
#![cfg(all(feature = "winit", target_os = "windows"))]

use std::sync::Arc;
use std::time::{Duration, Instant};

use myth_app::Engine;
use myth_render::core::FrameReadbackPixelFormat;
use myth_render::graph::core::{RdgAttemptOutcome, RdgRenderTargetKind};
use myth_render::{GpuDrivenMode, RenderPath, ViewOutput, ViewOutputKind};
use myth_scene::Camera;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::platform::windows::EventLoopBuilderExtWindows;
use winit::window::{Window, WindowId};

const RESTORED: PhysicalSize<u32> = PhysicalSize::new(300, 200);

/// Read the graph's color and check the separate queue and surface-present observations.
fn draw(engine: &mut Engine, rgb: [u8; 3]) -> ViewOutput {
    let [r, g, b] = rgb.map(|c| f32::from(c) / 255.0);
    engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .set_background_color(r, g, b);
    engine.update(1.0 / 60.0);
    let capture = engine.request_frame_readback().unwrap();
    let output = engine
        .compose_frame()
        .unwrap()
        .render_with_output()
        .unwrap();
    let graph = engine.renderer.latest_rdg_diagnostics().unwrap();
    assert_eq!(graph.renderer_frame(), Some(engine.frame_count()));
    assert_eq!(graph.outcome(), RdgAttemptOutcome::Submitted);
    assert_eq!(graph.target(), Some(RdgRenderTargetKind::Surface));
    assert!(graph.executed_passes() > 0 && graph.queue_submitted() && graph.presented());
    assert_eq!(output.kind, ViewOutputKind::SurfaceTransient);
    assert_eq!(engine.default_view.output(), Some(output));
    assert_eq!(
        output.submission_serial,
        engine.default_view.submission_serial()
    );

    engine
        .renderer
        .device()
        .unwrap()
        .poll(myth_render::wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(10)),
        })
        .unwrap();
    let frame = engine.try_take_frame_readback(capture).unwrap().unwrap();
    assert_eq!((frame.width, frame.height), (output.width, output.height));
    let center = ((frame.height / 2 * frame.width + frame.width / 2) * 4) as usize;
    let mut pixel: [u8; 3] = frame.pixels[center..center + 3].try_into().unwrap();
    if frame.pixel_format == FrameReadbackPixelFormat::Bgra8 {
        pixel.swap(0, 2);
    }
    assert_eq!(pixel, rgb);
    eprintln!(
        "tick {}: surface present returned, generation {}, submission {}, graph RGB {pixel:?}",
        engine.frame_count(),
        output.target_generation,
        output.submission_serial
    );
    output
}

fn skip_zero_extent(engine: &mut Engine) {
    let serial = engine.default_view.submission_serial();
    // Win32 can retain a nonzero client extent when minimized. Force the
    // zero-size render input while the real swapchain is still allocated.
    let prior_graph = engine
        .renderer
        .latest_rdg_diagnostics()
        .unwrap()
        .attempt_id();
    let capture = engine.request_frame_readback().unwrap();
    engine.resize(0, 0);
    engine.update(1.0 / 60.0);
    assert!(!engine.render_active_scene());
    assert_eq!(engine.default_view.output(), None);
    assert_eq!(engine.default_view.submission_serial(), serial);
    assert!(!engine.frame_readback_was_submitted(capture).unwrap());
    assert!(engine.cancel_frame_readback(capture));
    let latest = engine.renderer.latest_rdg_diagnostics().unwrap();
    assert!(
        latest.attempt_id() == prior_graph || (!latest.queue_submitted() && !latest.presented())
    );
    eprintln!(
        "tick {} skipped: latest graph tick {:?}, view submission {}",
        engine.frame_count(),
        latest.renderer_frame(),
        engine.default_view.submission_serial()
    );
}

#[derive(Default)]
struct WindowCase {
    engine: Engine,
    window: Option<Arc<Window>>,
    first: Option<ViewOutput>,
    finished: bool,
}

impl ApplicationHandler for WindowCase {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = Arc::new(
            events
                .create_window(
                    Window::default_attributes()
                        .with_title("Myth window output history")
                        .with_inner_size(PhysicalSize::new(240, 160)),
                )
                .unwrap(),
        );
        let size = window.inner_size();
        pollster::block_on(self.engine.init(window.clone(), size.width, size.height)).unwrap();
        if let Some(adapter) = self.engine.renderer.wgpu_ctx().unwrap().adapter_info() {
            eprintln!("window adapter: {} ({:?})", adapter.name, adapter.backend);
        }
        let scene = self.engine.scene_manager.create_active();
        scene.active_camera = Some(scene.add_camera(Camera::new_perspective(45.0, 1.5, 0.1)));
        window.request_redraw();
        self.window = Some(window);
        events.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_secs(15),
        ));
    }

    fn new_events(&mut self, events: &ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::ResumeTimeReached { .. }) {
            events.exit();
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(window) = &self.window else { return };
        match event {
            WindowEvent::RedrawRequested if self.first.is_none() => {
                let first = draw(&mut self.engine, [255, 0, 0]);
                self.first = Some(first);
                skip_zero_extent(&mut self.engine);
                let _ = window.request_inner_size(RESTORED);
            }
            WindowEvent::Resized(size) if self.first.is_some() && size == RESTORED => {
                self.engine.resize(size.width, size.height);
                window.request_redraw();
            }
            WindowEvent::RedrawRequested
                if self.engine.size() == (RESTORED.width, RESTORED.height) && !self.finished =>
            {
                let first = self.first.unwrap();
                let restored = draw(&mut self.engine, [0, 255, 0]);
                assert_eq!(
                    (restored.width, restored.height),
                    (RESTORED.width, RESTORED.height)
                );
                assert_eq!(restored.view_id, first.view_id);
                assert_eq!(
                    restored.scene_frame.scene_id(),
                    first.scene_frame.scene_id()
                );
                assert!(restored.scene_frame.publication() > first.scene_frame.publication());
                assert!(restored.target_generation > first.target_generation);
                assert_eq!(restored.submission_serial, first.submission_serial + 1);
                self.finished = true;
                events.exit();
            }
            WindowEvent::CloseRequested => events.exit(),
            _ => {}
        }
    }
}

#[test]
#[ignore = "requires an interactive Windows desktop and a GPU-backed winit surface"]
fn window_resize_skips_then_presents_the_next_view_once() {
    let events = EventLoop::builder().with_any_thread(true).build().unwrap();
    let mut case = WindowCase::default();
    case.engine
        .renderer
        .set_render_path(RenderPath::BasicForward);
    case.engine.renderer.set_gpu_driven_mode(GpuDrivenMode::Off);
    events.run_app(&mut case).unwrap();
    assert!(
        case.finished,
        "window closed or timed out before the resized frame"
    );
}
