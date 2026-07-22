//! Winit-based Application Framework
//!
//! This module provides a complete application framework built on top of the
//! [winit](https://crates.io/crates/winit) cross-platform windowing library.
//!
//! # Overview
//!
//! The framework consists of:
//!
//! - [`App`]: Builder for configuring and launching applications
//! - [`AppHandler`]: Trait that users implement to define application behavior
//! - [`AppRunner`]: Internal event loop handler (not exposed publicly)

use std::sync::Arc;
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use glam::Vec2;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
#[cfg(not(target_arch = "wasm32"))]
use winit::window::CursorGrabMode;
pub use winit::window::Window as WinitWindow;
use winit::window::{Window, WindowId};

use crate::app::AppHandler;
use crate::engine::{Engine, FrameState};
use crate::lifecycle::AppLifecycleState;
use crate::window::{CursorCaptureMode, Window as WindowTrait};
use myth_core::{Error, PlatformError};
use myth_render::settings::{RendererInitConfig, RendererSettings};

pub mod input_adapter;

// ============================================================================
// Device Detection (WASM / Native)
// ============================================================================

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(
    inline_js = "export function is_mobile_device() { return /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent); }"
)]
extern "C" {
    pub fn is_mobile_device() -> bool;
}

#[cfg(target_arch = "wasm32")]
fn effective_web_dpr(web_window: &web_sys::Window) -> f64 {
    let dpr = web_window.device_pixel_ratio();
    if is_mobile_device() {
        dpr.min(1.5)
    } else {
        dpr
    }
}

#[cfg(target_arch = "wasm32")]
fn configure_web_canvas(
    window: &Window,
    physical_size: winit::dpi::PhysicalSize<u32>,
) -> (u32, u32) {
    use winit::platform::web::WindowExtWebSys;

    let scale_factor = window.scale_factor().max(f64::EPSILON);
    let target_dpr = web_sys::window()
        .as_ref()
        .map_or(scale_factor, effective_web_dpr);
    let logical_width = f64::from(physical_size.width) / scale_factor;
    let logical_height = f64::from(physical_size.height) / scale_factor;
    let width = (logical_width * target_dpr).round().max(1.0) as u32;
    let height = (logical_height * target_dpr).round().max(1.0) as u32;
    if let Some(canvas) = window.canvas() {
        canvas.set_width(width);
        canvas.set_height(height);
    }
    (width, height)
}

// ============================================================================
// Window Trait Implementation for winit::Window
// ============================================================================

impl WindowTrait for Window {
    fn set_title(&self, title: &str) {
        Window::set_title(self, title);

        #[cfg(target_arch = "wasm32")]
        crate::platform::web::update_status_text(title);
    }

    fn inner_size(&self) -> Vec2 {
        let size = Window::inner_size(self);
        Vec2::new(size.width as f32, size.height as f32)
    }

    fn scale_factor(&self) -> f32 {
        Window::scale_factor(self) as f32
    }

    fn request_redraw(&self) {
        Window::request_redraw(self);
    }

    fn set_cursor_visible(&self, visible: bool) {
        Window::set_cursor_visible(self, visible);
    }

    fn set_cursor_capture(&self, mode: CursorCaptureMode) -> Result<(), PlatformError> {
        #[cfg(target_arch = "wasm32")]
        {
            use winit::platform::web::WindowExtWebSys;

            match mode {
                CursorCaptureMode::None => {
                    let document = web_sys::window()
                        .and_then(|window| window.document())
                        .ok_or_else(|| {
                            PlatformError::WindowHandle(
                                "browser document is unavailable for pointer-lock release".into(),
                            )
                        })?;
                    document.exit_pointer_lock();
                }
                CursorCaptureMode::Locked => {
                    let canvas = self.canvas().ok_or_else(|| {
                        PlatformError::WindowHandle(
                            "winit Web window has no canvas for pointer lock".into(),
                        )
                    })?;
                    canvas.request_pointer_lock();
                }
            }
            // Browser acquisition is asynchronous. Callers that need to know
            // when it actually completes must observe pointerlockchange and
            // pointerlockerror rather than treating this request as an ack.
            return Ok(());
        }

        #[cfg(not(target_arch = "wasm32"))]
        let result = match mode {
            CursorCaptureMode::None => Window::set_cursor_grab(self, CursorGrabMode::None),
            CursorCaptureMode::Locked => Window::set_cursor_grab(self, CursorGrabMode::Locked),
        };
        #[cfg(not(target_arch = "wasm32"))]
        result.map_err(|error| PlatformError::WindowHandle(error.to_string()))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ============================================================================
// App Builder
// ============================================================================

/// Application builder for configuring and launching the engine.
pub struct App {
    title: String,
    init_config: RendererInitConfig,
    render_settings: RendererSettings,
    #[cfg(not(target_arch = "wasm32"))]
    window_size: Option<(u32, u32)>,
    #[cfg(target_arch = "wasm32")]
    canvas_id: Option<String>,
}

impl App {
    /// Creates a new application builder with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            title: "Myth Engine".into(),
            init_config: RendererInitConfig::default(),
            render_settings: RendererSettings::default(),
            #[cfg(not(target_arch = "wasm32"))]
            window_size: None,
            #[cfg(target_arch = "wasm32")]
            canvas_id: None,
        }
    }

    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Sets the static GPU initialization configuration.
    #[must_use]
    pub fn with_init_config(mut self, config: RendererInitConfig) -> Self {
        self.init_config = config;
        self
    }

    /// Sets the runtime rendering settings.
    #[must_use]
    pub fn with_settings(mut self, settings: RendererSettings) -> Self {
        self.render_settings = settings;
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    /// Sets the initial logical size of the window (only effective for native, WASM is controlled by CSS).
    #[must_use]
    pub fn with_inner_size(mut self, width: u32, height: u32) -> Self {
        self.window_size = Some((width, height));
        self
    }

    #[cfg(target_arch = "wasm32")]
    /// Sets the HTML canvas element ID to use for rendering (WASM only).
    #[must_use]
    pub fn with_canvas_id(mut self, id: impl Into<String>) -> Self {
        self.canvas_id = Some(id.into());
        self
    }

    /// Runs the application with the specified handler.
    ///
    /// This method blocks until the application exits. The event loop
    /// takes ownership of the current thread.
    ///
    /// # Type Parameters
    ///
    /// * `H` - The application handler type implementing [`AppHandler`]
    ///
    /// # Errors
    ///
    /// Returns an error if event loop creation or execution fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run<H: AppHandler>(self) -> myth_core::Result<()> {
        let event_loop = EventLoop::new()
            .map_err(|e| Error::Platform(PlatformError::EventLoop(e.to_string())))?;
        event_loop.set_control_flow(ControlFlow::Wait);

        let mut runner = AppRunner::<H>::new(
            self.title,
            self.init_config,
            self.render_settings,
            self.window_size,
        );
        event_loop
            .run_app(&mut runner)
            .map_err(|e| Error::Platform(PlatformError::EventLoop(e.to_string())))
    }

    /// Runs the application with the specified handler (WASM version).
    ///
    /// On WASM, this spawns an async task and returns immediately.
    /// The event loop runs via requestAnimationFrame.
    #[cfg(target_arch = "wasm32")]
    pub fn run<H: AppHandler>(self) -> myth_core::Result<()> {
        use winit::platform::web::EventLoopExtWebSys;

        let event_loop = EventLoop::new()
            .map_err(|e| Error::Platform(PlatformError::EventLoop(e.to_string())))?;
        event_loop.set_control_flow(ControlFlow::Wait);

        let runner = AppRunner::<H>::new(
            self.title,
            self.init_config,
            self.render_settings,
            self.canvas_id,
        );
        event_loop.spawn_app(runner);

        Ok(())
    }
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Internal AppRunner
// ============================================================================

/// Internal application runner that implements winit's `ApplicationHandler`.
struct AppRunner<H: AppHandler> {
    title: String,
    init_config: RendererInitConfig,
    render_settings: RendererSettings,

    #[cfg(not(target_arch = "wasm32"))]
    window_size: Option<(u32, u32)>,

    #[cfg(target_arch = "wasm32")]
    canvas_id: Option<String>,

    window: Option<Arc<Window>>,
    engine: Option<Engine>,
    user_state: Option<H>,

    start_time: Instant,
    last_loop_time: Instant,
    lifecycle_state: AppLifecycleState,
    platform_suspended: bool,
    occluded: bool,
    zero_dt_next_frame: bool,
    inactive_since: Option<Instant>,
    surface_recovery_retry_at: Option<Instant>,
    surface_recovery_failures: u8,

    /// WASM async initialization state
    #[cfg(target_arch = "wasm32")]
    init_state: std::rc::Rc<std::cell::RefCell<WasmInitState<H>>>,
}

/// State for WASM async initialization
#[cfg(target_arch = "wasm32")]
struct WasmInitState<H: AppHandler> {
    pending: bool,
    result: Option<(Engine, H)>,
}

#[cfg(target_arch = "wasm32")]
impl<H: AppHandler> Default for WasmInitState<H> {
    fn default() -> Self {
        Self {
            pending: false,
            result: None,
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl<H: AppHandler> WasmInitState<H> {
    fn try_take_result(&mut self) -> Option<(Engine, H)> {
        self.result.take()
    }
}

impl<H: AppHandler> AppRunner<H> {
    fn new(
        title: String,
        init_config: RendererInitConfig,
        render_settings: RendererSettings,
        #[cfg(not(target_arch = "wasm32"))] window_size: Option<(u32, u32)>,
        #[cfg(target_arch = "wasm32")] canvas_id: Option<String>,
    ) -> Self {
        let now = Instant::now();
        Self {
            title,
            init_config,
            render_settings,
            #[cfg(not(target_arch = "wasm32"))]
            window_size,
            #[cfg(target_arch = "wasm32")]
            canvas_id,

            window: None,
            engine: None,
            user_state: None,
            start_time: now,
            last_loop_time: now,
            lifecycle_state: AppLifecycleState::Suspended,
            platform_suspended: true,
            occluded: false,
            zero_dt_next_frame: true,
            inactive_since: None,
            surface_recovery_retry_at: None,
            surface_recovery_failures: 0,
            #[cfg(target_arch = "wasm32")]
            init_state: std::rc::Rc::new(std::cell::RefCell::new(WasmInitState::default())),
        }
    }

    fn update_logic(&mut self) {
        if self.lifecycle_state != AppLifecycleState::Active {
            return;
        }
        let now = Instant::now();
        let total_time = now.duration_since(self.start_time).as_secs_f32();

        // Limiting max dt to 100ms to prevent death spiral from window dragging or tab switching
        let raw_dt = now.duration_since(self.last_loop_time).as_secs_f32();
        let dt = if std::mem::take(&mut self.zero_dt_next_frame) {
            0.0
        } else {
            raw_dt.min(0.1)
        };

        self.last_loop_time = now;

        let (Some(window), Some(engine), Some(user_state)) =
            (&self.window, &mut self.engine, &mut self.user_state)
        else {
            return;
        };

        let frame_state = FrameState {
            time: total_time,
            dt,
            frame_count: engine.frame_count(),
        };

        // Pass &dyn WindowTrait (winit::Window implements our Window trait)
        user_state.update(engine, window.as_ref(), &frame_state);
        engine.update(dt);
    }

    fn desired_lifecycle_state(&self) -> AppLifecycleState {
        if self.platform_suspended {
            AppLifecycleState::Suspended
        } else if self.occluded {
            AppLifecycleState::Occluded
        } else {
            AppLifecycleState::Active
        }
    }

    fn transition_lifecycle(&mut self, state: AppLifecycleState) {
        if self.lifecycle_state == state {
            return;
        }

        let previous = self.lifecycle_state;
        let now = Instant::now();
        if previous == AppLifecycleState::Active && state != AppLifecycleState::Active {
            self.inactive_since = Some(now);
        } else if previous != AppLifecycleState::Active && state == AppLifecycleState::Active {
            if let Some(inactive_since) = self.inactive_since.take() {
                self.start_time += now.duration_since(inactive_since);
            }
            self.zero_dt_next_frame = true;
        }
        self.last_loop_time = now;
        self.lifecycle_state = state;

        if state != AppLifecycleState::Active
            && let Some(window) = &self.window
        {
            self.surface_recovery_retry_at = None;
            self.surface_recovery_failures = 0;
            if let Err(error) = window.set_cursor_capture(CursorCaptureMode::None) {
                log::warn!("Failed to release cursor capture while pausing: {error}");
            }
            window.set_cursor_visible(true);
        }

        self.synchronize_engine_lifecycle();
    }

    fn synchronize_engine_lifecycle(&mut self) {
        let (Some(window), Some(engine), Some(user_state)) =
            (&self.window, &mut self.engine, &mut self.user_state)
        else {
            return;
        };
        let event = engine.notify_lifecycle(self.lifecycle_state);
        if self.lifecycle_state == AppLifecycleState::Active {
            engine.notify_focus(window.has_focus());
        }
        if let Some(event) = event {
            user_state.on_lifecycle_changed(engine, window.as_ref(), event);
        }
    }

    fn resume_render_surface(&mut self) -> myth_core::Result<()> {
        let (Some(window), Some(engine)) = (&self.window, &mut self.engine) else {
            return Ok(());
        };
        engine.resume_surface(Arc::clone(window))
    }

    fn recover_render_surface_if_needed(&mut self) -> myth_core::Result<()> {
        let (Some(window), Some(engine)) = (&self.window, &mut self.engine) else {
            return Ok(());
        };
        if engine
            .renderer
            .recover_surface_if_needed(Arc::clone(window))?
        {
            log::info!("Recovered a lost renderer surface");
        }
        Ok(())
    }
}

impl<H: AppHandler> ApplicationHandler for AppRunner<H> {
    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if self.lifecycle_state == AppLifecycleState::Active
            && let Some(engine) = &mut self.engine
        {
            input_adapter::process_device_event(&mut engine.input, &event);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.platform_suspended = false;
        let lifecycle = self.desired_lifecycle_state();
        if self.window.is_some() {
            if let Err(error) = self.resume_render_surface() {
                self.platform_suspended = true;
                log::error!("Failed to restore renderer surface after resume: {error}");
                return;
            }
            self.transition_lifecycle(lifecycle);
            return;
        }
        self.transition_lifecycle(lifecycle);

        let (width, height) = self.window_size.unwrap_or((1280, 720));
        let window_attributes = Window::default_attributes()
            .with_title(&self.title)
            .with_inner_size(winit::dpi::LogicalSize::new(width, height));

        let window = event_loop
            .create_window(window_attributes)
            .expect("Failed to create window");
        let window = Arc::new(window);
        self.window = Some(window.clone());

        log::info!("Initializing Renderer Backend...");

        let mut engine = Engine::new(self.init_config.clone(), self.render_settings.clone());
        let size = window.inner_size();

        if let Err(e) = pollster::block_on(engine.init(window.clone(), size.width, size.height)) {
            log::error!("Fatal Renderer Error: {e}");
            event_loop.exit();
            return;
        }

        self.user_state = Some(H::init(&mut engine, window.as_ref()));
        self.engine = Some(engine);
        self.synchronize_engine_lifecycle();

        let now = Instant::now();
        self.start_time = now;
        self.last_loop_time = now;
        self.inactive_since = None;
        self.zero_dt_next_frame = true;
    }

    #[cfg(target_arch = "wasm32")]
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        use wasm_bindgen::JsCast;
        use winit::platform::web::WindowAttributesExtWebSys;

        self.platform_suspended = false;
        let lifecycle = self.desired_lifecycle_state();
        if self.window.is_some() {
            if let Err(error) = self.resume_render_surface() {
                self.platform_suspended = true;
                log::error!("Failed to restore renderer surface after resume: {error}");
                return;
            }
            self.transition_lifecycle(lifecycle);
            return;
        }
        self.transition_lifecycle(lifecycle);

        let web_window = web_sys::window().expect("No window found");
        let document = web_window.document().expect("No document found");

        let canvas_id = self.canvas_id.as_deref().unwrap_or("myth-canvas");

        let canvas = document
            .get_element_by_id(canvas_id)
            .unwrap_or_else(|| panic!("Canvas element '{canvas_id}' not found"))
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("Element is not a canvas");

        canvas.set_attribute("tabindex", "0").ok();
        canvas.focus().ok();

        let dpr = effective_web_dpr(&web_window);
        if dpr < web_window.device_pixel_ratio() {
            log::info!("📱 Mobile device detected. Clamping initial DPR to {dpr:.2}");
        }

        let width = (f64::from(canvas.client_width()) * dpr) as u32;
        let height = (f64::from(canvas.client_height()) * dpr) as u32;
        canvas.set_width(width.max(1));
        canvas.set_height(height.max(1));

        let window_attributes = Window::default_attributes()
            .with_title(&self.title)
            .with_canvas(Some(canvas.clone()));

        let window = event_loop
            .create_window(window_attributes)
            .expect("Failed to create window");
        let window = Arc::new(window);
        self.window = Some(window.clone());

        log::info!("Initializing WebGPU Renderer Backend...");

        let render_settings = self.render_settings.clone();
        let init_config = self.init_config.clone();
        let init_state = self.init_state.clone();
        let window_clone = window.clone();
        let initial_extent = (width.max(1), height.max(1));

        wasm_bindgen_futures::spawn_local(async move {
            let mut engine = Engine::new(init_config, render_settings);
            let (w, h) = initial_extent;

            match engine.init(window_clone.clone(), w, h).await {
                Ok(()) => {
                    log::info!("WebGPU initialization successful");
                    let user_state = H::init(&mut engine, window_clone.as_ref());
                    init_state.borrow_mut().result = Some((engine, user_state));

                    window_clone.request_redraw();
                }
                Err(e) => {
                    log::error!("Fatal Renderer Error: {e}");
                    panic!("Failed to initialize engine: {e}");
                }
            }
        });

        self.init_state.borrow_mut().pending = true;

        let now = Instant::now();
        self.start_time = now;
        self.last_loop_time = now;
        self.inactive_since = None;
        self.zero_dt_next_frame = true;
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        self.platform_suspended = true;
        let lifecycle = self.desired_lifecycle_state();
        self.transition_lifecycle(lifecycle);
    }

    fn memory_warning(&mut self, _event_loop: &ActiveEventLoop) {
        let (Some(window), Some(engine), Some(user_state)) =
            (&self.window, &mut self.engine, &mut self.user_state)
        else {
            return;
        };
        engine.handle_memory_pressure();
        user_state.on_memory_warning(engine, window.as_ref());
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let WindowEvent::Occluded(occluded) = &event {
            self.occluded = *occluded;
            let lifecycle = self.desired_lifecycle_state();
            self.transition_lifecycle(lifecycle);
        }

        #[cfg(target_arch = "wasm32")]
        {
            if self.engine.is_none() {
                let result = {
                    match self.init_state.try_borrow_mut() {
                        Ok(mut state) => state.try_take_result(),
                        Err(_) => return,
                    }
                };

                if let Some((mut engine, user_state)) = result {
                    if let Some(window) = &self.window {
                        let size = window.inner_size();
                        let (w, h) = configure_web_canvas(window, size);
                        engine.resize(w, h);
                        log::trace!("Resized to {w}x{h} after init");
                    }

                    self.engine = Some(engine);
                    self.user_state = Some(user_state);
                    self.synchronize_engine_lifecycle();
                    log::trace!("Engine initialization completed, starting render loop");
                } else {
                    return;
                }
            }
        }

        let (Some(window), Some(engine), Some(user_state)) =
            (&self.window, &mut self.engine, &mut self.user_state)
        else {
            return;
        };

        // Focus loss must release held state even when a UI layer consumes the
        // raw event before the normal input adapter sees it.
        if let WindowEvent::Focused(focused) = &event {
            engine.notify_focus(*focused);
        }

        if let WindowEvent::Resized(physical_size) = &event {
            #[cfg(target_arch = "wasm32")]
            let (width, height) = configure_web_canvas(window, *physical_size);
            #[cfg(not(target_arch = "wasm32"))]
            let (width, height) = (physical_size.width, physical_size.height);
            engine.resize(width, height);
        }

        // Pass raw event to user via &dyn Any (platform-independent signature)
        let consumed = user_state.on_event(engine, window.as_ref(), &event);

        if !consumed && engine.lifecycle_state() == AppLifecycleState::Active {
            #[cfg(target_arch = "wasm32")]
            let coordinate_scale = {
                let window_size = window.inner_size();
                let (render_width, render_height) = engine.size();
                Vec2::new(
                    render_width as f32 / window_size.width.max(1) as f32,
                    render_height as f32 / window_size.height.max(1) as f32,
                )
            };
            #[cfg(not(target_arch = "wasm32"))]
            let coordinate_scale = Vec2::ONE;
            input_adapter::process_window_event(&mut engine.input, &event, coordinate_scale);
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),

            WindowEvent::RedrawRequested => {
                if self.lifecycle_state != AppLifecycleState::Active {
                    return;
                }
                match self.recover_render_surface_if_needed() {
                    Ok(()) => {
                        self.surface_recovery_retry_at = None;
                        self.surface_recovery_failures = 0;
                    }
                    Err(error) => {
                        self.surface_recovery_failures =
                            self.surface_recovery_failures.saturating_add(1);
                        let exponent = self.surface_recovery_failures.saturating_sub(1).min(5);
                        let retry_delay = Duration::from_secs(1_u64 << exponent);
                        self.surface_recovery_retry_at = Some(Instant::now() + retry_delay);
                        log::error!(
                            "Failed to recover renderer surface: {error}; retrying in {retry_delay:?}"
                        );
                        return;
                    }
                }
                self.update_logic();

                if let (Some(window), Some(engine), Some(user_state)) =
                    (&self.window, &mut self.engine, &mut self.user_state)
                {
                    user_state.render(engine, window.as_ref());
                    engine.maybe_prune();
                }
            }

            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.lifecycle_state == AppLifecycleState::Active
            && self.engine.is_some()
            && let Some(window) = &self.window
        {
            if let Some(retry_at) = self.surface_recovery_retry_at {
                if Instant::now() < retry_at {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(retry_at));
                    return;
                }
                self.surface_recovery_retry_at = None;
            }
            event_loop.set_control_flow(ControlFlow::Wait);
            window.request_redraw();
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}
