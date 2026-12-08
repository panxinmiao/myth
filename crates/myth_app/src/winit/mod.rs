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
#[cfg(target_arch = "wasm32")]
use winit::event_loop::EventLoopProxy;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
#[cfg(not(target_arch = "wasm32"))]
use winit::window::CursorGrabMode;
pub use winit::window::Window as WinitWindow;
use winit::window::{Window, WindowId};

use crate::app::AppHandler;
use crate::engine::{Engine, FrameState};
use crate::lifecycle::AppLifecycleState;
use crate::window::{CursorCaptureMode, CursorIcon, Window as WindowTrait};
#[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
use myth_core::frame_timeline::{self, FrameKeys};
use myth_core::{Error, PlatformError};
use myth_render::settings::{RendererInitConfig, RendererSettings};

pub mod input_adapter;
#[cfg(target_arch = "wasm32")]
mod web_cursor;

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

#[cfg(not(target_arch = "wasm32"))]
fn window_has_focus(window: &Window) -> bool {
    window.has_focus()
}

#[cfg(target_arch = "wasm32")]
fn window_has_focus(window: &Window) -> bool {
    use wasm_bindgen::JsCast;
    use winit::platform::web::WindowExtWebSys;

    // Winit caches canvas focus from DOM focus/blur callbacks. Browser page
    // visibility and BFCache transitions do not always deliver a matching
    // element-focus callback, so query the live DOM when application
    // lifecycle continuity is restored.
    let Some(canvas) = window.canvas() else {
        return false;
    };
    let Some(document) = canvas.owner_document() else {
        return false;
    };
    let canvas = canvas.unchecked_into::<web_sys::Element>();
    document.has_focus().unwrap_or(false)
        && document
            .active_element()
            .is_some_and(|active| active == canvas)
}

#[cfg(target_arch = "wasm32")]
const fn web_event_proves_canvas_activity(event: &WindowEvent) -> bool {
    matches!(
        event,
        WindowEvent::CursorMoved { .. }
            | WindowEvent::MouseWheel { .. }
            | WindowEvent::MouseInput {
                state: winit::event::ElementState::Pressed,
                ..
            }
            | WindowEvent::Touch(winit::event::Touch {
                phase: winit::event::TouchPhase::Started,
                ..
            })
    )
}

#[cfg(target_arch = "wasm32")]
fn web_document_is_hidden() -> bool {
    web_sys::window()
        .and_then(|window| window.document())
        .is_some_and(|document| document.visibility_state() == web_sys::VisibilityState::Hidden)
}

/// Wakes winit from DOM lifecycle signals that do not depend on an active RAF
/// chain. In particular, winit's combined visibility/intersection occlusion
/// event can miss the matching `Occluded(false)` after a fully hidden page is
/// shown again.
#[cfg(target_arch = "wasm32")]
struct WebLifecycleWake {
    document: web_sys::Document,
    window: web_sys::Window,
    callback: Closure<dyn FnMut(web_sys::Event)>,
}

#[cfg(target_arch = "wasm32")]
impl WebLifecycleWake {
    fn install(proxy: EventLoopProxy<()>) -> Result<Self, JsValue> {
        use wasm_bindgen::JsCast;

        let window =
            web_sys::window().ok_or_else(|| JsValue::from_str("browser window is unavailable"))?;
        let document = window
            .document()
            .ok_or_else(|| JsValue::from_str("browser document is unavailable"))?;
        let callback = Closure::new(move |_: web_sys::Event| {
            // The event loop may already have exited. A late DOM notification
            // is harmless and must not turn shutdown into a browser exception.
            let _ = proxy.send_event(());
        });
        let wake = Self {
            document,
            window,
            callback,
        };
        let callback = wake.callback.as_ref().unchecked_ref();
        wake.document
            .add_event_listener_with_callback("visibilitychange", callback)?;
        wake.window
            .add_event_listener_with_callback("focus", callback)?;
        wake.window
            .add_event_listener_with_callback("pageshow", callback)?;
        Ok(wake)
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for WebLifecycleWake {
    fn drop(&mut self) {
        use wasm_bindgen::JsCast;

        let callback = self.callback.as_ref().unchecked_ref();
        let _ = self
            .document
            .remove_event_listener_with_callback("visibilitychange", callback);
        let _ = self
            .window
            .remove_event_listener_with_callback("focus", callback);
        let _ = self
            .window
            .remove_event_listener_with_callback("pageshow", callback);
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Default)]
struct WebOcclusionState {
    canvas: bool,
    document: bool,
}

#[cfg(target_arch = "wasm32")]
impl WebOcclusionState {
    const fn is_occluded(&self) -> bool {
        self.canvas || self.document
    }

    fn reconcile_document_visibility(&mut self) {
        self.document = web_document_is_hidden();
    }

    fn clear_from_canvas_activity(&mut self) {
        self.canvas = false;
        self.document = false;
    }
}

// A canvas may acquire its first non-zero layout while the asynchronous WebGPU
// device/surface initialization is still pending (for example, when a dialog
// containing the canvas is opened). Winit has already updated its cached
// window size when it dispatches `Resized`, but the Engine is not available to
// consume that event yet. Retain the latest render extent so initialization
// cannot commit the stale 1x1 bootstrap surface.
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Default)]
struct PendingWebResize(Option<(u32, u32)>);

#[cfg(any(target_arch = "wasm32", test))]
impl PendingWebResize {
    fn record(&mut self, extent: (u32, u32)) {
        self.0 = Some(extent);
    }

    fn take_or_else(&mut self, fallback: impl FnOnce() -> (u32, u32)) -> (u32, u32) {
        self.0.take().unwrap_or_else(fallback)
    }
}

// ============================================================================
// Window Trait Implementation for winit::Window
// ============================================================================

/// Requests capture for this canvas and retains a modern browser's completion
/// promise. `None` means this canvas already owns capture or the browser uses
/// the legacy event-only API; acquisition still requires its DOM receipt.
#[cfg(target_arch = "wasm32")]
pub fn request_browser_pointer_lock(
    canvas: &web_sys::HtmlCanvasElement,
) -> Result<Option<js_sys::Promise>, PlatformError> {
    use wasm_bindgen::JsCast;

    let document = canvas
        .owner_document()
        .ok_or_else(|| PlatformError::WindowHandle("pointer-lock canvas has no document".into()))?;
    let element: web_sys::Element = canvas.clone().into();
    if let Some(owner) = document.pointer_lock_element() {
        return if owner == element {
            Ok(None)
        } else {
            Err(PlatformError::WindowHandle(
                "another canvas already owns pointer lock".into(),
            ))
        };
    }
    // Some web-sys bindings expose requestPointerLock as returning void even
    // when the browser returns a rejecting Promise. Keep that completion value.
    let target: &JsValue = canvas.as_ref();
    let request = js_sys::Reflect::get(target, &JsValue::from_str("requestPointerLock"))
        .and_then(|value| value.dyn_into::<js_sys::Function>())
        .map_err(|error| PlatformError::WindowHandle(format!("pointer-lock API: {error:?}")))?;
    let result = request
        .call0(target)
        .map_err(|error| PlatformError::WindowHandle(format!("pointer-lock request: {error:?}")))?;
    Ok(result.dyn_into::<js_sys::Promise>().ok())
}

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
        #[cfg(target_arch = "wasm32")]
        if web_cursor::defer(self, Some(visible), None) {
            return;
        }
        Window::set_cursor_visible(self, visible);
    }

    fn set_cursor_icon(&self, icon: CursorIcon) {
        #[cfg(target_arch = "wasm32")]
        if web_cursor::defer(self, None, Some(icon)) {
            return;
        }
        Window::set_cursor(self, winit_cursor_icon(icon));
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
                    if let Some(canvas) = self.canvas() {
                        let element: web_sys::Element = canvas.into();
                        if document.pointer_lock_element().as_ref() == Some(&element) {
                            document.exit_pointer_lock();
                        }
                    }
                }
                CursorCaptureMode::Locked => {
                    let canvas = self.canvas().ok_or_else(|| {
                        PlatformError::WindowHandle(
                            "winit Web window has no canvas for pointer lock".into(),
                        )
                    })?;
                    if let Some(pending) = request_browser_pointer_lock(&canvas)? {
                        wasm_bindgen_futures::spawn_local(async move {
                            if let Err(error) = wasm_bindgen_futures::JsFuture::from(pending).await
                            {
                                // Keep the browser's pointerlockerror receipt available
                                // without leaking a rejected request to the page.
                                log::warn!("Browser pointer-lock request failed: {error:?}");
                            }
                        });
                    }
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

fn winit_cursor_icon(icon: CursorIcon) -> winit::window::CursorIcon {
    match icon {
        CursorIcon::Default => winit::window::CursorIcon::Default,
        CursorIcon::Pointer => winit::window::CursorIcon::Pointer,
        CursorIcon::Crosshair => winit::window::CursorIcon::Crosshair,
        CursorIcon::Grab => winit::window::CursorIcon::Grab,
        CursorIcon::Grabbing => winit::window::CursorIcon::Grabbing,
        CursorIcon::Wait => winit::window::CursorIcon::Wait,
        CursorIcon::NotAllowed => winit::window::CursorIcon::NotAllowed,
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
    max_frame_delta: Duration,
    #[cfg(not(target_arch = "wasm32"))]
    window_size: Option<winit::dpi::Size>,
    #[cfg(not(target_arch = "wasm32"))]
    window_icon: Option<winit::window::Icon>,
    #[cfg(target_os = "windows")]
    taskbar_icon: Option<winit::window::Icon>,
    #[cfg(target_os = "windows")]
    transparent_child_windows: bool,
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
            max_frame_delta: Duration::from_millis(100),
            #[cfg(not(target_arch = "wasm32"))]
            window_size: None,
            #[cfg(not(target_arch = "wasm32"))]
            window_icon: None,
            #[cfg(target_os = "windows")]
            taskbar_icon: None,
            #[cfg(target_os = "windows")]
            transparent_child_windows: false,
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

    /// Caps the delta passed to the application and engine updates after a slow frame.
    /// The default is 100ms. Lifecycle resume still starts with a zero delta, and
    /// [`FrameState::time`] remains elapsed active time rather than capped update time.
    #[must_use]
    pub fn with_max_frame_delta(mut self, max_delta: Duration) -> Self {
        self.max_frame_delta = max_delta;
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    /// Sets the initial logical size of the window (only effective for native, WASM is controlled by CSS).
    #[must_use]
    pub fn with_inner_size(mut self, width: u32, height: u32) -> Self {
        self.window_size = Some(winit::dpi::LogicalSize::new(width, height).into());
        self
    }

    /// Sets the initial physical pixel size of the native window's client area.
    /// The window manager may still constrain the requested size. This and
    /// [`Self::with_inner_size`] replace each other; the last call wins.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_physical_size(mut self, width: u32, height: u32) -> Self {
        self.window_size = Some(winit::dpi::PhysicalSize::new(width, height).into());
        self
    }

    /// Sets the native window icon before the window first becomes visible.
    /// This avoids showing a default caption or taskbar icon during renderer initialization.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_window_icon(mut self, icon: Option<winit::window::Icon>) -> Self {
        self.window_icon = icon;
        self
    }

    /// Sets the Windows taskbar icon before the Shell registers the visible window.
    /// Windows uses a separate, typically larger icon from the caption icon.
    #[cfg(target_os = "windows")]
    #[must_use]
    pub fn with_taskbar_icon(mut self, icon: Option<winit::window::Icon>) -> Self {
        self.taskbar_icon = icon;
        self
    }

    /// Allows transparent native child windows to composite over the GPU surface.
    /// Disables Windows child clipping and enables parent window transparency;
    /// the renderer may still paint an entirely opaque background.
    #[cfg(target_os = "windows")]
    #[must_use]
    pub fn with_transparent_child_windows(mut self, enabled: bool) -> Self {
        self.transparent_child_windows = enabled;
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
            self.max_frame_delta,
            self.window_size,
        );
        runner.window_icon = self.window_icon;
        #[cfg(target_os = "windows")]
        {
            runner.taskbar_icon = self.taskbar_icon;
            runner.transparent_child_windows = self.transparent_child_windows;
        }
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
        let lifecycle_wake = WebLifecycleWake::install(event_loop.create_proxy()).map_err(|e| {
            Error::Platform(PlatformError::Wasm(format!(
                "failed to install browser lifecycle wake listeners: {e:?}"
            )))
        })?;

        let runner = AppRunner::<H>::new(
            self.title,
            self.init_config,
            self.render_settings,
            self.max_frame_delta,
            self.canvas_id,
            lifecycle_wake,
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
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent window and frame lifecycle flags"
)]
struct AppRunner<H: AppHandler> {
    title: String,
    init_config: RendererInitConfig,
    render_settings: RendererSettings,
    max_frame_delta: Duration,

    #[cfg(not(target_arch = "wasm32"))]
    window_size: Option<winit::dpi::Size>,
    #[cfg(not(target_arch = "wasm32"))]
    window_icon: Option<winit::window::Icon>,
    #[cfg(target_os = "windows")]
    taskbar_icon: Option<winit::window::Icon>,
    #[cfg(target_os = "windows")]
    transparent_child_windows: bool,

    #[cfg(target_arch = "wasm32")]
    canvas_id: Option<String>,

    window: Option<Arc<Window>>,
    engine: Option<Engine>,
    user_state: Option<H>,

    start_time: Instant,
    last_loop_time: Instant,
    lifecycle_state: AppLifecycleState,
    platform_suspended: bool,
    #[cfg(not(target_arch = "wasm32"))]
    occluded: bool,
    /// Keeps document visibility separate from canvas intersection so a DOM
    /// wake never makes an offscreen canvas render continuously.
    #[cfg(target_arch = "wasm32")]
    web_occlusion: WebOcclusionState,
    #[cfg(target_arch = "wasm32")]
    pending_web_resize: PendingWebResize,
    zero_dt_next_frame: bool,
    inactive_since: Option<Instant>,
    surface_recovery_retry_at: Option<Instant>,
    surface_recovery_failures: u8,

    /// WASM async initialization state
    #[cfg(target_arch = "wasm32")]
    init_state: std::rc::Rc<std::cell::RefCell<WasmInitState<H>>>,

    #[cfg(target_arch = "wasm32")]
    _web_lifecycle_wake: WebLifecycleWake,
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

// Keep input payloads out of diagnostics. These are OS callback observations;
// the last completed engine tick can precede the input-consuming update.
#[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
fn window_input_kind(event: &WindowEvent) -> Option<&'static str> {
    use winit::event::ElementState;
    match event {
        WindowEvent::KeyboardInput { event, .. } => Some(match (event.state, event.repeat) {
            (ElementState::Pressed, true) => "key_repeat",
            (ElementState::Pressed, false) => "key_pressed",
            (ElementState::Released, _) => "key_released",
        }),
        WindowEvent::MouseInput {
            state: ElementState::Pressed,
            ..
        } => Some("button_pressed"),
        WindowEvent::MouseInput {
            state: ElementState::Released,
            ..
        } => Some("button_released"),
        WindowEvent::MouseWheel { .. } => Some("wheel"),
        WindowEvent::CursorMoved { .. } => Some("cursor_motion"),
        _ => None,
    }
}

impl<H: AppHandler> AppRunner<H> {
    fn new(
        title: String,
        init_config: RendererInitConfig,
        render_settings: RendererSettings,
        max_frame_delta: Duration,
        #[cfg(not(target_arch = "wasm32"))] window_size: Option<winit::dpi::Size>,
        #[cfg(target_arch = "wasm32")] canvas_id: Option<String>,
        #[cfg(target_arch = "wasm32")] web_lifecycle_wake: WebLifecycleWake,
    ) -> Self {
        let now = Instant::now();
        Self {
            title,
            init_config,
            render_settings,
            max_frame_delta,
            #[cfg(not(target_arch = "wasm32"))]
            window_size,
            #[cfg(not(target_arch = "wasm32"))]
            window_icon: None,
            #[cfg(target_os = "windows")]
            taskbar_icon: None,
            #[cfg(target_os = "windows")]
            transparent_child_windows: false,
            #[cfg(target_arch = "wasm32")]
            canvas_id,

            window: None,
            engine: None,
            user_state: None,
            start_time: now,
            last_loop_time: now,
            lifecycle_state: AppLifecycleState::Suspended,
            platform_suspended: true,
            #[cfg(not(target_arch = "wasm32"))]
            occluded: false,
            #[cfg(target_arch = "wasm32")]
            web_occlusion: WebOcclusionState {
                document: web_document_is_hidden(),
                ..WebOcclusionState::default()
            },
            #[cfg(target_arch = "wasm32")]
            pending_web_resize: PendingWebResize::default(),
            zero_dt_next_frame: true,
            inactive_since: None,
            surface_recovery_retry_at: None,
            surface_recovery_failures: 0,
            #[cfg(target_arch = "wasm32")]
            init_state: std::rc::Rc::new(std::cell::RefCell::new(WasmInitState::default())),
            #[cfg(target_arch = "wasm32")]
            _web_lifecycle_wake: web_lifecycle_wake,
        }
    }

    fn next_frame_delta(&mut self, now: Instant) -> f32 {
        let elapsed = now.duration_since(self.last_loop_time);
        self.last_loop_time = now;
        if std::mem::take(&mut self.zero_dt_next_frame) {
            0.0
        } else {
            elapsed.min(self.max_frame_delta).as_secs_f32()
        }
    }

    #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
    fn trace_input_callback(&self, kind: &'static str) {
        let keys = self
            .engine
            .as_ref()
            .map_or_else(FrameKeys::default, |engine| {
                FrameKeys::tick(engine.frame_count())
            });
        frame_timeline::mark(keys, "winit_input", kind);
    }

    fn update_logic(&mut self) {
        if self.lifecycle_state != AppLifecycleState::Active {
            return;
        }
        let now = Instant::now();
        let total_time = now.duration_since(self.start_time).as_secs_f32();

        // Bound simulation catch-up after window dragging or a slow frame.
        let dt = self.next_frame_delta(now);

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
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        let keys = FrameKeys::tick(frame_state.frame_count.saturating_add(1));
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        frame_timeline::mark(keys, "game_update_begin", "");
        user_state.update(engine, window.as_ref(), &frame_state);
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        frame_timeline::mark(keys, "game_update_end", "");
        engine.update(dt);
    }

    fn desired_lifecycle_state(&self) -> AppLifecycleState {
        #[cfg(not(target_arch = "wasm32"))]
        let occluded = self.occluded;
        #[cfg(target_arch = "wasm32")]
        let occluded = self.web_occlusion.is_occluded();

        if self.platform_suspended {
            AppLifecycleState::Suspended
        } else if occluded {
            AppLifecycleState::Occluded
        } else {
            AppLifecycleState::Active
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn reconcile_web_lifecycle(&mut self) {
        self.web_occlusion.reconcile_document_visibility();
        let lifecycle = self.desired_lifecycle_state();
        let changed = lifecycle != self.lifecycle_state;
        self.transition_lifecycle(lifecycle);

        // A focus/pageshow wake may arrive while lifecycle is already Active
        // after the browser discarded the old RAF callback. Refresh live DOM
        // focus and always seed a new redraw chain.
        if lifecycle == AppLifecycleState::Active {
            if !changed && let (Some(window), Some(engine)) = (&self.window, &mut self.engine) {
                engine.notify_focus(window_has_focus(window));
            }
            if let Some(window) = &self.window {
                window.request_redraw();
            }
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
            WindowTrait::set_cursor_visible(window.as_ref(), true);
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
            engine.notify_focus(window_has_focus(window));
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
    #[cfg(target_arch = "wasm32")]
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: ()) {
        self.reconcile_web_lifecycle();
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        if myth_core::frame_timeline::enabled() && matches!(event, DeviceEvent::MouseMotion { .. })
        {
            self.trace_input_callback("raw_mouse_motion");
        }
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

        let size = self
            .window_size
            .unwrap_or_else(|| winit::dpi::LogicalSize::new(1280, 720).into());
        let window_attributes = Window::default_attributes()
            .with_title(&self.title)
            .with_inner_size(size)
            .with_window_icon(self.window_icon.clone());
        #[cfg(target_os = "windows")]
        let defer_taskbar = self.window_icon.is_some() || self.taskbar_icon.is_some();
        #[cfg(target_os = "windows")]
        let window_attributes = {
            use winit::platform::windows::WindowAttributesExtWindows;
            let attributes = window_attributes.with_taskbar_icon(self.taskbar_icon.clone());
            if defer_taskbar {
                // winit 0.30 calls ITaskbarList::AddTab before installing the
                // icon attributes in WM_CREATE, even for a hidden window.
                // Suppress both registration and visibility until it returns.
                attributes.with_visible(false).with_skip_taskbar(true)
            } else {
                attributes
            }
        };
        #[cfg(target_os = "windows")]
        let window_attributes = if self.transparent_child_windows {
            use winit::platform::windows::WindowAttributesExtWindows;
            window_attributes
                .with_transparent(true)
                .with_clip_children(false)
        } else {
            window_attributes
        };

        let window = event_loop
            .create_window(window_attributes)
            .expect("Failed to create window");
        H::on_window_created(&window);
        #[cfg(target_os = "windows")]
        if defer_taskbar {
            use winit::platform::windows::WindowExtWindows;
            // Creation has now installed and retained both HICONs. This must
            // be the first AddTab: showing first could also register via Shell.
            window.set_skip_taskbar(false);
            window.set_visible(true);
        }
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

        let user_state = H::init(&mut engine, window.as_ref());
        if user_state.should_exit() {
            event_loop.exit();
            return;
        }
        self.user_state = Some(user_state);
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
        self.web_occlusion.reconcile_document_visibility();
        if self.window.is_some() {
            if let Err(error) = self.resume_render_surface() {
                self.platform_suspended = true;
                log::error!("Failed to restore renderer surface after resume: {error}");
                return;
            }
            self.reconcile_web_lifecycle();
            return;
        }
        let lifecycle = self.desired_lifecycle_state();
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
        H::on_window_created(&window);
        let window = Arc::new(window);
        web_cursor::register(&window);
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
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        if myth_core::frame_timeline::enabled()
            && let Some(kind) = window_input_kind(&event)
        {
            self.trace_input_callback(kind);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let WindowEvent::Occluded(occluded) = &event {
            self.occluded = *occluded;
            let lifecycle = self.desired_lifecycle_state();
            self.transition_lifecycle(lifecycle);
        }

        #[cfg(target_arch = "wasm32")]
        if let WindowEvent::Occluded(occluded) = &event {
            if *occluded {
                if web_document_is_hidden() {
                    self.web_occlusion.document = true;
                } else {
                    self.web_occlusion.document = false;
                    self.web_occlusion.canvas = true;
                }
            } else {
                self.web_occlusion.canvas = false;
                self.web_occlusion.reconcile_document_visibility();
            }
            let lifecycle = self.desired_lifecycle_state();
            self.transition_lifecycle(lifecycle);
        }

        #[cfg(target_arch = "wasm32")]
        if web_event_proves_canvas_activity(&event)
            && self.web_occlusion.is_occluded()
            && !self.platform_suspended
            && !web_document_is_hidden()
        {
            // Real canvas pointer activity proves that the page is processing
            // foreground input. CursorMoved must recover lifecycle before it
            // reaches Input so the following press uses its current position;
            // focus itself remains driven by DOM/winit focus notifications.
            self.web_occlusion.clear_from_canvas_activity();
            let lifecycle = self.desired_lifecycle_state();
            self.transition_lifecycle(lifecycle);
        }

        #[cfg(target_arch = "wasm32")]
        let is_web_resize = matches!(event, WindowEvent::Resized(_));

        #[cfg(target_arch = "wasm32")]
        if let WindowEvent::Resized(physical_size) = &event
            && let Some(window) = &self.window
        {
            // Keep the HTML canvas backing store synchronized even before the
            // asynchronous Engine exists. The same extent is applied to the
            // WebGPU surface as soon as initialization completes.
            self.pending_web_resize
                .record(configure_web_canvas(window, *physical_size));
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
                    if !is_web_resize && let Some(window) = &self.window {
                        let (w, h) = self
                            .pending_web_resize
                            .take_or_else(|| configure_web_canvas(window, window.inner_size()));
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

        // Pointer-continuity boundaries must run before user/UI dispatch:
        // consumption can legitimately stop scene input, but must never keep
        // a previously recorded mouse button held after the cursor leaves.
        input_adapter::process_window_event_before_user_handler(&mut engine.input, &event);

        if let WindowEvent::Resized(physical_size) = &event {
            #[cfg(target_arch = "wasm32")]
            let (width, height) = self
                .pending_web_resize
                .take_or_else(|| configure_web_canvas(window, *physical_size));
            #[cfg(not(target_arch = "wasm32"))]
            let (width, height) = (physical_size.width, physical_size.height);
            engine.resize(width, height);
        }

        // Pass raw event to user via &dyn Any (platform-independent signature)
        let consumed = user_state.on_event(engine, window.as_ref(), &event);

        if engine.lifecycle_state() == AppLifecycleState::Active {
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
            input_adapter::process_window_event_after_user_handler(
                &mut engine.input,
                &event,
                coordinate_scale,
                consumed,
            );
        }

        match event {
            WindowEvent::CloseRequested if !consumed => event_loop.exit(),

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
                    #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
                    let keys = FrameKeys::tick(engine.frame_count());
                    #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
                    frame_timeline::mark(keys, "render_callback_begin", "");
                    user_state.render(engine, window.as_ref());
                    #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
                    frame_timeline::mark(keys, "render_callback_end", "");
                    engine.maybe_prune();
                    #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
                    frame_timeline::mark(keys, "redraw_end", "");
                }
            }

            _ => {}
        }
        if self
            .user_state
            .as_ref()
            .is_some_and(AppHandler::should_exit)
        {
            event_loop.exit();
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

#[cfg(test)]
mod tests {
    use super::PendingWebResize;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn frame_delta_caps_slow_frames_without_carrying_debt_and_resets_after_resume() {
        use super::{App, AppRunner, Duration};

        fn runner(app: App) -> AppRunner<crate::app::DefaultHandler> {
            AppRunner::new(
                app.title,
                app.init_config,
                app.render_settings,
                app.max_frame_delta,
                app.window_size,
            )
        }
        for (app, cap) in [
            (App::new(), 0.1),
            (
                App::new().with_max_frame_delta(Duration::from_millis(250)),
                0.25,
            ),
        ] {
            let mut runner = runner(app);
            let resumed = runner.last_loop_time + Duration::from_secs(5);
            assert_eq!(runner.next_frame_delta(resumed), 0.0);
            let slow = resumed + Duration::from_secs(2);
            assert_eq!(runner.next_frame_delta(slow), cap);
            let normal = slow + Duration::from_millis(16);
            assert_eq!(runner.next_frame_delta(normal), 0.016);
            runner.zero_dt_next_frame = true;
            assert_eq!(
                runner.next_frame_delta(normal + Duration::from_secs(5)),
                0.0
            );
        }
    }

    #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
    #[test]
    fn input_timeline_ignores_payloads_and_unrelated_events() {
        use super::window_input_kind;
        use winit::event::{DeviceId, ElementState, MouseButton, WindowEvent};
        for button in [MouseButton::Left, MouseButton::Other(17)] {
            let event = WindowEvent::MouseInput {
                device_id: DeviceId::dummy(),
                state: ElementState::Released,
                button,
            };
            assert_eq!(window_input_kind(&event), Some("button_released"));
        }
        assert_eq!(window_input_kind(&WindowEvent::RedrawRequested), None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_window_size_units_are_explicit_and_last_call_wins() {
        use super::App;
        use winit::dpi::{LogicalSize, PhysicalSize, Size};

        assert_eq!(App::new().window_size, None);
        let logical = App::new().with_inner_size(1440, 900);
        assert_eq!(
            logical.window_size,
            Some(Size::Logical(LogicalSize::new(1440., 900.)))
        );
        assert_eq!(
            logical.window_size.unwrap().to_physical::<u32>(1.25),
            PhysicalSize::new(1800, 1125)
        );
        let physical = logical.with_physical_size(1440, 900);
        assert_eq!(
            physical.window_size,
            Some(Size::Physical(PhysicalSize::new(1440, 900)))
        );
        assert_eq!(
            physical.window_size.unwrap().to_physical::<u32>(1.25),
            PhysicalSize::new(1440, 900)
        );
        assert_eq!(
            physical.with_inner_size(800, 600).window_size,
            Some(Size::Logical(LogicalSize::new(800., 600.)))
        );
    }

    #[test]
    fn pending_web_resize_keeps_the_latest_extent_until_the_engine_is_ready() {
        let mut pending = PendingWebResize::default();
        pending.record((640, 360));
        pending.record((1280, 720));

        assert_eq!(pending.take_or_else(|| (1, 1)), (1280, 720));
        assert_eq!(pending.take_or_else(|| (1920, 1080)), (1920, 1080));
    }
}
