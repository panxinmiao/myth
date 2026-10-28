//! Application Framework Module
//!
//! This module provides the application lifecycle management and windowing integration.
//! It bridges the engine core with platform-specific window systems.
//!
//! # Architecture
//!
//! The app module follows a trait-based design:
//!
//! - [`Window`]: Platform-independent window abstraction
//! - [`AppHandler`]: User-implemented trait for application behavior
//!
//! The framework handles window creation, event loop processing, input translation,
//! and frame timing. Users only need to implement [`AppHandler`].

use crate::engine::{Engine, FrameState};
use crate::lifecycle::AppLifecycleEvent;
use crate::window::Window;

/// Trait for defining application behavior.
///
/// Implement this trait to create your application. The framework will call
/// these methods at appropriate times during the application lifecycle.
///
/// # Lifecycle
///
/// 1. [`on_window_created`](Self::on_window_created) - Configure the newly created window
/// 2. [`init`](Self::init) - Called once when the window and renderer are ready
/// 3. [`update`](Self::update) - Called each frame before rendering
/// 4. [`render`](Self::render) - Called to render the frame or customize the frame graph
///
/// # Input Handling
///
/// Use `engine.input` to query input state in [`update`](Self::update).
/// This is the standard game development paradigm and works across all backends.
///
/// For advanced use cases that require raw platform events (e.g., integrating
/// an external UI framework like egui), use [`on_event`](Self::on_event).
/// The concrete event type depends on the backend; with winit it is
/// `winit::event::WindowEvent`. Downcast via `event.downcast_ref::<T>()`.
pub trait AppHandler: Sized + 'static {
    /// Configures platform metadata before renderer initialization.
    ///
    /// The winit backend calls this once immediately after creating its window.
    /// On Windows, when initial icons are configured, this is also before the
    /// deferred first taskbar registration and visibility. Other platforms and
    /// windows without that deferral may already be visible.
    ///
    /// Use this for window metadata that cannot wait for [`init`](Self::init).
    /// No renderer or application state is available yet.
    #[allow(unused_variables)]
    fn on_window_created(window: &dyn Window) {}

    /// Initializes the application.
    ///
    /// Called once after the window is created and the renderer is initialized.
    /// Use this to set up your scene, load assets, and prepare the initial state.
    fn init(engine: &mut Engine, window: &dyn Window) -> Self;

    /// Handles raw platform events (advanced use only).
    ///
    /// Most applications should use `engine.input` in [`update`](Self::update) instead.
    ///
    /// When using the winit backend, `event` is `winit::event::WindowEvent`.
    /// Access it via `event.downcast_ref::<winit::event::WindowEvent>()`.
    ///
    /// Return `true` to consume the event (preventing default input processing),
    /// or `false` to allow normal engine input handling. In the winit backend,
    /// consuming `CloseRequested` also defers closing the window. Return true
    /// from [`should_exit`](Self::should_exit) after a save or confirmation to
    /// complete that deferred close.
    #[allow(unused_variables)]
    fn on_event(
        &mut self,
        engine: &mut Engine,
        window: &dyn Window,
        event: &dyn std::any::Any,
    ) -> bool {
        false
    }

    /// Observes a platform-independent application lifecycle transition.
    ///
    /// The engine has already invalidated held input and stale asynchronous
    /// interaction work before this callback is invoked.
    #[allow(unused_variables)]
    fn on_lifecycle_changed(
        &mut self,
        engine: &mut Engine,
        window: &dyn Window,
        event: AppLifecycleEvent,
    ) {
    }

    /// Observes an operating-system memory warning after the engine has
    /// released unprotected caches and queued renderer capacity trimming.
    #[allow(unused_variables)]
    fn on_memory_warning(&mut self, engine: &mut Engine, window: &dyn Window) {}

    /// Updates application state.
    ///
    /// Called once per frame before rendering. Use this for game logic,
    /// animations, physics updates, etc.
    #[allow(unused_variables)]
    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {}

    /// Requests a graceful frontend exit, for example after an asynchronous
    /// save prompted by a consumed window close event. The winit backend checks
    /// this after event handling and updates. Custom frontends may opt in.
    fn should_exit(&self) -> bool {
        false
    }

    /// Renders the current frame.
    ///
    /// Override this method when you need to customize the built-in frame graph.
    /// The common pattern is to call `engine.compose_frame()`, inject any custom
    /// passes via `FrameComposer::add_custom_pass(...)`, then finish with
    /// `composer.render()`.
    ///
    /// The default implementation renders the active scene with the built-in
    /// pipeline selected by the current `RenderPath`.
    #[allow(unused_variables)]
    fn render(&mut self, engine: &mut Engine, window: &dyn Window) {
        engine.render_active_scene();
    }
}

/// A minimal no-op handler for testing or as a template.
///
/// This handler does nothing but can be used to verify that
/// the engine initializes and runs correctly.
pub struct DefaultHandler;

impl AppHandler for DefaultHandler {
    fn init(_engine: &mut Engine, _window: &dyn Window) -> Self {
        Self
    }
}
