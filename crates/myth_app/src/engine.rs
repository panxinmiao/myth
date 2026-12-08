//! Engine Core Module
//!
//! This module contains [`Engine`], the central coordinator of the rendering engine.
//! It is a pure engine instance without any window management logic, allowing it to be
//! driven by different frontends (Winit, Python bindings, WebAssembly, etc.).
//!
//! # Architecture
//!
//! The engine follows a clean separation of concerns:
//!
//! - **Renderer**: Handles all GPU operations and rendering pipeline
//! - **`SceneManager`**: Manages multiple scenes and their lifecycles
//! - **`AssetServer`**: Centralized asset storage and loading
//! - **Input**: Unified input state management
//!
//! # Example
//!
//! ```rust,ignore
//! use myth_app::{Engine, RendererInitConfig, RendererSettings};
//!
//! // Create engine with custom settings
//! let mut engine = Engine::new(RendererInitConfig::default(), RendererSettings::default());
//!
//! // Initialize GPU context with a window
//! engine.init(window, 1280, 720).await?;
//!
//! // Main loop
//! loop {
//!     engine.update(dt);
//!     // ... render frame ...
//! }
//! ```

use myth_core::Error;
#[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
use myth_core::frame_timeline::{self, FrameKeys};
use myth_render::core::{
    FrameReadback, FrameReadbackError, FrameReadbackRequestId, ReadbackFrame, ReadbackStream,
};
use myth_render::graph::FrameComposer;
use myth_render::renderer::FrameTime;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use myth_assets::AssetServer;
use myth_assets::manager::SceneManager;
use myth_render::settings::{RendererInitConfig, RendererSettings};
use myth_render::{Renderer, ViewInstance};
#[cfg(feature = "3dgs")]
use myth_render::{VisualPickError, VisualPickOptions, VisualPickRequestId, VisualPickStatus};
use myth_resources::input::Input;
use myth_scene::SceneFrame;

#[cfg(feature = "3dgs")]
use crate::gaussian_runtime::GaussianRuntimePreset;
use crate::lifecycle::{AppLifecycleEvent, AppLifecycleGeneration, AppLifecycleState};

#[cfg(target_arch = "wasm32")]
use crate::platform::web;

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Default, Clone, Copy)]
struct WebLoadingState {
    pending: u32,
    completed: u32,
    scene_ready_sent: bool,
}

/// The core engine instance that orchestrates all rendering subsystems.
///
/// `Engine` is a pure engine implementation without window management,
/// making it suitable for integration with various windowing systems and platforms.
///
/// # Components
///
/// - `renderer`: The rendering subsystem handling GPU operations
/// - `scene_manager`: Manages multiple scenes and active scene selection
/// - `assets`: Central asset storage for geometries, materials, textures, etc.
/// - `input`: Unified input state (keyboard, mouse, touch)
///
/// # Lifecycle
///
/// 1. Create with [`Engine::new`] or [`Engine::default`]
/// 2. Initialize GPU with [`Engine::init`]
/// 3. Update each frame with [`Engine::update`]
/// 4. Render using [`Renderer::begin_frame`]
pub struct Engine {
    pub renderer: Renderer,
    /// The convenience rendering path's persistent view. Its output size and
    /// temporal history are independent of the scene's authored camera.
    pub default_view: ViewInstance,
    pub scene_manager: SceneManager,
    pub assets: AssetServer,
    pub input: Input,

    frame_time: FrameTime,
    lifecycle_state: AppLifecycleState,
    lifecycle_generation: AppLifecycleGeneration,

    #[cfg(target_arch = "wasm32")]
    web_loading: WebLoadingState,
}

impl Engine {
    /// Creates a new engine instance with the specified configuration.
    ///
    /// This only creates the engine configuration. GPU resources are not
    /// allocated until [`init`](Self::init) is called.
    ///
    /// # Arguments
    ///
    /// * `init_config` - Static GPU initialization parameters
    /// * `settings` - Runtime rendering settings
    #[must_use]
    pub fn new(init_config: RendererInitConfig, settings: RendererSettings) -> Self {
        let assets = AssetServer::new();
        Self {
            renderer: Renderer::new(init_config, settings),
            default_view: ViewInstance::new(),
            scene_manager: SceneManager::new(assets.clone()),
            assets,
            input: Input::new(),
            frame_time: FrameTime::default(),
            lifecycle_state: AppLifecycleState::Active,
            lifecycle_generation: AppLifecycleGeneration(1),
            #[cfg(target_arch = "wasm32")]
            web_loading: WebLoadingState::default(),
        }
    }

    /// Returns whether the frontend may currently update and render frames.
    #[must_use]
    pub const fn lifecycle_state(&self) -> AppLifecycleState {
        self.lifecycle_state
    }

    /// Returns the current application-continuity generation.
    #[must_use]
    pub const fn lifecycle_generation(&self) -> AppLifecycleGeneration {
        self.lifecycle_generation
    }

    /// Applies a platform lifecycle transition as one engine transaction.
    ///
    /// Entering an inactive state releases held input and invalidates
    /// asynchronous visual picks before the returned event can be delivered to
    /// application code. `Suspended` also detaches a window surface; custom
    /// frontends must call [`resume_surface`](Self::resume_surface) before
    /// notifying `Active`. Repeated notifications are idempotent.
    pub fn notify_lifecycle(&mut self, state: AppLifecycleState) -> Option<AppLifecycleEvent> {
        let previous = self.lifecycle_state;
        if previous == state {
            return None;
        }

        if state == AppLifecycleState::Suspended {
            self.renderer.suspend_surface();
        }

        if previous == AppLifecycleState::Active && state != AppLifecycleState::Active {
            if self.input.is_focused() {
                self.break_interaction_continuity();
            } else {
                // Low-level renderer callers can bypass Engine's focus gate;
                // invalidate any work they may have queued after focus loss.
                #[cfg(feature = "3dgs")]
                self.renderer.invalidate_visual_picks();
            }
        }
        self.lifecycle_state = state;
        if state != AppLifecycleState::Active {
            self.input.inject_focus(false);
        }

        Some(AppLifecycleEvent {
            previous,
            current: state,
            generation: self.lifecycle_generation,
        })
    }

    /// Updates frontend focus through the same continuity boundary used by
    /// suspension and occlusion.
    pub fn notify_focus(&mut self, focused: bool) {
        let focused = focused && self.lifecycle_state == AppLifecycleState::Active;
        if self.input.is_focused() == focused {
            return;
        }
        if !focused && self.input.is_focused() {
            self.break_interaction_continuity();
        }
        self.input.inject_focus(focused);
    }

    fn break_interaction_continuity(&mut self) {
        self.lifecycle_generation.0 = self
            .lifecycle_generation
            .0
            .checked_add(1)
            .expect("application lifecycle generation space exhausted");
        #[cfg(feature = "3dgs")]
        self.renderer.invalidate_visual_picks();
    }

    fn active_asset_override(&self) -> Option<&AssetServer> {
        let handle = self.scene_manager.active_handle()?;
        self.scene_manager
            .scene_assets(handle)
            .filter(|assets| !assets.same_namespace(&self.assets))
    }

    /// Releases unprotected asset caches and requests renderer-owned retained
    /// capacity trimming at the next safe graph boundary.
    pub fn handle_memory_pressure(&mut self) {
        self.assets.handle_memory_pressure();
        if let Some(assets) = self.active_asset_override() {
            assets.handle_memory_pressure();
        }
        self.renderer.request_rdg_retained_capacity_trim();
    }

    /// Queues a visual selection at one physical render-target pixel.
    #[cfg(feature = "3dgs")]
    pub fn request_visual_pick(
        &self,
        physical_pixel: glam::UVec2,
        options: VisualPickOptions,
    ) -> Result<VisualPickRequestId, VisualPickError> {
        if self.lifecycle_state != AppLifecycleState::Active || !self.input.is_focused() {
            return Err(VisualPickError::RendererUnavailable);
        }
        if self.scene_manager.active_scene().is_none() {
            return Err(VisualPickError::SceneUnavailable);
        }
        self.renderer.request_visual_pick(physical_pixel, options)
    }

    /// Polls and consumes a ready visual-selection result without blocking.
    ///
    /// Visual hits are intentionally separate from Walk collision targets.
    #[cfg(feature = "3dgs")]
    pub fn try_resolve_visual_pick(
        &self,
        request: VisualPickRequestId,
    ) -> Result<VisualPickStatus, VisualPickError> {
        let Some((scene, assets)) = self.scene_manager.active_scene_with_assets() else {
            // Consume renderer-side authority as well as reporting the scene
            // discontinuity, otherwise abandoned requests can exhaust the
            // bounded picker queue.
            let _ = self.renderer.cancel_visual_pick(request);
            return Err(VisualPickError::Stale);
        };
        self.renderer
            .try_resolve_visual_pick(request, scene, assets.unwrap_or(&self.assets))
    }

    /// Cancels an asynchronous visual-pick request that is no longer needed.
    #[cfg(feature = "3dgs")]
    pub fn cancel_visual_pick(&self, request: VisualPickRequestId) -> Result<(), VisualPickError> {
        self.renderer.cancel_visual_pick(request)
    }

    /// Applies one coherent Gaussian runtime preset across rendering, MGS
    /// resources and, when enabled, Streamed SOG compatibility resources.
    ///
    /// The preset updates only Gaussian settings. All other renderer settings
    /// and the packed-MGS complete-response safety choice are retained.
    /// Callers may still tune the individual low-level policies afterwards.
    #[cfg(feature = "3dgs")]
    pub fn apply_gaussian_runtime_preset(&mut self, preset: GaussianRuntimePreset) {
        let policies = preset.resolve(self.assets.gaussian_streaming_resource_policy());

        // Built-in presets are validated as one mapping. Apply the fallible
        // AssetServer half first so the renderer cannot be left on a new
        // preset if that invariant is ever broken during development.
        self.assets
            .set_gaussian_streaming_resource_policy(policies.resources)
            .expect("built-in Gaussian runtime preset must contain valid resource policies");

        let mut settings = self.renderer.settings().clone();
        settings.gaussian_residency = policies.residency;
        settings.gaussian_workset = policies.workset;
        settings.gaussian_lod = policies.lod;
        self.renderer.update_settings(settings);
    }

    /// Initializes GPU resources with the given window.
    ///
    /// This method must be called before any rendering can occur. It accepts
    /// any type that implements the raw window handle traits, making it
    /// compatible with various windowing libraries.
    ///
    /// # Arguments
    ///
    /// * `window` - A window that provides display and window handles
    /// * `width` - Initial surface width in pixels
    /// * `height` - Initial surface height in pixels
    ///
    /// # Errors
    ///
    /// Returns an error if GPU initialization fails due to:
    /// - No compatible GPU adapter found
    /// - Device request failed (unsupported features/limits)
    /// - Surface configuration failed
    pub async fn init<W>(&mut self, window: W, width: u32, height: u32) -> myth_core::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        self.renderer.init(window, width, height).await?;

        Ok(())
    }

    /// Reattaches the window surface after a platform suspension while
    /// retaining the existing GPU device and renderer caches.
    pub fn resume_surface<W>(&mut self, window: W) -> myth_core::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        self.renderer.resume_surface(window)
    }

    /// Initializes the GPU context in headless (offscreen) mode.
    ///
    /// No window or surface is created. An offscreen render target of the
    /// specified dimensions is allocated instead, suitable for server-side
    /// rendering, automated testing, and GPU readback.
    ///
    /// # Arguments
    ///
    /// * `width` — Render target width in pixels.
    /// * `height` — Render target height in pixels.
    /// * `format` — Desired pixel format. Pass `None` for the default
    ///   `Rgba8Unorm` (sRGB). Use `Some(Rgba16Float)` for HDR readback.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU initialization fails.
    pub async fn init_headless(
        &mut self,
        width: u32,
        height: u32,
        format: Option<myth_resources::PixelFormat>,
    ) -> myth_core::Result<()> {
        self.renderer.init_headless(width, height, format).await?;

        Ok(())
    }

    /// Reads back the current headless render target as raw pixel data.
    ///
    /// The returned `Vec<u8>` contains tightly-packed pixel data whose byte
    /// count per pixel matches the headless texture format. A staging buffer
    /// is cached internally to avoid per-frame allocation.
    ///
    /// # Errors
    ///
    /// Returns an error if the renderer is not initialised or not in headless mode.
    pub fn readback_pixels(&mut self) -> myth_core::Result<Vec<u8>> {
        self.renderer.readback_pixels()
    }

    /// Submits the current headless frame to a [`ReadbackStream`] (non-blocking).
    ///
    /// Returns [`ReadbackError::RingFull`] if all ring-buffer slots are
    /// in-flight. The caller may skip the frame or drain with
    /// [`ReadbackStream::try_recv`] first.
    pub fn submit_to_stream(&self, stream: &mut ReadbackStream) -> myth_core::Result<()> {
        let ctx = self
            .renderer
            .wgpu_ctx()
            .ok_or_else(|| Error::General("Engine is not initialized yet.".into()))?;

        let target = ctx.headless_texture.as_ref().ok_or_else(|| {
            Error::General(
                "Cannot submit to stream: Engine is not running in Headless mode.".into(),
            )
        })?;

        stream.try_submit(&ctx.device, &ctx.queue, target)?;

        Ok(())
    }

    /// Submits the current headless frame to a [`ReadbackStream`], blocking
    /// when the ring buffer is full.
    ///
    /// Completed frames are stashed internally and can be retrieved via
    /// [`ReadbackStream::try_recv`] or [`ReadbackStream::try_recv_into`].
    /// `max_stash_size` caps the number of unconsumed stashed frames to
    /// prevent unbounded memory growth.
    pub fn submit_to_stream_blocking(&self, stream: &mut ReadbackStream) -> myth_core::Result<()> {
        let ctx = self
            .renderer
            .wgpu_ctx()
            .ok_or_else(|| Error::General("Engine is not initialized yet.".into()))?;

        let target = ctx.headless_texture.as_ref().ok_or_else(|| {
            Error::General(
                "Cannot submit to stream: Engine is not running in Headless mode.".into(),
            )
        })?;

        stream.submit_blocking(&ctx.device, &ctx.queue, target)?;

        Ok(())
    }

    /// Flushes a `ReadbackStream`, blocking until all in-flight frames are returned.
    pub fn flush_stream(
        &self,
        stream: &mut ReadbackStream,
    ) -> myth_core::Result<Vec<ReadbackFrame>> {
        let ctx = self
            .renderer
            .wgpu_ctx()
            .ok_or_else(|| Error::General("Engine is not initialized yet.".into()))?;

        let frames = stream.flush(&ctx.device)?;

        Ok(frames)
    }

    /// Drives pending GPU callbacks without blocking.
    ///
    /// Call this once per frame in a readback-stream loop so that
    /// `map_async` callbacks fire and frames become available.
    pub fn poll_device(&self) {
        self.renderer.poll_device();
    }

    /// Requests a readback of the next successfully submitted color frame.
    ///
    /// The path is single-shot and keeps no GPU allocation while idle. It is
    /// available for both windowed and headless renderers without requiring a
    /// copyable swap-chain. It captures Engine final LDR; surface-only overlay
    /// hooks that run after that boundary are excluded.
    pub fn request_frame_readback(&mut self) -> Result<FrameReadbackRequestId, FrameReadbackError> {
        self.renderer.request_frame_readback()
    }

    /// Cancels an active one-shot frame readback.
    pub fn cancel_frame_readback(&mut self, request: FrameReadbackRequestId) -> bool {
        self.renderer.cancel_frame_readback(request)
    }

    /// Returns whether an active readback request has been attached to a frame
    /// that reached GPU submission.
    ///
    /// A request waiting through a failed surface acquire or frame submission
    /// returns `false`, allowing temporary scene changes made for capture to
    /// remain in effect until a frame is actually captured.
    pub fn frame_readback_was_submitted(
        &self,
        request: FrameReadbackRequestId,
    ) -> Result<bool, FrameReadbackError> {
        self.renderer.frame_readback_was_submitted(request)
    }

    /// Polls and consumes an on-demand frame readback without blocking.
    pub fn try_take_frame_readback(
        &mut self,
        request: FrameReadbackRequestId,
    ) -> Result<Option<FrameReadback>, FrameReadbackError> {
        self.renderer.try_take_frame_readback(request)
    }

    /// Returns the total elapsed time in seconds since the engine started.
    #[inline]
    #[must_use]
    pub fn time(&self) -> f32 {
        self.frame_time.time
    }

    #[inline]
    #[must_use]
    pub fn frame_time(&self) -> FrameTime {
        self.frame_time
    }

    /// Returns the total number of frames rendered since startup.
    #[inline]
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.frame_time.frame_count
    }

    /// Returns the current surface/window size in pixels as `(width, height)`.
    #[inline]
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        self.renderer.size()
    }

    /// Handles window resize events.
    ///
    /// This method should be called whenever the window size changes.
    /// It updates the output configuration and input extent. The default view
    /// resolves its projection from the output without editing author cameras.
    ///
    /// # Arguments
    ///
    /// * `width` - New width in pixels
    /// * `height` - New height in pixels
    pub fn resize(&mut self, width: u32, height: u32) {
        self.renderer.resize(width, height);
        self.input.inject_resize(width, height);
    }

    /// Updates the engine state for the current frame.
    ///
    /// This method should be called once per frame before rendering. It:
    /// - Processes completed background asset loads
    /// - Updates the total elapsed time and frame counter
    /// - Runs scene logic and animations
    /// - Resets per-frame input state
    ///
    /// # Arguments
    ///
    /// * `dt` - Delta time since the last frame in seconds
    pub fn update(&mut self, dt: f32) {
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        let keys = FrameKeys::tick(self.frame_time.frame_count.saturating_add(1));
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        frame_timeline::mark(keys, "engine_update_begin", "");
        // Promote any assets that finished loading in the background.
        self.assets.process_loading_events();
        if let Some(assets) = self.active_asset_override() {
            assets.process_loading_events();
        }

        #[cfg(target_arch = "wasm32")]
        self.update_web_loading_status();

        self.frame_time.time += dt;
        self.frame_time.frame_count += 1;
        self.frame_time.delta_time = dt;

        if let Some(scene) = self.scene_manager.active_scene_mut() {
            scene.update(&self.input, dt);
        }

        self.input.start_frame();
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        frame_timeline::mark(keys, "engine_update_end", "");
    }

    /// Performs periodic resource cleanup.
    ///
    /// This method should be called after each frame to release unused GPU
    /// resources and prevent memory leaks. It uses internal heuristics to
    /// avoid expensive cleanup operations on every frame.
    #[inline]
    pub fn maybe_prune(&mut self) {
        self.renderer.maybe_prune();
    }

    #[cfg(target_arch = "wasm32")]
    fn update_web_loading_status(&mut self) {
        if self.web_loading.scene_ready_sent {
            return;
        }

        let progress = self.assets.loading_progress();
        if progress.pending > 0 {
            if self.web_loading.pending != progress.pending
                || self.web_loading.completed != progress.completed
            {
                web::update_loading_progress(
                    "Fetching assets...",
                    progress.completion_ratio() * 100.0,
                );
                self.web_loading.pending = progress.pending;
                self.web_loading.completed = progress.completed;
            }
            return;
        }

        web::notify_scene_ready();
        self.web_loading.pending = 0;
        self.web_loading.completed = progress.completed;
        self.web_loading.scene_ready_sent = true;
    }

    /// Prepares a new frame for rendering by extracting scene data and configuring the renderer.
    ///
    /// Returns a `FrameComposer` if a frame could be prepared, or `None` if no active scene or camera is available.
    pub fn compose_frame(&mut self) -> Option<FrameComposer<'_>> {
        self.compose_frame_with(|_| ())
            .map(|(composer, ())| composer)
    }

    /// Extract application-owned render data from the same publication as the default view.
    pub fn compose_frame_with<T>(
        &mut self,
        extract: impl FnOnce(&SceneFrame<'_>) -> T,
    ) -> Option<(FrameComposer<'_>, T)> {
        self.compose_frame_with_companions(&[], extract)
    }

    /// Publish the default view's transparent draws together with application-owned render data.
    pub fn compose_frame_with_companions<T>(
        &mut self,
        companions: &[myth_render::TransparentCompanion],
        extract: impl FnOnce(&SceneFrame<'_>) -> T,
    ) -> Option<(FrameComposer<'_>, T)> {
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        let keys = FrameKeys::tick(self.frame_time.frame_count);
        let Some((scene, assets)) = self.scene_manager.active_scene_mut_with_assets() else {
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            frame_timeline::mark(keys, "skip", "NoActiveScene");
            return None;
        };
        let frame = scene.publish_frame();
        let scene = frame.scene();
        let Some(sample) = scene.active_camera.and_then(|node| {
            let world = scene.world_transform(node)?;
            scene.cameras.get(node)?.sample_for_world(&world)
        }) else {
            #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
            frame_timeline::mark(
                FrameKeys {
                    scene: Some(frame.id().scene_id()),
                    publication: Some(frame.id().publication()),
                    ..keys
                },
                "skip",
                "NoActiveCameraSample",
            );
            return None;
        };
        let extracted = extract(&frame);
        let composer = self.renderer.begin_view(
            myth_render::ViewWorld::with_transparent_companions(&frame, companions),
            &mut self.default_view,
            &sample,
            assets.unwrap_or(&self.assets),
            self.frame_time,
        )?;
        Some((composer, extracted))
    }

    /// Renders the active scene using the active camera.
    ///
    /// This is a convenience method that combines scene lookup, camera extraction,
    /// and frame rendering into a single call. It avoids the split-borrow issues
    /// that arise when accessing the renderer and scene manager separately.
    ///
    /// Returns `true` when the renderer submits the default view. Skipping the
    /// view or abandoning the attempt before submission returns `false`.
    pub fn render_active_scene(&mut self) -> bool {
        self.compose_frame()
            .and_then(FrameComposer::render_with_output)
            .is_some()
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new(RendererInitConfig::default(), RendererSettings::default())
    }
}

#[cfg(test)]
mod view_tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a native GPU"]
    fn default_render_reports_only_successful_submissions() {
        use myth_assets::SceneExt;
        use myth_render::GpuDrivenMode;
        use myth_resources::geometry::{Attribute, Geometry, VertexFormat};

        let mut engine = Engine::default();
        assert!(!engine.render_active_scene());
        pollster::block_on(engine.init_headless(64, 64, None)).unwrap();
        engine.renderer.set_gpu_driven_mode(GpuDrivenMode::Off);
        let scene = engine.scene_manager.create_active();
        let camera = scene.add_camera(myth_scene::Camera::new_perspective(50.0, 1.0, 0.1));
        scene.edit_node(camera).set_position(0.0, 0.0, 4.0);
        scene.active_camera = Some(camera);
        let mut geometry = Geometry::new_box(1.0, 1.0, 1.0);
        let count = geometry.get_attribute("position").unwrap().count;
        geometry.add_morph_attribute(
            "position",
            Attribute::new_planar(
                &vec![glam::Vec3::ZERO; count as usize],
                VertexFormat::Float32x3,
            ),
        );
        geometry.build_morph_storage_buffers();
        let node = scene.spawn(
            geometry,
            myth_resources::UnlitMaterial::new(glam::Vec4::ONE),
            &engine.assets,
        );
        scene
            .meshes
            .get_mut(node)
            .unwrap()
            .init_morph_targets(1, count);
        assert!(engine.render_active_scene());
        let submitted = engine.default_view.output().unwrap();
        // Required indirect draws cannot accept a morph target.
        engine.renderer.set_gpu_driven_mode(GpuDrivenMode::Required);
        assert!(!engine.render_active_scene());
        assert_eq!(engine.default_view.output(), Some(submitted));
        engine.renderer.set_gpu_driven_mode(GpuDrivenMode::Off);
        assert!(engine.render_active_scene());
        assert_eq!(
            engine.default_view.submission_serial(),
            submitted.submission_serial + 1
        );
    }

    #[test]
    fn output_resize_and_unsubmitted_composition_do_not_edit_author_camera() {
        let mut engine = Engine::default();
        let scene = engine.scene_manager.create_active();
        let mut camera = myth_scene::Camera::new_perspective(50.0, 2.0, 0.1);
        camera.set_aa_mode(myth_resources::AntiAliasingMode::taa());
        let node = scene.add_camera(camera);
        scene.active_camera = Some(node);
        scene.prepare_render();
        let before = scene.cameras[node].sample();
        engine.resize(800, 600);
        // The unavailable backend is an abandoned attempt, not a submitted
        // camera frame. This also exercises the ordinary compatibility entry.
        assert!(engine.compose_frame().is_none());
        assert!(engine.compose_frame().is_none());
        assert_eq!(engine.default_view.submission_serial(), 0);
        let scene = engine.scene_manager.active_scene().unwrap();
        let after = scene.cameras[node].sample();
        assert_eq!(after.source_id, before.source_id);
        assert_eq!(after.cut_epoch, before.cut_epoch);
        assert_eq!(after.world_matrix(), before.world_matrix());
        assert_eq!(after.view_matrix(), before.view_matrix());
        assert_eq!(after.projection_type, before.projection_type);
        assert_eq!(
            [
                after.fov,
                after.aspect,
                after.near,
                after.far,
                after.ortho_size
            ]
            .map(f32::to_bits),
            [
                before.fov,
                before.aspect,
                before.near,
                before.far,
                before.ortho_size
            ]
            .map(f32::to_bits)
        );
        let (
            myth_resources::AntiAliasingMode::TAA(before_taa),
            myth_resources::AntiAliasingMode::TAA(after_taa),
        ) = (before.aa_mode, after.aa_mode)
        else {
            panic!("output attempts must preserve the author's TAA mode");
        };
        assert_eq!(
            [after_taa.feedback_weight, after_taa.sharpen_intensity].map(f32::to_bits),
            [before_taa.feedback_weight, before_taa.sharpen_intensity].map(f32::to_bits)
        );
    }
}

/// Per-frame timing and state information.
///
/// This struct is passed to user update callbacks each frame,
/// providing essential timing information for animations and logic.
#[derive(Debug, Clone, Copy)]
pub struct FrameState {
    /// Total elapsed time since the application started (in seconds).
    pub time: f32,
    /// Update delta in seconds, capped by the application builder's maximum frame
    /// delta and zero on the first frame after lifecycle resume.
    pub dt: f32,
    /// Total number of frames rendered since startup.
    pub frame_count: u64,
}
