//! Myth-native egui integration.

mod pointer_input;
mod renderer;
mod texture_registry;

use std::sync::Mutex;

use myth_assets::TextureHandle;
use myth_render::core::ResourceManager;
use myth_render::graph::core::{
    context::{ExecuteContext, PrepareContext},
    node::PassNode,
    types::{RenderTargetOps, TextureNodeId},
};
use pointer_input::{
    PointerContinuity, forwarded_button_position, pointer_moved_position, translate_mouse_button,
};
use texture_registry::TextureRegistry;
#[cfg(target_arch = "wasm32")]
use winit::platform::web::WindowExtWebSys;
use winit::{event::WindowEvent, window::Window};

pub use egui;
pub use renderer::{Renderer, RendererOptions, ScreenDescriptor};

/// Texture commands waiting for the next UI pass that reaches Queue submission.
///
/// Surface acquisition can skip a frame before pass preparation, and a prepared
/// graph can still fail before submission. Keep commands from both cases so a
/// later partial update never overtakes the full texture allocation it depends
/// on.
#[derive(Default)]
struct PendingTexturesDelta(egui::TexturesDelta);

impl PendingTexturesDelta {
    fn append(&mut self, textures_delta: egui::TexturesDelta) {
        self.0.append(textures_delta);
    }

    fn queue_free(&mut self, id: egui::TextureId) {
        self.0.free.push(id);
    }

    fn clear_submitted_sets(&mut self) {
        self.0.set.clear();
    }

    fn drain_submitted_frees(&mut self) -> std::vec::Drain<'_, egui::TextureId> {
        self.0.free.drain(..)
    }
}

/// Input collected for one egui frame.
///
/// This token owns everything needed to run the UI, so it does not keep
/// [`UiPass`] borrowed while application UI code is executing. Call [`Self::run`]
/// exactly once, then return the resulting [`UiFrameOutput`] to
/// [`UiPass::end_frame`].
#[must_use = "an egui frame must be run and completed with UiPass::end_frame"]
pub struct UiFrameInput {
    egui_ctx: egui::Context,
    raw_input: egui::RawInput,
}

impl UiFrameInput {
    fn new(egui_ctx: egui::Context, raw_input: egui::RawInput) -> Self {
        Self {
            egui_ctx,
            raw_input,
        }
    }

    /// Runs application UI inside egui's complete pass lifecycle.
    ///
    /// egui may invoke `render_ui` more than once when a widget requests a
    /// layout discard. The closure should therefore avoid non-idempotent side
    /// effects. The first pass result is returned so a click observed in that
    /// pass is not lost if a later layout-only pass has no input events.
    pub fn run<R>(self, mut render_ui: impl FnMut(&mut egui::Ui) -> R) -> (R, UiFrameOutput) {
        let Self {
            egui_ctx,
            raw_input,
        } = self;
        let mut first_result = None;
        let full_output = egui_ctx.run_ui(raw_input, |root_ui| {
            let result = render_ui(root_ui);
            if first_result.is_none() {
                first_result = Some(result);
            }
        });
        let first_result = first_result.expect("egui must complete at least one UI pass");
        (first_result, UiFrameOutput { full_output })
    }
}

/// Completed egui frame waiting for Myth platform-output and render handling.
#[must_use = "a completed egui frame must be passed to UiPass::end_frame"]
pub struct UiFrameOutput {
    full_output: egui::FullOutput,
}

/// Egui-based UI render pass integrated with Myth's render graph.
pub struct UiPass {
    egui_ctx: egui::Context,
    // UiPassNode must be Sync even when Wayland's clipboard state is only Send.
    // Window handlers already have exclusive access and never take a lock.
    state: Mutex<egui_winit::State>,
    renderer: Renderer,
    clipped_primitives: Vec<egui::ClippedPrimitive>,
    textures_delta: PendingTexturesDelta,
    screen_descriptor: ScreenDescriptor,
    textures: TextureRegistry,
    pointer_continuity: PointerContinuity,
}

impl UiPass {
    #[must_use]
    pub fn new(device: &wgpu::Device, output_format: wgpu::TextureFormat, window: &Window) -> Self {
        let size = window.inner_size();
        let egui_ctx = egui::Context::default();
        let viewport_id = egui_ctx.viewport_id();
        let state = egui_winit::State::new(egui_ctx.clone(), viewport_id, window, None, None, None);
        let renderer = Renderer::new(device, output_format, RendererOptions::default());

        Self {
            egui_ctx,
            state: Mutex::new(state),
            renderer,
            clipped_primitives: Vec::new(),
            textures_delta: PendingTexturesDelta::default(),
            screen_descriptor: ScreenDescriptor {
                size_in_pixels: [size.width, size.height],
                pixels_per_point: window.scale_factor() as f32,
            },
            textures: TextureRegistry::default(),
            pointer_continuity: PointerContinuity::default(),
        }
    }

    pub fn handle_input(&mut self, window: &Window, event: &WindowEvent) -> bool {
        use winit::event::ElementState;

        let winit_state = self.state.get_mut().expect("exclusive window state");
        let event_start = winit_state.egui_input().events.len();
        let response = winit_state.on_window_event(window, event);
        let forwarded_events = &winit_state.egui_input().events[event_start..];
        let pointer_gone_forwarded = forwarded_events
            .iter()
            .any(|event| matches!(event, egui::Event::PointerGone));

        // Mouse motion and primary-touch emulation both arrive at egui as
        // PointerMoved. Observe what egui-winit actually forwarded instead of
        // tying continuity to one platform event variant.
        if let Some(position) = pointer_moved_position(forwarded_events) {
            self.pointer_continuity.pointer_moved(position);
        }

        match event {
            WindowEvent::CursorLeft { .. } => {
                // Winit does not guarantee that a release outside the native
                // window (or browser canvas) is delivered back to this
                // window. Treat leaving as an interaction-continuity boundary
                // instead of leaving egui's drag state armed indefinitely.
                self.cancel_pointer_input();
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(button) = translate_mouse_button(*button) {
                    let pressed = *state == ElementState::Pressed;
                    let forwarded_at = forwarded_button_position(forwarded_events, button, pressed);
                    let modifiers = winit_state.egui_input().modifiers;
                    let max_click_dist = self
                        .egui_ctx
                        .options(|options| options.input_options.max_click_dist);
                    let recovered = self.pointer_continuity.finish_button_event(
                        button,
                        pressed,
                        forwarded_at,
                        modifiers,
                        max_click_dist,
                        &mut winit_state.egui_input_mut().events,
                    );
                    if recovered {
                        self.egui_ctx.request_repaint();
                    }
                }
            }
            WindowEvent::Touch(touch) => match touch.phase {
                winit::event::TouchPhase::Started | winit::event::TouchPhase::Ended => {
                    let pressed = touch.phase == winit::event::TouchPhase::Started;
                    let button = egui::PointerButton::Primary;
                    // Only the touch chosen by egui-winit to emulate the mouse
                    // has a PointerButton event. Other simultaneous touches
                    // must not alter primary-pointer continuity.
                    if let Some(position) =
                        forwarded_button_position(forwarded_events, button, pressed)
                    {
                        let modifiers = winit_state.egui_input().modifiers;
                        let max_click_dist = self
                            .egui_ctx
                            .options(|options| options.input_options.max_click_dist);
                        let recovered = self.pointer_continuity.finish_button_event(
                            button,
                            pressed,
                            Some(position),
                            modifiers,
                            max_click_dist,
                            &mut winit_state.egui_input_mut().events,
                        );
                        debug_assert!(!recovered, "a forwarded touch button needs no recovery");
                    }
                }
                winit::event::TouchPhase::Cancelled => {
                    // egui-winit emits PointerGone for a cancelled primary
                    // touch, but no PointerButton release. Close the emulated
                    // primary drag explicitly so egui widget-private drag
                    // state (notably label text selection) cannot stay armed.
                    if pointer_gone_forwarded {
                        self.cancel_pointer_input();
                    }
                }
                winit::event::TouchPhase::Moved => {}
            },
            WindowEvent::Focused(false) | WindowEvent::Occluded(true) => {
                self.cancel_pointer_input();
            }
            _ => {}
        }

        if pointer_gone_forwarded {
            self.pointer_continuity.pointer_gone();
        }

        response.consumed
    }

    /// Ends all active egui pointer interactions and clears hover state.
    ///
    /// Window focus loss and occlusion call this automatically. Other
    /// lifecycle integrations may call it before suspending input delivery;
    /// repeated calls do not enqueue duplicate releases.
    pub fn cancel_pointer_input(&mut self) {
        let winit_state = self.state.get_mut().expect("exclusive window state");
        let modifiers = winit_state.egui_input().modifiers;
        let max_click_dist = self
            .egui_ctx
            .options(|options| options.input_options.max_click_dist);
        let queued = self.pointer_continuity.cancel(
            modifiers,
            max_click_dist,
            &mut winit_state.egui_input_mut().events,
        );
        if queued {
            self.egui_ctx.request_repaint();
        }
    }

    /// Returns a stable egui texture id for a Myth texture handle.
    ///
    /// The returned id is immediately usable by egui. Until the Myth texture
    /// is available on the GPU, it is backed by a small placeholder texture.
    /// Call [`Self::resolve_textures`] before adding the UI pass to the graph
    /// so the id can be rebound to the latest Myth texture view and sampler.
    pub fn texture_id(&mut self, handle: TextureHandle) -> egui::TextureId {
        self.textures.texture_id(handle, &mut self.renderer)
    }

    /// Alias for [`Self::texture_id`] that reads naturally at call sites that
    /// explicitly register Myth textures before drawing them in egui.
    pub fn register_texture(&mut self, handle: TextureHandle) -> egui::TextureId {
        self.texture_id(handle)
    }

    #[allow(dead_code)]
    pub fn request_texture(&mut self, handle: TextureHandle) -> Option<egui::TextureId> {
        Some(self.texture_id(handle))
    }

    /// Retires a registered Myth texture after the next successfully submitted
    /// UI pass, once all encoded uses of its current binding are queue-owned.
    #[allow(dead_code)]
    pub fn free_texture(&mut self, handle: TextureHandle) {
        if let Some(id) = self.textures.remove(handle) {
            self.textures_delta.queue_free(id);
        }
    }

    #[allow(dead_code)]
    pub fn register_native_texture(
        &mut self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        filter: wgpu::FilterMode,
    ) -> egui::TextureId {
        self.renderer.register_native_texture(device, view, filter)
    }

    /// Rebinds a native texture while retaining its egui ID, for example after
    /// resizing a live camera target. Call between UI submissions and provide a
    /// view created on the same device. Submitted commands retain their prior
    /// binding through wgpu, so no device wait or texture readback is needed.
    /// Returns `false` for missing, managed, or already retired IDs.
    pub fn update_native_texture(
        &mut self,
        device: &wgpu::Device,
        id: egui::TextureId,
        view: &wgpu::TextureView,
        filter: wgpu::FilterMode,
    ) -> bool {
        if !matches!(id, egui::TextureId::User(_))
            || self.renderer.texture(&id).is_none()
            || self.textures_delta.0.free.contains(&id)
        {
            return false;
        }
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("myth_egui_native_texture_sampler"),
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        });
        self.renderer
            .update_external_texture(device, id, view, &sampler);
        true
    }

    /// Retires an ID returned by [`Self::register_native_texture`] after the
    /// next successfully submitted UI pass. Remove the image from UI before
    /// requesting retirement; a skipped/failed frame keeps its binding alive.
    pub fn free_native_texture(&mut self, id: egui::TextureId) {
        if matches!(id, egui::TextureId::User(_))
            && self.renderer.texture(&id).is_some()
            && !self.textures_delta.0.free.contains(&id)
        {
            self.textures_delta.queue_free(id);
        }
    }

    /// Collects pending platform input for one egui frame.
    ///
    /// Run the returned token before calling [`Self::end_frame`]. Keeping the
    /// actual UI inside [`UiFrameInput::run`] is required for egui's built-in
    /// plugin lifecycle, including selectable-label and drag-and-drop cleanup.
    pub fn begin_frame(&mut self, window: &Window) -> UiFrameInput {
        let raw_input = self
            .state
            .get_mut()
            .expect("exclusive window state")
            .take_egui_input(window);
        #[cfg(target_arch = "wasm32")]
        let mut raw_input = raw_input;
        #[cfg(target_arch = "wasm32")]
        self.synchronize_web_canvas_metrics(window, &mut raw_input);
        UiFrameInput::new(self.egui_ctx.clone(), raw_input)
    }

    #[cfg(target_arch = "wasm32")]
    fn synchronize_web_canvas_metrics(&mut self, window: &Window, raw_input: &mut egui::RawInput) {
        let Some(canvas) = window.canvas() else {
            return;
        };
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        let logical_width = canvas.client_width().max(1) as f32;
        let logical_height = canvas.client_height().max(1) as f32;
        let pixels_per_point = (width as f32 / logical_width).max(f32::EPSILON);
        let zoom_factor = self.egui_ctx.zoom_factor().max(f32::EPSILON);

        self.screen_descriptor.size_in_pixels = [width, height];
        self.screen_descriptor.pixels_per_point = pixels_per_point;
        raw_input.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(logical_width / zoom_factor, logical_height / zoom_factor),
        ));
        let viewport_id = raw_input.viewport_id;
        if let Some(viewport) = raw_input.viewports.get_mut(&viewport_id) {
            viewport.native_pixels_per_point = Some(pixels_per_point);
        }
    }

    /// Applies platform and renderer output from a completed egui frame.
    pub fn end_frame(&mut self, window: &Window, frame_output: UiFrameOutput) {
        let egui::FullOutput {
            shapes,
            textures_delta,
            platform_output,
            ..
        } = frame_output.full_output;

        self.state
            .get_mut()
            .expect("exclusive window state")
            .handle_platform_output(window, platform_output);
        self.textures_delta.append(textures_delta);
        self.screen_descriptor.pixels_per_point = self.egui_ctx.pixels_per_point();
        self.clipped_primitives = self
            .egui_ctx
            .tessellate(shapes, self.screen_descriptor.pixels_per_point);
    }

    #[must_use]
    pub fn context(&self) -> &egui::Context {
        &self.egui_ctx
    }

    pub fn resize(&mut self, width: u32, height: u32, scale_factor: f32) {
        self.screen_descriptor.size_in_pixels = [width, height];
        self.screen_descriptor.pixels_per_point = scale_factor;
    }

    #[allow(dead_code)]
    #[must_use]
    pub fn wants_keyboard_input(&self) -> bool {
        self.egui_ctx.egui_wants_keyboard_input()
    }

    #[allow(dead_code)]
    #[must_use]
    pub fn wants_pointer_input(&self) -> bool {
        self.egui_ctx.egui_wants_pointer_input()
    }

    pub fn resolve_textures(&mut self, device: &wgpu::Device, resource_manager: &ResourceManager) {
        self.textures
            .resolve(device, resource_manager, &mut self.renderer);
    }

    fn retire_submitted_texture_frees(&mut self) {
        let Self {
            renderer,
            textures_delta,
            textures,
            ..
        } = self;
        for id in textures_delta.drain_submitted_frees() {
            renderer.free_texture(&id);
            textures.free_by_id(id);
        }
    }
}

pub struct UiPassNode<'a> {
    pub pass: &'a mut UiPass,
    pub target_tex: TextureNodeId,
}

impl<'a> PassNode<'a> for UiPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        let device = ctx.device;
        let queue_writes = &ctx.queue_writes;

        for (id, delta) in &self.pass.textures_delta.0.set {
            self.pass
                .renderer
                .update_texture_rdg(device, queue_writes, *id, delta);
        }

        self.pass.renderer.update_buffers_rdg(
            device,
            queue_writes,
            &self.pass.clipped_primitives,
            &self.pass.screen_descriptor,
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        if self.pass.screen_descriptor.size_in_pixels.contains(&0) {
            return;
        }

        let Some(color_attachment) =
            ctx.get_color_attachment(self.target_tex, RenderTargetOps::Load, None)
        else {
            return;
        };

        let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("myth egui pass"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut render_pass = render_pass.forget_lifetime();

        self.pass.renderer.render(
            &mut render_pass,
            &self.pass.clipped_primitives,
            &self.pass.screen_descriptor,
        );
    }

    fn after_submit(&mut self) {
        self.pass.renderer.commit_submitted_rdg_updates();
        self.pass.textures_delta.clear_submitted_sets();
        self.pass.retire_submitted_texture_frees();
    }
}

#[cfg(test)]
mod tests {
    use super::{PendingTexturesDelta, UiFrameInput};

    #[derive(Default)]
    struct PassLifecycleProbe {
        begin_passes: usize,
        end_passes: usize,
    }

    impl egui::Plugin for PassLifecycleProbe {
        fn debug_name(&self) -> &'static str {
            "UiFramePassLifecycleProbe"
        }

        fn on_begin_pass(&mut self, _ui: &mut egui::Ui) {
            self.begin_passes += 1;
        }

        fn on_end_pass(&mut self, _ui: &mut egui::Ui) {
            self.end_passes += 1;
        }
    }

    #[test]
    fn ui_frame_runs_plugin_lifecycle_and_preserves_first_pass_result() {
        let context = egui::Context::default();
        context.add_plugin(PassLifecycleProbe::default());
        let mut rendered_passes = 0;

        let (first_result, output) = UiFrameInput::new(context.clone(), egui::RawInput::default())
            .run(|ui| {
                rendered_passes += 1;
                if rendered_passes == 1 {
                    ui.ctx()
                        .request_discard("exercise the multipass frame path");
                }
                rendered_passes
            });

        assert_eq!(first_result, 1);
        assert_eq!(rendered_passes, 2);
        assert_eq!(output.full_output.platform_output.num_completed_passes, 2);
        let probe = context.plugin::<PassLifecycleProbe>();
        let probe = probe.lock();
        assert_eq!(probe.begin_passes, 2);
        assert_eq!(probe.end_passes, 2);
    }

    #[test]
    fn texture_deltas_survive_frames_without_submission() {
        let texture_id = egui::TextureId::Managed(0);
        let options = egui::TextureOptions::LINEAR;
        let full = egui::epaint::ImageDelta::full(
            egui::ColorImage::filled([2, 2], egui::Color32::WHITE),
            options,
        );
        let partial = egui::epaint::ImageDelta::partial(
            [1, 1],
            egui::ColorImage::filled([1, 1], egui::Color32::BLACK),
            options,
        );

        let mut pending = PendingTexturesDelta::default();
        pending.append(egui::TexturesDelta {
            set: vec![(texture_id, full)],
            free: Vec::new(),
        });

        // Simulate an occluded surface: RDG prepare is skipped, so the first
        // frame's full allocation remains pending when the next frame arrives.
        pending.append(egui::TexturesDelta {
            set: vec![(texture_id, partial)],
            free: Vec::new(),
        });

        let updates = &pending.0.set;
        assert_eq!(updates.len(), 2);
        assert_eq!(updates[0].0, texture_id);
        assert!(updates[0].1.is_whole());
        assert_eq!(updates[1].0, texture_id);
        assert_eq!(updates[1].1.pos, Some([1, 1]));

        // Only the successful submission boundary acknowledges both uploads.
        pending.clear_submitted_sets();
        assert!(pending.0.set.is_empty());
    }

    #[test]
    fn texture_frees_wait_for_a_successful_submission() {
        let first = egui::TextureId::Managed(7);
        let second = egui::TextureId::User(8);
        let mut pending = PendingTexturesDelta::default();

        pending.append(egui::TexturesDelta {
            set: Vec::new(),
            free: vec![first],
        });

        // Simulate a failure after prepare but before queue submission. The
        // explicit-free path then queues more work without retiring the first.
        pending.queue_free(second);
        assert_eq!(pending.0.free, [first, second]);

        let retired = pending.drain_submitted_frees().collect::<Vec<_>>();
        assert_eq!(retired, [first, second]);
        assert!(pending.0.free.is_empty());
    }
}
