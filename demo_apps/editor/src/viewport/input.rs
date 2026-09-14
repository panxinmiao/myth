//! Route raw window input into the rendered scene image, independently of egui's
//! event consumption. Only gestures beginning inside the image are captured.

use std::collections::HashSet;

use egui::{Context, Rect};
use glam::Vec2;
use myth::prelude::NodeHandle;
use myth::resources::{Input, MouseButton};
use myth_scene_io::LoadedScene;

use crate::viewport::camera::CameraAspect;
use crate::viewport::camera::CameraView;
use crate::viewport::camera::camera_rect;

/// Capture the same window boundaries as the engine, before egui can consume
/// an event. A release outside the window may never arrive as a mouse event.
pub fn process_window_event(input: &mut Input, event: &winit::event::WindowEvent) {
    use winit::event::WindowEvent;
    match event {
        WindowEvent::Focused(focused) => input.inject_focus(*focused),
        WindowEvent::CursorLeft { .. } => input.release_all_mouse_buttons(),
        WindowEvent::Resized(size) => input.inject_resize(size.width, size.height),
        _ => myth::app::winit::input_adapter::process_window_event(input, event, Vec2::ONE),
    }
}

const POINTER_BUTTONS: [MouseButton; 5] = [
    MouseButton::Left,
    MouseButton::Right,
    MouseButton::Middle,
    MouseButton::Back,
    MouseButton::Forward,
];

#[derive(PartialEq)]
struct RouteKey {
    scene: u32,
    camera: NodeHandle,
    content: Rect,
    pixels_per_point: f32,
}

/// The host temporarily uses `camera` as the scene's active camera for a
/// simulation tick, restoring the authored active camera immediately afterward.
pub struct RoutedPreviewInput {
    pub input: Input,
    pub camera: Option<NodeHandle>,
    pub content_rect: Option<Rect>,
}

#[derive(Default)]
pub struct PreviewInputRouter {
    captured: HashSet<MouseButton>,
    keyboard_focus: bool,
    key: Option<RouteKey>,
    previous: Input,
}

impl PreviewInputRouter {
    /// Drop gesture ownership when a playback session ends or is replaced.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Input routing depends on the exact viewport and runtime camera being displayed"
    )]
    pub fn route(
        &mut self,
        raw: &Input,
        ctx: &Context,
        viewport: Rect,
        viewport_interacting: bool,
        view: &CameraView,
        aspect: CameraAspect,
        loaded: &LoadedScene,
        blocked: bool,
    ) -> RoutedPreviewInput {
        let camera = match view {
            CameraView::Editor => None,
            CameraView::ActiveScene => loaded.scene.active_camera,
            CameraView::Camera(id) => loaded.node(id),
        }
        .filter(|handle| loaded.scene.camera(*handle).is_some());
        let content = camera.and_then(|handle| {
            let aspect = match aspect {
                CameraAspect::Fixed => loaded.scene.camera(handle)?.aspect(),
                CameraAspect::Viewport => viewport.width() / viewport.height(),
            };
            camera_rect(viewport, aspect)
        });
        let pixels_per_point = ctx.pixels_per_point();
        let Some((camera, content)) = camera
            .zip(content)
            .filter(|_| pixels_per_point.is_finite() && pixels_per_point > 0.0)
        else {
            self.key = None;
            return self.cancel(None, None);
        };
        let key = RouteKey {
            scene: loaded.scene.id(),
            camera,
            content,
            pixels_per_point,
        };
        if self.key.as_ref() != Some(&key) {
            self.captured.clear();
            self.keyboard_focus = false;
            self.key = Some(key);
        }
        if blocked
            || !raw.is_focused()
            || raw.focus_lost_this_frame()
            || !ctx.input(|input| input.focused)
            || ctx.text_edit_focused()
            || egui::Popup::is_any_open(ctx)
        {
            return self.cancel(Some(camera), Some(content));
        }
        let point = raw.mouse_position() / pixels_per_point;
        let inside = content.contains(egui::pos2(point.x, point.y));
        let accepts_pointer = inside && viewport_interacting;
        let mut new_press_origin = None;
        for button in POINTER_BUTTONS {
            if raw.get_mouse_button_down(button) {
                let start = raw
                    .mouse_button_press_position(button)
                    .unwrap_or(raw.mouse_position())
                    / pixels_per_point;
                let starts_inside = content.contains(egui::pos2(start.x, start.y));
                if accepts_pointer && starts_inside {
                    if self.captured.is_empty() {
                        new_press_origin = Some(start * pixels_per_point);
                    }
                    self.captured.insert(button);
                    self.keyboard_focus = true;
                } else {
                    self.keyboard_focus = false;
                }
            }
        }
        let dragging = !self.captured.is_empty();
        let keyboard = self.keyboard_focus || accepts_pointer || dragging;
        let mut input = raw.clone();
        if let Some(origin) = new_press_origin {
            input.start_pointer_motion_at(origin);
        }
        input.restrict_buttons(keyboard, |button| self.captured.contains(&button));
        if !accepts_pointer && !dragging {
            input.clear_pointer_motion();
        } else if !accepts_pointer {
            let scroll = input.scroll_delta();
            input.inject_scroll(-scroll.x, -scroll.y);
        }
        input.rebase_pointer(Vec2::new(content.left(), content.top()) * pixels_per_point);
        input.inject_resize(
            (content.width() * pixels_per_point).round().max(1.0) as u32,
            (content.height() * pixels_per_point).round().max(1.0) as u32,
        );
        self.captured.retain(|button| raw.get_mouse_button(*button));
        self.previous = input.clone();
        RoutedPreviewInput {
            input,
            camera: Some(camera),
            content_rect: Some(content),
        }
    }

    fn cancel(
        &mut self,
        camera: Option<NodeHandle>,
        content_rect: Option<Rect>,
    ) -> RoutedPreviewInput {
        self.captured.clear();
        self.keyboard_focus = false;
        let mut input = self.previous.clone();
        input.start_frame();
        input.inject_focus(false);
        self.previous = input.clone();
        RoutedPreviewInput {
            input,
            camera,
            content_rect,
        }
    }
}
