use egui::{Context, Pos2, Rect};
use glam::Vec2;
use myth::resources::{ButtonState, Input, Key, MouseButton};
use myth_editor::viewport::camera::CameraAspect;
use myth_editor::viewport::camera::CameraView;
use myth_editor::viewport::input::PreviewInputRouter;
use myth_editor::viewport::input::RoutedPreviewInput;
use myth_editor::viewport::input::process_window_event;
use myth_scene_io::{CameraDocument, LoadedScene, NodeDocument, SceneDocument};

struct Harness {
    router: PreviewInputRouter,
    context: Context,
    scene: LoadedScene,
    raw: Input,
}

impl Harness {
    async fn new() -> Self {
        let mut doc = SceneDocument::new();
        for id in ["first", "second"] {
            let mut node = NodeDocument::new(id);
            node.transform.translation = [0.0, 0.0, 10.0];
            node.camera = Some(
                CameraDocument::from_runtime(&myth::prelude::Camera::new_perspective(
                    60.0, 2.0, 0.1,
                ))
                .unwrap(),
            );
            doc.nodes.push(node);
            doc.roots.push(id.into());
        }
        doc.active_camera = Some("first".into());
        let context = Context::default();
        let _ = context.run_ui(
            egui::RawInput {
                focused: true,
                ..Default::default()
            },
            |_| {},
        );
        Self {
            router: PreviewInputRouter::default(),
            context,
            scene: doc.instantiate(".").await.unwrap(),
            raw: Input::default(),
        }
    }

    fn route(&mut self, interacting: bool, blocked: bool) -> RoutedPreviewInput {
        self.router.route(
            &self.raw,
            &self.context,
            viewport(),
            interacting,
            &CameraView::ActiveScene,
            CameraAspect::Fixed,
            &self.scene,
            blocked,
        )
    }
}

fn viewport() -> Rect {
    Rect::from_min_size(Pos2::new(100.0, 100.0), egui::vec2(600.0, 400.0))
}

#[tokio::test]
async fn raw_window_boundaries_end_drag_without_losing_keyboard_or_sticking_after_focus_return() {
    use winit::dpi::PhysicalPosition;
    use winit::event::{DeviceId, ElementState, WindowEvent};
    let mut h = Harness::new().await;
    let device_id = DeviceId::dummy();
    process_window_event(
        &mut h.raw,
        &WindowEvent::CursorMoved {
            device_id,
            position: PhysicalPosition::new(300.0, 220.0),
        },
    );
    process_window_event(
        &mut h.raw,
        &WindowEvent::MouseInput {
            device_id,
            state: ElementState::Pressed,
            button: winit::event::MouseButton::Left,
        },
    );
    h.raw.inject_key(Key::G, ButtonState::Pressed);
    assert!(
        h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
    h.raw.start_frame();

    // Window exit is distinct from leaving the viewport while still in egui.
    // Platforms need not send the release made outside the native window.
    process_window_event(&mut h.raw, &WindowEvent::CursorLeft { device_id });
    let exited = h.route(false, false);
    assert!(exited.input.get_mouse_button_up(MouseButton::Left));
    assert!(exited.input.get_key(Key::G));
    assert!(exited.input.is_focused());
    h.raw.start_frame();
    process_window_event(
        &mut h.raw,
        &WindowEvent::CursorMoved {
            device_id,
            position: PhysicalPosition::new(320.0, 240.0),
        },
    );
    assert!(
        !h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );

    process_window_event(
        &mut h.raw,
        &WindowEvent::MouseInput {
            device_id,
            state: ElementState::Pressed,
            button: winit::event::MouseButton::Left,
        },
    );
    assert!(
        h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
    h.raw.start_frame();
    // Losing and regaining focus within one update must still cancel gestures.
    process_window_event(&mut h.raw, &WindowEvent::Focused(false));
    process_window_event(&mut h.raw, &WindowEvent::Focused(true));
    let cancelled = h.route(true, false);
    assert!(cancelled.input.get_mouse_button_up(MouseButton::Left));
    assert!(cancelled.input.get_key_up(Key::G));
    h.raw.start_frame();
    let returned = h.route(true, false);
    assert!(returned.input.is_focused());
    assert!(!returned.input.get_mouse_button(MouseButton::Left));
    assert!(!returned.input.get_key(Key::G));
}

#[tokio::test]
async fn viewport_mapping_preserves_only_motion_after_press_and_input_edges() {
    let mut h = Harness::new().await;
    h.raw.inject_mouse_position(20.0, 20.0);
    h.raw.start_frame();
    h.raw.inject_mouse_position(300.0, 220.0);
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    h.raw.inject_mouse_position(310.0, 240.0);
    h.raw.inject_key(Key::G, ButtonState::Pressed);
    h.raw.inject_scroll(0.0, 2.0);
    let routed = h.route(true, false);
    assert_eq!(routed.input.mouse_position(), Vec2::new(210.0, 90.0));
    assert_eq!(routed.input.mouse_delta(), Vec2::new(10.0, 20.0));
    assert_eq!(routed.input.screen_size(), Vec2::new(600.0, 300.0));
    assert_eq!(routed.input.scroll_delta(), Vec2::new(0.0, 2.0));
    assert!(routed.input.get_mouse_button_down(MouseButton::Left));
    assert!(routed.input.get_key_down(Key::G));
    assert_eq!(routed.camera, h.scene.scene.active_camera);
    assert_eq!(h.raw.mouse_position(), Vec2::new(310.0, 240.0));
}

#[tokio::test]
async fn panel_origin_and_viewport_overlay_cannot_capture_a_drag() {
    let mut h = Harness::new().await;
    h.raw.inject_mouse_position(10.0, 220.0);
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    h.raw.inject_mouse_position(300.0, 220.0);
    assert!(
        !h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
    h.raw.start_frame();
    h.raw.inject_mouse_position(330.0, 230.0);
    assert!(
        !h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Released);
    h.raw.start_frame();
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    assert!(
        !h.route(false, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
    h.raw.start_frame();
    assert!(
        !h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
}

#[tokio::test]
async fn letterbox_rejects_wheel_and_drag_but_captured_motion_can_leave_viewport() {
    let mut h = Harness::new().await;
    h.raw.inject_mouse_position(300.0, 120.0);
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    h.raw.inject_scroll(0.0, 2.0);
    let bar = h.route(true, false);
    assert!(!bar.input.get_mouse_button(MouseButton::Left));
    assert_eq!(bar.input.scroll_delta(), Vec2::ZERO);
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Released);
    h.raw.start_frame();
    h.raw.inject_mouse_position(300.0, 220.0);
    h.raw
        .inject_mouse_button(MouseButton::Right, ButtonState::Pressed);
    assert!(
        h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Right)
    );
    h.raw.start_frame();
    h.raw.inject_mouse_position(750.0, 230.0);
    h.raw.inject_scroll(0.0, 2.0);
    let outside = h.route(false, false);
    assert!(outside.input.get_mouse_button(MouseButton::Right));
    assert_eq!(outside.input.mouse_delta(), Vec2::new(450.0, 10.0));
    assert_eq!(outside.input.scroll_delta(), Vec2::ZERO);
    h.raw.start_frame();
    h.raw
        .inject_mouse_button(MouseButton::Right, ButtonState::Released);
    assert!(
        h.route(false, false)
            .input
            .get_mouse_button_up(MouseButton::Right)
    );
}

#[tokio::test]
async fn modal_and_text_focus_cancel_capture_and_require_a_fresh_press() {
    let mut h = Harness::new().await;
    h.raw.inject_mouse_position(300.0, 220.0);
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    h.raw.inject_key(Key::G, ButtonState::Pressed);
    assert!(
        h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
    h.raw.start_frame();
    let cancelled = h.route(true, true);
    assert!(cancelled.input.get_mouse_button_up(MouseButton::Left));
    assert!(cancelled.input.get_key_up(Key::G));
    assert!(!cancelled.input.is_focused());
    assert!(
        !h.route(true, true)
            .input
            .get_mouse_button_up(MouseButton::Left)
    );
    assert!(
        !h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Released);
    h.raw.start_frame();
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    let mut code = String::new();
    let _ = h.context.run_ui(
        egui::RawInput {
            focused: true,
            ..Default::default()
        },
        |ui| {
            ui.add(egui::TextEdit::singleline(&mut code))
                .request_focus();
        },
    );
    assert!(h.context.text_edit_focused());
    assert!(
        !h.route(true, false)
            .input
            .get_mouse_button(MouseButton::Left)
    );
    assert!(!h.route(true, false).input.get_key(Key::G));
}

#[tokio::test]
async fn camera_switch_and_editor_view_do_not_leak_an_existing_gesture() {
    let mut h = Harness::new().await;
    h.raw.inject_mouse_position(300.0, 220.0);
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    h.route(true, false);
    h.raw.start_frame();
    let routed = h.router.route(
        &h.raw,
        &h.context,
        viewport(),
        true,
        &CameraView::Camera("second".into()),
        CameraAspect::Viewport,
        &h.scene,
        false,
    );
    assert_eq!(routed.camera, h.scene.node("second"));
    assert!(!routed.input.get_mouse_button(MouseButton::Left));
    assert_eq!(routed.input.screen_size(), Vec2::new(600.0, 400.0));
    assert_eq!(h.scene.scene.active_camera, h.scene.node("first"));
    let editor = h.router.route(
        &h.raw,
        &h.context,
        viewport(),
        true,
        &CameraView::Editor,
        CameraAspect::Viewport,
        &h.scene,
        false,
    );
    assert!(editor.camera.is_none());
    assert!(!editor.input.is_focused());
}

#[tokio::test]
async fn physical_dpi_mapping_uses_the_actual_camera_image_size() {
    let mut h = Harness::new().await;
    h.context.set_pixels_per_point(2.0);
    let _ = h.context.run_ui(
        egui::RawInput {
            focused: true,
            ..Default::default()
        },
        |_| {},
    );
    assert!((h.context.pixels_per_point() - 2.0).abs() < 1.0e-6);
    h.raw.inject_mouse_position(600.0, 440.0);
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    h.raw.inject_mouse_position(620.0, 480.0);
    let input = h.route(true, false).input;
    assert_eq!(input.mouse_position(), Vec2::new(420.0, 180.0));
    assert_eq!(input.mouse_delta(), Vec2::new(20.0, 40.0));
    assert_eq!(input.screen_size(), Vec2::new(1_200.0, 600.0));
}

#[tokio::test]
async fn routed_secondary_camera_controls_do_not_change_the_authored_main_camera() {
    let mut h = Harness::new().await;
    let mut document = h.scene.snapshot().unwrap();
    for camera in ["first", "second"] {
        let behavior =
            myth_scene_io::create_orbit_camera_behavior(&document, camera, None).unwrap();
        document.behaviors.push(behavior);
    }
    h.scene =
        myth_editor::scene::workflow::instantiate_preview(&document, std::path::Path::new("."))
            .await
            .unwrap();
    h.raw.inject_mouse_position(300.0, 220.0);
    h.raw
        .inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
    h.raw.inject_mouse_position(350.0, 240.0);
    let routed = h.router.route(
        &h.raw,
        &h.context,
        viewport(),
        true,
        &CameraView::Camera("second".into()),
        CameraAspect::Fixed,
        &h.scene,
        false,
    );
    let original = h.scene.scene.active_camera;
    let first = h.scene.node("first").unwrap();
    let second = h.scene.node("second").unwrap();
    let first_position = h.scene.scene.node(first).unwrap().transform.position;
    let second_position = h.scene.scene.node(second).unwrap().transform.position;
    h.scene.scene.active_camera = routed.camera;
    h.scene.scene.update(&routed.input, 1.0 / 60.0);
    h.scene.scene.active_camera = original;
    assert_eq!(h.scene.scene.active_camera, Some(first));
    assert_eq!(
        h.scene.scene.node(first).unwrap().transform.position,
        first_position
    );
    assert!(
        h.scene
            .scene
            .node(second)
            .unwrap()
            .transform
            .position
            .distance(second_position)
            > 0.1
    );
    assert!(h.scene.scene.drain_behavior_diagnostics().is_empty());
}
