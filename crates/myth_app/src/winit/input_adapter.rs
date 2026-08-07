//! Winit input event adapter.
//!
//! Translates Winit input events into the engine's platform-agnostic input types.

use glam::Vec2;
use winit::event::{DeviceEvent, ElementState, MouseScrollDelta, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

use myth_resources::input::{ButtonState, Input, Key, MouseButton, TouchPhase};

/// Translates Winit's `PhysicalKey` to the engine's `Key`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn translate_key(physical_key: PhysicalKey) -> Option<Key> {
    let PhysicalKey::Code(code) = physical_key else {
        return None;
    };

    let key = match code {
        // Letter keys
        KeyCode::KeyA => Key::A,
        KeyCode::KeyB => Key::B,
        KeyCode::KeyC => Key::C,
        KeyCode::KeyD => Key::D,
        KeyCode::KeyE => Key::E,
        KeyCode::KeyF => Key::F,
        KeyCode::KeyG => Key::G,
        KeyCode::KeyH => Key::H,
        KeyCode::KeyI => Key::I,
        KeyCode::KeyJ => Key::J,
        KeyCode::KeyK => Key::K,
        KeyCode::KeyL => Key::L,
        KeyCode::KeyM => Key::M,
        KeyCode::KeyN => Key::N,
        KeyCode::KeyO => Key::O,
        KeyCode::KeyP => Key::P,
        KeyCode::KeyQ => Key::Q,
        KeyCode::KeyR => Key::R,
        KeyCode::KeyS => Key::S,
        KeyCode::KeyT => Key::T,
        KeyCode::KeyU => Key::U,
        KeyCode::KeyV => Key::V,
        KeyCode::KeyW => Key::W,
        KeyCode::KeyX => Key::X,
        KeyCode::KeyY => Key::Y,
        KeyCode::KeyZ => Key::Z,

        // Number keys
        KeyCode::Digit0 => Key::Key0,
        KeyCode::Digit1 => Key::Key1,
        KeyCode::Digit2 => Key::Key2,
        KeyCode::Digit3 => Key::Key3,
        KeyCode::Digit4 => Key::Key4,
        KeyCode::Digit5 => Key::Key5,
        KeyCode::Digit6 => Key::Key6,
        KeyCode::Digit7 => Key::Key7,
        KeyCode::Digit8 => Key::Key8,
        KeyCode::Digit9 => Key::Key9,

        // Function keys
        KeyCode::F1 => Key::F1,
        KeyCode::F2 => Key::F2,
        KeyCode::F3 => Key::F3,
        KeyCode::F4 => Key::F4,
        KeyCode::F5 => Key::F5,
        KeyCode::F6 => Key::F6,
        KeyCode::F7 => Key::F7,
        KeyCode::F8 => Key::F8,
        KeyCode::F9 => Key::F9,
        KeyCode::F10 => Key::F10,
        KeyCode::F11 => Key::F11,
        KeyCode::F12 => Key::F12,

        // Control keys
        KeyCode::Space => Key::Space,
        KeyCode::Enter => Key::Enter,
        KeyCode::Escape => Key::Escape,
        KeyCode::Backspace => Key::Backspace,
        KeyCode::Tab => Key::Tab,
        KeyCode::Delete => Key::Delete,
        KeyCode::Insert => Key::Insert,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,

        // Modifier keys
        KeyCode::ShiftLeft => Key::ShiftLeft,
        KeyCode::ShiftRight => Key::ShiftRight,
        KeyCode::ControlLeft => Key::ControlLeft,
        KeyCode::ControlRight => Key::ControlRight,
        KeyCode::AltLeft => Key::AltLeft,
        KeyCode::AltRight => Key::AltRight,
        KeyCode::SuperLeft => Key::SuperLeft,
        KeyCode::SuperRight => Key::SuperRight,

        // Arrow keys
        KeyCode::ArrowUp => Key::ArrowUp,
        KeyCode::ArrowDown => Key::ArrowDown,
        KeyCode::ArrowLeft => Key::ArrowLeft,
        KeyCode::ArrowRight => Key::ArrowRight,

        // Punctuation keys
        KeyCode::Comma => Key::Comma,
        KeyCode::Period => Key::Period,
        KeyCode::Slash => Key::Slash,
        KeyCode::Backslash => Key::Backslash,
        KeyCode::Semicolon => Key::Semicolon,
        KeyCode::Quote => Key::Quote,
        KeyCode::BracketLeft => Key::BracketLeft,
        KeyCode::BracketRight => Key::BracketRight,
        KeyCode::Minus => Key::Minus,
        KeyCode::Equal => Key::Equal,
        KeyCode::Backquote => Key::Grave,

        // Numpad keys
        KeyCode::Numpad0 => Key::Numpad0,
        KeyCode::Numpad1 => Key::Numpad1,
        KeyCode::Numpad2 => Key::Numpad2,
        KeyCode::Numpad3 => Key::Numpad3,
        KeyCode::Numpad4 => Key::Numpad4,
        KeyCode::Numpad5 => Key::Numpad5,
        KeyCode::Numpad6 => Key::Numpad6,
        KeyCode::Numpad7 => Key::Numpad7,
        KeyCode::Numpad8 => Key::Numpad8,
        KeyCode::Numpad9 => Key::Numpad9,
        KeyCode::NumpadAdd => Key::NumpadAdd,
        KeyCode::NumpadSubtract => Key::NumpadSubtract,
        KeyCode::NumpadMultiply => Key::NumpadMultiply,
        KeyCode::NumpadDivide => Key::NumpadDivide,
        KeyCode::NumpadDecimal => Key::NumpadDecimal,
        KeyCode::NumpadEnter => Key::NumpadEnter,

        _ => return None,
    };

    Some(key)
}

/// Translates Winit's `MouseButton` to the engine's `MouseButton`.
#[must_use]
pub fn translate_mouse_button(button: winit::event::MouseButton) -> MouseButton {
    match button {
        winit::event::MouseButton::Left => MouseButton::Left,
        winit::event::MouseButton::Right => MouseButton::Right,
        winit::event::MouseButton::Middle => MouseButton::Middle,
        winit::event::MouseButton::Back => MouseButton::Back,
        winit::event::MouseButton::Forward => MouseButton::Forward,
        winit::event::MouseButton::Other(id) => MouseButton::Other(id),
    }
}

/// Translates Winit's `ElementState` to the engine's `ButtonState`.
#[must_use]
pub fn translate_element_state(state: ElementState) -> ButtonState {
    match state {
        ElementState::Pressed => ButtonState::Pressed,
        ElementState::Released => ButtonState::Released,
    }
}

/// Translates Winit's `TouchPhase` to the engine's `TouchPhase`.
#[must_use]
pub fn translate_touch_phase(phase: winit::event::TouchPhase) -> TouchPhase {
    match phase {
        winit::event::TouchPhase::Started => TouchPhase::Started,
        winit::event::TouchPhase::Moved => TouchPhase::Moved,
        winit::event::TouchPhase::Ended => TouchPhase::Ended,
        winit::event::TouchPhase::Cancelled => TouchPhase::Cancelled,
    }
}

/// Processes input-continuity events that must take effect before application
/// or UI event consumption can stop normal input dispatch.
///
/// `CursorLeft` is an absolute-pointer boundary: platforms need not deliver a
/// release performed outside the window or browser canvas. It releases only
/// mouse buttons, leaving held keyboard controls and focus intact. Relative
/// pointer-lock motion arrives through [`process_device_event`] and does not
/// enter this path.
pub(super) fn process_window_event_before_user_handler(input: &mut Input, event: &WindowEvent) {
    if matches!(event, WindowEvent::CursorLeft { .. }) {
        input.release_all_mouse_buttons();
    }
}

/// Processes a window event after the user handler has had an opportunity to
/// consume it.
///
/// Consumption may suppress the beginning or continuation of an interaction,
/// but never its release/cancellation edge. Otherwise a key, mouse button, or
/// touch that began as scene input can remain held forever after UI focus moves
/// underneath it before the matching terminal event arrives.
pub(super) fn process_window_event_after_user_handler(
    input: &mut Input,
    event: &WindowEvent,
    coordinate_scale: Vec2,
    consumed: bool,
) {
    if !consumed {
        process_window_event(input, event, coordinate_scale);
        return;
    }

    match event {
        WindowEvent::KeyboardInput { event, .. } => {
            process_consumed_keyboard_event(input, event.physical_key, event.state);
        }
        WindowEvent::MouseInput {
            state: ElementState::Released,
            button,
            ..
        } => input.inject_mouse_button(translate_mouse_button(*button), ButtonState::Released),
        WindowEvent::Touch(touch)
            if matches!(
                touch.phase,
                winit::event::TouchPhase::Ended | winit::event::TouchPhase::Cancelled
            ) =>
        {
            input.inject_touch(
                touch.id,
                translate_touch_phase(touch.phase),
                touch.location.x as f32 * coordinate_scale.x,
                touch.location.y as f32 * coordinate_scale.y,
            );
        }
        _ => {}
    }
}

fn process_consumed_keyboard_event(
    input: &mut Input,
    physical_key: PhysicalKey,
    state: ElementState,
) {
    if state == ElementState::Released
        && let Some(key) = translate_key(physical_key)
    {
        input.inject_key(key, ButtonState::Released);
    }
}

/// Processes a Winit window event and injects it into `Input`.
pub fn process_window_event(input: &mut Input, event: &WindowEvent, coordinate_scale: Vec2) {
    match event {
        WindowEvent::KeyboardInput { event, .. } => {
            if let Some(key) = translate_key(event.physical_key) {
                let state = translate_element_state(event.state);
                input.inject_key(key, state);
            }
        }

        WindowEvent::CursorMoved { position, .. } => {
            input.inject_mouse_position(
                position.x as f32 * coordinate_scale.x,
                position.y as f32 * coordinate_scale.y,
            );
        }

        WindowEvent::MouseInput { state, button, .. } => {
            let engine_button = translate_mouse_button(*button);
            let engine_state = translate_element_state(*state);
            input.inject_mouse_button(engine_button, engine_state);
        }

        WindowEvent::MouseWheel { delta, .. } => {
            let (dx, dy) = match delta {
                MouseScrollDelta::LineDelta(x, y) => (*x, *y),
                MouseScrollDelta::PixelDelta(pos) => {
                    const PIXEL_SCALE: f32 = 0.01;
                    (pos.x as f32 * PIXEL_SCALE, pos.y as f32 * PIXEL_SCALE)
                }
            };
            input.inject_scroll(dx, dy);
        }

        WindowEvent::Touch(touch) => {
            let phase = translate_touch_phase(touch.phase);
            input.inject_touch(
                touch.id,
                phase,
                touch.location.x as f32 * coordinate_scale.x,
                touch.location.y as f32 * coordinate_scale.y,
            );
        }

        _ => {}
    }
}

/// Processes device-level events that remain available while the cursor is locked.
pub fn process_device_event(input: &mut Input, event: &DeviceEvent) {
    if let DeviceEvent::MouseMotion { delta } = event {
        input.inject_relative_mouse_motion(delta.0 as f32, delta.1 as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::{
        dpi::PhysicalPosition,
        event::{DeviceId, Force, MouseButton as WinitMouseButton, Touch},
        keyboard::{KeyCode, PhysicalKey},
    };

    fn touch_event(id: u64, phase: winit::event::TouchPhase, x: f64, y: f64) -> WindowEvent {
        WindowEvent::Touch(Touch {
            device_id: DeviceId::dummy(),
            phase,
            location: PhysicalPosition::new(x, y),
            force: Some(Force::Normalized(0.5)),
            id,
        })
    }

    #[test]
    fn cursor_left_releases_mouse_even_if_normal_dispatch_is_consumed() {
        let mut input = Input::new();
        input.inject_key(Key::W, ButtonState::Pressed);
        input.inject_mouse_button(MouseButton::Left, ButtonState::Pressed);

        let event = WindowEvent::CursorLeft {
            device_id: DeviceId::dummy(),
        };
        process_window_event_before_user_handler(&mut input, &event);
        // A UI consumer returning true means `process_window_event` is not
        // called. The consumption-independent boundary has already applied.

        assert!(!input.get_mouse_button(MouseButton::Left));
        assert!(input.get_mouse_button_up(MouseButton::Left));
        assert!(input.get_key(Key::W));
        assert!(input.is_focused());
    }

    #[test]
    fn ordinary_cursor_motion_and_in_window_release_keep_the_normal_path() {
        let mut input = Input::new();
        input.inject_mouse_button(MouseButton::Left, ButtonState::Pressed);

        let moved = WindowEvent::CursorMoved {
            device_id: DeviceId::dummy(),
            position: winit::dpi::PhysicalPosition::new(24.0, 36.0),
        };
        process_window_event_before_user_handler(&mut input, &moved);
        process_window_event(&mut input, &moved, Vec2::ONE);
        assert!(input.get_mouse_button(MouseButton::Left));
        assert_eq!(input.mouse_position(), Vec2::new(24.0, 36.0));

        let released = WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state: ElementState::Released,
            button: WinitMouseButton::Left,
        };
        process_window_event_before_user_handler(&mut input, &released);
        assert!(input.get_mouse_button(MouseButton::Left));
        process_window_event(&mut input, &released, Vec2::ONE);
        assert!(!input.get_mouse_button(MouseButton::Left));
        assert!(input.get_mouse_button_up(MouseButton::Left));
    }

    #[test]
    fn consumed_release_edges_still_reach_myth_input() {
        let mut input = Input::new();

        input.inject_key(Key::W, ButtonState::Pressed);
        process_window_event_after_user_handler(
            &mut input,
            &WindowEvent::MouseInput {
                device_id: DeviceId::dummy(),
                state: ElementState::Pressed,
                button: WinitMouseButton::Middle,
            },
            Vec2::ONE,
            false,
        );
        assert!(input.get_key(Key::W));
        assert!(input.get_mouse_button(MouseButton::Middle));

        process_consumed_keyboard_event(
            &mut input,
            PhysicalKey::Code(KeyCode::KeyW),
            ElementState::Released,
        );
        process_window_event_after_user_handler(
            &mut input,
            &WindowEvent::MouseInput {
                device_id: DeviceId::dummy(),
                state: ElementState::Released,
                button: WinitMouseButton::Middle,
            },
            Vec2::ONE,
            true,
        );

        assert!(!input.get_key(Key::W));
        assert!(input.get_key_up(Key::W));
        assert!(!input.get_mouse_button(MouseButton::Middle));
        assert!(input.get_mouse_button_up(MouseButton::Middle));
    }

    #[test]
    fn consumed_touch_end_releases_its_synthetic_mouse_state() {
        let mut input = Input::new();
        let scale = Vec2::new(2.0, 3.0);

        process_window_event_after_user_handler(
            &mut input,
            &touch_event(7, winit::event::TouchPhase::Started, 10.0, 20.0),
            scale,
            false,
        );
        assert!(input.get_mouse_button(MouseButton::Left));
        assert_eq!(input.mouse_position(), Vec2::new(20.0, 60.0));

        process_window_event_after_user_handler(
            &mut input,
            &touch_event(7, winit::event::TouchPhase::Ended, 12.0, 23.0),
            scale,
            true,
        );

        assert!(!input.get_mouse_button(MouseButton::Left));
        assert!(input.get_mouse_button_up(MouseButton::Left));
        let tap = input
            .touch_tap()
            .expect("a completed single touch remains a tap");
        assert_eq!(tap.position(), Vec2::new(24.0, 69.0));
    }

    #[test]
    fn consumed_touch_cancel_releases_multi_touch_mouse_state_without_a_tap() {
        let mut input = Input::new();

        for (id, x) in [(1, 10.0), (2, 20.0)] {
            process_window_event_after_user_handler(
                &mut input,
                &touch_event(id, winit::event::TouchPhase::Started, x, 15.0),
                Vec2::ONE,
                false,
            );
        }
        assert!(!input.get_mouse_button(MouseButton::Left));
        assert!(input.get_mouse_button(MouseButton::Right));

        process_window_event_after_user_handler(
            &mut input,
            &touch_event(1, winit::event::TouchPhase::Cancelled, 10.0, 15.0),
            Vec2::ONE,
            true,
        );
        assert!(input.get_mouse_button(MouseButton::Left));
        assert!(!input.get_mouse_button(MouseButton::Right));

        process_window_event_after_user_handler(
            &mut input,
            &touch_event(2, winit::event::TouchPhase::Cancelled, 20.0, 15.0),
            Vec2::ONE,
            true,
        );
        assert!(!input.get_mouse_button(MouseButton::Left));
        assert!(!input.get_mouse_button(MouseButton::Right));
        assert!(input.touch_tap().is_none());
    }

    #[test]
    fn consumed_ui_only_touch_terminal_does_not_release_physical_mouse_input() {
        let mut input = Input::new();
        input.inject_mouse_button(MouseButton::Right, ButtonState::Pressed);

        // The UI consumed this touch's Start, so Myth has no touch with id 11.
        // Its mandatory terminal delivery must therefore be a no-op rather
        // than taking ownership of the independently held physical mouse.
        process_window_event_after_user_handler(
            &mut input,
            &touch_event(11, winit::event::TouchPhase::Ended, 5.0, 6.0),
            Vec2::ONE,
            true,
        );
        process_window_event_after_user_handler(
            &mut input,
            &touch_event(12, winit::event::TouchPhase::Cancelled, 5.0, 6.0),
            Vec2::ONE,
            true,
        );

        assert!(input.get_mouse_button(MouseButton::Right));
        assert!(!input.get_mouse_button_up(MouseButton::Right));
        assert!(!input.touch_mouse_changed_this_frame());
    }

    #[test]
    fn consumed_press_and_motion_do_not_begin_or_continue_scene_input() {
        let mut input = Input::new();

        process_consumed_keyboard_event(
            &mut input,
            PhysicalKey::Code(KeyCode::KeyW),
            ElementState::Pressed,
        );
        process_window_event_after_user_handler(
            &mut input,
            &WindowEvent::MouseInput {
                device_id: DeviceId::dummy(),
                state: ElementState::Pressed,
                button: WinitMouseButton::Left,
            },
            Vec2::ONE,
            true,
        );
        process_window_event_after_user_handler(
            &mut input,
            &touch_event(3, winit::event::TouchPhase::Started, 5.0, 6.0),
            Vec2::ONE,
            true,
        );
        process_window_event_after_user_handler(
            &mut input,
            &WindowEvent::CursorMoved {
                device_id: DeviceId::dummy(),
                position: PhysicalPosition::new(40.0, 50.0),
            },
            Vec2::ONE,
            true,
        );

        assert!(!input.get_key(Key::W));
        assert!(!input.get_mouse_button(MouseButton::Left));
        assert_eq!(input.mouse_position(), Vec2::ZERO);
        assert!(!input.touch_mouse_changed_this_frame());
    }

    #[test]
    fn pointer_lock_device_motion_does_not_end_held_mouse_input() {
        let mut input = Input::new();
        input.inject_mouse_button(MouseButton::Right, ButtonState::Pressed);

        process_device_event(&mut input, &DeviceEvent::MouseMotion { delta: (7.0, -5.0) });

        assert!(input.get_mouse_button(MouseButton::Right));
        assert_eq!(input.relative_mouse_delta(), Vec2::new(7.0, -5.0));
    }
}
