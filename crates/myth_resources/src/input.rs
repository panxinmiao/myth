//! Platform-agnostic input system
//!
//! Defines input types and state containers that do not depend on any GUI library.
//! Concrete platform adapters (e.g., Winit Adapter) are responsible for translating
//! platform events into these types.

use glam::Vec2;
use rustc_hash::{FxHashMap, FxHashSet};

/// Keyboard key enumeration (platform-agnostic)
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Key {
    // Letter keys
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,

    // Number keys
    Key0,
    Key1,
    Key2,
    Key3,
    Key4,
    Key5,
    Key6,
    Key7,
    Key8,
    Key9,

    // Function keys
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,

    // Control keys
    Space,
    Enter,
    Escape,
    Backspace,
    Tab,
    Delete,
    Insert,
    Home,
    End,
    PageUp,
    PageDown,

    // Modifier keys
    ShiftLeft,
    ShiftRight,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    SuperLeft,
    SuperRight,

    // Arrow keys
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,

    // Punctuation
    Comma,
    Period,
    Slash,
    Backslash,
    Semicolon,
    Quote,
    BracketLeft,
    BracketRight,
    Minus,
    Equal,
    Grave,

    // Numpad
    Numpad0,
    Numpad1,
    Numpad2,
    Numpad3,
    Numpad4,
    Numpad5,
    Numpad6,
    Numpad7,
    Numpad8,
    Numpad9,
    NumpadAdd,
    NumpadSubtract,
    NumpadMultiply,
    NumpadDivide,
    NumpadDecimal,
    NumpadEnter,
}

/// Mouse button enumeration
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
    Other(u16),
}

/// Button state
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ButtonState {
    Pressed,
    Released,
}

/// Platform-agnostic touch phase
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum TouchPhase {
    Started,
    Moved,
    Ended,
    Cancelled,
}

/// Completed single-contact tap reported independently of synthetic mouse input.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct TouchTap {
    position: Vec2,
    max_travel: f32,
}

impl TouchTap {
    #[must_use]
    pub const fn position(self) -> Vec2 {
        self.position
    }

    #[must_use]
    pub const fn max_travel(self) -> f32 {
        self.max_travel
    }
}

#[derive(Debug, Copy, Clone)]
struct PrimaryTouchGesture {
    id: u64,
    origin: Vec2,
    max_travel: f32,
}

/// Platform-agnostic input state container
#[derive(Debug, Clone)]
pub struct Input {
    // Keyboard state
    pressed_keys: FxHashSet<Key>,
    just_pressed_keys: FxHashSet<Key>,
    just_released_keys: FxHashSet<Key>,

    // Mouse button state
    pressed_mouse: FxHashSet<MouseButton>,
    just_pressed_mouse: FxHashSet<MouseButton>,
    just_released_mouse: FxHashSet<MouseButton>,
    mouse_press_positions: FxHashMap<MouseButton, Vec2>,

    // Mouse position and movement
    mouse_position: Vec2,
    mouse_delta: Vec2,
    relative_mouse_delta: Vec2,
    scroll_delta: Vec2,

    // Window state
    screen_size: Vec2,
    focused: bool,
    focus_lost_this_frame: bool,

    // Touch state
    touches: FxHashMap<u64, Vec2>,
    primary_touch_gesture: Option<PrimaryTouchGesture>,
    touch_tap: Option<TouchTap>,
    touch_mouse_changed_this_frame: bool,
}

impl Input {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pressed_keys: FxHashSet::default(),
            just_pressed_keys: FxHashSet::default(),
            just_released_keys: FxHashSet::default(),
            pressed_mouse: FxHashSet::default(),
            just_pressed_mouse: FxHashSet::default(),
            just_released_mouse: FxHashSet::default(),
            mouse_press_positions: FxHashMap::default(),
            mouse_position: Vec2::ZERO,
            mouse_delta: Vec2::ZERO,
            relative_mouse_delta: Vec2::ZERO,
            scroll_delta: Vec2::ZERO,
            screen_size: Vec2::ZERO,
            focused: true,
            focus_lost_this_frame: false,
            touches: FxHashMap::default(),
            primary_touch_gesture: None,
            touch_tap: None,
            touch_mouse_changed_this_frame: false,
        }
    }

    // ========== System API (called by Engine/Adapter) ==========

    /// Clears transient state at the start of each frame (JustPressed/JustReleased/Delta)
    pub fn start_frame(&mut self) {
        self.mouse_press_positions
            .retain(|button, _| self.pressed_mouse.contains(button));
        self.just_pressed_keys.clear();
        self.just_released_keys.clear();
        self.just_pressed_mouse.clear();
        self.just_released_mouse.clear();
        self.mouse_delta = Vec2::ZERO;
        self.relative_mouse_delta = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
        self.focus_lost_this_frame = false;
        self.touch_tap = None;
        self.touch_mouse_changed_this_frame = false;
    }

    /// Injects a keyboard event
    pub fn inject_key(&mut self, key: Key, state: ButtonState) {
        match state {
            ButtonState::Pressed => {
                if self.pressed_keys.insert(key) {
                    self.just_pressed_keys.insert(key);
                }
            }
            ButtonState::Released => {
                if self.pressed_keys.remove(&key) {
                    self.just_released_keys.insert(key);
                }
            }
        }
    }

    /// Injects a mouse button event
    pub fn inject_mouse_button(&mut self, button: MouseButton, state: ButtonState) {
        match state {
            ButtonState::Pressed => {
                if self.pressed_mouse.insert(button) {
                    self.just_pressed_mouse.insert(button);
                    self.mouse_press_positions
                        .insert(button, self.mouse_position);
                }
            }
            ButtonState::Released => {
                if self.pressed_mouse.remove(&button) {
                    self.just_released_mouse.insert(button);
                }
            }
        }
    }

    /// Injects a mouse position update
    pub fn inject_mouse_position(&mut self, x: f32, y: f32) {
        let new_pos = Vec2::new(x, y);
        if self.mouse_position != Vec2::ZERO {
            self.mouse_delta += new_pos - self.mouse_position;
        }
        self.mouse_position = new_pos;
    }

    /// Injects unaccelerated relative mouse motion from a platform device event.
    ///
    /// This is kept separate from cursor-position deltas so pointer-locked
    /// first-person controls do not change the established orbit-control path.
    pub fn inject_relative_mouse_motion(&mut self, delta_x: f32, delta_y: f32) {
        self.relative_mouse_delta += Vec2::new(delta_x, delta_y);
    }

    /// Injects a scroll wheel event
    pub fn inject_scroll(&mut self, delta_x: f32, delta_y: f32) {
        self.scroll_delta += Vec2::new(delta_x, delta_y);
    }

    /// Injects a window resize event
    pub fn inject_resize(&mut self, width: u32, height: u32) {
        self.screen_size = Vec2::new(width as f32, height as f32);
    }

    /// Updates focus state and releases held buttons when focus is lost.
    ///
    /// Platforms do not guarantee matching release events after focus leaves
    /// the window. Synthesizing them here prevents movement keys from sticking.
    pub fn inject_focus(&mut self, focused: bool) {
        self.focused = focused;
        if focused {
            return;
        }

        self.focus_lost_this_frame = true;
        self.release_all_inputs();
    }

    /// Releases every held mouse button without changing keyboard, touch, or
    /// focus state.
    ///
    /// An absolute cursor can leave a window and be released outside it
    /// without the platform delivering a matching button event. Windowing
    /// integrations use this narrower continuity boundary to prevent stuck
    /// pointer gestures while preserving held movement keys. Repeated calls
    /// are idempotent.
    pub fn release_all_mouse_buttons(&mut self) {
        self.just_pressed_mouse.clear();
        self.just_released_mouse.extend(self.pressed_mouse.drain());
        self.mouse_press_positions.clear();
    }

    /// Releases every held key, mouse button, and touch without changing focus.
    ///
    /// Platform capture APIs can end independently of window focus (for
    /// example when Escape exits browser pointer lock). Release events are not
    /// guaranteed in that transition, so platform glue can use this to avoid
    /// leaving movement or gesture state stuck.
    pub fn release_all_inputs(&mut self) {
        self.just_pressed_keys.clear();
        self.just_released_keys.extend(self.pressed_keys.drain());
        self.release_all_mouse_buttons();
        self.touches.clear();
        self.primary_touch_gesture = None;
        self.touch_tap = None;
        self.touch_mouse_changed_this_frame = false;
        self.mouse_delta = Vec2::ZERO;
        self.relative_mouse_delta = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
    }

    /// Injects a touch event (for mobile platforms)
    pub fn inject_touch(&mut self, id: u64, phase: TouchPhase, x: f32, y: f32) {
        // UI or another input layer may have consumed the corresponding Start
        // while the terminal edge is still forwarded for continuity. Such an
        // unknown End/Cancel owns no Myth gesture and must not release an
        // unrelated physical mouse button through the touch compatibility
        // path below.
        if matches!(phase, TouchPhase::Ended | TouchPhase::Cancelled)
            && !self.touches.contains_key(&id)
        {
            return;
        }

        let current_pos = Vec2::new(x, y);
        self.touch_mouse_changed_this_frame = true;

        match phase {
            TouchPhase::Started => {
                let first_contact = self.touches.is_empty();
                self.touches.insert(id, current_pos);

                if self.touches.len() == 1 {
                    if first_contact {
                        self.primary_touch_gesture = Some(PrimaryTouchGesture {
                            id,
                            origin: current_pos,
                            max_travel: 0.0,
                        });
                    }
                    // single touch: simulate left mouse button down (rotate)
                    self.mouse_position = current_pos; // 防止镜头跳跃
                    self.inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
                } else if self.touches.len() == 2 {
                    self.primary_touch_gesture = None;
                    // two-finger touch: release left button, simulate right button down (Pan), and prepare for pinch zoom
                    self.inject_mouse_button(MouseButton::Left, ButtonState::Released);
                    self.inject_mouse_button(MouseButton::Right, ButtonState::Pressed);
                    self.mouse_position = self.calculate_touch_center();
                }
            }
            TouchPhase::Moved => {
                if let Some(gesture) = self.primary_touch_gesture.as_mut()
                    && gesture.id == id
                {
                    gesture.max_travel =
                        gesture.max_travel.max(current_pos.distance(gesture.origin));
                }
                if self.touches.len() == 2 {
                    // two-finger move: pan + pinch zoom
                    let old_center = self.calculate_touch_center();
                    let old_dist = self.calculate_touch_distance();

                    self.touches.insert(id, current_pos);

                    let new_center = self.calculate_touch_center();
                    let new_dist = self.calculate_touch_distance();

                    // simulate pan (mouse movement)
                    self.mouse_delta += new_center - old_center;
                    self.mouse_position = new_center;

                    // simulate zoom (mouse wheel)
                    // multiply by 0.1 as a moderate zoom damping factor
                    let zoom_delta = (new_dist - old_dist) * 0.1;
                    self.scroll_delta.y += zoom_delta;
                } else if self.touches.len() == 1 {
                    // single touch move: rotate
                    self.touches.insert(id, current_pos);
                    self.mouse_delta += current_pos - self.mouse_position;
                    self.mouse_position = current_pos;
                } else {
                    // more than two fingers, just record positions
                    self.touches.insert(id, current_pos);
                }
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                if let Some(mut gesture) = self.primary_touch_gesture.take()
                    && gesture.id == id
                    && self.touches.len() == 1
                    && phase == TouchPhase::Ended
                {
                    gesture.max_travel =
                        gesture.max_travel.max(current_pos.distance(gesture.origin));
                    self.touch_tap = Some(TouchTap {
                        position: current_pos,
                        max_travel: gesture.max_travel,
                    });
                }
                self.touches.remove(&id);

                if self.touches.is_empty() {
                    // all fingers lifted: release all buttons
                    self.inject_mouse_button(MouseButton::Left, ButtonState::Released);
                    self.inject_mouse_button(MouseButton::Right, ButtonState::Released);
                } else if self.touches.len() == 1 {
                    // from two fingers to one: return to rotate mode
                    self.inject_mouse_button(MouseButton::Right, ButtonState::Released);
                    self.inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
                    self.mouse_position = self.calculate_touch_center();
                }
            }
        }
    }

    fn calculate_touch_center(&self) -> Vec2 {
        if self.touches.is_empty() {
            return Vec2::ZERO;
        }
        let mut sum = Vec2::ZERO;
        for pos in self.touches.values() {
            sum += *pos;
        }
        sum / (self.touches.len() as f32)
    }

    fn calculate_touch_distance(&self) -> f32 {
        if self.touches.len() < 2 {
            return 0.0;
        }
        let mut iter = self.touches.values();
        let p1 = *iter.next().unwrap();
        let p2 = *iter.next().unwrap();
        p1.distance(p2)
    }
    // ========== User API (for game/scene logic queries) ==========

    /// Checks whether a key is currently held down
    #[must_use]
    pub fn get_key(&self, key: Key) -> bool {
        self.pressed_keys.contains(&key)
    }

    /// Checks whether a key was just pressed this frame
    #[must_use]
    pub fn get_key_down(&self, key: Key) -> bool {
        self.just_pressed_keys.contains(&key)
    }

    /// Checks whether a key was just released this frame
    #[must_use]
    pub fn get_key_up(&self, key: Key) -> bool {
        self.just_released_keys.contains(&key)
    }

    /// Checks whether a mouse button is currently held down
    #[must_use]
    pub fn get_mouse_button(&self, button: MouseButton) -> bool {
        self.pressed_mouse.contains(&button)
    }

    /// Checks whether a mouse button was just pressed this frame
    #[must_use]
    pub fn get_mouse_button_down(&self, button: MouseButton) -> bool {
        self.just_pressed_mouse.contains(&button)
    }

    /// Checks whether a mouse button was just released this frame
    #[must_use]
    pub fn get_mouse_button_up(&self, button: MouseButton) -> bool {
        self.just_released_mouse.contains(&button)
    }

    /// Returns the current mouse position
    #[must_use]
    pub fn mouse_position(&self) -> Vec2 {
        self.mouse_position
    }

    /// The cursor position where a held or just released gesture began, even when several
    /// cursor moves and the press arrive in the same application frame.
    #[must_use]
    pub fn mouse_button_press_position(&self, button: MouseButton) -> Option<Vec2> {
        self.mouse_press_positions.get(&button).copied()
    }

    /// Express cursor/touch positions relative to a viewport origin without
    /// introducing artificial movement or clearing button/key edge events.
    pub fn rebase_pointer(&mut self, origin: Vec2) {
        self.mouse_position -= origin;
        for position in self.mouse_press_positions.values_mut() {
            *position -= origin;
        }
        for position in self.touches.values_mut() {
            *position -= origin;
        }
        if let Some(gesture) = &mut self.primary_touch_gesture {
            gesture.origin -= origin;
        }
        if let Some(tap) = &mut self.touch_tap {
            tap.position -= origin;
        }
    }

    /// Remove buttons routed to another consumer, including their edge events.
    /// This performs no synthetic presses/releases. A router can forward its
    /// previous frame's releases separately when capture is cancelled.
    pub fn restrict_buttons(&mut self, keyboard: bool, mouse: impl Fn(MouseButton) -> bool) {
        if !keyboard {
            self.pressed_keys.clear();
            self.just_pressed_keys.clear();
            self.just_released_keys.clear();
        }
        self.pressed_mouse.retain(|button| mouse(*button));
        self.just_pressed_mouse.retain(|button| mouse(*button));
        self.just_released_mouse.retain(|button| mouse(*button));
        self.mouse_press_positions
            .retain(|button, _| mouse(*button));
    }

    /// Clear pointer motion and wheel events routed to another surface, while
    /// retaining key/button states and their press/release edges.
    pub fn clear_pointer_motion(&mut self) {
        self.mouse_delta = Vec2::ZERO;
        self.relative_mouse_delta = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
    }

    /// Start absolute-cursor motion at a gesture boundary. Hover movement that
    /// preceded a press in the same frame must not become a drag delta.
    pub fn start_pointer_motion_at(&mut self, origin: Vec2) {
        self.mouse_delta = self.mouse_position - origin;
    }

    /// Returns the mouse movement delta for this frame
    #[must_use]
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    /// Returns relative device mouse motion accumulated for this frame.
    ///
    /// Unlike [`mouse_delta`](Self::mouse_delta), this remains useful while the
    /// platform cursor is locked and has no changing absolute position.
    #[must_use]
    pub fn relative_mouse_delta(&self) -> Vec2 {
        self.relative_mouse_delta
    }

    /// Returns the scroll wheel delta for this frame
    #[must_use]
    pub fn scroll_delta(&self) -> Vec2 {
        self.scroll_delta
    }

    /// Returns the window dimensions
    #[must_use]
    pub fn screen_size(&self) -> Vec2 {
        self.screen_size
    }

    /// Returns whether the application window currently owns input focus.
    #[must_use]
    pub const fn is_focused(&self) -> bool {
        self.focused
    }

    /// Returns whether focus was lost at any point since the last frame update.
    ///
    /// Unlike [`is_focused`](Self::is_focused), this edge remains true when a
    /// loss and regain both occur between two rendered frames.
    #[must_use]
    pub const fn focus_lost_this_frame(&self) -> bool {
        self.focus_lost_this_frame
    }

    /// Returns a single-contact touch that ended this frame without ever
    /// becoming a multi-touch gesture. Consumers choose their own travel
    /// threshold using [`TouchTap::max_travel`].
    #[must_use]
    pub const fn touch_tap(&self) -> Option<TouchTap> {
        self.touch_tap
    }

    /// Returns whether touch translation synthesized mouse state this frame.
    ///
    /// Gesture-aware consumers can use this to avoid handling both the touch
    /// edge and its compatibility mouse edge as two independent actions.
    #[must_use]
    pub const fn touch_mouse_changed_this_frame(&self) -> bool {
        self.touch_mouse_changed_this_frame
    }
}

impl Default for Input {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_continuity_boundary_preserves_keyboard_focus_and_motion() {
        let mut input = Input::new();
        input.inject_key(Key::W, ButtonState::Pressed);
        input.inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
        input.inject_mouse_button(MouseButton::Right, ButtonState::Pressed);
        input.inject_mouse_position(10.0, 20.0);
        input.inject_mouse_position(16.0, 29.0);
        input.inject_relative_mouse_motion(3.0, -4.0);
        input.inject_scroll(1.0, 2.0);

        let mouse_delta = input.mouse_delta();
        let relative_delta = input.relative_mouse_delta();
        let scroll_delta = input.scroll_delta();
        input.release_all_mouse_buttons();

        assert!(input.is_focused());
        assert!(input.get_key(Key::W));
        assert!(input.get_key_down(Key::W));
        assert!(!input.get_key_up(Key::W));
        for button in [MouseButton::Left, MouseButton::Right] {
            assert!(!input.get_mouse_button(button));
            assert!(!input.get_mouse_button_down(button));
            assert!(input.get_mouse_button_up(button));
        }
        assert_eq!(input.mouse_delta(), mouse_delta);
        assert_eq!(input.relative_mouse_delta(), relative_delta);
        assert_eq!(input.scroll_delta(), scroll_delta);
    }

    #[test]
    fn repeated_mouse_continuity_boundary_and_late_release_are_idempotent() {
        let mut input = Input::new();
        input.inject_mouse_button(MouseButton::Middle, ButtonState::Pressed);
        input.release_all_mouse_buttons();
        input.release_all_mouse_buttons();
        input.inject_mouse_button(MouseButton::Middle, ButtonState::Released);

        assert!(!input.get_mouse_button(MouseButton::Middle));
        assert!(input.get_mouse_button_up(MouseButton::Middle));

        input.start_frame();
        input.release_all_mouse_buttons();
        input.inject_mouse_button(MouseButton::Middle, ButtonState::Released);
        assert!(!input.get_mouse_button_up(MouseButton::Middle));
    }

    #[test]
    fn unknown_touch_terminal_does_not_release_a_physical_mouse_button() {
        let mut input = Input::new();
        input.inject_mouse_button(MouseButton::Right, ButtonState::Pressed);

        input.inject_touch(99, TouchPhase::Ended, 12.0, 24.0);
        input.inject_touch(100, TouchPhase::Cancelled, 12.0, 24.0);

        assert!(input.get_mouse_button(MouseButton::Right));
        assert!(!input.get_mouse_button_up(MouseButton::Right));
        assert!(!input.touch_mouse_changed_this_frame());
        assert!(input.touch_tap().is_none());
    }
}
