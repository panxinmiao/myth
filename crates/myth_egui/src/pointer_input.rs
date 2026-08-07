use egui::{Event, Modifiers, PointerButton, Pos2};
use winit::event::MouseButton;

// This is only a lower bound. The live egui `max_click_dist` is added below,
// so custom input options remain authoritative while ordinary UI coordinates
// stay comfortably away from the click boundary after floating-point rounding.
const MIN_CLICK_GUARD_DISTANCE: f32 = 32.0;

const POINTER_BUTTONS: [PointerButton; egui::NUM_POINTER_BUTTONS] = [
    PointerButton::Primary,
    PointerButton::Secondary,
    PointerButton::Middle,
    PointerButton::Extra1,
    PointerButton::Extra2,
];

/// Complements `egui-winit`'s pointer bookkeeping when a release arrives
/// after the cursor has left the window or the window loses presentation.
///
/// This stays deliberately tiny: pointer buttons fit in a byte, and the last
/// position is enough to finish an interaction without retaining per-event
/// history.
#[derive(Default)]
pub(super) struct PointerContinuity {
    last_position: Option<Pos2>,
    pointer_in_window: bool,
    pressed_buttons: u8,
}

impl PointerContinuity {
    pub(super) fn pointer_moved(&mut self, position: Pos2) {
        self.last_position = Some(position);
        self.pointer_in_window = true;
    }

    pub(super) fn pointer_gone(&mut self) {
        self.pointer_in_window = false;
    }

    /// Reconciles one winit mouse event with what `egui-winit` actually
    /// forwarded. A missing release is recovered at the last valid position.
    pub(super) fn finish_button_event(
        &mut self,
        button: PointerButton,
        pressed: bool,
        forwarded_at: Option<Pos2>,
        modifiers: Modifiers,
        max_click_dist: f32,
        events: &mut Vec<Event>,
    ) -> bool {
        let mask = button_mask(button);

        if let Some(position) = forwarded_at {
            self.last_position = Some(position);
            self.pointer_in_window = true;
            if pressed {
                self.pressed_buttons |= mask;
            } else {
                self.pressed_buttons &= !mask;
            }
            return false;
        }

        if pressed || self.pressed_buttons & mask == 0 {
            return false;
        }

        self.pressed_buttons &= !mask;
        let Some(position) = self.last_position else {
            debug_assert!(false, "a tracked pointer press must have a position");
            return false;
        };

        push_non_click_release(events, position, button, modifiers, max_click_dist);
        // The recovered release temporarily restores egui's pointer position,
        // so immediately restore the outside-window hover state.
        events.push(Event::PointerGone);
        self.pointer_in_window = false;
        true
    }

    /// Releases all interactions owned by egui and removes hover. Returns
    /// `true` only when new input events were queued, making repeated calls
    /// idempotent.
    pub(super) fn cancel(
        &mut self,
        modifiers: Modifiers,
        max_click_dist: f32,
        events: &mut Vec<Event>,
    ) -> bool {
        let pressed_buttons = self.pressed_buttons;
        let was_in_window = self.pointer_in_window;
        self.pressed_buttons = 0;
        self.pointer_in_window = false;

        if let Some(position) = self.last_position {
            if pressed_buttons != 0 {
                events.push(Event::PointerMoved(click_guard_position(
                    position,
                    max_click_dist,
                )));
            }
            for button in POINTER_BUTTONS {
                let mask = button_mask(button);
                if pressed_buttons & mask == 0 {
                    continue;
                }
                push_release(events, position, button, modifiers);
            }
        } else {
            debug_assert_eq!(
                pressed_buttons, 0,
                "tracked pointer presses need a position"
            );
        }

        if pressed_buttons != 0 || was_in_window {
            events.push(Event::PointerGone);
            true
        } else {
            false
        }
    }
}

pub(super) fn translate_mouse_button(button: MouseButton) -> Option<PointerButton> {
    match button {
        MouseButton::Left => Some(PointerButton::Primary),
        MouseButton::Right => Some(PointerButton::Secondary),
        MouseButton::Middle => Some(PointerButton::Middle),
        MouseButton::Back => Some(PointerButton::Extra1),
        MouseButton::Forward => Some(PointerButton::Extra2),
        MouseButton::Other(_) => None,
    }
}

pub(super) fn pointer_moved_position(events: &[Event]) -> Option<Pos2> {
    events.iter().rev().find_map(|event| match event {
        Event::PointerMoved(position) => Some(*position),
        _ => None,
    })
}

pub(super) fn forwarded_button_position(
    events: &[Event],
    button: PointerButton,
    pressed: bool,
) -> Option<Pos2> {
    events.iter().rev().find_map(|event| match event {
        Event::PointerButton {
            pos,
            button: event_button,
            pressed: event_pressed,
            ..
        } if *event_button == button && *event_pressed == pressed => Some(*pos),
        _ => None,
    })
}

const fn button_mask(button: PointerButton) -> u8 {
    1 << button as u8
}

fn push_non_click_release(
    events: &mut Vec<Event>,
    position: Pos2,
    button: PointerButton,
    modifiers: Modifiers,
    max_click_dist: f32,
) {
    events.push(Event::PointerMoved(click_guard_position(
        position,
        max_click_dist,
    )));
    push_release(events, position, button, modifiers);
}

fn push_release(
    events: &mut Vec<Event>,
    position: Pos2,
    button: PointerButton,
    modifiers: Modifiers,
) {
    events.push(Event::PointerButton {
        pos: position,
        button,
        pressed: false,
        modifiers,
    });
}

fn click_guard_position(position: Pos2, max_click_dist: f32) -> Pos2 {
    // `InputOptions::max_click_dist` is public in egui 0.34.2, so use the
    // configured value instead of assuming egui's default six points. A
    // non-finite threshold cannot be exceeded by any valid pointer coordinate;
    // retain a finite fallback so malformed options never inject NaN/Inf.
    let configured_distance = if max_click_dist.is_finite() {
        max_click_dist.max(0.0).next_up().min(f32::MAX)
    } else {
        0.0
    };
    let guard_distance = configured_distance.max(MIN_CLICK_GUARD_DISTANCE);

    // Move toward zero first: subtracting magnitudes cannot overflow. At very
    // large coordinates a small subtraction can round back to the original
    // value, so verify the actual f32 distance and fall back to a finite point
    // on the opposite side of zero. The fallback may make distance() return
    // infinity, but the coordinate injected into egui remains finite.
    let toward_zero_x = if position.x.is_sign_negative() {
        position.x + guard_distance
    } else {
        position.x - guard_distance
    };
    let toward_zero = Pos2::new(toward_zero_x, position.y);
    if position.distance(toward_zero) > max_click_dist {
        toward_zero
    } else {
        let opposite_x = if position.x.is_sign_negative() {
            guard_distance
        } else {
            -guard_distance
        };
        Pos2::new(opposite_x, position.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_MAX_CLICK_DIST: f32 = 6.0;

    struct ButtonPass {
        rect: egui::Rect,
        primary_clicked: bool,
        secondary_clicked: bool,
        pointer: PointerPass,
    }

    struct PointerPass {
        primary_down: bool,
        any_down: bool,
        any_released: bool,
        latest_pos: Option<Pos2>,
        interact_pos: Option<Pos2>,
    }

    struct SelectionPass {
        rect: egui::Rect,
        primary_down: bool,
        any_released: bool,
        cursor_icon: egui::CursorIcon,
        copied_text: Option<String>,
    }

    fn run_button_pass(context: &egui::Context, events: Vec<Event>) -> ButtonPass {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(320.0, 240.0),
            )),
            focused: true,
            events,
            ..Default::default()
        };
        let mut observation = None;
        let _ = context.run_ui(input, |root_ui| {
            let response = egui::CentralPanel::default()
                .show_inside(root_ui, |ui| {
                    ui.add_sized([120.0, 40.0], egui::Button::new("Test button"))
                })
                .inner;
            let pointer = context.input(|input| input.pointer.clone());
            observation = Some(ButtonPass {
                rect: response.rect,
                primary_clicked: response.clicked_by(PointerButton::Primary),
                secondary_clicked: response.clicked_by(PointerButton::Secondary),
                pointer: PointerPass {
                    primary_down: pointer.primary_down(),
                    any_down: pointer.any_down(),
                    any_released: pointer.any_released(),
                    latest_pos: pointer.latest_pos(),
                    interact_pos: pointer.interact_pos(),
                },
            });
        });
        observation.expect("egui ran the button pass")
    }

    fn run_selectable_label_pass(context: &egui::Context, events: Vec<Event>) -> SelectionPass {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(420.0, 260.0),
            )),
            focused: true,
            events,
            ..Default::default()
        };
        let mut observation = None;
        let output = context.run_ui(input, |root_ui| {
            let response = egui::CentralPanel::default()
                .show_inside(root_ui, |ui| {
                    ui.add(
                        egui::Label::new("Selectable diagnostics text with several words")
                            .selectable(true),
                    )
                })
                .inner;
            observation = Some((
                response.rect,
                context.input(|input| input.pointer.primary_down()),
                context.input(|input| input.pointer.any_released()),
            ));
        });
        let (rect, primary_down, any_released) = observation.expect("egui ran the label pass");
        SelectionPass {
            rect,
            primary_down,
            any_released,
            cursor_icon: output.platform_output.cursor_icon,
            copied_text: output
                .platform_output
                .commands
                .into_iter()
                .find_map(|command| match command {
                    egui::OutputCommand::CopyText(text) => Some(text),
                    _ => None,
                }),
        }
    }

    fn run_text_edit_pass(context: &egui::Context, events: Vec<Event>) -> SelectionPass {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(420.0, 260.0),
            )),
            focused: true,
            events,
            ..Default::default()
        };
        let mut observation = None;
        let output = context.run_ui(input, |root_ui| {
            let response = egui::CentralPanel::default()
                .show_inside(root_ui, |ui| {
                    let mut text = "Editable diagnostics text with several words".to_owned();
                    ui.add_sized([300.0, 32.0], egui::TextEdit::singleline(&mut text))
                })
                .inner;
            observation = Some((
                response.rect,
                context.input(|input| input.pointer.primary_down()),
                context.input(|input| input.pointer.any_released()),
            ));
        });
        let (rect, primary_down, any_released) = observation.expect("egui ran the text-edit pass");
        SelectionPass {
            rect,
            primary_down,
            any_released,
            cursor_icon: output.platform_output.cursor_icon,
            copied_text: output
                .platform_output
                .commands
                .into_iter()
                .find_map(|command| match command {
                    egui::OutputCommand::CopyText(text) => Some(text),
                    _ => None,
                }),
        }
    }

    fn pointer_release(events: &[Event], button: PointerButton, position: Pos2) -> bool {
        events.iter().any(|event| {
            matches!(
                event,
                Event::PointerButton {
                    pos,
                    button: event_button,
                    pressed: false,
                    ..
                } if *pos == position && *event_button == button
            )
        })
    }

    fn assert_selection_drag_recovers_on_cursor_left(
        run_pass: fn(&egui::Context, Vec<Event>) -> SelectionPass,
    ) -> (egui::Context, SelectionPass) {
        let context = egui::Context::default();
        let initial = run_pass(&context, Vec::new());
        let press_position = initial.rect.left_center() + egui::vec2(6.0, 0.0);
        let drag_position = initial.rect.right_center() - egui::vec2(6.0, 0.0);
        let mut continuity = PointerContinuity::default();
        let mut recovery = Vec::new();

        continuity.pointer_moved(press_position);
        continuity.finish_button_event(
            PointerButton::Primary,
            true,
            Some(press_position),
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
            &mut recovery,
        );
        let pressed = run_pass(
            &context,
            vec![
                Event::PointerMoved(press_position),
                Event::PointerButton {
                    pos: press_position,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        assert!(pressed.primary_down);

        continuity.pointer_moved(drag_position);
        let dragging = run_pass(&context, vec![Event::PointerMoved(drag_position)]);
        assert!(dragging.primary_down);

        // This is the exact event order produced by UiPass: egui-winit's
        // PointerGone first, followed by Myth's guarded release and final
        // PointerGone. No physical release follows.
        recovery.push(Event::PointerGone);
        assert!(continuity.cancel(Modifiers::NONE, TEST_MAX_CLICK_DIST, &mut recovery,));
        let released = run_pass(&context, recovery);
        assert!(!released.primary_down);
        assert!(released.any_released);

        (context, released)
    }

    #[test]
    fn normal_window_release_is_not_duplicated() {
        let position = Pos2::new(12.0, 34.0);
        let mut continuity = PointerContinuity::default();
        let mut recovered = Vec::new();

        continuity.pointer_moved(position);
        continuity.finish_button_event(
            PointerButton::Primary,
            true,
            Some(position),
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
            &mut recovered,
        );
        continuity.finish_button_event(
            PointerButton::Primary,
            false,
            Some(position),
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
            &mut recovered,
        );

        assert!(recovered.is_empty());
    }

    #[test]
    fn normal_window_release_ends_a_real_label_selection_once() {
        let context = egui::Context::default();
        let initial = run_selectable_label_pass(&context, Vec::new());
        let press_position = initial.rect.left_center() + egui::vec2(6.0, 0.0);
        let drag_position = initial.rect.right_center() - egui::vec2(6.0, 0.0);
        let mut continuity = PointerContinuity::default();
        let mut recovered = Vec::new();

        continuity.pointer_moved(press_position);
        assert!(!continuity.finish_button_event(
            PointerButton::Primary,
            true,
            Some(press_position),
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
            &mut recovered,
        ));
        let pressed = run_selectable_label_pass(
            &context,
            vec![
                Event::PointerMoved(press_position),
                Event::PointerButton {
                    pos: press_position,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        assert!(pressed.primary_down);

        continuity.pointer_moved(drag_position);
        let dragging =
            run_selectable_label_pass(&context, vec![Event::PointerMoved(drag_position)]);
        assert!(dragging.primary_down);

        // egui-winit already forwarded the in-window release, so Myth must
        // not synthesize another one.
        assert!(!continuity.finish_button_event(
            PointerButton::Primary,
            false,
            Some(drag_position),
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
            &mut recovered,
        ));
        assert!(recovered.is_empty());
        let released = run_selectable_label_pass(
            &context,
            vec![Event::PointerButton {
                pos: drag_position,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        );
        assert!(!released.primary_down);
        assert!(released.any_released);

        let settled = run_selectable_label_pass(&context, Vec::new());
        assert!(!settled.primary_down);
        assert!(!settled.any_released);
    }

    #[test]
    fn cursor_left_cancellation_recovers_a_missing_release() {
        let position = Pos2::new(21.0, 55.0);
        let mut continuity = PointerContinuity::default();
        let mut recovered = Vec::new();

        continuity.pointer_moved(position);
        continuity.finish_button_event(
            PointerButton::Primary,
            true,
            Some(position),
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
            &mut recovered,
        );
        // `egui-winit` queues this before Myth observes CursorLeft.
        recovered.push(Event::PointerGone);
        assert!(continuity.cancel(Modifiers::SHIFT, TEST_MAX_CLICK_DIST, &mut recovered,));
        assert!(pointer_release(
            &recovered,
            PointerButton::Primary,
            position
        ));
        assert!(matches!(recovered.last(), Some(Event::PointerGone)));
        assert_eq!(continuity.pressed_buttons, 0);
    }

    #[test]
    fn cursor_left_ends_selectable_label_drag_without_a_physical_release() {
        let (context, released) =
            assert_selection_drag_recovers_on_cursor_left(run_selectable_label_pass);
        let selected_before_move = run_selectable_label_pass(&context, vec![Event::Copy])
            .copied_text
            .expect("the label drag created a selection");

        let move_after_release = released.rect.left_center() + egui::vec2(12.0, 0.0);
        let moved =
            run_selectable_label_pass(&context, vec![Event::PointerMoved(move_after_release)]);
        assert!(!moved.primary_down);
        let idle = run_selectable_label_pass(&context, Vec::new());
        assert!(!idle.primary_down);
        let selected_after_move = run_selectable_label_pass(&context, vec![Event::Copy])
            .copied_text
            .expect("the settled label selection remains copyable");
        assert_eq!(selected_after_move, selected_before_move);

        // LabelSelectionState keeps an independent `is_dragging` flag. It is
        // cleared by any_released; otherwise it forces the text cursor even
        // over blank panel space on every subsequent frame.
        let settled =
            run_selectable_label_pass(&context, vec![Event::PointerMoved(Pos2::new(400.0, 240.0))]);
        assert!(!settled.primary_down);
        assert_ne!(settled.cursor_icon, egui::CursorIcon::Text);
    }

    #[test]
    fn cursor_left_ends_text_edit_selection_without_a_physical_release() {
        let (context, released) = assert_selection_drag_recovers_on_cursor_left(run_text_edit_pass);
        let selected_before_move = run_text_edit_pass(&context, vec![Event::Copy])
            .copied_text
            .expect("the TextEdit drag created a selection");

        let move_after_release = released.rect.left_center() + egui::vec2(12.0, 0.0);
        let moved = run_text_edit_pass(&context, vec![Event::PointerMoved(move_after_release)]);
        assert!(!moved.primary_down);
        let idle = run_text_edit_pass(&context, Vec::new());
        assert!(!idle.primary_down);
        let selected_after_move = run_text_edit_pass(&context, vec![Event::Copy])
            .copied_text
            .expect("the settled TextEdit selection remains copyable");
        assert_eq!(selected_after_move, selected_before_move);

        let settled =
            run_text_edit_pass(&context, vec![Event::PointerMoved(Pos2::new(400.0, 240.0))]);
        assert!(!settled.primary_down);
    }

    fn assert_late_physical_release_keeps_selection_settled(
        run_pass: fn(&egui::Context, Vec<Event>) -> SelectionPass,
    ) {
        let (context, released) = assert_selection_drag_recovers_on_cursor_left(run_pass);
        let selected_after_cancel = run_pass(&context, vec![Event::Copy])
            .copied_text
            .expect("the cancelled drag selection remains copyable");

        let duplicate = run_pass(
            &context,
            vec![Event::PointerButton {
                pos: released.rect.center(),
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        );
        assert!(!duplicate.primary_down);
        assert!(duplicate.any_released);

        let selected_after_duplicate = run_pass(&context, vec![Event::Copy])
            .copied_text
            .expect("the duplicate release preserves the settled selection");
        assert_eq!(selected_after_duplicate, selected_after_cancel);
        let settled = run_pass(&context, vec![Event::PointerMoved(Pos2::new(400.0, 240.0))]);
        assert!(!settled.primary_down);
        assert_ne!(settled.cursor_icon, egui::CursorIcon::Text);
    }

    #[test]
    fn late_physical_release_keeps_label_selection_settled() {
        assert_late_physical_release_keeps_selection_settled(run_selectable_label_pass);
    }

    #[test]
    fn late_physical_release_keeps_text_edit_selection_settled() {
        assert_late_physical_release_keeps_selection_settled(run_text_edit_pass);
    }

    fn assert_primary_touch_cancel_ends_selection(
        run_pass: fn(&egui::Context, Vec<Event>) -> SelectionPass,
    ) {
        let context = egui::Context::default();
        let initial = run_pass(&context, Vec::new());
        let press_position = initial.rect.left_center() + egui::vec2(6.0, 0.0);
        let drag_position = initial.rect.right_center() - egui::vec2(6.0, 0.0);
        let device_id = egui::TouchDeviceId(7);
        let touch_id = egui::TouchId(11);
        let mut continuity = PointerContinuity::default();
        let mut recovery = Vec::new();

        // egui-winit turns its chosen primary touch into PointerMoved plus a
        // primary PointerButton press in addition to the raw Touch event.
        continuity.pointer_moved(press_position);
        continuity.finish_button_event(
            PointerButton::Primary,
            true,
            Some(press_position),
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
            &mut recovery,
        );
        let pressed = run_pass(
            &context,
            vec![
                Event::Touch {
                    device_id,
                    id: touch_id,
                    phase: egui::TouchPhase::Start,
                    pos: press_position,
                    force: None,
                },
                Event::PointerMoved(press_position),
                Event::PointerButton {
                    pos: press_position,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        assert!(pressed.primary_down);

        continuity.pointer_moved(drag_position);
        let dragging = run_pass(
            &context,
            vec![
                Event::Touch {
                    device_id,
                    id: touch_id,
                    phase: egui::TouchPhase::Move,
                    pos: drag_position,
                    force: None,
                },
                Event::PointerMoved(drag_position),
            ],
        );
        assert!(dragging.primary_down);

        // For TouchPhase::Cancelled, egui-winit emits Touch(Cancel) and
        // PointerGone but omits the emulated PointerButton release. UiPass
        // observes PointerGone and appends this guarded cancellation.
        recovery.push(Event::Touch {
            device_id,
            id: touch_id,
            phase: egui::TouchPhase::Cancel,
            pos: drag_position,
            force: None,
        });
        recovery.push(Event::PointerGone);
        assert!(continuity.cancel(Modifiers::NONE, TEST_MAX_CLICK_DIST, &mut recovery));
        let cancelled = run_pass(&context, recovery);
        assert!(!cancelled.primary_down);
        assert!(cancelled.any_released);

        let settled = run_pass(&context, vec![Event::PointerMoved(Pos2::new(400.0, 240.0))]);
        assert!(!settled.primary_down);
        assert_ne!(settled.cursor_icon, egui::CursorIcon::Text);
    }

    #[test]
    fn primary_touch_cancel_ends_label_selection() {
        assert_primary_touch_cancel_ends_selection(run_selectable_label_pass);
    }

    #[test]
    fn primary_touch_cancel_ends_text_edit_selection() {
        assert_primary_touch_cancel_ends_selection(run_text_edit_pass);
    }

    #[test]
    fn cancellation_releases_every_button_once() {
        let position = Pos2::new(8.0, 13.0);
        let mut continuity = PointerContinuity::default();
        let mut recovered = Vec::new();

        continuity.pointer_moved(position);
        for button in [PointerButton::Primary, PointerButton::Secondary] {
            continuity.finish_button_event(
                button,
                true,
                Some(position),
                Modifiers::NONE,
                TEST_MAX_CLICK_DIST,
                &mut recovered,
            );
        }

        assert!(continuity.cancel(Modifiers::CTRL, TEST_MAX_CLICK_DIST, &mut recovered));
        let event_count = recovered.len();
        assert!(pointer_release(
            &recovered,
            PointerButton::Primary,
            position
        ));
        assert!(pointer_release(
            &recovered,
            PointerButton::Secondary,
            position
        ));
        assert_eq!(
            recovered
                .iter()
                .filter(|event| matches!(event, Event::PointerMoved(_)))
                .count(),
            1,
            "a multi-button cancellation needs only one click guard"
        );
        assert!(matches!(recovered.last(), Some(Event::PointerGone)));

        assert!(!continuity.cancel(Modifiers::CTRL, TEST_MAX_CLICK_DIST, &mut recovered));
        assert_eq!(recovered.len(), event_count);

        // A new physical press can arrive without a late release on platforms
        // that discard input while unfocused. It owns the button afresh.
        continuity.finish_button_event(
            PointerButton::Secondary,
            true,
            Some(position),
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
            &mut recovered,
        );
        assert_ne!(
            continuity.pressed_buttons & button_mask(PointerButton::Secondary),
            0
        );
    }

    #[test]
    fn cancellation_without_buttons_removes_hover_once() {
        let mut continuity = PointerContinuity::default();
        let mut recovered = Vec::new();

        continuity.pointer_moved(Pos2::new(3.0, 5.0));
        assert!(continuity.cancel(Modifiers::NONE, TEST_MAX_CLICK_DIST, &mut recovered));
        assert_eq!(recovered.len(), 1);
        assert!(matches!(recovered[0], Event::PointerGone));

        assert!(!continuity.cancel(Modifiers::NONE, TEST_MAX_CLICK_DIST, &mut recovered));
        assert_eq!(recovered.len(), 1);
    }

    #[test]
    fn recovered_release_ends_egui_drag_after_pointer_gone() {
        let position = Pos2::new(89.0, 144.0);
        let context = egui::Context::default();
        let run_pass = |events| {
            context.begin_pass(egui::RawInput {
                events,
                ..Default::default()
            });
            let _ = context.end_pass();
        };

        run_pass(vec![
            Event::PointerMoved(position),
            Event::PointerButton {
                pos: position,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]);
        assert!(context.input(|input| input.pointer.primary_down()));

        run_pass(vec![Event::PointerGone]);
        assert!(context.input(|input| input.pointer.primary_down()));

        let mut recovered = Vec::new();
        push_non_click_release(
            &mut recovered,
            position,
            PointerButton::Primary,
            Modifiers::NONE,
            TEST_MAX_CLICK_DIST,
        );
        recovered.push(Event::PointerGone);
        run_pass(recovered);
        context.input(|input| {
            assert!(!input.pointer.primary_down());
            assert!(input.pointer.any_released());
            assert!(input.pointer.latest_pos().is_none());
            assert_eq!(input.pointer.interact_pos(), Some(position));
        });
    }

    #[test]
    fn click_guard_stays_finite_and_exceeds_custom_threshold() {
        let ordinary = Pos2::new(100.0, 50.0);
        let ordinary_guard = click_guard_position(ordinary, 48.0);
        assert!(ordinary_guard.is_finite());
        assert!(ordinary.distance(ordinary_guard) > 48.0);

        let huge = Pos2::new(f32::MAX, 0.0);
        let huge_guard = click_guard_position(huge, 1024.0);
        assert!(huge_guard.is_finite());
        assert!(huge.distance(huge_guard) > 1024.0);
    }

    #[test]
    fn cursor_left_cancellation_and_late_physical_release_do_not_click() {
        let context = egui::Context::default();
        let position = run_button_pass(&context, Vec::new()).rect.center();
        let max_click_dist = context.options(|options| options.input_options.max_click_dist);
        let mut continuity = PointerContinuity::default();
        let mut recovered = Vec::new();

        continuity.pointer_moved(position);
        continuity.finish_button_event(
            PointerButton::Primary,
            true,
            Some(position),
            Modifiers::NONE,
            max_click_dist,
            &mut recovered,
        );
        let pressed = run_button_pass(
            &context,
            vec![
                Event::PointerMoved(position),
                Event::PointerButton {
                    pos: position,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        assert!(pressed.pointer.primary_down);
        assert!(!pressed.primary_clicked);

        recovered.push(Event::PointerGone);
        assert!(continuity.cancel(Modifiers::NONE, max_click_dist, &mut recovered,));
        let released = run_button_pass(&context, recovered);
        assert!(!released.primary_clicked);
        assert!(!released.pointer.primary_down);
        assert!(released.pointer.any_released);
        assert_eq!(released.pointer.interact_pos, Some(position));
        assert!(released.pointer.latest_pos.is_none());

        // A real terminal edge is never filtered. If it arrives after the
        // guarded synthetic release, egui treats it as another non-clicking,
        // idempotent release rather than resurrecting the interaction.
        let duplicate = run_button_pass(
            &context,
            vec![Event::PointerButton {
                pos: position,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        );
        assert!(!duplicate.primary_clicked);
        assert!(!duplicate.pointer.primary_down);
        assert!(duplicate.pointer.any_released);

        let settled = run_button_pass(&context, Vec::new());
        assert!(!settled.primary_clicked);
        assert!(!settled.pointer.primary_down);
        assert!(!settled.pointer.any_released);
    }

    #[test]
    fn lifecycle_cancel_does_not_click_real_button_with_multiple_buttons() {
        let context = egui::Context::default();
        let position = run_button_pass(&context, Vec::new()).rect.center();
        let max_click_dist = context.options(|options| options.input_options.max_click_dist);
        let mut continuity = PointerContinuity::default();
        let mut recovered = Vec::new();
        let buttons = [PointerButton::Primary, PointerButton::Secondary];

        continuity.pointer_moved(position);
        for button in buttons {
            continuity.finish_button_event(
                button,
                true,
                Some(position),
                Modifiers::NONE,
                max_click_dist,
                &mut recovered,
            );
        }
        let pressed = run_button_pass(
            &context,
            vec![
                Event::PointerMoved(position),
                Event::PointerButton {
                    pos: position,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
                Event::PointerButton {
                    pos: position,
                    button: PointerButton::Secondary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        assert!(pressed.pointer.any_down);

        assert!(continuity.cancel(Modifiers::NONE, max_click_dist, &mut recovered));
        let released = run_button_pass(&context, recovered);
        assert!(!released.primary_clicked);
        assert!(!released.secondary_clicked);
        assert!(!released.pointer.any_down);
        assert!(released.pointer.any_released);
        assert_eq!(released.pointer.interact_pos, Some(position));
        assert!(released.pointer.latest_pos.is_none());
    }
}
