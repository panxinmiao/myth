use super::*;
use crate::scene::node_policy::{set_locked, set_select_as_unit};
use myth_scene_io::SceneDocument;

fn document() -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut outer = NodeDocument::new("outer");
    outer.name = Some("Outer".into());
    outer.children.push("inner".into());
    let mut inner = NodeDocument::new("inner");
    inner.name = Some("Inner".into());
    inner.children.push("leaf".into());
    let mut leaf = NodeDocument::new("leaf");
    leaf.name = Some("Leaf".into());
    document.nodes = vec![outer, inner, leaf];
    document.roots.push("outer".into());
    set_select_as_unit(&mut document, "outer", true).unwrap();
    set_select_as_unit(&mut document, "inner", true).unwrap();
    document
}

fn input(document: &SceneDocument) -> UiInput<'_> {
    UiInput {
        document,
        selection: None,
        path: None,
        dirty: false,
        busy: false,
        playing: false,
        can_undo: false,
        can_redo: false,
        error: None,
        preview: None,
    }
}

fn raw(events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(360.0, 700.0),
        )),
        events,
        ..Default::default()
    }
}

fn pointer(pos: egui::Pos2, button: egui::PointerButton, pressed: bool) -> Vec<egui::Event> {
    vec![
        egui::Event::PointerMoved(pos),
        egui::Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: egui::Modifiers::NONE,
        },
    ]
}

fn text_position(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
    match shape {
        egui::Shape::Text(text) if text.galley.text() == label => {
            Some(text.pos + text.galley.size() * 0.5)
        }
        egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_position(shape, label)),
        _ => None,
    }
}

fn text(output: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
    output
        .shapes
        .iter()
        .find_map(|shape| text_position(&shape.shape, label))
}

struct RowHarness<'a> {
    context: egui::Context,
    document: &'a SceneDocument,
    node: &'a str,
    scope: Option<&'a str>,
    editable: bool,
}

impl<'a> RowHarness<'a> {
    fn new(document: &'a SceneDocument, node: &'a str) -> Self {
        Self {
            context: egui::Context::default(),
            document,
            node,
            scope: None,
            editable: true,
        }
    }

    fn frame(&self, events: Vec<egui::Event>) -> (egui::FullOutput, Vec<UiAction>, egui::Rect) {
        let mut actions = Vec::new();
        let mut rect = egui::Rect::NOTHING;
        let output = self.context.run_ui(raw(events), |root| {
            egui::CentralPanel::default().show_inside(root, |ui| {
                let input = input(self.document);
                let policy = PolicyIndex::new(self.document).unwrap();
                let view = HierarchyView {
                    input: &input,
                    policy: &policy,
                    scope: self.scope,
                    reveal_scope: false,
                    editable: self.editable,
                };
                let node = self
                    .document
                    .nodes
                    .iter()
                    .find(|node| node.id == self.node)
                    .unwrap();
                rect = node_row(ui, node, &view, &mut actions);
            });
        });
        (output, actions, rect)
    }

    fn click(&self, pos: egui::Pos2, button: egui::PointerButton) -> Vec<UiAction> {
        let mut actions = self.frame(vec![egui::Event::PointerMoved(pos)]).1;
        for pressed in [true, false] {
            actions.extend(self.frame(pointer(pos, button, pressed)).1);
        }
        actions
    }

    fn row(&self) -> egui::Rect {
        self.frame(Vec::new());
        self.frame(Vec::new()).2
    }
}

#[test]
fn quick_buttons_reserve_columns_and_never_select_frame_or_enter() {
    for (is_group, is_locked, group_button) in [
        (false, false, true),
        (true, false, true),
        (false, false, false),
        (false, true, false),
    ] {
        let mut document = document();
        set_select_as_unit(&mut document, "leaf", is_group).unwrap();
        set_locked(&mut document, "leaf", is_locked).unwrap();
        let harness = RowHarness::new(&document, "leaf");
        let row = harness.row();
        let pos = egui::pos2(
            row.right()
                - QUICK_BUTTON_WIDTH * 0.5
                - if group_button {
                    QUICK_BUTTON_WIDTH + QUICK_BUTTON_GAP
                } else {
                    0.0
                },
            row.center().y,
        );
        let before = harness.frame(Vec::new());
        let hovered = harness.frame(vec![egui::Event::PointerMoved(pos)]);
        assert_eq!(before.2, hovered.2, "hover must not move or grow the row");
        let mut actions = harness.click(pos, egui::PointerButton::Primary);
        actions.extend(harness.click(pos, egui::PointerButton::Primary));
        assert_eq!(
            actions.len(),
            2,
            "each click must emit exactly one policy command"
        );
        for action in actions {
            match action {
                UiAction::SetSelectAsUnit { node, enabled } if group_button => {
                    assert_eq!(node, "leaf");
                    assert_eq!(enabled, !is_group);
                }
                UiAction::SetNodeLocked { node, locked } if !group_button => {
                    assert_eq!(node, "leaf");
                    assert_eq!(locked, !is_locked);
                }
                unexpected => panic!("quick button emitted {unexpected:?}"),
            }
        }
    }
}

#[test]
fn active_status_is_always_visible_and_inactive_status_requires_hover() {
    let mut document = document();
    let harness = RowHarness::new(&document, "leaf");
    let row = harness.row();
    let output = harness.frame(Vec::new()).0;
    assert!(text(&output, "▣").is_none());
    assert!(text(&output, "🔓").is_none());
    let output = harness
        .frame(vec![egui::Event::PointerMoved(row.center())])
        .0;
    assert!(text(&output, "▣").is_some());
    assert!(text(&output, "🔓").is_some());
    set_select_as_unit(&mut document, "leaf", true).unwrap();
    set_locked(&mut document, "leaf", true).unwrap();
    let harness = RowHarness::new(&document, "leaf");
    harness.row();
    let output = harness.frame(Vec::new()).0;
    assert!(text(&output, "▣").is_some());
    assert!(text(&output, "🔒").is_some());
}

#[test]
fn inherited_locks_locate_ancestor_and_policy_writes_obey_editability() {
    for own_lock in [false, true] {
        let mut document = document();
        set_locked(&mut document, "outer", true).unwrap();
        set_locked(&mut document, "leaf", own_lock).unwrap();
        let mut harness = RowHarness::new(&document, "leaf");
        harness.editable = false;
        let row = harness.row();
        let pos = egui::pos2(row.right() - QUICK_BUTTON_WIDTH * 0.5, row.center().y);
        let actions = harness.click(pos, egui::PointerButton::Primary);
        assert!(matches!(actions.as_slice(), [UiAction::Select(Some(id))] if id == "outer"));
        let group_pos = pos - egui::vec2(QUICK_BUTTON_WIDTH + QUICK_BUTTON_GAP, 0.0);
        assert!(
            harness
                .click(group_pos, egui::PointerButton::Primary)
                .is_empty()
        );
    }
    let document = document();
    for group_button in [false, true] {
        let mut harness = RowHarness::new(&document, "leaf");
        harness.editable = false;
        let row = harness.row();
        let pos = egui::pos2(
            row.right()
                - QUICK_BUTTON_WIDTH * 0.5
                - if group_button {
                    QUICK_BUTTON_WIDTH + QUICK_BUTTON_GAP
                } else {
                    0.0
                },
            row.center().y,
        );
        assert!(harness.click(pos, egui::PointerButton::Primary).is_empty());
    }
}

#[test]
fn nested_scope_resolves_row_selection_and_context_menu_enters_explicitly() {
    let document = document();
    for (scope, target) in [
        (None, "outer"),
        (Some("outer"), "inner"),
        (Some("inner"), "leaf"),
    ] {
        let mut harness = RowHarness::new(&document, "leaf");
        harness.scope = scope;
        let row = harness.row();
        let actions = harness.click(
            row.left_center() + egui::vec2(20.0, 0.0),
            egui::PointerButton::Primary,
        );
        assert!(matches!(actions.as_slice(), [UiAction::Select(Some(id))] if id == target));
    }
    let harness = RowHarness::new(&document, "inner");
    let row = harness.row();
    assert!(
        harness
            .click(
                row.left_center() + egui::vec2(20.0, 0.0),
                egui::PointerButton::Secondary
            )
            .is_empty()
    );
    let output = harness.frame(Vec::new()).0;
    let pos = text(&output, "Enter group").expect("context menu enters a group explicitly");
    let actions = harness.click(pos, egui::PointerButton::Primary);
    assert!(matches!(actions.as_slice(), [UiAction::EnterGroup(id)] if id == "inner"));
}

#[test]
fn expand_does_not_enter_select_or_frame_and_entered_scope_shows_exit() {
    let document = document();
    let context = egui::Context::default();
    let mut state = UiState::default();
    let frame = |state: &mut UiState, events| {
        let mut actions = Vec::new();
        let output = context.run_ui(raw(events), |root| {
            egui::CentralPanel::default().show_inside(root, |ui| {
                hierarchy_panel(ui, state, &input(&document), &mut actions);
            });
        });
        (output, actions)
    };
    frame(&mut state, Vec::new());
    let output = frame(&mut state, Vec::new()).0;
    assert!(
        text(&output, "Inner").is_none(),
        "group roots start collapsed"
    );
    let y = text(&output, "Outer").unwrap().y;
    let pos = egui::pos2(16.0, y);
    for pressed in [true, false] {
        assert!(
            frame(
                &mut state,
                pointer(pos, egui::PointerButton::Primary, pressed)
            )
            .1
            .is_empty()
        );
    }
    assert!(state.group_scope.is_none());
    for _ in 0..30 {
        frame(&mut state, Vec::new());
    }
    assert!(text(&frame(&mut state, Vec::new()).0, "Inner").is_some());
    state.group_scope = Some("inner".into());
    frame(&mut state, Vec::new());
    let output = frame(&mut state, Vec::new()).0;
    let pos = text(&output, "Exit group").expect("scope provides explicit exit");
    let mut actions = Vec::new();
    for pressed in [true, false] {
        actions.extend(
            frame(
                &mut state,
                pointer(pos, egui::PointerButton::Primary, pressed),
            )
            .1,
        );
    }
    assert!(matches!(actions.as_slice(), [UiAction::ExitGroup]));
}

#[test]
fn focused_group_enter_and_escape_are_explicit_navigation() {
    let document = document();
    let mut harness = RowHarness::new(&document, "inner");
    harness.scope = Some("outer");
    let row = harness.row();
    harness.click(
        row.left_center() + egui::vec2(20.0, 0.0),
        egui::PointerButton::Primary,
    );
    let key = |key| {
        vec![egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]
    };
    let actions = harness.frame(key(egui::Key::Enter)).1;
    assert!(matches!(actions.as_slice(), [UiAction::EnterGroup(id)] if id == "inner"));
    harness.scope = Some("inner");
    harness.frame(Vec::new());
    let actions = harness.frame(key(egui::Key::Escape)).1;
    assert!(matches!(actions.as_slice(), [UiAction::ExitGroup]));
}

#[test]
fn reconcile_clears_removed_or_unmarked_group_scope() {
    let mut document = document();
    let mut state = UiState {
        group_scope: Some("inner".into()),
        ..Default::default()
    };
    state.reconcile(&document);
    assert_eq!(state.group_scope.as_deref(), Some("inner"));
    set_select_as_unit(&mut document, "inner", false).unwrap();
    state.reconcile(&document);
    assert!(state.group_scope.is_none());
    state.group_scope = Some("missing".into());
    state.reconcile(&document);
    assert!(state.group_scope.is_none());
}

#[test]
fn locked_inspector_is_readonly_but_own_unlock_and_ancestor_navigation_work() {
    for inherited in [false, true] {
        let mut document = document();
        set_locked(
            &mut document,
            if inherited { "outer" } else { "leaf" },
            true,
        )
        .unwrap();
        let context = egui::Context::default();
        let frame = |events| {
            let mut actions = Vec::new();
            let output = context.run_ui(raw(events), |root| {
                egui::CentralPanel::default().show_inside(root, |ui| {
                    let input = UiInput {
                        selection: Some("leaf"),
                        ..input(&document)
                    };
                    super::super::inspector::node_lock_notice(ui, &input, true, &mut actions);
                    super::super::inspector::inspector(ui, &input, &mut actions);
                });
            });
            (output, actions)
        };
        frame(Vec::new());
        let output = frame(Vec::new()).0;
        let pos = text(&output, "Visible").unwrap();
        for pressed in [true, false] {
            assert!(
                frame(pointer(pos, egui::PointerButton::Primary, pressed))
                    .1
                    .is_empty()
            );
        }
        let label = if inherited {
            "Select locking ancestor"
        } else {
            "Unlock"
        };
        let pos = text(&frame(Vec::new()).0, label).unwrap();
        let mut actions = Vec::new();
        for pressed in [true, false] {
            actions.extend(frame(pointer(pos, egui::PointerButton::Primary, pressed)).1);
        }
        if inherited {
            assert!(matches!(actions.as_slice(), [UiAction::Select(Some(id))] if id == "outer"));
        } else {
            assert!(
                matches!(actions.as_slice(), [UiAction::SetNodeLocked { node, locked: false }] if node == "leaf")
            );
        }
    }
}
