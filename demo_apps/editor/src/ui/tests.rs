//! Integration of panel composition and document-only commands.

// Verify exact preservation of authored values rather than arithmetic.
#![allow(clippy::float_cmp)]

use super::*;
use myth_scene_io::{BackgroundDocument, NodeDocument};
use std::collections::BTreeMap;

#[test]
fn environment_tab_edits_scene_and_routes_import_without_changing_node_selection() {
    use crate::ui::render_settings::EnvironmentImportTarget;
    fn text_position(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == label => {
                Some(text.pos + text.galley.size() * 0.5)
            }
            egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_position(shape, label)),
            _ => None,
        }
    }
    let session = crate::scene::session::EditorSession::new(".".into()).unwrap();
    let source = &session.document;
    for (label, target) in [
        ("Clear ambient", None),
        ("Import environment...", Some(EnvironmentImportTarget::Ibl)),
        ("Import for both...", Some(EnvironmentImportTarget::Both)),
        ("Environment", None),
        ("Render", None),
    ] {
        let context = egui::Context::default();
        let close_preview = matches!(label, "Environment" | "Render");
        let mut state = UiState {
            inspector: if close_preview {
                InspectorTab::Object
            } else {
                InspectorTab::Environment
            },
            material_preview: close_preview.then(|| "preview-material".into()),
            ..Default::default()
        };
        let mut actions = Vec::new();
        let mut frame = |events| {
            context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1600.0, 1100.0),
                    )),
                    events,
                    ..Default::default()
                },
                |root| {
                    actions.extend(
                        draw(
                            root,
                            &mut state,
                            UiInput {
                                document: source,
                                selection: session.selected.as_deref(),
                                path: None,
                                dirty: false,
                                busy: false,
                                playing: false,
                                can_undo: false,
                                can_redo: false,
                                error: None,
                                preview: None,
                            },
                        )
                        .actions,
                    );
                },
            )
        };
        frame(Vec::new());
        let output = frame(Vec::new());
        let pos = output
            .shapes
            .iter()
            .find_map(|shape| text_position(&shape.shape, label))
            .expect(label);
        for pressed in [true, false] {
            frame(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
        }
        assert_eq!(
            actions.len(),
            1,
            "one scene operation, no selection changes: {label}"
        );
        match (&actions[0], target) {
            (UiAction::CloseMaterialPreview, None) if close_preview => (),
            (UiAction::ImportEnvironment(actual), Some(expected)) => assert_eq!(*actual, expected),
            (UiAction::ReplaceDocument { document, .. }, None) => {
                let mut expected = source.clone();
                expected.settings.environment.ambient = [0.0; 3];
                assert_eq!(**document, expected);
            }
            _ => panic!("unexpected command from {label}"),
        }
    }
}

#[test]
fn viewing_background_with_independent_uniforms_does_not_edit_it() {
    let mut document = SceneDocument::new();
    document.settings.background = BackgroundDocument::Gradient {
        top: [1.0; 4],
        bottom: [0.5; 4],
    };
    document.settings.background_uniforms.color_top = [0.2; 4];
    document.settings.background_uniforms.color_bottom = [0.3; 4];
    let context = egui::Context::default();
    let mut state = UiState::default();
    for _ in 0..3 {
        let _ = context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1440.0, 900.0),
                )),
                ..Default::default()
            },
            |root| {
                let output = draw(
                    root,
                    &mut state,
                    UiInput {
                        document: &document,
                        selection: None,
                        path: None,
                        dirty: false,
                        busy: false,
                        playing: false,
                        can_undo: false,
                        can_redo: false,
                        error: None,
                        preview: None,
                    },
                );
                assert!(
                    output.actions.is_empty(),
                    "viewing properties must not normalize authored values"
                );
            },
        );
    }
}

#[test]
fn busy_old_document_does_not_reset_candidate_panel_selection_or_drafts() {
    use myth_scene_io::{
        AnimationPlayerDocument, BehaviorDocument, DayNightCycleParams, DayNightCycleState,
        behavior_json_value,
    };

    fn frame(context: &egui::Context, state: &mut UiState, document: &SceneDocument, busy: bool) {
        let _ = context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1440.0, 900.0),
                )),
                ..Default::default()
            },
            |root| {
                let output = draw(
                    root,
                    state,
                    UiInput {
                        document,
                        selection: Some("player_b"),
                        path: None,
                        dirty: true,
                        busy,
                        playing: false,
                        can_undo: false,
                        can_redo: false,
                        error: None,
                        preview: None,
                    },
                );
                assert!(output.actions.is_empty());
            },
        );
    }

    let panel_state = |state: &UiState| {
        (
            state.animation.test_selection_and_draft(),
            state.material.has_pending_changes(),
            state.logic.test_selection_and_draft(),
        )
    };

    let mut original = SceneDocument::new();
    for id in ["player_a", "player_b"] {
        original.nodes.push(NodeDocument::new(id));
        original.roots.push(id.into());
    }
    original
        .animation
        .players
        .insert("player_a".into(), AnimationPlayerDocument::default());
    let mut candidate = original.clone();
    candidate
        .animation
        .players
        .insert("player_b".into(), AnimationPlayerDocument::default());
    candidate.behaviors.push(BehaviorDocument {
        id: "ui-test-day-night".into(),
        owner: myth_scene_io::BehaviorOwner::Scene,
        enabled: true,
        phase: myth_scene_io::BehaviorPhase::BeforeAnimation,
        type_id: "myth.day-night-cycle".into(),
        version: 1,
        params: behavior_json_value(&DayNightCycleParams::default()).unwrap(),
        state: Some(behavior_json_value(&DayNightCycleState::default()).unwrap()),
        node_refs: BTreeMap::new(),
        asset_refs: BTreeMap::new(),
    });
    original.validate().unwrap();
    candidate.validate().unwrap();

    let context = egui::Context::default();
    let mut state = UiState {
        dock: DockTab::Animation,
        inspector: InspectorTab::Logic,
        ..Default::default()
    };
    // A structural command has already selected the candidate's new player
    // and behavior, but its runtime has not replaced the open document yet.
    frame(&context, &mut state, &candidate, false);
    let selected_candidate = panel_state(&state);
    assert_eq!(selected_candidate.0.0.as_deref(), Some("player_b"));
    assert_eq!(selected_candidate.2.0.as_deref(), Some("ui-test-day-night"));
    assert!(selected_candidate.2.1.is_some());
    assert!(selected_candidate.2.2.is_some());

    for _ in 0..3 {
        frame(&context, &mut state, &original, true);
        assert_eq!(panel_state(&state), selected_candidate);
    }

    state.reconcile(&candidate);
    frame(&context, &mut state, &candidate, false);
    assert_eq!(panel_state(&state), selected_candidate);
    assert!(state.pending_panels().is_empty());
}

#[test]
fn ready_candidate_allows_behavior_selection_across_busy_frames_without_writes() {
    use crate::agent::panel::{AgentUiState, ProposalUi};
    use myth_scene_io::{BehaviorDocument, BehaviorOwner, BehaviorPhase};

    fn text_position(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == label => {
                Some(text.pos + text.galley.size() * 0.5)
            }
            egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_position(shape, label)),
            _ => None,
        }
    }

    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("subject"));
    document.roots.push("subject".into());
    for id in ["first-rotator", "second-rotator"] {
        document.behaviors.push(BehaviorDocument {
            id: id.into(),
            owner: BehaviorOwner::Node("subject".into()),
            enabled: true,
            phase: BehaviorPhase::BeforeAnimation,
            type_id: "myth.rotator".into(),
            version: 1,
            params: serde_json::json!({"axis": [0.0, 1.0, 0.0], "degrees_per_second": 30.0}),
            state: None,
            node_refs: BTreeMap::new(),
            asset_refs: BTreeMap::new(),
        });
    }
    document.validate().unwrap();
    let original = document.clone();
    let mut state = UiState {
        inspector: InspectorTab::Logic,
        agent: AgentUiState {
            proposal: Some(ProposalUi {
                label: "Review two behaviors".into(),
                summary: "Two registered behaviors in the loaded candidate".into(),
                ready: true,
                objects: Vec::new(),
            }),
            ..AgentUiState::default()
        },
        ..UiState::default()
    };
    state.inspect_behavior("first-rotator");
    let context = egui::Context::default();
    let frame = |state: &mut UiState, events| {
        // Egui may repeat a layout pass. Keep application state from one pass,
        // matching a single editor frame instead of applying a click twice.
        let before = state.clone();
        let mut next = None;
        let output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1600.0, 1800.0),
                )),
                events,
                focused: true,
                ..Default::default()
            },
            |root| {
                let mut drawn = before.clone();
                let output = draw(
                    root,
                    &mut drawn,
                    UiInput {
                        document: &document,
                        selection: Some("subject"),
                        path: None,
                        dirty: true,
                        busy: true,
                        playing: false,
                        can_undo: false,
                        can_redo: false,
                        error: None,
                        preview: None,
                    },
                );
                assert!(
                    output.actions.is_empty(),
                    "candidate inspection must not emit document or runtime commands"
                );
                if next.is_none() {
                    next = Some(drawn);
                }
            },
        );
        *state = next.unwrap();
        output
    };
    for _ in 0..3 {
        frame(&mut state, Vec::new());
    }
    assert_eq!(state.logic.selected_behavior(), Some("first-rotator"));

    for (label, expected) in [
        ("2. Rotator", "second-rotator"),
        ("1. Rotator", "first-rotator"),
        ("2. Rotator", "second-rotator"),
        ("Remove behavior", "second-rotator"),
    ] {
        let output = frame(&mut state, Vec::new());
        let pos = output
            .shapes
            .iter()
            .find_map(|shape| {
                text_position(&shape.shape, label).filter(|point| shape.clip_rect.contains(*point))
            })
            .unwrap_or_else(|| panic!("visible behavior widget: {label}"));
        for pressed in [true, false] {
            frame(
                &mut state,
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
            );
        }
        assert_eq!(state.logic.selected_behavior(), Some(expected), "{label}");
        for _ in 0..3 {
            frame(&mut state, Vec::new());
            assert_eq!(state.logic.selected_behavior(), Some(expected), "{label}");
            assert!(state.pending_panels().is_empty());
        }
    }
    assert_eq!(document, original);
}
