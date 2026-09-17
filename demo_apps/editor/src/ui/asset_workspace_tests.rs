use super::*;
use crate::assets::workspace::{AssetSelection, ProjectPage};
use crate::previs::proxies::ProxyKind;

fn text_position(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
    match shape {
        egui::Shape::Text(text) if text.galley.text() == label => {
            Some(text.pos + text.galley.size() * 0.5)
        }
        egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_position(shape, label)),
        _ => None,
    }
}

#[test]
fn asset_inspection_keeps_scene_selection_and_places_only_on_explicit_action() {
    let session = crate::scene::session::EditorSession::new(".".into()).unwrap();
    let document = session.document.clone();
    let selection = session.selected.clone();
    let context = egui::Context::default();
    let mut state = UiState {
        dock: DockTab::Library,
        inspector: InspectorTab::Asset,
        ..Default::default()
    };
    state.asset_workspace.selected = Some(AssetSelection::Builtin(ProxyKind::Chair));
    let mut actions = Vec::new();
    let mut frame = |events| {
        context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1500.0, 1000.0),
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
                            document: &document,
                            selection: selection.as_deref(),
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
                )
            },
        )
    };
    frame(Vec::new());
    let output = frame(Vec::new());
    let pos = output
        .shapes
        .iter()
        .find_map(|shape| text_position(&shape.shape, "Add to scene"))
        .expect("explicit placement action");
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
        "browsing must not select or place scene objects"
    );
    assert!(matches!(
        actions[0],
        UiAction::Previs(crate::previs::panel::PrevisAction::AddProxy(
            ProxyKind::Chair
        ))
    ));
    assert_eq!(document, session.document);
    assert_eq!(selection, session.selected);
    assert!(state.asset_workspace.preview.requested);
}

#[test]
fn old_library_entry_points_reveal_dock_without_floating_browsers() {
    let document = SceneDocument::new();
    for builtin in [false, true] {
        let context = egui::Context::default();
        let mut state = UiState::default();
        state.previs.library.open = builtin;
        state.asset_library.open = !builtin;
        let _ = context.run_ui(egui::RawInput::default(), |root| {
            draw(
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
        });
        assert_eq!(
            state.dock,
            if builtin {
                DockTab::Library
            } else {
                DockTab::Assets
            }
        );
        assert_eq!(state.asset_workspace.page, ProjectPage::Assets);
        assert!(!state.previs.library.open && !state.asset_library.open);
    }
}
