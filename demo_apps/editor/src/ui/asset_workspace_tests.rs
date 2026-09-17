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

fn click_character_inspector(
    selection: AssetSelection,
    target: Option<&str>,
    button: &str,
) -> (UiState, Vec<UiAction>) {
    let mut document = SceneDocument::new();
    if let Some(target) = target {
        document
            .nodes
            .push(myth_scene_io::NodeDocument::new(target));
    }
    let context = egui::Context::default();
    let mut state = UiState::default();
    state.asset_workspace.preview.key = Some(selection.key());
    state.asset_workspace.preview.restart = matches!(selection, AssetSelection::Motion(_));
    state.asset_workspace.selected = Some(selection);
    let mut actions = Vec::new();
    let mut frame = |events| {
        context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(640.0, 1300.0),
                )),
                events,
                ..Default::default()
            },
            |root| {
                egui::CentralPanel::default().show_inside(root, |ui| {
                    asset_workspace::inspector(
                        ui,
                        &mut state,
                        &UiInput {
                            document: &document,
                            selection: target,
                            path: None,
                            dirty: false,
                            busy: false,
                            playing: false,
                            can_undo: false,
                            can_redo: false,
                            error: None,
                            preview: None,
                        },
                        true,
                        &mut actions,
                    );
                });
            },
        )
    };
    frame(Vec::new());
    let output = frame(Vec::new());
    let position = output
        .shapes
        .iter()
        .find_map(|shape| text_position(&shape.shape, button))
        .expect("explicit inspector control");
    for pressed in [true, false] {
        frame(vec![
            egui::Event::PointerMoved(position),
            egui::Event::PointerButton {
                pos: position,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            },
        ]);
    }
    (state, actions)
}

#[test]
fn character_and_motion_inspector_emit_explicit_instance_scoped_commands() {
    use crate::assets::characters::{self, CharacterCommand};
    let character = characters::catalog().characters.first().unwrap();
    let motion = characters::catalog().motions.first().unwrap();
    let (_, actions) = click_character_inspector(
        AssetSelection::Character(character.id.clone()),
        None,
        "Add character to scene",
    );
    assert!(
        matches!(actions.as_slice(), [UiAction::Character(CharacterCommand::Add {
        character_id,
        motion_id: None,
    })] if character_id == &character.id)
    );

    let (state, actions) = click_character_inspector(
        AssetSelection::Motion(motion.id.clone()),
        None,
        "Apply to selected character",
    );
    assert!(
        actions.is_empty(),
        "no implicit target when the scene selection is empty"
    );
    assert_eq!(
        state.asset_workspace.selected,
        Some(AssetSelection::Motion(motion.id.clone()))
    );

    let (_, actions) = click_character_inspector(
        AssetSelection::Motion(motion.id.clone()),
        Some("actor-child"),
        "Apply to selected character",
    );
    assert!(
        matches!(actions.as_slice(), [UiAction::Character(CharacterCommand::ApplyMotion {
        target,
        motion_id,
    })] if target == "actor-child" && motion_id == &motion.id)
    );

    let (_, actions) = click_character_inspector(
        AssetSelection::Motion(motion.id.clone()),
        Some("another-actor"),
        "Create character with motion",
    );
    assert!(
        matches!(actions.as_slice(), [UiAction::Character(CharacterCommand::Add {
        character_id,
        motion_id: Some(id),
    })] if character_id == &character.id && id == &motion.id)
    );
}

#[test]
fn motion_audition_controls_and_dragging_never_choose_an_implicit_actor() {
    use crate::assets::characters::{self, CharacterCommand};
    let motion = characters::catalog().motions.first().unwrap();
    let selection = AssetSelection::Motion(motion.id.clone());
    let (state, actions) = click_character_inspector(selection.clone(), None, "Pause preview");
    assert!(!state.asset_workspace.preview.playing);
    assert!(!state.asset_workspace.preview.restart);
    assert_eq!(state.asset_workspace.preview.seek, Some(0.0));
    assert!(
        actions.is_empty(),
        "audition playback does not edit the authoring scene"
    );
    let (state, actions) = click_character_inspector(selection.clone(), None, "Restart preview");
    assert!(state.asset_workspace.preview.restart);
    assert!(actions.is_empty());
    let document = SceneDocument::new();
    let mut input = UiInput {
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
    };
    assert!(asset_workspace::drop_asset(&selection, &state, &input).is_none());
    input.selection = Some("selected-actor");
    assert!(matches!(
        asset_workspace::drop_asset(&selection, &state, &input),
        Some(UiAction::Character(CharacterCommand::ApplyMotion { target, motion_id }))
            if target == "selected-actor" && motion_id == motion.id
    ));
}
