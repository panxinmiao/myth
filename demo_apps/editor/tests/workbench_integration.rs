//! Actual egui input and layout regressions across the editor workbench panels.

use std::path::PathBuf;

use egui::{Color32, Event, Key, Modifiers, PointerButton, Pos2, Rect};
use myth_editor::viewport::camera::CameraAspect;
use myth_editor::viewport::camera::CameraUiSnapshot;
use myth_editor::viewport::camera::CameraView;
use myth_editor::viewport::camera::camera_rect;
use myth_editor::assets::materials::library as material_assets;
use myth_editor::assets::materials::editor as material_editor;
use myth_editor::assets::materials::editor::MaterialKind;
use myth_editor::scene::session::EditorSession;
use myth_editor::ui;
use myth_editor::ui::DockTab;
use myth_editor::ui::InspectorTab;
use myth_editor::ui::UiAction;
use myth_editor::ui::UiInput;
use myth_editor::ui::UiOutput;
use myth_editor::ui::UiState;
use myth_editor::scene::workflow;
use myth_scene_io::AnimationPlayerDocument;

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-workbench-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-editor-workbench-test-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Harness {
    context: egui::Context,
    state: UiState,
    frame: u32,
    shapes: Vec<egui::epaint::ClippedShape>,
    busy: bool,
}

impl Harness {
    fn new() -> Self {
        let context = egui::Context::default();
        ui::configure_style(&context);
        Self {
            context,
            state: UiState::default(),
            frame: 0,
            shapes: Vec::new(),
            busy: false,
        }
    }

    fn frame(&mut self, session: &EditorSession, events: Vec<Event>) -> UiOutput {
        self.state.workbench.revision = session.revision();
        let before = self.state.clone();
        let mut first = None;
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1600.0, 1100.0))),
                time: Some(f64::from(self.frame) / 60.0),
                focused: true,
                events,
                ..Default::default()
            },
            |root| {
                let mut state = before.clone();
                let output = ui::draw(
                    root,
                    &mut state,
                    UiInput {
                        document: &session.document,
                        selection: session.selected.as_deref(),
                        path: session.path.as_deref(),
                        dirty: session.is_dirty(),
                        busy: self.busy,
                        playing: false,
                        can_undo: session.can_undo(),
                        can_redo: session.can_redo(),
                        error: None,
                        preview: None,
                    },
                );
                if first.is_none() {
                    first = Some((state, output));
                }
            },
        );
        let (state, result) = first.expect("editor UI pass");
        self.state = state;
        self.shapes = output.shapes;
        self.frame += 1;
        result
    }

    fn settle(&mut self, session: &EditorSession) -> UiOutput {
        // Let popup placement and expanding sections reach their final height
        // before targeting controls near the bottom of an animated section.
        for _ in 0..12 {
            assert!(self.frame(session, Vec::new()).actions.is_empty());
        }
        self.frame(session, Vec::new())
    }

    fn text_positions(&self, text: &str) -> Vec<Pos2> {
        let mut positions = Vec::new();
        for clipped in &self.shapes {
            visit_shape(&clipped.shape, &mut |shape| {
                if let egui::Shape::Text(value) = shape
                    && value.galley.job.text == text
                {
                    let center = value.pos + value.galley.rect.center().to_vec2();
                    if clipped.clip_rect.contains(center) {
                        positions.push(center);
                    }
                }
            });
        }
        positions
    }

    fn text_position(&self, text: &str) -> Pos2 {
        let positions = self.text_positions(text);
        let mut visible = Vec::new();
        if positions.len() != 1 {
            for clipped in &self.shapes {
                visit_shape(&clipped.shape, &mut |shape| {
                    if let egui::Shape::Text(value) = shape
                        && clipped
                            .clip_rect
                            .contains(value.pos + value.galley.rect.center().to_vec2())
                    {
                        visible.push(value.galley.job.text.clone());
                    }
                });
            }
        }
        assert_eq!(
            positions.len(),
            1,
            "expected one visible widget with text '{text}', got {positions:?}; visible: {visible:?}"
        );
        positions[0]
    }

    fn click(&mut self, session: &EditorSession, position: Pos2) -> Vec<UiAction> {
        let mut actions = self
            .frame(
                session,
                vec![
                    Event::PointerMoved(position),
                    Event::PointerButton {
                        pos: position,
                        button: PointerButton::Primary,
                        pressed: true,
                        modifiers: Modifiers::NONE,
                    },
                ],
            )
            .actions;
        actions.extend(
            self.frame(
                session,
                vec![
                    Event::PointerMoved(position),
                    Event::PointerButton {
                        pos: position,
                        button: PointerButton::Primary,
                        pressed: false,
                        modifiers: Modifiers::NONE,
                    },
                ],
            )
            .actions,
        );
        actions
    }

    fn click_text(&mut self, session: &EditorSession, text: &str) -> Vec<UiAction> {
        self.click(session, self.text_position(text))
    }

    fn replace_text(&mut self, session: &EditorSession, old: &str, new: &str) {
        assert!(self.click_text(session, old).is_empty());
        let modifiers = Modifiers {
            ctrl: true,
            command: true,
            ..Default::default()
        };
        let output = self.frame(
            session,
            vec![
                Event::Key {
                    key: Key::A,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers,
                },
                Event::Key {
                    key: Key::A,
                    physical_key: None,
                    pressed: false,
                    repeat: false,
                    modifiers,
                },
                Event::Text(new.into()),
            ],
        );
        assert!(output.actions.is_empty(), "typing edits only a panel draft");
    }
}

fn visit_shape(shape: &egui::Shape, visitor: &mut impl FnMut(&egui::Shape)) {
    if let egui::Shape::Vec(children) = shape {
        for child in children {
            visit_shape(child, visitor);
        }
    } else {
        visitor(shape);
    }
}

#[tokio::test]
async fn unbound_material_ui_apply_is_independent_of_animation_draft_and_survives_save() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let first_node = session.selected.clone().unwrap();
    let other_node = session
        .document
        .nodes
        .iter()
        .find(|node| node.id != first_node && node.mesh.is_some())
        .unwrap()
        .id
        .clone();
    let (document, material_id) =
        material_editor::create_material(&session.document, MaterialKind::Unlit, None).unwrap();
    let mut document =
        material_editor::rename_material(&document, &material_id, "Editable enamel").unwrap();
    document
        .animation
        .players
        .insert(first_node.clone(), AnimationPlayerDocument::default());
    session
        .apply_document("Fixture material and player", document)
        .unwrap();
    let source = session.document.clone();
    let mut harness = Harness::new();
    harness.state.dock = DockTab::Materials;
    harness.settle(&session);
    // Compact docks scroll resource lists; find the authored asset through the
    // real search control instead of assuming every material fits at once.
    harness.replace_text(&session, "Search name or asset ID", &material_id);
    harness.settle(&session);
    let row = myth_editor::ui::display_name::short_name(&myth_editor::ui::display_name::node_name(
        Some("Editable enamel"),
        &material_id,
    ));
    assert!(harness.click_text(&session, &row).is_empty());
    harness.settle(&session);
    assert_eq!(
        harness.state.selected_asset.as_deref(),
        Some(material_id.as_str())
    );
    assert_eq!(harness.state.inspector, InspectorTab::Material);
    assert_eq!(
        material_assets::material_usage(&session.document, &material_id).total(),
        0
    );

    // Use the visible animation checkbox to create a real private draft without
    // exposing or fabricating nested UiState internals in an integration test.
    harness.state.dock = DockTab::Animation;
    harness.settle(&session);
    assert!(harness.click_text(&session, "Startup / actions").is_empty());
    harness.settle(&session);
    assert!(
        harness
            .click_text(&session, "Startup configuration")
            .is_empty()
    );
    harness.settle(&session);
    assert!(harness.click_text(&session, "Player enabled").is_empty());
    assert_eq!(harness.state.pending_panels(), vec!["Animation"]);
    harness.settle(&session);
    assert!(
        egui::Popup::is_any_open(&harness.context),
        "editing startup settings keeps the form open"
    );
    assert_eq!(harness.text_positions("Player enabled").len(), 1);
    assert!(
        harness
            .frame(
                &session,
                vec![Event::Key {
                    key: Key::Escape,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }]
            )
            .actions
            .is_empty()
    );
    harness.settle(&session);
    harness.state.dock = DockTab::Materials;
    harness.settle(&session);
    let new_buttons = harness.text_positions("New material");
    assert_eq!(
        new_buttons.len(),
        2,
        "both library and Inspector creation controls are visible"
    );
    for position in new_buttons {
        assert!(harness.click(&session, position).is_empty());
    }
    for text in ["Duplicate", "Duplicate asset", "Apply to selected mesh"] {
        assert!(
            harness.click_text(&session, text).is_empty(),
            "other pending draft must disable '{text}'"
        );
    }
    assert_eq!(session.document, source);
    harness.replace_text(&session, "Editable enamel", "Applied copper enamel");
    assert!(
        harness
            .state
            .pending_panels()
            .contains(&"Material / Texture")
    );
    assert_eq!(
        material_assets::material_name(&session.document, &material_id),
        Some("Editable enamel")
    );
    harness.settle(&session);
    let commands = harness.click_text(&session, "Apply changes");
    assert_eq!(
        commands.len(),
        1,
        "explicit material Apply is exactly one transaction"
    );
    let UiAction::ApplyDocument { label, document } = commands.into_iter().next().unwrap() else {
        panic!("material draft must emit a deliberate Apply")
    };
    session.apply_document(&label, *document).unwrap();
    harness.state.reconcile(&session.document);
    assert_eq!(
        harness.state.pending_panels(),
        vec!["Animation"],
        "unrelated pending draft survives material Apply"
    );
    assert_eq!(
        session.document.animation, source.animation,
        "material Apply cannot install the animation draft"
    );
    assert_eq!(
        material_assets::material_name(&session.document, &material_id),
        Some("Applied copper enamel")
    );
    assert!(harness.click_text(&session, "Duplicate").is_empty());
    harness.state.dock = DockTab::Animation;
    harness.settle(&session);
    assert!(
        harness
            .click_text(&session, "Startup / actions *")
            .is_empty()
    );
    harness.settle(&session);
    if harness.text_positions("Reset draft").is_empty() {
        assert!(
            harness
                .click_text(&session, "Startup configuration")
                .is_empty()
        );
        harness.settle(&session);
    }
    assert!(harness.click_text(&session, "Reset draft").is_empty());
    assert!(harness.state.pending_panels().is_empty());

    let document =
        material_editor::assign_material(&session.document, &first_node, &material_id).unwrap();
    let document = material_editor::assign_material(&document, &other_node, &material_id).unwrap();
    let (document, unique) = material_editor::make_unique(&document, &first_node).unwrap();
    let document =
        material_editor::rename_material(&document, &unique, "Private copper enamel").unwrap();
    session
        .apply_document("Bind and isolate material", document)
        .unwrap();
    let path = directory.0.join("workbench.json");
    workflow::save(session, path.clone()).await.unwrap();
    let (opened, _) = workflow::open(path).await.unwrap();
    assert_eq!(
        material_assets::material_name(&opened.document, &material_id),
        Some("Applied copper enamel")
    );
    assert_eq!(
        material_assets::material_name(&opened.document, &unique),
        Some("Private copper enamel")
    );
    assert_eq!(
        material_assets::material_usage(&opened.document, &material_id).mesh_nodes,
        vec![other_node]
    );
    assert_eq!(
        material_assets::material_usage(&opened.document, &unique).mesh_nodes,
        vec![first_node]
    );
}

#[test]
fn scene_and_material_camera_ui_black_bars_follow_runtime_aspect_without_idle_commands() {
    let session = EditorSession::new(std::env::temp_dir()).unwrap();
    let original = session.document.clone();
    let mut harness = Harness::new();
    harness.state.camera_view = CameraView::ActiveScene;
    harness.state.camera_aspect = CameraAspect::Fixed;
    let camera = original.active_camera.clone().unwrap();
    for (aspect, material) in [(16.0 / 9.0, false), (9.0 / 16.0, false), (1.0, true)] {
        let runtime_id = if material {
            material_assets::PREVIEW_CAMERA.into()
        } else {
            camera.clone()
        };
        harness.state.runtime_cameras = Some(CameraUiSnapshot {
            active_camera: Some(runtime_id.clone()),
            aspects: [(runtime_id, aspect)].into(),
        });
        harness.state.material_preview = material.then(|| "sample-material".into());
        harness.state.material_preview_aspect = 0.25; // Stale fallback must lose to the runtime snapshot.
        let output = harness.settle(&session);
        assert!(output.actions.is_empty());
        assert!(harness.state.pending_panels().is_empty());
        let panel = output.viewport;
        let content = camera_rect(panel, aspect).unwrap();
        assert!((content.aspect_ratio() - aspect).abs() < 1.0e-5);
        let expected = [
            Rect::from_min_max(panel.min, egui::pos2(panel.right(), content.top())),
            Rect::from_min_max(egui::pos2(panel.left(), content.bottom()), panel.max),
            Rect::from_min_max(
                egui::pos2(panel.left(), content.top()),
                egui::pos2(content.left(), content.bottom()),
            ),
            Rect::from_min_max(
                egui::pos2(content.right(), content.top()),
                egui::pos2(panel.right(), content.bottom()),
            ),
        ];
        let mut black_rectangles = Vec::new();
        for clipped in &harness.shapes {
            visit_shape(&clipped.shape, &mut |shape| {
                if let egui::Shape::Rect(value) = shape
                    && value.fill == Color32::BLACK
                {
                    black_rectangles.push(value.rect);
                }
            });
        }
        for bar in expected
            .into_iter()
            .filter(|bar| bar.width() > 1.0 && bar.height() > 1.0)
        {
            assert!(
                black_rectangles.iter().any(
                    |rect| rect.min.distance(bar.min) < 0.1 && rect.max.distance(bar.max) < 0.1
                ),
                "missing runtime-camera black bar {bar:?}"
            );
        }
        assert_eq!(session.document, original);
    }
}

#[test]
fn default_animation_dock_exposes_camera_capture_controls_without_scrolling() {
    use myth_editor::animation::authoring as animation_authoring;
    use myth_editor::animation::authoring::TrsChannels;
    use myth_editor::animation::pose::PoseSession;
    use myth_editor::animation::workbench::WorkbenchCommand;

    let mut session = EditorSession::new(std::env::temp_dir()).unwrap();
    let camera = session.document.active_camera.clone().unwrap();
    let document =
        animation_authoring::create_transform_clip(&session.document, &camera, TrsChannels::TR)
            .unwrap();
    session
        .apply_document("Create camera animation", document)
        .unwrap();
    session.selected = Some(camera.clone());
    let action = session.document.animation.players[&camera]
        .actions
        .keys()
        .next()
        .unwrap()
        .clone();
    let original = session.document.clone();
    let mut harness = Harness::new();
    harness.state.dock = DockTab::Animation;
    harness.state.animation_authoring = true;
    harness.state.pose = Some(PoseSession::new(&camera, action, 2.0));
    harness.state.pose_document = Some(std::sync::Arc::new(original.clone()));
    harness.settle(&session);

    let commands = harness.click_text(&session, "Capture TRS");
    assert!(matches!(commands.as_slice(),
        [UiAction::Workbench(WorkbenchCommand::Record { target, channels })]
        if target == &camera && channels.translation && channels.rotation && !channels.scale));
    let commands = harness.click_text(&session, "Capture editor view (TR)");
    assert!(matches!(commands.as_slice(),
        [UiAction::Workbench(WorkbenchCommand::RecordView { target })] if target == &camera));
    let commands = harness.click_text(&session, "End pose");
    assert!(matches!(
        commands.as_slice(),
        [UiAction::Workbench(WorkbenchCommand::End)]
    ));
    assert_eq!(
        session.document, original,
        "capture buttons must emit explicit transactions"
    );
}

#[test]
fn timeline_key_opens_matching_inspector_and_survives_playback_tab_switch() {
    use myth_editor::animation::authoring as authoring;
    use myth_editor::animation::authoring::TrsChannels;
    use myth_editor::animation::workbench::WorkbenchCommand;
    use myth_editor::animation::keyframes::operations::KeyRef;

    let mut session = EditorSession::new(std::env::temp_dir()).unwrap();
    let camera = session.document.active_camera.clone().unwrap();
    let mut document =
        authoring::create_transform_clip(&session.document, &camera, TrsChannels::ALL).unwrap();
    let action = document.animation.players[&camera]
        .actions
        .keys()
        .next()
        .unwrap()
        .clone();
    let transform = document
        .nodes
        .iter()
        .find(|node| node.id == camera)
        .unwrap()
        .transform
        .clone();
    for time in [1.0, 2.0] {
        document = authoring::record_transform(
            &document,
            &camera,
            &action,
            &camera,
            time,
            &transform,
            TrsChannels::ALL,
        )
        .unwrap();
    }
    session
        .apply_document("Camera animation", document)
        .unwrap();
    session.selected = Some(camera.clone());
    let original = session.document.clone();
    let mut harness = Harness::new();
    harness.state.dock = DockTab::Animation;
    harness.state.animation_authoring = true;
    harness.settle(&session);
    let key = KeyRef {
        track: 2,
        key: 2,
        time: 2.0,
    };
    let point = harness
        .state
        .workbench
        .timeline
        .key_position(key)
        .expect("third track's key is visible in the default dock");
    let commands = harness.click(&session, point);
    assert!(
        matches!(commands.as_slice(), [UiAction::Workbench(WorkbenchCommand::Begin { player, action: requested_action, time })]
        if player == &camera && requested_action == &action && time.to_bits() == 2.0_f32.to_bits()),
        "clicking the key samples its exact time without applying authored changes: {commands:?}"
    );
    assert_eq!(harness.state.inspector, InspectorTab::Keyframes);
    harness.settle(&session);
    assert!(
        !harness.text_positions("Key 3").is_empty(),
        "Inspector must show the clicked key on its first draw"
    );
    let selected = harness.state.workbench.selection().unwrap();
    assert_eq!(selected.track, Some(2));
    assert_eq!(selected.key, Some(2));
    for authoring in [false, true] {
        harness.state.animation_authoring = authoring;
        harness.settle(&session);
        assert_eq!(harness.state.workbench.selection(), Some(selected.clone()));
        assert!(harness.state.pending_panels().is_empty());
    }
    assert_eq!(session.document, original);
}

#[test]
fn new_clip_selection_survives_busy_old_document_until_installation() {
    use myth_editor::animation::authoring as authoring;
    use myth_editor::animation::authoring::TrsChannels;
    use myth_editor::animation::workbench::WorkbenchCommand;

    let mut session = EditorSession::new(std::env::temp_dir()).unwrap();
    let camera = session.document.active_camera.clone().unwrap();
    let document =
        authoring::create_transform_clip(&session.document, &camera, TrsChannels::TR).unwrap();
    session
        .apply_document("Existing camera animation", document)
        .unwrap();
    session.selected = Some(camera);
    let mut harness = Harness::new();
    harness.state.dock = DockTab::Animation;
    harness.state.animation_authoring = true;
    harness.state.inspector = InspectorTab::Keyframes;
    harness.settle(&session);
    let old = harness.state.workbench.selection().unwrap();
    let commands = harness.click_text(&session, "New TRS clip");
    let mut candidates = commands.into_iter();
    let Some(UiAction::Workbench(WorkbenchCommand::Apply { label, document })) = candidates.next()
    else {
        panic!("New clip emits one explicit authoring transaction");
    };
    assert!(candidates.next().is_none());
    let pending = harness.state.workbench.selection().unwrap();
    assert!(!pending.same_action(&old));
    assert!(pending.clip(&session.document).is_none());
    harness.busy = true;
    harness.settle(&session);
    assert_eq!(harness.state.workbench.selection(), Some(pending.clone()));

    session.apply_document(&label, *document).unwrap();
    harness.state.reconcile(&session.document);
    harness.busy = false;
    harness.settle(&session);
    assert_eq!(harness.state.workbench.selection(), Some(pending.clone()));
    assert!(harness.state.pending_panels().is_empty());
    let action_label = myth_editor::ui::display_name::short_name(&pending.action);
    assert!(
        harness.text_positions(&action_label).len() >= 2,
        "Workbench and Inspector must both display the newly installed action"
    );
    harness.state.animation_authoring = false;
    harness.settle(&session);
    assert!(
        harness.text_positions(&action_label).len() >= 2,
        "Playback and Inspector must retain the same newly installed action"
    );
    assert_eq!(harness.state.workbench.selection(), Some(pending));
}
