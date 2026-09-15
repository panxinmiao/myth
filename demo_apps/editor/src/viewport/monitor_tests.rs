//! Egui interaction checks for the live camera overlay, without a GPU host.

use egui::{Context, Event, FullOutput, Modifiers, PointerButton, Pos2, Rect, TextureId};
use myth_scene_io::{CameraDocument, NodeDocument, SceneDocument};

use super::camera::{CameraUiSnapshot, CameraView};
use super::monitor::monitor_rect;
use crate::ui::{self, UiInput, UiOutput, UiState};

struct MonitorHarness {
    context: Context,
    state: UiState,
    document: SceneDocument,
    playing: bool,
    frame: u32,
}

impl MonitorHarness {
    fn new() -> Self {
        let mut document = SceneDocument::default();
        for (id, name, aspect) in [
            ("wide", "Wide camera", 16.0 / 9.0),
            ("portrait", "Portrait camera", 9.0 / 16.0),
        ] {
            let mut node = NodeDocument::new(id);
            node.name = Some(name.into());
            node.camera = Some(
                CameraDocument::from_runtime(&myth::prelude::Camera::new_perspective(
                    45.0, aspect, 0.1,
                ))
                .unwrap(),
            );
            document.nodes.push(node);
            document.roots.push(id.into());
        }
        document.active_camera = Some("wide".into());
        let mut state = UiState::default();
        state.runtime_cameras = Some(CameraUiSnapshot {
            active_camera: Some("wide".into()),
            aspects: [("wide".into(), 16.0 / 9.0), ("portrait".into(), 9.0 / 16.0)]
                .into_iter()
                .collect(),
        });
        Self {
            context: Context::default(),
            state,
            document,
            playing: false,
            frame: 0,
        }
    }

    fn draw(&mut self, events: Vec<Event>) -> (FullOutput, UiOutput) {
        self.frame += 1;
        let before = self.document.clone();
        let state_before = self.state.clone();
        let mut first_pass = None;
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1600.0, 1100.0))),
                events,
                focused: true,
                time: Some(f64::from(self.frame) / 60.0),
                ..Default::default()
            },
            |root| {
                // Match the application: a discarded layout pass must not
                // apply a checkbox click twice to the retained editor state.
                let mut state = state_before.clone();
                let output = ui::draw(
                    root,
                    &mut state,
                    UiInput {
                        document: &self.document,
                        selection: None,
                        path: None,
                        dirty: false,
                        busy: false,
                        playing: self.playing,
                        can_undo: false,
                        can_redo: false,
                        error: None,
                        preview: None,
                    },
                );
                assert!(
                    output.actions.is_empty(),
                    "monitor interactions must never emit authored scene operations"
                );
                if first_pass.is_none() {
                    first_pass = Some((state, output));
                }
            },
        );
        let (state, ui_output) = first_pass.unwrap();
        self.state = state;
        assert_eq!(self.document, before);
        (output, ui_output)
    }

    fn settled(&mut self) -> (FullOutput, UiOutput) {
        self.draw(Vec::new());
        self.draw(Vec::new())
    }

    fn click(&mut self, position: Pos2) -> (FullOutput, UiOutput) {
        self.draw(vec![Event::PointerMoved(position)]);
        self.draw(vec![button(position, true)]);
        self.draw(vec![button(position, false)])
    }
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

fn text_position(output: &FullOutput, label: &str) -> Option<Pos2> {
    fn find(shape: &egui::Shape, label: &str) -> Option<Pos2> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == label => {
                Some(text.pos + text.galley.size() * 0.5)
            }
            egui::Shape::Vec(shapes) => shapes.iter().rev().find_map(|shape| find(shape, label)),
            _ => None,
        }
    }
    output
        .shapes
        .iter()
        // A camera name also appears in the hierarchy. The popup is painted
        // above it; select its foreground label rather than the tree entry.
        .rev()
        .find_map(|shape| find(&shape.shape, label))
}

fn texture_rect(output: &FullOutput, texture: TextureId) -> Option<Rect> {
    fn find(shape: &egui::Shape, texture: TextureId) -> Option<Rect> {
        match shape {
            egui::Shape::Mesh(mesh) if mesh.texture_id == texture => Some(mesh.calc_bounds()),
            egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| find(shape, texture)),
            _ => None,
        }
    }
    output
        .shapes
        .iter()
        .find_map(|shape| find(&shape.shape, texture))
}

#[test]
fn camera_monitor_blocks_main_view_pointer_for_header_image_scroll_and_click() {
    let mut harness = MonitorHarness::new();
    let (rendered, viewport) = harness.settled();
    let monitor = monitor_rect(viewport.viewport).unwrap();
    let heading = text_position(&rendered, "Camera monitor").unwrap();
    for point in [heading, monitor.center() + egui::vec2(0.0, 25.0)] {
        let (_, output) = harness.draw(vec![Event::PointerMoved(point)]);
        assert!(!output.viewport_hovered && !output.viewport_interacting);
        let (_, output) = harness.draw(vec![Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            phase: egui::TouchPhase::Move,
            delta: egui::vec2(0.0, 24.0),
            modifiers: Modifiers::NONE,
        }]);
        assert!(!output.viewport_interacting);
        for pressed in [true, false] {
            let (_, output) = harness.draw(vec![button(point, pressed)]);
            assert!(!output.viewport_interacting && !output.viewport_clicked);
        }
    }
    let outside = viewport.viewport.left_top() + egui::vec2(330.0, 90.0);
    assert!(!monitor.contains(outside));
    let (_, output) = harness.draw(vec![Event::PointerMoved(outside)]);
    assert!(output.viewport_hovered && output.viewport_interacting);
}

#[test]
fn camera_monitor_selector_close_and_viewport_menu_reopen_are_editor_preferences() {
    let mut harness = MonitorHarness::new();
    let source = harness.document.clone();
    let (rendered, _) = harness.settled();
    let selector = text_position(&rendered, "Active scene camera").unwrap();
    let (_, blocked) = harness.click(selector);
    assert!(!blocked.viewport_interacting && !blocked.viewport_clicked);
    assert!(egui::Popup::is_any_open(&harness.context));
    let (popup, _) = harness.settled();
    let portrait = text_position(&popup, "Portrait camera").unwrap();
    harness.click(portrait);
    assert_eq!(
        harness.state.camera_monitor.camera,
        CameraView::Camera("portrait".into())
    );
    assert_eq!(harness.state.camera_view, CameraView::Editor);
    assert_eq!(harness.document.active_camera.as_deref(), Some("wide"));

    let (rendered, _) = harness.settled();
    let close = text_position(&rendered, "×").unwrap();
    let (_, blocked) = harness.click(close);
    assert!(!blocked.viewport_clicked);
    assert!(!harness.state.viewport_preferences.show_camera_monitor);
    assert!(harness.state.camera_monitor.requested_size.is_none());
    let (hidden, output) = harness.settled();
    assert!(text_position(&hidden, "Camera monitor").is_none());

    // The camera icon is deliberately an icon-only control. Its public layout
    // is fixed in the viewport's top right, independent of other dock widths.
    let camera_menu = egui::pos2(output.viewport.right() - 28.0, output.viewport.top() + 28.0);
    harness.click(camera_menu);
    assert!(egui::Popup::is_any_open(&harness.context));
    let (menu, _) = harness.settled();
    let reopen = text_position(&menu, "Camera monitor").unwrap();
    harness.click(reopen);
    assert!(harness.state.viewport_preferences.show_camera_monitor);
    harness.draw(vec![Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }]);
    let (shown, _) = harness.settled();
    assert!(text_position(&shown, "Camera monitor").is_some());
    assert!(harness.state.camera_monitor.requested_size.is_some());
    assert_eq!(harness.document, source);
}

#[test]
fn camera_monitor_hides_for_play_material_and_main_scene_camera_views() {
    for mode in 0..5 {
        let mut harness = MonitorHarness::new();
        harness.settled();
        assert!(harness.state.camera_monitor.requested_size.is_some());
        match mode {
            0 => harness.playing = true,
            1 => harness.state.material_preview = Some("preview-material".into()),
            2 => harness.state.camera_view = CameraView::ActiveScene,
            3 => harness.state.camera_view = CameraView::Camera("portrait".into()),
            4 => harness.state.viewport_preferences.show_camera_monitor = false,
            _ => unreachable!(),
        }
        let (rendered, _) = harness.settled();
        assert!(text_position(&rendered, "Camera monitor").is_none());
        assert!(harness.state.camera_monitor.requested_size.is_none());
        assert_eq!(harness.document.active_camera.as_deref(), Some("wide"));
    }
}

#[test]
fn camera_monitor_fits_live_camera_aspect_and_never_reuses_another_cameras_image() {
    let mut harness = MonitorHarness::new();
    let texture = TextureId::User(9001);
    for (id, aspect) in [("wide", 16.0 / 9.0), ("portrait", 9.0 / 16.0)] {
        harness.state.camera_monitor.camera = CameraView::Camera(id.into());
        harness.state.camera_monitor.texture = Some(texture);
        harness.state.camera_monitor.rendered_camera = Some(id.into());
        let (rendered, viewport) = harness.settled();
        let image = texture_rect(&rendered, texture).expect("matching live camera image");
        let monitor = monitor_rect(viewport.viewport).unwrap();
        assert!(monitor.contains_rect(image));
        assert!((image.width() / image.height() - aspect).abs() < 1.0e-5);
        let [width, height] = harness.state.camera_monitor.requested_size.unwrap();
        assert!(width > 0 && height > 0 && width <= 960 && height <= 960);
        assert!((width as f32 - height as f32 * aspect).abs() <= aspect.max(1.0));
        harness.state.camera_monitor.rendered_camera = Some("other-camera".into());
        let (pending, _) = harness.settled();
        assert!(texture_rect(&pending, texture).is_none());
        assert!(text_position(&pending, "Preparing camera view…").is_some());
    }
}

#[test]
fn camera_monitor_invalid_or_missing_runtime_camera_shows_status_without_an_image_request() {
    for missing in 0..4 {
        let mut harness = MonitorHarness::new();
        let texture = TextureId::User(9002);
        harness.state.camera_monitor.texture = Some(texture);
        harness.state.camera_monitor.rendered_camera = Some("wide".into());
        match missing {
            0 => harness.state.runtime_cameras = None,
            1 => {
                harness
                    .state
                    .runtime_cameras
                    .as_mut()
                    .unwrap()
                    .active_camera = None;
            }
            2 => harness.state.camera_monitor.camera = CameraView::Camera("deleted-camera".into()),
            3 => {
                harness
                    .state
                    .runtime_cameras
                    .as_mut()
                    .unwrap()
                    .aspects
                    .insert("wide".into(), f32::NAN);
            }
            _ => unreachable!(),
        }
        let (rendered, _) = harness.settled();
        assert!(text_position(&rendered, "No valid scene camera").is_some());
        assert!(harness.state.camera_monitor.requested_size.is_none());
        assert!(texture_rect(&rendered, texture).is_none());
    }
}
