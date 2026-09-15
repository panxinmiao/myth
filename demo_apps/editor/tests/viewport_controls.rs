//! Real egui pointer input checks for controls layered over the scene viewport.

use egui::{Event, Modifiers, PointerButton, Pos2, Rect};
use myth_editor::ui;
use myth_editor::ui::DockTab;
use myth_editor::ui::TransformMode;
use myth_editor::ui::TransformSpace;
use myth_editor::ui::UiAction;
use myth_editor::ui::UiInput;
use myth_editor::ui::UiOutput;
use myth_editor::ui::UiState;
use myth_editor::viewport::camera::CameraView;
use myth_editor::viewport::controls::ViewportPreferences;
use myth_scene_io::{NodeDocument, SceneDocument};

struct Harness {
    context: egui::Context,
    state: UiState,
    document: SceneDocument,
    playing: bool,
    frame: u32,
    shapes: Vec<egui::epaint::ClippedShape>,
}

impl Harness {
    fn new() -> Self {
        let context = egui::Context::default();
        ui::configure_style(&context);
        let mut document = SceneDocument::new();
        document.nodes.push(NodeDocument::new("target"));
        document.roots.push("target".into());
        Self {
            context,
            document,
            state: UiState::default(),
            playing: false,
            frame: 0,
            shapes: Vec::new(),
        }
    }

    fn frame(&mut self, events: Vec<Event>) -> UiOutput {
        let before = self.state.clone();
        let mut first = None;
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1380.0, 900.0))),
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
                        document: &self.document,
                        selection: Some("target"),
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
                if first.is_none() {
                    first = Some((state, output));
                }
            },
        );
        let (state, result) = first.unwrap();
        self.state = state;
        self.shapes = output.shapes;
        self.frame += 1;
        result
    }

    fn warm(&mut self) -> UiOutput {
        self.frame(Vec::new());
        self.frame(Vec::new())
    }

    fn click(&mut self, position: Pos2) -> UiOutput {
        self.frame(vec![Event::PointerMoved(position), pointer(position, true)]);
        self.frame(vec![pointer(position, false)])
    }

    fn text_position(&self, text: &str) -> Pos2 {
        self.shapes
            .iter()
            // The camera monitor can repeat a camera-menu label. Egui paints
            // foreground popups last, so target the visible popup entry first.
            .rev()
            .find_map(|shape| {
                text_rect(&shape.shape, text)
                    .filter(|rect| shape.clip_rect.contains(rect.center()))
                    .map(|rect| rect.center())
            })
            .unwrap_or_else(|| panic!("Visible text not found: {text}"))
    }

    fn has_text(&self, text: &str) -> bool {
        self.shapes
            .iter()
            .any(|shape| text_rect(&shape.shape, text).is_some())
    }
}

fn pointer(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

fn text_rect(shape: &egui::Shape, needle: &str) -> Option<Rect> {
    match shape {
        egui::Shape::Text(text) if text.galley.text() == needle => {
            Some(Rect::from_min_size(text.pos, text.galley.size()))
        }
        egui::Shape::Vec(shapes) => shapes
            .iter()
            .rev()
            .find_map(|shape| text_rect(shape, needle)),
        _ => None,
    }
}

fn assert_blocked(output: &UiOutput) {
    assert!(!output.viewport_hovered, "overlay must not own scene hover");
    assert!(
        !output.viewport_interacting,
        "overlay must block camera and wheel input"
    );
    assert!(
        !output.viewport_clicked,
        "overlay must not select the scene"
    );
}

#[test]
fn transform_buttons_change_tools_without_clicking_or_zooming_the_scene() {
    let mut harness = Harness::new();
    let viewport = harness.warm().viewport;
    let rotate = viewport.min + egui::vec2(59.0, 28.0);
    assert_blocked(&harness.click(rotate));
    assert_eq!(harness.state.mode, TransformMode::Rotate);
    let scale = viewport.min + egui::vec2(90.0, 28.0);
    assert_blocked(&harness.click(scale));
    assert_eq!(harness.state.mode, TransformMode::Scale);
    assert_blocked(&harness.frame(vec![
        Event::PointerMoved(scale),
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            phase: egui::TouchPhase::Move,
            delta: egui::vec2(0.0, 60.0),
            modifiers: Modifiers::NONE,
        },
    ]));
    let local = harness.text_position("Local");
    assert_blocked(&harness.click(local));
    assert_eq!(harness.state.space, TransformSpace::Local);
    let world = harness.text_position("World");
    assert_blocked(&harness.click(world));
    assert_eq!(harness.state.space, TransformSpace::World);
    let scene = viewport.center();
    assert!(
        harness
            .frame(vec![Event::PointerMoved(scene)])
            .viewport_hovered
    );
    assert!(harness.click(scene).viewport_clicked);
}

#[test]
fn scene_playback_and_material_preview_hide_transform_tools_but_pose_keeps_them() {
    let mut harness = Harness::new();
    let viewport = harness.warm().viewport;
    assert!(harness.has_text("Local"));
    harness.state.pose = Some(myth_editor::animation::pose::PoseSession::new(
        "target", "action", 0.0,
    ));
    harness.warm();
    assert!(harness.has_text("Local"));
    assert!(harness.has_text("ANIMATION POSE"));
    harness.playing = true;
    harness.warm();
    assert!(!harness.has_text("Local"));
    let old_tool = viewport.min + egui::vec2(59.0, 28.0);
    assert!(harness.click(old_tool).viewport_clicked);
    assert_eq!(harness.state.mode, TransformMode::Translate);
    harness.playing = false;
    harness.state.pose = None;
    harness.state.material_preview = Some("material".into());
    harness.warm();
    assert!(!harness.has_text("Local"));
    assert!(harness.has_text("Back to scene"));
    assert!(harness.click(old_tool).viewport_clicked);
    assert_eq!(harness.state.mode, TransformMode::Translate);
}

#[test]
fn viewport_menu_updates_preferences_and_blocks_popup_and_dismissal_clicks() {
    let mut harness = Harness::new();
    let viewport = harness.warm().viewport;
    let menu = egui::pos2(viewport.right() - 28.0, viewport.top() + 28.0);
    assert_blocked(&harness.click(menu));
    harness.warm();
    assert!(harness.has_text("Helpers"));
    let grid = harness.text_position("Grid");
    assert_blocked(&harness.click(grid));
    assert!(!harness.state.viewport_preferences.show_grid);
    assert!(harness.state.viewport_preferences.show_bounds);
    assert!(egui::Popup::is_any_open(&harness.context));
    harness.warm();
    let camera = harness.text_position("Active scene camera");
    assert_blocked(&harness.click(camera));
    assert_eq!(harness.state.camera_view, CameraView::ActiveScene);
    assert_blocked(&harness.frame(vec![
        Event::PointerMoved(viewport.center()),
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            phase: egui::TouchPhase::Move,
            delta: egui::vec2(0.0, 60.0),
            modifiers: Modifiers::NONE,
        },
    ]));
    let dismissed = harness.click(viewport.center());
    assert!(!dismissed.viewport_clicked);
    assert!(!egui::Popup::is_any_open(&harness.context));
    assert!(
        harness
            .frame(vec![Event::PointerMoved(viewport.center())])
            .viewport_hovered
    );
}

#[test]
fn animation_panel_maximize_restore_and_reset_preserve_tools_and_scene() {
    let mut harness = Harness::new();
    harness.state.dock = DockTab::Animation;
    harness.state.animation_authoring = true;
    let normal = harness.warm().viewport.height();
    assert!(normal >= 150.0);
    let maximize = harness.text_position("Maximize");
    assert!(harness.click(maximize).actions.is_empty());
    let maximized = harness.warm().viewport.height();
    assert!(
        maximized < normal - 50.0,
        "maximize should give the timeline more room"
    );
    let restore = harness.text_position("Restore");
    harness.click(restore);
    assert!((harness.warm().viewport.height() - normal).abs() < 1.0);
    let reset = harness.text_position("Reset layout");
    let output = harness.click(reset);
    assert!(output.actions.iter().all(|action| !matches!(
        action,
        UiAction::ReplaceDocument { .. } | UiAction::ApplyDocument { .. }
    )));
    assert!(!harness.state.animation_maximized);
}

#[test]
fn absent_helper_preferences_preserve_visible_defaults() {
    let preferences: ViewportPreferences = serde_json::from_str("{}").unwrap();
    assert!(preferences.show_grid && preferences.show_bounds);
    let preferences: ViewportPreferences = serde_json::from_str(r#"{"show_grid":false}"#).unwrap();
    assert!(!preferences.show_grid && preferences.show_bounds);
    assert_eq!(
        serde_json::from_str::<ViewportPreferences>(&serde_json::to_string(&preferences).unwrap())
            .unwrap(),
        preferences
    );
}
