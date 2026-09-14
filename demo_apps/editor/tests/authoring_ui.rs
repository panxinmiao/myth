//! Exercise the actual editor panels and menu actions using egui pointer events.

use egui::{Event, Modifiers, PointerButton, Pos2, Rect};
use myth_editor::gaussian_import::GaussianImportFormat;
use myth_editor::gpu_lights::{self, FieldKind};
use myth_editor::ui::{self, UiAction, UiInput, UiOutput, UiState};
use myth_scene_io::{AssetDocument, CameraDocument, MaterialDocument, NodeDocument, SceneDocument};

struct Harness {
    context: egui::Context,
    state: UiState,
    document: SceneDocument,
    selection: Option<String>,
    busy: bool,
    frame: u32,
    size: egui::Vec2,
    shapes: Vec<egui::epaint::ClippedShape>,
}

impl Harness {
    fn new() -> Self {
        let context = egui::Context::default();
        ui::configure_style(&context);
        let mut document = SceneDocument::new();
        let mut camera = NodeDocument::new("camera");
        camera.name = Some("Authoring camera".into());
        camera.transform.translation = [0.0, 1.0, 10.0];
        camera.camera = Some(
            CameraDocument::from_runtime(&myth::prelude::Camera::new_perspective(60.0, 1.6, 0.1))
                .unwrap(),
        );
        document.nodes.push(camera);
        document.roots.push("camera".into());
        document.active_camera = Some("camera".into());
        Self {
            context,
            state: UiState::default(),
            document,
            selection: Some("camera".into()),
            busy: false,
            frame: 0,
            size: egui::vec2(1400.0, 1100.0),
            shapes: Vec::new(),
        }
    }

    fn frame(&mut self, events: Vec<Event>) -> UiOutput {
        let before = self.state.clone();
        let mut result = None;
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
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
                        selection: self.selection.as_deref(),
                        path: None,
                        dirty: false,
                        busy: self.busy,
                        playing: false,
                        can_undo: false,
                        can_redo: false,
                        error: None,
                        preview: None,
                    },
                );
                if result.is_none() {
                    result = Some((state, output));
                }
            },
        );
        let (state, result) = result.expect("egui ran a UI pass");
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

    fn click_text(&mut self, label: &str) -> UiOutput {
        let position = self.text_position(label);
        self.click(position)
    }

    fn text_position(&self, label: &str) -> Pos2 {
        self.shapes
            .iter()
            .find_map(|shape| {
                text_rect(&shape.shape, label)
                    .filter(|rect| shape.clip_rect.contains(rect.center()))
                    .map(|rect| rect.center())
            })
            .unwrap_or_else(|| panic!("Visible editor text not found: {label}"))
    }

    fn has_text(&self, label: &str) -> bool {
        self.shapes.iter().any(|shape| {
            text_rect(&shape.shape, label)
                .is_some_and(|rect| shape.clip_rect.contains(rect.center()))
        })
    }

    fn open_menu(&mut self, name: &str) {
        self.click_text(name);
        self.warm();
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

fn text_rect(shape: &egui::Shape, label: &str) -> Option<Rect> {
    match shape {
        egui::Shape::Text(text) if text.galley.text() == label => {
            Some(Rect::from_min_size(text.pos, text.galley.size()))
        }
        egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_rect(shape, label)),
        _ => None,
    }
}

#[test]
fn camera_inspector_emits_add_and_edit_orbit_actions() {
    let mut h = Harness::new();
    h.warm();
    let output = h.click_text("Add Orbit controller");
    assert!(
        output
            .actions
            .iter()
            .any(|action| matches!(action, UiAction::AddOrbit(camera) if camera == "camera"))
    );
    assert!(
        h.document.behaviors.is_empty(),
        "rendering the UI must not apply the command itself"
    );
    let behavior =
        myth_scene_io::create_orbit_camera_behavior(&h.document, "camera", None).unwrap();
    let id = behavior.id.clone();
    h.document.behaviors.push(behavior);
    h.warm();
    assert!(!h.has_text("Add Orbit controller"));
    let output = h.click_text("Edit Orbit controller");
    assert!(
        output
            .actions
            .iter()
            .any(|action| matches!(action, UiAction::InspectBehavior(found) if found == &id))
    );
    assert_eq!(h.document.behaviors.len(), 1);
}

#[test]
fn perspective_lighting_range_can_be_enabled_edited_saved_and_returned_to_auto() {
    fn replacement(output: UiOutput) -> SceneDocument {
        output
            .actions
            .into_iter()
            .find_map(|action| match action {
                UiAction::ReplaceDocument { document, .. } => Some(*document),
                _ => None,
            })
            .expect("camera controls must emit a document edit")
    }
    let mut h = Harness::new();
    h.size.y = 1500.0;
    h.warm();
    assert!(h.document.nodes[0].camera.as_ref().unwrap().far.is_none());
    h.document = replacement(h.click_text("Finite lighting depth range"));
    let camera = h.document.nodes[0].camera.as_ref().unwrap();
    assert_eq!(camera.far, Some(1000.0));
    camera.validate().unwrap();
    h.warm();
    assert!(h.has_text("Lighting far"));
    let value = h.text_position("1000");
    h.frame(vec![Event::PointerMoved(value), pointer(value, true)]);
    let moved = value - egui::vec2(40.0, 0.0);
    h.document = replacement(h.frame(vec![Event::PointerMoved(moved)]));
    h.frame(vec![pointer(moved, false)]);
    let camera = h.document.nodes[0].camera.as_ref().unwrap();
    let far = camera.far.unwrap();
    assert!(far < 1000.0 && far > camera.near, "edited far: {far}");
    let roundtrip = SceneDocument::from_json(&h.document.to_json().unwrap()).unwrap();
    let persisted = roundtrip.nodes[0].camera.as_ref().unwrap();
    assert_eq!(persisted.far, Some(far));
    assert_eq!(persisted.to_runtime().unwrap().far().to_bits(), far.to_bits());
    h.warm();
    h.document = replacement(h.click_text("Finite lighting depth range"));
    h.document.validate().unwrap();
    let automatic = h.document.nodes[0].camera.as_ref().unwrap();
    assert!(automatic.far.is_none());
    assert!(automatic.to_runtime().unwrap().far().is_infinite());
    h.warm();
    assert!(!h.has_text("Lighting far"));
}

#[test]
fn file_menu_exposes_empty_scene_and_both_gaussian_import_paths() {
    let mut h = Harness::new();
    h.warm();
    h.open_menu("File");
    assert!(
        h.click_text("New empty scene")
            .actions
            .iter()
            .any(|action| matches!(action, UiAction::NewEmpty))
    );
    h.warm();
    h.open_menu("File");
    assert!(
        h.click_text("Import 3D Gaussian...")
            .actions
            .iter()
            .any(|action| matches!(action, UiAction::ImportGaussian(GaussianImportFormat::Auto)))
    );
    h.warm();
    h.open_menu("File");
    assert!(
        h.click_text("Import Memory Grove surfels...")
            .actions
            .iter()
            .any(|action| matches!(
                action,
                UiAction::ImportGaussian(GaussianImportFormat::MemoryGroveSurfels)
            ))
    );
}

#[test]
fn add_menu_exposes_editable_gpu_field_variants() {
    for kind in [FieldKind::Grid, FieldKind::Volume, FieldKind::LumenTides] {
        let mut h = Harness::new();
        h.warm();
        h.open_menu("Add");
        h.open_menu("GPU lights");
        let output = h.click_text(kind.label());
        assert!(
            output
                .actions
                .iter()
                .any(|action| matches!(action, UiAction::AddGpuField(found) if found == &kind))
        );
    }
}

#[test]
fn dense_content_browser_does_not_expand_over_the_viewport_across_frames() {
    let mut h = Harness::new();
    h.size = egui::vec2(1380.0, 900.0);
    for index in 0..500 {
        h.document.assets.insert(
            format!("material/{index:04}"),
            AssetDocument::Material(MaterialDocument::Physical(Box::default())),
        );
    }
    let first = h.warm().viewport;
    assert!(
        first.height() > 400.0,
        "content browser initially took too much height: {first:?}"
    );
    for _ in 0..20 {
        let current = h.frame(Vec::new()).viewport;
        assert!(
            current.height() >= first.height() - 3.0,
            "content browser grew across idle frames: initial={first:?}, current={current:?}"
        );
    }
    h.click_text("Tiles");
    for _ in 0..10 {
        assert!(
            h.frame(Vec::new()).viewport.height() > 400.0,
            "tile mode hid the viewport"
        );
    }
    assert!(h.has_text("All assets (500)"));
    assert!(h.has_text("Materials (500)"));
}

#[test]
fn gpu_draft_survives_busy_frames_and_changing_object_selection() {
    let mut h = Harness::new();
    h.size.y = 1800.0;
    let (document, node) =
        gpu_lights::create(&h.document, &myth_gpu_lights::Parameters::default()).unwrap();
    h.document = document;
    h.selection = Some(node.clone());
    h.warm();
    let original = h.document.clone();
    h.click_text("Pause motion");
    assert_eq!(h.state.pending_panels(), ["GPU lights"]);
    assert_eq!(h.document, original);
    h.busy = true;
    for _ in 0..3 {
        h.frame(Vec::new());
        assert_eq!(h.state.pending_panels(), ["GPU lights"]);
    }
    h.busy = false;
    h.selection = Some("camera".into());
    h.warm();
    assert_eq!(h.state.pending_panels(), ["GPU lights"]);
    assert!(h.has_text("Apply or reset this field's draft before editing another selection."));
    assert!(
        !h.click_text("Add Orbit controller")
            .actions
            .iter()
            .any(|action| matches!(action, UiAction::AddOrbit(_))),
        "another structural edit must be disabled while the field has a draft"
    );
    let output = h.click_text("Apply field");
    let edited = output
        .actions
        .iter()
        .find_map(|action| match action {
            UiAction::ApplyDocument { label, document } if label == "Edit GPU light field" => {
                Some(document)
            }
            _ => None,
        })
        .expect("Apply must emit the original field's document edit");
    assert!(
        gpu_lights::field_for_node(edited, &node).unwrap().params["paused"]
            .as_bool()
            .unwrap()
    );
    assert_eq!(edited.active_camera, original.active_camera);
    assert_eq!(edited.nodes, original.nodes);
    assert!(h.state.pending_panels().is_empty());
}
