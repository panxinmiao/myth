//! Exercise the actual editor panels and menu actions using egui pointer events.

use egui::{Event, Modifiers, PointerButton, Pos2, Rect};
use myth_editor::assets::gaussian::import::GaussianImportFormat;
use myth_editor::demo_support::gpu_fields;
use myth_editor::scene::session::AddKind;
use myth_editor::scene::workflow;
use myth_editor::ui;
use myth_editor::ui::InspectorTab;
use myth_editor::ui::UiAction;
use myth_editor::ui::UiInput;
use myth_editor::ui::UiOutput;
use myth_editor::ui::UiState;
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

    fn click_bool_field(&mut self, label: &str) -> UiOutput {
        // Generic schema forms draw a separate label followed by an unlabeled
        // checkbox. Locate that real widget from the current font/layout metrics.
        let rect = self
            .shapes
            .iter()
            .find_map(|shape| {
                text_rect(&shape.shape, label)
                    .filter(|rect| shape.clip_rect.contains(rect.center()))
            })
            .unwrap_or_else(|| panic!("Visible boolean field not found: {label}"));
        let spacing = &self.context.global_style().spacing;
        self.click(egui::pos2(
            rect.right() + spacing.item_spacing.x + spacing.icon_width * 0.5,
            rect.center().y,
        ))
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
    assert_eq!(
        persisted.to_runtime().unwrap().far().to_bits(),
        far.to_bits()
    );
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
fn file_menu_exposes_empty_scene_and_library_import_without_placing_assets() {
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
    h.open_menu("Import to asset library");
    assert!(
        h.click_text("3D Gaussian...")
            .actions
            .iter()
            .any(|action| matches!(action, UiAction::ImportGaussian(GaussianImportFormat::Auto)))
    );
    h.warm();
    h.open_menu("File");
    let before = h.document.clone();
    let output = h.click_text("Import asset…");
    assert!(
        output.actions.is_empty(),
        "opening import settings must not place or publish assets"
    );
    h.warm();
    assert!(h.has_text("Destination"));
    assert!(h.has_text("Import asset"));
    assert_eq!(h.state.dock, ui::DockTab::Library);
    assert_eq!(h.document, before);
}

#[test]
fn add_menu_exposes_standard_objects_without_demo_specific_tools() {
    for (label, kind) in [
        ("Point light", AddKind::PointLight),
        ("Camera", AddKind::Camera),
    ] {
        let mut h = Harness::new();
        h.warm();
        h.open_menu("Add");
        assert!(!h.has_text("GPU lights"));
        assert!(!h.has_text("Showcase components"));
        // "Camera" also labels the inspector behind this popup. Resolve the
        // foreground menu item, not the first matching text in paint order.
        let position = h
            .shapes
            .iter()
            .rev()
            .find_map(|shape| {
                let rect = text_rect(&shape.shape, label)?;
                let point = rect.center();
                (shape.clip_rect.contains(point)
                    && h.context
                        .layer_id_at(point)
                        .is_some_and(|layer| layer.order == egui::Order::Foreground))
                .then_some(point)
            })
            .unwrap_or_else(|| panic!("Foreground Add menu item not found: {label}"));
        let output = h.click(position);
        assert!(
            output
                .actions
                .iter()
                .any(|action| matches!(action, UiAction::Add(found) if found == &kind)),
            "Clicking Add > {label} must emit its exact creation action"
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
    // Project assets and current-scene resources now have separate pages.
    // These in-memory materials belong to the latter; exercise its actual
    // navigation instead of relying on the old content browser default.
    h.warm();
    h.click_text("Current scene resources");
    assert_eq!(
        h.state.asset_workspace.page,
        myth_editor::assets::workspace::ProjectPage::SceneResources
    );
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
    assert!(
        h.state.content.tiles,
        "the actual tile control must switch the resource browser"
    );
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
fn legacy_gpu_behavior_uses_generic_inspector_without_becoming_a_global_creation_tool() {
    let mut h = Harness::new();
    h.size.y = 2300.0;
    let (document, node) =
        gpu_fields::create(&h.document, &myth_editor_gpu_lights::Parameters::default()).unwrap();
    h.document = document;
    h.selection = Some(node.clone());
    h.warm();
    assert!(!h.has_text("Pause motion"));
    assert!(!h.has_text("Apply field"));
    assert!(h.state.pending_panels().is_empty());
    let creation = h.state.behavior_catalog().clone();
    assert_eq!(creation, workflow::builtin_behavior_catalog());
    h.state.inspect_behavior(&h.document.behaviors[0].id);
    h.warm();
    assert!(h.has_text("Pause motion"));
    assert!(!h.has_text("Apply field"));
    h.open_menu(&creation.types[0].name);
    assert!(
        !h.has_text("GPU light field"),
        "inspection metadata leaked into Add choices"
    );
    h.click(egui::pos2(700.0, 300.0));
    h.warm();
    let original = h.document.clone();
    h.click_bool_field("Pause motion");
    assert_eq!(h.state.pending_panels(), ["SceneLogic"]);
    assert_eq!(h.document, original);
    h.busy = true;
    for _ in 0..3 {
        h.frame(Vec::new());
        assert_eq!(h.state.pending_panels(), ["SceneLogic"]);
    }
    h.busy = false;
    h.selection = Some("camera".into());
    h.warm();
    assert_eq!(h.state.pending_panels(), ["SceneLogic"]);
    let output = h.click_text("Apply");
    let edited = output
        .actions
        .iter()
        .find_map(|action| match action {
            UiAction::ApplyDocument { label, document } if label == "Edit behavior" => {
                Some(document)
            }
            _ => None,
        })
        .expect("Apply must emit the generic behavior's document edit");
    assert!(
        gpu_fields::field_for_node(edited, &node).unwrap().params["paused"]
            .as_bool()
            .unwrap()
    );
    assert_eq!(edited.active_camera, original.active_camera);
    assert_eq!(edited.nodes, original.nodes);
    assert_eq!(edited.assets, original.assets);
    h.document = SceneDocument::from_json(&edited.to_json().unwrap()).unwrap();
    h.warm();
    assert!(h.document.behaviors[0].params["paused"].as_bool().unwrap());
    assert_eq!(h.state.behavior_catalog(), &creation);
    assert!(h.state.pending_panels().is_empty());
}

#[test]
fn explicit_project_catalog_can_create_a_gpu_behavior_through_generic_references() {
    let mut h = Harness::new();
    h.size.y = 1500.0;
    let (mut document, node) =
        gpu_fields::create(&h.document, &myth_editor_gpu_lights::Parameters::default()).unwrap();
    let previous = document.behaviors.pop().unwrap();
    let material_id = &previous.asset_refs["emitters"].asset;
    let material = document.assets.remove(material_id).unwrap();
    document.assets.insert("emitters".into(), material);
    document
        .nodes
        .iter_mut()
        .find(|entry| entry.id == node)
        .unwrap()
        .mesh
        .as_mut()
        .unwrap()
        .material = "emitters".into();
    h.document = document;
    h.selection = Some(node.clone());
    h.state.inspector = InspectorTab::Logic;
    let descriptor = workflow::registries()
        .behaviors
        .catalog()
        .types
        .into_iter()
        .find(|entry| entry.type_id == myth_editor_gpu_lights::TYPE_ID)
        .unwrap();
    h.state
        .set_behavior_catalog(myth_scene_io::BehaviorCatalog {
            types: vec![descriptor],
            ..Default::default()
        })
        .unwrap();
    h.warm();
    assert!(h.has_text("GPU light field"));
    assert!(
        h.click_text("Add instance").actions.is_empty(),
        "required material must be supplied"
    );
    h.open_menu("None");
    h.click_text("emitters");
    h.warm();
    let output = h.click_text("Add instance");
    let added = output
        .actions
        .iter()
        .find_map(|action| match action {
            UiAction::ApplyDocument { label, document } if label == "Add behavior" => {
                Some(document)
            }
            _ => None,
        })
        .expect("an explicitly registered project type should be creatable");
    assert_eq!(added.behaviors.len(), 1);
    assert_eq!(added.behaviors[0].type_id, myth_editor_gpu_lights::TYPE_ID);
    assert_eq!(
        added.behaviors[0].owner,
        myth_scene_io::BehaviorOwner::Node(node)
    );
    assert_eq!(added.behaviors[0].asset_refs["emitters"].asset, "emitters");
    workflow::registries()
        .behaviors
        .validate(&added.behaviors)
        .unwrap();
    assert!(h.document.behaviors.is_empty());
}
