//! Exercise project-host controls through real egui pointer and keyboard input.
//! Commands are inspected at the app boundary; no build or executable is started.

use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect};
use myth_editor::project_runtime::RuntimeCommand;
use myth_editor::ui::{self, UiAction, UiInput, UiOutput, UiState};
use myth_project::{ProjectDocument, ProjectRustSettings, ProjectSession};
use myth_scene_io::{NodeDocument, SceneDocument};

struct Harness {
    context: egui::Context,
    state: UiState,
    document: SceneDocument,
    playing: bool,
    busy: bool,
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
            state: UiState::default(),
            document,
            playing: false,
            busy: false,
            frame: 0,
            shapes: Vec::new(),
        }
    }

    fn with_project() -> Self {
        let mut harness = Self::new();
        // Preparing a session requires an existing parent, but does not write a
        // manifest. A unique name keeps this fixture independent of other tests.
        harness.state.project.catalog.project = Some(
            ProjectSession::create(
                std::env::temp_dir().join(format!(
                    "myth-runtime-ui-{}.myth-project.json",
                    uuid::Uuid::new_v4()
                )),
                ProjectDocument::new("Runtime UI test"),
            )
            .unwrap(),
        );
        harness
    }

    fn configure(&mut self) {
        let settings = ProjectRustSettings {
            manifest: "rust/Cargo.toml".into(),
            package: "test_project".into(),
            bin: "test_host".into(),
        };
        self.state.runtime.set_configuration(Some(&settings));
        self.state
            .project
            .catalog
            .project
            .as_mut()
            .unwrap()
            .document_mut()
            .rust = Some(settings);
    }

    fn frame(&mut self, events: Vec<Event>) -> UiOutput {
        let before = self.state.clone();
        let mut first = None;
        let rendered = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1800.0, 1100.0))),
                time: Some(f64::from(self.frame) / 60.0),
                focused: true,
                events,
                ..Default::default()
            },
            |root| {
                // Match the application's discard-pass handling: only one
                // state transition and action list is committed per input frame.
                let mut state = before.clone();
                let output = ui::draw(
                    root,
                    &mut state,
                    UiInput {
                        document: &self.document,
                        selection: Some("target"),
                        path: None,
                        dirty: false,
                        busy: self.busy,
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
        let (state, output) = first.unwrap();
        self.state = state;
        self.shapes = rendered.shapes;
        self.frame += 1;
        output
    }

    fn warm(&mut self) {
        for _ in 0..3 {
            assert!(self.frame(Vec::new()).actions.is_empty());
        }
    }

    fn text_positions(&self, text: &str) -> Vec<Pos2> {
        self.shapes
            .iter()
            .filter_map(|shape| {
                text_rect(&shape.shape, text)
                    .filter(|rect| shape.clip_rect.contains(rect.center()))
                    .map(|rect| rect.center())
            })
            .collect()
    }

    fn has_text(&self, text: &str) -> bool {
        !self.text_positions(text).is_empty()
    }

    fn click_text(&mut self, text: &str) -> Vec<UiAction> {
        let positions = self.text_positions(text);
        assert_eq!(positions.len(), 1, "expected one visible widget: {text}");
        let position = positions[0];
        let mut actions = self
            .frame(vec![Event::PointerMoved(position), pointer(position, true)])
            .actions;
        actions.extend(self.frame(vec![pointer(position, false)]).actions);
        actions
    }

    fn replace_text(&mut self, old: &str, new: &str) {
        assert!(self.click_text(old).is_empty());
        let modifiers = Modifiers {
            ctrl: true,
            command: true,
            ..Default::default()
        };
        let output = self.frame(vec![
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
        ]);
        assert!(
            output.actions.is_empty(),
            "typing must only change the draft"
        );
        self.warm();
    }

    fn open_settings(&mut self) {
        assert_runtime(&self.click_text("Run settings"), RuntimeCommand::Configure);
        assert!(!self.state.runtime.settings_open);
        // Configure is applied by the app after the UI frame, not during draw.
        self.state.runtime.settings_open = true;
        self.warm();
        assert!(self.has_text("Project Rust host"));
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
        egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_rect(shape, needle)),
        _ => None,
    }
}

fn assert_runtime(actions: &[UiAction], expected: RuntimeCommand) {
    assert_eq!(actions.len(), 1, "expected only {expected:?}: {actions:?}");
    let UiAction::Runtime(actual) = &actions[0] else {
        panic!("expected project command {expected:?}, got {actions:?}");
    };
    assert_eq!(
        std::mem::discriminant(actual),
        std::mem::discriminant(&expected)
    );
}

#[test]
fn standalone_scene_has_viewport_preview_and_explicit_run_configuration() {
    let mut harness = Harness::new();
    let original = harness.document.clone();
    let defaults = harness.state.runtime.configuration().unwrap();
    harness.warm();
    assert!(harness.has_text("Viewport preview"));
    assert!(harness.has_text("Run settings"));
    assert!(!harness.has_text("Play project"));
    assert!(matches!(
        harness.click_text("Viewport preview").as_slice(),
        [UiAction::PlayStop]
    ));
    harness.playing = true;
    harness.warm();
    assert!(harness.has_text("Stop viewport"));
    assert!(!harness.has_text("Stop project"));
    assert!(matches!(
        harness.click_text("Stop viewport").as_slice(),
        [UiAction::PlayStop]
    ));
    harness.playing = false;
    harness.warm();
    harness.open_settings();
    assert!(harness.has_text("Create or open a project first."));
    for button in [
        "Create Rust project template",
        "Apply build configuration",
        "Build / refresh behaviors",
    ] {
        assert!(harness.click_text(button).is_empty());
    }
    assert!(!harness.state.runtime.configured);
    assert_eq!(harness.state.runtime.configuration().unwrap(), defaults);
    assert_eq!(harness.document, original);
}

#[test]
fn configured_project_starts_the_host_and_can_cancel_a_busy_build() {
    let mut harness = Harness::with_project();
    harness.configure();
    let original = harness.state.project.catalog.project.clone().unwrap();
    harness.warm();
    assert!(harness.has_text("Viewport preview"));
    assert_runtime(&harness.click_text("Play project"), RuntimeCommand::Play);
    assert!(!harness.state.runtime.running);
    assert!(!harness.state.runtime.building);
    harness.state.runtime.building = true;
    harness.state.runtime.status = "Building project host".into();
    harness.busy = true;
    harness.warm();
    assert!(harness.has_text("Building project host"));
    assert!(!harness.has_text("Play project"));
    assert!(!harness.has_text("Pause project"));
    assert!(harness.click_text("Viewport preview").is_empty());
    assert_runtime(&harness.click_text("Stop project"), RuntimeCommand::Stop);
    assert_eq!(
        harness
            .state
            .project
            .catalog
            .project
            .as_ref()
            .unwrap()
            .document(),
        original.document()
    );
}

#[test]
fn running_project_pause_step_resume_and_stop_have_distinct_commands() {
    let mut harness = Harness::with_project();
    harness.configure();
    harness.state.runtime.running = true;
    harness.state.runtime.status = "Project running".into();
    harness.warm();
    assert!(harness.has_text("Viewport preview"));
    assert!(harness.has_text("Stop project"));
    assert!(!harness.has_text("Stop viewport"));
    assert!(!harness.has_text("Play project"));
    assert!(harness.click_text("Step project").is_empty());
    assert_runtime(&harness.click_text("Pause project"), RuntimeCommand::Pause);
    assert!(
        !harness.state.runtime.paused,
        "wait for the host's response"
    );
    harness.state.runtime.paused = true;
    harness.warm();
    assert!(!harness.has_text("Pause project"));
    assert_runtime(&harness.click_text("Step project"), RuntimeCommand::Step);
    assert_runtime(
        &harness.click_text("Resume project"),
        RuntimeCommand::Resume,
    );
    harness.busy = true;
    harness.warm();
    assert_runtime(&harness.click_text("Stop project"), RuntimeCommand::Stop);
}

#[test]
fn run_settings_keep_defaults_as_a_draft_until_explicit_apply() {
    let mut harness = Harness::with_project();
    let original = harness.state.project.catalog.project.clone().unwrap();
    let defaults = harness.state.runtime.configuration().unwrap();
    harness.warm();
    harness.open_settings();
    assert!(harness.has_text("Cargo manifest, relative to project directory"));
    assert!(harness.has_text("Package"));
    assert!(harness.has_text("Binary"));
    assert!(harness.click_text("Build / refresh behaviors").is_empty());
    assert_eq!(harness.state.runtime.configuration().unwrap(), defaults);
    assert!(!harness.state.runtime.configured);
    harness.replace_text("code/Cargo.toml", "game/Cargo.toml");
    let edited = harness.state.runtime.configuration().unwrap();
    assert_eq!(edited.manifest, std::path::Path::new("game/Cargo.toml"));
    assert_eq!(edited.package, defaults.package);
    assert_eq!(edited.bin, defaults.bin);
    assert!(!harness.state.runtime.configured);
    assert_runtime(
        &harness.click_text("Apply build configuration"),
        RuntimeCommand::ApplyConfiguration,
    );
    assert_eq!(
        harness
            .state
            .project
            .catalog
            .project
            .as_ref()
            .unwrap()
            .document(),
        original.document(),
        "drawing and editing fields must not write project settings"
    );
    // Reflect the app's successful Apply; rebuilding is still a separate action.
    harness.state.runtime.set_configuration(Some(&edited));
    harness.warm();
    assert_runtime(
        &harness.click_text("Build / refresh behaviors"),
        RuntimeCommand::Build,
    );
}

#[test]
fn opening_existing_run_settings_preserves_custom_configuration() {
    let mut harness = Harness::with_project();
    harness.configure();
    let configured = harness.state.runtime.configuration().unwrap();
    harness.warm();
    harness.open_settings();
    assert!(harness.has_text("rust/Cargo.toml"));
    assert!(harness.has_text("test_project"));
    assert!(harness.has_text("test_host"));
    harness.warm();
    assert_eq!(harness.state.runtime.configuration().unwrap(), configured);
    assert_eq!(
        harness
            .state
            .project
            .catalog
            .project
            .as_ref()
            .unwrap()
            .document()
            .rust,
        Some(configured.clone())
    );
    assert_runtime(
        &harness.click_text("Create Rust project template"),
        RuntimeCommand::Initialize,
    );
    // While a process runs, settings remain inspectable but cannot be applied.
    harness.state.runtime.running = true;
    harness.warm();
    assert!(harness.click_text("Apply build configuration").is_empty());
    assert!(
        harness
            .click_text("Create Rust project template")
            .is_empty()
    );
    assert_eq!(harness.state.runtime.configuration().unwrap(), configured);
}
