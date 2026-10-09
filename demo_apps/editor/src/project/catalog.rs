//! Project and scene catalog controls. Filesystem changes belong to the host.

use egui::{Button, Color32, Ui};
use myth_project::{ProjectId, ProjectSession, SceneId};

use crate::ui::display_name::compact_name;
use crate::ui::display_name::short_name;

#[derive(Clone, Debug)]
pub enum CatalogCommand {
    NewProject,
    OpenProject,
    SaveProject,
    CloseProject,
    CreateShowcase(crate::demo_support::scenes::ShowcaseProject),
    OpenScene(SceneId),
    NewScene,
    AddScene,
    DuplicateScene,
    RemoveScene(SceneId),
    RenameScene(SceneId, String),
    SetStartup(SceneId),
    RenameProject(String),
}

#[derive(Clone, Debug, Default)]
pub struct CatalogUiState {
    pub project: Option<ProjectSession>,
    pub active_scene: Option<SceneId>,
    project_id: Option<ProjectId>,
    selected: Option<SceneId>,
    project_name: String,
    project_name_source: String,
    scene_name: String,
    scene_name_source: Option<(SceneId, String)>,
}

pub fn draw(ui: &mut Ui, state: &mut CatalogUiState, editable: bool) -> Vec<CatalogCommand> {
    let mut commands = Vec::new();
    ui.horizontal_wrapped(|ui| {
        for (label, command) in [
            ("New project...", CatalogCommand::NewProject),
            ("Open project folder...", CatalogCommand::OpenProject),
        ] {
            if ui.add_enabled(editable, Button::new(label)).clicked() {
                commands.push(command);
            }
        }
        ui.add_enabled_ui(editable, |ui| {
            ui.menu_button("Create demo project", |ui| {
                for template in crate::demo_support::scenes::ShowcaseProject::ALL {
                    if ui.button(template.label()).clicked() {
                        commands.push(CatalogCommand::CreateShowcase(template));
                        ui.close();
                    }
                }
            });
        });
    });

    let Some(project) = state.project.clone() else {
        state.project_id = None;
        state.selected = None;
        state.scene_name_source = None;
        ui.separator();
        ui.strong("Standalone scene");
        ui.weak("Create or open a project to organize scenes and choose a startup scene.");
        ui.weak("Standalone scene files can still be opened and saved from the File menu.");
        return commands;
    };
    let document = project.document();
    if state.project_id != Some(document.project_id) {
        state.project_id = Some(document.project_id);
        state.selected = state.active_scene;
        state.project_name_source.clear();
        state.scene_name_source = None;
    }
    if state.project_name_source != document.name {
        state.project_name.clone_from(&document.name);
        state.project_name_source.clone_from(&document.name);
    }
    if !document
        .scenes
        .iter()
        .any(|scene| Some(scene.id) == state.selected)
    {
        state.selected = state
            .active_scene
            .filter(|id| document.scenes.iter().any(|scene| scene.id == *id))
            .or_else(|| document.scenes.first().map(|scene| scene.id));
    }

    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.strong(short_name(&document.name))
            .on_hover_text(&document.name);
        if project.is_dirty() {
            ui.colored_label(Color32::from_rgb(237, 177, 99), "Unsaved project");
        }
        if ui
            .add_enabled(editable, Button::new("Save project"))
            .clicked()
        {
            commands.push(CatalogCommand::SaveProject);
        }
        if ui
            .add_enabled(editable, Button::new("Close project"))
            .clicked()
        {
            commands.push(CatalogCommand::CloseProject);
        }
    });
    let project_root = project.root().display().to_string();
    ui.add(egui::Label::new(compact_name(&project_root, 70)).truncate())
        .on_hover_text(format!(
            "Project folder: {project_root}\nManifest: {}",
            project.path().display()
        ));
    egui::CollapsingHeader::new("Project name").show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled(
                editable,
                egui::TextEdit::singleline(&mut state.project_name).desired_width(200.0),
            );
            let name = state.project_name.trim();
            if ui
                .add_enabled(
                    editable && !name.is_empty() && name != document.name,
                    Button::new("Apply name"),
                )
                .clicked()
            {
                commands.push(CatalogCommand::RenameProject(name.into()));
            }
        });
    });

    ui.horizontal_wrapped(|ui| {
        ui.strong(format!("Scenes ({})", document.scenes.len()));
        for (label, command) in [
            ("New scene...", CatalogCommand::NewScene),
            ("Add existing...", CatalogCommand::AddScene),
        ] {
            if ui.add_enabled(editable, Button::new(label)).clicked() {
                commands.push(command);
            }
        }
        if ui
            .add_enabled(
                editable
                    && state
                        .active_scene
                        .is_some_and(|id| document.scenes.iter().any(|scene| scene.id == id)),
                Button::new("Duplicate active..."),
            )
            .on_hover_text("Save a copy of the active scene with a new scene identity.")
            .clicked()
        {
            commands.push(CatalogCommand::DuplicateScene);
        }
    });
    if document.scenes.is_empty() {
        ui.weak("This project has no scenes. Create a scene or add an existing scene file.");
    } else {
        egui::ScrollArea::vertical()
            .id_salt("project-scene-catalog")
            .max_height(160.0)
            .show(ui, |ui| {
                for scene in &document.scenes {
                    ui.push_id(scene.id, |ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(
                                    state.selected == Some(scene.id),
                                    short_name(&scene.name),
                                )
                                .on_hover_text(format!(
                                    "{}\n{}\nScene ID: {}",
                                    scene.name,
                                    scene.path.display(),
                                    scene.id
                                ))
                                .clicked()
                            {
                                state.selected = Some(scene.id);
                            }
                            if state.active_scene == Some(scene.id) {
                                ui.colored_label(Color32::from_rgb(113, 189, 175), "Active");
                            }
                            if document.startup_scene == Some(scene.id) {
                                ui.weak("Startup");
                            }
                        });
                    });
                }
            });
    }

    if let Some(scene) = document
        .scenes
        .iter()
        .find(|scene| Some(scene.id) == state.selected)
    {
        let source = (scene.id, scene.name.clone());
        if state.scene_name_source.as_ref() != Some(&source) {
            state.scene_name.clone_from(&scene.name);
            state.scene_name_source = Some(source);
        }
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    editable && state.active_scene != Some(scene.id),
                    Button::new("Open scene"),
                )
                .clicked()
            {
                commands.push(CatalogCommand::OpenScene(scene.id));
            }
            if ui
                .add_enabled(
                    editable && document.startup_scene != Some(scene.id),
                    Button::new("Set startup"),
                )
                .clicked()
            {
                commands.push(CatalogCommand::SetStartup(scene.id));
            }
            if ui
                .add_enabled(editable, Button::new("Remove from project"))
                .on_hover_text(
                    "Remove this catalog entry. The scene file and its resources stay on disk.",
                )
                .clicked()
            {
                commands.push(CatalogCommand::RemoveScene(scene.id));
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Scene name");
            ui.add_enabled(
                editable,
                egui::TextEdit::singleline(&mut state.scene_name).desired_width(180.0),
            );
            let name = state.scene_name.trim();
            if ui
                .add_enabled(
                    editable && !name.is_empty() && name != scene.name,
                    Button::new("Apply name"),
                )
                .clicked()
            {
                commands.push(CatalogCommand::RenameScene(scene.id, name.into()));
            }
        });
        ui.weak("Names label catalog entries. Removing an entry does not delete its files.");
    }
    commands
}

#[cfg(test)]
mod tests {
    use egui::{Event, Key, Modifiers, PointerButton, Pos2};
    use myth_project::{ProjectDocument, ProjectScene};

    use super::*;

    struct CatalogHarness {
        context: egui::Context,
        state: CatalogUiState,
        frame: u32,
        shapes: Vec<egui::epaint::ClippedShape>,
        root: std::path::PathBuf,
    }

    impl CatalogHarness {
        fn new() -> Self {
            let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/editor-catalog-ui")
                .join(uuid::Uuid::new_v4().to_string());
            std::fs::create_dir_all(&root).unwrap();
            let mut document = ProjectDocument::new("Lighting");
            document.scenes = vec![
                ProjectScene::new("Cinematic", "cinematic.mythscene"),
                ProjectScene::new("Studio", "studio.mythscene"),
            ];
            let first = document.scenes[0].id;
            document.startup_scene = Some(first);
            let project =
                ProjectSession::create(root.join("lighting.myth-project.json"), document).unwrap();
            let mut harness = Self {
                context: egui::Context::default(),
                state: CatalogUiState {
                    project: Some(project),
                    active_scene: Some(first),
                    ..Default::default()
                },
                frame: 0,
                shapes: Vec::new(),
                root,
            };
            for _ in 0..3 {
                assert!(harness.frame(true, Vec::new()).is_empty());
            }
            harness
        }

        fn frame(&mut self, editable: bool, events: Vec<Event>) -> Vec<CatalogCommand> {
            self.frame += 1;
            let before = self.state.clone();
            let mut first = None;
            let output = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        Pos2::ZERO,
                        egui::vec2(900.0, 900.0),
                    )),
                    time: Some(f64::from(self.frame) / 60.0),
                    focused: true,
                    events,
                    ..Default::default()
                },
                |ui| {
                    // Match the app's handling of egui layout discard passes.
                    let mut candidate = before.clone();
                    let commands = draw(ui, &mut candidate, editable);
                    if first.is_none() {
                        first = Some((candidate, commands));
                    }
                },
            );
            let (state, commands) = first.unwrap();
            self.state = state;
            self.shapes = output.shapes;
            commands
        }

        fn positions(&self, text: &str) -> Vec<Pos2> {
            fn collect(shape: &egui::Shape, text: &str, points: &mut Vec<Pos2>) {
                match shape {
                    egui::Shape::Text(value) if value.galley.job.text == text => {
                        points.push(value.pos + value.galley.rect.center().to_vec2());
                    }
                    egui::Shape::Vec(shapes) => {
                        for shape in shapes {
                            collect(shape, text, points);
                        }
                    }
                    _ => {}
                }
            }
            let mut positions = Vec::new();
            for clipped in &self.shapes {
                let mut points = Vec::new();
                collect(&clipped.shape, text, &mut points);
                positions.extend(
                    points
                        .into_iter()
                        .filter(|p| clipped.clip_rect.contains(*p)),
                );
            }
            assert!(!positions.is_empty(), "missing visible catalog text {text}");
            positions
        }

        fn click_at(&mut self, position: Pos2, editable: bool) -> Vec<CatalogCommand> {
            let mut commands = Vec::new();
            for pressed in [true, false] {
                commands.extend(self.frame(
                    editable,
                    vec![
                        Event::PointerMoved(position),
                        Event::PointerButton {
                            pos: position,
                            button: PointerButton::Primary,
                            pressed,
                            modifiers: Modifiers::NONE,
                        },
                    ],
                ));
            }
            commands.extend(self.frame(editable, Vec::new()));
            commands
        }

        fn click(&mut self, text: &str, editable: bool) -> Vec<CatalogCommand> {
            self.click_at(self.positions(text)[0], editable)
        }
    }

    impl Drop for CatalogHarness {
        fn drop(&mut self) {
            // The fixture creates no scene or manifest files. Removing only
            // its empty unique directory also detects unexpected UI writes.
            std::fs::remove_dir(&self.root).unwrap();
        }
    }

    #[test]
    fn catalog_selection_dispatches_target_identity_without_mutating_the_project() {
        let mut harness = CatalogHarness::new();
        let original = harness.state.project.as_ref().unwrap().document().clone();
        let second = original.scenes[1].id;
        assert!(harness.click("Studio", true).is_empty());
        assert_eq!(harness.state.selected, Some(second));
        assert_eq!(harness.state.active_scene, original.startup_scene);
        assert!(matches!(
            harness.click("Open scene", true).as_slice(),
            [CatalogCommand::OpenScene(id)] if *id == second
        ));
        assert!(matches!(
            harness.click("Set startup", true).as_slice(),
            [CatalogCommand::SetStartup(id)] if *id == second
        ));
        assert!(matches!(
            harness.click("Duplicate active...", true).as_slice(),
            [CatalogCommand::DuplicateScene]
        ));
        assert!(matches!(
            harness.click("Remove from project", true).as_slice(),
            [CatalogCommand::RemoveScene(id)] if *id == second
        ));
        assert_eq!(
            harness.state.project.as_ref().unwrap().document(),
            &original
        );
        assert_eq!(harness.state.active_scene, original.startup_scene);
    }

    #[test]
    fn catalog_name_input_is_a_draft_until_apply_dispatches_the_full_name() {
        let mut harness = CatalogHarness::new();
        assert!(harness.click("Studio", true).is_empty());
        let positions = harness.positions("Studio");
        assert_eq!(positions.len(), 2, "catalog label and editable scene name");
        assert!(harness.click_at(positions[1], true).is_empty());
        let modifiers = Modifiers {
            ctrl: true,
            command: true,
            ..Modifiers::NONE
        };
        let full_name = "Studio camera take with a descriptive name longer than the display budget";
        assert!(
            harness
                .frame(
                    true,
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
                        Event::Text(full_name.into()),
                    ],
                )
                .is_empty()
        );
        assert_eq!(harness.state.scene_name, full_name);
        let second = harness.state.selected.unwrap();
        assert!(matches!(
            harness.click("Apply name", true).as_slice(),
            [CatalogCommand::RenameScene(id, name)] if *id == second && name == full_name
        ));
        assert_eq!(
            harness
                .state
                .project
                .as_ref()
                .unwrap()
                .document()
                .scene(second)
                .unwrap()
                .name,
            "Studio"
        );
    }

    #[test]
    fn busy_catalog_blocks_file_and_scene_commands_but_allows_inspection() {
        let mut harness = CatalogHarness::new();
        assert!(harness.frame(false, Vec::new()).is_empty());
        assert!(harness.click("Studio", false).is_empty());
        assert_ne!(harness.state.selected, harness.state.active_scene);
        for label in [
            "New project...",
            "Open project folder...",
            "Save project",
            "Close project",
            "New scene...",
            "Add existing...",
            "Duplicate active...",
            "Open scene",
            "Set startup",
            "Remove from project",
        ] {
            assert!(
                harness.click(label, false).is_empty(),
                "dispatched {label} while busy"
            );
        }
    }
}
