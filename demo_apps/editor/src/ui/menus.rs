//! Application menus and preview transport controls.

use super::state::DockTab;
use super::state::InspectorTab;
use super::state::UiAction;
use super::state::UiInput;
use super::state::UiState;
use super::widgets::ACCENT;
use super::widgets::MUTED;
use crate::animation::preview::PreviewCommand;
use crate::project::panel::ProjectCommand;
use crate::scene::session::AddKind;
use crate::ui::display_name;
use egui::RichText;
use egui::Ui;
use std::path::Path;

pub(super) fn menu_item(
    ui: &mut Ui,
    label: &str,
    shortcut: &str,
    action: UiAction,
    actions: &mut Vec<UiAction>,
) {
    if ui
        .add(egui::Button::new(label).shortcut_text(shortcut))
        .clicked()
    {
        actions.push(action);
        ui.close();
    }
}

pub(super) fn menu_bar(
    ui: &mut Ui,
    state: &mut UiState,
    input: &UiInput<'_>,
    actions: &mut Vec<UiAction>,
) {
    egui::MenuBar::new().ui(ui, |ui| {
        ui.label(RichText::new("MYTH").strong().size(16.0).color(ACCENT));
        ui.add_space(8.0);
        ui.add_enabled_ui(!input.busy && !input.playing, |ui| {
            ui.menu_button("File", |ui| {
                menu_item(
                    ui,
                    "Projects...",
                    "",
                    UiAction::ProjectManager(crate::project::manager::ManagerCommand::Show),
                    actions,
                );
                for (label, command) in [
                    (
                        "New project...",
                        crate::project::catalog::CatalogCommand::NewProject,
                    ),
                    (
                        "Open project folder...",
                        crate::project::catalog::CatalogCommand::OpenProject,
                    ),
                    (
                        "Save project",
                        crate::project::catalog::CatalogCommand::SaveProject,
                    ),
                    (
                        "Close project",
                        crate::project::catalog::CatalogCommand::CloseProject,
                    ),
                ] {
                    menu_item(
                        ui,
                        label,
                        "",
                        UiAction::Project(ProjectCommand::Catalog(command)),
                        actions,
                    );
                }
                ui.menu_button("Create demo project", |ui| {
                    for template in crate::demo_support::scenes::ShowcaseProject::ALL {
                        menu_item(
                            ui,
                            template.label(),
                            "",
                            UiAction::Project(ProjectCommand::Catalog(
                                crate::project::catalog::CatalogCommand::CreateShowcase(template),
                            )),
                            actions,
                        );
                    }
                });
                ui.separator();
                menu_item(ui, "New scene", "Ctrl+N", UiAction::New, actions);
                menu_item(ui, "New empty scene", "", UiAction::NewEmpty, actions);
                ui.menu_button("New showcase scene", |ui| {
                    for template in crate::demo_support::scenes::ShowcaseProject::ALL {
                        ui.menu_button(template.label(), |ui| {
                            for &preset in template.presets() {
                                menu_item(
                                    ui,
                                    preset
                                        .label()
                                        .split_once(" / ")
                                        .map_or(preset.label(), |(_, name)| name),
                                    "",
                                    UiAction::NewShowcase(preset),
                                    actions,
                                );
                            }
                        });
                    }
                });
                menu_item(ui, "Open scene...", "Ctrl+O", UiAction::Open, actions);
                menu_item(
                    ui,
                    "Choose asset folder...",
                    "",
                    UiAction::Project(ProjectCommand::ChooseRoot),
                    actions,
                );
                menu_item(
                    ui,
                    "Recovery snapshots...",
                    "",
                    UiAction::Project(ProjectCommand::ShowRecovery),
                    actions,
                );
                ui.separator();
                menu_item(ui, "Save", "Ctrl+S", UiAction::Save, actions);
                menu_item(
                    ui,
                    "Save scene to new location...",
                    "Ctrl+Shift+S",
                    UiAction::SaveAs,
                    actions,
                );
                menu_item(ui, "Apply color LUT...", "", UiAction::ImportLut, actions);
                ui.separator();
                if ui.button("Import asset…").clicked() {
                    state.asset_library.begin_import(
                        crate::assets::library::LibraryKind::Model,
                        myth_scene_io::TextureColorSpace::Srgb,
                        None,
                        None,
                    );
                    state.dock = DockTab::Library;
                    ui.close();
                }
                ui.menu_button("Import to asset library", |ui| {
                    menu_item(
                        ui,
                        "Model (glTF / GLB)...",
                        "",
                        UiAction::ImportGltf,
                        actions,
                    );
                    menu_item(
                        ui,
                        "3D Gaussian...",
                        "",
                        UiAction::ImportGaussian(
                            crate::assets::gaussian::import::GaussianImportFormat::Auto,
                        ),
                        actions,
                    );
                    menu_item(
                        ui,
                        "Texture...",
                        "",
                        UiAction::ImportTexture {
                            hdr: false,
                            environment: false,
                        },
                        actions,
                    );
                    menu_item(
                        ui,
                        "HDR environment...",
                        "",
                        UiAction::ImportTexture {
                            hdr: true,
                            environment: true,
                        },
                        actions,
                    );
                });
            });
            ui.menu_button("Edit", |ui| {
                ui.add_enabled_ui(input.can_undo, |ui| {
                    menu_item(ui, "Undo", "Ctrl+Z", UiAction::Undo, actions);
                });
                ui.add_enabled_ui(input.can_redo, |ui| {
                    menu_item(ui, "Redo", "Ctrl+Shift+Z", UiAction::Redo, actions);
                });
                ui.separator();
                ui.add_enabled_ui(input.selection.is_some(), |ui| {
                    menu_item(ui, "Duplicate", "Ctrl+D", UiAction::Duplicate, actions);
                    menu_item(ui, "Delete", "Delete", UiAction::Delete, actions);
                });
            });
            ui.menu_button("Add", |ui| add_menu(ui, actions));
        });
        ui.menu_button("Window", |ui| {
            for (label, tab) in [
                ("Project Resources", DockTab::Assets),
                ("Asset Library", DockTab::Library),
                ("Project Tools", DockTab::Project),
                ("Materials", DockTab::Materials),
                ("Terrain", DockTab::Terrain),
                ("Animation", DockTab::Animation),
                ("Previs", DockTab::Previs),
                ("Log", DockTab::Log),
                ("Scene assistant", DockTab::Agent),
            ] {
                if ui.selectable_label(state.dock == tab, label).clicked() {
                    state.dock = tab;
                    ui.close();
                }
            }
            if ui
                .selectable_label(
                    state.dock == DockTab::Animation && state.animation_sequence,
                    "Animation sequences",
                )
                .clicked()
            {
                state.dock = DockTab::Animation;
                state.animation_sequence = true;
                ui.close();
            }
            ui.separator();
            for (label, tab) in [
                ("Object Inspector", InspectorTab::Object),
                ("Asset Inspector", InspectorTab::Asset),
                ("Material Inspector", InspectorTab::Material),
                ("SceneLogic", InspectorTab::Logic),
                ("Keyframes", InspectorTab::Keyframes),
                ("Environment", InspectorTab::Environment),
                ("Scene rendering", InspectorTab::Rendering),
            ] {
                if ui.selectable_label(state.inspector == tab, label).clicked() {
                    state.inspector = tab;
                    ui.close();
                }
            }
        });
        ui.separator();
        scene_transport(ui, state, input, actions);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let title = input
                .path
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .unwrap_or("Untitled scene");
            ui.label(
                RichText::new(format!(
                    "{}{}",
                    display_name::short_name(title),
                    if input.dirty { " *" } else { "" }
                ))
                .color(MUTED),
            )
            .on_hover_text(
                input
                    .path
                    .map_or_else(|| title.to_owned(), |path| path.display().to_string()),
            );
            if let Some(project) = &state.project.catalog.project {
                ui.weak("/");
                ui.label(display_name::short_name(&project.document().name))
                    .on_hover_text(&project.document().name);
            }
        });
    });
}

pub(super) fn add_menu(ui: &mut Ui, actions: &mut Vec<UiAction>) {
    for (label, kind) in [
        ("Empty node", AddKind::Empty),
        ("Box", AddKind::Box),
        ("Sphere", AddKind::Sphere),
        ("Plane", AddKind::Plane),
        ("Camera", AddKind::Camera),
        ("Directional light", AddKind::DirectionalLight),
        ("Point light", AddKind::PointLight),
        ("Spot light", AddKind::SpotLight),
        ("Rectangle light", AddKind::RectAreaLight),
    ] {
        menu_item(ui, label, "", UiAction::Add(kind), actions);
    }
}

pub(super) fn scene_transport(
    ui: &mut Ui,
    state: &UiState,
    input: &UiInput<'_>,
    actions: &mut Vec<UiAction>,
) {
    use crate::project::runtime::RuntimeCommand;
    let external = state.runtime.running || state.runtime.building;
    if (state.runtime.configured || external)
        && ui.add_enabled(!input.busy || external, egui::Button::new(if external { "Stop project" } else { "Play project" }))
            .on_hover_text("Build the project Rust host and run the current scene snapshot in a separate window.").clicked() {
            actions.push(UiAction::Runtime(if external { RuntimeCommand::Stop } else { RuntimeCommand::Play }));
    }
    if ui.add_enabled(!input.busy, egui::Button::new(if input.playing { "Stop viewport" } else { "Viewport preview" }))
        .on_hover_text("Quick preview of animation and editor-registered behaviors. Project Rust behaviors require Play project.").clicked() {
        actions.push(UiAction::PlayStop);
    }
    if ui.small_button("Run settings").clicked() {
        actions.push(UiAction::Runtime(RuntimeCommand::Configure));
    }
    if state.runtime.running {
        if ui
            .button(if state.runtime.paused {
                "Resume project"
            } else {
                "Pause project"
            })
            .clicked()
        {
            actions.push(UiAction::Runtime(if state.runtime.paused {
                RuntimeCommand::Resume
            } else {
                RuntimeCommand::Pause
            }));
        }
        if ui
            .add_enabled(state.runtime.paused, egui::Button::new("Step project"))
            .clicked()
        {
            actions.push(UiAction::Runtime(RuntimeCommand::Step));
        }
    }
    if let Some(preview) = input.preview {
        if ui
            .add_enabled(
                !input.busy,
                egui::Button::new(if preview.paused { "Resume" } else { "Pause" }),
            )
            .clicked()
        {
            actions.push(UiAction::Preview(if preview.paused {
                PreviewCommand::Resume
            } else {
                PreviewCommand::Pause
            }));
        }
        if ui
            .add_enabled(!input.busy && preview.paused, egui::Button::new("Step"))
            .clicked()
        {
            actions.push(UiAction::Preview(PreviewCommand::Step));
        }
    }
    ui.colored_label(
        ACCENT,
        if external {
            &state.runtime.status
        } else if state.material_preview.is_some() {
            "Material preview"
        } else if input.playing {
            if input.preview.is_some_and(|preview| preview.paused) {
                "Paused"
            } else {
                "Playing"
            }
        } else if state.pose.is_some() {
            "Animation pose"
        } else {
            "Editing"
        },
    );
    if state.material_preview.is_some()
        && ui
            .add_enabled(!input.busy, egui::Button::new("Back to scene"))
            .clicked()
    {
        actions.push(UiAction::CloseMaterialPreview);
    }
}
