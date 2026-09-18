//! Asset provenance and selection are shared by the dock and its inspector.

use super::{InspectorTab, UiAction, UiInput, UiState};
use crate::assets::library::local::LibrarySource;
use crate::assets::library::panel::{self, LibraryCommand};
use crate::assets::workspace::{self, AssetSelection, ProjectPage};
use crate::project::panel::ProjectCommand;

pub(super) fn project_resources(
    ui: &mut egui::Ui,
    state: &mut UiState,
    input: &UiInput<'_>,
    editable: bool,
    actions: &mut Vec<UiAction>,
) {
    ui.horizontal_wrapped(|ui| {
        for (page, label) in [
            (ProjectPage::Assets, "Assets"),
            (ProjectPage::Scenes, "Scenes"),
            (ProjectPage::Files, "Source files"),
            (ProjectPage::SceneResources, "Current scene resources"),
        ] {
            ui.selectable_value(&mut state.asset_workspace.page, page, label);
        }
    });
    ui.separator();
    let before = state.asset_workspace.selected.clone();
    match state.asset_workspace.page {
        ProjectPage::Assets => {
            if state.asset_library.source != LibrarySource::Project {
                if state.asset_library.has_pending_changes() {
                    ui.weak("Apply or discard the library metadata draft before browsing project assets.");
                    if ui.button("Return to Asset Library").clicked() {
                        state.dock = super::state::DockTab::Library;
                    }
                } else {
                    actions.push(UiAction::AssetLibrary(LibraryCommand::SelectSource(
                        LibrarySource::Project,
                    )));
                    ui.weak("Opening project assets…");
                }
                return;
            }
            let material = state
                .selected_asset
                .as_deref()
                .filter(|id| {
                    matches!(
                        input.document.assets.get(*id),
                        Some(myth_scene_io::AssetDocument::Material(_))
                    )
                })
                .or_else(|| {
                    input
                        .selection
                        .and_then(|id| input.document.nodes.iter().find(|node| node.id == id))
                        .and_then(|node| node.mesh.as_ref())
                        .map(|mesh| mesh.material.as_str())
                });
            actions.extend(
                panel::draw_browser(
                    ui,
                    &mut state.asset_library,
                    &mut state.asset_workspace,
                    editable,
                    material,
                )
                .into_iter()
                .map(UiAction::AssetLibrary),
            );
        }
        ProjectPage::Scenes => {
            egui::ScrollArea::vertical()
                .id_salt("workspace_scene_catalog")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    actions.extend(
                        crate::project::catalog::draw(ui, &mut state.project.catalog, editable)
                            .into_iter()
                            .map(|command| UiAction::Project(ProjectCommand::Catalog(command))),
                    );
                });
        }
        ProjectPage::Files => {
            ui.weak("Source files are not reusable project assets until imported. Managed payloads are hidden by default.");
            if let Some(path) = workspace::draw_files(
                ui,
                &mut state.asset_workspace,
                state.project.index.as_deref(),
            ) {
                actions.push(UiAction::Project(ProjectCommand::OpenScene(path)));
            }
        }
        ProjectPage::SceneResources => {
            ui.weak(
                "Resources used by the current scene. Select a resource to inspect or edit it.",
            );
            actions.extend(
                crate::assets::browser::draw_scene_resources(
                    ui,
                    &mut state.content,
                    input.document,
                    &state.project,
                    editable,
                )
                .into_iter()
                .map(UiAction::Content),
            );
        }
    }
    if state.asset_workspace.selected != before {
        if state.asset_library.has_pending_changes()
            && state.asset_workspace.page == ProjectPage::Files
        {
            state.asset_workspace.selected = before;
            state.asset_library.notice = Some(
                "Apply or discard the asset metadata draft before selecting another asset.".into(),
            );
        } else {
            state.inspector = InspectorTab::Asset;
        }
    }
}

pub(super) fn asset_library(
    ui: &mut egui::Ui,
    state: &mut UiState,
    input: &UiInput<'_>,
    editable: bool,
    actions: &mut Vec<UiAction>,
) {
    actions.extend(
        panel::draw_sources(ui, &mut state.asset_library)
            .into_iter()
            .map(UiAction::AssetLibrary),
    );
    ui.separator();
    if state.asset_library.source == LibrarySource::Builtin {
        if ui
            .add_enabled(
                editable && !state.asset_library.busy && !state.asset_library.has_pending_changes(),
                egui::Button::new("Import asset…"),
            )
            .clicked()
        {
            let environment = state.asset_library.environment_target;
            state.asset_library.begin_import(
                if environment.is_some() {
                    crate::assets::library::LibraryKind::Environment
                } else {
                    crate::assets::library::LibraryKind::Model
                },
                myth_scene_io::TextureColorSpace::Srgb,
                None,
                environment,
            );
        }
        if state.asset_library.environment_target.is_some() {
            ui.weak("No built-in environment maps. Choose Project or a local library, or import an environment.");
        } else {
            builtin_library(ui, state);
        }
    } else {
        let before = state.asset_workspace.selected.clone();
        let material = state
            .selected_asset
            .as_deref()
            .filter(|id| {
                matches!(
                    input.document.assets.get(*id),
                    Some(myth_scene_io::AssetDocument::Material(_))
                )
            })
            .or_else(|| {
                input
                    .selection
                    .and_then(|id| input.document.nodes.iter().find(|node| node.id == id))
                    .and_then(|node| node.mesh.as_ref())
                    .map(|mesh| mesh.material.as_str())
            });
        actions.extend(
            panel::draw_browser(
                ui,
                &mut state.asset_library,
                &mut state.asset_workspace,
                editable,
                material,
            )
            .into_iter()
            .map(UiAction::AssetLibrary),
        );
        if state.asset_workspace.selected != before {
            state.inspector = InspectorTab::Asset;
        }
    }
}

pub(super) fn builtin_library(ui: &mut egui::Ui, state: &mut UiState) {
    ui.add_enabled_ui(!state.asset_library.has_pending_changes(), |ui| {
        if workspace::draw_builtin(ui, &mut state.asset_workspace) {
            state.inspector = InspectorTab::Asset;
        }
    });
    if state.asset_library.has_pending_changes() {
        ui.weak("Apply or discard the asset metadata draft before selecting another asset.");
    }
}

pub(super) fn inspector(
    ui: &mut egui::Ui,
    state: &mut UiState,
    input: &UiInput<'_>,
    editable: bool,
    actions: &mut Vec<UiAction>,
) {
    let selection_key = state
        .asset_workspace
        .selected
        .as_ref()
        .map(AssetSelection::key);
    if state.asset_workspace.preview.key != selection_key {
        state.asset_workspace.preview.texture = None;
        state.asset_workspace.preview.status = None;
        state.asset_workspace.preview.failed = false;
        state.asset_workspace.preview.motion_time = 0.0;
        state.asset_workspace.preview.motion_duration = 0.0;
        state.asset_workspace.preview.seek = None;
    }
    match state.asset_workspace.selected.clone() {
        Some(AssetSelection::Project { ref id, .. } | AssetSelection::Local { ref id, .. }) => {
            let expected_source = match state.asset_workspace.selected.as_ref() {
                Some(AssetSelection::Local { library, .. }) => {
                    LibrarySource::Local(library.clone())
                }
                _ => LibrarySource::Project,
            };
            if state
                .asset_library
                .selected_entry()
                .is_none_or(|entry| entry.id != *id)
                || state.asset_library.source != expected_source
            {
                ui.weak("Select an asset in its library to inspect it.");
                return;
            }
            ui.weak(match expected_source {
                LibrarySource::Local(_) => "Local library asset",
                _ => "Project asset",
            });
            workspace::preview_widget(ui, &mut state.asset_workspace.preview);
            ui.separator();
            actions.extend(
                panel::draw_inspector(ui, &mut state.asset_library, editable)
                    .into_iter()
                    .map(UiAction::AssetLibrary),
            );
        }
        Some(AssetSelection::Builtin(kind)) => {
            ui.heading(kind.label());
            ui.weak(format!("Built-in / {}", kind.category().label()));
            workspace::preview_widget(ui, &mut state.asset_workspace.preview);
            ui.label(kind.description());
            let [width, height, depth] = kind.dimensions();
            ui.label(format!(
                "Size: {width:.2} × {height:.2} × {depth:.2} m (W × H × D)"
            ));
            ui.weak("Local dimensions before scaling. +Y is up; front faces −Z.");
            ui.weak(kind.tags().join(" · "));
            if ui
                .add_enabled(editable, egui::Button::new("Add to scene"))
                .clicked()
            {
                actions.push(UiAction::Previs(
                    crate::previs::panel::PrevisAction::AddProxy(kind),
                ));
            }
            ui.weak("Creates editable objects. Each instance can be changed independently.");
        }
        Some(AssetSelection::Character(id)) => {
            character_inspector(ui, state, &id, editable, actions);
        }
        Some(AssetSelection::Motion(id)) => {
            motion_inspector(ui, state, input, &id, editable, actions);
        }
        Some(AssetSelection::File(path)) => {
            ui.heading(path.file_name().unwrap_or_default().to_string_lossy());
            ui.weak("Project source file");
            ui.add(egui::Label::new(path.display().to_string()).wrap());
            if let Some(asset) = state
                .project
                .index
                .as_ref()
                .and_then(|index| index.assets.iter().find(|asset| asset.path == path))
            {
                use crate::assets::library::LibraryKind as Target;
                use crate::project::assets::ProjectAssetKind as Source;

                ui.label(format!(
                    "{} · {:.1} KiB",
                    asset.kind.label(),
                    asset.bytes as f64 / 1024.0
                ));
                if asset.kind == crate::project::assets::ProjectAssetKind::Scene
                    && ui
                        .add_enabled(editable, egui::Button::new("Open scene"))
                        .clicked()
                {
                    actions.push(UiAction::Project(ProjectCommand::OpenScene(path.clone())));
                }
                let kind = match asset.kind {
                    Source::Model => Some(Target::Model),
                    Source::Gaussian => Some(Target::Gaussian),
                    Source::Image => Some(Target::Texture),
                    Source::Environment => Some(Target::Environment),
                    _ => None,
                };
                if let Some(kind) = kind {
                    for (label, color_space) in [
                        ("Import to library…", myth_scene_io::TextureColorSpace::Srgb),
                        (
                            "Import as data texture (linear)",
                            myth_scene_io::TextureColorSpace::Linear,
                        ),
                    ] {
                        if color_space == myth_scene_io::TextureColorSpace::Linear
                            && kind != Target::Texture
                        {
                            continue;
                        }
                        if ui
                            .add_enabled(
                                editable && !state.asset_library.has_pending_changes(),
                                egui::Button::new(label),
                            )
                            .clicked()
                        {
                            state.asset_library.begin_import(
                                kind,
                                color_space,
                                Some(path.clone()),
                                None,
                            );
                            state.dock = super::state::DockTab::Library;
                        }
                    }
                }
            }
            ui.weak("Use Import in Project Resources / Assets to copy a source and its dependencies into the reusable project library.");
        }
        None => {
            ui.weak("Select an asset in Project Resources or Asset Library. Scene objects keep their own Object inspector.");
        }
    }
}

pub(super) fn drop_asset(
    selection: &AssetSelection,
    state: &UiState,
    input: &UiInput<'_>,
) -> Option<UiAction> {
    match selection {
        AssetSelection::Project { id, revision } | AssetSelection::Local { id, revision, .. } => {
            use crate::assets::library::LibraryKind;
            let source = match selection {
                AssetSelection::Local { library, .. } => LibrarySource::Local(library.clone()),
                _ => LibrarySource::Project,
            };
            let catalog = if source == LibrarySource::Project {
                state.asset_library.project_catalog.as_ref().or_else(|| {
                    (state.asset_library.source == source)
                        .then_some(state.asset_library.catalog.as_ref())
                        .flatten()
                })?
            } else if state.asset_library.source == source {
                state.asset_library.catalog.as_ref()?
            } else {
                return None;
            };
            let entry = catalog.entries.get(id)?;
            if entry.revision != *revision {
                return None;
            }
            let command = match entry.kind {
                LibraryKind::Model | LibraryKind::Gaussian => LibraryCommand::Use {
                    source,
                    id: id.clone(),
                    revision: revision.clone(),
                },
                LibraryKind::Material => {
                    let node = input.selection.and_then(|id| {
                        input
                            .document
                            .nodes
                            .iter()
                            .find(|node| node.id == id && node.mesh.is_some())
                    })?;
                    LibraryCommand::ApplyToSelected {
                        source,
                        id: id.clone(),
                        revision: revision.clone(),
                        node: node.id.clone(),
                    }
                }
                _ => return None,
            };
            Some(UiAction::AssetLibrary(command))
        }
        AssetSelection::Builtin(kind) => Some(UiAction::Previs(
            crate::previs::panel::PrevisAction::AddProxy(*kind),
        )),
        AssetSelection::Character(id) => Some(UiAction::Character(
            crate::assets::characters::CharacterCommand::Add {
                character_id: id.clone(),
                motion_id: None,
            },
        )),
        AssetSelection::Motion(id) => input.selection.map(|target| {
            UiAction::Character(crate::assets::characters::CharacterCommand::ApplyMotion {
                target: target.into(),
                motion_id: id.clone(),
            })
        }),
        AssetSelection::File(_) => None,
    }
}

fn character_inspector(
    ui: &mut egui::Ui,
    state: &mut UiState,
    id: &str,
    editable: bool,
    actions: &mut Vec<UiAction>,
) {
    use crate::assets::characters::{self, CharacterCommand};
    let Some(character) = characters::character(id) else {
        ui.weak("This character is no longer in the built-in catalog.");
        return;
    };
    ui.heading(&character.name);
    ui.weak("Built-in / Characters");
    workspace::preview_widget(ui, &mut state.asset_workspace.preview);
    ui.label(&character.description);
    let [minimum, maximum] = character.bounds;
    ui.label(format!(
        "Size: {:.2} × {:.2} × {:.2} m (W × H × D)",
        maximum[0] - minimum[0],
        maximum[1] - minimum[1],
        maximum[2] - minimum[2],
    ));
    ui.weak("+Y is up; the character faces +Z before rotation.");
    ui.weak(character.tags.join(" · "));
    if ui
        .add_enabled(editable, egui::Button::new("Add character to scene"))
        .clicked()
    {
        actions.push(UiAction::Character(CharacterCommand::Add {
            character_id: character.id.clone(),
            motion_id: None,
        }));
    }
    if ui.button("Browse motions").clicked() {
        state.asset_workspace.builtin_page = workspace::BuiltinPage::Motions;
        state.asset_workspace.motion_character = Some(character.id.clone());
        state.asset_workspace.search.clear();
        state.dock = super::DockTab::Library;
    }
    ui.weak(
        "Each character is an independent scene instance. Choose a motion to preview or apply it.",
    );
}

fn motion_inspector(
    ui: &mut egui::Ui,
    state: &mut UiState,
    input: &UiInput<'_>,
    id: &str,
    editable: bool,
    actions: &mut Vec<UiAction>,
) {
    use crate::assets::characters::{self, CharacterCommand};
    let Some(motion) = characters::motion(id) else {
        ui.weak("This motion is no longer in the built-in catalog.");
        return;
    };
    ui.heading(&motion.name);
    ui.weak(format!("Built-in / Motions / {}", motion.category));
    ui.weak("Preview: Mannequin F");
    workspace::preview_widget(ui, &mut state.asset_workspace.preview);
    ui.horizontal_wrapped(|ui| {
        if ui
            .button(if state.asset_workspace.preview.playing {
                "Pause preview"
            } else {
                "Play preview"
            })
            .clicked()
        {
            state.asset_workspace.preview.playing = !state.asset_workspace.preview.playing;
            if !state.asset_workspace.preview.playing
                && std::mem::take(&mut state.asset_workspace.preview.restart)
            {
                // Explicit pause while loading wins over the automatic reset
                // requested by selecting a new or cached motion.
                state.asset_workspace.preview.seek = Some(0.0);
            }
        }
        if ui.button("Restart preview").clicked() {
            state.asset_workspace.preview.restart = true;
        }
    });
    let preview = &mut state.asset_workspace.preview;
    let duration = if preview.motion_duration > 0.0 {
        preview.motion_duration
    } else {
        motion.duration_seconds
    };
    if ui
        .add_enabled(
            preview.texture.is_some(),
            egui::Slider::new(&mut preview.motion_time, 0.0..=duration)
                .text("Time")
                .suffix(" s")
                .max_decimals(2),
        )
        .changed()
    {
        preview.seek = Some(preview.motion_time);
        preview.playing = false;
    }
    ui.label(&motion.description);
    ui.label(format!(
        "{:.2} seconds · {} · {}",
        motion.duration_seconds,
        if motion.root_motion {
            "Root motion"
        } else {
            "In place"
        },
        if motion.default_loop {
            "Loop"
        } else {
            "Play once"
        },
    ));
    if motion.root_motion {
        let [x, y, z] = motion.root_displacement;
        ui.label(format!("Root displacement: ({x:.2}, {y:.2}, {z:.2}) m"));
        ui.weak("Uses the clip's authored root movement. Movement resets on repeat; it does not drive collision or accumulate across loops.");
    }
    ui.weak(motion.tags.join(" · "));
    ui.separator();
    let target_name = input.selection.map(|target| {
        input
            .document
            .nodes
            .iter()
            .find(|node| node.id == target)
            .and_then(|node| node.name.as_deref())
            .unwrap_or(target)
    });
    if let Some(name) = target_name {
        ui.horizontal(|ui| {
            ui.label("Selected:");
            super::display_name::label(ui, name);
        });
    }
    if ui
        .add_enabled(
            editable && input.selection.is_some(),
            egui::Button::new("Apply to selected character"),
        )
        .on_hover_text(
            "Select a character created from this library, or one of its children in the scene hierarchy.",
        )
        .clicked()
        && let Some(target) = input.selection
    {
        actions.push(UiAction::Character(CharacterCommand::ApplyMotion {
            target: target.into(),
            motion_id: motion.id.clone(),
        }));
    }
    ui.weak("Activates this action for the selected character. Other actions remain available in Animation; other characters keep their own playback.");
    ui.separator();
    ui.label("New character");
    let catalog = characters::catalog();
    if state
        .asset_workspace
        .motion_character
        .as_deref()
        .and_then(characters::character)
        .is_none()
    {
        state.asset_workspace.motion_character =
            catalog.characters.first().map(|entry| entry.id.clone());
    }
    let selected_name = state
        .asset_workspace
        .motion_character
        .as_deref()
        .and_then(characters::character)
        .map_or("Choose a character", |entry| entry.name.as_str());
    super::display_name::combo_box(ui, "motion_character", selected_name, |ui| {
        for character in &catalog.characters {
            super::display_name::selectable_value(
                ui,
                &mut state.asset_workspace.motion_character,
                Some(character.id.clone()),
                &character.id,
                &character.name,
            );
        }
    });
    if ui
        .add_enabled(
            editable && state.asset_workspace.motion_character.is_some(),
            egui::Button::new("Create character with motion"),
        )
        .clicked()
        && let Some(character_id) = state.asset_workspace.motion_character.clone()
    {
        actions.push(UiAction::Character(CharacterCommand::Add {
            character_id,
            motion_id: Some(motion.id.clone()),
        }));
    }
    ui.collapsing("Source details", |ui| {
        ui.label(format!("Pack: {}", motion.pack));
        super::display_name::label(ui, &motion.source_name);
        super::display_name::label(ui, &motion.id);
    });
}
