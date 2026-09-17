//! Asset provenance and selection are shared by the dock and its inspector.

use super::{InspectorTab, UiAction, UiInput, UiState};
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
    }
    match state.asset_workspace.selected.clone() {
        Some(AssetSelection::Project { ref id, .. }) => {
            if state
                .asset_library
                .selected_entry()
                .is_none_or(|entry| entry.id != *id)
            {
                ui.weak("Select an asset in Project Resources.");
                return;
            }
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
                use crate::assets::library::LibraryKind as Target;
                use crate::project::assets::ProjectAssetKind as Source;
                let kind = match asset.kind {
                    Source::Model => Some(Target::Model),
                    Source::Gaussian => Some(Target::Gaussian),
                    Source::Image => Some(Target::Texture),
                    Source::Environment => Some(Target::Environment),
                    _ => None,
                };
                if let Some(kind) = kind {
                    for (label, color_space) in [
                        ("Import to project", myth_scene_io::TextureColorSpace::Srgb),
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
                                editable && state.asset_library.root.is_some(),
                                egui::Button::new(label),
                            )
                            .clicked()
                        {
                            actions.push(UiAction::AssetLibrary(LibraryCommand::ImportPath {
                                path: path.clone(),
                                kind,
                                color_space,
                            }));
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
        AssetSelection::Project { id, revision } => {
            use crate::assets::library::LibraryKind;
            let entry = state.asset_library.catalog.as_ref()?.entries.get(id)?;
            let command = match entry.kind {
                LibraryKind::Model | LibraryKind::Gaussian => LibraryCommand::Use {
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
        AssetSelection::File(_) => None,
    }
}
