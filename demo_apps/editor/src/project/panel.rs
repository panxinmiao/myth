//! Project browsing and recovery UI; filesystem work runs in the frontend tasks.
use std::path::PathBuf;
use std::sync::Arc;

use egui::{Color32, Ui};

use crate::assets::reimport::ImportSummary;
use crate::project::assets::DependencyStatus;
use crate::project::assets::ProjectAssetKind;
use crate::project::assets::ProjectIndex;
use crate::project::assets::SceneDependency;
use crate::scene::recovery::RecoverySnapshot;
use crate::ui::display_name::compact_name;
use crate::ui::display_name::short_name;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProjectView {
    Scenes,
    #[default]
    Files,
    Dependencies,
    Imports,
    Recovery,
}

#[derive(Clone, Debug)]
// Independent task flags, a user preference and a filter are not one state machine.
#[allow(clippy::struct_excessive_bools)]
pub struct ProjectUiState {
    pub catalog: crate::project::catalog::CatalogUiState,
    pub root: PathBuf,
    pub index: Option<Arc<ProjectIndex>>,
    pub dependencies: Arc<Vec<SceneDependency>>,
    pub recoveries: Arc<Vec<RecoverySnapshot>>,
    pub imports: Arc<Vec<ImportSummary>>,
    pub source_changes: Arc<Vec<crate::project::source_watch::SourceChange>>,
    pub scanning: bool,
    pub saving_recovery: bool,
    pub auto_recovery: bool,
    pub recovery_keep: usize,
    pub reviewing: bool,
    pub view: ProjectView,
    pub notice: Option<String>,
    search: String,
    problems_only: bool,
}

impl Default for ProjectUiState {
    fn default() -> Self {
        Self {
            catalog: crate::project::catalog::CatalogUiState::default(),
            root: PathBuf::new(),
            index: None,
            dependencies: Arc::new(Vec::new()),
            recoveries: Arc::new(Vec::new()),
            imports: Arc::new(Vec::new()),
            source_changes: Arc::new(Vec::new()),
            scanning: false,
            saving_recovery: false,
            auto_recovery: true,
            recovery_keep: 20,
            reviewing: false,
            view: ProjectView::Files,
            notice: None,
            search: String::new(),
            problems_only: false,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ProjectCommand {
    Catalog(crate::project::catalog::CatalogCommand),
    ShowRecovery,
    ChooseRoot,
    Refresh,
    OpenScene(PathBuf),
    Import {
        path: PathBuf,
        kind: ProjectAssetKind,
    },
    ReloadResources,
    Relink(String),
    CreateRecovery,
    Restore(Box<RecoverySnapshot>),
    PlanCleanup,
    PlanDelete(Box<RecoverySnapshot>),
    PlanReimport(String),
    RelinkImport(String),
}

pub fn draw(ui: &mut Ui, state: &mut ProjectUiState, editable: bool) -> Vec<ProjectCommand> {
    draw_inner(ui, state, editable, false)
}

/// Diagnostics live separately from everyday resource and scene browsing.
pub fn draw_tools(ui: &mut Ui, state: &mut ProjectUiState, editable: bool) -> Vec<ProjectCommand> {
    if matches!(state.view, ProjectView::Files | ProjectView::Scenes) {
        state.view = ProjectView::Dependencies;
    }
    draw_inner(ui, state, editable, true)
}

fn draw_inner(
    ui: &mut Ui,
    state: &mut ProjectUiState,
    editable: bool,
    tools_only: bool,
) -> Vec<ProjectCommand> {
    let mut commands = Vec::new();
    ui.horizontal_wrapped(|ui| {
        ui.strong("PROJECT");
        let root = state.root.display().to_string();
        ui.label(compact_name(&root, 48)).on_hover_text(root);
        if ui
            .add_enabled(
                state.catalog.project.is_none(),
                egui::Button::new("Choose asset folder..."),
            )
            .clicked()
        {
            commands.push(ProjectCommand::ChooseRoot);
        }
        if ui
            .add_enabled(!state.scanning, egui::Button::new("Refresh"))
            .clicked()
        {
            commands.push(ProjectCommand::Refresh);
        }
        if state.scanning {
            ui.spinner();
        }
        if !state.source_changes.is_empty()
            && ui
                .button(format!("{} changed sources", state.source_changes.len()))
                .clicked()
        {
            state.view = ProjectView::Dependencies;
        }
    });
    ui.horizontal_wrapped(|ui| {
        if !tools_only {
            ui.selectable_value(&mut state.view, ProjectView::Scenes, "Scenes");
            ui.selectable_value(&mut state.view, ProjectView::Files, "Files");
        }
        let missing = state
            .dependencies
            .iter()
            .filter(|dep| dep.status != DependencyStatus::Available)
            .count();
        ui.selectable_value(
            &mut state.view,
            ProjectView::Dependencies,
            format!("Dependencies ({missing} issues)"),
        );
        ui.selectable_value(&mut state.view, ProjectView::Imports, "Model imports");
        ui.selectable_value(
            &mut state.view,
            ProjectView::Recovery,
            format!("Recovery ({})", state.recoveries.len()),
        );
        if matches!(state.view, ProjectView::Files | ProjectView::Dependencies) {
            ui.add(
                egui::TextEdit::singleline(&mut state.search)
                    .desired_width(180.0)
                    .hint_text("Filter name or path"),
            );
        }
    });
    if let Some(notice) = &state.notice {
        ui.add(egui::Label::new(notice).truncate())
            .on_hover_text(notice);
    }
    let query = state.search.to_lowercase();
    match state.view {
        ProjectView::Scenes => {
            egui::ScrollArea::vertical()
                .id_salt("project-scenes-panel")
                .show(ui, |ui| {
                    commands.extend(
                        crate::project::catalog::draw(ui, &mut state.catalog, editable)
                            .into_iter()
                            .map(ProjectCommand::Catalog),
                    );
                });
        }
        ProjectView::Files => {
            let Some(index) = &state.index else {
                ui.weak("Choose a project folder or refresh to list resources.");
                return commands;
            };
            ui.weak(format!(
                "{} resources · {} skipped links{} · {} scan errors",
                index.assets.len(),
                index.skipped_links,
                if index.truncated {
                    " · scan limit reached; choose a smaller folder"
                } else {
                    ""
                },
                index.errors.len()
            ));
            let rows: Vec<_> = index
                .assets
                .iter()
                .filter(|asset| {
                    asset
                        .relative_path
                        .to_string_lossy()
                        .to_lowercase()
                        .contains(&query)
                })
                .collect();
            egui::ScrollArea::vertical()
                .id_salt("project_files")
                .show_rows(ui, 29.0, rows.len(), |ui, range| {
                    for row in range {
                        let asset = rows[row];
                        ui.push_id(&asset.path, |ui| {
                            ui.horizontal(|ui| {
                                let label = if asset.kind == ProjectAssetKind::Scene {
                                    "Open"
                                } else {
                                    "Import"
                                };
                                let can_import = matches!(
                                    asset.kind,
                                    ProjectAssetKind::Scene
                                        | ProjectAssetKind::Model
                                        | ProjectAssetKind::Image
                                        | ProjectAssetKind::Environment
                                        | ProjectAssetKind::Lut
                                        | ProjectAssetKind::Gaussian
                                        | ProjectAssetKind::Terrain
                                        | ProjectAssetKind::TerrainSource
                                );
                                if ui
                                    .add_enabled(editable && can_import, egui::Button::new(label))
                                    .clicked()
                                {
                                    commands.push(if asset.kind == ProjectAssetKind::Scene {
                                        ProjectCommand::OpenScene(asset.path.clone())
                                    } else {
                                        ProjectCommand::Import {
                                            path: asset.path.clone(),
                                            kind: asset.kind,
                                        }
                                    });
                                }
                                let full = asset.relative_path.to_string_lossy();
                                ui.label(compact_name(&full, 56))
                                    .on_hover_text(asset.path.display().to_string());
                                let kind_label = ui.weak(format!(
                                    "{} · {} KiB",
                                    asset.kind.label(),
                                    asset.bytes / 1024
                                ));
                                if asset.kind == ProjectAssetKind::Lut {
                                    kind_label.on_hover_text("3D color-grading LUT. Project discovery recognizes .cube anywhere and .bin directly inside luts directories. File → Import LUT also supports binary LUTs at other paths.");
                                }
                            })
                        });
                    }
                });
        }
        ProjectView::Dependencies => {
            if !state.source_changes.is_empty() {
                ui.colored_label(Color32::from_rgb(237, 177, 99), "Source files changed. Reload resources or review model imports to update the scene.");
            }
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut state.problems_only, "Issues only");
                if ui.add_enabled(editable, egui::Button::new("Reload referenced resources")).on_hover_text("Read referenced files again while keeping authored nodes, animation and material overrides. Changed model hierarchy is not merged.").clicked() {
                    commands.push(ProjectCommand::ReloadResources);
                }
            });
            let rows: Vec<_> = state
                .dependencies
                .iter()
                .filter(|dep| {
                    (!state.problems_only || dep.status != DependencyStatus::Available)
                        && dep.uri.to_lowercase().contains(&query)
                })
                .collect();
            egui::ScrollArea::vertical()
                .id_salt("project_dependencies")
                .show_rows(ui, 29.0, rows.len(), |ui, range| {
                    for row in range {
                        let dep = rows[row];
                        ui.push_id(&dep.uri, |ui| {
                            ui.horizontal(|ui| {
                                let saved_animation = dep.assets.iter().all(|id| id.starts_with("saved-animation:"));
                                if saved_animation {
                                    ui.weak("Saved animation").on_hover_text("Decoded curves are already in this session. Save to write their native animation files again.");
                                } else if ui
                                    .add_enabled(editable, egui::Button::new("Replace path..."))
                                    .clicked()
                                {
                                    commands.push(ProjectCommand::Relink(dep.uri.clone()));
                                }
                                let status = match dep.status {
                                    DependencyStatus::Available => "Available",
                                    DependencyStatus::Missing => "Missing",
                                    DependencyStatus::UnsupportedUri => "Remote / unverified",
                                    DependencyStatus::Inaccessible => "Inaccessible",
                                };
                                ui.colored_label(
                                    if dep.status == DependencyStatus::Available {
                                        Color32::from_rgb(113, 189, 175)
                                    } else {
                                        Color32::from_rgb(237, 177, 99)
                                    },
                                    status,
                                );
                                let details = format!(
                                    "{}\n{}\n{} references\n{}",
                                    dep.uri,
                                    dep.path.as_ref().map_or_else(String::new, |path| path
                                        .display()
                                        .to_string()),
                                    dep.assets.len(),
                                    dep.detail.as_deref().unwrap_or("")
                                );
                                ui.label(compact_name(&dep.uri, 48)).on_hover_text(details);
                                if let Some(change) = state
                                    .source_changes
                                    .iter()
                                    .find(|change| change.uri == dep.uri)
                                {
                                    ui.colored_label(Color32::from_rgb(237, 177, 99), "Changed")
                                        .on_hover_text(format!(
                                            "Before: {:?}\nNow: {:?}",
                                            change.before, change.after
                                        ));
                                }
                            })
                        });
                    }
                });
        }
        ProjectView::Imports => {
            ui.weak(
                "Compare a source model with its import baseline and preserve authored overrides.",
            );
            if state.imports.is_empty() {
                ui.label("No tracked model imports. Import a GLB / glTF to record a baseline.");
            }
            egui::ScrollArea::vertical()
                .id_salt("project_imports")
                .show(ui, |ui| {
                    for import in state.imports.iter() {
                        ui.push_id(&import.root, |ui| {
                            ui.horizontal(|ui| {
                                if ui
                                    .add_enabled(
                                        editable && import.unsupported_reason.is_none(),
                                        egui::Button::new("Review reimport..."),
                                    )
                                    .clicked()
                                {
                                    commands
                                        .push(ProjectCommand::PlanReimport(import.root.clone()));
                                }
                                if ui
                                    .add_enabled(editable, egui::Button::new("Repair source..."))
                                    .clicked()
                                {
                                    commands
                                        .push(ProjectCommand::RelinkImport(import.root.clone()));
                                }
                                let source = import.source.display().to_string();
                                ui.label(compact_name(&source, 48))
                                    .on_hover_text(format!("{source}\nRoot: {}", import.root));
                            });
                            if let Some(reason) = &import.unsupported_reason {
                                ui.add(egui::Label::new(reason).truncate())
                                    .on_hover_text(reason);
                            }
                        });
                    }
                });
        }
        ProjectView::Recovery => {
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled(
                    editable,
                    egui::Checkbox::new(&mut state.auto_recovery, "Automatic snapshots (60 s)"),
                );
                if ui
                    .add_enabled(
                        editable && !state.saving_recovery,
                        egui::Button::new("Snapshot now"),
                    )
                    .clicked()
                {
                    commands.push(ProjectCommand::CreateRecovery);
                }
                if state.saving_recovery {
                    ui.spinner();
                    ui.weak("Saving recovery snapshot...");
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Keep latest per saved scene");
                ui.add_enabled(editable, egui::DragValue::new(&mut state.recovery_keep).range(1..=1000));
                if ui
                    .add_enabled(
                        editable && !state.saving_recovery,
                        egui::Button::new("Review cleanup..."),
                    )
                    .on_hover_text("Review old snapshots before deleting. Unsaved scenes and resources still used by this session or its history are protected.")
                    .clicked()
                {
                    commands.push(ProjectCommand::PlanCleanup);
                }
                ui.weak("Settings are saved automatically.");
            });
            ui.weak("Snapshots contain applied authoring changes. Restore opens a dirty scene; Save updates the original file.");
            if state.recoveries.is_empty() {
                ui.weak("No recovery snapshots in this project.");
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis();
            egui::ScrollArea::vertical()
                .id_salt("project_recovery")
                .show_rows(ui, 29.0, state.recoveries.len(), |ui, range| {
                    for row in range {
                        let snapshot = &state.recoveries[row];
                        ui.push_id(&snapshot.directory, |ui| {
                            ui.horizontal(|ui| {
                                if ui
                                    .add_enabled(editable, egui::Button::new("Restore..."))
                                    .clicked()
                                {
                                    commands
                                        .push(ProjectCommand::Restore(Box::new(snapshot.clone())));
                                }
                                if ui
                                    .add_enabled(
                                        editable && !state.saving_recovery,
                                        egui::Button::new("Delete..."),
                                    )
                                    .clicked()
                                {
                                    commands.push(ProjectCommand::PlanDelete(Box::new(
                                        snapshot.clone(),
                                    )));
                                }
                                let name =
                                    snapshot.manifest.original_scene_path.as_ref().map_or_else(
                                        || "Untitled scene".into(),
                                        |path| path.display().to_string(),
                                    );
                                ui.label(short_name(&name)).on_hover_text(format!(
                                    "{name}\n{}",
                                    snapshot.directory.display()
                                ));
                                let minutes = now
                                    .saturating_sub(snapshot.manifest.saved_at_unix_ms.into())
                                    / 60_000;
                                ui.weak(if minutes < 1 {
                                    "Just now".into()
                                } else {
                                    format!("{minutes} min ago")
                                });
                            })
                        });
                    }
                });
        }
    }
    commands
}
