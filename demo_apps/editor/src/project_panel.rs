//! Project browsing and recovery UI; filesystem work runs in the frontend tasks.
use std::path::PathBuf;
use std::sync::Arc;

use egui::{Color32, Ui};

use crate::display_name::{compact_name, short_name};
use crate::project_assets::{DependencyStatus, ProjectAssetKind, ProjectIndex, SceneDependency};
use crate::recovery::RecoverySnapshot;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProjectView {
    #[default]
    Files,
    Dependencies,
    Recovery,
}

#[derive(Clone, Debug)]
// Independent task flags, a user preference and a filter are not one state machine.
#[allow(clippy::struct_excessive_bools)]
pub struct ProjectUiState {
    pub root: PathBuf,
    pub index: Option<Arc<ProjectIndex>>,
    pub dependencies: Arc<Vec<SceneDependency>>,
    pub recoveries: Arc<Vec<RecoverySnapshot>>,
    pub scanning: bool,
    pub saving_recovery: bool,
    pub auto_recovery: bool,
    pub view: ProjectView,
    pub notice: Option<String>,
    search: String,
    problems_only: bool,
}

impl Default for ProjectUiState {
    fn default() -> Self {
        Self {
            root: PathBuf::new(),
            index: None,
            dependencies: Arc::new(Vec::new()),
            recoveries: Arc::new(Vec::new()),
            scanning: false,
            saving_recovery: false,
            auto_recovery: true,
            view: ProjectView::Files,
            notice: None,
            search: String::new(),
            problems_only: false,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ProjectCommand {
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
}

pub fn draw(ui: &mut Ui, state: &mut ProjectUiState, editable: bool) -> Vec<ProjectCommand> {
    let mut commands = Vec::new();
    ui.horizontal_wrapped(|ui| {
        ui.strong("PROJECT");
        let root = state.root.display().to_string();
        ui.label(compact_name(&root, 48)).on_hover_text(root);
        if ui.button("Choose folder...").clicked() {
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
    });
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut state.view, ProjectView::Files, "Files");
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
        ui.selectable_value(
            &mut state.view,
            ProjectView::Recovery,
            format!("Recovery ({})", state.recoveries.len()),
        );
        if state.view != ProjectView::Recovery {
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
                                ui.weak(format!(
                                    "{} · {} KiB",
                                    asset.kind.label(),
                                    asset.bytes / 1024
                                ));
                            })
                        });
                    }
                });
        }
        ProjectView::Dependencies => {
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
                                if ui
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
                            })
                        });
                    }
                });
        }
        ProjectView::Recovery => {
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut state.auto_recovery, "Automatic snapshots (60 s)");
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
