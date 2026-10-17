//! UI composition. Panels return document commands for the application to execute.

mod asset_workspace;
pub mod display_name;
mod fonts;
mod hierarchy;
mod inspector;
mod material_workbench;
mod menus;
pub mod render_settings;
pub mod review;
mod state;
mod widgets;

#[cfg(test)]
mod asset_workspace_tests;
#[cfg(test)]
mod tests;

pub use crate::viewport::interaction::{TransformMode, TransformSpace};
pub use state::{DockTab, InspectorTab, UiAction, UiInput, UiOutput, UiState};
pub use widgets::configure_style;

use self::hierarchy::hierarchy_panel;
use self::inspector::SceneSettingsSection;
use self::inspector::inspector;
use self::inspector::pose_inspector;
use self::inspector::scene_inspector;
use self::menus::menu_bar;
use self::widgets::ACCENT;
use self::widgets::asset_description;
use self::widgets::panel_heading;
use crate::animation::editor as animation_editor;
use crate::animation::editor::AnimationCommand;
use crate::animation::keyframes::editor as keyframe_editor;
use crate::animation::keyframes::editor::KeyframeCommand;
use crate::animation::workbench as animation_workbench;
use crate::animation::workbench::WorkbenchCommand;
use crate::assets::materials::editor as material_editor;
use crate::assets::materials::editor::MaterialCommand;
use crate::assets::materials::library as material_assets;
use crate::behavior::editor as logic_editor;
use crate::behavior::editor::LogicCommand;
use crate::project::panel as project_panel;
use crate::project::panel::ProjectView;
use crate::viewport::camera::CameraAspect;
use crate::viewport::camera::CameraView;
use egui::Color32;
use egui::Ui;
use myth_scene_io::AssetDocument;
use myth_scene_io::SceneDocument;

pub fn draw(root_ui: &mut Ui, state: &mut UiState, input: UiInput<'_>) -> UiOutput {
    let mut actions = Vec::new();
    state.asset_workspace.visible_assets.clear();
    state.asset_workspace.preview.requested = false;
    if let Some(crate::assets::workspace::AssetSelection::Project { id, revision }) =
        &mut state.asset_workspace.selected
        && let Some(catalog) = &state.asset_library.project_catalog
    {
        if let Some(entry) = catalog.entries.get(id) {
            revision.clone_from(&entry.revision);
        } else {
            state.asset_workspace.selected = None;
        }
    }
    // Legacy entry points now reveal the dock instead of opening overlapping browsers.
    if std::mem::take(&mut state.asset_library.open) {
        state.dock = DockTab::Assets;
        state.asset_workspace.page = crate::assets::workspace::ProjectPage::Assets;
    }
    if std::mem::take(&mut state.previs.library.open) {
        state
            .asset_library
            .select_source(crate::assets::library::local::LibrarySource::Builtin);
        state.dock = DockTab::Library;
    }
    actions.extend(
        crate::assets::library::panel::draw_import_dialog(
            root_ui.ctx(),
            &mut state.asset_library,
            !input.busy && !input.playing,
        )
        .into_iter()
        .map(UiAction::AssetLibrary),
    );
    let previous_inspector = state.inspector;
    let editable = !input.busy && !input.playing;
    let quick_editable = editable && state.pending_panels().is_empty();
    state.animation.revision = state.workbench.revision;
    state.animation.scene_transport_in_toolbar = true;
    if !state.animation.has_pending_changes() && !state.keyframes.has_pending_changes() {
        state.workbench.clear_selection_warning();
    }
    let freeze_panels = input.busy
        && !state
            .agent
            .proposal
            .as_ref()
            .is_some_and(|proposal| proposal.ready)
        && state
            .agent
            .animation_inspection
            .as_ref()
            .is_none_or(|inspection| inspection.loading);
    if !freeze_panels
        && let Some(selection) = state.pending_animation_selection.take()
        && selection.clip(input.document).is_some()
    {
        synchronize_animation(state, Some(selection), input.document);
    }
    let popup_was_open = egui::Popup::is_any_open(root_ui.ctx());
    // A structural command may already have selected an item in the candidate
    // document. Loading frames still display the old document; don't reconcile
    // pending selections or drafts until completion. A ready Agent candidate
    // already displays its new document: lock writes but retain inspection.
    let pending_panels = freeze_panels.then(|| {
        (
            state.animation.clone(),
            state.sequence.clone(),
            state.material.clone(),
            state.logic.clone(),
            state.keyframes.clone(),
            state.workbench.clone(),
        )
    });

    egui::Panel::top("editor_menu")
        .show_inside(root_ui, |ui| menu_bar(ui, state, &input, &mut actions));
    egui::Panel::bottom("editor_status").show_inside(root_ui, |ui| {
        let pending = state.pending_panels();
        if !pending.is_empty() {
            ui.colored_label(
                Color32::from_rgb(236, 191, 105),
                format!(
                    "Unapplied changes: {}. Apply or revert them in the panel.",
                    pending.join(", ")
                ),
            );
        }
        if let Some(error) = input.error {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(Color32::from_rgb(242, 157, 137), error);
                if ui.small_button("Dismiss").clicked() {
                    actions.push(UiAction::ClearError);
                }
            });
            ui.separator();
        }
        ui.horizontal(|ui| {
            if !state.project.recoveries.is_empty()
                && ui
                    .small_button(format!("Recovery ({})", state.project.recoveries.len()))
                    .clicked()
            {
                state.dock = DockTab::Project;
                state.project.view = ProjectView::Recovery;
            }
            if state.project.reviewing {
                ui.colored_label(ACCENT, "Review changes");
            } else if let Some(inspection) = &state.agent.animation_inspection {
                ui.colored_label(
                    ACCENT,
                    format!("Animation inspection · {:.3} s", inspection.time_seconds),
                );
                if inspection.loading {
                    ui.spinner();
                }
                if ui.small_button("Restore authored pose").clicked() {
                    actions.push(UiAction::Agent(
                        crate::agent::panel::AgentCommand::RestoreAnimationView,
                    ));
                }
            } else if state
                .agent
                .proposal
                .as_ref()
                .is_some_and(|proposal| proposal.ready)
            {
                ui.colored_label(ACCENT, "Candidate preview");
            } else if input.busy {
                ui.spinner();
                ui.label("Working...");
            } else if input.playing {
                ui.colored_label(
                    ACCENT,
                    if input.preview.is_some_and(|preview| preview.paused) {
                        "Preview paused"
                    } else {
                        "Preview running"
                    },
                );
            } else {
                ui.colored_label(ACCENT, "Ready");
            }
            ui.separator();
            ui.weak(if input.dirty {
                "Unsaved changes"
            } else {
                "No pending changes"
            });
            // Recovery discovery can insert a button earlier in this row.
            let counts_id = ui.make_persistent_id("editor_status_counts");
            ui.scope_builder(
                egui::UiBuilder::new()
                    .id(counts_id)
                    .layout(egui::Layout::right_to_left(egui::Align::Center)),
                |ui| {
                    ui.weak(format!(
                        "{} nodes  /  {} assets",
                        input.document.nodes.len(),
                        input.document.assets.len()
                    ));
                },
            );
        });
    });
    egui::Panel::right("editor_inspector")
        .resizable(true)
        .default_size(350.0)
        .size_range(280.0..=510.0)
        .show_inside(root_ui, |ui| {
            panel_heading(ui, "INSPECTOR");
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.inspector, InspectorTab::Object, "Object");
                ui.selectable_value(&mut state.inspector, InspectorTab::Asset, "Asset");
                ui.selectable_value(&mut state.inspector, InspectorTab::Material, "Material / Texture");
                ui.selectable_value(&mut state.inspector, InspectorTab::Logic, "SceneLogic");
                ui.selectable_value(&mut state.inspector, InspectorTab::Keyframes, "Keyframes");
                ui.selectable_value(&mut state.inspector, InspectorTab::Environment, "Environment");
                ui.selectable_value(&mut state.inspector, InspectorTab::Rendering, "Render");
            });
            ui.separator();
            if input.playing {
                ui.weak("Stop preview to edit the scene.");
            }
            egui::ScrollArea::vertical()
                .id_salt("inspector_scroll")
                .show(ui, |ui| {
                    ui.scope(|ui| {
                        match state.inspector {
                            InspectorTab::Asset => asset_workspace::inspector(ui, state, &input, editable, &mut actions),
                            InspectorTab::Environment | InspectorTab::Rendering => {
                                if state.inspector == InspectorTab::Rendering {
                                    ui.add_enabled_ui(!input.busy, |ui| {
                                        crate::viewport::settings::draw(ui, &mut state.editor_camera, input.document);
                                        crate::project::renderer_preferences::draw(ui, &mut state.renderer);
                                    });
                                    ui.separator();
                                }
                                let section = if state.inspector == InspectorTab::Environment {
                                    SceneSettingsSection::Environment
                                } else { SceneSettingsSection::Rendering };
                                ui.add_enabled_ui(quick_editable, |ui| {
                                    scene_inspector(ui, input.document, &mut actions, section);
                                });
                            }
                            InspectorTab::Object => {
                                let scope_editable = inspector::node_scope_notice(ui, &input, state.group_scope.as_deref(), &mut actions);
                                inspector::node_lock_notice(ui, &input, quick_editable && scope_editable, &mut actions);
                                ui.add_enabled_ui(quick_editable && scope_editable, |ui| {
                                    if let (Some(pose), Some(document)) = (&state.pose, &state.pose_document) {
                                        pose_inspector(ui, document, input.selection, pose, &mut actions);
                                    } else {
                                        inspector(ui, &input, &mut actions);
                                    }
                                });
                            },
                            InspectorTab::Material => {
                                if state.material_workbench.open {
                                    ui.weak("Material properties are open in the Material workbench.");
                                    if ui.button("Return to Inspector").clicked() {
                                        state.material_workbench.open = false;
                                    }
                                    return;
                                }
                                if let Some((id, asset)) = state.selected_asset.as_ref().and_then(|id| input.document.assets.get(id).map(|asset| (id, asset)))
                                    && !matches!(asset, AssetDocument::Material(_) | AssetDocument::Texture(_) | AssetDocument::SssProfile(_)) {
                                    let (kind, source) = asset_description(asset);
                                    ui.heading(kind);
                                    ui.label(id);
                                    ui.label(source);
                                    ui.weak("This resource is retained by Scene IO. Dedicated authoring tools will be added in a later milestone.");
                                    return;
                                }
                                let commands = material_editor::draw_with_permissions(ui, &mut state.material, input.document,
                                    input.selection, state.selected_asset.as_deref(), editable, quick_editable);
                                for command in commands {
                                    match command {
                                        MaterialCommand::ReplaceDocument {label,document} => actions.push(UiAction::ApplyDocument {label,document}),
                                        MaterialCommand::SelectAsset(id) => state.selected_asset = Some(id),
                                        MaterialCommand::ImportTexture {hdr} => actions.push(UiAction::ImportTexture {hdr,environment:false}),
                                        MaterialCommand::PreviewMaterial(id) => actions.push(UiAction::PreviewMaterial(id)),
                                    }
                                }
                            }
                            InspectorTab::Logic => {
                                for command in logic_editor::draw(ui, &mut state.logic, input.document, input.selection, editable) {
                                    actions.push(match command {
                                        LogicCommand::ReplaceDocument {label,document} => UiAction::ApplyDocument {label,document},
                                        LogicCommand::Select(id) => UiAction::Select(Some(id)),
                                        LogicCommand::CreateType => UiAction::BehaviorCode(crate::behavior::code_editor::BehaviorCodeCommand::New),
                                        LogicCommand::ProjectCode => UiAction::BehaviorCode(crate::behavior::code_editor::BehaviorCodeCommand::ProjectCode),
                                        LogicCommand::ViewSource(id) => UiAction::BehaviorCode(crate::behavior::code_editor::BehaviorCodeCommand::ViewType(id)),
                                    });
                                }
                            }
                            InspectorTab::Keyframes => {
                                let keyframes_editable = editable && !state.animation.has_pending_changes();
                                let before = state.keyframes.selection();
                                for command in keyframe_editor::draw(ui, &mut state.keyframes, input.document, input.selection, keyframes_editable) {
                                    actions.push(match command {
                                        KeyframeCommand::Apply {label,document} => UiAction::ApplyDocument {label,document},
                                        KeyframeCommand::Select(id) => UiAction::Select(Some(id)),
                                    });
                                }
                                if state.keyframes.selection() != before {
                                    let selection = state.keyframes.selection();
                                    synchronize_animation(state, selection, input.document);
                                }
                            }
                        }
                    });
                });
        });

    let authoring_dock = state.dock == DockTab::Animation
        && (state.animation_authoring || state.animation_sequence)
        && !input.playing;
    let maximized = state.dock == DockTab::Animation && state.animation_maximized;
    let available_height = root_ui.available_height();
    let maximum_height = (available_height - 150.0).max(120.0);
    let animation_dock = state.dock == DockTab::Animation;
    let assistant_dock = state.dock == DockTab::Agent;
    let previs_dock = state.dock == DockTab::Previs;
    let asset_dock = matches!(state.dock, DockTab::Assets | DockTab::Library);
    let panel_id = egui::Id::new((
        if authoring_dock {
            "editor_animation_authoring"
        } else if animation_dock {
            "editor_animation_playback"
        } else if assistant_dock {
            "editor_assistant"
        } else if previs_dock {
            "editor_previs"
        } else if asset_dock {
            "editor_asset_workspace"
        } else {
            "editor_assets"
        },
        state.animation_layout_generation,
        maximized,
    ));
    let mut dock_panel = egui::Panel::bottom(panel_id)
        .resizable(!maximized)
        .default_size(if assistant_dock {
            380.0
        } else if animation_dock || previs_dock || asset_dock {
            330.0
        } else {
            230.0
        })
        .size_range(120.0..=maximum_height);
    // Keep a compact viewport strip so its tools and editing/pose status remain visible.
    if maximized {
        dock_panel = dock_panel.exact_size((available_height - 88.0).max(120.0));
    }
    dock_panel.show_inside(root_ui, |ui| {
        // Retain the chosen dock height when a short asset list is shown;
        // switching to Animation must leave room for its transport row.
        ui.set_min_height(ui.available_height());
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut state.dock, DockTab::Assets, "Project Resources");
            ui.selectable_value(&mut state.dock, DockTab::Library, "Asset Library");
            ui.selectable_value(&mut state.dock, DockTab::Project, "Project Tools");
            ui.selectable_value(&mut state.dock, DockTab::Materials, "Materials");
            ui.selectable_value(&mut state.dock, DockTab::Terrain, "Terrain");
            ui.selectable_value(&mut state.dock, DockTab::Animation, "Animation");
            ui.selectable_value(&mut state.dock, DockTab::Previs, "Previs");
            ui.selectable_value(&mut state.dock, DockTab::Log, "Log");
            ui.selectable_value(&mut state.dock, DockTab::Agent, "Assistant");
            if state.dock == DockTab::Animation {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("Reset layout")
                        .on_hover_text("Restore the default animation panel height.")
                        .clicked()
                    {
                        state.animation_maximized = false;
                        state.animation_layout_generation =
                            state.animation_layout_generation.wrapping_add(1);
                    }
                    if ui
                        .small_button(if state.animation_maximized {
                            "Restore"
                        } else {
                            "Maximize"
                        })
                        .clicked()
                    {
                        state.animation_maximized = !state.animation_maximized;
                    }
                });
            }
        });
        ui.separator();
        match state.dock {
            DockTab::Terrain => actions.extend(
                crate::terrain::panel::draw(ui, &mut state.terrain, input.document, editable)
                    .into_iter()
                    .map(UiAction::Terrain),
            ),
            DockTab::Library => {
                asset_workspace::asset_library(ui, state, &input, editable, &mut actions);
            }
            DockTab::Previs => actions.extend(
                crate::previs::panel::draw(
                    ui,
                    &mut state.previs,
                    input.document,
                    editable,
                    input.busy,
                )
                .into_iter()
                .map(UiAction::Previs),
            ),
            DockTab::Agent => actions.extend(
                crate::agent::panel::draw(ui, &mut state.agent)
                    .into_iter()
                    .map(UiAction::Agent),
            ),
            DockTab::Project => {
                ui.add_enabled_ui(!input.busy, |ui| {
                    actions.extend(
                        project_panel::draw_tools(ui, &mut state.project, quick_editable)
                            .into_iter()
                            .map(UiAction::Project),
                    );
                });
            }
            DockTab::Assets => {
                asset_workspace::project_resources(ui, state, &input, editable, &mut actions);
            }
            DockTab::Animation => {
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut state.animation_sequence, false, "Clips");
                    ui.selectable_value(&mut state.animation_sequence, true, "Sequence");
                    // Share one wrapping toolbar so choosing the Sequence page
                    // does not take a track row away from the existing Clips UI.
                    if !state.animation_sequence {
                        if ui
                            .add_enabled_ui(!input.playing, |ui| {
                                ui.selectable_label(
                                    state.animation_authoring && !input.playing,
                                    "Authoring",
                                )
                            })
                            .inner
                            .clicked()
                        {
                            state.animation_authoring = true;
                        }
                        if ui
                            .selectable_label(
                                !state.animation_authoring || input.playing,
                                "Playback / startup",
                            )
                            .clicked()
                        {
                            state.animation_authoring = false;
                        }
                    }
                });
                if state.animation_sequence {
                    let other_draft = state
                        .pending_panels()
                        .iter()
                        .any(|panel| *panel != "Sequence");
                    actions.extend(
                        crate::animation::sequence_panel::draw(
                            ui,
                            &mut state.sequence,
                            input.document,
                            editable && !other_draft,
                            input.busy || other_draft,
                            input.playing,
                        )
                        .into_iter()
                        .map(UiAction::Sequence),
                    );
                } else if state.animation_authoring && !input.playing {
                    let before = state.workbench.selection();
                    let commands = animation_workbench::draw(
                        ui,
                        &mut state.workbench,
                        input.document,
                        input.selection,
                        state.pose.as_ref(),
                        quick_editable,
                    );
                    if state.workbench.selection() != before {
                        let selection = state.workbench.selection();
                        synchronize_animation(state, selection, input.document);
                    }
                    for command in commands {
                        if let WorkbenchCommand::Inspect(selection) = command {
                            if synchronize_animation(state, Some(selection), input.document) {
                                state.inspector = InspectorTab::Keyframes;
                            }
                        } else {
                            actions.push(UiAction::Workbench(command));
                        }
                    }
                } else {
                    let before = state.animation.selection();
                    let commands = animation_editor::draw(
                        ui,
                        &mut state.animation,
                        input.document,
                        input.selection,
                        input.preview,
                        editable && !state.keyframes.has_pending_changes(),
                    );
                    if state.animation.selection() != before {
                        let selection = state.animation.selection();
                        synchronize_animation(state, selection, input.document);
                    }
                    for command in commands {
                        if let AnimationCommand::Inspect(selection) = command {
                            if synchronize_animation(state, Some(selection), input.document) {
                                state.inspector = InspectorTab::Keyframes;
                            }
                            continue;
                        }
                        actions.push(match command {
                            AnimationCommand::ReplaceDocument { label, document } => {
                                UiAction::ApplyDocument { label, document }
                            }
                            AnimationCommand::Select(id) => UiAction::Select(Some(id)),
                            AnimationCommand::EditMorph { label, document } => {
                                UiAction::ReplaceDocument { label, document }
                            }
                            AnimationCommand::Preview(command) => UiAction::Preview(command),
                            AnimationCommand::Inspect(_) => unreachable!("handled above"),
                        });
                    }
                }
            }
            DockTab::Materials => {
                for command in material_assets::draw(
                    ui,
                    &mut state.material_assets,
                    input.document,
                    state.selected_asset.as_deref(),
                    input.selection,
                    quick_editable,
                ) {
                    match command {
                        MaterialCommand::ReplaceDocument { label, document } => {
                            actions.push(UiAction::ApplyDocument { label, document });
                        }
                        MaterialCommand::SelectAsset(id) => {
                            state.selected_asset = Some(id);
                            state.inspector = InspectorTab::Material;
                        }
                        MaterialCommand::ImportTexture { hdr } => {
                            actions.push(UiAction::ImportTexture {
                                hdr,
                                environment: false,
                            });
                        }
                        MaterialCommand::PreviewMaterial(id) => {
                            actions.push(UiAction::PreviewMaterial(id));
                        }
                    }
                }
            }
            DockTab::Log => {
                ui.horizontal(|ui| {
                    ui.weak("Editor operations and errors");
                    if ui.small_button("Clear").clicked() {
                        state.events.clear();
                    }
                });
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for event in &state.events {
                            ui.monospace(event);
                        }
                        if state.events.is_empty() {
                            ui.weak("No events recorded.");
                        }
                    });
            }
        }
    });
    egui::Panel::left("editor_hierarchy")
        .resizable(true)
        .default_size(245.0)
        .size_range(175.0..=440.0)
        .show_inside(root_ui, |ui| {
            hierarchy_panel(ui, state, &input, &mut actions);
        });
    let central = egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show_inside(root_ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            let camera_id = match &state.camera_view {
                CameraView::Editor => None,
                CameraView::ActiveScene => state.runtime_cameras.as_ref()
                    .map_or(input.document.active_camera.as_deref(), |runtime| runtime.active_camera.as_deref()),
                CameraView::Camera(id) => Some(id.as_str()),
            };
            let aspect = if state.material_preview.is_some() {
                    state.runtime_cameras.as_ref().map_or(Some(state.material_preview_aspect), |runtime|
                        runtime.active_camera.as_ref().and_then(|id| runtime.aspects.get(id)).copied())
                }
                else if state.camera_aspect == CameraAspect::Fixed {
                    camera_id.and_then(|id| state.runtime_cameras.as_ref().map_or_else(
                        || input.document.nodes.iter().find(|node| node.id == id)
                            .and_then(|node| node.camera.as_ref()).map(|camera| camera.aspect),
                        |runtime| runtime.aspects.get(id).copied()))
                } else { None };
            if let Some(content) = aspect.and_then(|aspect| crate::viewport::camera::camera_rect(rect, aspect)) {
                for bar in [
                    egui::Rect::from_min_max(rect.min, egui::pos2(rect.right(), content.top())),
                    egui::Rect::from_min_max(egui::pos2(rect.left(), content.bottom()), rect.max),
                    egui::Rect::from_min_max(egui::pos2(rect.left(), content.top()), egui::pos2(content.left(), content.bottom())),
                    egui::Rect::from_min_max(egui::pos2(content.right(), content.top()), egui::pos2(rect.right(), content.bottom())),
                ] { painter.rect_filled(bar, 0.0, Color32::BLACK); }
            }
            painter.text(
                rect.left_bottom() + egui::vec2(15.0, -33.0),
                egui::Align2::LEFT_BOTTOM,
                if state.material_preview.is_some() {
                    "MATERIAL PREVIEW"
                } else if input.playing {
                    if input.preview.is_some_and(|preview| preview.paused) { "PLAYBACK PAUSED" } else { "SCENE PLAYBACK" }
                } else if state.pose.is_some() {
                    "ANIMATION POSE"
                } else {
                    "SCENE EDITING"
                },
                egui::FontId::proportional(11.0),
                Color32::from_gray(190),
            );
            painter.text(
                rect.left_bottom() + egui::vec2(15.0, -12.0),
                egui::Align2::LEFT_BOTTOM,
                if state.material_preview.is_some() { "Material preview · Apply material changes to refresh" }
                else if input.playing && state.camera_view != CameraView::Editor { "Orbit controller: left-drag rotate / right-drag pan / scroll zoom" }
                else if state.camera_view != CameraView::Editor { state.camera_status.as_deref().unwrap_or("Scene camera · Add Orbit controller for navigation during Play") }
                else { "Click: select  |  Left-drag: orbit  |  Middle / right-drag: pan  |  Scroll: zoom  |  F: frame" },
                egui::FontId::proportional(11.0),
                Color32::from_gray(178),
            );
            let blocked = crate::viewport::controls::draw(ui, rect, state, &input, &mut actions);
            if !input.playing && state.material_preview.is_none()
                && state.camera_view == CameraView::Editor
                && state.viewport_preferences.show_camera_paths
                && state.camera_path.camera.as_deref() == input.selection
            {
                let legend = if let Some(path) = &state.camera_path.path {
                    Some(format!("Camera path · {} · {:.2} s · {} / {} keys · start green / end orange",
                        crate::ui::display_name::compact_name(&path.actions[0].action, 22), path.duration,
                        path.keys.len(), path.source_key_count))
                } else if state.camera_path.actions.len() > 1 {
                    Some("Camera path · choose an animation in the viewport camera menu".into())
                } else { None };
                if let Some(legend) = legend {
                    let position = rect.left_top() + egui::vec2(15.0, 58.0);
                    let color = Color32::from_rgb(143, 216, 242);
                    let galley = painter.layout(legend, egui::FontId::proportional(11.0),
                        color, (rect.width() - 30.0).max(1.0));
                    painter.rect_filled(egui::Rect::from_min_size(position, galley.size()).expand(4.0),
                        3.0, Color32::from_rgba_unmultiplied(23, 27, 32, 230));
                    painter.galley(position, galley, color);
                }
            }
            let blocked = crate::viewport::monitor::draw(ui, rect, state, &input) || blocked;
            (response, blocked)
        });
    actions.extend(
        crate::project::runtime::draw_settings(
            root_ui.ctx(),
            &mut state.runtime,
            state.project.catalog.project.is_some(),
        )
        .into_iter()
        .map(UiAction::Runtime),
    );
    actions.extend(
        crate::previs::panel::draw_preview_window(root_ui.ctx(), &mut state.previs)
            .into_iter()
            .map(UiAction::Previs),
    );
    if let Some(command) = crate::project::manager::draw_manager(
        root_ui.ctx(),
        &mut state.project_manager,
        state.project.catalog.project.as_ref(),
        editable,
    ) {
        actions.push(UiAction::ProjectManager(command));
    }
    actions.extend(
        crate::behavior::code_editor::draw(
            root_ui.ctx(),
            &mut state.behavior_code,
            state.project.catalog.project.is_some(),
            state.runtime.configured,
            input.busy || state.runtime.building || state.runtime.running || input.playing,
        )
        .into_iter()
        .map(UiAction::BehaviorCode),
    );
    material_workbench::draw(root_ui.ctx(), state, &input, &mut actions);
    let (response, overlay_blocked) = central.inner;
    let viewport_blocked = popup_was_open || overlay_blocked;
    if editable
        && !viewport_blocked
        && let Some(payload) = response.dnd_release_payload::<crate::assets::workspace::AssetDrag>()
        && let Some(action) = asset_workspace::drop_asset(&payload.0, state, &input)
    {
        actions.push(action);
    }
    if let Some((animation, sequence, material, logic, keyframes, workbench)) = pending_panels {
        state.animation = animation;
        state.sequence = sequence;
        state.material = material;
        state.logic = logic;
        state.keyframes = keyframes;
        state.workbench = workbench;
    }
    // Scene lighting must be previewed in the scene, not the independent
    // material studio. A user tab switch closes only that temporary preview.
    if state.inspector != previous_inspector
        && matches!(
            state.inspector,
            InspectorTab::Environment | InspectorTab::Rendering
        )
        && state.material_preview.is_some()
        && !input.busy
    {
        actions.push(UiAction::CloseMaterialPreview);
    }
    UiOutput {
        actions,
        viewport: response.rect,
        viewport_hovered: !viewport_blocked && response.hovered(),
        viewport_interacting: !viewport_blocked && (response.hovered() || response.dragged()),
        viewport_clicked: !viewport_blocked && response.clicked_by(egui::PointerButton::Primary),
        pointer_position: root_ui.ctx().pointer_hover_pos(),
        inspector_editing: root_ui.ctx().egui_wants_keyboard_input()
            || root_ui.input(|i| i.pointer.primary_down()),
    }
}

fn synchronize_animation(
    state: &mut UiState,
    selection: Option<crate::animation::selection::AnimationSelection>,
    document: &SceneDocument,
) -> bool {
    selection.is_some_and(|selection| {
        // Structural commands select a candidate action before installation.
        // Publish that selection once the new document becomes visible.
        if selection.clip(document).is_none() {
            state.pending_animation_selection = Some(selection);
            return false;
        }
        crate::animation::selection::synchronize(
            &selection,
            &mut state.workbench,
            &mut state.animation,
            &mut state.keyframes,
            document,
        )
    })
}
