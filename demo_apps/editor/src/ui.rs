//! Document-only editor panels. The caller applies returned commands after the
//! UI pass; this module never performs file I/O or mutates a runtime scene.

use std::collections::BTreeMap;
use std::path::Path;

use egui::{Color32, RichText, Ui};
use glam::{EulerRot, Quat};
use myth_scene_io::{
    AssetDocument, BackgroundDocument, GeometryDocument, LightKindDocument, MaterialDocument,
    NodeDocument, NodeId, ProjectionDocument, SceneDocument, SceneSettingsDocument,
    TextureDocument,
};

use crate::animation_editor::{self, AnimationCommand, AnimationUiState};
use crate::animation_preview::{PreviewCommand, PreviewStatus};
use crate::animation_pose::PoseSession;
use crate::animation_workbench::{self, WorkbenchCommand, WorkbenchState};
use crate::camera_editor::{CameraAspect, CameraView};
use crate::display_name;
use crate::keyframe_editor::{self, KeyframeCommand, KeyframeUiState};
use crate::logic_editor::{self, LogicCommand, LogicUiState};
use crate::material_assets::{self, MaterialAssetsUiState};
use crate::material_editor::{self, MaterialCommand, MaterialUiState};
use crate::project_panel::{self, ProjectCommand, ProjectUiState, ProjectView};
use crate::session::AddKind;

const ACCENT: Color32 = Color32::from_rgb(113, 189, 175);
const MUTED: Color32 = Color32::from_rgb(143, 151, 160);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransformMode {
    #[default]
    Translate,
    Rotate,
    Scale,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransformSpace {
    Local,
    #[default]
    World,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DockTab {
    #[default]
    Assets,
    Project,
    Materials,
    Animation,
    Log,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InspectorTab {
    #[default]
    Object,
    Material,
    Logic,
    Keyframes,
}

#[derive(Clone, Debug, Default)]
pub struct UiState {
    pub mode: TransformMode,
    pub space: TransformSpace,
    hierarchy_search: String,
    asset_search: String,
    pub dock: DockTab,
    pub inspector: InspectorTab,
    pub selected_asset: Option<String>,
    pub camera_view: CameraView,
    pub camera_aspect: CameraAspect,
    pub camera_status: Option<String>,
    pub runtime_cameras: Option<crate::camera_editor::CameraUiSnapshot>,
    pub material_preview: Option<String>,
    pub material_preview_aspect: f32,
    pub animation_authoring: bool,
    pub workbench: WorkbenchState,
    pub pose: Option<PoseSession>,
    pub pose_document: Option<std::sync::Arc<SceneDocument>>,
    material_assets: MaterialAssetsUiState,
    pub project: ProjectUiState,
    asset_list: bool,
    animation: AnimationUiState,
    material: MaterialUiState,
    logic: LogicUiState,
    keyframes: KeyframeUiState,
    events: Vec<String>,
    last_error: Option<String>,
}

impl UiState {
    #[must_use]
    pub fn pending_panels(&self) -> Vec<&'static str> {
        let mut panels = Vec::new();
        if self.material.has_pending_changes() {
            panels.push("Material / Texture");
        }
        if self.animation.has_pending_changes() {
            panels.push("Animation");
        }
        if self.logic.has_pending_changes() {
            panels.push("SceneLogic");
        }
        if self.keyframes.has_pending_changes() {
            panels.push("Keyframes");
        }
        panels
    }
    pub fn record_event(&mut self, message: impl Into<String>) {
        if self.events.len() == 128 {
            self.events.remove(0);
        }
        self.events.push(message.into());
    }

    pub fn observe_error(&mut self, error: Option<&str>) {
        if self.last_error.as_deref() != error {
            self.last_error = error.map(str::to_owned);
            if let Some(error) = error {
                self.record_event(format!("Error: {error}"));
            }
        }
    }

    pub fn inspect_node(&mut self) {
        self.selected_asset = None;
        self.inspector = InspectorTab::Object;
    }

    pub fn reconcile(&mut self, document: &SceneDocument) {
        self.material.reconcile(document);
        self.animation.reconcile(document);
        self.logic.reconcile(document);
        self.keyframes.reconcile(document);
        if self
            .selected_asset
            .as_ref()
            .is_some_and(|id| !document.assets.contains_key(id))
        {
            self.selected_asset = None;
        }
    }
}

#[derive(Clone, Copy)]
// Independent read-only status flags drive different UI controls.
#[allow(clippy::struct_excessive_bools)]
pub struct UiInput<'a> {
    pub document: &'a SceneDocument,
    pub selection: Option<&'a str>,
    pub path: Option<&'a Path>,
    pub dirty: bool,
    pub busy: bool,
    pub playing: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub error: Option<&'a str>,
    pub preview: Option<&'a PreviewStatus>,
}

#[derive(Debug)]
pub enum UiAction {
    Workbench(WorkbenchCommand),
    EditPose { node: String, transform: myth_scene_io::TransformDocument },
    Project(ProjectCommand),
    New,
    Open,
    Save,
    SaveAs,
    ImportGltf,
    ImportTexture {
        hdr: bool,
        environment: bool,
    },
    Preview(PreviewCommand),
    PreviewMaterial(String),
    CloseMaterialPreview,
    AlignCameraToView(String),
    Add(AddKind),
    Select(Option<NodeId>),
    ReplaceDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    /// A deliberate panel Apply or structural command, never a drag gesture.
    ApplyDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    Delete,
    Duplicate,
    Undo,
    Redo,
    FrameSelected,
    PlayStop,
    ClearError,
}

#[allow(clippy::struct_excessive_bools)]
pub struct UiOutput {
    pub actions: Vec<UiAction>,
    /// Logical points, in the same coordinate system as egui pointer positions.
    pub viewport: egui::Rect,
    pub viewport_hovered: bool,
    /// This response owns hover or an ongoing drag, including outside its rect.
    /// Foreground popups block hover and therefore cannot click through to the scene.
    pub viewport_interacting: bool,
    pub viewport_clicked: bool,
    pub pointer_position: Option<egui::Pos2>,
    /// Helps the caller coalesce a text edit or drag into one undo transaction.
    pub inspector_editing: bool,
}

pub fn configure_style(ctx: &egui::Context) {
    let mut style = (*ctx.global_style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = Color32::from_rgb(27, 30, 34);
    style.visuals.window_fill = Color32::from_rgb(33, 37, 42);
    style.visuals.extreme_bg_color = Color32::from_rgb(19, 22, 26);
    style.visuals.faint_bg_color = Color32::from_rgb(35, 39, 44);
    style.visuals.selection.bg_fill = Color32::from_rgb(40, 77, 73);
    style.visuals.selection.stroke = egui::Stroke::new(1.0_f32, Color32::from_rgb(195, 235, 227));
    style.visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(47, 55, 61);
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(9.0, 5.0);
    style.spacing.interact_size.y = 25.0;
    ctx.set_global_style(style);
}

pub fn draw(root_ui: &mut Ui, state: &mut UiState, input: UiInput<'_>) -> UiOutput {
    let mut actions = Vec::new();
    let editable = !input.busy && !input.playing;
    let quick_editable = editable && state.pending_panels().is_empty();
    // A structural command may already have selected an item in the candidate
    // document. Busy frames still display the old document; don't reconcile
    // that pending selection or its drafts until the transaction completes.
    let pending_panels = input.busy.then(|| {
        (
            state.animation.clone(),
            state.material.clone(),
            state.logic.clone(),
            state.keyframes.clone(),
        )
    });

    egui::Panel::top("editor_menu").show_inside(root_ui, |ui| menu_bar(ui, &input, &mut actions));
    egui::Panel::top("editor_toolbar").show_inside(root_ui, |ui| {
        toolbar(ui, state, &input, &mut actions);
    });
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
                ui.selectable_value(&mut state.inspector, InspectorTab::Material, "Material / Texture");
                ui.selectable_value(&mut state.inspector, InspectorTab::Logic, "SceneLogic");
                ui.selectable_value(&mut state.inspector, InspectorTab::Keyframes, "Keyframes");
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
                            InspectorTab::Object => {
                                ui.add_enabled_ui(quick_editable, |ui| {
                                    if let (Some(pose), Some(document)) = (&state.pose, &state.pose_document) {
                                        pose_inspector(ui, document, input.selection, pose, &mut actions);
                                    } else {
                                        inspector(ui, &input, &mut actions);
                                    }
                                });
                            },
                            InspectorTab::Material => {
                                if let Some((id, asset)) = state.selected_asset.as_ref().and_then(|id| input.document.assets.get(id).map(|asset| (id, asset)))
                                    && !matches!(asset, AssetDocument::Material(_) | AssetDocument::Texture(_)) {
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
                                    });
                                }
                            }
                            InspectorTab::Keyframes => {
                                let keyframes_editable = editable && !state.animation.has_pending_changes();
                                for command in keyframe_editor::draw(ui, &mut state.keyframes, input.document, input.selection, keyframes_editable) {
                                    actions.push(match command {
                                        KeyframeCommand::Apply {label,document} => UiAction::ApplyDocument {label,document},
                                        KeyframeCommand::Select(id) => UiAction::Select(Some(id)),
                                    });
                                }
                            }
                        }
                    });
                });
        });

    let authoring_dock = state.dock == DockTab::Animation && state.animation_authoring && !input.playing;
    egui::Panel::bottom(if authoring_dock { "editor_animation_authoring" } else { "editor_assets" })
        .resizable(true)
        .default_size(if authoring_dock { 400.0 } else { 260.0 })
        .size_range(120.0..=540.0)
        .show_inside(root_ui, |ui| {
            // Retain the chosen dock height when a short asset list is shown;
            // switching to Animation must leave room for its transport row.
            ui.set_min_height(ui.available_height());
            ui.horizontal(|ui| {
                ui.selectable_value(&mut state.dock, DockTab::Assets, "Content Browser");
                ui.selectable_value(&mut state.dock, DockTab::Project, "Project");
                ui.selectable_value(&mut state.dock, DockTab::Materials, "Materials");
                ui.selectable_value(&mut state.dock, DockTab::Animation, "Animation");
                ui.selectable_value(&mut state.dock, DockTab::Log, "Log");
                if state.dock == DockTab::Animation {
                    ui.separator();
                    ui.selectable_value(&mut state.animation_authoring, true, "Authoring");
                    ui.selectable_value(&mut state.animation_authoring, false, "Playback / startup");
                }
            });
            ui.separator();
            match state.dock {
                DockTab::Project => {
                    ui.add_enabled_ui(!input.busy, |ui| {
                        actions.extend(
                            project_panel::draw(ui, &mut state.project, quick_editable)
                                .into_iter()
                                .map(UiAction::Project),
                        );
                    });
                }
                DockTab::Assets => assets_panel(ui, state, input.document),
                DockTab::Animation => {
                    if state.animation_authoring && !input.playing {
                        egui::ScrollArea::vertical().id_salt("animation-authoring-scroll").show(ui, |ui| {
                            actions.extend(animation_workbench::draw(
                                ui, &mut state.workbench, input.document, input.selection,
                                state.pose.as_ref(), quick_editable,
                            ).into_iter().map(UiAction::Workbench));
                        });
                    } else {
                    let commands = animation_editor::draw(
                        ui,
                        &mut state.animation,
                        input.document,
                        input.selection,
                        input.preview,
                        editable && !state.keyframes.has_pending_changes(),
                    );
                    for command in commands {
                        actions.push(match command {
                            AnimationCommand::ReplaceDocument { label, document } => {
                                UiAction::ApplyDocument { label, document }
                            }
                            AnimationCommand::Select(id) => UiAction::Select(Some(id)),
                            AnimationCommand::EditMorph { label, document } => {
                                UiAction::ReplaceDocument { label, document }
                            }
                            AnimationCommand::Preview(command) => UiAction::Preview(command),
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
            if let Some(content) = aspect.and_then(|aspect| crate::camera_editor::camera_rect(rect, aspect)) {
                for bar in [
                    egui::Rect::from_min_max(rect.min, egui::pos2(rect.right(), content.top())),
                    egui::Rect::from_min_max(egui::pos2(rect.left(), content.bottom()), rect.max),
                    egui::Rect::from_min_max(egui::pos2(rect.left(), content.top()), egui::pos2(content.left(), content.bottom())),
                    egui::Rect::from_min_max(egui::pos2(content.right(), content.top()), egui::pos2(rect.right(), content.bottom())),
                ] { painter.rect_filled(bar, 0.0, Color32::BLACK); }
            }
            painter.text(
                rect.left_top() + egui::vec2(15.0, 14.0),
                egui::Align2::LEFT_TOP,
                if state.material_preview.is_some() {
                    "MATERIAL PREVIEW"
                } else if input.playing {
                    "PREVIEW"
                } else {
                    "SCENE VIEW"
                },
                egui::FontId::proportional(11.0),
                Color32::from_gray(190),
            );
            painter.text(
                rect.left_bottom() + egui::vec2(15.0, -12.0),
                egui::Align2::LEFT_BOTTOM,
                if state.material_preview.is_some() { "Material preview · Apply material changes to refresh" }
                else if state.camera_view != CameraView::Editor { state.camera_status.as_deref().unwrap_or("Scene camera · Switch to Editor view to navigate") }
                else { "Alt + left-drag: orbit  |  Middle / right-drag: pan  |  Scroll: zoom  |  F: frame" },
                egui::FontId::proportional(11.0),
                Color32::from_gray(178),
            );
            response
        });
    let response = central.inner;
    if let Some((animation, material, logic, keyframes)) = pending_panels {
        state.animation = animation;
        state.material = material;
        state.logic = logic;
        state.keyframes = keyframes;
    }
    UiOutput {
        actions,
        viewport: response.rect,
        viewport_hovered: response.hovered(),
        viewport_interacting: response.hovered() || response.dragged(),
        viewport_clicked: response.clicked_by(egui::PointerButton::Primary),
        pointer_position: root_ui.ctx().pointer_hover_pos(),
        inspector_editing: root_ui.ctx().egui_wants_keyboard_input()
            || root_ui.input(|i| i.pointer.primary_down()),
    }
}

fn panel_heading(ui: &mut Ui, title: &str) {
    ui.add_space(3.0);
    ui.label(RichText::new(title).size(11.0).strong().color(MUTED));
    ui.separator();
}

fn menu_item(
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

fn menu_bar(ui: &mut Ui, input: &UiInput<'_>, actions: &mut Vec<UiAction>) {
    egui::MenuBar::new().ui(ui, |ui| {
        ui.label(RichText::new("MYTH").strong().size(16.0).color(ACCENT));
        ui.add_space(8.0);
        ui.add_enabled_ui(!input.busy && !input.playing, |ui| {
            ui.menu_button("File", |ui| {
                menu_item(ui, "New scene", "Ctrl+N", UiAction::New, actions);
                menu_item(ui, "Open scene...", "Ctrl+O", UiAction::Open, actions);
                menu_item(
                    ui,
                    "Choose project folder...",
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
                menu_item(ui, "Save as...", "Ctrl+Shift+S", UiAction::SaveAs, actions);
                ui.separator();
                menu_item(
                    ui,
                    "Import glTF / GLB...",
                    "",
                    UiAction::ImportGltf,
                    actions,
                );
                menu_item(
                    ui,
                    "Import texture...",
                    "",
                    UiAction::ImportTexture {
                        hdr: false,
                        environment: false,
                    },
                    actions,
                );
                menu_item(
                    ui,
                    "Import HDR environment...",
                    "",
                    UiAction::ImportTexture {
                        hdr: true,
                        environment: true,
                    },
                    actions,
                );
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
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let title = input
                .path
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .unwrap_or("Untitled scene");
            ui.label(
                RichText::new(format!("{}{}", title, if input.dirty { " *" } else { "" }))
                    .color(MUTED),
            );
        });
    });
}

fn add_menu(ui: &mut Ui, actions: &mut Vec<UiAction>) {
    for (label, kind) in [
        ("Empty node", AddKind::Empty),
        ("Box", AddKind::Box),
        ("Sphere", AddKind::Sphere),
        ("Plane", AddKind::Plane),
        ("Camera", AddKind::Camera),
        ("Directional light", AddKind::DirectionalLight),
        ("Point light", AddKind::PointLight),
    ] {
        menu_item(ui, label, "", UiAction::Add(kind), actions);
    }
}

fn toolbar(ui: &mut Ui, state: &mut UiState, input: &UiInput<'_>, actions: &mut Vec<UiAction>) {
    ui.horizontal(|ui| {
        if ui
            .add_enabled(
                !input.busy,
                egui::Button::new(if input.playing { "Stop" } else { "Play scene" }),
            )
            .on_hover_text("Run the scene using its startup configuration. Use Animation > Play selected to audition an imported clip.")
            .clicked()
        {
            actions.push(UiAction::PlayStop);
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
        ui.separator();
        ui.add_enabled_ui(!input.busy && !input.playing, |ui| {
            ui.selectable_value(&mut state.mode, TransformMode::Translate, "Move");
            ui.selectable_value(&mut state.mode, TransformMode::Rotate, "Rotate");
            ui.selectable_value(&mut state.mode, TransformMode::Scale, "Scale");
            ui.separator();
            ui.selectable_value(&mut state.space, TransformSpace::Local, "Local");
            ui.selectable_value(&mut state.space, TransformSpace::World, "World");
        });
        ui.separator();
        if ui
            .add_enabled(
                !input.busy && input.selection.is_some()
                    && state.material_preview.is_none()
                    && state.camera_view == CameraView::Editor,
                egui::Button::new("Frame selected"),
            )
            .clicked()
        {
            actions.push(UiAction::FrameSelected);
        }
        ui.separator();
        if ui.selectable_label(state.dock == DockTab::Project, "Project").clicked() {
            state.dock = DockTab::Project;
            state.project.view = ProjectView::Files;
        }
        if ui
            .selectable_label(state.dock == DockTab::Animation, "Animation")
            .clicked()
        {
            state.dock = DockTab::Animation;
        }
        if ui.selectable_label(state.animation_authoring && state.dock == DockTab::Animation, "Animate").clicked() {
            state.dock = DockTab::Animation;
            state.animation_authoring = true;
            state.inspector = InspectorTab::Object;
        }
        if ui
            .selectable_label(state.inspector == InspectorTab::Keyframes, "Keyframes")
            .clicked()
        {
            state.inspector = InspectorTab::Keyframes;
            state.dock = DockTab::Animation;
        }
        if ui
            .selectable_label(state.inspector == InspectorTab::Logic, "SceneLogic")
            .clicked()
        {
            state.inspector = InspectorTab::Logic;
        }
    });
    ui.horizontal_wrapped(|ui| {
        if let Some(id) = &state.material_preview {
            ui.label(format!("Material: {}", display_name::short_name(id)));
            if ui.add_enabled(!input.busy, egui::Button::new("Back to scene")).clicked() {
                actions.push(UiAction::CloseMaterialPreview);
            }
            return;
        }
        ui.weak("View");
        let label = match &state.camera_view {
            CameraView::Editor => "Editor camera".to_owned(),
            CameraView::ActiveScene => "Active scene camera".to_owned(),
            CameraView::Camera(id) => input.document.nodes.iter().find(|node| &node.id == id)
                .and_then(|node| node.name.clone()).unwrap_or_else(|| id.clone()),
        };
        ui.add_enabled_ui(!input.busy, |ui| {
            egui::ComboBox::from_id_salt("viewport_camera")
                .selected_text(display_name::short_name(&label)).width(175.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.camera_view, CameraView::Editor, "Editor camera");
                    ui.selectable_value(&mut state.camera_view, CameraView::ActiveScene, "Active scene camera");
                    for node in input.document.nodes.iter().filter(|node| node.camera.is_some()) {
                        let name = node.name.as_deref().unwrap_or(&node.id);
                        ui.selectable_value(&mut state.camera_view, CameraView::Camera(node.id.clone()), display_name::short_name(name))
                            .on_hover_text(format!("{name}\n{}", node.id));
                    }
                });
        });
        if let Some(node) = input.selection.and_then(|id| input.document.nodes.iter().find(|node| node.id == id && node.camera.is_some())) {
            if ui.add_enabled(!input.busy, egui::Button::new("Look through selected")).clicked() {
                state.camera_view = CameraView::Camera(node.id.clone());
            }
            if ui.add_enabled(!input.busy && !input.playing && state.pending_panels().is_empty(), egui::Button::new("Align camera to editor view"))
                .on_hover_text("Move the selected camera to the editor camera's pose; retain its lens settings.")
                .clicked() {
                actions.push(UiAction::AlignCameraToView(node.id.clone()));
            }
        }
        if state.camera_view != CameraView::Editor {
            ui.selectable_value(&mut state.camera_aspect, CameraAspect::Fixed, "Camera aspect");
            ui.selectable_value(&mut state.camera_aspect, CameraAspect::Viewport, "Fit viewport");
        }
        if let Some(message) = &state.camera_status { ui.weak(message); }
    });
}

fn pose_inspector(
    ui: &mut Ui,
    document: &SceneDocument,
    selected: Option<&str>,
    pose: &PoseSession,
    actions: &mut Vec<UiAction>,
) {
    ui.label(format!("Animation pose at {:.3} s", pose.time));
    ui.weak("Adjust the pose, then Capture TRS in Animation. Scene defaults stay unchanged.");
    let Some(node) = selected.and_then(|id| document.nodes.iter().find(|node| node.id == id)) else {
        ui.weak("Select an object or camera to pose.");
        return;
    };
    display_name::label(ui, node.name.as_deref().unwrap_or(&node.id));
    let mut transform = node.transform.clone();
    let mut changed = false;
    ui.add_enabled_ui(!pose.playing, |ui| {
        changed |= vec3_editor(ui, "Position", &mut transform.translation, 0.05);
        let (x, y, z) = Quat::from_array(transform.rotation).to_euler(EulerRot::XYZ);
        let mut angles = [x.to_degrees(), y.to_degrees(), z.to_degrees()];
        if vec3_editor(ui, "Rotation (degrees)", &mut angles, 0.5) {
            transform.rotation = Quat::from_euler(EulerRot::XYZ,
                angles[0].to_radians(), angles[1].to_radians(), angles[2].to_radians()).normalize().to_array();
            changed = true;
        }
        changed |= vec3_editor(ui, "Scale", &mut transform.scale, 0.01);
    });
    if changed {
        actions.push(UiAction::EditPose { node: node.id.clone(), transform });
    }
    if node.camera.is_some() {
        ui.weak("Capture editor view records this camera's position and rotation at the cursor.");
    }
}

fn hierarchy_panel(
    ui: &mut Ui,
    state: &mut UiState,
    input: &UiInput<'_>,
    actions: &mut Vec<UiAction>,
) {
    panel_heading(ui, "HIERARCHY");
    ui.add(
        egui::TextEdit::singleline(&mut state.hierarchy_search)
            .hint_text("Search nodes...")
            .desired_width(f32::INFINITY),
    );
    ui.add_space(3.0);
    if ui
        .selectable_label(input.selection.is_none(), "Scene settings")
        .clicked()
    {
        actions.push(UiAction::Select(None));
    }
    ui.separator();
    egui::ScrollArea::both()
        .id_salt("hierarchy_scroll")
        .show(ui, |ui| {
            let query = state.hierarchy_search.trim().to_lowercase();
            if query.is_empty() {
                let lookup: BTreeMap<_, _> = input
                    .document
                    .nodes
                    .iter()
                    .map(|node| (node.id.as_str(), node))
                    .collect();
                for root in &input.document.roots {
                    draw_tree(ui, root, &lookup, input, actions, 0);
                }
            } else {
                let mut count = 0;
                for node in &input.document.nodes {
                    let name = node.name.as_deref().unwrap_or("Unnamed");
                    if name.to_lowercase().contains(&query)
                        || node.id.to_lowercase().contains(&query)
                    {
                        node_row(ui, node, input, actions);
                        count += 1;
                    }
                }
                if count == 0 {
                    ui.weak("No matching nodes");
                }
            }
            if input.document.nodes.is_empty() {
                ui.weak("Use Add or import a model to start.");
            }
        });
}

fn draw_tree(
    ui: &mut Ui,
    id: &str,
    lookup: &BTreeMap<&str, &NodeDocument>,
    input: &UiInput<'_>,
    actions: &mut Vec<UiAction>,
    depth: usize,
) {
    let Some(node) = lookup.get(id).copied() else {
        return;
    };
    if depth > 128 {
        ui.weak("Deep hierarchy: use search to select descendants.");
        return;
    }
    if node.children.is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(ui.spacing().indent);
            node_row(ui, node, input, actions);
        });
    } else {
        let id = ui.make_persistent_id(("node", &node.id));
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, depth < 2)
            .show_header(ui, |ui| node_row(ui, node, input, actions))
            .body(|ui| {
                for child in &node.children {
                    draw_tree(ui, child, lookup, input, actions, depth + 1);
                }
            });
    }
}

fn node_row(ui: &mut Ui, node: &NodeDocument, input: &UiInput<'_>, actions: &mut Vec<UiAction>) {
    ui.push_id(&node.id, |ui| {
        let name = node
            .name
            .as_deref()
            .filter(|name| !name.is_empty())
            .unwrap_or("Unnamed");
        let short = display_name::short_name(name);
        let text = if node.visible {
            RichText::new(&short)
        } else {
            RichText::new(&short).color(MUTED)
        };
        let response = ui.add(
            egui::Button::selectable(input.selection == Some(node.id.as_str()), text).truncate(),
        );
        if response.clicked() {
            actions.push(UiAction::Select(Some(node.id.clone())));
        }
        if response.double_clicked() {
            actions.push(UiAction::Select(Some(node.id.clone())));
            actions.push(UiAction::FrameSelected);
        }
        response.on_hover_text(format!("{name}\n{}\n{}", node_kind(node), node.id));
    });
}

fn node_kind(node: &NodeDocument) -> &'static str {
    if node.mesh.is_some() {
        "Mesh"
    } else if node.camera.is_some() {
        "Camera"
    } else if node.light.is_some() {
        "Light"
    } else if node.gaussian.is_some() {
        "Gaussian"
    } else {
        "Node"
    }
}

fn inspector(ui: &mut Ui, input: &UiInput<'_>, actions: &mut Vec<UiAction>) {
    let Some(index) = input
        .selection
        .and_then(|id| input.document.nodes.iter().position(|node| node.id == id))
    else {
        scene_inspector(ui, input.document, actions);
        return;
    };
    let mut node = input.document.nodes[index].clone();
    let mut changed = false;
    let mut active_camera = false;
    let mut edited_material = None;
    ui.push_id(node.id.clone(), |ui| {
        let mut name = node.name.clone().unwrap_or_default();
        ui.weak(node_kind(&node));
        if ui
            .add(
                egui::TextEdit::singleline(&mut name)
                    .hint_text("Node name")
                    .desired_width(f32::INFINITY),
            )
            .changed()
        {
            node.name = (!name.is_empty()).then_some(name);
            changed = true;
        }
        changed |= ui.checkbox(&mut node.visible, "Visible").changed();
        egui::CollapsingHeader::new("Transform")
            .default_open(true)
            .show(ui, |ui| {
                changed |= vec3_editor(ui, "Position", &mut node.transform.translation, 0.05);
                let (x, y, z) = Quat::from_array(node.transform.rotation).to_euler(EulerRot::XYZ);
                let mut angles = [x.to_degrees(), y.to_degrees(), z.to_degrees()];
                if vec3_editor(ui, "Rotation (degrees)", &mut angles, 0.5) {
                    node.transform.rotation = Quat::from_euler(
                        EulerRot::XYZ,
                        angles[0].to_radians(),
                        angles[1].to_radians(),
                        angles[2].to_radians(),
                    )
                    .normalize()
                    .to_array();
                    changed = true;
                }
                changed |= vec3_editor(ui, "Scale", &mut node.transform.scale, 0.01);
            });
        if let Some(camera) = &mut node.camera {
            egui::CollapsingHeader::new("Camera")
                .default_open(true)
                .show(ui, |ui| {
                    let previous_projection = camera.projection;
                    egui::ComboBox::from_id_salt("projection")
                        .selected_text(match camera.projection {
                            ProjectionDocument::Perspective => "Perspective",
                            ProjectionDocument::Orthographic => "Orthographic",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut camera.projection,
                                ProjectionDocument::Perspective,
                                "Perspective",
                            );
                            ui.selectable_value(
                                &mut camera.projection,
                                ProjectionDocument::Orthographic,
                                "Orthographic",
                            );
                        });
                    if camera.projection != previous_projection {
                        camera.near = camera.near.max(0.001);
                        if camera.far.is_some_and(|far| far <= camera.near)
                            || (camera.projection == ProjectionDocument::Orthographic
                                && camera.far.is_none())
                        {
                            camera.far = Some(1000.0_f32.max(camera.near + 1.0));
                        }
                        changed = true;
                    }
                    if camera.projection == ProjectionDocument::Perspective {
                        let mut fov = camera.fov_radians.to_degrees();
                        if ui
                            .add(
                                egui::Slider::new(&mut fov, 1.0..=179.0)
                                    .text("FOV")
                                    .suffix("°"),
                            )
                            .changed()
                        {
                            camera.fov_radians = fov.to_radians();
                            changed = true;
                        }
                    } else {
                        changed |=
                            number_editor(ui, "Size", &mut camera.ortho_size, 0.1, 0.001..=1.0e6);
                    }
                    changed |= number_editor(
                        ui,
                        "Aspect (width / height)",
                        &mut camera.aspect,
                        0.01,
                        0.001..=1000.0,
                    );
                    ui.horizontal_wrapped(|ui| {
                        for (label, aspect) in [
                            ("16:9", 16.0 / 9.0),
                            ("4:3", 4.0 / 3.0),
                            ("1:1", 1.0),
                            ("9:16", 9.0 / 16.0),
                        ] {
                            if ui.small_button(label).clicked() {
                                camera.aspect = aspect;
                                changed = true;
                            }
                        }
                    });
                    // Adjacent representable values preserve near < far even
                    // for large coordinates where adding 0.001 rounds away.
                    let near_max = camera.far.map_or(1.0e6, f32::next_down);
                    let near_min = if camera.projection == ProjectionDocument::Perspective {
                        f32::MIN_POSITIVE.min(near_max)
                    } else { (-1.0e9_f32).min(near_max) };
                    changed |= number_editor(
                        ui,
                        "Near",
                        &mut camera.near,
                        0.01,
                        near_min..=near_max,
                    );
                    if camera.projection == ProjectionDocument::Perspective {
                        ui.weak("Infinite far clipping");
                        if let Some(far) = camera.far {
                            ui.weak(format!("Stored far: {far}. This value is preserved; the current perspective projection does not use it."));
                        }
                    } else if let Some(far) = &mut camera.far {
                        let far_min = camera.near.next_up();
                        changed |= number_editor(ui, "Far", far, 1.0,
                            far_min..=1.0e9_f32.max(far_min));
                    }
                    if input.document.active_camera.as_deref() == Some(&node.id) {
                        ui.colored_label(ACCENT, "Active scene camera");
                    } else if ui.button("Use as scene camera").clicked() {
                        active_camera = true;
                    }
                    ui.weak("Camera aspect uses this lens ratio; Fit viewport adapts the preview without changing it.");
                });
        }
        if let Some(light) = &mut node.light {
            egui::CollapsingHeader::new("Light")
                .default_open(true)
                .show(ui, |ui| {
                    changed |= color3_editor(ui, "Color", &mut light.color);
                    changed |=
                        number_editor(ui, "Intensity", &mut light.intensity, 0.1, 0.0..=1.0e9);
                    changed |= ui
                        .checkbox(&mut light.cast_shadows, "Cast shadows")
                        .changed();
                    match &mut light.kind {
                        LightKindDocument::Directional => {
                            ui.weak("Directional light");
                        }
                        LightKindDocument::Point { range } => {
                            changed |= number_editor(ui, "Range", range, 0.1, 0.0..=1.0e6);
                        }
                        LightKindDocument::Spot {
                            range,
                            inner_cone,
                            outer_cone,
                        } => {
                            changed |= number_editor(ui, "Range", range, 0.1, 0.0..=1.0e6);
                            let mut inner = inner_cone.to_degrees();
                            let mut outer = outer_cone.to_degrees();
                            if ui
                                .add(egui::Slider::new(&mut outer, 0.1..=89.0).text("Outer cone"))
                                .changed()
                            {
                                *outer_cone = outer.to_radians();
                                *inner_cone = inner_cone.min(*outer_cone);
                                inner = inner_cone.to_degrees();
                                changed = true;
                            }
                            if ui
                                .add(egui::Slider::new(&mut inner, 0.0..=outer).text("Inner cone"))
                                .changed()
                            {
                                *inner_cone = inner.to_radians();
                                changed = true;
                            }
                        }
                        LightKindDocument::RectArea {
                            width,
                            height,
                            range,
                        } => {
                            changed |= number_editor(ui, "Width", width, 0.1, 0.001..=1.0e6);
                            changed |= number_editor(ui, "Height", height, 0.1, 0.001..=1.0e6);
                            changed |= number_editor(ui, "Range", range, 0.1, 0.0..=1.0e6);
                        }
                    }
                });
        }
        if let Some(mesh) = &mut node.mesh {
            egui::CollapsingHeader::new("Mesh")
                .default_open(true)
                .show(ui, |ui| {
                    ui.label("Geometry");
                    ui.add(
                        egui::Label::new(RichText::new(&mesh.geometry).small().color(MUTED))
                            .truncate(),
                    )
                    .on_hover_text(&mesh.geometry);
                    changed |= ui.checkbox(&mut mesh.visible, "Render mesh").changed();
                    changed |= ui
                        .checkbox(&mut mesh.cast_shadows, "Cast shadows")
                        .changed();
                    changed |= ui
                        .checkbox(&mut mesh.receive_shadows, "Receive shadows")
                        .changed();
                });
            if let Some(AssetDocument::Material(material)) =
                input.document.assets.get(&mesh.material)
            {
                let mut material = material.clone();
                egui::CollapsingHeader::new("Material")
                    .default_open(true)
                    .show(ui, |ui| {
                        let uses = input
                            .document
                            .nodes
                            .iter()
                            .filter(|node| {
                                node.mesh
                                    .as_ref()
                                    .is_some_and(|other| other.material == mesh.material)
                            })
                            .count();
                        ui.weak(format!("Shared asset · {uses} mesh instance(s)"));
                        ui.add(egui::Label::new(RichText::new(&mesh.material).small()).truncate())
                            .on_hover_text(&mesh.material);
                        if material_inspector(ui, &mut material) {
                            edited_material =
                                Some((mesh.material.clone(), AssetDocument::Material(material)));
                        }
                    });
            }
        }
        if node.gaussian.is_some() {
            ui.separator();
            ui.weak("Gaussian component is preserved. Component controls are not yet available.");
        }
        ui.separator();
        ui.add(egui::Label::new(RichText::new(&node.id).small().color(MUTED)).truncate())
            .on_hover_text(&node.id);
    });
    if changed || active_camera || edited_material.is_some() {
        let mut document = input.document.clone();
        if active_camera {
            document.active_camera = Some(node.id.clone());
        }
        document.nodes[index] = node;
        if let Some((id, material)) = edited_material {
            document.assets.insert(id, material);
        }
        actions.push(UiAction::ReplaceDocument {
            label: "Edit properties".into(),
            document: Box::new(document),
        });
    }
}

fn material_inspector(ui: &mut Ui, material: &mut MaterialDocument) -> bool {
    let mut changed = false;
    match material {
        MaterialDocument::Physical(material) => {
            ui.weak("Physical material");
            let p = &mut material.data.parameters;
            changed |= color4_editor(ui, "Base color", &mut p.color);
            changed |= ui
                .add(egui::Slider::new(&mut p.roughness, 0.0..=1.0).text("Roughness"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut p.metalness, 0.0..=1.0).text("Metalness"))
                .changed();
            changed |= color3_editor(ui, "Emissive", &mut p.emissive);
            changed |= number_editor(ui, "Emission", &mut p.emissive_intensity, 0.1, 0.0..=1.0e6);
        }
        MaterialDocument::Unlit(material) => {
            ui.weak("Unlit material");
            changed |= color4_editor(ui, "Color", &mut material.parameters.color);
            changed |= ui
                .add(egui::Slider::new(&mut material.parameters.opacity, 0.0..=1.0).text("Opacity"))
                .changed();
        }
        MaterialDocument::Phong(material) => {
            ui.weak("Phong material");
            changed |= color4_editor(ui, "Color", &mut material.parameters.color);
            changed |= color3_editor(ui, "Specular", &mut material.parameters.specular);
            changed |= number_editor(
                ui,
                "Shininess",
                &mut material.parameters.shininess,
                1.0,
                0.0..=1.0e4,
            );
        }
        MaterialDocument::Gltf {
            overrides: Some(material),
            ..
        } => {
            ui.weak("glTF material override");
            changed |= material_inspector(ui, material);
        }
        MaterialDocument::Gltf {
            overrides: None, ..
        } => {
            ui.weak("Source material has no authored override. Reload the scene to capture editable values.");
        }
        MaterialDocument::Custom(material) => {
            ui.weak(format!("Custom material: {}", material.codec));
            ui.weak(
                "Custom parameters are preserved; a dedicated inspector is required to edit them.",
            );
        }
    }
    changed
}

fn scene_inspector(ui: &mut Ui, source: &SceneDocument, actions: &mut Vec<UiAction>) {
    ui.heading("Scene");
    ui.weak("Select an object in the hierarchy or viewport to edit it.");
    ui.add_space(8.0);
    let mut settings = source.settings.clone();
    let mut changed = false;
    egui::CollapsingHeader::new("Environment")
        .default_open(true)
        .show(ui, |ui| {
            changed |= number_editor(
                ui,
                "Intensity",
                &mut settings.environment.intensity,
                0.05,
                0.0..=1.0e6,
            );
            let mut angle = settings.environment.rotation.to_degrees();
            if number_editor(ui, "Rotation (degrees)", &mut angle, 0.5, -360.0..=360.0) {
                settings.environment.rotation = angle.to_radians();
                changed = true;
            }
            changed |= color3_editor(ui, "Ambient", &mut settings.environment.ambient);
            let before = settings.environment.texture.clone();
            texture_choice(
                ui,
                "Environment map",
                &mut settings.environment.texture,
                source,
                true,
            );
            changed |= before != settings.environment.texture;
        });
    let old_mode = match &settings.background {
        BackgroundDocument::Color { .. } => 0,
        BackgroundDocument::Gradient { .. } => 1,
        BackgroundDocument::Procedural { .. } => 2,
        BackgroundDocument::Texture { .. } => 3,
    };
    let mut mode = old_mode;
    egui::ComboBox::from_id_salt("background_mode")
        .selected_text(["Solid color", "Gradient", "Procedural sky", "Texture"][mode])
        .show_ui(ui, |ui| {
            for (index, name) in ["Solid color", "Gradient", "Procedural sky", "Texture"]
                .into_iter()
                .enumerate()
            {
                ui.add_enabled_ui(
                    index != 3
                        || source
                            .assets
                            .values()
                            .any(|asset| matches!(asset, AssetDocument::Texture(_))),
                    |ui| {
                        ui.selectable_value(&mut mode, index, name);
                    },
                );
            }
        });
    if mode != old_mode {
        settings.background_uniforms.intensity = 1.0;
        settings.background_uniforms.rotation = 0.0;
        settings.background = match mode {
            0 => BackgroundDocument::Color {
                color: [0.04, 0.05, 0.07, 1.0],
            },
            1 => {
                let top = [0.065, 0.085, 0.13, 1.0];
                let bottom = [0.025, 0.03, 0.045, 1.0];
                settings.background_uniforms.color_top = top;
                settings.background_uniforms.color_bottom = bottom;
                BackgroundDocument::Gradient { top, bottom }
            }
            2 => procedural_background(),
            _ => BackgroundDocument::Texture {
                texture: source
                    .assets
                    .iter()
                    .find(|(_, asset)| matches!(asset, AssetDocument::Texture(_)))
                    .expect("texture mode is enabled only with a texture")
                    .0
                    .clone(),
                rotation: 0.0,
                intensity: 1.0,
                mapping: myth_scene_io::BackgroundMappingDocument::Equirectangular,
            },
        };
        changed = true;
    }
    let mut background_edits = Vec::new();
    egui::CollapsingHeader::new("Background")
        .default_open(true)
        .show(ui, |ui| match &mut settings.background {
            BackgroundDocument::Color { color } => {
                changed |= color4_editor(ui, "Color", color);
            }
            BackgroundDocument::Gradient { .. } => {
                let mut top = settings.background_uniforms.color_top;
                let mut bottom = settings.background_uniforms.color_bottom;
                if color4_editor(ui, "Top", &mut top) {
                    background_edits.push(BackgroundEdit::TopColor(top));
                }
                if color4_editor(ui, "Bottom", &mut bottom) {
                    background_edits.push(BackgroundEdit::BottomColor(bottom));
                }
            }
            BackgroundDocument::Texture { texture, .. } => {
                let mut selected = Some(texture.clone());
                texture_choice(ui, "Background image", &mut selected, source, false);
                if let Some(selected) = selected
                    && *texture != selected
                {
                    *texture = selected;
                    changed = true;
                }
                ui.add(
                    egui::Label::new(RichText::new(texture.as_str()).small().color(MUTED))
                        .truncate(),
                )
                .on_hover_text(texture.as_str());
                let mut intensity = settings.background_uniforms.intensity;
                if number_editor(ui, "Intensity", &mut intensity, 0.05, 0.0..=1.0e6) {
                    background_edits.push(BackgroundEdit::Intensity(intensity));
                }
                let mut degrees = settings.background_uniforms.rotation.to_degrees();
                if number_editor(ui, "Rotation (degrees)", &mut degrees, 0.5, -360.0..=360.0) {
                    background_edits.push(BackgroundEdit::Rotation(degrees.to_radians()));
                }
            }
            BackgroundDocument::Procedural { sky } => {
                ui.weak("Procedural sky");
                changed |= number_editor(
                    ui,
                    "Sun intensity",
                    &mut sky.sun_intensity,
                    0.1,
                    0.0..=1.0e6,
                );
                changed |= number_editor(
                    ui,
                    "Moon intensity",
                    &mut sky.moon_intensity,
                    0.1,
                    0.0..=1.0e6,
                );
            }
        });
    for edit in background_edits {
        changed |= apply_background_edit(&mut settings, edit);
    }
    if changed {
        let mut document = source.clone();
        document.settings = settings;
        actions.push(UiAction::ReplaceDocument {
            label: "Edit scene settings".into(),
            document: Box::new(document),
        });
    }
}

fn texture_choice(
    ui: &mut Ui,
    label: &str,
    value: &mut Option<String>,
    document: &SceneDocument,
    optional: bool,
) {
    let selected = value.as_deref().unwrap_or(label).to_owned();
    display_name::combo_box(ui, label, &selected, |ui| {
        if optional {
            ui.selectable_value(value, None, "None");
        }
        for (id, asset) in &document.assets {
            if matches!(asset, AssetDocument::Texture(_)) {
                display_name::selectable_value(ui, value, Some(id.clone()), id, id);
            }
        }
    });
}

fn procedural_background() -> BackgroundDocument {
    let mut scene = myth::scene::Scene::new();
    scene
        .background
        .set_mode(myth::scene::background::BackgroundMode::Procedural(
            myth::scene::background::ProceduralSkyParams::default(),
        ));
    SceneSettingsDocument::capture(&scene, |_| {
        Err(myth_scene_io::SceneIoError::Invalid(
            "builtin sky has no texture references".into(),
        ))
    })
    .expect("builtin procedural sky is valid")
    .background
}

enum BackgroundEdit {
    TopColor([f32; 4]),
    BottomColor([f32; 4]),
    Intensity(f32),
    Rotation(f32),
}

/// Mode values and GPU uniforms are independently authorable in Scene IO. A
/// control edits the value actually rendered and synchronizes just that field;
/// inspecting a scene or editing its environment must not normalize the others.
fn apply_background_edit(settings: &mut SceneSettingsDocument, edit: BackgroundEdit) -> bool {
    match (&mut settings.background, edit) {
        (BackgroundDocument::Gradient { top, .. }, BackgroundEdit::TopColor(value)) => {
            *top = value;
            settings.background_uniforms.color_top = value;
        }
        (BackgroundDocument::Gradient { bottom, .. }, BackgroundEdit::BottomColor(value)) => {
            *bottom = value;
            settings.background_uniforms.color_bottom = value;
        }
        (BackgroundDocument::Texture { intensity, .. }, BackgroundEdit::Intensity(value)) => {
            *intensity = value;
            settings.background_uniforms.intensity = value;
        }
        (BackgroundDocument::Texture { rotation, .. }, BackgroundEdit::Rotation(value)) => {
            *rotation = value;
            settings.background_uniforms.rotation = value;
        }
        _ => return false,
    }
    true
}

fn vec3_editor(ui: &mut Ui, label: &str, value: &mut [f32; 3], speed: f64) -> bool {
    ui.label(label);
    let mut changed = false;
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            let width = ((ui.available_width() - 18.0) / 3.0).max(35.0);
            for (i, (axis, color)) in [
                ("X ", Color32::from_rgb(220, 134, 130)),
                ("Y ", Color32::from_rgb(146, 195, 134)),
                ("Z ", Color32::from_rgb(138, 164, 223)),
            ]
            .into_iter()
            .enumerate()
            {
                ui.scope(|ui| {
                    ui.visuals_mut().override_text_color = Some(color);
                    changed |= ui
                        .add_sized(
                            [width, 24.0],
                            egui::DragValue::new(&mut value[i])
                                .speed(speed)
                                .prefix(axis)
                                .max_decimals(3),
                        )
                        .changed();
                });
            }
        });
    });
    changed
}

fn number_editor(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    speed: f64,
    range: std::ops::RangeInclusive<f32>,
) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(value)
                .speed(speed)
                .range(range)
                .clamp_existing_to_range(false)
                .max_decimals(3),
        )
        .changed()
    })
    .inner
}

fn color3_editor(ui: &mut Ui, label: &str, color: &mut [f32; 3]) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut value = *color;
        let changed = ui.color_edit_button_rgb(&mut value).changed();
        if changed {
            *color = value;
        }
        changed
    })
    .inner
}

fn color4_editor(ui: &mut Ui, label: &str, color: &mut [f32; 4]) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut value = *color;
        let changed = ui.color_edit_button_rgba_unmultiplied(&mut value).changed();
        if changed {
            *color = value;
        }
        changed
    })
    .inner
}

fn assets_panel(ui: &mut Ui, state: &mut UiState, document: &SceneDocument) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("SCENE ASSETS")
                .size(11.0)
                .strong()
                .color(MUTED),
        );
        ui.separator();
        ui.add(
            egui::TextEdit::singleline(&mut state.asset_search)
                .hint_text("Filter assets...")
                .desired_width(230.0),
        );
        ui.weak(format!("{} resources", document.assets.len()));
        ui.selectable_value(&mut state.asset_list, false, "Tiles");
        ui.selectable_value(&mut state.asset_list, true, "List");
    });
    ui.separator();
    let query = state.asset_search.trim().to_lowercase();
    if !state.asset_list {
        egui::ScrollArea::vertical()
            .id_salt("asset_tiles")
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for (id, asset) in &document.assets {
                        let (kind, source) = asset_description(asset);
                        if !query.is_empty()
                            && !id.to_lowercase().contains(&query)
                            && !source.to_lowercase().contains(&query)
                            && !kind.to_lowercase().contains(&query)
                        {
                            continue;
                        }
                        let selected = state.selected_asset.as_ref() == Some(id);
                        let (rect, response) =
                            ui.allocate_exact_size(egui::vec2(136.0, 110.0), egui::Sense::click());
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(
                            rect,
                            4.0,
                            if selected {
                                Color32::from_rgb(40, 77, 73)
                            } else if response.hovered() {
                                Color32::from_rgb(47, 55, 61)
                            } else {
                                Color32::from_rgb(35, 39, 44)
                            },
                        );
                        let icon = rect.center_top() + egui::vec2(0.0, 30.0);
                        if let Some(color) = material_swatch(asset) {
                            painter.circle_filled(icon, 18.0, color);
                            painter.circle_stroke(icon, 18.0, egui::Stroke::new(1.0_f32, ACCENT));
                        } else {
                            painter.text(
                                icon,
                                egui::Align2::CENTER_CENTER,
                                kind,
                                egui::FontId::proportional(13.0),
                                ACCENT,
                            );
                        }
                        let galley = egui::WidgetText::from(display_name::short_name(id))
                            .into_galley(
                                ui,
                                Some(egui::TextWrapMode::Truncate),
                                120.0,
                                egui::TextStyle::Body,
                            );
                        painter.galley(
                            rect.min + egui::vec2(8.0, 62.0),
                            galley,
                            ui.visuals().text_color(),
                        );
                        painter.text(
                            rect.min + egui::vec2(8.0, 84.0),
                            egui::Align2::LEFT_TOP,
                            kind,
                            egui::FontId::proportional(11.0),
                            MUTED,
                        );
                        if response.clicked() {
                            state.selected_asset = Some(id.clone());
                            state.inspector = InspectorTab::Material;
                        }
                        response.on_hover_text(format!("{id}\n{source}"));
                    }
                });
            });
        return;
    }
    let content_width = ui.available_width();
    let asset_width = (content_width * 0.3).max(180.0);
    let type_width = 100.0;
    let source_width = (content_width - asset_width - type_width - 48.0).max(100.0);
    egui::ScrollArea::both()
        .id_salt("asset_scroll")
        .show(ui, |ui| {
            egui::Grid::new("asset_rows")
                .num_columns(3)
                .striped(true)
                .spacing([24.0, 6.0])
                .show(ui, |ui| {
                    ui.add_sized(
                        [asset_width, 20.0],
                        egui::Label::new(RichText::new("ASSET").color(MUTED)).truncate(),
                    );
                    ui.add_sized(
                        [type_width, 20.0],
                        egui::Label::new(RichText::new("TYPE").color(MUTED)).truncate(),
                    );
                    ui.add_sized(
                        [source_width, 20.0],
                        egui::Label::new(RichText::new("SOURCE").color(MUTED)).truncate(),
                    );
                    ui.end_row();
                    for (id, asset) in &document.assets {
                        let (kind, source) = asset_description(asset);
                        if !query.is_empty()
                            && !id.to_lowercase().contains(&query)
                            && !source.to_lowercase().contains(&query)
                            && !kind.to_lowercase().contains(&query)
                        {
                            continue;
                        }
                        if ui
                            .add_sized(
                                [asset_width, 20.0],
                                egui::Button::selectable(
                                    state.selected_asset.as_ref() == Some(id),
                                    display_name::short_name(id),
                                )
                                .truncate(),
                            )
                            .on_hover_text(id)
                            .clicked()
                        {
                            state.selected_asset = Some(id.clone());
                            state.inspector = InspectorTab::Material;
                        }
                        ui.add_sized(
                            [type_width, 20.0],
                            egui::Label::new(RichText::new(kind).color(ACCENT)).truncate(),
                        );
                        ui.add_sized(
                            [source_width, 20.0],
                            egui::Label::new(
                                RichText::new(display_name::compact_name(&source, 48)).color(MUTED),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&source);
                        ui.end_row();
                    }
                });
            if document.assets.is_empty() {
                ui.weak("No assets in this scene yet.");
            }
        });
}

fn material_swatch(asset: &AssetDocument) -> Option<Color32> {
    let AssetDocument::Material(material) = asset else {
        return None;
    };
    let material = match material {
        MaterialDocument::Gltf {
            overrides: Some(material),
            ..
        } => material,
        material => material,
    };
    let color = match material {
        MaterialDocument::Physical(material) => material.data.parameters.color,
        MaterialDocument::Phong(material) => material.parameters.color,
        MaterialDocument::Unlit(material) => material.parameters.color,
        _ => return None,
    };
    Some(egui::Rgba::from_rgba_unmultiplied(color[0], color[1], color[2], color[3]).into())
}

fn asset_description(asset: &AssetDocument) -> (&'static str, String) {
    match asset {
        AssetDocument::Texture(texture) => match texture {
            TextureDocument::Native { uri, .. } => ("Texture", format!("Native · {uri}")),
            TextureDocument::Image { uri, .. } | TextureDocument::Hdr { uri } => {
                ("Texture", uri.clone())
            }
            TextureDocument::Gltf { uri, .. } => ("Texture", format!("glTF · {uri}")),
            TextureDocument::Checkerboard { size, squares } => (
                "Texture",
                format!("Checkerboard · {size}px / {squares} squares"),
            ),
        },
        AssetDocument::Geometry(geometry) => match geometry {
            GeometryDocument::Native { uri, .. } => ("Geometry", format!("Native · {uri}")),
            GeometryDocument::GltfPrimitive { uri, node_index } => {
                ("Geometry", format!("{uri} · primitive {node_index}"))
            }
            GeometryDocument::Box { .. } => ("Geometry", "Box recipe".into()),
            GeometryDocument::Sphere { .. } => ("Geometry", "Sphere recipe".into()),
            GeometryDocument::Plane { .. } => ("Geometry", "Plane recipe".into()),
        },
        AssetDocument::Material(material) => (
            "Material",
            match material {
                MaterialDocument::Physical(_) => "Physical · authored parameters".into(),
                MaterialDocument::Unlit(_) => "Unlit · authored parameters".into(),
                MaterialDocument::Phong(_) => "Phong · authored parameters".into(),
                MaterialDocument::Custom(material) => format!("Custom · {}", material.codec),
                MaterialDocument::Gltf { uri, .. } => uri.clone(),
            },
        ),
        AssetDocument::Gaussian(source) => (
            "Gaussian",
            match source {
                myth_scene_io::GaussianSourceDocument::Ply { uri }
                | myth_scene_io::GaussianSourceDocument::Mgs { uri } => uri.clone(),
            },
        ),
        AssetDocument::SssProfile(_) => ("SSS profile", "Authored parameters".into()),
    }
}

#[cfg(test)]
mod tests {
    // Verify exact preservation of authored values rather than arithmetic.
    #![allow(clippy::float_cmp)]

    use super::*;

    #[test]
    fn edited_gradient_field_reaches_runtime_and_preserves_other_uniforms() {
        let original_bottom = [0.1, 0.2, 0.3, 1.0];
        let mut settings = SceneSettingsDocument {
            background: BackgroundDocument::Gradient {
                top: [1.0; 4],
                bottom: original_bottom,
            },
            ..Default::default()
        };
        settings.background_uniforms.color_top = [0.0; 4];
        settings.background_uniforms.color_bottom = [0.7, 0.6, 0.5, 1.0];
        settings.background_uniforms.intensity = 4.0;
        let original_uniforms = settings.background_uniforms.clone();
        let edited_top = [0.2, 0.4, 0.6, 1.0];
        assert!(apply_background_edit(
            &mut settings,
            BackgroundEdit::TopColor(edited_top)
        ));
        assert_eq!(
            settings.background,
            BackgroundDocument::Gradient {
                top: edited_top,
                bottom: original_bottom,
            }
        );
        assert_eq!(settings.background_uniforms.color_top, edited_top);
        assert_eq!(
            settings.background_uniforms.color_bottom,
            original_uniforms.color_bottom
        );
        assert_eq!(
            settings.background_uniforms.intensity,
            original_uniforms.intensity
        );

        let mut scene = myth::prelude::Scene::new();
        settings
            .apply(&mut scene, |_| unreachable!("gradient has no texture"))
            .unwrap();
        let captured =
            SceneSettingsDocument::capture(&scene, |_| unreachable!("gradient has no texture"))
                .unwrap();
        assert_eq!(captured.background, settings.background);
        assert_eq!(captured.background_uniforms, settings.background_uniforms);
    }

    #[test]
    fn texture_edits_sync_only_the_chosen_field() {
        let mut settings = SceneSettingsDocument {
            background: BackgroundDocument::Texture {
                texture: "sky".into(),
                intensity: 1.0,
                rotation: 0.25,
                mapping: myth_scene_io::BackgroundMappingDocument::Equirectangular,
            },
            ..Default::default()
        };
        settings.background_uniforms.intensity = 3.0;
        settings.background_uniforms.rotation = 0.5;
        let colors_before = (
            settings.background_uniforms.color_top,
            settings.background_uniforms.color_bottom,
        );
        assert!(apply_background_edit(
            &mut settings,
            BackgroundEdit::Intensity(5.0)
        ));
        let BackgroundDocument::Texture {
            intensity,
            rotation,
            ..
        } = settings.background
        else {
            panic!("texture mode changed")
        };
        assert_eq!(intensity, 5.0);
        assert_eq!(settings.background_uniforms.intensity, 5.0);
        assert_eq!(rotation, 0.25);
        assert_eq!(settings.background_uniforms.rotation, 0.5);
        assert!(apply_background_edit(
            &mut settings,
            BackgroundEdit::Rotation(1.0)
        ));
        let BackgroundDocument::Texture { rotation, .. } = settings.background else {
            panic!("texture mode changed")
        };
        assert_eq!(rotation, 1.0);
        assert_eq!(settings.background_uniforms.rotation, 1.0);
        assert_eq!(
            (
                settings.background_uniforms.color_top,
                settings.background_uniforms.color_bottom
            ),
            colors_before
        );
    }

    #[test]
    fn viewing_background_with_independent_uniforms_does_not_edit_it() {
        let mut document = SceneDocument::new();
        document.settings.background = BackgroundDocument::Gradient {
            top: [1.0; 4],
            bottom: [0.5; 4],
        };
        document.settings.background_uniforms.color_top = [0.2; 4];
        document.settings.background_uniforms.color_bottom = [0.3; 4];
        let context = egui::Context::default();
        let mut state = UiState::default();
        for _ in 0..3 {
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1440.0, 900.0),
                    )),
                    ..Default::default()
                },
                |root| {
                    let output = draw(
                        root,
                        &mut state,
                        UiInput {
                            document: &document,
                            selection: None,
                            path: None,
                            dirty: false,
                            busy: false,
                            playing: false,
                            can_undo: false,
                            can_redo: false,
                            error: None,
                            preview: None,
                        },
                    );
                    assert!(
                        output.actions.is_empty(),
                        "viewing properties must not normalize authored values"
                    );
                },
            );
        }
    }

    #[test]
    fn busy_old_document_does_not_reset_candidate_panel_selection_or_drafts() {
        use myth_scene_io::{
            AnimationPlayerDocument, BehaviorDocument, DayNightCycleParams, DayNightCycleState,
            behavior_json_value,
        };

        fn frame(
            context: &egui::Context,
            state: &mut UiState,
            document: &SceneDocument,
            busy: bool,
        ) {
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1440.0, 900.0),
                    )),
                    ..Default::default()
                },
                |root| {
                    let output = draw(
                        root,
                        state,
                        UiInput {
                            document,
                            selection: Some("player_b"),
                            path: None,
                            dirty: true,
                            busy,
                            playing: false,
                            can_undo: false,
                            can_redo: false,
                            error: None,
                            preview: None,
                        },
                    );
                    assert!(output.actions.is_empty());
                },
            );
        }

        fn panel_state(state: &UiState) -> (String, String, String) {
            (
                format!("{:?}", state.animation),
                format!("{:?}", state.material),
                format!("{:?}", state.logic),
            )
        }

        let mut original = SceneDocument::new();
        for id in ["player_a", "player_b"] {
            original.nodes.push(NodeDocument::new(id));
            original.roots.push(id.into());
        }
        original
            .animation
            .players
            .insert("player_a".into(), AnimationPlayerDocument::default());
        let mut candidate = original.clone();
        candidate
            .animation
            .players
            .insert("player_b".into(), AnimationPlayerDocument::default());
        candidate.behaviors.push(BehaviorDocument {
            type_id: "myth.day-night-cycle".into(),
            version: 1,
            params: behavior_json_value(&DayNightCycleParams::default()).unwrap(),
            state: Some(behavior_json_value(&DayNightCycleState::default()).unwrap()),
            node_refs: BTreeMap::new(),
            asset_refs: BTreeMap::new(),
        });
        original.validate().unwrap();
        candidate.validate().unwrap();

        let context = egui::Context::default();
        let mut state = UiState {
            dock: DockTab::Animation,
            inspector: InspectorTab::Logic,
            ..Default::default()
        };
        // A structural command has already selected the candidate's new player
        // and behavior, but its runtime has not replaced the open document yet.
        frame(&context, &mut state, &candidate, false);
        let selected_candidate = panel_state(&state);
        assert!(selected_candidate.0.contains("player: Some(\"player_b\")"));
        assert!(selected_candidate.2.contains("selected: Some(0)"));
        assert!(selected_candidate.2.contains("draft: Some("));

        for _ in 0..3 {
            frame(&context, &mut state, &original, true);
            assert_eq!(panel_state(&state), selected_candidate);
        }

        state.reconcile(&candidate);
        frame(&context, &mut state, &candidate, false);
        assert_eq!(panel_state(&state), selected_candidate);
        assert!(state.pending_panels().is_empty());
    }
}
