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

#[derive(Clone, Debug, Default)]
pub struct UiState {
    pub mode: TransformMode,
    pub space: TransformSpace,
    hierarchy_search: String,
    asset_search: String,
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
}

#[derive(Debug)]
pub enum UiAction {
    New,
    Open,
    Save,
    SaveAs,
    ImportGltf,
    Add(AddKind),
    Select(Option<NodeId>),
    ReplaceDocument {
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

    egui::Panel::top("editor_menu").show_inside(root_ui, |ui| menu_bar(ui, &input, &mut actions));
    egui::Panel::top("editor_toolbar").show_inside(root_ui, |ui| {
        toolbar(ui, state, &input, &mut actions);
    });
    egui::Panel::bottom("editor_status").show_inside(root_ui, |ui| {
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
            if input.busy {
                ui.spinner();
                ui.label("Working...");
            } else if input.playing {
                ui.colored_label(ACCENT, "Preview running");
            } else {
                ui.colored_label(ACCENT, "Ready");
            }
            ui.separator();
            ui.weak(if input.dirty {
                "Unsaved changes"
            } else {
                "No pending changes"
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.weak(format!(
                    "{} nodes  /  {} assets",
                    input.document.nodes.len(),
                    input.document.assets.len()
                ));
            });
        });
    });
    egui::Panel::bottom("editor_assets")
        .resizable(true)
        .default_size(160.0)
        .size_range(85.0..=400.0)
        .show_inside(root_ui, |ui| {
            assets_panel(ui, state, input.document);
        });
    egui::Panel::left("editor_hierarchy")
        .resizable(true)
        .default_size(245.0)
        .size_range(175.0..=440.0)
        .show_inside(root_ui, |ui| {
            hierarchy_panel(ui, state, &input, &mut actions);
        });
    egui::Panel::right("editor_inspector")
        .resizable(true)
        .default_size(330.0)
        .size_range(280.0..=510.0)
        .show_inside(root_ui, |ui| {
            panel_heading(ui, "INSPECTOR");
            if input.playing {
                ui.weak("Stop preview to edit the scene.");
            }
            egui::ScrollArea::vertical()
                .id_salt("inspector_scroll")
                .show(ui, |ui| {
                    ui.add_enabled_ui(editable, |ui| {
                        inspector(ui, &input, &mut actions);
                    });
                });
        });

    let central = egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show_inside(root_ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.text(
                rect.left_top() + egui::vec2(15.0, 14.0),
                egui::Align2::LEFT_TOP,
                if input.playing {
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
                "Alt + left-drag: orbit  |  Middle / right-drag: pan  |  Scroll: zoom  |  F: frame",
                egui::FontId::proportional(11.0),
                Color32::from_gray(178),
            );
            response
        });
    let response = central.inner;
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
                egui::Button::new(if input.playing { "Stop" } else { "Play" }),
            )
            .clicked()
        {
            actions.push(UiAction::PlayStop);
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
                !input.busy && input.selection.is_some(),
                egui::Button::new("Frame selected"),
            )
            .clicked()
        {
            actions.push(UiAction::FrameSelected);
        }
    });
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
        let text = if node.visible {
            RichText::new(name)
        } else {
            RichText::new(name).color(MUTED)
        };
        let response = ui.selectable_label(input.selection == Some(node.id.as_str()), text);
        if response.clicked() {
            actions.push(UiAction::Select(Some(node.id.clone())));
        }
        if response.double_clicked() {
            actions.push(UiAction::Select(Some(node.id.clone())));
            actions.push(UiAction::FrameSelected);
        }
        response.on_hover_text(format!("{}\n{}", node_kind(node), node.id));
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
                        if camera.projection == ProjectionDocument::Orthographic
                            && camera.far.is_none()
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
                    let near_max = camera.far.map_or(1.0e6, |far| far - 0.001);
                    changed |= number_editor(
                        ui,
                        "Near",
                        &mut camera.near,
                        0.01,
                        0.001..=near_max.max(0.001),
                    );
                    if let Some(far) = &mut camera.far {
                        changed |=
                            number_editor(ui, "Far", far, 1.0, (camera.near + 0.001)..=1.0e9);
                    } else {
                        ui.weak("Far: infinite");
                    }
                    if input.document.active_camera.as_deref() == Some(&node.id) {
                        ui.colored_label(ACCENT, "Active scene camera");
                    } else if ui.button("Use as scene camera").clicked() {
                        active_camera = true;
                    }
                    ui.weak("The editor uses a separate navigation camera.");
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
            if let Some(texture) = &settings.environment.texture {
                ui.label("Environment texture");
                ui.add(egui::Label::new(RichText::new(texture).small().color(MUTED)).truncate())
                    .on_hover_text(texture);
            }
        });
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
                .max_decimals(3),
        )
        .changed()
    })
    .inner
}

fn color3_editor(ui: &mut Ui, label: &str, color: &mut [f32; 3]) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.color_edit_button_rgb(color).changed()
    })
    .inner
}

fn color4_editor(ui: &mut Ui, label: &str, color: &mut [f32; 4]) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.color_edit_button_rgba_unmultiplied(color).changed()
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
    });
    ui.separator();
    let query = state.asset_search.trim().to_lowercase();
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
                        ui.add_sized([asset_width, 20.0], egui::Label::new(id).truncate())
                            .on_hover_text(id);
                        ui.add_sized(
                            [type_width, 20.0],
                            egui::Label::new(RichText::new(kind).color(ACCENT)).truncate(),
                        );
                        ui.add_sized(
                            [source_width, 20.0],
                            egui::Label::new(RichText::new(&source).color(MUTED)).truncate(),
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
}
