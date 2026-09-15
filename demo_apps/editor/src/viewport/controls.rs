//! Viewport-local tools and navigation preferences. These never edit the scene.

use egui::{Color32, Pos2, Rect, Response, Stroke, Ui, Vec2};
use serde::{Deserialize, Serialize};

use crate::ui::UiAction;
use crate::ui::UiInput;
use crate::ui::UiState;
use crate::viewport::camera::CameraAspect;
use crate::viewport::camera::CameraView;
use crate::viewport::interaction::TransformMode;
use crate::viewport::interaction::TransformSpace;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent persisted visibility preferences"
)]
pub struct ViewportPreferences {
    pub show_grid: bool,
    pub show_bounds: bool,
    pub show_cameras: bool,
    pub show_lights: bool,
    pub show_camera_monitor: bool,
    pub show_camera_paths: bool,
}

impl Default for ViewportPreferences {
    fn default() -> Self {
        Self {
            show_grid: true,
            show_bounds: true,
            show_cameras: true,
            show_lights: true,
            show_camera_monitor: true,
            show_camera_paths: true,
        }
    }
}

#[derive(Clone, Copy)]
enum Icon {
    Move,
    Rotate,
    Scale,
    Frame,
    Camera,
}

/// Draw over the existing scene response. A true result blocks scene pointer
/// input, including the outside click that dismisses an open viewport menu.
pub fn draw(
    ui: &mut Ui,
    viewport: Rect,
    state: &mut UiState,
    input: &UiInput<'_>,
    actions: &mut Vec<UiAction>,
) -> bool {
    let popup_was_open = egui::Popup::is_any_open(ui.ctx());
    let mut blocked = popup_was_open;
    let frame = egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(28, 32, 37, 240))
        .corner_radius(5)
        .inner_margin(4);
    if !input.playing && state.material_preview.is_none() {
        let rect = Rect::from_min_size(
            viewport.min + egui::vec2(10.0, 10.0),
            egui::vec2(286.0, 36.0),
        );
        let group = ui.scope_builder(
            egui::UiBuilder::new()
                .id(egui::Id::new("viewport_transform_tools"))
                .max_rect(rect),
            |ui| {
                frame
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(3.0, 0.0);
                        ui.horizontal(|ui| {
                            ui.add_enabled_ui(!input.busy, |ui| {
                                for (mode, icon, tip) in [
                                    (TransformMode::Translate, Icon::Move, "Move (W)"),
                                    (TransformMode::Rotate, Icon::Rotate, "Rotate (E)"),
                                    (TransformMode::Scale, Icon::Scale, "Scale (R)"),
                                ] {
                                    if icon_button(ui, icon, state.mode == mode, tip).clicked() {
                                        state.mode = mode;
                                    }
                                }
                                ui.separator();
                                ui.selectable_value(
                                    &mut state.space,
                                    TransformSpace::Local,
                                    "Local",
                                )
                                .on_hover_text("Transform along the object's local axes.");
                                ui.selectable_value(
                                    &mut state.space,
                                    TransformSpace::World,
                                    "World",
                                )
                                .on_hover_text("Transform along the scene's world axes.");
                                ui.separator();
                                ui.add_enabled_ui(
                                    input.selection.is_some()
                                        && state.camera_view == CameraView::Editor,
                                    |ui| {
                                        if icon_button(ui, Icon::Frame, false, "Frame selected (F)")
                                            .clicked()
                                        {
                                            actions.push(UiAction::FrameSelected);
                                        }
                                    },
                                );
                            });
                        });
                    })
                    .response
            },
        );
        blocked |= pointer_inside(ui, group.inner.rect);
    }
    let rect = Rect::from_min_size(
        egui::pos2(viewport.right() - 46.0, viewport.top() + 10.0),
        egui::vec2(36.0, 36.0),
    );
    let group = ui.scope_builder(
        egui::UiBuilder::new()
            .id(egui::Id::new("viewport_view_tools"))
            .max_rect(rect),
        |ui| {
            frame
                .show(ui, |ui| {
                    let response = icon_button(
                        ui,
                        Icon::Camera,
                        false,
                        "Viewport camera, aspect and helpers",
                    );
                    egui::Popup::menu(&response)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            ui.set_width(300.0);
                            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                            view_menu(ui, state, input, actions);
                        });
                })
                .response
        },
    );
    blocked |= pointer_inside(ui, group.inner.rect);
    blocked || egui::Popup::is_any_open(ui.ctx())
}

fn pointer_inside(ui: &Ui, rect: Rect) -> bool {
    ui.input(|input| {
        input
            .pointer
            .interact_pos()
            .is_some_and(|position| rect.contains(position))
    })
}

fn view_menu(ui: &mut Ui, state: &mut UiState, input: &UiInput<'_>, actions: &mut Vec<UiAction>) {
    if let Some(id) = &state.material_preview {
        ui.label(format!(
            "Material: {}",
            crate::ui::display_name::short_name(id)
        ));
        if ui
            .add_enabled(!input.busy, egui::Button::new("Back to scene"))
            .clicked()
        {
            actions.push(UiAction::CloseMaterialPreview);
            ui.close();
        }
        return;
    }
    ui.strong("Camera");
    ui.add_enabled_ui(!input.busy, |ui| {
        ui.selectable_value(&mut state.camera_view, CameraView::Editor, "Editor camera");
        ui.selectable_value(&mut state.camera_view, CameraView::ActiveScene, "Active scene camera");
        egui::ScrollArea::vertical().id_salt("viewport_camera_list").max_height(180.0).show(ui, |ui| {
            for node in input.document.nodes.iter().filter(|node| node.camera.is_some()) {
                let name = node.name.as_deref().unwrap_or(&node.id);
                ui.selectable_value(&mut state.camera_view, CameraView::Camera(node.id.clone()), crate::ui::display_name::short_name(name))
                    .on_hover_text(format!("{name}\n{}", node.id));
            }
        });
        if let Some(node) = input.selection.and_then(|id| input.document.nodes.iter().find(|node| node.id == id && node.camera.is_some())) {
            if ui.button("Look through selected").clicked() { state.camera_view = CameraView::Camera(node.id.clone()); }
            if ui.add_enabled(!input.playing && state.pending_panels().is_empty(), egui::Button::new("Align camera to editor view"))
                .on_hover_text("Copy the editor camera pose to the selected camera, keeping its lens settings.").clicked() {
                actions.push(UiAction::AlignCameraToView(node.id.clone()));
            }
        }
    });
    ui.separator();
    ui.strong("Aspect");
    ui.add_enabled_ui(
        !input.busy && state.camera_view != CameraView::Editor,
        |ui| {
            ui.selectable_value(
                &mut state.camera_aspect,
                CameraAspect::Fixed,
                "Camera aspect",
            );
            ui.selectable_value(
                &mut state.camera_aspect,
                CameraAspect::Viewport,
                "Fit viewport",
            );
        },
    );
    ui.separator();
    ui.strong("Helpers");
    ui.checkbox(&mut state.viewport_preferences.show_grid, "Grid");
    ui.checkbox(
        &mut state.viewport_preferences.show_bounds,
        "Selection bounds",
    );
    ui.checkbox(&mut state.viewport_preferences.show_cameras, "Cameras");
    ui.checkbox(&mut state.viewport_preferences.show_lights, "Lights");
    ui.checkbox(
        &mut state.viewport_preferences.show_camera_paths,
        "Camera motion path",
    );
    crate::viewport::camera_path_ui::draw_controls(ui, &mut state.camera_path);
    ui.separator();
    ui.checkbox(
        &mut state.viewport_preferences.show_camera_monitor,
        "Camera monitor",
    );
    ui.weak("The camera monitor is shown over the editor view while editing.");
    if input.playing {
        ui.weak("Helpers are hidden during scene playback.");
    }
}

fn icon_button(ui: &mut Ui, icon: Icon, selected: bool, tooltip: &str) -> Response {
    let response = ui.add(
        egui::Button::new("")
            .min_size(egui::vec2(28.0, 28.0))
            .selected(selected),
    );
    let visuals = ui.style().interact_selectable(&response, selected);
    paint_icon(
        ui.painter(),
        response.rect.center(),
        icon,
        Stroke::new(1.6_f32, visuals.fg_stroke.color),
    );
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, ui.is_enabled(), selected, tooltip)
    });
    response.on_hover_text(tooltip)
}

fn paint_icon(painter: &egui::Painter, center: Pos2, icon: Icon, stroke: Stroke) {
    let point = |x, y| center + egui::vec2(x, y);
    let line = |a: Vec2, b: Vec2| {
        painter.line_segment([center + a, center + b], stroke);
    };
    match icon {
        Icon::Move => {
            painter.arrow(point(-7.0, 6.0), egui::vec2(13.0, 0.0), stroke);
            painter.arrow(point(-7.0, 6.0), egui::vec2(0.0, -13.0), stroke);
            painter.arrow(point(-7.0, 6.0), egui::vec2(10.0, -10.0), stroke);
        }
        Icon::Rotate => {
            let points: Vec<_> = (0_u16..=16)
                .map(|i| {
                    let angle = f32::from(i) * std::f32::consts::TAU / 20.0;
                    center + egui::vec2(angle.cos(), angle.sin()) * 7.0
                })
                .collect();
            painter.add(egui::Shape::line(points, stroke));
            line(egui::vec2(0.0, -8.0), egui::vec2(3.0, -6.0));
            line(egui::vec2(3.0, -6.0), egui::vec2(5.0, -10.0));
        }
        Icon::Scale => {
            painter.rect_stroke(
                Rect::from_center_size(point(-4.0, 4.0), egui::vec2(6.0, 6.0)),
                0,
                stroke,
                egui::StrokeKind::Inside,
            );
            painter.arrow(center, egui::vec2(7.0, -7.0), stroke);
        }
        Icon::Frame => {
            for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                painter.line_segment([point(x * 3.0, y * 8.0), point(x * 8.0, y * 8.0)], stroke);
                painter.line_segment([point(x * 8.0, y * 8.0), point(x * 8.0, y * 3.0)], stroke);
            }
            painter.circle_filled(center, 1.5, stroke.color);
        }
        Icon::Camera => {
            painter.rect_stroke(
                Rect::from_center_size(center, egui::vec2(18.0, 12.0)),
                2,
                stroke,
                egui::StrokeKind::Inside,
            );
            painter.circle_stroke(center, 3.5, stroke);
            line(egui::vec2(-4.0, -8.0), egui::vec2(3.0, -8.0));
        }
    }
}
