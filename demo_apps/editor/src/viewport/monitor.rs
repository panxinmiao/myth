//! A live scene-camera image over the editor view; no authored camera edits.

use egui::{Color32, Rect, TextureId};

use super::camera::{CameraView, camera_rect};
use crate::ui::{UiInput, UiState};

#[derive(Clone, Debug)]
pub struct MonitorUiState {
    pub camera: CameraView,
    pub texture: Option<TextureId>,
    pub rendered_camera: Option<String>,
    pub rendered_scene: Option<u32>,
    pub status: Option<String>,
    /// Physical output size requested by the settled UI layout.
    pub requested_size: Option<[u32; 2]>,
}

impl Default for MonitorUiState {
    fn default() -> Self {
        Self {
            camera: CameraView::ActiveScene,
            texture: None,
            rendered_camera: None,
            rendered_scene: None,
            status: None,
            requested_size: None,
        }
    }
}

impl MonitorUiState {
    pub fn clear_image(&mut self) {
        self.texture = None;
        self.rendered_camera = None;
        self.rendered_scene = None;
    }
}

/// Returns whether this overlay owns the pointer; the main viewport must not
/// orbit, pick or zoom through either the image or its camera selector.
pub fn draw(ui: &mut egui::Ui, viewport: Rect, state: &mut UiState, input: &UiInput<'_>) -> bool {
    state.camera_monitor.requested_size = None;
    if !state.viewport_preferences.show_camera_monitor
        || input.playing
        || state.material_preview.is_some()
        || state.camera_view != CameraView::Editor
    {
        return false;
    }
    let Some(rect) = monitor_rect(viewport) else {
        return false;
    };
    let frame = egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(23, 27, 32, 248))
        .corner_radius(5)
        .inner_margin(6);
    let mut image_request = None;
    let group = ui.scope_builder(
        egui::UiBuilder::new()
            .id(egui::Id::new("camera_monitor_overlay"))
            .max_rect(rect),
        |ui| {
            frame
                .show(ui, |ui| {
                    ui.set_width((rect.width() - 12.0).max(1.0));
                    ui.horizontal(|ui| {
                        ui.strong("Camera monitor");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("×")
                                .on_hover_text(
                                    "Hide camera monitor. Reopen from the viewport camera menu.",
                                )
                                .clicked()
                            {
                                state.viewport_preferences.show_camera_monitor = false;
                            }
                        });
                    });
                    let label = match &state.camera_monitor.camera {
                        CameraView::ActiveScene | CameraView::Editor => {
                            "Active scene camera".to_owned()
                        }
                        CameraView::Camera(id) => input
                            .document
                            .nodes
                            .iter()
                            .find(|node| &node.id == id)
                            .map_or_else(
                                || "Missing camera".into(),
                                |node| {
                                    crate::ui::display_name::compact_name(
                                        node.name.as_deref().unwrap_or(id),
                                        26,
                                    )
                                },
                            ),
                    };
                    egui::ComboBox::from_id_salt("camera_monitor_camera")
                        .width(ui.available_width())
                        .selected_text(label)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.camera_monitor.camera,
                                CameraView::ActiveScene,
                                "Active scene camera",
                            );
                            for node in input
                                .document
                                .nodes
                                .iter()
                                .filter(|node| node.camera.is_some())
                            {
                                let name = node.name.as_deref().unwrap_or(&node.id);
                                ui.selectable_value(
                                    &mut state.camera_monitor.camera,
                                    CameraView::Camera(node.id.clone()),
                                    crate::ui::display_name::compact_name(name, 32),
                                )
                                .on_hover_text(name);
                            }
                        });
                    let camera_id = match &state.camera_monitor.camera {
                        CameraView::ActiveScene | CameraView::Editor => state
                            .runtime_cameras
                            .as_ref()
                            .and_then(|runtime| runtime.active_camera.as_deref()),
                        CameraView::Camera(id) => Some(id.as_str()),
                    };
                    let aspect = camera_id
                        .and_then(|id| state.runtime_cameras.as_ref()?.aspects.get(id))
                        .copied();
                    let (image_area, image_response) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), (rect.height() - 66.0).max(1.0)),
                        egui::Sense::hover(),
                    );
                    ui.painter().rect_filled(image_area, 0.0, Color32::BLACK);
                    if let Some(content) = aspect.and_then(|aspect| camera_rect(image_area, aspect))
                    {
                        let ppp = ui.ctx().pixels_per_point();
                        image_request = Some([
                            (content.width() * ppp).round().clamp(1.0, 960.0) as u32,
                            (content.height() * ppp).round().clamp(1.0, 960.0) as u32,
                        ]);
                        if let Some(texture) = state.camera_monitor.texture.filter(|_| {
                            state.camera_monitor.rendered_camera.as_deref() == camera_id
                        }) {
                            ui.painter().image(
                                texture,
                                content,
                                Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        } else {
                            ui.painter().text(
                                image_area.center(),
                                egui::Align2::CENTER_CENTER,
                                if state.camera_monitor.status.is_some() {
                                    "Camera preview unavailable"
                                } else {
                                    "Preparing camera view…"
                                },
                                egui::FontId::proportional(11.0),
                                Color32::LIGHT_GRAY,
                            );
                            if let Some(status) = &state.camera_monitor.status {
                                image_response.on_hover_text(status);
                            }
                        }
                    } else {
                        ui.painter().text(
                            image_area.center(),
                            egui::Align2::CENTER_CENTER,
                            "No valid scene camera",
                            egui::FontId::proportional(11.0),
                            Color32::LIGHT_GRAY,
                        );
                    }
                })
                .response
        },
    );
    if state.viewport_preferences.show_camera_monitor {
        state.camera_monitor.requested_size = image_request;
    }
    ui.input(|input| {
        input
            .pointer
            .interact_pos()
            .is_some_and(|pos| group.inner.rect.contains(pos))
    }) || egui::Popup::is_any_open(ui.ctx())
}

/// Keep the overlay within the image panel and clear of its top toolbar and
/// bottom navigation hint. Very small editor views temporarily omit it.
#[must_use]
pub fn monitor_rect(viewport: Rect) -> Option<Rect> {
    if !viewport.is_finite() || viewport.width() < 280.0 || viewport.height() < 260.0 {
        return None;
    }
    let width = (viewport.width() * 0.43).clamp(220.0, 360.0);
    let height = (viewport.height() * 0.48).clamp(165.0, 260.0);
    Some(Rect::from_min_size(
        egui::pos2(
            viewport.right() - width - 10.0,
            viewport.bottom() - height - 44.0,
        ),
        egui::vec2(width, height),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_layout_stays_inside_offset_and_portrait_editor_panels() {
        for size in [
            egui::vec2(280.0, 260.0),
            egui::vec2(400.0, 800.0),
            egui::vec2(1200.0, 700.0),
        ] {
            let panel = Rect::from_min_size(egui::pos2(245.0, 29.0), size);
            let monitor = monitor_rect(panel).unwrap();
            assert!(panel.contains_rect(monitor));
            assert!(monitor.top() >= panel.top() + 48.0);
            assert!(monitor.bottom() <= panel.bottom() - 40.0);
        }
        assert!(
            monitor_rect(Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(200.0, 200.0)
            ))
            .is_none()
        );
    }
}
