//! Project-local navigation camera preferences; never part of the scene document.

use myth::scene::Camera;
use myth_scene_io::{
    AntiAliasingDocument, CameraDocument, FxaaQualityDocument, Result, SceneDocument,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EditorCameraSettings {
    pub inherit_scene_aa: bool,
    pub fov_degrees: f32,
    pub near: f32,
    pub anti_aliasing: AntiAliasingDocument,
}

impl Default for EditorCameraSettings {
    fn default() -> Self {
        Self {
            inherit_scene_aa: true,
            fov_degrees: 45.0,
            near: 0.05,
            anti_aliasing: AntiAliasingDocument::Fxaa {
                quality: FxaaQualityDocument::Medium,
            },
        }
    }
}

impl EditorCameraSettings {
    pub fn validate(&self) -> Result<()> {
        self.effective(None).validate()
    }

    #[must_use]
    pub fn effective(&self, active: Option<&CameraDocument>) -> CameraDocument {
        let mut document = CameraDocument::from_runtime(&Camera::new_perspective(45.0, 1.0, 0.05))
            .expect("valid navigation defaults");
        document.name = "Editor camera".into();
        document.fov_radians = self.fov_degrees.to_radians();
        document.near = self.near;
        document.anti_aliasing = if self.inherit_scene_aa {
            active.map_or_else(
                || self.anti_aliasing.clone(),
                |camera| camera.anti_aliasing.clone(),
            )
        } else {
            self.anti_aliasing.clone()
        };
        document
    }
}

pub fn draw(ui: &mut egui::Ui, settings: &mut EditorCameraSettings, document: &SceneDocument) {
    egui::CollapsingHeader::new("Editor camera").default_open(true).show(ui, |ui| {
        ui.weak("Navigation preferences saved with this project. Scene camera transforms and lens settings stay independent.");
        ui.checkbox(&mut settings.inherit_scene_aa, "Inherit AA from active scene camera");
        let active = document.active_camera.as_ref().and_then(|id| document.nodes.iter().find(|node| &node.id == id)).and_then(|node| node.camera.as_ref());
        if settings.inherit_scene_aa {
            if let Some(camera) = active {
                let label = match camera.anti_aliasing {
                    AntiAliasingDocument::None => "None",
                    AntiAliasingDocument::Fxaa { .. } => "FXAA",
                    AntiAliasingDocument::Msaa { .. } => "MSAA",
                    AntiAliasingDocument::MsaaFxaa { .. } => "MSAA + FXAA",
                    AntiAliasingDocument::Taa { .. } => "TAA",
                    AntiAliasingDocument::TaaFxaa { .. } => "TAA + FXAA",
                };
                ui.label(format!("Active scene AA: {label}"));
                if ui.button("Copy AA to editor override").clicked() {
                    settings.anti_aliasing.clone_from(&camera.anti_aliasing);
                    settings.inherit_scene_aa = false;
                }
            } else {
                ui.weak("No active scene camera; using the editor override below.");
            }
        }
        if !settings.inherit_scene_aa || active.is_none() {
            let mut camera = settings.effective(None);
            if crate::ui::render_settings::draw_camera_aa(ui, &mut camera) {
                settings.anti_aliasing = camera.anti_aliasing;
            }
        }
        ui.horizontal(|ui| {
            ui.label("Navigation FOV (degrees)");
            ui.add(egui::DragValue::new(&mut settings.fov_degrees).speed(0.1).range(1.0..=170.0).clamp_existing_to_range(false));
        });
        ui.horizontal(|ui| {
            ui.label("Navigation near clip");
            ui.add(egui::DragValue::new(&mut settings.near).speed(0.001).range(0.0001..=100.0).clamp_existing_to_range(false));
        });
        ui.weak("Exposure, environment and post-processing use the scene defaults in both views. Use Look through selected for the exact authored composition.");
        if ui.button("Reset editor camera settings").clicked() {
            *settings = EditorCameraSettings::default();
        }
    });
}
