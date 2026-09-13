//! Host rendering preferences persisted with the editor project, not a scene.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RendererPreferences {
    pub anisotropy_clamp: u16,
}

impl Default for RendererPreferences {
    fn default() -> Self {
        Self {
            anisotropy_clamp: 4,
        }
    }
}

impl RendererPreferences {
    pub fn validate(&self) -> myth_scene_io::Result<()> {
        if !matches!(self.anisotropy_clamp, 1 | 2 | 4 | 8 | 16) {
            return Err(myth_scene_io::SceneIoError::Invalid(
                "Editor anisotropy must be 1, 2, 4, 8 or 16".into(),
            ));
        }
        Ok(())
    }

    pub fn apply(&self, renderer: &mut myth::renderer::Renderer) {
        if self.validate().is_ok() && renderer.settings().anisotropy_clamp != self.anisotropy_clamp
        {
            let mut settings = renderer.settings().clone();
            settings.anisotropy_clamp = self.anisotropy_clamp;
            renderer.update_settings(settings);
        }
    }
}

pub fn draw(ui: &mut egui::Ui, preferences: &mut RendererPreferences) {
    egui::CollapsingHeader::new("Project rendering").show(ui, |ui| {
        ui.label("Anisotropic texture filtering");
        egui::ComboBox::from_id_salt("project-anisotropy")
            .selected_text(format!("{}x", preferences.anisotropy_clamp)).show_ui(ui, |ui| {
                for value in [1, 2, 4, 8, 16] {
                    ui.selectable_value(&mut preferences.anisotropy_clamp, value, format!("{value}x"));
                }
            });
        ui.weak("Saved with the project. Desktop Portrait and Myth Orrery use 4x; scene files do not change this preference.");
    });
}
