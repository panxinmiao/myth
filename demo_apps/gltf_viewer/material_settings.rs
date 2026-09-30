//! Material pipeline controls for the viewer's inspector.

use myth::prelude::{AlphaMode, PhysicalMaterial, Side};

/// Draw inside the inspector's two-column grid. Edit snapshots so UI callbacks
/// never nest settings/uniform write guards on the same publication gate.
pub(super) fn show(ui: &mut egui::Ui, material: &PhysicalMaterial) {
    let original_settings = material.settings();
    let mut settings = original_settings;
    let original_cutoff = material.alpha_test();
    let mut cutoff = original_cutoff;

    ui.label("Side");
    egui::ComboBox::from_id_salt("side_combo")
        .selected_text(format!("{:?}", settings.side))
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut settings.side, Side::Front, "Front");
            ui.selectable_value(&mut settings.side, Side::Back, "Back");
            ui.selectable_value(&mut settings.side, Side::Double, "Double");
        });
    ui.end_row();

    ui.label("Alpha Mode:");
    egui::ComboBox::from_id_salt("alpha_mode_combo")
        .selected_text(match settings.alpha_mode {
            AlphaMode::Opaque => "Opaque",
            AlphaMode::Mask => "Mask",
            AlphaMode::Blend => "Blend",
            AlphaMode::BlendMask => "Blend Mask",
        })
        .show_ui(ui, |ui| {
            for (mode, label) in [
                (AlphaMode::Opaque, "Opaque"),
                (AlphaMode::Mask, "Mask"),
                (AlphaMode::Blend, "Blend"),
                (AlphaMode::BlendMask, "Blend Mask"),
            ] {
                ui.selectable_value(&mut settings.alpha_mode, mode, label);
            }
        });

    if matches!(settings.alpha_mode, AlphaMode::Mask | AlphaMode::BlendMask) {
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut cutoff)
                    .speed(0.01)
                    .range(0.0..=1.0)
                    .prefix("Cutoff: "),
            );
            ui.checkbox(&mut settings.alpha_to_coverage, "A2C");
        });
    }
    ui.end_row();

    ui.label("Depth:");
    ui.horizontal(|ui| {
        ui.checkbox(&mut settings.depth_test, "Test");
        ui.checkbox(&mut settings.depth_write, "Write");
    });
    ui.end_row();

    // Publish separately: both mutations acquire the same publication gate.
    if settings != original_settings {
        *material.settings_mut() = settings;
    }
    #[expect(
        clippy::float_cmp,
        reason = "Publish every actual UI edit, including changes smaller than an epsilon"
    )]
    if cutoff != original_cutoff {
        material.set_alpha_test(cutoff);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "material_settings_tests.rs"]
mod tests;
