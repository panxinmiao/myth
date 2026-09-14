//! Ordinary Gaussian component authoring; playback behaviors retain their controls.

use egui::Ui;
use myth::prelude::{
    GaussianGridReveal, GaussianInstance, GaussianPresentation, GaussianRadialReveal,
    GaussianReveal, Vec3,
};
use myth_scene_io::SceneDocument;
use myth_scene_io::gaussian::{
    GaussianDocument, GaussianDotShapeDocument, GaussianLodDocument,
    GaussianNativeSurfaceModeDocument, GaussianRevealDocument,
};

/// The Grove owns all reveal and native lighting values, but leaves visibility
/// and LOD to the normal node/component Inspector.
#[must_use]
pub fn behavior_controls_component(document: &SceneDocument, node: &str) -> bool {
    document.behaviors.iter().any(|behavior| {
        behavior.enabled
            && behavior.type_id == showcase::editor_support::grove::TYPE_ID
            && behavior
                .node_refs
                .get("canopy")
                .is_some_and(|id| id == node)
    })
}

/// Return a validated authored edit. The enclosing Inspector publishes this
/// through the same undoable document transaction as lights and cameras.
pub fn draw(ui: &mut Ui, value: &mut GaussianDocument, managed: bool) -> bool {
    let mut candidate = value.clone();
    let mut changed = false;
    egui::CollapsingHeader::new("Gaussian surface").default_open(true).show(ui, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(&value.asset).small()).truncate()).on_hover_text(&value.asset);
        ui.weak("Use Visible above to show or hide this instance.");
        egui::ComboBox::from_id_salt("gaussian_lod").selected_text(match candidate.lod_constraint {
            GaussianLodDocument::Progressive => "Progressive detail",
            GaussianLodDocument::Adaptive => "Adaptive detail",
            GaussianLodDocument::CoarsestOnly => "Coarsest detail",
        }).show_ui(ui, |ui| {
            for (value, label) in [(GaussianLodDocument::Progressive, "Progressive detail"), (GaussianLodDocument::Adaptive, "Adaptive detail"), (GaussianLodDocument::CoarsestOnly, "Coarsest detail")] {
                changed |= ui.selectable_value(&mut candidate.lod_constraint, value, label).changed();
            }
        }).response.on_hover_text("Controls page selection for streamed Gaussian assets. Resident assets keep their current data.");
        if managed {
            ui.weak("Memory Grove controls this surface and its reveal during playback. Adjust its SceneLogic parameters, or disable that behavior to author a static surface.");
        }
        ui.add_enabled_ui(!managed, |ui| {
            changed |= ui.checkbox(&mut candidate.cast_shadows, "Cast Gaussian shadows").changed();
            let mut native = candidate.native_surface.mode == GaussianNativeSurfaceModeDocument::MaxDensityPlane;
            if ui.checkbox(&mut native, "Native lighting").on_hover_text("Allow scene lights, environment and shadows to illuminate the Gaussian surface.").changed() {
                candidate.native_surface.mode = if native { GaussianNativeSurfaceModeDocument::MaxDensityPlane } else { GaussianNativeSurfaceModeDocument::Disabled };
                changed = true;
            }
            ui.add_enabled_ui(native, |ui| {
                changed |= scalar(ui, "Surface alpha cutoff", &mut candidate.native_surface.alpha_cutoff, 0.0..=1.0, 0.005);
                let material = &mut candidate.native_surface.material;
                changed |= scalar(ui, "Roughness", &mut material.roughness, 0.0..=1.0, 0.01);
                changed |= scalar(ui, "Metalness", &mut material.metalness, 0.0..=1.0, 0.01);
                for (label, value) in [("Source radiance", &mut material.baked_radiance_strength), ("Direct light", &mut material.direct_strength), ("IBL", &mut material.ibl_strength), ("Ambient light", &mut material.ambient_strength)] {
                    changed |= scalar(ui, label, value, 0.0..=16.0, 0.02);
                }
                changed |= ui.checkbox(&mut material.receive_shadows, "Receive shadows").changed();
                ui.weak("Source radiance retains the source's baked lighting. The other strengths control added scene illumination.");
            });
            egui::CollapsingHeader::new("Reveal and points").default_open(true).show(ui, |ui| {
                changed |= draw_reveal(ui, &mut candidate.presentation.reveal);
            });
        });
    });
    if !changed {
        return false;
    }
    if let Err(error) = candidate.validate() {
        ui.colored_label(egui::Color32::LIGHT_RED, error.to_string());
        return false;
    }
    *value = candidate;
    true
}

fn draw_reveal(ui: &mut Ui, reveal: &mut GaussianRevealDocument) -> bool {
    let before_kind = match reveal {
        GaussianRevealDocument::None => 0,
        GaussianRevealDocument::Radial(_) => 1,
        GaussianRevealDocument::Grid(_) => 2,
    };
    let mut kind = before_kind;
    egui::ComboBox::from_id_salt("gaussian_reveal")
        .selected_text(["Full source", "Radial reveal", "Grid reveal"][kind])
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut kind, 0, "Full source");
            ui.selectable_value(&mut kind, 1, "Radial reveal");
            ui.selectable_value(&mut kind, 2, "Grid reveal");
        });
    let mut changed = kind != before_kind;
    if changed {
        *reveal = default_reveal(kind);
    }
    match reveal {
        GaussianRevealDocument::None => {}
        GaussianRevealDocument::Radial(radial) => {
            changed |= scalar(
                ui,
                "Reveal progress",
                &mut radial.progress,
                0.0..=1.0,
                0.005,
            );
            changed |= scalar(
                ui,
                "Reveal radius",
                &mut radial.end_radius,
                0.001..=1.0e6,
                0.05,
            );
            let mut points = matches!(radial.dot_shape, GaussianDotShapeDocument::Spherical { .. });
            if ui.checkbox(&mut points, "Spherical points").changed() {
                radial.dot_shape = if points {
                    GaussianDotShapeDocument::Spherical {
                        clamp_to_source: false,
                    }
                } else {
                    GaussianDotShapeDocument::ScaledSource
                };
                changed = true;
            }
            if points {
                changed |= scalar(ui, "Point radius", &mut radial.dot_size, 0.0..=1.0e3, 0.001);
                changed |= scalar(
                    ui,
                    "Point fraction",
                    &mut radial.dot_keep_fraction,
                    0.0..=1.0,
                    0.01,
                );
            } else {
                changed |= scalar(
                    ui,
                    "Initial splat scale",
                    &mut radial.dot_scale,
                    0.0..=1.0,
                    0.01,
                );
            }
            changed |= scalar(ui, "Lift", &mut radial.lift_height, 0.0..=1.0e6, 0.01);
            ui.weak("Progress is a static authored pose. Animate it with a behavior for playback.");
        }
        GaussianRevealDocument::Grid(grid) => {
            changed |= scalar(ui, "Reveal progress", &mut grid.progress, 0.0..=1.0, 0.005);
            changed |= scalar(
                ui,
                "Reveal radius",
                &mut grid.end_radius,
                0.001..=1.0e6,
                0.05,
            );
            changed |= scalar(ui, "Point radius", &mut grid.dot_size, 0.0..=1.0e3, 0.001);
            ui.weak("Grid timing and clipping values are retained in the scene document.");
        }
    }
    changed
}

fn default_reveal(kind: usize) -> GaussianRevealDocument {
    let mut instance = GaussianInstance::new(myth::resources::GaussianAssetHandle::default());
    instance.presentation = GaussianPresentation::new(match kind {
        1 => GaussianReveal::Radial(
            GaussianRadialReveal::new(Vec3::ZERO, 5.0).expect("valid default radial reveal"),
        ),
        2 => GaussianReveal::Grid(
            GaussianGridReveal::new(Vec3::ZERO, 5.0).expect("valid default grid reveal"),
        ),
        _ => GaussianReveal::None,
    });
    GaussianDocument::from_runtime(&instance, "source".into())
        .expect("valid default presentation")
        .presentation
        .reveal
}

fn scalar(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    speed: f64,
) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(value)
                .range(range)
                .clamp_existing_to_range(false)
                .speed(speed),
        )
        .changed()
    })
    .inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene_io::{BehaviorDocument, NodeDocument};

    #[test]
    fn only_an_enabled_grove_bound_to_this_canopy_owns_the_component() {
        let mut document = SceneDocument::new();
        document.nodes.push(NodeDocument::new("canopy"));
        document.roots.push("canopy".into());
        let mut behavior = BehaviorDocument::new(
            showcase::editor_support::grove::TYPE_ID,
            1,
            serde_json::json!({}),
        );
        behavior.node_refs.insert("canopy".into(), "other".into());
        document.behaviors.push(behavior);
        assert!(!behavior_controls_component(&document, "canopy"));
        document.behaviors[0]
            .node_refs
            .insert("canopy".into(), "canopy".into());
        assert!(behavior_controls_component(&document, "canopy"));
        document.behaviors[0].enabled = false;
        assert!(!behavior_controls_component(&document, "canopy"));
    }
}
