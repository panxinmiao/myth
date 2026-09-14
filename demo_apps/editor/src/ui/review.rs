//! Read-only plans are reviewed before their application mutates editor state.
use egui::Context;

use crate::ui::display_name;
use crate::scene::recovery::CleanupPlan;
use crate::assets::reimport::ReimportPlan;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewChoice {
    Apply,
    Cancel,
}

#[must_use]
pub fn cleanup_dialog(ctx: &Context, plan: &CleanupPlan) -> Option<ReviewChoice> {
    let mut choice = None;
    egui::Modal::new(egui::Id::new("editor_cleanup_review")).show(ctx, |ui| {
        ui.set_width(560.0);
        ui.heading("Review recovery cleanup");
        ui.label(format!(
            "{} snapshots selected · {} KiB",
            plan.candidates().len(),
            plan.total_bytes() / 1024
        ));
        ui.label("Deleting snapshots cannot be undone. Formal scene files stay in place.");
        egui::ScrollArea::vertical()
            .max_height(330.0)
            .show(ui, |ui| {
                for snapshot in plan.candidates() {
                    let name = snapshot.manifest.original_scene_path.as_ref().map_or_else(
                        || "Untitled scene".into(),
                        |path| path.display().to_string(),
                    );
                    display_name::label(ui, &format!("Delete: {name}"))
                        .on_hover_text(snapshot.directory.display().to_string());
                }
                if !plan.retained().is_empty() {
                    ui.separator();
                    ui.label(format!(
                        "{} snapshots retained or protected",
                        plan.retained().len()
                    ));
                    for retained in plan.retained() {
                        ui.add(egui::Label::new(&retained.reason).truncate())
                            .on_hover_text(retained.snapshot.directory.display().to_string());
                    }
                }
            });
        ui.separator();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !plan.candidates().is_empty(),
                    egui::Button::new("Delete listed snapshots"),
                )
                .clicked()
            {
                choice = Some(ReviewChoice::Apply);
            }
            if ui.button("Cancel").clicked() {
                choice = Some(ReviewChoice::Cancel);
            }
        });
    });
    choice
}

#[must_use]
pub fn reimport_dialog(ctx: &Context, plan: &ReimportPlan) -> Option<ReviewChoice> {
    let mut choice = None;
    egui::Modal::new(egui::Id::new("editor_reimport_review")).show(ctx, |ui| {
        ui.set_width(580.0);
        ui.heading("Review model reimport");
        display_name::label(ui, &plan.source.display().to_string());
        ui.label(format!(
            "Nodes: {} added · {} removed · {} updated",
            plan.added_nodes.len(),
            plan.removed_nodes.len(),
            plan.updated_nodes.len()
        ));
        ui.label(format!(
            "Clips: {} added · {} removed · {} updated",
            plan.added_clips.len(),
            plan.removed_clips.len(),
            plan.updated_clips.len()
        ));
        ui.label(format!(
            "{} changed assets · {} preserved overrides",
            plan.changed_assets.len(),
            plan.preserved_overrides.len()
        ));
        egui::ScrollArea::vertical()
            .max_height(330.0)
            .show(ui, |ui| {
                for conflict in &plan.conflicts {
                    ui.colored_label(egui::Color32::from_rgb(242, 157, 137), conflict);
                }
                for (label, entries) in [
                    ("Add node", &plan.added_nodes),
                    ("Remove node", &plan.removed_nodes),
                    ("Update node", &plan.updated_nodes),
                    ("Add clip", &plan.added_clips),
                    ("Remove clip", &plan.removed_clips),
                    ("Update clip", &plan.updated_clips),
                    ("Change asset", &plan.changed_assets),
                    ("Keep override", &plan.preserved_overrides),
                ] {
                    for entry in entries {
                        let name = if label.ends_with("node") {
                            plan.node_label(entry)
                        } else if label.ends_with("clip") {
                            plan.clip_label(entry)
                        } else {
                            entry.clone()
                        };
                        ui.horizontal(|ui| {
                            ui.label(format!("{label}:"));
                            display_name::label(ui, &name);
                        });
                    }
                }
            });
        ui.separator();
        ui.label("Apply creates one Undo step. Source files are kept unchanged.");
        ui.horizontal(|ui| {
            if ui
                .add_enabled(plan.can_apply(), egui::Button::new("Apply reimport"))
                .clicked()
            {
                choice = Some(ReviewChoice::Apply);
            }
            if ui.button("Cancel").clicked() {
                choice = Some(ReviewChoice::Cancel);
            }
        });
    });
    choice
}
