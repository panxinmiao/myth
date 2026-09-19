//! Material authoring uses the Inspector's draft and the normal Apply path.
use super::{UiAction, UiInput, UiState};
use crate::assets::materials::{editor, texture_picker, workbench::SampleShape};

pub(super) fn draw(
    ctx: &egui::Context,
    state: &mut UiState,
    input: &UiInput<'_>,
    actions: &mut Vec<UiAction>,
) {
    state.material_workbench.preview.requested = false;
    let mut open = state.material_workbench.open;
    if !open {
        return;
    }
    let editable = !input.busy && !input.playing;
    let structural = editable && state.pending_panels().is_empty();
    egui::Window::new("Material workbench")
        .id(egui::Id::new("material_workbench"))
        .open(&mut open)
        .default_size(egui::vec2(840.0, 660.0))
        .min_width(600.0)
        .resizable(true)
        .show(ctx, |ui| {
            let Some(id) = state.material_workbench.material.clone() else {
                ui.label("Select a material in Materials, then open the workbench.");
                return;
            };
            if !matches!(input.document.assets.get(&id), Some(myth_scene_io::AssetDocument::Material(_))) {
                ui.label("This material no longer exists. Open another material from Materials.");
                state.material_workbench.document = None;
                return;
            }
            let name = crate::assets::materials::library::material_name(input.document, &id).unwrap_or(&id);
            ui.heading(super::display_name::short_name(name));
            ui.small("Preview draft → Apply changes → Save to project library");
            ui.separator();
            let preview_width = (ui.available_width() * 0.38).clamp(190.0, 300.0);
            let properties_width = (ui.available_width() - preview_width - 24.0).max(290.0);
            ui.horizontal_top(|ui| {
                ui.allocate_ui_with_layout(egui::vec2(preview_width, 480.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(preview_width);
                    egui::ComboBox::from_id_salt("material_sample_shape")
                        .selected_text(match state.material_workbench.shape { SampleShape::Sphere => "Sphere", SampleShape::Cube => "Cube", SampleShape::Plane => "Plane" })
                        .show_ui(ui, |ui| {
                            for (shape, label) in [(SampleShape::Sphere,"Sphere"), (SampleShape::Cube,"Cube"), (SampleShape::Plane,"Plane")] {
                                ui.selectable_value(&mut state.material_workbench.shape, shape, label);
                            }
                        });
                    ui.checkbox(&mut state.material_workbench.scene_environment, "Use scene IBL");
                    crate::assets::workspace::preview_widget(ui, &mut state.material_workbench.preview);
                    ui.small("Independent studio lighting. Drag to orbit; scroll to zoom.");
                    if state.material.asset_has_draft(&id) {
                        ui.colored_label(egui::Color32::LIGHT_YELLOW, "Previewing draft. Apply to update the scene.");
                    }
                    if let Some(error) = &state.material_workbench.error {
                        ui.colored_label(egui::Color32::LIGHT_RED, error);
                    }
                    ui.separator();
                    for command in editor::draw_draft_actions(ui, &mut state.material, input.document, &id, editable) {
                        if let editor::MaterialCommand::ReplaceDocument {label, document} = command {
                            actions.push(UiAction::ApplyDocument {label, document});
                        }
                    }
                    if ui.add_enabled(structural && state.asset_library.project_root.is_some(), egui::Button::new("Save to project library"))
                        .on_disabled_hover_text("Open a project and apply or revert pending drafts first.").clicked() {
                        actions.push(UiAction::AssetLibrary(crate::assets::library::panel::LibraryCommand::SaveMaterial {material:id.clone()}));
                    }
                    ui.small("Creates a reusable material with its texture dependencies. Existing library assets remain unchanged.");
                });
                ui.separator();
                egui::ScrollArea::both().id_salt("material_workbench_properties")
                    .auto_shrink([false,false]).max_width(properties_width).max_height(ui.available_height().max(400.0))
                    .show(ui, |ui| {
                        ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.set_min_width(290.0);
                        egui::CollapsingHeader::new("Texture from asset library").show(ui, |ui| {
                            let pending = !state.pending_panels().is_empty();
                            actions.extend(texture_picker::draw(ui, &mut state.material_textures, input.document, &id, state.workbench.revision, editable, pending)
                                .into_iter().map(UiAction::MaterialTexture));
                        });
                        ui.separator();
                        let commands = editor::draw_in_workbench(ui, &mut state.material, input.document, input.selection, Some(&id), editable, structural);
                        for command in commands {
                            match command {
                                editor::MaterialCommand::ReplaceDocument {label,document} => actions.push(UiAction::ApplyDocument {label,document}),
                                editor::MaterialCommand::SelectAsset(id) => { state.selected_asset=Some(id.clone()); state.material_workbench.open_material(id); },
                                editor::MaterialCommand::ImportTexture {hdr} => actions.push(UiAction::ImportTexture {hdr,environment:false}),
                                editor::MaterialCommand::PreviewMaterial(_) => {},
                            }
                        }
                        });
                    });
            });
            state.material_workbench.prepare(&state.material, input.document);
        });
    state.material_workbench.open = open;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_center(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == label => {
                Some(text.pos + text.galley.size() * 0.5)
            }
            egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_center(shape, label)),
            _ => None,
        }
    }

    #[test]
    fn idle_workbench_preserves_scene_and_keeps_a_bounded_window() {
        let session = crate::scene::session::EditorSession::new(".".into()).unwrap();
        let material = session
            .document
            .assets
            .iter()
            .find_map(|(id, asset)| {
                matches!(
                    asset,
                    myth_scene_io::AssetDocument::Material(
                        myth_scene_io::MaterialDocument::Physical(_)
                    )
                )
                .then(|| id.clone())
            })
            .unwrap();
        let document = session.document.clone();
        let context = egui::Context::default();
        let mut state = UiState::default();
        state.material_workbench.open_material(material);
        let input = UiInput {
            document: &document,
            selection: session.selected.as_deref(),
            path: None,
            dirty: false,
            busy: false,
            playing: false,
            can_undo: false,
            can_redo: false,
            error: None,
            preview: None,
        };
        let mut settled = None;
        for frame in 0..80 {
            let output = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1440.0, 900.0),
                    )),
                    time: Some(f64::from(frame) / 60.0),
                    ..Default::default()
                },
                |ui| {
                    let mut actions = Vec::new();
                    draw(ui.ctx(), &mut state, &input, &mut actions);
                    assert!(actions.is_empty());
                },
            );
            let rect = context
                .memory(|memory| memory.area_rect(egui::Id::new("material_workbench")))
                .unwrap();
            if frame == 20 {
                settled = Some(rect);
            }
            if frame > 20 {
                for label in ["Base color", "Roughness", "Apply changes"] {
                    assert!(
                        output
                            .shapes
                            .iter()
                            .any(|item| text_center(&item.shape, label)
                                .is_some_and(|center| item.clip_rect.contains(center)
                                    && rect.contains(center))),
                        "{label} must be visible inside the workbench, not laid out past its right edge"
                    );
                }
                let previous = settled.unwrap();
                assert!(
                    (rect.width() - previous.width()).abs() < 1.0,
                    "workbench grew: {previous:?} -> {rect:?}"
                );
                assert!(
                    (rect.height() - previous.height()).abs() < 1.0,
                    "workbench height changed: {previous:?} -> {rect:?}"
                );
                assert!(
                    rect.width() < 1100.0,
                    "workbench must leave space for the scene"
                );
                assert!(rect.height() < 880.0, "workbench must fit the screen");
            }
        }
        assert!(state.material_workbench.document.is_some());
        assert!(state.pending_panels().is_empty());
        assert_eq!(session.document, document);
    }
}
