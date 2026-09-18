//! Object/action selection and a fixed, compact section toolbar.

use super::{SequenceUiState, display_name};
use myth_scene_io::{SceneDocument, SequenceSectionDocument, SequenceTrackDocument};

fn player_name<'a>(document: &'a SceneDocument, id: &'a str) -> &'a str {
    document
        .nodes
        .iter()
        .find(|node| node.id == id)
        .and_then(|node| node.name.as_deref())
        .filter(|name| !name.is_empty())
        .unwrap_or(id)
}

fn animation_picker(
    ui: &mut egui::Ui,
    id: &str,
    document: &SceneDocument,
    player_id: &str,
    action: &mut String,
    filter: &mut String,
) {
    egui::ComboBox::from_id_salt(id)
        .width(180.0)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .selected_text(display_name::compact_name(
            if action.is_empty() {
                "Choose animation"
            } else {
                action
            },
            26,
        ))
        .truncate()
        .show_ui(ui, |ui| {
            ui.add(
                egui::TextEdit::singleline(filter)
                    .hint_text("Search animations")
                    .desired_width(230.0),
            );
            let query = filter.trim().to_lowercase();
            let mut count = 0;
            if let Some(player) = document.animation.players.get(player_id) {
                for (key, binding) in &player.actions {
                    let clip = document.animation.clips.get(&binding.clip);
                    let name = clip.map_or(binding.clip.as_str(), |clip| clip.name.as_str());
                    if !query.is_empty()
                        && !key.to_lowercase().contains(&query)
                        && !name.to_lowercase().contains(&query)
                    {
                        continue;
                    }
                    count += 1;
                    let duration = clip.map_or(0.0, |clip| clip.duration);
                    let label =
                        format!("{} · {duration:.2} s", display_name::compact_name(key, 32));
                    if ui
                        .push_id(key, |ui| ui.selectable_value(action, key.clone(), label))
                        .inner
                        .on_hover_text(format!(
                            "Action: {key}\nSource clip: {name}\nClip ID: {}\nObject: {}",
                            binding.clip,
                            player_name(document, player_id)
                        ))
                        .clicked()
                    {
                        ui.close();
                    }
                }
            }
            if count == 0 {
                ui.weak("No matching animations on this object.");
            }
        })
        .response
        .on_hover_text(format!(
            "{action}\nAnimations bound to {}. This is not the asset library.",
            player_name(document, player_id)
        ));
}

fn settings_menu(ui: &mut egui::Ui, label: &str, contents: impl FnOnce(&mut egui::Ui)) {
    egui::containers::menu::MenuButton::new(label)
        .config(
            egui::containers::menu::MenuConfig::new()
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
        )
        .ui(ui, contents);
}

pub(super) fn draw_track_tools(
    ui: &mut egui::Ui,
    state: &mut SequenceUiState,
    document: &SceneDocument,
    editable: bool,
) {
    ui.add_enabled_ui(editable, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Object");
            let name = state
                .add_player
                .as_deref()
                .map_or("Choose animated object", |id| player_name(document, id));
            egui::ComboBox::from_id_salt("sequence_add_player")
                .width(180.0)
                .selected_text(display_name::compact_name(name, 26))
                .truncate()
                .show_ui(ui, |ui| {
                    for id in document.animation.players.keys() {
                        display_name::selectable_value(
                            ui,
                            &mut state.add_player,
                            Some(id.clone()),
                            id,
                            player_name(document, id),
                        )
                        .on_hover_text(format!("Object ID: {id}"));
                    }
                });
            if ui
                .add_enabled(
                    state
                        .add_player
                        .as_ref()
                        .is_some_and(|id| document.animation.players.contains_key(id)),
                    egui::Button::new("Add track"),
                )
                .clicked()
            {
                let id = format!("track-{}", uuid::Uuid::new_v4());
                let player = state.add_player.clone().expect("chosen object");
                state
                    .draft
                    .as_mut()
                    .expect("shown draft")
                    .sequence
                    .tracks
                    .push(SequenceTrackDocument {
                        id: id.clone(),
                        name: player_name(document, &player).into(),
                        player,
                        sections: vec![],
                    });
                state.track = Some(id);
                state.section = None;
                state.action_filter.clear();
            }
    ui.menu_button("How to add animations", |ui| {
        ui.set_max_width(360.0);
        ui.label("A track belongs to an animated object. A section places one of its bound animations on this timeline.");
        ui.separator();
        ui.label("glTF / GLB: import the model; its animations belong to the imported root object.");
        ui.label("Built-in motions: select a library character, open Library → Built-in → Motions, then Apply to selected character. Repeat for each motion; previous motions remain available.");
        ui.label("Custom animation: create a clip in Clips → Authoring. Existing source clips can be bound in Clips → Playback / startup → Startup / actions.");
        ui.weak("Apply or revert this sequence draft before editing source animations. Arbitrary skeleton retargeting is not automatic.");
    });
        });
    });
    let Some(draft) = &mut state.draft else {
        return;
    };
    let Some(track) = draft
        .sequence
        .tracks
        .iter_mut()
        .find(|track| state.track.as_ref() == Some(&track.id))
    else {
        ui.weak(if document.animation.players.is_empty() {
            "No animated objects. Import a model, apply a motion, or create a clip first."
        } else {
            "Choose an object and add a track, or select an existing track below."
        });
        return;
    };
    let mut remove = false;
    ui.add_enabled_ui(editable, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Track:");
            display_name::label(ui, &track.name);
            settings_menu(ui, "Track settings", |ui| {
                ui.label(format!("Object: {}", player_name(document, &track.player)));
                ui.add(egui::TextEdit::singleline(&mut track.name).desired_width(200.0));
                if ui.button("Delete track").on_hover_text("Remove this track and its sections from the draft. Source animations and objects are kept.").clicked() {
                    remove = true;
                    ui.close();
                }
            });
            let player = document.animation.players.get(&track.player);
            if !state.add_action.as_ref().is_some_and(|action| player.is_some_and(|player| player.actions.contains_key(action))) {
                state.add_action = player.and_then(|player| player.actions.keys().next()).cloned();
                state.action_filter.clear();
            }
            ui.label("Animation");
            let mut action = state.add_action.clone().unwrap_or_default();
            animation_picker(ui, "sequence_add_action", document, &track.player, &mut action, &mut state.action_filter);
            state.add_action = (!action.is_empty()).then_some(action);
            let clip = state.add_action.as_ref().and_then(|action| player?.actions.get(action))
                .and_then(|action| document.animation.clips.get(&action.clip));
            let start = track.sections.iter().map(|section| section.end).fold(0.0_f32, f32::max);
            if ui.add_enabled(clip.is_some_and(|clip| clip.duration > 0.0), egui::Button::new("Add section"))
                .on_hover_text(format!("Append the chosen animation at {start:.2} s. Select the new section to edit its timing."))
                .on_disabled_hover_text("Choose an animation with a positive duration. Use How to add animations if it is missing.").clicked()
                && let Some(clip) = clip {
                let end = start + clip.duration;
                let id = format!("section-{}", uuid::Uuid::new_v4());
                track.sections.push(SequenceSectionDocument { id: id.clone(), action: state.add_action.clone().expect("chosen animation"),
                    start, end, source_start: 0.0, source_end: None, speed: 1.0, looping: false, fade_in: 0.0, fade_out: 0.0 });
                draft.sequence.duration = draft.sequence.duration.max(end);
                state.section = Some(id);
            }
        });
    });
    if remove {
        draft
            .sequence
            .tracks
            .retain(|track| state.track.as_ref() != Some(&track.id));
        state.track = draft.sequence.tracks.first().map(|track| track.id.clone());
        state.section = None;
    }
}

pub(super) fn draw_sequence_settings(
    ui: &mut egui::Ui,
    state: &mut SequenceUiState,
    editable: bool,
) {
    let Some(draft) = &mut state.draft else {
        return;
    };
    ui.add_enabled_ui(editable, |ui| {
        settings_menu(ui, "Sequence settings", |ui| {
            ui.label("Name");
            ui.add(egui::TextEdit::singleline(&mut draft.sequence.name).desired_width(220.0));
            ui.add(
                egui::DragValue::new(&mut draft.sequence.duration)
                    .range(0.001..=86400.0)
                    .speed(0.1)
                    .prefix("Duration ")
                    .suffix(" s"),
            );
            ui.checkbox(&mut draft.sequence.looping, "Loop sequence");
            ui.checkbox(&mut draft.active, "Active in Play Scene");
        });
    });
}

pub(super) fn draw_section_tools(
    ui: &mut egui::Ui,
    state: &mut SequenceUiState,
    document: &SceneDocument,
    editable: bool,
) {
    let selected = state
        .draft
        .as_mut()
        .and_then(|draft| {
            draft
                .sequence
                .tracks
                .iter_mut()
                .find(|track| state.track.as_ref() == Some(&track.id))
        })
        .and_then(|track| {
            track
                .sections
                .iter_mut()
                .find(|section| state.section.as_ref() == Some(&section.id))
                .map(|section| (&track.player, section))
        });
    let mut remove = false;
    ui.horizontal(|ui| {
        let Some((player, section)) = selected else {
            ui.add(egui::Label::new(egui::RichText::new("Select a section to edit; right-click for actions.").weak()).truncate());
            return;
        };
        ui.add_enabled_ui(editable, |ui| {
            settings_menu(ui, "Section settings", |ui| {
                ui.set_width(320.0);
                ui.label(format!("Object: {}", player_name(document, player)));
                ui.label("Source animation");
                animation_picker(ui, "sequence_section_action", document, player, &mut section.action, &mut state.action_filter);
                ui.horizontal_wrapped(|ui| {
                    for (label, value) in [("Start ", &mut section.start), ("End ", &mut section.end)] {
                        ui.add(egui::DragValue::new(value).range(0.0..=86400.0).speed(0.05).prefix(label).suffix(" s"));
                    }
                    ui.checkbox(&mut section.looping, "Loop section");
                });
                ui.collapsing("Source range, speed and transitions", |ui| {
                    ui.add(egui::DragValue::new(&mut section.source_start).range(0.0..=86400.0).speed(0.05).prefix("Source start ").suffix(" s"));
                    ui.horizontal_wrapped(|ui| {
                        let mut limited = section.source_end.is_some();
                        if ui.checkbox(&mut limited, "Source end").changed() {
                            section.source_end = limited.then(|| document.animation.players.get(player).and_then(|player| player.actions.get(&section.action))
                                .and_then(|action| document.animation.clips.get(&action.clip)).map_or(section.source_start + 1.0, |clip| clip.duration));
                        }
                        if let Some(end) = &mut section.source_end {
                            ui.add(egui::DragValue::new(end).range(0.0..=86400.0).speed(0.05).suffix(" s"));
                        }
                    });
                    ui.add(egui::DragValue::new(&mut section.speed).range(0.001..=100.0).speed(0.05).prefix("Speed ").suffix("×"));
                    ui.horizontal_wrapped(|ui| {
                        for (label, value) in [("Fade in ", &mut section.fade_in), ("Fade out ", &mut section.fade_out)] {
                            ui.add(egui::DragValue::new(value).range(0.0..=86400.0).speed(0.05).prefix(label).suffix(" s"));
                        }
                    });
                    ui.weak("Crossfades require matching bindings and overlapping sections. Both fade durations must equal the overlap.");
                });
                ui.weak("Close this menu, then Apply sequence to save the draft.");
            });
            remove = ui.button("Delete section").on_hover_text("Remove only this timeline instance and its connected transitions. Apply sequence to commit; Revert to discard.").clicked();
        });
        ui.add(egui::Label::new(format!("{} · {:.2}–{:.2} s", section.action, section.start, section.end)).truncate())
            .on_hover_text(&section.action);
    });
    if remove {
        state.delete_selected_section();
    }
}
