//! Sequence drafts and transport commands. Sampling belongs to the isolated
//! preview; a draft becomes a scene change only through an explicit Apply.

use myth_scene_io::{
    AnimationSequenceDocument, SceneDocument, SequenceSectionDocument, SequenceTrackDocument,
};

use crate::ui::display_name;

mod timeline;

#[derive(Clone, Debug, PartialEq)]
pub struct SequencePreviewStatus {
    pub sequence: String,
    pub time: f32,
    pub duration: f32,
    pub playing: bool,
}

#[derive(Debug)]
pub enum SequenceCommand {
    Apply {
        label: String,
        document: Box<SceneDocument>,
        expected_revision: u64,
    },
    Begin {
        sequence: String,
        time: f32,
        playing: bool,
    },
    Seek {
        time: f32,
    },
    TogglePlayback,
    End,
}

#[derive(Clone, Debug, PartialEq)]
struct Draft {
    id: String,
    sequence: AnimationSequenceDocument,
    active: bool,
}

#[derive(Clone, Debug)]
pub struct SequenceUiState {
    /// Refreshed by the host from the authored scene before drawing.
    pub revision: u64,
    pub preview: Option<SequencePreviewStatus>,
    pub selected: Option<String>,
    draft: Option<Draft>,
    source: Option<Draft>,
    track: Option<String>,
    section: Option<String>,
    add_player: Option<String>,
    add_action: Option<String>,
    time: f32,
    pixels_per_second: f32,
    error: Option<String>,
    #[cfg(test)]
    time_slider_rect: Option<egui::Rect>,
}

impl Default for SequenceUiState {
    fn default() -> Self {
        Self {
            revision: 0,
            preview: None,
            selected: None,
            draft: None,
            source: None,
            track: None,
            section: None,
            add_player: None,
            add_action: None,
            time: 0.0,
            pixels_per_second: 80.0,
            error: None,
            #[cfg(test)]
            time_slider_rect: None,
        }
    }
}

impl SequenceUiState {
    pub fn has_pending_changes(&self) -> bool {
        self.draft != self.source
    }

    fn saved(&self, document: &SceneDocument) -> Option<Draft> {
        self.selected.as_ref().and_then(|id| {
            document.animation.sequences.get(id).map(|sequence| Draft {
                id: id.clone(),
                sequence: sequence.clone(),
                active: document.animation.active_sequence.as_ref() == Some(id),
            })
        })
    }

    pub fn reconcile(&mut self, document: &SceneDocument) {
        let saved = self.saved(document);
        if self.has_pending_changes() {
            if saved.is_some() && saved == self.draft {
                self.source = saved;
                self.error = None;
            }
            return;
        }
        if saved != self.source || self.draft.is_none() {
            let id = saved
                .as_ref()
                .map(|saved| saved.id.as_str())
                .or(document.animation.active_sequence.as_deref())
                .or_else(|| {
                    document
                        .animation
                        .sequences
                        .keys()
                        .next()
                        .map(String::as_str)
                });
            self.select(document, id);
        }
    }

    fn select(&mut self, document: &SceneDocument, id: Option<&str>) {
        self.selected = id.map(str::to_owned);
        self.source = self.saved(document);
        self.draft = self.source.clone();
        self.track = self
            .draft
            .as_ref()
            .and_then(|draft| draft.sequence.tracks.first())
            .map(|track| track.id.clone());
        self.section = None;
        self.time = 0.0;
        self.error = None;
    }

    fn create(&mut self, document: &SceneDocument) {
        let id = format!("sequence-{}", uuid::Uuid::new_v4());
        self.selected = Some(id.clone());
        self.source = None;
        self.draft = Some(Draft {
            id,
            sequence: AnimationSequenceDocument {
                name: "Sequence".into(),
                duration: 5.0,
                looping: false,
                tracks: Vec::new(),
            },
            active: document.animation.active_sequence.is_none(),
        });
        self.track = None;
        self.section = None;
        self.time = 0.0;
        self.error = None;
    }

    fn apply(&mut self, document: &SceneDocument) -> Option<SequenceCommand> {
        let draft = self.draft.as_ref()?;
        if self.saved(document) != self.source {
            self.error = Some(
                "This sequence changed outside the draft. Revert to load the current version."
                    .into(),
            );
            return None;
        }
        let mut candidate = document.clone();
        let mut sequence = draft.sequence.clone();
        for track in &mut sequence.tracks {
            track.sections.sort_by(|left, right| {
                left.start
                    .total_cmp(&right.start)
                    .then(left.id.cmp(&right.id))
            });
        }
        candidate
            .animation
            .sequences
            .insert(draft.id.clone(), sequence.clone());
        if draft.active {
            candidate.animation.active_sequence = Some(draft.id.clone());
        } else if candidate.animation.active_sequence.as_ref() == Some(&draft.id) {
            candidate.animation.active_sequence = None;
        }
        if let Err(error) = candidate.validate() {
            self.error = Some(error.to_string());
            return None;
        }
        // Normalize order without accepting the draft prematurely. Reconcile
        // only clears it after this exact data appears in the installed scene.
        self.draft.as_mut().expect("shown draft").sequence = sequence;
        self.error = None;
        Some(SequenceCommand::Apply {
            label: "Edit sequence".into(),
            document: Box::new(candidate),
            expected_revision: self.revision,
        })
    }

    fn seek_command(&self, time: f32) -> Option<SequenceCommand> {
        let id = self.selected.as_ref()?;
        if self
            .preview
            .as_ref()
            .is_some_and(|preview| preview.sequence == *id)
        {
            Some(SequenceCommand::Seek { time })
        } else {
            Some(SequenceCommand::Begin {
                sequence: id.clone(),
                time,
                playing: false,
            })
        }
    }
}

pub fn draw(
    ui: &mut egui::Ui,
    state: &mut SequenceUiState,
    document: &SceneDocument,
    editable: bool,
    busy: bool,
    playing: bool,
) -> Vec<SequenceCommand> {
    state.reconcile(document);
    if let Some(preview) = &state.preview
        && state.selected.as_ref() == Some(&preview.sequence)
    {
        state.time = preview.time;
    }
    let mut commands = Vec::new();
    let pending = state.has_pending_changes();
    let before = state.draft.clone();
    let conflict = pending && state.saved(document) != state.source;
    let mut can_preview = false;
    // Reserve room for the ruler and track rows even when narrow docks wrap
    // their controls. The timeline keeps its own independent scroll position.
    let controls_height = (ui.available_height() - 100.0).max(60.0);
    let controls_width = ui.available_width();
    egui::ScrollArea::both()
        .id_salt("sequence_controls")
        .max_width(controls_width)
        .max_height(controls_height)
        .auto_shrink([false, true])
        .show(ui, |ui| {
    // Wrapping needs a finite width even though this area can scroll an
    // unusually wide individual control without enlarging its parent dock.
    ui.set_width((controls_width - 16.0).max(1.0));
    ui.horizontal_wrapped(|ui| {
        let selected_name = state
            .draft
            .as_ref()
            .map_or("Choose sequence", |draft| draft.sequence.name.as_str())
            .to_owned();
        ui.add_enabled_ui(!pending && !playing && !busy, |ui| {
            display_name::combo_box(ui, "sequence_select", &selected_name, |ui| {
                let mut next = state.selected.clone();
                for (id, sequence) in &document.animation.sequences {
                    display_name::selectable_value(
                        ui,
                        &mut next,
                        Some(id.clone()),
                        id,
                        &sequence.name,
                    );
                }
                if next != state.selected {
                    state.select(document, next.as_deref());
                }
            });
        });
        if ui
            .add_enabled(editable && !pending, egui::Button::new("New sequence"))
            .clicked()
        {
            state.create(document);
        }
        if ui
            .add_enabled(
                editable && !pending && state.source.is_some(),
                egui::Button::new("Delete sequence"),
            )
            .clicked()
            && let Some(id) = &state.selected
        {
            let mut candidate = document.clone();
            candidate.animation.sequences.remove(id);
            if candidate.animation.active_sequence.as_ref() == Some(id) {
                candidate.animation.active_sequence = None;
            }
            commands.push(SequenceCommand::Apply {
                label: "Delete sequence".into(),
                document: Box::new(candidate),
                expected_revision: state.revision,
            });
        }
        if ui
            .add_enabled(
                editable && pending && !conflict,
                egui::Button::new("Apply sequence"),
            )
            .clicked()
            && let Some(command) = state.apply(document)
        {
            commands.push(command);
        }
        if ui
            .add_enabled(editable && pending, egui::Button::new("Revert"))
            .clicked()
        {
            let id = state
                .selected
                .clone()
                .filter(|id| document.animation.sequences.contains_key(id))
                .or_else(|| document.animation.sequences.keys().next().cloned());
            state.select(document, id.as_deref());
        }
    });
    if state.draft.is_none() {
        ui.weak("Create a sequence to arrange character actions, camera moves and other animations on one timeline.");
        return;
    }
    ui.add_enabled_ui(editable, |ui| {
        let draft = state.draft.as_mut().expect("shown draft");
        ui.horizontal_wrapped(|ui| {
            ui.label("Name");
            ui.add(egui::TextEdit::singleline(&mut draft.sequence.name).desired_width(160.0));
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
    let pending = state.has_pending_changes();
    let matched_preview = state
        .preview
        .as_ref()
        .filter(|preview| state.selected.as_ref() == Some(&preview.sequence));
    let has_preview = matched_preview.is_some();
    let running = matched_preview.is_some_and(|preview| preview.playing);
    can_preview = !busy && !pending && (has_preview || !playing) && state.source.is_some();
    let duration = state.draft.as_ref().expect("shown draft").sequence.duration;
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                can_preview,
                egui::Button::new(if running {
                    "Pause sequence"
                } else {
                    "Play sequence"
                }),
            )
            .clicked()
        {
            commands.push(if has_preview {
                SequenceCommand::TogglePlayback
            } else {
                SequenceCommand::Begin {
                    sequence: state.selected.clone().expect("saved sequence"),
                    // Match replay while a preview is still open: after the
                    // last frame, a new playback session starts from zero.
                    time: if state.time >= duration { 0.0 } else { state.time },
                    playing: true,
                }
            });
        }
        if ui
            .add_enabled(
                !busy && state.preview.is_some(),
                egui::Button::new("End preview"),
            )
            .clicked()
        {
            commands.push(SequenceCommand::End);
        }
        let time_slider = ui.add_enabled(
                can_preview,
                egui::Slider::new(&mut state.time, 0.0..=duration.max(0.0))
                    // Rounding a live cursor on idle redraw emits Seek and
                    // pauses playback. Clamp/round only actual user edits.
                    .clamping(egui::SliderClamping::Edits)
                    .text("Time")
                    .suffix(" s")
                    .max_decimals(2),
            );
        #[cfg(test)]
        { state.time_slider_rect = Some(time_slider.rect); }
        if time_slider.changed()
            && let Some(command) = state.seek_command(state.time)
        {
            commands.push(command);
        }
        ui.add(
            egui::Slider::new(&mut state.pixels_per_second, 8.0..=512.0)
                .logarithmic(true)
                .text("Zoom")
                .show_value(false),
        );
    });
    draw_track_tools(ui, state, document, editable);
    draw_section_tools(ui, state, document, editable);
    if conflict {
        ui.colored_label(
            egui::Color32::LIGHT_RED,
            "This sequence changed elsewhere. Revert before editing the current version.",
        );
    }
    if state.draft != before {
        state.error = None;
    }
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    if state.has_pending_changes() {
        ui.weak(
            "Draft changes are applied together as one Undo. Apply or revert before previewing.",
        );
    }
        });
    if let Some(time) = timeline::draw(ui, state, editable, can_preview)
        && let Some(command) = state.seek_command(time)
    {
        commands.push(command);
    }
    if state.draft != before {
        state.error = None;
    }
    commands
}

fn draw_track_tools(
    ui: &mut egui::Ui,
    state: &mut SequenceUiState,
    document: &SceneDocument,
    editable: bool,
) {
    ui.add_enabled_ui(editable, |ui| {
        ui.horizontal_wrapped(|ui| {
            let selected_player_name = state.add_player.as_deref().map_or("Choose player", |id| player_name(document, id)).to_owned();
            display_name::combo_box(ui, "sequence_add_player", &selected_player_name, |ui| {
                for id in document.animation.players.keys() {
                    let name = player_name(document, id);
                    display_name::selectable_value(ui, &mut state.add_player, Some(id.clone()), id, name);
                }
            });
            if ui.add_enabled(state.add_player.as_ref().is_some_and(|id| document.animation.players.contains_key(id)), egui::Button::new("Add track")).clicked() {
                let id = format!("track-{}", uuid::Uuid::new_v4());
                let player = state.add_player.clone().expect("chosen player");
                let name = player_name(document, &player).to_owned();
                state.draft.as_mut().expect("shown draft").sequence.tracks.push(SequenceTrackDocument { id: id.clone(), name, player, sections: vec![] });
                state.track = Some(id);
                state.section = None;
            }
            let draft = state.draft.as_mut().expect("shown draft");
            if let Some(track) = draft.sequence.tracks.iter_mut().find(|track| state.track.as_ref() == Some(&track.id)) {
                ui.label("Track");
                ui.add(egui::TextEdit::singleline(&mut track.name).desired_width(120.0));
                if ui.button("Delete track").clicked() {
                    let id = track.id.clone();
                    draft.sequence.tracks.retain(|track| track.id != id);
                    state.track = draft.sequence.tracks.first().map(|track| track.id.clone());
                    state.section = None;
                    return;
                }
                let player = document.animation.players.get(&track.player);
                if !state.add_action.as_ref().is_some_and(|action| player.is_some_and(|player| player.actions.contains_key(action))) {
                    state.add_action = player.and_then(|player| player.actions.keys().next()).cloned();
                }
                let action_name = state.add_action.as_deref().unwrap_or("Choose action").to_owned();
                display_name::combo_box(ui, "sequence_add_action", &action_name, |ui| {
                    if let Some(player) = player {
                        for action in player.actions.keys() { display_name::selectable_value(ui, &mut state.add_action, Some(action.clone()), action, action); }
                    }
                });
                let selected_clip = state.add_action.as_ref().and_then(|action| player.and_then(|player| player.actions.get(action)))
                    .and_then(|action| document.animation.clips.get(&action.clip));
                if ui.add_enabled(selected_clip.is_some_and(|clip| clip.duration > 0.0), egui::Button::new("Add section"))
                    .on_disabled_hover_text("Choose an action with a positive clip duration. Extend a still-pose clip before placing it in a sequence.").clicked() {
                    let action = state.add_action.clone().expect("chosen action");
                    let clip = player.and_then(|player| player.actions.get(&action)).and_then(|action| document.animation.clips.get(&action.clip));
                    if let Some(clip) = clip {
                        let start = track.sections.iter().map(|section| section.end).fold(0.0_f32, f32::max);
                        let end = start + clip.duration;
                        let id = format!("section-{}", uuid::Uuid::new_v4());
                        track.sections.push(SequenceSectionDocument { id: id.clone(), action, start, end, source_start: 0.0,
                            source_end: None, speed: 1.0, looping: false, fade_in: 0.0, fade_out: 0.0 });
                        draft.sequence.duration = draft.sequence.duration.max(end);
                        state.section = Some(id);
                    }
                }
            }
        });
    });
}

fn player_name<'a>(document: &'a SceneDocument, id: &'a str) -> &'a str {
    document
        .nodes
        .iter()
        .find(|node| node.id == id)
        .and_then(|node| node.name.as_deref())
        .filter(|name| !name.is_empty())
        .unwrap_or(id)
}

fn draw_section_tools(
    ui: &mut egui::Ui,
    state: &mut SequenceUiState,
    document: &SceneDocument,
    editable: bool,
) {
    let Some(track) = state.draft.as_mut().and_then(|draft| {
        draft
            .sequence
            .tracks
            .iter_mut()
            .find(|track| state.track.as_ref() == Some(&track.id))
    }) else {
        return;
    };
    let Some(section) = track
        .sections
        .iter_mut()
        .find(|section| state.section.as_ref() == Some(&section.id))
    else {
        return;
    };
    let mut remove = false;
    ui.add_enabled_ui(editable, |ui| {
        egui::ScrollArea::horizontal()
            .id_salt("sequence_section_tools")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Section");
                    let name = section.action.clone();
                    display_name::combo_box(ui, "sequence_section_action", &name, |ui| {
                        if let Some(player) = document.animation.players.get(&track.player) {
                            for action in player.actions.keys() {
                                display_name::selectable_value(
                                    ui,
                                    &mut section.action,
                                    action.clone(),
                                    action,
                                    action,
                                );
                            }
                        }
                    });
                    for (label, value) in [
                        ("Start ", &mut section.start),
                        ("End ", &mut section.end),
                        ("Source start ", &mut section.source_start),
                    ] {
                        ui.add(
                            egui::DragValue::new(value)
                                .range(0.0..=86400.0)
                                .speed(0.05)
                                .prefix(label)
                                .suffix(" s"),
                        );
                    }
                    let mut source_end = section.source_end.is_some();
                    if ui.checkbox(&mut source_end, "Source end").changed() {
                        section.source_end = source_end.then(|| {
                            document
                                .animation
                                .players
                                .get(&track.player)
                                .and_then(|player| player.actions.get(&section.action))
                                .and_then(|action| document.animation.clips.get(&action.clip))
                                .map_or(section.source_start + 1.0, |clip| clip.duration)
                        });
                    }
                    if let Some(end) = &mut section.source_end {
                        ui.add(
                            egui::DragValue::new(end)
                                .range(0.0..=86400.0)
                                .speed(0.05)
                                .suffix(" s"),
                        );
                    }
                    ui.add(
                        egui::DragValue::new(&mut section.speed)
                            .range(0.001..=100.0)
                            .speed(0.05)
                            .prefix("Speed ")
                            .suffix("×"),
                    );
                    ui.checkbox(&mut section.looping, "Loop section");
                    for (label, value) in [
                        ("Fade in ", &mut section.fade_in),
                        ("Fade out ", &mut section.fade_out),
                    ] {
                        ui.add(
                            egui::DragValue::new(value)
                                .range(0.0..=86400.0)
                                .speed(0.05)
                                .prefix(label)
                                .suffix(" s"),
                        );
                    }
                    remove = ui.button("Delete section").clicked();
                });
            });
    });
    if remove {
        track
            .sections
            .retain(|section| state.section.as_ref() != Some(&section.id));
        state.section = None;
    }
}

#[cfg(test)]
mod tests;
