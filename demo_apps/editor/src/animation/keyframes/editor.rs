//! Clip drafts and keyframe tools. Only Apply changes the authored document.

use egui::{Color32, Ui};
use glam::Quat;
use myth_scene_io::{
    AnimationClipDocument, AnimationInterpolation, AnimationProperty, AnimationTrackDocument,
    AnimationValues, SceneDocument,
};

use crate::animation::authoring as edit;
use crate::animation::authoring::KeyValue;
use crate::animation::selection::AnimationSelection;
use crate::ui::display_name;

#[derive(Clone, Debug)]
struct ClipDraft {
    id: String,
    source: AnimationClipDocument,
    value: AnimationClipDocument,
}

#[derive(Clone, Debug, Default)]
pub struct KeyframeUiState {
    player: Option<String>,
    action: Option<String>,
    track: usize,
    key: usize,
    insert_time: f32,
    draft: Option<ClipDraft>,
    error: Option<String>,
    new_property: Option<AnimationProperty>,
    new_target: Option<String>,
    external_selection: bool,
}

impl KeyframeUiState {
    #[must_use]
    pub fn selection(&self) -> Option<AnimationSelection> {
        Some(AnimationSelection {
            player: self.player.clone()?,
            action: self.action.clone()?,
            track: Some(self.track),
            key: Some(self.key),
        })
    }

    #[must_use]
    pub fn can_adopt_selection(&self, _selection: &AnimationSelection) -> bool {
        !self.has_pending_changes()
    }

    /// Preserve the requested key when the Inspector first creates its draft.
    /// Hidden Inspectors only retain the small selection, avoiding copies of
    /// dense animation tracks merely because the playback target changes.
    pub fn adopt_selection(
        &mut self,
        selection: &AnimationSelection,
        document: &SceneDocument,
    ) -> bool {
        let Some(clip_id) = selection.clip(document) else {
            return false;
        };
        let Some(clip) = document.animation.clips.get(clip_id) else {
            return false;
        };
        if !self.can_adopt_selection(selection) {
            return false;
        }
        if self.draft.as_ref().is_some_and(|draft| draft.id != clip_id) {
            self.draft = None;
        }
        self.player = Some(selection.player.clone());
        self.action = Some(selection.action.clone());
        self.track = selection
            .track
            .unwrap_or(0)
            .min(clip.tracks.len().saturating_sub(1));
        let track = self
            .draft
            .as_ref()
            .map_or(clip, |draft| &draft.value)
            .tracks
            .get(self.track);
        self.key = selection
            .key
            .unwrap_or(0)
            .min(track.map_or(0, |track| track.times.len().saturating_sub(1)));
        self.insert_time = track
            .and_then(|track| track.times.get(self.key))
            .copied()
            .unwrap_or(0.0);
        self.external_selection = true;
        true
    }

    #[must_use]
    pub fn has_pending_changes(&self) -> bool {
        self.draft
            .as_ref()
            .is_some_and(|draft| draft.source != draft.value)
    }

    pub fn reconcile(&mut self, document: &SceneDocument) {
        if self
            .draft
            .as_ref()
            .is_some_and(|draft| document.animation.clips.get(&draft.id) != Some(&draft.source))
        {
            self.draft = None;
            self.error = None;
        }
    }
}

#[derive(Debug)]
pub enum KeyframeCommand {
    Apply {
        label: String,
        document: Box<SceneDocument>,
    },
    Select(String),
}

pub fn draw(
    ui: &mut Ui,
    state: &mut KeyframeUiState,
    document: &SceneDocument,
    selected: Option<&str>,
    editable: bool,
) -> Vec<KeyframeCommand> {
    state.reconcile(document);
    let mut commands = Vec::new();
    ui.strong("KEYFRAME INSPECTOR").on_hover_text(
        "Select a timeline key to edit its value. Apply commits this clip draft as one undo step.",
    );
    let pending = state.has_pending_changes();
    if state
        .player
        .as_ref()
        .is_none_or(|id| !document.animation.players.contains_key(id))
    {
        state.player = selected
            .filter(|id| document.animation.players.contains_key(*id))
            .map(str::to_owned)
            .or_else(|| document.animation.players.keys().next().cloned());
    }
    ui.add_enabled_ui(!pending, |ui| {
        let full = state
            .player
            .as_deref()
            .map_or_else(|| "Choose player".into(), |id| node_name(document, id));
        display_name::combo_box(ui, "keyframe_player", &full, |ui| {
            for id in document.animation.players.keys() {
                display_name::selectable_value(
                    ui,
                    &mut state.player,
                    Some(id.clone()),
                    id,
                    &node_name(document, id),
                );
            }
        });
    });
    ui.add_enabled_ui(editable && !pending, |ui| {
        if let Some(node) = selected {
            ui.horizontal_wrapped(|ui| {
                let property = state
                    .new_property
                    .get_or_insert(AnimationProperty::Translation);
                property_choice(ui, "new_clip_property", property);
                if ui.button("New clip for selection").clicked() {
                    let result = edit::create_clip_for_node(document, node, *property);
                    if let Ok(candidate) = &result {
                        state.player = Some(node.into());
                        state.action = candidate.animation.players[node]
                            .actions
                            .keys()
                            .find(|name| {
                                document
                                    .animation
                                    .players
                                    .get(node)
                                    .is_none_or(|player| !player.actions.contains_key(*name))
                            })
                            .cloned();
                        state.draft = None;
                    }
                    emit(
                        &mut commands,
                        &mut state.error,
                        "Create animation clip",
                        result,
                    );
                }
            });
        }
    });
    if !commands.is_empty() {
        return commands;
    }
    let Some(player_id) = state.player.clone() else {
        ui.weak("Select a scene node to create a clip, or import an animated model.");
        error_label(ui, state);
        return commands;
    };
    let Some(player) = document.animation.players.get(&player_id) else {
        return commands;
    };
    if state
        .action
        .as_ref()
        .is_none_or(|name| !player.actions.contains_key(name))
    {
        state.action = player.actions.keys().next().cloned();
    }
    ui.add_enabled_ui(!pending, |ui| {
        let full = state
            .action
            .as_deref()
            .unwrap_or("Choose action")
            .to_owned();
        display_name::combo_box(ui, "keyframe_action", &full, |ui| {
            for name in player.actions.keys() {
                display_name::selectable_value(
                    ui,
                    &mut state.action,
                    Some(name.clone()),
                    (&player_id, name),
                    name,
                );
            }
        });
    });
    let Some(action_name) = state.action.clone() else {
        return commands;
    };
    let action = &player.actions[&action_name];
    let Some(source) = document.animation.clips.get(&action.clip) else {
        return commands;
    };
    if state
        .draft
        .as_ref()
        .is_none_or(|draft| draft.id != action.clip || draft.source != *source)
    {
        state.draft = Some(ClipDraft {
            id: action.clip.clone(),
            source: source.clone(),
            value: source.clone(),
        });
        if !state.external_selection {
            state.track = 0;
            state.key = 0;
        }
        state.error = None;
    }
    state.external_selection = false;
    let uses = document
        .animation
        .players
        .values()
        .flat_map(|player| player.actions.values())
        .filter(|other| other.clip == action.clip)
        .count();
    if uses > 1 {
        ui.weak(format!("Shared by {uses} actions"));
        if ui
            .add_enabled(
                editable && !pending,
                egui::Button::new("Make clip unique for this action"),
            )
            .clicked()
        {
            emit(
                &mut commands,
                &mut state.error,
                "Make animation clip unique",
                edit::make_clip_unique(document, &player_id, &action_name),
            );
        }
        ui.small("Editing this clip changes every referencing action. Make it unique to edit one instance.");
    }
    let mut draft_doc = document.clone();
    draft_doc.animation.clips.insert(
        action.clip.clone(),
        state.draft.as_ref().expect("clip draft").value.clone(),
    );
    ui.separator();
    ui.collapsing("Clip properties", |ui| {
        ui.add_enabled_ui(editable, |ui| {
            let mut name = draft_doc.animation.clips[&action.clip].name.clone();
            ui.horizontal(|ui| {
                ui.label("Clip name");
                if ui.text_edit_singleline(&mut name).changed() {
                    draft_doc
                        .animation
                        .clips
                        .get_mut(&action.clip)
                        .expect("clip")
                        .name = name;
                }
            });
            let mut duration = draft_doc.animation.clips[&action.clip].duration;
            ui.horizontal(|ui| {
                ui.label("Duration");
                if ui
                    .add(
                        egui::DragValue::new(&mut duration)
                            .speed(0.02)
                            .suffix(" s")
                            .range(0.0..=f32::MAX)
                            .clamp_existing_to_range(false),
                    )
                    .changed()
                {
                    let candidate = edit::set_clip_duration(&draft_doc, &action.clip, duration);
                    accept(&mut draft_doc, &mut state.error, candidate);
                }
            });
        });
    });

    let clip = draft_doc.animation.clips[&action.clip].clone();
    state.track = state.track.min(clip.tracks.len().saturating_sub(1));
    let full = clip.tracks.get(state.track).map_or_else(
        || "No tracks".into(),
        |track| format!("{}: {:?}", state.track, track.property),
    );
    display_name::combo_box(ui, "keyframe_track", &full, |ui| {
        for (index, track) in clip.tracks.iter().enumerate() {
            display_name::selectable_value(
                ui,
                &mut state.track,
                index,
                (&action.clip, index),
                &format!("{index}: {:?}", track.property),
            );
        }
    });
    let target = action.targets.get(state.track).map(String::as_str);
    if let Some(target) = target
        && display_name::small_button(
            ui,
            ("keyframe_target", &action.clip, state.track, target),
            &format!("Target: {}", node_name(document, target)),
        )
        .clicked()
    {
        commands.push(KeyframeCommand::Select(target.into()));
    }
    if let Some(track) = clip.tracks.get(state.track) {
        ui.collapsing("Curve preview", |ui| curve_plot(ui, track, clip.duration));
        let cubic = track.interpolation == AnimationInterpolation::CubicSpline;
        if cubic {
            ui.weak("Cubic tangents are derivatives per second. Move/copy/delete full keys in the Animation timeline.");
        }
        ui.add_enabled_ui(editable && uses <= 1, |ui| {
            let mut interpolation = track.interpolation;
            egui::ComboBox::from_id_salt("keyframe_interpolation")
                .selected_text(format!("{interpolation:?}"))
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut interpolation,
                        AnimationInterpolation::Linear,
                        "Linear",
                    );
                    ui.selectable_value(&mut interpolation, AnimationInterpolation::Step, "Step");
                    ui.selectable_value(
                        &mut interpolation,
                        AnimationInterpolation::CubicSpline,
                        "CubicSpline",
                    );
                });
            if interpolation != track.interpolation {
                let result = crate::animation::curves::convert_interpolation(
                    &draft_doc,
                    &action.clip,
                    state.track,
                    interpolation,
                );
                accept(&mut draft_doc, &mut state.error, result);
            }
        });
        state.key = state.key.min(track.times.len().saturating_sub(1));
        ui.collapsing(format!("All {} keys", track.times.len()), |ui| {
            egui::ScrollArea::vertical()
                .id_salt("keyframe_rows")
                .max_height(130.0)
                .show_rows(ui, 25.0, track.times.len(), |ui, range| {
                    for index in range {
                        let text = format!("{index:03}   {:.3} s", track.times[index]);
                        if ui.selectable_label(state.key == index, text).clicked() {
                            state.key = index;
                            state.insert_time = track.times[index];
                        }
                    }
                });
        });
        ui.strong(format!("Key {}", state.key + 1));
        if let Some(&time) = track.times.get(state.key) {
            if cubic {
                ui.add_enabled_ui(editable && uses <= 1, |ui| {
                    let mut incoming = raw_key_value(track, state.key * 3);
                    let mut value = key_value(track, state.key);
                    let mut outgoing = raw_key_value(track, state.key * 3 + 2);
                    let mut changed = value_editor(ui, &mut value);
                    changed |= raw_value_editor(ui, "Incoming tangent / s", &mut incoming);
                    changed |= raw_value_editor(ui, "Outgoing tangent / s", &mut outgoing);
                    if ui.button("Flatten selected tangents").clicked() {
                        incoming = zero_value(&incoming);
                        outgoing = zero_value(&outgoing);
                        changed = true;
                    }
                    if changed {
                        let result = crate::animation::curves::set_cubic_key(
                            &draft_doc,
                            &action.clip,
                            state.track,
                            state.key,
                            time,
                            value,
                            incoming,
                            outgoing,
                        );
                        accept(&mut draft_doc, &mut state.error, result);
                    }
                });
            }
            ui.add_enabled_ui(editable && !cubic, |ui| {
                let mut next_time = time;
                ui.horizontal(|ui| {
                    ui.label("Key time");
                    if ui.add(egui::DragValue::new(&mut next_time).speed(0.01).suffix(" s")
                        .range(0.0..=f32::MAX).clamp_existing_to_range(false)).changed() {
                        let result = edit::move_key(&draft_doc,&action.clip,state.track,state.key,time,next_time);
                        if accept(&mut draft_doc,&mut state.error,result) {
                            state.key = draft_doc.animation.clips[&action.clip].tracks[state.track].times
                                .iter().position(|value| value.to_bits()==next_time.to_bits()).unwrap_or(0);
                        }
                    }
                });
                // Read from the updated draft after a key has moved or merged.
                let updated = &draft_doc.animation.clips[&action.clip].tracks[state.track];
                let actual_time = updated.times[state.key];
                let mut value = key_value(updated,state.key);
                if value_editor(ui,&mut value) {
                    let result = edit::upsert_key(&draft_doc,&action.clip,state.track,actual_time,value);
                    accept(&mut draft_doc,&mut state.error,result);
                }
                if ui.add_enabled(updated_key_count(&draft_doc,&action.clip,state.track)>1,
                    egui::Button::new("Delete selected key")).clicked() {
                    let result = edit::delete_key(&draft_doc,&action.clip,state.track,state.key,actual_time);
                    accept(&mut draft_doc,&mut state.error,result);
                }
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Insert at");
                    ui.add(egui::DragValue::new(&mut state.insert_time).speed(0.02).suffix(" s")
                        .range(0.0..=f32::MAX).clamp_existing_to_range(false));
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Copy selected value here").clicked() {
                        let current = &draft_doc.animation.clips[&action.clip].tracks[state.track];
                        let value = key_value(current,state.key.min(current.times.len()-1));
                        let result = edit::upsert_key(&draft_doc,&action.clip,state.track,state.insert_time,value);
                        accept(&mut draft_doc,&mut state.error,result);
                    }
                    if let Some(target) = target
                        && ui.button("Record authored pose here").clicked() {
                        let result = edit::record_node_pose_at_time(&draft_doc,&action.clip,state.track,target,state.insert_time);
                        accept(&mut draft_doc,&mut state.error,result);
                    }
                });
                ui.small("An existing key at the same time is replaced. Recording reads the target's Object transform or Morph defaults.");
            });
        }
    }
    state.draft.as_mut().expect("draft").value = draft_doc.animation.clips[&action.clip].clone();
    let pending = state.has_pending_changes();
    ui.separator();
    ui.add_enabled_ui(editable, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(pending, egui::Button::new("Apply clip changes"))
                .clicked()
            {
                let result = draft_doc.validate().map(|()| draft_doc.clone());
                emit(
                    &mut commands,
                    &mut state.error,
                    "Edit animation keyframes",
                    result,
                );
            }
            if ui
                .add_enabled(pending, egui::Button::new("Revert clip draft"))
                .clicked()
            {
                state.draft = None;
                state.error = None;
            }
        });
    });
    if pending {
        ui.colored_label(Color32::LIGHT_YELLOW, "Unapplied clip changes");
    }
    ui.collapsing("Track structure", |ui| {
        ui.add_enabled_ui(editable && !pending && uses == 1, |ui| {
            if ui
                .add_enabled(
                    clip.tracks.len() > 1,
                    egui::Button::new("Remove selected track"),
                )
                .clicked()
            {
                emit(
                    &mut commands,
                    &mut state.error,
                    "Remove animation track",
                    edit::remove_track(document, &player_id, &action_name, state.track),
                );
            }
            let property = state
                .new_property
                .get_or_insert(AnimationProperty::Translation);
            property_choice(ui, "new_track_property", property);
            if state
                .new_target
                .as_ref()
                .is_none_or(|id| !document.nodes.iter().any(|node| &node.id == id))
            {
                state.new_target = selected.map(str::to_owned);
            }
            let full = state
                .new_target
                .as_deref()
                .map_or_else(|| "Choose target".into(), |id| node_name(document, id));
            display_name::combo_box(ui, "new_track_target", &full, |ui| {
                for node in &document.nodes {
                    display_name::selectable_value(
                        ui,
                        &mut state.new_target,
                        Some(node.id.clone()),
                        &node.id,
                        &node_name(document, &node.id),
                    );
                }
            });
            if let Some(target) = &state.new_target
                && ui.button("Add track from authored pose").clicked()
            {
                emit(
                    &mut commands,
                    &mut state.error,
                    "Add animation track",
                    edit::add_track(document, &player_id, &action_name, target, *property),
                );
            }
        });
        if uses > 1 {
            ui.weak("Make the clip unique before changing its track bindings.");
        }
    });
    error_label(ui, state);
    commands
}

fn accept(
    document: &mut SceneDocument,
    error: &mut Option<String>,
    result: myth_scene_io::Result<SceneDocument>,
) -> bool {
    match result {
        Ok(candidate) => {
            *document = candidate;
            *error = None;
            true
        }
        Err(problem) => {
            *error = Some(problem.to_string());
            false
        }
    }
}

fn emit(
    commands: &mut Vec<KeyframeCommand>,
    error: &mut Option<String>,
    label: &str,
    result: myth_scene_io::Result<SceneDocument>,
) {
    match result {
        Ok(document) => {
            commands.push(KeyframeCommand::Apply {
                label: label.into(),
                document: Box::new(document),
            });
            *error = None;
        }
        Err(problem) => *error = Some(problem.to_string()),
    }
}

fn error_label(ui: &mut Ui, state: &KeyframeUiState) {
    if let Some(error) = &state.error {
        ui.colored_label(Color32::LIGHT_RED, error);
    }
}
fn node_name(document: &SceneDocument, id: &str) -> String {
    display_name::node_name(
        document
            .nodes
            .iter()
            .find(|node| node.id == id)
            .and_then(|node| node.name.as_deref()),
        id,
    )
}
fn updated_key_count(document: &SceneDocument, clip: &str, track: usize) -> usize {
    document.animation.clips[clip].tracks[track].times.len()
}

fn property_choice(ui: &mut Ui, id: &str, value: &mut AnimationProperty) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(format!("{value:?}"))
        .show_ui(ui, |ui| {
            for property in [
                AnimationProperty::Translation,
                AnimationProperty::Rotation,
                AnimationProperty::Scale,
                AnimationProperty::Weights,
            ] {
                ui.selectable_value(value, property, format!("{property:?}"));
            }
        });
}

fn key_value(track: &AnimationTrackDocument, key: usize) -> KeyValue {
    let index = if track.interpolation == AnimationInterpolation::CubicSpline {
        key * 3 + 1
    } else {
        key
    };
    raw_key_value(track, index)
}

fn raw_key_value(track: &AnimationTrackDocument, index: usize) -> KeyValue {
    match &track.values {
        AnimationValues::Vector3(values) => KeyValue::Vector3(values[index]),
        AnimationValues::Quaternion(values) => KeyValue::Quaternion(values[index]),
        AnimationValues::MorphWeights(values) => KeyValue::Weights(values[index].clone()),
    }
}

fn value_editor(ui: &mut Ui, value: &mut KeyValue) -> bool {
    let label = match value {
        KeyValue::Vector3(_) => "XYZ",
        KeyValue::Quaternion(_) => "Quaternion XYZW (normalized)",
        KeyValue::Weights(_) => "Morph weights",
    };
    raw_value_editor(ui, label, value)
}

fn zero_value(value: &KeyValue) -> KeyValue {
    match value {
        KeyValue::Vector3(_) => KeyValue::Vector3([0.0; 3]),
        KeyValue::Quaternion(_) => KeyValue::Quaternion([0.0; 4]),
        KeyValue::Weights(values) => KeyValue::Weights(vec![0.0; values.len()]),
    }
}

fn raw_value_editor(ui: &mut Ui, label: &str, value: &mut KeyValue) -> bool {
    let values: &mut [f32] = match value {
        KeyValue::Vector3(values) => values,
        KeyValue::Quaternion(values) => values,
        KeyValue::Weights(values) => values,
    };
    ui.label(label);
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        for (index, value) in values.iter_mut().enumerate() {
            changed |= ui
                .add(
                    egui::DragValue::new(value)
                        .speed(0.01)
                        .prefix(format!("{index}: ")),
                )
                .changed();
        }
    });
    changed
}

const EXACT_PLOT_KEY_LIMIT: usize = 4096;
const PLOT_OVERVIEW_BUCKETS: usize = 512;

#[derive(Debug)]
struct PlotChannel {
    keys: Vec<[f32; 2]>,
    curve: Vec<[f32; 2]>,
}

#[derive(Debug)]
struct CurvePlotData {
    channels: Vec<PlotChannel>,
    min: f32,
    max: f32,
    duration: f32,
    overview: bool,
    cubic: bool,
}

/// Read only the displayed components, avoiding full Morph-vector allocations.
fn plot_key_component(track: &AnimationTrackDocument, key: usize, channel: usize) -> f32 {
    let index = if track.interpolation == AnimationInterpolation::CubicSpline {
        key * 3 + 1
    } else {
        key
    };
    match &track.values {
        AnimationValues::Vector3(values) => values[index][channel],
        AnimationValues::Quaternion(values) => values[index][channel],
        AnimationValues::MorphWeights(values) => values[index][channel],
    }
}

/// Keep time order and each bucket's first, last, minimum and maximum keys.
/// The result is bounded independently of imported clip length, while a narrow
/// peak cannot disappear just because it falls between uniform sample times.
fn plot_key_indices(track: &AnimationTrackDocument, channel: usize, duration: f32) -> Vec<usize> {
    if track.times.len() <= EXACT_PLOT_KEY_LIMIT {
        return (0..track.times.len()).collect();
    }
    let mut buckets: Vec<Option<[usize; 4]>> = vec![None; PLOT_OVERVIEW_BUCKETS];
    for (index, &time) in track.times.iter().enumerate() {
        let bucket = ((f64::from(time) / f64::from(duration) * PLOT_OVERVIEW_BUCKETS as f64)
            as usize)
            .min(PLOT_OVERVIEW_BUCKETS - 1);
        let slot = &mut buckets[bucket];
        if let Some(indices) = slot {
            indices[1] = index;
            let value = plot_key_component(track, index, channel);
            if value < plot_key_component(track, indices[2], channel) {
                indices[2] = index;
            }
            if value > plot_key_component(track, indices[3], channel) {
                indices[3] = index;
            }
        } else {
            *slot = Some([index; 4]);
        }
    }
    let mut indices: Vec<_> = buckets.into_iter().flatten().flatten().collect();
    indices.sort_unstable();
    indices.dedup();
    indices
}

fn sample_quaternion_component(track: &AnimationTrackDocument, time: f32, channel: usize) -> f32 {
    let AnimationValues::Quaternion(values) = &track.values else {
        unreachable!("quaternion track");
    };
    let left = track
        .times
        .partition_point(|key| *key <= time)
        .saturating_sub(1);
    let right = (left + 1).min(track.times.len() - 1);
    let span = track.times[right] - track.times[left];
    let t = if span > 0.0 {
        (time - track.times[left]).clamp(0.0, span) / span
    } else {
        0.0
    };
    Quat::from_array(values[left])
        .slerp(Quat::from_array(values[right]), t)
        .to_array()[channel]
}

fn build_curve_plot(track: &AnimationTrackDocument, duration: f32) -> CurvePlotData {
    let duration = duration.max(0.001);
    let count = match &track.values {
        AnimationValues::Vector3(_) => 3,
        AnimationValues::Quaternion(_) => 4,
        AnimationValues::MorphWeights(values) => values.first().map_or(0, |v| v.len().min(4)),
    };
    let cubic = track.interpolation == AnimationInterpolation::CubicSpline;
    let mut result = CurvePlotData {
        channels: Vec::with_capacity(count),
        min: f32::MAX,
        max: f32::MIN,
        duration,
        overview: track.times.len() > EXACT_PLOT_KEY_LIMIT,
        cubic,
    };
    if track.times.is_empty() || count == 0 {
        result.min = 0.0;
        result.max = 1.0;
        return result;
    }

    // Extrema include all actual keys and the displayed interpolated samples.
    for key in 0..track.times.len() {
        for channel in 0..count {
            let value = plot_key_component(track, key, channel);
            result.min = result.min.min(value);
            result.max = result.max.max(value);
        }
    }
    for channel in 0..count {
        let keys: Vec<_> = plot_key_indices(track, channel, duration)
            .into_iter()
            .map(|index| {
                [
                    track.times[index],
                    plot_key_component(track, index, channel),
                ]
            })
            .collect();
        let mut curve = Vec::new();
        if cubic {
            let mut times: Vec<_> = keys.iter().map(|key| key[0]).collect();
            for pair in keys.windows(2) {
                for step in 1..16 {
                    times.push(
                        (f64::from(pair[0][0])
                            + (f64::from(pair[1][0]) - f64::from(pair[0][0])) * f64::from(step)
                                / 16.0) as f32,
                    );
                }
            }
            times.extend([0.0, duration]);
            times.sort_by(f32::total_cmp);
            times.dedup();
            curve = times
                .into_iter()
                .map(|time| {
                    [
                        time,
                        crate::animation::curves::cubic_component(track, time, channel),
                    ]
                })
                .collect();
        } else if track.property == AnimationProperty::Rotation
            && track.interpolation == AnimationInterpolation::Linear
        {
            // Include the actual key times as well as a smooth slerp sample
            // grid; narrow rotation keys must not disappear between samples.
            let mut times: Vec<_> = keys.iter().map(|key| key[0]).collect();
            for pair in keys.windows(2) {
                for fraction in [0.25, 0.5, 0.75] {
                    times.push(
                        (f64::from(pair[0][0])
                            + (f64::from(pair[1][0]) - f64::from(pair[0][0])) * fraction)
                            as f32,
                    );
                }
            }
            times.extend(
                (0..=96).map(|index| (f64::from(duration) * f64::from(index) / 96.0) as f32),
            );
            times.sort_by(f32::total_cmp);
            times.dedup();
            curve = times
                .into_iter()
                .map(|time| [time, sample_quaternion_component(track, time, channel)])
                .collect();
        } else {
            // Exact knot-to-knot Linear segments, or a horizontal segment
            // followed by a vertical jump at each actual Step timestamp.
            curve.push([0.0, keys[0][1]]);
            let mut previous = keys[0][1];
            for &key in &keys {
                if track.interpolation == AnimationInterpolation::Step {
                    curve.push([key[0], previous]);
                }
                curve.push(key);
                previous = key[1];
            }
            curve.push([duration, previous]);
            curve.dedup();
        }
        for point in &curve {
            result.min = result.min.min(point[1]);
            result.max = result.max.max(point[1]);
        }
        result.channels.push(PlotChannel { keys, curve });
    }
    result
}

/// Bounded component graph. Large tracks use a labelled min/max overview;
/// Cubic tracks include Hermite samples and normalized quaternion components.
fn curve_plot(ui: &mut Ui, track: &AnimationTrackDocument, duration: f32) {
    let data = build_curve_plot(track, duration);
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(100.0), 120.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(18, 21, 25));
    let graph = rect.shrink2(egui::vec2(12.0, 18.0));
    let colors = [
        Color32::from_rgb(231, 135, 130),
        Color32::from_rgb(150, 208, 148),
        Color32::from_rgb(140, 173, 235),
        Color32::from_rgb(224, 190, 121),
    ];
    let span = (f64::from(data.max) - f64::from(data.min)).max(0.001);
    let position = |point: &[f32; 2]| {
        egui::pos2(
            graph.left() + (f64::from(point[0]) / f64::from(data.duration)) as f32 * graph.width(),
            graph.bottom()
                - ((f64::from(point[1]) - f64::from(data.min)) / span) as f32 * graph.height(),
        )
    };
    for index in 0..=4 {
        let x = graph.left() + graph.width() * index as f32 / 4.0;
        painter.line_segment(
            [egui::pos2(x, graph.top()), egui::pos2(x, graph.bottom())],
            egui::Stroke::new(1.0_f32, Color32::from_gray(45)),
        );
    }
    for (channel, color) in data.channels.iter().zip(colors) {
        if !channel.curve.is_empty() {
            painter.add(egui::Shape::line(
                channel.curve.iter().map(&position).collect(),
                egui::Stroke::new(1.5_f32, color),
            ));
        }
        for key in &channel.keys {
            painter.circle_filled(position(key), 2.5, color);
        }
    }
    painter.text(
        rect.left_bottom() + egui::vec2(8.0, -2.0),
        egui::Align2::LEFT_BOTTOM,
        format!(
            "0 s -> {:.2} s | {}{}",
            data.duration,
            if data.cubic {
                "Cubic sample preview"
            } else {
                "first 4 components"
            },
            if data.overview {
                " | min/max overview"
            } else {
                ""
            },
        ),
        egui::FontId::proportional(10.0),
        Color32::GRAY,
    );
}

#[cfg(test)]
mod plot_tests {
    #![allow(
        clippy::float_cmp,
        reason = "plot points must retain exact authored key coordinates"
    )]

    use super::*;

    fn vector_track(
        times: Vec<f32>,
        values: Vec<f32>,
        interpolation: AnimationInterpolation,
    ) -> AnimationTrackDocument {
        AnimationTrackDocument {
            property: AnimationProperty::Translation,
            source_path: Vec::new(),
            interpolation,
            times,
            values: AnimationValues::Vector3(
                values.into_iter().map(|value| [value, 0.0, 0.0]).collect(),
            ),
        }
    }

    #[test]
    fn narrow_linear_peak_is_in_both_scale_and_exact_curve() {
        let track = vector_track(
            vec![0.0, 0.001, 0.002, 1.0],
            vec![0.0, 100.0, 0.0, 0.0],
            AnimationInterpolation::Linear,
        );
        track.validate().unwrap();
        let plot = build_curve_plot(&track, 1.0);
        assert!(!plot.overview);
        assert_eq!(plot.max, 100.0);
        assert_eq!(plot.min, 0.0);
        assert!(plot.channels[0].keys.contains(&[0.001, 100.0]));
        assert!(plot.channels[0].curve.contains(&[0.001, 100.0]));
    }

    #[test]
    fn step_curve_jumps_at_key_time_without_diagonal_ramps() {
        let track = vector_track(
            vec![0.0, 0.123, 0.124, 1.0],
            vec![0.0, 10.0, -5.0, 0.0],
            AnimationInterpolation::Step,
        );
        let plot = build_curve_plot(&track, 1.0);
        assert_eq!(
            plot.channels[0].curve,
            vec![
                [0.0, 0.0],
                [0.123, 0.0],
                [0.123, 10.0],
                [0.124, 10.0],
                [0.124, -5.0],
                [1.0, -5.0],
                [1.0, 0.0],
            ]
        );
        assert!(
            plot.channels[0]
                .curve
                .windows(2)
                .all(|pair| pair[0][0] == pair[1][0] || pair[0][1] == pair[1][1])
        );
    }

    #[test]
    fn quaternion_samples_include_narrow_key_timestamps() {
        let rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        let track = AnimationTrackDocument {
            property: AnimationProperty::Rotation,
            source_path: Vec::new(),
            interpolation: AnimationInterpolation::Linear,
            times: vec![0.0, 0.001, 0.002, 1.0],
            values: AnimationValues::Quaternion(vec![
                Quat::IDENTITY.to_array(),
                rotation,
                Quat::IDENTITY.to_array(),
                Quat::IDENTITY.to_array(),
            ]),
        };
        let plot = build_curve_plot(&track, 1.0);
        let peak = plot.channels[1]
            .curve
            .iter()
            .find(|point| point[0] == 0.001)
            .unwrap();
        assert!((peak[1] - rotation[1]).abs() < 1.0e-6);
        assert!(plot.max >= rotation[1]);
    }

    #[test]
    fn narrow_quaternion_segment_keeps_its_spherical_midpoint() {
        let track = AnimationTrackDocument {
            property: AnimationProperty::Rotation,
            source_path: Vec::new(),
            interpolation: AnimationInterpolation::Linear,
            times: vec![0.001, 0.002],
            values: AnimationValues::Quaternion(vec![
                Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2).to_array(),
                Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
            ]),
        };
        let plot = build_curve_plot(&track, 1.0);
        assert!(plot.channels[3].curve.iter().any(|point| {
            (point[0] - 0.0015).abs() < 1.0e-7 && (point[1] - 1.0).abs() < 1.0e-6
        }));
        assert!((plot.max - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn cubic_scale_includes_actual_hermite_overshoot_and_authored_keys() {
        let mut track = vector_track(
            vec![0.0, 0.001, 1.0],
            vec![0.0, 100.0, 0.0],
            AnimationInterpolation::Linear,
        );
        let AnimationValues::Vector3(values) = &track.values else {
            unreachable!()
        };
        track.values = AnimationValues::Vector3(
            values
                .iter()
                .flat_map(|value| [[9999.0; 3], *value, [-9999.0; 3]])
                .collect(),
        );
        track.interpolation = AnimationInterpolation::CubicSpline;
        track.validate().unwrap();
        let plot = build_curve_plot(&track, 1.0);
        assert!(plot.min < 0.0);
        assert!(plot.max >= 100.0);
        assert!(
            plot.channels
                .iter()
                .all(|channel| !channel.curve.is_empty())
        );
        assert_eq!(
            plot.channels[0].keys,
            vec![[0.0, 0.0], [0.001, 100.0], [1.0, 0.0]]
        );
    }

    #[test]
    fn large_overview_keeps_single_key_extrema_with_bounded_output() {
        let count = 20_000;
        let times: Vec<_> = (0..count)
            .map(|index| index as f32 / (count - 1) as f32)
            .collect();
        let mut values = vec![0.0; count];
        values[12_345] = 500.0;
        values[12_346] = -400.0;
        let track = vector_track(times.clone(), values, AnimationInterpolation::Linear);
        let plot = build_curve_plot(&track, 1.0);
        assert!(plot.overview);
        assert_eq!(plot.min, -400.0);
        assert_eq!(plot.max, 500.0);
        assert!(plot.channels[0].keys.contains(&[times[12_345], 500.0]));
        assert!(plot.channels[0].keys.contains(&[times[12_346], -400.0]));
        for channel in &plot.channels {
            assert!(channel.keys.len() <= PLOT_OVERVIEW_BUCKETS * 4);
            assert!(channel.curve.len() <= PLOT_OVERVIEW_BUCKETS * 8 + 2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene_io::NodeDocument;

    fn source() -> SceneDocument {
        let mut document = SceneDocument::new();
        let mut node = NodeDocument::new("animated");
        node.transform.translation = [0.234_567, 2.5, -3.0];
        document.nodes.push(node);
        document.roots.push("animated".into());
        edit::create_clip_for_node(&document, "animated", AnimationProperty::Translation).unwrap()
    }

    #[test]
    fn selection_sync_preserves_dirty_clip_and_rejects_another_action() {
        let source = source();
        let action = source.animation.players["animated"]
            .actions
            .keys()
            .next()
            .unwrap()
            .clone();
        let document = edit::duplicate_action(&source, "animated", &action).unwrap();
        let other_action = document.animation.players["animated"]
            .actions
            .keys()
            .find(|name| **name != action)
            .unwrap()
            .clone();
        let selection = AnimationSelection {
            player: "animated".into(),
            action,
            track: Some(0),
            key: Some(0),
        };
        let mut inspector = KeyframeUiState::default();
        let mut workbench = crate::animation::workbench::WorkbenchState::default();
        let mut playback = crate::animation::editor::AnimationUiState::default();
        assert!(crate::animation::selection::synchronize(
            &selection,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        assert!(
            inspector.draft.is_none(),
            "hidden Inspector does not copy clip data"
        );
        let _ = egui::Context::default().run_ui(egui::RawInput::default(), |ui| {
            assert!(draw(ui, &mut inspector, &document, None, true).is_empty());
        });
        let draft = inspector.draft.as_mut().unwrap();
        draft.value.name = "Unsaved clip name".into();
        let unapplied = draft.value.clone();

        let other = AnimationSelection {
            action: other_action,
            ..selection.clone()
        };
        workbench.adopt_selection(&other, &document);
        assert!(!crate::animation::selection::synchronize(
            &other,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        assert!(workbench.selection().unwrap().same_action(&selection));
        assert!(playback.selection().unwrap().same_action(&selection));
        assert_eq!(workbench.selection().unwrap().key, None);
        assert_eq!(playback.selection().unwrap().key, None);
        assert_eq!(inspector.draft.as_ref().unwrap().value, unapplied);
        assert!(inspector.has_pending_changes());
        assert!(!crate::animation::selection::synchronize(
            &selection,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        assert_eq!(inspector.draft.as_ref().unwrap().value, unapplied);
    }

    #[test]
    fn draft_key_index_changes_never_retarget_source_timeline_selections() {
        let mut document = source();
        let action = document.animation.players["animated"]
            .actions
            .keys()
            .next()
            .unwrap()
            .clone();
        let clip_id = document.animation.players["animated"].actions[&action]
            .clip
            .clone();
        for time in [1.0, 2.0] {
            document = edit::upsert_key(&document, &clip_id, 0, time, KeyValue::Vector3([time; 3]))
                .unwrap();
        }
        let source_selection = AnimationSelection {
            player: "animated".into(),
            action,
            track: Some(0),
            key: Some(2),
        };
        let mut inspector = KeyframeUiState::default();
        let mut workbench = crate::animation::workbench::WorkbenchState::default();
        let mut playback = crate::animation::editor::AnimationUiState::default();
        assert!(crate::animation::selection::synchronize(
            &source_selection,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        let deleted = edit::delete_key(&document, &clip_id, 0, 0, 0.0).unwrap();
        inspector.draft = Some(ClipDraft {
            id: clip_id.clone(),
            source: document.animation.clips[&clip_id].clone(),
            value: deleted.animation.clips[&clip_id].clone(),
        });
        inspector.key = 1; // The 2-second key moved from source index 2 to draft index 1.
        let source_one_second = AnimationSelection {
            key: Some(1),
            ..source_selection.clone()
        };
        assert!(!crate::animation::selection::synchronize(
            &source_one_second,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        assert_eq!(inspector.key, 1);
        assert_eq!(
            inspector.draft.as_ref().unwrap().value.tracks[0].times[inspector.key].to_bits(),
            2.0_f32.to_bits()
        );

        // A user may still select another key within the Inspector's own draft,
        // but its new index must not select a different source timeline key.
        inspector.key = 0;
        let draft_one_second = inspector.selection().unwrap();
        assert!(!crate::animation::selection::synchronize(
            &draft_one_second,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        assert_eq!(workbench.selection(), Some(source_selection));
        assert_eq!(
            inspector.draft.as_ref().unwrap().value,
            deleted.animation.clips[&clip_id]
        );
        assert!(inspector.has_pending_changes());
    }

    #[test]
    fn viewing_all_keyframe_widgets_never_creates_a_draft_edit() {
        let document = source();
        let ctx = egui::Context::default();
        ctx.memory_mut(|memory| memory.set_everything_is_visible(true));
        for editable in [true, false] {
            let mut state = KeyframeUiState::default();
            for _ in 0..3 {
                let _ = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(400.0, 1200.0),
                        )),
                        ..Default::default()
                    },
                    |root| {
                        let commands =
                            draw(root, &mut state, &document, Some("animated"), editable);
                        assert!(commands.is_empty());
                        assert!(!state.has_pending_changes());
                    },
                );
            }
        }
    }

    #[test]
    fn clip_drafts_survive_unrelated_edits_and_clear_only_when_installed_or_removed() {
        let document = source();
        let (id, clip) = document.animation.clips.iter().next().unwrap();
        let candidate =
            edit::upsert_key(&document, id, 0, 0.5, KeyValue::Vector3([2.0, 3.0, 4.0])).unwrap();
        let mut state = KeyframeUiState {
            draft: Some(ClipDraft {
                id: id.clone(),
                source: clip.clone(),
                value: candidate.animation.clips[id].clone(),
            }),
            ..Default::default()
        };
        let mut unrelated = document.clone();
        unrelated.nodes[0].visible = false;
        state.reconcile(&unrelated);
        assert!(state.has_pending_changes());
        state.reconcile(&candidate);
        assert!(!state.has_pending_changes());
        assert!(state.draft.is_none());
    }
}
