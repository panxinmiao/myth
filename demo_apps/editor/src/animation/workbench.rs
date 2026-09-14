//! Pose authoring UI. Commands target an isolated pose session or one document
//! transaction; text fields never become implicit scene edits.
pub use crate::animation::authoring::TrsChannels;
use crate::animation::authoring as authoring;
use crate::animation::pose::PoseSession;
use crate::ui::display_name;
use egui::Ui;
use myth_scene_io::SceneDocument;

use crate::animation::selection::AnimationSelection;

#[derive(Clone, Debug)]
pub struct WorkbenchState {
    pub revision: u64,
    pub timeline: crate::animation::keyframes::timeline::KeyframeTimelineState,
    pub player: Option<String>,
    pub action: Option<String>,
    pub time: f32,
    pub channels: TrsChannels,
    channel_target: Option<String>,
    track: usize,
    key: Option<usize>,
    action_name: String,
    clip_name: String,
    name_source: Option<(String, String, String, String)>,
    cleanup_clip: bool,
    error: Option<String>,
}

impl Default for WorkbenchState {
    fn default() -> Self {
        Self {
            revision: 0,
            timeline: crate::animation::keyframes::timeline::KeyframeTimelineState::default(),
            player: None,
            action: None,
            time: 0.0,
            channels: TrsChannels::ALL,
            channel_target: None,
            track: 0,
            key: None,
            action_name: String::new(),
            clip_name: String::new(),
            name_source: None,
            cleanup_clip: true,
            error: None,
        }
    }
}

impl WorkbenchState {
    #[must_use]
    pub fn selection(&self) -> Option<AnimationSelection> {
        Some(AnimationSelection {
            player: self.player.clone()?,
            action: self.action.clone()?,
            track: Some(self.track),
            key: self.key,
        })
    }

    pub fn adopt_selection(&mut self, selection: &AnimationSelection, document: &SceneDocument) {
        if selection.clip(document).is_none() {
            return;
        }
        self.error = None;
        if self.selection().as_ref() != Some(selection) {
            self.timeline
                .set_inspector_selection(selection.track, selection.key);
        }
        let changed = self.player.as_ref() != Some(&selection.player)
            || self.action.as_ref() != Some(&selection.action);
        self.player = Some(selection.player.clone());
        self.action = Some(selection.action.clone());
        self.track = selection.track.unwrap_or(0);
        self.key = selection.key;
        if changed {
            self.time = 0.0;
        }
    }

    pub(crate) fn selection_blocked(&mut self) {
        self.error = Some(SELECTION_WARNING.into());
    }

    pub(crate) fn clear_selection_warning(&mut self) {
        if self.error.as_deref() == Some(SELECTION_WARNING) {
            self.error = None;
        }
    }
}

const SELECTION_WARNING: &str = "Apply or revert the animation draft before linking timeline selections. Draft keys remain editable in the Inspector.";

#[derive(Debug)]
pub enum WorkbenchCommand {
    Begin {
        player: String,
        action: String,
        time: f32,
    },
    Seek(f32),
    TogglePlayback,
    End,
    Record {
        target: String,
        channels: TrsChannels,
    },
    RecordView {
        target: String,
    },
    Apply {
        label: String,
        document: Box<SceneDocument>,
    },
    Select(String),
    /// UI-only navigation; the host opens the key Inspector after draft guards.
    Inspect(AnimationSelection),
}

pub fn draw(
    ui: &mut Ui,
    state: &mut WorkbenchState,
    document: &SceneDocument,
    selected: Option<&str>,
    pose: Option<&PoseSession>,
    editable: bool,
) -> Vec<WorkbenchCommand> {
    let mut commands = Vec::new();
    let structural = editable && pose.is_none();
    if state.channel_target.as_deref() != selected {
        state.channel_target = selected.map(str::to_owned);
        state.channels = if selected
            .and_then(|id| document.nodes.iter().find(|node| node.id == id))
            .is_some_and(|node| node.camera.is_some())
        {
            TrsChannels::TR
        } else {
            TrsChannels::ALL
        };
    }
    if let Some(pose) = pose {
        state.player = Some(pose.player.clone());
        state.action = Some(pose.action.clone());
        state.time = pose.time;
    } else if editable {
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
        if let Some(player) = state
            .player
            .as_ref()
            .and_then(|id| document.animation.players.get(id))
            && state
                .action
                .as_ref()
                .is_none_or(|name| !player.actions.contains_key(name))
        {
            state.action = player.actions.keys().next().cloned();
        }
    }
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled_ui(structural, |ui| {
            let label = state.player.as_deref()
                .map_or_else(|| "Choose player".into(), |id| node_label(document, id));
            egui::ComboBox::from_id_salt("workbench-player")
                .selected_text(display_name::compact_name(&label, 24))
                .width(175.0).truncate().show_ui(ui, |ui| {
                    for id in document.animation.players.keys() {
                        if display_name::selectable_value(ui, &mut state.player, Some(id.clone()), id, &node_label(document, id)).changed() {
                            state.action = None; state.time = 0.0; state.track = 0; state.key = None;
                        }
                    }
                }).response.on_hover_text(label);
            if let Some(player) = state.player.as_ref().and_then(|id| document.animation.players.get(id)) {
                if state.action.as_ref().is_none_or(|name| !player.actions.contains_key(name)) {
                    state.action = player.actions.keys().next().cloned();
                }
                let label = state.action.clone().unwrap_or_else(|| "Choose action".into());
                egui::ComboBox::from_id_salt("workbench-action")
                    .selected_text(display_name::compact_name(&label, 24))
                    .width(175.0).truncate().show_ui(ui, |ui| {
                        for name in player.actions.keys() {
                            if display_name::selectable_value(ui, &mut state.action, Some(name.clone()), name, name).changed() {
                                state.time = 0.0; state.track = 0; state.key = None;
                            }
                        }
                    }).response.on_hover_text(label);
            }
            if ui.button("New TRS clip").on_hover_text("Create tracks on the selected node at time 0, using the enabled T/R/S channels").clicked() {
                if let Some(target) = selected {
                    match authoring::create_transform_clip(document, target, state.channels) {
                        Ok(candidate) => {
                            select_added_action(state, document, &candidate);
                            emit(state, &mut commands, "Create transform animation", Ok(candidate));
                        }
                        Err(error) => state.error = Some(error.to_string()),
                    }
                } else {
                    state.error = Some("Select a node to animate.".into());
                }
            }
        });
        ui.scope_builder(egui::UiBuilder::new().id(egui::Id::new("workbench-clips-menu")), |ui| {
        egui::containers::menu::MenuButton::new("Clips")
            .config(egui::containers::menu::MenuConfig::new()
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside))
            .ui(ui, |ui| {
            ui.set_max_width(400.0);
            egui::ScrollArea::vertical().max_height(500.0).min_scrolled_height(280.0).show(ui, |ui| {
            if let (Some(player), Some(action)) = (state.player.clone(), state.action.clone())
                && let Some(binding) = document.animation.players.get(&player).and_then(|player| player.actions.get(&action)) {
                management(ui, state, document, &player, &action, &binding.clip,
                    editable && pose.is_none_or(|pose| !pose.playing), &mut commands);
            }
            unbound_clips(ui, state, document, structural, &mut commands);
            });
        });
        });
    });
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::from_rgb(231, 165, 102), error);
    }
    if let (Some(player), Some(action)) = (state.player.clone(), state.action.clone()) {
        action_panel(
            ui,
            state,
            document,
            &player,
            &action,
            selected,
            pose,
            editable,
            &mut commands,
        );
    } else {
        ui.horizontal(|ui| {
            ui.checkbox(&mut state.channels.translation, "T");
            ui.checkbox(&mut state.channels.rotation, "R");
            ui.checkbox(&mut state.channels.scale, "S");
        });
        ui.weak("Select a node and create a TRS clip, or choose an existing action.");
    }
    commands
}

fn unbound_clips(
    ui: &mut Ui,
    state: &mut WorkbenchState,
    document: &SceneDocument,
    editable: bool,
    commands: &mut Vec<WorkbenchCommand>,
) {
    ui.collapsing("Unbound clips", |ui| {
        let mut count = 0;
        for (id, clip) in &document.animation.clips {
            if !authoring::clip_references(document, id).is_empty() {
                continue;
            }
            count += 1;
            ui.push_id(id, |ui| {
                ui.horizontal(|ui| {
                    display_name::label(ui, &display_name::node_name(Some(&clip.name), id));
                    if ui
                        .add_enabled(editable, egui::Button::new("Delete clip"))
                        .clicked()
                    {
                        emit(
                            state,
                            commands,
                            "Delete unbound clip",
                            authoring::delete_clip(document, id),
                        );
                    }
                });
            });
        }
        if count == 0 {
            ui.weak("No unbound clips.");
        }
    });
}

fn node_label(document: &SceneDocument, id: &str) -> String {
    let name = document
        .nodes
        .iter()
        .find(|node| node.id == id)
        .and_then(|node| node.name.as_deref());
    display_name::node_name(name, id)
}

#[allow(clippy::too_many_arguments)]
fn action_panel(
    ui: &mut Ui,
    state: &mut WorkbenchState,
    document: &SceneDocument,
    player: &str,
    action: &str,
    selected: Option<&str>,
    pose: Option<&PoseSession>,
    editable: bool,
    commands: &mut Vec<WorkbenchCommand>,
) {
    let Some(binding) = document
        .animation
        .players
        .get(player)
        .and_then(|value| value.actions.get(action))
    else {
        return;
    };
    let Some(clip) = document.animation.clips.get(&binding.clip) else {
        return;
    };
    let references = authoring::clip_references(document, &binding.clip);
    let structural = editable && pose.is_none_or(|pose| !pose.playing);
    let unique = references.len() <= 1;
    ui.horizontal_wrapped(|ui| {
        let mut cursor = state.time;
        let number = ui.add_enabled(editable, egui::DragValue::new(&mut cursor)
            .speed(0.05).range(0.0..=f32::MAX).clamp_existing_to_range(false).suffix(" s"))
            .on_hover_text("Enter an exact time. Recording past the clip end extends it.");
        if number.changed() && cursor.is_finite() && cursor >= 0.0 {
            seek(state, commands, pose.is_some(), cursor);
        }
        if ui.add_enabled(editable, egui::Button::new(if pose.is_some_and(|pose| pose.playing) { "Pause" } else if pose.is_some() { "Play" } else { "Edit pose" })).clicked() {
            if pose.is_some() { commands.push(WorkbenchCommand::TogglePlayback); }
            else { commands.push(WorkbenchCommand::Begin { player: player.into(), action: action.into(), time: state.time }); }
        }
        if pose.is_some() && ui.button("End pose").on_hover_text("Return to the authored scene; unrecorded pose edits are discarded").clicked() {
            commands.push(WorkbenchCommand::End);
        }
        ui.separator();
        ui.checkbox(&mut state.channels.translation, "T").on_hover_text("Capture translation");
        ui.checkbox(&mut state.channels.rotation, "R").on_hover_text("Capture rotation");
        ui.checkbox(&mut state.channels.scale, "S").on_hover_text("Capture scale");
        let can_record = editable && pose.is_some_and(|pose| !pose.playing) && unique;
        if ui.add_enabled(can_record && selected.is_some() && !state.channels.is_empty(), egui::Button::new("Capture TRS")).clicked()
            && let Some(target) = selected {
            commands.push(WorkbenchCommand::Record { target: target.into(), channels: state.channels });
        }
        let camera = selected.and_then(|id| document.nodes.iter().find(|node| node.id == id)).filter(|node| node.camera.is_some());
        if let Some(camera) = camera
            && ui.add_enabled(can_record, egui::Button::new("Capture editor view (TR)")).on_hover_text("Record the editor navigation camera's position and rotation on the selected scene camera").clicked() {
            commands.push(WorkbenchCommand::RecordView { target: camera.id.clone() });
        }
        ui.weak(format!("{:.2} s · {} tracks", clip.duration, clip.tracks.len())).on_hover_text(&clip.name);
        if !unique && ui.add_enabled(structural, egui::Button::new("Make unique")).on_hover_text("Duplicate this shared clip before editing its keys").clicked() {
            emit(state, commands, "Make animation clip unique", authoring::make_clip_unique(document, player, action));
        }
    });
    state.timeline.set_selected_target(selected);
    for command in crate::animation::keyframes::timeline::draw(
        ui,
        &mut state.timeline,
        crate::animation::keyframes::timeline::TimelineInput {
            document,
            player,
            action,
            revision: state.revision,
            time: state.time,
            editable: structural,
            seekable: editable,
        },
    ) {
        match command {
            crate::animation::keyframes::timeline::TimelineCommand::Seek(time) => {
                seek(state, commands, pose.is_some(), time);
            }
            crate::animation::keyframes::timeline::TimelineCommand::Apply { label, document } => {
                commands.push(WorkbenchCommand::Apply { label, document });
            }
            crate::animation::keyframes::timeline::TimelineCommand::Select { track, key } => {
                state.track = track;
                state.key = key;
                if let Some(selection) = state.selection() {
                    commands.push(WorkbenchCommand::Inspect(selection));
                }
            }
        }
    }
}

fn seek(state: &mut WorkbenchState, commands: &mut Vec<WorkbenchCommand>, posing: bool, time: f32) {
    state.time = time;
    if posing {
        commands.push(WorkbenchCommand::Seek(time));
    } else if let (Some(player), Some(action)) = (&state.player, &state.action) {
        commands.push(WorkbenchCommand::Begin {
            player: player.clone(),
            action: action.clone(),
            time,
        });
    }
}

fn emit(
    state: &mut WorkbenchState,
    commands: &mut Vec<WorkbenchCommand>,
    label: &str,
    result: myth_scene_io::Result<SceneDocument>,
) {
    match result {
        Ok(document) => {
            state.error = None;
            commands.push(WorkbenchCommand::Apply {
                label: label.into(),
                document: Box::new(document),
            });
        }
        Err(error) => state.error = Some(error.to_string()),
    }
}

fn select_added_action(state: &mut WorkbenchState, before: &SceneDocument, after: &SceneDocument) {
    for (player, data) in &after.animation.players {
        if let Some(action) = data.actions.keys().find(|action| {
            before
                .animation
                .players
                .get(player)
                .is_none_or(|old| !old.actions.contains_key(*action))
        }) {
            state.player = Some(player.clone());
            state.action = Some(action.clone());
            state.time = 0.0;
            state.track = 0;
            state.key = None;
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn management(
    ui: &mut Ui,
    state: &mut WorkbenchState,
    document: &SceneDocument,
    player: &str,
    action: &str,
    clip_id: &str,
    editable: bool,
    commands: &mut Vec<WorkbenchCommand>,
) {
    let Some(clip) = document.animation.clips.get(clip_id) else {
        return;
    };
    let source = (
        player.to_owned(),
        action.to_owned(),
        clip_id.to_owned(),
        clip.name.clone(),
    );
    if state.name_source.as_ref() != Some(&source) {
        state.action_name = action.into();
        state.clip_name.clone_from(&clip.name);
        state.name_source = Some(source);
    }
    ui.group(|ui| {
        ui.set_max_width(320.0);
        ui.strong("Action / clip");
        ui.add_enabled_ui(editable, |ui| {
            ui.label("Action name");
            ui.add(egui::TextEdit::singleline(&mut state.action_name).desired_width(f32::INFINITY))
                .on_hover_text(action);
            let name = state.action_name.trim().to_owned();
            if ui.add_enabled(!name.is_empty() && name != action, egui::Button::new("Rename action")).clicked() {
                let result = authoring::rename_action(document, player, action, &name);
                if result.is_ok() { state.action = Some(name); }
                emit(state, commands, "Rename animation action", result);
            }
            ui.label("Clip name");
            ui.add(egui::TextEdit::singleline(&mut state.clip_name).desired_width(f32::INFINITY))
                .on_hover_text(&clip.name);
            let name = state.clip_name.trim().to_owned();
            if ui.add_enabled(!name.is_empty() && name != clip.name, egui::Button::new("Rename clip")).clicked() {
                emit(state, commands, "Rename animation clip", authoring::rename_clip(document, clip_id, &name));
            }
            if authoring::clip_references(document, clip_id).len() > 1 {
                ui.weak("Renaming this clip updates its label for every referencing action.");
            }
            ui.separator();
            if ui.button("Duplicate action").on_hover_text("Create an action with an independent copy of this clip").clicked() {
                match authoring::duplicate_action(document, player, action) {
                    Ok(candidate) => {
                        select_added_action(state, document, &candidate);
                        emit(state, commands, "Duplicate animation action", Ok(candidate));
                    }
                    Err(error) => state.error = Some(error.to_string()),
                }
            }
            ui.checkbox(&mut state.cleanup_clip, "Delete clip if no actions use it");
            if ui.button("Remove action").on_hover_text("Remove this action; a shared clip is retained for its other actions").clicked() {
                let result = authoring::remove_action(document, player, action, state.cleanup_clip);
                if result.is_ok() {
                    state.action = None; state.time = 0.0; state.track = 0; state.key = None;
                }
                emit(state, commands, "Remove animation action", result);
            }
        });
        if !editable { ui.weak("Pause playback and wait for the current operation to finish before managing actions and clips."); }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_authoring_transport_never_seeks_or_changes_the_document() {
        let source = crate::scene::session::EditorSession::new(std::env::temp_dir()).unwrap();
        let target = source
            .document
            .nodes
            .iter()
            .find(|node| node.camera.is_some())
            .unwrap()
            .id
            .clone();
        let document =
            authoring::create_transform_clip(&source.document, &target, TrsChannels::TR).unwrap();
        let action = document.animation.players[&target]
            .actions
            .keys()
            .next()
            .unwrap()
            .clone();
        let mut pose = PoseSession::new(&target, action, 0.0);
        pose.playing = true;
        let mut state = WorkbenchState::default();
        let context = egui::Context::default();
        for frame in 0..180 {
            pose.time = frame as f32 / 60.0;
            let mut commands = Vec::new();
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(900.0, 550.0),
                    )),
                    time: Some(f64::from(frame) / 60.0),
                    ..Default::default()
                },
                |ui| {
                    commands.extend(draw(
                        ui,
                        &mut state,
                        &document,
                        Some(&target),
                        Some(&pose),
                        true,
                    ));
                },
            );
            assert!(commands.is_empty(), "idle controls emitted {commands:?}");
            assert_eq!(state.time.to_bits(), pose.time.to_bits());
        }
        assert!(state.channels.translation && state.channels.rotation && !state.channels.scale);
    }
}
