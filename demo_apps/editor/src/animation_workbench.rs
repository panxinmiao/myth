//! Pose authoring UI. Commands target an isolated pose session or one document
//! transaction; text fields never become implicit scene edits.
pub use crate::animation_authoring::TrsChannels;
use crate::{animation_authoring as authoring, animation_pose::PoseSession, display_name};
use egui::Ui;
use myth_scene_io::{AnimationInterpolation, SceneDocument};

#[derive(Clone, Debug)]
pub struct WorkbenchState {
    pub revision: u64,
    pub timeline: crate::keyframe_timeline::KeyframeTimelineState,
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
            timeline: crate::keyframe_timeline::KeyframeTimelineState::default(),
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
        ui.strong("ANIMATION WORKBENCH");
        if pose.is_some()
            && ui
                .button("End pose")
                .on_hover_text("Return to the authored scene; unrecorded pose edits are discarded")
                .clicked()
        {
            commands.push(WorkbenchCommand::End);
        }
        ui.add_enabled_ui(structural, |ui| {
            if ui
                .button("New TRS clip")
                .on_hover_text("Create tracks on the selected node at time 0")
                .clicked()
            {
                if let Some(target) = selected {
                    match authoring::create_transform_clip(document, target, state.channels) {
                        Ok(candidate) => {
                            select_added_action(state, document, &candidate);
                            emit(
                                state,
                                &mut commands,
                                "Create transform animation",
                                Ok(candidate),
                            );
                        }
                        Err(error) => state.error = Some(error.to_string()),
                    }
                } else {
                    state.error = Some("Select a node to animate.".into());
                }
            }
        });
        ui.checkbox(&mut state.channels.translation, "T");
        ui.checkbox(&mut state.channels.rotation, "R");
        ui.checkbox(&mut state.channels.scale, "S");
    });
    ui.add_enabled_ui(structural, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Player");
            let label = state
                .player
                .as_deref()
                .map_or_else(|| "Choose player".into(), |id| node_label(document, id));
            display_name::combo_box(ui, "workbench-player", &label, |ui| {
                for id in document.animation.players.keys() {
                    if display_name::selectable_value(
                        ui,
                        &mut state.player,
                        Some(id.clone()),
                        id,
                        &node_label(document, id),
                    )
                    .changed()
                    {
                        state.action = None;
                        state.time = 0.0;
                        state.track = 0;
                        state.key = None;
                    }
                }
            });
            if let Some(player) = state
                .player
                .as_ref()
                .and_then(|id| document.animation.players.get(id))
            {
                ui.label("Action");
                let label = state
                    .action
                    .clone()
                    .unwrap_or_else(|| "Choose action".into());
                display_name::combo_box(ui, "workbench-action", &label, |ui| {
                    for name in player.actions.keys() {
                        if display_name::selectable_value(
                            ui,
                            &mut state.action,
                            Some(name.clone()),
                            name,
                            name,
                        )
                        .changed()
                        {
                            state.time = 0.0;
                            state.track = 0;
                            state.key = None;
                        }
                    }
                });
            }
        });
    });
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
        ui.weak("Select a node and create a TRS clip, or choose an existing action.");
    }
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
                        .add_enabled(structural, egui::Button::new("Delete clip"))
                        .clicked()
                    {
                        emit(
                            state,
                            &mut commands,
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
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::from_rgb(231, 165, 102), error);
    }
    commands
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
        display_name::label(
            ui,
            &display_name::node_name(Some(&clip.name), &binding.clip),
        );
        ui.weak(format!(
            "{} tracks · {:.3} s · {} action(s)",
            clip.tracks.len(),
            clip.duration,
            references.len()
        ));
        if ui.small_button("Select player").clicked() {
            commands.push(WorkbenchCommand::Select(player.into()));
        }
        if !unique
            && ui
                .add_enabled(structural, egui::Button::new("Make unique"))
                .clicked()
        {
            emit(
                state,
                commands,
                "Make animation clip unique",
                authoring::make_clip_unique(document, player, action),
            );
        }
    });
    if !unique {
        ui.weak("Shared clip: Make unique before recording or deleting keys.");
    }
    ui.horizontal_wrapped(|ui| {
        let mut cursor = state.time;
        let maximum = clip.duration.max(cursor).max(1.0);
        let slider = ui.add_enabled(editable, egui::Slider::new(&mut cursor, 0.0..=maximum)
            .clamping(egui::SliderClamping::Edits).show_value(false));
        let number = ui.add_enabled(editable, egui::DragValue::new(&mut cursor)
            .speed(0.05).range(0.0..=f32::MAX).clamp_existing_to_range(false).suffix(" s"))
            .on_hover_text("Enter 0, 2, 4… seconds to record poses. Beyond the clip end, sampling holds the last pose; recording extends the clip.");
        if (slider.changed() || number.changed()) && cursor.is_finite() && cursor >= 0.0 {
            seek(state, commands, pose.is_some(), cursor);
        }
        if ui.add_enabled(editable, egui::Button::new(if pose.is_some_and(|pose| pose.playing) { "Pause" } else if pose.is_some() { "Play" } else { "Edit pose" })).clicked() {
            if pose.is_some() { commands.push(WorkbenchCommand::TogglePlayback); }
            else { commands.push(WorkbenchCommand::Begin { player: player.into(), action: action.into(), time: state.time }); }
        }
    });
    ui.horizontal_wrapped(|ui| {
        let can_record = editable && pose.is_some_and(|pose| !pose.playing) && unique;
        if ui.add_enabled(can_record && selected.is_some() && !state.channels.is_empty(), egui::Button::new("Capture TRS")).clicked()
            && let Some(target) = selected {
            commands.push(WorkbenchCommand::Record { target: target.into(), channels: state.channels });
        }
        let camera = selected.and_then(|id| document.nodes.iter().find(|node| node.id == id)).filter(|node| node.camera.is_some());
        if ui.add_enabled(can_record && camera.is_some(), egui::Button::new("Capture editor view (TR)")).on_hover_text("Record the editor navigation camera's position and rotation on the selected scene camera").clicked()
            && let Some(camera) = camera {
            commands.push(WorkbenchCommand::RecordView { target: camera.id.clone() });
        }
        if let Some(target) = selected { display_name::label(ui, &node_label(document, target)); }
    });
    for command in crate::keyframe_timeline::draw(
        ui,
        &mut state.timeline,
        crate::keyframe_timeline::TimelineInput {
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
            crate::keyframe_timeline::TimelineCommand::Seek(time) => {
                seek(state, commands, pose.is_some(), time);
            }
            crate::keyframe_timeline::TimelineCommand::Apply { label, document } => {
                commands.push(WorkbenchCommand::Apply { label, document });
            }
        }
    }
    ui.collapsing("Tracks and keys", |ui| {
        if state.track >= clip.tracks.len() {
            state.track = 0;
            state.key = None;
        }
        let selected_label = clip.tracks.get(state.track).map_or_else(
            || "No track".into(),
            |track| {
                format!(
                    "{} · {}",
                    property_label(track.property),
                    binding
                        .targets
                        .get(state.track)
                        .map_or_else(String::new, |target| node_label(document, target))
                )
            },
        );
        display_name::combo_box(ui, "workbench-track", &selected_label, |ui| {
            for (index, track) in clip.tracks.iter().enumerate() {
                let label = format!(
                    "{} · {}",
                    property_label(track.property),
                    binding
                        .targets
                        .get(index)
                        .map_or_else(String::new, |id| node_label(document, id))
                );
                if display_name::selectable_value(
                    ui,
                    &mut state.track,
                    index,
                    ("track", index),
                    &label,
                )
                .changed()
                {
                    state.key = None;
                }
            }
        });
        if let Some(track) = clip.tracks.get(state.track) {
            egui::ScrollArea::horizontal()
                .id_salt("workbench-key-times")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for (index, &time) in track.times.iter().enumerate().take(1024) {
                            if display_name::small_button(
                                ui,
                                ("key", state.track, index, time.to_bits()),
                                &format!("{time:.3} s"),
                            )
                            .clicked()
                                && editable
                            {
                                state.key = Some(index);
                                seek(state, commands, pose.is_some(), time);
                            }
                        }
                    });
                });
            if track.times.len() > 1024 {
                ui.weak("First 1024 key markers shown; enter an exact time to seek further.");
            }
            let mutable =
                structural && unique && track.interpolation != AnimationInterpolation::CubicSpline;
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        mutable
                            && track.times.len() > 1
                            && state.key.is_some_and(|key| key < track.times.len()),
                        egui::Button::new("Delete selected key"),
                    )
                    .clicked()
                    && let Some(key) = state.key
                {
                    emit(
                        state,
                        commands,
                        "Delete animation key",
                        authoring::delete_key(
                            document,
                            &binding.clip,
                            state.track,
                            key,
                            track.times[key],
                        ),
                    );
                    state.key = None;
                }
                if ui
                    .add_enabled(
                        structural && unique && clip.tracks.len() > 1,
                        egui::Button::new("Remove track"),
                    )
                    .clicked()
                {
                    emit(
                        state,
                        commands,
                        "Remove animation track",
                        authoring::remove_track(document, player, action, state.track),
                    );
                    state.key = None;
                }
            });
            if track.times.len() == 1 || clip.tracks.len() == 1 {
                ui.weak(
                    "Keep the last key/track, or use Remove action below to remove the animation.",
                );
            }
            if track.interpolation == AnimationInterpolation::CubicSpline {
                ui.weak("CubicSpline key values and tangents are read only.");
            }
        }
    });
    management(
        ui,
        state,
        document,
        player,
        action,
        &binding.clip,
        structural,
        commands,
    );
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

fn property_label(property: myth_scene_io::AnimationProperty) -> &'static str {
    use myth_scene_io::AnimationProperty;
    match property {
        AnimationProperty::Translation => "Translation",
        AnimationProperty::Rotation => "Rotation",
        AnimationProperty::Scale => "Scale",
        AnimationProperty::Weights => "Morph weights",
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
    ui.collapsing("Manage action / clip", |ui| {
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
        let source = crate::session::EditorSession::new(std::env::temp_dir()).unwrap();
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
