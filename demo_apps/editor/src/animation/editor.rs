//! Animation authoring panels. Draft startup settings are applied as one undo
//! command; timeline transport only changes the separate Play instance.

use egui::{Color32, Ui};
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation, AnimationLoopMode,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues, NodeId,
    SceneDocument, SceneIoError,
};

use crate::animation::preview::PreviewCommand;
use crate::animation::preview::PreviewStatus;
use crate::animation::selection::AnimationSelection;
use crate::ui::display_name;

#[derive(Clone, Debug, Default)]
pub struct AnimationUiState {
    player: Option<NodeId>,
    action: Option<String>,
    track: Option<usize>,
    key: Option<usize>,
    pub timeline: crate::animation::keyframes::timeline::KeyframeTimelineState,
    pub revision: u64,
    /// The integrated editor already exposes scene Pause/Step in its toolbar.
    /// Standalone panels retain these controls for previews and embedders.
    pub scene_transport_in_toolbar: bool,
    draft: Option<PlayerDraft>,
    new_clip: String,
    new_action: String,
    new_targets: Vec<NodeId>,
    message: Option<String>,
    #[cfg(test)]
    pub(crate) preview_slider_rect: Option<egui::Rect>,
    #[cfg(test)]
    pub(crate) preview_toggle_rect: Option<egui::Rect>,
    #[cfg(test)]
    pub(crate) selected_play_rect: Option<egui::Rect>,
}

impl AnimationUiState {
    #[cfg(test)]
    pub(crate) fn test_selection_and_draft(
        &self,
    ) -> (Option<NodeId>, Option<AnimationPlayerDocument>, bool) {
        (
            self.player.clone(),
            self.draft.as_ref().map(|draft| draft.value.clone()),
            self.has_pending_changes(),
        )
    }

    #[must_use]
    pub fn selection(&self) -> Option<AnimationSelection> {
        Some(AnimationSelection {
            player: self.player.clone()?,
            action: self.action.clone()?,
            track: self.track,
            key: self.key,
        })
    }

    #[must_use]
    pub fn can_adopt_selection(&self, selection: &AnimationSelection) -> bool {
        !self.has_pending_changes()
            || self
                .selection()
                .is_some_and(|current| current.same_action(selection))
    }

    pub fn adopt_selection(
        &mut self,
        selection: &AnimationSelection,
        document: &SceneDocument,
    ) -> bool {
        if !self.can_adopt_selection(selection) || selection.clip(document).is_none() {
            return false;
        }
        if self.selection().as_ref() != Some(selection) {
            self.timeline
                .set_inspector_selection(selection.track, selection.key);
        }
        if self.player.as_ref() != Some(&selection.player) {
            self.draft = None;
        }
        self.player = Some(selection.player.clone());
        self.action = Some(selection.action.clone());
        self.track = selection.track;
        self.key = selection.key;
        true
    }

    #[must_use]
    pub fn has_pending_changes(&self) -> bool {
        self.draft
            .as_ref()
            .is_some_and(|draft| draft.value != draft.source)
    }

    /// Refresh draft provenance even while this panel is not visible. Unrelated
    /// document edits preserve local startup changes until Apply or Reset.
    pub fn reconcile(&mut self, document: &SceneDocument) {
        if self
            .draft
            .as_ref()
            .is_some_and(|draft| document.animation.players.get(&draft.node) != Some(&draft.source))
        {
            self.draft = None;
        }
    }
}

#[derive(Clone, Debug)]
struct PlayerDraft {
    node: NodeId,
    source: AnimationPlayerDocument,
    value: AnimationPlayerDocument,
}

#[derive(Debug)]
pub enum AnimationCommand {
    ReplaceDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    /// Continuous authoring gesture, grouped by the editor's drag transaction.
    EditMorph {
        label: String,
        document: Box<SceneDocument>,
    },
    Select(NodeId),
    Preview(PreviewCommand),
    /// UI-only navigation, guarded against replacing an unapplied clip draft.
    Inspect(AnimationSelection),
}

pub fn draw(
    ui: &mut Ui,
    state: &mut AnimationUiState,
    document: &SceneDocument,
    selected: Option<&str>,
    preview: Option<&PreviewStatus>,
    editable: bool,
) -> Vec<AnimationCommand> {
    let mut commands = Vec::new();
    if let Some(preview) = preview
        && !state.scene_transport_in_toolbar
    {
        ui.horizontal(|ui| {
            let toggle = ui
                .button(if preview.paused { "Resume" } else { "Pause" })
                .on_hover_text("Control the whole scene preview, including SceneLogic");
            #[cfg(test)]
            {
                state.preview_toggle_rect = Some(toggle.rect);
            }
            if toggle.clicked() {
                commands.push(AnimationCommand::Preview(if preview.paused {
                    PreviewCommand::Resume
                } else {
                    PreviewCommand::Pause
                }));
            }
            if ui
                .add_enabled(preview.paused, egui::Button::new("Step 1/60 s"))
                .clicked()
            {
                commands.push(AnimationCommand::Preview(PreviewCommand::Step));
            }
        });
    }
    if let Some(message) = state.message.as_ref() {
        ui.colored_label(Color32::from_rgb(231, 165, 102), message);
    }
    if state.has_pending_changes() {
        ui.weak("Apply or reset startup settings before changing players or actions.");
    }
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
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled_ui(!state.has_pending_changes(), |ui| {
            let full = state
                .player
                .as_deref()
                .map_or_else(|| "No player".into(), |id| node_label(document, id));
            display_name::combo_box(ui, "animation_player", &full, |ui| {
                for id in document.animation.players.keys() {
                    display_name::selectable_value(
                        ui,
                        &mut state.player,
                        Some(id.clone()),
                        id,
                        &node_label(document, id),
                    );
                }
            });
        });
        if let Some(player) = &state.player
            && ui.small_button("Select player node").clicked()
        {
            commands.push(AnimationCommand::Select(player.clone()));
        }
        ui.menu_button("Player tools", |ui| {
            if let Some(selected) = selected {
                if ui
                    .add_enabled(
                        editable
                            && !state.has_pending_changes()
                            && !document.animation.players.contains_key(selected),
                        egui::Button::new("Add player to selection"),
                    )
                    .clicked()
                {
                    let mut candidate = document.clone();
                    candidate
                        .animation
                        .players
                        .insert(selected.into(), AnimationPlayerDocument::default());
                    state.player = Some(selected.into());
                    emit_document(state, &mut commands, "Add animation player", candidate);
                }
                if ui
                    .add_enabled(
                        editable && !state.has_pending_changes(),
                        egui::Button::new("Add rotation clip"),
                    )
                    .on_hover_text("Create a four-second authored turn on the selected node")
                    .clicked()
                {
                    match create_rotation_clip(document, selected) {
                        Ok(candidate) => {
                            state.player = Some(selected.into());
                            emit_document(state, &mut commands, "Add rotation clip", candidate);
                        }
                        Err(error) => state.message = Some(error.to_string()),
                    }
                }
            }
        });
        ui.scope_builder(
            egui::UiBuilder::new().id(egui::Id::new("animation-library-menu")),
            |ui| {
                egui::containers::menu::MenuButton::new("Library / morph")
                    .config(
                        egui::containers::menu::MenuConfig::new()
                            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                    )
                    .ui(ui, |ui| {
                        ui.set_max_width(400.0);
                        egui::ScrollArea::vertical()
                            .max_height(500.0)
                            .min_scrolled_height(280.0)
                            .show(ui, |ui| {
                                ui.collapsing("Clip library", |ui| {
                                    for (id, clip) in &document.animation.clips {
                                        ui.horizontal_wrapped(|ui| {
                                            display_name::label(
                                                ui,
                                                &display_name::node_name(Some(&clip.name), id),
                                            );
                                            ui.weak(format!(
                                                "{:.3} s  |  {} tracks / {} events",
                                                clip.duration,
                                                clip.tracks.len(),
                                                clip.events.len()
                                            ));
                                        });
                                    }
                                    if document.animation.clips.is_empty() {
                                        ui.weak("No clips in this scene");
                                    }
                                });
                                morph_and_skin(
                                    ui,
                                    state,
                                    document,
                                    selected,
                                    editable,
                                    &mut commands,
                                );
                            });
                    });
            },
        );
    });
    state.timeline.set_selected_target(selected);
    if let Some(player) = state.player.clone() {
        player_panel(
            ui,
            state,
            document,
            &player,
            preview,
            editable,
            &mut commands,
        );
    } else {
        ui.label("Import an animated GLB/glTF, or select a node and add a rotation clip.");
    }
    commands
}

fn player_panel(
    ui: &mut Ui,
    state: &mut AnimationUiState,
    document: &SceneDocument,
    player_id: &str,
    preview: Option<&PreviewStatus>,
    editable: bool,
    commands: &mut Vec<AnimationCommand>,
) {
    let Some(player) = document.animation.players.get(player_id) else {
        return;
    };
    if state
        .draft
        .as_ref()
        .is_none_or(|draft| draft.node != player_id || draft.source != *player)
    {
        state.draft = Some(PlayerDraft {
            node: player_id.into(),
            source: player.clone(),
            value: player.clone(),
        });
    }
    if state
        .action
        .as_ref()
        .is_none_or(|name| !player.actions.contains_key(name))
    {
        state.action = player.actions.keys().next().cloned();
    }
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled_ui(!state.has_pending_changes(), |ui| {
            let label = state.action.as_deref().unwrap_or("Choose action");
            egui::ComboBox::from_id_salt("playback-action")
                .selected_text(display_name::compact_name(label, 32))
                .width(240.0)
                .truncate()
                .show_ui(ui, |ui| {
                    for name in player.actions.keys() {
                        if display_name::selectable_value(
                            ui,
                            &mut state.action,
                            Some(name.clone()),
                            (player_id, name),
                            name,
                        )
                        .changed()
                        {
                            state.track = None;
                            state.key = None;
                        }
                    }
                });
        });
        ui.scope_builder(egui::UiBuilder::new().id(egui::Id::new(("animation-startup-menu", player_id))), |ui| {
        egui::containers::menu::MenuButton::new(
            if state.has_pending_changes() {
                "Startup / actions *"
            } else {
                "Startup / actions"
            })
            .config(egui::containers::menu::MenuConfig::new()
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside))
            .ui(ui, |ui| {
                ui.set_max_width(370.0);
                    egui::ScrollArea::vertical()
                        .max_height(500.0)
                        .min_scrolled_height(280.0)
                    .show(ui, |ui| {
                        startup_panel(ui, state, document, player_id, editable, commands);
                    });
            },
        );
        });
        if let Some(name) = &state.action
            && let Some(action) = player.actions.get(name)
            && let Some(clip) = document.animation.clips.get(&action.clip) {
            let play = ui.add_enabled(!state.has_pending_changes() && (editable || preview.is_some()), egui::Button::new("Play selected"))
                .on_hover_text(format!("Preview this action solo in its player. Startup settings remain unchanged.\n{}", clip.name));
            #[cfg(test)] { state.selected_play_rect = Some(play.rect); }
            if play.clicked() {
                commands.push(AnimationCommand::Preview(PreviewCommand::PlayAction { player: player_id.into(), action: name.clone() }));
            }
            ui.weak(format!("{:.2} s", clip.duration)).on_hover_text(&clip.name);
        }
        if player.actions.is_empty() {
            ui.weak("This player has no actions");
        }
    });
    if let Some(name) = state.action.clone()
        && let Some(action) = player.actions.get(&name)
        && let Some(clip) = document.animation.clips.get(&action.clip)
    {
        let status = preview
            .and_then(|status| status.actions.get(player_id))
            .and_then(|actions| actions.get(&name));
        if let Some(status) = status {
            ui.horizontal(|ui| {
                let mut time = status.time;
                let slider = ui.add(
                    egui::Slider::new(&mut time, 0.0..=status.duration)
                        // Always-clamping also rounds existing values to
                        // max_decimals on idle frames. That emitted Seek and
                        // paused playback at its first fractional frame.
                        .clamping(egui::SliderClamping::Edits)
                        .suffix(" s")
                        .max_decimals(3),
                );
                #[cfg(test)]
                {
                    state.preview_slider_rect = Some(slider.rect);
                }
                if slider.changed() {
                    commands.push(AnimationCommand::Preview(PreviewCommand::Seek {
                        player: player_id.into(),
                        action: name.clone(),
                        time,
                    }));
                }
                ui.weak(format!(
                    "{} / {:.2}x / weight {:.2}{}",
                    if status.enabled {
                        "Enabled"
                    } else {
                        "Disabled"
                    },
                    status.time_scale,
                    status.weight,
                    if status.paused {
                        " / action paused"
                    } else {
                        ""
                    }
                ));
            });
            if !status.enabled {
                ui.weak("This action is disabled in the current preview. Use Play selected; enable its startup settings after stopping to save automatic playback.");
            } else if status.paused {
                ui.weak("This action is paused. Play selected resumes it; completed one-shot clips restart.");
            } else if status.time_scale == 0.0 {
                ui.weak("This action has zero playback speed. Use Play selected, or stop and edit its startup speed.");
            }
        }
        if !clip.events.is_empty() {
            ui.menu_button(format!("Events ({})", clip.events.len()), |ui| {
                for event in &clip.events {
                    ui.horizontal(|ui| {
                        ui.label(format!("{:.3} s", event.time));
                        display_name::label(ui, &event.name);
                    });
                }
            });
        }
        for command in crate::animation::keyframes::timeline::draw_preview(
            ui,
            &mut state.timeline,
            crate::animation::keyframes::timeline::TimelineInput {
                document,
                player: player_id,
                action: &name,
                revision: state.revision,
                time: status.map_or(action.start_time, |status| status.time),
                editable: false,
                seekable: preview.is_some(),
            },
        ) {
            match command {
                crate::animation::keyframes::timeline::TimelineCommand::Select { track, key } => {
                    state.track = Some(track);
                    state.key = key;
                    if let Some(selection) = state.selection() {
                        commands.push(AnimationCommand::Inspect(selection));
                    }
                }
                crate::animation::keyframes::timeline::TimelineCommand::Seek(time) => {
                    commands.push(AnimationCommand::Preview(PreviewCommand::Seek {
                        player: player_id.into(),
                        action: name.clone(),
                        time,
                    }));
                }
                crate::animation::keyframes::timeline::TimelineCommand::Apply { .. } => {}
            }
        }
    }
}

fn startup_panel(
    ui: &mut Ui,
    state: &mut AnimationUiState,
    document: &SceneDocument,
    player_id: &str,
    editable: bool,
    commands: &mut Vec<AnimationCommand>,
) {
    let Some(player) = document.animation.players.get(player_id) else {
        return;
    };
    let mut apply = false;
    let mut reset = false;
    ui.collapsing("Startup configuration", |ui| {
        ui.add_enabled_ui(editable, |ui| {
            let draft = &mut state
                .draft
                .as_mut()
                .expect("initialized player draft")
                .value;
            ui.horizontal(|ui| {
                ui.checkbox(&mut draft.enabled, "Player enabled");
                ui.label("Player speed");
                ui.add(
                    egui::DragValue::new(&mut draft.time_scale)
                        .speed(0.01)
                        .range(-100.0..=100.0)
                        .clamp_existing_to_range(false),
                );
            });
            if let Some(action) = state
                .action
                .as_ref()
                .and_then(|name| draft.actions.get_mut(name))
            {
                let duration = document
                    .animation
                    .clips
                    .get(&action.clip)
                    .map_or(0.0, |clip| clip.duration);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut action.enabled, "Action enabled");
                    ui.checkbox(&mut action.paused, "Start paused");
                });
                egui::Grid::new("startup_parameters")
                    .num_columns(2)
                    .show(ui, |ui| {
                        ui.label("Start time");
                        ui.add(
                            egui::DragValue::new(&mut action.start_time)
                                .speed(0.01)
                                .range(0.0..=duration)
                                .clamp_existing_to_range(false)
                                .suffix(" s"),
                        );
                        ui.end_row();
                        ui.label("Action speed");
                        ui.add(
                            egui::DragValue::new(&mut action.time_scale)
                                .speed(0.01)
                                .range(-100.0..=100.0)
                                .clamp_existing_to_range(false),
                        );
                        ui.end_row();
                        ui.label("Blend weight");
                        ui.add(
                            egui::DragValue::new(&mut action.weight)
                                .speed(0.01)
                                .range(0.0..=f32::MAX)
                                .clamp_existing_to_range(false),
                        );
                        ui.end_row();
                        ui.label("Loop mode");
                        egui::ComboBox::from_id_salt("startup_loop")
                            .selected_text(format!("{:?}", action.loop_mode))
                            .show_ui(ui, |ui| {
                                for value in [
                                    AnimationLoopMode::Once,
                                    AnimationLoopMode::Loop,
                                    AnimationLoopMode::PingPong,
                                ] {
                                    ui.selectable_value(
                                        &mut action.loop_mode,
                                        value,
                                        format!("{value:?}"),
                                    );
                                }
                            });
                        ui.end_row();
                    });
            }
            let changed = *draft != *player;
            ui.horizontal(|ui| {
                apply = ui
                    .add_enabled(changed, egui::Button::new("Apply startup settings"))
                    .clicked();
                reset = ui
                    .add_enabled(changed, egui::Button::new("Reset draft"))
                    .clicked();
                if changed {
                    ui.weak("Pending Apply");
                }
            });
        });
    });
    if apply {
        let mut candidate = document.clone();
        candidate.animation.players.insert(
            player_id.into(),
            state.draft.as_ref().expect("draft").value.clone(),
        );
        emit_document(state, commands, "Change animation startup", candidate);
    }
    if reset {
        state.draft = None;
    }
    ui.add_enabled_ui(editable && !state.has_pending_changes(), |ui| {
        if let Some(name) = state.action.clone()
            && ui.button("Remove selected action").clicked()
        {
            let mut candidate = document.clone();
            candidate
                .animation
                .players
                .get_mut(player_id)
                .expect("player")
                .actions
                .remove(&name);
            emit_document(state, commands, "Remove animation action", candidate);
        }
        ui.collapsing("Add action from existing clip", |ui| {
            add_action_panel(ui, state, document, player_id, commands);
        });
    });
}

fn add_action_panel(
    ui: &mut Ui,
    state: &mut AnimationUiState,
    document: &SceneDocument,
    player: &str,
    commands: &mut Vec<AnimationCommand>,
) {
    let old_clip = state.new_clip.clone();
    let full = document.animation.clips.get(&state.new_clip).map_or_else(
        || "Select clip".into(),
        |clip| display_name::node_name(Some(&clip.name), &state.new_clip),
    );
    display_name::combo_box(ui, "new_action_clip", &full, |ui| {
        for (id, clip) in &document.animation.clips {
            display_name::selectable_value(
                ui,
                &mut state.new_clip,
                id.clone(),
                id,
                &display_name::node_name(Some(&clip.name), id),
            );
        }
    });
    let Some(clip) = document.animation.clips.get(&state.new_clip) else {
        return;
    };
    if old_clip != state.new_clip || state.new_targets.len() != clip.tracks.len() {
        state.new_action.clone_from(&clip.name);
        state.new_targets = document
            .animation
            .players
            .get(player)
            .and_then(|value| {
                value
                    .actions
                    .values()
                    .find(|action| action.clip == state.new_clip)
            })
            .map_or_else(
                || vec![String::new(); clip.tracks.len()],
                |action| action.targets.clone(),
            );
    }
    ui.horizontal(|ui| {
        ui.label("Action name");
        ui.text_edit_singleline(&mut state.new_action);
    });
    for (index, track) in clip.tracks.iter().enumerate() {
        ui.horizontal(|ui| {
            ui.label(format!("Track {index}: {:?}", track.property));
            let full = if state.new_targets[index].is_empty() {
                "Choose target".into()
            } else {
                node_label(document, &state.new_targets[index])
            };
            display_name::combo_box(ui, ("new_action_target", index), &full, |ui| {
                for node in &document.nodes {
                    if track.property != AnimationProperty::Weights
                        || document.animation.morph_weights.contains_key(&node.id)
                    {
                        display_name::selectable_value(
                            ui,
                            &mut state.new_targets[index],
                            node.id.clone(),
                            &node.id,
                            &node_label(document, &node.id),
                        );
                    }
                }
            });
        });
    }
    let ready =
        !state.new_action.trim().is_empty() && state.new_targets.iter().all(|id| !id.is_empty());
    if ui
        .add_enabled(ready, egui::Button::new("Add action"))
        .clicked()
    {
        match add_action(
            document,
            player,
            state.new_action.trim(),
            &state.new_clip,
            &state.new_targets,
        ) {
            Ok(candidate) => {
                state.action = Some(state.new_action.trim().into());
                emit_document(state, commands, "Add animation action", candidate);
            }
            Err(error) => state.message = Some(error.to_string()),
        }
    }
}

fn morph_and_skin(
    ui: &mut Ui,
    state: &mut AnimationUiState,
    document: &SceneDocument,
    selected: Option<&str>,
    editable: bool,
    commands: &mut Vec<AnimationCommand>,
) {
    let Some(selected) = selected else {
        return;
    };
    if let Some(weights) = document.animation.morph_weights.get(selected) {
        ui.collapsing(format!("Morph defaults ({})", weights.len()), |ui| {
            ui.weak("Authoring values. Animation samples do not overwrite these defaults.");
            ui.add_enabled_ui(editable, |ui| {
                for (index, weight) in weights.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!("Target {index}"));
                        let mut value = *weight;
                        if ui
                            .add(
                                egui::DragValue::new(&mut value)
                                    .speed(0.01)
                                    .range(-f32::MAX..=f32::MAX)
                                    .clamp_existing_to_range(false),
                            )
                            .changed()
                        {
                            match set_morph_weight(document, selected, index, value) {
                                Ok(candidate) => {
                                    state.message = None;
                                    commands.push(AnimationCommand::EditMorph {
                                        label: "Change Morph default".into(),
                                        document: Box::new(candidate),
                                    });
                                }
                                Err(error) => state.message = Some(error.to_string()),
                            }
                        }
                    });
                }
            });
        });
    }
    if let Some(skin) = document.animation.skins.get(selected) {
        ui.collapsing("Skin binding", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Skeleton:");
                let full = display_name::node_name(
                    document
                        .animation
                        .skeletons
                        .get(&skin.skeleton)
                        .map(|skeleton| skeleton.name.as_str()),
                    &skin.skeleton,
                );
                display_name::label(ui, &full);
                ui.weak(format!("{:?}", skin.bind_mode));
            });
            if let Some(skeleton) = document.animation.skeletons.get(&skin.skeleton) {
                ui.label(format!(
                    "{} joints / root index {}",
                    skeleton.bones.len(),
                    skeleton.root_bone_index
                ));
                for (index, id) in skeleton.bones.iter().enumerate() {
                    if display_name::small_button(
                        ui,
                        ("skin_joint", &skin.skeleton, index, id),
                        &format!("{index}: {}", node_label(document, id)),
                    )
                    .clicked()
                    {
                        commands.push(AnimationCommand::Select(id.clone()));
                    }
                }
            }
        });
    }
    for (id, skeleton) in &document.animation.skeletons {
        if let Some(index) = skeleton.bones.iter().position(|node| node == selected) {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Joint {index} of"));
                display_name::label(ui, &display_name::node_name(Some(&skeleton.name), id));
            });
        }
    }
}

fn node_label(document: &SceneDocument, id: &str) -> String {
    display_name::node_name(
        document
            .nodes
            .iter()
            .find(|node| node.id == id)
            .and_then(|node| node.name.as_deref()),
        id,
    )
}

fn emit_document(
    state: &mut AnimationUiState,
    commands: &mut Vec<AnimationCommand>,
    label: &str,
    document: SceneDocument,
) {
    match document.validate() {
        Ok(()) => {
            state.message = None;
            commands.push(AnimationCommand::ReplaceDocument {
                label: label.into(),
                document: Box::new(document),
            });
        }
        Err(error) => state.message = Some(error.to_string()),
    }
}

fn add_action(
    document: &SceneDocument,
    player: &str,
    name: &str,
    clip: &str,
    targets: &[NodeId],
) -> myth_scene_io::Result<SceneDocument> {
    let mut result = document.clone();
    let tracks = &result
        .animation
        .clips
        .get(clip)
        .ok_or_else(|| SceneIoError::Invalid("Animation clip does not exist".into()))?
        .tracks;
    if tracks.len() != targets.len() {
        return Err(SceneIoError::Invalid(
            "Each track needs an explicit target node".into(),
        ));
    }
    for (track, id) in tracks.iter().zip(targets) {
        let node = result
            .nodes
            .iter()
            .find(|node| node.id == *id)
            .ok_or_else(|| SceneIoError::Invalid("Animation target does not exist".into()))?;
        if track.property != AnimationProperty::Weights {
            result
                .animation
                .rest_transforms
                .entry(id.clone())
                .or_insert_with(|| node.transform.clone());
        }
    }
    let player = result
        .animation
        .players
        .get_mut(player)
        .ok_or_else(|| SceneIoError::Invalid("Animation player does not exist".into()))?;
    if player.actions.contains_key(name) {
        return Err(SceneIoError::Invalid(
            "Choose a unique action name in this player".into(),
        ));
    }
    player.actions.insert(
        name.into(),
        AnimationActionDocument::new(clip, targets.to_vec()),
    );
    result.validate()?;
    Ok(result)
}

/// Build a portable starter clip using stable node references. Existing
/// animation controlling the same rotation is rejected to avoid surprise blends.
pub fn create_rotation_clip(
    document: &SceneDocument,
    node_id: &str,
) -> myth_scene_io::Result<SceneDocument> {
    let node = document
        .nodes
        .iter()
        .find(|node| node.id == node_id)
        .ok_or_else(|| SceneIoError::Invalid("Select a scene node first".into()))?;
    for player in document.animation.players.values() {
        for action in player.actions.values() {
            if let Some(clip) = document.animation.clips.get(&action.clip)
                && action
                    .targets
                    .iter()
                    .zip(&clip.tracks)
                    .any(|(target, track)| {
                        target == node_id && track.property == AnimationProperty::Rotation
                    })
            {
                return Err(SceneIoError::Invalid(
                    "This node already has a rotation track; use its existing action".into(),
                ));
            }
        }
    }
    let mut result = document.clone();
    let id = format!("editor-rotation-{}", uuid::Uuid::new_v4());
    let original = glam::Quat::from_array(node.transform.rotation);
    let rotations = (0..=4)
        .map(|step| {
            (original * glam::Quat::from_rotation_y(step as f32 * std::f32::consts::FRAC_PI_2))
                .normalize()
                .to_array()
        })
        .collect();
    result.animation.clips.insert(
        id.clone(),
        AnimationClipDocument {
            name: "Rotation".into(),
            duration: 4.0,
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Rotation,
                source_path: vec![node_id.into()],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 1.0, 2.0, 3.0, 4.0],
                values: AnimationValues::Quaternion(rotations),
            }],
            events: Vec::new(),
        },
    );
    result.animation.players.entry(node_id.into()).or_default();
    let player = &result.animation.players[node_id];
    let mut name = "Rotation".to_owned();
    let mut index = 2;
    while player.actions.contains_key(&name) {
        name = format!("Rotation {index}");
        index += 1;
    }
    add_action(&result, node_id, &name, &id, &[node_id.into()])
}

fn set_morph_weight(
    document: &SceneDocument,
    node: &str,
    index: usize,
    value: f32,
) -> myth_scene_io::Result<SceneDocument> {
    if !value.is_finite() {
        return Err(SceneIoError::Invalid("Morph weights must be finite".into()));
    }
    let mut result = document.clone();
    let weight = result
        .animation
        .morph_weights
        .get_mut(node)
        .and_then(|weights| weights.get_mut(index))
        .ok_or_else(|| SceneIoError::Invalid("Morph target no longer exists".into()))?;
    *weight = value;
    result.validate()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene_io::NodeDocument;

    fn document() -> SceneDocument {
        let mut document = SceneDocument::new();
        document.nodes.push(NodeDocument::new("target"));
        document.roots.push("target".into());
        document
    }

    #[test]
    fn rotation_clip_is_portable_and_leaves_authoring_transform_untouched() {
        let original = document();
        let animated = create_rotation_clip(&original, "target").unwrap();
        assert_eq!(animated.nodes, original.nodes);
        assert_eq!(
            animated.animation.players["target"].actions["Rotation"].targets,
            vec!["target"]
        );
        assert_eq!(
            animated.animation.rest_transforms["target"],
            original.nodes[0].transform
        );
        assert!(create_rotation_clip(&animated, "target").is_err());
        assert_eq!(
            SceneDocument::from_json(&animated.to_json().unwrap()).unwrap(),
            animated
        );
    }

    #[test]
    fn new_actions_share_clip_and_reject_ambiguous_controller_bindings() {
        let mut source = create_rotation_clip(&document(), "target").unwrap();
        let clip = source.animation.players["target"].actions["Rotation"]
            .clip
            .clone();
        let duplicate =
            add_action(&source, "target", "Secondary", &clip, &["target".into()]).unwrap();
        assert_eq!(duplicate.animation.clips.len(), 1);
        assert_eq!(duplicate.animation.players["target"].actions.len(), 2);
        assert!(add_action(&source, "target", "Rotation", &clip, &["target".into()]).is_err());
        source.nodes.push(NodeDocument::new("other"));
        source.roots.push("other".into());
        source
            .animation
            .players
            .insert("other".into(), AnimationPlayerDocument::default());
        assert!(
            add_action(
                &source,
                "other",
                "Duplicate controller",
                &clip,
                &["target".into()]
            )
            .is_err()
        );
    }

    #[test]
    fn morph_edit_preserves_independent_coefficients_and_target_count() {
        let mut source = document();
        source
            .animation
            .morph_weights
            .insert("target".into(), vec![0.2, 0.7, -0.1]);
        let changed = set_morph_weight(&source, "target", 1, 1.5).unwrap();
        assert_eq!(
            changed.animation.morph_weights["target"],
            vec![0.2, 1.5, -0.1]
        );
        assert_eq!(
            source.animation.morph_weights["target"],
            vec![0.2, 0.7, -0.1]
        );
        assert!(set_morph_weight(&source, "target", 3, 0.0).is_err());
        assert!(set_morph_weight(&source, "target", 0, f32::NAN).is_err());
    }

    #[test]
    fn reconcile_preserves_unrelated_edits_and_clears_applied_or_removed_drafts() {
        let mut source = create_rotation_clip(&document(), "target").unwrap();
        let player = source.animation.players["target"].clone();
        let mut draft = player.clone();
        draft.enabled = !draft.enabled;
        let mut state = AnimationUiState {
            draft: Some(PlayerDraft {
                node: "target".into(),
                source: player.clone(),
                value: draft.clone(),
            }),
            ..AnimationUiState::default()
        };
        source.nodes[0].name = Some("Renamed outside animation panel".into());
        state.reconcile(&source);
        assert!(state.has_pending_changes());
        source.animation.players.insert("target".into(), draft);
        state.reconcile(&source);
        assert!(!state.has_pending_changes());
        state.draft = Some(PlayerDraft {
            node: "target".into(),
            source: player.clone(),
            value: player,
        });
        source.animation.players.remove("target");
        state.reconcile(&source);
        assert!(state.draft.is_none());
    }

    #[test]
    fn selection_sync_keeps_unapplied_startup_settings_on_their_action() {
        let source = create_rotation_clip(&document(), "target").unwrap();
        let document =
            crate::animation::authoring::duplicate_action(&source, "target", "Rotation").unwrap();
        let other_action = document.animation.players["target"]
            .actions
            .keys()
            .find(|name| name.as_str() != "Rotation")
            .unwrap()
            .clone();
        let selection = AnimationSelection {
            player: "target".into(),
            action: "Rotation".into(),
            track: Some(0),
            key: Some(0),
        };
        let source = document.animation.players["target"].clone();
        let mut value = source.clone();
        value.time_scale = 2.0;
        let mut playback = AnimationUiState {
            player: Some("target".into()),
            action: Some("Rotation".into()),
            track: Some(0),
            key: Some(0),
            draft: Some(PlayerDraft {
                node: "target".into(),
                source,
                value: value.clone(),
            }),
            ..Default::default()
        };
        let mut workbench = crate::animation::workbench::WorkbenchState::default();
        let mut inspector = crate::animation::keyframes::editor::KeyframeUiState::default();
        assert!(crate::animation::selection::synchronize(
            &selection,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        let other = AnimationSelection {
            action: other_action,
            ..selection.clone()
        };
        inspector.adopt_selection(&other, &document);
        assert!(!crate::animation::selection::synchronize(
            &other,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        assert_eq!(inspector.selection(), Some(selection.clone()));
        assert_eq!(workbench.selection(), Some(selection));
        assert!(playback.has_pending_changes());
        assert_eq!(playback.draft.as_ref().unwrap().value, value);
    }

    #[test]
    fn empty_player_draft_still_blocks_navigation_to_another_player() {
        let mut document = create_rotation_clip(&document(), "target").unwrap();
        document.nodes.push(NodeDocument::new("empty"));
        document.roots.push("empty".into());
        let source = AnimationPlayerDocument::default();
        document
            .animation
            .players
            .insert("empty".into(), source.clone());
        let mut value = source.clone();
        value.enabled = !value.enabled;
        let mut playback = AnimationUiState {
            player: Some("empty".into()),
            draft: Some(PlayerDraft {
                node: "empty".into(),
                source,
                value: value.clone(),
            }),
            ..Default::default()
        };
        let mut workbench = crate::animation::workbench::WorkbenchState::default();
        let mut inspector = crate::animation::keyframes::editor::KeyframeUiState::default();
        let requested = AnimationSelection {
            player: "target".into(),
            action: "Rotation".into(),
            track: Some(0),
            key: Some(0),
        };
        assert!(!crate::animation::selection::synchronize(
            &requested,
            &mut workbench,
            &mut playback,
            &mut inspector,
            &document
        ));
        assert_eq!(playback.player.as_deref(), Some("empty"));
        assert_eq!(playback.draft.as_ref().unwrap().value, value);
        assert!(playback.has_pending_changes());
    }

    #[test]
    fn idle_startup_widgets_preserve_valid_values_outside_drag_ranges() {
        let mut document = create_rotation_clip(&document(), "target").unwrap();
        let player = document.animation.players.get_mut("target").unwrap();
        player.time_scale = 150.123;
        let action = player.actions.get_mut("Rotation").unwrap();
        action.time_scale = -1234.5;
        action.start_time = 1.234_567;
        action.weight = 12.7;
        document.validate().unwrap();

        for editable in [true, false] {
            let context = egui::Context::default();
            // Force the startup collapsing section open: testing the closed
            // header would never execute the numeric widgets being checked.
            context.memory_mut(|memory| memory.set_everything_is_visible(true));
            let mut state = AnimationUiState::default();
            for _ in 0..3 {
                let _ = context.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(1600.0, 1200.0),
                        )),
                        ..Default::default()
                    },
                    |root| {
                        egui::CentralPanel::default().show_inside(root, |ui| {
                            let commands =
                                draw(ui, &mut state, &document, Some("target"), None, editable);
                            assert!(commands.is_empty());
                        });
                    },
                );
                assert!(!state.has_pending_changes());
                assert_eq!(
                    state.draft.as_ref().unwrap().value,
                    document.animation.players["target"]
                );
            }
        }
    }

    fn selected_play_frame(
        context: &egui::Context,
        state: &mut AnimationUiState,
        document: &SceneDocument,
        preview: Option<&PreviewStatus>,
        editable: bool,
        events: Vec<egui::Event>,
    ) -> Vec<AnimationCommand> {
        let before = state.clone();
        let mut first = None;
        let _ = context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1200.0, 900.0),
                )),
                events,
                ..Default::default()
            },
            |root| {
                let mut next = before.clone();
                let commands = egui::CentralPanel::default()
                    .show_inside(root, |ui| {
                        draw(ui, &mut next, document, Some("target"), preview, editable)
                    })
                    .inner;
                if first.is_none() {
                    first = Some((next, commands));
                }
            },
        );
        let (next, commands) = first.unwrap();
        *state = next;
        commands
    }

    fn click_selected_play(
        context: &egui::Context,
        state: &mut AnimationUiState,
        document: &SceneDocument,
        preview: Option<&PreviewStatus>,
        editable: bool,
    ) -> Vec<AnimationCommand> {
        assert!(
            selected_play_frame(context, state, document, preview, editable, Vec::new()).is_empty()
        );
        let position = state
            .selected_play_rect
            .expect("drawn Play selected button")
            .center();
        let pointer = |pressed| egui::Event::PointerButton {
            pos: position,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let mut commands = selected_play_frame(
            context,
            state,
            document,
            preview,
            editable,
            vec![egui::Event::PointerMoved(position), pointer(true)],
        );
        commands.extend(selected_play_frame(
            context,
            state,
            document,
            preview,
            editable,
            vec![pointer(false)],
        ));
        commands
    }

    fn imported_disabled_action() -> (SceneDocument, PreviewStatus) {
        use crate::animation::preview::ActionPreviewStatus;

        let mut document = create_rotation_clip(&document(), "target").unwrap();
        document
            .animation
            .players
            .get_mut("target")
            .unwrap()
            .actions
            .get_mut("Rotation")
            .unwrap()
            .enabled = false;
        let preview = PreviewStatus {
            paused: false,
            actions: [(
                "target".into(),
                [(
                    "Rotation".into(),
                    ActionPreviewStatus {
                        time: 0.0,
                        duration: 4.0,
                        enabled: false,
                        paused: false,
                        weight: 1.0,
                        time_scale: 1.0,
                    },
                )]
                .into_iter()
                .collect(),
            )]
            .into_iter()
            .collect(),
        };
        (document, preview)
    }

    #[test]
    fn play_selected_button_auditions_disabled_actions_from_edit_or_scene_preview() {
        let (document, status) = imported_disabled_action();
        for preview in [None, Some(&status)] {
            let context = egui::Context::default();
            let mut state = AnimationUiState::default();
            let commands =
                click_selected_play(&context, &mut state, &document, preview, preview.is_none());
            assert!(matches!(commands.as_slice(),
                [AnimationCommand::Preview(PreviewCommand::PlayAction { player, action })]
                    if player == "target" && action == "Rotation"
            ));
            assert!(!state.has_pending_changes());
            assert!(!document.animation.players["target"].actions["Rotation"].enabled);
        }
    }

    #[test]
    fn play_selected_does_not_start_with_unapplied_startup_changes() {
        let (document, status) = imported_disabled_action();
        for preview in [None, Some(&status)] {
            let source = document.animation.players["target"].clone();
            let mut value = source.clone();
            value.time_scale = 2.0;
            let mut state = AnimationUiState {
                player: Some("target".into()),
                action: Some("Rotation".into()),
                draft: Some(PlayerDraft {
                    node: "target".into(),
                    source,
                    value,
                }),
                ..Default::default()
            };
            let context = egui::Context::default();
            assert!(
                click_selected_play(&context, &mut state, &document, preview, preview.is_none(),)
                    .is_empty()
            );
            assert!(state.has_pending_changes());
        }
    }
}
