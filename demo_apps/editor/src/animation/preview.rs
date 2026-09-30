//! Playback controls operate on the isolated Play instance, never the authored
//! document. Seeking evaluates animation only; it does not run scene logic.

use std::collections::BTreeMap;

use myth::resources::Input;
use myth_scene_io::{LoadedScene, NodeId};

#[derive(Clone, Debug)]
pub enum PreviewCommand {
    /// Audition a registered action, including imported actions disabled at
    /// startup. This changes only the isolated runtime, not its IO bindings.
    PlayAction {
        player: NodeId,
        action: String,
    },
    Pause,
    Resume,
    Step,
    Seek {
        player: NodeId,
        action: String,
        time: f32,
    },
}

#[derive(Clone, Debug)]
pub struct ActionPreviewStatus {
    pub time: f32,
    pub duration: f32,
    pub enabled: bool,
    pub paused: bool,
    pub weight: f32,
    pub time_scale: f32,
}

#[derive(Clone, Debug)]
pub struct PreviewStatus {
    pub paused: bool,
    pub actions: BTreeMap<NodeId, BTreeMap<String, ActionPreviewStatus>>,
}

#[derive(Default)]
pub struct PreviewController {
    paused: bool,
    sequence_only: bool,
}

impl PreviewController {
    /// Start a newly instantiated Play scene using its authored startup policy.
    pub fn reset(&mut self) {
        self.paused = false;
        self.sequence_only = false;
    }

    /// Timeline audition uses the ordinary isolated preview, but runs no logic.
    #[must_use]
    pub fn for_sequence(playing: bool) -> Self {
        Self {
            paused: !playing,
            sequence_only: true,
        }
    }

    #[must_use]
    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn advance(&mut self, loaded: &mut LoadedScene, input: &Input, dt: f32) {
        if !self.paused && dt.is_finite() && dt > 0.0 {
            if self.sequence_only {
                if let Err(error) = loaded.scene.advance_sequence(dt) {
                    log::warn!("Sequence audition stopped: {error}");
                    self.paused = true;
                }
            } else {
                loaded.scene.update(input, dt);
            }
        }
    }

    pub fn apply(
        &mut self,
        command: PreviewCommand,
        loaded: &mut LoadedScene,
        input: &Input,
    ) -> Result<(), String> {
        match command {
            PreviewCommand::PlayAction { player, action } => {
                if preview_action(loaded, &player, &action)?.clip().duration <= 0.0 {
                    return Err("This clip has no duration to play".into());
                }
                loaded.scene.set_active_sequence(None)?;
                play_action(loaded, &player, &action)?;
                self.sequence_only = false;
                self.paused = false;
            }
            PreviewCommand::Pause => self.paused = true,
            PreviewCommand::Resume => self.paused = false,
            PreviewCommand::Step => {
                self.paused = true;
                if self.sequence_only {
                    loaded.scene.advance_sequence(1.0 / 60.0)?;
                } else {
                    loaded.scene.update(input, 1.0 / 60.0);
                }
            }
            PreviewCommand::Seek {
                player,
                action,
                time,
            } => {
                if !time.is_finite() {
                    return Err("Preview time must be finite".into());
                }
                preview_action(loaded, &player, &action)?;
                loaded.scene.set_active_sequence(None)?;
                seek(loaded, &player, &action, time)?;
                self.sequence_only = false;
                self.paused = true;
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn status(&self, loaded: &LoadedScene) -> PreviewStatus {
        let actions = loaded
            .bindings
            .nodes
            .iter()
            .filter_map(|(id, handle)| {
                let mixer = loaded.scene.animation_mixers.get(*handle)?;
                let actions = mixer
                    .actions()
                    .map(|(_, action)| {
                        (
                            action.clip().name.clone(),
                            ActionPreviewStatus {
                                time: action.time,
                                duration: action.clip().duration,
                                enabled: mixer.enabled && action.enabled,
                                paused: action.paused,
                                weight: action.weight,
                                time_scale: mixer.time_scale * action.time_scale,
                            },
                        )
                    })
                    .collect();
                Some((id.clone(), actions))
            })
            .collect();
        PreviewStatus {
            paused: self.paused,
            actions,
        }
    }
}

/// Validate a clip audition before relinquishing an active sequence. A rejected
/// command must preserve its cursor, pose and sequence-only playback mode.
fn preview_action<'a>(
    loaded: &'a LoadedScene,
    player: &str,
    name: &str,
) -> Result<&'a myth::animation::AnimationAction, String> {
    let handle = *loaded
        .bindings
        .nodes
        .get(player)
        .ok_or("The preview player no longer exists")?;
    loaded
        .scene
        .animation_mixers
        .get(handle)
        .ok_or("The selected node has no animation player")?
        .get_action(name)
        .ok_or_else(|| "The preview action no longer exists".into())
}

fn play_action(loaded: &mut LoadedScene, player: &str, name: &str) -> Result<(), String> {
    let handle = *loaded
        .bindings
        .nodes
        .get(player)
        .ok_or("The preview player no longer exists")?;
    let mixer = loaded
        .scene
        .animation_mixers
        .get_mut(handle)
        .ok_or("The selected node has no animation player")?;
    let action = mixer
        .get_action(name)
        .ok_or("The preview action no longer exists")?;
    let duration = action.clip().duration;
    if duration <= 0.0 {
        return Err("This clip has no duration to play".into());
    }
    let speed = if action.time_scale == 0.0 {
        1.0
    } else {
        action.time_scale
    };
    let player_speed = if mixer.time_scale == 0.0 {
        1.0
    } else {
        mixer.time_scale
    };
    let mut time = action.time;
    if action.loop_mode == myth::animation::LoopMode::Once {
        // A completed one-shot must be playable again. Otherwise continue from
        // the current cursor, including a position chosen with the scrubber.
        if speed.signum() == player_speed.signum() && time >= duration {
            time = 0.0;
        } else if speed.signum() != player_speed.signum() && time <= 0.0 {
            time = duration;
        }
    }
    // Validate before touching any active action. Solo only this player;
    // animation players on other objects retain their simulation state.
    let others: Vec<_> = mixer
        .actions()
        .filter(|(_, action)| action.clip().name != name)
        .map(|(_, action)| action.clip().name.clone())
        .collect();
    for other in others {
        mixer.action(&other).expect("existing action").stop();
    }
    mixer.enabled = true;
    mixer.time_scale = player_speed;
    // mixer.play registers disabled imports in the active set and resumes
    // without resetting their cursor or ping-pong direction.
    mixer.play(name);
    mixer
        .action(name)
        .expect("validated action")
        .set_time(time)
        .set_time_scale(speed)
        .set_weight(1.0);
    Ok(())
}

fn seek(loaded: &mut LoadedScene, player: &str, name: &str, time: f32) -> Result<(), String> {
    if !time.is_finite() {
        return Err("Preview time must be finite".into());
    }
    let handle = *loaded
        .bindings
        .nodes
        .get(player)
        .ok_or("The preview player no longer exists")?;
    let mixer = loaded
        .scene
        .animation_mixers
        .get(handle)
        .ok_or("The selected node has no animation player")?;
    let action = mixer
        .get_action(name)
        .ok_or("The preview action no longer exists")?;
    let time = time.clamp(0.0, action.clip().duration);
    let weight = action.weight;
    let paused = action.paused;
    let enabled = action.enabled;
    let mixer_enabled = mixer.enabled;
    let loop_mode = action.loop_mode;

    // Extract the mixer to sample against its own scene without aliasing. Freeze
    // the selected cursor during evaluation, including the exact end of a Loop
    // clip, which otherwise wraps to zero even for a zero-delta update.
    let mut mixer = loaded
        .scene
        .animation_mixers
        .remove(handle)
        .expect("validated animation mixer");
    mixer.enabled = true;
    mixer
        .action(name)
        .expect("validated animation action")
        .play()
        .set_weight(weight)
        .set_loop_mode(loop_mode)
        .set_time(time)
        .pause();
    mixer.update(0.0, &mut loaded.scene);
    let _ = mixer.drain_events();
    if !enabled {
        // Seeking is an inspection operation. Disabled authored/runtime actions
        // may be sampled, but resuming Play must retain their disabled state.
        mixer
            .action(name)
            .expect("existing action")
            .stop()
            .set_weight(weight);
    }
    if !paused {
        mixer.action(name).expect("existing action").resume();
    }
    mixer.enabled = mixer_enabled;
    loaded.scene.animation_mixers.insert(handle, mixer);
    loaded.scene.prepare_render();
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use myth_scene_io::{
        AnimationActionDocument, AnimationClipDocument, AnimationEventDocument,
        AnimationInterpolation, AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument,
        AnimationValues, NodeDocument, SceneDocument, TransformDocument,
    };

    use super::*;

    fn document() -> SceneDocument {
        let mut document = SceneDocument::new();
        document.nodes.push(NodeDocument::new("target"));
        document.roots.push("target".into());
        document
            .animation
            .rest_transforms
            .insert("target".into(), TransformDocument::default());
        document.animation.clips.insert(
            "move".into(),
            AnimationClipDocument {
                name: "Move".into(),
                duration: 2.0,
                tracks: vec![AnimationTrackDocument {
                    property: AnimationProperty::Translation,
                    source_path: vec!["target".into()],
                    interpolation: AnimationInterpolation::Linear,
                    times: vec![0.0, 2.0],
                    values: AnimationValues::Vector3(vec![[0.0; 3], [4.0, 0.0, 0.0]]),
                }],
                events: vec![AnimationEventDocument {
                    time: 1.0,
                    name: "middle".into(),
                }],
            },
        );
        let mut player = AnimationPlayerDocument::default();
        player.actions.insert(
            "Move".into(),
            AnimationActionDocument::new("move", vec!["target".into()]),
        );
        document.animation.players.insert("target".into(), player);
        document
    }

    fn loaded(document: &SceneDocument) -> LoadedScene {
        pollster::block_on(document.instantiate(std::path::Path::new("."))).unwrap()
    }

    #[test]
    fn seek_samples_pose_without_logic_events_or_authoring_changes() {
        let source = document();
        let mut scene = loaded(&source);
        let original_bindings = scene.bindings.animation.clone();
        let calls = Arc::new(AtomicUsize::new(0));
        let callback = calls.clone();
        scene.scene.on_update(move |_, _, _| {
            callback.fetch_add(1, Ordering::Relaxed);
        });
        let mut preview = PreviewController::default();
        preview
            .apply(
                PreviewCommand::Seek {
                    player: "target".into(),
                    action: "Move".into(),
                    time: 1.5,
                },
                &mut scene,
                &Input::default(),
            )
            .unwrap();
        let node = scene.bindings.nodes["target"];
        assert!((scene.scene.node(node).unwrap().transform.position.x - 3.0).abs() < 1.0e-5);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert!(scene.scene.animation_mixers[node].events().is_empty());
        assert_eq!(scene.bindings.animation, original_bindings);
        assert_eq!(source, document());
        assert!(preview.status(&scene).paused);
    }

    #[test]
    fn paused_preview_does_not_advance_and_step_is_exactly_one_simulation_tick() {
        let mut scene = loaded(&document());
        let calls = Arc::new(AtomicUsize::new(0));
        let callback = calls.clone();
        scene.scene.on_update(move |_, _, _| {
            callback.fetch_add(1, Ordering::Relaxed);
        });
        let input = Input::default();
        let mut preview = PreviewController::default();
        preview
            .apply(PreviewCommand::Pause, &mut scene, &input)
            .unwrap();
        preview.advance(&mut scene, &input, 0.5);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert!(preview.status(&scene).actions["target"]["Move"].time.abs() < f32::EPSILON);
        preview
            .apply(PreviewCommand::Step, &mut scene, &input)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(
            (preview.status(&scene).actions["target"]["Move"].time - 1.0 / 60.0).abs() < 1.0e-6
        );
        assert!(preview.status(&scene).paused);
        preview
            .apply(PreviewCommand::Resume, &mut scene, &input)
            .unwrap();
        preview.advance(&mut scene, &input, 0.5);
        assert!(
            (preview.status(&scene).actions["target"]["Move"].time - (0.5 + 1.0 / 60.0)).abs()
                < 1.0e-6
        );
    }

    #[test]
    fn seek_supports_backward_motion_and_exact_loop_endpoint() {
        let mut scene = loaded(&document());
        let mut preview = PreviewController::default();
        for time in [1.75, 0.25, 2.0] {
            preview
                .apply(
                    PreviewCommand::Seek {
                        player: "target".into(),
                        action: "Move".into(),
                        time,
                    },
                    &mut scene,
                    &Input::default(),
                )
                .unwrap();
            let node = scene.bindings.nodes["target"];
            assert!(
                (scene.scene.node(node).unwrap().transform.position.x - time * 2.0).abs() < 1.0e-5
            );
        }
        assert!(
            (preview.status(&scene).actions["target"]["Move"].duration - 2.0).abs() < f32::EPSILON
        );
    }

    #[test]
    fn seek_restores_disabled_player_and_action_policy() {
        let mut source = document();
        let player = source.animation.players.get_mut("target").unwrap();
        player.enabled = false;
        let action = player.actions.get_mut("Move").unwrap();
        action.enabled = false;
        action.paused = true;
        action.weight = 0.4;
        let mut scene = loaded(&source);
        let mut preview = PreviewController::default();
        preview
            .apply(
                PreviewCommand::Seek {
                    player: "target".into(),
                    action: "Move".into(),
                    time: 1.0,
                },
                &mut scene,
                &Input::default(),
            )
            .unwrap();
        let mixer = &scene.scene.animation_mixers[scene.bindings.nodes["target"]];
        let action = mixer.get_action("Move").unwrap();
        assert!(!mixer.enabled);
        assert!(!action.enabled);
        assert!(action.paused);
        assert!((action.weight - 0.4).abs() < f32::EPSILON);
        assert!((action.time - 1.0).abs() < f32::EPSILON);
        assert_eq!(scene.bindings.animation, source.animation);
    }

    #[test]
    fn play_action_unfreezes_disabled_zero_speed_startup_and_continues_scrubbed_time() {
        let mut source = document();
        let player = source.animation.players.get_mut("target").unwrap();
        player.enabled = false;
        player.time_scale = 0.0;
        let action = player.actions.get_mut("Move").unwrap();
        action.enabled = false;
        action.paused = true;
        action.weight = 0.0;
        action.time_scale = 0.0;
        let mut scene = loaded(&source);
        let input = Input::default();
        let mut preview = PreviewController::default();
        preview
            .apply(
                PreviewCommand::Seek {
                    player: "target".into(),
                    action: "Move".into(),
                    time: 0.75,
                },
                &mut scene,
                &input,
            )
            .unwrap();
        preview
            .apply(
                PreviewCommand::PlayAction {
                    player: "target".into(),
                    action: "Move".into(),
                },
                &mut scene,
                &input,
            )
            .unwrap();
        preview.advance(&mut scene, &input, 0.25);
        let status = preview.status(&scene);
        let action = &status.actions["target"]["Move"];
        assert!(!status.paused);
        assert!(action.enabled && !action.paused);
        assert!((action.time_scale - 1.0).abs() < f32::EPSILON);
        assert!((action.weight - 1.0).abs() < f32::EPSILON);
        assert!((action.time - 1.0).abs() < 1.0e-6);
        let node = scene.bindings.nodes["target"];
        assert!((scene.scene.node(node).unwrap().transform.position.x - 2.0).abs() < 1.0e-6);
        assert_eq!(scene.bindings.animation, source.animation);
    }

    #[test]
    fn play_action_restarts_completed_once_in_either_direction_and_retains_nonzero_speed() {
        for (speed, initial, expected) in [(2.0, 2.0, 0.5), (-2.0, 0.0, 1.5)] {
            let mut source = document();
            let action = source
                .animation
                .players
                .get_mut("target")
                .unwrap()
                .actions
                .get_mut("Move")
                .unwrap();
            action.loop_mode = myth_scene_io::AnimationLoopMode::Once;
            action.time_scale = speed;
            action.start_time = initial;
            action.paused = true;
            let mut scene = loaded(&source);
            let mut preview = PreviewController::default();
            preview
                .apply(
                    PreviewCommand::PlayAction {
                        player: "target".into(),
                        action: "Move".into(),
                    },
                    &mut scene,
                    &Input::default(),
                )
                .unwrap();
            preview.advance(&mut scene, &Input::default(), 0.25);
            let status = preview.status(&scene);
            assert!((status.actions["target"]["Move"].time - expected).abs() < 1.0e-6);
            assert!((status.actions["target"]["Move"].time_scale - speed).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn solo_preview_leaves_other_players_playing_at_their_original_speed() {
        let mut source = document();
        source.nodes.push(NodeDocument::new("other"));
        source.roots.push("other".into());
        source
            .animation
            .rest_transforms
            .insert("other".into(), TransformDocument::default());
        let mut other = AnimationPlayerDocument {
            time_scale: 2.0,
            ..Default::default()
        };
        other.actions.insert(
            "Move".into(),
            AnimationActionDocument::new("move", vec!["other".into()]),
        );
        source.animation.players.insert("other".into(), other);
        let mut scene = loaded(&source);
        let mut preview = PreviewController::default();
        let input = Input::default();
        preview.advance(&mut scene, &input, 0.25);
        preview
            .apply(
                PreviewCommand::PlayAction {
                    player: "target".into(),
                    action: "Move".into(),
                },
                &mut scene,
                &input,
            )
            .unwrap();
        preview.advance(&mut scene, &input, 0.25);
        let status = preview.status(&scene);
        assert!((status.actions["target"]["Move"].time - 0.5).abs() < 1.0e-6);
        assert!((status.actions["other"]["Move"].time - 1.0).abs() < 1.0e-6);
        assert!((status.actions["other"]["Move"].time_scale - 2.0).abs() < f32::EPSILON);
        assert_eq!(scene.bindings.animation, source.animation);
    }

    #[test]
    fn invalid_play_action_does_not_unpause_or_stop_other_actions() {
        let mut scene = loaded(&document());
        let mut preview = PreviewController::default();
        let input = Input::default();
        preview.advance(&mut scene, &input, 0.25);
        preview
            .apply(PreviewCommand::Pause, &mut scene, &input)
            .unwrap();
        for (player, action) in [("missing", "Move"), ("target", "missing")] {
            assert!(
                preview
                    .apply(
                        PreviewCommand::PlayAction {
                            player: player.into(),
                            action: action.into(),
                        },
                        &mut scene,
                        &input
                    )
                    .is_err()
            );
            let status = preview.status(&scene);
            assert!(status.paused);
            assert!(status.actions["target"]["Move"].enabled);
            assert!((status.actions["target"]["Move"].time - 0.25).abs() < 1.0e-6);
        }
    }

    #[test]
    fn invalid_seek_preserves_playback_state() {
        let mut scene = loaded(&document());
        let mut preview = PreviewController::default();
        assert!(
            preview
                .apply(
                    PreviewCommand::Seek {
                        player: "missing".into(),
                        action: "Move".into(),
                        time: 0.5
                    },
                    &mut scene,
                    &Input::default()
                )
                .is_err()
        );
        assert!(!preview.status(&scene).paused);
        assert!(
            preview
                .apply(
                    PreviewCommand::Seek {
                        player: "target".into(),
                        action: "Move".into(),
                        time: f32::NAN
                    },
                    &mut scene,
                    &Input::default()
                )
                .is_err()
        );
        assert!(preview.status(&scene).actions["target"]["Move"].time.abs() < f32::EPSILON);
    }

    #[test]
    fn rejected_clip_commands_preserve_active_sequence_and_its_transport() {
        use myth_scene_io::{
            AnimationSequenceDocument, SequenceSectionDocument, SequenceTrackDocument,
        };
        let mut source = document();
        source.animation.clips.insert(
            "still".into(),
            AnimationClipDocument {
                name: "Still".into(),
                duration: 0.0,
                tracks: Vec::new(),
                events: Vec::new(),
            },
        );
        source
            .animation
            .players
            .get_mut("target")
            .unwrap()
            .actions
            .insert(
                "Still".into(),
                AnimationActionDocument::new("still", Vec::new()),
            );
        source.animation.sequences.insert(
            "main".into(),
            AnimationSequenceDocument {
                name: "Main".into(),
                duration: 4.0,
                looping: false,
                tracks: vec![SequenceTrackDocument {
                    id: "movement".into(),
                    name: "Movement".into(),
                    player: "target".into(),
                    sections: vec![SequenceSectionDocument {
                        id: "walk".into(),
                        action: "Move".into(),
                        start: 0.0,
                        end: 4.0,
                        source_start: 0.0,
                        source_end: None,
                        speed: 1.0,
                        looping: true,
                        fade_in: 0.0,
                        fade_out: 0.0,
                    }],
                }],
            },
        );
        source.animation.active_sequence = Some("main".into());
        let mut scene = loaded(&source);
        let mut preview = PreviewController::for_sequence(true);
        let input = Input::default();
        preview.advance(&mut scene, &input, 0.5);
        let node = scene.node("target").unwrap();
        let original_pose = scene.scene.node(node).unwrap().transform.position;
        let original_bindings = scene.bindings.animation.clone();
        let invalid = [
            PreviewCommand::PlayAction {
                player: "missing".into(),
                action: "Move".into(),
            },
            PreviewCommand::PlayAction {
                player: "target".into(),
                action: "missing".into(),
            },
            PreviewCommand::PlayAction {
                player: "target".into(),
                action: "Still".into(),
            },
            PreviewCommand::Seek {
                player: "missing".into(),
                action: "Move".into(),
                time: 1.0,
            },
            PreviewCommand::Seek {
                player: "target".into(),
                action: "missing".into(),
                time: 1.0,
            },
            PreviewCommand::Seek {
                player: "target".into(),
                action: "Move".into(),
                time: f32::NAN,
            },
        ];
        for paused in [false, true] {
            preview.set_paused(paused);
            for command in &invalid {
                assert!(preview.apply(command.clone(), &mut scene, &input).is_err());
                assert_eq!(scene.scene.active_sequence(), Some("main"));
                assert_eq!(
                    scene.scene.sequence_time().unwrap().to_bits(),
                    0.5_f32.to_bits()
                );
                assert!(scene.scene.sequence_playing());
                assert_eq!(preview.paused(), paused);
                assert!(preview.sequence_only);
                assert_eq!(
                    scene.scene.node(node).unwrap().transform.position,
                    original_pose
                );
                assert_eq!(scene.bindings.animation, original_bindings);
            }
        }
        preview.set_paused(false);
        preview.advance(&mut scene, &input, 0.25);
        assert_eq!(
            scene.scene.sequence_time().unwrap().to_bits(),
            0.75_f32.to_bits()
        );
        assert!((scene.scene.node(node).unwrap().transform.position.x - 1.5).abs() < 1e-6);
        preview
            .apply(
                PreviewCommand::PlayAction {
                    player: "target".into(),
                    action: "Move".into(),
                },
                &mut scene,
                &input,
            )
            .unwrap();
        assert!(scene.scene.active_sequence().is_none());
        assert!(!preview.sequence_only && !preview.paused());
    }

    fn draw_preview_frame(
        context: &egui::Context,
        state: &mut crate::animation::editor::AnimationUiState,
        document: &SceneDocument,
        preview: &mut PreviewController,
        loaded: &mut LoadedScene,
        events: Vec<egui::Event>,
    ) -> Vec<PreviewCommand> {
        use crate::animation::editor as animation_editor;
        use crate::animation::editor::AnimationCommand;

        let status = preview.status(loaded);
        let state_before = state.clone();
        let mut first_result = None;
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
                let mut next_state = state_before.clone();
                let commands = egui::CentralPanel::default()
                    .show_inside(root, |ui| {
                        animation_editor::draw(
                            ui,
                            &mut next_state,
                            document,
                            Some("target"),
                            Some(&status),
                            false,
                        )
                    })
                    .inner;
                if first_result.is_none() {
                    first_result = Some((next_state, commands));
                }
            },
        );
        let (next_state, commands) = first_result.unwrap();
        *state = next_state;
        commands
            .into_iter()
            .map(|command| {
                let AnimationCommand::Preview(command) = command else {
                    panic!("Preview UI emitted an authoring command: {command:?}");
                };
                preview
                    .apply(command.clone(), loaded, &Input::default())
                    .unwrap();
                command
            })
            .collect()
    }

    #[test]
    fn timeline_idle_frames_keep_playing_and_pointer_scrub_then_resume_still_work() {
        use crate::animation::editor::AnimationUiState;

        let document = document();
        let mut loaded = loaded(&document);
        let mut preview = PreviewController::default();
        preview.reset();
        let mut state = AnimationUiState::default();
        let context = egui::Context::default();
        let input = Input::default();
        let dt = 1.0 / 60.0;

        // Mirrors App::update: render the live status, apply returned commands,
        // then advance simulation. Fractional frame times are deliberately not
        // multiples of the displayed millisecond precision.
        for _ in 0..48 {
            assert!(
                draw_preview_frame(
                    &context,
                    &mut state,
                    &document,
                    &mut preview,
                    &mut loaded,
                    Vec::new(),
                )
                .is_empty()
            );
            assert!(!preview.status(&loaded).paused);
            preview.advance(&mut loaded, &input, dt);
        }
        assert!((preview.status(&loaded).actions["target"]["Move"].time - 0.8).abs() < 1.0e-5);

        // Exercise the actual slider's pointer event path, not a synthetic Seek
        // command. The test-only rectangles come from the real drawn widgets.
        let rect = state.preview_slider_rect.unwrap();
        let position = egui::pos2(rect.left() + 25.0, rect.center().y);
        let pointer = |position, pressed| egui::Event::PointerButton {
            pos: position,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let commands = draw_preview_frame(
            &context,
            &mut state,
            &document,
            &mut preview,
            &mut loaded,
            vec![egui::Event::PointerMoved(position), pointer(position, true)],
        );
        assert!(
            commands
                .iter()
                .any(|command| matches!(command, PreviewCommand::Seek { .. }))
        );
        draw_preview_frame(
            &context,
            &mut state,
            &document,
            &mut preview,
            &mut loaded,
            vec![pointer(position, false)],
        );
        assert!(preview.status(&loaded).paused);
        let scrubbed = preview.status(&loaded).actions["target"]["Move"].time;
        preview.advance(&mut loaded, &input, dt);
        assert!(
            (preview.status(&loaded).actions["target"]["Move"].time - scrubbed).abs()
                < f32::EPSILON
        );

        let resume = state.preview_toggle_rect.unwrap().center();
        draw_preview_frame(
            &context,
            &mut state,
            &document,
            &mut preview,
            &mut loaded,
            vec![egui::Event::PointerMoved(resume), pointer(resume, true)],
        );
        let commands = draw_preview_frame(
            &context,
            &mut state,
            &document,
            &mut preview,
            &mut loaded,
            vec![pointer(resume, false)],
        );
        assert!(
            commands
                .iter()
                .any(|command| matches!(command, PreviewCommand::Resume))
        );
        for _ in 0..12 {
            preview.advance(&mut loaded, &input, dt);
            assert!(
                draw_preview_frame(
                    &context,
                    &mut state,
                    &document,
                    &mut preview,
                    &mut loaded,
                    Vec::new(),
                )
                .is_empty()
            );
            assert!(!preview.status(&loaded).paused);
        }
        assert!(
            (preview.status(&loaded).actions["target"]["Move"].time - (scrubbed + 0.2)).abs()
                < 1.0e-5
        );
        assert_eq!(loaded.bindings.animation, document.animation);
        assert!(!state.has_pending_changes());
    }
}
