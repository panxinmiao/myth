//! Real egui pointer and keyboard input through the timeline's public UI.
#![cfg(not(target_arch = "wasm32"))]
// Exact comparisons verify snapped times and unchanged authored keys.
#![allow(clippy::float_cmp)]

use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, Vec2};
use myth_editor::{
    animation_authoring::{self as authoring, TrsChannels},
    keyframe_operations::KeyRef,
    keyframe_timeline::{
        self, KeyframeTimelineState, TimelineCommand, TimelineInput, TimelineSnap,
    },
    session::EditorSession,
};
use myth_scene_io::SceneDocument;

struct Harness {
    context: egui::Context,
    state: KeyframeTimelineState,
    document: SceneDocument,
    player: String,
    action: String,
    revision: u64,
    frame: u32,
    time: f32,
    editable: bool,
    seekable: bool,
    shapes: Vec<egui::epaint::ClippedShape>,
    text: String,
}

impl Harness {
    fn new() -> Self {
        let source = EditorSession::new(std::env::temp_dir()).unwrap();
        let player = source
            .document
            .nodes
            .iter()
            .find(|node| node.camera.is_some())
            .unwrap()
            .id
            .clone();
        let mut document =
            authoring::create_transform_clip(&source.document, &player, TrsChannels::TR).unwrap();
        let action = document.animation.players[&player]
            .actions
            .keys()
            .next()
            .unwrap()
            .clone();
        let pose = document
            .nodes
            .iter()
            .find(|node| node.id == player)
            .unwrap()
            .transform
            .clone();
        for time in [1.0, 2.0, 3.0] {
            document = authoring::record_transform(
                &document,
                &player,
                &action,
                &player,
                time,
                &pose,
                TrsChannels::TR,
            )
            .unwrap();
        }
        Self {
            context: egui::Context::default(),
            state: KeyframeTimelineState::default(),
            document,
            player,
            action,
            revision: 1,
            frame: 0,
            time: 0.0,
            editable: true,
            seekable: true,
            shapes: Vec::new(),
            text: String::new(),
        }
    }

    fn frame(&mut self, events: Vec<Event>, modifiers: Modifiers) -> Vec<TimelineCommand> {
        let before = self.state.clone();
        let mut first = None;
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 260.0))),
                time: Some(f64::from(self.frame) / 60.0),
                focused: true,
                modifiers,
                events,
                ..Default::default()
            },
            |ui| {
                let mut state = before.clone();
                let commands = keyframe_timeline::draw(
                    ui,
                    &mut state,
                    TimelineInput {
                        document: &self.document,
                        player: &self.player,
                        action: &self.action,
                        revision: self.revision,
                        time: self.time,
                        editable: self.editable,
                        seekable: self.seekable,
                    },
                );
                ui.text_edit_singleline(&mut self.text);
                if first.is_none() {
                    first = Some((state, commands));
                }
            },
        );
        let (state, commands) = first.unwrap();
        self.state = state;
        self.shapes = output.shapes;
        self.frame += 1;
        commands
    }

    fn settle(&mut self) {
        for _ in 0..3 {
            assert!(self.frame(Vec::new(), Modifiers::NONE).is_empty());
        }
    }

    fn point(&self, track: usize, key: usize) -> Pos2 {
        let action = &self.document.animation.players[&self.player].actions[&self.action];
        let time = self.document.animation.clips[&action.clip].tracks[track].times[key];
        self.state
            .key_position(KeyRef { track, key, time })
            .unwrap()
    }

    fn pointer(
        &mut self,
        point: Pos2,
        pressed: bool,
        modifiers: Modifiers,
    ) -> Vec<TimelineCommand> {
        self.frame(
            vec![
                Event::PointerMoved(point),
                Event::PointerButton {
                    pos: point,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers,
                },
            ],
            modifiers,
        )
    }

    fn click(&mut self, point: Pos2, modifiers: Modifiers) -> Vec<TimelineCommand> {
        let mut commands = self.pointer(point, true, modifiers);
        commands.extend(self.pointer(point, false, modifiers));
        commands
    }

    fn key(&mut self, key: Key, modifiers: Modifiers) -> Vec<TimelineCommand> {
        let mut commands = self.frame(
            vec![Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            }],
            modifiers,
        );
        commands.extend(self.frame(
            vec![Event::Key {
                key,
                physical_key: None,
                pressed: false,
                repeat: false,
                modifiers,
            }],
            modifiers,
        ));
        commands
    }

    fn button(&self, text: &str) -> Pos2 {
        fn find(shape: &egui::Shape, text: &str) -> Option<Pos2> {
            match shape {
                egui::Shape::Text(value) if value.galley.job.text == text => {
                    Some(value.pos + value.galley.rect.center().to_vec2())
                }
                egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| find(shape, text)),
                _ => None,
            }
        }
        self.shapes
            .iter()
            .find_map(|value| {
                find(&value.shape, text).filter(|point| value.clip_rect.contains(*point))
            })
            .unwrap_or_else(|| panic!("visible button {text}"))
    }

    fn install(&mut self, commands: Vec<TimelineCommand>) {
        let mut candidates = commands.into_iter().filter_map(|command| match command {
            TimelineCommand::Apply { document, .. } => Some(*document),
            TimelineCommand::Seek(_) => None,
        });
        self.document = candidates.next().expect("one committed transaction");
        assert!(candidates.next().is_none());
        self.revision += 1;
        self.settle();
    }

    fn times(&self, track: usize) -> &[f32] {
        let clip = &self.document.animation.players[&self.player].actions[&self.action].clip;
        &self.document.animation.clips[clip].tracks[track].times
    }
}

#[test]
fn time_ruler_seeks_during_playback_and_idle_never_seeks() {
    let mut h = Harness::new();
    h.editable = false;
    h.settle();
    let point = h.state.ruler_position(1.234).unwrap();
    let commands = h.click(point, Modifiers::NONE);
    assert!(
        matches!(commands.as_slice(), [TimelineCommand::Seek(time)] if (*time - 37.0 / 30.0).abs() < 0.0001)
    );
    for frame in 0..180 {
        h.time = frame as f32 / 60.0;
        assert!(h.frame(Vec::new(), Modifiers::NONE).is_empty());
    }
    h.seekable = false;
    assert!(h.click(point, Modifiers::NONE).is_empty());
}

#[test]
fn ctrl_shift_and_box_selection_work_across_track_rows() {
    let mut h = Harness::new();
    h.settle();
    h.click(h.point(0, 1), Modifiers::NONE);
    h.click(h.point(1, 1), Modifiers::CTRL);
    assert_eq!(h.state.selection().len(), 2);
    h.click(h.point(1, 3), Modifiers::SHIFT);
    assert_eq!(h.state.selection().len(), 4);
    h.click(h.point(1, 1), Modifiers::CTRL);
    assert_eq!(h.state.selection().len(), 3);

    let start = h.point(0, 1) - Vec2::new(12.0, 10.0);
    let end = h.point(1, 2) + Vec2::new(12.0, 10.0);
    assert!(h.pointer(start, true, Modifiers::NONE).is_empty());
    assert!(
        h.frame(vec![Event::PointerMoved(end)], Modifiers::NONE)
            .is_empty()
    );
    assert!(h.pointer(end, false, Modifiers::NONE).is_empty());
    assert_eq!(
        h.state
            .selection()
            .iter()
            .map(|key| (key.track, key.key))
            .collect::<Vec<_>>(),
        [(0, 1), (0, 2), (1, 1), (1, 2)]
    );
}

#[test]
fn group_drag_previews_without_writing_and_commits_once_on_release() {
    let mut h = Harness::new();
    h.settle();
    h.click(h.point(0, 1), Modifiers::NONE);
    h.click(h.point(1, 1), Modifiers::CTRL);
    let before = h.document.clone();
    let start = h.point(0, 1);
    let end = start + Vec2::new(50.0, 0.0);
    assert!(
        h.pointer(start, true, Modifiers::NONE)
            .iter()
            .all(|command| matches!(command, TimelineCommand::Seek(_)))
    );
    for offset in [10.0, 25.0, 50.0] {
        assert!(
            h.frame(
                vec![Event::PointerMoved(start + Vec2::new(offset, 0.0))],
                Modifiers::NONE
            )
            .is_empty()
        );
        assert_eq!(h.document, before);
    }
    let commands = h.pointer(end, false, Modifiers::NONE);
    h.install(commands);
    assert_eq!(h.times(0), [0.0, 1.5, 2.0, 3.0]);
    assert_eq!(h.times(1), [0.0, 1.5, 2.0, 3.0]);
}

#[test]
fn copy_paste_delete_buttons_and_shortcuts_use_the_same_transactions() {
    let mut h = Harness::new();
    h.settle();
    h.click(h.point(0, 1), Modifiers::NONE);
    let copy = h.button("Copy");
    assert!(h.click(copy, Modifiers::NONE).is_empty());
    h.time = 4.0;
    h.settle();
    let paste = h.button("Paste");
    let commands = h.click(paste, Modifiers::NONE);
    h.install(commands);
    assert_eq!(h.times(0), [0.0, 1.0, 2.0, 3.0, 4.0]);
    h.click(h.point(0, 4), Modifiers::NONE);
    let delete = h.button("Delete keys");
    let commands = h.click(delete, Modifiers::NONE);
    h.install(commands);
    assert_eq!(h.times(0), [0.0, 1.0, 2.0, 3.0]);
    h.click(h.point(1, 2), Modifiers::NONE);
    assert!(h.key(Key::C, Modifiers::COMMAND).is_empty());
    h.time = 5.0;
    let commands = h.key(Key::V, Modifiers::COMMAND);
    h.install(commands);
    assert_eq!(h.times(1), [0.0, 1.0, 2.0, 3.0, 5.0]);
    h.click(h.point(1, 4), Modifiers::NONE);
    let commands = h.key(Key::Delete, Modifiers::NONE);
    h.install(commands);
    assert_eq!(h.times(1), [0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn rejected_collisions_keep_source_and_selection_and_revision_cancels_drag() {
    let mut h = Harness::new();
    h.settle();
    h.click(h.point(0, 1), Modifiers::NONE);
    let start = h.point(0, 1);
    let end = h.point(0, 2);
    h.pointer(start, true, Modifiers::NONE);
    h.frame(vec![Event::PointerMoved(end)], Modifiers::NONE);
    assert!(h.pointer(end, false, Modifiers::NONE).is_empty());
    assert!(h.state.error().is_some());
    assert_eq!(h.state.selection().len(), 1);
    assert_eq!(h.times(0), [0.0, 1.0, 2.0, 3.0]);
    h.pointer(start, true, Modifiers::NONE);
    h.frame(
        vec![Event::PointerMoved(start + Vec2::new(50.0, 0.0))],
        Modifiers::NONE,
    );
    h.revision += 1;
    assert!(
        h.pointer(start + Vec2::new(50.0, 0.0), false, Modifiers::NONE)
            .is_empty()
    );
    assert!(h.state.selection().is_empty());
}

#[test]
fn seconds_snapping_zoom_fit_and_middle_pan_are_interactive() {
    let mut h = Harness::new();
    h.state.snap = TimelineSnap::Seconds;
    h.state.seconds_step = 0.25;
    h.settle();
    let point = h.state.ruler_position(1.13).unwrap();
    assert!(
        matches!(h.click(point, Modifiers::NONE).as_slice(), [TimelineCommand::Seek(time)] if *time == 1.25)
    );
    let plus = h.button("+");
    h.click(plus, Modifiers::NONE);
    assert_eq!(h.state.pixels_per_second, 125.0);
    let minus = h.button("−");
    h.click(minus, Modifiers::NONE);
    assert_eq!(h.state.pixels_per_second, 100.0);
    let point = h.state.ruler_position(2.0).unwrap();
    h.frame(
        vec![
            Event::PointerMoved(point),
            Event::PointerButton {
                pos: point,
                button: PointerButton::Middle,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ],
        Modifiers::NONE,
    );
    h.frame(
        vec![Event::PointerMoved(point - Vec2::new(50.0, 0.0))],
        Modifiers::NONE,
    );
    assert_eq!(h.state.view_start, 0.5);
    h.frame(
        vec![Event::PointerButton {
            pos: point - Vec2::new(50.0, 0.0),
            button: PointerButton::Middle,
            pressed: false,
            modifiers: Modifiers::NONE,
        }],
        Modifiers::NONE,
    );
    let fit = h.button("Fit");
    h.click(fit, Modifiers::NONE);
    assert_eq!(h.state.view_start, 0.0);
    assert!(h.state.pixels_per_second > 200.0);
}

#[test]
fn shared_clip_allows_copy_and_seek_but_no_mutation_and_text_focus_blocks_shortcuts() {
    let mut h = Harness::new();
    let action = h.document.animation.players[&h.player].actions[&h.action].clone();
    h.document
        .animation
        .players
        .get_mut(&h.player)
        .unwrap()
        .actions
        .insert("Second use".into(), action);
    h.settle();
    let commands = h.click(h.point(0, 1), Modifiers::NONE);
    assert!(matches!(commands.as_slice(), [TimelineCommand::Seek(1.0)]));
    assert!(h.key(Key::C, Modifiers::COMMAND).is_empty());
    h.time = 4.0;
    assert!(h.key(Key::V, Modifiers::COMMAND).is_empty());
    assert!(h.key(Key::Delete, Modifiers::NONE).is_empty());
    assert_eq!(h.times(0), [0.0, 1.0, 2.0, 3.0]);

    h.document
        .animation
        .players
        .get_mut(&h.player)
        .unwrap()
        .actions
        .remove("Second use");
    h.revision += 1;
    h.settle();
    h.click(h.point(0, 1), Modifiers::NONE);
    let text_position = Pos2::new(30.0, h.state.canvas_rect().bottom() + 12.0);
    h.click(text_position, Modifiers::NONE);
    assert!(h.context.text_edit_focused());
    assert!(h.key(Key::Delete, Modifiers::NONE).is_empty());
    assert_eq!(h.state.selection().len(), 1);
}
