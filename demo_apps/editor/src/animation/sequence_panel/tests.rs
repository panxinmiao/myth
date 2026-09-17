use super::*;
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
    NodeDocument,
};

mod playback;

fn fixture() -> SceneDocument {
    let mut document = SceneDocument::new();
    for id in ["actor", "camera"] {
        let node = NodeDocument::new(id);
        document
            .animation
            .rest_transforms
            .insert(id.into(), node.transform.clone());
        document.nodes.push(node);
        document.roots.push(id.into());
    }
    for (player, action) in [
        ("actor", "Walk"),
        ("actor", "Run"),
        ("camera", "Camera move"),
    ] {
        document.animation.clips.insert(
            action.into(),
            AnimationClipDocument {
                name: action.into(),
                duration: 2.0,
                events: vec![],
                tracks: vec![AnimationTrackDocument {
                    property: AnimationProperty::Translation,
                    source_path: vec![player.into()],
                    interpolation: AnimationInterpolation::Linear,
                    times: vec![0.0, 2.0],
                    values: AnimationValues::Vector3(vec![[0.0; 3], [0.0, 0.0, 2.0]]),
                }],
            },
        );
        document
            .animation
            .players
            .entry(player.into())
            .or_insert_with(AnimationPlayerDocument::default)
            .actions
            .insert(
                action.into(),
                AnimationActionDocument::new(action, vec![player.into()]),
            );
    }
    let section = |id: &str, action: &str, start: f32| SequenceSectionDocument {
        id: id.into(),
        action: action.into(),
        start,
        end: start + 2.0,
        source_start: 0.0,
        source_end: None,
        speed: 1.0,
        looping: false,
        fade_in: 0.0,
        fade_out: 0.0,
    };
    document.animation.sequences.insert(
        "sequence-a".into(),
        AnimationSequenceDocument {
            name: "Main sequence".into(),
            duration: 120.0,
            looping: false,
            tracks: vec![
                SequenceTrackDocument {
                    id: "track-actor".into(),
                    name: "Actor".into(),
                    player: "actor".into(),
                    sections: vec![section("walk", "Walk", 0.0), section("run", "Run", 118.0)],
                },
                SequenceTrackDocument {
                    id: "track-camera".into(),
                    name: "Camera".into(),
                    player: "camera".into(),
                    sections: vec![section("camera-move", "Camera move", 0.0)],
                },
            ],
        },
    );
    document.validate().unwrap();
    document
}

#[test]
fn drafts_survive_failed_apply_and_conflicts_then_clear_only_after_installation() {
    let source = fixture();
    let mut state = SequenceUiState {
        revision: 9,
        ..Default::default()
    };
    state.reconcile(&source);
    state.draft.as_mut().unwrap().sequence.name = "Authored edit".into();
    state.draft.as_mut().unwrap().active = true;
    assert!(state.has_pending_changes());
    let command = state.apply(&source).unwrap();
    let SequenceCommand::Apply {
        document,
        expected_revision,
        ..
    } = command
    else {
        panic!("apply")
    };
    assert_eq!(expected_revision, 9);
    assert!(
        state.has_pending_changes(),
        "a dispatched command is not an installed document"
    );
    state.reconcile(&source);
    assert!(state.has_pending_changes());
    state.reconcile(&document);
    assert!(!state.has_pending_changes());
    assert_eq!(document.nodes, source.nodes);
    assert_eq!(document.animation.clips, source.animation.clips);
    assert_eq!(
        document.animation.active_sequence.as_deref(),
        Some("sequence-a")
    );

    state.draft.as_mut().unwrap().sequence.duration = 150.0;
    let mut changed = *document;
    changed
        .animation
        .sequences
        .get_mut("sequence-a")
        .unwrap()
        .name = "External edit".into();
    state.reconcile(&changed);
    assert_eq!(state.draft.as_ref().unwrap().sequence.name, "Authored edit");
    assert!(state.apply(&changed).is_none());
    assert!(state.error.as_ref().unwrap().contains("changed outside"));
}

#[test]
fn invalid_section_timing_cannot_be_applied_or_clear_the_draft() {
    let document = fixture();
    let mut state = SequenceUiState::default();
    state.reconcile(&document);
    let section = &mut state.draft.as_mut().unwrap().sequence.tracks[0].sections[0];
    section.end = 0.0;
    assert!(state.apply(&document).is_none());
    assert!(state.has_pending_changes());
    assert!(state.error.is_some());
    assert_eq!(
        document.animation.sequences["sequence-a"].tracks[0].sections[0].end,
        2.0
    );
}

struct Harness {
    context: egui::Context,
    document: SceneDocument,
    state: SequenceUiState,
    screen: egui::Rect,
    rect: egui::Rect,
    shapes: Vec<egui::epaint::ClippedShape>,
    frame: u32,
    playing: bool,
    height: f32,
    content_overflow: egui::Vec2,
}

impl Harness {
    fn new(width: f32) -> Self {
        let context = egui::Context::default();
        crate::ui::configure_style(&context);
        Self {
            context,
            document: fixture(),
            state: SequenceUiState::default(),
            screen: egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 850.0)),
            rect: egui::Rect::NOTHING,
            shapes: vec![],
            frame: 0,
            playing: false,
            height: 680.0,
            content_overflow: egui::Vec2::ZERO,
        }
    }

    fn frame(&mut self, events: Vec<egui::Event>) -> Vec<SequenceCommand> {
        let before = self.state.clone();
        let mut first = None;
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(self.screen),
                time: Some(self.frame as f64 / 60.0),
                focused: true,
                events,
                ..Default::default()
            },
            |_| {
                let mut state = before.clone();
                let maximum = self.screen.size() * 0.92;
                let shown = egui::Window::new("Sequence workspace")
                    .default_pos(egui::pos2(12.0, 12.0))
                    .default_size(egui::vec2(1000.0, self.height).min(maximum))
                    .min_size(egui::vec2(240.0, 140.0))
                    .max_size(maximum)
                    .constrain_to(self.screen.shrink(4.0))
                    .show(&self.context, |ui| {
                        let available = ui.available_rect_before_wrap();
                        let commands = draw(
                            ui,
                            &mut state,
                            &self.document,
                            !self.playing,
                            false,
                            self.playing,
                        );
                        (commands, (ui.min_rect().max - available.max).max(egui::Vec2::ZERO))
                    })
                    .unwrap();
                if first.is_none() {
                    first = Some((state, shown.response.rect, shown.inner.unwrap()));
                }
            },
        );
        let (state, rect, (commands, content_overflow)) = first.unwrap();
        self.state = state;
        self.rect = rect;
        self.content_overflow = content_overflow;
        self.shapes = output.shapes;
        self.frame += 1;
        commands
    }

    fn warm(&mut self) {
        for _ in 0..4 {
            assert!(self.frame(vec![]).is_empty());
        }
    }

    fn text_position(&self, label: &str) -> Option<egui::Pos2> {
        fn position(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == label => {
                    Some(text.pos + text.galley.size() * 0.5)
                }
                egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| position(shape, label)),
                _ => None,
            }
        }
        self.shapes.iter().find_map(|shape| {
            position(&shape.shape, label).filter(|pos| shape.clip_rect.contains(*pos))
        })
    }

    fn click(&mut self, label: &str) -> Vec<SequenceCommand> {
        let pos = self
            .text_position(label)
            .unwrap_or_else(|| panic!("visible {label}"));
        let mut commands = Vec::new();
        for pressed in [true, false] {
            commands.extend(self.frame(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ]));
        }
        commands
    }
}

#[test]
fn editor_transport_still_operates_during_preview_and_never_edits_the_document() {
    let mut harness = Harness::new(1300.0);
    harness.warm();
    let source = harness.document.clone();
    let commands = harness.click("Play sequence");
    assert!(
        matches!(commands.as_slice(), [SequenceCommand::Begin { sequence, time: 0.0, playing: true }] if sequence == "sequence-a")
    );
    harness.playing = true;
    harness.state.preview = Some(SequencePreviewStatus {
        sequence: "sequence-a".into(),
        time: 1.0,
        duration: 120.0,
        playing: true,
    });
    harness.warm();
    assert!(matches!(
        harness.click("Pause sequence").as_slice(),
        [SequenceCommand::TogglePlayback]
    ));
    assert!(harness.click("New sequence").is_empty());
    assert!(matches!(
        harness.click("End preview").as_slice(),
        [SequenceCommand::End]
    ));
    assert_eq!(harness.document, source);
    assert!(!harness.state.has_pending_changes());
}

#[test]
fn new_tracks_and_sections_remain_a_draft_until_explicit_apply() {
    let mut harness = Harness::new(1300.0);
    harness.warm();
    assert!(harness.click("New sequence").is_empty());
    assert!(harness.state.has_pending_changes());
    harness.state.add_player = Some("actor".into());
    harness.warm();
    assert!(harness.click("Add track").is_empty());
    harness.warm();
    assert!(harness.click("Add section").is_empty());
    harness.warm();
    let draft = harness.state.draft.as_ref().unwrap();
    assert_eq!(draft.sequence.tracks.len(), 1);
    assert_eq!(draft.sequence.tracks[0].sections.len(), 1);
    assert!(
        harness.click("Play sequence").is_empty(),
        "a pending draft cannot be auditioned as saved content"
    );
    assert!(matches!(
        harness.click("Apply sequence").as_slice(),
        [SequenceCommand::Apply { .. }]
    ));
    assert!(harness.state.has_pending_changes());
    assert_eq!(harness.document.animation.sequences.len(), 1);
}

#[test]
fn compact_dock_keeps_track_rows_visible_when_controls_wrap() {
    for width in [360.0, 640.0, 1400.0] {
        let mut harness = Harness::new(width);
        // Allow for dock tabs above the sequence panel within a 330px dock.
        harness.height = 270.0;
        harness.warm();
        harness.state.section = Some("walk".into());
        harness.warm();
        let before = harness.rect;
        for _ in 0..20 {
            harness.frame(vec![]);
        }
        assert!((harness.rect.size() - before.size()).abs().max_elem() <= 1.0);
        assert!(harness.content_overflow.max_elem() <= 1.0,
            "controls cannot exceed the requested content area at {width}px: {:?}", harness.content_overflow);
        assert!(
            harness.text_position("Actor").is_some(),
            "actor row visible at {width}px"
        );
        assert!(
            harness.text_position("Camera").is_some(),
            "camera row visible at {width}px"
        );
    }
}

#[test]
fn compact_sequence_rows_have_horizontal_scroll_without_growing_the_window() {
    for width in [360.0, 640.0, 1400.0] {
        let mut harness = Harness::new(width);
        harness.state.add_action = Some("Walk".into());
        harness.warm();
        harness.state.section = Some("walk".into());
        harness.warm();
        let before = harness.rect;
        for _ in 0..20 {
            assert!(harness.frame(vec![]).is_empty());
            assert!((harness.rect.size() - before.size()).abs().max_elem() <= 1.0);
            assert!(harness.screen.expand(1.0).contains_rect(harness.rect), "{width}px: window {:?}, screen {:?}", harness.rect, harness.screen);
        }
        assert!(
            harness.text_position("Run").is_none(),
            "late section starts outside the visible time range"
        );
        let pos = egui::pos2(harness.rect.center().x, harness.rect.bottom() - 35.0);
        harness.frame(vec![
            egui::Event::PointerMoved(pos),
            egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                phase: egui::TouchPhase::Move,
                delta: egui::vec2(-10000.0, 0.0),
                modifiers: egui::Modifiers::NONE,
            },
        ]);
        for _ in 0..24 {
            harness.frame(vec![]);
        }
        assert!(
            harness.text_position("Run").is_some(),
            "horizontal scrolling reveals the section near the end"
        );
    }
}
