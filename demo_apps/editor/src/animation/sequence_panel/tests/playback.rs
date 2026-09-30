//! The panel consumes a live runtime cursor before simulation advances, just
//! like the desktop host. Idle redraws must never become transport commands.

use super::*;
use crate::animation::inspection::AnimationInspection;
use crate::animation::preview::PreviewController;
use crate::scene::workflow;
use myth::resources::Input;
use myth_scene_io::LoadedScene;

fn refresh(harness: &mut Harness, loaded: &LoadedScene, controller: &PreviewController) {
    harness.playing = true;
    harness.state.preview = Some(SequencePreviewStatus {
        sequence: loaded.scene.active_sequence().unwrap().into(),
        time: loaded.scene.sequence_time().unwrap(),
        duration: 120.0,
        playing: !controller.paused() && loaded.scene.sequence_playing(),
    });
}

#[expect(
    clippy::float_cmp,
    reason = "Paused transport must preserve the exact scrubbed cursor across idle frames."
)]
async fn live_playback(sequence_only: bool) {
    let mut harness = Harness::new(1300.0);
    harness.document.animation.active_sequence = Some("sequence-a".into());
    harness.warm();
    let source = harness.document.clone();
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let (mut loaded, mut controller) = if sequence_only {
        let commands = harness.click("Play sequence");
        let [
            SequenceCommand::Begin {
                sequence,
                time,
                playing,
            },
        ] = commands.as_slice()
        else {
            panic!("start a sequence audition: {commands:?}");
        };
        let mut loaded = workflow::instantiate_document(&source, base).await.unwrap();
        AnimationInspection::default()
            .sample_sequence(&mut loaded, sequence, *time)
            .unwrap();
        loaded.scene.set_sequence_playing(true);
        (loaded, PreviewController::for_sequence(*playing))
    } else {
        // The toolbar's scene-play path uses the authored startup sequence
        // with the full scene controller, rather than sequence-only audition.
        (
            workflow::instantiate_preview(&source, base).await.unwrap(),
            PreviewController::default(),
        )
    };
    let input = Input::default();
    for _ in 0..90 {
        refresh(&mut harness, &loaded, &controller);
        let exact = loaded.scene.sequence_time().unwrap();
        let commands = harness.frame(vec![]);
        assert!(
            commands.is_empty(),
            "idle frame at {exact}s emitted {commands:?}; sequence_only={sequence_only}"
        );
        assert_eq!(
            harness.state.time.to_bits(),
            exact.to_bits(),
            "display precision must not change the runtime cursor"
        );
        assert!(!controller.paused());
        assert!(loaded.scene.sequence_playing());
        // Fractional and varying frame times expose rounding-induced Seek.
        let dt = if harness.frame.is_multiple_of(2) {
            1.0 / 60.0
        } else {
            1.0 / 144.0
        };
        controller.advance(&mut loaded, &input, dt);
    }
    assert!(loaded.scene.sequence_time().unwrap() > 1.0);

    // A real pointer drag must still seek and intentionally pause the host.
    refresh(&mut harness, &loaded, &controller);
    assert!(harness.frame(vec![]).is_empty());
    let rect = harness.state.time_slider_rect.unwrap();
    let position = egui::pos2(rect.left() + 55.0, rect.center().y);
    let mut commands = Vec::new();
    for pressed in [true, false] {
        commands.extend(harness.frame(vec![
            egui::Event::PointerMoved(position),
            egui::Event::PointerButton {
                pos: position,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            },
        ]));
    }
    let mut seeks = 0;
    for command in commands {
        let SequenceCommand::Seek { time } = command else {
            panic!("unexpected scrub command: {command:?}")
        };
        // These are the host's SequenceCommand::Seek semantics.
        loaded.scene.seek_sequence(time).unwrap();
        controller.set_paused(true);
        seeks += 1;
    }
    assert!(seeks > 0, "slider drag must issue Seek");
    let scrubbed = loaded.scene.sequence_time().unwrap();
    controller.advance(&mut loaded, &input, 0.125);
    assert_eq!(loaded.scene.sequence_time().unwrap(), scrubbed);

    refresh(&mut harness, &loaded, &controller);
    harness.warm();
    assert!(matches!(
        harness.click("Play sequence").as_slice(),
        [SequenceCommand::TogglePlayback]
    ));
    loaded.scene.set_sequence_playing(true);
    controller.set_paused(false);
    for _ in 0..24 {
        refresh(&mut harness, &loaded, &controller);
        assert!(harness.frame(vec![]).is_empty());
        controller.advance(&mut loaded, &input, 1.0 / 60.0);
    }
    assert!((loaded.scene.sequence_time().unwrap() - scrubbed - 0.4).abs() < 0.001);
    assert_eq!(loaded.bindings.animation, source.animation);
    assert_eq!(harness.document, source);
    assert!(!harness.state.has_pending_changes());
}

#[tokio::test]
async fn scene_play_keeps_advancing_while_sequence_panel_is_visible() {
    live_playback(false).await;
}

#[tokio::test]
async fn sequence_audition_keeps_advancing_and_can_scrub_then_resume() {
    live_playback(true).await;
}

#[test]
fn starting_a_new_preview_at_the_sequence_end_restarts_from_zero() {
    let mut harness = Harness::new(1300.0);
    harness.warm();
    harness.playing = true;
    harness.state.preview = Some(SequencePreviewStatus {
        sequence: "sequence-a".into(),
        time: 120.0,
        duration: 120.0,
        playing: false,
    });
    harness.warm();
    assert!(matches!(
        harness.click("End preview").as_slice(),
        [SequenceCommand::End]
    ));
    harness.playing = false;
    harness.state.preview = None;
    harness.warm();
    assert!(matches!(
        harness.click("Play sequence").as_slice(),
        [SequenceCommand::Begin {
            time: 0.0,
            playing: true,
            ..
        }]
    ));
}
