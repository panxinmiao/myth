use std::path::Path;
use std::time::{Duration, Instant};

use super::super::{AssetPreviewWorkspace, IMAGE_SIDE, PreviewScene};
use super::load_character;
use crate::assets::workspace::{AssetSelection, PreviewState, WorkspaceState};

#[expect(
    clippy::float_cmp,
    reason = "Paused and hidden audition cursors must remain exact; restart must reset exactly to zero."
)]
#[test]
#[ignore = "requires a native GPU and the separately installed licensed character pack"]
fn character_motion_preview_gpu() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let _guard = runtime.enter();
    let mut engine = myth::prelude::Engine::default();
    runtime
        .block_on(engine.init_headless(IMAGE_SIDE, IMAGE_SIDE, None))
        .unwrap();
    let output =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/character-library-preview");
    std::fs::create_dir_all(&output).unwrap();
    let mut registry = myth_egui::Renderer::new(
        engine.renderer.device().unwrap(),
        engine.renderer.surface_format().unwrap(),
        myth_egui::RendererOptions::default(),
    );
    let mut workspace = AssetPreviewWorkspace::default();
    let selected = AssetSelection::Motion("ual1/in_place/walk".into());
    let key = selected.key();
    let mut state = WorkspaceState {
        builtin_page: crate::assets::workspace::BuiltinPage::Motions,
        selected: Some(selected),
        preview: PreviewState {
            playing: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let deadline = Instant::now() + Duration::from_mins(1);
    loop {
        assert!(
            Instant::now() < deadline,
            "motion preview timeout: {:?}",
            workspace.failures
        );
        assert!(workspace.failures.is_empty(), "{:?}", workspace.failures);
        state.preview.requested = true;
        workspace.render(&engine.renderer, None, &mut state, &mut registry);
        if workspace.scenes.get(&key).is_some_and(PreviewScene::ready) {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(state.preview.texture.is_some());
    assert!(state.preview.motion_duration > 1.0);
    assert_eq!(state.preview.motion_time, 0.0);

    let mut images = Vec::new();
    for (index, time) in [0.1, 0.7].into_iter().enumerate() {
        state.preview.seek = Some(time);
        state.preview.requested = true;
        workspace.render(&engine.renderer, None, &mut state, &mut registry);
        let scene = workspace.scenes.get_mut(&key).unwrap();
        assert!((state.preview.motion_time - time).abs() < 0.001);
        let pixels = scene.renderer.as_mut().unwrap().readback_pixels().unwrap();
        assert!(
            pixels
                .chunks_exact(4)
                .filter(|pixel| pixel[..3] != pixels[..3])
                .count()
                > 1000
        );
        image::save_buffer(
            output.join(format!("female-walk-{index}.png")),
            &pixels,
            IMAGE_SIDE,
            IMAGE_SIDE,
            image::ColorType::Rgba8,
        )
        .unwrap();
        images.push(pixels);
    }
    let changed = images[0]
        .chunks_exact(4)
        .zip(images[1].chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed > 300,
        "actual skinned pose must visibly change ({changed} pixels)"
    );

    // Selected playback advances with time; hidden demand advances neither
    // the cursor nor rendering. Returning does not integrate hidden wall time.
    state.preview.playing = true;
    workspace
        .scenes
        .get_mut(&key)
        .unwrap()
        .motion
        .as_mut()
        .unwrap()
        .tick = Some(
        Instant::now()
            .checked_sub(Duration::from_millis(30))
            .expect("the native monotonic clock can represent the preceding 30 ms"),
    );
    state.preview.requested = true;
    workspace.render(&engine.renderer, None, &mut state, &mut registry);
    let before = state.preview.motion_time;
    assert!(before > 0.71);
    let frames = workspace.scenes[&key].frames;
    state.preview.requested = false;
    for _ in 0..4 {
        workspace.render(&engine.renderer, None, &mut state, &mut registry);
    }
    assert_eq!(frames, workspace.scenes[&key].frames);
    assert_eq!(before, workspace.scenes[&key].motion.as_ref().unwrap().time);
    assert!(
        workspace.scenes[&key]
            .motion
            .as_ref()
            .unwrap()
            .tick
            .is_none()
    );
    state.preview.requested = true;
    workspace.render(&engine.renderer, None, &mut state, &mut registry);
    assert_eq!(before, state.preview.motion_time);
    state.preview.restart = true;
    state.preview.requested = true;
    workspace.render(&engine.renderer, None, &mut state, &mut registry);
    assert_eq!(state.preview.motion_time, 0.0);
    state.preview.playing = false;
    super::super::tests::capture_workspace_ui(
        &mut engine.renderer,
        &mut workspace,
        state.clone(),
        &mut registry,
        &output.join("motion-library-ui.png"),
    );

    // RM is auditioned as authored bone displacement with a stationary camera
    // wide enough for the complete path. The placement wrapper stays fixed.
    let mut root_motion = runtime
        .block_on(load_character("mannequin_f", Some("ual1/root_motion/walk")))
        .unwrap()
        .into_scene();
    let mut controls = PreviewState {
        playing: false,
        seek: Some(1.3),
        ..Default::default()
    };
    root_motion
        .motion
        .as_mut()
        .unwrap()
        .advance(&mut root_motion.loaded, &mut controls);
    let root = root_motion
        .loaded
        .bindings
        .nodes
        .iter()
        .find(|(id, _)| id.ends_with("/node/0"))
        .map(|(_, handle)| *handle);
    assert!(root.is_some());
    for _ in 0..3 {
        root_motion.render(&engine.renderer).unwrap();
    }
    let pixels = root_motion
        .renderer
        .as_mut()
        .unwrap()
        .readback_pixels()
        .unwrap();
    image::save_buffer(
        output.join("female-walk-root-motion.png"),
        &pixels,
        IMAGE_SIDE,
        IMAGE_SIDE,
        image::ColorType::Rgba8,
    )
    .unwrap();
    assert!(!controls.playing);
    assert!(controls.motion_time > 1.0);

    for id in ["mannequin_m", "mannequin_f"] {
        let mut character = runtime
            .block_on(load_character(id, None))
            .unwrap()
            .into_scene();
        assert!(character.motion.is_none());
        assert!(character.loaded.scene.animation_mixers.is_empty());
        for _ in 0..3 {
            character.render(&engine.renderer).unwrap();
        }
        let pixels = character
            .renderer
            .as_mut()
            .unwrap()
            .readback_pixels()
            .unwrap();
        image::save_buffer(
            output.join(format!("{id}.png")),
            &pixels,
            IMAGE_SIDE,
            IMAGE_SIDE,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    workspace.clear(&mut registry);
}
