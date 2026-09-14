//! Every built-in project exposes ordinary editable camera controllers.

use myth::prelude::Vec3;
use myth::resources::{ButtonState, Input, MouseButton};
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_editor::demo_support::scenes::ShowcasePreset;
use myth_editor::scene::workflow;
use myth_scene_io::{BehaviorOwner, BehaviorPhase, ORBIT_CAMERA_TYPE, OrbitCameraParams};

#[tokio::test]
async fn all_demo_variants_have_interactive_serializable_camera_controls() {
    let root = showcase_scenes::bundled_asset_root();
    for preset in ShowcasePreset::ALL {
        let document = showcase_scenes::build(&root, preset).await.unwrap();
        let cameras: Vec<_> = document
            .nodes
            .iter()
            .filter(|node| node.camera.is_some())
            .map(|node| node.id.clone())
            .collect();
        for camera in &cameras {
            let controls: Vec<_> = document
                .behaviors
                .iter()
                .filter(|behavior| {
                    behavior.type_id == ORBIT_CAMERA_TYPE
                        && behavior.owner == BehaviorOwner::Node(camera.clone())
                })
                .collect();
            assert_eq!(controls.len(), 1, "{} / {camera}", preset.slug());
            let controller = controls[0];
            assert_eq!(controller.phase, BehaviorPhase::AfterAnimation);
            assert!(controller.enabled);
            assert!(controller.state.is_none());
            let params: OrbitCameraParams =
                serde_json::from_value(controller.params.clone()).unwrap();
            params.validate().unwrap();
            assert!(!controller.id.is_empty());
        }
        let mut loaded = workflow::instantiate_preview(&document, &root)
            .await
            .unwrap();
        for camera in &cameras {
            let handle = loaded.node(camera).unwrap();
            loaded.scene.active_camera = Some(handle);
            loaded.scene.update(&Input::default(), 1.0 / 60.0);
            loaded.scene.update_matrix_world();
            let before = Vec3::from(loaded.scene.world_transform(handle).unwrap().translation);
            let inactive: Vec<_> = cameras
                .iter()
                .filter(|id| *id != camera)
                .map(|id| {
                    let node = loaded.node(id).unwrap();
                    (node, loaded.scene.world_transform(node).unwrap())
                })
                .collect();
            let mut input = Input::default();
            input.inject_resize(1_280, 720);
            input.inject_mouse_position(600.0, 350.0);
            input.start_frame();
            input.inject_mouse_button(MouseButton::Left, ButtonState::Pressed);
            input.inject_mouse_position(640.0, 365.0);
            loaded.scene.update(&input, 1.0 / 60.0);
            loaded.scene.update_matrix_world();
            let after = Vec3::from(loaded.scene.world_transform(handle).unwrap().translation);
            assert!(
                after.distance(before) > 0.0001,
                "{} / {camera} did not respond to input",
                preset.slug()
            );
            for (node, before) in inactive {
                assert!(
                    loaded
                        .scene
                        .world_transform(node)
                        .unwrap()
                        .abs_diff_eq(before, 0.0001),
                    "inactive camera responded to input"
                );
            }
        }
        assert!(
            loaded.scene.drain_behavior_diagnostics().is_empty(),
            "{}",
            preset.slug()
        );
        let snapshot = loaded.snapshot().unwrap();
        let decoded =
            myth_scene_io::SceneDocument::from_json(&snapshot.to_json().unwrap()).unwrap();
        let mut resumed = workflow::instantiate_preview(&decoded, &root)
            .await
            .unwrap();
        assert_eq!(resumed.snapshot().unwrap().behaviors, snapshot.behaviors);
        loaded.scene.update(&Input::default(), 1.0 / 60.0);
        resumed.scene.update(&Input::default(), 1.0 / 60.0);
        loaded.scene.update_matrix_world();
        resumed.scene.update_matrix_world();
        for camera in cameras {
            let a = loaded
                .scene
                .world_transform(loaded.node(&camera).unwrap())
                .unwrap();
            let b = resumed
                .scene
                .world_transform(resumed.node(&camera).unwrap())
                .unwrap();
            assert!(
                a.abs_diff_eq(b, 0.0001),
                "{} / {camera} did not resume identically",
                preset.slug()
            );
        }
    }
}
