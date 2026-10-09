use glam::{Quat, Vec2, Vec3};
use myth_resources::input::{ButtonState, Input, MouseButton};
use myth_scene_io::*;

const DT: f32 = 1.0 / 60.0;

fn registries() -> SceneRegistries {
    let mut registries = SceneRegistries::default();
    register_standard_behaviors(&mut registries.behaviors).unwrap();
    registries
}

fn camera_document() -> SceneDocument {
    let mut camera = NodeDocument::new("camera");
    camera.transform.translation = [0.0, 0.0, 10.0];
    camera.camera = Some(
        CameraDocument::from_runtime(&myth_scene::Camera::new_perspective(60.0, 1.0, 0.1)).unwrap(),
    );
    let mut document = SceneDocument::new();
    document.nodes.push(camera);
    document.roots.push("camera".into());
    document.active_camera = Some("camera".into());
    let mut behavior = create_orbit_camera_behavior(&document, "camera", None).unwrap();
    behavior.params["enable_damping"] = serde_json::json!(false);
    document.behaviors.push(behavior);
    document
}

fn world(loaded: &mut LoadedScene, node: &str) -> glam::Affine3A {
    loaded.scene.update_matrix_world();
    loaded
        .scene
        .world_transform(loaded.node(node).unwrap())
        .unwrap()
}

fn pointer(button: MouseButton, delta: Vec2) -> Input {
    let mut input = Input::default();
    input.inject_resize(1_280, 720);
    input.inject_mouse_position(500.0, 500.0);
    input.start_frame();
    input.inject_mouse_position(500.0 + delta.x, 500.0 + delta.y);
    input.inject_mouse_button(button, ButtonState::Pressed);
    input
}

#[tokio::test]
async fn authored_controller_rotates_pans_and_zooms_from_real_input() {
    let doc = camera_document();
    let mut loaded = doc
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    assert!(loaded.snapshot().unwrap().behaviors[0].state.is_none());
    loaded
        .scene
        .update(&pointer(MouseButton::Left, Vec2::new(100.0, 0.0)), DT);
    let rotated = Vec3::from(world(&mut loaded, "camera").translation);
    assert!(rotated.x < -0.1);
    assert!((rotated.length() - 10.0).abs() < 1.0e-4);
    let mut scroll = Input::default();
    scroll.inject_scroll(0.0, 2.0);
    loaded.scene.update(&scroll, DT);
    let zoomed = Vec3::from(world(&mut loaded, "camera").translation);
    assert!((zoomed.length() - 9.025).abs() < 1.0e-4);
    loaded
        .scene
        .update(&pointer(MouseButton::Right, Vec2::new(30.0, 20.0)), DT);
    let captured = loaded.snapshot().unwrap();
    let state: OrbitCameraState =
        serde_json::from_value(captured.behaviors[0].state.clone().unwrap()).unwrap();
    assert!(Vec3::from_array(state.target).length() > 0.1);
    assert!(loaded.scene.drain_behavior_diagnostics().is_empty());
}

#[tokio::test]
async fn damping_snapshot_continues_without_a_jump_and_inactive_cameras_are_inert() {
    let mut doc = camera_document();
    doc.behaviors[0].params["enable_damping"] = serde_json::json!(true);
    let mut loaded = doc
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    let mut input = pointer(MouseButton::Left, Vec2::new(20.0, -10.0));
    input.inject_scroll(0.0, 3.0);
    loaded.scene.update(&input, DT);
    let saved = loaded.snapshot().unwrap();
    let saved = SceneDocument::from_json(&saved.to_json().unwrap()).unwrap();
    let mut restored = saved
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    assert_eq!(restored.snapshot().unwrap().behaviors, saved.behaviors);
    for _ in 0..30 {
        loaded.scene.update(&Input::default(), DT);
        restored.scene.update(&Input::default(), DT);
        let a = world(&mut loaded, "camera");
        let b = world(&mut restored, "camera");
        assert!(a.abs_diff_eq(b, 1.0e-5));
    }
    restored.scene.active_camera = None;
    let before = world(&mut restored, "camera");
    restored.scene.update(&input, DT);
    assert!(world(&mut restored, "camera").abs_diff_eq(before, 1.0e-6));
}

#[tokio::test]
async fn suspended_frame_keeps_idle_and_moving_controllers_finite_and_interactive() {
    let mut doc = camera_document();
    doc.behaviors[0].params["enable_damping"] = serde_json::json!(true);
    let mut loaded = doc
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    for moving in [false, true] {
        if moving {
            loaded
                .scene
                .update(&pointer(MouseButton::Left, Vec2::new(30.0, -10.0)), DT);
        }
        loaded.scene.update(&Input::default(), f32::MAX);
        let snapshot = loaded.snapshot().unwrap();
        let state: OrbitCameraState =
            serde_json::from_value(snapshot.behaviors[0].state.clone().unwrap()).unwrap();
        state.validate().unwrap();
        let before = world(&mut loaded, "camera");
        assert!(before.is_finite());
        for dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            loaded.scene.update(&Input::default(), dt);
            assert_eq!(loaded.snapshot().unwrap().behaviors, snapshot.behaviors);
        }
        loaded
            .scene
            .update(&pointer(MouseButton::Left, Vec2::new(30.0, 0.0)), DT);
        assert!(!world(&mut loaded, "camera").abs_diff_eq(before, 1.0e-6));
        assert!(
            loaded.scene.behavior_diagnostics().is_empty(),
            "{:?}",
            loaded.scene.behavior_diagnostics()
        );
    }
}

#[tokio::test]
async fn camera_parent_rotation_and_scale_preserve_world_orbit_and_local_scale() {
    let mut doc = camera_document();
    let mut parent = NodeDocument::new("parent");
    parent.transform.translation = [4.0, 2.0, -3.0];
    parent.transform.rotation = Quat::from_rotation_y(0.45).to_array();
    parent.transform.scale = [2.0; 3];
    parent.children.push("camera".into());
    doc.behaviors[0].params["target"] = serde_json::json!([4.0, 2.0, -3.0]);
    doc.roots = vec!["parent".into()];
    doc.nodes.push(parent);
    let mut loaded = doc
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    loaded
        .scene
        .update(&pointer(MouseButton::Left, Vec2::new(70.0, 20.0)), DT);
    let pose = world(&mut loaded, "camera");
    let target = Vec3::new(4.0, 2.0, -3.0);
    let position = Vec3::from(pose.translation);
    assert!((position.distance(target) - 20.0).abs() < 1.0e-4);
    let forward = pose.transform_vector3(Vec3::NEG_Z).normalize();
    assert!(forward.dot((target - position).normalize()) > 0.9999);
    assert_eq!(
        loaded
            .snapshot()
            .unwrap()
            .nodes
            .iter()
            .find(|node| node.id == "camera")
            .unwrap()
            .transform
            .scale
            .map(f32::to_bits),
        [1.0_f32.to_bits(); 3]
    );
}

#[tokio::test]
async fn disabled_and_zero_time_ticks_preserve_camera_and_runtime_state() {
    let doc = camera_document();
    let mut loaded = doc
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    let input = pointer(MouseButton::Left, Vec2::splat(100.0));
    loaded.scene.update(&input, 0.0);
    assert!(loaded.snapshot().unwrap().behaviors[0].state.is_none());
    loaded
        .scene
        .set_behavior_enabled(&doc.behaviors[0].id, false);
    let before = world(&mut loaded, "camera");
    loaded.scene.update(&input, DT);
    assert!(world(&mut loaded, "camera").abs_diff_eq(before, 1.0e-6));
    loaded
        .scene
        .set_behavior_enabled(&doc.behaviors[0].id, true);
    loaded.scene.update(&input, DT);
    assert!(!world(&mut loaded, "camera").abs_diff_eq(before, 0.01));
}

#[tokio::test]
async fn angular_and_distance_limits_bound_input_and_external_camera_edits_rebase() {
    let mut doc = camera_document();
    let params = &mut doc.behaviors[0].params;
    params["min_distance"] = serde_json::json!(5.0);
    params["max_distance"] = serde_json::json!(11.0);
    params["limit_azimuth"] = serde_json::json!(true);
    params["min_azimuth_degrees"] = serde_json::json!(-20.0);
    params["max_azimuth_degrees"] = serde_json::json!(20.0);
    params["min_polar_degrees"] = serde_json::json!(30.0);
    params["max_polar_degrees"] = serde_json::json!(100.0);
    let mut loaded = doc
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    let mut input = pointer(MouseButton::Left, Vec2::splat(10_000.0));
    input.inject_scroll(0.0, 100.0);
    for _ in 0..10 {
        loaded.scene.update(&input, DT);
    }
    let pos = Vec3::from(world(&mut loaded, "camera").translation);
    assert!((pos.length() - 5.0).abs() < 1.0e-4);
    assert!((pos.x.atan2(pos.z).to_degrees() + 20.0).abs() < 1.0e-4);
    let camera = loaded.node("camera").unwrap();
    loaded.scene.edit_node_transform(camera, |transform| {
        transform.position = Vec3::Z * 9.0;
    });
    loaded.scene.update(&Input::default(), DT);
    assert!(
        Vec3::from(world(&mut loaded, "camera").translation).abs_diff_eq(Vec3::Z * 9.0, 1.0e-4)
    );
}

#[tokio::test]
async fn optional_target_tracks_after_animation_and_rejects_feedback() {
    let mut doc = camera_document();
    doc.nodes.push(NodeDocument::new("target"));
    doc.roots.push("target".into());
    doc.behaviors.clear();
    let behavior = create_orbit_camera_behavior(&doc, "camera", Some("target")).unwrap();
    assert_eq!(behavior.phase, BehaviorPhase::AfterAnimation);
    doc.behaviors.push(behavior);
    doc.animation
        .rest_transforms
        .insert("target".into(), TransformDocument::default());
    doc.animation.clips.insert(
        "target-motion".into(),
        AnimationClipDocument {
            name: "Target motion".into(),
            duration: 1.0,
            events: Vec::new(),
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Translation,
                source_path: vec!["target".into()],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 1.0],
                values: AnimationValues::Vector3(vec![[0.0; 3], [6.0, 0.0, 0.0]]),
            }],
        },
    );
    doc.animation.players.insert(
        "target".into(),
        AnimationPlayerDocument {
            actions: std::collections::BTreeMap::from([(
                "Target motion".into(),
                AnimationActionDocument::new("target-motion", vec!["target".into()]),
            )]),
            ..Default::default()
        },
    );
    let mut loaded = doc
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    loaded.scene.update(&Input::default(), 0.25);
    let first = Vec3::from(world(&mut loaded, "camera").translation);
    loaded.scene.update(&Input::default(), 0.25);
    assert!(
        Vec3::from(world(&mut loaded, "camera").translation)
            .abs_diff_eq(first + Vec3::new(1.5, 0.0, 0.0), 1.0e-4)
    );
    assert!(create_orbit_camera_behavior(&doc, "camera", None).is_err());
    doc.behaviors.clear();
    doc.roots.retain(|node| node != "target");
    doc.nodes[0].children.push("target".into());
    assert!(create_orbit_camera_behavior(&doc, "camera", Some("target")).is_err());
}

#[test]
fn descriptor_and_validation_provide_a_complete_portable_form() {
    let descriptor = orbit_camera_descriptor();
    descriptor.validate().unwrap();
    assert_eq!(
        descriptor.fields.len(),
        descriptor.defaults.as_object().unwrap().len()
    );
    let mut document = camera_document();
    let behavior = &mut document.behaviors[0];
    for (name, value) in [
        ("up", serde_json::json!([0.0, 0.0, 0.0])),
        ("min_distance", serde_json::json!(-1.0)),
        ("min_polar_degrees", serde_json::json!(181.0)),
        ("min_azimuth_degrees", serde_json::json!(200.0)),
        ("damping_factor", serde_json::json!(1.1)),
    ] {
        let mut invalid = behavior.clone();
        invalid.params[name] = value;
        assert!(OrbitCameraCodec.validate(&invalid).is_err(), "{name}");
    }
    assert!(
        registries()
            .behaviors
            .catalog()
            .types
            .iter()
            .any(|kind| kind.type_id == ORBIT_CAMERA_TYPE)
    );
}

#[tokio::test]
async fn orthographic_zoom_changes_projection_and_focus_loss_blocks_input() {
    let mut doc = camera_document();
    doc.nodes[0].camera = Some(
        CameraDocument::from_runtime(&myth_scene::Camera::new_orthographic(5.0, 1.0, 0.1, 100.0))
            .unwrap(),
    );
    let mut loaded = doc
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    let mut input = Input::default();
    input.inject_scroll(0.0, 2.0);
    loaded.scene.update(&input, DT);
    let camera = loaded.node("camera").unwrap();
    assert!((loaded.scene.camera(camera).unwrap().ortho_size() - 4.5125).abs() < 1.0e-5);
    let before = world(&mut loaded, "camera");
    let mut input = pointer(MouseButton::Left, Vec2::splat(100.0));
    input.inject_focus(false);
    loaded.scene.update(&input, DT);
    assert!(world(&mut loaded, "camera").abs_diff_eq(before, 1.0e-6));
    assert!(loaded.scene.drain_behavior_diagnostics().is_empty());
}
