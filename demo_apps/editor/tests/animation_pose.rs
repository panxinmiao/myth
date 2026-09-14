//! CPU authoring-pose sampling and isolation through the editor runtime API.
#![cfg(not(target_arch = "wasm32"))]
// Exact comparisons below cover preserved authored values and requested times.
#![allow(clippy::float_cmp)]

use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use glam::{Mat4, Quat, Vec3, Vec4};
use myth::resources::{Attribute, Geometry, Material, Mesh, VertexFormat};
use myth::scene::Camera;
use myth_editor::animation::pose::PoseSession;
use myth_editor::animation::pose::pose_document;
use myth_editor::animation::pose::set_transform;
use myth_editor::animation::pose::update_pose_document;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationEventDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
    CameraDocument, LoadedScene, NodeDocument, SceneDocument, TransformDocument,
};

fn clip(property: AnimationProperty, from: [f32; 3], to: [f32; 3]) -> AnimationClipDocument {
    AnimationClipDocument {
        name: "Shared display label".into(),
        duration: 2.0,
        tracks: vec![AnimationTrackDocument {
            property,
            source_path: vec!["target".into()],
            interpolation: AnimationInterpolation::Linear,
            times: vec![0.0, 2.0],
            values: AnimationValues::Vector3(vec![from, to]),
        }],
        events: vec![AnimationEventDocument {
            time: 1.0,
            name: "middle".into(),
        }],
    }
}

fn document() -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut target = NodeDocument::new("target");
    target.transform = TransformDocument {
        translation: [10.0, 2.0, 0.0],
        rotation: Quat::from_rotation_y(0.4).to_array(),
        scale: [2.0, 3.0, 4.0],
    };
    target.children.push("camera".into());
    let mut camera = NodeDocument::new("camera");
    camera.transform.translation = [0.0, 1.0, 3.0];
    camera.camera = Some(
        CameraDocument::from_runtime(&Camera::new_perspective(45.0, 16.0 / 9.0, 0.1)).unwrap(),
    );
    let mut other = NodeDocument::new("other");
    other.transform.translation = [20.0, 0.0, 0.0];
    document
        .animation
        .rest_transforms
        .insert("other".into(), other.transform.clone());
    // A different stored rest TRS is intentional: sampling an action must not
    // replace unanimated properties of the authored pose with its rest values.
    document
        .animation
        .rest_transforms
        .insert("target".into(), TransformDocument::default());
    document.nodes = vec![target, camera, other];
    document.roots = vec!["target".into(), "other".into()];
    document.active_camera = Some("camera".into());
    document.animation.clips.insert(
        "move".into(),
        clip(AnimationProperty::Translation, [0.0; 3], [4.0, 0.0, 0.0]),
    );
    document.animation.clips.insert(
        "scale".into(),
        clip(AnimationProperty::Scale, [1.0; 3], [3.0; 3]),
    );
    document.animation.clips.insert(
        "other-move".into(),
        clip(AnimationProperty::Translation, [100.0; 3], [200.0; 3]),
    );
    let mut player = AnimationPlayerDocument {
        enabled: false,
        time_scale: 0.0,
        ..AnimationPlayerDocument::default()
    };
    let mut action = AnimationActionDocument::new("move", vec!["target".into()]);
    action.enabled = false;
    action.paused = true;
    action.time_scale = 0.0;
    action.weight = 0.0;
    player.actions.insert("Move".into(), action);
    player.actions.insert(
        "Scale".into(),
        AnimationActionDocument::new("scale", vec!["target".into()]),
    );
    document.animation.players.insert("target".into(), player);
    let mut other = AnimationPlayerDocument {
        time_scale: 3.0,
        ..AnimationPlayerDocument::default()
    };
    let mut other_action = AnimationActionDocument::new("other-move", vec!["other".into()]);
    other_action.start_time = 1.0;
    other.actions.insert("Other".into(), other_action);
    document.animation.players.insert("other".into(), other);
    document.validate().unwrap();
    document
}

async fn load(document: &SceneDocument) -> LoadedScene {
    workflow::instantiate_document(document, Path::new("."))
        .await
        .unwrap()
}

fn local(loaded: &LoadedScene, id: &str) -> TransformDocument {
    TransformDocument::from_runtime(
        &loaded
            .scene
            .node(loaded.bindings.nodes[id])
            .unwrap()
            .transform,
    )
    .unwrap()
}

#[tokio::test]
async fn exact_end_and_future_cursor_sample_without_changing_authored_defaults() {
    let source = document();
    let original = source.clone();
    let author = load(&source).await;
    let mut isolated = load(&source).await;
    let mut pose = PoseSession::new("target", "Move", 0.0);
    for time in [0.5, 2.0, 4.0, 0.0] {
        pose.time = time;
        pose.sample(&mut isolated).unwrap();
        assert_eq!(pose.time, time, "recording can extend beyond the clip end");
        let sampled = local(&isolated, "target");
        assert!((sampled.translation[0] - time.min(2.0) * 2.0).abs() < 1.0e-6);
        assert_eq!(sampled.rotation, source.nodes[0].transform.rotation);
        assert_eq!(sampled.scale, source.nodes[0].transform.scale);
        assert_eq!(local(&author, "target"), source.nodes[0].transform);
        assert_eq!(local(&isolated, "other"), source.nodes[2].transform);
        let mixer = &isolated.scene.animation_mixers[isolated.bindings.nodes["target"]];
        let action = mixer.get_action("Move").unwrap();
        assert!(mixer.enabled && action.enabled && action.paused);
        assert_eq!(action.weight, 1.0);
        assert_eq!(action.time, time.min(2.0));
        assert!(!mixer.get_action("Scale").unwrap().enabled);
        assert_eq!(isolated.bindings.animation, original.animation);
    }
    assert_eq!(source, original);
    assert_eq!(pose_document(&source, &author), source);
}

#[tokio::test]
async fn transport_only_samples_selected_action_and_never_invokes_logic_or_events() {
    let source = document();
    let mut loaded = load(&source).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    loaded.scene.on_update(move |scene, _, _| {
        observed.fetch_add(1, Ordering::Relaxed);
        scene.active_camera = None;
    });
    let mut pose = PoseSession::new("target", "Move", 1.75);
    pose.sample(&mut loaded).unwrap();
    pose.playing = true;
    pose.advance(&mut loaded, 0.5).unwrap();
    assert_eq!(pose.time, 0.25);
    assert_eq!(local(&loaded, "target").translation, [0.5, 0.0, 0.0]);
    assert_eq!(local(&loaded, "other"), source.nodes[2].transform);
    let other = &loaded.scene.animation_mixers[loaded.bindings.nodes["other"]];
    assert!(!other.enabled);
    assert!(!other.get_action("Other").unwrap().enabled);
    pose.advance(&mut loaded, 1.0).unwrap();
    assert_eq!(pose.time, 1.25);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        loaded.scene.active_camera,
        Some(loaded.bindings.nodes["camera"])
    );
    assert!(
        loaded
            .scene
            .animation_mixers
            .values()
            .all(|mixer| mixer.events().is_empty())
    );
    assert_eq!(loaded.bindings.animation, source.animation);
}

#[tokio::test]
async fn switching_actions_or_players_restores_properties_from_the_authored_pose() {
    let source = document();
    let mut loaded = load(&source).await;
    let mut pose = PoseSession::new("target", "Move", 1.0);
    pose.sample(&mut loaded).unwrap();
    pose.action = "Scale".into();
    pose.sample(&mut loaded).unwrap();
    let scaled = local(&loaded, "target");
    assert_eq!(scaled.translation, source.nodes[0].transform.translation);
    assert_eq!(scaled.rotation, source.nodes[0].transform.rotation);
    assert_eq!(scaled.scale, [2.0; 3]);
    pose.player = "other".into();
    pose.action = "Other".into();
    pose.sample(&mut loaded).unwrap();
    assert_eq!(local(&loaded, "target"), source.nodes[0].transform);
    assert_eq!(local(&loaded, "other").translation, [150.0; 3]);
    assert!(!loaded.scene.animation_mixers[loaded.bindings.nodes["target"]].enabled);
}

#[tokio::test]
async fn sampled_camera_parent_and_manual_pose_edit_refresh_world_without_changing_rest() {
    let source = document();
    let mut loaded = load(&source).await;
    let mut pose = PoseSession::new("target", "Move", 1.0);
    pose.sample(&mut loaded).unwrap();
    let transient = pose_document(&source, &loaded);
    let parent = &transient.nodes[0].transform;
    let child = &transient.nodes[1].transform;
    let world = |trs: &TransformDocument| {
        Mat4::from_scale_rotation_translation(
            Vec3::from_array(trs.scale),
            Quat::from_array(trs.rotation),
            Vec3::from_array(trs.translation),
        )
    };
    let camera = loaded.bindings.nodes["camera"];
    let expected = world(parent) * world(child);
    assert!(
        Mat4::from(loaded.scene.world_transform(camera).unwrap()).abs_diff_eq(expected, 1.0e-5)
    );
    assert_eq!(transient.animation, source.animation);
    assert_eq!(transient.nodes[1].camera, source.nodes[1].camera);
    let mut edited = parent.clone();
    edited.translation = [7.0, 8.0, 9.0];
    set_transform(&mut loaded, "target", &edited).unwrap();
    assert_eq!(local(&loaded, "target"), edited);
    let expected = world(&edited) * world(child);
    assert!(
        Mat4::from(loaded.scene.world_transform(camera).unwrap()).abs_diff_eq(expected, 1.0e-5)
    );
    pose.advance(&mut loaded, 1.0).unwrap();
    assert_eq!(
        local(&loaded, "target"),
        edited,
        "paused transport preserves a pending pose edit"
    );
    assert_eq!(loaded.bindings.animation, source.animation);
    let rest = &loaded.scene.rest_transforms[loaded.bindings.nodes["target"]];
    assert_eq!(
        TransformDocument::from_runtime(rest).unwrap(),
        source.animation.rest_transforms["target"]
    );
}

async fn morph_scene() -> (SceneDocument, LoadedScene) {
    let mut source = document();
    let mut loaded = load(&source).await;
    // Attach a tiny CPU-authored Morph mesh before installing the extended
    // animation. No files, import fixtures, or GPU are required for this path.
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(
            &[[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            VertexFormat::Float32x3,
        ),
    );
    geometry.set_indices(&[0, 1, 2]);
    geometry
        .set_morph_storage_data(2, 3, Some(vec![0.1; 18]), None, None)
        .unwrap();
    geometry.compute_bounding_volume();
    let geometry = loaded.assets.geometries.add(geometry);
    let material = loaded.assets.materials.add(Material::new_unlit(Vec4::ONE));
    let mut mesh = Mesh::new(geometry, material);
    mesh.init_morph_targets(2, 3);
    loaded.scene.set_mesh(loaded.bindings.nodes["target"], mesh);
    source
        .animation
        .morph_weights
        .insert("target".into(), vec![0.2, 0.4]);
    source
        .animation
        .clips
        .get_mut("move")
        .unwrap()
        .tracks
        .push(AnimationTrackDocument {
            property: AnimationProperty::Weights,
            source_path: vec!["target".into()],
            interpolation: AnimationInterpolation::Linear,
            times: vec![0.0, 2.0],
            values: AnimationValues::MorphWeights(vec![vec![0.0, 0.5], vec![1.0, 1.0]]),
        });
    source
        .animation
        .players
        .get_mut("target")
        .unwrap()
        .actions
        .get_mut("Move")
        .unwrap()
        .targets
        .push("target".into());
    source
        .animation
        .instantiate(&mut loaded.scene, &loaded.assets, &loaded.bindings.nodes)
        .unwrap();
    for node in &source.nodes {
        set_transform(&mut loaded, &node.id, &node.transform).unwrap();
    }
    loaded.bindings.animation = source.animation.clone();
    (source, loaded)
}

#[tokio::test]
async fn morph_samples_reach_mesh_and_transient_document_then_restore_on_action_switch() {
    let (source, mut loaded) = morph_scene().await;
    let mut pose = PoseSession::new("target", "Move", 1.0);
    pose.sample(&mut loaded).unwrap();
    let target = loaded.bindings.nodes["target"];
    assert_eq!(loaded.scene.morph_weights(target).unwrap(), &[0.5, 0.75]);
    assert_eq!(
        loaded.scene.mesh(target).unwrap().morph_target_influences(),
        &[0.5, 0.75]
    );
    let transient = pose_document(&source, &loaded);
    assert_eq!(transient.animation.morph_weights["target"], [0.5, 0.75]);
    assert_eq!(source.animation.morph_weights["target"], [0.2, 0.4]);
    assert_eq!(
        transient.animation.rest_transforms,
        source.animation.rest_transforms
    );
    assert_eq!(transient.animation.clips, source.animation.clips);
    pose.action = "Scale".into();
    pose.sample(&mut loaded).unwrap();
    assert_eq!(loaded.scene.morph_weights(target).unwrap(), &[0.2, 0.4]);
    assert_eq!(
        loaded.scene.mesh(target).unwrap().morph_target_influences(),
        &[0.2, 0.4]
    );
    assert_eq!(loaded.bindings.animation, source.animation);
}

#[tokio::test]
async fn invalid_time_or_pose_is_transactional_and_does_not_disable_existing_players() {
    let source = document();
    let mut loaded = load(&source).await;
    let before = pose_document(&source, &loaded);
    for time in [f32::NAN, f32::INFINITY, -0.1] {
        let mut pose = PoseSession::new("target", "Move", time);
        assert!(pose.sample(&mut loaded).is_err());
        assert!(loaded.scene.animation_mixers[loaded.bindings.nodes["other"]].enabled);
        assert_eq!(pose_document(&source, &loaded), before);
    }
    let mut missing = PoseSession::new("target", "missing", 0.0);
    assert!(missing.sample(&mut loaded).is_err());
    missing.player = "missing".into();
    assert!(missing.sample(&mut loaded).is_err());
    let mut invalid = source.nodes[0].transform.clone();
    invalid.translation[0] = f32::NAN;
    assert!(set_transform(&mut loaded, "target", &invalid).is_err());
    invalid.translation[0] = 0.0;
    invalid.rotation = [0.0; 4];
    assert!(set_transform(&mut loaded, "target", &invalid).is_err());
    assert!(set_transform(&mut loaded, "missing", &source.nodes[0].transform).is_err());
    let mut pose = PoseSession::new("target", "Move", 0.0);
    pose.playing = true;
    assert!(pose.advance(&mut loaded, f32::NAN).is_err());
    assert_eq!(pose.time, 0.0);
    assert_eq!(pose_document(&source, &loaded), before);
    assert!(loaded.scene.animation_mixers[loaded.bindings.nodes["other"]].enabled);
}

#[tokio::test]
async fn reusing_session_with_a_rebuilt_runtime_refreshes_its_authored_baseline() {
    let source = document();
    let mut first = load(&source).await;
    let mut pose = PoseSession::new("target", "Move", 1.0);
    pose.sample(&mut first).unwrap();
    let mut changed = source.clone();
    changed.nodes[0].transform.scale = [7.0, 8.0, 9.0];
    let mut replacement = load(&changed).await;
    assert_ne!(first.scene.id(), replacement.scene.id());
    pose.sample(&mut replacement).unwrap();
    assert_eq!(local(&replacement, "target").scale, [7.0, 8.0, 9.0]);
    assert_eq!(
        local(&first, "target").scale,
        source.nodes[0].transform.scale
    );
    assert_eq!(replacement.bindings.animation, changed.animation);
}

#[tokio::test]
async fn cached_pose_refresh_retains_clip_storage_and_reuses_morph_vectors() {
    let (source, mut loaded) = morph_scene().await;
    let mut cache = source.clone();
    let key_storage = cache.animation.clips["move"].tracks[0].times.as_ptr();
    let morph_storage = cache.animation.morph_weights["target"].as_ptr();
    let mut pose = PoseSession::new("target", "Move", 0.5);
    for time in [0.5, 1.0, 1.5] {
        pose.time = time;
        pose.sample(&mut loaded).unwrap();
        update_pose_document(&mut cache, &loaded);
        assert_eq!(cache, pose_document(&source, &loaded));
        assert_eq!(
            cache.animation.clips["move"].tracks[0].times.as_ptr(),
            key_storage
        );
        assert_eq!(
            cache.animation.morph_weights["target"].as_ptr(),
            morph_storage
        );
        assert_eq!(
            cache.animation.rest_transforms,
            source.animation.rest_transforms
        );
        assert_eq!(cache.animation.players, source.animation.players);
    }
}
