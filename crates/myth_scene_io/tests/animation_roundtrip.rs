// Authored values and exactly representable fixture samples must round-trip exactly.
#![allow(clippy::float_cmp)]

use std::collections::BTreeMap;

use glam::{Affine3A, Vec3};
use myth_resources::Input;
use myth_scene_io::*;

fn native_clip() -> AnimationClipDocument {
    AnimationClipDocument {
        name: "Move".into(),
        duration: 1.0,
        tracks: vec![AnimationTrackDocument {
            property: AnimationProperty::Translation,
            source_path: vec!["obsolete-name".into()],
            interpolation: AnimationInterpolation::Linear,
            times: vec![0.0, 1.0],
            values: AnimationValues::Vector3(vec![[0.0, 0.0, 0.0], [0.0, 4.0, 0.0]]),
        }],
        events: vec![AnimationEventDocument {
            time: 0.25,
            name: "quarter".into(),
        }],
    }
}

fn native_scene() -> SceneDocument {
    let mut document = SceneDocument::default();
    let mut root = NodeDocument::new("root");
    root.children.push("joint".into());
    let mut joint = NodeDocument::new("joint");
    joint.name = Some("Renamed joint".into());
    document.nodes = vec![root, joint];
    document.roots.push("root".into());
    document
        .animation
        .rest_transforms
        .insert("joint".into(), TransformDocument::default());
    document
        .animation
        .clips
        .insert("move".into(), native_clip());
    document.animation.players.insert(
        "root".into(),
        AnimationPlayerDocument {
            actions: BTreeMap::from([(
                "Move".into(),
                AnimationActionDocument::new("move", vec!["joint".into()]),
            )]),
            ..AnimationPlayerDocument::default()
        },
    );
    document.animation.skeletons.insert(
        "rig".into(),
        SkeletonDocument {
            name: "Programmatic skeleton".into(),
            bones: vec!["joint".into()],
            inverse_bind_matrices: vec![glam::Mat4::IDENTITY.to_cols_array()],
            root_bone_index: 0,
        },
    );
    document.animation.skins.insert(
        "root".into(),
        SkinDocument {
            skeleton: "rig".into(),
            bind_mode: SkinBindMode::Detached,
            bind_matrix_inv: glam::Mat4::from_translation(Vec3::new(-2.0, 0.0, 0.0))
                .to_cols_array(),
        },
    );
    document
}

#[tokio::test]
async fn exact_local_affine_is_restored_after_sampling_the_authored_start_pose() {
    let mut document = native_scene();
    document
        .animation
        .players
        .get_mut("root")
        .unwrap()
        .actions
        .get_mut("Move")
        .unwrap()
        .start_time = 0.5;
    let path =
        std::env::temp_dir().join(format!("myth-scene-rig-{}.myth.json", uuid::Uuid::new_v4()));
    let mut loaded = document.instantiate(std::env::temp_dir()).await.unwrap();
    let joint = loaded.node("joint").unwrap();
    let affine =
        Affine3A::from_cols_array(&[1.0, 0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 5.0, 0.0]);
    assert!(
        loaded
            .scene
            .set_node_local_affine_override(joint, Some(affine))
    );
    loaded.save_to_file(&path).unwrap();
    drop(loaded);

    let mut reopened = SceneDocument::load_from_file(&path).await.unwrap();
    std::fs::remove_file(&path).unwrap();
    let joint = reopened.node("joint").unwrap();
    let restored = reopened.scene.node(joint).unwrap();
    assert_eq!(restored.transform.position, Vec3::new(0.0, 2.0, 0.0));
    assert_eq!(restored.transform.local_affine_override(), Some(affine));
    assert_eq!(*restored.world_matrix(), affine);
    assert_eq!(reopened.scene.rest_transforms[joint].position, Vec3::ZERO);
    let binding = &reopened.scene.skins[reopened.node("root").unwrap()];
    assert_eq!(
        reopened.scene.skeleton_pool[binding.skeleton]
            .joint_matrices
            .read()[0],
        glam::Mat4::from(binding.bind_matrix_inv * affine),
    );

    assert!(reopened.scene.set_node_local_affine_override(joint, None));
    reopened.scene.update_matrix_world();
    assert_eq!(
        *reopened.scene.node(joint).unwrap().world_matrix(),
        Affine3A::from_translation(Vec3::new(0.0, 2.0, 0.0)),
    );
}

#[tokio::test]
async fn native_clip_skin_rest_pose_and_editable_parameters_roundtrip() {
    let mut document = native_scene();
    document
        .animation
        .clips
        .insert("unused-clip".into(), native_clip());
    let mut loaded = document.instantiate(".").await.unwrap();
    let root = loaded.node("root").unwrap();
    let joint = loaded.node("joint").unwrap();
    loaded.scene.update(&Input::default(), 0.5);
    assert_eq!(
        loaded.scene.node(joint).unwrap().transform.position,
        Vec3::new(0.0, 2.0, 0.0)
    );
    let mixer = loaded.scene.animation_mixers.get_mut(root).unwrap();
    assert_eq!(mixer.events()[0].name, "quarter");
    mixer.time_scale = 0.8;
    mixer
        .action("Move")
        .unwrap()
        .set_time_scale(2.0)
        .set_weight(0.5);
    let snapshot = loaded.snapshot().unwrap();
    assert_eq!(
        snapshot.animation.clips["unused-clip"],
        document.animation.clips["unused-clip"]
    );
    assert_eq!(
        snapshot
            .nodes
            .iter()
            .find(|node| node.id == "joint")
            .unwrap()
            .transform
            .translation,
        [0.0; 3]
    );
    assert_eq!(
        snapshot.animation.players["root"].actions["Move"].start_time,
        0.0
    );
    assert_eq!(
        snapshot.animation.players["root"].actions["Move"].time_scale,
        2.0
    );
    assert_eq!(
        snapshot.animation.players["root"].actions["Move"].weight,
        0.5
    );
    assert_eq!(
        snapshot.animation.skeletons["rig"],
        document.animation.skeletons["rig"]
    );
    assert_eq!(
        snapshot.animation.skins["root"],
        document.animation.skins["root"]
    );
    let mut restored = SceneDocument::from_json(&snapshot.to_json().unwrap())
        .unwrap()
        .instantiate(".")
        .await
        .unwrap();
    assert!(
        restored.scene.animation_mixers[restored.node("root").unwrap()]
            .events()
            .is_empty()
    );
    assert_eq!(restored.snapshot().unwrap().animation, snapshot.animation);
}

#[tokio::test]
async fn paused_startup_keeps_its_pose_across_updates() {
    let mut document = native_scene();
    document.animation.clips.get_mut("move").unwrap().events[0].time = 0.5;
    let startup = document
        .animation
        .players
        .get_mut("root")
        .unwrap()
        .actions
        .get_mut("Move")
        .unwrap();
    startup.start_time = 0.5;
    startup.paused = true;
    let mut loaded = document.instantiate(".").await.unwrap();
    let joint = loaded.node("joint").unwrap();
    assert_eq!(loaded.scene.node(joint).unwrap().transform.position.y, 2.0);
    loaded.scene.update(&Input::default(), 1.0);
    assert_eq!(loaded.scene.node(joint).unwrap().transform.position.y, 2.0);
    assert!(
        loaded.scene.animation_mixers[loaded.node("root").unwrap()]
            .events()
            .is_empty()
    );
    loaded.scene.update(&Input::default(), 0.25);
    assert!(
        loaded.scene.animation_mixers[loaded.node("root").unwrap()]
            .events()
            .is_empty()
    );
    assert_eq!(
        loaded.snapshot().unwrap().animation.players["root"].actions["Move"].start_time,
        0.5
    );
}

#[tokio::test]
async fn first_capture_establishes_startup_baseline_before_once_auto_pause() {
    let mut loaded = native_scene().instantiate(".").await.unwrap();
    let root = loaded.node("root").unwrap();
    loaded.bindings.animation = AnimationDocument::default();
    loaded
        .scene
        .animation_mixers
        .get_mut(root)
        .unwrap()
        .action("Move")
        .unwrap()
        .set_loop_mode(myth_animation::LoopMode::Once);
    let first = loaded.snapshot().unwrap();
    let startup = &first.animation.players["root"].actions["Move"];
    assert!(startup.enabled);
    assert!(!startup.paused);
    assert_eq!(loaded.bindings.animation, first.animation);

    loaded.scene.update(&Input::default(), 1.5);
    assert!(
        loaded.scene.animation_mixers[root]
            .actions()
            .any(|(_, action)| action.paused)
    );
    let second = loaded.snapshot().unwrap();
    assert_eq!(&second.animation.players["root"].actions["Move"], startup);
}

#[test]
fn malformed_native_tracks_and_dangling_bindings_are_rejected() {
    let mut document = native_scene();
    document
        .animation
        .players
        .get_mut("root")
        .unwrap()
        .actions
        .get_mut("Move")
        .unwrap()
        .targets[0] = "missing".into();
    assert!(document.validate().is_err());
    let mut clip = native_clip();
    clip.tracks[0].interpolation = AnimationInterpolation::CubicSpline;
    assert!(clip.validate().is_err());
    clip.tracks[0].interpolation = AnimationInterpolation::Linear;
    clip.tracks[0].times = vec![0.5, 0.5];
    assert!(clip.validate().is_err());
}

#[test]
fn public_animation_instantiation_rejects_invalid_bindings_before_mutation() {
    let document = native_scene();
    let mut scene = myth_scene::Scene::new();
    let assets = myth_assets::AssetServer::new();
    assert!(
        document
            .animation
            .instantiate(&mut scene, &assets, &BTreeMap::new())
            .is_err()
    );
    assert!(scene.skeleton_pool.is_empty());
    assert!(scene.animation_mixers.is_empty());
}

#[cfg(feature = "gltf")]
mod gltf {
    use super::*;
    use serde_json::json;
    use std::path::{Path, PathBuf};

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path =
                std::env::temp_dir().join(format!("myth-scene-animation-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            if let (Ok(path), Ok(temp)) =
                (self.0.canonicalize(), std::env::temp_dir().canonicalize())
                && path.starts_with(&temp)
                && path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("myth-scene-animation-")
            {
                let _ = std::fs::remove_dir_all(path);
            }
        }
    }

    fn dynamic_fixture(path: &Path, morph_count: usize) {
        let mut bytes = Vec::new();
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut add = |data: Vec<u8>, component: u32, kind: &str, count: usize| {
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
            let offset = bytes.len();
            let view = views.len();
            views.push(json!({"buffer":0,"byteOffset":offset,"byteLength":data.len()}));
            bytes.extend(data);
            let index = accessors.len();
            accessors.push(
                json!({"bufferView":view,"componentType":component,"count":count,"type":kind}),
            );
            index
        };
        let floats = |data: &[f32]| {
            data.iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let position = add(
            floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            5126,
            "VEC3",
            3,
        );
        let morph = add(
            floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
            5126,
            "VEC3",
            3,
        );
        let joints = add(
            [1_u16, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
            5123,
            "VEC4",
            3,
        );
        let weights = add(
            floats(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            5126,
            "VEC4",
            3,
        );
        let inverse = add(
            floats(
                &[
                    glam::Mat4::IDENTITY.to_cols_array(),
                    glam::Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)).to_cols_array(),
                ]
                .concat(),
            ),
            5126,
            "MAT4",
            2,
        );
        let times = add(floats(&[0.0, 1.0]), 5126, "SCALAR", 2);
        let translations = add(floats(&[0.0, 1.0, 0.0, 0.0, 3.0, 0.0]), 5126, "VEC3", 2);
        let curve_values: Vec<_> = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(value, morph_count))
            .collect();
        let morph_curve = add(floats(&curve_values), 5126, "SCALAR", 6 * morph_count);
        let morph_targets = vec![json!({"POSITION":morph}); morph_count];
        let data = json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
            "buffers":[{"uri":"data.bin","byteLength":bytes.len()}],"bufferViews":views,"accessors":accessors,
            "nodes":[{"name":"Root","children":[1,2,3]}, {"name":"Bone"},
                {"name":"Bone","translation":[0,1,0]}, {"name":"Mesh","mesh":0,"skin":0,"weights":vec![0.2; morph_count]}],
            "skins":[{"name":"Rig","joints":[1,2],"skeleton":1,"inverseBindMatrices":inverse}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":position,"JOINTS_0":joints,"WEIGHTS_0":weights},"targets":morph_targets}]}],
            "animations":[{"name":"Motion","samplers":[{"input":times,"output":translations,"interpolation":"LINEAR"},
                {"input":times,"output":morph_curve,"interpolation":"CUBICSPLINE"}],
                "channels":[{"sampler":0,"target":{"node":2,"path":"translation"}},{"sampler":1,"target":{"node":3,"path":"weights"}}]}]
        });
        std::fs::write(path.join("data.bin"), bytes).unwrap();
        std::fs::write(
            path.join("dynamic.gltf"),
            serde_json::to_vec(&data).unwrap(),
        )
        .unwrap();
    }

    #[tokio::test]
    async fn animated_gltf_instances_keep_stable_bindings_and_authored_morph_defaults() {
        let fixture = Fixture::new();
        dynamic_fixture(&fixture.0, 1);
        let mut document = SceneDocument::default();
        document
            .import_gltf("dynamic.gltf", &fixture.0, "a")
            .await
            .unwrap();
        document
            .import_gltf("dynamic.gltf", &fixture.0, "b")
            .await
            .unwrap();
        for node in &mut document.nodes {
            node.name = Some("Every node renamed".into());
        }
        let startup = document
            .animation
            .players
            .get_mut("a")
            .unwrap()
            .actions
            .get_mut("Motion")
            .unwrap();
        startup.enabled = true;
        startup.start_time = 0.25;
        let mut loaded = document.instantiate(&fixture.0).await.unwrap();
        let moving = loaded.node("a/node/2").unwrap();
        let other = loaded.node("b/node/2").unwrap();
        assert_eq!(loaded.scene.node(moving).unwrap().transform.position.y, 1.5);
        assert_eq!(loaded.scene.node(other).unwrap().transform.position.y, 1.0);
        let mesh = loaded.node("a/node/3").unwrap();
        assert!((loaded.scene.morph_weights(mesh).unwrap()[0] - 0.15625).abs() < 0.0001);
        assert!(loaded.scene.skin_binding(mesh).is_some());
        loaded.scene.update(&Input::default(), 0.5);
        let snapshot = loaded.snapshot().unwrap();
        assert_eq!(snapshot.animation.morph_weights["a/node/3"], vec![0.2]);
        assert_eq!(
            snapshot
                .nodes
                .iter()
                .find(|node| node.id == "a/node/2")
                .unwrap()
                .transform
                .translation,
            [0.0, 1.0, 0.0]
        );
        let mut fresh = SceneDocument::from_json(&snapshot.to_json().unwrap())
            .unwrap()
            .instantiate(&fixture.0)
            .await
            .unwrap();
        assert_eq!(
            fresh
                .scene
                .node(fresh.node("a/node/2").unwrap())
                .unwrap()
                .transform
                .position
                .y,
            1.5
        );
        assert_eq!(fresh.snapshot().unwrap().animation, snapshot.animation);
    }

    #[tokio::test]
    async fn authored_morph_vectors_keep_more_targets_than_the_gpu_active_subset() {
        let fixture = Fixture::new();
        let count = myth_core::MAX_MORPH_TARGETS + 1;
        dynamic_fixture(&fixture.0, count);
        let mut document = SceneDocument::default();
        document
            .import_gltf("dynamic.gltf", &fixture.0, "wide")
            .await
            .unwrap();
        let startup = document
            .animation
            .players
            .get_mut("wide")
            .unwrap()
            .actions
            .get_mut("Motion")
            .unwrap();
        startup.enabled = true;
        startup.start_time = 0.5;
        let mut loaded = document.instantiate(&fixture.0).await.unwrap();
        let mesh = loaded.node("wide/node/3").unwrap();
        let sampled = loaded.scene.morph_weights(mesh).unwrap();
        assert_eq!(sampled.len(), count);
        assert!(sampled.iter().all(|weight| (*weight - 0.5).abs() < 0.0001));
        let snapshot = loaded.snapshot().unwrap();
        assert_eq!(
            snapshot.animation.morph_weights["wide/node/3"],
            vec![0.2; count]
        );
        let restored = SceneDocument::from_json(&snapshot.to_json().unwrap()).unwrap();
        assert_eq!(restored.animation, snapshot.animation);
        let mut fresh = restored.instantiate(&fixture.0).await.unwrap();
        assert_eq!(fresh.snapshot().unwrap().animation, snapshot.animation);
    }

    #[tokio::test]
    async fn empty_authored_weights_do_not_hide_nonempty_morph_geometry() {
        let fixture = Fixture::new();
        dynamic_fixture(&fixture.0, 1);
        let mut document = SceneDocument::default();
        document
            .import_gltf("dynamic.gltf", &fixture.0, "model")
            .await
            .unwrap();
        document
            .animation
            .morph_weights
            .get_mut("model/node/3")
            .unwrap()
            .clear();
        assert!(
            matches!(document.instantiate(&fixture.0).await, Err(SceneIoError::Invalid(message)) if message.contains("morph weight count"))
        );
    }
}
