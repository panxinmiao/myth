//! Animation edits preserve the installed scene and its loaded asset identities.
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::float_cmp)]

use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use glam::{Mat4, Vec4};
use myth::resources::{Attribute, Geometry, Material, Mesh, VertexFormat};
use myth_editor::animation::authoring::KeyValue;
use myth_editor::animation::authoring::create_clip_for_node;
use myth_editor::animation::authoring::upsert_key;
use myth_editor::animation::pose::PoseSession;
use myth_editor::animation::pose::pose_document;
use myth_editor::animation::runtime_sync::prepare;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
    LoadedScene, NodeDocument, SceneDocument, SkeletonDocument, SkinBindMode, SkinDocument,
    TransformDocument,
};

fn source() -> (SceneDocument, String, String, String) {
    let session = EditorSession::new(PathBuf::from(".")).unwrap();
    let target = session
        .document
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Box"))
        .unwrap()
        .id
        .clone();
    let document =
        create_clip_for_node(&session.document, &target, AnimationProperty::Translation).unwrap();
    let action = document.animation.players[&target]
        .actions
        .keys()
        .next()
        .unwrap()
        .clone();
    let clip = document.animation.players[&target].actions[&action]
        .clip
        .clone();
    let document =
        upsert_key(&document, &clip, 0, 1.0, KeyValue::Vector3([4.0, 0.0, 0.0])).unwrap();
    (document, target, action, clip)
}

async fn load(source: &SceneDocument) -> LoadedScene {
    workflow::instantiate_document(source, Path::new("."))
        .await
        .unwrap()
}

fn translation(loaded: &LoadedScene, target: &str) -> [f32; 3] {
    loaded
        .scene
        .node(loaded.bindings.nodes[target])
        .unwrap()
        .transform
        .position
        .to_array()
}

#[tokio::test]
async fn staged_pair_changes_sampling_without_reloading_materials_or_running_startup() {
    let (before, target, action, clip) = source();
    let after = upsert_key(&before, &clip, 0, 1.0, KeyValue::Vector3([8.0, 0.0, 0.0])).unwrap();
    let mut author = load(&before).await;
    let mut posed = load(&before).await;
    let mut pose = PoseSession::new(&target, &action, 1.0);
    pose.sample(&mut posed).unwrap();
    assert_eq!(translation(&posed, &target), [4.0, 0.0, 0.0]);
    let scene_id = author.scene.id();
    let nodes = author.bindings.nodes.clone();
    let mesh = author.scene.mesh(nodes[&target]).unwrap();
    let (geometry, material) = (mesh.geometry, mesh.material);
    let old_geometry = author
        .assets
        .geometries
        .get_entry_with_identity(geometry)
        .unwrap();
    let old_material = author
        .assets
        .materials
        .get_entry_with_identity(material)
        .unwrap();
    let uniform_id = old_material.0.uniform_buffer().id();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    author.scene.on_update(move |_, _, _| {
        observed.fetch_add(1, Ordering::Relaxed);
    });

    let author_update = prepare(&before, &after, &author).unwrap();
    let pose_update = prepare(&before, &after, &posed).unwrap();
    assert_eq!(author.bindings.animation, before.animation);
    assert_eq!(posed.bindings.animation, before.animation);
    assert_eq!(
        translation(&posed, &target),
        [4.0, 0.0, 0.0],
        "prepare is read-only"
    );
    author_update.install(&mut author).unwrap();
    pose_update.install(&mut posed).unwrap();
    let authored = before
        .nodes
        .iter()
        .find(|node| node.id == target)
        .unwrap()
        .transform
        .translation;
    assert_eq!(translation(&author, &target), authored);
    assert_eq!(
        translation(&posed, &target),
        authored,
        "installation does not evaluate startup actions"
    );
    pose.sample(&mut posed).unwrap();
    assert_eq!(translation(&posed, &target), [8.0, 0.0, 0.0]);
    assert_eq!(author.bindings.animation, after.animation);
    assert_eq!(posed.bindings.animation, after.animation);
    assert_eq!(author.scene.id(), scene_id);
    assert_eq!(author.bindings.nodes, nodes);
    let current_geometry = author
        .assets
        .geometries
        .get_entry_with_identity(geometry)
        .unwrap();
    let current_material = author
        .assets
        .materials
        .get_entry_with_identity(material)
        .unwrap();
    assert!(Arc::ptr_eq(&current_geometry.0, &old_geometry.0));
    assert!(Arc::ptr_eq(&current_material.0, &old_material.0));
    assert_eq!(
        (current_geometry.1, current_geometry.2),
        (old_geometry.1, old_geometry.2)
    );
    assert_eq!(
        (current_material.1, current_material.2),
        (old_material.1, old_material.2)
    );
    assert_eq!(current_material.0.uniform_buffer().id(), uniform_id);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn invalid_or_out_of_scope_updates_and_wrong_install_target_leave_runtime_unchanged() {
    let (before, target, _, clip) = source();
    let after = upsert_key(&before, &clip, 0, 1.0, KeyValue::Vector3([8.0, 0.0, 0.0])).unwrap();
    let mut author = load(&before).await;
    let mut another = load(&before).await;
    let original = pose_document(&before, &author);
    let mut invalid = after.clone();
    invalid.animation.clips.get_mut(&clip).unwrap().tracks[0].times[1] = f32::NAN;
    assert!(prepare(&before, &invalid, &author).is_err());
    let mut transform_edit = after.clone();
    transform_edit.nodes[0].transform.translation[0] += 1.0;
    assert!(prepare(&before, &transform_edit, &author).is_err());
    let mut metadata_edit = after.clone();
    metadata_edit
        .editor_metadata
        .insert("changed".into(), serde_json::json!(true));
    assert!(prepare(&before, &metadata_edit, &author).is_err());
    let mut morph_edit = after.clone();
    morph_edit
        .animation
        .morph_weights
        .insert(target.clone(), vec![0.1]);
    assert!(prepare(&before, &morph_edit, &author).is_err());
    let mut skeleton_edit = after.clone();
    skeleton_edit.animation.skeletons.insert(
        "new".into(),
        SkeletonDocument {
            name: "New skeleton".into(),
            bones: vec![target.clone()],
            inverse_bind_matrices: vec![Mat4::IDENTITY.to_cols_array()],
            root_bone_index: 0,
        },
    );
    assert!(prepare(&before, &skeleton_edit, &author).is_err());
    let mut skin_edit = after.clone();
    skin_edit.animation.skins.insert(
        target.clone(),
        SkinDocument {
            skeleton: "new".into(),
            bind_mode: SkinBindMode::Attached,
            bind_matrix_inv: Mat4::IDENTITY.to_cols_array(),
        },
    );
    assert!(prepare(&before, &skin_edit, &author).is_err());

    let prepared = prepare(&before, &after, &author).unwrap();
    assert!(prepared.install(&mut another).is_err());
    assert_eq!(pose_document(&before, &another), original);
    // Preparing the first runtime is still harmless if the second preparation
    // fails. The caller can simply drop the first staged update.
    let staged = prepare(&before, &after, &author).unwrap();
    another.bindings.nodes.remove(&target);
    assert!(prepare(&before, &after, &another).is_err());
    drop(staged);
    assert_eq!(pose_document(&before, &author), original);
    assert_eq!(author.bindings.animation, before.animation);
    prepare(&before, &after, &author)
        .unwrap()
        .install(&mut author)
        .unwrap();
    assert!(
        prepare(&before, &after, &author).is_err(),
        "stale source documents are rejected"
    );
}

#[tokio::test]
async fn rename_then_remove_last_action_and_rest_entry_do_not_leave_old_mixers() {
    let (before, target, action, _) = source();
    let mut loaded = load(&before).await;
    let mut renamed = before.clone();
    let actions = &mut renamed.animation.players.get_mut(&target).unwrap().actions;
    let mut settings = actions.remove(&action).unwrap();
    settings.paused = true;
    settings.start_time = 0.75;
    settings.time_scale = -2.0;
    settings.weight = 0.25;
    actions.insert("Renamed action".into(), settings);
    renamed
        .animation
        .rest_transforms
        .get_mut(&target)
        .unwrap()
        .translation = [9.0, 8.0, 7.0];
    let extra = renamed
        .nodes
        .iter()
        .find(|node| node.id != target)
        .unwrap()
        .id
        .clone();
    renamed
        .animation
        .rest_transforms
        .insert(extra.clone(), TransformDocument::default());
    prepare(&before, &renamed, &loaded)
        .unwrap()
        .install(&mut loaded)
        .unwrap();
    let mixer = &loaded.scene.animation_mixers[loaded.bindings.nodes[&target]];
    assert!(mixer.get_action(&action).is_none());
    let new = mixer.get_action("Renamed action").unwrap();
    assert_eq!(new.clip().name, "Renamed action");
    assert!(new.enabled && new.paused);
    assert_eq!((new.time, new.time_scale, new.weight), (0.75, -2.0, 0.25));
    assert_eq!(
        loaded.scene.rest_transforms[loaded.bindings.nodes[&target]]
            .position
            .to_array(),
        [9.0, 8.0, 7.0]
    );
    assert!(
        loaded
            .scene
            .rest_transforms
            .contains_key(loaded.bindings.nodes[&extra])
    );
    let mut pose = PoseSession::new(&target, "Renamed action", 1.0);
    pose.sample(&mut loaded).unwrap();
    assert_eq!(translation(&loaded, &target), [4.0, 0.0, 0.0]);
    let mut removed = renamed.clone();
    removed.animation.players.clear();
    removed.animation.clips.clear();
    removed.animation.rest_transforms.clear();
    prepare(&renamed, &removed, &loaded)
        .unwrap()
        .install(&mut loaded)
        .unwrap();
    assert!(loaded.scene.animation_mixers.is_empty());
    assert!(loaded.scene.rest_transforms.is_empty());
    assert_eq!(loaded.bindings.animation, removed.animation);
    assert_eq!(pose_document(&removed, &loaded), removed);
}

async fn morph_scene() -> (SceneDocument, LoadedScene) {
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("morph"));
    document.roots.push("morph".into());
    let mut loaded = load(&document).await;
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
    loaded.scene.set_mesh(loaded.bindings.nodes["morph"], mesh);
    document
        .animation
        .morph_weights
        .insert("morph".into(), vec![0.2, 0.3]);
    document.animation.clips.insert(
        "morph".into(),
        AnimationClipDocument {
            name: "Morph".into(),
            duration: 1.0,
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Weights,
                source_path: vec!["morph".into()],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0],
                values: AnimationValues::MorphWeights(vec![vec![0.5, 0.75]]),
            }],
            events: Vec::new(),
        },
    );
    let mut player = AnimationPlayerDocument::default();
    let mut action = AnimationActionDocument::new("morph", vec!["morph".into()]);
    action.enabled = false;
    player.actions.insert("Morph".into(), action);
    document.animation.players.insert("morph".into(), player);
    document
        .animation
        .instantiate(&mut loaded.scene, &loaded.assets, &loaded.bindings.nodes)
        .unwrap();
    loaded.bindings.animation = document.animation.clone();
    (document, loaded)
}

#[tokio::test]
async fn morph_keys_keep_loaded_width_and_install_neutral_before_new_pose_sampling() {
    let (before, mut loaded) = morph_scene().await;
    let mut invalid = before.clone();
    invalid.animation.clips.get_mut("morph").unwrap().tracks[0].values =
        AnimationValues::MorphWeights(vec![vec![1.0]]);
    invalid.validate().unwrap();
    assert!(
        prepare(&before, &invalid, &loaded).is_err(),
        "one-key width must match the loaded mesh, not just other keys"
    );
    assert_eq!(
        loaded
            .scene
            .morph_weights(loaded.bindings.nodes["morph"])
            .unwrap(),
        &[0.2, 0.3]
    );
    let mut after = before.clone();
    after.animation.clips.get_mut("morph").unwrap().tracks[0].values =
        AnimationValues::MorphWeights(vec![vec![0.8, 0.9]]);
    prepare(&before, &after, &loaded)
        .unwrap()
        .install(&mut loaded)
        .unwrap();
    assert_eq!(
        loaded
            .scene
            .morph_weights(loaded.bindings.nodes["morph"])
            .unwrap(),
        &[0.2, 0.3]
    );
    let mut pose = PoseSession::new("morph", "Morph", 1.0);
    pose.sample(&mut loaded).unwrap();
    assert_eq!(
        loaded
            .scene
            .morph_weights(loaded.bindings.nodes["morph"])
            .unwrap(),
        &[0.8, 0.9]
    );
    assert_eq!(
        loaded
            .scene
            .mesh(loaded.bindings.nodes["morph"])
            .unwrap()
            .morph_target_influences(),
        &[0.8, 0.9]
    );
    assert_eq!(
        loaded.bindings.animation.morph_weights,
        before.animation.morph_weights
    );
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-animation-runtime-sync-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-animation-runtime-sync-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn imported_skin_and_buffers_survive_animation_edit_when_source_file_is_unavailable() {
    let directory = Directory::new();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assets/Michelle.glb");
    let source = directory.0.join("character.glb");
    std::fs::copy(fixture, &source).unwrap();
    let session =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    let (session, mut loaded) = workflow::import(session, source.clone()).await.unwrap();
    let before = session.document;
    assert!(
        !before.animation.skins.is_empty(),
        "the real fixture must exercise skinning"
    );
    let skins: Vec<_> = loaded
        .scene
        .skins
        .iter()
        .map(|(node, skin)| (node, skin.skeleton, skin.bind_mode, skin.bind_matrix_inv))
        .collect();
    let skeletons: Vec<_> = loaded
        .scene
        .skeleton_pool
        .iter()
        .map(|(id, skeleton)| {
            (
                id,
                skeleton.id,
                skeleton.joint_matrices.id(),
                skeleton.prev_joint_matrices.id(),
            )
        })
        .collect();
    let materials: Vec<_> = loaded
        .bindings
        .assets
        .materials
        .values()
        .map(|&handle| {
            (
                handle,
                loaded
                    .assets
                    .materials
                    .get_entry_with_identity(handle)
                    .unwrap(),
            )
        })
        .collect();
    assert!(!materials.is_empty());
    std::fs::rename(&source, directory.0.join("character.offline")).unwrap();
    assert!(!source.exists());
    let mut after = before.clone();
    let (player, action) = after
        .animation
        .players
        .iter()
        .find_map(|(player, settings)| {
            settings
                .actions
                .keys()
                .next()
                .map(|name| (player.clone(), name.clone()))
        })
        .unwrap();
    let actions = &mut after.animation.players.get_mut(&player).unwrap().actions;
    let settings = actions.remove(&action).unwrap();
    actions.insert("Offline edited animation".into(), settings);
    let scene_id = loaded.scene.id();
    prepare(&before, &after, &loaded)
        .unwrap()
        .install(&mut loaded)
        .unwrap();
    assert_eq!(loaded.scene.id(), scene_id);
    for (node, key, mode, bind) in skins {
        let actual = &loaded.scene.skins[node];
        assert_eq!(actual.skeleton, key);
        assert_eq!(actual.bind_mode, mode);
        assert_eq!(actual.bind_matrix_inv, bind);
    }
    for (key, id, current, previous) in skeletons {
        let actual = &loaded.scene.skeleton_pool[key];
        assert_eq!(actual.id, id);
        assert_eq!(actual.joint_matrices.id(), current);
        assert_eq!(actual.prev_joint_matrices.id(), previous);
    }
    for (handle, (owner, version, identity)) in materials {
        let actual = loaded
            .assets
            .materials
            .get_entry_with_identity(handle)
            .unwrap();
        assert!(Arc::ptr_eq(&actual.0, &owner));
        assert_eq!((actual.1, actual.2), (version, identity));
    }
    PoseSession::new(&player, "Offline edited animation", 0.25)
        .sample(&mut loaded)
        .unwrap();
    assert_eq!(loaded.bindings.animation, after.animation);
    assert_eq!(after.animation.skins, before.animation.skins);
    assert_eq!(after.animation.skeletons, before.animation.skeletons);
}
