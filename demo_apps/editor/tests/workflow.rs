//! Editor authoring, preview isolation and file workflows without a GPU device.
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::float_cmp)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use myth::prelude::{Geometry, Vec3};
use myth::resources::Input;
use myth::scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
    AssetDocument, GeometryDocument, MaterialDocument, SceneDocument, TextureColorSpace,
    TextureDocument,
};
use myth_editor::scene::runtime_sync;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_editor::scene::workflow::instantiate_document;

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-editor-workflow-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn child(&self, name: &str) -> PathBuf {
        let path = self.0.join(name);
        std::fs::create_dir(&path).unwrap();
        path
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
                .starts_with("myth-editor-workflow-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn edit_duplicate_undo_save_and_reopen_preserves_authored_values_and_sharing() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let cube = session.selected.clone().unwrap();
    let initial = instantiate_document(&session.document, &session.asset_base)
        .await
        .unwrap();
    assert_eq!(
        initial
            .scene
            .node(initial.node(&cube).unwrap())
            .unwrap()
            .transform
            .position,
        Vec3::from_array(
            session
                .document
                .nodes
                .iter()
                .find(|node| node.id == cube)
                .unwrap()
                .transform
                .translation
        )
    );
    drop(initial);

    let copied = session.duplicate_selected().unwrap().unwrap();
    let material_id = session
        .document
        .nodes
        .iter()
        .find(|node| node.id == copied)
        .unwrap()
        .mesh
        .as_ref()
        .unwrap()
        .material
        .clone();
    session.begin_edit();
    session
        .document
        .nodes
        .iter_mut()
        .find(|node| node.id == copied)
        .unwrap()
        .transform
        .translation = [2.0, 3.0, 4.0];
    let AssetDocument::Material(MaterialDocument::Physical(material)) =
        session.document.assets.get_mut(&material_id).unwrap()
    else {
        panic!("starter physical material")
    };
    material.data.parameters.roughness = 0.25;
    session
        .commit_edit("Move and tune shared material")
        .unwrap();
    let authored = session.document.clone();
    assert!(session.undo());
    assert_ne!(session.document, authored);
    assert!(session.redo());
    assert_eq!(session.document, authored);

    let mut edited = instantiate_document(&session.document, &session.asset_base)
        .await
        .unwrap();
    let path = directory.0.join("edited.myth-scene.json");
    edited.save_to_file(&path).unwrap();
    let saved = SceneDocument::read_from_file(&path).unwrap();
    session
        .mark_saved(path.clone(), saved.clone(), directory.0.clone())
        .unwrap();
    assert!(!session.is_dirty());
    drop(edited);

    let mut reopened = SceneDocument::load_from_file(&path).await.unwrap();
    let original_handle = reopened.node(&cube).unwrap();
    let copy_handle = reopened.node(&copied).unwrap();
    assert_eq!(
        reopened.scene.node(copy_handle).unwrap().transform.position,
        Vec3::new(2.0, 3.0, 4.0)
    );
    assert_eq!(
        reopened.scene.meshes[original_handle].geometry,
        reopened.scene.meshes[copy_handle].geometry
    );
    assert_eq!(
        reopened.scene.meshes[original_handle].material,
        reopened.scene.meshes[copy_handle].material
    );
    let material = reopened
        .assets
        .materials
        .get(reopened.scene.meshes[copy_handle].material)
        .unwrap();
    assert_eq!(material.as_physical().unwrap().uniforms().roughness, 0.25);
    assert_eq!(reopened.snapshot().unwrap(), saved);
    assert!(session.undo());
    assert!(session.is_dirty());
    assert!(session.redo());
    assert!(!session.is_dirty());
}

#[tokio::test]
async fn play_copy_advances_animation_without_mutating_edit_scene_or_document() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let animated = session.selected.clone().unwrap();
    let node = session
        .document
        .nodes
        .iter_mut()
        .find(|node| node.id == animated)
        .unwrap();
    node.transform.translation = [0.0, 1.0, 0.0];
    let material_id = node.mesh.as_ref().unwrap().material.clone();
    session
        .document
        .animation
        .rest_transforms
        .insert(animated.clone(), node.transform.clone());
    session.document.animation.clips.insert(
        "move".into(),
        AnimationClipDocument {
            name: "Preview movement".into(),
            duration: 1.0,
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Translation,
                source_path: vec![],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 1.0],
                values: AnimationValues::Vector3(vec![[0.0, 1.0, 0.0], [4.0, 1.0, 0.0]]),
            }],
            events: vec![],
        },
    );
    session.document.animation.players.insert(
        animated.clone(),
        AnimationPlayerDocument {
            actions: BTreeMap::from([(
                "Move".into(),
                AnimationActionDocument {
                    start_time: 0.25,
                    ..AnimationActionDocument::new("move", vec![animated.clone()])
                },
            )]),
            ..AnimationPlayerDocument::default()
        },
    );
    let authored = session.document.clone();
    let mut editing = instantiate_document(&session.document, &session.asset_base)
        .await
        .unwrap();
    let edit_before = editing.snapshot().unwrap();
    let mut playing =
        myth_editor::scene::workflow::instantiate_preview(&session.document, &session.asset_base)
            .await
            .unwrap();
    let play_node = playing.node(&animated).unwrap();
    assert_eq!(
        playing.scene.node(play_node).unwrap().transform.position,
        Vec3::new(1.0, 1.0, 0.0)
    );
    assert_eq!(
        editing
            .scene
            .node(editing.node(&animated).unwrap())
            .unwrap()
            .transform
            .position,
        Vec3::new(0.0, 1.0, 0.0)
    );
    playing.scene.update(&Input::default(), 0.5);
    assert_eq!(
        playing.scene.node(play_node).unwrap().transform.position,
        Vec3::new(3.0, 1.0, 0.0)
    );
    playing
        .assets
        .materials
        .get(playing.bindings.assets.materials[&material_id])
        .unwrap()
        .as_physical()
        .unwrap()
        .set_roughness(0.1);
    assert_eq!(
        editing
            .scene
            .node(editing.node(&animated).unwrap())
            .unwrap()
            .transform
            .position,
        Vec3::new(0.0, 1.0, 0.0)
    );
    assert_eq!(editing.snapshot().unwrap(), edit_before);
    assert_eq!(session.document, authored);
    drop(playing);
    assert_eq!(editing.snapshot().unwrap(), edit_before);
    assert!(!session.can_undo());
}

fn geometry_uri(document: &SceneDocument, id: &str) -> String {
    match &document.assets[id] {
        AssetDocument::Geometry(GeometryDocument::Native { uri, .. }) => uri.clone(),
        _ => panic!("saved CPU geometry should have a native source"),
    }
}

#[tokio::test]
async fn save_as_copies_native_resources_references_external_files_and_keeps_undo_loadable() {
    let directory = Directory::new();
    let original = directory.child("original");
    let destination = directory.child("destination");
    let image_path = original.join("external.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([40, 80, 160, 255]))
        .save(&image_path)
        .unwrap();
    let source_bytes = std::fs::read(&image_path).unwrap();
    let mut starter = EditorSession::new(original.clone()).unwrap();
    let cube = starter.selected.clone().unwrap();
    let geometry_id = starter
        .document
        .nodes
        .iter()
        .find(|node| node.id == cube)
        .unwrap()
        .mesh
        .as_ref()
        .unwrap()
        .geometry
        .clone();
    starter.document.assets.insert(
        "external-image".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "external.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    let mut loaded = instantiate_document(&starter.document, &original)
        .await
        .unwrap();
    loaded
        .assets
        .geometries
        .update(
            loaded.bindings.assets.geometries[&geometry_id],
            Geometry::new_box(2.0, 1.0, 1.0),
        )
        .unwrap();
    let original_path = original.join("original.myth-scene.json");
    loaded.save_to_file(&original_path).unwrap();
    let original_document = SceneDocument::read_from_file(&original_path).unwrap();
    let original_uri = geometry_uri(&original_document, &geometry_id);
    let mut session =
        EditorSession::from_document(original_document, original.clone(), Some(original_path))
            .unwrap();
    let mut edited_document = session.document.clone();
    edited_document
        .nodes
        .iter_mut()
        .find(|node| node.id == cube)
        .unwrap()
        .transform
        .translation = [3.0, 0.5, 0.0];
    session.apply_document("Move", edited_document).unwrap();
    let mut edited = instantiate_document(&session.document, &original)
        .await
        .unwrap();
    let destination_path = destination.join("copy.myth-scene.json");
    edited.save_to_file(&destination_path).unwrap();
    let saved = SceneDocument::read_from_file(&destination_path).unwrap();
    let new_uri = geometry_uri(&saved, &geometry_id);
    assert!(Path::new(&new_uri).starts_with("copy.myth-scene.json.assets"));
    assert_eq!(
        std::fs::read(destination.join(&new_uri)).unwrap(),
        std::fs::read(original.join(&original_uri)).unwrap()
    );
    let AssetDocument::Texture(TextureDocument::Image { uri, .. }) =
        &saved.assets["external-image"]
    else {
        panic!("external image remains referenced")
    };
    assert_eq!(uri, "../original/external.png");
    assert_eq!(std::fs::read(&image_path).unwrap(), source_bytes);
    session
        .mark_saved(destination_path.clone(), saved, destination.clone())
        .unwrap();
    assert!(!session.is_dirty());

    assert!(session.undo());
    assert!(session.is_dirty());
    let undone = instantiate_document(&session.document, &session.asset_base)
        .await
        .unwrap();
    assert_eq!(
        undone
            .scene
            .node(undone.node(&cube).unwrap())
            .unwrap()
            .transform
            .position,
        Vec3::new(-1.2, 0.5, 0.0)
    );
    assert!(session.redo());
    assert!(!session.is_dirty());
    assert_eq!(geometry_uri(&session.document, &geometry_id), new_uri);
    drop(edited);
    drop(loaded);
    let reopened = SceneDocument::load_from_file(&destination_path)
        .await
        .unwrap();
    assert_eq!(
        reopened
            .scene
            .node(reopened.node(&cube).unwrap())
            .unwrap()
            .transform
            .position,
        Vec3::new(3.0, 0.5, 0.0)
    );
}

#[tokio::test]
async fn workflow_save_as_then_hot_edit_preserves_runtime_resource_base() {
    let directory = Directory::new();
    let original = directory.child("original");
    let destination = directory.child("destination");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([20, 40, 80, 255]))
        .save(original.join("source.png"))
        .unwrap();
    let mut starter = EditorSession::new(original.clone()).unwrap();
    let cube = starter.selected.clone().unwrap();
    let geometry_id = starter
        .document
        .nodes
        .iter()
        .find(|node| node.id == cube)
        .unwrap()
        .mesh
        .as_ref()
        .unwrap()
        .geometry
        .clone();
    starter.document.assets.insert(
        "image".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "source.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    let mut authored = instantiate_document(&starter.document, &original)
        .await
        .unwrap();
    authored
        .assets
        .geometries
        .update(
            authored.bindings.assets.geometries[&geometry_id],
            Geometry::new_box(2.0, 1.0, 1.0),
        )
        .unwrap();
    let original_path = original.join("authored.myth-scene.json");
    authored.save_to_file(&original_path).unwrap();
    let document = SceneDocument::read_from_file(&original_path).unwrap();
    let session =
        EditorSession::from_document(document, original.clone(), Some(original_path)).unwrap();
    let destination_path = destination.join("copy.myth-scene.json");
    let (mut session, mut loaded) = workflow::save(session, destination_path.clone())
        .await
        .unwrap();
    assert!(!session.is_dirty());
    assert_eq!(session.path.as_ref(), Some(&destination_path));
    assert_eq!(session.asset_base, destination);
    assert_eq!(
        loaded.asset_base().canonicalize().unwrap(),
        original.canonicalize().unwrap()
    );
    let AssetDocument::Texture(TextureDocument::Image { uri, .. }) =
        &session.document.assets["image"]
    else {
        panic!("external image should retain its source");
    };
    assert_eq!(uri, "../original/source.png");
    assert!(
        Path::new(&geometry_uri(&session.document, &geometry_id))
            .starts_with("copy.myth-scene.json.assets")
    );

    let bindings_before = loaded.bindings.asset_documents.clone();
    let before = session.document.clone();
    let mut changed = before.clone();
    changed
        .nodes
        .iter_mut()
        .find(|node| node.id == cube)
        .unwrap()
        .transform
        .translation = [5.0, 2.0, 1.0];
    session
        .apply_document("Move after Save As", changed)
        .unwrap();
    runtime_sync::patch(&mut loaded, &before, &session.document).unwrap();
    assert!(session.is_dirty());
    assert_eq!(loaded.bindings.asset_documents, bindings_before);
    let snapshot = loaded.snapshot().unwrap();
    let rebuilt = instantiate_document(&snapshot, loaded.asset_base())
        .await
        .unwrap();
    assert_eq!(
        rebuilt
            .scene
            .node(rebuilt.node(&cube).unwrap())
            .unwrap()
            .transform
            .position,
        Vec3::new(5.0, 2.0, 1.0)
    );
    assert_eq!(rebuilt.bindings.assets.textures.len(), 1);
    assert!(
        rebuilt
            .bindings
            .assets
            .geometries
            .contains_key(&geometry_id)
    );
}

#[tokio::test]
async fn workflow_open_failure_leaves_the_callers_edited_scene_available() {
    let directory = Directory::new();
    let starter = EditorSession::new(directory.0.clone()).unwrap();
    let path = directory.0.join("active.myth-scene.json");
    let (mut session, mut loaded) = workflow::save(starter, path.clone()).await.unwrap();
    let before = session.document.clone();
    let mut changed = before.clone();
    changed.nodes[0].name = Some("Unsaved rename".into());
    session.apply_document("Rename", changed).unwrap();
    runtime_sync::patch(&mut loaded, &before, &session.document).unwrap();
    let authored_before = session.document.clone();
    let runtime_before = loaded.snapshot().unwrap();
    let runtime_id = loaded.scene.id();
    let bindings_before = loaded.bindings.asset_documents.clone();

    let invalid_path = directory.0.join("invalid.myth-scene.json");
    std::fs::write(&invalid_path, "{ broken JSON").unwrap();
    assert!(workflow::open(invalid_path).await.is_err());
    let mut missing_source = SceneDocument::new();
    missing_source.assets.insert(
        "missing".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "does-not-exist.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    let missing_path = directory.0.join("missing-source.myth-scene.json");
    missing_source.save_to_file(&missing_path).unwrap();
    assert!(workflow::open(missing_path).await.is_err());

    assert_eq!(session.document, authored_before);
    assert_eq!(session.path.as_ref(), Some(&path));
    assert!(session.is_dirty());
    assert_eq!(session.undo_label(), Some("Rename"));
    assert_eq!(loaded.scene.id(), runtime_id);
    assert_eq!(loaded.bindings.asset_documents, bindings_before);
    assert_eq!(loaded.snapshot().unwrap(), runtime_before);
    let (saved, _) = workflow::save(session, path).await.unwrap();
    assert!(!saved.is_dirty());
    assert_eq!(
        saved.document.nodes[0].name.as_deref(),
        Some("Unsaved rename")
    );
}
