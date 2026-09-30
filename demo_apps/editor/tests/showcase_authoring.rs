//! Code-only showcase recipes preserve their original component bindings.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use myth::prelude::{Camera, Quat, Vec3};
use myth_editor::demo_support::showcase_authoring::{self, ComponentKind};
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AssetDocument, CameraDocument, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument,
    SceneDocument,
};
use showcase::editor_support::{lantern as sequence, prism as optics};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-component-authoring-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn session(&self, document: SceneDocument) -> EditorSession {
        EditorSession::from_document(document, self.0.clone(), None).unwrap()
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
                .starts_with("myth-component-authoring-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn authored() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.settings.environment.ambient = [0.02, 0.08, 0.04];
    document.assets.insert(
        "shape".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    document.assets.insert(
        "existing-material".into(),
        AssetDocument::Material(MaterialDocument::physical([0.2, 0.4, 0.6, 1.0], 0.6, 0.0)),
    );
    let mut camera = NodeDocument::new("my-camera");
    camera.camera = Some(
        CameraDocument::from_runtime(&Camera::new_perspective(52.0, 16.0 / 9.0, 0.1)).unwrap(),
    );
    document.nodes.push(camera);
    document.roots.push("my-camera".into());
    document.active_camera = Some("my-camera".into());
    document
}

fn add_mesh(document: &mut SceneDocument, parent: &str, name: &str) {
    let mut node = NodeDocument::new(format!("{parent}/{name}"));
    node.name = Some(name.into());
    node.mesh = Some(MeshDocument::new("shape", "existing-material"));
    document
        .nodes
        .iter_mut()
        .find(|node| node.id == parent)
        .unwrap()
        .children
        .push(node.id.clone());
    document.nodes.push(node);
}

fn add_prism(document: &mut SceneDocument, root: &str) {
    document.nodes.push(NodeDocument::new(root));
    document.roots.push(root.into());
    for name in ["Glass_Clear", "Glass_Violet", "Glass_Amber"] {
        add_mesh(document, root, name);
    }
}

fn add_lantern(document: &mut SceneDocument, root: &str) {
    let mut group = NodeDocument::new(root);
    group.transform.translation = [2.0, 1.0, -3.0];
    group.transform.rotation = Quat::from_rotation_y(0.3).to_array();
    group.transform.scale = [1.5; 3];
    document.nodes.push(group);
    document.roots.push(root.into());
    for index in 0..sequence::LIGHT_COUNT {
        let name = format!("LampAnchor_{index:02}");
        let mut anchor = NodeDocument::new(format!("{root}/{name}"));
        anchor.name = Some(name);
        anchor.transform.translation = [(index % 7) as f32, 2.0, (index / 7) as f32];
        document
            .nodes
            .iter_mut()
            .find(|node| node.id == root)
            .unwrap()
            .children
            .push(anchor.id.clone());
        document.nodes.push(anchor);
        add_mesh(document, root, &format!("LampLens_{index:02}"));
    }
    add_mesh(document, root, "Architecture | Stage | blue-black seamless");
}

#[tokio::test]
async fn prism_component_tool_creates_optical_materials_without_replacing_authored_scene() {
    let directory = Directory::new();
    let mut original = authored();
    add_prism(&mut original, "folio");
    add_prism(&mut original, "unrelated-folio");
    let (mut session, _) = Box::pin(showcase_authoring::add_components(
        directory.session(original.clone()),
        "folio",
        ComponentKind::PrismOptics,
    ))
    .await
    .unwrap();
    assert_eq!(session.document.settings, original.settings);
    assert_eq!(session.document.active_camera, original.active_camera);
    assert_eq!(session.document.nodes.len(), original.nodes.len());
    assert_eq!(session.document.assets.len(), original.assets.len() + 6);
    let behavior = &session.document.behaviors[0];
    assert_eq!(behavior.type_id, optics::TYPE_ID);
    assert_eq!(behavior.node_refs.len(), 3);
    assert_eq!(behavior.asset_refs.len(), 6);
    let amber_id = &behavior.asset_refs["amber_on"].asset;
    let AssetDocument::Material(MaterialDocument::Physical(amber)) =
        &session.document.assets[amber_id]
    else {
        panic!("physical glass")
    };
    assert_eq!(amber.data.parameters.ior, 1.65);
    assert_eq!(amber.data.parameters.dispersion, 2.5);
    assert_eq!(amber.data.parameters.transmission, 1.0);
    for node in &session.document.nodes {
        if node.id.starts_with("unrelated-folio/") {
            assert_eq!(
                Some(node),
                original.nodes.iter().find(|old| old.id == node.id)
            );
        }
    }
    assert!(session.undo());
    assert_eq!(session.document, original);
    assert!(session.redo());
    let before = session.document.clone();
    assert!(
        Box::pin(showcase_authoring::add_components(
            session.clone(),
            "folio",
            ComponentKind::PrismOptics
        ))
        .await
        .is_err()
    );
    assert_eq!(session.document, before);
    let (independent, _) = Box::pin(showcase_authoring::add_components(
        session,
        "unrelated-folio",
        ComponentKind::PrismOptics,
    ))
    .await
    .unwrap();
    assert_eq!(independent.document.behaviors.len(), 2);
    assert_ne!(
        independent.document.behaviors[0].asset_refs,
        independent.document.behaviors[1].asset_refs
    );
}

#[tokio::test]
async fn lantern_component_tool_binds_editable_lights_to_locators_and_roundtrips() {
    let directory = Directory::new();
    let mut original = authored();
    add_lantern(&mut original, "court");
    let (mut session, loaded) = Box::pin(showcase_authoring::add_components(
        directory.session(original.clone()),
        "court",
        ComponentKind::LanternLighting,
    ))
    .await
    .unwrap();
    assert_eq!(session.document.settings, original.settings);
    assert_eq!(session.document.active_camera, original.active_camera);
    assert_eq!(session.document.nodes.len(), original.nodes.len() + 28);
    assert_eq!(session.document.assets.len(), original.assets.len() + 24);
    let behavior = session.document.behaviors[0].clone();
    assert_eq!(behavior.type_id, sequence::TYPE_ID);
    assert_eq!(behavior.node_refs.len(), 56);
    assert_eq!(behavior.asset_refs.len(), 24);
    for index in 0..sequence::LIGHT_COUNT {
        let light_id = &behavior.node_refs[&format!("light_{index:02}")];
        let anchor_id = format!("court/LampAnchor_{index:02}");
        let anchor = session
            .document
            .nodes
            .iter()
            .find(|node| node.id == anchor_id)
            .unwrap();
        assert!(anchor.children.contains(light_id));
        let light = loaded
            .scene
            .node(loaded.bindings.nodes[light_id])
            .unwrap()
            .world_matrix()
            .transform_point3(Vec3::ZERO);
        let anchor = loaded
            .scene
            .node(loaded.bindings.nodes[&anchor_id])
            .unwrap()
            .world_matrix()
            .transform_point3(Vec3::ZERO);
        assert!((light - anchor).length() < 1.0e-5);
    }
    let snapshots = session.document.clone();
    assert!(session.undo());
    assert_eq!(session.document, original);
    assert!(session.redo());
    assert_eq!(session.document, snapshots);
    let mut moved = session.document.clone();
    moved
        .nodes
        .iter_mut()
        .find(|node| node.id == "court")
        .unwrap()
        .transform
        .translation = [-5.0, 3.0, 8.0];
    session
        .apply_document("Move authored court", moved)
        .unwrap();
    let path = directory.0.join("court.mythscene");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    let (opened, loaded) = workflow::open(path).await.unwrap();
    assert_eq!(opened.document, saved.document);
    for index in 0..sequence::LIGHT_COUNT {
        let light_id = &behavior.node_refs[&format!("light_{index:02}")];
        let light = loaded
            .scene
            .node(loaded.bindings.nodes[light_id])
            .unwrap()
            .world_matrix()
            .transform_point3(Vec3::ZERO);
        let anchor = loaded
            .scene
            .node(loaded.bindings.nodes[&format!("court/LampAnchor_{index:02}")])
            .unwrap()
            .world_matrix()
            .transform_point3(Vec3::ZERO);
        assert!((light - anchor).length() < 1.0e-5);
    }
    assert!(loaded.behavior_diagnostics.is_empty());
}

#[tokio::test]
async fn missing_or_ambiguous_component_names_fail_before_scene_changes() {
    let directory = Directory::new();
    let mut document = authored();
    add_prism(&mut document, "folio");
    let original = directory.session(document.clone());
    assert!(
        Box::pin(showcase_authoring::add_components(
            original.clone(),
            "unknown",
            ComponentKind::PrismOptics
        ))
        .await
        .is_err()
    );
    assert!(
        Box::pin(showcase_authoring::add_components(
            original.clone(),
            "folio",
            ComponentKind::LanternLighting
        ))
        .await
        .is_err()
    );
    let mut duplicate = document.clone();
    let mut second = duplicate
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Glass_Clear"))
        .unwrap()
        .clone();
    second.id = "duplicate-clear".into();
    duplicate
        .nodes
        .iter_mut()
        .find(|node| node.id == "folio")
        .unwrap()
        .children
        .push(second.id.clone());
    duplicate.nodes.push(second);
    assert!(
        Box::pin(showcase_authoring::add_components(
            directory.session(duplicate),
            "folio",
            ComponentKind::PrismOptics
        ))
        .await
        .err()
        .expect("ambiguous name must fail")
        .to_string()
        .contains("multiple")
    );
    assert_eq!(original.document, document);
    assert!(!original.can_undo());
}

#[tokio::test]
async fn recipes_work_on_freshly_imported_original_models_without_demo_scene_builders() {
    let directory = Directory::new();
    let assets = myth_editor::demo_support::scenes::bundled_asset_root();
    for (file, kind, expected) in [
        (
            showcase::prism::MODEL_FILE,
            ComponentKind::PrismOptics,
            optics::TYPE_ID,
        ),
        (
            showcase::lantern::MODEL_FILE,
            ComponentKind::LanternLighting,
            sequence::TYPE_ID,
        ),
    ] {
        let (session, _) =
            workflow::import(directory.session(SceneDocument::new()), assets.join(file))
                .await
                .unwrap();
        let selected = session.selected.clone().unwrap();
        let before = session.document.clone();
        let (session, mut loaded) =
            Box::pin(showcase_authoring::add_components(session, &selected, kind))
                .await
                .unwrap();
        assert_eq!(session.document.settings, before.settings);
        assert_eq!(session.document.active_camera, None);
        assert_eq!(session.document.animation, before.animation);
        assert_eq!(session.document.behaviors[0].type_id, expected);
        loaded
            .scene
            .update(&myth::resources::Input::default(), 1.0 / 60.0);
        loaded.scene.prepare_render();
        assert!(loaded.scene.behavior_diagnostics().is_empty());
    }
}
