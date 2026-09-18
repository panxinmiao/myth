//! Source assets are reusable independently of their placed instances, and
//! collection edits must not alter engine resources or filesystem paths.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use myth_editor::assets::browser as content_library;
use myth_editor::assets::browser::BrowserState;
use myth_editor::assets::browser::Category;
use myth_editor::assets::browser::Command;
use myth_editor::assets::browser::Grouping;
use myth_editor::project::assets::ProjectAsset;
use myth_editor::project::assets::ProjectAssetKind;
use myth_editor::project::assets::ProjectIndex;
use myth_editor::project::panel::ProjectCommand;
use myth_editor::project::panel::ProjectUiState;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AssetDocument, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, SceneDocument,
    TextureColorSpace, TextureDocument,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-content-library-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-content-library-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn resources() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "mesh-a".into(),
        AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
            uri: "models/hero.glb".into(),
            node_index: 0,
        }),
    );
    document.assets.insert(
        "mesh-b".into(),
        AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
            uri: "models/hero.glb".into(),
            node_index: 1,
        }),
    );
    document.assets.insert(
        "mat".into(),
        AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
    );
    document.assets.insert(
        "texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "textures/albedo.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    for (id, geometry) in [
        ("first", "mesh-a"),
        ("second", "mesh-b"),
        ("third", "mesh-a"),
    ] {
        let mut node = NodeDocument::new(id);
        node.mesh = Some(MeshDocument::new(geometry, "mat"));
        document.nodes.push(node);
        document.roots.push(id.into());
    }
    document.validate().unwrap();
    document
}

#[test]
fn legacy_model_sources_are_grouped_and_resource_usage_is_indexed() {
    let original = resources();
    let items = content_library::entries(&original).unwrap();
    let models: Vec<_> = items
        .iter()
        .filter(|entry| entry.category == Category::Models)
        .collect();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].name, "hero.glb");
    assert_eq!(models[0].instances, ["first", "second", "third"]);
    assert_eq!(
        items
            .iter()
            .find(|entry| entry.asset_id.as_deref() == Some("mesh-a"))
            .unwrap()
            .instances,
        ["first", "third"]
    );
    assert_eq!(
        items
            .iter()
            .find(|entry| entry.asset_id.as_deref() == Some("mat"))
            .unwrap()
            .instances
            .len(),
        3
    );
    assert_eq!(
        items
            .iter()
            .find(|entry| entry.asset_id.as_deref() == Some("texture"))
            .unwrap()
            .name,
        "albedo.png"
    );
    assert!(
        original.editor_metadata.is_empty(),
        "browsing legacy scenes must not dirty them"
    );
}

#[test]
fn collections_are_reversible_metadata_and_reject_path_traversal() {
    let directory = Directory::new();
    let original = resources();
    let mut session =
        EditorSession::from_document(original.clone(), directory.0.clone(), None).unwrap();
    let changed =
        content_library::move_to_folder(&original, "asset:mat", " Characters\\Hero ").unwrap();
    assert_eq!(changed.assets, original.assets);
    assert_eq!(changed.nodes, original.nodes);
    session
        .apply_document("Organize asset", changed.clone())
        .unwrap();
    assert_eq!(
        content_library::entries(&changed)
            .unwrap()
            .iter()
            .find(|entry| entry.key == "asset:mat")
            .unwrap()
            .folder,
        "Characters/Hero"
    );
    assert!(session.undo());
    assert_eq!(session.document, original);
    assert!(session.redo());
    assert_eq!(session.document, changed);
    let parsed = SceneDocument::from_json(&changed.to_json().unwrap()).unwrap();
    assert_eq!(parsed, changed);
    for path in [
        "../outside",
        "/absolute",
        "C:/absolute",
        "A//B",
        "A/./B",
        "control\nname",
    ] {
        assert!(
            content_library::move_to_folder(&changed, "asset:mat", path).is_err(),
            "{path}"
        );
    }
    assert!(content_library::move_to_folder(&changed, "asset:missing", "A").is_err());
    let unfiled = content_library::move_to_folder(&changed, "asset:mat", "").unwrap();
    assert!(
        content_library::entries(&unfiled)
            .unwrap()
            .iter()
            .find(|entry| entry.key == "asset:mat")
            .unwrap()
            .folder
            .is_empty()
    );
}

#[tokio::test]
async fn meshless_model_remains_placeable_after_deleting_all_instances_and_saving() {
    let directory = Directory::new();
    let path = directory.0.join("Locator rig.gltf");
    std::fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({
            "asset": {"version": "2.0"}, "nodes": [{"name": "Locator"}],
            "scenes": [{"nodes": [0]}], "scene": 0,
        }))
        .unwrap(),
    )
    .unwrap();
    let session =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    let (first, _) = workflow::import(session, path.clone()).await.unwrap();
    let first_root = first.selected.clone().unwrap();
    let items = content_library::entries(&first.document).unwrap();
    assert_eq!(items.len(), 1);
    let key = items[0].key.clone();
    assert_eq!(items[0].instances, std::slice::from_ref(&first_root));
    let (mut second, _) = content_library::place_model(first, &key).await.unwrap();
    assert_ne!(second.selected.as_ref(), Some(&first_root));
    assert_eq!(second.document.roots.len(), 2);
    let items = content_library::entries(&second.document).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].key, key);
    assert_eq!(items[0].instances.len(), 2);
    while let Some(root) = second.document.roots.first().cloned() {
        second.selected = Some(root);
        second.delete_selected().unwrap();
    }
    assert!(second.document.nodes.is_empty());
    assert_eq!(content_library::entries(&second.document).unwrap().len(), 1);
    assert!(
        content_library::entries(&second.document).unwrap()[0]
            .instances
            .is_empty()
    );
    let destination = directory.0.join("empty.mythscene");
    workflow::save(second, destination.clone()).await.unwrap();
    let (opened, _) = workflow::open(destination).await.unwrap();
    let (placed, _) = content_library::place_model(opened, &key).await.unwrap();
    assert_eq!(placed.document.roots.len(), 1);
    assert_eq!(
        content_library::entries(&placed.document).unwrap()[0]
            .instances
            .len(),
        1
    );
    assert!(path.is_file());
}

fn write_locator(path: &Path) {
    std::fs::write(
        path,
        br#"{"asset":{"version":"2.0"},"nodes":[{"name":"Locator"}],"scenes":[{"nodes":[0]}],"scene":0}"#,
    )
    .unwrap();
}

#[tokio::test]
async fn retained_model_sources_rebase_history_move_with_project_and_remain_repairable() {
    use myth_editor::project::assets::DependencyStatus;
    use myth_editor::project::assets::scene_dependencies;

    let directory = Directory::new();
    let project = directory.0.join("original");
    let assets = project.join("assets");
    let scenes = project.join("scenes");
    std::fs::create_dir_all(&assets).unwrap();
    std::fs::create_dir(&scenes).unwrap();
    let source = assets.join("Locator.gltf");
    write_locator(&source);
    let empty = EditorSession::from_document(SceneDocument::new(), project.clone(), None).unwrap();
    let (mut session, _) = workflow::import(empty, source).await.unwrap();
    let key = content_library::entries(&session.document).unwrap()[0]
        .key
        .clone();
    session.delete_selected().unwrap();
    assert!(session.document.nodes.is_empty());
    assert!(myth_editor::assets::reimport::imports(&session.document).is_empty());
    let (mut saved, _) = workflow::save(session, scenes.join("empty.mythscene"))
        .await
        .unwrap();
    let entry = content_library::entries(&saved.document).unwrap().remove(0);
    assert_eq!(entry.source, "../assets/Locator.gltf");
    assert!(saved.undo());
    assert_eq!(
        content_library::entries(&saved.document).unwrap()[0].source,
        entry.source
    );
    assert!(!saved.document.nodes.is_empty());
    assert!(saved.redo());
    assert!(saved.document.nodes.is_empty());

    // A complete directory move is confined to this test's private directory.
    let moved = directory.0.join("moved");
    assert_eq!(project.parent(), Some(directory.0.as_path()));
    assert_eq!(moved.parent(), Some(directory.0.as_path()));
    std::fs::rename(&project, &moved).unwrap();
    let destination = moved.join("scenes/empty.mythscene");
    let (opened, _) = workflow::open(destination.clone()).await.unwrap();
    let dependencies = scene_dependencies(&opened.document, &opened.asset_base);
    assert_eq!(dependencies.len(), 1);
    assert_eq!(dependencies[0].status, DependencyStatus::Available);
    assert!(dependencies[0].assets.contains(&key));
    let (mut placed, _) = content_library::place_model(opened, &key).await.unwrap();
    placed.delete_selected().unwrap();
    let missing = moved.join("assets/Locator.gltf");
    let replacement = moved.join("assets/Repaired.gltf");
    std::fs::rename(&missing, &replacement).unwrap();
    let dependencies = scene_dependencies(&placed.document, &placed.asset_base);
    assert_eq!(dependencies[0].status, DependencyStatus::Missing);
    let original = placed.document.clone();
    let invalid = moved.join("assets/Invalid.gltf");
    std::fs::write(&invalid, b"not a glTF").unwrap();
    assert!(
        workflow::relink(placed.clone(), &dependencies[0].uri, &invalid)
            .await
            .is_err()
    );
    assert_eq!(placed.document, original);
    let (mut repaired, _) = workflow::relink(placed, &dependencies[0].uri, &replacement)
        .await
        .unwrap();
    assert_eq!(
        content_library::entries(&repaired.document).unwrap()[0].source,
        "../assets/Repaired.gltf"
    );
    assert!(repaired.undo());
    assert_eq!(repaired.document, original);
    assert!(repaired.redo());
    workflow::save(repaired, destination.clone()).await.unwrap();
    let (opened, _) = workflow::open(destination).await.unwrap();
    let (placed, _) = content_library::place_model(opened, &key).await.unwrap();
    assert_eq!(placed.document.roots.len(), 1);
    assert_eq!(content_library::entries(&placed.document).unwrap().len(), 1);
}

#[tokio::test]
async fn imported_model_relink_updates_library_and_survives_project_relocation() {
    let directory = Directory::new();
    let project = directory.0.join("original");
    std::fs::create_dir(&project).unwrap();
    let source = project.join("Original.gltf");
    write_locator(&source);
    let replacement = project.join("Replacement.gltf");
    write_locator(&replacement);
    let empty = EditorSession::from_document(SceneDocument::new(), project.clone(), None).unwrap();
    let (session, _) = workflow::import(empty, source.clone()).await.unwrap();
    let root = session.selected.clone().unwrap();
    let key = content_library::entries(&session.document).unwrap()[0]
        .key
        .clone();
    let (session, _) = workflow::relink_import(session, &root, &replacement)
        .await
        .unwrap();
    assert_eq!(
        content_library::entries(&session.document).unwrap()[0].source,
        "Replacement.gltf"
    );
    std::fs::remove_file(source).unwrap();
    let (session, _) = content_library::place_model(session, &key).await.unwrap();
    assert_eq!(session.document.roots.len(), 2);
    workflow::save(session, project.join("active.mythscene"))
        .await
        .unwrap();
    let moved = directory.0.join("moved");
    assert_eq!(project.parent(), Some(directory.0.as_path()));
    assert_eq!(moved.parent(), Some(directory.0.as_path()));
    std::fs::rename(&project, &moved).unwrap();
    let (opened, _) = workflow::open(moved.join("active.mythscene"))
        .await
        .unwrap();
    let moved_source = std::fs::canonicalize(moved.join("Replacement.gltf")).unwrap();
    assert!(
        myth_editor::assets::reimport::imports(&opened.document)
            .iter()
            .all(|import| { same_file::is_same_file(&import.source, &moved_source).unwrap() })
    );
    let (placed, _) = content_library::place_model(opened, &key).await.unwrap();
    assert_eq!(
        content_library::entries(&placed.document).unwrap()[0]
            .instances
            .len(),
        3
    );
}

#[tokio::test]
async fn recovery_restores_retained_model_source_against_original_asset_base() {
    use myth_editor::project::assets::DependencyStatus;
    use myth_editor::project::assets::scene_dependencies;
    use myth_editor::scene::recovery;

    let directory = Directory::new();
    let assets = directory.0.join("assets");
    std::fs::create_dir(&assets).unwrap();
    let path = assets.join("Recovered locator.gltf");
    write_locator(&path);
    let empty =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    let (mut session, _) = workflow::import(empty, path).await.unwrap();
    let entry = content_library::entries(&session.document)
        .unwrap()
        .remove(0);
    session.delete_selected().unwrap();
    assert!(session.document.nodes.is_empty());
    assert!(myth_editor::assets::reimport::imports(&session.document).is_empty());
    let original = session.document.clone();
    let snapshot = recovery::create(&directory.0, &session).await.unwrap();
    assert_eq!(session.document, original);
    let persisted = SceneDocument::read_from_file(snapshot.scene_path()).unwrap();
    assert_ne!(
        content_library::entries(&persisted).unwrap()[0].source,
        entry.source
    );
    let (restored, _) = recovery::restore(&snapshot).await.unwrap();
    assert_eq!(
        content_library::entries(&restored.document).unwrap()[0].source,
        entry.source,
        "recovery must restore a relative source, not a verbatim Windows URI"
    );
    assert_eq!(restored.document, original);
    assert!(restored.is_dirty());
    let dependencies = scene_dependencies(&restored.document, &restored.asset_base);
    assert_eq!(dependencies.len(), 1);
    assert_eq!(dependencies[0].status, DependencyStatus::Available);
    let (placed, _) = content_library::place_model(restored, &entry.key)
        .await
        .unwrap();
    assert_eq!(placed.document.roots.len(), 1);
    assert_eq!(
        content_library::entries(&placed.document).unwrap()[0]
            .instances
            .len(),
        1
    );
}

#[tokio::test]
async fn real_animated_and_skinned_models_place_with_independent_bindings_and_saved_collection() {
    let directory = Directory::new();
    let assets = myth_editor::demo_support::scenes::bundled_asset_root();
    for (file, expect_skin) in [
        (showcase::prism::MODEL_FILE, false),
        ("cute_girl.glb", true),
    ] {
        let empty =
            EditorSession::from_document(SceneDocument::new(), assets.clone(), None).unwrap();
        let (mut first, _) = workflow::import(empty, assets.join(file)).await.unwrap();
        let first_root = first.selected.clone().unwrap();
        let first_nodes = first.document.nodes.clone();
        let first_animation = first.document.animation.clone();
        assert!(!first_animation.clips.is_empty());
        assert_eq!(!first_animation.skins.is_empty(), expect_skin);
        let entry = content_library::entries(&first.document)
            .unwrap()
            .into_iter()
            .find(|entry| entry.category == Category::Models)
            .unwrap();
        let folder =
            content_library::move_to_folder(&first.document, &entry.key, "Characters/Reusable")
                .unwrap();
        first.apply_document("Organize source", folder).unwrap();
        let (mut second, _) = content_library::place_model(first, &entry.key)
            .await
            .unwrap();
        let second_root = second.selected.clone().unwrap();
        assert_ne!(first_root, second_root);
        assert_eq!(
            second.document.animation.clips.len(),
            first_animation.clips.len() * 2
        );
        assert_eq!(
            second.document.animation.skins.len(),
            first_animation.skins.len() * 2
        );
        assert_eq!(
            second.document.animation.skeletons.len(),
            first_animation.skeletons.len() * 2
        );
        let first_player = &second.document.animation.players[&first_root];
        let second_player = &second.document.animation.players[&second_root];
        let first_targets: BTreeSet<_> = first_player
            .actions
            .values()
            .flat_map(|action| &action.targets)
            .collect();
        let second_targets: BTreeSet<_> = second_player
            .actions
            .values()
            .flat_map(|action| &action.targets)
            .collect();
        assert!(!first_targets.is_empty());
        assert!(first_targets.is_disjoint(&second_targets));
        assert!(
            first_targets
                .iter()
                .all(|target| target.starts_with(&first_root))
        );
        assert!(
            second_targets
                .iter()
                .all(|target| target.starts_with(&second_root))
        );
        for skeleton in second.document.animation.skeletons.values() {
            let first = skeleton
                .bones
                .iter()
                .all(|bone| bone.starts_with(&first_root));
            let second = skeleton
                .bones
                .iter()
                .all(|bone| bone.starts_with(&second_root));
            assert!(
                first || second,
                "one skeleton cannot bind bones from two instances"
            );
        }
        let mut moved = second.document.clone();
        moved
            .nodes
            .iter_mut()
            .find(|node| node.id == second_root)
            .unwrap()
            .transform
            .translation = [3.0, 1.0, -2.0];
        second
            .apply_document("Move only second instance", moved)
            .unwrap();
        for node in &first_nodes {
            assert_eq!(
                Some(node),
                second
                    .document
                    .nodes
                    .iter()
                    .find(|current| current.id == node.id)
            );
        }
        for (clip, data) in &first_animation.clips {
            assert_eq!(second.document.animation.clips.get(clip), Some(data));
        }
        let path = directory.0.join(if expect_skin {
            "skin.mythscene"
        } else {
            "animated.mythscene"
        });
        let (saved, _) = workflow::save(second, path.clone()).await.unwrap();
        let (opened, loaded) = workflow::open(path).await.unwrap();
        assert_eq!(opened.document, saved.document);
        let source = content_library::entries(&opened.document)
            .unwrap()
            .into_iter()
            .find(|item| item.key == entry.key)
            .unwrap();
        assert_eq!(source.folder, "Characters/Reusable");
        assert_eq!(source.instances.len(), 2);
        assert_eq!(loaded.scene.animation_mixers.len(), 2);
    }
}

#[test]
fn project_actions_are_limited_to_supported_importers() {
    for kind in [
        ProjectAssetKind::Model,
        ProjectAssetKind::Image,
        ProjectAssetKind::Environment,
        ProjectAssetKind::Lut,
        ProjectAssetKind::Gaussian,
        ProjectAssetKind::Scene,
        ProjectAssetKind::Shader,
        ProjectAssetKind::NativeGeometry,
        ProjectAssetKind::NativeImage,
        ProjectAssetKind::NativeAnimation,
    ] {
        let file = ProjectAsset {
            path: PathBuf::from("asset"),
            relative_path: PathBuf::from("asset"),
            kind,
            bytes: 1,
        };
        let action = content_library::project_file_command(&file);
        match kind {
            ProjectAssetKind::Shader
            | ProjectAssetKind::NativeGeometry
            | ProjectAssetKind::NativeImage
            | ProjectAssetKind::NativeAnimation => assert!(action.is_none()),
            ProjectAssetKind::Scene => {
                assert!(matches!(action, Some(ProjectCommand::OpenScene(_))));
            }
            _ => assert!(
                matches!(action, Some(ProjectCommand::Import { kind: value, .. }) if value == kind)
            ),
        }
    }
}

fn frame(
    context: &egui::Context,
    state: &mut BrowserState,
    document: &SceneDocument,
    project: &ProjectUiState,
    events: Vec<egui::Event>,
) -> (Vec<Command>, egui::FullOutput) {
    let mut commands = Vec::new();
    let output = context.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(960.0, 540.0),
            )),
            events,
            ..Default::default()
        },
        |ui| {
            egui::CentralPanel::default().show_inside(ui, |ui| {
                commands = content_library::draw(ui, state, document, project, true);
            });
        },
    );
    (commands, output)
}

#[test]
#[allow(
    clippy::field_reassign_with_default,
    reason = "UI states retain private internal draft fields"
)]
fn changing_documents_and_search_recovers_stale_filters_and_sidebar_uses_fixed_width() {
    let context = egui::Context::default();
    let mut state = BrowserState::default();
    state.category = Category::Gaussian;
    state.grouping = Grouping::Source;
    state.group = Some("deleted-source".into());
    state.selected = Some("deleted-selection".into());
    let document = resources();
    let project = ProjectUiState::default();
    frame(&context, &mut state, &document, &project, Vec::new());
    assert_eq!(state.category, Category::All);
    assert_eq!(state.group, None);
    assert_eq!(state.selected, None);
    state.group = Some("models/hero.glb".into());
    state.search = "albedo".into();
    let (commands, output) = frame(&context, &mut state, &document, &project, Vec::new());
    assert!(commands.is_empty());
    assert_eq!(state.group, None);
    let row = output
        .shapes
        .iter()
        .find_map(|shape| match &shape.shape {
            egui::epaint::Shape::Text(text)
                if text.galley.job.text.starts_with("albedo.png  ·") =>
            {
                Some(text)
            }
            _ => None,
        })
        .expect("matching asset row is displayed");
    assert!(
        row.pos.x < 320.0,
        "the asset list must start after a 180px sidebar, not half of the viewport"
    );
}

#[test]
#[allow(
    clippy::field_reassign_with_default,
    reason = "UI states retain private internal draft fields"
)]
fn project_selection_shows_real_action_or_supporting_resource_explanation() {
    let context = egui::Context::default();
    for (kind, expected, forbidden) in [
        (
            ProjectAssetKind::Gaussian,
            "Import selected",
            "supporting resource",
        ),
        (ProjectAssetKind::Scene, "Open scene", "supporting resource"),
        (
            ProjectAssetKind::NativeGeometry,
            "supporting resource",
            "Import selected",
        ),
    ] {
        let path = Path::new("assets").join(format!("selected-{kind:?}"));
        let mut state = BrowserState::default();
        state.project_files = true;
        state.selected = Some(path.to_string_lossy().into_owned());
        let mut project = ProjectUiState::default();
        project.index = Some(Arc::new(ProjectIndex {
            root: "assets".into(),
            assets: vec![ProjectAsset {
                path,
                relative_path: "selected".into(),
                kind,
                bytes: 1,
            }],
            visited: 1,
            skipped_links: 0,
            truncated: false,
            errors: Vec::new(),
        }));
        let (commands, output) = frame(
            &context,
            &mut state,
            &SceneDocument::new(),
            &project,
            Vec::new(),
        );
        assert!(commands.is_empty());
        let text: String = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::epaint::Shape::Text(text) => Some(text.galley.job.text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains(expected), "missing '{expected}' in {text}");
        assert!(
            !text.contains(forbidden),
            "unexpected '{forbidden}' in {text}"
        );
    }
}
