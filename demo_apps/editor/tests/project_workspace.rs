//! Multi-scene authoring transactions, real files and shared showcase sources.
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::float_cmp)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use myth_editor::animation::editor as animation_editor;
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_editor::project::assets as project_assets;
use myth_editor::project::workspace as project_workspace;
use myth_editor::project::workspace::WorkspaceInstall;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_project::{ProjectRendererSettings, ProjectSession, SceneId};
use myth_scene_io::{
    AssetDocument, LightDocument, SceneDocument, SceneSettingsDocument, TextureColorSpace,
    TextureDocument, TransformDocument,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-project-workspace-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn folder(&self, relative: &str) -> PathBuf {
        let path = self.0.join(relative);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    async fn project(&self) -> WorkspaceInstall {
        project_workspace::create_project(
            self.0.join("project"),
            "Example".into(),
            ProjectRendererSettings {
                anisotropy_clamp: 8,
            },
        )
        .await
        .unwrap()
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
                .starts_with("myth-editor-project-workspace-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap()
}

#[tokio::test]
async fn create_switch_rename_startup_and_reopen_keep_stable_scene_ids() {
    let directory = Directory::new();
    let first = directory.project().await;
    let first_id = first.active_scene.unwrap();
    assert!(!first.project.is_dirty());
    assert!(!first.session.is_dirty());
    assert_eq!(first.project.document().startup_scene, Some(first_id));
    assert_eq!(first.project.document().renderer.anisotropy_clamp, 8);
    assert_eq!(
        first.project.path(),
        first
            .project
            .root()
            .join(myth_project::PROJECT_MANIFEST_FILE)
    );
    assert!(first.project.root().join("assets").is_dir());
    assert!(first.project.root().join("README.md").is_file());
    assert!(first.project.root().join(".gitignore").is_file());
    assert!(!first.project.root().join("code").exists());
    assert_eq!(
        canonical(&first.session.asset_base),
        canonical(&first.project.root().join("scenes"))
    );
    let second_path = first.project.root().join("scenes/second.mythscene");
    let mut second =
        project_workspace::create_scene(first.project.clone(), "Second".into(), second_path)
            .await
            .unwrap();
    let second_id = second.active_scene.unwrap();
    assert_ne!(first_id, second_id);
    assert_eq!(first.project.document().scenes.len(), 1);
    assert_eq!(second.project.document().scenes.len(), 2);

    second
        .project
        .document_mut()
        .scene_mut(second_id)
        .unwrap()
        .name = "Studio".into();
    second.project.document_mut().startup_scene = Some(second_id);
    assert!(second.project.is_dirty());
    assert!(!second.session.is_dirty());
    second.project.save().unwrap();
    let reopened = project_workspace::open_project(second.project.root().to_path_buf(), None)
        .await
        .unwrap();
    assert_eq!(reopened.active_scene, Some(second_id));
    assert_eq!(
        reopened.project.document().scene(second_id).unwrap().name,
        "Studio"
    );
    assert_eq!(
        reopened.project.document().project_id,
        first.project.document().project_id
    );

    let restored =
        project_workspace::open_project(second.project.path().to_path_buf(), Some(first_id))
            .await
            .unwrap();
    assert_eq!(restored.active_scene, Some(first_id));
    let stale =
        project_workspace::open_project(second.project.path().to_path_buf(), Some(SceneId::new()))
            .await
            .unwrap();
    assert_eq!(stale.active_scene, Some(second_id));
}

#[tokio::test]
async fn directory_project_moves_with_scene_sidecars_and_initializes_rust_on_demand() {
    let directory = Directory::new();
    let created = directory.project().await;
    let id = created.project.document().project_id;
    let document = created.session.document.clone();
    let original = created.project.root().to_path_buf();
    drop(created);
    let moved = directory.0.join("Renamed project");
    std::fs::rename(&original, &moved).unwrap();
    let mut reopened = project_workspace::open_project(moved.clone(), None)
        .await
        .unwrap();
    assert_eq!(reopened.project.document().project_id, id);
    assert_eq!(reopened.session.document, document);
    assert!(
        project_assets::scene_dependencies(
            &reopened.session.document,
            &reopened.session.asset_base
        )
        .iter()
        .all(|asset| asset.status == project_assets::DependencyStatus::Available)
    );

    let settings = myth_editor::project::runtime::initialize(
        &reopened.project,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
    )
    .unwrap();
    reopened.project.document_mut().rust = Some(settings);
    reopened.project.save().unwrap();
    let source = moved.join("code/src/behaviors.rs");
    let original_source = std::fs::read(&source).unwrap();
    let manifest = std::fs::read(moved.join(myth_project::PROJECT_MANIFEST_FILE)).unwrap();
    let saved = ProjectSession::open(&moved).unwrap();
    assert_eq!(
        saved.document().rust.as_ref().unwrap().manifest,
        Path::new("code/Cargo.toml")
    );
    assert!(
        myth_editor::project::runtime::initialize(
            &saved,
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
        )
        .is_err()
    );
    assert_eq!(std::fs::read(source).unwrap(), original_source);
    assert_eq!(
        std::fs::read(moved.join(myth_project::PROJECT_MANIFEST_FILE)).unwrap(),
        manifest
    );
}

#[tokio::test]
async fn directory_creation_preserves_existing_content_and_legacy_projects() {
    let directory = Directory::new();
    let occupied = directory.folder("occupied");
    let authored = occupied.join("notes.txt");
    std::fs::write(&authored, "user content").unwrap();
    assert!(
        project_workspace::create_project(
            occupied.clone(),
            "Occupied".into(),
            ProjectRendererSettings::default()
        )
        .await
        .is_err()
    );
    assert_eq!(std::fs::read_to_string(authored).unwrap(), "user content");
    assert!(!occupied.join("scenes").exists());
    assert!(!occupied.join(myth_project::PROJECT_MANIFEST_FILE).exists());

    let legacy = directory.0.join("legacy/custom.myth-project.json");
    let created = project_workspace::create_project(
        legacy.clone(),
        "Legacy".into(),
        ProjectRendererSettings::default(),
    )
    .await
    .unwrap();
    let bytes = std::fs::read(&legacy).unwrap();
    let reopened = project_workspace::open_project(created.project.root().to_path_buf(), None)
        .await
        .unwrap();
    assert_eq!(reopened.project.path(), legacy);
    assert_eq!(
        reopened.project.document().project_id,
        created.project.document().project_id
    );
    assert_eq!(std::fs::read(legacy).unwrap(), bytes);
    assert!(
        !reopened
            .project
            .root()
            .join(myth_project::PROJECT_MANIFEST_FILE)
            .exists()
    );
}

#[tokio::test]
async fn duplication_includes_unsaved_animation_edits_and_move_preserves_id() {
    let directory = Directory::new();
    let mut original = directory.project().await;
    let first_id = original.active_scene.unwrap();
    let first_path = original.session.path.clone().unwrap();
    let old_bytes = std::fs::read(&first_path).unwrap();
    let selected = original.session.document.nodes[0].id.clone();
    let animated =
        animation_editor::create_rotation_clip(&original.session.document, &selected).unwrap();
    original
        .session
        .apply_document("Add animation", animated)
        .unwrap();
    // Match the two editor commands. Creating a rest pose and explicitly changing
    // it in the same transaction has separate, intentional baseline semantics.
    let mut edited = original.session.document.clone();
    edited
        .nodes
        .iter_mut()
        .find(|node| node.id == selected)
        .unwrap()
        .transform
        .translation = [12.0, 4.0, -2.0];
    original
        .session
        .apply_document("Move object", edited)
        .unwrap();
    assert_eq!(
        original.session.document.animation.rest_transforms[&selected].translation,
        [12.0, 4.0, -2.0]
    );
    assert!(original.session.is_dirty());
    let duplicate_path = original.project.root().join("scenes/copy.mythscene");
    let duplicate = Box::pin(project_workspace::duplicate_scene(
        original.project.clone(),
        original.session.clone(),
        "Copy".into(),
        duplicate_path.clone(),
    ))
    .await
    .unwrap();
    let duplicate_id = duplicate.active_scene.unwrap();
    assert_ne!(duplicate_id, first_id);
    assert!(!duplicate.session.is_dirty());
    assert!(!duplicate.session.can_undo());
    assert_eq!(
        duplicate
            .session
            .document
            .nodes
            .iter()
            .find(|node| node.id == selected)
            .unwrap()
            .transform
            .translation,
        [12.0, 4.0, -2.0]
    );
    assert_eq!(
        duplicate.session.document.animation,
        original.session.document.animation
    );
    assert_eq!(std::fs::read(&first_path).unwrap(), old_bytes);
    assert!(
        duplicate_path
            .with_file_name("copy.mythscene.assets")
            .is_dir()
    );

    let moved_path = duplicate.project.root().join("scenes/moved/copy.mythscene");
    let moved = project_workspace::save_scene(
        duplicate.project.clone(),
        Some(duplicate_id),
        duplicate.session.clone(),
        moved_path.clone(),
    )
    .await
    .unwrap();
    assert_eq!(moved.active_scene, Some(duplicate_id));
    assert_eq!(moved.project.document().scenes.len(), 2);
    assert_eq!(
        canonical(&moved.project.resolve_scene(duplicate_id).unwrap()),
        canonical(&moved_path)
    );
    assert!(
        duplicate_path.is_file(),
        "relocation does not delete the old file"
    );
    let reopened = project_workspace::open_scene(moved.project, duplicate_id)
        .await
        .unwrap();
    assert_eq!(
        reopened.session.document.animation,
        original.session.document.animation
    );
    assert_eq!(
        reopened
            .session
            .document
            .nodes
            .iter()
            .find(|node| node.id == selected)
            .unwrap()
            .transform
            .translation,
        [12.0, 4.0, -2.0]
    );
    assert_eq!(
        canonical(&reopened.session.asset_base),
        canonical(moved_path.parent().unwrap())
    );
}

#[tokio::test]
async fn add_external_scene_rebases_uris_and_local_registration_never_rewrites_file() {
    let directory = Directory::new();
    let project = directory.project().await;
    let external = directory.folder("external");
    let image_path = external.join("texture.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([40, 80, 160, 255]))
        .save(&image_path)
        .unwrap();
    let image_bytes = std::fs::read(&image_path).unwrap();
    let mut source = EditorSession::new(external.clone()).unwrap();
    source.document.assets.insert(
        "external-texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "texture.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    let source_path = external.join("original.mythscene");
    workflow::save(source, source_path.clone()).await.unwrap();
    let source_bytes = std::fs::read(&source_path).unwrap();
    assert!(
        project_workspace::add_scene(
            project.project.clone(),
            source_path.clone(),
            None,
            "External".into(),
        )
        .await
        .is_err(),
        "an external scene must be explicitly copied inside the project"
    );
    let path = project.project.root().join("scenes/copied.mythscene");
    let copied = project_workspace::add_scene(
        project.project.clone(),
        source_path.clone(),
        Some(path.clone()),
        "Imported".into(),
    )
    .await
    .unwrap();
    let AssetDocument::Texture(TextureDocument::Image { uri, .. }) =
        &copied.session.document.assets["external-texture"]
    else {
        panic!("the external image must retain its source reference");
    };
    assert_eq!(
        canonical(&copied.session.asset_base.join(uri)),
        canonical(&image_path)
    );
    assert_eq!(std::fs::read(&source_path).unwrap(), source_bytes);
    assert_eq!(std::fs::read(&image_path).unwrap(), image_bytes);
    assert_eq!(
        project_workspace::find_scene(&copied.project, &path),
        copied.active_scene
    );

    let local = copied.project.root().join("scenes/registered.mythscene");
    workflow::save(copied.session.clone(), local.clone())
        .await
        .unwrap();
    let before = std::fs::read(&local).unwrap();
    let registered =
        project_workspace::add_scene(copied.project, local.clone(), None, "Registered".into())
            .await
            .unwrap();
    assert_eq!(std::fs::read(&local).unwrap(), before);
    assert_eq!(registered.project.document().scenes.len(), 3);
}

#[tokio::test]
async fn removing_an_active_entry_keeps_scene_files_and_selects_next_startup() {
    let directory = Directory::new();
    let first = directory.project().await;
    let first_id = first.active_scene.unwrap();
    let first_path = first.session.path.clone().unwrap();
    let second = project_workspace::create_scene(
        first.project.clone(),
        "Other".into(),
        first.project.root().join("scenes/other.mythscene"),
    )
    .await
    .unwrap();
    let project = project_workspace::remove_catalog_scene(second.project, first_id).unwrap();
    assert!(first_path.is_file());
    assert_eq!(project.document().startup_scene, second.active_scene);
    assert_eq!(project.document().scenes.len(), 1);
    let project =
        project_workspace::remove_catalog_scene(project, second.active_scene.unwrap()).unwrap();
    assert!(second.session.path.unwrap().is_file());
    assert!(project.document().scenes.is_empty());
    assert!(project.document().startup_scene.is_none());
    let opened = project_workspace::open_project(project.path().to_path_buf(), None)
        .await
        .unwrap();
    assert!(opened.active_scene.is_none());
    assert!(opened.session.is_dirty());
    assert!(!opened.project.is_dirty());
}

#[tokio::test]
async fn path_collisions_and_failed_scene_loads_keep_catalog_and_authoring_unchanged() {
    let directory = Directory::new();
    let current = directory.project().await;
    let manifest = std::fs::read(current.project.path()).unwrap();
    let scene_path = current.session.path.clone().unwrap();
    let scene_bytes = std::fs::read(&scene_path).unwrap();
    assert!(
        Box::pin(project_workspace::duplicate_scene(
            current.project.clone(),
            current.session.clone(),
            "Collision".into(),
            scene_path.clone(),
        ))
        .await
        .is_err()
    );
    assert!(
        project_workspace::create_scene(
            current.project.clone(),
            "Escape".into(),
            current.project.root().join("../escaped.mythscene"),
        )
        .await
        .is_err()
    );
    let bad_source = directory.0.join("invalid.mythscene");
    std::fs::write(&bad_source, b"invalid scene").unwrap();
    let bad_destination = current.project.root().join("scenes/bad.mythscene");
    assert!(
        project_workspace::add_scene(
            current.project.clone(),
            bad_source,
            Some(bad_destination.clone()),
            "Invalid".into(),
        )
        .await
        .is_err()
    );
    assert!(!bad_destination.exists());
    assert!(!current.project.is_dirty());
    assert!(!current.session.is_dirty());
    assert_eq!(std::fs::read(current.project.path()).unwrap(), manifest);
    assert_eq!(std::fs::read(&scene_path).unwrap(), scene_bytes);
}

#[tokio::test]
#[cfg(windows)]
async fn catalog_failure_leaves_old_session_and_reports_completed_scene_file() {
    use std::os::windows::fs::OpenOptionsExt;

    let directory = Directory::new();
    let current = directory.project().await;
    let original = current.project.document().clone();
    let manifest_path = current.project.path().to_path_buf();
    let original_bytes = std::fs::read(&manifest_path).unwrap();
    // The manifest stays readable for preflight, but another application's
    // handle prevents atomic replacement after the scene has finished saving.
    let locked_manifest = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(1)
        .open(&manifest_path)
        .unwrap();
    let destination = current.project.root().join("scenes/orphan.mythscene");
    let error = Box::pin(project_workspace::duplicate_scene(
        current.project.clone(),
        current.session.clone(),
        "Orphan".into(),
        destination.clone(),
    ))
    .await
    .err()
    .expect("another application is holding the catalog against replacement");
    drop(locked_manifest);
    assert!(error.to_string().contains("catalog could not be saved"));
    assert!(destination.is_file());
    assert_eq!(current.project.document(), &original);
    assert!(!current.project.is_dirty());
    assert!(!current.session.is_dirty());
    assert_eq!(std::fs::read(manifest_path).unwrap(), original_bytes);
    assert!(SceneDocument::read_from_file(destination).is_ok());
}

#[tokio::test]
async fn portrait_project_reopens_three_independent_lighting_scenes_with_shared_sources() {
    let directory = Directory::new();
    let assets = showcase_scenes::bundled_asset_root();
    let source_model = assets.join("cute_girl.glb");
    let model_bytes = std::fs::read(&source_model).unwrap();
    let created = Box::pin(project_workspace::create_portrait_project(
        directory.0.join("portrait/portrait.myth-project.json"),
        assets,
        ProjectRendererSettings::default(),
    ))
    .await
    .unwrap();
    assert_eq!(created.project.document().scenes.len(), 3);
    assert!(!created.project.is_dirty());
    assert!(!created.session.is_dirty());
    let expected_first = created.session.document.clone();
    let project = ProjectSession::open(created.project.path()).unwrap();
    let mut lighting = BTreeSet::new();
    for entry in &project.document().scenes {
        let opened = project_workspace::open_scene(project.clone(), entry.id)
            .await
            .unwrap();
        assert_eq!(opened.active_scene, Some(entry.id));
        assert!(opened.session.document.settings.ssss_enabled);
        assert!(opened.session.document.assets.contains_key("showcase/skin"));
        assert_eq!(
            opened.session.document.active_camera.as_deref(),
            Some("showcase/camera")
        );
        assert_eq!(
            canonical(&opened.session.asset_base),
            canonical(&project.root().join("scenes"))
        );
        assert!(!opened.session.document.animation.players.is_empty());
        let dependencies = project_assets::scene_dependencies(
            &opened.session.document,
            &opened.session.asset_base,
        );
        assert!(dependencies.iter().any(|dependency| {
            dependency
                .path
                .as_deref()
                .is_some_and(|path| path.is_file() && canonical(path) == canonical(&source_model))
        }));
        let preset = match entry.name.as_str() {
            "Cinematic" => showcase::portrait::VisualPreset::Cinematic,
            "Studio" => showcase::portrait::VisualPreset::Studio,
            "Daylight" => showcase::portrait::VisualPreset::Daylight,
            _ => panic!("unexpected Portrait catalog scene"),
        };
        let mut config = showcase::portrait::build_presets(false)[&preset].clone();
        for (asset, expected) in [
            ("showcase/environment", config.hdr_filename),
            ("showcase/lut", config.lut_filename),
        ] {
            match (opened.session.document.assets.get(asset), expected) {
                (
                    Some(AssetDocument::Texture(
                        TextureDocument::Hdr { uri } | TextureDocument::Lut { uri },
                    )),
                    Some(filename),
                ) => assert!(
                    uri.ends_with(filename),
                    "{} uses the wrong {asset} source",
                    entry.name
                ),
                (None, None) => (),
                _ => panic!("{} has unexpected {asset} source presence", entry.name),
            }
        }
        config.hdr_handle = opened
            .loaded
            .bindings
            .assets
            .textures
            .get("showcase/environment")
            .copied();
        config.lut_handle = opened
            .loaded
            .bindings
            .assets
            .textures
            .get("showcase/lut")
            .copied();
        let mut native = myth::prelude::Scene::new();
        let rig = showcase::portrait::PortraitRig::new(&mut native, 1280.0 / 720.0, false);
        rig.apply(&mut native, &config);
        let expected_settings = SceneSettingsDocument::capture(&native, |handle| {
            if Some(handle) == config.hdr_handle {
                Ok("showcase/environment".into())
            } else if Some(handle) == config.lut_handle {
                Ok("showcase/lut".into())
            } else {
                panic!("native preset refers to an unexpected texture");
            }
        })
        .unwrap();
        assert_eq!(
            opened.session.document.settings, expected_settings,
            "{} settings differ from native showcase",
            entry.name
        );
        let mut lights = Vec::new();
        for (native_node, role) in rig.lights.into_iter().zip(["key", "fill", "rim"]) {
            let node = opened
                .session
                .document
                .nodes
                .iter()
                .find(|node| node.id == format!("showcase/light/{role}"))
                .unwrap();
            let expected_light = LightDocument::from_runtime(&native.lights[native_node]).unwrap();
            assert_eq!(node.light.as_ref(), Some(&expected_light));
            assert_eq!(
                node.transform,
                TransformDocument::from_runtime(&native.node(native_node).unwrap().transform)
                    .unwrap()
            );
            lights.push(node.light.as_ref().unwrap());
        }
        assert_eq!(lights.len(), 3);
        // Cinematic and Studio deliberately share their three direct lights;
        // their environment/background/post-processing settings distinguish them.
        lighting.insert(serde_json::to_string(&(lights, &expected_settings)).unwrap());
        if Some(entry.id) == created.active_scene {
            assert_eq!(opened.session.document, expected_first);
        }
    }
    assert_eq!(
        lighting.len(),
        3,
        "each scene retains its own lighting configuration"
    );
    assert_eq!(std::fs::read(&source_model).unwrap(), model_bytes);
    let reopened = project_workspace::open_project(project.path().to_path_buf(), None)
        .await
        .unwrap();
    assert_eq!(reopened.session.document, expected_first);
}

#[tokio::test]
async fn standalone_save_rejects_catalog_and_manifest_targets_before_writing() {
    let directory = Directory::new();
    let current = directory.project().await;
    let standalone = EditorSession::new(directory.0.clone()).unwrap();
    let manifest = current.project.path().to_path_buf();
    let scene = current.session.path.clone().unwrap();
    let other_manifest = directory.0.join("other.MYTH-PROJECT.JSON");
    std::fs::write(&other_manifest, b"other project contents").unwrap();
    for target in [&manifest, &scene, &other_manifest] {
        let bytes = std::fs::read(target).unwrap();
        let result = project_workspace::save_standalone_scene(
            current.project.clone(),
            standalone.clone(),
            target.clone(),
        )
        .await;
        assert!(
            result.is_err(),
            "protected target was accepted: {}",
            target.display()
        );
        assert_eq!(std::fs::read(target).unwrap(), bytes);
    }
    assert_eq!(current.project.document().scenes.len(), 1);
    assert!(standalone.is_dirty());
    assert!(standalone.path.is_none());
}

#[tokio::test]
#[cfg(any(unix, windows))]
async fn standalone_save_rejects_external_hard_links_to_project_owned_files() {
    let directory = Directory::new();
    let current = directory.project().await;
    let standalone = EditorSession::new(directory.0.clone()).unwrap();
    let external = directory.folder("external");
    for (name, source) in [
        (
            "scene-alias.mythscene",
            current.session.path.as_deref().unwrap(),
        ),
        ("manifest-alias.mythscene", current.project.path()),
    ] {
        let alias = external.join(name);
        std::fs::hard_link(source, &alias).unwrap();
        let bytes = std::fs::read(source).unwrap();
        let error = project_workspace::save_standalone_scene(
            current.project.clone(),
            standalone.clone(),
            alias.clone(),
        )
        .await
        .err()
        .expect("hard-link aliases are protected");
        assert!(error.to_string().contains("scene catalog"));
        assert_eq!(std::fs::read(source).unwrap(), bytes);
        assert_eq!(std::fs::read(alias).unwrap(), bytes);
    }
}

#[tokio::test]
async fn standalone_project_local_save_remains_outside_the_catalog() {
    let directory = Directory::new();
    let current = directory.project().await;
    let manifest_bytes = std::fs::read(current.project.path()).unwrap();
    let standalone = EditorSession::new(directory.0.clone()).unwrap();
    let target = current.project.root().join("scenes/independent.mythscene");
    let saved = project_workspace::save_standalone_scene(
        current.project.clone(),
        standalone,
        target.clone(),
    )
    .await
    .unwrap();
    assert_eq!(saved.active_scene, None);
    assert!(!saved.session.is_dirty());
    assert_eq!(
        canonical(saved.session.path.as_deref().unwrap()),
        canonical(&target)
    );
    assert_eq!(saved.project.document(), current.project.document());
    assert_eq!(std::fs::read(saved.project.path()).unwrap(), manifest_bytes);
    assert!(project_workspace::find_scene(&saved.project, &target).is_none());
}

#[tokio::test]
async fn standalone_external_save_preserves_resource_sources_and_commits_project_edits() {
    let directory = Directory::new();
    let mut current = directory.project().await;
    let source_root = directory.folder("source");
    let export_root = directory.folder("export");
    let image_path = source_root.join("texture.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([20, 60, 200, 255]))
        .save(&image_path)
        .unwrap();
    let image_bytes = std::fs::read(&image_path).unwrap();
    let mut standalone = EditorSession::new(source_root).unwrap();
    standalone.document.assets.insert(
        "source-texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "texture.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    current.project.document_mut().name = "Renamed project".into();
    let target = export_root.join("scene.mythscene");
    let saved = project_workspace::save_standalone_scene(
        current.project.clone(),
        standalone,
        target.clone(),
    )
    .await
    .unwrap();
    assert_eq!(saved.active_scene, None);
    assert!(!saved.project.is_dirty());
    assert!(!saved.session.is_dirty());
    assert_eq!(saved.project.document().scenes.len(), 1);
    assert_eq!(
        canonical(&saved.session.asset_base),
        canonical(&export_root)
    );
    let AssetDocument::Texture(TextureDocument::Image { uri, .. }) =
        &saved.session.document.assets["source-texture"]
    else {
        panic!("source image reference");
    };
    assert_eq!(
        canonical(&saved.session.asset_base.join(uri)),
        canonical(&image_path)
    );
    assert_eq!(std::fs::read(image_path).unwrap(), image_bytes);
    assert_eq!(
        ProjectSession::open(saved.project.path())
            .unwrap()
            .document()
            .name,
        "Renamed project"
    );
    let (reopened, _) = workflow::open(target).await.unwrap();
    assert_eq!(reopened.document, saved.session.document);
}

#[tokio::test]
async fn invalid_dirty_project_prevents_standalone_scene_writes() {
    let directory = Directory::new();
    let mut current = directory.project().await;
    let manifest_bytes = std::fs::read(current.project.path()).unwrap();
    current.project.document_mut().startup_scene = Some(SceneId::new());
    let target = directory.0.join("should-not-exist.mythscene");
    let result = project_workspace::save_standalone_scene(
        current.project.clone(),
        EditorSession::new(directory.0.clone()).unwrap(),
        target.clone(),
    )
    .await;
    assert!(result.is_err());
    assert!(!target.exists());
    assert_eq!(
        std::fs::read(current.project.path()).unwrap(),
        manifest_bytes
    );
    assert!(current.project.is_dirty());
}

#[tokio::test]
#[cfg(windows)]
async fn standalone_same_path_catalog_failure_reports_disk_commit_and_keeps_old_session() {
    use std::os::windows::fs::OpenOptionsExt;

    let directory = Directory::new();
    let mut current = directory.project().await;
    let target = directory.0.join("independent.mythscene");
    let (mut standalone, _) = workflow::save(
        EditorSession::new(directory.0.clone()).unwrap(),
        target.clone(),
    )
    .await
    .unwrap();
    let scene_before = std::fs::read(&target).unwrap();
    let mut changed = standalone.document.clone();
    changed.nodes[0].name = Some("Edited standalone node".into());
    standalone.apply_document("Rename object", changed).unwrap();
    current.project.document_mut().name = "Pending project rename".into();
    let document_before = standalone.document.clone();
    let manifest_before = std::fs::read(current.project.path()).unwrap();
    let locked_manifest = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(1)
        .open(current.project.path())
        .unwrap();
    let error = project_workspace::save_standalone_scene(
        current.project.clone(),
        standalone.clone(),
        target.clone(),
    )
    .await
    .err()
    .expect("the catalog replacement is blocked");
    drop(locked_manifest);
    assert!(error.to_string().contains("scene was saved"));
    assert!(error.to_string().contains("catalog could not be saved"));
    assert_ne!(std::fs::read(&target).unwrap(), scene_before);
    assert_eq!(standalone.document, document_before);
    assert!(standalone.is_dirty());
    assert!(current.project.is_dirty());
    assert_eq!(
        std::fs::read(current.project.path()).unwrap(),
        manifest_before
    );
    let written = SceneDocument::read_from_file(&target).unwrap();
    assert_eq!(
        written.nodes[0].name.as_deref(),
        Some("Edited standalone node")
    );
}
