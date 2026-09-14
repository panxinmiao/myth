//! Built-in demo projects exercise the same project and scene transactions as user work.

use std::path::PathBuf;

use myth_editor::behavior_sources::{self, NewBehaviorSpec};
use myth_editor::project_workspace;
use myth_editor::showcase_scenes::{self, ShowcaseProject};
use myth_project::{ProjectRendererSettings, ProjectSession};
use myth_scene_io::{
    AssetDocument, BehaviorOwnerPolicy, GaussianSourceDocument, GeometryDocument, TextureDocument,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-showcase-projects-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-showcase-projects-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn catalog_has_six_projects_and_seventeen_distinct_scenes() {
    let mut slugs = std::collections::BTreeSet::new();
    let mut total = 0;
    for (template, expected) in ShowcaseProject::ALL.into_iter().zip([3, 3, 2, 2, 3, 4]) {
        assert_eq!(template.presets().len(), expected);
        for preset in template.presets() {
            assert!(slugs.insert(preset.slug()));
            total += 1;
        }
    }
    assert_eq!(total, 17);
}

#[tokio::test]
async fn remaining_projects_save_reopen_switch_and_keep_native_host_registration() {
    let directory = Directory::new();
    let root = showcase_scenes::bundled_asset_root();
    for template in [
        ShowcaseProject::Prism,
        ShowcaseProject::Lantern,
        ShowcaseProject::Grove,
        ShowcaseProject::Lumen,
    ] {
        let path = directory
            .0
            .join(template.slug())
            .join("demo.myth-project.json");
        let install = Box::pin(project_workspace::create_showcase_project(
            path.clone(),
            root.clone(),
            template,
            ProjectRendererSettings {
                anisotropy_clamp: 16,
            },
        ))
        .await
        .unwrap();
        assert_eq!(
            install.project.document().scenes.len(),
            template.presets().len()
        );
        assert_eq!(install.project.document().renderer.anisotropy_clamp, 16);
        assert_eq!(
            install.active_scene,
            install.project.document().startup_scene
        );
        assert!(!install.project.is_dirty());
        assert!(!install.session.is_dirty());
        let rust = install.project.document().rust.as_ref().unwrap();
        let manifest_path = install.project.root().join(&rust.manifest);
        let manifest: toml::Value =
            toml::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        assert_eq!(
            manifest["dependencies"]["showcase"]["features"][0].as_str(),
            Some("editor-support")
        );
        let code = manifest_path.parent().unwrap();
        let original_behaviors = std::fs::read(code.join("src/behaviors.rs")).unwrap();
        let source = std::str::from_utf8(&original_behaviors).unwrap();
        assert!(source.contains("showcase::editor_support::register(&mut registries)?"));
        assert!(source.contains("myth_preview::run_with_extension"));
        let catalog = install.loaded.bindings.registries.behaviors.catalog();
        let created = behavior_sources::create(
            &install.project,
            &NewBehaviorSpec {
                module: "my_scene_behavior".into(),
                type_id: "project.my_scene_behavior".into(),
                display_name: "My scene behavior".into(),
                owner: BehaviorOwnerPolicy::Scene,
            },
            &catalog,
        )
        .unwrap();
        assert!(created.integration.is_none());
        assert_eq!(
            std::fs::read(code.join("src/behaviors.rs")).unwrap(),
            original_behaviors
        );
        let main = std::fs::read_to_string(code.join("src/main.rs")).unwrap();
        assert!(main.contains("generated_behaviors::register"));
        assert!(main.contains("behaviors::run(registries)"));
        let entries = install.project.document().scenes.clone();
        for entry in entries {
            assert!(!entry.path.is_absolute());
            assert_eq!(
                entry.path.components().next().unwrap().as_os_str(),
                "scenes"
            );
            let reopened =
                project_workspace::open_scene(ProjectSession::open(&path).unwrap(), entry.id)
                    .await
                    .unwrap();
            assert_eq!(reopened.active_scene, Some(entry.id));
            assert!(reopened.loaded.behavior_diagnostics.is_empty());
            let scene_path = reopened.session.path.clone().unwrap();
            for asset in reopened.session.document.assets.values() {
                let uri = match asset {
                    AssetDocument::Geometry(GeometryDocument::Native { uri, .. })
                    | AssetDocument::Texture(TextureDocument::Native { uri, .. })
                    | AssetDocument::Gaussian(GaussianSourceDocument::Native { uri }) => Some(uri),
                    _ => None,
                };
                if let Some(uri) = uri {
                    assert!(!std::path::Path::new(uri).is_absolute(), "{uri}");
                    assert!(uri.contains(".mythscene.assets/"), "{uri}");
                    let resolved =
                        std::fs::canonicalize(scene_path.parent().unwrap().join(uri)).unwrap();
                    assert!(
                        resolved
                            .starts_with(std::fs::canonicalize(reopened.project.root()).unwrap())
                    );
                }
            }
            let expected = reopened.session.document.clone();
            let saved = project_workspace::save_scene(
                reopened.project,
                Some(entry.id),
                reopened.session,
                scene_path,
            )
            .await
            .unwrap();
            assert_eq!(saved.session.document, expected);
            let selected = project_workspace::open_project(path.clone(), Some(entry.id))
                .await
                .unwrap();
            assert_eq!(selected.active_scene, Some(entry.id));
            assert_eq!(selected.session.document, expected);
        }
    }
}

#[tokio::test]
async fn project_code_and_any_scene_conflict_are_rejected_before_overwriting() {
    let directory = Directory::new();
    let root = showcase_scenes::bundled_asset_root();
    for conflict in [
        "demo.myth-project.json",
        "code/preserve.txt",
        "scenes/dusk.mythscene",
    ] {
        let target = directory.0.join(uuid::Uuid::new_v4().to_string());
        let existing = target.join(conflict);
        std::fs::create_dir_all(existing.parent().unwrap()).unwrap();
        std::fs::write(&existing, "user-authored content").unwrap();
        let result = Box::pin(project_workspace::create_showcase_project(
            target.join("demo.myth-project.json"),
            root.clone(),
            ShowcaseProject::Prism,
            ProjectRendererSettings::default(),
        ))
        .await;
        assert!(result.is_err());
        assert_eq!(
            std::fs::read_to_string(existing).unwrap(),
            "user-authored content"
        );
        assert!(!target.join("scenes/day.mythscene").exists());
        if conflict != "demo.myth-project.json" {
            assert!(!target.join("demo.myth-project.json").exists());
        }
    }
}

#[tokio::test]
async fn failed_demo_resource_load_does_not_publish_a_project_manifest() {
    let directory = Directory::new();
    let missing_assets = directory.0.join("empty-assets");
    std::fs::create_dir(&missing_assets).unwrap();
    let manifest = directory.0.join("failed/demo.myth-project.json");
    let result = Box::pin(project_workspace::create_showcase_project(
        manifest.clone(),
        missing_assets,
        ShowcaseProject::Grove,
        ProjectRendererSettings::default(),
    ))
    .await;
    assert!(result.is_err());
    assert!(!manifest.exists());
    assert!(!manifest.parent().unwrap().join("code").exists());
}
