//! Real checked-in showcase resources exercise authoring, save and reopen.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use myth_editor::scene::session::EditorSession;
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_editor::demo_support::scenes::ShowcasePreset;
use myth_editor::scene::workflow;
use myth_scene_io::{AssetDocument, MaterialDocument, TextureDocument};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-showcase-roundtrip-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-showcase-roundtrip-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn portrait_presets_save_reopen_skin_lut_and_animation() {
    let root = showcase_scenes::bundled_asset_root();
    let model_before = std::fs::read(root.join("cute_girl.glb")).unwrap();
    let directory = Directory::new();
    for preset in [
        ShowcasePreset::PortraitCinematic,
        ShowcasePreset::PortraitStudio,
        ShowcasePreset::PortraitDaylight,
    ] {
        let document = showcase_scenes::build(&root, preset).await.unwrap();
        assert!(document.settings.ssss_enabled);
        assert!(document.assets.contains_key("showcase/skin"));
        let skin = document
            .nodes
            .iter()
            .find(|node| node.name.as_deref() == Some("Object_9"))
            .unwrap();
        let material = &document.assets[&skin.mesh.as_ref().unwrap().material];
        // Snapshot retains the glTF source locator and stores authored changes
        // in its typed override. Replacing this with a bare material would lose
        // the provenance needed by the normal reimport workflow.
        let AssetDocument::Material(MaterialDocument::Gltf {
            uri,
            overrides: Some(material),
            ..
        }) = material
        else {
            panic!("portrait skin must retain its glTF source and authored override");
        };
        assert!(uri.ends_with("cute_girl.glb"));
        let MaterialDocument::Physical(material) = material.as_ref() else {
            panic!("portrait skin is not a physical material");
        };
        assert_eq!(material.sss_profile.as_deref(), Some("showcase/skin"));
        assert_eq!(document.active_camera.as_deref(), Some("showcase/camera"));
        assert_eq!(
            document
                .nodes
                .iter()
                .filter(|node| node.light.is_some())
                .count(),
            3
        );
        assert_eq!(
            document.animation.players["showcase/model"]
                .actions
                .values()
                .filter(|action| action.enabled)
                .count(),
            1
        );
        assert!(!document.animation.skins.is_empty());
        let uses_lut = preset != ShowcasePreset::PortraitDaylight;
        assert_eq!(document.assets.contains_key("showcase/lut"), uses_lut);
        if uses_lut {
            assert!(matches!(
                document.assets["showcase/lut"],
                AssetDocument::Texture(TextureDocument::Lut { .. })
            ));
        }
        let session = EditorSession::from_document(document.clone(), root.clone(), None).unwrap();
        let path = directory.0.join(format!("{}.mythscene", preset.slug()));
        let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
        let (reopened, mut runtime) = workflow::open(path).await.unwrap();
        assert_eq!(saved.document, reopened.document);
        let mut restored = reopened.document.clone();
        restored.rebase_assets(&reopened.asset_base, &root).unwrap();
        let mut expected = document;
        expected.rebase_assets(&root, &root).unwrap();
        assert_eq!(
            restored,
            expected,
            "{} authoring values changed during save",
            preset.label()
        );
        let player = runtime.bindings.nodes["showcase/model"];
        let name = restored.animation.players["showcase/model"]
            .actions
            .iter()
            .find(|(_, action)| action.enabled)
            .unwrap()
            .0;
        showcase_scenes::advance_reference(&mut runtime.scene, 0.5);
        assert!(
            runtime.scene.animation_mixers[player]
                .get_action(name)
                .unwrap()
                .time
                > 0.0
        );
    }
    assert_eq!(
        std::fs::read(root.join("cute_girl.glb")).unwrap(),
        model_before,
        "scene save rewrote the source GLB"
    );
}

#[tokio::test]
async fn orrery_presets_reopen_with_motion_and_preserve_source_materials() {
    let root = showcase_scenes::bundled_asset_root();
    let directory = Directory::new();
    for preset in [
        ShowcasePreset::OrreryCinematic,
        ShowcasePreset::OrreryStudio,
        ShowcasePreset::OrreryDaylight,
    ] {
        let document = showcase_scenes::build(&root, preset).await.unwrap();
        assert!(!document.settings.ssss_enabled);
        let actions = &document.animation.players["showcase/model"].actions;
        assert!(actions[showcase::orrery::ANIMATION].enabled);
        let session = EditorSession::from_document(document.clone(), root.clone(), None).unwrap();
        let path = directory.0.join(format!("{}.mythscene", preset.slug()));
        let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
        let (reopened, _) = workflow::open(path).await.unwrap();
        assert_eq!(saved.document, reopened.document);
        let mut original_runtime = workflow::instantiate_preview(&document, &root)
            .await
            .unwrap();
        let mut reopened_runtime =
            workflow::instantiate_preview(&reopened.document, &reopened.asset_base)
                .await
                .unwrap();
        let before: Vec<_> = document
            .nodes
            .iter()
            .map(|node| {
                original_runtime
                    .scene
                    .node(original_runtime.bindings.nodes[&node.id])
                    .unwrap()
                    .transform
            })
            .collect();
        showcase_scenes::advance_reference(&mut original_runtime.scene, 1.25);
        showcase_scenes::advance_reference(&mut reopened_runtime.scene, 1.25);
        let mut moved = false;
        for (index, node) in document.nodes.iter().enumerate() {
            let original = &original_runtime
                .scene
                .node(original_runtime.bindings.nodes[&node.id])
                .unwrap()
                .transform;
            let reopened = &reopened_runtime
                .scene
                .node(reopened_runtime.bindings.nodes[&node.id])
                .unwrap()
                .transform;
            assert_eq!(original.position, reopened.position);
            assert_eq!(original.rotation, reopened.rotation);
            assert_eq!(original.scale, reopened.scale);
            moved |= original.position.distance(before[index].position) > 1.0e-5
                || original.rotation.dot(before[index].rotation).abs() < 0.99999;
        }
        // Orbiting assemblies move, so this detects a paused startup even
        // when static meshes, lights and the camera are identical after reopen.
        assert!(
            moved,
            "Orrery startup did not animate any translated assembly"
        );
    }
}

#[tokio::test]
async fn a_missing_showcase_source_is_an_error_before_any_scene_is_installed() {
    let directory = Directory::new();
    let error = showcase_scenes::build(&directory.0, ShowcasePreset::PortraitCinematic)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("cute_girl.glb"));
    assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 0);
}
