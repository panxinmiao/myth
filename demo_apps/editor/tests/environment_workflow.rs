//! Real HDR imports, scoped environment changes and new-light persistence.
#![cfg(not(target_arch = "wasm32"))]
// Exact comparisons guard untouched settings and authored light parameters.
#![allow(clippy::float_cmp)]

use std::path::{Path, PathBuf};

use myth::resources::{ColorSpace, PixelFormat, texture::TextureSource};
use myth::scene::{BackgroundMode, ProceduralSkyParams, Scene};
use myth_editor::ui::render_settings::EnvironmentImportTarget;
use myth_editor::scene::session::AddKind;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AssetDocument, BackgroundDocument, BackgroundMappingDocument, LightDocument, LightKindDocument,
    LoadedScene, SceneDocument, SceneSettingsDocument, ShadowFilterDocument, TextureDocument,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-environment-workflow-{}",
            uuid::Uuid::new_v4()
        ));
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
                .starts_with("myth-editor-environment-workflow-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn hdr_fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assets/envs/spruit_sunrise_1k.hdr")
}

fn assert_loaded_hdr(loaded: &LoadedScene, id: &str) {
    let texture = loaded
        .assets
        .textures
        .get(loaded.bindings.assets.textures[id])
        .unwrap();
    assert_eq!(texture.color_space, ColorSpace::Linear);
    let image = loaded.assets.images.get(texture.image).unwrap();
    assert_eq!(image.format, PixelFormat::Rgba16Float);
    assert_eq!([image.width, image.height], [1024, 512]);
}

fn assert_runtime_environment(loaded: &mut LoadedScene, settings: &SceneSettingsDocument) {
    assert_eq!(loaded.snapshot().unwrap().settings, *settings);
    assert_eq!(
        loaded.scene.environment.source_env_map,
        settings
            .environment
            .texture
            .as_ref()
            .map(|id| TextureSource::Asset(loaded.bindings.assets.textures[id]))
    );
    if let BackgroundDocument::Texture { texture, .. } = &settings.background {
        let BackgroundMode::Texture { source, .. } = loaded.scene.background.mode() else {
            panic!("panorama background should reach runtime");
        };
        assert_eq!(
            *source,
            TextureSource::Asset(loaded.bindings.assets.textures[texture])
        );
    }
}

#[tokio::test]
async fn hdr_destinations_preserve_other_settings_and_survive_undo_save_as_and_reopen() {
    let directory = Directory::new();
    let source = directory.child("source");
    let authoring = directory.child("authoring");
    let destination = directory.child("saved");
    let imported_path = source.join("imported.hdr");
    std::fs::copy(hdr_fixture(), &imported_path).unwrap();
    std::fs::copy(hdr_fixture(), authoring.join("existing.hdr")).unwrap();
    let original_bytes = std::fs::read(&imported_path).unwrap();

    for (index, target) in [
        EnvironmentImportTarget::Ibl,
        EnvironmentImportTarget::Background,
        EnvironmentImportTarget::Both,
    ]
    .into_iter()
    .enumerate()
    {
        let mut starter = EditorSession::new(authoring.clone()).unwrap();
        // Existing IBL and background deliberately share one *different* HDR
        // source, proving that single-target imports retain the other binding.
        starter.document.assets.insert(
            "existing-map".into(),
            AssetDocument::Texture(TextureDocument::Hdr {
                uri: "existing.hdr".into(),
            }),
        );
        let settings = &mut starter.document.settings;
        settings.environment.texture = Some("existing-map".into());
        settings.environment.ambient = [0.11, 0.22, 0.33];
        settings.environment.intensity = 2.3;
        settings.environment.rotation = 0.7;
        settings.environment.base_cube_size = 128;
        settings.environment.pmrem_size = 64;
        settings.background = BackgroundDocument::Texture {
            texture: "existing-map".into(),
            rotation: -0.2,
            intensity: 0.45,
            mapping: BackgroundMappingDocument::Equirectangular,
        };
        settings.background_uniforms.rotation = 1.2;
        settings.background_uniforms.intensity = 0.8;
        settings.tone_mapping.exposure = 1.6;
        settings.tone_mapping.saturation = 0.8;
        settings.bloom.enabled = true;
        settings.bloom.strength = 0.27;
        settings.ssao.radius = 0.6;
        starter.document.validate().unwrap();
        let original = starter.document.clone();
        let original_selection = starter.selected.clone();
        let (mut session, mut loaded) = workflow::import_texture_with_target(
            starter.clone(),
            imported_path.clone(),
            true,
            Some(target),
        )
        .await
        .unwrap();
        assert_eq!(starter.document, original);
        assert_eq!(session.selected, original_selection);
        assert_eq!(session.undo_label(), Some("Import texture"));
        let ids: Vec<_> = session
            .document
            .assets
            .keys()
            .filter(|id| !original.assets.contains_key(*id))
            .cloned()
            .collect();
        assert_eq!(ids.len(), 1);
        let imported = &ids[0];
        assert!(matches!(
            &session.document.assets[imported],
            AssetDocument::Texture(TextureDocument::Hdr { .. })
        ));
        assert_loaded_hdr(&loaded, imported);
        assert_loaded_hdr(&loaded, "existing-map");

        let mut expected = original.settings.clone();
        if matches!(
            target,
            EnvironmentImportTarget::Ibl | EnvironmentImportTarget::Both
        ) {
            expected.environment.texture = Some(imported.clone());
        }
        if matches!(
            target,
            EnvironmentImportTarget::Background | EnvironmentImportTarget::Both
        ) {
            expected.background = BackgroundDocument::Texture {
                texture: imported.clone(),
                rotation: 1.2,
                intensity: 0.8,
                mapping: BackgroundMappingDocument::Equirectangular,
            };
        }
        assert_eq!(session.document.settings, expected);
        assert_eq!(session.document.nodes, original.nodes);
        assert_eq!(session.document.animation, original.animation);
        assert_runtime_environment(&mut loaded, &expected);
        let authored = session.document.clone();
        assert!(session.undo());
        assert_eq!(session.document, original);
        assert!(session.redo());
        assert_eq!(session.document, authored);
        drop(loaded);

        let path = destination.join(format!("environment-{index}.myth-scene.json"));
        let (mut saved, _) = workflow::save(session, path.clone()).await.unwrap();
        assert!(!saved.is_dirty());
        assert_eq!(saved.document.settings, expected);
        let AssetDocument::Texture(TextureDocument::Hdr { uri }) = &saved.document.assets[imported]
        else {
            panic!("external HDR must retain its source reference");
        };
        assert_eq!(uri, "../source/imported.hdr");
        assert!(saved.undo());
        assert_eq!(saved.document.settings, original.settings);
        assert!(saved.is_dirty());
        assert!(saved.redo());
        assert_eq!(saved.document.settings, expected);
        assert!(!saved.is_dirty());
        let (reopened, mut loaded) = workflow::open(path).await.unwrap();
        assert_eq!(reopened.document.settings, expected);
        assert_loaded_hdr(&loaded, imported);
        assert_runtime_environment(&mut loaded, &expected);
        assert_eq!(std::fs::read(&imported_path).unwrap(), original_bytes);
    }
}

#[tokio::test]
async fn procedural_sky_rejects_single_target_imports_without_polluting_the_open_session() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let mut sky_scene = Scene::new();
    sky_scene
        .background
        .set_mode(BackgroundMode::Procedural(ProceduralSkyParams::default()));
    session.document.settings.background = SceneSettingsDocument::capture(&sky_scene, |_| {
        unreachable!("default sky has no texture references")
    })
    .unwrap()
    .background;
    session.add(AddKind::Empty).unwrap();
    session.add(AddKind::PointLight).unwrap();
    assert!(session.undo());
    let before = session.document.clone();
    let selection = session.selected.clone();
    let revision = session.revision();
    let undo = session.undo_label().map(str::to_owned);
    let redo = session.redo_label().map(str::to_owned);
    for target in [
        EnvironmentImportTarget::Ibl,
        EnvironmentImportTarget::Background,
    ] {
        let result = workflow::import_texture_with_target(
            session.clone(),
            hdr_fixture(),
            true,
            Some(target),
        )
        .await;
        let Err(error) = result else {
            panic!("single-target import must report the procedural-sky conflict");
        };
        assert!(error.to_string().contains("Procedural sky"));
        assert_eq!(session.document, before);
        assert_eq!(session.selected, selection);
        assert_eq!(session.revision(), revision);
        assert_eq!(session.undo_label(), undo.as_deref());
        assert_eq!(session.redo_label(), redo.as_deref());
    }
    // The explicitly requested Both operation can replace sky and lighting in
    // one undoable edit, with no transient state in the caller's open scene.
    let (mut imported, mut loaded) = workflow::import_texture_with_target(
        session.clone(),
        hdr_fixture(),
        true,
        Some(EnvironmentImportTarget::Both),
    )
    .await
    .unwrap();
    let texture = imported
        .document
        .settings
        .environment
        .texture
        .as_ref()
        .unwrap();
    assert!(
        matches!(&imported.document.settings.background, BackgroundDocument::Texture { texture: background, .. } if background == texture)
    );
    assert_loaded_hdr(&loaded, texture);
    assert_runtime_environment(&mut loaded, &imported.document.settings);
    assert_eq!(session.document, before);
    assert!(imported.undo());
    assert_eq!(imported.document, before);
    assert!(imported.redo());
    assert!(matches!(
        imported.document.settings.background,
        BackgroundDocument::Texture { .. }
    ));
}

#[tokio::test]
async fn added_spot_and_rectangle_lights_preserve_kinds_parameters_shadows_and_history() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let initial = session.document.clone();
    let spot = session.add(AddKind::SpotLight).unwrap();
    let after_spot = session.document.clone();
    let rect = session.add(AddKind::RectAreaLight).unwrap();
    let added = session.document.clone();
    assert_eq!(session.selected.as_deref(), Some(rect.as_str()));
    let light = |document: &SceneDocument, id: &str| {
        document
            .nodes
            .iter()
            .find(|node| node.id == id)
            .unwrap()
            .light
            .clone()
            .unwrap()
    };
    assert!(
        matches!(light(&added, &spot).kind, LightKindDocument::Spot { range, inner_cone, outer_cone } if range == 15.0 && inner_cone == 20.0_f32.to_radians() && outer_cone == 35.0_f32.to_radians())
    );
    assert!(matches!(
        light(&added, &rect).kind,
        LightKindDocument::RectArea {
            width: 2.0,
            height: 1.0,
            range: 15.0
        }
    ));
    assert!(session.undo());
    assert_eq!(session.document, after_spot);
    assert!(session.undo());
    assert_eq!(session.document, initial);
    assert!(session.redo());
    assert!(session.redo());
    assert_eq!(session.document, added);
    let mut tuned = added.clone();
    for node in &mut tuned.nodes {
        if node.id != spot && node.id != rect {
            continue;
        }
        let light = node.light.as_mut().unwrap();
        light.color = [0.4, 0.7, 0.9];
        light.intensity = 42.0;
        light.cast_shadows = true;
        let shadow = light.shadow.as_mut().unwrap();
        shadow.bias = 0.002;
        shadow.normal_bias = 0.03;
        shadow.map_size = 512;
        shadow.filter = ShadowFilterDocument::Pcss;
        shadow.light_radius = 0.25;
        light.kind = if node.id == spot {
            LightKindDocument::Spot {
                range: 24.0,
                inner_cone: 0.22,
                outer_cone: 0.55,
            }
        } else {
            LightKindDocument::RectArea {
                width: 3.2,
                height: 1.4,
                range: 32.0,
            }
        };
    }
    session
        .apply_document("Tune lights and shadows", tuned.clone())
        .unwrap();
    assert!(session.undo());
    assert_eq!(session.document, added);
    assert!(session.redo());
    assert_eq!(session.document, tuned);
    assert_eq!(session.document.settings, initial.settings);
    let path = directory.0.join("lights.myth-scene.json");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    let (reopened, loaded) = workflow::open(path).await.unwrap();
    assert!(!saved.is_dirty() && !reopened.is_dirty());
    for id in [&spot, &rect] {
        let expected = light(&tuned, id);
        assert_eq!(light(&reopened.document, id), expected);
        assert_eq!(
            LightDocument::from_runtime(&loaded.scene.lights[loaded.node(id).unwrap()]).unwrap(),
            expected
        );
        assert_eq!(
            reopened
                .document
                .nodes
                .iter()
                .find(|node| node.id == *id)
                .unwrap()
                .transform,
            tuned
                .nodes
                .iter()
                .find(|node| node.id == *id)
                .unwrap()
                .transform
        );
    }
}
