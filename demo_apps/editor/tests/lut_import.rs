//! Editor transactions for external color grading sources, using real loaders.
#![cfg(not(target_arch = "wasm32"))]
// Untouched authored values and decoded LUT endpoints must survive exactly.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use myth::resources::{ColorSpace, ImageDimension, PixelFormat};
use myth_editor::scene::session::AddKind;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{AssetDocument, LoadedScene, TextureDocument};

const RED_PIXEL: [u8; 8] = [0, 60, 0, 0, 0, 0, 0, 60];

fn cube_bytes() -> Vec<u8> {
    format!("LUT_3D_SIZE 2\n{}", "1 0 0\n".repeat(8)).into_bytes()
}

fn assert_applied_lut(loaded: &LoadedScene, id: &str) {
    let handle = loaded.bindings.assets.textures[id];
    assert_eq!(loaded.scene.tone_mapping.lut_texture, Some(handle));
    let texture = loaded.assets.textures.get(handle).unwrap();
    assert_eq!(texture.color_space, ColorSpace::Linear);
    assert_eq!(texture.view_dimension, wgpu::TextureViewDimension::D3);
    let image = loaded.assets.images.get(texture.image).unwrap();
    assert_eq!(image.dimension, ImageDimension::D3);
    assert_eq!(image.format, PixelFormat::Rgba16Float);
    assert_eq!([image.width, image.height, image.depth], [2; 3]);
    image
        .with_data(|data| assert_eq!(data, RED_PIXEL.repeat(8)))
        .unwrap();
}

#[tokio::test]
async fn cube_and_binary_imports_apply_in_one_undo_step_and_reopen_as_external_sources() {
    let directory = Directory::new();
    let authoring = directory.child("authoring");
    let sources = directory.child("source");
    let destination = directory.child("saved");
    std::fs::write(authoring.join("original.cube"), cube_bytes()).unwrap();
    for (file, bytes) in [
        ("imported.cube", cube_bytes()),
        ("imported.bin", RED_PIXEL.repeat(8)),
    ] {
        let source = sources.join(file);
        std::fs::write(&source, &bytes).unwrap();
        let mut starter = EditorSession::new(authoring.clone()).unwrap();
        starter.document.assets.insert(
            "old-look".into(),
            AssetDocument::Texture(TextureDocument::Lut {
                uri: "original.cube".into(),
            }),
        );
        starter.document.settings.tone_mapping.lut_texture = Some("old-look".into());
        starter.document.settings.tone_mapping.lut_contribution = 0.35;
        starter.document.settings.tone_mapping.exposure = 1.7;
        starter.document.settings.bloom.enabled = true;
        starter.document.settings.bloom.strength = 0.23;
        let original = starter.document.clone();
        let selection = starter.selected.clone();
        assert!(!starter.can_undo());

        let (mut imported, mut loaded) = workflow::import_lut(starter.clone(), source.clone())
            .await
            .unwrap();
        assert_eq!(starter.document, original);
        assert_eq!(imported.selected, selection);
        assert_eq!(imported.undo_label(), Some("Import color LUT"));
        let id = imported
            .document
            .settings
            .tone_mapping
            .lut_texture
            .clone()
            .unwrap();
        assert_ne!(id, "old-look");
        assert_eq!(imported.document.assets.len(), original.assets.len() + 1);
        assert_eq!(
            imported.document.assets["old-look"],
            original.assets["old-look"]
        );
        assert_eq!(imported.document.nodes, original.nodes);
        assert_eq!(imported.document.animation, original.animation);
        let mut expected = original.settings.clone();
        expected.tone_mapping.lut_texture = Some(id.clone());
        assert_eq!(imported.document.settings, expected);
        assert_eq!(loaded.snapshot().unwrap().settings, expected);
        assert_applied_lut(&loaded, &id);

        let authored = imported.document.clone();
        assert!(imported.undo());
        assert_eq!(imported.document, original);
        assert_eq!(imported.selected, selection);
        assert!(
            !imported.can_undo(),
            "resource insertion and scene binding form one edit"
        );
        let restored = workflow::instantiate_document(&imported.document, &imported.asset_base)
            .await
            .unwrap();
        assert_applied_lut(&restored, "old-look");
        assert!(imported.redo());
        assert_eq!(imported.document, authored);

        let path = destination.join(format!("{file}.myth-scene.json"));
        let (saved, _) = workflow::save(imported, path.clone()).await.unwrap();
        assert!(!saved.is_dirty());
        assert_eq!(saved.document.settings, expected);
        assert_eq!(
            saved.document.assets[&id],
            AssetDocument::Texture(TextureDocument::Lut {
                uri: format!("../source/{file}"),
            })
        );
        let (reopened, mut loaded) = workflow::open(path).await.unwrap();
        assert_eq!(reopened.document, saved.document);
        assert_eq!(loaded.snapshot().unwrap().settings, expected);
        assert_applied_lut(&loaded, &id);
        assert_eq!(std::fs::read(source).unwrap(), bytes);
    }
    assert_eq!(
        std::fs::read_dir(destination).unwrap().count(),
        2,
        "unmodified external LUTs should remain references without native image copies"
    );
}

#[tokio::test]
async fn failed_lut_import_preserves_open_scene_selection_history_and_resource_storage() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    session.add(AddKind::Empty).unwrap();
    session.add(AddKind::PointLight).unwrap();
    assert!(session.undo());
    let document = session.document.clone();
    let selection = session.selected.clone();
    let revision = session.revision();
    let undo = session.undo_label().map(str::to_owned);
    let redo = session.redo_label().map(str::to_owned);
    let dirty = session.is_dirty();
    let mut open = workflow::instantiate_document(&document, &session.asset_base)
        .await
        .unwrap();
    let before = open.snapshot().unwrap();
    let scene_id = open.scene.id();
    let materials = open.bindings.assets.materials.clone();
    for (file, bytes) in [
        ("broken.cube", Some(b"LUT_3D_SIZE 2\n0 0 0\n".to_vec())),
        ("broken.bin", Some(vec![0; 7])),
        ("wrong.txt", Some(cube_bytes())),
        ("missing.cube", None),
    ] {
        let path = directory.0.join(file);
        if let Some(bytes) = bytes {
            std::fs::write(&path, bytes).unwrap();
        }
        let Err(error) = workflow::import_lut(session.clone(), path).await else {
            panic!("invalid LUT '{file}' unexpectedly imported");
        };
        assert!(error.to_string().contains("LUT texture"), "{error}");
        assert_eq!(session.document, document);
        assert_eq!(session.selected, selection);
        assert_eq!(session.revision(), revision);
        assert_eq!(session.undo_label(), undo.as_deref());
        assert_eq!(session.redo_label(), redo.as_deref());
        assert_eq!(session.is_dirty(), dirty);
        assert_eq!(open.scene.id(), scene_id);
        assert_eq!(open.bindings.assets.materials, materials);
        assert_eq!(open.snapshot().unwrap(), before);
    }
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-editor-lut-import-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-editor-lut-import-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
