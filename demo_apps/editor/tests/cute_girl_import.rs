//! Real quantized, compressed and skinned showcase asset: editing must preserve
//! every morph target through import, animation preview and native scene files.
#![cfg(not(target_arch = "wasm32"))]

use std::path::PathBuf;

use myth::resources::Input;
use myth_editor::animation::preview::PreviewCommand;
use myth_editor::animation::preview::PreviewController;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{AssetDocument, GeometryDocument, LoadedScene};

fn verify_morph_geometry(loaded: &LoadedScene) {
    let mut has_dense_face = false;
    for (id, weights) in &loaded.bindings.animation.morph_weights {
        let mesh = loaded.scene.mesh(loaded.bindings.nodes[id]).unwrap();
        let geometry = loaded.assets.geometries.get(mesh.geometry).unwrap();
        assert_eq!(geometry.morph_target_count() as usize, weights.len());
        assert!(geometry.morph_vertex_count() > 0);
        has_dense_face |= weights.len() == 152;
        for attributes in geometry.morph_attributes.values() {
            assert_eq!(attributes.len(), weights.len());
            for attribute in attributes {
                let values = decode_values(attribute.data.as_ref().unwrap().as_slice());
                assert!(values.iter().all(|value| value.is_finite()));
            }
        }
    }
    assert!(
        has_dense_face,
        "the fixture must retain all 152 facial targets"
    );
}

fn decode_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
        .collect()
}

#[tokio::test]
async fn showcase_cute_girl_import_preview_save_and_reopen_keep_quantized_morphs() {
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let source = repository.join("examples/assets/cute_girl.glb");
    let original = std::fs::read(&source).unwrap();
    let (session, editing) =
        workflow::import(EditorSession::new(repository).unwrap(), source.clone())
            .await
            .expect("the compressed, quantized cute_girl model must import into an editable scene");
    verify_morph_geometry(&editing);
    let authored_animation = session.document.animation.clone();
    let player = session.selected.clone().unwrap();
    let (action, settings) = authored_animation.players[&player]
        .actions
        .iter()
        .next()
        .unwrap();
    let duration = authored_animation.clips[&settings.clip].duration;
    let mut preview = workflow::instantiate_preview(&session.document, &session.asset_base)
        .await
        .unwrap();
    let mut controller = PreviewController::default();
    controller
        .apply(
            PreviewCommand::Seek {
                player,
                action: action.clone(),
                time: duration * 0.5,
            },
            &mut preview,
            &Input::default(),
        )
        .unwrap();
    preview.scene.prepare_render();
    verify_morph_geometry(&preview);
    assert_eq!(session.document.animation, authored_animation);

    let directory = Directory::new();
    let path = directory.0.join("portrait.myth-scene.json");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    let (reopened, runtime) = workflow::open(path.clone()).await.unwrap();
    verify_morph_geometry(&runtime);
    assert_eq!(saved.document.animation, authored_animation);
    assert_eq!(reopened.document.animation, authored_animation);
    assert_eq!(saved.document, reopened.document);
    assert!(reopened.document.assets.values().any(|asset| matches!(
        asset,
        AssetDocument::Geometry(GeometryDocument::GltfPrimitive { .. })
    )));
    assert_eq!(
        std::fs::read(source).unwrap(),
        original,
        "saving preserves the external GLB"
    );

    // Existing editor projects retain version-4 native animation descriptors
    // and historical import metadata. Opening migrates the outer scene without
    // regenerating the imported baseline from the current GLB or edited scene.
    let mut legacy: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    legacy["version"] = 4.into();
    for record in legacy["editor_metadata"]["myth.reimport.v1"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        record["baseline"]["version"] = 4.into();
    }
    let historical_metadata = legacy["editor_metadata"].clone();
    std::fs::write(&path, serde_json::to_vec(&legacy).unwrap()).unwrap();
    let (migrated, runtime) = workflow::open(path).await.unwrap();
    assert_eq!(migrated.document.version, myth_scene_io::SCENE_VERSION);
    assert_eq!(migrated.document.animation, authored_animation);
    assert_eq!(
        serde_json::to_value(&migrated.document.editor_metadata).unwrap(),
        historical_metadata
    );
    verify_morph_geometry(&runtime);
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("myth-cute-girl-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
