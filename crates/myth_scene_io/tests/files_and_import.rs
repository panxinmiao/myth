#![cfg(not(target_arch = "wasm32"))]
// Persistence compares exact authored scalar values.
#![allow(clippy::float_cmp)]

#[cfg(feature = "gltf")]
use std::path::Path;
use std::path::PathBuf;

#[cfg(feature = "gltf")]
use myth_scene_io::{AssetDocument, TextureDocument};
use myth_scene_io::{NodeDocument, SCENE_VERSION, SceneDocument};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-scene-io-files-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-scene-io-files-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn rebasing_absolute_sources_respects_directory_spelling_and_identity() {
    use myth_scene_io::{AssetDocument, TextureDocument};

    let dir = Directory::new();
    let upper = dir.0.join("Content");
    let lower = dir.0.join("content");
    std::fs::create_dir(&upper).unwrap();
    let distinct = !lower.exists();
    if distinct {
        std::fs::create_dir(&lower).unwrap();
    }
    let destination = upper.join("saved");
    std::fs::create_dir(&destination).unwrap();
    let mut document = SceneDocument::new();
    document.assets.insert(
        "lut".into(),
        AssetDocument::Texture(TextureDocument::Lut {
            uri: lower.join("identity.cube").to_string_lossy().into_owned(),
        }),
    );
    document.rebase_assets(&dir.0, &destination).unwrap();
    let AssetDocument::Texture(TextureDocument::Lut { uri }) = &document.assets["lut"] else {
        unreachable!()
    };
    assert_eq!(
        uri,
        if distinct {
            "../../content/identity.cube"
        } else {
            "../identity.cube"
        }
    );
}

#[test]
#[cfg(unix)]
fn rebasing_through_an_alias_keeps_links_below_the_scene_directory() {
    use myth_scene_io::{AssetDocument, TextureDocument};
    use std::os::unix::fs::symlink;

    let dir = Directory::new();
    let physical = dir.0.join("volume/private");
    let project = physical.join("project");
    let destination = project.join("scenes");
    std::fs::create_dir_all(&destination).unwrap();
    let assets = project.join("assets");
    std::fs::create_dir(&assets).unwrap();
    symlink(&assets, project.join("current")).unwrap();
    let alias = dir.0.join("workspace");
    symlink(&physical, &alias).unwrap();

    let mut document = SceneDocument::new();
    document.assets.insert(
        "lut".into(),
        AssetDocument::Texture(TextureDocument::Lut {
            uri: alias
                .join("project/current/missing.cube")
                .to_string_lossy()
                .into_owned(),
        }),
    );
    document.assets.insert(
        "relative".into(),
        AssetDocument::Texture(TextureDocument::Lut {
            uri: "../../../workspace/project/current/second.cube".into(),
        }),
    );
    document.rebase_assets(&project, &destination).unwrap();
    let AssetDocument::Texture(TextureDocument::Lut { uri }) = &document.assets["lut"] else {
        unreachable!()
    };
    assert_eq!(uri, "../current/missing.cube");
    let AssetDocument::Texture(TextureDocument::Lut { uri }) = &document.assets["relative"] else {
        unreachable!()
    };
    assert_eq!(uri, "../../../../workspace/project/current/second.cube");
}

#[test]
fn duplicate_json_keys_are_rejected_before_map_entries_can_be_lost() {
    let original = SceneDocument::new().to_json().unwrap();
    let version = format!("\"version\": {SCENE_VERSION}");
    let duplicate_version = original.replacen(&version, &format!("{version}, {version}"), 1);
    assert_ne!(original, duplicate_version);
    assert!(
        SceneDocument::from_json(&duplicate_version)
            .unwrap_err()
            .to_string()
            .contains("duplicate JSON key")
    );
    let source = r#"{"kind":"geometry","data":{"type":"box","size":[1,1,1]}}"#;
    let duplicate_asset = original.replacen(
        "\"assets\": {}",
        &format!("\"assets\": {{\"same\":{source},\"same\":{source}}}"),
        1,
    );
    assert_ne!(original, duplicate_asset);
    assert!(
        SceneDocument::from_json(&duplicate_asset)
            .unwrap_err()
            .to_string()
            .contains("duplicate JSON key")
    );
}

#[test]
fn runtime_bindings_cannot_cross_scene_identity_boundaries() {
    let first = myth_scene::Scene::new();
    let second = myth_scene::Scene::new();
    let assets = myth_assets::AssetServer::new();
    let mut bindings = myth_scene_io::SceneBindings::default();
    myth_scene_io::capture_scene(&first, &assets, &mut bindings).unwrap();
    assert!(matches!(
        myth_scene_io::capture_scene(&second, &assets, &mut bindings),
        Err(myth_scene_io::SceneIoError::Invalid(_))
    ));
}

#[cfg(not(feature = "3dgs"))]
#[test]
fn unified_runtime_gaussians_require_the_scene_io_codec() {
    let mut scene = myth_scene::Scene::new();
    scene.add_gaussian_asset("scan", myth_resources::GaussianAssetHandle::default());
    let error = myth_scene_io::capture_scene(
        &scene,
        &myth_assets::AssetServer::new(),
        &mut myth_scene_io::SceneBindings::default(),
    )
    .unwrap_err();
    assert!(matches!(error, myth_scene_io::SceneIoError::Unsupported(_)));
}

#[cfg(not(feature = "debug_view"))]
#[test]
fn unified_runtime_debug_settings_require_the_scene_io_codec() {
    let mut scene = myth_scene::Scene::new();
    let mut camera = myth_scene::Camera::new_perspective(60., 1.5, 0.1);
    // A custom scale is authored even while the diagnostic mode is disabled.
    camera.debug_view.custom_scale = 42.;
    scene.add_camera(camera);
    let error = myth_scene_io::capture_scene(
        &scene,
        &myth_assets::AssetServer::new(),
        &mut myth_scene_io::SceneBindings::default(),
    )
    .unwrap_err();
    assert!(matches!(error, myth_scene_io::SceneIoError::Unsupported(_)));
}

#[test]
fn invalid_save_preserves_existing_file_and_replacement_works() {
    let dir = Directory::new();
    let path = dir.0.join("scene.myth-scene.json");
    let mut document = SceneDocument::new();
    document.save_to_file(&path).unwrap();
    let original = std::fs::read(&path).unwrap();
    document.version = 999;
    assert!(document.save_to_file(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), original);
    document.version = SCENE_VERSION;
    document.nodes.push(NodeDocument::new("new"));
    document.roots.push("new".into());
    document.save_to_file(&path).unwrap();
    assert_eq!(SceneDocument::read_from_file(&path).unwrap(), document);
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
}

#[test]
fn failed_replace_keeps_destination_and_removes_temp_file() {
    let dir = Directory::new();
    let path = dir.0.join("occupied");
    std::fs::create_dir(&path).unwrap();
    std::fs::write(path.join("keep.txt"), "keep").unwrap();
    assert!(SceneDocument::new().save_to_file(&path).is_err());
    assert_eq!(
        std::fs::read_to_string(path.join("keep.txt")).unwrap(),
        "keep"
    );
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
}

#[cfg(feature = "gltf")]
fn write_model(dir: &Path) {
    let positions: [f32; 9] = [-1., 0., 0., 1., 0., 0., 0., 1., 0.];
    let bytes: Vec<u8> = positions.into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::write(dir.join("mesh.bin"), bytes).unwrap();
    image::RgbaImage::from_pixel(2, 2, image::Rgba([123, 45, 67, 255]))
        .save(dir.join("albedo.png"))
        .unwrap();
    let gltf = serde_json::json!({
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "mesh.bin", "byteLength": 36}],
        "bufferViews": [{"buffer":0,"byteLength":36}],
        "accessors": [{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-1,0,0],"max":[1,1,0]}],
        "images": [{"uri":"albedo.png"}],
        "samplers": [{"magFilter":9728,"minFilter":9728,"wrapS":33071,"wrapT":33648}],
        "textures": [{"source":0,"sampler":0}],
        "materials": [{"name":"paint","pbrMetallicRoughness":{"baseColorTexture":{"index":0},"roughnessFactor":0.4,"metallicFactor":0.6}}],
        "meshes": [{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "nodes": [{"name":"parent","mesh":0,"children":[1]}, {"name":"child","mesh":0,"translation":[3,0,0]}],
        "scenes": [{"nodes":[0]}], "scene":0
    });
    std::fs::write(dir.join("model.gltf"), serde_json::to_vec(&gltf).unwrap()).unwrap();
}

#[cfg(feature = "gltf")]
#[tokio::test]
async fn textured_gltf_edits_save_as_and_reload_in_fresh_storage() {
    let dir = Directory::new();
    write_model(&dir.0);
    let destination = dir.0.join("saved elsewhere");
    std::fs::create_dir(&destination).unwrap();
    let mut document = SceneDocument::new();
    document
        .import_gltf("model.gltf", &dir.0, "model")
        .await
        .unwrap();
    let mut loaded = document.instantiate(&dir.0).await.unwrap();
    let model_node = loaded.node("model/node/0").unwrap();
    loaded.scene.edit_node(model_node).set_position(4., 5., 6.);
    let mesh = loaded.scene.mesh(model_node).unwrap();
    let handle = mesh.material;
    let shared_geometry = mesh.geometry;
    // The engine glTF importer can allocate geometry per node. Make sharing an
    // explicit runtime edit, then prove that persistence retains that sharing.
    let child_node = loaded.node("model/node/1").unwrap();
    loaded.scene.mesh_mut(child_node).unwrap().geometry = shared_geometry;
    let material = loaded.assets.materials.get(handle).unwrap();
    if let myth_resources::MaterialType::Physical(value) = &material.data {
        value.uniforms_mut().roughness = 0.83;
        value.uniforms_mut().color = glam::Vec4::new(0.2, 0.4, 0.7, 1.);
    } else {
        panic!("expected imported physical material");
    }
    drop(material);
    let mut expected = loaded.snapshot().unwrap();
    assert!(
        expected
            .assets
            .values()
            .any(|a| matches!(a, AssetDocument::Texture(TextureDocument::Gltf { .. })))
    );
    let path = destination.join("scene.myth-scene.json");
    loaded.save_to_file(&path).unwrap();
    // A second save uses original provenance; rebasing must not accumulate.
    let first_bytes = std::fs::read(&path).unwrap();
    loaded.save_to_file(&path).unwrap();
    assert_eq!(first_bytes, std::fs::read(&path).unwrap());
    expected.rebase_assets(&dir.0, &destination).unwrap();
    drop(loaded);
    let mut reopened = SceneDocument::load_from_file(&path).await.unwrap();
    assert_eq!(reopened.snapshot().unwrap(), expected);
    let parent = reopened.node("model/node/0").unwrap();
    let child = reopened.node("model/node/1").unwrap();
    assert_eq!(reopened.scene.node(child).unwrap().parent(), Some(parent));
    let left = reopened.scene.mesh(parent).unwrap();
    let right = reopened.scene.mesh(child).unwrap();
    assert_eq!(left.material, right.material);
    assert_eq!(left.geometry, right.geometry);
    let material = reopened.assets.materials.get(left.material).unwrap();
    if let myth_resources::MaterialType::Physical(value) = &material.data {
        assert_eq!(value.uniforms().roughness, 0.83);
        let texture = value.map().unwrap();
        let texture = reopened.assets.textures.get(texture).unwrap();
        let image = reopened.assets.images.get(texture.image).unwrap();
        assert_eq!(image.width, 2);
    }
}

#[cfg(feature = "gltf")]
#[tokio::test]
async fn invalid_or_colliding_import_leaves_document_unchanged() {
    let dir = Directory::new();
    write_model(&dir.0);
    let mut document = SceneDocument::new();
    document
        .import_gltf("model.gltf", &dir.0, "model")
        .await
        .unwrap();
    let previous = document.clone();
    assert!(
        document
            .import_gltf("model.gltf", &dir.0, "model")
            .await
            .is_err()
    );
    assert_eq!(document, previous);
    assert!(
        document
            .import_gltf("missing.gltf", &dir.0, "other")
            .await
            .is_err()
    );
    assert_eq!(document, previous);
}
