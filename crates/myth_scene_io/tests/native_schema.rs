use myth_resources::{Image, Texture};
use myth_scene_io::{
    AssetDocument, GeometryDocument, SCENE_VERSION, SceneDocument, TextureDocument,
};

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn native_aliases_share_handles_without_merging_independent_equal_content() {
    let directory =
        std::env::temp_dir().join(format!("myth-native-aliases-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&directory).unwrap();
    let geometry = myth_resources::Geometry::new_box(1.0, 1.0, 1.0);
    std::fs::write(
        directory.join("mesh.myth-geometry"),
        myth_assets::native_geometry::encode_geometry(&geometry).unwrap(),
    )
    .unwrap();
    let image = Image::solid_color([255; 4]);
    std::fs::write(
        directory.join("pixels.myth-image"),
        myth_assets::native_image::encode_image(&image).unwrap(),
    )
    .unwrap();
    let server = myth_assets::AssetServer::new();
    let texture = Texture::new_2d(None, server.images.add(image));
    let settings =
        myth_assets::native_image::NativeTextureSettings::from_texture(&texture).unwrap();
    let mut document = SceneDocument::new();
    for (id, geometry_id) in [
        ("a", "shared"),
        ("alias", "shared"),
        ("independent", "other"),
    ] {
        document.assets.insert(
            id.into(),
            AssetDocument::Geometry(GeometryDocument::Native {
                uri: "mesh.myth-geometry".into(),
                geometry_id: geometry_id.into(),
            }),
        );
    }
    for (id, image_id, texture_id) in [
        ("t1", "image", "view"),
        ("t2", "image", "view"),
        ("t3", "image", "other-view"),
        ("t4", "other-image", "separate"),
    ] {
        document.assets.insert(
            id.into(),
            AssetDocument::Texture(TextureDocument::Native {
                uri: "pixels.myth-image".into(),
                image_id: image_id.into(),
                texture_id: texture_id.into(),
                settings: settings.clone(),
            }),
        );
    }
    let mut loaded = document.instantiate(&directory).await.unwrap();
    let path = directory.join("aliases.myth-scene.json");
    loaded.save_to_file(&path).unwrap();
    drop(loaded);
    let mut loaded = SceneDocument::load_from_file(&path).await.unwrap();
    let assets = &loaded.bindings.assets;
    assert_eq!(assets.geometries["a"], assets.geometries["alias"]);
    assert_ne!(assets.geometries["a"], assets.geometries["independent"]);
    assert_eq!(assets.textures["t1"], assets.textures["t2"]);
    assert_ne!(assets.textures["t1"], assets.textures["t3"]);
    let image_id = |id: &str| {
        loaded
            .assets
            .textures
            .get(assets.textures[id])
            .unwrap()
            .image
    };
    assert_eq!(image_id("t1"), image_id("t3"));
    assert_ne!(image_id("t1"), image_id("t4"));
    loaded.snapshot().unwrap();
    drop(loaded);
    assert_eq!(directory.parent(), Some(std::env::temp_dir().as_path()));
    assert!(
        directory
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("myth-native-aliases-")
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn legacy_documents_upgrade_but_cannot_claim_native_resource_support() {
    let document = SceneDocument::new();
    let mut v2 = serde_json::to_value(&document).unwrap();
    v2["version"] = 2.into();
    assert_eq!(
        SceneDocument::from_json(&v2.to_string()).unwrap().version,
        SCENE_VERSION
    );
    let mut v1 = v2.clone();
    v1["version"] = 1.into();
    for field in ["animation", "behaviors", "world_markers"] {
        v1.as_object_mut().unwrap().remove(field);
    }
    assert_eq!(
        SceneDocument::from_json(&v1.to_string()).unwrap().version,
        SCENE_VERSION
    );
    for mut old in [v1, v2] {
        old["assets"]["mesh"] =
            serde_json::to_value(AssetDocument::Geometry(GeometryDocument::Native {
                uri: "mesh.myth-geometry".into(),
                geometry_id: "mesh".into(),
            }))
            .unwrap();
        assert!(
            SceneDocument::from_json(&old.to_string())
                .unwrap_err()
                .to_string()
                .contains("version 3")
        );
    }
}

#[test]
fn shared_native_identities_cannot_describe_conflicting_resources() {
    let mut document = SceneDocument::new();
    for (id, uri) in [("a", "a.myth-geometry"), ("b", "b.myth-geometry")] {
        document.assets.insert(
            id.into(),
            AssetDocument::Geometry(GeometryDocument::Native {
                uri: uri.into(),
                geometry_id: "shared".into(),
            }),
        );
    }
    assert!(
        document
            .validate()
            .unwrap_err()
            .to_string()
            .contains("geometry identity")
    );
    document.assets.clear();
    let assets = myth_assets::AssetServer::new();
    let image = assets.images.add(Image::solid_color([255; 4]));
    let texture = Texture::new_2d(None, image);
    let settings =
        myth_assets::native_image::NativeTextureSettings::from_texture(&texture).unwrap();
    for (id, uri) in [("a", "a.myth-image"), ("b", "b.myth-image")] {
        document.assets.insert(
            id.into(),
            AssetDocument::Texture(TextureDocument::Native {
                uri: uri.into(),
                image_id: "shared-image".into(),
                texture_id: id.into(),
                settings: settings.clone(),
            }),
        );
    }
    assert!(
        document
            .validate()
            .unwrap_err()
            .to_string()
            .contains("image identity")
    );
    if let Some(AssetDocument::Texture(TextureDocument::Native {
        uri,
        image_id,
        texture_id,
        ..
    })) = document.assets.get_mut("b")
    {
        *uri = "a.myth-image".into();
        *image_id = "another-image".into();
        *texture_id = "a".into();
    }
    assert!(
        document
            .validate()
            .unwrap_err()
            .to_string()
            .contains("texture identity")
    );
}
