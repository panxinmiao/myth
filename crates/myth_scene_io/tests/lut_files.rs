#![cfg(not(target_arch = "wasm32"))]

use std::path::PathBuf;

use myth_resources::{ColorSpace, ImageDimension, PixelFormat};
use myth_scene_io::{AssetDocument, SceneDocument, SceneFileDocument, TextureDocument};

fn document(uri: &str) -> SceneDocument {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "look".into(),
        AssetDocument::Texture(TextureDocument::Lut { uri: uri.into() }),
    );
    document.settings.tone_mapping.lut_texture = Some("look".into());
    document.settings.tone_mapping.lut_contribution = 0.75;
    document
}

#[tokio::test]
async fn external_cube_and_binary_luts_keep_source_paths_and_pixels_through_save_as() {
    let directory = Directory::new();
    let destination = directory.0.join("scenes");
    std::fs::create_dir(&destination).unwrap();
    let mut cube = "LUT_3D_SIZE 2\n".to_owned();
    cube.push_str(&"1 0 0\n".repeat(8));
    let binary = [0_u8, 60, 0, 0, 0, 0, 0, 60].repeat(8);
    for (file, bytes) in [
        ("look.cube", cube.into_bytes()),
        ("look.bin", binary.clone()),
    ] {
        let path = directory.0.join(file);
        std::fs::write(&path, &bytes).unwrap();
        let authored = document(file);
        let mut loaded = authored.instantiate(&directory.0).await.unwrap();
        let texture = loaded
            .assets
            .textures
            .get(loaded.bindings.assets.textures["look"])
            .unwrap();
        assert_eq!(texture.color_space, ColorSpace::Linear);
        let image = loaded.assets.images.get(texture.image).unwrap();
        assert_eq!(image.dimension, ImageDimension::D3);
        assert_eq!((image.width, image.height, image.depth), (2, 2, 2));
        assert_eq!(image.format, PixelFormat::Rgba16Float);
        image
            .with_data(|data| assert_eq!(data, binary.as_slice()))
            .unwrap();
        assert_eq!(loaded.snapshot().unwrap(), authored);

        let saved_path = destination.join(format!("{file}.myth-scene.json"));
        loaded.save_to_file(&saved_path).unwrap();
        let saved = SceneDocument::read_from_file(&saved_path).unwrap();
        let expected_source = AssetDocument::Texture(TextureDocument::Lut {
            uri: format!("../{file}"),
        });
        assert_eq!(saved.assets["look"], expected_source);
        let mut reopened = SceneDocument::load_from_file(&saved_path).await.unwrap();
        assert_eq!(reopened.snapshot().unwrap(), saved);
        assert_eq!(
            std::fs::read(path).unwrap(),
            bytes,
            "save must not rewrite an external LUT"
        );
        let texture = reopened
            .assets
            .textures
            .get(reopened.scene.tone_mapping.lut_texture.unwrap())
            .unwrap();
        let image = reopened.assets.images.get(texture.image).unwrap();
        image
            .with_data(|data| assert_eq!(data, binary.as_slice()))
            .unwrap();
    }
    assert_eq!(
        std::fs::read_dir(destination).unwrap().count(),
        2,
        "external LUTs do not create native image copies"
    );
}

#[tokio::test]
async fn malformed_and_missing_luts_fail_with_asset_context() {
    let directory = Directory::new();
    for (file, bytes) in [
        ("broken.bin", vec![0; 7]),
        ("broken.cube", b"LUT_3D_SIZE 2\n0 0 0\n".to_vec()),
    ] {
        std::fs::write(directory.0.join(file), bytes).unwrap();
        let error = document(file)
            .instantiate(&directory.0)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("LUT texture 'look'"), "{error}");
    }
    assert!(
        document("missing.cube")
            .instantiate(&directory.0)
            .await
            .is_err()
    );
    assert!(document("").validate().is_err());
}

#[test]
fn external_luts_require_version_five_and_participate_in_uri_mapping() {
    let authored = document("look.bin");
    assert_eq!(
        SceneDocument::from_json(&authored.to_json().unwrap()).unwrap(),
        authored
    );
    for version in 1..=4 {
        let mut legacy = serde_json::to_value(&authored).unwrap();
        legacy["version"] = version.into();
        if version == 1 {
            for field in ["animation", "behaviors", "world_markers"] {
                legacy.as_object_mut().unwrap().remove(field);
            }
        }
        for error in [
            SceneDocument::from_json(&legacy.to_string()).unwrap_err(),
            SceneFileDocument::from_json(&legacy.to_string()).unwrap_err(),
        ] {
            assert!(error.to_string().contains("version 5"), "{error}");
        }
    }
    let mut asset = authored.assets["look"].clone();
    asset.map_uris(|uri| Ok(format!("assets/{uri}"))).unwrap();
    assert_eq!(
        asset,
        AssetDocument::Texture(TextureDocument::Lut {
            uri: "assets/look.bin".into()
        })
    );
}

#[test]
fn shader_texture_dimensions_are_validated_before_loading_source_files() {
    use myth_scene_io::{
        BackgroundDocument, BackgroundMappingDocument, MaterialDocument, TextureSlotDocument,
    };
    let authored = document("look.bin");
    let mut wrong_ibl = authored.clone();
    wrong_ibl.settings.environment.texture = Some("look".into());
    assert!(
        wrong_ibl
            .validate()
            .unwrap_err()
            .to_string()
            .contains("IBL environment")
    );
    let mut wrong_background = authored.clone();
    wrong_background.settings.background = BackgroundDocument::Texture {
        texture: "look".into(),
        rotation: 0.0,
        intensity: 1.0,
        mapping: BackgroundMappingDocument::Equirectangular,
    };
    assert!(
        wrong_background
            .validate()
            .unwrap_err()
            .to_string()
            .contains("background")
    );
    let mut wrong_lut = authored.clone();
    wrong_lut.assets.insert(
        "look".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: "look.hdr".into(),
        }),
    );
    assert!(
        wrong_lut
            .validate()
            .unwrap_err()
            .to_string()
            .contains("color grading LUT")
    );
    let mut wrong_material = authored;
    let mut material = MaterialDocument::physical([1.0; 4], 0.5, 0.0);
    let MaterialDocument::Physical(data) = &mut material else {
        unreachable!()
    };
    data.data.textures.insert(
        "map".into(),
        TextureSlotDocument {
            asset: Some("look".into()),
            ..Default::default()
        },
    );
    wrong_material
        .assets
        .insert("material".into(), AssetDocument::Material(material));
    assert!(
        wrong_material
            .validate()
            .unwrap_err()
            .to_string()
            .contains("requires a 2D texture")
    );

    let assets = myth_assets::AssetServer::new();
    let image = assets
        .images
        .add(myth_resources::Image::solid_color([255; 4]));
    wrong_material.settings.tone_mapping.lut_texture = None;
    for dimension in [
        wgpu::TextureViewDimension::D3,
        wgpu::TextureViewDimension::Cube,
        wgpu::TextureViewDimension::D2,
    ] {
        let texture = myth_resources::Texture::new(None, image, dimension);
        wrong_material.assets.insert(
            "look".into(),
            AssetDocument::Texture(TextureDocument::Native {
                uri: "missing.myth-image".into(),
                image_id: "pixels".into(),
                texture_id: "view".into(),
                settings: myth_assets::native_image::NativeTextureSettings::from_texture(&texture)
                    .unwrap(),
            }),
        );
        assert_eq!(
            wrong_material.validate().is_ok(),
            dimension == wgpu::TextureViewDimension::D2
        );
    }
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("myth-lut-files-{}", uuid::Uuid::new_v4()));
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
