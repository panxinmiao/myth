//! Native resources survive complete CPU-server disposal without source assets.
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::float_cmp)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use glam::{Vec2, Vec3, Vec4};
use myth_resources::{
    Attribute, ColorSpace, Geometry, Image, ImageDimension, Material, Mesh, PixelFormat, Texture,
    TextureHandle, TextureSampler, VertexFormat,
};
use myth_scene::{WorldMarker, WorldMarkerBatch};
use myth_scene_io::{
    AssetDocument, GeometryDocument, LoadedScene, SceneBindings, SceneDocument, TextureColorSpace,
    TextureDocument,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-native-resources-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn child(&self, name: &str) -> PathBuf {
        let path = self.0.join(name);
        std::fs::create_dir(&path).unwrap();
        path
    }

    fn move_child(&self, from: &Path, to: &Path) {
        let root = self.0.canonicalize().unwrap();
        assert!(from.canonicalize().unwrap().starts_with(&root));
        assert_eq!(to.parent().unwrap().canonicalize().unwrap(), root);
        assert!(!to.exists());
        std::fs::rename(from, to).unwrap();
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-native-resources-")
        );
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn triangle(scale: f32) -> Geometry {
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(
            &[[0.0_f32, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            VertexFormat::Float32x3,
        ),
    );
    geometry.set_attribute(
        "uv",
        Attribute::new_planar(
            &[[0.0_f32, 0.0], [1.0, 0.0], [0.0, 1.0]],
            VertexFormat::Float32x2,
        ),
    );
    geometry.set_indices(&[0, 1, 2]);
    geometry
        .set_morph_storage_data(
            1,
            3,
            Some(vec![0.0, 0.0, 0.25, 0.0, 0.0, 0.5, 0.0, 0.0, 0.75]),
            None,
            None,
        )
        .unwrap();
    geometry.set_morph_target_names(vec!["lift".into()]);
    geometry.compute_bounding_volume();
    geometry
}

fn pixels() -> Vec<u8> {
    [20, 40, 60, 255].repeat(4)
}

async fn authored_scene(base: &Path) -> LoadedScene {
    let mut loaded = SceneDocument::new().instantiate(base).await.unwrap();
    let image = loaded.assets.images.add(Image::new_dynamic(
        2,
        2,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        pixels(),
    ));
    let shared_color = loaded
        .assets
        .textures
        .add(Texture::new_2d(Some("paint"), image));
    let mut linear_view = Texture::new_2d(Some("linear data"), image);
    linear_view.color_space = ColorSpace::Linear;
    linear_view.sampler = TextureSampler::NEAREST_CLAMP;
    let shared_linear = loaded.assets.textures.add(linear_view);
    // Identical content gets one disk file, but must remain a distinct image.
    let independent_image = loaded.assets.images.add(Image::new_dynamic(
        2,
        2,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        pixels(),
    ));
    let independent = loaded
        .assets
        .textures
        .add(Texture::new_2d(Some("independent"), independent_image));
    loaded.register_texture("paint", shared_color).unwrap();
    loaded.register_texture("linear", shared_linear).unwrap();
    loaded.register_texture("independent", independent).unwrap();
    let geometry = loaded.assets.geometries.add(triangle(1.0));
    loaded.register_geometry("triangle", geometry).unwrap();
    let mut material = Material::new_unlit(Vec4::new(0.2, 0.4, 0.6, 1.0));
    material.as_unlit_mut().unwrap().set_map(Some(shared_color));
    let material = loaded.assets.materials.add(material);
    loaded.register_material("painted", material).unwrap();
    let mut mesh = Mesh::new(geometry, material);
    mesh.name = "Authored triangle".into();
    mesh.init_morph_targets(1, 3);
    mesh.set_morph_target_influence(0, 0.4);
    loaded.scene.add_mesh(mesh);
    loaded.scene.environment.set_env_map(Some(shared_linear));
    loaded.scene.environment.intensity = 1.75;
    loaded
        .scene
        .replace_world_marker_batches(vec![WorldMarkerBatch {
            atlas: Some(shared_color),
            markers: vec![WorldMarker::new(
                31,
                Vec3::new(1.0, 2.0, 3.0),
                Vec2::splat(24.0),
            )],
            ..Default::default()
        }]);
    loaded
}

fn image_pixels(loaded: &LoadedScene, texture: TextureHandle) -> Vec<u8> {
    let texture = loaded.assets.textures.get(texture).unwrap();
    loaded
        .assets
        .images
        .get(texture.image)
        .unwrap()
        .data()
        .unwrap()
        .to_vec()
}

fn sidecar(scene: &Path) -> PathBuf {
    let mut name = scene.file_name().unwrap().to_os_string();
    name.push(".assets");
    scene.with_file_name(name)
}

fn files_in(directory: &Path) -> BTreeSet<PathBuf> {
    std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect()
}

fn native_uri(asset: &AssetDocument) -> &str {
    match asset {
        AssetDocument::Geometry(GeometryDocument::Native { uri, .. })
        | AssetDocument::Texture(TextureDocument::Native { uri, .. }) => uri,
        _ => panic!("expected native asset"),
    }
}

fn assert_bindings_unchanged(before: &SceneBindings, after: &SceneBindings) {
    assert_eq!(before.scene_id, after.scene_id);
    assert_eq!(before.nodes, after.nodes);
    assert_eq!(before.asset_documents, after.asset_documents);
    assert_eq!(before.animation, after.animation);
    assert_eq!(before.assets.geometries, after.assets.geometries);
    assert_eq!(before.assets.materials, after.assets.materials);
    assert_eq!(before.assets.textures, after.assets.textures);
}

#[tokio::test]
async fn authored_mesh_material_images_markers_and_environment_survive_fresh_load() {
    let dir = Directory::new();
    let path = dir.0.join("authored.myth-scene.json");
    let mut loaded = authored_scene(&dir.0).await;
    assert!(
        loaded.snapshot().is_err(),
        "pending native data needs a destination file"
    );
    let original_uuid = loaded
        .assets
        .geometries
        .get(loaded.bindings.assets.geometries["triangle"])
        .unwrap()
        .uuid();
    loaded.save_to_file(&path).unwrap();
    let document = SceneDocument::read_from_file(&path).unwrap();
    assert_eq!(
        files_in(&sidecar(&path)).len(),
        2,
        "one geometry and one deduplicated image file"
    );
    for name in ["paint", "linear", "independent", "triangle"] {
        assert!(dir.0.join(native_uri(&document.assets[name])).is_file());
    }
    let mesh_node = document
        .nodes
        .iter()
        .find(|node| node.mesh.is_some())
        .unwrap()
        .id
        .clone();
    let AssetDocument::Texture(TextureDocument::Native {
        uri: paint_uri,
        image_id: paint_id,
        ..
    }) = &document.assets["paint"]
    else {
        panic!()
    };
    let AssetDocument::Texture(TextureDocument::Native {
        uri: linear_uri,
        image_id: linear_id,
        ..
    }) = &document.assets["linear"]
    else {
        panic!()
    };
    let AssetDocument::Texture(TextureDocument::Native {
        uri: independent_uri,
        image_id: independent_id,
        ..
    }) = &document.assets["independent"]
    else {
        panic!()
    };
    assert_eq!(paint_uri, linear_uri);
    assert_eq!(paint_uri, independent_uri);
    assert_eq!(paint_id, linear_id);
    assert_ne!(paint_id, independent_id);
    drop(loaded);

    let mut reopened = SceneDocument::load_from_file(&path).await.unwrap();
    let mesh = reopened
        .scene
        .mesh(reopened.node(&mesh_node).unwrap())
        .unwrap();
    assert_eq!(mesh.morph_target_influences(), [0.4]);
    let geometry = reopened.assets.geometries.get(mesh.geometry).unwrap();
    assert_ne!(geometry.uuid(), original_uuid);
    assert_eq!(
        geometry.get_attribute("position").unwrap().read_vec3(1),
        Some(Vec3::X)
    );
    assert_eq!(
        geometry.get_attribute("uv").unwrap().read::<[f32; 2]>(2),
        Some([0.0, 1.0])
    );
    assert_eq!(
        geometry
            .index_attribute()
            .unwrap()
            .data
            .as_deref()
            .unwrap()
            .as_slice(),
        &[0, 0, 1, 0, 2, 0]
    );
    assert_eq!(geometry.morph_target_names(), ["lift"]);
    assert_eq!(geometry.morph_target_count(), 1);
    assert_eq!(geometry.morph_vertex_count(), 3);
    assert_eq!(
        geometry.morph_position_bytes(),
        triangle(1.0).morph_position_bytes()
    );
    let paint = reopened.bindings.assets.textures["paint"];
    let linear = reopened.bindings.assets.textures["linear"];
    let independent = reopened.bindings.assets.textures["independent"];
    let paint_texture = reopened.assets.textures.get(paint).unwrap();
    let linear_texture = reopened.assets.textures.get(linear).unwrap();
    assert_ne!(paint, linear);
    assert_eq!(paint_texture.image, linear_texture.image);
    assert_ne!(
        paint_texture.image,
        reopened.assets.textures.get(independent).unwrap().image
    );
    assert_eq!(linear_texture.color_space, ColorSpace::Linear);
    assert_eq!(linear_texture.sampler, TextureSampler::NEAREST_CLAMP);
    assert!(
        reopened
            .assets
            .images
            .get(paint_texture.image)
            .unwrap()
            .is_dynamic()
    );
    assert_eq!(image_pixels(&reopened, paint), pixels());
    let material = reopened.assets.materials.get(mesh.material).unwrap();
    assert_eq!(material.as_unlit().unwrap().map(), Some(paint));
    assert_eq!(
        material.as_unlit().unwrap().uniforms().color,
        Vec4::new(0.2, 0.4, 0.6, 1.0)
    );
    assert_eq!(
        reopened.scene.environment.source_env_map,
        Some(linear.into())
    );
    assert_eq!(reopened.scene.world_marker_batches()[0].atlas, Some(paint));
    assert_eq!(reopened.snapshot().unwrap(), document);
}

#[tokio::test]
async fn edits_write_new_content_once_and_preserve_logical_image_independence() {
    let dir = Directory::new();
    let path = dir.0.join("edited.myth-scene.json");
    let mut loaded = authored_scene(&dir.0).await;
    loaded.save_to_file(&path).unwrap();
    let first_json = std::fs::read(&path).unwrap();
    let first_files = files_in(&sidecar(&path));
    let first = SceneDocument::read_from_file(&path).unwrap();
    loaded.save_to_file(&path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), first_json);
    assert_eq!(files_in(&sidecar(&path)), first_files);

    loaded
        .assets
        .geometries
        .update(loaded.bindings.assets.geometries["triangle"], triangle(2.0))
        .unwrap();
    let changed_pixels = [110, 120, 130, 255].repeat(4);
    loaded
        .assets
        .update_dynamic_texture(loaded.bindings.assets.textures["paint"], &changed_pixels)
        .unwrap();
    loaded.save_to_file(&path).unwrap();
    let second = SceneDocument::read_from_file(&path).unwrap();
    assert_ne!(
        native_uri(&first.assets["triangle"]),
        native_uri(&second.assets["triangle"])
    );
    assert_ne!(
        native_uri(&first.assets["paint"]),
        native_uri(&second.assets["paint"])
    );
    assert_eq!(
        native_uri(&second.assets["paint"]),
        native_uri(&second.assets["linear"])
    );
    assert_eq!(
        native_uri(&first.assets["independent"]),
        native_uri(&second.assets["independent"])
    );
    let changed_files = files_in(&sidecar(&path));
    assert_eq!(changed_files.len(), first_files.len() + 2);
    loaded.save_to_file(&path).unwrap();
    assert_eq!(files_in(&sidecar(&path)), changed_files);
    assert_eq!(SceneDocument::read_from_file(&path).unwrap(), second);
    drop(loaded);

    let reopened = SceneDocument::load_from_file(&path).await.unwrap();
    assert_eq!(
        image_pixels(&reopened, reopened.bindings.assets.textures["paint"]),
        changed_pixels
    );
    assert_eq!(
        image_pixels(&reopened, reopened.bindings.assets.textures["linear"]),
        changed_pixels
    );
    assert_eq!(
        image_pixels(&reopened, reopened.bindings.assets.textures["independent"]),
        pixels()
    );
    let geometry = reopened
        .assets
        .geometries
        .get(reopened.bindings.assets.geometries["triangle"])
        .unwrap();
    assert_eq!(
        geometry.get_attribute("position").unwrap().read_vec3(1),
        Some(Vec3::X * 2.0)
    );
}

#[tokio::test]
async fn save_as_materializes_its_own_sidecar_and_moves_without_the_original() {
    let dir = Directory::new();
    let original = dir.child("original");
    let destination = dir.child("save-as");
    let mut loaded = authored_scene(&original).await;
    loaded
        .save_to_file(original.join("source.myth-scene.json"))
        .unwrap();
    let destination_file = destination.join("portable.myth-scene.json");
    loaded.save_to_file(&destination_file).unwrap();
    let document = SceneDocument::read_from_file(&destination_file).unwrap();
    for name in ["triangle", "paint", "linear", "independent"] {
        let uri = Path::new(native_uri(&document.assets[name]));
        assert!(!uri.is_absolute());
        assert!(uri.starts_with("portable.myth-scene.json.assets"));
        assert!(destination.join(uri).is_file());
    }
    assert_eq!(files_in(&sidecar(&destination_file)).len(), 2);
    drop(loaded);
    dir.move_child(&original, &dir.0.join("original-unavailable"));
    let relocated = dir.0.join("relocated");
    dir.move_child(&destination, &relocated);
    let reopened = SceneDocument::load_from_file(relocated.join("portable.myth-scene.json"))
        .await
        .unwrap();
    assert_eq!(
        image_pixels(&reopened, reopened.bindings.assets.textures["paint"]),
        pixels()
    );
    assert_eq!(reopened.bindings.assets.geometries.len(), 1);
}

#[tokio::test]
async fn unknown_handles_and_missing_cpu_pixels_preserve_the_last_committed_scene() {
    let dir = Directory::new();
    let path = dir.0.join("safe.myth-scene.json");
    let mut loaded = authored_scene(&dir.0).await;
    loaded.save_to_file(&path).unwrap();
    let original_json = std::fs::read(&path).unwrap();
    let original_files = files_in(&sidecar(&path));
    let original_bindings = loaded.bindings.clone();
    let unknown = loaded.assets.geometries.add(triangle(3.0));
    let node = loaded.scene.add_mesh(Mesh::new(
        unknown,
        loaded.bindings.assets.materials["painted"],
    ));
    assert!(loaded.save_to_file(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), original_json);
    assert_eq!(files_in(&sidecar(&path)), original_files);
    assert_bindings_unchanged(&original_bindings, &loaded.bindings);
    loaded.scene.remove_node(node);

    let paint = loaded.bindings.assets.textures["paint"];
    let image = loaded.assets.textures.get(paint).unwrap().image;
    loaded
        .assets
        .images
        .update(
            image,
            Image::new(2, 2, 1, ImageDimension::D2, PixelFormat::Rgba8Unorm, None),
        )
        .unwrap();
    let error = loaded.save_to_file(&path).unwrap_err();
    assert!(
        error.to_string().contains("no resident CPU pixels"),
        "{error}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), original_json);
    assert_eq!(files_in(&sidecar(&path)), original_files);
    assert_bindings_unchanged(&original_bindings, &loaded.bindings);
    drop(loaded);
    let reopened = SceneDocument::load_from_file(&path).await.unwrap();
    assert_eq!(
        image_pixels(&reopened, reopened.bindings.assets.textures["paint"]),
        pixels()
    );
}

#[tokio::test]
async fn external_images_stay_referenced_until_cpu_edits_become_native() {
    let dir = Directory::new();
    let source = dir.0.join("source.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([20, 40, 60, 255]))
        .save(&source)
        .unwrap();
    let source_bytes = std::fs::read(&source).unwrap();
    let mut document = SceneDocument::new();
    document.assets.insert(
        "external".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "source.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    document.settings.environment.texture = Some("external".into());
    let mut loaded = document.instantiate(&dir.0).await.unwrap();
    let path = dir.0.join("external.myth-scene.json");
    loaded.save_to_file(&path).unwrap();
    assert!(matches!(
        SceneDocument::read_from_file(&path).unwrap().assets["external"],
        AssetDocument::Texture(TextureDocument::Image { .. })
    ));
    assert!(!sidecar(&path).exists());
    assert_eq!(std::fs::read(&source).unwrap(), source_bytes);

    let texture = loaded.bindings.assets.textures["external"];
    let image = loaded.assets.textures.get(texture).unwrap().image;
    let changed = [5, 6, 7, 255].repeat(4);
    loaded
        .assets
        .images
        .update(
            image,
            Image::new(
                2,
                2,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(changed.clone()),
            ),
        )
        .unwrap();
    loaded.save_to_file(&path).unwrap();
    let saved = SceneDocument::read_from_file(&path).unwrap();
    assert!(matches!(
        saved.assets["external"],
        AssetDocument::Texture(TextureDocument::Native { .. })
    ));
    assert_eq!(
        std::fs::read(&source).unwrap(),
        source_bytes,
        "the PNG source must never be rewritten"
    );
    drop(loaded);
    std::fs::rename(&source, dir.0.join("source-unavailable.png")).unwrap();
    let reopened = SceneDocument::load_from_file(&path).await.unwrap();
    assert_eq!(
        image_pixels(&reopened, reopened.bindings.assets.textures["external"]),
        changed
    );
}
