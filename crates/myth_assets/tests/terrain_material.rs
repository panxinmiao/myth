#![cfg(feature = "terrain")]
use glam::Vec4;
use myth_assets::{
    AssetServer,
    terrain::{TerrainPage, prepare_terrain_material},
};
use myth_resources::{
    ColorSpace, Image, ImageDimension, Material, PhysicalMaterial, PixelFormat, Texture,
    TextureHandle,
};
use myth_terrain::{
    Coverage, CoveragePage, HeightPage, Layer, PageCoord, Root, TerrainMaterialProfile, WeightPage,
    cook,
};
use std::collections::BTreeMap;

fn fixture() -> (Root, TerrainPage) {
    let mut root = cook::import_samples(&cook::fixture_input(false))
        .unwrap()
        .root;
    root.layers = vec![
        Layer {
            id: 7,
            name: "grass".into(),
            material_slot: "grass".into(),
            uv_period_m: [3., 3.],
        },
        Layer {
            id: 29,
            name: "rock".into(),
            material_slot: "rock".into(),
            uv_period_m: [7., 7.],
        },
    ];
    let samples = root.grid.weight_sample_count();
    let mut weights = vec![128; samples];
    weights.extend(vec![127; samples]);
    let page = TerrainPage {
        coord: PageCoord { lod: 0, x: 0, z: 0 },
        heights: HeightPage {
            ticks: vec![0; root.grid.height_sample_count()],
        },
        coverage: CoveragePage {
            cells: vec![Coverage::Solid; root.grid.cell_count()],
        },
        weights: WeightPage {
            palette: vec![7, 29],
            weights,
        },
    };
    (root, page)
}
fn texture(assets: &AssetServer, rgba: [u8; 4], space: ColorSpace) -> TextureHandle {
    let image = assets.images.add(Image::new(
        2,
        2,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(rgba.repeat(4)),
    ));
    let mut texture = Texture::new_2d(Some("author texture"), image);
    texture.color_space = space;
    assets.textures.add(texture)
}

#[test]
fn author_material_bindings_compile_color_correct_arrays_and_retire_together() {
    let assets = AssetServer::new();
    let (root, page) = fixture();
    let grass_map = texture(&assets, [220, 100, 40, 255], ColorSpace::Srgb);
    let normal = texture(&assets, [180, 128, 240, 255], ColorSpace::Linear);
    let rough = texture(&assets, [0, 90, 0, 255], ColorSpace::Linear);
    let metal = texture(&assets, [0, 0, 170, 255], ColorSpace::Linear);
    let grass = assets.materials.add(Material::from(
        PhysicalMaterial::new(Vec4::ONE)
            .with_map(grass_map)
            .with_normal_map(normal)
            .with_roughness_map(rough)
            .with_metalness_map(metal),
    ));
    let rock = assets
        .materials
        .add(Material::from(PhysicalMaterial::new(Vec4::new(
            0.3, 0.4, 0.5, 1.,
        ))));
    let bindings = BTreeMap::from([("grass".into(), grass), ("rock".into(), rock)]);
    let prepared = prepare_terrain_material(
        &assets,
        &root,
        &page,
        &bindings,
        TerrainMaterialProfile::default(),
    )
    .unwrap();
    assert!(prepared.is_current());
    let weight_texture = assets.textures.get(prepared.textures[0]).unwrap();
    assert_eq!(weight_texture.color_space, ColorSpace::Linear);
    assert!(!weight_texture.generate_mipmaps);
    let weight_image = assets.images.get(prepared.images[0]).unwrap();
    assert_eq!(weight_image.width, 65);
    assert_eq!(&weight_image.data().unwrap()[0..4], &[128, 127, 0, 0]);
    let color_texture = assets.textures.get(prepared.textures[1]).unwrap();
    assert_eq!(color_texture.color_space, ColorSpace::Srgb);
    assert!(color_texture.generate_mipmaps);
    let colors = assets.images.get(prepared.images[1]).unwrap();
    assert_eq!(colors.depth, 2);
    assert_eq!(&colors.data().unwrap()[0..4], &[220, 100, 40, 170]);
    assert_eq!(&colors.data().unwrap()[16..20], &[255, 255, 255, 255]);
    let normals = assets.images.get(prepared.images[2]).unwrap();
    assert_eq!(&normals.data().unwrap()[0..4], &[180, 128, 240, 90]);
    // A persisted author material change invalidates the generated page rather
    // than silently keeping the old mixture forever.
    assets
        .materials
        .get(grass)
        .unwrap()
        .as_physical()
        .unwrap()
        .uniforms_mut()
        .roughness = 0.2;
    assert!(!prepared.is_current());
    let material = prepared.material;
    let textures = prepared.textures;
    let images = prepared.images;
    drop(prepared);
    assert!(assets.materials.get(material).is_none());
    assert!(
        textures
            .into_iter()
            .all(|handle| assets.textures.get(handle).is_none())
    );
    assert!(
        images
            .into_iter()
            .all(|handle| assets.images.get(handle).is_none())
    );
    assert!(assets.materials.get(grass).is_some());
    assert!(assets.textures.get(grass_map).is_some());
}

#[test]
fn missing_binding_bad_color_space_and_preparation_budget_fail_explicitly() {
    let assets = AssetServer::new();
    let (root, page) = fixture();
    let bad_normal = texture(&assets, [128, 128, 255, 255], ColorSpace::Srgb);
    let grass = assets.materials.add(Material::from(
        PhysicalMaterial::new(Vec4::ONE).with_normal_map(bad_normal),
    ));
    let rock = assets
        .materials
        .add(Material::from(PhysicalMaterial::new(Vec4::ONE)));
    let mut bindings = BTreeMap::from([("grass".into(), grass)]);
    assert!(
        prepare_terrain_material(
            &assets,
            &root,
            &page,
            &bindings,
            TerrainMaterialProfile::default()
        )
        .is_err()
    );
    bindings.insert("rock".into(), rock);
    assert!(
        prepare_terrain_material(
            &assets,
            &root,
            &page,
            &bindings,
            TerrainMaterialProfile::default()
        )
        .is_err()
    );
    assets
        .materials
        .get(grass)
        .unwrap()
        .as_physical()
        .unwrap()
        .set_normal_map(None);
    let profile = TerrainMaterialProfile {
        max_preparation_bytes: 8,
        ..Default::default()
    };
    assert!(prepare_terrain_material(&assets, &root, &page, &bindings, profile).is_err());
}
