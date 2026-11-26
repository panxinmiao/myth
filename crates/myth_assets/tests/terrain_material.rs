#![cfg(feature = "terrain")]
use glam::Vec4;
use myth_assets::{
    AssetServer,
    terrain::{
        TerrainLayerCache, TerrainPage, prepare_terrain_material, prepare_terrain_material_cached,
    },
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
fn retiring_pages_preserve_same_handle_replacements_in_page_and_shared_assets() {
    let assets = AssetServer::new();
    let (root, page) = fixture();
    let grass = assets.materials.add(PhysicalMaterial::new(Vec4::ONE));
    let bindings = BTreeMap::from([("grass".into(), grass), ("rock".into(), grass)]);
    let mut cache = TerrainLayerCache::default();
    let mut compile = || {
        prepare_terrain_material_cached(
            &assets,
            &root,
            &page,
            &bindings,
            TerrainMaterialProfile::default(),
            &mut cache,
        )
        .unwrap()
    };
    let first = compile();
    let second = compile();
    let (page_material, textures, images) = (first.material, first.textures, first.images);
    let second_weight = second.textures[0];
    assert_eq!(textures[1..], second.textures[1..]);

    let independent_image = assets.images.add(Image::new(
        1,
        1,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(vec![1; 4]),
    ));
    assert!(
        first.is_current() && second.is_current(),
        "unrelated image insert preserves both pages"
    );
    assets
        .textures
        .update(textures[0], Texture::new_2d(None, independent_image))
        .unwrap();
    assert!(!first.is_current(), "the original weight map was replaced");
    assert!(second.is_current(), "another page has its own weight map");
    assets
        .images
        .update(
            images[1],
            Image::new(
                1,
                1,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(vec![42; 4]),
            ),
        )
        .unwrap();
    assert!(
        !second.is_current(),
        "the shared generated image was replaced"
    );
    assets
        .materials
        .update(page_material, PhysicalMaterial::new(Vec4::ZERO))
        .unwrap();

    let current = compile();
    assert_ne!(current.textures[1], textures[1]);
    drop(current);
    drop(first);
    assert!(assets.images.get(images[0]).is_none());
    assert!(assets.textures.get(textures[2]).is_some());
    drop(second);
    assert!(
        assets
            .materials
            .get(page_material)
            .unwrap()
            .as_physical()
            .is_some()
    );
    assert_eq!(
        assets.textures.get(textures[0]).unwrap().image,
        independent_image
    );
    assert_eq!(
        assets
            .images
            .get(images[1])
            .unwrap()
            .data()
            .unwrap()
            .as_ref(),
        &[42; 4]
    );
    assert!(assets.textures.get(second_weight).is_none());
    assert!(assets.textures.get(textures[1]).is_none());
    assert!(assets.textures.get(textures[2]).is_none());
    assert!(assets.images.get(images[2]).is_none());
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

#[test]
fn shared_layer_arrays_survive_page_unload_and_fit_weight_only_remaining_budget() {
    let assets = AssetServer::new();
    let (root, page) = fixture();
    let image = assets.images.add(Image::new(
        256,
        256,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some([60, 120, 40, 255].repeat(256 * 256)),
    ));
    let mut map = Texture::new_2d(Some("large author surface"), image);
    map.color_space = ColorSpace::Srgb;
    let map = assets.textures.add(map);
    let material = assets
        .materials
        .add(PhysicalMaterial::new(Vec4::ONE).with_map(map));
    let bindings = BTreeMap::from([("grass".into(), material), ("rock".into(), material)]);
    let mut cache = TerrainLayerCache::default();
    let first = prepare_terrain_material_cached(
        &assets,
        &root,
        &page,
        &bindings,
        TerrainMaterialProfile::default(),
        &mut cache,
    )
    .unwrap();
    let tight = TerrainMaterialProfile {
        max_preparation_bytes: first.cpu_bytes,
        max_page_texture_bytes: first.texture_bytes,
        ..Default::default()
    };
    // A duplicate compilation cannot fit: only page-specific weight allocation
    // remains in the budget after the first layer arrays have been admitted.
    assert!(prepare_terrain_material(&assets, &root, &page, &bindings, tight).is_err());
    let second =
        prepare_terrain_material_cached(&assets, &root, &page, &bindings, tight, &mut cache)
            .unwrap();
    assert_eq!(&first.textures[1..], &second.textures[1..]);
    assert_ne!(first.textures[0], second.textures[0]);
    assert_ne!(first.material, second.material);
    assert_eq!(second.upload_bytes, second.cpu_bytes);
    assert_eq!(cache.texture_bytes(), first.shared_texture_bytes());
    let layer_images = [first.images[1], first.images[2]];
    let first_weight = first.images[0];
    drop(first);
    assert!(assets.images.get(first_weight).is_none());
    assert!(second.is_current());
    assert!(
        layer_images
            .iter()
            .all(|handle| assets.images.get(*handle).is_some())
    );
    drop(second);
    assert_eq!(cache.texture_bytes(), 0);
    assert_eq!(cache.cpu_bytes(), 0);
    assert!(
        layer_images
            .iter()
            .all(|handle| assets.images.get(*handle).is_none())
    );
    assert!(
        assets.images.get(image).is_some(),
        "author source remains author-owned"
    );
}

#[test]
fn shared_layers_distinguish_root_palettes_and_material_publications() {
    let assets = AssetServer::new();
    let (root, page) = fixture();
    let grass = assets.materials.add(PhysicalMaterial::new(Vec4::ONE));
    let rock = assets
        .materials
        .add(PhysicalMaterial::new(Vec4::new(0.3, 0.2, 0.1, 1.0)));
    let bindings = BTreeMap::from([("grass".into(), grass), ("rock".into(), rock)]);
    let mut cache = TerrainLayerCache::default();
    let first = prepare_terrain_material_cached(
        &assets,
        &root,
        &page,
        &bindings,
        TerrainMaterialProfile::default(),
        &mut cache,
    )
    .unwrap();
    let mut other_root = root.clone();
    other_root.layers[0].id = 8;
    other_root.layers[1].id = 30;
    let mut other_page = TerrainPage {
        coord: page.coord,
        heights: page.heights.clone(),
        coverage: page.coverage.clone(),
        weights: page.weights.clone(),
    };
    other_page.weights.palette = vec![8, 30];
    let other = prepare_terrain_material_cached(
        &assets,
        &other_root,
        &other_page,
        &bindings,
        TerrainMaterialProfile::default(),
        &mut cache,
    )
    .unwrap();
    assert_ne!(first.shared_allocation_id(), other.shared_allocation_id());
    assets
        .materials
        .get(grass)
        .unwrap()
        .as_physical()
        .unwrap()
        .uniforms_mut()
        .roughness = 0.4;
    assert!(!first.is_current());
    assert!(!other.is_current());
    let updated = prepare_terrain_material_cached(
        &assets,
        &root,
        &page,
        &bindings,
        TerrainMaterialProfile::default(),
        &mut cache,
    )
    .unwrap();
    assert!(updated.is_current());
    assert_ne!(updated.shared_allocation_id(), first.shared_allocation_id());
    let updated_image = updated.images[1];
    drop(first);
    drop(other);
    assert!(assets.images.get(updated_image).is_some());
    assert_eq!(cache.texture_bytes(), updated.shared_texture_bytes());
}
