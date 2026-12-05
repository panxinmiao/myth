#![cfg(all(not(target_arch = "wasm32"), feature = "gltf"))]

use myth_assets::{AssetServer, GltfLoader};

// Original triangle with UVs and embedded base-color, normal, and metallic-roughness PNGs.
const EMBEDDED_TEXTURE_GLB: &[u8] = include_bytes!("fixtures/textured_triangle.glb");

#[test]
fn sync_byte_loader_drives_embedded_texture_work_on_the_engine_runtime() {
    let assets = AssetServer::new();
    let prefab = GltfLoader::load_from_bytes_sync(EMBEDDED_TEXTURE_GLB.to_vec(), assets.clone())
        .expect("self-contained textured GLB should decode from bytes on the Engine runtime");

    assert!(!prefab.nodes.is_empty());
    let mesh = prefab
        .nodes
        .iter()
        .find_map(|node| node.mesh.as_ref())
        .expect("textured triangle should contain a mesh");
    let geometry = mesh.geometry;
    let material = mesh.material;
    let texture = assets
        .materials
        .get(material)
        .and_then(|material| {
            material
                .as_physical()
                .and_then(myth_resources::PhysicalMaterial::map)
        })
        .expect("embedded base-color texture should be assigned to the material");
    let image = assets
        .textures
        .get(texture)
        .expect("embedded base-color texture should exist in the AssetServer")
        .image;
    drop(prefab);

    assert!(
        assets.geometries.get(geometry).is_some(),
        "ordinary glTF loads retain their historical AssetServer ownership"
    );
    assert!(
        assets.materials.get(material).is_some(),
        "discarding the package-only receipt must not reclaim generic glTF assets"
    );
    assert!(assets.textures.get(texture).is_some());
    assert!(assets.images.get(image).is_some());
}
