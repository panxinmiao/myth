#![cfg(all(not(target_arch = "wasm32"), feature = "gltf"))]

use myth_assets::{AssetServer, GltfLoader};

const EMBEDDED_TEXTURE_GLB: &[u8] = include_bytes!("../../../examples/assets/Michelle.glb");

#[test]
fn sync_byte_loader_drives_embedded_texture_work_on_the_engine_runtime() {
    let assets = AssetServer::new();
    let prefab = GltfLoader::load_from_bytes_sync(EMBEDDED_TEXTURE_GLB.to_vec(), assets.clone())
        .expect("self-contained Michelle GLB should decode from bytes on the Engine runtime");

    assert!(!prefab.nodes.is_empty());
    let mesh = prefab
        .nodes
        .iter()
        .find_map(|node| node.mesh.as_ref())
        .expect("Michelle fixture should contain a mesh");
    let geometry = mesh.geometry;
    let material = mesh.material;
    let texture = assets.materials.get(material).and_then(|material| {
        material
            .as_physical()
            .and_then(myth_resources::PhysicalMaterial::map)
    });
    let image = texture.and_then(|texture| assets.textures.get(texture).map(|asset| asset.image));
    drop(prefab);

    assert!(
        assets.geometries.get(geometry).is_some(),
        "ordinary glTF loads retain their historical AssetServer ownership"
    );
    assert!(
        assets.materials.get(material).is_some(),
        "discarding the package-only receipt must not reclaim generic glTF assets"
    );
    if let Some(texture) = texture {
        assert!(assets.textures.get(texture).is_some());
    }
    if let Some(image) = image {
        assert!(assets.images.get(image).is_some());
    }
}
