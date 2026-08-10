#![cfg(all(not(target_arch = "wasm32"), feature = "gltf"))]

use myth_assets::{AssetServer, GltfLoader};

const EMBEDDED_TEXTURE_GLB: &[u8] = include_bytes!("../../../examples/assets/Michelle.glb");

#[test]
fn sync_byte_loader_drives_embedded_texture_work_on_the_engine_runtime() {
    let assets = AssetServer::new();
    let prefab = GltfLoader::load_from_bytes_sync(EMBEDDED_TEXTURE_GLB.to_vec(), assets)
        .expect("self-contained Michelle GLB should decode from bytes on the Engine runtime");

    assert!(!prefab.nodes.is_empty());
}
