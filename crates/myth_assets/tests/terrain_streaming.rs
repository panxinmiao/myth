#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]

use myth_assets::{
    AssetByteRange, AssetFullResponsePolicy, AssetRangeRead, AssetReadCancellation, AssetReader,
    AssetServer, FileAssetReader,
    terrain::{TerrainSource, TerrainStreamManager, read_terrain_payload},
};
use myth_resources::material::UnlitMaterial;
use myth_scene::{Scene, TerrainInstance};
use myth_terrain::{
    COVR, ContainerLocation, HGHT, PageKey, WGHT,
    cook::{CookRecipe, PublishFault, cook, fixture_input, import_samples, publish},
};
use std::{
    path::PathBuf,
    sync::Mutex,
    time::{Duration, Instant},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(high: bool) -> Self {
        let directory =
            std::env::temp_dir().join(format!("myth-terrain-stream-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&directory).unwrap();
        let mut source = import_samples(&fixture_input(high)).unwrap();
        publish(
            &mut source,
            &directory.join("source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut cooked = cook(&source, &CookRecipe::default()).unwrap();
        publish(
            &mut cooked,
            &directory.join("cooked.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        Self(directory)
    }
    fn root(&self) -> PathBuf {
        self.0.join("cooked.myth-terrain")
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct AllowRanges {
    reader: FileAssetReader,
    allowed: Vec<(String, u64, u64)>,
    reads: Mutex<Vec<(String, u64, u64)>>,
}
impl AssetReader for AllowRanges {
    async fn read_bytes(&self, _: &str) -> myth_core::Result<Vec<u8>> {
        panic!("whole file read forbidden")
    }
    async fn read_bytes_range_cancellable<'a>(
        &'a self,
        uri: &'a str,
        range: AssetByteRange,
        policy: AssetFullResponsePolicy,
        cancellation: AssetReadCancellation,
    ) -> myth_core::Result<AssetRangeRead> {
        let request = (uri.to_owned(), range.offset(), range.length().get());
        assert!(
            self.allowed.contains(&request),
            "attempted unrelated/fine read: {request:?}"
        );
        assert_eq!(policy, AssetFullResponsePolicy::Reject);
        self.reads.lock().unwrap().push(request);
        self.reader
            .read_bytes_range_cancellable(uri, range, policy, cancellation)
            .await
    }
}

#[tokio::test]
async fn real_ranges_are_independent_at_front_middle_end_and_overview() {
    let fixture = Fixture::new(false);
    let source = TerrainSource::open(fixture.root()).await.unwrap();
    for location in [
        ContainerLocation::Region { x: -1, z: 0 },
        ContainerLocation::Overview,
    ] {
        let index = source
            .index(location, AssetReadCancellation::new())
            .await
            .unwrap();
        let reference = source.root.container(location).unwrap();
        let selected = if location == ContainerLocation::Overview {
            let coord = index.entries[0].key.coord;
            [HGHT, COVR, WGHT]
                .into_iter()
                .map(|kind| {
                    index
                        .entries
                        .iter()
                        .find(|entry| entry.key == PageKey { kind, coord })
                        .unwrap()
                })
                .collect::<Vec<_>>()
        } else {
            vec![
                &index.entries[0],
                &index.entries[index.entries.len() / 2],
                index.entries.last().unwrap(),
            ]
        };
        let allowed = selected
            .iter()
            .map(|entry| {
                (
                    reference.uri.clone(),
                    entry.payload_offset,
                    entry.stored_bytes,
                )
            })
            .collect::<Vec<_>>();
        let spy = AllowRanges {
            reader: FileAssetReader::new(&fixture.0),
            allowed: allowed.clone(),
            reads: Mutex::new(Vec::new()),
        };
        for entry in selected {
            read_terrain_payload(
                &spy,
                &reference.uri,
                reference.byte_length,
                &source.root,
                entry,
                AssetReadCancellation::new(),
            )
            .await
            .unwrap();
        }
        assert_eq!(*spy.reads.lock().unwrap(), allowed);
        assert!(allowed.iter().map(|read| read.2).sum::<u64>() < reference.byte_length);
    }
    let stats = source.stats();
    assert_eq!(
        stats.payloads_decoded, 0,
        "index bootstrap cannot decode payloads"
    );
    assert_eq!(stats.requests, 3, "one root plus two index prefixes");
}

fn settle(manager: &mut TerrainStreamManager, scene: &mut Scene, focus: [f64; 2], radius: f64) {
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut consecutive = 0;
    loop {
        manager.update(scene, focus, radius).unwrap();
        if manager.is_settled() {
            consecutive += 1;
        } else {
            consecutive = 0;
        }
        if consecutive == 3 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "stream did not settle: {:?}",
            manager.stats()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn high_address_stream_unloads_reloads_and_rejects_removed_allocations() {
    let fixture = Fixture::new(true);
    let assets = AssetServer::new();
    let handle = assets.load_terrain(fixture.root()).unwrap();
    let root = assets.terrains.get(handle).unwrap().root.clone();
    let mut scene = Scene::new();
    let mut instance = TerrainInstance::new(handle);
    let material = assets.materials.add(UnlitMaterial::new(glam::Vec4::ONE));
    for layer in &root.layers {
        instance
            .material_bindings
            .insert(layer.material_slot.clone(), material);
    }
    let owner = scene.add_terrain_instance("Terrain", instance);
    let origin = [
        root.base_tile_bounds.min_x * i64::from(root.grid.tile_cells),
        root.base_tile_bounds.min_z * i64::from(root.grid.tile_cells),
    ];
    let mut manager = TerrainStreamManager::new(&assets, owner, origin, 0.0);
    settle(&mut manager, &mut scene, [0.0, 0.0], -1.0);
    let coarse = manager.stats();
    let coarse_handles = manager.geometry_handles();
    settle(&mut manager, &mut scene, [32.0, 32.0], 100.0);
    let fine = manager.stats();
    assert!(fine.cpu_page_bytes > coarse.cpu_page_bytes);
    assert!(
        coarse_handles
            .iter()
            .all(|h| assets.geometries.get(*h).is_none())
    );
    assert!(manager.active_pages().iter().all(|coord| coord.lod == 0));
    let fine_handles = manager.geometry_handles();
    settle(&mut manager, &mut scene, [10000.0, 10000.0], 1.0);
    assert!(manager.stats().cpu_page_bytes < fine.cpu_page_bytes);
    assert!(
        fine_handles
            .iter()
            .all(|h| assets.geometries.get(*h).is_none())
    );
    let previous = manager.geometry_handles();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime
        .block_on(assets.reload_terrain_async(handle, fixture.root()))
        .unwrap();
    settle(&mut manager, &mut scene, [0.0, 0.0], -1.0);
    assert!(previous.iter().all(|h| assets.geometries.get(*h).is_none()));
    // Dropping an adapter releases assets. A replacement adapter must also
    // reclaim its predecessor's generated Scene subtree rather than accumulate
    // stale draw nodes on every reconnect.
    let previous_nodes: Vec<_> = scene
        .nodes()
        .keys()
        .filter(|node| scene.terrain_generated_owner(*node) == Some(owner))
        .collect();
    let previous = manager.geometry_handles();
    drop(manager);
    assert!(previous.iter().all(|h| assets.geometries.get(*h).is_none()));
    let mut manager = TerrainStreamManager::new(&assets, owner, origin, 0.0);
    settle(&mut manager, &mut scene, [0.0, 0.0], -1.0);
    assert!(
        previous_nodes
            .iter()
            .all(|node| scene.node(*node).is_none())
    );
    assert_eq!(
        scene
            .nodes()
            .keys()
            .filter(|node| scene.terrain_generated_owner(*node) == Some(owner))
            .count(),
        manager.stats().active_pages
    );
    manager.update(&mut scene, [32.0, 32.0], 100.0).unwrap();
    let last = manager.geometry_handles();
    scene.remove_node(owner);
    manager.update(&mut scene, [32.0, 32.0], 100.0).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    manager.update(&mut scene, [32.0, 32.0], 100.0).unwrap();
    assert_eq!(manager.stats().active_pages, 0);
    assert_eq!(manager.stats().cpu_page_bytes, 0);
    assert!(last.iter().all(|h| assets.geometries.get(*h).is_none()));
    let mut still_bound = TerrainInstance::new(handle);
    for layer in &root.layers {
        still_bound
            .material_bindings
            .insert(layer.material_slot.clone(), material);
    }
    let stale_owner = scene.add_terrain_instance("Still-bound instance", still_bound);
    let mut stale_manager = TerrainStreamManager::new(&assets, stale_owner, origin, 0.0);
    settle(&mut stale_manager, &mut scene, [0.0, 0.0], -1.0);
    let stale_geometries = stale_manager.geometry_handles();
    let removed = assets.terrains.remove(handle);
    let replacement = assets.load_terrain(fixture.root()).unwrap();
    assert_ne!(handle, replacement);
    assert!(assets.terrain_source(handle).is_none());
    assert!(stale_manager.update(&mut scene, [0.0, 0.0], -1.0).is_err());
    assert_eq!(stale_manager.stats().active_pages, 0);
    assert!(
        stale_geometries
            .iter()
            .all(|h| assets.geometries.get(*h).is_none())
    );
    assert!(
        !scene
            .nodes()
            .keys()
            .any(|node| scene.terrain_generated_owner(node) == Some(stale_owner))
    );
    drop(removed);
}
