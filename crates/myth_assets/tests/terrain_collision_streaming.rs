#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]

use glam::{Vec3, Vec4};
use myth_assets::{
    AssetReadCancellation, AssetServer,
    terrain::{
        TerrainCollisionConfig, TerrainCollisionManager, TerrainCollisionSnapshot,
        TerrainCollisionState, TerrainSource, TerrainStreamManager,
    },
};
use myth_resources::{
    CharacterCollisionBounds, CharacterCollisionQuery, CharacterCollisionQueryError,
    VerticalCapsule, material::UnlitMaterial,
};
use myth_scene::{Scene, TerrainInstance};
use myth_terrain::{
    COVR, HGHT, PageCoord, PageKey, TerrainSurfaceSample, WGHT,
    cook::{CookRecipe, PublishFault, SampleInput, cook, fixture_input, import_samples, publish},
};
use std::{
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(input: SampleInput) -> Self {
        let dir =
            std::env::temp_dir().join(format!("myth-terrain-collision-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut source = import_samples(&input).unwrap();
        publish(
            &mut source,
            &dir.join("source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut cooked = cook(&source, &CookRecipe::default()).unwrap();
        publish(
            &mut cooked,
            &dir.join("world.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        Self(dir)
    }
    fn root(&self) -> PathBuf {
        self.0.join("world.myth-terrain")
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn long_plane() -> SampleInput {
    let mut input = fixture_input(false);
    input.tile_origin = [0, 0];
    input.tile_count = [4, 1];
    input.heights_m =
        vec![0.0; (4 * input.tile_cells as usize + 1) * (input.tile_cells as usize + 1)];
    input.coverage.clear();
    input.weights.clear();
    input
}

fn setup(fixture: &Fixture) -> (AssetServer, Scene, myth_core::NodeHandle, [i64; 2]) {
    let assets = AssetServer::new();
    let handle = assets.load_terrain(fixture.root()).unwrap();
    let root = assets.terrains.get(handle).unwrap().root.clone();
    let mut instance = TerrainInstance::new(handle);
    let material = assets.materials.add(UnlitMaterial::new(Vec4::ONE));
    for layer in &root.layers {
        instance
            .material_bindings
            .insert(layer.material_slot.clone(), material);
    }
    let mut scene = Scene::new();
    let owner = scene.add_terrain_instance("Collision terrain", instance);
    let origin = [
        root.base_tile_bounds.min_x * i64::from(root.grid.tile_cells),
        root.base_tile_bounds.min_z * i64::from(root.grid.tile_cells),
    ];
    (assets, scene, owner, origin)
}

fn bounds(x0: f32, x1: f32) -> CharacterCollisionBounds {
    CharacterCollisionBounds::new(Vec3::new(x0, -4.0, 6.0), Vec3::new(x1, 8.0, 10.0)).unwrap()
}

fn settle(
    manager: &mut TerrainCollisionManager,
    scene: &Scene,
    closure: CharacterCollisionBounds,
) -> Arc<TerrainCollisionSnapshot> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match manager.update(scene, closure) {
            Ok(TerrainCollisionState::Ready) => return manager.snapshot(scene).unwrap(),
            Ok(TerrainCollisionState::Pending) => {}
            result => panic!("collision failed: {result:?}: {:?}", manager.stats()),
        }
        assert!(
            Instant::now() < deadline,
            "collision timed out: {:?}",
            manager.stats()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn hit_ground(snapshot: &TerrainCollisionSnapshot, x: f32) -> myth_resources::CapsuleCastHit {
    snapshot
        .vertical_capsule_cast(
            Vec3::new(x, 3.0, 8.0),
            VerticalCapsule {
                radius: 0.3,
                half_height: 0.6,
            },
            Vec3::new(0.0, -5.0, 0.0),
        )
        .unwrap()
        .unwrap()
}

#[tokio::test]
async fn collision_source_reads_only_authenticated_height_and_coverage_ranges() {
    let fixture = Fixture::new(long_plane());
    let source = TerrainSource::open(fixture.root()).await.unwrap();
    let coord = PageCoord { lod: 0, x: 1, z: 0 };
    let index = source
        .index(
            coord.location(&source.root.grid),
            AssetReadCancellation::new(),
        )
        .await
        .unwrap();
    let reference = source
        .root
        .container(coord.location(&source.root.grid))
        .unwrap();
    let weight = index
        .entries
        .iter()
        .find(|entry| entry.key == (PageKey { kind: WGHT, coord }))
        .unwrap();
    // Corrupting WGHT proves collision is independent of even undecodable
    // material data, while authenticated HGHT/COVR remain usable.
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(fixture.0.join(&reference.uri))
        .unwrap();
    file.seek(SeekFrom::Start(weight.payload_offset)).unwrap();
    file.write_all(&[0xff]).unwrap();
    file.sync_all().unwrap();
    let page = source
        .read_surface_page(coord, AssetReadCancellation::new())
        .await
        .unwrap();
    assert!(page.height.ticks.iter().all(|height| *height == 0));
    let stats = source.stats();
    let payloads: Vec<_> = stats
        .recent_reads
        .iter()
        .filter(|read| read.purpose.starts_with("collision-"))
        .collect();
    assert_eq!(payloads.len(), 2);
    for (read, kind) in payloads.into_iter().zip([HGHT, COVR]) {
        let entry = index
            .entries
            .iter()
            .find(|entry| entry.key == (PageKey { kind, coord }))
            .unwrap();
        assert_eq!(
            (read.offset, read.length),
            (entry.payload_offset, entry.stored_bytes)
        );
        assert!(read.length < reference.byte_length);
    }
    assert_eq!(stats.payloads_decoded, 2);
    assert!(
        source
            .read_page(coord, AssetReadCancellation::new())
            .await
            .is_err()
    );
}

#[test]
fn high_address_pins_survive_visual_unload_and_collision_cache_eviction() {
    let mut input = long_plane();
    input.tile_origin = [-1_000_000_001, 1_000_000_000];
    let fixture = Fixture::new(input);
    let (assets, mut scene, owner, origin) = setup(&fixture);
    let mut manager = TerrainCollisionManager::new(&assets, owner, origin, 0.0);
    let pinned = settle(&mut manager, &scene, bounds(2.0, 12.0));
    let expected = hit_ground(&pinned, 8.0);
    assert!((expected.center.y - 0.9).abs() < 0.001);
    let mut visual = TerrainStreamManager::new(&assets, owner, origin, 0.0);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        visual.update(&mut scene, [8.0, 8.0], -1.0).unwrap();
        if visual.is_settled() {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    visual.clear(&mut scene);
    assert_eq!(visual.stats().active_pages, 0);
    assert_eq!(hit_ground(&pinned, 8.0), expected);
    let before = pinned.surface().sample_height([8.0, 8.0]).unwrap();
    manager.clear();
    assert_eq!(manager.stats().resident_pages, 0);
    assert!(pinned.is_current());
    assert_eq!(pinned.surface().sample_height([8.0, 8.0]).unwrap(), before);
    assert_eq!(hit_ground(&pinned, 8.0), expected);
    assert!(matches!(before, TerrainSurfaceSample::Solid(_)));
}

#[test]
fn fluctuating_sweep_bounds_reuse_warm_pages_without_loading_pauses() {
    let fixture = Fixture::new(long_plane());
    let (assets, scene, owner, origin) = setup(&fixture);
    let mut manager = TerrainCollisionManager::new(&assets, owner, origin, 0.0);
    // The position stays at x=60. A long frame's conservative movement envelope
    // spans four pages; a short frame's envelope needs only the current page.
    let wide = bounds(2.0, 118.0);
    let narrow = bounds(58.0, 62.0);
    let pinned = settle(&mut manager, &scene, wide);
    assert_eq!(pinned.surface().page_count(), 4);
    let before = manager.stats();
    for frame in 0..100 {
        let closure = if frame % 2 == 0 { narrow } else { wide };
        assert_eq!(
            manager.update(&scene, closure),
            Ok(TerrainCollisionState::Ready),
            "already warm collision pages must not stall a variable-dt frame {frame}: {:?}",
            manager.stats()
        );
        let snapshot = manager.snapshot(&scene).unwrap();
        assert!((hit_ground(&snapshot, 60.0).center.y - 0.9).abs() < 0.001);
        assert_eq!(
            snapshot.surface().page_count(),
            if frame % 2 == 0 { 1 } else { 4 }
        );
        if frame % 2 == 0 {
            assert!(
                snapshot.surface().sample_height([112.0, 8.0]).is_err(),
                "cached neighbors must not silently expand the published query coverage"
            );
        }
    }
    let after = manager.stats();
    assert_eq!(after.loaded_pages, before.loaded_pages);
    assert_eq!(after.io.requests, before.io.requests);
    assert_eq!(after.io.payloads_decoded, before.io.payloads_decoded);
    assert_eq!(after.resident_pages, 4);
    assert!(pinned.is_current());
    assert!((hit_ground(&pinned, 112.0).center.y - 0.9).abs() < 0.001);
}

#[test]
fn shrinking_demands_do_not_starve_an_in_flight_wider_closure() {
    let fixture = Fixture::new(long_plane());
    let (assets, scene, owner, origin) = setup(&fixture);
    let narrow = bounds(58.0, 62.0);
    let page_bytes = {
        let mut probe = TerrainCollisionManager::new(&assets, owner, origin, 0.0);
        settle(&mut probe, &scene, narrow).surface().pinned_bytes()
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
    let mut manager = TerrainCollisionManager::with_config(
        &assets,
        owner,
        origin,
        0.0,
        TerrainCollisionConfig {
            max_pages: 4,
            max_decoded_bytes: page_bytes * 4,
            ..TerrainCollisionConfig::default()
        },
    );
    let wide = bounds(2.0, 118.0);
    let deadline = Instant::now() + Duration::from_secs(20);
    while manager.update(&scene, narrow).unwrap() != TerrainCollisionState::Ready {
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let before = manager.stats();
    assert_eq!(before.resident_pages, 1);
    let mut ready_wide = false;
    // The current-thread runtime does not run the worker between these two
    // updates. The next short frame therefore arrives during a genuine read,
    // rather than accidentally warming the wide closure before testing it.
    for _ in 0..100 {
        let state = manager.update(&scene, wide).unwrap();
        assert_eq!(manager.update(&scene, narrow), Ok(TerrainCollisionState::Ready));
        let snapshot = manager.snapshot(&scene).unwrap();
        assert_eq!(snapshot.surface().page_count(), 1);
        assert!(snapshot.surface().sample_height([112.0, 8.0]).is_err());
        let stats = manager.stats();
        assert!(stats.resident_pages + stats.pending_pages <= 4);
        assert!(stats.resident_bytes + stats.pending_bytes <= page_bytes * 4);
        if state == TerrainCollisionState::Ready {
            ready_wide = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let after = manager.stats();
    assert!(
        ready_wide,
        "compatible short frames repeatedly cancelled wider reads: loaded {} -> {}, cancelled {} -> {}",
        before.loaded_pages, after.loaded_pages, before.cancelled_requests, after.cancelled_requests,
    );
    assert_eq!(after.loaded_pages, before.loaded_pages + 3);
    assert_eq!(after.cancelled_requests, before.cancelled_requests);
    assert_eq!(after.resident_pages, 4);
    assert_eq!(manager.update(&scene, wide), Ok(TerrainCollisionState::Ready));
    let snapshot = manager.snapshot(&scene).unwrap();
    assert_eq!(snapshot.surface().page_count(), 4);
    assert!((hit_ground(&snapshot, 112.0).center.y - 0.9).abs() < 0.001);
    });
}

#[test]
fn incompatible_demands_cancel_prefetch_without_admitting_its_late_pages() {
    let fixture = Fixture::new(long_plane());
    let (assets, scene, owner, origin) = setup(&fixture);
    let narrow = bounds(42.0, 52.0);
    let mut manager = TerrainCollisionManager::with_config(
        &assets,
        owner,
        origin,
        0.0,
        TerrainCollisionConfig {
            max_pages: 3,
            ..TerrainCollisionConfig::default()
        },
    );
    let pinned = settle(&mut manager, &scene, narrow);
    let before = manager.stats();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        // Do not let this three-page worker run before changing the demand.
        assert_eq!(
            manager.update(&scene, bounds(2.0, 84.0)),
            Ok(TerrainCollisionState::Pending)
        );
        assert_eq!(
            manager.update(&scene, narrow),
            Ok(TerrainCollisionState::Ready)
        );
        assert_eq!(
            manager.stats().cancelled_requests,
            before.cancelled_requests
        );
        assert_eq!(manager.stats().pending_pages, 2);
        let disjoint = bounds(108.0, 118.0);
        assert_eq!(
            manager.update(&scene, disjoint),
            Ok(TerrainCollisionState::Pending)
        );
        assert_eq!(
            manager.stats().cancelled_requests,
            before.cancelled_requests + 1
        );
        assert!(manager.snapshot(&scene).is_err());
        let deadline = Instant::now() + Duration::from_secs(20);
        while manager.update(&scene, disjoint).unwrap() != TerrainCollisionState::Ready {
            let stats = manager.stats();
            assert!(stats.resident_pages + stats.pending_pages <= 3);
            assert!(Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(
            manager.stats().loaded_pages,
            before.loaded_pages + 1,
            "cancelled wider results must not enter the cache"
        );
        assert_eq!(manager.stats().resident_pages, 2);
        let current = manager.snapshot(&scene).unwrap();
        assert_eq!(current.surface().page_count(), 1);
        assert!(current.surface().sample_height([8.0, 8.0]).is_err());
        assert!((hit_ground(&current, 112.0).center.y - 0.9).abs() < 0.001);
        assert!(pinned.is_current());
        assert!((hit_ground(&pinned, 48.0).center.y - 0.9).abs() < 0.001);
    });
}

#[test]
fn collision_cache_reserves_missing_pages_and_evicts_lru_within_both_budgets() {
    let fixture = Fixture::new(long_plane());
    let (assets, scene, owner, origin) = setup(&fixture);
    let left_bounds = bounds(2.0, 12.0);
    let middle_bounds = bounds(42.0, 52.0);
    let right_bounds = bounds(74.0, 84.0);
    let page_bytes = {
        let mut probe = TerrainCollisionManager::new(&assets, owner, origin, 0.0);
        settle(&mut probe, &scene, left_bounds)
            .surface()
            .pinned_bytes()
    };
    // Enforce the count limit and the decoded-byte limit independently. The
    // second case allows 64 pages, so only actual byte admission can evict.
    for (max_pages, max_decoded_bytes) in [(2, page_bytes * 4), (64, page_bytes * 2)] {
        let mut manager = TerrainCollisionManager::with_config(
            &assets,
            owner,
            origin,
            0.0,
            TerrainCollisionConfig {
                max_pages,
                max_decoded_bytes,
                ..TerrainCollisionConfig::default()
            },
        );
        let left = settle(&mut manager, &scene, left_bounds);
        let middle = settle(&mut manager, &scene, middle_bounds);
        assert_eq!(manager.stats().resident_pages, 2);
        assert_eq!(manager.stats().resident_bytes, page_bytes * 2);
        // Refresh the older left page; a FIFO or address-ordered cache would
        // incorrectly remove it when the right page needs admission.
        assert_eq!(
            manager.update(&scene, left_bounds),
            Ok(TerrainCollisionState::Ready)
        );
        let loaded = manager.stats().loaded_pages;
        assert_eq!(
            manager.update(&scene, right_bounds),
            Ok(TerrainCollisionState::Pending)
        );
        assert_eq!(
            manager.stats().resident_pages,
            1,
            "reserve space before reading a missing page"
        );
        assert_eq!(manager.stats().resident_bytes, page_bytes);
        assert!(
            manager.snapshot(&scene).is_err(),
            "a new demand is not covered by its warm neighbor"
        );
        let right = settle(&mut manager, &scene, right_bounds);
        assert_eq!(manager.stats().resident_pages, 2);
        assert_eq!(manager.stats().resident_bytes, page_bytes * 2);
        assert_eq!(manager.stats().loaded_pages, loaded + 1);
        assert_eq!(manager.stats().evicted_pages, 1);
        let reads = manager.stats().io.requests;
        assert_eq!(
            manager.update(&scene, left_bounds),
            Ok(TerrainCollisionState::Ready)
        );
        assert_eq!(manager.stats().io.requests, reads);
        assert_eq!(manager.stats().loaded_pages, loaded + 1);
        assert!(
            middle.is_current(),
            "cache eviction does not revoke an authenticated pinned snapshot"
        );
        assert!((hit_ground(&middle, 48.0).center.y - 0.9).abs() < 0.001);
        assert!((hit_ground(&left, 8.0).center.y - 0.9).abs() < 0.001);
        assert!((hit_ground(&right, 80.0).center.y - 0.9).abs() < 0.001);
        assert_eq!(
            manager.update(&scene, middle_bounds),
            Ok(TerrainCollisionState::Pending),
            "the least recently used middle page must actually have been evicted"
        );
        settle(&mut manager, &scene, middle_bounds);
        assert!(manager.stats().resident_pages <= max_pages);
        assert!(manager.stats().resident_bytes <= max_decoded_bytes);
    }
}

#[test]
fn whole_sweep_waits_for_middle_pages_and_corruption_is_not_empty_space() {
    let fixture = Fixture::new(long_plane());
    let (assets, scene, owner, origin) = setup(&fixture);
    let mut manager = TerrainCollisionManager::new(&assets, owner, origin, 0.0);
    let left = settle(&mut manager, &scene, bounds(2.0, 12.0));
    let right = settle(&mut manager, &scene, bounds(108.0, 118.0));
    let capsule = VerticalCapsule {
        radius: 0.3,
        half_height: 0.6,
    };
    assert!(
        left.vertical_capsule_cast(
            Vec3::new(8.0, 3.0, 8.0),
            capsule,
            Vec3::new(104.0, 0.0, 0.0)
        )
        .is_err()
    );
    assert!(
        right
            .vertical_capsule_cast(
                Vec3::new(112.0, 3.0, 8.0),
                capsule,
                Vec3::new(-104.0, 0.0, 0.0)
            )
            .is_err()
    );
    let handle = scene.terrain_instance(owner).unwrap().asset;
    let source = assets.terrain_source(handle).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let coord = PageCoord { lod: 0, x: 1, z: 0 };
    let index = runtime
        .block_on(source.index(
            coord.location(&source.root.grid),
            AssetReadCancellation::new(),
        ))
        .unwrap();
    let entry = index
        .entries
        .iter()
        .find(|entry| entry.key == (PageKey { kind: HGHT, coord }))
        .unwrap();
    let reference = source
        .root
        .container(coord.location(&source.root.grid))
        .unwrap();
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(fixture.0.join(&reference.uri))
        .unwrap();
    file.seek(SeekFrom::Start(entry.payload_offset)).unwrap();
    let mut byte = [0u8];
    file.read_exact(&mut byte).unwrap();
    byte[0] ^= 0xff;
    file.seek(SeekFrom::Start(entry.payload_offset)).unwrap();
    file.write_all(&byte).unwrap();
    file.sync_all().unwrap();
    let closure = CharacterCollisionBounds::closed_vertical_capsule_sweep(
        Vec3::new(8.0, 3.0, 8.0),
        capsule,
        Vec3::new(104.0, 0.0, 0.0),
    )
    .unwrap()
    .expanded(1.0)
    .unwrap();
    assert_eq!(
        manager.update(&scene, closure),
        Ok(TerrainCollisionState::Pending)
    );
    assert!(manager.snapshot(&scene).is_err());
    let deadline = Instant::now() + Duration::from_secs(20);
    while manager.update(&scene, closure).is_ok() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(manager.snapshot(&scene).is_err());
    let reads = manager.stats().io.requests;
    for _ in 0..10 {
        assert_eq!(
            manager.update(&scene, closure),
            Err(CharacterCollisionQueryError::Unavailable)
        );
    }
    assert_eq!(
        manager.stats().io.requests,
        reads,
        "a failed demand must not retry every frame"
    );
}

#[test]
fn stale_allocation_and_scene_frame_reject_old_queries_and_late_results() {
    let fixture = Fixture::new(long_plane());
    let (assets, mut scene, owner, origin) = setup(&fixture);
    let mut manager = TerrainCollisionManager::new(&assets, owner, origin, 0.0);
    let previous = settle(&mut manager, &scene, bounds(2.0, 12.0));
    let handle = scene.terrain_instance(owner).unwrap().asset;
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(assets.reload_terrain_async(handle, fixture.root()))
        .unwrap();
    assert!(
        !previous.is_current(),
        "reload is detected without waiting for a manager tick"
    );
    assert_eq!(
        previous.vertical_capsule_overlap(
            Vec3::new(8.0, 3.0, 8.0),
            VerticalCapsule {
                radius: 0.3,
                half_height: 0.6
            }
        ),
        Err(CharacterCollisionQueryError::Unavailable)
    );
    let current = settle(&mut manager, &scene, bounds(2.0, 12.0));
    scene.node_mut(owner).unwrap().transform.position.x = 1.0;
    assert!(manager.snapshot(&scene).is_err());
    assert!(!current.is_current());
    manager.update(&scene, bounds(100.0, 110.0)).unwrap();
    scene.remove_node(owner);
    assert_eq!(
        manager.update(&scene, bounds(100.0, 110.0)),
        Err(CharacterCollisionQueryError::Unavailable)
    );
    std::thread::sleep(Duration::from_millis(10));
    assert!(manager.snapshot(&scene).is_err());
    assert_eq!(manager.stats().resident_pages, 0);
    assets.remove_terrain(handle);
    assert!(!current.is_current());
}

#[test]
fn cancelled_demands_do_not_activate_and_pin_budgets_are_enforced() {
    let fixture = Fixture::new(long_plane());
    let (assets, scene, owner, origin) = setup(&fixture);
    let config = TerrainCollisionConfig {
        max_published_snapshots: 1,
        ..TerrainCollisionConfig::default()
    };
    let mut manager = TerrainCollisionManager::with_config(&assets, owner, origin, 0.0, config);
    assert_eq!(
        manager.update(&scene, bounds(2.0, 12.0)),
        Ok(TerrainCollisionState::Pending)
    );
    manager.update(&scene, bounds(108.0, 118.0)).unwrap();
    let right = settle(&mut manager, &scene, bounds(108.0, 118.0));
    assert_eq!(manager.stats().resident_pages, 1);
    assert!(manager.stats().cancelled_requests >= 1);
    assert!(right.surface().sample_height([8.0, 8.0]).is_err());
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if manager.update(&scene, bounds(2.0, 12.0)).is_err() {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        manager
            .stats()
            .last_error
            .as_deref()
            .unwrap()
            .contains("pin budget")
    );
    assert!(right.is_current());
    drop(right);
    manager.retry();
    let left = settle(&mut manager, &scene, bounds(2.0, 12.0));
    assert!(left.surface().sample_height([8.0, 8.0]).is_ok());
    let mut limited = TerrainCollisionManager::with_config(
        &assets,
        owner,
        origin,
        0.0,
        TerrainCollisionConfig {
            max_pages: 1,
            ..TerrainCollisionConfig::default()
        },
    );
    let requests = assets
        .terrain_source(scene.terrain_instance(owner).unwrap().asset)
        .unwrap()
        .stats()
        .requests;
    assert_eq!(
        limited.update(&scene, bounds(2.0, 118.0)),
        Err(CharacterCollisionQueryError::Unavailable)
    );
    assert_eq!(limited.stats().pending_pages, 0);
    assert_eq!(
        limited.stats().io.requests,
        requests,
        "oversized closures are rejected before I/O"
    );
}

#[test]
fn bare_scene_rebase_requires_explicit_collision_frame_acknowledgement() {
    let fixture = Fixture::new(long_plane());
    let (assets, mut scene, owner, origin) = setup(&fixture);
    let mut manager = TerrainCollisionManager::new(&assets, owner, origin, 0.0);
    assert!(
        manager.validate_world_origin(&scene).is_ok(),
        "origin validation needs no resident pages"
    );
    let misaligned = TerrainCollisionManager::new(&assets, owner, [32, 0], 0.0);
    assert!(misaligned.validate_world_origin(&scene).is_err());
    let old = settle(&mut manager, &scene, bounds(2.0, 12.0));
    scene.rebase_world([64, 0], 0.0).unwrap();
    assert!(manager.snapshot(&scene).is_err());
    assert!(!old.is_current());
    assert_eq!(
        manager.update(&scene, bounds(-62.0, -52.0)),
        Err(CharacterCollisionQueryError::Unavailable)
    );
    manager.set_origin([64, 0], 0.0);
    let current = settle(&mut manager, &scene, bounds(-62.0, -52.0));
    assert!((hit_ground(&current, -56.0).center.y - 0.9).abs() < 1e-5);
}

#[test]
fn acknowledged_scene_origin_rejects_a_different_terrain_metric() {
    let fixture = Fixture::new(long_plane());
    let (assets, mut scene, owner, origin) = setup(&fixture);
    scene
        .set_initial_world_origin(myth_scene::WorldOrigin {
            cell_size_m: [2.0, 1.0],
            ..myth_scene::WorldOrigin::default()
        })
        .unwrap();
    let mut manager = TerrainCollisionManager::new(&assets, owner, origin, 0.0);
    assert!(manager.validate_world_origin(&scene).is_err());
    assert_eq!(
        manager.update(&scene, bounds(2.0, 12.0)),
        Err(CharacterCollisionQueryError::Unavailable)
    );
    assert!(manager.snapshot(&scene).is_err());
    assert_eq!(manager.stats().pending_pages, 0);
}
