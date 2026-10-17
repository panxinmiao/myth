#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
use glam::Vec3;
use myth_assets::{AssetReadCancellation, AssetServer, terrain::*};
use myth_resources::{CharacterCollisionQuery, CharacterCollisionQueryError, VerticalCapsule};
use myth_scene::{Scene, TerrainInstance, WorldOrigin};
use myth_terrain::{cook::*, linear_content::*};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

struct Fixture {
    folder: PathBuf,
    base: [i64; 2],
}
impl Fixture {
    fn new(high: bool) -> Self {
        let folder =
            std::env::temp_dir().join(format!("myth-linear-stream-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut input = fixture_input(false);
        input.tile_origin = if high { [1 << 40, -(1 << 40)] } else { [0, 0] };
        input.tile_count = [4, 2];
        input.heights_m = vec![0.0; 129 * 65];
        input.coverage = vec![0; 128 * 64];
        input.weights.clear();
        let data = import_samples(&input).unwrap();
        let base = [input.tile_origin[0] * 32, input.tile_origin[1] * 32];
        let point = |x, z, y| LinearPoint {
            base_cell: [base[0] + x, base[1] + z],
            offset_m: [0.0, y, 0.0],
        };
        let feature = |kind, points, width, bed, wall, slot: &str| LinearFeature {
            id: uuid::Uuid::new_v4().to_string(),
            kind,
            points,
            width_m: width,
            shoulder_m: 0.0,
            bed_depth_m: bed,
            wall_height_m: wall,
            layer_id: None,
            binding_slot: slot.into(),
        };
        let author = LinearContentSource {
            version: 1,
            dataset_id: data.root.dataset_id.clone(),
            terrain_grid_id: data.root.grid_id.clone(),
            namespace: uuid::Uuid::new_v4().to_string(),
            features: vec![
                feature(
                    LinearKind::Bridge,
                    vec![point(48, 12, 5.0), point(80, 12, 5.0)],
                    6.0,
                    0.0,
                    0.0,
                    "bridge",
                ),
                feature(
                    LinearKind::River,
                    vec![point(8, 48, 2.0), point(120, 48, 2.0)],
                    8.0,
                    3.0,
                    0.0,
                    "water",
                ),
                feature(
                    LinearKind::CaveWall,
                    vec![point(70, 20, 0.0), point(70, 28, 0.0)],
                    0.0,
                    0.0,
                    8.0,
                    "wall",
                ),
            ],
        };
        let mut baked = bake_linear_content(&data, &author).unwrap();
        let manifest = publish_linear_content(&baked, &folder.join("linear")).unwrap();
        baked.terrain.root.content_refs = vec![
            baked
                .manifest
                .content_ref(format!(
                    "linear/{}",
                    manifest.file_name().unwrap().to_str().unwrap()
                ))
                .unwrap(),
        ];
        publish(
            &mut baked.terrain,
            &folder.join("source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut cooked = cook(&baked.terrain, &CookRecipe::default()).unwrap();
        publish(
            &mut cooked,
            &folder.join("world.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        Self { folder, base }
    }
    fn setup(
        &self,
    ) -> (
        AssetServer,
        Scene,
        myth_core::NodeHandle,
        Arc<TerrainLinearSource>,
    ) {
        let assets = AssetServer::new();
        let handle = assets
            .load_terrain(self.folder.join("world.myth-terrain"))
            .unwrap();
        let source = assets.terrain_source(handle).unwrap();
        let linear = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(TerrainLinearSource::open_bound(
                source.uri(),
                &source.root,
                &source.root.content_refs[0],
                AssetReadCancellation::new(),
            ))
            .unwrap();
        let mut scene = Scene::new();
        scene
            .set_initial_world_origin(WorldOrigin {
                base_cells: self.base,
                ..Default::default()
            })
            .unwrap();
        let owner = scene.add_terrain_instance("bridge terrain", TerrainInstance::new(handle));
        (assets, scene, owner, Arc::new(linear))
    }
    fn focus(&self, x: i64) -> TerrainLinearFocus {
        TerrainLinearFocus {
            base_cells: [self.base[0] + x, self.base[1] + 12],
            offset_m: [0.0, 0.0],
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}
fn settle(
    runtime: &mut TerrainLinearStreamer,
    focus: TerrainLinearFocus,
) -> Arc<TerrainLinearSnapshot> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let state = runtime.update(&[focus]).unwrap();
        assert_ne!(state, TerrainLinearState::Failed, "{:?}", runtime.stats());
        if state == TerrainLinearState::Ready {
            return runtime.snapshot().unwrap();
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn capsule() -> VerticalCapsule {
    VerticalCapsule {
        radius: 0.25,
        half_height: 0.5,
    }
}

#[test]
fn bridge_and_wall_colliders_require_complete_sweep_regions_and_ignore_water() {
    let fixture = Fixture::new(false);
    let (assets, scene, owner, source) = fixture.setup();
    let instance = scene
        .terrain_instance(owner)
        .unwrap()
        .instance_id
        .to_string();
    let mut runtime = TerrainLinearStreamer::new(
        source.clone(),
        instance,
        TerrainLinearConfig {
            load_distance_m: 8.0,
            unload_distance_m: 8.0,
            ..Default::default()
        },
    )
    .unwrap();
    let left = settle(&mut runtime, fixture.focus(4));
    assert_eq!(left.pages.len(), 1);
    let collider =
        TerrainLinearCollisionSnapshot::new(left.clone(), &assets, &scene, owner, 4096).unwrap();
    let hit = collider
        .vertical_capsule_cast(
            Vec3::new(54.0, 8.0, 12.0),
            capsule(),
            Vec3::new(0.0, -6.0, 0.0),
        )
        .unwrap()
        .unwrap();
    assert!((hit.center.y - 5.75).abs() < 0.001);
    assert!(
        collider
            .vertical_capsule_cast(
                Vec3::new(24.0, 8.0, 48.0),
                capsule(),
                Vec3::new(0.0, -12.0, 0.0)
            )
            .unwrap()
            .is_none()
    );
    assert_eq!(
        collider.vertical_capsule_cast(
            Vec3::new(60.0, 2.0, 12.0),
            capsule(),
            Vec3::new(12.0, 0.0, 0.0)
        ),
        Err(CharacterCollisionQueryError::Unavailable)
    );
    let all = settle(&mut runtime, fixture.focus(64));
    assert_eq!(all.pages.len(), 2);
    assert!(!left.is_current());
    let collider = TerrainLinearCollisionSnapshot::new(all, &assets, &scene, owner, 4096).unwrap();
    assert!(
        collider
            .vertical_capsule_cast(
                Vec3::new(60.0, 2.0, 12.0),
                capsule(),
                Vec3::new(12.0, 0.0, 0.0)
            )
            .unwrap()
            .is_none()
    );
    let wall = collider
        .vertical_capsule_cast(
            Vec3::new(65.0, 4.0, 24.0),
            capsule(),
            Vec3::new(10.0, 0.0, 0.0),
        )
        .unwrap()
        .unwrap();
    assert!((wall.center.x - 69.75).abs() < 0.001);
    runtime.update(&[fixture.focus(10000)]).unwrap();
    assert_eq!(runtime.stats().resident_bytes, 0);
    assert!(runtime.stats().unloaded_pages >= 2);
    assert_eq!(
        collider.vertical_capsule_cast(
            Vec3::new(65.0, 4.0, 24.0),
            capsule(),
            Vec3::new(10.0, 0.0, 0.0)
        ),
        Err(CharacterCollisionQueryError::Unavailable)
    );
}

#[test]
fn high_address_rebase_reuses_region_records_and_invalidates_old_collision_frame() {
    let fixture = Fixture::new(true);
    let (assets, mut scene, owner, source) = fixture.setup();
    let mut runtime = TerrainLinearStreamer::new(
        source.clone(),
        scene
            .terrain_instance(owner)
            .unwrap()
            .instance_id
            .to_string(),
        Default::default(),
    )
    .unwrap();
    let snapshot = settle(&mut runtime, fixture.focus(64));
    let before =
        TerrainLinearCollisionSnapshot::new(snapshot.clone(), &assets, &scene, owner, 4096)
            .unwrap();
    let a = before
        .vertical_capsule_cast(
            Vec3::new(54.0, 8.0, 12.0),
            capsule(),
            Vec3::new(0.0, -6.0, 0.0),
        )
        .unwrap()
        .unwrap();
    let reads = source.stats().requests;
    scene
        .rebase_world([fixture.base[0] + 64, fixture.base[1]], 1.0)
        .unwrap();
    assert_eq!(
        before.validate_scene(&scene),
        Err(CharacterCollisionQueryError::Unavailable)
    );
    let after =
        TerrainLinearCollisionSnapshot::new(snapshot, &assets, &scene, owner, 4096).unwrap();
    let b = after
        .vertical_capsule_cast(
            Vec3::new(-10.0, 7.0, 12.0),
            capsule(),
            Vec3::new(0.0, -6.0, 0.0),
        )
        .unwrap()
        .unwrap();
    assert!((a.fraction - b.fraction).abs() < 1e-6);
    assert_eq!(source.stats().requests, reads);
    assets.remove_terrain(scene.terrain_instance(owner).unwrap().asset);
    assert_eq!(
        after.vertical_capsule_cast(
            Vec3::new(-10.0, 7.0, 12.0),
            capsule(),
            Vec3::new(0.0, -6.0, 0.0)
        ),
        Err(CharacterCollisionQueryError::Unavailable)
    );
}

#[test]
fn geometry_vertex_budget_rejects_before_payload_reads() {
    let fixture = Fixture::new(false);
    let (_, scene, owner, source) = fixture.setup();
    let mut runtime = TerrainLinearStreamer::new(
        source.clone(),
        scene
            .terrain_instance(owner)
            .unwrap()
            .instance_id
            .to_string(),
        TerrainLinearConfig {
            max_vertices: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(runtime.update(&[fixture.focus(64)]).is_err());
    assert_eq!(source.stats().requests, 1);
    assert_eq!(runtime.stats().resident_pages, 0);
    assert!(!runtime.is_pending());
}
