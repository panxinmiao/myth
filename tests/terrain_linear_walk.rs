#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
use myth::{
    app::{StreamedWalkAdvance, TerrainWalkSession, WalkCommand, WalkControls, WalkMode},
    assets::{AssetReadCancellation, AssetServer, terrain::*},
    prelude::{Scene, Vec2, Vec3},
    resources::CharacterCollisionQuery,
    scene::TerrainInstance,
    terrain::{cook::*, linear_content::*},
};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let folder =
            std::env::temp_dir().join(format!("myth-linear-walk-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut input = fixture_input(false);
        input.tile_origin = [0, 0];
        input.tile_count = [4, 2];
        input.heights_m = vec![0.0; 129 * 65];
        input.coverage = vec![0; 128 * 64];
        input.weights.clear();
        let terrain = import_samples(&input).unwrap();
        let point = |x, z, y| LinearPoint {
            base_cell: [x, z],
            offset_m: [0., y, 0.],
        };
        let bridge = LinearFeature {
            id: uuid::Uuid::new_v4().to_string(),
            kind: LinearKind::Bridge,
            points: vec![point(32, 16, 5.), point(96, 16, 5.)],
            width_m: 8.,
            shoulder_m: 0.,
            bed_depth_m: 0.,
            wall_height_m: 0.,
            layer_id: None,
            binding_slot: "bridge".into(),
        };
        let water = LinearFeature {
            id: uuid::Uuid::new_v4().to_string(),
            kind: LinearKind::River,
            points: vec![point(8, 48, 2.), point(120, 48, 2.)],
            width_m: 8.,
            shoulder_m: 0.,
            bed_depth_m: 3.,
            wall_height_m: 0.,
            layer_id: None,
            binding_slot: "water".into(),
        };
        let author = LinearContentSource {
            version: 1,
            dataset_id: terrain.root.dataset_id.clone(),
            terrain_grid_id: terrain.root.grid_id.clone(),
            namespace: uuid::Uuid::new_v4().to_string(),
            features: vec![bridge, water],
        };
        let mut baked = bake_linear_content(&terrain, &author).unwrap();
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
        Self(folder)
    }
    fn setup(&self, radius: f64) -> (AssetServer, Scene, myth::NodeHandle, TerrainLinearStreamer) {
        let assets = AssetServer::new();
        let handle = assets
            .load_terrain(self.0.join("world.myth-terrain"))
            .unwrap();
        let terrain = assets.terrain_source(handle).unwrap();
        let source = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(TerrainLinearSource::open_bound(
                terrain.uri(),
                &terrain.root,
                &terrain.root.content_refs[0],
                AssetReadCancellation::new(),
            ))
            .unwrap();
        let mut scene = Scene::new();
        let owner = scene.add_terrain_instance("walk bridge", TerrainInstance::new(handle));
        let runtime = TerrainLinearStreamer::new(
            Arc::new(source),
            scene
                .terrain_instance(owner)
                .unwrap()
                .instance_id
                .to_string(),
            TerrainLinearConfig {
                load_distance_m: radius,
                unload_distance_m: radius,
                ..Default::default()
            },
        )
        .unwrap();
        (assets, scene, owner, runtime)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn settle(stream: &mut TerrainLinearStreamer, x: i64) -> Arc<TerrainLinearSnapshot> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let state = stream
            .update(&[TerrainLinearFocus {
                base_cells: [x, 16],
                offset_m: [0., 0.],
            }])
            .unwrap();
        assert_ne!(state, TerrainLinearState::Failed);
        if state == TerrainLinearState::Ready {
            return stream.snapshot().unwrap();
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
}
fn spawn(
    session: &mut TerrainWalkSession,
    scene: &Scene,
    controls: &mut WalkControls,
    extra: &[&dyn CharacterCollisionQuery],
    eye: Vec3,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if session
            .spawn(scene, controls, extra, &[eye], 15., 1)
            .unwrap()
            .is_some()
        {
            return;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
}
fn walk_to(
    session: &mut TerrainWalkSession,
    scene: &Scene,
    controls: &mut WalkControls,
    collider: &TerrainLinearCollisionSnapshot,
    x: f32,
    height: f32,
) {
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut ready = 0;
    while controls.eye_position().x < x {
        collider.validate_scene(scene).unwrap();
        let before = controls.eye_position();
        match session
            .advance(
                scene,
                controls,
                &[collider],
                WalkCommand {
                    movement: Vec2::Y,
                    ..Default::default()
                },
                1. / 60.,
            )
            .unwrap()
        {
            StreamedWalkAdvance::Pending => {
                assert_eq!(controls.eye_position(), before);
                std::thread::sleep(Duration::from_millis(1));
            }
            StreamedWalkAdvance::Ready(_) => {
                ready += 1;
                assert!(
                    (controls.eye_position().y - height - controls.config().eye_height).abs()
                        < 0.08
                );
                assert_eq!(controls.mode(), WalkMode::Grounded);
            }
        }
        assert!(Instant::now() < deadline);
    }
    assert!(ready > 60);
}

#[test]
fn real_walk_controls_cross_region_bridge_above_and_below_and_water_is_not_ground() {
    let fixture = Fixture::new();
    let (assets, scene, owner, mut stream) = fixture.setup(128.);
    let snapshot = settle(&mut stream, 64);
    let collider =
        TerrainLinearCollisionSnapshot::new(snapshot, &assets, &scene, owner, 4096).unwrap();
    for (eye, ground) in [
        (Vec3::new(52., 10., 16.), 5.),
        (Vec3::new(52., 3., 16.), 0.),
        (Vec3::new(52., 10., 48.), -1.),
    ] {
        let mut session = TerrainWalkSession::new(&assets, owner, [0, 0], 0.);
        let mut controls = WalkControls::new(eye, eye + Vec3::X);
        spawn(&mut session, &scene, &mut controls, &[&collider], eye);
        assert!((controls.eye_position().y - ground - controls.config().eye_height).abs() < 0.08);
        walk_to(&mut session, &scene, &mut controls, &collider, 76., ground);
    }
}

#[test]
fn missing_linear_region_holds_complete_controller_state_until_region_arrives() {
    let fixture = Fixture::new();
    let (assets, scene, owner, mut stream) = fixture.setup(8.);
    let partial = settle(&mut stream, 4);
    assert_eq!(partial.pages.len(), 1);
    let collider =
        TerrainLinearCollisionSnapshot::new(partial, &assets, &scene, owner, 4096).unwrap();
    let mut session = TerrainWalkSession::new(&assets, owner, [0, 0], 0.);
    let eye = Vec3::new(60., 10., 16.);
    let mut controls = WalkControls::new(eye, eye + Vec3::X);
    spawn(&mut session, &scene, &mut controls, &[&collider], eye);
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut ready = 0;
    loop {
        collider.validate_scene(&scene).unwrap();
        let position = controls.eye_position();
        let forward = controls.view_forward();
        let velocity = controls.velocity();
        match session
            .advance(
                &scene,
                &mut controls,
                &[&collider],
                WalkCommand {
                    movement: Vec2::Y,
                    ..Default::default()
                },
                1. / 60.,
            )
            .unwrap()
        {
            StreamedWalkAdvance::Ready(_) => {
                ready += 1;
            }
            StreamedWalkAdvance::Pending => {
                assert_eq!(controls.eye_position(), position);
                assert_eq!(controls.view_forward(), forward);
                assert_eq!(controls.velocity(), velocity);
                if ready > 10 && session.collision().stats().pending_pages == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(Instant::now() < deadline);
    }
    assert!(controls.eye_position().x < 64.);
    let complete = settle(&mut stream, 64);
    let collider =
        TerrainLinearCollisionSnapshot::new(complete, &assets, &scene, owner, 4096).unwrap();
    walk_to(&mut session, &scene, &mut controls, &collider, 76., 5.);
    stream.remove();
    let position = controls.eye_position();
    let forward = controls.view_forward();
    let velocity = controls.velocity();
    assert!(matches!(
        session
            .advance(
                &scene,
                &mut controls,
                &[&collider],
                WalkCommand {
                    movement: Vec2::Y,
                    look_delta: Vec2::new(0.3, 0.2),
                    jump_requested: true,
                    ..Default::default()
                },
                0.1
            )
            .unwrap(),
        StreamedWalkAdvance::Pending
    ));
    assert_eq!(controls.eye_position(), position);
    assert_eq!(controls.view_forward(), forward);
    assert_eq!(controls.velocity(), velocity);
}

#[test]
fn disabled_bridge_state_removes_collision_and_cannot_leak_to_second_terrain_instance() {
    use myth::app::{TerrainContentState, TerrainContentStateKey, TerrainContentStateLimits};
    let fixture = Fixture::new();
    let (assets, scene, owner, mut stream) = fixture.setup(128.);
    let snapshot = settle(&mut stream, 64);
    let manifest = &snapshot.source.manifest;
    let instance = scene.terrain_instance(owner).unwrap().instance_id;
    let author = snapshot
        .pages
        .values()
        .flat_map(|page| &page.meshes)
        .find(|mesh| mesh.kind == LinearKind::Bridge)
        .unwrap()
        .author_id
        .clone();
    let key = TerrainContentStateKey::from_linear_manifest(instance, manifest).unwrap();
    let mut state = TerrainContentState::default();
    let limits = TerrainContentStateLimits::default();
    state.bind(key.clone(), limits).unwrap();
    state
        .suppress(
            &key,
            &linear_object_id(&manifest.namespace, &author).unwrap(),
            limits,
        )
        .unwrap();
    let suppression = state.snapshot(&key).unwrap();
    let disabled =
        TerrainLinearCollisionSnapshot::new(snapshot.clone(), &assets, &scene, owner, 4096)
            .unwrap()
            .with_state(suppression.clone())
            .unwrap();
    let eye = Vec3::new(52., 10., 16.);
    let mut controls = WalkControls::new(eye, eye + Vec3::X);
    let mut session = TerrainWalkSession::new(&assets, owner, [0, 0], 0.);
    spawn(&mut session, &scene, &mut controls, &[&disabled], eye);
    assert!((controls.eye_position().y - controls.config().eye_height).abs() < 0.08);
    let mut wrong = suppression;
    wrong.instance_id = uuid::Uuid::new_v4();
    assert!(
        TerrainLinearCollisionSnapshot::new(snapshot, &assets, &scene, owner, 4096)
            .unwrap()
            .with_state(wrong)
            .is_err()
    );
}
