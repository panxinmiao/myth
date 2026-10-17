#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]

use myth::{
    app::{StreamedWalkAdvance, TerrainWalkSession, WalkCommand, WalkControls, WalkMode},
    assets::{AssetServer, terrain::TerrainStreamManager},
    prelude::{Scene, UnlitMaterial, Vec2, Vec3, Vec4},
    resources::{
        CapsuleCastHit, CapsuleOverlap, CharacterCollisionQuery, CharacterCollisionQueryError,
        TriangleMeshCollider, VerticalCapsule,
    },
    scene::TerrainInstance,
    terrain::cook::{CookRecipe, PublishFault, cook, fixture_input, import_samples, publish},
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("terrain-walk-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        let mut input = fixture_input(false);
        // The analytic slope lets the controller's support be checked without
        // calling the implementation's height interpolation as an oracle.
        for z in 0..65 {
            for x in 0..65 {
                input.heights_m[z * 65 + x] = x as f64 * 0.06 + z as f64 * 0.04;
            }
        }
        let mut source = import_samples(&input).unwrap();
        publish(
            &mut source,
            &path.join("source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut cooked = cook(&source, &CookRecipe::default()).unwrap();
        publish(
            &mut cooked,
            &path.join("world.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        Self(path)
    }
    fn setup(&self) -> (AssetServer, Scene, myth::NodeHandle, [i64; 2]) {
        let assets = AssetServer::new();
        let handle = assets
            .load_terrain(self.0.join("world.myth-terrain"))
            .unwrap();
        let mut instance = TerrainInstance::new(handle);
        let root = assets.terrains.get(handle).unwrap().root.clone();
        let material = assets.materials.add(UnlitMaterial::new(Vec4::ONE));
        for layer in &root.layers {
            instance
                .material_bindings
                .insert(layer.material_slot.clone(), material);
        }
        let mut scene = Scene::new();
        let owner = scene.add_terrain_instance("walk terrain", instance);
        (assets, scene, owner, [-32, 0])
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn spawn(
    session: &mut TerrainWalkSession,
    scene: &Scene,
    controls: &mut WalkControls,
    extra: &[&dyn CharacterCollisionQuery],
    eye: Vec3,
) -> Vec3 {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(eye) = session
            .spawn(scene, controls, extra, &[eye], 15.0, 1)
            .unwrap()
        {
            return eye;
        }
        assert!(
            Instant::now() < deadline,
            "spawn timed out: {:?}",
            session.collision().stats()
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn controller_crosses_tiles_and_four_tile_corner_without_visual_residency() {
    let fixture = Fixture::new();
    let (assets, mut scene, owner, origin) = fixture.setup();
    let mut session = TerrainWalkSession::new(&assets, owner, origin, 0.0);
    let eye = Vec3::new(27.0, 10.0, 27.0);
    let mut controls = WalkControls::new(eye, eye + Vec3::new(1.0, 0.0, 1.0));
    spawn(&mut session, &scene, &mut controls, &[], eye);
    // A separate visual adapter owns no collision pages and can be unloaded.
    let mut visual = TerrainStreamManager::new(&assets, owner, origin, 0.0);
    visual.clear(&mut scene);
    let command = WalkCommand {
        movement: Vec2::Y,
        ..Default::default()
    };
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut ready = 0;
    while ready < 330 {
        let before = controls.eye_position();
        match session
            .advance(&scene, &mut controls, &[], command, 1.0 / 60.0)
            .unwrap()
        {
            StreamedWalkAdvance::Pending => {
                assert_eq!(controls.eye_position(), before);
                std::thread::sleep(Duration::from_millis(1));
            }
            StreamedWalkAdvance::Ready(_) => {
                ready += 1;
                let p = controls.eye_position();
                let expected = p.x * 0.06 + p.z * 0.04 + controls.config().eye_height;
                assert!(
                    (p.y - expected).abs() < 0.08,
                    "lost support at {p:?}, expected {expected}"
                );
                assert_eq!(controls.mode(), WalkMode::Grounded);
            }
        }
        assert!(Instant::now() < deadline);
    }
    assert!(controls.eye_position().x > 34.0 && controls.eye_position().z > 34.0);
    assert!(session.collision().stats().loaded_pages >= 4);
    assert_eq!(visual.stats().active_pages, 0);
}

struct Missing;
impl CharacterCollisionQuery for Missing {
    fn vertical_capsule_cast(
        &self,
        _: Vec3,
        _: VerticalCapsule,
        _: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        Err(CharacterCollisionQueryError::Unavailable)
    }
    fn vertical_capsule_overlap(
        &self,
        _: Vec3,
        _: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        Err(CharacterCollisionQueryError::Unavailable)
    }
}

#[test]
fn hole_platform_and_missing_provider_use_one_atomic_walk_transaction() {
    let fixture = Fixture::new();
    let (assets, scene, owner, origin) = fixture.setup();
    let mut session = TerrainWalkSession::new(&assets, owner, origin, 0.0);
    let platform = TriangleMeshCollider::new(vec![
        [
            Vec3::new(27.0, -2.0, 13.0),
            Vec3::new(27.0, -2.0, 20.0),
            Vec3::new(36.0, -2.0, 20.0),
        ],
        [
            Vec3::new(27.0, -2.0, 13.0),
            Vec3::new(36.0, -2.0, 20.0),
            Vec3::new(36.0, -2.0, 13.0),
        ],
    ])
    .unwrap();
    let eye = Vec3::new(31.0, 8.0, 16.0);
    let mut controls = WalkControls::new(eye, eye + Vec3::X);
    let landed = spawn(&mut session, &scene, &mut controls, &[&platform], eye);
    assert!((landed.y - (-2.0 + controls.config().eye_height)).abs() < 0.08);
    let position = controls.eye_position();
    let forward = controls.view_forward();
    let command = WalkCommand {
        movement: Vec2::Y,
        look_delta: Vec2::new(0.4, 0.2),
        jump_requested: true,
        ..Default::default()
    };
    let result = session
        .advance(&scene, &mut controls, &[&platform, &Missing], command, 0.1)
        .unwrap();
    assert!(matches!(result, StreamedWalkAdvance::Pending));
    assert_eq!(controls.eye_position(), position);
    assert_eq!(controls.view_forward(), forward);
    assert_eq!(controls.velocity(), Vec3::ZERO);
}

#[test]
fn rebasing_moves_controller_history_and_invalidates_collision_before_next_step() {
    let fixture = Fixture::new();
    let (assets, mut scene, owner, origin) = fixture.setup();
    scene
        .set_initial_world_origin(myth::scene::WorldOrigin {
            base_cells: origin,
            ..Default::default()
        })
        .unwrap();
    let mut session = TerrainWalkSession::new(&assets, owner, origin, 0.0);
    let eye = Vec3::new(27.0, 10.0, 27.0);
    let mut controls = WalkControls::new(eye, eye + Vec3::X);
    let spawned = spawn(&mut session, &scene, &mut controls, &[], eye);
    let old_snapshot = session.collision().snapshot(&scene).unwrap();
    let before_forward = controls.view_forward();
    let mut independent_placement =
        myth::prelude::Affine3A::from_translation(Vec3::new(30.0, -2.0, 17.0));
    let shift = myth::app::rebase_terrain_world(
        &mut scene,
        &mut [&mut controls],
        &mut [&mut session],
        &mut [&mut independent_placement],
        [0, 32],
        2.0,
    )
    .unwrap();
    assert_eq!(shift.delta_m, Vec3::new(32.0, 2.0, 32.0));
    assert!(!old_snapshot.is_current());
    assert_eq!(controls.view_forward(), before_forward);
    assert!((controls.eye_position() - (spawned - shift.delta_m)).length() < 0.00001);
    assert_eq!(
        Vec3::from(independent_placement.translation),
        Vec3::new(-2.0, -4.0, -15.0)
    );
    assert!((controls.reset_to_spawn().unwrap() - (spawned - shift.delta_m)).length() < 0.00001);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match session
            .advance(
                &scene,
                &mut controls,
                &[],
                WalkCommand::default(),
                1.0 / 60.0,
            )
            .unwrap()
        {
            StreamedWalkAdvance::Ready(_) => break,
            StreamedWalkAdvance::Pending => std::thread::sleep(Duration::from_millis(1)),
        }
        assert!(Instant::now() < deadline);
    }
    assert!((controls.eye_position() - (spawned - shift.delta_m)).length() < 0.08);
    assert_eq!(controls.mode(), WalkMode::Grounded);
}

#[test]
fn rebase_rejects_an_external_collision_frame_before_moving_any_participant() {
    let fixture = Fixture::new();
    for wrong_metric in [false, true] {
        let (assets, mut scene, owner, origin) = fixture.setup();
        if wrong_metric {
            scene
                .set_initial_world_origin(myth::scene::WorldOrigin {
                    base_cells: origin,
                    cell_size_m: [2.0, 1.0],
                    ..Default::default()
                })
                .unwrap();
        }
        let mut session = TerrainWalkSession::new(&assets, owner, origin, 0.0);
        let eye = Vec3::new(27.0, 10.0, 27.0);
        let mut controls = WalkControls::new(eye, eye + Vec3::X);
        let mut frame = myth::prelude::Affine3A::from_translation(Vec3::new(4.0, 2.0, 9.0));
        let before_frame = frame;
        let before_origin = scene.world_origin();
        assert!(
            myth::app::rebase_terrain_world(
                &mut scene,
                &mut [&mut controls],
                &mut [&mut session],
                &mut [&mut frame],
                [0, 32],
                2.0,
            )
            .is_err()
        );
        assert_eq!(scene.world_origin(), before_origin);
        assert_eq!(controls.eye_position(), eye);
        assert_eq!(frame, before_frame);
        assert_eq!(session.collision().stats().resident_pages, 0);
    }
}
