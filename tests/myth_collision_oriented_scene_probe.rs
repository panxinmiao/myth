#![cfg(all(not(target_arch = "wasm32"), feature = "3dgs"))]

//! Opt-in real-data probe. No fixture is fabricated and no GPU is created.
//! MYTH_ORIENTED_MCS_PACKAGE selects an authenticated Package; the optional
//! MYTH_ORIENTED_REPORT path receives a receipt with the measured build mode.

use glam::{Affine3A, Quat, Vec2, Vec3};
use myth_app::{WalkCommand, WalkControls, WalkControlsConfig, WalkMode};
use myth_assets::AssetServer;
use myth_gaussian::collision::MythCollisionVoxelBounds;
use myth_resources::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionQuery, CharacterCollisionQueryError,
    TransformedCollision, VerticalCapsule,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::time::Instant;

struct Timed<Q> {
    query: Q,
    overlaps: RefCell<Vec<f64>>,
    casts: RefCell<Vec<f64>>,
}
impl<Q: CharacterCollisionQuery> CharacterCollisionQuery for Timed<Q> {
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        let start = Instant::now();
        let result = self.query.vertical_capsule_overlap(center, capsule);
        self.overlaps
            .borrow_mut()
            .push(start.elapsed().as_secs_f64() * 1000.);
        result
    }
    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        movement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        let start = Instant::now();
        let result = self.query.vertical_capsule_cast(center, capsule, movement);
        self.casts
            .borrow_mut()
            .push(start.elapsed().as_secs_f64() * 1000.);
        result
    }
}
fn distribution(values: &[f64]) -> serde_json::Value {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.is_empty() {
        return json!({"count":0});
    }
    json!({"count":sorted.len(), "meanMs":sorted.iter().sum::<f64>()/sorted.len() as f64,
        "p50Ms":sorted[sorted.len()/2], "p95Ms":sorted[(sorted.len()-1)*95/100], "maxMs":sorted.last().unwrap()})
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires an explicit real MCS Package and bounded CPU-only scene measurement"]
async fn actual_scene_oriented_capsule_spawn_walk_and_query_timings() {
    let path = std::env::var("MYTH_ORIENTED_MCS_PACKAGE").expect("set real Package path");
    let package_bytes = std::fs::read(&path).unwrap();
    let package_json: serde_json::Value = serde_json::from_slice(&package_bytes).unwrap();
    let assets = AssetServer::new();
    let loaded = assets
        .load_gaussian_package_async(path.clone())
        .await
        .unwrap();
    let binding = loaded.myth_collision().unwrap();
    let manager = binding.manager();
    let lattice = manager.index().metadata().lattice();
    let grid = lattice.grid_voxel_count();
    let demand = manager
        .demand(MythCollisionVoxelBounds::new([0; 3], grid.map(i64::from)).unwrap())
        .unwrap();
    let load_start = Instant::now();
    let snapshot = manager.resolve(&demand).await.unwrap();
    let full_closure_ms = load_start.elapsed().as_secs_f64() * 1000.;
    let rotation = Quat::from_array([
        0.5365376472473145,
        0.714540958404541,
        0.359009712934494,
        0.2695747911930084,
    ])
    .normalize();
    let translation = Vec3::new(0.0106006004, -0.0694987103, 0.1172621250);
    let source_anchor = Vec3::new(-0.8712865, 0.49423045, -0.2868662);
    let mut attempts = 0;
    let mut successes = Vec::new();
    let mut measurements = Vec::new();
    let started = Instant::now();
    for scale in [1., 2., 5., 10.] {
        let matrix =
            Affine3A::from_scale_rotation_translation(Vec3::splat(scale), rotation, translation);
        let timed = Timed {
            query: TransformedCollision::new(&snapshot, matrix).unwrap(),
            overlaps: RefCell::new(Vec::new()),
            casts: RefCell::new(Vec::new()),
        };
        let anchor = matrix.transform_point3(source_anchor);
        let mut found = None;
        'candidates: for radius in [0., 0.5, 1., 2., 4., 8.] {
            for angle in 0..if radius == 0. { 1 } else { 12 } {
                for lift in [0., 1., 2., 3., 4.] {
                    assert!(
                        started.elapsed().as_secs() < 120,
                        "bounded scene probe exceeded 120 seconds"
                    );
                    attempts += 1;
                    let angle = angle as f32 * std::f32::consts::TAU / 12.;
                    let eye = anchor + Vec3::new(angle.cos() * radius, lift, angle.sin() * radius);
                    let config = WalkControlsConfig::default();
                    let mut controls = WalkControls::new(eye, eye + Vec3::NEG_Z);
                    if controls
                        .spawn_from_clean_eye_candidates(&timed, &[eye], 5., 1)
                        .is_err()
                    {
                        continue;
                    }
                    let spawn = controls.eye_position();
                    let normal = controls.ground_normal();
                    let mut stable = controls.clone();
                    let stationary = (0..60).all(|_| {
                        stable
                            .advance(&timed, WalkCommand::default(), config.fixed_dt)
                            .is_ok()
                            && stable.mode() == WalkMode::Grounded
                            && stable.eye_position().distance(spawn) < 0.01
                    });
                    if !stationary {
                        continue;
                    }
                    for movement in [Vec2::Y, Vec2::NEG_Y, Vec2::X, Vec2::NEG_X] {
                        let mut walking = controls.clone();
                        let walk_start = Instant::now();
                        let valid = (0..30).all(|_| {
                            walking
                                .advance(
                                    &timed,
                                    WalkCommand {
                                        movement,
                                        speed_multiplier: 1.,
                                        ..WalkCommand::default()
                                    },
                                    config.fixed_dt,
                                )
                                .is_ok()
                                && walking.mode() == WalkMode::Grounded
                        });
                        let duration = walk_start.elapsed().as_secs_f64() * 1000.;
                        let distance = walking.eye_position().distance(spawn);
                        if valid && distance > 0.25 {
                            found = Some(
                                json!({"scale":scale,"translation":translation.to_array(),"rotation":rotation.to_array(),
                                "requestedEye":eye.to_array(),"spawnEye":spawn.to_array(),"worldFloorNormal":normal.to_array(),
                                "cameraForward":[0,0,-1],"movement":movement.to_array(),"stationaryTicks":60,
                                "walkTicks":30,"walkMilliseconds":duration,"distance":distance,"endEye":walking.eye_position().to_array()}),
                            );
                            break 'candidates;
                        }
                    }
                }
            }
        }
        measurements.push(json!({"scale":scale,"overlap":distribution(&timed.overlaps.borrow()),"cast":distribution(&timed.casts.borrow())}));
        if let Some(found) = found {
            successes.push(found);
            break;
        }
    }
    let receipt = json!({"contract":"myth.engine.oriented-scene-probe.v1","passed":!successes.is_empty(),
        "buildMode":if cfg!(debug_assertions){"debug-unoptimized"}else{"release"},"platform":std::env::consts::OS,
        "package":path,"packageSha256":format!("{:x}",Sha256::digest(&package_bytes)),"resources":package_json["resources"],
        "fullClosureMs":full_closure_ms,"residentPages":manager.stats().resident_pages,"decodedPageBytes":manager.stats().resident_page_bytes,
        "attemptedSpawnCandidates":attempts,"totalProbeMs":started.elapsed().as_secs_f64()*1000.,"successes":successes,"queries":measurements,
        "boundaries":["real authenticated MCS; full resident CPU closure for measurement","no GPU, browser, Hosted, Portable or streamed network timing claimed","default world-vertical character dimensions; resource source-local data remains unchanged"]});
    if let Ok(report) = std::env::var("MYTH_ORIENTED_REPORT") {
        std::fs::write(report, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
    }
    println!("{}", serde_json::to_string(&receipt).unwrap());
    assert_eq!(
        receipt["passed"], true,
        "no proven stable walking candidate in bounded search"
    );
    drop(snapshot);
    drop(demand);
    loaded.release();
}
