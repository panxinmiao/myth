#![cfg(all(not(target_arch = "wasm32"), feature = "3dgs", feature = "http"))]

use std::fmt::Write as _;
use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use glam::{Affine3A, Vec3};
use myth_app::{
    MythCollisionWalkAdvance, MythCollisionWalkPolicy, MythCollisionWalkSession, WalkCommand,
    WalkControls, WalkControlsConfig, WalkMode,
};
use myth_assets::{AssetServer, MythCollisionRangeConfig};
use myth_gaussian::collision::packed::{
    MYTH_COLLISION_PACKED_HEADER_BYTES, parse_myth_collision_packed_header,
};
use myth_gaussian::collision::{
    MythCollisionDigest, MythCollisionLimits, MythCollisionVoxelBounds,
};
use myth_gaussian::package::{
    GaussianPackage, GaussianPackageCompanion, GaussianPackageContent, GaussianPackageDigest,
    GaussianPackageResource, GaussianPackageTransform,
};
use myth_resources::{CharacterCollisionQuery as _, CharacterCollisionQueryError, VerticalCapsule};
use sha2::{Digest as _, Sha256};

const MGS_INDEX_SHA256: &str = "ce63e81585629824f6101e6bf912e912cc81babe36068ad0503f1ef92adc8421";
const MCS_INDEX_SHA256: &str = "31634a87a4b86d2cec6eea27f502994f883d3b45d5ca2e184f558899c54ab3c9";

const MGS_BYTES: &[u8] = include_bytes!("fixtures/mgs-1.0-fc/scene.mgs");
const MCS_BYTES: &[u8] = include_bytes!("fixtures/myth-collision-stream-v0.1/surface.mcs");

#[derive(Clone, Debug, PartialEq, Eq)]
struct ServedRequest {
    path: String,
    range: Option<(u64, u64)>,
    body_bytes: u64,
}

#[derive(Default)]
struct DemandGate {
    blocked: bool,
    released: bool,
}

struct RangeServerState {
    requests: Mutex<Vec<ServedRequest>>,
    mcs_range_requests: AtomicUsize,
    demand_gate: Mutex<DemandGate>,
    demand_gate_changed: Condvar,
    stopping: AtomicBool,
}

struct RangeServer {
    address: SocketAddr,
    state: Arc<RangeServerState>,
    worker: Option<JoinHandle<()>>,
}

impl RangeServer {
    fn start(routes: BTreeMap<String, Arc<[u8]>>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind local HTTP fixture server");
        listener
            .set_nonblocking(true)
            .expect("make local HTTP fixture server nonblocking");
        let address = listener.local_addr().expect("read local HTTP address");
        let state = Arc::new(RangeServerState {
            requests: Mutex::new(Vec::new()),
            mcs_range_requests: AtomicUsize::new(0),
            demand_gate: Mutex::new(DemandGate::default()),
            demand_gate_changed: Condvar::new(),
            stopping: AtomicBool::new(false),
        });
        let worker_state = Arc::clone(&state);
        let worker = thread::spawn(move || {
            while !worker_state.stopping.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        serve_connection(&mut stream, &routes, &worker_state);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                    }
                    Err(error) => panic!("local HTTP fixture accept failed: {error}"),
                }
            }
        });
        Self {
            address,
            state,
            worker: Some(worker),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.address)
    }

    fn requests_for(&self, path: &str) -> Vec<ServedRequest> {
        self.state
            .requests
            .lock()
            .expect("HTTP request log lock")
            .iter()
            .filter(|request| request.path == path)
            .cloned()
            .collect()
    }

    fn wait_until_demand_blocked(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut gate = self
            .state
            .demand_gate
            .lock()
            .expect("HTTP demand gate lock");
        while !gate.blocked {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .expect("MCS demand did not reach the HTTP server before timeout");
            let (next, result) = self
                .state
                .demand_gate_changed
                .wait_timeout(gate, remaining)
                .expect("wait for HTTP demand gate");
            gate = next;
            assert!(!result.timed_out(), "MCS demand HTTP request timed out");
        }
    }

    fn release_demand(&self) {
        let mut gate = self
            .state
            .demand_gate
            .lock()
            .expect("HTTP demand gate lock");
        gate.released = true;
        self.state.demand_gate_changed.notify_all();
    }
}

impl Drop for RangeServer {
    fn drop(&mut self) {
        self.release_demand();
        self.state.stopping.store(true, Ordering::Release);
        let _ = TcpStream::connect(self.address);
        if let Some(worker) = self.worker.take() {
            worker.join().expect("join local HTTP fixture server");
        }
    }
}

fn serve_connection(
    stream: &mut TcpStream,
    routes: &BTreeMap<String, Arc<[u8]>>,
    state: &RangeServerState,
) {
    stream
        .set_nonblocking(false)
        .expect("make accepted HTTP fixture socket blocking");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set local HTTP read timeout");
    let mut request = Vec::with_capacity(1024);
    let mut buffer = [0_u8; 1024];
    while !request.windows(4).any(|window| window == b"\r\n\r\n") {
        let count = stream.read(&mut buffer).expect("read local HTTP request");
        if count == 0 {
            return;
        }
        request.extend_from_slice(&buffer[..count]);
        assert!(
            request.len() <= 16 * 1024,
            "local HTTP request is too large"
        );
    }
    let request = std::str::from_utf8(&request).expect("local HTTP request is UTF-8");
    let mut lines = request.split("\r\n");
    let request_line = lines.next().expect("local HTTP request line");
    let mut request_parts = request_line.split_ascii_whitespace();
    assert_eq!(request_parts.next(), Some("GET"));
    let path = request_parts.next().expect("local HTTP request path");
    let range = lines.find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("range")
            .then(|| parse_range(value.trim()))
    });
    let Some(bytes) = routes.get(path) else {
        write_response(stream, "404 Not Found", &[], None);
        return;
    };
    let complete_length = bytes.len() as u64;
    let (body, content_range) = match range {
        Some((start, end)) => {
            assert!(start <= end, "HTTP fixture Range is reversed");
            assert!(end < complete_length, "HTTP fixture Range exceeds object");
            let start_index = usize::try_from(start).expect("HTTP Range start fits usize");
            let end_index = usize::try_from(end + 1).expect("HTTP Range end fits usize");
            (
                &bytes[start_index..end_index],
                Some((start, end, complete_length)),
            )
        }
        None => (bytes.as_ref(), None),
    };
    state
        .requests
        .lock()
        .expect("HTTP request log lock")
        .push(ServedRequest {
            path: path.to_string(),
            range,
            body_bytes: body.len() as u64,
        });

    if path == "/surface.mcs" && range.is_some() {
        let ordinal = state.mcs_range_requests.fetch_add(1, Ordering::AcqRel);
        if ordinal == 3 {
            let mut gate = state.demand_gate.lock().expect("HTTP demand gate lock");
            gate.blocked = true;
            state.demand_gate_changed.notify_all();
            while !gate.released && !state.stopping.load(Ordering::Acquire) {
                gate = state
                    .demand_gate_changed
                    .wait(gate)
                    .expect("hold first post-bootstrap MCS request");
            }
        }
    }

    let status = if content_range.is_some() {
        "206 Partial Content"
    } else {
        "200 OK"
    };
    write_response(stream, status, body, content_range);
}

fn parse_range(value: &str) -> (u64, u64) {
    let value = value
        .strip_prefix("bytes=")
        .expect("HTTP fixture requires a bytes Range");
    let (start, end) = value
        .split_once('-')
        .expect("HTTP fixture requires a closed Range");
    (
        start.parse().expect("HTTP Range start is decimal"),
        end.parse().expect("HTTP Range end is decimal"),
    )
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    body: &[u8],
    content_range: Option<(u64, u64, u64)>,
) {
    let mut headers = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n",
        body.len()
    );
    if let Some((start, end, complete)) = content_range {
        write!(headers, "Content-Range: bytes {start}-{end}/{complete}\r\n")
            .expect("writing to String cannot fail");
    }
    headers.push_str("\r\n");
    stream
        .write_all(headers.as_bytes())
        .expect("write local HTTP response headers");
    stream
        .write_all(body)
        .expect("write local HTTP response body");
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn decode_digest(value: &str) -> MythCollisionDigest {
    assert_eq!(value.len(), 64);
    let mut bytes = [0_u8; 32];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .expect("fixture digest is hexadecimal");
    }
    MythCollisionDigest::new(bytes)
}

fn package_bytes() -> Vec<u8> {
    let content = GaussianPackageContent::myth_gaussian_stream_packed(
        "visual.entry",
        GaussianPackageDigest::sha256(MGS_INDEX_SHA256).expect("valid MGS index digest"),
    )
    .expect("valid Packed MGS content");
    let resources = vec![
        GaussianPackageResource::new(
            "collision.main",
            "surface.mcs",
            MCS_BYTES.len() as u64,
            sha256_hex(MCS_BYTES),
        )
        .expect("valid MCS resource"),
        GaussianPackageResource::new(
            "visual.entry",
            "scene.mgs",
            MGS_BYTES.len() as u64,
            sha256_hex(MGS_BYTES),
        )
        .expect("valid MGS resource"),
    ];
    let mut package = GaussianPackage::new(content, resources).expect("valid Package 0.17");
    package
        .set_companions(vec![
            GaussianPackageCompanion::myth_collision_stream_v01_packed(
                "collision.main",
                GaussianPackageDigest::sha256(MCS_INDEX_SHA256).expect("valid MCS index digest"),
                GaussianPackageTransform::default(),
            )
            .expect("valid Packed MCS companion"),
        ])
        .expect("bind MCS companion");
    package
        .to_json_pretty()
        .expect("serialize Package 0.17")
        .into_bytes()
}

fn walk_config() -> WalkControlsConfig {
    WalkControlsConfig {
        capsule: VerticalCapsule {
            radius: 0.05,
            half_height: 0.10,
        },
        skin: 0.005,
        eye_height: 0.25,
        walk_speed: 0.2,
        jump_speed: 0.5,
        terminal_fall_speed: 2.0,
        step_height: 0.05,
        ground_snap: 0.05,
        max_substeps: 1,
        recovery_iterations: 2,
        ..WalkControlsConfig::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_package_two_page_coverage_and_walk_are_bounded_and_fail_closed() {
    let package = package_bytes();
    let routes = BTreeMap::from([
        ("/scene.myth-gaussian.json".to_string(), Arc::from(package)),
        ("/scene.mgs".to_string(), Arc::from(MGS_BYTES)),
        ("/surface.mcs".to_string(), Arc::from(MCS_BYTES)),
    ]);
    let server = RangeServer::start(routes);
    let range_config = MythCollisionRangeConfig::default();
    let assets = AssetServer::new();
    assets
        .set_myth_collision_range_config(range_config)
        .expect("valid MCS range policy");
    let loaded = assets
        .load_gaussian_package_async(server.url("/scene.myth-gaussian.json"))
        .await
        .expect("load Package 0.17 over local HTTP");
    let binding = loaded
        .myth_collision()
        .expect("Package publishes its MCS companion");
    let manager = binding.manager().clone();

    let header = parse_myth_collision_packed_header(
        &MCS_BYTES[..MYTH_COLLISION_PACKED_HEADER_BYTES],
        &MythCollisionLimits::default(),
    )
    .expect("parse trusted fixture Header");
    let bootstrap_ranges = [
        (0, MYTH_COLLISION_PACKED_HEADER_BYTES as u64 - 1),
        (
            header.metadata_range().offset(),
            header.metadata_range().end() - 1,
        ),
        (header.root_range().offset(), header.root_range().end() - 1),
    ];
    let bootstrap_requests = server.requests_for("/surface.mcs");
    assert_eq!(bootstrap_requests.len(), bootstrap_ranges.len());
    for (request, expected) in bootstrap_requests.iter().zip(bootstrap_ranges) {
        assert_eq!(request.range, Some(expected));
        assert!(request.body_bytes < MCS_BYTES.len() as u64);
    }
    assert!(
        bootstrap_requests
            .iter()
            .map(|request| request.body_bytes)
            .sum::<u64>()
            < MCS_BYTES.len() as u64,
        "authenticated bootstrap must not fetch the full MCS object"
    );

    let lattice = manager.index().metadata().lattice();
    assert_eq!(lattice.grid_voxel_count(), [116, 20, 16]);
    assert_eq!(manager.index().mixed_page_count(), 2);
    let seam_x = lattice.origin()[0] + 64.0 * lattice.voxel_size();
    let config = walk_config();
    let initial_eye = Vec3::new(seam_x, 0.45, 0.0);
    let mut controls =
        WalkControls::try_with_config(initial_eye, initial_eye + Vec3::NEG_Z, config)
            .expect("valid compact fixture Walk profile");
    let mut walk = MythCollisionWalkSession::from_package(
        assets.clone(),
        binding,
        Affine3A::IDENTITY,
        MythCollisionWalkPolicy {
            coverage_padding_tiles: 0,
            max_spawn_candidates: 8,
        },
    )
    .expect("bind Package MCS to Walk");

    let frozen_center = controls.capsule_center();
    let frozen_velocity = controls.velocity();
    let frozen_eye = controls.eye_position();
    assert_eq!(
        walk.advance(&mut controls, WalkCommand::default(), config.fixed_dt)
            .expect("queue cross-Page Walk demand"),
        MythCollisionWalkAdvance::Held
    );
    server.wait_until_demand_blocked(Duration::from_secs(5));
    assert_eq!(
        walk.advance(&mut controls, WalkCommand::default(), config.fixed_dt)
            .expect("observe blocked cross-Page Walk demand"),
        MythCollisionWalkAdvance::Held
    );
    assert_eq!(controls.capsule_center(), frozen_center);
    assert_eq!(controls.velocity(), frozen_velocity);
    assert_eq!(controls.eye_position(), frozen_eye);
    server.release_demand();

    let ready_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match walk
            .advance(&mut controls, WalkCommand::default(), config.fixed_dt)
            .expect("resolve cross-Page Walk frame")
        {
            MythCollisionWalkAdvance::Ready(_) => break,
            MythCollisionWalkAdvance::Held => {
                assert!(
                    Instant::now() < ready_deadline,
                    "cross-Page Walk coverage did not become ready"
                );
                thread::sleep(Duration::from_millis(2));
            }
        }
    }

    let walk_stats = walk.stats();
    assert_eq!(walk_stats.resident_directory_shards, 1);
    assert_eq!(walk_stats.resident_pages, 2);
    assert_eq!(walk_stats.range_requests, 2);
    assert_eq!(walk_stats.coalesced_resources, 1);
    let mcs_requests = server.requests_for("/surface.mcs");
    assert_eq!(
        mcs_requests.len() as u64,
        3 + walk_stats.range_requests,
        "server and manager must agree on post-bootstrap requests"
    );
    assert!(mcs_requests.iter().all(|request| request.range.is_some()));
    assert!(mcs_requests.iter().all(|request| {
        request.body_bytes <= range_config.max_coalesced_read_bytes
            && request.body_bytes < MCS_BYTES.len() as u64
    }));
    assert_eq!(
        mcs_requests[3..]
            .iter()
            .map(|request| request.body_bytes)
            .sum::<u64>(),
        walk_stats.transport_bytes
    );

    let grid = lattice.grid_voxel_count();
    let full_bounds = MythCollisionVoxelBounds::new(
        [0, 0, 0],
        [i64::from(grid[0]), i64::from(grid[1]), i64::from(grid[2])],
    )
    .expect("full fixture voxel bounds");
    let demand = manager.demand(full_bounds).expect("full cross-Page demand");
    let requests_before_cached_resolve = manager.stats().range_requests;
    let snapshot = manager
        .resolve(&demand)
        .await
        .expect("resolve both mixed Pages from the Walk-populated cache");
    assert_eq!(
        manager.stats().range_requests,
        requests_before_cached_resolve
    );
    assert_eq!(manager.stats().page_cache_hits, 2);

    let lattice_origin = Vec3::from_array(lattice.origin());
    let voxel_size = lattice.voxel_size();
    let lattice_max =
        lattice_origin + voxel_size * Vec3::new(grid[0] as f32, grid[1] as f32, grid[2] as f32);
    let mut occupied_voxels = Vec::new();
    let mut solid_counts = [0_u32; 2];
    for x in 0..grid[0] {
        for y in 0..grid[1] {
            for z in 0..grid[2] {
                let voxel_min =
                    lattice_origin + voxel_size * Vec3::new(x as f32, y as f32, z as f32);
                let voxel_max = voxel_min + Vec3::splat(voxel_size);
                let voxel_center = 0.5 * (voxel_min + voxel_max);
                if snapshot
                    .is_solid_at(voxel_center)
                    .expect("both mixed Pages remain queryable")
                {
                    solid_counts[usize::from(x >= 64)] += 1;
                    occupied_voxels.push((x, voxel_min, voxel_max));
                }
            }
        }
    }
    assert!(solid_counts[0] > 0 && solid_counts[0] < 64 * grid[1] * grid[2]);
    assert!(solid_counts[1] > 0 && solid_counts[1] < (grid[0] - 64) * grid[1] * grid[2]);

    let query_capsule = VerticalCapsule {
        radius: voxel_size * 0.2,
        half_height: voxel_size * 0.2,
    };

    // Choose an authored landing surface from point occupancy rather than from
    // a capsule query. The fixture's two Pages contain distant pieces of the
    // source scene, so boundary coverage and surface contact are proven as two
    // independent facts below.
    let reconstruct_contact = |center: Vec3| {
        let radius_squared = query_capsule.radius * query_capsule.radius;
        let mut expected_contact_center_y = None::<f32>;
        for &(_, voxel_min, voxel_max) in &occupied_voxels {
            let dx = if center.x < voxel_min.x {
                voxel_min.x - center.x
            } else if center.x > voxel_max.x {
                center.x - voxel_max.x
            } else {
                0.0
            };
            let dz = if center.z < voxel_min.z {
                voxel_min.z - center.z
            } else if center.z > voxel_max.z {
                center.z - voxel_max.z
            } else {
                0.0
            };
            let horizontal_distance_squared = dx.mul_add(dx, dz * dz);
            if horizontal_distance_squared > radius_squared {
                continue;
            }
            let sphere_height = (radius_squared - horizontal_distance_squared).sqrt();
            let contact_center_y = voxel_max.y + query_capsule.half_height + sphere_height;
            expected_contact_center_y = Some(
                expected_contact_center_y
                    .map_or(contact_center_y, |current| current.max(contact_center_y)),
            );
        }
        expected_contact_center_y
    };
    let (landing_center, expected_contact_center_y, ray_y, ray_z) = occupied_voxels
        .iter()
        .filter(|(x, _, _)| *x >= 64)
        .find_map(|&(_, voxel_min, voxel_max)| {
            let horizontal_center = 0.5 * (voxel_min + voxel_max);
            let maximum_center_y = lattice_max.y - query_capsule.half_height - query_capsule.radius;
            let minimum_center_y =
                lattice_origin.y + query_capsule.half_height + query_capsule.radius;
            let probe_center =
                Vec3::new(horizontal_center.x, maximum_center_y, horizontal_center.z);
            let contact = reconstruct_contact(probe_center)?;
            let center_y = (contact + 0.15).min(maximum_center_y);
            let ray_y = horizontal_center.y;
            let ray_z = horizontal_center.z;
            let left_touches_origin = occupied_voxels.iter().any(|&(x, min, max)| {
                x < 64
                    && max.x >= seam_x
                    && (min.y..=max.y).contains(&ray_y)
                    && (min.z..=max.z).contains(&ray_z)
            });
            (!left_touches_origin
                && center_y > contact
                && center_y >= minimum_center_y
                && center_y - contact < 0.70)
                .then_some((
                    Vec3::new(horizontal_center.x, center_y, horizontal_center.z),
                    contact,
                    ray_y,
                    ray_z,
                ))
        })
        .expect("fixture has an authored right-Page landing surface");

    // The closed seam query must require both independently authenticated
    // Pages. Either one-sided coverage is incomplete even though the missing
    // side may happen not to contain the first narrow-phase hit.
    for one_page_bounds in [
        MythCollisionVoxelBounds::new([0, 0, 0], [64, i64::from(grid[1]), i64::from(grid[2])])
            .expect("left Page voxel bounds"),
        MythCollisionVoxelBounds::new(
            [64, 0, 0],
            [i64::from(grid[0]), i64::from(grid[1]), i64::from(grid[2])],
        )
        .expect("right Page voxel bounds"),
    ] {
        let one_page_demand = manager.demand(one_page_bounds).expect("one-Page demand");
        let one_page_snapshot = manager
            .resolve(&one_page_demand)
            .await
            .expect("resolve one Page from cache");
        assert_eq!(
            one_page_snapshot.vertical_capsule_cast(
                frozen_center,
                query_capsule,
                Vec3::NEG_Y * 0.70,
            ),
            Err(CharacterCollisionQueryError::Unavailable),
            "a closed query at the Page seam must not accept one-sided coverage"
        );
    }

    // A ray starts exactly on the Page seam and enters the right Page. Its
    // first hit is reconstructed from point occupancy and voxel AABBs, so the
    // cross-Page query is not validated by another ray/cast implementation.
    let expected_ray_entry_x = occupied_voxels
        .iter()
        .filter_map(|&(_, voxel_min, voxel_max)| {
            (voxel_min.x >= seam_x
                && (voxel_min.y..=voxel_max.y).contains(&ray_y)
                && (voxel_min.z..=voxel_max.z).contains(&ray_z))
            .then_some(voxel_min.x)
        })
        .min_by(f32::total_cmp)
        .expect("right Page contains a ray-visible occupied voxel");
    let seam_ray_origin = Vec3::new(seam_x, ray_y, ray_z);
    let seam_ray = snapshot
        .raycast(seam_ray_origin, Vec3::X, lattice_max.x - seam_x)
        .expect("cross-Page ray has complete authenticated coverage")
        .expect("cross-Page ray hits the authored right-Page surface");
    assert!(
        (seam_ray.position.x - expected_ray_entry_x).abs() <= 16.0 * f32::EPSILON,
        "cross-Page ray must hit the independently reconstructed first voxel face"
    );

    let landing_cast = snapshot
        .vertical_capsule_cast(landing_center, query_capsule, Vec3::NEG_Y * 0.70)
        .expect("landing capsule cast has complete authenticated coverage")
        .expect("landing capsule cast hits the authored surface");
    assert!(landing_cast.fraction > 0.0 && landing_cast.fraction < 1.0);
    assert!(landing_cast.normal.y >= config.min_ground_normal_y);
    assert!(
        (landing_cast.center.y - expected_contact_center_y).abs() <= 16.0 * f32::EPSILON,
        "capsule cast contact must match the independently reconstructed voxel surface"
    );

    let landing_config = WalkControlsConfig {
        capsule: VerticalCapsule {
            radius: query_capsule.radius - config.skin,
            half_height: query_capsule.half_height,
        },
        ..config
    };
    let landing_eye = landing_center
        + Vec3::Y
            * (landing_config.eye_height
                - landing_config.capsule.radius
                - landing_config.capsule.half_height);
    let mut landing_controls =
        WalkControls::try_with_config(landing_eye, landing_eye + Vec3::NEG_Z, landing_config)
            .expect("valid authored seam landing controls");
    assert_eq!(landing_controls.capsule_center(), landing_center);

    let landing_deadline = Instant::now() + Duration::from_secs(5);
    while landing_controls.mode() != WalkMode::Grounded {
        match walk
            .advance(
                &mut landing_controls,
                WalkCommand::default(),
                landing_config.fixed_dt,
            )
            .expect("advance authenticated authored-surface Walk")
        {
            MythCollisionWalkAdvance::Ready(_) => {}
            MythCollisionWalkAdvance::Held => thread::sleep(Duration::from_millis(2)),
        }
        assert!(
            Instant::now() < landing_deadline,
            "Walk did not settle on the authored Page surface"
        );
    }
    assert!(
        landing_controls.capsule_center().y + voxel_size * 0.25 >= expected_contact_center_y,
        "Walk crossed below the independently reconstructed authored contact"
    );

    drop(snapshot);
    drop(demand);
    drop(walk);
    loaded.release();
    assert_eq!(
        decode_digest(MCS_INDEX_SHA256),
        manager.index().trusted_index_digest()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tilted_http_walk_holds_until_oriented_query_coverage_is_authenticated() {
    let server = RangeServer::start(BTreeMap::from([
        (
            "/scene.myth-gaussian.json".to_string(),
            Arc::from(package_bytes()),
        ),
        ("/scene.mgs".to_string(), Arc::from(MGS_BYTES)),
        ("/surface.mcs".to_string(), Arc::from(MCS_BYTES)),
    ]));
    let assets = AssetServer::new();
    let loaded = assets
        .load_gaussian_package_async(server.url("/scene.myth-gaussian.json"))
        .await
        .unwrap();
    let binding = loaded.myth_collision().unwrap();
    let lattice = binding.manager().index().metadata().lattice();
    let seam_x = lattice.origin()[0] + 64.0 * lattice.voxel_size();
    let rotation = glam::Quat::from_euler(glam::EulerRot::XYZ, 0.21, -0.32, 0.17);
    let matrix =
        Affine3A::from_scale_rotation_translation(Vec3::ONE, rotation, Vec3::new(3., -4., 7.));
    let eye = matrix.transform_point3(Vec3::new(seam_x, 0.45, 0.));
    let config = walk_config();
    let mut controls = WalkControls::try_with_config(eye, eye + Vec3::NEG_Z, config).unwrap();
    let mut walk = MythCollisionWalkSession::from_package(
        assets.clone(),
        binding,
        matrix,
        MythCollisionWalkPolicy {
            coverage_padding_tiles: 0,
            max_spawn_candidates: 8,
        },
    )
    .unwrap();
    let frozen = (
        controls.eye_position(),
        controls.velocity(),
        controls.capsule_center(),
    );
    assert_eq!(
        walk.advance(&mut controls, WalkCommand::default(), config.fixed_dt)
            .unwrap(),
        MythCollisionWalkAdvance::Held
    );
    server.wait_until_demand_blocked(Duration::from_secs(5));
    assert_eq!(
        walk.advance(&mut controls, WalkCommand::default(), config.fixed_dt)
            .unwrap(),
        MythCollisionWalkAdvance::Held
    );
    assert_eq!(
        (
            controls.eye_position(),
            controls.velocity(),
            controls.capsule_center()
        ),
        frozen
    );
    server.release_demand();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match walk
            .advance(&mut controls, WalkCommand::default(), config.fixed_dt)
            .unwrap()
        {
            MythCollisionWalkAdvance::Ready(_) => break,
            MythCollisionWalkAdvance::Held => {
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(2));
            }
        }
    }
    assert_eq!(walk.stats().resident_pages, 2);
    assert!(
        controls.velocity().y < 0.0,
        "gravity remains world -Y after resource rotation"
    );
    assert!((controls.eye_position().x - frozen.0.x).abs() < 1e-6);
    assert!((controls.eye_position().z - frozen.0.z).abs() < 1e-6);
    walk.release_coverage();
    drop(walk);
    loaded.release();
}
