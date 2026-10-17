//! P9 fixed-budget scale probe. Build fixtures separately, then pass --root.
//! The initial visit is cold renderer/runtime state, never an OS disk-cache claim.
use myth::app::{StreamedWalkAdvance, TerrainWalkSession, WalkCommand, WalkControls};
use myth::assets::terrain::{TerrainIoStats, TerrainSource};
use myth::prelude::*;
use myth::render::core::{FrameReadbackPixelFormat, FrameReadbackRequestId};
use myth::render::{RenderPath, TerrainRenderConfig};
use myth::renderer::terrain::{TerrainActiveCutPage, TerrainActiveCutStats};
use myth::scene::TerrainInstance;
use serde_json::{Value, json};
use std::{
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

const WIDTH: u32 = 960;
const HEIGHT: u32 = 600;
// Only the latest resolved GPU timing is exposed after each three-frame drain.
// Leave enough measured CPU frames to obtain at least 60 steady GPU samples.
const STABLE_FRAMES: u32 = 240;
const STABLE_DISCARD_FRAMES: u32 = 20;
const PHASES: [&str; 9] = [
    "cold-runtime",
    "warm-resident",
    "cross-tile-walk",
    "route-distant",
    "request-churn",
    "churn-recovered",
    "disabled-drained",
    "warm-cache-reload",
    "owner-removed",
];
struct Options {
    root: PathBuf,
    output: PathBuf,
    headless: bool,
    basic: bool,
    warmup_ms: u64,
    sleep_ms: u64,
    route_offset_m: u32,
}
fn options() -> Options {
    let args: Vec<_> = std::env::args().collect();
    let value = |key: &str| {
        args.iter()
            .position(|s| s == key)
            .map(|i| PathBuf::from(args.get(i + 1).expect("option value")))
    };
    Options {
        root: value("--root").expect("--root <cooked.myth-terrain> is required"),
        output: value("--output").unwrap_or_else(|| "output/terrain-scale".into()),
        headless: args.iter().any(|s| s == "--headless"),
        basic: args.iter().any(|s| s == "--basic"),
        warmup_ms: args
            .iter()
            .position(|s| s == "--warmup-ms")
            .map(|i| {
                args.get(i + 1)
                    .expect("warmup milliseconds")
                    .parse()
                    .expect("integer milliseconds")
            })
            .unwrap_or(12_000),
        sleep_ms: args
            .iter()
            .position(|s| s == "--sleep-ms")
            .map(|i| {
                args.get(i + 1)
                    .expect("sleep milliseconds")
                    .parse()
                    .expect("integer milliseconds")
            })
            .unwrap_or(0),
        route_offset_m: args
            .iter()
            .position(|s| s == "--route-offset-m")
            .map(|i| {
                args.get(i + 1)
                    .expect("route offset in meters")
                    .parse()
                    .expect("unsigned integer route offset in meters")
            })
            .unwrap_or(0),
    }
}
fn compact_io(mut io: TerrainIoStats) -> Value {
    io.recent_reads.clear();
    serde_json::to_value(io).unwrap()
}
fn compact_stats(stats: &myth::render::TerrainRenderStats) -> Value {
    let mut result = serde_json::to_value(stats).unwrap();
    result.as_object_mut().unwrap().remove("active_cuts");
    for field in ["runtime", "retiring_runtime"] {
        for runtime in result[field].as_array_mut().unwrap() {
            runtime["io"]
                .as_object_mut()
                .unwrap()
                .remove("recent_reads");
        }
    }
    result
}

fn verify_published_cover(cut: &TerrainActiveCutStats) {
    let bounds = cut.root_bounds;
    let mut rectangles = Vec::with_capacity(cut.pages.len());
    let mut area = 0_i128;
    for page in &cut.pages {
        let span = 1_i128 << page.lod;
        let x0 = (i128::from(page.x) * span).max(i128::from(bounds.min_x));
        let z0 = (i128::from(page.z) * span).max(i128::from(bounds.min_z));
        let x1 = ((i128::from(page.x) + 1) * span).min(i128::from(bounds.max_x_exclusive));
        let z1 = ((i128::from(page.z) + 1) * span).min(i128::from(bounds.max_z_exclusive));
        assert!(x0 < x1 && z0 < z1, "published page lies outside root");
        for &(other_lod, a0, b0, a1, b1) in &rectangles {
            let overlap_x = x0 < a1 && a0 < x1;
            let overlap_z = z0 < b1 && b0 < z1;
            assert!(!(overlap_x && overlap_z), "published cut overlaps");
            if ((x0 == a1 || x1 == a0) && overlap_z) || ((z0 == b1 || z1 == b0) && overlap_x) {
                assert!(
                    page.lod.abs_diff(other_lod) <= 1,
                    "published cut violates 2:1"
                );
            }
        }
        area += (x1 - x0) * (z1 - z0);
        rectangles.push((page.lod, x0, z0, x1, z1));
    }
    assert_eq!(
        area,
        i128::from(bounds.max_x_exclusive - bounds.min_x)
            * i128::from(bounds.max_z_exclusive - bounds.min_z),
        "published cut leaves a coverage gap"
    );
}

fn visual_page(cut: &TerrainActiveCutStats, position: [f64; 2]) -> TerrainActiveCutPage {
    // This probe asserts N=256 and one-meter cells at startup.
    let mut matches = cut.pages.iter().copied().filter(|page| {
        let span = 256. * (1_u64 << page.lod) as f64;
        position[0] >= page.x as f64 * span
            && position[0] < (page.x as f64 + 1.) * span
            && position[1] >= page.z as f64 * span
            && position[1] < (page.z as f64 + 1.) * span
    });
    let page = matches
        .next()
        .expect("local point lacks published visual coverage");
    assert!(
        matches.next().is_none(),
        "local point has overlapping visual pages"
    );
    page
}

fn verify_fixture_hole_grid(page: TerrainActiveCutPage) {
    // The authored hole is [784, 800)^2. At one-meter base spacing it is
    // exactly representable through LOD4, so distant coverage need not use LOD0.
    assert!(page.lod <= 4, "fixture hole exceeds its exact coverage LOD");
    let step = 1_u64 << page.lod;
    assert!(784_u64.is_multiple_of(step) && 800_u64.is_multiple_of(step));
    assert!(
        16_u64.is_multiple_of(step),
        "fixture hole cuts a coverage cell"
    );
}
struct Probe {
    options: Options,
    owner: NodeHandle,
    camera: NodeHandle,
    source: Arc<TerrainSource>,
    config: TerrainRenderConfig,
    phase: usize,
    phase_frame: u32,
    settled: u32,
    phase_started: Instant,
    stable_started: Option<Instant>,
    frame_started: Instant,
    previous_start: Instant,
    frame_interval_ms: f64,
    capture: Option<FrameReadbackRequestId>,
    frame_records: u64,
    frames_writer: BufWriter<std::fs::File>,
    observations: Vec<Value>,
    last_io: TerrainIoStats,
    last_gpu_frame: u64,
    walk: TerrainWalkSession,
    controls: WalkControls,
    spawned: bool,
    walk_ready_steps: u32,
    walk_pending: u64,
    walk_post_clear_pending: u64,
    walk_post_clear_pending_this_frame: bool,
    walk_recovered: bool,
    walk_cleared: bool,
    root_load_ms: f64,
    adapter: String,
    capture_resolution: [u32; 2],
    last_cut_generation: Option<u64>,
    published_cut_checks: u64,
    done: bool,
}
impl Probe {
    fn new(engine: &mut Engine) -> Self {
        let options = options();
        std::fs::create_dir_all(&options.output).unwrap();
        engine.renderer.set_render_path(if options.basic {
            RenderPath::BasicForward
        } else {
            RenderPath::HighFidelity
        });
        #[cfg(feature = "rdg_bench_support")]
        assert!(engine.renderer.set_rdg_gpu_timing_sample_interval(1));
        let started = Instant::now();
        let terrain = engine
            .assets
            .load_terrain(&options.root)
            .expect("load scale root");
        let root_load_ms = started.elapsed().as_secs_f64() * 1000.;
        let source = engine.assets.terrain_source(terrain).unwrap();
        assert_eq!(
            source.root.grid.tile_cells, 256,
            "scale profile requires N=256"
        );
        assert_eq!(
            source.root.grid.cell_size_m,
            [1., 1.],
            "scale profile requires one-meter cells"
        );
        assert!(
            options
                .route_offset_m
                .is_multiple_of(source.root.grid.tile_cells),
            "route offset must be tile-aligned (256 meters) to retain the cross-tile walk"
        );
        let material = engine
            .assets
            .materials
            .add(PhysicalMaterial::new(Vec4::new(0.32, 0.42, 0.14, 1.)).with_roughness(0.95));
        let mut instance = TerrainInstance::new(terrain);
        instance.instance_id =
            uuid::Uuid::parse_str("00000000-0000-4000-8000-000000000901").unwrap();
        instance.material_bindings.insert("ground".into(), material);
        let scene = engine.scene_manager.create_active();
        let owner = scene.add_terrain_instance("P9 fixed-budget terrain", instance);
        let camera = scene.add_camera(Camera::new_perspective(
            50.,
            WIDTH as f32 / HEIGHT as f32,
            0.1,
        ));
        scene.active_camera = Some(camera);
        // No changing caster bounds or distant shadows between world sizes.
        let light = scene.add_light(Light::new_directional(Vec3::ONE, 4.));
        scene
            .edit_node(light)
            .set_position(400., 800., 600.)
            .look_at(Vec3::new(768., 0., 768.));
        let mut config = TerrainRenderConfig::default();
        config.max_instances = 1;
        config.runtime.max_pages = 128;
        config.runtime.max_material_pages = 128;
        config.runtime.max_cpu_bytes = 1536 * 1024 * 1024;
        config.runtime.max_geometry_bytes = 384 * 1024 * 1024;
        config.runtime.max_index_bytes = 16 * 1024 * 1024;
        config.runtime.max_inflight_bytes = 8 * 1024 * 1024;
        config.runtime.max_request_bytes = 256 * 1024 * 1024;
        config.max_gpu_geometry_bytes = 1024 * 1024 * 1024;
        config.max_gpu_texture_bytes = 64 * 1024 * 1024;
        config.max_material_cpu_bytes = 64 * 1024 * 1024;
        config.max_upload_bytes_per_frame = 16 * 1024 * 1024;
        config.camera_focus.load_radius_m = 224.;
        config.camera_focus.unload_radius_m = 256.;
        config.camera_focus.max_error_pixels = 1000.;
        // This fixed production profile uses atomic complete-cut replacement.
        // N=256 smooth coarsening needs a larger simultaneous CPU working set;
        // it is exercised separately by the P4 transition tests.
        config.runtime.morph_duration_s = 0.;
        // Keep both route endpoints, the collision walk, and the entire
        // hysteresis radius inside the declared root, including eye Z+70.
        let offset = f64::from(options.route_offset_m);
        let extent = f64::from(config.camera_focus.unload_radius_m);
        let bounds = source.root.base_tile_bounds;
        for (axis, minimum, maximum, camera_offset) in [
            (0, bounds.min_x, bounds.max_x_exclusive, 0.),
            (1, bounds.min_z, bounds.max_z_exclusive, 70.),
        ] {
            let tile_width =
                f64::from(source.root.grid.tile_cells) * source.root.grid.cell_size_m[axis];
            assert!(
                offset + 768. + camera_offset - extent >= minimum as f64 * tile_width
                    && offset + 1280. + camera_offset + extent < maximum as f64 * tile_width
                    && offset + 760. >= minimum as f64 * tile_width,
                "offset route and its residency radius must fit inside the terrain root"
            );
        }
        engine.renderer.set_terrain_config(config.clone()).unwrap();
        let route_offset = Vec3::new(
            options.route_offset_m as f32,
            0.,
            options.route_offset_m as f32,
        );
        let controls = WalkControls::new(
            Vec3::new(764., 30., 760.) + route_offset,
            Vec3::new(780., 30., 760.) + route_offset,
        );
        let walk = TerrainWalkSession::new(&engine.assets, owner, [0, 0], 0.);
        let now = Instant::now();
        let adapter = format!("{:?}", engine.renderer.wgpu_ctx().unwrap().adapter_info());
        let frames_writer =
            BufWriter::new(std::fs::File::create(options.output.join("frames.jsonl")).unwrap());
        Self {
            options,
            owner,
            camera,
            source,
            config,
            phase: 0,
            phase_frame: 0,
            settled: 0,
            phase_started: now,
            stable_started: None,
            frame_started: now,
            previous_start: now,
            frame_interval_ms: 0.,
            capture: None,
            frame_records: 0,
            frames_writer,
            observations: Vec::new(),
            last_io: TerrainIoStats::default(),
            last_gpu_frame: 0,
            walk,
            controls,
            spawned: false,
            walk_ready_steps: 0,
            walk_pending: 0,
            walk_post_clear_pending: 0,
            walk_post_clear_pending_this_frame: false,
            walk_recovered: false,
            walk_cleared: false,
            root_load_ms,
            adapter,
            capture_resolution: [WIDTH, HEIGHT],
            last_cut_generation: None,
            published_cut_checks: 0,
            done: false,
        }
    }
    fn focus(&self) -> Vec3 {
        let coordinate = match self.phase {
            2 | 5 => 768.,
            3 => 1280.,
            4 => {
                if self.phase_frame >= 90 || self.phase_frame.is_multiple_of(2) {
                    768.
                } else {
                    1280.
                }
            }
            _ => 768.,
        };
        let coordinate = coordinate + self.options.route_offset_m as f32;
        Vec3::new(coordinate, 200., coordinate)
    }
    fn update(&mut self, engine: &mut Engine) {
        if self.done {
            return;
        }
        let now = Instant::now();
        self.frame_interval_ms = now.duration_since(self.previous_start).as_secs_f64() * 1000.;
        self.previous_start = now;
        self.frame_started = now;
        self.walk_post_clear_pending_this_frame = false;
        assert!(
            self.phase_started.elapsed() < Duration::from_secs(600),
            "phase {} timeout: {:?}",
            PHASES[self.phase],
            engine.renderer.terrain_stats()
        );
        self.config.enabled = self.phase != 6;
        engine
            .renderer
            .set_terrain_config(self.config.clone())
            .unwrap();
        let focus = self.focus();
        let eye = focus + Vec3::new(0., 0., 70.);
        let target = Vec3::new(focus.x, 0., focus.z);
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene
            .edit_node(self.camera)
            .set_position_vec(eye)
            .look_at(target);
        // Keep well clear of look_at's near-parallel-up rejection threshold.
        let forward = scene.node(self.camera).unwrap().transform.rotation * -Vec3::Z;
        assert!(forward.dot((target - eye).normalize()) > 0.9999);
        if self.phase == 2 {
            let before = self.controls.eye_position();
            if !self.spawned {
                self.spawned = self
                    .walk
                    .spawn(
                        scene,
                        &mut self.controls,
                        &[],
                        &[Vec3::new(
                            764. + self.options.route_offset_m as f32,
                            30.,
                            760. + self.options.route_offset_m as f32,
                        )],
                        40.,
                        1,
                    )
                    .unwrap()
                    .is_some();
                if !self.spawned {
                    self.walk_pending += 1;
                    assert_eq!(
                        self.controls.eye_position(),
                        before,
                        "pending spawn moved controller"
                    );
                }
            } else if self.walk_ready_steps < 480 {
                // Remove the actual collision working set mid-walk to exercise
                // missing coverage: the controller must hold until data returns.
                if self.walk_ready_steps >= 120 && !self.walk_cleared {
                    self.walk.collision_mut().clear();
                    self.walk_cleared = true;
                }
                for _ in 0..4 {
                    if self.walk_ready_steps == 480 {
                        break;
                    }
                    let before = self.controls.eye_position();
                    match self
                        .walk
                        .advance(
                            scene,
                            &mut self.controls,
                            &[],
                            WalkCommand {
                                movement: Vec2::Y,
                                ..Default::default()
                            },
                            1. / 60.,
                        )
                        .unwrap()
                    {
                        StreamedWalkAdvance::Ready(_) => {
                            self.walk_ready_steps += 1;
                            if self.walk_post_clear_pending > 0 {
                                self.walk_recovered = true;
                            }
                        }
                        StreamedWalkAdvance::Pending => {
                            self.walk_pending += 1;
                            if self.walk_cleared {
                                self.walk_post_clear_pending += 1;
                                self.walk_post_clear_pending_this_frame = true;
                            }
                            assert_eq!(
                                self.controls.eye_position(),
                                before,
                                "pending collision changed controller"
                            );
                            break;
                        }
                    }
                }
            }
        }
        let stats = engine.renderer.terrain_stats();
        assert!(
            stats.last_error.is_none(),
            "scale streaming failed: {stats:?}"
        );
        if stats.is_settled && (self.phase != 2 || self.walk_ready_steps >= 480) {
            let stable_started = self.stable_started.get_or_insert_with(Instant::now);
            if stable_started.elapsed() >= Duration::from_millis(self.options.warmup_ms) {
                self.settled += 1;
            }
        } else {
            self.settled = 0;
            self.stable_started = None;
        }
    }
    fn render(&mut self, engine: &mut Engine) {
        if self.done {
            return;
        }
        let phase_complete = if self.phase == 4 {
            self.phase_frame >= 90
        } else {
            self.settled >= STABLE_FRAMES
        };
        if self.capture.is_none() && phase_complete {
            self.capture = Some(engine.request_frame_readback().unwrap());
        }
        let render_started = Instant::now();
        assert!(engine.render_active_scene());
        let render_submit_ms = render_started.elapsed().as_secs_f64() * 1000.;
        engine.poll_device();
        let update_render_ms = self.frame_started.elapsed().as_secs_f64() * 1000.;
        // A headless target has no swapchain backpressure. Bound the probe to
        // three submitted frames so a fast CPU cannot manufacture thousands
        // of queued frames and misattribute their latency to terrain streaming.
        // Use the same measurement schedule for the native comparison.
        let wait_started = Instant::now();
        if (self.frame_records + 1).is_multiple_of(3) {
            engine
                .renderer
                .device()
                .unwrap()
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let gpu_queue_wait_ms = wait_started.elapsed().as_secs_f64() * 1000.;
        let stats = engine.renderer.terrain_stats();
        assert!(
            stats.last_error.is_none(),
            "scale preparation error: {stats:?}"
        );
        assert_eq!(engine.scene_manager.active_scene().unwrap().meshes.len(), 0);
        assert!(
            stats.active_gpu_bytes + stats.staged_gpu_bytes + stats.retired_gpu_bytes
                <= self.config.max_gpu_geometry_bytes,
            "geometry exceeded fixed budget"
        );
        assert!(
            stats.active_texture_bytes + stats.staged_texture_bytes + stats.retired_texture_bytes
                <= self.config.max_gpu_texture_bytes,
            "textures exceeded fixed budget"
        );
        for runtime in stats.runtime.iter().chain(&stats.retiring_runtime) {
            assert!(runtime.cpu_high_water_bytes <= self.config.runtime.max_cpu_bytes as u64);
            assert!(runtime.inflight_high_water_bytes <= self.config.runtime.max_inflight_bytes);
            assert!(runtime.index_high_water_bytes <= self.config.runtime.max_index_bytes);
        }
        assert!(
            stats.active_cuts.len() <= 1,
            "probe requires one published instance"
        );
        let mut cut_snapshot = None;
        let mut visual_points = Value::Null;
        if let Some(cut) = stats.active_cuts.first() {
            assert_eq!(cut.root_bounds, self.source.root.base_tile_bounds);
            if self.last_cut_generation != Some(cut.generation) {
                verify_published_cover(cut);
                self.published_cut_checks += 1;
                self.last_cut_generation = Some(cut.generation);
                cut_snapshot = Some(cut);
            }
            let focus = self.focus();
            let walk = self.controls.eye_position();
            verify_fixture_hole_grid(visual_page(cut, [792.5, 792.5]));
            let point = |position| json!({"position_m":position,"page":visual_page(cut,position)});
            visual_points = json!({
                "generation":cut.generation,
                "target":point([f64::from(focus.x),f64::from(focus.z)]),
                "camera":point([f64::from(focus.x),f64::from(focus.z)+70.]),
                "walk":point([f64::from(walk.x),f64::from(walk.z)]),
                "fixture_hole":point([792.5,792.5])});
            if self.settled >= STABLE_DISCARD_FRAMES && self.phase != 4 {
                for key in ["target", "camera"] {
                    assert_eq!(
                        visual_points[key]["page"]["lod"], 0,
                        "local visual detail missing: {key}"
                    );
                }
                if self.phase == 2 {
                    assert_eq!(
                        visual_points["walk"]["page"]["lod"], 0,
                        "walking point lacks LOD0"
                    );
                }
            }
        } else {
            self.last_cut_generation = None;
        }
        let io = self.source.stats();
        let read_delta = io.bytes_read.saturating_sub(self.last_io.bytes_read);
        let request_delta = io.requests.saturating_sub(self.last_io.requests);
        let decode_delta = io
            .payload_decode_ns
            .saturating_sub(self.last_io.payload_decode_ns);
        // Export the bounded production read-event ring incrementally. An
        // overrun is explicit so analysis cannot invent unique-byte coverage.
        let trace_missing_reads = request_delta.saturating_sub(io.recent_reads.len() as u64);
        let new_reads =
            &io.recent_reads[io.recent_reads.len().saturating_sub(request_delta as usize)..];
        let read_events = serde_json::to_value(new_reads).unwrap();
        self.last_io = io.clone();
        let mut frame = json!({"phase": PHASES[self.phase], "phase_frame": self.phase_frame,
            "stable": self.settled >= STABLE_DISCARD_FRAMES, "frame_interval_ms": self.frame_interval_ms,
            "update_render_ms": update_render_ms, "render_submit_ms": render_submit_ms,
            "gpu_queue_wait_ms": gpu_queue_wait_ms,
            "published_cut_snapshot":cut_snapshot,"visual_points":visual_points,
            "read_bytes_delta": read_delta, "read_requests_delta": request_delta,
            "read_events": read_events, "trace_missing_reads": trace_missing_reads,
            "payload_decode_ms_delta": decode_delta as f64 / 1_000_000.,
            "upload_bytes": stats.upload_bytes_this_frame, "terrain": compact_stats(&stats),
            "collision": {"resident_bytes": self.walk.collision().stats().resident_bytes,
                "resident_pages": self.walk.collision().stats().resident_pages},
            "walk": {"spawned":self.spawned,"ready_steps":self.walk_ready_steps,"cleared":self.walk_cleared,
                "eye":self.controls.eye_position().to_array(),
                "pending_total":self.walk_pending,"post_clear_pending":self.walk_post_clear_pending,
                "post_clear_pending_this_frame":self.walk_post_clear_pending_this_frame,
                "recovered_after_clear":self.walk_recovered},
            "io": compact_io(io), "capture_requested": self.capture.is_some() });
        if let Some(diagnostics) = engine.renderer.latest_rdg_diagnostics() {
            frame["renderer_frame"] = json!(diagnostics.renderer_frame());
            #[cfg(feature = "rdg_bench_support")]
            {
                use myth::renderer::graph::RdgFramePhase;
                frame["rdg_cpu_ms"] = json!(
                    RdgFramePhase::ALL
                        .iter()
                        .map(|&p| (
                            format!("{p:?}"),
                            diagnostics.phase_elapsed_ns(p) as f64 / 1_000_000.
                        ))
                        .collect::<std::collections::BTreeMap<_, _>>()
                );
            }
        }
        #[cfg(feature = "rdg_bench_support")]
        if let Some(timing) = engine.renderer.latest_rdg_gpu_timings() {
            if timing.renderer_frame() != self.last_gpu_frame {
                self.last_gpu_frame = timing.renderer_frame();
                frame["gpu_sample"] = json!({"renderer_frame": timing.renderer_frame(), "lag": timing.sample_lag(),
                    "total_ms": timing.gpu_total_ms(), "upload_prefix_ms": timing.upload_prefix_ms(),
                    "dropped_samples": timing.dropped_samples(), "map_errors": timing.map_errors(),
                    "passes": timing.passes().iter().map(|p| json!({"name": p.name(), "ms": p.duration_ms()})).collect::<Vec<_>>() });
            }
        }
        serde_json::to_writer(&mut self.frames_writer, &frame).unwrap();
        self.frames_writer.write_all(b"\n").unwrap();
        if self.phase_frame.is_multiple_of(60) {
            self.frames_writer.flush().unwrap();
        }
        self.frame_records += 1;
        self.phase_frame += 1;
        if let Some(request) = self.capture {
            if let Some(mut image) = engine.try_take_frame_readback(request).unwrap() {
                if image.pixel_format == FrameReadbackPixelFormat::Bgra8 {
                    for pixel in image.pixels.chunks_exact_mut(4) {
                        pixel.swap(0, 2);
                    }
                }
                let path = self
                    .options
                    .output
                    .join(format!("{:02}-{}.png", self.phase, PHASES[self.phase]));
                self.capture_resolution = [image.width, image.height];
                image::save_buffer(
                    &path,
                    &image.pixels,
                    image.width,
                    image.height,
                    image::ColorType::Rgba8,
                )
                .unwrap();
                if self.phase == 6 || self.phase == 8 {
                    assert_eq!(
                        stats.active_gpu_bytes + stats.staged_gpu_bytes + stats.retired_gpu_bytes,
                        0,
                        "terrain GPU allocations did not drain"
                    );
                    assert_eq!(
                        stats.active_texture_bytes
                            + stats.staged_texture_bytes
                            + stats.retired_texture_bytes,
                        0
                    );
                }
                if self.phase == 2 {
                    assert!(self.walk_post_clear_pending > 0 && self.walk_recovered);
                    assert!(
                        self.controls.eye_position().x > 772. + self.options.route_offset_m as f32,
                        "walk did not cross a tile boundary"
                    );
                }
                if matches!(self.phase, 0 | 1 | 2 | 3 | 5 | 7) {
                    assert!(stats.active_cuts.len() == 1);
                    for key in ["target", "camera"] {
                        assert_eq!(
                            visual_points[key]["page"]["lod"], 0,
                            "settled local detail missing: {key}"
                        );
                    }
                }
                if self.phase == 1 {
                    assert_eq!(
                        self.source.stats().requests,
                        self.observations[0]["io"]["requests"].as_u64().unwrap(),
                        "unchanged warm-resident scene unexpectedly re-read terrain"
                    );
                }
                if self.phase == 3 || self.phase == 7 {
                    assert!(
                        self.source.stats().payload_bytes_read
                            > self.observations[self.phase - 1]["io"]["payload_bytes_read"]
                                .as_u64()
                                .unwrap(),
                        "route/reload did not actually read new terrain payloads"
                    );
                }
                self.observations.push(json!({"phase": PHASES[self.phase], "image": path,
                    "resolution": self.capture_resolution,
                    "duration_ms": self.phase_started.elapsed().as_secs_f64() * 1000., "frames": self.phase_frame,
                    "terrain": compact_stats(&stats), "io": compact_io(self.source.stats()),
                    "published_cuts":stats.active_cuts,"visual_points":visual_points,
                    "collision": self.walk.collision().stats(), "controller_eye": self.controls.eye_position().to_array()}));
                println!(
                    "{}: {} pages, GPU {} MiB, {} frames",
                    PHASES[self.phase],
                    stats.active_pages,
                    stats.active_gpu_bytes / (1024 * 1024),
                    self.phase_frame
                );
                self.phase += 1;
                self.phase_frame = 0;
                self.settled = 0;
                self.capture = None;
                self.phase_started = Instant::now();
                self.stable_started = None;
                if self.phase == 6 {
                    self.walk.collision_mut().clear();
                }
                if self.phase == 8 {
                    engine
                        .scene_manager
                        .active_scene_mut()
                        .unwrap()
                        .remove_node(self.owner);
                }
                if self.phase == PHASES.len() {
                    self.finish();
                }
            }
        }
    }
    fn finish(&mut self) {
        assert!(self.walk_post_clear_pending > 0 && self.walk_recovered);
        self.frames_writer.flush().unwrap();
        let root = &self.source.root;
        assert!(self.published_cut_checks > 0);
        let output = json!({"milestone":"P9", "evidence_schema_version":3, "root": self.options.root, "dataset_id": root.dataset_id,
            "revision_id": root.revision_id, "tile_bounds": root.base_tile_bounds, "grid": root.grid,
            "headless": self.options.headless, "basic": self.options.basic, "adapter": self.adapter,
            "requested_resolution": [WIDTH, HEIGHT], "resolution": self.capture_resolution, "root_load_ms": self.root_load_ms,
            "warmup_ms": self.options.warmup_ms,
            "settled_frames": STABLE_FRAMES,
            "discard_frames": STABLE_DISCARD_FRAMES,
            "sleep_ms": self.options.sleep_ms,
            "optimized": !cfg!(debug_assertions),
            "gpu_queue_policy": "device completion wait after each three rendered frames; wait excluded from CPU work and reported separately",
            "camera_profile": {"height_m":200., "eye_z_offset_m":70., "vertical_fov_degrees":50.,
                "target_height_m":0., "direction_validated":true,"route_offset_m":self.options.route_offset_m},
            "root_file_bytes": std::fs::metadata(&self.options.root).unwrap().len(),
            "root_metadata_json_bytes": serde_json::to_vec(root.as_ref()).unwrap().len(),
            "declared_container_bytes": root.regions.iter().map(|r| r.container.byte_length).sum::<u64>()
                + root.overview.as_ref().map_or(0, |r| r.byte_length),
            "declared_index_bytes": root.regions.iter().map(|r| r.container.index_byte_length).sum::<u64>()
                + root.overview.as_ref().map_or(0, |r| r.index_byte_length),
            "budgets": {"pages": self.config.runtime.max_pages, "cpu_bytes": self.config.runtime.max_cpu_bytes,
                "cpu_geometry_bytes": self.config.runtime.max_geometry_bytes, "index_bytes": self.config.runtime.max_index_bytes,
                "inflight_bytes": self.config.runtime.max_inflight_bytes, "request_bytes": self.config.runtime.max_request_bytes,
                "gpu_geometry_bytes": self.config.max_gpu_geometry_bytes, "gpu_texture_bytes": self.config.max_gpu_texture_bytes,
                "gpu_upload_bytes_per_frame": self.config.max_upload_bytes_per_frame,
                "load_radius_m": self.config.camera_focus.load_radius_m, "unload_radius_m": self.config.camera_focus.unload_radius_m,
                "max_error_pixels": self.config.camera_focus.max_error_pixels,
                "morph_duration_s": self.config.runtime.morph_duration_s},
            "observations": self.observations,
            "frame_records": self.frame_records,
            "frames_jsonl": self.options.output.join("frames.jsonl"),
            "checks": {"fixed_budget":true,"no_author_meshes":true,"gpu_drain":true,
                "collision_pending_frames":self.walk_pending,"post_clear_pending":self.walk_post_clear_pending,
                "published_cut_checks":self.published_cut_checks,
                "collision_recovered":self.walk_recovered,"walk_steps":self.walk_ready_steps},
            "measurement_scope": "Initial visit has cold renderer/runtime caches; OS filesystem cache is uncontrolled. Warm-resident keeps decoded pages; warm-cache-reload evicts runtime and GPU resources but retains root/index and OS cache. Per-frame update_render excludes JSON logging, pacing and explicit GPU queue waits; frame_interval includes these and native presentation. GPU samples correlate by renderer_frame, not arrival frame. Metadata bytes count root plus visited indices; total-read/payload-read reports metadata amplification, not decompression ratio. Directional shadows disabled and a fixed elevated downward camera constrain visible region across world sizes. Whole-world overview coverage remains resident when enabled. This fixed profile uses atomic LOD cut replacement, not smooth geomorphing."});
        std::fs::write(
            self.options.output.join("validation.json"),
            serde_json::to_vec_pretty(&output).unwrap(),
        )
        .unwrap();
        self.done = true;
    }
}
impl AppHandler for Probe {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        Self::new(engine)
    }
    fn update(&mut self, engine: &mut Engine, window: &dyn Window, _: &FrameState) {
        self.update(engine);
        window.set_title(&format!(
            "Myth Terrain P9 | {}",
            PHASES[self.phase.min(PHASES.len() - 1)]
        ));
    }
    fn render(&mut self, engine: &mut Engine, _: &dyn Window) {
        self.render(engine);
    }
    fn should_exit(&self) -> bool {
        self.done
    }
}
fn main() -> myth::Result<()> {
    env_logger::init();
    if options().headless {
        let mut engine = Engine::default();
        pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
        let mut probe = Probe::new(&mut engine);
        while !probe.done {
            probe.update(&mut engine);
            engine.update(1. / 60.);
            probe.render(&mut engine);
            if probe.options.sleep_ms == 0 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_millis(probe.options.sleep_ms));
            }
        }
        Ok(())
    } else {
        App::new()
            .with_inner_size(WIDTH, HEIGHT)
            .with_title("Myth Terrain Scale P9")
            .run::<Probe>()
    }
}
