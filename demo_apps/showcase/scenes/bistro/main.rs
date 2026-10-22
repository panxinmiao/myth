//! Desktop Amazon Lumberyard Bistro exterior, with a shared native capture path.

mod atmosphere;
mod lighting;
mod rig;
mod ui;

use atmosphere::Atmosphere;
use lighting::LightingScheme;
use myth::prelude::*;
use myth::render::ClusteredShadingMode;
use myth::resources::{Key, MouseButton};
use myth_dev_utils::FpsCounter;
use rig::{BistroManifest, BistroRig, ViewSettings};
use serde_json::json;
use showcase::runtime::ASSET_PATH;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use ui::BistroUi;

static OPTIONS: OnceLock<Options> = OnceLock::new();
static CAPTURE_RESULT: Mutex<Option<Result<(), String>>> = Mutex::new(None);

#[derive(Clone)]
struct Options {
    assets: PathBuf,
    manifest: BistroManifest,
    view: ViewSettings,
    schemes: [LightingScheme; 2],
    lighting_dir: PathBuf,
    initial_scheme: usize,
    lighting_switch_test: bool,
    capture: Option<PathBuf>,
    capture_frames: u32,
    capture_step: u32,
    taa_shader_path: Option<PathBuf>,
    taa_shader_source: Option<String>,
    motion_test: bool,
    light_step_test: bool,
    motion_start: u32,
    motion_frames: u32,
    motion_offset: Vec3,
    exit_after_capture: bool,
    headless: bool,
    width: u32,
    height: u32,
    warmup_frames: u32,
    timeout: f32,
}

fn error(message: impl ToString) -> myth::Error {
    myth::Error::General(message.to_string())
}

fn parse_vec3(value: &str) -> myth::Result<Vec3> {
    let coordinates = value
        .split(',')
        .map(str::parse::<f32>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(error)?;
    if coordinates.len() != 3 || coordinates.iter().any(|number| !number.is_finite()) {
        return Err(error(
            "Camera vectors require three finite comma-separated values",
        ));
    }
    Ok(Vec3::new(coordinates[0], coordinates[1], coordinates[2]))
}

impl Options {
    fn parse() -> myth::Result<Option<Self>> {
        let mut assets = PathBuf::from(ASSET_PATH);
        let mut capture = None;
        let mut capture_frames = 1;
        let mut capture_step = 1;
        let mut taa_shader_path = None;
        let mut motion_test = false;
        let mut light_step_test = false;
        let mut lighting_switch_test = false;
        let mut lighting_dir = None;
        let mut initial_scheme = 0;
        let mut lighting_overrides: Vec<(String, String)> = Vec::new();
        let mut motion_start = 16;
        let mut motion_frames = 48;
        let mut motion_offset = Vec3::new(0.25, 0.0, 0.0);
        let mut aa = String::from("fxaa");
        let mut taa_feedback = rig::DEFAULT_TAA_FEEDBACK;
        let mut taa_sharpen = TaaSettings::default().sharpen_intensity;
        let mut exit_after_capture = false;
        let mut headless = false;
        let mut width = 1280;
        let mut height = 816;
        let mut warmup_frames = 48;
        let mut timeout = 300.0_f32;
        let mut fog_density = 0.012_f32;
        let mut fog_ground = 0.0_f32;
        let mut view = ViewSettings::default();
        let mut eye = None;
        let mut target = None;
        let mut fov = None;
        let mut arguments = std::env::args().skip(1);
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--help" | "-h" => {
                    println!(
                        "Bistro — Myth Engine desktop night exterior\n\
                         Usage: cargo run -p showcase --bin bistro --release -- [options]\n\
                         --capture FILE.png  Capture the actual native render frame\n\
                         --capture-frames N  Save a numbered sequence for temporal comparisons\n\
                         --capture-step 1  Capture every rendered frame (larger values skip frames)\n\
                         --motion-test  Translate the camera deterministically, then hold still\n\
                         --light-step-test  Disable fixtures on capture frames 16..47, then restore\n\
                         --lighting 1|2  Select the saved lighting scheme (default 1)\n\
                         --lighting-dir PATH  Directory containing scheme-1.json / scheme-2.json\n\
                         --lighting-switch-test  Alternate schemes every 32 captured render frames\n\
                         --motion-start 16 --motion-frames 48 --motion-offset 0.25,0,0\n\
                         --taa-shader FILE.wgsl  Replace the TAA resolve template for diagnostics\n\
                         --exit-after-capture  Close after the PNG and JSON are saved\n\
                         --headless  Additional offscreen iteration mode; requires --capture\n\
                         --width 1280 --height 816 --warmup-frames 48 --timeout 300\n\
                         --assets examples/assets --eye x,y,z --target x,y,z --fov 50\n\
                         --exposure 1 --environment-intensity 0.012 --light-scale 0.5\n\
                         --moon-intensity 0.2 --fog-density 0.012 --fog-ground 0\n\
                         --distance-decay 2 (0 compares legacy range-only lights)\n\
                         --no-ssao --no-ssr --ssgi (optional screen-space bounce)\n\
                         --bloom-strength 0.04 (0 isolates the luminous surfaces)\n\
                         --aa taa|fxaa|none --taa-feedback 0.95 --taa-sharpen 0.5\n\
                         Controls: hold RMB and WASD to fly; Space/Q rise/fall; Shift faster;\n\
                         1/2 lighting scheme; H panel; R reference view; +/- exposure;\n\
                         F12 screenshot; P print camera; Esc close."
                    );
                    return Ok(None);
                }
                "--exit-after-capture" => exit_after_capture = true,
                "--headless" => headless = true,
                "--motion-test" => motion_test = true,
                "--light-step-test" => light_step_test = true,
                "--lighting-switch-test" => lighting_switch_test = true,
                "--no-ssao" | "--no-ssr" | "--no-ssgi" | "--ssgi" => {
                    lighting_overrides.push((argument, String::new()));
                }
                _ => {
                    let value = arguments
                        .next()
                        .ok_or_else(|| error(format!("Missing value for {argument}")))?;
                    match argument.as_str() {
                        "--assets" => assets = PathBuf::from(value.clone()),
                        "--lighting-dir" => lighting_dir = Some(PathBuf::from(value.clone())),
                        "--lighting" => {
                            initial_scheme = match value.as_str() {
                                "1" => 0,
                                "2" => 1,
                                _ => return Err(error("--lighting requires 1 or 2")),
                            }
                        }
                        "--capture" => capture = Some(PathBuf::from(value.clone())),
                        "--capture-frames" => capture_frames = value.parse().map_err(error)?,
                        "--capture-step" => capture_step = value.parse().map_err(error)?,
                        "--taa-shader" => taa_shader_path = Some(PathBuf::from(value.clone())),
                        "--motion-start" => motion_start = value.parse().map_err(error)?,
                        "--motion-frames" => motion_frames = value.parse().map_err(error)?,
                        "--motion-offset" => motion_offset = parse_vec3(&value)?,
                        "--aa" => aa = value.clone(),
                        "--taa-feedback" => taa_feedback = value.parse().map_err(error)?,
                        "--taa-sharpen" => taa_sharpen = value.parse().map_err(error)?,
                        "--width" => width = value.parse().map_err(error)?,
                        "--height" => height = value.parse().map_err(error)?,
                        "--warmup-frames" => warmup_frames = value.parse().map_err(error)?,
                        "--timeout" => timeout = value.parse().map_err(error)?,
                        "--eye" => eye = Some(parse_vec3(&value)?),
                        "--target" => target = Some(parse_vec3(&value)?),
                        "--fov" => fov = Some(value.parse::<f32>().map_err(error)?),
                        "--exposure" => view.exposure = value.parse().map_err(error)?,
                        "--environment-intensity" => {
                            view.environment_intensity = value.parse().map_err(error)?;
                        }
                        "--light-scale" => view.light_scale = value.parse().map_err(error)?,
                        "--distance-decay" => view.distance_decay = value.parse().map_err(error)?,
                        "--moon-intensity" => view.moon_intensity = value.parse().map_err(error)?,
                        "--bloom-strength" => view.bloom_strength = value.parse().map_err(error)?,
                        "--fog-density" => fog_density = value.parse().map_err(error)?,
                        "--fog-ground" => fog_ground = value.parse().map_err(error)?,
                        _ => return Err(error(format!("Unknown Bistro option: {argument}"))),
                    }
                    if matches!(
                        argument.as_str(),
                        "--exposure"
                            | "--environment-intensity"
                            | "--light-scale"
                            | "--distance-decay"
                            | "--moon-intensity"
                            | "--bloom-strength"
                            | "--fog-density"
                            | "--fog-ground"
                    ) {
                        // Apply only explicitly supplied overrides to both saved schemes.
                        lighting_overrides.push((argument, value));
                    }
                }
            }
        }
        if !(64..=8192).contains(&width) || !(64..=8192).contains(&height) {
            return Err(error("Width and height must be between 64 and 8192 pixels"));
        }
        if warmup_frames > 10000 || !timeout.is_finite() || timeout <= 0.0 {
            return Err(error("Invalid warmup frame count or asset timeout"));
        }
        if !(1..=1000).contains(&capture_frames)
            || !(1..=1000).contains(&capture_step)
            || (capture_frames > 1 && capture.is_none())
            || !(0.0..=1.0).contains(&taa_feedback)
            || !(0.0..=1.0).contains(&taa_sharpen)
        {
            return Err(error("Invalid capture count or TAA settings"));
        }
        if motion_test && (capture.is_none() || motion_frames == 0 || motion_frames > 10000) {
            return Err(error(
                "--motion-test requires --capture and --motion-frames between 1 and 10000",
            ));
        }
        if light_step_test && capture.is_none() {
            return Err(error("--light-step-test requires --capture"));
        }
        if lighting_switch_test && (capture.is_none() || light_step_test || initial_scheme != 0) {
            return Err(error(
                "--lighting-switch-test requires --capture, --lighting 1, and no --light-step-test",
            ));
        }
        let taa_shader_source = taa_shader_path
            .as_ref()
            .map(|path| {
                std::fs::read_to_string(path)
                    .map_err(|failure| error(format!("TAA shader {}: {failure}", path.display())))
            })
            .transpose()?;
        view.aa = match aa.as_str() {
            "taa" => AntiAliasingMode::TAA(TaaSettings {
                feedback_weight: taa_feedback,
                sharpen_intensity: taa_sharpen,
            }),
            "fxaa" => AntiAliasingMode::fxaa(),
            "none" => AntiAliasingMode::None,
            _ => return Err(error("--aa requires taa, fxaa or none")),
        };
        if (exit_after_capture || headless) && capture.is_none() {
            return Err(error(
                "--exit-after-capture and --headless require --capture FILE.png",
            ));
        }
        let manifest = BistroManifest::load(&assets.join(rig::MANIFEST_FILE)).map_err(error)?;
        view.eye = eye.unwrap_or(manifest.camera_eye);
        view.target = target.unwrap_or(manifest.camera_target);
        view.vertical_fov = fov.unwrap_or(manifest.camera_fov);
        if view.eye.distance_squared(view.target) < 0.001
            || !(5.0..150.0).contains(&view.vertical_fov)
            || !view.vertical_fov.is_finite()
            || !fog_ground.is_finite()
            || [
                view.exposure,
                view.environment_intensity,
                view.light_scale,
                view.distance_decay,
                view.moon_intensity,
                view.bloom_strength,
                fog_density,
            ]
            .into_iter()
            .any(|number| !number.is_finite() || number < 0.0)
        {
            return Err(error("Invalid camera or lighting settings"));
        }
        for file in [rig::MODEL_FILE, rig::ENV_FILE] {
            if !assets.join(file).is_file() {
                return Err(error(format!(
                    "Missing external Bistro asset: {}. Prepare it with scripts/prepare-bistro-assets.py or select an installed asset root with --assets; see examples/assets/bistro/README.md",
                    assets.join(file).display()
                )));
            }
        }
        let lighting_dir = lighting_dir.unwrap_or_else(|| assets.join("bistro/lighting"));
        let mut schemes = [
            LightingScheme::load(&lighting_dir.join("scheme-1.json")).map_err(error)?,
            LightingScheme::load(&lighting_dir.join("scheme-2.json")).map_err(error)?,
        ];
        for scheme in &mut schemes {
            for (key, value) in &lighting_overrides {
                match key.as_str() {
                    "--no-ssao" => scheme.ssao.enabled = false,
                    "--no-ssr" => scheme.ssr.enabled = false,
                    "--no-ssgi" => scheme.ssgi.enabled = false,
                    "--ssgi" => scheme.ssgi.enabled = true,
                    key => {
                        let number: f32 = value.parse().map_err(error)?;
                        match key {
                            "--exposure" => scheme.tone.exposure = number,
                            "--environment-intensity" => scheme.environment.intensity = number,
                            "--moon-intensity" => scheme.moon.intensity = number,
                            "--bloom-strength" => scheme.bloom.strength = number,
                            "--fog-density" => scheme.fog.density = number,
                            "--fog-ground" => scheme.fog.ground = number,
                            "--distance-decay" => {
                                for fixture in &mut scheme.fixtures {
                                    fixture.distance_decay = number;
                                }
                            }
                            "--light-scale" => {
                                for fixture in &mut scheme.fixtures {
                                    fixture.intensity *=
                                        number / scheme.source_light_scale.max(0.000001);
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            scheme.validate().map_err(error)?;
        }
        Ok(Some(Self {
            assets,
            manifest,
            view,
            schemes,
            lighting_dir,
            initial_scheme,
            lighting_switch_test,
            capture,
            capture_frames,
            capture_step,
            taa_shader_path,
            taa_shader_source,
            motion_test,
            light_step_test,
            motion_start,
            motion_frames,
            motion_offset,
            exit_after_capture,
            headless,
            width,
            height,
            warmup_frames,
            timeout,
        }))
    }
}

struct PendingCapture {
    request: FrameReadbackRequestId,
    path: PathBuf,
    started: Instant,
    requested_frame: u64,
    submitted_frame: Option<u64>,
    ready_rendered_frame: u32,
    camera_eye: Vec3,
    camera_forward: Vec3,
    automatic: bool,
    rig: serde_json::Value,
    lighting: serde_json::Value,
    fog: serde_json::Value,
}

struct BistroApp {
    options: Options,
    rig: BistroRig,
    ui: Option<BistroUi>,
    current_scheme: usize,
    requested_scheme: Option<usize>,
    switch_count: u32,
    fixture_factor: f32,
    atmosphere: Atmosphere,
    scattering: Vec<(Vec3, f32, Vec3)>,
    controls: WalkControls,
    model: PrefabHandle,
    environment: TextureHandle,
    root: Option<NodeHandle>,
    started: Instant,
    ready: bool,
    ready_frames: u32,
    frame: u64,
    pending_capture: Option<PendingCapture>,
    automatic_captures_requested: u32,
    automatic_captures_completed: u32,
    exit: bool,
    failure: Option<String>,
    fps: FpsCounter,
}

impl BistroApp {
    fn build(engine: &mut Engine, options: Options) -> Self {
        if let Some(source) = &options.taa_shader_source {
            engine
                .renderer
                .register_shader_template("entry/post_process/taa_resolve", source);
        }
        let model = engine
            .assets
            .load_gltf(options.assets.join(rig::MODEL_FILE));
        let environment = engine
            .assets
            .load_hdr_texture(options.assets.join(rig::ENV_FILE));
        let atmosphere = Atmosphere::new(engine);
        let scene = engine.scene_manager.create_active();
        let rig = BistroRig::new(
            scene,
            environment,
            options.width as f32 / options.height as f32,
            &options.manifest,
            options.view.clone(),
            &options.schemes[options.initial_scheme],
        );
        let controls = WalkControls::new_free_flight(options.view.eye, options.view.target);
        let scattering = Self::scattering_lights(&options, rig.lighting(), 1.0);
        println!(
            "Bistro: loading {} with {} local lights",
            options.assets.join(rig::MODEL_FILE).display(),
            rig.fixtures.len()
        );
        Self {
            current_scheme: options.initial_scheme,
            options,
            rig,
            ui: None,
            requested_scheme: None,
            switch_count: 0,
            fixture_factor: 1.0,
            atmosphere,
            scattering,
            controls,
            model,
            environment,
            root: None,
            started: Instant::now(),
            ready: false,
            ready_frames: 0,
            frame: 0,
            pending_capture: None,
            automatic_captures_requested: 0,
            automatic_captures_completed: 0,
            exit: false,
            failure: None,
            fps: FpsCounter::new(),
        }
    }

    fn scattering_lights(
        options: &Options,
        scheme: &LightingScheme,
        factor: f32,
    ) -> Vec<(Vec3, f32, Vec3)> {
        // Preserve the original selection for scheme 1. Scheme 2 reserves two
        // scattering slots for the road lights, so the distant street has airlight.
        let forward = (options.view.target - options.view.eye).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let half_height = (options.view.vertical_fov.to_radians() * 0.5).tan();
        let aspect = options.width as f32 / options.height as f32;
        let mut candidates = scheme
            .fixtures
            .iter()
            .enumerate()
            .filter(|(_, fixture)| {
                let offset = Vec3::from_array(fixture.position) - options.view.eye;
                let depth = offset.dot(forward);
                fixture.kind != "directional"
                    && fixture.intensity > 0.0
                    && fixture.color[0] > 0.5
                    && fixture.color[1] > 0.3
                    && depth > 0.1
                    && depth < 70.0
                    && offset.dot(right).abs() < depth * half_height * aspect + fixture.range * 0.25
                    && offset.dot(up).abs() < depth * half_height + fixture.range * 0.25
            })
            .collect::<Vec<_>>();
        candidates.sort_by(|(li, left), (ri, right)| {
            Vec3::from_array(left.position)
                .distance_squared(options.view.eye)
                .total_cmp(&Vec3::from_array(right.position).distance_squared(options.view.eye))
                .then_with(|| li.cmp(ri))
        });
        if scheme.id == 2 {
            candidates.sort_by_key(|(_, fixture)| !fixture.name.starts_with("Bistro_Road_Fill"));
        }
        candidates
            .into_iter()
            .take(scheme.fog.max_lights)
            .map(|(_, fixture)| {
                (
                    Vec3::from_array(fixture.position),
                    fixture.range,
                    Vec3::from_array(fixture.color)
                        * fixture.intensity
                        * scheme.fog.scattering_scale
                        * factor,
                )
            })
            .collect()
    }

    fn switch_lighting(&mut self, engine: &mut Engine, index: usize) {
        if index >= self.options.schemes.len() || index == self.current_scheme {
            return;
        }
        let scheme = &self.options.schemes[index];
        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            if let Err(failure) = self.rig.apply_lighting(scene, &engine.assets, scheme) {
                self.fail(failure);
                return;
            }
            // This is a deliberate full lighting discontinuity. Reject the old
            // TAA image immediately when the optional TAA mode is selected.
            if let Some(camera) = scene.camera_mut(self.rig.camera) {
                camera.mark_camera_cut();
            }
        }
        self.current_scheme = index;
        self.switch_count += 1;
        self.fixture_factor = 1.0;
        self.scattering = Self::scattering_lights(&self.options, scheme, 1.0);
        println!(
            "Bistro switched to scheme {} at ready frame {} (switch {})",
            index + 1,
            self.ready_frames,
            self.switch_count
        );
    }

    fn snapshot_lighting(&self, engine: &Engine) -> serde_json::Value {
        let scene = engine.scene_manager.active_scene().expect("Bistro scene");
        let lights = self
            .rig
            .fixtures
            .iter()
            .map(|&node| {
                let light = scene.light(node).expect("Bistro fixture");
                json!({"node": format!("{node:?}"), "name": scene.name(node),
                "intensity": light.intensity, "color": light.color.to_array()})
            })
            .collect::<Vec<_>>();
        json!({"selected": self.current_scheme + 1, "switch_count": self.switch_count,
            "ui_visible": self.ui.as_ref().is_some_and(|ui| ui.is_visible()),
            "config_path": self.options.lighting_dir.join(format!("scheme-{}.json", self.current_scheme + 1)),
            "configuration": self.rig.lighting().to_json(), "active_lights": lights,
            "scene_nodes": scene.nodes().len(), "fixture_factor": self.fixture_factor})
    }

    fn fail(&mut self, message: impl ToString) {
        if self.failure.is_some() {
            return;
        }
        let message = message.to_string();
        eprintln!("Bistro failed: {message}");
        *CAPTURE_RESULT.lock().expect("capture result lock") = Some(Err(message.clone()));
        self.failure = Some(message);
        self.exit = self.options.capture.is_some();
    }

    fn update_loading(&mut self, engine: &mut Engine) {
        if self.failure.is_some() || self.ready {
            return;
        }
        if let Some(error) = engine.assets.prefabs.get_error(self.model) {
            self.fail(format!("Exterior model: {error}"));
            return;
        }
        if let Some(error) = engine.assets.textures.get_error(self.environment) {
            self.fail(format!("Night environment: {error}"));
            return;
        }
        if let Some(texture) = engine.assets.textures.get(self.environment)
            && let Some(error) = engine.assets.images.get_error(texture.image)
        {
            self.fail(format!("Night environment pixels: {error}"));
            return;
        }
        if self.root.is_none()
            && let Some(prefab) = engine.assets.prefabs.get(self.model)
            && let Some(scene) = engine.scene_manager.active_scene_mut()
        {
            let root = scene.instantiate(&prefab);
            scene.update_subtree(root);
            // The source models luminous lantern glazing as opaque/masked
            // meshes. A point light inside that glazing must illuminate the
            // street rather than shadow itself behind its own diffuser.
            let lenses: Vec<_> = scene
                .nodes()
                .keys()
                .filter(|node| {
                    scene
                        .mesh(*node)
                        .and_then(|mesh| engine.assets.materials.get(mesh.material))
                        .is_some_and(|material| {
                            let name = material.name.as_deref().unwrap_or("");
                            name.contains("Emissive")
                                || name.contains("StringLights")
                                || name == "MASTER_Light_Bulb"
                        })
                })
                .collect();
            for node in &lenses {
                scene.edit_node(*node).set_cast_shadows(false);
            }
            println!(
                "Bistro: {} luminous diffuser meshes excluded from shadow casting",
                lenses.len()
            );
            self.root = Some(root);
            println!("Bistro exterior instantiated; waiting for dependent textures and IBL");
        }
        let environment_pixels = engine
            .assets
            .textures
            .get(self.environment)
            .and_then(|texture| engine.assets.images.get(texture.image))
            .is_some_and(|image| image.width > 1 && image.height > 1 && image.data().is_some());
        let environment_published = engine
            .scene_manager
            .active_scene()
            .and_then(|scene| {
                engine
                    .renderer
                    .published_environment_max_mip_level(scene.id())
            })
            .is_some();
        if self.root.is_some()
            && environment_pixels
            && environment_published
            && engine.assets.loading_progress().is_idle()
        {
            if let Some(scene) = engine.scene_manager.active_scene_mut() {
                let scheme = &self.options.schemes[self.current_scheme];
                let result = self
                    .rig
                    .capture_original_emissive(scene, &engine.assets)
                    .and_then(|_| self.rig.apply_lighting(scene, &engine.assets, scheme));
                if let Err(failure) = result {
                    self.fail(failure);
                    return;
                }
            }
            self.ready = true;
            println!(
                "Bistro ready in {:.2}s; warming {} native frames",
                self.started.elapsed().as_secs_f32(),
                self.options.warmup_frames
            );
        } else if self.started.elapsed().as_secs_f32() > self.options.timeout {
            self.fail(format!("Assets did not finish loading in {:.0}s (root={}, environment={}, IBL={}, pending={})",
                self.options.timeout, self.root.is_some(), environment_pixels, environment_published,
                engine.assets.loading_progress().pending));
        }
    }

    fn request_capture(&mut self, engine: &mut Engine, path: PathBuf, automatic: bool) {
        if self.pending_capture.is_some() || !self.ready {
            return;
        }
        match engine.request_frame_readback() {
            Ok(request) => {
                println!(
                    "Bistro: requesting final-LDR frame {} -> {}",
                    self.frame,
                    path.display()
                );
                self.pending_capture = Some(PendingCapture {
                    request,
                    path,
                    started: Instant::now(),
                    requested_frame: self.frame,
                    submitted_frame: None,
                    ready_rendered_frame: self.ready_frames,
                    camera_eye: self.controls.eye_position(),
                    camera_forward: self.controls.view_forward(),
                    automatic,
                    rig: self.rig.description(),
                    lighting: self.snapshot_lighting(engine),
                    fog: serde_json::to_value(&self.rig.lighting().fog).expect("fog settings"),
                });
            }
            Err(error) => self.fail(format!("Capture request: {error}")),
        }
    }

    fn save_capture(
        &self,
        path: &Path,
        mut image: FrameReadback,
        pending: &PendingCapture,
    ) -> myth::Result<()> {
        if image.pixel_format == FrameReadbackPixelFormat::Bgra8 {
            for pixel in image.pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        if image.width == 0
            || image.height == 0
            || image.pixels.len() != image.width as usize * image.height as usize * 4
        {
            return Err(error(
                "Native frame readback has invalid dimensions or pixels",
            ));
        }
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent).map_err(error)?;
        }
        image::save_buffer(
            path,
            &image.pixels,
            image.width,
            image.height,
            image::ColorType::Rgba8,
        )
        .map_err(error)?;
        let metadata = json!({
            "scene": "Amazon Lumberyard Bistro exterior night",
            "capture_source": if self.options.headless { "headless-final-ldr" } else { "native-window-final-ldr" },
            "renderer_path": "HighFidelity",
            "size": [image.width, image.height],
            "requested_frame": pending.requested_frame,
            "submitted_frame": pending.submitted_frame,
            "completed_frame": self.frame,
            "ready_rendered_frames": self.ready_frames,
            "assets_ready": self.ready,
            "asset": self.options.assets.join(rig::MODEL_FILE),
            "manifest": self.options.assets.join(rig::MANIFEST_FILE),
            "camera": {"position": pending.camera_eye.to_array(), "forward": pending.camera_forward.to_array()},
            "capture_step": self.options.capture_step,
            "captured_ready_render_frame": pending.ready_rendered_frame,
            "taa_shader": self.options.taa_shader_path,
            "motion_test": self.options.motion_test.then(|| {
                let sequence_frame = pending.ready_rendered_frame.saturating_sub(self.options.warmup_frames);
                let elapsed = sequence_frame.saturating_sub(self.options.motion_start);
                json!({
                    "sequence_render_frame": sequence_frame,
                    "start_render_frame": self.options.motion_start,
                    "duration_render_frames": self.options.motion_frames,
                    "world_offset_meters": self.options.motion_offset.to_array(),
                    "progress": (elapsed as f32 / self.options.motion_frames as f32).min(1.0),
                    "phase": if sequence_frame <= self.options.motion_start { "before-motion" }
                        else if elapsed < self.options.motion_frames { "moving" } else { "stopped" },
                })
            }),
            "rig": pending.rig,
            "lighting": pending.lighting,
            "lighting_switch_test": self.options.lighting_switch_test,
            "light_step_test": self.options.light_step_test.then(|| {
                let frame = pending.ready_rendered_frame.saturating_sub(self.options.warmup_frames);
                json!({"sequence_render_frame": frame,
                    "fixture_scale": if (16..48).contains(&frame) { 0.0 } else { 1.0 },
                    "phase": if frame < 16 { "before" } else if frame < 48 { "fixtures-off" } else { "restored" }})
            }),
            "fog": pending.fog,
            "source": self.options.manifest.source.get("source"),
        });
        std::fs::write(
            path.with_extension("json"),
            serde_json::to_vec_pretty(&metadata).map_err(error)?,
        )
        .map_err(error)?;
        println!(
            "Saved Bistro capture {} ({}x{})",
            path.display(),
            image.width,
            image.height
        );
        Ok(())
    }

    fn poll_capture(&mut self, engine: &mut Engine) {
        engine.poll_device();
        let Some(mut pending) = self.pending_capture.take() else {
            return;
        };
        match engine.frame_readback_was_submitted(pending.request) {
            Ok(true) if pending.submitted_frame.is_none() => {
                pending.submitted_frame = Some(self.frame)
            }
            Ok(_) => {}
            Err(error) => {
                self.fail(format!("Capture submission: {error}"));
                return;
            }
        }
        match engine.try_take_frame_readback(pending.request) {
            Ok(Some(image)) => match self.save_capture(&pending.path, image, &pending) {
                Ok(()) => {
                    if pending.automatic {
                        self.automatic_captures_completed += 1;
                        if self.automatic_captures_completed == self.options.capture_frames {
                            *CAPTURE_RESULT.lock().expect("capture result lock") = Some(Ok(()));
                            self.exit = self.options.exit_after_capture || self.options.headless;
                        }
                    }
                }
                Err(error) => self.fail(error),
            },
            Ok(None) if pending.started.elapsed() < Duration::from_secs(30) => {
                self.pending_capture = Some(pending)
            }
            Ok(None) => {
                engine.cancel_frame_readback(pending.request);
                self.fail("Native screenshot readback timed out after 30s");
            }
            Err(error) => self.fail(format!("Capture readback: {error}")),
        }
    }

    fn render_scene(&mut self, engine: &mut Engine) {
        // A readback can finish on a later event-loop update. Do not render
        // another view while it is pending: otherwise a numbered sequence can
        // silently capture only half of the 16-sample TAA cycle.
        if self
            .pending_capture
            .as_ref()
            .is_some_and(|pending| pending.submitted_frame.is_some())
        {
            self.poll_capture(engine);
            if self.pending_capture.is_some() || self.exit {
                return;
            }
        }
        if self.ready && self.options.lighting_switch_test {
            let sequence_frame = self.ready_frames.saturating_sub(self.options.warmup_frames);
            self.switch_lighting(engine, ((sequence_frame / 32) % 2) as usize);
        }
        if self.ready && self.options.light_step_test {
            let sequence_frame = self.ready_frames.saturating_sub(self.options.warmup_frames);
            let factor = if (16..48).contains(&sequence_frame) {
                0.0
            } else {
                1.0
            };
            if self.fixture_factor != factor {
                self.fixture_factor = factor;
                let scheme = self.rig.lighting();
                if let Some(scene) = engine.scene_manager.active_scene_mut() {
                    for (handle, authored) in self.rig.fixtures.iter().zip(&scheme.fixtures) {
                        if let Some(light) = scene.light_mut(*handle) {
                            light.intensity = authored.intensity * factor;
                        }
                    }
                }
                self.scattering = Self::scattering_lights(&self.options, scheme, factor);
            }
        }
        if self.ready && self.options.motion_test {
            let sequence_frame = self.ready_frames.saturating_sub(self.options.warmup_frames);
            let progress = (sequence_frame.saturating_sub(self.options.motion_start) as f32
                / self.options.motion_frames as f32)
                .min(1.0);
            let offset = self.options.motion_offset * progress;
            if let Some(scene) = engine.scene_manager.active_scene_mut() {
                scene
                    .edit_node(self.rig.camera)
                    .set_position_vec(self.options.view.eye + offset)
                    .look_at(self.options.view.target + offset);
                // Haze also consumes the world transform before compose_frame
                // publishes it, so update the camera subtree here.
                scene.update_subtree(self.rig.camera);
            }
        }
        if self.ready
            && self.pending_capture.is_none()
            && self.automatic_captures_requested < self.options.capture_frames
            && self.ready_frames
                >= self.options.warmup_frames
                    + self.automatic_captures_requested * self.options.capture_step
            && let Some(path) = self.options.capture.clone()
        {
            let path = if self.options.capture_frames > 1 {
                let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                path.with_file_name(format!(
                    "{stem}-{:04}.png",
                    self.automatic_captures_requested
                ))
            } else {
                path
            };
            self.automatic_captures_requested += 1;
            self.request_capture(engine, path, true);
        }
        if let Some(pending) = &mut self.pending_capture
            && pending.submitted_frame.is_none()
            && let Some(world) = engine
                .scene_manager
                .active_scene()
                .and_then(|scene| scene.world_transform(self.rig.camera))
        {
            // Snapshot the rendered camera, rather than reading controls when
            // the asynchronous transfer eventually completes.
            pending.camera_eye = world.translation.into();
            pending.camera_forward = world.transform_vector3(Vec3::NEG_Z).normalize();
            pending.ready_rendered_frame = self.ready_frames;
            pending.rig = self.rig.description();
            pending.fog = serde_json::to_value(&self.rig.lighting().fog).expect("fog settings");
        }
        if self
            .pending_capture
            .as_ref()
            .is_some_and(|pending| pending.submitted_frame.is_none())
        {
            let lighting = self.snapshot_lighting(engine);
            self.pending_capture
                .as_mut()
                .expect("pending capture")
                .lighting = lighting;
        }
        self.atmosphere.render(
            engine,
            self.rig.camera,
            &self.scattering,
            &self.rig.lighting().fog,
            self.ui.as_mut(),
        );
        self.frame += 1;
        if self.ready {
            self.ready_frames += 1;
        }
        self.poll_capture(engine);
    }
}

impl AppHandler for BistroApp {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let mut app = Self::build(
            engine,
            OPTIONS.get().expect("Bistro options configured").clone(),
        );
        app.ui = Some(BistroUi::new(engine, window));
        app
    }

    fn on_event(
        &mut self,
        _engine: &mut Engine,
        window: &dyn Window,
        event: &dyn std::any::Any,
    ) -> bool {
        use winit::event::{ElementState, WindowEvent};
        use winit::keyboard::{KeyCode, PhysicalKey};
        if let Some(WindowEvent::KeyboardInput { event: key, .. }) =
            event.downcast_ref::<WindowEvent>()
            && key.state == ElementState::Pressed
            && !key.repeat
        {
            match key.physical_key {
                PhysicalKey::Code(KeyCode::Digit1) => {
                    self.requested_scheme = Some(0);
                    return true;
                }
                PhysicalKey::Code(KeyCode::Digit2) => {
                    self.requested_scheme = Some(1);
                    return true;
                }
                PhysicalKey::Code(KeyCode::KeyH) => {
                    if let Some(ui) = &mut self.ui {
                        ui.toggle();
                    }
                    return true;
                }
                _ => {}
            }
        }
        self.ui
            .as_mut()
            .is_some_and(|ui| ui.handle_event(window, event))
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.update_loading(engine);
        if let Some(ui) = &mut self.ui {
            let names = self
                .options
                .schemes
                .each_ref()
                .map(|scheme| scheme.name.clone());
            let aa = match self.rig.settings.aa {
                AntiAliasingMode::TAA(_) => "TAA",
                AntiAliasingMode::FXAA(_) => "FXAA",
                AntiAliasingMode::None => "None",
                AntiAliasingMode::MSAA(_) => "MSAA",
                AntiAliasingMode::MSAA_FXAA(_, _) => "MSAA + FXAA",
                AntiAliasingMode::TAA_FXAA(_, _) => "TAA + FXAA",
            };
            if let Some(index) = ui.update(window, self.current_scheme, &names, aa, frame.dt) {
                self.requested_scheme = Some(index);
            }
        }
        if let Some(index) = self.requested_scheme.take() {
            self.switch_lighting(engine, index);
            window.set_title(&format!(
                "Bistro Night — Myth Engine | 方案 {} | 1/2 switch · H panel",
                self.current_scheme + 1
            ));
        }
        let ui_captures_input = self
            .ui
            .as_ref()
            .is_some_and(|ui| ui.wants_pointer_input() || ui.wants_keyboard_input());
        if engine.input.get_key_down(Key::Escape) {
            self.exit = true;
        }
        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            if engine.input.get_key_down(Key::R) {
                self.controls.reset_to_spawn();
                self.rig.reset_camera(scene);
            }
            if engine.input.get_key_down(Key::Equal) {
                self.rig
                    .set_exposure(scene, self.rig.settings.exposure * 1.12);
            }
            if engine.input.get_key_down(Key::Minus) {
                self.rig
                    .set_exposure(scene, self.rig.settings.exposure / 1.12);
            }
            if self.ready
                && !self.options.motion_test
                && !ui_captures_input
                && let Some(camera) = scene.node_mut(self.rig.camera)
            {
                let look = engine.input.get_mouse_button(MouseButton::Right);
                if let Err(error) = self.controls.update_free_flight(
                    &mut camera.transform,
                    &engine.input,
                    look,
                    frame.dt,
                ) {
                    self.fail(format!("Free-flight camera: {error}"));
                }
            }
        }
        if engine.input.get_key_down(Key::P) {
            println!(
                "Bistro camera eye={:?} target={:?}",
                self.controls.eye_position(),
                self.controls.eye_position() + self.controls.view_forward() * 20.0
            );
        }
        if self.ready && engine.input.get_key_down(Key::F12) {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |time| time.as_secs());
            self.request_capture(
                engine,
                PathBuf::from(format!("target/bistro-captures/bistro-{stamp}.png")),
                false,
            );
        }
        if let Some(failure) = &self.failure {
            window.set_title(&format!("Bistro — load failed: {failure}"));
        } else if let Some(fps) = self.fps.update() {
            window.set_title(&if self.ready {
                format!(
                    "Bistro Night — Myth Engine | 方案 {} | {fps:.0} FPS | 1/2 switch · H panel · F12 capture", self.current_scheme + 1
                )
            } else {
                let progress = engine.assets.loading_progress();
                format!(
                    "Bistro — loading {:.0}% ({} pending)",
                    progress.completion_ratio() * 100.0,
                    progress.pending
                )
            });
        }
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        self.render_scene(engine);
    }
    fn should_exit(&self) -> bool {
        self.exit
    }
}

fn renderer_settings() -> RendererSettings {
    RendererSettings {
        path: RenderPath::HighFidelity,
        clustered_shading: ClusteredShadingMode::ForceOn,
        anisotropy_clamp: 8,
        ..Default::default()
    }
}

fn run_headless(options: Options) -> myth::Result<()> {
    let mut engine = Engine::new(RendererInitConfig::default(), renderer_settings());
    pollster::block_on(engine.init_headless(options.width, options.height, None))?;
    let mut app = BistroApp::build(&mut engine, options);
    while !app.exit {
        engine.update(1.0 / 60.0);
        app.update_loading(&mut engine);
        app.render_scene(&mut engine);
        if !app.ready {
            std::thread::sleep(Duration::from_millis(4));
        } else if app.pending_capture.is_some() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(())
}

#[myth::main]
fn main() -> myth::Result<()> {
    let Some(options) = Options::parse()? else {
        return Ok(());
    };
    let capture_required = options.capture.is_some();
    OPTIONS
        .set(options.clone())
        .map_err(|_| error("Bistro options were configured twice"))?;
    if options.headless {
        run_headless(options)?;
    } else {
        App::new()
            .with_title("Bistro Night — Myth Engine | loading exterior")
            .with_inner_size(options.width, options.height)
            .with_settings(renderer_settings())
            .run::<BistroApp>()?;
    }
    if capture_required {
        match CAPTURE_RESULT.lock().expect("capture result lock").take() {
            Some(Ok(())) => {}
            Some(Err(message)) => return Err(error(message)),
            None => {
                return Err(error(
                    "Bistro closed before the requested capture completed",
                ));
            }
        }
    }
    Ok(())
}
