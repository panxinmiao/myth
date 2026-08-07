//! [gallery]
//! name = "3DGS Relighting"
//! category = "Gaussian Splatting"
//! description = "Relights a Gaussian sculpture with a matching PBR proxy, dynamic lights, IBL, and shadows."
//! instructions = "Press L for a zero-cost A/B toggle, Space to pause the moving lights, and drag to orbit."
//! order = 540
//! features = ["3dgs-sog", "gltf"]
//!
//! The default showcase is self-contained. Native builds can instead validate
//! a real SOG plus ordinary glTF companion by passing both sources after `--`.
//! The optional third argument is the raw source's X-axis orientation in
//! degrees. PlayCanvas' Roman Parish pair uses 270 degrees; its published GLB
//! must first have Draco removed because Myth does not currently decode Draco:
//!
//! ```text
//! npx --yes @gltf-transform/cli copy roman-parish-mesh.glb roman-parish-mesh-uncompressed.glb
//! cargo run --release --example gaussian_relighting --features 3dgs-sog,gltf -- https://code.playcanvas.com/examples_data/example_roman_parish_02/lod-meta.json roman-parish-mesh-uncompressed.glb 270
//! ```

#![allow(clippy::doc_link_with_quotes)]

use std::any::Any;
use std::f32::consts::{PI, TAU};
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;

use half::f16;
use myth::prelude::*;
use myth::resources::{
    GaussianAppearanceEncoding, GaussianAsset, GaussianAssetSettings, GaussianPackedV1Page,
    GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding, GaussianPageId, GaussianShTable,
    GaussianSourceBasis,
};
use myth::scene::GaussianRelightingProxy;
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[path = "support/gaussian_relighting_probe.rs"]
mod gaussian_relighting_probe;
#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[path = "support/serialized_rdg_trace.rs"]
mod serialized_rdg_trace;

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

const SH_C0: f32 = 0.282_094_8;
const TORUS_U_SEGMENTS: u32 = 220;
const TORUS_V_SEGMENTS: u32 = 44;
const SPHERE_SAMPLES: u32 = 8_000;
#[cfg(not(target_arch = "wasm32"))]
const GAUSSIAN_ASSET_ENV: &str = "MYTH_GAUSSIAN_ASSET";
#[cfg(not(target_arch = "wasm32"))]
const RELIGHTING_PROXY_ENV: &str = "MYTH_GAUSSIAN_RELIGHTING_PROXY";
#[cfg(not(target_arch = "wasm32"))]
const SOURCE_ORIENTATION_ENV: &str = "MYTH_GAUSSIAN_RELIGHTING_SOURCE_ORIENTATION_DEGREES";

#[derive(Clone, Copy)]
struct ShapeTransform {
    translation: Vec3,
    rotation: Quat,
}

impl ShapeTransform {
    const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    fn point(self, local: Vec3) -> Vec3 {
        self.rotation * local + self.translation
    }

    fn direction(self, local: Vec3) -> Vec3 {
        self.rotation * local
    }
}

struct PackedSculpture {
    splats: Vec<GaussianPackedV1Splat>,
    sh_indices: Vec<u32>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl PackedSculpture {
    fn new(capacity: usize) -> Self {
        Self {
            splats: Vec::with_capacity(capacity),
            sh_indices: Vec::with_capacity(capacity),
            aabb_min: Vec3::splat(f32::INFINITY),
            aabb_max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    fn push(
        &mut self,
        position: Vec3,
        tangent_u: Vec3,
        tangent_v: Vec3,
        normal: Vec3,
        scale: Vec3,
        color_index: u32,
    ) {
        let frame = Mat3::from_cols(tangent_u, tangent_v, normal);
        let rotation = Quat::from_mat3(&frame).normalize();
        let splat = GaussianPackedV1Splat::try_from_components(
            position.to_array(),
            [rotation.w, rotation.x, rotation.y, rotation.z],
            scale.to_array(),
            0.94,
        )
        .expect("the procedural Gaussian frame must be finite and normalized");
        self.splats.push(splat);
        self.sh_indices.push(color_index);
        self.aabb_min = self.aabb_min.min(position);
        self.aabb_max = self.aabb_max.max(position);
    }

    fn add_torus(
        &mut self,
        major_radius: f32,
        tube_radius: f32,
        transform: ShapeTransform,
        color_index: u32,
    ) {
        for v_index in 0..TORUS_V_SEGMENTS {
            let v = (v_index as f32 + 0.5) / TORUS_V_SEGMENTS as f32 * TAU;
            let (sin_v, cos_v) = v.sin_cos();
            let ring_radius = major_radius + tube_radius * cos_v;
            let tangent_scale_u = ring_radius * TAU / TORUS_U_SEGMENTS as f32 * 0.82;
            let tangent_scale_v = tube_radius * TAU / TORUS_V_SEGMENTS as f32 * 0.82;

            for u_index in 0..TORUS_U_SEGMENTS {
                let u = (u_index as f32 + 0.5) / TORUS_U_SEGMENTS as f32 * TAU;
                let (sin_u, cos_u) = u.sin_cos();
                let position = Vec3::new(
                    ring_radius * sin_u,
                    tube_radius * sin_v,
                    ring_radius * cos_u,
                );
                let tangent_u = Vec3::new(cos_u, 0.0, -sin_u);
                let tangent_v = Vec3::new(-sin_v * sin_u, cos_v, -sin_v * cos_u);
                let normal = Vec3::new(cos_v * sin_u, sin_v, cos_v * cos_u);
                self.push(
                    transform.point(position),
                    transform.direction(tangent_u),
                    transform.direction(tangent_v),
                    transform.direction(normal),
                    Vec3::new(tangent_scale_u, tangent_scale_v, 0.008),
                    color_index,
                );
            }
        }
    }

    fn add_sphere(&mut self, radius: f32, transform: ShapeTransform, color_index: u32) {
        // A Fibonacci lattice avoids pole bunching and gives the Gaussian
        // surface a uniform screen-space density from every view.
        let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
        let tangent_scale = (4.0 * PI * radius * radius / SPHERE_SAMPLES as f32).sqrt() * 0.78;
        for index in 0..SPHERE_SAMPLES {
            let y = 1.0 - 2.0 * (index as f32 + 0.5) / SPHERE_SAMPLES as f32;
            let ring = (1.0 - y * y).sqrt();
            let phi = golden_angle * index as f32;
            let normal = Vec3::new(ring * phi.cos(), y, ring * phi.sin());
            let tangent_u = if normal.y.abs() < 0.95 {
                Vec3::Y.cross(normal).normalize()
            } else {
                Vec3::X.cross(normal).normalize()
            };
            let tangent_v = normal.cross(tangent_u);
            self.push(
                transform.point(normal * radius),
                transform.direction(tangent_u),
                transform.direction(tangent_v),
                transform.direction(normal),
                Vec3::new(tangent_scale, tangent_scale, 0.006),
                color_index,
            );
        }
    }
}

fn pack_f16_pair(low: f32, high: f32) -> u32 {
    u32::from(f16::from_f32(low).to_bits()) | (u32::from(f16::from_f32(high).to_bits()) << 16)
}

fn sh_record(color: Vec3) -> [u32; 2] {
    let coefficient = color / SH_C0;
    [
        pack_f16_pair(coefficient.x, coefficient.y),
        pack_f16_pair(coefficient.z, 0.0),
    ]
}

fn build_gaussian_sculpture() -> GaussianAsset {
    let torus_count = (TORUS_U_SEGMENTS * TORUS_V_SEGMENTS * 3) as usize;
    let sphere_count = (SPHERE_SAMPLES * 4) as usize;
    let mut sculpture = PackedSculpture::new(torus_count + sphere_count);

    sculpture.add_torus(1.18, 0.28, ShapeTransform::IDENTITY, 0);
    sculpture.add_torus(
        0.86,
        0.18,
        ShapeTransform {
            translation: Vec3::new(0.0, 0.03, 0.0),
            rotation: Quat::from_rotation_x(PI * 0.5) * Quat::from_rotation_z(0.28),
        },
        1,
    );
    sculpture.add_torus(
        0.66,
        0.14,
        ShapeTransform {
            translation: Vec3::new(0.0, 0.02, 0.0),
            rotation: Quat::from_rotation_z(PI * 0.5) * Quat::from_rotation_x(-0.34),
        },
        2,
    );
    sculpture.add_sphere(0.42, ShapeTransform::IDENTITY, 3);
    for (translation, radius, color) in [
        (Vec3::new(1.46, 0.52, 0.02), 0.24, 4),
        (Vec3::new(-1.38, -0.34, 0.38), 0.29, 5),
        (Vec3::new(0.18, 1.34, -0.48), 0.22, 4),
    ] {
        sculpture.add_sphere(
            radius,
            ShapeTransform {
                translation,
                rotation: Quat::IDENTITY,
            },
            color,
        );
    }

    let palette = [
        Vec3::new(1.00, 0.16, 0.055),
        Vec3::new(0.035, 0.48, 1.00),
        Vec3::new(0.68, 0.055, 1.00),
        Vec3::new(1.00, 0.58, 0.055),
        Vec3::new(0.045, 0.92, 0.52),
        Vec3::new(1.00, 0.08, 0.42),
    ];
    let sh_words = palette.into_iter().flat_map(sh_record).collect();
    let sh_table = Arc::new(
        GaussianShTable::new(0, sh_words)
            .expect("the procedural degree-zero SH table must be valid"),
    );
    let packed_page =
        GaussianPackedV1Page::new(sculpture.splats, sh_table, Some(sculpture.sh_indices))
            .expect("the procedural packed page must be valid");
    let page = GaussianPage::new(
        GaussianPageId::new(0),
        0,
        sculpture.aabb_min,
        sculpture.aabb_max,
        0,
        GaussianPageEncoding::MythPackedV1(packed_page),
    )
    .expect("the procedural Gaussian page must be valid");
    GaussianAsset::new(
        vec![page],
        GaussianSourceBasis::IDENTITY,
        GaussianAssetSettings {
            mip_splatting: true,
            kernel_size: 0.3,
            appearance_encoding: GaussianAppearanceEncoding::Linear,
        },
    )
    .expect("the procedural Gaussian sculpture must be valid")
}

#[derive(Clone, Copy)]
struct ProceduralProxyGeometries {
    torus_large: GeometryHandle,
    torus_medium: GeometryHandle,
    torus_small: GeometryHandle,
    sphere: GeometryHandle,
}

fn build_procedural_proxy_geometries(assets: &AssetServer) -> ProceduralProxyGeometries {
    ProceduralProxyGeometries {
        torus_large: assets
            .geometries
            .add(myth::create_torus(&myth::TorusOptions {
                radius: 1.18,
                tube: 0.28,
                radial_segments: 40,
                tubular_segments: 96,
            })),
        torus_medium: assets
            .geometries
            .add(myth::create_torus(&myth::TorusOptions {
                radius: 0.86,
                tube: 0.18,
                radial_segments: 32,
                tubular_segments: 80,
            })),
        torus_small: assets
            .geometries
            .add(myth::create_torus(&myth::TorusOptions {
                radius: 0.66,
                tube: 0.14,
                radial_segments: 28,
                tubular_segments: 72,
            })),
        sphere: assets
            .geometries
            .add(myth::create_sphere(&myth::SphereOptions {
                radius: 1.0,
                width_segments: 64,
                height_segments: 32,
            })),
    }
}

fn install_procedural_proxy(
    scene: &mut Scene,
    geometries: ProceduralProxyGeometries,
    material: MaterialHandle,
) -> NodeHandle {
    let proxy_root = scene.add_node(Node::new());
    scene.set_name(proxy_root, "Gaussian relighting proxy");
    let large = scene.add_mesh_to_parent(Mesh::new(geometries.torus_large, material), proxy_root);
    scene.set_name(large, "Proxy · large torus");
    let medium = scene.add_mesh_to_parent(Mesh::new(geometries.torus_medium, material), proxy_root);
    scene
        .edit_node(medium)
        .set_position(0.0, 0.03, 0.0)
        .set_rotation(Quat::from_rotation_x(PI * 0.5) * Quat::from_rotation_z(0.28));
    let small = scene.add_mesh_to_parent(Mesh::new(geometries.torus_small, material), proxy_root);
    scene
        .edit_node(small)
        .set_position(0.0, 0.02, 0.0)
        .set_rotation(Quat::from_rotation_z(PI * 0.5) * Quat::from_rotation_x(-0.34));
    let core = scene.add_mesh_to_parent(Mesh::new(geometries.sphere, material), proxy_root);
    scene.edit_node(core).set_scale(0.42);
    for (translation, radius) in [
        (Vec3::new(1.46, 0.52, 0.02), 0.24),
        (Vec3::new(-1.38, -0.34, 0.38), 0.29),
        (Vec3::new(0.18, 1.34, -0.48), 0.22),
    ] {
        let satellite =
            scene.add_mesh_to_parent(Mesh::new(geometries.sphere, material), proxy_root);
        scene
            .edit_node(satellite)
            .set_position_vec(translation)
            .set_scale(radius);
    }
    let tagged = scene.set_gaussian_relighting_proxy_subtree(
        proxy_root,
        Some(GaussianRelightingProxy::default()),
    );
    assert_eq!(tagged, 7, "every procedural proxy mesh must be tagged");
    proxy_root
}

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
}

fn overlay_frame(context: &egui::Context) -> egui::Frame {
    egui::Frame::window(&context.global_style())
        .inner_margin(14)
        .corner_radius(10)
        .fill(egui::Color32::from_rgba_unmultiplied(6, 10, 20, 228))
        .stroke(egui::Stroke::new(
            1.0_f32,
            egui::Color32::from_rgba_unmultiplied(119, 188, 255, 84),
        ))
}

fn collect_subtree(scene: &Scene, root: NodeHandle, output: &mut Vec<NodeHandle>) {
    output.push(root);
    if let Some(node) = scene.node(root) {
        for &child in node.children() {
            collect_subtree(scene, child, output);
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct RelightingControls {
    enabled: bool,
    blend: f32,
    brightness: f32,
    background: f32,
    texture_scale: f32,
    animate_lights: bool,
    directional_intensity: f32,
    point_intensity: f32,
    shadows: bool,
    debug_proxy: bool,
}

impl Default for RelightingControls {
    fn default() -> Self {
        Self {
            enabled: true,
            blend: 0.9,
            brightness: 2.0,
            background: 0.45,
            texture_scale: 0.75,
            animate_lights: true,
            directional_intensity: 2.4,
            point_intensity: 7.0,
            shadows: true,
            debug_proxy: false,
        }
    }
}

#[derive(Debug)]
struct ExternalCompanionRequest {
    gaussian: String,
    proxy: String,
    source_orientation: Quat,
}

#[cfg(not(target_arch = "wasm32"))]
fn companion_source_filename(source: &str) -> &str {
    source
        .split(['?', '#'])
        .next()
        .unwrap_or(source)
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default()
}

#[cfg(not(target_arch = "wasm32"))]
fn external_companion_request() -> Result<Option<ExternalCompanionRequest>, String> {
    let mut arguments = std::env::args_os().skip(1);
    let gaussian = arguments
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .or_else(|| std::env::var(GAUSSIAN_ASSET_ENV).ok());
    let proxy = arguments
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .or_else(|| std::env::var(RELIGHTING_PROXY_ENV).ok());
    let orientation = arguments
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .or_else(|| std::env::var(SOURCE_ORIENTATION_ENV).ok());

    let (mut gaussian, proxy) = match (gaussian, proxy) {
        (None, None) => return Ok(None),
        (Some(gaussian), Some(proxy)) => (gaussian, proxy),
        (Some(_), None) | (None, Some(_)) => {
            return Err(format!(
                "real companion mode requires both {GAUSSIAN_ASSET_ENV} (SOG/lod-meta.json) and {RELIGHTING_PROXY_ENV} (an uncompressed GLB), or two positional arguments"
            ));
        }
    };
    let local_gaussian = PathBuf::from(&gaussian);
    if !gaussian.contains("://") && local_gaussian.is_dir() {
        gaussian = local_gaussian
            .join("lod-meta.json")
            .to_string_lossy()
            .into_owned();
    }
    let gaussian_name = companion_source_filename(&gaussian);
    if !gaussian_name.eq_ignore_ascii_case("lod-meta.json")
        && !gaussian_name.to_ascii_lowercase().ends_with(".sog")
    {
        return Err(format!(
            "Gaussian companion '{gaussian}' must be a .sog file, lod-meta.json, or its containing directory"
        ));
    }
    let proxy_extension = std::path::Path::new(companion_source_filename(&proxy))
        .extension()
        .and_then(|extension| extension.to_str());
    if proxy_extension.is_none_or(|extension| {
        !extension.eq_ignore_ascii_case("glb") && !extension.eq_ignore_ascii_case("gltf")
    }) {
        return Err(format!(
            "relighting proxy '{proxy}' must be a .glb or .gltf companion"
        ));
    }
    let orientation_degrees = orientation.map_or(Ok(0.0), |value| {
        value.parse::<f32>().map_err(|_| {
            format!(
                "{SOURCE_ORIENTATION_ENV} (or the third positional argument) must be a finite number of degrees"
            )
        })
    })?;
    if !orientation_degrees.is_finite() {
        return Err(format!(
            "{SOURCE_ORIENTATION_ENV} (or the third positional argument) must be finite"
        ));
    }
    Ok(Some(ExternalCompanionRequest {
        gaussian,
        proxy,
        source_orientation: Quat::from_rotation_x(orientation_degrees.to_radians()),
    }))
}

#[cfg(target_arch = "wasm32")]
fn external_companion_request() -> Result<Option<ExternalCompanionRequest>, String> {
    Ok(None)
}

#[derive(Debug)]
struct ExternalCompanion {
    gaussian: myth::GaussianAssetHandle,
    proxy: PrefabHandle,
    gaussian_label: String,
    proxy_label: String,
    source_orientation: Quat,
    installed: bool,
    error: Option<String>,
}

#[derive(Debug)]
enum ShowcaseContent {
    Procedural,
    External(ExternalCompanion),
}

impl ShowcaseContent {
    fn label(&self) -> &str {
        match self {
            Self::Procedural => "Built-in MythPackedV1 sculpture",
            Self::External(external) if external.installed => "External SOG + glTF companion",
            Self::External(external) if external.error.is_some() => "External companion failed",
            Self::External(_) => "Loading external SOG + glTF companion",
        }
    }

    fn error(&self) -> Option<&str> {
        match self {
            Self::External(external) => external.error.as_deref(),
            Self::Procedural => None,
        }
    }
}

#[cfg(feature = "rdg_bench_support")]
#[derive(Debug, Clone, Copy)]
struct LiveGpuTimings {
    total_ms: f64,
    relighting_ms: Option<f64>,
    composite_ms: Option<f64>,
    shadow_2d_ms: Option<f64>,
    dropped: u64,
    errors: u64,
}

#[cfg(feature = "rdg_bench_support")]
impl LiveGpuTimings {
    fn capture(timings: &myth::renderer::graph::core::RdgGpuFrameTimings) -> Self {
        let exact_pass_ms = |name: &str| {
            let mut found = false;
            let duration = timings
                .passes()
                .iter()
                .filter(|pass| pass.name() == name)
                .map(|pass| {
                    found = true;
                    pass.duration_ms()
                })
                .sum();
            found.then_some(duration)
        };
        Self {
            total_ms: timings.gpu_total_ms(),
            relighting_ms: exact_pass_ms("GS_Relighting_Proxy"),
            composite_ms: exact_pass_ms("GS_Composite"),
            shadow_2d_ms: exact_pass_ms("Shadow_2D_Pass"),
            dropped: timings.dropped_samples(),
            errors: timings.map_errors(),
        }
    }
}

struct GaussianRelightingDemo {
    ui_pass: UiPass,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    camera_home: Vec3,
    camera_target: Vec3,
    cloud: NodeHandle,
    proxy_root: Option<NodeHandle>,
    proxy_material: MaterialHandle,
    directional_light: NodeHandle,
    point_lights: [NodeHandle; 2],
    content: ShowcaseContent,
    tuning: RelightingControls,
    applied_debug_proxy: bool,
    elapsed: f32,
    splat_count: usize,
    showcase_radius: f32,
    #[cfg(feature = "rdg_bench_support")]
    gpu_timing_supported: bool,
    #[cfg(feature = "rdg_bench_support")]
    gpu_timings: Option<LiveGpuTimings>,
}

impl AppHandler for GaussianRelightingDemo {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let wgpu_ctx = engine
            .renderer
            .wgpu_ctx()
            .expect("renderer must be initialized before the relighting example");
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the relighting example requires the winit backend");
        let mut ui_pass = UiPass::new(&wgpu_ctx.device, wgpu_ctx.surface_view_format, winit_window);
        let (width, height) = engine.size();
        ui_pass.resize(width, height, render_pixels_per_point(engine, window));
        #[cfg(feature = "rdg_bench_support")]
        let gpu_timing_supported = engine.renderer.rdg_gpu_timings_supported();
        #[cfg(feature = "rdg_bench_support")]
        if gpu_timing_supported {
            let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(1);
        }

        let external_request = external_companion_request().unwrap_or_else(|error| {
            panic!("invalid Gaussian relighting companion request: {error}")
        });
        let external = external_request.map(|request| {
            let gaussian_label = request.gaussian;
            let proxy_label = request.proxy;
            log::info!(
                "Loading real Gaussian relighting companion: SOG={gaussian_label:?}, proxy={proxy_label:?}"
            );
            ExternalCompanion {
                gaussian: engine.assets.load_gaussian_sog(gaussian_label.clone()),
                proxy: engine.assets.load_gltf(proxy_label.clone()),
                gaussian_label,
                proxy_label,
                source_orientation: request.source_orientation,
                installed: false,
                error: None,
            }
        });
        let proxy_material = engine
            .assets
            .materials
            .add(Material::from(PhysicalMaterial::new(Vec4::new(
                0.5, 0.5, 0.5, 1.0,
            ))));
        let procedural = external.is_none().then(|| {
            let gaussian = build_gaussian_sculpture();
            let splat_count = gaussian.num_points();
            let cloud = engine.assets.gaussian_assets.add(gaussian);
            let proxy = build_procedural_proxy_geometries(&engine.assets);
            (cloud, splat_count, proxy)
        });
        let environment = engine
            .assets
            .load_hdr_texture(format!("{ASSET_PATH}envs/blouberg_sunrise_2_1k.hdr"));

        let scene = engine.scene_manager.create_active();
        scene.background.set_mode(BackgroundMode::gradient(
            Vec4::new(0.025, 0.038, 0.075, 1.0),
            Vec4::new(0.003, 0.005, 0.012, 1.0),
        ));
        scene.environment.set_env_map(Some(environment));
        scene.environment.set_intensity(0.45);
        scene.tone_mapping.set_exposure(1.05);

        let (cloud, proxy_root, content, splat_count, showcase_radius) = if let Some(external) =
            external
        {
            let cloud = scene.add_gaussian_asset("external_gaussian", external.gaussian);
            (cloud, None, ShowcaseContent::External(external), 0, 1.7)
        } else {
            let (asset_handle, splat_count, proxy_geometries) =
                procedural.expect("procedural resources accompany the built-in showcase");
            let cloud = scene.add_gaussian_asset("relit_gaussian_sculpture", asset_handle);
            let proxy_root = install_procedural_proxy(scene, proxy_geometries, proxy_material);
            log::info!(
                "Gaussian relighting showcase ready: {splat_count} compact splats, 7 proxy meshes"
            );
            (
                cloud,
                Some(proxy_root),
                ShowcaseContent::Procedural,
                splat_count,
                1.7,
            )
        };

        let tuning = RelightingControls::default();
        scene.edit_gaussian_relighting_settings(|settings| {
            settings.set_enabled(tuning.enabled);
            settings
                .set_blend(tuning.blend)
                .expect("demo blend is constrained");
            settings
                .set_brightness(tuning.brightness)
                .expect("demo brightness is constrained");
            settings
                .set_background(tuning.background)
                .expect("demo background is constrained");
            settings
                .set_texture_scale(tuning.texture_scale)
                .expect("demo texture scale is constrained");
        });

        let mut sun =
            Light::new_directional(Vec3::new(1.0, 0.90, 0.76), tuning.directional_intensity);
        sun.cast_shadows = tuning.shadows;
        if let Some(shadow) = &mut sun.shadow {
            shadow.map_size = 2048;
            shadow.max_shadow_distance = 30.0;
            shadow.normal_bias = 0.015;
        }
        let directional_light = scene.add_light(sun);
        scene
            .edit_node(directional_light)
            .set_rotation_euler(-0.75, 0.58, 0.18);

        let warm = scene.add_light(Light::new_point(
            Vec3::new(1.0, 0.22, 0.055),
            tuning.point_intensity,
            7.5,
        ));
        let cool = scene.add_light(Light::new_point(
            Vec3::new(0.055, 0.32, 1.0),
            tuning.point_intensity * 0.82,
            7.5,
        ));

        let camera_target = Vec3::new(0.0, 0.15, 0.0);
        let camera_home = Vec3::new(3.7, 2.25, 4.45);
        let camera = scene.add_camera(Camera::new_perspective(48.0, 16.0 / 9.0, 0.05));
        scene
            .edit_node(camera)
            .set_position_vec(camera_home)
            .look_at(camera_target);
        scene.active_camera = Some(camera);
        let mut controls = OrbitControls::new(camera_home, camera_target);
        controls.min_distance = 2.5;
        controls.max_distance = 12.0;

        Self {
            ui_pass,
            controls,
            fps_counter: FpsCounter::new(),
            camera_home,
            camera_target,
            cloud,
            proxy_root,
            proxy_material,
            directional_light,
            point_lights: [warm, cool],
            content,
            tuning,
            applied_debug_proxy: false,
            elapsed: 0.0,
            splat_count,
            showcase_radius,
            #[cfg(feature = "rdg_bench_support")]
            gpu_timing_supported,
            #[cfg(feature = "rdg_bench_support")]
            gpu_timings: None,
        }
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the relighting example requires the winit backend");
        if let WindowEvent::Resized(_) = event {
            let (width, height) = engine.size();
            self.ui_pass
                .resize(width, height, render_pixels_per_point(engine, window));
        }
        self.ui_pass.handle_input(winit_window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        #[cfg(feature = "rdg_bench_support")]
        {
            self.gpu_timings = engine
                .renderer
                .latest_rdg_gpu_timings()
                .map(LiveGpuTimings::capture);
        }
        if engine.input.get_key_down(myth::resources::Key::L) {
            self.tuning.enabled = !self.tuning.enabled;
        }
        if engine.input.get_key_down(myth::resources::Key::Space) {
            self.tuning.animate_lights = !self.tuning.animate_lights;
        }
        let reset_camera = engine.input.get_key_down(myth::resources::Key::R);
        if self.tuning.animate_lights {
            self.elapsed += frame.dt;
        }

        let assets = engine.assets.clone();
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        self.poll_external_companion(scene, &assets);
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            self.controls
                .update(transform, &engine.input, camera.fov(), frame.dt);
            if reset_camera {
                transform.position = self.camera_home;
                transform.look_at(self.camera_target, Vec3::Y);
                self.controls.set_position(self.camera_home);
                self.controls.set_target(self.camera_target);
            }
        });

        let orbit = self.elapsed * 0.52;
        let orbit_radius = self.showcase_radius * 1.6;
        let warm_position = Vec3::new(
            orbit_radius * orbit.cos(),
            self.showcase_radius * (0.68 + 0.25 * (orbit * 1.7).sin()),
            orbit_radius * orbit.sin(),
        ) + self.camera_target;
        let cool_phase = orbit + PI;
        let cool_position = Vec3::new(
            orbit_radius * 0.87 * cool_phase.cos(),
            self.showcase_radius * (-0.09 + 0.32 * (cool_phase * 1.35).sin()),
            orbit_radius * 0.87 * cool_phase.sin(),
        ) + self.camera_target;
        for (handle, position, intensity) in [
            (
                self.point_lights[0],
                warm_position,
                self.tuning.point_intensity,
            ),
            (
                self.point_lights[1],
                cool_position,
                self.tuning.point_intensity * 0.82,
            ),
        ] {
            let _ = scene.edit_light_bundle(handle, |transform, light| {
                transform.position = position;
                light.intensity = intensity;
            });
        }
        if let Some(sun) = scene.light_mut(self.directional_light) {
            sun.intensity = self.tuning.directional_intensity;
            sun.cast_shadows = self.tuning.shadows;
        }

        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the relighting example requires the winit backend");
        let ui_frame = self.ui_pass.begin_frame(winit_window);
        let ((), output) = ui_frame.run(|root_ui| self.render_ui(root_ui.ctx()));
        self.ui_pass.end_frame(winit_window, output);

        scene.edit_gaussian_relighting_settings(|settings| {
            settings.set_enabled(self.tuning.enabled && !self.tuning.debug_proxy);
            settings
                .set_blend(self.tuning.blend)
                .expect("UI-constrained blend must be valid");
            settings
                .set_brightness(self.tuning.brightness)
                .expect("UI-constrained brightness must be valid");
            settings
                .set_background(self.tuning.background)
                .expect("UI-constrained background must be valid");
            settings
                .set_texture_scale(self.tuning.texture_scale)
                .expect("UI-constrained texture scale must be valid");
        });
        if self.applied_debug_proxy != self.tuning.debug_proxy {
            if let Some(proxy_root) = self.proxy_root {
                let mut proxy = GaussianRelightingProxy::default();
                proxy.set_visible_in_main(self.tuning.debug_proxy);
                scene.set_gaussian_relighting_proxy_subtree(proxy_root, Some(proxy));
                scene
                    .edit_node(self.cloud)
                    .set_visible(!self.tuning.debug_proxy);
                self.applied_debug_proxy = self.tuning.debug_proxy;
            } else {
                self.tuning.debug_proxy = false;
            }
        }

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "3DGS Relighting · {} · {fps:.1} FPS",
                if self.tuning.enabled { "ON" } else { "OFF" }
            ));
        }
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        use myth::renderer::graph::core::{GraphBlackboard, HookStage};

        let Some(composer) = engine.compose_frame() else {
            return;
        };
        self.ui_pass
            .resolve_textures(composer.device(), composer.resource_manager());
        let ui_pass = &mut self.ui_pass;
        composer
            .add_custom_pass(HookStage::AfterPostProcess, move |rdg, blackboard| {
                let surface_out = rdg.add_pass("Gaussian_Relighting_Showcase_UI", |builder| {
                    let out = builder.mutate_texture(
                        blackboard.surface_out,
                        "Surface_With_Gaussian_Relighting_UI",
                    );
                    (
                        UiPassNode {
                            pass: ui_pass,
                            target_tex: out,
                        },
                        out,
                    )
                });
                GraphBlackboard {
                    surface_out,
                    ..blackboard
                }
            })
            .render();
    }
}

impl GaussianRelightingDemo {
    fn fail_external_companion(&mut self, error: String) {
        let ShowcaseContent::External(external) = &mut self.content else {
            return;
        };
        if external.error.is_none() {
            log::error!("Gaussian relighting companion failed: {error}");
            external.error = Some(error);
        }
    }

    fn poll_external_companion(&mut self, scene: &mut Scene, assets: &AssetServer) {
        let (gaussian_handle, proxy_handle, source_orientation) = match &self.content {
            ShowcaseContent::External(external)
                if !external.installed && external.error.is_none() =>
            {
                (
                    external.gaussian,
                    external.proxy,
                    external.source_orientation,
                )
            }
            ShowcaseContent::Procedural | ShowcaseContent::External(_) => return,
        };

        if let Some(error) = assets.gaussian_assets.get_error(gaussian_handle) {
            self.fail_external_companion(format!("SOG load failed: {error}"));
            return;
        }
        if let Some(error) = assets.prefabs.get_error(proxy_handle) {
            self.fail_external_companion(format!(
                "glTF proxy load failed: {error}. If this is the PlayCanvas Roman Parish proxy, decode its Draco compression first with `gltf-transform copy input.glb output.glb`."
            ));
            return;
        }
        let Some(gaussian) = assets.gaussian_assets.get(gaussian_handle) else {
            return;
        };
        let Some(prefab) = assets.prefabs.get(proxy_handle) else {
            return;
        };

        let source_basis = gaussian.source_basis();
        let basis_matrix = Mat3::from_cols(
            source_basis.transform_point3(Vec3::X),
            source_basis.transform_point3(Vec3::Y),
            source_basis.transform_point3(Vec3::Z),
        );
        if basis_matrix.determinant() < 0.0 {
            self.fail_external_companion(
                "the SOG source basis contains a reflection that cannot be represented by the current proxy rotation contract"
                    .to_string(),
            );
            return;
        }
        let basis_rotation = Quat::from_mat3(&basis_matrix).normalize();
        scene
            .edit_node(self.cloud)
            .set_rotation(source_orientation * basis_rotation.inverse());

        // Preserve every transform authored into the imported glTF by placing
        // it below a wrapper that carries the raw-source orientation.
        let proxy_root = scene.add_node(Node::new());
        scene.set_name(proxy_root, "External Gaussian relighting proxy");
        let imported_root = scene.instantiate(prefab.as_ref());
        scene.attach(imported_root, proxy_root);
        scene.edit_node(proxy_root).set_rotation(source_orientation);

        let mut subtree = Vec::new();
        collect_subtree(scene, proxy_root, &mut subtree);
        for handle in subtree {
            if let Some(mesh) = scene.mesh_mut(handle) {
                mesh.material = self.proxy_material;
                mesh.cast_shadows = true;
                mesh.receive_shadows = true;
            }
        }
        let tagged = scene.set_gaussian_relighting_proxy_subtree(
            proxy_root,
            Some(GaussianRelightingProxy::default()),
        );
        if tagged == 0 {
            scene.remove_node(proxy_root);
            self.fail_external_companion(
                "the loaded glTF companion did not instantiate any mesh nodes".to_string(),
            );
            return;
        }

        let radius = gaussian.scene_extent().max(0.1);
        let target = source_orientation * gaussian.center();
        let home = target + Vec3::new(radius * 0.82, radius * 0.22, radius * 1.42);
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            transform.position = home;
            transform.look_at(target, Vec3::Y);
            camera.set_near((radius * 0.002).max(0.01));
            camera.set_far(radius * 12.0);
        });
        for point_light in self.point_lights {
            if let Some(light) = scene.light_mut(point_light)
                && let LightKind::Point(point) = &mut light.kind
            {
                point.range = radius * 4.5;
            }
        }
        if let Some(sun) = scene.light_mut(self.directional_light)
            && let Some(shadow) = &mut sun.shadow
        {
            shadow.max_shadow_distance = radius * 8.0;
        }

        self.camera_target = target;
        self.camera_home = home;
        self.controls = OrbitControls::new(home, target);
        self.controls.min_distance = radius * 0.08;
        self.controls.max_distance = radius * 8.0;
        self.proxy_root = Some(proxy_root);
        self.splat_count = gaussian.num_points();
        self.showcase_radius = radius;
        let ShowcaseContent::External(external) = &mut self.content else {
            unreachable!("external companion changed while installing its proxy")
        };
        external.installed = true;
        log::info!(
            "Real Gaussian relighting companion ready: splats={}, proxy_meshes={tagged}, SOG={:?}, proxy={:?}",
            self.splat_count,
            external.gaussian_label,
            external.proxy_label
        );
    }

    fn render_ui(&mut self, context: &egui::Context) {
        egui::Window::new("Gaussian relighting title")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(20.0, 20.0))
            .default_width(365.0)
            .show(context, |ui| {
                ui.heading("GAUSSIAN RELIGHTING");
                ui.label(
                    egui::RichText::new("PBR proxy · HDR modulation · dynamic shadows")
                        .color(egui::Color32::from_rgb(112, 206, 255)),
                );
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    let proxy_ready = self.proxy_root.is_some();
                    let (status, color) = if self.content.error().is_some() {
                        ("COMPANION ERROR", egui::Color32::from_rgb(255, 134, 112))
                    } else if !proxy_ready {
                        ("LOADING COMPANION", egui::Color32::from_rgb(112, 206, 255))
                    } else if self.tuning.debug_proxy {
                        ("PROXY DEBUG", egui::Color32::from_rgb(255, 194, 105))
                    } else if self.tuning.enabled {
                        ("RELIGHTING LIVE", egui::Color32::from_rgb(116, 229, 190))
                    } else {
                        ("BASELINE / OFF", egui::Color32::from_rgb(180, 188, 205))
                    };
                    ui.label(egui::RichText::new(status).strong().color(color));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(format!("{:.1} FPS", self.fps_counter.current_fps));
                    });
                });
                ui.small(self.content.label());
                ui.small(format!("{} Gaussian splats", self.splat_count));
                if let Some(error) = self.content.error() {
                    ui.colored_label(egui::Color32::from_rgb(255, 164, 128), error);
                }
                ui.separator();
                ui.checkbox(&mut self.tuning.enabled, "Enable relighting  (L)");
                ui.checkbox(&mut self.tuning.animate_lights, "Animate point lights  (Space)");
                ui.checkbox(&mut self.tuning.shadows, "Directional shadows");
                ui.add_enabled(
                    self.proxy_root.is_some(),
                    egui::Checkbox::new(&mut self.tuning.debug_proxy, "Inspect matching proxy"),
                );
                ui.small("Proxy inspection hides the Gaussian layer and shows the neutral 0.5-gray mesh.");
                #[cfg(not(target_arch = "wasm32"))]
                ui.collapsing("Validate a real SOG + glTF companion", |ui| {
                    ui.small("Pass <SOG or lod-meta.json> <proxy.glb> [source X orientation°] after `--`.");
                    ui.small(format!(
                        "The same inputs can use {GAUSSIAN_ASSET_ENV}, {RELIGHTING_PROXY_ENV}, and {SOURCE_ORIENTATION_ENV}."
                    ));
                    ui.small("PlayCanvas Roman Parish uses Draco; decode it first with `gltf-transform copy input.glb output.glb`.");
                });
            });

        egui::Window::new("Gaussian relighting controls")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-20.0, 20.0))
            .default_width(310.0)
            .show(context, |ui| {
                ui.strong("RELIGHTING CONTROLS");
                ui.separator();
                ui.add(egui::Slider::new(&mut self.tuning.blend, 0.0..=1.0).text("Blend"));
                ui.add(
                    egui::Slider::new(&mut self.tuning.brightness, 0.0..=5.0).text("Brightness"),
                );
                ui.add(
                    egui::Slider::new(&mut self.tuning.background, 0.0..=2.0).text("Background"),
                );
                ui.add(
                    egui::Slider::new(&mut self.tuning.texture_scale, 0.25..=1.0)
                        .text("Texture scale"),
                );
                ui.separator();
                ui.add(
                    egui::Slider::new(&mut self.tuning.directional_intensity, 0.0..=6.0)
                        .text("Sun intensity"),
                );
                ui.add(
                    egui::Slider::new(&mut self.tuning.point_intensity, 0.0..=14.0)
                        .text("Point intensity"),
                );
                ui.separator();
                ui.small("L: zero-cost baseline A/B · R: reset camera");
                ui.small("Left drag: orbit · wheel: zoom · right drag: pan");
                #[cfg(feature = "rdg_bench_support")]
                {
                    ui.separator();
                    ui.strong("LIVE GPU TIMING");
                    if !self.gpu_timing_supported {
                        ui.small("GPU timestamp queries are unavailable on this adapter.");
                    } else if let Some(timing) = self.gpu_timings {
                        let pass_ms = |value: Option<f64>| {
                            value.map_or_else(|| "not live".to_string(), |ms| format!("{ms:.3} ms"))
                        };
                        ui.small(format!("GPU total  {:.3} ms", timing.total_ms));
                        ui.small(format!(
                            "GS_Relighting_Proxy  {}",
                            pass_ms(timing.relighting_ms)
                        ));
                        ui.small(format!("GS_Composite  {}", pass_ms(timing.composite_ms)));
                        ui.small(format!("Shadow_2D_Pass  {}", pass_ms(timing.shadow_2d_ms)));
                        ui.small(format!(
                            "Dropped {} · map errors {}",
                            timing.dropped, timing.errors
                        ));
                    } else {
                        ui.small("Awaiting the first asynchronous timing sample.");
                    }
                }
            });
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    if gaussian_relighting_probe::is_enabled() {
        return gaussian_relighting_probe::run();
    }

    App::new()
        .with_settings(RendererSettings {
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianRelightingDemo>()
}
