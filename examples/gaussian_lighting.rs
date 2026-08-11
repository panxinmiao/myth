//! [gallery]
//! name = "3DGS Native Lighting"
//! category = "Gaussian Splatting"
//! description = "Proxy-free engine-native direct, ambient, and PMREM lighting with bidirectional mesh/Gaussian shadow modes on a procedural Gaussian sculpture."
//! instructions = "Press 0-6 to select RadianceField, unlit, direct, IBL, direct+IBL+ambient, mesh-to-Gaussian, or Gaussian-to-mesh. Modes 4/5/6 lock the same light pose: 5 enables mesh cast + GS receive, while 6 enables GS cast + mesh receive. Press Space to pause motion and R to reset the camera."
//! order = 545
//! web = true
//! features = ["winit", "http", "3dgs"]
//!
//! # Running
//!
//! The Web/WASM build fetches its external HDR environment at runtime and
//! therefore requires `winit`, `http`, and `3dgs` together. Minimal build:
//! `cargo run --example gaussian_lighting --no-default-features --features "winit,http,3dgs"`.
//! With default features, `cargo run --example gaussian_lighting --features 3dgs`
//! is sufficient.

use std::any::Any;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use half::f16;
use myth::prelude::*;
use myth::resources::{
    GaussianAppearanceEncoding, GaussianAsset, GaussianAssetSettings, GaussianPackedV1Page,
    GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding, GaussianPageId, GaussianShTable,
    GaussianSourceBasis,
};
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

const SH_C0: f32 = 0.282_094_8;
const TORUS_U_SEGMENTS: u32 = 192;
const TORUS_V_SEGMENTS: u32 = 48;
const CORE_SAMPLES: u32 = 7_000;
const SATELLITE_SAMPLES: u32 = 2_400;

const DIRECTIONAL_INTENSITY: f32 = 1.5;
const SPOT_INTENSITY: f32 = 14.0;
const POINT_INTENSITY: f32 = 5.5;
const LIGHT_TARGET: Vec3 = Vec3::ZERO;
const SPOT_HOME: Vec3 = Vec3::new(-3.8, 4.8, 3.4);
const POINT_HOME: Vec3 = Vec3::new(-2.3, 1.8, 2.2);
const NATIVE_AMBIENT_LIGHT: Vec3 = Vec3::new(0.045, 0.055, 0.075);
const GAUSSIAN_PALETTE: [Vec3; 4] = [
    Vec3::new(0.80, 0.13, 0.035),
    Vec3::new(0.055, 0.32, 0.82),
    Vec3::new(0.055, 0.72, 0.34),
    Vec3::new(0.64, 0.055, 0.78),
];

struct ProceduralGaussianFixture {
    splats: Vec<GaussianPackedV1Splat>,
    sh_indices: Vec<u32>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl ProceduralGaussianFixture {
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
        let rotation =
            Quat::from_mat3(&glam::Mat3::from_cols(tangent_u, tangent_v, normal)).normalize();
        let splat = GaussianPackedV1Splat::try_from_components(
            position.to_array(),
            [rotation.w, rotation.x, rotation.y, rotation.z],
            scale.to_array(),
            0.94,
        )
        .expect("procedural Gaussian frames are finite and normalized");
        self.splats.push(splat);
        self.sh_indices.push(color_index);
        self.aabb_min = self.aabb_min.min(position);
        self.aabb_max = self.aabb_max.max(position);
    }

    fn add_torus(&mut self, major_radius: f32, tube_radius: f32, color_index: u32) {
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
                    position,
                    tangent_u,
                    tangent_v,
                    normal,
                    Vec3::new(tangent_scale_u, tangent_scale_v, 0.008),
                    color_index,
                );
            }
        }
    }

    fn add_sphere(&mut self, center: Vec3, radius: f32, samples: u32, color_index: u32) {
        let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
        let tangent_scale = (4.0 * PI * radius * radius / samples as f32).sqrt() * 0.80;
        for index in 0..samples {
            let y = 1.0 - 2.0 * (index as f32 + 0.5) / samples as f32;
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
                center + normal * radius,
                tangent_u,
                tangent_v,
                normal,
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
    // Myth's SH evaluator applies the standard 3DGS +0.5 bias after the DC
    // term, so encode the palette relative to that bias instead of adding it
    // twice (which would wash out and saturate this visual fixture).
    let coefficient = (color - Vec3::splat(0.5)) / SH_C0;
    debug_assert!(
        (coefficient * SH_C0 + Vec3::splat(0.5) - color)
            .abs()
            .max_element()
            < 1e-5
    );
    [
        pack_f16_pair(coefficient.x, coefficient.y),
        pack_f16_pair(coefficient.z, 0.0),
    ]
}

fn build_gaussian_fixture() -> GaussianAsset {
    let capacity =
        (TORUS_U_SEGMENTS * TORUS_V_SEGMENTS + CORE_SAMPLES + SATELLITE_SAMPLES * 2) as usize;
    let mut fixture = ProceduralGaussianFixture::new(capacity);
    fixture.add_torus(1.15, 0.30, 0);
    fixture.add_sphere(Vec3::new(0.0, 0.05, 0.0), 0.54, CORE_SAMPLES, 1);
    fixture.add_sphere(Vec3::new(1.32, 0.55, 0.05), 0.27, SATELLITE_SAMPLES, 2);
    fixture.add_sphere(Vec3::new(-1.24, -0.36, 0.32), 0.31, SATELLITE_SAMPLES, 3);

    let sh_words = GAUSSIAN_PALETTE.into_iter().flat_map(sh_record).collect();
    let sh_table = Arc::new(
        GaussianShTable::new(0, sh_words).expect("procedural degree-zero SH table must be valid"),
    );
    let packed_page = GaussianPackedV1Page::new(fixture.splats, sh_table, Some(fixture.sh_indices))
        .expect("procedural Gaussian packed page must be valid");
    let page = GaussianPage::new(
        GaussianPageId::new(0),
        0,
        fixture.aabb_min,
        fixture.aabb_max,
        0,
        GaussianPageEncoding::MythPackedV1(packed_page),
    )
    .expect("procedural Gaussian page must be valid");
    GaussianAsset::new(
        vec![page],
        GaussianSourceBasis::IDENTITY,
        GaussianAssetSettings {
            mip_splatting: true,
            kernel_size: 0.3,
            appearance_encoding: GaussianAppearanceEncoding::Linear,
        },
    )
    .expect("procedural Gaussian fixture must be valid")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LightingMode {
    RadianceField,
    Unlit,
    Direct,
    Ibl,
    DirectAndIbl,
    MeshToGaussian,
    GaussianToMesh,
}

impl LightingMode {
    const ALL: [Self; 7] = [
        Self::RadianceField,
        Self::Unlit,
        Self::Direct,
        Self::Ibl,
        Self::DirectAndIbl,
        Self::MeshToGaussian,
        Self::GaussianToMesh,
    ];

    const fn key(self) -> char {
        match self {
            Self::RadianceField => '0',
            Self::Unlit => '1',
            Self::Direct => '2',
            Self::Ibl => '3',
            Self::DirectAndIbl => '4',
            Self::MeshToGaussian => '5',
            Self::GaussianToMesh => '6',
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::RadianceField => "RadianceField compatibility",
            Self::Unlit => "Native surface · unlit",
            Self::Direct => "Native direct lights",
            Self::Ibl => "Native PMREM IBL",
            Self::DirectAndIbl => "Native direct + IBL + ambient",
            Self::MeshToGaussian => "Mesh -> Gaussian shadows",
            Self::GaussianToMesh => "Gaussian -> mesh shadows",
        }
    }

    const fn detail(self) -> &'static str {
        match self {
            Self::RadianceField => {
                "Original radiance-only path; native surface resources are pruned."
            }
            Self::Unlit => "Native surface enabled with baked radiance only.",
            Self::Direct => "Directional, spot, and point lights share the engine light records.",
            Self::Ibl => "The Gaussian surface uses the scene PMREM environment.",
            Self::DirectAndIbl => {
                "Direct lights, PMREM IBL, and explicit scene ambient share one baseline."
            }
            Self::MeshToGaussian => "PBR occluder casts through the existing 2D/cube shadow maps.",
            Self::GaussianToMesh => {
                "The Gaussian caster uses the engine shadow contract; PBR meshes receive it."
            }
        }
    }

    const fn uses_ambient(self) -> bool {
        matches!(
            self,
            Self::DirectAndIbl | Self::MeshToGaussian | Self::GaussianToMesh
        )
    }

    const fn locks_comparison_light_pose(self) -> bool {
        matches!(
            self,
            Self::DirectAndIbl | Self::MeshToGaussian | Self::GaussianToMesh
        )
    }

    const fn shadow_semantics(self) -> &'static str {
        match self {
            Self::RadianceField | Self::Unlit | Self::Direct | Self::Ibl => {
                "Shadows: OFF · shadow maps and caster/receiver roles are pruned"
            }
            Self::DirectAndIbl => {
                "A/B control · shadows OFF · modes 4/5/6 share one locked lighting pose"
            }
            Self::MeshToGaussian => {
                "Shadows ON · PBR occluder casts · Gaussian receives · GS casting OFF"
            }
            Self::GaussianToMesh => {
                "Shadows ON · Gaussian casts · PBR meshes receive · mesh casting OFF"
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LightingState {
    surface_enabled: bool,
    baked_strength: f32,
    direct_strength: f32,
    ibl_strength: f32,
    ambient_strength: f32,
    environment_intensity: f32,
    direct_enabled: bool,
    shadow_maps: bool,
    mesh_cast_shadows: bool,
    mesh_receive_shadows: bool,
    gaussian_cast_shadows: bool,
    gaussian_receive_shadows: bool,
}

impl LightingState {
    const fn for_mode(mode: LightingMode) -> Self {
        let mut state = match mode {
            LightingMode::RadianceField => Self {
                surface_enabled: false,
                baked_strength: 1.0,
                direct_strength: 0.0,
                ibl_strength: 0.0,
                ambient_strength: 0.0,
                environment_intensity: 0.0,
                direct_enabled: false,
                shadow_maps: false,
                mesh_cast_shadows: false,
                mesh_receive_shadows: false,
                gaussian_cast_shadows: false,
                gaussian_receive_shadows: false,
            },
            LightingMode::Unlit => Self {
                surface_enabled: true,
                baked_strength: 1.0,
                direct_strength: 0.0,
                ibl_strength: 0.0,
                ambient_strength: 0.0,
                environment_intensity: 0.0,
                direct_enabled: false,
                shadow_maps: false,
                mesh_cast_shadows: false,
                mesh_receive_shadows: false,
                gaussian_cast_shadows: false,
                gaussian_receive_shadows: false,
            },
            LightingMode::Direct => Self {
                surface_enabled: true,
                baked_strength: 0.32,
                direct_strength: 1.0,
                ibl_strength: 0.0,
                ambient_strength: 0.0,
                environment_intensity: 0.0,
                direct_enabled: true,
                shadow_maps: false,
                mesh_cast_shadows: false,
                mesh_receive_shadows: false,
                gaussian_cast_shadows: false,
                gaussian_receive_shadows: false,
            },
            LightingMode::Ibl => Self {
                surface_enabled: true,
                baked_strength: 0.32,
                direct_strength: 0.0,
                ibl_strength: 1.0,
                ambient_strength: 0.0,
                environment_intensity: 0.82,
                direct_enabled: false,
                shadow_maps: false,
                mesh_cast_shadows: false,
                mesh_receive_shadows: false,
                gaussian_cast_shadows: false,
                gaussian_receive_shadows: false,
            },
            LightingMode::DirectAndIbl
            | LightingMode::MeshToGaussian
            | LightingMode::GaussianToMesh => Self {
                surface_enabled: true,
                baked_strength: 0.26,
                direct_strength: 1.0,
                ibl_strength: 0.85,
                ambient_strength: 0.32,
                environment_intensity: 0.65,
                direct_enabled: true,
                shadow_maps: false,
                mesh_cast_shadows: false,
                mesh_receive_shadows: false,
                gaussian_cast_shadows: false,
                gaussian_receive_shadows: false,
            },
        };
        match mode {
            LightingMode::MeshToGaussian => {
                state.shadow_maps = true;
                state.mesh_cast_shadows = true;
                state.gaussian_receive_shadows = true;
            }
            LightingMode::GaussianToMesh => {
                state.shadow_maps = true;
                state.gaussian_cast_shadows = true;
                state.mesh_receive_shadows = true;
            }
            _ => {}
        }
        state
    }
}

#[derive(Debug, Clone, Copy)]
struct LightingNodes {
    gaussian: NodeHandle,
    floor: NodeHandle,
    occluder: NodeHandle,
    directional_light: NodeHandle,
    spot_light: NodeHandle,
    point_light: NodeHandle,
}

fn apply_lighting_mode(scene: &mut Scene, mode: LightingMode, nodes: LightingNodes) {
    let state = LightingState::for_mode(mode);

    let settings = if state.surface_enabled {
        let mut settings = GaussianNativeSurfaceSettings::max_density_plane();
        let material = settings.material_mut();
        material
            .set_roughness(0.46)
            .expect("example roughness is valid");
        material
            .set_metalness(0.04)
            .expect("example metalness is valid");
        material
            .set_baked_radiance_strength(state.baked_strength)
            .expect("example baked-radiance strength is valid");
        material
            .set_direct_strength(state.direct_strength)
            .expect("example direct strength is valid");
        material
            .set_ibl_strength(state.ibl_strength)
            .expect("example IBL strength is valid");
        material
            .set_ambient_strength(state.ambient_strength)
            .expect("example ambient strength is valid");
        material.set_receive_shadows(state.gaussian_receive_shadows);
        settings
    } else {
        GaussianNativeSurfaceSettings::DISABLED
    };
    assert!(
        scene.set_gaussian_native_surface(nodes.gaussian, settings)
            || scene.gaussian_native_surface(nodes.gaussian) == Some(&settings),
        "Gaussian fixture disappeared while switching lighting mode"
    );
    assert!(
        scene.set_gaussian_cast_shadows(nodes.gaussian, state.gaussian_cast_shadows)
            || scene.gaussian_cast_shadows(nodes.gaussian) == Some(state.gaussian_cast_shadows),
        "Gaussian fixture disappeared while switching caster mode"
    );

    scene.environment.set_intensity(state.environment_intensity);
    scene.environment.set_ambient_light(if mode.uses_ambient() {
        NATIVE_AMBIENT_LIGHT
    } else {
        Vec3::ZERO
    });

    for (handle, intensity) in [
        (nodes.directional_light, DIRECTIONAL_INTENSITY),
        (nodes.spot_light, SPOT_INTENSITY),
        (nodes.point_light, POINT_INTENSITY),
    ] {
        let light = scene
            .light_mut(handle)
            .expect("native lighting fixture light disappeared");
        light.intensity = if state.direct_enabled { intensity } else { 0.0 };
        light.cast_shadows = state.shadow_maps;
    }

    // Modes 4/5/6 are an A/B triplet. Reset dynamic lights to the same
    // authored transforms on every switch so elapsed animation time cannot
    // masquerade as a shadow difference between the control and either
    // caster/receiver direction.
    if mode.locks_comparison_light_pose() {
        scene
            .edit_node(nodes.point_light)
            .set_position_vec(POINT_HOME);
        scene
            .edit_node(nodes.spot_light)
            .set_position_vec(SPOT_HOME)
            .look_at(LIGHT_TARGET);
    }

    scene
        .edit_node(nodes.occluder)
        .set_cast_shadows(state.mesh_cast_shadows)
        .set_receive_shadows(state.mesh_receive_shadows);
    scene
        .edit_node(nodes.floor)
        .set_cast_shadows(false)
        .set_receive_shadows(state.mesh_receive_shadows);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_same_lighting_baseline(expected: LightingState, actual: LightingState) {
        assert_eq!(actual.surface_enabled, expected.surface_enabled);
        assert_eq!(
            actual.baked_strength.to_bits(),
            expected.baked_strength.to_bits()
        );
        assert_eq!(
            actual.direct_strength.to_bits(),
            expected.direct_strength.to_bits()
        );
        assert_eq!(
            actual.ibl_strength.to_bits(),
            expected.ibl_strength.to_bits()
        );
        assert_eq!(
            actual.ambient_strength.to_bits(),
            expected.ambient_strength.to_bits()
        );
        assert_eq!(
            actual.environment_intensity.to_bits(),
            expected.environment_intensity.to_bits()
        );
        assert_eq!(actual.direct_enabled, expected.direct_enabled);
    }

    #[test]
    fn comparison_shadow_modes_share_every_lighting_baseline_bit() {
        let baseline = LightingState::for_mode(LightingMode::DirectAndIbl);
        let mesh_to_gaussian = LightingState::for_mode(LightingMode::MeshToGaussian);
        let gaussian_to_mesh = LightingState::for_mode(LightingMode::GaussianToMesh);

        assert_same_lighting_baseline(baseline, mesh_to_gaussian);
        assert_same_lighting_baseline(baseline, gaussian_to_mesh);
        assert!(LightingMode::DirectAndIbl.locks_comparison_light_pose());
        assert!(LightingMode::MeshToGaussian.locks_comparison_light_pose());
        assert!(LightingMode::GaussianToMesh.locks_comparison_light_pose());

        assert!(!baseline.shadow_maps);
        assert!(!baseline.mesh_cast_shadows);
        assert!(!baseline.mesh_receive_shadows);
        assert!(!baseline.gaussian_cast_shadows);
        assert!(!baseline.gaussian_receive_shadows);

        assert!(mesh_to_gaussian.shadow_maps);
        assert!(mesh_to_gaussian.mesh_cast_shadows);
        assert!(!mesh_to_gaussian.mesh_receive_shadows);
        assert!(!mesh_to_gaussian.gaussian_cast_shadows);
        assert!(mesh_to_gaussian.gaussian_receive_shadows);

        assert!(gaussian_to_mesh.shadow_maps);
        assert!(!gaussian_to_mesh.mesh_cast_shadows);
        assert!(gaussian_to_mesh.mesh_receive_shadows);
        assert!(gaussian_to_mesh.gaussian_cast_shadows);
        assert!(!gaussian_to_mesh.gaussian_receive_shadows);
    }

    #[test]
    fn ambient_modes_are_explicitly_zero_or_nonzero() {
        for mode in [
            LightingMode::RadianceField,
            LightingMode::Unlit,
            LightingMode::Direct,
            LightingMode::Ibl,
        ] {
            assert!(!mode.uses_ambient());
            assert_eq!(
                LightingState::for_mode(mode).ambient_strength.to_bits(),
                0.0_f32.to_bits()
            );
        }
        for mode in [
            LightingMode::DirectAndIbl,
            LightingMode::MeshToGaussian,
            LightingMode::GaussianToMesh,
        ] {
            assert!(mode.uses_ambient());
            assert!(LightingState::for_mode(mode).ambient_strength > 0.0);
        }
        assert!(NATIVE_AMBIENT_LIGHT.cmpgt(Vec3::ZERO).all());
    }

    #[test]
    fn packed_dc_roundtrip_recovers_the_target_palette() {
        for target in GAUSSIAN_PALETTE {
            let [xy, z_padding] = sh_record(target);
            let coefficient = Vec3::new(
                f16::from_bits(xy as u16).to_f32(),
                f16::from_bits((xy >> 16) as u16).to_f32(),
                f16::from_bits(z_padding as u16).to_f32(),
            );
            let recovered = coefficient * SH_C0 + Vec3::splat(0.5);
            assert!(
                (recovered - target).abs().max_element() < 1e-3,
                "packed DC roundtrip changed {target:?} into {recovered:?}"
            );
        }
    }
}

struct GaussianLightingDemo {
    ui_pass: UiPass,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    camera_home: Vec3,
    camera_target: Vec3,
    gaussian: NodeHandle,
    floor: NodeHandle,
    occluder: NodeHandle,
    directional_light: NodeHandle,
    spot_light: NodeHandle,
    point_light: NodeHandle,
    mode: LightingMode,
    applied_mode: Option<LightingMode>,
    animate_light: bool,
    elapsed: f32,
    splat_count: usize,
    completed_updates: u64,
}

impl GaussianLightingDemo {
    fn apply_mode(&self, scene: &mut Scene) {
        apply_lighting_mode(
            scene,
            self.mode,
            LightingNodes {
                gaussian: self.gaussian,
                floor: self.floor,
                occluder: self.occluder,
                directional_light: self.directional_light,
                spot_light: self.spot_light,
                point_light: self.point_light,
            },
        );
    }

    fn render_ui(&mut self, context: &egui::Context, environment_max_mip_level: Option<f32>) {
        egui::Window::new("Native Gaussian lighting")
            .resizable(false)
            .default_width(390.0)
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(18.0, 18.0))
            .show(context, |ui| {
                ui.heading("3DGS NATIVE LIGHTING");
                ui.label("Proxy-free · engine lights · engine PMREM · engine shadows");
                ui.separator();

                for mode in LightingMode::ALL {
                    let label = format!("{}  {}", mode.key(), mode.label());
                    if ui.selectable_label(self.mode == mode, label).clicked() {
                        self.mode = mode;
                    }
                }

                ui.separator();
                ui.strong(self.mode.label());
                ui.small(self.mode.detail());
                ui.small(self.mode.shadow_semantics());
                ui.small(if self.mode.uses_ambient() {
                    "Ambient: ON · scene ambient + Gaussian material response"
                } else {
                    "Ambient: OFF"
                });
                ui.add_space(4.0);
                ui.add_enabled(
                    !self.mode.locks_comparison_light_pose(),
                    egui::Checkbox::new(
                        &mut self.animate_light,
                        "Animate point/spot lights  (Space)",
                    ),
                );
                if self.mode.locks_comparison_light_pose() {
                    ui.small("Light pose locked for strict mode 4/5/6 comparison");
                }
                let hdr_status = environment_max_mip_level.map_or_else(
                    || "PMREM not published yet · waiting for HDR decode/bake".to_owned(),
                    |max_mip| format!("PMREM ready · max mip {max_mip:.0}"),
                );
                ui.small(format!(
                    "{} procedural splats · {hdr_status}",
                    self.splat_count
                ));
                ui.small("Keys 0-6: mode · Space: light motion · R: reset camera");
                ui.small("Mouse drag: orbit · wheel: zoom");
            });
    }
}

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
}

impl AppHandler for GaussianLightingDemo {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let wgpu_ctx = engine
            .renderer
            .wgpu_ctx()
            .expect("renderer must be initialized before the native Gaussian lighting example");
        if let Some(adapter) = wgpu_ctx.adapter_info() {
            log::info!(
                "3DGS Native Lighting adapter name={:?} vendor={:#06x} device={:#06x} type={:?} driver={:?} backend={:?}",
                adapter.name,
                adapter.vendor,
                adapter.device,
                adapter.device_type,
                adapter.driver,
                adapter.backend
            );
        } else {
            log::warn!("3DGS Native Lighting adapter identity is unavailable");
        }
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the native Gaussian lighting example requires the winit backend");
        let mut ui_pass = UiPass::new(&wgpu_ctx.device, wgpu_ctx.surface_view_format, winit_window);
        let (width, height) = engine.size();
        ui_pass.resize(width, height, render_pixels_per_point(engine, window));

        let gaussian_fixture = build_gaussian_fixture();
        let splat_count = gaussian_fixture.num_points();
        let gaussian_asset = engine.assets.gaussian_assets.add(gaussian_fixture);
        let environment = engine
            .assets
            .load_hdr_texture(format!("{ASSET_PATH}envs/blouberg_sunrise_2_1k.hdr"));

        let scene = engine.scene_manager.create_active();
        scene.background.set_mode(BackgroundMode::gradient(
            Vec4::new(0.025, 0.040, 0.082, 1.0),
            Vec4::new(0.003, 0.005, 0.012, 1.0),
        ));
        scene.environment.set_env_map(Some(environment));
        scene.environment.set_intensity(0.0);
        scene.environment.set_ambient_light(NATIVE_AMBIENT_LIGHT);
        scene.tone_mapping.set_exposure(1.0);

        let gaussian = scene.add_gaussian_asset("native_gaussian_fixture", gaussian_asset);
        scene.edit_node(gaussian).set_position(0.0, 0.18, 0.0);

        let floor = scene.spawn_plane(
            18.0,
            18.0,
            PhysicalMaterial::new(Vec4::new(0.46, 0.49, 0.55, 1.0))
                .with_roughness(0.82)
                .with_metalness(0.02)
                .with_side(Side::Double),
            &engine.assets,
        );
        scene
            .edit_node(floor)
            .set_position(0.0, -1.58, 0.0)
            .set_rotation(Quat::from_rotation_x(-PI * 0.5))
            .set_cast_shadows(false)
            .set_receive_shadows(false);

        let occluder = scene.spawn_box(
            1.25,
            0.30,
            1.05,
            PhysicalMaterial::new(Vec4::new(0.72, 0.22, 0.075, 1.0))
                .with_roughness(0.34)
                .with_metalness(0.12),
            &engine.assets,
        );
        scene
            .edit_node(occluder)
            // Keep the mesh visibly separate from the camera silhouette while
            // placing it between the authored directional light and the
            // Gaussian. Mode 5 then demonstrates a readable receiver shadow
            // instead of hiding that shadow behind its caster.
            .set_position(0.72, 1.24, 0.65)
            .set_rotation_euler(0.18, -0.42, 0.06)
            .set_shadows(false, true);

        let mut directional =
            Light::new_directional(Vec3::new(1.0, 0.86, 0.70), DIRECTIONAL_INTENSITY);
        directional.cast_shadows = false;
        if let Some(shadow) = directional.shadow.as_mut() {
            shadow.map_size = 1024;
            shadow.cascade_count = 3;
            shadow.max_shadow_distance = 24.0;
            shadow.normal_bias = 0.012;
        }
        let directional_light = scene.add_light(directional);
        scene
            .edit_node(directional_light)
            .set_position(5.5, 8.0, 5.0)
            .look_at(Vec3::new(0.0, 0.0, 0.0));

        let mut spot =
            Light::new_spot(Vec3::new(0.22, 0.58, 1.0), SPOT_INTENSITY, 12.0, 0.28, 0.55);
        spot.cast_shadows = false;
        if let Some(shadow) = spot.shadow.as_mut() {
            shadow.map_size = 1024;
            shadow.normal_bias = 0.01;
        }
        let spot_light = scene.add_light(spot);
        scene
            .edit_node(spot_light)
            .set_position_vec(SPOT_HOME)
            .look_at(LIGHT_TARGET);

        let mut point = Light::new_point(Vec3::new(1.0, 0.20, 0.055), POINT_INTENSITY, 8.0);
        point.cast_shadows = false;
        if let Some(shadow) = point.shadow.as_mut() {
            shadow.map_size = 512;
            shadow.normal_bias = 0.01;
        }
        let point_light = scene.add_light(point);
        scene.edit_node(point_light).set_position_vec(POINT_HOME);

        let camera_target = Vec3::new(0.0, 0.0, 0.0);
        let camera_home = Vec3::new(5.2, 3.35, 6.8);
        let camera = scene.add_camera(Camera::new_perspective(48.0, 16.0 / 9.0, 0.05));
        scene
            .edit_node(camera)
            .set_position_vec(camera_home)
            .look_at(camera_target);
        scene.active_camera = Some(camera);
        let mut controls = OrbitControls::new(camera_home, camera_target);
        controls.min_distance = 3.0;
        controls.max_distance = 14.0;

        let demo = Self {
            ui_pass,
            controls,
            fps_counter: FpsCounter::new(),
            camera_home,
            camera_target,
            gaussian,
            floor,
            occluder,
            directional_light,
            spot_light,
            point_light,
            mode: LightingMode::DirectAndIbl,
            applied_mode: None,
            animate_light: true,
            elapsed: 0.0,
            splat_count,
            completed_updates: 0,
        };
        demo.apply_mode(scene);
        demo
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the native Gaussian lighting example requires the winit backend");
        if let WindowEvent::Resized(_) = event {
            let (width, height) = engine.size();
            self.ui_pass
                .resize(width, height, render_pixels_per_point(engine, window));
        }
        self.ui_pass.handle_input(winit_window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        for (key, mode) in [
            (myth::resources::Key::Key0, LightingMode::RadianceField),
            (myth::resources::Key::Key1, LightingMode::Unlit),
            (myth::resources::Key::Key2, LightingMode::Direct),
            (myth::resources::Key::Key3, LightingMode::Ibl),
            (myth::resources::Key::Key4, LightingMode::DirectAndIbl),
            (myth::resources::Key::Key5, LightingMode::MeshToGaussian),
            (myth::resources::Key::Key6, LightingMode::GaussianToMesh),
        ] {
            if engine.input.get_key_down(key) {
                self.mode = mode;
            }
        }
        if engine.input.get_key_down(myth::resources::Key::Space) {
            self.animate_light = !self.animate_light;
        }
        let reset_camera = engine.input.get_key_down(myth::resources::Key::R);

        let environment_max_mip_level = engine.scene_manager.active_scene().and_then(|scene| {
            engine
                .renderer
                .published_environment_max_mip_level(scene.id())
        });
        self.completed_updates = self.completed_updates.saturating_add(1);
        if self.completed_updates == 1 || self.completed_updates.is_multiple_of(120) {
            log::info!(
                "3DGS Native Lighting heartbeat frame={} mode={} PMREM={}",
                self.completed_updates,
                self.mode.key(),
                environment_max_mip_level.map_or_else(
                    || "pending".to_owned(),
                    |max_mip| format!("ready(max_mip={max_mip:.0})")
                )
            );
        }
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the native Gaussian lighting example requires the winit backend");
        let ui_frame = self.ui_pass.begin_frame(winit_window);
        let ((), output) = ui_frame.run(|root_ui| {
            self.render_ui(root_ui.ctx(), environment_max_mip_level);
        });
        self.ui_pass.end_frame(winit_window, output);

        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        if self.applied_mode != Some(self.mode) {
            self.apply_mode(scene);
            log::info!(
                "3DGS Native Lighting mode {} ({}) | {}",
                self.mode.key(),
                self.mode.label(),
                self.mode.shadow_semantics()
            );
            self.applied_mode = Some(self.mode);
        }

        let animate_direct_lights = self.animate_light
            && LightingState::for_mode(self.mode).direct_enabled
            && !self.mode.locks_comparison_light_pose();
        if animate_direct_lights {
            self.elapsed += frame.dt;
            let point_phase = self.elapsed * 0.62;
            scene
                .edit_node(self.point_light)
                .set_position_vec(Vec3::new(
                    -2.35 + point_phase.cos() * 0.65,
                    1.75 + (point_phase * 1.4).sin() * 0.35,
                    2.05 + point_phase.sin() * 0.65,
                ));
            let spot_phase = self.elapsed * 0.28;
            scene
                .edit_node(self.spot_light)
                .set_position(
                    -3.8 + spot_phase.sin() * 0.8,
                    4.8,
                    3.4 + spot_phase.cos() * 0.55,
                )
                .look_at(Vec3::new(0.0, 0.0, 0.0));
        }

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

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "3DGS Native Lighting · {} · {fps:.1} FPS",
                self.mode.label()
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
                let surface_out = rdg.add_pass("Gaussian_Native_Lighting_UI", |builder| {
                    let output = builder.mutate_texture(
                        blackboard.surface_out,
                        "Surface_With_Gaussian_Native_Lighting_UI",
                    );
                    (
                        UiPassNode {
                            pass: ui_pass,
                            target_tex: output,
                        },
                        output,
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

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
mod performance_probe {
    use std::collections::BTreeMap;
    use std::fs::{self, OpenOptions};
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use serde_json::{Map, Value, json};
    use sha2::{Digest, Sha256};

    use super::*;
    use myth::resources::{ImageDimension, PixelFormat};

    const ENABLE_ENV: &str = "MYTH_GAUSSIAN_LIGHTING_PERF";
    const MODE_ENV: &str = "MYTH_GAUSSIAN_LIGHTING_PERF_MODE";
    const TRACE_ENV: &str = "MYTH_GAUSSIAN_LIGHTING_PERF_TRACE";
    const RUN_ENV: &str = "MYTH_GAUSSIAN_LIGHTING_PERF_RUN";
    const BUDGET_ENV: &str = "MYTH_GAUSSIAN_LIGHTING_PERF_BUDGET";
    const WIDTH: u32 = 128;
    const HEIGHT: u32 = 128;
    const ENV_CUBE_SIZE: u32 = 16;
    const EXPECTED_PMREM_MAX_MIP: u32 = 4;
    const DIRECTIONAL_SHADOW_MAP_SIZE: u32 = 1024;
    const DIRECTIONAL_SHADOW_CASCADE_COUNT: u32 = 3;
    const SPOT_SHADOW_MAP_SIZE: u32 = 1024;
    const POINT_SHADOW_MAP_SIZE: u32 = 512;
    const EXPECTED_SHADOW_VIEW_COUNT: u32 = DIRECTIONAL_SHADOW_CASCADE_COUNT + 1 + 6;
    const COLD_FRAMES: usize = 15;
    const WARM_FRAMES: usize = 120;
    const MAX_WARMUP_FRAMES: usize = 240;
    const REQUIRED_SETTLED_FRAMES: usize = 5;
    const GPU_DRAIN_TIMEOUT: Duration = Duration::from_mins(1);
    const BASE_GAUSSIAN_RESOURCES: &[&str] = &[
        "GS_Frame_Residency_Ready",
        "GS_Page_Dispatch",
        "GS_Splats",
        "GS_Sort_Infos",
        "GS_Sort_Dispatch",
        "GS_Sort_Internal",
        "GS_Sort_Depths_A",
        "GS_Sort_Depths_B",
        "GS_Sort_Indices_A",
        "GS_Sort_Indices_B",
        "GS_Draw_Indirect",
        "GS_Instance_Settings",
        "GS_Accumulation",
        "GS_Composite_Settings",
        "GS_Composite_Color",
    ];
    const NATIVE_GAUSSIAN_RESOURCES: &[&str] = &[
        "GS_Surface_Attributes",
        "GS_Integrated_Normal",
        "GS_Surface_ID",
        "GS_Surface_Depth",
        "GS_Native_Materials",
        "GS_Native_Deferred_Settings",
        "GS_Native_Lit",
    ];
    const GAUSSIAN_SHADOW_RESOURCES: &[&str] = &[
        "GS_Shadow_Page_Dispatch",
        "GS_Shadow_Views",
        "GS_Shadow_Splats",
        "GS_Shadow_Surface_Attributes",
        "GS_Shadow_Draw_Indirect",
        "GS_Shadow_Instance_Settings",
    ];
    const MESH_SHADOW_RESOURCES: &[&str] =
        &["Shadow_VP_Buffer", "Shadow_2D_Array", "Shadow_Cube_Array"];
    const GAUSSIAN_SHADOW_OUTPUT_RESOURCES: &[&str] = &["Shadow_2D_With_GS", "Shadow_Cube_With_GS"];

    struct GpuSample {
        renderer_frame: u64,
        total_ns: u64,
        passes: Vec<(String, u64)>,
        record: Value,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct SettledSignature {
        resident_units: u64,
        resident_source_bytes: u64,
        requested_units: u64,
        requested_upload_bytes: u64,
        workset_count: u64,
        candidate_splats: u64,
        selected_splats: u64,
        visible_splats: u64,
    }

    struct TraceIdentity {
        run_id: String,
        budget_path: PathBuf,
        budget_sha256: String,
        candidate_source_sha256: String,
        candidate_source_files: Vec<String>,
        fixture_config_sha256: String,
    }

    pub(super) fn is_enabled() -> bool {
        let Ok(value) = std::env::var(ENABLE_ENV) else {
            return false;
        };
        match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "" | "0" | "false" | "no" | "off" => false,
            _ => panic!("{ENABLE_ENV} must be a boolean; got {value:?}"),
        }
    }

    fn selected_mode() -> LightingMode {
        let value = std::env::var(MODE_ENV)
            .unwrap_or_else(|_| panic!("{MODE_ENV} must select 0, 1, 4, 5, or 6"));
        match value.trim() {
            "0" => LightingMode::RadianceField,
            "1" => LightingMode::Unlit,
            "4" => LightingMode::DirectAndIbl,
            "5" => LightingMode::MeshToGaussian,
            "6" => LightingMode::GaussianToMesh,
            _ => panic!("{MODE_ENV} must select 0, 1, 4, 5, or 6; got {value:?}"),
        }
    }

    fn trace_path() -> PathBuf {
        std::env::var_os(TRACE_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|| panic!("{TRACE_ENV} must name the raw JSONL output"))
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        format!("{:X}", Sha256::digest(bytes))
    }

    fn collect_source_files(root: &Path, directory: &Path, files: &mut Vec<PathBuf>) {
        let mut entries = fs::read_dir(directory)
            .unwrap_or_else(|error| {
                panic!(
                    "failed to enumerate candidate source directory {}: {error}",
                    directory.display()
                )
            })
            .map(|entry| {
                entry
                    .expect("candidate source directory entry must be readable")
                    .path()
            })
            .collect::<Vec<_>>();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                collect_source_files(root, &path, files);
            } else if matches!(
                path.extension().and_then(|extension| extension.to_str()),
                Some("rs" | "wgsl" | "toml")
            ) {
                files.push(
                    path.strip_prefix(root)
                        .expect("candidate source path must remain below the crate root")
                        .to_path_buf(),
                );
            }
        }
    }

    fn candidate_source_identity() -> (String, Vec<String>) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = [
            PathBuf::from("Cargo.toml"),
            PathBuf::from("Cargo.lock"),
            PathBuf::from("examples/gaussian_lighting.rs"),
        ]
        .into_iter()
        .collect::<Vec<_>>();
        for directory in ["src", "crates", "tests"] {
            collect_source_files(root, &root.join(directory), &mut files);
        }
        let mut names = files
            .into_iter()
            .map(|relative| relative.to_string_lossy().replace('\\', "/"))
            .collect::<Vec<_>>();
        names.sort();
        names.dedup();

        let mut hasher = Sha256::new();
        hasher.update(b"myth-gaussian-lighting-candidate-source-v1\0");
        for normalized in &names {
            let bytes = fs::read(root.join(normalized)).unwrap_or_else(|error| {
                panic!("failed to read candidate source {normalized}: {error}")
            });
            hasher.update((normalized.len() as u64).to_le_bytes());
            hasher.update(normalized.as_bytes());
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
        (format!("{:X}", hasher.finalize()), names)
    }

    fn fixture_config_sha256() -> String {
        let contract = json!({
            "version": 2,
            "framebuffer": [WIDTH, HEIGHT],
            "fixture_splats": TORUS_U_SEGMENTS * TORUS_V_SEGMENTS
                + CORE_SAMPLES
                + SATELLITE_SAMPLES * 2,
            "environment_cube_size": ENV_CUBE_SIZE,
            "expected_pmrem_max_mip": EXPECTED_PMREM_MAX_MIP,
            "cold_frames": COLD_FRAMES,
            "warm_frames": WARM_FRAMES,
            "max_warmup_frames": MAX_WARMUP_FRAMES,
            "required_settled_frames": REQUIRED_SETTLED_FRAMES,
            "visible_stats_sample_interval": 1,
            "serialized_gpu_work": true,
            "directional_intensity_bits": DIRECTIONAL_INTENSITY.to_bits(),
            "spot_intensity_bits": SPOT_INTENSITY.to_bits(),
            "point_intensity_bits": POINT_INTENSITY.to_bits(),
            "ambient_bits": NATIVE_AMBIENT_LIGHT.to_array().map(f32::to_bits),
            "spot_home_bits": SPOT_HOME.to_array().map(f32::to_bits),
            "point_home_bits": POINT_HOME.to_array().map(f32::to_bits),
            "camera_position_bits": Vec3::new(5.2, 3.35, 6.8).to_array().map(f32::to_bits),
            "camera_vertical_fov_bits": 48.0_f32.to_bits(),
            "camera_near_bits": 0.05_f32.to_bits(),
            "directional_shadow_map_size": DIRECTIONAL_SHADOW_MAP_SIZE,
            "directional_shadow_cascade_count": DIRECTIONAL_SHADOW_CASCADE_COUNT,
            "spot_shadow_map_size": SPOT_SHADOW_MAP_SIZE,
            "point_shadow_map_size": POINT_SHADOW_MAP_SIZE,
            "shadow_view_count": EXPECTED_SHADOW_VIEW_COUNT,
            "gaussian_shadow_alpha_cutoff_bits": GaussianNativeSurfaceSettings::max_density_plane()
                .alpha_cutoff()
                .to_bits(),
        });
        sha256_hex(
            &serde_json::to_vec(&contract)
                .expect("fixture configuration contract must serialize deterministically"),
        )
    }

    fn case_config_sha256(fixture_config_sha256: &str, mode: LightingMode) -> String {
        let state = LightingState::for_mode(mode);
        let contract = json!({
            "version": 2,
            "fixture_config_sha256": fixture_config_sha256,
            "mode": mode.key().to_string(),
            "surface_enabled": state.surface_enabled,
            "baked_strength_bits": state.baked_strength.to_bits(),
            "direct_strength_bits": state.direct_strength.to_bits(),
            "ibl_strength_bits": state.ibl_strength.to_bits(),
            "ambient_strength_bits": state.ambient_strength.to_bits(),
            "environment_intensity_bits": state.environment_intensity.to_bits(),
            "direct_enabled": state.direct_enabled,
            "shadow_maps": state.shadow_maps,
            "mesh_cast_shadows": state.mesh_cast_shadows,
            "mesh_receive_shadows": state.mesh_receive_shadows,
            "gaussian_cast_shadows": state.gaussian_cast_shadows,
            "gaussian_receive_shadows": state.gaussian_receive_shadows,
            "expected_pass_contract": expected_pass_contract(mode),
        });
        sha256_hex(
            &serde_json::to_vec(&contract)
                .expect("case configuration contract must serialize deterministically"),
        )
    }

    fn trace_identity() -> TraceIdentity {
        let run_id = std::env::var(RUN_ENV)
            .unwrap_or_else(|_| panic!("{RUN_ENV} must identify the frozen repeated run"));
        assert!(
            !run_id.trim().is_empty()
                && run_id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')),
            "{RUN_ENV} must contain only ASCII letters, digits, '-' or '_'"
        );
        let budget_path = std::env::var_os(BUDGET_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|| panic!("{BUDGET_ENV} must name the locked budget manifest"));
        let budget_bytes = fs::read(&budget_path).unwrap_or_else(|error| {
            panic!(
                "failed to read locked budget manifest {}: {error}",
                budget_path.display()
            )
        });
        let (candidate_source_sha256, candidate_source_files) = candidate_source_identity();
        TraceIdentity {
            run_id,
            budget_path,
            budget_sha256: sha256_hex(&budget_bytes),
            candidate_source_sha256,
            candidate_source_files,
            fixture_config_sha256: fixture_config_sha256(),
        }
    }

    fn deterministic_hdr_cube(size: u32) -> Image {
        let face_colors = [
            [7.0, 0.04, 0.02, 1.0],
            [0.03, 5.5, 0.06, 1.0],
            [2.0, 2.0, 2.0, 1.0],
            [0.02, 0.02, 0.02, 1.0],
            [0.04, 0.12, 5.0, 1.0],
            [4.5, 2.2, 0.04, 1.0],
        ];
        let mut data = Vec::with_capacity((size * size * 6 * 8) as usize);
        for color in face_colors {
            for _ in 0..size * size {
                for channel in color {
                    data.extend_from_slice(&f16::from_f32(channel).to_bits().to_le_bytes());
                }
            }
        }
        Image::new(
            size,
            size,
            6,
            ImageDimension::D2,
            PixelFormat::Rgba16Float,
            Some(data),
        )
    }

    fn setup(mode: LightingMode) -> myth::Result<Engine> {
        let mut settings = RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: false,
            ..Default::default()
        };
        settings.gaussian_workset.visible_stats_sample_interval = 1;
        let mut engine = Engine::new(RendererInitConfig::default(), settings);
        pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
        let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);

        let gaussian_asset = engine.assets.gaussian_assets.add(build_gaussian_fixture());
        let cube_image = engine
            .assets
            .images
            .add(deterministic_hdr_cube(ENV_CUBE_SIZE));
        let mut cube_texture = Texture::new_cube(Some("gaussian-lighting-perf-ibl"), cube_image);
        cube_texture.color_space = ColorSpace::Linear;
        let cube_texture = engine.assets.textures.add(cube_texture);

        let scene = engine.scene_manager.create_active();
        scene.background.set_mode(BackgroundMode::gradient(
            Vec4::new(0.025, 0.040, 0.082, 1.0),
            Vec4::new(0.003, 0.005, 0.012, 1.0),
        ));
        scene.environment.set_env_map(Some(cube_texture));
        scene.environment.set_base_cube_size(ENV_CUBE_SIZE);
        scene.environment.set_pmrem_size(ENV_CUBE_SIZE);
        scene.tone_mapping.set_exposure(1.0);

        let gaussian = scene.add_gaussian_asset("native_gaussian_perf_fixture", gaussian_asset);
        scene.edit_node(gaussian).set_position(0.0, 0.18, 0.0);

        let floor = scene.spawn_plane(
            18.0,
            18.0,
            PhysicalMaterial::new(Vec4::new(0.46, 0.49, 0.55, 1.0))
                .with_roughness(0.82)
                .with_metalness(0.02)
                .with_side(Side::Double),
            &engine.assets,
        );
        scene
            .edit_node(floor)
            .set_position(0.0, -1.58, 0.0)
            .set_rotation(Quat::from_rotation_x(-PI * 0.5))
            .set_cast_shadows(false)
            .set_receive_shadows(false);

        let occluder = scene.spawn_box(
            1.25,
            0.30,
            1.05,
            PhysicalMaterial::new(Vec4::new(0.72, 0.22, 0.075, 1.0))
                .with_roughness(0.34)
                .with_metalness(0.12),
            &engine.assets,
        );
        scene
            .edit_node(occluder)
            .set_position(0.72, 1.24, 0.65)
            .set_rotation_euler(0.18, -0.42, 0.06)
            .set_shadows(false, true);

        let mut directional =
            Light::new_directional(Vec3::new(1.0, 0.86, 0.70), DIRECTIONAL_INTENSITY);
        directional.cast_shadows = false;
        if let Some(shadow) = directional.shadow.as_mut() {
            shadow.map_size = DIRECTIONAL_SHADOW_MAP_SIZE;
            shadow.cascade_count = DIRECTIONAL_SHADOW_CASCADE_COUNT;
            shadow.max_shadow_distance = 24.0;
            shadow.normal_bias = 0.012;
        }
        let directional_light = scene.add_light(directional);
        scene
            .edit_node(directional_light)
            .set_position(5.5, 8.0, 5.0)
            .look_at(LIGHT_TARGET);

        let mut spot =
            Light::new_spot(Vec3::new(0.22, 0.58, 1.0), SPOT_INTENSITY, 12.0, 0.28, 0.55);
        spot.cast_shadows = false;
        if let Some(shadow) = spot.shadow.as_mut() {
            shadow.map_size = SPOT_SHADOW_MAP_SIZE;
            shadow.normal_bias = 0.01;
        }
        let spot_light = scene.add_light(spot);
        scene
            .edit_node(spot_light)
            .set_position_vec(SPOT_HOME)
            .look_at(LIGHT_TARGET);

        let mut point = Light::new_point(Vec3::new(1.0, 0.20, 0.055), POINT_INTENSITY, 8.0);
        point.cast_shadows = false;
        if let Some(shadow) = point.shadow.as_mut() {
            shadow.map_size = POINT_SHADOW_MAP_SIZE;
            shadow.normal_bias = 0.01;
        }
        let point_light = scene.add_light(point);
        scene.edit_node(point_light).set_position_vec(POINT_HOME);

        let camera = scene.add_camera(Camera::new_perspective(48.0, 1.0, 0.05));
        scene
            .edit_node(camera)
            .set_position(5.2, 3.35, 6.8)
            .look_at(LIGHT_TARGET);
        scene.active_camera = Some(camera);

        apply_lighting_mode(
            scene,
            mode,
            LightingNodes {
                gaussian,
                floor,
                occluder,
                directional_light,
                spot_light,
                point_light,
            },
        );
        Ok(engine)
    }

    fn render_frame(engine: &mut Engine) -> myth::Result<u64> {
        engine.update(1.0 / 60.0);
        if !engine.render_active_scene() {
            return Err(myth::errors::Error::General(
                "Gaussian lighting performance probe could not render its active scene".into(),
            ));
        }
        engine.poll_device();
        engine.maybe_prune();
        engine
            .renderer
            .latest_rdg_diagnostics()
            .and_then(|diagnostics| diagnostics.renderer_frame())
            .ok_or_else(|| {
                myth::errors::Error::General(
                    "Gaussian lighting performance frame did not publish diagnostics".into(),
                )
            })
    }

    fn drain_gpu(engine: &Engine) -> myth::Result<()> {
        let context = engine.renderer.wgpu_ctx().ok_or_else(|| {
            myth::errors::Error::General("performance renderer is not initialized".into())
        })?;
        let encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gaussian-lighting-performance-drain"),
            });
        let fence = context.queue.submit(std::iter::once(encoder.finish()));
        let (completed_tx, completed_rx) = std::sync::mpsc::sync_channel(1);
        context.queue.on_submitted_work_done(move || {
            let _ = completed_tx.send(());
        });
        context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(fence),
                timeout: Some(GPU_DRAIN_TIMEOUT),
            })
            .map_err(|error| {
                myth::errors::Error::General(format!("performance GPU drain failed: {error}"))
            })?;
        completed_rx
            .recv_timeout(GPU_DRAIN_TIMEOUT)
            .map_err(|error| {
                myth::errors::Error::General(format!(
                    "performance GPU completion callback did not arrive: {error}"
                ))
            })?;
        Ok(())
    }

    fn telemetry(engine: &Engine, mode: LightingMode, renderer_frame: u64) -> myth::Result<Value> {
        let residency = engine.renderer.gaussian_residency_stats().ok_or_else(|| {
            myth::errors::Error::General("Gaussian residency telemetry unavailable".into())
        })?;
        let submitted_workset = engine.renderer.gaussian_workset_stats().ok_or_else(|| {
            myth::errors::Error::General("Gaussian workset telemetry unavailable".into())
        })?;
        let visible_diagnostics = engine
            .renderer
            .gaussian_visible_workset_diagnostics()
            .ok_or_else(|| {
                myth::errors::Error::General("Gaussian visible recorder unavailable".into())
            })?;
        if visible_diagnostics.dropped_samples() != 0 || visible_diagnostics.map_errors() != 0 {
            return Err(myth::errors::Error::General(format!(
                "Gaussian visible recorder is unhealthy: dropped={}, map_errors={}",
                visible_diagnostics.dropped_samples(),
                visible_diagnostics.map_errors()
            )));
        }
        let workset = engine
            .renderer
            .gaussian_visible_workset_stats()
            .filter(|stats| stats.submitted_frame() == renderer_frame)
            .ok_or_else(|| {
                myth::errors::Error::General(format!(
                    "renderer frame {renderer_frame} has no matching asynchronous visible sample"
                ))
            })?;
        if residency.submitted_frame() != renderer_frame
            || submitted_workset.submitted_frame() != renderer_frame
            || workset.submitted_frame() != renderer_frame
        {
            return Err(myth::errors::Error::General(format!(
                "nested Gaussian telemetry identity mismatch: renderer={renderer_frame}, residency={}, submitted_workset={}, visible_workset={}",
                residency.submitted_frame(),
                submitted_workset.submitted_frame(),
                workset.submitted_frame()
            )));
        }
        let submitted_fields = (
            submitted_workset.scene_id(),
            submitted_workset.camera_id(),
            submitted_workset.workset_count(),
            submitted_workset.reference_splats(),
            submitted_workset.candidate_splats(),
            submitted_workset.preserve_selected_splats(),
            submitted_workset.refilled_splats(),
            submitted_workset.selected_splats(),
            submitted_workset.capacity_splats(),
            submitted_workset.radix_sort_padding_splats(),
            submitted_workset.dropped_splats(),
        );
        let visible_fields = (
            workset.scene_id(),
            workset.camera_id(),
            workset.workset_count(),
            workset.reference_splats(),
            workset.candidate_splats(),
            workset.preserve_selected_splats(),
            workset.refilled_splats(),
            workset.selected_splats(),
            workset.capacity_splats(),
            workset.radix_sort_padding_splats(),
            workset.dropped_splats(),
        );
        if submitted_fields != visible_fields || workset.visible_splats().is_none() {
            return Err(myth::errors::Error::General(format!(
                "renderer frame {renderer_frame} visible sample does not match its submitted workset"
            )));
        }
        let pmrem_max_mip = engine.scene_manager.active_scene().and_then(|scene| {
            engine
                .renderer
                .published_environment_max_mip_level(scene.id())
        });
        let resource_names = engine.renderer.latest_rdg_resource_names().ok_or_else(|| {
            myth::errors::Error::General("latest RDG resource snapshot unavailable".into())
        })?;
        validate_resource_contract(mode, &resource_names)?;
        let mut resource_hasher = Sha256::new();
        resource_hasher.update(b"myth-rdg-resource-labels-v1\0");
        for name in &resource_names {
            resource_hasher.update((name.len() as u64).to_le_bytes());
            resource_hasher.update(name.as_bytes());
        }
        let resource_sha256 = format!("{:X}", resource_hasher.finalize());
        Ok(json!({
            "renderer_frame": renderer_frame,
            "pmrem_max_mip": pmrem_max_mip,
            "residency": {
                "submitted_frame": residency.submitted_frame(),
                "resident_units": residency.resident_units(),
                "resident_source_bytes": residency.resident_source_bytes(),
                "requested_units": residency.requested_units(),
                "requested_upload_bytes": residency.requested_upload_bytes(),
                "cache_miss_units": residency.cache_miss_units(),
                "cache_miss_bytes": residency.cache_miss_bytes(),
                "uploaded_units": residency.uploaded_units(),
                "uploaded_bytes": residency.uploaded_bytes(),
                "deferred_units": residency.deferred_units(),
                "deferred_bytes": residency.deferred_bytes(),
                "evicted_units": residency.evicted_units(),
                "evicted_bytes": residency.evicted_bytes(),
                "over_budget": residency.over_budget(),
            },
            "workset": {
                "submitted_frame": workset.submitted_frame(),
                "workset_count": workset.workset_count(),
                "scene_id": workset.scene_id(),
                "camera_id": workset.camera_id().to_string(),
                "reference_splats": workset.reference_splats(),
                "candidate_splats": workset.candidate_splats(),
                "preserve_selected_splats": workset.preserve_selected_splats(),
                "refilled_splats": workset.refilled_splats(),
                "selected_splats": workset.selected_splats(),
                "visible_splats": workset.visible_splats(),
                "capacity_splats": workset.capacity_splats(),
                "radix_sort_padding_splats": workset.radix_sort_padding_splats(),
                "dropped_splats": workset.dropped_splats(),
            },
            "visible_recorder": {
                "latest_submitted_frame": visible_diagnostics.latest().map(|stats| stats.submitted_frame()),
                "dropped_samples": visible_diagnostics.dropped_samples(),
                "map_errors": visible_diagnostics.map_errors(),
            },
            "rdg_resources": {
                "count": resource_names.len(),
                "sha256": resource_sha256,
                "names": resource_names,
            }
        }))
    }

    fn telemetry_u64(telemetry: &Value, section: &str, field: &str) -> myth::Result<u64> {
        telemetry[section][field].as_u64().ok_or_else(|| {
            myth::errors::Error::General(format!(
                "Gaussian telemetry field {section}.{field} is missing or not u64"
            ))
        })
    }

    fn settled_signature(telemetry: &Value) -> myth::Result<SettledSignature> {
        if telemetry["pmrem_max_mip"].as_f64() != Some(f64::from(EXPECTED_PMREM_MAX_MIP)) {
            return Err(myth::errors::Error::General(format!(
                "PMREM is not at the locked mip {}: {:?}",
                EXPECTED_PMREM_MAX_MIP, telemetry["pmrem_max_mip"]
            )));
        }
        for field in [
            "cache_miss_units",
            "cache_miss_bytes",
            "uploaded_units",
            "uploaded_bytes",
            "deferred_units",
            "deferred_bytes",
            "evicted_units",
            "evicted_bytes",
        ] {
            let value = telemetry_u64(telemetry, "residency", field)?;
            if value != 0 {
                return Err(myth::errors::Error::General(format!(
                    "settled Gaussian telemetry requires residency.{field}=0, got {value}"
                )));
            }
        }
        if telemetry["residency"]["over_budget"].as_bool() != Some(false) {
            return Err(myth::errors::Error::General(
                "settled Gaussian telemetry requires residency.over_budget=false".into(),
            ));
        }
        let signature = SettledSignature {
            resident_units: telemetry_u64(telemetry, "residency", "resident_units")?,
            resident_source_bytes: telemetry_u64(telemetry, "residency", "resident_source_bytes")?,
            requested_units: telemetry_u64(telemetry, "residency", "requested_units")?,
            requested_upload_bytes: telemetry_u64(
                telemetry,
                "residency",
                "requested_upload_bytes",
            )?,
            workset_count: telemetry_u64(telemetry, "workset", "workset_count")?,
            candidate_splats: telemetry_u64(telemetry, "workset", "candidate_splats")?,
            selected_splats: telemetry_u64(telemetry, "workset", "selected_splats")?,
            visible_splats: telemetry_u64(telemetry, "workset", "visible_splats")?,
        };
        if signature.resident_units == 0
            || signature.resident_source_bytes == 0
            || signature.requested_units == 0
            || signature.requested_upload_bytes == 0
            || signature.workset_count == 0
            || signature.candidate_splats == 0
            || signature.selected_splats == 0
            || signature.visible_splats == 0
        {
            return Err(myth::errors::Error::General(format!(
                "settled Gaussian signature contains no real work: {signature:?}"
            )));
        }
        if signature.selected_splats > signature.candidate_splats
            || signature.visible_splats > signature.selected_splats
        {
            return Err(myth::errors::Error::General(format!(
                "settled Gaussian workset counters are inconsistent: {signature:?}"
            )));
        }
        Ok(signature)
    }

    fn signature_json(signature: SettledSignature) -> Value {
        json!({
            "resident_units": signature.resident_units,
            "resident_source_bytes": signature.resident_source_bytes,
            "requested_units": signature.requested_units,
            "requested_upload_bytes": signature.requested_upload_bytes,
            "workset_count": signature.workset_count,
            "candidate_splats": signature.candidate_splats,
            "selected_splats": signature.selected_splats,
            "visible_splats": signature.visible_splats,
        })
    }

    fn expected_pass_contract(mode: LightingMode) -> &'static [&'static str] {
        match mode {
            LightingMode::RadianceField => &[
                "GS_Frame_Residency",
                "GS_Compute",
                "GS_Render",
                "GS_Composite",
            ],
            LightingMode::Unlit | LightingMode::DirectAndIbl => &[
                "GS_Frame_Residency",
                "GS_Compute",
                "GS_Render",
                "GS_Surface",
                "GS_NativeDeferred",
                "GS_Composite",
            ],
            LightingMode::MeshToGaussian => &[
                "GS_Frame_Residency",
                "GS_Compute",
                "Shadow_VP_Upload",
                "Shadow_2D_Pass",
                "Shadow_Cube_Pass",
                "GS_Render",
                "GS_Surface",
                "GS_NativeDeferred",
                "GS_Composite",
            ],
            LightingMode::GaussianToMesh => &[
                "GS_Frame_Residency",
                "GS_Shadow_Projection",
                "GS_Compute",
                "Shadow_VP_Upload",
                "Shadow_2D_Pass",
                "GS_Shadow_2D_Raster",
                "Shadow_Cube_Pass",
                "GS_Shadow_Cube_Raster",
                "GS_Render",
                "GS_Surface",
                "GS_NativeDeferred",
                "GS_Composite",
            ],
            LightingMode::Direct | LightingMode::Ibl => unreachable!(),
        }
    }

    fn validate_resource_contract(mode: LightingMode, names: &[&str]) -> myth::Result<()> {
        if names
            .iter()
            .any(|name| name.to_ascii_lowercase().contains("proxy"))
        {
            return Err(myth::errors::Error::General(format!(
                "mode {} RDG resources contain a proxy label",
                mode.key()
            )));
        }
        for required in BASE_GAUSSIAN_RESOURCES {
            if !names.contains(required) {
                return Err(myth::errors::Error::General(format!(
                    "mode {} RDG resources are missing required Gaussian allocation {required}",
                    mode.key()
                )));
            }
        }
        let native_enabled = mode != LightingMode::RadianceField;
        if native_enabled {
            for required in NATIVE_GAUSSIAN_RESOURCES {
                if !names.contains(required) {
                    return Err(myth::errors::Error::General(format!(
                        "mode {} RDG resources are missing required native allocation {required}",
                        mode.key()
                    )));
                }
            }
        }

        if mode == LightingMode::GaussianToMesh {
            for required in GAUSSIAN_SHADOW_RESOURCES {
                if !names.contains(required) {
                    return Err(myth::errors::Error::General(format!(
                        "mode 6 RDG resources are missing required Gaussian shadow allocation {required}"
                    )));
                }
            }
        }

        let mesh_shadows_enabled = matches!(
            mode,
            LightingMode::MeshToGaussian | LightingMode::GaussianToMesh
        );
        if mesh_shadows_enabled {
            for required in MESH_SHADOW_RESOURCES {
                if !names.contains(required) {
                    return Err(myth::errors::Error::General(format!(
                        "mode {} RDG resources are missing required mesh shadow allocation {required}",
                        mode.key()
                    )));
                }
            }
        }
        if mode == LightingMode::GaussianToMesh {
            for required in GAUSSIAN_SHADOW_OUTPUT_RESOURCES {
                if !names.contains(required) {
                    return Err(myth::errors::Error::General(format!(
                        "mode 6 RDG resources are missing required Gaussian shadow output {required}"
                    )));
                }
            }
        }

        for name in names.iter().filter(|name| name.starts_with("GS_")) {
            let allowed = BASE_GAUSSIAN_RESOURCES.contains(name)
                || (native_enabled && NATIVE_GAUSSIAN_RESOURCES.contains(name))
                || (mode == LightingMode::GaussianToMesh
                    && GAUSSIAN_SHADOW_RESOURCES.contains(name));
            if !allowed {
                return Err(myth::errors::Error::General(format!(
                    "mode {} declared an unapproved Gaussian RDG resource {name}",
                    mode.key()
                )));
            }
        }
        for name in names.iter().filter(|name| name.starts_with("Shadow_")) {
            let allowed = (mesh_shadows_enabled && MESH_SHADOW_RESOURCES.contains(name))
                || (mode == LightingMode::GaussianToMesh
                    && GAUSSIAN_SHADOW_OUTPUT_RESOURCES.contains(name));
            if !allowed {
                return Err(myth::errors::Error::General(format!(
                    "mode {} declared an unapproved mesh-shadow RDG resource {name}",
                    mode.key()
                )));
            }
        }
        Ok(())
    }

    fn validate_pass_contract(mode: LightingMode, passes: &[(String, u64)]) -> myth::Result<()> {
        if passes.iter().any(|(name, _)| {
            name.to_ascii_lowercase().contains("proxy")
                || name.to_ascii_lowercase().contains("relighting_proxy")
        }) {
            return Err(myth::errors::Error::General(format!(
                "mode {} GPU sample contains a proxy pass",
                mode.key()
            )));
        }
        if passes.iter().any(|(_, duration)| *duration == 0) {
            return Err(myth::errors::Error::General(format!(
                "mode {} GPU sample contains a zero-duration pass",
                mode.key()
            )));
        }
        let actual = passes
            .iter()
            .map(|(name, _)| name.as_str())
            .filter(|name| {
                name.starts_with("GS_")
                    || matches!(
                        *name,
                        "Shadow_VP_Upload" | "Shadow_2D_Pass" | "Shadow_Cube_Pass"
                    )
            })
            .collect::<Vec<_>>();
        let expected = expected_pass_contract(mode);
        if actual != expected {
            return Err(myth::errors::Error::General(format!(
                "mode {} exact Gaussian/shadow GPU pass contract failed: expected {expected:?}, got {actual:?}",
                mode.key(),
            )));
        }
        Ok(())
    }

    fn collect_completed_sample(
        engine: &Engine,
        mode: LightingMode,
        phase: &str,
        baseline_frame: Option<u64>,
        submitted_frames: &[u64],
        telemetry_by_frame: &BTreeMap<u64, Value>,
        samples: &mut Vec<GpuSample>,
    ) -> myth::Result<()> {
        let Some(timings) = engine.renderer.latest_rdg_gpu_timings() else {
            return Ok(());
        };
        if baseline_frame.is_some_and(|baseline| timings.renderer_frame() <= baseline)
            || samples
                .last()
                .is_some_and(|sample| sample.renderer_frame == timings.renderer_frame())
        {
            return Ok(());
        }
        let expected_frame = submitted_frames
            .get(samples.len())
            .copied()
            .ok_or_else(|| {
                myth::errors::Error::General(format!(
                    "{phase} timing published unexpected frame {}",
                    timings.renderer_frame()
                ))
            })?;
        if timings.renderer_frame() != expected_frame {
            return Err(myth::errors::Error::General(format!(
                "{phase} timing expected frame {expected_frame}, got {}",
                timings.renderer_frame()
            )));
        }
        if timings.sample_lag() > 2 {
            return Err(myth::errors::Error::General(format!(
                "{phase} timing frame {expected_frame} exceeded the serialized sample-lag bound: {}",
                timings.sample_lag()
            )));
        }
        let observed_after_renderer_frame = engine
            .renderer
            .latest_rdg_diagnostics()
            .and_then(|diagnostics| diagnostics.renderer_frame())
            .ok_or_else(|| {
                myth::errors::Error::General(format!(
                    "{phase} timing frame {expected_frame} has no observation-frame diagnostics"
                ))
            })?;
        if timings.renderer_frame().checked_add(timings.sample_lag())
            != Some(observed_after_renderer_frame)
        {
            return Err(myth::errors::Error::General(format!(
                "{phase} timing observation identity mismatch: timing={}, lag={}, observed={observed_after_renderer_frame}",
                timings.renderer_frame(),
                timings.sample_lag(),
            )));
        }
        let passes = timings
            .passes()
            .iter()
            .map(|pass| (pass.name().to_owned(), pass.duration_ns().round() as u64))
            .collect::<Vec<_>>();
        validate_pass_contract(mode, &passes)?;
        let total_ns = timings.gpu_total_ns().round() as u64;
        let telemetry = telemetry_by_frame
            .get(&expected_frame)
            .cloned()
            .ok_or_else(|| {
                myth::errors::Error::General(format!(
                    "{phase} timing frame {expected_frame} has no telemetry"
                ))
            })?;
        let record = json!({
            "type": "gpu_sample",
            "case": mode.key().to_string(),
            "label": mode.label(),
            "phase": phase,
            "renderer_frame": timings.renderer_frame(),
            "observed_after_renderer_frame": observed_after_renderer_frame,
            "sample_lag": timings.sample_lag(),
            "gpu_total_ns": total_ns,
            "passes": passes.iter().map(|(name, duration_ns)| json!({
                "name": name,
                "duration_ns": duration_ns,
            })).collect::<Vec<_>>(),
            "dropped_samples_cumulative": timings.dropped_samples(),
            "map_errors_cumulative": timings.map_errors(),
            "telemetry": telemetry,
        });
        samples.push(GpuSample {
            renderer_frame: timings.renderer_frame(),
            total_ns,
            passes,
            record,
        });
        Ok(())
    }

    fn capture_gpu_phase(
        engine: &mut Engine,
        mode: LightingMode,
        phase: &str,
        frames: usize,
        expected_settled: Option<SettledSignature>,
        records: &mut Vec<Value>,
    ) -> myth::Result<Vec<GpuSample>> {
        let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
        let baseline = engine.renderer.latest_rdg_gpu_timings();
        let (baseline_frame, dropped_baseline, errors_baseline) =
            baseline.map_or((None, 0, 0), |timings| {
                (
                    Some(timings.renderer_frame()),
                    timings.dropped_samples(),
                    timings.map_errors(),
                )
            });
        if !engine.renderer.set_rdg_gpu_timing_sample_interval(1) {
            return Err(myth::errors::Error::General(
                "initialized renderer rejected GPU timing interval".into(),
            ));
        }

        let mut submitted_frames = Vec::with_capacity(frames);
        let mut telemetry_by_frame = BTreeMap::new();
        let mut samples = Vec::with_capacity(frames);
        for _ in 0..frames {
            let submitted = render_frame(engine)?;
            if let Some(previous) = submitted_frames.last()
                && submitted != previous + 1
            {
                return Err(myth::errors::Error::General(format!(
                    "{phase} submissions were discontinuous: {previous} then {submitted}"
                )));
            }
            submitted_frames.push(submitted);
            drain_gpu(engine)?;
            engine.poll_device();
            let frame_telemetry = telemetry(engine, mode, submitted)?;
            if let Some(expected) = expected_settled {
                let actual = settled_signature(&frame_telemetry)?;
                if actual != expected {
                    return Err(myth::errors::Error::General(format!(
                        "{phase} renderer frame {submitted} changed the settled signature: expected {expected:?}, got {actual:?}"
                    )));
                }
            }
            telemetry_by_frame.insert(submitted, frame_telemetry);
            collect_completed_sample(
                engine,
                mode,
                phase,
                baseline_frame,
                &submitted_frames,
                &telemetry_by_frame,
                &mut samples,
            )?;
        }

        let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
        render_frame(engine)?;
        drain_gpu(engine)?;
        engine.poll_device();
        collect_completed_sample(
            engine,
            mode,
            phase,
            baseline_frame,
            &submitted_frames,
            &telemetry_by_frame,
            &mut samples,
        )?;

        let final_timings = engine.renderer.latest_rdg_gpu_timings().ok_or_else(|| {
            myth::errors::Error::General(format!("{phase} completed without timestamp results"))
        })?;
        let dropped = final_timings
            .dropped_samples()
            .saturating_sub(dropped_baseline);
        let errors = final_timings.map_errors().saturating_sub(errors_baseline);
        if samples.len() != frames || dropped != 0 || errors != 0 {
            return Err(myth::errors::Error::General(format!(
                "{phase} trace incomplete: expected {frames}, received {}, dropped={dropped}, errors={errors}",
                samples.len()
            )));
        }
        if samples
            .windows(2)
            .any(|pair| pair[1].renderer_frame != pair[0].renderer_frame + 1)
        {
            return Err(myth::errors::Error::General(format!(
                "{phase} timing frames were not contiguous"
            )));
        }
        records.extend(samples.iter().map(|sample| sample.record.clone()));
        Ok(samples)
    }

    fn settle_warmup(
        engine: &mut Engine,
        mode: LightingMode,
        records: &mut Vec<Value>,
    ) -> myth::Result<(usize, SettledSignature)> {
        let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
        let mut consecutive_settled = 0;
        let mut best_consecutive_settled = 0;
        let mut previous_signature = None;
        let mut last_settle_reason = None;
        for warmup_frame in 1..=MAX_WARMUP_FRAMES {
            let renderer_frame = render_frame(engine)?;
            drain_gpu(engine)?;
            engine.poll_device();
            let frame_telemetry = telemetry(engine, mode, renderer_frame)?;
            let signature_result = settled_signature(&frame_telemetry);
            let (settled, settle_reason, signature) = match signature_result {
                Ok(signature) => {
                    consecutive_settled = if previous_signature == Some(signature) {
                        consecutive_settled + 1
                    } else {
                        1
                    };
                    best_consecutive_settled = best_consecutive_settled.max(consecutive_settled);
                    previous_signature = Some(signature);
                    last_settle_reason = None;
                    (true, None, Some(signature))
                }
                Err(error) => {
                    consecutive_settled = 0;
                    previous_signature = None;
                    let reason = error.to_string();
                    last_settle_reason = Some(reason.clone());
                    (false, Some(reason), None)
                }
            };
            records.push(json!({
                "type": "warmup",
                "case": mode.key().to_string(),
                "label": mode.label(),
                "phase": "warmup",
                "warmup_frame": warmup_frame,
                "settled": settled,
                "settle_reason": settle_reason,
                "consecutive_settled": consecutive_settled,
                "settled_signature": signature.map(signature_json),
                "telemetry": frame_telemetry,
            }));
            if consecutive_settled >= REQUIRED_SETTLED_FRAMES {
                return Ok((
                    warmup_frame,
                    previous_signature.expect("settled warmup must retain its signature"),
                ));
            }
        }
        Err(myth::errors::Error::General(format!(
            "mode {} did not settle within {MAX_WARMUP_FRAMES} warmup frames; best consecutive={best_consecutive_settled}, last signature={previous_signature:?}, last rejection={last_settle_reason:?}",
            mode.key(),
        )))
    }

    fn nearest_rank_percentile(
        sorted: &[u64],
        numerator: usize,
        denominator: usize,
    ) -> myth::Result<u64> {
        if sorted.is_empty() || numerator == 0 || numerator > denominator || denominator == 0 {
            return Err(myth::errors::Error::General(format!(
                "invalid nearest-rank percentile input: samples={}, fraction={numerator}/{denominator}",
                sorted.len()
            )));
        }
        let rank = (sorted.len() * numerator).div_ceil(denominator);
        Ok(sorted[rank - 1])
    }

    fn summarize(samples: &[GpuSample]) -> myth::Result<Value> {
        let mut total = samples
            .iter()
            .map(|sample| sample.total_ns)
            .collect::<Vec<_>>();
        total.sort_unstable();
        let mut by_pass = BTreeMap::<String, Vec<u64>>::new();
        for sample in samples {
            for (name, duration) in &sample.passes {
                by_pass.entry(name.clone()).or_default().push(*duration);
            }
        }
        let mut passes = Map::new();
        for (name, mut values) in by_pass {
            values.sort_unstable();
            passes.insert(
                name,
                json!({
                    "samples": values.len(),
                    "p50_ns": nearest_rank_percentile(&values, 50, 100)?,
                    "p95_ns": nearest_rank_percentile(&values, 95, 100)?,
                    "max_ns": values.last().copied().unwrap_or(0),
                }),
            );
        }
        Ok(json!({
            "samples": samples.len(),
            "first_renderer_frame": samples.first().map(|sample| sample.renderer_frame),
            "last_renderer_frame": samples.last().map(|sample| sample.renderer_frame),
            "total_p50_ns": nearest_rank_percentile(&total, 50, 100)?,
            "total_p95_ns": nearest_rank_percentile(&total, 95, 100)?,
            "total_max_ns": total.last().copied().unwrap_or(0),
            "passes": passes,
        }))
    }

    fn max_expected_pass_p95_ns(mode: LightingMode, summary: &Value) -> Option<u64> {
        expected_pass_contract(mode)
            .iter()
            .map(|pass_name| summary["passes"][*pass_name]["p95_ns"].as_u64())
            .collect::<Option<Vec<_>>>()
            .and_then(|values| values.into_iter().max())
    }

    fn absolute_budget_passed(mode: LightingMode, warm_summary: &Value) -> bool {
        warm_summary["total_p95_ns"]
            .as_u64()
            .is_some_and(|value| value <= 100_000_000)
            && max_expected_pass_p95_ns(mode, warm_summary).is_some_and(|value| value <= 75_000_000)
    }

    fn stamp_run_id(records: &mut [Value], run_id: &str) {
        for record in records {
            record
                .as_object_mut()
                .expect("trace records must be JSON objects")
                .insert("run_id".into(), Value::String(run_id.into()));
        }
    }

    fn write_jsonl(path: &PathBuf, records: &[Value]) -> myth::Result<()> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| {
                myth::errors::Error::General(format!(
                    "failed to create immutable performance trace {}: {error}",
                    path.display()
                ))
            })?;
        let mut writer = BufWriter::new(file);
        for record in records {
            serde_json::to_writer(&mut writer, record).map_err(|error| {
                myth::errors::Error::General(format!("failed to serialize trace: {error}"))
            })?;
            writer.write_all(b"\n").map_err(|error| {
                myth::errors::Error::General(format!("failed to write trace: {error}"))
            })?;
        }
        writer.flush().map_err(|error| {
            myth::errors::Error::General(format!("failed to flush trace: {error}"))
        })
    }

    pub(super) fn run() -> myth::Result<()> {
        let mode = selected_mode();
        let output = trace_path();
        let identity = trace_identity();
        let case_config_sha256 = case_config_sha256(&identity.fixture_config_sha256, mode);
        let mut engine = setup(mode)?;
        let context = engine.renderer.wgpu_ctx().ok_or_else(|| {
            myth::errors::Error::General("performance probe has no wgpu context".into())
        })?;
        let adapter = context.adapter_info().cloned();
        let environment = json!({
            "adapter": adapter.as_ref().map(|info| json!({
                "name": info.name,
                "vendor": info.vendor,
                "device": info.device,
                "device_type": format!("{:?}", info.device_type),
                "driver": info.driver,
                "driver_info": info.driver_info,
                "backend": format!("{:?}", info.backend),
            })),
            "device_features": format!("{:?}", context.device.features()),
            "device_limits": format!("{:?}", context.device.limits()),
            "build_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "width": WIDTH,
            "height": HEIGHT,
        });
        let mut records = vec![json!({
            "type": "manifest",
            "version": 2,
            "run_id": identity.run_id,
            "case": mode.key().to_string(),
            "label": mode.label(),
            "cold_frames": COLD_FRAMES,
            "warm_frames": WARM_FRAMES,
            "max_warmup_frames": MAX_WARMUP_FRAMES,
            "required_settled_frames": REQUIRED_SETTLED_FRAMES,
            "serialized": true,
            "percentile_method": "integer nearest-rank ceiling: sorted[ceil(p*N)-1]",
            "sample_lag_max": 2,
            "expected_pmrem_max_mip": EXPECTED_PMREM_MAX_MIP,
            "visible_stats_sample_interval": 1,
            "pipeline_creation_cpu_telemetry": {
                "status": "unavailable",
                "reason": "the public example API does not publish pipeline-cache creation CPU timing; GPU timestamps contain executed pass time only",
            },
            "rdg_resource_contract": {
                "snapshot_api": "Renderer::latest_rdg_resource_names",
                "rf_forbids": ["GS_Surface_*", "GS_Integrated_Normal{,_MSAA}", "GS_Native_*", "GS_Shadow_*"],
                "native_requires": ["GS_Surface_Attributes", "GS_Integrated_Normal", "GS_Surface_ID", "GS_Surface_Depth", "GS_Native_Materials", "GS_Native_Deferred_Settings", "GS_Native_Lit"],
                "mode6_requires_shadow_workset_resources": true,
            },
            "environment": environment,
            "provenance": {
                "budget_path": identity.budget_path.to_string_lossy(),
                "budget_sha256": identity.budget_sha256,
                "candidate_source_scope": "root Cargo manifests, root/src, every Rust/WGSL/TOML source below crates and tests, and this example; sorted path+length+bytes domain hash",
                "candidate_source_sha256": identity.candidate_source_sha256,
                "candidate_source_file_count": identity.candidate_source_files.len(),
                "candidate_source_files": identity.candidate_source_files,
                "fixture_config_sha256": identity.fixture_config_sha256,
                "case_config_sha256": case_config_sha256,
            },
            "rf_native_resource_allocation_evidence": "every frame records and validates Renderer::latest_rdg_resource_names; production graph test gaussian_pass_nodes_are_no_drop_and_form_frame_residency_chain independently locks the same no-native-resource path",
            "shadow_workset_counter_evidence": "Gaussian shadow-family numeric workset counters are not public; every mode6 frame records and validates concrete GS_Shadow_* resource families plus exact pass topology, while main-view post-cull visible counts and shadow pixel output are covered separately",
        })];

        if !engine.renderer.rdg_gpu_timings_supported() {
            records.push(json!({
                "type": "summary",
                "status": "timestamp_unsupported",
                "case": mode.key().to_string(),
            }));
            stamp_run_id(&mut records, &identity.run_id);
            write_jsonl(&output, &records)?;
            return Err(myth::errors::Error::General(format!(
                "GPU timestamps are unsupported; trace recorded as unavailable at {}",
                output.display()
            )));
        }

        let cold = capture_gpu_phase(&mut engine, mode, "cold", COLD_FRAMES, None, &mut records)?;
        let (warmup_frames, stable_signature) = settle_warmup(&mut engine, mode, &mut records)?;
        let warm = capture_gpu_phase(
            &mut engine,
            mode,
            "warm",
            WARM_FRAMES,
            Some(stable_signature),
            &mut records,
        )?;
        let cold_summary = summarize(&cold)?;
        let warm_summary = summarize(&warm)?;
        let warm_p95_ns = warm_summary["total_p95_ns"].as_u64().unwrap_or(u64::MAX);
        let max_expected_pass_p95_ns = max_expected_pass_p95_ns(mode, &warm_summary)
            .expect("validated pass contract must retain every expected pass summary");
        let absolute_budget_passed = absolute_budget_passed(mode, &warm_summary);
        records.push(json!({
            "type": "summary",
            "status": if absolute_budget_passed { "absolute_budget_passed" } else { "absolute_budget_failed" },
            "case": mode.key().to_string(),
            "label": mode.label(),
            "warmup_frames": warmup_frames,
            "stable_signature": signature_json(stable_signature),
            "cold": cold_summary,
            "warm": warm_summary,
            "dropped_samples": 0,
            "map_errors": 0,
            "warm_uploaded_bytes_zero": true,
            "warm_workset_signature_stable": true,
            "visible_splats_present": true,
            "nested_telemetry_frame_identity": true,
            "pass_contract_passed": true,
            "proxy_absent": true,
            "absolute_total_p95_budget_ns": 100_000_000_u64,
            "absolute_pass_p95_budget_ns": 75_000_000_u64,
            "absolute_budget_passed": absolute_budget_passed,
            "relative_budget": "evaluated only after all mode traces are captured",
        }));
        stamp_run_id(&mut records, &identity.run_id);
        write_jsonl(&output, &records)?;
        println!(
            "GAUSSIAN_LIGHTING_PERF mode={} label={:?} cold_samples={} warmup_frames={} warm_samples={} warm_p95_ms={:.6} max_expected_pass_p95_ms={:.6} absolute_budget_passed={} trace={}",
            mode.key(),
            mode.label(),
            cold.len(),
            warmup_frames,
            warm.len(),
            warm_p95_ns as f64 / 1_000_000.0,
            max_expected_pass_p95_ns as f64 / 1_000_000.0,
            absolute_budget_passed,
            output.display(),
        );
        if !absolute_budget_passed {
            return Err(myth::errors::Error::General(
                "Gaussian lighting performance trace exceeded the locked absolute budget".into(),
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn timed(names: &[&str]) -> Vec<(String, u64)> {
            names.iter().map(|name| ((*name).to_owned(), 1)).collect()
        }

        #[test]
        fn exact_pass_contract_locks_order_and_rejects_partial_native_or_shadow_leaks() {
            for mode in [
                LightingMode::RadianceField,
                LightingMode::Unlit,
                LightingMode::DirectAndIbl,
                LightingMode::MeshToGaussian,
                LightingMode::GaussianToMesh,
            ] {
                assert!(validate_pass_contract(mode, &timed(expected_pass_contract(mode))).is_ok());
            }

            let mut partial_native = timed(expected_pass_contract(LightingMode::RadianceField));
            partial_native.insert(3, ("GS_Surface".into(), 1));
            assert!(validate_pass_contract(LightingMode::RadianceField, &partial_native).is_err());

            let mut reordered = timed(expected_pass_contract(LightingMode::GaussianToMesh));
            reordered.swap(1, 2);
            assert!(validate_pass_contract(LightingMode::GaussianToMesh, &reordered).is_err());

            let mut shadow_leak = timed(expected_pass_contract(LightingMode::DirectAndIbl));
            shadow_leak.insert(2, ("GS_Shadow_Projection".into(), 1));
            assert!(validate_pass_contract(LightingMode::DirectAndIbl, &shadow_leak).is_err());
        }

        #[test]
        fn resource_contract_closes_rf_allocation_and_native_shadow_presence() {
            let rf = BASE_GAUSSIAN_RESOURCES.to_vec();
            assert!(validate_resource_contract(LightingMode::RadianceField, &rf).is_ok());
            let mut native_leak = rf.clone();
            native_leak.push("GS_Surface_Attributes");
            assert!(validate_resource_contract(LightingMode::RadianceField, &native_leak).is_err());

            let mut native = rf.clone();
            native.extend(NATIVE_GAUSSIAN_RESOURCES);
            assert!(validate_resource_contract(LightingMode::DirectAndIbl, &native).is_ok());
            assert!(
                validate_resource_contract(
                    LightingMode::DirectAndIbl,
                    &[native.as_slice(), &["GS_Unexpected_Allocation"],].concat()
                )
                .is_err()
            );

            let mut mesh_to_gaussian = native.clone();
            mesh_to_gaussian.extend(MESH_SHADOW_RESOURCES);
            assert!(
                validate_resource_contract(LightingMode::MeshToGaussian, &mesh_to_gaussian).is_ok()
            );

            native.extend(GAUSSIAN_SHADOW_RESOURCES);
            native.extend(MESH_SHADOW_RESOURCES);
            native.extend(GAUSSIAN_SHADOW_OUTPUT_RESOURCES);
            assert!(validate_resource_contract(LightingMode::GaussianToMesh, &native).is_ok());

            let mut retired_sort_resource = native;
            retired_sort_resource.push("GS_Shadow_Sort_Indices_A");
            assert!(
                validate_resource_contract(LightingMode::GaussianToMesh, &retired_sort_resource)
                    .is_err()
            );
        }

        #[test]
        fn candidate_source_scope_is_canonical_sorted_and_complete() {
            let (hash, files) = candidate_source_identity();
            assert_eq!(hash.len(), 64);
            for required in ["Cargo.toml", "Cargo.lock", "examples/gaussian_lighting.rs"] {
                assert!(files.iter().any(|path| path == required));
            }
            assert!(files.windows(2).all(|pair| pair[0] < pair[1]));
        }

        #[test]
        fn absolute_pass_budget_ignores_unrelated_engine_passes() {
            let mode = LightingMode::RadianceField;
            let mut passes = Map::new();
            for name in expected_pass_contract(mode) {
                passes.insert((*name).into(), json!({ "p95_ns": 1_u64 }));
            }
            passes.insert(
                "Unrelated_Engine_Pass".into(),
                json!({ "p95_ns": 75_000_001_u64 }),
            );
            let summary = json!({
                "total_p95_ns": 2_u64,
                "passes": passes,
            });
            assert!(absolute_budget_passed(mode, &summary));
            assert_eq!(max_expected_pass_p95_ns(mode, &summary), Some(1));

            let missing = json!({
                "total_p95_ns": 2_u64,
                "passes": {},
            });
            assert!(!absolute_budget_passed(mode, &missing));
        }

        #[test]
        fn nearest_rank_percentile_is_integer_defined_and_rejects_empty_input() {
            let values = (1_u64..=120).collect::<Vec<_>>();
            assert_eq!(nearest_rank_percentile(&values, 50, 100).unwrap(), 60);
            assert_eq!(nearest_rank_percentile(&values, 95, 100).unwrap(), 114);
            assert!(nearest_rank_percentile(&[], 95, 100).is_err());
            assert!(nearest_rank_percentile(&values, 101, 100).is_err());
        }
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    if performance_probe::is_enabled() {
        return performance_probe::run();
    }

    App::new()
        .with_title("Myth Engine — 3DGS Native Lighting")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianLightingDemo>()
}
