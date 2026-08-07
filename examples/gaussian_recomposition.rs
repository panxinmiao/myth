//! [gallery]
//! name = "3DGS Reality Recomposition"
//! category = "Gaussian Splatting"
//! description = "A cinematic Gaussian reconstruction that flows into dynamic relighting, hybrid mesh occlusion, and click-driven reveal pulses."
//! instructions = "R replay · Space pause · L relighting A/B · C cinematic camera · H HUD · Click a visible Gaussian surface after the intro."
//! order = 550
//! features = ["3dgs"]
//!

#![allow(clippy::doc_link_with_quotes)]

use std::any::Any;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use half::f16;
use myth::prelude::*;
use myth::resources::{
    GaussianAppearanceEncoding, GaussianAsset, GaussianAssetSettings, GaussianPackedV1Page,
    GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding, GaussianPageId, GaussianShTable,
    GaussianSourceBasis, Input, MouseButton,
};
use myth::scene::GaussianRelightingProxy;
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

const SH_C0: f32 = 0.282_094_8;
const TORUS_U_SEGMENTS: u32 = 220;
const TORUS_V_SEGMENTS: u32 = 44;
const SPHERE_SAMPLES: u32 = 8_000;
const GATE_SEGMENTS: u32 = 36;

const REVEAL_END_SECONDS: f32 = 5.5;
const RELIGHT_START_SECONDS: f32 = 6.15;
const RELIGHT_END_SECONDS: f32 = 9.65;
const HYBRID_END_SECONDS: f32 = 13.65;
const CINEMATIC_END_SECONDS: f32 = 16.65;
const PULSE_DURATION_SECONDS: f32 = 3.5;
const CINEMATIC_FOCUS_PHASE: f32 = 0.82;
const CINEMATIC_REVEAL_RADIUS: f32 = 2.05;
const CLICK_REVEAL_RADIUS: f32 = 4.25;
const REVEAL_EFFECT_RADIUS: f32 = 1.70;
const CLICK_DRAG_THRESHOLD: f32 = 5.0;

fn smoothstep01(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    value * value * (3.0 - 2.0 * value)
}

fn phase_progress(elapsed: f32, start: f32, end: f32) -> f32 {
    smoothstep01((elapsed - start) / (end - start))
}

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
    scene.set_name(proxy_root, "Reality Recomposition relighting proxy");
    scene.add_mesh_to_parent(Mesh::new(geometries.torus_large, material), proxy_root);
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

fn build_hybrid_stage(scene: &mut Scene, assets: &AssetServer) -> NodeHandle {
    let box_geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
    let floor_material = assets
        .materials
        .add(PhysicalMaterial::new(Vec4::new(0.025, 0.032, 0.055, 1.0)).with_roughness(0.78));
    let cyan = assets.materials.add(
        PhysicalMaterial::new(Vec4::new(0.025, 0.20, 0.30, 1.0))
            .with_emissive(Vec3::new(0.10, 0.86, 1.0), 4.4)
            .with_metalness(0.35)
            .with_roughness(0.16),
    );
    let magenta = assets.materials.add(
        PhysicalMaterial::new(Vec4::new(0.28, 0.025, 0.20, 1.0))
            .with_emissive(Vec3::new(1.0, 0.12, 0.64), 4.0)
            .with_metalness(0.35)
            .with_roughness(0.16),
    );

    let floor = scene.add_mesh(Mesh::new(box_geometry, floor_material));
    scene
        .edit_node(floor)
        .set_position(0.0, -1.66, 0.0)
        .set_scale_xyz(8.0, 0.08, 8.0);

    let root = scene.add_node(Node::new());
    scene.set_name(root, "Hybrid emissive gate");
    let radius = 2.16;
    let segment_length = radius * TAU / GATE_SEGMENTS as f32 * 0.82;
    for index in 0..GATE_SEGMENTS {
        let angle = index as f32 / GATE_SEGMENTS as f32 * TAU;
        let material = if index.is_multiple_of(2) {
            cyan
        } else {
            magenta
        };
        let segment = scene.add_mesh_to_parent(Mesh::new(box_geometry, material), root);
        scene
            .edit_node(segment)
            .set_position(radius * angle.cos(), radius * angle.sin(), 0.0)
            .set_rotation_euler(0.0, 0.0, angle + PI * 0.5)
            .set_scale_xyz(segment_length, 0.055, 0.12);
        if let Some(mesh) = scene.mesh_mut(segment) {
            mesh.cast_shadows = true;
            mesh.receive_shadows = true;
        }
    }
    scene
        .edit_node(root)
        .set_position(0.0, 0.10, 0.0)
        .set_rotation_euler(0.08, 0.38, 0.0)
        .set_scale(0.001)
        .set_visible(false);
    root
}

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
}

fn overlay_frame(context: &egui::Context) -> egui::Frame {
    egui::Frame::window(&context.global_style())
        .inner_margin(14)
        .corner_radius(10)
        .fill(egui::Color32::from_rgba_unmultiplied(5, 9, 19, 224))
        .stroke(egui::Stroke::new(
            1.0_f32,
            egui::Color32::from_rgba_unmultiplied(94, 205, 255, 88),
        ))
}

#[derive(Debug, Clone, Copy)]
enum ShowcasePhase {
    PrimingBaseline,
    PrimingReveal { baseline_frame: u64 },
    Cinematic { elapsed: f32 },
    Complete,
    Pulse { elapsed: f32 },
}

impl ShowcasePhase {
    fn label(self) -> &'static str {
        match self {
            Self::PrimingBaseline | Self::PrimingReveal { .. } => "PRIMING GPU PIPELINES",
            Self::Cinematic { elapsed } if elapsed < REVEAL_END_SECONDS => "RECONSTRUCTION",
            Self::Cinematic { elapsed } if elapsed < RELIGHT_START_SECONDS => "ORIGINAL CAPTURE",
            Self::Cinematic { elapsed } if elapsed < RELIGHT_END_SECONDS => "RELIGHTING",
            Self::Cinematic { elapsed } if elapsed < HYBRID_END_SECONDS => "HYBRID REALITY",
            Self::Cinematic { .. } => "HERO FRAME",
            Self::Complete => "INTERACTIVE",
            Self::Pulse { .. } => "LOCAL RECOMPOSITION",
        }
    }

    fn progress(self) -> f32 {
        match self {
            Self::PrimingBaseline | Self::PrimingReveal { .. } => 0.0,
            Self::Cinematic { elapsed } => (elapsed / CINEMATIC_END_SECONDS).clamp(0.0, 1.0),
            Self::Complete => 1.0,
            Self::Pulse { elapsed } => (elapsed / PULSE_DURATION_SECONDS).clamp(0.0, 1.0),
        }
    }

    fn accepts_visual_pick(self) -> bool {
        matches!(self, Self::Complete | Self::Pulse { .. })
    }
}

#[derive(Clone, Copy)]
enum Toggle {
    Enabled,
    Disabled,
}

impl Toggle {
    fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }

    fn enable(&mut self) {
        *self = Self::Enabled;
    }

    fn disable(&mut self) {
        *self = Self::Disabled;
    }

    fn toggle(&mut self) {
        *self = match self {
            Self::Enabled => Self::Disabled,
            Self::Disabled => Self::Enabled,
        };
    }
}

struct RealityRecompositionDemo {
    ui_pass: UiPass,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    phase: ShowcasePhase,
    cloud: NodeHandle,
    gate: NodeHandle,
    directional_light: NodeHandle,
    point_lights: [NodeHandle; 2],
    environment: TextureHandle,
    camera_target: Vec3,
    camera_home: Vec3,
    reveal_center: Vec3,
    motion_time: f32,
    timeline_running: Toggle,
    relighting_enabled: Toggle,
    cinematic_camera: Toggle,
    show_hud: bool,
    replay_requested: bool,
    click_origin: Option<Vec2>,
    click_motion: f32,
    visual_pick_request: Option<VisualPickRequestId>,
    pick_feedback: Option<String>,
    splat_count: usize,
}

impl RealityRecompositionDemo {
    fn apply_reveal(
        scene: &mut Scene,
        cloud: NodeHandle,
        center: Vec3,
        end_radius: f32,
        progress: f32,
        tint: Vec3,
        tint_strength: f32,
    ) {
        let mut reveal = GaussianRadialReveal::new(center, end_radius)
            .expect("the procedural reveal bounds must be valid");
        reveal
            .set_progress(progress.clamp(0.0, 1.0))
            .expect("reveal progress is clamped");
        reveal
            .set_band_width(REVEAL_EFFECT_RADIUS * 0.045)
            .expect("the reveal band is positive");
        reveal
            .set_lift_height(REVEAL_EFFECT_RADIUS * 0.022)
            .expect("the reveal lift is non-negative");
        reveal
            .set_dot_scale(0.035)
            .expect("the reveal dot scale is normalized");
        reveal
            .set_oscillation(REVEAL_EFFECT_RADIUS * 0.008)
            .expect("the reveal oscillation is non-negative");
        reveal
            .set_tint(tint)
            .expect("the reveal tint must be finite");
        reveal
            .set_tint_strength(tint_strength)
            .expect("the reveal tint strength is normalized");
        scene.set_gaussian_presentation(
            cloud,
            GaussianPresentation::new(GaussianReveal::Radial(reveal)),
        );
    }

    fn cinematic_reveal_progress(elapsed: f32) -> f32 {
        let progress = (elapsed / REVEAL_END_SECONDS).clamp(0.0, 1.0);
        let focus_fraction = REVEAL_EFFECT_RADIUS / CINEMATIC_REVEAL_RADIUS;
        if progress <= CINEMATIC_FOCUS_PHASE {
            focus_fraction * (progress / CINEMATIC_FOCUS_PHASE)
        } else {
            let tail = (progress - CINEMATIC_FOCUS_PHASE) / (1.0 - CINEMATIC_FOCUS_PHASE);
            focus_fraction + (1.0 - focus_fraction) * smoothstep01(tail)
        }
    }

    fn start_cinematic(&mut self, scene: &mut Scene) {
        self.phase = ShowcasePhase::Cinematic { elapsed: 0.0 };
        self.reveal_center = Vec3::ZERO;
        self.motion_time = 0.0;
        self.timeline_running.enable();
        self.cinematic_camera.enable();
        self.pick_feedback = None;
        Self::apply_reveal(
            scene,
            self.cloud,
            self.reveal_center,
            CINEMATIC_REVEAL_RADIUS,
            0.0,
            Vec3::new(0.22, 0.72, 1.35),
            0.32,
        );
        scene
            .edit_node(self.gate)
            .set_visible(false)
            .set_scale(0.001);
    }

    fn start_pulse(&mut self, scene: &mut Scene, center: Vec3) {
        self.phase = ShowcasePhase::Pulse { elapsed: 0.0 };
        self.reveal_center = center;
        self.timeline_running.enable();
        Self::apply_reveal(
            scene,
            self.cloud,
            center,
            CLICK_REVEAL_RADIUS,
            0.0,
            Vec3::new(0.30, 0.90, 1.45),
            0.42,
        );
    }

    fn collect_scene_click(&mut self, input: &Input, enabled: bool) -> Option<Vec2> {
        if !enabled {
            self.click_origin = None;
            self.click_motion = 0.0;
            return None;
        }
        if let Some(tap) = input.touch_tap() {
            self.click_origin = None;
            self.click_motion = 0.0;
            return (tap.max_travel() <= CLICK_DRAG_THRESHOLD).then_some(tap.position());
        }
        if input.touch_mouse_changed_this_frame() {
            self.click_origin = None;
            self.click_motion = 0.0;
            return None;
        }
        let mouse_position = input.mouse_position();
        if input.get_mouse_button_down(MouseButton::Left) {
            self.click_origin = Some(mouse_position);
            self.click_motion = 0.0;
        }
        if let Some(origin) = self.click_origin
            && input.get_mouse_button(MouseButton::Left)
        {
            self.click_motion = self.click_motion.max(mouse_position.distance(origin));
        }
        if input.get_mouse_button_up(MouseButton::Left)
            && !input.get_mouse_button(MouseButton::Left)
        {
            let origin = self.click_origin.take();
            self.click_motion = self.click_motion.max(input.mouse_delta().length());
            let is_click = origin.is_some() && self.click_motion <= CLICK_DRAG_THRESHOLD;
            self.click_motion = 0.0;
            return is_click.then_some(mouse_position);
        }
        None
    }

    fn request_visual_pick(&mut self, engine: &Engine, pixel: Vec2) {
        if let Some(request) = self.visual_pick_request.take() {
            let _ = engine.cancel_visual_pick(request);
        }
        let extent = Vec2::new(engine.size().0 as f32, engine.size().1 as f32);
        if !pixel.is_finite()
            || pixel.x < 0.0
            || pixel.y < 0.0
            || pixel.x >= extent.x
            || pixel.y >= extent.y
        {
            self.pick_feedback = Some("The click fell outside the render target.".to_string());
            return;
        }
        match engine.request_visual_pick(pixel.floor().as_uvec2(), VisualPickOptions::default()) {
            Ok(request) => {
                self.visual_pick_request = Some(request);
                self.pick_feedback = Some("Sampling the visible Gaussian surface…".to_string());
            }
            Err(error) => {
                self.pick_feedback = Some(format!("Visual selection could not start: {error}."));
            }
        }
    }

    fn poll_visual_pick(&mut self, engine: &Engine) -> Option<Vec3> {
        let request = self.visual_pick_request?;
        match engine.try_resolve_visual_pick(request) {
            Ok(VisualPickStatus::Ready(result)) => {
                self.visual_pick_request = None;
                match result.hit {
                    Some(hit) if hit.domain == SceneHitDomain::Gaussian => {
                        self.pick_feedback = Some(
                            "Surface acquired — recomposing from the selected point.".to_string(),
                        );
                        Some(hit.world_position)
                    }
                    _ => {
                        self.pick_feedback =
                            Some("The click missed the visible Gaussian layer.".to_string());
                        None
                    }
                }
            }
            Ok(_) => None,
            Err(error) => {
                self.visual_pick_request = None;
                self.pick_feedback = Some(format!("Visual selection failed: {error}."));
                None
            }
        }
    }

    fn update_phase(
        &mut self,
        scene: &mut Scene,
        workset: Option<GaussianWorksetStats>,
        environment_ready: bool,
        dt: f32,
    ) {
        match self.phase {
            ShowcasePhase::PrimingBaseline => {
                if !environment_ready {
                    return;
                }
                let Some(workset) = workset.filter(|stats| stats.selected_splats() > 0) else {
                    return;
                };
                Self::apply_reveal(
                    scene,
                    self.cloud,
                    Vec3::ZERO,
                    CINEMATIC_REVEAL_RADIUS,
                    1.0,
                    Vec3::new(0.22, 0.72, 1.35),
                    0.32,
                );
                self.phase = ShowcasePhase::PrimingReveal {
                    baseline_frame: workset.submitted_frame(),
                };
            }
            ShowcasePhase::PrimingReveal { baseline_frame } => {
                if workset.is_some_and(|stats| {
                    stats.submitted_frame() > baseline_frame && stats.selected_splats() > 0
                }) {
                    self.start_cinematic(scene);
                }
            }
            ShowcasePhase::Cinematic { elapsed } => {
                if !self.timeline_running.is_enabled() {
                    return;
                }
                let elapsed = (elapsed + dt).min(CINEMATIC_END_SECONDS);
                if elapsed < REVEAL_END_SECONDS {
                    Self::apply_reveal(
                        scene,
                        self.cloud,
                        Vec3::ZERO,
                        CINEMATIC_REVEAL_RADIUS,
                        Self::cinematic_reveal_progress(elapsed),
                        Vec3::new(0.22, 0.72, 1.35),
                        0.32,
                    );
                } else {
                    scene.set_gaussian_presentation(self.cloud, GaussianPresentation::default());
                }
                self.phase = if elapsed >= CINEMATIC_END_SECONDS {
                    ShowcasePhase::Complete
                } else {
                    ShowcasePhase::Cinematic { elapsed }
                };
            }
            ShowcasePhase::Pulse { elapsed } => {
                if !self.timeline_running.is_enabled() {
                    return;
                }
                let elapsed = (elapsed + dt).min(PULSE_DURATION_SECONDS);
                Self::apply_reveal(
                    scene,
                    self.cloud,
                    self.reveal_center,
                    CLICK_REVEAL_RADIUS,
                    smoothstep01(elapsed / PULSE_DURATION_SECONDS),
                    Vec3::new(0.30, 0.90, 1.45),
                    0.42,
                );
                self.phase = if elapsed >= PULSE_DURATION_SECONDS {
                    scene.set_gaussian_presentation(self.cloud, GaussianPresentation::default());
                    ShowcasePhase::Complete
                } else {
                    ShowcasePhase::Pulse { elapsed }
                };
            }
            ShowcasePhase::Complete => {}
        }
    }

    fn update_lighting_and_gate(&mut self, scene: &mut Scene) {
        let (blend, brightness, background, sun_intensity, point_intensity, gate_progress) =
            match self.phase {
                ShowcasePhase::PrimingBaseline | ShowcasePhase::PrimingReveal { .. } => {
                    (0.05, 1.0, 1.0, 0.65, 0.8, 0.0)
                }
                ShowcasePhase::Cinematic { elapsed } if elapsed < REVEAL_END_SECONDS => {
                    let reveal = smoothstep01(elapsed / REVEAL_END_SECONDS);
                    (0.0, 1.0, 1.0, 0.65 + reveal * 0.55, 0.8 + reveal * 1.0, 0.0)
                }
                ShowcasePhase::Cinematic { elapsed } if elapsed < RELIGHT_START_SECONDS => {
                    (0.0, 1.0, 1.0, 1.2, 1.8, 0.0)
                }
                ShowcasePhase::Cinematic { elapsed } => {
                    let light_up =
                        phase_progress(elapsed, RELIGHT_START_SECONDS, RELIGHT_END_SECONDS);
                    let gate = phase_progress(elapsed, RELIGHT_END_SECONDS, HYBRID_END_SECONDS);
                    (
                        light_up * 0.9,
                        1.0 + light_up,
                        1.0 - light_up * 0.55,
                        1.2 + light_up * 1.2,
                        1.8 + light_up * 5.2,
                        gate,
                    )
                }
                ShowcasePhase::Complete | ShowcasePhase::Pulse { .. } => {
                    (0.9, 2.0, 0.45, 2.4, 7.0, 1.0)
                }
            };
        let effective_blend = if self.relighting_enabled.is_enabled() {
            blend
        } else {
            0.0
        };
        scene.edit_gaussian_relighting_settings(|settings| {
            settings.set_enabled(true);
            settings
                .set_blend(effective_blend)
                .expect("timeline blend is constrained");
            settings
                .set_brightness(brightness)
                .expect("timeline brightness is constrained");
            settings
                .set_background(background)
                .expect("timeline background is constrained");
            settings
                .set_texture_scale(0.75)
                .expect("timeline texture scale is constrained");
        });
        if let Some(sun) = scene.light_mut(self.directional_light) {
            sun.intensity = sun_intensity;
            sun.cast_shadows = true;
        }

        let orbit = self.motion_time * 0.52;
        let warm_position = Vec3::new(
            2.72 * orbit.cos(),
            1.15 + 0.42 * (orbit * 1.7).sin(),
            2.72 * orbit.sin(),
        ) + self.camera_target;
        let cool_phase = orbit + PI;
        let cool_position = Vec3::new(
            2.36 * cool_phase.cos(),
            -0.05 + 0.54 * (cool_phase * 1.35).sin(),
            2.36 * cool_phase.sin(),
        ) + self.camera_target;
        for (handle, position, intensity) in [
            (self.point_lights[0], warm_position, point_intensity),
            (self.point_lights[1], cool_position, point_intensity * 0.82),
        ] {
            let _ = scene.edit_light_bundle(handle, |transform, light| {
                transform.position = position;
                light.intensity = intensity;
            });
        }

        if gate_progress > 0.0 {
            let scale = 0.001 + gate_progress * 0.999;
            scene
                .edit_node(self.gate)
                .set_visible(true)
                .set_position(0.0, 0.10, 0.0)
                .set_scale(scale)
                .set_rotation(
                    Quat::from_rotation_x(0.08 + 0.10 * gate_progress)
                        * Quat::from_rotation_y(0.38 + self.motion_time * 0.10)
                        * Quat::from_rotation_z(self.motion_time * 0.035),
                );
        } else {
            scene
                .edit_node(self.gate)
                .set_visible(false)
                .set_scale(0.001);
        }
    }

    fn update_camera(&mut self, scene: &mut Scene, input: &Input, dt: f32) {
        let interacting = input.get_mouse_button(MouseButton::Left)
            || input.get_mouse_button(MouseButton::Right)
            || input.scroll_delta().length_squared() > 0.0;
        if interacting {
            self.cinematic_camera.disable();
        }
        let phase = self.phase;
        let cinematic_camera = self.cinematic_camera.is_enabled();
        let camera_target = self.camera_target;
        let camera_home = self.camera_home;
        let _ = scene.edit_main_camera_bundle(|transform, camera| {
            if cinematic_camera {
                let elapsed = match phase {
                    ShowcasePhase::Cinematic { elapsed } => elapsed,
                    ShowcasePhase::Complete | ShowcasePhase::Pulse { .. } => CINEMATIC_END_SECONDS,
                    ShowcasePhase::PrimingBaseline | ShowcasePhase::PrimingReveal { .. } => 0.0,
                };
                let progress = smoothstep01(elapsed / CINEMATIC_END_SECONDS);
                let distance = 6.18 - progress * 1.12;
                let angle = 0.67 + elapsed * 0.027;
                let height = 2.48 - progress * 0.48 + (elapsed * 0.35).sin() * 0.06;
                let position = camera_target
                    + Vec3::new(angle.sin() * distance, height, angle.cos() * distance);
                transform.position = position;
                transform.look_at(camera_target, Vec3::Y);
                self.controls.set_position(position);
                self.controls.set_target(camera_target);
            } else {
                self.controls.update(transform, input, camera.fov(), dt);
            }
            if matches!(
                phase,
                ShowcasePhase::PrimingBaseline | ShowcasePhase::PrimingReveal { .. }
            ) {
                transform.position = camera_home;
                transform.look_at(camera_target, Vec3::Y);
                self.controls.set_position(camera_home);
                self.controls.set_target(camera_target);
            }
        });
    }

    fn render_ui(&mut self, context: &egui::Context) {
        let black_alpha = match self.phase {
            ShowcasePhase::PrimingBaseline | ShowcasePhase::PrimingReveal { .. } => 255,
            ShowcasePhase::Cinematic { elapsed } if elapsed < 0.75 => {
                ((1.0 - smoothstep01(elapsed / 0.75)) * 255.0) as u8
            }
            _ => 0,
        };
        if black_alpha > 0 {
            let painter = context.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("recomposition_blackout"),
            ));
            painter.rect_filled(
                context.content_rect(),
                0.0,
                egui::Color32::from_black_alpha(black_alpha),
            );
        }
        if !self.show_hud {
            return;
        }

        egui::Window::new("Reality Recomposition")
            .title_bar(false)
            .frame(overlay_frame(context))
            .resizable(false)
            .collapsible(false)
            .movable(false)
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(20.0, 20.0))
            .default_width(390.0)
            .show(context, |ui| {
                ui.heading("REALITY RECOMPOSITION");
                ui.label(
                    egui::RichText::new("Gaussian reveal · proxy relighting · hybrid depth")
                        .color(egui::Color32::from_rgb(106, 215, 255)),
                );
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(self.phase.label())
                            .strong()
                            .color(egui::Color32::from_rgb(124, 235, 194)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(format!("{:.1} FPS", self.fps_counter.current_fps));
                    });
                });
                ui.add(
                    egui::ProgressBar::new(self.phase.progress())
                        .animate(matches!(
                            self.phase,
                            ShowcasePhase::PrimingBaseline | ShowcasePhase::PrimingReveal { .. }
                        ))
                        .show_percentage(),
                );
                ui.small(format!("{} procedural Gaussian splats", self.splat_count));
                if let Some(feedback) = &self.pick_feedback {
                    ui.small(feedback);
                } else if matches!(self.phase, ShowcasePhase::Complete) {
                    ui.small("Click a visible Gaussian surface to recompose from that point.");
                }
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("↻ Replay  R").clicked() {
                        self.replay_requested = true;
                    }
                    let pause_label = if self.timeline_running.is_enabled() {
                        "Pause"
                    } else {
                        "Resume"
                    };
                    if ui.button(pause_label).clicked() {
                        self.timeline_running.toggle();
                    }
                });
                ui.small("L relighting A/B · C cinematic camera · H hide HUD");
            });
    }
}

impl AppHandler for RealityRecompositionDemo {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let wgpu_ctx = engine
            .renderer
            .wgpu_ctx()
            .expect("renderer must be initialized before the recomposition example");
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the recomposition example requires the winit backend");
        let mut ui_pass = UiPass::new(&wgpu_ctx.device, wgpu_ctx.surface_view_format, winit_window);
        let (width, height) = engine.size();
        ui_pass.resize(width, height, render_pixels_per_point(engine, window));

        let gaussian = build_gaussian_sculpture();
        let splat_count = gaussian.num_points();
        let asset_handle = engine.assets.gaussian_assets.add(gaussian);
        let proxy_geometries = build_procedural_proxy_geometries(&engine.assets);
        let proxy_material = engine
            .assets
            .materials
            .add(Material::from(PhysicalMaterial::new(Vec4::new(
                0.5, 0.5, 0.5, 1.0,
            ))));
        let environment = engine
            .assets
            .load_hdr_texture(format!("{ASSET_PATH}envs/blouberg_sunrise_2_1k.hdr"));

        let scene = engine.scene_manager.create_active();
        scene.background.set_mode(BackgroundMode::gradient(
            Vec4::new(0.018, 0.032, 0.074, 1.0),
            Vec4::new(0.002, 0.004, 0.012, 1.0),
        ));
        scene.environment.set_env_map(Some(environment));
        scene.environment.set_intensity(0.42);
        scene.environment.set_ambient_light(Vec3::splat(0.008));
        scene.tone_mapping.set_exposure(1.08);
        scene.bloom.set_enabled(true);
        scene.bloom.set_strength(0.085);
        scene.bloom.set_radius(0.007);
        scene.bloom.set_karis_average(true);

        let cloud = scene.add_gaussian_asset("recomposition_gaussian", asset_handle);
        install_procedural_proxy(scene, proxy_geometries, proxy_material);
        let gate = build_hybrid_stage(scene, &engine.assets);

        scene.edit_gaussian_relighting_settings(|settings| {
            settings.set_enabled(true);
            settings
                .set_blend(0.05)
                .expect("the priming blend is valid");
            settings
                .set_brightness(1.0)
                .expect("the priming brightness is valid");
            settings
                .set_background(1.0)
                .expect("the priming background is valid");
            settings
                .set_texture_scale(0.75)
                .expect("the relighting texture scale is valid");
        });

        let mut sun = Light::new_directional(Vec3::new(1.0, 0.90, 0.76), 0.65);
        sun.cast_shadows = true;
        if let Some(shadow) = &mut sun.shadow {
            shadow.map_size = 2048;
            shadow.max_shadow_distance = 30.0;
            shadow.normal_bias = 0.015;
        }
        let directional_light = scene.add_light(sun);
        scene
            .edit_node(directional_light)
            .set_rotation_euler(-0.75, 0.58, 0.18);
        let warm = scene.add_light(Light::new_point(Vec3::new(1.0, 0.22, 0.055), 0.8, 7.5));
        let cool = scene.add_light(Light::new_point(Vec3::new(0.055, 0.32, 1.0), 0.66, 7.5));

        let camera_target = Vec3::new(0.0, 0.12, 0.0);
        let camera_home = camera_target + Vec3::new(3.84, 2.48, 4.82);
        let camera = scene.add_camera(Camera::new_perspective(48.0, 16.0 / 9.0, 0.05));
        scene
            .edit_node(camera)
            .set_position_vec(camera_home)
            .look_at(camera_target);
        scene.active_camera = Some(camera);
        let mut controls = OrbitControls::new(camera_home, camera_target);
        controls.min_distance = 2.8;
        controls.max_distance = 12.0;

        Self {
            ui_pass,
            controls,
            fps_counter: FpsCounter::new(),
            phase: ShowcasePhase::PrimingBaseline,
            cloud,
            gate,
            directional_light,
            point_lights: [warm, cool],
            environment,
            camera_target,
            camera_home,
            reveal_center: Vec3::ZERO,
            motion_time: 0.0,
            timeline_running: Toggle::Enabled,
            relighting_enabled: Toggle::Enabled,
            cinematic_camera: Toggle::Enabled,
            show_hud: true,
            replay_requested: false,
            click_origin: None,
            click_motion: 0.0,
            visual_pick_request: None,
            pick_feedback: None,
            splat_count,
        }
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the recomposition example requires the winit backend");
        if let WindowEvent::Resized(_) = event {
            let (width, height) = engine.size();
            self.ui_pass
                .resize(width, height, render_pixels_per_point(engine, window));
        }
        self.ui_pass.handle_input(winit_window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        if engine.input.get_key_down(myth::resources::Key::Space) {
            self.timeline_running.toggle();
        }
        if engine.input.get_key_down(myth::resources::Key::L) {
            self.relighting_enabled.toggle();
        }
        if engine.input.get_key_down(myth::resources::Key::C) {
            self.cinematic_camera.toggle();
        }
        if engine.input.get_key_down(myth::resources::Key::H) {
            self.show_hud = !self.show_hud;
        }
        let replay = engine.input.get_key_down(myth::resources::Key::R)
            || std::mem::take(&mut self.replay_requested);
        if replay && let Some(request) = self.visual_pick_request.take() {
            let _ = engine.cancel_visual_pick(request);
        }

        let picked_center = self.poll_visual_pick(engine);
        let ui_wants_pointer = self.ui_pass.context().egui_wants_pointer_input();
        let click = self.collect_scene_click(
            &engine.input,
            self.phase.accepts_visual_pick()
                && !ui_wants_pointer
                && engine.input.is_focused()
                && !engine.input.focus_lost_this_frame(),
        );
        if let Some(pixel) = click {
            self.request_visual_pick(engine, pixel);
        }

        let workset = engine.renderer.gaussian_workset_stats();
        let environment_ready = engine.assets.textures.is_loaded(self.environment);
        let dt = frame.dt.clamp(0.0, 1.0 / 15.0);
        if self.timeline_running.is_enabled() {
            self.motion_time += dt;
        }
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        if replay {
            self.start_cinematic(scene);
        } else if let Some(center) = picked_center {
            self.start_pulse(scene, center);
        }
        self.update_phase(scene, workset, environment_ready, dt);
        self.update_lighting_and_gate(scene);
        self.update_camera(scene, &engine.input, dt);

        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("the recomposition example requires the winit backend");
        let ui_frame = self.ui_pass.begin_frame(winit_window);
        let ((), output) = ui_frame.run(|root_ui| self.render_ui(root_ui.ctx()));
        self.ui_pass.end_frame(winit_window, output);

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "3DGS Reality Recomposition · {} · {fps:.1} FPS",
                self.phase.label()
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
                let surface_out = rdg.add_pass("Reality_Recomposition_UI", |builder| {
                    let out = builder.mutate_texture(
                        blackboard.surface_out,
                        "Surface_With_Reality_Recomposition_UI",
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

#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Myth Engine — 3DGS Reality Recomposition")
        .with_settings(RendererSettings {
            vsync: false,
            ..Default::default()
        })
        .run::<RealityRecompositionDemo>()
}
