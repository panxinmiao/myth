//! [gallery]
//! bundle = "egui"
//! name = "Area Light Atelier"
//! category = "Lighting & GI"
//! description = "Three rectangular softboxes illuminate a sculptural material study. Explore LTC highlights, panel dimensions, radiance, and mixed punctual lighting."
//! order = 416
//!
//! Rectangular lights emit from local XY towards -Z. The visible softboxes are
//! separate meshes: their dimensions and transforms follow the light components.
//! Intensity is surface radiance, so a larger panel emits more total light.
//!
//! Native capture: `cargo run --example area_lights -- --capture target/area-lights/atelier.png --time 4`

#[path = "common/area_light_ui.rs"]
mod area_light_ui;

use std::{any::Any, f32::consts::FRAC_PI_2};

use myth::prelude::*;
use myth::render::ClusteredShadingMode;
use myth::resources::input::Key;
use myth::{AssetServer, MaterialHandle};
use myth_egui::{UiPass, UiPassNode, egui};

const CAMERA: Vec3 = Vec3::new(8.2, 5.1, 11.5);
const TARGET: Vec3 = Vec3::new(0.0, 1.55, 0.0);
const COLORS: [Vec3; 3] = [
    Vec3::new(1.0, 0.76, 0.46),
    Vec3::new(0.40, 0.74, 1.0),
    Vec3::new(1.0, 0.96, 0.86),
];

struct Softbox {
    light: NodeHandle,
    face: NodeHandle,
    housing: NodeHandle,
    material: MaterialHandle,
    width: f32,
    height: f32,
    position: Vec3,
}

/// Scene state is independent of the window and can be used by headless captures.
pub struct AtelierScene {
    softboxes: Vec<Softbox>,
    point: NodeHandle,
    spot: NodeHandle,
    metal_material: MaterialHandle,
    last_roughness: f32,
    last_radiance: f32,
    last_area_enabled: bool,
}

#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)] // Independent UI toggles for lighting comparisons.
pub struct AtelierSettings {
    pub width: f32,
    pub height: f32,
    pub radiance: f32,
    pub roughness: f32,
    pub area_enabled: bool,
    pub point_enabled: bool,
    pub spot_enabled: bool,
    pub animate: bool,
    pub clustered: bool,
}

impl Default for AtelierSettings {
    fn default() -> Self {
        Self {
            width: 2.7,
            height: 2.0,
            radiance: 14.0,
            roughness: 0.16,
            area_enabled: true,
            point_enabled: false,
            spot_enabled: false,
            animate: true,
            clustered: true,
        }
    }
}

fn metal(roughness: f32) -> PhysicalMaterial {
    PhysicalMaterial::new(Vec4::new(0.82, 0.88, 0.95, 1.0))
        .with_metalness(1.0)
        .with_roughness(roughness)
}

fn softbox(
    scene: &mut Scene,
    assets: &AssetServer,
    color: Vec3,
    position: Vec3,
    width: f32,
    height: f32,
) -> Softbox {
    let light = scene.add_light(Light::new_rect_area(color, 14.0, width, height, 18.0));
    scene
        .edit_node(light)
        .set_position_vec(position)
        .look_at(TARGET);
    let material = assets
        .materials
        .add(UnlitMaterial::new((color * 14.0).extend(1.0)));
    // Plane geometry faces +Z by default; its rotation makes the emitting face
    // face -Z like the light. The black housing remains visible from behind.
    let face = scene.spawn_plane(1.0, 1.0, material, assets);
    scene.attach(face, light);
    scene
        .edit_node(face)
        .set_rotation(Quat::from_rotation_y(std::f32::consts::PI))
        .set_position(0.0, 0.0, -0.052)
        .set_scale_xyz(width, height, 1.0)
        .set_shadows(false, false);
    let housing = scene.spawn_box(
        1.0,
        1.0,
        0.10,
        PhysicalMaterial::new(Vec4::new(0.035, 0.045, 0.055, 1.0))
            .with_roughness(0.32)
            .with_metalness(0.75),
        assets,
    );
    scene.attach(housing, light);
    scene
        .edit_node(housing)
        .set_scale_xyz(width + 0.10, height + 0.10, 1.0)
        .set_shadows(false, false);
    Softbox {
        light,
        face,
        housing,
        material,
        width,
        height,
        position,
    }
}

pub fn build_scene(engine: &mut Engine) -> AtelierScene {
    let assets = &engine.assets;
    let scene = engine.scene_manager.create_active();
    scene.background.set_mode(BackgroundMode::gradient(
        Vec4::new(0.032, 0.047, 0.069, 1.0),
        Vec4::new(0.005, 0.009, 0.015, 1.0),
    ));
    scene.environment.set_ambient_light(Vec3::splat(0.04));
    scene.tone_mapping.set_exposure(1.0);
    scene.bloom.set_enabled(true);
    scene.bloom.set_strength(0.025);
    scene.bloom.set_radius(0.004);

    let stone = assets.materials.add(
        PhysicalMaterial::new(Vec4::new(0.09, 0.115, 0.15, 1.0))
            .with_metalness(0.25)
            .with_roughness(0.29),
    );
    let porcelain = assets
        .materials
        .add(PhysicalMaterial::new(Vec4::new(0.69, 0.62, 0.50, 1.0)).with_roughness(0.48));
    let metal_material = assets.materials.add(metal(0.16));
    let brass = assets.materials.add(
        PhysicalMaterial::new(Vec4::new(0.75, 0.41, 0.16, 1.0))
            .with_metalness(1.0)
            .with_roughness(0.23),
    );
    let floor = scene.spawn_plane(
        200.0,
        200.0,
        PhysicalMaterial::new(Vec4::new(0.057, 0.073, 0.092, 1.0))
            .with_roughness(0.36)
            .with_metalness(0.15),
        assets,
    );
    scene
        .edit_node(floor)
        .set_rotation(Quat::from_rotation_x(-FRAC_PI_2))
        .set_position(0.0, -0.12, 0.0);

    for (w, h, d, y) in [(7.0, 0.22, 4.7, 0.0), (6.4, 0.18, 4.1, 0.2)] {
        let node = scene.spawn_box(w, h, d, stone, assets);
        scene.edit_node(node).set_position(0.0, y, 0.0);
    }
    for (x, y, radius, mat) in [
        (-1.55, 0.49, 1.05, metal_material),
        (1.23, 0.33, 0.82, porcelain),
    ] {
        let pedestal = scene.spawn_cylinder(radius * 1.2, y, stone, assets);
        scene
            .edit_node(pedestal)
            .set_position(x, 0.30 + y * 0.5, 0.45);
        let sphere = scene.spawn_sphere(radius, mat, assets);
        scene
            .edit_node(sphere)
            .set_position(x, 0.30 + y + radius, 0.45);
    }
    let ring = scene.spawn_torus(0.85, 0.19, brass, assets);
    scene
        .edit_node(ring)
        .set_position(0.68, 2.95, -0.55)
        .set_rotation(Quat::from_rotation_y(-0.30) * Quat::from_rotation_x(0.35));
    let post = scene.spawn_cylinder(0.045, 2.8, brass, assets);
    scene.edit_node(post).set_position(0.68, 1.7, -0.55);
    // The repeated bevel-free metal blades reveal changing reflection widths
    // across a range of surface normals without depending on an environment map.
    for i in 0..7 {
        let fin = scene.spawn_box(0.12, 2.4 + i as f32 * 0.08, 0.7, brass, assets);
        scene
            .edit_node(fin)
            .set_position(-2.0 + i as f32 * 0.60, 1.55, -1.28)
            .set_rotation(Quat::from_rotation_y(-0.40 + i as f32 * 0.12));
    }
    let softboxes = vec![
        softbox(
            scene,
            assets,
            COLORS[0],
            Vec3::new(-4.3, 4.4, 2.7),
            2.7,
            2.0,
        ),
        softbox(
            scene,
            assets,
            COLORS[1],
            Vec3::new(4.0, 3.5, -2.4),
            1.1,
            3.6,
        ),
        softbox(
            scene,
            assets,
            COLORS[2],
            Vec3::new(-0.3, 5.7, -2.9),
            3.6,
            0.75,
        ),
    ];
    let point = scene.add_light(Light::new_point(Vec3::new(1.0, 0.49, 0.20), 0.0, 15.0));
    scene.edit_node(point).set_position(-2.5, 3.5, 3.5);
    let spot = scene.add_light(Light::new_spot(
        Vec3::new(0.40, 0.75, 1.0),
        0.0,
        16.0,
        0.22,
        0.55,
    ));
    scene
        .edit_node(spot)
        .set_position(3.2, 4.8, 3.0)
        .look_at(TARGET);
    let camera = scene.add_camera(Camera::new_perspective(43.0, 16.0 / 9.0, 0.05));
    scene
        .edit_node(camera)
        .set_position_vec(CAMERA)
        .look_at(TARGET);
    scene.active_camera = Some(camera);
    AtelierScene {
        softboxes,
        point,
        spot,
        metal_material,
        last_roughness: 0.16,
        last_radiance: 14.0,
        last_area_enabled: true,
    }
}

impl AtelierScene {
    pub fn update(&mut self, engine: &mut Engine, settings: &AtelierSettings, time: f32) {
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        for (index, panel) in self.softboxes.iter().enumerate() {
            let (width, height) = if index == 0 {
                (settings.width, settings.height)
            } else {
                (panel.width, panel.height)
            };
            if let Some(light) = scene.light_mut(panel.light) {
                light.intensity = if settings.area_enabled {
                    settings.radiance
                } else {
                    0.0
                };
                if let LightKind::RectArea(area) = &mut light.kind {
                    area.width = width;
                    area.height = height;
                }
            }
            let swing = (time * 0.35 + index as f32 * 0.9).sin() * 0.18;
            scene
                .edit_node(panel.light)
                .set_position_vec(panel.position + Vec3::new(swing, 0.0, 0.0))
                .look_at(TARGET);
            scene
                .edit_node(panel.face)
                .set_scale_xyz(width, height, 1.0);
            scene
                .edit_node(panel.housing)
                .set_scale_xyz(width + 0.10, height + 0.10, 1.0);
            if self.last_radiance.to_bits() != settings.radiance.to_bits()
                || self.last_area_enabled != settings.area_enabled
            {
                let visible_radiance = if settings.area_enabled {
                    settings.radiance
                } else {
                    0.015
                };
                if let Some(material) = engine.assets.materials.get(panel.material)
                    && let Some(unlit) = material.as_unlit()
                {
                    unlit.uniforms_mut().color = (COLORS[index] * visible_radiance).extend(1.0);
                }
            }
        }
        self.last_radiance = settings.radiance;
        self.last_area_enabled = settings.area_enabled;
        if let Some(light) = scene.light_mut(self.point) {
            light.intensity = if settings.point_enabled { 30.0 } else { 0.0 };
        }
        if let Some(light) = scene.light_mut(self.spot) {
            light.intensity = if settings.spot_enabled { 50.0 } else { 0.0 };
        }
        if self.last_roughness.to_bits() != settings.roughness.to_bits() {
            if let Some(material) = engine.assets.materials.get(self.metal_material)
                && let Some(physical) = material.as_physical()
            {
                physical.uniforms_mut().roughness = settings.roughness;
            }
            self.last_roughness = settings.roughness;
        }
    }
}

struct AreaLightAtelier {
    ui: UiPass,
    scene: AtelierScene,
    settings: AtelierSettings,
    controls: OrbitControls,
    time: f32,
    show_ui: bool,
}

impl AppHandler for AreaLightAtelier {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let ui = area_light_ui::new_ui(engine, window);
        let scene = build_scene(engine);
        let mut controls = OrbitControls::new(CAMERA, TARGET);
        controls.min_distance = 4.0;
        controls.max_distance = 28.0;
        Self {
            ui,
            scene,
            settings: AtelierSettings::default(),
            controls,
            time: 0.0,
            show_ui: true,
        }
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        area_light_ui::on_event(&mut self.ui, engine, window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        if engine.input.get_key_down(Key::Space) {
            self.settings.animate = !self.settings.animate;
        }
        if engine.input.get_key_down(Key::H) {
            self.show_ui = !self.show_ui;
        }
        let input = self.ui.begin_frame(area_light_ui::winit_window(window));
        let ((), output) = input.run(|root_ui| {
            if self.show_ui {
                area_light_ui::panel(root_ui.ctx(), "Area Light Atelier", |ui| {
                    ui.label("Rectangular emitters / LTC + GGX");
                    ui.separator();
                    ui.add(egui::Slider::new(&mut self.settings.width, 0.15..=4.5).text("Key width"));
                    ui.add(egui::Slider::new(&mut self.settings.height, 0.15..=3.4).text("Key height"));
                    ui.add(egui::Slider::new(&mut self.settings.radiance, 0.0..=15.0).text("Radiance"));
                    ui.add(egui::Slider::new(&mut self.settings.roughness, 0.04..=1.0).text("Metal roughness"));
                    ui.separator();
                    ui.checkbox(&mut self.settings.area_enabled, "Area lights (3 softboxes)");
                    ui.checkbox(&mut self.settings.point_enabled, "Warm point light");
                    ui.checkbox(&mut self.settings.spot_enabled, "Cool spotlight");
                    ui.checkbox(&mut self.settings.clustered, "Clustered lighting");
                    ui.checkbox(&mut self.settings.animate, "Animate softboxes");
                    if ui.button("Reset study").clicked() { self.settings = AtelierSettings::default(); self.time = 0.0; }
                    ui.separator();
                    ui.small("Larger panels emit more total light at the same radiance. Shadows are disabled in this study; explore them in Soft Shadow Gallery.");
                    ui.small("Drag: orbit · Scroll: zoom · H: hide UI");
                });
            }
        });
        self.ui
            .end_frame(area_light_ui::winit_window(window), output);
        if self.settings.animate {
            self.time += frame.dt;
        }
        area_light_ui::apply_clustered(engine, self.settings.clustered);
        self.scene.update(engine, &self.settings, self.time);
        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            let _ = scene.edit_main_camera_bundle(|transform, camera| {
                self.controls
                    .update(transform, &engine.input, camera.fov(), frame.dt);
            });
        }
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        use myth::renderer::graph::core::{GraphBlackboard, HookStage};
        let Some(composer) = engine.compose_frame() else {
            return;
        };
        self.ui
            .resolve_textures(composer.device(), composer.resource_manager());
        let ui = &mut self.ui;
        composer
            .add_custom_pass(HookStage::AfterPostProcess, move |graph, blackboard| {
                let surface_out = graph.add_pass("Area_Atelier_UI", |builder| {
                    let target =
                        builder.mutate_texture(blackboard.surface_out, "Area_Atelier_With_UI");
                    (
                        UiPassNode {
                            pass: ui,
                            target_tex: target,
                        },
                        target,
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
    #[cfg(not(target_arch = "wasm32"))]
    if area_light_ui::capture_if_requested(|engine, time| {
        let mut scene = build_scene(engine);
        let settings = AtelierSettings {
            animate: false,
            ..Default::default()
        };
        scene.update(engine, &settings, time);
        Box::new(|engine| {
            engine.render_active_scene();
        })
    })? {
        return Ok(());
    }
    App::new()
        .with_title("Area Light Atelier")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            clustered_shading: ClusteredShadingMode::ForceOn,
            ..Default::default()
        })
        .run::<AreaLightAtelier>()
}
