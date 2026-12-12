//! [gallery]
//! bundle = "egui"
//! name = "Soft Shadow Gallery"
//! category = "Lighting & GI"
//! description = "A warm rectangular key light traces contact and floating shadows through a sculptural gallery. Compare PCF and PCSS, adjust emitter size, and switch between area, spot, and directional light."
//! order = 418
//!
//! Native capture: `cargo run --example soft_shadows -- --capture target/soft-shadows/gallery.png --time 4`
//! Area shadows are a center-view visibility approximation: the LTC highlight
//! itself is not integrated over the partially occluded rectangle.

#[path = "common/area_light_ui.rs"]
mod area_light_ui;

use std::{any::Any, f32::consts::FRAC_PI_2};

use myth::prelude::*;
use myth::scene::{DirectionalLight, RectAreaLight, ShadowConfig, ShadowFilter, SpotLight};
use myth_egui::{UiPass, UiPassNode, egui};

const CAMERA: Vec3 = Vec3::new(9.5, 9.0, 12.8);
const TARGET: Vec3 = Vec3::new(0.0, 0.5, 0.0);
const KEY_POSITION: Vec3 = Vec3::new(-5.5, 5.5, 4.5);
const KEY_COLOR: Vec3 = Vec3::new(1.0, 0.83, 0.61);

#[derive(Clone, Copy, PartialEq, Eq)]
enum KeyKind {
    Area,
    Spot,
    Directional,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShadowQuality {
    Standard,
    High,
}

#[allow(clippy::struct_excessive_bools)] // Independent controls for visual comparisons.
struct Settings {
    kind: KeyKind,
    filter: ShadowFilter,
    quality: ShadowQuality,
    shadows: bool,
    width: f32,
    height: f32,
    radiance: f32,
    lift: f32,
    clustered: bool,
    accent: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            kind: KeyKind::Area,
            filter: ShadowFilter::Pcss,
            quality: ShadowQuality::High,
            shadows: true,
            width: 1.8,
            height: 1.2,
            radiance: 32.0,
            lift: 1.0,
            clustered: true,
            accent: true,
        }
    }
}

impl Settings {
    fn shadow_config(&self) -> ShadowConfig {
        let resolution_scale = match self.quality {
            ShadowQuality::Standard => 1,
            ShadowQuality::High => 2,
        };
        ShadowConfig {
            map_size: resolution_scale
                * match self.kind {
                    KeyKind::Area => 512,
                    KeyKind::Spot | KeyKind::Directional => 1024,
                },
            filter: self.filter,
            // The stage sits well beyond the camera's tiny near clip. Uniform
            // splits devote the cascades to that useful viewing range, while
            // 48 world units retain coverage when orbiting farther out.
            cascade_count: 4,
            cascade_split_lambda: 0.0,
            max_shadow_distance: 48.0,
            light_radius: self.width * 0.5,
            angular_radius: self.width * 0.018,
            blocker_samples: 16 * resolution_scale,
            filter_samples: 32 * resolution_scale,
            // Preserve the approximate world-space cap across resolutions.
            max_filter_radius: 32.0 * resolution_scale as f32,
            ..ShadowConfig::default()
        }
    }
}

struct ShadowStudy {
    key: NodeHandle,
    panel: NodeHandle,
    housing: NodeHandle,
    accent: NodeHandle,
    floating: Vec<(NodeHandle, Vec3)>,
}

fn build_scene(engine: &mut Engine) -> ShadowStudy {
    let assets = &engine.assets;
    let scene = engine.scene_manager.create_active();
    scene.background.set_mode(BackgroundMode::gradient(
        Vec4::new(0.047, 0.068, 0.092, 1.0),
        Vec4::new(0.011, 0.018, 0.029, 1.0),
    ));
    scene.environment.set_ambient_light(Vec3::splat(0.015));
    scene.tone_mapping.set_exposure(1.05);
    scene.bloom.set_enabled(true);
    scene.bloom.set_strength(0.015);

    let limestone = assets
        .materials
        .add(PhysicalMaterial::new(Vec4::new(0.72, 0.65, 0.53, 1.0)).with_roughness(0.87));
    let porcelain = assets
        .materials
        .add(PhysicalMaterial::new(Vec4::new(0.87, 0.84, 0.74, 1.0)).with_roughness(0.34));
    let indigo = assets.materials.add(
        PhysicalMaterial::new(Vec4::new(0.055, 0.13, 0.20, 1.0))
            .with_metalness(0.35)
            .with_roughness(0.29),
    );
    let brass = assets.materials.add(
        PhysicalMaterial::new(Vec4::new(0.71, 0.37, 0.12, 1.0))
            .with_metalness(0.65)
            .with_roughness(0.28),
    );
    let base = scene.spawn_box(12.0, 0.34, 9.6, indigo, assets);
    scene.edit_node(base).set_position(0.0, -0.25, 0.0);
    let floor = scene.spawn_box(11.75, 0.08, 9.35, limestone, assets);
    scene.edit_node(floor).set_position(0.0, -0.04, 0.0);

    // Four equal slabs climb away from the floor: their shadows separate and
    // soften progressively, while the first keeps a sharp contact edge.
    let mut floating = Vec::new();
    for i in 0..4 {
        let p = Vec3::new(-3.55 + i as f32 * 1.60, 0.14 + i as f32 * 0.52, 1.5);
        let slab = scene.spawn_box(1.10, 0.28, 1.45, porcelain, assets);
        scene
            .edit_node(slab)
            .set_position_vec(p)
            .set_rotation(Quat::from_rotation_y(-0.15));
        if i > 0 {
            floating.push((slab, p));
        }
        let inlay = scene.spawn_box(0.08, 0.007, 1.95, brass, assets);
        scene
            .edit_node(inlay)
            .set_position(p.x - 0.72, 0.006, p.z + 0.20)
            .set_shadows(false, true);
    }

    // A colonnade produces overlapping narrow shadows on the unobstructed
    // floor between the suspended slabs and the rear sculpture.
    for i in 0..7 {
        let height = 1.5 + (i as f32 * 0.65).sin() * 0.45;
        let blade = scene.spawn_box(0.13, height, 0.60, indigo, assets);
        scene
            .edit_node(blade)
            .set_position(-3.5 + i as f32 * 0.70, height * 0.5, -1.55)
            .set_rotation(Quat::from_rotation_y(-0.3));
    }
    let ring = scene.spawn_torus(1.00, 0.19, brass, assets);
    scene
        .edit_node(ring)
        .set_position(2.90, 1.34, -1.78)
        .set_rotation(Quat::from_rotation_y(-0.32) * Quat::from_rotation_x(FRAC_PI_2));
    let ring_base = scene.spawn_cylinder(0.69, 0.28, indigo, assets);
    scene.edit_node(ring_base).set_position(2.90, 0.14, -1.78);
    let sphere = scene.spawn_sphere(0.45, porcelain, assets);
    scene.edit_node(sphere).set_position(4.15, 0.45, 1.60);

    let mut light = Light::new_rect_area(KEY_COLOR, 32.0, 1.8, 1.2, 25.0);
    light.cast_shadows = true;
    light.shadow = Some(Settings::default().shadow_config());
    let key = scene.add_light(light);
    scene
        .edit_node(key)
        .set_position_vec(KEY_POSITION)
        .look_at(Vec3::ZERO);

    // Visible emitter geometry never participates in shadows. A closed
    // softbox housing around the cube-map origin would otherwise occlude it.
    let panel = scene.spawn_plane(
        1.0,
        1.0,
        UnlitMaterial::new((KEY_COLOR * 5.0).extend(1.0)),
        assets,
    );
    scene.attach(panel, key);
    scene
        .edit_node(panel)
        .set_rotation(Quat::from_rotation_y(std::f32::consts::PI))
        .set_position(0.0, 0.0, -0.051)
        .set_scale_xyz(1.8, 1.2, 1.0)
        .set_shadows(false, false);
    let housing = scene.spawn_box(1.0, 1.0, 0.10, indigo, assets);
    scene.attach(housing, key);
    scene
        .edit_node(housing)
        .set_scale_xyz(1.9, 1.3, 1.0)
        .set_shadows(false, false);

    // A low-energy, unshadowed PCF-configured accent coexists with the main
    // light without paying for another shadow map.
    let accent = scene.add_light(Light::new_point(Vec3::new(0.37, 0.62, 1.0), 0.0, 17.0));
    scene.edit_node(accent).set_position(4.0, 4.0, -3.5);
    let mut camera = Camera::new_perspective(43.0, 16.0 / 9.0, 0.1);
    camera.set_far(80.0);
    let camera = scene.add_camera(camera);
    scene
        .edit_node(camera)
        .set_position_vec(CAMERA)
        .look_at(TARGET);
    scene.active_camera = Some(camera);
    ShadowStudy {
        key,
        panel,
        housing,
        accent,
        floating,
    }
}

impl ShadowStudy {
    fn update(&self, engine: &mut Engine, settings: &Settings) {
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };
        if let Some(light) = scene.light_mut(self.key) {
            light.kind = match settings.kind {
                KeyKind::Area => LightKind::RectArea(RectAreaLight {
                    width: settings.width,
                    height: settings.height,
                    range: 25.0,
                }),
                KeyKind::Spot => LightKind::Spot(SpotLight {
                    range: 25.0,
                    inner_cone: 0.60,
                    outer_cone: 0.95,
                }),
                KeyKind::Directional => LightKind::Directional(DirectionalLight {}),
            };
            light.intensity = settings.radiance
                * match settings.kind {
                    KeyKind::Area => 1.0,
                    KeyKind::Spot => 0.028,
                    KeyKind::Directional => 0.10,
                };
            light.cast_shadows = settings.shadows;
            light.shadow = Some(settings.shadow_config());
        }
        scene
            .edit_node(self.panel)
            .set_scale_xyz(settings.width, settings.height, 1.0)
            .set_visible(settings.kind == KeyKind::Area);
        scene
            .edit_node(self.housing)
            .set_scale_xyz(settings.width + 0.1, settings.height + 0.1, 1.0)
            .set_visible(settings.kind == KeyKind::Area);
        if let Some(light) = scene.light_mut(self.accent) {
            light.intensity = if settings.accent { 1.5 } else { 0.0 };
        }
        for &(node, p) in &self.floating {
            scene
                .edit_node(node)
                .set_position(p.x, 0.14 + (p.y - 0.14) * settings.lift, p.z);
        }
    }
}

struct SoftShadowGallery {
    ui: UiPass,
    study: ShadowStudy,
    settings: Settings,
    controls: OrbitControls,
    show_ui: bool,
}

impl AppHandler for SoftShadowGallery {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let ui = area_light_ui::new_ui(engine, window);
        let study = build_scene(engine);
        let mut controls = OrbitControls::new(CAMERA, TARGET);
        controls.min_distance = 6.0;
        controls.max_distance = 35.0;
        Self {
            ui,
            study,
            settings: Settings::default(),
            controls,
            show_ui: true,
        }
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        area_light_ui::on_event(&mut self.ui, engine, window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        if engine.input.get_key_down(myth::resources::input::Key::H) {
            self.show_ui = !self.show_ui;
        }
        let input = self.ui.begin_frame(area_light_ui::winit_window(window));
        let ((), output) = input.run(|root_ui| {
            if self.show_ui {
                area_light_ui::panel(root_ui.ctx(), "Soft Shadow Gallery", |ui| {
                    ui.label("Contact edges / floating penumbrae");
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.settings.kind, KeyKind::Area, "Area");
                        ui.selectable_value(&mut self.settings.kind, KeyKind::Spot, "Spot");
                        ui.selectable_value(&mut self.settings.kind, KeyKind::Directional, "Sun");
                    });
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.settings.filter, ShadowFilter::Pcf, "PCF");
                        ui.selectable_value(&mut self.settings.filter, ShadowFilter::Pcss, "PCSS");
                    });
                    ui.horizontal(|ui| {
                        ui.label("Quality");
                        ui.selectable_value(&mut self.settings.quality, ShadowQuality::Standard, "Standard");
                        ui.selectable_value(&mut self.settings.quality, ShadowQuality::High, "High");
                    });
                    ui.checkbox(&mut self.settings.shadows, "Main light shadows");
                    ui.separator();
                    ui.add(egui::Slider::new(&mut self.settings.width, 0.1..=3.5).text("Emitter width"));
                    if self.settings.kind == KeyKind::Directional {
                        ui.small(format!("Sun angular radius: {:.2} degrees", (self.settings.width * 0.018).to_degrees()));
                    } else if self.settings.kind == KeyKind::Spot {
                        ui.small(format!("Shadow source radius: {:.2} world units", self.settings.width * 0.5));
                    }
                    if self.settings.kind == KeyKind::Area {
                        ui.add(egui::Slider::new(&mut self.settings.height, 0.1..=3.0).text("Emitter height"));
                    }
                    ui.add(egui::Slider::new(&mut self.settings.radiance, 1.0..=40.0).text("Intensity"));
                    ui.add(egui::Slider::new(&mut self.settings.lift, 0.0..=1.8).text("Slab lift"));
                    ui.checkbox(&mut self.settings.accent, "Cool accent light");
                    ui.checkbox(&mut self.settings.clustered, "Clustered lighting");
                    if ui.button("Reset study").clicked() {
                        self.settings = Settings::default();
                    }
                    ui.separator();
                    let shadow = self.settings.shadow_config();
                    let maps = match self.settings.kind {
                        KeyKind::Area => "6 cube faces".to_owned(),
                        KeyKind::Spot => "1 shadow map".to_owned(),
                        KeyKind::Directional => format!("{} cascades", shadow.cascade_count),
                    };
                    ui.small(format!("One CPU key · {maps} · {} px", shadow.map_size));
                    ui.small("Area shadows use center visibility and an equal-area circular penumbra. Partially blocked rectangular highlights are not resolved.");
                    ui.small("Drag: orbit · Scroll: zoom · H: hide UI");
                });
            }
        });
        self.ui
            .end_frame(area_light_ui::winit_window(window), output);
        area_light_ui::apply_clustered(engine, self.settings.clustered);
        self.study.update(engine, &self.settings);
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
                let surface_out = graph.add_pass("Soft_Shadow_UI", |builder| {
                    let target =
                        builder.mutate_texture(blackboard.surface_out, "Soft_Shadow_With_UI");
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
    if area_light_ui::capture_if_requested(|engine, _time| {
        let study = build_scene(engine);
        study.update(engine, &Settings::default());
        Box::new(|engine| {
            engine.render_active_scene();
        })
    })? {
        return Ok(());
    }
    App::new()
        .with_title("Soft Shadow Gallery")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            clustered_shading: ClusteredShadingMode::ForceOn,
            ..Default::default()
        })
        .run::<SoftShadowGallery>()
}
