//! Shared native recorder and WebGPU player for the Myth 0.4.0 gallery.
mod filament;
use myth::prelude::*;
use myth::resources::myth_material;
use myth::resources::tone_mapping::AgxLook;
use std::f32::consts::TAU;

const SURFACE: &str = include_str!("umbra.wgsl");

#[myth_material(shader = "studies/umbra", shader_src = SURFACE)]
pub struct UmbraMaterial {
    #[uniform(default = "Vec4::ZERO")]
    pub phase: Vec4,
    #[uniform(default = "Vec4::ZERO")]
    pub lens: Vec4,
}

const PALACE: &str = include_str!("meridian.wgsl");
#[myth_material(shader = "studies/meridian", shader_src = PALACE)]
pub struct MeridianMaterial {
    #[uniform(default = "Vec4::ZERO")]
    pub phase: Vec4,
    #[uniform(default = "Vec4::ZERO")]
    pub lens: Vec4,
}

const LANTERN: &str = include_str!("lantern.wgsl");
#[myth_material(shader = "studies/lantern", shader_src = LANTERN)]
pub struct LanternMaterial {
    #[uniform(default = "Vec4::ZERO")]
    pub phase: Vec4,
    #[uniform(default = "Vec4::ZERO")]
    pub lens: Vec4,
}

#[derive(Copy, Clone, PartialEq)]
enum Kind {
    Umbra,
    Lantern,
    Meridian,
}
enum Study {
    Sculpture(filament::Filament),
    Surface { kind: Kind, mat: MaterialHandle },
}

impl Study {
    fn new(engine: &mut Engine, name: &str) -> Self {
        let kind = match name {
            "meridian" => Kind::Meridian,
            "umbra" => Kind::Umbra,
            "filament" => return Self::Sculpture(filament::Filament::new(engine)),
            _ => Kind::Lantern,
        };
        macro_rules! material {
            ($name:ident) => {
                Material::new_custom(
                    $name::default()
                        .with_alpha_mode(AlphaMode::Blend)
                        .with_depth_write(false)
                        .with_side(Side::Double),
                )
            };
        }
        let mat = engine.assets.materials.add(match kind {
            Kind::Umbra => material!(UmbraMaterial),
            Kind::Lantern => material!(LanternMaterial),
            Kind::Meridian => material!(MeridianMaterial),
        });
        let scene = engine.scene_manager.create_active();
        scene.ssao.set_enabled(false);
        scene.ssss.set_enabled(false);
        scene.bloom.set_enabled(true);
        scene.bloom.set_strength(0.048);
        scene.bloom.set_radius(0.005);
        scene
            .tone_mapping
            .set_mode(myth::ToneMappingMode::AgX(AgxLook::None));
        scene.tone_mapping.set_exposure(1.1);
        scene.tone_mapping.set_contrast(1.0);
        scene.tone_mapping.set_saturation(1.04);
        scene.tone_mapping.set_vignette_intensity(0.);
        scene.tone_mapping.set_film_grain(0.);
        scene.tone_mapping.set_chromatic_aberration(0.);
        let node = scene.spawn_plane(2., 2., mat, &engine.assets);
        scene.edit_node(node).set_shadows(false, false);
        let mut camera = Camera::new_perspective(50., 1.77, 0.1);
        camera.set_aa_mode(if kind == Kind::Meridian {
            AntiAliasingMode::FXAA(FxaaSettings::default())
        } else {
            AntiAliasingMode::None
        });
        let view = scene.add_camera(camera);
        scene
            .edit_node(view)
            .set_position(0., 0., 1.)
            .look_at(Vec3::ZERO);
        scene.active_camera = Some(view);
        Self::Surface { kind, mat }
    }

    fn pose(&self, engine: &mut Engine, seconds: f32, phase: f32, drift: Vec2, zoom: f32) {
        let (w, h) = engine.size();
        let t = seconds * TAU / 12.;
        let (kind, mat) = match self {
            Self::Sculpture(art) => return art.pose(engine, seconds, phase, drift, zoom),
            Self::Surface { kind, mat } => (kind, mat),
        };
        let material = engine.assets.materials.get(*mat).unwrap();
        macro_rules! update {
            ($ty:ty) => {{
                let surface = material.as_custom::<$ty>().unwrap();
                surface.set_phase(Vec4::new(t, phase, w as f32 / h.max(1) as f32, zoom));
                surface.set_lens(Vec4::new(drift.x, drift.y, w as f32, h as f32));
            }};
        }
        match kind {
            Kind::Umbra => update!(UmbraMaterial),
            Kind::Lantern => update!(LanternMaterial),
            Kind::Meridian => update!(MeridianMaterial),
        }
    }
}

/// The three full-screen materials and the tube mesh share the same input space.
/// View.control runs left-to-right, including the reversed lunar offset in Umbra.
#[derive(Clone, Copy)]
struct View {
    control: f32,
    pan: Vec2,
    zoom: f32,
    paused: bool,
}

impl View {
    fn initial(scene: &Study) -> Self {
        let control = match scene {
            Study::Surface {
                kind: Kind::Umbra, ..
            } => 0.95,
            Study::Surface {
                kind: Kind::Meridian,
                ..
            } => 0.68,
            Study::Surface {
                kind: Kind::Lantern,
                ..
            } => 0.72,
            Study::Sculpture(_) => 0.50,
        };
        Self {
            control,
            pan: Vec2::ZERO,
            zoom: 1.0,
            paused: false,
        }
    }

    fn apply(self, engine: &mut Engine, scene: &Study, seconds: f32) {
        let amount = self.control.clamp(0., 1.);
        let phase = match scene {
            Study::Surface {
                kind: Kind::Umbra, ..
            } => 0.84 * (1. - amount),
            _ => amount,
        };
        let bound = Vec2::new(0.65, 0.82);
        scene.pose(
            engine,
            seconds,
            phase,
            self.pan.clamp(-bound, bound),
            self.zoom.clamp(0.7, 1.75),
        );
    }
}

struct Player {
    study: Study,
    seconds: f32,
    view: View,
}

impl AppHandler for Player {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        let study = Study::new(engine, &platform::selection());
        let view = View::initial(&study);
        view.apply(engine, &study, 0.);
        Self {
            study,
            seconds: 0.,
            view,
        }
    }

    fn update(&mut self, engine: &mut Engine, _: &dyn Window, frame: &FrameState) {
        self.input(engine, frame.dt);
        if !self.view.paused {
            self.seconds = (self.seconds + frame.dt) % 12.;
        }
        self.view.apply(engine, &self.study, self.seconds);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[path = "desktop.rs"]
mod platform;
#[cfg(target_arch = "wasm32")]
#[path = "web.rs"]
mod platform;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    platform::start()
}

#[cfg(target_arch = "wasm32")]
#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Lightborne · Myth Engine")
        .run::<Player>()
}
