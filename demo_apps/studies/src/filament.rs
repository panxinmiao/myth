//! Filament for Myth 0.4.0. The principal weave and its virtual reflection
//! share a single parameter mesh. One slider opens the bundle of 72 tubes.
use myth::prelude::*;
use myth::resources::myth_material;
use std::f32::consts::TAU;

const WEAVE: &str = include_str!("filament/weave.wgsl");
const ROOM: &str = include_str!("filament/room.wgsl");
const STRANDS: u32 = 72;
const STEPS: u32 = 288;
const SIDES: u32 = 5;

#[myth_material(shader = "studies/filament/weave", shader_src = WEAVE)]
pub struct FilamentMaterial {
    #[uniform(default = "Vec4::ZERO")]
    pub params0: Vec4,
    #[uniform(default = "Vec4::ZERO")]
    pub orbit: Vec4,
}

#[myth_material(shader = "studies/filament/room", shader_src = ROOM)]
pub struct FilamentRoom {
    #[uniform(default = "Vec4::ZERO")]
    pub params0: Vec4,
}

fn weave_geometry() -> Geometry {
    let vertices = (STRANDS * (STEPS + 1) * SIDES) as usize;
    let mut positions = Vec::with_capacity(vertices);
    let mut normals = Vec::with_capacity(vertices);
    let mut uvs = Vec::with_capacity(vertices);
    let mut indices = Vec::with_capacity((STRANDS * STEPS * SIDES * 6) as usize);

    for strand in 0..STRANDS {
        for step in 0..=STEPS {
            let angle = TAU * step as f32 / STEPS as f32;
            let first = positions.len() as u32;
            for side in 0..SIDES {
                // The vertex shader evaluates the true shape. Reserve a conservative
                // local bound that also contains the reflected copy below the floor.
                let (s, c) = (TAU * side as f32 / SIDES as f32).sin_cos();
                positions.push([5.0 * c, 9.0 * s, 5.0 * (angle * 3.).cos()]);
                normals.push([c, s, 0.0]);
                uvs.push([angle, strand as f32]);
                if step < STEPS {
                    let a = first + side;
                    let b = first + (side + 1) % SIDES;
                    indices.extend_from_slice(&[a, b, b + SIDES, a, b + SIDES, a + SIDES]);
                }
            }
        }
    }
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        myth::Attribute::new_planar(&positions, myth::VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "normal",
        myth::Attribute::new_planar(&normals, myth::VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "uv",
        myth::Attribute::new_planar(&uvs, myth::VertexFormat::Float32x2),
    );
    geometry.set_indices_u32(&indices);
    geometry
}

pub struct Filament {
    camera: NodeHandle,
    surfaces: [MaterialHandle; 2],
}

impl Filament {
    pub fn new(engine: &mut Engine) -> Self {
        let geo = engine.assets.geometries.add(weave_geometry());
        let surfaces = std::array::from_fn(|_| {
            engine.assets.materials.add(Material::new_custom(
                FilamentMaterial::default().with_side(Side::Double),
            ))
        });
        let backdrop = engine.assets.materials.add(Material::new_custom(
            FilamentRoom::default().with_side(Side::Double),
        ));
        let scene = engine.scene_manager.create_active();
        scene.ssao.set_enabled(false);
        scene.ssss.set_enabled(false);
        scene.bloom.set_enabled(true);
        scene.bloom.set_strength(0.13);
        scene.bloom.set_radius(0.008);
        scene
            .tone_mapping
            .set_mode(myth::ToneMappingMode::AgX(myth::AgxLook::Punchy));
        scene.tone_mapping.set_exposure(1.1);
        scene.tone_mapping.set_film_grain(0.);
        scene.tone_mapping.set_vignette_intensity(0.);
        scene.tone_mapping.set_chromatic_aberration(0.);

        for mat in surfaces {
            let mesh = scene.add_mesh(Mesh::new(geo, mat));
            scene.edit_node(mesh).set_shadows(false, false);
        }
        let wall = scene.spawn_box(100., 65., 0.1, backdrop, &engine.assets);
        scene
            .edit_node(wall)
            .set_position(0., 0., -16.)
            .set_shadows(false, false);
        let mut lens = Camera::new_perspective(39.5, 16. / 9., 0.05);
        lens.set_aa_mode(AntiAliasingMode::msaa());
        let camera = scene.add_camera(lens);
        scene.active_camera = Some(camera);
        let study = Self { camera, surfaces };
        study.pose(engine, 0., 0.5, Vec2::ZERO, 1.);
        study
    }

    /// Phase controls weave width. The film follows the midpoint, 0.5.
    /// Rotate the sculpture relative to the camera to keep the virtual floor fixed.
    pub fn pose(&self, engine: &mut Engine, seconds: f32, phase: f32, drift: Vec2, zoom: f32) {
        let (width, height) = engine.size();
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let fit = (1.30 / aspect).max(1.0);
        let t = seconds.rem_euclid(12.) * TAU / 12.;
        let phase = phase.clamp(0., 1.);
        let (yaw_s, yaw_c) = drift.x.clamp(-0.65, 0.65).sin_cos();
        let (pitch_s, pitch_c) = drift.y.clamp(-0.82, 0.82).sin_cos();
        for (mirror, handle) in self.surfaces.iter().enumerate() {
            let material = engine.assets.materials.get(*handle).unwrap();
            let weave = material.as_custom::<FilamentMaterial>().unwrap();
            weave.set_params0(Vec4::new(t, mirror as f32, STRANDS as f32, phase));
            weave.set_orbit(Vec4::new(yaw_s, yaw_c, pitch_s, pitch_c));
        }
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        let d = (9.85 + 0.36 * t.sin()) * fit / zoom.clamp(0.7, 1.75);
        scene
            .edit_node(self.camera)
            .set_position(1.1 * t.sin(), 0.36 + 0.35 * t.cos(), d)
            .look_at(Vec3::new(0., -0.05, 0.));
    }
}
