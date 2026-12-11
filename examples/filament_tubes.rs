//! [gallery]
//! name = "Filament Tubes"
//! category = "Materials"
//! description = "Build indexed tubes along a trefoil knot and braid them in a vertex shader."
//! instructions = "Drag to orbit the knot. Scroll to inspect the individual tubes."
//! order = 329
//!
//! Run with `cargo run --release --example filament_tubes`.
//! Set STRANDS to 3 to follow each tube as it winds around the knot.

use std::f32::consts::TAU;

use myth::prelude::*;
use myth::resources::{BoundingBox, myth_material};
use myth::{Attribute, VertexFormat};

const STRANDS: u32 = 48;
const STEPS: u32 = 256;
const SIDES: u32 = 5;

fn tubes() -> Geometry {
    let count = (STRANDS * (STEPS + 1) * SIDES) as usize;
    let mut positions = Vec::with_capacity(count);
    let mut uvs = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity((STRANDS * STEPS * SIDES * 6) as usize);

    for strand in 0..STRANDS {
        let angle = TAU * strand as f32 / STRANDS as f32;
        // Repeat the first ring at 2π so the path angle interpolates across the seam.
        for step in 0..=STEPS {
            let path_angle = TAU * step as f32 / STEPS as f32;
            // A trefoil goes around the axis twice and in and out three times.
            let (sin_turn, cos_turn) = (2.0 * path_angle).sin_cos();
            let radial = Vec3::new(-sin_turn, cos_turn, 0.0);
            let (height, offset) = (3.0 * path_angle).sin_cos();
            let center = (1.85 + 0.84 * offset) * radial + height * Vec3::Z;
            let first = positions.len() as u32;
            for side in 0..SIDES {
                let (sin_side, cos_side) = (TAU * side as f32 / SIDES as f32).sin_cos();
                let point = center + 0.014 * (cos_side * radial + sin_side * Vec3::Z);
                positions.push(point.to_array());
                uvs.push([path_angle, angle]);
                // Connect this edge to the matching edge on the next ring.
                if step < STEPS {
                    let a = first + side;
                    let b = first + (side + 1) % SIDES;
                    indices.extend([a, b, b + SIDES, a, b + SIDES, a + SIDES]);
                }
            }
        }
    }

    let mut mesh = Geometry::new();
    mesh.set_attribute(
        "position",
        Attribute::new_planar(&positions, VertexFormat::Float32x3),
    );
    mesh.set_attribute("uv", Attribute::new_planar(&uvs, VertexFormat::Float32x2));
    mesh.set_indices_u32(&indices);
    // Include the shader's displacement in the bounds used for frustum culling.
    let padding = Vec3::splat(0.56);
    mesh.set_bounding_volume(BoundingBox {
        min: mesh.bounding_box.min - padding,
        max: mesh.bounding_box.max + padding,
    });
    mesh
}

#[myth_material(shader = "filament_tubes", shader_src = SHADER)]
pub struct Braid {
    #[uniform(default = "0.55")]
    pub speed: f32,
}

const SHADER: &str = r"
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    // Each ring moves as a unit. UV stores the path angle and the strand angle.
    let t = in.uv.x;
    let phase = u_render_state.time * u_material.speed;
    let turn = 4.0 * t + in.uv.y + phase + 0.3 * sin(6.0 * t - phase);
    let width = 0.46 + 0.1 * cos(6.0 * t + 2.0 * phase);
    let radial = normalize(in.position.xy);
    let offset = width * vec3f(radial * cos(turn), sin(turn));
    let world = u_model.world_matrix * vec4f(in.position.xyz + offset, 1.0);

    var out: VertexOutput;
    out.position = u_render_state.view_projection * world;
    out.world_position = world.xyz;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    let phase = u_render_state.time * u_material.speed;
    let hue = smoothstep(-3.0, 3.0, in.world_position.x);
    let cool = mix(vec3f(0.0, 1.0, 0.7), vec3f(0.13, 0.07, 1.0), smoothstep(0.0, 0.6, hue));
    let color = mix(cool, vec3f(1.2, 0.02, 0.24), smoothstep(0.4, 1.0, hue));
    let depth = smoothstep(-1.5, 1.5, in.world_position.z);
    let pulse = 0.5 + 0.5 * cos(5.0 * in.uv.x + 17.0 * in.uv.y - 3.0 * phase);
    let light = color * (0.2 + depth) * (0.3 + pulse) + (color + 0.25) * 3.0 * pow(pulse, 96.0);
    return pack_fragment_output(vec4f(light, 1.0));
}
";

fn setup(engine: &mut Engine) -> OrbitControls {
    let geometry = engine.assets.geometries.add(tubes());
    let material = engine.assets.materials.add(Material::new_custom(
        Braid::default().with_side(Side::Double),
    ));
    let scene = engine.scene_manager.create_active();
    let knot = scene.add_mesh(Mesh::new(geometry, material));
    scene.edit_node(knot).set_scale_xyz(1.27, 0.91, 1.0);
    scene.background.set_mode(BackgroundMode::gradient(
        Vec4::new(0.002, 0.004, 0.012, 1.0),
        Vec4::new(0.012, 0.003, 0.014, 1.0),
    ));
    scene.bloom.set_enabled(true);
    scene.bloom.set_strength(0.13);
    scene.bloom.set_radius(0.008);
    let mut lens = Camera::new_perspective(40.0, 16.0 / 9.0, 0.05);
    lens.set_aa_mode(AntiAliasingMode::msaa());
    let camera = scene.add_camera(lens);
    let eye = Vec3::new(0.0, 0.25, 9.3);
    let target = Vec3::new(0.0, 0.25, 0.0);
    scene
        .edit_node(camera)
        .set_position_vec(eye)
        .look_at(target);
    scene.active_camera = Some(camera);
    OrbitControls::new(eye, target)
}

struct FilamentTubes {
    controls: OrbitControls,
}

impl AppHandler for FilamentTubes {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        Self {
            controls: setup(engine),
        }
    }

    fn update(&mut self, engine: &mut Engine, _window: &dyn Window, frame: &FrameState) {
        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            let _ = scene.edit_main_camera_bundle(|transform, camera| {
                self.controls
                    .update(transform, &engine.input, camera.fov(), frame.dt);
            });
        }
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    App::new().run::<FilamentTubes>()
}
