//! [gallery]
//! name = "Lantern Parallax"
//! category = "Materials"
//! description = "Build a moonlit valley on one plane, then float layers of glowing paper lanterns through it."
//! instructions = "Drag horizontally to pan. Press Space to pause or resume the lanterns."
//! order = 328
//!
//! Lantern Drift — run with `cargo run --example lantern_drift`.
//! Pause and drag to isolate parallax. Try giving every layer the same pan
//! multiplier in the fragment shader to see which depth cues remain.

use myth::prelude::*;
use myth::resources::{Key, MouseButton, myth_material, tone_mapping::AgxLook};

#[myth_material(shader = "lantern_parallax", shader_src = SHADER)]
pub struct LanternMaterial {
    #[uniform(default = "0.0")]
    pub cycle: f32,
    #[uniform(default = "0.0")]
    pub pan: f32,
}

struct LanternDrift {
    material: MaterialHandle,
    cycle: f32,
    pan: f32,
    paused: bool,
}

impl AppHandler for LanternDrift {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        // The vertex shader fills clip space directly. Use the blended pass
        // to skip the camera-projected depth prepass, even at full opacity.
        let paper = LanternMaterial::default()
            .with_alpha_mode(AlphaMode::Blend)
            .with_depth_write(false)
            .with_side(Side::Double);
        let material = engine.assets.materials.add(Material::new_custom(paper));
        let scene = engine.scene_manager.create_active();
        let plane = scene.spawn_plane(2.0, 2.0, material, &engine.assets);
        scene.edit_node(plane).set_shadows(false, false);
        scene.bloom.set_enabled(true);
        scene.bloom.set_strength(0.06);
        scene
            .tone_mapping
            .set_mode(myth::ToneMappingMode::AgX(AgxLook::None));

        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::None);
        let view = scene.add_camera(camera);
        scene
            .edit_node(view)
            .set_position(0.0, 0.0, 1.0)
            .look_at(Vec3::ZERO);
        scene.active_camera = Some(view);
        Self {
            material,
            cycle: 0.0,
            pan: 0.0,
            paused: false,
        }
    }

    fn update(&mut self, engine: &mut Engine, _: &dyn Window, frame: &FrameState) {
        if engine.input.get_key_down(Key::Space) {
            self.paused = !self.paused;
        }
        if !self.paused {
            self.cycle = (self.cycle + frame.dt / 12.0).fract();
        }
        if engine.input.get_mouse_button(MouseButton::Left) {
            let drag = engine.input.mouse_delta().x / engine.size().1.max(1) as f32;
            self.pan = (self.pan - drag).clamp(-0.35, 0.35);
        }
        if let Some(material) = engine.assets.materials.get(self.material)
            && let Some(paper) = material.as_custom::<LanternMaterial>()
        {
            paper.set_cycle(self.cycle);
            paper.set_pan(self.pan);
        }
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Lantern Parallax")
        .run::<LanternDrift>()
}

const SHADER: &str = r"
@vertex
fn vs_main(v: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4f(v.position.xy, 0.5, 1.0);
    return out;
}

// Keep the random choices tied to a column, independent of time and pan.
fn hash(id: f32) -> f32 {
    let x = fract(id * 0.1031);
    return fract((x + 19.19) * x * (x + 11.7));
}

fn noise(x: f32) -> f32 {
    return mix(hash(floor(x)), hash(floor(x) + 1.0), smoothstep(0.0, 1.0, fract(x)));
}

fn valley(p: vec2f, pan: f32, angle: f32, pixel: f32) -> vec3f {
    let moon = length(p - vec2f(-0.18, 0.19));
    let haze = 0.8 + 0.4 * noise(25.0 * p.y + noise(5.0 * p.x) + 0.2 * sin(angle));
    var color = vec3f(0.001, 0.004, 0.022) + vec3f(0.19, 0.36, 0.67) * exp(-7.5 * moon) * haze;
    color += vec3f(1.2, 1.6, 2.1) * (1.0 - smoothstep(0.08 - pixel, 0.08 + pixel, moon));
    for (var i = 0; i < 4; i++) {
        let layer = f32(i);
        let x = p.x + pan * (0.05 + 0.08 * layer);
        let u = x * 5.0 + 17.3 * layer;
        let ridge = noise(u) + 0.35 * noise(4.0 * u) + 0.12 * noise(17.0 * u);
        let height = 0.35 * abs(x) + 0.19 * ridge - 0.23 - 0.09 * layer;
        let fog = vec3f(0.026, 0.078, 0.16) * exp(-1.35 * layer - 3.0 * p.y);
        color = mix(color, fog, smoothstep(-pixel, pixel, height - p.y));
    }

    // One row of lights at the shoreline casts broken streaks on the water.
    let shore = p.y + 0.31;
    let street = p.x + 0.36 * pan;
    let wave = 85.0 * log(1.0 + 5.0 * abs(shore)) + 4.0 * noise(street * 9.0);
    let ripples = 4.0 * noise(27.0 * street + 0.12 * wave);
    let crest = sin(wave + angle) + sin(0.7 * wave - angle + 77.0 * street + ripples);
    let glint = smoothstep(0.0, 1.4, crest);
    let windows = noise(street * 56.0) * noise(street * 168.0);
    let streaks = (0.02 + glint) * noise(street * 30.0 + 0.4 * crest);
    let river = vec3f(0.003, 0.012, 0.044) * (0.5 + 1.2 * streaks);
    color = mix(river, color, smoothstep(-pixel, pixel, shore));
    let lights = select(streaks * 0.25, windows * 1.6, shore > 0.0);
    let falloff = select(15.0, 140.0, shore > 0.0);
    return color + vec3f(1.0, 0.22, 0.04) * lights * exp(-abs(shore) * falloff);
}

// Work in lantern radii, so the same paper profile works at every depth.
fn lantern(background: vec3f, q: vec2f, seed: f32, aa: f32) -> vec3f {
    let width = 0.88 + 0.13 * q.y - 0.09 * q.y * q.y;
    let x = q.x / max(width, 0.1);
    let arc = sqrt(max(0.0, 1.0 - x * x));
    let rim = q.y + 1.1 + 0.17 * arc;
    let edge = max(abs(q.x) - width, max(-rim, q.y - 1.13 - 0.14 * arc));
    let amber = vec3f(1.0, 0.025 + 0.22 * seed * seed, 0.007);
    let flame = exp(-1.6 * length(q + vec2f(0.0, 0.79)));
    let fold = 0.88 + 0.12 * cos(13.0 * q.x);
    var paper = amber * (0.10 + 0.41 * arc + 2.6 * flame) * fold;
    paper += vec3f(4.5, 2.2, 0.43) * flame * flame;
    // A six-petal ink stamp, faded out when its strokes become subpixel.
    let stamp = q - vec2f(0.0, 0.28);
    let petals = 0.22 + 0.09 * cos(6.0 * atan2(stamp.y, stamp.x));
    let ink = min(abs(length(stamp) - petals), abs(length(stamp) - 0.37));
    let stroke = 1.0 - smoothstep(0.0, 0.025 + aa, ink);
    paper *= 1.0 - 0.72 * stroke * (1.0 - smoothstep(0.03, 0.09, aa));
    paper *= 0.23 + 0.77 * smoothstep(0.06, 0.16 + aa, abs(rim - 0.13 * arc));
    let glow = amber * 0.14 * exp(-0.5 * dot(q, q));
    return mix(background + glow, paper, 1.0 - smoothstep(-aa, aa, edge));
}

@fragment
fn fs_main(v: VertexOutput) -> FragmentOutput {
    let size = u_render_state.viewport;
    let pixel = 1.0 / size.y;
    let p = (v.position.xy - size * 0.5) * vec2f(pixel, -pixel);
    let angle = u_material.cycle * 6.2831853;
    let pan = u_material.pan + 0.06 * sin(angle);
    var color = valley(p, pan, angle, pixel);

    // Draw back to front. A closer layer has larger cells, a faster rise,
    // and more displacement for the same horizontal camera movement.
    for (var i = 0; i < 11; i++) {
        let scale = exp2(0.6 * f32(i) - 6.0);
        let cell = vec2f(0.85 * scale, 0.23 + 1.25 * scale);
        let column = (p.x + pan * scale) / cell.x + 0.12 * sin(f32(i) * 3.9);
        let seed = hash(floor(column) + 19.75 * f32(i));
        // One cycle moves exactly one cell. fract() repeats the same lamp
        // vertically, so we only need to shade the copy nearest this pixel.
        let row = p.y / cell.y - u_material.cycle + seed;
        let sway = 0.13 * sin(angle + 12.0 * seed);
        let local = vec2f(fract(column) - 0.5 + sway, fract(row) - 0.5) * cell;
        let radius = cell.x * (0.065 + 0.04 * seed);
        let q = vec2f(local.x + local.y * sway, local.y) / radius;
        if (dot(q, q) < 16.0) {
            let center = p - local;
            let launch = smoothstep(-0.35, -0.18, center.y + 0.3 * scale);
            let mist = 1.0 - smoothstep(-0.04, 0.37, center.y - scale);
            let opacity = launch * mist * smoothstep(0.0, 1.5, radius / pixel);
            color = mix(color, lantern(color, q, seed, pixel / radius), opacity);
        }
    }
    return pack_fragment_output(vec4f(color, 1.0));
}
";
