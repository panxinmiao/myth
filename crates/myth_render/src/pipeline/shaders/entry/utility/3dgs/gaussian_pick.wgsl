// On-demand Gaussian visual picking.
//
// Reuses the projected splat workset and its sorted indirect draw. The full
// viewport position is remapped around one requested pixel so a 1x1 render
// target evaluates the same Gaussian footprint without allocating a
// full-resolution ID texture.

{$ include 'modules/gaussian_kernel' $}

struct Splat2D {
    pos: vec2<f32>,
    v_0: u32,
    v_1: u32,
    depth: f32,
    color_0: u32,
    color_1: u32,
    // Carries the stable pick token in the picking pass.
    _pad: u32,
};

// 32-byte uniform ABI.
struct PickSettings {
    pixel_ndc: vec2<f32>,
    viewport_size: vec2<f32>,
    alpha_threshold: f32,
    _pad_0: u32,
    physical_pixel: vec2<u32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) local_pos: vec2<f32>,
    @location(1) @interpolate(flat) opacity: f32,
    @location(2) @interpolate(flat) pick_token: u32,
    @location(3) @interpolate(flat) center_depth: f32,
};

@group(0) @binding(0)
var<storage, read> splats: array<Splat2D>;
@group(0) @binding(1)
var<storage, read> sort_indices: array<u32>;
@group(0) @binding(2)
var<uniform> pick_settings: PickSettings;
@group(0) @binding(3)
var scene_depth: texture_depth_2d;

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_idx: u32,
    @builtin(instance_index) instance_idx: u32,
) -> VertexOutput {
    let sorted_idx = sort_indices[instance_idx];
    let splat = splats[sorted_idx];
    let axis_0 = unpack2x16float(splat.v_0);
    let axis_1 = unpack2x16float(splat.v_1);
    let color_ba = unpack2x16float(splat.color_1);

    let x = f32(vertex_idx % 2u == 0u) * 2.0 - 1.0;
    let y = f32(vertex_idx < 2u) * 2.0 - 1.0;
    let local_pos = vec2<f32>(x, y) * GAUSSIAN_SUPPORT_RADIUS;
    let delta_ndc = 2.0 * mat2x2<f32>(axis_0, axis_1) * local_pos;
    let full_ndc = splat.pos + delta_ndc;
    let pick_ndc = (full_ndc - pick_settings.pixel_ndc) * pick_settings.viewport_size;

    var out: VertexOutput;
    out.position = vec4<f32>(pick_ndc, splat.depth, 1.0);
    out.local_pos = local_pos;
    out.opacity = color_ba.y;
    out.pick_token = splat._pad;
    out.center_depth = splat.depth;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec2<u32> {
    let radius_sq = dot(in.local_pos, in.local_pos);
    if radius_sq > GAUSSIAN_SUPPORT_RADIUS_SQ {
        discard;
    }

    let alpha = gaussian_footprint_alpha(radius_sq, in.opacity);
    if alpha < pick_settings.alpha_threshold {
        discard;
    }
    let opaque_depth = textureLoad(scene_depth, vec2<i32>(pick_settings.physical_pixel), 0);
    if in.center_depth < opaque_depth {
        discard;
    }

    return vec2<u32>(in.pick_token, bitcast<u32>(in.center_depth));
}
