// Portable full-resolution representative Gaussian surface extraction.
//
// This deliberately uses an ordinary second raster draw: it requires neither
// fragment interlock nor ray-tracing any-hit support and therefore remains a
// valid wgpu/WebGPU baseline. The pass writes an independent reverse-Z surface
// depth and one renderer/frame-local material-table index per covered pixel.

{$ include 'modules/gaussian_kernel' $}

struct Splat2D {
    pos: vec2<f32>,
    v_0: u32,
    v_1: u32,
    depth: f32,
    color_0: u32,
    color_1: u32,
    _pad: u32,
};

struct GaussianSurfaceAttributes {
    normal_oct: u32,
    material_id: u32,
    alpha_cutoff: f32,
    flags: u32,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) local_pos: vec2<f32>,
    @location(1) @interpolate(flat) opacity: f32,
    @location(2) @interpolate(flat) center_depth: f32,
    @location(3) @interpolate(flat) material_id: u32,
    @location(4) @interpolate(flat) alpha_cutoff: f32,
    @location(5) @interpolate(flat) surface_valid: u32,
};

@group(0) @binding(0)
var<storage, read> splats: array<Splat2D>;
@group(0) @binding(1)
var<storage, read> sort_indices: array<u32>;
@group(0) @binding(2)
var<storage, read> surface_attributes: array<GaussianSurfaceAttributes>;
@group(0) @binding(3)
var scene_depth: texture_depth_2d;

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_idx: u32,
    @builtin(instance_index) instance_idx: u32,
) -> VertexOutput {
    let sorted_idx = sort_indices[instance_idx];
    let splat = splats[sorted_idx];
    let surface = surface_attributes[sorted_idx];
    let axis_0 = unpack2x16float(splat.v_0);
    let axis_1 = unpack2x16float(splat.v_1);
    let color_ba = unpack2x16float(splat.color_1);

    let x = f32(vertex_idx % 2u == 0u) * 2.0 - 1.0;
    let y = f32(vertex_idx < 2u) * 2.0 - 1.0;
    let local_pos = vec2<f32>(x, y) * GAUSSIAN_SUPPORT_RADIUS;
    let delta_ndc = 2.0 * mat2x2<f32>(axis_0, axis_1) * local_pos;

    var out: VertexOutput;
    out.position = vec4<f32>(splat.pos + delta_ndc, splat.depth, 1.0);
    out.local_pos = local_pos;
    out.opacity = color_ba.y;
    out.center_depth = splat.depth;
    out.material_id = surface.material_id;
    out.alpha_cutoff = surface.alpha_cutoff;
    out.surface_valid = surface.flags & 1u;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) u32 {
    if in.surface_valid == 0u {
        discard;
    }
    let radius_sq = dot(in.local_pos, in.local_pos);
    if radius_sq > GAUSSIAN_SUPPORT_RADIUS_SQ {
        discard;
    }

    let alpha = gaussian_footprint_alpha(radius_sq, in.opacity);
    if alpha < max(in.alpha_cutoff, 1.0 / 255.0) {
        discard;
    }

    // The main opaque depth stays untouched. Reject covered pixels behind it
    // manually, then let this pass's independent reverse-Z attachment select
    // the nearest accepted Gaussian surface across the front-to-back draw.
    let opaque_depth = textureLoad(scene_depth, vec2<i32>(in.position.xy), 0);
    if in.center_depth < opaque_depth {
        discard;
    }

    return in.material_id;
}
