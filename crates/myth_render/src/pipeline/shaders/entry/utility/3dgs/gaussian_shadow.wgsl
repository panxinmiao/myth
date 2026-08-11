// Portable Gaussian shadow caster raster.
//
// Each shadow view owns its projected/sorted Splat2D workset; main-camera
// splats are camera-dependent and must never be reused here. The companion
// preprocess uses the native-surface sidecar ABI so every cast-enabled splat
// carries its local alpha cutoff even when the instance remains radiance-only
// in the main view. This is an ordinary depth-only raster path and requires no
// fragment interlock, ray query, storage-texture atomic, or RT any-hit support.
//
// The accepted depth is the representative max-density-plane (splat-center)
// depth. It is intentionally a local per-splat alpha cutoff, not NVIDIA's
// cumulative iso-opacity surface reconstruction.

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
    @location(2) @interpolate(flat) alpha_cutoff: f32,
    @location(3) @interpolate(flat) surface_valid: u32,
};

@group(0) @binding(0)
var<storage, read> splats: array<Splat2D>;
@group(0) @binding(1)
var<storage, read> sort_indices: array<u32>;
@group(0) @binding(2)
var<storage, read> surface_attributes: array<GaussianSurfaceAttributes>;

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
    out.alpha_cutoff = surface.alpha_cutoff;
    out.surface_valid = surface.flags & 1u;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) {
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
}
