// Gaussian Splatting Render Shader
//
// Draws screen-space 2D Gaussian splats back-to-front with standard
// premultiplied source-over, while preserving Myth's reverse-Z
// depth testing against opaque geometry.

{$ include 'modules/gaussian_kernel' $}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) local_pos: vec2<f32>,
    @location(1) color: vec4<f32>,
    {$ if GS_NATIVE_SURFACE $}
    @location(2) @interpolate(flat) normal: vec3<f32>,
    @location(3) @interpolate(flat) surface_valid: u32,
    {$ endif $}
};

struct Splat2D {
    pos: vec2<f32>,
    v_0: u32,
    v_1: u32,
    depth: f32,
    color_0: u32,
    color_1: u32,
    _pad: u32,
};

{$ if GS_NATIVE_SURFACE $}
struct GaussianSurfaceAttributes {
    normal_oct: u32,
    material_id: u32,
    alpha_cutoff: f32,
    flags: u32,
};

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @location(1) integrated_normal: vec4<f32>,
};
{$ else $}
struct FragmentOutput {
    @location(0) color: vec4<f32>,
};
{$ endif $}

@group(0) @binding(0)
var<storage, read> splats: array<Splat2D>;
@group(0) @binding(1)
var<storage, read> sort_indices: array<u32>;
{$ if GS_NATIVE_SURFACE $}
@group(0) @binding(2)
var<storage, read> surface_attributes: array<GaussianSurfaceAttributes>;

fn oct_decode(encoded: vec2<f32>) -> vec3<f32> {
    var normal = vec3<f32>(
        encoded.x,
        encoded.y,
        1.0 - abs(encoded.x) - abs(encoded.y),
    );
    if normal.z < 0.0 {
        let sign_not_zero = select(
            vec2<f32>(-1.0),
            vec2<f32>(1.0),
            normal.xy >= vec2<f32>(0.0),
        );
        normal = vec3<f32>(
            (vec2<f32>(1.0) - abs(normal.yx)) * sign_not_zero,
            normal.z,
        );
    }
    return normalize(normal);
}
{$ endif $}

@vertex
fn vs_main(@builtin(vertex_index) vertex_idx: u32, @builtin(instance_index) instance_idx: u32) -> VertexOutput {
    let sorted_idx = sort_indices[instance_idx];
    let splat = splats[sorted_idx];

    let center_ndc = splat.pos;
    let axis_0 = unpack2x16float(splat.v_0);
    let axis_1 = unpack2x16float(splat.v_1);
    let color_rg = unpack2x16float(splat.color_0);
    let color_ba = unpack2x16float(splat.color_1);

    let x = f32(vertex_idx % 2u == 0u) * 2.0 - 1.0;
    let y = f32(vertex_idx < 2u) * 2.0 - 1.0;
    let local_pos = vec2<f32>(x, y) * GAUSSIAN_SUPPORT_RADIUS;
    let delta_ndc = 2.0 * mat2x2<f32>(axis_0, axis_1) * local_pos;

    var out: VertexOutput;
    out.position = vec4<f32>(center_ndc + delta_ndc, splat.depth, 1.0);
    out.local_pos = local_pos;
    out.color = vec4<f32>(color_rg, color_ba);
    {$ if GS_NATIVE_SURFACE $}
    let surface = surface_attributes[sorted_idx];
    out.normal = oct_decode(unpack2x16snorm(surface.normal_oct));
    out.surface_valid = surface.flags & 2u;
    {$ endif $}
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    let radius_sq = dot(in.local_pos, in.local_pos);
    if radius_sq > GAUSSIAN_SUPPORT_RADIUS_SQ {
        discard;
    }

    let alpha = gaussian_footprint_alpha(radius_sq, in.color.a);
    if alpha < 1.0 / 255.0 {
        discard;
    }

    let color = vec4<f32>(in.color.rgb, 1.0) * alpha;
    {$ if GS_NATIVE_SURFACE $}
    // Keep this attachment's destination alpha/transmittance identical to
    // color even for radiance-only splats in a mixed native workset.
    var integrated_normal = vec4<f32>(0.0, 0.0, 0.0, alpha);
    if in.surface_valid != 0u {
        integrated_normal = vec4<f32>(in.normal * alpha, alpha);
    }
    return FragmentOutput(color, integrated_normal);
    {$ else $}
    return FragmentOutput(color);
    {$ endif $}
}
