// Encoding-aware Gaussian splatting preprocess shader.
//
// Projects 3D Gaussians into 2D screen-space splats, evaluates view-dependent
// SH colour, and emits camera-distance keys for KHR back-to-front compositing.
// Every selected source page appends into one view workset. The source
// decoder is specialized by GS_SOURCE_ENCODING while projection, SH
// evaluation, sorting keys and the render ABI stay common.
// Source encoding, presentation mode, and sort dispatch granularity are
// generated into the WGSL source. Avoid pipeline overrides here because
// Safari/WebKit can miscompile specialization variants.

{{ binding_code }}
{{ scene_lighting_structs }}

const GS_SORT_KEYS_PER_WG: u32 = {{ GS_SORT_KEYS_PER_WG }}u;
const GS_SOURCE_ENCODING: u32 = {{ GS_SOURCE_ENCODING }}u;
const GS_PRESENTATION_MODE: u32 = {{ GS_PRESENTATION_MODE }}u;

const GS_MYTH_PACKED_V1: u32 = 0u;
const GS_CODEBOOK_Q16: u32 = 1u;
const GS_PRESENTATION_NONE: u32 = 0u;
const GS_PRESENTATION_RADIAL_REVEAL: u32 = 1u;
const GS_PRESENTATION_GRID_REVEAL: u32 = 2u;
const GS_RADIAL_DELAYED_DUAL_WAVE: u32 = 1u << 0u;
const GS_RADIAL_SPHERICAL_DOTS: u32 = 1u << 1u;
const GS_RADIAL_CLAMP_DOTS_TO_SOURCE: u32 = 1u << 2u;
const GS_RADIAL_ADDITIVE_TINT: u32 = 1u << 3u;
const GS_RADIAL_RESTORE_ACTIVE: u32 = 1u << 4u;
const GS_COLOR_SPACE_SRGB_REC709_DISPLAY: u32 = 0u;
const GS_COMPOSITING_REFERENCE_ENCODED: u32 = 0u;
const INV_SQRT_2: f32 = 0.7071067811865476;
const F16_MAX: f32 = 65504.0;
// Largest extended-sRGB value whose EOTF result remains finite in f16.
const SRGB_F16_INPUT_MAX: f32 = 107.10451;
const GS_MIN_PROJECTIVE_DEPTH: f32 = 0.001;
const GS_MAX_FOOTPRINT_PIXELS: f32 = 1024.0;
const PI: f32 = 3.14159265358979323846;
const TAU: f32 = 6.28318530717958647692;

{$ if GS_SHADOW_UNSORTED $}
// The depth-only shadow specialization does not decode or evaluate SH.
{$ else $}
const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2 = array<f32, 5>(
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396
);
const SH_C3 = array<f32, 7>(
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435
);
{{ sh4_constants }}
{$ endif $}

struct DecodedGaussian {
    opacity: f32,
    covariance: array<f32, 6>,
    {$ if GS_NATIVE_SURFACE $}
    {$ if GS_SHADOW_UNSORTED $}
    // Shadow raster only consumes validity and alpha cutoff from the sidecar.
    {$ else $}
    inverse_covariance: array<f32, 6>,
    {$ endif $}
    {$ endif $}
};

{$ if GS_SHADOW_UNSORTED $}
{$ else $}
struct ShAddress {
    record_base: u32,
    codebook_stream_base: u32,
};
{$ endif $}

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
{$ endif $}

{$ if GS_SHADOW_UNSORTED $}
// Depth-tested alpha-cut shadow casting is order independent. Reuse the
// indirect argument's instance counter as the compact-output allocator so a
// shadow view needs neither key/index buffers nor a radix-sort dispatch.
struct DrawIndirect {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};
{$ else $}
struct SortInfos {
    keys_size: atomic<u32>,
    max_workgroups: u32,
    scan_levels: u32,
    dispatch_x: atomic<u32>,
    dispatch_y: u32,
    dispatch_z: u32,
};
{$ endif $}

struct RenderSettings {
    gaussian_scaling: f32,
    max_sh_deg: u32,
    mip_splatting: u32,
    kernel_size: f32,
    scene_extent: f32,
    color_space_flag: u32,
    compositing_domain_flag: u32,
    pick_token: u32,
    active_splat_capacity: u32,
    total_splats: u32,
    presentation_flags: u32,
    reveal_phase: f32,
    reveal_center_radius: vec4<f32>,
    reveal_up_band_width: vec4<f32>,
    reveal_tint_strength: vec4<f32>,
    // Radial: lift height, dot parameter, oscillation, band width.
    // Grid: dot size, land duration, end radius, deterministic progress.
    reveal_shape: vec4<f32>,
    // Radial: covariance/shape restoration width in x and spherical-dot keep
    // fraction in y. The remaining lanes are reserved so visual and temporal
    // styling can evolve independently.
    reveal_band_widths: vec4<f32>,
    reveal_extra: vec4<f32>,
    native_surface_flags: u32,
    native_material_index: u32,
    native_alpha_cutoff: f32,
    _native_surface_pad: u32,
    model_matrix: mat4x4<f32>,
    model_inv_matrix: mat4x4<f32>,
    clip_minimum_enabled: vec4<f32>,
    clip_maximum: vec4<f32>,
    clip_from_source: mat4x4<f32>,
};

struct PageDispatch {
    source_start: u32,
    source_count: u32,
    selected_count: u32,
    sampling_stride: u32,
};

@group(1) @binding(0)
var<storage, read> source_points: array<u32>;
@group(1) @binding(1)
var<storage, read> source_tables: array<u32>;
@group(1) @binding(2)
var<storage, read_write> points: array<Splat2D>;
@group(1) @binding(3)
var<uniform> page_dispatch: PageDispatch;
{$ if GS_NATIVE_SURFACE $}
@group(1) @binding(4)
var<storage, read_write> surface_attributes: array<GaussianSurfaceAttributes>;
{$ endif $}

@group(2) @binding(0)
{$ if GS_SHADOW_UNSORTED $}
var<storage, read_write> draw_indirect: DrawIndirect;
{$ else $}
var<storage, read_write> sort_infos: SortInfos;
@group(2) @binding(1)
var<storage, read_write> sort_depths: array<u32>;
@group(2) @binding(2)
var<storage, read_write> sort_indices: array<u32>;
{$ endif $}

@group(3) @binding(0)
var<uniform> render_settings: RenderSettings;

fn rgba8_byte(word: u32, channel: u32) -> u32 {
    return (word >> (channel * 8u)) & 0xffu;
}

fn source_point_count() -> u32 {
    return source_points[0];
}

fn selected_source_index(ordinal: u32) -> u32 {
    let page_count = page_dispatch.source_count;
    let selected_count = page_dispatch.selected_count;
    if selected_count >= page_count {
        return ordinal;
    }

    if page_dispatch.sampling_stride != 0u {
        // CPU chooses a stride coprime with page_count, so this is one
        // permutation of the Page. Workset changes only extend or trim that
        // permutation's prefix instead of replacing every selected splat.
        // Both factors are at most 65,535, keeping the product in u32.
        return (ordinal * page_dispatch.sampling_stride) % page_count;
    }

    // SSOG evidence accounting still consumes this exact inverse of its
    // prefix predicate. MGS dispatches use the nested branch above.
    return ((ordinal + 1u) * page_count - 1u) / selected_count;
}

fn covariance_from_quaternion_scale(q: array<f32, 4>, s: vec3<f32>) -> array<f32, 6> {
    let w = q[0];
    let x = q[1];
    let y = q[2];
    let z = q[3];
    let r00 = 1.0 - 2.0 * (y * y + z * z);
    let r01 = 2.0 * (x * y - w * z);
    let r02 = 2.0 * (x * z + w * y);
    let r10 = 2.0 * (x * y + w * z);
    let r11 = 1.0 - 2.0 * (x * x + z * z);
    let r12 = 2.0 * (y * z - w * x);
    let r20 = 2.0 * (x * z - w * y);
    let r21 = 2.0 * (y * z + w * x);
    let r22 = 1.0 - 2.0 * (x * x + y * y);

    let l00 = r00 * s.x;
    let l01 = r01 * s.y;
    let l02 = r02 * s.z;
    let l10 = r10 * s.x;
    let l11 = r11 * s.y;
    let l12 = r12 * s.z;
    let l20 = r20 * s.x;
    let l21 = r21 * s.y;
    let l22 = r22 * s.z;

    return array<f32, 6>(
        l00 * l00 + l01 * l01 + l02 * l02,
        l00 * l10 + l01 * l11 + l02 * l12,
        l00 * l20 + l01 * l21 + l02 * l22,
        l10 * l10 + l11 * l11 + l12 * l12,
        l10 * l20 + l11 * l21 + l12 * l22,
        l20 * l20 + l21 * l21 + l22 * l22,
    );
}

{$ if GS_NATIVE_SURFACE $}
{$ if GS_SHADOW_UNSORTED $}
// Shadow sidecars carry no representative normal or material payload.
{$ else $}
fn inverse_covariance_from_quaternion_scale(
    q: array<f32, 4>,
    s: vec3<f32>,
) -> array<f32, 6> {
    // Sigma = R diag(s^2) R^T, hence Sigma^-1 can reuse the covariance
    // construction with reciprocal scales. The clamp keeps collapsed authored
    // axes finite; the density-gradient fallback handles remaining ambiguity.
    let inverse_scale = vec3<f32>(1.0) / max(abs(s), vec3<f32>(1e-6));
    return covariance_from_quaternion_scale(q, inverse_scale);
}

fn symmetric_matrix_vector(matrix: array<f32, 6>, value: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        matrix[0] * value.x + matrix[1] * value.y + matrix[2] * value.z,
        matrix[1] * value.x + matrix[3] * value.y + matrix[4] * value.z,
        matrix[2] * value.x + matrix[4] * value.y + matrix[5] * value.z,
    );
}

fn oct_encode(normal: vec3<f32>) -> vec2<f32> {
    var encoded = normal / max(abs(normal.x) + abs(normal.y) + abs(normal.z), 1e-12);
    if encoded.z < 0.0 {
        let sign_not_zero = select(
            vec2<f32>(-1.0),
            vec2<f32>(1.0),
            encoded.xy >= vec2<f32>(0.0),
        );
        encoded = vec3<f32>(
            (vec2<f32>(1.0) - abs(encoded.yx)) * sign_not_zero,
            encoded.z,
        );
    }
    return encoded.xy;
}
{$ endif $}
{$ endif $}

fn decode_packed_quaternion(word: u32) -> array<f32, 4> {
    let omitted = word >> 30u;
    let a = (f32(word & 0x3ffu) / 1023.0 * 2.0 - 1.0) * INV_SQRT_2;
    let b = (f32((word >> 10u) & 0x3ffu) / 1023.0 * 2.0 - 1.0) * INV_SQRT_2;
    let c = (f32((word >> 20u) & 0x3ffu) / 1023.0 * 2.0 - 1.0) * INV_SQRT_2;
    let reconstructed = sqrt(max(0.0, 1.0 - (a * a + b * b + c * c)));
    if omitted == 0u {
        return array<f32, 4>(reconstructed, a, b, c);
    }
    if omitted == 1u {
        return array<f32, 4>(a, reconstructed, b, c);
    }
    if omitted == 2u {
        return array<f32, 4>(a, b, reconstructed, c);
    }
    return array<f32, 4>(a, b, c, reconstructed);
}

fn decode_codebook_q16_quaternion(word: u32) -> array<f32, 4> {
    let a = (f32(rgba8_byte(word, 0u)) / 255.0 - 0.5) * sqrt(2.0);
    let b = (f32(rgba8_byte(word, 1u)) / 255.0 - 0.5) * sqrt(2.0);
    let c = (f32(rgba8_byte(word, 2u)) / 255.0 - 0.5) * sqrt(2.0);
    // Runtime assets reject selectors outside this range. Clamp as a final
    // robustness guard for externally supplied/corrupted storage buffers.
    let omitted_index = clamp(rgba8_byte(word, 3u), 252u, 255u) - 252u;
    let omitted = sqrt(max(0.0, 1.0 - (a * a + b * b + c * c)));
    var q = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var source_index = 0u;
    let values = array<f32, 3>(a, b, c);
    for (var component = 0u; component < 4u; component += 1u) {
        if component == omitted_index {
            q[component] = omitted;
        } else {
            q[component] = values[source_index];
            source_index += 1u;
        }
    }
    return q;
}

fn decode_position(index: u32) -> vec3<f32> {
    if GS_SOURCE_ENCODING == GS_MYTH_PACKED_V1 {
        let base = 8u + index * 6u;
        return vec3<f32>(
            bitcast<f32>(source_points[base]),
            bitcast<f32>(source_points[base + 1u]),
            bitcast<f32>(source_points[base + 2u]),
        );
    }

    let position_base = source_points[4] + index * 3u;
    return vec3<f32>(
        bitcast<f32>(source_points[position_base]),
        bitcast<f32>(source_points[position_base + 1u]),
        bitcast<f32>(source_points[position_base + 2u]),
    );
}

fn decode_gaussian(index: u32) -> DecodedGaussian {
    if GS_SOURCE_ENCODING == GS_MYTH_PACKED_V1 {
        let base = 8u + index * 6u;
        let q = decode_packed_quaternion(source_points[base + 3u]);
        let scale_xy = unpack2x16float(source_points[base + 4u]);
        let scale_z_opacity = unpack2x16float(source_points[base + 5u]);
        let scale = vec3<f32>(scale_xy, scale_z_opacity.x);
        return DecodedGaussian(
            scale_z_opacity.y,
            covariance_from_quaternion_scale(q, scale),
            {$ if GS_NATIVE_SURFACE $}
            {$ if GS_SHADOW_UNSORTED $}
            {$ else $}
            inverse_covariance_from_quaternion_scale(q, scale),
            {$ endif $}
            {$ endif $}
        );
    }

    let stream_base = source_points[5] + index * source_points[3];
    let scale_word = source_points[stream_base];
    let quaternion_word = source_points[stream_base + 1u];
    let sh0_word = source_points[stream_base + 2u];
    let scale_codebook = source_tables[3];
    let scale = vec3<f32>(
        bitcast<f32>(source_tables[scale_codebook + rgba8_byte(scale_word, 0u)]),
        bitcast<f32>(source_tables[scale_codebook + rgba8_byte(scale_word, 1u)]),
        bitcast<f32>(source_tables[scale_codebook + rgba8_byte(scale_word, 2u)]),
    );
    let q = decode_codebook_q16_quaternion(quaternion_word);
    return DecodedGaussian(
        f32(rgba8_byte(sh0_word, 3u)) / 255.0,
        covariance_from_quaternion_scale(q, scale),
        {$ if GS_NATIVE_SURFACE $}
        {$ if GS_SHADOW_UNSORTED $}
        {$ else $}
        inverse_covariance_from_quaternion_scale(q, scale),
        {$ endif $}
        {$ endif $}
    );
}

{$ if GS_SHADOW_UNSORTED $}
{$ else $}
fn codebook_rgb(word: u32, codebook_offset: u32) -> vec3<f32> {
    return vec3<f32>(
        bitcast<f32>(source_tables[codebook_offset + rgba8_byte(word, 0u)]),
        bitcast<f32>(source_tables[codebook_offset + rgba8_byte(word, 1u)]),
        bitcast<f32>(source_tables[codebook_offset + rgba8_byte(word, 2u)]),
    );
}

fn resolve_sh_address(point_index: u32) -> ShAddress {
    if GS_SOURCE_ENCODING == GS_MYTH_PACKED_V1 {
        let words_per_record = source_points[3];
        var sh_index = point_index;
        if source_points[4] != 0u {
            sh_index = source_points[source_points[5] + point_index];
        }
        return ShAddress(sh_index * words_per_record, 0u);
    }

    return ShAddress(0u, source_points[5] + point_index * source_points[3]);
}

fn sh_coef(address: ShAddress, coefficient_index: u32) -> vec3<f32> {
    if GS_SOURCE_ENCODING == GS_CODEBOOK_Q16 {
        if coefficient_index == 0u {
            return codebook_rgb(
                source_points[address.codebook_stream_base + 2u],
                source_tables[4],
            );
        }
        let label_word = source_points[address.codebook_stream_base + 3u];
        let label = rgba8_byte(label_word, 0u) | (rgba8_byte(label_word, 1u) << 8u);
        let centroid_word = source_tables[
            source_tables[6] + label * source_tables[2] + coefficient_index - 1u
        ];
        return codebook_rgb(centroid_word, source_tables[5]);
    }

    let half_index = coefficient_index * 3u;
    let a = unpack2x16float(source_tables[address.record_base + half_index / 2u])[half_index % 2u];
    let b_index = half_index + 1u;
    let c_index = half_index + 2u;
    let b = unpack2x16float(source_tables[address.record_base + b_index / 2u])[b_index % 2u];
    let c = unpack2x16float(source_tables[address.record_base + c_index / 2u])[c_index % 2u];
    return vec3<f32>(a, b, c);
}

fn evaluate_sh(dir: vec3<f32>, point_index: u32, sh_degree: u32) -> vec3<f32> {
    let address = resolve_sh_address(point_index);
    var result = SH_C0 * sh_coef(address, 0u);

    if sh_degree > 0u {
        let x = dir.x;
        let y = dir.y;
        let z = dir.z;
        result += -SH_C1 * y * sh_coef(address, 1u)
                + SH_C1 * z * sh_coef(address, 2u)
                - SH_C1 * x * sh_coef(address, 3u);

        if sh_degree > 1u {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            let xy = x * y;
            let yz = y * z;
            let xz = x * z;
            result += SH_C2[0] * xy * sh_coef(address, 4u)
                    + SH_C2[1] * yz * sh_coef(address, 5u)
                    + SH_C2[2] * (2.0 * zz - xx - yy) * sh_coef(address, 6u)
                    + SH_C2[3] * xz * sh_coef(address, 7u)
                    + SH_C2[4] * (xx - yy) * sh_coef(address, 8u);

            if sh_degree > 2u {
                result += SH_C3[0] * y * (3.0 * xx - yy) * sh_coef(address, 9u)
                        + SH_C3[1] * xy * z * sh_coef(address, 10u)
                        + SH_C3[2] * y * (4.0 * zz - xx - yy) * sh_coef(address, 11u)
                        + SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh_coef(address, 12u)
                        + SH_C3[4] * x * (4.0 * zz - xx - yy) * sh_coef(address, 13u)
                        + SH_C3[5] * z * (xx - yy) * sh_coef(address, 14u)
                        + SH_C3[6] * x * (xx - 3.0 * yy) * sh_coef(address, 15u);

                {{ sh4_evaluation }}
            }
        }
    }
    return result + 0.5;
}
{$ endif $}

fn safe_normalize(v: vec2<f32>) -> vec2<f32> {
    let len_sq = dot(v, v);
    if len_sq > 1e-12 {
        return v * inverseSqrt(len_sq);
    }
    return vec2<f32>(1.0, 0.0);
}

{$ if GS_SHADOW_UNSORTED $}
{$ else $}
fn safe_normalize3(v: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if len_sq > 1e-12 {
        return v * inverseSqrt(len_sq);
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

fn world_to_model_rotation_direction(direction_world: vec3<f32>) -> vec3<f32> {
    // KHR SH follows only the rotation component of the node transform. Strip
    // positive scale from the model columns and orthogonalize their small
    // floating-point drift; applying the full inverse would skew the viewing
    // direction under non-uniform scale.
    let axis_x = safe_normalize3(render_settings.model_matrix[0].xyz);
    let model_y = render_settings.model_matrix[1].xyz;
    let axis_y = safe_normalize3(model_y - axis_x * dot(model_y, axis_x));
    var axis_z = safe_normalize3(cross(axis_x, axis_y));
    if dot(axis_z, render_settings.model_matrix[2].xyz) < 0.0 {
        axis_z = -axis_z;
    }
    return vec3<f32>(
        dot(direction_world, axis_x),
        dot(direction_world, axis_y),
        dot(direction_world, axis_z),
    );
}
{$ endif $}

fn finite_f32(value: f32) -> bool {
    // Naga does not expose isNan/isInf. NaN is unequal to itself, while both
    // infinities exceed the largest finite IEEE-754 f32 after abs().
    let max_finite = bitcast<f32>(0x7f7fffffu);
    return value == value && abs(value) <= max_finite;
}

fn finite_vec2(value: vec2<f32>) -> bool {
    return finite_f32(value.x) && finite_f32(value.y);
}

fn finite_vec3(value: vec3<f32>) -> bool {
    return finite_f32(value.x) && finite_f32(value.y) && finite_f32(value.z);
}

fn finite_vec4(value: vec4<f32>) -> bool {
    return finite_vec3(value.xyz) && finite_f32(value.w);
}

fn srgb_eotf_component(encoded: f32) -> f32 {
    if encoded <= 0.04045 {
        return encoded / 12.92;
    }
    return pow((encoded + 0.055) / 1.055, 2.4);
}

fn srgb_eotf(encoded: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_eotf_component(encoded.r),
        srgb_eotf_component(encoded.g),
        srgb_eotf_component(encoded.b),
    );
}

fn srgb_oetf_component(linear: f32) -> f32 {
    if linear <= 0.0031308 {
        return 12.92 * linear;
    }
    return 1.055 * pow(linear, 1.0 / 2.4) - 0.055;
}

fn srgb_oetf(linear: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_oetf_component(linear.r),
        srgb_oetf_component(linear.g),
        srgb_oetf_component(linear.b),
    );
}

fn reveal_hash(position: vec3<f32>) -> f32 {
    // Position identity survives page and LOD replacement, whereas a dispatch
    // index is page-local and would make resident transitions visibly flash.
    var p = fract(position * 0.1031);
    p += dot(p, p.yzx + vec3<f32>(33.33));
    return fract((p.x + p.y) * p.z);
}

fn reveal_dot_identity_hash(position: vec3<f32>, physical_page_index: u32) -> f32 {
    // Codebook pages may decode many splats to the same quantized center.
    // Mix that stable content with the physical Page's authored source index
    // (`source_start + segment_index`) so
    // coincident splats do not enter or leave the presentation as one group.
    // Neither input depends on frame order, workset permutation, or the
    // physical address assigned when a Page is reloaded.
    var hash = physical_page_index ^ bitcast<u32>(position.x);
    hash = hash * 0x7feb352du + bitcast<u32>(position.y);
    hash = hash * 0x846ca68bu + bitcast<u32>(position.z);
    hash ^= hash >> 16u;
    hash *= 0x7feb352du;
    hash ^= hash >> 15u;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16u;
    return f32(hash >> 8u) * (1.0 / 16777216.0);
}

fn reserve_output_splat() -> u32 {
    {$ if GS_SHADOW_UNSORTED $}
    // The CPU-selected candidate count is bounded by workset capacity and
    // projection only removes candidates. Completion of this compute pass is
    // the storage-to-indirect synchronization point for the following draw.
    return atomicAdd(&draw_indirect.instance_count, 1u);
    {$ else $}
    // CPU page selection assigns at most `capacity` candidates to this
    // instance, and frustum culling can only reduce that count. A single
    // atomic add is therefore sufficient. Do not turn this into a CAS retry
    // loop: every visible splat contends on this one global counter.
    let output_index = atomicAdd(&sort_infos.keys_size, 1u);
    if (output_index % GS_SORT_KEYS_PER_WG) == 0u {
        atomicAdd(&sort_infos.dispatch_x, 1u);
    }
    return output_index;
    {$ endif $}
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ordinal = gid.x;
    if ordinal >= page_dispatch.selected_count {
        return;
    }
    if GS_PRESENTATION_MODE == GS_PRESENTATION_RADIAL_REVEAL
        && render_settings.reveal_center_radius.w <= 0.0 {
        return;
    }
    if GS_PRESENTATION_MODE == GS_PRESENTATION_GRID_REVEAL
        && render_settings.reveal_shape.w <= 0.0 {
        return;
    }
    let segment_index = selected_source_index(ordinal);
    let index = page_dispatch.source_start + segment_index;
    if index < page_dispatch.source_start || index >= source_point_count() {
        return;
    }

    let focal = u_render_state.focal;
    let viewport = u_render_state.viewport;
    var source_position = decode_position(index);
    // Inclusive center membership is evaluated before any reveal motion.
    // Every dispatch (including future LOD pages and shadow views) uses the
    // current instance filter; source storage remains immutable.
    if (render_settings.clip_minimum_enabled.w > 0.0) {
        let clip_position = (render_settings.clip_from_source * vec4<f32>(source_position, 1.0)).xyz;
        if (any(clip_position < render_settings.clip_minimum_enabled.xyz) ||
            any(clip_position > render_settings.clip_maximum.xyz)) {
            return;
        }
    }
    let source_identity_position = source_position;
    var reveal_scale = 1.0;
    var reveal_opacity = 1.0;
    var reveal_tint_weight = 0.0;
    var reveal_additive_weight = 0.0;
    var reveal_tint_linear = render_settings.reveal_tint_strength.xyz;
    var reveal_additive_tint_linear = render_settings.reveal_extra.xyz;
    var reveal_source_color = false;
    var radial_shape_phase = 1.0;
    var radial_dot_parameter_scale = 1.0;
    var radial_spherical_dots = false;
    var grid_shape_phase = 1.0;
    var grid_is_moving = false;
    if GS_PRESENTATION_MODE == GS_PRESENTATION_RADIAL_REVEAL {
        let center = render_settings.reveal_center_radius.xyz;
        let dot_radius = render_settings.reveal_center_radius.w;
        let up = render_settings.reveal_up_band_width.xyz;
        let visual_band_width = render_settings.reveal_shape.w;
        let shape_band_width = render_settings.reveal_band_widths.x;
        let radial_delta = source_position - center;
        let radial_distance_squared = dot(radial_delta, radial_delta);
        let flags = render_settings.presentation_flags;
        let delayed_dual_wave = (flags & GS_RADIAL_DELAYED_DUAL_WAVE) != 0u;
        radial_spherical_dots = (flags & GS_RADIAL_SPHERICAL_DOTS) != 0u;

        // Both radial profiles use an inward-only leading edge. Besides
        // preserving CompactBand exactly, this keeps every active DualWave
        // splat inside the authored end radius without spending another
        // uniform lane on a duplicate bound.
        if !finite_f32(radial_distance_squared) {
            return;
        }
        let dot_radius_squared = dot_radius * dot_radius;
        let squared_radius_is_usable =
            finite_f32(dot_radius_squared) && dot_radius_squared > 0.0;
        if squared_radius_is_usable
            && radial_distance_squared >= dot_radius_squared {
            return;
        }
        let radial_distance = sqrt(max(radial_distance_squared, 0.0));
        if !squared_radius_is_usable && radial_distance >= dot_radius {
            // Preserve the exact linear comparison when squaring a valid
            // radius would underflow to zero or overflow to infinity.
            return;
        }
        let dot_phase = clamp(
            (dot_radius - radial_distance) / visual_band_width,
            0.0,
            1.0,
        );
        var dot_tint_weight = 0.0;
        var lift_tint_weight = 0.0;

        if delayed_dual_wave {
            let restore_active = (flags & GS_RADIAL_RESTORE_ACTIVE) != 0u;
            let restore_radius = render_settings.reveal_up_band_width.w;
            let fully_restored = restore_active
                && radial_distance <= restore_radius - 2.0 * shape_band_width
                && radial_distance <= dot_radius - visual_band_width;
            if fully_restored {
                // This region is mathematically identical to the source:
                // opacity/scale/shape are restored and both highlights are
                // zero. Avoid the dual-wave math and the spherical covariance
                // path while retaining the splat itself.
                reveal_source_color = true;
                radial_spherical_dots = false;
            } else {
                // Dots persist between the two fronts. Colour remains a
                // narrow highlight at the leading edge rather than tinting
                // that entire coarse interval.
                var restore_phase = 0.0;
                var lift_wave = 0.0;
                if restore_active {
                    let distance_to_restore = abs(radial_distance - restore_radius);
                    // Match the reference's two-unit shape restoration when the
                    // authored band is one unit, while keeping that transition
                    // proportional for differently scaled scenes.
                    let restore_width = 2.0 * shape_band_width;
                    restore_phase = smoothstep(
                        0.0,
                        1.0,
                        clamp((restore_radius - radial_distance) / restore_width, 0.0, 1.0),
                    );
                    let normalized_lift_distance =
                        clamp(distance_to_restore / visual_band_width, 0.0, 1.0);
                    if normalized_lift_distance < 1.0 {
                        lift_wave = (1.0 - normalized_lift_distance)
                            * sin(PI * normalized_lift_distance);
                    }
                    // The lift highlight is deliberately asymmetric: it extends
                    // farther into the restored interior than ahead of the wave.
                    if radial_distance >= restore_radius - 1.5 * visual_band_width
                        && radial_distance <= restore_radius + 0.5 * visual_band_width {
                        let normalized_tint_distance = clamp(
                            distance_to_restore / (1.5 * visual_band_width),
                            0.0,
                            1.0,
                        );
                        lift_tint_weight =
                            1.0 - smoothstep(0.0, 1.0, normalized_tint_distance);
                    }
                }

                var oscillation = 0.0;
                let oscillation_amplitude = render_settings.reveal_shape.z;
                if oscillation_amplitude > 0.0
                    && (!restore_active
                        || radial_distance > restore_radius - 1.5 * visual_band_width) {
                    let random_phase = reveal_hash(source_position) * TAU;
                    oscillation = oscillation_amplitude
                        * sin(random_phase + render_settings.reveal_phase * 3.0);
                }
                source_position += up * (
                    render_settings.reveal_shape.x * lift_wave + oscillation
                );
                // Match the characteristic leading-wave pulse without another
                // uniform. The parameter approaches 2x immediately inside the
                // authored front, then settles smoothly to its 1x dot plateau.
                if dot_phase < 1.0 {
                    radial_dot_parameter_scale =
                        2.0 - smoothstep(0.0, 1.0, dot_phase);
                    reveal_opacity = smoothstep(0.0, 0.12, dot_phase);
                    dot_tint_weight = 1.0 - smoothstep(0.0, 1.0, dot_phase);
                }
                if radial_spherical_dots {
                    radial_shape_phase = restore_phase;
                } else {
                    reveal_scale = mix(
                        render_settings.reveal_shape.y * radial_dot_parameter_scale,
                        1.0,
                        restore_phase,
                    );
                }
                if lift_tint_weight > 0.0 {
                    // The restore highlight owns overlap with the leading tint,
                    // matching the reference's red-over-cyan priority.
                    dot_tint_weight = 0.0;
                }
            }
        } else {
            // CompactBand is the original Myth radial reveal: its dot and
            // restore stages occupy one narrow moving band.
            let restore_phase = smoothstep(0.28, 1.0, dot_phase);
            let lift_wave = sin(PI * restore_phase);
            let random_phase = reveal_hash(source_position) * TAU;
            let progress_phase = render_settings.reveal_phase * TAU * 3.0;
            let lift = render_settings.reveal_shape.x * lift_wave;
            let oscillation = render_settings.reveal_shape.z
                * sin(random_phase + progress_phase) * lift_wave;
            source_position += up * (lift + oscillation);
            if radial_spherical_dots {
                radial_shape_phase = restore_phase;
            } else {
                reveal_scale = mix(
                    render_settings.reveal_shape.y,
                    1.0,
                    restore_phase,
                );
            }
            reveal_opacity = smoothstep(0.0, 0.12, dot_phase);
            dot_tint_weight = 1.0 - restore_phase;
            lift_tint_weight = lift_wave;
        }

        let authored_keep = render_settings.reveal_band_widths.y;
        if authored_keep < 1.0
            && radial_spherical_dots
            && radial_shape_phase < 1.0 {
            // Source position is a stable content identity across frames and
            // the physical-Page authored index separates coincident centers.
            // Releasing a nested prefix of that fixed hash population avoids
            // temporal sparkle while restore converges to every source splat.
            let restore_release = smoothstep(0.0, 1.0, radial_shape_phase);
            let effective_keep = authored_keep
                + (1.0 - authored_keep) * restore_release;
            if reveal_dot_identity_hash(source_identity_position, index)
                >= effective_keep {
                return;
            }
        }

        if !reveal_source_color {
            let additive_tint = (flags & GS_RADIAL_ADDITIVE_TINT) != 0u;
            let dot_strength = render_settings.reveal_tint_strength.w;
            let lift_strength = render_settings.reveal_extra.w;
            let dot_tint_amount = dot_strength * dot_tint_weight;
            let lift_tint_amount = lift_strength * lift_tint_weight;
            if additive_tint {
                if dot_tint_amount > 0.0 || lift_tint_amount > 0.0 {
                    reveal_additive_tint_linear =
                        render_settings.reveal_tint_strength.xyz * dot_tint_amount
                        + render_settings.reveal_extra.xyz * lift_tint_amount;
                    reveal_additive_weight = 1.0;
                } else {
                    // Shape changes do not require a gamma/linear round trip
                    // when neither highlight contributes any colour.
                    reveal_source_color = true;
                }
            } else if lift_tint_amount > dot_tint_amount {
                reveal_tint_linear = render_settings.reveal_extra.xyz;
                reveal_tint_weight = lift_tint_amount;
            } else {
                reveal_tint_linear = render_settings.reveal_tint_strength.xyz;
                reveal_tint_weight = dot_tint_amount;
            }
            if !additive_tint && reveal_tint_weight <= 0.0 {
                reveal_source_color = true;
            }
        }
    } else if GS_PRESENTATION_MODE == GS_PRESENTATION_GRID_REVEAL {
        let progress = render_settings.reveal_shape.w;
        if progress <= 0.0 {
            // The deterministic zero endpoint is fully hidden regardless of
            // block count, delay, or whether a block center equals the origin.
            return;
        } else if progress >= 1.0 {
            // The script reference disables its shader at completion. Keep
            // this specialization deterministic by explicitly reproducing
            // the baseline path at progress one.
            reveal_source_color = true;
        } else {
            let center = render_settings.reveal_center_radius.xyz;
            let effect_time = render_settings.reveal_center_radius.w;
            let block_count = render_settings.reveal_up_band_width.x;
            let block_size = render_settings.reveal_up_band_width.y;
            let delay = render_settings.reveal_up_band_width.z;
            let duration = render_settings.reveal_up_band_width.w;
            let offset = source_position - center;
            let block_index = floor(
                offset / block_size + vec3<f32>(block_count * 0.5)
            );
            let block_center = (
                block_index
                    - vec3<f32>(block_count * 0.5)
                    + vec3<f32>(0.5)
            ) * block_size + center;
            let block_distance = length(block_center - center);
            if !finite_f32(block_distance) {
                return;
            }
            let start_time = block_distance * delay;
            let end_time = start_time + duration;
            let time_since_landing = effect_time - end_time;

            // end_radius is the affected-region boundary. Outside blocks stay
            // hidden for the entire active effect and return only when
            // progress one selects the exact baseline presentation.
            if block_distance > render_settings.reveal_shape.z {
                return;
            }

            // Rotation/scale modification in the reference returns to the
            // source covariance after a fixed 0.3-second landing morph.
            if time_since_landing < 0.3 {
                // Blocks whose turn has not started are hidden while the
                // specialized effect is live.
                if effect_time < start_time {
                    return;
                }
                if effect_time < end_time {
                    let flight_progress =
                        clamp((effect_time - start_time) / duration, 0.0, 1.0);
                    source_position = mix(center, source_position, flight_progress);
                    grid_shape_phase = 0.0;
                    grid_is_moving = true;
                } else {
                    grid_shape_phase = clamp(time_since_landing / 0.3, 0.0, 1.0);
                }
            }

            if effect_time >= start_time {
                if time_since_landing < 0.0 {
                    reveal_tint_weight = render_settings.reveal_tint_strength.w;
                } else {
                    let land_duration = render_settings.reveal_shape.y;
                    if land_duration > 0.0 && time_since_landing < land_duration {
                        reveal_additive_weight =
                            1.0 - time_since_landing / land_duration;
                    }
                }
            }
        }
    }

    let world_pos = render_settings.model_matrix * vec4<f32>(source_position, 1.0);
    let camspace = u_render_state.view_matrix * world_pos;
    let pos2d = u_render_state.projection_matrix * camspace;
    let is_orthographic = abs(u_render_state.projection_matrix[3][3]) > 0.5;
    var behind_projection = camspace.z >= 0.0;
    {$ if GS_STANDARD_Z $}
    // A directional CSM orthographic volume may deliberately extend behind
    // its constructed eye to include off-frustum casters.
    if is_orthographic {
        behind_projection = false;
    }
    {$ endif $}

    // A Gaussian whose center is between the camera and the near plane can
    // still cover visible pixels. Perspective projections reject centers
    // behind the eye (and the singular camera plane), then clamp raster depth
    // independently. Orthographic CSM volumes may legally extend behind their
    // constructed eye, so their standard-Z clip range is the sole depth gate.
    // Viewport culling must wait until the projected footprint is known.
    if !finite_vec4(world_pos) || !finite_vec4(camspace) || !finite_vec4(pos2d)
        || pos2d.w <= 0.0 || behind_projection {
        return;
    }
    let center_ndc = pos2d.xy / pos2d.w;
    let raw_center_depth = pos2d.z / pos2d.w;
    let raster_depth = clamp(raw_center_depth, 0.0, 1.0);
    if !finite_vec2(center_ndc) || !finite_f32(raw_center_depth) {
        return;
    }
    {$ if GS_STANDARD_Z $}
    // Shadow projections use conventional near=0/far=1 depth. A center before
    // the near plane can still have a footprint crossing into the frustum, so
    // retain it and clamp only its raster depth above. A center beyond the far
    // plane cannot contribute and must not be clamped to the clear value 1:
    // doing so would create false far-plane occluders in a LessEqual atlas.
    if raw_center_depth > 1.0 {
        return;
    }
    {$ else $}
    // Main-view perspective uses infinite reverse-Z, so every finite center
    // in front of the camera has positive depth. Orthographic cameras retain
    // a finite far plane; reject centers beyond it instead of clamping them
    // onto depth zero. Values above one are intentionally retained so a
    // near-plane-crossing footprint can still contribute visible pixels.
    if raw_center_depth < 0.0 {
        return;
    }
    let camera_delta = world_pos.xyz - u_render_state.camera_position;
    let camera_distance_sq = dot(camera_delta, camera_delta);
    if !finite_f32(camera_distance_sq) {
        return;
    }
    {$ endif $}

    let source = decode_gaussian(index);
    var opacity = source.opacity * reveal_opacity;
    let cov_sparse = source.covariance;
    let scaling = render_settings.gaussian_scaling * reveal_scale;
    let radial_spherical_active =
        GS_PRESENTATION_MODE == GS_PRESENTATION_RADIAL_REVEAL
        && radial_spherical_dots
        && radial_shape_phase < 1.0;
    var spherical_covariance = mat3x3<f32>(
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
    );
    if radial_spherical_active {
        // The spherical mode uses an absolute source-space dot size. The
        // optional clamp prevents small source splats from growing during the
        // coarse phase. CompactBand and DelayedDualWave share this covariance
        // path; only their independently computed shape phase differs.
        let authored_spherical_size =
            render_settings.reveal_shape.y * radial_dot_parameter_scale;
        var spherical_variance = authored_spherical_size * authored_spherical_size;
        if (render_settings.presentation_flags
                & GS_RADIAL_CLAMP_DOTS_TO_SOURCE) != 0u {
            let original_variance = max(
                0.0,
                (cov_sparse[0] + cov_sparse[3] + cov_sparse[5]) / 3.0,
            );
            spherical_variance = min(spherical_variance, original_variance);
        }
        if spherical_variance <= 0.0 && radial_shape_phase <= 0.0 {
            return;
        }
        let scaled_spherical_variance = spherical_variance
            * render_settings.gaussian_scaling
            * render_settings.gaussian_scaling;
        spherical_covariance = mat3x3<f32>(
            scaled_spherical_variance, 0.0, 0.0,
            0.0, scaled_spherical_variance, 0.0,
            0.0, 0.0, scaled_spherical_variance,
        );
    }
    var Vrk: mat3x3<f32>;
    if radial_spherical_active && radial_shape_phase <= 0.0 {
        // The broad dot plateau needs no source covariance at all. Deferring
        // that matrix construction is material for multi-million-splat scenes.
        Vrk = spherical_covariance;
    } else {
        Vrk = mat3x3<f32>(
            cov_sparse[0], cov_sparse[1], cov_sparse[2],
            cov_sparse[1], cov_sparse[3], cov_sparse[4],
            cov_sparse[2], cov_sparse[4], cov_sparse[5]
        ) * scaling * scaling;
        if radial_spherical_active {
            Vrk = mat3x3<f32>(
                mix(spherical_covariance[0], Vrk[0], radial_shape_phase),
                mix(spherical_covariance[1], Vrk[1], radial_shape_phase),
                mix(spherical_covariance[2], Vrk[2], radial_shape_phase),
            );
        }
    }
    if GS_PRESENTATION_MODE == GS_PRESENTATION_GRID_REVEAL
        && grid_shape_phase < 1.0 {
        // Trace(covariance) is the sum of squared source scales, so this
        // exactly matches PlayCanvas's RMS size without decoding eigenvectors.
        let original_size = sqrt(max(
            0.0,
            (cov_sparse[0] + cov_sparse[3] + cov_sparse[5]) / 3.0,
        ));
        var spherical_size = mix(
            render_settings.reveal_shape.x,
            original_size,
            grid_shape_phase,
        );
        if grid_is_moving {
            spherical_size = min(render_settings.reveal_shape.x, original_size);
        }
        if spherical_size <= 0.0 && grid_shape_phase <= 0.0 {
            return;
        }
        let spherical_variance = spherical_size * spherical_size;
        let spherical_covariance = mat3x3<f32>(
            spherical_variance, 0.0, 0.0,
            0.0, spherical_variance, 0.0,
            0.0, 0.0, spherical_variance,
        ) * render_settings.gaussian_scaling * render_settings.gaussian_scaling;
        Vrk = mat3x3<f32>(
            mix(spherical_covariance[0], Vrk[0], grid_shape_phase),
            mix(spherical_covariance[1], Vrk[1], grid_shape_phase),
            mix(spherical_covariance[2], Vrk[2], grid_shape_phase),
        );
    }

    var J: mat3x3<f32>;
    if is_orthographic {
        // Orthographic rays are parallel, so screen-space scale is independent
        // of depth and the perspective x/z and y/z terms disappear.
        J = mat3x3<f32>(
            focal.x, 0.0, 0.0,
            0.0, focal.y, 0.0,
            0.0, 0.0, 0.0
        );
    } else {
        // Match PlayCanvas's finite projection policy near the camera. The
        // center still uses its true clip position; only the Jacobian avoids
        // the z=0 singularity before the footprint cap below.
        let projection_z = min(camspace.z, -GS_MIN_PROJECTIVE_DEPTH);
        J = mat3x3<f32>(
            focal.x / projection_z, 0.0, -(focal.x * camspace.x) / (projection_z * projection_z),
            0.0, focal.y / projection_z, -(focal.y * camspace.y) / (projection_z * projection_z),
            0.0, 0.0, 0.0
        );
    }
    let view_linear = mat3x3<f32>(
        u_render_state.view_matrix[0].xyz,
        u_render_state.view_matrix[1].xyz,
        u_render_state.view_matrix[2].xyz
    );
    let model_linear = mat3x3<f32>(
        render_settings.model_matrix[0].xyz,
        render_settings.model_matrix[1].xyz,
        render_settings.model_matrix[2].xyz
    );
    let W = transpose(view_linear * model_linear);
    let T = W * J;
    let cov = transpose(T) * Vrk * T;

    // Source adapters and MYTH_gaussian_filtering may request authored
    // screen-space low-pass variance. The base KHR ellipse kernel itself adds
    // no variance or opacity compensation.
    let kernel_size = render_settings.kernel_size * 0.25;
    if render_settings.mip_splatting != 0u {
        let det_0 = cov[0][0] * cov[1][1] - cov[0][1] * cov[0][1];
        let det_1 = (cov[0][0] + kernel_size) * (cov[1][1] + kernel_size)
            - cov[0][1] * cov[0][1];
        let coefficient = select(0.0, sqrt(max(det_0 / det_1, 0.0)), det_1 > 0.0);
        opacity *= coefficient;
    }

    // Limit the finite three-sigma support in pixel space before converting
    // its axes to f16. Uniform covariance scaling preserves anisotropy under
    // the implementation safety cap.
    var projected_covariance = vec3<f32>(
        cov[0][0] + kernel_size,
        cov[0][1],
        cov[1][1] + kernel_size,
    );
    if !finite_vec3(projected_covariance) || !finite_f32(opacity)
        || projected_covariance.x < 0.0 || projected_covariance.z < 0.0 {
        return;
    }
    let max_footprint_pixels = min(
        GS_MAX_FOOTPRINT_PIXELS,
        min(viewport.x, viewport.y),
    );
    if !finite_f32(max_footprint_pixels) || max_footprint_pixels <= 0.0 {
        return;
    }
    // sqrt first so multiplying by the three-sigma support cannot overflow
    // merely because the otherwise finite covariance diagonal is large.
    let uncapped_extent_pixels = 3.0 * sqrt(max(
        projected_covariance.xz,
        vec2<f32>(0.0),
    ));
    if !finite_vec2(uncapped_extent_pixels) {
        return;
    }
    let footprint_scale = max(
        1.0,
        max(uncapped_extent_pixels.x, uncapped_extent_pixels.y)
            / max_footprint_pixels,
    );
    let inverse_footprint_scale = 1.0 / footprint_scale;
    projected_covariance *= inverse_footprint_scale * inverse_footprint_scale;

    let diagonal1 = projected_covariance.x;
    let off_diagonal = projected_covariance.y;
    let diagonal2 = projected_covariance.z;
    let mid = 0.5 * (diagonal1 + diagonal2);
    let radius = length(vec2<f32>((diagonal1 - diagonal2) / 2.0, off_diagonal));
    let lambda1 = mid + radius;
    let lambda2 = max(mid - radius, 0.0);
    if !finite_f32(lambda1) || !finite_f32(lambda2) || lambda1 < 0.0 {
        return;
    }
    let diagonal_vector = safe_normalize(vec2<f32>(off_diagonal, lambda1 - diagonal1));
    // The stored axes are one projected standard deviation. Raster shaders
    // multiply them by the KHR local support radius of three.
    let max_axis_pixels = max_footprint_pixels / 3.0;
    let axis1_pixels = min(sqrt(lambda1), max_axis_pixels);
    let axis2_pixels = min(sqrt(lambda2), max_axis_pixels);
    let v1 = axis1_pixels * diagonal_vector;
    let v2 = axis2_pixels * vec2<f32>(diagonal_vector.y, -diagonal_vector.x);
    if !finite_vec2(v1) || !finite_vec2(v2) {
        return;
    }

    // Exact axis-aligned bounds of A*q for the circular finite kernel
    // |q| <= 3. Convert the pixel half-extent to NDC before rejecting a center
    // outside the viewport; a fixed center-only margin drops visible splats.
    let footprint_extent_pixels = 3.0 * vec2<f32>(
        length(vec2<f32>(v1.x, v2.x)),
        length(vec2<f32>(v1.y, v2.y)),
    );
    let footprint_extent_ndc = 2.0 * footprint_extent_pixels / viewport;
    if !finite_vec2(footprint_extent_ndc)
        || any(abs(center_ndc) > vec2<f32>(1.0) + footprint_extent_ndc) {
        return;
    }

    {$ if GS_SHADOW_UNSORTED $}
    // The shadow raster reads only opacity from Splat2D's packed BA lane.
    // Avoid SH/table traffic and every appearance-domain conversion here.
    let packed_color_0 = 0u;
    let packed_color_1 = pack2x16float(vec2<f32>(0.0, opacity));
    let output_token = 0u;
    {$ else $}
    let dir_world = safe_normalize3(world_pos.xyz - u_render_state.camera_position);
    let dir_source = safe_normalize3(world_to_model_rotation_direction(dir_world));
    let evaluated_color = evaluate_sh(dir_source, index, render_settings.max_sh_deg);
    // Splat2D stores RGB in f16. Fail closed on NaN and saturate before packing
    // so an extreme SH fit cannot introduce Inf into the accumulation target.
    let finite_color = select(vec3<f32>(0.0), evaluated_color, evaluated_color == evaluated_color);
    var workset_color: vec3<f32>;
    if GS_PRESENTATION_MODE == GS_PRESENTATION_NONE || reveal_source_color {
        if render_settings.compositing_domain_flag == GS_COMPOSITING_REFERENCE_ENCODED {
            if render_settings.color_space_flag == GS_COLOR_SPACE_SRGB_REC709_DISPLAY {
                // ReferenceEncoded resolves the completed layer through the
                // exact sRGB EOTF.
                // Bound the encoded input so that later conversion stays finite in
                // the RGBA16F scene target without imposing an LDR clamp at one.
                workset_color = clamp(
                    finite_color,
                    vec3<f32>(0.0),
                    vec3<f32>(SRGB_F16_INPUT_MAX),
                );
            } else {
                let linear_color = clamp(finite_color, vec3<f32>(0.0), vec3<f32>(F16_MAX));
                workset_color = srgb_oetf(linear_color);
            }
        } else if render_settings.color_space_flag == GS_COLOR_SPACE_SRGB_REC709_DISPLAY {
            let encoded_color = clamp(
                finite_color,
                vec3<f32>(0.0),
                vec3<f32>(SRGB_F16_INPUT_MAX),
            );
            workset_color = srgb_eotf(encoded_color);
        } else {
            workset_color = clamp(finite_color, vec3<f32>(0.0), vec3<f32>(F16_MAX));
        }
    } else {
        // Presentation tint is defined in scene-linear space. Convert source
        // appearance before blending, then encode only the completed result
        // for the active workset domain. In particular, ReferenceEncoded does
        // not accidentally blend a linear tint into sRGB-encoded RGB.
        var linear_color: vec3<f32>;
        if render_settings.color_space_flag == GS_COLOR_SPACE_SRGB_REC709_DISPLAY {
            linear_color = srgb_eotf(
                clamp(finite_color, vec3<f32>(0.0), vec3<f32>(SRGB_F16_INPUT_MAX)),
            );
        } else {
            linear_color = clamp(finite_color, vec3<f32>(0.0), vec3<f32>(F16_MAX));
        }
        let tint_linear = clamp(
            reveal_tint_linear,
            vec3<f32>(0.0),
            vec3<f32>(F16_MAX),
        );
        linear_color = clamp(
            mix(linear_color, tint_linear, reveal_tint_weight),
            vec3<f32>(0.0),
            vec3<f32>(F16_MAX),
        );
        if reveal_additive_weight > 0.0 {
            let additive_tint = clamp(
                reveal_additive_tint_linear,
                vec3<f32>(0.0),
                vec3<f32>(F16_MAX),
            );
            linear_color = clamp(
                linear_color + additive_tint * reveal_additive_weight,
                vec3<f32>(0.0),
                vec3<f32>(F16_MAX),
            );
        }
        if render_settings.compositing_domain_flag == GS_COMPOSITING_REFERENCE_ENCODED {
            workset_color = srgb_oetf(linear_color);
        } else {
            workset_color = linear_color;
        }
    }
    workset_color = min(workset_color, vec3<f32>(F16_MAX));
    let color = vec4<f32>(workset_color, opacity);
    let packed_color_0 = pack2x16float(color.rg);
    let packed_color_1 = pack2x16float(color.ba);
    let output_token = render_settings.pick_token;
    {$ endif $}

    let v = vec4<f32>(v1 / viewport, v2 / viewport);
    if !finite_vec4(v) {
        return;
    }
    let store_index = reserve_output_splat();
    points[store_index] = Splat2D(
        center_ndc,
        pack2x16float(v.xy),
        pack2x16float(v.zw),
        raster_depth,
        packed_color_0,
        packed_color_1,
        output_token,
    );
    {$ if GS_NATIVE_SURFACE $}
    {$ if GS_SHADOW_UNSORTED $}
    // The depth-only consumer needs only a valid record and the local alpha
    // cutoff. Normal and material lanes are deliberately canonical zeroes.
    surface_attributes[store_index] = GaussianSurfaceAttributes(
        0u,
        0u,
        render_settings.native_alpha_cutoff,
        1u,
    );
    {$ else $}
    // Every splat in a native workset participates in the surface depth
    // barrier. A radiance-only foreground therefore writes material zero and
    // prevents a native-lit surface behind it from leaking through.
    var surface = GaussianSurfaceAttributes(
        0u,
        0u,
        render_settings.native_alpha_cutoff,
        1u,
    );
    if render_settings.native_surface_flags != 0u {
        let camera_source = (
            render_settings.model_inv_matrix
                * vec4<f32>(u_render_state.camera_position, 1.0)
        ).xyz;
        // Representative max-density-plane normal: inverse-covariance density
        // gradient Sigma^-1 (mu - camera_origin), not a covariance eigenaxis.
        let density_gradient_source = symmetric_matrix_vector(
            source.inverse_covariance,
            source_position - camera_source,
        );
        let normal_matrix = transpose(mat3x3<f32>(
            render_settings.model_inv_matrix[0].xyz,
            render_settings.model_inv_matrix[1].xyz,
            render_settings.model_inv_matrix[2].xyz,
        ));
        var normal_world = normal_matrix * density_gradient_source;
        let stable_fallback = safe_normalize3(
            u_render_state.camera_position - world_pos.xyz
        );
        if !finite_vec3(normal_world) || dot(normal_world, normal_world) <= 1e-12 {
            normal_world = stable_fallback;
        } else {
            normal_world = safe_normalize3(normal_world);
            if dot(normal_world, stable_fallback) < 0.0 {
                normal_world = -normal_world;
            }
        }
        surface = GaussianSurfaceAttributes(
            pack2x16snorm(oct_encode(normal_world)),
            render_settings.native_material_index,
            render_settings.native_alpha_cutoff,
            1u | 2u,
        );
    }
    surface_attributes[store_index] = surface;
    {$ endif $}
    {$ endif $}
    {$ if GS_SHADOW_UNSORTED $}
    // Shadow raster pulls the compact splat and sidecar directly with
    // instance_index. Depth32Float + LessEqual and the local alpha cut make
    // the result independent of submission order.
    {$ else $}
    {$ if GS_STANDARD_Z $}
    // Standard-Z shadow views sort their clamped [0, 1] raster depth. CSM
    // orthographic volumes may include valid points behind the constructed
    // eye, for which -camspace.z is negative and cannot be radix-sorted by its
    // raw f32 bits. Depth order is not required by the depth-only raster, but
    // retaining a deterministic near-to-far permutation preserves the shared
    // workset/index contract.
    sort_depths[store_index] = bitcast<u32>(raster_depth);
    {$ else $}
    // Positive f32 bit patterns preserve numeric order. Invert every bit so
    // the ascending radix implementation emits KHR camera-distance order from
    // farthest to nearest (back-to-front). Squared distance is monotonic with
    // the specified vector length and avoids an unnecessary square root.
    sort_depths[store_index] = ~bitcast<u32>(camera_distance_sq);
    {$ endif $}
    sort_indices[store_index] = store_index;
    {$ endif $}
}
