{$ include 'core/full_screen_vertex' $}
{$ include 'modules/depth' $}

{{ struct_definitions }}
{{ binding_code }}
{{ scene_lighting_structs }}

override SSGI_ATROUS_STEP_SIZE: u32 = 1u;

@group(1) @binding(0) var t_indirect: texture_2d<f32>;
@group(1) @binding(1) var t_depth: texture_depth_2d;
@group(1) @binding(2) var t_normal: texture_2d<f32>;
@group(1) @binding(3) var t_variance_meta: texture_2d<f32>;
@group(1) @binding(4) var s_linear: sampler;
@group(1) @binding(5) var s_point: sampler;
@group(1) @binding(6) var<uniform> u_ssgi: SsgiUniforms;

const KERNEL_WEIGHTS: array<f32, 2> = array<f32, 2>(0.5, 0.25);

struct AtrousOutput {
    @location(0) indirect: vec4<f32>,
    @location(1) variance: f32,
};

fn ssgi_input_variance(pixel: vec2<i32>) -> f32 {
    let value = textureLoad(t_variance_meta, pixel, 0);
    // The first level reads temporal metadata; later levels read the variance
    // propagated by the preceding spatial filter, never the unfiltered value.
    return max(select(value.r, value.a, SSGI_ATROUS_STEP_SIZE == 1u), 0.0);
}

fn ssgi_filtered_variance(weighted_variance: f32, weight_sum: f32) -> f32 {
    // Variance attachments are R16F; finite saturation avoids Inf * zero
    // during a later level when a custom firefly limit is disabled.
    return min(weighted_variance / max(weight_sum * weight_sum, 1e-8), 65504.0);
}

fn saturate(v: f32) -> f32 {
    return clamp(v, 0.0, 1.0);
}

fn unpack_view_normal(packed: vec4<f32>) -> vec3<f32> {
    let raw = packed.xyz * 2.0 - 1.0;
    return normalize(select(vec3<f32>(0.0, 0.0, 1.0), raw, dot(raw, raw) > 1e-5));
}

fn linearize_depth(z: f32) -> f32 {
    return projection_depth_to_view_depth(u_render_state.unjittered_projection_inverse, z);
}

fn half_pixel_to_uv(half_pixel: vec2<u32>) -> vec2<f32> {
    return (vec2<f32>(half_pixel) + vec2<f32>(0.5, 0.5)) * u_ssgi.half_resolution.zw;
}

{$ include 'entry/features/ssgi/sampling' $}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(max(color, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn ssgi_atrous_filter(in: VertexOutput) -> AtrousOutput {
    let center_pixel = vec2<u32>(in.position.xy);
    let center_half_uv = half_pixel_to_uv(center_pixel);
    let center = textureSampleLevel(t_indirect, s_linear, center_half_uv, 0.0);
    if (center.a <= 0.0) {
        return AtrousOutput(vec4<f32>(0.0), 0.0);
    }

    let center_full_uv = resolve_full_uv(center_pixel);
    let center_depth = textureSampleLevel(t_depth, s_point, center_full_uv, 0u);
    let center_normal_packed = textureSampleLevel(t_normal, s_point, center_full_uv, 0.0);
    if (center_depth <= 0.0 || center_normal_packed.a < 0.5) {
        return AtrousOutput(center, ssgi_input_variance(vec2<i32>(center_pixel)));
    }

    let center_linear = linearize_depth(center_depth);
    let center_normal = unpack_view_normal(center_normal_packed);
    let center_luma = luminance(center.rgb);
    let spatial_variance = ssgi_input_variance(vec2<i32>(center_pixel));
    let step_size = i32(max(SSGI_ATROUS_STEP_SIZE, 1u));
    let half_extent = vec2<i32>(i32(u_ssgi.half_resolution.x), i32(u_ssgi.half_resolution.y));
    let depth_sigma = max(u_ssgi.reprojection_params.w * max(center_linear, 1.0), 1e-3);
    let center_weight = KERNEL_WEIGHTS[0] * KERNEL_WEIGHTS[0];

    var color_sum = center.rgb * center_weight;
    var weight_sum = center_weight;
    var variance_sum = spatial_variance * center_weight * center_weight;

    for (var y: i32 = -1; y <= 1; y++) {
        for (var x: i32 = -1; x <= 1; x++) {
            if (x == 0 && y == 0) {
                continue;
            }

            let sample_half = vec2<i32>(center_pixel) + vec2<i32>(x, y) * step_size;
            if (sample_half.x < 0
                || sample_half.y < 0
                || sample_half.x >= half_extent.x
                || sample_half.y >= half_extent.y) {
                continue;
            }

            let sample_pixel = vec2<u32>(sample_half);
            let sample_half_uv = half_pixel_to_uv(sample_pixel);
            let sample_indirect = textureSampleLevel(t_indirect, s_linear, sample_half_uv, 0.0);
            if (sample_indirect.a <= 0.0) {
                continue;
            }

            let sample_full_uv = resolve_full_uv(sample_pixel);
            let sample_depth = textureSampleLevel(t_depth, s_point, sample_full_uv, 0u);
            let sample_normal_packed = textureSampleLevel(t_normal, s_point, sample_full_uv, 0.0);
            if (sample_depth <= 0.0 || sample_normal_packed.a < 0.5) {
                continue;
            }

            let sample_linear = linearize_depth(sample_depth);
            let sample_normal = unpack_view_normal(sample_normal_packed);
            let depth_delta = center_linear - sample_linear;
            let depth_weight = exp(-(depth_delta * depth_delta) / (2.0 * depth_sigma * depth_sigma));
            let normal_weight = pow(
                saturate(dot(center_normal, sample_normal)),
                u_ssgi.lighting_params.z
            );

            let sample_luma = luminance(sample_indirect.rgb);
            let luma_delta = abs(center_luma - sample_luma);
            let sample_variance = ssgi_input_variance(sample_half);
            // Compare a difference against both estimates' uncertainty. A
            // low-variance dark center must not reject a noisy bright neighbour
            // solely because its own recent rays missed the light.
            let luma_phi = max(u_ssgi.lighting_params.w
                * max(sqrt(spatial_variance + sample_variance), 1e-3), 1e-3);
            // The first level feeds the next frame's history. Selecting rays
            // by noisy luminance here repeatedly rejects rare bright samples
            // and biases indirect light dark. Use geometry-only weights for
            // this small feedback kernel; later levels retain luminance edges.
            let luma_weight = select(exp(-luma_delta / max(luma_phi, 1e-4)),
                1.0, SSGI_ATROUS_STEP_SIZE == 1u);
            let spatial_weight = KERNEL_WEIGHTS[u32(abs(x))] * KERNEL_WEIGHTS[u32(abs(y))];
            let weight = spatial_weight * depth_weight * normal_weight * luma_weight;

            color_sum += sample_indirect.rgb * weight;
            weight_sum += weight;
            variance_sum += sample_variance * weight * weight;
        }
    }

    return AtrousOutput(vec4<f32>(color_sum / max(weight_sum, 1e-4), center.a),
        ssgi_filtered_variance(variance_sum, weight_sum));
}

@fragment
fn fs_main(in: VertexOutput) -> AtrousOutput {
    return ssgi_atrous_filter(in);
}
