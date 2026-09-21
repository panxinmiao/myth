{$ include 'core/full_screen_vertex' $}
{$ include 'modules/depth' $}

{{ struct_definitions }}
{{ binding_code }}
{{ scene_lighting_structs }}

@group(1) @binding(0) var t_raw_indirect: texture_2d<f32>;
@group(1) @binding(1) var t_history_indirect: texture_2d<f32>;
@group(1) @binding(2) var t_depth: texture_depth_2d;
@group(1) @binding(3) var t_normal: texture_2d<f32>;
@group(1) @binding(4) var t_history_meta: texture_2d<f32>;
@group(1) @binding(5) var t_velocity: texture_2d<f32>;
@group(1) @binding(6) var s_linear: sampler;
@group(1) @binding(7) var s_point: sampler;
@group(1) @binding(8) var<uniform> u_ssgi: SsgiUniforms;
@group(1) @binding(9) var t_history_moments: texture_2d<f32>;

struct TemporalOutput {
    @location(0) indirect: vec4<f32>,
    @location(1) history_meta: vec4<f32>,
    @location(2) moments: vec2<f32>,
};

struct HistorySample {
    color: vec3<f32>,
    history_len: f32,
    moments: vec2<f32>,
    valid: bool,
};

fn unpack_view_normal(packed: vec4<f32>) -> vec3<f32> {
    let raw = packed.xyz * 2.0 - 1.0;
    return normalize(select(vec3<f32>(0.0, 0.0, 1.0), raw, dot(raw, raw) > 1e-5));
}

fn ssgi_view_to_world_normal(normal: vec3<f32>) -> vec3<f32> {
    let view_rotation = mat3x3<f32>(u_render_state.view_matrix[0].xyz,
        u_render_state.view_matrix[1].xyz, u_render_state.view_matrix[2].xyz);
    return normalize(transpose(view_rotation) * normal);
}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(max(color, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sign_not_zero(v: f32) -> f32 {
    return select(-1.0, 1.0, v >= 0.0);
}

fn oct_encode(normal: vec3<f32>) -> vec2<f32> {
    let inv_l1 = 1.0 / max(abs(normal.x) + abs(normal.y) + abs(normal.z), 1e-4);
    var encoded = normal.xy * inv_l1;

    if (normal.z < 0.0) {
        encoded = vec2<f32>(
            (1.0 - abs(encoded.y)) * sign_not_zero(encoded.x),
            (1.0 - abs(encoded.x)) * sign_not_zero(encoded.y)
        );
    }

    return encoded * 0.5 + 0.5;
}

fn oct_decode(encoded: vec2<f32>) -> vec3<f32> {
    let f = encoded * 2.0 - 1.0;
    var normal = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));

    if (normal.z < 0.0) {
        let old_xy = normal.xy;
        normal.x = (1.0 - abs(old_xy.y)) * sign_not_zero(old_xy.x);
        normal.y = (1.0 - abs(old_xy.x)) * sign_not_zero(old_xy.y);
    }

    return normalize(normal);
}

fn linearize_depth(z: f32) -> f32 {
    return projection_depth_to_view_depth(u_render_state.unjittered_projection_inverse, z);
}

fn get_safe_raw_color(pixel: vec2<i32>, extent: vec2<i32>) -> vec4<f32> {
    let coord = clamp(pixel, vec2<i32>(0, 0), extent - vec2<i32>(1, 1));
    let raw = textureLoad(t_raw_indirect, coord, 0);
    let luma_limit = u_ssgi.temporal_params.y;
    let raw_luma = luminance(raw.rgb);

    if (luma_limit <= 0.0 || raw_luma <= luma_limit) {
        return raw;
    }

    return vec4<f32>(raw.rgb * (luma_limit / raw_luma), raw.a);
}

fn clip_towards_aabb_center(
    history_color: vec3<f32>,
    box_center: vec3<f32>,
    box_extent: vec3<f32>,
) -> vec3<f32> {
    let diff = history_color - box_center;
    let safe_extent = max(box_extent, vec3<f32>(1e-4));
    let ratio = max(
        abs(diff.x) / safe_extent.x,
        max(abs(diff.y) / safe_extent.y, abs(diff.z) / safe_extent.z)
    );

    if (ratio > 1.0) {
        return box_center + diff / ratio;
    }

    return history_color;
}

fn sample_valid_history(
    current_normal: vec3<f32>,
    current_linear: f32,
    motion_depth_tolerance: f32,
    history_pixel: vec2<f32>,
) -> HistorySample {
    let history_extent = vec2<i32>(textureDimensions(t_history_indirect));
    let max_coord = history_extent - vec2<i32>(1, 1);
    let sample_pos = history_pixel;
    let base_coord = vec2<i32>(floor(sample_pos));
    let frac = fract(sample_pos);

    var color_sum = vec3<f32>(0.0);
    var inverse_count_sum = 0.0;
    var moments_sum = vec2<f32>(0.0);
    var weight_sum = 0.0;

    for (var y: i32 = 0; y <= 1; y++) {
        for (var x: i32 = 0; x <= 1; x++) {
            let coord = clamp(base_coord + vec2<i32>(x, y), vec2<i32>(0, 0), max_coord);
            let hist_meta = textureLoad(t_history_meta, coord, 0);
            let hist_normal = oct_decode(hist_meta.xy);
            // Log depth avoids overflowing the half-float metadata at far range.
            let hist_linear = exp2(hist_meta.z) - 1.0;

            if (dot(current_normal, hist_normal) < u_ssgi.reprojection_params.y
                || abs(current_linear - hist_linear) > motion_depth_tolerance
                    + u_ssgi.reprojection_params.z * max(current_linear, 1.0)) {
                continue;
            }

            let hist_indirect = textureLoad(t_history_indirect, coord, 0);
            if (hist_indirect.a <= 0.0) {
                continue;
            }

            let bilinear_weight_x = select(1.0 - frac.x, frac.x, x == 1);
            let bilinear_weight_y = select(1.0 - frac.y, frac.y, y == 1);
            let weight = bilinear_weight_x * bilinear_weight_y;

            color_sum += hist_indirect.rgb * weight;
            // Reprojected taps may share the same temporal samples. Averaging
            // inverse counts conservatively avoids inventing independent history.
            inverse_count_sum += weight / max(hist_indirect.a, 1.0);
            moments_sum += textureLoad(t_history_moments, coord, 0).rg * weight;
            weight_sum += weight;
        }
    }

    if (weight_sum <= 1e-4) {
        return HistorySample(vec3<f32>(0.0), 0.0, vec2<f32>(0.0), false);
    }

    return HistorySample(color_sum / weight_sum, weight_sum / max(inverse_count_sum, 1e-4),
        moments_sum / weight_sum, true);
}

{$ include 'entry/features/ssgi/sampling' $}

// Alpha carries effective sample count: 1 / sum(weight²), not elapsed frames.
// This remains valid after the running average becomes an exponential average.
fn ssgi_accumulated_sample_count(previous_count: f32, current_weight: f32) -> f32 {
    let history_weight = 1.0 - current_weight;
    return 1.0 / max(history_weight * history_weight / max(previous_count, 1.0)
        + current_weight * current_weight, 1e-4);
}

fn ssgi_temporal_variance(moments: vec2<f32>, sample_count: f32) -> f32 {
    // Debias the weighted second central moment, then estimate variance of
    // the accumulated mean. A single sample needs the spatial fallback below.
    if (sample_count <= 1.0001) {
        return 0.0;
    }
    return max(moments.y - moments.x * moments.x, 0.0)
        / max(sample_count - 1.0, 1e-4);
}

fn ssgi_short_history_variance(raw_pixel: vec2<i32>, raw_extent: vec2<i32>,
    current_normal: vec3<f32>, current_linear: f32) -> f32 {
    var luma_m1 = 0.0;
    var luma_m2 = 0.0;
    var spatial_weight_sum = 0.0;
    for (var y: i32 = -2; y <= 2; y++) {
        for (var x: i32 = -2; x <= 2; x++) {
            let sample_coord = clamp(raw_pixel + vec2<i32>(x, y), vec2<i32>(0, 0), raw_extent - vec2<i32>(1, 1));
            let sample_uv = resolve_full_uv(vec2<u32>(sample_coord));
            let sample_depth = textureSampleLevel(t_depth, s_point, sample_uv, 0u);
            let packed_normal = textureSampleLevel(t_normal, s_point, sample_uv, 0.0);
            if (sample_depth <= 0.0 || packed_normal.a < 0.5) {
                continue;
            }
            let normal_agreement = dot(current_normal,
                ssgi_view_to_world_normal(unpack_view_normal(packed_normal)));
            let depth_delta = abs(linearize_depth(sample_depth) - current_linear);
            if (normal_agreement < u_ssgi.reprojection_params.y
                || depth_delta > u_ssgi.reprojection_params.z * max(current_linear, 1.0)) {
                continue;
            }
            let sample_luma = luminance(get_safe_raw_color(sample_coord, raw_extent).rgb);
            let weight = exp(-0.5 * f32(x * x + y * y));
            luma_m1 += sample_luma * weight;
            luma_m2 += sample_luma * sample_luma * weight;
            spatial_weight_sum += weight;
        }
    }

    let mean = luma_m1 / max(spatial_weight_sum, 1e-4);
    return max(luma_m2 / max(spatial_weight_sum, 1e-4) - mean * mean, 0.0);
}

fn ssgi_resolve_temporal(in: VertexOutput) -> TemporalOutput {
    var out: TemporalOutput;
    out.indirect = vec4<f32>(0.0);
    out.history_meta = vec4<f32>(0.0);
    out.moments = vec2<f32>(0.0);

    let half_pixel = vec2<u32>(in.position.xy);
    let raw_extent = vec2<i32>(textureDimensions(t_raw_indirect));
    let raw_pixel = clamp(vec2<i32>(half_pixel), vec2<i32>(0, 0), raw_extent - vec2<i32>(1, 1));
    let full_uv = resolve_full_uv(half_pixel);
    let current_depth = textureSampleLevel(t_depth, s_point, full_uv, 0u);
    let current_normal_packed = textureSampleLevel(t_normal, s_point, full_uv, 0.0);

    if (current_depth <= 0.0 || current_normal_packed.a < 0.5) {
        return out;
    }

    let current_normal = ssgi_view_to_world_normal(unpack_view_normal(current_normal_packed));
    let current_linear = linearize_depth(current_depth);
    let camera_cut = (u_ssgi.frame_params.w & 4u) != 0u;

    let current_raw = get_safe_raw_color(raw_pixel, raw_extent);

    var moment1 = vec3<f32>(0.0);
    var moment2 = vec3<f32>(0.0);

    for (var y: i32 = -1; y <= 1; y++) {
        for (var x: i32 = -1; x <= 1; x++) {
            let sample_coord = clamp(raw_pixel + vec2<i32>(x, y), vec2<i32>(0, 0), raw_extent - vec2<i32>(1, 1));
            let sample_value = get_safe_raw_color(sample_coord, raw_extent).rgb;
            moment1 += sample_value;
            moment2 += sample_value * sample_value;
        }
    }


    let mean = moment1 / 9.0;
    let variance = max(moment2 / 9.0 - mean * mean, vec3<f32>(0.0));
    let std_dev = sqrt(variance);
    // RGB is accumulated linearly, so its luminance moments must use the same
    // domain. Moments of log(raw) underestimate sparse bright-sample noise.
    let current_luma = luminance(current_raw.rgb);
    let current_moments = vec2<f32>(current_luma, current_luma * current_luma);
    var accumulated_moments = current_moments;

    var indirect = vec4<f32>(current_raw.rgb, max(current_raw.a, 1.0));
    var accepted_history = false;

    if (!camera_cut && (u_ssgi.frame_params.w & 1u) != 0u) {
        // Velocity.xy is unjittered UV motion; z predicts this surface's
        // previous NDC depth, and w rejects newly visible/invalid motion.
        let motion = textureSampleLevel(t_velocity, s_point, full_uv, 0.0);
        let previous_full_uv = full_uv - motion.xy
            + (u_render_state.prev_jitter - u_render_state.jitter) * vec2<f32>(0.5, -0.5);
        let history_pixel = ssgi_full_uv_to_half_pixel(previous_full_uv, u_ssgi.frame_params.x - 1u);
        if (motion.w > 0.5 && motion.z > 0.0 && motion.z <= 1.0
            && all(previous_full_uv >= vec2<f32>(0.0)) && all(previous_full_uv <= vec2<f32>(1.0))) {
            let expected_previous_linear = projection_depth_to_view_depth(
                u_render_state.prev_unjittered_projection_inverse, motion.z);
            // Motion NDC is stored in RGBA16F, including values rounded to one.
            // Convert its neighboring representable depths through the previous
            // projection before comparing view-space distance (also for ortho).
            let quantization_tolerance = projection_depth_quantization_tolerance(
                u_render_state.prev_unjittered_projection_inverse, motion.z);
            let history = sample_valid_history(current_normal, expected_previous_linear,
                quantization_tolerance, history_pixel);
            if (history.valid) {
                let current_weight = max(u_ssgi.reprojection_params.x, 1.0 / (history.history_len + 1.0));
                let dynamic_gamma = u_ssgi.temporal_params.x * mix(2.0, 1.0, clamp(current_weight, 0.0, 1.0));
                // A single frame's sparse ray neighbourhood may contain only
                // misses. That is not evidence that valid indirect light has
                // vanished. Keep the raw temporal uncertainty (not variance
                // of its mean) as a floor for the clipping envelope, in the
                // history colour's chromaticity. Spatially uniform constant
                // signals still have zero uncertainty and respond immediately.
                let history_luma = luminance(history.color);
                // The first spatial level also contributes neighbouring rays
                // to history. Its mean can differ from this pixel's raw moments;
                // include that difference in the uncertainty around history.
                let history_mean_delta = history_luma - history.moments.x;
                let history_sigma = sqrt(max(history.moments.y
                    - history.moments.x * history.moments.x, 0.0)
                    + history_mean_delta * history_mean_delta);
                let history_chroma = history.color / max(history_luma, 1e-4);
                let clip_sigma = max(std_dev, history_chroma * history_sigma);
                let box_extent = max(clip_sigma * dynamic_gamma, vec3<f32>(1e-4));
                let clipped_history = clip_towards_aabb_center(history.color, mean, box_extent);
                indirect = vec4<f32>(
                    mix(clipped_history, current_raw.rgb, current_weight),
                    ssgi_accumulated_sample_count(history.history_len, current_weight)
                );
                accumulated_moments = mix(history.moments, current_moments, current_weight);
                accepted_history = true;
            }
        }
    }

    if (!accepted_history) {
        indirect = vec4<f32>(current_raw.rgb, max(current_raw.a, 1.0));
    }

    out.indirect = indirect;
    let temporal_variance = ssgi_temporal_variance(accumulated_moments, indirect.a);
    // Newly revealed pixels cannot estimate temporal variance reliably. Gather
    // only the same surface and fade this conservative fallback out by 4 samples.
    let short_history = clamp((4.0 - indirect.a) / 3.0, 0.0, 1.0);
    var filtered_variance = temporal_variance;
    if (short_history > 0.0) {
        let spatial_variance = ssgi_short_history_variance(raw_pixel, raw_extent,
            current_normal, current_linear);
        filtered_variance = max(filtered_variance,
            spatial_variance * short_history / max(indirect.a, 1.0));
    }
    // Metadata is RGBA16F even though the moments are RG32F. Saturate only
    // uncertainty when a custom firefly limit permits very bright samples.
    out.history_meta = vec4<f32>(oct_encode(current_normal), log2(1.0 + current_linear),
        min(filtered_variance, 65504.0));
    out.moments = accumulated_moments;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> TemporalOutput {
    return ssgi_resolve_temporal(in);
}
