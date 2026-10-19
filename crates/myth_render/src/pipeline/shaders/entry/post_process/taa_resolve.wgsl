// TAA Resolve
//
// Pipeline:
//   1. Current reconstruction — sharp fixed-grid color, including rejection
//   2. Velocity Dilation    — 3×3 closest-depth → robust edge velocity
//   2. Depth Rejection      — disocclusion detection via history depth
//   3. Catmull-Rom 5-Tap    — high-quality bicubic history sampling
//   4. Reversible Tonemap   — HDR-safe neighbourhood operations
//   5. Variance Clipping    — soft AABB clamp in YCoCg space
//   6. Temporal blend + inverse tonemap

{$ include 'core/full_screen_vertex' $}

// ── Bindings ────────────────────────────────────────────────────────────

@group(0) @binding(0) var t_current_color: texture_2d<f32>;
@group(0) @binding(1) var t_history_color: texture_2d<f32>;
@group(0) @binding(2) var t_velocity:      texture_2d<f32>;
@group(0) @binding(3) var t_scene_depth:   texture_depth_2d;
@group(0) @binding(4) var t_history_depth: texture_depth_2d;
@group(0) @binding(5) var s_linear:  sampler;
@group(0) @binding(6) var s_nearest: sampler;

struct TaaParams {
    feedback_weight: f32,
    static_history_weight: f32,
    camera_cut: f32,
    flags: f32, // bit 0: world sky; bit 1: SSR reactivity; bit 2: recovery; bit 3: proven static scene
    jitter: vec4<f32>, // current and previous NDC offsets
    previous_inverse_view_projection: mat4x4<f32>,
    sky_reprojection: mat4x4<f32>,
};
@group(0) @binding(7) var<uniform> u_params: TaaParams;

// ── Constants ───────────────────────────────────────────────────────────

const DEPTH_REJECTION_TOLERANCE: f32 = 0.05;
const VARIANCE_CLIP_GAMMA: f32 = 1.25;
const STATIC_VARIANCE_CLIP_GAMMA: f32 = 4.0;
// TAA history/output uses Rgba16Float. Keep the forward and inverse transforms
// in this format's finite domain, including highlights above 10,000.
const HDR_MAX: f32 = 65504.0;
const TONEMAP_MAX: f32 = HDR_MAX / (1.0 + HDR_MAX);

// ── Colour-space helpers ────────────────────────────────────────────────

fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(rgb, vec3<f32>(0.25, 0.5, 0.25)),
        dot(rgb, vec3<f32>(0.5, 0.0, -0.5)),
        dot(rgb, vec3<f32>(-0.25, 0.5, -0.25))
    );
}

fn ycocg_to_rgb(ycocg: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        ycocg.x + ycocg.y - ycocg.z,
        ycocg.x + ycocg.z,
        ycocg.x - ycocg.y - ycocg.z
    );
}

// ── Reversible Tonemapping (perceptual-space operations) ────────────────

fn tonemap_per_channel(c: vec3<f32>) -> vec3<f32> {
    let hdr = clamp(c, vec3<f32>(0.0), vec3<f32>(HDR_MAX));
    // GPU division can lower to reciprocal-multiply. Near one, its extra
    // rounding is strongly amplified by the inverse. The complementary form
    // preserves bright values while the ratio preserves precision near black.
    let reciprocal = vec3<f32>(1.0) / (1.0 + hdr);
    return select(hdr * reciprocal, vec3<f32>(1.0) - reciprocal, hdr > vec3<f32>(1.0));
}

fn inverse_tonemap_per_channel(c: vec3<f32>) -> vec3<f32> {
    // YCoCg clipping can produce RGB values outside the tonemap's domain.
    // Clamp before inversion so neither negative HDR nor a pole at 1 survives.
    let tm = clamp(c, vec3<f32>(0.0), vec3<f32>(TONEMAP_MAX));
    return min(tm / (vec3<f32>(1.0) - tm), vec3<f32>(HDR_MAX));
}

fn inside_view(uv: vec2<f32>) -> bool {
    return all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0));
}

// BEGIN TAA DEPTH HISTORY HELPERS
fn previous_position(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let clip = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), depth, 1.0);
    let world = u_params.previous_inverse_view_projection * clip;
    return world.xyz / max(world.w, 1e-10);
}

fn surface_history_valid_fallback(raw_uv: vec2<f32>, predicted_depth: f32, dimensions: vec2<i32>) -> bool {
    if (!inside_view(raw_uv) || predicted_depth <= 0.0) { return false; }
    let previous_uv = raw_uv - u_params.jitter.zw * vec2<f32>(0.5, -0.5);
    let expected = previous_position(previous_uv, predicted_depth);
    let near_position = previous_position(previous_uv, 1.0);
    // Both points belong to the previous camera, including orthographic views.
    // Account for the half-float depth payload, especially near an ortho plane.
    let depth_step = max(predicted_depth * 0.001, 0.00000006);
    let upper_depth = min(1.0, predicted_depth + depth_step);
    let lower_depth = max(predicted_depth * 0.5, predicted_depth - depth_step);
    // Check both sides: rounding to exactly 1 must not erase the error bound
    // for a surface close to an orthographic camera's near plane.
    let quantization = max(
        distance(expected, previous_position(previous_uv, upper_depth)),
        distance(expected, previous_position(previous_uv, lower_depth)));
    let tolerance = max(0.001, max(
        DEPTH_REJECTION_TOLERANCE * distance(expected, near_position), 2.0 * quantization));
    let base = vec2<i32>(floor(raw_uv * vec2<f32>(dimensions) - 0.5));
    // Test the footprint without filtering depth across unrelated surfaces.
    for (var y = 0; y <= 1; y++) {
        for (var x = 0; x <= 1; x++) {
            let coord = clamp(base + vec2<i32>(x, y), vec2<i32>(0), dimensions - 1);
            let depth = textureLoad(t_history_depth, coord, 0);
            if (depth > 0.0 && distance(expected, previous_position(previous_uv, depth)) <= tolerance) {
                return true;
            }
        }
    }
    return false;
}

// All tested depths lie on one previous-camera ray. For homogeneous
// q(z) = base + slope*z, their world-space separation is
// |slope.xyz*base.w - base.xyz*slope.w| * |z-p| / (w(z)*w(p)).
// Cancel the common ray metric from every relative test; retain it for the
// absolute 0.001-world-unit floor. This also removes translation before the
// subtraction for infinite perspective (base.w=0) and orthographic (slope.w=0).
fn surface_history_valid(raw_uv: vec2<f32>, predicted_depth: f32, dimensions: vec2<i32>) -> bool {
    if (!inside_view(raw_uv) || predicted_depth <= 0.0) { return false; }
    let previous_uv = raw_uv - u_params.jitter.zw * vec2<f32>(0.5, -0.5);
    let ndc = previous_uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    let inverse_vp = u_params.previous_inverse_view_projection;
    let base = inverse_vp * vec4<f32>(ndc, 0.0, 1.0);
    let slope = inverse_vp[2];
    let predicted_w = base.w + slope.w * predicted_depth;
    let near_w = base.w + slope.w;
    let depth_step = max(predicted_depth * 0.001, 0.00000006);
    let upper_depth = min(1.0, predicted_depth + depth_step);
    let lower_depth = max(predicted_depth * 0.5, predicted_depth - depth_step);
    let upper_w = base.w + slope.w * upper_depth;
    let lower_w = base.w + slope.w * lower_depth;
    let ray_metric = length(slope.xyz * base.w - base.xyz * slope.w);
    // max(w, 1e-10) makes the old transform piecewise projective. Preserve
    // that behavior for extreme far depths or degenerate projection rays.
    if (min(min(predicted_w, near_w), min(upper_w, lower_w)) <= 1e-10 || ray_metric <= 0.0) {
        return surface_history_valid_fallback(raw_uv, predicted_depth, dimensions);
    }
    let quantization = max(abs(upper_depth - predicted_depth) / upper_w,
        abs(lower_depth - predicted_depth) / lower_w);
    let scalar_tolerance = max(0.001 * predicted_w / ray_metric,
        max(DEPTH_REJECTION_TOLERANCE * abs(1.0 - predicted_depth) / near_w,
            2.0 * quantization));
    let footprint = vec2<i32>(floor(raw_uv * vec2<f32>(dimensions) - 0.5));
    for (var y = 0; y <= 1; y++) {
        for (var x = 0; x <= 1; x++) {
            let coord = clamp(footprint + vec2<i32>(x, y), vec2<i32>(0), dimensions - 1);
            let depth = textureLoad(t_history_depth, coord, 0);
            if (depth <= 0.0) { continue; }
            let sample_w = base.w + slope.w * depth;
            if (sample_w <= 1e-10) {
                return surface_history_valid_fallback(raw_uv, predicted_depth, dimensions);
            }
            if (abs(depth - predicted_depth) <= scalar_tolerance * sample_w) {
                return true;
            }
        }
    }
    return false;
}

// END TAA DEPTH HISTORY HELPERS

// ── Variance Clipping (soft AABB in YCoCg space) ────────────────────────

fn clip_towards_aabb_center(
    history_ycocg: vec3<f32>,
    aabb_center: vec3<f32>,
    aabb_extent: vec3<f32>,
) -> vec3<f32> {
    let d = history_ycocg - aabb_center;
    let safe_extent = max(aabb_extent, vec3<f32>(0.000001));
    let normalized_distance = abs(d) / safe_extent;
    let max_distance = max(normalized_distance.x, max(normalized_distance.y, normalized_distance.z));
    // Both divisors stay positive, even for a constant neighbourhood/history.
    return aabb_center + d / max(1.0, max_distance);
}

// ── Catmull-Rom 5-Tap bicubic-approximation ─────────────────────────────
// Uses hardware bilinear filtering to approximate a 4×4 Catmull-Rom kernel
// with only 5 texture samples instead of 16.

fn sample_catmull_rom_5tap(tex: texture_2d<f32>, samp: sampler, uv: vec2<f32>, tex_size: vec2<f32>) -> vec3<f32> {
    let sample_pos = uv * tex_size;
    let tc = floor(sample_pos - 0.5) + 0.5;

    let f = sample_pos - tc;
    let f2 = f * f;
    let f3 = f2 * f;

    // Catmull-Rom weights along each axis
    let w0 = f2 - 0.5 * (f3 + f);
    let w1 = 1.5 * f3 - 2.5 * f2 + vec2<f32>(1.0);
    let w3 = 0.5 * (f3 - f2);
    let w2 = vec2<f32>(1.0) - w0 - w1 - w3;

    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(0.0001));

    let tc0 = (tc - 1.0) / tex_size;
    let tc12 = (tc + offset12) / tex_size;
    let tc3 = (tc + 2.0) / tex_size;

    // 5 bilinear taps weighted to approximate 16-tap Catmull-Rom
    let weight0 = w12.x * w12.y;
    let weight1 = w0.x  * w12.y;
    let weight2 = w3.x  * w12.y;
    let weight3 = w12.x * w0.y;
    let weight4 = w12.x * w3.y;
    let weight_sum = weight0 + weight1 + weight2 + weight3 + weight4;

    let c0 = textureSampleLevel(tex, samp, vec2<f32>(tc12.x, tc12.y), 0.0).rgb;
    let c1 = textureSampleLevel(tex, samp, vec2<f32>(tc0.x,  tc12.y), 0.0).rgb;
    let c2 = textureSampleLevel(tex, samp, vec2<f32>(tc3.x,  tc12.y), 0.0).rgb;
    let c3 = textureSampleLevel(tex, samp, vec2<f32>(tc12.x, tc0.y),  0.0).rgb;
    let c4 = textureSampleLevel(tex, samp, vec2<f32>(tc12.x, tc3.y),  0.0).rgb;

    // Filter in HDR space: compressing each bilinear tap first mixes two
    // different filtering domains and makes subpixel highlights change energy.
    let color_hdr = (c0 * weight0 + c1 * weight1 + c2 * weight2 + c3 * weight3 + c4 * weight4) / weight_sum;
    let sample_min = min(c0, min(c1, min(c2, min(c3, c4))));
    let sample_max = max(c0, max(c1, max(c2, max(c3, c4))));
    // Catmull-Rom has negative lobes. Constrain ringing before the nonlinear
    // transform, where a small overshoot could otherwise approach its pole.
    return tonemap_per_channel(clamp(color_hdr, sample_min, sample_max));
}

fn cubic_weights(f: f32) -> vec4<f32> {
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4<f32>(f2 - 0.5 * (f3 + f),
        1.5 * f3 - 2.5 * f2 + 1.0,
        -1.5 * f3 + 2.0 * f2 + 0.5 * f,
        0.5 * (f3 - f2));
}

// Current reconstruction uses point taps, not a clamp to the extrema of
// bilinear taps: that clamp would flatten the peaks of a four-pixel texture
// to the bilinear result even when the cubic reconstruction is accurate.
fn reconstruct_current(uv: vec2<f32>, dimensions: vec2<i32>, center: vec4<f32>) -> vec4<f32> {
    let position = uv * vec2<f32>(dimensions) - 0.5;
    let base = vec2<i32>(floor(position));
    let f = fract(position);
    let wx = cubic_weights(f.x);
    let wy = cubic_weights(f.y);
    var delta = vec3<f32>(0.0);
    var weight_sum = 0.0;
    var minimum = center.rgb;
    var maximum = center.rgb;
    var reactive = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let coord = clamp(base + vec2<i32>(x - 1, y - 1), vec2<i32>(0), dimensions - 1);
            let sample_color = textureLoad(t_current_color, coord, 0);
            let weight = wx[x] * wy[y];
            delta += (sample_color.rgb - center.rgb) * weight;
            weight_sum += weight;
            minimum = min(minimum, sample_color.rgb);
            maximum = max(maximum, sample_color.rgb);
            if (abs(weight) > 0.00001) { reactive = max(reactive, saturate(sample_color.a)); }
        }
    }
    // Permit the bounded negative lobe needed to reconstruct local curvature,
    // while preventing a bright edge from creating unbounded ringing.
    let margin = (maximum - minimum) * 0.125;
    let reconstructed = clamp(center.rgb + delta / weight_sum, minimum - margin, maximum + margin);
    return vec4<f32>(clamp(reconstructed, vec3<f32>(0.0), vec3<f32>(HDR_MAX)), reactive);
}

// ── Fragment Shader ─────────────────────────────────────────────────────

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let tex_dim = vec2<f32>(textureDimensions(t_current_color));
    let texel_size = 1.0 / tex_dim;

    // ════════════════════════════════════════════════════════════════════
    // 1. Velocity Dilation — find the 3×3 pixel closest to the camera
    //    and use its velocity.  Prevents edge-pull artifacts on moving
    //    object silhouettes.
    // ════════════════════════════════════════════════════════════════════

    let dimensions = vec2<i32>(textureDimensions(t_scene_depth));
    let center_coord = vec2<i32>(in.position.xy);
    let center_depth = textureLoad(t_scene_depth, center_coord, 0);
    var closest_depth = center_depth; // ties preserve the center surface
    var closest_coord = center_coord;
    let current_sample = textureLoad(t_current_color, center_coord, 0);
    // Color history lives on the fixed output grid. Reconstruct current color
    // there too, especially when cut/disocclusion/reactivity prevents history
    // from hiding the raster jitter. The bounded cubic filter retains more
    // fine texture contrast than bilinear unjittering.
    let current_uv = uv + u_params.jitter.xy * vec2<f32>(0.5, -0.5);
    var reconstructed = current_sample;
    if (any(u_params.jitter.xy != vec2<f32>(0.0))
        && (center_depth > 0.0 || (u32(u_params.flags) & 1u) != 0u)) {
        reconstructed = reconstruct_current(current_uv, dimensions, current_sample);
    }
    // Planar/solid backgrounds already use the output grid. Preserve those,
    // and exact point samples when jitter is zero, without an identity filter.
    let raw_hdr = clamp(reconstructed.rgb, vec3<f32>(0.0), vec3<f32>(HDR_MAX));
    let neighborhood_center = rgb_to_ycocg(tonemap_per_channel(current_sample.rgb));
    var moment1 = vec3<f32>(0.0);
    var moment2 = vec3<f32>(0.0);
    var neighborhood_min = neighborhood_center;
    var neighborhood_max = neighborhood_center;
    var reactivity = max(saturate(current_sample.a), reconstructed.a);

    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let coord = clamp(center_coord + vec2<i32>(x, y), vec2<i32>(0), dimensions - 1);
            let d = textureLoad(t_scene_depth, coord, 0);
            if (d > closest_depth) {
                closest_depth = d;
                closest_coord = coord;
            }
            if (x != 0 || y != 0) {
                let sample_color = textureLoad(t_current_color, coord, 0);
                reactivity = max(reactivity, saturate(sample_color.a));
                let delta = rgb_to_ycocg(tonemap_per_channel(sample_color.rgb)) - neighborhood_center;
                neighborhood_min = min(neighborhood_min, neighborhood_center + delta);
                neighborhood_max = max(neighborhood_max, neighborhood_center + delta);
                moment1 += delta;
                moment2 += delta * delta;
            }
        }
    }

    let motion = textureLoad(t_velocity, closest_coord, 0);
    var velocity = motion.xy;

    // ════════════════════════════════════════════════════════════════════
    // 2. Reprojection + Depth Rejection
    // ════════════════════════════════════════════════════════════════════

    var history_uv = uv - velocity;
    var current_hdr = raw_hdr;
    if (u_params.camera_cut > 0.5) {
        return vec4<f32>(current_hdr, 1.0);
    }

    // A pixel in a stationary scene integrates coverage of multiple surfaces.
    // Raw depth can legitimately alternate between a thin wire and its wall;
    // rejecting or clipping that mixture discards the subpixel samples. Only
    // the CPU's conservative, unchanged-scene contract may bypass visibility
    // rejection. Per-pixel zero velocity alone is insufficient (a departing
    // object leaves a stationary background). Fixed-grid point history avoids
    // repeated spatial filtering, and linear HDR averaging preserves light
    // energy instead of averaging compressed highlights towards black.
    if ((u32(u_params.flags) & 8u) != 0u && u_params.feedback_weight > 0.0) {
        let fixed_history = textureLoad(t_history_color, center_coord, 0).rgb;
        let weight = clamp(u_params.static_history_weight, 0.0, 1.0);
        return vec4<f32>(current_hdr + (fixed_history - current_hdr) * weight, 1.0);
    }

    if (center_depth == 0.0) {
        history_uv = uv;
        if ((u32(u_params.flags) & 1u) != 0u) {
            let previous = u_params.sky_reprojection * vec4<f32>(
                uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 1.0, 1.0);
            if (previous.w <= 0.000001) { return vec4<f32>(current_hdr, 1.0); }
            history_uv = previous.xy / previous.w * vec2<f32>(0.5, -0.5) + 0.5;
        }
        velocity = uv - history_uv;
        let depth_uv = history_uv + u_params.jitter.zw * vec2<f32>(0.5, -0.5);
        if (!inside_view(depth_uv)) { return vec4<f32>(current_hdr, 1.0); }
        let previous_coord = clamp(vec2<i32>(depth_uv * tex_dim), vec2<i32>(0), dimensions - 1);
        if (textureLoad(t_history_depth, previous_coord, 0) > 0.0) {
            return vec4<f32>(current_hdr, 1.0);
        }
    } else {
        if (motion.w < 0.5) { return vec4<f32>(current_hdr, 1.0); }
        // Depth history stores the raw jittered raster; resolved color history
        // uses the fixed output grid. Validate the same candidate as the motion.
        let candidate_uv = (vec2<f32>(closest_coord) + 0.5) * texel_size;
        let depth_uv = candidate_uv - velocity
            + (u_params.jitter.zw - u_params.jitter.xy) * vec2<f32>(0.5, -0.5);
        if (!surface_history_valid(depth_uv, motion.z, dimensions)) {
            // A subpixel wire can win nearest-depth dilation even when it was
            // absent from the previous raster footprint. Do not discard the
            // center surface's independently valid history on that account.
            // Both motions must be effectively stationary; a moving occluder
            // must never borrow the background's valid depth to keep its trail.
            let center_motion = textureLoad(t_velocity, center_coord, 0);
            let center_uv = uv - center_motion.xy
                + (u_params.jitter.zw - u_params.jitter.xy) * vec2<f32>(0.5, -0.5);
            if (center_depth <= 0.0 || motion.z <= 0.0 || all(closest_coord == center_coord)
                || center_motion.w < 0.5 || center_motion.z <= 0.0
                || length(motion.xy * tex_dim) > 0.05 || length(center_motion.xy * tex_dim) > 0.05
                || length((center_motion.xy - motion.xy) * tex_dim) > 0.025
                || !surface_history_valid(center_uv, center_motion.z, dimensions)) {
                return vec4<f32>(current_hdr, 1.0);
            }
            velocity = center_motion.xy;
            history_uv = uv - velocity;
        }
    }
    if (!inside_view(history_uv)) { return vec4<f32>(current_hdr, 1.0); }

    let current_color = tonemap_per_channel(current_hdr);

    // ════════════════════════════════════════════════════════════════════
    // 4. Catmull-Rom 5-Tap history sampling (high-quality bicubic)
    // ════════════════════════════════════════════════════════════════════

    let history_color = sample_catmull_rom_5tap(t_history_color, s_linear, history_uv, tex_dim);

    // ════════════════════════════════════════════════════════════════════
    // 5. Reversible Tonemap → YCoCg → Variance Clipping
    // ════════════════════════════════════════════════════════════════════

    // Accumulate offsets from the center rather than near-one tonemapped HDR
    // values. This keeps a constant bright neighbourhood exactly constant;
    // small summation errors would otherwise be amplified by inverse tonemap.
    // The same 3x3 color loads used with velocity dilation above provide the
    // clipping bounds and the dilated reflection mask, without another gather.
    let mean_delta = moment1 / 9.0;
    let mean = neighborhood_center + mean_delta;
    let variance = sqrt(max(moment2 / 9.0 - mean_delta * mean_delta, vec3<f32>(0.0)));
    // Nine-sample variance alone clips an isolated bright sample to roughly
    // half its value at gamma=1.25. Relax only the near-static case, bounded by
    // actual neighborhood support below; return to tight clipping in motion.
    // Use raw neighborhood support rather than filtering it a second time,
    // which would shrink fine texture contrast as well as temporal noise.
    let recovering = (u32(u_params.flags) & 4u) != 0u;
    let clip_gamma = select(mix(STATIC_VARIANCE_CLIP_GAMMA, VARIANCE_CLIP_GAMMA,
        smoothstep(0.05, 0.5, length(velocity * tex_dim))), VARIANCE_CLIP_GAMMA, recovering);
    let aabb_extent = max(variance * clip_gamma, abs(rgb_to_ycocg(tonemap_per_channel(raw_hdr)) - mean));

    // Clip history towards AABB center (soft clip, not hard clamp)
    let current_ycocg = rgb_to_ycocg(current_color);
    let history_ycocg = clamp(rgb_to_ycocg(history_color),
        min(neighborhood_min, current_ycocg), max(neighborhood_max, current_ycocg));
    let clipped_ycocg = clip_towards_aabb_center(history_ycocg, mean, aabb_extent);
    let clipped_history = ycocg_to_rgb(clipped_ycocg);

    // ════════════════════════════════════════════════════════════════════
    // 6. Temporal blend
    // ════════════════════════════════════════════════════════════════════

    // Valid reprojected history still contains useful subpixel samples during
    // motion. Reduce its contribution gently; dropping to 0.1 discarded almost
    // all accumulated antialiasing on moving edges. Respect lower user weights.
    let speed = length(velocity * tex_dim);
    let feedback_weight = saturate(u_params.feedback_weight);
    let motion_weight = mix(feedback_weight, min(feedback_weight, 0.8), saturate(speed * 0.1));
    // A stopped camera has zero current velocity while history still contains
    // the moving frame's softer reconstruction. Reacquire current detail for
    // a few frames, then resume the configured stationary accumulation.
    let base_weight = min(motion_weight, select(1.0, 0.8, recovering));

    let history_weight = base_weight * select(1.0, 1.0 - 0.95 * reactivity,
        (u32(u_params.flags) & 2u) != 0u);
    let resolved_tm = current_color + (clipped_history - current_color) * history_weight;

    // ════════════════════════════════════════════════════════════════════
    // 7. Inverse Tonemap → HDR output
    // ════════════════════════════════════════════════════════════════════

    let resolved_hdr = inverse_tonemap_per_channel(resolved_tm);

    return vec4<f32>(resolved_hdr, 1.0);
}
