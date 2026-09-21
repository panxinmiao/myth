// A glossy reflection moves with its virtual image, not with the receiver.
// Reflect the hit about the receiver's local tangent plane. This is exact for
// planar mirrors, including rotation when the previous receiver normal survives
// geometry validation. Temporal validation rejects spatial curvature mismatches.
fn ssr_world_position(uv: vec2<f32>, depth: f32, inverse_vp: mat4x4<f32>) -> vec3<f32> {
    let point = inverse_vp * vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), depth, 1.0);
    return point.xyz / point.w;
}

fn ssr_mirror_point(point: vec3<f32>, plane_point: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    return point - 2.0 * dot(point - plane_point, normal) * normal;
}

fn ssr_previous_world_position(surface_uv: vec2<f32>, motion: vec4<f32>) -> vec3<f32> {
    let previous_uv = surface_uv - u_render_state.jitter * vec2<f32>(0.5, -0.5) - motion.xy;
    return ssr_world_position(previous_uv, motion.z, u_ssr.previous_view_projection_inverse);
}

fn ssr_decode_history_normal(encoded: vec2<f32>) -> vec3<f32> {
    let f = encoded * 2.0 - 1.0;
    var normal = vec3<f32>(f, 1.0 - abs(f.x) - abs(f.y));
    if (normal.z < 0.0) {
        normal = vec3<f32>((vec2<f32>(1.0) - abs(normal.yx))
            * select(vec2<f32>(-1.0), vec2<f32>(1.0), normal.xy >= vec2<f32>(0.0)), normal.z);
    }
    return normalize(normal);
}

// Recover the orientation at the receiver's OWN previous pixel before tracing
// its virtual image to a different pixel. Comparing against today's normal
// would reject rotations, while reusing today's normal predicts the wrong image.
fn ssr_previous_receiver_normal(metadata: texture_2d<f32>, surface_uv: vec2<f32>,
    motion: vec4<f32>, roughness: f32) -> vec4<f32> {
    if ((u_ssr.frame_params.w & 3u) != 1u || motion.w < 0.5
        || motion.z <= 0.0 || motion.z > 1.0) {
        return vec4<f32>(0.0);
    }
    let previous_uv = surface_uv - motion.xy
        + (u_render_state.prev_jitter - u_render_state.jitter) * vec2<f32>(0.5, -0.5);
    if (any(previous_uv < vec2<f32>(0.0)) || any(previous_uv > vec2<f32>(1.0))) {
        return vec4<f32>(0.0);
    }
    let expected_depth = projection_depth_to_view_depth(
        u_render_state.prev_unjittered_projection_inverse, motion.z);
    let depth_tolerance = projection_depth_quantization_tolerance(
        u_render_state.prev_unjittered_projection_inverse, motion.z)
        + u_ssr.reprojection_params.z * max(expected_depth, 1.0);
    let extent = vec2<i32>(textureDimensions(metadata));
    let history_uv = full_uv_to_reflection_uv(previous_uv, vec2<u32>(extent));
    let position = history_uv * vec2<f32>(extent) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(position));
    let fraction = fract(position);
    var normal_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var y = 0; y <= 1; y++) {
        for (var x = 0; x <= 1; x++) {
            let coord = base + vec2<i32>(x, y);
            if (any(coord < vec2<i32>(0)) || any(coord >= extent)) { continue; }
            let previous = textureLoad(metadata, coord, 0);
            if (previous.z <= 0.0
                || abs(exp2(previous.z) - 1.0 - expected_depth) > depth_tolerance
                || abs(previous.w - roughness) > u_ssr.reprojection_params.w) {
                continue;
            }
            let weight = select(1.0 - fraction.x, fraction.x, x == 1)
                * select(1.0 - fraction.y, fraction.y, y == 1);
            normal_sum += ssr_decode_history_normal(previous.xy) * weight;
            weight_sum += weight;
        }
    }
    if (weight_sum <= 1e-4 || dot(normal_sum, normal_sum) <= 1e-8) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(normalize(normal_sum), 1.0);
}

fn ssr_invalid_glossy_history(roughness: f32, raw_confidence: f32, previous_virtual_log: f32) -> bool {
    return roughness <= 0.1 && raw_confidence > 1e-4 && previous_virtual_log <= 0.0;
}

// XY: raster UV displacement to the previous virtual image. Storing a small
// displacement in binary16 retains subpixel precision at large resolutions.
// ZW: log2(1 + current/previous virtual-image view depth); zero means invalid.
fn ssr_virtual_motion(
    surface_uv: vec2<f32>, depth: f32, world_normal: vec3<f32>, previous_normal: vec4<f32>,
    hit_uv: vec2<f32>, hit_depth: f32,
    receiver_motion: vec4<f32>, hit_motion: vec4<f32>,
) -> vec4<f32> {
    let jitter = u_render_state.jitter * vec2<f32>(0.5, -0.5);
    let plane_point = ssr_world_position(surface_uv - jitter, depth, u_render_state.unjittered_view_projection_inverse);
    let hit_point = ssr_world_position(hit_uv - jitter, hit_depth, u_render_state.unjittered_view_projection_inverse);
    let virtual_point = ssr_mirror_point(hit_point, plane_point, world_normal);
    let current_depth = -(u_render_state.view_matrix * vec4<f32>(virtual_point, 1.0)).z;
    if (current_depth <= 0.0) { return vec4<f32>(0.0); }
    let current_log = log2(1.0 + current_depth);
    if (previous_normal.w < 0.5 || receiver_motion.w < 0.5 || hit_motion.w < 0.5
        || receiver_motion.z <= 0.0 || hit_motion.z <= 0.0) {
        return vec4<f32>(0.0, 0.0, current_log, 0.0);
    }
    let previous_plane = ssr_previous_world_position(surface_uv, receiver_motion);
    let previous_hit = ssr_previous_world_position(hit_uv, hit_motion);
    let previous_virtual = ssr_mirror_point(previous_hit, previous_plane, previous_normal.xyz);
    let clip = u_render_state.prev_unjittered_view_projection * vec4<f32>(previous_virtual, 1.0);
    if (clip.w <= 1e-5 || clip.z <= 0.0 || clip.z > clip.w) {
        return vec4<f32>(0.0, 0.0, current_log, 0.0);
    }
    let previous_uv = (clip.xy / clip.w) * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5)
        + u_render_state.prev_jitter * vec2<f32>(0.5, -0.5);
    // A stochastic glossy ray is not exactly aligned with the receiver pixel.
    // Project the same virtual point in both frames so that its angular offset
    // does not invent motion on an otherwise stationary camera and surface.
    let current_clip = u_render_state.unjittered_view_projection * vec4<f32>(virtual_point, 1.0);
    let current_uv = (current_clip.xy / current_clip.w) * vec2<f32>(0.5, -0.5)
        + vec2<f32>(0.5) + jitter;
    let previous_depth = projection_depth_to_view_depth(u_render_state.prev_unjittered_projection_inverse, clip.z / clip.w);
    return vec4<f32>(current_uv - previous_uv, current_log, log2(1.0 + previous_depth));
}

// Predicted receiver depth at a DIFFERENT previous pixel along the same plane.
// Reusing motion.z here would incorrectly reject the reflection's parallax.
fn ssr_previous_plane_depth(previous_uv: vec2<f32>, point: vec3<f32>, normal: vec3<f32>) -> f32 {
    let uv = previous_uv - u_render_state.prev_jitter * vec2<f32>(0.5, -0.5);
    let near_point = ssr_world_position(uv, 1.0, u_ssr.previous_view_projection_inverse);
    let far_point = ssr_world_position(uv, 0.5, u_ssr.previous_view_projection_inverse);
    let direction = far_point - near_point;
    let denominator = dot(direction, normal);
    if (abs(denominator) < 1e-6) { return -1.0; }
    let distance = dot(point - near_point, normal) / denominator;
    if (distance < 0.0) { return -1.0; }
    let intersection = near_point + direction * distance;
    let clip = u_render_state.prev_unjittered_view_projection * vec4<f32>(intersection, 1.0);
    if (clip.w <= 1e-5 || clip.z <= 0.0 || clip.z > clip.w) { return -1.0; }
    return projection_depth_to_view_depth(u_render_state.prev_unjittered_projection_inverse, clip.z / clip.w);
}
