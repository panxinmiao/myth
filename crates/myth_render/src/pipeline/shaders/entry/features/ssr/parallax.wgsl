// A glossy reflection moves with its virtual image, not with the receiver.
// Reflect the hit about the receiver's shading plane. Depth/disocclusion use the
// separate geometric plane; a material normal map must not tilt that plane.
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
    return normal_oct_decode(encoded);
}

struct SsrReceiverNormals {
    geometry: vec4<f32>,
    shading: vec4<f32>,
};

// Recover the orientation at the receiver's OWN previous pixel before tracing
// its virtual image to a different pixel. Comparing against today's normal
// would reject rotations, while reusing today's normal predicts the wrong image.
fn ssr_previous_receiver_normals(metadata: texture_2d<f32>, virtual_data: texture_2d<f32>,
    surface_uv: vec2<f32>, motion: vec4<f32>, roughness: f32) -> SsrReceiverNormals {
    let invalid = SsrReceiverNormals(vec4<f32>(0.0), vec4<f32>(0.0));
    if ((u_ssr.frame_params.w & 3u) != 1u || motion.w < 0.5
        || motion.z <= 0.0 || motion.z > 1.0) {
        return invalid;
    }
    let previous_uv = surface_uv - motion.xy
        + (u_render_state.prev_jitter - u_render_state.jitter) * vec2<f32>(0.5, -0.5);
    if (any(previous_uv < vec2<f32>(0.0)) || any(previous_uv > vec2<f32>(1.0))) {
        return invalid;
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
    var shading_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var y = 0; y <= 1; y++) {
        for (var x = 0; x <= 1; x++) {
            let coord = base + vec2<i32>(x, y);
            if (any(coord < vec2<i32>(0)) || any(coord >= extent)) { continue; }
            let previous = textureLoad(metadata, coord, 0);
            let previous_shading = textureLoad(virtual_data, coord, 0);
            if (previous.z <= 0.0
                || previous_shading.a < 0.5 || !ssr_valid_shading_normal_oct(previous_shading.gb)
                || abs(exp2(previous.z) - 1.0 - expected_depth) > depth_tolerance
                || abs(previous.w - roughness) > u_ssr.reprojection_params.w) {
                continue;
            }
            let weight = select(1.0 - fraction.x, fraction.x, x == 1)
                * select(1.0 - fraction.y, fraction.y, y == 1);
            normal_sum += ssr_decode_history_normal(previous.xy) * weight;
            shading_sum += normal_oct_decode(previous_shading.gb) * weight;
            weight_sum += weight;
        }
    }
    if (weight_sum <= 1e-4 || dot(normal_sum, normal_sum) <= 1e-8
        || dot(shading_sum, shading_sum) <= 1e-8) {
        return invalid;
    }
    return SsrReceiverNormals(vec4<f32>(normalize(normal_sum), 1.0),
        vec4<f32>(normalize(shading_sum), 1.0));
}

fn ssr_invalid_glossy_history(roughness: f32, raw_confidence: f32, previous_virtual_log: f32) -> bool {
    return roughness <= 0.1 && raw_confidence > 1e-4 && previous_virtual_log <= 0.0;
}

// Find the specular receiver point on the actual geometric plane for a
// locally constant shading normal. Reflecting H around a shading plane through
// the current receiver alone is insufficient: that plane's offset changes as
// the reflection moves across a differently oriented geometric surface.
fn ssr_planar_reflection_point(hit: vec3<f32>, plane: vec3<f32>,
    geometry_normal: vec3<f32>, shading_normal: vec3<f32>,
    inverse_vp: mat4x4<f32>) -> vec4<f32> {
    let h = hit - plane;
    let hit_height = dot(geometry_normal, h);
    if (hit_height <= 1e-5) { return vec4<f32>(0.0); }

    // For an orthographic projection, the reverse-Z column points toward the
    // camera. The outgoing reflected direction is constant over the plane.
    if (inverse_vp[2].w == 0.0) {
        let to_camera = normalize(inverse_vp[2].xyz);
        let outgoing = reflect(-to_camera, shading_normal);
        let denominator = dot(geometry_normal, outgoing);
        if (denominator <= 1e-5 || dot(to_camera, shading_normal) <= 1e-5) {
            return vec4<f32>(0.0);
        }
        return vec4<f32>(hit - outgoing * (hit_height / denominator), 1.0);
    }

    // For finite/infinite perspective, the depth column's homogeneous point
    // is the camera origin. Work relative to the plane to retain local scale.
    let camera = inverse_vp[2].xyz / inverse_vp[2].w;
    let c = camera - plane;
    let camera_height = dot(geometry_normal, c);
    let normal_alignment = dot(geometry_normal, shading_normal);
    if (camera_height <= 1e-5 || abs(normal_alignment) <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let normal_difference = geometry_normal - shading_normal;
    if (dot(normal_difference, normal_difference) <= 1e-8) {
        // Below ~0.006 degrees the normals are numerically the same plane.
        // Preserve the inexpensive mirror-ray intersection for that case.
        let virtual_hit = h - 2.0 * dot(h, shading_normal) * shading_normal;
        let direction = virtual_hit - c;
        return vec4<f32>(plane + c - direction *
            (camera_height / dot(geometry_normal, direction)), 1.0);
    }

    // H-X = lambda * reflect(X-C,Ns). The plane constraint yields
    // camera_height*lambda^2 - b*lambda - hit_height = 0. Opposite signs
    // of the constant/quadratic terms give one positive (visible) root.
    let b = dot(geometry_normal, reflect(c - h, shading_normal));
    let scale = max(max(camera_height, hit_height), abs(b));
    let a_scaled = camera_height / scale;
    let h_scaled = hit_height / scale;
    let b_scaled = b / scale;
    let root = sqrt(b_scaled * b_scaled + 4.0 * a_scaled * h_scaled);
    // Compute lambda/(1+lambda) without cancellation or a large lambda.
    let fraction = select(
        (2.0 * h_scaled) / (2.0 * h_scaled + root - b_scaled),
        (b_scaled + root) / (2.0 * a_scaled + b_scaled + root),
        b_scaled >= 0.0);
    let base = mix(h, c, fraction);
    // Preserve the tangential solution and impose the geometric plane along
    // Ns. This also handles lambda=1 without inverting a singular I+lambda*R.
    let point = base - shading_normal * (dot(geometry_normal, base) / normal_alignment);
    if (dot(shading_normal, c - point) <= 1e-5
        || dot(shading_normal, h - point) <= 1e-5) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(plane + point, 1.0);
}

// XY: raster UV displacement to the previous virtual image. Storing a small
// displacement in binary16 retains subpixel precision at large resolutions.
// ZW: log2(1 + current/previous virtual-image view depth); zero means invalid.
fn ssr_virtual_motion(
    surface_uv: vec2<f32>, depth: f32, world_normal: vec3<f32>, previous_normal: vec4<f32>,
    hit_uv: vec2<f32>, hit_depth: f32,
    receiver_motion: vec4<f32>, hit_motion: vec4<f32>,
    geometry_normal: vec3<f32>, previous_geometry_normal: vec4<f32>,
) -> vec4<f32> {
    let jitter = u_render_state.jitter * vec2<f32>(0.5, -0.5);
    let plane_point = ssr_world_position(surface_uv - jitter, depth, u_render_state.unjittered_view_projection_inverse);
    let hit_point = ssr_world_position(hit_uv - jitter, hit_depth, u_render_state.unjittered_view_projection_inverse);
    let receiver = ssr_planar_reflection_point(hit_point, plane_point, geometry_normal,
        world_normal, u_render_state.unjittered_view_projection_inverse);
    if (receiver.w < 0.5) { return vec4<f32>(0.0); }
    let virtual_point = ssr_mirror_point(hit_point, receiver.xyz, world_normal);
    let current_depth = -(u_render_state.view_matrix * vec4<f32>(virtual_point, 1.0)).z;
    if (current_depth <= 0.0) { return vec4<f32>(0.0); }
    let current_log = log2(1.0 + current_depth);
    if (previous_normal.w < 0.5 || previous_geometry_normal.w < 0.5
        || receiver_motion.w < 0.5 || hit_motion.w < 0.5
        || receiver_motion.z <= 0.0 || hit_motion.z <= 0.0) {
        return vec4<f32>(0.0, 0.0, current_log, 0.0);
    }
    let previous_plane = ssr_previous_world_position(surface_uv, receiver_motion);
    let previous_hit = ssr_previous_world_position(hit_uv, hit_motion);
    let previous_receiver = ssr_planar_reflection_point(previous_hit, previous_plane,
        previous_geometry_normal.xyz, previous_normal.xyz, u_ssr.previous_view_projection_inverse);
    if (previous_receiver.w < 0.5) { return vec4<f32>(0.0, 0.0, current_log, 0.0); }
    let previous_virtual = ssr_mirror_point(previous_hit, previous_receiver.xyz, previous_normal.xyz);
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
