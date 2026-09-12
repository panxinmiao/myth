// Contact-hardening shadow-map filtering. PCF remains the per-light default.
// Distances are reconstructed from the actual raster projection, never from
// camera depth. All patterns are deterministic: no temporal noise/history.
// Uses existing depth textures with a non-filtering sampler for raw gathers.
// WebGPU forbids using the filtering screen sampler with a depth texture,
// even though textureGather itself does not interpolate depth values.
@group(3) @binding(16) var s_shadow_map_raw: sampler;

fn pcss_finite(value: f32) -> bool {
    return abs(value) <= 3.402823e38;
}

fn shadow_receiver_normal(geometry: GeometricContext) -> vec3<f32> {
    // Both filters use the real receiver plane rather than normal-map detail.
    // Custom contexts leaving this field zero retain their existing normal.
    let length_sq = dot(geometry.shadow_normal, geometry.shadow_normal);
    if (pcss_finite(length_sq) && length_sq > 1e-10) {
        return geometry.shadow_normal * inverseSqrt(length_sq);
    }
    let fallback_length_sq = dot(geometry.normal, geometry.normal);
    if (pcss_finite(fallback_length_sq) && fallback_length_sq > 1e-10) {
        return geometry.normal * inverseSqrt(fallback_length_sq);
    }
    return vec3<f32>(0.0);
}

fn shadow_disk(index: u32, count: u32) -> vec2<f32> {
    // Opposite pairs keep the kernel centered even at low sample budgets.
    let pair = index / 2u;
    let radius = sqrt((f32(pair) + 0.5) / ceil(f32(count) * 0.5));
    let angle = f32(pair) * 2.39996323;
    let sign = select(1.0, -1.0, (index & 1u) != 0u);
    return sign * radius * vec2<f32>(cos(angle), sin(angle));
}

fn pcss_search_disk(index: u32, count: u32) -> vec2<f32> {
    // A wide search with a uniform disk can miss a small central blocker
    // altogether. Always inspect the center and concentrate the remaining
    // samples near it while still reaching the full bounded search extent.
    if (index == 0u) { return vec2<f32>(0.0); }
    let disk = shadow_disk(index - 1u, count - 1u);
    return disk * dot(disk, disk);
}

fn shadow_tangent(normal: vec3<f32>) -> vec3<f32> {
    let axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(normal.y) > 0.9);
    return normalize(cross(axis, normal));
}

fn pcss_valid_projection(projection: vec4<f32>) -> bool {
    return all(abs(projection) <= vec4<f32>(3.402823e38))
        && projection.y > projection.x && all(projection.zw > vec2<f32>(0.0));
}

fn pcss_linear_depth(depth: f32, projection: vec4<f32>, orthographic: bool) -> f32 {
    if (orthographic) {
        return mix(projection.x, projection.y, depth);
    }
    return projection.x * projection.y
        / max(projection.y - depth * (projection.y - projection.x), 1e-8);
}

fn shadow_perspective_depth(distance: f32, near: f32, far: f32) -> f32 {
    return far * (distance - near) / max(distance * (far - near), 1e-8);
}

fn pcss_enabled(light: Struct_lights, projection: vec4<f32>) -> bool {
    return light.shadow_filter_params.x == 1u && pcss_valid_projection(projection)
        && all(abs(light.shadow_softness.xyz) <= vec3<f32>(3.402823e38));
}

// A world plane is also a plane in NDC. Project two tangent differentials to
// obtain its exact depth gradient, avoiding derivatives in divergent light
// loops and preventing a wide filter from treating the receiver as a blocker.
fn shadow_receiver_gradient(matrix: mat4x4<f32>, clip: vec4<f32>, normal: vec3<f32>) -> vec2<f32> {
    let normal_length_sq = dot(normal, normal);
    if (!pcss_finite(normal_length_sq) || normal_length_sq <= 1e-10) {
        return vec2<f32>(0.0);
    }
    let tangent = shadow_tangent(normal);
    let bitangent = cross(normal, tangent);
    let clip_t = matrix * vec4<f32>(tangent, 0.0);
    let clip_b = matrix * vec4<f32>(bitangent, 0.0);
    let ndc = clip.xyz / clip.w;
    let dt = (clip_t.xyz - ndc * clip_t.w) / clip.w;
    let db = (clip_b.xyz - ndc * clip_b.w) / clip.w;
    let plane = cross(dt, db);
    if (abs(plane.z) <= 1e-10) {
        return vec2<f32>(0.0);
    }
    let gradient = vec2<f32>(-2.0 * plane.x, 2.0 * plane.y) / plane.z;
    return clamp(gradient, vec2<f32>(-1e4), vec2<f32>(1e4));
}

fn sample_filtered_shadow(
    light: Struct_lights,
    cascade: u32,
    position: vec3<f32>,
    normal: vec3<f32>,
) -> f32 {
    let matrix = light.shadow_matrices[cascade];
    let layer = light.shadow_layer_index + i32(cascade);
    let projection = light.shadow_projection[cascade];
    if (!pcss_enabled(light, projection)) {
        return sample_shadow(matrix, layer, position, light.shadow_bias, normal);
    }
    let orthographic = light.light_type == 0u;
    let source_size = select(max(light.shadow_softness.x, 0.0), tan(clamp(light.shadow_softness.y, 0.0, 0.5)), orthographic);
    if (source_size <= 0.0 || (!orthographic && projection.x <= 0.0)) {
        return sample_shadow(matrix, layer, position, light.shadow_bias, normal);
    }
    let clip = matrix * vec4<f32>(position, 1.0);
    if (clip.w <= EPSILON || layer < 0) { return 1.0; }
    let ndc = clip.xyz / clip.w;
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let dimensions = vec2<f32>(textureDimensions(t_shadow_map_2d_array));
    let max_radius = clamp(light.shadow_softness.z, 1.0, 64.0) / dimensions;
    let reference_depth = saturate(ndc.z - light.shadow_bias);
    let receiver = pcss_linear_depth(reference_depth, projection, orthographic);
    let gradient = shadow_receiver_gradient(matrix, clip, normal);
    var search_radius = source_size * (projection.y - projection.x) * projection.zw;
    if (!orthographic) {
        search_radius = source_size * max(receiver - projection.x, 0.0)
            / max(receiver * projection.x, 1e-8) * projection.zw;
    }
    // A sub-texel physical penumbra still needs a small reconstruction
    // footprint. Keep this distinct from the emitter-driven soft-shadow size.
    let min_radius = 1.0 / dimensions;
    search_radius = clamp(search_radius, min_radius, max_radius);
    let blocker_samples = clamp(light.shadow_filter_params.y, 1u, 64u);
    var blocker_depth = 0.0;
    var blocker_count = 0.0;
    for (var i = 0u; i < blocker_samples; i++) {
        let offset = pcss_search_disk(i, blocker_samples) * search_radius;
        let sample_uv = uv + offset;
        if (any(sample_uv <= vec2<f32>(0.0)) || any(sample_uv >= vec2<f32>(1.0))) { continue; }
        // Inspect four raw depths, never an interpolated depth. Bilinear
        // weights make blocker statistics continuous between texel centers.
        let texel_position = sample_uv * dimensions - vec2<f32>(0.5);
        let base = vec2<i32>(floor(texel_position));
        let fraction = fract(texel_position);
        for (var j = 0u; j < 4u; j++) {
            let corner = vec2<i32>(i32(j & 1u), i32(j >> 1u));
            let coordinates = base + corner;
            if (any(coordinates < vec2<i32>(0)) || any(coordinates >= vec2<i32>(dimensions))) { continue; }
            let weights = mix(vec2<f32>(1.0) - fraction, fraction, vec2<f32>(corner));
            let weight = weights.x * weights.y;
            let raw = textureLoad(t_shadow_map_2d_array, coordinates, layer, 0);
            let texel_offset = (vec2<f32>(coordinates) + vec2<f32>(0.5)) / dimensions - uv;
            if (raw < saturate(reference_depth + dot(gradient, texel_offset)) && raw < 1.0) {
                blocker_depth += pcss_linear_depth(raw, projection, orthographic) * weight;
                blocker_count += weight;
            }
        }
    }
    if (blocker_count == 0.0) { return 1.0; }
    let blocker = blocker_depth / blocker_count;
    let separation = max(receiver - blocker, 0.0);
    var radius = source_size * separation * projection.zw;
    if (!orthographic) {
        radius = source_size * separation / max(blocker * receiver, 1e-8) * projection.zw;
    }
    radius = clamp(radius, min_radius, max_radius);
    let filter_samples = clamp(light.shadow_filter_params.z, 1u, 64u);
    // A hardware comparison reads a 2x2 footprint. Cover the receiver-plane
    // depth change inside that footprint as well as the larger disk offset.
    let footprint_bias = dot(abs(gradient), 1.0 / dimensions);
    var visibility = 0.0;
    for (var i = 0u; i < filter_samples; i++) {
        let offset = shadow_disk(i, filter_samples) * radius;
        let sample_uv = uv + offset;
        if (any(sample_uv <= vec2<f32>(0.0)) || any(sample_uv >= vec2<f32>(1.0))) {
            visibility += 1.0;
        } else {
            visibility += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare,
                sample_uv, layer, saturate(reference_depth + dot(gradient, offset) - footprint_bias));
        }
    }
    return visibility / f32(filter_samples);
}

// Intersect the sampled ray with the receiver's tangent plane. Reconstructing
// each ray's own face depth avoids both cube seams and wide-kernel self-shadow.
fn shadow_cube_receiver_distance(
    direction: vec3<f32>, normal: vec3<f32>, plane_distance: f32, fallback_distance: f32,
) -> f32 {
    let denominator = dot(direction, normal);
    if (abs(denominator) > 1e-6) {
        let distance = plane_distance / denominator;
        if (distance > 0.0 && distance < 2.0 * fallback_distance) { return distance; }
    }
    return fallback_distance;
}

fn shadow_cube_footprint_bias(
    ray: vec3<f32>, normal: vec3<f32>, plane_distance: f32,
    projection: vec4<f32>, resolution: f32,
) -> f32 {
    // On each cube face, projected receiver depth is affine in face UV.
    // Its two slopes depend on the normal components perpendicular to the
    // face axis. Bound one texel in each direction to cover gather/PCF's four
    // neighbors; using only the center-ray reference self-shadows oblique planes.
    let direction = abs(ray);
    var slopes = abs(normal.x) + abs(normal.y);
    if (direction.x >= max(direction.y, direction.z)) {
        slopes = abs(normal.y) + abs(normal.z);
    } else if (direction.y >= direction.z) {
        slopes = abs(normal.x) + abs(normal.z);
    }
    let depth_scale = projection.x * projection.y / (projection.y - projection.x);
    return 2.0 * depth_scale * slopes / max(abs(plane_distance) * resolution, 1e-8);
}

fn sample_filtered_point_shadow(light: Struct_lights, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    let projection = light.shadow_projection[0];
    // Area range is measured from the panel edge. Its shadow camera must use
    // the separately stored, expanded far plane, not the illumination cutoff.
    let shadow_range = select(light.range, projection.y, light.light_type == 3u);
    if (!pcss_enabled(light, projection) || projection.x <= 0.0 || light.shadow_softness.x <= 0.0) {
        return sample_point_shadow(light.position, position, shadow_range, light.point_shadow_index, light.shadow_bias, normal);
    }
    let to_receiver = position - light.position;
    let distance = length(to_receiver);
    let major = max(max(abs(to_receiver.x), abs(to_receiver.y)), abs(to_receiver.z));
    if (major <= projection.x || major >= projection.y || light.point_shadow_index < 0) { return 1.0; }
    let direction = to_receiver / max(distance, 1e-8);
    let tangent = shadow_tangent(direction);
    let bitangent = cross(direction, tangent);
    let plane_distance = dot(to_receiver, normal);
    let resolution = f32(textureDimensions(t_shadow_map_cube_array).x);
    // At a face center one texel spans 2/resolution tangent units. Sampling in
    // world directions lets the cube hardware cross faces continuously.
    let max_radius = 2.0 * clamp(light.shadow_softness.z, 1.0, 64.0) / resolution;
    let source_radius = light.shadow_softness.x;
    let min_radius = 2.0 / resolution;
    let search_radius = clamp(source_radius * max(distance - projection.x, 0.0)
        / max(distance * projection.x, 1e-8), min_radius, max_radius);
    let blocker_samples = clamp(light.shadow_filter_params.y, 1u, 64u);
    var blocker_depth = 0.0;
    var blocker_count = 0.0;
    for (var i = 0u; i < blocker_samples; i++) {
        let offset = pcss_search_disk(i, blocker_samples) * search_radius;
        let ray = normalize(direction + tangent * offset.x + bitangent * offset.y);
        let ray_major = max(max(abs(ray.x), abs(ray.y)), abs(ray.z));
        let receiver_distance = shadow_cube_receiver_distance(ray, normal, plane_distance, distance);
        let footprint_bias = shadow_cube_footprint_bias(ray, normal, plane_distance, projection, resolution);
        let ref_depth = saturate(shadow_perspective_depth(receiver_distance * ray_major, projection.x, projection.y) - light.shadow_bias - footprint_bias);
        // Gather reads unfiltered depths using a non-filtering sampler.
        // Average only real blockers, never an interpolation of lit/background.
        let depths = textureGather(t_shadow_map_cube_array, s_shadow_map_raw, ray, light.point_shadow_index);
        for (var j = 0u; j < 4u; j++) {
            if (depths[j] < ref_depth && depths[j] < 1.0) {
                blocker_depth += pcss_linear_depth(depths[j], projection, false) / ray_major;
                blocker_count += 1.0;
            }
        }
    }
    if (blocker_count == 0.0) { return 1.0; }
    let blocker = blocker_depth / blocker_count;
    let radius = clamp(source_radius * max(distance - blocker, 0.0) / max(blocker * distance, 1e-8), min_radius, max_radius);
    let filter_samples = clamp(light.shadow_filter_params.z, 1u, 64u);
    var visibility = 0.0;
    for (var i = 0u; i < filter_samples; i++) {
        let offset = shadow_disk(i, filter_samples) * radius;
        let ray = normalize(direction + tangent * offset.x + bitangent * offset.y);
        let ray_major = max(max(abs(ray.x), abs(ray.y)), abs(ray.z));
        let receiver_distance = shadow_cube_receiver_distance(ray, normal, plane_distance, distance);
        let footprint_bias = shadow_cube_footprint_bias(ray, normal, plane_distance, projection, resolution);
        let ref_depth = saturate(shadow_perspective_depth(receiver_distance * ray_major, projection.x, projection.y) - light.shadow_bias - footprint_bias);
        visibility += textureSampleCompareLevel(t_shadow_map_cube_array, s_shadow_map_compare,
            ray, light.point_shadow_index, ref_depth);
    }
    return visibility / f32(filter_samples);
}
