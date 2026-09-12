// ── Shadow Sampling (Pure Function Module) ──────────────────────────────
//
// PCF shadow sampling for 2D array and cube array shadow maps.
// Pure functions with no hidden state; all inputs passed as parameters.
//
// Required global resources:
//   - t_shadow_map_2d_array: texture_depth_2d_array
//   - t_shadow_map_cube_array: texture_depth_cube_array
//   - s_shadow_map_compare: sampler_comparison
//
// Depends on: core/common.wgsl (EPSILON)

$$ if HAS_SHADOWS and RECEIVE_SHADOWS

/// Samples a 2D shadow map layer with 17-tap PCF filtering.
fn sample_shadow(shadow_matrix: mat4x4<f32>, shadow_layer_index: i32, world_position: vec3<f32>, bias: f32, normal: vec3<f32>) -> f32 {
    if (shadow_layer_index < 0) {
        return 1.0;
    }

    let shadow_clip = shadow_matrix * vec4<f32>(world_position, 1.0);
    if (abs(shadow_clip.w) <= EPSILON) {
        return 1.0;
    }

    let shadow_ndc = shadow_clip.xyz / shadow_clip.w;
    let shadow_uv = vec2<f32>(
        shadow_ndc.x * 0.5 + 0.5,
        shadow_ndc.y * -0.5 + 0.5
    );

    if (shadow_uv.x <= 0.0 || shadow_uv.x >= 1.0 || shadow_uv.y <= 0.0 || shadow_uv.y >= 1.0) {
        return 1.0;
    }

    let shadow_depth = shadow_ndc.z;
    if (shadow_depth <= 0.0 || shadow_depth >= 1.0) {
        return 1.0;
    }

    let texel = 1.0 / vec2<f32>(textureDimensions(t_shadow_map_2d_array));
    let gradient = shadow_receiver_gradient(shadow_matrix, shadow_clip, normal);
    // Keep the fixed 17-point kernel, but compare each texel against the
    // receiver plane there, including the hardware comparison's footprint.
    let biased_depth = shadow_depth - bias - dot(abs(gradient), texel);
    let offsets = array<vec2<f32>, 17>(
        vec2<f32>(0.0),
        vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, -1.0), vec2<f32>(-1.0, -1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(2.0, 0.0), vec2<f32>(0.0, 2.0), vec2<f32>(2.0, 2.0),
        vec2<f32>(-2.0, 0.0), vec2<f32>(0.0, -2.0), vec2<f32>(-2.0, -2.0),
        vec2<f32>(-2.0, 2.0), vec2<f32>(2.0, -2.0),
    );
    var shadow_sum = 0.0;
    for (var i = 0u; i < 17u; i++) {
        let offset = offsets[i] * texel;
        let uv = shadow_uv + offset;
        if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
            shadow_sum += 1.0;
        } else {
            shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare,
                uv, shadow_layer_index, saturate(biased_depth + dot(gradient, offset)));
        }
    }

    return shadow_sum / 17.0;
}

/// Fixed 17-tap PCF for point and area center-cube shadow maps.
fn sample_point_shadow(
    light_position: vec3<f32>,
    world_position: vec3<f32>,
    light_range: f32,
    cube_index: i32,
    bias: f32,
    normal: vec3<f32>,
) -> f32 {
    if (cube_index < 0) {
        return 1.0;
    }

    let light_to_frag = world_position - light_position;

    let planar_z = max(max(abs(light_to_frag.x), abs(light_to_frag.y)), abs(light_to_frag.z));
    let near = 0.1;

    if (planar_z >= light_range || planar_z <= near) {
        return 1.0;
    }

    // Cube rasterization clamps its projection far plane to near + 0.01 for
    // very short-range lights. Keep attenuation/early-out on the authored
    // light range, but reconstruct comparison depth with the exact same safe
    // projection far plane so the denominator stays positive and receiver
    // depth matches the written cube map.
    let shadow_far = max(light_range, near + 0.01);
    let projection = vec4<f32>(near, shadow_far, 0.5, 0.5);
    let distance = length(light_to_frag);
    let direction = light_to_frag / distance;
    let tangent = shadow_tangent(direction);
    let bitangent = cross(direction, tangent);
    let plane_distance = dot(light_to_frag, normal);
    let resolution = f32(textureDimensions(t_shadow_map_cube_array).x);
    // Two texels at the face center. World-direction offsets cross cube
    // faces continuously; each ray has its own projected receiver depth.
    let radius = 4.0 / resolution;
    var visibility = 0.0;
    for (var i = 0u; i < 17u; i++) {
        var offset = vec2<f32>(0.0);
        if (i > 0u) { offset = shadow_disk(i - 1u, 16u) * radius; }
        let ray = normalize(direction + tangent * offset.x + bitangent * offset.y);
        let major = max(max(abs(ray.x), abs(ray.y)), abs(ray.z));
        let receiver_distance = shadow_cube_receiver_distance(ray, normal, plane_distance, distance);
        let footprint_bias = shadow_cube_footprint_bias(ray, normal, plane_distance, projection, resolution);
        let depth = shadow_perspective_depth(receiver_distance * major, near, shadow_far);
        visibility += textureSampleCompareLevel(t_shadow_map_cube_array, s_shadow_map_compare,
            ray, cube_index, saturate(depth - bias - footprint_bias));
    }
    return visibility / 17.0;
}

{$ include 'modules/lighting/pcss' $}

$$ endif
