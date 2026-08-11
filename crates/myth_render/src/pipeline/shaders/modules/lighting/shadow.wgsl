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
fn sample_shadow(shadow_matrix: mat4x4<f32>, shadow_layer_index: i32, world_position: vec3<f32>, bias: f32) -> f32 {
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

    let biased_depth = saturate(shadow_depth - bias);
    var shadow_sum = 0.0;

    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth);
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(1, 0));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(0, 1));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(1, 1));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(-1, 0));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(0, -1));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(-1, -1));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(-1, 1));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(1, -1));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(2, 0));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(0, 2));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(2, 2));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(-2, 0));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(0, -2));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(-2, -2));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(-2, 2));
    shadow_sum += textureSampleCompareLevel(t_shadow_map_2d_array, s_shadow_map_compare, shadow_uv, shadow_layer_index, biased_depth, vec2<i32>(2, -2));

    return shadow_sum / 17.0;
}

/// Samples an omnidirectional cube shadow map for point lights.
fn sample_point_shadow(
    light_position: vec3<f32>,
    world_position: vec3<f32>,
    light_range: f32,
    cube_index: i32,
    bias: f32,
) -> f32 {
    if (cube_index < 0) {
        return 1.0;
    }

    let light_to_frag = world_position - light_position;

    let planar_z = max(max(abs(light_to_frag.x), abs(light_to_frag.y)), abs(light_to_frag.z));

    if (planar_z >= light_range || planar_z <= EPSILON) {
        return 1.0;
    }

    let near = 0.1;
    // Cube rasterization clamps its projection far plane to near + 0.01 for
    // very short-range lights. Keep attenuation/early-out on the authored
    // light range, but reconstruct comparison depth with the exact same safe
    // projection far plane so the denominator stays positive and receiver
    // depth matches the written cube map.
    let shadow_far = max(light_range, near + 0.01);
    let ref_depth = (shadow_far * (planar_z - near))
        / (planar_z * (shadow_far - near));
    let biased_depth = saturate(ref_depth - bias);

    return textureSampleCompareLevel(
        t_shadow_map_cube_array,
        s_shadow_map_compare,
        light_to_frag,
        cube_index,
        biased_depth,
    );
}

$$ endif
