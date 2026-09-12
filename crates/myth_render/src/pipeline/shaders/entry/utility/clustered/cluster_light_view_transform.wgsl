// Pre-transforms local lights into view-space bounding spheres once per frame.
// The .w component stores a conservative effective culling radius derived from
// the runtime distance attenuation curve, so cluster_cull only has to perform
// pure geometric sphere-vs-frustum tests.

{{ binding_code }}
{{ scene_lighting_structs }}

@group(1) @binding(0) var<uniform> u_local_light_buffer_metadata: LightBufferMetadata;
@group(1) @binding(1) var<storage, read> st_local_lights: array<Struct_lights>;
@group(1) @binding(2) var<storage, read_write> st_light_view_positions: array<vec4<f32>>;

const LIGHT_VIEW_TRANSFORM_WG_SIZE: u32 = 64u;
const LIGHT_INTENSITY_CULL_THRESHOLD: f32 = 0.005;
const SPOT_TIGHT_SPHERE_COS_THRESHOLD: f32 = 0.70710678;
const MAX_FINITE_LIGHT_VALUE: f32 = 3.402823466e38;

fn pow2(x: f32) -> f32 {
    return x * x;
}

fn pow4(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2;
}

fn light_distance_attenuation(light_distance: f32, cutoff_distance: f32, decay_exponent: f32) -> f32 {
    var distance_falloff = 1.0 / max(pow(light_distance, decay_exponent), 0.01);
    if (cutoff_distance > 0.0) {
        distance_falloff *= pow2(saturate(1.0 - pow4(light_distance / cutoff_distance)));
    }
    return distance_falloff;
}

// Uses the analytical inverse of the unwindowed distance attenuation curve.
// Ignoring the edge-smoothing window yields a conservative radius, which is
// exactly what clustered culling wants.
fn solve_effective_light_distance(light: Struct_lights) -> f32 {
    if (light.range <= 0.0 || light.intensity <= 0.0) {
        return -1.0;
    }

    let closest_contribution = light.intensity
        * light_distance_attenuation(0.0, light.range, light.decay);
    if (closest_contribution <= LIGHT_INTENSITY_CULL_THRESHOLD) {
        return -1.0;
    }

    let safe_distance = pow(
        light.intensity / LIGHT_INTENSITY_CULL_THRESHOLD,
        1.0 / max(light.decay, 0.01),
    );
    return min(safe_distance, light.range);
}

fn build_spot_bounding_sphere(light: Struct_lights, effective_range: f32) -> vec4<f32> {
    if (light.outer_cone_cos < SPOT_TIGHT_SPHERE_COS_THRESHOLD) {
        let view_pos = (u_render_state.view_matrix * vec4<f32>(light.position, 1.0)).xyz;
        return vec4<f32>(view_pos, effective_range);
    }

    let cos_val = max(light.outer_cone_cos, 1e-4);
    let radius = 0.5 * effective_range / cos_val;
    let sphere_center = light.position + light.direction * radius;
    let sphere_center_view = (u_render_state.view_matrix * vec4<f32>(sphere_center, 1.0)).xyz;
    return vec4<f32>(sphere_center_view, radius);
}

fn build_rect_area_bounding_sphere(light: Struct_lights) -> vec4<f32> {
    let half_width = light.area_half_width.xyz;
    let half_height = light.area_half_height.xyz;
    let normal = cross(half_width, half_height);
    let normal_length_sq = dot(normal, normal);
    let axis_product = dot(half_width, half_width) * dot(half_height, half_height);
    let range_squared = light.range * light.range;
    let half_diagonal = max(length(half_width + half_height), length(half_width - half_height));
    let radius = light.range + half_diagonal;
    // The area integral uses surface radiance and nearest-panel distance.
    // A point-light attenuation inverse is not conservative for this light.
    // Comparisons also reject zero/degenerate, NaN, and infinite GPU inputs.
    if (!(light.range > 0.0 && light.range <= MAX_FINITE_LIGHT_VALUE)
        || !(light.intensity > 0.0 && light.intensity <= MAX_FINITE_LIGHT_VALUE)
        || !(range_squared > 0.0 && range_squared <= MAX_FINITE_LIGHT_VALUE)
        || !(axis_product <= MAX_FINITE_LIGHT_VALUE)
        || !(normal_length_sq > max(axis_product * 1e-8, 1e-20)
            && normal_length_sq <= MAX_FINITE_LIGHT_VALUE)
        || !(radius > 0.0 && radius <= MAX_FINITE_LIGHT_VALUE)
        || !all(abs(light.position) <= vec3<f32>(MAX_FINITE_LIGHT_VALUE))
        || !all(abs(light.color) <= vec3<f32>(MAX_FINITE_LIGHT_VALUE))
        || !all(abs(light.color * light.intensity) <= vec3<f32>(MAX_FINITE_LIGHT_VALUE))) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let view_pos = (u_render_state.view_matrix * vec4<f32>(light.position, 1.0)).xyz;
    return vec4<f32>(view_pos, radius);
}

@compute @workgroup_size(LIGHT_VIEW_TRANSFORM_WG_SIZE)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let light_index = global_id.x;
    let local_light_count = min(
        u_local_light_buffer_metadata.total_light_count,
        min(arrayLength(&st_local_lights), arrayLength(&st_light_view_positions)),
    );
    if light_index >= local_light_count {
        return;
    }

    let light = st_local_lights[light_index];
    if (light.light_type == 3u) {
        st_light_view_positions[light_index] = build_rect_area_bounding_sphere(light);
        return;
    }
    let effective_range = solve_effective_light_distance(light);
    if (effective_range <= 0.0) {
        st_light_view_positions[light_index] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return;
    }

    if (light.light_type == 2u) {
        st_light_view_positions[light_index] = build_spot_bounding_sphere(light, effective_range);
        return;
    }

    let view_pos = (u_render_state.view_matrix * vec4<f32>(light.position, 1.0)).xyz;
    st_light_view_positions[light_index] = vec4<f32>(view_pos, effective_range);
}
