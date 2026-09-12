// Finite, single-sided rectangular area-light geometry and radiance.
// Local XY half axes are stored in world space; emission faces local -Z.
// Optional center-projected visibility modulates the integrated LTC radiance.

{$ include 'modules/lighting/ltc' $}

struct RectAreaSample {
    corners: array<vec3<f32>, 4>,
    radiance: vec3<f32>,
    visible: bool,
};

fn rect_finite_scalar(value: f32) -> bool {
    return value == value && abs(value) <= 3.402823e38;
}

fn rect_finite_vec3(value: vec3<f32>) -> bool {
    return all(value == value) && all(abs(value) <= vec3<f32>(3.402823e38));
}

fn rect_edge_distance_squared(position: vec3<f32>, start: vec3<f32>, end: vec3<f32>) -> f32 {
    let edge = end - start;
    let along = clamp(dot(position - start, edge) / max(dot(edge, edge), 1e-20), 0.0, 1.0);
    let delta = position - (start + along * edge);
    return dot(delta, delta);
}

fn rect_nearest_distance_squared(
    position: vec3<f32>,
    center: vec3<f32>,
    half_width: vec3<f32>,
    half_height: vec3<f32>,
    corners: array<vec3<f32>, 4>,
) -> f32 {
    // Solve the full Gram system: independent axis clamping is incorrect for
    // the parallelogram produced by a sheared world transform.
    let relative = position - center;
    let plane_normal = cross(half_width, half_height);
    let determinant = dot(plane_normal, plane_normal);
    // Cross-product cofactors are the same Gram inverse, without subtracting
    // nearly equal squared axis products for strongly sheared panels.
    let coordinates = vec2<f32>(
        dot(relative, cross(half_height, plane_normal)),
        dot(relative, cross(plane_normal, half_width)),
    ) / determinant;
    if (all(abs(coordinates) <= vec2<f32>(1.0))) {
        let delta = relative - coordinates.x * half_width - coordinates.y * half_height;
        return dot(delta, delta);
    }
    var nearest = rect_edge_distance_squared(position, corners[0], corners[1]);
    for (var i = 1u; i < 4u; i++) {
        nearest = min(nearest, rect_edge_distance_squared(position, corners[i], corners[(i + 1u) % 4u]));
    }
    return nearest;
}

fn get_rect_area_sample(light: Struct_lights, position: vec3<f32>) -> RectAreaSample {
    var sample: RectAreaSample;
    sample.visible = false;
    let half_width = light.area_half_width.xyz;
    let half_height = light.area_half_height.xyz;
    if (!rect_finite_vec3(light.position) || !rect_finite_vec3(position)
        || !rect_finite_vec3(light.color) || !rect_finite_vec3(half_width)
        || !rect_finite_vec3(half_height) || !rect_finite_scalar(light.range)
        || !rect_finite_scalar(light.intensity) || light.range <= 0.0 || light.intensity <= 0.0) {
        return sample;
    }
    let facing = -cross(half_width, half_height);
    let area_squared = dot(facing, facing);
    let axis_product = dot(half_width, half_width) * dot(half_height, half_height);
    let range_squared = light.range * light.range;
    let half_diagonal = max(length(half_width + half_height), length(half_width - half_height));
    let radiance = light.color * light.intensity;
    // Keep the same finite and degeneracy domain as extraction and clustered
    // view conversion, so ForceOff and ForceOn cannot disagree for GPU records.
    if (!rect_finite_scalar(area_squared) || !rect_finite_scalar(axis_product)
        || !rect_finite_scalar(range_squared) || range_squared <= 0.0
        || !rect_finite_scalar(half_diagonal + light.range) || !rect_finite_vec3(radiance)
        || area_squared <= max(axis_product * 1e-8, 1e-20)) {
        return sample;
    }
    let relative = position - light.position;
    let front_projection = dot(facing, relative);
    if (!rect_finite_vec3(relative) || !rect_finite_scalar(front_projection) || front_projection <= 0.0) {
        return sample;
    }
    sample.corners = array<vec3<f32>, 4>(
        light.position - half_width - half_height,
        light.position + half_width - half_height,
        light.position + half_width + half_height,
        light.position - half_width + half_height,
    );
    for (var i = 0u; i < 4u; i++) {
        if (!rect_finite_vec3(sample.corners[i])) {
            return sample;
        }
    }
    let distance_squared = rect_nearest_distance_squared(position, light.position, half_width, half_height, sample.corners);
    if (!rect_finite_scalar(distance_squared) || distance_squared >= range_squared) {
        return sample;
    }
    // Geometric falloff is already integrated over the polygon. This is only
    // the finite support window, with no additional inverse-square attenuation.
    let ratio_squared = distance_squared / range_squared;
    let cutoff = pow2(1.0 - ratio_squared * ratio_squared);
    sample.radiance = radiance * cutoff;
    sample.visible = any(sample.radiance > vec3<f32>(0.0));
    return sample;
}

fn evaluate_rect_area_light(
    light: Struct_lights,
    geometry: GeometricContext,
    material: SurfaceContext,
    reflected_light: ptr<function, ReflectedLight>,
    receive_shadows: bool,
) {
    var sample = get_rect_area_sample(light, geometry.position);
    $$ if HAS_SHADOWS and RECEIVE_SHADOWS
    if (sample.visible && receive_shadows && light.point_shadow_index >= 0) {
        let receiver_normal = shadow_receiver_normal(geometry);
        let position = geometry.position + receiver_normal * light.shadow_normal_bias;
        sample.radiance *= sample_filtered_point_shadow(light, position, receiver_normal);
    }
    $$ endif
    if (sample.visible) {
        RE_RectArea(sample, geometry, material, reflected_light);
    }
}
