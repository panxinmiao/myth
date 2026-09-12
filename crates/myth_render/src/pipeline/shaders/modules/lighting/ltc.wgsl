// Linearly transformed cosine integration for rectangular emitters.
// GGX table convention: selfshadow/ltc_code, ltc_quad.fs (Heitz et al.).
// Attribution and the original table license are in assets/ltc/.
// The polygon is clipped exactly to z >= 0 before spherical integration.

// One 64 KiB uniform table preserves sampled-texture and storage-buffer
// budgets on portable WebGPU devices. Each texel interleaves the original
// matrix RGBA16F (xy words) and amplitude RGBA16F (zw words), without refitting.
struct LtcTable { entries: array<vec4<u32>, 4096> };
@group(3) @binding(15) var<uniform> u_ltc_table: LtcTable;

struct LtcTableSample {
    matrix: vec4<f32>,
    amplitude: vec2<f32>,
};

fn ltc_table_texel(coordinate: vec2<u32>) -> LtcTableSample {
    let packed = u_ltc_table.entries[coordinate.y * 64u + coordinate.x];
    return LtcTableSample(
        vec4<f32>(unpack2x16float(packed.x), unpack2x16float(packed.y)),
        unpack2x16float(packed.z),
    );
}

struct LtcCoefficients {
    inverse_transform: mat3x3<f32>,
    amplitude: vec2<f32>,
};

fn ltc_coefficients(normal: vec3<f32>, view: vec3<f32>, roughness: f32) -> LtcCoefficients {
    let position = vec2<f32>(clamp(roughness, 0.0, 1.0), sqrt(1.0 - clamp(dot(normal, view), 0.0, 1.0))) * 63.0;
    let low = vec2<u32>(floor(position));
    let high = min(low + vec2<u32>(1u), vec2<u32>(63u));
    let fraction = fract(position);
    let a = ltc_table_texel(low);
    let b = ltc_table_texel(vec2<u32>(high.x, low.y));
    let c = ltc_table_texel(vec2<u32>(low.x, high.y));
    let d = ltc_table_texel(high);
    // Manual bilinear filtering exactly matches the reference's half-texel
    // UV bias and clamp sampler, and works in nonuniform light control flow.
    let matrix = mix(mix(a.matrix, b.matrix, fraction.x), mix(c.matrix, d.matrix, fraction.x), fraction.y);
    let amplitude = mix(mix(a.amplitude, b.amplitude, fraction.x), mix(c.amplitude, d.amplitude, fraction.x), fraction.y);
    return LtcCoefficients(
        mat3x3<f32>(
            vec3<f32>(matrix.x, 0.0, matrix.y),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(matrix.z, 0.0, matrix.w),
        ),
        amplitude,
    );
}

fn ltc_basis(normal: vec3<f32>, view: vec3<f32>) -> mat3x3<f32> {
    var tangent = view - normal * dot(view, normal);
    if (dot(tangent, tangent) < 1e-10) {
        // At normal incidence V has no tangent projection. The GGX fit is
        // rotationally symmetric there, so any stable perpendicular suffices.
        let axis = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(normal.z) > 0.9);
        tangent = cross(axis, normal);
    }
    tangent = normalize(tangent);
    return transpose(mat3x3<f32>(tangent, cross(normal, tangent), normal));
}

// The normalized cosine distribution integrates to one over a hemisphere.
// Each edge contributes cross(v0,v1).z * angle / (sin(angle) * 2*pi).
fn ltc_edge_integral(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let cross_ab = cross(a, b);
    let sin_angle = length(cross_ab);
    let cos_angle = clamp(dot(a, b), -1.0, 1.0);
    if (sin_angle < 1e-7) {
        // Coincident vertices contribute zero. Exact antipodal endpoints can
        // only occur on a degenerate panel/receiver boundary, also measure zero.
        return 0.0;
    }
    return cross_ab.z * (atan2(sin_angle, cos_angle) / sin_angle) * (0.5 * RECIPROCAL_PI);
}

fn ltc_polygon_integral(
    normal: vec3<f32>,
    view: vec3<f32>,
    position: vec3<f32>,
    inverse_transform: mat3x3<f32>,
    corners: array<vec3<f32>, 4>,
) -> f32 {
    let transform = inverse_transform * ltc_basis(normal, view);
    var transformed: array<vec3<f32>, 4>;
    for (var i = 0u; i < 4u; i++) {
        transformed[i] = transform * (corners[i] - position);
    }

    // Sutherland-Hodgman clipping against the transformed cosine horizon.
    // A convex quadrilateral clipped by one plane has at most five vertices.
    var clipped: array<vec3<f32>, 5>;
    var count = 0u;
    var previous = transformed[3];
    var previous_inside = previous.z > 0.0;
    for (var i = 0u; i < 4u; i++) {
        let current = transformed[i];
        let current_inside = current.z > 0.0;
        if (previous_inside != current_inside) {
            let fraction = previous.z / (previous.z - current.z);
            let intersection = mix(previous, current, fraction);
            clipped[count] = vec3<f32>(intersection.xy, 0.0);
            count++;
        }
        if (current_inside) {
            clipped[count] = current;
            count++;
        }
        previous = current;
        previous_inside = current_inside;
    }
    if (count < 3u) {
        return 0.0;
    }
    for (var i = 0u; i < count; i++) {
        let length_squared = dot(clipped[i], clipped[i]);
        if (length_squared <= 1e-20) {
            return 0.0;
        }
        clipped[i] *= inverseSqrt(length_squared);
    }
    var integral = 0.0;
    for (var i = 0u; i < count; i++) {
        integral += ltc_edge_integral(clipped[i], clipped[(i + 1u) % count]);
    }
    // The CCW integration polygon uses +cross(half_width, half_height).
    // Emitter sidedness is checked separately with its opposite (local -Z).
    return clamp(integral, 0.0, 1.0);
}

fn ltc_specular_integral(
    normal: vec3<f32>,
    view: vec3<f32>,
    position: vec3<f32>,
    corners: array<vec3<f32>, 4>,
    roughness: f32,
    f0: vec3<f32>,
    f90: f32,
) -> vec3<f32> {
    let coefficients = ltc_coefficients(normal, view, roughness);
    let fresnel = f0 * coefficients.amplitude.x + (vec3<f32>(f90) - f0) * coefficients.amplitude.y;
    return fresnel * ltc_polygon_integral(normal, view, position, coefficients.inverse_transform, corners);
}
