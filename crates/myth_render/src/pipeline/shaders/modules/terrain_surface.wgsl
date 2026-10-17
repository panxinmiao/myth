// One surface evaluator is shared by opaque PBR and the normal prepass.
// Texture arrays use local palette order; the CPU resolves stable layer IDs.
struct TerrainSurface {
    color: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    metalness: f32,
};

fn terrain_normalize_tangent(value: vec3f) -> vec3f {
    let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
    if scale < 0.00000001 { return vec3f(0.0, 0.0, 1.0); }
    let scaled = value / scale;
    return scaled * inverseSqrt(dot(scaled, scaled));
}

fn terrain_source_weights(page_uv: vec2f, source: u32) -> vec4f {
    let rect = u_material.weight_rects[source];
    let source_uv = clamp((page_uv - rect.xy) / (rect.zw - rect.xy), vec2f(0.0), vec2f(1.0));
    let weight_uv = (source_uv * u_material.weight_cells + vec2f(0.5)) / (u_material.weight_cells + 1.0);
    return textureSampleLevel(t_terrain_weights, s_terrain_weights, weight_uv, i32(source), 0.0);
}

// Sources are sorted coarse-first. Closed ownership picks the same source at
// both sides of a mixed-LOD edge, including corners and differing palettes.
fn terrain_field_weights(page_uv: vec2f, start: u32, count: u32) -> vec4f {
    var primary = start;
    for (var index = start; index < start + count; index += 1u) {
        let rect = u_material.weight_rects[index];
        if all(page_uv >= rect.xy) && all(page_uv <= rect.zw) {
            primary = index;
            break;
        }
    }
    // Evaluate coarse sources first, including their own coarser neighbours.
    // In a balanced dyadic cut the touching source projections agree, so the
    // fine side reads the same corrected field as the coarse patch, including
    // a corner where levels 0, 1 and 2 meet.
    var corrected: array<vec4f, 32>;
    for (var source = start; source <= primary; source += 1u) {
        let source_rect = u_material.weight_rects[source];
        let point = clamp(page_uv, source_rect.xy, source_rect.zw);
        let band = (source_rect.zw - source_rect.xy) / u_material.weight_cells;
        var accumulated = terrain_source_weights(point, source);
        var total = 1.0;
        var remaining_product = 1.0;
        var fallback = accumulated;
        for (var neighbour = start; neighbour < source; neighbour += 1u) {
            if u_material.weight_meta[neighbour].x <= u_material.weight_meta[source].x { continue; }
            let rect = u_material.weight_rects[neighbour];
            let outside = max(max(rect.xy - point, point - rect.zw), vec2f(0.0)) / band;
            let remaining = smoothstep(0.0, 1.0, max(outside.x, outside.y));
            // Continuous multi-edge blend: base weight = product(r), neighbour
            // weight = (1-r_i)*product(r_j, j!=i). At an exact edge r_i=0,
            // that neighbour owns the result. Equal influences never hard-switch.
            let contribution = (1.0 - remaining) * remaining_product;
            accumulated = accumulated * remaining + corrected[neighbour] * contribution;
            total = total * remaining + contribution;
            remaining_product *= remaining;
            if remaining == 0.0 { fallback = corrected[neighbour]; }
        }
        if total > 0.0 { corrected[source] = accumulated / total; }
        else { corrected[source] = fallback; }
    }
    // The unmodified W>N interior survives; only the one-texel seam band uses
    // the coarse field. No second byte quantization is introduced on the edge.
    return corrected[primary];
}

fn evaluate_terrain_surface(page_uv: vec2<f32>, world_position: vec3<f32>, surface_normal: vec3<f32>, morph_blend: f32) -> TerrainSurface {
    let current_count = u32(u_material.weight_fields.x);
    let previous_count = u32(u_material.weight_fields.y);
    var weights = terrain_field_weights(page_uv, 0u, current_count);
    if previous_count > 0u {
        weights = mix(terrain_field_weights(page_uv, current_count, previous_count), weights, morph_blend);
    }
    weights /= max(dot(weights, vec4f(1.0)), 0.000001);
    let uv_dx = dpdx(page_uv);
    let uv_dy = dpdy(page_uv);
    let detail = 1.0 - smoothstep(u_material.detail_start, u_material.detail_end, distance(u_render_state.camera_position, world_position));
    var color = vec3f(0.0);
    var tangent_normal = vec3f(0.0);
    var roughness = 0.0;
    var metalness = 0.0;
    for (var layer = 0u; layer < u_material.layer_count; layer += 1u) {
        let transform = u_material.layer_uv[layer];
        let uv = transform.xy + page_uv * transform.zw;
        let albedo = textureSampleGrad(t_terrain_albedo, s_terrain_albedo, uv, i32(layer), uv_dx * transform.zw, uv_dy * transform.zw);
        let packed = textureSampleGrad(t_terrain_normal_pbr, s_terrain_normal_pbr, uv, i32(layer), uv_dx * transform.zw, uv_dy * transform.zw);
        let params = u_material.layer_params[layer];
        let xy = (packed.xy * 2.0 - vec2f(1.0)) * params.zw;
        let mapped_normal = vec3f(xy, packed.z * 2.0 - 1.0);
        let layer_normal = terrain_normalize_tangent(mix(vec3f(0.0, 0.0, 1.0), mapped_normal, detail));
        color += albedo.rgb * u_material.layer_colors[layer].rgb * weights[layer];
        tangent_normal += layer_normal * weights[layer];
        roughness += packed.w * params.x * weights[layer];
        metalness += albedo.w * params.y * weights[layer];
    }
    let macro_uv = u_material.macro_uv.xy + page_uv * u_material.macro_uv.zw;
    let macro_variation = sin(macro_uv.x * 6.28318530718) * sin(macro_uv.y * 6.28318530718);
    color *= 1.0 + u_material.macro_strength * macro_variation;
    // Terrain U/V point along +X/+Z. Project U onto the base surface; V is
    // reconstructed consistently, including after geometric LOD morphing.
    let base_normal = normalize(surface_normal);
    tangent_normal = terrain_normalize_tangent(tangent_normal);
    var tangent = vec3f(base_normal.y, -base_normal.x, 0.0);
    if dot(tangent, tangent) < 0.00000001 { tangent = vec3f(1.0, 0.0, 0.0); }
    tangent = normalize(tangent);
    let bitangent = normalize(cross(tangent, base_normal));
    let normal = normalize(tangent * tangent_normal.x + bitangent * tangent_normal.y + base_normal * tangent_normal.z);
    return TerrainSurface(color, normal, clamp(roughness, 0.0, 1.0), clamp(metalness, 0.0, 1.0));
}
