{$ include 'modules/depth' $}
{$ include 'entry/features/ssr/shading_normal' $}
{$ include 'entry/features/ssr/surface' $}
{$ include 'core/full_screen_vertex' $}

{{ struct_definitions }}
{{ binding_code }}
{{ scene_lighting_structs }}

@group(1) @binding(0) var t_scene_color: texture_2d<f32>;
@group(1) @binding(1) var t_clean_reflection: texture_2d<f32>;
@group(1) @binding(2) var t_material_data: texture_2d<f32>;
@group(1) @binding(3) var t_indirect_specular: texture_2d<f32>;
@group(1) @binding(4) var t_depth: texture_depth_2d;
@group(1) @binding(5) var t_normal: texture_2d<f32>;
@group(1) @binding(6) var s_linear: sampler;
@group(1) @binding(7) var s_point: sampler;
@group(1) @binding(8) var<uniform> u_ssr: SsrUniforms;
@group(1) @binding(9) var t_raw_parallax: texture_2d<f32>;
@group(1) @binding(10) var t_velocity: texture_2d<f32>;
@group(1) @binding(11) var t_specular_or_normal: texture_2d<f32>;
@group(1) @binding(12) var t_current_shading: texture_2d<f32>;

fn saturate(v: f32) -> f32 {
    return clamp(v, 0.0, 1.0);
}

fn unpack_view_normal(packed: vec4<f32>) -> vec3<f32> {
    let raw = packed.xyz * 2.0 - 1.0;
    return normalize(select(vec3<f32>(0.0, 0.0, 1.0), raw, dot(raw, raw) > 1e-5));
}

fn linearize_depth(z: f32) -> f32 {
    return projection_depth_to_view_depth(u_ssr.projection_inverse, z);
}

struct SurfaceSample {
    depth: f32,
    normal_packed: vec4<f32>,
    coord: vec2<i32>,
};
fn sample_surface_coord(coord: vec2<i32>) -> SurfaceSample {
    return SurfaceSample(textureLoad(t_depth, coord, 0), textureLoad(t_normal, coord, 0), coord);
}
fn sample_reflection_surface(pixel: vec2<i32>) -> SurfaceSample {
    return sample_surface_coord(resolve_full_res_coord(pixel));
}

fn sample_reflection(full_uv: vec2<f32>, full_linear: f32, full_normal: vec3<f32>,
    full_shading: vec3<f32>) -> vec4<f32> {
    let reflection_extent = vec2<i32>(textureDimensions(t_clean_reflection));
    let full_extent = vec2<i32>(i32(u_ssr.full_resolution.x), i32(u_ssr.full_resolution.y));
    if (all(reflection_extent == full_extent)) {
        return textureSampleLevel(t_clean_reflection, s_linear, full_uv, 0.0);
    }

    let max_coord = reflection_extent - vec2<i32>(1, 1);
    let reflection_pos = full_uv_to_reflection_uv(full_uv, vec2<u32>(reflection_extent))
        * vec2<f32>(reflection_extent) - vec2<f32>(0.5);
    let base_coord = vec2<i32>(floor(reflection_pos));
    let frac = fract(reflection_pos);
    let depth_sigma = max(u_ssr.reprojection_params.z * max(full_linear, 1.0), 1e-3);

    var color_sum = vec3<f32>(0.0);
    var confidence_sum = 0.0;
    var weight_sum = 0.0;

    for (var y: i32 = 0; y <= 1; y++) {
        for (var x: i32 = 0; x <= 1; x++) {
            let sample_coord = clamp(base_coord + vec2<i32>(x, y), vec2<i32>(0, 0), max_coord);
            let sample_reflection = textureLoad(t_clean_reflection, sample_coord, 0);
            if (sample_reflection.a <= 1e-4) {
                continue;
            }

            let sample_surface = sample_reflection_surface(sample_coord);
            let sample_depth = sample_surface.depth;
            let sample_normal_packed = sample_surface.normal_packed;
            if (sample_depth <= 0.0 || sample_normal_packed.a < 0.5) {
                continue;
            }

            let sample_linear = linearize_depth(sample_depth);
            let sample_normal = unpack_view_normal(sample_normal_packed);
            let sample_shading = ssr_cached_world_shading_normal(textureLoad(t_current_shading, sample_coord, 0));
            if (sample_shading.w < 0.5) { continue; }
            let bilinear_weight_x = select(1.0 - frac.x, frac.x, x == 1);
            let bilinear_weight_y = select(1.0 - frac.y, frac.y, y == 1);
            let spatial_weight = bilinear_weight_x * bilinear_weight_y;
            let depth_delta = full_linear - sample_linear;
            let depth_weight = exp(
                -(depth_delta * depth_delta) / (2.0 * depth_sigma * depth_sigma)
            );
            let normal_weight = pow(
                saturate(dot(full_normal, sample_normal)),
                u_ssr.shading_params.z
            );
            let shading_weight = pow(saturate(dot(full_shading, sample_shading.xyz)), u_ssr.shading_params.z);
            let weight = spatial_weight * depth_weight * normal_weight * shading_weight;

            color_sum += sample_reflection.rgb * weight;
            confidence_sum += sample_reflection.a * weight;
            weight_sum += weight;
        }
    }

    if (weight_sum <= 1e-4) {
        return vec4<f32>(0.0);
    }

    return vec4<f32>(
        color_sum / max(weight_sum, 1e-4),
        confidence_sum / max(weight_sum, 1e-4)
    );
}

fn merge_environment_reflection(scene: vec3<f32>, environment: vec3<f32>,
    reflection: vec3<f32>, blend: f32) -> vec3<f32> {
    return max(scene + (reflection - environment) * blend, vec3<f32>(0.0));
}

// TAA only has receiver motion. Reduce its second temporal accumulation where
// the already denoised reflection moves differently. Alpha carries this mask
// only across the adjacent SSR merge -> TAA edge; TAA restores alpha to one.
fn reflection_reactivity(uv: vec2<f32>, full_depth: f32, full_normal: vec3<f32>,
    full_shading: vec3<f32>, roughness: f32, reflection_delta: vec3<f32>, merged: vec3<f32>) -> f32 {
    let mirror_weight = 1.0 - smoothstep(0.1, 0.3, roughness);
    if (mirror_weight <= 0.0) { return 0.0; }
    let luminance = vec3<f32>(0.2126, 0.7152, 0.0722);
    let reflection_fraction = saturate(dot(abs(reflection_delta), luminance)
        / max(dot(merged, luminance), 1e-3));
    let conservative_weight = mirror_weight * reflection_fraction;
    let extent = textureDimensions(t_raw_parallax);
    let coord = clamp(vec2<i32>(full_uv_to_reflection_uv(uv, extent) * vec2<f32>(extent)),
        vec2<i32>(0), vec2<i32>(extent) - vec2<i32>(1));
    let representative = sample_reflection_surface(coord);
    let representative_shading = ssr_cached_world_shading_normal(textureLoad(t_current_shading, coord, 0));
    if (representative.depth <= 0.0 || representative.normal_packed.a < 0.5
        || representative_shading.w < 0.5 || dot(full_shading, representative_shading.xyz) < 0.9
        || dot(full_normal, unpack_view_normal(representative.normal_packed)) < 0.9
        || abs(linearize_depth(representative.depth) - full_depth) > max(0.01, full_depth * 0.05)) {
        // Bilateral upsampling can use a different, valid representative.
        // Avoid inventing its velocity from this unrelated nearest surface.
        return conservative_weight;
    }
    let parallax = textureLoad(t_raw_parallax, coord, 0);
    // Temporal/spatial SSR can fill a current trace miss. Its nonzero result
    // still needs protection from a second accumulation along receiver motion.
    if (parallax.z <= 0.0) { return conservative_weight; }
    let motion = textureLoad(t_velocity, representative.coord, 0);
    let receiver_motion = motion.xy + (u_render_state.jitter - u_render_state.prev_jitter)
        * vec2<f32>(0.5, -0.5);
    let disagreement = length((parallax.xy - receiver_motion) * u_ssr.full_resolution.xy);
    let motion_weight = select(1.0 - exp2(-4.0 * disagreement), 1.0, parallax.w <= 0.0 || motion.w < 0.5);
    return conservative_weight * motion_weight;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let source_color = textureSampleLevel(t_scene_color, s_point, in.uv, 0.0);
    let write_reactivity = (u_ssr.frame_params.w & 4u) != 0u;
    let scene_color = vec4<f32>(source_color.rgb, select(source_color.a, 0.0, write_reactivity));
    let surface = sample_surface_coord(vec2<i32>(in.position.xy));
    let depth = surface.depth;
    let normal_packed = surface.normal_packed;
    if (depth <= 0.0 || normal_packed.a < 0.5) {
        return scene_color;
    }

    let view_normal = unpack_view_normal(normal_packed);
    let shading = ssr_load_world_shading_normal(t_specular_or_normal,
        t_indirect_specular, surface.coord);
    if (shading.w < 0.5) { return scene_color; }
    let reflection = sample_reflection(in.uv, linearize_depth(depth), view_normal, shading.xyz);
    if (reflection.a <= 1e-4) {
        return scene_color;
    }

    let material_data = textureSampleLevel(t_material_data, s_point, in.uv, 0.0);
    let specular_data = textureSampleLevel(t_indirect_specular, s_point, in.uv, 0.0);
    let roughness = material_data.a;
    if (roughness > u_ssr.shading_params.x) {
        return scene_color;
    }
    let roughness_weight = 1.0 - smoothstep(
        u_ssr.shading_params.x * 0.5,
        u_ssr.shading_params.x,
        roughness
    );
    let blend = saturate(reflection.a * roughness_weight * u_ssr.ray_params.x);
    let base_specular = specular_data.rgb;
    let ssr_specular = reflection.rgb;
    let merged = merge_environment_reflection(scene_color.rgb, base_specular, ssr_specular, blend);
    var alpha = scene_color.a;
    if (write_reactivity) {
        alpha = reflection_reactivity(in.uv, linearize_depth(depth), view_normal, shading.xyz, roughness,
            (ssr_specular - base_specular) * blend, merged);
    }
    return vec4<f32>(merged, alpha);
}
