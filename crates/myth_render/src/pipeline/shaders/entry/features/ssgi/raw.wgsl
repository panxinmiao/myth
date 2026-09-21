{$ include 'core/full_screen_vertex' $}
{$ include 'modules/raymarch/hiz_traversal' $}
{$ include 'modules/raymarch/frustum_clip' $}

{{ struct_definitions }}
{{ binding_code }}
{{ scene_lighting_structs }}

const SSGI_MAX_STEPS: u32 = {{ ssgi_max_steps }}u;

@group(1) @binding(0) var t_depth: texture_depth_2d;
@group(1) @binding(1) var t_normal: texture_2d<f32>;
@group(1) @binding(2) var t_source_color: texture_2d<f32>;
@group(1) @binding(3) var t_hiz: texture_2d<f32>;
@group(1) @binding(5) var s_linear: sampler;
@group(1) @binding(6) var s_point: sampler;
@group(1) @binding(7) var<uniform> u_ssgi: SsgiUniforms;
$$ if HIGH_END_NOISE is defined
@group(1) @binding(8) var t_blue_noise: texture_2d_array<f32>;
$$ else
@group(1) @binding(8) var t_blue_noise: texture_2d<f32>;
$$ endif
@group(1) @binding(9) var s_blue_noise: sampler;

{$ include 'entry/utility/blue_noise' $}

struct ProjectedSample {
    unjittered_uv: vec2<f32>,
    jittered_uv: vec2<f32>,
    valid: bool,
};

fn saturate(v: f32) -> f32 {
    return clamp(v, 0.0, 1.0);
}

fn unpack_view_normal(packed: vec4<f32>) -> vec3<f32> {
    let raw = packed.xyz * 2.0 - 1.0;
    return normalize(select(vec3<f32>(0.0, 0.0, 1.0), raw, dot(raw, raw) > 1e-5));
}

fn depth_to_linear(z: f32) -> f32 {
    return projection_depth_to_view_depth(u_render_state.unjittered_projection_inverse, z);
}

fn jitter_uv_offset() -> vec2<f32> {
    return vec2<f32>(0.5, -0.5) * u_render_state.jitter;
}

fn jittered_to_unjittered_uv(uv: vec2<f32>) -> vec2<f32> {
    return uv - jitter_uv_offset();
}

fn unjittered_to_jittered_uv(uv: vec2<f32>) -> vec2<f32> {
    return uv + jitter_uv_offset();
}

{$ include 'entry/features/ssgi/sampling' $}

fn reconstruct_view_position(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let view_pos = u_render_state.projection_inverse * ndc;
    let safe_w = max(abs(view_pos.w), 1e-6) * sign(view_pos.w + 1e-6);
    return view_pos.xyz / safe_w;
}

fn project_unjittered_clip(view_pos: vec3<f32>) -> vec4<f32> {
    return u_render_state.unjittered_projection_matrix * vec4<f32>(view_pos, 1.0);
}

fn project_view_position(view_pos: vec3<f32>) -> ProjectedSample {
    let clip = project_unjittered_clip(view_pos);
    if (clip.w <= 1e-5) {
        return ProjectedSample(vec2<f32>(0.0), vec2<f32>(0.0), false);
    }

    let ndc = clip.xyz / clip.w;
    let unjittered_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let jittered_uv = unjittered_to_jittered_uv(unjittered_uv);
    let in_bounds = unjittered_uv.x >= 0.0 && unjittered_uv.x <= 1.0
        && unjittered_uv.y >= 0.0 && unjittered_uv.y <= 1.0
        && jittered_uv.x >= 0.0 && jittered_uv.x <= 1.0
        && jittered_uv.y >= 0.0 && jittered_uv.y <= 1.0;
    return ProjectedSample(unjittered_uv, jittered_uv, in_bounds);
}

fn make_tangent_basis(normal: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(normal.z) > 0.999);
    let tangent = normalize(cross(up, normal));
    let bitangent = cross(normal, tangent);
    return mat3x3<f32>(tangent, bitangent, normal);
}

fn cosine_hemisphere(rnd: vec2<f32>) -> vec3<f32> {
    let phi = 6.28318530718 * rnd.x;
    let cos_theta = sqrt(max(1.0 - rnd.y, 0.0));
    let sin_theta = sqrt(max(rnd.y, 0.0));
    return vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

fn edge_vignette(uv: vec2<f32>) -> f32 {
    let fade_start = clamp(u_ssgi.merge_params.z, 0.0, 0.999);
    let fade_end = max(u_ssgi.merge_params.w, fade_start + 1e-3);
    let edge_dist = abs(uv - vec2<f32>(0.5)) * 2.0;
    return 1.0 - smoothstep(fade_start, fade_end, max(edge_dist.x, edge_dist.y));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let half_pixel = vec2<u32>(in.position.xy);
    let full_uv = resolve_full_uv(half_pixel);
    let depth = textureSampleLevel(t_depth, s_point, full_uv, 0u);
    let normal_packed = textureSampleLevel(t_normal, s_point, full_uv, 0.0);

    if (depth <= 0.0 || normal_packed.a < 0.5) {
        return vec4<f32>(0.0);
    }

    let view_pos = reconstruct_view_position(full_uv, depth);
    let view_normal = unpack_view_normal(normal_packed);
    let noise_vec4 = get_blue_noise(half_pixel, u_ssgi.frame_params.x);
    let random = noise_vec4.rg;

    let ray_dir = normalize(make_tangent_basis(view_normal) * cosine_hemisphere(random));

    // Base shading already includes environment illumination. Screen misses
    // contribute no additional bounce; only on-screen incident radiance is added.
    let fallback = vec3<f32>(0.0);
    let max_distance = u_ssgi.ray_params.y;
    let thickness = u_ssgi.ray_params.z;
    let trace_start_distance = max(u_ssgi.ray_params.w, 0.01);
    if (max_distance <= trace_start_distance) {
        return vec4<f32>(fallback, 1.0);
    }
    let clipped_ray = clip_view_ray_to_frustum(
        view_pos + ray_dir * trace_start_distance,
        view_pos + ray_dir * max_distance,
        u_render_state.unjittered_projection_matrix, u_render_state.jitter);
    if (!clipped_ray.valid) {
        return vec4<f32>(fallback, 1.0);
    }
    let trace_start = clipped_ray.start;
    let ray_end = clipped_ray.end;
    let trace_start_projected = project_view_position(trace_start);
    let ray_end_projected = project_view_position(ray_end);
    // The segment is already inside the actual raster frustum. Clamp endpoint
    // roundoff only; testing the unjittered bounds would discard its border.
    let trace_start_uv = clamp(trace_start_projected.jittered_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let ray_end_uv = clamp(ray_end_projected.jittered_uv, vec2<f32>(0.0), vec2<f32>(1.0));

    let clip_start = project_unjittered_clip(trace_start);
    let clip_end = project_unjittered_clip(ray_end);
    let k0 = 1.0 / max(clip_start.w, 1e-5);
    let k1 = 1.0 / max(clip_end.w, 1e-5);
    let q0 = trace_start * k0;
    let q1 = ray_end * k1;

    let trace = trace_screen_space_ray_hiz(
        HiZTraceSegment(
            trace_start_uv * u_ssgi.full_resolution.xy,
            ray_end_uv * u_ssgi.full_resolution.xy,
            q0,
            q1,
            k0,
            k1,
        ),
        HiZTraceConfig(
            u_ssgi.full_resolution.xy,
            u_render_state.camera_near,
            u_render_state.unjittered_projection_inverse,
            u_ssgi.ray_params.z,
            u_ssgi.lighting_params.y,
            textureNumLevels(t_hiz) - 1u,
            max(SSGI_MAX_STEPS * 4u, 48u),
        ),
        t_hiz,
        t_depth,
    );

    if (!trace.hit) {
        return vec4<f32>(fallback, 1.0);
    }

    // Hi-Z already loaded and validated this representative texel's depth.
    let hit_depth = trace.scene_depth;
    if (hit_depth <= 0.0) {
        return vec4<f32>(fallback, 1.0);
    }

    let hit_linear = depth_to_linear(hit_depth);
    let depth_diff = trace.depth - hit_linear;
    let depth_scaled_thickness = thickness * max(hit_linear, 1.0);
    let max_possible_thickness = select(
        depth_scaled_thickness,
        max(depth_scaled_thickness, max(thickness, 0.05) * 10.0),
        u_ssgi.denoise_params.z != 0u
    );
    if (depth_diff < 0.0 || depth_diff > max_possible_thickness) {
        return vec4<f32>(fallback, 1.0);
    }

    let hit_normal_packed = textureSampleLevel(t_normal, s_point, trace.uv, 0.0);
    if (hit_normal_packed.a < 0.5) {
        return vec4<f32>(fallback, 1.0);
    }

    let hit_normal = unpack_view_normal(hit_normal_packed);
    let thickness_limit = select(
        depth_scaled_thickness,
        max(thickness, 0.05) / max(saturate(abs(hit_normal.z)), 0.1),
        u_ssgi.denoise_params.z != 0u
    );
    if (depth_diff > thickness_limit) {
        return vec4<f32>(fallback, 1.0);
    }

    let bounce_visibility = saturate(dot(hit_normal, -ray_dir));
    if (bounce_visibility <= 1e-4) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // Geometry validation uses the hit texel above, while radiance follows the
    // continuous ray intersection so a smooth source does not step by texels.
    let hit_unjittered_uv = jittered_to_unjittered_uv(trace.ray_uv);
    let source_color = max(textureSampleLevel(t_source_color, s_linear, trace.ray_uv, 0.0).rgb,
        vec3<f32>(0.0)) * edge_vignette(hit_unjittered_uv);

    // Cosine-weighted hemisphere sampling already accounts for the receiving
    // cosine/PDF. Radiance does not attenuate with the distance to the hit.
    return vec4<f32>(source_color, 1.0);
}
