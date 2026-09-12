// Full-resolution native approximate lighting for Gaussian splatting.
//
// Ordinary 3DGS stores view-dependent trained radiance rather than a separated
// material albedo. The resolved straight radiance is therefore used only as an
// approximate PBR base. The compatibility residual remains explicit:
//
//   out.rgb = resolved.rgb * baked_strength
//           + coverage * (direct + ambient + IBL)
//
// Every term is linear and premultiplied exactly once; output alpha is copied
// from the one-time accumulation resolve. Material ID zero is a foreground
// barrier and returns that resolve byte-for-byte at shader precision.

{{ binding_code }}
{{ scene_lighting_structs }}
$$ if USE_CLUSTERED_SHADING is defined
{{ clustered_lighting_structs }}
$$ endif

{$ include 'core/full_screen_vertex' $}
{$ include 'entry/utility/3dgs/gaussian_resolve' $}
{$ include 'core/common' $}
{$ include 'modules/lighting/direct' $}
{$ include 'modules/bsdf/physical' $}

struct GaussianNativeMaterial {
    // roughness, metalness, baked-radiance strength, direct strength
    pbr: vec4<f32>,
    // IBL strength, ambient strength, reserved, reserved
    lighting: vec4<f32>,
    // receive-shadows, reserved...
    flags: vec4<u32>,
};

struct GaussianNativeDeferredSettings {
    // compositing domain, material count, reserved...
    flags: vec4<u32>,
};

@group(1) @binding(0) var t_gaussian_radiance: texture_2d<f32>;
@group(1) @binding(1) var t_gaussian_integrated_normal: texture_2d<f32>;
@group(1) @binding(2) var t_gaussian_surface_depth: texture_depth_2d;
@group(1) @binding(3) var t_gaussian_material_id: texture_2d<u32>;
@group(1) @binding(4) var<storage, read> st_gaussian_materials: array<GaussianNativeMaterial>;
@group(1) @binding(5) var<uniform> u_gaussian_native: GaussianNativeDeferredSettings;

// Group 3 intentionally matches the standard mesh screen layout. Unused
// transmission/SSAO bindings remain in that shared layout but are not declared.
@group(3) @binding(1) var s_screen_sampler: sampler;
@group(3) @binding(3) var t_shadow_map_2d_array: texture_depth_2d_array;
@group(3) @binding(4) var t_shadow_map_cube_array: texture_depth_cube_array;
@group(3) @binding(5) var s_shadow_map_compare: sampler_comparison;
@group(3) @binding(6) var<uniform> u_local_light_buffer_metadata: LightBufferMetadata;
@group(3) @binding(7) var<storage, read> st_local_lights: array<Struct_lights>;
$$ if USE_CLUSTERED_SHADING is defined
@group(3) @binding(8) var<uniform> u_clustered_lighting: ClusteredLightingParams;
@group(3) @binding(9) var<storage, read> st_cluster_records: array<ClusterRecord>;
@group(3) @binding(10) var<storage, read> st_cluster_light_indices: array<u32>;
$$ endif

const F16_MAX: f32 = 65504.0;

fn finite_scalar(value: f32) -> bool {
    return value == value && abs(value) <= F16_MAX;
}

fn finite_vec3(value: vec3<f32>) -> bool {
    return all(value == value) && all(abs(value) <= vec3<f32>(F16_MAX));
}

fn empty_reflected_light() -> ReflectedLight {
    return ReflectedLight(
        vec3<f32>(0.0),
        vec3<f32>(0.0),
        vec3<f32>(0.0),
        vec3<f32>(0.0),
    );
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.position.xy);
    let accumulation = textureLoad(t_gaussian_radiance, pixel, 0);
    let resolved = resolve_gaussian_accumulation(
        accumulation,
        u_gaussian_native.flags.x,
    );
    let material_id = textureLoad(t_gaussian_material_id, pixel, 0).x;

    // Zero also represents a native-disabled Gaussian in front of an enabled
    // one, so it must terminate lighting rather than reveal the rear material.
    if (material_id == 0u) {
        return resolved;
    }
    if (material_id > u_gaussian_native.flags.y) {
        return resolved;
    }

    if (!finite_vec3(resolved.rgb) || !finite_scalar(resolved.a)) {
        return vec4<f32>(0.0);
    }
    let coverage = clamp(resolved.a, 0.0, 1.0);
    if (coverage <= 1e-6) {
        return resolved;
    }

    let integrated_normal = textureLoad(t_gaussian_integrated_normal, pixel, 0).xyz;
    let normal_length_sq = dot(integrated_normal, integrated_normal);
    let depth = textureLoad(t_gaussian_surface_depth, pixel, 0);
    if (!finite_vec3(integrated_normal)
        || normal_length_sq <= 1e-10
        || !finite_scalar(depth)
        || depth <= 0.0
        || depth > 1.0) {
        return resolved;
    }

    let clip = vec4<f32>(
        in.uv.x * 2.0 - 1.0,
        1.0 - in.uv.y * 2.0,
        depth,
        1.0,
    );
    let world_h = u_render_state.view_projection_inverse * clip;
    if (!finite_scalar(world_h.w) || abs(world_h.w) <= EPSILON) {
        return resolved;
    }
    let world_position = world_h.xyz / world_h.w;
    let view_vector = u_render_state.camera_position - world_position;
    if (!finite_vec3(world_position)
        || !finite_vec3(view_vector)
        || dot(view_vector, view_vector) <= 1e-10) {
        return resolved;
    }

    let material_record = st_gaussian_materials[material_id - 1u];
    let roughness = clamp(material_record.pbr.x, 0.0525, 1.0);
    let metalness = clamp(material_record.pbr.y, 0.0, 1.0);
    let approximate_base_unclamped = resolved.rgb / coverage;
    if (!finite_vec3(approximate_base_unclamped)) {
        return resolved;
    }
    let approximate_base = clamp(
        approximate_base_unclamped,
        vec3<f32>(0.0),
        vec3<f32>(F16_MAX),
    );
    let normal = normalize(integrated_normal);
    let view = normalize(view_vector);

    var geometry: GeometricContext;
    geometry.position = world_position;
    geometry.normal = normal;
    // Native Gaussians provide an integrated surface normal, not a triangle plane.
    geometry.shadow_normal = normal;
    geometry.view_dir = view;

    var material: SurfaceContext;
    material.diffuse_color = approximate_base * (1.0 - metalness);
    material.roughness = roughness;
    material.specular_color = mix(vec3<f32>(0.04), approximate_base, metalness);
    material.specular_f90 = 1.0;

    var direct = empty_reflected_light();
    evaluate_direct_lights(
        geometry,
        material,
        &direct,
        in.position,
        material_record.flags.x != 0u,
    );
    let direct_light = direct.direct_diffuse + direct.direct_specular;

    var ambient = empty_reflected_light();
    RE_IndirectDiffuse(
        getAmbientLightIrradiance(u_environment.ambient_light.rgb),
        geometry,
        material,
        &ambient,
    );
    let ambient_light = ambient.indirect_diffuse + ambient.indirect_specular;

    var ibl_light = vec3<f32>(0.0);
    $$ if USE_IBL is defined
    let ibl_view = rotate_ibl_direction_y(
        view,
        u_environment.env_map_rotation,
    );
    let ibl_normal = rotate_ibl_direction_y(
        normal,
        u_environment.env_map_rotation,
    );
    var ibl = empty_reflected_light();
    RE_IndirectSpecular(
        getIBLRadiance(ibl_view, normal, roughness),
        getIBLIrradiance(ibl_normal),
        vec3<f32>(0.0),
        geometry,
        material,
        &ibl,
    );
    ibl_light = ibl.indirect_diffuse + ibl.indirect_specular;
    $$ endif

    // resolved.rgb is already premultiplied. Lighting functions above return
    // straight linear contributions, so coverage is applied exactly once.
    let lighting = direct_light * material_record.pbr.w
        + ambient_light * material_record.lighting.y
        + ibl_light * material_record.lighting.x;
    let final_rgb = resolved.rgb * material_record.pbr.z + coverage * lighting;
    if (!finite_vec3(final_rgb)) {
        return resolved;
    }
    return vec4<f32>(
        clamp(final_rgb, vec3<f32>(-F16_MAX), vec3<f32>(F16_MAX)),
        resolved.a,
    );
}
