// ── PBR Physical Material Entry Point ────────────────────────────────────
//
// Forward-rendered physically-based material with Cook-Torrance GGX BRDF.
// Supports: IBL, transmission, clearcoat, iridescence, sheen, anisotropy,
// SSAO integration, debug view overrides, and MRT specular split (SSSS).

{{ vertex_input_code }} 
{{ binding_code }}
{{ scene_lighting_structs }}
$$ if USE_CLUSTERED_SHADING is defined
{{ clustered_lighting_structs }}
$$ endif
{$ include 'core/vertex_output' $}
{$ include 'core/fragment_output' $}

$$ if USE_GPU_SCENE is defined
{$ include 'modules/gpu_scene_transform' $}
$$ endif

{$ include 'modules/geometry/morphing' $}
{$ include 'modules/geometry/skinning' $}
{$ include 'core/common' $}
$$ if USE_TERRAIN_MATERIAL
{$ include 'modules/terrain_surface' $}
$$ endif
{$ include 'modules/lighting/direct' $}
{$ include 'modules/bsdf/physical' $}

{$ include 'modules/lighting/iridescence' $}

$$ if USE_TRANSMISSION is defined
    {$ include 'modules/lighting/transmission' $}
$$ endif

{$ include 'core/alpha_test' $}
{$ include 'modules/bsdf/pbr_tone_mapping' $}

// ── Screen / Transient BindGroup (Group 3) ──────────────────────────
//
// Bindings 0-7 are always present. Clustered variants append bindings 8-10
// so non-clustered pipelines keep the original forward layout.
@group(3) @binding(1) var s_screen_sampler: sampler;
@group(3) @binding(2) var t_ssao: texture_2d<f32>;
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

@vertex
$$ if USE_GPU_SCENE is defined
fn vs_main(in: VertexInput, @builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> VertexOutput {
$$ else
fn vs_main(in: VertexInput, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
$$ endif
    var out: VertexOutput;
    $$ if USE_TERRAIN_MATERIAL
        $$ if HAS_TERRAIN_MORPH_POSITION
    out.terrain_phase = in.terrain_morph_blend.x;
        $$ else
    out.terrain_phase = 1.0;
        $$ endif
    $$ endif

    var local_position = vec3<f32>(in.position.xyz);

    $$ if HAS_NORMAL is defined
    var local_normal = vec3<f32>(in.normal.xyz);
    $$ endif

    $$ if HAS_TERRAIN_MORPH_POSITION
    local_position = mix(in.terrain_morph_position, in.position.xyz, in.terrain_morph_blend.x);
        $$ if HAS_NORMAL and HAS_TERRAIN_MORPH_NORMAL
    local_normal = normalize(mix(in.terrain_morph_normal, in.normal.xyz, in.terrain_morph_blend.x));
        $$ endif
    $$ endif

    $$ if HAS_TANGENT is defined
    var object_tangent = vec3<f32>(in.tangent.xyz);
    $$ endif

    // ── Morph Target Blending ────────────────────────────────────────
    $$ if HAS_MORPH_TARGETS
        let morphed = apply_morph_targets(
            vertex_index,
            local_position,
            $$ if HAS_MORPH_NORMALS and HAS_NORMAL
            local_normal,
            $$ endif
            $$ if HAS_MORPH_TANGENTS and HAS_TANGENT
            object_tangent,
            $$ endif
        );
        local_position = morphed.position;
        $$ if HAS_MORPH_NORMALS and HAS_NORMAL
        local_normal = morphed.normal;
        $$ endif
        $$ if HAS_MORPH_TANGENTS and HAS_TANGENT
        object_tangent = morphed.tangent;
        $$ endif
    $$ endif

    var local_pos = vec4<f32>(local_position, 1.0);

    // ── Skeletal Skinning ────────────────────────────────────────────
    $$ if HAS_SKINNING and SUPPORT_SKINNING
        let skinned = compute_skinned_vertex(
            local_pos,
            $$ if HAS_NORMAL
            local_normal,
            $$ endif
            $$ if HAS_TANGENT
            object_tangent,
            $$ endif
            vec4<u32>(in.joints),
            in.weights,
        );
        local_pos = skinned.position;
        $$ if HAS_NORMAL
        local_normal = skinned.normal;
        $$ endif
        $$ if HAS_TANGENT
        object_tangent = skinned.tangent;
        $$ endif
    $$ endif

    $$ if USE_GPU_SCENE is defined
    // Cull validated the generation-stamped visible record. The instance
    // table is immutable between Cull and Draw, so no per-vertex revalidation
    // is required here.
    let gpu_scene_visible = st_gpu_scene_visible_instances[instance_index];
    let gpu_scene_slot = gpu_scene_visible.slot;
    let model_world_matrix = st_gpu_scene_instances[gpu_scene_slot].world_matrix;
        $$ if HAS_NORMAL
    let model_normal_matrix = gpu_scene_normal_matrix_from_inverse(
        st_gpu_scene_instances[gpu_scene_slot].world_matrix_inverse,
    );
        $$ endif
    $$ else
    let model_world_matrix = u_model.world_matrix;
        $$ if HAS_NORMAL
    let model_normal_matrix = u_model.normal_matrix;
        $$ endif
    $$ endif

    let world_pos = model_world_matrix * local_pos;

    $$ if IN_TRANSPARENT_PASS
        out.position = u_render_state.unjittered_view_projection * world_pos;
    $$ else
        out.position = u_render_state.view_projection * world_pos;
    $$ endif

    out.world_position = world_pos.xyz / world_pos.w;

    $$ if HAS_COLOR
    out.color = in.color;
    $$ endif

    $$ if HAS_UV
    out.uv = in.uv;
    $$ endif

    $$ if HAS_NORMAL
    out.geometry_normal = local_normal;
    out.normal = normalize(model_normal_matrix * local_normal);
    $$ endif

    $$ if HAS_TANGENT
    var v_tangent = normalize((model_world_matrix * vec4f(object_tangent, 0.0)).xyz);
    v_tangent = normalize(v_tangent - out.normal * dot(out.normal, v_tangent));
    let v_bitangent = normalize(cross(out.normal, v_tangent) * in.tangent.w);
    out.v_tangent = vec3<f32>(v_tangent);
    out.v_bitangent = vec3<f32>(v_bitangent);
    $$ endif

    {$ include 'mixins/uv_vertex' $}
    return out;
}


@fragment
fn fs_main(
    varyings: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {

    let face_direction = f32(is_front) * 2.0 - 1.0;

    $$ if FLAT_SHADING or HAS_NORMAL is not defined
        let u = dpdx(varyings.world_position);
        let v = dpdy(varyings.world_position);
        var surface_normal = normalize(cross(u, v));
    $$ else
        var surface_normal = normalize(vec3<f32>(varyings.normal));
        surface_normal = surface_normal * face_direction;
    $$ endif

    var receiver_normal = surface_normal;
    $$ if HAS_SHADOWS and RECEIVE_SHADOWS
        let receiver_plane = cross(dpdx(varyings.world_position), dpdy(varyings.world_position));
        let plane_length_sq = dot(receiver_plane, receiver_plane);
        if (plane_length_sq > 1e-20) {
            receiver_normal = receiver_plane * inverseSqrt(plane_length_sq);
            receiver_normal *= select(-1.0, 1.0, dot(receiver_normal, surface_normal) >= 0.0);
        }
    $$ endif

    $$ if USE_TERRAIN_MATERIAL
    let terrain_surface = evaluate_terrain_surface(varyings.uv, varyings.world_position, surface_normal, varyings.terrain_phase);
    var diffuse_color = vec4f(terrain_surface.color, 1.0);
    var opacity = 1.0;
    $$ else
    {$ include 'mixins/material_color' $}
    $$ endif

    let view = normalize(u_render_state.camera_position - varyings.world_position);

    $$ if HAS_NORMAL_MAP is defined or USE_ANISOTROPY is defined
        $$ if HAS_TANGENT is defined
            var tbn = mat3x3f(normalize(varyings.v_tangent), normalize(varyings.v_bitangent), surface_normal);
        $$ else
            $$ if HAS_NORMAL_MAP is defined
                let n_uv = varyings.normal_map_uv; 
            $$ elif HAS_CLEARCOAT_NORMAL_MAP is defined
                let n_uv = varyings.clearcoat_normal_map_uv;
            $$ elif HAS_MAP_UV is defined
                let n_uv = varyings.map_uv;
            $$ else
                let n_uv = varyings.uv;
            $$ endif
            // Differentiate the unnormalized eye vector, not the unit view
            // direction. The helper's legacy -B convention is undone here to
            // match authored glTF tangent handedness for the same surface UVs.
            var tbn = getTangentFrame(-varyings.world_position, surface_normal, n_uv);
            tbn[1] = -tbn[1];
        $$ endif

        tbn[0] = tbn[0] * face_direction;
        tbn[1] = tbn[1] * face_direction;
    $$ endif

    $$ if USE_TERRAIN_MATERIAL
        let normal = terrain_surface.normal;
    $$ elif HAS_NORMAL_MAP is defined
        let normal_map = textureSample( t_normal_map, s_normal_map, varyings.normal_map_uv ) * 2.0 - 1.0;
        let map_n = vec3f(normal_map.xy * u_material.normal_scale, normal_map.z);
        let normal = normalize(tbn * map_n);
    $$ else
        let normal = surface_normal;
    $$ endif

    $$ if USE_CLEARCOAT is defined
        $$ if HAS_CLEARCOAT_NORMAL_MAP is defined
            $$ if HAS_TANGENT is defined
                var tbn_cc = mat3x3f(varyings.v_tangent, varyings.v_bitangent, surface_normal);
            $$ else
                var tbn_cc = getTangentFrame(-varyings.world_position, surface_normal, varyings.clearcoat_normal_map_uv);
                tbn_cc[1] = -tbn_cc[1];
            $$ endif

            tbn_cc[0] = tbn_cc[0] * face_direction;
            tbn_cc[1] = tbn_cc[1] * face_direction;

            var clearcoat_normal_map = textureSample(t_clearcoat_normal_map, s_clearcoat_normal_map, varyings.clearcoat_normal_map_uv ) * 2.0 - 1.0;
            let clearcoat_map_n = vec3f(clearcoat_normal_map.xy * u_material.clearcoat_normal_scale, clearcoat_normal_map.z);
            let clearcoat_normal = normalize(tbn_cc * clearcoat_map_n);
        $$ else
            let clearcoat_normal = surface_normal;
        $$ endif
    $$ endif

    $$ if HAS_SPECULAR_MAP is defined
        let specular_map = textureSample( t_specular_map, s_specular_map, varyings.specular_map_uv );
        let specular_strength = specular_map.r;
    $$ else
        let specular_strength = 1.0;
    $$ endif

    var reflected_light: ReflectedLight = ReflectedLight(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));

    var geometry: GeometricContext;
    geometry.position = varyings.world_position;
    geometry.normal = normal;
    geometry.shadow_normal = receiver_normal;
    geometry.view_dir = view;

    $$ if USE_CLEARCOAT is defined
        geometry.clearcoat_normal = clearcoat_normal;
    $$ endif

    {$ include 'mixins/physical_material_setup' $}

    // ── Debug View: material attribute short-circuit ──────────────────
    $$ if DEBUG_VIEW_ALBEDO is defined
        return pack_fragment_output(vec4<f32>(diffuse_color.rgb, 1.0));
    $$ endif
    $$ if DEBUG_VIEW_ROUGHNESS is defined
        return pack_fragment_output(vec4<f32>(vec3<f32>(roughness_factor), 1.0));
    $$ endif
    $$ if DEBUG_VIEW_METALNESS is defined
        return pack_fragment_output(vec4<f32>(vec3<f32>(metalness_factor), 1.0));
    $$ endif

    evaluate_direct_lights(geometry, material, &reflected_light, varyings.position, true);

    // Indirect Diffuse Light
    let ambient_color = u_environment.ambient_light.rgb;
    var irradiance = getAmbientLightIrradiance( ambient_color );

    $$ if HAS_LIGHT_MAP is defined
        let light_map_color = textureSample(t_light_map, s_light_map, varyings.light_map_uv ).rgb;
        irradiance += light_map_color * u_material.light_map_intensity;
    $$ endif

    RE_IndirectDiffuse( irradiance, geometry, material, &reflected_light );

    $$ if USE_IBL is defined

        let ibl_rotated_view = rotate_ibl_direction_y(
            view,
            u_environment.env_map_rotation,
        );

        $$ if USE_ANISOTROPY is defined
            let ibl_radiance = getIBLAnisotropyRadiance( ibl_rotated_view, normal, material.roughness, material.anisotropy_b, material.anisotropy );
        $$ else
            let ibl_radiance = getIBLRadiance( ibl_rotated_view, normal, material.roughness);
        $$ endif

        var clearcoat_ibl_radiance = vec3<f32>(0.0);
        $$ if USE_CLEARCOAT is defined
            clearcoat_ibl_radiance += getIBLRadiance( ibl_rotated_view, clearcoat_normal, material.clearcoat_roughness );
        $$ endif

        let ibl_rotated_normal = rotate_ibl_direction_y(
            normal,
            u_environment.env_map_rotation,
        );
        let ibl_irradiance = getIBLIrradiance( ibl_rotated_normal );
        RE_IndirectSpecular(ibl_radiance, ibl_irradiance, clearcoat_ibl_radiance, geometry, material, &reflected_light);
    $$ endif

    // ── Ambient Occlusion ────────────────────────────────────────────

    var ambient_occlusion = 1.0;
    $$ if HDR and USE_SSAO
    // Fragment builtin(position) is already in framebuffer pixels. Normalize
    // by the full render viewport, not the half-resolution SSAO dimensions.
    let screen_uv = varyings.position.xy / max(u_render_state.viewport, vec2f(1.0));
    ambient_occlusion = textureSampleLevel(t_ssao, s_screen_sampler, screen_uv, 0.0).r;
    $$ endif

    $$ if HAS_AO_MAP is defined
        let ao_map_intensity = u_material.ao_map_intensity;
        let material_ao = ( textureSample( t_ao_map, s_ao_map, varyings.ao_map_uv ).r - 1.0 ) * ao_map_intensity + 1.0;
        ambient_occlusion *= material_ao;
    $$ endif

    reflected_light.indirect_diffuse *= ambient_occlusion;

    $$ if USE_CLEARCOAT is defined
        clearcoat_specular_indirect *= ambient_occlusion;
    $$ endif

    $$ if USE_SHEEN is defined
        sheen_specular_indirect *= ambient_occlusion;
    $$ endif

    $$ if USE_IBL is defined
        let dot_nv = saturate( dot( geometry.normal, geometry.view_dir ) );
        reflected_light.indirect_specular *= computeSpecularOcclusion( dot_nv, ambient_occlusion, material.roughness );
    $$ endif


    var total_diffuse = reflected_light.direct_diffuse + reflected_light.indirect_diffuse;
    var total_specular = reflected_light.direct_specular + reflected_light.indirect_specular;

    // ── Volume Transmission ──────────────────────────────────────────
    $$ if USE_TRANSMISSION is defined
        let pos = varyings.world_position;
        let v = normalize(u_render_state.camera_position - pos);
        let n = surface_normal;
        let model_matrix = u_model.world_matrix;

        $$ if IN_TRANSPARENT_PASS
            let view_projection_matrix = u_render_state.unjittered_view_projection;
        $$ else
            let view_projection_matrix = u_render_state.view_projection;
        $$ endif

        let transmitted = getIBLVolumeRefraction(
            n, v, material.roughness, material.diffuse_color, material.specular_color, material.specular_f90,
            pos, model_matrix, view_projection_matrix, material.dispersion, material.ior, material.thickness,
            material.attenuation_color, material.attenuation_distance );

        material.transmission_alpha = mix( material.transmission_alpha, transmitted.a, material.transmission );

        total_diffuse = mix( total_diffuse, transmitted.rgb, material.transmission );
    $$ endif

    // ── Final Compositing ────────────────────────────────────────────

    var out_diffuse = total_diffuse;
    var out_specular = total_specular;
    var replaceable_specular = reflected_light.indirect_specular;
    var base_layer_attenuation = 1.0;

    // Emissive
    var emissive_color = u_material.emissive.rgb * u_material.emissive_intensity;
    $$ if HAS_EMISSIVE_MAP is defined
        emissive_color *= textureSample(t_emissive_map, s_emissive_map, varyings.emissive_map_uv).rgb;
    $$ endif
    out_diffuse += emissive_color;

    // Sheen energy compensation
    $$ if USE_SHEEN is defined
        let sheen_energy_comp = 1.0 - 0.157 * max(material.sheen_color.r, max(material.sheen_color.g, material.sheen_color.b));
        out_diffuse *= sheen_energy_comp;
        out_specular *= sheen_energy_comp;
        replaceable_specular *= sheen_energy_comp;
        base_layer_attenuation *= sheen_energy_comp;
        out_specular += (sheen_specular_direct + sheen_specular_indirect);
    $$ endif

    // Clearcoat energy attenuation
    $$ if USE_CLEARCOAT is defined
        let dot_nv_cc = saturate(dot(clearcoat_normal, view));
        let fcc = F_Schlick( material.clearcoat_f0, material.clearcoat_f90, dot_nv_cc );
        let clearcoat_attenuation = 1.0 - material.clearcoat * fcc;
        out_diffuse *= clearcoat_attenuation;
        out_specular *= clearcoat_attenuation;
        replaceable_specular *= clearcoat_attenuation;
        base_layer_attenuation *= clearcoat_attenuation.x;
        out_specular += (clearcoat_specular_direct + clearcoat_specular_indirect) * material.clearcoat;
    $$ endif

    $$ if OPAQUE is defined
        opacity = 1.0;
    $$ endif

    $$ if USE_TRANSMISSION is defined
        opacity *= material.transmission_alpha;
    $$ endif

    // Output
    var out: FragmentOutput;

    $$ if HDR
    out_diffuse = clamp(out_diffuse, vec3<f32>(0.0), vec3<f32>(65000.0));
    out_specular = clamp(out_specular, vec3<f32>(0.0), vec3<f32>(65000.0));
    $$ endif

    var out_color = out_diffuse + out_specular;
    $$ if HAS_MRT_SPECULAR_DATA is defined and USE_SSS is defined
        if (u_material.sss_id != 0u) {
            out_color = out_diffuse;
        }
    $$ endif
    $$ if not HDR
        out_color = apply_pbr_tone_mapping(out_color);
    $$ endif
    out.color = vec4<f32>(out_color, opacity);

    $$ if HAS_MRT_SPECULAR_DATA is defined
    out.specular_data = vec4<f32>(out_specular, metalness_factor);
    $$ endif

    $$ if HAS_MRT_MATERIAL_DATA is defined
    out.material_data = vec4<f32>(material.diffuse_color, material.roughness);
    $$ endif

    $$ if HAS_MRT_REFLECTION_DATA is defined
    // SSR replaces the base lobe, so it follows the evaluated base normal map
    // rather than the independent clearcoat normal or the depth surface plane.
    // Each coordinate occupies its own binary16 channel; RGB remains HDR data.
    let reflection_normal = normal_oct_encode(normal);
    out.specular_data.a = reflection_normal.x;
    // Evaluated IOR/specular maps and layer attenuation, independent of lighting.
    out.reflectance_data = vec4<f32>(material.specular_color * base_layer_attenuation,
        material.specular_f90 * base_layer_attenuation);
    out.indirect_specular_data = vec4<f32>(
        clamp(replaceable_specular, vec3<f32>(0.0), vec3<f32>(65000.0)), reflection_normal.y);
    $$ endif
    return out;
}
