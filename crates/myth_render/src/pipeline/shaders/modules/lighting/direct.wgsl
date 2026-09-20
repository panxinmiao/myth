// One shared direct-light loop for mesh PBR, Phong and native Gaussian PBR.
// Routing depends on each GPU record, never on the CPU scene's light types.

{$ include 'modules/lighting/punctual' $}
{$ include 'modules/lighting/area' $}

fn evaluate_direct_light(
    light: Struct_lights,
    geometry: GeometricContext,
    material: SurfaceContext,
    reflected_light: ptr<function, ReflectedLight>,
    receive_shadows: bool,
) {
    if (light.light_type == 3u) {
        evaluate_rect_area_light(light, geometry, material, reflected_light, receive_shadows);
    } else if (light.light_type <= 2u) {
        let punctual_light = evaluate_light_visibility(light, geometry, receive_shadows);
        if (punctual_light.visible) {
            RE_Direct(punctual_light, geometry, material, reflected_light);
        }
    }
}

fn evaluate_local_direct_light(
    light_index: u32,
    geometry: GeometricContext,
    material: SurfaceContext,
    reflected_light: ptr<function, ReflectedLight>,
    receive_shadows: bool,
) {
    let light_type = st_local_lights[light_index].light_type;
    if (light_type > 2u) {
        evaluate_direct_light(st_local_lights[light_index], geometry, material, reflected_light, receive_shadows);
        return;
    }

    // Field loads avoid copying the full light record, including its shadow
    // matrix arrays, before knowing whether this light affects the fragment.
    let light = PunctualLight(
        st_local_lights[light_index].color,
        st_local_lights[light_index].intensity,
        st_local_lights[light_index].position,
        st_local_lights[light_index].range,
        st_local_lights[light_index].direction,
        st_local_lights[light_index].decay,
        st_local_lights[light_index].inner_cone_cos,
        st_local_lights[light_index].outer_cone_cos,
        light_type,
        st_local_lights[light_index].flags,
    );
    let punctual_light = get_punctual_light_info(light, geometry);
    if (!punctual_light.visible) {
        return;
    }

    $$ if HAS_SHADOWS and RECEIVE_SHADOWS
    if (receive_shadows && (
        (light_type == 1u && st_local_lights[light_index].point_shadow_index >= 0)
        || st_local_lights[light_index].shadow_layer_index >= 0
    )) {
        evaluate_direct_light(st_local_lights[light_index], geometry, material, reflected_light, receive_shadows);
        return;
    }
    $$ endif

    RE_Direct(punctual_light, geometry, material, reflected_light);
}

fn evaluate_direct_lights(
    geometry: GeometricContext,
    material: SurfaceContext,
    reflected_light: ptr<function, ReflectedLight>,
    frag_coord: vec4<f32>,
    receive_shadows: bool,
) {
    $$ if USE_CLUSTERED_SHADING is defined
    let grid_x = max(u_clustered_lighting.screen_dimensions.z, 1u);
    let grid_y = max(u_clustered_lighting.screen_dimensions.w, 1u);
    let grid_z = max(u_clustered_lighting.grid_dimensions.x, 1u);
    let tile_size_x = max(f32(u_clustered_lighting.grid_dimensions.z), 1.0);
    let tile_size_y = max(f32(u_clustered_lighting.grid_dimensions.w), 1.0);
    let directional_light_count = u_environment.directional_light_count;

    let cluster_x = min(u32(frag_coord.x / tile_size_x), grid_x - 1u);
    let cluster_y = min(u32(frag_coord.y / tile_size_y), grid_y - 1u);

    let view_pos = u_render_state.view_matrix * vec4<f32>(geometry.position, 1.0);
    let view_depth = max(-view_pos.z, u_clustered_lighting.depth_params.x);
    let cluster_z = min(
        u32(max(
            floor(log(view_depth) * u_clustered_lighting.depth_params.z
                + u_clustered_lighting.depth_params.w),
            0.0,
        )),
        grid_z - 1u,
    );

    let cluster_index = min(
        cluster_z * (grid_x * grid_y) + cluster_y * grid_x + cluster_x,
        max(u_clustered_lighting.grid_dimensions.y, 1u) - 1u,
    );
    let cluster = st_cluster_records[cluster_index];

    for (var light_index = 0u; light_index < directional_light_count; light_index ++ ) {
        evaluate_direct_light(st_directional_lights[light_index], geometry, material, reflected_light, receive_shadows);
    }

    for (var i = 0u; i < cluster.count; i ++ ) {
        let light_index = st_cluster_light_indices[cluster.offset + i];
        if (light_index >= u_local_light_buffer_metadata.total_light_count) {
            continue;
        }

        evaluate_local_direct_light(light_index, geometry, material, reflected_light, receive_shadows);
    }
    $$ else
    for (var i = 0u; i < u_environment.directional_light_count; i ++ ) {
        evaluate_direct_light(st_directional_lights[i], geometry, material, reflected_light, receive_shadows);
    }

    for (var i = 0u; i < u_local_light_buffer_metadata.total_light_count; i ++ ) {
        evaluate_local_direct_light(i, geometry, material, reflected_light, receive_shadows);
    }
    $$ endif
}
