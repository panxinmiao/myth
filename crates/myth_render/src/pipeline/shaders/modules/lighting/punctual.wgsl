// ── Punctual Light Evaluation (Pure Function Module) ─────────────────────
//
// Resolves a light's type (directional / point / spot) and computes
// incident light direction, color, and distance/spot attenuation.
// Dispatches shadow queries to modules/lighting/shadow when enabled.
//
// Depends on:
//   - core/common.wgsl (getDistanceAttenuation, getSpotAttenuation, IncidentLight)
//   - modules/lighting/shadow.wgsl (sample_shadow, sample_point_shadow)

{$ include 'modules/lighting/shadow' $}

$$ if USE_ATMOSPHERE_TRANSMITTANCE is defined
{$ include 'entry/utility/atmosphere/transmittance_math' $}

struct AtmosphereBakeParams {
    sun_direction: vec3<f32>,
    sun_intensity: f32,
    moon_direction: vec3<f32>,
    moon_intensity: f32,
    star_axis: vec3<f32>,
    sun_disk_size: f32,
    moon_disk_size: f32,
    planet_radius: f32,
    atmosphere_radius: f32,
    star_intensity: f32,
    star_rotation: f32,
};

@group(3) @binding(11) var t_atmosphere_transmittance: texture_2d<f32>;
@group(3) @binding(12) var<uniform> u_atmosphere_bake_params: AtmosphereBakeParams;

fn sample_celestial_light_transmittance(
    world_position: vec3<f32>,
    direction_to_light: vec3<f32>,
) -> vec3<f32> {
    let planet_radius = u_atmosphere_bake_params.planet_radius;
    let atmosphere_radius = max(
        u_atmosphere_bake_params.atmosphere_radius,
        planet_radius + 1.0,
    );
    if (planet_radius <= 0.0) {
        return vec3<f32>(1.0);
    }

    let max_altitude = max(atmosphere_radius - planet_radius, 1.0);
    let planet_center = vec3<f32>(0.0, -planet_radius, 0.0);
    let altitude = clamp(
        length(world_position - planet_center) - planet_radius,
        0.0,
        max_altitude,
    );
    let trans_uv = transmittance_lut_uv(
        altitude,
        clamp(direction_to_light.y, -1.0, 1.0),
        planet_radius,
        atmosphere_radius,
    );
    return textureSampleLevel(
        t_atmosphere_transmittance,
        s_screen_sampler,
        trans_uv,
        0.0,
    ).rgb;
}
$$ endif

// The attenuation path does not need shadow matrices or area-light data.
// Keep it separate so dense unshadowed light loops can load only these fields.
struct PunctualLight {
    color: vec3<f32>,
    intensity: f32,
    position: vec3<f32>,
    range: f32,
    direction: vec3<f32>,
    decay: f32,
    inner_cone_cos: f32,
    outer_cone_cos: f32,
    light_type: u32,
    flags: u32,
};

fn get_punctual_light_info( light: PunctualLight, geometry: GeometricContext ) -> IncidentLight {
    let light_type = light.light_type;
    var light_info: IncidentLight;

    light_info.visible = true;
    light_info.color = light.color.rgb * light.intensity;

    if ( light_type == 0u ) {
        light_info.direction = -light.direction.xyz;
    } else if ( light_type == 1u ) {
        let i_vector = light.position - geometry.position;
        light_info.direction = normalize(i_vector);
        let light_distance = length(i_vector);
        light_info.color *= getDistanceAttenuation( light_distance, light.range, light.decay );
        light_info.visible = any(light_info.color != vec3<f32>(0.0));
    } else if ( light_type == 2u ) {
        let i_vector = light.position - geometry.position;
        light_info.direction = normalize(i_vector);
        let angle_cos = dot(light_info.direction, -light.direction.xyz);
        let spot_attenuation = getSpotAttenuation(light.outer_cone_cos, light.inner_cone_cos, angle_cos);
        if ( spot_attenuation > 0.0 ) {
            let light_distance = length( i_vector );
            light_info.color = light.color.rgb * light.intensity;
            light_info.color *= spot_attenuation;
            light_info.color *= getDistanceAttenuation( light_distance, light.range, light.decay );
            light_info.visible = any(light_info.color != vec3<f32>(0.0));
        } else {
            light_info.color = vec3<f32>( 0.0 );
            light_info.visible = false;
        }

    }

    $$ if USE_ATMOSPHERE_TRANSMITTANCE is defined
    if (light_info.visible && (light.flags & 3u) != 0u) {
        light_info.color *= sample_celestial_light_transmittance(
            geometry.position,
            light_info.direction,
        );
        light_info.visible = any(light_info.color != vec3<f32>(0.0));
    }
    $$ endif

    return light_info;
}

fn get_light_info( light: Struct_lights, geometry: GeometricContext ) -> IncidentLight {
    return get_punctual_light_info(PunctualLight(
        light.color,
        light.intensity,
        light.position,
        light.range,
        light.direction,
        light.decay,
        light.inner_cone_cos,
        light.outer_cone_cos,
        light.light_type,
        light.flags,
    ), geometry);
}

fn evaluate_light_visibility(
    light: Struct_lights,
    geometry: GeometricContext,
    receive_shadows: bool,
) -> IncidentLight {
    var punctual_light = get_light_info(light, geometry);

    $$ if HAS_SHADOWS and RECEIVE_SHADOWS
    if (punctual_light.visible && receive_shadows) {
        let receiver_normal = shadow_receiver_normal(geometry);
        let shadow_pos = geometry.position + receiver_normal * light.shadow_normal_bias;
        var shadow = 1.0;

        if (light.light_type == 1u && light.point_shadow_index >= 0) {
            shadow = sample_filtered_point_shadow(light, shadow_pos, receiver_normal);
        } else if (light.shadow_layer_index >= 0) {
            if (light.light_type == 0u && light.cascade_count > 1u) {
                let view_pos = u_render_state.view_matrix * vec4<f32>(geometry.position, 1.0);
                let view_depth = -view_pos.z;

                var cascade_idx = light.cascade_count - 1u;
                if (view_depth < light.cascade_splits.x) {
                    cascade_idx = 0u;
                } else if (light.cascade_count > 1u && view_depth < light.cascade_splits.y) {
                    cascade_idx = 1u;
                } else if (light.cascade_count > 2u && view_depth < light.cascade_splits.z) {
                    cascade_idx = 2u;
                }

                shadow = sample_filtered_shadow(light, cascade_idx, shadow_pos, receiver_normal);
            } else {
                shadow = sample_filtered_shadow(light, 0u, shadow_pos, receiver_normal);
            }
        }

        punctual_light.color *= shadow;

        if (shadow <= 0.0001) {
            punctual_light.visible = false;
        }
    }
    $$ endif

    return punctual_light;
}
