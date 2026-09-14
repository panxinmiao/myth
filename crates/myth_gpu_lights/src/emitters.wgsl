{{ vertex_input_code }}
{{ binding_code }}
{{ scene_lighting_structs }}
{$ include 'core/fragment_output' $}

struct FieldVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> FieldVertex {
    var out: FieldVertex;
    $$ if HAS_GPU_LIGHT_ID is defined
    let index = u32(in.gpu_light_id + 0.5);
    if (index >= u32(u_material.controls.y) || u_material.illumination.w < 0.5) {
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        return out;
    }
    let sample = field_sample(index, u_material.controls, u_material.dimensions, u_material.color_start, u_material.color_end);
    let position = sample.position + in.position.xyz * u_material.illumination.z;
    out.position = u_render_state.unjittered_view_projection * u_model.world_matrix * vec4<f32>(position, 1.0);
    out.color = sample.color * (1.0 + u_material.illumination.x);
    $$ else
    // Accidental assignment to ordinary geometry remains valid and diagnosable.
    out.position = u_render_state.unjittered_view_projection * u_model.world_matrix * vec4<f32>(in.position.xyz, 1.0);
    out.color = vec3<f32>(1.0, 0.0, 1.0);
    $$ endif
    return out;
}

@fragment
fn fs_main(in: FieldVertex) -> FragmentOutput {
    return pack_fragment_output(vec4<f32>(in.color, 1.0));
}
