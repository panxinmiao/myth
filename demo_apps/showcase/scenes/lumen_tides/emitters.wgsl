{{ vertex_input_code }}
{{ binding_code }}
{{ scene_lighting_structs }}
{$ include 'core/fragment_output' $}

struct TideVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> TideVertex {
    var out: TideVertex;
    $$ if HAS_PARTICLE_ID is defined
    let index = u32(in.particle_id + 0.5);
    let count = max(u32(u_material.field.z), 512u);
    let stride = 2048u / count;
    let compact_index = index / stride;
    let selected_index = compact_index * stride + (compact_index / 2u) % stride;
    if (selected_index != index) {
        // Every vertex of this octahedron lands beyond the clip volume.
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        return out;
    }
    let sample = tide_sample(index, u_material.field.x, u32(u_material.field.y));
    let position = sample.position + in.position.xyz * sample.size;
    out.position = u_render_state.unjittered_view_projection * u_model.world_matrix * vec4<f32>(position, 1.0);
    out.color = sample.color * (3.5 + sample.intensity * 2.0);
    $$ else
    // An accidental assignment to ordinary geometry must remain valid WGSL.
    // Keep the mesh visible in diagnostic magenta instead of discarding it.
    out.position = u_render_state.unjittered_view_projection * u_model.world_matrix * vec4<f32>(in.position.xyz, 1.0);
    out.color = vec3<f32>(1.0, 0.0, 1.0);
    $$ endif
    return out;
}

@fragment
fn fs_main(in: TideVertex) -> FragmentOutput {
    return pack_fragment_output(vec4<f32>(in.color, 1.0));
}
