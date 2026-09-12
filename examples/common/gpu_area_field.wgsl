{{ scene_lighting_structs }}

struct PavilionParams {
    time: f32,
    radiance: f32,
    range: f32,
    count: u32,
};

@group(0) @binding(0) var<uniform> u_field: PavilionParams;
@group(0) @binding(1) var<storage, read_write> st_metadata: LightBufferMetadata;
@group(0) @binding(2) var<storage, read_write> st_lights: array<Struct_lights>;
@group(0) @binding(3) var<storage, read_write> st_count: array<u32>;

// Keep these analytic poses in sync with panel_pose() in gpu_area_lights.rs.
// Only the visible fixture meshes use the CPU version. The light records are
// generated here, never uploaded or read back by the CPU.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index >= u_field.count { return; }
    if index == 0u {
        st_metadata.total_light_count = u_field.count;
        st_metadata.active_local_light_count = u_field.count;
        st_metadata.reserved_0 = 0u;
        st_metadata.reserved_1 = 0u;
        st_count[0] = u_field.count;
    }
    let row = index / 16u;
    let lane = f32(index % 16u);
    let angle = (f32(row) - 1.0) * 0.86;
    let phase = u_field.time * 0.55 + lane * 0.29 + f32(row) * 1.1;
    let position = vec3<f32>(sin(angle) * 4.4,
        2.25 + cos(angle) * 3.5 + sin(phase) * 0.10,
        (lane - 7.5) * 1.75);
    let direction = normalize(vec3<f32>(-position.x, 1.0 - position.y, 0.0));
    let tangent = normalize(cross(-direction, vec3<f32>(0.0, 0.0, 1.0)));
    let roll = sin(phase * 0.73) * 0.23;
    let u = vec3<f32>(0.0, 0.0, cos(roll)) + tangent * sin(roll);
    let v = tangent * cos(roll) - vec3<f32>(0.0, 0.0, sin(roll));
    let colors = array<vec3<f32>, 3>(
        vec3<f32>(1.0, 0.52, 0.22),
        vec3<f32>(0.75, 0.88, 1.0),
        vec3<f32>(0.20, 0.62, 1.0));

    // WGSL zero-initializes local variables, including unused punctual fields
    // and area shadow data. Negative shadow indices explicitly mean no shadow.
    var light: Struct_lights;
    light.light_type = 3u;
    light.color = colors[row];
    light.intensity = u_field.radiance * (0.78 + 0.22 * sin(phase));
    light.position = position;
    light.direction = direction;
    light.range = u_field.range;
    light.area_half_width = vec4<f32>(u * 0.58, 0.0);
    light.area_half_height = vec4<f32>(v * 0.40, 0.0);
    light.shadow_layer_index = -1;
    light.point_shadow_index = -1;
    st_lights[index] = light;
}
