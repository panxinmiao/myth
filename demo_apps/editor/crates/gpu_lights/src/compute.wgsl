{{ scene_lighting_structs }}
{{ field_sample_code }}
struct FieldParams {
    controls: vec4<f32>, dimensions: vec4<f32>, illumination: vec4<f32>,
    color_start: vec4<f32>, color_end: vec4<f32>, world: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> params: FieldParams;
@group(0) @binding(1) var<storage, read_write> metadata: LightBufferMetadata;
@group(0) @binding(2) var<storage, read_write> lights: array<Struct_lights>;
@group(0) @binding(3) var<storage, read_write> indirect_count: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = u32(params.controls.y);
    if (gid.x >= count) { return; }
    if (gid.x == 0u) {
        metadata.total_light_count = count;
        metadata.active_local_light_count = count;
        metadata.reserved_0 = 0u;
        metadata.reserved_1 = 0u;
        indirect_count[0] = count;
    }
    let sample = field_sample(gid.x, params.controls, params.dimensions, params.color_start, params.color_end);
    var light: Struct_lights;
    light.color = sample.color;
    light.intensity = params.illumination.x;
    light.position = (params.world * vec4<f32>(sample.position, 1.0)).xyz;
    let scale = max(length(params.world[0].xyz), max(length(params.world[1].xyz), length(params.world[2].xyz)));
    light.range = params.illumination.y * scale;
    light.direction = vec3<f32>(0.0, -1.0, 0.0);
    light.decay = 2.0;
    light.light_type = 1u;
    light.flags = 0u;
    light.shadow_layer_index = -1;
    light.point_shadow_index = -1;
    lights[gid.x] = light;
}
