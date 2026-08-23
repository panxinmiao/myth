struct WorldMarkerUniforms {
    unjittered_view_projection: mat4x4<f32>,
    viewport_and_inverse: vec4<f32>,
};

struct WorldMarkerInstance {
    anchor_bias: vec4<f32>,
    size_pivot: vec4<f32>,
    uv_rect: vec4<f32>,
    color: vec4<f32>,
    metadata: vec4<u32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> marker_uniforms: WorldMarkerUniforms;
@group(0) @binding(1) var<storage, read> marker_instances: array<WorldMarkerInstance>;
@group(1) @binding(0) var marker_atlas: texture_2d<f32>;
@group(1) @binding(1) var marker_sampler: sampler;

const QUAD_CORNERS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0),
);

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let instance = marker_instances[instance_index];
    let corner = QUAD_CORNERS[vertex_index];
    var clip = marker_uniforms.unjittered_view_projection
        * vec4<f32>(instance.anchor_bias.xyz, 1.0);

    let pixel_offset = (corner - instance.size_pivot.zw) * instance.size_pivot.xy;
    let ndc_offset = vec2<f32>(pixel_offset.x, -pixel_offset.y)
        * (2.0 * marker_uniforms.viewport_and_inverse.zw);
    clip.x = clip.x + ndc_offset.x * clip.w;
    clip.y = clip.y + ndc_offset.y * clip.w;
    // Reverse-Z: increasing NDC depth moves the marker camera-ward.
    clip.z = clip.z + instance.anchor_bias.w * clip.w;

    var output: VertexOutput;
    output.position = clip;
    output.uv = mix(instance.uv_rect.xy, instance.uv_rect.zw, corner);
    output.color = instance.color;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let color = textureSample(marker_atlas, marker_sampler, input.uv) * input.color;
    // The Base layer writes anchor depth.  Transparent atlas texels must not
    // turn the complete rectangular quad into an occluder.
    if color.a <= 0.01 {
        discard;
    }
    return color;
}
