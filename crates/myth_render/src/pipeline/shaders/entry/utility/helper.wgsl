// CPU-expanded clip-space triangles. Rust HelperVertex has the same two
// four-component lanes and a 32-byte storage-array stride.
struct HelperVertex {
    position: vec4<f32>,
    color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> helper_vertices: array<HelperVertex>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let vertex = helper_vertices[index];
    var output: VertexOutput;
    output.position = vertex.position;
    output.color = vertex.color;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Linear straight-alpha colour; the sRGB target performs output encoding.
    return input.color;
}
