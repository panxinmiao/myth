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

$$ if HELPER_SCENE_DEPTH is defined
$$ if HELPER_MULTISAMPLED_DEPTH is defined
@group(1) @binding(0) var scene_depth: texture_depth_multisampled_2d;
$$ else
@group(1) @binding(0) var scene_depth: texture_depth_2d;
$$ endif
$$ endif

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
    var color = input.color;
$$ if HELPER_SCENE_DEPTH is defined
    let pixel = vec2<i32>(input.position.xy);
    // Reverse Z: larger depth is nearer. A tiny bias retains coplanar grid
    // lines without bringing genuinely hidden lines in front of geometry.
    let helper_depth = input.position.z * 1.00001;
$$ if HELPER_MULTISAMPLED_DEPTH is defined
    let samples = textureNumSamples(scene_depth);
    var visible = 0.0;
    for (var sample = 0u; sample < samples; sample += 1u) {
        visible += select(0.0, 1.0, helper_depth >= textureLoad(scene_depth, pixel, i32(sample)));
    }
    color.a *= visible / f32(samples);
$$ else
    if (helper_depth < textureLoad(scene_depth, pixel, 0)) { discard; }
$$ endif
$$ endif
    // Linear straight-alpha colour; the sRGB target performs output encoding.
    return color;
}
