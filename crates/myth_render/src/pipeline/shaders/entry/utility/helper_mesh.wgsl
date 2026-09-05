struct Face { origin: vec4<f32>, edge_u: vec4<f32>, edge_v: vec4<f32>, normal: vec4<f32> };
struct Params { view_projection: mat4x4<f32>, world: mat4x4<f32>, normals: mat4x4<f32>, color: vec4<f32>, style: vec4<f32> };
@group(0) @binding(0) var<storage,read> faces: array<Face>;
@group(0) @binding(1) var<uniform> params: Params;
struct Output { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) normal: vec3<f32> };
@vertex fn vs_main(@builtin(vertex_index) index:u32)->Output {
    let face=faces[index/6u];
    let uv=array<vec2<f32>,6>(vec2(0.,0.),vec2(1.,0.),vec2(1.,1.),vec2(0.,0.),vec2(1.,1.),vec2(0.,1.))[index%6u];
    var result:Output;
    result.position=params.view_projection*params.world*vec4(face.origin.xyz+uv.x*face.edge_u.xyz+uv.y*face.edge_v.xyz,1.);
    result.normal=normalize((params.normals*vec4(face.normal.xyz,0.)).xyz);
    result.uv=uv;return result;
}
@fragment fn fs_main(input:Output)->@location(0) vec4<f32> {
    // Derivatives are evaluated uniformly before wire-only discard. A quad's
    // perimeter has constant pixel width without CPU line tessellation.
    let distance=min(input.uv,vec2(1.)-input.uv)/max(fwidth(input.uv),vec2(0.000001));
    let edge=min(distance.x,distance.y);
    if(params.style.x>0.5 && edge>params.style.y*0.5){discard;}
    let shade=0.55+0.45*max(dot(normalize(input.normal),normalize(vec3(-0.35,0.8,0.45))),0.);
    return vec4(params.color.rgb*select(shade,1.,params.style.x>0.5),params.color.a);
}
