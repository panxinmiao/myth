// Gaussian Splatting Composite Shader
//
// Resolves the isolated premultiplied Gaussian accumulation buffer back into
// Myth's linear-HDR scene color. ReferenceEncoded accumulation is blended in
// the KHR sRGB display domain, then converted through the exact EOTF as one layer;
// LinearLight accumulation is already ready for scene composition.

{$ include 'core/full_screen_vertex' $}
{$ include 'entry/utility/3dgs/gaussian_resolve' $}

@group(0) @binding(0)
var accumulation_tex: texture_2d<f32>;
@group(0) @binding(1)
var accumulation_sampler: sampler;

struct CompositeSettings {
    flags: vec4<u32>,
};

@group(0) @binding(2)
var<uniform> settings: CompositeSettings;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let accumulation = textureSampleLevel(accumulation_tex, accumulation_sampler, in.uv, 0.0);
    return resolve_gaussian_accumulation(accumulation, settings.flags.x);
}
