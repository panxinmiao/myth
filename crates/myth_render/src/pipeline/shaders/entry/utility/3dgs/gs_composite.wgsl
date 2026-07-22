// Gaussian Splatting Composite Shader
//
// Resolves the isolated premultiplied Gaussian accumulation buffer back into
// Myth's linear-HDR scene color. ReferenceEncoded accumulation is blended in
// the classic 3DGS gamma-2.2 training domain, then converted as one layer;
// LinearLight accumulation is already ready for scene composition.

{$ include 'core/full_screen_vertex' $}

@group(0) @binding(0)
var accumulation_tex: texture_2d<f32>;
@group(0) @binding(1)
var accumulation_sampler: sampler;

struct CompositeSettings {
    flags: vec4<u32>,
    {$ if GS_RELIGHTING $}
    relighting: vec4<f32>,
    {$ endif $}
};

@group(0) @binding(2)
var<uniform> settings: CompositeSettings;

{$ if GS_RELIGHTING $}
@group(0) @binding(3)
var relighting_tex: texture_2d<f32>;
@group(0) @binding(4)
var relighting_sampler: sampler;
{$ endif $}

const GS_COMPOSITING_REFERENCE_ENCODED: u32 = 0u;
const GAMMA22_F16_INPUT_MAX: f32 = 154.601123589358;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let accumulation = textureSampleLevel(accumulation_tex, accumulation_sampler, in.uv, 0.0);
    {$ if GS_RELIGHTING $}
    var resolved = accumulation;
    if settings.flags.x == GS_COMPOSITING_REFERENCE_ENCODED {
        let alpha = clamp(accumulation.a, 0.0, 1.0);
        if alpha <= 1e-6 {
            return vec4<f32>(0.0);
        }

        // Keep the transfer consistent with PlayCanvas's Gaussian gamma helper.
        // Do not clamp the straight encoded color to one: SH fits may legitimately
        // carry values above the display range before the engine's tone mapping.
        let encoded_straight = clamp(
            accumulation.rgb / alpha,
            vec3<f32>(0.0),
            vec3<f32>(GAMMA22_F16_INPUT_MAX),
        );
        resolved = vec4<f32>(pow(encoded_straight, vec3<f32>(2.2)) * alpha, alpha);
    }

    // The proxy pass stores linear lighting in RGB and coverage in alpha.
    // Relighting happens after the Gaussian layer has resolved to linear HDR,
    // while its premultiplied coverage remains unchanged.
    let relighting_sample = textureSampleLevel(
        relighting_tex,
        relighting_sampler,
        in.uv,
        0.0,
    );
    let coverage = clamp(relighting_sample.a, 0.0, 1.0);
    let factor = mix(
        vec3<f32>(settings.relighting.z),
        relighting_sample.rgb * settings.relighting.y,
        coverage,
    );
    let modulation = mix(vec3<f32>(1.0), factor, settings.relighting.x);
    return vec4<f32>(resolved.rgb * modulation, resolved.a);
    {$ else $}
    if settings.flags.x != GS_COMPOSITING_REFERENCE_ENCODED {
        return accumulation;
    }

    let alpha = clamp(accumulation.a, 0.0, 1.0);
    if alpha <= 1e-6 {
        return vec4<f32>(0.0);
    }

    // Keep the transfer consistent with PlayCanvas's Gaussian gamma helper.
    // Do not clamp the straight encoded color to one: SH fits may legitimately
    // carry values above the display range before the engine's tone mapping.
    let encoded_straight = clamp(
        accumulation.rgb / alpha,
        vec3<f32>(0.0),
        vec3<f32>(GAMMA22_F16_INPUT_MAX),
    );
    let linear_premultiplied = pow(encoded_straight, vec3<f32>(2.2)) * alpha;
    return vec4<f32>(linear_premultiplied, alpha);
    {$ endif $}
}
