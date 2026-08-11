// Canonical one-time conversion of a premultiplied Gaussian accumulation.
// Both proxy-free native lighting and the final composite include this helper
// so ReferenceEncoded and LinearLight cannot drift into different resolves.

const GS_COMPOSITING_REFERENCE_ENCODED: u32 = 0u;
const GAMMA22_F16_INPUT_MAX: f32 = 154.601123589358;

fn resolve_gaussian_accumulation(
    accumulation: vec4<f32>,
    compositing_domain: u32,
) -> vec4<f32> {
    if (compositing_domain != GS_COMPOSITING_REFERENCE_ENCODED) {
        return accumulation;
    }

    let alpha = clamp(accumulation.a, 0.0, 1.0);
    if (alpha <= 1e-6) {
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
    return vec4<f32>(pow(encoded_straight, vec3<f32>(2.2)) * alpha, alpha);
}
