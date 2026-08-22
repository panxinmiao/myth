// Canonical one-time conversion of a premultiplied Gaussian accumulation.
// Both native lighting and the final composite include this helper
// so ReferenceEncoded and LinearLight cannot drift into different resolves.

const GS_COMPOSITING_REFERENCE_ENCODED: u32 = 0u;
const SRGB_F16_INPUT_MAX: f32 = 107.10451;

fn gaussian_srgb_eotf_component(encoded: f32) -> f32 {
    if encoded <= 0.04045 {
        return encoded / 12.92;
    }
    return pow((encoded + 0.055) / 1.055, 2.4);
}

fn gaussian_srgb_eotf(encoded: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        gaussian_srgb_eotf_component(encoded.r),
        gaussian_srgb_eotf_component(encoded.g),
        gaussian_srgb_eotf_component(encoded.b),
    );
}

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

    // Decode the completed display-encoded layer with the exact sRGB EOTF.
    // Do not clamp the straight encoded color to one: SH fits may legitimately
    // carry values above the display range before the engine's tone mapping.
    let encoded_straight = clamp(
        accumulation.rgb / alpha,
        vec3<f32>(0.0),
        vec3<f32>(SRGB_F16_INPUT_MAX),
    );
    return vec4<f32>(gaussian_srgb_eotf(encoded_straight) * alpha, alpha);
}
