// All stages use the same full-resolution texel representative for each GI texel.
// The serial advances only after a successfully submitted view frame.
fn ssgi_sample_phase(serial: u32) -> vec2<u32> {
    if (u_ssgi.frame_params.z == 0u) { return vec2<u32>(0u); }
    return vec2<u32>((serial & 1u) ^ ((serial & 2u) >> 1u), (serial & 2u) >> 1u);
}

fn ssgi_sample_full_uv(half_pixel: vec2<u32>, serial: u32) -> vec2<f32> {
    let pixel = min(half_pixel * 2u + ssgi_sample_phase(serial),
                    vec2<u32>(u_ssgi.full_resolution.xy) - vec2<u32>(1u));
    return (vec2<f32>(pixel) + vec2<f32>(0.5)) * u_ssgi.full_resolution.zw;
}

fn resolve_full_uv(half_pixel: vec2<u32>) -> vec2<f32> {
    return ssgi_sample_full_uv(half_pixel, u_ssgi.frame_params.x);
}

fn ssgi_full_axis_to_half_pixel(pixel: f32, full_size: u32, phase: u32) -> f32 {
    let half_size = (full_size + 1u) / 2u;
    if (half_size <= 1u) { return 0.0; }
    // An odd extent clamps phase-one's last representative to the last pixel.
    // Its spacing from the penultimate representative is one pixel, not two.
    let penultimate = f32((half_size - 2u) * 2u + phase);
    if ((full_size & 1u) != 0u && phase == 1u && pixel >= penultimate) {
        return f32(half_size - 2u) + pixel - penultimate;
    }
    return (pixel - f32(phase)) * 0.5;
}

fn ssgi_full_uv_to_half_pixel(uv: vec2<f32>, serial: u32) -> vec2<f32> {
    let phase = ssgi_sample_phase(serial);
    let pixel = uv * u_ssgi.full_resolution.xy - vec2<f32>(0.5);
    return vec2<f32>(
        ssgi_full_axis_to_half_pixel(pixel.x, u32(u_ssgi.full_resolution.x), phase.x),
        ssgi_full_axis_to_half_pixel(pixel.y, u32(u_ssgi.full_resolution.y), phase.y));
}
