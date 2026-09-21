// Every stage uses the same fixed representative, including odd viewport edges.
fn ssr_sample_scale() -> f32 {
    return select(1.0, 2.0, u_ssr.denoise_params.y != 0u);
}
fn resolve_full_res_coord(pixel: vec2<i32>) -> vec2<i32> {
    let full_extent = vec2<i32>(u_ssr.full_resolution.xy);
    return clamp(pixel * i32(ssr_sample_scale()), vec2<i32>(0), full_extent - vec2<i32>(1));
}
fn full_res_coord_to_uv(coord: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(coord) + vec2<f32>(0.5)) / u_ssr.full_resolution.xy;
}
fn full_uv_to_reflection_uv(uv: vec2<f32>, reflection_extent: vec2<u32>) -> vec2<f32> {
    let pixel = (uv * u_ssr.full_resolution.xy - vec2<f32>(0.5)) / ssr_sample_scale();
    return (pixel + vec2<f32>(0.5)) / vec2<f32>(reflection_extent);
}
