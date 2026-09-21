{$ include 'modules/normal_encoding' $}

fn ssr_valid_shading_normal_oct(encoded: vec2<f32>) -> bool {
    return all(encoded >= vec2<f32>(0.0)) && all(encoded <= vec2<f32>(1.0));
}

// The two world-normal coordinates occupy independent binary16 alpha channels
// of the existing HDR specular targets. Screen-space effects use single-sample
// opaque rendering; their frame capability gate disables them under MSAA.
fn ssr_load_world_shading_oct(specular: texture_2d<f32>,
    indirect: texture_2d<f32>, coord: vec2<i32>) -> vec2<f32> {
    return vec2<f32>(textureLoad(specular, coord, 0).a, textureLoad(indirect, coord, 0).a);
}

fn ssr_decode_world_shading_normal(encoded: vec2<f32>) -> vec4<f32> {
    if (!ssr_valid_shading_normal_oct(encoded)) { return vec4<f32>(0.0); }
    return vec4<f32>(normal_oct_decode(encoded), 1.0);
}

fn ssr_load_world_shading_normal(specular: texture_2d<f32>,
    indirect: texture_2d<f32>, coord: vec2<i32>) -> vec4<f32> {
    return ssr_decode_world_shading_normal(ssr_load_world_shading_oct(specular, indirect, coord));
}

// Temporal has already written the current representative's original binary16
// oct coordinates here. Spatial/upsampling neighbours need one local load rather
// than revisiting both full-resolution HDR material targets.
fn ssr_cached_world_shading_normal(data: vec4<f32>) -> vec4<f32> {
    if (data.a < 0.5) { return vec4<f32>(0.0); }
    return ssr_decode_world_shading_normal(data.gb);
}

fn ssr_shading_history_matches(normal: vec3<f32>, history: vec4<f32>, roughness: f32) -> bool {
    // A mirror's image changes quickly with its shading direction. Rough
    // lobes permit a wider angle, while receiver geometry is checked separately.
    let threshold = mix(0.995, 0.9, smoothstep(0.1, 0.6, roughness));
    return history.a > 0.5 && ssr_valid_shading_normal_oct(history.gb)
        && dot(normal, normal_oct_decode(history.gb)) >= threshold;
}
