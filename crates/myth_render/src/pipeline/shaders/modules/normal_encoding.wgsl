// Continuous octahedral coordinates, stored as two independent float channels.
// The whole [0, 1]^2 domain is valid, including (0, 0) for the negative pole.
fn normal_oct_encode(normal: vec3<f32>) -> vec2<f32> {
    let n = normal / max(abs(normal.x) + abs(normal.y) + abs(normal.z), 1e-10);
    var encoded = n.xy;
    if (n.z < 0.0) {
        encoded = (vec2<f32>(1.0) - abs(n.yx))
            * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
    }
    return encoded * 0.5 + 0.5;
}

fn normal_oct_decode(encoded: vec2<f32>) -> vec3<f32> {
    let f = encoded * 2.0 - 1.0;
    var normal = vec3<f32>(f, 1.0 - abs(f.x) - abs(f.y));
    if (normal.z < 0.0) {
        normal = vec3<f32>((vec2<f32>(1.0) - abs(normal.yx))
            * select(vec2<f32>(-1.0), vec2<f32>(1.0), normal.xy >= vec2<f32>(0.0)), normal.z);
    }
    return normalize(normal);
}
