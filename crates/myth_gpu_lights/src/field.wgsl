// One deterministic sampler drives both GPU illumination and visible emitters.
struct FieldSample { position: vec3<f32>, color: vec3<f32> };

fn field_hash(value: u32) -> f32 {
    var x = value * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x & 16777215u) / 16777215.0;
}

fn field_sample(index: u32, controls: vec4<f32>, dimensions: vec4<f32>, start: vec4<f32>, end: vec4<f32>) -> FieldSample {
    let count = u32(controls.y);
    var center: vec3<f32>;
    if (controls.z < 0.5) {
        let side = max(u32(ceil(pow(f32(count), 1.0 / 3.0))), 1u);
        let cell = vec3<u32>(index % side, (index / side) % side, index / (side * side));
        center = (vec3<f32>(cell) + vec3<f32>(0.5)) / f32(side) - vec3<f32>(0.5);
    } else {
        center = vec3<f32>(field_hash(index * 3u), field_hash(index * 3u + 1u), field_hash(index * 3u + 2u)) - vec3<f32>(0.5);
    }
    let phase = controls.x * (6.28318530718 / 12.0);
    let seed = field_hash(index + 31415u) * 6.28318530718;
    let motion = vec3<f32>(sin(phase + seed), sin(phase + seed + 2.1), cos(phase + seed + 0.8)) * (0.25 * controls.w);
    var sample: FieldSample;
    sample.position = (center + motion) * dimensions.xyz;
    let mix_value = select(0.5, f32(index) / f32(max(count - 1u, 1u)), count > 1u);
    sample.color = mix(start.xyz, end.xyz, mix_value);
    return sample;
}
