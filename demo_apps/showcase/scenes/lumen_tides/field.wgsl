// Shared verbatim by the compute light producer and the visible emitter material.
// All motion is a 12 second periodic function of absolute scene time.
struct TideSample {
    position: vec3<f32>,
    color: vec3<f32>,
    intensity: f32,
    range: f32,
    size: f32,
};

fn tide_sample(index: u32, time: f32, preset: u32) -> TideSample {
    let tau = 6.28318530718;
    let phase = time * (tau / 12.0);
    var sample: TideSample;
    var u = 0.0;
    var wave = 0.0;
    if (index < 256u) {
        u = (f32(index / 8u) + 0.5) / 32.0;
        let band = f32(index % 8u);
        let angle = band * tau / 8.0 + 0.24 * sin(phase + u * tau);
        let center = vec3<f32>(3.8 * sin(tau * u), 0.7 + 1.15 * pow(sin(3.14159265359 * u), 2.0), 11.0 - 26.0 * u);
        sample.position = center + vec3<f32>(0.55 * cos(angle), 0.32 + 0.18 * sin(angle), 0.055 * sin(phase + band));
        wave = 0.5 + 0.5 * sin(u * tau * 2.0 - phase + band * 0.12);
        sample.color = mix(vec3<f32>(1.0, 0.19, 0.07), vec3<f32>(1.0, 0.67, 0.23), wave);
        sample.intensity = 0.10 + 0.12 * wave;
        sample.range = 0.672;
        sample.size = 0.028 + wave * 0.008;
    } else if (index < 1792u) {
        let local = index - 256u;
        u = (f32(local / 8u) + 0.5) / 192.0;
        let lane = f32(local % 8u);
        let theta = (lane + 0.5) / 8.0 * 3.14159265359
            + 0.085 * sin(u * tau * 1.5 + phase + lane * 0.65)
            + 0.025 * sin(u * tau * 4.0 - lane * 0.4);
        sample.position = vec3<f32>(5.7 * cos(theta), 0.55 + 7.7 * sin(theta), 8.0 - 22.0 * u);
        wave = 0.5 + 0.5 * sin(phase - u * tau + theta * 0.4);
        sample.color = mix(vec3<f32>(0.025, 0.24, 0.72), vec3<f32>(0.05, 0.74, 0.70), wave);
        sample.intensity = 0.22 + wave * 0.22;
        sample.range = 0.70;
        sample.size = 0.025 + wave * 0.007;
    } else {
        let local = index - 1792u;
        u = (f32(local / 2u) + 0.5) / 128.0;
        let side = select(-1.0, 1.0, (local % 2u) == 1u);
        sample.position = vec3<f32>(side * 6.3, 0.18, 10.8 - 25.6 * u);
        wave = 0.5 + 0.5 * sin(phase - u * tau * 2.0);
        sample.color = vec3<f32>(1.0, 0.40 + 0.15 * wave, 0.10);
        sample.intensity = 0.4 + wave * 0.15;
        sample.range = 0.576;
        sample.size = 0.026;
    }
    if (preset == 1u) {
        sample.color = mix(sample.color, vec3<f32>(1.0, 0.38, 0.14), 0.64);
        sample.intensity *= 0.76;
    }
    return sample;
}
