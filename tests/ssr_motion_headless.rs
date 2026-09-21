//! Motion regression for a planar reflector and stationary emissive geometry.
//!
//! A reflection follows the virtual image below the plane. Reprojecting it with
//! the floor's surface velocity instead creates camera-dependent history lag.

use myth::ToneMappingMode;
use myth::prelude::*;
use myth::resources::SsrQuality;

const SIZE: u32 = 160;

fn capture(engine: &mut Engine) -> Vec<u8> {
    engine.update(1.0 / 60.0);
    assert!(engine.render_active_scene(), "scene submission failed");
    engine.readback_pixels().expect("GPU readback failed")
}

fn set_camera(engine: &mut Engine, camera: NodeHandle, x: f32) {
    engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(camera)
        .set_position(x, 2.8, 7.0)
        .look_at(Vec3::new(0.0, 0.3, 0.0));
}

fn reflected_position(x: f32) -> Vec2 {
    let view = Mat4::look_at_rh(Vec3::new(x, 2.8, 7.0), Vec3::new(0.0, 0.3, 0.0), Vec3::Y);
    let projection = Mat4::perspective_infinite_reverse_rh(45.0_f32.to_radians(), 1.0, 0.1);
    let clip = projection * view * Vec3::new(0.0, -1.0, 0.0).extend(1.0);
    Vec2::new(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5) * SIZE as f32
}

fn centroid(pixels: &[u8], expected: Vec2) -> Vec2 {
    centroid_sized(pixels, expected, SIZE)
}

fn centroid_sized(pixels: &[u8], expected: Vec2, size: u32) -> Vec2 {
    let mut sum = Vec2::ZERO;
    let mut weight_sum = 0.0;
    let scale = (size / SIZE) as i32;
    for y in
        (expected.y as i32 - 15 * scale).max(0)..(expected.y as i32 + 16 * scale).min(size as i32)
    {
        for x in (expected.x as i32 - 24 * scale).max(0)
            ..(expected.x as i32 + 25 * scale).min(size as i32)
        {
            let index = ((y as u32 * size + x as u32) * 4) as usize;
            let r = pixels[index] as f32;
            let g = pixels[index + 1] as f32;
            let b = pixels[index + 2] as f32;
            let weight = (r - g.max(b) - 4.0).max(0.0);
            sum += Vec2::new(x as f32 + 0.5, y as f32 + 0.5) * weight;
            weight_sum += weight;
        }
    }
    assert!(
        weight_sum > 100.0,
        "fixture must contain a visible red reflection"
    );
    sum / weight_sum
}

fn measure_camera_motion(taa: bool) -> (f32, f32) {
    let mut engine = Engine::default();
    pollster::block_on(engine.init_headless(SIZE, SIZE, None)).expect("headless GPU required");
    let scene = engine.scene_manager.create_active();
    scene.tone_mapping.set_mode(ToneMappingMode::Linear);
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    scene.ssgi.set_enabled(false);
    scene.environment.set_ambient_light(Vec3::ZERO);
    scene.environment.set_intensity(0.0);
    scene.ssr.set_enabled(true);
    scene.ssr.set_quality(SsrQuality::Ultra);
    scene.ssr.set_thickness(0.015);
    scene.ssr.set_trace_start_bias(0.001);
    scene.ssr.uniforms_mut().frame_params.z = 0;
    let floor = PhysicalMaterial::new(Vec4::ONE)
        .with_roughness(0.025)
        .with_metalness(1.0);
    let floor_node = scene.spawn_box(12.0, 0.2, 12.0, floor, &engine.assets);
    scene.edit_node(floor_node).set_position(0.0, -0.1, 0.0);
    let red = PhysicalMaterial::new(Vec4::new(0.0, 0.0, 0.0, 1.0))
        .with_emissive(Vec3::X, 0.75)
        .with_roughness(1.0);
    let bar = scene.spawn_box(0.5, 0.7, 0.3, red, &engine.assets);
    scene.edit_node(bar).set_position(0.0, 1.0, 0.0);
    let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
    camera.set_aa_mode(if taa {
        AntiAliasingMode::TAA(TaaSettings {
            feedback_weight: 0.9,
            sharpen_intensity: 0.0,
        })
    } else {
        AntiAliasingMode::None
    });
    let camera = scene.add_camera(camera);
    scene.active_camera = Some(camera);
    set_camera(&mut engine, camera, -0.75);
    for _ in 0..12 {
        capture(&mut engine);
    }

    let mut passes = Vec::new();
    for direction in [1.0, -1.0] {
        let mut errors = Vec::new();
        for frame in 0..48 {
            let x = direction * (-0.75 + frame as f32 * (1.5 / 47.0));
            set_camera(&mut engine, camera, x);
            let expected = reflected_position(x);
            let actual = centroid(&capture(&mut engine), expected);
            // Discard the direction change while old history decays.
            if frame >= 8 {
                errors.push(actual.x - expected.x);
            }
        }
        passes.push(errors);
    }
    let means: Vec<_> = passes
        .iter()
        .map(|errors| errors.iter().sum::<f32>() / errors.len() as f32)
        .collect();
    let errors: Vec<_> = passes.into_iter().flatten().collect();
    let rms = (errors.iter().map(|error| error * error).sum::<f32>() / errors.len() as f32).sqrt();
    let directional_lag = ((means[0] - means[1]) * 0.5).abs();
    eprintln!(
        "SSR moving-camera centroid (TAA {taa}): directional lag={directional_lag:.4}px, forward/back={means:?}, RMS={rms:.4}px"
    );
    (directional_lag, rms)
}

#[test]
fn planar_reflection_tracks_the_virtual_image_during_camera_motion() {
    // Surface-only SSR reprojection measured 0.65 px directional lag without
    // TAA and 1.50 px with TAA in this fixture. The latter also catches a
    // downstream TAA pass that reintroduces floor velocity after SSR is fixed.
    // Keep margin for backend differences and the single-sample SSR estimator.
    for (taa, max_lag, max_rms) in [(false, 0.5, 0.7), (true, 0.6, 0.8)] {
        let (lag, rms) = measure_camera_motion(taa);
        assert!(
            lag < max_lag,
            "TAA {taa}: mirror image follows floor history, directional lag {lag:.4} px exceeds {max_lag} px"
        );
        assert!(
            rms < max_rms,
            "TAA {taa}: reflection centroid drift {rms:.4} px exceeds {max_rms} px"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum MotionPath {
    Yaw,
    Orbit,
}

fn jitter_camera_pose(path: MotionPath, phase: f32) -> (Vec3, Vec3) {
    let target = Vec3::new(0.0, 0.3, 0.0);
    match path {
        MotionPath::Yaw => {
            let eye = Vec3::new(0.0, 2.8, 7.0);
            (
                eye,
                eye + Mat4::from_rotation_y(phase * 0.08).transform_vector3(target - eye),
            )
        }
        MotionPath::Orbit => (Vec3::new(phase * 0.75, 2.8, 7.0), target),
    }
}

fn project_virtual_center(eye: Vec3, target: Vec3, size: u32) -> Vec2 {
    let view = Mat4::look_at_rh(eye, target, Vec3::Y);
    let projection = Mat4::perspective_infinite_reverse_rh(45.0_f32.to_radians(), 1.0, 0.1);
    let clip = projection * view * Vec3::new(0.0, -1.0, 0.0).extend(1.0);
    Vec2::new(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5) * size as f32
}

fn red_signal(pixels: &[u8], x: i32, y: i32, size: u32) -> f32 {
    let x = x.clamp(0, size as i32 - 1) as u32;
    let y = y.clamp(0, size as i32 - 1) as u32;
    let offset = ((y * size + x) * 4) as usize;
    (pixels[offset] as f32 - pixels[offset + 1].max(pixels[offset + 2]) as f32).max(0.0) / 255.0
}

fn aligned_reflection_patch(pixels: &[u8], center: Vec2, size: u32) -> Vec<f32> {
    let scale = (size / SIZE) as i32;
    (-22 * scale..22 * scale)
        .flat_map(|y| {
            (-20 * scale..20 * scale).map(move |x| {
                let source = center + Vec2::new(x as f32, y as f32);
                let base = source.floor().as_ivec2();
                let t = source.fract();
                let a = red_signal(pixels, base.x, base.y, size);
                let b = red_signal(pixels, base.x + 1, base.y, size);
                let c = red_signal(pixels, base.x, base.y + 1, size);
                let d = red_signal(pixels, base.x + 1, base.y + 1, size);
                (a * (1.0 - t.x) + b * t.x) * (1.0 - t.y) + (c * (1.0 - t.x) + d * t.x) * t.y
            })
        })
        .collect()
}

struct JitterFrame {
    pixels: Vec<u8>,
    patch: Vec<f32>,
    error: Vec2,
    energy: f32,
    area: f32,
}

fn rms(values: &[f32]) -> f32 {
    (values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32).sqrt()
}

fn measure_showroom_jitter(
    path: MotionPath,
    quality: SsrQuality,
    taa: bool,
    size: u32,
) -> (f32, f32, Vec2) {
    let mut engine = Engine::default();
    pollster::block_on(engine.init_headless(size, size, None)).expect("headless GPU required");
    let scene = engine.scene_manager.create_active();
    scene.tone_mapping.set_mode(ToneMappingMode::Linear);
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    scene.ssgi.set_enabled(false);
    scene.environment.set_ambient_light(Vec3::ZERO);
    scene.environment.set_intensity(0.0);
    scene.ssr.set_enabled(true);
    scene.ssr.set_quality(quality);
    scene.ssr.set_thickness(0.01);
    // Preserve each preset's spatial filtering and full/half resolution.
    let floor = PhysicalMaterial::new(Vec4::new(0.03, 0.035, 0.045, 1.0))
        .with_roughness(0.045)
        .with_metalness(0.04);
    let floor_node = scene.spawn_box(12.0, 0.2, 12.0, floor, &engine.assets);
    scene.edit_node(floor_node).set_position(0.0, -0.1, 0.0);
    let red = PhysicalMaterial::new(Vec4::new(0.0, 0.0, 0.0, 1.0))
        .with_emissive(Vec3::X, 5.5)
        .with_roughness(1.0);
    let bar = scene.spawn_box(0.35, 1.2, 0.3, red, &engine.assets);
    scene.edit_node(bar).set_position(0.0, 1.0, 0.0);
    let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
    camera.set_aa_mode(if taa {
        AntiAliasingMode::TAA(TaaSettings {
            feedback_weight: 0.9,
            sharpen_intensity: 0.2,
        })
    } else {
        AntiAliasingMode::None
    });
    let camera = scene.add_camera(camera);
    scene.active_camera = Some(camera);
    let set_pose = |engine: &mut Engine, phase| {
        let (eye, target) = jitter_camera_pose(path, phase);
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .edit_node(camera)
            .set_position(eye.x, eye.y, eye.z)
            .look_at(target);
        project_virtual_center(eye, target, size)
    };
    set_pose(&mut engine, -1.0);
    for _ in 0..16 {
        capture(&mut engine);
    }
    let mut frames = Vec::new();
    for frame in 0..96 {
        let phase = if frame < 48 {
            -1.0 + 2.0 * frame as f32 / 47.0
        } else {
            1.0 - 2.0 * (frame - 48) as f32 / 47.0
        };
        let center = set_pose(&mut engine, phase);
        let pixels = capture(&mut engine);
        let error = centroid_sized(&pixels, center, size) - center;
        let patch = aligned_reflection_patch(&pixels, center, size);
        let energy = patch.iter().sum();
        let area = patch.iter().filter(|value| **value > 0.08).count() as f32;
        frames.push(JitterFrame {
            pixels,
            patch,
            error,
            energy,
            area,
        });
    }
    let valid: Vec<_> = (10..46).chain(58..94).collect();
    let mean_energy = valid.iter().map(|&i| frames[i].energy).sum::<f32>() / valid.len() as f32;
    let mean_area = valid.iter().map(|&i| frames[i].area).sum::<f32>() / valid.len() as f32;
    assert!(
        mean_energy > 1.0 && mean_area > 1.0,
        "fixture has no measurable reflection"
    );
    let first_difference: Vec<_> = valid
        .iter()
        .map(|&i| (frames[i].error - frames[i - 1].error).length())
        .collect();
    let acceleration: Vec<_> = valid
        .iter()
        .map(|&i| (frames[i].error - 2.0 * frames[i - 1].error + frames[i - 2].error).length())
        .collect();
    let energy_difference: Vec<_> = valid
        .iter()
        .map(|&i| (frames[i].energy - frames[i - 1].energy) / mean_energy)
        .collect();
    let area_difference: Vec<_> = valid
        .iter()
        .map(|&i| (frames[i].area - frames[i - 1].area) / mean_area)
        .collect();
    let patch_difference: Vec<_> = valid
        .iter()
        .map(|&i| {
            frames[i]
                .patch
                .iter()
                .zip(&frames[i - 1].patch)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / mean_energy
        })
        .collect();
    let (worst_index, worst_difference) = patch_difference
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    let worst_frame = valid[worst_index];
    let label = format!("{path:?}-{quality:?}-taa{taa}-{size}px");
    eprintln!(
        "SSR JITTER {label}: residual_step={:.4}px residual_accel={:.4}px energy_step={:.3}% area_step={:.3}% patch_step={:.3}% worst_patch={:.3}% frame={worst_frame}",
        rms(&first_difference),
        rms(&acceleration),
        100.0 * rms(&energy_difference),
        100.0 * rms(&area_difference),
        100.0 * rms(&patch_difference),
        100.0 * worst_difference
    );
    let mut jitter_gain = Vec2::ZERO;
    if taa {
        let mut correlations = Vec2::ZERO;
        // ViewState cycles 16 samples and the 16 warmup frames return it to
        // the initial phase: captured frame 0 therefore uses Halton index 2.
        for (axis, base, sign) in [(0, 2, 1.0), (1, 3, -1.0)] {
            let signal: Vec<_> = valid
                .iter()
                .map(|&i| frames[i].error[axis] - frames[i - 1].error[axis])
                .collect();
            let jitter: Vec<_> = valid
                .iter()
                .map(|&i| {
                    sign * (myth::scene::camera::halton(((i + 1) % 16 + 1) as u32, base)
                        - myth::scene::camera::halton((i % 16 + 1) as u32, base))
                })
                .collect();
            let mean_signal = signal.iter().sum::<f32>() / signal.len() as f32;
            let mean_jitter = jitter.iter().sum::<f32>() / jitter.len() as f32;
            let covariance = signal
                .iter()
                .zip(&jitter)
                .map(|(s, j)| (s - mean_signal) * (j - mean_jitter))
                .sum::<f32>();
            let signal_variance = signal
                .iter()
                .map(|s| (s - mean_signal).powi(2))
                .sum::<f32>();
            let jitter_variance = jitter
                .iter()
                .map(|j| (j - mean_jitter).powi(2))
                .sum::<f32>();
            jitter_gain[axis] = covariance / jitter_variance;
            correlations[axis] = covariance / (signal_variance * jitter_variance).sqrt();
        }
        eprintln!(
            "SSR HALTON {label}: gain=({:.4},{:.4}) delta_correlation=({:.4},{:.4})",
            jitter_gain.x, jitter_gain.y, correlations.x, correlations.y
        );
    }
    let run = std::env::var("MYTH_SSR_JITTER_RUN").unwrap_or_else(|_| "current".to_string());
    let directory = std::path::Path::new("target/ssr-jitter").join(run);
    std::fs::create_dir_all(&directory).unwrap();
    for index in [worst_frame - 1, worst_frame] {
        image::save_buffer(
            directory.join(format!("{label}-{index}.png")),
            &frames[index].pixels,
            size,
            size,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    let mut csv = String::from("frame,error_x,error_y,energy,area\n");
    for (i, frame) in frames.iter().enumerate() {
        csv.push_str(&format!(
            "{i},{},{},{},{}\n",
            frame.error.x, frame.error.y, frame.energy, frame.area
        ));
    }
    std::fs::write(directory.join(format!("{label}.csv")), csv).unwrap();
    (rms(&first_difference), rms(&acceleration), jitter_gain)
}

#[test]
#[ignore = "diagnostic comparison; writes motion metrics and worst-frame PNGs to target/ssr-jitter"]
fn showroom_reflection_jitter_during_yaw_and_orbit() {
    for path in [MotionPath::Yaw, MotionPath::Orbit] {
        for quality in [SsrQuality::Ultra, SsrQuality::High] {
            for taa in [false, true] {
                measure_showroom_jitter(path, quality, taa, SIZE);
            }
        }
    }
    measure_showroom_jitter(MotionPath::Yaw, SsrQuality::Ultra, true, 640);
}

#[test]
fn reflective_contours_do_not_follow_taa_jitter_during_yaw_or_orbit() {
    // A small mean lag can hide visible frame-to-frame jumps. With receiver
    // reactivity but no reconstruction of current raster color, this fixture
    // followed 86-89% of Halton X and moved 0.56-0.69 pixels per frame after
    // subtracting the analytic virtual-image motion. Exercise the showroom's
    // low roughness, thickness, spatial filter, and TAA sharpening together.
    for (path, quality, size) in [
        (MotionPath::Yaw, SsrQuality::Ultra, 160),
        (MotionPath::Orbit, SsrQuality::Ultra, 160),
        (MotionPath::Yaw, SsrQuality::High, 160),
        (MotionPath::Yaw, SsrQuality::Ultra, 640),
    ] {
        let (step, acceleration, jitter_gain) = measure_showroom_jitter(path, quality, true, size);
        assert!(
            step < 0.42,
            "{path:?}/{quality:?}/{size}: reflected contour has {step:.4}px RMS unintended motion per frame"
        );
        assert!(
            acceleration < 0.75,
            "{path:?}/{quality:?}/{size}: reflected contour has {acceleration:.4}px RMS second-order jumps"
        );
        assert!(
            jitter_gain.abs().max_element() < 0.45,
            "{path:?}/{quality:?}/{size}: output reflection follows raster jitter, gain={jitter_gain:?}"
        );
    }
}
