//! Reflection direction through the real PBR material and SSR pipeline.

use myth::prelude::*;
use myth::resources::image::{ImageDimension, PixelFormat};
use myth::resources::texture::TextureSampler;
use myth::{Attribute, ToneMappingMode, VertexFormat};

const SIZE: u32 = 192;

fn mapped_reflection(
    normal_x: f32,
    aa: AntiAliasingMode,
    resume_after_msaa: bool,
) -> (Vec2, Vec<u8>) {
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(SIZE, SIZE, None)).unwrap();
    let encode = |v: f32| ((v * 0.5 + 0.5) * 255.0).round() as u8;
    let normal = engine.assets.images.add(Image::new(
        1,
        1,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(vec![
            encode(normal_x),
            128,
            encode((1.0 - normal_x * normal_x).sqrt()),
            255,
        ]),
    ));
    let mut texture = Texture::new_2d(Some("SSR constant tangent normal"), normal);
    texture.color_space = ColorSpace::Linear;
    texture.sampler = TextureSampler::NEAREST_CLAMP;
    let normal = engine.assets.textures.add(texture);
    let floor = PhysicalMaterial::new(Vec4::ONE)
        .with_metalness(1.0)
        .with_roughness(0.025)
        .with_normal_map(normal);
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(
            &[
                [-6.0_f32, 0.0, 6.0],
                [6.0, 0.0, 6.0],
                [6.0, 0.0, -6.0],
                [-6.0, 0.0, -6.0],
            ],
            VertexFormat::Float32x3,
        ),
    );
    geometry.set_attribute(
        "normal",
        Attribute::new_planar(&[[0.0_f32, 1.0, 0.0]; 4], VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "tangent",
        Attribute::new_planar(&[[1.0_f32, 0.0, 0.0, 1.0]; 4], VertexFormat::Float32x4),
    );
    geometry.set_attribute(
        "uv",
        Attribute::new_planar(
            &[[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            VertexFormat::Float32x2,
        ),
    );
    geometry.set_indices(&[0, 1, 2, 0, 2, 3]);
    geometry.compute_bounding_volume();
    let geometry = engine.assets.geometries.add(geometry);
    let floor = engine.assets.materials.add(floor);
    let scene = engine.scene_manager.create_active();
    scene.tone_mapping.set_mode(ToneMappingMode::Linear);
    scene.environment.set_intensity(0.0);
    scene.environment.set_ambient_light(Vec3::ZERO);
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    scene.ssgi.set_enabled(false);
    scene.ssr.set_enabled(true);
    scene.ssr.set_quality(SsrQuality::Ultra);
    scene.ssr.set_thickness(0.015);
    scene.ssr.set_trace_start_bias(0.001);
    scene.ssr.uniforms_mut().frame_params.z = 0;
    scene.add_mesh(Mesh::new(geometry, floor));
    let emitter = PhysicalMaterial::new(Vec4::new(0.0, 0.0, 0.0, 1.0))
        .with_emissive(Vec3::X, 0.75)
        .with_roughness(1.0);
    let bar = scene.spawn_box(0.45, 0.7, 0.3, emitter, &engine.assets);
    scene.edit_node(bar).set_position(0.0, 1.0, 0.0);
    let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
    camera.set_aa_mode(if resume_after_msaa {
        AntiAliasingMode::MSAA(4)
    } else {
        aa
    });
    let camera = scene.add_camera(camera);
    scene
        .edit_node(camera)
        .set_position(0.0, 2.8, 7.0)
        .look_at(Vec3::new(0.0, 0.3, 0.0));
    scene.active_camera = Some(camera);
    if resume_after_msaa {
        // SSR/SSGI are intentionally disabled while MSAA is active. Switching
        // back must recreate the material's normal carrier and temporal state.
        for _ in 0..8 {
            engine.update(1.0 / 60.0);
            assert!(engine.render_active_scene());
        }
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .edit_main_camera_bundle(|_, camera| camera.set_aa_mode(aa));
    }
    for _ in 0..24 {
        engine.update(1.0 / 60.0);
        assert!(engine.render_active_scene());
    }
    let pixels = engine.readback_pixels().unwrap();
    let mut center = Vec2::ZERO;
    let mut weight = 0.0;
    // The real emitter is in the upper half. Measure only its floor reflection.
    for y in SIZE / 2 + 8..SIZE - 8 {
        for x in 8..SIZE - 8 {
            let index = ((y * SIZE + x) * 4) as usize;
            let red = (f32::from(pixels[index])
                - f32::from(pixels[index + 1].max(pixels[index + 2]))
                - 4.0)
                .max(0.0);
            center += Vec2::new(x as f32 + 0.5, y as f32 + 0.5) * red;
            weight += red;
        }
    }
    assert!(
        weight > 100.0,
        "fixture requires a visible floor reflection"
    );
    (center / weight, pixels)
}

#[test]
fn normal_map_changes_reflection_direction_and_recovers_after_msaa() {
    std::fs::create_dir_all("target/ssr-normal").unwrap();
    for (mode, aa) in [
        ("none", AntiAliasingMode::None),
        ("taa", AntiAliasingMode::TAA(Default::default())),
    ] {
        let mut centers = Vec::new();
        for (label, slope) in [("negative", -0.12), ("flat", 0.0), ("positive", 0.12)] {
            let (center, pixels) = mapped_reflection(slope, aa, false);
            eprintln!("SSR {mode} shading normal {label}: reflection centroid {center:?}");
            centers.push(center);
            image::save_buffer(
                format!("target/ssr-normal/{mode}-{label}.png"),
                &pixels,
                SIZE,
                SIZE,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
        // A centered source reflects around the image center for a flat floor.
        // Opposite normal slopes must move it to opposite sides. The previous
        // geometry-only trace returned the exact same centroid for all maps.
        assert!(
            (centers[1].x - SIZE as f32 * 0.5).abs() < 2.0,
            "{mode}: flat reflection unexpectedly displaced: {centers:?}"
        );
        assert!(
            centers[0].x - centers[1].x > 4.0 && centers[1].x - centers[2].x > 4.0,
            "{mode}: reflection must follow both signs of the material normal: {centers:?}"
        );
        assert!(
            (centers[0].y - centers[2].y).abs() < 2.0,
            "{mode}: symmetric horizontal tilts must preserve reflection height: {centers:?}"
        );
        let (resumed, _) = mapped_reflection(0.12, aa, true);
        assert!(
            resumed.distance(centers[2]) < 1.5,
            "{mode}: returning from MSAA must recover the material's reflection: {resumed:?}, expected {:?}",
            centers[2]
        );
    }
}
