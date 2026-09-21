//! End-to-end TAA coverage regressions through the real render graph.
//!
//! Color is deliberately constant before transparency, so temporal variation
//! here measures depth/coverage mismatches rather than TAA color convergence.

use myth::prelude::*;
use myth::renderer::graph::{RdgSceneSubmissionBackend, RdgSceneSubmissionFamily};
use myth::resources::image::{ImageDimension, PixelFormat};
use myth::resources::texture::TextureSampler;
use myth::{Attribute, ToneMappingMode, VertexFormat};

const SIZE: u32 = 64;
const FRAME_COUNT: usize = 16;

fn setup(mode: GpuDrivenMode) -> Engine {
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            gpu_driven: mode,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(SIZE, SIZE, None)).expect("headless GPU required");
    engine
}

fn quad(slope: f32, intercept: f32) -> Geometry {
    let positions = [
        [-2.0, -2.0, -2.0 * slope + intercept],
        [2.0, -2.0, 2.0 * slope + intercept],
        [2.0, 2.0, 2.0 * slope + intercept],
        [-2.0, 2.0, -2.0 * slope + intercept],
    ];
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(&positions, VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "normal",
        Attribute::new_planar(&[[0.0_f32, 0.0, 1.0]; 4], VertexFormat::Float32x3),
    );
    geometry.set_indices(&[0, 1, 2, 0, 2, 3]);
    geometry.compute_bounding_volume();
    geometry
}

fn configure_scene(scene: &mut Scene, taa: bool) {
    scene.tone_mapping.set_mode(ToneMappingMode::Linear);
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    scene.ssgi.set_enabled(false);
    scene.ssr.set_enabled(false);
    let mut camera = Camera::new_orthographic(1.0, 1.0, 0.1, 20.0);
    camera.set_viewport_size(SIZE as f32, SIZE as f32);
    camera.set_aa_mode(aa_mode(taa));
    let camera = scene.add_camera(camera);
    scene
        .edit_node(camera)
        .set_position(0.0, 0.0, 5.0)
        .look_at(Vec3::ZERO);
    scene.active_camera = Some(camera);
}

fn aa_mode(taa: bool) -> AntiAliasingMode {
    if taa {
        AntiAliasingMode::TAA(TaaSettings {
            feedback_weight: 0.9,
            sharpen_intensity: 0.0,
        })
    } else {
        AntiAliasingMode::None
    }
}

fn capture(engine: &mut Engine) -> Vec<u8> {
    engine.update(1.0 / 60.0);
    assert!(engine.render_active_scene(), "scene submission failed");
    let pixels = engine.readback_pixels().expect("GPU readback failed");
    assert_eq!(pixels.len(), (SIZE * SIZE * 4) as usize);
    pixels
}

fn green_coverage(pixels: &[u8]) -> Vec<bool> {
    // Keep away from triangle/viewport boundaries. The red opaque scene has
    // exactly zero green, so this isolates the post-TAA transparent layer.
    (8..SIZE - 8)
        .flat_map(|y| (8..SIZE - 8).map(move |x| pixels[((y * SIZE + x) * 4 + 1) as usize] > 32))
        .collect()
}

fn assert_backend(engine: &Engine, mode: GpuDrivenMode) {
    let diagnostics = engine
        .renderer
        .latest_rdg_diagnostics()
        .expect("RDG diagnostics");
    let family = diagnostics.scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
    let supported = engine
        .renderer
        .gpu_driven_capabilities()
        .is_some_and(|capabilities| capabilities.supports_indirect_primitives());
    if mode == GpuDrivenMode::Auto && supported {
        assert_eq!(
            family.live_backend(),
            RdgSceneSubmissionBackend::GpuDriven,
            "dense Auto fixture must exercise GPU submission: {:?}",
            family.selection_reason()
        );
    } else {
        assert_eq!(family.live_backend(), RdgSceneSubmissionBackend::CpuDirect);
        if mode == GpuDrivenMode::Auto {
            eprintln!("TAA coverage: GPU indirect primitives unavailable; Auto used CPU fallback");
        }
    }
}

#[test]
fn taa_transparent_intersection_coverage_is_stable_across_jitter_and_submission_backends() {
    let mut cpu_reference = None;
    for mode in [GpuDrivenMode::Off, GpuDrivenMode::Auto] {
        let mut engine = setup(mode);
        // The intersection lies at the center of pixel SIZE/2. With the old
        // jittered depth attachment, Halton X offsets move its green coverage
        // back and forth even though neither camera nor geometry moves.
        let intersection_x = 1.0 / SIZE as f32;
        let opaque_geometry = engine
            .assets
            .geometries
            .add(quad(0.5, -0.5 * intersection_x));
        let transparent_geometry = engine.assets.geometries.add(quad(0.0, 0.0));
        let red = engine
            .assets
            .materials
            .add(UnlitMaterial::new(Vec4::new(0.5, 0.0, 0.0, 1.0)));
        let green = engine.assets.materials.add(
            UnlitMaterial::new(Vec4::new(0.0, 1.0, 0.0, 0.5))
                .with_alpha_mode(AlphaMode::Blend)
                .with_depth_write(false),
        );
        let scene = engine.scene_manager.create_active();
        // Retain one geometry/material cohort large enough to select Auto's
        // GPU path. Identical opaque copies preserve the analytic depth plane.
        for _ in 0..256 {
            scene.add_mesh(Mesh::new(opaque_geometry, red));
        }
        scene.add_mesh(Mesh::new(transparent_geometry, green));
        configure_scene(scene, false);
        for _ in 0..8 {
            capture(&mut engine);
        }
        let reference = green_coverage(&capture(&mut engine));
        let visible = reference.iter().filter(|&&covered| covered).count();
        assert!(
            visible > reference.len() / 3 && visible < reference.len() * 2 / 3,
            "fixture must contain both occluded and visible transparent pixels"
        );
        if let Some(cpu) = &cpu_reference {
            assert_eq!(&reference, cpu, "CPU/Auto baseline coverage differs");
        } else {
            cpu_reference = Some(reference.clone());
        }
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .edit_main_camera_bundle(|_, camera| camera.set_aa_mode(aa_mode(true)))
            .expect("active camera");
        for frame in 0..FRAME_COUNT {
            let coverage = green_coverage(&capture(&mut engine));
            let mismatches = coverage
                .iter()
                .zip(&reference)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                mismatches, 0,
                "{mode:?}, TAA frame {frame}: transparent depth coverage moved with jitter"
            );
        }
        assert_backend(&engine, mode);
    }
}

#[test]
fn taa_alpha_mask_depth_matches_material_vertex_alpha_and_transformed_uv1() {
    let mut engine = setup(GpuDrivenMode::Off);
    for textured in [false, true] {
        if let Some(scene) = engine.scene_manager.active_handle() {
            engine.scene_manager.remove_scene(scene);
        }
        let background_geometry = engine.assets.geometries.add(quad(0.0, -1.0));
        let green = engine
            .assets
            .materials
            .add(UnlitMaterial::new(Vec4::new(0.0, 0.5, 0.0, 1.0)));
        let mut foreground = quad(0.0, 0.0);
        let alpha = if textured { 1.0 } else { 0.7 };
        foreground.set_attribute(
            "color",
            Attribute::new_planar(&[[1.0_f32, 1.0, 1.0, alpha]; 4], VertexFormat::Float32x4),
        );
        let material = UnlitMaterial::new(Vec4::new(1.0, 0.0, 0.0, alpha))
            .with_opacity(alpha)
            .with_alpha_test(0.4)
            .with_alpha_mode(AlphaMode::Mask);
        if textured {
            // Only transformed UV1 reaches the transparent texel. Sampling
            // raw UV0, transformed UV0, or raw UV1 all reaches opaque texels.
            foreground.set_attribute(
                "uv",
                Attribute::new_planar(&[[0.875_f32, 0.5]; 4], VertexFormat::Float32x2),
            );
            foreground.set_attribute(
                "uv1",
                Attribute::new_planar(&[[0.375_f32, 0.5]; 4], VertexFormat::Float32x2),
            );
            let image = engine.assets.images.add(Image::new(
                4,
                1,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(vec![
                    255, 255, 255, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                ]),
            ));
            let mut texture = Texture::new_2d(Some("TAA alpha coverage"), image);
            texture.sampler = TextureSampler::NEAREST_CLAMP;
            let texture = engine.assets.textures.add(texture);
            material.configure_map(|slot| {
                slot.texture = Some(texture);
                slot.channel = 1;
                slot.transform.offset = Vec2::new(-0.25, 0.0);
            });
            // Manual materials default to explicit transform synchronization,
            // matching the flush performed by the glTF loader after setup.
            assert!(material.flush_texture_transforms());
            assert_eq!(material.uniforms().map_transform.col2.x, -0.25);
        }
        let foreground = engine.assets.geometries.add(foreground);
        let red = engine.assets.materials.add(material);
        let scene = engine.scene_manager.create_active();
        scene.add_mesh(Mesh::new(background_geometry, green));
        scene.add_mesh(Mesh::new(foreground, red));
        configure_scene(scene, true);
        // Material, vertex and opacity product is 0.343 < cutoff 0.4.
        // A single missing factor raises it above cutoff; a depth-only mismatch
        // hides the green background without drawing red, also failing below.
        for frame in 0..4 {
            let pixels = capture(&mut engine);
            for y in 8..SIZE - 8 {
                for x in 8..SIZE - 8 {
                    let pixel = &pixels[((y * SIZE + x) * 4) as usize..][..4];
                    assert!(
                        pixel[0] <= 1 && pixel[1] >= 100 && pixel[2] <= 1,
                        "textured={textured}, frame={frame}, ({x},{y}): masked foreground leaked color or depth: {pixel:?}"
                    );
                }
            }
        }
    }
}
