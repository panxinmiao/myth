//! Exercise the five-target opaque material layout through CPU and GPU submission.
//! Screen-space traces may miss; this tests their real graph/bindings and temporal
//! inputs independently of stochastic hit coverage.

use myth::prelude::*;
use myth::renderer::graph::{
    RdgAttemptOutcome, RdgSceneSubmissionBackend, RdgSceneSubmissionFamily,
};
use myth::{Attribute, ToneMappingMode, VertexFormat};

const WIDTH: u32 = 65;
const HEIGHT: u32 = 63;

fn setup(mode: GpuDrivenMode) -> Engine {
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            gpu_driven: mode,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None)).expect("headless GPU required");
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(
            &[
                [-2.0_f32, -2.0, -0.6],
                [2.0, -2.0, 0.6],
                [2.0, 2.0, 0.6],
                [-2.0, 2.0, -0.6],
            ],
            VertexFormat::Float32x3,
        ),
    );
    let normal = Vec3::new(-0.3, 0.0, 1.0).normalize().to_array();
    geometry.set_attribute(
        "normal",
        Attribute::new_planar(&[normal; 4], VertexFormat::Float32x3),
    );
    geometry.set_indices(&[0, 1, 2, 0, 2, 3]);
    geometry.compute_bounding_volume();
    let geometry = engine.assets.geometries.add(geometry);
    let sss_id = engine
        .assets
        .sss_registry
        .write()
        .add(&myth::resources::SssProfile::new(Vec3::ONE, 0.05))
        .unwrap();
    let material = engine.assets.materials.add(
        PhysicalMaterial::new(Vec4::new(0.8, 0.25, 0.1, 1.0))
            .with_metalness(1.0)
            .with_roughness(0.45)
            .with_clearcoat(0.4, 0.25)
            .with_sheen(Vec3::new(0.15, 0.05, 0.02), 0.5)
            .with_sss_id(sss_id),
    );
    let scene = engine.scene_manager.create_active();
    // One shared geometry/material cohort reaches Auto's GPU threshold without
    // changing the visible analytic surface or its depth ordering.
    for _ in 0..256 {
        scene.add_mesh(Mesh::new(geometry, material));
    }
    scene.tone_mapping.set_mode(ToneMappingMode::Linear);
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    scene.ssgi.set_enabled(true);
    scene.ssgi.set_quality(SsgiQuality::Low);
    scene.ssr.set_enabled(true);
    scene.ssr.set_max_steps(8);
    scene.ssr.set_spatial_radius(1);
    let light = scene.add_light(Light::new_directional(Vec3::ONE, 0.35));
    scene
        .edit_node(light)
        .set_position(0.0, 0.0, 5.0)
        .look_at(Vec3::ZERO);
    let mut camera = Camera::new_orthographic(1.5, 1.3, 0.1, 20.0);
    camera.set_viewport_size(WIDTH as f32, HEIGHT as f32);
    camera.set_aa_mode(AntiAliasingMode::TAA(TaaSettings {
        feedback_weight: 0.9,
        sharpen_intensity: 0.0,
    }));
    let camera = scene.add_camera(camera);
    scene
        .edit_node(camera)
        .set_position(0.0, 0.0, 5.0)
        .look_at(Vec3::ZERO);
    scene.active_camera = Some(camera);
    engine
}

fn render(engine: &mut Engine) -> Vec<u8> {
    engine.update(1.0 / 60.0);
    assert!(
        engine.render_active_scene(),
        "screen-space graph submission failed"
    );
    let diagnostics = engine
        .renderer
        .latest_rdg_diagnostics()
        .expect("RDG diagnostics");
    assert_eq!(diagnostics.outcome(), RdgAttemptOutcome::Submitted);
    assert!(diagnostics.queue_submitted());
    let pixels = engine.readback_pixels().expect("GPU readback");
    assert_eq!(pixels.len(), (WIDTH * HEIGHT * 4) as usize);
    let colored = pixels.chunks_exact(4).filter(|pixel| pixel[0] > 8).count();
    assert!(
        colored > (WIDTH * HEIGHT / 2) as usize,
        "directly lit pure metal must remain visible"
    );
    pixels
}

fn assert_backend(engine: &Engine, mode: GpuDrivenMode) {
    let supported = engine
        .renderer
        .gpu_driven_capabilities()
        .is_some_and(|capabilities| capabilities.supports_indirect_primitives());
    let expected = if mode == GpuDrivenMode::Auto && supported {
        RdgSceneSubmissionBackend::GpuDriven
    } else {
        RdgSceneSubmissionBackend::CpuDirect
    };
    let diagnostics = engine
        .renderer
        .latest_rdg_diagnostics()
        .expect("RDG diagnostics");
    // This diagnostic family jointly owns the opaque and prepass submissions.
    let summary = diagnostics.scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
    eprintln!("{mode:?} opaque/prepass submission: {summary:?}");
    assert_eq!(
        summary.live_backend(),
        expected,
        "{mode:?} main/opaque family: {:?}",
        summary.selection_reason()
    );
    if expected == RdgSceneSubmissionBackend::GpuDriven {
        assert!(
            summary.live_gpu_submissions() >= 2,
            "both opaque and prepass must reach the GPU backend"
        );
        assert_eq!(summary.live_cpu_submissions(), 0);
    }
    if mode == GpuDrivenMode::Auto && !supported {
        eprintln!("GPU indirect primitives unavailable: checked Auto's CPU fallback");
    }
}

#[test]
fn dense_gpu_opaque_ssr_ssgi_taa_matches_cpu_readback() {
    // After the original temporal sequence, exercise actual prepass attachment
    // transitions. For this pure metal, SSSS must consume the nonzero feature ID
    // and restore sharp specular; skipping that path makes the readback black.
    let transitions = [
        (true, false, false),
        (true, false, true),
        (false, true, false),
        (false, true, true),
        (true, true, true),
        (false, false, true),
    ];
    let mut reference = Vec::new();
    for mode in [GpuDrivenMode::Off, GpuDrivenMode::Auto] {
        let mut engine = setup(mode);
        for frame in 0..12 + transitions.len() * 3 {
            if frame >= 12 && (frame - 12) % 3 == 0 {
                let (ssr, ssss, taa) = transitions[(frame - 12) / 3];
                let scene = engine.scene_manager.active_scene_mut().unwrap();
                scene.ssgi.set_enabled(false);
                scene.ssr.set_enabled(ssr);
                scene.ssss.set_enabled(ssss);
                let camera = scene.active_camera.unwrap();
                scene.camera_mut(camera).unwrap().set_aa_mode(if taa {
                    AntiAliasingMode::TAA(TaaSettings {
                        feedback_weight: 0.9,
                        sharpen_intensity: 0.0,
                    })
                } else {
                    AntiAliasingMode::None
                });
            }
            let pixels = render(&mut engine);
            #[cfg(feature = "rdg_bench_support")]
            if frame >= 12 {
                let resources = engine.renderer.latest_rdg_resource_names().unwrap();
                let (_, ssss, _) = transitions[(frame - 12) / 3];
                assert_eq!(
                    resources.contains(&"Feature_ID"),
                    ssss,
                    "frame {frame}: only SSSS consumes the feature-ID attachment"
                );
            }
            if mode == GpuDrivenMode::Off {
                reference.push(pixels);
            } else {
                let deltas: Vec<_> = pixels
                    .chunks_exact(4)
                    .zip(reference[frame].chunks_exact(4))
                    .flat_map(|(actual, expected)| {
                        (0..3).map(move |c| actual[c].abs_diff(expected[c]))
                    })
                    .collect();
                let mean =
                    deltas.iter().map(|&delta| f32::from(delta)).sum::<f32>() / deltas.len() as f32;
                let large = deltas.iter().filter(|&&delta| delta > 8).count();
                assert!(
                    mean <= 1.0 && large <= deltas.len() / 100,
                    "frame {frame}: CPU/GPU screen-space output differs (mean={mean}, large={large})"
                );
            }
        }
        assert_backend(&engine, mode);
    }
}
