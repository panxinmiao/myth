//! End-to-end AreaLight regressions. Run serially on a real WebGPU adapter:
//! cargo test --test area_lights_gpu -- --test-threads=1

use myth::prelude::*;
use myth::renderer::graph::composer::GpuLightBuffers;
use myth::renderer::graph::core::{BufferDesc, ExecuteContext, PassNode, PrepareContext};
use myth::resources::uniforms::{GpuLightStorage, LightBufferMetadata};

const SIZE: u32 = 128;

fn engine() -> Engine {
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::BasicForward,
            clustered_shading: ClusteredShadingMode::ForceOff,
            ..Default::default()
        },
    );
    pollster::block_on(engine.init_headless(SIZE, SIZE, None)).expect("headless GPU required");
    let scene = engine.scene_manager.create_active();
    scene.set_background_color(0.0, 0.0, 0.0);
    scene.environment.set_ambient_light(Vec3::ZERO);
    let material = PhysicalMaterial::new(Vec4::ONE).with_roughness(0.3);
    scene.spawn_sphere(0.8, material, &engine.assets);
    let camera = scene.add_camera(Camera::new_perspective(45.0, 1.0, 0.1));
    scene
        .edit_node(camera)
        .set_position(0.0, 0.0, 5.0)
        .look_at(Vec3::ZERO);
    scene
        .camera_mut(camera)
        .unwrap()
        .set_aa_mode(AntiAliasingMode::None);
    scene.active_camera = Some(camera);
    engine
}

struct InjectLight {
    buffers: GpuLightBuffers,
    light: GpuLightStorage,
}

impl PassNode<'_> for InjectLight {
    fn prepare(&mut self, ctx: &mut PrepareContext<'_>) {
        let metadata = LightBufferMetadata {
            total_light_count: 1,
            active_local_light_count: 1,
            ..Default::default()
        };
        ctx.write_buffer(
            self.buffers.light_metadata,
            0,
            bytemuck::bytes_of(&metadata),
        );
        ctx.write_buffer(
            self.buffers.light_storage,
            0,
            bytemuck::bytes_of(&self.light),
        );
    }

    fn execute(&self, _: &ExecuteContext, _: &mut wgpu::CommandEncoder) {}
}

#[allow(clippy::large_types_passed_by_value)] // The RDG callback owns its one-record fixture.
fn capture(engine: &mut Engine, injected: Option<GpuLightStorage>) -> Vec<u8> {
    engine.update(1.0 / 60.0);
    let composer = engine.compose_frame().expect("frame composer");
    composer
        .inject_gpu_local_lights(move |ctx| {
            let light = injected?;
            Some(ctx.graph.add_pass("AreaLightTestInjection", |builder| {
                let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                let buffers = GpuLightBuffers {
                    light_metadata: builder.create_buffer(
                        "AreaMetadata",
                        BufferDesc::new(
                            std::mem::size_of::<LightBufferMetadata>() as u64,
                            usage | wgpu::BufferUsages::UNIFORM,
                        ),
                    ),
                    light_storage: builder.create_buffer(
                        "AreaStorage",
                        BufferDesc::new(std::mem::size_of::<GpuLightStorage>() as u64, usage),
                    ),
                    indirect_count_buffer: None,
                };
                (InjectLight { buffers, light }, buffers)
            }))
        })
        .render();
    engine.readback_pixels().expect("area-light readback")
}

fn brightness(pixels: &[u8]) -> u64 {
    pixels
        .chunks_exact(4)
        .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
        .sum()
}

fn assert_same(a: &[u8], b: &[u8], label: &str) {
    let maximum = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y)).max().unwrap();
    assert!(maximum <= 1, "{label}: maximum byte difference {maximum}");
}

fn set_clustered(engine: &mut Engine, mode: ClusteredShadingMode) {
    engine.renderer.update_settings(RendererSettings {
        path: RenderPath::BasicForward,
        clustered_shading: mode,
        ..Default::default()
    });
}

#[test]
fn area_size_sidedness_and_runtime_edits_change_actual_lighting() {
    let mut engine = engine();
    let dark = capture(&mut engine, None);
    assert_eq!(brightness(&dark), 0);
    let light = engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .add_light(Light::new_rect_area(Vec3::ONE, 2.0, 0.6, 0.3, 12.0));
    engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(light)
        .set_position(0.0, 0.8, 2.5);
    let small = capture(&mut engine, None);
    assert!(
        brightness(&small) > 1000,
        "front face must illuminate receiver"
    );
    {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        if let LightKind::RectArea(area) = &mut scene.light_mut(light).unwrap().kind {
            area.width = 2.4;
            area.height = 1.2;
        }
    }
    let large = capture(&mut engine, None);
    assert!(
        brightness(&large) > brightness(&small) * 2,
        "fixed radiance and larger area must increase energy"
    );
    engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(light)
        .set_rotation(Quat::from_rotation_y(std::f32::consts::PI));
    let back = capture(&mut engine, None);
    assert_same(&back, &dark, "single-sided back face");
    engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(light)
        .set_rotation(Quat::IDENTITY);
    assert_same(&capture(&mut engine, None), &large, "restored orientation");
}

#[test]
fn gpu_only_area_and_mixed_lights_match_cpu_in_both_cluster_modes() {
    let mut engine = engine();
    let panel = GpuLightStorage {
        light_type: 3,
        color: Vec3::new(0.3, 0.6, 1.0),
        intensity: 2.0,
        position: Vec3::new(0.0, 0.8, 2.5),
        range: 12.0,
        direction: Vec3::NEG_Z,
        area_half_width: Vec4::new(1.2, 0.0, 0.0, 0.0),
        area_half_height: Vec4::new(0.0, 0.6, 0.0, 0.0),
        ..Default::default()
    };
    let gpu_classic = capture(&mut engine, Some(panel));
    assert!(brightness(&gpu_classic) > 1000);
    set_clustered(&mut engine, ClusteredShadingMode::ForceOn);
    let gpu_clustered = capture(&mut engine, Some(panel));
    assert_same(&gpu_classic, &gpu_clustered, "GPU-only clustered path");

    let cpu = engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .add_light(Light::new_rect_area(
            panel.color,
            panel.intensity,
            2.4,
            1.2,
            panel.range,
        ));
    engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .edit_node(cpu)
        .set_position(0.0, 0.8, 2.5);
    assert_same(
        &capture(&mut engine, None),
        &gpu_classic,
        "CPU and GPU record parity",
    );
    set_clustered(&mut engine, ClusteredShadingMode::ForceOff);
    assert_same(
        &capture(&mut engine, None),
        &gpu_classic,
        "CPU classic path",
    );

    // CPU punctual lights + injected area must merge without reordering or
    // dropping any light type. Compare against a pure-CPU reference.
    {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene.add_light(Light::new_directional(Vec3::splat(0.1), 0.5));
        let point = scene.add_light(Light::new_point(Vec3::new(1.0, 0.2, 0.1), 1.5, 8.0));
        scene.edit_node(point).set_position(-1.0, 1.0, 2.0);
        let spot = scene.add_light(Light::new_spot(
            Vec3::new(0.1, 1.0, 0.2),
            1.0,
            8.0,
            0.2,
            0.7,
        ));
        scene
            .edit_node(spot)
            .set_position(1.0, 1.0, 2.0)
            .look_at(Vec3::ZERO);
    }
    let mixed_cpu = capture(&mut engine, None);
    engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .light_mut(cpu)
        .unwrap()
        .intensity = 0.0;
    assert_same(
        &capture(&mut engine, Some(panel)),
        &mixed_cpu,
        "mixed classic merge",
    );
    set_clustered(&mut engine, ClusteredShadingMode::ForceOn);
    assert_same(
        &capture(&mut engine, Some(panel)),
        &mixed_cpu,
        "mixed clustered merge",
    );
    let empty_injection = capture(&mut engine, None);
    assert!(
        brightness(&mixed_cpu) > brightness(&empty_injection),
        "removing injection must remove area contribution"
    );
}

#[test]
fn receiver_near_large_offscreen_panel_edge_survives_cluster_culling() {
    let mut engine = engine();
    let scene = engine.scene_manager.active_scene_mut().unwrap();
    let area = scene.add_light(Light::new_rect_area(Vec3::ONE, 1.0, 40.0, 4.0, 1.8));
    // The emitter's center is far outside the visible frustum and point range,
    // while the left edge reaches the sphere. A center-only sphere fails here.
    scene.edit_node(area).set_position(19.0, 0.0, 1.6);
    let classic = capture(&mut engine, None);
    assert!(
        brightness(&classic) > 1000,
        "distance must be measured from the panel"
    );
    set_clustered(&mut engine, ClusteredShadingMode::ForceOn);
    assert_same(
        &capture(&mut engine, None),
        &classic,
        "large panel cluster bound",
    );
    // Range edits retain the same panel but eliminate its receiver support.
    let scene = engine.scene_manager.active_scene_mut().unwrap();
    if let LightKind::RectArea(panel) = &mut scene.light_mut(area).unwrap().kind {
        panel.range = 0.2;
    }
    assert_eq!(brightness(&capture(&mut engine, None)), 0);
}

#[test]
fn invalid_gpu_area_records_are_dark_in_classic_and_clustered_paths() {
    let mut engine = engine();
    let valid = GpuLightStorage {
        light_type: 3,
        color: Vec3::ONE,
        intensity: 2.0,
        position: Vec3::new(0.0, 0.8, 2.5),
        range: 12.0,
        area_half_width: Vec4::new(1.2, 0.0, 0.0, 0.0),
        area_half_height: Vec4::new(0.0, 0.6, 0.0, 0.0),
        ..Default::default()
    };
    let records = [
        GpuLightStorage {
            range: f32::INFINITY,
            ..valid
        },
        GpuLightStorage {
            range: f32::NAN,
            ..valid
        },
        GpuLightStorage {
            range: 1e30,
            ..valid
        },
        GpuLightStorage {
            intensity: f32::INFINITY,
            ..valid
        },
        GpuLightStorage {
            color: Vec3::splat(f32::NAN),
            ..valid
        },
        GpuLightStorage {
            position: Vec3::splat(f32::INFINITY),
            ..valid
        },
        GpuLightStorage {
            area_half_width: Vec4::ZERO,
            ..valid
        },
        GpuLightStorage {
            area_half_height: Vec4::new(1.2, 1e-7, 0.0, 0.0),
            ..valid
        },
    ];
    for mode in [
        ClusteredShadingMode::ForceOff,
        ClusteredShadingMode::ForceOn,
    ] {
        set_clustered(&mut engine, mode);
        for (index, record) in records.into_iter().enumerate() {
            assert_eq!(
                brightness(&capture(&mut engine, Some(record))),
                0,
                "invalid record {index} in {mode:?}"
            );
        }
    }
}
