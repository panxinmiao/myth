//! Execute numerical contracts from the production SSR shaders on the GPU.

use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use myth_resources::ssr::SsrSettings;
use myth_resources::uniforms::{RenderStateUniforms, WgslStruct};
use wgpu::util::DeviceExt;

fn source(stage: &str, diagnostic: bool) -> String {
    let mut options = ShaderCompilationOptions::default();
    options.inject_code("ssr_max_steps", "8");
    options.inject_code("scene_lighting_structs", "");
    options.inject_code(
        "struct_definitions",
        myth_resources::ssr::SsrUniforms::wgsl_struct_def("SsrUniforms"),
    );
    options.inject_code(
        "binding_code",
        format!(
            "{}\n@group(0) @binding(0) var<uniform> u_render_state: RenderState;",
            RenderStateUniforms::wgsl_struct_def("RenderState"),
        ),
    );
    if diagnostic {
        options.add_define("SSR_TRACE_DIAGNOSTICS", "1");
    }
    ShaderGenerator::generate_shader(&format!("entry/features/ssr/{stage}"), &options)
}

#[test]
fn ssr_production_shader_variants_validate() {
    for (stage, diagnostic) in [
        ("trace", false),
        ("trace", true),
        ("temporal", false),
        ("spatial_filter", false),
        ("merge", false),
    ] {
        let source = source(stage, diagnostic);
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{stage}: {}", error.emit_to_string(&source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{stage}: {}", error.emit_to_string(&source)));
    }
}

fn execute(stage: &str, body: &str, globals: bool, local_binding: Option<u32>) -> [[f32; 4]; 4] {
    execute_with_camera(stage, body, globals, local_binding, None)
}

fn execute_with_camera(
    stage: &str,
    body: &str,
    globals: bool,
    local_binding: Option<u32>,
    camera: Option<RenderStateUniforms>,
) -> [[f32; 4]; 4] {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        1,
        1,
        None,
    ))
    .expect("SSR numerical contract GPU");
    let device = &gpu.device;
    let mut source = source(stage, false);
    source.push_str(&format!(
        r"
@group(2) @binding(0) var<storage, read_write> result: array<vec4<f32>, 4>;
@compute @workgroup_size(1) fn contract_main() {{ {body} }}
"
    ));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("SSR production numerical contract"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("SSR contract"),
        layout: None,
        module: &module,
        entry_point: Some("contract_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let projection = glam::Mat4::orthographic_rh(-4.0, 4.0, -3.0, 3.0, 100.0, 0.1);
    let state = camera.unwrap_or(RenderStateUniforms {
        jitter: glam::Vec2::new(0.16, -0.2),
        prev_jitter: glam::Vec2::new(-0.12, 0.1),
        unjittered_projection_matrix: projection,
        unjittered_projection_inverse: projection.inverse(),
        prev_unjittered_projection_inverse: glam::Mat4::perspective_infinite_reverse_rh(
            1.0, 1.0, 0.2,
        )
        .inverse(),
        view_matrix: glam::Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2),
        ..Default::default()
    });
    let mut uniforms = *SsrSettings::default().uniforms.read();
    uniforms.full_resolution = glam::Vec4::new(5.0, 3.0, 0.2, 1.0 / 3.0);
    uniforms.projection_inverse = state.unjittered_projection_inverse;
    uniforms.previous_view_projection_inverse = state.prev_unjittered_view_projection.inverse();
    if body.contains("ssr_previous_receiver_normal(") {
        uniforms.frame_params.w = 1;
    }
    let global = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("SSR contract camera"),
        contents: bytemuck::bytes_of(&state),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let local = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("SSR contract params"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("SSR contract result"),
        size: 64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("SSR contract readback"),
        size: 64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let global_entries = if globals {
        vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: global.as_entire_binding(),
        }]
    } else {
        Vec::new()
    };
    let texture = |width, height, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("SSR sampled contract data"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
    };
    let color = |width, height, pixels: Vec<[f32; 4]>| {
        let texture = texture(width, height, wgpu::TextureFormat::Rgba16Float);
        let pixels: Vec<_> = pixels
            .into_iter()
            .flatten()
            .map(|value| half::f16::from_f32(value).to_bits())
            .collect();
        gpu.queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&pixels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 8),
                rows_per_image: Some(height),
            },
            texture.size(),
        );
        texture
    };
    let sampled_history = body.contains("sample_valid_history(");
    let sampled_upsample = body.contains("sample_reflection(");
    let sampled_reactivity = body.contains("reflection_reactivity(");
    let sampled_receiver_normal = body.contains("ssr_previous_receiver_normal(");
    let mut views = Vec::new();
    let mut depth_view = None;
    if sampled_history {
        let history = color(3, 2, (1..=6).map(|i| [i as f32, 0.0, 0.0, 1.0]).collect());
        let metadata = color(3, 2, vec![[0.5, 0.5, 11.0_f32.log2(), 0.2]; 6]);
        views.push((1, history.create_view(&Default::default())));
        views.push((4, metadata.create_view(&Default::default())));
    }
    if sampled_receiver_normal {
        let normal =
            glam::Mat4::from_rotation_z(1.0_f32.to_radians()).transform_vector3(glam::Vec3::Y);
        let encoded = normal.truncate() / (normal.x.abs() + normal.y.abs() + normal.z.abs()) * 0.5
            + glam::Vec2::splat(0.5);
        let metadata = color(3, 2, vec![[encoded.x, encoded.y, 11.0_f32.log2(), 0.2]; 6]);
        views.push((
            if stage == "trace" { 12 } else { 4 },
            metadata.create_view(&Default::default()),
        ));
    }
    if sampled_upsample {
        let reflection = color(3, 2, vec![[5.0, 1.0, 0.0, 1.0]; 6]);
        views.push((1, reflection.create_view(&Default::default())));
    }
    if sampled_upsample || sampled_reactivity {
        let normals = color(5, 3, vec![[0.5, 0.5, 1.0, 1.0]; 15]);
        let depth = texture(5, 3, wgpu::TextureFormat::Depth32Float);
        depth_view = Some(depth.create_view(&Default::default()));
        views.push((4, depth.create_view(&Default::default())));
        views.push((5, normals.create_view(&Default::default())));
    }
    if sampled_reactivity {
        let mut parallax = vec![[0.0; 4]; 6];
        // The last representative has a valid static mirror hit; all other
        // texels model trace misses that temporal/spatial filtering can fill.
        parallax[5] = [0.0, 0.0, 3.0, 3.0];
        let parallax = color(3, 2, parallax);
        let motion = color(5, 3, vec![[0.0, 0.0, 0.5, 1.0]; 15]);
        views.push((9, parallax.create_view(&Default::default())));
        views.push((10, motion.create_view(&Default::default())));
    }
    let linear = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let mut local_entries: Vec<_> = local_binding
        .into_iter()
        .map(|binding| wgpu::BindGroupEntry {
            binding,
            resource: local.as_entire_binding(),
        })
        .collect();
    local_entries.extend(views.iter().map(|(binding, view)| wgpu::BindGroupEntry {
        binding: *binding,
        resource: wgpu::BindingResource::TextureView(view),
    }));
    if sampled_upsample {
        local_entries.push(wgpu::BindGroupEntry {
            binding: 6,
            resource: wgpu::BindingResource::Sampler(&linear),
        });
    }
    let bindings: Vec<_> = [
        global_entries,
        local_entries,
        vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    ]
    .iter()
    .enumerate()
    .map(|(group, entries)| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SSR contract bindings"),
            layout: &pipeline.get_bind_group_layout(group as u32),
            entries,
        })
    })
    .collect();
    let mut encoder = device.create_command_encoder(&Default::default());
    if let Some(view) = &depth_view {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSR contract depth initialization"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.5),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        for (group, bindings) in bindings.iter().enumerate() {
            pass.set_bind_group(group as u32, bindings, &[]);
        }
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 64);
    gpu.queue.submit([encoder.finish()]);
    let (sender, receiver) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap()
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    receiver.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    *bytemuck::from_bytes(&mapped)
}

fn near(actual: &[f32], expected: &[f32]) {
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 2e-4, "{actual} != {expected}");
    }
}

#[test]
fn ssr_gpu_metal_reflectance_jitter_roundtrip_and_orthographic_direction() {
    let result = execute(
        "trace",
        r"
        result[0] = vec4<f32>(fresnel_schlick(vec3<f32>(0.8, 0.2, 0.1), 1.0, 1.0), 1.0);
        let uv = vec2<f32>(0.375, 0.425);
        let position = reconstruct_view_position(uv, 0.5);
        result[1] = vec4<f32>(project_view_position(position).jittered_uv, 0.0, 1.0);
        let surface_uv = full_res_coord_to_uv(resolve_full_res_coord(vec2<i32>(1, 1)));
        result[2] = vec4<f32>(full_uv_to_reflection_uv(surface_uv, vec2<u32>(3, 2)), 0.0, 1.0);
        result[3] = vec4<f32>(surface_view_direction(vec3<f32>(4.0, 6.0, -2.0)), 1.0);
    ",
        true,
        Some(8),
    );
    near(&result[0], &[0.8, 0.2, 0.1, 1.0]);
    near(&result[1][..2], &[0.375, 0.425]);
    near(&result[2][..2], &[0.5, 0.75]);
    near(&result[3], &[0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn ssr_gpu_history_uses_world_normal_previous_depth_and_exact_half_phase() {
    let result = execute(
        "temporal",
        r"
        result[0] = vec4<f32>(world_space_normal(vec3<f32>(1.0, 0.0, 0.0)), 1.0);
        result[1] = vec4<f32>(projection_depth_to_view_depth(
            u_render_state.prev_unjittered_projection_inverse, 0.02), 0.0, 0.0, 1.0);
        let uv = full_res_coord_to_uv(resolve_full_res_coord(vec2<i32>(1, 1)));
        result[2] = vec4<f32>(full_uv_to_reflection_uv(uv, vec2<u32>(3, 2)), 0.0, 1.0);
        result[3] = vec4<f32>(jitter_history_uv(vec2<f32>(0.5)), 0.0, 1.0);
    ",
        true,
        Some(9),
    );
    near(&result[0], &[0.0, 0.0, 1.0, 1.0]);
    near(&result[1], &[10.0, 0.0, 0.0, 1.0]);
    near(&result[2][..2], &[0.5, 0.75]);
    near(&result[3][..2], &[0.36, 0.35]);
}

#[test]
fn ssr_gpu_merge_preserves_direct_and_layer_specular() {
    let result = execute(
        "merge",
        r"
        // Diffuse + direct + layer = (5, 7, 9), environment = (1, 2, 3).
        let scene = vec3<f32>(6.0, 9.0, 12.0);
        let environment = vec3<f32>(1.0, 2.0, 3.0);
        let reflection = vec3<f32>(4.0, 5.0, 6.0);
        result[0] = vec4<f32>(merge_environment_reflection(scene, environment, reflection, 1.0), 1.0);
        result[1] = vec4<f32>(merge_environment_reflection(scene, environment, reflection, 0.0), 1.0);
        result[2] = vec4<f32>(merge_environment_reflection(scene, environment, reflection, 0.5), 1.0);
    ",
        false,
        None,
    );
    near(&result[0], &[9.0, 12.0, 15.0, 1.0]);
    near(&result[1], &[6.0, 9.0, 12.0, 1.0]);
    near(&result[2], &[7.5, 10.5, 13.5, 1.0]);
}

#[test]
fn ssr_gpu_history_sampling_has_no_static_half_pixel_drift_and_rejects_other_surfaces() {
    let result = execute(
        "temporal",
        r"
        let uv = full_res_coord_to_uv(resolve_full_res_coord(vec2<i32>(1, 1)));
        let history_uv = full_uv_to_reflection_uv(uv, vec2<u32>(3, 2));
        let hit = sample_valid_history(vec3<f32>(0.0, 0.0, 1.0), 10.0, 0.0, 0.2, history_uv);
        result[0] = vec4<f32>(hit.color, select(0.0, 1.0, hit.valid));
        let different_normal = sample_valid_history(vec3<f32>(0.0, 1.0, 0.0), 10.0, 0.0, 0.2, history_uv);
        result[1] = vec4<f32>(different_normal.color, select(0.0, 1.0, different_normal.valid));
        let different_depth = sample_valid_history(vec3<f32>(0.0, 0.0, 1.0), 20.0, 0.0, 0.2, history_uv);
        result[2] = vec4<f32>(different_depth.color, select(0.0, 1.0, different_depth.valid));
    ",
        false,
        Some(9),
    );
    near(&result[0], &[5.0, 0.0, 0.0, 1.0]);
    near(&result[1], &[0.0; 4]);
    near(&result[2], &[0.0; 4]);
}

#[test]
fn ssr_gpu_bilateral_upsample_rejects_unrelated_geometry_without_fallback() {
    let result = execute(
        "merge",
        r"
        result[0] = sample_reflection(vec2<f32>(0.5), 1.0, vec3<f32>(0.0, 0.0, 1.0));
        result[1] = sample_reflection(vec2<f32>(0.5),
            projection_depth_to_view_depth(u_ssr.projection_inverse, 0.5), vec3<f32>(0.0, 0.0, 1.0));
    ",
        false,
        Some(8),
    );
    near(&result[0], &[0.0; 4]);
    near(&result[1], &[5.0, 1.0, 0.0, 1.0]);
}

#[test]
fn ssr_gpu_taa_reactivity_protects_filled_misses_and_half_resolution_edges() {
    let projection = glam::Mat4::orthographic_rh(-4.0, 4.0, -3.0, 3.0, 100.0, 0.1);
    let camera = RenderStateUniforms {
        unjittered_projection_matrix: projection,
        unjittered_projection_inverse: projection.inverse(),
        ..Default::default()
    };
    let result = execute_with_camera(
        "merge",
        r"
        let depth = linearize_depth(0.5);
        let normal = vec3<f32>(0.0, 0.0, 1.0);
        let delta = vec3<f32>(0.4);
        let merged = vec3<f32>(1.0);
        // A filled trace miss and a nearest representative from another
        // surface both retain a real reflection contribution after merge.
        result[0] = vec4<f32>(
            reflection_reactivity(vec2<f32>(0.5), depth, normal, 0.05, delta, merged),
            reflection_reactivity(vec2<f32>(0.5), depth, vec3<f32>(0.0, 1.0, 0.0), 0.05, delta, merged),
            reflection_reactivity(vec2<f32>(0.5), depth * 0.5, normal, 0.05, delta, merged),
            0.0);
        // No lighting change, a rough material, and matching static mirror /
        // surface motion must each preserve ordinary TAA accumulation.
        result[1] = vec4<f32>(
            reflection_reactivity(vec2<f32>(0.5), depth, normal, 0.05, vec3<f32>(0.0), merged),
            reflection_reactivity(vec2<f32>(0.5), depth, normal, 0.3, delta, merged),
            reflection_reactivity(vec2<f32>(0.9, 0.8), depth, normal, 0.05, delta, merged),
            0.0);
        ",
        true,
        Some(8),
        Some(camera),
    );
    near(&result[0], &[0.4, 0.4, 0.4, 0.0]);
    near(&result[1], &[0.0; 4]);
}

#[test]
fn ssr_gpu_virtual_image_tracks_camera_hit_and_receiver_motion() {
    use glam::{Mat4, Vec2, Vec3, Vec4};

    fn project(vp: Mat4, point: Vec3) -> (Vec2, f32) {
        let clip = vp * point.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        (
            ndc.truncate() * Vec2::new(0.5, -0.5) + Vec2::splat(0.5),
            ndc.z,
        )
    }
    fn v2(value: Vec2) -> String {
        format!("vec2<f32>({:.9}, {:.9})", value.x, value.y)
    }
    fn v3(value: Vec3) -> String {
        format!("vec3<f32>({:.9}, {:.9}, {:.9})", value.x, value.y, value.z)
    }
    fn v4(value: Vec4) -> String {
        format!(
            "vec4<f32>({:.9}, {:.9}, {:.9}, {:.9})",
            value.x, value.y, value.z, value.w
        )
    }

    for orthographic in [false, true] {
        for motion_case in 0..5 {
            let camera = Vec3::new(0.4, 3.0, 6.0);
            let previous_camera = if motion_case == 4 {
                camera
            } else {
                Vec3::new(-0.3, 2.7, 6.3)
            };
            let target = Vec3::new(0.0, 0.3, 0.0);
            let view = Mat4::look_at_rh(camera, target, Vec3::Y);
            let previous_view = Mat4::look_at_rh(previous_camera, target, Vec3::Y);
            let projection = if orthographic {
                Mat4::orthographic_rh(-4.0, 4.0, -3.0, 3.0, 100.0, 0.1)
            } else {
                Mat4::perspective_infinite_reverse_rh(0.85, 1.5, 0.1)
            };
            let vp = projection * view;
            let previous_vp = projection * previous_view;
            let jitter = Vec2::new(0.0007, -0.0003);
            let previous_jitter = Vec2::new(-0.0005, 0.0006);
            let jitter_uv = jitter * Vec2::new(0.5, -0.5);
            let previous_jitter_uv = previous_jitter * Vec2::new(0.5, -0.5);
            let hit = Vec3::new(0.8, 1.4, -0.2);
            let virtual_hit = Vec3::new(hit.x, 0.2 - hit.y, hit.z);
            let mut receiver = if orthographic {
                let direction = (target - camera).normalize();
                virtual_hit + direction * ((0.1 - virtual_hit.y) / direction.y)
            } else {
                camera + (virtual_hit - camera) * ((0.1 - camera.y) / (virtual_hit.y - camera.y))
            };
            if motion_case == 4 {
                // A rough GGX ray need not align its macro-plane virtual image
                // with the receiver pixel. This must not create static motion.
                receiver.x += 0.2;
            }
            let previous_receiver = receiver
                + if motion_case == 1 {
                    Vec3::new(0.08, -0.15, 0.03)
                } else {
                    Vec3::ZERO
                };
            let previous_hit = hit
                + if motion_case == 1 {
                    Vec3::new(-0.2, 0.15, 0.1)
                } else {
                    Vec3::ZERO
                };
            let previous_normal = if motion_case == 2 || motion_case == 3 {
                let degrees: f32 = if motion_case == 2 { 1.0 } else { 15.0 };
                Mat4::from_rotation_z(degrees.to_radians()).transform_vector3(Vec3::Y)
            } else {
                Vec3::Y
            };
            let previous_virtual_hit = previous_hit
                - 2.0 * (previous_hit - previous_receiver).dot(previous_normal) * previous_normal;
            let (receiver_uv, receiver_depth) = project(vp, receiver);
            let (hit_uv, hit_depth) = project(vp, hit);
            let (previous_receiver_uv, previous_receiver_depth) =
                project(previous_vp, previous_receiver);
            let (previous_hit_uv, previous_hit_depth) = project(previous_vp, previous_hit);
            let (previous_virtual_uv, _) = project(previous_vp, previous_virtual_hit);
            let receiver_motion = (receiver_uv - previous_receiver_uv)
                .extend(previous_receiver_depth)
                .extend(1.0);
            let hit_motion = (hit_uv - previous_hit_uv)
                .extend(previous_hit_depth)
                .extend(1.0);
            let raw_receiver_uv = receiver_uv + jitter_uv;
            let raw_hit_uv = hit_uv + jitter_uv;
            let previous_raw_virtual_uv = previous_virtual_uv + previous_jitter_uv;
            let expected_delta = project(vp, virtual_hit).0 + jitter_uv - previous_raw_virtual_uv;
            let virtual_depth = -(view * virtual_hit.extend(1.0)).z;
            let previous_virtual_depth = -(previous_view * previous_virtual_hit.extend(1.0)).z;
            let previous_ray_direction = if orthographic {
                (target - previous_camera).normalize()
            } else {
                previous_virtual_hit - previous_camera
            };
            let plane_intersection = previous_virtual_hit
                + previous_ray_direction
                    * ((previous_receiver - previous_virtual_hit).dot(previous_normal)
                        / previous_ray_direction.dot(previous_normal));
            let expected_plane_depth = -(previous_view * plane_intersection.extend(1.0)).z;
            let state = RenderStateUniforms {
                jitter,
                prev_jitter: previous_jitter,
                view_matrix: view,
                unjittered_projection_matrix: projection,
                unjittered_projection_inverse: projection.inverse(),
                unjittered_view_projection: vp,
                unjittered_view_projection_inverse: vp.inverse(),
                prev_unjittered_view_projection: previous_vp,
                prev_unjittered_projection_inverse: projection.inverse(),
                ..Default::default()
            };
            let call = format!(
                "ssr_virtual_motion({}, {:.9}, vec3<f32>(0.0, 1.0, 0.0), {}, {}, {:.9}, {}, {})",
                v2(raw_receiver_uv),
                receiver_depth,
                v4(previous_normal.extend(1.0)),
                v2(raw_hit_uv),
                hit_depth,
                v4(receiver_motion),
                v4(hit_motion)
            );
            let invalid_call = format!(
                "ssr_virtual_motion({}, {:.9}, vec3<f32>(0.0, 1.0, 0.0), {}, {}, {:.9}, {}, {})",
                v2(raw_receiver_uv),
                receiver_depth,
                v4(previous_normal.extend(1.0)),
                v2(raw_hit_uv),
                hit_depth,
                v4(receiver_motion),
                v4(hit_motion.with_w(0.0))
            );
            let body = format!(
                "result[0] = {call};\nresult[1] = vec4<f32>(ssr_previous_plane_depth({}, {}, {}), 0.0, 0.0, 1.0);\nresult[2] = {invalid_call};\nresult[3] = vec4<f32>(f32(ssr_invalid_glossy_history(0.05, 1.0, result[2].w)), f32(ssr_invalid_glossy_history(0.05, 0.0, 0.0)), f32(ssr_invalid_glossy_history(0.4, 1.0, 0.0)), 0.0);",
                v2(previous_raw_virtual_uv),
                v3(previous_receiver),
                v3(previous_normal)
            );
            let result = execute_with_camera("trace", &body, true, Some(8), Some(state));
            near(
                &result[0],
                &[
                    expected_delta.x,
                    expected_delta.y,
                    (1.0 + virtual_depth).log2(),
                    (1.0 + previous_virtual_depth).log2(),
                ],
            );
            near(&result[1], &[expected_plane_depth, 0.0, 0.0, 1.0]);
            near(&result[3], &[1.0, 0.0, 0.0, 0.0]);
            assert_eq!(
                result[2][3], 0.0,
                "invalid hit motion must reject reflection history"
            );
            assert!(
                result[2][2] > 0.0,
                "current virtual depth remains useful without history"
            );
        }
    }
}

#[test]
fn ssr_gpu_recovers_rotated_previous_receiver_normal_only_on_valid_geometry() {
    let body = r"
        let motion = vec4<f32>(-0.14, -0.15, 0.02, 1.0);
        result[0] = ssr_previous_receiver_normal(t_history_meta, vec2<f32>(0.5), motion, 0.2);
        result[1] = ssr_previous_receiver_normal(t_history_meta, vec2<f32>(0.5),
            vec4<f32>(motion.xy, 0.01, 1.0), 0.2);
        result[2] = ssr_previous_receiver_normal(t_history_meta, vec2<f32>(0.5), motion, 0.8);
        result[3] = ssr_previous_receiver_normal(t_history_meta, vec2<f32>(0.5),
            vec4<f32>(motion.xyz, 0.0), 0.2);
    ";
    for (stage, uniform_binding) in [("trace", 8), ("temporal", 9)] {
        let values = execute(stage, body, true, Some(uniform_binding));
        let expected =
            glam::Mat4::from_rotation_z(1.0_f32.to_radians()).transform_vector3(glam::Vec3::Y);
        let actual = glam::Vec3::from_array(values[0][..3].try_into().unwrap());
        assert!(
            actual.dot(expected) > 0.999999,
            "{stage}: {actual:?} vs {expected:?}"
        );
        assert!(
            actual.x < -0.01,
            "must recover previous orientation, not current +Y"
        );
        assert_eq!(values[0][3], 1.0);
        for rejected in &values[1..] {
            assert_eq!(
                *rejected, [0.0; 4],
                "{stage}: invalid previous receiver geometry"
            );
        }
    }
}

#[test]
fn ssr_gpu_biased_ray_stays_collinear_and_clips_continuously() {
    use glam::{Mat4, Vec2};
    for orthographic in [false, true] {
        let projection = if orthographic {
            Mat4::orthographic_rh(-2.0, 2.0, -2.0, 2.0, 10.0, 0.1)
        } else {
            Mat4::perspective_infinite_reverse_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.1)
        };
        let state = RenderStateUniforms {
            jitter: Vec2::new(0.02, -0.01),
            unjittered_projection_matrix: projection,
            unjittered_projection_inverse: projection.inverse(),
            unjittered_view_projection: projection,
            unjittered_view_projection_inverse: projection.inverse(),
            ..Default::default()
        };
        let body = r"
            let surface = vec3<f32>(0.0, 0.0, -2.0);
            let normal = vec3<f32>(0.0, 1.0, 0.0);
            let direction = vec3<f32>(1.0, 0.0, 0.0);
            let ray = ssr_biased_trace_segment(surface, normal, direction, 0.03, 24.0);
            let nearby = ssr_biased_trace_segment(surface, normal,
                normalize(vec3<f32>(1.0, 0.0, 0.00001)), 0.03, 24.0);
            let too_short = ssr_biased_trace_segment(surface, normal, direction, 0.03, 0.02);
            result[0] = vec4<f32>(ray.start, f32(ray.valid));
            result[1] = vec4<f32>(ray.end, f32(nearby.valid));
            result[2] = vec4<f32>(length(nearby.end - ray.end),
                length(cross(ray.end - ray.start, direction)), f32(too_short.valid), 0.0);
            let crossing = clip_ssr_ray_to_frustum(vec3<f32>(-3.0, 0.0, -2.0), vec3<f32>(3.0, 0.0, -2.0));
            let parallel_outside = clip_ssr_ray_to_frustum(vec3<f32>(-4.0, 0.0, -2.0), vec3<f32>(-4.0, 1.0, -2.0));
            result[3] = vec4<f32>(crossing.start.x, crossing.end.x, f32(crossing.valid), f32(parallel_outside.valid));
        ";
        let result = execute_with_camera("trace", body, true, None, Some(state));
        near(&result[0], &[0.03, 0.03, -2.0, 1.0]);
        near(&result[1], &[1.96, 0.03, -2.0, 1.0]);
        assert!(
            result[2][0] < 0.0001,
            "tiny angular change must preserve endpoint continuity"
        );
        assert!(
            result[2][1] < 1e-6,
            "biased start/end must lie on the same reflection ray"
        );
        assert_eq!(result[2][2], 0.0);
        near(&result[3], &[-2.04, 1.96, 1.0, 0.0]);
        let boundaries = r"
            let near_crossing = clip_ssr_ray_to_frustum(vec3<f32>(0.0, 0.0, -2.0), vec3<f32>(0.0, 0.0, 2.0));
            let far_crossing = clip_ssr_ray_to_frustum(vec3<f32>(0.0, 0.0, -2.0), vec3<f32>(0.0, 0.0, -20.0));
            let behind = clip_ssr_ray_to_frustum(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 2.0));
            result[0] = vec4<f32>(near_crossing.end, f32(near_crossing.valid));
            result[1] = vec4<f32>(far_crossing.end, f32(far_crossing.valid));
            let jitter_border = clip_ssr_ray_to_frustum(vec3<f32>(-2.03, 0.0, -2.0), vec3<f32>(-2.03, 0.01, -2.0));
            result[2] = vec4<f32>(f32(behind.valid), f32(jitter_border.valid), 0.0, 0.0);
        ";
        let result = execute_with_camera("trace", boundaries, true, None, Some(state));
        near(&result[0], &[0.0, 0.0, -0.1, 1.0]);
        near(
            &result[1],
            &[0.0, 0.0, if orthographic { -10.0 } else { -20.0 }, 1.0],
        );
        near(&result[2], &[0.0, 1.0, 0.0, 0.0]);
    }
}
