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
    let state = RenderStateUniforms {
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
    };
    let mut uniforms = *SsrSettings::default().uniforms.read();
    uniforms.full_resolution = glam::Vec4::new(5.0, 3.0, 0.2, 1.0 / 3.0);
    uniforms.projection_inverse = projection.inverse();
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
    let mut views = Vec::new();
    let mut depth_view = None;
    if sampled_history {
        let history = color(3, 2, (1..=6).map(|i| [i as f32, 0.0, 0.0, 1.0]).collect());
        let metadata = color(3, 2, vec![[0.5, 0.5, 11.0_f32.log2(), 0.2]; 6]);
        views.push((1, history.create_view(&Default::default())));
        views.push((4, metadata.create_view(&Default::default())));
    }
    if sampled_upsample {
        let reflection = color(3, 2, vec![[5.0, 1.0, 0.0, 1.0]; 6]);
        let normals = color(5, 3, vec![[0.5, 0.5, 1.0, 1.0]; 15]);
        let depth = texture(5, 3, wgpu::TextureFormat::Depth32Float);
        depth_view = Some(depth.create_view(&Default::default()));
        views.push((1, reflection.create_view(&Default::default())));
        views.push((4, depth.create_view(&Default::default())));
        views.push((5, normals.create_view(&Default::default())));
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
