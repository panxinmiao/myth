//! GPU contracts using the production temporal shader helpers.

use super::*;
use crate::pipeline::shader_gen::ShaderGenerator;
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use myth_resources::ssgi::SsgiSettings;
use myth_resources::uniforms::RenderStateUniforms;
use wgpu::util::DeviceExt;

#[path = "ssgi_raw_shader_tests.rs"]
mod raw;

#[path = "ssgi_denoise_shader_tests.rs"]
mod denoise;

#[test]
fn ssgi_reprojection_validates_previous_depth_world_normal_and_sampling_phase() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        4,
        4,
        None,
    ))
    .expect("headless SSGI GPU contract");
    let device = &gpu.device;
    let binding_code = format!(
        "{}\n@group(0) @binding(0) var<uniform> u_render_state: RenderStateUniforms;",
        RenderStateUniforms::wgsl_struct_def("RenderStateUniforms"),
    );
    let mut source = ShaderGenerator::generate_shader(
        "entry/features/ssgi/temporal",
        &global_shader_options(&binding_code),
    );
    source.push_str(
        r"
@group(2) @binding(0) var<storage, read_write> test_output: array<vec4<f32>>;
@compute @workgroup_size(1)
fn cs_contract() {
    // Rotating the camera 90 degrees must not rotate a static surface's history normal.
    let world_normal = ssgi_view_to_world_normal(vec3<f32>(1.0, 0.0, 0.0));
    let expected_depth = projection_depth_to_view_depth(
        u_render_state.prev_unjittered_projection_inverse, 0.02);
    let accepted = sample_valid_history(world_normal, expected_depth, 0.0, vec2<f32>(1.0));
    let wrong_depth = sample_valid_history(world_normal, 4.0, 0.0, vec2<f32>(1.0));
    let wrong_normal = sample_valid_history(-world_normal, expected_depth, 0.0, vec2<f32>(1.0));
    test_output[0] = vec4<f32>(f32(accepted.valid), f32(wrong_depth.valid),
        f32(wrong_normal.valid), expected_depth);
    let uv = resolve_full_uv(vec2<u32>(1u, 1u));
    let current_pixel = ssgi_full_uv_to_half_pixel(uv, u_ssgi.frame_params.x);
    let previous_pixel = ssgi_full_uv_to_half_pixel(uv, u_ssgi.frame_params.x - 1u);
    test_output[1] = vec4<f32>(current_pixel, previous_pixel);
    var max_roundtrip_error = 0.0;
    for (var serial = 0u; serial < 4u; serial++) {
        for (var y = 0u; y < u32(u_ssgi.half_resolution.y); y++) {
            for (var x = 0u; x < u32(u_ssgi.half_resolution.x); x++) {
                let coord = vec2<u32>(x, y);
                let full_uv = ssgi_sample_full_uv(coord, serial);
                let error = abs(ssgi_full_uv_to_half_pixel(full_uv, serial) - vec2<f32>(coord));
                max_roundtrip_error = max(max_roundtrip_error, max(error.x, error.y));
            }
        }
    }
    let far_history = sample_valid_history(world_normal, 100000.0, 0.0, vec2<f32>(2.0, 0.0));
    test_output[2] = vec4<f32>(max_roundtrip_error, f32(far_history.valid), 0.0, 0.0);
    let resolved = ssgi_resolve_temporal(VertexOutput(vec4<f32>(1.5, 1.5, 0.0, 1.0), vec2<f32>(0.375)));
    test_output[3] = resolved.indirect;

}

",
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("SSGI temporal helper contracts"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("SSGI temporal helper contracts"),
        layout: None,
        module: &module,
        entry_point: Some("cs_contract"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let camera = RenderStateUniforms {
        view_matrix: glam::Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2),
        unjittered_projection_inverse: glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1)
            .inverse(),
        prev_unjittered_projection_inverse: glam::Mat4::perspective_infinite_reverse_rh(
            1.0, 1.0, 0.1,
        )
        .inverse(),
        ..Default::default()
    };
    let mut settings = SsgiSettings::default();
    settings.update_resolution(17, 9);
    settings.set_checkerboard_enabled(true);
    settings.set_frame_index(2);
    settings.set_history_flags(1);
    let uniform = |label, contents| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let camera_buffer = uniform("SSGI test camera", bytemuck::bytes_of(&camera));
    let ssgi_buffer = uniform(
        "SSGI test settings",
        bytemuck::bytes_of(&*settings.uniforms.read()),
    );
    let history_texture = |label, pixel: [f32; 4], far_metadata: bool| {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mut data = pixel.map(|v| half::f16::from_f32(v).to_bits()).repeat(16);
        if far_metadata {
            data[2 * 4 + 2] = half::f16::from_f32(100_001.0_f32.log2()).to_bits();
        }
        gpu.queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(32),
                rows_per_image: Some(4),
            },
            texture.size(),
        );
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    };
    let history = history_texture("SSGI test indirect", [2.0, 1.0, 0.5, 8.0], false);
    let metadata = history_texture(
        "SSGI test world normal and depth",
        [0.5, 0.5, 6.0_f32.log2(), 0.1],
        true,
    );
    let raw = history_texture("SSGI test raw", [2.0, 1.0, 0.5, 1.0], false);
    let normals = history_texture("SSGI test view normal", [1.0, 0.5, 0.5, 1.0], false);
    let motion = history_texture("SSGI test motion", [0.0, 0.0, 0.02, 1.0], false);
    let depth = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("SSGI test depth"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default());
    let point = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("SSGI test results"),
        size: 64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("SSGI test readback"),
        size: 64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = |index, entries| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SSGI test bindings"),
            layout: &pipeline.get_bind_group_layout(index),
            entries,
        })
    };
    let global_entries = [wgpu::BindGroupEntry {
        binding: 0,
        resource: camera_buffer.as_entire_binding(),
    }];
    let local_entries = [
        wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&raw),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::TextureView(&history),
        },
        wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::TextureView(&metadata),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: wgpu::BindingResource::TextureView(&depth),
        },
        wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::TextureView(&normals),
        },
        wgpu::BindGroupEntry {
            binding: 5,
            resource: wgpu::BindingResource::TextureView(&motion),
        },
        wgpu::BindGroupEntry {
            binding: 7,
            resource: wgpu::BindingResource::Sampler(&point),
        },
        wgpu::BindGroupEntry {
            binding: 8,
            resource: ssgi_buffer.as_entire_binding(),
        },
    ];
    let result_entries = [wgpu::BindGroupEntry {
        binding: 0,
        resource: output.as_entire_binding(),
    }];
    let globals = group(0, &global_entries);
    let local = group(1, &local_entries);
    let results = group(2, &result_entries);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSGI fixture depth clear"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.025),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &globals, &[]);
        pass.set_bind_group(1, &local, &[]);
        pass.set_bind_group(2, &results, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 64);
    gpu.queue.submit([encoder.finish()]);
    let (sender, receiver) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    receiver.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    let values = bytemuck::cast_slice::<u8, f32>(&mapped);
    assert_eq!(&values[..3], &[1.0, 0.0, 0.0]);
    assert!((values[3] - 5.0).abs() < 1e-4);
    for (value, expected) in values[4..8].iter().zip([1.0, 1.0, 1.0, 1.5]) {
        assert!((value - expected).abs() < 1e-5);
    }
    assert!(
        values[8] < 1e-5,
        "all four phases must round-trip at odd edges"
    );
    #[expect(
        clippy::float_cmp,
        reason = "history acceptance is an exact zero-or-one shader flag"
    )]
    {
        assert_eq!(
            values[9], 1.0,
            "far history must survive half-float metadata"
        );
    }
    assert_eq!(&values[12..15], &[2.0, 1.0, 0.5]);
    #[expect(
        clippy::float_cmp,
        reason = "history length is an exactly representable integer count"
    )]
    {
        assert_eq!(
            values[15], 9.0,
            "history grows across camera rotation, forward motion and phase change"
        );
    }
}
