//! GPU contracts for the production hierarchy shaders and ray traversal.

use super::hiz_extent;
use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use wgpu::util::DeviceExt;

fn module(device: &wgpu::Device, name: &str, source: &str) -> wgpu::ShaderModule {
    let source =
        ShaderGenerator::generate_custom_shader(name, source, &ShaderCompilationOptions::default());
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn compute(device: &wgpu::Device, module: &wgpu::ShaderModule) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Hi-Z regression compute"),
        layout: None,
        module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn readback(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<[f32; 4]> {
    let (sender, receiver) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    receiver.recv().unwrap().unwrap();
    bytemuck::cast_slice(&buffer.slice(..).get_mapped_range()).to_vec()
}

#[test]
fn hiz_gpu_preserves_odd_viewport_edges_and_traces_last_row() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        1,
        1,
        None,
    ))
    .unwrap();
    let device = &gpu.device;
    let init = compute(
        device,
        &module(
            device,
            "hiz_init_contract",
            "{$ include 'entry/utility/hiz/init' $}",
        ),
    );
    let downsample = compute(
        device,
        &module(
            device,
            "hiz_downsample_contract",
            "{$ include 'entry/utility/hiz/downsample' $}",
        ),
    );

    for (width, height) in [(17, 13), (1919, 1079), (1920, 1080), (1, 129), (129, 1)] {
        let (padded_width, padded_height, levels) = hiz_extent(width, height);
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Hi-Z edge-only viewport"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let hierarchy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Hi-Z padded mip hierarchy"),
            size: wgpu::Extent3d {
                width: padded_width,
                height: padded_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let mip_views: Vec<_> = (0..levels)
            .map(|level| {
                hierarchy.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let source = format!(
            "{{$ include 'core/full_screen_vertex' $}}
@fragment fn fs_main(in: VertexOutput) -> @builtin(frag_depth) f32 {{
    let coord = vec2<u32>(in.position.xy);
    let bottom = coord.y == {}u;
    let right = coord.x == {}u;
    return select(select(0.0, 0.5, right), select(0.75, 1.0, right), bottom);
}}",
            height - 1,
            width - 1
        );
        let depth_module = module(device, "hiz_edge_depth_contract", &source);
        let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Hi-Z edge fixture"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &depth_module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &depth_module,
                entry_point: Some("fs_main"),
                targets: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Hi-Z populate viewport edges"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&depth_pipeline);
            pass.draw(0..3, 0..1);
        }
        for level in 0..levels {
            let pipeline = if level == 0 { &init } else { &downsample };
            let source_view = if level == 0 {
                &depth_view
            } else {
                &mip_views[level as usize - 1]
            };
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Hi-Z regression mip bindings"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&mip_views[level as usize]),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                (padded_width >> level).max(1).div_ceil(8),
                (padded_height >> level).max(1).div_ceil(8),
                1,
            );
        }
        let source = format!(
            "{{$ include 'modules/raymarch/hiz_traversal' $}}
@group(0) @binding(0) var t_hiz: texture_2d<f32>;
@group(0) @binding(1) var t_depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> result: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> inverse_projection: mat4x4<f32>;
@compute @workgroup_size(1) fn main() {{
    for (var level = 0u; level < {levels}u; level++) {{
        let bottom = vec2<i32>(0, i32({last_y}u >> level));
        let right = vec2<i32>(i32({last_x}u >> level), 0);
        let corner = vec2<i32>(right.x, bottom.y);
        result[level] = vec4<f32>(textureLoad(t_hiz, bottom, i32(level)).r,
            textureLoad(t_hiz, right, i32(level)).r,
            textureLoad(t_hiz, corner, i32(level)).r,
            textureLoad(t_hiz, vec2<i32>(0), i32(level)).r);
    }}
    // Test the last pixel center (not just integer y == height - 1).
    let surface = projection_depth_to_view_depth(inverse_projection, 0.75);
    let segment = HiZTraceSegment(vec2<f32>(0.5, {height}.0 - 0.5),
        vec2<f32>({width}.0 - 1.5, {height}.0 - 0.5),
        vec3<f32>(0.0, 0.0, -surface * 0.5),
        vec3<f32>(0.0, 0.0, -surface * 1.5), 1.0, 1.0);
    let config = HiZTraceConfig(vec2<f32>({width}.0, {height}.0), 0.01,
        inverse_projection, 0.2, 0.0, {max_mip}u, 128u);
    let hit = trace_screen_space_ray_hiz(segment, config, t_hiz, t_depth);
    result[{levels}u] = vec4<f32>(select(0.0, 1.0, hit.hit), hit.uv, hit.scene_depth);
    result[{levels}u + 1u] = vec4<f32>(textureLoad(t_hiz,
        vec2<i32>({pad_x}, {pad_y}), 0).r);
    // Move a continuous hit inside one depth texel. Geometry must keep the
    // same representative, while radiance must move by the subpixel amount.
    let subpixel_a = HiZTraceSegment(vec2<f32>(1.1, {height}.0 - 0.5),
        vec2<f32>(3.1, {height}.0 - 0.5), segment.q0, segment.q1, 1.0, 1.0);
    let subpixel_b = HiZTraceSegment(vec2<f32>(1.2, {height}.0 - 0.5),
        vec2<f32>(3.2, {height}.0 - 0.5), segment.q0, segment.q1, 1.0, 1.0);
    let hit_a = hiz_refine_hit(subpixel_a, config, t_depth, 0.0, 1.0, 1u);
    let hit_b = hiz_refine_hit(subpixel_b, config, t_depth, 0.0, 1.0, 1u);
    result[{levels}u + 2u] = vec4<f32>(hit_a.uv.x, hit_b.uv.x, hit_a.ray_uv.x, hit_b.ray_uv.x);
    result[{levels}u + 3u] = vec4<f32>(hit_a.ray_uv.y, hit_b.ray_uv.y,
        select(0.0, 1.0, hit_a.hit), select(0.0, 1.0, hit_b.hit));
}}",
            last_x = width - 1,
            last_y = height - 1,
            max_mip = (levels - 1).min(4),
            pad_x = padded_width - 1,
            pad_y = padded_height - 1,
        );
        let diagnostic = compute(device, &module(device, "hiz_diagnostic_contract", &source));
        let hierarchy_view = hierarchy.create_view(&wgpu::TextureViewDescriptor::default());
        let size = u64::from(levels + 4) * 16;
        // Both camera types exercise the exact same production traversal.
        let mut outputs = Vec::new();
        for projection in [
            glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1),
            glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 100.0, 0.1),
        ] {
            let inverse = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Hi-Z camera inverse"),
                contents: bytemuck::cast_slice(&projection.inverse().to_cols_array()),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let output = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Hi-Z diagnostic result"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Hi-Z diagnostic readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &diagnostic.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&hierarchy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: inverse.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&diagnostic);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &read, 0, size);
            outputs.push(read);
        }
        gpu.queue.submit([encoder.finish()]);
        for output in outputs {
            let values = readback(device, &output);
            for level in 0..levels {
                #[expect(
                    clippy::float_cmp,
                    reason = "min/max must select the exact authored binary fractions"
                )]
                {
                    assert_eq!(
                        values[level as usize],
                        [
                            if width == 1 { 1.0 } else { 0.75 },
                            if height == 1 { 1.0 } else { 0.5 },
                            1.0,
                            if width == 1 {
                                0.5
                            } else if height == 1 {
                                0.75
                            } else {
                                0.0
                            }
                        ],
                        "{width}x{height} mip {level}"
                    );
                }
            }
            if width > 4 {
                let hit_uvs = values[levels as usize + 2];
                let ray_uvs_y = values[levels as usize + 3];
                #[expect(
                    clippy::float_cmp,
                    reason = "both rays must select the identical depth-texel representative"
                )]
                {
                    assert_eq!(hit_uvs[0], hit_uvs[1], "same geometry representative");
                }
                assert!(
                    ((hit_uvs[3] - hit_uvs[2]) * width as f32 - 0.1).abs() < 1e-4,
                    "radiance hit snapped to depth texel: {hit_uvs:?}"
                );
                assert!((ray_uvs_y[0] - (height as f32 - 0.5) / height as f32).abs() < 1e-6);
                assert_eq!(&ray_uvs_y[2..], &[1.0, 1.0]);
            }
            let hit = values[levels as usize];
            if width > 1 {
                #[expect(
                    clippy::float_cmp,
                    reason = "the GPU hit flag is an exact zero-or-one sentinel"
                )]
                {
                    assert_eq!(
                        hit[0], 1.0,
                        "edge trace missed at {width}x{height}: {hit:?}"
                    );
                }
                assert!((hit[2] - (height as f32 - 0.5) / height as f32).abs() < 1e-6);
                #[expect(
                    clippy::float_cmp,
                    reason = "traversal must return the selected exact authored depth"
                )]
                {
                    assert_eq!(hit[3], 0.75);
                }
            }
            #[expect(
                clippy::float_cmp,
                reason = "out-of-viewport padding is an exact zero sentinel"
            )]
            {
                assert_eq!(
                    values[levels as usize + 1],
                    [0.0; 4],
                    "padding must be empty"
                );
            }
        }
    }
}

#[test]
fn projection_depth_gpu_supports_orthographic_and_far_perspective() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        1,
        1,
        None,
    ))
    .unwrap();
    let device = &gpu.device;
    let source = "{$ include 'modules/depth' $}
struct Input { inverse_projection: mat4x4<f32>, depths: vec4<f32>, quantized_depths: vec4<f32> };
@group(0) @binding(0) var<uniform> input: Input;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;
@compute @workgroup_size(1) fn main() {
    for (var i = 0u; i < 4u; i++) {
        output[0][i] = projection_depth_to_view_depth(input.inverse_projection, input.depths[i]);
        output[1][i] = projection_depth_to_view_depth(input.inverse_projection, input.quantized_depths[i]);
        output[2][i] = projection_depth_quantization_tolerance(input.inverse_projection, input.quantized_depths[i]);
    }
}";
    let pipeline = compute(device, &module(device, "projection_depth_contract", source));
    for (projection, distances) in [
        (
            glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1),
            [0.1, 1.0, 10000.0, 100_000.0],
        ),
        (
            glam::Mat4::perspective_rh(1.0, 1.0, 1000.0, 0.1),
            [0.1, 1.0, 500.0, 999.0],
        ),
        (
            glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 1000.0, 0.1),
            [0.2, 1.0, 500.0, 999.0],
        ),
        (
            glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1),
            [0.1, 1.0, 100_000.0, 1_677_721.6],
        ),
    ] {
        let mut data = projection.inverse().to_cols_array().to_vec();
        let depths = distances.map(|distance| {
            let clip = projection * glam::Vec4::new(0.0, 0.0, -distance, 1.0);
            clip.z / clip.w
        });
        data.extend(depths);
        data.extend(depths.map(|depth| half::f16::from_f32(depth).to_f32()));
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 48,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 48,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &read, 0, 48);
        gpu.queue.submit([encoder.finish()]);
        let values = readback(device, &read);
        for (actual, expected) in values[0].iter().zip(distances) {
            assert!(
                (actual - expected).abs() < 0.0002 * expected.max(1.0),
                "depth {actual}, expected {expected}"
            );
        }
        for (index, expected) in distances.iter().enumerate() {
            let predicted = values[1][index];
            let tolerance = values[2][index];
            assert!(tolerance.is_finite() && tolerance < 4.0 * predicted.max(1.0));
            assert!(
                (predicted - expected).abs() <= tolerance + 0.0002,
                "half-float prediction {predicted}, expected {expected}, tolerance {tolerance}"
            );
        }
    }
}
