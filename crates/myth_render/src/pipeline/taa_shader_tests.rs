//! Numerical GPU contracts against the actual templated TAA resolve shader.
//!
//! Inputs use the production half-float format. Both full-float diagnostic and
//! production half-float attachments are read back to catch HDR regressions.

use crate::core::gpu::binding_layout::{depth_texture_2d, sampler, texture_2d, uniform_buffer};
use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use wgpu::util::DeviceExt;

const HELPER_ENTRY_POINTS: &str = r"
@fragment
fn fs_history_test(in: VertexOutput) -> @location(0) vec4<f32> {
    // The middle pair of [0, 100, 100, 100] has a negative outer Catmull tap.
    let size = vec2<f32>(textureDimensions(t_history_color));
    let color = sample_catmull_rom_5tap(t_history_color, s_linear, vec2<f32>(0.5), size);
    return vec4<f32>(inverse_tonemap_per_channel(color), 1.0);
}

@fragment
fn fs_inverse_domain_test(in: VertexOutput) -> @location(0) vec4<f32> {
    // Variance clipping in YCoCg may leave the RGB compression domain.
    return vec4<f32>(inverse_tonemap_per_channel(vec3<f32>(-0.01, 1.01, 1.0)), 1.0);
}

@fragment
fn fs_roundtrip_test(in: VertexOutput) -> @location(0) vec4<f32> {
    let current = textureLoad(t_current_color, vec2<i32>(in.position.xy), 0).rgb;
    return vec4<f32>(inverse_tonemap_per_channel(tonemap_per_channel(current)), 1.0);
}
";

fn shader_source() -> String {
    let mut source = ShaderGenerator::generate_shader(
        "entry/post_process/taa_resolve",
        &ShaderCompilationOptions::default(),
    );
    source.push_str(HELPER_ENTRY_POINTS);
    source
}

#[test]
fn taa_resolve_shader_validates_without_a_gpu() {
    let source = shader_source();
    let module = wgpu::naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
}

struct Fixture {
    width: u32,
    height: u32,
    current: Vec<[f32; 4]>,
    history: Vec<[f32; 4]>,
    motion: [f32; 4],
    current_depth: f32,
    history_depth: f32,
    history_depth_pixels: Option<Vec<[f32; 4]>>,
    output_format: wgpu::TextureFormat,
    params: Vec<f32>,
}

impl Fixture {
    fn uniform(width: u32, height: u32, rgb: [f32; 3]) -> Self {
        let color = [rgb[0], rgb[1], rgb[2], 1.0];
        let count = (width * height) as usize;
        let mut params = vec![0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // Controls, current/previous NDC jitter, previous inverse VP, sky VP.
        params.extend(glam::Mat4::IDENTITY.to_cols_array());
        params.extend(glam::Mat4::IDENTITY.to_cols_array());
        Self {
            width,
            height,
            current: vec![color; count],
            history: vec![color; count],
            motion: [0.0, 0.0, 0.5, 1.0],
            current_depth: 0.5,
            history_depth: 0.5,
            history_depth_pixels: None,
            output_format: wgpu::TextureFormat::Rgba32Float,
            params,
        }
    }

    fn resolve(&self, entry_point: &str) -> Vec<[f32; 4]> {
        let gpu = pollster::block_on(SharedTestContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            self.width,
            self.height,
            None,
        ))
        .expect("headless GPU context for TAA numerical contracts");
        let device = &gpu.device;
        let extent = wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: 1,
        };
        let texture = |label, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let color_texture = |label, pixels: &[[f32; 4]]| {
            let texture = texture(
                label,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            );
            let data: Vec<u16> = pixels
                .iter()
                .flatten()
                .map(|value| half::f16::from_f32(*value).to_bits())
                .collect();
            gpu.queue.write_texture(
                texture.as_image_copy(),
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.width * 8),
                    rows_per_image: Some(self.height),
                },
                extent,
            );
            texture
        };
        let current = color_texture("TAA test current", &self.current);
        let history = color_texture("TAA test history", &self.history);
        let depth_pixels = self
            .history_depth_pixels
            .as_ref()
            .map(|pixels| color_texture("TAA test history depth upload", pixels));
        let velocity = color_texture(
            "TAA test motion",
            &vec![self.motion; (self.width * self.height) as usize],
        );
        let depth_usage =
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT;
        let depth = texture(
            "TAA test depth",
            wgpu::TextureFormat::Depth32Float,
            depth_usage,
        );
        let history_depth = texture(
            "TAA test history depth",
            wgpu::TextureFormat::Depth32Float,
            depth_usage,
        );
        let output = texture(
            "TAA test output",
            self.output_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let views: Vec<_> = [&current, &history, &velocity, &depth, &history_depth]
            .into_iter()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()))
            .collect();
        let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("TAA test bilinear clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest = device.create_sampler(&wgpu::SamplerDescriptor::default());
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("TAA test parameters"),
            contents: bytemuck::cast_slice(&self.params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let float_texture = wgpu::TextureSampleType::Float { filterable: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("TAA test layout"),
            entries: &[
                texture_2d(0, fragment, float_texture),
                texture_2d(1, fragment, float_texture),
                texture_2d(2, fragment, float_texture),
                depth_texture_2d(3, fragment),
                depth_texture_2d(4, fragment),
                sampler(5, fragment, wgpu::SamplerBindingType::Filtering),
                sampler(6, fragment, wgpu::SamplerBindingType::NonFiltering),
                uniform_buffer(7, fragment),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("TAA test pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Production TAA resolve"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("TAA numerical test pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry_point),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.output_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let mut entries: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(binding, view)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        entries.extend([
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&linear),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(&nearest),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: uniform.as_entire_binding(),
            },
        ]);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TAA test inputs"),
            layout: &layout,
            entries: &entries,
        });
        let pixel_bytes = if self.output_format == wgpu::TextureFormat::Rgba16Float {
            8
        } else {
            16
        };
        let row_bytes = (self.width * pixel_bytes).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TAA test readback"),
            size: u64::from(row_bytes * self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("TAA numerical test"),
        });
        for (view, value) in [(3, self.current_depth), (4, self.history_depth)] {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TAA test initialize depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &views[view],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(value),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        if let Some(depth_pixels) = depth_pixels {
            let source = ShaderGenerator::generate_custom_shader(
                "taa_test_initialize_depth",
                r"
{$ include 'core/full_screen_vertex' $}
@group(0) @binding(0) var t_depth: texture_2d<f32>;
@fragment fn fs_main(in: VertexOutput) -> @builtin(frag_depth) f32 {
    return textureLoad(t_depth, vec2<i32>(in.position.xy), 0).r;
}
",
                &ShaderCompilationOptions::default(),
            );
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("TAA depth fixture shader"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("TAA depth fixture pipeline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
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
            let view = depth_pixels.create_view(&wgpu::TextureViewDescriptor::default());
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("TAA depth fixture input"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TAA test populate history depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &views[4],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TAA test resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(self.height),
                },
            },
            extent,
        );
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
        let mut pixels = Vec::new();
        for row in mapped.chunks_exact(row_bytes as usize) {
            let row = &row[..(self.width * pixel_bytes) as usize];
            if pixel_bytes == 8 {
                pixels.extend(
                    bytemuck::cast_slice::<u8, [u16; 4]>(row)
                        .iter()
                        .map(|pixel| pixel.map(|bits| half::f16::from_bits(bits).to_f32())),
                );
            } else {
                pixels.extend_from_slice(bytemuck::cast_slice::<u8, [f32; 4]>(row));
            }
        }
        pixels
    }
}

fn assert_rgb_close(actual: [f32; 4], expected: [f32; 4], tolerance: f32) {
    assert!(
        actual.iter().all(|value| value.is_finite()),
        "nonfinite TAA output: {actual:?}"
    );
    for channel in 0..3 {
        assert!(
            (actual[channel] - expected[channel]).abs() <= tolerance,
            "channel {channel}: {actual:?}, expected {expected:?} within {tolerance}",
        );
    }
    assert_eq!(actual[3], 1.0);
}

#[test]
fn taa_gpu_catmull_rom_hdr_red_edge_does_not_explode() {
    let mut fixture = Fixture::uniform(4, 4, [100.0, 0.0, 0.0]);
    for row in fixture.history.chunks_exact_mut(4) {
        row[0] = [0.0, 0.0, 0.0, 1.0];
    }
    for pixel in fixture.resolve("fs_history_test") {
        assert_rgb_close(pixel, [100.0, 0.0, 0.0, 1.0], 0.05);
    }
}

#[test]
fn taa_gpu_hdr_roundtrip_preserves_highlights_and_grayscale() {
    for brightness in [0.0, 0.18, 1.0, 10.0, 65_000.0] {
        let mut fixture = Fixture::uniform(4, 4, [brightness; 3]);
        let expected = half::f16::from_f32(brightness).to_f32();
        for format in [
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureFormat::Rgba16Float,
        ] {
            fixture.output_format = format;
            let resolved = fixture.resolve("fs_main");
            if brightness == 65_000.0 {
                let direct = fixture.resolve("fs_roundtrip_test")[0];
                eprintln!(
                    "TAA HDR {format:?}: input={expected}, direct={direct:?}, resolved={:?}",
                    resolved[0]
                );
            }
            for pixel in resolved {
                assert_rgb_close(
                    pixel,
                    [expected, expected, expected, 1.0],
                    (expected * 0.005).max(1e-5),
                );
            }
        }
    }
    for pixel in Fixture::uniform(1, 1, [0.0; 3]).resolve("fs_inverse_domain_test") {
        assert_rgb_close(pixel, [0.0, 65_504.0, 65_504.0, 1.0], 1.0);
    }
}

#[test]
fn taa_gpu_camera_cut_and_offscreen_history_use_current_color() {
    let mut fixture = Fixture::uniform(3, 3, [0.25, 0.5, 1.0]);
    fixture.current[4] = [4.0, 2.0, 0.0, 1.0];
    fixture.history.fill([65_000.0, 1.0, 0.0, 1.0]);
    fixture.params[2] = 1.0;
    for (actual, expected) in fixture.resolve("fs_main").into_iter().zip(&fixture.current) {
        assert_rgb_close(actual, *expected, 0.0);
    }
    fixture.params[2] = 0.0;
    // Both signs exercise rejection beyond every edge of the screen.
    for motion in [[2.0, 2.0], [-2.0, -2.0]] {
        fixture.motion[..2].copy_from_slice(&motion);
        for (actual, expected) in fixture.resolve("fs_main").into_iter().zip(&fixture.current) {
            assert_rgb_close(actual, *expected, 0.0);
        }
    }
}

#[test]
fn taa_gpu_single_pixel_edges_remain_finite() {
    for (width, height) in [(1, 1), (1, 4), (4, 1)] {
        let fixture = Fixture::uniform(width, height, [0.0, 10.0, 100.0]);
        for pixel in fixture.resolve("fs_main") {
            assert_rgb_close(pixel, [0.0, 10.0, 100.0, 1.0], 0.05);
        }
    }
}

#[test]
fn taa_gpu_predicted_previous_depth_accepts_motion_and_rejects_disocclusion() {
    let mut fixture = Fixture::uniform(3, 3, [0.0; 3]);
    fixture.current[4] = [0.25, 0.25, 0.25, 1.0];
    fixture.current[5..].fill([1.0; 4]);
    fixture.history.fill([0.75, 0.75, 0.75, 1.0]);
    fixture.current_depth = 0.8;
    fixture.history_depth = 0.25;
    fixture.motion[2] = 0.25;
    let accepted = fixture.resolve("fs_main")[4];
    assert!(
        accepted[0].is_finite() && accepted[0] > 0.3,
        "valid moving surface lost history: {accepted:?}"
    );

    // Another surface occupies the previous pixel. Matching current depth is
    // irrelevant: rejection must compare against the predicted previous depth.
    fixture.history_depth = fixture.current_depth;
    assert_rgb_close(fixture.resolve("fs_main")[4], fixture.current[4], 0.0);

    // The motion vector cannot represent a previous visible surface.
    fixture.history_depth = 0.25;
    fixture.motion[3] = 0.0;
    assert_rgb_close(fixture.resolve("fs_main")[4], fixture.current[4], 0.0);
}

#[test]
fn taa_gpu_history_depth_lookup_applies_current_and_previous_jitter() {
    let mut fixture = Fixture::uniform(5, 3, [0.0; 3]);
    fixture.current[7] = [0.25, 0.25, 0.25, 1.0];
    fixture.current[8..].fill([1.0; 4]);
    fixture.history.fill([0.75, 0.75, 0.75, 1.0]);
    let mut depth = vec![[0.25; 4]; 15];
    // Only the previous left column contains the current surface. With no
    // jitter correction the history footprint contains only unrelated depth.
    for row in depth.chunks_exact_mut(5) {
        row[1] = [0.5; 4];
    }
    fixture.history_depth_pixels = Some(depth);
    assert_rgb_close(fixture.resolve("fs_main")[7], fixture.current[7], 0.0);
    for (current, previous) in [(0.2, 0.0), (0.0, -0.2), (0.1, -0.1)] {
        fixture.params[4] = current;
        fixture.params[6] = previous;
        let actual = fixture.resolve("fs_main")[7];
        assert!(
            actual[0].is_finite() && actual[0] > 0.3,
            "jitter ({current}, {previous}) lost surface history: {actual:?}"
        );
    }
}

#[test]
fn taa_gpu_reflection_reactivity_is_opt_in_dilated_and_restores_alpha() {
    let mut fixture = Fixture::uniform(3, 3, [0.0; 3]);
    fixture.current[4] = [0.25, 0.25, 0.25, 0.0];
    fixture.current[5..].fill([1.0, 1.0, 1.0, 0.0]);
    for pixel in &mut fixture.current {
        pixel[3] = 0.0;
    }
    fixture.history.fill([0.75, 0.75, 0.75, 1.0]);
    let baseline = fixture.resolve("fs_main")[4];
    assert!(baseline[0] > 0.3, "fixture must accumulate history");

    // Alpha from unrelated color producers must not alter ordinary TAA.
    fixture.current[5][3] = 1.0;
    assert_rgb_close(fixture.resolve("fs_main")[4], baseline, 0.0);
    fixture.params[3] = 2.0;
    let reactive = fixture.resolve("fs_main")[4];
    assert!(
        (reactive[0] - 0.25).abs() < (baseline[0] - 0.25).abs() * 0.1,
        "adjacent reflection mask failed to suppress receiver history: {reactive:?} vs {baseline:?}"
    );
    assert_eq!(reactive[3], 1.0);

    fixture.current[5][3] = 0.0;
    assert_rgb_close(fixture.resolve("fs_main")[4], baseline, 0.0);
    fixture.current[4][3] = 0.75;
    fixture.params[2] = 1.0;
    assert_rgb_close(fixture.resolve("fs_main")[4], [0.25, 0.25, 0.25, 1.0], 0.0);
}

#[test]
fn taa_gpu_reactive_current_color_reconstructs_the_fixed_grid_across_jitter() {
    let mut fixture = Fixture::uniform(5, 5, [0.0; 3]);
    fixture.params[0] = 0.0; // Isolate reconstruction from temporal smoothing.
    let expected = 0.875;
    for cut in [0.0, 1.0] {
        fixture.params[2] = cut;
        for (x, y) in [(-0.375, 0.25), (0.125, -0.375), (0.375, 0.125)] {
            fixture.params[4] = 2.0 * x / 5.0;
            fixture.params[5] = -2.0 * y / 5.0;
            // Analytic linear image rasterized on a jittered camera grid.
            // Its value at fixed output pixel (2, 2) is always 0.875.
            for iy in 0..5 {
                for ix in 0..5 {
                    let value = 0.5 + (ix as f32 - x) * 0.125 + (iy as f32 - y) * 0.0625;
                    fixture.current[iy * 5 + ix] = [value, value, value, 1.0];
                }
            }
            fixture.params[3] = 2.0;
            assert_rgb_close(
                fixture.resolve("fs_main")[12],
                [expected, expected, expected, 1.0],
                0.001,
            );

            // Other color producers retain the existing TAA sampling contract.
            fixture.params[3] = 0.0;
            assert_rgb_close(fixture.resolve("fs_main")[12], fixture.current[12], 0.001);
        }
    }
}

#[test]
fn taa_gpu_background_rejects_geometry_and_reprojects_world_sky() {
    let mut fixture = Fixture::uniform(5, 3, [0.0; 3]);
    fixture.current[7] = [0.25, 0.25, 0.25, 1.0];
    fixture.current[8..].fill([1.0; 4]);
    fixture.history.fill([0.0, 0.0, 0.0, 1.0]);
    for row in fixture.history.chunks_exact_mut(5) {
        row[2] = [0.75, 0.75, 0.75, 1.0];
    }
    fixture.current_depth = 0.0;
    // Newly uncovered sky must never sample last frame's foreground geometry.
    assert_rgb_close(fixture.resolve("fs_main")[7], fixture.current[7], 0.0);

    fixture.history_depth = 0.0;
    // Screen-space backgrounds remain on their pixel grid regardless of the
    // world-sky transform; a stale mesh motion payload must not move them.
    fixture.motion = [2.0, 2.0, 0.5, 1.0];
    fixture.params[24..40].copy_from_slice(&glam::Mat4::from_rotation_y(0.9).to_cols_array());
    let planar = fixture.resolve("fs_main")[7];
    assert!(
        planar[0].is_finite() && planar[0] > 0.3,
        "planar sky lost history: {planar:?}"
    );
    fixture.params[3] = 1.0;
    let world = fixture.resolve("fs_main")[7];
    assert!(
        world[0].is_finite() && world[0] < 0.25,
        "world sky did not rotate its history: {world:?}"
    );
}

#[test]
fn taa_gpu_orthographic_near_plane_tolerates_half_float_depth_quantization() {
    let mut fixture = Fixture::uniform(3, 3, [0.0; 3]);
    fixture.current[4] = [0.25, 0.0, 0.0, 1.0];
    fixture.current[5..].fill([1.0, 0.0, 0.0, 1.0]);
    fixture.history.fill([0.75, 0.0, 0.0, 1.0]);
    fixture.current_depth = 0.8;
    // Depth32Float preserves this depth while its half-float motion payload
    // rounds to 1.0. Quantization tolerance must include the lower neighbour.
    fixture.history_depth = 0.9999;
    fixture.motion[2] = 1.0;
    fixture.params[8..24].copy_from_slice(
        &glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 1000.0, 0.1)
            .inverse()
            .to_cols_array(),
    );
    let pixel = fixture.resolve("fs_main")[4];
    assert!(
        pixel.iter().all(|value| value.is_finite()) && pixel[0] > 0.3,
        "near-plane history rejected after half-float quantization: {pixel:?}"
    );
}
