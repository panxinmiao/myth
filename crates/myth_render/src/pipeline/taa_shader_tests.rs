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
fn fs_depth_history_differential(in: VertexOutput) -> @location(0) vec4<f32> {
    let dimensions = vec2<i32>(textureDimensions(t_current_color));
    let pixel = vec2<i32>(in.position.xy);
    // Offset from exact footprint boundaries to isolate depth decisions from
    // interpolator rounding. Current Rgba16 input quantizes the motion payload.
    let raw_uv = (vec2<f32>(pixel) + vec2<f32>(0.6)) / vec2<f32>(dimensions);
    let predicted = textureLoad(t_current_color, pixel, 0).r;
    return vec4<f32>(f32(surface_history_valid(raw_uv, predicted, dimensions)),
        f32(surface_history_valid_reference(raw_uv, predicted, dimensions)), predicted, 1.0);
}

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
    source.push_str(
        &include_str!("taa_depth_history_reference.wgsl")
            .replace("previous_position", "previous_position_reference")
            .replace("surface_history_valid", "surface_history_valid_reference"),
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
        let depth_pixels = self.history_depth_pixels.as_ref().map(|pixels| {
            let source = texture(
                "TAA test full-precision history depth upload",
                wgpu::TextureFormat::R32Float,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            );
            let values: Vec<f32> = pixels.iter().map(|pixel| pixel[0]).collect();
            gpu.queue.write_texture(
                source.as_image_copy(),
                bytemuck::cast_slice(&values),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.width * 4),
                    rows_per_image: Some(self.height),
                },
                extent,
            );
            source
        });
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
    assert_eq!(actual[3].to_bits(), 1.0_f32.to_bits());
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
            if brightness.to_bits() == 65_000.0_f32.to_bits() {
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
    assert_eq!(reactive[3].to_bits(), 1.0_f32.to_bits());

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

// Double-precision oracle for the same f32 inverse-VP coefficients uploaded to
// the GPU. This distinguishes algebraic correctness from legacy world-position
// subtraction roundoff, especially when camera translation is large.
fn depth_history_metric(
    inverse: glam::Mat4,
    previous_uv: glam::DVec2,
    predicted: f32,
) -> (glam::DVec4, glam::DVec4, f64, f64) {
    let matrix = glam::DMat4::from_cols_array(&inverse.to_cols_array().map(f64::from));
    let base = matrix
        * glam::DVec4::new(
            previous_uv.x * 2.0 - 1.0,
            1.0 - previous_uv.y * 2.0,
            0.0,
            1.0,
        );
    let slope = matrix.z_axis;
    let point = |z: f64| {
        let q = base + slope * z;
        q.truncate() / q.w.max(1e-10)
    };
    let p = f64::from(predicted);
    let expected = point(p);
    let step = (predicted * 0.001).max(0.000_000_06);
    let upper = (predicted + step).min(1.0);
    let lower = (predicted * 0.5).max(predicted - step);
    let tolerance = 0.001_f64.max(0.05 * expected.distance(point(1.0))).max(
        2.0 * expected
            .distance(point(f64::from(upper)))
            .max(expected.distance(point(f64::from(lower)))),
    );
    let metric = (slope.truncate() * base.w - base.truncate() * slope.w).length();
    (base, slope, tolerance, metric)
}

#[expect(
    clippy::float_cmp,
    reason = "Compare exact shader acceptance flags and half-float predictions; numerical boundaries retain their existing tolerance."
)]
#[test]
fn taa_gpu_scalar_depth_matches_reference_away_from_rounding_boundaries() {
    use glam::{Mat4, Vec3};
    let projections = [
        ("identity", Mat4::IDENTITY),
        (
            "infinite_perspective",
            Mat4::perspective_infinite_reverse_rh(1.2, 1.7, 0.1).inverse(),
        ),
        (
            "finite_perspective",
            Mat4::perspective_rh(1.1, 1.3, 500.0, 0.1).inverse(),
        ),
        (
            "orthographic",
            Mat4::orthographic_rh(-4.0, 4.0, -3.0, 3.0, 1000.0, 0.1).inverse(),
        ),
        (
            "small_orthographic",
            Mat4::orthographic_rh(-0.02, 0.02, -0.03, 0.03, 0.2, 0.1).inverse(),
        ),
    ];
    let predictions = [1.0, 0.9995, 0.9, 0.5, 0.1, 0.01, 0.001, 0.00001];
    let factors = [
        0.5_f64,
        1.5,
        1.0 - 1e-5,
        1.0 + 1e-5,
        1.0 - 1e-6,
        1.0 + 1e-6,
        1.0,
    ];
    let case_count = predictions.len() * 2 * factors.len();
    let width = (case_count * 2) as u32;
    let mut stable_samples = 0;
    let mut boundary_samples = 0;
    let mut boundary_disagreements = 0;
    let mut largest_boundary_error = 0.0_f64;
    for (projection_name, inverse_projection) in projections {
        for transformed in [false, true] {
            let pose = if transformed {
                Mat4::from_translation(Vec3::new(17.0, -23.0, 51.0))
                    * Mat4::from_rotation_y(0.7)
                    * Mat4::from_rotation_x(-0.3)
                    * Mat4::from_rotation_z(0.2)
            } else {
                Mat4::IDENTITY
            };
            let inverse = pose * inverse_projection;
            let mut fixture = Fixture::uniform(width, 2, [0.0; 3]);
            fixture.params[6] = 0.11;
            fixture.params[7] = -0.07;
            fixture.params[8..24].copy_from_slice(&inverse.to_cols_array());
            let mut depths = vec![[0.0; 4]; (width * 2) as usize];
            let mut expected = Vec::new();
            for predicted in predictions {
                let predicted = half::f16::from_f32(predicted).to_f32();
                for sign in [-1.0_f64, 1.0] {
                    for factor in factors {
                        let index = expected.len();
                        let uv =
                            glam::DVec2::new((2.0 * index as f64 + 0.6) / f64::from(width), 0.3)
                                - glam::DVec2::new(
                                    f64::from(fixture.params[6]) * 0.5,
                                    -f64::from(fixture.params[7]) * 0.5,
                                );
                        let (base, slope, tolerance, metric) =
                            depth_history_metric(inverse, uv, predicted);
                        let p = f64::from(predicted);
                        let scalar_tolerance = tolerance * (base.w + slope.w * p) / metric;
                        let signed_distance = sign * scalar_tolerance * factor;
                        let candidate =
                            (p + signed_distance * base.w) / (1.0 - signed_distance * slope.w);
                        // Values outside the depth domain cannot represent a history
                        // surface; zero explicitly exercises invalid history taps.
                        let history = if candidate > 0.0 && candidate <= 1.0 {
                            candidate as f32
                        } else {
                            0.0
                        };
                        let point = |depth: f64| {
                            let q = base + slope * depth;
                            q.truncate() / q.w.max(1e-10)
                        };
                        let ratio = point(p).distance(point(f64::from(history))) / tolerance;
                        let valid = history > 0.0 && ratio <= 1.0;
                        let boundary = factor > 0.9 && factor < 1.1 && history > 0.0;
                        expected.push((valid, boundary, ratio, predicted, history));
                        for y in 0..2 {
                            for x in 0..2 {
                                let pixel = (y * width as usize) + index * 2 + x;
                                fixture.current[pixel][0] = predicted;
                                depths[pixel] = [history; 4];
                            }
                        }
                    }
                }
            }
            fixture.history_depth_pixels = Some(depths);
            let actual = fixture.resolve("fs_depth_history_differential");
            for (index, &(expected, boundary, ratio, predicted, history)) in
                expected.iter().enumerate()
            {
                let result = actual[index * 2];
                assert_eq!(
                    result[2], predicted,
                    "GPU must use the half-float prediction"
                );
                if boundary {
                    boundary_samples += 1;
                    if result[0] != result[1] {
                        boundary_disagreements += 1;
                        largest_boundary_error = largest_boundary_error.max((ratio - 1.0).abs());
                    }
                    if (result[0] > 0.5) != expected {
                        assert!(
                            (ratio - 1.0).abs() < 1e-3,
                            "new scalar error exceeds a rounding boundary: ratio={ratio}"
                        );
                    }
                } else {
                    stable_samples += 1;
                    assert_eq!(
                        result[0] > 0.5,
                        expected,
                        "new {projection_name} transformed={transformed} p={predicted} h={history} ratio={ratio}"
                    );
                    assert_eq!(
                        result[0], result[1],
                        "legacy disagreement away from boundary: {projection_name} transformed={transformed} p={predicted} h={history} ratio={ratio}"
                    );
                }
            }
        }
    }
    eprintln!(
        "TAA depth differential: {stable_samples} stable samples match; {boundary_disagreements}/{boundary_samples} near-boundary legacy differences, max relative boundary distance {largest_boundary_error:e}"
    );
    assert!(stable_samples >= 300);
}

#[expect(
    clippy::float_cmp,
    reason = "Both shaders emit exact acceptance flags; differences must not be hidden by a tolerance."
)]
#[test]
fn taa_gpu_scalar_depth_preserves_world_floor_and_extreme_w_clamp() {
    let cases = [
        (
            "minimum half prediction",
            glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 1000.0).inverse(),
            half::f16::from_bits(1).to_f32(),
            [0.0, 0.25, 1.0, 2.0, 16.0, 64.0],
        ),
        (
            "clamped history tap",
            glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 1000.0).inverse(),
            half::f16::from_bits(32).to_f32(),
            [0.0, 0.01, 0.25, 1.0, 4.0, 16.0],
        ),
    ];
    for (name, inverse, predicted, factors) in cases {
        let mut fixture = Fixture::uniform(12, 2, [predicted, 0.0, 0.0]);
        fixture.params[8..24].copy_from_slice(&inverse.to_cols_array());
        let depths: Vec<_> = (0..24)
            .map(|index| [predicted * factors[(index % 12) / 2]; 4])
            .collect();
        fixture.history_depth_pixels = Some(depths);
        let result = fixture.resolve("fs_depth_history_differential");
        for index in (0..12).step_by(2) {
            assert_eq!(result[index][0], result[index][1], "{name}, case {index}");
        }
        assert!(result.iter().any(|p| p[0] == 1.0));
        assert!(result.iter().any(|p| p[0] == 0.0));
    }
    // A floor of 0.001 WORLD units must not turn into 0.001 NDC/view-Z units.
    // A 0.1x vs 100x scale changes rejection: the half-depth error bound is
    // smaller than the absolute floor only in the first case.
    for scale in [0.1, 100.0] {
        let inverse = glam::Mat4::from_scale(glam::Vec3::splat(scale));
        let mut fixture = Fixture::uniform(2, 2, [1.0, 0.0, 0.0]);
        fixture.params[8..24].copy_from_slice(&inverse.to_cols_array());
        fixture.history_depth = 0.995;
        let result = fixture.resolve("fs_depth_history_differential")[0];
        assert_eq!(result[0], result[1]);
        assert_eq!(
            result[0] > 0.5,
            scale < 1.0,
            "world-distance floor at scale {scale}"
        );
    }
}

#[expect(
    clippy::float_cmp,
    reason = "The rejection result is an exact shader validity flag."
)]
#[test]
fn taa_gpu_scalar_depth_avoids_large_translation_world_subtraction_loss() {
    let translation = glam::Mat4::from_translation(glam::Vec3::splat(10_000_000.0));
    let mut legacy_errors = 0;
    for projection in [
        glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1).inverse(),
        glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 10.0, 0.1).inverse(),
        glam::Mat4::perspective_rh(1.0, 1.0, 500.0, 0.1).inverse(),
    ] {
        let inverse = translation * projection;
        let mut fixture = Fixture::uniform(2, 2, [0.5, 0.0, 0.0]);
        fixture.params[8..24].copy_from_slice(&inverse.to_cols_array());
        // Wide margin: perspective depth error is ~43%, orthographic ~40%.
        fixture.history_depth = 0.35;
        let (base, slope, tolerance, _) =
            depth_history_metric(inverse, glam::DVec2::splat(0.3), 0.5);
        let point = |depth: f64| {
            let q = base + slope * depth;
            q.truncate() / q.w.max(1e-10)
        };
        let distance = point(0.5).distance(point(f64::from(fixture.history_depth)));
        assert!(
            distance > 1.5 * tolerance,
            "double-precision oracle must reject with margin"
        );
        let result = fixture.resolve("fs_depth_history_differential")[0];
        assert_eq!(
            result[0], 0.0,
            "large camera translation must not accept another surface: {result:?}"
        );
        eprintln!("TAA large-world new/reference validity: {:?}", &result[..2]);
        legacy_errors += usize::from(result[1] > 0.5);
    }
    assert!(
        legacy_errors > 0,
        "the fixture must exercise legacy cancellation loss"
    );
}
