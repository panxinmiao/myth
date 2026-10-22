//! Render the production composite against analytic depth fixtures. Assertions
//! describe visible selection behavior, not a CPU copy of the dilation kernel.

use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use wgpu::util::DeviceExt;

const WIDTH: u32 = 128;
const HEIGHT: u32 = 64;

fn outline_source() -> String {
    ShaderGenerator::generate_shader(
        "entry/post_process/outline",
        &ShaderCompilationOptions::default(),
    )
}

#[test]
fn outline_production_shader_validates() {
    let source = outline_source();
    let module = wgpu::naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
}

fn texture(device: &wgpu::Device, format: wgpu::TextureFormat, copy: bool) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Outline behavior fixture"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | if copy {
                wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::empty()
            },
        view_formats: &[],
    })
}

fn depth_pipeline(device: &wgpu::Device, scene: bool) -> wgpu::RenderPipeline {
    // Separate nearby fixtures exercise a free silhouette, total occlusion,
    // partial occlusion, a blocker only under the dilated line, viewport edges,
    // and the union of two adjacent selected child meshes.
    let source = r"
{$ include 'core/full_screen_vertex' $}
fn inside_rect(p: vec2<u32>, lo: vec2<u32>, hi: vec2<u32>) -> bool {
    return all(p >= lo) && all(p < hi);
}
fn selected(p: vec2<u32>) -> f32 {
    if (inside_rect(p, vec2<u32>(12,12), vec2<u32>(28,28)) ||
        inside_rect(p, vec2<u32>(40,12), vec2<u32>(56,28)) ||
        inside_rect(p, vec2<u32>(68,12), vec2<u32>(88,28)) ||
        inside_rect(p, vec2<u32>(104,12), vec2<u32>(116,28)) ||
        inside_rect(p, vec2<u32>(0,44), vec2<u32>(4,64)) ||
        inside_rect(p, vec2<u32>(20,44), vec2<u32>(34,56)) ||
        inside_rect(p, vec2<u32>(34,44), vec2<u32>(48,56))) {
        return 0.4;
    }
    return 0.0;
}
@fragment fn fs_main(in: VertexOutput) -> @builtin(frag_depth) f32 {
    let p = vec2<u32>(in.position.xy);
    __OCCLUDERS__
    return selected(p);
}"
    .replace(
        "__OCCLUDERS__",
        if scene {
            "if (inside_rect(p, vec2<u32>(36,8), vec2<u32>(60,32)) ||
             inside_rect(p, vec2<u32>(78,8), vec2<u32>(94,32)) ||
             inside_rect(p, vec2<u32>(116,12), vec2<u32>(122,28))) { return 0.8; }"
        } else {
            ""
        },
    );
    let source = ShaderGenerator::generate_custom_shader(
        "outline_fixture_depth",
        &source,
        &ShaderCompilationOptions::default(),
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Outline analytic reverse-Z fixture"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Outline fixture depth"),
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
    })
}

fn render(
    gpu: &crate::core::WgpuContext,
    format: wgpu::TextureFormat,
    width: f32,
    empty: bool,
    alpha: f32,
) -> Vec<[u8; 4]> {
    render_bounded(gpu, format, width, empty, alpha, None)
}

fn render_bounded(
    gpu: &crate::core::WgpuContext,
    format: wgpu::TextureFormat,
    width: f32,
    empty: bool,
    alpha: f32,
    bounds: Option<[f32; 4]>,
) -> Vec<[u8; 4]> {
    let device = &gpu.device;
    let source = outline_source();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Outline production shader behavior"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Outline production composite"),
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
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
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
    let color = texture(device, format, false);
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let selected = texture(device, wgpu::TextureFormat::Depth32Float, false);
    let selected_view = selected.create_view(&wgpu::TextureViewDescriptor::default());
    let scene = texture(device, wgpu::TextureFormat::Depth32Float, false);
    let scene_view = scene.create_view(&wgpu::TextureViewDescriptor::default());
    let output = texture(device, format, true);
    let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());
    let bounds = bounds.unwrap_or([0.0, 0.0, WIDTH as f32, HEIGHT as f32]);
    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Outline behavior parameters"),
        contents: bytemuck::cast_slice(&[
            1.0_f32, 0.0, 0.0, alpha, width, 0.00001, 0.0, 0.0, bounds[0], bounds[1], bounds[2],
            bounds[3],
        ]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Outline behavior inputs"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&selected_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params.as_entire_binding(),
            },
        ],
    });
    let selected_pipeline = depth_pipeline(device, false);
    let scene_pipeline = depth_pipeline(device, true);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for (view, pipeline, draw) in [
        (&selected_view, &selected_pipeline, !empty),
        (&scene_view, &scene_pipeline, true),
    ] {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Outline fixture depths"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        if draw {
            pass.set_pipeline(pipeline);
            pass.draw(0..3, 0..1);
        }
    }
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Outline input LDR color"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.2,
                        g: 0.4,
                        b: 0.6,
                        a: 0.5,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
    }
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Outline actual fragment output"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.draw(0..3, 0..1);
    }
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Outline behavior readback"),
        size: u64::from(WIDTH * HEIGHT * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        output.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WIDTH * 4),
                rows_per_image: Some(HEIGHT),
            },
        },
        output.size(),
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
    bytemuck::cast_slice(&readback.slice(..).get_mapped_range()).to_vec()
}

#[test]
fn outline_gpu_respects_occlusion_group_silhouette_width_and_alpha() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        1,
        1,
        None,
    ))
    .expect("outline behavior GPU");
    for format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ] {
        let pixels = render(&gpu, format, 2.0, false, 1.0);
        let at = |x: usize, y: usize| pixels[y * WIDTH as usize + x];
        let base = at(127, 63);
        let red = [255, 0, 0, base[3]];
        assert_eq!(
            at(11, 20),
            red,
            "free silhouette must be visible: {format:?}"
        );
        assert_eq!(at(10, 20), red, "two-pixel width must be respected");
        assert_eq!(at(9, 20), base, "no glow beyond requested width");
        assert_eq!(at(20, 20), base, "selection interior must not be tinted");
        assert!(
            at(10, 10)[0] > base[0] && at(10, 10)[0] < 255,
            "diagonal rim must have smooth coverage"
        );
        assert_eq!(
            at(10, 10)[3],
            base[3],
            "coverage must not change scene alpha"
        );
        for y in 8..32 {
            for x in 36..60 {
                assert_eq!(at(x, y), base, "fully occluded selection leaked at {x},{y}");
            }
        }
        assert_eq!(
            at(67, 20),
            red,
            "unoccluded side of partial selection is visible"
        );
        assert_eq!(
            at(77, 20),
            base,
            "occluder boundary is not a selection silhouette"
        );
        assert_eq!(
            at(89, 20),
            base,
            "hidden silhouette must not show through occluder"
        );
        assert_eq!(
            at(116, 20),
            base,
            "line cannot paint onto a nearer receiver outside the mask"
        );
        assert_eq!(
            at(4, 52),
            red,
            "clipped selection still outlines its visible border"
        );
        assert_eq!(
            at(0, 52),
            base,
            "viewport clipping cannot create an interior edge"
        );
        for x in 31..37 {
            assert_eq!(
                at(x, 50),
                base,
                "adjacent selected children must form one group"
            );
        }
        assert!(
            pixels.iter().all(|pixel| pixel[3] == base[3]),
            "scene alpha is preserved everywhere"
        );

        let bounded = render_bounded(
            &gpu,
            format,
            2.0,
            false,
            1.0,
            Some([12.0, 12.0, 28.0, 28.0]),
        );
        for y in 5..35 {
            for x in 5..35 {
                assert_eq!(
                    bounded[y * WIDTH as usize + x],
                    at(x, y),
                    "conservative bounds must preserve the complete contour"
                );
            }
        }
        assert_eq!(
            bounded[20 * WIDTH as usize + 67],
            base,
            "outside bounds must copy base color without outlining other fixtures"
        );
        let narrow = render(&gpu, format, 1.0, false, 1.0);
        assert_eq!(
            narrow[20 * WIDTH as usize + 10],
            base,
            "width changes must affect output pixels"
        );
        let wide = render(&gpu, format, 6.0, false, 1.0);
        assert_eq!(
            wide[20 * WIDTH as usize + 6],
            red,
            "maximum width must be supported"
        );
        assert_eq!(
            wide[20 * WIDTH as usize + 5],
            base,
            "maximum width is bounded"
        );
        for (empty, alpha) in [(true, 1.0), (false, 0.0)] {
            let unchanged = render(&gpu, format, 2.0, empty, alpha);
            assert!(
                unchanged.iter().all(|pixel| *pixel == base),
                "empty or transparent selection must preserve color"
            );
        }
    }
}
