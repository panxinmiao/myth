//! Normal-attachment precision, measured through reflection and perspective projection.
//!
//! Each horizontal texel represents one successive camera orientation. This
//! isolates the storage discontinuity from SSR ray marching and temporal filters.

use super::NORMAL_FORMAT;
use crate::core::WgpuContext;
use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;

const SAMPLE_COUNT: u32 = 2048;
// Allow one stored half-float ULP (including attachment conversion modes).
// The legacy format produces >10 px error and >17 px steps in this fixture.
const MAX_ERROR_PIXELS: f64 = 3.0;
const MAX_STEP_PIXELS: f64 = 3.0;

struct ReflectionPrecision {
    max_error_pixels: f64,
    max_step_pixels: f64,
    near_zero_step_pixels: [f64; 4],
}

fn measure_reflection_precision(
    gpu: &WgpuContext,
    format: wgpu::TextureFormat,
) -> ReflectionPrecision {
    let device = &gpu.device;
    let source = ShaderGenerator::generate_custom_shader(
        "normal_attachment_precision_contract",
        r"
{$ include 'core/full_screen_vertex' $}

@group(0) @binding(0) var t_normal: texture_2d<f32>;

@fragment
fn fs_store_normal(in: VertexOutput) -> @location(0) vec4<f32> {
    let sample_index = floor(in.position.x);
    let angle = (78.0 + 4.0 * sample_index / 2047.0) * 0.017453292519943295;
    var view_normal = vec3<f32>(sin(angle), 0.0, cos(angle));
    if (in.position.y > 1.0) {
        // A horizontal plane can cross zero in view X from tiny matrix error.
        // UNORM8 has no exact 0.5, so the decoded sign flips a full quantization bin.
        let magnitude = pow(10.0, f32(min(u32(sample_index) / 2u, 3u)) - 7.0);
        let tiny_x = select(-magnitude, magnitude, (u32(sample_index) & 1u) != 0u);
        let grazing = 80.0 * 0.017453292519943295;
        view_normal = normalize(vec3<f32>(tiny_x, sin(grazing), cos(grazing)));
    }
    // Same packed view-normal contract as depth_prepass.wgsl's fs_main.
    return vec4<f32>(view_normal * 0.5 + 0.5, 1.0);
}

@fragment
fn fs_reflect(in: VertexOutput) -> @location(0) vec4<f32> {
    let packed = textureLoad(t_normal, vec2<i32>(in.position.xy), 0);
    // Same unpacking as the SSR surface normal. Float output isolates the
    // normal attachment's conversion from later color/history quantization.
    let normal = normalize(packed.xyz * 2.0 - 1.0);
    return vec4<f32>(reflect(vec3<f32>(0.0, 0.0, -1.0), normal), 1.0);
}
",
        &ShaderCompilationOptions::default(),
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("normal attachment reflection contract"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = |entry_point, format| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("normal attachment reflection contract"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry_point),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let store_pipeline = pipeline("fs_store_normal", format);
    let reflect_pipeline = pipeline("fs_reflect", wgpu::TextureFormat::Rgba32Float);
    let size = wgpu::Extent3d {
        width: SAMPLE_COUNT,
        height: 2,
        depth_or_array_layers: 1,
    };
    let texture = |label, format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let normals = texture(
        "prepass normal precision input",
        format,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let reflected = texture(
        "prepass normal precision reflected direction",
        wgpu::TextureFormat::Rgba32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let normal_view = normals.create_view(&Default::default());
    let reflected_view = reflected.create_view(&Default::default());
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("prepass normal precision input"),
        layout: &reflect_pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&normal_view),
        }],
    });
    let row_bytes = SAMPLE_COUNT * 16;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prepass normal precision readback"),
        size: u64::from(row_bytes) * 2,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    for (pipeline, view, input) in [
        (&store_pipeline, &normal_view, None),
        (&reflect_pipeline, &reflected_view, Some(&bindings)),
    ] {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("prepass normal precision fixture"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        if let Some(input) = input {
            pass.set_bind_group(0, input, &[]);
        }
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        reflected.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(2),
            },
        },
        size,
    );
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
    let directions = bytemuck::cast_slice::<u8, [f32; 4]>(&mapped);
    // 1080p at a 60-degree vertical field of view. The smooth exact mirror
    // projection advances less than 0.1 px per fixture sample.
    let focal_pixels = 1080.0 / (2.0 * 30.0_f64.to_radians().tan());
    let mut precision = ReflectionPrecision {
        max_error_pixels: 0.0,
        max_step_pixels: 0.0,
        near_zero_step_pixels: [0.0; 4],
    };
    let mut previous: Option<glam::DVec2> = None;
    for (index, direction) in directions[..SAMPLE_COUNT as usize].iter().enumerate() {
        let angle = (78.0 + 4.0 * index as f64 / f64::from(SAMPLE_COUNT - 1)).to_radians();
        let expected =
            glam::DVec2::new((2.0 * angle).sin() / -(2.0 * angle).cos(), 0.0) * focal_pixels;
        let actual = glam::DVec2::new(f64::from(direction[0]), f64::from(direction[1]))
            * (focal_pixels / -f64::from(direction[2]));
        precision.max_error_pixels = precision.max_error_pixels.max(actual.distance(expected));
        if let Some(previous) = previous {
            precision.max_step_pixels = precision.max_step_pixels.max(actual.distance(previous));
        }
        previous = Some(actual);
    }
    let project = |direction: [f32; 4]| {
        glam::DVec2::new(f64::from(direction[0]), f64::from(direction[1]))
            * (focal_pixels / -f64::from(direction[2]))
    };
    for (index, step) in precision.near_zero_step_pixels.iter_mut().enumerate() {
        *step = project(directions[SAMPLE_COUNT as usize + index * 2])
            .distance(project(directions[SAMPLE_COUNT as usize + index * 2 + 1]));
    }
    precision
}

#[test]
fn prepass_normals_keep_grazing_reflections_continuous() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        SAMPLE_COUNT,
        2,
        None,
    ))
    .expect("headless normal-precision regression");
    let production = measure_reflection_precision(&gpu, NORMAL_FORMAT);
    let legacy = measure_reflection_precision(&gpu, wgpu::TextureFormat::Rgba8Unorm);
    eprintln!(
        "normal format {NORMAL_FORMAT:?}: error {:.3} px, step {:.3} px, near-zero {:?} px; legacy RGBA8: error {:.3} px, step {:.3} px, near-zero {:?} px",
        production.max_error_pixels,
        production.max_step_pixels,
        production.near_zero_step_pixels,
        legacy.max_error_pixels,
        legacy.max_step_pixels,
        legacy.near_zero_step_pixels,
    );
    assert!(
        legacy.max_error_pixels > MAX_ERROR_PIXELS && legacy.max_step_pixels > MAX_STEP_PIXELS,
        "negative control must expose the previous eight-bit storage discontinuity"
    );
    assert!(
        production.max_error_pixels <= MAX_ERROR_PIXELS,
        "{NORMAL_FORMAT:?} reflected-position error {:.3} px exceeds {MAX_ERROR_PIXELS} px",
        production.max_error_pixels,
    );
    assert!(
        production.max_step_pixels <= MAX_STEP_PIXELS,
        "{NORMAL_FORMAT:?} reflected-position step {:.3} px exceeds {MAX_STEP_PIXELS} px",
        production.max_step_pixels,
    );
    assert!(
        production
            .near_zero_step_pixels
            .iter()
            .all(|step| *step < 0.25),
        "nearly zero normal components must preserve subpixel reflection continuity"
    );
}
