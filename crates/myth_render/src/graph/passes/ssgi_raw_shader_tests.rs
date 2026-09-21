//! Render the actual raw SSGI fragment entry point against analytic depth planes.
//! A zero-valued noise texture selects the receiver normal as the sampled ray.

use super::*;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 8;
const RECEIVER_X: u32 = 16;

struct RawFixture {
    gpu: crate::core::WgpuContext,
    pipeline: wgpu::RenderPipeline,
    depth_pipeline: wgpu::RenderPipeline,
    global: wgpu::BindGroup,
    local: wgpu::BindGroup,
    depth_input: wgpu::BindGroup,
    depth: wgpu::TextureView,
    normal: wgpu::Texture,
    hiz: wgpu::Texture,
    output: wgpu::Texture,
    settings: wgpu::Buffer,
    readback: wgpu::Buffer,
    projection: glam::Mat4,
}

impl RawFixture {
    fn new() -> Self {
        let gpu = pollster::block_on(SharedTestContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            WIDTH,
            HEIGHT,
            None,
        ))
        .expect("raw SSGI ray fixture GPU");
        let device = &gpu.device;
        let bindings = format!(
            "{}\n@group(0) @binding(0) var<uniform> u_render_state: RenderStateUniforms;",
            RenderStateUniforms::wgsl_struct_def("RenderStateUniforms"),
        );
        let mut options = global_shader_options(&bindings);
        options.inject_code("ssgi_max_steps", "16");
        let source = ShaderGenerator::generate_shader("entry/features/ssgi/raw", &options);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("production raw SSGI"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raw SSGI analytic scene"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba32Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let depth_source = ShaderGenerator::generate_custom_shader(
            "ssgi fixture depth",
            r"
{$ include 'core/full_screen_vertex' $}
@group(0) @binding(0) var depths: texture_2d<f32>;
@fragment fn depth_main(in: VertexOutput) -> @builtin(frag_depth) f32 {
    return textureLoad(depths, vec2<i32>(in.position.xy), 0).r;
}
",
            &Default::default(),
        );
        let depth_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("analytic depth upload"),
            source: wgpu::ShaderSource::Wgsl(depth_source.into()),
        });
        let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("analytic depth upload"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &depth_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &depth_module,
                entry_point: Some("depth_main"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let texture = |label, width, height, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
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
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let depth = texture(
            "fixture depth",
            WIDTH,
            HEIGHT,
            wgpu::TextureFormat::Depth32Float,
        )
        .create_view(&Default::default());
        let normal = texture(
            "fixture normals",
            WIDTH,
            HEIGHT,
            wgpu::TextureFormat::Rgba16Float,
        );
        let source = texture(
            "linear radiance ramp",
            WIDTH,
            HEIGHT,
            wgpu::TextureFormat::Rgba16Float,
        );
        let hiz = texture(
            "fixture HiZ level zero",
            WIDTH,
            HEIGHT,
            wgpu::TextureFormat::R32Float,
        );
        let noise = texture(
            "deterministic hemisphere sample",
            1,
            1,
            wgpu::TextureFormat::Rgba16Float,
        );
        let output = texture(
            "raw indirect",
            WIDTH / 2,
            HEIGHT / 2,
            wgpu::TextureFormat::Rgba32Float,
        );
        let write_color = |texture: &wgpu::Texture, pixels: Vec<[f32; 4]>| {
            let data: Vec<u16> = pixels
                .into_iter()
                .flatten()
                .map(|v| half::f16::from_f32(v).to_bits())
                .collect();
            gpu.queue.write_texture(
                texture.as_image_copy(),
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(texture.width() * 8),
                    rows_per_image: Some(texture.height()),
                },
                texture.size(),
            );
        };
        write_color(&noise, vec![[0.0; 4]]);
        write_color(
            &source,
            (0..WIDTH * HEIGHT)
                .map(|i| {
                    let u = ((i % WIDTH) as f32 + 0.5) / WIDTH as f32;
                    [u, 1.0, 2.0 * u, 1.0]
                })
                .collect(),
        );
        let projection = glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 10.0, 0.1);
        let camera = RenderStateUniforms {
            projection_inverse: projection.inverse(),
            unjittered_projection_matrix: projection,
            unjittered_projection_inverse: projection.inverse(),
            camera_near: 0.1,
            ..Default::default()
        };
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("analytic orthographic camera"),
            contents: bytemuck::bytes_of(&camera),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let settings = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("raw fixture parameters"),
            contents: bytemuck::bytes_of(&*SsgiSettings::default().uniforms.read()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let point = device.create_sampler(&wgpu::SamplerDescriptor::default());
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let global = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let normal_view = normal.create_view(&Default::default());
        let source_view = source.create_view(&Default::default());
        let hiz_view = hiz.create_view(&Default::default());
        let noise_view = noise.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(if cfg!(feature = "advanced_noise") {
                wgpu::TextureViewDimension::D2Array
            } else {
                wgpu::TextureViewDimension::D2
            }),
            ..Default::default()
        });
        let local = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&hiz_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&linear),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&point),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: settings.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&noise_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&point),
                },
            ],
        });
        let depth_input = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &depth_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hiz_view),
            }],
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raw fixture readback"),
            size: u64::from(WIDTH / 2 * HEIGHT / 2 * 16),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            gpu,
            pipeline,
            depth_pipeline,
            global,
            local,
            depth_input,
            depth,
            normal,
            hiz,
            output,
            settings,
            readback,
            projection,
        }
    }

    /// The oracle intersects the decoded (actual stored) direction with a plane.
    /// It does not repeat the renderer's clipping or ray-marching implementation.
    fn render(
        &self,
        direction: glam::Vec3,
        plane_depth: f32,
        max_distance: f32,
    ) -> ([f32; 4], f32) {
        self.render_with_gap(direction, plane_depth, max_distance, None)
    }

    fn render_with_gap(
        &self,
        direction: glam::Vec3,
        plane_depth: f32,
        max_distance: f32,
        gap: Option<(u32, u32, f32)>,
    ) -> ([f32; 4], f32) {
        let packed = (direction.normalize() * 0.5 + glam::Vec3::splat(0.5))
            .to_array()
            .map(|v| half::f16::from_f32(v).to_bits());
        let decoded = glam::Vec3::from_array(packed.map(|v| half::f16::from_bits(v).to_f32()))
            * 2.0
            - glam::Vec3::ONE;
        let decoded = decoded.normalize();
        let receiver_x = (RECEIVER_X as f32 + 0.5) / WIDTH as f32 * 2.0 - 1.0;
        let expected_depth = gap.map_or(plane_depth, |(_, _, far)| far);
        let expected_u =
            (receiver_x + decoded.x * ((expected_depth - 1.0) / -decoded.z)) * 0.5 + 0.5;
        let target_normal = (-decoded * 0.5 + glam::Vec3::splat(0.5))
            .to_array()
            .map(|v| half::f16::from_f32(v).to_bits());
        let normal_data: Vec<u16> = (0..WIDTH * HEIGHT)
            .flat_map(|i| {
                let normal = if i % WIDTH == RECEIVER_X {
                    packed
                } else {
                    target_normal
                };
                [normal[0], normal[1], normal[2], half::f16::ONE.to_bits()]
            })
            .collect();
        self.gpu.queue.write_texture(
            self.normal.as_image_copy(),
            bytemuck::cast_slice(&normal_data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WIDTH * 8),
                rows_per_image: Some(HEIGHT),
            },
            self.normal.size(),
        );
        let depths: Vec<f32> = (0..WIDTH * HEIGHT)
            .map(|i| {
                let x = i % WIDTH;
                let z = if x == RECEIVER_X {
                    1.0
                } else if let Some((start, end, far)) = gap {
                    if x < start {
                        plane_depth
                    } else if x < end {
                        0.0
                    } else {
                        far
                    }
                } else {
                    plane_depth
                };
                if z == 0.0 {
                    return 0.0;
                }
                self.projection
                    .project_point3(glam::Vec3::new(0.0, 0.0, -z))
                    .z
            })
            .collect();
        self.gpu.queue.write_texture(
            self.hiz.as_image_copy(),
            bytemuck::cast_slice(&depths),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WIDTH * 4),
                rows_per_image: Some(HEIGHT),
            },
            self.hiz.size(),
        );
        let mut parameters = SsgiSettings::default();
        parameters.update_resolution(WIDTH, HEIGHT);
        {
            let mut u = parameters.uniforms.write();
            u.ray_params.y = max_distance;
            u.ray_params.z = 0.05;
            u.ray_params.w = 0.12;
            u.merge_params.z = 0.999;
            u.merge_params.w = 1.0;
            u.denoise_params.z = 0;
        }
        self.gpu.queue.write_buffer(
            &self.settings,
            0,
            bytemuck::bytes_of(&*parameters.uniforms.read()),
        );
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("upload analytic fixture depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.depth_pipeline);
            pass.set_bind_group(0, &self.depth_input, &[]);
            pass.draw(0..3, 0..1);
        }
        let output_view = self.output.create_view(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("production raw SSGI"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.global, &[]);
            pass.set_bind_group(1, &self.local, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            self.output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(WIDTH / 2 * 16),
                    rows_per_image: Some(HEIGHT / 2),
                },
            },
            self.output.size(),
        );
        self.gpu.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).unwrap()
            });
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        receiver.recv().unwrap().unwrap();
        let mapped = self.readback.slice(..).get_mapped_range();
        let pixels = bytemuck::cast_slice::<u8, [f32; 4]>(&mapped);
        let result = pixels[(RECEIVER_X / 2) as usize];
        drop(mapped);
        self.readback.unmap();
        (result, expected_u)
    }
}

#[test]
fn ssgi_raw_preserves_visible_reach_and_continuous_radiance() {
    let fixture = RawFixture::new();
    // The ray hits z=-1.84 before leaving the right viewport edge. Extending
    // its requested reach just beyond that edge must not erase this hit.
    let mut reach = Vec::new();
    for distance in [1.84, 1.88, 40.0] {
        let (actual, expected) = fixture.render(glam::Vec3::new(0.8, 0.0, -0.6), 1.84, distance);
        reach.push((distance, actual, expected));
    }
    let mut max_error = 0.0_f32;
    let mut max_step = 0.0_f32;
    let mut previous: Option<f32> = None;
    let mut sweep = Vec::new();
    for index in 0..41 {
        let pixel = 40.7 + index as f32 * 0.05;
        let delta_x = (pixel - (RECEIVER_X as f32 + 0.5)) / WIDTH as f32 * 2.0;
        let (actual, expected) = fixture.render(glam::Vec3::new(delta_x, 0.0, -0.6), 1.6, 1.3);
        let error = (actual[0] - expected).abs() * WIDTH as f32;
        max_error = max_error.max(error);
        if let Some(previous) = previous {
            max_step = max_step.max((actual[0] - previous).abs() * WIDTH as f32);
        }
        previous = Some(actual[0]);
        sweep.push((expected * WIDTH as f32, actual[0] * WIDTH as f32, actual[1]));
    }
    eprintln!("SSGI visible reach {reach:?}");
    eprintln!(
        "SSGI radiance max_error_pixels={max_error:.6}, max_step_pixels={max_step:.6}, sweep={sweep:?}"
    );
    let direction = glam::Vec3::new((41.25 - 16.5) / 32.0, 0.0, -0.6);
    let hole = fixture.render_with_gap(direction, 1.6, 1.3, Some((41, WIDTH, 1.72)));
    let later_plane = fixture.render_with_gap(direction, 1.6, 1.3, Some((41, 44, 1.72)));
    eprintln!("SSGI candidate across depth hole {hole:?}, later valid plane {later_plane:?}");

    // The old endpoint-halving path returned zero at 1.88 and 40 even though
    // the same visible plane was hit at 1.84. Its texel-center color sample
    // stepped by a full pixel across this continuous radiance ramp.
    for (distance, actual, expected) in reach {
        assert_eq!(
            actual[1], 1.0,
            "visible hit lost at max_distance={distance}"
        );
        assert!(
            (actual[0] - expected).abs() * (WIDTH as f32) < 0.08,
            "visible intersection displaced at max_distance={distance}: {actual:?}"
        );
    }
    assert!(
        sweep.iter().all(|sample| sample.2 == 1.0),
        "the complete plane must remain hit throughout the sweep: {sweep:?}"
    );
    assert!(
        max_error < 0.08,
        "radiance must follow the plane intersection: {max_error}px"
    );
    assert!(
        max_step < 0.15,
        "smooth subpixel motion produced a radiance step: {max_step}px"
    );
    assert_eq!(
        hole.0,
        [0.0, 0.0, 0.0, 1.0],
        "a depth hole cannot establish a hit"
    );
    assert_eq!(
        later_plane.0[1], 1.0,
        "a rejected candidate must not terminate the ray"
    );
    assert!(
        (later_plane.0[0] - later_plane.1).abs() * (WIDTH as f32) < 0.08,
        "the ray must reach the later plane through the gap: {later_plane:?}"
    );
}
