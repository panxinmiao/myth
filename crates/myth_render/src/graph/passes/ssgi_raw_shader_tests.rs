//! Render the actual raw SSGI fragment entry point against analytic depth planes.
//! A zero-valued noise texture selects the receiver normal as the sampled ray.

use super::*;
use myth_resources::uniforms::EnvironmentUniforms;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 8;
const RECEIVER_X: u32 = 16;

#[derive(Clone, Copy)]
struct SourceHistory {
    motion_uv: f32,
    motion_uv_y: f32,
    current_jitter_uv: f32,
    current_jitter_uv_y: f32,
    previous_jitter_uv: f32,
    previous_jitter_uv_y: f32,
    taa_grid: bool,
    source_valid: bool,
    motion_valid: bool,
    depth_override: Option<f32>,
    // Outside this interval, a nearer surface occluded the old ray hit.
    visible_depth_columns: Option<(u32, u32)>,
    visible_depth_rows: Option<(u32, u32)>,
    ambient_light: f32,
    edge_fade: (f32, f32),
}

impl Default for SourceHistory {
    fn default() -> Self {
        Self {
            motion_uv: 0.0,
            motion_uv_y: 0.0,
            current_jitter_uv: 0.0,
            current_jitter_uv_y: 0.0,
            previous_jitter_uv: 0.0,
            previous_jitter_uv_y: 0.0,
            taa_grid: false,
            source_valid: true,
            motion_valid: true,
            depth_override: None,
            visible_depth_columns: None,
            visible_depth_rows: None,
            ambient_light: 0.0,
            edge_fade: (0.999, 1.0),
        }
    }
}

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
    motion: wgpu::Texture,
    source_depth: wgpu::Texture,
    output: wgpu::Texture,
    camera: wgpu::Buffer,
    environment: wgpu::Buffer,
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
            "{}\n{}\n@group(0) @binding(0) var<uniform> u_render_state: RenderStateUniforms;\n\
            @group(0) @binding(1) var<uniform> u_environment: EnvironmentUniforms;",
            RenderStateUniforms::wgsl_struct_def("RenderStateUniforms"),
            EnvironmentUniforms::wgsl_struct_def("EnvironmentUniforms"),
        );
        let mut options = global_shader_options(&bindings);
        options.inject_code("ssgi_max_steps", "16");
        let source = ShaderGenerator::generate_shader("entry/features/ssgi/raw", &options);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("production raw SSGI"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        // Use the production local layout: automatic reflection treats every
        // sampled float texture as filterable, including a point gather of R32F.
        let global_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raw fixture globals"),
            entries: &[
                uniform_buffer(0, wgpu::ShaderStages::FRAGMENT),
                uniform_buffer(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let local_layout = create_raw_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("production raw fixture layout"),
            bind_group_layouts: &[Some(&global_layout), Some(&local_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raw SSGI analytic scene"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba32Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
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
            &crate::pipeline::shader_gen::ShaderCompilationOptions::default(),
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
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &depth_module,
                entry_point: Some("depth_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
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
        .create_view(&wgpu::TextureViewDescriptor::default());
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
        let motion = texture(
            "source surface motion",
            WIDTH,
            HEIGHT,
            wgpu::TextureFormat::Rgba16Float,
        );
        let source_depth = texture(
            "previous source surface depth",
            WIDTH,
            HEIGHT,
            wgpu::TextureFormat::R32Float,
        );
        let environment = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("black environment"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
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
                    let v = ((i / WIDTH) as f32 + 0.5) / HEIGHT as f32;
                    [u, 1.0, v, 1.0]
                })
                .collect(),
        );
        let projection = glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 10.0, 0.1);
        let camera = RenderStateUniforms {
            projection_inverse: projection.inverse(),
            unjittered_projection_matrix: projection,
            unjittered_projection_inverse: projection.inverse(),
            prev_unjittered_projection_inverse: projection.inverse(),
            camera_near: 0.1,
            ..Default::default()
        };
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("analytic orthographic camera"),
            contents: bytemuck::bytes_of(&camera),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let environment_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("black fixture environment"),
            contents: bytemuck::bytes_of(&EnvironmentUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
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
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: environment_buffer.as_entire_binding(),
                },
            ],
        });
        let normal_view = normal.create_view(&wgpu::TextureViewDescriptor::default());
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let hiz_view = hiz.create_view(&wgpu::TextureViewDescriptor::default());
        let motion_view = motion.create_view(&wgpu::TextureViewDescriptor::default());
        let source_depth_view = source_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let environment_view = environment.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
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
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&environment_view),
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
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&motion_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&source_depth_view),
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
            motion,
            source_depth,
            output,
            camera: camera_buffer,
            environment: environment_buffer,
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
        self.render_with_history(
            direction,
            plane_depth,
            max_distance,
            gap,
            SourceHistory::default(),
        )
    }

    fn render_with_history(
        &self,
        direction: glam::Vec3,
        plane_depth: f32,
        max_distance: f32,
        gap: Option<(u32, u32, f32)>,
        history: SourceHistory,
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
        let previous_depths: Vec<f32> = depths
            .iter()
            .enumerate()
            .map(|(index, &current_depth)| {
                let column = index as u32 % WIDTH;
                let row = index as u32 / WIDTH;
                let hidden = history
                    .visible_depth_columns
                    .is_some_and(|(start, end)| column < start || column >= end)
                    || history
                        .visible_depth_rows
                        .is_some_and(|(start, end)| row < start || row >= end);
                let depth_override = if hidden {
                    Some(0.4)
                } else {
                    history.depth_override
                };
                depth_override.map_or(current_depth, |depth| {
                    self.projection
                        .project_point3(glam::Vec3::new(0.0, 0.0, -depth))
                        .z
                })
            })
            .collect();
        self.gpu.queue.write_texture(
            self.source_depth.as_image_copy(),
            bytemuck::cast_slice(&previous_depths),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WIDTH * 4),
                rows_per_image: Some(HEIGHT),
            },
            self.source_depth.size(),
        );
        let motions: Vec<u16> = depths
            .iter()
            .flat_map(|&depth| {
                [
                    history.motion_uv,
                    history.motion_uv_y,
                    depth,
                    if history.motion_valid { 1.0 } else { 0.0 },
                ]
                .map(|value| half::f16::from_f32(value).to_bits())
            })
            .collect();
        self.gpu.queue.write_texture(
            self.motion.as_image_copy(),
            bytemuck::cast_slice(&motions),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WIDTH * 8),
                rows_per_image: Some(HEIGHT),
            },
            self.motion.size(),
        );
        let jittered_projection = glam::Mat4::from_translation(glam::Vec3::new(
            2.0 * history.current_jitter_uv,
            -2.0 * history.current_jitter_uv_y,
            0.0,
        )) * self.projection;
        let camera = RenderStateUniforms {
            projection_matrix: jittered_projection,
            projection_inverse: jittered_projection.inverse(),
            unjittered_projection_matrix: self.projection,
            unjittered_projection_inverse: self.projection.inverse(),
            prev_unjittered_projection_inverse: self.projection.inverse(),
            jitter: glam::Vec2::new(
                2.0 * history.current_jitter_uv,
                -2.0 * history.current_jitter_uv_y,
            ),
            prev_jitter: glam::Vec2::new(
                2.0 * history.previous_jitter_uv,
                -2.0 * history.previous_jitter_uv_y,
            ),
            camera_near: 0.1,
            ..Default::default()
        };
        self.gpu
            .queue
            .write_buffer(&self.camera, 0, bytemuck::bytes_of(&camera));
        self.gpu.queue.write_buffer(
            &self.environment,
            0,
            bytemuck::bytes_of(&EnvironmentUniforms {
                ambient_light: glam::Vec3::splat(history.ambient_light),
                ..Default::default()
            }),
        );
        let mut parameters = SsgiSettings::default();
        parameters.update_resolution(WIDTH, HEIGHT);
        {
            let mut u = parameters.uniforms.write();
            u.ray_params.y = max_distance;
            u.ray_params.z = 0.05;
            u.ray_params.w = 0.12;
            u.merge_params.z = history.edge_fade.0;
            u.merge_params.w = history.edge_fade.1;
            u.denoise_params.z = 0;
            u.frame_params.w =
                u32::from(history.source_valid) << 1 | u32::from(history.taa_grid) << 3;
        }
        self.gpu.queue.write_buffer(
            &self.settings,
            0,
            bytemuck::bytes_of(&*parameters.uniforms.read()),
        );
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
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
        let output_view = self
            .output
            .create_view(&wgpu::TextureViewDescriptor::default());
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
                sender.send(result).unwrap();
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
        let sampled_u = actual[0] / actual[1];
        let error = (sampled_u - expected).abs() * WIDTH as f32;
        max_error = max_error.max(error);
        if let Some(previous) = previous {
            max_step = max_step.max((sampled_u - previous).abs() * WIDTH as f32);
        }
        previous = Some(sampled_u);
        sweep.push((expected * WIDTH as f32, sampled_u * WIDTH as f32, actual[1]));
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
        assert!(
            actual[1] > 0.0,
            "visible hit lost at max_distance={distance}"
        );
        assert!(
            (actual[0] / actual[1] - expected).abs() * (WIDTH as f32) < 0.08,
            "visible intersection displaced at max_distance={distance}: {actual:?}"
        );
    }
    assert!(
        sweep.iter().all(|sample| sample.2 > 0.0),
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
    #[expect(
        clippy::float_cmp,
        reason = "a rejected depth hit writes the exact black-environment sentinel"
    )]
    {
        assert_eq!(
            hole.0,
            [0.0, 0.0, 0.0, 1.0],
            "a depth hole cannot establish a hit"
        );
    }
    assert!(
        later_plane.0[1] > 0.0,
        "a rejected candidate must not terminate the ray"
    );
    assert!(
        (later_plane.0[0] / later_plane.0[1] - later_plane.1).abs() * (WIDTH as f32) < 0.08,
        "the ray must reach the later plane through the gap: {later_plane:?}"
    );
}

#[test]
fn ssgi_raw_reprojects_source_radiance_and_rejects_disoccluded_history() {
    let fixture = RawFixture::new();
    let direction = glam::Vec3::new((41.25 - 16.5) / 32.0, 0.0, -0.6);
    // A plane's source radiance is a horizontal ramp. Translating that plane
    // has a known old texture coordinate, independent of the ray marcher.
    // The two source grids differ only by the previous raster jitter.
    for taa_grid in [false, true] {
        let history = SourceHistory {
            motion_uv: 0.125,
            current_jitter_uv: 0.375 / WIDTH as f32,
            previous_jitter_uv: -0.25 / WIDTH as f32,
            taa_grid,
            ..Default::default()
        };
        let (actual, current_raster_u) =
            fixture.render_with_history(direction, 1.6, 1.3, None, history);
        let expected = current_raster_u - history.current_jitter_uv - history.motion_uv
            + if taa_grid {
                0.0
            } else {
                history.previous_jitter_uv
            };
        assert!(
            actual[1] > 0.0,
            "valid source history was rejected: {actual:?}"
        );
        assert!(
            (actual[0] / actual[1] - expected).abs() * (WIDTH as f32) < 0.08,
            "source moved to the wrong grid (taa={taa_grid}): {actual:?}, expected u={expected}"
        );
        for unavailable in [
            SourceHistory {
                depth_override: Some(0.4),
                ..history
            },
            SourceHistory {
                source_valid: false,
                ..history
            },
            SourceHistory {
                motion_valid: false,
                ..history
            },
        ] {
            let (actual, _) = fixture.render_with_history(direction, 1.6, 1.3, None, unavailable);
            #[expect(
                clippy::float_cmp,
                reason = "unavailable or occluded history writes the exact black-environment sentinel"
            )]
            {
                assert_eq!(
                    actual,
                    [0.0, 0.0, 0.0, 1.0],
                    "a missing or occluded source must use the black environment"
                );
            }
        }
    }
}

#[test]
fn ssgi_raw_rejects_occluded_bilinear_taps_and_renormalizes_edges() {
    let fixture = RawFixture::new();
    let direction = glam::Vec3::new((41.25 - 16.5) / 32.0, 0.0, -0.6);

    // The ray's old radiance lies between two differently colored columns.
    // Only one column was visible in the previous frame. Its color must be
    // recovered exactly, without contribution from the occluding column or
    // darkening from its discarded interpolation weight.
    for taa_grid in [false, true] {
        for previous_jitter_pixels in [-0.75, -0.25, 0.25, 0.75] {
            let history = SourceHistory {
                motion_uv: 0.125,
                current_jitter_uv: 0.375 / WIDTH as f32,
                previous_jitter_uv: previous_jitter_pixels / WIDTH as f32,
                taa_grid,
                ..Default::default()
            };
            let (unoccluded, current_u) =
                fixture.render_with_history(direction, 1.6, 1.3, None, history);
            let source_u = current_u - history.current_jitter_uv - history.motion_uv
                + if taa_grid {
                    0.0
                } else {
                    history.previous_jitter_uv
                };
            let left = (source_u * WIDTH as f32 - 0.5).floor() as i32;
            let depth_shift = if taa_grid {
                (0.5 + previous_jitter_pixels).floor() as i32
            } else {
                0
            };
            assert!(unoccluded[1] > 0.0);
            for color_column in [left, left + 1] {
                let depth_column = (color_column + depth_shift) as u32;
                let (actual, _) = fixture.render_with_history(
                    direction,
                    1.6,
                    1.3,
                    None,
                    SourceHistory {
                        visible_depth_columns: Some((depth_column, depth_column + 1)),
                        ..history
                    },
                );
                let expected_u = (color_column as f32 + 0.5) / WIDTH as f32;
                assert!(
                    (actual[1] - unoccluded[1]).abs() < 1e-5,
                    "discarding an occluded tap must preserve the visible radiance: {actual:?}"
                );
                assert!(
                    (actual[0] / actual[1] - expected_u).abs() < 1e-5,
                    "occluded footprint contaminated the visible column {color_column} \
                     (taa={taa_grid}, jitter={previous_jitter_pixels}): {actual:?}"
                );
            }
            let (hidden, _) = fixture.render_with_history(
                direction,
                1.6,
                1.3,
                None,
                SourceHistory {
                    visible_depth_columns: Some((0, 0)),
                    ..history
                },
            );
            #[expect(
                clippy::float_cmp,
                reason = "fully occluded history must produce the exact black-environment sentinel"
            )]
            {
                assert_eq!(hidden, [0.0, 0.0, 0.0, 1.0]);
            }
        }
    }

    // Independently identify all four footprint corners using a two-axis
    // radiance ramp. One matching depth texel survives while the other three
    // belong to nearer geometry. Opposite X/Y jitter offsets also ensure the
    // depth gather cannot accidentally exchange rows or source-grid axes.
    for taa_grid in [false, true] {
        for (jitter_pixels, raster_offset) in [
            ([0.25, -0.75], [0, -1]),
            ([-0.75, 0.25], [-1, 0]),
            ([0.75, -0.25], [1, 0]),
            ([-0.25, 0.75], [0, 1]),
        ] {
            let history = SourceHistory {
                motion_uv: 0.125,
                motion_uv_y: -3.0 / HEIGHT as f32,
                current_jitter_uv: 0.375 / WIDTH as f32,
                current_jitter_uv_y: 0.125 / HEIGHT as f32,
                previous_jitter_uv: jitter_pixels[0] / WIDTH as f32,
                previous_jitter_uv_y: jitter_pixels[1] / HEIGHT as f32,
                taa_grid,
                ..Default::default()
            };
            let (unoccluded, hit_u) =
                fixture.render_with_history(direction, 1.6, 1.3, None, history);
            let source_u = hit_u - history.current_jitter_uv - history.motion_uv
                + if taa_grid {
                    0.0
                } else {
                    history.previous_jitter_uv
                };
            let source_v = 0.5 / HEIGHT as f32 - history.current_jitter_uv_y - history.motion_uv_y
                + if taa_grid {
                    0.0
                } else {
                    history.previous_jitter_uv_y
                };
            let left = (source_u * WIDTH as f32 - 0.5).floor() as i32;
            let top = (source_v * HEIGHT as f32 - 0.5).floor() as i32;
            assert!(unoccluded[1] > 0.0);
            for (column, row) in [
                (left, top),
                (left + 1, top),
                (left, top + 1),
                (left + 1, top + 1),
            ] {
                let [dx, dy] = if taa_grid { raster_offset } else { [0, 0] };
                let depth_column = (column + dx) as u32;
                let depth_row = (row + dy) as u32;
                let (actual, _) = fixture.render_with_history(
                    direction,
                    1.6,
                    1.3,
                    None,
                    SourceHistory {
                        visible_depth_columns: Some((depth_column, depth_column + 1)),
                        visible_depth_rows: Some((depth_row, depth_row + 1)),
                        ..history
                    },
                );
                let expected_u = (column as f32 + 0.5) / WIDTH as f32;
                let expected_v = (row as f32 + 0.5) / HEIGHT as f32;
                assert!(
                    (actual[1] - unoccluded[1]).abs() < 1e-5,
                    "single visible history corner lost radiance: {actual:?}"
                );
                assert!(
                    (actual[0] / actual[1] - expected_u).abs() < 1e-5
                        && (actual[2] / actual[1] - expected_v).abs() < 1e-5,
                    "history corner ({column}, {row}) sampled the wrong color \
                     (taa={taa_grid}, jitter={jitter_pixels:?}): {actual:?}, \
                     expected UV ({expected_u}, {expected_v})"
                );
            }
        }
    }

    // Reprojection puts half of the footprint outside the source image while
    // the current ray hit remains well inside it. The sole in-bounds column
    // must retain its radiance at either border of both source grids.
    for taa_grid in [false, true] {
        for (source_pixel, edge_column) in [(0.25, 0), (WIDTH as f32 - 0.25, WIDTH - 1)] {
            let history = SourceHistory {
                taa_grid,
                motion_uv: (41.25 - source_pixel) / WIDTH as f32,
                ..Default::default()
            };
            let (actual, _) = fixture.render_with_history(direction, 1.6, 1.3, None, history);
            let expected_u = (edge_column as f32 + 0.5) / WIDTH as f32;
            assert!(
                actual[1] > 0.0,
                "valid source border was rejected: {actual:?}"
            );
            assert!(
                (actual[0] / actual[1] - expected_u).abs() < 1e-5,
                "source border must normalize the surviving column: {actual:?}"
            );
        }
    }
}

#[test]
fn ssgi_raw_environment_fills_misses_and_blends_only_rejected_history() {
    let fixture = RawFixture::new();
    let direction = glam::Vec3::new((41.25 - 16.5) / 32.0, 0.0, -0.6);
    let history = SourceHistory {
        ambient_light: 2.0,
        ..Default::default()
    };
    let (reference, hit_u) = fixture.render(direction, 1.6, 1.3);
    let (accepted, _) = fixture.render_with_history(direction, 1.6, 1.3, None, history);
    #[expect(
        clippy::float_cmp,
        reason = "accepted history must be unchanged by an unused fallback environment"
    )]
    {
        assert_eq!(
            accepted, reference,
            "fully accepted history must be independent of the fallback environment"
        );
    }

    let (miss, _) = fixture.render_with_history(direction, 1.6, 0.1, None, history);
    #[expect(
        clippy::float_cmp,
        reason = "a ray miss returns the exact authored environment value"
    )]
    {
        assert_eq!(miss, [2.0, 2.0, 2.0, 1.0]);
    }
    let (unavailable, _) = fixture.render_with_history(
        direction,
        1.6,
        1.3,
        None,
        SourceHistory {
            source_valid: false,
            ..history
        },
    );
    for &channel in &unavailable[..3] {
        assert!(
            (channel - reference[1] * 2.0).abs() < 1e-5,
            "a hit without history must use the attenuated environment: {unavailable:?}"
        );
    }

    // Center the edge fade on the analytic ray intersection: half of the
    // available history and half of the environment must survive, with the
    // same geometric attenuation as the two endpoint cases above.
    let hit_v = 0.5 / HEIGHT as f32;
    let edge_distance = ((hit_u - 0.5).abs() * 2.0).max((hit_v - 0.5).abs() * 2.0);
    let (partial, _) = fixture.render_with_history(
        direction,
        1.6,
        1.3,
        None,
        SourceHistory {
            edge_fade: (edge_distance - 0.1, edge_distance + 0.1),
            ..history
        },
    );
    for channel in 0..3 {
        let expected = (reference[channel] + unavailable[channel]) * 0.5;
        assert!(
            (partial[channel] - expected).abs() < 0.005,
            "partial history must blend both radiance sources: {partial:?}, expected {expected}"
        );
    }
}
