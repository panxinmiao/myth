//! Opt-in GPU timestamp A/B for the complete production TAA resolve.
//!
//! Run alone: `cargo test -p myth_render --lib taa_depth_full_pass_gpu_benchmark
//! -- --ignored --nocapture --test-threads=1`. Set `MYTH_TAA_BENCH_4K=1` to also
//! measure 3840x2160. Both variants run in the same binary with identical data;
//! only depth validation is replaced by the frozen fdec82a0 implementation.

use crate::core::gpu::binding_layout::{depth_texture_2d, sampler, texture_2d, uniform_buffer};
use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use wgpu::util::DeviceExt;

const OLD_DEPTH_HELPERS: &str = include_str!("taa_depth_history_reference.wgsl");
const WARMUP_PAIRS: usize = 32;
const SAMPLE_PAIRS: usize = 64;

// Never timed. Prepare the same closest-surface lookup as production fs_main
// and prove that both A/B variants see the intended accept/reject workload.
const ACCEPTANCE_ENTRY: &str = r"
@fragment fn fs_bench_acceptance(in: VertexOutput) -> @location(0) vec4<f32> {
    let dimensions = vec2<i32>(textureDimensions(t_scene_depth));
    let center = vec2<i32>(in.position.xy);
    var closest = center;
    var closest_depth = textureLoad(t_scene_depth, center, 0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let coord = clamp(center + vec2<i32>(x, y), vec2<i32>(0), dimensions - 1);
            let depth = textureLoad(t_scene_depth, coord, 0);
            if (depth > closest_depth) { closest = coord; closest_depth = depth; }
        }
    }
    let motion = textureLoad(t_velocity, closest, 0);
    let uv = (vec2<f32>(closest) + 0.5) / vec2<f32>(dimensions) - motion.xy
        + (u_params.jitter.zw - u_params.jitter.xy) * vec2<f32>(0.5, -0.5);
    let accepted = closest_depth > 0.0 && motion.w > 0.5
        && surface_history_valid(uv, motion.z, dimensions);
    return vec4<f32>(select(0.0, 1.0, accepted), 0.0, 0.0, 1.0);
}
";

fn shader_pair() -> [String; 2] {
    let current = ShaderGenerator::generate_shader(
        "entry/post_process/taa_resolve",
        &ShaderCompilationOptions::default(),
    );
    let begin = current
        .find("// BEGIN TAA DEPTH HISTORY HELPERS")
        .expect("TAA depth block beginning");
    let end = current
        .find("// END TAA DEPTH HISTORY HELPERS")
        .expect("TAA depth block ending");
    let mut previous = current.clone();
    previous.replace_range(begin..end, OLD_DEPTH_HELPERS);
    let executable = |source: &str| -> String {
        source
            .lines()
            .flat_map(|line| line.split("//").next().unwrap().chars())
            .filter(|ch| !ch.is_whitespace())
            .collect()
    };
    assert_ne!(
        executable(&previous),
        executable(&current),
        "A/B benchmark must compare different depth-validation implementations"
    );
    [previous, current]
}

#[test]
fn taa_depth_benchmark_sources_are_distinct_and_valid() {
    for source in shader_pair() {
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
    }
}

const INITIALIZE_INPUTS: &str = r"
{$ include 'core/full_screen_vertex' $}
struct Setup { dimensions: vec2<f32>, orthographic: u32, mixed_history: u32 };
@group(0) @binding(0) var<uniform> setup: Setup;
struct Inputs {
    @location(0) current: vec4<f32>,
    @location(1) history: vec4<f32>,
    @location(2) motion: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};
fn scene_depth(uv: vec2<f32>) -> f32 {
    let distance = 4.0 + 80.0 * uv.y + 12.0 * sin(uv.x * 7.0);
    let safe_distance = max(distance, 1.5);
    return select(0.1 / safe_distance, (120.0 - safe_distance) / 119.9,
        setup.orthographic != 0u);
}
@fragment fn fs_inputs(in: VertexOutput) -> Inputs {
    let pixel = vec2<u32>(in.position.xy);
    let uv = in.position.xy / setup.dimensions;
    let checker = f32(((pixel.x / 17u) + (pixel.y / 19u)) % 2u);
    let hdr = vec3<f32>(0.1 + 9.0 * uv.x, 0.3 + 3.0 * uv.y,
        0.2 + 2.0 * abs(sin(uv.x * 17.0 + uv.y * 9.0))) * (1.0 + checker * 3.0);
    var out: Inputs;
    out.current = vec4<f32>(hdr, 1.0);
    out.history = vec4<f32>(hdr * vec3<f32>(0.93, 1.07, 0.97) + vec3<f32>(0.02), 1.0);
    let motion_pixels = vec2<f32>(0.35 + 0.2 * sin(uv.y * 8.0), -0.25);
    out.motion = vec4<f32>(motion_pixels / setup.dimensions, scene_depth(uv), 1.0);
    out.depth = scene_depth(uv);
    return out;
}
@fragment fn fs_history_depth(in: VertexOutput) -> @builtin(frag_depth) f32 {
    let pixel = vec2<u32>(in.position.xy);
    let uv = in.position.xy / setup.dimensions;
    let depth = scene_depth(uv);
    if (setup.mixed_history == 0u) { return depth; }
    let tile = ((pixel.x / 64u) + (pixel.y / 64u)) % 4u;
    if (tile == 0u) { return 0.0; }
    if (tile == 1u) {
        return select(depth * 0.3, max(0.0, depth - 0.3), setup.orthographic != 0u);
    }
    return depth;
}
";

struct BenchGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    period_ns: f64,
}

impl BenchGpu {
    fn request() -> Option<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })) {
                Ok(adapter) => adapter,
                Err(error) => {
                    eprintln!("SKIP TAA GPU benchmark: no headless adapter: {error}");
                    return None;
                }
            };
        if !adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            eprintln!(
                "SKIP TAA GPU benchmark: {:?} does not support TIMESTAMP_QUERY",
                adapter.get_info()
            );
            return None;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("TAA A/B timestamp device"),
            required_features: wgpu::Features::TIMESTAMP_QUERY,
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .expect("timestamp-capable adapter device");
        let period_ns = f64::from(queue.get_timestamp_period());
        assert!(
            period_ns > 0.0,
            "timestamp feature must report a valid period"
        );
        eprintln!(
            "TAA GPU A/B adapter={:?}; timestamp_period={period_ns}ns; old=fdec82a0; format=Rgba16Float; warmup_pairs={WARMUP_PAIRS}; sample_pairs={SAMPLE_PAIRS}",
            adapter.get_info()
        );
        Some(Self {
            device,
            queue,
            period_ns,
        })
    }
}

struct Scene {
    pipelines: [wgpu::RenderPipeline; 2],
    bindings: wgpu::BindGroup,
    outputs: [wgpu::Texture; 2],
    output_views: [wgpu::TextureView; 2],
    width: u32,
    height: u32,
}

impl Scene {
    fn create(
        gpu: &BenchGpu,
        sources: &[String; 2],
        width: u32,
        height: u32,
        orthographic: bool,
        mixed_history: bool,
    ) -> Self {
        let device = &gpu.device;
        let texture = |label, format, usage| {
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
                usage,
                view_formats: &[],
            })
        };
        let sampled = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT;
        let current = texture(
            "TAA benchmark current",
            wgpu::TextureFormat::Rgba16Float,
            sampled,
        );
        let history = texture(
            "TAA benchmark history",
            wgpu::TextureFormat::Rgba16Float,
            sampled,
        );
        let motion = texture(
            "TAA benchmark motion",
            wgpu::TextureFormat::Rgba16Float,
            sampled,
        );
        let depth = texture(
            "TAA benchmark depth",
            wgpu::TextureFormat::Depth32Float,
            sampled,
        );
        let history_depth = texture(
            "TAA benchmark history depth",
            wgpu::TextureFormat::Depth32Float,
            sampled,
        );
        let views: Vec<_> = [&current, &history, &motion, &depth, &history_depth]
            .into_iter()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()))
            .collect();
        let mut setup_bytes = [0_u8; 16];
        setup_bytes[0..4].copy_from_slice(&(width as f32).to_le_bytes());
        setup_bytes[4..8].copy_from_slice(&(height as f32).to_le_bytes());
        setup_bytes[8..12].copy_from_slice(&u32::from(orthographic).to_le_bytes());
        setup_bytes[12..16].copy_from_slice(&u32::from(mixed_history).to_le_bytes());
        let setup_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("TAA benchmark scene parameters"),
            contents: &setup_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let setup_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TAA benchmark patterned inputs"),
            source: wgpu::ShaderSource::Wgsl(
                ShaderGenerator::generate_custom_shader(
                    "taa_bench_inputs",
                    INITIALIZE_INPUTS,
                    &ShaderCompilationOptions::default(),
                )
                .into(),
            ),
        });
        let color_target = || {
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let setup_pipeline = |entry, colors: &[Option<wgpu::ColorTargetState>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &setup_module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &setup_module,
                    entry_point: Some(entry),
                    targets: colors,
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
        };
        let initialize = setup_pipeline(
            "fs_inputs",
            &[color_target(), color_target(), color_target()],
        );
        let initialize_history = setup_pipeline("fs_history_depth", &[]);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for (pipeline, colors, depth_view) in [
            (&initialize, &views[..3], &views[3]),
            (&initialize_history, &views[..0], &views[4]),
        ] {
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("TAA benchmark setup"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: setup_buffer.as_entire_binding(),
                }],
            });
            let colors: Vec<_> = colors
                .iter()
                .map(|view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })
                })
                .collect();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TAA benchmark input generation; excluded from timing"),
                color_attachments: &colors,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        let projection = if orthographic {
            glam::Mat4::orthographic_rh(-40.0, 40.0, -25.0, 25.0, 120.0, 0.1)
        } else {
            glam::Mat4::perspective_infinite_reverse_rh(0.95, width as f32 / height as f32, 0.1)
        };
        let view = glam::Mat4::look_at_rh(
            glam::Vec3::new(8.0, 3.0, 12.0),
            glam::Vec3::ZERO,
            glam::Vec3::Y,
        );
        let mut params = vec![
            0.9_f32,
            0.1,
            0.0,
            0.0,
            0.5 / width as f32,
            -0.3 / height as f32,
            -0.25 / width as f32,
            0.6 / height as f32,
        ];
        params.extend((projection * view).inverse().to_cols_array());
        params.extend(glam::Mat4::IDENTITY.to_cols_array());
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("TAA benchmark production uniforms"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let sample_type = wgpu::TextureSampleType::Float { filterable: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("TAA benchmark production layout"),
            entries: &[
                texture_2d(0, fragment, sample_type),
                texture_2d(1, fragment, sample_type),
                texture_2d(2, fragment, sample_type),
                depth_texture_2d(3, fragment),
                depth_texture_2d(4, fragment),
                sampler(5, fragment, wgpu::SamplerBindingType::Filtering),
                sampler(6, fragment, wgpu::SamplerBindingType::NonFiltering),
                uniform_buffer(7, fragment),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("TAA A/B layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = sources.each_ref().map(|source| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("TAA full-pass A/B source"),
                source: wgpu::ShaderSource::Wgsl(source.clone().into()),
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("TAA full fs_main A/B"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    targets: &[color_target()],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        });
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest = device.create_sampler(&wgpu::SamplerDescriptor::default());
        let mut entries: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(i, view)| wgpu::BindGroupEntry {
                binding: i as u32,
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
                resource: parameters.as_entire_binding(),
            },
        ]);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TAA benchmark inputs"),
            layout: &layout,
            entries: &entries,
        });
        let outputs = ["TAA old output", "TAA new output"].map(|label| {
            texture(
                label,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            )
        });
        let output_views = outputs
            .each_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
        Self {
            pipelines,
            bindings,
            outputs,
            output_views,
            width,
            height,
        }
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        variant: usize,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(if variant == 0 {
                "TAA old complete pass"
            } else {
                "TAA new complete pass"
            }),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.output_views[variant],
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: timestamps,
            ..Default::default()
        });
        pass.set_pipeline(&self.pipelines[variant]);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.draw(0..3, 0..1);
    }

    fn measure(&self, gpu: &BenchGpu) -> [Vec<f64>; 2] {
        let mut warmup = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for pair in 0..WARMUP_PAIRS {
            for variant in [pair % 2, 1 - pair % 2] {
                self.encode(&mut warmup, variant, None);
            }
        }
        gpu.queue.submit([warmup.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let query_count = (SAMPLE_PAIRS * 4) as u32;
        let query = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("TAA GPU timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: query_count,
        });
        let buffer_size = u64::from(query_count) * 8;
        let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TAA timestamp resolve"),
            size: buffer_size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TAA timestamp readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut variants = Vec::new();
        for pair in 0..SAMPLE_PAIRS {
            for variant in [pair % 2, 1 - pair % 2] {
                let index = (variants.len() * 2) as u32;
                self.encode(
                    &mut encoder,
                    variant,
                    Some(wgpu::RenderPassTimestampWrites {
                        query_set: &query,
                        beginning_of_pass_write_index: Some(index),
                        end_of_pass_write_index: Some(index + 1),
                    }),
                );
                variants.push(variant);
            }
        }
        encoder.resolve_query_set(&query, 0..query_count, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, buffer_size);
        gpu.queue.submit([encoder.finish()]);
        let bytes = map_readback(gpu, &readback);
        let ticks: &[u64] = bytemuck::cast_slice(&bytes);
        let mut samples = [Vec::new(), Vec::new()];
        for (interval, variant) in ticks.chunks_exact(2).zip(variants) {
            assert!(
                interval[1] > interval[0],
                "GPU timestamp sample must be positive"
            );
            samples[variant].push((interval[1] - interval[0]) as f64 * gpu.period_ns / 1_000_000.0);
        }
        samples
    }

    fn read_outputs(&self, gpu: &BenchGpu) -> Vec<u8> {
        let row_bytes = (self.width * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let image_bytes = u64::from(row_bytes) * u64::from(self.height);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TAA A/B output check; excluded from timing"),
            size: image_bytes * 2,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for (i, output) in self.outputs.iter().enumerate() {
            encoder.copy_texture_to_buffer(
                output.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: i as u64 * image_bytes,
                        bytes_per_row: Some(row_bytes),
                        rows_per_image: Some(self.height),
                    },
                },
                output.size(),
            );
        }
        gpu.queue.submit([encoder.finish()]);
        map_readback(gpu, &buffer)
    }

    fn verify_outputs(&self, gpu: &BenchGpu) -> f32 {
        let row_bytes = (self.width * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let image_bytes = u64::from(row_bytes) * u64::from(self.height);
        let bytes = self.read_outputs(gpu);
        let (old, new) = bytes.split_at(image_bytes as usize);
        let mut max_error = 0.0_f32;
        for (old_row, new_row) in old
            .chunks_exact(row_bytes as usize)
            .zip(new.chunks_exact(row_bytes as usize))
        {
            for (a, b) in old_row[..(self.width * 8) as usize]
                .chunks_exact(2)
                .zip(new_row.chunks_exact(2))
            {
                let a = half::f16::from_bits(u16::from_le_bytes([a[0], a[1]])).to_f32();
                let b = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
                assert!(a.is_finite() && b.is_finite());
                let error = (a - b).abs();
                max_error = max_error.max(error);
                assert!(
                    error <= 0.002 * a.abs().max(b.abs()).max(1.0),
                    "TAA benchmark output mismatch {a} vs {b}"
                );
            }
        }
        max_error
    }

    fn verify_acceptance(&self, gpu: &BenchGpu, sources: &[String; 2], mixed: bool) -> f64 {
        let bind_layout = self.pipelines[0].get_bind_group_layout(0);
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("TAA acceptance diagnostic layout"),
                bind_group_layouts: &[Some(&bind_layout)],
                immediate_size: 0,
            });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for (variant, source) in sources.iter().enumerate() {
            let module = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("TAA acceptance diagnostic; never timed"),
                    source: wgpu::ShaderSource::Wgsl(
                        format!("{source}\n{ACCEPTANCE_ENTRY}").into(),
                    ),
                });
            let pipeline = gpu
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("TAA acceptance mask; never timed"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_bench_acceptance"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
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
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TAA acceptance mask verification"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.output_views[variant],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        let bytes = self.read_outputs(gpu);
        let (old, new) = bytes.split_at(bytes.len() / 2);
        assert!(old == new, "benchmark helper acceptance mask changed");
        let row_bytes = (self.width * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let accepted: usize = old
            .chunks_exact(row_bytes as usize)
            .map(|row| {
                row[..self.width as usize * 8]
                    .chunks_exact(8)
                    .filter(|pixel| pixel[0] != 0 || pixel[1] != 0)
                    .count()
            })
            .sum();
        let ratio = accepted as f64 / f64::from(self.width * self.height);
        if mixed {
            assert!(
                (0.25..0.75).contains(&ratio),
                "mixed fixture accepted {ratio:.3}"
            );
        } else {
            assert!(ratio > 0.9, "accepting fixture accepted only {ratio:.3}");
        }
        ratio
    }
}

fn map_readback(gpu: &BenchGpu, buffer: &wgpu::Buffer) -> Vec<u8> {
    let (sender, receiver) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    receiver.recv().unwrap().unwrap();
    let data = buffer.slice(..).get_mapped_range().to_vec();
    buffer.unmap();
    data
}

fn summarize(samples: &mut [f64]) -> (f64, String) {
    samples.sort_by(f64::total_cmp);
    let median = (samples[samples.len() / 2 - 1] + samples[samples.len() / 2]) * 0.5;
    (
        median,
        format!(
            "median={median:.4}ms min={:.4} p10={:.4} p90={:.4} max={:.4}",
            samples[0],
            samples[samples.len() / 10],
            samples[samples.len() * 9 / 10],
            samples[samples.len() - 1]
        ),
    )
}

#[test]
#[ignore = "GPU timestamp benchmark: run alone with --ignored --nocapture --test-threads=1"]
fn taa_depth_full_pass_gpu_benchmark() {
    let Some(gpu) = BenchGpu::request() else {
        return;
    };
    let sources = shader_pair();
    let mut extents = vec![(1920, 1080)];
    if std::env::var_os("MYTH_TAA_BENCH_4K").is_some() {
        extents.push((3840, 2160));
    }
    for (width, height) in extents {
        for orthographic in [false, true] {
            for mixed_history in [false, true] {
                let scene =
                    Scene::create(&gpu, &sources, width, height, orthographic, mixed_history);
                let mut samples = scene.measure(&gpu);
                let max_error = scene.verify_outputs(&gpu);
                let acceptance = scene.verify_acceptance(&gpu, &sources, mixed_history);
                // Entries have matching pair indices even for BA ordering.
                // Compare close-in-time samples before sorting either series.
                let mut paired: Vec<_> = samples[0]
                    .iter()
                    .zip(&samples[1])
                    .map(|(old, new)| (new / old - 1.0) * 100.0)
                    .collect();
                paired.sort_by(f64::total_cmp);
                let paired_median = (paired[paired.len() / 2 - 1] + paired[paired.len() / 2]) * 0.5;
                let (old, old_summary) = summarize(&mut samples[0]);
                let (new, new_summary) = summarize(&mut samples[1]);
                eprintln!(
                    "TAA_GPU_AB {width}x{height} projection={} history={} old[{old_summary}] new[{new_summary}] change={:+.2}% paired_change[median={paired_median:+.2}% p10={:+.2}% p90={:+.2}%] acceptance={:.2}% max_output_error={max_error}",
                    if orthographic {
                        "orthographic"
                    } else {
                        "perspective"
                    },
                    if mixed_history {
                        "mixed-accept-reject"
                    } else {
                        "accept"
                    },
                    (new / old - 1.0) * 100.0,
                    paired[paired.len() / 10],
                    paired[paired.len() * 9 / 10],
                    acceptance * 100.0
                );
            }
        }
    }
}
