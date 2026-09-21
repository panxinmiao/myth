//! Sparse lighting statistics through the production temporal and spatial passes.

use super::*;

#[test]
fn ssgi_sparse_lighting_variance_matches_the_accumulated_signal() {
    const SIZE: u32 = 64;
    const FRAMES: u32 = 100;
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        SIZE * 2,
        SIZE * 2,
        None,
    ))
    .expect("SSGI sparse lighting GPU");
    let device = &gpu.device;
    let bindings = format!(
        "{}\n@group(0) @binding(0) var<uniform> u_render_state: RenderStateUniforms;",
        RenderStateUniforms::wgsl_struct_def("RenderStateUniforms"),
    );
    let global_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[uniform_buffer(0, wgpu::ShaderStages::FRAGMENT)],
    });
    let temporal_layout = create_temporal_layout(device);
    let spatial_layout = create_atrous_layout(device);
    let pipeline = |stage: &str,
                    local: &wgpu::BindGroupLayout,
                    formats: &[wgpu::TextureFormat],
                    step: Option<f64>| {
        let source = ShaderGenerator::generate_shader(
            &format!("entry/features/ssgi/{stage}"),
            &global_shader_options(&bindings),
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SSGI sparse signal production shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&global_layout), Some(local)],
            immediate_size: 0,
        });
        let constants: Vec<_> = step
            .into_iter()
            .map(|step| ("SSGI_ATROUS_STEP_SIZE", step))
            .collect();
        let targets: Vec<_> = formats
            .iter()
            .map(|&format| {
                Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })
            })
            .collect();
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("SSGI sparse signal production pass"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets: &targets,
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let temporal = pipeline(
        "temporal",
        &temporal_layout,
        &[
            SSGI_TEXTURE_FORMAT,
            SSGI_TEXTURE_FORMAT,
            SSGI_MOMENTS_FORMAT,
        ],
        None,
    );
    let spatial: Vec<_> = (0..4)
        .map(|i| {
            pipeline(
                "atrous_blur",
                &spatial_layout,
                &[SSGI_TEXTURE_FORMAT, SSGI_VARIANCE_FORMAT],
                Some(f64::from(1 << i)),
            )
        })
        .collect();
    let texture = |size, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("SSGI sparse signal texture"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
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
    let upload = |target: &wgpu::Texture, pixels: &[[f32; 4]]| {
        let values: Vec<_> = pixels
            .iter()
            .flatten()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        gpu.queue.write_texture(
            target.as_image_copy(),
            bytemuck::cast_slice(&values),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(target.width() * 8),
                rows_per_image: Some(target.height()),
            },
            target.size(),
        );
    };
    let raw = texture(SIZE, SSGI_TEXTURE_FORMAT);
    let normals = texture(SIZE * 2, SSGI_TEXTURE_FORMAT);
    let motion = texture(SIZE * 2, SSGI_TEXTURE_FORMAT);
    let depth = texture(SIZE * 2, wgpu::TextureFormat::Depth32Float);
    let normal_pixels: Vec<_> = (0..SIZE * 2)
        .flat_map(|_| {
            (0..SIZE * 2).map(|x| {
                if x < SIZE * 3 / 2 {
                    [0.5, 0.5, 1.0, 1.0]
                } else {
                    [0.5, 0.5, 0.0, 1.0]
                }
            })
        })
        .collect();
    upload(&normals, &normal_pixels);
    upload(
        &motion,
        &vec![[0.0, 0.0, 0.025, 1.0]; (SIZE * SIZE * 4) as usize],
    );
    let raw_view = raw.create_view(&Default::default());
    let normal_view = normals.create_view(&Default::default());
    let motion_view = motion.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());
    let banks: Vec<_> = (0..2)
        .map(|_| {
            [
                texture(SIZE, SSGI_TEXTURE_FORMAT),
                texture(SIZE, SSGI_TEXTURE_FORMAT),
                texture(SIZE, SSGI_MOMENTS_FORMAT),
            ]
        })
        .collect();
    let bank_views: Vec<_> = banks
        .iter()
        .map(|bank| bank.each_ref().map(|t| t.create_view(&Default::default())))
        .collect();
    let filtered: Vec<_> = (0..4)
        .map(|_| {
            [
                texture(SIZE, SSGI_TEXTURE_FORMAT),
                texture(SIZE, SSGI_VARIANCE_FORMAT),
            ]
        })
        .collect();
    let filtered_views: Vec<_> = filtered
        .iter()
        .map(|bank| bank.each_ref().map(|t| t.create_view(&Default::default())))
        .collect();
    let uniform = |contents| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    };
    let camera = RenderStateUniforms {
        unjittered_projection_inverse: glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1)
            .inverse(),
        prev_unjittered_projection_inverse: glam::Mat4::perspective_infinite_reverse_rh(
            1.0, 1.0, 0.1,
        )
        .inverse(),
        ..Default::default()
    };
    let camera_buffer = uniform(bytemuck::bytes_of(&camera));
    let mut settings = SsgiSettings::default();
    settings.set_quality(myth_resources::ssgi::SsgiQuality::Ultra);
    settings.update_resolution(SIZE * 2, SIZE * 2);
    // An explicit standard-deviation width isolates the variance-domain contract
    // from separately calibrated quality presets.
    settings.set_luma_phi(4.0);
    let params = uniform(bytemuck::bytes_of(&*settings.uniforms.read()));
    let globals = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &global_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: camera_buffer.as_entire_binding(),
        }],
    });
    let point = device.create_sampler(&Default::default());
    let linear = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let temporal_groups: Vec<_> = bank_views
        .iter()
        .map(|history| {
            let textures = [
                (0, &raw_view),
                (1, &history[0]),
                (2, &depth_view),
                (3, &normal_view),
                (4, &history[1]),
                (5, &motion_view),
                (9, &history[2]),
            ];
            let mut entries: Vec<_> = textures
                .iter()
                .map(|&(binding, view)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&linear),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&point),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: params.as_entire_binding(),
                },
            ]);
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &temporal_layout,
                entries: &entries,
            })
        })
        .collect();
    let final_bank = ((FRAMES - 1) & 1) as usize;
    let spatial_groups: Vec<_> = (0..4)
        .map(|i| {
            let (color, variance) = if i == 0 {
                (&bank_views[final_bank][0], &bank_views[final_bank][1])
            } else {
                (&filtered_views[i - 1][0], &filtered_views[i - 1][1])
            };
            let textures = [
                (0, color),
                (1, &depth_view),
                (2, &normal_view),
                (3, variance),
            ];
            let mut entries: Vec<_> = textures
                .iter()
                .map(|&(binding, view)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&linear),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&point),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: params.as_entire_binding(),
                },
            ]);
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &spatial_layout,
                entries: &entries,
            })
        })
        .collect();
    let mut clear = device.create_command_encoder(&Default::default());
    {
        let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.025),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    gpu.queue.submit([clear.finish()]);
    let draw = |encoder: &mut wgpu::CommandEncoder,
                pipeline: &wgpu::RenderPipeline,
                local: &wgpu::BindGroup,
                outputs: &[wgpu::TextureView]| {
        let attachments: Vec<_> = outputs
            .iter()
            .map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &attachments,
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &globals, &[]);
        pass.set_bind_group(1, local, &[]);
        pass.draw(0..3, 0..1);
    };
    let mut rng = 0x836e_918du32;
    for frame in 0..FRAMES {
        let mut pixels = vec![[0.0, 0.0, 0.0, 1.0]; (SIZE * SIZE) as usize];
        for by in 0..SIZE / 2 {
            for bx in 0..SIZE * 3 / 8 {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                let x = bx * 2 + (rng & 1);
                let y = by * 2 + ((rng >> 1) & 1);
                pixels[(y * SIZE + x) as usize] = [8.0, 8.0, 8.0, 1.0];
            }
        }
        for y in 0..SIZE {
            for x in SIZE * 3 / 4..SIZE {
                pixels[(y * SIZE + x) as usize] = [6.0, 6.0, 6.0, 1.0];
            }
        }
        upload(&raw, &pixels);
        settings.set_frame_index(frame);
        settings.set_history_flags(u32::from(frame > 0));
        gpu.queue
            .write_buffer(&params, 0, bytemuck::bytes_of(&*settings.uniforms.read()));
        let mut encoder = device.create_command_encoder(&Default::default());
        let destination = (frame & 1) as usize;
        draw(
            &mut encoder,
            &temporal,
            &temporal_groups[1 - destination],
            &bank_views[destination],
        );
        gpu.queue.submit([encoder.finish()]);
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    for i in 0..4 {
        draw(
            &mut encoder,
            &spatial[i],
            &spatial_groups[i],
            &filtered_views[i],
        );
    }
    const IMAGE_BYTES: u64 = (SIZE * SIZE * 8) as u64;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: IMAGE_BYTES * 3,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    for (i, texture) in [
        &banks[final_bank][0],
        &banks[final_bank][1],
        &filtered[3][0],
    ]
    .into_iter()
    .enumerate()
    {
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: i as u64 * IMAGE_BYTES,
                    bytes_per_row: Some(SIZE * 8),
                    rows_per_image: Some(SIZE),
                },
            },
            texture.size(),
        );
    }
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
    let value = |image: usize, x: u32, y: u32, channel: usize| {
        let offset = image * IMAGE_BYTES as usize + ((y * SIZE + x) as usize * 4 + channel) * 2;
        half::f16::from_bits(u16::from_le_bytes([mapped[offset], mapped[offset + 1]])).to_f32()
            as f64
    };
    let pixels: Vec<_> = (4..SIZE - 4)
        .flat_map(|y| (4..SIZE * 3 / 4 - 4).map(move |x| (x, y)))
        .collect();
    let statistics = |image: usize, channel: usize| {
        let mean = pixels
            .iter()
            .map(|&(x, y)| value(image, x, y, channel))
            .sum::<f64>()
            / pixels.len() as f64;
        let variance = pixels
            .iter()
            .map(|&(x, y)| (value(image, x, y, channel) - mean).powi(2))
            .sum::<f64>()
            / pixels.len() as f64;
        (mean, variance)
    };
    let (mean, variance) = statistics(0, 0);
    let (estimated, _) = statistics(1, 3);
    let (filtered_mean, filtered_variance) = statistics(2, 0);
    let effective_count = (2.0 - 0.16) / 0.16;
    let expected_variance = 8.0_f64.powi(2) * 0.25 * 0.75 / effective_count;
    eprintln!(
        "SSGI sparse lighting: mean {mean:.5}, variance {variance:.5}, estimate {estimated:.5}, filtered mean {filtered_mean:.5}, variance {filtered_variance:.5}"
    );
    assert!(
        (mean - 2.0).abs() < 0.08,
        "temporal mean must preserve expected incident radiance"
    );
    assert!(
        (variance / expected_variance - 1.0).abs() < 0.2,
        "output must retain the independently predicted Monte Carlo variance"
    );
    assert!(
        (estimated / variance - 1.0).abs() < 0.25,
        "variance must describe the accumulated linear signal, not log-transformed raw samples"
    );
    assert!(
        (filtered_mean - mean).abs() < 0.12,
        "denoising must not hide noise by reducing mean light"
    );
    assert!(
        filtered_variance < variance * 0.4,
        "same-surface stochastic lighting should be spatially denoised"
    );
    for y in 4..SIZE - 4 {
        for x in SIZE * 3 / 4..SIZE {
            assert!(
                (value(2, x, y, 0) - 6.0).abs() < 0.01,
                "opposite-facing surface must not receive the noisy surface's radiance"
            );
        }
    }
}
