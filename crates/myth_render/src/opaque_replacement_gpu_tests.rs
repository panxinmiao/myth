// Included in renderer::tests to reuse its real headless rendering helpers.
mod opaque_replacement_contract {
    use super::*;
    use crate::graph::core::{AssetTextureRead, PrepareContext, RenderTargetOps, TextureNodeId};
    use crate::{OpaqueDrawIdentity, OpaqueDrawReplacementCohort, OpaqueDrawReplacementId};
    use std::sync::Mutex;

    #[derive(Default)]
    struct State {
        pool: Option<wgpu::Texture>,
        pipeline: Option<wgpu::RenderPipeline>,
        binding: Option<wgpu::BindGroup>,
        source_view: u64,
        copies: u32,
        encoded: u32,
        confirmed: u32,
        rejected: u32,
    }
    struct Paint<'a> {
        state: &'a Mutex<State>,
        source: AssetTextureRead,
        color: TextureNodeId,
        depth: TextureNodeId,
        ticket: OpaqueDrawReplacementId,
        confirm: bool,
        ready: bool,
    }
    impl<'a> PassNode<'a> for Paint<'a> {
        fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
            let Some(view) = ctx.views.try_get_tracked_texture_view(self.source.node()) else {
                return;
            };
            let desc = self.source.desc();
            if !desc.usage.contains(wgpu::TextureUsages::COPY_SRC) {
                return;
            }
            let mut state = self.state.lock().unwrap();
            state.source_view = view.id();
            if state.pool.is_none() {
                let pool = ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("replacement contract pooled array"),
                    size: desc.size,
                    mip_level_count: desc.mip_level_count,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: desc.format,
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let pool_view = pool.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                });
                let layout =
                    ctx.device
                        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                            label: Some("replacement contract array layout"),
                            entries: &[wgpu::BindGroupLayoutEntry {
                                binding: 0,
                                visibility: wgpu::ShaderStages::FRAGMENT,
                                ty: wgpu::BindingType::Texture {
                                    sample_type: wgpu::TextureSampleType::Float {
                                        filterable: false,
                                    },
                                    view_dimension: wgpu::TextureViewDimension::D2Array,
                                    multisampled: false,
                                },
                                count: None,
                            }],
                        });
                let binding = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("replacement contract array binding"),
                    layout: &layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&pool_view),
                    }],
                });
                let shader = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("replacement contract paint"),
                        source: wgpu::ShaderSource::Wgsl(
                            r#"
@group(0) @binding(0) var image:texture_2d_array<f32>;
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {
    let points=array<vec2<f32>,3>(vec2<f32>(-1.,-1.),vec2<f32>(3.,-1.),vec2<f32>(-1.,3.));
    return vec4<f32>(points[i],0.,1.);
}
@fragment fn fs()->@location(0) vec4<f32> {
    return textureLoad(image,vec2<i32>(0,0),0,2);
}
"#
                            .into(),
                        ),
                    });
                let pipeline_layout =
                    ctx.device
                        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("replacement contract pipeline layout"),
                            bind_group_layouts: &[Some(&layout)],
                            immediate_size: 0,
                        });
                let pipeline = ctx
                    .device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("replacement contract pipeline"),
                        layout: Some(&pipeline_layout),
                        vertex: wgpu::VertexState {
                            module: &shader,
                            entry_point: Some("vs"),
                            compilation_options: Default::default(),
                            buffers: &[],
                        },
                        primitive: wgpu::PrimitiveState {
                            cull_mode: None,
                            ..Default::default()
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: ctx.views.get_texture(self.depth).format(),
                            depth_write_enabled: Some(false),
                            depth_compare: Some(wgpu::CompareFunction::Always),
                            stencil: Default::default(),
                            bias: Default::default(),
                        }),
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &shader,
                            entry_point: Some("fs"),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: crate::HDR_TEXTURE_FORMAT,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    });
                state.pool = Some(pool);
                state.binding = Some(binding);
                state.pipeline = Some(pipeline);
            }
            self.ready = true;
        }
        fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
            let mut state = self.state.lock().unwrap();
            if !self.ready || !ctx.can_encode_opaque_replacement(self.ticket) {
                state.rejected += 1;
                return;
            }
            let source = ctx.get_texture(self.source.node());
            let pool = state.pool.as_ref().unwrap();
            for mip in 0..self.source.mip_count() {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: source,
                        mip_level: mip,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: pool,
                        mip_level: mip,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: (source.width() >> mip).max(1),
                        height: (source.height() >> mip).max(1),
                        depth_or_array_layers: 1,
                    },
                );
            }
            let attachments = [ctx.get_color_attachment(self.color, RenderTargetOps::Load, None)];
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("replacement contract actual paint"),
                    color_attachments: &attachments,
                    depth_stencil_attachment: ctx.get_depth_stencil_attachment(self.depth, 0.),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(state.pipeline.as_ref().unwrap());
                pass.set_bind_group(0, state.binding.as_ref().unwrap(), &[]);
                pass.draw(0..3, 0..1);
            }
            state.copies += self.source.mip_count();
            state.encoded += 1;
            if self.confirm {
                assert!(ctx.confirm_opaque_replacement(self.ticket));
                assert!(!ctx.can_encode_opaque_replacement(self.ticket));
                state.confirmed += 1;
            }
        }
    }
    fn pixel(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
        pixels[(y * 128 + x) * 4..(y * 128 + x) * 4 + 4]
            .try_into()
            .unwrap()
    }
    fn red(pixel: [u8; 4]) {
        assert!(
            pixel[0] > pixel[2].saturating_add(20),
            "expected ordinary red: {pixel:?}"
        );
    }
    fn blue(pixel: [u8; 4]) {
        assert!(
            pixel[2] > pixel[0].saturating_add(20),
            "expected copied mip blue: {pixel:?}"
        );
    }

    #[derive(Default)]
    struct DepthState {
        buffer: Option<wgpu::Buffer>,
        pipeline: Option<wgpu::RenderPipeline>,
        binding: Option<wgpu::BindGroup>,
        encoded: u32,
        rejected: u32,
    }
    impl DepthState {
        fn ensure_buffer(&mut self, device: &wgpu::Device) {
            self.buffer.get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("actual pre/post replacement depth readback"),
                    size: 2 * 128 * 512,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            });
        }
    }
    fn copy_center_depth(
        state: &DepthState,
        depth: TextureNodeId,
        offset: u64,
        ctx: &ExecuteContext,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let texture = ctx.get_texture(depth);
        assert_eq!(texture.format(), wgpu::TextureFormat::Depth32Float);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: state.buffer.as_ref().unwrap(),
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(512),
                    rows_per_image: Some(128),
                },
            },
            wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
        );
    }
    struct DepthPaint<'a> {
        state: &'a Mutex<DepthState>,
        source: AssetTextureRead,
        color: TextureNodeId,
        depth: TextureNodeId,
        ticket: OpaqueDrawReplacementId,
        encode: bool,
        ready: bool,
    }
    impl<'a> PassNode<'a> for DepthPaint<'a> {
        fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
            let mut state = self.state.lock().unwrap();
            state.ensure_buffer(ctx.device);
            let Some(view) = ctx.views.try_get_tracked_texture_view(self.source.node()) else {
                return;
            };
            let layout = ctx
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("depth replacement texture layout"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    }],
                });
            state.binding = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("depth replacement exact texture"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                }],
            }));
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("depth ownership mismatched geometry"),
                    source: wgpu::ShaderSource::Wgsl(
                        r#"
@group(0) @binding(0) var image:texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {
 let p=array<vec2<f32>,3>(vec2<f32>(-1.,-1.),vec2<f32>(3.,-1.),vec2<f32>(-1.,3.));
 return vec4<f32>(p[i],0.01,1.);
}
@fragment fn fs()->@location(0) vec4<f32> {return textureLoad(image,vec2<i32>(0),0);}
"#
                        .into(),
                    ),
                });
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("depth replacement layout"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            state.pipeline = Some(ctx.device.create_render_pipeline(
                &wgpu::RenderPipelineDescriptor {
                    label: Some("actual replacement GreaterEqual depth writer"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState {
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: crate::HDR_TEXTURE_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            ));
            self.ready = true;
        }
        fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
            let mut state = self.state.lock().unwrap();
            copy_center_depth(&state, self.depth, 0, ctx, encoder);
            if !self.ready || !self.encode || !ctx.can_encode_opaque_replacement(self.ticket) {
                state.rejected += 1;
                return;
            }
            let attachments = [ctx.get_color_attachment(self.color, RenderTargetOps::Load, None)];
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("source geometry owns its depth"),
                    color_attachments: &attachments,
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: ctx.get_texture_view(self.depth),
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
                pass.set_pipeline(state.pipeline.as_ref().unwrap());
                pass.set_bind_group(0, state.binding.as_ref().unwrap(), &[]);
                pass.draw(0..3, 0..1);
            }
            assert!(ctx.confirm_opaque_replacement(self.ticket));
            state.encoded += 1;
        }
    }
    struct ObserveDepth<'a> {
        state: &'a Mutex<DepthState>,
        depth: TextureNodeId,
    }
    impl<'a> PassNode<'a> for ObserveDepth<'a> {
        fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
            self.state.lock().unwrap().ensure_buffer(ctx.device);
        }
        fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
            copy_center_depth(
                &self.state.lock().unwrap(),
                self.depth,
                128 * 512,
                ctx,
                encoder,
            );
        }
    }
    #[derive(Clone, Copy)]
    enum FrameMutation {
        None,
        RemoveReplacementTexture,
        RemoveNativeGeometry,
    }

    #[allow(clippy::too_many_arguments)]
    fn depth_frame(
        renderer: &mut Renderer,
        state: &Mutex<DepthState>,
        scene: &mut Scene,
        assets: &AssetServer,
        source: TextureHandle,
        draw: Option<OpaqueDrawIdentity>,
        encode: bool,
        depth_requirement: crate::graph::core::HookDepthRequirement,
        mutation: FrameMutation,
        camera: RenderCamera,
    ) -> (Vec<u8>, f32, f32) {
        let scene_id = scene.id();
        let composer = renderer
            .begin_frame(scene, camera, assets, FrameTime::default())
            .unwrap();
        let composer = if let Some(draw) = draw {
            let cohort = OpaqueDrawReplacementCohort::new(scene_id, vec![draw])
                .unwrap()
                .with_depth_only_ownership();
            let ticket = cohort.id();
            composer
                .with_opaque_draw_replacement(cohort)
                .add_custom_pass_with_depth(
                    HookStage::BeforeOpaque,
                    depth_requirement,
                    move |graph, bb| {
                        let source_read = graph
                            .import_texture_asset("depth replacement exact source", assets, source)
                            .unwrap();
                        let (color, depth) =
                            graph.add_pass("Depth_Ownership_Replacement", |builder| {
                                builder.read_texture(source_read.node());
                                let color = builder
                                    .mutate_texture(bb.scene_color.unwrap(), "Owned_Depth_Color");
                                let depth = builder.mutate_texture(
                                    bb.scene_depth.unwrap(),
                                    "Owned_Depth_Geometry",
                                );
                                (
                                    DepthPaint {
                                        state,
                                        source: source_read,
                                        color,
                                        depth,
                                        ticket,
                                        encode,
                                        ready: false,
                                    },
                                    (color, depth),
                                )
                            });
                        match mutation {
                            FrameMutation::RemoveReplacementTexture => {
                                assets.textures.remove(source);
                            }
                            FrameMutation::RemoveNativeGeometry => {
                                // The current view already owns this geometry. The
                                // next publication will see the missing registration.
                                assert!(assets.geometries.remove(draw.geometry).is_some());
                            }
                            FrameMutation::None => {}
                        }
                        GraphBlackboard {
                            scene_color: Some(color),
                            scene_depth: Some(depth),
                            ..bb
                        }
                    },
                )
        } else {
            composer
        };
        composer
            .add_custom_pass(HookStage::BeforeTransparent, |graph, bb| {
                graph.add_pass("Observe_Actual_Replacement_Depth", |builder| {
                    let depth = builder.read_texture(bb.scene_depth.unwrap());
                    builder.mark_side_effect();
                    (ObserveDepth { state, depth }, ())
                });
                bb
            })
            .render();
        let pixels = renderer.readback_pixels().unwrap();
        let state = state.lock().unwrap();
        let buffer = state.buffer.as_ref().unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        renderer
            .device()
            .unwrap()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = buffer.slice(..).get_mapped_range();
        let center = 64 * 512 + 64 * 4;
        let pre = f32::from_le_bytes(mapped[center..center + 4].try_into().unwrap());
        let center = center + 128 * 512;
        let post = f32::from_le_bytes(mapped[center..center + 4].try_into().unwrap());
        drop(mapped);
        buffer.unmap();
        (pixels, pre, post)
    }

    #[test]
    fn depth_only_replacement_owns_depth_and_replays_native_fallback() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let image = assets.images.add(Image::new(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![8, 32, 224, 255]),
        ));
        let mut texture = Texture::new_2d(Some("depth replacement blue"), image);
        texture.color_space = ColorSpace::Linear;
        let texture = assets.textures.add(texture);
        let mut scene = Scene::new();
        let target = scene.spawn_box(
            1.,
            1.,
            1.,
            UnlitMaterial::new(Vec4::new(1., 0., 0., 1.)),
            &assets,
        );
        let mesh = scene.mesh(target).unwrap();
        let exact = OpaqueDrawIdentity {
            node: target,
            geometry: mesh.geometry,
            material: mesh.material,
        };
        let state = Mutex::new(DepthState::default());
        let (baseline, _, native_depth) = depth_frame(
            &mut renderer,
            &state,
            &mut scene,
            &assets,
            texture,
            None,
            false,
            crate::graph::core::HookDepthRequirement::OutputGrid,
            FrameMutation::None,
            make_camera(),
        );
        red(pixel(&baseline, 64, 64));
        assert!(
            native_depth > 0.01,
            "fixture original depth must reject the source quad: {native_depth}"
        );
        let (replacement, pre, post) = depth_frame(
            &mut renderer,
            &state,
            &mut scene,
            &assets,
            texture,
            Some(exact),
            true,
            crate::graph::core::HookDepthRequirement::OutputGrid,
            FrameMutation::None,
            make_camera(),
        );
        blue(pixel(&replacement, 64, 64));
        assert_eq!(
            pre.to_bits(),
            0.0f32.to_bits(),
            "native cohort was still in prepass"
        );
        assert_eq!(
            post.to_bits(),
            0.01f32.to_bits(),
            "final scene depth must come from actual source rasterization"
        );
        let (fallback, pre, post) = depth_frame(
            &mut renderer,
            &state,
            &mut scene,
            &assets,
            texture,
            Some(exact),
            false,
            crate::graph::core::HookDepthRequirement::OutputGrid,
            FrameMutation::None,
            make_camera(),
        );
        assert_eq!(
            fallback, baseline,
            "no confirmation must restore all ordinary color pixels"
        );
        assert_eq!(pre.to_bits(), 0.0f32.to_bits());
        assert_eq!(
            post.to_bits(),
            native_depth.to_bits(),
            "late native depth replay lost original coverage"
        );
        scene.ssao.set_enabled(true);
        let (normal, pre, _) = depth_frame(
            &mut renderer,
            &state,
            &mut scene,
            &assets,
            texture,
            Some(exact),
            true,
            crate::graph::core::HookDepthRequirement::OutputGrid,
            FrameMutation::None,
            make_camera(),
        );
        red(pixel(&normal, 64, 64));
        assert_eq!(
            pre.to_bits(),
            native_depth.to_bits(),
            "normal output requires original prepass"
        );
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .graph_storage
                .resources
                .iter()
                .any(|r| r.name == "Scene_Normals")
        );
        scene.ssao.set_enabled(false);
        let (velocity, pre, _) = depth_frame(
            &mut renderer,
            &state,
            &mut scene,
            &assets,
            texture,
            Some(exact),
            true,
            crate::graph::core::HookDepthRequirement::OutputGrid,
            FrameMutation::None,
            make_taa_camera(),
        );
        red(pixel(&velocity, 64, 64));
        assert!(pre > 0.01, "velocity output requires original prepass");
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .graph_storage
                .resources
                .iter()
                .any(|r| r.name == "Velocity_Buffer")
        );
        let mut auxiliary = Scene::new();
        auxiliary.ssss.set_enabled(true);
        let node = auxiliary.spawn_box(
            1.,
            1.,
            1.,
            PhysicalMaterial::new(Vec4::new(1., 0., 0., 1.)).with_emissive(Vec3::X, 1.),
            &assets,
        );
        let mesh = auxiliary.mesh(node).unwrap();
        let draw = OpaqueDrawIdentity {
            node,
            geometry: mesh.geometry,
            material: mesh.material,
        };
        let (mrt, pre, _) = depth_frame(
            &mut renderer,
            &state,
            &mut auxiliary,
            &assets,
            texture,
            Some(draw),
            true,
            crate::graph::core::HookDepthRequirement::OutputGrid,
            FrameMutation::None,
            make_camera(),
        );
        red(pixel(&mrt, 64, 64));
        assert!(pre > 0.01);
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .graph_storage
                .resources
                .iter()
                .any(|r| r.name == "Specular_MRT")
        );
        let mut gpu = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Required);
        let gpu_state = Mutex::new(DepthState::default());
        let (gpu_pixels, pre, _) = depth_frame(
            &mut gpu,
            &gpu_state,
            &mut scene,
            &assets,
            texture,
            Some(exact),
            true,
            crate::graph::core::HookDepthRequirement::OutputGrid,
            FrameMutation::None,
            make_camera(),
        );
        red(pixel(&gpu_pixels, 64, 64));
        assert!(pre > 0.01);
        assert!(
            gpu.latest_rdg_diagnostics()
                .unwrap()
                .scene_submission_family(RdgSceneSubmissionFamily::MainPrepass)
                .live_gpu_submissions()
                > 0
        );
        assert_eq!(gpu_state.lock().unwrap().encoded, 0);
        let mut gpu_reference = None;
        for depth_mode in [
            crate::OpaqueDepthMode::Auto,
            crate::OpaqueDepthMode::ForcePrepass,
            crate::OpaqueDepthMode::Auto,
        ] {
            let mut settings = gpu.settings().clone();
            settings.opaque_depth = depth_mode;
            gpu.update_settings(settings);
            let (pixels, _, depth) = depth_frame(
                &mut gpu,
                &gpu_state,
                &mut scene,
                &assets,
                texture,
                None,
                false,
                crate::graph::core::HookDepthRequirement::OpaqueDepthAttachment,
                FrameMutation::None,
                make_camera(),
            );
            let prepass = depth_mode == crate::OpaqueDepthMode::ForcePrepass;
            assert_eq!(
                execution_contains_pass(gpu.context.as_ref().unwrap(), "Pre_Pass"),
                prepass
            );
            let diagnostics = gpu.latest_rdg_diagnostics().unwrap();
            assert!(diagnostics.queue_submitted());
            // This fixture has only an opaque GPU submission and its optional
            // prepass; MainPrepass is the shared diagnostics family for both.
            assert_eq!(
                diagnostics
                    .scene_submission_family(RdgSceneSubmissionFamily::MainPrepass)
                    .live_gpu_submissions(),
                1 + u32::from(prepass)
            );
            red(pixel(&pixels, 64, 64));
            assert!(depth > 0.01);
            if let Some((reference_pixels, reference_depth)) = &gpu_reference {
                assert_eq!(&pixels, reference_pixels);
                assert_eq!(depth.to_bits(), *reference_depth);
            } else {
                gpu_reference = Some((pixels, depth.to_bits()));
            }
        }
        let (missing, pre, post) = depth_frame(
            &mut renderer,
            &state,
            &mut scene,
            &assets,
            texture,
            Some(exact),
            true,
            crate::graph::core::HookDepthRequirement::OutputGrid,
            FrameMutation::RemoveReplacementTexture,
            make_camera(),
        );
        assert_eq!(
            missing, baseline,
            "unready exact source must restore all ordinary color pixels"
        );
        assert_eq!(pre.to_bits(), 0.0f32.to_bits());
        assert_eq!(post.to_bits(), native_depth.to_bits());
        assert_eq!(state.lock().unwrap().encoded, 1);
        assert!(scene.node(target).unwrap().visible);
        assert_eq!(scene.mesh(target).unwrap().geometry, exact.geometry);
        assert_eq!(scene.mesh(target).unwrap().material, exact.material);
        eprintln!(
            "OPAQUE_DEPTH_OWNERSHIP_CONTRACT encoded=1 native_depth={native_depth} replacement_depth=0.01 no_confirm_exact=true unready_exact=true normal_velocity_mrt_gpu_native=true"
        );
    }

    #[test]
    fn coplanar_opaque_colors_keep_prefilled_order_when_depth_modes_switch() {
        use crate::settings::OpaqueDepthMode::{Auto, ForcePrepass};
        use myth_resources::{Geometry, Material, mesh::Mesh};

        for default_first in [true, false] {
            let mut renderer =
                init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let assets = AssetServer::new();
            let geometry = assets.geometries.add(Geometry::new_box(0.9, 1.4, 0.1));
            let blue_material = Material::new_unlit(Vec4::new(0., 0., 1., 1.));
            blue_material
                .as_unlit()
                .unwrap()
                .pipeline_overrides_mut()
                .depth_compare = Some(wgpu::CompareFunction::GreaterEqual);
            // Material creation order deliberately disagrees with one node order.
            let ge = assets.materials.add(blue_material);
            let default = assets
                .materials
                .add(Material::new_unlit(Vec4::new(1., 0., 0., 1.)));
            let mut scene = Scene::new();
            scene.bloom.set_enabled(false);
            let nodes = if default_first {
                [(default, -0.18), (ge, 0.18)]
            } else {
                [(ge, 0.18), (default, -0.18)]
            };
            for (material, x) in nodes {
                let node = scene.add_mesh(Mesh::new(geometry, material));
                scene.edit_node(node).set_position(x, 0., 0.);
            }
            scene.update_matrix_world();
            let mut first = None;
            for (depth_mode, early_reader) in [
                (Auto, false),
                (ForcePrepass, false),
                (Auto, false),
                (Auto, true),
                (Auto, false),
            ] {
                let mut settings = renderer.settings().clone();
                settings.opaque_depth = depth_mode;
                renderer.update_settings(settings);
                let frame = renderer
                    .begin_frame(&mut scene, make_camera(), &assets, FrameTime::default())
                    .unwrap();
                if early_reader {
                    frame
                        .add_custom_pass(HookStage::BeforeOpaque, |_, bb| bb)
                        .render();
                } else {
                    frame.render();
                }
                assert_eq!(
                    execution_contains_pass(renderer.context.as_ref().unwrap(), "Pre_Pass"),
                    depth_mode == ForcePrepass || early_reader
                );
                let pixels = renderer.readback_pixels().unwrap();
                if default_first {
                    blue(pixel(&pixels, 64, 64));
                } else {
                    red(pixel(&pixels, 64, 64));
                }
                if let Some(reference) = &first {
                    assert_eq!(&pixels, reference);
                } else {
                    first = Some(pixels);
                }
            }
        }
    }

    #[test]
    fn forward_opaque_replacement_validates_native_commands_and_restores_fallback() {
        use crate::graph::core::HookDepthRequirement;

        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let image = assets.images.add(Image::new(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![8, 32, 224, 255]),
        ));
        let source = || {
            let mut texture = Texture::new_2d(Some("forward replacement blue"), image);
            texture.color_space = ColorSpace::Linear;
            assets.textures.add(texture)
        };
        let texture = source();
        let mut scene = Scene::new();
        let target = scene.spawn_box(
            1.,
            1.,
            1.,
            UnlitMaterial::new(Vec4::new(1., 0., 0., 1.)),
            &assets,
        );
        let mesh = scene.mesh(target).unwrap();
        let exact = OpaqueDrawIdentity {
            node: target,
            geometry: mesh.geometry,
            material: mesh.material,
        };
        let state = Mutex::new(DepthState::default());
        let mut frame = |draw, encode, mutation, replacement_texture| {
            let result = depth_frame(
                &mut renderer,
                &state,
                &mut scene,
                &assets,
                replacement_texture,
                draw,
                encode,
                HookDepthRequirement::OpaqueDepthAttachment,
                mutation,
                make_camera(),
            );
            assert!(!execution_contains_pass(
                renderer.context.as_ref().unwrap(),
                "Pre_Pass"
            ));
            result
        };
        let (native_color, _, native_depth) = frame(None, false, FrameMutation::None, texture);
        red(pixel(&native_color, 64, 64));
        assert!(native_depth > 0.01);

        let (color, pre, post) = frame(Some(exact), true, FrameMutation::None, texture);
        blue(pixel(&color, 64, 64));
        assert_eq!(pre.to_bits(), 0.0f32.to_bits());
        assert_eq!(post.to_bits(), 0.01f32.to_bits());
        for (encode, mutation, replacement_texture) in [
            (false, FrameMutation::None, texture),
            (true, FrameMutation::RemoveReplacementTexture, source()),
        ] {
            let (color, pre, post) = frame(Some(exact), encode, mutation, replacement_texture);
            assert_eq!(color, native_color);
            assert_eq!(pre.to_bits(), 0.0f32.to_bits());
            assert_eq!(post.to_bits(), native_depth.to_bits());
        }

        let (published, pre, post) = frame(
            Some(exact),
            true,
            FrameMutation::RemoveNativeGeometry,
            texture,
        );
        blue(pixel(&published, 64, 64));
        assert_eq!(pre.to_bits(), 0.0f32.to_bits());
        assert_eq!(post.to_bits(), 0.01f32.to_bits());

        let (missing, pre, post) = frame(Some(exact), true, FrameMutation::None, texture);
        assert_eq!(pixel(&missing, 64, 64), pixel(&native_color, 8, 8));
        assert_eq!(pre.to_bits(), 0.0f32.to_bits());
        assert_eq!(post.to_bits(), 0.0f32.to_bits());
        let state = state.lock().unwrap();
        assert_eq!(state.encoded, 2);
        assert_eq!(state.rejected, 3);
    }

    #[test]
    fn before_opaque_exact_replacement_loads_color_copies_mips_and_falls_back() {
        let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let image = assets.images.add(Image::new_dynamic(
            4,
            4,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            [8u8, 32, 224, 255].repeat(16),
        ));
        let make_texture = || {
            let mut texture = Texture::new_2d(Some("copy source contract"), image);
            texture.color_space = ColorSpace::Linear;
            texture.generate_mipmaps = true;
            texture.copy_source = true;
            assets.textures.add(texture)
        };
        let witness_texture = make_texture();
        let alias = make_texture();
        let texture = make_texture();
        let external = std::cell::Cell::new(texture);
        let edit_before_import = std::cell::Cell::new(false);
        let mut scene = Scene::new();
        scene
            .background
            .set_mode(BackgroundMode::Color(Vec4::new(0., 0., 0., 1.)));
        let target = scene.spawn_box(
            1.,
            1.,
            1.,
            UnlitMaterial::new(Vec4::new(1., 0., 0., 1.)),
            &assets,
        );
        let witness = scene.spawn_box(
            0.2,
            0.2,
            0.2,
            UnlitMaterial::new(Vec4::ONE).with_map(texture),
            &assets,
        );
        scene.edit_node(witness).set_position(1.2, 0., 0.);
        scene.update_matrix_world();
        let mesh = scene.mesh(target).unwrap();
        let exact = OpaqueDrawIdentity {
            node: target,
            geometry: mesh.geometry,
            material: mesh.material,
        };
        let state = Mutex::new(State::default());
        render_frame(&mut renderer, &mut scene, make_camera(), &assets, 0);
        let baseline = renderer.readback_pixels().unwrap();
        assert!(!graph_contains_pass(
            renderer.context.as_ref().unwrap(),
            "Before_Opaque_HDR_Clear"
        ));
        let mut frame = 1;
        let mut run = |renderer: &mut Renderer,
                       state: &Mutex<State>,
                       scene: &mut Scene,
                       draw: OpaqueDrawIdentity,
                       confirm: bool,
                       stale: Option<OpaqueDrawReplacementId>,
                       drift: bool| {
            let cohort = OpaqueDrawReplacementCohort::new(scene.id(), vec![draw]).unwrap();
            let current = cohort.id();
            let ticket = stale.unwrap_or(current);
            let observed_depth = std::cell::Cell::new(None);
            eprintln!(
                "OPAQUE_REPLACEMENT_FRAME frame={frame} confirm={confirm} stale={} drift={drift} mrt={} backend={:?}",
                stale.is_some(),
                scene.ssss.enabled,
                renderer.settings.gpu_driven
            );
            renderer
                .begin_frame(
                    scene,
                    make_camera(),
                    &assets,
                    FrameTime {
                        time: 0.,
                        delta_time: 0.,
                        frame_count: frame,
                    },
                )
                .unwrap()
                .with_opaque_draw_replacement(cohort)
                .add_custom_pass(HookStage::BeforeOpaque, |graph, cursor| {
                    if edit_before_import.replace(false) {
                        assets.images.update_dynamic_data(image, &[2u8, 224, 8, 255].repeat(16)).unwrap();
                    }
                    let source = graph
                        .import_texture_asset("contract exact asset", &assets, external.get())
                        .unwrap();
                    assert_eq!(source.mip_count(), 3);
                    assert_eq!(source.desc().format, wgpu::TextureFormat::Rgba8Unorm);
                    let prior_depth = cursor.scene_depth.unwrap();
                    let color = graph.add_pass("Replacement_Contract", |builder| {
                        builder.read_texture(source.node());
                        let color = builder
                            .mutate_texture(cursor.scene_color.unwrap(), "Replacement_Color");
                        let depth = builder.mutate_texture(prior_depth, "Replacement_Depth");
                        observed_depth.set(Some(depth));
                        (
                            Paint {
                                state,
                                source,
                                color,
                                depth,
                                ticket,
                                confirm,
                                ready: false,
                            },
                            color,
                        )
                    });
                    if drift {
                        assets.textures.remove(texture);
                    }
                    GraphBlackboard {
                        scene_color: Some(color),
                        scene_depth: observed_depth.get(),
                        ..cursor
                    }
                })
                .add_custom_pass(HookStage::BeforeTransparent, |_, cursor| {
                    assert_eq!(
                        cursor.scene_depth,
                        observed_depth.get(),
                        "Opaque must carry latest early depth SSA version"
                    );
                    cursor
                })
                .render();
            frame += 1;
            (renderer.readback_pixels().unwrap(), current)
        };
        let (ordinary, old) = run(&mut renderer, &state, &mut scene, exact, false, None, false);
        red(pixel(&ordinary, 64, 64));
        blue(pixel(&ordinary, 8, 8));
        let binding = renderer
            .context
            .as_ref()
            .unwrap()
            .resource_manager
            .get_texture_binding(texture)
            .unwrap();
        assert_eq!(
            binding.view_id,
            state.lock().unwrap().source_view,
            "custom import shares canonical resident image"
        );
        let (replaced, _) = run(&mut renderer, &state, &mut scene, exact, true, None, false);
        blue(pixel(&replaced, 64, 64));
        blue(pixel(&replaced, 8, 8));
        assert!(scene.node(target).unwrap().visible);
        assert_eq!(scene.mesh(target).unwrap().geometry, exact.geometry);
        assert_eq!(scene.mesh(target).unwrap().material, exact.material);
        let (stale, _) = run(
            &mut renderer,
            &state,
            &mut scene,
            exact,
            true,
            Some(old),
            false,
        );
        red(pixel(&stale, 64, 64));
        assert_eq!(
            stale, baseline,
            "a stale ticket preserves complete ordinary pixels"
        );
        assert_eq!(
            pixel(&stale, 8, 8)[2],
            0,
            "stale ticket cannot paint the background"
        );
        let witness_material = scene.mesh(witness).unwrap().material;
        let wrong = OpaqueDrawIdentity {
            material: witness_material,
            ..exact
        };
        let (wrong, _) = run(&mut renderer, &state, &mut scene, wrong, true, None, false);
        red(pixel(&wrong, 64, 64));
        scene.edit_node(target).set_position(1000., 0., 0.);
        let (culled, _) = run(&mut renderer, &state, &mut scene, exact, true, None, false);
        assert_eq!(
            pixel(&culled, 8, 8)[2],
            0,
            "culled view-local source cannot be painted back"
        );
        scene.edit_node(target).set_position(0., 0., 0.);
        // SSSS's feature-ID prepass requires the Physical material contract;
        // the ordinary unlit color-only fixture intentionally has no sss_id.
        let mut auxiliary_scene = Scene::new();
        auxiliary_scene
            .background
            .set_mode(BackgroundMode::Color(Vec4::new(0., 0., 0., 1.)));
        auxiliary_scene.ssss.enabled = true;
        let auxiliary_node = auxiliary_scene.spawn_box(
            1.,
            1.,
            1.,
            PhysicalMaterial::new(Vec4::new(1., 0., 0., 1.)).with_emissive(Vec3::X, 1.),
            &assets,
        );
        let auxiliary_mesh = auxiliary_scene.mesh(auxiliary_node).unwrap();
        let auxiliary_identity = OpaqueDrawIdentity {
            node: auxiliary_node,
            geometry: auxiliary_mesh.geometry,
            material: auxiliary_mesh.material,
        };
        let (auxiliary, _) = run(
            &mut renderer,
            &state,
            &mut auxiliary_scene,
            auxiliary_identity,
            true,
            None,
            false,
        );
        red(pixel(&auxiliary, 64, 64));
        assert!(graph_contains_pass(
            renderer.context.as_ref().unwrap(),
            "Opaque_Pass"
        ));
        assert!(
            renderer
                .context
                .as_ref()
                .unwrap()
                .graph_storage
                .resources
                .iter()
                .any(|r| r.name == "Specular_MRT")
        );
        let mut gpu = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Required);
        let gpu_state = Mutex::new(State::default());
        let (gpu_ordinary, _) = run(&mut gpu, &gpu_state, &mut scene, exact, true, None, false);
        red(pixel(&gpu_ordinary, 64, 64));
        let family = gpu
            .latest_rdg_diagnostics()
            .unwrap()
            .scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
        assert!(
            family.live_gpu_submissions() > 0,
            "the unsupported cohort must preserve a real GPU-owned ordinary submission"
        );
        assert_eq!(gpu_state.lock().unwrap().encoded, 0);
        assert_eq!(gpu_state.lock().unwrap().rejected, 1);
        renderer
            .begin_frame(&mut scene, make_taa_camera(), &assets, FrameTime::default())
            .unwrap()
            .add_custom_pass(HookStage::BeforeOpaque, |_, cursor| cursor)
            .render();
        assert!(graph_contains_pass(
            renderer.context.as_ref().unwrap(),
            "TAA_Resolve"
        ));
        assert!(
            !graph_contains_pass(renderer.context.as_ref().unwrap(), "Post_TAA_Depth_Prepass"),
            "an early raster-depth hook must not demand late output-grid depth"
        );
        let (missing, _) = run(&mut renderer, &state, &mut scene, exact, true, None, true);
        red(pixel(&missing, 64, 64));
        let witness = pixel(&baseline, 101, 64);
        blue(witness);
        assert_eq!(
            pixel(&missing, 101, 64), witness,
            "explicit import drift must preserve the ordinary mesh's selected image"
        );
        assert_eq!(
            pixel(&missing, 8, 8)[2],
            0,
            "drifted source leaves native fallback intact"
        );
        let state = state.lock().unwrap();
        assert_eq!(state.confirmed, 1);
        assert_eq!(state.encoded, 2);
        assert_eq!(state.copies, 6);
        assert_eq!(state.rejected, 5);
        eprintln!(
            "OPAQUE_REPLACEMENT_CONTRACT encoded={} confirmed={} copied_mips={} rejected={} shared_asset_view=true leaf_unchanged=true",
            state.encoded, state.confirmed, state.copies, state.rejected
        );
        drop(state);

        // The external pass can observe a newer image before it registers its
        // read. It must not upload those pixels over the ordinary mesh's lease,
        // even when a different texture descriptor points to the same image.
        assets.materials.get(witness_material).unwrap().as_unlit().unwrap().set_map(Some(witness_texture));
        external.set(witness_texture);
        {
            let mut cold = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
            let state = Mutex::new(State::default());
            let (pixels, _) = run(&mut cold, &state, &mut scene, exact, false, None, false);
            red(pixel(&pixels, 64, 64));
            blue(pixel(&pixels, 8, 8)); // Replacement samples the last mip.
            assert_eq!(pixel(&pixels, 101, 64), witness);
            let graph = &cold.context.as_ref().unwrap().graph_storage;
            let queue: Vec<_> = graph.execution_queue.iter().map(|&id| &graph.passes[id]).collect();
            let mip = "Asset_Texture_Mipmap_Generation";
            let position = |name| queue.iter().position(|pass| pass.name == name).unwrap();
            assert_eq!(queue.iter().filter(|pass| pass.name == mip).count(), 1);
            assert!(position(mip) < position("Replacement_Contract"));
            assert!(position(mip) < position("Opaque_Pass"));
            eprintln!("EXPLICIT_COLD single_mip={} replacement={} opaque={}",
                position(mip), position("Replacement_Contract"), position("Opaque_Pass"));
        }
        for external_texture in [witness_texture, alias] {
            let state = Mutex::new(State::default());
            assets.images.update_dynamic_data(image, &[8u8, 32, 224, 255].repeat(16)).unwrap();
            external.set(external_texture);
            edit_before_import.set(true);
            let (conflict, _) = run(&mut renderer, &state, &mut scene, exact, true, None, false);
            red(pixel(&conflict, 64, 64));
            assert_eq!(pixel(&conflict, 101, 64), witness);
            let (next, _) = run(&mut renderer, &state, &mut scene, exact, true, None, false);
            for px in [pixel(&next, 64, 64), pixel(&next, 101, 64)] {
                assert!(px[1] > px[2].saturating_add(20), "expected the new green image: {px:?}");
            }
            let state = state.lock().unwrap();
            assert_eq!((state.confirmed, state.rejected), (1, 1));
        }
    }
}
