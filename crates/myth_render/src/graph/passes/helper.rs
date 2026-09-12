//! Native editing helpers on the terminal presentation branch.
//!
//! CPU tessellation expands primitives into clip-space triangles using the
//! current unjittered view and physical-pixel viewport. The pass loads the
//! already presented image and alpha blends linear RGBA. Scene batches sample
//! opaque scene depth; surface batches share a private depth attachment and
//! interactive overlays remain depth free. Gaussian occlusion is not inferred.
//! It runs after temporal resolve, tone mapping, FXAA and the one-shot capture
//! branch, before custom UI hooks. Direct headless presentation readback still
//! includes helpers; callers must disable submission for clean direct export.

use myth_gizmos::{
    HelperBatch, HelperDepthMode, HelperVertex, HelperView, MAX_HELPER_PRIMITIVES,
    tessellate_helpers,
};
use myth_resources::buffer::CpuBuffer;

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::Tracked;
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::{
    ExecuteContext, PassNode, PrepareContext, RenderTargetOps, TextureDesc, TextureNodeId,
};
use crate::pipeline::{
    ColorTargetKey, DepthStencilKey, FullscreenPipelineKey, RenderPipelineId,
    ShaderCompilationOptions, ShaderSource,
};

/// Retained GPU state; construction and empty frames allocate no GPU resources.
pub(crate) struct HelperFeature {
    pipeline_format: Option<wgpu::TextureFormat>,
    pipeline_id: Option<RenderPipelineId>,
    surface_pipelines: Option<[RenderPipelineId; 2]>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
    bind_group: Option<wgpu::BindGroup>,
    bound_buffer_id: Option<u64>,
    vertices: CpuBuffer<Vec<HelperVertex>>,
    scene_layout: Option<Tracked<wgpu::BindGroupLayout>>,
    scene_pipeline: Option<RenderPipelineId>,
    scene_key: Option<(wgpu::TextureFormat, bool)>,
}

impl HelperFeature {
    pub(crate) fn new() -> Self {
        Self {
            pipeline_format: None,
            pipeline_id: None,
            surface_pipelines: None,
            layout: None,
            bind_group: None,
            bound_buffer_id: None,
            scene_layout: None,
            scene_pipeline: None,
            scene_key: None,
            vertices: CpuBuffer::new(
                Vec::new(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                Some("Helper Vertices"),
            ),
        }
    }

    /// Adds one load-preserving terminal overlay, or returns the input cursor
    /// unchanged when no enabled, visible primitive produces triangles.
    pub(crate) fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        view: &HelperView,
        batches: &[HelperBatch],
        color: TextureNodeId,
        scene_depth: Option<TextureNodeId>,
    ) -> TextureNodeId {
        if !batches
            .iter()
            .any(|batch| batch.enabled && !batch.primitives.is_empty())
        {
            return color;
        }
        // Partition within ONE shared primitive ceiling. Preserve each layer's
        // order, keeping interactive overlays above surfaces and out of depth.
        let mut layers = [
            HelperBatch::default(),
            HelperBatch::default(),
            HelperBatch::default(),
        ];
        let mut remaining = MAX_HELPER_PRIMITIVES;
        for batch in batches.iter().filter(|b| b.enabled) {
            let count = remaining.min(batch.primitives.len());
            let layer = match batch.depth_mode {
                HelperDepthMode::Scene if scene_depth.is_some() => 0,
                HelperDepthMode::Scene => continue,
                HelperDepthMode::Surface => 1,
                HelperDepthMode::Overlay => 2,
            };
            layers[layer]
                .primitives
                .extend_from_slice(&batch.primitives[..count]);
            remaining -= count;
        }
        let mut vertices = tessellate_helpers(view, &layers[..1]);
        let scene_count = vertices.len() as u32;
        vertices.extend(tessellate_helpers(view, &layers[1..2]));
        let surface_end = vertices.len() as u32;
        let surface_count = surface_end - scene_count;
        vertices.extend(tessellate_helpers(view, &layers[2..]));
        if vertices.is_empty() {
            return color;
        }
        let Ok(vertex_count) = u32::try_from(vertices.len()) else {
            return color;
        };
        let desc = ctx.graph.texture_desc(color);
        assert_eq!(
            desc.sample_count, 1,
            "helpers require the presentation target"
        );
        let vertices = ctx.graph.alloc_slice(&vertices);
        let scene_depth = scene_depth.filter(|_| scene_count != 0);
        let multisampled =
            scene_depth.is_some_and(|id| ctx.graph.texture_desc(id).sample_count > 1);
        ctx.graph.add_pass("Helper_Overlay", |builder| {
            if let Some(depth) = scene_depth {
                builder.read_texture(depth);
            }
            let output = builder.mutate_texture(color, "Helper_Overlay_Color");
            let depth = (surface_count != 0).then(|| {
                builder.create_texture(
                    "Helper_Private_Depth",
                    TextureDesc::new_2d(
                        desc.size.width,
                        desc.size.height,
                        wgpu::TextureFormat::Depth32Float,
                        wgpu::TextureUsages::RENDER_ATTACHMENT,
                    ),
                )
            });
            (
                HelperPassNode {
                    feature: self,
                    vertices,
                    vertex_count,
                    surface_count,
                    scene_count,
                    scene_depth,
                    multisampled,
                    scene_bind_group: None,
                    depth,
                    color_format: desc.format,
                    output,
                },
                output,
            )
        })
    }

    fn prepare_resources(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        vertices: &[HelperVertex],
        color_format: wgpu::TextureFormat,
        surface: bool,
    ) {
        {
            let mut destination = self.vertices.write();
            destination.clear();
            destination.extend_from_slice(vertices);
        }
        // Use the shared upload coordinator, including its WebKit-safe queue
        // write path and buffer recreation tracking. Never write a queue here.
        let (handle, _) = ctx.uploads.ensure_buffer(&self.vertices);

        if self.layout.is_none() {
            self.layout = Some(Tracked::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("Helper Layout"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                },
            )));
        }

        if self.pipeline_format != Some(color_format) {
            let (shader, shader_hash) = ctx.shader_manager.get_or_compile(
                ctx.device,
                ShaderSource::File("entry/utility/helper"),
                &ShaderCompilationOptions::default(),
            );
            let color_target = ColorTargetKey::from(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            });
            // Vertex pulling uses the same no-vertex-buffer triangle-list
            // pipeline family as native markers. The target is always 1x.
            let key = FullscreenPipelineKey::fullscreen(
                shader_hash,
                smallvec::smallvec![color_target],
                None,
            );
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("Helper Pipeline Layout"),
                        bind_group_layouts: &[self.layout.as_deref()],
                        immediate_size: 0,
                    });
            self.pipeline_id = Some(ctx.pipeline_cache.get_or_create_fullscreen(
                ctx.device,
                shader,
                &pipeline_layout,
                &key,
                "Helper Pipeline",
            ));
            self.pipeline_format = Some(color_format);
            self.surface_pipelines = None;
        }

        if surface && self.surface_pipelines.is_none() {
            let (shader, shader_hash) = ctx.shader_manager.get_or_compile(
                ctx.device,
                ShaderSource::File("entry/utility/helper"),
                &ShaderCompilationOptions::default(),
            );
            let layout = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Helper Surface Layout"),
                    bind_group_layouts: &[self.layout.as_deref()],
                    immediate_size: 0,
                });
            self.surface_pipelines = Some([true, false].map(|prepass| {
                let target = ColorTargetKey::from(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: if prepass {
                        wgpu::ColorWrites::empty()
                    } else {
                        wgpu::ColorWrites::ALL
                    },
                });
                let depth: DepthStencilKey = wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(prepass),
                    depth_compare: Some(if prepass {
                        wgpu::CompareFunction::GreaterEqual
                    } else {
                        wgpu::CompareFunction::Equal
                    }),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }
                .into();
                let key = FullscreenPipelineKey::fullscreen(
                    shader_hash,
                    smallvec::smallvec![target],
                    Some(depth),
                );
                ctx.pipeline_cache.get_or_create_fullscreen(
                    ctx.device,
                    shader,
                    &layout,
                    &key,
                    "Helper Private Surface",
                )
            }));
        }

        let gpu = ctx
            .uploads
            .get_gpu_buffer(handle)
            .expect("helper vertices missing after upload");
        if self.bound_buffer_id != Some(gpu.id) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Helper Bind Group"),
                layout: self.layout.as_ref().expect("helper layout missing"),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu.buffer.as_entire_binding(),
                }],
            }));
            self.bound_buffer_id = Some(gpu.id);
        }
    }

    #[cfg(test)]
    pub(crate) fn is_materialized(&self) -> bool {
        self.pipeline_id.is_some() || self.layout.is_some() || self.bind_group.is_some()
    }
}

struct HelperPassNode<'a> {
    feature: &'a mut HelperFeature,
    vertices: &'a [HelperVertex],
    vertex_count: u32,
    surface_count: u32,
    scene_count: u32,
    scene_depth: Option<TextureNodeId>,
    multisampled: bool,
    scene_bind_group: Option<PreparedBindGroupId>,
    depth: Option<TextureNodeId>,
    color_format: wgpu::TextureFormat,
    output: TextureNodeId,
}

impl<'a> PassNode<'a> for HelperPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.prepare_resources(
            ctx,
            self.vertices,
            self.color_format,
            self.surface_count != 0,
        );
        if let Some(depth) = self.scene_depth {
            let key = (self.color_format, self.multisampled);
            if self.feature.scene_key != Some(key) {
                let layout = Tracked::new(ctx.device.create_bind_group_layout(
                    &wgpu::BindGroupLayoutDescriptor {
                        label: Some("Helper Scene Depth Layout"),
                        entries: &[wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: self.multisampled,
                            },
                            count: None,
                        }],
                    },
                ));
                let mut options = ShaderCompilationOptions::default();
                options.add_define("HELPER_SCENE_DEPTH", "1");
                if self.multisampled {
                    options.add_define("HELPER_MULTISAMPLED_DEPTH", "1");
                }
                let (shader, hash) = ctx.shader_manager.get_or_compile(
                    ctx.device,
                    ShaderSource::File("entry/utility/helper"),
                    &options,
                );
                let pipeline_layout =
                    ctx.device
                        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("Helper Scene Pipeline Layout"),
                            bind_group_layouts: &[self.feature.layout.as_deref(), Some(&layout)],
                            immediate_size: 0,
                        });
                let target = ColorTargetKey::from(wgpu::ColorTargetState {
                    format: self.color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                });
                let pipeline_key =
                    FullscreenPipelineKey::fullscreen(hash, smallvec::smallvec![target], None);
                self.feature.scene_pipeline = Some(ctx.pipeline_cache.get_or_create_fullscreen(
                    ctx.device,
                    shader,
                    &pipeline_layout,
                    &pipeline_key,
                    "Helper Scene Depth",
                ));
                self.feature.scene_layout = Some(layout);
                self.feature.scene_key = Some(key);
            }
            let layout = self
                .feature
                .scene_layout
                .as_ref()
                .expect("helper scene layout prepared");
            self.scene_bind_group = Some(
                crate::myth_bind_group!(ctx, layout, Some("Helper Scene Depth"), [0 => depth,]),
            );
        }
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        if let Some(group) = self.scene_bind_group {
            let color = ctx.get_color_attachment(self.output, RenderTargetOps::Load, None);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Helper Scene Depth"),
                color_attachments: &[color],
                ..Default::default()
            });
            pass.set_pipeline(
                ctx.pipeline_cache.get_render_pipeline(
                    self.feature.scene_pipeline.expect("scene helper pipeline"),
                ),
            );
            pass.set_bind_group(
                0,
                self.feature.bind_group.as_ref().expect("helper vertices"),
                &[],
            );
            pass.set_bind_group(1, ctx.resolve_prepared_bind_group(group), &[]);
            pass.draw(0..self.scene_count, 0..1);
        }
        if let Some(depth) = self.depth {
            let pipelines = self
                .feature
                .surface_pipelines
                .expect("surface pipelines missing");
            for (index, pipeline) in pipelines.into_iter().enumerate() {
                let color = ctx.get_color_attachment(self.output, RenderTargetOps::Load, None);
                let mut attachment = ctx
                    .get_depth_stencil_attachment(depth, 0.0)
                    .expect("private depth missing");
                // These two draws share one RDG pass. Explicit Store/Load keeps
                // nearest depth between them; the terminal surface use discards.
                attachment.depth_ops = Some(wgpu::Operations {
                    load: if index == 0 {
                        wgpu::LoadOp::Clear(0.0)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: if index == 0 {
                        wgpu::StoreOp::Store
                    } else {
                        wgpu::StoreOp::Discard
                    },
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Helper Private Surface"),
                    color_attachments: &[color],
                    depth_stencil_attachment: Some(attachment),
                    ..Default::default()
                });
                pass.set_pipeline(ctx.pipeline_cache.get_render_pipeline(pipeline));
                pass.set_bind_group(
                    0,
                    self.feature
                        .bind_group
                        .as_ref()
                        .expect("helper bind group missing"),
                    &[],
                );
                pass.draw(
                    self.scene_count..self.scene_count + self.surface_count,
                    0..1,
                );
            }
        }
        if self.scene_count + self.surface_count == self.vertex_count {
            return;
        }
        let color = ctx.get_color_attachment(self.output, RenderTargetOps::Load, None);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Helper Overlay"),
            color_attachments: &[color],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(
            ctx.pipeline_cache.get_render_pipeline(
                self.feature
                    .pipeline_id
                    .expect("helper pipeline missing after prepare"),
            ),
        );
        pass.set_bind_group(
            0,
            self.feature
                .bind_group
                .as_ref()
                .expect("helper bind group missing after prepare"),
            &[],
        );
        pass.draw(
            self.scene_count + self.surface_count..self.vertex_count,
            0..1,
        );
    }
}
