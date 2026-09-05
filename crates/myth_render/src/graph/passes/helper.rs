//! Native always-visible editing helpers on the terminal presentation branch.
//!
//! CPU tessellation expands primitives into clip-space triangles using the
//! current unjittered view and physical-pixel viewport. The pass loads the
//! already presented image, alpha blends linear RGBA, and has no depth input
//! or attachment. It makes no claim of mesh or transparent-Gaussian occlusion.
//! It runs after temporal resolve, tone mapping, FXAA and the one-shot capture
//! branch, before custom UI hooks. Direct headless presentation readback still
//! includes helpers; callers must disable submission for clean direct export.

use myth_gizmos::{HelperBatch, HelperVertex, HelperView, tessellate_helpers};
use myth_resources::buffer::CpuBuffer;

use crate::core::gpu::Tracked;
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::{
    ExecuteContext, PassNode, PrepareContext, RenderTargetOps, TextureNodeId,
};
use crate::pipeline::{
    ColorTargetKey, FullscreenPipelineKey, RenderPipelineId, ShaderCompilationOptions, ShaderSource,
};

/// Retained GPU state; construction and empty frames allocate no GPU resources.
pub(crate) struct HelperFeature {
    pipeline_format: Option<wgpu::TextureFormat>,
    pipeline_id: Option<RenderPipelineId>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
    bind_group: Option<wgpu::BindGroup>,
    bound_buffer_id: Option<u64>,
    vertices: CpuBuffer<Vec<HelperVertex>>,
}

impl HelperFeature {
    pub(crate) fn new() -> Self {
        Self {
            pipeline_format: None,
            pipeline_id: None,
            layout: None,
            bind_group: None,
            bound_buffer_id: None,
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
    ) -> TextureNodeId {
        if !batches
            .iter()
            .any(|batch| batch.enabled && !batch.primitives.is_empty())
        {
            return color;
        }
        let vertices = tessellate_helpers(view, batches);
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
        ctx.graph.add_pass("Helper_Overlay", |builder| {
            let output = builder.mutate_texture(color, "Helper_Overlay_Color");
            (
                HelperPassNode {
                    feature: self,
                    vertices,
                    vertex_count,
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
    color_format: wgpu::TextureFormat,
    output: TextureNodeId,
}

impl<'a> PassNode<'a> for HelperPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature
            .prepare_resources(ctx, self.vertices, self.color_format);
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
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
        pass.draw(0..self.vertex_count, 0..1);
    }
}
