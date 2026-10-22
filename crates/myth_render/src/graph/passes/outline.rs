//! Optional screen-space selection outline, composed in display-referred LDR.
//!
//! The two depth inputs are single-sample, reverse-Z and use the same unjittered
//! output grid. `selected_depth` contains the complete selected group, including
//! its occluded parts. `scene_depth` contains all opaque and alpha-cutout geometry.
//! Keeping these separate prevents occluders from creating false selection edges.
//! No GPU resource is prepared until the pass survives graph compilation.

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::{Tracked, binding_layout};
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::{
    BufferDesc, BufferNodeId, ExecuteContext, PassNode, PrepareContext, RenderTargetOps,
    TextureDesc, TextureNodeId,
};
use crate::pipeline::{
    ColorTargetKey, FullscreenPipelineKey, RenderPipelineId, ShaderCompilationOptions, ShaderSource,
};

/// Immutable parameters captured while building the frame graph.
#[derive(Debug, Clone, Copy)]
pub struct OutlineSnapshot {
    color: [f32; 4],
    width: f32,
    depth_bias: f32,
    output_format: wgpu::TextureFormat,
    pixel_bounds: Option<[f32; 4]>,
}

impl OutlineSnapshot {
    /// Bound the expensive depth neighborhood to the selected group's projected
    /// AABB in output pixels: `[min_x, min_y, max_x, max_y]`. The shader expands
    /// this box by the outline radius. Omit when projection crosses the near
    /// plane or otherwise cannot conservatively bound the entire selection.
    #[must_use]
    pub fn with_pixel_bounds(mut self, bounds: [f32; 4]) -> Self {
        self.pixel_bounds = (bounds.iter().all(|value| value.is_finite())
            && bounds[0] <= bounds[2]
            && bounds[1] <= bounds[3])
            .then_some(bounds);
        self
    }
}

/// Persistent pipeline state for the optional outline composite.
#[derive(Default)]
pub struct OutlineFeature {
    cached_format: Option<wgpu::TextureFormat>,
    pipeline_id: Option<RenderPipelineId>,
    bind_group_layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

impl OutlineFeature {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `color` is linear LDR RGBA, matching sampled LDR color. An sRGB output
    /// attachment performs the usual hardware transfer conversion. Width is in
    /// output pixels; depth bias is a small tolerance in reverse-Z depth units.
    #[must_use]
    #[allow(clippy::unused_self)]
    pub fn extract(
        &self,
        color: [f32; 4],
        width: f32,
        depth_bias: f32,
        output_format: wgpu::TextureFormat,
    ) -> OutlineSnapshot {
        OutlineSnapshot {
            color: color.map(|channel| {
                if channel.is_finite() {
                    channel.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }),
            width: if width.is_finite() {
                width.clamp(1.0, 6.0)
            } else {
                3.0
            },
            depth_bias: if depth_bias.is_finite() {
                depth_bias.clamp(0.0, 0.01)
            } else {
                0.00001
            },
            output_format,
            pixel_bounds: None,
        }
    }

    fn prepare_resources(&mut self, ctx: &mut PrepareContext<'_>, snapshot: OutlineSnapshot) {
        if self.bind_group_layout.is_none() {
            let fragment = wgpu::ShaderStages::FRAGMENT;
            self.bind_group_layout = Some(Tracked::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("Outline Composite Layout"),
                    entries: &[
                        binding_layout::texture_2d(
                            0,
                            fragment,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        binding_layout::texture_2d(1, fragment, wgpu::TextureSampleType::Depth),
                        binding_layout::texture_2d(2, fragment, wgpu::TextureSampleType::Depth),
                        binding_layout::uniform_buffer(3, fragment),
                    ],
                },
            )));
        }
        if self.cached_format != Some(snapshot.output_format) {
            let (shader, shader_hash) = ctx.shader_manager.get_or_compile(
                ctx.device,
                ShaderSource::File("entry/post_process/outline"),
                &ShaderCompilationOptions::default(),
            );
            let layout = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Outline Composite Pipeline Layout"),
                    bind_group_layouts: &[self.bind_group_layout.as_deref()],
                    immediate_size: 0,
                });
            let color = ColorTargetKey::from(wgpu::ColorTargetState {
                format: snapshot.output_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            });
            let key =
                FullscreenPipelineKey::fullscreen(shader_hash, smallvec::smallvec![color], None);
            self.pipeline_id = Some(ctx.pipeline_cache.get_or_create_fullscreen(
                ctx.device,
                shader,
                &layout,
                &key,
                "Outline Composite Pipeline",
            ));
            self.cached_format = Some(snapshot.output_format);
        }
    }

    /// Produce a new LDR resource version. Call only for an enabled feature with
    /// a non-empty selection; the caller owns that zero-cost-disabled policy.
    pub fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        snapshot: OutlineSnapshot,
        input_ldr: TextureNodeId,
        selected_depth: TextureNodeId,
        scene_depth: TextureNodeId,
    ) -> TextureNodeId {
        let input = ctx.graph.texture_desc(input_ldr);
        assert_eq!(input.sample_count, 1, "outline color must be resolved");
        let size = (input.size.width, input.size.height);
        for depth in [selected_depth, scene_depth] {
            let desc = ctx.graph.texture_desc(depth);
            assert_eq!(desc.sample_count, 1, "outline depth must be single-sample");
            assert_eq!(
                (desc.size.width, desc.size.height),
                size,
                "outline depth and color must share the output grid",
            );
        }
        let output_desc = TextureDesc::new_2d(
            size.0,
            size.1,
            snapshot.output_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        ctx.graph.add_pass("Outline_Composite", |builder| {
            builder.read_texture(input_ldr);
            builder.read_texture(selected_depth);
            builder.read_texture(scene_depth);
            let params = builder.create_buffer(
                "Outline_Params",
                BufferDesc::new(
                    48,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                ),
            );
            let output = builder.create_texture("LDR_Outlined", output_desc);
            (
                OutlinePassNode {
                    feature: self,
                    snapshot,
                    input_ldr,
                    selected_depth,
                    scene_depth,
                    output,
                    params,
                    bind_group: None,
                },
                output,
            )
        })
    }
}

struct OutlinePassNode<'a> {
    feature: &'a mut OutlineFeature,
    snapshot: OutlineSnapshot,
    input_ldr: TextureNodeId,
    selected_depth: TextureNodeId,
    scene_depth: TextureNodeId,
    output: TextureNodeId,
    params: BufferNodeId,
    bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for OutlinePassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.prepare_resources(ctx, self.snapshot);
        let color = self.snapshot.color;
        let bounds =
            self.snapshot
                .pixel_bounds
                .unwrap_or([-f32::MAX, -f32::MAX, f32::MAX, f32::MAX]);
        let params = [
            color[0],
            color[1],
            color[2],
            color[3],
            self.snapshot.width,
            self.snapshot.depth_bias,
            0.0,
            0.0,
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
        ];
        ctx.write_buffer(self.params, 0, bytemuck::cast_slice(&params));
        let layout = self
            .feature
            .bind_group_layout
            .as_ref()
            .expect("outline layout prepared");
        self.bind_group = Some(
            crate::myth_bind_group!(ctx, layout, Some("Outline BindGroup"), [
                0 => self.input_ldr,
                1 => self.selected_depth,
                2 => self.scene_depth,
                3 => self.params,
            ]),
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let attachment = ctx.get_color_attachment(self.output, RenderTargetOps::DontCare, None);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Outline Composite"),
            color_attachments: &[attachment],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(
            ctx.pipeline_cache
                .get_render_pipeline(self.feature.pipeline_id.expect("outline pipeline prepared")),
        );
        pass.set_bind_group(
            0,
            ctx.resolve_prepared_bind_group(self.bind_group.expect("outline bind group prepared")),
            &[],
        );
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
#[path = "outline_tests.rs"]
mod tests;
