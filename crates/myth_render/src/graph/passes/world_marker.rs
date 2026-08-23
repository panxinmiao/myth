//! Native camera-facing world-marker rendering.
//!
//! The feature intentionally consists of two independent RDG nodes:
//!
//! - **Base** mutates linear scene colour and reverse-Z depth immediately
//!   before Gaussian rendering.  It writes anchor depth, so foreground splats
//!   cover the marker while splats behind it are rejected.
//! - **Overlay** mutates the final single-sample LDR target without depth and
//!   keeps an occluded marker faintly discoverable.
//!
//! Both layers expand instanced quads with the current unjittered camera
//! matrix.  This is a focused annotation primitive, not a sprite subsystem.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, UVec2, Vec4};
use myth_resources::buffer::CpuBuffer;
use myth_scene::{WorldMarkerBatch, WorldMarkerScreenRegion};

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::{CommonSampler, Tracked};
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::{
    ExecuteContext, PassNode, PrepareContext, RenderTargetOps, TextureNodeId,
};
use crate::pipeline::{
    ColorTargetKey, DepthStencilKey, FullscreenPipelineKey, MultisampleKey, RenderPipelineId,
    ShaderCompilationOptions, ShaderSource,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorldMarkerLayer {
    Base,
    Overlay,
}

impl WorldMarkerLayer {
    const fn pass_name(self) -> &'static str {
        match self {
            Self::Base => "WorldMarker_Base",
            Self::Overlay => "WorldMarker_Overlay",
        }
    }
}

/// Shader-visible marker instance.  Five vec4 lanes keep the storage layout
/// identical on Rust and WGSL without relying on vec3 alignment rules.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuWorldMarkerInstance {
    /// `xyz = world anchor`, `w = reverse-Z NDC bias`.
    anchor_bias: Vec4,
    /// `xy = physical-pixel size`, `zw = normalised pivot`.
    size_pivot: Vec4,
    uv_rect: Vec4,
    color: Vec4,
    /// `x = marker id`, `y = priority bit pattern`; reserved lanes remain 0.
    metadata: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct WorldMarkerUniforms {
    unjittered_view_projection: Mat4,
    viewport_and_inverse: Vec4,
}

impl myth_resources::buffer::GpuData for WorldMarkerUniforms {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }

    fn byte_size(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct WorldMarkerDraw {
    first_instance: u32,
    instance_count: u32,
    atlas: Option<TextureNodeId>,
    batch_index: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct WorldMarkerSnapshot<'a> {
    instances: &'a [GpuWorldMarkerInstance],
    draws: &'a [WorldMarkerDraw],
    uniforms: WorldMarkerUniforms,
    color_format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
    sample_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct WorldMarkerBaseOutputs {
    pub color: TextureNodeId,
    pub depth: TextureNodeId,
}

/// Long-lived GPU resources for one of the two native marker layers.
pub(crate) struct WorldMarkerFeature {
    layer: WorldMarkerLayer,
    pipeline_key: Option<(wgpu::TextureFormat, Option<wgpu::TextureFormat>, u32)>,
    pipeline_id: Option<RenderPipelineId>,
    static_layout: Option<Tracked<wgpu::BindGroupLayout>>,
    atlas_layout: Option<Tracked<wgpu::BindGroupLayout>>,
    static_bind_group: Option<wgpu::BindGroup>,
    static_bind_group_buffers: Option<(u64, u64)>,
    uniforms: CpuBuffer<WorldMarkerUniforms>,
    instances: CpuBuffer<Vec<GpuWorldMarkerInstance>>,
}

impl WorldMarkerFeature {
    #[must_use]
    pub(crate) fn new_base() -> Self {
        Self::new(WorldMarkerLayer::Base)
    }

    #[must_use]
    pub(crate) fn new_overlay() -> Self {
        Self::new(WorldMarkerLayer::Overlay)
    }

    fn new(layer: WorldMarkerLayer) -> Self {
        Self {
            layer,
            pipeline_key: None,
            pipeline_id: None,
            static_layout: None,
            atlas_layout: None,
            static_bind_group: None,
            static_bind_group_buffers: None,
            uniforms: CpuBuffer::new(
                WorldMarkerUniforms::zeroed(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Some("WorldMarker Uniforms"),
            ),
            instances: CpuBuffer::new(
                vec![GpuWorldMarkerInstance::zeroed()],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                Some("WorldMarker Instances"),
            ),
        }
    }

    fn ensure_layouts(&mut self, device: &wgpu::Device) {
        if self.static_layout.is_some() {
            return;
        }
        self.static_layout = Some(Tracked::new(device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("WorldMarker Static Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        )));
        self.atlas_layout = Some(Tracked::new(device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("WorldMarker Atlas Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        )));
    }

    fn prepare_resources(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        snapshot: WorldMarkerSnapshot<'_>,
    ) {
        self.ensure_layouts(ctx.device);
        {
            let mut uniforms = self.uniforms.write();
            *uniforms = snapshot.uniforms;
        }
        {
            let mut instances = self.instances.write();
            instances.clear();
            instances.extend_from_slice(snapshot.instances);
        }

        let (uniform_handle, _) = ctx.uploads.ensure_buffer(&self.uniforms);
        let (instance_handle, _) = ctx.uploads.ensure_buffer(&self.instances);

        let key = (
            snapshot.color_format,
            snapshot.depth_format,
            snapshot.sample_count,
        );
        if self.pipeline_key != Some(key) {
            let options = ShaderCompilationOptions::default();
            let (shader, shader_hash) = ctx.shader_manager.get_or_compile(
                ctx.device,
                ShaderSource::File("entry/utility/world_marker"),
                &options,
            );
            let color_target = ColorTargetKey::from(wgpu::ColorTargetState {
                format: snapshot.color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            });
            let depth_stencil = snapshot.depth_format.map(base_depth_stencil_key);
            let mut pipeline_key = FullscreenPipelineKey::fullscreen(
                shader_hash,
                smallvec::smallvec![color_target],
                depth_stencil,
            );
            pipeline_key.multisample = MultisampleKey::from(wgpu::MultisampleState {
                count: snapshot.sample_count,
                ..Default::default()
            });
            let layout = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("WorldMarker Pipeline Layout"),
                    bind_group_layouts: &[
                        self.static_layout.as_deref(),
                        self.atlas_layout.as_deref(),
                    ],
                    immediate_size: 0,
                });
            self.pipeline_id = Some(ctx.pipeline_cache.get_or_create_fullscreen(
                ctx.device,
                shader,
                &layout,
                &pipeline_key,
                self.layer.pass_name(),
            ));
            self.pipeline_key = Some(key);
        }

        let uniform_gpu = ctx
            .uploads
            .get_gpu_buffer(uniform_handle)
            .expect("WorldMarker uniform buffer missing after upload");
        let instance_gpu = ctx
            .uploads
            .get_gpu_buffer(instance_handle)
            .expect("WorldMarker instance buffer missing after upload");
        let buffer_ids = (uniform_gpu.id, instance_gpu.id);
        if self.static_bind_group_buffers != Some(buffer_ids) {
            self.static_bind_group = Some(
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("WorldMarker Static Bind Group"),
                    layout: self
                        .static_layout
                        .as_ref()
                        .expect("WorldMarker static layout missing"),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_gpu.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: instance_gpu.buffer.as_entire_binding(),
                        },
                    ],
                }),
            );
            self.static_bind_group_buffers = Some(buffer_ids);
        }
    }

    pub(crate) fn add_base_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        snapshot: WorldMarkerSnapshot<'a>,
        color: TextureNodeId,
        depth: TextureNodeId,
    ) -> WorldMarkerBaseOutputs {
        assert_eq!(self.layer, WorldMarkerLayer::Base);
        ctx.graph
            .add_pass(WorldMarkerLayer::Base.pass_name(), |builder| {
                for draw in snapshot.draws {
                    if let Some(atlas) = draw.atlas {
                        builder.read_texture(atlas);
                    }
                }
                let output_color = builder.mutate_texture(color, "WorldMarker_Base_Color");
                let output_depth = builder.mutate_texture(depth, "WorldMarker_Base_Depth");
                let prepared_atlases = builder
                    .graph
                    .alloc_slice_fill_copy_mut(snapshot.draws.len(), None);
                let node = WorldMarkerPassNode {
                    feature: self,
                    snapshot,
                    output_color,
                    output_depth: Some(output_depth),
                    prepared_atlases,
                };
                (
                    node,
                    WorldMarkerBaseOutputs {
                        color: output_color,
                        depth: output_depth,
                    },
                )
            })
    }

    pub(crate) fn add_overlay_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        snapshot: WorldMarkerSnapshot<'a>,
        color: TextureNodeId,
    ) -> TextureNodeId {
        assert_eq!(self.layer, WorldMarkerLayer::Overlay);
        ctx.graph
            .add_pass(WorldMarkerLayer::Overlay.pass_name(), |builder| {
                for draw in snapshot.draws {
                    if let Some(atlas) = draw.atlas {
                        builder.read_texture(atlas);
                    }
                }
                let output_color = builder.mutate_texture(color, "WorldMarker_Overlay_Color");
                let prepared_atlases = builder
                    .graph
                    .alloc_slice_fill_copy_mut(snapshot.draws.len(), None);
                let node = WorldMarkerPassNode {
                    feature: self,
                    snapshot,
                    output_color,
                    output_depth: None,
                    prepared_atlases,
                };
                (node, output_color)
            })
    }
}

struct WorldMarkerPassNode<'a> {
    feature: &'a mut WorldMarkerFeature,
    snapshot: WorldMarkerSnapshot<'a>,
    output_color: TextureNodeId,
    output_depth: Option<TextureNodeId>,
    prepared_atlases: &'a mut [Option<PreparedBindGroupId>],
}

impl<'a> PassNode<'a> for WorldMarkerPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.prepare_resources(ctx, self.snapshot);
        let atlas_layout = self
            .feature
            .atlas_layout
            .as_ref()
            .expect("WorldMarker atlas layout missing");
        for (draw, prepared) in self
            .snapshot
            .draws
            .iter()
            .zip(self.prepared_atlases.iter_mut())
        {
            let fallback_atlas = &ctx.system_textures.white_2d;
            let builder = ctx.build_bind_group(atlas_layout, Some("WorldMarker Atlas Bind Group"));
            let builder = if let Some(atlas) = draw.atlas {
                builder.bind_texture(0, atlas)
            } else {
                builder.bind_tracked_texture_view(0, fallback_atlas)
            };
            *prepared = Some(
                builder
                    .bind_common_sampler(1, CommonSampler::LinearClamp)
                    .build(),
            );
        }
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let color = ctx.get_color_attachment(self.output_color, RenderTargetOps::Load, None);
        let depth = self
            .output_depth
            .and_then(|depth| ctx.get_depth_stencil_attachment(depth, 0.0));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(self.feature.layer.pass_name()),
            color_attachments: &[color],
            depth_stencil_attachment: depth,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pipeline = ctx.pipeline_cache.get_render_pipeline(
            self.feature
                .pipeline_id
                .expect("WorldMarker pipeline missing after prepare"),
        );
        pass.set_pipeline(pipeline);
        pass.set_bind_group(
            0,
            self.feature
                .static_bind_group
                .as_ref()
                .expect("WorldMarker static bind group missing after prepare"),
            &[],
        );
        for (draw, atlas) in self.snapshot.draws.iter().zip(self.prepared_atlases.iter()) {
            let atlas = ctx.resolve_prepared_bind_group(
                atlas.expect("WorldMarker atlas bind group missing after prepare"),
            );
            pass.set_bind_group(1, atlas, &[]);
            pass.draw(
                0..6,
                draw.first_instance..draw.first_instance + draw.instance_count,
            );
        }
    }
}

/// Builds one arena-owned layer snapshot from the shared deterministic layout.
pub(crate) fn stage_world_marker_snapshot<'a>(
    ctx: &mut GraphBuilderContext<'a, '_>,
    layer_is_base: bool,
    overlay_alpha_override: Option<f32>,
    batches: &[WorldMarkerBatch],
    layout: &[WorldMarkerScreenRegion],
    atlases: &[Option<TextureNodeId>],
    unjittered_view_projection: Mat4,
    viewport: UVec2,
    color_format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
    sample_count: u32,
) -> Option<WorldMarkerSnapshot<'a>> {
    debug_assert_eq!(batches.len(), atlases.len());
    if viewport.x == 0 || viewport.y == 0 {
        return None;
    }

    let mut instances = Vec::with_capacity(layout.len());
    let mut draws = Vec::<WorldMarkerDraw>::new();
    for region in layout {
        let batch = batches.get(region.batch_index)?;
        // `None` is a valid procedural white atlas only when the batch did not
        // request an asset. A missing/pending `Some` atlas fails closed instead
        // of flashing an opaque white rectangle while it becomes resident.
        if batch.atlas.is_some() && atlases.get(region.batch_index).copied().flatten().is_none() {
            continue;
        }
        let marker = *batch.markers.get(region.marker_index)?;
        let alpha_multiplier = if layer_is_base {
            if !batch.occlusion.depth_test_base {
                continue;
            }
            1.0
        } else {
            sanitize_overlay_alpha(overlay_alpha_override.unwrap_or(batch.occlusion.overlay_alpha))
        };
        if alpha_multiplier <= 0.0 || marker.color.w <= 0.0 {
            continue;
        }

        let first = u32::try_from(instances.len()).ok()?;
        let mut color = marker.color;
        color.w *= alpha_multiplier;
        instances.push(GpuWorldMarkerInstance {
            anchor_bias: marker.anchor.extend(if layer_is_base {
                sanitize_depth_bias(batch.occlusion.depth_bias_ndc)
            } else {
                0.0
            }),
            size_pivot: Vec4::new(
                marker.size_px.x,
                marker.size_px.y,
                marker.pivot.x,
                marker.pivot.y,
            ),
            uv_rect: marker.uv_rect,
            color,
            metadata: [marker.id, marker.priority as u32, 0, 0],
        });

        let atlas = atlases.get(region.batch_index).copied().flatten();
        if let Some(previous) = draws.last_mut()
            && previous.batch_index == region.batch_index
            && previous.atlas == atlas
            && previous.first_instance + previous.instance_count == first
        {
            previous.instance_count += 1;
        } else {
            draws.push(WorldMarkerDraw {
                first_instance: first,
                instance_count: 1,
                atlas,
                batch_index: region.batch_index,
            });
        }
    }
    if instances.is_empty() {
        return None;
    }

    let viewport_f = viewport.as_vec2();
    let instances = ctx.graph.alloc_slice(&instances);
    let draws = ctx.graph.alloc_slice(&draws);
    Some(WorldMarkerSnapshot {
        instances,
        draws,
        uniforms: WorldMarkerUniforms {
            unjittered_view_projection,
            viewport_and_inverse: Vec4::new(
                viewport_f.x,
                viewport_f.y,
                viewport_f.x.recip(),
                viewport_f.y.recip(),
            ),
        },
        color_format,
        depth_format,
        sample_count,
    })
}

#[inline]
fn sanitize_overlay_alpha(alpha: f32) -> f32 {
    if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_depth_bias(depth_bias_ndc: f32) -> f32 {
    if depth_bias_ndc.is_finite() {
        depth_bias_ndc.max(0.0)
    } else {
        0.0
    }
}

fn base_depth_stencil_key(format: wgpu::TextureFormat) -> DepthStencilKey {
    wgpu::DepthStencilState {
        format,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_instance_layout_is_five_aligned_vec4_lanes() {
        assert_eq!(std::mem::size_of::<GpuWorldMarkerInstance>(), 80);
        assert_eq!(std::mem::align_of::<GpuWorldMarkerInstance>(), 4);
    }

    #[test]
    fn base_pipeline_uses_reverse_z_and_writes_depth() {
        let key = base_depth_stencil_key(wgpu::TextureFormat::Depth32Float);
        assert_eq!(key.format, wgpu::TextureFormat::Depth32Float);
        assert_eq!(key.depth_compare, Some(wgpu::CompareFunction::GreaterEqual));
        assert_eq!(key.depth_write_enabled, Some(true));
        assert_eq!(key.bias.constant, 0);
    }

    #[test]
    fn marker_shader_contract_uses_unjittered_pixel_expansion_and_alpha_discard() {
        let source = include_str!("../../pipeline/shaders/entry/utility/world_marker.wgsl");
        assert!(source.contains("unjittered_view_projection"));
        assert!(source.contains("viewport_and_inverse.zw"));
        assert!(source.contains("discard"));
        assert!(source.contains("color.a <= 0.01"));
        assert!(source.contains("clip.z + instance.anchor_bias.w * clip.w"));
    }

    #[test]
    fn non_finite_marker_layer_controls_fail_closed() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(sanitize_overlay_alpha(value), 0.0);
            assert_eq!(sanitize_depth_bias(value), 0.0);
        }
        assert_eq!(sanitize_overlay_alpha(-1.0), 0.0);
        assert_eq!(sanitize_overlay_alpha(2.0), 1.0);
        assert_eq!(sanitize_depth_bias(-1.0), 0.0);
        assert_eq!(sanitize_depth_bias(0.25), 0.25);
    }
}
