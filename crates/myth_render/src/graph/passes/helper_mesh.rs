//! Retained world-space helper surfaces. Camera/style/TRS updates touch only
//! small uniforms; geometry uses the shared WebKit-safe upload coordinator.
use crate::{
    core::gpu::Tracked,
    graph::{
        composer::GraphBuilderContext,
        core::{
            ExecuteContext, PassNode, PrepareContext, RenderTargetOps, TextureDesc, TextureNodeId,
        },
    },
    pipeline::{
        ColorTargetKey, DepthStencilKey, FullscreenPipelineKey, RenderPipelineId,
        ShaderCompilationOptions, ShaderSource,
    },
};
use bytemuck::{Pod, Zeroable};
use myth_gizmos::{HelperBatch, HelperMeshFace, HelperView, MAX_RETAINED_HELPER_FACES};
use myth_resources::buffer::CpuBuffer;
use std::collections::{HashMap, HashSet};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    view_projection: [[f32; 4]; 4],
    world: [[f32; 4]; 4],
    normals: [[f32; 4]; 4],
    color: [f32; 4],
    style: [f32; 4],
}
impl myth_resources::buffer::GpuData for Params {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
    fn byte_size(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}
type Key = (u64, usize);
struct MeshState {
    faces: CpuBuffer<Vec<HelperMeshFace>>,
    params: CpuBuffer<Params>,
    bind: Option<wgpu::BindGroup>,
    buffers: Option<(u64, u64)>,
    count: u32,
}
pub(crate) struct HelperMeshFeature {
    cache: HashMap<Key, MeshState>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
    format: Option<wgpu::TextureFormat>,
    pipelines: Option<[RenderPipelineId; 3]>,
}
impl HelperMeshFeature {
    #[cfg(test)]
    pub(crate) fn geometry_stamps(&self) -> Vec<myth_resources::buffer::CpuBufferStamp> {
        let mut stamps: Vec<_> = self.cache.values().map(|mesh| mesh.faces.stamp()).collect();
        stamps.sort_by_key(|stamp| stamp.id);
        stamps
    }
    pub(crate) fn new() -> Self {
        Self {
            cache: HashMap::new(),
            layout: None,
            format: None,
            pipelines: None,
        }
    }
    pub(crate) fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        view: &HelperView,
        batches: &[HelperBatch],
        color: TextureNodeId,
    ) -> TextureNodeId {
        let mut draws = Vec::new();
        let mut occurrences = HashMap::new();
        let mut total = 0;
        for instance in batches.iter().filter(|b| b.enabled).flat_map(|b| &b.meshes) {
            if !instance.valid() {
                continue;
            }
            let (minimum, maximum) = instance.mesh.bounds();
            let mvp = view.view_projection() * instance.transform;
            let corners: [glam::Vec4; 8] = std::array::from_fn(|i| {
                mvp * glam::Vec3::new(
                    if i & 1 == 0 { minimum.x } else { maximum.x },
                    if i & 2 == 0 { minimum.y } else { maximum.y },
                    if i & 4 == 0 { minimum.z } else { maximum.z },
                )
                .extend(1.0)
            });
            if (0..6).any(|plane| {
                corners.iter().all(|p| match plane {
                    0 => p.x < -p.w,
                    1 => p.x > p.w,
                    2 => p.y < -p.w,
                    3 => p.y > p.w,
                    4 => p.z < 0.0,
                    _ => p.z > p.w,
                })
            }) {
                continue;
            }
            total += instance.mesh.faces().len();
            if total > MAX_RETAINED_HELPER_FACES {
                break;
            }
            let occurrence = occurrences.entry(instance.mesh.id()).or_insert(0);
            let key = (instance.mesh.id(), *occurrence);
            *occurrence += 1;
            let params = Params {
                view_projection: view.view_projection().to_cols_array_2d(),
                world: instance.transform.to_cols_array_2d(),
                normals: instance.transform.inverse().transpose().to_cols_array_2d(),
                color: instance.color.to_array(),
                style: [f32::from(instance.wireframe), instance.line_width, 0., 0.],
            };
            let cached = self.cache.entry(key).or_insert_with(|| MeshState {
                faces: CpuBuffer::new(
                    instance.mesh.faces().to_vec(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    Some("Retained helper faces"),
                ),
                params: CpuBuffer::new(
                    params,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    Some("Retained helper parameters"),
                ),
                bind: None,
                buffers: None,
                count: (instance.mesh.faces().len() * 6) as u32,
            });
            *cached.params.write() = params;
            draws.push((key, instance.wireframe));
        }
        // Bound residency by the current admitted workset. Hidden layers release
        // their meshes instead of retaining an invisible GPU allocation forever.
        let active: HashSet<_> = draws.iter().map(|(key, _)| *key).collect();
        self.cache.retain(|key, _| active.contains(key));
        if draws.is_empty() {
            return color;
        }
        let desc = ctx.graph.texture_desc(color);
        let draws = ctx.graph.alloc_slice(&draws);
        ctx.graph.add_pass("Retained_Helper_Surface", |builder| {
            let output = builder.mutate_texture(color, "Retained_Helper_Color");
            let depth = draws.iter().any(|(_, wire)| !*wire).then(|| {
                builder.create_texture(
                    "Retained_Helper_Depth",
                    TextureDesc::new_2d(
                        desc.size.width,
                        desc.size.height,
                        wgpu::TextureFormat::Depth32Float,
                        wgpu::TextureUsages::RENDER_ATTACHMENT,
                    ),
                )
            });
            (
                HelperMeshPass {
                    feature: self,
                    draws,
                    output,
                    depth,
                    format: desc.format,
                },
                output,
            )
        })
    }
    fn prepare(&mut self, ctx: &mut PrepareContext<'_>, format: wgpu::TextureFormat) {
        if self.layout.is_none() {
            self.layout = Some(Tracked::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("Retained Helper Layout"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::VERTEX,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                },
            )));
        }
        if self.format != Some(format) {
            let (shader, hash) = ctx.shader_manager.get_or_compile(
                ctx.device,
                ShaderSource::File("entry/utility/helper_mesh"),
                &ShaderCompilationOptions::default(),
            );
            let layout = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Retained Helper Pipeline Layout"),
                    bind_group_layouts: &[self.layout.as_deref()],
                    immediate_size: 0,
                });
            self.pipelines = Some(std::array::from_fn(|index| {
                let target = ColorTargetKey::from(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: if index == 0 {
                        wgpu::ColorWrites::empty()
                    } else {
                        wgpu::ColorWrites::ALL
                    },
                });
                let depth: Option<DepthStencilKey> = (index < 2).then(|| {
                    wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(index == 0),
                        depth_compare: Some(if index == 0 {
                            wgpu::CompareFunction::GreaterEqual
                        } else {
                            wgpu::CompareFunction::Equal
                        }),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }
                    .into()
                });
                let key =
                    FullscreenPipelineKey::fullscreen(hash, smallvec::smallvec![target], depth);
                ctx.pipeline_cache.get_or_create_fullscreen(
                    ctx.device,
                    shader,
                    &layout,
                    &key,
                    "Retained Helper Pipeline",
                )
            }));
            self.format = Some(format);
        }
        for cache in self.cache.values_mut() {
            let (faces, _) = ctx.uploads.ensure_buffer(&cache.faces);
            let (params, _) = ctx.uploads.ensure_buffer(&cache.params);
            let faces = ctx
                .uploads
                .get_gpu_buffer(faces)
                .expect("retained helper faces missing");
            let params = ctx
                .uploads
                .get_gpu_buffer(params)
                .expect("retained helper params missing");
            let ids = (faces.id, params.id);
            if cache.buffers != Some(ids) {
                cache.bind = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Retained Helper Bind"),
                    layout: self.layout.as_ref().expect("retained layout missing"),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: faces.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: params.buffer.as_entire_binding(),
                        },
                    ],
                }));
                cache.buffers = Some(ids);
            }
        }
    }
}
struct HelperMeshPass<'a> {
    feature: &'a mut HelperMeshFeature,
    draws: &'a [(Key, bool)],
    output: TextureNodeId,
    depth: Option<TextureNodeId>,
    format: wgpu::TextureFormat,
}
impl<'a> PassNode<'a> for HelperMeshPass<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.prepare(ctx, self.format);
    }
    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let pipelines = self.feature.pipelines.expect("retained pipelines missing");
        for (index, pipeline) in pipelines.into_iter().enumerate() {
            if (index < 2 && self.depth.is_none())
                || (index == 2 && !self.draws.iter().any(|(_, wire)| *wire))
            {
                continue;
            }
            let attachment = if index < 2 {
                self.depth.map(|depth| {
                    let mut a = ctx
                        .get_depth_stencil_attachment(depth, 0.0)
                        .expect("retained depth missing");
                    a.depth_ops = Some(wgpu::Operations {
                        load: if index == 0 {
                            wgpu::LoadOp::Clear(0.)
                        } else {
                            wgpu::LoadOp::Load
                        },
                        store: if index == 0 {
                            wgpu::StoreOp::Store
                        } else {
                            wgpu::StoreOp::Discard
                        },
                    });
                    a
                })
            } else {
                None
            };
            let color = ctx.get_color_attachment(self.output, RenderTargetOps::Load, None);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Retained Helper Draw"),
                color_attachments: &[color],
                depth_stencil_attachment: attachment,
                ..Default::default()
            });
            pass.set_pipeline(ctx.pipeline_cache.get_render_pipeline(pipeline));
            for (key, wire) in self.draws {
                if *wire != (index == 2) {
                    continue;
                }
                let mesh = &self.feature.cache[key];
                pass.set_bind_group(0, mesh.bind.as_ref().expect("retained bind missing"), &[]);
                pass.draw(0..mesh.count, 0..1);
            }
        }
    }
}
