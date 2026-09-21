//! Shared Hi-Z depth pyramid infrastructure.
//!
//! The hierarchy stores reverse-Z maximum depth in an `R32Float` mip chain so
//! screen-space ray features can conservatively skip empty space.

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::Tracked;
use crate::core::gpu::binding_layout::{depth_texture_2d, storage_texture, texture_2d};
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::{
    ExecuteContext, PassNode, PrepareContext, SubViewKey, TextureDesc, TextureNodeId,
};
use crate::pipeline::{
    ComputePipelineId, ComputePipelineKey, ShaderCompilationOptions, ShaderSource,
};

const HIZ_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const HIZ_WORKGROUP_SIZE: u32 = 8;
const HIZ_MIN_MIP_SIZE: u32 = 16;

pub struct HiZFeature {
    init_pipeline: Option<ComputePipelineId>,
    downsample_pipeline: Option<ComputePipelineId>,
    init_layout: Option<Tracked<wgpu::BindGroupLayout>>,
    downsample_layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

impl Default for HiZFeature {
    fn default() -> Self {
        Self::new()
    }
}

impl HiZFeature {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            init_pipeline: None,
            downsample_pipeline: None,
            init_layout: None,
            downsample_layout: None,
        }
    }

    #[must_use]
    pub fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        scene_depth: TextureNodeId,
    ) -> TextureNodeId {
        let (width, height, mip_count) =
            hiz_extent(ctx.frame_config.width, ctx.frame_config.height);
        let desc = TextureDesc::new(
            width,
            height,
            1,
            mip_count,
            1,
            wgpu::TextureDimension::D2,
            HIZ_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        );

        ctx.graph.add_pass("HiZ_Build", |builder| {
            builder.read_texture(scene_depth);
            let hiz_texture = builder.create_texture("Scene_HiZ", desc);

            let mut mip_states = Vec::with_capacity(mip_count.saturating_sub(1) as usize);
            for mip_level in 1..mip_count {
                mip_states.push(HiZMipState {
                    mip_level,
                    target_size: ((width >> mip_level).max(1), (height >> mip_level).max(1)),
                    bind_group: None,
                });
            }
            let mip_states = builder.graph.alloc_slice_mut(&mip_states);

            let node = HiZBuildNode {
                feature: self,
                scene_depth,
                hiz_texture,
                init_bg: None,
                mips: mip_states,
            };

            (node, hiz_texture)
        })
    }

    fn ensure_layouts(&mut self, device: &wgpu::Device) {
        if self.init_layout.is_some() {
            return;
        }

        let init_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Hi-Z Init Layout"),
            entries: &[
                depth_texture_2d(0, wgpu::ShaderStages::COMPUTE),
                storage_texture(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::StorageTextureAccess::WriteOnly,
                    HIZ_FORMAT,
                    wgpu::TextureViewDimension::D2,
                ),
            ],
        });

        let downsample_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Hi-Z Downsample Layout"),
            entries: &[
                texture_2d(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                storage_texture(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::StorageTextureAccess::WriteOnly,
                    HIZ_FORMAT,
                    wgpu::TextureViewDimension::D2,
                ),
            ],
        });

        self.init_layout = Some(Tracked::new(init_layout));
        self.downsample_layout = Some(Tracked::new(downsample_layout));
    }

    fn ensure_pipelines(&mut self, ctx: &mut PrepareContext<'_>) {
        if self.init_pipeline.is_none() {
            let (module, shader_hash) = ctx.shader_manager.get_or_compile(
                ctx.device,
                ShaderSource::File("entry/utility/hiz/init"),
                &ShaderCompilationOptions::default(),
            );

            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("Hi-Z Init Pipeline Layout"),
                        bind_group_layouts: &[self.init_layout.as_deref()],
                        immediate_size: 0,
                    });

            self.init_pipeline = Some(ctx.pipeline_cache.get_or_create_compute(
                ctx.device,
                module,
                &pipeline_layout,
                &ComputePipelineKey::new(shader_hash),
                &wgpu::PipelineCompilationOptions::default(),
                "Hi-Z Init Pipeline",
            ));
        }

        if self.downsample_pipeline.is_none() {
            let (module, shader_hash) = ctx.shader_manager.get_or_compile(
                ctx.device,
                ShaderSource::File("entry/utility/hiz/downsample"),
                &ShaderCompilationOptions::default(),
            );

            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("Hi-Z Downsample Pipeline Layout"),
                        bind_group_layouts: &[self.downsample_layout.as_deref()],
                        immediate_size: 0,
                    });

            self.downsample_pipeline = Some(ctx.pipeline_cache.get_or_create_compute(
                ctx.device,
                module,
                &pipeline_layout,
                &ComputePipelineKey::new(shader_hash),
                &wgpu::PipelineCompilationOptions::default(),
                "Hi-Z Downsample Pipeline",
            ));
        }
    }
}

#[derive(Clone, Copy)]
struct HiZMipState {
    mip_level: u32,
    target_size: (u32, u32),
    bind_group: Option<PreparedBindGroupId>,
}

struct HiZBuildNode<'a> {
    feature: &'a mut HiZFeature,
    scene_depth: TextureNodeId,
    hiz_texture: TextureNodeId,
    init_bg: Option<PreparedBindGroupId>,
    mips: &'a mut [HiZMipState],
}

impl<'a> PassNode<'a> for HiZBuildNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.ensure_layouts(ctx.device);
        self.feature.ensure_pipelines(ctx);
        let init_layout = self
            .feature
            .init_layout
            .as_ref()
            .expect("Hi-Z init layout must exist after prepare");
        let downsample_layout = self
            .feature
            .downsample_layout
            .as_ref()
            .expect("Hi-Z downsample layout must exist after prepare");

        let mip0 = ctx
            .views
            .get_or_create_sub_view(
                self.hiz_texture,
                &SubViewKey {
                    base_mip: 0,
                    mip_count: Some(1),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    ..Default::default()
                },
            )
            .clone();

        self.init_bg = Some(
            ctx.build_bind_group(init_layout, Some("Hi-Z Init BG"))
                .bind_texture(0, self.scene_depth)
                .bind_graph_texture_view(1, self.hiz_texture, &mip0)
                .build(),
        );

        for mip in self.mips.iter_mut() {
            let src_view = ctx
                .views
                .get_or_create_sub_view(
                    self.hiz_texture,
                    &SubViewKey {
                        base_mip: mip.mip_level - 1,
                        mip_count: Some(1),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        ..Default::default()
                    },
                )
                .clone();
            let dst_view = ctx
                .views
                .get_or_create_sub_view(
                    self.hiz_texture,
                    &SubViewKey {
                        base_mip: mip.mip_level,
                        mip_count: Some(1),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        ..Default::default()
                    },
                )
                .clone();

            mip.bind_group = Some(
                ctx.build_bind_group(downsample_layout, Some("Hi-Z Downsample BG"))
                    .bind_graph_texture_view(0, self.hiz_texture, &src_view)
                    .bind_graph_texture_view(1, self.hiz_texture, &dst_view)
                    .build(),
            );
        }
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let init_pipeline_id = self
            .feature
            .init_pipeline
            .expect("Hi-Z init pipeline must exist after prepare");
        let downsample_pipeline_id = self
            .feature
            .downsample_pipeline
            .expect("Hi-Z downsample pipeline must exist after prepare");
        let hiz_texture = ctx.get_texture(self.hiz_texture);
        let full_w = hiz_texture.width();
        let full_h = hiz_texture.height();

        let mut init_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Hi-Z Init Compute"),
            timestamp_writes: None,
        });

        init_pass.set_pipeline(ctx.pipeline_cache.get_compute_pipeline(init_pipeline_id));
        init_pass.set_bind_group(
            0,
            ctx.resolve_prepared_bind_group(self.init_bg.expect("Hi-Z init BG missing")),
            &[],
        );
        init_pass.dispatch_workgroups(
            full_w.div_ceil(HIZ_WORKGROUP_SIZE),
            full_h.div_ceil(HIZ_WORKGROUP_SIZE),
            1,
        );
        drop(init_pass);

        for mip in self.mips.iter() {
            let mut downsample_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Hi-Z Downsample Compute"),
                timestamp_writes: None,
            });
            downsample_pass.set_pipeline(
                ctx.pipeline_cache
                    .get_compute_pipeline(downsample_pipeline_id),
            );
            downsample_pass.set_bind_group(
                0,
                ctx.resolve_prepared_bind_group(mip.bind_group.expect("Hi-Z mip BG missing")),
                &[],
            );
            downsample_pass.dispatch_workgroups(
                mip.target_size.0.div_ceil(HIZ_WORKGROUP_SIZE),
                mip.target_size.1.div_ceil(HIZ_WORKGROUP_SIZE),
                1,
            );
        }
    }
}

#[inline]
fn hiz_mip_count(width: u32, height: u32) -> u32 {
    let mut mip_count = 1;
    let mut max_dim = width.max(height).max(1);

    while max_dim > HIZ_MIN_MIP_SIZE {
        max_dim = max_dim.div_ceil(2);
        mip_count += 1;
    }

    mip_count
}

/// Each hierarchy cell covers exactly `2^mip` original viewport pixels.
/// Padding to the largest cell preserves this mapping even when a viewport
/// dimension is odd; native mip sizes round down and would otherwise drop its
/// final row/column. Padding is empty reverse-Z depth, never duplicated geometry.
fn hiz_extent(width: u32, height: u32) -> (u32, u32, u32) {
    let mip_count = hiz_mip_count(width, height);
    let cell_size = 1 << (mip_count - 1);
    // Native mip dimensions clamp to one. A narrow axis only needs padding to
    // its own next power of two, not to a cell sized for the other axis.
    let pad_axis = |dimension: u32| {
        let dimension = dimension.max(1);
        let alignment = cell_size.min(dimension.next_power_of_two());
        dimension.div_ceil(alignment) * alignment
    };
    (pad_axis(width), pad_axis(height), mip_count)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "hiz_build_tests.rs"]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::{hiz_extent, hiz_mip_count};

    #[test]
    fn extends_mip_chain_until_minimum_size() {
        assert_eq!(hiz_mip_count(1, 1), 1);
        assert_eq!(hiz_mip_count(17, 17), 2);
        assert_eq!(hiz_mip_count(64, 32), 3);
        assert_eq!(hiz_mip_count(1920, 1080), 8);
        assert_eq!(hiz_mip_count(3840, 2160), 9);
    }

    #[test]
    fn viewport_edges_remain_inside_every_native_mip() {
        for (width, height) in [
            (1, 1),
            (17, 13),
            (1920, 1080),
            (1919, 1079),
            (3840, 2160),
            (1, 16384),
            (16384, 1),
            (17, 16384),
        ] {
            let (padded_width, padded_height, levels) = hiz_extent(width, height);
            for level in 0..levels {
                assert!(((width - 1) >> level) < (padded_width >> level).max(1));
                assert!(((height - 1) >> level) < (padded_height >> level).max(1));
                assert_eq!(
                    padded_width % (1 << level).min(padded_width.next_power_of_two()),
                    0
                );
                assert_eq!(
                    padded_height % (1 << level).min(padded_height.next_power_of_two()),
                    0
                );
            }
        }
        assert_eq!(hiz_extent(1920, 1080), (1920, 1152, 8));
        assert_eq!(hiz_extent(1, 16384), (1, 16384, 11));
        assert_eq!(hiz_extent(16384, 17), (16384, 32, 11));
    }
}
