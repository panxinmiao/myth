//! Portable Gaussian shadow-caster raster stage.
//!
//! Shadow-view preprocessing produces one independently compacted Gaussian
//! workset per physical shadow-map layer. This stage appends those worksets to
//! the mesh shadow atlases in-place through RDG SSA aliases. Both directional /
//! spot shadows and point-light cube faces are ordinary `Depth32Float` 2D
//! array layers; cube sampling is a property of the later consumer view.

use smallvec::SmallVec;

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
use std::fmt;
#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
use std::sync::Arc;

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
use parking_lot::Mutex;

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::{Tracked, binding_layout};
use crate::graph::composer::GraphBuilderContext;
#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
use crate::graph::core::graph::FrameOwnerId;
use crate::graph::core::{ExecuteContext, PassNode, PrepareContext, TextureNodeId};
use crate::graph::passes::gaussian_splatting::{
    GaussianShadowProjectionOutputs, GaussianShadowProjectionViewOutput,
};
use crate::graph::passes::shadow::ShadowOutput;
use crate::pipeline::{
    DepthStencilKey, FullscreenPipelineKey, PipelineCache, RenderPipelineId,
    ShaderCompilationOptions, ShaderManager, ShaderSource,
};

const SHADOW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Opaque identity for one opt-in native Gaussian shadow-atlas readback.
///
/// This benchmark seam is deliberately native-only. The production renderer
/// owns no recorder, staging Buffer, or atlas `COPY_SRC` usage until a caller
/// explicitly requests a sample.
#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GaussianShadowAtlasReadbackRequestId(u64);

/// One tightly packed `Depth32Float` shadow atlas.
///
/// Layers are stored in increasing array-layer order, followed by rows from
/// top to bottom. Every texel contributes exactly four bytes; WebGPU's
/// transfer-row padding has already been removed.
#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianShadowAtlasDepthReadback {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub depth_bytes: Vec<u8>,
}

/// Submission-bound readback of the final mesh + Gaussian shadow atlases.
#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianShadowAtlasReadback {
    pub submitted_frame: u64,
    pub shadow_2d: Option<GaussianShadowAtlasDepthReadback>,
    pub shadow_cube: Option<GaussianShadowAtlasDepthReadback>,
}

/// Failure to start or finish a native Gaussian shadow-atlas readback.
#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GaussianShadowAtlasReadbackError {
    NotInitialized,
    Busy,
    UnknownRequest,
    MapFailed(String),
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl fmt::Display for GaussianShadowAtlasReadbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInitialized => write!(f, "renderer is not initialized"),
            Self::Busy => write!(f, "a Gaussian shadow-atlas readback is already pending"),
            Self::UnknownRequest => {
                write!(f, "Gaussian shadow-atlas readback request is not active")
            }
            Self::MapFailed(message) => {
                write!(
                    f,
                    "Gaussian shadow-atlas readback mapping failed: {message}"
                )
            }
        }
    }
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl std::error::Error for GaussianShadowAtlasReadbackError {}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[derive(Clone, Copy, Debug)]
struct GaussianShadowAtlasCopyLayout {
    offset: u64,
    width: u32,
    height: u32,
    layers: u32,
    unpadded_bytes_per_row: u32,
    padded_bytes_per_row: u32,
    buffer_size: u64,
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl GaussianShadowAtlasCopyLayout {
    fn new(desc: crate::graph::core::TextureDesc, offset: u64) -> Option<Self> {
        if desc.format != SHADOW_DEPTH_FORMAT
            || desc.dimension != wgpu::TextureDimension::D2
            || desc.sample_count != 1
            || desc.size.width == 0
            || desc.size.height == 0
            || desc.size.depth_or_array_layers == 0
        {
            return None;
        }
        let unpadded_bytes_per_row = desc.size.width.checked_mul(4)?;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row
            .checked_add(alignment - 1)?
            .checked_div(alignment)?
            .checked_mul(alignment)?;
        let rows =
            u64::from(desc.size.height).checked_mul(u64::from(desc.size.depth_or_array_layers))?;
        let buffer_size = u64::from(padded_bytes_per_row).checked_mul(rows)?;
        let _ = usize::try_from(buffer_size).ok()?;
        Some(Self {
            offset,
            width: desc.size.width,
            height: desc.size.height,
            layers: desc.size.depth_or_array_layers,
            unpadded_bytes_per_row,
            padded_bytes_per_row,
            buffer_size,
        })
    }

    fn logical_size(self) -> Option<usize> {
        usize::try_from(self.unpadded_bytes_per_row)
            .ok()?
            .checked_mul(usize::try_from(self.height).ok()?)?
            .checked_mul(usize::try_from(self.layers).ok()?)
    }
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[derive(Clone, Copy, Debug)]
struct GaussianShadowAtlasCopyLayouts {
    shadow_2d: Option<GaussianShadowAtlasCopyLayout>,
    shadow_cube: Option<GaussianShadowAtlasCopyLayout>,
    buffer_size: u64,
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl GaussianShadowAtlasCopyLayouts {
    fn new(
        shadow_2d: Option<crate::graph::core::TextureDesc>,
        shadow_cube: Option<crate::graph::core::TextureDesc>,
    ) -> Option<Self> {
        let shadow_2d = shadow_2d.and_then(|desc| GaussianShadowAtlasCopyLayout::new(desc, 0));
        let d2_size = shadow_2d.map_or(0, |layout| layout.buffer_size);
        let shadow_cube =
            shadow_cube.and_then(|desc| GaussianShadowAtlasCopyLayout::new(desc, d2_size));
        let buffer_size =
            d2_size.checked_add(shadow_cube.map_or(0, |layout| layout.buffer_size))?;
        (buffer_size != 0).then_some(Self {
            shadow_2d,
            shadow_cube,
            buffer_size,
        })
    }
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
struct GaussianShadowAtlasReadbackTransfer {
    buffer: wgpu::Buffer,
    layouts: GaussianShadowAtlasCopyLayouts,
    encoded: bool,
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
enum GaussianShadowAtlasReadbackState {
    Idle,
    Pending(GaussianShadowAtlasReadbackRequestId),
    InGraph(GaussianShadowAtlasReadbackRequestId),
    Mapping(GaussianShadowAtlasReadbackRequestId),
    Ready(
        GaussianShadowAtlasReadbackRequestId,
        Result<GaussianShadowAtlasReadback, GaussianShadowAtlasReadbackError>,
    ),
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
struct GaussianShadowAtlasReadbackQueue {
    next_id: u64,
    state: Arc<Mutex<GaussianShadowAtlasReadbackState>>,
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl Default for GaussianShadowAtlasReadbackQueue {
    fn default() -> Self {
        Self {
            next_id: 1,
            state: Arc::new(Mutex::new(GaussianShadowAtlasReadbackState::Idle)),
        }
    }
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl GaussianShadowAtlasReadbackQueue {
    fn request(
        &mut self,
    ) -> Result<GaussianShadowAtlasReadbackRequestId, GaussianShadowAtlasReadbackError> {
        let mut state = self.state.lock();
        if !matches!(*state, GaussianShadowAtlasReadbackState::Idle) {
            return Err(GaussianShadowAtlasReadbackError::Busy);
        }
        let id = GaussianShadowAtlasReadbackRequestId(self.next_id);
        self.next_id = self.next_id.checked_add(1).unwrap_or(1);
        *state = GaussianShadowAtlasReadbackState::Pending(id);
        Ok(id)
    }

    fn begin_sample(&self, submitted_frame: u64) -> Option<GaussianShadowAtlasReadbackSample> {
        let mut state = self.state.lock();
        let GaussianShadowAtlasReadbackState::Pending(id) = *state else {
            return None;
        };
        *state = GaussianShadowAtlasReadbackState::InGraph(id);
        drop(state);
        Some(GaussianShadowAtlasReadbackSample {
            inner: Arc::new(GaussianShadowAtlasReadbackSampleInner {
                state: Arc::clone(&self.state),
                id,
                submitted_frame,
                transfer: Mutex::new(None),
            }),
        })
    }

    fn try_take(
        &self,
        request: GaussianShadowAtlasReadbackRequestId,
    ) -> Result<Option<GaussianShadowAtlasReadback>, GaussianShadowAtlasReadbackError> {
        let mut state = self.state.lock();
        let matches_active = match &*state {
            GaussianShadowAtlasReadbackState::Pending(id)
            | GaussianShadowAtlasReadbackState::InGraph(id)
            | GaussianShadowAtlasReadbackState::Mapping(id) => *id == request,
            GaussianShadowAtlasReadbackState::Ready(id, _) => *id == request,
            GaussianShadowAtlasReadbackState::Idle => false,
        };
        if !matches_active {
            return Err(GaussianShadowAtlasReadbackError::UnknownRequest);
        }
        if !matches!(*state, GaussianShadowAtlasReadbackState::Ready(_, _)) {
            return Ok(None);
        }
        let GaussianShadowAtlasReadbackState::Ready(_, result) =
            std::mem::replace(&mut *state, GaussianShadowAtlasReadbackState::Idle)
        else {
            unreachable!();
        };
        result.map(Some)
    }
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
struct GaussianShadowAtlasReadbackSampleInner {
    state: Arc<Mutex<GaussianShadowAtlasReadbackState>>,
    id: GaussianShadowAtlasReadbackRequestId,
    submitted_frame: u64,
    transfer: Mutex<Option<GaussianShadowAtlasReadbackTransfer>>,
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl Drop for GaussianShadowAtlasReadbackSampleInner {
    fn drop(&mut self) {
        let mut state = self.state.lock();
        if matches!(
            *state,
            GaussianShadowAtlasReadbackState::InGraph(id) if id == self.id
        ) {
            *state = GaussianShadowAtlasReadbackState::Pending(self.id);
        }
    }
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
#[derive(Clone)]
pub(crate) struct GaussianShadowAtlasReadbackSample {
    inner: Arc<GaussianShadowAtlasReadbackSampleInner>,
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl GaussianShadowAtlasReadbackSample {
    fn prepare(&self, device: &wgpu::Device, layouts: GaussianShadowAtlasCopyLayouts) {
        let mut transfer = self.inner.transfer.lock();
        assert!(
            transfer.is_none(),
            "Gaussian shadow-atlas readback was prepared twice"
        );
        *transfer = Some(GaussianShadowAtlasReadbackTransfer {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Gaussian Shadow Atlas Readback"),
                size: layouts.buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            layouts,
            encoded: false,
        });
    }

    fn encode(
        &self,
        ctx: &ExecuteContext,
        encoder: &mut wgpu::CommandEncoder,
        shadow_2d: Option<TextureNodeId>,
        shadow_cube: Option<TextureNodeId>,
    ) {
        let mut transfer = self.inner.transfer.lock();
        let transfer = transfer
            .as_mut()
            .expect("Gaussian shadow-atlas readback missing after prepare");
        for (atlas, layout) in [
            (shadow_2d, transfer.layouts.shadow_2d),
            (shadow_cube, transfer.layouts.shadow_cube),
        ] {
            let (Some(atlas), Some(layout)) = (atlas, layout) else {
                continue;
            };
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: ctx.get_texture(atlas),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &transfer.buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: layout.offset,
                        bytes_per_row: Some(layout.padded_bytes_per_row),
                        rows_per_image: Some(layout.height),
                    },
                },
                wgpu::Extent3d {
                    width: layout.width,
                    height: layout.height,
                    depth_or_array_layers: layout.layers,
                },
            );
        }
        transfer.encoded = true;
    }

    pub(crate) fn map_after_submit(&self) {
        let Some(transfer) = self.inner.transfer.lock().take() else {
            self.restore_pending_after_unencoded_submission();
            return;
        };
        if !transfer.encoded {
            self.restore_pending_after_unencoded_submission();
            return;
        }
        {
            let mut state = self.inner.state.lock();
            if !matches!(
                *state,
                GaussianShadowAtlasReadbackState::InGraph(id) if id == self.inner.id
            ) {
                return;
            }
            *state = GaussianShadowAtlasReadbackState::Mapping(self.inner.id);
        }
        let state = Arc::clone(&self.inner.state);
        let id = self.inner.id;
        let submitted_frame = self.inner.submitted_frame;
        let readback = transfer.buffer.clone();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let result = result
                .map_err(|error| GaussianShadowAtlasReadbackError::MapFailed(error.to_string()))
                .map(|()| extract_shadow_atlas_readback(&transfer, submitted_frame));
            if result.is_ok() {
                transfer.buffer.unmap();
            }
            let mut state = state.lock();
            if matches!(*state, GaussianShadowAtlasReadbackState::Mapping(active) if active == id) {
                *state = GaussianShadowAtlasReadbackState::Ready(id, result);
            }
        });
    }

    fn restore_pending_after_unencoded_submission(&self) {
        let mut state = self.inner.state.lock();
        if matches!(
            *state,
            GaussianShadowAtlasReadbackState::InGraph(id) if id == self.inner.id
        ) {
            *state = GaussianShadowAtlasReadbackState::Pending(self.inner.id);
        }
    }
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
fn extract_shadow_atlas_readback(
    transfer: &GaussianShadowAtlasReadbackTransfer,
    submitted_frame: u64,
) -> GaussianShadowAtlasReadback {
    let mapped = transfer.buffer.slice(..).get_mapped_range();
    let extract = |layout: GaussianShadowAtlasCopyLayout| {
        let mut depth_bytes = Vec::with_capacity(
            layout
                .logical_size()
                .expect("validated Gaussian shadow-atlas dimensions fit usize"),
        );
        for layer in 0..layout.layers {
            let layer_offset = u64::from(layer)
                * u64::from(layout.height)
                * u64::from(layout.padded_bytes_per_row);
            for row in 0..layout.height {
                let start = layout.offset
                    + layer_offset
                    + u64::from(row) * u64::from(layout.padded_bytes_per_row);
                let start = usize::try_from(start)
                    .expect("validated Gaussian shadow-atlas offset fits usize");
                let end = start + layout.unpadded_bytes_per_row as usize;
                depth_bytes.extend_from_slice(&mapped[start..end]);
            }
        }
        GaussianShadowAtlasDepthReadback {
            width: layout.width,
            height: layout.height,
            layers: layout.layers,
            depth_bytes,
        }
    };
    let output = GaussianShadowAtlasReadback {
        submitted_frame,
        shadow_2d: transfer.layouts.shadow_2d.map(extract),
        shadow_cube: transfer.layouts.shadow_cube.map(extract),
    };
    drop(mapped);
    output
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GaussianShadowRasterPipelineKey {
    shader_identity: u64,
}

#[derive(Default)]
struct GaussianShadowRasterResources {
    pipeline: Option<RenderPipelineId>,
    pipeline_key: Option<GaussianShadowRasterPipelineKey>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

impl GaussianShadowRasterResources {
    fn ensure_pipeline(&mut self, ctx: &mut PrepareContext<'_>) -> RenderPipelineId {
        self.ensure_pipeline_with_interfaces(ctx.device, ctx.shader_manager, ctx.pipeline_cache)
    }

    /// Production pipeline factory shared with the actual-WGPU ABI test.
    fn ensure_pipeline_with_interfaces(
        &mut self,
        device: &wgpu::Device,
        shader_manager: &mut ShaderManager,
        pipeline_cache: &mut PipelineCache,
    ) -> RenderPipelineId {
        let shader_options = ShaderCompilationOptions::default();
        let source = ShaderSource::File("entry/utility/3dgs/gaussian_shadow");
        let shader_identity = shader_manager.pipeline_shader_hash(source, &shader_options);
        let key = GaussianShadowRasterPipelineKey { shader_identity };
        if self.pipeline_key == Some(key)
            && let Some(pipeline) = self.pipeline
        {
            return pipeline;
        }

        let (module, shader_hash) = shader_manager.get_or_compile(device, source, &shader_options);
        let canonical = FullscreenPipelineKey::fullscreen(
            shader_hash,
            SmallVec::new(),
            Some(DepthStencilKey::from(wgpu::DepthStencilState {
                format: SHADOW_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })),
        )
        .with_topology(wgpu::PrimitiveTopology::TriangleStrip);

        // D2 and cube nodes deliberately own independent mutable resource
        // slots so both can coexist in one graph. If the second slot hits the
        // shared pipeline cache, recover the layout that created that exact
        // pipeline instead of manufacturing a merely equivalent layout.
        if let Some(pipeline) = pipeline_cache.get_fullscreen_pipeline_id(&canonical) {
            self.layout = Some(pipeline_cache.get_tracked_layout(pipeline, 0).clone());
            self.pipeline = Some(pipeline);
            self.pipeline_key = Some(key);
            return pipeline;
        }

        let layout = Tracked::new(device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("GS Shadow Raster"),
                entries: &[
                    binding_layout::storage_buffer(0, wgpu::ShaderStages::VERTEX, true),
                    binding_layout::storage_buffer(1, wgpu::ShaderStages::VERTEX, true),
                ],
            },
        ));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GS Shadow Raster Pipeline Layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = pipeline_cache.get_or_create_fullscreen(
            device,
            module,
            &pipeline_layout,
            &canonical,
            "GS Shadow Raster Pipeline",
        );
        pipeline_cache.register_render_layouts(pipeline, smallvec::smallvec![layout.clone()]);
        self.layout = Some(layout);
        self.pipeline = Some(pipeline);
        self.pipeline_key = Some(key);
        pipeline
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.layout
            .as_ref()
            .expect("GS shadow raster layout missing after prepare")
    }
}

/// Appends Gaussian casters to the mesh-owned 2D and cube shadow atlases.
///
/// The two resource slots are intentionally independent: RDG retains mutable
/// references to live pass nodes for the entire frame attempt, so sharing one
/// mutable pipeline slot between the two nodes would violate Rust aliasing.
#[derive(Default)]
pub struct GaussianShadowRasterFeature {
    d2: GaussianShadowRasterResources,
    cube: GaussianShadowRasterResources,
    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    atlas_readback: Option<GaussianShadowAtlasReadbackQueue>,
}

impl GaussianShadowRasterFeature {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    pub(crate) fn request_atlas_readback(
        &mut self,
    ) -> Result<GaussianShadowAtlasReadbackRequestId, GaussianShadowAtlasReadbackError> {
        self.atlas_readback
            .get_or_insert_with(GaussianShadowAtlasReadbackQueue::default)
            .request()
    }

    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    pub(crate) fn try_take_atlas_readback(
        &self,
        request: GaussianShadowAtlasReadbackRequestId,
    ) -> Result<Option<GaussianShadowAtlasReadback>, GaussianShadowAtlasReadbackError> {
        self.atlas_readback.as_ref().map_or_else(
            || Err(GaussianShadowAtlasReadbackError::UnknownRequest),
            |queue| queue.try_take(request),
        )
    }

    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    pub(crate) fn begin_atlas_readback_sample(
        &self,
        submitted_frame: u64,
    ) -> Option<GaussianShadowAtlasReadbackSample> {
        self.atlas_readback
            .as_ref()
            .and_then(|queue| queue.begin_sample(submitted_frame))
    }

    /// Register zero, one, or two in-place atlas raster passes.
    ///
    /// A missing projection (native casting disabled), an empty projected
    /// workset, or a missing mesh atlas is a cold path: no pass, bind group, or
    /// GPU resource is registered for that family. Unmodified atlas IDs are
    /// forwarded unchanged.
    pub(crate) fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        projection: Option<GaussianShadowProjectionOutputs<'a>>,
        shadows: ShadowOutput,
        #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))] readback: Option<
            &GaussianShadowAtlasReadbackSample,
        >,
    ) -> ShadowOutput {
        let Some(projection) = projection else {
            return shadows;
        };
        if projection.views.is_empty() {
            return shadows;
        }

        let ShadowOutput {
            shadow_2d,
            shadow_cube,
        } = shadows;
        let Self {
            d2,
            cube,
            #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
                atlas_readback: _,
        } = self;
        let shadows = ShadowOutput {
            shadow_2d: add_family_to_graph(d2, ctx, projection.views, shadow_2d, false),
            shadow_cube: add_family_to_graph(cube, ctx, projection.views, shadow_cube, true),
        };
        #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
        if let Some(readback) = readback {
            add_atlas_readback_to_graph(ctx, &shadows, readback);
        }
        shadows
    }
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
fn add_atlas_readback_to_graph<'a>(
    ctx: &mut GraphBuilderContext<'a, '_>,
    shadows: &ShadowOutput,
    sample: &GaussianShadowAtlasReadbackSample,
) {
    let shadow_2d_desc = shadows.shadow_2d.map(|atlas| ctx.graph.texture_desc(atlas));
    let shadow_cube_desc = shadows
        .shadow_cube
        .map(|atlas| ctx.graph.texture_desc(atlas));
    for desc in [shadow_2d_desc, shadow_cube_desc].into_iter().flatten() {
        assert!(
            desc.usage.contains(wgpu::TextureUsages::COPY_SRC),
            "requested Gaussian shadow-atlas readback is missing COPY_SRC usage"
        );
    }
    let Some(layouts) = GaussianShadowAtlasCopyLayouts::new(shadow_2d_desc, shadow_cube_desc)
    else {
        return;
    };
    let sample = ctx.graph.stage_owned_shared_state(sample.clone());
    ctx.graph.add_pass("GS_Shadow_Atlas_Readback", |builder| {
        if let Some(atlas) = shadows.shadow_2d {
            builder.read_texture(atlas);
        }
        if let Some(atlas) = shadows.shadow_cube {
            builder.read_texture(atlas);
        }
        builder.mark_side_effect();
        (
            GaussianShadowAtlasReadbackPassNode {
                sample,
                shadow_2d: shadows.shadow_2d,
                shadow_cube: shadows.shadow_cube,
                layouts,
            },
            (),
        )
    });
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
struct GaussianShadowAtlasReadbackPassNode {
    sample: FrameOwnerId<GaussianShadowAtlasReadbackSample>,
    shadow_2d: Option<TextureNodeId>,
    shadow_cube: Option<TextureNodeId>,
    layouts: GaussianShadowAtlasCopyLayouts,
}

#[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
impl PassNode<'_> for GaussianShadowAtlasReadbackPassNode {
    fn prepare(&mut self, ctx: &mut PrepareContext<'_>) {
        ctx.resolve_owned_shared_state(self.sample)
            .prepare(ctx.device, self.layouts);
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        ctx.resolve_owned_shared_state(self.sample).encode(
            ctx,
            encoder,
            self.shadow_2d,
            self.shadow_cube,
        );
    }
}

#[derive(Clone, Copy)]
struct GaussianShadowRasterViewState {
    view: GaussianShadowProjectionViewOutput,
    bind_group: Option<PreparedBindGroupId>,
}

fn add_family_to_graph<'a>(
    resources: &'a mut GaussianShadowRasterResources,
    ctx: &mut GraphBuilderContext<'a, '_>,
    projection_views: &[GaussianShadowProjectionViewOutput],
    atlas: Option<TextureNodeId>,
    is_cube: bool,
) -> Option<TextureNodeId> {
    let atlas = atlas?;
    let mut states = SmallVec::<[GaussianShadowRasterViewState; 16]>::new();
    states.extend(
        projection_views
            .iter()
            .copied()
            .filter(|view| view.is_cube == is_cube)
            .map(|view| GaussianShadowRasterViewState {
                view,
                bind_group: None,
            }),
    );
    if states.is_empty() {
        return Some(atlas);
    }

    validate_atlas_views(ctx, atlas, &states, is_cube);
    let states = ctx.graph.alloc_slice_mut(&states);
    let (pass_name, alias_name) = if is_cube {
        ("GS_Shadow_Cube_Raster", "Shadow_Cube_With_GS")
    } else {
        ("GS_Shadow_2D_Raster", "Shadow_2D_With_GS")
    };
    Some(ctx.graph.add_pass(pass_name, |builder| {
        for state in states.iter() {
            builder.read_buffer(state.view.splats);
            builder.read_buffer(state.view.surface_attributes);
            builder.read_buffer(state.view.draw_indirect);
        }
        let atlas = builder.mutate_texture(atlas, alias_name);
        (
            GaussianShadowRasterPassNode {
                resources,
                pipeline: None,
                views: states,
                atlas,
                is_cube,
            },
            atlas,
        )
    }))
}

fn validate_atlas_views(
    ctx: &GraphBuilderContext<'_, '_>,
    atlas: TextureNodeId,
    views: &[GaussianShadowRasterViewState],
    is_cube: bool,
) {
    let desc = ctx.graph.texture_desc(atlas);
    assert_eq!(
        desc.format, SHADOW_DEPTH_FORMAT,
        "Gaussian shadow raster requires a Depth32Float atlas"
    );
    assert_eq!(
        desc.dimension,
        wgpu::TextureDimension::D2,
        "Gaussian shadow raster requires a physical 2D-array atlas"
    );
    assert_eq!(
        desc.sample_count, 1,
        "Gaussian shadow raster does not support multisampled shadow atlases"
    );
    assert!(
        desc.usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT),
        "Gaussian shadow atlas is missing RENDER_ATTACHMENT usage"
    );

    for (index, state) in views.iter().enumerate() {
        let view = state.view;
        assert_eq!(view.is_cube, is_cube);
        assert!(
            view.texture_layer_index < desc.size.depth_or_array_layers,
            "Gaussian shadow texture layer {} exceeds atlas layer count {}",
            view.texture_layer_index,
            desc.size.depth_or_array_layers
        );
        assert!(
            view.attachment_resolution > 0
                && view.attachment_resolution <= desc.size.width
                && view.attachment_resolution <= desc.size.height,
            "Gaussian shadow view resolution exceeds its atlas"
        );
        assert!(
            views[..index]
                .iter()
                .all(|prior| prior.view.texture_layer_index != view.texture_layer_index),
            "two Gaussian shadow worksets target texture layer {}",
            view.texture_layer_index
        );
    }
}

struct GaussianShadowRasterPassNode<'a> {
    resources: &'a mut GaussianShadowRasterResources,
    pipeline: Option<RenderPipelineId>,
    views: &'a mut [GaussianShadowRasterViewState],
    atlas: TextureNodeId,
    is_cube: bool,
}

impl<'a> PassNode<'a> for GaussianShadowRasterPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.pipeline = Some(self.resources.ensure_pipeline(ctx));
        let layout = self.resources.layout().clone();
        for state in self.views.iter_mut() {
            state.bind_group = Some(
                ctx.build_bind_group(&layout, Some("GS Shadow Raster BG"))
                    .bind_buffer(0, state.view.splats)
                    .bind_buffer(1, state.view.surface_attributes)
                    .build(),
            );
        }
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let pipeline = ctx.pipeline_cache.get_render_pipeline(
            self.pipeline
                .expect("GS shadow raster pipeline missing after prepare"),
        );
        let texture = ctx.get_texture(self.atlas);
        for state in self.views.iter() {
            let layer_view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(if self.is_cube {
                    "GS Shadow Cube Face"
                } else {
                    "GS Shadow 2D Layer"
                }),
                format: Some(SHADOW_DEPTH_FORMAT),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: state.view.texture_layer_index,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if self.is_cube {
                    "GS Shadow Cube Raster"
                } else {
                    "GS Shadow 2D Raster"
                }),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &layer_view,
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(
                0,
                ctx.resolve_prepared_bind_group(
                    state
                        .bind_group
                        .expect("GS shadow raster bind group missing after prepare"),
                ),
                &[],
            );
            pass.draw_indirect(ctx.get_buffer(state.view.draw_indirect), 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Vec3};

    use crate::core::view::RasterProjectionView;
    use crate::graph::core::graph::FrameConfig;
    use crate::graph::core::{
        BufferDesc, BufferNodeId, FrameArena, GraphStorage, RenderGraph, TextureDesc,
    };
    use crate::graph::passes::gaussian_splatting::{
        GaussianShadowFamilyKey, GaussianShadowWorksetStats,
    };

    struct TestNode;

    impl PassNode<'_> for TestNode {
        fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}
    }

    #[derive(Clone, Copy)]
    struct TestProjectionBuffers {
        splats: BufferNodeId,
        surface_attributes: BufferNodeId,
        draw_indirect: BufferNodeId,
    }

    fn frame_config() -> FrameConfig {
        FrameConfig {
            width: 64,
            height: 64,
            depth_format: SHADOW_DEPTH_FORMAT,
            msaa_samples: 1,
            surface_format: wgpu::TextureFormat::Bgra8UnormSrgb,
            hdr_format: crate::HDR_TEXTURE_FORMAT,
        }
    }

    fn shadow_texture_desc(layers: u32) -> TextureDesc {
        TextureDesc::new(
            64,
            64,
            layers,
            1,
            1,
            wgpu::TextureDimension::D2,
            SHADOW_DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        )
    }

    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    #[test]
    fn shadow_atlas_readback_is_lazy_and_retries_abandoned_or_unencoded_attempts() {
        let feature = GaussianShadowRasterFeature::new();
        assert!(
            feature.atlas_readback.is_none(),
            "idle production features must not allocate a benchmark recorder"
        );

        let mut queue = GaussianShadowAtlasReadbackQueue::default();
        let request = queue.request().expect("first request must succeed");
        assert_eq!(queue.request(), Err(GaussianShadowAtlasReadbackError::Busy));

        let abandoned = queue.begin_sample(10).expect("pending sample missing");
        drop(abandoned);
        assert_eq!(queue.try_take(request), Ok(None));

        let dpe_empty = queue
            .begin_sample(11)
            .expect("abandoned sample did not return to pending");
        dpe_empty.map_after_submit();
        drop(dpe_empty);
        assert_eq!(queue.try_take(request), Ok(None));
        assert!(
            queue.begin_sample(12).is_some(),
            "an unencoded submitted attempt must retry instead of publishing stale bytes"
        );
    }

    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
    #[test]
    fn shadow_atlas_copy_layout_combines_dynamic_layers_without_logical_padding() {
        let mut d2 = shadow_texture_desc(3);
        d2.size.width = 65;
        d2.size.height = 7;
        let mut cube = shadow_texture_desc(12);
        cube.size.width = 33;
        cube.size.height = 5;
        let layouts = GaussianShadowAtlasCopyLayouts::new(Some(d2), Some(cube)).unwrap();
        let d2 = layouts.shadow_2d.unwrap();
        let cube = layouts.shadow_cube.unwrap();
        assert_eq!(d2.unpadded_bytes_per_row, 260);
        assert_eq!(d2.padded_bytes_per_row, 512);
        assert_eq!(d2.logical_size(), Some(65 * 7 * 3 * 4));
        assert_eq!(cube.offset, d2.buffer_size);
        assert_eq!(cube.unpadded_bytes_per_row, 132);
        assert_eq!(cube.padded_bytes_per_row, 256);
        assert_eq!(cube.logical_size(), Some(33 * 5 * 12 * 4));
        assert_eq!(layouts.buffer_size, d2.buffer_size + cube.buffer_size);
    }

    fn test_projection_view(
        buffers: TestProjectionBuffers,
        family_index: u32,
        family_key: GaussianShadowFamilyKey,
        view_layer_index: u32,
        texture_layer_index: u32,
        is_cube: bool,
    ) -> GaussianShadowProjectionViewOutput {
        GaussianShadowProjectionViewOutput {
            family_index,
            family_key,
            is_cube,
            view_layer_index,
            texture_layer_index,
            raster_projection: RasterProjectionView {
                view: Mat4::IDENTITY,
                projection: Mat4::IDENTITY,
                eye: Vec3::ZERO,
                viewport_size: (64, 64),
                standard_z: true,
            },
            attachment_resolution: 64,
            splats: buffers.splats,
            surface_attributes: buffers.surface_attributes,
            draw_indirect: buffers.draw_indirect,
        }
    }

    fn add_projection_buffers(
        graph: &mut RenderGraph<'_>,
        count: usize,
    ) -> Vec<TestProjectionBuffers> {
        graph.add_pass("GS_Shadow_Projection", |builder| {
            let mut outputs = Vec::with_capacity(count);
            for _ in 0..count {
                outputs.push(TestProjectionBuffers {
                    splats: builder.create_buffer(
                        "GS_Shadow_Splats",
                        BufferDesc::new(32, wgpu::BufferUsages::STORAGE),
                    ),
                    surface_attributes: builder.create_buffer(
                        "GS_Shadow_Surface",
                        BufferDesc::new(16, wgpu::BufferUsages::STORAGE),
                    ),
                    draw_indirect: builder.create_buffer(
                        "GS_Shadow_Draw_Indirect",
                        BufferDesc::new(16, wgpu::BufferUsages::INDIRECT),
                    ),
                });
            }
            (TestNode, outputs)
        })
    }

    #[test]
    fn raster_aliases_mesh_atlases_and_preserves_exact_point_face_layers() {
        let mut feature = GaussianShadowRasterFeature::new();
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let d2_atlas = graph.add_pass("Shadow_2D_Pass", |builder| {
            let texture = builder.create_texture("Shadow_2D_Array", shadow_texture_desc(2));
            (TestNode, texture)
        });
        let cube_atlas = graph.add_pass("Shadow_Cube_Pass", |builder| {
            let texture = builder.create_texture("Shadow_Cube_Array", shadow_texture_desc(6));
            (TestNode, texture)
        });
        let buffers = add_projection_buffers(&mut graph, 8);
        let mut views = vec![
            test_projection_view(
                buffers[0],
                0,
                GaussianShadowFamilyKey::Directional(10),
                3,
                0,
                false,
            ),
            test_projection_view(
                buffers[1],
                1,
                GaussianShadowFamilyKey::Spot(20),
                0,
                1,
                false,
            ),
        ];
        views.extend((0..6).map(|face| {
            test_projection_view(
                buffers[2 + face as usize],
                2,
                GaussianShadowFamilyKey::Point(30),
                face,
                face,
                true,
            )
        }));
        let views = graph.alloc_slice(&views);
        let projection = GaussianShadowProjectionOutputs {
            families: &[],
            views,
            stats: GaussianShadowWorksetStats::default(),
        };
        let outputs = {
            let config = frame_config();
            let mut ctx = GraphBuilderContext::new(&mut graph, &config, 0);
            feature.add_to_graph(
                &mut ctx,
                Some(projection),
                ShadowOutput {
                    shadow_2d: Some(d2_atlas),
                    shadow_cube: Some(cube_atlas),
                },
                #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
                None,
            )
        };
        graph.add_pass("Shadow_Consumer", |builder| {
            builder.read_texture(outputs.shadow_2d.expect("2D alias missing"));
            builder.read_texture(outputs.shadow_cube.expect("cube alias missing"));
            builder.mark_side_effect();
            (TestNode, ())
        });

        graph.compile_topology();
        let live = graph
            .storage
            .execution_queue
            .iter()
            .map(|&index| graph.storage.passes[index].name)
            .collect::<Vec<_>>();
        for expected in [
            "Shadow_2D_Pass",
            "Shadow_Cube_Pass",
            "GS_Shadow_Projection",
            "GS_Shadow_2D_Raster",
            "GS_Shadow_Cube_Raster",
            "Shadow_Consumer",
        ] {
            assert!(live.contains(&expected), "missing live pass {expected}");
        }

        let d2_root = &graph.storage.resources[d2_atlas.index() as usize];
        let d2_alias_id = outputs.shadow_2d.expect("2D alias missing");
        let d2_alias = &graph.storage.resources[d2_alias_id.index() as usize];
        assert_eq!(d2_alias.alias_of, Some(d2_atlas.erase()));
        assert_eq!(
            d2_root
                .producer
                .map(|index| graph.storage.passes[index].name),
            Some("Shadow_2D_Pass")
        );
        assert_eq!(
            d2_alias
                .producer
                .map(|index| graph.storage.passes[index].name),
            Some("GS_Shadow_2D_Raster")
        );
        assert_eq!(
            graph
                .storage
                .resource_consumers(d2_atlas.index() as usize)
                .map(|index| graph.storage.passes[index].name)
                .collect::<Vec<_>>(),
            ["GS_Shadow_2D_Raster"]
        );
        assert_eq!(
            graph
                .storage
                .resource_consumers(d2_alias_id.index() as usize)
                .map(|index| graph.storage.passes[index].name)
                .collect::<Vec<_>>(),
            ["Shadow_Consumer"]
        );

        let cube_alias_id = outputs.shadow_cube.expect("cube alias missing");
        assert_eq!(
            graph.storage.resources[cube_alias_id.index() as usize].alias_of,
            Some(cube_atlas.erase())
        );
        let cube_node_index = graph
            .storage
            .passes
            .iter()
            .position(|pass| pass.name == "GS_Shadow_Cube_Raster")
            .expect("cube raster pass missing");
        assert_eq!(graph.storage.pass_reads(cube_node_index).len(), 1 + 6 * 3);
    }

    #[test]
    fn disabled_or_target_empty_paths_register_no_raster_pass() {
        for has_projection in [false, true] {
            let mut feature = GaussianShadowRasterFeature::new();
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let atlas = graph.add_pass("Shadow_2D_Pass", |builder| {
                let texture = builder.create_texture("Shadow_2D_Array", shadow_texture_desc(1));
                (TestNode, texture)
            });
            let empty = GaussianShadowProjectionOutputs {
                families: &[],
                views: &[],
                stats: GaussianShadowWorksetStats::default(),
            };
            let output = {
                let config = frame_config();
                let mut ctx = GraphBuilderContext::new(&mut graph, &config, 0);
                feature.add_to_graph(
                    &mut ctx,
                    has_projection.then_some(empty),
                    ShadowOutput {
                        shadow_2d: Some(atlas),
                        shadow_cube: None,
                    },
                    #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
                    None,
                )
            };
            assert_eq!(output.shadow_2d, Some(atlas));
            assert!(
                graph
                    .storage
                    .passes
                    .iter()
                    .all(|pass| !pass.name.starts_with("GS_Shadow_"))
            );
            graph.add_pass("Shadow_Consumer", |builder| {
                builder.read_texture(output.shadow_2d.expect("atlas missing"));
                builder.mark_side_effect();
                (TestNode, ())
            });
            graph.compile_topology();
            assert_eq!(
                graph
                    .storage
                    .execution_queue
                    .iter()
                    .map(|&index| graph.storage.passes[index].name)
                    .collect::<Vec<_>>(),
                ["Shadow_2D_Pass", "Shadow_Consumer"]
            );
        }

        // Projection work without a matching mesh-owned target cannot create
        // a detached atlas or accidentally root the upstream producer.
        let mut feature = GaussianShadowRasterFeature::new();
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let buffers = add_projection_buffers(&mut graph, 1);
        let view = test_projection_view(
            buffers[0],
            0,
            GaussianShadowFamilyKey::Point(30),
            0,
            0,
            true,
        );
        let views = graph.alloc_slice(&[view]);
        let output = {
            let config = frame_config();
            let mut ctx = GraphBuilderContext::new(&mut graph, &config, 0);
            feature.add_to_graph(
                &mut ctx,
                Some(GaussianShadowProjectionOutputs {
                    families: &[],
                    views,
                    stats: GaussianShadowWorksetStats::default(),
                }),
                ShadowOutput {
                    shadow_2d: None,
                    shadow_cube: None,
                },
                #[cfg(all(feature = "rdg_bench_support", not(target_arch = "wasm32")))]
                None,
            )
        };
        assert!(output.shadow_2d.is_none() && output.shadow_cube.is_none());
        assert!(
            graph
                .storage
                .passes
                .iter()
                .all(|pass| !pass.name.ends_with("_Raster"))
        );
        graph.compile_topology();
        assert!(graph.storage.execution_queue.is_empty());
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn production_pipeline_bind_group_and_six_layer_draw_validate_on_wgpu() {
        use wgpu::util::DeviceExt;

        use crate::settings::{RendererInitConfig, RendererSettings};
        use crate::test_support::SharedTestContext;

        let gpu = pollster::block_on(SharedTestContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let mut shaders = ShaderManager::new();
        let mut pipelines = PipelineCache::new();
        let mut d2 = GaussianShadowRasterResources::default();
        let mut cube = GaussianShadowRasterResources::default();
        let d2_pipeline =
            d2.ensure_pipeline_with_interfaces(&gpu.device, &mut shaders, &mut pipelines);
        let cube_pipeline =
            cube.ensure_pipeline_with_interfaces(&gpu.device, &mut shaders, &mut pipelines);
        assert_eq!(d2_pipeline, cube_pipeline);
        assert_eq!(d2.layout().id(), cube.layout().id());

        // One visible splat exercises vertex pulling and the fragment alpha
        // cutoff/discard path. Packed half values encode two 0.1 axes and an
        // opacity of 1.0.
        let splat_words = [
            0_u32,
            0,
            0x0000_2e66,
            0x2e66_0000,
            0.5_f32.to_bits(),
            0,
            0x3c00_0000,
            0,
        ];
        let surface_words = [0_u32, 0, 0.01_f32.to_bits(), 1];
        let indirect_words = [4_u32, 1, 0, 0];
        let storage = |label, words: &[u32]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(words),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let splats = storage("GS Shadow Test Splats", &splat_words);
        let surfaces = storage("GS Shadow Test Surface", &surface_words);
        let indirect = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("GS Shadow Test Indirect"),
                contents: bytemuck::cast_slice(&indirect_words),
                usage: wgpu::BufferUsages::INDIRECT,
            });
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GS Shadow Actual Test BG"),
            layout: d2.layout(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: splats.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: surfaces.as_entire_binding(),
                },
            ],
        });
        let atlas = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("GS Shadow Actual Test Atlas"),
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GS Shadow Actual Test Encoder"),
            });
        for layer in 0..6 {
            let view = atlas.create_view(&wgpu::TextureViewDescriptor {
                label: Some("GS Shadow Actual Test Layer"),
                format: Some(SHADOW_DEPTH_FORMAT),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("GS Shadow Actual Test Pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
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
            pass.set_pipeline(pipelines.get_render_pipeline(cube_pipeline));
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw_indirect(&indirect, 0);
        }
        gpu.queue.submit(Some(encoder.finish()));
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GS shadow test GPU poll failed");
        if let Some(error) = pollster::block_on(error_scope.pop()) {
            panic!("GS shadow production pipeline failed validation: {error}");
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn unsorted_alpha_cut_shadow_is_order_independent_and_composes_with_mesh_depth() {
        use wgpu::util::DeviceExt;

        use crate::settings::{RendererInitConfig, RendererSettings};
        use crate::test_support::SharedTestContext;

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct TestSplat2D {
            pos: [f32; 2],
            axis_0: u32,
            axis_1: u32,
            depth: f32,
            color_0: u32,
            color_1: u32,
            pad: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct TestSurface {
            normal_oct: u32,
            material_id: u32,
            alpha_cutoff: f32,
            flags: u32,
        }

        const HALF_0_01: u32 = 0x211f;
        const HALF_0_1: u32 = 0x2e66;
        const HALF_1_0: u32 = 0x3c00;
        const COPY_BYTES_PER_ROW: u32 = 256;

        let splat = |depth: f32, opacity_half: u32| TestSplat2D {
            pos: [0.0; 2],
            axis_0: HALF_0_1,
            axis_1: HALF_0_1 << 16,
            depth,
            color_0: 0,
            color_1: opacity_half << 16,
            pad: 0,
        };
        let surface = |alpha_cutoff: f32| TestSurface {
            normal_oct: 0,
            material_id: 0,
            alpha_cutoff,
            flags: 1,
        };

        let gpu = pollster::block_on(SharedTestContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let mut shaders = ShaderManager::new();
        let mut pipelines = PipelineCache::new();
        let mut resources = GaussianShadowRasterResources::default();
        let pipeline_id =
            resources.ensure_pipeline_with_interfaces(&gpu.device, &mut shaders, &mut pipelines);
        let pipeline = pipelines.get_render_pipeline(pipeline_id);
        let layout = resources.layout();
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let render_depth = |label: &str,
                            splats_data: &[TestSplat2D],
                            surfaces_data: &[TestSurface],
                            mesh_depth: f32| {
            assert_eq!(splats_data.len(), surfaces_data.len());
            let splats = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("GS Unsorted Shadow Test Splats"),
                    contents: bytemuck::cast_slice(splats_data),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let surfaces = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("GS Unsorted Shadow Test Surfaces"),
                    contents: bytemuck::cast_slice(surfaces_data),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let indirect_words = [
                4_u32,
                u32::try_from(splats_data.len()).expect("test splat count exceeds u32"),
                0,
                0,
            ];
            let indirect = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("GS Unsorted Shadow Test Indirect"),
                    contents: bytemuck::cast_slice(&indirect_words),
                    usage: wgpu::BufferUsages::INDIRECT,
                });
            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("GS Unsorted Shadow Test BG"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: splats.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: surfaces.as_entire_binding(),
                    },
                ],
            });
            let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("GS Unsorted Shadow Test Depth"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHADOW_DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
            let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GS Unsorted Shadow Test Readback"),
                size: u64::from(COPY_BYTES_PER_ROW),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            {
                // This first pass represents the mesh caster's existing atlas
                // value. The Gaussian pass below must append with Load.
                let _mesh_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("GS Unsorted Shadow Test Mesh Predepth"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(mesh_depth),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("GS Unsorted Shadow Test Raster"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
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
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw_indirect(&indirect, 0);
            }
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &depth,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(COPY_BYTES_PER_ROW),
                        rows_per_image: Some(1),
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            gpu.queue.submit([encoder.finish()]);

            let slice = readback.slice(..);
            let (sender, receiver) = std::sync::mpsc::sync_channel(1);
            slice.map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("GS unsorted shadow GPU poll failed");
            receiver
                .recv()
                .expect("GS unsorted shadow readback callback dropped")
                .expect("GS unsorted shadow readback mapping failed");
            let mapped = slice.get_mapped_range();
            let result = f32::from_le_bytes(
                mapped[..4]
                    .try_into()
                    .expect("one Depth32Float texel must contain four bytes"),
            );
            drop(mapped);
            readback.unmap();
            result
        };

        let visible = surface(0.01);
        let near = splat(0.25, HALF_1_0);
        let far = splat(0.75, HALF_1_0);
        for (label, splats) in [
            ("near then far", [near, far]),
            ("far then near", [far, near]),
        ] {
            let actual = render_depth(label, &splats, &[visible, visible], 1.0);
            assert!((actual - 0.25).abs() <= 1e-6, "{label}: {actual}");
        }

        let discarded_near = splat(0.20, HALF_0_01);
        let passing_far = splat(0.60, HALF_1_0);
        let discard_surface = surface(0.5);
        for (label, splats, surfaces) in [
            (
                "discarded near then passing far",
                [discarded_near, passing_far],
                [discard_surface, visible],
            ),
            (
                "passing far then discarded near",
                [passing_far, discarded_near],
                [visible, discard_surface],
            ),
        ] {
            let actual = render_depth(label, &splats, &surfaces, 1.0);
            assert!((actual - 0.60).abs() <= 1e-6, "{label}: {actual}");
        }

        let mesh_wins = render_depth("mesh wins", &[splat(0.70, HALF_1_0)], &[visible], 0.40);
        assert!((mesh_wins - 0.40).abs() <= 1e-6, "mesh wins: {mesh_wins}");
        let gaussian_wins =
            render_depth("Gaussian wins", &[splat(0.20, HALF_1_0)], &[visible], 0.40);
        assert!(
            (gaussian_wins - 0.20).abs() <= 1e-6,
            "Gaussian wins: {gaussian_wins}"
        );

        if let Some(error) = pollster::block_on(error_scope.pop()) {
            panic!("GS unsorted shadow depth contract failed validation: {error}");
        }
    }
}
