//! Myth Render — Core rendering system for the Myth engine.
//!
//! This crate provides the complete GPU rendering pipeline, including:
//!
//! - **[`core`]**: wgpu context wrapper ([`WgpuContext`](core::WgpuContext)),
//!   resource management, and bind-group utilities.
//! - **[`graph`]**: Declarative Render Graph (RDG) for frame organization,
//!   scene extraction, pass scheduling, and compositing.
//! - **[`pipeline`]**: Shader compilation, template preprocessing, and
//!   two-level pipeline cache (L1/L2).
//! - **[`settings`]**: Render path configuration and quality knobs.

pub mod core;
pub mod graph;
#[cfg(not(target_arch = "wasm32"))]
pub mod native_pipeline;
pub mod opaque_replacement;
pub mod pipeline;
pub mod renderer;
pub mod scene_input;
pub mod settings;
#[cfg(feature = "terrain")]
pub mod terrain;
#[cfg(feature = "terrain")]
pub mod terrain_content;
#[cfg(feature = "terrain")]
pub mod terrain_linear;
pub use opaque_replacement::{
    OpaqueDrawIdentity, OpaqueDrawReplacementCohort, OpaqueDrawReplacementError,
    OpaqueDrawReplacementId,
};
pub mod transparent_order;
pub mod view;
pub use transparent_order::{
    ExtractedTransparentOrderView, TransparentCompanion, TransparentDrawIdentity,
    TransparentOrderCohort, TransparentOrderDraw, TransparentOrderEntry, TransparentOrderError,
    TransparentOrderView,
};
#[cfg(feature = "3dgs")]
pub mod visual_picker;

#[cfg(test)]
pub(crate) mod test_support;

#[cfg(not(target_arch = "wasm32"))]
pub use core::context::{PreparedWindowSurface, WindowSurfaceFactory};
pub use core::{GpuDrivenCapabilities, GpuDrivenTier};
#[cfg(feature = "3dgs")]
pub use graph::passes::GaussianShadowProjectionCacheStats;
#[cfg(all(
    feature = "3dgs",
    feature = "rdg_bench_support",
    not(target_arch = "wasm32")
))]
pub use graph::passes::{
    GaussianShadowAtlasDepthReadback, GaussianShadowAtlasReadback,
    GaussianShadowAtlasReadbackError, GaussianShadowAtlasReadbackRequestId,
};
#[cfg(not(target_arch = "wasm32"))]
pub use native_pipeline::{NativeFrameMode, NativeFramePipeline};
#[cfg(feature = "rdg_bench_support")]
pub use renderer::RdgPipelineCacheSnapshot;
#[cfg(not(target_arch = "wasm32"))]
pub use renderer::SnapshotSurfaceTarget;
pub use renderer::{
    ExtractedView, ExtractedViews, OwnedViewExtractor, OwnedViewSnapshot, RenderWorldFrame,
    Renderer, ViewWorld,
};
#[cfg(feature = "3dgs")]
pub use settings::GaussianLodPolicy;
#[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
pub use settings::GaussianVisibleWorksetDiagnostics;
pub use settings::{
    ClusteredShadingMode, GpuDrivenMode, OpaqueDepthMode, RenderPath, RendererInitConfig,
    RendererSettings,
};
#[cfg(feature = "3dgs")]
pub use settings::{
    GaussianBudgetStrategy, GaussianCompositingDomain, GaussianRadialViewCoverage,
    GaussianRadialViewCoverageConfidence, GaussianRadialViewCoverageStats, GaussianResidencyPolicy,
    GaussianResidencyStats, GaussianStreamingPresentationStats, GaussianStreamingRegionKey,
    GaussianStreamingRegionPhase, GaussianStreamingRegionStats, GaussianStreamingRepresentationKey,
    GaussianStreamingSourceKind, GaussianStreamingSourceStats, GaussianWorksetPolicy,
    GaussianWorksetStats,
};
#[cfg(feature = "terrain")]
pub use terrain::{
    ExtractedTerrainInstance, TerrainRenderConfig, TerrainRenderStats, TerrainVisualHit,
};
#[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
pub use terrain::{ReadyTerrainPages, TerrainDemand};
pub use view::{
    PreparedViewCamera, PresentationFit, PresentationViewport, ViewCameraSettings, ViewId,
    ViewInstance, ViewOutput, ViewOutputKind, ViewportRect,
};
#[cfg(feature = "3dgs")]
pub use visual_picker::{
    VisualPickCoverage, VisualPickError, VisualPickOptions, VisualPickRequestId, VisualPickResult,
    VisualPickStatus,
};
pub use wgpu;

/// HDR texture format used for high dynamic range render targets.
pub const HDR_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
