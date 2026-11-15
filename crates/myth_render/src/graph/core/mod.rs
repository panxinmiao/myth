#[cfg(debug_assertions)]
mod access_validation;
pub mod allocator;
pub mod arena;
mod asset_texture;
pub mod blackboard;
pub mod builder;
pub mod context;
mod diagnostics;
#[cfg(feature = "3dgs")]
pub(crate) mod gaussian;
mod global_state;
#[cfg(feature = "rdg_bench_support")]
mod gpu_timing;
pub mod graph;
pub mod node;
pub mod persistent;
mod persistent_buffer;
mod queue_write;
mod scene_buffer;
pub(crate) mod scene_submission;
pub mod template_pass;
pub mod types;

pub use allocator::{SubViewKey, TransientPool};
pub use arena::FrameArena;
pub(crate) use asset_texture::AssetTextureResolver;
pub use asset_texture::{AssetTextureImportId, AssetTextureRead, AssetTextureVersionKey};
pub use blackboard::{CustomPassHook, GraphBlackboard, HookDepthRequirement, HookStage};
pub use builder::PassBuilder;
pub(crate) use context::SceneDrawPrepareContext;
pub use context::{
    BindGroupBuilder, BindableResource, ClusteredScreenBindings, ExecuteContext, ExtractContext,
    GraphBinding, PrepareContext, RawBufferBinding, RawSamplerBinding, RawTextureViewBinding,
    ViewResolver, build_screen_bind_group,
};
#[cfg(feature = "rdg_bench_support")]
pub use diagnostics::{
    RdgAssetTextureSnapshot, RdgDetailPhase, RdgGlobalBufferUploadSnapshot, RdgMeshCohortSnapshot,
    RdgMeshSubmissionSnapshot, RdgSlowPassPrepareSnapshot,
};
pub use diagnostics::{
    RdgAttemptOutcome, RdgCommandEncodingFailure, RdgFrameDiagnostics, RdgFramePhase,
    RdgGpuDrivenFailure, RdgGpuDrivenPolicySnapshot, RdgPostSubmitPublicationFailure,
    RdgRenderTargetKind, RdgRenderWorldRebuildReason, RdgRenderWorldSnapshot,
    RdgResourceMaterializationFailure, RdgSceneSubmissionBackend, RdgSceneSubmissionFamily,
    RdgSceneSubmissionFamilySnapshot, RdgSceneSubmissionSelectionReason, RdgSurfaceAcquireFailure,
};
pub(crate) use diagnostics::{
    RdgComposerAttemptGuard, RdgDiagnosticsRecorder, RdgRendererAttemptGuard,
};
#[cfg(feature = "rdg_bench_support")]
pub(crate) use diagnostics::{RdgExtractPreparation, RdgMaterialPreparation};
pub(crate) use global_state::{GlobalStateMaterializationFailure, GlobalStateSources};
#[cfg(feature = "rdg_bench_support")]
pub(crate) use gpu_timing::RdgGpuTimingRecorder;
#[cfg(feature = "rdg_bench_support")]
pub use gpu_timing::{RdgGpuFrameTimings, RdgGpuPassTiming};
pub use graph::{GraphStorage, MermaidDumpMode, RdgRetainedCapacityStats, RenderGraph};
pub use node::PassNode;
pub use persistent::{
    CacheCommitToken, CacheId, CacheKey, CachePlan, CachePublicationReceipt, HistoryCommitToken,
    HistoryPlan, HistoryRegistry, HistorySetId, HistoryTextureRef, PersistentTextureId,
    PersistentTextureRef, PersistentTextureSpec, TemporalDomainKey,
};
#[cfg(test)]
pub(crate) use persistent_buffer::PersistentBufferCommitRequest;
pub use persistent_buffer::PersistentBufferId;
#[cfg(test)]
pub(crate) use persistent_buffer::PersistentBufferPlanFailure;
#[allow(
    unused_imports,
    reason = "M7.4 GPU Scene four-table owner consumes the coherent planning facade"
)]
pub(crate) use persistent_buffer::{PersistentBufferBatchPlanFailure, PersistentBufferPlanRequest};
pub(crate) use persistent_buffer::{
    PersistentBufferMaterializationFailure, PersistentBufferPlan, PersistentBufferRef,
    PersistentBufferRegistry, PersistentBufferResolver, PersistentBufferSpec,
};
pub use queue_write::RdgQueueWrites;
pub use scene_buffer::SceneBufferImportId;
pub(crate) use scene_buffer::{
    SceneBufferMaterializationFailure, SceneBufferResolver, SceneBufferSources,
};
pub use template_pass::{
    ComputePassBuilder, RenderPassBuilder, StandardComputeNode, StandardFullscreenNode,
    TemplateBindingLayoutDesc, TemplateComputePass, TemplateFullscreenPass,
    TemplatePassBindingsBuilder, TemplatePassDescriptor, TemplateShaderSource,
};
pub use types::{
    Buffer, BufferDesc, BufferNodeId, GraphResourceType, RenderTargetOps, ResourceClass,
    ResourceKind, ResourceNodeId, ResourceRecord, Texture, TextureDesc, TextureNodeId,
};
