use std::any::Any;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
#[cfg(feature = "3dgs")]
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering as AtomicOrdering};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::core::ResourceManager;
use crate::core::binding::PreparedBindGroupStore;
use crate::core::gpu::{
    AssetTextureSnapshot, BufferUploadContext, GlobalStateKey, MipmapBatchId, MipmapRequest,
    MipmapRequestBatch, PhysicalImageGenerationKey, Tracked,
};
use crate::graph::asset_frame::{GeometryFrameStore, ObjectInterfaceStore};
use crate::graph::asset_texture_batch::{AssetTextureBatch, AssetTextureBatchId};
use crate::graph::capacity::{
    CapacityGovernor, CapacityGovernorStats, CapacityUsage, PendingCapacityTrim,
    binary_heap_footprint, estimated_hash_map_footprint, estimated_hash_set_footprint,
    shrink_binary_heap_by_family_ratio, shrink_hash_map_by_family_ratio,
    shrink_hash_set_by_family_ratio, shrink_vec_by_family_ratio, vec_footprint,
};
use crate::graph::core::allocator::TransientPool;
use crate::graph::core::arena::FrameArena;
#[cfg(feature = "3dgs")]
use crate::graph::core::gaussian::{GaussianFrameAsset, GaussianFrameBatch, GaussianFrameBatchId};
use crate::graph::frame::{DrawPlanKey, DrawPlanStore, FrameSourceId, PreparedDrawStore};
use crate::graph::material_plan::MaterialPlanStore;
use crate::graph::scene_pipeline_prepare::ScenePipelinePrepareStore;
use crate::graph::scene_source_prepare::SceneSourcePrepareStore;

#[cfg(debug_assertions)]
use super::access_validation::LogicalResourceAccessValidator;
use super::asset_texture::{AssetTextureImportStore, snapshot_texture_desc};
use super::builder::PassBuilder;
#[cfg(feature = "rdg_bench_support")]
use super::diagnostics::RdgDetailPhase;
use super::diagnostics::{
    RdgAttemptOwner, RdgDiagnosticsRecorder, RdgFrameDiagnostics, RdgFramePhase,
    RdgStandaloneAttempt, RdgStandaloneDiagnosticsStore,
};
use super::global_state::{
    GlobalStateAttempt, GlobalStateMaterializationFailure, GlobalStatePlan, GlobalStateSources,
};
use super::node::{NodeSlot, PassNode, PassRecord};
use super::persistent::{
    CacheCommitToken, CachePublicationReceipt, HistoryCommitToken, HistoryRegistry,
    PersistentTextureId, PersistentTextureRef,
};
use super::persistent_buffer::{
    PersistentBufferCommitFailure, PersistentBufferCommitRequest, PersistentBufferCommitToken,
    PersistentBufferId, PersistentBufferMaterialization, PersistentBufferMaterializationFailure,
    PersistentBufferMaterializationPreflight, PersistentBufferPlan, PersistentBufferRef,
    PersistentBufferRegistry,
};
use super::queue_write::RdgQueueWriteBatch;
use super::scene_buffer::{
    SceneBufferImportStore, SceneBufferMaterializationFailure, SceneBufferRecipe,
    SceneBufferSources,
};
use super::scene_submission::{
    GpuIndirectPlanDescriptor, SceneSubmissionKey, SceneSubmissionPlanId, SceneSubmissionStore,
};
use super::types::{
    BufferDesc, BufferNodeId, ErasedResourceNodeId, GraphAttemptId, GraphResourceType,
    ResourceClass, ResourceKind, ResourceNodeId, ResourceRecord, TextureDesc, TextureNodeId,
};
use smallvec::SmallVec;
use wgpu::Device;

const GRAPH_CAPACITY_FAMILY_COUNT: usize = 12;

#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphCapacityFamily {
    Topology = 0,
    CompileScratch = 1,
    Mipmap = 2,
    AssetTextures = 3,
    SceneBuffers = 4,
    PreparedBindGroups = 5,
    DrawPlans = 6,
    SceneSubmissions = 7,
    PreparedDraws = 8,
    Geometry = 9,
    ObjectInterfaces = 10,
    Materials = 11,
}

impl GraphCapacityFamily {
    const fn index(self) -> usize {
        self as usize
    }
}

/// Estimated CPU backing capacity retained by the Render Graph between
/// attempts. Hash-table values are stable policy estimates, not allocator-
/// exact byte counts.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RdgRetainedCapacityStats {
    estimated_retained_bytes: usize,
    estimated_topology_bytes: usize,
    estimated_compile_scratch_bytes: usize,
    estimated_attempt_store_bytes: usize,
    estimated_renderer_owned_bytes: usize,
    estimated_gpu_scene_authority_bytes: usize,
    estimated_gpu_scene_scratch_bytes: usize,
    last_attempt_active_bytes: usize,
    observed_attempts: u64,
    cooldown_attempts_remaining: u32,
    trim_pending: bool,
    trim_count: u64,
    last_trimmed_bytes: usize,
    gpu_scene_trim_pending: bool,
    gpu_scene_trim_count: u64,
    gpu_scene_last_trimmed_bytes: usize,
}

impl RdgRetainedCapacityStats {
    #[must_use]
    pub const fn estimated_retained_bytes(self) -> usize {
        self.estimated_retained_bytes
    }

    #[must_use]
    pub const fn estimated_topology_bytes(self) -> usize {
        self.estimated_topology_bytes
    }

    #[must_use]
    pub const fn estimated_compile_scratch_bytes(self) -> usize {
        self.estimated_compile_scratch_bytes
    }

    #[must_use]
    pub const fn estimated_attempt_store_bytes(self) -> usize {
        self.estimated_attempt_store_bytes
    }

    /// Cross-frame CPU storage owned by renderer features rather than
    /// `GraphStorage`. GPU Scene is currently the first such family.
    #[must_use]
    pub const fn estimated_renderer_owned_bytes(self) -> usize {
        self.estimated_renderer_owned_bytes
    }

    /// Stable GPU Scene authority, including slots, records, journals,
    /// domains, and non-shrinkable generation watermarks.
    #[must_use]
    pub const fn estimated_gpu_scene_authority_bytes(self) -> usize {
        self.estimated_gpu_scene_authority_bytes
    }

    /// Identity-free GPU Scene planning and submission-finalization scratch.
    #[must_use]
    pub const fn estimated_gpu_scene_scratch_bytes(self) -> usize {
        self.estimated_gpu_scene_scratch_bytes
    }

    #[must_use]
    pub const fn last_attempt_active_bytes(self) -> usize {
        self.last_attempt_active_bytes
    }

    #[must_use]
    pub const fn observed_attempts(self) -> u64 {
        self.observed_attempts
    }

    #[must_use]
    pub const fn cooldown_attempts_remaining(self) -> u32 {
        self.cooldown_attempts_remaining
    }

    #[must_use]
    pub const fn trim_pending(self) -> bool {
        self.trim_pending
    }

    #[must_use]
    pub const fn trim_count(self) -> u64 {
        self.trim_count
    }

    #[must_use]
    pub const fn last_trimmed_bytes(self) -> usize {
        self.last_trimmed_bytes
    }

    #[must_use]
    pub const fn gpu_scene_trim_pending(self) -> bool {
        self.gpu_scene_trim_pending
    }

    #[must_use]
    pub const fn gpu_scene_trim_count(self) -> u64 {
        self.gpu_scene_trim_count
    }

    #[must_use]
    pub const fn gpu_scene_last_trimmed_bytes(self) -> usize {
        self.gpu_scene_last_trimmed_bytes
    }

    #[must_use]
    pub const fn total_trim_count(self) -> u64 {
        self.trim_count.saturating_add(self.gpu_scene_trim_count)
    }

    pub(crate) fn with_gpu_scene_capacity(
        mut self,
        authority: CapacityUsage,
        scratch: CapacityUsage,
        governor: CapacityGovernorStats,
    ) -> Self {
        let renderer_owned = authority + scratch;
        self.estimated_retained_bytes = self
            .estimated_retained_bytes
            .saturating_add(renderer_owned.retained_bytes);
        self.estimated_renderer_owned_bytes = renderer_owned.retained_bytes;
        self.estimated_gpu_scene_authority_bytes = authority.retained_bytes;
        self.estimated_gpu_scene_scratch_bytes = scratch.retained_bytes;
        self.last_attempt_active_bytes = self
            .last_attempt_active_bytes
            .saturating_add(renderer_owned.active_bytes);
        self.cooldown_attempts_remaining = self
            .cooldown_attempts_remaining
            .max(governor.cooldown_remaining);
        self.gpu_scene_trim_pending =
            governor.pending.is_some() || governor.explicit_request_queued;
        self.trim_pending |= self.gpu_scene_trim_pending;
        self.gpu_scene_trim_count = governor.trim_count;
        self.gpu_scene_last_trimmed_bytes = governor.last_trimmed_bytes;
        self
    }
}

/// Per-frame rendering configuration stored in the [`RenderGraph`].
/// during graph construction through [`PassBuilder`] accessors.  This
/// eliminates the need for passes to receive screen-size or format
/// information through push parameters — they can derive `TextureDesc`s
/// directly.
#[derive(Debug, Clone, Copy)]
pub struct FrameConfig {
    /// Framebuffer width in pixels.
    pub width: u32,
    /// Framebuffer height in pixels.
    pub height: u32,
    /// Device depth format (e.g. `Depth32Float`).
    pub depth_format: wgpu::TextureFormat,
    /// MSAA sample count (1 = disabled).
    pub msaa_samples: u32,
    /// Swap-chain surface format (e.g. `Bgra8UnormSrgb`).
    pub surface_format: wgpu::TextureFormat,
    /// HDR render-target format (e.g. `Rgba16Float`).
    pub hdr_format: wgpu::TextureFormat,
}

impl FrameConfig {
    /// Returns a `RdgTextureDesc` for a 2D render target matching the frame
    /// configuration's resolution and HDR format, with the given usage flags.
    #[must_use]
    pub fn create_render_target_desc(&self, usage: wgpu::TextureUsages) -> TextureDesc {
        TextureDesc::new_2d(
            self.width,
            self.height,
            self.hdr_format,
            usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
    }

    #[must_use]
    pub fn create_surface_desc(&self, usage: wgpu::TextureUsages) -> TextureDesc {
        TextureDesc::new_2d(
            self.width,
            self.height,
            self.surface_format,
            usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
    }

    #[must_use]
    pub fn create_depth_desc(&self, usage: wgpu::TextureUsages) -> TextureDesc {
        TextureDesc::new_2d(
            self.width,
            self.height,
            self.depth_format,
            usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
    }
}

/// Controls the level of detail emitted by Render Graph Mermaid dumps.
///
/// Compact mode preserves the executable pass topology while aggregating
/// high-cardinality lazy Asset Texture inputs. Full mode emits every logical
/// resource edge for exact forensic inspection.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MermaidDumpMode {
    #[default]
    Compact,
    Full,
}

// ReadyNode is a helper struct used during topological sorting of the render graph. It represents a pass that is ready to be executed, along with its priority score for scheduling.
#[derive(Eq, PartialEq)]
struct ReadyNode {
    /// The priority score of the node, which can be based on various heuristics such as the number of downstream dependencies, resource usage, or custom user-defined metrics. Higher scores indicate higher priority for execution.
    priority: i32,
    pass_idx: usize,
}

struct HistoryCommitRequest {
    token: HistoryCommitToken,
    required_writes: SmallVec<[ErasedResourceNodeId; 4]>,
}

struct CacheCommitRequest {
    token: CacheCommitToken,
    required_writes: SmallVec<[ErasedResourceNodeId; 4]>,
}

#[derive(Debug, Clone, Copy)]
struct PersistentTextureImport {
    node: TextureNodeId,
    spec: super::persistent::PersistentTextureSpec,
    in_place_history: Option<HistoryCommitToken>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PersistentBufferImport {
    node: BufferNodeId,
    buffer: PersistentBufferRef,
    valid: bool,
    commit_group: Option<u32>,
}

pub(crate) struct PersistentBufferCommitGroup {
    members: SmallVec<[(PersistentBufferCommitToken, ErasedResourceNodeId); 4]>,
    attempt: PersistentBufferAttemptIdentity,
    /// Sole mapped-at-prepare upload owner for this atomic transaction.
    ///
    /// Keeping the staging Buffer beside its publication state makes abort,
    /// submission, and stale-ID behavior share one graph-attempt lifetime.
    /// Execute receives only the commit-group ID and can never retain a raw
    /// Buffer beyond the graph.
    prepared_upload: Option<PersistentBufferPreparedUpload>,
    /// Zero until execute acknowledges exact write coverage; otherwise the
    /// encoded [`PersistentBufferWriteCoverage`] discriminant.
    encoded_coverage: AtomicU8,
    /// The first group is the attempt-scoped submission claim. Keeping this
    /// state behind the opt-in group path avoids stores on ordinary frames.
    submission_issued: AtomicBool,
}

/// Copy coverage asserted by a prepared persistent-Buffer upload.
///
/// `Full` is deliberately group-wide: for a multi-member atomic transaction,
/// it promises complete logical contents for every member, not merely the
/// first Buffer packed into the staging allocation.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PersistentBufferWriteCoverage {
    Delta = 1,
    Full = 2,
}

struct PersistentBufferPreparedUpload {
    buffer: wgpu::Buffer,
    coverage: PersistentBufferWriteCoverage,
}

impl PersistentBufferCommitGroup {
    fn preflight_write_coverage(
        encoded_coverage: u8,
        requires_full_initialization: bool,
    ) -> Result<(), PersistentBufferCommitFailure> {
        if !matches!(encoded_coverage, 1 | 2) {
            return Err(PersistentBufferCommitFailure::InvalidEncodedCoverage);
        }
        if requires_full_initialization
            && encoded_coverage != PersistentBufferWriteCoverage::Full as u8
        {
            return Err(PersistentBufferCommitFailure::FullInitializationRequired);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PersistentBufferAttemptIdentity(u64);

/// Process-unique persistent-Buffer graph-attempt IDs close the address-reuse
/// ABA hole without adding any work to graphs that never register a commit
/// group. Allocation happens exactly once on the first group registration.
static NEXT_PERSISTENT_BUFFER_ATTEMPT_ID: AtomicU64 = AtomicU64::new(1);

static NEXT_RESOURCE_GRAPH_ATTEMPT_ID: AtomicU64 = AtomicU64::new(1);

fn allocate_resource_graph_attempt_identity() -> GraphAttemptId {
    let mut current = NEXT_RESOURCE_GRAPH_ATTEMPT_ID.load(AtomicOrdering::Relaxed);
    loop {
        assert!(
            current <= GraphAttemptId::MAX,
            "RDG graph-attempt identity space exhausted"
        );
        match NEXT_RESOURCE_GRAPH_ATTEMPT_ID.compare_exchange_weak(
            current,
            current + 1,
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        ) {
            Ok(_) => return GraphAttemptId::new(current),
            Err(observed) => current = observed,
        }
    }
}

fn allocate_persistent_buffer_attempt_identity() -> PersistentBufferAttemptIdentity {
    let id = myth_core::atomic_try_update!(
        NEXT_PERSISTENT_BUFFER_ATTEMPT_ID,
        AtomicOrdering::Relaxed,
        AtomicOrdering::Relaxed,
        |current| current.checked_add(1),
    )
    .expect("persistent Buffer process attempt identity overflowed");
    PersistentBufferAttemptIdentity(id)
}

/// Opaque authority to acknowledge one complete persistent-Buffer patch
/// group during this exact graph attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PersistentBufferCommitGroupId {
    attempt: PersistentBufferAttemptIdentity,
    index: u32,
}

/// Execute-phase view of persistent-Buffer write acknowledgements.
#[derive(Clone, Copy)]
pub(crate) struct PersistentBufferCommitTracker<'a> {
    attempt: Option<PersistentBufferAttemptIdentity>,
    groups: &'a [PersistentBufferCommitGroup],
}

/// Prepare-phase writer for transaction-owned persistent-Buffer uploads.
///
/// This is deliberately narrower than `GraphStorage`: one live writer may
/// stage exactly one packed upload for its commit group. The group ID is also
/// the execute-time lookup key, so no parallel frame-local ID namespace is
/// required.
pub(crate) struct PersistentBufferUploadPreparer<'a> {
    attempt: Option<PersistentBufferAttemptIdentity>,
    groups: &'a mut [PersistentBufferCommitGroup],
}

impl<'a> PersistentBufferUploadPreparer<'a> {
    #[inline]
    pub(crate) fn new(groups: &'a mut [PersistentBufferCommitGroup]) -> Self {
        let attempt = groups.first().map(|group| group.attempt);
        debug_assert!(groups.iter().all(|group| Some(group.attempt) == attempt));
        Self { attempt, groups }
    }

    /// Transfer ownership of the unique, already-packed staging Buffer for
    /// `id` into the graph transaction.
    pub(crate) fn stage_buffer(
        &mut self,
        id: PersistentBufferCommitGroupId,
        buffer: wgpu::Buffer,
        coverage: PersistentBufferWriteCoverage,
    ) {
        assert_eq!(
            self.attempt,
            Some(id.attempt),
            "persistent Buffer commit-group ID belongs to another graph attempt"
        );
        let group = self
            .groups
            .get_mut(id.index as usize)
            .expect("persistent Buffer commit-group ID is out of range");
        assert!(
            group.prepared_upload.is_none(),
            "persistent Buffer commit group staged more than one upload"
        );
        assert!(
            buffer.size() != 0,
            "persistent Buffer upload cannot be empty"
        );
        assert_eq!(
            buffer.size() % wgpu::COPY_BUFFER_ALIGNMENT,
            0,
            "persistent Buffer upload size must satisfy COPY_BUFFER_ALIGNMENT"
        );
        assert!(
            buffer.usage().contains(wgpu::BufferUsages::COPY_SRC),
            "persistent Buffer upload requires COPY_SRC usage"
        );
        group.prepared_upload = Some(PersistentBufferPreparedUpload { buffer, coverage });
    }
}

impl<'a> PersistentBufferCommitTracker<'a> {
    #[inline]
    pub(crate) const fn new(
        attempt: Option<PersistentBufferAttemptIdentity>,
        groups: &'a [PersistentBufferCommitGroup],
    ) -> Self {
        PersistentBufferCommitTracker { attempt, groups }
    }

    pub(crate) fn mark_encoded_with_coverage(
        self,
        id: PersistentBufferCommitGroupId,
        coverage: PersistentBufferWriteCoverage,
    ) {
        assert_eq!(
            self.attempt,
            Some(id.attempt),
            "persistent Buffer commit-group ID belongs to another graph attempt"
        );
        let group = self
            .groups
            .get(id.index as usize)
            .expect("persistent Buffer commit-group ID is out of range");
        if let Some(upload) = &group.prepared_upload {
            assert_eq!(
                upload.coverage, coverage,
                "persistent Buffer encoded coverage disagrees with its prepared upload"
            );
        }
        assert!(
            group
                .encoded_coverage
                .compare_exchange(
                    0,
                    coverage as u8,
                    AtomicOrdering::Release,
                    AtomicOrdering::Relaxed,
                )
                .is_ok(),
            "persistent Buffer commit group was encoded more than once"
        );
    }

    /// Resolve the unique prepare-owned staging Buffer for this transaction.
    #[must_use]
    pub(crate) fn resolve_staging(self, id: PersistentBufferCommitGroupId) -> &'a wgpu::Buffer {
        assert_eq!(
            self.attempt,
            Some(id.attempt),
            "persistent Buffer commit-group ID belongs to another graph attempt"
        );
        self.groups
            .get(id.index as usize)
            .expect("persistent Buffer commit-group ID is out of range")
            .prepared_upload
            .as_ref()
            .map(|upload| &upload.buffer)
            .expect("persistent Buffer commit group has no prepared staging upload")
    }
}

/// One-shot evidence that this exact graph submitted its command buffer.
///
/// The type is deliberately neither `Copy` nor `Clone`; publication consumes
/// it, preventing a second acknowledgement from the same queue submission.
#[derive(Debug)]
pub(crate) struct SubmittedGraphReceipt {
    graph_attempt: GraphAttemptId,
    persistent_buffer_attempt: Option<PersistentBufferAttemptIdentity>,
}

/// Submission/publication phase for one graph attempt.
///
/// `Attempted` is terminal even when preflight rejects the owned command
/// buffer: the commands cannot be reconstructed for a retry. `Submitted` is
/// the irreversible Queue boundary, while `PublicationConsumed` prevents any
/// graph-owned state or live-pass hook from being replayed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum GraphSubmissionPhase {
    #[default]
    Ready,
    Attempted,
    Submitted,
    PublicationConsumed,
}

/// A panic deferred until every submitted graph publication and live
/// `after_submit` hook has had one opportunity to complete.
pub(crate) struct DeferredAfterSubmitPanic {
    pub(crate) payload: Box<dyn Any + Send>,
    pub(crate) panic_count: usize,
    pub(crate) first_pass_name: &'static str,
}

/// Failure to publish a legacy graph-owned mipmap batch after submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MipmapPublicationFailure {
    UnknownBatch,
    AlreadyConsumed,
    NotEncoded,
}

/// Failure to publish the frame's atomic history transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HistoryPublicationFailure {
    InvalidWriterBacking,
    RegistryStateDrift,
}

/// Failure to publish the frame's atomic ordinary-cache transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CachePublicationFailure {
    NotFinalizedBeforeSubmit,
    InvalidWriterBacking,
    RegistryStateDrift,
}

/// Aggregate result of consuming one exact graph-submission receipt and
/// attempting every graph-owned publication and live-pass hook.
pub(crate) struct SubmittedGraphPublications {
    pub(crate) persistent_buffers: Result<(), PersistentBufferCommitFailure>,
    pub(crate) mipmap_batch: Option<Result<(), MipmapPublicationFailure>>,
    pub(crate) histories: Result<(), HistoryPublicationFailure>,
    pub(crate) cache_publications:
        Result<SmallVec<[CachePublicationReceipt; 4]>, CachePublicationFailure>,
    pub(crate) after_submit_panic: Option<DeferredAfterSubmitPanic>,
}

/// The supplied receipt is stale, foreign, already consumed, or does not
/// describe the persistent-buffer transaction submitted by this graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InvalidSubmittedGraphReceipt;

/// Failure to establish an exact physical persistent-buffer set for the
/// DPE-live graph. Every variant terminates the attempt before Pass prepare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PersistentBufferGraphMaterializationFailure {
    Registry(PersistentBufferMaterializationFailure),
    InvalidLiveBufferHasNoCommit,
    PartialCommitGroup,
    PublishedBufferHasLiveWriter,
}

impl From<PersistentBufferMaterializationFailure> for PersistentBufferGraphMaterializationFailure {
    fn from(value: PersistentBufferMaterializationFailure) -> Self {
        Self::Registry(value)
    }
}

// Rust's BinaryHeap is a max-heap, so we define the ordering such that higher priority scores come first.
impl Ord for ReadyNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.pass_idx.cmp(&self.pass_idx))
    }
}

impl PartialOrd for ReadyNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Attempt-scoped ownership of physical mipmap encoding.
///
/// Logical imports and the legacy compatibility batch may independently carry
/// requests for the same physical generation. The first node reached by the
/// compiled serial execution queue records the commands; later nodes observe
/// the claim and skip duplicate GPU work. Publication remains owned by the
/// request stores and occurs only after queue submission.
#[derive(Default)]
pub(crate) struct MipmapEncodeCoordinator {
    claimed: Mutex<FxHashSet<PhysicalImageGenerationKey>>,
}

impl MipmapEncodeCoordinator {
    #[must_use]
    pub(crate) fn try_claim(&self, generation: PhysicalImageGenerationKey) -> bool {
        self.claimed.lock().insert(generation)
    }

    pub(crate) fn clear(&mut self) {
        self.claimed.get_mut().clear();
    }

    fn capacity_usage(&self) -> CapacityUsage {
        estimated_hash_set_footprint(&*self.claimed.lock(), 64)
    }

    fn trim_capacity(&mut self, target_bytes: usize, retained_bytes: usize) {
        shrink_hash_set_by_family_ratio(self.claimed.get_mut(), 64, target_bytes, retained_bytes);
    }
}

/// Reusable dense set for attempt-local IDs.
///
/// Starting a new operation advances one generation instead of clearing every
/// slot. The backing vector remains at its high-water mark across frames. On
/// generation wrap, one O(high-water) fill clears stale stamps before
/// generation one is safely reused; long-running editor sessions may reach it.
#[derive(Default)]
struct DenseGenerationScratch {
    stamps: Vec<u32>,
    generation: u32,
    active_len: usize,
}

impl DenseGenerationScratch {
    fn begin(&mut self, domain_len: usize) {
        self.active_len = domain_len;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamps.fill(0);
            self.generation = 1;
        }
        if self.stamps.len() < domain_len {
            self.stamps.resize(domain_len, 0);
        }
    }

    /// Extend the active domain without advancing the operation generation.
    ///
    /// Streaming graph construction may create a logical resource between
    /// `begin` and `insert`. Growing in place preserves every first-occurrence
    /// mark already recorded for the open recipe while retaining the backing
    /// allocation for later attempts.
    fn extend_domain(&mut self, domain_len: usize) {
        self.active_len = self.active_len.max(domain_len);
        if self.stamps.len() < domain_len {
            self.stamps.resize(domain_len, 0);
        }
    }

    #[inline]
    fn insert(&mut self, index: usize) -> bool {
        let stamp = self
            .stamps
            .get_mut(index)
            .expect("dense generation scratch index is outside its domain");
        if *stamp == self.generation {
            return false;
        }
        *stamp = self.generation;
        true
    }

    fn reset_active_len(&mut self) {
        self.active_len = 0;
    }

    fn capacity_usage(&self, baseline_capacity: usize) -> CapacityUsage {
        let bytes_per_stamp = std::mem::size_of::<u32>();
        CapacityUsage::new(
            self.active_len.saturating_mul(bytes_per_stamp),
            self.stamps.capacity().saturating_mul(bytes_per_stamp),
            baseline_capacity.saturating_mul(bytes_per_stamp),
        )
    }

    fn trim_capacity(
        &mut self,
        baseline_capacity: usize,
        target_bytes: usize,
        retained_bytes: usize,
    ) {
        if retained_bytes == 0 || target_bytes >= retained_bytes {
            return;
        }
        let target_capacity = ((self.stamps.capacity() as u128) * (target_bytes as u128))
            .div_ceil(retained_bytes as u128)
            .min(usize::MAX as u128) as usize;
        let target_capacity = target_capacity
            .max(self.active_len)
            .max(baseline_capacity)
            .min(self.stamps.capacity());
        self.stamps.truncate(target_capacity);
        self.stamps.shrink_to(target_capacity);
    }
}

#[inline]
fn append_logical_read(
    logical_reads: &mut Vec<ErasedResourceNodeId>,
    pass: &mut PassRecord,
    resources: &mut [ResourceRecord],
    version_successors: &[u32],
    read: ErasedResourceNodeId,
) -> bool {
    let resource_index = read.index() as usize;
    assert!(
        resource_index < resources.len(),
        "pass '{}' read a resource from another graph",
        pass.name
    );
    debug_assert_eq!(resources.len(), version_successors.len());
    debug_assert_eq!(
        pass.logical_read_range.end,
        logical_reads.len(),
        "pass '{}' logical reads are no longer the open flat-table tail",
        pass.name
    );
    let reads_version_with_successor = version_successors[resource_index] != 0;
    logical_reads.push(read);
    pass.logical_read_range.end += 1;
    resources[resource_index].add_consumer_edge();
    reads_version_with_successor
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameOwnerReleasePhase {
    Active,
    PrepareReleased,
    FrameReleased,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphCompilePhase {
    Building,
    TopologyCompiled,
    PhysicalMaterialized,
}

const INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY: usize = 8;
// Direct RAW slices are deliberately small in renderer graphs. Bound linear
// coverage probes so an adversarial high-fan-in writer falls back to the
// existing linear rebuild instead of causing candidates x dependencies work.
const RAW_COVERAGE_LINEAR_SCAN_LIMIT: usize = 32;
const SPARSE_HAZARD_TOPOLOGY_PROBE_LIMIT: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InPlaceHazardScan {
    resource_indices: [u32; INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY],
    len: u8,
    /// Bit `i` distinguishes a version that directly opened the hazard gate
    /// from an ancestor retained only to recover WAW across dead writers.
    triggered_mask: u8,
    overflowed: bool,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InPlaceHazardCompilePath {
    NotRequired,
    ReusedRawDependencies,
    RebuiltPhysicalDependencies,
}

impl InPlaceHazardScan {
    const fn new() -> Self {
        Self {
            resource_indices: [0; INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY],
            len: 0,
            triggered_mask: 0,
            overflowed: false,
        }
    }

    #[inline]
    fn require_resource_if(&mut self, resource_index: usize, condition: bool) {
        if !condition || self.overflowed {
            return;
        }
        let resource_index = u32::try_from(resource_index)
            .expect("RDG in-place hazard resource index no longer fits u32");
        let len = self.len as usize;
        if self.resource_indices[..len].contains(&resource_index) {
            return;
        }
        if len == self.resource_indices.len() {
            self.overflowed = true;
            return;
        }
        self.resource_indices[len] = resource_index;
        self.len += 1;
    }

    /// Retains the ancestor closure needed to reproduce the full reverse
    /// writer scan after DPE. A dead intermediate replacement can expose a WAW
    /// from an earlier version to a later live writer even when only the
    /// intermediate version directly triggered the hazard gate.
    fn require_resource_chain_if(
        &mut self,
        resources: &[ResourceRecord],
        version_successors: &[u32],
        resource_index: usize,
        condition: bool,
    ) {
        if !condition || self.overflowed {
            return;
        }
        let encoded_resource_index = u32::try_from(resource_index)
            .expect("RDG in-place hazard resource index no longer fits u32");
        if let Some(position) = self.resource_indices[..self.len as usize]
            .iter()
            .position(|&candidate| candidate == encoded_resource_index)
        {
            // Every exact candidate is inserted only after its complete root
            // prefix. Mark a previously ancestor-only version as directly
            // triggered, then avoid repeating the chain walk.
            self.triggered_mask |= 1 << position;
            return;
        }
        debug_assert_eq!(resources.len(), version_successors.len());
        let root_index = resources[resource_index]
            .alias_of
            .map_or(resource_index, |root| root.index() as usize);
        let mut version_index = root_index;
        loop {
            self.require_resource_if(version_index, true);
            if self.overflowed {
                return;
            }
            if version_index == resource_index {
                let position = self.resource_indices[..self.len as usize]
                    .iter()
                    .position(|&candidate| candidate == encoded_resource_index)
                    .expect("recorded RDG hazard resource disappeared from its ancestor closure");
                self.triggered_mask |= 1 << position;
                return;
            }
            let encoded_successor = version_successors[version_index];
            assert_ne!(
                encoded_successor, 0,
                "RDG in-place hazard resource is not reachable from its alias root"
            );
            version_index = (encoded_successor - 1) as usize;
            debug_assert!(
                version_index <= resource_index,
                "RDG in-place version chain advanced past the recorded hazard resource"
            );
        }
    }

    #[inline]
    const fn is_required(self) -> bool {
        self.len != 0 || self.overflowed
    }

    #[inline]
    fn sparse_resources(&self) -> Option<&[u32]> {
        (!self.overflowed).then_some(&self.resource_indices[..self.len as usize])
    }

    #[inline]
    fn resource_requires_reader_scan(&self, position: usize) -> bool {
        debug_assert!(position < self.len as usize);
        self.triggered_mask & (1 << position) != 0
    }
}

impl GraphCompilePhase {
    #[inline]
    const fn topology_compiled(self) -> bool {
        !matches!(self, Self::Building)
    }
}

#[cfg(feature = "3dgs")]
pub(crate) struct FrameOwnerId<T> {
    attempt: GraphAttemptId,
    index: u32,
    marker: PhantomData<fn() -> T>,
}

#[cfg(feature = "3dgs")]
impl<T> Clone for FrameOwnerId<T> {
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(feature = "3dgs")]
impl<T> Copy for FrameOwnerId<T> {}

#[cfg(feature = "3dgs")]
#[derive(Clone, Copy)]
pub(crate) struct FrameOwnerResolver<'a> {
    attempt: GraphAttemptId,
    owners: &'a [Box<dyn Any + Send + Sync>],
}

#[cfg(feature = "3dgs")]
impl<'a> FrameOwnerResolver<'a> {
    #[inline]
    pub(crate) const fn new(
        attempt: GraphAttemptId,
        owners: &'a [Box<dyn Any + Send + Sync>],
    ) -> Self {
        Self { attempt, owners }
    }

    #[track_caller]
    pub(crate) fn resolve<T>(&self, id: FrameOwnerId<T>) -> &'a T
    where
        T: Any + Send + Sync,
    {
        assert_eq!(
            id.attempt, self.attempt,
            "frame-owner ID does not belong to this graph attempt"
        );
        self.owners
            .get(id.index as usize)
            .and_then(|owner| owner.downcast_ref::<T>())
            .expect("frame-owner ID has an invalid index or payload type")
    }
}

/// Declarative Render Graph — persistent capacity and attempt-owned storage.
///
/// Holds the backing `Vec`s whose heap capacity is reused across frames.
/// `Renderer` owns one internally for its frame composer. Low-level standalone
/// users may also construct this public type directly and lend it to
/// [`RenderGraph::new`]; creating that graph clears the previous attempt while
/// retaining reusable capacity.
///
/// # Why separate?
///
/// A [`RenderGraph`] has a per-frame lifetime `'a` tied to the
/// [`FrameArena`].  Storing `Vec`s directly on that view would
/// require reconstructing them every frame, wasting the capacity
/// that `Vec::clear()` preserves for free.
pub struct GraphStorage {
    /// Process-unique identity of the currently building graph attempt.
    resource_attempt: GraphAttemptId,
    /// Attempt lifecycle and zero-allocation health counters. This is not
    /// cleared with topology or frame-owned physical resources.
    pub(crate) diagnostics: RdgStandaloneDiagnosticsStore,
    /// Allocation-free retained-capacity policy state. Attempt sampling is
    /// finalized before Drop-bearing owners are released; any selected trim
    /// is applied only by the next `clear` maintenance boundary.
    capacity_governor: CapacityGovernor<GRAPH_CAPACITY_FAMILY_COUNT>,
    capacity_sample: [CapacityUsage; GRAPH_CAPACITY_FAMILY_COUNT],
    capacity_sampled: bool,
    /// Successful prepare finalization and RenderGraph Drop are two ordered
    /// owner-release boundaries. The explicit phase prevents repeated clears
    /// and repeated global attempt-token RMWs while keeping panic paths under
    /// the same terminal Drop guard.
    frame_owner_release_phase: FrameOwnerReleasePhase,
    #[cfg(feature = "3dgs")]
    /// Type-erased, destructor-aware values shared by arena-backed nodes.
    ///
    /// The boxes keep their payload addresses stable if this retained outer
    /// vector grows. Every payload is released at the graph attempt boundary.
    pub(crate) frame_drop_owners: Vec<Box<dyn Any + Send + Sync>>,
    /// All pass records for the current frame.
    pub passes: Vec<PassRecord>,
    /// All resource records for the current frame.
    pub resources: Vec<ResourceRecord>,
    /// One-based index of the single logical version that overwrites each
    /// resource's shared physical backing; zero means no successor.
    ///
    /// Keeping this cold, compile-only metadata in a parallel compact table
    /// preserves the cache-critical [`ResourceRecord`] layout. In-place SSA is
    /// deliberately linear: a fork would require two snapshots while every
    /// alias still resolves to one GPU allocation.
    version_successors: Vec<u32>,
    /// Compiled execution queue (topologically sorted pass indices).
    pub execution_queue: Vec<usize>,
    /// Capacity-retaining flat logical-read table. Pass records address this
    /// table by range.
    logical_reads: Vec<ErasedResourceNodeId>,
    /// Exact per-pass logical resource declarations captured before folding.
    #[cfg(debug_assertions)]
    pub(crate) logical_access_validation: LogicalResourceAccessValidator,
    /// Capacity-retaining flat physical prerequisite table (RAW/WAR/WAW).
    /// Pass records address this table by range after topology compilation.
    physical_dependencies: Vec<usize>,
    /// Fast-path gate: graphs with no potential old-version reader or
    /// replacement WAW can reuse their already-built RAW dependency table
    /// after DPE without any hazard scan. This includes ordinary graphs and
    /// pure linear mutate relays whose writer RAW already supplies the WAW.
    in_place_hazard_scan: InPlaceHazardScan,
    /// Test-only proof that redundant physical hazards take the intended fast
    /// path. The final dependency table alone cannot distinguish reuse from a
    /// semantically equivalent full rebuild.
    #[cfg(test)]
    in_place_hazard_compile_path: InPlaceHazardCompilePath,
    /// Whether live transient roots already appear in non-decreasing compiled
    /// `first_use` order when traversed by logical resource index.
    ///
    /// The common renderer path registers resources close to their first use,
    /// so materialization can retain its direct allocation loop. Topologies
    /// whose declaration order differs from execution order use the retained
    /// compile scratch to restore the chronological precondition required by
    /// the pool's single-interval first-fit allocator.
    transient_root_placement_ordered: bool,
    /// Whether topology compilation has started for the current graph attempt.
    ///
    /// Compilation derives mutable state in-place (reference counts, physical
    /// dependencies, execution order, and draw-plan liveness), so it is a
    /// deliberately one-shot phase rather than an idempotent query.
    /// Logical compilation and post-acquire physical materialization phase.
    ///
    /// Keeping this as an explicit state machine prevents a graph from
    /// materializing twice and lets a failed surface acquisition terminate in
    /// `TopologyCompiled` without creating or recycling GPU resources.
    compile_phase: GraphCompilePhase,
    /// Per-frame logical import deduplication for persistent textures.
    persistent_texture_lookup: FxHashMap<PersistentTextureId, PersistentTextureImport>,
    /// Per-frame logical import deduplication for exact persistent-buffer
    /// plans. Full plan identity stays out of every ResourceRecord.
    persistent_buffer_lookup: FxHashMap<PersistentBufferId, PersistentBufferImport>,
    /// Exact physical generations materialized for this graph attempt. The
    /// resolver never looks up a persistent buffer by logical ID alone.
    pub(crate) persistent_buffer_materializations:
        FxHashMap<PersistentBufferId, PersistentBufferMaterialization>,
    /// Atomic post-submit publication groups. Registration adds no dependency
    /// and therefore never roots an otherwise dead patch branch.
    pub(crate) persistent_buffer_commit_groups: Vec<PersistentBufferCommitGroup>,
    /// One-shot guard shared by graphs with and without persistent buffers.
    /// Passing a command buffer to submission consumes it even when preflight
    /// rejects the attempt, so no second submission can reconstruct the same
    /// graph commands or transactional uploads.
    submission_phase: GraphSubmissionPhase,
    /// Pass-local uploads that become Queue-visible only with this graph's
    /// successful command-buffer submission.
    pub(crate) queue_write_batch: RdgQueueWriteBatch,
    /// Logical asset roots and destructible live-prepare materialization slots.
    pub(crate) asset_texture_imports: AssetTextureImportStore,
    /// Canonical CPU Texture -> Image owners shared by every graph producer
    /// before logical imports are published.
    pub(crate) asset_texture_plans: AssetTextureBatch,
    /// Logical scene-buffer roots and destructible live materialization slots.
    pub(crate) scene_buffer_imports: SceneBufferImportStore,
    /// Grouped history publications evaluated after DPE and applied post-submit.
    history_commit_requests: Vec<HistoryCommitRequest>,
    /// Ordinary cache publications evaluated after DPE and applied post-submit.
    cache_commit_requests: Vec<CacheCommitRequest>,
    /// `None` until canonical ordinary-cache rollback eligibility has been
    /// finalized after DPE; `Some` records whether any participating invalid
    /// cache member was touched by a live pass. The phase is idempotent for one
    /// graph attempt.
    persistent_cache_finalization: Option<bool>,

    /// Drop-bearing physical mip-generation attempts staged for this frame.
    /// Pass nodes retain only [`MipmapBatchId`] values into these arrays.
    pub(crate) mipmap_batches: Vec<Option<MipmapRequestBatch>>,
    /// Physical-generation encode claims for this graph attempt.
    pub(crate) mipmap_encode_coordinator: MipmapEncodeCoordinator,

    /// Destructor-aware ownership for cached bind groups used by this graph
    /// attempt. Pass nodes carry only generational IDs into this store.
    pub(crate) prepared_bind_groups: PreparedBindGroupStore,

    /// Destructor-aware physical resources and compact commands for scene
    /// draws selected during post-prepare baking.
    pub(crate) draw_plans: DrawPlanStore,
    /// Backend-neutral scene-submission plans reserved for this attempt.
    pub(crate) scene_submissions: SceneSubmissionStore,
    /// Canonical per-pass scene-submission demands in first-occurrence order.
    scene_submission_demands: Vec<SceneSubmissionPlanId>,
    /// Graph-attempt source records materialized only for the source-item
    /// union selected by DPE-live draw plans.
    pub(crate) prepared_draws: PreparedDrawStore,
    /// Retained POD recipes and typed coordinator scratch for the exact
    /// DPE-live scene-source union.
    pub(crate) scene_source_prepare: SceneSourcePrepareStore,
    /// Retained typed pipeline requests and immutable Direct draw recipes.
    pub(crate) scene_pipeline_prepare: ScenePipelinePrepareStore,
    /// Exact CPU geometry owners and unique physical interfaces for the
    /// DPE-live source union.
    pub(crate) geometry_frames: GeometryFrameStore,
    /// Unique Group 2 layout/WGSL owners referenced by compact prepared IDs.
    pub(crate) object_interfaces: ObjectInterfaceStore,
    /// Exact CPU material owners and texture snapshots captured before graph
    /// construction, then opened only for the DPE-live source union.
    pub(crate) material_plans: MaterialPlanStore,
    /// Single logical Group 0 plan, projected DPE demand, and destructible
    /// attempt-owned physical results.
    pub(crate) global_state_attempt: GlobalStateAttempt,

    /// Exact Gaussian asset versions captured for this graph attempt. Arc
    /// owners live here because the frame arena intentionally skips Drop.
    #[cfg(feature = "3dgs")]
    pub(crate) gaussian_frame_batches: Vec<Option<GaussianFrameBatch>>,

    // /// Name-based resource registry for self-wiring passes.
    // resource_registry: FxHashMap<&'static str, TextureNodeId>,

    // --- Compile-time scratch buffers (zero-alloc across frames) ---
    compile_stack: Vec<usize>,
    compile_in_degrees: Vec<usize>,
    compile_ready_heap: BinaryHeap<ReadyNode>,
    /// CSR reverse adjacency from producer pass to DPE-live consumers.
    compile_reverse_offsets: Vec<usize>,
    compile_reverse_edges: Vec<usize>,
    compile_reverse_cursors: Vec<usize>,

    /// Resource-sized scratch reused by forwarding/hazard/DPE compilation and,
    /// after those phases finish, by inverted transient placement.
    compile_resource_scratch: Vec<usize>,

    /// One-shot dependency scratch retained at the resource high-water mark.
    draw_texture_dependency_scratch: DenseGenerationScratch,
    scene_submission_demand_scratch: DenseGenerationScratch,
    scene_submission_resource_scratch: DenseGenerationScratch,
    physical_dependency_scratch: DenseGenerationScratch,
    /// Raw opaque submission IDs for the pass whose setup is in progress.
    pub(crate) scene_submission_raw_demands: Vec<SceneSubmissionPlanId>,
    /// Setup is deliberately non-reentrant. External callers cannot reach the
    /// graph through PassBuilder, and internal nested construction would make
    /// one-shot finalization and consumer-edge order ambiguous.
    pass_setup_active: bool,

    /// Group-name stack for logical subgraph tagging.
    #[cfg(feature = "rdg_inspector")]
    current_group_stack: Vec<&'static str>,

    #[cfg(debug_assertions)]
    prev_execution_names: Vec<&'static str>,
}

impl Default for GraphStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphStorage {
    #[must_use]
    pub fn new() -> Self {
        Self {
            resource_attempt: allocate_resource_graph_attempt_identity(),
            diagnostics: RdgStandaloneDiagnosticsStore::default(),
            capacity_governor: CapacityGovernor::default(),
            capacity_sample: [CapacityUsage::default(); GRAPH_CAPACITY_FAMILY_COUNT],
            capacity_sampled: false,
            frame_owner_release_phase: FrameOwnerReleasePhase::Active,
            #[cfg(feature = "3dgs")]
            frame_drop_owners: Vec::with_capacity(4),
            passes: Vec::new(),
            resources: Vec::new(),
            version_successors: Vec::new(),
            execution_queue: Vec::new(),
            logical_reads: Vec::with_capacity(256),
            #[cfg(debug_assertions)]
            logical_access_validation: LogicalResourceAccessValidator::default(),
            physical_dependencies: Vec::with_capacity(256),
            in_place_hazard_scan: InPlaceHazardScan::new(),
            #[cfg(test)]
            in_place_hazard_compile_path: InPlaceHazardCompilePath::NotRequired,
            transient_root_placement_ordered: true,
            compile_phase: GraphCompilePhase::Building,
            persistent_texture_lookup: FxHashMap::default(),
            persistent_buffer_lookup: FxHashMap::default(),
            persistent_buffer_materializations: FxHashMap::default(),
            persistent_buffer_commit_groups: Vec::new(),
            submission_phase: GraphSubmissionPhase::Ready,
            queue_write_batch: RdgQueueWriteBatch::new(),
            asset_texture_imports: AssetTextureImportStore::new(),
            asset_texture_plans: AssetTextureBatch::new(),
            scene_buffer_imports: SceneBufferImportStore::new(),
            history_commit_requests: Vec::new(),
            cache_commit_requests: Vec::new(),
            persistent_cache_finalization: None,
            mipmap_batches: Vec::new(),
            mipmap_encode_coordinator: MipmapEncodeCoordinator::default(),
            prepared_bind_groups: PreparedBindGroupStore::new(),
            draw_plans: DrawPlanStore::new(),
            scene_submissions: SceneSubmissionStore::new(),
            scene_submission_demands: Vec::with_capacity(64),
            prepared_draws: PreparedDrawStore::new(),
            scene_source_prepare: SceneSourcePrepareStore::new(),
            scene_pipeline_prepare: ScenePipelinePrepareStore::new(),
            geometry_frames: GeometryFrameStore::new(),
            object_interfaces: ObjectInterfaceStore::new(),
            material_plans: MaterialPlanStore::new(),
            global_state_attempt: GlobalStateAttempt::default(),
            #[cfg(feature = "3dgs")]
            gaussian_frame_batches: Vec::new(),
            // resource_registry: FxHashMap::default(),
            compile_stack: Vec::new(),
            compile_in_degrees: Vec::new(),
            compile_ready_heap: BinaryHeap::new(),
            compile_reverse_offsets: Vec::new(),
            compile_reverse_edges: Vec::new(),
            compile_reverse_cursors: Vec::new(),
            compile_resource_scratch: Vec::new(),
            draw_texture_dependency_scratch: DenseGenerationScratch::default(),
            scene_submission_demand_scratch: DenseGenerationScratch::default(),
            scene_submission_resource_scratch: DenseGenerationScratch::default(),
            physical_dependency_scratch: DenseGenerationScratch::default(),
            scene_submission_raw_demands: Vec::with_capacity(64),
            pass_setup_active: false,
            #[cfg(feature = "rdg_inspector")]
            current_group_stack: Vec::new(),
            #[cfg(debug_assertions)]
            prev_execution_names: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    fn version_successor_index(&self, resource_index: usize) -> Option<usize> {
        let encoded = self.version_successors[resource_index];
        if encoded == 0 {
            None
        } else {
            Some((encoded - 1) as usize)
        }
    }

    #[inline]
    fn set_version_successor_index(&mut self, resource_index: usize, successor_index: u32) {
        debug_assert_eq!(self.resources.len(), self.version_successors.len());
        debug_assert!(successor_index <= ErasedResourceNodeId::MAX_INDEX);
        debug_assert!((successor_index as usize) < self.resources.len());
        let slot = &mut self.version_successors[resource_index];
        debug_assert_eq!(*slot, 0, "RDG resource version already has a successor");
        *slot = successor_index + 1;
    }

    /// A producer can legally be declared after an alias successor was
    /// created. Record that late WAW candidate at the declaration site so the
    /// compile fast path cannot miss it.
    #[inline]
    pub(crate) fn note_resource_producer_declared(&mut self, resource_index: usize) {
        let has_successor = self.version_successors[resource_index] != 0;
        self.in_place_hazard_scan.require_resource_chain_if(
            &self.resources,
            &self.version_successors,
            resource_index,
            has_successor,
        );
    }

    #[inline]
    fn persistent_buffer_attempt_identity(&self) -> Option<PersistentBufferAttemptIdentity> {
        self.persistent_buffer_commit_groups
            .first()
            .map(|group| group.attempt)
    }

    fn capacity_snapshot(&self) -> [CapacityUsage; GRAPH_CAPACITY_FAMILY_COUNT] {
        let topology = vec_footprint(&self.passes, 64)
            + vec_footprint(&self.resources, 128)
            + vec_footprint(&self.version_successors, 128)
            + vec_footprint(&self.execution_queue, 64)
            + vec_footprint(&self.logical_reads, 256)
            + vec_footprint(&self.physical_dependencies, 256)
            + estimated_hash_map_footprint(&self.persistent_texture_lookup, 32)
            + estimated_hash_map_footprint(&self.persistent_buffer_lookup, 8)
            + estimated_hash_map_footprint(&self.persistent_buffer_materializations, 8)
            + vec_footprint(&self.persistent_buffer_commit_groups, 4)
            + vec_footprint(&self.history_commit_requests, 16)
            + vec_footprint(&self.cache_commit_requests, 16)
            + vec_footprint(&self.scene_submission_demands, 64)
            + vec_footprint(&self.scene_submission_raw_demands, 64);
        #[cfg(feature = "3dgs")]
        let topology = topology + vec_footprint(&self.frame_drop_owners, 4);
        #[cfg(feature = "rdg_inspector")]
        let topology = topology + vec_footprint(&self.current_group_stack, 16);
        #[cfg(debug_assertions)]
        let topology = topology + vec_footprint(&self.prev_execution_names, 64);

        let compile = vec_footprint(&self.compile_stack, 128)
            + vec_footprint(&self.compile_in_degrees, 128)
            + binary_heap_footprint(&self.compile_ready_heap, 128)
            + vec_footprint(&self.compile_reverse_offsets, 129)
            + vec_footprint(&self.compile_reverse_edges, 256)
            + vec_footprint(&self.compile_reverse_cursors, 128)
            + vec_footprint(&self.compile_resource_scratch, 128)
            + self.draw_texture_dependency_scratch.capacity_usage(256)
            + self.scene_submission_demand_scratch.capacity_usage(64)
            + self.scene_submission_resource_scratch.capacity_usage(256)
            + self.physical_dependency_scratch.capacity_usage(256);

        let mipmap = vec_footprint(&self.mipmap_batches, 16)
            + self.mipmap_encode_coordinator.capacity_usage();
        #[cfg(feature = "3dgs")]
        let mipmap = mipmap + vec_footprint(&self.gaussian_frame_batches, 16);

        let mut snapshot = [CapacityUsage::default(); GRAPH_CAPACITY_FAMILY_COUNT];
        snapshot[GraphCapacityFamily::Topology.index()] = topology;
        snapshot[GraphCapacityFamily::CompileScratch.index()] = compile;
        snapshot[GraphCapacityFamily::Mipmap.index()] = mipmap;
        snapshot[GraphCapacityFamily::AssetTextures.index()] =
            self.asset_texture_imports.capacity_usage() + self.asset_texture_plans.capacity_usage();
        snapshot[GraphCapacityFamily::SceneBuffers.index()] =
            self.scene_buffer_imports.capacity_usage();
        snapshot[GraphCapacityFamily::PreparedBindGroups.index()] =
            self.prepared_bind_groups.capacity_usage();
        snapshot[GraphCapacityFamily::DrawPlans.index()] =
            self.draw_plans.capacity_usage() + self.scene_pipeline_prepare.capacity_usage();
        snapshot[GraphCapacityFamily::SceneSubmissions.index()] =
            self.scene_submissions.capacity_usage();
        snapshot[GraphCapacityFamily::PreparedDraws.index()] =
            self.prepared_draws.capacity_usage() + self.scene_source_prepare.capacity_usage();
        snapshot[GraphCapacityFamily::Geometry.index()] = self.geometry_frames.capacity_usage();
        snapshot[GraphCapacityFamily::ObjectInterfaces.index()] =
            self.object_interfaces.capacity_usage();
        snapshot[GraphCapacityFamily::Materials.index()] = self.material_plans.capacity_usage();
        snapshot
    }

    /// Merge the current point-in-time usage into this attempt's peak sample.
    /// The normal path calls this before early owner release. RenderGraph Drop
    /// supplies a full sample when an early return skipped that point and a
    /// mipmap-only tail sample after execute otherwise, so clearing stores
    /// cannot make a busy attempt look idle.
    pub(crate) fn sample_retained_capacity(&mut self) {
        let snapshot = self.capacity_snapshot();
        for (peak, current) in self.capacity_sample.iter_mut().zip(snapshot) {
            peak.active_bytes = peak.active_bytes.max(current.active_bytes);
            peak.retained_bytes = peak.retained_bytes.max(current.retained_bytes);
            peak.baseline_bytes = peak.baseline_bytes.max(current.baseline_bytes);
        }
        self.capacity_sampled = true;
    }

    fn finish_retained_capacity_sample(&mut self) {
        // The normal submitted path samples immediately before releasing the
        // destructor-bearing prepare stores.  Re-walking every retained Vec,
        // map, and coordinator from `RenderGraph::drop` cannot raise that
        // already-captured peak for the prepare-owned families, and made the
        // capacity governor a measurable per-frame fixed cost. Execute may
        // still grow the mipmap coordinator's claim scratch, so retain that
        // one tail sample. Early-return and panic paths do not take the
        // explicit sample, so Drop still provides their full RAII fallback.
        if self.capacity_sampled {
            let mipmap = vec_footprint(&self.mipmap_batches, 16)
                + self.mipmap_encode_coordinator.capacity_usage();
            #[cfg(feature = "3dgs")]
            let mipmap = mipmap + vec_footprint(&self.gaussian_frame_batches, 16);
            let peak = &mut self.capacity_sample[GraphCapacityFamily::Mipmap.index()];
            peak.active_bytes = peak.active_bytes.max(mipmap.active_bytes);
            peak.retained_bytes = peak.retained_bytes.max(mipmap.retained_bytes);
            peak.baseline_bytes = peak.baseline_bytes.max(mipmap.baseline_bytes);
        } else {
            self.sample_retained_capacity();
        }
        if self.capacity_sampled {
            self.capacity_governor.observe(self.capacity_sample);
        }
        self.capacity_sample = [CapacityUsage::default(); GRAPH_CAPACITY_FAMILY_COUNT];
        self.capacity_sampled = false;
    }

    /// Queue one pressure-driven family trim. Selection uses the most recent
    /// attempt sample and is applied at the earliest safe `clear` boundary
    /// after any active global trim cooldown has elapsed. GPU upload staging
    /// is not part of the CPU-family estimate and is released independently.
    pub fn request_retained_capacity_trim(&mut self) {
        self.queue_write_batch.request_retained_trim();
        self.capacity_governor.request_trim();
    }

    /// Return the current estimated backing capacity and the maintenance
    /// governor's last-attempt state.
    #[must_use]
    pub fn retained_capacity_stats(&self) -> RdgRetainedCapacityStats {
        let snapshot = self.capacity_snapshot();
        let topology = snapshot[GraphCapacityFamily::Topology.index()].retained_bytes;
        let compile = snapshot[GraphCapacityFamily::CompileScratch.index()].retained_bytes;
        let total = snapshot.iter().fold(0usize, |bytes, usage| {
            bytes.saturating_add(usage.retained_bytes)
        });
        let governor = self.capacity_governor.stats();
        RdgRetainedCapacityStats {
            estimated_retained_bytes: total,
            estimated_topology_bytes: topology,
            estimated_compile_scratch_bytes: compile,
            estimated_attempt_store_bytes: total.saturating_sub(topology).saturating_sub(compile),
            estimated_renderer_owned_bytes: 0,
            estimated_gpu_scene_authority_bytes: 0,
            estimated_gpu_scene_scratch_bytes: 0,
            last_attempt_active_bytes: governor.usage.active_bytes,
            observed_attempts: governor.attempts,
            cooldown_attempts_remaining: governor.cooldown_remaining,
            trim_pending: governor.pending.is_some() || governor.explicit_request_queued,
            trim_count: governor.trim_count,
            last_trimmed_bytes: governor.last_trimmed_bytes,
            gpu_scene_trim_pending: false,
            gpu_scene_trim_count: 0,
            gpu_scene_last_trimmed_bytes: 0,
        }
    }

    fn trim_topology_capacity(&mut self, target_bytes: usize, retained_bytes: usize) {
        shrink_vec_by_family_ratio(&mut self.passes, 64, target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(&mut self.resources, 128, target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(
            &mut self.version_successors,
            128,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(&mut self.execution_queue, 64, target_bytes, retained_bytes);
        #[cfg(feature = "3dgs")]
        shrink_vec_by_family_ratio(&mut self.frame_drop_owners, 4, target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(&mut self.logical_reads, 256, target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(
            &mut self.physical_dependencies,
            256,
            target_bytes,
            retained_bytes,
        );
        shrink_hash_map_by_family_ratio(
            &mut self.persistent_texture_lookup,
            32,
            target_bytes,
            retained_bytes,
        );
        shrink_hash_map_by_family_ratio(
            &mut self.persistent_buffer_lookup,
            8,
            target_bytes,
            retained_bytes,
        );
        shrink_hash_map_by_family_ratio(
            &mut self.persistent_buffer_materializations,
            8,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.persistent_buffer_commit_groups,
            4,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.history_commit_requests,
            16,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.cache_commit_requests,
            16,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.scene_submission_demands,
            64,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.scene_submission_raw_demands,
            64,
            target_bytes,
            retained_bytes,
        );
        #[cfg(feature = "rdg_inspector")]
        shrink_vec_by_family_ratio(
            &mut self.current_group_stack,
            16,
            target_bytes,
            retained_bytes,
        );
        #[cfg(debug_assertions)]
        shrink_vec_by_family_ratio(
            &mut self.prev_execution_names,
            64,
            target_bytes,
            retained_bytes,
        );
    }

    fn trim_compile_capacity(&mut self, target_bytes: usize, retained_bytes: usize) {
        shrink_vec_by_family_ratio(&mut self.compile_stack, 128, target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(
            &mut self.compile_in_degrees,
            128,
            target_bytes,
            retained_bytes,
        );
        shrink_binary_heap_by_family_ratio(
            &mut self.compile_ready_heap,
            128,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.compile_reverse_offsets,
            129,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.compile_reverse_edges,
            256,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.compile_reverse_cursors,
            128,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.compile_resource_scratch,
            128,
            target_bytes,
            retained_bytes,
        );
        self.draw_texture_dependency_scratch
            .trim_capacity(256, target_bytes, retained_bytes);
        self.scene_submission_demand_scratch
            .trim_capacity(64, target_bytes, retained_bytes);
        self.scene_submission_resource_scratch
            .trim_capacity(256, target_bytes, retained_bytes);
        self.physical_dependency_scratch
            .trim_capacity(256, target_bytes, retained_bytes);
    }

    fn trim_mipmap_capacity(&mut self, target_bytes: usize, retained_bytes: usize) {
        shrink_vec_by_family_ratio(&mut self.mipmap_batches, 16, target_bytes, retained_bytes);
        self.mipmap_encode_coordinator
            .trim_capacity(target_bytes, retained_bytes);
        #[cfg(feature = "3dgs")]
        shrink_vec_by_family_ratio(
            &mut self.gaussian_frame_batches,
            16,
            target_bytes,
            retained_bytes,
        );
    }

    fn apply_pending_capacity_trim(&mut self) {
        let Some(PendingCapacityTrim {
            family,
            target_bytes,
            ..
        }) = self.capacity_governor.take_pending_target()
        else {
            return;
        };
        let before_snapshot = self.capacity_snapshot();
        let retained_before = before_snapshot[family].retained_bytes;
        let target_bytes = target_bytes.min(retained_before);
        match family {
            family if family == GraphCapacityFamily::Topology.index() => {
                self.trim_topology_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::CompileScratch.index() => {
                self.trim_compile_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::Mipmap.index() => {
                self.trim_mipmap_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::AssetTextures.index() => {
                self.asset_texture_imports
                    .trim_capacity(target_bytes, retained_before);
                self.asset_texture_plans
                    .trim_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::SceneBuffers.index() => {
                self.scene_buffer_imports
                    .trim_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::PreparedBindGroups.index() => {
                self.prepared_bind_groups
                    .trim_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::DrawPlans.index() => {
                self.draw_plans.trim_capacity(target_bytes, retained_before);
                self.scene_pipeline_prepare
                    .trim_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::SceneSubmissions.index() => {
                self.scene_submissions
                    .trim_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::PreparedDraws.index() => {
                self.prepared_draws
                    .trim_capacity(target_bytes, retained_before);
                self.scene_source_prepare
                    .trim_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::Geometry.index() => {
                self.geometry_frames
                    .trim_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::ObjectInterfaces.index() => {
                self.object_interfaces
                    .trim_capacity(target_bytes, retained_before);
            }
            family if family == GraphCapacityFamily::Materials.index() => {
                self.material_plans
                    .trim_capacity(target_bytes, retained_before);
            }
            _ => unreachable!("capacity governor selected an unknown family"),
        }
        let retained_after = self.capacity_snapshot()[family].retained_bytes;
        self.capacity_governor
            .complete_trim(retained_before, retained_after);
    }

    /// Clears all per-frame data and starts a fresh resource-identity attempt.
    /// Every previously returned `ResourceNodeId` becomes stale even when the
    /// retained vectors reuse the same numeric slots. Heap capacity is normally
    /// retained; a single governor-selected cold family may be trimmed here
    /// after sustained low utilization or an explicit pressure request.
    pub fn clear(&mut self) {
        // Allocate before touching retained state. Exhaustion therefore fails
        // atomically and can never make an old ID appear current again.
        self.resource_attempt = allocate_resource_graph_attempt_identity();
        if self.capacity_governor.needs_requested_trim_resolution() {
            let visible_capacity = self.capacity_snapshot();
            self.capacity_governor
                .resolve_requested_trim(visible_capacity);
        }
        self.passes.clear();
        self.resources.clear();
        self.version_successors.clear();
        self.execution_queue.clear();
        self.logical_reads.clear();
        #[cfg(debug_assertions)]
        self.logical_access_validation.clear_attempt();
        self.physical_dependencies.clear();
        self.in_place_hazard_scan = InPlaceHazardScan::new();
        #[cfg(test)]
        {
            self.in_place_hazard_compile_path = InPlaceHazardCompilePath::NotRequired;
        }
        self.transient_root_placement_ordered = true;
        self.compile_reverse_offsets.clear();
        self.compile_reverse_edges.clear();
        self.compile_reverse_cursors.clear();
        self.compile_stack.clear();
        self.compile_in_degrees.clear();
        self.compile_ready_heap.clear();
        self.compile_resource_scratch.clear();
        self.draw_texture_dependency_scratch.reset_active_len();
        self.scene_submission_demand_scratch.reset_active_len();
        self.scene_submission_resource_scratch.reset_active_len();
        self.physical_dependency_scratch.reset_active_len();
        self.scene_submission_demands.clear();
        self.scene_submission_raw_demands.clear();
        self.pass_setup_active = false;
        self.compile_phase = GraphCompilePhase::Building;
        self.persistent_texture_lookup.clear();
        self.persistent_buffer_lookup.clear();
        self.persistent_buffer_materializations.clear();
        self.submission_phase = GraphSubmissionPhase::Ready;
        self.history_commit_requests.clear();
        self.cache_commit_requests.clear();
        self.persistent_cache_finalization = None;
        self.release_frame_owners();
        // self.resource_registry.clear();
        #[cfg(feature = "rdg_inspector")]
        self.current_group_stack.clear();
        self.apply_pending_capacity_trim();
        self.capacity_sample = [CapacityUsage::default(); GRAPH_CAPACITY_FAMILY_COUNT];
        self.capacity_sampled = false;
        self.frame_owner_release_phase = FrameOwnerReleasePhase::Active;
    }

    /// Latest terminal standalone attempt, retained independently from graph
    /// topology. Renderer-owned attempts are exposed by
    /// `Renderer::latest_rdg_diagnostics`.
    #[must_use]
    pub fn latest_diagnostics(&self) -> Option<RdgFrameDiagnostics> {
        self.diagnostics.latest()
    }

    /// Logical resources read by one pass, in declaration order.
    #[must_use]
    pub fn pass_reads(&self, pass_index: usize) -> &[ErasedResourceNodeId] {
        &self.logical_reads[self.passes[pass_index].logical_read_range.clone()]
    }

    #[inline]
    #[must_use]
    pub(crate) fn resource_attempt(&self) -> GraphAttemptId {
        self.resource_attempt
    }

    #[inline]
    #[cfg(feature = "3dgs")]
    pub(crate) fn frame_owner_resolver(&self) -> FrameOwnerResolver<'_> {
        FrameOwnerResolver {
            attempt: self.resource_attempt,
            owners: &self.frame_drop_owners,
        }
    }

    /// Validate attempt ownership, bounds, and the marker's sealed resource
    /// class before an API entry point reads or mutates graph state.
    #[track_caller]
    pub(crate) fn validate_resource_node<T: GraphResourceType>(
        &self,
        id: ResourceNodeId<T>,
        operation: &str,
    ) -> usize {
        let raw = id.erase();
        assert_eq!(
            raw.attempt(),
            self.resource_attempt(),
            "RDG {operation} received a stale or foreign resource-node ID"
        );
        let index = raw.index() as usize;
        assert!(
            index < self.resources.len(),
            "RDG {operation} received an out-of-bounds resource-node ID"
        );
        assert_eq!(
            self.resources[index].class(),
            T::CLASS,
            "RDG {operation} received a resource-node ID with the wrong class"
        );
        index
    }

    /// Enumerates consumer pass indices for one resource in pass/read
    /// declaration order.
    ///
    /// This is a linear topology-inspection view derived from the canonical
    /// flat pass-read table. Runtime compilation should use pass-local reads or
    /// compiled physical adjacency instead of repeatedly scanning this view.
    pub fn resource_consumers(&self, resource_index: usize) -> impl Iterator<Item = usize> + '_ {
        assert!(
            resource_index < self.resources.len(),
            "resource consumer query is outside this graph"
        );
        self.passes
            .iter()
            .enumerate()
            .flat_map(move |(pass_index, _)| {
                let edge_count = self
                    .pass_reads(pass_index)
                    .iter()
                    .filter(|read| read.index() as usize == resource_index)
                    .count();
                std::iter::repeat_n(pass_index, edge_count)
            })
    }

    /// Unique physical prerequisite passes (RAW/WAR/WAW) required by one pass.
    /// RAW prerequisites retain first logical-read order; in-place hazards are
    /// appended in deterministic reader/resource order.
    ///
    /// The slice is empty before topology compilation. If compilation aborts,
    /// already-derived passes retain a valid prefix for post-mortem inspection;
    /// the next graph attempt clears every range and reuses the flat capacity.
    #[must_use]
    pub fn pass_physical_dependencies(&self, pass_index: usize) -> &[usize] {
        &self.physical_dependencies[self.passes[pass_index].physical_dependency_range.clone()]
    }

    #[cfg(any(test, feature = "rdg_bench_support"))]
    pub(crate) fn compiled_reverse_consumers(&self, producer_index: usize) -> &[usize] {
        let start = self.compile_reverse_offsets[producer_index];
        let end = self.compile_reverse_offsets[producer_index + 1];
        &self.compile_reverse_edges[start..end]
    }

    /// Append one logical read to the currently open pass range.
    pub(crate) fn append_pass_read(&mut self, pass_index: usize, read: ErasedResourceNodeId) {
        assert!(
            self.pass_setup_active,
            "logical reads may only be appended during pass setup"
        );
        assert_eq!(
            pass_index + 1,
            self.passes.len(),
            "logical reads must target the currently open final pass"
        );
        let reads_old_version = append_logical_read(
            &mut self.logical_reads,
            &mut self.passes[pass_index],
            &mut self.resources,
            &self.version_successors,
            read,
        );
        // A read declared after an in-place successor exists may survive DPE
        // and need WAR ordering.
        self.in_place_hazard_scan.require_resource_chain_if(
            &self.resources,
            &self.version_successors,
            read.index() as usize,
            reads_old_version,
        );
    }

    /// Make one pass's logical-read view empty and remove its resource-side
    /// consumer edges without shifting later pass ranges. The retained flat
    /// bytes are discarded on the next clear.
    fn clear_pass_reads(&mut self, pass_index: usize) {
        let range = self.passes[pass_index].logical_read_range.clone();
        for read_index in range.clone() {
            let resource_index = self.logical_reads[read_index].index() as usize;
            if let Some(resource) = self.resources.get_mut(resource_index) {
                resource.remove_consumer_edge();
            }
        }
        let start = range.start;
        self.passes[pass_index].logical_read_range = start..start;
    }

    /// Roll back only logical-read staging when a setup closure unwinds.
    /// Other attempt topology remains forensic-only until the next clear, but
    /// no trailing reads or consumer edges may leak into that next attempt.
    fn rollback_active_pass_reads(&mut self) {
        if !self.pass_setup_active {
            return;
        }
        let Some(pass_index) = self.passes.len().checked_sub(1) else {
            return;
        };
        let range = self.passes[pass_index].logical_read_range.clone();
        let logical_read_count = self.logical_reads.len();
        if range.start <= logical_read_count {
            let valid_end = range.end.min(logical_read_count);
            for read_index in range.start..valid_end {
                let resource_index = self.logical_reads[read_index].index() as usize;
                if let Some(resource) = self.resources.get_mut(resource_index) {
                    resource.remove_consumer_edge();
                }
            }
            self.logical_reads.truncate(range.start);
        }
        let cleared_start = range.start.min(self.logical_reads.len());
        self.passes[pass_index].logical_read_range = cleared_start..cleared_start;
    }

    /// Canonicalize backend-neutral submission demands and attach their mixed
    /// texture/buffer dependencies once after pass setup.
    ///
    /// Both dense sets retain capacity across attempts. Plan order follows
    /// first demand; resource order follows the first occurrence across direct
    /// reads and submission dependencies.
    fn finalize_pass_scene_submission_demands(&mut self, pass_index: usize) {
        let canonical_start = self.scene_submission_demands.len();
        if self.scene_submission_raw_demands.is_empty() {
            self.passes[pass_index].scene_submission_demand_range =
                canonical_start..canonical_start;
            return;
        }

        self.scene_submission_demand_scratch
            .begin(self.scene_submissions.plan_count());
        let raw_demand_count = self.scene_submission_raw_demands.len();
        let mut unique_demand_count = 0;
        for raw_index in 0..raw_demand_count {
            let id = self.scene_submission_raw_demands[raw_index];
            let dense_index = self
                .scene_submissions
                .reserved_index(id)
                .expect("scene-submission demand does not belong to this graph attempt");
            if self.scene_submission_demand_scratch.insert(dense_index) {
                self.scene_submission_raw_demands[unique_demand_count] = id;
                unique_demand_count += 1;
            }
        }
        self.scene_submission_raw_demands
            .truncate(unique_demand_count);
        self.scene_submission_demands
            .extend_from_slice(&self.scene_submission_raw_demands);
        let canonical_end = self.scene_submission_demands.len();
        self.passes[pass_index].scene_submission_demand_range = canonical_start..canonical_end;

        self.scene_submission_resource_scratch
            .begin(self.resources.len());
        let existing_read_count = self.pass_reads(pass_index).len();
        for read_index in 0..existing_read_count {
            let read = self.pass_reads(pass_index)[read_index];
            self.scene_submission_resource_scratch
                .insert(read.index() as usize);
        }

        for demand_index in canonical_start..canonical_end {
            let id = self.scene_submission_demands[demand_index];
            let dependencies = self
                .scene_submissions
                .dependencies(id)
                .expect("canonical scene-submission demand became stale");
            for &dependency in dependencies {
                let resource_index = dependency.index() as usize;
                assert!(
                    resource_index < self.resources.len(),
                    "pass '{}' demanded a scene-submission resource from another graph",
                    self.passes[pass_index].name
                );
                if !self
                    .scene_submission_resource_scratch
                    .insert(resource_index)
                {
                    continue;
                }
                let reads_old_version = append_logical_read(
                    &mut self.logical_reads,
                    &mut self.passes[pass_index],
                    &mut self.resources,
                    &self.version_successors,
                    dependency,
                );
                self.in_place_hazard_scan.require_resource_chain_if(
                    &self.resources,
                    &self.version_successors,
                    resource_index,
                    reads_old_version,
                );
            }
        }
    }

    #[inline]
    #[cfg(any(test, feature = "rdg_bench_support"))]
    pub(crate) fn pass_scene_submission_demands(
        &self,
        pass_index: usize,
    ) -> &[SceneSubmissionPlanId] {
        &self.scene_submission_demands[self.passes[pass_index]
            .scene_submission_demand_range
            .clone()]
    }

    #[inline]
    #[cfg(any(test, feature = "rdg_bench_support"))]
    pub(crate) fn scene_submission_is_live(&self, id: SceneSubmissionPlanId) -> bool {
        self.scene_submissions.is_live(id)
    }

    /// Immediately releases Drop-bearing owners captured by one graph attempt.
    ///
    /// Topology and execution records intentionally remain available after a
    /// successful frame for inspection. Keeping owner cleanup separate from
    /// [`Self::clear`] also lets the engine's frame-attempt guard release
    /// abandoned WGPU and asset owners during unwinding instead of retaining
    /// them until the next graph is constructed.
    pub(crate) fn release_prepare_owners(&mut self) {
        if self.frame_owner_release_phase != FrameOwnerReleasePhase::Active {
            return;
        }
        self.scene_pipeline_prepare.clear();
        self.scene_source_prepare.clear();
        // Source records address resource slots owned by draw_plans, so drop
        // those records before resetting the sibling interface/asset tables.
        self.prepared_draws.clear();
        self.object_interfaces.clear();
        self.geometry_frames.clear();
        self.material_plans.clear();
        self.asset_texture_plans.clear();
        self.frame_owner_release_phase = FrameOwnerReleasePhase::PrepareReleased;
    }

    pub(crate) fn release_frame_owners(&mut self) {
        if self.frame_owner_release_phase == FrameOwnerReleasePhase::FrameReleased {
            return;
        }
        self.asset_texture_imports.clear();
        self.scene_buffer_imports.clear();
        self.mipmap_batches.clear();
        self.mipmap_encode_coordinator.clear();
        self.prepared_bind_groups.clear();
        #[cfg(feature = "3dgs")]
        self.frame_drop_owners.clear();
        // Transaction staging is consumed by execute, so it deliberately
        // survives `release_prepare_owners`. This terminal boundary drops it
        // for submitted, abandoned, and unwinding attempts alike.
        self.persistent_buffer_commit_groups.clear();
        self.queue_write_batch.release_attempt();
        self.release_prepare_owners();
        self.scene_submissions.clear();
        self.draw_plans.clear();
        self.global_state_attempt.clear();
        #[cfg(feature = "3dgs")]
        self.gaussian_frame_batches.clear();
        self.frame_owner_release_phase = FrameOwnerReleasePhase::FrameReleased;
    }

    /// Invalidates arena-backed runtime nodes while retaining pure topology
    /// metadata for inspection after the frame finishes.
    fn invalidate_pass_nodes(&mut self) {
        for pass in &mut self.passes {
            pass.node = None;
        }
    }

    fn stage_mipmap_requests(&mut self, requests: Vec<MipmapRequest>) -> Option<MipmapBatchId> {
        if requests.is_empty() {
            return None;
        }

        let batch = MipmapBatchId::from_index(self.mipmap_batches.len());
        self.mipmap_batches
            .push(Some(MipmapRequestBatch::new(requests)));
        Some(batch)
    }

    fn commit_submitted_mipmap_batch(
        &mut self,
        batch: MipmapBatchId,
    ) -> Result<(), MipmapPublicationFailure> {
        let slot = self
            .mipmap_batches
            .get_mut(batch.index())
            .ok_or(MipmapPublicationFailure::UnknownBatch)?;
        let attempt = slot
            .take()
            .ok_or(MipmapPublicationFailure::AlreadyConsumed)?;
        if !attempt.was_encoded() {
            return Err(MipmapPublicationFailure::NotEncoded);
        }
        attempt.publish_submitted();
        Ok(())
    }

    #[cfg(feature = "3dgs")]
    fn stage_gaussian_frame_batch(
        &mut self,
        assets: Vec<GaussianFrameAsset>,
        residency: crate::graph::gaussian_render_domain::GaussianRenderAttemptView<
            crate::graph::gaussian_render_domain::GaussianGpuPage,
        >,
    ) -> Option<GaussianFrameBatchId> {
        if assets.is_empty() {
            return None;
        }

        let batch = GaussianFrameBatchId::from_index(self.gaussian_frame_batches.len());
        self.gaussian_frame_batches
            .push(Some(GaussianFrameBatch::new(assets, residency)));
        Some(batch)
    }

    #[cfg(feature = "3dgs")]
    fn release_gaussian_frame_batch(&mut self, batch: GaussianFrameBatchId) {
        self.gaussian_frame_batches[batch.index()]
            .take()
            .expect("Gaussian frame batch already released");
    }

    /// Dumps a compact, human-oriented Mermaid view of the current topology.
    #[must_use]
    pub fn dump_mermaid(&self) -> String {
        self.dump_mermaid_with_mode(MermaidDumpMode::Compact)
    }

    /// Dumps the exact pass/resource topology as a Mermaid flowchart.
    #[must_use]
    pub fn dump_mermaid_full(&self) -> String {
        self.dump_mermaid_with_mode(MermaidDumpMode::Full)
    }

    /// Dumps the current Render Graph topology using the requested detail.
    #[must_use]
    pub fn dump_mermaid_with_mode(&self, mode: MermaidDumpMode) -> String {
        use std::fmt::Write;
        let mut out = String::new();

        writeln!(&mut out, "flowchart TD").unwrap();

        writeln!(
            &mut out,
            "    classDef alive fill:#2b3c5a,stroke:#4a6f9f,stroke-width:2px,color:#fff,rx:5,ry:5;"
        )
        .unwrap();

        let compact_asset_inputs = matches!(mode, MermaidDumpMode::Compact);
        let mut asset_input_edge_counts =
            compact_asset_inputs.then(|| vec![0usize; self.passes.len()]);
        let mut asset_input_edges = FxHashSet::default();
        let mut declared_asset_inputs = 0usize;
        let mut live_asset_resources =
            compact_asset_inputs.then(|| vec![false; self.resources.len()]);
        let mut read_edges = String::new();

        if compact_asset_inputs {
            for res in &self.resources {
                if res.asset_texture_import_id().is_none() {
                    continue;
                }
                if !res.is_external || res.producer.is_some() || res.alias_of.is_some() {
                    continue;
                }
                declared_asset_inputs += 1;
            }
        }

        // Logical reads are the canonical consumer topology. Scan them exactly
        // once to derive both human-facing edges and compact Asset Texture
        // aggregation; ResourceRecord intentionally stores only an edge count.
        for consumer_index in 0..self.passes.len() {
            for &read_id in self.pass_reads(consumer_index) {
                let resource_index = read_id.index() as usize;
                let res = &self.resources[resource_index];
                let asset_import = res.asset_texture_import_id();
                let compact_asset_root = compact_asset_inputs
                    && asset_import.is_some()
                    && res.is_external
                    && res.producer.is_none()
                    && res.alias_of.is_none();

                if compact_asset_root {
                    if self.passes[consumer_index].reference_count > 0 {
                        live_asset_resources
                            .as_mut()
                            .expect("compact Asset Texture live set missing")[resource_index] =
                            true;
                    }
                    let import = asset_import.expect("compact Asset Texture import missing");
                    if asset_input_edges.insert((import, consumer_index)) {
                        asset_input_edge_counts
                            .as_mut()
                            .expect("compact Asset Texture counts missing")[consumer_index] += 1;
                    }
                    continue;
                }

                if res.is_external
                    && res.producer.is_none()
                    && !(compact_asset_inputs && asset_import.is_some())
                {
                    writeln!(
                        &mut read_edges,
                        "    IN_{resource_index} -.-> P{consumer_index};",
                    )
                    .unwrap();
                }

                if let Some(producer_index) = res.producer {
                    let edge_style = if res.alias_of.is_some() { "==>" } else { "-->" };
                    let name = Self::escape_mermaid_label(res.name);
                    writeln!(
                        &mut read_edges,
                        "    P{producer_index} {edge_style}|\"{name}\"| P{consumer_index};"
                    )
                    .unwrap();
                }
            }
        }
        let live_asset_inputs = live_asset_resources
            .as_deref()
            .map_or(0, |live| live.iter().filter(|&&is_live| is_live).count());
        writeln!(
            &mut out,
            "    classDef dead fill:#222,stroke:#555,stroke-width:2px,stroke-dasharray: 5 5,color:#777,rx:5,ry:5;"
        )
        .unwrap();
        writeln!(
            &mut out,
            "    classDef external_out fill:#5a2b3c,stroke:#9f4a6f,stroke-width:2px,color:#fff;"
        )
        .unwrap();
        writeln!(
            &mut out,
            "    classDef external_in fill:#3c5a2b,stroke:#6f9f4a,stroke-width:2px,color:#fff;"
        )
        .unwrap();

        if compact_asset_inputs && declared_asset_inputs > 0 {
            if self.compile_phase.topology_compiled() {
                writeln!(
                    &mut out,
                    "    ASSET_TEXTURES_IN[\"Asset Textures<br/>declared {declared_asset_inputs} · live {live_asset_inputs}\"]:::external_in"
                )
                .unwrap();
            } else {
                writeln!(
                    &mut out,
                    "    ASSET_TEXTURES_IN[\"Asset Textures<br/>declared {declared_asset_inputs} · live pending\"]:::external_in"
                )
                .unwrap();
            }
        }

        #[cfg(feature = "rdg_inspector")]
        {
            #[derive(Default)]
            struct GroupNode {
                name: &'static str,
                passes: Vec<usize>,
                children: Vec<GroupNode>,
            }

            impl GroupNode {
                fn insert(&mut self, path: &[&'static str], pass_idx: usize) {
                    if path.is_empty() {
                        self.passes.push(pass_idx);
                    } else {
                        let next_name = path[0];
                        if let Some(child) = self.children.iter_mut().find(|c| c.name == next_name)
                        {
                            child.insert(&path[1..], pass_idx);
                        } else {
                            let mut new_child = GroupNode {
                                name: next_name,
                                ..Default::default()
                            };
                            new_child.insert(&path[1..], pass_idx);
                            self.children.push(new_child);
                        }
                    }
                }

                fn write_mermaid(
                    &self,
                    out: &mut String,
                    storage: &GraphStorage,
                    depth: usize,
                    next_group_id: &mut usize,
                ) {
                    use std::fmt::Write;
                    const STYLES: &[(&str, &str)] = &[
                        ("#3b82f614", "#3b82f6"),
                        ("#10b98114", "#10b981"),
                        ("#8b5cf614", "#8b5cf6"),
                        ("#f59e0b14", "#f59e0b"),
                        ("#ef444414", "#ef4444"),
                        ("#ec489914", "#ec4899"),
                        ("#06b6d414", "#06b6d4"),
                    ];

                    let indent = "    ".repeat(depth);
                    let group_id = if self.name.is_empty() {
                        None
                    } else {
                        let id = format!("G{}", *next_group_id);
                        *next_group_id += 1;
                        Some(id)
                    };

                    if let Some(group_id) = &group_id {
                        let label = GraphStorage::escape_mermaid_label(self.name);
                        writeln!(out, "{indent}subgraph {group_id} [\"{label}\"]").unwrap();
                        writeln!(out, "{indent}    direction TB").unwrap();
                    }

                    let inner_indent = if self.name.is_empty() {
                        indent.clone()
                    } else {
                        format!("{indent}    ")
                    };

                    for &pass_idx in &self.passes {
                        GraphStorage::write_pass_node(
                            out,
                            pass_idx,
                            &storage.passes[pass_idx],
                            &inner_indent,
                        );
                    }

                    for child in &self.children {
                        child.write_mermaid(
                            out,
                            storage,
                            if self.name.is_empty() {
                                depth
                            } else {
                                depth + 1
                            },
                            next_group_id,
                        );
                    }

                    if let Some(group_id) = &group_id {
                        writeln!(out, "{indent}end").unwrap();

                        let hash = self
                            .name
                            .bytes()
                            .fold(0usize, |acc, b| acc.wrapping_add(b as usize));

                        let (bg, stroke) = STYLES[hash % STYLES.len()];

                        writeln!(
                            out,
                            "{indent}style {group_id} fill:{bg},stroke:{stroke},stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10"
                        ).unwrap();
                    }
                }
            }

            let mut root = GroupNode::default();
            for (i, pass) in self.passes.iter().enumerate() {
                root.insert(&pass.groups, i);
            }

            let mut next_group_id = 0;
            root.write_mermaid(&mut out, self, 1, &mut next_group_id);
        }

        #[cfg(not(feature = "rdg_inspector"))]
        {
            writeln!(&mut out, "\n    %% --- Passes ---").unwrap();
            for (i, pass) in self.passes.iter().enumerate() {
                Self::write_pass_node(&mut out, i, pass, "    ");
            }
        }

        writeln!(&mut out, "\n    %% --- Data Flow (Edges) ---").unwrap();

        for (i, res) in self.resources.iter().enumerate() {
            if res.is_external {
                if compact_asset_inputs && res.asset_texture_import_id().is_some() {
                    continue;
                }
                if res.producer.is_none() {
                    let name = Self::escape_mermaid_label(res.name);
                    writeln!(&mut out, "    IN_{i}[\"{name}\"]:::external_in").unwrap();
                }
                if self.is_declared_terminal_output(i) {
                    let name = Self::escape_mermaid_label(res.name);
                    writeln!(&mut out, "    OUT_{i}[/\"{name}\"/]:::external_out").unwrap();
                }
            }
        }

        out.push_str(&read_edges);

        // Preserve the declared-output contract after edge contraction: an
        // aliased source ResourceRecord can inherit output-root metadata, but
        // only IDs still present in a pass's writes are graph outputs.
        for (producer_index, pass) in self.passes.iter().enumerate() {
            for &write_id in &pass.writes {
                let res = &self.resources[write_id.index() as usize];
                if Self::is_terminal_external_output(res) {
                    writeln!(
                        &mut out,
                        "    P{producer_index} --> OUT_{};",
                        write_id.index()
                    )
                    .unwrap();
                }
            }
        }

        if let Some(asset_input_edge_counts) = asset_input_edge_counts {
            for (pass_idx, count) in asset_input_edge_counts.into_iter().enumerate() {
                if count == 0 {
                    continue;
                }
                writeln!(
                    &mut out,
                    "    ASSET_TEXTURES_IN -.->|\"{count} texture{}\"| P{pass_idx};",
                    if count == 1 { "" } else { "s" }
                )
                .unwrap();
            }
        }

        out
    }

    fn write_pass_node(out: &mut String, index: usize, pass: &PassRecord, indent: &str) {
        use std::fmt::Write;
        let class = if pass.reference_count > 0 {
            "alive"
        } else {
            "dead"
        };
        let name = Self::escape_mermaid_label(pass.name);
        writeln!(out, "{indent}P{index}([\"{name}\"]):::{class}").unwrap();
    }

    fn escape_mermaid_label(label: &str) -> String {
        let mut escaped = String::with_capacity(label.len());
        for character in label.chars() {
            match character {
                '&' => escaped.push_str("&amp;"),
                '"' => escaped.push_str("&quot;"),
                '<' => escaped.push_str("&lt;"),
                '>' => escaped.push_str("&gt;"),
                '\n' => escaped.push_str("<br/>"),
                '\r' => {}
                _ => escaped.push(character),
            }
        }
        escaped
    }

    #[inline]
    fn is_terminal_external_output(res: &ResourceRecord) -> bool {
        res.is_external
            && res.is_output_root
            && res.producer.is_some()
            && res.consumer_edge_count() == 0
    }

    #[inline]
    fn is_declared_terminal_output(&self, resource_index: usize) -> bool {
        let res = &self.resources[resource_index];
        Self::is_terminal_external_output(res)
            && res.producer.is_some_and(|producer_index| {
                self.passes[producer_index]
                    .writes
                    .iter()
                    .any(|write| write.index() as usize == resource_index)
            })
    }
}

/// Zero-drop marker trait for PassNodes.
trait AssertNoDrop {
    const VALID: ();
}

// Any PassNode that requires Drop will fail to compile due to the static assertion in AssertNoDrop::VALID.
impl<T> AssertNoDrop for T {
    // This constant will fail to compile if T needs Drop, which enforces that PassNodes cannot have destructors or own heap data.
    const VALID: () = assert!(
        !std::mem::needs_drop::<Self>(),
        "FATAL ERROR: PassNode MUST NOT implement Drop or contain heap allocations (like Arc, Vec, String). It must be a POD type or only hold references."
    );
}

/// Declarative Render Graph — per-frame view with lifetime `'a`.
///
/// Provides graph construction plus standalone topology compilation and
/// transient materialization. A standalone caller creates it with [`Self::new`]
/// and owns the public compile barrier. Renderer-managed graphs are created
/// internally by [`FrameComposer`](crate::graph::FrameComposer); custom hooks
/// receive a build-phase view, while the composer retains compilation,
/// preparation, execution, submission, and presentation authority.
///
/// Both paths borrow a [`GraphStorage`] and [`FrameArena`], ensuring that:
///
/// - All `PassNode<'a>` values can borrow data with frame scope.
/// - The underlying `Vec` capacity is silently reused across frames.
/// - The `RenderGraph` is *not* `'static`, accurately reflecting its
///   single-frame semantic lifetime.
pub struct RenderGraph<'a> {
    pub(crate) storage: &'a mut GraphStorage,
    arena: &'a FrameArena,
    renderer_diagnostics: Option<&'a RdgDiagnosticsRecorder>,
    standalone_diagnostics: Option<RdgStandaloneAttempt>,
}

impl Drop for RenderGraph<'_> {
    fn drop(&mut self) {
        // Raw demand staging is meaningful only while one setup closure is
        // running. In particular, do not let a setup panic leave stale IDs for
        // retained-topology inspection or a later attempt.
        self.storage.rollback_active_pass_reads();
        self.storage.scene_submission_raw_demands.clear();
        self.storage.pass_setup_active = false;
        // NodeSlot erases the arena lifetime behind a raw trait-object pointer.
        // Remove every slot at the graph boundary so resetting FrameArena can
        // never leave a callable dangling node in retained topology metadata.
        self.storage.invalidate_pass_nodes();
        // Finalize the attempt's allocation-free capacity sample before any
        // remaining Drop-bearing store is cleared. Actual trimming is deferred
        // to the next GraphStorage::clear maintenance boundary.
        self.storage.finish_retained_capacity_sample();
        // Successful submission paths have already consumed/published their
        // producer attempts; prepared bind-group clones intentionally remain
        // owned through execute and are released here. On panic or early abort
        // this is also the frame-attempt RAII boundary that prevents
        // GraphStorage from pinning physical textures, mip requests, Gaussian
        // asset Arcs, or WGPU bind groups until a later graph is constructed.
        self.storage.release_frame_owners();
        // Renderer attempts remain owned by FrameComposer so target/present
        // paths can publish one terminal snapshot after graph owners drop.
        // A standalone graph owns its plain active snapshot directly and
        // publishes it here without adding interior mutability to public
        // GraphStorage.
        if let Some(attempt) = self.standalone_diagnostics.take() {
            self.storage.diagnostics.publish(attempt);
        }
    }
}

impl<'a> RenderGraph<'a> {
    /// Creates a new per-frame render graph view.
    ///
    /// Clears the storage's previous per-frame attempt, retains its reusable
    /// capacity, and starts standalone diagnostics. The caller may then build
    /// passes and invoke [`Self::compile_topology`] or [`Self::compile`].
    pub fn new(storage: &'a mut GraphStorage, arena: &'a FrameArena) -> Self {
        storage.clear();
        let standalone_diagnostics = storage.diagnostics.begin_attempt();
        Self {
            storage,
            arena,
            renderer_diagnostics: None,
            standalone_diagnostics: Some(standalone_diagnostics),
        }
    }

    /// Benchmark-only constructor for same-binary diagnostics A/B measurements.
    ///
    /// The disabled branch preserves the exact graph topology path while
    /// omitting attempt creation, counter updates, and terminal publication.
    /// This API is crate-private and absent from shipping builds.
    #[cfg(any(test, feature = "rdg_bench_support"))]
    pub(crate) fn new_for_benchmark(
        storage: &'a mut GraphStorage,
        arena: &'a FrameArena,
        diagnostics_enabled: bool,
    ) -> Self {
        storage.clear();
        let standalone_diagnostics =
            diagnostics_enabled.then(|| storage.diagnostics.begin_attempt());
        Self {
            storage,
            arena,
            renderer_diagnostics: None,
            standalone_diagnostics,
        }
    }

    /// Creates the graph view for an attempt already started by `Renderer`.
    pub(crate) fn from_started_renderer_attempt(
        storage: &'a mut GraphStorage,
        arena: &'a FrameArena,
        diagnostics: &'a RdgDiagnosticsRecorder,
    ) -> Self {
        assert_eq!(
            diagnostics.active_owner(),
            Some(RdgAttemptOwner::Renderer),
            "FrameComposer constructed a RenderGraph without a Renderer attempt"
        );
        debug_assert!(storage.passes.is_empty());
        debug_assert!(storage.resources.is_empty());
        debug_assert_eq!(storage.execution_queue.len(), 0);
        debug_assert_eq!(storage.compile_phase, GraphCompilePhase::Building);
        diagnostics.enter_phase(RdgFramePhase::BuildGraph);
        Self {
            storage,
            arena,
            renderer_diagnostics: Some(diagnostics),
            standalone_diagnostics: None,
        }
    }

    /// Current in-progress diagnostics for this graph attempt.
    #[must_use]
    pub fn diagnostics(&self) -> RdgFrameDiagnostics {
        if let Some(diagnostics) = self.renderer_diagnostics {
            diagnostics
                .current()
                .expect("live RenderGraph lost its Renderer diagnostics attempt")
        } else {
            self.standalone_diagnostics
                .as_ref()
                .expect("live standalone RenderGraph lost its diagnostics attempt")
                .current()
        }
    }

    #[inline]
    fn enter_diagnostics_phase(&mut self, phase: RdgFramePhase) {
        if let Some(diagnostics) = self.renderer_diagnostics {
            diagnostics.enter_phase(phase);
        } else {
            #[cfg(any(test, feature = "rdg_bench_support"))]
            if self.standalone_diagnostics.is_none() {
                return;
            }
            self.standalone_diagnostics
                .as_mut()
                .expect("standalone diagnostics attempt missing")
                .enter_phase(phase);
        }
    }

    #[inline]
    fn record_declared_pass(&mut self) {
        if let Some(diagnostics) = self.renderer_diagnostics {
            diagnostics.record_declared_pass();
        } else {
            #[cfg(any(test, feature = "rdg_bench_support"))]
            if self.standalone_diagnostics.is_none() {
                return;
            }
            self.standalone_diagnostics
                .as_mut()
                .expect("standalone diagnostics attempt missing")
                .record_declared_pass();
        }
    }

    #[inline]
    fn record_folded_pass(&mut self) {
        if let Some(diagnostics) = self.renderer_diagnostics {
            diagnostics.record_folded_pass();
        } else {
            #[cfg(any(test, feature = "rdg_bench_support"))]
            if self.standalone_diagnostics.is_none() {
                return;
            }
            self.standalone_diagnostics
                .as_mut()
                .expect("standalone diagnostics attempt missing")
                .record_folded_pass();
        }
    }

    #[inline]
    fn record_compiled_live_passes(&mut self, live_passes: usize) {
        if let Some(diagnostics) = self.renderer_diagnostics {
            diagnostics.record_compiled_live_passes(live_passes);
        } else {
            #[cfg(any(test, feature = "rdg_bench_support"))]
            if self.standalone_diagnostics.is_none() {
                return;
            }
            self.standalone_diagnostics
                .as_mut()
                .expect("standalone diagnostics attempt missing")
                .record_compiled_live_passes(live_passes);
        }
    }

    /// Explicitly ends this graph attempt and releases its arena-backed nodes
    /// and Drop-bearing frame owners.
    ///
    /// A standalone graph is reported as
    /// [`RdgAttemptOutcome::CompletedWithoutSubmission`](crate::graph::RdgAttemptOutcome::CompletedWithoutSubmission).
    /// Calling `finish` also makes the lifetime boundary clear when code needs
    /// to borrow a Feature again after building the graph. This method does not
    /// submit GPU commands.
    pub fn finish(mut self) {
        if let Some(diagnostics) = self.standalone_diagnostics.as_mut() {
            diagnostics.mark_completed_without_submission();
        }
    }

    #[inline]
    pub(crate) fn assert_topology_mutable(&self) {
        assert!(
            self.storage.persistent_cache_finalization.is_none(),
            "render graph topology is frozen after persistent cache finalization"
        );
        assert!(
            self.storage.compile_phase == GraphCompilePhase::Building,
            "render graph topology is frozen after compilation"
        );
    }

    /// Allocates a copy of `src` on the per-frame arena.
    ///
    /// Returns a slice reference valid for the frame lifetime `'a`.
    /// Requires `T: Copy` to ensure no `Drop` glue.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn alloc_slice<T: Copy>(&self, src: &[T]) -> &'a [T] {
        self.arena.alloc_slice_copy(src)
    }

    /// Allocates and initializes a POD slice directly on the frame arena.
    ///
    /// This is the zero-temporary counterpart of [`Self::alloc_slice`] for
    /// graph-build projections whose final length is known up front.
    #[inline]
    pub(crate) fn alloc_slice_fill_with<T: Copy>(
        &self,
        len: usize,
        fill: impl FnMut(usize) -> T,
    ) -> &'a [T] {
        self.arena.alloc_slice_fill_with(len, fill)
    }

    /// Allocates a mutable POD slice initialized with one copied value.
    ///
    /// This supports graph-build reservations whose exact element count is
    /// known up front while later values require mutable graph access. The
    /// slice remains frame-scoped and owns no Drop-bearing payload.
    #[inline]
    pub(crate) fn alloc_slice_fill_copy_mut<T: Copy>(&self, len: usize, value: T) -> &'a mut [T] {
        self.arena.alloc_slice_fill_copy(len, value)
    }

    /// Allocates a mutable copy of `src` on the per-frame arena.
    #[inline]
    pub(crate) fn alloc_slice_mut<T: Copy>(&self, src: &[T]) -> &'a mut [T] {
        self.arena.alloc_slice_copy(src)
    }

    /// Allocates frame-scoped shared state used to hand prepared physical
    /// resources from a producer node to its consumers.
    ///
    /// The value must not require explicit teardown: the frame arena is reset
    /// as a whole after graph execution. Pass nodes should store only a
    /// reference to the returned value, keeping their own payloads POD.
    #[inline]
    pub(crate) fn alloc_shared_state<T>(&self, value: T) -> &'a T {
        self.arena.alloc(value)
    }

    /// Moves a destructor-bearing shared value into graph-attempt ownership.
    ///
    /// Pass nodes carry only the returned Copy ID and resolve it through the
    /// execute context for this exact graph attempt. The value is destroyed by
    /// `release_frame_owners` on every submitted, abandoned, and unwinding
    /// path.
    #[cfg(feature = "3dgs")]
    pub(crate) fn stage_owned_shared_state<T>(&mut self, value: T) -> FrameOwnerId<T>
    where
        T: Any + Send + Sync,
    {
        let index = u32::try_from(self.storage.frame_drop_owners.len())
            .expect("frame-owner count exceeds u32");
        self.storage.frame_drop_owners.push(Box::new(value));
        FrameOwnerId {
            attempt: self.storage.resource_attempt,
            index,
            marker: PhantomData,
        }
    }

    #[cfg(all(test, feature = "3dgs"))]
    fn resolve_owned_shared_state<T>(&self, id: FrameOwnerId<T>) -> &T
    where
        T: Any + Send + Sync,
    {
        self.storage.frame_owner_resolver().resolve(id)
    }

    /// Reserve the backend-neutral scene-submission plan for one canonical
    /// draw recipe. The current CpuDirect backend and its texture dependencies
    /// remain private to GraphStorage.
    pub(crate) fn reserve_scene_submission(
        &mut self,
        key: SceneSubmissionKey,
    ) -> SceneSubmissionPlanId {
        self.assert_topology_mutable();
        let draw_plans = &mut self.storage.draw_plans;
        let submissions = &mut self.storage.scene_submissions;
        let draw_plan = draw_plans.reserve_plan(key.cpu_direct_key());
        let dependency_key = draw_plans.mark_topology_demanded(draw_plan);
        let dependencies = draw_plans.texture_dependencies(dependency_key);
        submissions.reserve_cpu_direct_textures(draw_plans, draw_plan, dependencies)
    }

    /// Coordinator-only reservation for a GPU-indirect scene submission.
    ///
    /// Feature passes still receive only the returned backend-neutral ID. The
    /// descriptor's typed Buffer resources become ordinary RDG dependencies.
    #[cfg(test)]
    pub(super) fn reserve_gpu_indirect_scene_submission(
        &mut self,
        descriptor: GpuIndirectPlanDescriptor,
    ) -> SceneSubmissionPlanId {
        let dependency_key = descriptor.key().cpu_direct_key();
        self.reserve_gpu_indirect_scene_submission_with_dependencies(descriptor, dependency_key)
    }

    fn reserve_gpu_indirect_scene_submission_with_dependencies(
        &mut self,
        descriptor: GpuIndirectPlanDescriptor,
        dependency_key: DrawPlanKey,
    ) -> SceneSubmissionPlanId {
        self.assert_topology_mutable();
        self.validate_gpu_indirect_scene_submission_descriptor(descriptor);
        let dependencies = self.storage.draw_plans.texture_dependencies(dependency_key);
        self.storage
            .scene_submissions
            .reserve_gpu_indirect_with_textures(descriptor, dependencies)
    }

    fn validate_gpu_indirect_scene_submission_descriptor(
        &self,
        descriptor: GpuIndirectPlanDescriptor,
    ) {
        let validate_storage = |node: BufferNodeId, role: &str| {
            let index = self
                .storage
                .validate_resource_node(node, "GPU-indirect descriptor validation");
            let resource = &self.storage.resources[index];
            let desc = resource.buffer_desc();
            assert!(
                desc.usage.contains(wgpu::BufferUsages::STORAGE),
                "GPU-indirect {role} buffer '{}' must include STORAGE usage",
                resource.name
            );
            desc
        };
        validate_storage(descriptor.instance_table(), "instance-table");
        validate_storage(descriptor.candidate_instances(), "candidate-instance");
        validate_storage(descriptor.visible_instances(), "visible-instance");
        let arguments = validate_storage(descriptor.indirect_arguments(), "argument");
        assert!(
            arguments.usage.contains(wgpu::BufferUsages::INDIRECT),
            "GPU-indirect argument buffer must include INDIRECT usage"
        );
        assert_eq!(
            descriptor.indirect_offset() % 4,
            0,
            "GPU-indirect first-active argument offset must be 4-byte aligned"
        );
        assert_eq!(
            descriptor.indirect_window_start() % 4,
            0,
            "GPU-indirect argument window start must be 4-byte aligned"
        );
        assert!(
            descriptor.indirect_span() != 0,
            "GPU-indirect argument span must be non-zero"
        );
        assert_eq!(
            descriptor.indirect_span() % GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
            0,
            "GPU-indirect argument span must contain whole indexed indirect records"
        );
        let argument_end = descriptor
            .checked_indirect_window_end()
            .expect("GPU-indirect argument window overflowed");
        assert!(
            argument_end <= arguments.logical_size,
            "GPU-indirect argument buffer must hold the complete indexed indirect argument window"
        );
        assert!(
            descriptor.contains_indexed_argument(descriptor.indirect_offset()),
            "GPU-indirect first-active argument record must lie on the reserved window grid"
        );
        assert!(
            arguments.usage.contains(wgpu::BufferUsages::COPY_DST),
            "GPU-indirect argument buffer must include COPY_DST for deterministic pre-dispatch clearing"
        );
    }

    /// Production reservation for one backend-neutral multi-bin GPU Scene
    /// submission. `representative` is descriptor identity only; the complete
    /// retained candidate set remains borrowed from the immutable table-set
    /// plan by the coordinator/finalizer instead of being copied per view.
    pub(crate) fn reserve_gpu_scene_multi_bin_submission(
        &mut self,
        key: SceneSubmissionKey,
        representative: FrameSourceId,
        instance_table: BufferNodeId,
        candidate_instances: BufferNodeId,
        visible_instances: BufferNodeId,
        indirect_arguments: BufferNodeId,
        first_active_indirect_offset: u64,
        indirect_window_start: u64,
        indirect_span: u64,
    ) -> SceneSubmissionPlanId {
        let descriptor = GpuIndirectPlanDescriptor::new_multi_bin(
            key,
            representative,
            instance_table,
            candidate_instances,
            visible_instances,
            indirect_arguments,
            first_active_indirect_offset,
            indirect_window_start,
            indirect_span,
        );
        // Every GPU semantic pass inherits the canonical Opaque material
        // dependency union. This roots the complete texture set without
        // rebuilding per-view CPU draw queues or per-bin dependency metadata.
        self.reserve_gpu_indirect_scene_submission_with_dependencies(
            descriptor,
            DrawPlanKey::Opaque,
        )
    }

    /// Production reservation for one atomic CPU-direct + GPU-indirect
    /// multi-bin submission. The CPU and GPU cohorts share one semantic key,
    /// one DPE demand, and one execute-time finalization barrier.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reserve_hybrid_gpu_scene_multi_bin_submission(
        &mut self,
        key: SceneSubmissionKey,
        representative: FrameSourceId,
        instance_table: BufferNodeId,
        candidate_instances: BufferNodeId,
        visible_instances: BufferNodeId,
        indirect_arguments: BufferNodeId,
        first_active_indirect_offset: u64,
        indirect_window_start: u64,
        indirect_span: u64,
    ) -> SceneSubmissionPlanId {
        self.assert_topology_mutable();
        let descriptor = GpuIndirectPlanDescriptor::new_multi_bin(
            key,
            representative,
            instance_table,
            candidate_instances,
            visible_instances,
            indirect_arguments,
            first_active_indirect_offset,
            indirect_window_start,
            indirect_span,
        );
        self.validate_gpu_indirect_scene_submission_descriptor(descriptor);

        let draw_plans = &mut self.storage.draw_plans;
        let draw_plan = draw_plans.reserve_plan(key.cpu_direct_key());
        let dependency_key = draw_plans.mark_topology_demanded(draw_plan);
        let dependencies = draw_plans.texture_dependencies(dependency_key);
        self.storage.scene_submissions.reserve_hybrid_with_textures(
            draw_plans,
            draw_plan,
            descriptor,
            dependencies,
        )
    }

    /// Capture the sole logical Group 0 plan for this graph attempt.
    /// Repeating the identical capture is idempotent; a different plan is an
    /// invalid multi-domain graph construction.
    pub(crate) fn capture_global_state_plan(
        &mut self,
        key: GlobalStateKey,
        sources: GlobalStateSources<'_>,
    ) {
        self.assert_topology_mutable();
        self.storage
            .global_state_attempt
            .set_plan(GlobalStatePlan::capture(key, sources));
    }

    /// Bind exact logical Asset Texture aliases to a canonical scene recipe.
    /// Passes that later demand the submission inherit ordinary RDG reads.
    #[cfg(any(test, feature = "rdg_bench_support"))]
    pub(crate) fn set_scene_submission_texture_dependencies(
        &mut self,
        key: SceneSubmissionKey,
        dependencies: impl IntoIterator<Item = TextureNodeId>,
    ) {
        self.begin_scene_submission_texture_dependencies(key);
        let registration = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for dependency in dependencies {
                self.push_scene_submission_texture_dependency(dependency);
            }
        }));
        if let Err(payload) = registration {
            self.storage.draw_plans.abort_texture_dependencies();
            std::panic::resume_unwind(payload);
        }
        self.finish_scene_submission_texture_dependencies(key);
    }

    /// Begin one retained flat texture-dependency recipe.
    ///
    /// Composer uses this streaming form while it imports Material textures,
    /// avoiding an intermediate variable-length collection before the final
    /// DrawPlanStore arena.
    pub(crate) fn begin_scene_submission_texture_dependencies(&mut self, key: SceneSubmissionKey) {
        self.assert_topology_mutable();
        let direct_key = key.cpu_direct_key();
        self.storage
            .draw_plans
            .assert_texture_dependencies_registerable(direct_key);
        self.storage
            .draw_texture_dependency_scratch
            .begin(self.storage.resources.len());
        self.storage
            .draw_plans
            .begin_texture_dependencies(direct_key);
    }

    /// Append one first-occurrence dependency to the active flat recipe.
    pub(crate) fn push_scene_submission_texture_dependency(&mut self, dependency: TextureNodeId) {
        self.assert_topology_mutable();
        let resource_index = self
            .storage
            .validate_resource_node(dependency, "scene-submission texture dependency");
        // Importing this dependency may have appended a resource after the
        // recipe began. Keep the current generation and extend only its
        // addressable domain so earlier first-occurrence marks remain valid.
        self.storage
            .draw_texture_dependency_scratch
            .extend_domain(self.storage.resources.len());
        if self
            .storage
            .draw_texture_dependency_scratch
            .insert(resource_index)
        {
            self.storage.draw_plans.push_texture_dependency(dependency);
        }
    }

    /// Seal the active dependency range before any consumer reserves it.
    pub(crate) fn finish_scene_submission_texture_dependencies(&mut self, key: SceneSubmissionKey) {
        self.assert_topology_mutable();
        self.storage
            .draw_plans
            .finish_texture_dependencies(key.cpu_direct_key());
    }

    /// Moves Drop-bearing WGPU request owners into persistent GraphStorage and
    /// returns a Copy ID suitable for a no-drop pass node.
    pub(crate) fn stage_mipmap_requests(
        &mut self,
        requests: Vec<MipmapRequest>,
    ) -> Option<MipmapBatchId> {
        self.storage.stage_mipmap_requests(requests)
    }

    /// Publishes generation tokens only after the batch was encoded by a live
    /// node and the containing command buffer was submitted.
    fn commit_mipmap_batch_after_submit(
        &mut self,
        batch: MipmapBatchId,
    ) -> Result<(), MipmapPublicationFailure> {
        self.storage.commit_submitted_mipmap_batch(batch)
    }

    /// Moves exact-version Gaussian asset owners into destructible graph
    /// storage. Pass nodes retain only the returned Copy ID.
    #[cfg(feature = "3dgs")]
    pub(crate) fn stage_gaussian_frame_batch(
        &mut self,
        assets: Vec<GaussianFrameAsset>,
        residency: crate::graph::gaussian_render_domain::GaussianRenderAttemptView<
            crate::graph::gaussian_render_domain::GaussianGpuPage,
        >,
    ) -> Option<GaussianFrameBatchId> {
        self.storage.stage_gaussian_frame_batch(assets, residency)
    }

    /// Releases the CPU asset Arc owners as soon as all live preparations have
    /// consumed them; execute uses only prepared GPU resources and bind groups.
    #[cfg(feature = "3dgs")]
    pub(crate) fn release_gaussian_frame_batch(&mut self, batch: GaussianFrameBatchId) {
        self.storage.release_gaussian_frame_batch(batch);
    }

    // ─── Logical Grouping (Inspector) ────────────────────────────────

    #[cfg(feature = "rdg_inspector")]
    #[inline]
    pub(crate) fn push_group(&mut self, name: &'static str) {
        self.storage.current_group_stack.push(name);
    }

    #[cfg(feature = "rdg_inspector")]
    #[inline]
    pub(crate) fn pop_group(&mut self) {
        self.storage.current_group_stack.pop();
    }

    fn register_resource(
        &mut self,
        name: &'static str,
        kind: ResourceKind,
        is_external: bool,
        version: u32,
    ) -> ErasedResourceNodeId {
        self.register_resource_with_root(name, kind, is_external, is_external, version)
    }

    fn register_resource_with_root(
        &mut self,
        name: &'static str,
        kind: ResourceKind,
        is_external: bool,
        is_output_root: bool,
        version: u32,
    ) -> ErasedResourceNodeId {
        self.assert_topology_mutable();
        let index = u32::try_from(self.storage.resources.len())
            .expect("RDG resource-node index does not fit in u32");
        let id = ErasedResourceNodeId::from_parts(self.storage.resource_attempt(), index);
        self.storage.resources.push(ResourceRecord {
            name,
            is_external,
            is_output_root,
            preserves_predecessor_contents: false,
            producer: None,
            consumer_edge_count: 0,
            first_use: usize::MAX,
            last_use: 0,
            physical_index: None,
            ssa_version: version,
            kind,
            alias_of: None,
        });
        self.storage.version_successors.push(0);
        debug_assert_eq!(
            self.storage.resources.len(),
            self.storage.version_successors.len()
        );
        id
    }

    /// Registers a named logical texture without attaching external backing.
    ///
    /// Pass `false` for a normal transient texture. `is_external = true` is a
    /// low-level topology-only marker: it makes this node a terminal DPE root
    /// and suppresses transient allocation, but does **not** provide a physical
    /// view. Use [`Self::import_external_texture`] for a caller-owned view;
    /// renderer output placeholders use a crate-private late-binding path.
    pub fn register_texture(
        &mut self,
        name: &'static str,
        desc: TextureDesc,
        is_external: bool,
    ) -> TextureNodeId {
        ResourceNodeId::from_erased(self.register_resource(
            name,
            ResourceKind::texture(desc),
            is_external,
            0,
        ))
    }

    /// Registers a named logical buffer without attaching external backing.
    ///
    /// Pass `false` for a normal transient buffer. `is_external = true` only
    /// marks a terminal DPE root and suppresses transient allocation; it does
    /// **not** provide a physical buffer. Use [`Self::import_external_buffer`]
    /// for a caller-owned buffer.
    pub fn register_buffer(
        &mut self,
        name: &'static str,
        desc: BufferDesc,
        is_external: bool,
    ) -> BufferNodeId {
        ResourceNodeId::from_erased(self.register_resource(
            name,
            ResourceKind::buffer(desc),
            is_external,
            0,
        ))
    }

    /// Return the logical texture descriptor after validating that the ID was
    /// created by this exact graph attempt.
    #[inline]
    #[must_use]
    pub fn texture_desc(&self, id: TextureNodeId) -> TextureDesc {
        let index = self
            .storage
            .validate_resource_node(id, "texture descriptor lookup");
        self.storage.resources[index].texture_desc()
    }

    /// Return the logical buffer descriptor after validating attempt, bounds,
    /// and resource class before indexing retained storage.
    #[inline]
    #[must_use]
    pub fn buffer_desc(&self, id: BufferNodeId) -> BufferDesc {
        let index = self
            .storage
            .validate_resource_node(id, "buffer descriptor lookup");
        self.storage.resources[index].buffer_desc()
    }

    /// Imports a texture view that remains alive for the complete graph attempt.
    ///
    /// The graph stores a non-owning pointer so the reference is deliberately
    /// tied to the frame lifetime. A temporary view cannot be imported and
    /// dropped before prepare or execute resolves the resource.
    ///
    /// `desc` is the caller's declaration of the physical view and must match
    /// its actual dimension, extent, format, mip/sample shape, and permitted
    /// usages. Thread the returned SSA handle through every access to that
    /// backing. Importing the same or overlapping physical backing as unrelated
    /// roots hides its hazards from the compiler and is valid only when the
    /// caller can prove those accesses cannot conflict.
    ///
    /// ```compile_fail
    /// use myth_render::core::gpu::Tracked;
    /// use myth_render::graph::core::{RenderGraph, TextureDesc};
    ///
    /// fn import_short_lived<'frame>(
    ///     graph: &mut RenderGraph<'frame>,
    ///     desc: TextureDesc,
    ///     view: Tracked<wgpu::TextureView>,
    /// ) {
    ///     graph.import_external_texture("Temporary", desc, &view);
    /// }
    /// ```
    pub fn import_external_texture(
        &mut self,
        name: &'static str,
        desc: TextureDesc,
        view: &'a Tracked<wgpu::TextureView>,
    ) -> TextureNodeId {
        ResourceNodeId::from_erased(self.register_resource(
            name,
            ResourceKind::external_texture(desc, std::ptr::from_ref(view)),
            true,
            0,
        ))
    }

    /// Backward-compatible texture-only alias for
    /// [`Self::import_external_texture`].
    ///
    /// It has the same descriptor, non-owning lifetime, and canonical-root
    /// hazard contract. Prefer the explicitly named method in new code.
    pub fn import_external_resource(
        &mut self,
        name: &'static str,
        desc: TextureDesc,
        view: &'a Tracked<wgpu::TextureView>,
    ) -> TextureNodeId {
        self.import_external_texture(name, desc, view)
    }

    /// Imports a buffer that remains alive for the complete graph attempt.
    ///
    /// `desc` must describe a range and usage supported by the physical buffer.
    /// Thread the returned SSA handle through every graph access. Importing the
    /// same or overlapping backing as unrelated roots hides its hazards from
    /// the compiler and is valid only when the caller can prove those accesses
    /// cannot conflict.
    ///
    /// ```compile_fail
    /// use myth_render::core::gpu::Tracked;
    /// use myth_render::graph::core::{BufferDesc, RenderGraph};
    ///
    /// fn import_short_lived<'frame>(
    ///     graph: &mut RenderGraph<'frame>,
    ///     desc: BufferDesc,
    ///     buffer: Tracked<wgpu::Buffer>,
    /// ) {
    ///     graph.import_external_buffer("Temporary", desc, &buffer);
    /// }
    /// ```
    pub fn import_external_buffer(
        &mut self,
        name: &'static str,
        desc: BufferDesc,
        buffer: &'a Tracked<wgpu::Buffer>,
    ) -> BufferNodeId {
        ResourceNodeId::from_erased(self.register_resource(
            name,
            ResourceKind::external_buffer(desc, std::ptr::from_ref(buffer)),
            true,
            0,
        ))
    }

    fn import_scene_buffer(
        &mut self,
        name: &'static str,
        recipe: SceneBufferRecipe,
        stamp: myth_resources::buffer::CpuBufferStamp,
    ) -> BufferNodeId {
        self.assert_topology_mutable();
        let snapshot = recipe.snapshot(stamp);
        let desc = snapshot.desc();
        if let Some(id) = self.storage.scene_buffer_imports.find(snapshot) {
            assert_eq!(
                self.storage.scene_buffer_imports.snapshot(id),
                Some(snapshot),
                "scene buffer import key collided with a different snapshot"
            );
            let node = self
                .storage
                .scene_buffer_imports
                .node(id)
                .expect("current scene buffer import lost its node");
            assert_eq!(
                self.storage.resources[node.index() as usize].buffer_desc(),
                desc,
                "scene buffer imported with conflicting graph descriptors"
            );
            return node;
        }

        let import_id = self.storage.scene_buffer_imports.next_id();
        let node = ResourceNodeId::from_erased(self.register_resource_with_root(
            name,
            ResourceKind::scene_buffer(desc, import_id),
            true,
            false,
            0,
        ));
        self.storage
            .scene_buffer_imports
            .insert(import_id, node, snapshot, recipe);
        node
    }

    /// Capture a CPU-only logical import of the local-light metadata buffer.
    /// No upload or physical lookup occurs until the post-DPE barrier.
    pub(crate) fn import_scene_light_metadata_buffer(
        &mut self,
        name: &'static str,
        buffer: &myth_resources::buffer::CpuBuffer<myth_resources::uniforms::LightBufferMetadata>,
    ) -> BufferNodeId {
        self.import_scene_buffer(name, SceneBufferRecipe::LightMetadata, buffer.stamp())
    }

    /// Capture a CPU-only logical import of the local-light storage buffer.
    /// No payload clone, upload, or physical lookup occurs here.
    pub(crate) fn import_scene_light_storage_buffer(
        &mut self,
        name: &'static str,
        buffer: &myth_resources::buffer::CpuBuffer<Vec<myth_resources::uniforms::GpuLightStorage>>,
    ) -> BufferNodeId {
        self.import_scene_buffer(name, SceneBufferRecipe::LightStorage, buffer.stamp())
    }

    /// Capture and import an exact AssetServer texture for a custom pass.
    ///
    /// This performs CPU-only source reads. Materialization revalidates both
    /// storage epochs after dead-pass elimination and reuses the canonical GPU
    /// image; callers must use `try_get_tracked_texture_view` in prepare when
    /// ordinary drawing is their fallback. Generated mips are an explicit
    /// dependency of the returned node. `desc().format` is the actual sampled
    /// color-space format, not an unqualified underlying storage format.
    /// If this import conflicts with a texture or image generation already
    /// selected by the view, prepare observes an unavailable external input.
    pub fn import_texture_asset(
        &mut self,
        name: &'static str,
        assets: &myth_assets::AssetServer,
        handle: myth_assets::TextureHandle,
    ) -> Option<super::AssetTextureRead> {
        let snapshot = crate::core::gpu::snapshot_asset_texture(assets, handle)?;
        let imported = self.import_asset_texture_with_owner(name, snapshot, None, Some(assets));
        if let Some(plan) = self.storage.asset_texture_plans.id(handle)
            && self
                .storage
                .asset_texture_plans
                .state(plan)
                .is_some_and(|state| state.ready == Some(snapshot))
        {
            let import = self.storage.resources[imported.index() as usize]
                .asset_texture_import_id()
                .expect("live texture import must retain its logical backing");
            let node =
                if let Some(checked) = self.storage.asset_texture_imports.checked_read(import) {
                    checked
                } else {
                    let (selected, _) = self.import_selected_texture_asset(name, handle)?;
                    let checked = self.add_pass("Asset_Texture_Live_Read", |builder| {
                        builder.read_texture(selected.node());
                        let checked = builder.mutate_texture(imported, "Checked_Asset_Texture");
                        (super::asset_texture::LiveTextureRead, checked)
                    });
                    self.storage
                        .asset_texture_imports
                        .use_selected_texture(import, plan, checked);
                    checked
                };
            return Some(super::AssetTextureRead { node, snapshot });
        }
        let node = crate::graph::passes::mipmap::MipmapFeature::add_asset_texture_to_graph_raw(
            self,
            imported,
            snapshot.generate_mipmaps && snapshot.mip_count > 1,
        );
        Some(super::AssetTextureRead { node, snapshot })
    }

    /// Imports a texture already selected by this attempt's canonical asset
    /// batch. The sampler comes from the same retained texture generation.
    ///
    /// This is usable by custom hooks on extracted views without reopening the
    /// AssetServer. Unselected or unavailable textures return `None`. A
    /// consumer must declare a read and check the physical view in prepare.
    pub fn import_selected_texture_asset(
        &mut self,
        name: &'static str,
        handle: myth_assets::TextureHandle,
    ) -> Option<(
        super::AssetTextureRead,
        myth_resources::texture::TextureSampler,
    )> {
        let plans = &self.storage.asset_texture_plans;
        let owner_plan = plans.id(handle)?;
        let snapshot = plans.state(owner_plan)?.ready?;
        let sampler = plans.ready_owners(owner_plan, snapshot)?.0.sampler;
        let node = if let Some(ready) = self.planned_asset_texture_ready(owner_plan) {
            ready
        } else {
            let imported = self.import_planned_asset_texture(name, owner_plan, snapshot);
            let ready = crate::graph::passes::mipmap::MipmapFeature::add_asset_texture_to_graph_raw(
                self,
                imported,
                snapshot.generate_mipmaps && snapshot.mip_count > 1,
            );
            self.set_planned_asset_texture_ready(owner_plan, ready);
            ready
        };
        Some((super::AssetTextureRead { node, snapshot }, sampler))
    }

    /// Import one exact CPU-only asset snapshot as a lazy external, non-root
    /// texture. A live read of this root is the materialization demand; the
    /// post-DPE graph batch fills its frame slot before any PassNode prepare
    /// step. Only derived SSA versions, such as `MipReady`, require a producer.
    ///
    /// Repeated imports of the same logical snapshot return the same graph
    /// root. No asset lookup, upload, or WGPU allocation happens here.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn import_asset_texture(
        &mut self,
        name: &'static str,
        snapshot: AssetTextureSnapshot,
    ) -> TextureNodeId {
        self.import_asset_texture_with_owner(name, snapshot, None, None)
    }

    /// Import an exact Asset Texture through the canonical retained-owner
    /// batch captured by Composer. The plan ID is carried to the post-DPE
    /// materialization barrier; no AssetStorage lookup is needed there.
    pub(crate) fn import_planned_asset_texture(
        &mut self,
        name: &'static str,
        owner_plan: AssetTextureBatchId,
        snapshot: AssetTextureSnapshot,
    ) -> TextureNodeId {
        assert_eq!(
            self.storage
                .asset_texture_plans
                .state(owner_plan)
                .and_then(|state| state.ready),
            Some(snapshot),
            "planned Asset Texture import disagrees with its retained owner"
        );
        self.import_asset_texture_with_owner(name, snapshot, Some(owner_plan), None)
    }

    fn import_asset_texture_with_owner(
        &mut self,
        name: &'static str,
        snapshot: AssetTextureSnapshot,
        owner_plan: Option<AssetTextureBatchId>,
        live_source: Option<&myth_assets::AssetServer>,
    ) -> TextureNodeId {
        self.assert_topology_mutable();
        let desc = snapshot_texture_desc(snapshot);
        let existing = owner_plan
            .and_then(|owner_plan| self.storage.asset_texture_imports.find_planned(owner_plan))
            .or_else(|| {
                self.storage
                    .asset_texture_imports
                    .find(snapshot, live_source.is_some())
            });
        if let Some(id) = existing {
            let entry = self.storage.asset_texture_imports.entry(id);
            assert_eq!(
                entry.snapshot, snapshot,
                "asset texture import key collided with a different snapshot"
            );
            assert_eq!(
                self.storage.resources[entry.node.index() as usize].texture_desc(),
                desc,
                "asset texture imported with conflicting graph descriptors"
            );
            let node = entry.node;
            if let Some(owner_plan) = owner_plan {
                self.storage
                    .asset_texture_imports
                    .bind_owner_plan(id, owner_plan);
            }
            return node;
        }

        let import_id = self.storage.asset_texture_imports.next_id();
        let node = ResourceNodeId::from_erased(self.register_resource_with_root(
            name,
            ResourceKind::asset_texture(desc, import_id),
            true,
            false,
            0,
        ));
        self.storage.asset_texture_imports.insert(
            import_id,
            node,
            snapshot,
            owner_plan,
            live_source,
        );
        node
    }

    #[inline]
    #[must_use]
    pub(crate) fn planned_asset_texture_ready(
        &self,
        owner_plan: AssetTextureBatchId,
    ) -> Option<TextureNodeId> {
        self.storage.asset_texture_imports.planned_ready(owner_plan)
    }

    #[inline]
    pub(crate) fn set_planned_asset_texture_ready(
        &mut self,
        owner_plan: AssetTextureBatchId,
        ready: TextureNodeId,
    ) {
        self.storage
            .validate_resource_node(ready, "planned Asset Texture publication");
        self.storage
            .asset_texture_imports
            .set_planned_ready(owner_plan, ready);
    }

    /// Publish exact mip generations encoded by live logical asset producers.
    /// Call only after submitting the containing command buffer.
    fn commit_asset_texture_mipmaps_after_submit(&mut self) -> usize {
        self.storage
            .asset_texture_imports
            .commit_submitted_mipmaps()
    }

    /// Import a logical persistent texture without requiring a physical view.
    ///
    /// Repeated imports of the same ID in one frame return the same graph root.
    /// Persistent writes are not DPE roots by default; they become live only
    /// through normal downstream demand or an explicit side effect.
    pub fn import_persistent_texture<T>(&mut self, name: &'static str, texture: T) -> TextureNodeId
    where
        T: Into<PersistentTextureRef>,
    {
        self.assert_topology_mutable();
        let texture = texture.into();
        if let Some(&existing) = self.storage.persistent_texture_lookup.get(&texture.id) {
            assert_eq!(
                existing.spec, texture.spec,
                "persistent texture {:?} imported with conflicting specifications",
                texture.id
            );
            return existing.node;
        }

        let id = ResourceNodeId::from_erased(self.register_resource_with_root(
            name,
            ResourceKind::persistent_texture(texture.spec.desc, texture.id),
            true,
            false,
            0,
        ));
        self.storage.persistent_texture_lookup.insert(
            texture.id,
            PersistentTextureImport {
                node: id,
                spec: texture.spec,
                in_place_history: None,
            },
        );
        id
    }

    /// Import a sequential history set with permission for exactly one full
    /// replacement of each root. General persistent imports still forbid
    /// aliases; even this opt-in rejects load-preserving or late mutations.
    pub(crate) fn import_in_place_history_set<const N: usize>(
        &mut self,
        names: [&'static str; N],
        plan: super::persistent::HistoryPlan<N>,
    ) -> [TextureNodeId; N] {
        assert!(
            plan.in_place,
            "in-place import requires an in-place history plan"
        );
        std::array::from_fn(|index| {
            debug_assert_eq!(plan.previous[index], plan.next[index]);
            let texture = plan.previous[index];
            let node = self.import_persistent_texture(names[index], texture);
            let import = self
                .storage
                .persistent_texture_lookup
                .get_mut(&texture.id)
                .expect("newly imported history lost its record");
            assert!(
                import
                    .in_place_history
                    .is_none_or(|token| token == plan.commit),
                "in-place history imported with conflicting commit tokens"
            );
            import.in_place_history = Some(plan.commit);
            node
        })
    }

    /// Import one exact persistent-buffer plan as a lazy external, non-root
    /// graph resource. No physical allocation or upload occurs during graph
    /// construction; a live producer/consumer triggers the post-DPE barrier.
    ///
    /// Repeated imports in one graph must carry the complete same attempt,
    /// generation, revision, specification, and validity state. Keeping that
    /// identity in this side table prevents ResourceRecord from growing.
    pub(crate) fn import_persistent_buffer(
        &mut self,
        name: &'static str,
        plan: PersistentBufferPlan,
    ) -> BufferNodeId {
        self.assert_topology_mutable();
        let buffer = plan.buffer;
        if let Some(&existing) = self.storage.persistent_buffer_lookup.get(&buffer.id) {
            assert_eq!(
                existing.buffer, buffer,
                "persistent Buffer {:?} imported with a stale or conflicting plan",
                buffer.id
            );
            assert_eq!(
                existing.valid, plan.valid,
                "persistent Buffer {:?} imported with conflicting publication state",
                buffer.id
            );
            return existing.node;
        }

        let node = ResourceNodeId::from_erased(self.register_resource_with_root(
            name,
            ResourceKind::persistent_buffer(buffer.spec.desc, buffer.id),
            true,
            false,
            0,
        ));
        self.storage.persistent_buffer_lookup.insert(
            buffer.id,
            PersistentBufferImport {
                node,
                buffer,
                valid: plan.valid,
                commit_group: None,
            },
        );
        node
    }

    /// Register one atomic persistent-buffer publication group.
    ///
    /// Registration adds no graph edge and never seeds DPE liveness. If any
    /// writer in a group survives, every writer must survive; the exact
    /// physical generations are acknowledged only after queue submission.
    pub(crate) fn register_persistent_buffer_commit_group(
        &mut self,
        members: &[(PersistentBufferCommitToken, BufferNodeId)],
    ) -> PersistentBufferCommitGroupId {
        self.assert_topology_mutable();
        assert!(
            !members.is_empty(),
            "persistent Buffer commit group requires writers"
        );

        for (index, &(token, node)) in members.iter().enumerate() {
            assert!(
                members[..index].iter().all(|(previous, previous_node)| {
                    previous.buffer_id != token.buffer_id && previous_node != &node
                }),
                "persistent Buffer commit group contains duplicate members"
            );
            let resource_index = self
                .storage
                .validate_resource_node(node, "persistent Buffer commit registration");
            let resource = &self.storage.resources[resource_index];
            assert_eq!(
                resource.persistent_buffer_id(),
                Some(token.buffer_id),
                "persistent Buffer commit output does not match its token"
            );
            let import = self
                .storage
                .persistent_buffer_lookup
                .get(&token.buffer_id)
                .expect("persistent Buffer commit output was not imported by this graph");
            assert_eq!(
                import.node, node,
                "persistent Buffer token targets an alias"
            );
            assert!(
                !import.valid,
                "a published persistent Buffer plan is read-only"
            );
            assert!(
                token.buffer_id == import.buffer.id
                    && token.epoch == import.buffer.epoch
                    && token.plan_generation == import.buffer.plan_generation
                    && token.revision == import.buffer.revision
                    && token.attempt_serial == import.buffer.attempt_serial,
                "persistent Buffer commit token does not match its imported plan"
            );
            assert!(
                import.commit_group.is_none(),
                "persistent Buffer registered in multiple commit groups"
            );
        }

        let attempt = self
            .storage
            .persistent_buffer_attempt_identity()
            .unwrap_or_else(allocate_persistent_buffer_attempt_identity);
        let group_index = u32::try_from(self.storage.persistent_buffer_commit_groups.len())
            .expect("persistent Buffer commit-group index overflowed");
        self.storage
            .persistent_buffer_commit_groups
            .push(PersistentBufferCommitGroup {
                members: members
                    .iter()
                    .map(|&(token, node)| (token, node.erase()))
                    .collect(),
                attempt,
                prepared_upload: None,
                encoded_coverage: AtomicU8::new(0),
                submission_issued: AtomicBool::new(false),
            });
        for &(token, _) in members {
            self.storage
                .persistent_buffer_lookup
                .get_mut(&token.buffer_id)
                .expect("persistent Buffer commit-group preflight lost its import")
                .commit_group = Some(group_index);
        }
        PersistentBufferCommitGroupId {
            attempt,
            index: group_index,
        }
    }

    #[inline]
    fn persistent_buffer_live_writer_count(&self, group: &PersistentBufferCommitGroup) -> usize {
        group
            .members
            .iter()
            .filter(|(_, node)| {
                self.storage.resources[node.index() as usize]
                    .producer
                    .is_some_and(|producer| self.storage.passes[producer].reference_count > 0)
            })
            .count()
    }

    fn preflight_persistent_buffer_encoding(&self) -> Result<(), PersistentBufferCommitFailure> {
        if self.storage.persistent_buffer_commit_groups.is_empty() {
            return Ok(());
        }
        for group in &self.storage.persistent_buffer_commit_groups {
            let live_writers = self.persistent_buffer_live_writer_count(group);
            if live_writers == 0 {
                continue;
            }
            if live_writers != group.members.len() {
                return Err(PersistentBufferCommitFailure::PartialLiveGroup);
            }
            let encoded_coverage = group.encoded_coverage.load(AtomicOrdering::Acquire);
            if encoded_coverage == 0 {
                return Err(PersistentBufferCommitFailure::LiveGroupNotEncoded);
            }
            let mut requires_full_initialization = false;
            for (commit, _) in &group.members {
                let materialization = self
                    .storage
                    .persistent_buffer_materializations
                    .get(&commit.buffer_id)
                    .ok_or(PersistentBufferCommitFailure::MissingGraphMaterialization)?;
                requires_full_initialization |= materialization.requires_full_initialization;
            }
            PersistentBufferCommitGroup::preflight_write_coverage(
                encoded_coverage,
                requires_full_initialization,
            )?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn has_persistent_buffer_imports(&self) -> bool {
        !self.storage.persistent_buffer_lookup.is_empty()
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn has_persistent_buffer_commit_groups(&self) -> bool {
        !self.storage.persistent_buffer_commit_groups.is_empty()
    }

    /// Narrow execute-phase facade for acknowledging exact persistent-Buffer
    /// commit groups without exposing graph-owned transaction storage.
    #[inline]
    pub(crate) fn persistent_buffer_commit_tracker(&self) -> PersistentBufferCommitTracker<'_> {
        PersistentBufferCommitTracker::new(
            self.storage.persistent_buffer_attempt_identity(),
            &self.storage.persistent_buffer_commit_groups,
        )
    }

    /// Submit this graph's command buffer after proving that every DPE-live
    /// persistent-Buffer writer group explicitly acknowledged complete
    /// encoding. The returned receipt is one-shot and graph-attempt-bound.
    /// Consumes this graph's sole command-buffer submission attempt. An error
    /// is terminal as well: the owned command buffer and any transactional
    /// upload commands it contained cannot be reconstructed for a retry.
    #[inline]
    pub(crate) fn submit_command_buffer(
        &mut self,
        queue: &wgpu::Queue,
        command_buffer: wgpu::CommandBuffer,
    ) -> Result<SubmittedGraphReceipt, PersistentBufferCommitFailure> {
        if self.storage.submission_phase != GraphSubmissionPhase::Ready {
            return Err(PersistentBufferCommitFailure::InvalidSubmissionReceipt);
        }
        // The command buffer is owned by this call and will be dropped on any
        // rejection or unwind. Mark the graph terminal before every fallible
        // check so a retry cannot silently omit commands from that buffer.
        self.storage.submission_phase = GraphSubmissionPhase::Attempted;
        assert!(
            self.storage.compile_phase.topology_compiled(),
            "a RenderGraph cannot submit before topology compilation"
        );
        if let Some(first_group) = self.storage.persistent_buffer_commit_groups.first() {
            self.preflight_persistent_buffer_encoding()?;
            if first_group
                .submission_issued
                .compare_exchange(
                    false,
                    true,
                    AtomicOrdering::Release,
                    AtomicOrdering::Relaxed,
                )
                .is_err()
            {
                return Err(PersistentBufferCommitFailure::InvalidSubmissionReceipt);
            }
        }
        self.storage.queue_write_batch.prepare_submission();
        // Build the one-shot authority only after every pre-submit check has
        // succeeded. It remains local until Queue acceptance and therefore
        // cannot authorize publication if `submit` unwinds.
        let receipt = SubmittedGraphReceipt {
            graph_attempt: self.storage.resource_attempt(),
            persistent_buffer_attempt: self.storage.persistent_buffer_attempt_identity(),
        };
        // WebKit's temporary compatibility backend crosses its Queue-write
        // boundary here, after every preflight and immediately before submit.
        self.storage
            .queue_write_batch
            .flush_pending_queue_writes(queue);
        {
            #[cfg(feature = "rdg_bench_support")]
            let _timing = self
                .renderer_diagnostics
                .map(|diagnostics| diagnostics.detail_timer(RdgDetailPhase::QueueSubmit));
            queue.submit(std::iter::once(command_buffer));
        }
        self.storage.submission_phase = GraphSubmissionPhase::Submitted;
        // Queue acceptance transfers staging ownership to wgpu. Release our
        // attempt-local handles before returning publication authority.
        self.storage.queue_write_batch.mark_submitted();
        Ok(receipt)
    }

    /// Finalize ordinary-cache rollback eligibility after DPE and before any
    /// persistent texture can be materialized for this attempt.
    ///
    /// An entirely untouched replacement is the only case where the previous
    /// submitted publication is still known to match the physical backing. As
    /// soon as any member is touched by a live reader or writer, prepare may
    /// recreate or overwrite that backing. Rollback is therefore forfeited
    /// before entering prepare, even if the attempt later aborts before queue
    /// submission.
    pub(crate) fn finalize_persistent_cache_attempts_after_dpe(
        &mut self,
        registry: &mut HistoryRegistry,
    ) -> bool {
        self.finalize_cache_attempts(registry, true)
    }

    /// Acquiring the frame target failed before graph resources were materialized.
    /// Even passes that survived DPE leave their previous cache textures intact.
    pub(crate) fn abandon_unmaterialized_cache_attempts(&mut self, registry: &mut HistoryRegistry) {
        debug_assert!(self.storage.persistent_cache_finalization.is_none());
        self.finalize_cache_attempts(registry, false);
    }

    fn finalize_cache_attempts(
        &mut self,
        registry: &mut HistoryRegistry,
        will_execute: bool,
    ) -> bool {
        assert!(
            self.storage.compile_phase.topology_compiled(),
            "persistent Texture materialization requires a compiled graph"
        );
        if let Some(any_cache_member_touched) = self.storage.persistent_cache_finalization {
            return any_cache_member_touched;
        }

        let imported_touches: SmallVec<[(PersistentTextureId, bool); 8]> = self
            .storage
            .persistent_texture_lookup
            .iter()
            .map(|(&id, import)| {
                (
                    id,
                    will_execute
                        && self.storage.resources[import.node.index() as usize].first_use
                            != usize::MAX,
                )
            })
            .collect();

        let registered_requests: SmallVec<
            [(CacheCommitToken, SmallVec<[PersistentTextureId; 4]>); 4],
        > = self
            .storage
            .cache_commit_requests
            .iter()
            .map(|request| {
                let required_writes = request
                    .required_writes
                    .iter()
                    .map(|id| {
                        self.storage.resources[id.index() as usize]
                            .persistent_texture_id()
                            .expect("validated cache writer lost persistent backing")
                    })
                    .collect();
                (request.token, required_writes)
            })
            .collect();
        let any_cache_member_touched = registry.finalize_cache_attempts_after_dpe(
            &imported_touches,
            registered_requests
                .iter()
                .map(|(token, writes)| (*token, writes.as_slice())),
        );
        self.storage.persistent_cache_finalization = Some(any_cache_member_touched);
        any_cache_member_touched
    }

    /// Materialize only logical persistent imports touched by live passes.
    ///
    /// The per-frame import side table retains the complete requested view
    /// specification without inflating every [`ResourceRecord`]. Both the graph
    /// descriptor and registry's current logical specification are validated
    /// before physical creation. Ordinary-cache rollback is finalized first so
    /// an abort after any allocation can never revive stale metadata around a
    /// replacement physical texture.
    ///
    /// Call this after [`Self::compile`] (or [`Self::compile_topology`]) and
    /// before prepare/execute/submission. Compilation has already frozen graph
    /// topology; repeated materialization calls in the same attempt are
    /// idempotent.
    /// Renderer-managed custom hooks do not own this barrier; `FrameComposer`
    /// invokes it after completing the full topology and acquiring the target.
    ///
    /// # Panics
    ///
    /// Panics before modifying graph or registry state when topology has not
    /// been compiled.
    pub fn materialize_live_persistent_textures(
        &mut self,
        registry: &mut HistoryRegistry,
        device: &Device,
    ) {
        self.finalize_persistent_cache_attempts_after_dpe(registry);

        for (&id, import) in &self.storage.persistent_texture_lookup {
            let resource = &self.storage.resources[import.node.index() as usize];
            if resource.first_use == usize::MAX {
                continue;
            }
            assert_eq!(
                resource.texture_desc(),
                import.spec.desc,
                "persistent texture {id:?} graph descriptor disagrees with its import spec"
            );
            registry.materialize_texture(device, resource.name, id, import.spec);
        }
    }

    /// Materialize the exact physical generations required by DPE-live
    /// persistent-buffer imports.
    ///
    /// Invalid contents are legal only behind a complete live commit group;
    /// published contents are read-only. This validation happens before the
    /// first buffer is materialized, so a partially culled multi-buffer patch
    /// cannot enter Pass prepare or command recording.
    pub(crate) fn materialize_live_persistent_buffers(
        &mut self,
        registry: &mut PersistentBufferRegistry,
        device: &Device,
    ) -> Result<(), PersistentBufferGraphMaterializationFailure> {
        assert!(
            self.storage.compile_phase.topology_compiled(),
            "persistent Buffer materialization requires a compiled graph"
        );
        if self.storage.persistent_buffer_lookup.is_empty() {
            debug_assert!(self.storage.persistent_buffer_commit_groups.is_empty());
            debug_assert!(self.storage.persistent_buffer_materializations.is_empty());
            return Ok(());
        }

        for group in &self.storage.persistent_buffer_commit_groups {
            let live_writers = group
                .members
                .iter()
                .filter(|(_, node)| {
                    self.storage.resources[node.index() as usize]
                        .producer
                        .is_some_and(|producer| self.storage.passes[producer].reference_count > 0)
                })
                .count();
            if live_writers != 0 && live_writers != group.members.len() {
                return Err(PersistentBufferGraphMaterializationFailure::PartialCommitGroup);
            }
        }

        let max_buffer_size = device.limits().max_buffer_size;
        let mut preflights: SmallVec<
            [(PersistentBufferId, PersistentBufferMaterializationPreflight); 4],
        > = SmallVec::new();
        for (&id, import) in &self.storage.persistent_buffer_lookup {
            let resource = &self.storage.resources[import.node.index() as usize];
            if resource.first_use == usize::MAX {
                continue;
            }
            assert_eq!(
                resource.buffer_desc(),
                import.buffer.spec.desc,
                "persistent Buffer {id:?} graph descriptor disagrees with its import spec"
            );
            let writer_is_live = resource
                .producer
                .is_some_and(|producer| self.storage.passes[producer].reference_count > 0);
            if import.valid {
                if writer_is_live {
                    return Err(
                        PersistentBufferGraphMaterializationFailure::PublishedBufferHasLiveWriter,
                    );
                }
            } else if !writer_is_live || import.commit_group.is_none() {
                return Err(
                    PersistentBufferGraphMaterializationFailure::InvalidLiveBufferHasNoCommit,
                );
            }
            preflights.push((
                id,
                registry.preflight_materialization(import.buffer, max_buffer_size)?,
            ));
        }

        for (id, preflight) in preflights {
            let import = self
                .storage
                .persistent_buffer_lookup
                .get(&id)
                .expect("persistent Buffer preflight lost its import");
            let resource = &self.storage.resources[import.node.index() as usize];
            let materialized =
                registry.materialize_prevalidated(device, preflight, Some(resource.name))?;
            if let Some(previous) = self.storage.persistent_buffer_materializations.get_mut(&id) {
                assert_eq!(
                    previous.token, materialized.token,
                    "persistent Buffer materialized twice with conflicting physical identity"
                );
                assert_eq!(
                    previous.allocation_size, materialized.allocation_size,
                    "persistent Buffer materialized twice with conflicting retained capacity"
                );
                // Preserve the first call's create-and-swap fact across an
                // idempotent repeated graph barrier. A later probe observes a
                // reusable allocation but must not erase the patch node's
                // requirement to rebuild all records this attempt.
                previous.recreated |= materialized.recreated;
            } else {
                self.storage
                    .persistent_buffer_materializations
                    .insert(id, materialized);
            }
        }
        Ok(())
    }

    /// Materialize only logical Asset Texture imports touched by the compiled
    /// execution queue, then publish their exact sampler/view bindings before
    /// central material preparation.
    ///
    /// The attempt-owned import slot records unavailable outcomes too, making
    /// repeated calls idempotent. Physical base-level uploads may safely warm
    /// the persistent cache on an aborted frame; mip completion remains owned
    /// by the graph and is published only after submission.
    pub(crate) fn materialize_live_asset_textures<'src>(
        &mut self,
        assets: impl Into<crate::graph::asset_frame::RenderAssetSource<'src>>,
        resource_manager: &mut ResourceManager,
    ) {
        let assets = assets.into();
        assert!(
            self.storage.compile_phase.topology_compiled(),
            "Asset Texture materialization requires a compiled graph"
        );
        let storage = &mut *self.storage;
        storage.asset_texture_imports.materialize_live(
            &storage.resources,
            &mut storage.asset_texture_plans,
            assets,
            resource_manager,
        );
    }

    /// Materialize only logical scene buffers touched by DPE-live passes.
    ///
    /// The explicit typed sources are borrowed only for this barrier; neither
    /// GraphStorage nor PassNodes retain them. A typed failure requires the
    /// caller to terminate the attempt before PassNode prepare begins.
    pub(crate) fn materialize_live_scene_buffers(
        &mut self,
        sources: SceneBufferSources<'_>,
        uploads: &mut BufferUploadContext<'_>,
    ) -> Result<(), SceneBufferMaterializationFailure> {
        assert!(
            self.storage.compile_phase.topology_compiled(),
            "Scene Buffer materialization requires a compiled graph"
        );
        self.storage.scene_buffer_imports.materialize_live(
            &self.storage.resources,
            sources,
            uploads,
        )
    }

    /// Materialize the fixed Group 0 buffer batch only when a DPE-live pass
    /// declared the captured plan. Final bind-group creation is deliberately a
    /// separate ResourceManager step performed by the Composer.
    pub(crate) fn materialize_live_global_state(
        &mut self,
        sources: GlobalStateSources<'_>,
        uploads: &mut BufferUploadContext<'_>,
        #[cfg(feature = "rdg_bench_support")] diagnostics: Option<&RdgDiagnosticsRecorder>,
    ) -> Result<(), GlobalStateMaterializationFailure> {
        assert!(
            self.storage.compile_phase.topology_compiled(),
            "Global State materialization requires a compiled graph"
        );
        self.storage.global_state_attempt.materialize_live(
            sources,
            uploads,
            #[cfg(feature = "rdg_bench_support")]
            diagnostics,
        )
    }

    /// Key authorized for ResourceManager Group 0 finalization after exact
    /// DPE-live buffer materialization.
    #[inline]
    #[must_use]
    pub(crate) fn global_state_allowed_key(&self) -> Option<GlobalStateKey> {
        self.storage.global_state_attempt.allowed_key()
    }

    /// Physical IDs in Group 0 buffer binding order: camera, environment,
    /// directional lights.
    #[inline]
    #[must_use]
    #[cfg(test)]
    pub(crate) fn materialized_global_buffer_ids(&self) -> Option<[u64; 3]> {
        self.storage.global_state_attempt.prepared.resource_ids()
    }

    /// Exact Copy materialization tokens in Group 0 binding order: camera,
    /// environment, directional lights. They remain hidden until the whole
    /// captured batch has been successfully materialized.
    #[inline]
    #[must_use]
    pub(crate) fn materialized_global_buffer_tokens(
        &self,
    ) -> Option<[crate::core::gpu::MaterializedBufferToken; 3]> {
        self.storage
            .global_state_attempt
            .materialized_buffer_tokens()
    }

    /// Registers an external output using only its logical descriptor.
    ///
    /// The physical view must be supplied with
    /// [`Self::bind_late_external_texture`] after topology compilation and
    /// before [`Self::materialize_transient_resources`].  This is primarily
    /// used for swap-chain images so graph construction and DPE can overlap
    /// the wait for the previous presentation.
    pub(crate) fn import_late_external_texture(
        &mut self,
        name: &'static str,
        desc: TextureDesc,
    ) -> TextureNodeId {
        ResourceNodeId::from_erased(self.register_resource(
            name,
            ResourceKind::unbound_external_texture(desc),
            true,
            0,
        ))
    }

    /// Attaches a frame-local physical view to a compiled placeholder.
    ///
    /// # Safety
    ///
    /// `view` must outlive this `RenderGraph` and every prepare/execute context
    /// derived from it. Callers must drop the graph before dropping the view.
    pub(crate) unsafe fn bind_late_external_texture(
        &mut self,
        id: TextureNodeId,
        view: &Tracked<wgpu::TextureView>,
    ) {
        assert!(
            self.storage.compile_phase == GraphCompilePhase::TopologyCompiled,
            "late external texture binding requires compiled, non-materialized topology"
        );
        let resource_index = self
            .storage
            .validate_resource_node(id, "late external texture binding");
        let root_idx = self.resolve_alias_root(resource_index);
        let resource = &mut self.storage.resources[root_idx];
        assert!(
            resource.is_external && resource.is_output_root,
            "late external texture '{}' is not an external output root",
            resource.name
        );
        // SAFETY: upheld by the caller of this unsafe late-binding boundary.
        unsafe { resource.kind.bind_external_texture(view) };
    }

    /// Retain the finalized persistent Group 0 bind group for this attempt.
    pub(crate) fn stage_finalized_global_bind_group(
        &mut self,
        key: GlobalStateKey,
        bind_group: &wgpu::BindGroup,
    ) {
        let allowed_key = self.global_state_allowed_key();
        self.storage
            .global_state_attempt
            .prepared
            .stage_finalized(allowed_key, key, bind_group);
    }

    #[inline]
    #[must_use]
    pub(crate) fn finalized_global_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.storage.global_state_attempt.prepared.bind_group()
    }

    /// Exact resolver whitelist key, visible only after its BindGroup has been
    /// staged into the graph-attempt owner.
    #[inline]
    #[must_use]
    pub(crate) fn finalized_global_state_key(&self) -> Option<GlobalStateKey> {
        self.storage.global_state_attempt.prepared.finalized_key()
    }

    /// Register an atomic history publication. The bank is committed only if
    /// every required writer survives DPE and the command buffer is submitted.
    pub fn register_history_commit(
        &mut self,
        token: HistoryCommitToken,
        required_writes: &[TextureNodeId],
    ) {
        self.assert_topology_mutable();
        assert!(
            !required_writes.is_empty(),
            "history commit requires writers"
        );
        assert!(
            required_writes
                .iter()
                .enumerate()
                .all(|(index, id)| !required_writes[..index].contains(id)),
            "history commit writer set contains duplicates"
        );
        for &id in required_writes {
            let resource_index = self
                .storage
                .validate_resource_node(id, "history commit registration");
            assert!(
                self.storage.resources[resource_index]
                    .persistent_texture_id()
                    .is_some(),
                "history commit output must be a persistent texture"
            );
        }
        let required_writes: SmallVec<[ErasedResourceNodeId; 4]> =
            required_writes.iter().map(|id| id.erase()).collect();
        if let Some(existing) = self
            .storage
            .history_commit_requests
            .iter()
            .find(|request| request.token.set_id == token.set_id)
        {
            assert_eq!(
                existing.token, token,
                "history set registered with conflicting commit tokens"
            );
            let same_set = existing.required_writes.len() == required_writes.len()
                && existing
                    .required_writes
                    .iter()
                    .all(|id| required_writes.contains(id));
            assert!(
                same_set,
                "history commit token registered with conflicting writer sets"
            );
            return;
        }
        self.storage
            .history_commit_requests
            .push(HistoryCommitRequest {
                token,
                required_writes,
            });
    }

    /// Register an atomic ordinary-cache publication.
    ///
    /// Registration adds no dependency and never seeds DPE liveness. The cache
    /// is published only by the post-submit step when every required resource
    /// has a producer and every such producer survived DPE.
    pub fn register_cache_commit(
        &mut self,
        token: CacheCommitToken,
        required_writes: &[TextureNodeId],
    ) {
        self.assert_topology_mutable();
        assert!(!required_writes.is_empty(), "cache commit requires writers");
        assert!(
            required_writes
                .iter()
                .enumerate()
                .all(|(index, id)| !required_writes[..index].contains(id)),
            "cache commit writer set contains duplicates"
        );
        for &id in required_writes {
            let resource_index = self
                .storage
                .validate_resource_node(id, "cache commit registration");
            assert!(
                self.storage.resources[resource_index]
                    .persistent_texture_id()
                    .is_some(),
                "cache commit output must be a persistent texture"
            );
        }
        let required_writes: SmallVec<[ErasedResourceNodeId; 4]> =
            required_writes.iter().map(|id| id.erase()).collect();
        if let Some(existing) = self
            .storage
            .cache_commit_requests
            .iter()
            .find(|request| request.token.cache_id == token.cache_id)
        {
            assert_eq!(
                existing.token, token,
                "cache ID registered with conflicting commit tokens"
            );
            let same_set = existing.required_writes.len() == required_writes.len()
                && existing
                    .required_writes
                    .iter()
                    .all(|id| required_writes.contains(id));
            assert!(
                same_set,
                "cache commit token registered with conflicting writer sets"
            );
            return;
        }
        self.storage.cache_commit_requests.push(CacheCommitRequest {
            token,
            required_writes,
        });
    }

    /// Creates the next versioned alias of `input_id`, sharing its physical GPU
    /// memory.
    ///
    /// The in-place version chain is linear. Creating a second successor from
    /// the same logical version panics; callers must continue from the handle
    /// returned by the first mutation/replacement.
    pub fn create_alias<T: GraphResourceType>(
        &mut self,
        input_id: ResourceNodeId<T>,
        name: &'static str,
    ) -> ResourceNodeId<T> {
        self.create_alias_impl(input_id, name, false)
    }

    /// Mutation-specific alias creation. The builder has already declared all
    /// of this pass's old-version reads, allowing the common linear relay case
    /// to prove that RAW alone covers its WAW ordering.
    pub(crate) fn create_mutation_alias<T: GraphResourceType>(
        &mut self,
        input_id: ResourceNodeId<T>,
        name: &'static str,
    ) -> ResourceNodeId<T> {
        self.create_alias_impl(input_id, name, true)
    }

    fn create_alias_impl<T: GraphResourceType>(
        &mut self,
        input_id: ResourceNodeId<T>,
        name: &'static str,
        is_mutation: bool,
    ) -> ResourceNodeId<T> {
        self.assert_topology_mutable();
        let input_idx = self
            .storage
            .validate_resource_node(input_id, "alias creation");
        if let Some(existing_index) = self.storage.version_successor_index(input_idx) {
            let existing_name = self.storage.resources[existing_index].name;
            panic!(
                "RDG in-place SSA branch from resource '{}' is unsupported: successor '{}' already exists; chain mutate/replace calls from the returned version instead",
                self.storage.resources[input_idx].name, existing_name,
            );
        }
        let root_idx = self.resolve_alias_root(input_idx);
        let root_id = ErasedResourceNodeId::from_parts(
            self.storage.resource_attempt(),
            u32::try_from(root_idx).expect("validated RDG resource index no longer fits u32"),
        );

        let root_res = &self.storage.resources[root_idx];
        let persistent = root_res.persistent_texture_id();
        assert!(
            persistent.is_none_or(|id| {
                !is_mutation
                    && input_idx == root_idx
                    && self.storage.persistent_texture_lookup[&id]
                        .in_place_history
                        .is_some()
            }),
            "persistent textures cannot be versioned or mutated in place without a sequential history replacement"
        );
        assert!(
            root_res.persistent_buffer_id().is_none(),
            "persistent buffers cannot be versioned or mutated in place"
        );
        assert!(
            root_res.scene_buffer_import_id().is_none(),
            "scene buffer imports cannot be versioned or mutated in place"
        );
        let kind = if persistent.is_some() {
            root_res.kind
        } else {
            root_res.kind.without_external_binding()
        };
        let is_external = root_res.is_external;
        let is_output_root = root_res.is_output_root;

        let version = self.storage.resources[input_idx]
            .ssa_version()
            .checked_add(1)
            .expect("RDG resource SSA version space exhausted");
        let input_has_producer = self.storage.resources[input_idx].producer.is_some();
        let input_consumer_edges = self.storage.resources[input_idx].consumer_edge_count();
        let new_id =
            self.register_resource_with_root(name, kind, is_external, is_output_root, version);
        let new_resource = &mut self.storage.resources[new_id.index() as usize];
        new_resource.alias_of = Some(root_id);
        new_resource.preserves_predecessor_contents = is_mutation;
        self.storage
            .set_version_successor_index(input_idx, new_id.index());
        // `mutate` just appended its own old-version read. When it is the only
        // edge, RAW already orders the old producer before the new writer and
        // the self-WAR is irrelevant. Any additional edge may belong to an old
        // reader (a repeated same-pass read is a safe false positive). A full
        // replacement needs a scan only when the overwritten version already
        // has a producer (WAW) or reader (WAR); a producer/reader declared
        // later notices the successor at its own declaration site.
        let requires_hazard_scan = if is_mutation {
            input_consumer_edges > 1
        } else {
            input_has_producer || input_consumer_edges > 0
        };
        self.storage.in_place_hazard_scan.require_resource_chain_if(
            &self.storage.resources,
            &self.storage.version_successors,
            input_idx,
            requires_hazard_scan,
        );
        ResourceNodeId::from_erased(new_id)
    }

    // pub fn create_alias(&mut self, input_id: TextureNodeId, name: &'static str) -> TextureNodeId {
    //     self.create_alias_typed(input_id, name)
    // }

    /// Chases the `alias_of` chain to find the root (non-alias) resource.
    #[inline]
    fn resolve_alias_root(&self, idx: usize) -> usize {
        if let Some(root_id) = self.storage.resources[idx].alias_of {
            root_id.index() as usize
        } else {
            idx
        }
    }

    /// Adds a pass to the graph using eager setup.
    ///
    /// The closure receives a [`PassBuilder`] and must return a tuple of
    /// `(PassNode, Out)`.  All resource creation and dependency wiring
    /// happens immediately inside the closure; the returned `Out` (usually
    /// a [`TextureNodeId`] or typed output struct) is forwarded to the
    /// caller for downstream wiring.
    ///
    /// Setup closures are non-reentrant: they must not recursively call
    /// `add_pass`. One-shot demand finalization runs after each closure, and a
    /// nested setup would make both staging ownership and consumer-edge order
    /// ambiguous. Such an internal call fails before mutating graph state.
    ///
    /// # Arena Allocation
    ///
    /// The returned `PassNode` is allocated on the current frame's
    /// [`FrameArena`] — a simple $O(1)$ pointer bump with no system
    /// allocator overhead.  All nodes reside in contiguous memory,
    /// maximising CPU cache utilisation during the execute phase.
    ///
    /// # Zero Drop
    ///
    /// Arena-allocated nodes are **never** dropped.  [`FrameArena::reset()`]
    /// reclaims all memory in O(1) without running destructors.  Nodes
    /// must therefore hold only borrowed references (`&'a T`) or `Copy`
    /// types — never owned heap data.
    pub fn add_pass<N, Out, F>(&mut self, name: &'static str, setup_fn: F) -> Out
    where
        N: PassNode<'a> + 'a,
        F: FnOnce(&mut PassBuilder<'_, 'a>) -> (N, Out),
    {
        self.assert_topology_mutable();
        // Static assertion to enforce that N does not implement Drop and does not contain heap data.
        // This ensures that PassNodes are safe to allocate on the FrameArena without needing to run destructors.
        let () = <N as AssertNoDrop>::VALID;

        assert!(
            !self.storage.pass_setup_active,
            "nested RenderGraph::add_pass is unsupported; pass setup must complete before another pass is added"
        );
        self.storage.pass_setup_active = true;
        let pass_index = self.storage.passes.len();
        let logical_read_start = self.storage.logical_reads.len();
        self.storage.scene_submission_raw_demands.clear();

        // Phase 1: placeholder record (node = None) so the PassBuilder can
        // reference the correct index.
        self.storage
            .passes
            .push(PassRecord::new_empty(name, logical_read_start));

        #[cfg(feature = "rdg_inspector")]
        {
            self.storage.passes[pass_index].groups =
                self.storage.current_group_stack.iter().copied().collect();
        }

        // Phase 2: execute the closure — all topology wiring happens here.
        let (node, output) = {
            let mut builder = PassBuilder {
                graph: self,
                pass_index,
            };
            setup_fn(&mut builder)
        };
        debug_assert_eq!(
            self.storage.passes[pass_index].logical_read_range.end,
            self.storage.logical_reads.len()
        );
        self.storage.pass_setup_active = false;

        // Phase 3: one-shot submission-demand canonicalization. The setup hot
        // path records raw opaque IDs only; mixed logical reads and consumer
        // edges are attached once, in deterministic first-occurrence order,
        // after the closure no longer borrows the graph.
        self.storage
            .finalize_pass_scene_submission_demands(pass_index);

        // Phase 4: allocate the node on the frame arena (O(1) pointer bump).
        // let node_ref: &mut N = self.arena.alloc(node);
        let node_ref: &'a mut N = self.arena.alloc(node);
        let ptr = node_ref as *mut N;
        self.storage.passes[pass_index].node = Some(NodeSlot::new(ptr));
        self.record_declared_pass();
        output
    }

    /// Compiles the logical topology of a standalone graph.
    ///
    /// Renderer-managed graphs exposed through custom hooks remain in their
    /// build phase until `FrameComposer` has run every hook and established
    /// the complete topology.
    ///
    /// # Panics
    ///
    /// Panics when called on a renderer-managed graph. Hooks may add passes
    /// and resources, but the renderer retains authority over its compile
    /// barrier. Also panics if topology was already compiled or otherwise
    /// frozen; compilation is a one-shot state transition. The phase changes
    /// before DPE and validation begin, so a panic during compilation is
    /// failure-terminal for that attempt: discard this graph and start a new
    /// attempt rather than editing and retrying it.
    pub fn compile_topology(&mut self) {
        assert!(
            self.renderer_diagnostics.is_none(),
            "renderer-managed RenderGraph compilation is reserved for FrameComposer"
        );
        self.compile_topology_impl();
    }

    /// Crosses the topology barrier owned by `FrameComposer` after all custom
    /// hooks have completed.
    pub(in crate::graph) fn compile_topology_for_composer(&mut self) {
        debug_assert!(
            self.renderer_diagnostics.is_some(),
            "FrameComposer compile entry requires a renderer-managed RenderGraph"
        );
        self.compile_topology_impl();
    }

    fn compile_topology_impl(&mut self) {
        self.assert_topology_mutable();
        self.enter_diagnostics_phase(RdgFramePhase::CompileGraph);
        self.storage.compile_phase = GraphCompilePhase::TopologyCompiled;
        #[cfg(debug_assertions)]
        self.storage
            .logical_access_validation
            .capture_before_folding(
                self.storage.resource_attempt,
                &self.storage.passes,
                &self.storage.logical_reads,
                self.storage.resources.len(),
            );
        let needs_live_pure_forwarding_validation = self.fold_simple_passes();
        let needs_live_producer_validation = self.build_logical_dependencies_for_dpe();
        self.cull_dead_passes();
        if needs_live_pure_forwarding_validation {
            self.validate_live_pure_forwarding_contracts();
        }
        self.rebuild_live_physical_dependencies();
        self.validate_live_asset_texture_dependencies();
        if needs_live_producer_validation {
            self.validate_live_resource_producers();
        }
        self.topological_sort();
        self.collect_live_global_state_demand();
        self.collect_live_scene_submission_demands();

        self.compute_resource_lifetimes();
        self.compute_alias_group_lifetimes();
        let live_passes = self.storage.execution_queue.len();
        self.record_compiled_live_passes(live_passes);
    }

    /// Compiles and materializes the live transient roots of a standalone
    /// graph. External resources retain caller-owned backing, and persistent
    /// textures require [`Self::materialize_live_persistent_textures`]. This
    /// method does not prepare passes, record commands, or submit a queue.
    ///
    /// # Panics
    ///
    /// Panics when called on a renderer-managed graph, or when the standalone
    /// topology is no longer in its initial build phase. `FrameComposer` owns
    /// compilation and late-output materialization for renderer attempts.
    pub fn compile(&mut self, pool: &mut TransientPool, device: &Device) {
        self.compile_topology();

        self.materialize_transient_resources(pool, device);
    }

    /// Allocates the physical transient set selected by the already-compiled
    /// logical graph.
    ///
    /// Renderer attempts call this only after their late external output has
    /// been acquired and bound. Keeping this barrier separate from
    /// [`Self::compile_topology`] allows CPU graph work to overlap surface
    /// availability without performing any speculative GPU allocation.
    pub(crate) fn materialize_transient_resources(
        &mut self,
        pool: &mut TransientPool,
        device: &Device,
    ) {
        assert!(
            self.storage.compile_phase == GraphCompilePhase::TopologyCompiled,
            "transient materialization requires compiled, non-materialized topology"
        );
        assert!(
            self.storage
                .resources
                .iter()
                .all(|resource| !resource.is_unbound_external_texture()),
            "compiled graph still contains an unbound external texture"
        );
        self.storage.compile_phase = GraphCompilePhase::PhysicalMaterialized;
        self.enter_diagnostics_phase(RdgFramePhase::MaterializeResources);
        #[cfg(feature = "rdg_bench_support")]
        let _timing = self
            .renderer_diagnostics
            .map(|diagnostics| diagnostics.detail_timer(RdgDetailPhase::TransientResources));
        self.allocate_physical_resources(pool, device);
    }

    #[inline]
    fn persistent_texture_live_writer_count(
        &self,
        required_writes: &[ErasedResourceNodeId],
    ) -> usize {
        required_writes
            .iter()
            .filter(|id| {
                self.storage.resources[id.index() as usize]
                    .producer
                    .is_some_and(|producer| self.storage.passes[producer].reference_count > 0)
            })
            .count()
    }

    fn persistent_texture_backings(
        &self,
        required_writes: &[ErasedResourceNodeId],
    ) -> Option<SmallVec<[PersistentTextureId; 4]>> {
        required_writes
            .iter()
            .map(|id| {
                self.storage
                    .resources
                    .get(id.index() as usize)?
                    .persistent_texture_id()
            })
            .collect()
    }

    /// Publish history banks after the frame's command buffer was submitted.
    ///
    /// Every fully-live group is preflighted before the first mutation. A
    /// partially-live group follows the public atomic-registration contract
    /// and is skipped; stale registry state fails the whole history class
    /// without suppressing independent cache, mipmap, or hook completion.
    fn commit_histories_after_submit(
        &self,
        registry: &mut HistoryRegistry,
    ) -> Result<(), HistoryPublicationFailure> {
        // Sequential histories have already lost their previous contents once
        // queued writes execute. Invalidate only actual live writes before any
        // fallible group preflight, including a partially culled group. A full
        // successful commit below publishes the replacement as usual.
        for (&written, import) in &self.storage.persistent_texture_lookup {
            if let Some(token) = import.in_place_history
                && std::iter::once(import.node.index() as usize)
                    .chain(
                        self.storage
                            .version_successor_index(import.node.index() as usize),
                    )
                    .any(|index| {
                        self.storage.resources[index]
                            .producer
                            .is_some_and(|producer| {
                                self.storage.passes[producer].reference_count > 0
                            })
                    })
            {
                registry.note_submitted_in_place_write(token, written);
            }
        }
        for request in &self.storage.history_commit_requests {
            if self.persistent_texture_live_writer_count(&request.required_writes)
                != request.required_writes.len()
            {
                continue;
            }
            let written_textures = self
                .persistent_texture_backings(&request.required_writes)
                .ok_or(HistoryPublicationFailure::InvalidWriterBacking)?;
            if !registry.preflight_history_commit(request.token, &written_textures) {
                return Err(HistoryPublicationFailure::RegistryStateDrift);
            }
        }

        for request in &self.storage.history_commit_requests {
            if self.persistent_texture_live_writer_count(&request.required_writes)
                != request.required_writes.len()
            {
                continue;
            }
            let written_textures = self
                .persistent_texture_backings(&request.required_writes)
                .ok_or(HistoryPublicationFailure::InvalidWriterBacking)?;
            if !registry.commit(request.token, &written_textures) {
                return Err(HistoryPublicationFailure::RegistryStateDrift);
            }
        }
        Ok(())
    }

    /// Test-only observation seam for topology/history unit tests that do not
    /// own a GPU submission. Production publication is aggregate-only.
    #[cfg(test)]
    pub(crate) fn commit_histories_for_test(
        &self,
        registry: &mut HistoryRegistry,
    ) -> Result<(), HistoryPublicationFailure> {
        self.commit_histories_after_submit(registry)
    }

    /// Publish exact persistent-buffer revisions after queue submission.
    ///
    /// A group with no live writer is ignored. A partially live group is an
    /// invariant violation that should already have terminated the attempt at
    /// the post-DPE materialization barrier. Registry preflight keeps each
    /// live group atomic even if a token was retired or superseded between
    /// graph construction and publication.
    #[cfg(test)]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "test-only compatibility helper consumes one-shot authority"
    )]
    /// Test-only narrow entry point retained for persistent-buffer transaction
    /// unit tests. Production code must consume receipts through
    /// [`Self::publish_submitted_graph`].
    pub(crate) fn commit_submitted_persistent_buffers(
        &mut self,
        registry: &mut PersistentBufferRegistry,
        receipt: SubmittedGraphReceipt,
    ) -> Result<(), PersistentBufferCommitFailure> {
        self.consume_submitted_receipt(&receipt)
            .map_err(|_| PersistentBufferCommitFailure::InvalidSubmissionReceipt)?;
        self.commit_persistent_buffers_after_submit(registry)
    }

    fn consume_submitted_receipt(
        &mut self,
        receipt: &SubmittedGraphReceipt,
    ) -> Result<(), InvalidSubmittedGraphReceipt> {
        let persistent_submission_matches = self
            .storage
            .persistent_buffer_commit_groups
            .first()
            .is_none_or(|group| group.submission_issued.load(AtomicOrdering::Acquire));
        if self.storage.submission_phase != GraphSubmissionPhase::Submitted
            || receipt.graph_attempt != self.storage.resource_attempt()
            || receipt.persistent_buffer_attempt
                != self.storage.persistent_buffer_attempt_identity()
            || !persistent_submission_matches
        {
            return Err(InvalidSubmittedGraphReceipt);
        }
        // Consume authority before the first publication side effect. A panic
        // or registry error cannot make an already-attempted publication safe
        // to replay.
        self.storage.submission_phase = GraphSubmissionPhase::PublicationConsumed;
        Ok(())
    }

    fn commit_persistent_buffers_after_submit(
        &self,
        registry: &mut PersistentBufferRegistry,
    ) -> Result<(), PersistentBufferCommitFailure> {
        if self.storage.persistent_buffer_commit_groups.is_empty() {
            return Ok(());
        }
        self.preflight_persistent_buffer_encoding()?;

        // Preflight every live group before publishing the first one. This
        // retains atomic fail-closed behavior across the complete graph while
        // iterating canonical group storage directly without temporary heap
        // allocation.
        for group in &self.storage.persistent_buffer_commit_groups {
            let live_writers = self.persistent_buffer_live_writer_count(group);
            if live_writers == 0 {
                continue;
            }
            for &(commit, _) in &group.members {
                let physical = self
                    .storage
                    .persistent_buffer_materializations
                    .get(&commit.buffer_id)
                    .ok_or(PersistentBufferCommitFailure::MissingGraphMaterialization)?;
                registry
                    .preflight_commit(PersistentBufferCommitRequest::new(commit, physical.token))?;
            }
        }

        for group in &self.storage.persistent_buffer_commit_groups {
            if self.persistent_buffer_live_writer_count(group) == 0 {
                continue;
            }
            for &(commit, _) in &group.members {
                let physical = *self
                    .storage
                    .persistent_buffer_materializations
                    .get(&commit.buffer_id)
                    .ok_or(PersistentBufferCommitFailure::MissingGraphMaterialization)?;
                registry.publish_preflighted(PersistentBufferCommitRequest::new(
                    commit,
                    physical.token,
                ))?;
            }
        }
        Ok(())
    }

    /// Publish every eligible ordinary cache after command submission.
    ///
    /// Requests return typed receipts instead of storing callbacks or feature
    /// pointers in graph storage; callers may use those receipts to update
    /// feature-local bookkeeping after submission.
    fn commit_caches_after_submit(
        &mut self,
        registry: &mut HistoryRegistry,
    ) -> Result<SmallVec<[CachePublicationReceipt; 4]>, CachePublicationFailure> {
        if self.storage.cache_commit_requests.is_empty() {
            return Ok(SmallVec::new());
        }
        if self.storage.persistent_cache_finalization.is_none() {
            return Err(CachePublicationFailure::NotFinalizedBeforeSubmit);
        }

        for request in &self.storage.cache_commit_requests {
            if self.persistent_texture_live_writer_count(&request.required_writes)
                != request.required_writes.len()
            {
                continue;
            }
            let written_textures = self
                .persistent_texture_backings(&request.required_writes)
                .ok_or(CachePublicationFailure::InvalidWriterBacking)?;
            if !registry.preflight_cache_commit(request.token, &written_textures) {
                return Err(CachePublicationFailure::RegistryStateDrift);
            }
        }

        let mut receipts = SmallVec::new();
        for request in &self.storage.cache_commit_requests {
            if self.persistent_texture_live_writer_count(&request.required_writes)
                != request.required_writes.len()
            {
                // DPE-time finalization already resolved rollback before any
                // persistent materialization. Submission only publishes a
                // complete live writer group; every other shape stays invalid.
                continue;
            }

            let written_textures = self
                .persistent_texture_backings(&request.required_writes)
                .ok_or(CachePublicationFailure::InvalidWriterBacking)?;
            let receipt = registry
                .commit_cache(request.token, &written_textures)
                .ok_or(CachePublicationFailure::RegistryStateDrift)?;
            receipts.push(receipt);
        }
        Ok(receipts)
    }

    /// Consume this exact graph's one-shot Queue-submission authority and
    /// complete every graph-owned publication in deterministic order.
    ///
    /// Persistent-buffer registry drift is reported but does not suppress
    /// independent mipmap, history, cache, or live-pass completion. Hooks run
    /// last inside the aggregate so a user panic cannot strand graph-owned
    /// state; the first unwind payload is returned to the Composer for deferred
    /// propagation after present and outer bookkeeping.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "consuming one-shot submission authority prevents accidental reuse"
    )]
    pub(crate) fn publish_submitted_graph(
        &mut self,
        receipt: SubmittedGraphReceipt,
        persistent_buffer_registry: &mut PersistentBufferRegistry,
        history_registry: &mut HistoryRegistry,
        mipmap_batch: Option<MipmapBatchId>,
    ) -> Result<SubmittedGraphPublications, InvalidSubmittedGraphReceipt> {
        self.consume_submitted_receipt(&receipt)?;

        self.commit_asset_texture_mipmaps_after_submit();
        let persistent_buffers =
            self.commit_persistent_buffers_after_submit(persistent_buffer_registry);
        let mipmap_batch = mipmap_batch.map(|batch| self.commit_mipmap_batch_after_submit(batch));
        let histories = self.commit_histories_after_submit(history_registry);
        let cache_publications = self.commit_caches_after_submit(history_registry);
        let after_submit_panic = self.run_after_submit_hooks();

        Ok(SubmittedGraphPublications {
            persistent_buffers,
            mipmap_batch,
            histories,
            cache_publications,
            after_submit_panic,
        })
    }

    /// Compile-time **edge contraction** for pure-forwarding (blit / present)
    /// passes.
    ///
    /// A pass flagged via [`PassBuilder::mark_pure_forwarding`] merely copies a
    /// single source resource into a single destination of identical format and
    /// size — the canonical example being the unified
    /// [`PresentFeature`](crate::graph::passes::PresentFeature), which forwards
    /// the final post-process image onto the swap-chain surface.  When the copy
    /// is provably redundant we eliminate it so the upstream producer renders
    /// straight into the surface, saving a full-screen blit every frame.
    ///
    /// # Mechanism
    ///
    /// PassNodes capture their render target by resource id at build time and
    /// are type-erased, so the producer's node cannot be rewritten directly.
    /// The fold therefore leans on the graph's existing aliasing machinery:
    ///
    /// 1. **Redirect** the producer's declared writes from the source onto the
    ///    forwarding pass's destination, so the dependency graph and dead-pass
    ///    cull see the producer as the surface's final writer and anchor it.
    /// 2. **Alias** the source onto the destination's physical memory
    ///    (`alias_of` + inherited `is_external`).  The producer's node still
    ///    references the source id, but it now resolves to the surface view at
    ///    execute time — and because the alias inherits the surface's external
    ///    status, the auto-deduced `StoreOp` keeps the result instead of
    ///    discarding it as a transient.
    /// 3. **Strip** the forwarding pass into an island for
    ///    [`cull_dead_passes`](Self::cull_dead_passes) to remove.
    ///
    /// # Safety conditions
    ///
    /// Folding is applied only when it cannot change observable behaviour:
    ///
    /// 1. **Layout match** — identical class and (for textures) format/size;
    ///    buffer destinations must also cover every source usage. A mismatch
    ///    keeps the real forwarding operation.
    /// 2. **Unique consumer** — the source feeds only this forwarding pass; if
    ///    anything else samples it, the intermediate must survive.
    /// 3. **Unsplittable source** — the source has no later in-place successor,
    ///    and its producer does not read the immediately preceding version.
    ///    A full replacement may safely move to the destination allocation;
    ///    a load-preserving mutation cannot discard its predecessor contents.
    /// 4. **Known producer** — the source has an upstream producer to redirect.
    /// 5. **No execution-only metadata** — a pass with an explicit side effect,
    ///    global-state demand, or scene-submission demand must remain in the
    ///    execution queue.
    ///
    /// Runs as the first compilation stage so the rewired relationships feed
    /// into the subsequently built physical dependency graph.
    ///
    /// Returns whether any marked pass violated the required one-read,
    /// one-write shape. The caller validates only DPE-live violations, keeping
    /// incomplete optional branches cullable without adding work to valid
    /// graphs.
    fn fold_simple_passes(&mut self) -> bool {
        let mut needs_live_contract_validation = false;
        // Keep the exact logical forwarding edges until every candidate has
        // been visited. Each immediate alias remains flattened to a physical
        // root, preserving the graph-wide one-hop invariant during the scan;
        // the reverse fix-up below then carries earlier captured source IDs
        // through any later forwarding folds in O(number of folds). Reuse two
        // retained compile vectors that are resized to at least pass/resource
        // count later in this same compilation, avoiding a per-frame heap
        // allocation even for long forwarding chains.
        self.storage.compile_in_degrees.clear();
        self.storage
            .compile_in_degrees
            .reserve(self.storage.passes.len());
        self.storage.compile_resource_scratch.clear();
        self.storage
            .compile_resource_scratch
            .reserve(self.storage.resources.len());
        for i in 0..self.storage.passes.len() {
            // ── Gate: only fold flagged single-in / single-out passes ──
            let pass = &self.storage.passes[i];
            if !pass.is_pure_forwarding {
                continue;
            }
            let violates_shape = self.storage.pass_reads(i).len() != 1 || pass.writes.len() != 1;
            needs_live_contract_validation |= violates_shape;
            let has_execution_metadata = pass.has_side_effect
                || pass.global_state_demand.is_some()
                || !pass.scene_submission_demand_range.is_empty();
            if violates_shape || has_execution_metadata {
                continue;
            }

            let src_idx = self.storage.pass_reads(i)[0].index() as usize;
            let dst_id = pass.writes[0];
            let dst_idx = dst_id.index() as usize;
            let src_root_idx = self.resolve_alias_root(src_idx);
            let dst_root_idx = self.resolve_alias_root(dst_idx);

            // Persistent and asset resources have logical identity and
            // materialization/publication semantics. Contracting either
            // endpoint would reroute the physical write without updating its
            // import side table.
            if self.storage.resources[src_root_idx]
                .persistent_texture_id()
                .is_some()
                || self.storage.resources[dst_root_idx]
                    .persistent_texture_id()
                    .is_some()
                || self.storage.resources[src_root_idx]
                    .persistent_buffer_id()
                    .is_some()
                || self.storage.resources[dst_root_idx]
                    .persistent_buffer_id()
                    .is_some()
                || self.storage.resources[src_root_idx]
                    .asset_texture_import_id()
                    .is_some()
                || self.storage.resources[dst_root_idx]
                    .asset_texture_import_id()
                    .is_some()
            {
                continue;
            }

            // A producer that writes an imported root may legally Load its
            // caller-supplied contents. Redirecting that root onto the
            // forwarding destination would silently change what gets loaded.
            // An explicit replacement alias remains foldable because its
            // producer has declared that the imported predecessor is discarded.
            if src_idx == src_root_idx
                && self.storage.resources[src_root_idx]
                    .kind
                    .has_imported_input_contents()
            {
                continue;
            }

            // A replace successor does not logically read `src`, so it is not
            // reflected in consumer_edge_count. A versioned source is unsafe
            // to redirect only when its producer reads the immediately
            // preceding version (load-preserving mutate). A full replacement
            // can safely split from the old physical chain, which preserves
            // DebugView -> Present folding and avoids an extra fullscreen blit.
            let source_is_load_preserving =
                self.storage.resources[src_idx]
                    .producer
                    .is_some_and(|producer_index| {
                        self.storage.pass_reads(producer_index).iter().any(|read| {
                            self.storage.version_successor_index(read.index() as usize)
                                == Some(src_idx)
                        })
                    });
            if self.storage.version_successor_index(src_idx).is_some() || source_is_load_preserving
            {
                continue;
            }

            // ── Condition 1: identical physical layout ──
            let src_res = &self.storage.resources[src_idx];
            let dst_res = &self.storage.resources[dst_idx];
            if src_res.class() != dst_res.class() {
                continue;
            }
            let layout_match = match src_res.class() {
                ResourceClass::Texture => {
                    let s = src_res.texture_desc();
                    let d = dst_res.texture_desc();
                    s.format == d.format && s.size == d.size
                }
                ResourceClass::Buffer => {
                    let s = src_res.buffer_desc();
                    let d = dst_res.buffer_desc();
                    s.logical_size == d.logical_size && d.usage.contains(s.usage)
                }
            };
            if !layout_match {
                continue;
            }

            // ── Condition 2: the source feeds only this forwarding pass ──
            if src_res.consumer_edge_count() != 1 {
                continue;
            }

            // ── Condition 3: a known producer we can redirect ──
            let Some(producer_idx) = src_res.producer else {
                continue;
            };
            if producer_idx >= i {
                // Keep malformed late/self RAW declarations intact so the
                // post-DPE live-producer validator can diagnose them. Folding
                // first would erase the read and silently bypass the contract.
                continue;
            }

            // ── Edge contraction ──
            // Resolve the destination's physical root (the surface) that the
            // producer must ultimately render into.
            let dst_root_id = ErasedResourceNodeId::from_parts(
                self.storage.resource_attempt(),
                u32::try_from(dst_root_idx)
                    .expect("validated RDG resource index no longer fits u32"),
            );
            let dst_root_external = self.storage.resources[dst_root_idx].is_external;
            let dst_root_output = self.storage.resources[dst_root_idx].is_output_root;

            // (1) Redirect the producer's declared outputs from `src` onto `dst`
            //     so the dead-pass cull anchors the producer as the final writer.
            let producer = &mut self.storage.passes[producer_idx];
            for id in producer
                .writes
                .iter_mut()
                .chain(producer.creates.iter_mut())
            {
                if id.index() as usize == src_idx {
                    *id = dst_id;
                }
            }

            // (2) Alias `src` onto the destination's physical memory.  The
            //     producer's (type-erased) PassNode still targets `src` at
            //     execute time; aliasing reroutes that target to the surface and
            //     inherits its external status so the write is stored, not
            //     discarded.
            let src_res = &mut self.storage.resources[src_idx];
            src_res.alias_of = Some(dst_root_id);
            src_res.is_external = dst_root_external;
            src_res.is_output_root = dst_root_output;
            self.storage.compile_in_degrees.push(src_idx);
            self.storage.compile_resource_scratch.push(dst_idx);

            // (3) Transfer destination ownership to the producer.
            self.storage.resources[dst_idx].producer = Some(producer_idx);

            // (4) Strip the forwarding pass into an island for the dead-pass
            //     cull to remove.
            self.storage.clear_pass_reads(i);
            let folded = &mut self.storage.passes[i];
            folded.writes.clear();
            folded.creates.clear();
            debug_assert!(!folded.has_side_effect);
            self.record_folded_pass();
        }

        // A folded producer PassNode still contains its originally captured
        // source ID. If the first forwarding destination is itself folded by a
        // later pass, redirect that earlier source to the final physical root
        // as well. Processing the exact logical edges in reverse means every
        // destination has already reached its terminal root: accepted folds
        // are scanned in pass order, and the strict earlier-producer rule puts
        // any consumer that can fold that destination later in this list.
        // Every stored `alias_of` remains one hop for prepare/execute hot paths.
        while let Some(dst_idx) = self.storage.compile_resource_scratch.pop() {
            let src_idx = self
                .storage
                .compile_in_degrees
                .pop()
                .expect("RDG forwarding redirect scratch lost its source");
            let dst_root_idx = self.resolve_alias_root(dst_idx);
            let dst_root_id = ErasedResourceNodeId::from_parts(
                self.storage.resource_attempt(),
                u32::try_from(dst_root_idx)
                    .expect("validated RDG resource index no longer fits u32"),
            );
            let dst_root_external = self.storage.resources[dst_root_idx].is_external;
            let dst_root_output = self.storage.resources[dst_root_idx].is_output_root;
            let src_res = &mut self.storage.resources[src_idx];
            src_res.alias_of = Some(dst_root_id);
            src_res.is_external = dst_root_external;
            src_res.is_output_root = dst_root_output;
        }
        debug_assert_eq!(self.storage.compile_in_degrees.len(), 0);
        needs_live_contract_validation
    }

    /// Enforce the explicit resource shape promised by
    /// [`PassBuilder::mark_pure_forwarding`] only after DPE. Optional branches
    /// may be assembled incompletely and culled, but an executable forwarding
    /// node must have one unambiguous source and destination.
    fn validate_live_pure_forwarding_contracts(&self) {
        for (pass_index, pass) in self.storage.passes.iter().enumerate() {
            if pass.reference_count == 0 || !pass.is_pure_forwarding {
                continue;
            }
            let read_count = self.storage.pass_reads(pass_index).len();
            let write_count = pass.writes.len();
            assert!(
                read_count == 1 && write_count == 1,
                "live pure-forwarding pass '{}' must declare exactly one logical read and one write, but declares {read_count} read(s) and {write_count} write(s)",
                pass.name
            );
        }
    }

    /// Builds only logical producer-to-reader (RAW) edges for dead-pass
    /// elimination. Physical WAR/WAW hazards must not participate yet: doing
    /// so would keep otherwise dead old-version readers alive merely because a
    /// later in-place successor is live.
    fn build_logical_dependencies_for_dpe(&mut self) -> bool {
        self.storage.physical_dependencies.clear();
        let pass_count = self.storage.passes.len();
        let mut needs_live_producer_validation = false;
        for pass_idx in 0..pass_count {
            let dependency_start = self.storage.physical_dependencies.len();
            self.storage.passes[pass_idx].physical_dependency_range =
                dependency_start..dependency_start;
            self.storage.physical_dependency_scratch.begin(pass_count);

            let read_count = self.storage.pass_reads(pass_idx).len();
            for read_index in 0..read_count {
                let read = self.storage.pass_reads(pass_idx)[read_index];
                let resource = &self.storage.resources[read.index() as usize];
                let Some(producer_index) = resource.producer else {
                    needs_live_producer_validation |= !resource.is_producer_free_input_root();
                    continue;
                };
                if producer_index >= pass_idx {
                    needs_live_producer_validation = true;
                    continue;
                }
                if !self
                    .storage
                    .physical_dependency_scratch
                    .insert(producer_index)
                {
                    continue;
                }
                self.storage.physical_dependencies.push(producer_index);
                self.storage.passes[pass_idx].physical_dependency_range.end =
                    self.storage.physical_dependencies.len();
            }
        }
        needs_live_producer_validation
    }

    /// Chases one sparse hazard candidate to the first DPE-live successor that
    /// writes the same physical version chain.
    fn first_live_in_place_successor_writer(&self, mut resource_index: usize) -> Option<usize> {
        loop {
            let successor_index = self.storage.version_successor_index(resource_index)?;
            debug_assert!(
                successor_index > resource_index,
                "RDG version successor must be registered after its predecessor"
            );
            if self.resolve_alias_root(resource_index) != self.resolve_alias_root(successor_index) {
                // Pure-forwarding contraction may graft an unrelated source
                // onto an external destination root. Such a graft is physical
                // redirection, not an in-place successor boundary.
                return None;
            }
            if let Some(writer_index) = self.storage.resources[successor_index]
                .producer
                .filter(|&producer| self.storage.passes[producer].reference_count > 0)
            {
                return Some(writer_index);
            }
            resource_index = successor_index;
        }
    }

    /// Checks the fixed-capacity ancestor closure of logical versions that
    /// caused the in-place hazard gate to open. This avoids the resource-sized
    /// reverse writer map for the common sparse case while retaining the full
    /// scan as a conservative fallback on overflow, high fan-in, or any unique
    /// hazard.
    fn sparse_in_place_hazards_are_raw_covered(&self) -> bool {
        let Some(resource_indices) = self.storage.in_place_hazard_scan.sparse_resources() else {
            return false;
        };
        if resource_indices.is_empty() {
            return false;
        }
        let topology_items = self
            .storage
            .passes
            .len()
            .saturating_add(self.storage.logical_reads.len())
            .saturating_add(self.storage.resources.len());
        if resource_indices.len().saturating_mul(topology_items)
            > SPARSE_HAZARD_TOPOLOGY_PROBE_LIMIT
        {
            return false;
        }

        for (candidate_position, &encoded_resource_index) in resource_indices.iter().enumerate() {
            let resource_index = encoded_resource_index as usize;
            let Some(writer_index) = self.first_live_in_place_successor_writer(resource_index)
            else {
                continue;
            };
            let requires_reader_scan = self
                .storage
                .in_place_hazard_scan
                .resource_requires_reader_scan(candidate_position);
            if !requires_reader_scan {
                let immediate_successor_index = self
                    .storage
                    .version_successor_index(resource_index)
                    .expect("sparse RDG hazard writer lost its immediate successor");
                let immediate_writer = self.storage.resources[immediate_successor_index]
                    .producer
                    .filter(|&producer| self.storage.passes[producer].reference_count > 0);
                let producer = self.storage.resources[resource_index].producer;
                if immediate_writer == Some(writer_index)
                    && (producer.is_none()
                        || producer == Some(writer_index)
                        || self.storage.resources[immediate_successor_index]
                            .preserves_predecessor_contents)
                {
                    // An ancestor-only candidate had no non-self reader when
                    // its immediate successor was declared, and no late read
                    // or producer promoted it. A live mutate successor already
                    // carries producer ordering through RAW; a producer-free
                    // replace has no older write to order.
                    continue;
                }
            }
            let raw_dependencies = self.storage.pass_physical_dependencies(writer_index);
            if raw_dependencies.len() > RAW_COVERAGE_LINEAR_SCAN_LIMIT {
                return false;
            }

            if requires_reader_scan {
                let mut remaining_reader_edges = self.storage.resources[resource_index]
                    .consumer_edge_count()
                    .checked_sub(
                        self.storage
                            .pass_reads(writer_index)
                            .iter()
                            .filter(|read| read.index() as usize == resource_index)
                            .count(),
                    )
                    .expect("RDG writer read count exceeded resource consumer count");
                for reader_index in 0..self.storage.passes.len() {
                    if remaining_reader_edges == 0 {
                        break;
                    }
                    if reader_index == writer_index {
                        continue;
                    }
                    let reader_edge_count = self
                        .storage
                        .pass_reads(reader_index)
                        .iter()
                        .filter(|read| read.index() as usize == resource_index)
                        .count();
                    if reader_edge_count == 0 {
                        continue;
                    }
                    remaining_reader_edges = remaining_reader_edges
                        .checked_sub(reader_edge_count)
                        .expect("RDG pass reads exceeded resource consumer count");
                    if self.storage.passes[reader_index].reference_count > 0
                        && !raw_dependencies.contains(&reader_index)
                    {
                        return false;
                    }
                }
                debug_assert_eq!(remaining_reader_edges, 0);
            }

            let live_producer = self.storage.resources[resource_index]
                .producer
                .filter(|&producer| self.storage.passes[producer].reference_count > 0);
            if live_producer.is_some_and(|producer_index| {
                producer_index != writer_index && !raw_dependencies.contains(&producer_index)
            }) {
                return false;
            }
        }
        true
    }

    /// Rebuilds the live schedule dependencies with physical in-place hazards.
    ///
    /// Every logical version chain shares one physical allocation. Once DPE
    /// has selected the independently live passes, the first live successor
    /// writer must wait for all live readers (WAR) and the live producer (WAW)
    /// of each preceding version. Linear successor links ensure every logical
    /// read/producer contributes to at most one such boundary, keeping the
    /// fallback O(resources + reads + dependencies).
    fn rebuild_live_physical_dependencies(&mut self) {
        const NO_WRITER: usize = usize::MAX;

        if !self.storage.in_place_hazard_scan.is_required() {
            return;
        }

        if self.sparse_in_place_hazards_are_raw_covered() {
            #[cfg(test)]
            {
                self.storage.in_place_hazard_compile_path =
                    InPlaceHazardCompilePath::ReusedRawDependencies;
            }
            return;
        }

        let pass_count = self.storage.passes.len();
        let resource_count = self.storage.resources.len();

        // DPE has finished with its resource-sized external-root scratch, so
        // reuse that allocation here instead of growing the pass-sized
        // topological in-degree array to the (potentially much larger)
        // resource count. For each logical version, cache the first DPE-live
        // writer reachable through its linear in-place successor chain.
        // Descendants always have larger resource indices, so one reverse scan
        // is sufficient even when an intermediate replacement was culled or
        // has no producer.
        self.storage.compile_resource_scratch.clear();
        self.storage
            .compile_resource_scratch
            .resize(resource_count, NO_WRITER);
        for resource_index in (0..resource_count).rev() {
            let Some(successor_index) = self.storage.version_successor_index(resource_index) else {
                continue;
            };
            debug_assert!(
                successor_index > resource_index,
                "RDG version successor must be registered after its predecessor"
            );
            if self.resolve_alias_root(resource_index) != self.resolve_alias_root(successor_index) {
                // Pure-forwarding contraction may graft an unrelated source
                // onto an external destination root. Such a graft is physical
                // redirection, not an in-place successor boundary.
                continue;
            }
            let immediate_live_writer = self.storage.resources[successor_index]
                .producer
                .filter(|&producer| self.storage.passes[producer].reference_count > 0);
            self.storage.compile_resource_scratch[resource_index] = immediate_live_writer
                .unwrap_or(self.storage.compile_resource_scratch[successor_index]);
        }

        // Reuse reverse-CSR scratch to group physical prerequisites by their
        // successor writer. Duplicate logical reads are retained here and
        // deduplicated together with RAW edges when the final flat dependency
        // table is emitted below.
        self.storage.compile_reverse_offsets.clear();
        self.storage
            .compile_reverse_offsets
            .resize(pass_count + 1, 0);
        let mut has_uncovered_hazard = false;
        for reader_index in 0..pass_count {
            if self.storage.passes[reader_index].reference_count == 0 {
                continue;
            }
            let read_range = self.storage.passes[reader_index].logical_read_range.clone();
            for read_index in read_range {
                let resource_index = self.storage.logical_reads[read_index].index() as usize;
                let writer_index = self.storage.compile_resource_scratch[resource_index];
                if writer_index == NO_WRITER || writer_index == reader_index {
                    continue;
                }
                self.storage.compile_reverse_offsets[writer_index + 1] += 1;
                if !has_uncovered_hazard {
                    let raw_dependencies = self.storage.pass_physical_dependencies(writer_index);
                    has_uncovered_hazard = raw_dependencies.len() > RAW_COVERAGE_LINEAR_SCAN_LIMIT
                        || !raw_dependencies.contains(&reader_index);
                }
            }
        }
        for resource_index in 0..resource_count {
            let Some(producer_index) = self.storage.resources[resource_index]
                .producer
                .filter(|&producer| self.storage.passes[producer].reference_count > 0)
            else {
                continue;
            };
            let writer_index = self.storage.compile_resource_scratch[resource_index];
            if writer_index == NO_WRITER || writer_index == producer_index {
                continue;
            }
            self.storage.compile_reverse_offsets[writer_index + 1] += 1;
            if !has_uncovered_hazard {
                let raw_dependencies = self.storage.pass_physical_dependencies(writer_index);
                has_uncovered_hazard = raw_dependencies.len() > RAW_COVERAGE_LINEAR_SCAN_LIMIT
                    || !raw_dependencies.contains(&producer_index);
            }
        }

        // `physical_dependencies` still contains the deduplicated RAW table
        // built before DPE. A direct RAW prerequisite already imposes the exact
        // ordering requested by its WAR/WAW candidate, and the full rebuild
        // would deduplicate that candidate back out. Preserve the byte-for-byte
        // identical table and avoid a second candidate scan, hazard CSR build,
        // and complete RAW reconstruction when every live hazard is redundant.
        if !has_uncovered_hazard {
            #[cfg(test)]
            {
                self.storage.in_place_hazard_compile_path =
                    InPlaceHazardCompilePath::ReusedRawDependencies;
            }
            return;
        }

        #[cfg(test)]
        {
            self.storage.in_place_hazard_compile_path =
                InPlaceHazardCompilePath::RebuiltPhysicalDependencies;
        }

        for pass_index in 0..pass_count {
            self.storage.compile_reverse_offsets[pass_index + 1] +=
                self.storage.compile_reverse_offsets[pass_index];
        }
        let hazard_count = self.storage.compile_reverse_offsets[pass_count];
        self.storage.compile_reverse_edges.clear();
        self.storage
            .compile_reverse_edges
            .resize(hazard_count, usize::MAX);
        self.storage.compile_reverse_cursors.clear();
        self.storage
            .compile_reverse_cursors
            .extend_from_slice(&self.storage.compile_reverse_offsets[..pass_count]);

        for reader_index in 0..pass_count {
            if self.storage.passes[reader_index].reference_count == 0 {
                continue;
            }
            let read_range = self.storage.passes[reader_index].logical_read_range.clone();
            for read_index in read_range {
                let resource_index = self.storage.logical_reads[read_index].index() as usize;
                let writer_index = self.storage.compile_resource_scratch[resource_index];
                if writer_index == NO_WRITER || writer_index == reader_index {
                    continue;
                }
                let cursor = self.storage.compile_reverse_cursors[writer_index];
                self.storage.compile_reverse_edges[cursor] = reader_index;
                self.storage.compile_reverse_cursors[writer_index] += 1;
            }
        }
        for resource_index in 0..resource_count {
            let Some(producer_index) = self.storage.resources[resource_index]
                .producer
                .filter(|&producer| self.storage.passes[producer].reference_count > 0)
            else {
                continue;
            };
            let writer_index = self.storage.compile_resource_scratch[resource_index];
            if writer_index == NO_WRITER || writer_index == producer_index {
                continue;
            }
            let cursor = self.storage.compile_reverse_cursors[writer_index];
            self.storage.compile_reverse_edges[cursor] = producer_index;
            self.storage.compile_reverse_cursors[writer_index] += 1;
        }
        debug_assert!((0..pass_count).all(|pass_index| {
            self.storage.compile_reverse_cursors[pass_index]
                == self.storage.compile_reverse_offsets[pass_index + 1]
        }));

        self.storage.physical_dependencies.clear();
        for pass_index in 0..pass_count {
            let dependency_start = self.storage.physical_dependencies.len();
            self.storage.passes[pass_index].physical_dependency_range =
                dependency_start..dependency_start;
            let pass_is_live = self.storage.passes[pass_index].reference_count > 0;

            self.storage.physical_dependency_scratch.begin(pass_count);
            let read_range = self.storage.passes[pass_index].logical_read_range.clone();
            for read_index in read_range {
                let read = self.storage.logical_reads[read_index];
                let Some(producer_index) = self.storage.resources[read.index() as usize].producer
                else {
                    continue;
                };
                if producer_index >= pass_index {
                    continue;
                }
                debug_assert!(
                    !pass_is_live || self.storage.passes[producer_index].reference_count > 0
                );
                if self
                    .storage
                    .physical_dependency_scratch
                    .insert(producer_index)
                {
                    self.storage.physical_dependencies.push(producer_index);
                }
            }

            if pass_is_live {
                let hazard_start = self.storage.compile_reverse_offsets[pass_index];
                let hazard_end = self.storage.compile_reverse_offsets[pass_index + 1];
                for hazard_index in hazard_start..hazard_end {
                    let prerequisite = self.storage.compile_reverse_edges[hazard_index];
                    debug_assert!(self.storage.passes[prerequisite].reference_count > 0);
                    if self
                        .storage
                        .physical_dependency_scratch
                        .insert(prerequisite)
                    {
                        self.storage.physical_dependencies.push(prerequisite);
                    }
                }
            }
            self.storage.passes[pass_index]
                .physical_dependency_range
                .end = self.storage.physical_dependencies.len();
        }
    }

    /// A logical asset root is a lazy external input materialized after DPE.
    /// Derived SSA versions still require an earlier live producer. Catch a
    /// missing or late derived producer during topology compilation instead of
    /// allowing a resolver panic deep in prepare/execute.
    fn validate_live_asset_texture_dependencies(&self) {
        if !self.storage.asset_texture_imports.has_imports() {
            return;
        }
        for pass_idx in 0..self.storage.passes.len() {
            let pass = &self.storage.passes[pass_idx];
            if pass.reference_count == 0 {
                continue;
            }
            for write in &pass.writes {
                let write_idx = write.index() as usize;
                let root_idx = self.resolve_alias_root(write_idx);
                if self.storage.resources[root_idx]
                    .asset_texture_import_id()
                    .is_none()
                {
                    continue;
                }
                assert_ne!(
                    write_idx, root_idx,
                    "live pass '{}' cannot write a read-only Asset Texture import root",
                    pass.name
                );
                assert!(
                    self.storage
                        .pass_reads(pass_idx)
                        .iter()
                        .any(|read| { self.resolve_alias_root(read.index() as usize) == root_idx }),
                    "derived asset texture producer '{}' must read the lazy import chain it mutates",
                    pass.name
                );
            }
            for read in self.storage.pass_reads(pass_idx) {
                let read_idx = read.index() as usize;
                let root_idx = self.resolve_alias_root(read_idx);
                if self.storage.resources[root_idx]
                    .asset_texture_import_id()
                    .is_none()
                {
                    continue;
                }
                if read_idx == root_idx {
                    continue;
                }
                let producer = self.storage.resources[read_idx]
                    .producer
                    .unwrap_or_else(|| {
                        panic!(
                            "live pass '{}' reads derived asset texture '{}' without a producer",
                            pass.name, self.storage.resources[read_idx].name
                        )
                    });
                assert!(
                    producer < pass_idx && self.storage.passes[producer].reference_count > 0,
                    "derived asset texture producer '{}' must be registered before live consumer '{}'",
                    self.storage.passes[producer].name,
                    pass.name
                );
                assert!(
                    self.storage
                        .pass_reads(producer)
                        .iter()
                        .any(|read| { self.resolve_alias_root(read.index() as usize) == root_idx }),
                    "derived asset texture producer '{}' must read the lazy import chain it mutates",
                    self.storage.passes[producer].name
                );
            }
        }
    }

    /// Validate only suspicious RAW declarations after DPE has selected the
    /// executable graph. Dead optional branches may remain deliberately
    /// incomplete, while every live transient or derived logical version must
    /// be produced by an earlier pass.
    fn validate_live_resource_producers(&self) {
        for (consumer_index, consumer) in self.storage.passes.iter().enumerate() {
            if consumer.reference_count == 0 {
                continue;
            }
            for read in self.storage.pass_reads(consumer_index) {
                let resource = &self.storage.resources[read.index() as usize];
                let Some(producer_index) = resource.producer else {
                    assert!(
                        resource.is_producer_free_input_root(),
                        "live pass '{}' reads resource '{}' without a producer; only imported external, persistent, Asset Texture, or Scene Buffer roots may be read producer-free",
                        consumer.name,
                        resource.name
                    );
                    continue;
                };

                assert_ne!(
                    producer_index, consumer_index,
                    "live pass '{}' reads and writes resource '{}' as the same SSA version; use builder.mutate() for read-modify-write or builder.replace() for a full replacement",
                    consumer.name, resource.name
                );
                assert!(
                    producer_index < consumer_index,
                    "resource producer '{}' must be registered before live consumer '{}' for resource '{}'; register the producer first or create explicit SSA versions with builder.mutate()/replace()",
                    self.storage.passes[producer_index].name,
                    consumer.name,
                    resource.name
                );
                assert!(
                    self.storage.passes[producer_index].reference_count > 0,
                    "internal RDG DPE invariant failed: live consumer '{}' depends on culled producer '{}' for resource '{}'",
                    consumer.name,
                    self.storage.passes[producer_index].name,
                    resource.name
                );
            }
        }
    }

    fn cull_dead_passes(&mut self) {
        self.storage.compile_stack.clear();

        let res_count = self.storage.resources.len();

        self.storage.compile_resource_scratch.clear();
        self.storage.compile_resource_scratch.resize(res_count, 0);

        for i in 0..res_count {
            if self.storage.resources[i].is_external && self.storage.resources[i].is_output_root {
                let root_idx = self.resolve_alias_root(i);
                self.storage.compile_resource_scratch[root_idx] = i;
            }
        }

        for (i, pass) in self.storage.passes.iter_mut().enumerate() {
            pass.reference_count = 0;
            if pass.has_side_effect {
                self.storage.compile_stack.push(i);
                pass.reference_count += 1;
                continue;
            }
            for write_id in &pass.writes {
                let write_idx = write_id.index() as usize;
                let res = &self.storage.resources[write_idx];

                if res.is_external && res.is_output_root {
                    let root_idx = res.alias_of.map_or(write_idx, |id| id.index() as usize);

                    if write_idx == self.storage.compile_resource_scratch[root_idx] {
                        self.storage.compile_stack.push(i);
                        pass.reference_count += 1;
                        break;
                    }
                }
            }
        }

        while let Some(pass_idx) = self.storage.compile_stack.pop() {
            let num_deps = self.storage.pass_physical_dependencies(pass_idx).len();
            for dep_i in 0..num_deps {
                let dep_idx = self.storage.pass_physical_dependencies(pass_idx)[dep_i];
                if self.storage.passes[dep_idx].reference_count == 0 {
                    self.storage.compile_stack.push(dep_idx);
                }
                self.storage.passes[dep_idx].reference_count += 1;
            }
        }
    }

    /// Project backend-neutral submission liveness from the compiled queue,
    /// then synchronize the selected CPU-direct backend's private records.
    fn collect_live_scene_submission_demands(&mut self) {
        self.storage.draw_plans.reset_live_demands();
        if self.storage.scene_submissions.plan_count() == 0 {
            return;
        }
        self.storage.scene_submissions.reset_live();

        for queue_index in 0..self.storage.execution_queue.len() {
            let pass_index = self.storage.execution_queue[queue_index];
            let demand_range = self.storage.passes[pass_index]
                .scene_submission_demand_range
                .clone();
            for demand_index in demand_range {
                let id = self.storage.scene_submission_demands[demand_index];
                assert!(
                    self.storage.scene_submissions.validate_reserved(id),
                    "live pass '{}' retained a stale or foreign scene submission",
                    self.storage.passes[pass_index].name
                );
                self.storage.scene_submissions.mark_live(id);
                debug_assert!(self.storage.scene_submissions.is_live(id));
            }
        }

        let scene_submissions = &self.storage.scene_submissions;
        let draw_plans = &mut self.storage.draw_plans;
        for direct in scene_submissions.live_cpu_direct_plans() {
            draw_plans.mark_live(direct.draw_plan);
            debug_assert!(draw_plans.is_live(direct.draw_plan));
        }
    }

    /// Project the unique Group 0 demand from passes already selected by DPE.
    /// Demand metadata does not participate in rooting or dependency creation.
    fn collect_live_global_state_demand(&mut self) {
        let mut live_key = None;
        for &pass_index in &self.storage.execution_queue {
            let Some(key) = self.storage.passes[pass_index].global_state_demand else {
                continue;
            };
            match live_key {
                None => live_key = Some(key),
                Some(current) if current == key => {}
                Some(_) => panic!(
                    "DPE-live passes demanded different global state keys (latest pass '{}')",
                    self.storage.passes[pass_index].name
                ),
            }
        }
        self.storage
            .global_state_attempt
            .project_live_key(live_key, self.renderer_diagnostics.is_some());
    }

    fn topological_sort(&mut self) {
        let pass_count = self.storage.passes.len();

        self.storage.execution_queue.clear();
        self.storage.compile_in_degrees.clear();
        self.storage.compile_in_degrees.resize(pass_count, 0);
        self.storage.compile_ready_heap.clear();
        self.storage.compile_reverse_offsets.clear();
        self.storage
            .compile_reverse_offsets
            .resize(pass_count + 1, 0);
        self.storage.compile_reverse_edges.clear();
        self.storage.compile_reverse_cursors.clear();
        self.storage.compile_reverse_cursors.resize(pass_count, 0);

        // First CSR pass: count only edges whose consumer survived DPE.
        for consumer_index in 0..pass_count {
            if self.storage.passes[consumer_index].reference_count == 0 {
                continue;
            }
            let dependency_count = self
                .storage
                .pass_physical_dependencies(consumer_index)
                .len();
            self.storage.compile_in_degrees[consumer_index] = dependency_count;
            if dependency_count == 0 {
                self.storage.compile_ready_heap.push(ReadyNode {
                    priority: 0,
                    pass_idx: consumer_index,
                });
            }
            for dependency_index in 0..dependency_count {
                let producer_index =
                    self.storage.pass_physical_dependencies(consumer_index)[dependency_index];
                debug_assert!(self.storage.passes[producer_index].reference_count > 0);
                self.storage.compile_reverse_offsets[producer_index + 1] += 1;
            }
        }

        for producer_index in 0..pass_count {
            self.storage.compile_reverse_offsets[producer_index + 1] +=
                self.storage.compile_reverse_offsets[producer_index];
        }
        let reverse_edge_count = self.storage.compile_reverse_offsets[pass_count];
        self.storage
            .compile_reverse_edges
            .resize(reverse_edge_count, usize::MAX);
        self.storage
            .compile_reverse_cursors
            .copy_from_slice(&self.storage.compile_reverse_offsets[..pass_count]);

        // Second CSR pass: consumers are visited in registration order, so
        // every producer's adjacency slice preserves that deterministic order.
        for consumer_index in 0..pass_count {
            if self.storage.passes[consumer_index].reference_count == 0 {
                continue;
            }
            let dependency_count = self
                .storage
                .pass_physical_dependencies(consumer_index)
                .len();
            for dependency_index in 0..dependency_count {
                let producer_index =
                    self.storage.pass_physical_dependencies(consumer_index)[dependency_index];
                let cursor = self.storage.compile_reverse_cursors[producer_index];
                self.storage.compile_reverse_edges[cursor] = consumer_index;
                self.storage.compile_reverse_cursors[producer_index] += 1;
            }
        }
        debug_assert!((0..pass_count).all(|producer_index| {
            self.storage.compile_reverse_cursors[producer_index]
                == self.storage.compile_reverse_offsets[producer_index + 1]
        }));

        let mut sequence_counter = 0;

        while let Some(ReadyNode { pass_idx: node, .. }) = self.storage.compile_ready_heap.pop() {
            self.storage.execution_queue.push(node);
            sequence_counter += 1;

            let edge_start = self.storage.compile_reverse_offsets[node];
            let edge_end = self.storage.compile_reverse_offsets[node + 1];
            for edge_index in edge_start..edge_end {
                let downstream = self.storage.compile_reverse_edges[edge_index];
                self.storage.compile_in_degrees[downstream] -= 1;
                if self.storage.compile_in_degrees[downstream] == 0 {
                    let heuristic_score = sequence_counter;

                    self.storage.compile_ready_heap.push(ReadyNode {
                        priority: heuristic_score,
                        pass_idx: downstream,
                    });
                }
            }
        }

        let alive_count = self
            .storage
            .passes
            .iter()
            .filter(|p| p.reference_count > 0)
            .count();
        assert_eq!(
            self.storage.execution_queue.len(),
            alive_count,
            "Render Graph Detected Circular Dependency!"
        );

        #[cfg(debug_assertions)]
        self.debug_print_topology_changes();
    }

    fn compute_resource_lifetimes(&mut self) {
        for res in &mut self.storage.resources {
            res.first_use = usize::MAX;
            res.last_use = 0;
        }

        for (timeline_index, &pass_idx) in self.storage.execution_queue.iter().enumerate() {
            let read_count = self.storage.pass_reads(pass_idx).len();
            for read_index in 0..read_count {
                let id = self.storage.pass_reads(pass_idx)[read_index];
                let res = &mut self.storage.resources[id.index() as usize];
                res.first_use = res.first_use.min(timeline_index);
                res.last_use = res.last_use.max(timeline_index);
            }

            let pass = &self.storage.passes[pass_idx];
            for &id in &pass.writes {
                let res = &mut self.storage.resources[id.index() as usize];
                res.first_use = res.first_use.min(timeline_index);
                res.last_use = res.last_use.max(timeline_index);
            }
            for &id in &pass.creates {
                let res = &mut self.storage.resources[id.index() as usize];
                res.first_use = res.first_use.min(timeline_index);
                res.last_use = res.last_use.max(timeline_index);
            }
        }
    }

    /// Unifies alias lifetimes while compilation is still CPU-only.
    ///
    /// Root lifetimes encompass every SSA alias, and the unified interval is
    /// then copied back so execute-time load/store deduction observes one
    /// coherent physical lifetime.
    fn compute_alias_group_lifetimes(&mut self) {
        for i in 0..self.storage.resources.len() {
            if self.storage.resources[i].alias_of.is_some() {
                let root_idx = self.resolve_alias_root(i);
                let alias_first = self.storage.resources[i].first_use;
                let alias_last = self.storage.resources[i].last_use;
                self.storage.resources[root_idx].first_use =
                    self.storage.resources[root_idx].first_use.min(alias_first);
                self.storage.resources[root_idx].last_use =
                    self.storage.resources[root_idx].last_use.max(alias_last);
            }
        }

        let mut previous_first_use = 0;
        let mut saw_transient_root = false;
        let mut placement_ordered = true;
        for i in 0..self.storage.resources.len() {
            if self.storage.resources[i].alias_of.is_some() {
                let root_idx = self.resolve_alias_root(i);
                self.storage.resources[i].first_use = self.storage.resources[root_idx].first_use;
                self.storage.resources[i].last_use = self.storage.resources[root_idx].last_use;
            }

            let resource = &self.storage.resources[i];
            if resource.is_external
                || resource.first_use == usize::MAX
                || resource.alias_of.is_some()
            {
                continue;
            }

            if saw_transient_root && resource.first_use < previous_first_use {
                placement_ordered = false;
            }
            previous_first_use = resource.first_use;
            saw_transient_root = true;
        }
        self.storage.transient_root_placement_ordered = placement_ordered;
    }

    /// Allocates physical GPU resources for live transient roots and shares
    /// each allocation with its precompiled alias group.
    fn allocate_physical_resources(&mut self, pool: &mut TransientPool, device: &Device) {
        pool.begin_frame();

        if self.storage.transient_root_placement_ordered {
            for resource in &mut self.storage.resources {
                if resource.is_external
                    || resource.first_use == usize::MAX
                    || resource.alias_of.is_some()
                {
                    continue;
                }
                Self::allocate_transient_root(resource, pool, device);
            }
        } else {
            // The pool records one monotonically advancing `active_until` per
            // allocation. Feed it roots chronologically when declaration and
            // execution order diverge, otherwise a late interval seen first
            // can conservatively block reuse by every earlier interval.
            let resource_count = self.storage.resources.len();
            let timeline_count = self.storage.execution_queue.len();
            debug_assert!(self.storage.compile_in_degrees.len() >= timeline_count);
            debug_assert_eq!(self.storage.compile_resource_scratch.len(), resource_count);
            self.storage.compile_in_degrees[..timeline_count].fill(usize::MAX);
            self.storage.compile_resource_scratch.fill(usize::MAX);

            // Prepending in reverse resource order keeps registration order as
            // the deterministic tie-break for roots with the same first use.
            for resource_index in (0..resource_count).rev() {
                let resource = &self.storage.resources[resource_index];
                if resource.is_external
                    || resource.first_use == usize::MAX
                    || resource.alias_of.is_some()
                {
                    continue;
                }
                debug_assert!(resource.first_use < timeline_count);
                let bucket_head = self.storage.compile_in_degrees[resource.first_use];
                self.storage.compile_resource_scratch[resource_index] = bucket_head;
                self.storage.compile_in_degrees[resource.first_use] = resource_index;
            }

            for timeline_index in 0..timeline_count {
                let mut resource_index = self.storage.compile_in_degrees[timeline_index];
                while resource_index != usize::MAX {
                    let next = self.storage.compile_resource_scratch[resource_index];
                    Self::allocate_transient_root(
                        &mut self.storage.resources[resource_index],
                        pool,
                        device,
                    );
                    resource_index = next;
                }
            }
        }

        for i in 0..self.storage.resources.len() {
            if self.storage.resources[i].alias_of.is_some() {
                let root_idx = self.resolve_alias_root(i);
                self.storage.resources[i].physical_index =
                    self.storage.resources[root_idx].physical_index;
            }
        }
    }

    #[inline]
    fn allocate_transient_root(
        resource: &mut ResourceRecord,
        pool: &mut TransientPool,
        device: &Device,
    ) {
        debug_assert!(!resource.is_external);
        debug_assert_ne!(resource.first_use, usize::MAX);
        debug_assert!(resource.alias_of.is_none());
        resource.physical_index = Some(match resource.kind {
            ResourceKind::Texture { desc, .. } => {
                pool.acquire(device, &desc, resource.first_use, resource.last_use)
            }
            ResourceKind::Buffer { desc, .. } => {
                pool.acquire_buffer(device, &desc, resource.first_use, resource.last_use)
            }
        });
    }

    #[cfg(debug_assertions)]
    fn debug_print_topology_changes(&mut self) {
        let topology_unchanged = self.storage.execution_queue.len()
            == self.storage.prev_execution_names.len()
            && self
                .storage
                .execution_queue
                .iter()
                .zip(&self.storage.prev_execution_names)
                .all(|(&pass_idx, &previous_name)| {
                    self.storage.passes[pass_idx].name == previous_name
                });
        if topology_unchanged {
            return;
        }

        let execution_queue = &self.storage.execution_queue;
        let passes = &self.storage.passes;
        self.storage.prev_execution_names.clear();
        self.storage
            .prev_execution_names
            .extend(execution_queue.iter().map(|&idx| passes[idx].name));

        if log::log_enabled!(log::Level::Info) {
            log::info!(
                "🌈 RDG Topology Changed! New Execution Order ({} passes): {:?}",
                self.storage.prev_execution_names.len(),
                self.storage.prev_execution_names
            );
            let dump = self.dump_mermaid();
            log::info!("\n🌈 RDG Compact Topology Mermaid Dump:\n{dump}");
        }
    }

    /// Dumps the current Render Graph topology as a Mermaid flowchart.
    ///
    /// When the `rdg_inspector` feature is enabled, passes that share the
    /// same [`GraphBuilderContext::with_group`](crate::graph::composer::GraphBuilderContext::with_group)
    /// scope are wrapped in Mermaid `subgraph` blocks for high-level
    /// readability. Without the feature
    /// the output is a flat graph (still fully functional for debugging).
    #[must_use]
    pub fn dump_mermaid(&self) -> String {
        self.storage.dump_mermaid()
    }

    /// Notify every DPE-live pass after all graph-owned submitted state has
    /// been published.
    ///
    /// On unwind-capable builds, the traversal enters one unwind boundary at a
    /// time. If a public pass hook panics, its index was already advanced, so
    /// the traversal re-enters after that pass and gives every remaining live
    /// hook exactly one opportunity to complete. The first payload is retained
    /// for the caller to resume only after its outer post-submit work is
    /// finished. Panic-abort builds invoke hooks directly.
    fn run_after_submit_hooks(&mut self) -> Option<DeferredAfterSubmitPanic> {
        #[cfg(panic = "abort")]
        {
            for &pass_idx in &self.storage.execution_queue {
                // SAFETY: The graph still owns the live FrameArena and visits
                // each DPE-live pass sequentially after submission.
                unsafe { self.storage.passes[pass_idx].get_pass_mut() }.after_submit();
            }
            return None;
        }

        #[cfg(panic = "unwind")]
        {
            let mut next_hook = 0;
            let mut current_pass_name = "<unknown>";
            let mut first_panic = None;
            let mut panic_count = 0usize;

            while next_hook < self.storage.execution_queue.len() {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    while next_hook < self.storage.execution_queue.len() {
                        let pass_idx = self.storage.execution_queue[next_hook];
                        // Advance before invoking public code so an unwind cannot
                        // replay a partially-mutated hook.
                        next_hook += 1;
                        current_pass_name = self.storage.passes[pass_idx].name;
                        // SAFETY: The graph still owns the live FrameArena and
                        // visits each DPE-live pass sequentially after submission.
                        unsafe { self.storage.passes[pass_idx].get_pass_mut() }.after_submit();
                    }
                }));
                let Err(payload) = result else {
                    break;
                };
                panic_count += 1;
                if first_panic.is_none() {
                    first_panic = Some((payload, current_pass_name));
                } else {
                    // A user panic payload may itself panic from Drop. Forgetting
                    // secondary payloads keeps complete-forward traversal intact;
                    // the first payload remains the authoritative unwind.
                    std::mem::forget(payload);
                }
            }

            first_panic.map(|(payload, first_pass_name)| DeferredAfterSubmitPanic {
                payload,
                panic_count,
                first_pass_name,
            })
        }
    }

    /// Dumps the exact, unaggregated pass/resource topology.
    #[must_use]
    pub fn dump_mermaid_full(&self) -> String {
        self.storage.dump_mermaid_full()
    }

    /// Dumps the topology using the requested detail level.
    #[must_use]
    pub fn dump_mermaid_with_mode(&self, mode: MermaidDumpMode) -> String {
        self.storage.dump_mermaid_with_mode(mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ResourceManager;
    use crate::core::gpu::snapshot_asset_texture;
    use crate::graph::RdgAttemptOutcome;
    #[cfg(feature = "rdg_inspector")]
    use crate::graph::composer::GraphBuilderContext;
    use crate::graph::core::context::{ExecuteContext, logical_buffer_copy_is_valid};
    use crate::graph::core::persistent::{CacheKey, PersistentTextureSpec};
    use crate::graph::core::types::ResourceClass;
    use crate::settings::{RendererInitConfig, RendererSettings};
    use crate::test_support::SharedTestContext as WgpuContext;
    use myth_assets::AssetServer;
    use myth_resources::image::{Image, ImageDimension, PixelFormat};
    use myth_resources::texture::Texture;

    #[cfg(feature = "rdg_inspector")]
    fn dummy_config() -> FrameConfig {
        FrameConfig {
            width: 1920,
            height: 1080,
            depth_format: wgpu::TextureFormat::Depth32Float,
            msaa_samples: 1,
            surface_format: wgpu::TextureFormat::Bgra8UnormSrgb,
            hdr_format: wgpu::TextureFormat::Rgba16Float,
        }
    }

    fn dummy_desc() -> TextureDesc {
        TextureDesc::new_2d(
            1,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
    }

    #[test]
    fn renderer_owned_graph_rejects_public_topology_compile_before_mutation() {
        let diagnostics = RdgDiagnosticsRecorder::default();
        diagnostics.start_renderer_attempt(1);
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph =
            RenderGraph::from_started_renderer_attempt(&mut storage, &arena, &diagnostics);
        graph.add_pass("Renderer_Owned_Root", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            graph.compile_topology();
        }));

        assert!(
            result.is_err(),
            "public compilation must not cross FrameComposer's topology barrier"
        );
        assert_eq!(
            graph.storage.compile_phase,
            GraphCompilePhase::Building,
            "rejection must happen before any compile-time mutation"
        );
        assert_eq!(
            diagnostics
                .current()
                .expect("renderer diagnostics attempt disappeared")
                .phase(),
            RdgFramePhase::BuildGraph,
            "rejection must not advance renderer diagnostics"
        );
        assert!(
            graph.storage.execution_queue.is_empty(),
            "rejection must not leave a partial execution queue"
        );

        graph.add_pass("Renderer_Owned_After_Rejection", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology_for_composer();
        assert_eq!(
            graph.storage.compile_phase,
            GraphCompilePhase::TopologyCompiled
        );
        assert_eq!(graph.storage.execution_queue.len(), 2);
    }

    #[test]
    fn standalone_graph_retains_public_topology_compile_authority() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        graph.add_pass("Standalone_Root", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(
            graph.storage.compile_phase,
            GraphCompilePhase::TopologyCompiled
        );
        assert_eq!(graph.storage.execution_queue.len(), 1);
    }

    fn materialize_non_overlapping_texture_roots(
        device: &wgpu::Device,
        desc: TextureDesc,
    ) -> (usize, usize) {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut pool = TransientPool::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);

        let first = graph.add_pass("First_Texture_Producer", |builder| {
            let texture = builder.create_texture("First_Texture", desc);
            (MockExec, texture)
        });
        let ordering = graph.add_pass("First_Texture_Consumer", |builder| {
            builder.read_texture(first);
            let ordering = builder.create_buffer(
                "Independent_Texture_Order",
                BufferDesc::new(4, wgpu::BufferUsages::STORAGE),
            );
            (MockExec, ordering)
        });
        let second = graph.add_pass("Second_Texture_Producer", |builder| {
            builder.read_buffer(ordering);
            let texture = builder.create_texture("Second_Texture", desc);
            (MockExec, texture)
        });
        graph.add_pass("Second_Texture_Consumer", |builder| {
            builder.read_texture(second);
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile(&mut pool, device);
        assert!(
            graph.storage.transient_root_placement_ordered,
            "chronological resource declarations should retain the direct placement path"
        );
        let first_record = &graph.storage.resources[first.index() as usize];
        let second_record = &graph.storage.resources[second.index() as usize];
        assert!(
            first_record.last_use < second_record.first_use,
            "the allocator regression fixture requires disjoint compiled lifetimes"
        );
        (
            first_record
                .physical_index
                .expect("first live transient texture was not materialized"),
            second_record
                .physical_index
                .expect("second live transient texture was not materialized"),
        )
    }

    #[test]
    fn graph_materialization_isolates_independent_copy_dst_texture_roots() {
        let Ok(wgpu) = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            4,
            4,
            None,
        )) else {
            return;
        };
        let copy_dst_desc = TextureDesc::new_2d(
            4,
            4,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let gpu_only_desc = TextureDesc::new_2d(
            4,
            4,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        );

        let (first_upload, second_upload) =
            materialize_non_overlapping_texture_roots(&wgpu.device, copy_dst_desc);
        assert_ne!(
            first_upload, second_upload,
            "independent prepare-upload destinations must not share one physical texture"
        );

        let (first_gpu_only, second_gpu_only) =
            materialize_non_overlapping_texture_roots(&wgpu.device, gpu_only_desc);
        assert_eq!(
            first_gpu_only, second_gpu_only,
            "non-COPY_DST roots must retain opportunistic timeline aliasing"
        );
    }

    #[test]
    fn topology_marks_reverse_registered_transient_roots_for_ordered_placement() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let late = graph.register_texture("Late_Transient", dummy_desc(), false);
        let middle = graph.register_texture("Middle_Transient", dummy_desc(), false);
        let early = graph.register_texture("Early_Transient", dummy_desc(), false);

        for (pass_name, texture) in [
            ("Early_Transient_Pass", early),
            ("Middle_Transient_Pass", middle),
            ("Late_Transient_Pass", late),
        ] {
            graph.add_pass(pass_name, |builder| {
                builder.write_texture(texture);
                builder.mark_side_effect();
                (MockExec, ())
            });
        }

        graph.compile_topology();
        assert_eq!(
            [early, middle, late].map(|id| graph.storage.resources[id.index() as usize].first_use),
            [0, 1, 2]
        );
        assert!(
            !graph.storage.transient_root_placement_ordered,
            "reverse registration must select chronological placement even without a GPU"
        );
    }

    #[test]
    fn graph_materialization_orders_inverted_transient_roots_by_first_use() {
        let Ok(wgpu) = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            4,
            4,
            None,
        )) else {
            return;
        };
        let gpu_texture_desc = TextureDesc::new_2d(
            4,
            4,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let upload_texture_desc = TextureDesc::new_2d(
            4,
            4,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let gpu_buffer_desc = BufferDesc::new(256, wgpu::BufferUsages::STORAGE);
        let upload_buffer_desc = BufferDesc::new(
            256,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut pool = TransientPool::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);

        // Register the roots in the opposite order from the independent passes
        // that will use them. The old registration-order materializer retained
        // three physical objects for each GPU-only descriptor in this shape.
        let late = (
            graph.register_texture("Late_Gpu_Texture", gpu_texture_desc, false),
            graph.register_buffer("Late_Gpu_Buffer", gpu_buffer_desc, false),
            graph.register_texture("Late_Upload_Texture", upload_texture_desc, false),
            graph.register_buffer("Late_Upload_Buffer", upload_buffer_desc, false),
        );
        let middle = (
            graph.register_texture("Middle_Gpu_Texture", gpu_texture_desc, false),
            graph.register_buffer("Middle_Gpu_Buffer", gpu_buffer_desc, false),
            graph.register_texture("Middle_Upload_Texture", upload_texture_desc, false),
            graph.register_buffer("Middle_Upload_Buffer", upload_buffer_desc, false),
        );
        let early = (
            graph.register_texture("Early_Gpu_Texture", gpu_texture_desc, false),
            graph.register_buffer("Early_Gpu_Buffer", gpu_buffer_desc, false),
            graph.register_texture("Early_Upload_Texture", upload_texture_desc, false),
            graph.register_buffer("Early_Upload_Buffer", upload_buffer_desc, false),
        );

        for (pass_name, roots) in [
            ("Early_Independent_Roots", early),
            ("Middle_Independent_Roots", middle),
            ("Late_Independent_Roots", late),
        ] {
            graph.add_pass(pass_name, |builder| {
                builder.write_texture(roots.0);
                builder.write_buffer(roots.1);
                builder.write_texture(roots.2);
                builder.write_buffer(roots.3);
                builder.mark_side_effect();
                (MockExec, ())
            });
        }
        let early_alias = graph.add_pass("Early_Gpu_Texture_Alias", |builder| {
            let alias = builder.mutate_texture(early.0, "Early_Gpu_Texture_v1");
            builder.mark_side_effect();
            (MockExec, alias)
        });

        graph.compile(&mut pool, &wgpu.device);
        assert!(
            !graph.storage.transient_root_placement_ordered,
            "the fixture must exercise the first-use bucket placement path"
        );
        assert_eq!(
            [early.0, middle.0, late.0]
                .map(|id| graph.storage.resources[id.index() as usize].first_use),
            [0, 2, 3]
        );

        let gpu_texture_indices = [early.0, middle.0, late.0].map(|id| {
            graph.storage.resources[id.index() as usize]
                .physical_index
                .expect("live GPU-only texture was not materialized")
        });
        let gpu_buffer_indices = [early.1, middle.1, late.1].map(|id| {
            graph.storage.resources[id.index() as usize]
                .physical_index
                .expect("live GPU-only buffer was not materialized")
        });
        assert!(
            gpu_texture_indices
                .windows(2)
                .all(|pair| pair[0] == pair[1]),
            "disjoint GPU-only textures should converge on one physical allocation"
        );
        assert!(
            gpu_buffer_indices.windows(2).all(|pair| pair[0] == pair[1]),
            "disjoint GPU-only buffers should converge on one physical allocation"
        );
        assert_eq!(
            graph.storage.resources[early_alias.index() as usize].physical_index,
            Some(gpu_texture_indices[0]),
            "the inverted placement path must propagate a root allocation to its SSA aliases"
        );

        let upload_texture_indices = [early.2, middle.2, late.2].map(|id| {
            graph.storage.resources[id.index() as usize]
                .physical_index
                .expect("live upload texture was not materialized")
        });
        let upload_buffer_indices = [early.3, middle.3, late.3].map(|id| {
            graph.storage.resources[id.index() as usize]
                .physical_index
                .expect("live upload buffer was not materialized")
        });
        assert!(
            upload_texture_indices[0] != upload_texture_indices[1]
                && upload_texture_indices[0] != upload_texture_indices[2]
                && upload_texture_indices[1] != upload_texture_indices[2],
            "independent COPY_DST textures must remain isolated within the frame"
        );
        assert!(
            upload_buffer_indices[0] != upload_buffer_indices[1]
                && upload_buffer_indices[0] != upload_buffer_indices[2]
                && upload_buffer_indices[1] != upload_buffer_indices[2],
            "independent COPY_DST buffers must remain isolated within the frame"
        );
    }

    #[test]
    fn explicit_copy_dst_ssa_aliases_remain_one_physical_texture() {
        let Ok(wgpu) = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            4,
            4,
            None,
        )) else {
            return;
        };
        let desc = TextureDesc::new_2d(
            4,
            4,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
        );
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut pool = TransientPool::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);

        let root = graph.add_pass("SSA_Texture_Producer", |builder| {
            let texture = builder.create_texture("SSA_Texture_v0", desc);
            (MockExec, texture)
        });
        let alias = graph.add_pass("SSA_Texture_Mutation", |builder| {
            let alias = builder.mutate_texture(root, "SSA_Texture_v1");
            (MockExec, alias)
        });
        graph.add_pass("SSA_Texture_Consumer", |builder| {
            builder.read_texture(alias);
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile(&mut pool, &wgpu.device);
        let root_physical = graph.storage.resources[root.index() as usize]
            .physical_index
            .expect("live SSA root texture was not materialized");
        let alias_physical = graph.storage.resources[alias.index() as usize]
            .physical_index
            .expect("live SSA alias texture was not materialized");
        assert_eq!(
            root_physical, alias_physical,
            "explicit in-place SSA versions are one intentional alias group"
        );
    }

    fn empty_persistent_buffer_commit_group(
        attempt: PersistentBufferAttemptIdentity,
    ) -> PersistentBufferCommitGroup {
        PersistentBufferCommitGroup {
            members: SmallVec::new(),
            attempt,
            prepared_upload: None,
            encoded_coverage: AtomicU8::new(0),
            submission_issued: AtomicBool::new(false),
        }
    }

    fn assert_panics_with(expected: &str, action: impl FnOnce()) {
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(action))
            .expect_err("operation must reject the invalid contract");
        let message = if let Some(message) = panic.downcast_ref::<String>() {
            message.as_str()
        } else if let Some(message) = panic.downcast_ref::<&str>() {
            message
        } else {
            "<non-string panic>"
        };
        assert!(
            message.contains(expected),
            "panic `{message}` did not contain expected reason `{expected}`"
        );
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn graph_owned_shared_state_drops_on_completed_abandoned_and_unwinding_attempts() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct DropProbe {
            drops: Arc<AtomicUsize>,
            value: usize,
        }

        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();

        {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let probe_id = graph.stage_owned_shared_state(DropProbe {
                drops: Arc::clone(&drops),
                value: 7,
            });
            let probe = graph.resolve_owned_shared_state(probe_id);
            assert_eq!(probe.value, 7);
            graph.finish();
        }
        assert_eq!(drops.load(Ordering::Relaxed), 1);
        assert!(storage.frame_drop_owners.is_empty());

        {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let probe_id = graph.stage_owned_shared_state(DropProbe {
                drops: Arc::clone(&drops),
                value: 11,
            });
            let probe = graph.resolve_owned_shared_state(probe_id);
            assert_eq!(probe.value, 11);
        }
        assert_eq!(drops.load(Ordering::Relaxed), 2);
        assert!(storage.frame_drop_owners.is_empty());

        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let _ = graph.stage_owned_shared_state(DropProbe {
                drops: Arc::clone(&drops),
                value: 13,
            });
            panic!("owned state unwind probe");
        }));
        assert!(unwind.is_err());
        assert_eq!(drops.load(Ordering::Relaxed), 3);
        assert!(storage.frame_drop_owners.is_empty());

        let stale = {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            graph.stage_owned_shared_state(17_u32)
        };
        {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let current = graph.stage_owned_shared_state(23_u32);
            assert_eq!(*graph.resolve_owned_shared_state(current), 23);
            assert_panics_with("does not belong to this graph attempt", || {
                let _ = graph.resolve_owned_shared_state(stale);
            });
        }
    }

    #[test]
    fn persistent_buffer_transaction_owns_staging_and_rejects_stale_ids() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        let mut storage = GraphStorage::new();
        let first_attempt = allocate_persistent_buffer_attempt_identity();
        let first = PersistentBufferCommitGroupId {
            attempt: first_attempt,
            index: 0,
        };
        storage
            .persistent_buffer_commit_groups
            .push(empty_persistent_buffer_commit_group(first_attempt));
        let staging = wgpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persistent Buffer transaction staging test"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        PersistentBufferUploadPreparer::new(&mut storage.persistent_buffer_commit_groups)
            .stage_buffer(first, staging, PersistentBufferWriteCoverage::Full);

        let tracker = PersistentBufferCommitTracker::new(
            storage.persistent_buffer_attempt_identity(),
            &storage.persistent_buffer_commit_groups,
        );
        assert_eq!(tracker.resolve_staging(first).size(), 16);
        tracker.mark_encoded_with_coverage(first, PersistentBufferWriteCoverage::Full);
        assert_eq!(
            PersistentBufferCommitGroup::preflight_write_coverage(
                PersistentBufferWriteCoverage::Full as u8,
                true,
            ),
            Ok(())
        );

        let mut delta_group = vec![empty_persistent_buffer_commit_group(first_attempt)];
        let delta_staging = wgpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persistent Buffer delta staging test"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        PersistentBufferUploadPreparer::new(&mut delta_group).stage_buffer(
            first,
            delta_staging,
            PersistentBufferWriteCoverage::Delta,
        );
        let delta_tracker = PersistentBufferCommitTracker::new(Some(first_attempt), &delta_group);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                delta_tracker
                    .mark_encoded_with_coverage(first, PersistentBufferWriteCoverage::Full);
            }))
            .is_err(),
            "execute coverage must agree with the staged upload"
        );
        delta_tracker.mark_encoded_with_coverage(first, PersistentBufferWriteCoverage::Delta);
        assert_eq!(
            PersistentBufferCommitGroup::preflight_write_coverage(
                PersistentBufferWriteCoverage::Delta as u8,
                true,
            ),
            Err(PersistentBufferCommitFailure::FullInitializationRequired)
        );
        assert_eq!(
            PersistentBufferCommitGroup::preflight_write_coverage(
                PersistentBufferWriteCoverage::Delta as u8,
                false,
            ),
            Ok(())
        );

        let foreign = PersistentBufferCommitGroupId {
            attempt: allocate_persistent_buffer_attempt_identity(),
            index: 0,
        };
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tracker.resolve_staging(foreign)
            }))
            .is_err(),
            "foreign commit-group IDs must fail closed"
        );
        let out_of_range = PersistentBufferCommitGroupId {
            attempt: first_attempt,
            index: 1,
        };
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tracker.resolve_staging(out_of_range)
            }))
            .is_err(),
            "out-of-range commit-group IDs must fail closed"
        );

        storage.release_frame_owners();
        assert!(storage.persistent_buffer_commit_groups.is_empty());
        storage.clear();

        let next_attempt = allocate_persistent_buffer_attempt_identity();
        storage
            .persistent_buffer_commit_groups
            .push(empty_persistent_buffer_commit_group(next_attempt));
        let next_tracker = PersistentBufferCommitTracker::new(
            storage.persistent_buffer_attempt_identity(),
            &storage.persistent_buffer_commit_groups,
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                next_tracker.resolve_staging(first)
            }))
            .is_err(),
            "a released attempt ID must not alias a reused group index"
        );

        // Duplicate staging is part of the same attempt-ownership contract;
        // keep its precise failure reason alongside the stale-ID matrix.
        let attempt = allocate_persistent_buffer_attempt_identity();
        let id = PersistentBufferCommitGroupId { attempt, index: 0 };
        let mut groups = vec![empty_persistent_buffer_commit_group(attempt)];
        let first = wgpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("first upload"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let duplicate = wgpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("duplicate upload"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        assert_panics_with("staged more than one upload", || {
            let mut preparer = PersistentBufferUploadPreparer::new(&mut groups);
            preparer.stage_buffer(id, first, PersistentBufferWriteCoverage::Full);
            preparer.stage_buffer(id, duplicate, PersistentBufferWriteCoverage::Full);
        });
    }

    #[test]
    fn retained_capacity_categories_partition_the_total_and_keep_mipmaps_out_of_topology() {
        let mut storage = GraphStorage::new();
        let before = storage.retained_capacity_stats();
        storage.mipmap_batches.reserve(16 * 1024);
        let after = storage.retained_capacity_stats();

        assert_eq!(
            after.estimated_retained_bytes(),
            after
                .estimated_topology_bytes()
                .saturating_add(after.estimated_compile_scratch_bytes())
                .saturating_add(after.estimated_attempt_store_bytes())
        );
        assert_eq!(
            after.estimated_topology_bytes(),
            before.estimated_topology_bytes(),
            "attempt-owned mipmap slots must not be reported as topology"
        );
        assert!(
            after.estimated_attempt_store_bytes() > before.estimated_attempt_store_bytes(),
            "attempt-owned mipmap capacity must be visible in the attempt-store ledger"
        );
    }

    #[test]
    fn successful_owner_release_boundaries_are_idempotent_across_the_next_clear() {
        let assets = AssetServer::new();
        let image = assets.images.add(Image::new(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![255; 4]),
        ));
        let texture = assets
            .textures
            .add(Texture::new_2d(Some("early prepare owner"), image));
        let mut storage = GraphStorage::new();
        storage.asset_texture_plans.request(texture);
        storage.asset_texture_plans.capture_requested(&assets);

        storage.release_prepare_owners();
        assert_eq!(
            storage.frame_owner_release_phase,
            FrameOwnerReleasePhase::PrepareReleased
        );
        assert!(storage.asset_texture_plans.is_empty());

        let before_full_release = storage.prepared_bind_groups.attempt_token();
        storage.release_frame_owners();
        let after_full_release = storage.prepared_bind_groups.attempt_token();
        assert_ne!(after_full_release, before_full_release);
        assert_eq!(
            storage.frame_owner_release_phase,
            FrameOwnerReleasePhase::FrameReleased
        );

        storage.release_frame_owners();
        assert_eq!(
            storage.prepared_bind_groups.attempt_token(),
            after_full_release,
            "the Drop fallback must not advance an already-released attempt twice"
        );

        storage.clear();
        assert_eq!(
            storage.prepared_bind_groups.attempt_token(),
            after_full_release,
            "the next maintenance boundary must reuse the token established by Drop"
        );
        assert_eq!(
            storage.frame_owner_release_phase,
            FrameOwnerReleasePhase::Active
        );

        storage.release_frame_owners();
        assert_ne!(
            storage.prepared_bind_groups.attempt_token(),
            after_full_release,
            "the newly opened attempt still needs its own terminal release"
        );
    }

    #[test]
    fn cold_capacity_hysteresis_schedules_but_does_not_trim_inside_an_attempt() {
        let mut storage = GraphStorage::new();
        storage.capacity_governor = CapacityGovernor::new(crate::graph::capacity::CapacityPolicy {
            minimum_family_bytes: 100,
            cold_numerator: 1,
            cold_denominator: 4,
            cold_attempts: 3,
            minimum_recoverable_bytes: 40,
            cooldown_attempts: 2,
        });
        storage.compile_reverse_edges.reserve(16 * 1024);
        let capacity_before = storage.compile_reverse_edges.capacity();

        for _ in 0..3 {
            storage.finish_retained_capacity_sample();
        }

        assert!(storage.retained_capacity_stats().trim_pending());
        assert_eq!(storage.compile_reverse_edges.capacity(), capacity_before);

        storage.clear();

        assert!(storage.compile_reverse_edges.capacity() < capacity_before);
        assert_eq!(storage.retained_capacity_stats().trim_count(), 1);
    }

    #[test]
    fn release_frame_owners_clears_interned_draw_plan_resources() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        let buffer = wgpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("draw-plan intern test"),
            size: 16,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let layout = wgpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("draw-plan intern test"),
                entries: &[],
            });
        let bind_group = wgpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("draw-plan intern test"),
            layout: &layout,
            entries: &[],
        });
        let tracked_layout = Tracked::new(layout.clone());

        let mut storage = GraphStorage::new();
        storage
            .scene_pipeline_prepare
            .intern_shadow_layout(&tracked_layout);
        assert!(!storage.scene_pipeline_prepare.is_empty());
        let buffer_slot = storage.draw_plans.intern_buffer(&buffer, 41);
        let duplicate_buffer_slot = storage.draw_plans.intern_buffer(&buffer, 41);
        let bind_group_slot = storage.draw_plans.intern_bind_group(&bind_group, 73);
        let duplicate_bind_group_slot = storage.draw_plans.intern_bind_group(&bind_group, 73);
        assert_eq!(buffer_slot, duplicate_buffer_slot);
        assert_eq!(bind_group_slot, duplicate_bind_group_slot);
        assert_eq!(storage.draw_plans.buffer_owner_count(), 1);
        assert_eq!(storage.draw_plans.bind_group_owner_count(), 1);

        storage.prepared_draws.begin_sources(1, 1);
        let frame_source = crate::graph::frame::FrameSourceId::from_index(0);
        let prepared_source =
            storage
                .prepared_draws
                .insert_source(crate::graph::frame::PreparedDrawSource {
                    frame_source,
                    extracted_source: crate::graph::frame::ExtractedSourceId::from_index(7),
                    geometry: crate::graph::asset_frame::GeometryFrameId::from_index(0),
                    material: crate::graph::material_plan::MaterialFrameId::from_index(0),
                    object_interface: crate::graph::asset_frame::ObjectInterfaceId::from_index(0),
                    material_bind_group: bind_group_slot,
                    object_bind_group: (bind_group_slot, 0),
                    commits_deformation_history: false,
                });
        assert_eq!(prepared_source.index(), 0);
        assert!(storage.prepared_draws.source(prepared_source).is_some());
        assert_eq!(
            storage.prepared_draws.prepared_source_id(frame_source),
            Some(prepared_source),
            "a frame ID must occupy one dense prepared slot"
        );

        let plan = storage.draw_plans.reserve_plan(DrawPlanKey::Opaque);
        storage.draw_plans.mark_live(plan);
        let start = storage.draw_plans.begin_finalize(plan);
        storage.draw_plans.push_command(
            crate::graph::frame::DrawCommand {
                frame_source,
                transparent_merge_depth: 0.,
                sort_key: 0,
                pipeline_id: crate::pipeline::RenderPipelineId(0),
                vertex_buffer_range: 0..0,
                index_buffer: None,
                index_first: 0,
                bind_group_1: Some(bind_group_slot),
                bind_group_2: (bind_group_slot, 0),
                stencil_reference: None,
                vertex_range: 0..3,
                instance_range: 0..1,
            },
            &[crate::graph::frame::DrawVertexBufferBinding {
                buffer: buffer_slot,
                offset: 0,
                size: 16,
            }],
        );
        storage.draw_plans.finish_finalize(plan, start);
        assert_eq!(storage.draw_plans.resolve_plan(plan).unwrap().len(), 1);

        drop(buffer);
        drop(bind_group);
        drop(tracked_layout);
        drop(layout);
        assert_eq!(
            storage.draw_plans.resolver().buffer(buffer_slot).size(),
            16,
            "the frame store must own the exact physical buffer through execute"
        );
        let _ = storage.draw_plans.resolver().bind_group(bind_group_slot);
        storage.release_frame_owners();
        assert!(storage.scene_pipeline_prepare.is_empty());
        assert!(storage.scene_source_prepare.is_empty());
        assert!(storage.prepared_draws.source(prepared_source).is_none());
        assert!(
            storage
                .prepared_draws
                .prepared_source_id(frame_source)
                .is_none()
        );
        assert!(storage.material_plans.is_empty());
        // clear() resets the one-shot initialization barrier for a new graph
        // attempt while retaining capacity.
        storage.prepared_draws.begin_sources(1, 1);
        assert!(storage.draw_plans.is_empty());
        assert!(storage.global_state_attempt.prepared.is_empty());
        assert!(storage.draw_plans.resolve_plan(plan).is_none());
    }

    #[test]
    fn all_dead_graph_records_compiled_zero_and_survives_topology_clear() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();

        {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            graph.add_pass("Dead", |_builder| (MockExec, ()));
            graph.compile_topology();

            let current = graph.diagnostics();
            assert_eq!(current.declared_passes(), 1);
            assert_eq!(current.live_passes(), Some(0));
            graph.finish();
        }

        let submitted = storage.latest_diagnostics().unwrap();
        assert_eq!(
            submitted.outcome(),
            RdgAttemptOutcome::CompletedWithoutSubmission
        );
        assert!(!submitted.queue_submitted());
        assert_eq!(submitted.live_passes(), Some(0));
        assert_eq!(submitted.prepared_passes(), 0);
        assert_eq!(submitted.executed_passes(), 0);

        storage.clear();
        storage.clear();
        assert_eq!(storage.latest_diagnostics(), Some(submitted));
    }

    #[test]
    fn late_external_texture_is_bound_only_after_logical_compilation() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        let view = Tracked::with_id(
            wgpu.headless_texture
                .as_ref()
                .expect("headless target missing")
                .create_view(&wgpu::TextureViewDescriptor::default()),
            41,
        );
        let desc = TextureDesc::new_2d(
            8,
            8,
            wgpu.surface_view_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut pool = TransientPool::new();

        {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let output = graph.import_late_external_texture("Late_Output", desc);
            assert!(graph.storage.resources[output.index() as usize].is_unbound_external_texture());

            graph.compile_topology();
            assert_eq!(graph.diagnostics().live_passes(), Some(0));
            assert!(
                graph.storage.resources[output.index() as usize]
                    .external_texture_ptr()
                    .is_none()
            );

            // SAFETY: `view` is declared outside this graph scope and outlives it.
            unsafe { graph.bind_late_external_texture(output, &view) };
            assert_eq!(
                graph.storage.resources[output.index() as usize].external_texture_ptr(),
                Some(std::ptr::from_ref(&view))
            );
            graph.materialize_transient_resources(&mut pool, &wgpu.device);
            graph.finish();
        }

        assert_eq!(
            storage.latest_diagnostics().unwrap().outcome(),
            RdgAttemptOutcome::CompletedWithoutSubmission
        );
    }

    #[test]
    fn pass_setup_panic_does_not_count_a_placeholder_as_declared() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            graph.add_pass("Panicking_Setup", |_builder| -> (MockExec, ()) {
                panic!("intentional setup failure")
            });
        }));
        assert!(result.is_err());

        let abandoned = storage.latest_diagnostics().unwrap();
        assert_eq!(abandoned.outcome(), RdgAttemptOutcome::Abandoned);
        assert_eq!(abandoned.declared_passes(), 0);
        assert_eq!(abandoned.live_passes(), None);
        assert!(abandoned.panicked());
        assert_eq!(storage.retained_capacity_stats().observed_attempts(), 1);
    }

    #[test]
    fn second_setup_panic_rolls_back_only_its_read_tail() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut graph = begin_test_frame(&mut storage, &arena);
            let first_input = graph.register_texture("First_Input", dummy_desc(), false);
            let second_input = graph.register_texture("Second_Input", dummy_desc(), false);
            graph.add_pass("Completed_First", |builder| {
                builder.read_texture(first_input);
                builder.mark_side_effect();
                (MockExec, ())
            });
            graph.add_pass("Panicking_Second", |builder| -> (MockExec, ()) {
                builder.read_texture(second_input);
                panic!("intentional second setup failure")
            });
        }));
        assert!(result.is_err());

        assert_eq!(
            storage.pass_reads(0),
            &[ErasedResourceNodeId::from_parts(
                storage.resource_attempt(),
                0,
            )],
            "completed pass prefix must survive later setup unwind"
        );
        assert!(storage.pass_reads(1).is_empty());
        assert_eq!(storage.logical_reads.len(), 1);
        assert_eq!(storage.resource_consumers(0).collect::<Vec<_>>(), [0]);
        assert_eq!(storage.resources[0].consumer_edge_count(), 1);
        assert_eq!(storage.resources[1].consumer_edge_count(), 0);
    }

    fn dummy_asset_snapshot() -> AssetTextureSnapshot {
        AssetTextureSnapshot {
            texture_handle: myth_assets::TextureHandle::system_reserved(7),
            image_handle: myth_assets::ImageHandle::default(),
            texture_version: 3,
            texture_identity: 33,
            image_version: 5,
            image_identity: 55,
            logical_version: 0xA55E_7001,
            extent: wgpu::Extent3d {
                width: 8,
                height: 4,
                depth_or_array_layers: 1,
            },
            format: wgpu::TextureFormat::Rgba8Unorm,
            dimension: wgpu::TextureDimension::D2,
            view_dimension: wgpu::TextureViewDimension::D2,
            mip_count: 4,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            generate_mipmaps: true,
        }
    }

    // ─── Shared Mock Pass Type ───────────────────────────────────────

    struct MockExec;
    impl PassNode<'_> for MockExec {
        fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}
    }

    #[test]
    fn foreign_same_index_id_fails_before_pass_topology_mutation() {
        let first_arena = FrameArena::new();
        let mut first_storage = GraphStorage::new();
        let foreign = {
            let mut graph = RenderGraph::new(&mut first_storage, &first_arena);
            graph.register_texture("Foreign", dummy_desc(), false)
        };

        let second_arena = FrameArena::new();
        let mut second_storage = GraphStorage::new();
        let mut graph = RenderGraph::new(&mut second_storage, &second_arena);
        let current = graph.register_texture("Current", dummy_desc(), false);
        assert_eq!(foreign.index(), current.index());

        graph.add_pass("Atomic_Foreign_Validation", |builder| {
            assert_panics_with("stale or foreign", || {
                builder.read_texture(foreign);
            });
            assert_panics_with("stale or foreign", || {
                builder.write_texture(foreign);
            });
            (MockExec, ())
        });

        assert!(graph.storage.pass_reads(0).is_empty());
        assert!(graph.storage.passes[0].writes.is_empty());
        let current_record = &graph.storage.resources[current.index() as usize];
        assert_eq!(current_record.consumer_edge_count(), 0);
        assert!(current_record.producer.is_none());
    }

    #[test]
    fn same_storage_next_attempt_rejects_stale_descriptor_and_alias_atomically() {
        let arena = FrameArena::new();
        let mut storage = GraphStorage::new();
        let stale = {
            let mut graph = RenderGraph::new(&mut storage, &arena);
            graph.register_texture("Previous_Attempt", dummy_desc(), false)
        };

        let mut graph = RenderGraph::new(&mut storage, &arena);
        let current = graph.register_texture("Current_Attempt", dummy_desc(), false);
        assert_eq!(stale.index(), current.index());

        assert_panics_with("stale or foreign", || {
            let _ = graph.texture_desc(stale);
        });
        let resource_count = graph.storage.resources.len();
        assert_panics_with("stale or foreign", || {
            graph.create_alias(stale, "Must_Not_Be_Created");
        });
        assert_eq!(graph.storage.resources.len(), resource_count);
        assert_eq!(
            graph.storage.resources[current.index() as usize].ssa_version(),
            0
        );
    }

    #[test]
    fn scene_submission_demands_follow_dpe_and_deduplicate_shared_consumers() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let dead_texture = graph.register_texture("Dead_Draw_Texture", dummy_desc(), false);
        graph.add_pass("Dead_Texture_Producer", |builder| {
            builder.write_texture(dead_texture);
            (MockExec, ())
        });
        let shared_texture = graph.register_texture("Shared_Draw_Texture", dummy_desc(), false);
        graph.add_pass("Shared_Texture_Producer", |builder| {
            builder.write_texture(shared_texture);
            (MockExec, ())
        });
        graph.set_scene_submission_texture_dependencies(
            SceneSubmissionKey::Transparent,
            [dead_texture],
        );
        graph.set_scene_submission_texture_dependencies(
            SceneSubmissionKey::Opaque,
            [shared_texture, shared_texture],
        );

        let dead = graph.reserve_scene_submission(SceneSubmissionKey::Transparent);
        let shared = graph.reserve_scene_submission(SceneSubmissionKey::Opaque);
        let second = graph.reserve_scene_submission(SceneSubmissionKey::Prepass {
            unjittered: false,
            needs_normal: true,
            needs_feature_id: false,
            needs_velocity: true,
        });

        graph.add_pass("Dead_Draw_Consumer", |builder| {
            builder.demand_scene_submission(dead);
            (MockExec, ())
        });
        graph.add_pass("Live_Shared_Consumer", |builder| {
            builder.demand_scene_submission(shared);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Live_Two_Plan_Consumer", |builder| {
            builder.demand_scene_submission(shared);
            builder.demand_scene_submission(second);
            builder.demand_scene_submission(second);
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_eq!(graph.storage.pass_scene_submission_demands(4).len(), 2);
        assert_eq!(
            graph.storage.pass_reads(4),
            &[shared_texture.erase()],
            "repeated demands and Prepass/Opaque sharing must add one physical read"
        );
        graph.compile_topology();

        assert_eq!(graph.storage.passes[0].reference_count, 0);
        assert!(!graph.storage.scene_submission_is_live(dead));
        assert!(graph.storage.scene_submission_is_live(shared));
        assert!(graph.storage.scene_submission_is_live(second));
        assert_eq!(
            graph
                .storage
                .scene_submissions
                .backend_counts()
                .live_cpu_direct,
            2
        );
        let live: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&index| graph.storage.passes[index].name)
            .collect();
        assert_eq!(
            live,
            [
                "Shared_Texture_Producer",
                "Live_Shared_Consumer",
                "Live_Two_Plan_Consumer"
            ]
        );
    }

    #[test]
    fn repeated_scene_submission_demand_is_canonical_and_projects_cpu_direct_live() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let dependency = graph.add_pass("Submission_Texture_Producer", |builder| {
            let texture = builder.create_texture("Submission_Texture", dummy_desc());
            (MockExec, texture)
        });
        graph.set_scene_submission_texture_dependencies(SceneSubmissionKey::Opaque, [dependency]);
        let submission = graph.reserve_scene_submission(SceneSubmissionKey::Opaque);
        let pass_index = graph.storage.passes.len();

        graph.add_pass("Repeated_Submission_Consumer", |builder| {
            builder.demand_scene_submission(submission);
            builder.demand_scene_submission(submission);
            builder.demand_scene_submission(submission);
            assert_eq!(builder.graph.storage.scene_submission_raw_demands.len(), 3);
            assert!(
                builder
                    .graph
                    .storage
                    .pass_reads(builder.pass_index)
                    .is_empty(),
                "submission dependencies must be finalized only after setup"
            );
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_eq!(
            graph.storage.pass_scene_submission_demands(pass_index),
            &[submission]
        );
        assert_eq!(graph.storage.pass_reads(pass_index), &[dependency.erase()]);
        assert_eq!(
            graph
                .storage
                .resource_consumers(dependency.index() as usize)
                .collect::<Vec<_>>(),
            &[pass_index]
        );

        graph.compile_topology();
        assert!(graph.storage.scene_submissions.is_live(submission));
        assert_eq!(
            graph
                .storage
                .scene_submissions
                .backend_counts()
                .live_cpu_direct,
            1,
            "the CpuDirect adapter must synchronize live submission state"
        );
    }

    #[test]
    fn gpu_indirect_dependencies_preserve_first_occurrence_order() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let buffer_a = graph.register_buffer(
            "Submission_Buffer_A",
            BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
            false,
        );
        let shared = graph.register_buffer(
            "Submission_Shared",
            BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
            false,
        );
        let args_a = graph.register_buffer(
            "Submission_Args_A",
            BufferDesc::new(
                64,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
            ),
            false,
        );
        let buffer_b = graph.register_buffer(
            "Submission_Buffer_B",
            BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
            false,
        );
        let args_b = graph.register_buffer(
            "Submission_Args_B",
            BufferDesc::new(
                64,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
            ),
            false,
        );

        let first_submission = graph.reserve_gpu_indirect_scene_submission(
            GpuIndirectPlanDescriptor::new(SceneSubmissionKey::Opaque, buffer_a, shared, args_a),
        );
        let second_submission =
            graph.reserve_gpu_indirect_scene_submission(GpuIndirectPlanDescriptor::new(
                SceneSubmissionKey::Transparent,
                buffer_b,
                shared,
                args_b,
            ));
        let pass_index = graph.storage.passes.len();

        graph.add_pass("Mixed_Submission_Consumer", |builder| {
            builder.demand_scene_submission(second_submission);
            builder.demand_scene_submission(first_submission);
            builder.demand_scene_submission(second_submission);
            (MockExec, ())
        });

        assert_eq!(
            graph.storage.pass_scene_submission_demands(pass_index),
            &[second_submission, first_submission]
        );
        assert_eq!(
            graph.storage.pass_reads(pass_index),
            &[
                buffer_b.erase(),
                shared.erase(),
                args_b.erase(),
                buffer_a.erase(),
                args_a.erase(),
            ],
            "draw-visible GPU-indirect buffers must share one ordered dedup domain"
        );
    }

    #[test]
    fn gpu_indirect_descriptor_validation_reports_precise_failures() {
        assert_panics_with("out-of-bounds resource-node ID", || {
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let visible = graph.register_buffer(
                "Submission_Visible",
                BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                false,
            );
            let arguments = graph.register_buffer(
                "Submission_Arguments",
                BufferDesc::new(
                    64,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                ),
                false,
            );
            graph.reserve_gpu_indirect_scene_submission(GpuIndirectPlanDescriptor::new(
                SceneSubmissionKey::Opaque,
                BufferNodeId::from_erased(ErasedResourceNodeId::from_parts(
                    graph.storage.resource_attempt(),
                    99,
                )),
                visible,
                arguments,
            ));
        });

        assert_panics_with("wrong class", || {
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let texture = graph.register_texture("Not_A_Buffer", dummy_desc(), false);
            let visible = graph.register_buffer(
                "Submission_Visible",
                BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                false,
            );
            let arguments = graph.register_buffer(
                "Submission_Arguments",
                BufferDesc::new(
                    64,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                ),
                false,
            );
            graph.reserve_gpu_indirect_scene_submission(GpuIndirectPlanDescriptor::new(
                SceneSubmissionKey::Opaque,
                BufferNodeId::from_erased(texture.erase()),
                visible,
                arguments,
            ));
        });

        for (size, usage, expected) in [
            (
                GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
                wgpu::BufferUsages::STORAGE,
                "GPU-indirect argument buffer must include INDIRECT usage",
            ),
            (
                GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE - 1,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                "must hold the complete indexed indirect argument window",
            ),
        ] {
            assert_panics_with(expected, || {
                let mut storage = GraphStorage::new();
                let arena = FrameArena::new();
                let mut graph = begin_test_frame(&mut storage, &arena);
                let candidate = graph.register_buffer(
                    "Submission_Candidate",
                    BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                    false,
                );
                let visible = graph.register_buffer(
                    "Submission_Visible",
                    BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                    false,
                );
                let arguments = graph.register_buffer(
                    "Submission_Arguments",
                    BufferDesc::new(size, usage),
                    false,
                );
                graph.reserve_gpu_indirect_scene_submission(GpuIndirectPlanDescriptor::new(
                    SceneSubmissionKey::Opaque,
                    candidate,
                    visible,
                    arguments,
                ));
            });
        }
    }

    #[test]
    fn gpu_multi_bin_reservations_reject_invalid_windows_precisely() {
        assert_panics_with(
            "must hold the complete indexed indirect argument window",
            || {
                let mut storage = GraphStorage::new();
                let arena = FrameArena::new();
                let mut graph = begin_test_frame(&mut storage, &arena);
                let table = graph.register_buffer(
                    "Multi_Instance_Table",
                    BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                    false,
                );
                let active = graph.register_buffer(
                    "Multi_Active_Batches",
                    BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                    false,
                );
                let visible = graph.register_buffer(
                    "Multi_Visible",
                    BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                    false,
                );
                // The first record fits; the second record's final byte does not.
                let arguments = graph.register_buffer(
                    "Multi_Arguments",
                    BufferDesc::new(
                        2 * GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE - 1,
                        wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::INDIRECT
                            | wgpu::BufferUsages::COPY_DST,
                    ),
                    false,
                );
                graph.reserve_gpu_scene_multi_bin_submission(
                    SceneSubmissionKey::Opaque,
                    FrameSourceId::from_index(0),
                    table,
                    active,
                    visible,
                    arguments,
                    0,
                    0,
                    2 * GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
                );
            },
        );

        assert_panics_with("conflicting descriptor", || {
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let table = graph.register_buffer(
                "Conflict_Table",
                BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                false,
            );
            let visible = graph.register_buffer(
                "Conflict_Visible",
                BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                false,
            );
            let arguments = graph.register_buffer(
                "Conflict_Arguments",
                BufferDesc::new(
                    64,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                ),
                false,
            );
            let reserve = |graph: &mut RenderGraph<'_>, span| {
                graph.reserve_gpu_scene_multi_bin_submission(
                    SceneSubmissionKey::Opaque,
                    FrameSourceId::from_index(0),
                    table,
                    table,
                    visible,
                    arguments,
                    0,
                    0,
                    span,
                )
            };
            reserve(&mut graph, GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE);
            reserve(
                &mut graph,
                2 * GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
            );
        });
    }

    #[test]
    fn gpu_multi_bin_shadow_inherits_the_canonical_opaque_texture_union() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let texture = graph.register_texture("Opaque_Texture", dummy_desc(), false);
        graph.set_scene_submission_texture_dependencies(SceneSubmissionKey::Opaque, [texture]);
        let table = graph.register_buffer(
            "Inherited_Table",
            BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
            false,
        );
        let active = graph.register_buffer(
            "Inherited_Active",
            BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
            false,
        );
        let visible = graph.register_buffer(
            "Inherited_Visible",
            BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
            false,
        );
        let arguments = graph.register_buffer(
            "Inherited_Arguments",
            BufferDesc::new(
                2 * GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
            ),
            false,
        );

        let submission = graph.reserve_gpu_scene_multi_bin_submission(
            SceneSubmissionKey::Shadow {
                light_id: 7,
                layer_index: 2,
            },
            FrameSourceId::from_index(0),
            table,
            active,
            visible,
            arguments,
            GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
            0,
            2 * GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
        );

        assert_eq!(
            graph.storage.scene_submissions.dependencies(submission),
            Some(
                &[
                    table.erase(),
                    visible.erase(),
                    arguments.erase(),
                    texture.erase(),
                ][..]
            )
        );
    }

    #[test]
    fn all_dead_scene_submission_demand_does_not_root_or_mark_backends_live() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let dependency = graph.add_pass("Dead_Submission_Producer", |builder| {
            let texture = builder.create_texture("Dead_Submission_Texture", dummy_desc());
            (MockExec, texture)
        });
        graph.set_scene_submission_texture_dependencies(SceneSubmissionKey::Opaque, [dependency]);
        let submission = graph.reserve_scene_submission(SceneSubmissionKey::Opaque);
        let indirect_dependency = graph.add_pass("Dead_Indirect_Args_Producer", |builder| {
            let buffer = builder.create_buffer(
                "Dead_Indirect_Args",
                BufferDesc::new(
                    GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                ),
            );
            (MockExec, buffer)
        });
        let indirect = graph.reserve_gpu_indirect_scene_submission(GpuIndirectPlanDescriptor::new(
            SceneSubmissionKey::Transparent,
            indirect_dependency,
            indirect_dependency,
            indirect_dependency,
        ));
        graph.add_pass("Dead_Submission_Consumer", |builder| {
            builder.demand_scene_submission(submission);
            builder.demand_scene_submission(indirect);
            (MockExec, ())
        });

        graph.compile_topology();

        assert!(graph.storage.execution_queue.is_empty());
        assert!(!graph.storage.scene_submissions.is_live(submission));
        assert!(!graph.storage.scene_submissions.is_live(indirect));
        assert!(!graph.storage.scene_submissions.has_live_gpu_plan());
        let counts = graph.storage.scene_submissions.backend_counts();
        assert_eq!(counts.reserved_cpu_direct, 1);
        assert_eq!(counts.reserved_gpu_indirect, 1);
        assert_eq!(counts.live_cpu_direct, 0);
        assert_eq!(counts.live_gpu_indirect, 0);
        assert_eq!(graph.storage.draw_plans.live_keys().count(), 0);
    }

    #[test]
    fn hybrid_submission_projects_both_backends_only_when_dpe_live() {
        for live in [false, true] {
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let texture = graph.add_pass("Hybrid_Texture", |builder| {
                let texture = builder.create_texture("Hybrid_Texture_Out", dummy_desc());
                (MockExec, texture)
            });
            graph.set_scene_submission_texture_dependencies(SceneSubmissionKey::Opaque, [texture]);
            let instances = graph.add_pass("Hybrid_Instances", |builder| {
                let buffer = builder.create_buffer(
                    "Hybrid_Instance_Buffer",
                    BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                );
                (MockExec, buffer)
            });
            let (visible, arguments) = graph.add_pass("Hybrid_Cull", |builder| {
                builder.read_buffer(instances);
                let visible = builder.create_buffer(
                    "Hybrid_Visible",
                    BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
                );
                let arguments = builder.create_buffer(
                    "Hybrid_Arguments",
                    BufferDesc::new(
                        GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
                        wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::INDIRECT
                            | wgpu::BufferUsages::COPY_DST,
                    ),
                );
                (MockExec, (visible, arguments))
            });
            let hybrid = graph.reserve_hybrid_gpu_scene_multi_bin_submission(
                SceneSubmissionKey::Opaque,
                FrameSourceId::from_index(0),
                instances,
                instances,
                visible,
                arguments,
                0,
                0,
                GpuIndirectPlanDescriptor::INDEXED_ARGUMENT_SIZE,
            );
            let consumer = graph.storage.passes.len();
            graph.add_pass("Hybrid_Consumer", |builder| {
                builder.demand_scene_submission(hybrid);
                if live {
                    builder.mark_side_effect();
                }
                (MockExec, ())
            });

            assert_eq!(
                graph.storage.pass_reads(consumer),
                &[
                    instances.erase(),
                    visible.erase(),
                    arguments.erase(),
                    texture.erase(),
                ],
                "hybrid dependencies must be the same DPE unit for live={live}"
            );
            graph.compile_topology();

            assert_eq!(graph.storage.scene_submissions.is_live(hybrid), live);
            assert_eq!(graph.storage.scene_submissions.has_live_gpu_plan(), live);
            assert_eq!(
                graph
                    .storage
                    .scene_submissions
                    .live_cpu_direct_plans()
                    .count(),
                usize::from(live)
            );
            assert_eq!(
                graph
                    .storage
                    .scene_submissions
                    .live_gpu_indirect_plans()
                    .count(),
                usize::from(live)
            );
            assert_eq!(
                graph.storage.draw_plans.live_keys().collect::<Vec<_>>(),
                if live {
                    vec![DrawPlanKey::Opaque]
                } else {
                    Vec::new()
                }
            );
            assert_eq!(graph.storage.execution_queue.is_empty(), !live);
            let counts = graph.storage.scene_submissions.backend_counts();
            assert_eq!(counts.reserved_hybrid, 1);
            assert_eq!(counts.live_hybrid, u32::from(live));
            assert_eq!(counts.live_cpu_direct, 0);
            assert_eq!(counts.live_gpu_indirect, 0);
        }
    }

    #[test]
    fn gpu_indirect_buffers_are_ordinary_ordered_dpe_dependencies() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let make_buffer = |graph: &mut RenderGraph<'_>, pass_name, resource_name, usage| {
            graph.add_pass(pass_name, |builder| {
                let buffer = builder.create_buffer(resource_name, BufferDesc::new(64, usage));
                (MockExec, buffer)
            })
        };
        let candidates = make_buffer(
            &mut graph,
            "Indirect_Candidate_Producer",
            "Indirect_Candidates",
            wgpu::BufferUsages::STORAGE,
        );
        let (visible, args) = graph.add_pass("Indirect_Cull", |builder| {
            builder.read_buffer(candidates);
            let visible = builder.create_buffer(
                "Indirect_Visible",
                BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
            );
            let args = builder.create_buffer(
                "Indirect_Args",
                BufferDesc::new(
                    64,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                ),
            );
            (MockExec, (visible, args))
        });
        let submission = graph.reserve_gpu_indirect_scene_submission(
            GpuIndirectPlanDescriptor::new(SceneSubmissionKey::Opaque, candidates, visible, args),
        );
        let consumer_index = graph.storage.passes.len();
        graph.add_pass("Indirect_Submission_Consumer", |builder| {
            builder.demand_scene_submission(submission);
            builder.demand_scene_submission(submission);
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_eq!(
            graph.storage.pass_reads(consumer_index),
            &[candidates.erase(), visible.erase(), args.erase()]
        );
        graph.compile_topology();

        assert!(graph.storage.scene_submissions.is_live(submission));
        assert!(graph.storage.scene_submissions.has_live_gpu_plan());
        let counts = graph.storage.scene_submissions.backend_counts();
        assert_eq!(counts.live_cpu_direct, 0);
        assert_eq!(counts.live_gpu_indirect, 1);
        let live = graph
            .storage
            .scene_submissions
            .live_gpu_indirect_plans()
            .next()
            .expect("live GPU-indirect projection missing");
        assert_eq!(live.submission, submission);
        assert!(
            graph
                .storage
                .scene_submissions
                .resolve_stream(submission, &graph.storage.draw_plans)
                .is_none(),
            "M7.0 must fail closed until a GPU-indirect execute resolver exists"
        );
        let execution_names = graph
            .storage
            .execution_queue
            .iter()
            .map(|&index| graph.storage.passes[index].name)
            .collect::<Vec<_>>();
        assert_eq!(
            execution_names,
            [
                "Indirect_Candidate_Producer",
                "Indirect_Cull",
                "Indirect_Submission_Consumer",
            ]
        );
    }

    #[test]
    #[should_panic(expected = "stale or foreign scene-submission plan")]
    fn foreign_scene_submission_demand_is_rejected_during_setup() {
        let mut first_storage = GraphStorage::new();
        let first_arena = FrameArena::new();
        let mut first_graph = begin_test_frame(&mut first_storage, &first_arena);
        let foreign = first_graph.reserve_scene_submission(SceneSubmissionKey::Opaque);

        let mut second_storage = GraphStorage::new();
        let second_arena = FrameArena::new();
        let mut second_graph = begin_test_frame(&mut second_storage, &second_arena);
        second_graph.add_pass("Foreign_Submission_Consumer", |builder| {
            builder.demand_scene_submission(foreign);
            (MockExec, ())
        });
    }

    #[test]
    #[should_panic(expected = "stale or foreign scene-submission plan")]
    fn stale_scene_submission_demand_is_rejected_after_attempt_release() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let stale = {
            let mut graph = begin_test_frame(&mut storage, &arena);
            graph.reserve_scene_submission(SceneSubmissionKey::Opaque)
        };

        let mut graph = begin_test_frame(&mut storage, &arena);
        graph.add_pass("Stale_Submission_Consumer", |builder| {
            builder.demand_scene_submission(stale);
            (MockExec, ())
        });
    }

    #[test]
    #[should_panic(
        expected = "scene-submission texture dependencies must be registered before reservation"
    )]
    fn scene_submission_texture_dependencies_reject_late_registration() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let submission = graph.reserve_scene_submission(SceneSubmissionKey::Opaque);
        graph.add_pass("Consumer", |builder| {
            builder.demand_scene_submission(submission);
            (MockExec, ())
        });
        let texture = graph.register_texture("Late_Texture", dummy_desc(), false);
        graph.set_scene_submission_texture_dependencies(SceneSubmissionKey::Opaque, [texture]);
    }

    #[test]
    fn compile_panic_partial_physical_tail_is_cleared_by_next_attempt() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let first = graph.add_pass("Panic_Producer_A", |builder| {
            let output = builder.create_texture("Panic_A", dummy_desc());
            (MockExec, output)
        });
        let second = graph.add_pass("Panic_Producer_B", |builder| {
            let output = builder.create_texture("Panic_B", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("Panic_Consumer", |builder| {
            builder.read_texture(first);
            builder.read_texture(second);
            builder.mark_side_effect();
            (MockExec, ())
        });
        let second_read = graph.storage.passes[2].logical_read_range.start + 1;
        graph.storage.logical_reads[second_read] = ErasedResourceNodeId::from_parts(
            graph.storage.resource_attempt(),
            ErasedResourceNodeId::MAX_INDEX,
        );

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            graph.compile_topology();
        }));
        assert!(result.is_err());
        drop(graph);

        assert_eq!(storage.pass_physical_dependencies(2), &[0]);
        let retained_capacity = storage.physical_dependencies.capacity();

        let mut graph = begin_test_frame(&mut storage, &arena);
        assert!(graph.storage.physical_dependencies.is_empty());
        assert_eq!(
            graph.storage.physical_dependencies.capacity(),
            retained_capacity
        );
        let output = graph.add_pass("Recovered_Producer", |builder| {
            let output = builder.create_texture("Recovered_Output", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("Recovered_Consumer", |builder| {
            builder.read_texture(output);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology();
        assert_eq!(graph.storage.pass_physical_dependencies(1), &[0]);
        assert_eq!(graph.storage.passes[1].physical_dependency_range, 0..1);
    }

    #[test]
    fn large_scene_submission_texture_sets_use_deduplicated_physical_edges() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let mut textures = Vec::new();
        for _ in 0..24 {
            let texture = graph.register_texture("Draw_Texture", dummy_desc(), false);
            graph.add_pass("Draw_Texture_Producer", |builder| {
                builder.write_texture(texture);
                (MockExec, ())
            });
            textures.push(texture);
        }
        graph.set_scene_submission_texture_dependencies(
            SceneSubmissionKey::Opaque,
            textures.iter().chain(&textures).copied(),
        );
        let submission = graph.reserve_scene_submission(SceneSubmissionKey::Opaque);
        let consumer = graph.storage.passes.len();
        graph.add_pass("Large_Draw_Consumer", |builder| {
            builder.demand_scene_submission(submission);
            builder.demand_scene_submission(submission);
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_eq!(graph.storage.pass_reads(consumer).len(), textures.len());
        graph.compile_topology();
        let expected_producers: Vec<_> = (0..textures.len()).collect();
        assert_eq!(
            graph.storage.pass_physical_dependencies(consumer),
            expected_producers,
            ">16 fan-in must remain linear and preserve first producer order"
        );
        assert_eq!(graph.storage.execution_queue.len(), textures.len() + 1);
    }

    #[test]
    fn physical_dependencies_deduplicate_in_first_read_producer_order() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let a = graph.add_pass("Producer_A", |builder| {
            let output = builder.create_texture("A", dummy_desc());
            (MockExec, output)
        });
        let b = graph.add_pass("Producer_B", |builder| {
            let output = builder.create_texture("B", dummy_desc());
            (MockExec, output)
        });
        let c = graph.add_pass("Producer_C", |builder| {
            let output = builder.create_texture("C", dummy_desc());
            (MockExec, output)
        });
        let consumer = graph.storage.passes.len();
        graph.add_pass("Ordered_Consumer", |builder| {
            builder.read_texture(b);
            builder.read_texture(a);
            builder.read_texture(b);
            builder.read_texture(c);
            builder.read_texture(a);
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(
            graph.storage.pass_physical_dependencies(consumer),
            &[1, 0, 2]
        );
        for producer in 0..3 {
            assert_eq!(
                graph.storage.compiled_reverse_consumers(producer),
                &[consumer]
            );
        }
    }

    #[test]
    fn csr_topology_preserves_diamond_and_independent_ready_order() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let a = graph.add_pass("Diamond_A", |builder| {
            let output = builder.create_texture("Diamond_A_Output", dummy_desc());
            (MockExec, output)
        });
        let b = graph.add_pass("Diamond_B", |builder| {
            builder.read_texture(a);
            let output = builder.create_texture("Diamond_B_Output", dummy_desc());
            (MockExec, output)
        });
        let c = graph.add_pass("Diamond_C", |builder| {
            builder.read_texture(a);
            let output = builder.create_texture("Diamond_C_Output", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("Diamond_D", |builder| {
            builder.read_texture(b);
            builder.read_texture(c);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Independent", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(graph.storage.compiled_reverse_consumers(0), &[1, 2]);
        assert_eq!(graph.storage.compiled_reverse_consumers(1), &[3]);
        assert_eq!(graph.storage.compiled_reverse_consumers(2), &[3]);
        assert_eq!(graph.storage.pass_physical_dependencies(3), &[1, 2]);
        let order: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&index| graph.storage.passes[index].name)
            .collect();
        assert_eq!(
            order,
            [
                "Diamond_A",
                "Diamond_B",
                "Diamond_C",
                "Diamond_D",
                "Independent"
            ]
        );
    }

    #[test]
    #[should_panic(expected = "render graph topology is frozen after compilation")]
    fn topology_compilation_is_a_one_shot_phase() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        graph.compile_topology();
        graph.compile_topology();
    }

    #[test]
    fn dead_lazy_asset_import_does_not_root_the_graph() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let asset = graph.import_asset_texture("Asset", dummy_asset_snapshot());

        graph.compile_topology();

        assert!(graph.storage.execution_queue.is_empty());
        assert_eq!(
            graph.storage.resources[asset.index() as usize].first_use,
            usize::MAX
        );
    }

    #[test]
    #[should_panic(expected = "reads derived asset texture 'Asset_Mip_Ready' without a producer")]
    fn live_derived_asset_version_still_requires_a_producer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let asset = graph.import_asset_texture("Asset", dummy_asset_snapshot());
        let mip_ready = graph.add_pass("Broken_Mipmap", |builder| {
            let output = builder.mutate_texture(asset, "Asset_Mip_Ready");
            (MockExec, output)
        });
        graph.storage.resources[mip_ready.index() as usize].producer = None;
        graph.add_pass("Asset_Consumer", |builder| {
            builder.read_texture(mip_ready);
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();
    }

    #[test]
    #[should_panic(expected = "must be registered before live consumer")]
    fn derived_asset_producer_must_precede_its_consumer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let asset = graph.import_asset_texture("Asset", dummy_asset_snapshot());
        let mip_ready = graph.create_alias(asset, "Asset_Mip_Ready");
        graph.add_pass("Asset_Consumer", |builder| {
            builder.read_texture(mip_ready);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Late_Mipmap", |builder| {
            builder.read_texture(asset);
            builder.write_texture(mip_ready);
            (MockExec, ())
        });

        graph.compile_topology();
    }

    #[test]
    #[should_panic(expected = "must read the lazy import chain it mutates")]
    fn side_effect_asset_replacement_cannot_bypass_lazy_import_demand() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let asset = graph.import_asset_texture("Asset", dummy_asset_snapshot());
        graph.add_pass("Invalid_Side_Effect_Replacement", |builder| {
            let _output = builder.replace_texture(asset, "Asset_Replaced");
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();
    }

    #[test]
    fn high_cardinality_lazy_asset_inputs_add_no_proxy_passes_or_dependencies() {
        const TEXTURE_COUNT: usize = 1_024;

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let mut imports = Vec::with_capacity(TEXTURE_COUNT);
        for index in 0..TEXTURE_COUNT {
            let mut snapshot = dummy_asset_snapshot();
            snapshot.texture_identity = 1_000 + index as u64;
            snapshot.logical_version = 0xA55E_8000 + index as u64;
            imports.push(graph.import_asset_texture("Large_Asset_Set", snapshot));
        }
        graph.add_pass("Large_Asset_Consumer", |builder| {
            for &import in &imports {
                builder.read_texture(import);
            }
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(graph.storage.passes.len(), 1);
        assert!(graph.storage.pass_physical_dependencies(0).is_empty());
        assert_eq!(graph.storage.execution_queue, [0]);
        let compact = graph.dump_mermaid();
        assert!(compact.contains("declared 1024 · live 1024"));
        assert!(compact.contains("1024 textures"));
        assert!(
            compact.len() < 4_096,
            "Compact dump size must not scale with individual lazy imports"
        );
    }

    #[test]
    fn asset_texture_batch_materializes_only_dpe_live_imports() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        let mut resource_manager = ResourceManager::new(wgpu.device.clone(), wgpu.queue.clone(), 1);
        let assets = AssetServer::new();
        let live_image = assets.images.add(Image::new(
            8,
            8,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![11; 8 * 8 * 4]),
        ));
        let dead_image = assets.images.add(Image::new(
            8,
            8,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![22; 8 * 8 * 4]),
        ));
        let mut live_texture = Texture::new_2d(Some("live graph asset"), live_image);
        live_texture.generate_mipmaps = true;
        let live_handle = assets.textures.add(live_texture);
        let dead_handle = assets
            .textures
            .add(Texture::new_2d(Some("dead graph asset"), dead_image));
        let live_snapshot =
            snapshot_asset_texture(&assets, live_handle).expect("live snapshot missing");
        let dead_snapshot =
            snapshot_asset_texture(&assets, dead_handle).expect("dead snapshot missing");

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        {
            let mut graph = begin_test_frame(&mut storage, &arena);
            let live_plan = graph.storage.asset_texture_plans.request(live_handle);
            let dead_plan = graph.storage.asset_texture_plans.request(dead_handle);
            graph.storage.asset_texture_plans.capture_requested(&assets);
            assert_eq!(
                graph
                    .storage
                    .asset_texture_plans
                    .state(live_plan)
                    .unwrap()
                    .ready,
                Some(live_snapshot)
            );
            assert_eq!(
                graph
                    .storage
                    .asset_texture_plans
                    .state(dead_plan)
                    .unwrap()
                    .ready,
                Some(dead_snapshot)
            );
            let live = graph.import_planned_asset_texture("Live_Asset", live_plan, live_snapshot);
            let dead = graph.import_planned_asset_texture("Dead_Asset", dead_plan, dead_snapshot);
            graph.add_pass("Live_Asset_Consumer", |builder| {
                builder.read_texture(live);
                builder.mark_side_effect();
                (MockExec, ())
            });

            graph.compile_topology();
            {
                let storage = &mut *graph.storage;
                storage.asset_texture_imports.materialize_live_with_hook(
                    &storage.resources,
                    &mut storage.asset_texture_plans,
                    &assets,
                    &mut resource_manager,
                    |resource_manager| {
                        assert!(resource_manager.get_texture_binding(live_handle).is_none());
                        assert!(resource_manager.get_texture_binding(dead_handle).is_none());
                    },
                );
            }

            assert!(resource_manager.get_texture_binding(live_handle).is_some());
            assert!(resource_manager.get_texture_binding(dead_handle).is_none());
            assert!(resource_manager.take_mipmap_requests().is_empty());

            let live_id = graph.storage.resources[live.index() as usize]
                .asset_texture_import_id()
                .unwrap();
            let dead_id = graph.storage.resources[dead.index() as usize]
                .asset_texture_import_id()
                .unwrap();
            let resolver = graph.storage.asset_texture_imports.resolver();
            assert!(resolver.materialization(live_id).is_some());
            assert!(resolver.materialization(dead_id).is_none());
            assert_eq!(resolver.mipmap_requests(live_id).count(), 1);
        }
        assert!(storage.asset_texture_imports.is_empty());
        assert!(
            !resource_manager
                .get_texture_image(live_handle)
                .expect("aborted live base upload should remain safely cached")
                .mipmaps_submitted(),
            "dropping an unsubmitted graph must not publish mip completion"
        );
        assert!(
            !resource_manager.asset_snapshot_mipmaps_submitted(live_snapshot),
            "the next graph must retry the unsubmitted logical mip producer"
        );
    }

    #[test]
    fn asset_texture_candidate_postflight_rejects_only_the_drifting_image() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        let mut resource_manager = ResourceManager::new(wgpu.device.clone(), wgpu.queue.clone(), 1);
        let assets = AssetServer::new();
        let make_image = |byte| {
            Image::new(
                8,
                8,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(vec![byte; 8 * 8 * 4]),
            )
        };
        let good_image = assets.images.add(make_image(31));
        let bad_image = assets.images.add(make_image(47));
        let mut good_texture = Texture::new_2d(Some("stable candidate"), good_image);
        good_texture.generate_mipmaps = true;
        let good_handle = assets.textures.add(good_texture);
        let mut bad_texture = Texture::new_2d(Some("drifting candidate"), bad_image);
        bad_texture.generate_mipmaps = true;
        let bad_handle = assets.textures.add(bad_texture);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let good_plan = graph.storage.asset_texture_plans.request(good_handle);
        let bad_plan = graph.storage.asset_texture_plans.request(bad_handle);
        graph.storage.asset_texture_plans.capture_requested(&assets);
        let good_snapshot = graph
            .storage
            .asset_texture_plans
            .state(good_plan)
            .unwrap()
            .ready
            .unwrap();
        let bad_snapshot = graph
            .storage
            .asset_texture_plans
            .state(bad_plan)
            .unwrap()
            .ready
            .unwrap();
        let good = graph.import_planned_asset_texture("Good", good_plan, good_snapshot);
        let bad = graph.import_planned_asset_texture("Bad", bad_plan, bad_snapshot);
        graph.add_pass("Asset_Consumers", |builder| {
            builder.read_texture(good);
            builder.read_texture(bad);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology();

        {
            let storage = &mut *graph.storage;
            storage.asset_texture_imports.materialize_live_with_hook(
                &storage.resources,
                &mut storage.asset_texture_plans,
                &assets,
                &mut resource_manager,
                |resource_manager| {
                    assert!(resource_manager.get_texture_binding(good_handle).is_none());
                    assert!(resource_manager.get_texture_binding(bad_handle).is_none());
                    assets.images.insert_ready(bad_image, make_image(63));
                },
            );
        }

        assert!(resource_manager.get_texture_binding(good_handle).is_some());
        assert!(resource_manager.get_texture_image(good_handle).is_some());
        assert!(resource_manager.get_texture_binding(bad_handle).is_none());
        assert!(resource_manager.get_texture_image(bad_handle).is_none());

        let good_import = graph.storage.resources[good.index() as usize]
            .asset_texture_import_id()
            .unwrap();
        let bad_import = graph.storage.resources[bad.index() as usize]
            .asset_texture_import_id()
            .unwrap();
        let resolver = graph.storage.asset_texture_imports.resolver();
        assert!(resolver.view(good_import).is_some());
        assert_eq!(resolver.mipmap_requests(good_import).count(), 1);
        assert!(resolver.view(bad_import).is_none());
        assert_eq!(resolver.mipmap_requests(bad_import).count(), 0);

        resolver.mark_mipmaps_encoded(good_import);
        assert_eq!(graph.commit_asset_texture_mipmaps_after_submit(), 1);
        assert!(resource_manager.asset_snapshot_mipmaps_submitted(good_snapshot));
        assert!(!resource_manager.asset_snapshot_mipmaps_submitted(bad_snapshot));
    }

    #[test]
    fn asset_texture_upload_postflight_rejects_refresh_and_preserves_allocation() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        let mut resource_manager = ResourceManager::new(wgpu.device.clone(), wgpu.queue.clone(), 1);
        let assets = AssetServer::new();
        let make_image = |byte| {
            Image::new(
                8,
                8,
                1,
                ImageDimension::D2,
                PixelFormat::Rgba8Unorm,
                Some(vec![byte; 8 * 8 * 4]),
            )
        };
        let image = assets.images.add(make_image(37));
        let texture = assets
            .textures
            .add(Texture::new_2d(Some("refresh upload drift"), image));
        let first = snapshot_asset_texture(&assets, texture).unwrap();
        assert!(
            resource_manager
                .materialize_asset_texture_for_graph(&assets, first)
                .texture
                .is_some()
        );
        let allocation = resource_manager
            .get_texture_image(texture)
            .expect("initial physical image missing")
            .id;

        assets.images.insert_ready(image, make_image(53));
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let plan = graph.storage.asset_texture_plans.request(texture);
        graph.storage.asset_texture_plans.capture_requested(&assets);
        let second = graph
            .storage
            .asset_texture_plans
            .state(plan)
            .unwrap()
            .ready
            .unwrap();
        let imported = graph.import_planned_asset_texture("Refresh_Drift", plan, second);
        graph.add_pass("Refresh_Drift_Consumer", |builder| {
            builder.read_texture(imported);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology();

        {
            let storage = &mut *graph.storage;
            storage.asset_texture_imports.materialize_live_with_hooks(
                &storage.resources,
                &mut storage.asset_texture_plans,
                &assets,
                &mut resource_manager,
                |_| {},
                |resource_manager| {
                    assert_eq!(
                        resource_manager
                            .get_texture_image(texture)
                            .expect("refreshed physical image missing")
                            .id,
                        allocation
                    );
                    assert!(resource_manager.get_texture_binding(texture).is_none());
                    assets.images.insert_ready(image, make_image(71));
                },
            );
        }

        assert_eq!(
            resource_manager
                .get_texture_image(texture)
                .expect("rejected refresh must retain its allocation")
                .id,
            allocation
        );
        assert!(resource_manager.get_texture_binding(texture).is_none());
        let import = graph.storage.resources[imported.index() as usize]
            .asset_texture_import_id()
            .unwrap();
        assert!(
            graph
                .storage
                .asset_texture_imports
                .resolver()
                .view(import)
                .is_none()
        );

        let third = snapshot_asset_texture(&assets, texture).unwrap();
        assert!(
            resource_manager
                .materialize_asset_texture_for_graph(&assets, third)
                .texture
                .is_some()
        );
        assert_eq!(
            resource_manager
                .get_texture_image(texture)
                .expect("next attempt failed to recover the refresh")
                .id,
            allocation
        );
        assert!(resource_manager.asset_texture_binding_matches_snapshot(third));
    }

    #[test]
    fn selected_texture_import_reuses_frozen_sampler_and_mip_dependency() {
        use myth_assets::AssetServer;
        use myth_resources::{Image, ImageDimension, PixelFormat, Texture};

        let assets = AssetServer::new();
        let image = assets.images.add(Image::new(
            4,
            4,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![255; 4 * 4 * 4]),
        ));
        let make_texture = |filter| {
            let mut texture = Texture::new_2d(Some("selected graph asset"), image);
            texture.generate_mipmaps = true;
            texture.sampler.mag_filter = filter;
            texture
        };
        let selected = assets.textures.add(make_texture(wgpu::FilterMode::Nearest));
        let unselected = assets.textures.add(make_texture(wgpu::FilterMode::Linear));
        let pending = assets.textures.reserve();

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        graph.storage.asset_texture_plans.request(selected);
        graph.storage.asset_texture_plans.request(pending);
        graph.storage.asset_texture_plans.capture_requested(&assets);
        assets
            .textures
            .update(selected, make_texture(wgpu::FilterMode::Linear))
            .unwrap();
        assets
            .textures
            .insert_ready(pending, make_texture(wgpu::FilterMode::Linear));

        let (first, sampler) = graph
            .import_selected_texture_asset("First", selected)
            .unwrap();
        assert_eq!(sampler.mag_filter, wgpu::FilterMode::Nearest);
        assert!(first.sampler_exact(&assets).is_none());
        assert!(first.mip_count() > 1);
        let (second, same_sampler) = graph
            .import_selected_texture_asset("Second", selected)
            .unwrap();
        assert_eq!(first.node(), second.node());
        assert_eq!(sampler, same_sampler);
        assert!(
            graph
                .import_selected_texture_asset("Pending", pending)
                .is_none()
        );
        assert!(
            graph
                .import_selected_texture_asset("Unselected", unselected)
                .is_none()
        );
        graph.add_pass("Selected consumer", |builder| {
            builder.read_texture(first.node());
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology();
        assert_eq!(graph.storage.execution_queue.len(), 2);
    }

    #[test]
    fn mip_ready_consumer_retains_only_the_real_mipmap_producer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let asset = graph.import_asset_texture("Asset", dummy_asset_snapshot());
        let repeated = graph.import_asset_texture("AssetAgain", dummy_asset_snapshot());
        assert_eq!(asset, repeated);
        let mip_ready = graph.add_pass("Asset_Mipmap", |builder| {
            let output = builder.mutate_texture(asset, "Asset_Mip_Ready");
            (MockExec, output)
        });
        graph.add_pass("Asset_Consumer", |builder| {
            builder.read_texture(mip_ready);
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();

        let live: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&index| graph.storage.passes[index].name)
            .collect();
        assert_eq!(live, ["Asset_Mipmap", "Asset_Consumer"]);
        assert_eq!(
            graph.storage.resources[asset.index() as usize].first_use,
            0,
            "the live mip producer must demand materialization of its lazy root"
        );
    }

    /// Helper: create a fresh RenderGraph for a test frame.
    fn begin_test_frame<'a>(
        storage: &'a mut GraphStorage,
        arena: &'a FrameArena,
    ) -> RenderGraph<'a> {
        RenderGraph::new(storage, arena)
    }

    fn submit_empty_test_graph(
        graph: &mut RenderGraph<'_>,
        gpu: &crate::core::WgpuContext,
        label: &'static str,
    ) -> SubmittedGraphReceipt {
        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        graph
            .submit_command_buffer(&gpu.queue, encoder.finish())
            .expect("test graph submission must succeed")
    }

    #[test]
    fn mipmap_batch_publication_is_gated_by_encoding_and_always_releases() {
        for encoded in [false, true] {
            let mut storage = GraphStorage::new();
            let batch = MipmapBatchId::from_index(0);
            let attempt = MipmapRequestBatch::new(Vec::new());
            if encoded {
                attempt.mark_encoded();
            }
            storage.mipmap_batches.push(Some(attempt));

            let expected = if encoded {
                Ok(())
            } else {
                Err(MipmapPublicationFailure::NotEncoded)
            };
            assert_eq!(storage.commit_submitted_mipmap_batch(batch), expected);
            assert!(storage.mipmap_batches[batch.index()].is_none());
        }

        let mut storage = GraphStorage::new();
        assert_eq!(
            storage.commit_submitted_mipmap_batch(MipmapBatchId::from_index(0)),
            Err(MipmapPublicationFailure::UnknownBatch)
        );
        storage
            .mipmap_batches
            .push(Some(MipmapRequestBatch::new(Vec::new())));
        assert_eq!(
            storage.commit_submitted_mipmap_batch(MipmapBatchId::from_index(0)),
            Err(MipmapPublicationFailure::NotEncoded)
        );
        assert_eq!(
            storage.commit_submitted_mipmap_batch(MipmapBatchId::from_index(0)),
            Err(MipmapPublicationFailure::AlreadyConsumed)
        );
    }

    #[test]
    fn test_zero_alloc_graph() {
        let mut storage = GraphStorage::new();
        let mut arena = FrameArena::new();

        // Run two frames to verify capacity reuse.
        for frame in 0..2 {
            arena.reset();
            let mut graph = begin_test_frame(&mut storage, &arena);

            let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);

            let scene_color = graph.add_pass("Opaque", |builder| {
                let out = builder.create_texture("SceneColor", dummy_desc());
                (MockExec, out)
            });

            let bloom_tex = graph.add_pass("Bloom", |builder| {
                builder.read_texture(scene_color);
                let out = builder.create_texture("BloomTex", dummy_desc());
                (MockExec, out)
            });

            graph.add_pass("ToneMapping", |builder| {
                builder.read_texture(scene_color);
                builder.read_texture(bloom_tex);
                builder.write_texture(backbuffer);
                (MockExec, ())
            });

            graph.compile_topology();

            assert_eq!(graph.storage.execution_queue.len(), 3);
            assert_eq!(
                graph.storage.passes[graph.storage.execution_queue[0]].name,
                "Opaque"
            );
            assert_eq!(
                graph.storage.passes[graph.storage.execution_queue[1]].name,
                "Bloom"
            );
            assert_eq!(
                graph.storage.passes[graph.storage.execution_queue[2]].name,
                "ToneMapping"
            );

            println!(
                "Frame {} executed: {:?}",
                frame,
                graph
                    .storage
                    .execution_queue
                    .iter()
                    .map(|&i| graph.storage.passes[i].name)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn side_effect_passes_keep_registration_order_when_unconstrained() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        graph.add_pass("First", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Second", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Third", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();

        let queue_names: Vec<&str> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&i| graph.storage.passes[i].name)
            .collect();

        assert_eq!(queue_names, ["First", "Second", "Third"]);
    }

    #[test]
    fn test_dead_resource_culling() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);

        let (color, motion) = graph.add_pass("GBuffer", |builder| {
            let color = builder.create_texture("Color", dummy_desc());
            let motion = builder.create_texture("MotionVec", dummy_desc());
            (MockExec, (color, motion))
        });

        graph.add_pass("ToneMap", |builder| {
            builder.read_texture(color);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(graph.storage.execution_queue.len(), 2);
        assert_ne!(
            graph.storage.resources[color.index() as usize].consumer_edge_count(),
            0
        );
        assert_eq!(
            graph.storage.resources[motion.index() as usize].consumer_edge_count(),
            0
        );
        assert_ne!(
            graph.storage.resources[motion.index() as usize].first_use,
            usize::MAX
        );
    }

    #[test]
    fn test_fold_pure_forwarding_present() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        // External surface (swap-chain stand-in).
        let surface = graph.register_texture("Surface", dummy_desc(), true);

        // Producer renders into a transient intermediate of identical layout.
        let intermediate = graph.add_pass("Producer", |builder| {
            let out = builder.create_texture("LDR_Intermediate", dummy_desc());
            (MockExec, out)
        });

        // Unified present: forward the intermediate onto the surface.
        let present_out = graph.add_pass("Present", |builder| {
            builder.read_texture(intermediate);
            let out = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, out)
        });

        assert_eq!(
            graph.storage.resources[intermediate.index() as usize].consumer_edge_count(),
            1,
            "the fold gate must observe the canonical logical-read edge"
        );

        graph.compile_topology();

        assert!(graph.storage.pass_reads(1).is_empty());
        assert_eq!(
            graph.storage.passes[1].logical_read_range.start,
            graph.storage.passes[1].logical_read_range.end,
            "folding must clear the pass view without shifting flat storage"
        );
        assert_eq!(
            graph.storage.resources[intermediate.index() as usize].consumer_edge_count(),
            0,
            "folding must remove the eliminated pass's consumer edge"
        );
        assert!(graph.storage.pass_physical_dependencies(1).is_empty());
        assert!(graph.storage.compiled_reverse_consumers(0).is_empty());

        let queue_names: Vec<&str> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&i| graph.storage.passes[i].name)
            .collect();

        // The present pass is edge-contracted into the producer and removed.
        assert!(
            !queue_names.contains(&"Present"),
            "Present pass should be folded away, got {queue_names:?}"
        );
        assert!(
            queue_names.contains(&"Producer"),
            "Producer must survive as the surface writer, got {queue_names:?}"
        );

        // The intermediate now aliases the surface so the producer's node
        // resolves to the swap-chain view (and stores, not discards) at execute.
        let inter_res = &graph.storage.resources[intermediate.index() as usize];
        assert_eq!(
            inter_res.alias_of,
            Some(surface.erase()),
            "intermediate must alias the surface root after folding"
        );
        assert!(
            inter_res.is_external,
            "intermediate must inherit the surface's external status"
        );

        let dump = graph.dump_mermaid_full();
        assert!(dump.contains(&format!("P0 --> OUT_{};", present_out.index())));
        assert!(
            !dump.contains(&format!("P0 --> OUT_{};", intermediate.index())),
            "folded source aliases must not invent an additional terminal edge"
        );
        assert!(
            !dump.contains(&format!("OUT_{}[", intermediate.index())),
            "folded source aliases must not invent an orphan terminal node"
        );

        // The present output (a surface alias) is now owned by the producer, so
        // any downstream reader depends on the producer rather than the
        // eliminated present pass.
        let producer_idx = graph
            .storage
            .execution_queue
            .iter()
            .copied()
            .find(|&i| graph.storage.passes[i].name == "Producer")
            .expect("Producer in execution queue");
        assert_eq!(
            graph.storage.resources[present_out.index() as usize].producer,
            Some(producer_idx),
            "the surface alias must be owned by the producer after rerouting"
        );

        let diagnostics = graph.diagnostics();
        assert_eq!(diagnostics.declared_passes(), 2);
        assert_eq!(diagnostics.folded_passes(), 1);
        assert_eq!(diagnostics.live_passes(), Some(1));
    }

    #[cfg(debug_assertions)]
    #[test]
    fn pure_forwarding_fold_keeps_original_producer_id_in_access_snapshot() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let surface = graph.register_texture("SnapshotSurface", dummy_desc(), true);
        let intermediate = graph.add_pass("SnapshotProducer", |builder| {
            let output = builder.create_texture("SnapshotIntermediate", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("SnapshotPresent", |builder| {
            builder.read_texture(intermediate);
            let output = builder.replace_texture(surface, "SnapshotSurface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let producer = graph.storage.execution_queue[0];
        assert_eq!(graph.storage.passes[producer].name, "SnapshotProducer");
        assert_eq!(graph.diagnostics().folded_passes(), 1);
        let access = &graph.storage.logical_access_validation;
        let _scope = access.enter_pass(producer);
        access.validate(intermediate.erase());

        let folded_destination = graph.storage.passes[producer].writes[0];
        assert_ne!(folded_destination, intermediate.erase());
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            access.validate(folded_destination);
        }));
        assert!(failure.is_err());
    }

    #[test]
    fn test_fold_skipped_with_extra_consumer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let surface = graph.register_texture("Surface", dummy_desc(), true);

        let intermediate = graph.add_pass("Producer", |builder| {
            let out = builder.create_texture("LDR_Intermediate", dummy_desc());
            (MockExec, out)
        });

        // A second consumer of the intermediate must keep it materialised, so
        // the forwarding pass cannot be folded.
        graph.add_pass("Histogram", |builder| {
            builder.read_texture(intermediate);
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.add_pass("Present", |builder| {
            builder.read_texture(intermediate);
            let out = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, out)
        });

        graph.compile_topology();

        let queue_names: Vec<&str> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&i| graph.storage.passes[i].name)
            .collect();

        assert!(
            queue_names.contains(&"Present"),
            "Present must survive when the source has another consumer, got {queue_names:?}"
        );
        assert!(
            graph.storage.resources[intermediate.index() as usize]
                .alias_of
                .is_none(),
            "intermediate must not be aliased onto the surface when fold is skipped"
        );
    }

    #[test]
    fn layout_mismatched_pure_forwarding_remains_real_fallback() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let source_desc = dummy_desc();
        let mut destination_desc = source_desc;
        destination_desc.size.width += 1;
        let surface = graph.register_texture("MismatchedSurface", destination_desc, true);
        let source = graph.add_pass("ForwardSourceProducer", |builder| {
            let output = builder.create_texture("ForwardSource", source_desc);
            (MockExec, output)
        });
        graph.add_pass("LayoutMismatchForwarder", |builder| {
            builder.read_texture(source);
            let output = builder.replace_texture(surface, "MismatchedSurface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["ForwardSourceProducer", "LayoutMismatchForwarder"]);
        assert!(
            graph.storage.resources[source.index() as usize]
                .alias_of
                .is_none()
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn buffer_forwarding_rejects_a_destination_missing_source_usage() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let source_desc = BufferDesc::new(
            256,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let destination = graph.register_buffer(
            "GpuOnlyDestination",
            BufferDesc::new(256, wgpu::BufferUsages::STORAGE),
            true,
        );
        let source = graph.add_pass("UploadSourceProducer", |builder| {
            let output = builder.create_buffer("UploadSource", source_desc);
            (MockExec, output)
        });
        graph.add_pass("BufferForwarder", |builder| {
            builder.read_buffer(source);
            let output = builder.replace_buffer(destination, "GpuOnlyDestination_Forwarded");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["UploadSourceProducer", "BufferForwarder"]);
        assert!(
            graph.storage.resources[source.index() as usize]
                .alias_of
                .is_none(),
            "folding must not redirect a logical COPY_DST source onto a GPU-only buffer"
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn buffer_forwarding_accepts_a_destination_usage_superset() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let source_desc = BufferDesc::new(
            256,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let destination = graph.register_buffer(
            "UsageSupersetDestination",
            BufferDesc::new(
                256,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            true,
        );
        let source = graph.add_pass("UploadSourceProducer", |builder| {
            let output = builder.create_buffer("UploadSource", source_desc);
            (MockExec, output)
        });
        graph.add_pass("BufferForwarder", |builder| {
            builder.read_buffer(source);
            let output = builder.replace_buffer(destination, "UsageSupersetDestination_Forwarded");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["UploadSourceProducer"]);
        assert_eq!(
            graph.resolve_alias_root(source.index() as usize),
            destination.index() as usize,
            "a destination usage superset remains a valid fold target"
        );
        let source_resource = &graph.storage.resources[source.index() as usize];
        let source_producer = source_resource
            .producer
            .expect("folded source lost its producer");
        assert_eq!(source_resource.ssa_version(), 0);
        assert!(source_resource.alias_of.is_some());
        assert!(
            logical_buffer_copy_is_valid(source_resource, Some(source_producer), 0, 4),
            "a folded version-0 node must retain logical upload authority"
        );
        assert_eq!(graph.diagnostics().folded_passes(), 1);
    }

    #[test]
    fn chained_buffer_forwarding_redirects_the_original_source_to_the_final_root() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let source_desc = BufferDesc::new(
            256,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let middle = graph.register_buffer(
            "MiddleDestination",
            BufferDesc::new(
                256,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            false,
        );
        let final_destination = graph.register_buffer(
            "FinalDestination",
            BufferDesc::new(
                256,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::INDIRECT,
            ),
            true,
        );
        let source = graph.add_pass("UploadSourceProducer", |builder| {
            let output = builder.create_buffer("UploadSource", source_desc);
            (MockExec, output)
        });
        let middle_version = graph.add_pass("FirstBufferForwarder", |builder| {
            builder.read_buffer(source);
            let output = builder.replace_buffer(middle, "MiddleDestination_Forwarded");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });
        let final_version = graph.add_pass("SecondBufferForwarder", |builder| {
            builder.read_buffer(middle_version);
            let output = builder.replace_buffer(final_destination, "FinalDestination_Forwarded");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["UploadSourceProducer"]);
        let final_root = graph.resolve_alias_root(final_version.index() as usize);
        assert_eq!(final_root, final_destination.index() as usize);
        assert_eq!(
            graph.resolve_alias_root(source.index() as usize),
            final_root,
            "the producer's captured source ID must reach the terminal forwarding destination"
        );
        assert_eq!(
            graph.resolve_alias_root(middle_version.index() as usize),
            final_root,
            "the intermediate logical destination must also reach the terminal root"
        );
        assert_eq!(
            graph.resolve_alias_root(middle.index() as usize),
            middle.index() as usize,
            "forwarding a replacement version must not move its predecessor root"
        );
        assert!(
            graph.storage.resources[middle.index() as usize]
                .alias_of
                .is_none(),
            "the replacement predecessor must remain an independent physical root"
        );
        assert_eq!(
            graph.storage.resources[source.index() as usize]
                .alias_of
                .expect("folded source lost its physical redirect")
                .index() as usize,
            final_root,
            "fold compilation must retain the one-hop runtime alias invariant"
        );
        assert!(graph.storage.resources[source.index() as usize].is_external);
        assert!(graph.storage.resources[source.index() as usize].is_output_root);
        assert_eq!(graph.diagnostics().folded_passes(), 2);
    }

    #[test]
    fn test_resource_lifetime_deduction() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);

        let color = graph.add_pass("Opaque", |builder| {
            let out = builder.create_texture("Color", dummy_desc());
            (MockExec, out)
        });

        let bloom = graph.add_pass("Bloom", |builder| {
            builder.read_texture(color);
            let out = builder.create_texture("Bloom", dummy_desc());
            (MockExec, out)
        });

        graph.add_pass("ToneMapping", |builder| {
            builder.read_texture(color);
            builder.read_texture(bloom);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        let color_res = &graph.storage.resources[color.index() as usize];
        assert_eq!(
            color_res.first_use, 0,
            "Color first written by Opaque at timeline 0"
        );
        assert_eq!(
            color_res.last_use, 2,
            "Color last read by ToneMapping at timeline 2"
        );

        let bloom_res = &graph.storage.resources[bloom.index() as usize];
        assert_eq!(
            bloom_res.first_use, 1,
            "Bloom first written by BloomPass at timeline 1"
        );
        assert_eq!(
            bloom_res.last_use, 2,
            "Bloom last read by ToneMapping at timeline 2"
        );
    }

    #[test]
    fn test_ssa_alias_relay_passes() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);

        let color_v0 = graph.add_pass("Opaque", |builder| {
            let out = builder.create_texture("SceneColor_v0", dummy_desc());
            (MockExec, out)
        });

        assert!(
            graph.storage.resources[color_v0.index() as usize]
                .alias_of
                .is_none(),
            "v0 is a root resource"
        );

        let color_v1 = graph.add_pass("Skybox", |builder| {
            let out = builder.mutate_texture(color_v0, "SceneColor_v1");
            (MockExec, out)
        });

        assert_eq!(
            graph.storage.resources[color_v1.index() as usize].alias_of,
            Some(color_v0.erase()),
            "v1 aliases v0"
        );

        let color_v2 = graph.add_pass("Transparent", |builder| {
            let out = builder.mutate_texture(color_v1, "SceneColor_v2");
            (MockExec, out)
        });

        assert_eq!(
            graph.storage.resources[color_v2.index() as usize].alias_of,
            Some(color_v0.erase()),
            "v2 aliases v0 (root)"
        );
        assert_eq!(
            [color_v0, color_v1, color_v2]
                .map(|id| { graph.storage.resources[id.index() as usize].ssa_version() }),
            [0, 1, 2],
            "SSA generations belong to ResourceRecord metadata, not the packed ID"
        );
        assert_eq!(
            graph
                .storage
                .version_successor_index(color_v0.index() as usize),
            Some(color_v1.index() as usize),
            "v0 must point at its single in-place successor"
        );
        assert_eq!(
            graph
                .storage
                .version_successor_index(color_v1.index() as usize),
            Some(color_v2.index() as usize),
            "v1 must point at its single in-place successor"
        );
        assert_eq!(
            graph
                .storage
                .version_successor_index(color_v2.index() as usize),
            None,
            "the last version has no successor"
        );

        graph.add_pass("ToneMap", |builder| {
            builder.read_texture(color_v2);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(graph.storage.execution_queue.len(), 4);
        let names: Vec<&str> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&i| graph.storage.passes[i].name)
            .collect();
        assert_eq!(names, vec!["Opaque", "Skybox", "Transparent", "ToneMap"]);

        assert_eq!(
            graph.resolve_alias_root(color_v2.index() as usize),
            color_v0.index() as usize
        );
        assert_eq!(
            graph.resolve_alias_root(color_v1.index() as usize),
            color_v0.index() as usize
        );
        assert_eq!(
            graph.resolve_alias_root(color_v0.index() as usize),
            color_v0.index() as usize
        );
    }

    #[test]
    fn test_mutate_texture_api() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);

        let color = graph.add_pass("Writer", |builder| {
            let out = builder.create_texture("Color", dummy_desc());
            (MockExec, out)
        });

        let mutated_id = graph.add_pass("Mutator", |builder| {
            let out = builder.mutate_texture(color, "Color_Mutated");
            (MockExec, out)
        });

        assert!(
            graph.storage.resources[mutated_id.index() as usize]
                .alias_of
                .is_some()
        );

        graph.add_pass("Reader", |builder| {
            builder.read_texture(mutated_id);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        assert!(
            !graph.storage.in_place_hazard_scan.is_required(),
            "a pure linear mutate relay is fully ordered by its existing RAW edges"
        );

        graph.compile_topology();

        assert_eq!(graph.storage.execution_queue.len(), 3);
        let names: Vec<&str> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&i| graph.storage.passes[i].name)
            .collect();
        assert_eq!(names, vec!["Writer", "Mutator", "Reader"]);
    }

    #[test]
    fn attachment_initialization_distinguishes_mutate_from_replace() {
        use crate::graph::core::context::{
            color_attachment_needs_initialization, depth_attachment_load_op,
        };

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let fresh_root = graph.add_pass("FreshRootWriter", |builder| {
            let output = builder.create_texture("FreshRoot", dummy_desc());
            builder.mark_side_effect();
            (MockExec, output)
        });

        let external_root = graph.register_texture("ExternalRoot", dummy_desc(), true);
        graph.add_pass("ExternalRootWriter", |builder| {
            builder.write_texture(external_root);
            (MockExec, ())
        });

        let fresh_replace_root = graph.register_texture("FreshReplaceRoot", dummy_desc(), false);
        let fresh_replacement = graph.add_pass("FreshReplacer", |builder| {
            let output = builder.replace_texture(fresh_replace_root, "FreshReplacement");
            builder.mark_side_effect();
            (MockExec, output)
        });

        let produced_replace_root = graph.add_pass("ReplaceRootWriter", |builder| {
            let output = builder.create_texture("ProducedReplaceRoot", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("OldReplaceRootReader", |builder| {
            builder.read_texture(produced_replace_root);
            builder.mark_side_effect();
            (MockExec, ())
        });
        let produced_replacement = graph.add_pass("ProducedReplacer", |builder| {
            let output = builder.replace_texture(produced_replace_root, "ProducedReplacement");
            builder.mark_side_effect();
            (MockExec, output)
        });
        graph.add_pass("ProducedReplacementReader", |builder| {
            builder.read_texture(produced_replacement);
            builder.mark_side_effect();
            (MockExec, ())
        });

        let mutate_root = graph.add_pass("MutateRootWriter", |builder| {
            let output = builder.create_texture("MutateRoot", dummy_desc());
            (MockExec, output)
        });
        let mutation = graph.add_pass("Mutator", |builder| {
            let output = builder.mutate_texture(mutate_root, "Mutation");
            builder.mark_side_effect();
            (MockExec, output)
        });

        graph.compile_topology();

        let producer_timeline = |id: TextureNodeId| {
            let resource = &graph.storage.resources[id.index() as usize];
            let producer = resource.producer.expect("live attachment has no producer");
            graph
                .storage
                .execution_queue
                .iter()
                .position(|&pass_index| pass_index == producer)
                .expect("live attachment producer is absent from execution queue")
        };
        let pass_index = |name: &str| {
            graph
                .storage
                .passes
                .iter()
                .position(|pass| pass.name == name)
                .expect("named regression pass is absent")
        };
        let pass_timeline = |pass_index: usize| {
            graph
                .storage
                .execution_queue
                .iter()
                .position(|&candidate| candidate == pass_index)
                .expect("live regression pass is absent from execution queue")
        };
        let clear_depth = 0.375;
        for id in [
            fresh_root,
            external_root,
            fresh_replacement,
            produced_replacement,
        ] {
            let resource = &graph.storage.resources[id.index() as usize];
            assert!(
                matches!(
                    depth_attachment_load_op(
                        resource,
                        producer_timeline(id),
                        resource.producer.expect("live attachment has no producer"),
                        clear_depth,
                    ),
                    wgpu::LoadOp::Clear(value) if value.to_bits() == clear_depth.to_bits()
                ),
                "root and replacement versions must clear depth on first use: {}",
                resource.name
            );
        }

        let mutation_resource = &graph.storage.resources[mutation.index() as usize];
        assert!(
            matches!(
                depth_attachment_load_op(
                    mutation_resource,
                    producer_timeline(mutation),
                    mutation_resource
                        .producer
                        .expect("live mutation has no producer"),
                    clear_depth,
                ),
                wgpu::LoadOp::Load
            ),
            "a mutate alias must preserve depth contents on first use"
        );

        for id in [fresh_root, fresh_replacement, produced_replacement] {
            let resource = &graph.storage.resources[id.index() as usize];
            assert!(
                color_attachment_needs_initialization(
                    resource,
                    producer_timeline(id),
                    resource.producer.expect("live attachment has no producer"),
                ),
                "an explicit color Load must reject undefined first-use contents: {}",
                resource.name
            );
        }
        let external_resource = &graph.storage.resources[external_root.index() as usize];
        assert!(
            !color_attachment_needs_initialization(
                external_resource,
                producer_timeline(external_root),
                external_resource
                    .producer
                    .expect("live external attachment has no producer"),
            ),
            "external color roots retain their existing explicit Load contract"
        );
        assert!(
            !color_attachment_needs_initialization(
                mutation_resource,
                producer_timeline(mutation),
                mutation_resource
                    .producer
                    .expect("live mutation has no producer"),
            ),
            "a mutate alias may explicitly Load its predecessor contents"
        );

        let produced_replacement_resource =
            &graph.storage.resources[produced_replacement.index() as usize];
        assert_ne!(
            produced_replacement_resource.first_use,
            producer_timeline(produced_replacement),
            "the regression fixture must prove alias policy independently of the physical group's first use"
        );

        let replacement_reader = pass_index("ProducedReplacementReader");
        let replacement_reader_timeline = pass_timeline(replacement_reader);
        assert!(
            matches!(
                depth_attachment_load_op(
                    produced_replacement_resource,
                    replacement_reader_timeline,
                    replacement_reader,
                    clear_depth,
                ),
                wgpu::LoadOp::Load
            ),
            "a later read-only depth attachment must load the replacement producer's result"
        );
        assert!(
            !color_attachment_needs_initialization(
                produced_replacement_resource,
                replacement_reader_timeline,
                replacement_reader,
            ),
            "a later attachment use may load contents produced by the replacement"
        );

        assert!(
            mutation_resource.preserves_predecessor_contents,
            "mutate must retain its content-preserving metadata"
        );
        assert!(
            !graph.storage.resources[fresh_replacement.index() as usize]
                .preserves_predecessor_contents
                && !produced_replacement_resource.preserves_predecessor_contents,
            "replace must not inherit predecessor contents"
        );
    }

    #[test]
    fn fresh_surface_replace_keeps_physical_hazard_fast_path() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let surface = graph.register_texture("Surface", dummy_desc(), true);
        let source = graph.add_pass("Producer", |builder| {
            let output = builder.create_texture("Source", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("Present", |builder| {
            builder.read_texture(source);
            let output = builder.replace_texture(surface, "Surface_Present");
            (MockExec, output)
        });

        assert!(
            !graph.storage.in_place_hazard_scan.is_required(),
            "replacing an unread, producer-free surface has no WAR/WAW boundary"
        );

        graph.compile_topology();
        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["Producer", "Present"]);
    }

    #[test]
    fn live_transient_read_without_producer_is_rejected() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let input = graph.register_texture("Uninitialized", dummy_desc(), false);
        graph.add_pass("BrokenConsumer", |builder| {
            builder.read_texture(input);
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_panics_with("reads resource 'Uninitialized' without a producer", || {
            graph.compile_topology();
        });
    }

    #[test]
    fn transient_output_flag_does_not_supply_input_contents() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let output = graph.register_texture("UnwrittenOutput", dummy_desc(), true);
        graph.add_pass("BrokenOutputReader", |builder| {
            builder.read_texture(output);
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_panics_with(
            "reads resource 'UnwrittenOutput' without a producer",
            || {
                graph.compile_topology();
            },
        );
    }

    #[test]
    fn live_consumer_rejects_late_resource_producer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let input = graph.register_texture("LateValue", dummy_desc(), false);
        graph.add_pass("EarlyConsumer", |builder| {
            builder.read_texture(input);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("LateProducer", |builder| {
            builder.write_texture(input);
            (MockExec, ())
        });

        assert_panics_with(
            "producer 'LateProducer' must be registered before live consumer 'EarlyConsumer'",
            || graph.compile_topology(),
        );
    }

    #[test]
    fn live_same_pass_read_write_requires_a_new_ssa_version() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let value = graph.register_texture("SameVersion", dummy_desc(), false);
        graph.add_pass("SelfDependent", |builder| {
            builder.read_texture(value);
            builder.write_texture(value);
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_panics_with(
            "reads and writes resource 'SameVersion' as the same SSA version",
            || graph.compile_topology(),
        );
    }

    #[test]
    fn dpe_dead_invalid_read_is_not_validated() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let dead_input = graph.register_texture("DeadUninitialized", dummy_desc(), false);
        graph.add_pass("DeadConsumer", |builder| {
            builder.read_texture(dead_input);
            (MockExec, ())
        });
        let output = graph.register_texture("Output", dummy_desc(), true);
        graph.add_pass("LiveWriter", |builder| {
            builder.write_texture(output);
            (MockExec, ())
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["LiveWriter"]);
    }

    #[test]
    fn imported_external_root_can_be_read_without_graph_producer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let input = graph.import_late_external_texture("ImportedInput", dummy_desc());
        graph.add_pass("ExternalConsumer", |builder| {
            builder.read_texture(input);
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(graph.storage.execution_queue, [0]);
    }

    #[test]
    fn derived_external_version_still_requires_a_producer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let input = graph.import_late_external_texture("ImportedInput", dummy_desc());
        let derived = graph.create_alias(input, "UnwrittenDerived");
        graph.add_pass("DerivedConsumer", |builder| {
            builder.read_texture(derived);
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_panics_with(
            "reads resource 'UnwrittenDerived' without a producer",
            || {
                graph.compile_topology();
            },
        );
    }

    #[test]
    fn live_mutation_rejects_late_predecessor_producer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let input = graph.register_texture("LatePredecessor", dummy_desc(), false);
        graph.add_pass("EarlyMutator", |builder| {
            let _output = builder.mutate_texture(input, "Mutated");
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("LatePredecessorProducer", |builder| {
            builder.write_texture(input);
            (MockExec, ())
        });

        assert_panics_with(
            "producer 'LatePredecessorProducer' must be registered before live consumer 'EarlyMutator'",
            || graph.compile_topology(),
        );
    }

    #[test]
    fn pure_forwarding_cannot_fold_away_a_late_source_producer() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let source = graph.register_texture("LateForwardSource", dummy_desc(), false);
        let surface = graph.register_texture("Surface", dummy_desc(), true);
        graph.add_pass("EarlyForwarder", |builder| {
            builder.read_texture(source);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });
        graph.add_pass("LateForwardSourceProducer", |builder| {
            builder.write_texture(source);
            (MockExec, ())
        });

        assert_panics_with(
            "producer 'LateForwardSourceProducer' must be registered before live consumer 'EarlyForwarder'",
            || graph.compile_topology(),
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn live_pure_forwarding_rejects_an_extra_read() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let (source, extra) = graph.add_pass("ForwardInputsProducer", |builder| {
            let source = builder.create_texture("ForwardSource", dummy_desc());
            let extra = builder.create_texture("ExtraForwardInput", dummy_desc());
            (MockExec, (source, extra))
        });
        let surface = graph.register_texture("Surface", dummy_desc(), true);
        graph.add_pass("MalformedForwarder", |builder| {
            builder.read_texture(source);
            builder.read_texture(extra);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        assert_panics_with(
            "live pure-forwarding pass 'MalformedForwarder' must declare exactly one logical read and one write, but declares 2 read(s) and 1 write(s)",
            || graph.compile_topology(),
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn live_pure_forwarding_rejects_an_extra_write() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let source = graph.add_pass("ForwardSourceProducer", |builder| {
            let output = builder.create_texture("ForwardSource", dummy_desc());
            (MockExec, output)
        });
        let surface = graph.register_texture("Surface", dummy_desc(), true);
        let extra = graph.register_texture("ExtraForwardOutput", dummy_desc(), false);
        graph.add_pass("MalformedForwarder", |builder| {
            builder.read_texture(source);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.write_texture(extra);
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        assert_panics_with(
            "live pure-forwarding pass 'MalformedForwarder' must declare exactly one logical read and one write, but declares 1 read(s) and 2 write(s)",
            || graph.compile_topology(),
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn live_pure_forwarding_rejects_a_missing_read() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let surface = graph.register_texture("Surface", dummy_desc(), true);
        graph.add_pass("MissingReadForwarder", |builder| {
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        assert_panics_with(
            "live pure-forwarding pass 'MissingReadForwarder' must declare exactly one logical read and one write, but declares 0 read(s) and 1 write(s)",
            || graph.compile_topology(),
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn live_pure_forwarding_rejects_a_missing_write() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let source = graph.add_pass("ForwardSourceProducer", |builder| {
            let output = builder.create_texture("ForwardSource", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("MissingWriteForwarder", |builder| {
            builder.read_texture(source);
            builder.mark_pure_forwarding();
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_panics_with(
            "live pure-forwarding pass 'MissingWriteForwarder' must declare exactly one logical read and one write, but declares 1 read(s) and 0 write(s)",
            || graph.compile_topology(),
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn dead_malformed_pure_forwarding_is_ignored() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let (source, extra) = graph.add_pass("DeadForwardInputs", |builder| {
            let source = builder.create_texture("DeadForwardSource", dummy_desc());
            let extra = builder.create_texture("DeadExtraForwardInput", dummy_desc());
            (MockExec, (source, extra))
        });
        graph.add_pass("DeadMalformedForwarder", |builder| {
            builder.read_texture(source);
            builder.read_texture(extra);
            let output = builder.create_texture("DeadForwardOutput", dummy_desc());
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        assert!(graph.storage.execution_queue.is_empty());
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn side_effecting_pure_forwarding_pass_is_not_folded() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let source = graph.add_pass("ForwardSourceProducer", |builder| {
            let output = builder.create_texture("ForwardSource", dummy_desc());
            (MockExec, output)
        });
        let destination = graph.register_texture("ForwardDestination", dummy_desc(), false);
        graph.add_pass("ObservableForwarder", |builder| {
            builder.read_texture(source);
            builder.write_texture(destination);
            builder.mark_pure_forwarding();
            builder.mark_side_effect();
            (MockExec, ())
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["ForwardSourceProducer", "ObservableForwarder"]);
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn global_state_demand_blocks_pure_forwarding_fold() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let source = graph.add_pass("ForwardSourceProducer", |builder| {
            let output = builder.create_texture("ForwardSource", dummy_desc());
            (MockExec, output)
        });
        let surface = graph.register_texture("Surface", dummy_desc(), true);
        let key = GlobalStateKey::new(7, 11);
        graph.add_pass("StateDemandingForwarder", |builder| {
            builder.read_texture(source);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.demand_global_state(key);
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["ForwardSourceProducer", "StateDemandingForwarder"]);
        assert_eq!(graph.storage.passes[1].global_state_demand, Some(key));
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn scene_submission_demand_blocks_pure_forwarding_fold() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let submission = graph.reserve_scene_submission(SceneSubmissionKey::Opaque);
        let source = graph.add_pass("ForwardSourceProducer", |builder| {
            let output = builder.create_texture("ForwardSource", dummy_desc());
            (MockExec, output)
        });
        let surface = graph.register_texture("Surface", dummy_desc(), true);
        graph.add_pass("SubmissionDemandingForwarder", |builder| {
            builder.read_texture(source);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.demand_scene_submission(submission);
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(
            names,
            ["ForwardSourceProducer", "SubmissionDemandingForwarder"]
        );
        assert!(graph.storage.scene_submissions.is_live(submission));
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn scene_submission_dependency_participates_in_forwarding_shape_validation() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let (source, submission_dependency) = graph.add_pass("ForwardInputsProducer", |builder| {
            let source = builder.create_texture("ForwardSource", dummy_desc());
            let dependency = builder.create_texture("SubmissionForwardDependency", dummy_desc());
            (MockExec, (source, dependency))
        });
        graph.set_scene_submission_texture_dependencies(
            SceneSubmissionKey::Opaque,
            [submission_dependency],
        );
        let submission = graph.reserve_scene_submission(SceneSubmissionKey::Opaque);
        let surface = graph.register_texture("Surface", dummy_desc(), true);
        graph.add_pass("MalformedSubmissionForwarder", |builder| {
            builder.read_texture(source);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.demand_scene_submission(submission);
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        assert_panics_with(
            "live pure-forwarding pass 'MalformedSubmissionForwarder' must declare exactly one logical read and one write, but declares 2 read(s) and 1 write(s)",
            || graph.compile_topology(),
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn pure_forwarding_cannot_fold_away_same_version_read_write() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let surface = graph.register_texture("SameSurfaceVersion", dummy_desc(), true);
        graph.add_pass("SelfForwarder", |builder| {
            builder.read_texture(surface);
            builder.write_texture(surface);
            builder.mark_pure_forwarding();
            (MockExec, ())
        });

        assert_panics_with(
            "reads and writes resource 'SameSurfaceVersion' as the same SSA version",
            || graph.compile_topology(),
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn late_old_version_producer_enables_waw_hazard_scan() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.register_texture("Color_v0", dummy_desc(), false);
        let color_v1 = graph.add_pass("Replacer", |builder| {
            let output = builder.replace_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        assert!(
            !graph.storage.in_place_hazard_scan.is_required(),
            "an empty old version has no hazard before its producer is declared"
        );
        graph.add_pass("LateWriter", |builder| {
            builder.write_texture(color_v0);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v1);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        assert!(graph.storage.in_place_hazard_scan.is_required());
        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["LateWriter", "Replacer", "Final"]);
        assert_eq!(
            graph.storage.pass_physical_dependencies(0),
            [1],
            "the late old-version producer must remain a direct WAW prerequisite"
        );
    }

    #[test]
    fn sparse_hazard_candidates_include_dead_intermediate_ancestors() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.add_pass("RootWriter", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            builder.mark_side_effect();
            (MockExec, output)
        });
        let color_v1 = graph.add_pass("DeadMutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        let color_v2 = graph.add_pass("LiveReplacer", |builder| {
            let output = builder.replace_texture(color_v1, "Color_v2");
            (MockExec, output)
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v2);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(
            graph.storage.in_place_hazard_compile_path,
            InPlaceHazardCompilePath::RebuiltPhysicalDependencies
        );
        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["RootWriter", "LiveReplacer", "Final"]);
        let replacer_dependencies: Vec<_> = graph
            .storage
            .pass_physical_dependencies(2)
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(replacer_dependencies, ["RootWriter"]);
    }

    #[test]
    fn ancestor_candidate_promoted_by_late_reader_still_requires_war_rebuild() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let (color_v0, producer_gate) = graph.add_pass("RootWriter", |builder| {
            let color = builder.create_texture("Color_v0", dummy_desc());
            let gate = builder.create_texture("ProducerGate", dummy_desc());
            (MockExec, (color, gate))
        });
        let color_v1 = graph.add_pass("DeadMutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        let color_v2 = graph.add_pass("LiveReplacer", |builder| {
            builder.read_texture(producer_gate);
            let output = builder.replace_texture(color_v1, "Color_v2");
            (MockExec, output)
        });
        graph.add_pass("LateOldReader", |builder| {
            builder.read_texture(color_v0);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v2);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(
            graph.storage.in_place_hazard_compile_path,
            InPlaceHazardCompilePath::RebuiltPhysicalDependencies
        );
        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(
            names,
            ["RootWriter", "LateOldReader", "LiveReplacer", "Final"]
        );
        let replacer_dependencies: Vec<_> = graph
            .storage
            .pass_physical_dependencies(2)
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(replacer_dependencies, ["RootWriter", "LateOldReader"]);
    }

    #[test]
    fn ancestor_only_live_mutate_is_already_raw_ordered() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.add_pass("RootWriter", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        let (color_v1, relay_gate) = graph.add_pass("LiveMutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            let gate = builder.create_texture("RelayGate", dummy_desc());
            (MockExec, (output, gate))
        });
        let color_v2 = graph.add_pass("Replacer", |builder| {
            builder.read_texture(relay_gate);
            let output = builder.replace_texture(color_v1, "Color_v2");
            (MockExec, output)
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v2);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        assert_eq!(
            graph
                .storage
                .in_place_hazard_scan
                .sparse_resources()
                .expect("two-version hazard closure must stay inline"),
            [color_v0.index(), color_v1.index()]
        );
        assert!(
            !graph
                .storage
                .in_place_hazard_scan
                .resource_requires_reader_scan(0)
        );
        assert!(
            graph
                .storage
                .in_place_hazard_scan
                .resource_requires_reader_scan(1)
        );

        graph.compile_topology();

        assert_eq!(
            graph.storage.in_place_hazard_compile_path,
            InPlaceHazardCompilePath::ReusedRawDependencies
        );
        assert_eq!(graph.storage.pass_physical_dependencies(1), [0]);
        assert_eq!(graph.storage.pass_physical_dependencies(2), [1]);
    }

    #[test]
    fn raw_dependencies_cover_all_in_place_hazards_without_rebuild() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.add_pass("Writer", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        let old_reader_gate = graph.add_pass("OldReader", |builder| {
            builder.read_texture(color_v0);
            let output = builder.create_texture("OldReaderGate", dummy_desc());
            (MockExec, output)
        });
        let color_v1 = graph.add_pass("Mutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            builder.read_texture(old_reader_gate);
            (MockExec, output)
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v1);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        assert!(graph.storage.in_place_hazard_scan.is_required());
        graph.compile_topology();

        assert_eq!(
            graph.storage.in_place_hazard_compile_path,
            InPlaceHazardCompilePath::ReusedRawDependencies
        );
        let mutator_dependencies: Vec<_> = graph
            .storage
            .pass_physical_dependencies(2)
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(mutator_dependencies, ["Writer", "OldReader"]);
        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["Writer", "OldReader", "Mutator", "Final"]);

        drop(graph);
        let graph = begin_test_frame(&mut storage, &arena);
        assert!(!graph.storage.in_place_hazard_scan.is_required());
        assert_eq!(
            graph.storage.in_place_hazard_compile_path,
            InPlaceHazardCompilePath::NotRequired
        );
    }

    #[test]
    fn in_place_hazard_sparse_candidates_deduplicate_and_overflow_conservatively() {
        let mut scan = InPlaceHazardScan::new();
        for resource_index in 0..INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY {
            scan.require_resource_if(resource_index, true);
        }
        scan.require_resource_if(INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY - 1, true);
        assert_eq!(
            scan.sparse_resources()
                .expect("duplicate candidate must not overflow")
                .len(),
            INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY
        );

        scan.require_resource_if(INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY, true);
        assert!(scan.is_required());
        assert!(
            scan.sparse_resources().is_none(),
            "the first unique excess candidate must select the full-scan fallback"
        );
    }

    #[test]
    fn raw_covered_hazard_overflow_uses_full_scan_without_rebuilding() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        for _ in 0..=INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY {
            let value_v0 = graph.add_pass("OverflowWriter", |builder| {
                let output = builder.create_texture("OverflowValue_v0", dummy_desc());
                (MockExec, output)
            });
            let reader_gate = graph.add_pass("OverflowReader", |builder| {
                builder.read_texture(value_v0);
                let output = builder.create_texture("OverflowReaderGate", dummy_desc());
                (MockExec, output)
            });
            graph.add_pass("OverflowMutator", |builder| {
                let output = builder.mutate_texture(value_v0, "OverflowValue_v1");
                builder.read_texture(reader_gate);
                builder.mark_side_effect();
                (MockExec, output)
            });
        }

        assert!(graph.storage.in_place_hazard_scan.is_required());
        assert!(
            graph
                .storage
                .in_place_hazard_scan
                .sparse_resources()
                .is_none()
        );
        graph.compile_topology();

        assert_eq!(
            graph.storage.in_place_hazard_compile_path,
            InPlaceHazardCompilePath::ReusedRawDependencies
        );
        for pipeline_index in 0..=INLINE_IN_PLACE_HAZARD_RESOURCE_CAPACITY {
            let pass_base = pipeline_index * 3;
            assert_eq!(
                graph.storage.pass_physical_dependencies(pass_base + 2),
                [pass_base, pass_base + 1]
            );
        }
    }

    #[test]
    fn uncovered_in_place_hazard_preserves_full_rebuild_fallback() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.add_pass("Writer", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        let covered_reader_gate = graph.add_pass("CoveredReader", |builder| {
            builder.read_texture(color_v0);
            let output = builder.create_texture("CoveredReaderGate", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("UniqueReader", |builder| {
            builder.read_texture(color_v0);
            builder.mark_side_effect();
            (MockExec, ())
        });
        let color_v1 = graph.add_pass("Mutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            builder.read_texture(covered_reader_gate);
            (MockExec, output)
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v1);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        assert_eq!(
            graph.storage.in_place_hazard_compile_path,
            InPlaceHazardCompilePath::RebuiltPhysicalDependencies
        );
        let mutator_dependencies: Vec<_> = graph
            .storage
            .pass_physical_dependencies(3)
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(
            mutator_dependencies,
            ["Writer", "CoveredReader", "UniqueReader"]
        );
    }

    #[test]
    fn in_place_mutation_waits_for_late_old_version_reader() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.add_pass("Writer", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        let color_v1 = graph.add_pass("Mutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        graph.add_pass("OldReader", |builder| {
            builder.read_texture(color_v0);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v1);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        assert!(graph.storage.in_place_hazard_scan.is_required());

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["Writer", "OldReader", "Mutator", "Final"]);

        let mutator_dependencies: Vec<_> = graph
            .storage
            .pass_physical_dependencies(1)
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(mutator_dependencies, ["Writer", "OldReader"]);
    }

    #[test]
    fn mutation_records_war_for_old_reader_declared_before_successor() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.add_pass("Writer", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("OldReader", |builder| {
            builder.read_texture(color_v0);
            builder.mark_side_effect();
            (MockExec, ())
        });
        let color_v1 = graph.add_pass("Mutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v1);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        assert!(
            graph.storage.in_place_hazard_scan.is_required(),
            "alias creation must notice old-version readers already declared by other passes"
        );
        graph.compile_topology();

        let mutator_dependencies: Vec<_> = graph
            .storage
            .pass_physical_dependencies(2)
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(mutator_dependencies, ["Writer", "OldReader"]);
    }

    #[test]
    fn dead_old_version_reader_is_not_rooted_by_physical_hazard() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.add_pass("Writer", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        let color_v1 = graph.add_pass("Mutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        graph.add_pass("DeadOldReader", |builder| {
            builder.read_texture(color_v0);
            (MockExec, ())
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v1);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["Writer", "Mutator", "Final"]);
        assert_eq!(
            graph.storage.passes[2].reference_count, 0,
            "a physical WAR edge must not turn a logically dead reader into a DPE root"
        );
    }

    #[test]
    fn replace_skips_dead_intermediate_and_waits_for_old_reader() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);
        let color_v0 = graph.add_pass("Writer", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        let color_v1 = graph.add_pass("DeadReplace", |builder| {
            let output = builder.replace_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        let color_v2 = graph.add_pass("LiveReplace", |builder| {
            let output = builder.replace_texture(color_v1, "Color_v2");
            (MockExec, output)
        });
        let gate = graph.add_pass("Gate", |builder| {
            let output = builder.create_texture("GateValue", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("OldReader", |builder| {
            builder.read_texture(color_v0);
            builder.read_texture(gate);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.add_pass("Final", |builder| {
            builder.read_texture(color_v2);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(
            names,
            ["Writer", "Gate", "OldReader", "LiveReplace", "Final"]
        );
        assert_eq!(
            graph.storage.passes[1].reference_count, 0,
            "a replaced version with no logical reader must remain dead"
        );

        let replacement_dependencies: Vec<_> = graph
            .storage
            .pass_physical_dependencies(2)
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(replacement_dependencies, ["OldReader", "Writer"]);
    }

    #[test]
    fn in_place_ssa_rejects_multiple_successors() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let buffer_v0 = graph.add_pass("Writer", |builder| {
            let output = builder.create_buffer(
                "Buffer_v0",
                BufferDesc::new(64, wgpu::BufferUsages::STORAGE),
            );
            (MockExec, output)
        });
        let _buffer_v1 = graph.add_pass("FirstMutator", |builder| {
            let output = builder.mutate_buffer(buffer_v0, "Buffer_v1");
            (MockExec, output)
        });

        assert_panics_with("RDG in-place SSA branch", || {
            graph.add_pass("BranchMutator", |builder| {
                let output = builder.mutate_buffer(buffer_v0, "Buffer_branch");
                (MockExec, output)
            });
        });
    }

    #[test]
    fn reader_of_old_and_new_in_place_versions_is_rejected_as_a_cycle() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let color_v0 = graph.add_pass("Writer", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        let color_v1 = graph.add_pass("Mutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        graph.add_pass("ImpossibleReader", |builder| {
            builder.read_texture(color_v0);
            builder.read_texture(color_v1);
            builder.mark_side_effect();
            (MockExec, ())
        });

        assert_panics_with("Render Graph Detected Circular Dependency", || {
            graph.compile_topology();
        });
    }

    #[test]
    fn pure_forwarding_does_not_fold_source_with_version_successor() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let surface = graph.register_texture("Surface", dummy_desc(), true);
        let source = graph.add_pass("Producer", |builder| {
            let output = builder.create_texture("Source", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("Replacer", |builder| {
            let output = builder.replace_texture(source, "Source_v1");
            builder.mark_side_effect();
            (MockExec, output)
        });
        graph.add_pass("Present", |builder| {
            builder.read_texture(source);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["Producer", "Present", "Replacer"]);
        assert!(
            graph.storage.resources[source.index() as usize]
                .alias_of
                .is_none(),
            "folding must not split an in-place version chain across physical roots"
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn pure_forwarding_folds_full_replacement_source() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let prior_target = graph.register_texture("PriorTarget", dummy_desc(), false);
        let surface = graph.register_texture("Surface", dummy_desc(), true);
        let debug_output = graph.add_pass("DebugView", |builder| {
            let output = builder.replace_texture(prior_target, "DebugView_Output");
            (MockExec, output)
        });
        graph.add_pass("Present", |builder| {
            builder.read_texture(debug_output);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["DebugView"]);
        assert_eq!(graph.diagnostics().folded_passes(), 1);
        assert_eq!(
            graph.resolve_alias_root(debug_output.index() as usize),
            surface.index() as usize,
            "a full replacement can render directly into the final surface"
        );
    }

    #[test]
    fn pure_forwarding_keeps_imported_root_source_contents() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let imported = graph.import_late_external_texture("ImportedSource", dummy_desc());
        graph.add_pass("ImportedSourceWriter", |builder| {
            builder.write_texture(imported);
            (MockExec, ())
        });
        let surface = graph.import_late_external_texture("Surface", dummy_desc());
        graph.add_pass("Present", |builder| {
            builder.read_texture(imported);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["ImportedSourceWriter", "Present"]);
        assert!(
            graph.storage.resources[imported.index() as usize]
                .alias_of
                .is_none(),
            "an imported root must retain the backing its producer may Load"
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn pure_forwarding_still_folds_imported_source_replacement() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let imported = graph.import_late_external_texture("ImportedSource", dummy_desc());
        let replacement = graph.add_pass("ImportedSourceReplacement", |builder| {
            let output = builder.replace_texture(imported, "ImportedSource_Replaced");
            (MockExec, output)
        });
        let surface = graph.import_late_external_texture("Surface", dummy_desc());
        graph.add_pass("Present", |builder| {
            builder.read_texture(replacement);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["ImportedSourceReplacement"]);
        assert_eq!(graph.diagnostics().folded_passes(), 1);
        assert_eq!(
            graph.resolve_alias_root(replacement.index() as usize),
            surface.index() as usize,
            "an explicit replacement remains safe to redirect onto the final surface"
        );
    }

    #[test]
    fn pure_forwarding_does_not_fold_load_preserving_version() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let surface = graph.register_texture("Surface", dummy_desc(), true);
        let color_v0 = graph.add_pass("Producer", |builder| {
            let output = builder.create_texture("Color_v0", dummy_desc());
            (MockExec, output)
        });
        let color_v1 = graph.add_pass("LoadPreservingMutator", |builder| {
            let output = builder.mutate_texture(color_v0, "Color_v1");
            (MockExec, output)
        });
        graph.add_pass("Present", |builder| {
            builder.read_texture(color_v1);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });

        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&pass_index| graph.storage.passes[pass_index].name)
            .collect();
        assert_eq!(names, ["Producer", "LoadPreservingMutator", "Present"]);
        assert_eq!(
            graph.storage.resources[color_v1.index() as usize].alias_of,
            Some(color_v0.erase()),
            "a load-preserving version must remain on its predecessor's physical root"
        );
        assert_eq!(graph.diagnostics().folded_passes(), 0);
    }

    #[test]
    fn after_submit_hooks_run_once_for_live_passes_only() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct SubmitProbe<'a>(&'a AtomicUsize);

        impl<'a> PassNode<'a> for SubmitProbe<'a> {
            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

            fn after_submit(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let live_submissions = AtomicUsize::new(0);
        let dead_submissions = AtomicUsize::new(0);
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        graph.add_pass("Dead_Submit_Probe", |_builder| {
            (SubmitProbe(&dead_submissions), ())
        });
        graph.add_pass("Live_Submit_Probe", |builder| {
            builder.mark_side_effect();
            (SubmitProbe(&live_submissions), ())
        });

        graph.compile_topology();
        let gpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("after-submit hook test encoder"),
            });
        let receipt = graph
            .submit_command_buffer(&gpu.queue, encoder.finish())
            .expect("live hook graph submission must succeed");

        assert_eq!(live_submissions.load(Ordering::Relaxed), 0);
        assert_eq!(dead_submissions.load(Ordering::Relaxed), 0);

        let mut persistent_buffers = PersistentBufferRegistry::new();
        let mut histories = HistoryRegistry::new();
        let publications = graph
            .publish_submitted_graph(receipt, &mut persistent_buffers, &mut histories, None)
            .expect("current graph receipt must authorize publication");
        assert!(publications.persistent_buffers.is_ok());
        assert!(publications.after_submit_panic.is_none());
        assert_eq!(live_submissions.load(Ordering::Relaxed), 1);
        assert_eq!(dead_submissions.load(Ordering::Relaxed), 0);

        let second_encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("duplicate after-submit hook test encoder"),
            });
        assert!(matches!(
            graph.submit_command_buffer(&gpu.queue, second_encoder.finish()),
            Err(PersistentBufferCommitFailure::InvalidSubmissionReceipt)
        ));
        assert_eq!(live_submissions.load(Ordering::Relaxed), 1);
        assert_eq!(dead_submissions.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn no_buffer_receipt_is_exact_to_its_graph_attempt() {
        let gpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");

        let mut first_storage = GraphStorage::new();
        let first_arena = FrameArena::new();
        let foreign_receipt = {
            let mut graph = begin_test_frame(&mut first_storage, &first_arena);
            graph.add_pass("Foreign_Live", |builder| {
                builder.mark_side_effect();
                (MockExec, ())
            });
            graph.compile_topology();
            let encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("foreign no-buffer receipt encoder"),
                });
            graph
                .submit_command_buffer(&gpu.queue, encoder.finish())
                .expect("foreign graph submission must succeed")
        };

        let mut second_storage = GraphStorage::new();
        let second_arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut second_storage, &second_arena);
        graph.add_pass("Current_Live", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology();
        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("current no-buffer receipt encoder"),
            });
        let current_receipt = graph
            .submit_command_buffer(&gpu.queue, encoder.finish())
            .expect("current graph submission must succeed");
        let mut persistent_buffers = PersistentBufferRegistry::new();
        let mut histories = HistoryRegistry::new();

        assert!(matches!(
            graph.publish_submitted_graph(
                foreign_receipt,
                &mut persistent_buffers,
                &mut histories,
                None,
            ),
            Err(InvalidSubmittedGraphReceipt)
        ));
        assert_eq!(
            graph.storage.submission_phase,
            GraphSubmissionPhase::Submitted,
            "a foreign receipt must not consume current publication authority"
        );

        graph
            .publish_submitted_graph(
                current_receipt,
                &mut persistent_buffers,
                &mut histories,
                None,
            )
            .expect("current no-buffer receipt must remain valid");
        assert_eq!(
            graph.storage.submission_phase,
            GraphSubmissionPhase::PublicationConsumed
        );
    }

    #[test]
    fn submitted_graph_publication_authority_is_one_shot() {
        let gpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        graph.add_pass("OneShot_Live", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology();
        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("one-shot receipt encoder"),
            });
        let receipt = graph
            .submit_command_buffer(&gpu.queue, encoder.finish())
            .expect("one-shot graph submission must succeed");
        let replay = SubmittedGraphReceipt {
            graph_attempt: receipt.graph_attempt,
            persistent_buffer_attempt: receipt.persistent_buffer_attempt,
        };
        let mut persistent_buffers = PersistentBufferRegistry::new();
        let mut histories = HistoryRegistry::new();

        graph
            .publish_submitted_graph(receipt, &mut persistent_buffers, &mut histories, None)
            .expect("first publication must consume the receipt");
        assert!(matches!(
            graph.publish_submitted_graph(replay, &mut persistent_buffers, &mut histories, None,),
            Err(InvalidSubmittedGraphReceipt)
        ));
    }

    #[test]
    fn history_registration_is_canonical_and_partial_liveness_skips_atomically() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingHook<'a>(&'a AtomicUsize);

        impl PassNode<'_> for CountingHook<'_> {
            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

            fn after_submit(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let gpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");

        let mut histories = HistoryRegistry::new();
        let set = histories.create_set();
        let plan = histories.plan_set(set, [dummy_desc()], 1, false);
        let hook_attempts = AtomicUsize::new(0);
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        {
            let mut graph = begin_test_frame(&mut storage, &arena);
            let history = graph.import_persistent_texture("Canonical_History", plan.next[0]);
            graph.add_pass("Canonical_History_Writer", |builder| {
                builder.write_texture(history);
                builder.mark_side_effect();
                (CountingHook(&hook_attempts), ())
            });
            graph.register_history_commit(plan.commit, &[history]);
            graph.register_history_commit(plan.commit, &[history]);
            assert_eq!(graph.storage.history_commit_requests.len(), 1);
            graph.compile_topology();

            let receipt = submit_empty_test_graph(&mut graph, &gpu, "canonical history submission");
            let mut persistent_buffers = PersistentBufferRegistry::new();
            let publications = graph
                .publish_submitted_graph(receipt, &mut persistent_buffers, &mut histories, None)
                .expect("canonical history receipt must publish");
            assert_eq!(publications.histories, Ok(()));
        }
        assert_eq!(hook_attempts.load(Ordering::Relaxed), 1);
        assert!(histories.plan_set(set, [dummy_desc()], 2, false).valid);

        let mut histories = HistoryRegistry::new();
        let set = histories.create_set();
        let plan = histories.plan_set(set, [dummy_desc(), dummy_desc()], 1, false);
        let hook_attempts = AtomicUsize::new(0);
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        {
            let mut graph = begin_test_frame(&mut storage, &arena);
            let live = graph.import_persistent_texture("Live_History_Member", plan.next[0]);
            let dead = graph.import_persistent_texture("Dead_History_Member", plan.next[1]);
            graph.add_pass("Live_History_Writer", |builder| {
                builder.write_texture(live);
                builder.mark_side_effect();
                (CountingHook(&hook_attempts), ())
            });
            graph.add_pass("Dead_History_Writer", |builder| {
                builder.write_texture(dead);
                (MockExec, ())
            });
            graph.register_history_commit(plan.commit, &[live, dead]);
            graph.compile_topology();
            assert_eq!(
                graph
                    .storage
                    .execution_queue
                    .iter()
                    .map(|&index| graph.storage.passes[index].name)
                    .collect::<Vec<_>>(),
                ["Live_History_Writer"]
            );

            let receipt =
                submit_empty_test_graph(&mut graph, &gpu, "partial live history submission");
            let mut persistent_buffers = PersistentBufferRegistry::new();
            let publications = graph
                .publish_submitted_graph(receipt, &mut persistent_buffers, &mut histories, None)
                .expect("partial history receipt must still be consumed");
            assert_eq!(publications.histories, Ok(()));
        }
        assert_eq!(hook_attempts.load(Ordering::Relaxed), 1);
        assert!(
            !histories
                .plan_set(set, [dummy_desc(), dummy_desc()], 2, false)
                .valid,
            "a partially-live history group must remain wholly unpublished"
        );
    }

    #[test]
    fn stale_texture_publications_and_mipmap_drift_complete_forward_hooks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingHook<'a>(&'a AtomicUsize);

        impl PassNode<'_> for CountingHook<'_> {
            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

            fn after_submit(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let gpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let mut histories = HistoryRegistry::new();
        let history_set = histories.create_set();
        let history_plan = histories.plan_set(history_set, [dummy_desc()], 1, false);
        let cache = histories.create_cache();
        let cache_key = CacheKey::new(91);
        let cache_spec = PersistentTextureSpec::default_view(dummy_desc());
        let cache_plan = histories.plan_cache(cache, cache_key, [cache_spec], 1);
        let hook_attempts = AtomicUsize::new(0);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let history = graph.import_persistent_texture("Stale_History", history_plan.next[0]);
        let cached = graph.import_persistent_texture("Stale_Cache", cache_plan.textures[0]);
        graph.add_pass("Stale_Texture_Writer", |builder| {
            builder.write_texture(history);
            builder.write_texture(cached);
            builder.mark_side_effect();
            (CountingHook(&hook_attempts), ())
        });
        graph.register_history_commit(history_plan.commit, &[history]);
        graph.register_cache_commit(
            cache_plan.commit.expect("invalid cache needs publication"),
            &[cached],
        );
        graph.compile_topology();
        assert!(graph.finalize_persistent_cache_attempts_after_dpe(&mut histories));

        let mipmap_batch = MipmapBatchId::from_index(graph.storage.mipmap_batches.len());
        graph
            .storage
            .mipmap_batches
            .push(Some(MipmapRequestBatch::new(Vec::new())));
        assert_eq!(
            graph.storage.commit_submitted_mipmap_batch(mipmap_batch),
            Err(MipmapPublicationFailure::NotEncoded)
        );

        let receipt =
            submit_empty_test_graph(&mut graph, &gpu, "stale texture publication submission");
        let _ = histories.plan_set(history_set, [dummy_desc()], 2, false);
        let _ = histories.plan_cache(cache, cache_key, [cache_spec], 2);

        let mut persistent_buffers = PersistentBufferRegistry::new();
        let publications = graph
            .publish_submitted_graph(
                receipt,
                &mut persistent_buffers,
                &mut histories,
                Some(mipmap_batch),
            )
            .expect("registry drift must not invalidate receipt authority");
        assert_eq!(
            publications.mipmap_batch,
            Some(Err(MipmapPublicationFailure::AlreadyConsumed))
        );
        assert_eq!(
            publications.histories,
            Err(HistoryPublicationFailure::RegistryStateDrift)
        );
        assert_eq!(
            publications.cache_publications,
            Err(CachePublicationFailure::RegistryStateDrift)
        );
        assert_eq!(hook_attempts.load(Ordering::Relaxed), 1);
        assert!(publications.after_submit_panic.is_none());
    }

    #[test]
    fn persistent_buffer_failure_does_not_strand_history_or_hooks() {
        use crate::graph::core::persistent_buffer::PersistentBufferSpec;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct SubmitProbe<'a>(&'a AtomicUsize);

        impl PassNode<'_> for SubmitProbe<'_> {
            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

            fn after_submit(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let gpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let mut persistent_buffers = PersistentBufferRegistry::new();
        let buffer_id = persistent_buffers.create_buffer();
        let buffer_desc = BufferDesc::new(
            256,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let buffer_plan = persistent_buffers
            .plan_buffer(
                buffer_id,
                1,
                1,
                PersistentBufferSpec::new(buffer_desc, 1, 16),
            )
            .expect("persistent Buffer plan must succeed");
        let mut histories = HistoryRegistry::new();
        let history_set = histories.create_set();
        let history_plan = histories.plan_set(history_set, [dummy_desc()], 1, false);
        let hook_attempts = AtomicUsize::new(0);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let persistent = graph.import_persistent_buffer("Failing_Persistent", buffer_plan);
        let history = graph.import_persistent_texture("Independent_History", history_plan.next[0]);
        graph.add_pass("Persistent_And_History_Writer", |builder| {
            builder.write_buffer(persistent);
            builder.write_texture(history);
            (MockExec, ())
        });
        graph.add_pass("Independent_Submit_Hook", |builder| {
            builder.read_buffer(persistent);
            builder.read_texture(history);
            builder.mark_side_effect();
            (SubmitProbe(&hook_attempts), ())
        });
        let group = graph.register_persistent_buffer_commit_group(&[(
            buffer_plan
                .commit
                .expect("new persistent Buffer needs publication"),
            persistent,
        )]);
        graph.register_history_commit(history_plan.commit, &[history]);
        graph.compile_topology();
        graph
            .materialize_live_persistent_buffers(&mut persistent_buffers, &gpu.device)
            .expect("live persistent Buffer materialization must succeed");
        graph
            .persistent_buffer_commit_tracker()
            .mark_encoded_with_coverage(group, PersistentBufferWriteCoverage::Full);

        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("persistent Buffer publication failure encoder"),
            });
        let receipt = graph
            .submit_command_buffer(&gpu.queue, encoder.finish())
            .expect("graph submission must succeed before registry drift");
        assert!(persistent_buffers.remove_buffer(buffer_id));

        let publications = graph
            .publish_submitted_graph(receipt, &mut persistent_buffers, &mut histories, None)
            .expect("registry drift must not invalidate submission authority");
        assert_eq!(
            publications.persistent_buffers,
            Err(PersistentBufferCommitFailure::UnknownOrRetired)
        );
        assert_eq!(hook_attempts.load(Ordering::Relaxed), 1);
        assert!(
            histories
                .plan_set(history_set, [dummy_desc()], 2, false)
                .valid,
            "persistent Buffer drift must not strand independent history publication"
        );
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn panicking_after_submit_hook_complete_forwards_publication_and_remaining_hooks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct PanickingSubmitProbe<'a>(&'a AtomicUsize, &'static str);

        impl PassNode<'_> for PanickingSubmitProbe<'_> {
            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

            fn after_submit(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
                std::panic::panic_any(self.1);
            }
        }

        struct PanicOnDrop;

        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("secondary panic payload must not be dropped");
            }
        }

        struct DropBombSubmitProbe<'a>(&'a AtomicUsize);

        impl PassNode<'_> for DropBombSubmitProbe<'_> {
            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

            fn after_submit(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
                std::panic::panic_any(PanicOnDrop);
            }
        }

        struct CountingSubmitProbe<'a>(&'a AtomicUsize);

        impl PassNode<'_> for CountingSubmitProbe<'_> {
            fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}

            fn after_submit(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let gpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let first_hook_attempts = AtomicUsize::new(0);
        let second_hook_attempts = AtomicUsize::new(0);
        let later_hook_attempts = AtomicUsize::new(0);
        let mut histories = HistoryRegistry::new();
        let history_set = histories.create_set();
        let history_plan = histories.plan_set(history_set, [dummy_desc()], 1, false);
        let cache = histories.create_cache();
        let cache_key = CacheKey::new(77);
        let cache_spec = PersistentTextureSpec::default_view(dummy_desc());
        let cache_plan = histories.plan_cache(cache, cache_key, [cache_spec], 1);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let history = graph.import_persistent_texture("Hook_History", history_plan.next[0]);
        let cached = graph.import_persistent_texture("Hook_Cache", cache_plan.textures[0]);
        let output = graph.register_texture("Hook_Output", dummy_desc(), true);
        graph.add_pass("Panicking_After_Submit", |builder| {
            builder.write_texture(history);
            builder.write_texture(cached);
            builder.write_texture(output);
            (
                PanickingSubmitProbe(&first_hook_attempts, "first hook payload"),
                (),
            )
        });
        graph.add_pass("Second_Panicking_After_Submit", |builder| {
            builder.mark_side_effect();
            (DropBombSubmitProbe(&second_hook_attempts), ())
        });
        graph.add_pass("Later_After_Submit", |builder| {
            builder.mark_side_effect();
            (CountingSubmitProbe(&later_hook_attempts), ())
        });
        graph.register_history_commit(history_plan.commit, &[history]);
        graph.register_cache_commit(
            cache_plan.commit.expect("invalid cache needs publication"),
            &[cached],
        );
        graph.compile_topology();
        assert!(graph.finalize_persistent_cache_attempts_after_dpe(&mut histories));

        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("panicking after-submit hook encoder"),
            });
        let receipt = graph
            .submit_command_buffer(&gpu.queue, encoder.finish())
            .expect("hook graph submission must succeed");
        assert_eq!(first_hook_attempts.load(Ordering::Relaxed), 0);
        assert_eq!(second_hook_attempts.load(Ordering::Relaxed), 0);
        assert_eq!(later_hook_attempts.load(Ordering::Relaxed), 0);

        let mut persistent_buffers = PersistentBufferRegistry::new();
        let mut publications = graph
            .publish_submitted_graph(receipt, &mut persistent_buffers, &mut histories, None)
            .expect("hook graph receipt must authorize publication");
        assert!(publications.persistent_buffers.is_ok());
        assert_eq!(
            publications
                .cache_publications
                .as_ref()
                .expect("cache publication must succeed")
                .len(),
            1
        );
        assert_eq!(first_hook_attempts.load(Ordering::Relaxed), 1);
        assert_eq!(second_hook_attempts.load(Ordering::Relaxed), 1);
        assert_eq!(later_hook_attempts.load(Ordering::Relaxed), 1);
        assert!(
            histories
                .plan_set(history_set, [dummy_desc()], 2, false)
                .valid
        );
        assert!(
            histories
                .plan_cache(cache, cache_key, [cache_spec], 2)
                .valid
        );

        let deferred = publications
            .after_submit_panic
            .take()
            .expect("panicking hook must return deferred unwind authority");
        assert_eq!(deferred.panic_count, 2);
        assert_eq!(deferred.first_pass_name, "Panicking_After_Submit");
        assert_eq!(
            deferred.payload.downcast_ref::<&'static str>(),
            Some(&"first hook payload"),
            "complete-forward must retain the first hook's payload"
        );
        let resumed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            std::panic::resume_unwind(deferred.payload);
        }));
        assert!(
            resumed.is_err(),
            "deferred hook panic must remain resumable"
        );
    }

    #[test]
    fn test_buffer_resource_lifetime_deduction() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);

        let visible_instances = graph.add_pass("Cull", |builder| {
            let out = builder.create_buffer(
                "VisibleInstances",
                BufferDesc::new(4097, wgpu::BufferUsages::STORAGE),
            );
            (MockExec, out)
        });

        let draw_indirect = graph.add_pass("BuildIndirect", |builder| {
            builder.read_buffer(visible_instances);
            let out = builder.create_buffer(
                "DrawIndirect",
                BufferDesc::new(16, wgpu::BufferUsages::STORAGE),
            );
            (MockExec, out)
        });

        graph.add_pass("Draw", |builder| {
            builder.read_buffer(visible_instances);
            builder.read_buffer(draw_indirect);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        let visible_res = &graph.storage.resources[visible_instances.index() as usize];
        assert_eq!(visible_res.class(), ResourceClass::Buffer);
        assert_eq!(visible_res.buffer_desc().logical_size, 4097);
        assert_eq!(visible_res.first_use, 0);
        assert_eq!(visible_res.last_use, 2);

        let indirect_res = &graph.storage.resources[draw_indirect.index() as usize];
        assert_eq!(indirect_res.class(), ResourceClass::Buffer);
        assert_eq!(indirect_res.first_use, 1);
        assert_eq!(indirect_res.last_use, 2);
    }

    #[test]
    fn persistent_imports_deduplicate_without_becoming_dpe_roots() {
        let mut histories = HistoryRegistry::new();
        let set = histories.create_set();
        let plan = histories.plan_set(set, [dummy_desc()], 1, false);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let first = graph.import_persistent_texture("History", plan.next[0]);
        let repeated = graph.import_persistent_texture("HistoryAgain", plan.next[0]);
        assert_eq!(first, repeated);

        graph.add_pass("HistoryOnly", |builder| {
            builder.write_texture(first);
            (MockExec, ())
        });
        graph.register_history_commit(plan.commit, &[first]);
        graph.compile_topology();

        assert!(graph.storage.execution_queue.is_empty());
        graph
            .commit_histories_for_test(&mut histories)
            .expect("test history publication must succeed");
        assert!(!histories.plan_set(set, [dummy_desc()], 2, false).valid);
    }

    #[test]
    fn cache_publication_registration_does_not_seed_dpe_liveness() {
        let mut registry = HistoryRegistry::new();
        let cache = registry.create_cache();
        let plan = registry.plan_cache(
            cache,
            CacheKey::new(1),
            [PersistentTextureSpec::default_view(dummy_desc())],
            1,
        );

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let texture = graph.import_persistent_texture("Cache", plan.textures[0]);
        graph.add_pass("CacheOnly", |builder| {
            builder.write_texture(texture);
            (MockExec, ())
        });
        graph.register_cache_commit(
            plan.commit.expect("invalid cache needs a token"),
            &[texture],
        );
        graph.compile_topology();

        assert!(graph.storage.execution_queue.is_empty());
        assert!(!graph.finalize_persistent_cache_attempts_after_dpe(&mut registry));
        assert!(
            graph
                .commit_caches_after_submit(&mut registry)
                .expect("dead cache publication must remain a valid no-op")
                .is_empty()
        );
        assert!(
            !registry
                .plan_cache(
                    cache,
                    CacheKey::new(1),
                    [PersistentTextureSpec::default_view(dummy_desc())],
                    2,
                )
                .valid
        );
    }

    #[test]
    fn partial_cache_replacement_cannot_be_rolled_back_by_a_later_dead_attempt() {
        let mut registry = HistoryRegistry::new();
        let cache = registry.create_cache();
        let published_key = CacheKey::new(1);
        let replacement_key = CacheKey::new(2);
        let spec = PersistentTextureSpec::default_view(dummy_desc());
        let published = registry.plan_cache(cache, published_key, [spec, spec], 1);
        assert!(
            registry
                .commit_cache(
                    published.commit.expect("initial cache needs a token"),
                    &published.textures.map(|texture| texture.id),
                )
                .is_some()
        );

        let replacement = registry.plan_cache(cache, replacement_key, [spec, spec], 2);
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        {
            let mut graph = begin_test_frame(&mut storage, &arena);
            let replacement_a =
                graph.import_persistent_texture("ReplacementA", replacement.textures[0]);
            let replacement_b =
                graph.import_persistent_texture("ReplacementB", replacement.textures[1]);
            let output = graph.register_texture("Output", dummy_desc(), true);
            graph.add_pass("LiveReplacementWriter", |builder| {
                builder.write_texture(replacement_a);
                (MockExec, ())
            });
            graph.add_pass("DeadReplacementWriter", |builder| {
                builder.write_texture(replacement_b);
                (MockExec, ())
            });
            graph.add_pass("ConsumeReplacement", |builder| {
                builder.read_texture(replacement_a);
                builder.write_texture(output);
                (MockExec, ())
            });
            graph.register_cache_commit(
                replacement.commit.expect("replacement needs a token"),
                &[replacement_a, replacement_b],
            );
            graph.compile_topology();
            graph.finalize_persistent_cache_attempts_after_dpe(&mut registry);
            assert!(
                graph
                    .commit_caches_after_submit(&mut registry)
                    .expect("partial cache publication must skip atomically")
                    .is_empty()
            );
        }

        let dead_attempt = registry.plan_cache(cache, replacement_key, [spec, spec], 3);
        {
            let mut graph = begin_test_frame(&mut storage, &arena);
            let replacement_a =
                graph.import_persistent_texture("ReplacementA", dead_attempt.textures[0]);
            let replacement_b =
                graph.import_persistent_texture("ReplacementB", dead_attempt.textures[1]);
            graph.add_pass("DeadReplacementWriter", |builder| {
                builder.write_texture(replacement_a);
                builder.write_texture(replacement_b);
                (MockExec, ())
            });
            graph.register_cache_commit(
                dead_attempt.commit.expect("invalid cache needs a token"),
                &[replacement_a, replacement_b],
            );
            graph.compile_topology();
            graph.finalize_persistent_cache_attempts_after_dpe(&mut registry);
            assert!(graph.storage.execution_queue.is_empty());
            assert!(
                graph
                    .commit_caches_after_submit(&mut registry)
                    .expect("dead cache publication must remain a valid no-op")
                    .is_empty()
            );
        }

        assert!(!registry.is_cache_valid(cache, published_key));
        assert!(
            !registry
                .plan_cache(cache, replacement_key, [spec, spec], 4)
                .valid
        );
    }

    #[test]
    fn live_reader_of_an_invalid_replacement_forfeits_rollback() {
        let context = pollster::block_on(WgpuContext::new_headless(
            &crate::settings::RendererInitConfig::default(),
            &crate::settings::RendererSettings::default(),
            2,
            2,
            None,
        ))
        .expect("headless context init failed");

        for register_publication in [false, true] {
            let mut registry = HistoryRegistry::new();
            let cache = registry.create_cache();
            let published_key = CacheKey::new(1);
            let replacement_key = CacheKey::new(2);
            let published_spec = PersistentTextureSpec::default_view(dummy_desc());
            let published = registry.plan_cache(cache, published_key, [published_spec], 1);
            registry.materialize_texture(
                &context.device,
                "Published",
                published.textures[0].id,
                published_spec,
            );
            let published_view = registry.get_texture_view(published.textures[0].id).id();
            assert!(
                registry
                    .commit_cache(
                        published.commit.expect("initial cache needs a token"),
                        &[published.textures[0].id],
                    )
                    .is_some()
            );

            let replacement_spec = PersistentTextureSpec::default_view(TextureDesc::new_2d(
                2,
                2,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ));
            let replacement = registry.plan_cache(cache, replacement_key, [replacement_spec], 2);
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            {
                let mut graph = begin_test_frame(&mut storage, &arena);
                let texture =
                    graph.import_persistent_texture("Replacement", replacement.textures[0]);
                let output = graph.register_texture("Output", dummy_desc(), true);
                if register_publication {
                    graph.register_cache_commit(
                        replacement.commit.expect("replacement needs a token"),
                        &[texture],
                    );
                }
                assert_panics_with(
                    "persistent Texture materialization requires a compiled graph",
                    || {
                        graph.materialize_live_persistent_textures(&mut registry, &context.device);
                    },
                );
                assert!(!registry.is_cache_valid(cache, published_key));
                assert!(!registry.is_cache_valid(cache, replacement_key));
                graph.add_pass("ReadInvalidReplacement", |builder| {
                    builder.read_texture(texture);
                    builder.write_texture(output);
                    (MockExec, ())
                });
                graph.compile_topology();
                graph.materialize_live_persistent_textures(&mut registry, &context.device);
                graph.materialize_live_persistent_textures(&mut registry, &context.device);
                assert!(!registry.is_cache_valid(cache, published_key));
                assert!(!registry.is_cache_valid(cache, replacement_key));
                assert_ne!(
                    published_view,
                    registry.get_texture_view(replacement.textures[0].id).id(),
                    "the live reader replaced the original physical texture"
                );
                // Abandon this attempt before submit, with or without a registered
                // publication. Physical materialization has already happened.
            }

            let dead_attempt = registry.plan_cache(cache, replacement_key, [replacement_spec], 3);
            let mut graph = begin_test_frame(&mut storage, &arena);
            let texture =
                graph.import_persistent_texture("DeadReplacement", dead_attempt.textures[0]);
            graph.register_cache_commit(
                dead_attempt.commit.expect("replacement is still invalid"),
                &[texture],
            );
            graph.compile_topology();
            graph.materialize_live_persistent_textures(&mut registry, &context.device);
            assert!(
                graph
                    .commit_caches_after_submit(&mut registry)
                    .expect("dead replacement must not publish")
                    .is_empty()
            );
            assert!(
                !registry.is_cache_valid(cache, published_key),
                "an abandoned live reader must not revive metadata for the destroyed texture (registered: {register_publication})"
            );
        }
    }

    #[test]
    #[should_panic(expected = "writer set does not match canonical members")]
    fn cache_finalization_rejects_a_writer_set_that_omits_a_live_member() {
        let mut registry = HistoryRegistry::new();
        let cache = registry.create_cache();
        let published_key = CacheKey::new(1);
        let replacement_key = CacheKey::new(2);
        let spec = PersistentTextureSpec::default_view(dummy_desc());
        let published = registry.plan_cache(cache, published_key, [spec, spec], 1);
        assert!(
            registry
                .commit_cache(
                    published.commit.expect("initial cache needs a token"),
                    &published.textures.map(|texture| texture.id),
                )
                .is_some()
        );
        let replacement = registry.plan_cache(cache, replacement_key, [spec, spec], 2);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let reported_writer =
            graph.import_persistent_texture("ReportedWriter", replacement.textures[0]);
        let omitted_live_member =
            graph.import_persistent_texture("OmittedLiveMember", replacement.textures[1]);
        let output = graph.register_texture("Output", dummy_desc(), true);
        graph.add_pass("DeadReportedWriter", |builder| {
            builder.write_texture(reported_writer);
            (MockExec, ())
        });
        graph.add_pass("ReadOmittedMember", |builder| {
            builder.read_texture(omitted_live_member);
            builder.write_texture(output);
            (MockExec, ())
        });
        graph.register_cache_commit(
            replacement.commit.expect("replacement needs a token"),
            &[reported_writer],
        );
        graph.compile_topology();

        assert_eq!(
            graph.storage.resources[reported_writer.index() as usize].first_use,
            usize::MAX
        );
        assert_ne!(
            graph.storage.resources[omitted_live_member.index() as usize].first_use,
            usize::MAX
        );
        graph.finalize_persistent_cache_attempts_after_dpe(&mut registry);
    }

    #[test]
    fn demanded_cache_writer_publishes_after_submit_with_typed_receipt() {
        let mut registry = HistoryRegistry::new();
        let cache = registry.create_cache();
        let key = CacheKey::new(42);
        let specs = [
            PersistentTextureSpec::default_view(dummy_desc()),
            PersistentTextureSpec::default_view(dummy_desc()),
        ];
        let plan = registry.plan_cache(cache, key, specs, 1);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let cache_a = graph.import_persistent_texture("CacheA", plan.textures[0]);
        let cache_b = graph.import_persistent_texture("CacheB", plan.textures[1]);
        let output = graph.register_texture("Output", dummy_desc(), true);
        graph.add_pass("PopulateCache", |builder| {
            builder.write_texture(cache_a);
            builder.write_texture(cache_b);
            (MockExec, ())
        });
        graph.add_pass("ConsumeCache", |builder| {
            builder.read_texture(cache_a);
            builder.write_texture(output);
            (MockExec, ())
        });
        let token = plan.commit.expect("invalid cache needs a token");
        graph.register_cache_commit(token, &[cache_a, cache_b]);
        graph.register_cache_commit(token, &[cache_b, cache_a]);
        graph.compile_topology();
        graph.finalize_persistent_cache_attempts_after_dpe(&mut registry);

        let receipts = graph
            .commit_caches_after_submit(&mut registry)
            .expect("canonical cache publication must succeed");
        assert_eq!(
            receipts.as_slice(),
            &[CachePublicationReceipt {
                cache_id: cache,
                key,
                epoch: plan.epoch,
                generation: token.generation,
                attempt_serial: 1,
            }]
        );
        assert!(registry.plan_cache(cache, key, specs, 2).valid);
    }

    #[test]
    fn persistent_cache_rejects_invalid_registration_and_publication_phase_transitions() {
        let skipped_finalization = {
            let mut registry = HistoryRegistry::new();
            let cache = registry.create_cache();
            let spec = PersistentTextureSpec::default_view(dummy_desc());
            let plan = registry.plan_cache(cache, CacheKey::new(1), [spec], 1);

            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let texture = graph.import_persistent_texture("Cache", plan.textures[0]);
            let output = graph.register_texture("Output", dummy_desc(), true);
            graph.add_pass("Populate", |builder| {
                builder.write_texture(texture);
                (MockExec, ())
            });
            graph.add_pass("Consume", |builder| {
                builder.read_texture(texture);
                builder.write_texture(output);
                (MockExec, ())
            });
            graph.register_cache_commit(
                plan.commit.expect("invalid cache needs a token"),
                &[texture],
            );
            graph.compile_topology();

            graph.commit_caches_after_submit(&mut registry)
        };
        assert_eq!(
            skipped_finalization,
            Err(CachePublicationFailure::NotFinalizedBeforeSubmit)
        );

        let conflicting_attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut registry = HistoryRegistry::new();
            let cache = registry.create_cache();
            let spec = PersistentTextureSpec::default_view(dummy_desc());
            let first = registry.plan_cache(cache, CacheKey::new(1), [spec], 1);
            let second = registry.plan_cache(cache, CacheKey::new(1), [spec], 2);

            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let texture = graph.import_persistent_texture("Cache", second.textures[0]);
            graph.register_cache_commit(
                first.commit.expect("first attempt needs a token"),
                &[texture],
            );
            graph.register_cache_commit(
                second.commit.expect("second attempt needs a token"),
                &[texture],
            );
        }))
        .expect_err("one graph must reject two attempt tokens for the same cache");
        let conflicting_attempt = conflicting_attempt
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| conflicting_attempt.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(conflicting_attempt.contains("cache ID registered with conflicting commit tokens"));
    }

    #[test]
    fn valid_cache_is_read_only_and_partial_refresh_stays_invalid() {
        let mut registry = HistoryRegistry::new();
        let cache = registry.create_cache();
        let key = CacheKey::new(8);
        let spec = PersistentTextureSpec::default_view(dummy_desc());
        let initial = registry.plan_cache(cache, key, [spec, spec], 1);
        assert!(
            registry
                .commit_cache(
                    initial.commit.expect("invalid cache needs a token"),
                    &initial.textures.map(|texture| texture.id),
                )
                .is_some()
        );

        let valid = registry.plan_cache(cache, key, [spec, spec], 2);
        assert!(valid.valid);
        assert!(valid.commit.is_none(), "valid caches must be read-only");
        assert!(registry.invalidate_cache(cache));
        let refresh = registry.plan_cache(cache, key, [spec, spec], 2);
        assert!(!refresh.valid);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let refresh_a = graph.import_persistent_texture("RefreshA", refresh.textures[0]);
        let refresh_b = graph.import_persistent_texture("RefreshB", refresh.textures[1]);
        let output = graph.register_texture("Output", dummy_desc(), true);
        graph.add_pass("LiveRefreshWriter", |builder| {
            builder.write_texture(refresh_a);
            (MockExec, ())
        });
        graph.add_pass("DeadRefreshWriter", |builder| {
            builder.write_texture(refresh_b);
            (MockExec, ())
        });
        graph.add_pass("ConsumeRefresh", |builder| {
            builder.read_texture(refresh_a);
            builder.write_texture(output);
            (MockExec, ())
        });
        graph.register_cache_commit(
            refresh.commit.expect("invalid cache needs a token"),
            &[refresh_a, refresh_b],
        );
        graph.compile_topology();
        graph.finalize_persistent_cache_attempts_after_dpe(&mut registry);

        assert!(
            graph
                .commit_caches_after_submit(&mut registry)
                .expect("partial cache refresh must skip atomically")
                .is_empty()
        );
        let next = registry.plan_cache(cache, key, [spec, spec], 3);
        assert!(!next.valid);
        assert!(next.commit.is_some());
    }

    #[test]
    #[should_panic(expected = "conflicting specifications")]
    fn persistent_import_dedup_rejects_a_different_canonical_view() {
        let mut registry = HistoryRegistry::new();
        let cache = registry.create_cache();
        let plan = registry.plan_cache(
            cache,
            CacheKey::new(1),
            [PersistentTextureSpec::default_view(dummy_desc())],
            1,
        );
        let conflicting = PersistentTextureRef {
            id: plan.textures[0].id,
            spec: PersistentTextureSpec::new(
                dummy_desc(),
                Some(wgpu::TextureViewDimension::D2Array),
            ),
        };

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let _ = graph.import_persistent_texture("Default", plan.textures[0]);
        let _ = graph.import_persistent_texture("Conflicting", conflicting);
    }

    #[test]
    fn pure_forwarding_does_not_contract_logical_import_sources() {
        let mut histories = HistoryRegistry::new();
        let set = histories.create_set();
        let plan = histories.plan_set(set, [dummy_desc()], 1, false);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let history = graph.import_persistent_texture("History", plan.next[0]);
        let surface = graph.register_texture("Surface", dummy_desc(), true);

        graph.add_pass("Temporal", |builder| {
            builder.write_texture(history);
            (MockExec, ())
        });
        graph.add_pass("Present", |builder| {
            builder.read_texture(history);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });
        graph.register_history_commit(plan.commit, &[history]);
        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&index| graph.storage.passes[index].name)
            .collect();
        assert_eq!(names, ["Temporal", "Present"]);
        assert!(
            graph.storage.resources[history.index() as usize]
                .alias_of
                .is_none()
        );

        graph
            .commit_histories_for_test(&mut histories)
            .expect("test history publication must succeed");
        assert!(histories.plan_set(set, [dummy_desc()], 2, false).valid);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let snapshot = dummy_asset_snapshot();
        let asset = graph.import_asset_texture("Asset", snapshot);
        let surface = graph.register_texture("Surface", snapshot_texture_desc(snapshot), true);

        graph.add_pass("Present", |builder| {
            builder.read_texture(asset);
            let output = builder.replace_texture(surface, "Surface_Present");
            builder.mark_pure_forwarding();
            (MockExec, output)
        });
        graph.compile_topology();

        let names: Vec<_> = graph
            .storage
            .execution_queue
            .iter()
            .map(|&index| graph.storage.passes[index].name)
            .collect();
        assert_eq!(names, ["Present"]);
        assert!(
            graph.storage.resources[asset.index() as usize]
                .alias_of
                .is_none()
        );
    }

    #[test]
    fn pure_forwarding_preserves_persistent_buffer_endpoints() {
        use crate::graph::core::persistent_buffer::PersistentBufferSpec;

        for persistent_is_source in [true, false] {
            let desc = BufferDesc::new(
                256,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let mut registry = PersistentBufferRegistry::new();
            let id = registry.create_buffer();
            let plan = registry
                .plan_buffer(
                    id,
                    1,
                    1,
                    PersistentBufferSpec::new(desc, if persistent_is_source { 1 } else { 2 }, 16),
                )
                .unwrap();
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let persistent = graph.import_persistent_buffer("Persistent", plan);

            let transient = if persistent_is_source {
                graph.register_buffer("Buffer_Output", desc, true)
            } else {
                graph.add_pass("Transient_Producer", |builder| {
                    let source = builder.create_buffer("Transient_Source", desc);
                    (MockExec, source)
                })
            };
            if persistent_is_source {
                graph.add_pass("Persistent_Patch", |builder| {
                    builder.write_buffer(persistent);
                    (MockExec, ())
                });
                graph.add_pass("Persistent_Forward", |builder| {
                    builder.read_buffer(persistent);
                    builder.write_buffer(transient);
                    builder.mark_pure_forwarding();
                    (MockExec, ())
                });
            } else {
                graph.add_pass("Persistent_Copy", |builder| {
                    builder.read_buffer(transient);
                    builder.write_buffer(persistent);
                    builder.mark_pure_forwarding();
                    builder.mark_side_effect();
                    (MockExec, ())
                });
            }
            graph.register_persistent_buffer_commit_group(&[(
                plan.commit
                    .expect("new persistent Buffer needs publication"),
                persistent,
            )]);
            graph.compile_topology();

            let names: Vec<_> = graph
                .storage
                .execution_queue
                .iter()
                .map(|&index| graph.storage.passes[index].name)
                .collect();
            assert_eq!(
                names,
                if persistent_is_source {
                    vec!["Persistent_Patch", "Persistent_Forward"]
                } else {
                    vec!["Transient_Producer", "Persistent_Copy"]
                }
            );
            assert!(
                graph.storage.resources[persistent.index() as usize]
                    .alias_of
                    .is_none()
            );
            if !persistent_is_source {
                assert!(
                    graph.storage.resources[transient.index() as usize]
                        .alias_of
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn submitted_unrelated_work_does_not_publish_a_dpe_dead_persistent_buffer_group() {
        use crate::graph::core::persistent_buffer::PersistentBufferSpec;

        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        let desc = BufferDesc::new(
            256,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let mut registry = PersistentBufferRegistry::new();
        let id = registry.create_buffer();
        let plan = registry
            .plan_buffer(id, 1, 1, PersistentBufferSpec::new(desc, 1, 16))
            .unwrap();
        let publication = plan.buffer;

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let persistent = graph.import_persistent_buffer("Dead_Persistent", plan);
        graph.add_pass("Dead_Persistent_Patch", |builder| {
            builder.write_buffer(persistent);
            (MockExec, ())
        });
        graph.register_persistent_buffer_commit_group(&[(
            plan.commit
                .expect("new persistent Buffer needs publication"),
            persistent,
        )]);
        graph.add_pass("Unrelated_Live_Work", |builder| {
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology();
        assert_eq!(
            graph
                .storage
                .execution_queue
                .iter()
                .map(|&index| graph.storage.passes[index].name)
                .collect::<Vec<_>>(),
            ["Unrelated_Live_Work"]
        );

        let encoder = wgpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("DPE-dead persistent Buffer submission test"),
            });
        let receipt = graph
            .submit_command_buffer(&wgpu.queue, encoder.finish())
            .expect("unrelated live graph must submit");
        graph
            .commit_submitted_persistent_buffers(&mut registry, receipt)
            .expect("zero-live commit groups are valid no-ops");
        assert!(
            !registry.is_published(publication),
            "a submitted graph must not publish a DPE-dead commit group"
        );
    }

    #[test]
    #[should_panic(expected = "persistent textures cannot be versioned")]
    fn persistent_history_cannot_be_mutated_in_place() {
        let mut histories = HistoryRegistry::new();
        let set = histories.create_set();
        let plan = histories.plan_set(set, [dummy_desc()], 1, false);

        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let history = graph.import_persistent_texture("History", plan.next[0]);
        graph.create_alias(history, "Mutated_History");
    }

    #[test]
    fn sequential_history_publication_invalidates_only_submitted_live_writes() {
        for (live_members, register, stale_peer) in [
            (0, true, false),
            (1, true, false),
            (2, true, false),
            (2, false, false),
            (2, true, true),
        ] {
            let mut histories = HistoryRegistry::new();
            let set = histories.create_set();
            let descriptors = [dummy_desc(), dummy_desc()];
            let first = histories.plan_in_place_set(set, descriptors, 1, false);
            assert!(histories.commit(first.commit, &first.next.map(|texture| texture.id)));
            let plan = histories.plan_in_place_set(set, descriptors, 2, false);
            assert!(plan.valid);

            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let previous = graph.import_in_place_history_set(["Old_Color", "Old_Depth"], plan);
            let next = std::array::from_fn::<_, 2, _>(|index| {
                graph.add_pass("Replace_Sequential_Member", |builder| {
                    let next = builder.replace_texture(previous[index], "New_Sequential_Member");
                    if index < live_members {
                        builder.mark_side_effect();
                    }
                    (MockExec, next)
                })
            });
            if register {
                graph.register_history_commit(plan.commit, &next);
            }
            if stale_peer {
                let peer = histories.create_set();
                let old = histories.plan_set(peer, [dummy_desc()], 1, false);
                let texture = graph.import_persistent_texture("Stale_Peer", old.next[0]);
                graph.add_pass("Stale_Peer_Write", |builder| {
                    builder.write_texture(texture);
                    builder.mark_side_effect();
                    (MockExec, ())
                });
                graph.register_history_commit(old.commit, &[texture]);
                let _ = histories.plan_set(peer, [dummy_desc()], 2, false);
            }
            graph.compile_topology();
            // Compiling or abandoning the attempt does not touch GPU contents.
            assert!(
                histories
                    .plan_in_place_set(set, descriptors, 2, false)
                    .valid
            );
            let publication = graph.commit_histories_for_test(&mut histories);
            assert_eq!(publication.is_err(), stale_peer);
            let expected_published = live_members == 2 && register && !stale_peer;
            let serial = if expected_published { 3 } else { 2 };
            let retry = histories.plan_in_place_set(set, descriptors, serial, false);
            assert_eq!(
                retry.valid,
                live_members == 0 || expected_published,
                "live={live_members}, registered={register}, stale peer={stale_peer}"
            );
        }
    }

    #[test]
    fn sequential_history_gpu_reads_old_contents_before_replacement() {
        use crate::graph::core::PersistentBufferResolver;
        use crate::graph::core::context::ViewResolver;

        let gpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");
        let descriptor = TextureDesc::new_2d(
            1,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sequential history observations"),
            size: 6 * 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut histories = HistoryRegistry::new();
        let set = histories.create_set();
        let mut persistent_buffers = PersistentBufferRegistry::new();
        let mut pool = TransientPool::new();
        let colors = [wgpu::Color::RED, wgpu::Color::GREEN, wgpu::Color::BLUE];
        let mut physical_id = None;
        for (frame, &color) in colors.iter().enumerate() {
            let plan = histories.plan_in_place_set(set, [descriptor], frame as u64 + 1, false);
            assert_eq!(plan.valid, frame != 0);
            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = begin_test_frame(&mut storage, &arena);
            let [previous] = graph.import_in_place_history_set(["Previous"], plan);
            // Deliberately declare overwrite before the old reader: only the
            // compiled physical hazard can protect the previous frame here.
            let next = graph.add_pass("Replace", |builder| {
                let next = builder.replace_texture(previous, "Next");
                (MockExec, next)
            });
            graph.add_pass("Read_Old", |builder| {
                builder.read_texture(previous);
                builder.mark_side_effect();
                (MockExec, ())
            });
            graph.add_pass("Read_New", |builder| {
                builder.read_texture(next);
                builder.mark_side_effect();
                (MockExec, ())
            });
            graph.register_history_commit(plan.commit, &[next]);
            graph.compile(&mut pool, &gpu.device);
            graph.materialize_live_persistent_textures(&mut histories, &gpu.device);
            let actual_id = histories.get_texture_view(plan.previous[0].id).id();
            assert_eq!(
                *physical_id.get_or_insert(actual_id),
                actual_id,
                "all frames must reuse the same materialized texture"
            );
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            for &pass in &graph.storage.execution_queue {
                #[cfg(debug_assertions)]
                let _scope = graph.storage.logical_access_validation.enter_pass(pass);
                let views = ViewResolver {
                    resource_attempt: graph.storage.resource_attempt(),
                    resources: &graph.storage.resources,
                    pool: &mut pool,
                    #[cfg(debug_assertions)]
                    logical_access_validation: &graph.storage.logical_access_validation,
                    persistent_resources: &histories,
                    persistent_buffers: PersistentBufferResolver::new(
                        &persistent_buffers,
                        &graph.storage.persistent_buffer_materializations,
                    ),
                    asset_textures: graph.storage.asset_texture_imports.resolver(),
                    scene_buffers: graph.storage.scene_buffer_imports.resolver(),
                };
                match graph.storage.passes[pass].name {
                    "Replace" => {
                        let view = views.get_texture_view(next);
                        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("Replace sequential source"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(color),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            ..Default::default()
                        });
                    }
                    name => {
                        let (texture, observation) = if name == "Read_Old" {
                            (previous, 0)
                        } else {
                            (next, 1)
                        };
                        encoder.copy_texture_to_buffer(
                            views.get_texture_view(texture).texture().as_image_copy(),
                            wgpu::TexelCopyBufferInfo {
                                buffer: &readback,
                                layout: wgpu::TexelCopyBufferLayout {
                                    offset: (frame * 2 + observation) as u64 * 256,
                                    bytes_per_row: Some(256),
                                    rows_per_image: Some(1),
                                },
                            },
                            descriptor.size,
                        );
                    }
                }
            }
            let receipt = graph
                .submit_command_buffer(&gpu.queue, encoder.finish())
                .unwrap();
            assert_eq!(
                graph
                    .publish_submitted_graph(receipt, &mut persistent_buffers, &mut histories, None)
                    .unwrap()
                    .histories,
                Ok(())
            );
        }
        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).unwrap();
            });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        receiver.recv().unwrap().unwrap();
        let bytes = readback.slice(..).get_mapped_range();
        let expected = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        for frame in 0..3 {
            assert_eq!(
                &bytes[(frame * 2 + 1) * 256..(frame * 2 + 1) * 256 + 4],
                &expected[frame]
            );
            if frame != 0 {
                assert_eq!(
                    &bytes[frame * 2 * 256..frame * 2 * 256 + 4],
                    &expected[frame - 1],
                    "old readers must see the previously committed frame, before replacement"
                );
            }
        }
    }

    #[test]
    fn compact_mermaid_aggregates_lazy_asset_inputs_and_full_keeps_details() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let first = graph.import_asset_texture("Arbitrary_First", dummy_asset_snapshot());
        let mut second_snapshot = dummy_asset_snapshot();
        second_snapshot.texture_handle = myth_assets::TextureHandle::system_reserved(8);
        second_snapshot.texture_identity = 34;
        second_snapshot.logical_version = 0xA55E_7002;
        let second = graph.import_asset_texture("Arbitrary_Second", second_snapshot);
        graph.add_pass("Asset_Consumer", |builder| {
            builder.read_texture(first);
            builder.read_texture(second);
            builder.mark_side_effect();
            (MockExec, ())
        });
        let precompile = graph.dump_mermaid();
        assert!(precompile.contains("declared 2 · live pending"));
        assert!(precompile.contains("ASSET_TEXTURES_IN -.->|\"2 textures\"| P0;"));
        graph.compile_topology();

        let compact = graph.dump_mermaid();
        assert!(compact.contains("Asset Textures<br/>declared 2 · live 2"));
        assert!(compact.contains("ASSET_TEXTURES_IN -.->|\"2 textures\"| P0;"));
        assert!(!compact.contains(&format!("IN_{}[", first.index())));
        assert!(!compact.contains(&format!("IN_{}[", second.index())));

        let full = graph.dump_mermaid_with_mode(MermaidDumpMode::Full);
        assert!(!full.contains("ASSET_TEXTURES_IN"));
        assert!(full.contains(&format!("IN_{}[\"Arbitrary_First\"]", first.index())));
        assert!(full.contains(&format!("IN_{}[\"Arbitrary_Second\"]", second.index())));
    }

    #[test]
    fn mermaid_derives_deterministic_consumer_edges_before_and_after_compile() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let output = graph.add_pass("Shared_Producer", |builder| {
            let output = builder.create_texture("Shared_Output", dummy_desc());
            (MockExec, output)
        });
        for name in ["First_Consumer", "Second_Consumer"] {
            graph.add_pass(name, |builder| {
                builder.read_texture(output);
                builder.mark_side_effect();
                (MockExec, ())
            });
        }

        let consumer_edges = |dump: &str| {
            dump.lines()
                .filter(|line| line.contains("-->|\"Shared_Output\"|"))
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let expected = [
            "    P0 -->|\"Shared_Output\"| P1;".to_owned(),
            "    P0 -->|\"Shared_Output\"| P2;".to_owned(),
        ];
        let precompile = consumer_edges(&graph.dump_mermaid_full());
        assert_eq!(precompile, expected);

        graph.compile_topology();

        let compiled = consumer_edges(&graph.dump_mermaid_full());
        assert_eq!(compiled, expected);
        assert_eq!(compiled, precompile);
    }

    #[test]
    fn mermaid_escapes_custom_pass_and_resource_labels() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let output = graph.add_pass("Pass \"Quoted\"\nNext", |builder| {
            let output = builder.create_texture("Color <HDR> & More", dummy_desc());
            (MockExec, output)
        });
        graph.add_pass("Label_Consumer", |builder| {
            builder.read_texture(output);
            builder.mark_side_effect();
            (MockExec, ())
        });
        graph.compile_topology();

        let dump = graph.dump_mermaid_full();
        assert!(dump.contains("Pass &quot;Quoted&quot;<br/>Next"));
        assert!(dump.contains("Color &lt;HDR&gt; &amp; More"));
    }

    #[cfg(feature = "rdg_inspector")]
    #[test]
    fn test_dump_mermaid_subgraphs() {
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = begin_test_frame(&mut storage, &arena);
        let frame_config = dummy_config();

        let backbuffer = graph.register_texture("Backbuffer", dummy_desc(), true);

        let mut ctx = GraphBuilderContext::new(&mut graph, &frame_config, 0);

        let bloom_out = ctx.with_group("Bloom_System", |ctx| {
            let extract_out = ctx.graph.add_pass("Bloom_Extract", |builder| {
                let out = builder.create_texture("Bloom_Mip0", dummy_desc());
                (MockExec, out)
            });

            ctx.graph.add_pass("Bloom_Composite", |builder| {
                builder.read_texture(extract_out);
                let out = builder.create_texture("Bloom_Final", dummy_desc());
                (MockExec, out)
            })
        });

        ctx.graph.add_pass("ToneMap", |builder| {
            builder.read_texture(bloom_out);
            builder.write_texture(backbuffer);
            (MockExec, ())
        });

        graph.compile_topology();

        let mermaid = graph.dump_mermaid();

        assert!(
            mermaid.contains("subgraph G0 [\"Bloom_System\"]"),
            "Mermaid output should contain the Bloom_System subgraph"
        );
        assert!(
            mermaid.contains("Bloom_Extract"),
            "Subgraph should contain Bloom_Extract pass"
        );
        assert!(
            mermaid.contains("Bloom_Composite"),
            "Subgraph should contain Bloom_Composite pass"
        );
        assert!(
            mermaid.contains("ToneMap"),
            "Mermaid should have an ungrouped section for ToneMap"
        );
        assert_eq!(graph.storage.passes[0].groups.as_slice(), &["Bloom_System"]);
        assert_eq!(graph.storage.passes[1].groups.as_slice(), &["Bloom_System"]);
        assert!(graph.storage.passes[2].groups.is_empty());
    }
}
