//! Runtime lifecycle for PlayCanvas Streamed SOG sources.
//!
//! The immutable v1 manifest, asynchronous chunk requests and CPU chunk cache
//! live here instead of being folded into the static [`GaussianAsset`] model.
//! Chunk offsets are splat indices inside standard unbundled SOG images; they
//! are deliberately not treated as HTTP byte ranges. The optional environment
//! normally uses unbundled SOG; legacy bounded `.sog` archives require the
//! explicit PlayCanvas compatibility policy.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::Cursor;
use std::num::NonZeroU32;
use std::ops::Index;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use flume::{Receiver, Sender};
use futures::StreamExt as _;
use myth_core::{AssetError, Error, Result};
use myth_resources::GaussianAssetHandle;
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAsset, GaussianAssetSettings, GaussianPage,
    GaussianSourceBasis, GaussianSourcePageKey,
};
use parking_lot::Mutex;

use crate::io::AssetReadCancellation;
use crate::loaders::sog::{
    self, SogMeta, decode_gaussian_sog_chunk, decode_gaussian_sog_chunk_range,
    parse_gaussian_sog_meta,
};
use crate::loaders::streamed_sog::{
    MAX_STREAMED_SOG_MANIFEST_BYTES, StreamedSogChunkId, StreamedSogCompatibility,
    StreamedSogEnvironmentKind, StreamedSogManifest, StreamedSogRange, StreamedSogRangeId,
    parse_streamed_sog_manifest,
};
use crate::package::AssetResourceResolver;
use crate::stream_retry::{
    STREAM_TRANSPORT_RECOVERY_FACTOR, STREAM_TRANSPORT_RETRY_BACKOFF_FACTORS,
    STREAM_TRANSPORT_RETRY_LIMIT, is_transient_stream_transport_error,
};

const MAX_CONFIGURED_CHUNK_REQUESTS: u32 = 32;
const MAX_CHUNK_RETRIES: u8 = STREAM_TRANSPORT_RETRY_LIMIT;
const UNUSED_COOLDOWN_UPDATES: u64 = 100;
const RETRY_BASE_UPDATES: u64 = 15;
const RETRY_BACKOFF_UPDATES: [u64; MAX_CHUNK_RETRIES as usize] = [
    RETRY_BASE_UPDATES * STREAM_TRANSPORT_RETRY_BACKOFF_FACTORS[0] as u64,
    RETRY_BASE_UPDATES * STREAM_TRANSPORT_RETRY_BACKOFF_FACTORS[1] as u64,
];
const RETRY_RECOVERY_UPDATES: u64 = RETRY_BASE_UPDATES * STREAM_TRANSPORT_RECOVERY_FACTOR as u64;
const ENVIRONMENT_PAGE_NAMESPACE: u64 = 1 << 62;
const VIEW_DEMAND_LEASE_TTL: Duration = Duration::from_secs(30);

static NEXT_STREAM_SOURCE_IDENTITY: AtomicU64 = AtomicU64::new(1);
static NEXT_DEMAND_PRODUCER_ID: AtomicU64 = AtomicU64::new(1);

/// Stable Streamed SOG demand owner, independent of renderer-local frame clocks.
/// Create one namespace per renderer/consumer and derive a key for each view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GaussianStreamDemandProducer {
    namespace: u64,
    view: u128,
}

impl Default for GaussianStreamDemandProducer {
    fn default() -> Self {
        Self::new()
    }
}

impl GaussianStreamDemandProducer {
    const LEGACY: Self = Self {
        namespace: 0,
        view: 0,
    };

    #[must_use]
    pub fn new() -> Self {
        Self {
            namespace: myth_core::atomic_try_update!(
                NEXT_DEMAND_PRODUCER_ID,
                Ordering::Relaxed,
                Ordering::Relaxed,
                |id| id.checked_add(1)
            )
            .expect("Streamed SOG demand producer identity exhausted"),
            view: 0,
        }
    }

    #[must_use]
    pub const fn for_view(self, view: u128) -> Self {
        Self { view, ..self }
    }
}

struct ViewDemandLease {
    epoch: u64,
    scene_id: u32,
    last_seen: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GaussianStreamCompatibilityPolicy {
    FormalV1,
    PlayCanvas,
}

/// Runtime resource policy for out-of-core Streamed SOG sources.
///
/// This policy is shared by every streamed source owned by one [`AssetServer`]
/// and can be changed while requests are active. Lowering the request limit
/// does not cancel already-running jobs; it throttles subsequent scheduling.
/// Lowering the cache budget is applied by the next asset update, while
/// bootstrap and currently demanded chunks remain protected so the runtime can
/// continue making forward progress.
///
/// [`AssetServer`]: crate::AssetServer
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GaussianStreamPolicy {
    /// Soft global CPU budget for decoded Streamed SOG chunks.
    ///
    /// A zero budget retains only chunks that are currently protected by
    /// bootstrap or renderer demand. Protected chunks may temporarily exceed
    /// this value.
    pub cpu_cache_budget_bytes: u64,
    /// Maximum number of current logical chunk requests across all sources.
    ///
    /// Cancelled jobs may remain in transport teardown briefly. The runtime
    /// permits at most one additional retiring wave, so physical work remains
    /// bounded at twice this value while replacement requests can progress.
    ///
    /// Valid values are in `1..=32`.
    pub max_concurrent_chunk_requests: u32,
}

impl Default for GaussianStreamPolicy {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                cpu_cache_budget_bytes: 128 * 1024 * 1024,
                max_concurrent_chunk_requests: 2,
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                cpu_cache_budget_bytes: 512 * 1024 * 1024,
                max_concurrent_chunk_requests: 2,
            }
        }
    }
}

/// Invalid [`GaussianStreamPolicy`] supplied at runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GaussianStreamPolicyError {
    message: String,
}

impl GaussianStreamPolicyError {
    pub(crate) fn validate(policy: GaussianStreamPolicy) -> std::result::Result<(), Self> {
        if !(1..=MAX_CONFIGURED_CHUNK_REQUESTS).contains(&policy.max_concurrent_chunk_requests) {
            return Err(Self {
                message: format!(
                    "max_concurrent_chunk_requests must be in 1..={MAX_CONFIGURED_CHUNK_REQUESTS}"
                ),
            });
        }
        Ok(())
    }
}

impl fmt::Display for GaussianStreamPolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for GaussianStreamPolicyError {}

/// Process-local identity of one immutable streamed manifest generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GaussianStreamSourceIdentity(u64);

impl GaussianStreamSourceIdentity {
    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Logical payload represented by one cached standard-SOG decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GaussianStreamPayloadId {
    /// The optional, unconditionally rendered environment SOG.
    Environment,
    /// One leaf at one LOD level.
    Range(StreamedSogRangeId),
}

/// One camera-selected leaf/LOD demand. Calls for one source and epoch are
/// authoritative, so callers should aggregate all visible instances first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianStreamLodDemand {
    pub range: StreamedSogRangeId,
    pub references: u32,
    pub priority: f32,
}

/// One renderer-aggregated physical chunk demand. The renderer may collapse
/// thousands of visible leaf/LOD ranges onto the small set of chunks that the
/// stream manager actually schedules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianStreamChunkDemand {
    pub chunk: StreamedSogChunkId,
    pub references: u32,
    pub priority: f32,
}

/// Immutable decoded leaf/environment payload exposed to the renderer.
#[derive(Clone, Debug)]
pub struct GaussianStreamPayloadSnapshot {
    id: GaussianStreamPayloadId,
    asset: Arc<GaussianAsset>,
    page_keys: Arc<[GaussianSourcePageKey]>,
    segments: Arc<[GaussianStreamPageSegment]>,
    range_offset: u64,
    range_count: u64,
}

#[derive(Clone, Copy, Debug)]
struct GaussianStreamPageSegment {
    page_index: u32,
    source_start: u32,
    count: u32,
}

impl GaussianStreamPayloadSnapshot {
    #[inline]
    #[must_use]
    pub const fn id(&self) -> GaussianStreamPayloadId {
        self.id
    }

    #[inline]
    #[must_use]
    pub const fn asset(&self) -> &Arc<GaussianAsset> {
        &self.asset
    }

    /// The leaf/LOD range represented by this atomic payload.
    #[inline]
    #[must_use]
    pub const fn range(&self) -> Option<StreamedSogRangeId> {
        match self.id {
            GaussianStreamPayloadId::Environment => None,
            GaussianStreamPayloadId::Range(range) => Some(range),
        }
    }

    /// All pages are present because ranges are published only after their
    /// complete source chunk has decoded successfully.
    #[inline]
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        true
    }

    #[inline]
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.segments.len()
    }

    /// Stable physical Page-key closure shared by every snapshot clone.
    #[inline]
    #[must_use]
    pub const fn page_keys(&self) -> &Arc<[GaussianSourcePageKey]> {
        &self.page_keys
    }

    /// Chunk-local splat offset of this complete logical payload.
    #[inline]
    #[must_use]
    pub const fn range_offset(&self) -> u64 {
        self.range_offset
    }

    /// Number of splats in this complete logical payload.
    #[inline]
    #[must_use]
    pub const fn range_count(&self) -> u64 {
        self.range_count
    }

    /// Iterates ready pages with a stable renderer key and range-local index.
    #[must_use = "iterate to read the ready pages"]
    pub fn pages(&self) -> impl ExactSizeIterator<Item = GaussianStreamPageSnapshot<'_>> {
        self.segments
            .iter()
            .copied()
            .enumerate()
            .map(|(range_page_index, segment)| GaussianStreamPageSnapshot {
                key: self.page_keys[range_page_index],
                range_page_index: range_page_index as u32,
                physical_page_index: segment.page_index,
                page: &self.asset.pages()[segment.page_index as usize],
                source_start: segment.source_start,
                count: segment.count,
            })
    }
}

/// One CPU-ready page inside an atomically published environment or leaf/LOD range.
#[derive(Clone, Copy, Debug)]
pub struct GaussianStreamPageSnapshot<'a> {
    key: GaussianSourcePageKey,
    range_page_index: u32,
    physical_page_index: u32,
    page: &'a GaussianPage,
    source_start: u32,
    count: u32,
}

impl<'a> GaussianStreamPageSnapshot<'a> {
    #[inline]
    #[must_use]
    pub const fn key(self) -> GaussianSourcePageKey {
        self.key
    }

    #[inline]
    #[must_use]
    pub const fn range_page_index(self) -> u32 {
        self.range_page_index
    }

    /// Index of the shared physical page inside the decoded chunk asset.
    #[inline]
    #[must_use]
    pub const fn physical_page_index(self) -> u32 {
        self.physical_page_index
    }

    #[inline]
    #[must_use]
    pub const fn page(self) -> &'a GaussianPage {
        self.page
    }

    /// First selected splat inside the shared physical page.
    #[inline]
    #[must_use]
    pub const fn source_start(self) -> u32 {
        self.source_start
    }

    /// Number of consecutive selected splats inside the physical page.
    #[inline]
    #[must_use]
    pub const fn count(self) -> u32 {
        self.count
    }
}

const MISSING_PAYLOAD_INDEX: u32 = u32::MAX;

#[derive(Debug)]
struct CacheSnapshot {
    payloads: Vec<GaussianStreamPayloadSnapshot>,
    environment_index: u32,
    lod_levels: u32,
    range_indices: Box<[u32]>,
}

impl Default for CacheSnapshot {
    fn default() -> Self {
        Self {
            payloads: Vec::new(),
            environment_index: MISSING_PAYLOAD_INDEX,
            lod_levels: 0,
            range_indices: Box::default(),
        }
    }
}

/// Read-only streamed source snapshot. The payload allocation changes only
/// when a whole chunk is published or evicted.
#[derive(Clone, Debug)]
pub struct GaussianStreamSnapshot {
    metadata: Arc<GaussianAsset>,
    cache_revision: u64,
    manifest: Arc<StreamedSogManifest>,
    coarse_ready: bool,
    cache: Arc<CacheSnapshot>,
    stats: GaussianStreamStats,
}

impl GaussianStreamSnapshot {
    #[inline]
    #[must_use]
    pub fn source_identity(&self) -> u64 {
        self.metadata.source_identity()
    }

    /// Monotonically advances whenever the ready CPU page set changes. This is
    /// not the top-level AssetStorage version and must not invalidate GPU pages.
    #[inline]
    #[must_use]
    pub const fn cache_revision(&self) -> u64 {
        self.cache_revision
    }

    /// Metadata-only asset stored in the top-level handle.
    #[inline]
    #[must_use]
    pub const fn metadata(&self) -> &Arc<GaussianAsset> {
        &self.metadata
    }

    #[inline]
    #[must_use]
    pub const fn manifest(&self) -> &Arc<StreamedSogManifest> {
        &self.manifest
    }

    #[inline]
    #[must_use]
    pub const fn coarse_ready(&self) -> bool {
        self.coarse_ready
    }

    #[must_use]
    pub fn payload(&self, id: GaussianStreamPayloadId) -> Option<&GaussianStreamPayloadSnapshot> {
        self.payload_index(id)
            .and_then(|index| self.payload_at(index))
    }

    #[inline]
    #[must_use]
    pub fn payload_index(&self, id: GaussianStreamPayloadId) -> Option<usize> {
        let index = match id {
            GaussianStreamPayloadId::Environment => self.cache.environment_index,
            GaussianStreamPayloadId::Range(range) => {
                if range.lod_level() >= self.cache.lod_levels {
                    return None;
                }
                let slot = range
                    .leaf()
                    .index()
                    .checked_mul(self.cache.lod_levels)?
                    .checked_add(range.lod_level())?;
                *self.cache.range_indices.get(slot as usize)?
            }
        };
        (index != MISSING_PAYLOAD_INDEX).then_some(index as usize)
    }

    #[inline]
    #[must_use]
    pub fn payload_at(&self, index: usize) -> Option<&GaussianStreamPayloadSnapshot> {
        self.cache.payloads.get(index)
    }

    #[must_use = "iterate to read the cached payloads"]
    pub fn payloads(&self) -> impl ExactSizeIterator<Item = &GaussianStreamPayloadSnapshot> {
        self.cache.payloads.iter()
    }

    /// Returns a range only after every one of its CPU pages is ready.
    #[inline]
    #[must_use]
    pub fn ready_range(&self, range: StreamedSogRangeId) -> Option<&GaussianStreamPayloadSnapshot> {
        self.payload(GaussianStreamPayloadId::Range(range))
    }

    #[inline]
    #[must_use]
    pub const fn stats(&self) -> GaussianStreamStats {
        self.stats
    }
}

/// Per-source chunk lifecycle and cache telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GaussianStreamStats {
    pub requested: u32,
    pub queued: u32,
    pub loading: u32,
    pub ready: u32,
    pub failed: u32,
    pub retries: u64,
    pub cache_bytes: u64,
    pub evictions: u64,
    /// Chunk attempts whose metadata and every encoded stream were fetched.
    ///
    /// The top-level `lod-meta.json` request is not a chunk fetch. A retried or
    /// reloaded chunk contributes again because this counter represents actual
    /// completed IO work, not unique chunk identities.
    pub successful_fetches: u64,
    /// Metadata plus encoded stream bytes from successful chunk fetches.
    pub fetched_encoded_bytes: u64,
    /// Chunk attempts that produced a complete decoded compact asset.
    pub successful_decodes: u64,
    /// Compact source bytes produced by successful chunk decodes.
    ///
    /// This is cumulative work and is therefore distinct from `cache_bytes`,
    /// which reports the currently retained CPU cache.
    pub decoded_resident_bytes: u64,
    /// Wall-clock nanoseconds spent in accepted chunk fetch attempts.
    ///
    /// Successful and failed current-generation attempts are included. Work
    /// from cancelled or otherwise stale generations is excluded.
    pub fetch_wall_time_ns: u64,
    /// Wall-clock nanoseconds spent in accepted chunk decode attempts.
    ///
    /// On native targets this includes time waiting for the blocking decode
    /// task to run. Successful and failed current-generation attempts are
    /// included; cancelled or stale generations are excluded.
    pub decode_wall_time_ns: u64,
    /// Current-generation chunk attempts that failed before fetch completed.
    pub fetch_failures: u64,
    /// Current-generation chunk attempts whose fetch completed but decode failed.
    pub decode_failures: u64,
    /// In-flight chunk requests explicitly cancelled after their demand cooled down.
    ///
    /// Their eventual completions are generation-rejected and do not contribute
    /// fetch/decode counts, bytes, failures, or wall time.
    pub cancelled_requests: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChunkLoadTelemetry {
    successful_fetches: u64,
    fetched_encoded_bytes: u64,
    successful_decodes: u64,
    decoded_resident_bytes: u64,
    fetch_wall_time_ns: u64,
    decode_wall_time_ns: u64,
    fetch_failures: u64,
    decode_failures: u64,
}

impl ChunkLoadTelemetry {
    fn accumulate(&mut self, other: Self) {
        self.successful_fetches = self
            .successful_fetches
            .saturating_add(other.successful_fetches);
        self.fetched_encoded_bytes = self
            .fetched_encoded_bytes
            .saturating_add(other.fetched_encoded_bytes);
        self.successful_decodes = self
            .successful_decodes
            .saturating_add(other.successful_decodes);
        self.decoded_resident_bytes = self
            .decoded_resident_bytes
            .saturating_add(other.decoded_resident_bytes);
        self.fetch_wall_time_ns = self
            .fetch_wall_time_ns
            .saturating_add(other.fetch_wall_time_ns);
        self.decode_wall_time_ns = self
            .decode_wall_time_ns
            .saturating_add(other.decode_wall_time_ns);
        self.fetch_failures = self.fetch_failures.saturating_add(other.fetch_failures);
        self.decode_failures = self.decode_failures.saturating_add(other.decode_failures);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum ChunkKey {
    Environment,
    Data(StreamedSogChunkId),
}

#[derive(Clone)]
struct ChunkDescriptor {
    path: String,
    source_kind: StreamedSogEnvironmentKind,
    expected_count: Option<u64>,
    lod_level: u32,
    stable_page_base: u64,
    ranges: Arc<[StreamedSogRange]>,
}

#[derive(Debug)]
pub(crate) struct ChunkPayload {
    entries: Vec<GaussianStreamPayloadSnapshot>,
    resident_bytes: u64,
}

enum ChunkStatus {
    Absent,
    Queued,
    Loading {
        request_id: u64,
        generation: u64,
        cancellation: AssetReadCancellation,
    },
    RetryAt(u64),
    Ready {
        payload: Arc<ChunkPayload>,
        last_used_update: u64,
    },
    Failed,
}

struct ChunkRecord {
    key: ChunkKey,
    descriptor: ChunkDescriptor,
    bootstrap: bool,
    demand_epoch: Option<u64>,
    references: u32,
    priority: f32,
    last_demand_update: u64,
    attempts: u8,
    request_generation: u64,
    status: ChunkStatus,
}

impl ChunkRecord {
    #[inline]
    fn is_demanded(&self, epoch: Option<u64>) -> bool {
        self.demand_epoch == epoch && self.references > 0
    }
}

/// Manifest chunk ids are dense by contract. Keep the large data-chunk table
/// dense as well so renderer demand never hashes a `ChunkId` merely to find
/// the corresponding lifecycle record. The optional environment is the only
/// non-manifest chunk and therefore remains a dedicated slot.
#[derive(Default)]
struct ChunkRecords {
    environment: Option<ChunkRecord>,
    data: Vec<ChunkRecord>,
}

impl ChunkRecords {
    #[inline]
    fn get(&self, key: ChunkKey) -> Option<&ChunkRecord> {
        match key {
            ChunkKey::Environment => self.environment.as_ref(),
            ChunkKey::Data(chunk) => self.data.get(chunk.index() as usize),
        }
    }

    #[inline]
    fn get_mut(&mut self, key: ChunkKey) -> Option<&mut ChunkRecord> {
        match key {
            ChunkKey::Environment => self.environment.as_mut(),
            ChunkKey::Data(chunk) => self.data.get_mut(chunk.index() as usize),
        }
    }

    fn values(&self) -> impl Iterator<Item = &ChunkRecord> {
        self.environment.iter().chain(self.data.iter())
    }

    fn values_mut(&mut self) -> impl Iterator<Item = &mut ChunkRecord> {
        self.environment.iter_mut().chain(self.data.iter_mut())
    }

    fn iter(&self) -> impl Iterator<Item = (ChunkKey, &ChunkRecord)> {
        self.environment
            .iter()
            .map(|record| (record.key, record))
            .chain(self.data.iter().map(|record| (record.key, record)))
    }
}

impl Index<&ChunkKey> for ChunkRecords {
    type Output = ChunkRecord;

    fn index(&self, key: &ChunkKey) -> &Self::Output {
        self.get(*key).expect("streamed chunk key is out of bounds")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ChunkStatusCounts {
    queued: u32,
    retrying: u32,
    loading: u32,
    ready: u32,
    failed: u32,
    bootstrap_queued: u32,
    bootstrap_ready: u32,
}

impl ChunkStatusCounts {
    fn add(&mut self, status: &ChunkStatus, bootstrap: bool) {
        let counter = match status {
            ChunkStatus::Queued => {
                if bootstrap {
                    self.bootstrap_queued = self.bootstrap_queued.saturating_add(1);
                }
                &mut self.queued
            }
            ChunkStatus::RetryAt(_) => &mut self.retrying,
            ChunkStatus::Loading { .. } => &mut self.loading,
            ChunkStatus::Ready { .. } => {
                if bootstrap {
                    self.bootstrap_ready = self.bootstrap_ready.saturating_add(1);
                }
                &mut self.ready
            }
            ChunkStatus::Failed => &mut self.failed,
            ChunkStatus::Absent => return,
        };
        *counter = counter.saturating_add(1);
    }

    fn remove(&mut self, status: &ChunkStatus, bootstrap: bool) {
        let counter = match status {
            ChunkStatus::Queued => {
                if bootstrap {
                    debug_assert!(self.bootstrap_queued > 0);
                    self.bootstrap_queued = self.bootstrap_queued.saturating_sub(1);
                }
                &mut self.queued
            }
            ChunkStatus::RetryAt(_) => &mut self.retrying,
            ChunkStatus::Loading { .. } => &mut self.loading,
            ChunkStatus::Ready { .. } => {
                if bootstrap {
                    debug_assert!(self.bootstrap_ready > 0);
                    self.bootstrap_ready = self.bootstrap_ready.saturating_sub(1);
                }
                &mut self.ready
            }
            ChunkStatus::Failed => &mut self.failed,
            ChunkStatus::Absent => return,
        };
        debug_assert!(*counter > 0);
        *counter = counter.saturating_sub(1);
    }
}

fn replace_chunk_status(
    record: &mut ChunkRecord,
    counts: &mut ChunkStatusCounts,
    status: ChunkStatus,
) -> ChunkStatus {
    counts.remove(&record.status, record.bootstrap);
    counts.add(&status, record.bootstrap);
    std::mem::replace(&mut record.status, status)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourcePhase {
    ManifestLoading,
    Bootstrapping,
    Ready,
    Failed,
}

struct SourceState {
    identity: GaussianStreamSourceIdentity,
    generation: u64,
    source: String,
    reader: AssetResourceResolver,
    phase: SourcePhase,
    manifest_cancellation: Option<AssetReadCancellation>,
    manifest: Option<Arc<StreamedSogManifest>>,
    metadata: Option<Arc<GaussianAsset>>,
    cache_revision: u64,
    profile: Option<GaussianStreamProfile>,
    chunks: ChunkRecords,
    demand_epoch: Option<u64>,
    /// Activated only when view-scoped consumers use this source. Demand Vecs
    /// are moved from the renderer, not copied into a second per-frame table.
    producer_mode: bool,
    producer_demands: HashMap<GaussianStreamDemandProducer, Vec<GaussianStreamChunkDemand>>,
    demanded_chunks: u32,
    demanded_queued_chunks: u32,
    bootstrap_chunks: u32,
    status_counts: ChunkStatusCounts,
    /// Earliest retry/cancellation maintenance deadline for this source.
    /// `None` means no lifecycle state needs a periodic chunk-table scan.
    next_maintenance_update: Option<u64>,
    cache_bytes: u64,
    retries: u64,
    evictions: u64,
    telemetry: ChunkLoadTelemetry,
    cancelled_requests: u64,
    cached_snapshot: Option<Arc<CacheSnapshot>>,
    top_settled: bool,
}

#[derive(Clone, Copy)]
struct GaussianStreamProfile {
    sh_degree: u32,
    source_basis: GaussianSourceBasis,
    settings: GaussianAssetSettings,
}

impl SourceState {
    fn stats(&self) -> GaussianStreamStats {
        GaussianStreamStats {
            requested: self.bootstrap_chunks.saturating_add(self.demanded_chunks),
            queued: self
                .status_counts
                .queued
                .saturating_add(self.status_counts.retrying),
            loading: self.status_counts.loading,
            ready: self.status_counts.ready,
            failed: self.status_counts.failed,
            retries: self.retries,
            cache_bytes: self.cache_bytes,
            evictions: self.evictions,
            successful_fetches: self.telemetry.successful_fetches,
            fetched_encoded_bytes: self.telemetry.fetched_encoded_bytes,
            successful_decodes: self.telemetry.successful_decodes,
            decoded_resident_bytes: self.telemetry.decoded_resident_bytes,
            fetch_wall_time_ns: self.telemetry.fetch_wall_time_ns,
            decode_wall_time_ns: self.telemetry.decode_wall_time_ns,
            fetch_failures: self.telemetry.fetch_failures,
            decode_failures: self.telemetry.decode_failures,
            cancelled_requests: self.cancelled_requests,
        }
    }

    fn coarse_ready(&self) -> bool {
        self.phase == SourcePhase::Ready
    }

    fn bootstrap_complete(&self) -> bool {
        self.status_counts.bootstrap_ready == self.bootstrap_chunks
    }

    fn clear_quiescent_maintenance_deadline(&mut self) {
        if self.phase == SourcePhase::Ready
            && self.status_counts.queued == 0
            && self.status_counts.retrying == 0
            && self.status_counts.loading == 0
            && self.status_counts.failed == 0
        {
            self.next_maintenance_update = None;
        }
    }

    fn invalidate_snapshot(&mut self) {
        self.cached_snapshot = None;
    }

    fn cache_snapshot(&mut self) -> Arc<CacheSnapshot> {
        if let Some(snapshot) = &self.cached_snapshot {
            return Arc::clone(snapshot);
        }
        let mut payloads = Vec::new();
        for record in self.chunks.values() {
            if let ChunkStatus::Ready { payload, .. } = &record.status {
                payloads.extend(payload.entries.iter().cloned());
            }
        }
        payloads.sort_by_key(GaussianStreamPayloadSnapshot::id);
        let manifest = self
            .manifest
            .as_ref()
            .expect("ready Gaussian stream cache lost its manifest");
        let range_slot_count = manifest
            .leaves()
            .len()
            .checked_mul(manifest.lod_levels() as usize)
            .expect("Gaussian stream range lookup exceeds usize");
        let mut environment_index = MISSING_PAYLOAD_INDEX;
        let mut range_indices = vec![MISSING_PAYLOAD_INDEX; range_slot_count].into_boxed_slice();
        for (index, payload) in payloads.iter().enumerate() {
            let index = u32::try_from(index).expect("Gaussian stream payload count exceeds u32");
            match payload.id() {
                GaussianStreamPayloadId::Environment => environment_index = index,
                GaussianStreamPayloadId::Range(range) => {
                    let slot = range
                        .leaf()
                        .index()
                        .checked_mul(manifest.lod_levels())
                        .and_then(|base| base.checked_add(range.lod_level()))
                        .expect("Gaussian stream range lookup exceeds u32");
                    let dense = range_indices
                        .get_mut(slot as usize)
                        .expect("Gaussian stream payload escaped its manifest");
                    debug_assert_eq!(*dense, MISSING_PAYLOAD_INDEX);
                    *dense = index;
                }
            }
        }
        let snapshot = Arc::new(CacheSnapshot {
            payloads,
            environment_index,
            lod_levels: manifest.lod_levels(),
            range_indices,
        });
        self.cached_snapshot = Some(Arc::clone(&snapshot));
        snapshot
    }
}

struct ManagerState {
    update: u64,
    next_request_id: u64,
    policy: GaussianStreamPolicy,
    demand_epoch: Option<u64>,
    view_producers: HashMap<GaussianStreamDemandProducer, ViewDemandLease>,
    storage_epoch: Option<u64>,
    sources: HashMap<GaussianAssetHandle, SourceState>,
    // Physical jobs remain here until their completion is drained, even when
    // their logical request generation has already been cancelled. Keeping a
    // bounded amount of that cancellation grace lets the current view make
    // progress without allowing stalled transports to grow without limit.
    active_requests: HashSet<(GaussianStreamSourceIdentity, u64)>,
    #[cfg(test)]
    maintenance_chunk_visits: u64,
    #[cfg(test)]
    scheduler_chunk_visits: u64,
}

pub(crate) struct GaussianStreamManager {
    state: Mutex<ManagerState>,
    /// Last demand epoch whose authoritative reset completed. Repeated view
    /// entry in one renderer frame can reject itself before taking the manager
    /// mutex; the locked state remains the source of truth for new epochs.
    published_demand_epoch: AtomicU64,
    #[cfg(test)]
    demand_epoch_lock_count: AtomicU64,
    tx: Sender<Completion>,
    rx: Receiver<Completion>,
}

pub(crate) struct ManifestJob {
    handle: GaussianAssetHandle,
    identity: GaussianStreamSourceIdentity,
    generation: u64,
    reader: AssetResourceResolver,
    compatibility: GaussianStreamCompatibilityPolicy,
    filename: String,
    cancellation: AssetReadCancellation,
}

pub(crate) struct ChunkJob {
    handle: GaussianAssetHandle,
    identity: GaussianStreamSourceIdentity,
    generation: u64,
    request_id: u64,
    request_generation: u64,
    key: ChunkKey,
    reader: AssetResourceResolver,
    descriptor: ChunkDescriptor,
    cancellation: AssetReadCancellation,
}

pub(crate) struct ChunkFailure {
    message: String,
    retryable: bool,
}

pub(crate) enum Completion {
    Manifest {
        handle: GaussianAssetHandle,
        identity: GaussianStreamSourceIdentity,
        generation: u64,
        result: std::result::Result<StreamedSogManifest, String>,
    },
    Chunk {
        handle: GaussianAssetHandle,
        identity: GaussianStreamSourceIdentity,
        generation: u64,
        request_id: u64,
        request_generation: u64,
        key: ChunkKey,
        telemetry: ChunkLoadTelemetry,
        result: std::result::Result<Arc<ChunkPayload>, ChunkFailure>,
    },
}

pub(crate) struct GaussianStreamSettlement {
    pub(crate) handle: GaussianAssetHandle,
    pub(crate) source: String,
    pub(crate) result: std::result::Result<GaussianAsset, String>,
}

pub(crate) struct GaussianStreamTrackedSource {
    pub(crate) handle: GaussianAssetHandle,
    pub(crate) top_settled: bool,
    pub(crate) metadata_source_identity: Option<u64>,
}

pub(crate) struct GaussianStreamManagerUpdate {
    pub(crate) jobs: Vec<ChunkJob>,
    pub(crate) settlements: Vec<GaussianStreamSettlement>,
}

impl GaussianStreamManager {
    pub(crate) fn new() -> Self {
        let (tx, rx) = flume::unbounded();
        Self {
            state: Mutex::new(ManagerState {
                update: 0,
                next_request_id: 1,
                policy: GaussianStreamPolicy::default(),
                demand_epoch: None,
                view_producers: HashMap::new(),
                storage_epoch: None,
                sources: HashMap::new(),
                active_requests: HashSet::new(),
                #[cfg(test)]
                maintenance_chunk_visits: 0,
                #[cfg(test)]
                scheduler_chunk_visits: 0,
            }),
            published_demand_epoch: AtomicU64::new(u64::MAX),
            #[cfg(test)]
            demand_epoch_lock_count: AtomicU64::new(0),
            tx,
            rx,
        }
    }

    pub(crate) fn begin_source(
        &self,
        handle: GaussianAssetHandle,
        source: String,
        reader: AssetResourceResolver,
        filename: String,
        compatibility: GaussianStreamCompatibilityPolicy,
    ) -> ManifestJob {
        let identity = GaussianStreamSourceIdentity(
            myth_core::atomic_try_update!(
                NEXT_STREAM_SOURCE_IDENTITY,
                Ordering::Relaxed,
                Ordering::Relaxed,
                |identity| identity.checked_add(1)
            )
            .expect("Gaussian stream source identity exhausted"),
        );
        let cancellation = AssetReadCancellation::default();
        let state_source = SourceState {
            identity,
            generation: 1,
            source,
            reader: reader.clone(),
            phase: SourcePhase::ManifestLoading,
            manifest_cancellation: Some(cancellation.clone()),
            manifest: None,
            metadata: None,
            cache_revision: 0,
            profile: None,
            chunks: ChunkRecords::default(),
            demand_epoch: None,
            producer_mode: false,
            producer_demands: HashMap::new(),
            demanded_chunks: 0,
            demanded_queued_chunks: 0,
            bootstrap_chunks: 0,
            status_counts: ChunkStatusCounts::default(),
            next_maintenance_update: None,
            cache_bytes: 0,
            retries: 0,
            evictions: 0,
            telemetry: ChunkLoadTelemetry::default(),
            cancelled_requests: 0,
            cached_snapshot: None,
            top_settled: false,
        };
        let mut state = self.state.lock();
        state.storage_epoch = None;
        if let Some(mut previous) = state.sources.insert(handle, state_source) {
            // A same-slot replacement owns a new immutable source identity.
            // Stop the old generation immediately, but leave its bounded
            // physical requests in `active_requests` until their completions
            // drain and release transport capacity.
            cancel_source_reads(&mut previous);
        }
        ManifestJob {
            handle,
            identity,
            generation: 1,
            reader,
            filename,
            compatibility,
            cancellation,
        }
    }

    pub(crate) fn sender(&self) -> Sender<Completion> {
        self.tx.clone()
    }

    pub(crate) fn policy(&self) -> GaussianStreamPolicy {
        self.state.lock().policy
    }

    pub(crate) fn set_policy(
        &self,
        policy: GaussianStreamPolicy,
    ) -> std::result::Result<(), GaussianStreamPolicyError> {
        GaussianStreamPolicyError::validate(policy)?;
        self.state.lock().policy = policy;
        Ok(())
    }

    pub(crate) fn snapshot(&self, handle: GaussianAssetHandle) -> Option<GaussianStreamSnapshot> {
        let mut state = self.state.lock();
        let source = state.sources.get_mut(&handle)?;
        let manifest = Arc::clone(source.manifest.as_ref()?);
        let metadata = Arc::clone(source.metadata.as_ref()?);
        let cache = source.cache_snapshot();
        Some(GaussianStreamSnapshot {
            metadata,
            cache_revision: source.cache_revision,
            manifest,
            coarse_ready: source.coarse_ready(),
            cache,
            stats: source.stats(),
        })
    }

    pub(crate) fn tracked_sources(&self, storage_epoch: u64) -> Vec<GaussianStreamTrackedSource> {
        let mut state = self.state.lock();
        if state.storage_epoch == Some(storage_epoch) {
            return Vec::new();
        }
        state.storage_epoch = Some(storage_epoch);
        state
            .sources
            .iter()
            .map(|(handle, source)| GaussianStreamTrackedSource {
                handle: *handle,
                top_settled: source.top_settled,
                metadata_source_identity: source
                    .metadata
                    .as_ref()
                    .map(|metadata| metadata.source_identity()),
            })
            .collect()
    }

    /// Cancels and drops sources whose top-level storage slots were removed or replaced.
    pub(crate) fn prune_sources(&self, handles: &[GaussianAssetHandle]) -> usize {
        let mut state = self.state.lock();
        let mut unsettled = 0;
        for handle in handles {
            let Some(mut source) = state.sources.remove(handle) else {
                continue;
            };
            unsettled += usize::from(!source.top_settled);
            cancel_source_reads(&mut source);
        }
        unsettled
    }

    /// Cancels and evicts every unprotected request/cache entry immediately.
    /// Bootstrap chunks and currently referenced worksets remain resident.
    pub(crate) fn handle_memory_pressure(&self) -> (u64, u64) {
        let mut state = self.state.lock();
        let mut cancelled = 0_u64;
        let mut evicted_bytes = 0_u64;
        for source in state.sources.values_mut() {
            let mut cache_changed = false;
            let demand_epoch = source.demand_epoch;
            for record in source.chunks.values_mut() {
                if record.bootstrap || record.is_demanded(demand_epoch) {
                    continue;
                }
                match &record.status {
                    ChunkStatus::Loading { cancellation, .. } => {
                        cancellation.cancel();
                        cancelled = cancelled.saturating_add(1);
                        source.cancelled_requests = source.cancelled_requests.saturating_add(1);
                        record.request_generation = record.request_generation.saturating_add(1);
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::Absent,
                        );
                        record.attempts = 0;
                    }
                    ChunkStatus::Ready { payload, .. } => {
                        let bytes = payload.resident_bytes;
                        evicted_bytes = evicted_bytes.saturating_add(bytes);
                        source.cache_bytes = source.cache_bytes.saturating_sub(bytes);
                        source.evictions = source.evictions.saturating_add(1);
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::Absent,
                        );
                        record.attempts = 0;
                        cache_changed = true;
                    }
                    ChunkStatus::Queued | ChunkStatus::RetryAt(_) | ChunkStatus::Failed => {
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::Absent,
                        );
                        record.attempts = 0;
                    }
                    ChunkStatus::Absent => {}
                }
            }
            if cache_changed {
                source.cache_revision = source.cache_revision.saturating_add(1);
                source.invalidate_snapshot();
            }
            source.next_maintenance_update = source
                .chunks
                .values()
                .filter_map(chunk_maintenance_deadline)
                .min();
        }
        (cancelled, evicted_bytes)
    }

    pub(crate) fn submit_demands(
        &self,
        handle: GaussianAssetHandle,
        epoch: u64,
        demands: &[GaussianStreamLodDemand],
    ) -> bool {
        let mut state = self.state.lock();
        if state
            .demand_epoch
            .is_none_or(|current| demand_epoch_is_newer(epoch, current))
        {
            begin_demand_epoch(&mut state, epoch);
            self.published_demand_epoch.store(epoch, Ordering::Release);
        }
        if state.demand_epoch != Some(epoch) {
            return false;
        }
        let now = state.update;
        let Some(source) = state.sources.get_mut(&handle) else {
            return false;
        };
        let Some(manifest) = source.manifest.as_ref().map(Arc::clone) else {
            return false;
        };
        if source.producer_mode {
            let retained = source
                .producer_demands
                .entry(GaussianStreamDemandProducer::LEGACY)
                .or_default();
            retained.extend(demands.iter().filter_map(|demand| {
                let range = manifest
                    .leaf(demand.range.leaf())?
                    .lod(demand.range.lod_level())?;
                (demand.references != 0 && range.id() == demand.range).then_some(
                    GaussianStreamChunkDemand {
                        chunk: range.chunk(),
                        references: demand.references,
                        priority: demand.priority,
                    },
                )
            }));
            rebuild_producer_demands(source, now);
            return true;
        }
        if source.demand_epoch != Some(epoch) {
            source.demand_epoch = Some(epoch);
            source.demanded_chunks = 0;
            source.demanded_queued_chunks = 0;
        }

        for demand in demands {
            if demand.references == 0 {
                continue;
            }
            let Some(range) = manifest
                .leaf(demand.range.leaf())
                .and_then(|leaf| leaf.lod(demand.range.lod_level()))
                .filter(|range| range.id() == demand.range)
            else {
                continue;
            };
            apply_chunk_demand(
                source,
                ChunkKey::Data(range.chunk()),
                epoch,
                demand.references,
                demand.priority,
                now,
            );
        }
        true
    }

    pub(crate) fn submit_chunk_demands(
        &self,
        handle: GaussianAssetHandle,
        epoch: u64,
        demands: &[GaussianStreamChunkDemand],
    ) -> bool {
        let mut state = self.state.lock();
        if state
            .demand_epoch
            .is_none_or(|current| demand_epoch_is_newer(epoch, current))
        {
            begin_demand_epoch(&mut state, epoch);
            self.published_demand_epoch.store(epoch, Ordering::Release);
        }
        if state.demand_epoch != Some(epoch) {
            return false;
        }
        let now = state.update;
        let Some(source) = state.sources.get_mut(&handle) else {
            return false;
        };
        if source.manifest.is_none() {
            return false;
        }
        if source.producer_mode {
            source
                .producer_demands
                .entry(GaussianStreamDemandProducer::LEGACY)
                .or_default()
                .extend(
                    demands
                        .iter()
                        .copied()
                        .filter(|demand| demand.references != 0),
                );
            rebuild_producer_demands(source, now);
            return true;
        }
        if source.demand_epoch != Some(epoch) {
            source.demand_epoch = Some(epoch);
            source.demanded_chunks = 0;
            source.demanded_queued_chunks = 0;
        }

        for demand in demands {
            if demand.references == 0 {
                continue;
            }
            apply_chunk_demand(
                source,
                ChunkKey::Data(demand.chunk),
                epoch,
                demand.references,
                demand.priority,
                now,
            );
        }
        true
    }

    /// Starts an authoritative renderer demand epoch, including an empty one.
    pub(crate) fn begin_demand_epoch(&self, epoch: u64) -> bool {
        if epoch != u64::MAX && self.published_demand_epoch.load(Ordering::Acquire) == epoch {
            return true;
        }
        #[cfg(test)]
        self.demand_epoch_lock_count.fetch_add(1, Ordering::Relaxed);
        let mut state = self.state.lock();
        if let Some(current) = state.demand_epoch
            && !demand_epoch_is_newer(epoch, current)
        {
            let is_current = epoch == current;
            if is_current {
                self.published_demand_epoch.store(epoch, Ordering::Release);
            }
            return is_current;
        }
        begin_demand_epoch(&mut state, epoch);
        self.published_demand_epoch.store(epoch, Ordering::Release);
        true
    }

    /// Epoch ordering is scoped to this producer. No backend can supersede a
    /// slower backend's demand by advancing its own frame counter.
    pub(crate) fn begin_view_demands(
        &self,
        producer: GaussianStreamDemandProducer,
        scene_id: u32,
        epoch: u64,
    ) -> bool {
        let mut state = self.state.lock();
        if state.sources.is_empty() {
            return false;
        }
        let now = Instant::now();
        if let Some(lease) = state.view_producers.get_mut(&producer) {
            if epoch != lease.epoch && !demand_epoch_is_newer(epoch, lease.epoch) {
                return false;
            }
            lease.last_seen = now;
            if lease.epoch == epoch && lease.scene_id == scene_id {
                return true;
            }
            lease.epoch = epoch;
            lease.scene_id = scene_id;
        } else {
            state.view_producers.insert(
                producer,
                ViewDemandLease {
                    epoch,
                    scene_id,
                    last_seen: now,
                },
            );
        }
        release_producer_demands(&mut state, producer);
        true
    }

    pub(crate) fn submit_view_chunk_demands(
        &self,
        handle: GaussianAssetHandle,
        expected_identity: Option<u64>,
        producer: GaussianStreamDemandProducer,
        scene_id: u32,
        epoch: u64,
        demands: Vec<GaussianStreamChunkDemand>,
    ) -> bool {
        let mut state = self.state.lock();
        let Some(lease) = state.view_producers.get_mut(&producer) else {
            return false;
        };
        if lease.epoch != epoch || lease.scene_id != scene_id {
            return false;
        }
        lease.last_seen = Instant::now();
        let now = state.update;
        let Some(source) = state.sources.get_mut(&handle) else {
            return false;
        };
        if source.manifest.is_none()
            || expected_identity.is_some_and(|expected| {
                source
                    .metadata
                    .as_ref()
                    .is_none_or(|asset| asset.source_identity() != expected)
            })
        {
            return false;
        }
        promote_producer_demands(source);
        source.producer_demands.insert(producer, demands);
        rebuild_producer_demands(source, now);
        true
    }

    pub(crate) fn cancel_view_demands(&self, producer: GaussianStreamDemandProducer) {
        let mut state = self.state.lock();
        state.view_producers.remove(&producer);
        release_producer_demands(&mut state, producer);
    }

    pub(crate) fn update(&self) -> GaussianStreamManagerUpdate {
        let completions: Vec<_> = self.rx.try_iter().collect();
        let mut state = self.state.lock();
        state.update = state.update.saturating_add(1);
        let now = state.update;
        if !state.view_producers.is_empty() {
            expire_view_demands(&mut state, Instant::now());
        }
        let mut settlements = Vec::new();
        for completion in completions {
            apply_completion(&mut state, completion, &mut settlements);
        }
        maintain_sources(&mut state, now);
        let jobs = schedule_jobs(&mut state);
        GaussianStreamManagerUpdate { jobs, settlements }
    }
}

fn begin_demand_epoch(state: &mut ManagerState, epoch: u64) {
    let wrapped = state
        .demand_epoch
        .is_some_and(|current| epoch < current && demand_epoch_is_newer(epoch, current));
    state.demand_epoch = Some(epoch);
    for source in state.sources.values_mut() {
        if source.producer_mode {
            // The compatibility epoch owns one lane, not every renderer view.
            source
                .producer_demands
                .remove(&GaussianStreamDemandProducer::LEGACY);
            rebuild_producer_demands(source, state.update);
            continue;
        }
        // This pass is authoritative for tracked sources. Sources inserted
        // later retain `None` and take the submit-time initialization path.
        source.demand_epoch = Some(epoch);
        source.demanded_chunks = 0;
        source.demanded_queued_chunks = 0;
        if wrapped {
            // Numeric epochs repeat after `u64::MAX`. Remove old tags exactly
            // once at that boundary so a chunk last touched one full cycle ago
            // cannot alias the new epoch. This path is unreachable in any
            // practical session and keeps ordinary epochs O(source count).
            for record in source.chunks.values_mut() {
                record.demand_epoch = None;
            }
        }
    }
}

/// One-time conversion preserves an already-active compatibility consumer.
fn promote_producer_demands(source: &mut SourceState) {
    if source.producer_mode {
        return;
    }
    source.producer_mode = true;
    let legacy: Vec<_> = source
        .chunks
        .data
        .iter()
        .filter(|record| record.is_demanded(source.demand_epoch))
        .filter_map(|record| match record.key {
            ChunkKey::Data(chunk) => Some(GaussianStreamChunkDemand {
                chunk,
                references: record.references,
                priority: record.priority,
            }),
            ChunkKey::Environment => None,
        })
        .collect();
    if !legacy.is_empty() {
        source
            .producer_demands
            .insert(GaussianStreamDemandProducer::LEGACY, legacy);
    }
}

/// Reuses the epoch-based lazy chunk reset. A single producer visits just its
/// submitted demand slice, with no chunk-table scan, clone, or new allocation.
fn rebuild_producer_demands(source: &mut SourceState, now: u64) {
    let epoch = source.demand_epoch.map_or(0, |epoch| epoch.wrapping_add(1));
    if epoch == 0 {
        for record in source.chunks.values_mut() {
            record.demand_epoch = None;
        }
    }
    source.demand_epoch = Some(epoch);
    source.demanded_chunks = 0;
    source.demanded_queued_chunks = 0;
    let retained = std::mem::take(&mut source.producer_demands);
    for demands in retained.values() {
        for demand in demands {
            if demand.references != 0 {
                apply_chunk_demand(
                    source,
                    ChunkKey::Data(demand.chunk),
                    epoch,
                    demand.references,
                    demand.priority,
                    now,
                );
            }
        }
    }
    source.producer_demands = retained;
}

fn release_producer_demands(state: &mut ManagerState, producer: GaussianStreamDemandProducer) {
    for source in state.sources.values_mut() {
        if source.producer_demands.remove(&producer).is_some() {
            rebuild_producer_demands(source, state.update);
        }
    }
}

fn expire_view_demands(state: &mut ManagerState, now: Instant) {
    let update = state.update;
    let sources = &mut state.sources;
    state.view_producers.retain(|producer, lease| {
        if now.saturating_duration_since(lease.last_seen) < VIEW_DEMAND_LEASE_TTL {
            return true;
        }
        for source in sources.values_mut() {
            if source.producer_demands.remove(producer).is_some() {
                rebuild_producer_demands(source, update);
            }
        }
        false
    });
}

/// RFC-1982-style serial comparison for renderer frame epochs. Legitimate
/// callers advance by a tiny delta; values more than half a cycle behind are
/// stale. This preserves stale-view rejection across the `u64::MAX -> 0`
/// boundary without making normal epochs scan chunk state.
#[inline]
fn demand_epoch_is_newer(candidate: u64, current: u64) -> bool {
    let distance = candidate.wrapping_sub(current);
    distance != 0 && distance < (1_u64 << 63)
}

fn apply_chunk_demand(
    source: &mut SourceState,
    key: ChunkKey,
    epoch: u64,
    references: u32,
    priority: f32,
    now: u64,
) {
    let Some(record) = source.chunks.get_mut(key) else {
        return;
    };
    let first_demand = record.demand_epoch != Some(epoch);
    if first_demand {
        record.demand_epoch = Some(epoch);
        record.references = 0;
        record.priority = 0.0;
        if !record.bootstrap {
            source.demanded_chunks = source.demanded_chunks.saturating_add(1);
        }
    }
    record.references = record.references.saturating_add(references);
    if priority.is_finite() {
        record.priority = record.priority.max(priority);
    }
    record.last_demand_update = now;
    let mut became_queued = false;
    match &mut record.status {
        ChunkStatus::Absent => {
            replace_chunk_status(record, &mut source.status_counts, ChunkStatus::Queued);
            became_queued = true;
        }
        ChunkStatus::Ready {
            last_used_update, ..
        } => *last_used_update = now,
        _ => {}
    }
    if !record.bootstrap
        && (became_queued || (first_demand && matches!(record.status, ChunkStatus::Queued)))
    {
        source.demanded_queued_chunks = source.demanded_queued_chunks.saturating_add(1);
    }
    let maintenance = chunk_maintenance_deadline(record);
    if let Some(deadline) = maintenance {
        source.next_maintenance_update = Some(
            source
                .next_maintenance_update
                .map_or(deadline, |current| current.min(deadline)),
        );
    }
}

fn chunk_maintenance_deadline(record: &ChunkRecord) -> Option<u64> {
    let cooldown = (!record.bootstrap).then(|| {
        record
            .last_demand_update
            .saturating_add(UNUSED_COOLDOWN_UPDATES)
    });
    match record.status {
        ChunkStatus::RetryAt(retry_at) => Some(cooldown.map_or(retry_at, |at| at.min(retry_at))),
        ChunkStatus::Queued | ChunkStatus::Loading { .. } | ChunkStatus::Failed => cooldown,
        ChunkStatus::Absent | ChunkStatus::Ready { .. } => None,
    }
}

fn install_manifest(
    source: &mut SourceState,
    manifest: StreamedSogManifest,
    now: u64,
) -> std::result::Result<(), String> {
    let manifest = Arc::new(manifest);
    let mut ranges_by_chunk = vec![Vec::new(); manifest.chunks().len()];
    let page_capacity = NonZeroU32::new(DEFAULT_GAUSSIAN_PAGE_SPLATS as u32)
        .expect("Gaussian page capacity is non-zero and fits u32");
    let mut next_stable_page = 0_u64;
    let mut stable_page_bases = Vec::with_capacity(manifest.chunks().len());
    for chunk in manifest.chunks() {
        stable_page_bases.push(next_stable_page);
        let page_count = chunk.count().div_ceil(u64::from(page_capacity.get()));
        next_stable_page = next_stable_page
            .checked_add(page_count)
            .ok_or_else(|| "Streamed SOG stable page identity space overflowed u64".to_string())?;
        if next_stable_page > ENVIRONMENT_PAGE_NAMESPACE {
            return Err(format!(
                "Streamed SOG requires {next_stable_page} data pages, exceeding the 62-bit stable page namespace"
            ));
        }
    }
    for leaf in manifest.leaves() {
        for range in leaf.lods().iter().flatten().copied() {
            ranges_by_chunk[range.chunk().index() as usize].push(range);
        }
    }
    let mut bootstrap = vec![false; manifest.chunks().len()];
    for chunk in manifest.bootstrap_chunks() {
        bootstrap[chunk.index() as usize] = true;
    }
    let mut chunks = ChunkRecords {
        environment: None,
        data: Vec::with_capacity(manifest.chunks().len()),
    };
    if let Some(environment) = manifest.environment() {
        chunks.environment = Some(ChunkRecord {
            key: ChunkKey::Environment,
            descriptor: ChunkDescriptor {
                path: environment.to_owned(),
                source_kind: manifest
                    .environment_kind()
                    .expect("validated Streamed SOG environment is missing its source kind"),
                expected_count: None,
                lod_level: 0,
                stable_page_base: ENVIRONMENT_PAGE_NAMESPACE,
                ranges: Arc::<[StreamedSogRange]>::from([]),
            },
            bootstrap: true,
            demand_epoch: None,
            references: 0,
            priority: f32::MAX,
            last_demand_update: now,
            attempts: 0,
            request_generation: 0,
            status: ChunkStatus::Queued,
        });
    }
    for chunk in manifest.chunks() {
        debug_assert_eq!(chunks.data.len(), chunk.id().index() as usize);
        let is_bootstrap = bootstrap[chunk.id().index() as usize];
        chunks.data.push(ChunkRecord {
            key: ChunkKey::Data(chunk.id()),
            descriptor: ChunkDescriptor {
                path: chunk.path().to_owned(),
                source_kind: StreamedSogEnvironmentKind::Unbundled,
                expected_count: Some(chunk.count()),
                lod_level: chunk.lod_level(),
                stable_page_base: stable_page_bases[chunk.id().index() as usize],
                ranges: ranges_by_chunk[chunk.id().index() as usize].clone().into(),
            },
            bootstrap: is_bootstrap,
            demand_epoch: None,
            references: 0,
            priority: if is_bootstrap { f32::MAX } else { 0.0 },
            last_demand_update: now,
            attempts: 0,
            request_generation: 0,
            status: if is_bootstrap {
                ChunkStatus::Queued
            } else {
                ChunkStatus::Absent
            },
        });
    }
    let bootstrap_chunks = u32::try_from(chunks.values().filter(|record| record.bootstrap).count())
        .map_err(|_| "Streamed SOG bootstrap chunk count exceeds u32".to_string())?;
    let mut status_counts = ChunkStatusCounts::default();
    for record in chunks.values() {
        status_counts.add(&record.status, record.bootstrap);
    }
    source.manifest = Some(manifest);
    source.metadata = None;
    source.profile = None;
    source.chunks = chunks;
    source.demanded_chunks = 0;
    source.demanded_queued_chunks = 0;
    source.bootstrap_chunks = bootstrap_chunks;
    source.status_counts = status_counts;
    source.next_maintenance_update = None;
    source.phase = SourcePhase::Bootstrapping;
    source.invalidate_snapshot();
    Ok(())
}

fn apply_completion(
    state: &mut ManagerState,
    completion: Completion,
    settlements: &mut Vec<GaussianStreamSettlement>,
) {
    match completion {
        Completion::Manifest {
            handle,
            identity,
            generation,
            result,
        } => {
            let now = state.update;
            let Some(source) = state.sources.get_mut(&handle) else {
                return;
            };
            if source.identity != identity || source.generation != generation {
                return;
            }
            source.manifest_cancellation = None;
            match result {
                Ok(manifest) => {
                    if let Err(error) = install_manifest(source, manifest, now) {
                        transition_source_failed(source);
                        settle_source(source, handle, Err(error), settlements);
                    }
                }
                Err(error) => {
                    transition_source_failed(source);
                    settle_source(source, handle, Err(error), settlements);
                }
            }
        }
        Completion::Chunk {
            handle,
            identity,
            generation,
            request_id,
            request_generation,
            key,
            telemetry,
            result,
        } => {
            state.active_requests.remove(&(identity, request_id));
            let now = state.update;
            let Some(source) = state.sources.get_mut(&handle) else {
                return;
            };
            if source.identity != identity || source.generation != generation {
                return;
            }
            let Some(record) = source.chunks.get(key) else {
                return;
            };
            if !matches!(record.status, ChunkStatus::Loading { request_id: active, generation: active_generation, .. } if active == request_id && active_generation == request_generation)
            {
                return;
            }
            // IO/decode workers may finish after cancellation or replacement.
            // Publish cumulative work only after both source and request
            // generations have passed their authoritative state checks.
            source.telemetry.accumulate(telemetry);
            let mut bootstrap_failure = None;
            match result {
                Ok(payload) => {
                    if let Err(message) = accept_chunk_profile(source, key, &payload) {
                        let record = source
                            .chunks
                            .get_mut(key)
                            .expect("validated streamed chunk vanished");
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::Failed,
                        );
                        if record.bootstrap {
                            bootstrap_failure = Some(format!(
                                "Streamed SOG bootstrap chunk '{}' is incompatible: {message}",
                                record.descriptor.path
                            ));
                        }
                    } else {
                        source.cache_bytes =
                            source.cache_bytes.saturating_add(payload.resident_bytes);
                        let record = source
                            .chunks
                            .get_mut(key)
                            .expect("validated streamed chunk vanished");
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::Ready {
                                payload,
                                last_used_update: now,
                            },
                        );
                        record.attempts = 0;
                        source.cache_revision = source.cache_revision.saturating_add(1);
                        source.invalidate_snapshot();
                    }
                }
                Err(failure) => {
                    let record = source
                        .chunks
                        .get_mut(key)
                        .expect("completed streamed chunk vanished");
                    let retries_used = record.attempts.saturating_sub(1);
                    if failure.retryable && retries_used < MAX_CHUNK_RETRIES {
                        let delay = RETRY_BACKOFF_UPDATES[retries_used as usize];
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::RetryAt(now.saturating_add(delay)),
                        );
                    } else if failure.retryable && !record.bootstrap {
                        record.attempts = 0;
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::RetryAt(now.saturating_add(RETRY_RECOVERY_UPDATES)),
                        );
                    } else {
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::Failed,
                        );
                        if record.bootstrap {
                            bootstrap_failure = Some(format!(
                                "Streamed SOG bootstrap chunk '{}' failed: {}",
                                record.descriptor.path, failure.message
                            ));
                        }
                    }
                    if let Some(deadline) = chunk_maintenance_deadline(record) {
                        source.next_maintenance_update = Some(
                            source
                                .next_maintenance_update
                                .map_or(deadline, |current| current.min(deadline)),
                        );
                    }
                }
            }
            if let Some(failure) = bootstrap_failure {
                transition_source_failed(source);
                settle_source(source, handle, Err(failure), settlements);
                return;
            }
            if source.phase == SourcePhase::Bootstrapping && source.bootstrap_complete() {
                match build_streaming_metadata(source) {
                    Ok(metadata) => {
                        source.metadata = Some(Arc::new(metadata.clone()));
                        source.phase = SourcePhase::Ready;
                        settle_source(source, handle, Ok(metadata), settlements);
                    }
                    Err(error) => {
                        transition_source_failed(source);
                        settle_source(source, handle, Err(error), settlements);
                    }
                }
            }
            source.clear_quiescent_maintenance_deadline();
        }
    }
}

fn transition_source_failed(source: &mut SourceState) {
    source.phase = SourcePhase::Failed;
    source.generation = source.generation.saturating_add(1);
    cancel_source_reads(source);
    for record in source.chunks.values_mut() {
        replace_chunk_status(record, &mut source.status_counts, ChunkStatus::Failed);
        record.attempts = 0;
        record.request_generation = record.request_generation.saturating_add(1);
    }
    source.cache_bytes = 0;
    source.metadata = None;
    source.profile = None;
    source.cache_revision = source.cache_revision.saturating_add(1);
    source.demanded_queued_chunks = 0;
    source.next_maintenance_update = None;
    source.invalidate_snapshot();
}

fn cancel_source_reads(source: &mut SourceState) {
    if let Some(cancellation) = source.manifest_cancellation.take() {
        cancellation.cancel();
    }
    for record in source.chunks.values() {
        if let ChunkStatus::Loading { cancellation, .. } = &record.status {
            cancellation.cancel();
        }
    }
}

fn accept_chunk_profile(
    source: &mut SourceState,
    _key: ChunkKey,
    payload: &ChunkPayload,
) -> std::result::Result<(), String> {
    let Some(first) = payload.entries.first() else {
        return Err("chunk did not materialize any environment or leaf/LOD payload".to_string());
    };
    let profile = GaussianStreamProfile {
        sh_degree: first.asset().sh_degree(),
        source_basis: first.asset().source_basis(),
        settings: first.asset().settings(),
    };
    if payload.entries.iter().any(|entry| {
        entry.asset().sh_degree() != profile.sh_degree
            || entry.asset().source_basis() != profile.source_basis
            || entry.asset().settings() != profile.settings
    }) {
        return Err(
            "ranges inside one chunk disagree on SH degree, source basis, or render settings"
                .to_string(),
        );
    }
    if let Some(expected) = source.profile {
        if profile.sh_degree != expected.sh_degree
            || profile.source_basis != expected.source_basis
            || profile.settings != expected.settings
        {
            return Err(format!(
                "chunk profile (SH degree {}, source basis {:?}, settings {:?}) differs from source profile (SH degree {}, source basis {:?}, settings {:?})",
                profile.sh_degree,
                profile.source_basis,
                profile.settings,
                expected.sh_degree,
                expected.source_basis,
                expected.settings
            ));
        }
    } else {
        source.profile = Some(profile);
    }
    Ok(())
}

fn build_streaming_metadata(source: &SourceState) -> std::result::Result<GaussianAsset, String> {
    let manifest = source
        .manifest
        .as_ref()
        .ok_or_else(|| "Streamed SOG bootstrap completed without a manifest".to_string())?;
    let profile = source.profile.ok_or_else(|| {
        "Streamed SOG bootstrap completed without a decoded data profile".to_string()
    })?;
    let leaf_selection_points = manifest.leaves().iter().try_fold(0_u64, |total, leaf| {
        let leaf_max = leaf
            .lods()
            .iter()
            .flatten()
            .map(|range| range.count())
            .max()
            .ok_or_else(|| "Streamed SOG leaf has no selectable LOD".to_string())?;
        total
            .checked_add(leaf_max)
            .ok_or_else(|| "Streamed SOG maximum selected leaf count overflowed u64".to_string())
    })?;
    let environment_points = if manifest.environment().is_some() {
        let record = source
            .chunks
            .get(ChunkKey::Environment)
            .ok_or_else(|| "Streamed SOG manifest environment has no runtime chunk".to_string())?;
        let ChunkStatus::Ready { payload, .. } = &record.status else {
            return Err("Streamed SOG metadata built before its environment was ready".to_string());
        };
        payload
            .entries
            .iter()
            .find(|entry| entry.id() == GaussianStreamPayloadId::Environment)
            .map_or(0, GaussianStreamPayloadSnapshot::range_count)
    } else {
        0
    };
    let max_instance_points = leaf_selection_points
        .checked_add(environment_points)
        .ok_or_else(|| "Streamed SOG maximum logical instance count overflowed u64".to_string())?;
    u32::try_from(max_instance_points).map_err(|_| {
        format!(
            "Streamed SOG maximum logical instance count {max_instance_points} exceeds the u32 renderer workset ABI"
        )
    })?;
    let logical_full_detail_points = manifest
        .counts()
        .first()
        .copied()
        .ok_or_else(|| "Streamed SOG manifest has no full-detail count".to_string())?;
    u32::try_from(logical_full_detail_points).map_err(|_| {
        format!(
            "Streamed SOG full-detail count {logical_full_detail_points} exceeds the u32 runtime ABI"
        )
    })?;
    let logical_full_detail_points = usize::try_from(logical_full_detail_points).map_err(|_| {
        "Streamed SOG full-detail count does not fit the host usize capacity".to_string()
    })?;
    let bounds = manifest.bounds();
    GaussianAsset::new_streaming_metadata(
        logical_full_detail_points,
        profile.sh_degree,
        bounds.min().into(),
        bounds.max().into(),
        profile.source_basis,
        profile.settings,
    )
    .map_err(|error| format!("Invalid Streamed SOG metadata asset: {error}"))
}

fn settle_source(
    source: &mut SourceState,
    handle: GaussianAssetHandle,
    result: std::result::Result<GaussianAsset, String>,
    settlements: &mut Vec<GaussianStreamSettlement>,
) {
    if source.top_settled {
        return;
    }
    source.top_settled = true;
    settlements.push(GaussianStreamSettlement {
        handle,
        source: source.source.clone(),
        result,
    });
}

fn maintain_sources(state: &mut ManagerState, now: u64) {
    #[cfg(test)]
    let mut chunk_visits = 0_u64;
    for source in state.sources.values_mut() {
        if source
            .next_maintenance_update
            .is_none_or(|deadline| deadline > now)
        {
            continue;
        }
        source.next_maintenance_update = None;
        let demand_epoch = source.demand_epoch;
        for record in source.chunks.values_mut() {
            #[cfg(test)]
            {
                chunk_visits = chunk_visits.saturating_add(1);
            }
            if let ChunkStatus::RetryAt(retry_at) = record.status
                && now >= retry_at
            {
                if record.bootstrap || record.is_demanded(demand_epoch) {
                    replace_chunk_status(record, &mut source.status_counts, ChunkStatus::Queued);
                    if !record.bootstrap {
                        source.demanded_queued_chunks =
                            source.demanded_queued_chunks.saturating_add(1);
                    }
                } else {
                    replace_chunk_status(record, &mut source.status_counts, ChunkStatus::Absent);
                    record.attempts = 0;
                }
            }
            let unused = !record.bootstrap
                && !record.is_demanded(demand_epoch)
                && now.saturating_sub(record.last_demand_update) >= UNUSED_COOLDOWN_UPDATES;
            if unused {
                match &record.status {
                    ChunkStatus::Queued | ChunkStatus::RetryAt(_) | ChunkStatus::Failed => {
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::Absent,
                        );
                        record.attempts = 0;
                    }
                    ChunkStatus::Loading { cancellation, .. } => {
                        cancellation.cancel();
                        source.cancelled_requests = source.cancelled_requests.saturating_add(1);
                        record.request_generation = record.request_generation.saturating_add(1);
                        replace_chunk_status(
                            record,
                            &mut source.status_counts,
                            ChunkStatus::Absent,
                        );
                        record.attempts = 0;
                    }
                    _ => {}
                }
            }
            if let Some(deadline) = chunk_maintenance_deadline(record) {
                source.next_maintenance_update = Some(
                    source
                        .next_maintenance_update
                        .map_or(deadline, |current| current.min(deadline)),
                );
            }
        }
    }
    #[cfg(test)]
    {
        state.maintenance_chunk_visits =
            state.maintenance_chunk_visits.saturating_add(chunk_visits);
    }
    evict_cache(state, now);
}

fn evict_cache(state: &mut ManagerState, now: u64) {
    let mut resident_bytes = state
        .sources
        .values()
        .map(|source| source.cache_bytes)
        .fold(0_u64, u64::saturating_add);
    while resident_bytes > state.policy.cpu_cache_budget_bytes {
        let candidate = state
            .sources
            .iter()
            .flat_map(|(handle, source)| {
                let demand_epoch = source.demand_epoch;
                source.chunks.iter().filter_map(move |(key, record)| {
                    if record.bootstrap || record.is_demanded(demand_epoch) {
                        return None;
                    }
                    let ChunkStatus::Ready {
                        last_used_update, ..
                    } = record.status
                    else {
                        return None;
                    };
                    if now.saturating_sub(last_used_update) < UNUSED_COOLDOWN_UPDATES {
                        return None;
                    }
                    Some((*handle, source.identity, key, last_used_update))
                })
            })
            .min_by_key(|(_, identity, key, last_used)| (*last_used, *identity, *key));
        let Some((handle, _, key, _)) = candidate else {
            break;
        };
        let source = state
            .sources
            .get_mut(&handle)
            .expect("global cache candidate source vanished");
        let record = source
            .chunks
            .get_mut(key)
            .expect("cache candidate vanished");
        let ChunkStatus::Ready { payload, .. } = &record.status else {
            unreachable!();
        };
        resident_bytes = resident_bytes.saturating_sub(payload.resident_bytes);
        source.cache_bytes = source.cache_bytes.saturating_sub(payload.resident_bytes);
        replace_chunk_status(record, &mut source.status_counts, ChunkStatus::Absent);
        record.attempts = 0;
        source.evictions = source.evictions.saturating_add(1);
        source.cache_revision = source.cache_revision.saturating_add(1);
        source.invalidate_snapshot();
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    handle: GaussianAssetHandle,
    identity: GaussianStreamSourceIdentity,
    key: ChunkKey,
    bootstrap: bool,
    priority: f32,
}

fn schedule_jobs(state: &mut ManagerState) -> Vec<ChunkJob> {
    let mut jobs = Vec::new();
    #[cfg(test)]
    let mut chunk_visits = 0_u64;
    let logical_request_limit = state.policy.max_concurrent_chunk_requests as usize;
    let physical_request_limit = logical_request_limit.saturating_mul(2);
    let mut logical_request_count = state
        .sources
        .values()
        .map(|source| source.status_counts.loading as usize)
        .sum::<usize>();
    let mut queued_count = state
        .sources
        .values()
        .map(|source| {
            source
                .status_counts
                .bootstrap_queued
                .saturating_add(source.demanded_queued_chunks) as usize
        })
        .sum::<usize>();
    while logical_request_count < logical_request_limit
        && state.active_requests.len() < physical_request_limit
        && queued_count > 0
    {
        let mut best: Option<Candidate> = None;
        for (handle, source) in &state.sources {
            if source.phase == SourcePhase::Failed {
                continue;
            }
            for (key, record) in source.chunks.iter() {
                #[cfg(test)]
                {
                    chunk_visits = chunk_visits.saturating_add(1);
                }
                if !matches!(record.status, ChunkStatus::Queued)
                    || (!record.bootstrap && !record.is_demanded(source.demand_epoch))
                {
                    continue;
                }
                let candidate = Candidate {
                    handle: *handle,
                    identity: source.identity,
                    key,
                    bootstrap: record.bootstrap,
                    priority: record.priority,
                };
                let replace = best.is_none_or(|current| {
                    (candidate.bootstrap && !current.bootstrap)
                        || (candidate.bootstrap == current.bootstrap
                            && (candidate.priority.total_cmp(&current.priority).is_gt()
                                || (candidate.priority.total_cmp(&current.priority).is_eq()
                                    && (candidate.identity, candidate.key)
                                        < (current.identity, current.key))))
                });
                if replace {
                    best = Some(candidate);
                }
            }
        }
        let Some(candidate) = best else {
            break;
        };
        let request_id = state.next_request_id;
        state.next_request_id = state.next_request_id.saturating_add(1);
        let source = state
            .sources
            .get_mut(&candidate.handle)
            .expect("scheduled source vanished");
        let record = source
            .chunks
            .get_mut(candidate.key)
            .expect("scheduled chunk vanished");
        if record.attempts > 0 {
            source.retries = source.retries.saturating_add(1);
        }
        record.attempts = record.attempts.saturating_add(1);
        record.request_generation = record.request_generation.saturating_add(1);
        let request_generation = record.request_generation;
        let cancellation = AssetReadCancellation::default();
        replace_chunk_status(
            record,
            &mut source.status_counts,
            ChunkStatus::Loading {
                request_id,
                generation: request_generation,
                cancellation: cancellation.clone(),
            },
        );
        if !record.bootstrap {
            source.demanded_queued_chunks = source.demanded_queued_chunks.saturating_sub(1);
        }
        queued_count = queued_count.saturating_sub(1);
        state.active_requests.insert((source.identity, request_id));
        logical_request_count += 1;
        jobs.push(ChunkJob {
            handle: candidate.handle,
            identity: source.identity,
            generation: source.generation,
            request_id,
            request_generation,
            key: candidate.key,
            reader: source.reader.clone(),
            descriptor: record.descriptor.clone(),
            cancellation,
        });
    }
    #[cfg(test)]
    {
        state.scheduler_chunk_visits = state.scheduler_chunk_visits.saturating_add(chunk_visits);
    }
    jobs
}

pub(crate) async fn run_manifest_job(job: ManifestJob, tx: Sender<Completion>) {
    let result = job
        .reader
        .read_bytes_limited_cancellable(
            &job.filename,
            MAX_STREAMED_SOG_MANIFEST_BYTES,
            job.cancellation,
        )
        .await
        .and_then(|bytes| parse_streamed_sog_manifest(&bytes))
        .and_then(|manifest| {
            validate_manifest_compatibility(&manifest, job.compatibility)?;
            Ok(manifest)
        })
        .map_err(|error| error.to_string());
    let _ = tx.send(Completion::Manifest {
        handle: job.handle,
        identity: job.identity,
        generation: job.generation,
        result,
    });
}

fn validate_manifest_compatibility(
    manifest: &StreamedSogManifest,
    policy: GaussianStreamCompatibilityPolicy,
) -> Result<()> {
    if policy == GaussianStreamCompatibilityPolicy::FormalV1
        && manifest.compatibility() != StreamedSogCompatibility::FormalV1
    {
        return Err(Error::Asset(AssetError::Format(
            "Gaussian package requires formal Streamed SOG v1; pre-release manifests need the \
             explicit PlayCanvas compatibility policy"
                .to_string(),
        )));
    }
    if policy == GaussianStreamCompatibilityPolicy::FormalV1
        && manifest.environment_kind() == Some(StreamedSogEnvironmentKind::Bundled)
    {
        return Err(Error::Asset(AssetError::Format(
            "Gaussian package formal Streamed SOG v1 requires an unbundled environment meta.json"
                .to_string(),
        )));
    }
    Ok(())
}

pub(crate) async fn run_chunk_job(job: ChunkJob, tx: Sender<Completion>) {
    let handle = job.handle;
    let identity = job.identity;
    let generation = job.generation;
    let request_id = job.request_id;
    let request_generation = job.request_generation;
    let key = job.key;
    let (result, telemetry) = load_chunk(job).await;
    let _ = tx.send(Completion::Chunk {
        handle,
        identity,
        generation,
        request_id,
        request_generation,
        key,
        telemetry,
        result,
    });
}

async fn load_chunk(
    job: ChunkJob,
) -> (
    std::result::Result<Arc<ChunkPayload>, ChunkFailure>,
    ChunkLoadTelemetry,
) {
    let mut telemetry = ChunkLoadTelemetry::default();
    let fetch_start = Instant::now();
    let fetched = fetch_sog_chunk(&job.reader, &job.descriptor, job.cancellation.clone()).await;
    telemetry.fetch_wall_time_ns = duration_ns(fetch_start.elapsed());
    let fetched = match fetched {
        Ok(fetched) => {
            telemetry.successful_fetches = 1;
            telemetry.fetched_encoded_bytes = fetched.encoded_bytes();
            fetched
        }
        Err(error) => {
            telemetry.fetch_failures = 1;
            return (
                Err(ChunkFailure {
                    retryable: is_transient_stream_transport_error(&error),
                    message: error.to_string(),
                }),
                telemetry,
            );
        }
    };
    if job.cancellation.is_cancelled() {
        return (
            Err(ChunkFailure {
                retryable: false,
                message: AssetError::Cancelled.to_string(),
            }),
            telemetry,
        );
    }
    let key = job.key;
    let descriptor = job.descriptor;
    let decode_start = Instant::now();

    #[cfg(not(target_arch = "wasm32"))]
    let payload =
        match tokio::task::spawn_blocking(move || materialize_chunk(key, &descriptor, fetched))
            .await
        {
            Ok(payload) => payload,
            Err(error) => {
                telemetry.decode_wall_time_ns = duration_ns(decode_start.elapsed());
                telemetry.decode_failures = 1;
                return (
                    Err(ChunkFailure {
                        message: format!("Streamed SOG chunk decode task failed: {error}"),
                        retryable: true,
                    }),
                    telemetry,
                );
            }
        };

    #[cfg(target_arch = "wasm32")]
    let payload = materialize_chunk(key, &descriptor, fetched);

    telemetry.decode_wall_time_ns = duration_ns(decode_start.elapsed());
    match payload {
        Ok(payload) => {
            telemetry.successful_decodes = 1;
            telemetry.decoded_resident_bytes = payload.resident_bytes;
            (Ok(Arc::new(payload)), telemetry)
        }
        Err(error) => {
            telemetry.decode_failures = 1;
            (
                Err(ChunkFailure {
                    message: error.to_string(),
                    retryable: false,
                }),
                telemetry,
            )
        }
    }
}

fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

enum FetchedSogChunk {
    Unbundled {
        meta: Box<SogMeta>,
        streams: Vec<(String, Vec<u8>)>,
        encoded_bytes: u64,
    },
    Bundled {
        archive: Vec<u8>,
        encoded_bytes: u64,
    },
}

impl FetchedSogChunk {
    const fn encoded_bytes(&self) -> u64 {
        match self {
            Self::Unbundled { encoded_bytes, .. } | Self::Bundled { encoded_bytes, .. } => {
                *encoded_bytes
            }
        }
    }
}

async fn fetch_sog_chunk(
    root_reader: &AssetResourceResolver,
    descriptor: &ChunkDescriptor,
    cancellation: AssetReadCancellation,
) -> Result<FetchedSogChunk> {
    match descriptor.source_kind {
        StreamedSogEnvironmentKind::Unbundled => {
            fetch_unbundled_sog(root_reader, &descriptor.path, cancellation).await
        }
        StreamedSogEnvironmentKind::Bundled => {
            let archive = root_reader
                .read_bytes_limited_cancellable(
                    &descriptor.path,
                    sog::MAX_SOG_ARCHIVE_BYTES,
                    cancellation,
                )
                .await?;
            let encoded_bytes = archive.len() as u64;
            Ok(FetchedSogChunk::Bundled {
                archive,
                encoded_bytes,
            })
        }
    }
}

async fn fetch_unbundled_sog(
    root_reader: &AssetResourceResolver,
    metadata_path: &str,
    cancellation: AssetReadCancellation,
) -> Result<FetchedSogChunk> {
    let reader = root_reader.scoped_to_resource(metadata_path)?;
    let metadata_name = metadata_path.rsplit('/').next().unwrap_or(metadata_path);
    let meta_bytes = reader
        .read_bytes_limited_cancellable(
            metadata_name,
            sog::MAX_SOG_METADATA_BYTES,
            cancellation.clone(),
        )
        .await?;
    let metadata_bytes = meta_bytes.len() as u64;
    let meta = parse_gaussian_sog_meta(&meta_bytes)?;
    let files: Vec<_> = meta.stream_files().into_iter().map(str::to_owned).collect();
    let stream_count = files.len();
    let mut pending_streams = futures::stream::iter(files.into_iter().map(|file| {
        let reader = reader.clone();
        let cancellation = cancellation.clone();
        async move {
            if cancellation.is_cancelled() {
                return Err(Error::Asset(AssetError::Cancelled));
            }
            let bytes = reader
                .read_bytes_limited_cancellable(
                    &file,
                    sog::MAX_SOG_ENCODED_STREAM_BYTES,
                    cancellation,
                )
                .await?;
            Ok::<_, Error>((file, bytes))
        }
    }))
    .buffer_unordered(3);
    let mut streams = Vec::with_capacity(stream_count);
    let mut stream_bytes = 0_u64;
    let mut first_error = None;
    while let Some(result) = pending_streams.next().await {
        match result {
            Ok((file, bytes)) if first_error.is_none() => {
                let Some(total) = stream_bytes.checked_add(bytes.len() as u64) else {
                    cancellation.cancel();
                    first_error = Some(Error::Asset(AssetError::InvalidData(
                        "Streamed SOG encoded chunk byte total overflowed".to_string(),
                    )));
                    continue;
                };
                if total > sog::MAX_SOG_TOTAL_ENCODED_STREAM_BYTES {
                    cancellation.cancel();
                    first_error = Some(Error::Asset(AssetError::InvalidData(format!(
                        "Streamed SOG chunk streams have {total} bytes, exceeding the {} byte limit",
                        sog::MAX_SOG_TOTAL_ENCODED_STREAM_BYTES
                    ))));
                    continue;
                }
                stream_bytes = total;
                streams.push((file, bytes));
            }
            Err(error) if first_error.is_none() => {
                // A Chunk completion is also the physical-transport completion
                // used by the scheduler. Cancel siblings, but keep draining
                // the bounded in-flight set before reporting this job done.
                cancellation.cancel();
                first_error = Some(error);
            }
            Ok(_) | Err(_) => {}
        }
    }
    if let Some(error) = first_error {
        return Err(error);
    }
    let encoded_bytes = metadata_bytes.checked_add(stream_bytes).ok_or_else(|| {
        Error::Asset(AssetError::InvalidData(
            "Streamed SOG encoded chunk byte total overflowed".to_string(),
        ))
    })?;
    Ok(FetchedSogChunk::Unbundled {
        meta: Box::new(meta),
        streams,
        encoded_bytes,
    })
}

fn materialize_chunk(
    key: ChunkKey,
    descriptor: &ChunkDescriptor,
    fetched: FetchedSogChunk,
) -> Result<ChunkPayload> {
    let lod = match key {
        ChunkKey::Environment => 0,
        ChunkKey::Data(_) => u16::try_from(descriptor.lod_level).map_err(|_| {
            Error::Asset(AssetError::InvalidData(format!(
                "Streamed SOG LOD {} exceeds the Gaussian page ABI",
                descriptor.lod_level
            )))
        })?,
    };
    let asset = match fetched {
        FetchedSogChunk::Unbundled { meta, streams, .. } => {
            let count = meta.count() as usize;
            let decoded = decode_gaussian_sog_chunk(*meta, streams)?;
            Arc::new(decode_gaussian_sog_chunk_range(&decoded, 0..count, lod)?)
        }
        FetchedSogChunk::Bundled { archive, .. } => {
            if !matches!(key, ChunkKey::Environment) {
                return Err(Error::Asset(AssetError::InvalidData(
                    "Only a Streamed SOG environment may use a bundled .sog archive".to_string(),
                )));
            }
            Arc::new(sog::load_gaussian_sog(Cursor::new(archive))?)
        }
    };
    if let Some(expected) = descriptor.expected_count
        && asset.num_points() as u64 != expected
    {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "Streamed SOG chunk '{}' declares {} splats; lod-meta expects {expected}",
            descriptor.path,
            asset.num_points()
        ))));
    }
    let count = asset.num_points();
    let chunk_page_keys =
        stable_page_keys(descriptor.stable_page_base, asset.pages().len(), "chunk")?;
    let resident_bytes = asset.resident_source_bytes() as u64;
    let mut entries = Vec::new();
    match key {
        ChunkKey::Environment => {
            let range_count = count as u64;
            let segments = page_segments(&asset, 0, range_count)?;
            let page_keys = payload_page_keys(&chunk_page_keys, &segments)?;
            entries.push(GaussianStreamPayloadSnapshot {
                id: GaussianStreamPayloadId::Environment,
                asset,
                page_keys,
                segments,
                range_offset: 0,
                range_count,
            });
        }
        ChunkKey::Data(_) => {
            for range in descriptor.ranges.iter().copied() {
                let segments = page_segments(&asset, range.offset(), range.count())?;
                let page_keys = payload_page_keys(&chunk_page_keys, &segments)?;
                entries.push(GaussianStreamPayloadSnapshot {
                    id: GaussianStreamPayloadId::Range(range.id()),
                    asset: Arc::clone(&asset),
                    page_keys,
                    segments,
                    range_offset: range.offset(),
                    range_count: range.count(),
                });
            }
        }
    }
    Ok(ChunkPayload {
        entries,
        resident_bytes,
    })
}

fn page_segments(
    asset: &GaussianAsset,
    range_offset: u64,
    range_count: u64,
) -> Result<Arc<[GaussianStreamPageSegment]>> {
    let range_end = range_offset.checked_add(range_count).ok_or_else(|| {
        Error::Asset(AssetError::InvalidData(
            "Streamed SOG range end overflowed u64".to_string(),
        ))
    })?;
    if range_end > asset.num_points() as u64 {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "Streamed SOG range {range_offset}..{range_end} exceeds decoded chunk count {}",
            asset.num_points()
        ))));
    }
    let mut segments = Vec::new();
    for (page_index, page) in asset.pages().iter().enumerate() {
        let page_start = page.point_offset();
        let page_end = page_start.saturating_add(page.point_count() as u64);
        let segment_start = page_start.max(range_offset);
        let segment_end = page_end.min(range_end);
        if segment_start >= segment_end {
            continue;
        }
        segments.push(GaussianStreamPageSegment {
            page_index: u32::try_from(page_index).map_err(|_| {
                Error::Asset(AssetError::InvalidData(
                    "Streamed SOG physical page index exceeds u32".to_string(),
                ))
            })?,
            source_start: u32::try_from(segment_start - page_start).map_err(|_| {
                Error::Asset(AssetError::InvalidData(
                    "Streamed SOG page-local range offset exceeds u32".to_string(),
                ))
            })?,
            count: u32::try_from(segment_end - segment_start).map_err(|_| {
                Error::Asset(AssetError::InvalidData(
                    "Streamed SOG page-local range count exceeds u32".to_string(),
                ))
            })?,
        });
    }
    let covered = segments
        .iter()
        .map(|segment| u64::from(segment.count))
        .sum::<u64>();
    if covered != range_count {
        return Err(Error::Asset(AssetError::InvalidData(format!(
            "Streamed SOG page segments cover {covered} splats; range declares {range_count}"
        ))));
    }
    Ok(segments.into())
}

fn payload_page_keys(
    chunk_page_keys: &[GaussianSourcePageKey],
    segments: &[GaussianStreamPageSegment],
) -> Result<Arc<[GaussianSourcePageKey]>> {
    segments
        .iter()
        .map(|segment| {
            chunk_page_keys
                .get(segment.page_index as usize)
                .copied()
                .ok_or_else(|| {
                    Error::Asset(AssetError::InvalidData(format!(
                        "Streamed SOG payload references missing physical page {}",
                        segment.page_index
                    )))
                })
        })
        .collect::<Result<Vec<_>>>()
        .map(Arc::from)
}

fn stable_page_keys(
    base: u64,
    page_count: usize,
    payload_kind: &str,
) -> Result<Arc<[GaussianSourcePageKey]>> {
    (0..page_count)
        .map(|page_index| {
            let page_index = u64::try_from(page_index).map_err(|_| {
                Error::Asset(AssetError::InvalidData(format!(
                    "Streamed SOG {payload_kind} page index does not fit u64"
                )))
            })?;
            let stable_key = base.checked_add(page_index).ok_or_else(|| {
                Error::Asset(AssetError::InvalidData(format!(
                    "Streamed SOG {payload_kind} stable page key overflowed u64"
                )))
            })?;
            GaussianSourcePageKey::streamed(stable_key).map_err(|error| {
                Error::Asset(AssetError::InvalidData(format!(
                    "Invalid Streamed SOG {payload_kind} page key: {error}"
                )))
            })
        })
        .collect::<Result<Vec<_>>>()
        .map(Arc::from)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::io::{Cursor, Read as _};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use glam::Vec3;

    use crate::AssetServer;
    use crate::io::AssetReaderVariant;
    use crate::storage::AssetStorage;

    use super::*;

    #[test]
    fn runtime_policy_rejects_request_starvation_transactionally() {
        let manager = GaussianStreamManager::new();
        let initial = manager.policy();
        let invalid = GaussianStreamPolicy {
            max_concurrent_chunk_requests: 0,
            ..initial
        };
        assert!(manager.set_policy(invalid).is_err());
        assert_eq!(manager.policy(), initial);

        let configured = GaussianStreamPolicy {
            cpu_cache_budget_bytes: 64 * 1024 * 1024,
            max_concurrent_chunk_requests: 4,
        };
        manager.set_policy(configured).unwrap();
        assert_eq!(manager.policy(), configured);
    }

    #[test]
    fn repeated_demand_epoch_skips_the_manager_lock() {
        let manager = GaussianStreamManager::new();
        assert!(manager.begin_demand_epoch(17));
        assert_eq!(manager.demand_epoch_lock_count.load(Ordering::Relaxed), 1);
        assert!(manager.begin_demand_epoch(17));
        assert!(manager.begin_demand_epoch(17));
        assert_eq!(
            manager.demand_epoch_lock_count.load(Ordering::Relaxed),
            1,
            "same-frame view entry must stop at the published atomic epoch"
        );
        assert!(!manager.begin_demand_epoch(16));
        assert_eq!(
            manager.demand_epoch_lock_count.load(Ordering::Relaxed),
            2,
            "a distinct stale epoch must still consult the locked authority"
        );
        assert!(manager.begin_demand_epoch(18));
        assert_eq!(manager.demand_epoch_lock_count.load(Ordering::Relaxed), 3);

        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let missing = storage.reserve();
        assert!(!manager.submit_demands(missing, 19, &[]));
        assert!(manager.begin_demand_epoch(19));
        assert_eq!(
            manager.demand_epoch_lock_count.load(Ordering::Relaxed),
            3,
            "range submission must publish an internally advanced epoch"
        );
        assert!(!manager.submit_chunk_demands(missing, 20, &[]));
        assert!(manager.begin_demand_epoch(20));
        assert_eq!(
            manager.demand_epoch_lock_count.load(Ordering::Relaxed),
            3,
            "chunk submission must publish an internally advanced epoch"
        );
    }

    #[test]
    fn demand_epoch_serial_order_survives_u64_wrap() {
        let manager = GaussianStreamManager::new();
        assert!(manager.begin_demand_epoch(u64::MAX - 1));
        assert!(manager.begin_demand_epoch(u64::MAX));
        assert!(manager.begin_demand_epoch(u64::MAX));
        assert!(manager.begin_demand_epoch(0));
        assert!(manager.begin_demand_epoch(1));
        assert!(!manager.begin_demand_epoch(u64::MAX));
        assert_eq!(manager.state.lock().demand_epoch, Some(1));
    }

    const SOG_FIXTURE: &[u8] =
        include_bytes!("../tests/fixtures/sog_v2/playcanvas_3_1_4_minimal.sog");
    static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

    struct FixtureDirectory(PathBuf);

    impl Drop for FixtureDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn streamed_fixture() -> FixtureDirectory {
        let root = std::env::temp_dir().join(format!(
            "myth-streamed-sog-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        let chunk_root = root.join("chunks").join("coarse");
        std::fs::create_dir_all(&chunk_root).unwrap();
        let mut archive = zip::ZipArchive::new(Cursor::new(SOG_FIXTURE)).unwrap();
        for index in 0..archive.len() {
            let mut entry = archive.by_index(index).unwrap();
            let output = chunk_root.join(entry.name());
            if let Some(parent) = output.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            std::fs::write(output, bytes).unwrap();
        }
        let manifest = r#"{
            "version": 1,
            "asset": { "generator": "myth-test" },
            "count": 16,
            "counts": [16],
            "lodLevels": 1,
            "filenames": ["chunks/coarse/meta.json"],
            "tree": {
                "bound": { "min": [-1, 0, -2], "max": [2, 0, 1] },
                "children": [
                    {
                        "bound": { "min": [-1, 0, -2], "max": [0.5, 0, 1] },
                        "lods": { "0": { "file": 0, "offset": 0, "count": 8 } }
                    },
                    {
                        "bound": { "min": [0.5, 0, -2], "max": [2, 0, 1] },
                        "lods": { "0": { "file": 0, "offset": 8, "count": 8 } }
                    }
                ]
            }
        }"#;
        std::fs::write(root.join("lod-meta.json"), manifest).unwrap();
        FixtureDirectory(root)
    }

    fn set_fixture_environment(fixture: &FixtureDirectory, environment: &str) {
        let manifest_path = fixture.0.join("lod-meta.json");
        let manifest = std::fs::read_to_string(&manifest_path).unwrap().replacen(
            "\"filenames\":",
            &format!("\"environment\": \"{environment}\",\n            \"filenames\":"),
            1,
        );
        std::fs::write(manifest_path, manifest).unwrap();
    }

    fn wait_for_stream(assets: &AssetServer, handle: GaussianAssetHandle) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !assets.gaussian_assets.is_loaded(handle) {
            assets.process_loading_events();
            if let Some(error) = assets.gaussian_assets.get_error(handle) {
                panic!("Streamed SOG fixture failed: {error}");
            }
            assert!(Instant::now() < deadline, "Streamed SOG fixture timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn nested_streamed_source_settles_only_with_complete_chunk_segments() {
        let fixture = streamed_fixture();
        let assets = AssetServer::new();
        // A String retains Windows backslashes, exercising exact lod-meta recognition.
        let source = fixture
            .0
            .join("lod-meta.json")
            .to_string_lossy()
            .into_owned();
        let handle = assets.load_gaussian_sog(source);
        wait_for_stream(&assets, handle);

        let metadata = assets.gaussian_assets.get(handle).unwrap();
        assert!(metadata.is_streaming_metadata());
        assert_eq!(metadata.num_points(), 16);
        assert!(metadata.pages().is_empty());

        let snapshot = assets.streamed_sog_snapshot(handle).unwrap();
        assert!(snapshot.coarse_ready());
        assert_eq!(snapshot.source_identity(), metadata.source_identity());
        let first_range = snapshot.manifest().leaves()[0].lod(0).unwrap();
        let second_range = snapshot.manifest().leaves()[1].lod(0).unwrap();
        let first = snapshot
            .payload(GaussianStreamPayloadId::Range(first_range.id()))
            .unwrap();
        let second = snapshot
            .payload(GaussianStreamPayloadId::Range(second_range.id()))
            .unwrap();
        assert!(first.is_complete() && second.is_complete());
        assert_eq!(
            first.page_keys().as_ref(),
            first
                .pages()
                .map(GaussianStreamPageSnapshot::key)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            second.page_keys().as_ref(),
            second
                .pages()
                .map(GaussianStreamPageSnapshot::key)
                .collect::<Vec<_>>()
        );
        assert_eq!((first.range_offset(), first.range_count()), (0, 8));
        assert_eq!((second.range_offset(), second.range_count()), (8, 8));
        assert!(Arc::ptr_eq(first.asset(), second.asset()));
        let first_page = first.pages().next().unwrap();
        let second_page = second.pages().next().unwrap();
        assert_eq!(first_page.key(), second_page.key());
        assert_eq!((first_page.source_start(), first_page.count()), (0, 8));
        assert_eq!((second_page.source_start(), second_page.count()), (8, 8));
        assert!(first_page.key().streamed_key().is_some());

        assets.gaussian_assets.remove(handle).unwrap();
        assets.process_loading_events();
        assert!(assets.streamed_sog_snapshot(handle).is_none());
        let reloaded = assets.load_gaussian_sog(
            fixture
                .0
                .join("lod-meta.json")
                .to_string_lossy()
                .into_owned(),
        );
        assert_ne!(reloaded, handle);
        wait_for_stream(&assets, reloaded);
        assert!(assets.streamed_sog_snapshot(reloaded).is_some());

        let pending_assets = AssetServer::new();
        let pending = pending_assets.load_gaussian_sog(
            fixture
                .0
                .join("lod-meta.json")
                .to_string_lossy()
                .into_owned(),
        );
        assert_eq!(pending_assets.loading_progress().pending, 1);
        pending_assets
            .gaussian_assets
            .mark_failed(pending, "external replacement".to_string());
        pending_assets.process_loading_events();
        assert_eq!(pending_assets.loading_progress().pending, 0);
        assert_eq!(pending_assets.loading_progress().completed, 1);
        assert!(pending_assets.streamed_sog_snapshot(pending).is_none());
    }

    #[test]
    fn payload_page_keys_exclude_unreferenced_chunk_pages() {
        let chunk_page_keys = stable_page_keys(40, 3, "test chunk").unwrap();
        let segments = [
            GaussianStreamPageSegment {
                page_index: 1,
                source_start: 3,
                count: 5,
            },
            GaussianStreamPageSegment {
                page_index: 2,
                source_start: 0,
                count: 7,
            },
        ];

        let payload_page_keys = payload_page_keys(&chunk_page_keys, &segments).unwrap();

        assert_eq!(
            payload_page_keys.as_ref(),
            &chunk_page_keys[1..=2],
            "a Range closure must not inherit unrelated Pages from its source chunk"
        );
    }

    #[test]
    fn streamed_source_bootstraps_official_bundled_environment() {
        let fixture = streamed_fixture();
        let environment_path = fixture.0.join("environment").join("environment.sog");
        std::fs::create_dir_all(environment_path.parent().unwrap()).unwrap();
        std::fs::write(&environment_path, SOG_FIXTURE).unwrap();
        set_fixture_environment(&fixture, "environment/environment.sog");

        let assets = AssetServer::new();
        let handle = assets.load_gaussian_sog(
            fixture
                .0
                .join("lod-meta.json")
                .to_string_lossy()
                .into_owned(),
        );
        wait_for_stream(&assets, handle);

        let metadata = assets.gaussian_assets.get(handle).unwrap();
        assert!(metadata.is_streaming_metadata());
        assert_eq!(metadata.num_points(), 16);
        let snapshot = assets.streamed_sog_snapshot(handle).unwrap();
        assert!(snapshot.coarse_ready());
        assert_eq!(
            snapshot.manifest().environment(),
            Some("environment/environment.sog")
        );
        let environment = snapshot
            .payload(GaussianStreamPayloadId::Environment)
            .unwrap();
        assert!(environment.is_complete());
        assert_eq!(environment.asset().num_points(), 16);
        assert_eq!(
            (environment.range_offset(), environment.range_count()),
            (0, 16)
        );
    }

    #[test]
    fn streamed_source_preserves_unbundled_environment_behavior() {
        let fixture = streamed_fixture();
        set_fixture_environment(&fixture, "chunks/coarse/meta.json");

        let assets = AssetServer::new();
        let handle = assets.load_gaussian_sog(
            fixture
                .0
                .join("lod-meta.json")
                .to_string_lossy()
                .into_owned(),
        );
        wait_for_stream(&assets, handle);

        let metadata = assets.gaussian_assets.get(handle).unwrap();
        assert_eq!(metadata.num_points(), 16);
        let snapshot = assets.streamed_sog_snapshot(handle).unwrap();
        assert_eq!(
            snapshot.manifest().environment(),
            Some("chunks/coarse/meta.json")
        );
        let environment = snapshot
            .payload(GaussianStreamPayloadId::Environment)
            .unwrap();
        assert!(environment.is_complete());
        assert_eq!(environment.asset().num_points(), 16);
    }

    fn one_lod_manifest() -> StreamedSogManifest {
        parse_streamed_sog_manifest(
            br#"{
                "version": 1,
                "count": 2,
                "counts": [2],
                "lodLevels": 1,
                "filenames": ["coarse/meta.json"],
                "tree": {
                    "bound": { "min": [0, 0, 0], "max": [2, 1, 1] },
                    "children": [
                        {
                            "bound": { "min": [0, 0, 0], "max": [1, 1, 1] },
                            "lods": { "0": { "file": 0, "offset": 0, "count": 1 } }
                        },
                        {
                            "bound": { "min": [1, 0, 0], "max": [2, 1, 1] },
                            "lods": { "0": { "file": 0, "offset": 1, "count": 1 } }
                        }
                    ]
                }
            }"#,
        )
        .unwrap()
    }

    fn lifecycle_manifest() -> StreamedSogManifest {
        parse_streamed_sog_manifest(
            br#"{
                "version": 1,
                "count": 36,
                "counts": [30, 6],
                "lodLevels": 2,
                "filenames": [
                    "coarse/a/meta.json",
                    "coarse/b/meta.json",
                    "coarse/c/meta.json",
                    "fine/meta.json"
                ],
                "tree": {
                    "bound": { "min": [0, 0, 0], "max": [3, 1, 1] },
                    "children": [
                        {
                            "bound": { "min": [0, 0, 0], "max": [1, 1, 1] },
                            "lods": {
                                "0": { "file": 3, "offset": 0, "count": 10 },
                                "1": { "file": 0, "offset": 0, "count": 2 }
                            }
                        },
                        {
                            "bound": { "min": [1, 0, 0], "max": [3, 1, 1] },
                            "children": [
                                {
                                    "bound": { "min": [1, 0, 0], "max": [2, 1, 1] },
                                    "lods": {
                                        "0": { "file": 3, "offset": 10, "count": 10 },
                                        "1": { "file": 1, "offset": 0, "count": 2 }
                                    }
                                },
                                {
                                    "bound": { "min": [2, 0, 0], "max": [3, 1, 1] },
                                    "lods": {
                                        "0": { "file": 3, "offset": 20, "count": 10 },
                                        "1": { "file": 2, "offset": 0, "count": 2 }
                                    }
                                }
                            ]
                        }
                    ]
                }
            }"#,
        )
        .unwrap()
    }

    fn assert_incremental_chunk_state(source: &SourceState) {
        let mut status_counts = ChunkStatusCounts::default();
        let mut demanded_chunks = 0_u32;
        let mut demanded_queued_chunks = 0_u32;
        for record in source.chunks.values() {
            status_counts.add(&record.status, record.bootstrap);
            if !record.bootstrap && record.is_demanded(source.demand_epoch) {
                demanded_chunks = demanded_chunks.saturating_add(1);
                if matches!(record.status, ChunkStatus::Queued) {
                    demanded_queued_chunks = demanded_queued_chunks.saturating_add(1);
                }
            }
        }
        assert_eq!(source.status_counts, status_counts);
        assert_eq!(source.demanded_chunks, demanded_chunks);
        assert_eq!(source.demanded_queued_chunks, demanded_queued_chunks);
    }

    fn ready_view_demand_source(
        manager: &GaussianStreamManager,
        storage: &AssetStorage<GaussianAssetHandle, GaussianAsset>,
    ) -> (GaussianAssetHandle, StreamedSogChunkId) {
        let handle = storage.reserve();
        let manifest = lifecycle_manifest();
        let fine = manifest.leaves()[0].lod(0).unwrap().chunk();
        let source = String::from(r"C:\virtual\view-lod-meta.json");
        let reader = AssetResourceResolver::unrestricted(AssetReaderVariant::new(&source).unwrap());
        let job = manager.begin_source(
            handle,
            source,
            reader,
            "view-lod-meta.json".into(),
            GaussianStreamCompatibilityPolicy::FormalV1,
        );
        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: job.identity,
                generation: job.generation,
                result: Ok(manifest),
            })
            .unwrap();
        for _ in 0..8 {
            let update = manager.update();
            for job in &update.jobs {
                finish_fake_chunk(manager, job);
            }
            if manager.state.lock().sources[&handle].coarse_ready() {
                return (handle, fine);
            }
        }
        panic!("synthetic SOG bootstrap did not settle");
    }

    fn view_chunk(
        chunk: StreamedSogChunkId,
        references: u32,
        priority: f32,
    ) -> Vec<GaussianStreamChunkDemand> {
        vec![GaussianStreamChunkDemand {
            chunk,
            references,
            priority,
        }]
    }

    #[test]
    fn view_demands_keep_fast_slow_and_cross_renderer_consumers_independent() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let manager = GaussianStreamManager::new();
        let (first, first_fine) = ready_view_demand_source(&manager, &storage);
        let (second, second_fine) = ready_view_demand_source(&manager, &storage);
        let renderer = GaussianStreamDemandProducer::new();
        let fast = renderer.for_view(11);
        let sibling = renderer.for_view(22);
        let slow = GaussianStreamDemandProducer::new().for_view(11);
        assert!(manager.begin_view_demands(fast, 1, 1000));
        assert!(manager.submit_view_chunk_demands(
            first,
            None,
            fast,
            1,
            1000,
            view_chunk(first_fine, 2, 0.8)
        ));
        assert!(manager.begin_view_demands(sibling, 1, 1));
        assert!(manager.submit_view_chunk_demands(
            second,
            None,
            sibling,
            1,
            1,
            view_chunk(second_fine, 1, 0.2)
        ));
        // Another renderer's local frame zero is not stale relative to 1000.
        assert!(manager.begin_view_demands(slow, 1, 0));
        assert!(manager.submit_view_chunk_demands(
            first,
            None,
            slow,
            1,
            0,
            view_chunk(first_fine, 3, 0.3)
        ));
        {
            let state = manager.state.lock();
            let source = &state.sources[&first];
            assert_eq!(source.chunks[&ChunkKey::Data(first_fine)].references, 5);
            assert!(
                (source.chunks[&ChunkKey::Data(first_fine)].priority - 0.8).abs() < f32::EPSILON
            );
            assert_incremental_chunk_state(source);
        }
        let loading = manager.update();
        assert_eq!(
            loading.jobs.len(),
            2,
            "both views must reach the chunk scheduler"
        );
        for epoch in 1001..1110 {
            // The fast view now sees nothing. Its frames and asset updates must
            // neither erase nor age out another producer's in-flight request.
            assert!(manager.begin_view_demands(fast, 1, epoch));
            assert!(manager.update().jobs.is_empty());
        }
        assert!(
            loading
                .jobs
                .iter()
                .all(|job| !job.cancellation.is_cancelled())
        );
        let state = manager.state.lock();
        assert_eq!(
            state.sources[&first].chunks[&ChunkKey::Data(first_fine)].references,
            3
        );
        assert_eq!(state.sources[&second].demanded_chunks, 1);
        assert_incremental_chunk_state(&state.sources[&first]);
        assert_incremental_chunk_state(&state.sources[&second]);
    }

    #[test]
    fn view_demands_move_existing_storage_and_replace_without_double_counting() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let manager = GaussianStreamManager::new();
        let (handle, fine) = ready_view_demand_source(&manager, &storage);
        let producer = GaussianStreamDemandProducer::new();
        assert!(manager.begin_view_demands(producer, 1, 7));
        let demands = view_chunk(fine, 4, 0.5);
        assert!(manager.submit_view_chunk_demands(handle, None, producer, 1, 7, demands));
        assert!(manager.begin_view_demands(producer, 1, 7));
        assert!(manager.submit_view_chunk_demands(
            handle,
            None,
            producer,
            1,
            7,
            view_chunk(fine, 2, 0.1)
        ));
        let state = manager.state.lock();
        let source = &state.sources[&handle];
        assert_eq!(source.chunks[&ChunkKey::Data(fine)].references, 2);
        assert!((source.chunks[&ChunkKey::Data(fine)].priority - 0.1).abs() < f32::EPSILON);
        assert_incremental_chunk_state(source);
    }

    #[test]
    fn view_demands_scene_switch_empty_frame_and_cancel_only_release_their_owner() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let manager = GaussianStreamManager::new();
        let (handle, fine) = ready_view_demand_source(&manager, &storage);
        let a = GaussianStreamDemandProducer::new();
        let b = a.for_view(2);
        for producer in [a, b] {
            assert!(manager.begin_view_demands(producer, 1, 10));
            assert!(manager.submit_view_chunk_demands(
                handle,
                None,
                producer,
                1,
                10,
                view_chunk(fine, 1, 1.0)
            ));
        }
        assert!(manager.begin_view_demands(a, 2, 11));
        assert!(!manager.submit_view_chunk_demands(
            handle,
            None,
            a,
            1,
            11,
            view_chunk(fine, 50, 1.0)
        ));
        assert!(!manager.begin_view_demands(a, 1, 10));
        assert_eq!(
            manager.state.lock().sources[&handle].chunks[&ChunkKey::Data(fine)].references,
            1
        );
        manager.cancel_view_demands(a);
        assert_eq!(manager.state.lock().sources[&handle].demanded_chunks, 1);
        assert!(manager.begin_view_demands(b, 1, 11));
        assert_eq!(manager.state.lock().sources[&handle].demanded_chunks, 0);
        assert!(manager.submit_view_chunk_demands(
            handle,
            None,
            b,
            1,
            11,
            view_chunk(fine, 1, 1.0)
        ));
        let loading = manager.update();
        assert_eq!(loading.jobs.len(), 1);
        manager.cancel_view_demands(b);
        assert!(!manager.submit_view_chunk_demands(
            handle,
            None,
            b,
            1,
            11,
            view_chunk(fine, 1, 1.0)
        ));
        for _ in 0..=UNUSED_COOLDOWN_UPDATES {
            manager.update();
        }
        assert!(loading.jobs[0].cancellation.is_cancelled());
        assert_incremental_chunk_state(&manager.state.lock().sources[&handle]);
    }

    #[test]
    fn view_demands_expire_by_monotonic_time_not_another_views_frame_clock() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let manager = GaussianStreamManager::new();
        let (handle, fine) = ready_view_demand_source(&manager, &storage);
        let a = GaussianStreamDemandProducer::new();
        let b = a.for_view(1);
        for (producer, epoch) in [(a, 1), (b, u64::MAX - 1)] {
            assert!(manager.begin_view_demands(producer, 1, epoch));
            assert!(manager.submit_view_chunk_demands(
                handle,
                None,
                producer,
                1,
                epoch,
                view_chunk(fine, 1, 0.2)
            ));
        }
        let mut state = manager.state.lock();
        let start = Instant::now();
        state.view_producers.get_mut(&a).unwrap().last_seen = start;
        state.view_producers.get_mut(&b).unwrap().last_seen = start + Duration::from_secs(1);
        expire_view_demands(&mut state, start + VIEW_DEMAND_LEASE_TTL);
        assert!(!state.view_producers.contains_key(&a));
        assert!(state.view_producers.contains_key(&b));
        let source = &state.sources[&handle];
        assert_eq!(source.chunks[&ChunkKey::Data(fine)].references, 1);
        assert_incremental_chunk_state(source);
        expire_view_demands(
            &mut state,
            start + VIEW_DEMAND_LEASE_TTL + Duration::from_secs(1),
        );
        assert!(state.view_producers.is_empty());
        assert_eq!(state.sources[&handle].demanded_chunks, 0);
        assert_incremental_chunk_state(&state.sources[&handle]);
    }

    #[test]
    fn view_demands_coexist_with_the_legacy_epoch_consumer() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let manager = GaussianStreamManager::new();
        let (handle, fine) = ready_view_demand_source(&manager, &storage);
        assert!(manager.submit_chunk_demands(handle, 30, &view_chunk(fine, 2, 0.9)));
        let producer = GaussianStreamDemandProducer::new();
        assert!(manager.begin_view_demands(producer, 1, 0));
        assert!(manager.submit_view_chunk_demands(
            handle,
            None,
            producer,
            1,
            0,
            view_chunk(fine, 3, 0.1)
        ));
        assert_eq!(
            manager.state.lock().sources[&handle].chunks[&ChunkKey::Data(fine)].references,
            5
        );
        assert!(manager.begin_demand_epoch(31));
        assert_eq!(
            manager.state.lock().sources[&handle].chunks[&ChunkKey::Data(fine)].references,
            3
        );
        assert!(manager.submit_chunk_demands(handle, 31, &view_chunk(fine, 4, 0.7)));
        assert_eq!(
            manager.state.lock().sources[&handle].chunks[&ChunkKey::Data(fine)].references,
            7
        );
        manager.cancel_view_demands(producer);
        assert_eq!(
            manager.state.lock().sources[&handle].chunks[&ChunkKey::Data(fine)].references,
            4
        );
        assert!(manager.begin_demand_epoch(32));
        let state = manager.state.lock();
        assert_eq!(state.sources[&handle].demanded_chunks, 0);
        assert_incremental_chunk_state(&state.sources[&handle]);
    }

    #[test]
    fn dense_payload_lookup_rejects_foreign_lod_before_slot_alias() {
        let target_manifest = one_lod_manifest();
        let target_second = target_manifest.leaves()[1].lod(0).unwrap().id();
        let foreign_lod_one = lifecycle_manifest().leaves()[0].lod(1).unwrap().id();
        let metadata = Arc::new(
            GaussianAsset::new_streaming_metadata(
                2,
                0,
                Vec3::ZERO,
                Vec3::ONE,
                GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
                GaussianAssetSettings::default(),
            )
            .unwrap(),
        );
        let snapshot = GaussianStreamSnapshot {
            metadata,
            cache_revision: 0,
            manifest: Arc::new(target_manifest),
            coarse_ready: true,
            cache: Arc::new(CacheSnapshot {
                payloads: Vec::new(),
                environment_index: MISSING_PAYLOAD_INDEX,
                lod_levels: 1,
                range_indices: vec![0, 1].into_boxed_slice(),
            }),
            stats: GaussianStreamStats::default(),
        };

        assert_eq!(
            snapshot.payload_index(GaussianStreamPayloadId::Range(target_second)),
            Some(1)
        );
        assert_eq!(
            snapshot.payload_index(GaussianStreamPayloadId::Range(foreign_lod_one)),
            None,
            "a foreign higher LOD must not alias the next leaf's dense slot"
        );
    }

    #[test]
    fn chunk_demands_match_range_aggregation_and_preserve_epoch_semantics() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let handle = storage.reserve();
        let manager = GaussianStreamManager::new();
        let manifest = one_lod_manifest();
        let left = manifest.leaves()[0].lod(0).unwrap();
        let right = manifest.leaves()[1].lod(0).unwrap();
        assert_eq!(left.chunk(), right.chunk());
        let foreign_chunk = lifecycle_manifest().chunks().last().unwrap().id();
        assert!(manifest.chunk(foreign_chunk).is_none());

        let source = String::from(r"C:\virtual\lod-meta.json");
        let reader = AssetResourceResolver::unrestricted(AssetReaderVariant::new(&source).unwrap());
        let manifest_job = manager.begin_source(
            handle,
            source,
            reader,
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: manifest_job.identity,
                generation: manifest_job.generation,
                result: Ok(manifest),
            })
            .unwrap();
        let bootstrap = manager.update();
        assert_eq!(bootstrap.jobs.len(), 1);
        finish_fake_chunk(&manager, &bootstrap.jobs[0]);
        manager.update();

        assert!(manager.begin_demand_epoch(1));
        {
            let state = manager.state.lock();
            let source = &state.sources[&handle];
            assert_eq!(source.demand_epoch, Some(1));
            assert_incremental_chunk_state(source);
            assert!(
                source
                    .chunks
                    .values()
                    .all(|record| !record.is_demanded(source.demand_epoch))
            );
            assert_eq!(source.demanded_chunks, 0);
        }
        assert!(manager.submit_demands(
            handle,
            1,
            &[GaussianStreamLodDemand {
                range: left.id(),
                references: 2,
                priority: 0.4,
            }],
        ));
        assert!(manager.submit_demands(
            handle,
            1,
            &[GaussianStreamLodDemand {
                range: right.id(),
                references: 3,
                priority: 0.8,
            }],
        ));
        {
            let state = manager.state.lock();
            let source = &state.sources[&handle];
            assert_incremental_chunk_state(source);
            let record = &source.chunks[&ChunkKey::Data(left.chunk())];
            assert_eq!((record.references, record.priority), (5, 0.8));
            assert!(matches!(
                &record.status,
                ChunkStatus::Ready {
                    last_used_update,
                    ..
                } if *last_used_update == state.update
            ));
        }

        manager.update();
        assert!(manager.begin_demand_epoch(2));
        {
            let state = manager.state.lock();
            let source = &state.sources[&handle];
            assert_eq!(source.demand_epoch, Some(2));
            assert_incremental_chunk_state(source);
            let record = &source.chunks[&ChunkKey::Data(left.chunk())];
            assert_eq!((record.references, record.priority), (5, 0.8));
            assert!(
                !record.is_demanded(source.demand_epoch),
                "advancing an epoch must invalidate prior demand without clearing every chunk"
            );
            assert_eq!(source.demanded_chunks, 0);
        }
        assert!(manager.submit_chunk_demands(
            handle,
            2,
            &[
                GaussianStreamChunkDemand {
                    chunk: left.chunk(),
                    references: 5,
                    priority: 0.8,
                },
                GaussianStreamChunkDemand {
                    chunk: left.chunk(),
                    references: 0,
                    priority: 10.0,
                },
                GaussianStreamChunkDemand {
                    chunk: foreign_chunk,
                    references: 9,
                    priority: 10.0,
                },
            ],
        ));
        {
            let state = manager.state.lock();
            let source = &state.sources[&handle];
            assert_incremental_chunk_state(source);
            let record = &source.chunks[&ChunkKey::Data(left.chunk())];
            assert_eq!(
                (record.references, record.priority),
                (5, 0.8),
                "a new epoch replaces rather than accumulates physical chunk demand"
            );
            assert!(matches!(
                &record.status,
                ChunkStatus::Ready {
                    last_used_update,
                    ..
                } if *last_used_update == state.update
            ));
        }

        assert!(manager.begin_demand_epoch(3));
        let state = manager.state.lock();
        let source = &state.sources[&handle];
        assert_eq!(source.demand_epoch, Some(3));
        assert_incremental_chunk_state(source);
        let record = &source.chunks[&ChunkKey::Data(left.chunk())];
        assert_eq!((record.references, record.priority), (5, 0.8));
        assert!(!record.is_demanded(source.demand_epoch));
        assert_eq!(source.demanded_chunks, 0);
    }

    #[test]
    fn steady_ready_updates_skip_chunk_lifecycle_and_scheduler_scans() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let handle = storage.reserve();
        let manager = GaussianStreamManager::new();
        let source = String::from(r"C:\virtual\lod-meta.json");
        let reader = AssetResourceResolver::unrestricted(AssetReaderVariant::new(&source).unwrap());
        let manifest_job = manager.begin_source(
            handle,
            source,
            reader,
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: manifest_job.identity,
                generation: manifest_job.generation,
                result: Ok(lifecycle_manifest()),
            })
            .unwrap();

        loop {
            let update = manager.update();
            for job in &update.jobs {
                finish_fake_chunk(&manager, job);
            }
            if !update.settlements.is_empty() {
                break;
            }
        }
        let (maintenance_visits, scheduler_visits) = {
            let state = manager.state.lock();
            (state.maintenance_chunk_visits, state.scheduler_chunk_visits)
        };
        for _ in 0..UNUSED_COOLDOWN_UPDATES + 8 {
            let update = manager.update();
            assert!(update.jobs.is_empty());
        }
        {
            let state = manager.state.lock();
            assert_eq!(state.maintenance_chunk_visits, maintenance_visits);
            assert_eq!(state.scheduler_chunk_visits, scheduler_visits);
            let source = &state.sources[&handle];
            assert_incremental_chunk_state(source);
            assert_eq!(source.next_maintenance_update, None);
            assert_eq!(source.status_counts.loading, 0);
            assert_eq!(source.status_counts.queued, 0);
            assert_eq!(source.status_counts.retrying, 0);
            assert_eq!(source.status_counts.ready, source.bootstrap_chunks);
        }

        let fine_range = manager.snapshot(handle).unwrap().manifest().leaves()[0]
            .lod(0)
            .unwrap()
            .id();
        assert!(manager.begin_demand_epoch(1));
        assert!(manager.submit_demands(
            handle,
            1,
            &[GaussianStreamLodDemand {
                range: fine_range,
                references: 1,
                priority: 1.0,
            }],
        ));
        let job = manager.update().jobs.into_iter().next().unwrap();
        finish_fake_chunk(&manager, &job);
        manager.update();
        let (maintenance_visits, scheduler_visits) = {
            let state = manager.state.lock();
            let source = &state.sources[&handle];
            assert_incremental_chunk_state(source);
            assert_eq!(source.next_maintenance_update, None);
            (state.maintenance_chunk_visits, state.scheduler_chunk_visits)
        };
        for _ in 0..UNUSED_COOLDOWN_UPDATES + 8 {
            let update = manager.update();
            assert!(update.jobs.is_empty());
        }
        let state = manager.state.lock();
        assert_eq!(state.maintenance_chunk_visits, maintenance_visits);
        assert_eq!(state.scheduler_chunk_visits, scheduler_visits);
    }

    #[test]
    fn same_handle_replacement_cancels_old_reads_and_rejects_old_completions() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let handle = storage.reserve();
        let manager = GaussianStreamManager::new();
        let source = String::from(r"C:\virtual\lod-meta.json");
        let reader = AssetResourceResolver::unrestricted(AssetReaderVariant::new(&source).unwrap());

        let first = manager.begin_source(
            handle,
            source.clone(),
            reader.clone(),
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        let second = manager.begin_source(
            handle,
            source.clone(),
            reader.clone(),
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        assert!(first.cancellation.is_cancelled());
        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: first.identity,
                generation: first.generation,
                result: Ok(one_lod_manifest()),
            })
            .unwrap();
        assert!(manager.update().jobs.is_empty());
        assert_eq!(
            manager.state.lock().sources[&handle].identity,
            second.identity
        );

        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: second.identity,
                generation: second.generation,
                result: Ok(lifecycle_manifest()),
            })
            .unwrap();
        let old_jobs = manager.update().jobs;
        assert_eq!(old_jobs.len(), 2);

        let third = manager.begin_source(
            handle,
            source,
            reader,
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        assert!(old_jobs.iter().all(|job| job.cancellation.is_cancelled()));
        {
            let state = manager.state.lock();
            assert!(old_jobs.iter().all(|job| {
                state
                    .active_requests
                    .contains(&(job.identity, job.request_id))
            }));
            let source = &state.sources[&handle];
            assert_eq!(source.identity, third.identity);
            assert_eq!(source.cache_bytes, 0);
            assert_eq!(source.status_counts, ChunkStatusCounts::default());
            assert_eq!(source.telemetry, ChunkLoadTelemetry::default());
        }

        for job in &old_jobs {
            finish_fake_chunk_with_telemetry(
                &manager,
                job,
                ChunkLoadTelemetry {
                    successful_fetches: u64::MAX,
                    fetched_encoded_bytes: u64::MAX,
                    successful_decodes: u64::MAX,
                    decoded_resident_bytes: u64::MAX,
                    fetch_wall_time_ns: u64::MAX,
                    decode_wall_time_ns: u64::MAX,
                    fetch_failures: u64::MAX,
                    decode_failures: u64::MAX,
                },
            );
        }
        let drained = manager.update();
        assert!(drained.jobs.is_empty());
        assert!(drained.settlements.is_empty());
        {
            let state = manager.state.lock();
            assert!(old_jobs.iter().all(|job| {
                !state
                    .active_requests
                    .contains(&(job.identity, job.request_id))
            }));
            let source = &state.sources[&handle];
            assert_eq!(source.cache_bytes, 0);
            assert_eq!(source.status_counts, ChunkStatusCounts::default());
            assert_eq!(source.telemetry, ChunkLoadTelemetry::default());
        }

        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: third.identity,
                generation: third.generation,
                result: Ok(one_lod_manifest()),
            })
            .unwrap();
        let new_job = manager.update().jobs.into_iter().next().unwrap();
        assert_eq!(new_job.identity, third.identity);
        finish_fake_chunk(&manager, &new_job);
        let published = manager.update();
        assert_eq!(published.settlements.len(), 1);
        let snapshot = manager.snapshot(handle).unwrap();
        assert_eq!(snapshot.stats().successful_fetches, 1);
        assert_eq!(snapshot.stats().successful_decodes, 1);
        assert_eq!(snapshot.stats().cache_bytes, 32);
    }

    fn fake_chunk_payload(job: &ChunkJob) -> Arc<ChunkPayload> {
        fake_chunk_payload_with_settings(job, GaussianAssetSettings::default())
    }

    fn fake_chunk_payload_with_settings(
        job: &ChunkJob,
        settings: GaussianAssetSettings,
    ) -> Arc<ChunkPayload> {
        let expected_count = job.descriptor.expected_count.unwrap();
        let count = usize::try_from(expected_count).unwrap();
        let asset = Arc::new(
            GaussianAsset::new_streaming_metadata(
                count,
                0,
                Vec3::ZERO,
                Vec3::ONE,
                GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
                settings,
            )
            .unwrap(),
        );
        let entries = job
            .descriptor
            .ranges
            .iter()
            .map(|range| GaussianStreamPayloadSnapshot {
                id: GaussianStreamPayloadId::Range(range.id()),
                asset: Arc::clone(&asset),
                page_keys: Arc::from([]),
                segments: Arc::from([]),
                range_offset: range.offset(),
                range_count: range.count(),
            })
            .collect();
        Arc::new(ChunkPayload {
            entries,
            resident_bytes: expected_count.saturating_mul(16),
        })
    }

    fn fake_success_telemetry(job: &ChunkJob) -> ChunkLoadTelemetry {
        let expected_count = job.descriptor.expected_count.unwrap();
        ChunkLoadTelemetry {
            successful_fetches: 1,
            fetched_encoded_bytes: expected_count.saturating_mul(8).saturating_add(5),
            successful_decodes: 1,
            decoded_resident_bytes: expected_count.saturating_mul(16),
            fetch_wall_time_ns: 11,
            decode_wall_time_ns: 13,
            ..ChunkLoadTelemetry::default()
        }
    }

    fn finish_fake_chunk_with_telemetry(
        manager: &GaussianStreamManager,
        job: &ChunkJob,
        telemetry: ChunkLoadTelemetry,
    ) {
        let payload = fake_chunk_payload(job);
        manager
            .sender()
            .send(Completion::Chunk {
                handle: job.handle,
                identity: job.identity,
                generation: job.generation,
                request_id: job.request_id,
                request_generation: job.request_generation,
                key: job.key,
                telemetry,
                result: Ok(payload),
            })
            .unwrap();
    }

    fn finish_fake_chunk(manager: &GaussianStreamManager, job: &ChunkJob) {
        finish_fake_chunk_with_telemetry(manager, job, fake_success_telemetry(job));
    }

    fn fail_fake_chunk(manager: &GaussianStreamManager, job: &ChunkJob, retryable: bool) {
        manager
            .sender()
            .send(Completion::Chunk {
                handle: job.handle,
                identity: job.identity,
                generation: job.generation,
                request_id: job.request_id,
                request_generation: job.request_generation,
                key: job.key,
                telemetry: ChunkLoadTelemetry::default(),
                result: Err(ChunkFailure {
                    message: "synthetic chunk failure".to_string(),
                    retryable,
                }),
            })
            .unwrap();
    }

    #[test]
    fn retry_and_terminal_failure_keep_incremental_counts_exact() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let handle = storage.reserve();
        let manager = GaussianStreamManager::new();
        let source = String::from(r"C:\virtual\lod-meta.json");
        let reader = AssetResourceResolver::unrestricted(AssetReaderVariant::new(&source).unwrap());
        let manifest_job = manager.begin_source(
            handle,
            source,
            reader,
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: manifest_job.identity,
                generation: manifest_job.generation,
                result: Ok(one_lod_manifest()),
            })
            .unwrap();
        let first = manager.update().jobs.into_iter().next().unwrap();
        fail_fake_chunk(&manager, &first, true);
        let retry_wait = manager.update();
        assert!(retry_wait.jobs.is_empty());
        assert!(retry_wait.settlements.is_empty());
        let retry_at = {
            let state = manager.state.lock();
            let source = &state.sources[&handle];
            assert_incremental_chunk_state(source);
            assert_eq!(source.status_counts.retrying, 1);
            assert_eq!(source.status_counts.loading, 0);
            assert_eq!(source.status_counts.queued, 0);
            match source.chunks[&first.key].status {
                ChunkStatus::RetryAt(retry_at) => retry_at,
                _ => panic!("retryable failure did not enter RetryAt"),
            }
        };

        {
            let mut state = manager.state.lock();
            state.update = retry_at;
            maintain_sources(&mut state, retry_at);
            let source = &state.sources[&handle];
            assert_incremental_chunk_state(source);
            assert_eq!(source.status_counts.retrying, 0);
            assert_eq!(source.status_counts.queued, 1);
            assert_eq!(source.status_counts.bootstrap_queued, 1);
        }
        let replacement = manager.update().jobs.into_iter().next().unwrap();
        fail_fake_chunk(&manager, &replacement, false);
        let failed = manager.update();
        assert_eq!(failed.settlements.len(), 1);
        let state = manager.state.lock();
        let source = &state.sources[&handle];
        assert_incremental_chunk_state(source);
        assert_eq!(source.phase, SourcePhase::Failed);
        assert_eq!(source.status_counts.loading, 0);
        assert_eq!(source.status_counts.queued, 0);
        assert_eq!(source.status_counts.retrying, 0);
        assert_eq!(source.status_counts.failed, 1);
        assert_eq!(source.status_counts.bootstrap_ready, 0);
        assert_eq!(source.demanded_queued_chunks, 0);
        assert_eq!(source.next_maintenance_update, None);
    }

    #[test]
    fn profile_rejection_and_memory_pressure_keep_incremental_counts_exact() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let handle = storage.reserve();
        let manager = GaussianStreamManager::new();
        let source = String::from(r"C:\virtual\lod-meta.json");
        let reader = AssetResourceResolver::unrestricted(AssetReaderVariant::new(&source).unwrap());
        let manifest_job = manager.begin_source(
            handle,
            source,
            reader,
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: manifest_job.identity,
                generation: manifest_job.generation,
                result: Ok(lifecycle_manifest()),
            })
            .unwrap();
        loop {
            let update = manager.update();
            for job in &update.jobs {
                finish_fake_chunk(&manager, job);
            }
            if !update.settlements.is_empty() {
                break;
            }
        }
        let snapshot = manager.snapshot(handle).unwrap();
        let fine_range = snapshot.manifest().leaves()[0].lod(0).unwrap().id();
        let bootstrap_cache_bytes = snapshot.stats().cache_bytes;
        assert!(manager.begin_demand_epoch(1));
        assert!(manager.submit_demands(
            handle,
            1,
            &[GaussianStreamLodDemand {
                range: fine_range,
                references: 1,
                priority: 1.0,
            }],
        ));
        let job = manager.update().jobs.into_iter().next().unwrap();
        let incompatible = fake_chunk_payload_with_settings(
            &job,
            GaussianAssetSettings {
                mip_splatting: true,
                ..GaussianAssetSettings::default()
            },
        );
        manager
            .sender()
            .send(Completion::Chunk {
                handle: job.handle,
                identity: job.identity,
                generation: job.generation,
                request_id: job.request_id,
                request_generation: job.request_generation,
                key: job.key,
                telemetry: fake_success_telemetry(&job),
                result: Ok(incompatible),
            })
            .unwrap();
        manager.update();
        {
            let state = manager.state.lock();
            let source = &state.sources[&handle];
            assert_incremental_chunk_state(source);
            assert_eq!(source.phase, SourcePhase::Ready);
            assert_eq!(source.status_counts.failed, 1);
            assert_eq!(source.status_counts.loading, 0);
            assert_eq!(source.cache_bytes, bootstrap_cache_bytes);
            assert!(source.next_maintenance_update.is_some());
        }

        assert!(manager.begin_demand_epoch(2));
        assert_eq!(manager.handle_memory_pressure(), (0, 0));
        let state = manager.state.lock();
        let source = &state.sources[&handle];
        assert_incremental_chunk_state(source);
        assert_eq!(source.phase, SourcePhase::Ready);
        assert_eq!(source.status_counts.failed, 0);
        assert_eq!(source.status_counts.ready, source.bootstrap_chunks);
        assert_eq!(source.cache_bytes, bootstrap_cache_bytes);
        assert_eq!(source.next_maintenance_update, None);
    }

    #[test]
    fn cancelled_requests_yield_logical_capacity_without_exceeding_physical_cap() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let handle = storage.reserve();
        let manager = GaussianStreamManager::new();
        manager
            .set_policy(GaussianStreamPolicy {
                max_concurrent_chunk_requests: 1,
                ..manager.policy()
            })
            .unwrap();
        let source = String::from(r"C:\virtual\lod-meta.json");
        let reader = AssetResourceResolver::unrestricted(AssetReaderVariant::new(&source).unwrap());
        let manifest_job = manager.begin_source(
            handle,
            source,
            reader,
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: manifest_job.identity,
                generation: manifest_job.generation,
                result: Ok(lifecycle_manifest()),
            })
            .unwrap();

        let mut bootstrapped = false;
        for _ in 0..4 {
            let update = manager.update();
            if !update.settlements.is_empty() {
                bootstrapped = true;
                break;
            }
            assert_eq!(update.jobs.len(), 1);
            finish_fake_chunk(&manager, &update.jobs[0]);
        }
        assert!(bootstrapped);

        let fine_range = manager.snapshot(handle).unwrap().manifest().leaves()[0]
            .lod(0)
            .unwrap()
            .id();
        let demand = [GaussianStreamLodDemand {
            range: fine_range,
            references: 1,
            priority: 1.0,
        }];

        assert!(manager.begin_demand_epoch(1));
        assert!(manager.submit_demands(handle, 1, &demand));
        let first = manager.update().jobs.into_iter().next().unwrap();

        assert!(manager.begin_demand_epoch(2));
        for _ in 0..UNUSED_COOLDOWN_UPDATES {
            assert!(manager.update().jobs.is_empty());
        }
        assert!(first.cancellation.is_cancelled());

        assert!(manager.begin_demand_epoch(3));
        assert!(manager.submit_demands(handle, 3, &demand));
        let replacement = manager.update().jobs.into_iter().next().unwrap();
        assert_ne!(first.request_id, replacement.request_id);

        assert!(manager.begin_demand_epoch(4));
        for _ in 0..UNUSED_COOLDOWN_UPDATES {
            assert!(manager.update().jobs.is_empty());
        }
        assert!(replacement.cancellation.is_cancelled());

        assert!(manager.begin_demand_epoch(5));
        assert!(manager.submit_demands(handle, 5, &demand));
        assert!(manager.update().jobs.is_empty());

        finish_fake_chunk(&manager, &first);
        let resumed = manager.update().jobs.into_iter().next().unwrap();
        assert_ne!(resumed.request_id, replacement.request_id);
    }

    #[test]
    fn demand_epochs_publish_only_current_generation_work_and_telemetry() {
        let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
        let handle = storage.reserve();
        let manager = GaussianStreamManager::new();
        let source = String::from(r"C:\virtual\lod-meta.json");
        let reader = AssetResourceResolver::unrestricted(AssetReaderVariant::new(&source).unwrap());
        let manifest_job = manager.begin_source(
            handle,
            source,
            reader,
            "lod-meta.json".to_string(),
            GaussianStreamCompatibilityPolicy::PlayCanvas,
        );
        manager
            .sender()
            .send(Completion::Manifest {
                handle,
                identity: manifest_job.identity,
                generation: manifest_job.generation,
                result: Ok(lifecycle_manifest()),
            })
            .unwrap();

        let first_wave = manager.update();
        assert_eq!(
            first_wave.jobs.len(),
            GaussianStreamPolicy::default().max_concurrent_chunk_requests as usize
        );
        assert!(first_wave.settlements.is_empty());
        for job in first_wave.jobs {
            finish_fake_chunk(&manager, &job);
        }
        let second_wave = manager.update();
        assert_eq!(second_wave.jobs.len(), 1);
        assert!(second_wave.settlements.is_empty());
        finish_fake_chunk(&manager, &second_wave.jobs.into_iter().next().unwrap());
        let bootstrapped = manager.update();
        assert_eq!(bootstrapped.settlements.len(), 1);

        let snapshot = manager.snapshot(handle).unwrap();
        let bootstrap_stats = snapshot.stats();
        assert_eq!(
            (
                bootstrap_stats.successful_fetches,
                bootstrap_stats.fetched_encoded_bytes,
                bootstrap_stats.successful_decodes,
                bootstrap_stats.decoded_resident_bytes,
                bootstrap_stats.fetch_wall_time_ns,
                bootstrap_stats.decode_wall_time_ns,
                bootstrap_stats.fetch_failures,
                bootstrap_stats.decode_failures,
                bootstrap_stats.cancelled_requests,
            ),
            (3, 63, 3, 96, 33, 39, 0, 0, 0),
        );
        let fine_range = snapshot.manifest().leaves()[0].lod(0).unwrap().id();
        assert!(manager.begin_demand_epoch(1));
        assert!(manager.submit_demands(
            handle,
            1,
            &[GaussianStreamLodDemand {
                range: fine_range,
                references: 1,
                priority: 1.0,
            }],
        ));
        let requested = manager.update();
        assert_eq!(requested.jobs.len(), 1);
        let cancelled_job = requested.jobs.into_iter().next().unwrap();

        assert!(manager.begin_demand_epoch(2));
        for _ in 0..UNUSED_COOLDOWN_UPDATES {
            let update = manager.update();
            assert!(update.jobs.is_empty());
        }
        assert!(cancelled_job.cancellation.is_cancelled());
        finish_fake_chunk_with_telemetry(
            &manager,
            &cancelled_job,
            ChunkLoadTelemetry {
                successful_fetches: u64::MAX,
                fetched_encoded_bytes: u64::MAX,
                successful_decodes: u64::MAX,
                decoded_resident_bytes: u64::MAX,
                fetch_wall_time_ns: u64::MAX,
                decode_wall_time_ns: u64::MAX,
                fetch_failures: u64::MAX,
                decode_failures: u64::MAX,
            },
        );
        let late = manager.update();
        assert!(late.jobs.is_empty());
        let snapshot = manager.snapshot(handle).unwrap();
        assert!(snapshot.ready_range(fine_range).is_none());
        let after_rejection = snapshot.stats();
        let expected_after_rejection = GaussianStreamStats {
            cancelled_requests: 1,
            ..bootstrap_stats
        };
        assert_eq!(after_rejection, expected_after_rejection);

        assert!(manager.begin_demand_epoch(3));
        assert!(manager.submit_demands(
            handle,
            3,
            &[GaussianStreamLodDemand {
                range: fine_range,
                references: 1,
                priority: 1.0,
            }],
        ));
        let reloaded = manager.update();
        assert_eq!(reloaded.jobs.len(), 1);
        let reloaded_job = reloaded.jobs.into_iter().next().unwrap();
        assert_eq!(manager.prune_sources(&[handle]), 0);
        assert!(reloaded_job.cancellation.is_cancelled());
        assert!(manager.snapshot(handle).is_none());
        finish_fake_chunk(&manager, &reloaded_job);
        assert!(manager.update().jobs.is_empty());
    }
}
