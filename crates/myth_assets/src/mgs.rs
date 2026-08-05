//! Myth Gaussian Stream (MGS) transport and demand-driven CPU runtime.
//!
//! This module deliberately consumes the transport-neutral MGS schema instead
//! of adapting PlayCanvas Streamed SOG identifiers. Loose resources and packed
//! byte ranges therefore expose the same region/representation/page lifecycle.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Cursor, Read as _};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use futures::lock::Mutex as AsyncMutex;
use glam::Vec3;
use myth_core::{AssetError, Error, Result};
use myth_gaussian::stream::block_q16::parse_gaussian_block_position_q16_page;
use myth_gaussian::stream::codebook_q16::{
    parse_gaussian_codebook_q16_page, parse_gaussian_codebook_q16_table,
};
use myth_gaussian::stream::codebook_q16_page_rans::decode_gaussian_codebook_q16_page_rans_v1 as decode_gaussian_codebook_q16_page_rans_resource_v1;
use myth_gaussian::stream::codebook_q16_table_rans::decode_gaussian_codebook_q16_table_rans_v1 as decode_gaussian_codebook_q16_table_rans_resource_v1;
use myth_gaussian::stream::packed::{
    GAUSSIAN_STREAM_PACKED_HEADER_BYTES, GaussianStreamPackedLayout,
    parse_gaussian_stream_packed_header, parse_gaussian_stream_packed_index,
};
use myth_gaussian::stream::quaternion::{
    validate_gaussian_codebook_q16_v1_quaternion_codes,
    validate_gaussian_packed_v1_quaternion_codes,
};
use myth_gaussian::stream::selection::{
    GaussianStreamSelectionClosure, resolve_gaussian_stream_selection,
};
use myth_gaussian::stream::{
    GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES, GaussianRegionSelection, GaussianSharedTable,
    GaussianSharedTableCodec, GaussianSharedTableId, GaussianStreamAppearanceEncoding,
    GaussianStreamPage, GaussianStreamPageCodec, GaussianStreamResource,
    GaussianStreamResourceEncoding, GaussianStreamResourceId, parse_gaussian_stream_canonical,
};
use myth_resources::GaussianAssetHandle;
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAppearanceEncoding, GaussianAsset, GaussianAssetSettings,
    GaussianCodebookQ16Page, GaussianCodebookQ16Tables, GaussianPackedV1Page,
    GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding, GaussianPageId, GaussianShTable,
    GaussianSourceBasis, GaussianSourcePageKey,
};
use parking_lot::{Mutex, RwLock};
use sha2::{Digest as _, Sha256};

use crate::io::{AssetByteRange, AssetFullResponsePolicy, AssetReaderVariant};
use crate::storage::AssetStorage;

pub use myth_gaussian::stream::{
    GaussianRegionId, GaussianRepresentationId, GaussianStream, GaussianStreamPageId,
};

/// Physical transport selected for an MGS source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MythGaussianStreamTransportKind {
    /// JSON manifest plus separately addressable resources.
    Loose,
    /// One manifest-first, range-addressable `.mgs` container.
    Packed,
}

/// Deterministic steady-state source footprint for one logical MGS selection.
///
/// Stored and decoded resource bytes describe the immutable transport
/// closure. Decoded cache bytes use the same Page/table accounting as the
/// demand runtime. GPU bytes model the source buffers retained by the renderer
/// and exclude transient preprocess, sort, and workset buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythGaussianStreamSelectionFootprint {
    stored_resource_bytes: u64,
    decoded_resource_bytes: u64,
    decoded_page_bytes: u64,
    decoded_shared_table_bytes: u64,
    decoded_cache_bytes: u64,
    gpu_point_buffer_bytes: u64,
    gpu_table_buffer_bytes: u64,
    gpu_source_bytes: u64,
    localized_table_pages: u32,
}

impl MythGaussianStreamSelectionFootprint {
    #[must_use]
    pub const fn stored_resource_bytes(self) -> u64 {
        self.stored_resource_bytes
    }

    #[must_use]
    pub const fn decoded_resource_bytes(self) -> u64 {
        self.decoded_resource_bytes
    }

    #[must_use]
    pub const fn decoded_page_bytes(self) -> u64 {
        self.decoded_page_bytes
    }

    #[must_use]
    pub const fn decoded_shared_table_bytes(self) -> u64 {
        self.decoded_shared_table_bytes
    }

    #[must_use]
    pub const fn decoded_cache_bytes(self) -> u64 {
        self.decoded_cache_bytes
    }

    #[must_use]
    pub const fn gpu_point_buffer_bytes(self) -> u64 {
        self.gpu_point_buffer_bytes
    }

    #[must_use]
    pub const fn gpu_table_buffer_bytes(self) -> u64 {
        self.gpu_table_buffer_bytes
    }

    #[must_use]
    pub const fn gpu_source_bytes(self) -> u64 {
        self.gpu_source_bytes
    }

    #[must_use]
    pub const fn localized_table_pages(self) -> u32 {
        self.localized_table_pages
    }
}

/// Estimates the exact protected Page/table footprint for one MGS selection.
///
/// `gpu_table_binding_limit_bytes` must equal the renderer's effective
/// `min(max_buffer_size, max_storage_buffer_binding_size)` to reproduce table
/// localization decisions on a particular adapter.
pub fn estimate_myth_gaussian_stream_selection_footprint(
    stream: &GaussianStream,
    selection: &GaussianStreamSelectionClosure,
    gpu_table_binding_limit_bytes: u64,
) -> Result<MythGaussianStreamSelectionFootprint> {
    if gpu_table_binding_limit_bytes == 0 {
        return Err(invalid_mgs("MGS GPU table binding limit must be non-zero"));
    }

    let mut stored_resource_bytes = 0_u64;
    let mut decoded_resource_bytes = 0_u64;
    for resource_id in selection.resources() {
        let resource = stream.resource(*resource_id).ok_or_else(|| {
            invalid_mgs(format!(
                "selection resource {} is absent",
                resource_id.index()
            ))
        })?;
        stored_resource_bytes = checked_footprint_add(
            stored_resource_bytes,
            resource.byte_length(),
            "stored resource byte count",
        )?;
        decoded_resource_bytes = checked_footprint_add(
            decoded_resource_bytes,
            resource.decoded_byte_length(),
            "decoded resource byte count",
        )?;
    }

    let mut decoded_page_bytes = 0_u64;
    let mut gpu_point_buffer_bytes = 0_u64;
    let mut gpu_table_buffer_bytes = 0_u64;
    let mut shared_gpu_tables = HashSet::new();
    let mut localized_table_pages = 0_u32;
    for page_id in selection.pages() {
        let page = stream
            .page(*page_id)
            .ok_or_else(|| invalid_mgs(format!("selection Page {} is absent", page_id.index())))?;
        let page_bytes = mgs_page_resident_unique_bytes(stream, page)?;
        decoded_page_bytes =
            checked_footprint_add(decoded_page_bytes, page_bytes, "decoded Page byte count")?;
        gpu_point_buffer_bytes = checked_footprint_add(
            gpu_point_buffer_bytes,
            page_bytes
                .checked_add(8 * std::mem::size_of::<u32>() as u64)
                .ok_or_else(|| invalid_mgs("MGS GPU point buffer byte count overflowed u64"))?,
            "GPU point buffer byte count",
        )?;

        let table = stream.shared_table(page.shared_table()).ok_or_else(|| {
            invalid_mgs(format!(
                "selection shared table {} is absent",
                page.shared_table().index()
            ))
        })?;
        let table_gpu_bytes = mgs_shared_table_gpu_bytes(stream, table)?;
        // The MGS decoder materializes explicit u32 SH indices for both
        // direct-addressed and indexed Myth Pages before GPU upload.
        let localize = page.codec().materializes_myth_packed_v1()
            && table_gpu_bytes > gpu_table_binding_limit_bytes;
        if localize {
            let bytes_per_record = table_gpu_bytes
                .checked_div(u64::from(table.entry_count()))
                .filter(|stride| *stride != 0)
                .ok_or_else(|| invalid_mgs("MGS localized SH table has no record stride"))?;
            let localized = u64::from(page.splat_count())
                .checked_mul(bytes_per_record)
                .ok_or_else(|| invalid_mgs("MGS localized SH table byte count overflowed u64"))?;
            gpu_table_buffer_bytes = checked_footprint_add(
                gpu_table_buffer_bytes,
                localized.max(4),
                "GPU localized table byte count",
            )?;
            localized_table_pages = localized_table_pages
                .checked_add(1)
                .ok_or_else(|| invalid_mgs("MGS localized table Page count overflowed u32"))?;
        } else {
            shared_gpu_tables.insert(page.shared_table());
        }
    }

    for table_id in shared_gpu_tables {
        let table = stream
            .shared_table(table_id)
            .ok_or_else(|| invalid_mgs(format!("shared table {} is absent", table_id.index())))?;
        gpu_table_buffer_bytes = checked_footprint_add(
            gpu_table_buffer_bytes,
            mgs_shared_table_gpu_bytes(stream, table)?.max(4),
            "GPU shared table byte count",
        )?;
    }

    let mut decoded_shared_table_bytes = 0_u64;
    for table_id in selection.shared_tables() {
        let table = stream
            .shared_table(*table_id)
            .ok_or_else(|| invalid_mgs(format!("shared table {} is absent", table_id.index())))?;
        decoded_shared_table_bytes = checked_footprint_add(
            decoded_shared_table_bytes,
            mgs_shared_table_resident_bytes(stream, table)?,
            "decoded shared table byte count",
        )?;
    }
    let decoded_cache_bytes = checked_footprint_add(
        decoded_page_bytes,
        decoded_shared_table_bytes,
        "decoded cache byte count",
    )?;
    let gpu_source_bytes = checked_footprint_add(
        gpu_point_buffer_bytes,
        gpu_table_buffer_bytes,
        "GPU source byte count",
    )?;

    Ok(MythGaussianStreamSelectionFootprint {
        stored_resource_bytes,
        decoded_resource_bytes,
        decoded_page_bytes,
        decoded_shared_table_bytes,
        decoded_cache_bytes,
        gpu_point_buffer_bytes,
        gpu_table_buffer_bytes,
        gpu_source_bytes,
        localized_table_pages,
    })
}

/// One authoritative adaptive-region choice for a demand epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MgsRegionDemand {
    region: GaussianRegionId,
    representation: GaussianRepresentationId,
}

/// Global CPU residency policy for Myth Gaussian Stream sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MythGaussianStreamCachePolicy {
    /// Soft budget for decoded physical pages and packed-transport residency
    /// across all active MGS sources.
    ///
    /// Always-resident, active and currently targeted pages remain protected
    /// and may temporarily exceed this value. Packed metadata is required to
    /// address the stream and is therefore not evictable.
    pub cpu_cache_budget_bytes: u64,
    /// Whether a packed MGS source may accept a bounded complete response when
    /// a server ignores an exact byte-range request.
    ///
    /// [`AssetFullResponsePolicy::Reject`] is suitable for production
    /// deployments which require correct HTTP Range support. Development
    /// servers may opt into [`AssetFullResponsePolicy::AcceptBounded`].
    pub packed_full_response_policy: AssetFullResponsePolicy,
}

impl MythGaussianStreamCachePolicy {
    #[must_use]
    pub const fn new(cpu_cache_budget_bytes: u64) -> Self {
        Self {
            cpu_cache_budget_bytes,
            packed_full_response_policy: AssetFullResponsePolicy::Reject,
        }
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[must_use]
    const fn with_packed_full_response_policy(
        mut self,
        packed_full_response_policy: AssetFullResponsePolicy,
    ) -> Self {
        self.packed_full_response_policy = packed_full_response_policy;
        self
    }
}

impl Default for MythGaussianStreamCachePolicy {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self::new(256 * 1024 * 1024)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::new(512 * 1024 * 1024)
        }
    }
}

impl MgsRegionDemand {
    #[must_use]
    pub const fn new(region: GaussianRegionId, representation: GaussianRepresentationId) -> Self {
        Self {
            region,
            representation,
        }
    }

    #[must_use]
    pub const fn region(self) -> GaussianRegionId {
        self.region
    }

    #[must_use]
    pub const fn representation(self) -> GaussianRepresentationId {
        self.representation
    }
}

/// Cumulative source telemetry.
///
/// Range counters describe physical transport work. Resource counters describe
/// logical verified-resource reads and codec input, so they also advance when
/// a packed resource is served from an explicitly allowed complete-response
/// cache. Decoded-page cache hits do not repeat either kind of work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MythGaussianStreamStats {
    /// Exact byte-range transport requests, including packed metadata.
    pub range_requests: u64,
    /// Wall-clock nanoseconds spent inside physical exact-range read attempts.
    ///
    /// This includes successful and failed reads for packed metadata and
    /// Resources. Bounded full-response cache hits perform no physical read and
    /// therefore do not contribute. The timer begins immediately before the
    /// reader call, after demand-worker scheduling, so queue delay is excluded.
    pub range_fetch_wall_time_ns: u64,
    /// Rejected or failed exact byte-range transport requests.
    pub range_failures: u64,
    /// Explicitly accepted bounded `200 OK` responses.
    pub full_response_fallbacks: u64,
    /// Logical page/table resource reads.
    pub resource_fetches: u64,
    /// Wall-clock nanoseconds spent producing verified logical Resources.
    ///
    /// This covers Resource transport, declared-length and SHA-256 validation,
    /// and Resource-level decompression. It excludes demand-worker queue delay
    /// and Page-codec materialization. For packed Resources this interval
    /// contains the corresponding physical range interval, so the two wall-time
    /// counters are overlapping observations and must not be added.
    pub resource_fetch_wall_time_ns: u64,
    /// Resource transport or declared-length failures (excluding hash failures).
    pub resource_failures: u64,
    /// Verified encoded payload bytes supplied by logical resource reads.
    pub resource_bytes: u64,
    /// Bytes delivered to page/table codecs after resource decoding.
    pub decoded_resource_bytes: u64,
    /// SHA-256 mismatches.
    pub hash_failures: u64,
    /// Invalid, over-expanding, truncated, or non-canonical compressed resources.
    pub decompression_failures: u64,
    /// Page decode/ABI validation failures.
    pub decode_failures: u64,
    /// Pages successfully decoded and retained by the CPU cache.
    pub decoded_pages: u64,
    /// Wall-clock nanoseconds spent materializing Page geometry codecs.
    ///
    /// Resource fetch/decompression, demand-worker queue delay, and cache hits
    /// are excluded. Failed Page-codec attempts which reached materialization
    /// are included.
    pub page_decode_wall_time_ns: u64,
    /// Current decoded page/table cache charge owned by this source.
    pub decoded_cache_bytes: u64,
    /// Required soft-budget charge for packed header, manifest, and binding
    /// metadata. This is their canonical encoded byte length, not allocator
    /// RSS. Zero for loose streams.
    pub packed_metadata_bytes: u64,
    /// Current resident charge for a cached bounded complete response.
    pub full_response_cache_bytes: u64,
    /// Current total CPU cache charge owned by this source.
    ///
    /// This is the sum of decoded, packed-metadata, and complete-response
    /// charges and is the value used by the global cache budget.
    pub cache_bytes: u64,
    /// Decoded pages removed by cache-budget enforcement.
    pub evictions: u64,
    /// Cached complete responses released by policy or cache-budget
    /// enforcement.
    pub full_response_evictions: u64,
}

#[derive(Debug, Default)]
struct MgsStatsCounters {
    range_requests: AtomicU64,
    range_fetch_wall_time_ns: AtomicU64,
    range_failures: AtomicU64,
    full_response_fallbacks: AtomicU64,
    resource_fetches: AtomicU64,
    resource_fetch_wall_time_ns: AtomicU64,
    resource_failures: AtomicU64,
    resource_bytes: AtomicU64,
    decoded_resource_bytes: AtomicU64,
    hash_failures: AtomicU64,
    decompression_failures: AtomicU64,
    decode_failures: AtomicU64,
    decoded_pages: AtomicU64,
    page_decode_wall_time_ns: AtomicU64,
    decoded_cache_bytes: AtomicU64,
    packed_metadata_bytes: AtomicU64,
    full_response_cache_bytes: AtomicU64,
    evictions: AtomicU64,
    full_response_evictions: AtomicU64,
}

impl MgsStatsCounters {
    fn snapshot(&self) -> MythGaussianStreamStats {
        let decoded_cache_bytes = self.decoded_cache_bytes.load(Ordering::Relaxed);
        let packed_metadata_bytes = self.packed_metadata_bytes.load(Ordering::Relaxed);
        let full_response_cache_bytes = self.full_response_cache_bytes.load(Ordering::Relaxed);
        MythGaussianStreamStats {
            range_requests: self.range_requests.load(Ordering::Relaxed),
            range_fetch_wall_time_ns: self.range_fetch_wall_time_ns.load(Ordering::Relaxed),
            range_failures: self.range_failures.load(Ordering::Relaxed),
            full_response_fallbacks: self.full_response_fallbacks.load(Ordering::Relaxed),
            resource_fetches: self.resource_fetches.load(Ordering::Relaxed),
            resource_fetch_wall_time_ns: self.resource_fetch_wall_time_ns.load(Ordering::Relaxed),
            resource_failures: self.resource_failures.load(Ordering::Relaxed),
            resource_bytes: self.resource_bytes.load(Ordering::Relaxed),
            decoded_resource_bytes: self.decoded_resource_bytes.load(Ordering::Relaxed),
            hash_failures: self.hash_failures.load(Ordering::Relaxed),
            decompression_failures: self.decompression_failures.load(Ordering::Relaxed),
            decode_failures: self.decode_failures.load(Ordering::Relaxed),
            decoded_pages: self.decoded_pages.load(Ordering::Relaxed),
            page_decode_wall_time_ns: self.page_decode_wall_time_ns.load(Ordering::Relaxed),
            decoded_cache_bytes,
            packed_metadata_bytes,
            full_response_cache_bytes,
            cache_bytes: decoded_cache_bytes
                .saturating_add(packed_metadata_bytes)
                .saturating_add(full_response_cache_bytes),
            evictions: self.evictions.load(Ordering::Relaxed),
            full_response_evictions: self.full_response_evictions.load(Ordering::Relaxed),
        }
    }
}

/// One scoped wall-time observation for work which has already begun.
///
/// Constructing this only at the actual fetch/decode boundary deliberately
/// keeps demand-worker queue delay out of the cumulative runtime telemetry.
struct MgsWallTimeObservation<'a> {
    started: Instant,
    counter: &'a AtomicU64,
}

impl<'a> MgsWallTimeObservation<'a> {
    fn begin(counter: &'a AtomicU64) -> Self {
        Self {
            started: Instant::now(),
            counter,
        }
    }
}

impl Drop for MgsWallTimeObservation<'_> {
    fn drop(&mut self) {
        let elapsed = duration_ns(self.started.elapsed());
        let _ = self
            .counter
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |total| {
                Some(total.saturating_add(elapsed))
            });
    }
}

fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// One immutable, retained physical page in an MGS snapshot.
#[derive(Clone, Debug)]
pub struct MythGaussianStreamPageSnapshot {
    id: GaussianStreamPageId,
    key: GaussianSourcePageKey,
    asset: Arc<GaussianAsset>,
    resident_bytes: u64,
}

impl MythGaussianStreamPageSnapshot {
    #[must_use]
    pub const fn id(&self) -> GaussianStreamPageId {
        self.id
    }

    #[must_use]
    pub const fn key(&self) -> GaussianSourcePageKey {
        self.key
    }

    #[must_use]
    pub const fn asset(&self) -> &Arc<GaussianAsset> {
        &self.asset
    }

    /// The sole physical page. MGS page identity remains [`Self::id`];
    /// the asset-local page ID is deliberately zero.
    #[must_use]
    pub fn page(&self) -> &GaussianPage {
        &self.asset.pages()[0]
    }

    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
}

/// Atomically captured demand-worker state for one MGS source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MythGaussianStreamWorkState {
    latest_requested_epoch: u64,
    active_generation: u64,
    queued_demands: u32,
    target_epoch: Option<u64>,
    target_generation: Option<u64>,
    target_page_count: u32,
    target_cpu_ready: bool,
    has_pending_work: bool,
    settled: bool,
}

impl MythGaussianStreamWorkState {
    /// Newest epoch accepted by the source, whether or not it completed.
    #[must_use]
    pub const fn latest_requested_epoch(self) -> u64 {
        self.latest_requested_epoch
    }

    /// Stable generation of the draw-authoritative adaptive selection. Zero
    /// identifies the bootstrap selection before the first adaptive target is
    /// published.
    #[must_use]
    pub const fn active_generation(self) -> u64 {
        self.active_generation
    }

    /// Number of coalesced demands waiting behind the worker: zero or one.
    #[must_use]
    pub const fn queued_demands(self) -> u32 {
        self.queued_demands
    }

    /// Epoch whose target pages are currently protected during activation.
    #[must_use]
    pub const fn target_epoch(self) -> Option<u64> {
        self.target_epoch
    }

    /// Stable activation identity for the current target. Equivalent demand
    /// epochs inherit this value so a renderer acknowledgement cannot be
    /// invalidated merely by the next frame repeating the same selection.
    #[must_use]
    pub const fn target_generation(self) -> Option<u64> {
        self.target_generation
    }

    /// Number of physical pages protected by the current activation target.
    #[must_use]
    pub const fn target_page_count(self) -> u32 {
        self.target_page_count
    }

    /// Whether every physical Page in the current target has reached the CPU
    /// cache and the target is waiting only for renderer-side GPU residency.
    #[must_use]
    pub const fn target_cpu_ready(self) -> bool {
        self.target_cpu_ready
    }

    /// Whether a worker, queued demand or active target still owns work.
    #[must_use]
    pub const fn has_pending_work(self) -> bool {
        self.has_pending_work
    }

    /// Whether the latest accepted epoch completed and no work remains.
    ///
    /// A failed demand remains unsettled even after its worker exits because
    /// its requested epoch is newer than the last published demand epoch.
    #[must_use]
    pub const fn is_settled(self) -> bool {
        self.settled
    }
}

/// Opaque acknowledgement for one fully decoded MGS activation target.
///
/// The token binds the asset handle, published source identity, and stable
/// target generation captured by one snapshot. Consumers must not synthesize
/// those fields independently because doing so can acknowledge the wrong
/// source after handle reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythGaussianStreamTargetToken {
    handle: GaussianAssetHandle,
    source_identity: u64,
    generation: u64,
}

/// Immutable public observation of one MGS source generation.
#[derive(Clone, Debug)]
pub struct MythGaussianStreamSnapshot {
    manifest: Arc<GaussianStream>,
    transport: MythGaussianStreamTransportKind,
    source_identity: u64,
    demand_epoch: u64,
    cache_revision: u64,
    always_resident: Arc<[GaussianRepresentationId]>,
    active_adaptive: Arc<[(GaussianRegionId, GaussianRepresentationId)]>,
    target_adaptive: Arc<[(GaussianRegionId, GaussianRepresentationId)]>,
    target_pages: Arc<[GaussianStreamPageId]>,
    target_token: Option<MythGaussianStreamTargetToken>,
    ready_pages: Arc<[GaussianStreamPageId]>,
    pages: Arc<[MythGaussianStreamPageSnapshot]>,
    work: MythGaussianStreamWorkState,
    stats: MythGaussianStreamStats,
}

impl MythGaussianStreamSnapshot {
    #[must_use]
    pub const fn manifest(&self) -> &Arc<GaussianStream> {
        &self.manifest
    }

    #[must_use]
    pub const fn transport(&self) -> MythGaussianStreamTransportKind {
        self.transport
    }

    /// Identity of the top-level streaming metadata asset that owns this
    /// source generation.
    #[must_use]
    pub const fn source_identity(&self) -> u64 {
        self.source_identity
    }

    #[must_use]
    pub const fn demand_epoch(&self) -> u64 {
        self.demand_epoch
    }

    #[must_use]
    pub const fn cache_revision(&self) -> u64 {
        self.cache_revision
    }

    #[must_use]
    pub fn always_resident(&self) -> &[GaussianRepresentationId] {
        &self.always_resident
    }

    #[must_use]
    pub fn active_adaptive(&self) -> &[(GaussianRegionId, GaussianRepresentationId)] {
        &self.active_adaptive
    }

    /// CPU activation target retained alongside the currently active adaptive
    /// selection. It is published as active only after the renderer confirms
    /// that every target Page is GPU-resident.
    #[must_use]
    pub fn target_adaptive(&self) -> &[(GaussianRegionId, GaussianRepresentationId)] {
        &self.target_adaptive
    }

    /// Complete physical Page closure protected for [`Self::target_adaptive`].
    #[must_use]
    pub fn target_pages(&self) -> &[GaussianStreamPageId] {
        &self.target_pages
    }

    /// Opaque publication token captured with this snapshot's CPU-ready
    /// target. This is `Some` only while a current target is CPU-ready; `None`
    /// means there is no target or its closure is not CPU-ready yet.
    #[must_use]
    pub const fn target_token(&self) -> Option<MythGaussianStreamTargetToken> {
        self.target_token
    }

    #[must_use]
    pub fn ready_pages(&self) -> &[GaussianStreamPageId] {
        &self.ready_pages
    }

    #[must_use]
    pub fn pages(&self) -> &[MythGaussianStreamPageSnapshot] {
        &self.pages
    }

    #[must_use]
    pub fn page(&self, id: GaussianStreamPageId) -> Option<&MythGaussianStreamPageSnapshot> {
        self.pages
            .binary_search_by_key(&id, MythGaussianStreamPageSnapshot::id)
            .ok()
            .map(|index| &self.pages[index])
    }

    /// Demand-worker state captured under the same source lock as the pages.
    #[must_use]
    pub const fn work_state(&self) -> MythGaussianStreamWorkState {
        self.work
    }

    #[must_use]
    pub const fn latest_requested_epoch(&self) -> u64 {
        self.work.latest_requested_epoch()
    }

    /// Stable generation of [`Self::active_adaptive`].
    #[must_use]
    pub const fn active_generation(&self) -> u64 {
        self.work.active_generation()
    }

    #[must_use]
    pub const fn queued_demands(&self) -> u32 {
        self.work.queued_demands()
    }

    #[must_use]
    pub const fn target_epoch(&self) -> Option<u64> {
        self.work.target_epoch()
    }

    #[must_use]
    pub const fn target_page_count(&self) -> u32 {
        self.work.target_page_count()
    }

    /// Stable target identity for telemetry. Publication uses
    /// [`Self::target_token`] so callers cannot mix fields from different
    /// snapshots.
    #[must_use]
    pub const fn target_generation(&self) -> Option<u64> {
        self.work.target_generation()
    }

    /// Whether the current target has completed transport and CPU decoding.
    #[must_use]
    pub const fn target_cpu_ready(&self) -> bool {
        self.work.target_cpu_ready()
    }

    #[must_use]
    pub const fn has_pending_work(&self) -> bool {
        self.work.has_pending_work()
    }

    #[must_use]
    pub const fn is_settled(&self) -> bool {
        self.work.is_settled()
    }

    #[must_use]
    pub const fn stats(&self) -> MythGaussianStreamStats {
        self.stats
    }
}

struct CachedPackedFullResponse {
    bytes: Arc<[u8]>,
    last_used: u64,
}

enum MgsTransport {
    Loose {
        reader: AssetReaderVariant,
    },
    Packed {
        reader: AssetReaderVariant,
        filename: String,
        layout: GaussianStreamPackedLayout,
        metadata_bytes: u64,
        complete: Mutex<Option<CachedPackedFullResponse>>,
        policy: Arc<RwLock<MythGaussianStreamCachePolicy>>,
        access_clock: Arc<AtomicU64>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResourceDecodeContext {
    Generic,
    CodebookPage {
        splat_count: u32,
        sh_degree: u8,
        entry_count: u32,
    },
    CodebookTable {
        entry_count: u32,
        sh_degree: u8,
    },
}

impl ResourceDecodeContext {
    const fn name(self) -> &'static str {
        match self {
            Self::Generic => "generic resource",
            Self::CodebookPage { .. } => "Codebook-Q16 Page geometry",
            Self::CodebookTable { .. } => "Codebook-Q16 SharedTable coefficients",
        }
    }
}

impl MgsTransport {
    const fn kind(&self) -> MythGaussianStreamTransportKind {
        match self {
            Self::Loose { .. } => MythGaussianStreamTransportKind::Loose,
            Self::Packed { .. } => MythGaussianStreamTransportKind::Packed,
        }
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Loose { .. } => 0,
            Self::Packed {
                metadata_bytes,
                complete,
                ..
            } => {
                let complete_bytes = complete.lock().as_ref().map_or(0, |cached| {
                    u64::try_from(cached.bytes.len()).unwrap_or(u64::MAX)
                });
                metadata_bytes.saturating_add(complete_bytes)
            }
        }
    }

    fn full_response_eviction_candidate(&self) -> Option<u64> {
        match self {
            Self::Loose { .. } => None,
            Self::Packed { complete, .. } => {
                complete.lock().as_ref().map(|cached| cached.last_used)
            }
        }
    }

    fn evict_full_response(&self, stats: &MgsStatsCounters) -> Option<u64> {
        let Self::Packed { complete, .. } = self else {
            return None;
        };
        let mut complete = complete.lock();
        let cached = complete.take()?;
        let freed = u64::try_from(cached.bytes.len()).unwrap_or(u64::MAX);
        stats.full_response_cache_bytes.store(0, Ordering::Relaxed);
        stats
            .full_response_evictions
            .fetch_add(1, Ordering::Relaxed);
        Some(freed)
    }

    fn enforce_full_response_policy(&self, stats: &MgsStatsCounters) -> u64 {
        let Self::Packed {
            complete, policy, ..
        } = self
        else {
            return 0;
        };
        let full_response_policy = policy.read().packed_full_response_policy;
        let mut complete = complete.lock();
        let should_evict = complete.as_ref().is_some_and(|cached| {
            !full_response_policy_accepts(full_response_policy, cached.bytes.len())
        });
        if !should_evict {
            return 0;
        }
        let cached = complete
            .take()
            .expect("packed full-response cache was checked above");
        let freed = u64::try_from(cached.bytes.len()).unwrap_or(u64::MAX);
        stats.full_response_cache_bytes.store(0, Ordering::Relaxed);
        stats
            .full_response_evictions
            .fetch_add(1, Ordering::Relaxed);
        freed
    }

    async fn read_resource(
        &self,
        manifest: &GaussianStream,
        id: GaussianStreamResourceId,
        decode_context: ResourceDecodeContext,
        stats: &MgsStatsCounters,
    ) -> Result<Vec<u8>> {
        let resource = manifest
            .resource(id)
            .ok_or_else(|| invalid_mgs(format!("resource {} is absent", id.index())))?;
        if let Err(error) =
            validate_resource_decode_context(resource.encoding(), decode_context, id)
        {
            stats.decompression_failures.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
        stats.resource_fetches.fetch_add(1, Ordering::Relaxed);
        let _fetch_time = MgsWallTimeObservation::begin(&stats.resource_fetch_wall_time_ns);
        let bytes_result = match self {
            Self::Loose { reader } => {
                reader
                    .read_bytes_limited(resource.uri(), resource.byte_length())
                    .await
            }
            Self::Packed {
                reader,
                filename,
                layout,
                complete,
                policy,
                access_clock,
                ..
            } => {
                let binding = layout.binding(id).ok_or_else(|| {
                    invalid_mgs(format!(
                        "packed binding for resource {} is absent",
                        id.index()
                    ))
                })?;
                read_packed_range(
                    reader,
                    filename,
                    binding.range(),
                    Some(layout.header().file_length()),
                    complete,
                    policy,
                    access_clock,
                    stats,
                )
                .await
            }
        };
        let bytes = match bytes_result {
            Ok(bytes) => bytes,
            Err(error) => {
                stats.resource_failures.fetch_add(1, Ordering::Relaxed);
                return Err(error);
            }
        };
        let actual_length = u64::try_from(bytes.len())
            .map_err(|_| invalid_mgs(format!("resource {} length does not fit u64", id.index())))?;
        if actual_length != resource.byte_length() {
            stats.resource_failures.fetch_add(1, Ordering::Relaxed);
            return Err(invalid_mgs(format!(
                "resource {} has {actual_length} bytes; manifest declares {}",
                id.index(),
                resource.byte_length()
            )));
        }
        stats
            .resource_bytes
            .fetch_add(actual_length, Ordering::Relaxed);
        let actual_digest = format!("{:x}", Sha256::digest(&bytes));
        if actual_digest != resource.sha256() {
            stats.hash_failures.fetch_add(1, Ordering::Relaxed);
            return Err(invalid_mgs(format!(
                "resource {} SHA-256 mismatch",
                id.index()
            )));
        }
        let decoded = match resource.encoding() {
            GaussianStreamResourceEncoding::Identity => bytes,
            GaussianStreamResourceEncoding::ZstdFrameV1 => {
                match decode_zstd_frame_v1(&bytes, resource.decoded_byte_length(), id) {
                    Ok(decoded) => decoded,
                    Err(error) => {
                        stats.decompression_failures.fetch_add(1, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            }
            GaussianStreamResourceEncoding::CodebookQ16PageRansV1 => {
                let ResourceDecodeContext::CodebookPage {
                    splat_count,
                    sh_degree,
                    entry_count,
                } = decode_context
                else {
                    unreachable!("resource decode context was validated above");
                };
                match decode_codebook_q16_page_rans_v1(
                    &bytes,
                    resource.decoded_byte_length(),
                    splat_count,
                    sh_degree,
                    entry_count,
                    id,
                ) {
                    Ok(decoded) => decoded,
                    Err(error) => {
                        stats.decompression_failures.fetch_add(1, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            }
            GaussianStreamResourceEncoding::CodebookQ16TableRansV1 => {
                let ResourceDecodeContext::CodebookTable {
                    entry_count,
                    sh_degree,
                } = decode_context
                else {
                    unreachable!("resource decode context was validated above");
                };
                match decode_codebook_q16_table_rans_v1(
                    &bytes,
                    resource.decoded_byte_length(),
                    entry_count,
                    sh_degree,
                    id,
                ) {
                    Ok(decoded) => decoded,
                    Err(error) => {
                        stats.decompression_failures.fetch_add(1, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            }
        };
        stats.decoded_resource_bytes.fetch_add(
            u64::try_from(decoded.len()).expect("decoded MGS resource length exceeds u64"),
            Ordering::Relaxed,
        );
        Ok(decoded)
    }
}

fn validate_resource_decode_context(
    encoding: GaussianStreamResourceEncoding,
    context: ResourceDecodeContext,
    id: GaussianStreamResourceId,
) -> Result<()> {
    match (encoding, context) {
        (
            GaussianStreamResourceEncoding::Identity | GaussianStreamResourceEncoding::ZstdFrameV1,
            _,
        )
        | (
            GaussianStreamResourceEncoding::CodebookQ16PageRansV1,
            ResourceDecodeContext::CodebookPage { .. },
        )
        | (
            GaussianStreamResourceEncoding::CodebookQ16TableRansV1,
            ResourceDecodeContext::CodebookTable { .. },
        ) => Ok(()),
        (GaussianStreamResourceEncoding::CodebookQ16PageRansV1, context) => {
            Err(invalid_mgs(format!(
                "resource {} uses codebook-q16-page-rans-v1 with {}; expected Codebook-Q16 Page geometry",
                id.index(),
                context.name()
            )))
        }
        (GaussianStreamResourceEncoding::CodebookQ16TableRansV1, context) => {
            Err(invalid_mgs(format!(
                "resource {} uses codebook-q16-table-rans-v1 with {}; expected Codebook-Q16 \
                 SharedTable coefficients",
                id.index(),
                context.name()
            )))
        }
    }
}

fn decode_zstd_frame_v1(
    bytes: &[u8],
    expected_length: u64,
    id: GaussianStreamResourceId,
) -> Result<Vec<u8>> {
    const ZSTD_FRAME_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
    if !bytes.starts_with(&ZSTD_FRAME_MAGIC) {
        return Err(invalid_mgs(format!(
            "resource {} is not a canonical Zstandard frame",
            id.index()
        )));
    }
    match zstd::zstd_safe::get_frame_content_size(bytes) {
        Ok(Some(content_size)) if content_size == expected_length => {}
        Ok(Some(content_size)) => {
            return Err(invalid_mgs(format!(
                "resource {} Zstandard frame declares {content_size} decoded bytes; expected \
                 {expected_length}",
                id.index()
            )));
        }
        Ok(None) => {
            return Err(invalid_mgs(format!(
                "resource {} Zstandard frame omits its decoded content size",
                id.index()
            )));
        }
        Err(_) => {
            return Err(invalid_mgs(format!(
                "resource {} has an invalid Zstandard frame header",
                id.index()
            )));
        }
    }
    if zstd::zstd_safe::get_dict_id_from_frame(bytes).is_some() {
        return Err(invalid_mgs(format!(
            "resource {} Zstandard frame requires a dictionary",
            id.index()
        )));
    }
    let expected = usize::try_from(expected_length).map_err(|_| {
        invalid_mgs(format!(
            "resource {} decoded length does not fit usize",
            id.index()
        ))
    })?;
    let output_limit = expected_length.checked_add(1).ok_or_else(|| {
        invalid_mgs(format!(
            "resource {} decoded output limit overflows u64",
            id.index()
        ))
    })?;
    let mut output = Vec::new();
    output.try_reserve_exact(expected).map_err(|error| {
        invalid_mgs(format!(
            "resource {} cannot reserve {expected} decoded bytes: {error}",
            id.index()
        ))
    })?;
    let cursor = Cursor::new(bytes);
    let mut decoder = zstd::stream::read::Decoder::with_buffer(cursor)
        .map_err(|error| {
            invalid_mgs(format!(
                "resource {} cannot initialize Zstandard decoder: {error}",
                id.index()
            ))
        })?
        .single_frame();
    decoder
        .window_log_max(ceil_log2(expected_length.max(1)).max(10))
        .map_err(|error| {
            invalid_mgs(format!(
                "resource {} cannot constrain Zstandard decoder: {error}",
                id.index()
            ))
        })?;
    (&mut decoder)
        .take(output_limit)
        .read_to_end(&mut output)
        .map_err(|error| {
            invalid_mgs(format!(
                "resource {} Zstandard decode failed: {error}",
                id.index()
            ))
        })?;
    if output.len() != expected {
        return Err(invalid_mgs(format!(
            "resource {} decoded to {} bytes; expected {expected}",
            id.index(),
            output.len()
        )));
    }
    let consumed = decoder.finish().position();
    let stored_length = u64::try_from(bytes.len())
        .map_err(|_| invalid_mgs("stored MGS resource length does not fit u64"))?;
    if consumed != stored_length {
        return Err(invalid_mgs(format!(
            "resource {} Zstandard frame consumed {consumed} of {stored_length} stored bytes",
            id.index()
        )));
    }
    Ok(output)
}

fn decode_codebook_q16_page_rans_v1(
    bytes: &[u8],
    expected_length: u64,
    splat_count: u32,
    sh_degree: u8,
    entry_count: u32,
    id: GaussianStreamResourceId,
) -> Result<Vec<u8>> {
    let decoded = decode_gaussian_codebook_q16_page_rans_resource_v1(
        bytes,
        splat_count,
        sh_degree,
        entry_count,
    )
    .map_err(|error| {
        invalid_mgs(format!(
            "resource {} Codebook-Q16 Page rANS envelope is invalid: {error}",
            id.index()
        ))
    })?;
    let actual_length = u64::try_from(decoded.len()).map_err(|_| {
        invalid_mgs(format!(
            "resource {} decoded Codebook-Q16 Page length does not fit u64",
            id.index()
        ))
    })?;
    if actual_length != expected_length {
        return Err(invalid_mgs(format!(
            "resource {} decoded Codebook-Q16 Page to {actual_length} bytes; manifest declares \
             {expected_length}",
            id.index()
        )));
    }
    Ok(decoded)
}

fn decode_codebook_q16_table_rans_v1(
    bytes: &[u8],
    expected_length: u64,
    entry_count: u32,
    sh_degree: u8,
    id: GaussianStreamResourceId,
) -> Result<Vec<u8>> {
    let decoded =
        decode_gaussian_codebook_q16_table_rans_resource_v1(bytes, entry_count, sh_degree)
            .map_err(|error| {
                invalid_mgs(format!(
                    "resource {} Codebook-Q16 SharedTable rANS envelope is invalid: {error}",
                    id.index()
                ))
            })?;
    let actual_length = u64::try_from(decoded.len()).map_err(|_| {
        invalid_mgs(format!(
            "resource {} decoded Codebook-Q16 SharedTable length does not fit u64",
            id.index()
        ))
    })?;
    if actual_length != expected_length {
        return Err(invalid_mgs(format!(
            "resource {} decoded Codebook-Q16 SharedTable to {actual_length} bytes; manifest \
             declares {expected_length}",
            id.index()
        )));
    }
    Ok(decoded)
}

fn ceil_log2(value: u64) -> u32 {
    u64::BITS - value.saturating_sub(1).leading_zeros()
}

fn checked_footprint_add(total: u64, value: u64, label: &str) -> Result<u64> {
    total
        .checked_add(value)
        .ok_or_else(|| invalid_mgs(format!("MGS {label} overflowed u64")))
}

fn mgs_page_resident_unique_bytes(
    stream: &GaussianStream,
    page: &GaussianStreamPage,
) -> Result<u64> {
    let stride = match page.codec() {
        GaussianStreamPageCodec::MythPackedV1 | GaussianStreamPageCodec::MythBlockPositionQ16V1 => {
            std::mem::size_of::<GaussianPackedV1Splat>() as u64 + std::mem::size_of::<u32>() as u64
        }
        GaussianStreamPageCodec::MythCodebookQ16V1 => {
            let point_words = if stream.profile().sh_degree() == 0 {
                3_u64
            } else {
                4
            };
            std::mem::size_of::<[f32; 3]>() as u64 + point_words * std::mem::size_of::<u32>() as u64
        }
    };
    u64::from(page.splat_count())
        .checked_mul(stride)
        .ok_or_else(|| invalid_mgs("MGS decoded Page byte count overflowed u64"))
}

fn mgs_shared_table_resident_bytes(
    stream: &GaussianStream,
    table: &GaussianSharedTable,
) -> Result<u64> {
    match table.codec() {
        GaussianSharedTableCodec::MythShF16V1 => stream
            .resource(table.coefficients())
            .ok_or_else(|| {
                invalid_mgs(format!(
                    "shared table resource {} is absent",
                    table.coefficients().index()
                ))
            })
            .map(GaussianStreamResource::decoded_byte_length),
        GaussianSharedTableCodec::MythCodebookQ16V1 => {
            mgs_codebook_q16_runtime_table_bytes(stream, table)
        }
    }
}

fn mgs_shared_table_gpu_bytes(stream: &GaussianStream, table: &GaussianSharedTable) -> Result<u64> {
    match table.codec() {
        GaussianSharedTableCodec::MythShF16V1 => stream
            .resource(table.coefficients())
            .ok_or_else(|| {
                invalid_mgs(format!(
                    "shared table resource {} is absent",
                    table.coefficients().index()
                ))
            })
            .map(GaussianStreamResource::decoded_byte_length),
        GaussianSharedTableCodec::MythCodebookQ16V1 => {
            let payload = mgs_codebook_q16_gpu_table_bytes(stream, table)?;
            payload
                .checked_add(8 * std::mem::size_of::<u32>() as u64)
                .ok_or_else(|| invalid_mgs("MGS codebook-q16 GPU table byte count overflowed u64"))
        }
    }
}

fn mgs_codebook_q16_gpu_table_bytes(
    stream: &GaussianStream,
    table: &GaussianSharedTable,
) -> Result<u64> {
    let degree = u64::from(stream.profile().sh_degree());
    let codebook_count = if degree == 0 { 2_u64 } else { 3 };
    let codebook_bytes = codebook_count
        .checked_mul(256 * std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| invalid_mgs("MGS codebook-q16 codebook byte count overflowed u64"))?;
    let ac_count = (degree + 1)
        .checked_mul(degree + 1)
        .and_then(|count| count.checked_sub(1))
        .ok_or_else(|| invalid_mgs("MGS codebook-q16 SH coefficient count overflowed u64"))?;
    let centroid_bytes = u64::from(table.entry_count())
        .checked_mul(ac_count)
        .and_then(|count| count.checked_mul(std::mem::size_of::<u32>() as u64))
        .ok_or_else(|| invalid_mgs("MGS codebook-q16 centroid byte count overflowed u64"))?;
    codebook_bytes
        .checked_add(centroid_bytes)
        .ok_or_else(|| invalid_mgs("MGS codebook-q16 GPU table byte count overflowed u64"))
}

fn mgs_codebook_q16_runtime_table_bytes(
    stream: &GaussianStream,
    table: &GaussianSharedTable,
) -> Result<u64> {
    mgs_codebook_q16_gpu_table_bytes(stream, table)?
        .checked_add(256 * std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| invalid_mgs("MGS codebook-q16 runtime table byte count overflowed u64"))
}

#[derive(Clone, Debug)]
struct CachedMgsPage {
    snapshot: MythGaussianStreamPageSnapshot,
    unique_bytes: u64,
    shared_table: GaussianSharedTableId,
    table_identity: u64,
    table_bytes: u64,
    _codebook_q16_table_owner: Option<Arc<GaussianCodebookQ16Table>>,
    last_used: u64,
}

#[derive(Clone, Copy, Debug)]
struct ResidentMgsTable {
    shared_table: GaussianSharedTableId,
    bytes: u64,
    page_references: usize,
}

/// Runtime expansion cache for one codebook-q16 table in Myth's MGS layout.
///
/// A cached page retains this wrapper for cache-byte accounting. The source
/// catalog separately tracks the runtime table itself so an externally held
/// page keeps the renderer identity stable across cache eviction and reload.
#[derive(Debug)]
struct GaussianCodebookQ16Table {
    runtime: Arc<GaussianCodebookQ16Tables>,
}

impl GaussianCodebookQ16Table {
    fn resident_bytes(&self) -> Result<u64> {
        u64::try_from(self.runtime.resident_bytes())
            .ok()
            .ok_or_else(|| invalid_mgs("codebook-q16 table resident byte charge overflowed u64"))
    }
}

#[derive(Debug)]
struct GaussianCodebookQ16TableCatalogEntry {
    runtime: Weak<GaussianCodebookQ16Tables>,
}

#[derive(Clone, Debug)]
struct PendingMgsDemand {
    epoch: u64,
    requested: BTreeMap<GaussianRegionId, GaussianRepresentationId>,
}

#[derive(Debug)]
struct CachedMgsStructuralSnapshot {
    cache_revision: u64,
    active_adaptive: Arc<[(GaussianRegionId, GaussianRepresentationId)]>,
    ready_pages: Arc<[GaussianStreamPageId]>,
    pages: Arc<[MythGaussianStreamPageSnapshot]>,
}

#[derive(Debug, Default)]
struct MgsSourceState {
    demand_epoch: u64,
    latest_requested_epoch: u64,
    generation_clock: u64,
    active_generation: u64,
    cache_revision: u64,
    active_adaptive: BTreeMap<GaussianRegionId, GaussianRepresentationId>,
    active_pages: HashSet<GaussianStreamPageId>,
    pages: HashMap<GaussianStreamPageId, CachedMgsPage>,
    resident_tables: HashMap<u64, ResidentMgsTable>,
    myth_tables: HashMap<GaussianSharedTableId, Weak<GaussianShTable>>,
    codebook_q16_tables: HashMap<GaussianSharedTableId, GaussianCodebookQ16TableCatalogEntry>,
    cache_bytes: u64,
    target_epoch: Option<u64>,
    target_generation: Option<u64>,
    target_requested: Option<BTreeMap<GaussianRegionId, GaussianRepresentationId>>,
    target_pages: HashSet<GaussianStreamPageId>,
    pending: Option<PendingMgsDemand>,
    worker_running: bool,
    published_source_identity: Option<u64>,
    cached_structural_snapshot: Option<CachedMgsStructuralSnapshot>,
}

impl MgsSourceState {
    fn invalidate_structural_snapshot(&mut self) {
        self.cache_revision = self.cache_revision.saturating_add(1);
        // Explicit invalidation remains correct after the public revision
        // counter saturates at u64::MAX.
        self.cached_structural_snapshot = None;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum MgsEvictionCandidate {
    PackedFullResponse,
    Page(GaussianStreamPageId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MgsQueueOutcome {
    pub(crate) accepted: bool,
    pub(crate) start_worker: bool,
    pub(crate) released_protection: bool,
}

pub(crate) struct MgsSource {
    manifest: Arc<GaussianStream>,
    transport: MgsTransport,
    always_resident: Arc<[GaussianRepresentationId]>,
    state: Mutex<MgsSourceState>,
    operation: AsyncMutex<()>,
    stats: Arc<MgsStatsCounters>,
    access_clock: Arc<AtomicU64>,
    publication_pending: AtomicBool,
}

impl MgsSource {
    async fn open(
        reader: AssetReaderVariant,
        filename: String,
        expected_root_sha256: Option<&str>,
        expected_complete_length: Option<u64>,
        access_clock: Arc<AtomicU64>,
        policy: Arc<RwLock<MythGaussianStreamCachePolicy>>,
    ) -> Result<Arc<Self>> {
        let stats = Arc::new(MgsStatsCounters::default());
        let (manifest, transport) = if filename
            .rsplit_once('.')
            .is_some_and(|(_, extension)| extension.eq_ignore_ascii_case("mgs"))
        {
            open_packed(
                reader,
                filename,
                expected_root_sha256,
                expected_complete_length,
                Arc::clone(&policy),
                Arc::clone(&access_clock),
                &stats,
            )
            .await?
        } else if filename.ends_with(".myth-gaussian-stream.json") {
            let bytes = reader
                .read_bytes_limited(&filename, GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES as u64)
                .await?;
            validate_root_bytes(
                &bytes,
                expected_root_sha256,
                expected_complete_length,
                "loose MGS manifest",
                &stats,
            )?;
            let manifest = parse_gaussian_stream_canonical(&bytes)
                .map_err(|error| invalid_mgs(format!("invalid MGS manifest: {error}")))?;
            (manifest, MgsTransport::Loose { reader })
        } else {
            return Err(invalid_mgs(format!(
                "unsupported MGS source '{filename}'; expected .myth-gaussian-stream.json or .mgs"
            )));
        };
        let always_resident = manifest
            .regions()
            .iter()
            .filter_map(|region| match region.selection() {
                GaussianRegionSelection::AlwaysResident { representation } => Some(*representation),
                GaussianRegionSelection::Adaptive { .. } => None,
            })
            .collect::<Vec<_>>()
            .into();
        Ok(Arc::new(Self {
            manifest: Arc::new(manifest),
            transport,
            always_resident,
            state: Mutex::new(MgsSourceState::default()),
            operation: AsyncMutex::new(()),
            stats,
            access_clock,
            publication_pending: AtomicBool::new(false),
        }))
    }

    async fn bootstrap(&self) -> Result<GaussianAsset> {
        let _operation = self.operation.lock().await;
        self.ensure_representations(&self.always_resident).await?;
        let active_pages = self.selected_page_ids(&self.always_resident)?;
        let full_detail = self.full_detail_representations();
        let logical_points = self.selected_splat_count(&full_detail)?;
        let logical_points = usize::try_from(logical_points)
            .map_err(|_| invalid_mgs("MGS logical full-detail count does not fit usize"))?;
        let (source_basis, settings) = self.runtime_contract()?;
        let bounds = self.manifest.bounds();
        let metadata = GaussianAsset::new_streaming_metadata(
            logical_points,
            u32::from(self.manifest.profile().sh_degree()),
            Vec3::from_array(bounds.min()),
            Vec3::from_array(bounds.max()),
            source_basis,
            settings,
        )
        .map_err(|error| invalid_mgs(format!("MGS streaming metadata: {error}")))?;
        let mut state = self.state.lock();
        state.active_pages = active_pages.into_iter().collect();
        state.published_source_identity = Some(metadata.source_identity());
        Ok(metadata)
    }

    async fn submit_demands(&self, epoch: u64, demands: &[MgsRegionDemand]) -> Result<bool> {
        let requested = self.validate_demands(demands)?;
        {
            let mut state = self.state.lock();
            if epoch < state.latest_requested_epoch || epoch < state.demand_epoch {
                return Ok(false);
            }
            state.latest_requested_epoch = epoch;
            state.pending = None;
            if requested == state.active_adaptive {
                state.demand_epoch = epoch;
                Self::clear_target_locked(&mut state);
                return Ok(true);
            }
            if state.target_requested.as_ref() == Some(&requested) {
                state.target_epoch = Some(epoch);
            }
        }
        self.activate_registered_demand(epoch, requested).await
    }

    fn queue_demands(&self, epoch: u64, demands: &[MgsRegionDemand]) -> Result<MgsQueueOutcome> {
        let requested = self.validate_demands(demands)?;
        let mut state = self.state.lock();
        if epoch < state.latest_requested_epoch || epoch < state.demand_epoch {
            return Ok(MgsQueueOutcome {
                accepted: false,
                start_worker: false,
                released_protection: false,
            });
        }
        state.latest_requested_epoch = epoch;
        if requested == state.active_adaptive {
            let released_protection = !state.target_pages.is_empty();
            state.demand_epoch = epoch;
            state.pending = None;
            Self::clear_target_locked(&mut state);
            return Ok(MgsQueueOutcome {
                accepted: true,
                start_worker: false,
                released_protection,
            });
        }
        if state.target_requested.as_ref() == Some(&requested) {
            state.target_epoch = Some(epoch);
            state.pending = None;
            return Ok(MgsQueueOutcome {
                accepted: true,
                start_worker: false,
                released_protection: false,
            });
        }
        let released_protection = !state.target_pages.is_empty();
        Self::clear_target_locked(&mut state);
        state.pending = Some(PendingMgsDemand { epoch, requested });
        let start_worker = !std::mem::replace(&mut state.worker_running, true);
        Ok(MgsQueueOutcome {
            accepted: true,
            start_worker,
            released_protection,
        })
    }

    fn take_pending_or_stop(&self) -> Option<PendingMgsDemand> {
        let mut state = self.state.lock();
        if let Some(pending) = state.pending.take() {
            Some(pending)
        } else {
            state.worker_running = false;
            None
        }
    }

    async fn activate_registered_demand(
        &self,
        epoch: u64,
        requested: BTreeMap<GaussianRegionId, GaussianRepresentationId>,
    ) -> Result<bool> {
        let _operation = self.operation.lock().await;
        {
            let state = self.state.lock();
            if epoch == state.latest_requested_epoch
                && epoch == state.demand_epoch
                && requested == state.active_adaptive
            {
                return Ok(true);
            }
        }
        let representations = self.selection_representations(&requested);
        let target_pages = self.selected_page_ids(&representations)?;
        if !self.begin_target(epoch, &requested, &target_pages) {
            return Ok(false);
        }
        if let Err(error) = self.ensure_representations(&representations).await {
            self.clear_target_if(&requested);
            return Err(error);
        }
        Ok(self.target_is_cpu_ready(&requested, &target_pages))
    }

    fn begin_target(
        &self,
        epoch: u64,
        requested: &BTreeMap<GaussianRegionId, GaussianRepresentationId>,
        target_pages: &[GaussianStreamPageId],
    ) -> bool {
        let mut state = self.state.lock();
        let effective_epoch = if epoch == state.latest_requested_epoch {
            epoch
        } else if epoch < state.latest_requested_epoch
            && state.pending.as_ref().is_some_and(|pending| {
                pending.epoch == state.latest_requested_epoch && pending.requested == *requested
            })
        {
            state.latest_requested_epoch
        } else {
            return false;
        };
        if state.pending.as_ref().is_some_and(|pending| {
            pending.epoch == effective_epoch && pending.requested == *requested
        }) {
            state.pending = None;
        }
        let inherited_generation = (state.target_requested.as_ref() == Some(requested))
            .then_some(state.target_generation)
            .flatten();
        let generation = inherited_generation.unwrap_or_else(|| {
            state.generation_clock = state
                .generation_clock
                .checked_add(1)
                .expect("MGS target generation clock exhausted");
            state.generation_clock
        });
        state.target_epoch = Some(effective_epoch);
        state.target_generation = Some(generation);
        state.target_requested = Some(requested.clone());
        state.target_pages = target_pages.iter().copied().collect();
        true
    }

    fn target_is_cpu_ready(
        &self,
        requested: &BTreeMap<GaussianRegionId, GaussianRepresentationId>,
        target_pages: &[GaussianStreamPageId],
    ) -> bool {
        let state = self.state.lock();
        state.target_requested.as_ref() == Some(requested)
            && state.target_epoch == Some(state.latest_requested_epoch)
            && state.target_pages.len() == target_pages.len()
            && target_pages
                .iter()
                .all(|page| state.target_pages.contains(page) && state.pages.contains_key(page))
    }

    fn commit_target(&self, expected_source_identity: u64, generation: u64) -> bool {
        let mut state = self.state.lock();
        let Some(epoch) = state.target_epoch else {
            return false;
        };
        if state.published_source_identity != Some(expected_source_identity)
            || state.target_generation != Some(generation)
            || epoch != state.latest_requested_epoch
            || !state
                .target_pages
                .iter()
                .all(|page| state.pages.contains_key(page))
        {
            return false;
        }
        let Some(requested) = state.target_requested.take() else {
            return false;
        };
        let changed = state.active_adaptive != requested;
        state.active_adaptive = requested;
        state.active_pages = std::mem::take(&mut state.target_pages);
        state.demand_epoch = epoch;
        state.active_generation = generation;
        state.target_epoch = None;
        state.target_generation = None;
        let active_pages = state.active_pages.iter().copied().collect::<Vec<_>>();
        for page_id in active_pages {
            let tick = next_access_tick(&self.access_clock);
            if let Some(page) = state.pages.get_mut(&page_id) {
                page.last_used = tick;
            }
        }
        if changed {
            state.invalidate_structural_snapshot();
        }
        true
    }

    fn clear_target_if(&self, requested: &BTreeMap<GaussianRegionId, GaussianRepresentationId>) {
        let mut state = self.state.lock();
        if state.target_requested.as_ref() == Some(requested) {
            Self::clear_target_locked(&mut state);
        }
    }

    fn clear_target_locked(state: &mut MgsSourceState) {
        state.target_epoch = None;
        state.target_generation = None;
        state.target_requested = None;
        state.target_pages.clear();
    }

    fn validate_demands(
        &self,
        demands: &[MgsRegionDemand],
    ) -> Result<BTreeMap<GaussianRegionId, GaussianRepresentationId>> {
        let mut requested = BTreeMap::new();
        for demand in demands {
            let region = self.manifest.region(demand.region).ok_or_else(|| {
                invalid_mgs(format!(
                    "demand references absent region {}",
                    demand.region.index()
                ))
            })?;
            let GaussianRegionSelection::Adaptive { representations } = region.selection() else {
                return Err(invalid_mgs(format!(
                    "region {} is always-resident and cannot be demand-selected",
                    demand.region.index()
                )));
            };
            if !representations.contains(&demand.representation) {
                return Err(invalid_mgs(format!(
                    "representation {} does not belong to adaptive region {}",
                    demand.representation.index(),
                    demand.region.index()
                )));
            }
            if requested
                .insert(demand.region, demand.representation)
                .is_some()
            {
                return Err(invalid_mgs(format!(
                    "adaptive region {} appears more than once in one demand epoch",
                    demand.region.index()
                )));
            }
        }
        Ok(requested)
    }

    fn selection_representations(
        &self,
        requested: &BTreeMap<GaussianRegionId, GaussianRepresentationId>,
    ) -> Vec<GaussianRepresentationId> {
        let mut representations = Vec::with_capacity(self.always_resident.len() + requested.len());
        representations.extend(self.always_resident.iter().copied());
        representations.extend(requested.values().copied());
        representations
    }

    fn full_detail_representations(&self) -> Vec<GaussianRepresentationId> {
        let mut representations = self.always_resident.to_vec();
        representations.extend(self.manifest.regions().iter().filter_map(|region| {
            let GaussianRegionSelection::Adaptive { representations } = region.selection() else {
                return None;
            };
            representations.first().copied()
        }));
        representations
    }

    fn selected_page_ids(
        &self,
        representations: &[GaussianRepresentationId],
    ) -> Result<Vec<GaussianStreamPageId>> {
        Ok(
            resolve_gaussian_stream_selection(&self.manifest, representations.iter().copied())
                .map_err(|error| invalid_mgs(format!("MGS selection closure: {error}")))?
                .pages()
                .to_vec(),
        )
    }

    fn selected_splat_count(&self, representations: &[GaussianRepresentationId]) -> Result<u64> {
        Ok(
            resolve_gaussian_stream_selection(&self.manifest, representations.iter().copied())
                .map_err(|error| invalid_mgs(format!("MGS selection closure: {error}")))?
                .logical_splats(),
        )
    }

    async fn ensure_representations(
        &self,
        representations: &[GaussianRepresentationId],
    ) -> Result<()> {
        for page_id in self.selected_page_ids(representations)? {
            let tick = next_access_tick(&self.access_clock);
            {
                let mut state = self.state.lock();
                if let Some(page) = state.pages.get_mut(&page_id) {
                    page.last_used = tick;
                    continue;
                }
            }
            let decoded = self.decode_page(page_id).await?;
            self.insert_decoded_page(page_id, decoded);
        }
        Ok(())
    }

    fn insert_decoded_page(&self, id: GaussianStreamPageId, page: CachedMgsPage) {
        let mut state = self.state.lock();
        if state.pages.contains_key(&id) {
            return;
        }
        state.cache_bytes = state.cache_bytes.saturating_add(page.unique_bytes);
        if let Some(table) = state.resident_tables.get_mut(&page.table_identity) {
            debug_assert_eq!(table.shared_table, page.shared_table);
            debug_assert_eq!(table.bytes, page.table_bytes);
            table.page_references = table
                .page_references
                .checked_add(1)
                .expect("MGS resident table page-reference count overflowed usize");
        } else {
            state.cache_bytes = state.cache_bytes.saturating_add(page.table_bytes);
            state.resident_tables.insert(
                page.table_identity,
                ResidentMgsTable {
                    shared_table: page.shared_table,
                    bytes: page.table_bytes,
                    page_references: 1,
                },
            );
        }
        state.pages.insert(id, page);
        state.invalidate_structural_snapshot();
        self.stats.decoded_pages.fetch_add(1, Ordering::Relaxed);
        self.stats
            .decoded_cache_bytes
            .store(state.cache_bytes, Ordering::Relaxed);
    }

    async fn decode_page(&self, id: GaussianStreamPageId) -> Result<CachedMgsPage> {
        let resource_failures = self.stats.resource_failures.load(Ordering::Relaxed);
        let hash_failures = self.stats.hash_failures.load(Ordering::Relaxed);
        let decompression_failures = self.stats.decompression_failures.load(Ordering::Relaxed);
        let result = self.decode_page_inner(id).await;
        if result.is_err()
            && self.stats.resource_failures.load(Ordering::Relaxed) == resource_failures
            && self.stats.hash_failures.load(Ordering::Relaxed) == hash_failures
            && self.stats.decompression_failures.load(Ordering::Relaxed) == decompression_failures
        {
            self.stats.decode_failures.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    async fn decode_page_inner(&self, id: GaussianStreamPageId) -> Result<CachedMgsPage> {
        let page = self
            .manifest
            .page(id)
            .ok_or_else(|| invalid_mgs(format!("page {} is absent", id.index())))?;
        let splat_count = usize::try_from(page.splat_count()).map_err(|_| {
            invalid_mgs(format!(
                "page {} splat count does not fit usize",
                id.index()
            ))
        })?;
        if splat_count == 0 || splat_count > DEFAULT_GAUSSIAN_PAGE_SPLATS {
            return Err(invalid_mgs(format!(
                "page {} contains {splat_count} splats; runtime page limit is {DEFAULT_GAUSSIAN_PAGE_SPLATS}",
                id.index()
            )));
        }
        let geometry_decode_context = match page.codec() {
            GaussianStreamPageCodec::MythCodebookQ16V1 => {
                let table = self
                    .manifest
                    .shared_table(page.shared_table())
                    .ok_or_else(|| {
                        invalid_mgs(format!(
                            "page {} shared table {} is absent",
                            id.index(),
                            page.shared_table().index()
                        ))
                    })?;
                ResourceDecodeContext::CodebookPage {
                    splat_count: page.splat_count(),
                    sh_degree: self.manifest.profile().sh_degree(),
                    entry_count: table.entry_count(),
                }
            }
            GaussianStreamPageCodec::MythPackedV1
            | GaussianStreamPageCodec::MythBlockPositionQ16V1 => ResourceDecodeContext::Generic,
        };
        let geometry = self
            .transport
            .read_resource(
                &self.manifest,
                page.geometry(),
                geometry_decode_context,
                &self.stats,
            )
            .await?;
        let (
            encoding,
            aabb_min,
            aabb_max,
            unique_bytes,
            table_identity,
            table_bytes,
            codebook_q16_table_owner,
        ) = match page.codec() {
            GaussianStreamPageCodec::MythPackedV1
            | GaussianStreamPageCodec::MythBlockPositionQ16V1 => {
                self.decode_myth_page(id, page, splat_count, geometry)
                    .await?
            }
            GaussianStreamPageCodec::MythCodebookQ16V1 => {
                self.decode_codebook_q16_page(id, page, splat_count, geometry)
                    .await?
            }
        };
        let physical_page =
            GaussianPage::new(GaussianPageId::new(0), 0, aabb_min, aabb_max, 0, encoding).map_err(
                |error| invalid_mgs(format!("page {} runtime validation: {error}", id.index())),
            )?;
        let (source_basis, settings) = self.runtime_contract()?;
        let asset = Arc::new(
            GaussianAsset::new(vec![physical_page], source_basis, settings).map_err(|error| {
                invalid_mgs(format!("page {} physical asset: {error}", id.index()))
            })?,
        );
        let resident_bytes = unique_bytes
            .checked_add(table_bytes)
            .ok_or_else(|| invalid_mgs("MGS physical page resident byte charge overflowed u64"))?;
        let key = GaussianSourcePageKey::streamed(u64::from(id.index()))
            .map_err(|error| invalid_mgs(format!("page {} stable key: {error}", id.index())))?;
        Ok(CachedMgsPage {
            snapshot: MythGaussianStreamPageSnapshot {
                id,
                key,
                asset,
                resident_bytes,
            },
            unique_bytes,
            shared_table: page.shared_table(),
            table_identity,
            table_bytes,
            _codebook_q16_table_owner: codebook_q16_table_owner,
            last_used: next_access_tick(&self.access_clock),
        })
    }

    async fn decode_myth_page(
        &self,
        id: GaussianStreamPageId,
        page: &myth_gaussian::stream::GaussianStreamPage,
        splat_count: usize,
        geometry: Vec<u8>,
    ) -> Result<(
        GaussianPageEncoding,
        Vec3,
        Vec3,
        u64,
        u64,
        u64,
        Option<Arc<GaussianCodebookQ16Table>>,
    )> {
        let (splats, aabb_min, aabb_max) = {
            let _decode_time = MgsWallTimeObservation::begin(&self.stats.page_decode_wall_time_ns);
            let mut splats = Vec::new();
            splats.try_reserve_exact(splat_count).map_err(|error| {
                invalid_mgs(format!(
                    "page {} Packed runtime geometry allocation failed: {error}",
                    id.index()
                ))
            })?;
            match page.codec() {
                GaussianStreamPageCodec::MythPackedV1 => {
                    let expected_geometry = splat_count
                        .checked_mul(std::mem::size_of::<GaussianPackedV1Splat>())
                        .ok_or_else(|| {
                            invalid_mgs(format!(
                                "page {} geometry length overflowed usize",
                                id.index()
                            ))
                        })?;
                    if geometry.len() != expected_geometry {
                        return Err(invalid_mgs(format!(
                            "page {} geometry has {} bytes; expected {expected_geometry}",
                            id.index(),
                            geometry.len()
                        )));
                    }
                    for record in geometry.chunks_exact(24) {
                        let mut words = [0_u32; 6];
                        for (word, bytes) in words.iter_mut().zip(record.chunks_exact(4)) {
                            *word = u32::from_le_bytes(bytes.try_into().expect("four-byte word"));
                        }
                        splats.push(GaussianPackedV1Splat { words });
                    }
                }
                GaussianStreamPageCodec::MythBlockPositionQ16V1 => {
                    let encoded =
                        parse_gaussian_block_position_q16_page(&geometry, page.splat_count())
                            .map_err(|error| {
                                invalid_mgs(format!(
                                    "page {} block-q16 geometry: {error}",
                                    id.index()
                                ))
                            })?;
                    encoded
                        .for_each_record(|record| {
                            let position = record.position();
                            let packed_tail = record.packed_tail();
                            splats.push(GaussianPackedV1Splat {
                                words: [
                                    position[0].to_bits(),
                                    position[1].to_bits(),
                                    position[2].to_bits(),
                                    packed_tail[0],
                                    packed_tail[1],
                                    packed_tail[2],
                                ],
                            });
                        })
                        .map_err(|error| {
                            invalid_mgs(format!(
                                "page {} block-q16 record decode: {error}",
                                id.index()
                            ))
                        })?;
                }
                GaussianStreamPageCodec::MythCodebookQ16V1 => {
                    return Err(invalid_mgs(format!(
                        "page {} codebook-q16 codec entered the Myth Packed decoder",
                        id.index()
                    )));
                }
            }
            if splats.len() != splat_count {
                return Err(invalid_mgs(format!(
                    "page {} geometry decoder produced {} splats; expected {splat_count}",
                    id.index(),
                    splats.len()
                )));
            }
            for (splat_index, splat) in splats.iter().enumerate() {
                validate_gaussian_packed_v1_quaternion_codes(splat.words[3]).map_err(|error| {
                    invalid_mgs(format!(
                        "page {} splat {splat_index} quaternion is invalid: {error}",
                        id.index()
                    ))
                })?;
            }
            let (aabb_min, aabb_max) = splat_bounds(&splats)?;
            (splats, aabb_min, aabb_max)
        };

        let sh_table = self.load_myth_table(page.shared_table()).await?;
        let sh_indices = if let Some(resource) = page.sh_indices() {
            let bytes = self
                .transport
                .read_resource(
                    &self.manifest,
                    resource,
                    ResourceDecodeContext::Generic,
                    &self.stats,
                )
                .await?;
            let expected = splat_count.checked_mul(4).ok_or_else(|| {
                invalid_mgs(format!(
                    "page {} SH index length overflowed usize",
                    id.index()
                ))
            })?;
            if bytes.len() != expected {
                return Err(invalid_mgs(format!(
                    "page {} SH index stream has {} bytes; expected {expected}",
                    id.index(),
                    bytes.len()
                )));
            }
            bytes
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("four-byte index")))
                .collect::<Vec<_>>()
        } else {
            let first = page.first_sh_entry();
            (0..page.splat_count())
                .map(|offset| {
                    first.checked_add(offset).ok_or_else(|| {
                        invalid_mgs(format!(
                            "page {} direct SH index overflowed u32",
                            id.index()
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        let table_identity = sh_table.identity();
        let table_descriptor = self
            .manifest
            .shared_table(page.shared_table())
            .ok_or_else(|| invalid_mgs("MGS Page shared table is absent"))?;
        let table_bytes = mgs_shared_table_resident_bytes(&self.manifest, table_descriptor)?;
        debug_assert_eq!(table_bytes, sh_table.resident_bytes() as u64);
        let packed = GaussianPackedV1Page::new(splats, sh_table, Some(sh_indices))
            .map_err(|error| invalid_mgs(format!("page {} packed payload: {error}", id.index())))?;
        let unique_bytes = mgs_page_resident_unique_bytes(&self.manifest, page)?;
        Ok((
            GaussianPageEncoding::MythPackedV1(packed),
            aabb_min,
            aabb_max,
            unique_bytes,
            table_identity,
            table_bytes,
            None,
        ))
    }

    async fn decode_codebook_q16_page(
        &self,
        id: GaussianStreamPageId,
        page: &myth_gaussian::stream::GaussianStreamPage,
        splat_count: usize,
        geometry: Vec<u8>,
    ) -> Result<(
        GaussianPageEncoding,
        Vec3,
        Vec3,
        u64,
        u64,
        u64,
        Option<Arc<GaussianCodebookQ16Table>>,
    )> {
        let table = self.load_codebook_q16_table(page.shared_table()).await?;
        let (positions, point_stream, aabb_min, aabb_max) = {
            let _decode_time = MgsWallTimeObservation::begin(&self.stats.page_decode_wall_time_ns);
            let encoded = parse_gaussian_codebook_q16_page(
                &geometry,
                page.splat_count(),
                self.manifest.profile().sh_degree(),
            )
            .map_err(|error| {
                invalid_mgs(format!(
                    "page {} codebook-q16 geometry: {error}",
                    id.index()
                ))
            })?;
            let records = encoded.decode_records().map_err(|error| {
                invalid_mgs(format!(
                    "page {} codebook-q16 record decode: {error}",
                    id.index()
                ))
            })?;
            if records.len() != splat_count {
                return Err(invalid_mgs(format!(
                    "page {} codebook-q16 decoder produced {} records; expected \
                     {splat_count}",
                    id.index(),
                    records.len()
                )));
            }

            let point_stride = if self.manifest.profile().sh_degree() == 0 {
                3_usize
            } else {
                4
            };
            let mut positions = Vec::new();
            positions.try_reserve_exact(splat_count).map_err(|error| {
                invalid_mgs(format!(
                    "page {} codebook-q16 positions allocation failed: {error}",
                    id.index()
                ))
            })?;
            let point_word_count = splat_count.checked_mul(point_stride).ok_or_else(|| {
                invalid_mgs(format!(
                    "page {} codebook-q16 point-stream length overflowed usize",
                    id.index()
                ))
            })?;
            let mut point_stream = Vec::new();
            point_stream
                .try_reserve_exact(point_word_count)
                .map_err(|error| {
                    invalid_mgs(format!(
                        "page {} codebook-q16 point-stream allocation failed: {error}",
                        id.index()
                    ))
                })?;

            for (splat_index, record) in records.into_iter().enumerate() {
                let mut position = [0.0_f32; 3];
                for (axis, decoded) in encoded
                    .decode_position_codes_f32(record.position_codes())
                    .into_iter()
                    .enumerate()
                {
                    if !decoded.is_finite() {
                        return Err(invalid_mgs(format!(
                            "page {} codebook-q16 axis {axis} code {} is outside the finite f32 \
                             range",
                            id.index(),
                            record.position_codes()[axis]
                        )));
                    }
                    position[axis] = decoded;
                }
                positions.push(position);

                let scale = record.scale_codes();
                point_stream.push(u32::from_le_bytes([scale[0], scale[1], scale[2], 0]));
                let quaternion = record.quaternion_codes();
                validate_gaussian_codebook_q16_v1_quaternion_codes(
                    quaternion,
                    record.quaternion_selector(),
                )
                .map_err(|error| {
                    invalid_mgs(format!(
                        "page {} splat {splat_index} quaternion is invalid: {error}",
                        id.index()
                    ))
                })?;
                point_stream.push(u32::from_le_bytes([
                    quaternion[0],
                    quaternion[1],
                    quaternion[2],
                    252 + record.quaternion_selector(),
                ]));
                let sh0 = record.sh0_codes();
                point_stream.push(u32::from_le_bytes([
                    sh0[0],
                    sh0[1],
                    sh0[2],
                    record.opacity_code(),
                ]));
                if let Some(label) = record.sh_label() {
                    point_stream.push(u32::from(label));
                }
            }

            let (aabb_min, aabb_max) = position_bounds(&positions)?;
            (positions, point_stream, aabb_min, aabb_max)
        };
        let runtime_table = Arc::clone(&table.runtime);
        let table_identity = runtime_table.identity();
        let table_descriptor = self
            .manifest
            .shared_table(page.shared_table())
            .ok_or_else(|| invalid_mgs("MGS Page shared table is absent"))?;
        let table_bytes = mgs_shared_table_resident_bytes(&self.manifest, table_descriptor)?;
        debug_assert_eq!(table_bytes, table.resident_bytes()?);
        let codebook_q16 = GaussianCodebookQ16Page::new(positions, point_stream, runtime_table)
            .map_err(|error| {
                invalid_mgs(format!(
                    "page {} codebook-q16 runtime payload: {error}",
                    id.index()
                ))
            })?;
        let unique_bytes = mgs_page_resident_unique_bytes(&self.manifest, page)?;
        Ok((
            GaussianPageEncoding::CodebookQ16(codebook_q16),
            aabb_min,
            aabb_max,
            unique_bytes,
            table_identity,
            table_bytes,
            Some(table),
        ))
    }

    async fn load_myth_table(&self, id: GaussianSharedTableId) -> Result<Arc<GaussianShTable>> {
        if let Some(table) = self
            .state
            .lock()
            .myth_tables
            .get(&id)
            .and_then(Weak::upgrade)
        {
            return Ok(table);
        }
        let descriptor = self
            .manifest
            .shared_table(id)
            .ok_or_else(|| invalid_mgs(format!("shared table {} is absent", id.index())))?;
        if descriptor.codec() != GaussianSharedTableCodec::MythShF16V1 {
            return Err(invalid_mgs(format!(
                "shared table {} is not myth-sh-f16-v1",
                id.index()
            )));
        }
        let bytes = self
            .transport
            .read_resource(
                &self.manifest,
                descriptor.coefficients(),
                ResourceDecodeContext::Generic,
                &self.stats,
            )
            .await?;
        if !bytes.len().is_multiple_of(4) {
            return Err(invalid_mgs(format!(
                "shared table {} byte length is not u32-aligned",
                id.index()
            )));
        }
        let words = bytes
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("four-byte word")))
            .collect::<Vec<_>>();
        let table = Arc::new(
            GaussianShTable::new(u32::from(self.manifest.profile().sh_degree()), words)
                .map_err(|error| invalid_mgs(format!("shared table {}: {error}", id.index())))?,
        );
        if table.record_count() != descriptor.entry_count() {
            return Err(invalid_mgs(format!(
                "shared table {} contains {} records; manifest declares {}",
                id.index(),
                table.record_count(),
                descriptor.entry_count()
            )));
        }
        let mut state = self.state.lock();
        if let Some(existing) = state.myth_tables.get(&id).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        state.myth_tables.insert(id, Arc::downgrade(&table));
        Ok(table)
    }

    async fn load_codebook_q16_table(
        &self,
        id: GaussianSharedTableId,
    ) -> Result<Arc<GaussianCodebookQ16Table>> {
        if let Some(table) = self
            .state
            .lock()
            .codebook_q16_tables
            .get(&id)
            .and_then(|catalog| {
                catalog
                    .runtime
                    .upgrade()
                    .map(|runtime| GaussianCodebookQ16Table { runtime })
            })
        {
            return Ok(Arc::new(table));
        }
        let descriptor = self
            .manifest
            .shared_table(id)
            .ok_or_else(|| invalid_mgs(format!("shared table {} is absent", id.index())))?;
        if descriptor.codec() != GaussianSharedTableCodec::MythCodebookQ16V1 {
            return Err(invalid_mgs(format!(
                "shared table {} is not myth-codebook-q16-v1",
                id.index()
            )));
        }
        let bytes = self
            .transport
            .read_resource(
                &self.manifest,
                descriptor.coefficients(),
                ResourceDecodeContext::CodebookTable {
                    entry_count: descriptor.entry_count(),
                    sh_degree: self.manifest.profile().sh_degree(),
                },
                &self.stats,
            )
            .await?;
        let degree = self.manifest.profile().sh_degree();
        let encoded = parse_gaussian_codebook_q16_table(&bytes, degree, descriptor.entry_count())
            .map_err(|error| {
            invalid_mgs(format!(
                "codebook-q16 table {} failed decode: {error}",
                id.index()
            ))
        })?;

        let scale_codebook = (u8::MIN..=u8::MAX)
            .map(|index| encoded.scale_codebook_value(index))
            .collect::<Vec<_>>();
        let sh0_codebook = (u8::MIN..=u8::MAX)
            .map(|index| encoded.sh0_codebook_value(index))
            .collect::<Vec<_>>();
        let sh_n_codebook = if degree == 0 {
            Vec::new()
        } else {
            (u8::MIN..=u8::MAX)
                .map(|index| {
                    encoded
                        .sh_n_codebook_value(index)
                        .expect("nonzero-degree codebook-q16 table has an SHN codebook")
                })
                .collect()
        };
        let ac_count = (usize::from(degree) + 1).pow(2) - 1;
        let centroid_count = usize::try_from(descriptor.entry_count())
            .ok()
            .and_then(|count| count.checked_mul(ac_count))
            .ok_or_else(|| invalid_mgs("codebook-q16 centroid count overflowed usize"))?;
        let mut sh_centroids = Vec::new();
        sh_centroids
            .try_reserve_exact(centroid_count)
            .map_err(|error| {
                invalid_mgs(format!(
                    "codebook-q16 table {} centroid allocation failed: {error}",
                    id.index()
                ))
            })?;
        for label in 0..descriptor.entry_count() {
            for coefficient in 0..ac_count {
                let rgb = encoded
                    .centroid_rgb(
                        label,
                        u8::try_from(coefficient).expect("degree-3 AC coefficient index fits u8"),
                    )
                    .expect("validated codebook-q16 table centroid remains addressable");
                sh_centroids.push(u32::from_le_bytes([rgb[0], rgb[1], rgb[2], 0]));
            }
        }

        let runtime = Arc::new(
            GaussianCodebookQ16Tables::new(
                scale_codebook,
                sh0_codebook,
                sh_n_codebook,
                sh_centroids,
                u32::from(degree),
                descriptor.entry_count(),
            )
            .map_err(|error| {
                invalid_mgs(format!(
                    "codebook-q16 table {} runtime representation: {error}",
                    id.index()
                ))
            })?,
        );

        let mut state = self.state.lock();
        if let Some(existing) = state.codebook_q16_tables.get(&id).and_then(|catalog| {
            catalog
                .runtime
                .upgrade()
                .map(|runtime| GaussianCodebookQ16Table { runtime })
        }) {
            return Ok(Arc::new(existing));
        }
        state.codebook_q16_tables.insert(
            id,
            GaussianCodebookQ16TableCatalogEntry {
                runtime: Arc::downgrade(&runtime),
            },
        );
        Ok(Arc::new(GaussianCodebookQ16Table { runtime }))
    }

    fn runtime_contract(&self) -> Result<(GaussianSourceBasis, GaussianAssetSettings)> {
        let profile = self.manifest.profile();
        let source_basis = GaussianSourceBasis::try_from_signed_axes(profile.source_basis())
            .map_err(|error| invalid_mgs(format!("MGS source basis: {error}")))?;
        let appearance_encoding = match profile.appearance_encoding() {
            GaussianStreamAppearanceEncoding::Gamma22 => GaussianAppearanceEncoding::Gamma22,
            GaussianStreamAppearanceEncoding::Linear => GaussianAppearanceEncoding::Linear,
        };
        Ok((
            source_basis,
            GaussianAssetSettings {
                mip_splatting: profile.mip_splatting(),
                kernel_size: profile.kernel_size(),
                appearance_encoding,
            },
        ))
    }

    fn page_is_protected(state: &MgsSourceState, id: GaussianStreamPageId) -> bool {
        state.active_pages.contains(&id) || state.target_pages.contains(&id)
    }

    fn eviction_candidates(&self) -> (u64, Vec<(u64, MgsEvictionCandidate)>) {
        let (decoded_bytes, mut candidates) = {
            let state = self.state.lock();
            let candidates: Vec<(u64, MgsEvictionCandidate)> = state
                .pages
                .iter()
                .filter(|(id, _)| !Self::page_is_protected(&state, **id))
                .map(|(id, page)| (page.last_used, MgsEvictionCandidate::Page(*id)))
                .collect();
            (state.cache_bytes, candidates)
        };
        if let Some(last_used) = self.transport.full_response_eviction_candidate() {
            candidates.push((last_used, MgsEvictionCandidate::PackedFullResponse));
        }
        (
            decoded_bytes.saturating_add(self.transport.resident_bytes()),
            candidates,
        )
    }

    fn evict_cache_entry(&self, candidate: MgsEvictionCandidate) -> Option<u64> {
        match candidate {
            MgsEvictionCandidate::PackedFullResponse => {
                self.transport.evict_full_response(&self.stats)
            }
            MgsEvictionCandidate::Page(id) => self.evict_page(id),
        }
    }

    fn evict_page(&self, id: GaussianStreamPageId) -> Option<u64> {
        let mut state = self.state.lock();
        if Self::page_is_protected(&state, id) {
            return None;
        }
        let page = state.pages.remove(&id)?;
        let mut freed = page.unique_bytes;
        state.cache_bytes = state.cache_bytes.saturating_sub(page.unique_bytes);
        let remove_table = {
            let table = state
                .resident_tables
                .get_mut(&page.table_identity)
                .expect("cached MGS Page must retain its resident table");
            debug_assert_eq!(table.shared_table, page.shared_table);
            debug_assert_eq!(table.bytes, page.table_bytes);
            table.page_references = table
                .page_references
                .checked_sub(1)
                .expect("MGS resident table page-reference count underflowed usize");
            table.page_references == 0
        };
        if remove_table {
            let table = state
                .resident_tables
                .remove(&page.table_identity)
                .expect("zero-reference MGS resident table must remain registered");
            state.cache_bytes = state.cache_bytes.saturating_sub(table.bytes);
            freed = freed.saturating_add(table.bytes);
            self.remove_weak_table_entry(&mut state, &page);
        }
        state.invalidate_structural_snapshot();
        self.stats.evictions.fetch_add(1, Ordering::Relaxed);
        self.stats
            .decoded_cache_bytes
            .store(state.cache_bytes, Ordering::Relaxed);
        Some(freed)
    }

    fn remove_weak_table_entry(&self, state: &mut MgsSourceState, page: &CachedMgsPage) {
        let Some(table) = self.manifest.shared_table(page.shared_table) else {
            debug_assert!(false, "cached MGS Page references an absent shared table");
            return;
        };
        match table.codec() {
            GaussianSharedTableCodec::MythShF16V1 => {
                let remove = state
                    .myth_tables
                    .get(&page.shared_table)
                    .is_some_and(|table| {
                        table.strong_count() <= 1
                            && table
                                .upgrade()
                                .is_some_and(|table| table.identity() == page.table_identity)
                    });
                if remove {
                    state.myth_tables.remove(&page.shared_table);
                }
            }
            GaussianSharedTableCodec::MythCodebookQ16V1 => {
                // Retain the compact catalog entry for the source lifetime.
                // Its Weak targets the runtime table held by exported pages,
                // so reload can preserve that table's renderer identity even
                // after the decoded page cache releases its private wrapper.
            }
        }
    }

    fn enforce_transport_policy(&self) -> u64 {
        self.transport.enforce_full_response_policy(&self.stats)
    }

    fn snapshot(&self, handle: GaussianAssetHandle) -> MythGaussianStreamSnapshot {
        let mut state = self.state.lock();
        let queued_demands = u32::from(state.pending.is_some());
        let target_page_count =
            u32::try_from(state.target_pages.len()).expect("MGS target page count exceeds u32");
        let target_cpu_ready = state.target_epoch.is_some()
            && state
                .target_pages
                .iter()
                .all(|page| state.pages.contains_key(page));
        let source_identity = state
            .published_source_identity
            .expect("published MGS snapshot must retain its source identity");
        let target_token = target_cpu_ready.then(|| MythGaussianStreamTargetToken {
            handle,
            source_identity,
            generation: state
                .target_generation
                .expect("CPU-ready MGS target must have a stable generation"),
        });
        let has_pending_work =
            state.worker_running || queued_demands != 0 || state.target_epoch.is_some();
        let work = MythGaussianStreamWorkState {
            latest_requested_epoch: state.latest_requested_epoch,
            active_generation: state.active_generation,
            queued_demands,
            target_epoch: state.target_epoch,
            target_generation: state.target_generation,
            target_page_count,
            target_cpu_ready,
            has_pending_work,
            settled: !has_pending_work && state.demand_epoch == state.latest_requested_epoch,
        };
        let target_adaptive = state
            .target_requested
            .as_ref()
            .map(|requested| {
                requested
                    .iter()
                    .map(|(region, representation)| (*region, *representation))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
            .into();
        let mut target_pages = state.target_pages.iter().copied().collect::<Vec<_>>();
        target_pages.sort_unstable();
        let target_pages = target_pages.into();
        if state
            .cached_structural_snapshot
            .as_ref()
            .is_none_or(|snapshot| snapshot.cache_revision != state.cache_revision)
        {
            let active_adaptive = state
                .active_adaptive
                .iter()
                .map(|(region, representation)| (*region, *representation))
                .collect::<Vec<_>>()
                .into();
            let mut pages = state
                .pages
                .values()
                .map(|page| page.snapshot.clone())
                .collect::<Vec<_>>();
            pages.sort_unstable_by_key(MythGaussianStreamPageSnapshot::id);
            let ready_pages = pages
                .iter()
                .map(MythGaussianStreamPageSnapshot::id)
                .collect::<Vec<_>>()
                .into();
            state.cached_structural_snapshot = Some(CachedMgsStructuralSnapshot {
                cache_revision: state.cache_revision,
                active_adaptive,
                ready_pages,
                pages: pages.into(),
            });
        }
        let structural = state
            .cached_structural_snapshot
            .as_ref()
            .expect("MGS structural snapshot cache must be initialized");
        let active_adaptive = Arc::clone(&structural.active_adaptive);
        let ready_pages = Arc::clone(&structural.ready_pages);
        let pages = Arc::clone(&structural.pages);
        MythGaussianStreamSnapshot {
            manifest: Arc::clone(&self.manifest),
            transport: self.transport.kind(),
            source_identity,
            demand_epoch: state.demand_epoch,
            cache_revision: state.cache_revision,
            always_resident: Arc::clone(&self.always_resident),
            active_adaptive,
            target_adaptive,
            target_pages,
            target_token,
            ready_pages,
            pages,
            work,
            stats: self.stats.snapshot(),
        }
    }
}

fn next_access_tick(clock: &AtomicU64) -> u64 {
    clock
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |tick| {
            tick.checked_add(1)
        })
        .expect("MGS cache access clock exhausted")
}

/// Runtime registry keyed by the same public handle rendered by the engine.
pub(crate) struct MythGaussianStreamManager {
    sources: RwLock<HashMap<GaussianAssetHandle, Arc<MgsSource>>>,
    policy: Arc<RwLock<MythGaussianStreamCachePolicy>>,
    access_clock: Arc<AtomicU64>,
    demand_clock: AtomicU64,
    observed_storage_epoch: AtomicU64,
}

impl Default for MythGaussianStreamManager {
    fn default() -> Self {
        Self {
            sources: RwLock::new(HashMap::new()),
            policy: Arc::new(RwLock::new(MythGaussianStreamCachePolicy::default())),
            access_clock: Arc::new(AtomicU64::new(0)),
            demand_clock: AtomicU64::new(0),
            observed_storage_epoch: AtomicU64::new(u64::MAX),
        }
    }
}

impl MythGaussianStreamManager {
    pub(crate) async fn open_and_bootstrap_constrained(
        &self,
        reader: AssetReaderVariant,
        filename: String,
        expected_root_sha256: Option<&str>,
        expected_complete_length: Option<u64>,
    ) -> Result<(Arc<MgsSource>, GaussianAsset)> {
        let source = MgsSource::open(
            reader,
            filename,
            expected_root_sha256,
            expected_complete_length,
            Arc::clone(&self.access_clock),
            Arc::clone(&self.policy),
        )
        .await?;
        let bootstrap = source.bootstrap().await?;
        self.enforce_cache_budget();
        Ok((source, bootstrap))
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn insert(&self, handle: GaussianAssetHandle, source: Arc<MgsSource>) {
        source.publication_pending.store(false, Ordering::Release);
        self.sources.write().insert(handle, source);
        self.enforce_cache_budget();
    }

    /// Registers a source before its top-level render asset is published.
    ///
    /// Pruning treats the source as protected until
    /// [`Self::complete_publication`] establishes the storage identity.
    pub(crate) fn insert_provisional(&self, handle: GaussianAssetHandle, source: Arc<MgsSource>) {
        source.publication_pending.store(true, Ordering::Release);
        self.sources.write().insert(handle, source);
        self.enforce_cache_budget();
    }

    /// Removes exactly the unpublished source installed by one stale owner.
    ///
    /// Pointer identity prevents an old settlement from erasing a newer
    /// source even if an external caller has manipulated the public handle
    /// storage while bootstrap was in flight.
    pub(crate) fn discard_provisional(
        &self,
        handle: GaussianAssetHandle,
        expected: &Arc<MgsSource>,
    ) -> bool {
        let mut sources = self.sources.write();
        let matches = sources.get(&handle).is_some_and(|current| {
            current.publication_pending.load(Ordering::Acquire) && Arc::ptr_eq(current, expected)
        });
        if matches {
            sources.remove(&handle);
        }
        matches
    }

    pub(crate) fn complete_publication(
        &self,
        handle: GaussianAssetHandle,
        storage: &AssetStorage<GaussianAssetHandle, GaussianAsset>,
    ) -> bool {
        let Some(source) = self.sources.read().get(&handle).cloned() else {
            return false;
        };
        source.publication_pending.store(false, Ordering::Release);
        let expected_identity = source.state.lock().published_source_identity;
        let published = expected_identity.is_some_and(|expected| {
            storage
                .get(handle)
                .is_some_and(|asset| asset.source_identity() == expected)
        });
        if published {
            return true;
        }

        // Do not rely on the epoch-gated pruning fast path here. A concurrent
        // remover may already have advanced an epoch that pruning observed
        // while this source was still provisional, and clearing the flag does
        // not itself mutate AssetStorage.
        let mut sources = self.sources.write();
        if sources
            .get(&handle)
            .is_some_and(|current| Arc::ptr_eq(current, &source))
        {
            sources.remove(&handle);
        }
        false
    }

    pub(crate) fn snapshot(
        &self,
        handle: GaussianAssetHandle,
    ) -> Option<MythGaussianStreamSnapshot> {
        let source = self.sources.read().get(&handle).cloned()?;
        Some(source.snapshot(handle))
    }

    pub(crate) async fn submit_demands(
        &self,
        handle: GaussianAssetHandle,
        epoch: u64,
        demands: &[MgsRegionDemand],
    ) -> Result<bool> {
        let source = self.sources.read().get(&handle).cloned().ok_or_else(|| {
            invalid_mgs("Gaussian handle is not backed by a Myth Gaussian Stream")
        })?;
        self.observe_demand_epoch(epoch);
        let accepted = source.submit_demands(epoch, demands).await?;
        self.enforce_cache_budget();
        Ok(accepted)
    }

    pub(crate) fn commit_target(&self, token: MythGaussianStreamTargetToken) -> Result<bool> {
        let source = self
            .sources
            .read()
            .get(&token.handle)
            .cloned()
            .ok_or_else(|| {
                invalid_mgs("Gaussian handle is not backed by a Myth Gaussian Stream")
            })?;
        let committed = source.commit_target(token.source_identity, token.generation);
        if committed {
            self.enforce_cache_budget();
        }
        Ok(committed)
    }

    pub(crate) fn queue_demands(
        &self,
        handle: GaussianAssetHandle,
        epoch: u64,
        demands: &[MgsRegionDemand],
    ) -> Result<MgsQueueOutcome> {
        let source = self.sources.read().get(&handle).cloned().ok_or_else(|| {
            invalid_mgs("Gaussian handle is not backed by a Myth Gaussian Stream")
        })?;
        self.observe_demand_epoch(epoch);
        let outcome = source.queue_demands(epoch, demands)?;
        if outcome.released_protection {
            self.enforce_cache_budget();
        }
        Ok(outcome)
    }

    pub(crate) fn queue_demands_next(
        &self,
        handle: GaussianAssetHandle,
        demands: &[MgsRegionDemand],
    ) -> Result<(u64, MgsQueueOutcome)> {
        let source = self.sources.read().get(&handle).cloned().ok_or_else(|| {
            invalid_mgs("Gaussian handle is not backed by a Myth Gaussian Stream")
        })?;
        loop {
            let epoch = self.next_demand_epoch()?;
            let outcome = source.queue_demands(epoch, demands)?;
            if outcome.accepted {
                if outcome.released_protection {
                    self.enforce_cache_budget();
                }
                return Ok((epoch, outcome));
            }
        }
    }

    pub(crate) async fn run_queued_demands(&self, handle: GaussianAssetHandle) {
        let Some(source) = self.sources.read().get(&handle).cloned() else {
            return;
        };
        while let Some(pending) = source.take_pending_or_stop() {
            if let Err(error) = source
                .activate_registered_demand(pending.epoch, pending.requested)
                .await
            {
                log::error!(
                    "Myth Gaussian Stream demand epoch {} failed: {error}",
                    pending.epoch
                );
            }
        }
        self.enforce_cache_budget();
    }

    fn observe_demand_epoch(&self, epoch: u64) {
        self.demand_clock.fetch_max(epoch, Ordering::Relaxed);
    }

    fn next_demand_epoch(&self) -> Result<u64> {
        self.demand_clock
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |epoch| {
                epoch.checked_add(1)
            })
            .map(|epoch| epoch + 1)
            .map_err(|_| invalid_mgs("Myth Gaussian Stream demand epoch clock exhausted"))
    }

    pub(crate) fn policy(&self) -> MythGaussianStreamCachePolicy {
        *self.policy.read()
    }

    pub(crate) fn set_policy(&self, policy: MythGaussianStreamCachePolicy) {
        *self.policy.write() = policy;
        for source in self.sources.read().values() {
            source.enforce_transport_policy();
        }
        self.enforce_cache_budget();
    }

    pub(crate) fn handle_memory_pressure(&self) -> (u64, u64) {
        self.enforce_cache_budget_to(0)
    }

    fn enforce_cache_budget(&self) -> (u64, u64) {
        self.enforce_cache_budget_to(self.policy.read().cpu_cache_budget_bytes)
    }

    fn enforce_cache_budget_to(&self, budget: u64) -> (u64, u64) {
        let sources = self.sources.read().values().cloned().collect::<Vec<_>>();
        let mut cache_bytes = 0_u64;
        let mut candidates = Vec::new();
        for source in sources {
            let (source_bytes, source_candidates) = source.eviction_candidates();
            cache_bytes = cache_bytes.saturating_add(source_bytes);
            candidates.extend(
                source_candidates
                    .into_iter()
                    .map(|(last_used, candidate)| (last_used, Arc::clone(&source), candidate)),
            );
        }
        if cache_bytes <= budget {
            return (0, 0);
        }

        candidates.sort_unstable_by_key(|(last_used, _, candidate)| (*last_used, *candidate));
        let mut evictions = 0_u64;
        let mut evicted_bytes = 0_u64;
        for (_, source, candidate) in candidates {
            if cache_bytes <= budget {
                break;
            }
            let Some(freed) = source.evict_cache_entry(candidate) else {
                continue;
            };
            cache_bytes = cache_bytes.saturating_sub(freed);
            evicted_bytes = evicted_bytes.saturating_add(freed);
            evictions = evictions.saturating_add(1);
        }
        (evictions, evicted_bytes)
    }

    pub(crate) fn prune_sources(
        &self,
        storage: &AssetStorage<GaussianAssetHandle, GaussianAsset>,
    ) -> usize {
        let storage_epoch = storage.global_version();
        if self
            .observed_storage_epoch
            .swap(storage_epoch, Ordering::AcqRel)
            == storage_epoch
        {
            return 0;
        }
        let candidates = self
            .sources
            .read()
            .iter()
            .map(|(handle, source)| (*handle, Arc::clone(source)))
            .collect::<Vec<_>>();
        let mut removed = 0;
        for (handle, source) in candidates {
            if source.publication_pending.load(Ordering::Acquire) {
                continue;
            }
            let expected = source.state.lock().published_source_identity;
            let keep = expected.is_some_and(|expected| {
                storage
                    .get(handle)
                    .is_some_and(|asset| asset.source_identity() == expected)
            });
            if keep {
                continue;
            }
            let mut sources = self.sources.write();
            if !source.publication_pending.load(Ordering::Acquire)
                && sources
                    .get(&handle)
                    .is_some_and(|current| Arc::ptr_eq(current, &source))
            {
                sources.remove(&handle);
                removed += 1;
            }
        }
        removed
    }
}

async fn open_packed(
    reader: AssetReaderVariant,
    filename: String,
    expected_root_sha256: Option<&str>,
    expected_complete_length: Option<u64>,
    policy: Arc<RwLock<MythGaussianStreamCachePolicy>>,
    access_clock: Arc<AtomicU64>,
    stats: &Arc<MgsStatsCounters>,
) -> Result<(GaussianStream, MgsTransport)> {
    validate_digest_constraint(expected_root_sha256)?;
    let complete = Mutex::new(None);
    let header_range = 0..GAUSSIAN_STREAM_PACKED_HEADER_BYTES as u64;
    let header_bytes = read_packed_range(
        &reader,
        &filename,
        header_range,
        None,
        &complete,
        &policy,
        &access_clock,
        stats,
    )
    .await?;
    let header = parse_gaussian_stream_packed_header(&header_bytes)
        .map_err(|error| invalid_mgs(format!("invalid packed MGS header: {error}")))?;
    if let Some(expected) = expected_complete_length
        && header.file_length() != expected
    {
        return Err(invalid_mgs(format!(
            "packed MGS header declares {} bytes; constrained source declares {expected}",
            header.file_length()
        )));
    }
    let actual_length = complete
        .lock()
        .as_ref()
        .map_or(header.file_length(), |cached| cached.bytes.len() as u64);
    if actual_length != header.file_length() {
        return Err(invalid_mgs(format!(
            "packed MGS header declares {} bytes; transport reports {actual_length}",
            header.file_length()
        )));
    }
    let manifest_bytes = read_packed_range(
        &reader,
        &filename,
        header.manifest_range(),
        Some(header.file_length()),
        &complete,
        &policy,
        &access_clock,
        stats,
    )
    .await?;
    let binding_bytes = read_packed_range(
        &reader,
        &filename,
        header.binding_table_range(),
        Some(header.file_length()),
        &complete,
        &policy,
        &access_clock,
        stats,
    )
    .await?;
    if let Some(expected) = expected_root_sha256 {
        let mut digest = Sha256::new();
        digest.update(&header_bytes);
        digest.update(&manifest_bytes);
        digest.update(&binding_bytes);
        let actual = format!("{:x}", digest.finalize());
        if actual != expected {
            stats.hash_failures.fetch_add(1, Ordering::Relaxed);
            return Err(invalid_mgs("packed MGS metadata-index SHA-256 mismatch"));
        }
    }
    let (manifest, layout) = parse_gaussian_stream_packed_index(
        &header_bytes,
        &manifest_bytes,
        &binding_bytes,
        header.file_length(),
    )
    .map_err(|error| invalid_mgs(format!("invalid packed MGS index: {error}")))?;
    let metadata_bytes = [
        header_bytes.len(),
        manifest_bytes.len(),
        binding_bytes.len(),
    ]
    .into_iter()
    .try_fold(0_u64, |total, length| {
        let length = u64::try_from(length)
            .map_err(|_| invalid_mgs("packed MGS metadata length does not fit u64"))?;
        total
            .checked_add(length)
            .ok_or_else(|| invalid_mgs("packed MGS metadata charge overflowed u64"))
    })?;
    stats
        .packed_metadata_bytes
        .store(metadata_bytes, Ordering::Relaxed);
    Ok((
        manifest,
        MgsTransport::Packed {
            reader,
            filename,
            layout,
            metadata_bytes,
            complete,
            policy,
            access_clock,
        },
    ))
}

async fn read_packed_range(
    reader: &AssetReaderVariant,
    filename: &str,
    range: Range<u64>,
    expected_complete_length: Option<u64>,
    complete: &Mutex<Option<CachedPackedFullResponse>>,
    policy: &RwLock<MythGaussianStreamCachePolicy>,
    access_clock: &AtomicU64,
    stats: &MgsStatsCounters,
) -> Result<Vec<u8>> {
    {
        let full_response_policy = policy.read().packed_full_response_policy;
        let mut complete = complete.lock();
        if complete.as_ref().is_some_and(|cached| {
            !full_response_policy_accepts(full_response_policy, cached.bytes.len())
        }) {
            complete.take();
            stats.full_response_cache_bytes.store(0, Ordering::Relaxed);
            stats
                .full_response_evictions
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(cached) = complete.as_mut() {
            cached.last_used = next_access_tick(access_clock);
            return slice_complete_response(&cached.bytes, range);
        }
    }
    let byte_range = AssetByteRange::new(
        range.start,
        range
            .end
            .checked_sub(range.start)
            .ok_or_else(|| invalid_mgs("packed MGS range is reversed"))?,
    )?;
    stats.range_requests.fetch_add(1, Ordering::Relaxed);
    let full_response_policy = policy.read().packed_full_response_policy;
    let read = {
        let _fetch_time = MgsWallTimeObservation::begin(&stats.range_fetch_wall_time_ns);
        reader
            .read_bytes_range(filename, byte_range, full_response_policy)
            .await
    };
    let read = match read {
        Ok(read) => read,
        Err(error) => {
            stats.range_failures.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
    };
    if let Some(expected) = expected_complete_length
        && read.complete_length() != expected
    {
        stats.range_failures.fetch_add(1, Ordering::Relaxed);
        return Err(invalid_mgs(format!(
            "packed MGS transport reports {} bytes; header declares {expected}",
            read.complete_length()
        )));
    }
    if read.used_full_response() {
        stats
            .full_response_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        let bytes: Arc<[u8]> = read.into_bytes().into();
        let full_response_policy = policy.read();
        if !full_response_policy_accepts(
            full_response_policy.packed_full_response_policy,
            bytes.len(),
        ) {
            stats.range_failures.fetch_add(1, Ordering::Relaxed);
            return Err(invalid_mgs(
                "packed MGS complete response is no longer permitted by runtime policy",
            ));
        }
        let mut complete = complete.lock();
        if let Some(cached) = complete.as_mut() {
            cached.last_used = next_access_tick(access_clock);
            slice_complete_response(&cached.bytes, range)
        } else {
            let selected = slice_complete_response(&bytes, range)?;
            let resident_bytes = u64::try_from(bytes.len())
                .map_err(|_| invalid_mgs("packed MGS complete response length does not fit u64"))?;
            stats
                .full_response_cache_bytes
                .store(resident_bytes, Ordering::Relaxed);
            *complete = Some(CachedPackedFullResponse {
                bytes,
                last_used: next_access_tick(access_clock),
            });
            Ok(selected)
        }
    } else {
        let bytes = read.into_bytes();
        let expected = usize::try_from(byte_range.length().get())
            .map_err(|_| invalid_mgs("packed MGS range length does not fit usize"))?;
        if bytes.len() != expected {
            stats.range_failures.fetch_add(1, Ordering::Relaxed);
            return Err(invalid_mgs(format!(
                "packed MGS range returned {} bytes; expected {expected}",
                bytes.len()
            )));
        }
        Ok(bytes)
    }
}

fn full_response_policy_accepts(policy: AssetFullResponsePolicy, complete_length: usize) -> bool {
    let Ok(complete_length) = u64::try_from(complete_length) else {
        return false;
    };
    match policy {
        AssetFullResponsePolicy::Reject => false,
        AssetFullResponsePolicy::AcceptBounded { max_bytes } => complete_length <= max_bytes.get(),
    }
}

fn slice_complete_response(bytes: &[u8], range: Range<u64>) -> Result<Vec<u8>> {
    let start = usize::try_from(range.start)
        .map_err(|_| invalid_mgs("packed MGS range start does not fit usize"))?;
    let end = usize::try_from(range.end)
        .map_err(|_| invalid_mgs("packed MGS range end does not fit usize"))?;
    bytes
        .get(start..end)
        .map(ToOwned::to_owned)
        .ok_or_else(|| invalid_mgs("packed MGS range exceeds bounded full response"))
}

fn splat_bounds(splats: &[GaussianPackedV1Splat]) -> Result<(Vec3, Vec3)> {
    let mut minimum = Vec3::splat(f32::INFINITY);
    let mut maximum = Vec3::splat(f32::NEG_INFINITY);
    for splat in splats {
        let position = Vec3::from_array(splat.position());
        if !position.is_finite() {
            return Err(invalid_mgs("MGS geometry contains a non-finite position"));
        }
        minimum = minimum.min(position);
        maximum = maximum.max(position);
    }
    if splats.is_empty() {
        return Err(invalid_mgs("MGS page/span must contain at least one splat"));
    }
    Ok((minimum, maximum))
}

fn position_bounds(positions: &[[f32; 3]]) -> Result<(Vec3, Vec3)> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for position in positions {
        let position = Vec3::from_array(*position);
        if !position.is_finite() {
            return Err(invalid_mgs(
                "codebook-q16 page contains a non-finite position",
            ));
        }
        min = min.min(position);
        max = max.max(position);
    }
    if !min.is_finite() || !max.is_finite() {
        return Err(invalid_mgs("codebook-q16 page bounds are not finite"));
    }
    Ok((min, max))
}

fn validate_digest_constraint(expected: Option<&str>) -> Result<()> {
    if expected.is_some_and(|digest| {
        digest.len() != 64
            || !digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    }) {
        return Err(invalid_mgs(
            "MGS root SHA-256 constraint must contain 64 lowercase hexadecimal digits",
        ));
    }
    Ok(())
}

fn validate_root_bytes(
    bytes: &[u8],
    expected_sha256: Option<&str>,
    expected_length: Option<u64>,
    description: &str,
    stats: &MgsStatsCounters,
) -> Result<()> {
    validate_digest_constraint(expected_sha256)?;
    let actual_length = u64::try_from(bytes.len())
        .map_err(|_| invalid_mgs(format!("{description} length does not fit u64")))?;
    if let Some(expected) = expected_length
        && actual_length != expected
    {
        return Err(invalid_mgs(format!(
            "{description} has {actual_length} bytes; constrained source declares {expected}",
        )));
    }
    if let Some(expected) = expected_sha256 {
        let actual = format!("{:x}", Sha256::digest(bytes));
        if actual != expected {
            stats.hash_failures.fetch_add(1, Ordering::Relaxed);
            return Err(invalid_mgs(format!("{description} SHA-256 mismatch")));
        }
    }
    Ok(())
}

fn invalid_mgs(message: impl Into<String>) -> Error {
    Error::Asset(AssetError::InvalidData(message.into()))
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use myth_gaussian::stream::codebook_q16::{
        GaussianCodebookQ16Record, encode_gaussian_codebook_q16_page,
        parse_gaussian_codebook_q16_table,
    };
    use myth_gaussian::stream::codebook_q16_page_rans::encode_gaussian_codebook_q16_page_rans_v1;
    use wasm_bindgen_test::wasm_bindgen_test;

    const SH_F16_ZSTD: &[u8] =
        include_bytes!("../../../tests/fixtures/mgs-1.0-fc/loose/resources/100-runtime-sh-f16.zst");
    const CODEBOOK_Q16_TABLE_RANS: &[u8] = include_bytes!(
        "../../../tests/fixtures/mgs-1.0-fc/loose/resources/110-codebook-q16-table.rans"
    );

    #[wasm_bindgen_test]
    fn mgs_fc_shared_table_resources_decode_in_node_wasm() {
        let decoded_sh = decode_zstd_frame_v1(SH_F16_ZSTD, 72, GaussianStreamResourceId::new(3))
            .expect("the FC SH table must decode through the runtime WASM path");
        let expected_f16 = [
            [0x3000_u16, 0x3400, 0x3800, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0x3a00_u16, 0x3800, 0x3400, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0xb000_u16, 0, 0x3000, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ]
        .into_iter()
        .flatten()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
        assert_eq!(decoded_sh, expected_f16);

        let decoded_codebook = decode_codebook_q16_table_rans_v1(
            CODEBOOK_Q16_TABLE_RANS,
            5_376,
            256,
            1,
            GaussianStreamResourceId::new(4),
        )
        .expect("the FC codebook table must decode through the runtime WASM path");
        let parsed = parse_gaussian_codebook_q16_table(&decoded_codebook, 1, 256)
            .expect("decoded FC codebook bytes must remain schema-valid");
        assert_eq!(
            parsed.scale_codebook_value(0).to_bits(),
            (-std::f32::consts::LN_10).to_bits()
        );
        assert_eq!(parsed.palette_count(), 256);
    }

    #[wasm_bindgen_test]
    fn codebook_q16_page_rans_resource_decodes_in_node_wasm() {
        let records = (0..257_u16)
            .map(|index| {
                GaussianCodebookQ16Record::new(
                    [index.wrapping_mul(251), index.wrapping_mul(509), index],
                    [index as u8, 127, 255 - index as u8],
                    [1, 128, 254],
                    (index & 3) as u8,
                    [index as u8, 128, 255 - index as u8],
                    index as u8,
                    Some(index.wrapping_mul(17)),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let canonical =
            encode_gaussian_codebook_q16_page(3, [-2.0, -3.0, -4.0], [2.0, 3.0, 4.0], &records)
                .unwrap();
        let entry_count = 4_353;
        let encoded = encode_gaussian_codebook_q16_page_rans_v1(
            &canonical,
            records.len() as u32,
            3,
            entry_count,
        )
        .unwrap();
        let decoded = decode_codebook_q16_page_rans_v1(
            &encoded,
            canonical.len() as u64,
            records.len() as u32,
            3,
            entry_count,
            GaussianStreamResourceId::new(6),
        )
        .unwrap();
        assert_eq!(decoded, canonical);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::fs;
    use std::num::NonZeroU64;
    use std::path::{Path, PathBuf};

    use myth_gaussian::stream::block_q16::{
        GaussianBlockPositionQ16Record, encode_gaussian_block_position_q16_page,
    };
    use myth_gaussian::stream::codebook_q16::{
        GaussianCodebookQ16Record, decode_gaussian_codebook_q16_position_component,
        encode_gaussian_codebook_q16_page, encode_gaussian_codebook_q16_table,
    };
    use myth_gaussian::stream::codebook_q16_page_rans::encode_gaussian_codebook_q16_page_rans_v1;
    use myth_gaussian::stream::codebook_q16_table_rans::encode_gaussian_codebook_q16_table_rans_v1;
    use myth_gaussian::stream::packed::GaussianStreamPackedLayout;
    use myth_gaussian::stream::{
        GaussianRegion, GaussianRepresentation, GaussianSharedTable, GaussianSpatialIndex,
        GaussianSpatialNode, GaussianSpatialNodeId, GaussianStreamBounds, GaussianStreamPage,
        GaussianStreamProfile, GaussianStreamResource, GaussianStreamSpan, GaussianStreamSpanId,
    };
    use uuid::Uuid;

    struct Fixture {
        stream: GaussianStream,
        resources: Vec<Vec<u8>>,
    }

    fn geometry(position: [f32; 3]) -> Vec<u8> {
        let splat = GaussianPackedV1Splat::try_from_components(
            position,
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.1, 0.1],
            1.0,
        )
        .unwrap();
        splat.words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    fn digest(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn codebook_q16_page_fixture(degree: u8) -> Vec<u8> {
        let records = (0..5_u16)
            .map(|index| {
                GaussianCodebookQ16Record::new(
                    [index * 17, 65_535 - index, index * 1_003],
                    [index as u8, 255 - index as u8, 41],
                    [17, index as u8, 230],
                    (index % 4) as u8,
                    [3, 127, index as u8],
                    if index == 4 { 255 } else { (index * 63) as u8 },
                    (degree != 0).then_some(index * 9_001),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        encode_gaussian_codebook_q16_page(degree, [-1.0, -0.5, 0.0], [0.25, 1.0, 2.0], &records)
            .unwrap()
    }

    fn codebook_q16_table_fixture() -> Vec<u8> {
        let scale_codebook = [0.0_f32; 256];
        let sh0_codebook = [0.25_f32; 256];
        let sh_n_codebook = [-0.5_f32; 256];
        let mut centroid_rgb = vec![
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12],
            [13, 14, 15],
            [16, 17, 18],
        ];
        centroid_rgb.resize(256 * 3, [16, 17, 18]);
        encode_gaussian_codebook_q16_table(
            1,
            256,
            &scale_codebook,
            &sh0_codebook,
            Some(&sh_n_codebook),
            &centroid_rgb,
        )
        .unwrap()
    }

    #[test]
    fn codebook_q16_table_rans_runtime_restores_canonical_tables_exactly() {
        let canonical = codebook_q16_table_fixture();
        let encoded = encode_gaussian_codebook_q16_table_rans_v1(&canonical, 256, 1).unwrap();
        let decoded = decode_codebook_q16_table_rans_v1(
            &encoded,
            canonical.len() as u64,
            256,
            1,
            GaussianStreamResourceId::new(8),
        )
        .unwrap();
        assert_eq!(decoded, canonical);
        assert!(
            decode_codebook_q16_table_rans_v1(
                &encoded,
                canonical.len() as u64,
                255,
                1,
                GaussianStreamResourceId::new(8),
            )
            .is_err()
        );
        assert!(
            decode_codebook_q16_table_rans_v1(
                &encoded,
                canonical.len() as u64 + 1,
                256,
                1,
                GaussianStreamResourceId::new(8),
            )
            .is_err()
        );
    }

    #[test]
    fn codebook_q16_page_rans_runtime_restores_canonical_pages_exactly() {
        for degree in [0, 3] {
            let canonical = codebook_q16_page_fixture(degree);
            let entry_count = if degree == 0 { 0 } else { 36_005 };
            let encoded =
                encode_gaussian_codebook_q16_page_rans_v1(&canonical, 5, degree, entry_count)
                    .unwrap();
            let decoded = decode_codebook_q16_page_rans_v1(
                &encoded,
                canonical.len() as u64,
                5,
                degree,
                entry_count,
                GaussianStreamResourceId::new(10),
            )
            .unwrap();
            assert_eq!(decoded, canonical);
            assert!(
                decode_codebook_q16_page_rans_v1(
                    &encoded,
                    canonical.len() as u64,
                    4,
                    degree,
                    entry_count,
                    GaussianStreamResourceId::new(10),
                )
                .is_err()
            );
            assert!(
                decode_codebook_q16_page_rans_v1(
                    &encoded,
                    canonical.len() as u64 + 1,
                    5,
                    degree,
                    entry_count,
                    GaussianStreamResourceId::new(10),
                )
                .is_err()
            );
            if degree != 0 {
                assert!(
                    decode_codebook_q16_page_rans_v1(
                        &encoded,
                        canonical.len() as u64,
                        5,
                        degree,
                        entry_count - 1,
                        GaussianStreamResourceId::new(10),
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn specialized_resource_encodings_require_their_semantic_context() {
        let id = GaussianStreamResourceId::new(9);
        let generic = ResourceDecodeContext::Generic;
        let page = ResourceDecodeContext::CodebookPage {
            splat_count: 64,
            sh_degree: 1,
            entry_count: 2,
        };
        let table = ResourceDecodeContext::CodebookTable {
            entry_count: 2,
            sh_degree: 1,
        };

        for encoding in [
            GaussianStreamResourceEncoding::Identity,
            GaussianStreamResourceEncoding::ZstdFrameV1,
        ] {
            for context in [generic, page, table] {
                validate_resource_decode_context(encoding, context, id).unwrap();
            }
        }

        validate_resource_decode_context(
            GaussianStreamResourceEncoding::CodebookQ16PageRansV1,
            page,
            id,
        )
        .unwrap();
        assert!(
            validate_resource_decode_context(
                GaussianStreamResourceEncoding::CodebookQ16PageRansV1,
                generic,
                id,
            )
            .is_err()
        );
        assert!(
            validate_resource_decode_context(
                GaussianStreamResourceEncoding::CodebookQ16PageRansV1,
                table,
                id,
            )
            .is_err()
        );
        validate_resource_decode_context(
            GaussianStreamResourceEncoding::CodebookQ16TableRansV1,
            table,
            id,
        )
        .unwrap();
        assert!(
            validate_resource_decode_context(
                GaussianStreamResourceEncoding::CodebookQ16TableRansV1,
                generic,
                id,
            )
            .is_err()
        );
        assert!(
            validate_resource_decode_context(
                GaussianStreamResourceEncoding::CodebookQ16TableRansV1,
                page,
                id,
            )
            .is_err()
        );
    }

    fn adaptive_fixture() -> Fixture {
        let resources = vec![
            geometry([0.0, 0.0, 0.0]),
            vec![0; 8],
            geometry([2.0, 0.0, 0.0]),
            vec![0; 8],
        ];
        let names = [
            "always.geometry.bin",
            "always.sh.bin",
            "adaptive.geometry.bin",
            "adaptive.sh.bin",
        ];
        let catalog = names
            .iter()
            .zip(&resources)
            .map(|(name, bytes)| {
                GaussianStreamResource::new(*name, bytes.len() as u64, digest(bytes)).unwrap()
            })
            .collect();
        let profile = GaussianStreamProfile::new(
            0,
            [1, 2, 3],
            false,
            0.3,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let stream_bounds = GaussianStreamBounds::new([0.0, 0.0, 0.0], [2.0, 0.0, 0.0]).unwrap();
        let always_bounds = GaussianStreamBounds::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
        let adaptive_bounds = GaussianStreamBounds::new([2.0, 0.0, 0.0], [2.0, 0.0, 0.0]).unwrap();
        let stream = GaussianStream::new(
            profile,
            stream_bounds,
            catalog,
            vec![
                GaussianSharedTable::myth_sh_f16_v1(1, GaussianStreamResourceId::new(1)),
                GaussianSharedTable::myth_sh_f16_v1(1, GaussianStreamResourceId::new(3)),
            ],
            vec![
                GaussianStreamPage::myth_packed_v1_direct(
                    1,
                    GaussianStreamResourceId::new(0),
                    GaussianSharedTableId::new(0),
                    0,
                ),
                GaussianStreamPage::myth_packed_v1_direct(
                    1,
                    GaussianStreamResourceId::new(2),
                    GaussianSharedTableId::new(1),
                    0,
                ),
            ],
            vec![
                GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 1),
                GaussianStreamSpan::new(GaussianStreamPageId::new(1), 0, 1),
            ],
            vec![
                GaussianRepresentation::new(
                    0,
                    Some(0.0),
                    always_bounds,
                    1,
                    vec![GaussianStreamSpanId::new(0)],
                ),
                GaussianRepresentation::new(
                    0,
                    Some(0.0),
                    adaptive_bounds,
                    1,
                    vec![GaussianStreamSpanId::new(1)],
                ),
            ],
            vec![
                GaussianRegion::always_resident(always_bounds, GaussianRepresentationId::new(0)),
                GaussianRegion::adaptive(adaptive_bounds, vec![GaussianRepresentationId::new(1)]),
            ],
            GaussianSpatialIndex::new(
                GaussianSpatialNodeId::new(0),
                vec![GaussianSpatialNode::new(
                    adaptive_bounds,
                    vec![GaussianRegionId::new(1)],
                    Vec::new(),
                )],
            ),
        )
        .unwrap();
        Fixture { stream, resources }
    }

    fn block_q16_fixture() -> (Fixture, [GaussianPackedV1Splat; 2]) {
        let q16_splat = GaussianPackedV1Splat::try_from_components(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.2, 0.3],
            0.75,
        )
        .unwrap();
        let packed_splat = GaussianPackedV1Splat::try_from_components(
            [2.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.4, 0.5, 0.6],
            0.5,
        )
        .unwrap();
        let q16_geometry =
            encode_gaussian_block_position_q16_page(&[GaussianBlockPositionQ16Record::new(
                q16_splat.position(),
                [q16_splat.words[3], q16_splat.words[4], q16_splat.words[5]],
            )
            .unwrap()])
            .unwrap()
            .into_bytes();
        let packed_geometry = packed_splat
            .words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let resources = vec![q16_geometry, packed_geometry, vec![0; 16]];
        let names = ["q16.geometry.bin", "packed.geometry.bin", "shared.sh.bin"];
        let catalog = names
            .iter()
            .zip(&resources)
            .map(|(name, bytes)| {
                GaussianStreamResource::new(*name, bytes.len() as u64, digest(bytes)).unwrap()
            })
            .collect();
        let profile = GaussianStreamProfile::new(
            0,
            [1, 2, 3],
            false,
            0.3,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let bounds = GaussianStreamBounds::new([0.0, 0.0, 0.0], [2.0, 0.0, 0.0]).unwrap();
        let stream = GaussianStream::new(
            profile,
            bounds,
            catalog,
            vec![GaussianSharedTable::myth_sh_f16_v1(
                2,
                GaussianStreamResourceId::new(2),
            )],
            vec![
                GaussianStreamPage::myth_block_position_q16_v1_direct(
                    1,
                    GaussianStreamResourceId::new(0),
                    GaussianSharedTableId::new(0),
                    0,
                ),
                GaussianStreamPage::myth_packed_v1_direct(
                    1,
                    GaussianStreamResourceId::new(1),
                    GaussianSharedTableId::new(0),
                    1,
                ),
            ],
            vec![
                GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 1),
                GaussianStreamSpan::new(GaussianStreamPageId::new(1), 0, 1),
            ],
            vec![GaussianRepresentation::new(
                0,
                Some(0.0),
                bounds,
                2,
                vec![GaussianStreamSpanId::new(0), GaussianStreamSpanId::new(1)],
            )],
            vec![GaussianRegion::always_resident(
                bounds,
                GaussianRepresentationId::new(0),
            )],
            GaussianSpatialIndex::empty(),
        )
        .unwrap();
        (Fixture { stream, resources }, [q16_splat, packed_splat])
    }

    struct CodebookQ16Fixture {
        stream: Fixture,
        expected_positions: Vec<Vec<[f32; 3]>>,
        expected_point_streams: Vec<Vec<u32>>,
    }

    fn codebook_q16_fixture() -> CodebookQ16Fixture {
        fn record(
            position: [u16; 3],
            scale: [u8; 3],
            quaternion: [u8; 3],
            selector: u8,
            sh0_opacity: [u8; 4],
            label: u16,
        ) -> GaussianCodebookQ16Record {
            GaussianCodebookQ16Record::new(
                position,
                scale,
                quaternion,
                selector,
                [sh0_opacity[0], sh0_opacity[1], sh0_opacity[2]],
                sh0_opacity[3],
                Some(label),
            )
            .unwrap()
        }

        let position_log_bounds = [
            ([-1.25_f64, -0.5, 0.0], [0.75_f64, 1.5, 2.25]),
            ([-0.25_f64, -0.125, 0.25], [0.5_f64, 0.75, 1.0]),
        ];
        let first_records = [
            record(
                [0, 32_768, u16::MAX],
                [1, 2, 3],
                [120, 128, 136],
                3,
                [7, 8, 9, 10],
                1,
            ),
            record(
                [u16::MAX, 1, 12_345],
                [255, 0, 127],
                [250, 128, 1],
                0,
                [255, 16, 0, 128],
                0,
            ),
            record(
                [31_337, 65_000, 42],
                [8, 9, 10],
                [110, 128, 145],
                2,
                [14, 15, 16, 17],
                1,
            ),
        ];
        let second_record = record(
            [500, 600, 700],
            [20, 21, 22],
            [100, 128, 155],
            1,
            [26, 27, 28, 29],
            0,
        );
        let records = [
            (0..64)
                .map(|index| first_records[index % first_records.len()])
                .collect::<Vec<_>>(),
            vec![second_record; 64],
        ];
        let expected_positions = records
            .iter()
            .zip(position_log_bounds)
            .map(|(page, (position_log_min, position_log_max))| {
                page.iter()
                    .map(|record| {
                        std::array::from_fn(|axis| {
                            let decoded = decode_gaussian_codebook_q16_position_component(
                                position_log_min[axis],
                                position_log_max[axis],
                                record.position_codes()[axis],
                            );
                            myth_gaussian::stream::codebook_q16::canonical_gaussian_codebook_q16_position_f32(decoded)
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let expected_point_streams = records
            .iter()
            .map(|page| {
                page.iter()
                    .flat_map(|record| {
                        let scale = record.scale_codes();
                        let quaternion = record.quaternion_codes();
                        let sh0 = record.sh0_codes();
                        [
                            u32::from_le_bytes([scale[0], scale[1], scale[2], 0]),
                            u32::from_le_bytes([
                                quaternion[0],
                                quaternion[1],
                                quaternion[2],
                                252 + record.quaternion_selector(),
                            ]),
                            u32::from_le_bytes([sh0[0], sh0[1], sh0[2], record.opacity_code()]),
                            u32::from(record.sh_label().unwrap()),
                        ]
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        let mut decoded_resources = records
            .iter()
            .zip(position_log_bounds)
            .map(|(page, (position_log_min, position_log_max))| {
                encode_gaussian_codebook_q16_page(1, position_log_min, position_log_max, page)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        decoded_resources.push(codebook_q16_table_fixture());
        let mut resources = vec![
            zstd::bulk::compress(&decoded_resources[0], 3).unwrap(),
            encode_gaussian_codebook_q16_page_rans_v1(
                &decoded_resources[1],
                records[1].len() as u32,
                1,
                256,
            )
            .unwrap(),
        ];
        resources.push(
            encode_gaussian_codebook_q16_table_rans_v1(&decoded_resources[2], 256, 1).unwrap(),
        );
        let mut catalog = vec![
            GaussianStreamResource::zstd_frame_v1(
                "first.codebook-q16.zst",
                resources[0].len() as u64,
                digest(&resources[0]),
                decoded_resources[0].len() as u64,
            )
            .unwrap(),
            GaussianStreamResource::codebook_q16_page_rans_v1(
                "second.codebook-q16.rans",
                resources[1].len() as u64,
                digest(&resources[1]),
                decoded_resources[1].len() as u64,
            )
            .unwrap(),
        ];
        catalog.push(
            GaussianStreamResource::codebook_q16_table_rans_v1(
                "table.codebook-q16.rans",
                resources[2].len() as u64,
                digest(&resources[2]),
                decoded_resources[2].len() as u64,
            )
            .unwrap(),
        );
        let profile = GaussianStreamProfile::new(
            1,
            [1, 2, 3],
            false,
            0.3,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let all_positions = expected_positions
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let (bounds_min, bounds_max) = position_bounds(&all_positions).unwrap();
        let bounds =
            GaussianStreamBounds::new(bounds_min.to_array(), bounds_max.to_array()).unwrap();
        let stream = GaussianStream::new(
            profile,
            bounds,
            catalog,
            vec![GaussianSharedTable::myth_codebook_q16_v1(
                256,
                GaussianStreamResourceId::new(2),
            )],
            vec![
                GaussianStreamPage::myth_codebook_q16_v1(
                    records[0].len() as u32,
                    GaussianStreamResourceId::new(0),
                    GaussianSharedTableId::new(0),
                ),
                GaussianStreamPage::myth_codebook_q16_v1(
                    records[1].len() as u32,
                    GaussianStreamResourceId::new(1),
                    GaussianSharedTableId::new(0),
                ),
            ],
            vec![
                GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, records[0].len() as u32),
                GaussianStreamSpan::new(GaussianStreamPageId::new(1), 0, records[1].len() as u32),
            ],
            vec![GaussianRepresentation::new(
                0,
                Some(0.0),
                bounds,
                records.iter().map(Vec::len).sum::<usize>() as u64,
                vec![GaussianStreamSpanId::new(0), GaussianStreamSpanId::new(1)],
            )],
            vec![GaussianRegion::always_resident(
                bounds,
                GaussianRepresentationId::new(0),
            )],
            GaussianSpatialIndex::empty(),
        )
        .unwrap();

        CodebookQ16Fixture {
            stream: Fixture { stream, resources },
            expected_positions,
            expected_point_streams,
        }
    }

    fn test_directory() -> PathBuf {
        std::env::temp_dir().join(format!("myth-mgs-runtime-{}", Uuid::new_v4()))
    }

    fn write_loose(directory: &Path, fixture: &Fixture) -> PathBuf {
        fs::create_dir_all(directory).unwrap();
        for (resource, bytes) in fixture.stream.resources().iter().zip(&fixture.resources) {
            fs::write(directory.join(resource.uri()), bytes).unwrap();
        }
        let manifest = directory.join("scene.myth-gaussian-stream.json");
        fs::write(&manifest, fixture.stream.to_json_canonical().unwrap()).unwrap();
        manifest
    }

    fn write_packed(directory: &Path, fixture: &Fixture) -> PathBuf {
        fs::create_dir_all(directory).unwrap();
        let layout = GaussianStreamPackedLayout::plan(&fixture.stream).unwrap();
        let manifest = fixture.stream.to_json_canonical().unwrap();
        let mut bytes = vec![0; layout.header().file_length() as usize];
        bytes[..GAUSSIAN_STREAM_PACKED_HEADER_BYTES].copy_from_slice(&layout.header().to_bytes());
        let manifest_range = layout.header().manifest_range();
        bytes[manifest_range.start as usize..manifest_range.end as usize]
            .copy_from_slice(manifest.as_bytes());
        let bindings_range = layout.header().binding_table_range();
        bytes[bindings_range.start as usize..bindings_range.end as usize]
            .copy_from_slice(&layout.binding_table_bytes());
        for (binding, resource) in layout.bindings().iter().zip(&fixture.resources) {
            let range = binding.range();
            bytes[range.start as usize..range.end as usize].copy_from_slice(resource);
        }
        let packed = directory.join("scene.mgs");
        fs::write(&packed, bytes).unwrap();
        packed
    }

    fn publish_cpu_ready_target(assets: &crate::AssetServer, handle: GaussianAssetHandle) {
        let snapshot = assets.myth_gaussian_stream_snapshot(handle).unwrap();
        assert!(snapshot.target_cpu_ready());
        let token = snapshot
            .target_token()
            .expect("CPU-ready MGS target must have a publication token");
        assert!(
            assets
                .force_myth_gaussian_stream_cpu_target_for_validation(token)
                .unwrap()
        );
    }

    fn packed_index_digest(path: &Path) -> String {
        let bytes = fs::read(path).unwrap();
        let header_bytes = &bytes[..GAUSSIAN_STREAM_PACKED_HEADER_BYTES];
        let header = parse_gaussian_stream_packed_header(header_bytes).unwrap();
        let manifest_range = header.manifest_range();
        let binding_range = header.binding_table_range();
        let mut digest = Sha256::new();
        digest.update(header_bytes);
        digest.update(&bytes[manifest_range.start as usize..manifest_range.end as usize]);
        digest.update(&bytes[binding_range.start as usize..binding_range.end as usize]);
        format!("{:x}", digest.finalize())
    }

    #[cfg(feature = "http")]
    mod lifecycle_http {
        use super::*;
        use std::io::{Read, Write};
        use std::net::{SocketAddr, TcpListener, TcpStream};
        use std::sync::mpsc;
        use std::thread::JoinHandle;

        const DEADLINE: Duration = Duration::from_secs(5);

        struct Request {
            path: String,
            stream: TcpStream,
        }

        impl Request {
            fn reply(mut self, bytes: &[u8]) {
                write!(
                    self.stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    bytes.len()
                )
                .unwrap();
                self.stream.write_all(bytes).unwrap();
            }
        }

        // The request socket is the gate: no response is sent until the test
        // has observed the accepted operation and performed its cancellation.
        // No arbitrary sleep or production-only test hook chooses that window.
        struct Server {
            address: SocketAddr,
            requests: mpsc::Receiver<Request>,
            stop: Arc<AtomicBool>,
            worker: Option<JoinHandle<()>>,
        }

        impl Server {
            fn start() -> Self {
                let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
                let address = listener.local_addr().unwrap();
                let (sender, requests) = mpsc::channel();
                let stop = Arc::new(AtomicBool::new(false));
                let thread_stop = Arc::clone(&stop);
                let worker = std::thread::spawn(move || {
                    for incoming in listener.incoming() {
                        let Ok(mut stream) = incoming else { break };
                        if thread_stop.load(Ordering::Acquire) {
                            break;
                        }
                        stream.set_read_timeout(Some(DEADLINE)).unwrap();
                        stream.set_write_timeout(Some(DEADLINE)).unwrap();
                        let mut header = Vec::new();
                        let mut byte = [0_u8; 1];
                        while !header.ends_with(b"\r\n\r\n") && header.len() < 8_192 {
                            if stream.read_exact(&mut byte).is_err() {
                                break;
                            }
                            header.push(byte[0]);
                        }
                        if !header.ends_with(b"\r\n\r\n") {
                            continue;
                        }
                        let header = String::from_utf8(header).unwrap();
                        let mut request_line = header.lines().next().unwrap().split_whitespace();
                        assert_eq!(request_line.next(), Some("GET"));
                        let path = request_line.next().unwrap().to_owned();
                        if sender.send(Request { path, stream }).is_err() {
                            break;
                        }
                    }
                });
                Self {
                    address,
                    requests,
                    stop,
                    worker: Some(worker),
                }
            }

            fn uri(&self, path: &str) -> String {
                format!("http://{}{path}", self.address)
            }

            fn next(&self, path: &str) -> Request {
                let request = self
                    .requests
                    .recv_timeout(DEADLINE)
                    .unwrap_or_else(|error| panic!("missing HTTP request {path}: {error}"));
                assert_eq!(request.path, path);
                request
            }

            fn bootstrap(&self, prefix: &str, fixture: &Fixture) {
                self.next(&format!("{prefix}/scene.myth-gaussian-stream.json"))
                    .reply(fixture.stream.to_json_canonical().unwrap().as_bytes());
                self.next(&format!("{prefix}/always.geometry.bin"))
                    .reply(&fixture.resources[0]);
                self.next(&format!("{prefix}/always.sh.bin"))
                    .reply(&fixture.resources[1]);
            }
        }

        impl Drop for Server {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                // Wake accept, including when an assertion unwinds the test.
                let _ = TcpStream::connect_timeout(&self.address, DEADLINE);
                if let Some(worker) = self.worker.take() {
                    let _ = worker.join();
                }
            }
        }

        fn begin_load(
            assets: &crate::AssetServer,
            uri: &str,
        ) -> tokio::task::JoinHandle<Result<GaussianAssetHandle>> {
            let assets = assets.clone();
            let uri = uri.to_owned();
            tokio::spawn(async move { assets.load_myth_gaussian_stream_async(uri).await })
        }

        async fn completed<T>(task: tokio::task::JoinHandle<T>) -> T {
            tokio::time::timeout(DEADLINE, task)
                .await
                .expect("MGS lifecycle operation did not settle")
                .expect("MGS lifecycle operation panicked")
        }

        #[test]
        fn mgs_lifecycle_survives_cancel_retry_and_demand_handoff() {
            let fixture = adaptive_fixture();
            let server = Server::start();
            crate::server::get_asset_runtime().block_on(async {
                let assets = crate::AssetServer::new();
                let uri = server.uri("/scene.myth-gaussian-stream.json");

                // Cancel after the real manifest request begins. The native
                // blocking HTTP read can outlive its future, so release that
                // socket after the owner has definitely been dropped.
                let cancelled = begin_load(&assets, &uri);
                let manifest = server.next("/scene.myth-gaussian-stream.json");
                assert_eq!(assets.loading_progress().pending, 1);
                cancelled.abort();
                assert!(
                    tokio::time::timeout(DEADLINE, cancelled)
                        .await
                        .unwrap()
                        .unwrap_err()
                        .is_cancelled()
                );
                manifest.reply(fixture.stream.to_json_canonical().unwrap().as_bytes());
                assert_eq!(assets.loading_progress().pending, 0);
                assert_eq!(assets.loading_progress().completed, 1);

                let retry = begin_load(&assets, &uri);
                server.bootstrap("", &fixture);
                let handle = completed(retry).await.unwrap();
                assert!(assets.gaussian_assets.get(handle).is_some());
                assert_eq!(assets.loading_progress().pending, 0);
                assert_eq!(assets.loading_progress().completed, 2);

                // A real failed read must also admit a fresh attempt at the
                // same identity; a cached Failed slot must not poison it.
                let failed_uri = server.uri("/repaired/scene.myth-gaussian-stream.json");
                let failed = begin_load(&assets, &failed_uri);
                server
                    .next("/repaired/scene.myth-gaussian-stream.json")
                    .reply(fixture.stream.to_json_canonical().unwrap().as_bytes());
                server
                    .next("/repaired/always.geometry.bin")
                    .reply(&[0_u8; 24]);
                let error = completed(failed).await.unwrap_err().to_string();
                assert!(error.contains("SHA-256 mismatch"), "{error}");
                assert_eq!(assets.loading_progress().pending, 0);
                let repaired = begin_load(&assets, &failed_uri);
                server.bootstrap("/repaired", &fixture);
                let repaired_handle = completed(repaired).await.unwrap();
                assert!(assets.gaussian_assets.get(repaired_handle).is_some());
                assert_eq!(assets.loading_progress().pending, 0);
                assert_eq!(assets.loading_progress().completed, 4);

                // A waiter must settle when its loading slot is removed.
                let removed = assets.gaussian_assets.reserve();
                let mut waiter = Box::pin(assets.wait_for_gaussian_asset(removed));
                assert!(futures::poll!(waiter.as_mut()).is_pending());
                assert!(assets.gaussian_assets.remove(removed).is_some());
                assert!(matches!(
                    tokio::time::timeout(DEADLINE, waiter).await.unwrap(),
                    Err(Error::Asset(AssetError::Cancelled))
                ));

                let demand = [MgsRegionDemand::new(
                    GaussianRegionId::new(1),
                    GaussianRepresentationId::new(1),
                )];
                // Independent cold sources cover an accepted handoff before
                // cancellation, and a new equivalent request after it. The
                // former must finish without any later request rescuing it.
                for (target, prefix, before_cancel, final_epoch) in [
                    (handle, "", true, 8),
                    (repaired_handle, "/repaired", false, 9),
                ] {
                    let direct = tokio::spawn({
                        let assets = assets.clone();
                        async move {
                            assets
                                .submit_myth_gaussian_stream_demands(target, 7, &demand)
                                .await
                        }
                    });
                    let geometry_path = format!("{prefix}/adaptive.geometry.bin");
                    let table_path = format!("{prefix}/adaptive.sh.bin");
                    let geometry = server.next(&geometry_path);
                    if before_cancel {
                        assert!(
                            assets
                                .request_myth_gaussian_stream_demands(target, final_epoch, &demand)
                                .unwrap()
                        );
                        assert_eq!(
                            assets
                                .myth_gaussian_stream_snapshot(target)
                                .unwrap()
                                .target_epoch(),
                            Some(final_epoch)
                        );
                    }
                    direct.abort();
                    assert!(
                        tokio::time::timeout(DEADLINE, direct)
                            .await
                            .unwrap()
                            .unwrap_err()
                            .is_cancelled()
                    );
                    if !before_cancel {
                        assert!(
                            assets
                                .request_myth_gaussian_stream_demands(target, final_epoch, &demand)
                                .unwrap()
                        );
                    }
                    geometry.reply(&fixture.resources[2]);
                    let settled = tokio::time::timeout(DEADLINE, async {
                        loop {
                            // Serve real dependency reads without locking the
                            // assertion to their count or scheduling order.
                            while let Ok(request) = server.requests.try_recv() {
                                if request.path == geometry_path {
                                    request.reply(&fixture.resources[2]);
                                } else if request.path == table_path {
                                    request.reply(&fixture.resources[3]);
                                } else {
                                    panic!("unexpected demand resource {}", request.path);
                                }
                            }
                            let snapshot = assets.myth_gaussian_stream_snapshot(target).unwrap();
                            if snapshot.is_settled() {
                                break snapshot;
                            }
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .expect("accepted equivalent demand lost its owner");
                    assert_eq!(settled.demand_epoch(), final_epoch);
                    assert_eq!(
                        settled.active_adaptive(),
                        &[(GaussianRegionId::new(1), GaussianRepresentationId::new(1))]
                    );
                    assert!(settled.page(GaussianStreamPageId::new(1)).is_some());
                    assert!(!settled.has_pending_work());
                }
                assert_eq!(assets.loading_progress().pending, 0);
                assert_eq!(assets.loading_progress().completed, 4);

                // Waiting normally still delivers stale/accepted results.
                assert!(
                    !assets
                        .submit_myth_gaussian_stream_demands(handle, 7, &demand)
                        .await
                        .unwrap()
                );
                assert!(
                    assets
                        .submit_myth_gaussian_stream_demands(handle, 10, &demand)
                        .await
                        .unwrap()
                );
            });
        }
    }

    #[test]
    fn loose_and_packed_retain_stable_metadata_and_physical_pages() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root.join("loose"), &fixture);
        let packed = write_packed(&root.join("packed"), &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let assets = crate::AssetServer::new();
            let loose_handle = assets
                .load_myth_gaussian_stream_async(loose.to_string_lossy().into_owned())
                .await
                .unwrap();
            let packed_handle = assets
                .load_myth_gaussian_stream_async(packed.to_string_lossy().into_owned())
                .await
                .unwrap();

            let loose_metadata = assets.gaussian_assets.get(loose_handle).unwrap();
            let packed_metadata = assets.gaussian_assets.get(packed_handle).unwrap();
            assert!(loose_metadata.is_streaming_metadata());
            assert!(packed_metadata.is_streaming_metadata());
            assert_eq!(loose_metadata.num_points(), 2);
            assert_eq!(packed_metadata.num_points(), 2);
            assert!(loose_metadata.pages().is_empty());
            assert!(packed_metadata.pages().is_empty());
            let loose_storage_stamp = assets
                .gaussian_assets
                .get_version_and_identity(loose_handle)
                .unwrap();
            let packed_storage_stamp = assets
                .gaussian_assets
                .get_version_and_identity(packed_handle)
                .unwrap();
            let loose_source_identity = loose_metadata.source_identity();
            let packed_source_identity = packed_metadata.source_identity();

            let loose_bootstrap = assets.myth_gaussian_stream_snapshot(loose_handle).unwrap();
            let packed_bootstrap = assets.myth_gaussian_stream_snapshot(packed_handle).unwrap();
            assert_eq!(
                loose_bootstrap.transport(),
                MythGaussianStreamTransportKind::Loose
            );
            assert_eq!(
                packed_bootstrap.transport(),
                MythGaussianStreamTransportKind::Packed
            );
            assert_eq!(loose_bootstrap.stats().resource_fetches, 2);
            assert_eq!(packed_bootstrap.stats().range_requests, 5);
            assert_eq!(packed_bootstrap.stats().full_response_fallbacks, 0);
            assert_eq!(loose_bootstrap.stats().range_fetch_wall_time_ns, 0);
            assert_eq!(
                loose_bootstrap.ready_pages(),
                &[GaussianStreamPageId::new(0)]
            );
            assert_eq!(
                packed_bootstrap.ready_pages(),
                &[GaussianStreamPageId::new(0)]
            );

            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];
            assert!(
                assets
                    .submit_myth_gaussian_stream_demands(loose_handle, 1, &demand)
                    .await
                    .unwrap()
            );
            assert!(
                assets
                    .submit_myth_gaussian_stream_demands(packed_handle, 1, &demand)
                    .await
                    .unwrap()
            );
            publish_cpu_ready_target(&assets, loose_handle);
            publish_cpu_ready_target(&assets, packed_handle);
            let loose_demanded = assets.myth_gaussian_stream_snapshot(loose_handle).unwrap();
            let packed_demanded = assets.myth_gaussian_stream_snapshot(packed_handle).unwrap();
            assert_eq!(loose_demanded.pages().len(), 2);
            assert_eq!(packed_demanded.pages().len(), 2);
            assert_eq!(loose_demanded.stats().range_fetch_wall_time_ns, 0);
            assert!(
                loose_demanded.stats().resource_fetch_wall_time_ns
                    >= loose_bootstrap.stats().resource_fetch_wall_time_ns
            );
            assert!(
                loose_demanded.stats().page_decode_wall_time_ns
                    >= loose_bootstrap.stats().page_decode_wall_time_ns
            );
            assert!(
                packed_demanded.stats().range_fetch_wall_time_ns
                    >= packed_bootstrap.stats().range_fetch_wall_time_ns
            );
            assert!(
                packed_demanded.stats().resource_fetch_wall_time_ns
                    >= packed_bootstrap.stats().resource_fetch_wall_time_ns
            );
            assert!(
                packed_demanded.stats().page_decode_wall_time_ns
                    >= packed_bootstrap.stats().page_decode_wall_time_ns
            );
            assert_eq!(
                packed_demanded.active_adaptive(),
                &[(GaussianRegionId::new(1), GaussianRepresentationId::new(1))]
            );
            let retained_adaptive = Arc::clone(
                packed_demanded
                    .page(GaussianStreamPageId::new(1))
                    .unwrap()
                    .asset(),
            );
            let fetched = packed_demanded.stats().resource_fetches;
            let decoded = packed_demanded.stats().decoded_pages;
            let range_fetch_wall_time_ns = packed_demanded.stats().range_fetch_wall_time_ns;
            let resource_fetch_wall_time_ns = packed_demanded.stats().resource_fetch_wall_time_ns;
            let page_decode_wall_time_ns = packed_demanded.stats().page_decode_wall_time_ns;

            let loose_metadata_after = assets.gaussian_assets.get(loose_handle).unwrap();
            let packed_metadata_after = assets.gaussian_assets.get(packed_handle).unwrap();
            assert!(Arc::ptr_eq(&loose_metadata, &loose_metadata_after));
            assert!(Arc::ptr_eq(&packed_metadata, &packed_metadata_after));
            assert_eq!(
                assets
                    .gaussian_assets
                    .get_version_and_identity(loose_handle)
                    .unwrap(),
                loose_storage_stamp
            );
            assert_eq!(
                assets
                    .gaussian_assets
                    .get_version_and_identity(packed_handle)
                    .unwrap(),
                packed_storage_stamp
            );
            assert_eq!(
                loose_metadata_after.source_identity(),
                loose_source_identity
            );
            assert_eq!(
                packed_metadata_after.source_identity(),
                packed_source_identity
            );
            assert_eq!(packed_metadata_after.aabb_max(), Vec3::new(2.0, 0.0, 0.0));

            assert!(
                !assets
                    .submit_myth_gaussian_stream_demands(packed_handle, 0, &[])
                    .await
                    .unwrap()
            );
            assert!(
                assets
                    .submit_myth_gaussian_stream_demands(packed_handle, 2, &[])
                    .await
                    .unwrap()
            );
            publish_cpu_ready_target(&assets, packed_handle);
            assert!(
                assets
                    .submit_myth_gaussian_stream_demands(packed_handle, 3, &demand)
                    .await
                    .unwrap()
            );
            publish_cpu_ready_target(&assets, packed_handle);
            let final_snapshot = assets.myth_gaussian_stream_snapshot(packed_handle).unwrap();
            assert_eq!(final_snapshot.stats().resource_fetches, fetched);
            assert_eq!(final_snapshot.stats().decoded_pages, decoded);
            assert_eq!(
                final_snapshot.stats().range_fetch_wall_time_ns,
                range_fetch_wall_time_ns
            );
            assert_eq!(
                final_snapshot.stats().resource_fetch_wall_time_ns,
                resource_fetch_wall_time_ns
            );
            assert_eq!(
                final_snapshot.stats().page_decode_wall_time_ns,
                page_decode_wall_time_ns
            );
            assert_eq!(final_snapshot.stats().hash_failures, 0);
            assert_eq!(final_snapshot.stats().decode_failures, 0);
            assert!(Arc::ptr_eq(
                final_snapshot
                    .page(GaussianStreamPageId::new(1))
                    .unwrap()
                    .asset(),
                &retained_adaptive
            ));
            assert_eq!(
                final_snapshot.active_adaptive(),
                &[(GaussianRegionId::new(1), GaussianRepresentationId::new(1))]
            );
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn block_q16_materializes_into_packed_runtime_and_shares_accounting() {
        let (fixture, expected) = block_q16_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let assets = crate::AssetServer::new();
            #[cfg(feature = "3dgs-sog")]
            {
                let baseline = assets.gaussian_streaming_resource_policy();
                let mut invalid = baseline;
                invalid.mgs.cpu_cache_budget_bytes = 17;
                invalid.streamed_sog.max_concurrent_chunk_requests = 0;
                assert!(
                    assets
                        .set_gaussian_streaming_resource_policy(invalid)
                        .is_err()
                );
                assert_eq!(assets.gaussian_streaming_resource_policy(), baseline);
            }
            let handle = assets
                .load_myth_gaussian_stream_async(loose.to_string_lossy().into_owned())
                .await
                .unwrap();
            let snapshot = assets.myth_gaussian_stream_snapshot(handle).unwrap();
            assert_eq!(
                snapshot.manifest().schema_version(),
                myth_gaussian::stream::GAUSSIAN_STREAM_SCHEMA_VERSION
            );
            assert_eq!(snapshot.pages().len(), 2);

            let mut tables = Vec::new();
            for (index, page) in snapshot.pages().iter().enumerate() {
                let GaussianPageEncoding::MythPackedV1(decoded) = page.page().encoding() else {
                    panic!("MGS Packed-family codec did not materialize to MythPackedV1");
                };
                assert_eq!(decoded.splats(), &expected[index..=index]);
                assert_eq!(decoded.sh_indices(), Some(&[index as u32][..]));
                assert_eq!(page.resident_bytes(), 44);
                tables.push(Arc::clone(decoded.sh_table()));
            }
            assert!(Arc::ptr_eq(&tables[0], &tables[1]));

            let stats = snapshot.stats();
            assert_eq!(stats.resource_fetches, 3);
            assert_eq!(stats.decoded_pages, 2);
            assert_eq!(stats.decoded_cache_bytes, 72);
            assert_eq!(stats.decode_failures, 0);
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn packed_transport_residency_uses_the_shared_budget_and_policy() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let packed = write_packed(&root, &fixture);
        let packed_bytes: Arc<[u8]> = fs::read(&packed).unwrap().into();
        let packed_length = u64::try_from(packed_bytes.len()).unwrap();
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let bounded = AssetFullResponsePolicy::AcceptBounded {
                max_bytes: NonZeroU64::new(packed_length).unwrap(),
            };
            manager.set_policy(
                MythGaussianStreamCachePolicy::new(u64::MAX)
                    .with_packed_full_response_policy(bounded),
            );
            let source_path = packed.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = packed.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, Arc::clone(&source));

            let baseline = manager.snapshot(handle).unwrap().stats();
            assert!(baseline.decoded_cache_bytes > 0);
            assert!(baseline.packed_metadata_bytes > 0);
            assert_eq!(baseline.full_response_cache_bytes, 0);
            assert_eq!(
                baseline.cache_bytes,
                baseline.decoded_cache_bytes + baseline.packed_metadata_bytes
            );

            let MgsTransport::Packed { complete, .. } = &source.transport else {
                panic!("fixture must open as packed MGS");
            };
            *complete.lock() = Some(CachedPackedFullResponse {
                bytes: Arc::clone(&packed_bytes),
                last_used: 0,
            });
            source
                .stats
                .full_response_cache_bytes
                .store(packed_length, Ordering::Relaxed);
            let populated = manager.snapshot(handle).unwrap().stats();
            assert_eq!(populated.full_response_cache_bytes, packed_length);
            assert_eq!(populated.cache_bytes, baseline.cache_bytes + packed_length);

            manager.set_policy(
                MythGaussianStreamCachePolicy::new(baseline.cache_bytes)
                    .with_packed_full_response_policy(bounded),
            );
            let budgeted = manager.snapshot(handle).unwrap().stats();
            assert_eq!(budgeted.full_response_cache_bytes, 0);
            assert_eq!(budgeted.cache_bytes, baseline.cache_bytes);
            assert_eq!(budgeted.full_response_evictions, 1);

            *complete.lock() = Some(CachedPackedFullResponse {
                bytes: Arc::clone(&packed_bytes),
                last_used: 0,
            });
            source
                .stats
                .full_response_cache_bytes
                .store(packed_length, Ordering::Relaxed);
            manager.set_policy(MythGaussianStreamCachePolicy::new(u64::MAX));
            let rejected = manager.snapshot(handle).unwrap().stats();
            assert_eq!(rejected.full_response_cache_bytes, 0);
            assert_eq!(rejected.full_response_evictions, 2);
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn codebook_q16_pages_restore_runtime_bits_and_share_the_expansion_table() {
        let fixture = codebook_q16_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture.stream);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, Arc::clone(&source));
            let snapshot = manager.snapshot(handle).unwrap();
            assert_eq!(
                snapshot.manifest().schema_version(),
                myth_gaussian::stream::GAUSSIAN_STREAM_SCHEMA_VERSION
            );
            assert_eq!(snapshot.pages().len(), 2);

            let mut tables = Vec::new();
            for (page_index, page) in snapshot.pages().iter().enumerate() {
                let GaussianPageEncoding::CodebookQ16(decoded) = page.page().encoding() else {
                    panic!("codebook-q16 page did not expand to the current runtime codebook ABI");
                };
                let actual_positions = decoded
                    .positions()
                    .iter()
                    .map(|position| position.map(f32::to_bits))
                    .collect::<Vec<_>>();
                let expected_positions = fixture.expected_positions[page_index]
                    .iter()
                    .map(|position| position.map(f32::to_bits))
                    .collect::<Vec<_>>();
                assert_eq!(actual_positions, expected_positions);
                assert_eq!(
                    decoded.point_stream(),
                    fixture.expected_point_streams[page_index]
                );
                tables.push(Arc::clone(decoded.tables()));
            }
            assert!(Arc::ptr_eq(&tables[0], &tables[1]));
            assert!(
                tables[0]
                    .scale_codebook()
                    .iter()
                    .all(|value| value.to_bits() == 0.0_f32.to_bits())
            );
            assert!(
                tables[0]
                    .sh0_codebook()
                    .iter()
                    .all(|value| value.to_bits() == 0.25_f32.to_bits())
            );
            assert!(
                tables[0]
                    .sh_n_codebook()
                    .iter()
                    .all(|value| value.to_bits() == (-0.5_f32).to_bits())
            );
            assert_eq!(tables[0].sh_centroids().len(), 256 * 3);
            assert_eq!(
                &tables[0].sh_centroids()[..6],
                &[
                    u32::from_le_bytes([1, 2, 3, 0]),
                    u32::from_le_bytes([4, 5, 6, 0]),
                    u32::from_le_bytes([7, 8, 9, 0]),
                    u32::from_le_bytes([10, 11, 12, 0]),
                    u32::from_le_bytes([13, 14, 15, 0]),
                    u32::from_le_bytes([16, 17, 18, 0]),
                ]
            );
            let stats = snapshot.stats();
            assert_eq!(stats.resource_fetches, 3);
            assert_eq!(stats.decoded_pages, 2);
            assert_eq!(stats.decompression_failures, 0);
            assert_eq!(stats.decode_failures, 0);
            let table_descriptor = snapshot
                .manifest()
                .shared_table(GaussianSharedTableId::new(0))
                .unwrap();
            let table_bytes =
                mgs_shared_table_resident_bytes(snapshot.manifest(), table_descriptor).unwrap();
            assert_eq!(table_bytes, 7_168);
            assert_eq!(stats.decoded_cache_bytes, 2 * 64 * 28 + table_bytes);

            let retained_runtime_table = Arc::clone(&tables[0]);
            source.state.lock().active_pages.clear();
            assert!(source.evict_page(GaussianStreamPageId::new(0)).is_some());
            assert!(source.evict_page(GaussianStreamPageId::new(1)).is_some());
            source
                .ensure_representations(&source.always_resident)
                .await
                .unwrap();
            let restored = manager.snapshot(handle).unwrap();
            let GaussianPageEncoding::CodebookQ16(restored_page) =
                restored.pages()[0].page().encoding()
            else {
                panic!("reloaded codebook-q16 page changed runtime encoding");
            };
            assert!(Arc::ptr_eq(&retained_runtime_table, restored_page.tables()));

            let encoded = &fixture.stream.resources[0];
            let mut trailing = encoded.clone();
            trailing.extend_from_slice(encoded);
            assert!(
                decode_zstd_frame_v1(
                    &trailing,
                    fixture.stream.stream.resources()[0].decoded_byte_length(),
                    GaussianStreamResourceId::new(0)
                )
                .unwrap_err()
                .to_string()
                .contains("consumed")
            );
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cache_budget_evicts_only_inactive_pages_and_refetches_on_demand() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let assets = crate::AssetServer::new();
            let handle = assets
                .load_myth_gaussian_stream_async(loose.to_string_lossy().into_owned())
                .await
                .unwrap();
            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];
            assert!(
                assets
                    .submit_myth_gaussian_stream_demands(handle, 1, &demand)
                    .await
                    .unwrap()
            );
            publish_cpu_ready_target(&assets, handle);
            let populated = assets.myth_gaussian_stream_snapshot(handle).unwrap();
            let evicted_source_identity = populated
                .page(GaussianStreamPageId::new(1))
                .unwrap()
                .asset()
                .source_identity();
            let fetched = populated.stats().resource_fetches;
            assert_eq!(populated.stats().cache_bytes, 72);
            drop(populated);

            assert!(
                assets
                    .submit_myth_gaussian_stream_demands(handle, 2, &[])
                    .await
                    .unwrap()
            );
            publish_cpu_ready_target(&assets, handle);
            let mut resource_policy = assets.gaussian_streaming_resource_policy();
            resource_policy.mgs.cpu_cache_budget_bytes = 36;
            assets
                .set_gaussian_streaming_resource_policy(resource_policy)
                .unwrap();
            let reduced = assets.myth_gaussian_stream_snapshot(handle).unwrap();
            assert!(reduced.page(GaussianStreamPageId::new(0)).is_some());
            assert!(reduced.page(GaussianStreamPageId::new(1)).is_none());
            assert_eq!(reduced.stats().cache_bytes, 36);
            assert_eq!(reduced.stats().evictions, 1);

            assert!(
                assets
                    .submit_myth_gaussian_stream_demands(handle, 3, &demand)
                    .await
                    .unwrap()
            );
            publish_cpu_ready_target(&assets, handle);
            let restored = assets.myth_gaussian_stream_snapshot(handle).unwrap();
            assert_eq!(restored.stats().resource_fetches, fetched + 2);
            assert_eq!(restored.stats().decoded_pages, 3);
            assert_ne!(
                restored
                    .page(GaussianStreamPageId::new(1))
                    .unwrap()
                    .asset()
                    .source_identity(),
                evicted_source_identity
            );
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn snapshot_reuses_structural_arcs_until_cache_revision_changes() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            source.state.lock().cache_revision = u64::MAX;
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, Arc::clone(&source));

            let first = manager.snapshot(handle).unwrap();
            let same_revision = manager.snapshot(handle).unwrap();
            assert_eq!(first.cache_revision(), u64::MAX);
            assert_eq!(first.cache_revision(), same_revision.cache_revision());
            assert!(Arc::ptr_eq(
                &first.active_adaptive,
                &same_revision.active_adaptive
            ));
            assert!(Arc::ptr_eq(&first.ready_pages, &same_revision.ready_pages));
            assert!(Arc::ptr_eq(&first.pages, &same_revision.pages));

            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];
            let queued = manager.queue_demands(handle, 1, &demand).unwrap();
            assert!(queued.accepted);
            assert!(queued.start_worker);
            let queued_snapshot = manager.snapshot(handle).unwrap();
            assert_eq!(queued_snapshot.cache_revision(), u64::MAX);
            assert!(queued_snapshot.has_pending_work());
            assert_eq!(queued_snapshot.queued_demands(), 1);
            assert!(Arc::ptr_eq(
                &same_revision.active_adaptive,
                &queued_snapshot.active_adaptive
            ));
            assert!(Arc::ptr_eq(
                &same_revision.ready_pages,
                &queued_snapshot.ready_pages
            ));
            assert!(Arc::ptr_eq(&same_revision.pages, &queued_snapshot.pages));
            manager.run_queued_demands(handle).await;

            let staged = manager.snapshot(handle).unwrap();
            assert_eq!(staged.cache_revision(), u64::MAX);
            assert!(staged.active_adaptive().is_empty());
            assert_eq!(
                staged.target_adaptive(),
                &[(GaussianRegionId::new(1), GaussianRepresentationId::new(1))]
            );
            assert!(staged.target_cpu_ready());
            assert_eq!(staged.target_page_count(), 2);
            assert!(!Arc::ptr_eq(
                &first.active_adaptive,
                &staged.active_adaptive
            ));
            assert!(!Arc::ptr_eq(&first.ready_pages, &staged.ready_pages));
            assert!(!Arc::ptr_eq(&first.pages, &staged.pages));
            assert!(
                manager
                    .commit_target(staged.target_token().unwrap())
                    .unwrap()
            );

            let changed = manager.snapshot(handle).unwrap();
            assert_eq!(
                changed.active_adaptive(),
                &[(GaussianRegionId::new(1), GaussianRepresentationId::new(1))]
            );
            assert!(changed.target_adaptive().is_empty());
            assert!(changed.is_settled());
            assert_eq!(
                changed.ready_pages(),
                &[GaussianStreamPageId::new(0), GaussianStreamPageId::new(1)]
            );
            assert_eq!(
                changed
                    .pages()
                    .iter()
                    .map(MythGaussianStreamPageSnapshot::id)
                    .collect::<Vec<_>>(),
                vec![GaussianStreamPageId::new(0), GaussianStreamPageId::new(1)]
            );

            let stable_changed = manager.snapshot(handle).unwrap();
            assert!(Arc::ptr_eq(
                &changed.active_adaptive,
                &stable_changed.active_adaptive
            ));
            assert!(Arc::ptr_eq(
                &changed.ready_pages,
                &stable_changed.ready_pages
            ));
            assert!(Arc::ptr_eq(&changed.pages, &stable_changed.pages));
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn queued_demands_coalesce_to_one_worker_and_the_latest_epoch() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, Arc::clone(&source));
            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];

            let first = manager.queue_demands(handle, 10, &demand).unwrap();
            let newest = manager.queue_demands(handle, 11, &demand).unwrap();
            assert_eq!(
                first,
                MgsQueueOutcome {
                    accepted: true,
                    start_worker: true,
                    released_protection: false,
                }
            );
            assert_eq!(
                newest,
                MgsQueueOutcome {
                    accepted: true,
                    start_worker: false,
                    released_protection: false,
                }
            );

            manager.run_queued_demands(handle).await;
            let staged = manager.snapshot(handle).unwrap();
            assert_eq!(staged.demand_epoch(), 0);
            assert_eq!(staged.target_epoch(), Some(11));
            assert!(staged.target_cpu_ready());
            assert_eq!(
                staged.target_adaptive(),
                &[(GaussianRegionId::new(1), GaussianRepresentationId::new(1))]
            );
            assert_eq!(staged.stats().decoded_pages, 2);
            assert!(
                manager
                    .commit_target(staged.target_token().unwrap())
                    .unwrap()
            );
            let committed = manager.snapshot(handle).unwrap();
            assert_eq!(committed.demand_epoch(), 11);
            assert_eq!(committed.active_generation(), 1);
            assert_eq!(committed.active_adaptive(), staged.target_adaptive());
            assert!(committed.is_settled());
            assert!(!manager.queue_demands(handle, 9, &demand).unwrap().accepted);
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn generated_demand_epochs_follow_explicit_scheduler_epochs() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, Arc::clone(&source));
            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];

            let explicit = manager.queue_demands(handle, 100, &demand).unwrap();
            assert!(explicit.accepted);
            assert!(explicit.start_worker);
            let (generated_epoch, generated) = manager.queue_demands_next(handle, &demand).unwrap();
            assert_eq!(generated_epoch, 101);
            assert!(generated.accepted);
            assert!(!generated.start_worker);

            manager.run_queued_demands(handle).await;
            let staged = manager.snapshot(handle).unwrap();
            assert_eq!(staged.demand_epoch(), 0);
            assert_eq!(staged.latest_requested_epoch(), 101);
            assert!(!staged.is_settled());
            assert!(
                manager
                    .commit_target(staged.target_token().unwrap())
                    .unwrap()
            );
            let committed = manager.snapshot(handle).unwrap();
            assert_eq!(committed.demand_epoch(), 101);
            assert_eq!(committed.active_generation(), 1);
            assert_eq!(committed.latest_requested_epoch(), 101);
            assert!(committed.is_settled());
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn equivalent_in_flight_demand_inherits_target_and_budget_protection() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, Arc::clone(&source));
            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];

            let queued = manager.queue_demands(handle, 10, &demand).unwrap();
            assert!(queued.start_worker);
            let pending = source.take_pending_or_stop().unwrap();
            let representations = source.selection_representations(&pending.requested);
            let target_pages = source.selected_page_ids(&representations).unwrap();
            let closure =
                resolve_gaussian_stream_selection(&fixture.stream, representations.iter().copied())
                    .unwrap();
            let footprint = estimate_myth_gaussian_stream_selection_footprint(
                &fixture.stream,
                &closure,
                u64::MAX,
            )
            .unwrap();
            assert_eq!(footprint.stored_resource_bytes(), 64);
            assert_eq!(footprint.decoded_cache_bytes(), 72);
            assert_eq!(footprint.gpu_source_bytes(), 136);
            assert!(source.begin_target(pending.epoch, &pending.requested, &target_pages));

            let repeated = manager.queue_demands(handle, 11, &demand).unwrap();
            assert!(repeated.accepted);
            assert!(!repeated.start_worker);
            let inherited = manager.snapshot(handle).unwrap();
            assert_eq!(inherited.latest_requested_epoch(), 11);
            assert_eq!(inherited.queued_demands(), 0);
            assert_eq!(inherited.target_epoch(), Some(11));
            assert_eq!(inherited.target_generation(), Some(1));
            assert_eq!(inherited.target_page_count(), 2);
            assert!(!inherited.target_cpu_ready());

            source
                .ensure_representations(&representations)
                .await
                .unwrap();
            manager.set_policy(MythGaussianStreamCachePolicy::new(36));
            let targeted = manager.snapshot(handle).unwrap();
            assert!(targeted.page(GaussianStreamPageId::new(1)).is_some());
            assert_eq!(
                targeted.stats().decoded_cache_bytes,
                footprint.decoded_cache_bytes()
            );
            assert_eq!(targeted.stats().evictions, 0);
            assert!(targeted.target_cpu_ready());
            assert_eq!(targeted.target_generation(), Some(1));

            let source_identity = source.state.lock().published_source_identity.unwrap();
            assert!(!source.commit_target(source_identity ^ 1, 1));
            assert!(!source.commit_target(source_identity, 2));
            let after_stale_ack = manager.snapshot(handle).unwrap();
            assert_eq!(after_stale_ack.target_generation(), Some(1));
            assert!(after_stale_ack.target_cpu_ready());
            assert!(source.commit_target(source_identity, 1));
            assert!(source.take_pending_or_stop().is_none());
            manager.enforce_cache_budget();
            let completed = manager.snapshot(handle).unwrap();
            assert_eq!(completed.demand_epoch(), 11);
            assert_eq!(completed.active_generation(), 1);
            assert_eq!(completed.stats().decoded_pages, 2);
            assert_eq!(completed.stats().evictions, 0);
            assert!(completed.page(GaussianStreamPageId::new(1)).is_some());
            assert!(completed.is_settled());

            let unchanged = manager.queue_demands(handle, 12, &demand).unwrap();
            assert!(unchanged.accepted);
            assert!(!unchanged.start_worker);
            assert_eq!(manager.snapshot(handle).unwrap().stats().decoded_pages, 2);
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cancelling_a_cpu_ready_target_releases_its_cache_protection_immediately() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, source);
            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];

            assert!(manager.queue_demands(handle, 10, &demand).unwrap().accepted);
            manager.run_queued_demands(handle).await;
            manager.set_policy(MythGaussianStreamCachePolicy::new(36));
            let protected = manager.snapshot(handle).unwrap();
            assert!(protected.target_cpu_ready());
            assert_eq!(protected.stats().decoded_cache_bytes, 72);
            assert_eq!(protected.stats().evictions, 0);

            let cancelled = manager.queue_demands(handle, 11, &[]).unwrap();
            assert!(cancelled.accepted);
            assert!(!cancelled.start_worker);
            assert!(cancelled.released_protection);
            let pruned = manager.snapshot(handle).unwrap();
            assert!(pruned.is_settled());
            assert!(pruned.target_adaptive().is_empty());
            assert_eq!(pruned.stats().decoded_cache_bytes, 36);
            assert_eq!(pruned.stats().evictions, 1);
            assert!(pruned.page(GaussianStreamPageId::new(1)).is_none());
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn material_retarget_at_the_same_epoch_gets_a_new_generation() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, Arc::clone(&source));
            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];

            assert!(manager.queue_demands(handle, 5, &demand).unwrap().accepted);
            manager.run_queued_demands(handle).await;
            let first = manager.snapshot(handle).unwrap();
            let first_generation = first.target_generation().unwrap();
            assert!(first.target_cpu_ready());

            // Returning to the current bootstrap selection cancels the first
            // target. Retargeting again at the same legal scheduling epoch
            // must not let the first acknowledgement activate the new target.
            assert!(manager.queue_demands(handle, 5, &[]).unwrap().accepted);
            let second = manager.queue_demands(handle, 5, &demand).unwrap();
            assert!(second.accepted);
            assert!(second.start_worker);
            manager.run_queued_demands(handle).await;
            let retargeted = manager.snapshot(handle).unwrap();
            let second_generation = retargeted.target_generation().unwrap();
            assert_ne!(first_generation, second_generation);
            assert!(retargeted.target_cpu_ready());

            let source_identity = source.state.lock().published_source_identity.unwrap();
            assert!(!source.commit_target(source_identity, first_generation));
            assert_eq!(
                manager.snapshot(handle).unwrap().target_generation(),
                Some(second_generation)
            );
            assert!(source.commit_target(source_identity, second_generation));
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn target_token_cannot_acknowledge_a_reused_handle() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];
            let handle = GaussianAssetHandle::default();

            let (old_source, old_metadata) = manager
                .open_and_bootstrap_constrained(
                    AssetReaderVariant::new(&source_path).unwrap(),
                    filename.clone(),
                    None,
                    None,
                )
                .await
                .unwrap();
            manager.insert(handle, old_source);
            assert!(manager.queue_demands(handle, 1, &demand).unwrap().accepted);
            manager.run_queued_demands(handle).await;
            let old_snapshot = manager.snapshot(handle).unwrap();
            assert_eq!(
                old_snapshot.source_identity(),
                old_metadata.source_identity()
            );
            assert_eq!(old_snapshot.target_generation(), Some(1));
            let old_token = old_snapshot.target_token().unwrap();

            let (new_source, new_metadata) = manager
                .open_and_bootstrap_constrained(
                    AssetReaderVariant::new(&source_path).unwrap(),
                    filename,
                    None,
                    None,
                )
                .await
                .unwrap();
            manager.insert(handle, new_source);
            assert!(manager.queue_demands(handle, 1, &demand).unwrap().accepted);
            manager.run_queued_demands(handle).await;
            let new_snapshot = manager.snapshot(handle).unwrap();
            assert_eq!(
                new_snapshot.source_identity(),
                new_metadata.source_identity()
            );
            assert_ne!(
                old_snapshot.source_identity(),
                new_snapshot.source_identity()
            );
            assert_eq!(new_snapshot.target_generation(), Some(1));
            let new_token = new_snapshot.target_token().unwrap();
            assert_ne!(old_token, new_token);

            assert!(!manager.commit_target(old_token).unwrap());
            let after_stale = manager.snapshot(handle).unwrap();
            assert!(after_stale.active_adaptive().is_empty());
            assert_eq!(after_stale.target_token(), Some(new_token));
            assert!(manager.commit_target(new_token).unwrap());
            assert!(manager.snapshot(handle).unwrap().is_settled());
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_demand_exits_the_worker_but_remains_observably_unsettled() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, _) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let handle = GaussianAssetHandle::default();
            manager.insert(handle, source);

            fs::write(root.join("adaptive.geometry.bin"), vec![0_u8; 24]).unwrap();
            let demand = [MgsRegionDemand::new(
                GaussianRegionId::new(1),
                GaussianRepresentationId::new(1),
            )];
            let queued = manager.queue_demands(handle, 7, &demand).unwrap();
            assert!(queued.accepted);
            assert!(queued.start_worker);
            let waiting = manager.snapshot(handle).unwrap();
            assert_eq!(waiting.latest_requested_epoch(), 7);
            assert_eq!(waiting.queued_demands(), 1);
            assert_eq!(waiting.target_epoch(), None);
            assert_eq!(waiting.target_page_count(), 0);
            assert!(waiting.has_pending_work());
            assert!(!waiting.is_settled());

            manager.run_queued_demands(handle).await;
            let failed = manager.snapshot(handle).unwrap();
            assert_eq!(failed.demand_epoch(), 0);
            assert_eq!(failed.latest_requested_epoch(), 7);
            assert_eq!(failed.queued_demands(), 0);
            assert_eq!(failed.target_epoch(), None);
            assert_eq!(failed.target_page_count(), 0);
            assert!(!failed.has_pending_work());
            assert!(!failed.is_settled());
            assert_eq!(failed.stats().hash_failures, 1);
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn provisional_publication_survives_pruning_until_storage_identity_is_visible() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let manager = MythGaussianStreamManager::default();
            let source_path = loose.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, bootstrap) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let storage = AssetStorage::<GaussianAssetHandle, GaussianAsset>::new();
            let handle = storage.reserve();

            manager.insert_provisional(handle, source);
            assert_eq!(manager.prune_sources(&storage), 0);
            assert!(manager.snapshot(handle).is_some());

            storage.insert_ready(handle, bootstrap);
            assert!(manager.complete_publication(handle, &storage));
            assert_eq!(manager.prune_sources(&storage), 0);
            assert!(storage.remove(handle).is_some());
            assert_eq!(manager.prune_sources(&storage), 1);
            assert!(manager.snapshot(handle).is_none());

            let reader = AssetReaderVariant::new(&source_path).unwrap();
            let filename = loose.file_name().unwrap().to_string_lossy().into_owned();
            let (source, bootstrap) = manager
                .open_and_bootstrap_constrained(reader, filename, None, None)
                .await
                .unwrap();
            let discarded = storage.reserve();
            manager.insert_provisional(discarded, source);
            storage.insert_ready(discarded, bootstrap);
            assert!(storage.remove(discarded).is_some());
            // Pruning already observed removal while the source was protected.
            assert_eq!(manager.prune_sources(&storage), 0);
            assert!(!manager.complete_publication(discarded, &storage));
            assert!(manager.snapshot(discarded).is_none());
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn removing_the_render_asset_prunes_its_decoded_mgs_source() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        crate::server::get_asset_runtime().block_on(async {
            let assets = crate::AssetServer::new();
            let handle = assets
                .load_myth_gaussian_stream_async(loose.to_string_lossy().into_owned())
                .await
                .unwrap();
            assert!(assets.myth_gaussian_stream_snapshot(handle).is_some());
            assert!(assets.gaussian_assets.remove(handle).is_some());
            assert!(assets.myth_gaussian_stream_snapshot(handle).is_none());
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn loose_bootstrap_rejects_a_tampered_resource_before_publication() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        fs::write(root.join("always.geometry.bin"), vec![0_u8; 24]).unwrap();
        let error = crate::server::get_asset_runtime()
            .block_on(async {
                crate::AssetServer::new()
                    .load_myth_gaussian_stream_async(loose.to_string_lossy().into_owned())
                    .await
            })
            .unwrap_err();
        assert!(error.to_string().contains("SHA-256 mismatch"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn package_root_constraints_reject_wrong_loose_and_packed_digests() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root.join("loose"), &fixture);
        let packed = write_packed(&root.join("packed"), &fixture);
        let loose_source = loose.to_string_lossy().into_owned();
        let packed_source = packed.to_string_lossy().into_owned();
        let loose_reader = AssetReaderVariant::new(&loose_source).unwrap();
        let reader = AssetReaderVariant::new(&packed_source).unwrap();
        let loose_length = fs::metadata(&loose).unwrap().len();
        let complete_length = fs::metadata(&packed).unwrap().len();
        crate::server::get_asset_runtime().block_on(async {
            let assets = crate::AssetServer::new();
            let loose_error = assets
                .load_myth_gaussian_stream_with_reader(
                    "package.myth-3dgs.json",
                    "loose-entry-digest",
                    loose_reader,
                    "scene.myth-gaussian-stream.json".to_string(),
                    Some(&"0".repeat(64)),
                    Some(loose_length),
                )
                .await
                .unwrap_err();
            assert!(
                loose_error
                    .to_string()
                    .contains("loose MGS manifest SHA-256 mismatch")
            );

            let packed_error = assets
                .load_myth_gaussian_stream_with_reader(
                    "package.myth-3dgs.json",
                    "packed-entry-digest",
                    reader,
                    "scene.mgs".to_string(),
                    Some(&"0".repeat(64)),
                    Some(complete_length),
                )
                .await
                .unwrap_err();
            assert!(
                packed_error
                    .to_string()
                    .contains("metadata-index SHA-256 mismatch")
            );
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn loose_runtime_rejects_noncanonical_manifest_bytes() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let loose = write_loose(&root, &fixture);
        let canonical = fs::read_to_string(&loose).unwrap();
        fs::write(&loose, format!(" {canonical}")).unwrap();

        crate::server::get_asset_runtime().block_on(async {
            let assets = crate::AssetServer::new();
            let error = assets
                .load_myth_gaussian_stream_async(loose.to_string_lossy().into_owned())
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("not in deterministic canonical form")
            );
        });

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cache_identity_does_not_bypass_a_new_package_integrity_constraint() {
        let fixture = adaptive_fixture();
        let root = test_directory();
        let packed = write_packed(&root, &fixture);
        let packed_source = packed.to_string_lossy().into_owned();
        let complete_length = fs::metadata(&packed).unwrap().len();
        let valid_index_digest = packed_index_digest(&packed);

        crate::server::get_asset_runtime().block_on(async {
            let assets = crate::AssetServer::new();
            let first = assets
                .load_myth_gaussian_stream_with_reader(
                    "scene.myth-gaussian.json",
                    "declared-container-digest",
                    AssetReaderVariant::new(&packed_source).unwrap(),
                    "scene.mgs".to_string(),
                    Some(&valid_index_digest),
                    Some(complete_length),
                )
                .await
                .unwrap();

            let error = assets
                .load_myth_gaussian_stream_with_reader(
                    "scene.myth-gaussian.json",
                    "declared-container-digest",
                    AssetReaderVariant::new(&packed_source).unwrap(),
                    "scene.mgs".to_string(),
                    Some(&"0".repeat(64)),
                    Some(complete_length),
                )
                .await
                .unwrap_err();

            assert!(
                error
                    .to_string()
                    .contains("metadata-index SHA-256 mismatch")
            );
            assert!(assets.gaussian_assets.get(first).is_some());
        });
        fs::remove_dir_all(root).unwrap();
    }
}
