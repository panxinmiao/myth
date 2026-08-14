//! Authenticated range streaming for Myth Collision Stream (MCS) 0.1.
//!
//! This module owns a file/HTTP range-backed CPU working set. Package bootstrap,
//! per-source queued background resolution, strict bounded HTTP Range policy,
//! and Package/Walk ownership are implemented without a global source registry.
//! Synchronous observation never performs I/O: callers either explicitly await
//! [`MythCollisionRangeManager::resolve`] or let `AssetServer` run the one
//! Package-source worker before a query snapshot becomes ready.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use futures::lock::Mutex as AsyncMutex;
use glam::Vec3;
use myth_gaussian::collision::packed::{
    MYTH_COLLISION_PACKED_ALIGNMENT, MYTH_COLLISION_PACKED_HEADER_BYTES,
    decode_myth_collision_local_svo_page, parse_myth_collision_directory_shard,
    parse_myth_collision_packed_bootstrap, parse_myth_collision_packed_header,
    plan_myth_collision_directory_closure, validate_myth_collision_page_closure,
};
use myth_gaussian::collision::{
    MYTH_COLLISION_MAX_DIRECTORY_RECORDS, MYTH_COLLISION_MAX_DIRECTORY_SHARDS,
    MYTH_COLLISION_MAX_FILE_BYTES, MYTH_COLLISION_MAX_METADATA_BYTES,
    MYTH_COLLISION_MAX_PAGE_BYTES, MYTH_COLLISION_MAX_RECORDS_PER_SHARD, MythCollisionByteRange,
    MythCollisionDigest, MythCollisionDirectoryClosure, MythCollisionDirectoryShard,
    MythCollisionDirectoryShardDescriptor, MythCollisionDirectoryShardId, MythCollisionError,
    MythCollisionErrorCode, MythCollisionLimits, MythCollisionLocalSvoPage,
    MythCollisionPageClosure, MythCollisionPageDescriptor, MythCollisionStreamIndex,
    MythCollisionVoxelBounds,
};
use myth_resources::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionQuery, CharacterCollisionQueryError,
    MYTH_COLLISION_MAX_SNAPSHOT_DECODED_BYTES, MYTH_COLLISION_MAX_SNAPSHOT_PAGES,
    MYTH_COLLISION_MAX_SNAPSHOT_TILES, MythCollisionCoveragePlan, MythCollisionRayHit,
    MythCollisionSnapshot, MythCollisionSnapshotError, MythCollisionSourceGeneration,
    VerticalCapsule,
};
use parking_lot::Mutex;

use crate::io::{
    AssetByteRange, AssetFullResponsePolicy, AssetReadCancellation, AssetReaderVariant,
};

static NEXT_COLLISION_SOURCE_ID: AtomicU64 = AtomicU64::new(1);

/// Runtime limits for one authenticated MCS source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionRangeConfig {
    /// Maximum live RAII demands. Admission is checked before any cache pin.
    pub max_live_demands: u32,
    /// Maximum decoded Directory Shards retained by this source.
    pub max_resident_directory_shards: u32,
    /// Maximum decoded Directory bytes retained by this source.
    pub max_resident_directory_bytes: u64,
    /// Maximum decoded mixed Pages retained by this source.
    pub max_resident_pages: u32,
    /// Maximum decoded mixed-Page bytes retained by this source.
    pub max_resident_page_bytes: u64,
    /// Maximum Directory Shards admitted by one demand.
    pub max_demand_directory_shards: u32,
    /// Maximum mixed Pages admitted by one demand.
    pub max_demand_pages: u32,
    /// Maximum decoded mixed-Page bytes admitted by one demand.
    pub max_demand_page_bytes: u64,
    /// Maximum caller-retained published CPU snapshots.
    pub max_published_snapshots: u32,
    /// Cumulative logical mixed-Page references across published snapshots.
    pub max_published_snapshot_pages: u64,
    /// Cumulative logical decoded mixed-Page bytes across published snapshots.
    pub max_published_snapshot_bytes: u64,
    /// Cumulative dense tile entries across published snapshots.
    pub max_published_snapshot_tiles: u64,
    /// Maximum stored bytes in a single Directory Shard request.
    pub max_directory_stored_bytes: u64,
    /// Maximum stored bytes in one merged transport request.
    pub max_coalesced_read_bytes: u64,
    /// Maximum canonical zero-padding gap included in a merged request.
    pub max_coalesced_gap_bytes: u64,
}

impl Default for MythCollisionRangeConfig {
    fn default() -> Self {
        Self {
            max_live_demands: 1024,
            max_resident_directory_shards: 256,
            max_resident_directory_bytes: 64 * 1024 * 1024,
            max_resident_pages: MYTH_COLLISION_MAX_SNAPSHOT_PAGES as u32,
            max_resident_page_bytes: MYTH_COLLISION_MAX_SNAPSHOT_DECODED_BYTES,
            max_demand_directory_shards: 256,
            max_demand_pages: MYTH_COLLISION_MAX_SNAPSHOT_PAGES as u32,
            max_demand_page_bytes: MYTH_COLLISION_MAX_SNAPSHOT_DECODED_BYTES,
            max_published_snapshots: 256,
            max_published_snapshot_pages: 16_384,
            max_published_snapshot_bytes: 1024 * 1024 * 1024,
            max_published_snapshot_tiles: 4 * MYTH_COLLISION_MAX_SNAPSHOT_TILES,
            max_directory_stored_bytes: 1024 * 1024,
            max_coalesced_read_bytes: 2 * 1024 * 1024,
            max_coalesced_gap_bytes: 4096,
        }
    }
}

impl MythCollisionRangeConfig {
    pub(crate) fn validate(self) -> Result<Self, MythCollisionRangeError> {
        if self.max_live_demands == 0
            || self.max_resident_directory_shards == 0
            || self.max_resident_directory_bytes == 0
            || self.max_resident_pages == 0
            || self.max_resident_page_bytes == 0
            || self.max_demand_directory_shards == 0
            || self.max_demand_pages == 0
            || self.max_demand_page_bytes == 0
            || self.max_published_snapshots == 0
            || self.max_published_snapshot_pages == 0
            || self.max_published_snapshot_bytes == 0
            || self.max_published_snapshot_tiles == 0
            || self.max_directory_stored_bytes == 0
            || self.max_coalesced_read_bytes == 0
        {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::InvalidConfig,
                "all MCS range-manager limits except the merge-gap limit must be nonzero",
            ));
        }
        if self.max_demand_directory_shards > self.max_resident_directory_shards
            || self.max_demand_pages > self.max_resident_pages
            || self.max_demand_page_bytes > self.max_resident_page_bytes
            || self.max_demand_pages as usize > MYTH_COLLISION_MAX_SNAPSHOT_PAGES
            || self.max_demand_page_bytes > MYTH_COLLISION_MAX_SNAPSHOT_DECODED_BYTES
            || self.max_coalesced_read_bytes < u64::from(MYTH_COLLISION_MAX_PAGE_BYTES)
            || self.max_coalesced_read_bytes < self.max_directory_stored_bytes
            || usize::try_from(self.max_coalesced_read_bytes).is_err()
        {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::InvalidConfig,
                "demand limits must fit resident/query limits and merged reads must fit one resource",
            ));
        }
        Ok(self)
    }

    fn wire_limits(self) -> MythCollisionLimits {
        MythCollisionLimits::new(
            MYTH_COLLISION_MAX_FILE_BYTES,
            MYTH_COLLISION_MAX_METADATA_BYTES,
            MYTH_COLLISION_MAX_DIRECTORY_SHARDS,
            MYTH_COLLISION_MAX_DIRECTORY_RECORDS,
            MYTH_COLLISION_MAX_RECORDS_PER_SHARD,
            MYTH_COLLISION_MAX_PAGE_BYTES,
            self.max_demand_directory_shards,
            self.max_demand_pages,
        )
    }
}

/// Stable error category for range-manager state machines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MythCollisionRangeErrorCode {
    InvalidConfig,
    Transport,
    Wire(MythCollisionErrorCode),
    BudgetExceeded,
    MissingDemand,
    SourceMismatch,
    /// Requested bounds have no in-grid tile coverage. Outside-global solid
    /// policy belongs to the query owner and does not require stream I/O.
    UnsupportedOutsideDemand,
    StaleGeneration,
    Snapshot,
    IdentityExhausted,
}

/// Cloneable diagnostic retained by failed demands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MythCollisionRangeError {
    code: MythCollisionRangeErrorCode,
    message: String,
}

impl MythCollisionRangeError {
    fn new(code: MythCollisionRangeErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// Machine-readable category.
    #[must_use]
    pub const fn code(&self) -> MythCollisionRangeErrorCode {
        self.code
    }

    /// Stable human-readable diagnostic.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    fn wire(context: &str, error: &MythCollisionError) -> Self {
        Self::new(
            MythCollisionRangeErrorCode::Wire(error.code()),
            format!("{context}: {error}"),
        )
    }

    fn transport(context: &str, error: impl fmt::Display) -> Self {
        Self::new(
            MythCollisionRangeErrorCode::Transport,
            format!("{context}: {error}"),
        )
    }

    fn stale() -> Self {
        Self::new(
            MythCollisionRangeErrorCode::StaleGeneration,
            "MCS source generation changed while the demand was loading",
        )
    }

    fn retired() -> Self {
        Self::new(
            MythCollisionRangeErrorCode::StaleGeneration,
            "MCS source was permanently retired by its owner",
        )
    }
}

impl fmt::Display for MythCollisionRangeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for MythCollisionRangeError {}

impl From<MythCollisionSnapshotError> for MythCollisionRangeError {
    fn from(error: MythCollisionSnapshotError) -> Self {
        let code = match error {
            MythCollisionSnapshotError::StaleGeneration
            | MythCollisionSnapshotError::GenerationExhausted => {
                MythCollisionRangeErrorCode::StaleGeneration
            }
            _ => MythCollisionRangeErrorCode::Snapshot,
        };
        Self::new(
            code,
            format!("MCS query snapshot publication failed: {error}"),
        )
    }
}

/// State of one live range demand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MythCollisionRangeDemandState {
    Pending,
    Ready,
    Failed,
    Stale,
}

/// Caller-retainable, immutable query snapshot with a lifetime budget lease.
///
/// Clones share both the exact CPU query allocation and its published-budget
/// charge. Dropping the originating demand does not release that charge while
/// any caller still holds a clone.
#[derive(Clone)]
pub struct MythCollisionRangeSnapshot {
    snapshot: Arc<MythCollisionSnapshot>,
    lease: Arc<PublishedSnapshotLease>,
}

impl fmt::Debug for MythCollisionRangeSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MythCollisionRangeSnapshot")
            .field("tile_bounds", &self.snapshot.tile_bounds())
            .field("captured_generation", &self.snapshot.captured_generation())
            .finish_non_exhaustive()
    }
}

impl MythCollisionRangeSnapshot {
    /// Immutable tile closure represented by this guarded snapshot.
    #[must_use]
    pub fn tile_bounds(&self) -> myth_gaussian::collision::MythCollisionTileBounds {
        self.snapshot.tile_bounds()
    }

    /// Source generation captured at publication.
    #[must_use]
    pub fn captured_generation(&self) -> u64 {
        self.snapshot.captured_generation()
    }

    /// Returns whether a point lies in authenticated solid space.
    pub fn is_solid_at(&self, point: Vec3) -> Result<bool, CharacterCollisionQueryError> {
        self.snapshot.is_solid_at(point)
    }

    /// Returns one deepest authenticated sphere overlap.
    pub fn sphere_overlap(
        &self,
        center: Vec3,
        radius: f32,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.snapshot.sphere_overlap(center, radius)
    }

    /// Finds the first authenticated solid region along a ray.
    pub fn raycast(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<MythCollisionRayHit>, CharacterCollisionQueryError> {
        self.snapshot.raycast(origin, direction, max_distance)
    }

    /// Returns whether two handles retain the exact same published query
    /// allocation and budget lease.
    #[must_use]
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.snapshot, &other.snapshot) && Arc::ptr_eq(&self.lease, &other.lease)
    }
}

impl CharacterCollisionQuery for MythCollisionRangeSnapshot {
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.snapshot.vertical_capsule_overlap(center, capsule)
    }

    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.snapshot
            .vertical_capsule_cast(center, capsule, displacement)
    }
}

/// Synchronous, no-I/O observation of a demand token.
#[derive(Clone, Debug)]
pub enum MythCollisionRangeObservation {
    /// The token no longer names a live demand. This is not authenticated Empty.
    Missing,
    /// Required authenticated ranges are not yet fully resident.
    Pending,
    /// Complete immutable CPU query snapshot.
    Ready(MythCollisionRangeSnapshot),
    /// Deterministic or transport failure retained by the demand.
    Failed(Arc<MythCollisionRangeError>),
    /// The token belongs to a retired source generation.
    Stale,
}

impl MythCollisionRangeObservation {
    /// Coarse state without treating Missing or Pending as empty collision.
    #[must_use]
    pub const fn state(&self) -> Option<MythCollisionRangeDemandState> {
        match self {
            Self::Missing => None,
            Self::Pending => Some(MythCollisionRangeDemandState::Pending),
            Self::Ready(_) => Some(MythCollisionRangeDemandState::Ready),
            Self::Failed(_) => Some(MythCollisionRangeDemandState::Failed),
            Self::Stale => Some(MythCollisionRangeDemandState::Stale),
        }
    }
}

/// Opaque identity for synchronous observation without retaining a lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MythCollisionRangeDemandToken {
    source_id: u64,
    generation: u64,
    demand_id: u64,
}

struct MythCollisionRangeDemandInner {
    manager: Weak<MythCollisionRangeManagerInner>,
    token: MythCollisionRangeDemandToken,
    bounds: MythCollisionVoxelBounds,
}

impl Drop for MythCollisionRangeDemandInner {
    fn drop(&mut self) {
        if let Some(manager) = self.manager.upgrade() {
            manager.release_demand(self.token);
        }
    }
}

/// Cloneable RAII pin for one strictly outward-covered voxel region.
#[derive(Clone)]
pub struct MythCollisionRangeDemand {
    inner: Arc<MythCollisionRangeDemandInner>,
}

impl fmt::Debug for MythCollisionRangeDemand {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MythCollisionRangeDemand")
            .field("token", &self.inner.token)
            .field("bounds", &self.inner.bounds)
            .finish_non_exhaustive()
    }
}

impl MythCollisionRangeDemand {
    /// Requested voxel bounds before strict outward tile coverage.
    #[must_use]
    pub fn bounds(&self) -> MythCollisionVoxelBounds {
        self.inner.bounds
    }

    /// Non-owning observation token.
    #[must_use]
    pub fn token(&self) -> MythCollisionRangeDemandToken {
        self.inner.token
    }

    /// Synchronous state observation. It never starts I/O.
    #[must_use]
    pub fn observe(&self) -> MythCollisionRangeObservation {
        self.inner
            .manager
            .upgrade()
            .map_or(MythCollisionRangeObservation::Missing, |manager| {
                manager.observe(self.inner.token)
            })
    }

    /// Current coarse state, treating a retired manager as stale.
    #[must_use]
    pub fn state(&self) -> MythCollisionRangeDemandState {
        self.observe()
            .state()
            .unwrap_or(MythCollisionRangeDemandState::Stale)
    }
}

/// Aggregate transport/cache counters captured under one source lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MythCollisionRangeStats {
    pub range_requests: u64,
    pub transport_bytes: u64,
    pub coalesced_resources: u64,
    pub directory_cache_hits: u64,
    pub page_cache_hits: u64,
    pub resident_directory_shards: u32,
    pub resident_directory_bytes: u64,
    pub resident_pages: u32,
    pub resident_page_bytes: u64,
    pub live_demands: u32,
    pub published_snapshots: u32,
    pub published_snapshot_pages: u64,
    pub published_snapshot_bytes: u64,
    pub published_snapshot_tiles: u64,
}

#[derive(Clone)]
pub struct MythCollisionRangeManager {
    inner: Arc<MythCollisionRangeManagerInner>,
}

impl fmt::Debug for MythCollisionRangeManager {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MythCollisionRangeManager")
            .field("source_id", &self.inner.source_id)
            .field("uri", &self.inner.uri)
            .field("index_digest", &self.inner.index.trusted_index_digest())
            .finish_non_exhaustive()
    }
}

impl Drop for MythCollisionRangeManagerInner {
    fn drop(&mut self) {
        retire_range_state(self.state.get_mut(), &self.source_generation);
    }
}

struct MythCollisionRangeManagerInner {
    source_id: u64,
    reader: AssetReaderVariant,
    uri: String,
    index: Arc<MythCollisionStreamIndex>,
    limits: MythCollisionLimits,
    config: MythCollisionRangeConfig,
    source_generation: MythCollisionSourceGeneration,
    published_budget: Arc<PublishedSnapshotBudget>,
    operation: AsyncMutex<()>,
    state: Mutex<RangeState>,
    #[cfg(test)]
    commit_hook: Mutex<Option<TestCommitHook>>,
    #[cfg(test)]
    demand_hook: Mutex<Option<TestDemandHook>>,
    #[cfg(test)]
    invalidate_enter_hook: Mutex<Option<TestInvalidateEnterHook>>,
    #[cfg(test)]
    retire_enter_hook: Mutex<Option<TestRetireEnterHook>>,
    #[cfg(test)]
    page_admission_hook: Mutex<Option<TestCommitHook>>,
}

struct RangeState {
    retired: bool,
    cancellation: AssetReadCancellation,
    next_demand_id: u64,
    pending_head: Option<u64>,
    pending_tail: Option<u64>,
    worker_running: bool,
    access_tick: u64,
    demands: BTreeMap<u64, DemandRecord>,
    shard_pins: BTreeMap<MythCollisionDirectoryShardId, u32>,
    page_pins: BTreeMap<u64, u32>,
    shards: BTreeMap<MythCollisionDirectoryShardId, CachedShard>,
    pages: BTreeMap<u64, CachedPage>,
    resident_shard_bytes: u64,
    resident_page_bytes: u64,
    counters: MythCollisionRangeStats,
}

impl Default for RangeState {
    fn default() -> Self {
        Self {
            retired: false,
            cancellation: AssetReadCancellation::new(),
            next_demand_id: 1,
            pending_head: None,
            pending_tail: None,
            worker_running: false,
            access_tick: 0,
            demands: BTreeMap::new(),
            shard_pins: BTreeMap::new(),
            page_pins: BTreeMap::new(),
            shards: BTreeMap::new(),
            pages: BTreeMap::new(),
            resident_shard_bytes: 0,
            resident_page_bytes: 0,
            counters: MythCollisionRangeStats::default(),
        }
    }
}

struct DemandRecord {
    generation: u64,
    directory: MythCollisionDirectoryClosure,
    pages: Vec<MythCollisionPageDescriptor>,
    pins_released: bool,
    pending_prev: Option<u64>,
    pending_next: Option<u64>,
    queued: bool,
    state: MythCollisionRangeDemandState,
    snapshot: Option<MythCollisionRangeSnapshot>,
    failure: Option<Arc<MythCollisionRangeError>>,
}

struct CachedShard {
    shard: MythCollisionDirectoryShard,
    decoded_bytes: u64,
    last_used: u64,
}

struct CachedPage {
    page: Arc<MythCollisionLocalSvoPage>,
    decoded_bytes: u64,
    last_used: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PublishedSnapshotCharge {
    snapshots: u32,
    pages: u64,
    bytes: u64,
    tiles: u64,
}

struct PublishedSnapshotBudget {
    config: MythCollisionRangeConfig,
    usage: Mutex<PublishedSnapshotCharge>,
}

impl PublishedSnapshotBudget {
    fn new(config: MythCollisionRangeConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            usage: Mutex::new(PublishedSnapshotCharge::default()),
        })
    }

    fn reserve(
        self: &Arc<Self>,
        charge: PublishedSnapshotCharge,
    ) -> Result<Arc<PublishedSnapshotLease>, MythCollisionRangeError> {
        let mut usage = self.usage.lock();
        let next = PublishedSnapshotCharge {
            snapshots: usage
                .snapshots
                .checked_add(charge.snapshots)
                .ok_or_else(|| {
                    MythCollisionRangeError::new(
                        MythCollisionRangeErrorCode::BudgetExceeded,
                        "published MCS snapshot count overflowed",
                    )
                })?,
            pages: usage.pages.checked_add(charge.pages).ok_or_else(|| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::BudgetExceeded,
                    "published MCS snapshot Page charge overflowed",
                )
            })?,
            bytes: usage.bytes.checked_add(charge.bytes).ok_or_else(|| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::BudgetExceeded,
                    "published MCS snapshot byte charge overflowed",
                )
            })?,
            tiles: usage.tiles.checked_add(charge.tiles).ok_or_else(|| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::BudgetExceeded,
                    "published MCS snapshot tile charge overflowed",
                )
            })?,
        };
        if next.snapshots > self.config.max_published_snapshots
            || next.pages > self.config.max_published_snapshot_pages
            || next.bytes > self.config.max_published_snapshot_bytes
            || next.tiles > self.config.max_published_snapshot_tiles
        {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "caller-retained MCS snapshots exhaust the published count/Page/byte/tile budget",
            ));
        }
        *usage = next;
        drop(usage);
        Ok(Arc::new(PublishedSnapshotLease {
            budget: Arc::downgrade(self),
            charge,
        }))
    }

    fn usage(&self) -> PublishedSnapshotCharge {
        *self.usage.lock()
    }
}

struct PublishedSnapshotLease {
    budget: Weak<PublishedSnapshotBudget>,
    charge: PublishedSnapshotCharge,
}

impl Drop for PublishedSnapshotLease {
    fn drop(&mut self) {
        let Some(budget) = self.budget.upgrade() else {
            return;
        };
        let mut usage = budget.usage.lock();
        usage.snapshots = usage
            .snapshots
            .checked_sub(self.charge.snapshots)
            .expect("published MCS snapshot count charge must balance");
        usage.pages = usage
            .pages
            .checked_sub(self.charge.pages)
            .expect("published MCS Page charge must balance");
        usage.bytes = usage
            .bytes
            .checked_sub(self.charge.bytes)
            .expect("published MCS byte charge must balance");
        usage.tiles = usage
            .tiles
            .checked_sub(self.charge.tiles)
            .expect("published MCS tile charge must balance");
    }
}

#[derive(Clone, Copy)]
struct RangeItem<T> {
    value: T,
    range: MythCollisionByteRange,
}

struct CoalescedRange<T> {
    range: MythCollisionByteRange,
    items: Vec<RangeItem<T>>,
}

impl MythCollisionRangeManager {
    /// Opens a range-backed source and authenticates Header + Metadata + Root.
    pub async fn open(
        reader: AssetReaderVariant,
        uri: impl Into<String>,
        trusted_index_digest: MythCollisionDigest,
        config: MythCollisionRangeConfig,
    ) -> Result<Self, MythCollisionRangeError> {
        Self::open_with_expected_file_length(reader, uri, trusted_index_digest, None, config).await
    }

    /// Opens an authenticated range-backed source whose complete transport
    /// length must exactly match an enclosing catalog declaration.
    ///
    /// The constraint is checked on the first Header range response, before
    /// any manager or authenticated bootstrap can be published.
    pub async fn open_constrained(
        reader: AssetReaderVariant,
        uri: impl Into<String>,
        trusted_index_digest: MythCollisionDigest,
        expected_file_length: u64,
        config: MythCollisionRangeConfig,
    ) -> Result<Self, MythCollisionRangeError> {
        Self::open_with_expected_file_length(
            reader,
            uri,
            trusted_index_digest,
            Some(expected_file_length),
            config,
        )
        .await
    }

    async fn open_with_expected_file_length(
        reader: AssetReaderVariant,
        uri: impl Into<String>,
        trusted_index_digest: MythCollisionDigest,
        expected_file_length: Option<u64>,
        config: MythCollisionRangeConfig,
    ) -> Result<Self, MythCollisionRangeError> {
        let config = config.validate()?;
        let limits = config.wire_limits();
        let uri = uri.into();
        let cancellation = AssetReadCancellation::new();
        let (header_bytes, actual_file_length) = read_bootstrap_range(
            &reader,
            &uri,
            MythCollisionByteRange::new(0, MYTH_COLLISION_PACKED_HEADER_BYTES as u64)
                .map_err(|error| MythCollisionRangeError::wire("MCS Header range", &error))?,
            expected_file_length,
            cancellation.clone(),
        )
        .await?;
        let header = parse_myth_collision_packed_header(&header_bytes, &limits)
            .map_err(|error| MythCollisionRangeError::wire("MCS Header", &error))?;
        if actual_file_length != header.file_length() {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::Transport,
                format!(
                    "MCS Header declares {} bytes but transport reports {actual_file_length}",
                    header.file_length()
                ),
            ));
        }
        let (metadata_bytes, _) = read_bootstrap_range(
            &reader,
            &uri,
            header.metadata_range(),
            Some(header.file_length()),
            cancellation.clone(),
        )
        .await?;
        let (root_bytes, _) = read_bootstrap_range(
            &reader,
            &uri,
            header.root_range(),
            Some(header.file_length()),
            cancellation,
        )
        .await?;
        let index = parse_myth_collision_packed_bootstrap(
            &header_bytes,
            &metadata_bytes,
            &root_bytes,
            actual_file_length,
            trusted_index_digest,
            &limits,
        )
        .map_err(|error| MythCollisionRangeError::wire("MCS authenticated bootstrap", &error))?;
        let source_id = NEXT_COLLISION_SOURCE_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                (value != u64::MAX).then_some(value + 1)
            })
            .map_err(|_| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::IdentityExhausted,
                    "process-local MCS source identity space is exhausted",
                )
            })?;
        let source_generation = MythCollisionSourceGeneration::new(trusted_index_digest, 1)?;
        let published_budget = PublishedSnapshotBudget::new(config);
        Ok(Self {
            inner: Arc::new(MythCollisionRangeManagerInner {
                source_id,
                reader,
                uri,
                index: Arc::new(index),
                limits,
                config,
                source_generation,
                published_budget,
                operation: AsyncMutex::new(()),
                state: Mutex::new(RangeState::default()),
                #[cfg(test)]
                commit_hook: Mutex::new(None),
                #[cfg(test)]
                demand_hook: Mutex::new(None),
                #[cfg(test)]
                invalidate_enter_hook: Mutex::new(None),
                #[cfg(test)]
                retire_enter_hook: Mutex::new(None),
                #[cfg(test)]
                page_admission_hook: Mutex::new(None),
            }),
        })
    }

    /// Authenticated immutable stream index.
    #[must_use]
    pub fn index(&self) -> &MythCollisionStreamIndex {
        &self.inner.index
    }

    /// Registers a strictly outward-covered working-set demand and pins its
    /// complete Directory closure immediately.
    pub fn demand(
        &self,
        bounds: MythCollisionVoxelBounds,
    ) -> Result<MythCollisionRangeDemand, MythCollisionRangeError> {
        self.register_demand(bounds, false)
            .map(|(demand, _)| demand)
    }

    /// Registers coverage that was planned against this exact authenticated index.
    pub fn demand_plan(
        &self,
        plan: &MythCollisionCoveragePlan,
    ) -> Result<MythCollisionRangeDemand, MythCollisionRangeError> {
        self.require_plan_identity(plan)?;
        self.demand(plan.voxel_bounds())
    }

    pub(crate) fn request_background(
        &self,
        plan: &MythCollisionCoveragePlan,
    ) -> Result<(MythCollisionRangeDemand, Option<Self>), MythCollisionRangeError> {
        self.require_plan_identity(plan)?;
        let (demand, start_worker) = self.register_demand(plan.voxel_bounds(), true)?;
        Ok((demand, start_worker.then(|| self.clone())))
    }

    fn require_plan_identity(
        &self,
        plan: &MythCollisionCoveragePlan,
    ) -> Result<(), MythCollisionRangeError> {
        if plan.trusted_index_digest() != self.inner.index.trusted_index_digest()
            || plan.lattice() != self.inner.index.metadata().lattice()
        {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::SourceMismatch,
                "MCS coverage plan belongs to a different authenticated source",
            ));
        }
        Ok(())
    }

    fn register_demand(
        &self,
        bounds: MythCollisionVoxelBounds,
        enqueue: bool,
    ) -> Result<(MythCollisionRangeDemand, bool), MythCollisionRangeError> {
        let directory =
            plan_myth_collision_directory_closure(&self.inner.index, bounds, &self.inner.limits)
                .map_err(|error| MythCollisionRangeError::wire("MCS Directory closure", &error))?;
        let mut state = self.inner.state.lock();
        if state.retired {
            return Err(MythCollisionRangeError::retired());
        }
        if directory.covered_tile_bounds().is_none() {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::UnsupportedOutsideDemand,
                "MCS demand lies completely outside the global lattice; apply outside-grid solid policy without streaming",
            ));
        }
        if state.demands.len() >= self.inner.config.max_live_demands as usize {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "MCS live demand budget is exhausted",
            ));
        }
        let generation = self.inner.source_generation.current();
        test_demand_linearization(&self.inner);
        let demand_id = state.next_demand_id;
        state.next_demand_id = state.next_demand_id.checked_add(1).ok_or_else(|| {
            MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::IdentityExhausted,
                "MCS demand identity space is exhausted",
            )
        })?;
        increment_pins(
            &mut state.shard_pins,
            directory.shards().iter().map(|descriptor| descriptor.id()),
        )?;
        let pending_prev = enqueue.then_some(state.pending_tail).flatten();
        state.demands.insert(
            demand_id,
            DemandRecord {
                generation,
                directory,
                pages: Vec::new(),
                pins_released: false,
                pending_prev,
                pending_next: None,
                queued: enqueue,
                state: MythCollisionRangeDemandState::Pending,
                snapshot: None,
                failure: None,
            },
        );
        if enqueue {
            if let Some(previous) = pending_prev {
                state
                    .demands
                    .get_mut(&previous)
                    .expect("pending MCS tail must remain live")
                    .pending_next = Some(demand_id);
            } else {
                state.pending_head = Some(demand_id);
            }
            state.pending_tail = Some(demand_id);
        }
        let start_worker = enqueue && !state.worker_running;
        if start_worker {
            state.worker_running = true;
        }
        state.counters.live_demands = state.counters.live_demands.saturating_add(1);
        let token = MythCollisionRangeDemandToken {
            source_id: self.inner.source_id,
            generation,
            demand_id,
        };
        Ok((
            MythCollisionRangeDemand {
                inner: Arc::new(MythCollisionRangeDemandInner {
                    manager: Arc::downgrade(&self.inner),
                    token,
                    bounds,
                }),
            },
            start_worker,
        ))
    }

    /// Resolves one demand. Concurrent calls for the same source serialize at
    /// the authenticated cache boundary, so identical work is fetched once.
    pub async fn resolve(
        &self,
        demand: &MythCollisionRangeDemand,
    ) -> Result<MythCollisionRangeSnapshot, MythCollisionRangeError> {
        let manager = demand.inner.manager.upgrade().ok_or_else(|| {
            MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::MissingDemand,
                "MCS demand manager no longer exists",
            )
        })?;
        if !Arc::ptr_eq(&manager, &self.inner) {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::SourceMismatch,
                "MCS demand belongs to a different range manager",
            ));
        }
        self.resolve_token(demand.token()).await
    }

    /// Resolves a live token without retaining the caller's RAII demand.
    ///
    /// Background workers use this entry so dropping the final demand can
    /// synchronously unlink and unpin it even while an I/O future is in flight.
    pub async fn resolve_token(
        &self,
        token: MythCollisionRangeDemandToken,
    ) -> Result<MythCollisionRangeSnapshot, MythCollisionRangeError> {
        let _operation = self.inner.operation.lock().await;
        if let Some(result) = self.inner.terminal_result(token)? {
            return result;
        }
        let result = self.inner.resolve_pending(token).await;
        if let Err(error) = &result {
            self.inner.fail_demand(token, error.clone());
        }
        result
    }

    pub(crate) async fn run_queued_demands(self) {
        while let Some(token) = self.inner.take_pending_or_stop() {
            let _ = self.resolve_token(token).await;
        }
    }

    /// Synchronous token observation. Missing and Pending never fabricate an
    /// empty collision snapshot.
    #[must_use]
    pub fn observe(&self, token: MythCollisionRangeDemandToken) -> MythCollisionRangeObservation {
        self.inner.observe(token)
    }

    /// Permanently retires this source and invalidates all work derived from
    /// it, including snapshots retained outside the manager.
    ///
    /// Retirement is idempotent and terminal. It differs from
    /// [`Self::invalidate`], which advances to a fresh usable generation.
    pub fn retire(&self) {
        test_retire_enter(&self.inner);
        let mut state = self.inner.state.lock();
        retire_range_state(&mut state, &self.inner.source_generation);
    }

    /// Returns whether the source owner permanently retired this manager.
    #[must_use]
    pub fn is_retired(&self) -> bool {
        self.inner.state.lock().retired
    }

    /// Invalidates all live demands and snapshots, cooperatively cancels the
    /// current read generation, and rejects every late completion. Unlike
    /// [`Self::retire`], a successful invalidation admits new demands in the
    /// next generation.
    pub fn invalidate(&self) -> Result<u64, MythCollisionRangeError> {
        test_invalidate_enter(&self.inner);
        let mut state = self.inner.state.lock();
        if state.retired {
            return Err(MythCollisionRangeError::retired());
        }
        let generation_result = self.inner.source_generation.invalidate();
        if generation_result.is_err() {
            // Generation exhaustion cannot produce another usable refresh.
            // Permanently retire the source so it cannot admit demands that
            // are guaranteed to fail when they try to capture a load token.
            retire_range_state(&mut state, &self.inner.source_generation);
            drop(state);
            return generation_result.map_err(MythCollisionRangeError::from);
        }
        state.cancellation.cancel();
        state.cancellation = AssetReadCancellation::new();
        let ids = state.demands.keys().copied().collect::<Vec<_>>();
        for id in ids {
            release_record_pins(&mut state, id);
            if let Some(record) = state.demands.get_mut(&id) {
                record.state = MythCollisionRangeDemandState::Stale;
                record.snapshot = None;
                record.failure = None;
                record.queued = false;
                record.pending_prev = None;
                record.pending_next = None;
            }
        }
        state.pending_head = None;
        state.pending_tail = None;
        enforce_budgets(&mut state, self.inner.config);
        drop(state);
        generation_result.map_err(MythCollisionRangeError::from)
    }

    /// Aggregate source statistics.
    #[must_use]
    pub fn stats(&self) -> MythCollisionRangeStats {
        let state = self.inner.state.lock();
        let mut snapshot = state.counters;
        snapshot.resident_directory_shards = state.shards.len() as u32;
        snapshot.resident_directory_bytes = state.resident_shard_bytes;
        snapshot.resident_pages = state.pages.len() as u32;
        snapshot.resident_page_bytes = state.resident_page_bytes;
        snapshot.live_demands = state.demands.len() as u32;
        let published = self.inner.published_budget.usage();
        snapshot.published_snapshots = published.snapshots;
        snapshot.published_snapshot_pages = published.pages;
        snapshot.published_snapshot_bytes = published.bytes;
        snapshot.published_snapshot_tiles = published.tiles;
        snapshot
    }
}

impl MythCollisionRangeManagerInner {
    fn take_pending_or_stop(&self) -> Option<MythCollisionRangeDemandToken> {
        let mut state = self.state.lock();
        let demand_id = match state.pending_head {
            Some(demand_id) => demand_id,
            None => {
                state.worker_running = false;
                return None;
            }
        };
        let (generation, next) = {
            let record = state
                .demands
                .get_mut(&demand_id)
                .expect("queued MCS demand must remain live");
            debug_assert!(record.queued);
            record.queued = false;
            record.pending_prev = None;
            (record.generation, record.pending_next.take())
        };
        state.pending_head = next;
        if let Some(next) = next {
            state
                .demands
                .get_mut(&next)
                .expect("queued MCS successor must remain live")
                .pending_prev = None;
        } else {
            state.pending_tail = None;
        }
        Some(MythCollisionRangeDemandToken {
            source_id: self.source_id,
            generation,
            demand_id,
        })
    }

    fn terminal_result(
        &self,
        token: MythCollisionRangeDemandToken,
    ) -> Result<
        Option<Result<MythCollisionRangeSnapshot, MythCollisionRangeError>>,
        MythCollisionRangeError,
    > {
        if token.source_id != self.source_id {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::SourceMismatch,
                "MCS demand token belongs to another source",
            ));
        }
        if token.generation != self.source_generation.current() {
            self.retire_stale_demand(token);
            return Ok(Some(Err(MythCollisionRangeError::stale())));
        }
        let state = self.state.lock();
        let Some(record) = state.demands.get(&token.demand_id) else {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::MissingDemand,
                "MCS demand token is no longer live",
            ));
        };
        if record.generation != token.generation {
            return Ok(Some(Err(MythCollisionRangeError::stale())));
        }
        Ok(match record.state {
            MythCollisionRangeDemandState::Pending => None,
            MythCollisionRangeDemandState::Ready => Some(Ok(record
                .snapshot
                .clone()
                .expect("ready MCS demand must own a snapshot"))),
            MythCollisionRangeDemandState::Failed => Some(Err(record
                .failure
                .as_deref()
                .expect("failed MCS demand must retain a diagnostic")
                .clone())),
            MythCollisionRangeDemandState::Stale => Some(Err(MythCollisionRangeError::stale())),
        })
    }

    async fn resolve_pending(
        &self,
        token: MythCollisionRangeDemandToken,
    ) -> Result<MythCollisionRangeSnapshot, MythCollisionRangeError> {
        let load_token = self.source_generation.begin_load()?;
        if load_token.generation() != token.generation {
            return Err(MythCollisionRangeError::stale());
        }
        let (directory, cancellation) = {
            let state = self.state.lock();
            self.ensure_current_locked(token, &state.cancellation, &state)?;
            let record = state.demands.get(&token.demand_id).ok_or_else(|| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::MissingDemand,
                    "MCS demand disappeared before resolution",
                )
            })?;
            (record.directory.clone(), state.cancellation.clone())
        };

        self.ensure_shards(token, &directory, cancellation.clone())
            .await?;
        self.ensure_current(token, &cancellation)?;
        let resident_shards = {
            let mut state = self.state.lock();
            let mut shards = Vec::with_capacity(directory.shards().len());
            for descriptor in directory.shards() {
                let tick = next_tick(&mut state);
                let cached = state.shards.get_mut(&descriptor.id()).ok_or_else(|| {
                    MythCollisionRangeError::new(
                        MythCollisionRangeErrorCode::BudgetExceeded,
                        "required MCS Directory Shard was not retained",
                    )
                })?;
                cached.last_used = tick;
                shards.push(cached.shard.clone());
            }
            shards
        };
        let closure = validate_myth_collision_page_closure(
            &self.index,
            &directory,
            &resident_shards,
            &self.limits,
        )
        .map_err(|error| MythCollisionRangeError::wire("MCS Page closure", &error))?;
        self.attach_page_pins(token, &closure)?;
        self.ensure_pages(token, &closure, cancellation.clone())
            .await?;
        self.ensure_current(token, &cancellation)?;
        let pages = {
            let mut state = self.state.lock();
            let mut pages = Vec::with_capacity(closure.pages().len());
            for descriptor in closure.pages() {
                let tick = next_tick(&mut state);
                let cached = state
                    .pages
                    .get_mut(&descriptor.tile_morton())
                    .ok_or_else(|| {
                        MythCollisionRangeError::new(
                            MythCollisionRangeErrorCode::BudgetExceeded,
                            "required MCS Page was not retained",
                        )
                    })?;
                if cached.page.descriptor() != *descriptor {
                    return Err(MythCollisionRangeError::new(
                        MythCollisionRangeErrorCode::SourceMismatch,
                        "resident MCS Page descriptor differs from the authenticated closure",
                    ));
                }
                cached.last_used = tick;
                pages.push(Arc::clone(&cached.page));
            }
            pages
        };
        let charge = published_snapshot_charge(&closure)?;
        let lease = self.published_budget.reserve(charge)?;
        let snapshot = Arc::new(MythCollisionSnapshot::from_shared_page_closure(
            &self.index,
            self.source_generation.clone(),
            &load_token,
            &closure,
            pages,
        )?);
        let published = MythCollisionRangeSnapshot { snapshot, lease };
        self.ensure_current(token, &cancellation)?;
        let mut state = self.state.lock();
        if token.generation != self.source_generation.current() {
            return Err(MythCollisionRangeError::stale());
        }
        let record = state.demands.get_mut(&token.demand_id).ok_or_else(|| {
            MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::MissingDemand,
                "MCS demand disappeared before snapshot publication",
            )
        })?;
        if record.state != MythCollisionRangeDemandState::Pending {
            return Err(MythCollisionRangeError::stale());
        }
        record.snapshot = Some(published.clone());
        record.state = MythCollisionRangeDemandState::Ready;
        Ok(published)
    }

    async fn ensure_shards(
        &self,
        token: MythCollisionRangeDemandToken,
        directory: &MythCollisionDirectoryClosure,
        cancellation: AssetReadCancellation,
    ) -> Result<(), MythCollisionRangeError> {
        let mut missing = Vec::new();
        {
            let mut state = self.state.lock();
            self.ensure_current_locked(token, &cancellation, &state)?;
            for descriptor in directory.shards() {
                if state.shards.contains_key(&descriptor.id()) {
                    state.counters.directory_cache_hits =
                        state.counters.directory_cache_hits.saturating_add(1);
                } else {
                    if descriptor.stored_range().length() > self.config.max_directory_stored_bytes {
                        return Err(MythCollisionRangeError::new(
                            MythCollisionRangeErrorCode::BudgetExceeded,
                            "MCS Directory Shard stored range exceeds the manager bound",
                        ));
                    }
                    missing.push(RangeItem {
                        value: *descriptor,
                        range: descriptor.stored_range(),
                    });
                }
            }
        }
        let decoded_total = missing.iter().try_fold(0_u64, |sum, item| {
            sum.checked_add(item.value.decoded_byte_length())
        });
        if decoded_total.is_none_or(|bytes| bytes > self.config.max_resident_directory_bytes) {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "MCS demand Directory decode exceeds the resident byte budget",
            ));
        }
        let groups = coalesce_ranges(missing, self.config)?;
        let mut decoded = Vec::new();
        for group in groups {
            let bytes = match self.read_group(&group, cancellation.clone()).await {
                Ok(bytes) => bytes,
                Err(error) => {
                    // Cancellation/staleness is the public state-machine
                    // diagnosis even when the transport reports cancellation
                    // as an I/O error first.
                    self.ensure_current(token, &cancellation)?;
                    return Err(error);
                }
            };
            test_before_commit(self).await;
            self.ensure_current(token, &cancellation)?;
            for item in group.items {
                let stored = slice_group(&bytes, group.range, item.range)?;
                let shard = parse_myth_collision_directory_shard(
                    &self.index,
                    item.value.id(),
                    stored,
                    &self.limits,
                )
                .map_err(|error| MythCollisionRangeError::wire("MCS Directory Shard", &error))?;
                decoded.push((item.value, shard));
            }
        }
        self.ensure_current(token, &cancellation)?;
        let mut state = self.state.lock();
        self.ensure_current_locked(token, &cancellation, &state)?;
        admit_shards(&mut state, &decoded, self.config)?;
        Ok(())
    }

    fn attach_page_pins(
        &self,
        token: MythCollisionRangeDemandToken,
        closure: &MythCollisionPageClosure,
    ) -> Result<(), MythCollisionRangeError> {
        let decoded_bytes = closure.pages().iter().try_fold(0_u64, |sum, page| {
            sum.checked_add(u64::from(page.decoded_byte_length()))
        });
        if closure.pages().len() > self.config.max_demand_pages as usize
            || decoded_bytes.is_none_or(|bytes| bytes > self.config.max_demand_page_bytes)
        {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "MCS Page closure exceeds the per-demand count or byte budget",
            ));
        }
        let mut state = self.state.lock();
        if token.generation != self.source_generation.current() {
            return Err(MythCollisionRangeError::stale());
        }
        let pages = {
            let record = state.demands.get(&token.demand_id).ok_or_else(|| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::MissingDemand,
                    "MCS demand disappeared before Page pinning",
                )
            })?;
            if !record.pages.is_empty() {
                if record.pages == closure.pages() {
                    return Ok(());
                }
                return Err(MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::SourceMismatch,
                    "MCS demand Page closure changed after authentication",
                ));
            }
            closure.pages().to_vec()
        };
        increment_pins(
            &mut state.page_pins,
            pages.iter().map(|page| page.tile_morton()),
        )?;
        state
            .demands
            .get_mut(&token.demand_id)
            .expect("validated demand remains live under the same lock")
            .pages = pages;
        Ok(())
    }

    async fn ensure_pages(
        &self,
        token: MythCollisionRangeDemandToken,
        closure: &MythCollisionPageClosure,
        cancellation: AssetReadCancellation,
    ) -> Result<(), MythCollisionRangeError> {
        let mut missing = Vec::new();
        {
            let mut state = self.state.lock();
            self.ensure_current_locked(token, &cancellation, &state)?;
            for descriptor in closure.pages() {
                if state.pages.contains_key(&descriptor.tile_morton()) {
                    state.counters.page_cache_hits =
                        state.counters.page_cache_hits.saturating_add(1);
                } else {
                    missing.push(RangeItem {
                        value: *descriptor,
                        range: descriptor.stored_range(),
                    });
                }
            }
        }
        let groups = coalesce_ranges(missing, self.config)?;
        let mut decoded = Vec::new();
        for group in groups {
            let bytes = match self.read_group(&group, cancellation.clone()).await {
                Ok(bytes) => bytes,
                Err(error) => {
                    self.ensure_current(token, &cancellation)?;
                    return Err(error);
                }
            };
            test_before_commit(self).await;
            self.ensure_current(token, &cancellation)?;
            for item in group.items {
                let stored = slice_group(&bytes, group.range, item.range)?;
                let page = decode_myth_collision_local_svo_page(
                    &self.index,
                    item.value,
                    stored,
                    &self.limits,
                )
                .map_err(|error| MythCollisionRangeError::wire("MCS mixed Page", &error))?;
                decoded.push(Arc::new(page));
            }
        }
        self.ensure_current(token, &cancellation)?;
        test_before_page_admission(self).await;
        let mut state = self.state.lock();
        self.ensure_current_locked(token, &cancellation, &state)?;
        admit_pages(&mut state, &decoded, self.config)?;
        Ok(())
    }

    async fn read_group<T>(
        &self,
        group: &CoalescedRange<T>,
        cancellation: AssetReadCancellation,
    ) -> Result<Vec<u8>, MythCollisionRangeError> {
        let asset_range = AssetByteRange::new(group.range.offset(), group.range.length())
            .map_err(|error| MythCollisionRangeError::transport("MCS range geometry", error))?;
        {
            let mut state = self.state.lock();
            state.counters.range_requests = state.counters.range_requests.saturating_add(1);
            state.counters.transport_bytes = state
                .counters
                .transport_bytes
                .saturating_add(group.range.length());
            state.counters.coalesced_resources = state.counters.coalesced_resources.saturating_add(
                u64::try_from(group.items.len().saturating_sub(1)).unwrap_or(u64::MAX),
            );
        }
        let read = self
            .reader
            .read_bytes_range_cancellable(
                &self.uri,
                asset_range,
                AssetFullResponsePolicy::Reject,
                cancellation,
            )
            .await
            .map_err(|error| MythCollisionRangeError::transport("MCS range read", error))?;
        if read.complete_length() != self.index.file_length() {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::Transport,
                format!(
                    "MCS transport reports {} bytes after bootstrap declared {}",
                    read.complete_length(),
                    self.index.file_length()
                ),
            ));
        }
        if read.used_full_response()
            || u64::try_from(read.bytes().len()).ok() != Some(group.range.length())
        {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::Transport,
                "MCS transport did not return the exact requested byte range",
            ));
        }
        let bytes = read.into_bytes();
        validate_coalesced_zero_gaps(&bytes, group)?;
        Ok(bytes)
    }

    fn ensure_current(
        &self,
        token: MythCollisionRangeDemandToken,
        cancellation: &AssetReadCancellation,
    ) -> Result<(), MythCollisionRangeError> {
        if cancellation.is_cancelled()
            || token.generation != self.source_generation.current()
            || token.source_id != self.source_id
        {
            return Err(MythCollisionRangeError::stale());
        }
        let state = self.state.lock();
        let Some(record) = state.demands.get(&token.demand_id) else {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::MissingDemand,
                "MCS demand disappeared during resolution",
            ));
        };
        if record.generation != token.generation
            || record.state != MythCollisionRangeDemandState::Pending
        {
            return Err(MythCollisionRangeError::stale());
        }
        Ok(())
    }

    fn ensure_current_locked(
        &self,
        token: MythCollisionRangeDemandToken,
        cancellation: &AssetReadCancellation,
        state: &RangeState,
    ) -> Result<(), MythCollisionRangeError> {
        if cancellation.is_cancelled()
            || token.generation != self.source_generation.current()
            || token.source_id != self.source_id
        {
            return Err(MythCollisionRangeError::stale());
        }
        let Some(record) = state.demands.get(&token.demand_id) else {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::MissingDemand,
                "MCS demand disappeared during resolution",
            ));
        };
        if record.generation != token.generation
            || record.state != MythCollisionRangeDemandState::Pending
        {
            return Err(MythCollisionRangeError::stale());
        }
        Ok(())
    }

    fn fail_demand(&self, token: MythCollisionRangeDemandToken, error: MythCollisionRangeError) {
        let mut state = self.state.lock();
        release_record_pins(&mut state, token.demand_id);
        if let Some(record) = state.demands.get_mut(&token.demand_id)
            && record.state == MythCollisionRangeDemandState::Pending
        {
            record.state = if error.code == MythCollisionRangeErrorCode::StaleGeneration {
                MythCollisionRangeDemandState::Stale
            } else {
                MythCollisionRangeDemandState::Failed
            };
            if record.state == MythCollisionRangeDemandState::Failed {
                record.failure = Some(Arc::new(error));
            }
            record.snapshot = None;
        }
        enforce_budgets(&mut state, self.config);
    }

    fn observe(&self, token: MythCollisionRangeDemandToken) -> MythCollisionRangeObservation {
        if token.source_id != self.source_id {
            return MythCollisionRangeObservation::Missing;
        }
        if token.generation != self.source_generation.current() {
            self.retire_stale_demand(token);
            return MythCollisionRangeObservation::Stale;
        }
        let state = self.state.lock();
        let Some(record) = state.demands.get(&token.demand_id) else {
            return MythCollisionRangeObservation::Missing;
        };
        match record.state {
            MythCollisionRangeDemandState::Pending => MythCollisionRangeObservation::Pending,
            MythCollisionRangeDemandState::Ready => MythCollisionRangeObservation::Ready(
                record
                    .snapshot
                    .clone()
                    .expect("ready MCS demand must retain its snapshot"),
            ),
            MythCollisionRangeDemandState::Failed => {
                MythCollisionRangeObservation::Failed(Arc::clone(
                    record
                        .failure
                        .as_ref()
                        .expect("failed MCS demand must retain its diagnostic"),
                ))
            }
            MythCollisionRangeDemandState::Stale => MythCollisionRangeObservation::Stale,
        }
    }

    fn retire_stale_demand(&self, token: MythCollisionRangeDemandToken) {
        let mut state = self.state.lock();
        let should_retire = state.demands.get(&token.demand_id).is_some_and(|record| {
            record.generation == token.generation
                && record.state != MythCollisionRangeDemandState::Stale
        });
        if !should_retire {
            return;
        }
        release_record_pins(&mut state, token.demand_id);
        if let Some(record) = state.demands.get_mut(&token.demand_id) {
            record.state = MythCollisionRangeDemandState::Stale;
            record.snapshot = None;
            record.failure = None;
        }
        enforce_budgets(&mut state, self.config);
    }

    fn release_demand(&self, token: MythCollisionRangeDemandToken) {
        if token.source_id != self.source_id {
            return;
        }
        let mut state = self.state.lock();
        release_record_pins(&mut state, token.demand_id);
        unlink_pending_demand(&mut state, token.demand_id);
        if state.demands.remove(&token.demand_id).is_some() {
            state.counters.live_demands = state.counters.live_demands.saturating_sub(1);
        }
        enforce_budgets(&mut state, self.config);
    }
}

fn unlink_pending_demand(state: &mut RangeState, demand_id: u64) {
    let Some((previous, next)) = state.demands.get_mut(&demand_id).and_then(|record| {
        if !record.queued {
            return None;
        }
        record.queued = false;
        Some((record.pending_prev.take(), record.pending_next.take()))
    }) else {
        return;
    };
    if let Some(previous) = previous {
        if let Some(record) = state.demands.get_mut(&previous) {
            record.pending_next = next;
        }
    } else {
        state.pending_head = next;
    }
    if let Some(next) = next {
        if let Some(record) = state.demands.get_mut(&next) {
            record.pending_prev = previous;
        }
    } else {
        state.pending_tail = previous;
    }
}

fn retire_range_state(state: &mut RangeState, source_generation: &MythCollisionSourceGeneration) {
    if state.retired {
        return;
    }

    // Mark terminal under the same lock used by demand admission before
    // poisoning the query generation. Even if the generation counter is
    // already exhausted, the remaining owner cleanup must still complete.
    state.retired = true;
    state.cancellation.cancel();
    let _ = source_generation.invalidate();

    let ids = state.demands.keys().copied().collect::<Vec<_>>();
    for id in ids {
        release_record_pins(state, id);
        if let Some(record) = state.demands.get_mut(&id) {
            record.state = MythCollisionRangeDemandState::Stale;
            record.snapshot = None;
            record.failure = None;
            record.queued = false;
            record.pending_prev = None;
            record.pending_next = None;
        }
    }
    state.pending_head = None;
    state.pending_tail = None;

    // No later generation can reuse this cache. Clear it eagerly while
    // externally retained guarded snapshots remain independently budgeted
    // and fail closed through the poisoned source generation.
    state.shard_pins.clear();
    state.page_pins.clear();
    state.shards.clear();
    state.pages.clear();
    state.resident_shard_bytes = 0;
    state.resident_page_bytes = 0;
}

#[cfg(not(test))]
fn test_before_commit(_: &MythCollisionRangeManagerInner) -> std::future::Ready<()> {
    std::future::ready(())
}

#[cfg(test)]
async fn test_before_commit(manager: &MythCollisionRangeManagerInner) {
    let hook = manager.commit_hook.lock().take();
    if let Some(hook) = hook {
        let _ = hook.arrived.send(());
        let _ = hook.proceed.recv_async().await;
    }
}

#[cfg(not(test))]
fn test_before_page_admission(_: &MythCollisionRangeManagerInner) -> std::future::Ready<()> {
    std::future::ready(())
}

#[cfg(test)]
async fn test_before_page_admission(manager: &MythCollisionRangeManagerInner) {
    let hook = manager.page_admission_hook.lock().take();
    if let Some(hook) = hook {
        let _ = hook.arrived.send(());
        let _ = hook.proceed.recv_async().await;
    }
}

#[cfg(not(test))]
fn test_demand_linearization(_: &MythCollisionRangeManagerInner) {}

#[cfg(test)]
fn test_demand_linearization(manager: &MythCollisionRangeManagerInner) {
    let hook = manager.demand_hook.lock().take();
    if let Some(hook) = hook {
        let _ = hook.arrived.send(());
        let _ = hook.proceed.recv();
    }
}

#[cfg(not(test))]
fn test_invalidate_enter(_: &MythCollisionRangeManagerInner) {}

#[cfg(test)]
fn test_invalidate_enter(manager: &MythCollisionRangeManagerInner) {
    if let Some(hook) = manager.invalidate_enter_hook.lock().take() {
        let _ = hook.entered.send(());
    }
}

#[cfg(not(test))]
fn test_retire_enter(_: &MythCollisionRangeManagerInner) {}

#[cfg(test)]
fn test_retire_enter(manager: &MythCollisionRangeManagerInner) {
    if let Some(hook) = manager.retire_enter_hook.lock().take() {
        let _ = hook.entered.send(());
    }
}

async fn read_bootstrap_range(
    reader: &AssetReaderVariant,
    uri: &str,
    range: MythCollisionByteRange,
    expected_file_length: Option<u64>,
    cancellation: AssetReadCancellation,
) -> Result<(Vec<u8>, u64), MythCollisionRangeError> {
    let asset_range = AssetByteRange::new(range.offset(), range.length())
        .map_err(|error| MythCollisionRangeError::transport("MCS bootstrap range", error))?;
    let read = reader
        .read_bytes_range_cancellable(
            uri,
            asset_range,
            AssetFullResponsePolicy::Reject,
            cancellation,
        )
        .await
        .map_err(|error| MythCollisionRangeError::transport("MCS bootstrap read", error))?;
    if expected_file_length.is_some_and(|expected| expected != read.complete_length()) {
        return Err(MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::Transport,
            "MCS source length changed while its authenticated bootstrap was read",
        ));
    }
    if read.used_full_response() || u64::try_from(read.bytes().len()).ok() != Some(range.length()) {
        return Err(MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::Transport,
            "MCS bootstrap transport did not return the exact requested range",
        ));
    }
    let complete_length = read.complete_length();
    Ok((read.into_bytes(), complete_length))
}

fn coalesce_ranges<T: Copy>(
    mut items: Vec<RangeItem<T>>,
    config: MythCollisionRangeConfig,
) -> Result<Vec<CoalescedRange<T>>, MythCollisionRangeError> {
    items.sort_unstable_by_key(|item| item.range.offset());
    let mut groups: Vec<CoalescedRange<T>> = Vec::new();
    for item in items {
        if item.range.length() > config.max_coalesced_read_bytes {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "one MCS stored resource exceeds the merged-read bound",
            ));
        }
        if let Some(group) = groups.last_mut() {
            let group_end = group.range.end();
            if item.range.offset() < group_end {
                return Err(MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::Wire(MythCollisionErrorCode::Overlap),
                    "authenticated MCS resource ranges overlap",
                ));
            }
            let gap = item.range.offset() - group_end;
            let merged_length = item.range.end() - group.range.offset();
            if gap <= config.max_coalesced_gap_bytes
                && merged_length <= config.max_coalesced_read_bytes
            {
                group.range = MythCollisionByteRange::new(group.range.offset(), merged_length)
                    .map_err(|error| MythCollisionRangeError::wire("MCS merged range", &error))?;
                group.items.push(item);
                continue;
            }
        }
        groups.push(CoalescedRange {
            range: item.range,
            items: vec![item],
        });
    }
    Ok(groups)
}

fn published_snapshot_charge(
    closure: &MythCollisionPageClosure,
) -> Result<PublishedSnapshotCharge, MythCollisionRangeError> {
    let bounds = closure.directory().covered_tile_bounds().ok_or_else(|| {
        MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::Snapshot,
            "MCS query snapshot closure has no in-grid tile coverage",
        )
    })?;
    let min = bounds.min().as_array();
    let max = bounds.max_exclusive();
    let tiles = (0..3).try_fold(1_u64, |volume, axis| {
        volume.checked_mul(u64::from(max[axis] - min[axis]))
    });
    let pages = u64::try_from(closure.pages().len()).map_err(|_| {
        MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::BudgetExceeded,
            "MCS snapshot Page count does not fit u64",
        )
    })?;
    let bytes = closure.pages().iter().try_fold(0_u64, |total, page| {
        total.checked_add(u64::from(page.decoded_byte_length()))
    });
    Ok(PublishedSnapshotCharge {
        snapshots: 1,
        pages,
        bytes: bytes.ok_or_else(|| {
            MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "MCS snapshot decoded Page charge overflowed",
            )
        })?,
        tiles: tiles.ok_or_else(|| {
            MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "MCS snapshot dense tile charge overflowed",
            )
        })?,
    })
}

fn slice_group(
    bytes: &[u8],
    group: MythCollisionByteRange,
    item: MythCollisionByteRange,
) -> Result<&[u8], MythCollisionRangeError> {
    let start = usize::try_from(item.offset() - group.offset()).map_err(|_| {
        MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::BudgetExceeded,
            "MCS resource offset does not fit this target",
        )
    })?;
    let length = usize::try_from(item.length()).map_err(|_| {
        MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::BudgetExceeded,
            "MCS resource length does not fit this target",
        )
    })?;
    let end = start.checked_add(length).ok_or_else(|| {
        MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::BudgetExceeded,
            "MCS resource slice end overflows this target",
        )
    })?;
    bytes.get(start..end).ok_or_else(|| {
        MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::Transport,
            "MCS merged response does not contain an authenticated child range",
        )
    })
}

fn validate_coalesced_zero_gaps<T>(
    bytes: &[u8],
    group: &CoalescedRange<T>,
) -> Result<(), MythCollisionRangeError> {
    for (index, item) in group.items.iter().enumerate() {
        let padding_absolute_start = item.range.end();
        let aligned_end = padding_absolute_start
            .div_ceil(MYTH_COLLISION_PACKED_ALIGNMENT)
            .checked_mul(MYTH_COLLISION_PACKED_ALIGNMENT)
            .ok_or_else(|| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::BudgetExceeded,
                    "MCS coalesced padding alignment overflowed",
                )
            })?;
        let next_selected_start = group
            .items
            .get(index + 1)
            .map_or(group.range.end(), |next| next.range.offset());
        // The rest of a gap can legally contain complete non-selected Pages.
        // Only this selected resource's visible tail-to-64B-alignment span is
        // canonical padding. Full-file validation owns all other gaps.
        let padding_absolute_end = aligned_end.min(next_selected_start).min(group.range.end());
        let padding_start = usize::try_from(padding_absolute_start - group.range.offset())
            .map_err(|_| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::BudgetExceeded,
                    "MCS coalesced padding offset does not fit this target",
                )
            })?;
        let padding_end =
            usize::try_from(padding_absolute_end - group.range.offset()).map_err(|_| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::BudgetExceeded,
                    "MCS coalesced padding end does not fit this target",
                )
            })?;
        let padding = bytes.get(padding_start..padding_end).ok_or_else(|| {
            MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::Transport,
                "MCS coalesced response omits canonical padding",
            )
        })?;
        if padding.iter().any(|byte| *byte != 0) {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::Wire(MythCollisionErrorCode::NonCanonical),
                "MCS padding included in a coalesced request must be zero",
            ));
        }
    }
    Ok(())
}

fn increment_pins<K: Ord + Copy>(
    pins: &mut BTreeMap<K, u32>,
    keys: impl IntoIterator<Item = K>,
) -> Result<(), MythCollisionRangeError> {
    let mut additions = BTreeMap::<K, u32>::new();
    for key in keys {
        let count = additions.entry(key).or_default();
        *count = count.checked_add(1).ok_or_else(|| {
            MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "one MCS demand repeats a cache pin too many times",
            )
        })?;
    }
    for (key, addition) in &additions {
        pins.get(key)
            .copied()
            .unwrap_or(0)
            .checked_add(*addition)
            .ok_or_else(|| {
                MythCollisionRangeError::new(
                    MythCollisionRangeErrorCode::BudgetExceeded,
                    "MCS cache pin count is exhausted",
                )
            })?;
    }
    for (key, addition) in additions {
        *pins.entry(key).or_default() += addition;
    }
    Ok(())
}

fn decrement_pin<K: Ord + Copy>(pins: &mut BTreeMap<K, u32>, key: K) {
    let Some(count) = pins.get_mut(&key) else {
        return;
    };
    *count -= 1;
    if *count == 0 {
        pins.remove(&key);
    }
}

fn release_record_pins(state: &mut RangeState, demand_id: u64) {
    let Some(record) = state.demands.get(&demand_id) else {
        return;
    };
    if record.pins_released {
        return;
    }
    let shard_ids = record
        .directory
        .shards()
        .iter()
        .map(|descriptor| descriptor.id())
        .collect::<Vec<_>>();
    let page_keys = record
        .pages
        .iter()
        .map(|descriptor| descriptor.tile_morton())
        .collect::<Vec<_>>();
    for id in shard_ids {
        decrement_pin(&mut state.shard_pins, id);
    }
    for key in page_keys {
        decrement_pin(&mut state.page_pins, key);
    }
    state
        .demands
        .get_mut(&demand_id)
        .expect("pin-release demand remains live")
        .pins_released = true;
}

fn admit_shards(
    state: &mut RangeState,
    decoded: &[(
        MythCollisionDirectoryShardDescriptor,
        MythCollisionDirectoryShard,
    )],
    config: MythCollisionRangeConfig,
) -> Result<(), MythCollisionRangeError> {
    let new_count = decoded
        .iter()
        .filter(|(descriptor, _)| !state.shards.contains_key(&descriptor.id()))
        .count();
    let new_bytes = decoded.iter().try_fold(0_u64, |sum, (descriptor, _)| {
        if state.shards.contains_key(&descriptor.id()) {
            Some(sum)
        } else {
            sum.checked_add(descriptor.decoded_byte_length())
        }
    });
    let new_bytes = new_bytes.ok_or_else(|| {
        MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::BudgetExceeded,
            "MCS resident Directory byte charge overflowed",
        )
    })?;
    while state.shards.len() + new_count > config.max_resident_directory_shards as usize
        || state
            .resident_shard_bytes
            .checked_add(new_bytes)
            .is_none_or(|bytes| bytes > config.max_resident_directory_bytes)
    {
        let Some(id) = state
            .shards
            .iter()
            .filter(|(id, _)| state.shard_pins.get(id).copied().unwrap_or(0) == 0)
            .min_by_key(|(_, cached)| cached.last_used)
            .map(|(id, _)| *id)
        else {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "pinned MCS Directory Shards exhaust the resident budget",
            ));
        };
        let removed = state.shards.remove(&id).expect("selected shard exists");
        state.resident_shard_bytes -= removed.decoded_bytes;
    }
    for (descriptor, shard) in decoded {
        if state.shards.contains_key(&descriptor.id()) {
            continue;
        }
        let tick = next_tick(state);
        state.resident_shard_bytes += descriptor.decoded_byte_length();
        state.shards.insert(
            descriptor.id(),
            CachedShard {
                shard: shard.clone(),
                decoded_bytes: descriptor.decoded_byte_length(),
                last_used: tick,
            },
        );
    }
    Ok(())
}

fn admit_pages(
    state: &mut RangeState,
    decoded: &[Arc<MythCollisionLocalSvoPage>],
    config: MythCollisionRangeConfig,
) -> Result<(), MythCollisionRangeError> {
    let new_count = decoded
        .iter()
        .filter(|page| !state.pages.contains_key(&page.descriptor().tile_morton()))
        .count();
    let new_bytes = decoded.iter().try_fold(0_u64, |sum, page| {
        let descriptor = page.descriptor();
        if state.pages.contains_key(&descriptor.tile_morton()) {
            Some(sum)
        } else {
            sum.checked_add(u64::from(descriptor.decoded_byte_length()))
        }
    });
    let new_bytes = new_bytes.ok_or_else(|| {
        MythCollisionRangeError::new(
            MythCollisionRangeErrorCode::BudgetExceeded,
            "MCS resident Page byte charge overflowed",
        )
    })?;
    while state.pages.len() + new_count > config.max_resident_pages as usize
        || state
            .resident_page_bytes
            .checked_add(new_bytes)
            .is_none_or(|bytes| bytes > config.max_resident_page_bytes)
    {
        let Some(key) = state
            .pages
            .iter()
            .filter(|(key, _)| state.page_pins.get(key).copied().unwrap_or(0) == 0)
            .min_by_key(|(_, cached)| cached.last_used)
            .map(|(key, _)| *key)
        else {
            return Err(MythCollisionRangeError::new(
                MythCollisionRangeErrorCode::BudgetExceeded,
                "pinned MCS Pages exhaust the resident budget",
            ));
        };
        let removed = state.pages.remove(&key).expect("selected Page exists");
        state.resident_page_bytes -= removed.decoded_bytes;
    }
    for page in decoded {
        let descriptor = page.descriptor();
        if state.pages.contains_key(&descriptor.tile_morton()) {
            continue;
        }
        let tick = next_tick(state);
        let decoded_bytes = u64::from(descriptor.decoded_byte_length());
        state.resident_page_bytes += decoded_bytes;
        state.pages.insert(
            descriptor.tile_morton(),
            CachedPage {
                page: Arc::clone(page),
                decoded_bytes,
                last_used: tick,
            },
        );
    }
    Ok(())
}

fn enforce_budgets(state: &mut RangeState, config: MythCollisionRangeConfig) {
    while state.shards.len() > config.max_resident_directory_shards as usize
        || state.resident_shard_bytes > config.max_resident_directory_bytes
    {
        let Some(id) = state
            .shards
            .iter()
            .filter(|(id, _)| state.shard_pins.get(id).copied().unwrap_or(0) == 0)
            .min_by_key(|(_, cached)| cached.last_used)
            .map(|(id, _)| *id)
        else {
            break;
        };
        if let Some(removed) = state.shards.remove(&id) {
            state.resident_shard_bytes -= removed.decoded_bytes;
        }
    }
    while state.pages.len() > config.max_resident_pages as usize
        || state.resident_page_bytes > config.max_resident_page_bytes
    {
        let Some(key) = state
            .pages
            .iter()
            .filter(|(key, _)| state.page_pins.get(key).copied().unwrap_or(0) == 0)
            .min_by_key(|(_, cached)| cached.last_used)
            .map(|(key, _)| *key)
        else {
            break;
        };
        if let Some(removed) = state.pages.remove(&key) {
            state.resident_page_bytes -= removed.decoded_bytes;
        }
    }
}

fn next_tick(state: &mut RangeState) -> u64 {
    state.access_tick = state.access_tick.saturating_add(1);
    state.access_tick
}

#[cfg(test)]
struct TestCommitHook {
    arrived: flume::Sender<()>,
    proceed: flume::Receiver<()>,
}

#[cfg(test)]
struct TestDemandHook {
    arrived: flume::Sender<()>,
    proceed: flume::Receiver<()>,
}

#[cfg(test)]
struct TestInvalidateEnterHook {
    entered: flume::Sender<()>,
}

#[cfg(test)]
struct TestRetireEnterHook {
    entered: flume::Sender<()>,
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod tests {
    use std::fmt::Write as _;
    use std::fs;
    use std::path::{Path, PathBuf};

    use myth_gaussian::collision::packed::{
        MYTH_COLLISION_PACKED_ALIGNMENT, MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES,
        MYTH_COLLISION_PACKED_HEADER_BYTES, MYTH_COLLISION_PACKED_MAGIC,
        MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES, MYTH_COLLISION_PACKED_VERSION,
        myth_collision_packed_index_digest,
    };
    use myth_resources::CharacterCollisionBounds;
    use sha2::{Digest, Sha256};
    use uuid::Uuid;

    use super::*;

    const LOCAL_SVO_MAGIC: [u8; 8] = *b"MCSLSV01";
    const SOURCE_DIGEST: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const RECIPE_DIGEST: &str = "2222222222222222222222222222222222222222222222222222222222222222";

    struct Fixture {
        bytes: Vec<u8>,
        index_digest: MythCollisionDigest,
        directory_offset: usize,
        page_offsets: [usize; 2],
    }

    struct FixtureFile {
        root: PathBuf,
        path: PathBuf,
    }

    impl FixtureFile {
        fn new(bytes: &[u8]) -> Self {
            let root = std::env::temp_dir().join(format!("myth-mcs-range-{}", Uuid::new_v4()));
            fs::create_dir_all(&root).unwrap();
            let path = root.join("scene.mcs");
            fs::write(&path, bytes).unwrap();
            Self { root, path }
        }

        fn reader_and_uri(&self) -> (AssetReaderVariant, String) {
            let source = self.path.to_string_lossy().into_owned();
            let reader = AssetReaderVariant::new(&source).unwrap();
            let uri = self
                .path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            (reader, uri)
        }
    }

    impl Drop for FixtureFile {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn align_up(value: u64) -> u64 {
        value.div_ceil(MYTH_COLLISION_PACKED_ALIGNMENT) * MYTH_COLLISION_PACKED_ALIGNMENT
    }

    fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn put_digest(bytes: &mut [u8], offset: usize, value: [u8; 32]) {
        bytes[offset..offset + 32].copy_from_slice(&value);
    }

    fn sha256(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    fn metadata_bytes(source_digest: &str) -> Vec<u8> {
        format!(
            concat!(
                "{{\"kind\":\"myth.collision-stream\",",
                "\"schemaVersion\":\"0.1\",",
                "\"coordinateSpace\":\"myth-render-local\",",
                "\"lattice\":{{\"origin\":[-12.8,-3.2,-12.8],",
                "\"voxelSize\":0.05,",
                "\"gridVoxelCount\":[512,192,512],",
                "\"leafVoxelsPerAxis\":4,",
                "\"tileBlocksPerAxis\":16,",
                "\"outsideGrid\":\"solid\"}},",
                "\"source\":{{\"kind\":\"myth.gaussian-stream\",",
                "\"indexSha256\":\"{}\",",
                "\"selectionProfile\":",
                "\"all-regions-finest-plus-always-resident-v1\"}},",
                "\"recipeSha256\":\"{}\"}}\n"
            ),
            source_digest, RECIPE_DIGEST
        )
        .into_bytes()
    }

    fn local_svo_page() -> Vec<u8> {
        let mut bytes = vec![0_u8; 32 + 5 * 4 + 8];
        bytes[0..8].copy_from_slice(&LOCAL_SVO_MAGIC);
        put_u16(&mut bytes, 8, 1);
        put_u16(&mut bytes, 10, 32);
        bytes[12] = 4;
        bytes[13] = 4;
        bytes[14] = 4;
        put_u32(&mut bytes, 16, 5);
        put_u32(&mut bytes, 20, 1);
        put_u32(&mut bytes, 32, 0x0100_0001);
        put_u32(&mut bytes, 36, 0x0100_0002);
        put_u32(&mut bytes, 40, 0x0100_0003);
        put_u32(&mut bytes, 44, 0x0100_0004);
        put_u32(&mut bytes, 48, 0);
        put_u64(&mut bytes, 52, 1);
        bytes
    }

    fn fixture() -> Fixture {
        fixture_with_source_digest(SOURCE_DIGEST)
    }

    fn fixture_with_source_digest(source_digest: &str) -> Fixture {
        let metadata = metadata_bytes(source_digest);
        let root_offset =
            align_up(MYTH_COLLISION_PACKED_HEADER_BYTES as u64 + metadata.len() as u64);
        let root_length = MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES as u64;
        let directory_offset = align_up(root_offset + root_length);
        let directory_length = 2 * MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u64;
        let page = local_svo_page();
        let first_page_offset = align_up(directory_offset + directory_length);
        let second_page_offset = align_up(first_page_offset + page.len() as u64);
        let file_length = second_page_offset + page.len() as u64;

        let mut directory = vec![0_u8; directory_length as usize];
        for (record_index, (tile_x, page_offset)) in
            [(0_u32, first_page_offset), (1_u32, second_page_offset)]
                .into_iter()
                .enumerate()
        {
            let record = record_index * MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES;
            put_u64(&mut directory, record, u64::from(tile_x));
            put_u32(&mut directory, record + 8, tile_x);
            directory[record + 20] = 2;
            directory[record + 21] = 0;
            put_u64(&mut directory, record + 24, page_offset);
            put_u32(&mut directory, record + 32, page.len() as u32);
            put_u32(&mut directory, record + 36, page.len() as u32);
            put_digest(&mut directory, record + 40, sha256(&page));
            put_u32(&mut directory, record + 72, 5);
            put_u32(&mut directory, record + 76, 1);
        }

        let mut root = vec![0_u8; root_length as usize];
        put_u64(&mut root, 0, 0);
        put_u64(&mut root, 8, 1);
        put_u64(&mut root, 16, directory_offset);
        put_u64(&mut root, 24, directory_length);
        put_u64(&mut root, 32, directory_length);
        put_u32(&mut root, 40, 2);
        put_u16(&mut root, 44, 0);
        put_u16(
            &mut root,
            46,
            MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u16,
        );
        put_digest(&mut root, 48, sha256(&directory));

        let mut header = [0_u8; MYTH_COLLISION_PACKED_HEADER_BYTES];
        header[0..8].copy_from_slice(&MYTH_COLLISION_PACKED_MAGIC);
        put_u16(&mut header, 8, MYTH_COLLISION_PACKED_VERSION);
        put_u16(&mut header, 10, MYTH_COLLISION_PACKED_HEADER_BYTES as u16);
        put_u16(
            &mut header,
            12,
            MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES as u16,
        );
        put_u16(&mut header, 14, MYTH_COLLISION_PACKED_ALIGNMENT as u16);
        put_u32(&mut header, 20, 1);
        put_u64(&mut header, 24, MYTH_COLLISION_PACKED_HEADER_BYTES as u64);
        put_u64(&mut header, 32, metadata.len() as u64);
        put_u64(&mut header, 40, root_offset);
        put_u64(&mut header, 48, root_length);
        put_u64(&mut header, 56, file_length);
        put_u64(&mut header, 64, 2);
        put_u64(&mut header, 72, 2);
        let index_digest = myth_collision_packed_index_digest(&header, &metadata, &root);

        let mut bytes = vec![0_u8; file_length as usize];
        bytes[..header.len()].copy_from_slice(&header);
        bytes[MYTH_COLLISION_PACKED_HEADER_BYTES
            ..MYTH_COLLISION_PACKED_HEADER_BYTES + metadata.len()]
            .copy_from_slice(&metadata);
        bytes[root_offset as usize..root_offset as usize + root.len()].copy_from_slice(&root);
        bytes[directory_offset as usize..directory_offset as usize + directory.len()]
            .copy_from_slice(&directory);
        bytes[first_page_offset as usize..first_page_offset as usize + page.len()]
            .copy_from_slice(&page);
        bytes[second_page_offset as usize..second_page_offset as usize + page.len()]
            .copy_from_slice(&page);
        Fixture {
            bytes,
            index_digest,
            directory_offset: directory_offset as usize,
            page_offsets: [first_page_offset as usize, second_page_offset as usize],
        }
    }

    /// Canonical fixture whose authenticated MGS source binding is selected
    /// by a Package test rather than by the range-manager fixture constant.
    pub(crate) fn packed_fixture_bytes_for_source(
        source_digest: MythCollisionDigest,
    ) -> (Vec<u8>, MythCollisionDigest) {
        let mut encoded = String::with_capacity(64);
        for byte in source_digest.bytes() {
            write!(&mut encoded, "{byte:02x}").expect("writing hexadecimal to String cannot fail");
        }
        let fixture = fixture_with_source_digest(&encoded);
        (fixture.bytes, fixture.index_digest)
    }

    async fn open_fixture(
        fixture: &Fixture,
        config: MythCollisionRangeConfig,
    ) -> (FixtureFile, MythCollisionRangeManager) {
        let file = FixtureFile::new(&fixture.bytes);
        let (reader, uri) = file.reader_and_uri();
        let manager = MythCollisionRangeManager::open(reader, uri, fixture.index_digest, config)
            .await
            .unwrap();
        (file, manager)
    }

    fn manager_with_generation(
        base: &MythCollisionRangeManager,
        initial_generation: u64,
    ) -> MythCollisionRangeManager {
        let config = base.inner.config;
        MythCollisionRangeManager {
            inner: Arc::new(MythCollisionRangeManagerInner {
                source_id: NEXT_COLLISION_SOURCE_ID.fetch_add(1, Ordering::Relaxed),
                reader: base.inner.reader.clone(),
                uri: base.inner.uri.clone(),
                index: Arc::clone(&base.inner.index),
                limits: base.inner.limits,
                config,
                source_generation: MythCollisionSourceGeneration::new(
                    base.inner.index.trusted_index_digest(),
                    initial_generation,
                )
                .unwrap(),
                published_budget: PublishedSnapshotBudget::new(config),
                operation: AsyncMutex::new(()),
                state: Mutex::new(RangeState::default()),
                commit_hook: Mutex::new(None),
                demand_hook: Mutex::new(None),
                invalidate_enter_hook: Mutex::new(None),
                retire_enter_hook: Mutex::new(None),
                page_admission_hook: Mutex::new(None),
            }),
        }
    }

    fn bounds(min_x: i64, max_x: i64) -> MythCollisionVoxelBounds {
        MythCollisionVoxelBounds::new([min_x, 0, 0], [max_x, 64, 64]).unwrap()
    }

    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        crate::server::get_asset_runtime().block_on(future)
    }

    #[test]
    fn open_authenticates_index_and_rejects_wrong_digest_or_file_length() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            assert_eq!(manager.index().trusted_index_digest(), fixture.index_digest);

            let constrained_file = FixtureFile::new(&fixture.bytes);
            let (reader, uri) = constrained_file.reader_and_uri();
            let constrained = MythCollisionRangeManager::open_constrained(
                reader,
                uri,
                fixture.index_digest,
                fixture.bytes.len() as u64,
                MythCollisionRangeConfig::default(),
            )
            .await
            .unwrap();
            assert_eq!(
                constrained.index().file_length(),
                fixture.bytes.len() as u64
            );

            let constrained_mismatch_file = FixtureFile::new(&fixture.bytes);
            let (reader, uri) = constrained_mismatch_file.reader_and_uri();
            let error = MythCollisionRangeManager::open_constrained(
                reader,
                uri,
                fixture.index_digest,
                fixture.bytes.len() as u64 + 1,
                MythCollisionRangeConfig::default(),
            )
            .await
            .unwrap_err();
            assert_eq!(error.code(), MythCollisionRangeErrorCode::Transport);

            let wrong_file = FixtureFile::new(&fixture.bytes);
            let (reader, uri) = wrong_file.reader_and_uri();
            let error = MythCollisionRangeManager::open(
                reader,
                uri,
                MythCollisionDigest::new([0x55; 32]),
                MythCollisionRangeConfig::default(),
            )
            .await
            .unwrap_err();
            assert_eq!(
                error.code(),
                MythCollisionRangeErrorCode::Wire(MythCollisionErrorCode::Integrity)
            );

            let mut extended = fixture.bytes.clone();
            extended.push(0);
            let extended_file = FixtureFile::new(&extended);
            let (reader, uri) = extended_file.reader_and_uri();
            let error = MythCollisionRangeManager::open(
                reader,
                uri,
                fixture.index_digest,
                MythCollisionRangeConfig::default(),
            )
            .await
            .unwrap_err();
            assert_eq!(error.code(), MythCollisionRangeErrorCode::Transport);
        });
    }

    #[test]
    fn completely_outside_demand_is_explicitly_not_a_streamed_empty_closure() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let outside = MythCollisionVoxelBounds::new([-128, 0, 0], [-64, 64, 64]).unwrap();
            let error = manager.demand(outside).unwrap_err();
            assert_eq!(
                error.code(),
                MythCollisionRangeErrorCode::UnsupportedOutsideDemand
            );
            assert_eq!(manager.stats().live_demands, 0);
            assert!(manager.inner.state.lock().shard_pins.is_empty());
        });
    }

    #[test]
    fn pending_observation_is_no_io_and_complete_resolve_coalesces_concurrent_work() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(63, 65)).unwrap();
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Pending
            ));
            assert_eq!(manager.stats().range_requests, 0);

            let first_manager = manager.clone();
            let first_demand = demand.clone();
            let second_manager = manager.clone();
            let second_demand = demand.clone();
            let (first, second) = futures::join!(
                async move { first_manager.resolve(&first_demand).await },
                async move { second_manager.resolve(&second_demand).await }
            );
            let first = first.unwrap();
            let second = second.unwrap();
            assert_eq!(first.tile_bounds().min().as_array(), [0, 0, 0]);
            assert_eq!(first.tile_bounds().max_exclusive(), [2, 1, 1]);
            assert_eq!(second.tile_bounds(), first.tile_bounds());
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Ready(_)
            ));
            let stats = manager.stats();
            assert_eq!(
                stats.range_requests, 2,
                "one Shard read plus one merged Page read"
            );
            assert_eq!(stats.coalesced_resources, 1);
            assert_eq!(stats.resident_pages, 2);

            let token = demand.token();
            drop(demand);
            assert!(matches!(
                manager.observe(token),
                MythCollisionRangeObservation::Missing
            ));
        });
    }

    #[test]
    fn page_integrity_failure_never_partially_publishes_or_pins() {
        let mut fixture = fixture();
        fixture.bytes[fixture.page_offsets[1] + 40] ^= 0x80;
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 128)).unwrap();
            let error = manager.resolve(&demand).await.unwrap_err();
            assert_eq!(
                error.code(),
                MythCollisionRangeErrorCode::Wire(MythCollisionErrorCode::Integrity)
            );
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Failed(_)
            ));
            let state = manager.inner.state.lock();
            assert!(state.page_pins.is_empty());
            assert!(state.shard_pins.is_empty());
            assert!(state.pages.is_empty());
            assert!(
                state
                    .demands
                    .get(&demand.token().demand_id)
                    .unwrap()
                    .snapshot
                    .is_none()
            );
        });
    }

    #[test]
    fn nonzero_padding_inside_a_coalesced_page_read_is_rejected() {
        let mut fixture = fixture();
        let page_end = fixture.page_offsets[0] + local_svo_page().len();
        assert!(page_end < fixture.page_offsets[1]);
        fixture.bytes[page_end] = 0x7f;
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 128)).unwrap();
            let error = manager.resolve(&demand).await.unwrap_err();
            assert_eq!(
                error.code(),
                MythCollisionRangeErrorCode::Wire(MythCollisionErrorCode::NonCanonical)
            );
            assert!(manager.inner.state.lock().pages.is_empty());
        });
    }

    #[test]
    fn coalesced_selected_pages_allow_a_nonselected_nonzero_page_in_the_gap() {
        let first = MythCollisionByteRange::new(0, 60).unwrap();
        let third = MythCollisionByteRange::new(128, 60).unwrap();
        let group = CoalescedRange {
            range: MythCollisionByteRange::new(0, 188).unwrap(),
            items: vec![
                RangeItem {
                    value: (),
                    range: first,
                },
                RangeItem {
                    value: (),
                    range: third,
                },
            ],
        };
        let mut bytes = vec![0_u8; 188];
        // A is selected at 0..60, B is a non-selected nonzero Page at
        // 64..124, and C is selected at 128..188. Only A's 60..64 tail is
        // padding attributable to a selected resource.
        bytes[64..124].fill(0xa5);
        validate_coalesced_zero_gaps(&bytes, &group).unwrap();

        bytes[60] = 1;
        assert_eq!(
            validate_coalesced_zero_gaps(&bytes, &group)
                .unwrap_err()
                .code(),
            MythCollisionRangeErrorCode::Wire(MythCollisionErrorCode::NonCanonical)
        );
    }

    #[test]
    fn directory_integrity_failure_stops_before_page_discovery() {
        let mut fixture = fixture();
        fixture.bytes[fixture.directory_offset + 8] ^= 1;
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 64)).unwrap();
            let error = manager.resolve(&demand).await.unwrap_err();
            assert_eq!(
                error.code(),
                MythCollisionRangeErrorCode::Wire(MythCollisionErrorCode::Integrity)
            );
            let state = manager.inner.state.lock();
            assert!(state.shards.is_empty());
            assert!(state.pages.is_empty());
            assert!(state.shard_pins.is_empty());
            assert!(state.page_pins.is_empty());
        });
    }

    #[test]
    fn pinned_page_blocks_admission_then_unpinned_lru_is_evicted() {
        let fixture = fixture();
        block_on(async {
            let config = MythCollisionRangeConfig {
                max_resident_pages: 1,
                max_demand_pages: 1,
                ..MythCollisionRangeConfig::default()
            };
            let (_file, manager) = open_fixture(&fixture, config).await;
            let first = manager.demand(bounds(0, 64)).unwrap();
            manager.resolve(&first).await.unwrap();
            assert!(manager.inner.state.lock().pages.contains_key(&0));

            let blocked = manager.demand(bounds(64, 128)).unwrap();
            let error = manager.resolve(&blocked).await.unwrap_err();
            assert_eq!(error.code(), MythCollisionRangeErrorCode::BudgetExceeded);
            assert!(manager.inner.state.lock().pages.contains_key(&0));
            drop(blocked);
            drop(first);

            let replacement = manager.demand(bounds(64, 128)).unwrap();
            manager.resolve(&replacement).await.unwrap();
            let state = manager.inner.state.lock();
            assert!(!state.pages.contains_key(&0));
            assert!(state.pages.contains_key(&1));
            assert_eq!(state.pages.len(), 1);
        });
    }

    #[test]
    fn invalidate_rejects_a_late_authenticated_result_and_releases_pins() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 64)).unwrap();
            let (arrived_tx, arrived_rx) = flume::bounded(1);
            let (proceed_tx, proceed_rx) = flume::bounded(1);
            manager.inner.commit_hook.lock().replace(TestCommitHook {
                arrived: arrived_tx,
                proceed: proceed_rx,
            });

            let resolving_manager = manager.clone();
            let resolving_demand = demand.clone();
            let resolving = async move { resolving_manager.resolve(&resolving_demand).await };
            let invalidating = async {
                arrived_rx.recv_async().await.unwrap();
                assert_eq!(manager.invalidate().unwrap(), 2);
                proceed_tx.send(()).unwrap();
            };
            let (result, ()) = futures::join!(resolving, invalidating);
            assert_eq!(
                result.unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
            let state = manager.inner.state.lock();
            assert!(state.shards.is_empty());
            assert!(state.pages.is_empty());
            assert!(state.shard_pins.is_empty());
            assert!(state.page_pins.is_empty());
        });
    }

    #[test]
    fn invalidate_remains_a_refresh_and_admits_the_next_generation() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let old = manager.demand(bounds(0, 64)).unwrap();
            assert_eq!(manager.invalidate().unwrap(), 2);
            assert!(!manager.is_retired());
            assert!(matches!(
                old.observe(),
                MythCollisionRangeObservation::Stale
            ));

            let current = manager.demand(bounds(0, 64)).unwrap();
            let snapshot = manager.resolve(&current).await.unwrap();
            assert_eq!(snapshot.captured_generation(), 2);
            assert!(matches!(
                current.observe(),
                MythCollisionRangeObservation::Ready(_)
            ));
        });
    }

    #[test]
    fn invalidate_generation_exhaustion_terminally_retires_and_cleans() {
        let fixture = fixture();
        block_on(async {
            let (_file, base) = open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let manager = manager_with_generation(&base, u64::MAX - 1);
            let demand = manager.demand(bounds(0, 64)).unwrap();
            assert!(!manager.inner.state.lock().shard_pins.is_empty());

            assert_eq!(
                manager.invalidate().unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            assert!(manager.is_retired());
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
            assert_eq!(
                manager.demand(bounds(0, 64)).unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            let state = manager.inner.state.lock();
            assert!(state.cancellation.is_cancelled());
            assert!(state.shard_pins.is_empty());
            assert!(state.page_pins.is_empty());
            assert!(state.shards.is_empty());
            assert!(state.pages.is_empty());
        });
    }

    #[test]
    fn retire_is_idempotent_terminal_and_poisons_retained_publication() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let manager_clone = manager.clone();
            let demand = manager.demand(bounds(0, 64)).unwrap();
            let snapshot = manager.resolve(&demand).await.unwrap();
            assert_eq!(manager.stats().published_snapshots, 1);

            manager.retire();
            assert!(manager.is_retired());
            assert!(manager_clone.is_retired());
            let retired_generation = manager.inner.source_generation.current();
            manager_clone.retire();
            assert_eq!(
                manager.inner.source_generation.current(),
                retired_generation,
                "idempotent retirement must not consume another generation"
            );
            assert_eq!(
                manager.demand(bounds(0, 64)).unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            assert_eq!(
                manager.invalidate().unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
            assert_eq!(
                manager.resolve(&demand).await.unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            assert_eq!(
                snapshot.is_solid_at(Vec3::new(-12.79, -3.19, -12.79)),
                Err(CharacterCollisionQueryError::Unavailable)
            );

            {
                let state = manager.inner.state.lock();
                let record = state.demands.get(&demand.token().demand_id).unwrap();
                assert_eq!(record.state, MythCollisionRangeDemandState::Stale);
                assert!(record.snapshot.is_none());
                assert!(state.shards.is_empty());
                assert!(state.pages.is_empty());
                assert!(state.shard_pins.is_empty());
                assert!(state.page_pins.is_empty());
                assert_eq!(state.resident_shard_bytes, 0);
                assert_eq!(state.resident_page_bytes, 0);
            }
            assert_eq!(
                manager.stats().published_snapshots,
                1,
                "an external snapshot clone retains only its own budget lease"
            );
            drop(snapshot);
            assert_eq!(manager.stats().published_snapshots, 0);
            drop(demand);
            assert_eq!(manager.stats().live_demands, 0);
        });
    }

    #[test]
    fn retire_still_cleans_state_after_generation_exhaustion() {
        let source =
            MythCollisionSourceGeneration::new(MythCollisionDigest::new([0x7a; 32]), u64::MAX - 1)
                .unwrap();
        assert_eq!(
            source.invalidate(),
            Err(MythCollisionSnapshotError::GenerationExhausted)
        );
        assert_eq!(source.current(), u64::MAX);

        let mut state = RangeState::default();
        state
            .shard_pins
            .insert(MythCollisionDirectoryShardId::new(3), 1);
        state.page_pins.insert(9, 1);
        state.resident_shard_bytes = 17;
        state.resident_page_bytes = 19;
        retire_range_state(&mut state, &source);

        assert!(state.retired);
        assert!(state.cancellation.is_cancelled());
        assert!(state.shard_pins.is_empty());
        assert!(state.page_pins.is_empty());
        assert_eq!(state.resident_shard_bytes, 0);
        assert_eq!(state.resident_page_bytes, 0);
        retire_range_state(&mut state, &source);
        assert_eq!(source.current(), u64::MAX);
    }

    #[test]
    fn demand_and_retire_share_one_terminal_linearization_lock() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let (demand_arrived_tx, demand_arrived_rx) = flume::bounded(1);
            let (demand_proceed_tx, demand_proceed_rx) = flume::bounded(1);
            manager.inner.demand_hook.lock().replace(TestDemandHook {
                arrived: demand_arrived_tx,
                proceed: demand_proceed_rx,
            });
            let demand_manager = manager.clone();
            let demand_thread = std::thread::spawn(move || demand_manager.demand(bounds(0, 64)));
            demand_arrived_rx.recv().unwrap();

            let (retire_entered_tx, retire_entered_rx) = flume::bounded(1);
            manager
                .inner
                .retire_enter_hook
                .lock()
                .replace(TestRetireEnterHook {
                    entered: retire_entered_tx,
                });
            let retire_manager = manager.clone();
            let retire_thread = std::thread::spawn(move || retire_manager.retire());
            retire_entered_rx.recv().unwrap();

            // Demand owns the shared state lock and therefore linearizes
            // first. Retirement must still stale and unpin it before return.
            demand_proceed_tx.send(()).unwrap();
            let demand = demand_thread.join().unwrap().unwrap();
            retire_thread.join().unwrap();
            assert!(manager.is_retired());
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
            assert_eq!(
                manager.demand(bounds(0, 64)).unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            let state = manager.inner.state.lock();
            assert!(state.shard_pins.is_empty());
            assert!(state.page_pins.is_empty());
            assert_eq!(
                state.demands.get(&demand.token().demand_id).unwrap().state,
                MythCollisionRangeDemandState::Stale
            );
        });
    }

    #[test]
    fn retire_rejects_a_late_authenticated_result_and_clears_cache() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 64)).unwrap();
            let (arrived_tx, arrived_rx) = flume::bounded(1);
            let (proceed_tx, proceed_rx) = flume::bounded(1);
            manager.inner.commit_hook.lock().replace(TestCommitHook {
                arrived: arrived_tx,
                proceed: proceed_rx,
            });

            let resolving_manager = manager.clone();
            let resolving_demand = demand.clone();
            let resolving = async move { resolving_manager.resolve(&resolving_demand).await };
            let retiring = async {
                arrived_rx.recv_async().await.unwrap();
                manager.retire();
                proceed_tx.send(()).unwrap();
            };
            let (result, ()) = futures::join!(resolving, retiring);
            assert_eq!(
                result.unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
            let state = manager.inner.state.lock();
            assert!(state.retired);
            assert!(state.shards.is_empty());
            assert!(state.pages.is_empty());
            assert!(state.shard_pins.is_empty());
            assert!(state.page_pins.is_empty());
        });
    }

    #[test]
    fn demand_and_invalidate_share_one_linearization_lock() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let (demand_arrived_tx, demand_arrived_rx) = flume::bounded(1);
            let (demand_proceed_tx, demand_proceed_rx) = flume::bounded(1);
            manager.inner.demand_hook.lock().replace(TestDemandHook {
                arrived: demand_arrived_tx,
                proceed: demand_proceed_rx,
            });
            let demand_manager = manager.clone();
            let demand_thread = std::thread::spawn(move || demand_manager.demand(bounds(0, 64)));
            demand_arrived_rx.recv().unwrap();

            let (invalidate_entered_tx, invalidate_entered_rx) = flume::bounded(1);
            manager
                .inner
                .invalidate_enter_hook
                .lock()
                .replace(TestInvalidateEnterHook {
                    entered: invalidate_entered_tx,
                });
            let invalidate_manager = manager.clone();
            let invalidate_thread =
                std::thread::spawn(move || invalidate_manager.invalidate().unwrap());
            invalidate_entered_rx.recv().unwrap();

            // Demand still owns the shared state lock. Invalidate has entered
            // but cannot advance the source generation until this insertion
            // and its pins become visible under that same lock.
            demand_proceed_tx.send(()).unwrap();
            let demand = demand_thread.join().unwrap().unwrap();
            assert_eq!(invalidate_thread.join().unwrap(), 2);
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
            let state = manager.inner.state.lock();
            assert!(state.shard_pins.is_empty());
            assert!(state.page_pins.is_empty());
            assert_eq!(
                state.demands.get(&demand.token().demand_id).unwrap().state,
                MythCollisionRangeDemandState::Stale
            );
        });
    }

    #[test]
    fn invalidate_between_page_decode_and_admission_rejects_old_cache_result() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 64)).unwrap();
            let (arrived_tx, arrived_rx) = flume::bounded(1);
            let (proceed_tx, proceed_rx) = flume::bounded(1);
            manager
                .inner
                .page_admission_hook
                .lock()
                .replace(TestCommitHook {
                    arrived: arrived_tx,
                    proceed: proceed_rx,
                });

            let resolving_manager = manager.clone();
            let resolving_demand = demand.clone();
            let resolving = async move { resolving_manager.resolve(&resolving_demand).await };
            let invalidating = async {
                arrived_rx.recv_async().await.unwrap();
                assert_eq!(manager.invalidate().unwrap(), 2);
                proceed_tx.send(()).unwrap();
            };
            let (result, ()) = futures::join!(resolving, invalidating);
            assert_eq!(
                result.unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            let state = manager.inner.state.lock();
            assert!(state.pages.is_empty());
            assert!(state.page_pins.is_empty());
            drop(state);
            assert!(matches!(
                demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
        });
    }

    #[test]
    fn retire_between_page_decode_and_admission_rejects_cache_and_publication() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let old_demand = manager.demand(bounds(0, 64)).unwrap();
            let old_snapshot = manager.resolve(&old_demand).await.unwrap();
            assert_eq!(manager.stats().published_snapshots, 1);

            let pending_demand = manager.demand(bounds(64, 128)).unwrap();
            let (arrived_tx, arrived_rx) = flume::bounded(1);
            let (proceed_tx, proceed_rx) = flume::bounded(1);
            manager
                .inner
                .page_admission_hook
                .lock()
                .replace(TestCommitHook {
                    arrived: arrived_tx,
                    proceed: proceed_rx,
                });

            let resolving_manager = manager.clone();
            let resolving_demand = pending_demand.clone();
            let resolving = async move { resolving_manager.resolve(&resolving_demand).await };
            let retiring = async {
                arrived_rx.recv_async().await.unwrap();
                manager.retire();
                proceed_tx.send(()).unwrap();
            };
            let (result, ()) = futures::join!(resolving, retiring);
            assert_eq!(
                result.unwrap_err().code(),
                MythCollisionRangeErrorCode::StaleGeneration
            );
            assert!(matches!(
                old_demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
            assert!(matches!(
                pending_demand.observe(),
                MythCollisionRangeObservation::Stale
            ));
            assert_eq!(
                old_snapshot.is_solid_at(Vec3::new(-12.79, -3.19, -12.79)),
                Err(CharacterCollisionQueryError::Unavailable)
            );

            {
                let state = manager.inner.state.lock();
                assert!(state.retired);
                assert!(state.shards.is_empty());
                assert!(state.pages.is_empty());
                assert!(state.shard_pins.is_empty());
                assert!(state.page_pins.is_empty());
                assert_eq!(state.resident_shard_bytes, 0);
                assert_eq!(state.resident_page_bytes, 0);
                assert!(state.demands.values().all(|record| {
                    record.state == MythCollisionRangeDemandState::Stale
                        && record.snapshot.is_none()
                }));
            }
            assert_eq!(
                manager.stats().published_snapshots,
                1,
                "only the externally retained old snapshot keeps its budget lease"
            );
            drop(old_snapshot);
            assert_eq!(manager.stats().published_snapshots, 0);
        });
    }

    #[test]
    fn published_budget_follows_external_wrapper_clones_after_demand_drop() {
        let fixture = fixture();
        block_on(async {
            let config = MythCollisionRangeConfig {
                max_published_snapshots: 1,
                max_published_snapshot_pages: 1,
                max_published_snapshot_bytes: local_svo_page().len() as u64,
                max_published_snapshot_tiles: 1,
                ..MythCollisionRangeConfig::default()
            };
            let (_file, manager) = open_fixture(&fixture, config).await;
            let first_demand = manager.demand(bounds(0, 64)).unwrap();
            let first = manager.resolve(&first_demand).await.unwrap();
            let external_clone = first.clone();
            assert!(first.shares_storage_with(&external_clone));
            assert_eq!(manager.stats().published_snapshots, 1);
            assert_eq!(
                Arc::strong_count(&manager.inner.state.lock().pages.get(&0).unwrap().page),
                2,
                "cache and published snapshot must share one decoded Page allocation"
            );

            let overlapping = manager.demand(bounds(0, 64)).unwrap();
            assert_eq!(
                manager.resolve(&overlapping).await.unwrap_err().code(),
                MythCollisionRangeErrorCode::BudgetExceeded
            );
            drop(overlapping);
            drop(first_demand);
            drop(first);
            assert_eq!(manager.stats().published_snapshots, 1);

            let still_blocked = manager.demand(bounds(0, 64)).unwrap();
            assert_eq!(
                manager.resolve(&still_blocked).await.unwrap_err().code(),
                MythCollisionRangeErrorCode::BudgetExceeded
            );
            drop(still_blocked);
            drop(external_clone);
            assert_eq!(manager.stats().published_snapshots, 0);

            let replacement = manager.demand(bounds(0, 64)).unwrap();
            let replacement_snapshot = manager.resolve(&replacement).await.unwrap();
            assert_eq!(manager.stats().published_snapshots, 1);
            drop(replacement_snapshot);
            drop(replacement);
            assert_eq!(manager.stats().published_snapshots, 0);
        });
    }

    #[test]
    fn live_demand_budget_rejects_before_adding_any_new_pin() {
        let fixture = fixture();
        block_on(async {
            let config = MythCollisionRangeConfig {
                max_live_demands: 1,
                ..MythCollisionRangeConfig::default()
            };
            let (_file, manager) = open_fixture(&fixture, config).await;
            let first = manager.demand(bounds(0, 64)).unwrap();
            let pins_before = manager.inner.state.lock().shard_pins.clone();
            assert_eq!(
                manager.demand(bounds(64, 128)).unwrap_err().code(),
                MythCollisionRangeErrorCode::BudgetExceeded
            );
            assert_eq!(manager.inner.state.lock().shard_pins, pins_before);
            drop(first);
        });
    }

    #[test]
    fn dropping_manager_poison_generation_for_retained_guarded_snapshot() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 64)).unwrap();
            let snapshot = manager.resolve(&demand).await.unwrap();
            let clone = snapshot.clone();
            assert!(snapshot.shares_storage_with(&clone));
            drop(demand);
            drop(manager);
            assert_eq!(
                snapshot.is_solid_at(Vec3::new(-12.79, -3.19, -12.79)),
                Err(CharacterCollisionQueryError::Unavailable)
            );
            assert_eq!(
                clone.vertical_capsule_overlap(
                    Vec3::ZERO,
                    VerticalCapsule {
                        radius: 0.25,
                        half_height: 0.5,
                    }
                ),
                Err(CharacterCollisionQueryError::Unavailable)
            );
        });
    }

    #[test]
    fn invalid_config_rejects_demand_limits_larger_than_residency() {
        let fixture = fixture();
        block_on(async {
            let file = FixtureFile::new(&fixture.bytes);
            let (reader, uri) = file.reader_and_uri();
            let config = MythCollisionRangeConfig {
                max_resident_pages: 1,
                max_demand_pages: 2,
                ..MythCollisionRangeConfig::default()
            };
            let error = MythCollisionRangeManager::open(reader, uri, fixture.index_digest, config)
                .await
                .unwrap_err();
            assert_eq!(error.code(), MythCollisionRangeErrorCode::InvalidConfig);
        });
    }

    #[test]
    fn token_resolution_after_final_demand_drop_is_missing_without_io() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 64)).unwrap();
            let token = demand.token();
            let before = manager.stats();
            drop(demand);
            let error = manager.resolve_token(token).await.unwrap_err();
            assert_eq!(error.code(), MythCollisionRangeErrorCode::MissingDemand);
            let after = manager.stats();
            assert_eq!(after.range_requests, before.range_requests);
            assert_eq!(after.live_demands, 0);
            assert!(manager.inner.state.lock().shard_pins.is_empty());
        });
    }

    #[test]
    fn dropping_in_flight_token_demand_unpins_and_rejects_late_publication() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let demand = manager.demand(bounds(0, 64)).unwrap();
            let token = demand.token();
            let (arrived_tx, arrived_rx) = flume::bounded(1);
            let (proceed_tx, proceed_rx) = flume::bounded(1);
            manager.inner.commit_hook.lock().replace(TestCommitHook {
                arrived: arrived_tx,
                proceed: proceed_rx,
            });
            let resolver = manager.clone();
            let resolving = async move { resolver.resolve_token(token).await };
            let dropping_manager = manager.clone();
            let dropping = async move {
                arrived_rx.recv_async().await.unwrap();
                drop(demand);
                assert_eq!(dropping_manager.stats().live_demands, 0);
                assert!(dropping_manager.inner.state.lock().shard_pins.is_empty());
                proceed_tx.send(()).unwrap();
            };
            let (result, ()) = futures::join!(resolving, dropping);
            assert_eq!(
                result.unwrap_err().code(),
                MythCollisionRangeErrorCode::MissingDemand
            );
            assert_eq!(manager.stats().published_snapshots, 0);
        });
    }

    #[test]
    fn queued_demands_unlink_in_constant_time_and_start_one_worker() {
        let fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&fixture, MythCollisionRangeConfig::default()).await;
            let (first, starts_first) = manager.register_demand(bounds(0, 64), true).unwrap();
            let (middle, starts_middle) = manager.register_demand(bounds(64, 128), true).unwrap();
            let (last, starts_last) = manager.register_demand(bounds(0, 128), true).unwrap();
            assert!(starts_first);
            assert!(!starts_middle && !starts_last);
            let first_id = first.token().demand_id;
            let middle_id = middle.token().demand_id;
            let last_id = last.token().demand_id;
            drop(middle);
            {
                let state = manager.inner.state.lock();
                assert_eq!(state.pending_head, Some(first_id));
                assert_eq!(state.pending_tail, Some(last_id));
                assert_eq!(state.demands[&first_id].pending_next, Some(last_id));
                assert_eq!(state.demands[&last_id].pending_prev, Some(first_id));
                assert!(!state.demands.contains_key(&middle_id));
            }
            assert_eq!(
                manager.inner.take_pending_or_stop().unwrap().demand_id,
                first_id
            );
            assert_eq!(
                manager.inner.take_pending_or_stop().unwrap().demand_id,
                last_id
            );
            assert!(manager.inner.take_pending_or_stop().is_none());
            assert!(!manager.inner.state.lock().worker_running);
            drop(first);
            drop(last);
        });
    }

    #[test]
    fn planned_background_worker_publishes_once_and_wrong_source_token_is_rejected() {
        let first_fixture = fixture();
        block_on(async {
            let (_file, manager) =
                open_fixture(&first_fixture, MythCollisionRangeConfig::default()).await;
            let local = CharacterCollisionBounds::new(
                Vec3::new(-12.7, -3.1, -12.7),
                Vec3::new(-9.7, -0.1, -9.7),
            )
            .unwrap();
            let plan =
                MythCollisionCoveragePlan::for_closed_local_bounds(manager.index(), local, 0)
                    .unwrap()
                    .unwrap();
            let (demand, worker) = manager.request_background(&plan).unwrap();
            worker.unwrap().run_queued_demands().await;
            let snapshot = match manager.observe(demand.token()) {
                MythCollisionRangeObservation::Ready(snapshot) => snapshot,
                other => panic!("expected ready background demand, got {other:?}"),
            };
            assert!(snapshot.tile_bounds().contains(plan.tile_bounds().min()));

            let second_fixture = fixture();
            let (_second_file, second) =
                open_fixture(&second_fixture, MythCollisionRangeConfig::default()).await;
            let error = second.resolve_token(demand.token()).await.unwrap_err();
            assert_eq!(error.code(), MythCollisionRangeErrorCode::SourceMismatch);
            assert_eq!(second.stats().live_demands, 0);
        });
    }

    fn _assert_path_is_send_sync(_: &Path) {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MythCollisionRangeManager>();
        assert_send_sync::<MythCollisionRangeDemand>();
    }
}
