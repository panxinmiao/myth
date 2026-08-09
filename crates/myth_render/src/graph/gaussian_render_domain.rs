//! Submission-transactional GPU residency for Gaussian asset pages.
//!
//! The domain is owned by the renderer rather than by one render graph. A graph
//! attempt works against an overlay and publishes it only after queue submission
//! succeeds. This keeps retries and abandoned surface-acquire attempts from
//! aging, replacing, or evicting persistent GPU data.

use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

use crate::core::gpu::Tracked;
use myth_resources::GaussianAssetHandle;
use myth_resources::gaussian_splat::GaussianSourcePageKey;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::Key;
use smallvec::SmallVec;

/// Physical source decoder selected by the Gaussian preprocess pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub(crate) enum GaussianSourceKind {
    MythPackedV1 = 0,
    CodebookQ16 = 1,
}

impl GaussianSourceKind {
    pub(crate) const ALL: [Self; 2] = [Self::MythPackedV1, Self::CodebookQ16];

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

/// Identity of a format-native table that may be shared by several pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GaussianSharedTableIdentity {
    pub(crate) source_kind: GaussianSourceKind,
    pub(crate) table_identity: u64,
}

/// Persistent compact GPU payload for one independently resident source page.
#[derive(Clone)]
pub(crate) struct GaussianGpuPage {
    pub(crate) source_kind: GaussianSourceKind,
    pub(crate) point_count: u32,
    pub(crate) source_points: Arc<Tracked<wgpu::Buffer>>,
    pub(crate) source_tables: Arc<Tracked<wgpu::Buffer>>,
    pub(crate) source_points_size: u64,
    pub(crate) source_tables_size: u64,
    pub(crate) shared_table_identity: Option<GaussianSharedTableIdentity>,
}

/// Stable identity of one physical GPU buffer retained by the residency domain.
///
/// Callers should use the identity assigned by their GPU resource wrapper. The
/// same identifier and byte size may be charged by several pages when, for
/// example, they share one Codebook-Q16 table buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct GaussianPhysicalBufferId(u64);

impl GaussianPhysicalBufferId {
    #[must_use]
    pub(crate) const fn new(value: u64) -> Self {
        Self(value)
    }

    #[must_use]
    pub(crate) const fn get(self) -> u64 {
        self.0
    }
}

/// Exact retained-byte charge for a physical GPU buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GaussianPhysicalBufferCharge {
    pub(crate) id: GaussianPhysicalBufferId,
    pub(crate) bytes: u64,
}

impl GaussianPhysicalBufferCharge {
    #[must_use]
    pub(crate) const fn new(id: GaussianPhysicalBufferId, bytes: u64) -> Self {
        Self { id, bytes }
    }
}

/// Residency and upload limits for the Gaussian renderer-owned domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedGaussianResidencyPolicy {
    pub(crate) high_water_bytes: u64,
    pub(crate) low_water_bytes: u64,
    pub(crate) upload_bytes_per_attempt: u64,
    pub(crate) upload_pages_per_attempt: u32,
    pub(crate) unused_seconds_ttl: f64,
}

impl ResolvedGaussianResidencyPolicy {
    #[must_use]
    pub(crate) const fn new(
        high_water_bytes: u64,
        low_water_bytes: u64,
        upload_bytes_per_attempt: u64,
        upload_pages_per_attempt: u32,
        unused_seconds_ttl: f64,
    ) -> Self {
        assert!(
            low_water_bytes <= high_water_bytes,
            "Gaussian residency low watermark must not exceed its high watermark"
        );
        assert!(
            unused_seconds_ttl >= 0.0,
            "Gaussian residency TTL must be non-negative"
        );
        Self {
            high_water_bytes,
            low_water_bytes,
            upload_bytes_per_attempt,
            upload_pages_per_attempt,
            unused_seconds_ttl,
        }
    }
}

impl Default for ResolvedGaussianResidencyPolicy {
    fn default() -> Self {
        Self::from(crate::settings::GaussianResidencyPolicy::default())
    }
}

impl From<crate::settings::GaussianResidencyPolicy> for ResolvedGaussianResidencyPolicy {
    fn from(policy: crate::settings::GaussianResidencyPolicy) -> Self {
        let high_water_bytes = policy.gpu_source_budget_bytes;
        let low_water_bytes = high_water_bytes.saturating_mul(3) / 4;
        #[cfg(target_arch = "wasm32")]
        let (upload_pages_per_attempt, unused_seconds_ttl) = (64, 3.0);
        #[cfg(not(target_arch = "wasm32"))]
        let (upload_pages_per_attempt, unused_seconds_ttl) = (256, 5.0);
        Self::new(
            high_water_bytes,
            low_water_bytes,
            policy.upload_budget_bytes_per_frame,
            upload_pages_per_attempt,
            unused_seconds_ttl,
        )
    }
}

/// Statistics from the last submitted Gaussian residency transaction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GaussianResidencyTelemetry {
    pub(crate) frame: u64,
    pub(crate) resident_pages: u64,
    pub(crate) resident_bytes: u64,
    pub(crate) requested_pages: u64,
    pub(crate) requested_bytes: u64,
    pub(crate) missing_pages: u64,
    pub(crate) missing_bytes: u64,
    pub(crate) uploaded_pages: u64,
    pub(crate) uploaded_bytes: u64,
    pub(crate) evicted_pages: u64,
    pub(crate) evicted_bytes: u64,
    pub(crate) over_budget: bool,
}

/// Whether an observed source can reuse its committed page residency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GaussianSourceObservation {
    Reused,
    Replacement,
}

/// Result of requesting one page for the current graph attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GaussianPageRequest<P> {
    /// The page is resident; the cloned payload is safe to use this attempt.
    Resident(P),
    /// The upload budget reserved this missing page.
    UploadAllowed { upload_bytes: u64 },
    /// Another request in this attempt owns the upload reservation.
    ///
    /// The caller must not upload a duplicate. A later attempt will observe
    /// the page after the owner publishes and this transaction is submitted.
    PendingUpload,
    /// The page is missing and this attempt's upload budget is exhausted.
    Deferred,
}

/// Invalid publication of a page payload into an attempt overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GaussianPagePublishError {
    UnobservedSource,
    UploadNotReserved,
    AlreadyPublished,
    InvalidChargeCount,
    ZeroByteCharge,
    DuplicatePhysicalBuffer,
}

impl fmt::Display for GaussianPagePublishError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::UnobservedSource => "Gaussian page source was not observed by this attempt",
            Self::UploadNotReserved => "Gaussian page upload was not reserved by this attempt",
            Self::AlreadyPublished => "Gaussian page was already published by this attempt",
            Self::InvalidChargeCount => "Gaussian page must charge one or two physical buffers",
            Self::ZeroByteCharge => "Gaussian physical buffer charge must be non-zero",
            Self::DuplicatePhysicalBuffer => {
                "Gaussian page cannot charge the same physical buffer twice"
            }
        })
    }
}

/// Failure to publish one graph attempt after queue submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GaussianAttemptCommitError {
    StaleAttempt,
    NonMonotonicFrame,
    PhysicalBufferSizeMismatch {
        id: GaussianPhysicalBufferId,
        resident_bytes: u64,
        attempted_bytes: u64,
    },
}

impl fmt::Display for GaussianAttemptCommitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StaleAttempt => {
                formatter.write_str("Gaussian residency changed after this graph attempt began")
            }
            Self::NonMonotonicFrame => formatter
                .write_str("Gaussian residency attempts must commit in non-decreasing frame order"),
            Self::PhysicalBufferSizeMismatch {
                id,
                resident_bytes,
                attempted_bytes,
            } => write!(
                formatter,
                "Gaussian physical buffer {} was charged as both {resident_bytes} and {attempted_bytes} bytes",
                id.get()
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PageKey {
    source: GaussianAssetHandle,
    page: GaussianSourcePageKey,
}

#[derive(Clone)]
struct ResidentPage<P> {
    payload: P,
    charges: SmallVec<[GaussianPhysicalBufferCharge; 2]>,
    last_submitted_use_frame: u64,
    last_submitted_use_seconds: f64,
}

struct ResidentSource<P> {
    identity: u64,
    version: u32,
    last_submitted_observation_seconds: f64,
    pages: FxHashMap<GaussianSourcePageKey, ResidentPage<P>>,
    membership_revision: u64,
    membership_snapshot: Option<(u64, Arc<[GaussianSourcePageKey]>)>,
}

impl<P> ResidentSource<P> {
    fn invalidate_membership(&mut self) {
        self.membership_revision = self
            .membership_revision
            .checked_add(1)
            .expect("Gaussian source membership revision overflowed");
    }

    fn membership_snapshot(&mut self) -> Arc<[GaussianSourcePageKey]> {
        if let Some((revision, snapshot)) = &self.membership_snapshot
            && *revision == self.membership_revision
        {
            return Arc::clone(snapshot);
        }

        let mut pages = self.pages.keys().copied().collect::<Vec<_>>();
        pages.sort_unstable();
        let snapshot = Arc::<[GaussianSourcePageKey]>::from(pages);
        self.membership_snapshot = Some((self.membership_revision, Arc::clone(&snapshot)));
        snapshot
    }
}

#[derive(Clone, Copy)]
struct PhysicalBufferState {
    bytes: u64,
    page_references: u64,
}

struct DomainState<P> {
    policy: ResolvedGaussianResidencyPolicy,
    generation: u64,
    last_committed_frame: Option<u64>,
    residency_clock_seconds: f64,
    last_residency_sample_seconds: Option<f64>,
    sources: FxHashMap<GaussianAssetHandle, ResidentSource<P>>,
    physical_buffers: FxHashMap<GaussianPhysicalBufferId, PhysicalBufferState>,
    resident_pages: u64,
    resident_bytes: u64,
    /// Earliest exact TTL deadline among resident pages. A stale deadline is
    /// safe (it merely causes one early rescan); it must never be later than a
    /// resident page's true deadline.
    next_page_expiry_seconds: Option<f64>,
    #[cfg(test)]
    page_expiry_scan_count: u64,
    telemetry: GaussianResidencyTelemetry,
}

impl<P> DomainState<P> {
    fn retain_charges(&mut self, charges: &[GaussianPhysicalBufferCharge]) {
        for charge in charges {
            let buffer = self.physical_buffers.entry(charge.id).or_insert_with(|| {
                self.resident_bytes = self.resident_bytes.saturating_add(charge.bytes);
                PhysicalBufferState {
                    bytes: charge.bytes,
                    page_references: 0,
                }
            });
            debug_assert_eq!(buffer.bytes, charge.bytes);
            buffer.page_references = buffer.page_references.saturating_add(1);
        }
    }

    fn release_charges(&mut self, charges: &[GaussianPhysicalBufferCharge]) -> u64 {
        let mut released_bytes = 0u64;
        for charge in charges {
            let remove = {
                let buffer = self
                    .physical_buffers
                    .get_mut(&charge.id)
                    .expect("resident Gaussian page referenced an unknown physical buffer");
                debug_assert_eq!(buffer.bytes, charge.bytes);
                buffer.page_references -= 1;
                buffer.page_references == 0
            };
            if remove {
                let buffer = self
                    .physical_buffers
                    .remove(&charge.id)
                    .expect("checked Gaussian physical buffer disappeared");
                self.resident_bytes = self.resident_bytes.saturating_sub(buffer.bytes);
                released_bytes = released_bytes.saturating_add(buffer.bytes);
            }
        }
        released_bytes
    }

    fn remove_page(&mut self, key: PageKey) -> Option<ResidentPage<P>> {
        let source = self.sources.get_mut(&key.source)?;
        let page = source.pages.remove(&key.page)?;
        source.invalidate_membership();
        self.resident_pages = self.resident_pages.saturating_sub(1);
        Some(page)
    }
}

/// Cloneable renderer-owned handle to persistent Gaussian page residency.
pub(crate) struct GaussianRenderDomain<P: Clone> {
    state: Arc<Mutex<DomainState<P>>>,
}

impl<P: Clone> Clone for GaussianRenderDomain<P> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<P: Clone> Default for GaussianRenderDomain<P> {
    fn default() -> Self {
        Self::new(ResolvedGaussianResidencyPolicy::default())
    }
}

impl<P: Clone> GaussianRenderDomain<P> {
    #[must_use]
    pub(crate) fn new(policy: ResolvedGaussianResidencyPolicy) -> Self {
        Self {
            state: Arc::new(Mutex::new(DomainState {
                policy,
                generation: 0,
                last_committed_frame: None,
                residency_clock_seconds: 0.0,
                last_residency_sample_seconds: None,
                sources: FxHashMap::default(),
                physical_buffers: FxHashMap::default(),
                resident_pages: 0,
                resident_bytes: 0,
                next_page_expiry_seconds: Some(f64::INFINITY),
                #[cfg(test)]
                page_expiry_scan_count: 0,
                telemetry: GaussianResidencyTelemetry::default(),
            })),
        }
    }

    /// Starts an isolated graph attempt. Dropping the returned guard aborts it.
    #[must_use]
    pub(crate) fn begin_attempt(
        &self,
        frame: u64,
        elapsed_seconds: f64,
    ) -> GaussianRenderAttempt<P> {
        let base_generation = self.state.lock().generation;
        GaussianRenderAttempt {
            view: GaussianRenderAttemptView {
                domain: self.clone(),
                working: Arc::new(Mutex::new(WorkingAttempt {
                    base_generation,
                    frame,
                    elapsed_seconds,
                    closed: false,
                    sources: FxHashMap::default(),
                    requests: FxHashMap::default(),
                    missing: FxHashSet::default(),
                    reservations: FxHashMap::default(),
                    reserved_upload_pages: 0,
                    reserved_upload_bytes: 0,
                })),
            },
        }
    }

    /// Changes the desired policy without mutating current residency. Any
    /// required eviction is applied at the next submitted transaction.
    #[allow(clippy::float_cmp)] // Any exact policy change must invalidate the cached expiry.
    pub(crate) fn set_policy(&self, policy: ResolvedGaussianResidencyPolicy) {
        let mut state = self.state.lock();
        if state.policy.unused_seconds_ttl != policy.unused_seconds_ttl {
            // A shorter TTL may make an existing page immediately eligible.
            // Force one exact scan at the next submitted transaction.
            state.next_page_expiry_seconds = None;
        }
        state.policy = policy;
    }

    #[must_use]
    pub(crate) fn telemetry(&self) -> GaussianResidencyTelemetry {
        self.state.lock().telemetry
    }

    /// Read-only warm-path probe used to skip camera-priority sorting when an
    /// exact source already contains every requested physical residency key.
    /// Extra keys from another legal packing mode do not affect the result.
    #[must_use]
    pub(crate) fn source_has_resident_pages(
        &self,
        source: GaussianAssetHandle,
        identity: u64,
        pages: impl IntoIterator<Item = GaussianSourcePageKey>,
    ) -> bool {
        let state = self.state.lock();
        let Some(entry) = state.sources.get(&source) else {
            return false;
        };
        entry.identity == identity
            && pages
                .into_iter()
                .all(|page| entry.pages.contains_key(&page))
    }

    /// Borrows the versioned, sorted membership snapshot for one exact source.
    ///
    /// The underlying key array is rebuilt only after the source's physical
    /// membership changes. Warm-frame callers therefore pay one domain lock
    /// and one `Arc` clone rather than collecting and sorting the source's Page
    /// hash table again.
    #[must_use]
    pub(crate) fn source_resident_page_keys_snapshot(
        &self,
        source: GaussianAssetHandle,
        identity: u64,
    ) -> Option<Arc<[GaussianSourcePageKey]>> {
        let mut state = self.state.lock();
        let entry = state.sources.get_mut(&source)?;
        (entry.identity == identity).then(|| entry.membership_snapshot())
    }

    #[must_use]
    #[cfg(test)]
    pub(crate) fn resident_pages(&self) -> u64 {
        self.state.lock().resident_pages
    }

    #[must_use]
    #[cfg(test)]
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.state.lock().resident_bytes
    }

    #[must_use]
    #[cfg(test)]
    pub(crate) fn source_count(&self) -> usize {
        self.state.lock().sources.len()
    }

    #[must_use]
    #[cfg(test)]
    pub(crate) fn page_expiry_scan_count(&self) -> u64 {
        self.state.lock().page_expiry_scan_count
    }

    #[must_use]
    #[cfg(test)]
    pub(crate) fn source_version(&self, source: GaussianAssetHandle) -> Option<u32> {
        self.state
            .lock()
            .sources
            .get(&source)
            .map(|entry| entry.version)
    }

    #[must_use]
    #[cfg(all(test, feature = "3dgs-sog"))]
    pub(crate) fn source_membership_revision(&self, source: GaussianAssetHandle) -> Option<u64> {
        self.state
            .lock()
            .sources
            .get(&source)
            .map(|entry| entry.membership_revision)
    }

    #[must_use]
    #[cfg(test)]
    pub(crate) fn resident_payload(
        &self,
        source: GaussianAssetHandle,
        page: GaussianSourcePageKey,
    ) -> Option<P> {
        self.state
            .lock()
            .sources
            .get(&source)?
            .pages
            .get(&page)
            .map(|entry| entry.payload.clone())
    }
}

struct WorkingSource<P> {
    identity: u64,
    version: u32,
    reuse_committed: bool,
    pending_pages: FxHashMap<GaussianSourcePageKey, ResidentPage<P>>,
    touched_pages: FxHashSet<GaussianSourcePageKey>,
    membership_snapshot: Option<Arc<[GaussianSourcePageKey]>>,
}

struct WorkingAttempt<P> {
    base_generation: u64,
    frame: u64,
    elapsed_seconds: f64,
    closed: bool,
    sources: FxHashMap<GaussianAssetHandle, WorkingSource<P>>,
    requests: FxHashMap<PageKey, u64>,
    missing: FxHashSet<PageKey>,
    reservations: FxHashMap<PageKey, u64>,
    reserved_upload_pages: u32,
    reserved_upload_bytes: u64,
}

/// Cloneable access to one attempt overlay for extraction and pass preparation.
pub(crate) struct GaussianRenderAttemptView<P: Clone> {
    domain: GaussianRenderDomain<P>,
    working: Arc<Mutex<WorkingAttempt<P>>>,
}

impl<P: Clone> Clone for GaussianRenderAttemptView<P> {
    fn clone(&self) -> Self {
        Self {
            domain: self.domain.clone(),
            working: Arc::clone(&self.working),
        }
    }
}

impl<P: Clone> GaussianRenderAttemptView<P> {
    /// Observes the exact immutable source storage used by this attempt.
    ///
    /// Re-observing one handle with a different identity in the same attempt is
    /// rejected because it would mix asset snapshots inside one submission.
    pub(crate) fn observe_source(
        &self,
        source: GaussianAssetHandle,
        version: u32,
        identity: u64,
    ) -> GaussianSourceObservation {
        let mut working = self.working.lock();
        assert!(!working.closed, "Gaussian attempt is already closed");
        if let Some(observed) = working.sources.get_mut(&source) {
            assert!(
                observed.identity == identity,
                "one Gaussian attempt observed two payload identities for the same handle"
            );
            observed.version = version;
            return if observed.reuse_committed {
                GaussianSourceObservation::Reused
            } else {
                GaussianSourceObservation::Replacement
            };
        }

        let state = self.domain.state.lock();
        let reuse_committed = state.generation == working.base_generation
            && state
                .sources
                .get(&source)
                .is_some_and(|resident| resident.identity == identity);
        drop(state);
        working.sources.insert(
            source,
            WorkingSource {
                identity,
                version,
                reuse_committed,
                pending_pages: FxHashMap::default(),
                touched_pages: FxHashSet::default(),
                membership_snapshot: None,
            },
        );
        if reuse_committed {
            GaussianSourceObservation::Reused
        } else {
            GaussianSourceObservation::Replacement
        }
    }

    /// Queries a payload without changing its submitted-use age.
    #[must_use]
    pub(crate) fn page(
        &self,
        source: GaussianAssetHandle,
        page: GaussianSourcePageKey,
    ) -> Option<P> {
        let working = self.working.lock();
        assert!(!working.closed, "Gaussian attempt is already closed");
        let observed = working.sources.get(&source)?;
        if let Some(pending) = observed.pending_pages.get(&page) {
            return Some(pending.payload.clone());
        }
        if !observed.reuse_committed {
            return None;
        }
        let state = self.domain.state.lock();
        if state.generation != working.base_generation {
            return None;
        }
        let resident = state.sources.get(&source)?;
        if resident.identity != observed.identity {
            return None;
        }
        resident
            .pages
            .get(&page)
            .map(|resident| resident.payload.clone())
    }

    /// Captures an exact, sorted Page-membership snapshot visible through this
    /// attempt. A warm overlay with no pending publications reuses the
    /// committed source's `Arc` directly; an upload rebuilds only that
    /// attempt's union.
    #[must_use]
    pub(crate) fn source_resident_page_keys_snapshot(
        &self,
        source: GaussianAssetHandle,
    ) -> Option<Arc<[GaussianSourcePageKey]>> {
        let mut working = self.working.lock();
        assert!(!working.closed, "Gaussian attempt is already closed");
        let (reuse_committed, identity) = {
            let observed = working.sources.get(&source)?;
            (observed.reuse_committed, observed.identity)
        };

        if !reuse_committed {
            let observed = working
                .sources
                .get_mut(&source)
                .expect("observed Gaussian source disappeared");
            if let Some(snapshot) = &observed.membership_snapshot {
                return Some(Arc::clone(snapshot));
            }
            let mut pages = observed.pending_pages.keys().copied().collect::<Vec<_>>();
            pages.sort_unstable();
            let snapshot = Arc::<[GaussianSourcePageKey]>::from(pages);
            observed.membership_snapshot = Some(Arc::clone(&snapshot));
            return Some(snapshot);
        }

        // A reused attempt must still reject a committed-generation change,
        // even if it populated its overlay cache before another attempt
        // submitted. The resident source itself owns the versioned cache, so
        // this takes no additional lock beyond the existing exactness check.
        let committed_snapshot = {
            let mut state = self.domain.state.lock();
            if state.generation != working.base_generation {
                return None;
            }
            let resident = state.sources.get_mut(&source)?;
            if resident.identity != identity {
                return None;
            }
            resident.membership_snapshot()
        };

        let observed = working
            .sources
            .get_mut(&source)
            .expect("observed Gaussian source disappeared");
        if let Some(snapshot) = &observed.membership_snapshot {
            return Some(Arc::clone(snapshot));
        }
        if observed.pending_pages.is_empty() {
            observed.membership_snapshot = Some(Arc::clone(&committed_snapshot));
            return Some(committed_snapshot);
        }

        let mut pending = observed.pending_pages.keys().copied().collect::<Vec<_>>();
        pending.sort_unstable();
        let mut pages = Vec::with_capacity(committed_snapshot.len() + pending.len());
        let mut committed_index = 0;
        let mut pending_index = 0;
        while committed_index < committed_snapshot.len() && pending_index < pending.len() {
            match committed_snapshot[committed_index].cmp(&pending[pending_index]) {
                std::cmp::Ordering::Less => {
                    pages.push(committed_snapshot[committed_index]);
                    committed_index += 1;
                }
                std::cmp::Ordering::Equal => {
                    pages.push(committed_snapshot[committed_index]);
                    committed_index += 1;
                    pending_index += 1;
                }
                std::cmp::Ordering::Greater => {
                    pages.push(pending[pending_index]);
                    pending_index += 1;
                }
            }
        }
        pages.extend_from_slice(&committed_snapshot[committed_index..]);
        pages.extend_from_slice(&pending[pending_index..]);
        let snapshot = Arc::<[GaussianSourcePageKey]>::from(pages);
        observed.membership_snapshot = Some(Arc::clone(&snapshot));
        Some(snapshot)
    }

    /// Requests one page and reserves upload budget on a miss.
    ///
    /// A first page larger than the byte budget is admitted so a large legal
    /// page cannot permanently stall. Every later page obeys both limits.
    pub(crate) fn request_page(
        &self,
        source: GaussianAssetHandle,
        page: GaussianSourcePageKey,
        upload_bytes: u64,
    ) -> GaussianPageRequest<P> {
        let key = PageKey { source, page };
        let mut working = self.working.lock();
        assert!(!working.closed, "Gaussian attempt is already closed");
        let (pending, reuse_committed, identity) = {
            let observed = working
                .sources
                .get(&source)
                .expect("requested Gaussian source was not observed");
            (
                observed
                    .pending_pages
                    .get(&page)
                    .map(|pending| pending.payload.clone()),
                observed.reuse_committed,
                observed.identity,
            )
        };
        working.requests.entry(key).or_insert(upload_bytes);
        if let Some(payload) = pending {
            working
                .sources
                .get_mut(&source)
                .expect("requested Gaussian source disappeared")
                .touched_pages
                .insert(page);
            return GaussianPageRequest::Resident(payload);
        }

        if reuse_committed {
            let resident = {
                let state = self.domain.state.lock();
                if state.generation == working.base_generation {
                    state.sources.get(&source).and_then(|resident| {
                        (resident.identity == identity)
                            .then(|| resident.pages.get(&page))
                            .flatten()
                            .map(|resident| resident.payload.clone())
                    })
                } else {
                    None
                }
            };
            if let Some(payload) = resident {
                working
                    .sources
                    .get_mut(&source)
                    .expect("requested Gaussian source disappeared")
                    .touched_pages
                    .insert(page);
                return GaussianPageRequest::Resident(payload);
            }
        }

        working.missing.insert(key);
        if let Some(reserved) = working.reservations.get(&key) {
            debug_assert_eq!(*reserved, upload_bytes);
            return GaussianPageRequest::PendingUpload;
        }

        let policy = self.domain.state.lock().policy;
        let first_unit = working.reserved_upload_pages == 0;
        let within_page_budget = working.reserved_upload_pages < policy.upload_pages_per_attempt;
        let within_byte_budget = working
            .reserved_upload_bytes
            .checked_add(upload_bytes)
            .is_some_and(|bytes| bytes <= policy.upload_bytes_per_attempt);
        if first_unit || (within_page_budget && within_byte_budget) {
            working.reservations.insert(key, upload_bytes);
            working.reserved_upload_pages = working.reserved_upload_pages.saturating_add(1);
            working.reserved_upload_bytes =
                working.reserved_upload_bytes.saturating_add(upload_bytes);
            GaussianPageRequest::UploadAllowed { upload_bytes }
        } else {
            GaussianPageRequest::Deferred
        }
    }

    /// Resolves a complete warm source batch transactionally.
    ///
    /// A miss has no side effects, allowing the caller to preserve the scalar
    /// cold-path ordering and upload-budget decisions. When every Page is
    /// already visible through this attempt, the batch records requests and
    /// touches while holding each residency lock only once.
    pub(crate) fn request_pages_if_all_resident(
        &self,
        source: GaussianAssetHandle,
        pages: &[(GaussianSourcePageKey, u64)],
    ) -> Option<Vec<P>> {
        if pages.is_empty() {
            return Some(Vec::new());
        }

        let mut working = self.working.lock();
        assert!(!working.closed, "Gaussian attempt is already closed");
        let (reuse_committed, identity) = {
            let observed = working
                .sources
                .get(&source)
                .expect("requested Gaussian source was not observed");
            (observed.reuse_committed, observed.identity)
        };
        let state = self.domain.state.lock();
        let committed = (reuse_committed && state.generation == working.base_generation)
            .then(|| state.sources.get(&source))
            .flatten()
            .filter(|resident| resident.identity == identity);
        let observed = working
            .sources
            .get(&source)
            .expect("requested Gaussian source disappeared");
        let mut payloads = Vec::with_capacity(pages.len());
        for &(page, _) in pages {
            let payload = observed
                .pending_pages
                .get(&page)
                .map(|pending| pending.payload.clone())
                .or_else(|| {
                    committed
                        .and_then(|resident| resident.pages.get(&page))
                        .map(|resident| resident.payload.clone())
                })?;
            payloads.push(payload);
        }
        drop(state);

        for &(page, upload_bytes) in pages {
            working
                .requests
                .entry(PageKey { source, page })
                .or_insert(upload_bytes);
        }
        let observed = working
            .sources
            .get_mut(&source)
            .expect("requested Gaussian source disappeared");
        for &(page, _) in pages {
            observed.touched_pages.insert(page);
        }
        Some(payloads)
    }

    /// Publishes a successfully created GPU payload into this attempt overlay.
    pub(crate) fn publish_page(
        &self,
        source: GaussianAssetHandle,
        page: GaussianSourcePageKey,
        payload: P,
        charges: &[GaussianPhysicalBufferCharge],
    ) -> Result<(), GaussianPagePublishError> {
        if !(1..=2).contains(&charges.len()) {
            return Err(GaussianPagePublishError::InvalidChargeCount);
        }
        if charges.iter().any(|charge| charge.bytes == 0) {
            return Err(GaussianPagePublishError::ZeroByteCharge);
        }
        if charges.len() == 2 && charges[0].id == charges[1].id {
            return Err(GaussianPagePublishError::DuplicatePhysicalBuffer);
        }

        let key = PageKey { source, page };
        let mut working = self.working.lock();
        assert!(!working.closed, "Gaussian attempt is already closed");
        if !working.sources.contains_key(&source) {
            return Err(GaussianPagePublishError::UnobservedSource);
        }
        if !working.reservations.contains_key(&key) {
            return Err(GaussianPagePublishError::UploadNotReserved);
        }
        let frame = working.frame;
        let observed = working
            .sources
            .get_mut(&source)
            .expect("checked Gaussian source disappeared");
        if observed.pending_pages.contains_key(&page) {
            return Err(GaussianPagePublishError::AlreadyPublished);
        }
        observed.pending_pages.insert(
            page,
            ResidentPage {
                payload,
                charges: SmallVec::from_slice(charges),
                last_submitted_use_frame: frame,
                // Replaced with the domain's monotonic clock at commit.
                last_submitted_use_seconds: 0.0,
            },
        );
        observed.membership_snapshot = None;
        observed.touched_pages.insert(page);
        Ok(())
    }
}

/// Owner guard for one graph attempt. Only this value can commit the overlay.
pub(crate) struct GaussianRenderAttempt<P: Clone> {
    view: GaussianRenderAttemptView<P>,
}

impl<P: Clone> GaussianRenderAttempt<P> {
    #[must_use]
    pub(crate) fn view(&self) -> GaussianRenderAttemptView<P> {
        self.view.clone()
    }

    /// Publishes source observations, page uploads, ages, eviction, and stats.
    pub(crate) fn commit_submitted(
        self,
    ) -> Result<GaussianResidencyTelemetry, GaussianAttemptCommitError> {
        commit_attempt(&self.view)
    }
}

impl<P: Clone> Deref for GaussianRenderAttempt<P> {
    type Target = GaussianRenderAttemptView<P>;

    fn deref(&self) -> &Self::Target {
        &self.view
    }
}

fn commit_attempt<P: Clone>(
    view: &GaussianRenderAttemptView<P>,
) -> Result<GaussianResidencyTelemetry, GaussianAttemptCommitError> {
    let mut working = view.working.lock();
    assert!(!working.closed, "Gaussian attempt is already closed");
    working.closed = true;

    let mut state = view.domain.state.lock();
    if working.base_generation != state.generation {
        return Err(GaussianAttemptCommitError::StaleAttempt);
    }
    if state
        .last_committed_frame
        .is_some_and(|last_frame| working.frame < last_frame)
    {
        return Err(GaussianAttemptCommitError::NonMonotonicFrame);
    }

    // Derive the next residency clock without publishing it yet. A reset or
    // invalid external sample establishes a baseline without aging resources.
    let mut next_residency_clock_seconds = state.residency_clock_seconds;
    let mut next_residency_sample_seconds = state.last_residency_sample_seconds;
    let now_seconds = if working.elapsed_seconds.is_finite() {
        if let Some(previous) = state.last_residency_sample_seconds {
            let elapsed = working.elapsed_seconds - previous;
            if elapsed > 0.0 {
                next_residency_clock_seconds += elapsed;
            }
        }
        next_residency_sample_seconds = Some(working.elapsed_seconds);
        next_residency_clock_seconds
    } else {
        state.residency_clock_seconds
    };

    let mut attempted_buffer_sizes = FxHashMap::default();
    for source in working.sources.values() {
        for page in source.pending_pages.values() {
            for charge in &page.charges {
                if let Some(resident) = state.physical_buffers.get(&charge.id)
                    && resident.bytes != charge.bytes
                {
                    return Err(GaussianAttemptCommitError::PhysicalBufferSizeMismatch {
                        id: charge.id,
                        resident_bytes: resident.bytes,
                        attempted_bytes: charge.bytes,
                    });
                }
                if let Some(previous) = attempted_buffer_sizes.insert(charge.id, charge.bytes)
                    && previous != charge.bytes
                {
                    return Err(GaussianAttemptCommitError::PhysicalBufferSizeMismatch {
                        id: charge.id,
                        resident_bytes: previous,
                        attempted_bytes: charge.bytes,
                    });
                }
            }
        }
    }
    state.residency_clock_seconds = next_residency_clock_seconds;
    state.last_residency_sample_seconds = next_residency_sample_seconds;

    let frame = working.frame;
    let requested_pages = working.requests.len() as u64;
    let requested_bytes = working
        .requests
        .values()
        .copied()
        .fold(0u64, u64::saturating_add);
    let missing_pages = working.missing.len() as u64;
    let missing_bytes = working
        .missing
        .iter()
        .map(|key| working.requests.get(key).copied().unwrap_or(0))
        .fold(0u64, u64::saturating_add);
    let uploaded_pages = working
        .sources
        .values()
        .map(|source| source.pending_pages.len() as u64)
        .fold(0u64, u64::saturating_add);
    let uploaded_bytes = working
        .sources
        .iter()
        .flat_map(|(source, observed)| {
            observed.pending_pages.keys().map(|page| PageKey {
                source: *source,
                page: *page,
            })
        })
        .map(|key| working.reservations.get(&key).copied().unwrap_or(0))
        .fold(0u64, u64::saturating_add);

    let mut removed_pages = Vec::new();
    for (source_handle, observed) in &mut working.sources {
        if observed.reuse_committed {
            let resident = state
                .sources
                .get_mut(source_handle)
                .expect("reused Gaussian source disappeared during commit");
            resident.identity = observed.identity;
            resident.version = observed.version;
            resident.last_submitted_observation_seconds = now_seconds;
        } else {
            let replacement_membership_revision =
                state.sources.get(source_handle).map_or(0, |resident| {
                    resident
                        .membership_revision
                        .checked_add(1)
                        .expect("Gaussian source membership revision overflowed")
                });
            if let Some(replaced) = state.sources.remove(source_handle) {
                state.resident_pages = state
                    .resident_pages
                    .saturating_sub(replaced.pages.len() as u64);
                removed_pages.extend(replaced.pages.into_values());
            }
            state.sources.insert(
                *source_handle,
                ResidentSource {
                    identity: observed.identity,
                    version: observed.version,
                    last_submitted_observation_seconds: now_seconds,
                    pages: FxHashMap::default(),
                    membership_revision: replacement_membership_revision,
                    membership_snapshot: None,
                },
            );
        }

        let pending = std::mem::take(&mut observed.pending_pages);
        for (page_id, page) in pending {
            let mut page = page;
            page.last_submitted_use_seconds = now_seconds;
            state.retain_charges(&page.charges);
            let resident = state
                .sources
                .get_mut(source_handle)
                .expect("committed Gaussian source disappeared");
            let replaced = resident.pages.insert(page_id, page);
            if let Some(replaced) = replaced {
                removed_pages.push(replaced);
            } else {
                resident.invalidate_membership();
                state.resident_pages = state.resident_pages.saturating_add(1);
            }
        }

        let resident = state
            .sources
            .get_mut(source_handle)
            .expect("committed Gaussian source disappeared before touch publication");
        for page_id in &observed.touched_pages {
            if let Some(page) = resident.pages.get_mut(page_id) {
                page.last_submitted_use_frame = frame;
                page.last_submitted_use_seconds = now_seconds;
            }
        }
    }

    let mut evicted_pages = removed_pages.len() as u64;
    let mut evicted_bytes = removed_pages
        .iter()
        .map(|page| state.release_charges(&page.charges))
        .fold(0u64, u64::saturating_add);

    let ttl = state.policy.unused_seconds_ttl;
    if uploaded_pages != 0 {
        let uploaded_deadline = now_seconds + ttl;
        if let Some(deadline) = state.next_page_expiry_seconds.as_mut() {
            *deadline = deadline.min(uploaded_deadline);
        }
    }
    let should_scan_page_expiry = state
        .next_page_expiry_seconds
        .is_none_or(|deadline| now_seconds > deadline);
    if should_scan_page_expiry {
        #[cfg(test)]
        {
            state.page_expiry_scan_count = state.page_expiry_scan_count.saturating_add(1);
        }
        let expired: Vec<_> = state
            .sources
            .iter()
            .flat_map(|(source, resident)| {
                resident.pages.iter().filter_map(|(page_id, page)| {
                    let key = PageKey {
                        source: *source,
                        page: *page_id,
                    };
                    // Touch publication above already stamps every Page used by
                    // this submission. Treat all uses from the same renderer
                    // frame as protected as well: one view submitted later in the
                    // frame must not evict a Page used by an earlier view.
                    (page.last_submitted_use_frame != frame
                        && now_seconds - page.last_submitted_use_seconds > ttl)
                        .then_some(key)
                })
            })
            .collect();
        for key in expired {
            if let Some(page) = state.remove_page(key) {
                evicted_pages = evicted_pages.saturating_add(1);
                evicted_bytes = evicted_bytes.saturating_add(state.release_charges(&page.charges));
            }
        }
        state.next_page_expiry_seconds = Some(
            state
                .sources
                .values()
                .flat_map(|source| source.pages.values())
                .map(|page| page.last_submitted_use_seconds + ttl)
                .fold(f64::INFINITY, f64::min),
        );
    }

    if state.resident_bytes > state.policy.high_water_bytes {
        let mut candidates: Vec<_> = state
            .sources
            .iter()
            .flat_map(|(source, resident)| {
                resident.pages.iter().filter_map(|(page_id, page)| {
                    let key = PageKey {
                        source: *source,
                        page: *page_id,
                    };
                    (page.last_submitted_use_frame != frame).then_some((
                        page.last_submitted_use_seconds,
                        page.last_submitted_use_frame,
                        source.data().as_ffi(),
                        page_id.bits(),
                        key,
                    ))
                })
            })
            .collect();
        candidates.sort_unstable_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
                .then_with(|| left.3.cmp(&right.3))
        });
        for (_, _, _, _, key) in candidates {
            if state.resident_bytes <= state.policy.low_water_bytes {
                break;
            }
            if let Some(page) = state.remove_page(key) {
                evicted_pages = evicted_pages.saturating_add(1);
                evicted_bytes = evicted_bytes.saturating_add(state.release_charges(&page.charges));
            }
        }
    }

    state.sources.retain(|_, source| {
        !source.pages.is_empty() || now_seconds - source.last_submitted_observation_seconds <= ttl
    });
    let telemetry = GaussianResidencyTelemetry {
        frame,
        resident_pages: state.resident_pages,
        resident_bytes: state.resident_bytes,
        requested_pages,
        requested_bytes,
        missing_pages,
        missing_bytes,
        uploaded_pages,
        uploaded_bytes,
        evicted_pages,
        evicted_bytes,
        over_budget: state.resident_bytes > state.policy.high_water_bytes,
    };
    state.telemetry = telemetry;
    state.last_committed_frame = Some(frame);
    state.generation = state
        .generation
        .checked_add(1)
        .expect("Gaussian residency generation overflowed");
    Ok(telemetry)
}

#[cfg(test)]
mod tests {
    use myth_resources::GaussianPageId;
    use slotmap::KeyData;

    use super::*;

    fn handle(index: u64) -> GaussianAssetHandle {
        GaussianAssetHandle::from(KeyData::from_ffi(index))
    }

    fn charge(id: u64, bytes: u64) -> GaussianPhysicalBufferCharge {
        GaussianPhysicalBufferCharge::new(GaussianPhysicalBufferId::new(id), bytes)
    }

    #[test]
    fn aborted_attempt_cannot_publish_source_pages_age_or_telemetry() {
        let domain = GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(
            1_000, 800, 1_000, 10, 100.0,
        ));
        let source = handle(1);
        let page = GaussianPageId::new(0).into();
        let identity_a = 1;

        {
            let attempt = domain.begin_attempt(4, 4.0);
            assert_eq!(
                attempt.observe_source(source, 1, identity_a),
                GaussianSourceObservation::Replacement
            );
            assert_eq!(
                attempt.request_page(source, page, 40),
                GaussianPageRequest::UploadAllowed { upload_bytes: 40 }
            );
            assert_eq!(
                attempt.request_page(source, page, 40),
                GaussianPageRequest::PendingUpload,
                "one attempt must have exactly one upload owner per page"
            );
            attempt
                .publish_page(source, page, "aborted", &[charge(1, 40)])
                .unwrap();
        }
        assert_eq!(domain.resident_pages(), 0);
        assert_eq!(domain.telemetry(), GaussianResidencyTelemetry::default());

        let attempt = domain.begin_attempt(5, 5.0);
        attempt.observe_source(source, 1, identity_a);
        assert_eq!(
            attempt.request_page(source, page, 40),
            GaussianPageRequest::UploadAllowed { upload_bytes: 40 }
        );
        attempt
            .publish_page(source, page, "committed", &[charge(1, 40)])
            .unwrap();
        #[cfg(feature = "3dgs-sog")]
        {
            let attempt_pages = attempt.source_resident_page_keys_snapshot(source).unwrap();
            assert_eq!(attempt_pages.len(), 1);
            assert!(attempt_pages.contains(&page));
        }
        let committed = attempt.commit_submitted().unwrap();
        assert_eq!(
            (committed.resident_pages, committed.resident_bytes),
            (1, 40)
        );
        let committed_pages = domain
            .source_resident_page_keys_snapshot(source, identity_a)
            .unwrap();
        assert_eq!(committed_pages.len(), 1);
        assert!(committed_pages.contains(&page));
        assert!(
            domain
                .source_resident_page_keys_snapshot(source, identity_a + 1)
                .is_none()
        );

        let metadata = domain.begin_attempt(6, 6.0);
        assert_eq!(
            metadata.observe_source(source, 2, identity_a),
            GaussianSourceObservation::Reused
        );
        assert_eq!(
            metadata.request_page(source, page, 40),
            GaussianPageRequest::Resident("committed")
        );
        metadata.commit_submitted().unwrap();
        assert_eq!(domain.source_version(source), Some(2));

        let identity_b = 2;
        {
            let replacement = domain.begin_attempt(7, 7.0);
            assert_eq!(
                replacement.observe_source(source, 3, identity_b),
                GaussianSourceObservation::Replacement
            );
            assert_eq!(replacement.page(source, page), None);
        }
        assert_eq!(domain.source_version(source), Some(2));
        assert_eq!(domain.resident_payload(source, page), Some("committed"));
        assert_eq!(domain.telemetry().frame, 6);
    }

    #[test]
    fn all_resident_page_batch_is_atomic_and_preserves_request_accounting() {
        let domain = GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(
            1_000, 800, 1_000, 8, 100.0,
        ));
        let source = handle(31);
        let pages = [0_u32, 1, 2].map(|index| GaussianPageId::new(index).into());

        let seed = domain.begin_attempt(1, 1.0);
        seed.observe_source(source, 1, 41);
        for (page, payload, id) in [(pages[0], 7_u32, 71_u64), (pages[1], 8, 72)] {
            assert!(matches!(
                seed.request_page(source, page, 10),
                GaussianPageRequest::UploadAllowed { .. }
            ));
            seed.publish_page(source, page, payload, &[charge(id, 10)])
                .unwrap();
        }
        seed.commit_submitted().unwrap();

        let miss = domain.begin_attempt(2, 2.0);
        miss.observe_source(source, 1, 41);
        assert_eq!(
            miss.request_pages_if_all_resident(source, &[(pages[0], 10), (pages[2], 10)]),
            None,
            "one miss must reject the complete warm batch"
        );
        let miss_stats = miss.commit_submitted().unwrap();
        assert_eq!(miss_stats.requested_pages, 0);
        assert_eq!(miss_stats.missing_pages, 0);

        let warm = domain.begin_attempt(3, 3.0);
        warm.observe_source(source, 1, 41);
        assert_eq!(
            warm.request_pages_if_all_resident(
                source,
                &[(pages[0], 10), (pages[1], 10), (pages[0], 10)]
            ),
            Some(vec![7, 8, 7])
        );
        let warm_stats = warm.commit_submitted().unwrap();
        assert_eq!(warm_stats.requested_pages, 2);
        assert_eq!(warm_stats.requested_bytes, 20);
        assert_eq!(warm_stats.missing_pages, 0);
        assert_eq!(warm_stats.uploaded_pages, 0);

        let union = domain.begin_attempt(4, 4.0);
        union.observe_source(source, 1, 41);
        assert!(matches!(
            union.request_page(source, pages[2], 10),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        union
            .publish_page(source, pages[2], 9, &[charge(73, 10)])
            .unwrap();
        assert_eq!(
            union.request_pages_if_all_resident(
                source,
                &[(pages[0], 10), (pages[2], 10), (pages[0], 10)]
            ),
            Some(vec![7, 9, 7]),
            "the warm batch must read one exact committed+pending union"
        );
        let union_stats = union.commit_submitted().unwrap();
        assert_eq!(union_stats.requested_pages, 2);
        assert_eq!(union_stats.requested_bytes, 20);
        assert_eq!(union_stats.uploaded_pages, 1);
        assert_eq!(union_stats.uploaded_bytes, 10);
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn resident_page_snapshot_is_sorted_exact_and_generation_scoped() {
        let domain = GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(
            10_000, 8_000, 10_000, 10, 100.0,
        ));
        let source = handle(9);
        let pages = [1_u32, 2, 3, 4].map(|index| GaussianPageId::new(index).into());

        let initial = domain.begin_attempt(1, 1.0);
        initial.observe_source(source, 1, 11);
        for (page, id) in [(pages[2], 3_u64), (pages[0], 1)] {
            assert!(matches!(
                initial.request_page(source, page, 10),
                GaussianPageRequest::UploadAllowed { .. }
            ));
            initial
                .publish_page(source, page, id, &[charge(id, 10)])
                .unwrap();
        }
        initial.commit_submitted().unwrap();

        let union = domain.begin_attempt(2, 2.0);
        assert_eq!(
            union.observe_source(source, 1, 11),
            GaussianSourceObservation::Reused
        );
        assert!(matches!(
            union.request_page(source, pages[1], 10),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        union
            .publish_page(source, pages[1], 2, &[charge(2, 10)])
            .unwrap();
        assert_eq!(
            union
                .source_resident_page_keys_snapshot(source)
                .unwrap()
                .as_ref(),
            &[pages[0], pages[1], pages[2]],
            "attempt membership must be the sorted, deduplicated committed+pending union"
        );
        union.commit_submitted().unwrap();

        let replacement = domain.begin_attempt(3, 3.0);
        assert_eq!(
            replacement.observe_source(source, 2, 22),
            GaussianSourceObservation::Replacement
        );
        assert!(
            replacement
                .source_resident_page_keys_snapshot(source)
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            replacement.request_page(source, pages[3], 10),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        replacement
            .publish_page(source, pages[3], 4, &[charge(4, 10)])
            .unwrap();
        assert_eq!(
            replacement
                .source_resident_page_keys_snapshot(source)
                .unwrap()
                .as_ref(),
            &[pages[3]]
        );
        replacement.commit_submitted().unwrap();

        let stale = domain.begin_attempt(4, 4.0);
        stale.observe_source(source, 2, 22);
        let advancing = domain.begin_attempt(5, 5.0);
        advancing.observe_source(source, 2, 22);
        advancing.commit_submitted().unwrap();
        assert!(
            stale.source_resident_page_keys_snapshot(source).is_none(),
            "an attempt may not mix membership from a newer committed generation"
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn committed_membership_arc_changes_only_with_exact_membership() {
        let domain = GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(
            10_000, 8_000, 10_000, 10, 2.0,
        ));
        let source = handle(49);
        let pages = [0_u32, 1, 2].map(|index| GaussianPageId::new(index).into());

        let seed = domain.begin_attempt(1, 1.0);
        seed.observe_source(source, 1, 71);
        for (page, id) in [(pages[2], 92_u64), (pages[0], 90)] {
            assert!(matches!(
                seed.request_page(source, page, 10),
                GaussianPageRequest::UploadAllowed { .. }
            ));
            seed.publish_page(source, page, id, &[charge(id, 10)])
                .unwrap();
        }
        seed.commit_submitted().unwrap();

        let initial = domain
            .source_resident_page_keys_snapshot(source, 71)
            .unwrap();
        let initial_again = domain
            .source_resident_page_keys_snapshot(source, 71)
            .unwrap();
        assert_eq!(initial.as_ref(), &[pages[0], pages[2]]);
        assert!(Arc::ptr_eq(&initial, &initial_again));
        let initial_revision = domain.source_membership_revision(source).unwrap();

        let touch = domain.begin_attempt(2, 1.25);
        touch.observe_source(source, 2, 71);
        assert_eq!(
            touch.request_page(source, pages[0], 10),
            GaussianPageRequest::Resident(90)
        );
        touch.commit_submitted().unwrap();
        let after_touch = domain
            .source_resident_page_keys_snapshot(source, 71)
            .unwrap();
        assert!(
            Arc::ptr_eq(&initial, &after_touch),
            "touches and source-version observations do not change membership"
        );
        assert_eq!(
            domain.source_membership_revision(source),
            Some(initial_revision)
        );

        let upload = domain.begin_attempt(3, 1.5);
        upload.observe_source(source, 2, 71);
        assert!(matches!(
            upload.request_page(source, pages[1], 10),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        upload
            .publish_page(source, pages[1], 91, &[charge(91, 10)])
            .unwrap();
        upload.commit_submitted().unwrap();
        let after_upload = domain
            .source_resident_page_keys_snapshot(source, 71)
            .unwrap();
        assert_eq!(after_upload.as_ref(), &pages);
        assert!(!Arc::ptr_eq(&initial, &after_upload));
        let upload_revision = domain.source_membership_revision(source).unwrap();
        assert!(upload_revision > initial_revision);

        let replacement = domain.begin_attempt(4, 1.75);
        assert_eq!(
            replacement.observe_source(source, 3, 72),
            GaussianSourceObservation::Replacement
        );
        assert!(matches!(
            replacement.request_page(source, pages[1], 10),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        replacement
            .publish_page(source, pages[1], 101, &[charge(101, 10)])
            .unwrap();
        replacement.commit_submitted().unwrap();
        assert!(
            domain
                .source_resident_page_keys_snapshot(source, 71)
                .is_none(),
            "the old source identity must not expose a replacement's cache"
        );
        let after_replacement = domain
            .source_resident_page_keys_snapshot(source, 72)
            .unwrap();
        assert_eq!(after_replacement.as_ref(), &[pages[1]]);
        assert!(!Arc::ptr_eq(&after_upload, &after_replacement));
        let replacement_revision = domain.source_membership_revision(source).unwrap();
        assert!(replacement_revision > upload_revision);

        let expire = domain.begin_attempt(5, 5.0);
        expire.observe_source(source, 3, 72);
        let telemetry = expire.commit_submitted().unwrap();
        assert_eq!(telemetry.resident_pages, 0);
        let after_evict = domain
            .source_resident_page_keys_snapshot(source, 72)
            .unwrap();
        assert!(after_evict.is_empty());
        assert!(!Arc::ptr_eq(&after_replacement, &after_evict));
        assert!(
            domain.source_membership_revision(source).unwrap() > replacement_revision,
            "eviction must invalidate the exact source membership"
        );
        assert_eq!(
            initial.as_ref(),
            &[pages[0], pages[2]],
            "previous Arc snapshots remain immutable after later mutations"
        );
    }

    #[cfg(feature = "3dgs-sog")]
    #[test]
    fn attempt_membership_arc_reuses_committed_storage_and_invalidates_on_publish() {
        let domain = GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(
            10_000, 8_000, 10_000, 10, 100.0,
        ));
        let source = handle(59);
        let pages = [0_u32, 1, 2, 3].map(|index| GaussianPageId::new(index).into());

        let seed = domain.begin_attempt(1, 1.0);
        seed.observe_source(source, 1, 81);
        for (page, id) in [(pages[2], 112_u64), (pages[0], 110)] {
            assert!(matches!(
                seed.request_page(source, page, 10),
                GaussianPageRequest::UploadAllowed { .. }
            ));
            seed.publish_page(source, page, id, &[charge(id, 10)])
                .unwrap();
        }
        seed.commit_submitted().unwrap();
        let committed = domain
            .source_resident_page_keys_snapshot(source, 81)
            .unwrap();

        let overlay = domain.begin_attempt(2, 2.0);
        overlay.observe_source(source, 1, 81);
        let warm = overlay.source_resident_page_keys_snapshot(source).unwrap();
        assert!(
            Arc::ptr_eq(&committed, &warm),
            "an upload-free attempt should reuse the committed key allocation"
        );
        assert!(matches!(
            overlay.request_page(source, pages[1], 10),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        let reserved_only = overlay.source_resident_page_keys_snapshot(source).unwrap();
        assert!(
            Arc::ptr_eq(&warm, &reserved_only),
            "a reservation is not visible membership and must not invalidate the cache"
        );
        overlay
            .publish_page(source, pages[1], 111, &[charge(111, 10)])
            .unwrap();
        let published = overlay.source_resident_page_keys_snapshot(source).unwrap();
        let published_again = overlay.source_resident_page_keys_snapshot(source).unwrap();
        assert_eq!(published.as_ref(), &[pages[0], pages[1], pages[2]]);
        assert!(!Arc::ptr_eq(&warm, &published));
        assert!(Arc::ptr_eq(&published, &published_again));

        let advancing = domain.begin_attempt(3, 3.0);
        advancing.observe_source(source, 1, 81);
        advancing.commit_submitted().unwrap();
        assert!(
            overlay.source_resident_page_keys_snapshot(source).is_none(),
            "a cached overlay must still reject a newer committed generation"
        );
        drop(overlay);

        let replacement = domain.begin_attempt(4, 4.0);
        replacement.observe_source(source, 2, 82);
        let empty = replacement
            .source_resident_page_keys_snapshot(source)
            .unwrap();
        let empty_again = replacement
            .source_resident_page_keys_snapshot(source)
            .unwrap();
        assert!(empty.is_empty());
        assert!(Arc::ptr_eq(&empty, &empty_again));
        assert!(matches!(
            replacement.request_page(source, pages[3], 10),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        replacement
            .publish_page(source, pages[3], 113, &[charge(113, 10)])
            .unwrap();
        let replacement_pending = replacement
            .source_resident_page_keys_snapshot(source)
            .unwrap();
        assert_eq!(replacement_pending.as_ref(), &[pages[3]]);
        assert!(!Arc::ptr_eq(&empty, &replacement_pending));
        assert_eq!(
            domain
                .source_resident_page_keys_snapshot(source, 81)
                .unwrap()
                .as_ref(),
            committed.as_ref(),
            "an unsubmitted replacement overlay cannot mutate committed membership"
        );
    }

    #[test]
    fn upload_budget_and_lru_eviction_account_for_shared_physical_buffers() {
        let domain =
            GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(100, 50, 10, 1, 100.0));
        let source = handle(1);
        let pages = [
            GaussianPageId::new(0).into(),
            GaussianPageId::new(1).into(),
            GaussianPageId::new(2).into(),
        ];
        let source_identity = 1;

        let first = domain.begin_attempt(1, 1.0);
        first.observe_source(source, 1, source_identity);
        assert_eq!(
            first.request_page(source, pages[0], 25),
            GaussianPageRequest::UploadAllowed { upload_bytes: 25 },
            "the first oversize unit must make forward progress"
        );
        assert_eq!(
            first.request_page(source, pages[1], 5),
            GaussianPageRequest::Deferred
        );
        first
            .publish_page(source, pages[0], 0, &[charge(10, 30), charge(20, 10)])
            .unwrap();
        first.commit_submitted().unwrap();

        let second = domain.begin_attempt(2, 2.0);
        second.observe_source(source, 1, source_identity);
        second.request_page(source, pages[1], 10);
        second
            .publish_page(source, pages[1], 1, &[charge(10, 30), charge(21, 10)])
            .unwrap();
        second.commit_submitted().unwrap();
        assert_eq!(domain.resident_bytes(), 50);

        let third = domain.begin_attempt(3, 3.0);
        third.observe_source(source, 1, source_identity);
        third.request_page(source, pages[2], 10);
        third
            .publish_page(source, pages[2], 2, &[charge(10, 30), charge(22, 60)])
            .unwrap();
        let pressure = third.commit_submitted().unwrap();
        assert_eq!(
            (pressure.evicted_pages, pressure.evicted_bytes),
            (2, 20),
            "older pages are deterministic victims and their shared buffer stays charged"
        );
        assert_eq!((pressure.resident_pages, pressure.resident_bytes), (1, 90));
        assert!(!pressure.over_budget);
        assert_eq!(domain.resident_payload(source, pages[2]), Some(2));

        let fourth = domain.begin_attempt(4, 4.0);
        fourth.observe_source(source, 1, source_identity);
        let drained = fourth.commit_submitted().unwrap();
        assert_eq!((drained.resident_pages, drained.resident_bytes), (1, 90));
        assert_eq!((drained.evicted_pages, drained.evicted_bytes), (0, 0));

        let fifth = domain.begin_attempt(5, 104.1);
        fifth.observe_source(source, 1, source_identity);
        let expired = fifth.commit_submitted().unwrap();
        assert_eq!((expired.resident_pages, expired.resident_bytes), (0, 0));
        assert_eq!((expired.evicted_pages, expired.evicted_bytes), (1, 90));
    }

    #[test]
    fn page_ttl_scans_only_at_exact_deadlines_and_after_policy_changes() {
        let domain = GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(
            1_000, 800, 1_000, 10, 100.0,
        ));
        let source = handle(43);
        let page = GaussianPageId::new(0).into();

        let seed = domain.begin_attempt(1, 1.0);
        seed.observe_source(source, 1, 53);
        assert!(matches!(
            seed.request_page(source, page, 10),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        seed.publish_page(source, page, 1_u32, &[charge(81, 10)])
            .unwrap();
        seed.commit_submitted().unwrap();
        assert_eq!(domain.page_expiry_scan_count(), 0);

        let exact_boundary = domain.begin_attempt(2, 101.0);
        exact_boundary.observe_source(source, 1, 53);
        exact_boundary.commit_submitted().unwrap();
        assert_eq!(domain.page_expiry_scan_count(), 0);
        assert_eq!(domain.resident_pages(), 1, "the TTL comparison is strict");

        domain.set_policy(ResolvedGaussianResidencyPolicy::new(
            1_000, 800, 1_000, 10, 1.0,
        ));
        let shortened = domain.begin_attempt(3, 101.1);
        shortened.observe_source(source, 1, 53);
        let expired = shortened.commit_submitted().unwrap();
        assert_eq!(domain.page_expiry_scan_count(), 1);
        assert_eq!(expired.resident_pages, 0);
        assert_eq!(expired.evicted_pages, 1);

        let empty = domain.begin_attempt(4, 500.0);
        empty.observe_source(source, 1, 53);
        empty.commit_submitted().unwrap();
        assert_eq!(
            domain.page_expiry_scan_count(),
            1,
            "an empty domain keeps an infinite next-expiry deadline"
        );
    }

    #[test]
    fn later_submission_cannot_evict_a_page_used_in_the_same_renderer_frame() {
        let domain =
            GaussianRenderDomain::new(ResolvedGaussianResidencyPolicy::new(100, 50, 10, 4, 0.0));
        let source = handle(7);
        let first_page = GaussianPageId::new(0).into();
        let second_page = GaussianPageId::new(1).into();

        let seed = domain.begin_attempt(8, 0.0);
        seed.observe_source(source, 1, 77);
        assert!(matches!(
            seed.request_page(source, first_page, 60),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        seed.publish_page(source, first_page, 1, &[charge(1, 60)])
            .unwrap();
        seed.commit_submitted().unwrap();

        // Touch a Page that was already resident before this renderer frame.
        // Commit must publish that touch as a frame stamp before maintenance.
        let first_view = domain.begin_attempt(9, 1.0);
        first_view.observe_source(source, 1, 77);
        assert_eq!(
            first_view.request_page(source, first_page, 60),
            GaussianPageRequest::Resident(1)
        );
        first_view.commit_submitted().unwrap();

        // A second view may submit later with the same renderer-frame index.
        // Its pressure/TTL maintenance must preserve the Page used by the
        // first view even though it is absent from this attempt's touch set.
        let second_view = domain.begin_attempt(9, 100.0);
        second_view.observe_source(source, 1, 77);
        assert!(matches!(
            second_view.request_page(source, second_page, 60),
            GaussianPageRequest::UploadAllowed { .. }
        ));
        second_view
            .publish_page(source, second_page, 2, &[charge(2, 60)])
            .unwrap();
        let protected = second_view.commit_submitted().unwrap();
        assert_eq!(protected.evicted_pages, 0);
        assert_eq!(protected.resident_pages, 2);
        assert!(protected.over_budget);
        assert_eq!(domain.resident_payload(source, first_page), Some(1));
        assert_eq!(domain.resident_payload(source, second_page), Some(2));

        // Once the renderer frame advances, ordinary TTL/budget maintenance
        // may reclaim both now-idle Pages.
        let next_frame = domain.begin_attempt(10, 101.0);
        next_frame.observe_source(source, 1, 77);
        let reclaimed = next_frame.commit_submitted().unwrap();
        assert_eq!(reclaimed.resident_pages, 0);
        assert_eq!(reclaimed.evicted_pages, 2);
    }
}
