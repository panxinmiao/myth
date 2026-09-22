//! Logical cross-frame persistent textures.
//!
//! History and ordinary cache resources are planned during graph construction
//! using stable IDs and compile-visible texture specifications. Physical
//! textures are materialized only after DPE, and new contents become readable
//! only after the frame's GPU work has been submitted successfully.

use std::sync::atomic::{AtomicU64, Ordering};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::core::gpu::Tracked;

use super::types::TextureDesc;

static NEXT_PERSISTENT_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_HISTORY_SET_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Number of renderer frames an inactive scene/view temporal domain remains
/// reusable. The frame-end sweep enforces the memory bound, while each active
/// domain also checks this age on re-entry so missed sweeps cannot revive stale
/// temporal state.
pub(crate) const TEMPORAL_DOMAIN_TTL_FRAMES: u64 = 120;

/// Stable identity for state that belongs to one scene/view timeline.
///
/// Feature histories and the renderer's previous-view state share this key,
/// but retain independent lifetimes: disabling one feature must not reset the
/// view state used by another temporal consumer.
/// Explicit-view rendering supplies `ViewId::as_u128()`. The legacy low-level
/// `RenderCamera` adapter may still supply a camera source ID; new views use a
/// separate identity namespace even when several views read the same camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TemporalDomainKey {
    scene_id: u32,
    view_id: u128,
}

impl TemporalDomainKey {
    #[must_use]
    pub const fn new(scene_id: u32, view_id: u128) -> Self {
        Self { scene_id, view_id }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PersistentTextureId(u64);

impl PersistentTextureId {
    fn new() -> Self {
        Self(NEXT_PERSISTENT_TEXTURE_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Complete physical specification for a logical persistent texture.
///
/// `canonical_view_dimension` describes the view returned by the ordinary RDG
/// resolvers. The backing texture remains available through that view, so live
/// prepare code may create additional per-mip or storage views without making
/// those view shapes part of the graph's physical-resource model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PersistentTextureSpec {
    pub desc: TextureDesc,
    pub canonical_view_dimension: Option<wgpu::TextureViewDimension>,
}

impl PersistentTextureSpec {
    #[must_use]
    pub const fn new(
        desc: TextureDesc,
        canonical_view_dimension: Option<wgpu::TextureViewDimension>,
    ) -> Self {
        Self {
            desc,
            canonical_view_dimension,
        }
    }

    #[must_use]
    pub const fn default_view(desc: TextureDesc) -> Self {
        Self::new(desc, None)
    }
}

/// A graph-importable logical persistent texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PersistentTextureRef {
    pub id: PersistentTextureId,
    pub spec: PersistentTextureSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HistorySetId(u64);

impl HistorySetId {
    fn new() -> Self {
        Self(NEXT_HISTORY_SET_ID.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistoryTextureRef {
    pub id: PersistentTextureId,
    pub desc: TextureDesc,
}

impl From<HistoryTextureRef> for PersistentTextureRef {
    fn from(texture: HistoryTextureRef) -> Self {
        Self {
            id: texture.id,
            spec: PersistentTextureSpec::default_view(texture.desc),
        }
    }
}

/// Stable identity for an ordinary persistent cache entry.
///
/// IDs are globally monotonic and never reused. A feature should allocate one
/// ID for each independently invalidated cache entry and retain it across
/// frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheId(u64);

impl CacheId {
    fn new() -> Self {
        Self(NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Caller-defined identity of the contents expected in a cache entry.
///
/// The registry deliberately does not hash engine objects itself. Callers can
/// combine asset IDs, revisions, quality settings, shader variants, and every
/// other dependency that can change generated contents into this stable value,
/// without putting feature-specific state in graph storage. Omitting a source
/// or version dependency can incorrectly reuse stale GPU contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(u128);

impl CacheKey {
    #[must_use]
    pub const fn new(value: u128) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u128 {
        self.0
    }
}

impl From<u64> for CacheKey {
    fn from(value: u64) -> Self {
        Self(u128::from(value))
    }
}

impl From<u128> for CacheKey {
    fn from(value: u128) -> Self {
        Self(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheCommitToken {
    pub(crate) cache_id: CacheId,
    pub(crate) key: CacheKey,
    pub(crate) epoch: u64,
    pub(crate) generation: u64,
    pub(crate) attempt_serial: u64,
}

/// One frame's logical plan for an ordinary persistent cache entry.
#[derive(Debug, Clone, Copy)]
pub struct CachePlan<const N: usize> {
    pub textures: [PersistentTextureRef; N],
    /// Whether the textures already contain successfully submitted contents
    /// for `key` and the requested specifications.
    pub valid: bool,
    pub epoch: u64,
    /// Publication capability for an invalid entry. A valid entry is strictly
    /// read-only until [`HistoryRegistry::invalidate_cache`] is called, which
    /// prevents a partially culled refresh from corrupting an otherwise valid
    /// multi-texture cache group.
    pub commit: Option<CacheCommitToken>,
}

/// Strongly typed acknowledgement of a cache publication performed after GPU
/// command submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachePublicationReceipt {
    pub cache_id: CacheId,
    pub key: CacheKey,
    pub epoch: u64,
    pub generation: u64,
    pub attempt_serial: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistoryCommitToken {
    pub(crate) set_id: HistorySetId,
    pub(crate) epoch: u64,
    pub(crate) write_bank: u8,
    pub(crate) temporal_serial: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct HistoryPlan<const N: usize> {
    pub previous: [HistoryTextureRef; N],
    pub next: [HistoryTextureRef; N],
    pub valid: bool,
    pub commit: HistoryCommitToken,
    pub(crate) in_place: bool,
}

struct HistorySetRecord {
    in_place: bool,
    epoch: u64,
    valid: bool,
    committed_bank: u8,
    descriptors: Vec<TextureDesc>,
    members: Vec<[PersistentTextureId; 2]>,
    last_planned_serial: Option<u64>,
    last_plan_valid: bool,
    last_reset_serial: Option<u64>,
    last_commit_serial: Option<u64>,
}

impl HistorySetRecord {
    fn new(descriptors: &[TextureDesc], in_place: bool) -> Self {
        Self {
            in_place,
            epoch: 0,
            valid: false,
            committed_bank: 0,
            descriptors: descriptors.to_vec(),
            members: descriptors
                .iter()
                .map(|_| Self::new_member(in_place))
                .collect(),
            last_planned_serial: None,
            last_plan_valid: false,
            last_reset_serial: None,
            last_commit_serial: None,
        }
    }

    fn new_member(in_place: bool) -> [PersistentTextureId; 2] {
        let first = PersistentTextureId::new();
        [
            first,
            if in_place {
                first
            } else {
                PersistentTextureId::new()
            },
        ]
    }

    fn reset_for_descriptors(
        &mut self,
        descriptors: &[TextureDesc],
        in_place: bool,
    ) -> Vec<PersistentTextureId> {
        self.epoch = self.epoch.wrapping_add(1);
        self.valid = false;
        self.committed_bank = 0;
        self.descriptors.clear();
        self.descriptors.extend_from_slice(descriptors);
        let retired = if self.members.len() == descriptors.len() && self.in_place == in_place {
            Vec::new()
        } else {
            let retired = self.members.iter().flatten().copied().collect();
            self.members = descriptors
                .iter()
                .map(|_| Self::new_member(in_place))
                .collect();
            retired
        };
        self.in_place = in_place;
        self.last_planned_serial = None;
        self.last_plan_valid = false;
        self.last_commit_serial = None;
        retired
    }

    fn invalidate(&mut self, temporal_serial: Option<u64>) {
        self.epoch = self.epoch.wrapping_add(1);
        self.valid = false;
        self.last_plan_valid = false;
        self.last_reset_serial = temporal_serial;
        self.last_commit_serial = None;
    }
}

struct CacheRecord {
    epoch: u64,
    valid: bool,
    key: CacheKey,
    specs: Vec<PersistentTextureSpec>,
    members: Vec<PersistentTextureId>,
    generation: u64,
    last_planned_serial: Option<u64>,
    last_commit_generation: Option<u64>,
    /// Last successfully published state retained while a replacement is
    /// staged into the same logical texture IDs. It can be restored only when
    /// graph compilation proves that none of the replacement resources were
    /// touched by a live reader or writer.
    rollback: Option<CacheRollbackState>,
}

struct CacheRollbackState {
    epoch: u64,
    key: CacheKey,
    specs: Vec<PersistentTextureSpec>,
    last_commit_generation: Option<u64>,
}

impl CacheRecord {
    fn new(key: CacheKey, specs: &[PersistentTextureSpec]) -> Self {
        Self {
            epoch: 0,
            valid: false,
            key,
            specs: specs.to_vec(),
            members: specs.iter().map(|_| PersistentTextureId::new()).collect(),
            generation: 0,
            last_planned_serial: None,
            last_commit_generation: None,
            rollback: None,
        }
    }

    fn reset(
        &mut self,
        key: CacheKey,
        specs: &[PersistentTextureSpec],
    ) -> Vec<PersistentTextureId> {
        let member_count_unchanged = self.members.len() == specs.len();
        if self.valid && member_count_unchanged {
            self.rollback = Some(CacheRollbackState {
                epoch: self.epoch,
                key: self.key,
                specs: self.specs.clone(),
                last_commit_generation: self.last_commit_generation,
            });
        } else if !member_count_unchanged {
            // A changed group shape allocates new logical IDs and cannot
            // safely restore the old bank in place.
            self.rollback = None;
        }

        self.epoch = self.epoch.wrapping_add(1);
        self.valid = false;
        self.key = key;
        self.specs.clear();
        self.specs.extend_from_slice(specs);
        let retired = if member_count_unchanged {
            Vec::new()
        } else {
            let retired = std::mem::take(&mut self.members);
            self.members = specs.iter().map(|_| PersistentTextureId::new()).collect();
            retired
        };
        self.last_planned_serial = None;
        self.last_commit_generation = None;
        retired
    }
}

struct PersistentTextureRecord {
    spec: PersistentTextureSpec,
    view: Tracked<wgpu::TextureView>,
}

/// Renderer-owned registry for cross-frame persistent textures.
#[derive(Default)]
pub struct HistoryRegistry {
    sets: FxHashMap<HistorySetId, HistorySetRecord>,
    active_cache_ids: FxHashSet<CacheId>,
    caches: FxHashMap<CacheId, CacheRecord>,
    logical_specs: FxHashMap<PersistentTextureId, PersistentTextureSpec>,
    textures: FxHashMap<PersistentTextureId, PersistentTextureRecord>,
}

impl HistoryRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate a logical history-set identity. This performs no WGPU work.
    pub fn create_set(&mut self) -> HistorySetId {
        let id = HistorySetId::new();
        debug_assert!(!self.sets.contains_key(&id));
        id
    }

    /// Allocate a stable ordinary-cache identity. This performs no WGPU work.
    pub fn create_cache(&mut self) -> CacheId {
        let id = CacheId::new();
        let inserted = self.active_cache_ids.insert(id);
        debug_assert!(inserted && !self.caches.contains_key(&id));
        id
    }

    /// Atomically retire a logical set and every materialized texture bank it
    /// owns. Set IDs are globally monotonic and are never reused, so stale
    /// commit tokens cannot target a later domain after retirement.
    pub(crate) fn remove_set(&mut self, set_id: HistorySetId) -> bool {
        let Some(record) = self.sets.remove(&set_id) else {
            return false;
        };

        for id in record.members.into_iter().flatten() {
            self.textures.remove(&id);
            self.logical_specs.remove(&id);
        }
        true
    }

    /// Atomically retire an ordinary cache entry and all of its physical
    /// textures. Cache IDs are never reused, so every outstanding token is
    /// rejected after this call.
    pub fn remove_cache(&mut self, cache_id: CacheId) -> bool {
        if !self.active_cache_ids.remove(&cache_id) {
            return false;
        }

        if let Some(record) = self.caches.remove(&cache_id) {
            for id in record.members {
                self.textures.remove(&id);
                self.logical_specs.remove(&id);
            }
        }
        true
    }

    /// Plan one frame of a grouped ping-pong history set.
    ///
    /// Descriptor changes and explicit resets invalidate the previous bank.
    /// A planned-but-unsubmitted attempt makes the next plan invalid. Frames
    /// spent rendering other history domains do not break this set's
    /// continuity. `temporal_serial` must therefore be local to this history
    /// domain rather than the renderer's global frame counter.
    pub fn plan_set<const N: usize>(
        &mut self,
        set_id: HistorySetId,
        descriptors: [TextureDesc; N],
        temporal_serial: u64,
        reset: bool,
    ) -> HistoryPlan<N> {
        self.plan_set_with_storage(set_id, descriptors, temporal_serial, reset, false)
    }

    /// Plan histories whose old contents are consumed before a later pass
    /// completely replaces them. Logical bank tokens still alternate, but each
    /// member has one physical allocation. Import through the graph's dedicated
    /// in-place history API so its read-before-overwrite hazards remain visible.
    pub(crate) fn plan_in_place_set<const N: usize>(
        &mut self,
        set_id: HistorySetId,
        descriptors: [TextureDesc; N],
        temporal_serial: u64,
        reset: bool,
    ) -> HistoryPlan<N> {
        self.plan_set_with_storage(set_id, descriptors, temporal_serial, reset, true)
    }

    fn plan_set_with_storage<const N: usize>(
        &mut self,
        set_id: HistorySetId,
        descriptors: [TextureDesc; N],
        temporal_serial: u64,
        reset: bool,
        in_place: bool,
    ) -> HistoryPlan<N> {
        let (plan, retired_ids) = {
            let record = self
                .sets
                .entry(set_id)
                .or_insert_with(|| HistorySetRecord::new(&descriptors, in_place));

            let descriptors_changed =
                record.descriptors.as_slice() != descriptors || record.in_place != in_place;
            let reset_applied = reset && record.last_reset_serial != Some(temporal_serial);
            let retired_ids = if descriptors_changed {
                record.last_reset_serial = Some(temporal_serial);
                record.reset_for_descriptors(&descriptors, in_place)
            } else if reset_applied {
                record.invalidate(Some(temporal_serial));
                Vec::new()
            } else {
                Vec::new()
            };

            debug_assert_eq!(record.members.len(), N);
            let read_bank = usize::from(record.committed_bank);
            let write_bank = 1 - read_bank;
            let repeated_plan = !descriptors_changed
                && !reset_applied
                && record.last_planned_serial == Some(temporal_serial);
            let valid = if repeated_plan {
                record.last_plan_valid
            } else {
                record.valid
                    && record
                        .last_commit_serial
                        .is_some_and(|last| last.checked_add(1) == Some(temporal_serial))
            };

            let previous = std::array::from_fn(|index| HistoryTextureRef {
                id: record.members[index][read_bank],
                desc: descriptors[index],
            });
            let next = std::array::from_fn(|index| HistoryTextureRef {
                id: record.members[index][write_bank],
                desc: descriptors[index],
            });
            record.last_planned_serial = Some(temporal_serial);
            record.last_plan_valid = valid;

            (
                HistoryPlan {
                    in_place,
                    previous,
                    next,
                    valid,
                    commit: HistoryCommitToken {
                        set_id,
                        epoch: record.epoch,
                        write_bank: write_bank as u8,
                        temporal_serial,
                    },
                },
                retired_ids,
            )
        };

        for id in retired_ids {
            self.textures.remove(&id);
            self.logical_specs.remove(&id);
        }
        for texture in plan.previous.into_iter().chain(plan.next) {
            self.logical_specs.insert(
                texture.id,
                PersistentTextureSpec::default_view(texture.desc),
            );
        }
        plan
    }

    /// Queue submission has overwritten this allocation, even if publication
    /// later fails. Discard the old validity without revoking the current token:
    /// a complete, current commit below may publish the new contents normally.
    pub(crate) fn note_submitted_in_place_write(
        &mut self,
        token: HistoryCommitToken,
        written: PersistentTextureId,
    ) {
        let Some(record) = self.sets.get_mut(&token.set_id) else {
            return;
        };
        if record.in_place
            && record
                .members
                .iter()
                .any(|member| member.contains(&written))
        {
            record.valid = false;
            record.last_plan_valid = false;
            record.last_commit_serial = None;
        }
    }

    /// Plan one attempt to populate or consume an ordinary persistent cache.
    ///
    /// `attempt_serial` identifies a graph-build attempt (normally the renderer
    /// frame index) and must be monotonic for this cache ID. Repeating a plan
    /// with the same serial, key, and specs is idempotent and returns the same
    /// token. Advancing the serial invalidates older unsubmitted tokens without
    /// invalidating already-published contents. A key or specification change
    /// stages an invalid replacement and advances the entry epoch. Physical
    /// textures are recreated only if a live pass touches them after DPE. If
    /// the logical member count is unchanged and every registered resource is
    /// completely untouched, the graph restores the last submitted state
    /// without exposing the replacement. A member-count change retires the old
    /// logical group immediately and therefore cannot be rolled back in place.
    pub fn plan_cache<const N: usize>(
        &mut self,
        cache_id: CacheId,
        key: CacheKey,
        specs: [PersistentTextureSpec; N],
        attempt_serial: u64,
    ) -> CachePlan<N> {
        assert!(N > 0, "persistent cache requires at least one texture");
        assert!(
            self.active_cache_ids.contains(&cache_id),
            "persistent cache ID is retired or was not created by this registry"
        );

        let (plan, retired_ids) = {
            let record = self
                .caches
                .entry(cache_id)
                .or_insert_with(|| CacheRecord::new(key, &specs));

            assert!(
                record
                    .last_planned_serial
                    .is_none_or(|last| attempt_serial >= last),
                "persistent cache attempt serial moved backwards"
            );
            let desired_changed = record.key != key || record.specs.as_slice() != specs;
            assert!(
                !(desired_changed && record.last_planned_serial == Some(attempt_serial)),
                "persistent cache planned with conflicting key/spec in one attempt"
            );
            let retired_ids = if desired_changed {
                record.reset(key, &specs)
            } else {
                Vec::new()
            };

            let repeated_plan =
                !desired_changed && record.last_planned_serial == Some(attempt_serial);
            if !repeated_plan {
                record.generation = record.generation.wrapping_add(1);
                record.last_planned_serial = Some(attempt_serial);
            }

            debug_assert_eq!(record.members.len(), N);
            let textures = std::array::from_fn(|index| PersistentTextureRef {
                id: record.members[index],
                spec: specs[index],
            });
            (
                CachePlan {
                    textures,
                    valid: record.valid,
                    epoch: record.epoch,
                    commit: (!record.valid).then_some(CacheCommitToken {
                        cache_id,
                        key,
                        epoch: record.epoch,
                        generation: record.generation,
                        attempt_serial,
                    }),
                },
                retired_ids,
            )
        };

        for id in retired_ids {
            self.textures.remove(&id);
            self.logical_specs.remove(&id);
        }
        for texture in plan.textures {
            self.logical_specs.insert(texture.id, texture.spec);
        }
        plan
    }

    /// Explicitly invalidate a cache entry before requesting a refresh.
    ///
    /// Valid entries never expose a commit token. Requiring this transition
    /// before rewriting ensures a partially live writer group cannot damage
    /// contents that remain marked valid.
    pub fn invalidate_cache(&mut self, cache_id: CacheId) -> bool {
        let Some(record) = self.caches.get_mut(&cache_id) else {
            return false;
        };
        if record.valid {
            record.rollback = Some(CacheRollbackState {
                epoch: record.epoch,
                key: record.key,
                specs: record.specs.clone(),
                last_commit_generation: record.last_commit_generation,
            });
        }
        record.epoch = record.epoch.wrapping_add(1);
        record.valid = false;
        record.last_commit_generation = None;
        true
    }

    /// Finalize every invalid ordinary cache represented by this graph after
    /// DPE and before any logical member can be materialized.
    ///
    /// Cache membership comes exclusively from registry-owned
    /// [`CacheRecord::members`]. `imported_touches` may contain history IDs and
    /// members from multiple caches; an invalid cache participates when at
    /// least one of its canonical members was imported. Missing canonical
    /// members are necessarily untouched.
    ///
    /// Registered publication requests are validation inputs only. Every token
    /// must still identify the current invalid attempt and its writer set must
    /// exactly equal the canonical member group. Rollback/discard decisions do
    /// not depend on a request being registered.
    ///
    /// Returns whether any canonical member of a participating invalid cache
    /// was touched by a live reader or writer.
    pub(crate) fn finalize_cache_attempts_after_dpe<'a>(
        &mut self,
        imported_touches: &[(PersistentTextureId, bool)],
        registered_requests: impl IntoIterator<Item = (CacheCommitToken, &'a [PersistentTextureId])>,
    ) -> bool {
        for (token, required_writes) in registered_requests {
            let record = self
                .caches
                .get(&token.cache_id)
                .expect("persistent cache finalization token targets an unknown cache");
            assert!(
                !record.valid
                    && record.key == token.key
                    && record.epoch == token.epoch
                    && record.generation == token.generation
                    && record.last_planned_serial == Some(token.attempt_serial),
                "persistent cache finalization token is stale"
            );
            assert!(
                required_writes.len() == record.members.len()
                    && record
                        .members
                        .iter()
                        .all(|member| required_writes.contains(member)),
                "persistent cache commit writer set does not match canonical members"
            );
        }

        let mut actions = Vec::new();
        let mut any_cache_member_touched = false;
        for (&cache_id, record) in &self.caches {
            if record.valid {
                continue;
            }

            let mut any_member_imported = false;
            let mut any_member_touched = false;
            for &(id, touched) in imported_touches {
                if record.members.contains(&id) {
                    any_member_imported = true;
                    any_member_touched |= touched;
                }
            }
            if !any_member_imported {
                continue;
            }

            let attempt_serial = record
                .last_planned_serial
                .expect("imported invalid cache has no planned attempt");
            actions.push((
                CacheCommitToken {
                    cache_id,
                    key: record.key,
                    epoch: record.epoch,
                    generation: record.generation,
                    attempt_serial,
                },
                any_member_touched,
            ));
            any_cache_member_touched |= any_member_touched;
        }

        for (token, any_member_touched) in actions {
            if any_member_touched {
                self.discard_cache_rollback(token);
            } else {
                self.rollback_cache(token);
            }
        }
        any_cache_member_touched
    }

    /// Restore the last published state after DPE left every resource in the
    /// latest replacement plan completely untouched.
    ///
    /// This is intentionally token-checked and may only be called when no live
    /// reader or writer touched a member. Reusing the same logical IDs is then
    /// safe: persistent materialization also skips the resources, so their
    /// physical textures still contain the published contents.
    pub(crate) fn rollback_cache(&mut self, token: CacheCommitToken) -> bool {
        let restored = {
            let Some(record) = self.caches.get_mut(&token.cache_id) else {
                return false;
            };
            if record.valid
                || record.key != token.key
                || record.epoch != token.epoch
                || record.generation != token.generation
                || record.last_planned_serial != Some(token.attempt_serial)
            {
                return false;
            }
            let Some(rollback) = record.rollback.as_ref() else {
                return false;
            };
            if rollback.specs.len() != record.members.len() {
                return false;
            }
            let rollback = record
                .rollback
                .take()
                .expect("rollback was validated immediately above");

            record.epoch = rollback.epoch;
            record.valid = true;
            record.key = rollback.key;
            record.specs = rollback.specs;
            record.last_commit_generation = rollback.last_commit_generation;

            record
                .members
                .iter()
                .copied()
                .zip(record.specs.iter().copied())
                .collect::<Vec<_>>()
        };

        for (id, spec) in restored {
            self.logical_specs.insert(id, spec);
        }
        true
    }

    /// Permanently discard the staged publication retained for rollback.
    ///
    /// Once any replacement member has been materialized or written, its
    /// physical contents may no longer match the old key/specification. The
    /// cache must remain invalid until a complete writer group publishes a new
    /// value; a later all-dead attempt must not revive the old publication.
    pub(crate) fn discard_cache_rollback(&mut self, token: CacheCommitToken) -> bool {
        let Some(record) = self.caches.get_mut(&token.cache_id) else {
            return false;
        };
        if record.valid
            || record.key != token.key
            || record.epoch != token.epoch
            || record.generation != token.generation
            || record.last_planned_serial != Some(token.attempt_serial)
        {
            return false;
        }
        record.rollback.take().is_some()
    }

    /// Returns whether an ordinary cache currently contains published
    /// contents for exactly `key`.
    #[must_use]
    pub(crate) fn is_cache_valid(&self, cache_id: CacheId, key: CacheKey) -> bool {
        self.caches
            .get(&cache_id)
            .is_some_and(|record| record.valid && record.key == key)
    }

    /// Resolve one canonical texture view from a valid ordinary cache entry.
    ///
    /// This read-only bridge is intended for bindings assembled before or
    /// outside pass prepare (notably the renderer-global PMREM binding). It
    /// never exposes invalid, stale-key, or merely planned contents.
    #[must_use]
    pub(crate) fn get_valid_cache_texture_view(
        &self,
        cache_id: CacheId,
        key: CacheKey,
        index: usize,
    ) -> Option<&Tracked<wgpu::TextureView>> {
        let record = self.caches.get(&cache_id)?;
        if !record.valid || record.key != key {
            return None;
        }
        let texture_id = *record.members.get(index)?;
        self.textures.get(&texture_id).map(|texture| &texture.view)
    }

    pub fn invalidate(&mut self, set_id: HistorySetId) {
        if let Some(record) = self.sets.get_mut(&set_id) {
            record.invalidate(None);
        }
    }

    fn assert_texture_spec_is_current(&self, id: PersistentTextureId, spec: PersistentTextureSpec) {
        assert_eq!(
            self.logical_specs.get(&id),
            Some(&spec),
            "persistent texture {id:?} imported with an unplanned or stale specification"
        );
    }

    pub(crate) fn materialize_texture(
        &mut self,
        device: &wgpu::Device,
        label: &'static str,
        id: PersistentTextureId,
        spec: PersistentTextureSpec,
    ) {
        self.assert_texture_spec_is_current(id, spec);
        let needs_recreate = self
            .textures
            .get(&id)
            .is_none_or(|texture| texture.spec != spec);
        if !needs_recreate {
            return;
        }

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: spec.desc.size,
            mip_level_count: spec.desc.mip_level_count,
            sample_count: spec.desc.sample_count,
            dimension: spec.desc.dimension,
            format: spec.desc.format,
            usage: spec.desc.usage,
            view_formats: &[],
        });
        let view = Tracked::new(texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: spec.canonical_view_dimension,
            ..Default::default()
        }));
        self.textures
            .insert(id, PersistentTextureRecord { spec, view });
    }

    #[must_use]
    pub fn get_texture_view(&self, id: PersistentTextureId) -> &Tracked<wgpu::TextureView> {
        &self
            .textures
            .get(&id)
            .unwrap_or_else(|| panic!("persistent texture {id:?} was not materialized"))
            .view
    }

    #[must_use]
    pub(crate) fn is_texture_materialized(&self, id: PersistentTextureId) -> bool {
        self.textures.contains_key(&id)
    }

    /// Validate a grouped history publication without mutating registry state.
    ///
    /// RenderGraph uses this after Queue submission to preflight every live
    /// history group before publishing the first one. A stale token therefore
    /// cannot leave a multi-group frame partially published.
    #[must_use]
    pub(crate) fn preflight_history_commit(
        &self,
        token: HistoryCommitToken,
        written_textures: &[PersistentTextureId],
    ) -> bool {
        let Some(record) = self.sets.get(&token.set_id) else {
            return false;
        };
        let write_bank = usize::from(token.write_bank);
        record.epoch == token.epoch
            && record.last_planned_serial == Some(token.temporal_serial)
            && record
                .last_commit_serial
                .is_none_or(|last| last < token.temporal_serial)
            && token.write_bank <= 1
            && token.write_bank != record.committed_bank
            && written_textures.len() == record.members.len()
            && record
                .members
                .iter()
                .all(|member| written_textures.contains(&member[write_bank]))
    }

    /// Publish a grouped history bank after successful queue submission.
    pub(crate) fn commit(
        &mut self,
        token: HistoryCommitToken,
        written_textures: &[PersistentTextureId],
    ) -> bool {
        if !self.preflight_history_commit(token, written_textures) {
            return false;
        }
        let Some(record) = self.sets.get_mut(&token.set_id) else {
            return false;
        };
        record.committed_bank = token.write_bank;
        record.valid = true;
        record.last_commit_serial = Some(token.temporal_serial);
        true
    }

    /// Validate an ordinary-cache publication without mutating registry state.
    #[must_use]
    pub(crate) fn preflight_cache_commit(
        &self,
        token: CacheCommitToken,
        written_textures: &[PersistentTextureId],
    ) -> bool {
        let Some(record) = self.caches.get(&token.cache_id) else {
            return false;
        };
        !record.valid
            && record.key == token.key
            && record.epoch == token.epoch
            && record.generation == token.generation
            && record.last_planned_serial == Some(token.attempt_serial)
            && record.last_commit_generation != Some(token.generation)
            && written_textures.len() == record.members.len()
            && record
                .members
                .iter()
                .all(|member| written_textures.contains(member))
    }

    /// Publish an ordinary cache entry after successful queue submission.
    ///
    /// The token must belong to the latest plan, must not have been consumed,
    /// and the complete planned texture group must have been written. Failed
    /// validation leaves the cache invalid and returns no receipt.
    pub(crate) fn commit_cache(
        &mut self,
        token: CacheCommitToken,
        written_textures: &[PersistentTextureId],
    ) -> Option<CachePublicationReceipt> {
        if !self.preflight_cache_commit(token, written_textures) {
            return None;
        }
        let record = self.caches.get_mut(&token.cache_id)?;
        record.valid = true;
        record.last_commit_generation = Some(token.generation);
        record.rollback = None;
        Some(CachePublicationReceipt {
            cache_id: token.cache_id,
            key: token.key,
            epoch: token.epoch,
            generation: token.generation,
            attempt_serial: token.attempt_serial,
        })
    }

    #[cfg(test)]
    fn physical_texture_count(&self) -> usize {
        self.textures.len()
    }

    #[cfg(test)]
    fn history_set_count(&self) -> usize {
        self.sets.len()
    }

    #[cfg(test)]
    fn cache_count(&self) -> usize {
        self.active_cache_ids.len()
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;

    fn desc(width: u32) -> TextureDesc {
        TextureDesc::new_2d(
            width,
            64,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
    }

    fn spec(width: u32) -> PersistentTextureSpec {
        PersistentTextureSpec::default_view(desc(width))
    }

    fn commit_history<const N: usize>(
        registry: &mut HistoryRegistry,
        plan: HistoryPlan<N>,
    ) -> bool {
        registry.commit(plan.commit, &plan.next.map(|texture| texture.id))
    }

    fn commit_cache<const N: usize>(
        registry: &mut HistoryRegistry,
        plan: CachePlan<N>,
    ) -> Option<CachePublicationReceipt> {
        registry.commit_cache(plan.commit?, &plan.textures.map(|texture| texture.id))
    }

    fn assert_panics_with(expected: &str, action: impl FnOnce()) {
        let payload = catch_unwind(AssertUnwindSafe(action)).expect_err("operation must panic");
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("non-string panic payload");
        assert!(
            message.contains(expected),
            "panic `{message}` did not contain `{expected}`"
        );
    }

    #[test]
    fn history_banks_ping_pong_only_after_a_complete_current_commit() {
        let mut registry = HistoryRegistry::new();
        let set = registry.create_set();
        let descriptors = [desc(64), desc(32)];

        let first = registry.plan_set(set, descriptors, 1, false);
        let repeated = registry.plan_set(set, descriptors, 1, false);
        assert!(!first.valid);
        assert_eq!(first.previous, repeated.previous);
        assert_eq!(first.next, repeated.next);
        assert_eq!(first.commit, repeated.commit);

        assert!(!registry.commit(first.commit, &[first.next[0].id]));
        assert!(!registry.commit(first.commit, &[first.previous[0].id, first.previous[1].id]));
        assert!(commit_history(&mut registry, first));
        assert!(!commit_history(&mut registry, repeated));

        let second = registry.plan_set(set, descriptors, 2, false);
        assert!(second.valid);
        assert_eq!(second.previous, first.next);
        assert_eq!(second.next, first.previous);
    }

    #[test]
    fn history_reset_gap_and_descriptor_change_invalidate_without_aliasing() {
        let mut registry = HistoryRegistry::new();
        let set = registry.create_set();

        let stale = registry.plan_set(set, [desc(64)], 1, false);
        let reset = registry.plan_set(set, [desc(64)], 1, true);
        let repeated_reset = registry.plan_set(set, [desc(64)], 1, true);
        assert!(!commit_history(&mut registry, stale));
        assert_eq!(reset.previous, repeated_reset.previous);
        assert_eq!(reset.next, repeated_reset.next);
        assert_eq!(reset.commit, repeated_reset.commit);
        assert!(commit_history(&mut registry, reset));

        let skipped = registry.plan_set(set, [desc(64)], 3, false);
        assert!(!skipped.valid);
        assert!(commit_history(&mut registry, skipped));

        let resized = registry.plan_set(set, [desc(128)], 4, false);
        assert!(!resized.valid);
        assert_eq!(resized.previous[0].id, skipped.next[0].id);
        assert_eq!(resized.next[0].id, skipped.previous[0].id);
        assert_eq!(registry.physical_texture_count(), 0);
    }

    #[test]
    fn sequential_history_retries_preserve_only_unsubmitted_contents() {
        let mut registry = HistoryRegistry::new();
        let set = registry.create_set();
        let descriptors = [desc(64), desc(32)];
        let first = registry.plan_in_place_set(set, descriptors, 1, false);
        assert!(commit_history(&mut registry, first));

        let next = registry.plan_in_place_set(set, descriptors, 2, false);
        assert!(next.valid);
        // An abandoned command buffer never overwrites the published frame.
        let retry = registry.plan_in_place_set(set, descriptors, 2, false);
        assert!(retry.valid);
        assert_eq!(retry.commit, next.commit);

        // Even a partial queued write destroys the paired previous contents.
        registry.note_submitted_in_place_write(next.commit, next.next[0].id);
        assert!(!registry.commit(next.commit, &[next.next[0].id]));
        let retry = registry.plan_in_place_set(set, descriptors, 2, false);
        assert!(!retry.valid);
        assert!(commit_history(&mut registry, retry));
        assert!(registry.plan_in_place_set(set, descriptors, 3, false).valid);

        // A storage-mode change cannot expose two logical banks aliasing one
        // texture to a consumer that requires simultaneous read/write targets.
        let ping_pong = registry.plan_set(set, descriptors, 3, false);
        assert!(!ping_pong.valid);
        assert_ne!(ping_pong.previous[0].id, ping_pong.next[0].id);
        assert!(!commit_history(&mut registry, retry));
    }

    #[test]
    fn retired_history_rejects_tokens_and_never_reuses_identity() {
        let mut registry = HistoryRegistry::new();
        let retired = registry.create_set();
        let pending = registry.plan_set(retired, [desc(64), desc(32)], 1, false);

        assert_eq!(registry.history_set_count(), 1);
        assert!(registry.remove_set(retired));
        assert_eq!(registry.history_set_count(), 0);
        assert!(!commit_history(&mut registry, pending));
        assert!(!registry.remove_set(retired));

        let replacement = registry.create_set();
        assert_ne!(replacement, retired);
        assert!(
            !registry
                .plan_set(replacement, [desc(64), desc(32)], 1, false)
                .valid
        );
    }

    #[test]
    fn cache_publication_requires_the_complete_latest_attempt() {
        let mut registry = HistoryRegistry::new();
        let cache = registry.create_cache();
        let key = CacheKey::new(7);

        let stale = registry.plan_cache(cache, key, [spec(64), spec(32)], 10);
        let repeated = registry.plan_cache(cache, key, [spec(64), spec(32)], 10);
        assert!(!stale.valid);
        assert_eq!(stale.textures, repeated.textures);
        assert_eq!(stale.commit, repeated.commit);
        assert!(
            registry
                .commit_cache(
                    stale.commit.expect("invalid plan needs a token"),
                    &[stale.textures[0].id]
                )
                .is_none()
        );

        let current = registry.plan_cache(cache, key, [spec(64), spec(32)], 11);
        assert!(commit_cache(&mut registry, stale).is_none());
        let receipt = commit_cache(&mut registry, current).expect("latest full bank must publish");
        assert_eq!(receipt.cache_id, cache);
        assert_eq!(receipt.key, key);
        assert!(commit_cache(&mut registry, current).is_none());

        let warm = registry.plan_cache(cache, key, [spec(64), spec(32)], 12);
        assert!(warm.valid);
        assert!(warm.commit.is_none());
        assert_eq!(warm.textures, current.textures);
    }

    #[test]
    fn cache_key_spec_and_member_count_changes_advance_one_coherent_epoch() {
        let mut registry = HistoryRegistry::new();
        let cache = registry.create_cache();
        let first = registry.plan_cache(cache, CacheKey::new(1), [spec(64)], 1);
        assert!(commit_cache(&mut registry, first).is_some());

        let rekeyed = registry.plan_cache(cache, CacheKey::new(2), [spec(64)], 2);
        assert!(!rekeyed.valid);
        assert_eq!(rekeyed.epoch, first.epoch.wrapping_add(1));
        assert_eq!(rekeyed.textures[0].id, first.textures[0].id);
        assert!(commit_cache(&mut registry, rekeyed).is_some());

        let cube_desc = TextureDesc::new(
            128,
            128,
            6,
            1,
            1,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        );
        let cube_spec =
            PersistentTextureSpec::new(cube_desc, Some(wgpu::TextureViewDimension::Cube));
        let resized = registry.plan_cache(cache, CacheKey::new(2), [cube_spec], 3);
        assert!(!resized.valid);
        assert_eq!(resized.epoch, rekeyed.epoch.wrapping_add(1));
        assert_eq!(resized.textures[0].id, rekeyed.textures[0].id);
        assert_eq!(
            registry.logical_specs.get(&resized.textures[0].id),
            Some(&cube_spec)
        );

        let retired_member = resized.textures[0].id;
        let expanded = registry.plan_cache(cache, CacheKey::new(2), [spec(64), spec(32)], 4);
        assert!(!expanded.valid);
        assert_eq!(expanded.epoch, resized.epoch.wrapping_add(1));
        assert!(
            expanded
                .textures
                .iter()
                .all(|texture| texture.id != retired_member)
        );
        assert!(!registry.logical_specs.contains_key(&retired_member));
        assert!(commit_cache(&mut registry, resized).is_none());
        assert!(commit_cache(&mut registry, expanded).is_some());
    }

    #[test]
    fn retired_cache_and_invalid_planning_sequences_fail_closed() {
        let mut registry = HistoryRegistry::new();
        let retired = registry.create_cache();
        let pending = registry.plan_cache(retired, CacheKey::new(1), [spec(64)], 1);
        let retired_member = pending.textures[0].id;

        assert_eq!(registry.cache_count(), 1);
        assert!(registry.remove_cache(retired));
        assert_eq!(registry.cache_count(), 0);
        assert!(commit_cache(&mut registry, pending).is_none());
        assert!(!registry.remove_cache(retired));

        let replacement = registry.create_cache();
        assert_ne!(replacement, retired);
        let replacement_plan = registry.plan_cache(replacement, CacheKey::new(1), [spec(64)], 1);
        assert_ne!(replacement_plan.textures[0].id, retired_member);

        assert_panics_with("cache ID is retired", || {
            let _ = registry.plan_cache(retired, CacheKey::new(1), [spec(64)], 2);
        });

        let monotonic = registry.create_cache();
        let _ = registry.plan_cache(monotonic, CacheKey::new(9), [spec(64)], 20);
        assert_panics_with("attempt serial moved backwards", || {
            let _ = registry.plan_cache(monotonic, CacheKey::new(9), [spec(64)], 19);
        });

        let coherent = registry.create_cache();
        let _ = registry.plan_cache(coherent, CacheKey::new(1), [spec(64)], 1);
        assert_panics_with("conflicting key/spec in one attempt", || {
            let _ = registry.plan_cache(coherent, CacheKey::new(2), [spec(64)], 1);
        });
    }

    #[test]
    fn persistent_texture_import_rejects_every_noncanonical_spec() {
        fn unplanned() {
            let registry = HistoryRegistry::new();
            registry.assert_texture_spec_is_current(PersistentTextureId::new(), spec(64));
        }

        fn stale() {
            let mut registry = HistoryRegistry::new();
            let cache = registry.create_cache();
            let old = registry.plan_cache(cache, CacheKey::new(1), [spec(64)], 1);
            let _ = registry.plan_cache(cache, CacheKey::new(1), [spec(128)], 2);
            registry.assert_texture_spec_is_current(old.textures[0].id, old.textures[0].spec);
        }

        fn wrong_dimension() {
            let mut registry = HistoryRegistry::new();
            let cache = registry.create_cache();
            let plan = registry.plan_cache(cache, CacheKey::new(1), [spec(64)], 1);
            registry.assert_texture_spec_is_current(
                plan.textures[0].id,
                PersistentTextureSpec::new(desc(64), Some(wgpu::TextureViewDimension::D2Array)),
            );
        }

        for action in [unplanned as fn(), stale as fn(), wrong_dimension as fn()] {
            assert_panics_with("unplanned or stale specification", action);
        }
    }
}
