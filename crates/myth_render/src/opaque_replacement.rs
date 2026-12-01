//! Exact, per-view handoff from ordinary opaque color to a custom pass.
//!
//! The original scene remains authoritative for visibility, picking, shadows
//! and auxiliary attributes. Explicit depth-only ownership defers native depth
//! with an unconfirmed-cohort replay. A cohort may only suppress ordinary color
//! after its custom pass has encoded the replacement in this graph attempt.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::graph::capacity::{
    CapacityUsage, estimated_hash_map_footprint, shrink_hash_map_by_family_ratio,
    shrink_vec_by_family_ratio, vec_footprint,
};
use crate::graph::core::scene_submission::SceneSubmissionPlanId;
use crate::graph::extracted::{ExtractedScene, MaterialClassification};
use crate::graph::frame::{FrameSourceId, RenderLists};

/// Generational leaf and exact asset handles, shared with transparent ordering.
pub type OpaqueDrawIdentity = crate::TransparentDrawIdentity;

/// Copy ticket for one consumed cohort; an old ticket cannot match a new frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OpaqueDrawReplacementId(u64);

/// Caller-owned draw cohort for one view. Deliberately not Clone: registering it
/// consumes its fresh ticket and a later frame must create another cohort.
#[derive(Debug)]
pub struct OpaqueDrawReplacementCohort {
    pub(crate) scene_id: u32,
    id: OpaqueDrawReplacementId,
    draws: Vec<OpaqueDrawIdentity>,
    depth_only_ownership: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpaqueDrawReplacementError {
    Empty,
    DuplicateDraw,
}
impl std::fmt::Display for OpaqueDrawReplacementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid opaque replacement cohort: {self:?}")
    }
}
impl std::error::Error for OpaqueDrawReplacementError {}

impl OpaqueDrawReplacementCohort {
    pub fn new(
        scene_id: u32,
        draws: Vec<OpaqueDrawIdentity>,
    ) -> Result<Self, OpaqueDrawReplacementError> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        if draws.is_empty() {
            return Err(OpaqueDrawReplacementError::Empty);
        }
        let mut seen = FxHashSet::default();
        if draws.iter().any(|draw| !seen.insert(*draw)) {
            return Err(OpaqueDrawReplacementError::DuplicateDraw);
        }
        let id = myth_core::atomic_try_update!(NEXT, Ordering::Relaxed, Ordering::Relaxed, |n| n
            .checked_add(1))
        .expect("opaque replacement ticket exhausted");
        Ok(Self {
            scene_id,
            id: OpaqueDrawReplacementId(id),
            draws,
            depth_only_ownership: false,
        })
    }
    /// Own depth as well as opaque color in a CPU depth-only native view.
    ///
    /// The native prepass defers these exact draws until after BeforeOpaque.
    /// A confirmed replacement supplies their depth; an unconfirmed attempt
    /// replays their native depth commands before ordinary opaque color. Views
    /// needing normal, feature-ID or velocity outputs remain entirely native.
    #[must_use]
    pub fn with_depth_only_ownership(mut self) -> Self {
        self.depth_only_ownership = true;
        self
    }
    #[must_use]
    pub(crate) const fn owns_depth(&self) -> bool {
        self.depth_only_ownership
    }
    #[must_use]
    pub const fn id(&self) -> OpaqueDrawReplacementId {
        self.id
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.draws.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }
}

struct ReplacementState {
    id: OpaqueDrawReplacementId,
    can_encode: bool,
    confirmed: AtomicBool,
    depth_only_ownership: bool,
}

struct ClaimedDraw {
    slot: usize,
    accepted: bool,
}

struct ReplacementSource {
    slot: usize,
    depth_cpu_seen: bool,
}

#[derive(Default)]
pub(crate) struct OpaqueReplacementStore {
    states: Vec<ReplacementState>,
    lookup: FxHashMap<OpaqueDrawReplacementId, usize>,
    sources: FxHashMap<FrameSourceId, ReplacementSource>,
    claimed_draws: FxHashMap<OpaqueDrawIdentity, ClaimedDraw>,
    boundary: Option<usize>,
    depth_submission: Option<SceneSubmissionPlanId>,
    forward_depth_owner: Option<SceneSubmissionPlanId>,
}
impl OpaqueReplacementStore {
    pub(crate) fn capacity_usage(&self) -> CapacityUsage {
        vec_footprint(&self.states, 0)
            + estimated_hash_map_footprint(&self.lookup, 0)
            + estimated_hash_map_footprint(&self.sources, 0)
            + estimated_hash_map_footprint(&self.claimed_draws, 0)
    }
    pub(crate) fn trim_capacity(&mut self, target: usize, retained: usize) {
        assert!(
            self.states.is_empty(),
            "live opaque cohorts cannot be trimmed"
        );
        shrink_vec_by_family_ratio(&mut self.states, 0, target, retained);
        shrink_hash_map_by_family_ratio(&mut self.lookup, 0, target, retained);
        shrink_hash_map_by_family_ratio(&mut self.sources, 0, target, retained);
        shrink_hash_map_by_family_ratio(&mut self.claimed_draws, 0, target, retained);
    }
    pub(crate) fn clear(&mut self) {
        self.states.clear();
        self.lookup.clear();
        self.sources.clear();
        self.claimed_draws.clear();
        self.boundary = None;
        self.depth_submission = None;
        self.forward_depth_owner = None;
    }
    pub(crate) fn capture(
        &mut self,
        cohorts: Vec<OpaqueDrawReplacementCohort>,
        scene: &ExtractedScene,
        lists: &RenderLists,
        gpu_main_selected: bool,
    ) {
        debug_assert!(self.states.is_empty());
        if cohorts.is_empty() {
            return;
        }
        // Retain only requested identities. The view's accepted opaque stream
        // supplies extraction and ownership facts without indexing the scene.
        for cohort in cohorts {
            let slot = self.states.len();
            for draw in cohort.draws {
                assert!(
                    self.claimed_draws
                        .insert(
                            draw,
                            ClaimedDraw {
                                slot,
                                accepted: false
                            }
                        )
                        .is_none(),
                    "opaque replacement cohorts overlap in one view"
                );
            }
            self.lookup.insert(cohort.id, slot);
            self.states.push(ReplacementState {
                id: cohort.id,
                can_encode: cohort.scene_id == scene.scene_id,
                confirmed: AtomicBool::new(false),
                depth_only_ownership: cohort.depth_only_ownership,
            });
        }
        for intent in &lists.opaque {
            let Some(extracted) = lists.extracted_source(intent.source) else {
                continue;
            };
            let Some(item) = scene.render_items.get(extracted.index()) else {
                continue;
            };
            let draw = OpaqueDrawIdentity {
                node: item.node_handle,
                geometry: item.geometry,
                material: item.material,
            };
            if let Some(claim) = self.claimed_draws.get_mut(&draw) {
                claim.accepted = true;
                let state = &mut self.states[claim.slot];
                if item.material_classification.intersects(
                    MaterialClassification::TRANSPARENT | MaterialClassification::USES_TRANSMISSION,
                ) || (state.depth_only_ownership
                    && !item
                        .material_classification
                        .contains(MaterialClassification::DEPTH_WRITE))
                    || (gpu_main_selected && !lists.gpu_cpu_main_complement_contains(extracted))
                {
                    state.can_encode = false;
                }
                self.sources.insert(
                    intent.source,
                    ReplacementSource {
                        slot: claim.slot,
                        depth_cpu_seen: false,
                    },
                );
            }
        }
        for claim in self.claimed_draws.values() {
            if !claim.accepted {
                self.states[claim.slot].can_encode = false;
            }
        }
    }
    pub(crate) fn set_opaque_boundary(
        &mut self,
        index: usize,
        auxiliary_targets: bool,
        forward_owner: Option<SceneSubmissionPlanId>,
    ) {
        self.boundary = Some(index);
        if !self.states.is_empty() {
            self.forward_depth_owner = forward_owner;
        }
        if auxiliary_targets {
            // The replacement contract only supplies HDR/depth. Preserve every
            // native material/specular MRT by keeping ordinary draws intact.
            for state in &mut self.states {
                state.can_encode = false;
            }
        }
    }
    pub(crate) fn configure_depth_only(
        &mut self,
        submission: SceneSubmissionPlanId,
        allowed: bool,
    ) -> bool {
        let requested = self.states.iter().any(|s| s.depth_only_ownership);
        if !requested {
            return false;
        }
        for state in &mut self.states {
            if state.depth_only_ownership && !allowed {
                state.can_encode = false;
            }
        }
        self.depth_submission = allowed.then_some(submission);
        allowed
    }
    pub(crate) fn depth_owner_submission(&self) -> Option<SceneSubmissionPlanId> {
        // Verify the finalized native command that would supply depth if this
        // early replacement fails. Only a separate prepass may defer/replay.
        self.depth_submission.or(self.forward_depth_owner)
    }
    pub(crate) fn validate_depth_cpu_sources(
        &mut self,
        cpu: impl IntoIterator<Item = FrameSourceId>,
    ) {
        for source in self.sources.values_mut() {
            source.depth_cpu_seen = false;
        }
        // The finalized commands are authoritative, including Hybrid's CPU
        // complement. Mark requested sources only; duplicate commands do not
        // substitute for a missing cohort member.
        for source in cpu {
            if let Some(member) = self.sources.get_mut(&source) {
                member.depth_cpu_seen = true;
            }
        }
        for source in self.sources.values() {
            let state = &mut self.states[source.slot];
            if state.depth_only_ownership && !source.depth_cpu_seen {
                // A GPU-owned or unprepared source cannot transfer depth ownership.
                state.can_encode = false;
            }
        }
    }
    pub(crate) fn has_deferred_depth(&self) -> bool {
        self.depth_submission.is_some()
            && self
                .states
                .iter()
                .any(|s| s.depth_only_ownership && s.can_encode)
    }
    pub(crate) fn defers_depth(&self, source: FrameSourceId) -> bool {
        self.depth_submission.is_some()
            && self.sources.get(&source).is_some_and(|member| {
                let state = &self.states[member.slot];
                state.depth_only_ownership && state.can_encode
            })
    }
    pub(crate) fn has_fallback_depth(&self) -> bool {
        self.depth_submission.is_some()
            && self.states.iter().any(|s| {
                s.depth_only_ownership && s.can_encode && !s.confirmed.load(Ordering::Acquire)
            })
    }
    pub(crate) fn fallback_depth(&self, source: FrameSourceId) -> bool {
        self.defers_depth(source) && !self.suppresses(source)
    }
    pub(crate) fn has_sources(&self) -> bool {
        !self.sources.is_empty()
            && self
                .states
                .iter()
                .any(|state| state.confirmed.load(Ordering::Acquire))
    }
    pub(crate) fn can_encode(&self, id: OpaqueDrawReplacementId, pass: usize) -> bool {
        self.boundary.is_some_and(|boundary| pass < boundary)
            && self.lookup.get(&id).is_some_and(|&slot| {
                let state = &self.states[slot];
                state.id == id && state.can_encode && !state.confirmed.load(Ordering::Acquire)
            })
    }
    pub(crate) fn confirm(&self, id: OpaqueDrawReplacementId, pass: usize) -> bool {
        if !self.can_encode(id, pass) {
            return false;
        }
        !self.states[self.lookup[&id]]
            .confirmed
            .swap(true, Ordering::AcqRel)
    }
    pub(crate) fn suppresses(&self, source: FrameSourceId) -> bool {
        self.sources
            .get(&source)
            .is_some_and(|member| self.states[member.slot].confirmed.load(Ordering::Acquire))
    }
}
