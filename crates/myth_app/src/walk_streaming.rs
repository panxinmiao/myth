//! Package-owned Myth Collision Stream integration for Walk.

use std::error::Error;
use std::fmt;

use glam::{Affine3A, Quat, Vec3};
use myth_assets::{
    AssetServer, GaussianPackageMythCollisionBinding, MythCollisionRangeDemand,
    MythCollisionRangeError, MythCollisionRangeManager, MythCollisionRangeObservation,
    MythCollisionRangeSnapshot, MythCollisionRangeStats,
};
use myth_resources::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds, CharacterCollisionQuery,
    CharacterCollisionQueryError, CharacterCollisionTransform, CharacterCollisionTransformError,
    MythCollisionCoveragePlan, MythCollisionSnapshotError, OrientedCapsule, VerticalCapsule,
};

use crate::walk_controls::{
    StreamedWalkAdvance, WalkCommand, WalkControls, WalkControlsError, WalkUpdate,
};

/// Bounded prefetch policy for one Package-owned MCS Walk session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionWalkPolicy {
    /// Whole authenticated tiles retained beyond the current frame bound.
    pub coverage_padding_tiles: u32,
    /// Maximum ordered candidates admitted by one streamed spawn transaction.
    pub max_spawn_candidates: u32,
}

impl Default for MythCollisionWalkPolicy {
    fn default() -> Self {
        Self {
            coverage_padding_tiles: 1,
            max_spawn_candidates: 64,
        }
    }
}

impl MythCollisionWalkPolicy {
    fn validate(self) -> Result<Self, MythCollisionWalkError> {
        (self.coverage_padding_tiles <= 64
            && self.max_spawn_candidates != 0
            && self.max_spawn_candidates <= 4_096)
            .then_some(self)
            .ok_or(MythCollisionWalkError::InvalidPolicy)
    }
}

/// Observable state of the current Package collision request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MythCollisionWalkState {
    Unrequested,
    Pending,
    Ready,
    Failed,
    Stale,
    Missing,
}

/// Result of one streamed Walk display-frame transaction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MythCollisionWalkAdvance {
    /// Complete authenticated coverage was available and motion committed.
    Ready(WalkUpdate),
    /// Coverage is pending or became stale; the controller is byte-for-byte unchanged.
    Held,
}

/// Result of one streamed clean-spawn transaction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MythCollisionWalkSpawn {
    Ready(Vec3),
    Held,
}

/// Failure of Package-owned MCS Walk integration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MythCollisionWalkError {
    InvalidPolicy,
    InvalidTransform(CharacterCollisionTransformError),
    Coverage(MythCollisionSnapshotError),
    Range(MythCollisionRangeError),
    Walk(WalkControlsError),
    OutsideLattice,
    CoverageContractViolation,
}

impl fmt::Display for MythCollisionWalkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy => formatter.write_str("invalid MCS Walk streaming policy"),
            Self::InvalidTransform(error) => {
                write!(formatter, "invalid MCS Walk transform: {error}")
            }
            Self::Coverage(error) => {
                write!(formatter, "MCS Walk coverage planning failed: {error}")
            }
            Self::Range(error) => write!(formatter, "MCS Walk range request failed: {error}"),
            Self::Walk(error) => write!(formatter, "MCS Walk transaction failed: {error}"),
            Self::OutsideLattice => formatter.write_str(
                "MCS Walk capsule lies wholly outside the finite solid collision lattice",
            ),
            Self::CoverageContractViolation => formatter
                .write_str("ready MCS Walk coverage did not contain an actual controller query"),
        }
    }
}

impl Error for MythCollisionWalkError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidTransform(error) => Some(error),
            Self::Coverage(error) => Some(error),
            Self::Range(error) => Some(error),
            Self::Walk(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CharacterCollisionTransformError> for MythCollisionWalkError {
    fn from(error: CharacterCollisionTransformError) -> Self {
        Self::InvalidTransform(error)
    }
}

impl From<CharacterCollisionQueryError> for MythCollisionWalkError {
    fn from(error: CharacterCollisionQueryError) -> Self {
        Self::Walk(WalkControlsError::Collision(error))
    }
}

impl From<MythCollisionSnapshotError> for MythCollisionWalkError {
    fn from(error: MythCollisionSnapshotError) -> Self {
        Self::Coverage(error)
    }
}

impl From<MythCollisionRangeError> for MythCollisionWalkError {
    fn from(error: MythCollisionRangeError) -> Self {
        Self::Range(error)
    }
}

impl From<WalkControlsError> for MythCollisionWalkError {
    fn from(error: WalkControlsError) -> Self {
        Self::Walk(error)
    }
}

struct ActiveReady {
    plan: MythCollisionCoveragePlan,
    demand: MythCollisionRangeDemand,
    snapshot: MythCollisionRangeSnapshot,
}

struct PendingNext {
    plan: MythCollisionCoveragePlan,
    demand: MythCollisionRangeDemand,
}

/// Active/pending Package-owned MCS working sets for one Walk controller.
pub struct MythCollisionWalkSession {
    assets: AssetServer,
    source: GaussianPackageMythCollisionBinding,
    manager: MythCollisionRangeManager,
    transform: CharacterCollisionTransform,
    policy: MythCollisionWalkPolicy,
    active_ready: Option<ActiveReady>,
    pending_next: Option<PendingNext>,
}

impl fmt::Debug for MythCollisionWalkSession {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MythCollisionWalkSession")
            .field("state", &self.state())
            .field("policy", &self.policy)
            .field("transform", &self.transform)
            .finish_non_exhaustive()
    }
}

impl MythCollisionWalkSession {
    /// Creates a session from an authenticated Package MCS binding.
    pub fn from_package(
        assets: AssetServer,
        source: &GaussianPackageMythCollisionBinding,
        package_to_world: Affine3A,
        policy: MythCollisionWalkPolicy,
    ) -> Result<Self, MythCollisionWalkError> {
        let policy = policy.validate()?;
        let authored = source.resource_to_package();
        let resource_to_package = Affine3A::from_scale_rotation_translation(
            Vec3::from_array(authored.scale()),
            Quat::from_array(authored.rotation()),
            Vec3::from_array(authored.translation()),
        );
        let transform = CharacterCollisionTransform::new(package_to_world * resource_to_package)?;
        Ok(Self {
            assets,
            source: source.clone(),
            manager: source.manager().clone(),
            transform,
            policy,
            active_ready: None,
            pending_next: None,
        })
    }

    /// Current synchronous request state.
    #[must_use]
    pub fn state(&self) -> MythCollisionWalkState {
        let demand = self
            .pending_next
            .as_ref()
            .map(|pending| &pending.demand)
            .or_else(|| self.active_ready.as_ref().map(|active| &active.demand));
        let Some(demand) = demand else {
            return MythCollisionWalkState::Unrequested;
        };
        match self.manager.observe(demand.token()) {
            MythCollisionRangeObservation::Missing => MythCollisionWalkState::Missing,
            MythCollisionRangeObservation::Pending => MythCollisionWalkState::Pending,
            MythCollisionRangeObservation::Ready(_) => MythCollisionWalkState::Ready,
            MythCollisionRangeObservation::Failed(_) => MythCollisionWalkState::Failed,
            MythCollisionRangeObservation::Stale => MythCollisionWalkState::Stale,
        }
    }

    /// Current per-source transport/cache counters.
    #[must_use]
    pub fn stats(&self) -> MythCollisionRangeStats {
        self.manager.stats()
    }

    /// Releases every active or pending coverage lease without detaching the
    /// authenticated Package source.
    ///
    /// Free Flight cancellation uses this to stop retaining a working set;
    /// a later explicit retry starts with a fresh demand.
    pub fn release_coverage(&mut self) {
        self.pending_next = None;
        self.active_ready = None;
    }

    /// Advances Walk or holds the entire frame while exact coverage is pending.
    pub fn advance(
        &mut self,
        controls: &mut WalkControls,
        command: WalkCommand,
        dt: f32,
    ) -> Result<MythCollisionWalkAdvance, MythCollisionWalkError> {
        let world_bounds = controls.streamed_frame_bounds(command, dt)?;
        let active = match self.ensure_active_coverage(world_bounds) {
            Ok(active) => active,
            Err(error) => return self.fail_coverage(error),
        };
        if !active {
            return Ok(MythCollisionWalkAdvance::Held);
        }

        let (token, result) = {
            let active = self
                .active_ready
                .as_ref()
                .expect("covering MCS Walk active state must exist");
            let checked = CoverageCheckedSnapshot {
                manager: &self.manager,
                plan: active.plan,
                snapshot: &active.snapshot,
            };
            let transformed = self.transform.bind(&checked);
            (
                active.demand.token(),
                controls.advance_streamed(&transformed, command, dt),
            )
        };
        match result? {
            StreamedWalkAdvance::Ready(update) => Ok(MythCollisionWalkAdvance::Ready(update)),
            StreamedWalkAdvance::Pending => match self.manager.observe(token) {
                MythCollisionRangeObservation::Stale => {
                    self.active_ready = None;
                    Ok(MythCollisionWalkAdvance::Held)
                }
                MythCollisionRangeObservation::Failed(error) => {
                    let error = error.as_ref().clone();
                    self.fail_coverage(MythCollisionWalkError::Range(error))
                }
                MythCollisionRangeObservation::Ready(_)
                | MythCollisionRangeObservation::Pending
                | MythCollisionRangeObservation::Missing => {
                    self.fail_coverage(MythCollisionWalkError::CoverageContractViolation)
                }
            },
        }
    }

    /// Searches a finite, preplanned set of clean spawn candidates.
    pub fn spawn_from_eye_candidates(
        &mut self,
        controls: &mut WalkControls,
        candidates: &[Vec3],
        max_drop: f32,
    ) -> Result<MythCollisionWalkSpawn, MythCollisionWalkError> {
        let world_bounds = controls.streamed_spawn_bounds(
            candidates,
            max_drop,
            self.policy.max_spawn_candidates,
        )?;
        let active = match self.ensure_active_coverage(world_bounds) {
            Ok(active) => active,
            Err(error) => return self.fail_coverage(error),
        };
        if !active {
            return Ok(MythCollisionWalkSpawn::Held);
        }
        let (token, result) = {
            let active = self
                .active_ready
                .as_ref()
                .expect("covering MCS Walk active state must exist");
            let checked = CoverageCheckedSnapshot {
                manager: &self.manager,
                plan: active.plan,
                snapshot: &active.snapshot,
            };
            let transformed = self.transform.bind(&checked);
            (
                active.demand.token(),
                controls.spawn_from_clean_eye_candidates(
                    &transformed,
                    candidates,
                    max_drop,
                    self.policy.max_spawn_candidates,
                ),
            )
        };
        match result {
            Ok(eye) => Ok(MythCollisionWalkSpawn::Ready(eye)),
            Err(WalkControlsError::Collision(CharacterCollisionQueryError::Unavailable)) => {
                match self.manager.observe(token) {
                    MythCollisionRangeObservation::Stale => {
                        self.active_ready = None;
                        Ok(MythCollisionWalkSpawn::Held)
                    }
                    MythCollisionRangeObservation::Failed(error) => {
                        let error = error.as_ref().clone();
                        self.fail_coverage(MythCollisionWalkError::Range(error))
                    }
                    MythCollisionRangeObservation::Ready(_)
                    | MythCollisionRangeObservation::Pending
                    | MythCollisionRangeObservation::Missing => {
                        self.fail_coverage(MythCollisionWalkError::CoverageContractViolation)
                    }
                }
            }
            Err(error) => Err(error.into()),
        }
    }

    fn fail_coverage<T>(
        &mut self,
        error: MythCollisionWalkError,
    ) -> Result<T, MythCollisionWalkError> {
        self.release_coverage();
        Err(error)
    }

    fn ensure_active_coverage(
        &mut self,
        world_bounds: CharacterCollisionBounds,
    ) -> Result<bool, MythCollisionWalkError> {
        let local_bounds = self.transform.closed_world_bounds_to_local(world_bounds)?;
        let required = MythCollisionCoveragePlan::for_closed_local_bounds(
            self.manager.index(),
            local_bounds,
            0,
        )?
        .ok_or(MythCollisionWalkError::OutsideLattice)?;
        let desired = MythCollisionCoveragePlan::for_closed_local_bounds(
            self.manager.index(),
            local_bounds,
            self.policy.coverage_padding_tiles,
        )?
        .ok_or(MythCollisionWalkError::OutsideLattice)?;

        if self
            .pending_next
            .as_ref()
            .is_some_and(|pending| !pending.plan.covers(required))
        {
            self.pending_next = None;
        }
        self.promote_ready_pending(required)?;
        self.refresh_active()?;
        let active_covers_required = self
            .active_ready
            .as_ref()
            .is_some_and(|active| active.plan.covers(required));
        let active_covers_desired = self
            .active_ready
            .as_ref()
            .is_some_and(|active| active.plan.covers(desired));
        if !active_covers_desired && self.pending_next.is_none() {
            let demand = self
                .assets
                .request_package_myth_collision_range(&self.source, &desired)?;
            self.pending_next = Some(PendingNext {
                plan: desired,
                demand,
            });
            self.promote_ready_pending(required)?;
        }
        Ok(active_covers_required
            || self
                .active_ready
                .as_ref()
                .is_some_and(|active| active.plan.covers(required)))
    }

    fn promote_ready_pending(
        &mut self,
        required: MythCollisionCoveragePlan,
    ) -> Result<(), MythCollisionWalkError> {
        let Some(pending) = self.pending_next.as_ref() else {
            return Ok(());
        };
        match self.manager.observe(pending.demand.token()) {
            MythCollisionRangeObservation::Ready(snapshot) => {
                let available = snapshot.tile_bounds();
                let expected = pending.plan.tile_bounds();
                let available_min = available.min().as_array();
                let available_max = available.max_exclusive();
                let expected_min = expected.min().as_array();
                let expected_max = expected.max_exclusive();
                let snapshot_covers = (0..3).all(|axis| {
                    available_min[axis] <= expected_min[axis]
                        && available_max[axis] >= expected_max[axis]
                });
                if !pending.plan.covers(required) || !snapshot_covers {
                    return Err(MythCollisionWalkError::CoverageContractViolation);
                }
                let pending = self
                    .pending_next
                    .take()
                    .expect("observed MCS Walk pending state must remain present");
                self.active_ready = Some(ActiveReady {
                    plan: pending.plan,
                    demand: pending.demand,
                    snapshot,
                });
            }
            MythCollisionRangeObservation::Pending => {}
            MythCollisionRangeObservation::Missing | MythCollisionRangeObservation::Stale => {
                self.pending_next = None;
            }
            MythCollisionRangeObservation::Failed(error) => {
                let error = error.as_ref().clone();
                self.pending_next = None;
                return Err(MythCollisionWalkError::Range(error));
            }
        }
        Ok(())
    }

    fn refresh_active(&mut self) -> Result<(), MythCollisionWalkError> {
        let Some(active) = self.active_ready.as_ref() else {
            return Ok(());
        };
        match self.manager.observe(active.demand.token()) {
            MythCollisionRangeObservation::Ready(snapshot) => {
                if !snapshot.shares_storage_with(&active.snapshot) {
                    return Err(MythCollisionWalkError::CoverageContractViolation);
                }
            }
            MythCollisionRangeObservation::Failed(error) => {
                return Err(MythCollisionWalkError::Range(error.as_ref().clone()));
            }
            MythCollisionRangeObservation::Missing
            | MythCollisionRangeObservation::Pending
            | MythCollisionRangeObservation::Stale => {
                self.active_ready = None;
            }
        }
        Ok(())
    }
}

struct CoverageCheckedSnapshot<'a> {
    manager: &'a MythCollisionRangeManager,
    plan: MythCollisionCoveragePlan,
    snapshot: &'a MythCollisionRangeSnapshot,
}

impl CoverageCheckedSnapshot<'_> {
    fn require_bounds(
        &self,
        bounds: CharacterCollisionBounds,
    ) -> Result<(), CharacterCollisionQueryError> {
        let required =
            MythCollisionCoveragePlan::for_closed_local_bounds(self.manager.index(), bounds, 0)
                .map_err(|_| CharacterCollisionQueryError::Unavailable)?;
        if required.is_some_and(|required| !self.plan.covers(required)) {
            return Err(CharacterCollisionQueryError::Unavailable);
        }
        Ok(())
    }
}

impl CharacterCollisionQuery for CoverageCheckedSnapshot<'_> {
    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.require_bounds(CharacterCollisionBounds::closed_oriented_capsule_sweep(
            center,
            capsule,
            Vec3::ZERO,
        )?)?;
        self.snapshot.oriented_capsule_overlap(center, capsule)
    }

    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.require_bounds(CharacterCollisionBounds::closed_oriented_capsule_sweep(
            center,
            capsule,
            displacement,
        )?)?;
        self.snapshot
            .oriented_capsule_cast(center, capsule, displacement)
    }

    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.require_bounds(CharacterCollisionBounds::closed_vertical_capsule_sweep(
            center,
            capsule,
            Vec3::ZERO,
        )?)?;
        self.snapshot.vertical_capsule_overlap(center, capsule)
    }

    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.require_bounds(CharacterCollisionBounds::closed_vertical_capsule_sweep(
            center,
            capsule,
            displacement,
        )?)?;
        self.snapshot
            .vertical_capsule_cast(center, capsule, displacement)
    }
}
