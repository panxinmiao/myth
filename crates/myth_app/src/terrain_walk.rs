//! Transactional character movement over independently streamed LOD0 terrain.

use glam::{Affine3A, Vec3};
use myth_assets::{
    AssetServer,
    terrain::{TerrainCollisionManager, TerrainCollisionState},
};
use myth_core::NodeHandle;
use myth_resources::{CharacterCollisionQuery, CharacterCollisionQueryError, CompositeCollision};
use myth_scene::{Scene, WorldOriginError, WorldOriginShift};

use crate::{StreamedWalkAdvance, WalkCommand, WalkControls, WalkControlsError};

/// Couples the existing controller's full query envelope to collision residency.
/// Visual LOD and visibility never determine the character's collision pages.
/// Additional colliders are explicit providers in the same local world frame.
pub struct TerrainWalkSession {
    collision: TerrainCollisionManager,
}

impl TerrainWalkSession {
    #[must_use]
    pub fn new(
        assets: &AssetServer,
        owner: NodeHandle,
        origin_base_cells: [i64; 2],
        origin_height_m: f64,
    ) -> Self {
        Self {
            collision: TerrainCollisionManager::new(
                assets,
                owner,
                origin_base_cells,
                origin_height_m,
            ),
        }
    }

    #[must_use]
    pub fn collision(&self) -> &TerrainCollisionManager {
        &self.collision
    }

    pub fn collision_mut(&mut self) -> &mut TerrainCollisionManager {
        &mut self.collision
    }

    /// Pending coverage holds all motion and view state. Failed coverage reports
    /// Unavailable and also leaves the controller unchanged; inspect the manager
    /// diagnostics and explicitly retry after repairing the source.
    pub fn advance(
        &mut self,
        scene: &Scene,
        controls: &mut WalkControls,
        additional: &[&dyn CharacterCollisionQuery],
        command: WalkCommand,
        dt: f32,
    ) -> Result<StreamedWalkAdvance, WalkControlsError> {
        let bounds = controls.streamed_frame_bounds(command, dt)?;
        match self.collision.update(scene, bounds)? {
            TerrainCollisionState::Pending => return Ok(StreamedWalkAdvance::Pending),
            TerrainCollisionState::Failed => {
                return Err(CharacterCollisionQueryError::Unavailable.into());
            }
            TerrainCollisionState::Ready => {}
        }
        let snapshot = self.collision.snapshot(scene)?;
        let mut providers: Vec<&dyn CharacterCollisionQuery> = vec![snapshot.as_ref()];
        providers.extend_from_slice(additional);
        let query = CompositeCollision::new(providers);
        let before = controls.clone();
        let result = controls.advance_streamed(&query, command, dt);
        if !snapshot.is_current() {
            *controls = before;
            return Ok(StreamedWalkAdvance::Pending);
        }
        result
    }

    /// Nonblocking finite spawn search. `None` means coverage is still pending.
    /// Missing or corrupt terrain never becomes an empty spawn region.
    pub fn spawn(
        &mut self,
        scene: &Scene,
        controls: &mut WalkControls,
        additional: &[&dyn CharacterCollisionQuery],
        candidates: &[Vec3],
        max_drop: f32,
        max_candidates: u32,
    ) -> Result<Option<Vec3>, WalkControlsError> {
        let bounds = controls.streamed_spawn_bounds(candidates, max_drop, max_candidates)?;
        match self.collision.update(scene, bounds)? {
            TerrainCollisionState::Pending => return Ok(None),
            TerrainCollisionState::Failed => {
                return Err(CharacterCollisionQueryError::Unavailable.into());
            }
            TerrainCollisionState::Ready => {}
        }
        let snapshot = self.collision.snapshot(scene)?;
        let mut providers: Vec<&dyn CharacterCollisionQuery> = vec![snapshot.as_ref()];
        providers.extend_from_slice(additional);
        let query = CompositeCollision::new(providers);
        let before = controls.clone();
        let result =
            controls.spawn_from_clean_eye_candidates(&query, candidates, max_drop, max_candidates);
        if !snapshot.is_current() {
            *controls = before;
            return Ok(None);
        }
        // The legacy spawn method can tentatively update state on a rejected
        // candidate. This wrapper commits only a successful complete search.
        if result.is_err() {
            *controls = before;
        }
        result.map(Some)
    }
}

/// Rebase between simulation frames, before publishing the next render frame.
/// Pass every external controller and independent collider placement. Colliders
/// backed directly by a Scene node already follow that node and must not also
/// appear in `collider_frames`. All validation precedes the first mutation.
pub fn rebase_terrain_world(
    scene: &mut Scene,
    controls: &mut [&mut WalkControls],
    sessions: &mut [&mut TerrainWalkSession],
    collider_frames: &mut [&mut Affine3A],
    base_cells: [i64; 2],
    height_m: f64,
) -> Result<WorldOriginShift, WorldOriginError> {
    let shift = scene.plan_world_rebase(base_cells, height_m)?;
    for session in sessions.iter() {
        session
            .collision
            .validate_world_origin(scene)
            .map_err(|_| WorldOriginError::InvalidFrame)?;
    }
    let staged_controls = controls
        .iter()
        .map(|control| {
            let mut staged = (**control).clone();
            staged
                .rebase_local_frame(shift.delta_m)
                .map_err(|_| WorldOriginError::InvalidFrame)?;
            Ok(staged)
        })
        .collect::<Result<Vec<_>, WorldOriginError>>()?;
    let staged_frames = collider_frames
        .iter()
        .map(|frame| {
            let mut staged = **frame;
            staged.translation -= glam::Vec3A::from(shift.delta_m);
            if !staged.is_finite() {
                return Err(WorldOriginError::InvalidFrame);
            }
            Ok(staged)
        })
        .collect::<Result<Vec<_>, WorldOriginError>>()?;
    let committed = scene.rebase_world(base_cells, height_m)?;
    for (control, staged) in controls.iter_mut().zip(staged_controls) {
        **control = staged;
    }
    for (frame, staged) in collider_frames.iter_mut().zip(staged_frames) {
        **frame = staged;
    }
    for session in sessions {
        session
            .collision
            .set_origin(committed.current.base_cells, committed.current.height_m);
    }
    Ok(committed)
}
