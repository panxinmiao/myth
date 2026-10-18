//! Transactional character movement over independently streamed LOD0 terrain.

use glam::{Affine3A, Vec3};
use myth_assets::{
    AssetServer,
    terrain::{TerrainCollisionManager, TerrainCollisionState},
};
use myth_core::NodeHandle;
use myth_resources::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionQuery, CharacterCollisionQueryError,
    CompositeCollision, OrientedCapsule, VerticalCapsule,
};
use myth_scene::{Scene, WorldOriginError, WorldOriginShift};

use crate::{StreamedWalkAdvance, WalkCommand, WalkControls, WalkControlsError};

/// Clean-spawn candidates are accepted or rejected at their authored positions.
/// Ordinary CompositeCollision overlap recovery may query translated positions;
/// those positions are deliberately absent from the finite clean-spawn plan.
struct CleanSpawnProvider<'a>(&'a dyn CharacterCollisionQuery);

impl CharacterCollisionQuery for CleanSpawnProvider<'_> {
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.oriented_capsule_overlap(center, capsule.into())
    }

    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        movement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.oriented_capsule_cast(center, capsule.into(), movement)
    }

    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        match self.0.oriented_capsule_overlap(center, capsule)? {
            Some(_) => Err(CharacterCollisionQueryError::InitialOverlap),
            None => Ok(None),
        }
    }

    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        movement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.0.oriented_capsule_cast(center, capsule, movement)
    }
}

fn spawn_from_clean_providers(
    controls: &mut WalkControls,
    providers: &[&dyn CharacterCollisionQuery],
    candidates: &[Vec3],
    max_drop: f32,
    max_candidates: u32,
) -> Result<Vec3, WalkControlsError> {
    let clean: Vec<_> = providers
        .iter()
        .map(|provider| CleanSpawnProvider(*provider))
        .collect();
    // Keep CompositeCollision's complete-provider availability check and error
    // precedence. InitialOverlap rejects a candidate before its recovery loop;
    // casts retain the existing earliest-hit union across every provider.
    let query = CompositeCollision::new(
        clean
            .iter()
            .map(|provider| provider as &dyn CharacterCollisionQuery)
            .collect(),
    );
    controls.spawn_from_clean_eye_candidates(&query, candidates, max_drop, max_candidates)
}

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
        let before = controls.clone();
        let result =
            spawn_from_clean_providers(controls, &providers, candidates, max_drop, max_candidates);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{WalkControlsConfig, WalkMode};
    use myth_resources::{CharacterCollisionBounds, TriangleMeshCollider};
    use std::cell::Cell;

    struct BoundedTrunk {
        mesh: TriangleMeshCollider,
        bounds: CharacterCollisionBounds,
        outside_queries: Cell<usize>,
        queries: Cell<usize>,
    }

    impl CharacterCollisionQuery for BoundedTrunk {
        fn vertical_capsule_overlap(
            &self,
            center: Vec3,
            capsule: VerticalCapsule,
        ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
            self.oriented_capsule_overlap(center, capsule.into())
        }

        fn vertical_capsule_cast(
            &self,
            center: Vec3,
            capsule: VerticalCapsule,
            movement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            self.oriented_capsule_cast(center, capsule.into(), movement)
        }

        fn oriented_capsule_overlap(
            &self,
            center: Vec3,
            capsule: OrientedCapsule,
        ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
            self.check(center, capsule, Vec3::ZERO)?;
            self.mesh.oriented_capsule_overlap(center, capsule)
        }

        fn oriented_capsule_cast(
            &self,
            center: Vec3,
            capsule: OrientedCapsule,
            movement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            self.check(center, capsule, movement)?;
            self.mesh.oriented_capsule_cast(center, capsule, movement)
        }
    }

    impl BoundedTrunk {
        fn check(
            &self,
            center: Vec3,
            capsule: OrientedCapsule,
            movement: Vec3,
        ) -> Result<(), CharacterCollisionQueryError> {
            self.queries.set(self.queries.get() + 1);
            let actual =
                CharacterCollisionBounds::closed_oriented_capsule_sweep(center, capsule, movement)?;
            if self.bounds.contains(actual) {
                Ok(())
            } else {
                self.outside_queries.set(self.outside_queries.get() + 1);
                Err(CharacterCollisionQueryError::Unavailable)
            }
        }
    }

    #[test]
    fn clean_spawn_rejects_overlapping_trunk_without_escaping_streamed_bounds() {
        let config = WalkControlsConfig {
            capsule: VerticalCapsule {
                radius: 0.25,
                half_height: 0.65,
            },
            eye_height: 1.6,
            ..Default::default()
        };
        let candidates = [Vec3::new(0.55, 3.0, 0.0), Vec3::new(-2.0, 3.0, 0.0)];
        let mut controls =
            WalkControls::try_with_config(candidates[0], candidates[0] + Vec3::NEG_Z, config)
                .unwrap();
        let bounds = controls.streamed_spawn_bounds(&candidates, 4.0, 2).unwrap();
        // An explicit square trunk side, exactly the same triangle collider
        // used by imported bark. The first capsule genuinely contacts it;
        // a positive-X recovery would escape the authored candidate envelope.
        let trunk = BoundedTrunk {
            mesh: TriangleMeshCollider::new(vec![
                [
                    Vec3::new(0.45, 0.0, -0.45),
                    Vec3::new(0.45, 4.0, -0.45),
                    Vec3::new(0.45, 4.0, 0.45),
                ],
                [
                    Vec3::new(0.45, 0.0, -0.45),
                    Vec3::new(0.45, 4.0, 0.45),
                    Vec3::new(0.45, 0.0, 0.45),
                ],
            ])
            .unwrap(),
            bounds,
            outside_queries: Cell::new(0),
            queries: Cell::new(0),
        };
        let floor = TriangleMeshCollider::new(vec![
            [
                Vec3::new(-8.0, 0.0, -8.0),
                Vec3::new(8.0, 0.0, -8.0),
                Vec3::new(8.0, 0.0, 8.0),
            ],
            [
                Vec3::new(-8.0, 0.0, -8.0),
                Vec3::new(8.0, 0.0, 8.0),
                Vec3::new(-8.0, 0.0, 8.0),
            ],
        ])
        .unwrap();
        let providers: [&dyn CharacterCollisionQuery; 2] = [&floor, &trunk];

        // Reproduce the observed old failure using real penetration and the
        // exact controller plan, rather than an always-failing mock provider.
        let recovering_union = CompositeCollision::new(providers.to_vec());
        assert!(matches!(
            controls.spawn_from_clean_eye_candidates(&recovering_union, &candidates, 4.0, 2),
            Err(WalkControlsError::Collision(
                CharacterCollisionQueryError::Unavailable
            ))
        ));
        assert_eq!(trunk.outside_queries.get(), 1);

        trunk.outside_queries.set(0);
        trunk.queries.set(0);
        let eye = spawn_from_clean_providers(&mut controls, &providers, &candidates, 4.0, 2)
            .expect("blocked trunk candidate must be rejected before trying the clean one");
        assert_eq!(eye.x, candidates[1].x);
        assert_eq!(eye.z, candidates[1].z);
        assert_eq!(controls.mode(), WalkMode::Grounded);
        assert_eq!(trunk.outside_queries.get(), 0);
        assert!(
            trunk.queries.get() >= 4,
            "both candidates and the final support must be queried"
        );
    }
}
