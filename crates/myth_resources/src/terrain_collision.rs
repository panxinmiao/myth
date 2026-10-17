//! Authoritative LOD0 terrain surface collision, independent of visual residency.

use crate::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds, CharacterCollisionQuery,
    CharacterCollisionQueryError, OrientedCapsule, TriangleMeshCollider, VerticalCapsule,
};
use glam::{DVec3, Vec3};
use myth_terrain::{TerrainQueryError, TerrainQuerySnapshot};
use std::sync::Arc;

/// A pinned immutable snapshot plus an optional live-allocation validity check.
/// Old snapshots remain readable; a streamed provider can revoke its own query
/// lease on reload, instance/frame changes, cancellation or explicit eviction.
pub struct TerrainCollisionQuery {
    snapshot: Arc<TerrainQuerySnapshot>,
    validity: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
}

impl TerrainCollisionQuery {
    #[must_use]
    pub fn new(snapshot: Arc<TerrainQuerySnapshot>) -> Self {
        Self {
            snapshot,
            validity: None,
        }
    }
    #[must_use]
    pub fn with_validity_guard(mut self, guard: Arc<dyn Fn() -> bool + Send + Sync>) -> Self {
        self.validity = Some(guard);
        self
    }
    #[must_use]
    pub fn snapshot(&self) -> &Arc<TerrainQuerySnapshot> {
        &self.snapshot
    }
    fn available(&self) -> Result<(), CharacterCollisionQueryError> {
        if self.validity.as_ref().is_some_and(|guard| !guard()) {
            Err(CharacterCollisionQueryError::Unavailable)
        } else {
            Ok(())
        }
    }
    fn collider(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        movement: Vec3,
    ) -> Result<TriangleMeshCollider, CharacterCollisionQueryError> {
        self.available()?;
        let bounds =
            CharacterCollisionBounds::closed_oriented_capsule_sweep(center, capsule, movement)?;
        // The complete closed swept AABB is checked before asking for any
        // triangle. A start/end-only lookup could silently cross missing pages.
        let triangles = self
            .snapshot
            .triangles_in_aabb(
                bounds.min().as_dvec3().to_array(),
                bounds.max().as_dvec3().to_array(),
            )
            .map_err(|error| match error {
                TerrainQueryError::InvalidInput => CharacterCollisionQueryError::InvalidInput,
                _ => CharacterCollisionQueryError::Unavailable,
            })?;
        TriangleMeshCollider::from_f64(
            triangles
                .into_iter()
                .map(|triangle| triangle.vertices.map(DVec3::from_array))
                .collect(),
        )
    }
}

impl CharacterCollisionQuery for TerrainCollisionQuery {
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
        let collider = self.collider(center, capsule, Vec3::ZERO)?;
        let result = collider.oriented_capsule_overlap(center, capsule);
        self.available()?;
        result
    }
    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        movement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        let collider = self.collider(center, capsule, movement)?;
        let result = collider.oriented_capsule_cast(center, capsule, movement);
        self.available()?;
        result
    }
}
