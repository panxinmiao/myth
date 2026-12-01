//! Explicit composition of collision providers with conservative availability.

use std::cmp::Ordering;

use crate::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionQuery, CharacterCollisionQueryError,
    OrientedCapsule, VerticalCapsule,
};
use glam::Vec3;

type QueryError = CharacterCollisionQueryError;

/// Finite recovery bounds for contacts spanning several independently authored
/// providers. Exhaustion is `Unresolvable`, never a partially recovered shape.
#[derive(Debug, Clone, Copy)]
pub struct CollisionRecoveryLimits {
    pub max_iterations: usize,
    pub max_distance: f32,
}

impl Default for CollisionRecoveryLimits {
    fn default() -> Self {
        Self {
            max_iterations: 24,
            max_distance: 10.0,
        }
    }
}

/// All providers are explicitly registered in the same coordinate frame.
/// An unavailable provider makes the whole query unavailable even when another
/// provider reports an earlier hit or empty space.
pub struct CompositeCollision<'a> {
    providers: Vec<&'a dyn CharacterCollisionQuery>,
    recovery: CollisionRecoveryLimits,
}

impl<'a> CompositeCollision<'a> {
    #[must_use]
    pub fn new(providers: Vec<&'a dyn CharacterCollisionQuery>) -> Self {
        Self {
            providers,
            recovery: CollisionRecoveryLimits::default(),
        }
    }

    pub fn with_recovery_limits(
        mut self,
        limits: CollisionRecoveryLimits,
    ) -> Result<Self, QueryError> {
        if limits.max_iterations == 0
            || limits.max_iterations > 1024
            || !limits.max_distance.is_finite()
            || limits.max_distance <= 0.0
        {
            return Err(QueryError::InvalidInput);
        }
        self.recovery = limits;
        Ok(self)
    }
}

fn error_priority(error: QueryError) -> u8 {
    match error {
        QueryError::Unavailable => 4,
        QueryError::InvalidInput => 3,
        QueryError::Unresolvable => 2,
        QueryError::InitialOverlap => 1,
    }
}

fn retain_error(error: &mut Option<QueryError>, next: QueryError) {
    if error.is_none_or(|old| error_priority(next) > error_priority(old)) {
        *error = Some(next);
    }
}

impl CharacterCollisionQuery for CompositeCollision<'_> {
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, QueryError> {
        self.oriented_capsule_overlap(center, capsule.into())
    }
    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, QueryError> {
        self.oriented_capsule_cast(center, capsule.into(), displacement)
    }
    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, QueryError> {
        capsule.validate(center, None)?;
        let mut current = center;
        let mut visited = Vec::with_capacity(self.recovery.max_iterations + 1);
        visited.push(center);
        for iteration in 0..=self.recovery.max_iterations {
            let mut deepest: Option<CapsuleOverlap> = None;
            let mut error = None;
            // Always check every provider. A previous contact cannot hide a
            // later provider's missing page, including during recovery.
            for provider in &self.providers {
                match provider.oriented_capsule_overlap(current, capsule) {
                    Ok(Some(contact)) => {
                        if !contact.translation.is_finite()
                            || contact.translation.length_squared() == 0.0
                        {
                            retain_error(&mut error, QueryError::Unresolvable);
                        } else if deepest.is_none_or(|old| {
                            contact.translation.length_squared() > old.translation.length_squared()
                        }) {
                            deepest = Some(contact);
                        }
                    }
                    Ok(None) => {}
                    Err(next) => retain_error(&mut error, next),
                }
            }
            if let Some(error) = error {
                return Err(error);
            }
            let Some(contact) = deepest else {
                let translation = current - center;
                return Ok(
                    (translation.length_squared() > 0.0).then(|| CapsuleOverlap {
                        translation,
                        normal: translation.normalize(),
                    }),
                );
            };
            if iteration == self.recovery.max_iterations {
                return Err(QueryError::Unresolvable);
            }
            let next = current + contact.translation;
            if !next.is_finite()
                || (next - center).length() > self.recovery.max_distance
                || visited
                    .iter()
                    .any(|previous| next.abs_diff_eq(*previous, 1.0e-6))
            {
                return Err(QueryError::Unresolvable);
            }
            current = next;
            visited.push(current);
        }
        unreachable!("bounded recovery either resolves or returns its limit")
    }
    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, QueryError> {
        capsule.validate(center, Some(displacement))?;
        let mut earliest: Option<CapsuleCastHit> = None;
        let mut error = None;
        for provider in &self.providers {
            match provider.oriented_capsule_cast(center, capsule, displacement) {
                Ok(Some(hit)) => {
                    if !hit.fraction.is_finite()
                        || !(0.0..=1.0).contains(&hit.fraction)
                        || !hit.normal.is_finite()
                    {
                        retain_error(&mut error, QueryError::InvalidInput);
                    } else if earliest.is_none_or(|old| {
                        match hit.fraction.partial_cmp(&old.fraction) {
                            Some(Ordering::Less) => true,
                            Some(Ordering::Equal) => {
                                displacement.dot(hit.normal) < displacement.dot(old.normal)
                            }
                            _ => false,
                        }
                    }) {
                        earliest = Some(hit);
                    }
                }
                Ok(None) => {}
                Err(next) => retain_error(&mut error, next),
            }
        }
        if let Some(error) = error {
            return Err(error);
        }
        Ok(earliest)
    }
}
