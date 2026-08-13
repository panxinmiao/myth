//! Geometry-independent character-collision query contract.
//!
//! These primitives describe the narrow interface consumed by first-person
//! locomotion. Concrete collision representations, including Gaussian voxel
//! sidecars, implement the trait in their own optional modules.

use std::error::Error;
use std::fmt;

use glam::Vec3;

/// A vertical capsule used by character-collision queries.
///
/// `half_height` is the half-length of the centre segment and does not include
/// the hemispherical `radius`. Query methods validate both fields, so callers
/// may construct this value without a separate fallible builder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerticalCapsule {
    /// Radius of the two hemispheres and cylindrical body.
    pub radius: f32,
    /// Half-length of the vertical centre segment.
    pub half_height: f32,
}

/// A resolvable vertical-capsule overlap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleOverlap {
    /// Translation that separates the capsule from one deepest contact.
    pub translation: Vec3,
    /// Unit direction of `translation`, in the query coordinate frame.
    pub normal: Vec3,
}

/// First contact produced by a vertical-capsule displacement cast.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleCastHit {
    /// Fraction of the requested displacement in the inclusive range `0..=1`.
    pub fraction: f32,
    /// Euclidean distance travelled by the capsule centre.
    pub distance: f32,
    /// Capsule centre at contact, in the query coordinate frame.
    pub center: Vec3,
    /// Unit contact normal pointing from solid space toward the capsule.
    pub normal: Vec3,
}

/// Failure modes which must not be confused with a clean character shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharacterCollisionQueryError {
    /// A query argument was non-finite or described an invalid shape/motion.
    InvalidInput,
    /// A cast began strictly penetrating solid space; recover it before casting.
    InitialOverlap,
    /// The capsule overlaps solid space but no finite in-grid separation exists.
    Unresolvable,
    /// The provider cannot prove complete collision coverage for this query.
    ///
    /// Streamed collision implementations return this while any page required
    /// by the requested shape or sweep is missing, stale, or no longer pinned.
    /// It must never be interpreted as empty space.
    Unavailable,
}

impl fmt::Display for CharacterCollisionQueryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidInput => "invalid character collision query input",
            Self::InitialOverlap => "character collision cast begins in solid space",
            Self::Unresolvable => "character collision overlap cannot be resolved inside the grid",
            Self::Unavailable => "character collision coverage is unavailable for this query",
        })
    }
}

impl Error for CharacterCollisionQueryError {}

/// Collision operations required by an input-independent character controller.
///
/// Overlap queries distinguish a clean shape from invalid or unresolvable
/// input. A cast begins from a clean or merely touching capsule. Resolvable
/// strict initial penetration returns
/// [`CharacterCollisionQueryError::InitialOverlap`], while an overlap with no
/// finite separation remains `Unresolvable`; touching while moving into solid
/// space produces a deterministic hit at fraction zero.
pub trait CharacterCollisionQuery {
    /// Returns one deepest resolvable overlap for a vertical capsule.
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError>;

    /// Casts a vertical capsule through an exact displacement.
    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError>;
}
