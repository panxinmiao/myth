//! Geometry-independent character-collision query contract.
//!
//! These primitives describe the narrow interface consumed by first-person
//! locomotion. Concrete collision representations, including Gaussian voxel
//! sidecars, implement the trait in their own optional modules.

use std::error::Error;
use std::fmt;

use glam::{Affine3A, Vec3};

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

/// A capsule whose centre segment may have any direction in the query frame.
/// `half_axis` points from the centre to either segment endpoint; negating it
/// describes the same shape. The radius remains spherical (uniform scale only).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrientedCapsule {
    pub radius: f32,
    pub half_axis: Vec3,
}

impl From<VerticalCapsule> for OrientedCapsule {
    fn from(value: VerticalCapsule) -> Self {
        Self {
            radius: value.radius,
            half_axis: Vec3::Y * value.half_height,
        }
    }
}

impl OrientedCapsule {
    /// Exact vertical specialization, including a sphere and a reversed axis.
    #[must_use]
    pub fn vertical(self) -> Option<VerticalCapsule> {
        (self.half_axis.x == 0.0 && self.half_axis.z == 0.0).then_some(VerticalCapsule {
            radius: self.radius,
            half_height: self.half_axis.y.abs(),
        })
    }

    pub(crate) fn validate(
        self,
        center: Vec3,
        displacement: Option<Vec3>,
    ) -> Result<Vec3, CharacterCollisionQueryError> {
        if !center.is_finite()
            || !self.radius.is_finite()
            || self.radius <= 0.0
            || !self.half_axis.is_finite()
        {
            return Err(CharacterCollisionQueryError::InvalidInput);
        }
        let precise_extent =
            self.half_axis.as_dvec3().abs() + glam::DVec3::splat(f64::from(self.radius));
        let extent = Vec3::from_array(precise_extent.to_array().map(|value| {
            let rounded = value as f32;
            if f64::from(rounded) < value {
                next_f32(rounded)
            } else {
                rounded
            }
        }));
        if !extent.is_finite() || !(center - extent).is_finite() || !(center + extent).is_finite() {
            return Err(CharacterCollisionQueryError::InvalidInput);
        }
        if let Some(displacement) = displacement {
            let destination = center + displacement;
            if displacement_length(displacement).is_err()
                || !(destination - extent).is_finite()
                || !(destination + extent).is_finite()
            {
                return Err(CharacterCollisionQueryError::InvalidInput);
            }
        }
        Ok(extent)
    }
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

/// A finite, closed axis-aligned bound in a character-query coordinate frame.
///
/// Closed bounds deliberately retain both sides of an exact tile seam. This
/// is the conservative geometry used to plan streamed collision coverage for
/// a query that may touch either neighbouring tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterCollisionBounds {
    min: Vec3,
    max: Vec3,
}

impl CharacterCollisionBounds {
    /// Creates finite closed bounds whose maximum is not below its minimum.
    pub fn new(min: Vec3, max: Vec3) -> Result<Self, CharacterCollisionQueryError> {
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return Err(CharacterCollisionQueryError::InvalidInput);
        }
        Ok(Self { min, max })
    }

    /// Bounds every point touched by a vertical capsule during a displacement.
    pub fn closed_vertical_capsule_sweep(
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Self, CharacterCollisionQueryError> {
        let extent = validate_capsule_query(center, capsule, Some(displacement))?;
        let destination = center + displacement;
        Self::new(
            center.min(destination) - extent,
            center.max(destination) + extent,
        )
    }

    /// Conservative closed bounds for a translated capsule in any orientation.
    pub fn closed_oriented_capsule_sweep(
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Self, CharacterCollisionQueryError> {
        capsule.validate(center, Some(displacement))?;
        let origin = center.as_dvec3();
        let destination = origin + displacement.as_dvec3();
        let extent =
            capsule.half_axis.as_dvec3().abs() + glam::DVec3::splat(f64::from(capsule.radius));
        Self::new(
            (origin.min(destination) - extent)
                .as_vec3()
                .map(previous_f32),
            (origin.max(destination) + extent).as_vec3().map(next_f32),
        )
    }

    /// Returns the component-wise minimum.
    #[must_use]
    pub const fn min(self) -> Vec3 {
        self.min
    }

    /// Returns the component-wise maximum.
    #[must_use]
    pub const fn max(self) -> Vec3 {
        self.max
    }

    /// Returns the smallest closed bounds containing both inputs.
    pub fn union(self, other: Self) -> Result<Self, CharacterCollisionQueryError> {
        Self::new(self.min.min(other.min), self.max.max(other.max))
    }

    /// Expands every closed face by a finite non-negative distance.
    pub fn expanded(self, distance: f32) -> Result<Self, CharacterCollisionQueryError> {
        if !distance.is_finite() || distance < 0.0 {
            return Err(CharacterCollisionQueryError::InvalidInput);
        }
        let expansion = Vec3::splat(distance);
        Self::new(self.min - expansion, self.max + expansion)
    }

    /// Returns whether these bounds contain another closed bound.
    #[must_use]
    pub fn contains(self, other: Self) -> bool {
        self.min.cmple(other.min).all() && self.max.cmpge(other.max).all()
    }
}

/// Why a transform cannot preserve a capsule's spherical cross-section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharacterCollisionTransformError {
    /// The affine transform or its inverse contains a non-finite value.
    NonFinite,
    /// Scale is zero, too small, non-finite, or non-uniform.
    InvalidUniformScale,
    /// Basis axes are not mutually orthogonal.
    Shear,
    /// Reserved for callers which explicitly require a vertical-only mapping.
    TiltedVerticalAxis,
}

impl fmt::Display for CharacterCollisionTransformError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::NonFinite => "collision transform contains non-finite values",
            Self::InvalidUniformScale => {
                "collision transform must use a finite, non-zero uniform scale"
            }
            Self::Shear => "collision transform must not contain shear",
            Self::TiltedVerticalAxis => "collision transform must keep local Y parallel to world Y",
        })
    }
}

impl Error for CharacterCollisionTransformError {}

/// A validated similarity mapping that preserves capsule query geometry.
#[derive(Debug, Clone, Copy)]
pub struct CharacterCollisionTransform {
    local_to_world: Affine3A,
    world_to_local: Affine3A,
    uniform_scale: f32,
}

impl CharacterCollisionTransform {
    /// Validates a local-to-world transform independently of any query object.
    pub fn new(local_to_world: Affine3A) -> Result<Self, CharacterCollisionTransformError> {
        let origin = local_to_world.transform_point3(Vec3::ZERO);
        // Direction vectors must not inherit translation rounding: subtracting
        // two large transformed points can erase a valid rotation or scale.
        let basis = [
            local_to_world.transform_vector3(Vec3::X),
            local_to_world.transform_vector3(Vec3::Y),
            local_to_world.transform_vector3(Vec3::Z),
        ];
        if !origin.is_finite() || basis.iter().any(|axis| !axis.is_finite()) {
            return Err(CharacterCollisionTransformError::NonFinite);
        }

        let scales = [basis[0].length(), basis[1].length(), basis[2].length()];
        let scale = scales[0];
        let tolerance = scale * 1.0e-4;
        if !scale.is_finite()
            || scale <= f32::EPSILON
            || scales
                .iter()
                .any(|axis_scale| !axis_scale.is_finite() || (axis_scale - scale).abs() > tolerance)
        {
            return Err(CharacterCollisionTransformError::InvalidUniformScale);
        }

        let orthogonality_tolerance = scale * scale * 1.0e-4;
        if basis[0].dot(basis[1]).abs() > orthogonality_tolerance
            || basis[0].dot(basis[2]).abs() > orthogonality_tolerance
            || basis[1].dot(basis[2]).abs() > orthogonality_tolerance
        {
            return Err(CharacterCollisionTransformError::Shear);
        }

        let world_to_local = local_to_world.inverse();
        let inverse_origin = world_to_local.transform_point3(Vec3::ZERO);
        let inverse_basis = [
            world_to_local.transform_vector3(Vec3::X),
            world_to_local.transform_vector3(Vec3::Y),
            world_to_local.transform_vector3(Vec3::Z),
        ];
        if !inverse_origin.is_finite() || inverse_basis.iter().any(|axis| !axis.is_finite()) {
            return Err(CharacterCollisionTransformError::NonFinite);
        }

        Ok(Self {
            local_to_world,
            world_to_local,
            uniform_scale: scale,
        })
    }

    /// Returns the validated local-to-world transform.
    #[must_use]
    pub const fn local_to_world(self) -> Affine3A {
        self.local_to_world
    }

    /// Binds an immutable local query to this validated mapping.
    #[must_use]
    pub const fn bind<Q: ?Sized>(self, query: &Q) -> TransformedCollision<'_, Q> {
        TransformedCollision {
            query,
            local_to_world: self.local_to_world,
            world_to_local: self.world_to_local,
            uniform_scale: self.uniform_scale,
        }
    }

    /// Conservatively maps a closed world AABB into local coordinates.
    pub fn closed_world_bounds_to_local(
        self,
        bounds: CharacterCollisionBounds,
    ) -> Result<CharacterCollisionBounds, CharacterCollisionQueryError> {
        let min = bounds.min();
        let max = bounds.max();
        let mut local_min = Vec3::splat(f32::INFINITY);
        let mut local_max = Vec3::splat(f32::NEG_INFINITY);
        for x in [min.x, max.x] {
            for y in [min.y, max.y] {
                for z in [min.z, max.z] {
                    let point = self.world_to_local.transform_point3(Vec3::new(x, y, z));
                    if !point.is_finite() {
                        return Err(CharacterCollisionQueryError::InvalidInput);
                    }
                    local_min = local_min.min(point);
                    local_max = local_max.max(point);
                }
            }
        }
        CharacterCollisionBounds::new(local_min.map(previous_f32), local_max.map(next_f32))
    }
}

/// A collision query explicitly mapped into a scene/world coordinate frame.
///
/// Uniform scale and arbitrary rotation are accepted. World-vertical capsules
/// become oriented capsules in the resource's local frame. Non-uniform scale
/// and shear remain rejected: they do not preserve the spherical radius.
#[derive(Debug, Clone, Copy)]
pub struct TransformedCollision<'a, Q: ?Sized> {
    query: &'a Q,
    local_to_world: Affine3A,
    world_to_local: Affine3A,
    uniform_scale: f32,
}

impl<'a, Q: ?Sized> TransformedCollision<'a, Q> {
    /// Creates a transformed view while preserving sphere/capsule semantics.
    pub fn new(
        query: &'a Q,
        local_to_world: Affine3A,
    ) -> Result<Self, CharacterCollisionTransformError> {
        Ok(CharacterCollisionTransform::new(local_to_world)?.bind(query))
    }

    /// Returns the underlying local-space query.
    #[inline]
    #[must_use]
    pub const fn local_query(&self) -> &'a Q {
        self.query
    }

    /// Returns the local-to-world transform used by this view.
    #[inline]
    #[must_use]
    pub const fn local_to_world(&self) -> Affine3A {
        self.local_to_world
    }

    /// Returns conservative local closed bounds for the exact transformed cast.
    pub fn closed_local_vertical_capsule_sweep(
        &self,
        world_center: Vec3,
        world_capsule: VerticalCapsule,
        world_displacement: Vec3,
    ) -> Result<CharacterCollisionBounds, CharacterCollisionQueryError> {
        let (center, capsule, displacement) =
            self.local_query_parameters(world_center, world_capsule, world_displacement)?;
        CharacterCollisionBounds::closed_oriented_capsule_sweep(center, capsule, displacement)
    }

    #[inline]
    #[must_use]
    #[cfg(feature = "3dgs-voxel")]
    pub(crate) const fn world_to_local(&self) -> Affine3A {
        self.world_to_local
    }

    #[inline]
    #[must_use]
    #[cfg(feature = "3dgs-voxel")]
    pub(crate) const fn uniform_scale(&self) -> f32 {
        self.uniform_scale
    }

    fn local_query_parameters(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<(Vec3, OrientedCapsule, Vec3), CharacterCollisionQueryError> {
        validate_capsule_query(center, capsule, Some(displacement))?;
        Ok((
            self.world_to_local.transform_point3(center),
            OrientedCapsule {
                radius: capsule.radius / self.uniform_scale,
                half_axis: self
                    .world_to_local
                    .transform_vector3(Vec3::Y * capsule.half_height),
            },
            self.world_to_local.transform_vector3(displacement),
        ))
    }
}

/// Collision operations required by an input-independent character controller.
///
/// Overlap queries distinguish a clean shape from invalid or unresolvable
/// input. A cast begins from a clean or merely touching capsule. Resolvable
/// strict initial penetration returns
/// [`CharacterCollisionQueryError::InitialOverlap`], while an overlap with no
/// finite separation remains `Unresolvable`; touching while moving into solid
/// space produces a deterministic hit at fraction zero.
pub trait CharacterCollisionQuery {
    /// Capsule overlap in any local orientation. Vertical-only third-party
    /// providers retain their implementation and explicitly reject other axes.
    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        capsule.validate(center, None)?;
        self.vertical_capsule_overlap(
            center,
            capsule
                .vertical()
                .ok_or(CharacterCollisionQueryError::InvalidInput)?,
        )
    }

    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        capsule.validate(center, Some(displacement))?;
        self.vertical_capsule_cast(
            center,
            capsule
                .vertical()
                .ok_or(CharacterCollisionQueryError::InvalidInput)?,
            displacement,
        )
    }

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

impl<Q> CharacterCollisionQuery for TransformedCollision<'_, Q>
where
    Q: CharacterCollisionQuery + ?Sized,
{
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        validate_capsule_query(center, capsule, None)?;
        self.oriented_capsule_overlap(center, capsule.into())
    }
    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        validate_capsule_query(center, capsule, Some(displacement))?;
        self.oriented_capsule_cast(center, capsule.into(), displacement)
    }

    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        capsule.validate(center, None)?;
        let local_capsule = OrientedCapsule {
            radius: capsule.radius / self.uniform_scale,
            half_axis: self.world_to_local.transform_vector3(capsule.half_axis),
        };
        self.query
            .oriented_capsule_overlap(self.world_to_local.transform_point3(center), local_capsule)
            .and_then(|overlap| {
                overlap
                    .map(|overlap| {
                        let translation =
                            self.local_to_world.transform_vector3(overlap.translation);
                        let normal =
                            stable_normalize(self.local_to_world.transform_vector3(overlap.normal))
                                .ok_or(CharacterCollisionQueryError::Unresolvable)?;
                        Ok(CapsuleOverlap {
                            translation,
                            normal,
                        })
                    })
                    .transpose()
            })
    }

    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        capsule.validate(center, Some(displacement))?;
        let local_center = self.world_to_local.transform_point3(center);
        let local_capsule = OrientedCapsule {
            radius: capsule.radius / self.uniform_scale,
            half_axis: self.world_to_local.transform_vector3(capsule.half_axis),
        };
        let local_displacement = self.world_to_local.transform_vector3(displacement);
        self.query
            .oriented_capsule_cast(local_center, local_capsule, local_displacement)
            .and_then(|hit| {
                hit.map(|hit| {
                    let normal =
                        stable_normalize(self.local_to_world.transform_vector3(hit.normal))
                            .ok_or(CharacterCollisionQueryError::Unresolvable)?;
                    let world_center = center + displacement * hit.fraction;
                    let world_distance = displacement_length(displacement)? * hit.fraction;
                    Ok(CapsuleCastHit {
                        fraction: hit.fraction,
                        distance: world_distance,
                        center: world_center,
                        normal,
                    })
                })
                .transpose()
            })
    }
}

fn validate_capsule_query(
    center: Vec3,
    capsule: VerticalCapsule,
    displacement: Option<Vec3>,
) -> Result<Vec3, CharacterCollisionQueryError> {
    if !center.is_finite()
        || !capsule.radius.is_finite()
        || capsule.radius <= 0.0
        || !capsule.half_height.is_finite()
        || capsule.half_height < 0.0
    {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let vertical_extent = capsule.radius + capsule.half_height;
    if !vertical_extent.is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let extent = Vec3::new(capsule.radius, vertical_extent, capsule.radius);
    if !(center - extent).is_finite() || !(center + extent).is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    if let Some(displacement) = displacement
        && (!displacement.is_finite()
            || !(center + displacement).is_finite()
            || displacement_length(displacement).is_err())
    {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    Ok(extent)
}

fn displacement_length(displacement: Vec3) -> Result<f32, CharacterCollisionQueryError> {
    if !displacement.is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let value = displacement.as_dvec3();
    let length = (value.x * value.x + value.y * value.y + value.z * value.z).sqrt();
    if !length.is_finite() || length > f64::from(f32::MAX) {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    Ok(length as f32)
}

fn stable_normalize(direction: Vec3) -> Option<Vec3> {
    let scale = direction.abs().max_element();
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let scaled = direction / scale;
    let length = scaled.length();
    (length.is_finite() && length > 0.0).then(|| scaled / length)
}

fn previous_f32(value: f32) -> f32 {
    if value.is_nan() || value == f32::NEG_INFINITY {
        return value;
    }
    if value == 0.0 {
        return -f32::from_bits(1);
    }
    if value > 0.0 {
        f32::from_bits(value.to_bits() - 1)
    } else {
        f32::from_bits(value.to_bits() + 1)
    }
}

fn next_f32(value: f32) -> f32 {
    if value.is_nan() || value == f32::INFINITY {
        return value;
    }
    if value == 0.0 {
        return f32::from_bits(1);
    }
    if value > 0.0 {
        f32::from_bits(value.to_bits() + 1)
    } else {
        f32::from_bits(value.to_bits() - 1)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use glam::{Quat, Vec3};

    use super::*;

    #[derive(Default)]
    struct RecordingQuery {
        cast: RefCell<Option<(Vec3, VerticalCapsule, Vec3)>>,
        oriented_cast: RefCell<Option<(Vec3, OrientedCapsule, Vec3)>>,
    }

    impl CharacterCollisionQuery for RecordingQuery {
        fn oriented_capsule_cast(
            &self,
            center: Vec3,
            capsule: OrientedCapsule,
            displacement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            self.oriented_cast
                .replace(Some((center, capsule, displacement)));
            // Keep the existing vertical forwarding/bounds observations intact.
            if let Some(vertical) = capsule.vertical() {
                self.vertical_capsule_cast(center, vertical, displacement)
            } else {
                Ok(None)
            }
        }

        fn vertical_capsule_overlap(
            &self,
            _: Vec3,
            _: VerticalCapsule,
        ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
            Err(CharacterCollisionQueryError::Unavailable)
        }

        fn vertical_capsule_cast(
            &self,
            center: Vec3,
            capsule: VerticalCapsule,
            displacement: Vec3,
        ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
            self.cast.replace(Some((center, capsule, displacement)));
            Ok(None)
        }
    }

    #[test]
    fn transformed_character_query_is_backend_independent_and_bounds_exact_inputs() {
        let query = RecordingQuery::default();
        let local_to_world = Affine3A::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::from_rotation_y(0.7),
            Vec3::new(4.0, -2.0, 7.0),
        );
        let transformed = TransformedCollision::new(&query, local_to_world).unwrap();
        assert_eq!(
            transformed.vertical_capsule_overlap(
                Vec3::ZERO,
                VerticalCapsule {
                    radius: 0.5,
                    half_height: 1.0,
                },
            ),
            Err(CharacterCollisionQueryError::Unavailable)
        );

        let center = Vec3::new(8.0, 4.0, -3.0);
        let capsule = VerticalCapsule {
            radius: 0.6,
            half_height: 1.2,
        };
        let displacement = Vec3::new(2.0, -1.0, 3.0);
        assert_eq!(
            transformed
                .vertical_capsule_cast(center, capsule, displacement)
                .unwrap(),
            None
        );
        let (local_center, local_capsule, local_displacement) =
            query.cast.borrow().expect("recorded transformed cast");
        let bounds = transformed
            .closed_local_vertical_capsule_sweep(center, capsule, displacement)
            .unwrap();
        let extent = Vec3::new(
            local_capsule.radius,
            local_capsule.radius + local_capsule.half_height,
            local_capsule.radius,
        );
        assert!(
            bounds.contains(
                CharacterCollisionBounds::new(
                    local_center.min(local_center + local_displacement) - extent,
                    local_center.max(local_center + local_displacement) + extent,
                )
                .unwrap()
            )
        );

        // These offsets remain exactly representable at this translation.
        // Moving the source must not change the capsule sent to its query.
        let distant_query = RecordingQuery::default();
        let translation = Vec3::splat(16_777_216.0);
        let distant =
            TransformedCollision::new(&distant_query, Affine3A::from_translation(translation))
                .expect("a finite uniform translation preserves collision geometry");
        let distant_capsule = VerticalCapsule {
            radius: 0.5,
            half_height: 1.0,
        };
        assert_eq!(
            distant
                .vertical_capsule_cast(
                    translation + Vec3::new(8.0, 4.0, -8.0),
                    distant_capsule,
                    Vec3::new(2.0, -2.0, 4.0),
                )
                .unwrap(),
            None
        );
        let (distant_center, recorded_capsule, distant_displacement) = distant_query
            .cast
            .borrow()
            .expect("recorded distant translated cast");
        assert_eq!(distant_center, Vec3::new(8.0, 4.0, -8.0));
        assert_eq!(recorded_capsule, distant_capsule);
        assert_eq!(distant_displacement, Vec3::new(2.0, -2.0, 4.0));

        // G11 rotated-scale coverage reaches the backend query, rather than
        // checking only the transform validator's cached scale field.
        let diagonal = std::f32::consts::FRAC_1_SQRT_2;
        for scale in [0.125, 1.0, 3.5] {
            for translation in [Vec3::ZERO, Vec3::splat(16_777_216.0)] {
                let oriented_query = RecordingQuery::default();
                let oriented = TransformedCollision::new(
                    &oriented_query,
                    Affine3A::from_scale_rotation_translation(
                        Vec3::splat(scale),
                        Quat::from_rotation_z(std::f32::consts::FRAC_PI_4),
                        translation,
                    ),
                )
                .expect("finite rotated uniform scales survive large translation");
                assert_eq!(
                    oriented
                        .oriented_capsule_cast(
                            translation + Vec3::new(8.0, 4.0, -8.0),
                            OrientedCapsule {
                                radius: 0.5,
                                half_axis: Vec3::Y
                            },
                            Vec3::new(2.0, -2.0, 4.0),
                        )
                        .unwrap(),
                    None
                );
                let (_, recorded, displacement) = oriented_query
                    .oriented_cast
                    .borrow()
                    .expect("recorded rotated capsule cast");
                // Analytic inverse of +45 degrees about Z, independent of the
                // production affine inverse / transform_vector3 calculation.
                let tolerance = 1.0e-5 / scale;
                assert!((recorded.radius - 0.5 / scale).abs() <= tolerance);
                assert!(
                    recorded
                        .half_axis
                        .abs_diff_eq(Vec3::new(diagonal, diagonal, 0.0) / scale, tolerance)
                );
                assert!(
                    displacement
                        .abs_diff_eq(Vec3::new(0.0, -4.0 * diagonal, 4.0) / scale, tolerance)
                );
            }
        }
    }

    #[test]
    fn transform_accepts_rotation_but_rejects_nonuniform_shear_and_nonfinite_inverse() {
        assert_eq!(
            CharacterCollisionTransform::new(Affine3A::from_scale(Vec3::new(1.0, 2.0, 1.0)))
                .unwrap_err(),
            CharacterCollisionTransformError::InvalidUniformScale
        );
        assert!(CharacterCollisionTransform::new(Affine3A::from_rotation_x(0.01)).is_ok());
        let shear = Affine3A::from_cols(
            Vec3::X.into(),
            Vec3::new(0.5, 0.75_f32.sqrt(), 0.0).into(),
            Vec3::Z.into(),
            Vec3::ZERO.into(),
        );
        assert_eq!(
            CharacterCollisionTransform::new(shear).unwrap_err(),
            CharacterCollisionTransformError::Shear
        );
        assert!(
            CharacterCollisionTransform::new(Affine3A::from_rotation_x(std::f32::consts::PI))
                .is_ok()
        );
        assert!(matches!(
            CharacterCollisionTransform::new(Affine3A::from_scale_rotation_translation(
                Vec3::splat(f32::EPSILON * 2.0),
                Quat::IDENTITY,
                Vec3::splat(f32::MAX),
            ))
            .unwrap_err(),
            CharacterCollisionTransformError::InvalidUniformScale
                | CharacterCollisionTransformError::NonFinite
        ));
        assert_eq!(
            CharacterCollisionTransform::new(Affine3A::from_scale_rotation_translation(
                Vec3::new(1.0, 2.0, 1.0),
                Quat::from_rotation_z(std::f32::consts::FRAC_PI_4),
                Vec3::splat(1_000_000.0),
            ))
            .unwrap_err(),
            CharacterCollisionTransformError::InvalidUniformScale,
        );
    }
}
