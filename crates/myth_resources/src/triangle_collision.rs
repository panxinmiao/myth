//! Explicit, immutable triangle collision. Rendering a mesh does not register it here.
//!
//! The capsule is the radius-neighbourhood of a segment. Closest features of
//! a segment and a triangle are finite: segment endpoints/interior crossed
//! with triangle vertices/edges/face. Within a feature pair the closest-point
//! parameters are affine in translation time. Clipping their valid parameter
//! interval and solving the squared-distance quadratic gives continuous
//! contact, including edge and vertex hits, without temporal sampling.

use std::cmp::Ordering;

use glam::{DVec3, Vec3};

use crate::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionQuery, CharacterCollisionQueryError,
    OrientedCapsule, VerticalCapsule,
};

type QueryError = CharacterCollisionQueryError;

/// A deliberately registered, two-sided triangle surface in query coordinates.
/// This is a surface collider, not a closed-volume inside/outside classifier.
#[derive(Debug, Clone)]
pub struct TriangleMeshCollider {
    triangles: Vec<[DVec3; 3]>,
}

impl TriangleMeshCollider {
    /// Copies independently authored collider triangles; visual Mesh assets are
    /// never queried implicitly. Degenerate/non-finite triangles are rejected.
    pub fn new(triangles: Vec<[Vec3; 3]>) -> Result<Self, QueryError> {
        Self::from_f64(
            triangles
                .into_iter()
                .map(|triangle| triangle.map(Vec3::as_dvec3))
                .collect(),
        )
    }

    pub(crate) fn from_f64(triangles: Vec<[DVec3; 3]>) -> Result<Self, QueryError> {
        for [a, b, c] in &triangles {
            let area = (*b - *a).cross(*c - *a).length_squared();
            if !a.is_finite()
                || !b.is_finite()
                || !c.is_finite()
                || !area.is_finite()
                || area == 0.0
            {
                return Err(QueryError::InvalidInput);
            }
        }
        Ok(Self { triangles })
    }

    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
}

impl CharacterCollisionQuery for TriangleMeshCollider {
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
        let mut best: Option<CapsuleOverlap> = None;
        for triangle in &self.triangles {
            if let Some(translation) = penetration(center.as_dvec3(), capsule, *triangle) {
                let translation = translation.as_vec3();
                if !translation.is_finite() || translation.length_squared() == 0.0 {
                    return Err(QueryError::Unresolvable);
                }
                if best.is_none_or(|old| {
                    translation.length_squared() > old.translation.length_squared()
                }) {
                    best = Some(CapsuleOverlap {
                        translation,
                        normal: translation.normalize(),
                    });
                }
            }
        }
        Ok(best)
    }
    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, QueryError> {
        capsule.validate(center, Some(displacement))?;
        if self.oriented_capsule_overlap(center, capsule)?.is_some() {
            return Err(QueryError::InitialOverlap);
        }
        let distance = displacement.as_dvec3().length();
        if distance == 0.0 {
            return Ok(None);
        }
        let mut best: Option<(f64, DVec3)> = None;
        for triangle in &self.triangles {
            for feature in features(
                center.as_dvec3(),
                capsule.half_axis.as_dvec3(),
                displacement.as_dvec3(),
                *triangle,
            ) {
                if let Some(hit) = feature.cast(
                    f64::from(capsule.radius),
                    displacement.as_dvec3(),
                    best.map_or(1.0, |hit| hit.0),
                ) && best.is_none_or(|old| match hit.0.partial_cmp(&old.0) {
                    Some(Ordering::Less) => true,
                    Some(Ordering::Equal) => {
                        hit.1.dot(displacement.as_dvec3()) < old.1.dot(displacement.as_dvec3())
                    }
                    _ => false,
                }) {
                    best = Some(hit);
                }
            }
        }
        Ok(best.map(|(time, normal)| {
            // Round backwards, so a representable contact centre never crosses
            // the exact first contact merely because the trait uses f32.
            let rounded = time as f32;
            let fraction = if f64::from(rounded) > time && rounded > 0.0 {
                f32::from_bits(rounded.to_bits() - 1)
            } else {
                rounded
            };
            CapsuleCastHit {
                fraction,
                distance: (distance * f64::from(fraction)) as f32,
                center: center + displacement * fraction,
                normal: normal.as_vec3().normalize(),
            }
        }))
    }
}

#[derive(Clone, Copy)]
struct Feature {
    delta: DVec3,
    velocity: DVec3,
    start: f64,
    end: f64,
}

impl Feature {
    fn cast(self, radius: f64, movement: DVec3, maximum: f64) -> Option<(f64, DVec3)> {
        let lo = self.start.max(0.0);
        let hi = self.end.min(maximum);
        if lo > hi {
            return None;
        }
        let delta = self.delta + self.velocity * lo;
        let a = self.velocity.length_squared();
        let b = 2.0 * delta.dot(self.velocity);
        let c = delta.length_squared() - radius * radius;
        let contact = |time: f64| {
            let separation = self.delta + self.velocity * time;
            let length = separation.length();
            if length == 0.0 || !length.is_finite() {
                return None;
            }
            let normal = separation / length;
            (movement.dot(normal) < 0.0).then_some((time, normal))
        };
        if c <= 64.0 * f64::EPSILON * radius.max(1.0).powi(2)
            && let Some(hit) = contact(lo)
        {
            return Some(hit);
        }
        if a == 0.0 {
            return None;
        }
        let discriminant = b.mul_add(b, -4.0 * a * c);
        if discriminant < 0.0 {
            return None;
        }
        let q = -0.5 * (b + discriminant.sqrt().copysign(b));
        let mut roots = if q == 0.0 {
            [-b / (2.0 * a); 2]
        } else {
            [q / a, c / q]
        };
        roots.sort_by(f64::total_cmp);
        roots
            .into_iter()
            .filter(|&root| root >= 0.0 && root <= hi - lo)
            .find_map(|root| contact(lo + root))
    }
}

fn penetration(center: DVec3, capsule: OrientedCapsule, triangle: [DVec3; 3]) -> Option<DVec3> {
    let radius = f64::from(capsule.radius);
    let axis = capsule.half_axis.as_dvec3();
    let closest = features(center, axis, DVec3::ZERO, triangle)
        .into_iter()
        .filter(|feature| feature.start <= 0.0 && feature.end >= 0.0)
        .map(|feature| feature.delta)
        .min_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))?;
    let distance = closest.length();
    // Input positions are f32. This contact-scale tolerance prevents a rounded
    // contact point from becoming a strict penetration on the next query.
    let tolerance = radius.max(1.0) * 2.0e-7;
    if distance >= radius - tolerance {
        return None;
    }
    if distance > 1.0e-12 {
        return Some(closest * ((radius - distance + tolerance) / distance));
    }
    let normal = (triangle[1] - triangle[0])
        .cross(triangle[2] - triangle[0])
        .normalize();
    let signed = (center - triangle[0]).dot(normal);
    let extent = radius + axis.dot(normal).abs();
    let positive = extent - signed;
    let negative = extent + signed;
    Some(if positive <= negative {
        normal * (positive + tolerance)
    } else {
        -normal * (negative + tolerance)
    })
}

/// Enumerates every active-set projection. Singular affine feature pairs may
/// be skipped: their minimum also occurs on a lower-dimensional boundary,
/// which is independently included (e.g. a parallel segment over a face).
fn features(center: DVec3, axis: DVec3, movement: DVec3, triangle: [DVec3; 3]) -> Vec<Feature> {
    let [a, b, c] = triangle;
    let tri_features = [
        (a, [DVec3::ZERO; 2], 0),
        (b, [DVec3::ZERO; 2], 0),
        (c, [DVec3::ZERO; 2], 0),
        (a, [b - a, DVec3::ZERO], 1),
        (b, [c - b, DVec3::ZERO], 1),
        (c, [a - c, DVec3::ZERO], 1),
        (a, [b - a, c - a], 2),
    ];
    let mut result = Vec::with_capacity(21);
    for segment_feature in 0..3 {
        let segment_origin = if segment_feature == 1 {
            center + axis
        } else {
            center - axis
        };
        let segment_variables = usize::from(segment_feature == 2);
        for (point, edges, triangle_variables) in tri_features {
            let mut basis = [DVec3::ZERO; 3];
            if segment_variables == 1 {
                basis[0] = axis * 2.0;
            }
            for index in 0..triangle_variables {
                basis[segment_variables + index] = -edges[index];
            }
            let variables = segment_variables + triangle_variables;
            let origin = segment_origin - point;
            let Some((offsets, rates)) = project(origin, movement, &basis, variables) else {
                continue;
            };
            let mut start = f64::NEG_INFINITY;
            let mut end = f64::INFINITY;
            let mut valid = true;
            for variable in 0..variables {
                valid &= clip(offsets[variable], rates[variable], &mut start, &mut end);
                if variable < segment_variables || triangle_variables == 1 {
                    valid &= clip(
                        1.0 - offsets[variable],
                        -rates[variable],
                        &mut start,
                        &mut end,
                    );
                }
            }
            if triangle_variables == 2 {
                valid &= clip(
                    1.0 - offsets[segment_variables] - offsets[segment_variables + 1],
                    -rates[segment_variables] - rates[segment_variables + 1],
                    &mut start,
                    &mut end,
                );
            }
            if !valid {
                continue;
            }
            let mut delta = origin;
            let mut velocity = movement;
            for variable in 0..variables {
                delta += basis[variable] * offsets[variable];
                velocity += basis[variable] * rates[variable];
            }
            result.push(Feature {
                delta,
                velocity,
                start,
                end,
            });
        }
    }
    result
}

// Intersect time with offset + rate*t >= 0.
fn clip(offset: f64, rate: f64, start: &mut f64, end: &mut f64) -> bool {
    if rate == 0.0 {
        return offset >= -1.0e-12;
    }
    let boundary = -offset / rate;
    if rate > 0.0 {
        *start = start.max(boundary);
    } else {
        *end = end.min(boundary);
    }
    *start <= *end
}

fn project(
    origin: DVec3,
    movement: DVec3,
    basis: &[DVec3; 3],
    count: usize,
) -> Option<([f64; 3], [f64; 3])> {
    let mut matrix = [[0.0; 5]; 3];
    for row in 0..count {
        let length = basis[row].length();
        if length == 0.0 {
            return None;
        }
        for column in 0..count {
            matrix[row][column] = basis[row].dot(basis[column]) / length;
        }
        matrix[row][count] = -basis[row].dot(origin) / length;
        matrix[row][count + 1] = -basis[row].dot(movement) / length;
    }
    for column in 0..count {
        let pivot = (column..count).max_by(|a, b| {
            matrix[*a][column]
                .abs()
                .total_cmp(&matrix[*b][column].abs())
        })?;
        if matrix[pivot][column].abs() <= basis[column].length() * 1.0e-12 {
            return None;
        }
        matrix.swap(column, pivot);
        let divisor = matrix[column][column];
        for value in &mut matrix[column][column..count + 2] {
            *value /= divisor;
        }
        let pivot_row = matrix[column];
        for (row_index, row) in matrix[..count].iter_mut().enumerate() {
            if row_index == column {
                continue;
            }
            let factor = row[column];
            for (value, pivot) in row[column..count + 2]
                .iter_mut()
                .zip(&pivot_row[column..count + 2])
            {
                *value -= factor * pivot;
            }
        }
    }
    let mut offsets = [0.0; 3];
    let mut rates = [0.0; 3];
    for index in 0..count {
        offsets[index] = matrix[index][count];
        rates[index] = matrix[index][count + 1];
    }
    Some((offsets, rates))
}
