use glam::Vec3;

/// A three-dimensional ray in world or local space.
///
/// [`Self::new`] rejects non-finite inputs and normalizes `direction`. The
/// public fields keep the type convenient at query boundaries, so callers
/// constructing a ray literal remain responsible for the same invariant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray3 {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray3 {
    /// Creates a ray with a finite origin and unit-length direction.
    #[inline]
    #[must_use]
    pub fn new(origin: Vec3, direction: Vec3) -> Option<Self> {
        if !origin.is_finite() || !direction.is_finite() {
            return None;
        }

        Some(Self {
            origin,
            direction: direction.try_normalize()?,
        })
    }

    /// Returns the point at signed distance `distance` along the ray.
    #[inline]
    #[must_use]
    pub fn at(self, distance: f32) -> Vec3 {
        self.origin + self.direction * distance
    }
}
