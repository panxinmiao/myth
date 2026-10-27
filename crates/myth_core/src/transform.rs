use glam::{Affine3A, EulerRot, Mat3, Mat4, Quat, Vec3};

/// Transform component for scene nodes.
///
/// Encapsulates position, rotation, and scale (TRS) along with
/// cached matrices and dirty-checking logic for efficient updates.
///
/// # Coordinate System
///
/// Uses a right-handed coordinate system:
/// - +X: Right
/// - +Y: Up
/// - +Z: Forward (out of screen)
///
/// # Matrix Updates
///
/// The transform maintains two cached matrices:
/// - `local_matrix`: Transform relative to parent
/// - `world_matrix`: Transform relative to world origin
///
/// These are updated lazily when TRS values change, tracked by
/// dirty checking against previous frame values.
///
/// # Example
///
/// ```rust,ignore
/// let mut transform = Transform::new();
/// transform.position = Vec3::new(1.0, 2.0, 3.0);
/// transform.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
/// transform.scale = Vec3::splat(2.0);
/// ```
#[derive(Debug, Copy, Clone)]
pub struct Transform {
    /// Local position relative to parent.
    pub position: Vec3,
    /// Local rotation as quaternion.
    pub rotation: Quat,
    /// Local scale factor.
    pub scale: Vec3,

    /// Cached local-space matrix. Updated by [`update_local_matrix`](Self::update_local_matrix).
    #[doc(hidden)]
    pub local_matrix: Affine3A,
    /// Cached world-space matrix. Updated by the transform system.
    #[doc(hidden)]
    pub world_matrix: Affine3A,
    /// World matrix from the previous frame (used for motion vectors / TAA).
    #[doc(hidden)]
    pub previous_world_matrix: Affine3A,

    // Dirty checking state
    last_position: Vec3,
    last_rotation: Quat,
    last_scale: Vec3,
    force_update: bool,
    // Post-animation local-space corrections may contain shear. Keep the
    // authored TRS intact so clearing the correction restores the source pose.
    local_affine_override: Option<Affine3A>,
}

impl Transform {
    /// Creates a new transform with identity values.
    #[must_use]
    pub fn new() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,

            local_matrix: Affine3A::IDENTITY,
            world_matrix: Affine3A::IDENTITY,

            previous_world_matrix: Affine3A::IDENTITY,

            last_position: Vec3::ZERO,
            last_rotation: Quat::IDENTITY,
            last_scale: Vec3::ONE,
            force_update: true,
            local_affine_override: None,
        }
    }

    /// Checks and updates the local matrix if TRS values changed.
    ///
    /// Returns `true` if the matrix was updated, `false` otherwise.
    /// This method is called by the transform system during hierarchy traversal.
    pub fn update_local_matrix(&mut self) -> bool {
        let trs_changed = self.position != self.last_position
            || self.rotation != self.last_rotation
            || self.scale != self.last_scale;
        if trs_changed {
            self.local_affine_override = None;
        }
        let changed = trs_changed || self.force_update;

        if changed {
            self.local_matrix = self.local_affine_override.unwrap_or_else(|| {
                Affine3A::from_scale_rotation_translation(self.scale, self.rotation, self.position)
            });

            self.last_position = self.position;
            self.last_rotation = self.rotation;
            self.last_scale = self.scale;
            self.force_update = false;
        }

        changed
    }

    /// Installs or clears an exact local-space correction, preserving authored
    /// TRS. Use a tracked Scene setter for live nodes. A subsequent TRS change
    /// clears this correction automatically; an unchanged pose retains it.
    /// Returns whether the correction changed. Nonfinite matrices are rejected.
    pub fn set_local_affine_override(&mut self, matrix: Option<Affine3A>) -> bool {
        if matrix.is_some_and(|matrix| !matrix.is_finite()) {
            return false;
        }
        let pending_trs = self.position != self.last_position
            || self.rotation != self.last_rotation
            || self.scale != self.last_scale;
        if self.local_affine_override == matrix && !(matrix.is_some() && pending_trs) {
            return false;
        }
        self.local_affine_override = matrix;
        if matrix.is_some() {
            self.last_position = self.position;
            self.last_rotation = self.rotation;
            self.last_scale = self.scale;
        }
        self.force_update = true;
        true
    }

    #[must_use]
    pub fn local_affine_override(&self) -> Option<Affine3A> {
        self.local_affine_override
    }

    /// Sets rotation from Euler angles (XYZ order).
    ///
    /// # Arguments
    ///
    /// * `x` - Rotation around X axis in radians
    /// * `y` - Rotation around Y axis in radians
    /// * `z` - Rotation around Z axis in radians
    pub fn set_rotation_euler(&mut self, x: f32, y: f32, z: f32) {
        self.rotation = Quat::from_euler(EulerRot::XYZ, x, y, z);
    }

    /// Returns the rotation as Euler angles (XYZ order) in radians.
    #[must_use]
    pub fn rotation_euler(&self) -> Vec3 {
        let (x, y, z) = self.rotation.to_euler(EulerRot::XYZ);
        Vec3::new(x, y, z)
    }

    /// Sets rotation from Euler angles with a custom rotation order.
    pub fn set_rotation_euler_with_order(&mut self, x: f32, y: f32, z: f32, order: EulerRot) {
        self.rotation = Quat::from_euler(order, x, y, z);
    }

    /// Returns a reference to the cached local matrix.
    #[inline]
    #[must_use]
    pub fn local_matrix(&self) -> &Affine3A {
        &self.local_matrix
    }

    /// Returns a reference to the cached world matrix.
    #[inline]
    #[must_use]
    pub fn world_matrix(&self) -> &Affine3A {
        &self.world_matrix
    }

    /// Returns the world matrix converted to [`Mat4`].
    #[inline]
    #[must_use]
    pub fn world_matrix_as_mat4(&self) -> Mat4 {
        Mat4::from(self.world_matrix)
    }

    /// Sets the world matrix directly.
    pub fn set_world_matrix(&mut self, mat: Affine3A) {
        self.world_matrix = mat;
    }

    /// Sets position and marks the transform dirty.
    pub fn set_position(&mut self, pos: Vec3) {
        self.position = pos;
        self.mark_dirty();
    }

    /// Directly sets the local matrix (e.g. from glTF or a physics engine).
    /// Decomposes it into TRS and synchronizes state.
    pub fn apply_local_matrix(&mut self, mat: Affine3A) {
        self.local_affine_override = None;
        self.local_matrix = mat;
        let (scale, rotation, translation) = mat.to_scale_rotation_translation();
        self.scale = scale;
        self.rotation = rotation;
        self.position = translation;
        self.last_scale = scale;
        self.last_rotation = rotation;
        self.last_position = translation;
        self.force_update = false;
    }

    /// Applies a local matrix from [`Mat4`].
    pub fn apply_local_matrix_from_mat4(&mut self, mat: Mat4) {
        let affine = Affine3A::from_mat4(mat);
        self.apply_local_matrix(affine);
    }

    /// Orients the transform to face a target point (in parent space).
    pub fn look_at(&mut self, target: Vec3, up: Vec3) {
        let forward = (target - self.position).normalize();
        if forward.cross(up).length_squared() < 1e-4 {
            return;
        }
        let right = forward.cross(up).normalize();
        let new_up = right.cross(forward).normalize();
        let rot_mat = Mat3::from_cols(right, new_up, -forward);
        self.rotation = Quat::from_mat3(&rot_mat);
    }

    /// Marks the transform as dirty, forcing a matrix recompute next frame.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.force_update = true;
    }

    /// Returns the local coordinate axes based on current rotation.
    ///
    /// Returns (right, up, forward) vectors in world space.
    #[must_use]
    pub fn rotation_basis(&self) -> (Vec3, Vec3, Vec3) {
        let right = self.rotation * Vec3::X;
        let up = self.rotation * Vec3::Y;
        let forward = self.rotation * Vec3::Z;
        (right, up, forward)
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod affine_override_tests {
    use super::*;

    #[test]
    fn exact_affine_override_preserves_shear_and_authored_trs_then_yields_to_animation() {
        let mut transform = Transform::new();
        transform.position = Vec3::new(1., 2., 3.);
        transform.update_local_matrix();
        let authored = transform.local_matrix;
        let sheared = Affine3A::from_scale(Vec3::new(2., 3., 1.)) * Affine3A::from_rotation_y(0.7);
        assert!(transform.set_local_affine_override(Some(sheared)));
        assert!(transform.update_local_matrix());
        assert_eq!(transform.local_matrix, sheared);
        assert_eq!(transform.position, Vec3::new(1., 2., 3.));
        assert!(!transform.update_local_matrix());
        assert!(transform.set_local_affine_override(None));
        assert!(transform.update_local_matrix());
        assert_eq!(transform.local_matrix, authored);
        transform.set_local_affine_override(Some(sheared));
        transform.update_local_matrix();
        transform.rotation = Quat::from_rotation_x(0.2);
        assert!(transform.update_local_matrix());
        assert!(transform.local_affine_override().is_none());
        assert_eq!(
            transform.local_matrix,
            Affine3A::from_scale_rotation_translation(
                transform.scale,
                transform.rotation,
                transform.position
            )
        );
        transform.set_local_affine_override(Some(sheared));
        transform.update_local_matrix();
        transform.position += Vec3::X;
        // Reasserting the same constraint after animation must bind to this
        // new source pose even before the transform system has flushed it.
        assert!(transform.set_local_affine_override(Some(sheared)));
        transform.update_local_matrix();
        assert_eq!(transform.local_matrix, sheared);
        transform.set_local_affine_override(None);
        transform.update_local_matrix();
        assert_eq!(
            transform.local_matrix.translation,
            transform.position.into()
        );
    }
}
