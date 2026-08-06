use myth::prelude::Vec3;

/// Maximum distance used by automatic first-frame Gaussian framing.
///
/// This is an example-level guardrail expressed in scene world units. It does
/// not constrain the orbit controller after the initial view has been placed.
pub const MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET: f32 = 55.0;

const MIN_AUTO_FRAME_RADIUS: f32 = 0.1;
const AUTO_FRAME_OFFSET_PER_RADIUS: Vec3 = Vec3::new(0.0, 0.15, 2.8);

/// Returns the legacy bbox-derived camera offset, capped for outlier-heavy scenes.
///
/// The uncapped branch intentionally retains the old component-wise arithmetic
/// so ordinary assets keep their existing first-frame position exactly. The
/// threshold check happens before constructing a potentially overflowing
/// offset, which also keeps very large finite extents well behaved.
pub fn initial_gaussian_camera_offset(scene_radius: f32) -> Vec3 {
    let radius = scene_radius.max(MIN_AUTO_FRAME_RADIUS);
    let max_uncapped_radius =
        MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET / AUTO_FRAME_OFFSET_PER_RADIUS.length();

    if radius <= max_uncapped_radius {
        let legacy_offset = Vec3::new(0.0, radius * 0.15, radius * 2.8);
        if legacy_offset.length_squared()
            <= MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET * MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET
        {
            return legacy_offset;
        }
    }

    AUTO_FRAME_OFFSET_PER_RADIUS.normalize() * MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_offset(radius: f32) -> Vec3 {
        let radius = radius.max(MIN_AUTO_FRAME_RADIUS);
        Vec3::new(0.0, radius * 0.15, radius * 2.8)
    }

    fn assert_near(left: f32, right: f32, tolerance: f32) {
        assert!(
            (left - right).abs() <= tolerance,
            "expected {left} to be within {tolerance} of {right}"
        );
    }

    #[test]
    fn small_scene_preserves_the_legacy_offset_exactly() {
        let radius = 3.25;
        assert_eq!(
            initial_gaussian_camera_offset(radius),
            legacy_offset(radius)
        );
    }

    #[test]
    fn degenerate_radius_keeps_the_legacy_floor() {
        let expected = legacy_offset(0.0);
        assert_eq!(initial_gaussian_camera_offset(0.0), expected);
        assert_eq!(initial_gaussian_camera_offset(-42.0), expected);
        assert_eq!(initial_gaussian_camera_offset(f32::NAN), expected);
    }

    #[test]
    fn large_scene_is_capped_without_changing_direction() {
        let offset = initial_gaussian_camera_offset(100.0);
        let legacy_direction = legacy_offset(1.0).normalize();

        assert_near(offset.length(), MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET, 1.0e-5);
        assert_near(offset.normalize().dot(legacy_direction), 1.0, 1.0e-6);
    }

    #[test]
    fn threshold_keeps_the_distance_bounded_and_continuous() {
        let threshold = MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET / AUTO_FRAME_OFFSET_PER_RADIUS.length();
        let just_inside = threshold * 0.999;
        assert_eq!(
            initial_gaussian_camera_offset(just_inside),
            legacy_offset(just_inside)
        );

        let at_threshold = initial_gaussian_camera_offset(threshold);
        assert!(at_threshold.is_finite());
        assert_near(
            at_threshold.length(),
            MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET,
            1.0e-5,
        );
    }

    #[test]
    fn largest_finite_radius_cannot_overflow_the_result() {
        let offset = initial_gaussian_camera_offset(f32::MAX);
        assert!(offset.is_finite());
        assert_near(offset.length(), MAX_INITIAL_GAUSSIAN_CAMERA_OFFSET, 1.0e-5);
    }
}
