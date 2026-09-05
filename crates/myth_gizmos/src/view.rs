use glam::{Mat4, Vec2, Vec3, Vec4};

const EPS: f32 = 1.0e-6;

/// Validated, unjittered WebGPU reverse-Z view. Coordinates are relative to
/// the viewport, in physical pixels (not window/CSS coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HelperView {
    pub(crate) view_projection: Mat4,
    pub(crate) viewport: Vec2,
    inverse: Mat4,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HelperRay {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl HelperView {
    /// Matrix and inverse are one immutable snapshot. Reconstruct the view
    /// after a camera/viewport change instead of mutating half of that pair.
    #[must_use]
    pub const fn view_projection(self) -> Mat4 {
        self.view_projection
    }
    #[must_use]
    pub const fn viewport(self) -> Vec2 {
        self.viewport
    }

    #[must_use]
    pub fn new(view_projection: Mat4, viewport: Vec2) -> Option<Self> {
        if !view_projection.is_finite()
            || !viewport.is_finite()
            || viewport.min_element() < 1.0
            || viewport.max_element() > 65_536.0
        {
            return None;
        }
        let inverse = view_projection.inverse();
        inverse.is_finite().then_some(Self {
            view_projection,
            viewport,
            inverse,
        })
    }

    /// Projects a front-facing point. X/Y may lie outside the viewport; callers
    /// must clip line segments rather than discarding both end points.
    #[must_use]
    pub fn project(self, point: Vec3) -> Option<Vec3> {
        let clip = self.view_projection * point.extend(1.0);
        if !clip.is_finite() || clip.w <= EPS || clip.z < 0.0 || clip.z > clip.w {
            return None;
        }
        Some(self.clip_to_pixel(clip))
    }

    #[must_use]
    pub fn unproject(self, pixel: Vec2, depth: f32) -> Option<Vec3> {
        if !pixel.is_finite() || !depth.is_finite() {
            return None;
        }
        let clip = Vec4::new(
            pixel.x / self.viewport.x * 2.0 - 1.0,
            1.0 - pixel.y / self.viewport.y * 2.0,
            depth,
            1.0,
        );
        let world = self.inverse * clip;
        (world.is_finite() && world.w.abs() > EPS).then(|| world.truncate() / world.w)
    }

    #[must_use]
    pub fn ray(self, pixel: Vec2) -> Option<HelperRay> {
        let origin = self.unproject(pixel, 1.0)?;
        let farther = self.unproject(pixel, 0.5)?;
        let direction = (farther - origin).try_normalize()?;
        Some(HelperRay { origin, direction })
    }

    #[must_use]
    pub fn world_units_per_pixel(self, point: Vec3) -> Option<f32> {
        let projected = self.project(point)?;
        let adjacent = self.unproject(projected.truncate() + Vec2::X, projected.z)?;
        let size = adjacent.distance(point);
        (size.is_finite() && size > 0.0).then_some(size)
    }

    /// Homogeneous six-plane clipping plus positive W. Crossing near-plane
    /// segments remain visible, including when the observer is inside a box.
    #[must_use]
    pub fn clip_segment(self, start: Vec3, end: Vec3) -> Option<(Vec3, Vec3)> {
        self.clip_segment_padded(start, end, 0.0)
    }

    /// Retains the part of a thick stroke whose centerline is just outside
    /// the viewport. Near/far clipping is unchanged by screen-space padding.
    #[must_use]
    pub fn clip_segment_padded(
        self,
        start: Vec3,
        end: Vec3,
        padding_px: f32,
    ) -> Option<(Vec3, Vec3)> {
        if !padding_px.is_finite() || padding_px < 0.0 {
            return None;
        }
        let a = self.view_projection * start.extend(1.0);
        let b = self.view_projection * end.extend(1.0);
        if !a.is_finite() || !b.is_finite() || !(b - a).is_finite() {
            return None;
        }
        let padding = Vec2::ONE + 2.0 * padding_px.min(256.0) / self.viewport;
        let planes = |v: Vec4| {
            [
                v.w * padding.x + v.x,
                v.w * padding.x - v.x,
                v.w * padding.y + v.y,
                v.w * padding.y - v.y,
                v.z,
                v.w - v.z,
                v.w - EPS,
            ]
        };
        let mut low = 0.0_f32;
        let mut high = 1.0_f32;
        for (fa, fb) in planes(a).into_iter().zip(planes(b)) {
            if !fa.is_finite() || !fb.is_finite() || !(fa - fb).is_finite() {
                return None;
            }
            if fa < 0.0 && fb < 0.0 {
                return None;
            }
            if fa < 0.0 {
                low = low.max(fa / (fa - fb));
            }
            if fb < 0.0 {
                high = high.min(fa / (fa - fb));
            }
        }
        if low > high {
            return None;
        }
        Some((
            self.clip_to_pixel(a.lerp(b, low)),
            self.clip_to_pixel(a.lerp(b, high)),
        ))
    }

    pub(crate) fn pixel_to_ndc(self, pixel: Vec3) -> [f32; 4] {
        [
            pixel.x / self.viewport.x * 2.0 - 1.0,
            1.0 - pixel.y / self.viewport.y * 2.0,
            pixel.z.clamp(0.0, 1.0),
            1.0,
        ]
    }

    /// The inverse reverse-Z depth axis is the projective eye: a position for
    /// perspective and a direction towards the viewer for orthographic views.
    /// Unlike projected-center depth, this also classifies faces crossing the eye.
    pub(crate) fn plane_faces_viewer(self, point: Vec3, outward_normal: Vec3) -> bool {
        let eye = self.inverse * Vec4::Z;
        outward_normal.dot(eye.truncate() - point * eye.w) > 0.0
    }

    fn clip_to_pixel(self, clip: Vec4) -> Vec3 {
        let ndc = clip.truncate() / clip.w;
        Vec3::new(
            (ndc.x + 1.0) * self.viewport.x * 0.5,
            (1.0 - ndc.y) * self.viewport.y * 0.5,
            ndc.z,
        )
    }
}

impl HelperRay {
    #[must_use]
    pub fn intersect_plane(self, point: Vec3, normal: Vec3) -> Option<Vec3> {
        let denominator = self.direction.dot(normal);
        if denominator.abs() < EPS {
            return None;
        }
        let distance = (point - self.origin).dot(normal) / denominator;
        (distance.is_finite() && distance >= 0.0).then(|| self.origin + self.direction * distance)
    }
}

pub(crate) fn segment_distance(point: Vec2, a: Vec2, b: Vec2) -> f32 {
    let direction = b - a;
    let t = ((point - a).dot(direction) / direction.length_squared().max(EPS)).clamp(0.0, 1.0);
    point.distance(a + direction * t)
}
