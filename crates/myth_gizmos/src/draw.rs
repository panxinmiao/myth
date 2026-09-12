use crate::HelperView;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};

/// Global per-view safety ceiling, not a guarantee that every submitted
/// primitive is visible. The renderer never allocates unbounded geometry.
pub const MAX_HELPER_PRIMITIVES: usize = 131_072;

/// Linear RGB and straight alpha. Widths/radii are physical viewport pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HelperPrimitive {
    Line {
        start: Vec3,
        end: Vec3,
        color: Vec4,
        width: f32,
    },
    Point {
        position: Vec3,
        color: Vec4,
        radius: f32,
    },
    /// Double-sided, convex planar face with perimeter-ordered world corners.
    /// Decorative only: gizmos do not derive pointer hit regions from fills.
    Quad { corners: [Vec3; 4], color: Vec4 },
}

/// Depth policy for immediate primitives. Retained helper meshes keep their
/// existing private-surface/overlay policy independently of this setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HelperDepthMode {
    #[default]
    Overlay,
    Surface,
    /// Occlude immediate primitives using opaque scene depth (reverse Z).
    /// Does not write scene depth or affect scene post-processing/history.
    Scene,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HelperBatch {
    pub meshes: Vec<crate::HelperMeshInstance>,
    pub enabled: bool,
    pub depth_mode: HelperDepthMode,
    pub primitives: Vec<HelperPrimitive>,
}

impl Default for HelperBatch {
    fn default() -> Self {
        Self {
            meshes: Vec::new(),
            enabled: true,
            depth_mode: HelperDepthMode::Overlay,
            primitives: Vec::new(),
        }
    }
}

impl HelperBatch {
    pub fn clear(&mut self) {
        self.meshes.clear();
        self.primitives.clear();
    }
    pub fn line(&mut self, start: Vec3, end: Vec3, color: Vec4, width: f32) -> &mut Self {
        if self.primitives.len() < MAX_HELPER_PRIMITIVES {
            self.primitives.push(HelperPrimitive::Line {
                start,
                end,
                color,
                width,
            });
        }
        self
    }
    pub fn point(&mut self, position: Vec3, color: Vec4, radius: f32) -> &mut Self {
        if self.primitives.len() < MAX_HELPER_PRIMITIVES {
            self.primitives.push(HelperPrimitive::Point {
                position,
                color,
                radius,
            });
        }
        self
    }
    pub fn axes(&mut self, transform: Mat4, length: f32, width: f32) -> &mut Self {
        let origin = transform.transform_point3(Vec3::ZERO);
        for (axis, color) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().zip(AXIS_COLORS) {
            self.line(
                origin,
                transform.transform_point3(axis * length),
                color,
                width,
            );
        }
        self
    }
    /// Adds a double-sided fill. Submit translucent faces back-to-front, before
    /// their outlines/handles. Concave, non-planar and degenerate input is ignored.
    pub fn quad(&mut self, corners: [Vec3; 4], color: Vec4) -> &mut Self {
        if self.primitives.len() < MAX_HELPER_PRIMITIVES {
            self.primitives
                .push(HelperPrimitive::Quad { corners, color });
        }
        self
    }
    pub fn wire_box(
        &mut self,
        minimum: Vec3,
        maximum: Vec3,
        transform: Mat4,
        color: Vec4,
        width: f32,
    ) -> &mut Self {
        if !minimum.is_finite() || !maximum.is_finite() || minimum.cmpgt(maximum).any() {
            return self;
        }
        let corners: [Vec3; 8] = std::array::from_fn(|i| {
            transform.transform_point3(Vec3::new(
                if i & 1 == 0 { minimum.x } else { maximum.x },
                if i & 2 == 0 { minimum.y } else { maximum.y },
                if i & 4 == 0 { minimum.z } else { maximum.z },
            ))
        });
        for i in 0..8 {
            for axis in 0..3 {
                if i & (1 << axis) == 0 {
                    self.line(corners[i], corners[i | (1 << axis)], color, width);
                }
            }
        }
        self
    }
    pub fn circle(
        &mut self,
        center: Vec3,
        normal: Vec3,
        radius: f32,
        color: Vec4,
        width: f32,
        segments: usize,
    ) -> &mut Self {
        let Some(normal) = normal.try_normalize() else {
            return self;
        };
        if !radius.is_finite() || radius <= 0.0 {
            return self;
        }
        let basis = if normal.x.abs() < 0.8 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let a = normal.cross(basis).normalize();
        let b = normal.cross(a);
        let segments = segments.clamp(8, 256);
        for i in 0..segments {
            let angle = |j: usize| j as f32 / segments as f32 * std::f32::consts::TAU;
            let point = |r: f32| center + radius * (a * r.cos() + b * r.sin());
            self.line(point(angle(i)), point(angle(i + 1)), color, width);
        }
        self
    }
    /// Finite XZ grid; callers choose its transform, not a global up-axis.
    pub fn grid(
        &mut self,
        transform: Mat4,
        half_cells: u32,
        spacing: f32,
        color: Vec4,
        width: f32,
    ) -> &mut Self {
        if !spacing.is_finite() || spacing <= 0.0 {
            return self;
        }
        let count = i32::try_from(half_cells.min(256)).expect("grid extent is bounded");
        let extent = count as f32 * spacing;
        for i in -count..=count {
            let offset = i as f32 * spacing;
            for (a, b) in [
                (
                    Vec3::new(-extent, 0.0, offset),
                    Vec3::new(extent, 0.0, offset),
                ),
                (
                    Vec3::new(offset, 0.0, -extent),
                    Vec3::new(offset, 0.0, extent),
                ),
            ] {
                self.line(
                    transform.transform_point3(a),
                    transform.transform_point3(b),
                    color,
                    width,
                );
            }
        }
        self
    }
    /// A finite section of another reverse-Z camera frustum. Infinite far
    /// planes use an explicit positive far depth instead of producing NaNs.
    pub fn frustum(
        &mut self,
        camera: HelperView,
        far_depth: f32,
        color: Vec4,
        width: f32,
    ) -> &mut Self {
        if !far_depth.is_finite() || !(0.0..1.0).contains(&far_depth) {
            return self;
        }
        let mut corners = [Vec3::ZERO; 8];
        for (i, corner) in corners.iter_mut().enumerate() {
            let pixel = Vec2::new(
                if i & 1 == 0 { 0.0 } else { camera.viewport.x },
                if i & 2 == 0 { 0.0 } else { camera.viewport.y },
            );
            let Some(point) = camera.unproject(pixel, if i & 4 == 0 { 1.0 } else { far_depth })
            else {
                return self;
            };
            *corner = point;
        }
        for i in 0..8 {
            for axis in 0..3 {
                if i & (1 << axis) == 0 {
                    self.line(corners[i], corners[i | (1 << axis)], color, width);
                }
            }
        }
        self
    }
}

pub const AXIS_COLORS: [Vec4; 3] = [
    Vec4::new(1.0, 0.24, 0.28, 1.0),
    Vec4::new(0.25, 0.85, 0.4, 1.0),
    Vec4::new(0.25, 0.48, 1.0, 1.0),
];
pub const HIGHLIGHT_COLOR: Vec4 = Vec4::new(1.0, 0.75, 0.18, 1.0);

/// Homogeneous clip-space triangle-list vertex. Strokes/points have constant
/// pixel thickness; faces retain W so the GPU clips them across the near plane.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct HelperVertex {
    pub position: [f32; 4],
    pub color: [f32; 4],
}

#[must_use]
pub fn tessellate_helpers(view: &HelperView, batches: &[HelperBatch]) -> Vec<HelperVertex> {
    let mut output = Vec::new();
    tessellate_helpers_into(view, batches, &mut output);
    output
}

/// Retains caller allocation; invalid primitives fail closed individually.
pub fn tessellate_helpers_into(
    view: &HelperView,
    batches: &[HelperBatch],
    output: &mut Vec<HelperVertex>,
) {
    output.clear();
    for primitive in batches
        .iter()
        .filter(|b| b.enabled)
        .flat_map(|b| &b.primitives)
        .take(MAX_HELPER_PRIMITIVES)
    {
        let (corners, color) = match *primitive {
            HelperPrimitive::Quad { corners, color } => {
                if !valid_quad(corners) || !color.is_finite() || color.w <= 0.0 {
                    continue;
                }
                let clip = corners.map(|p| view.view_projection * p.extend(1.0));
                if clip.iter().any(|p| !p.is_finite()) {
                    continue;
                }
                // Conservative homogeneous rejection only. Do not project each
                // corner separately: a visible face may cross the eye/near plane
                // or surround the viewport with all four corners off screen.
                let planes = |p: Vec4| [p.w + p.x, p.w - p.x, p.w + p.y, p.w - p.y, p.z, p.w - p.z];
                let distances = clip.map(planes);
                if distances.iter().flatten().any(|v| !v.is_finite())
                    || (0..6).any(|plane| distances.iter().all(|p| p[plane] < 0.0))
                    || clip.iter().all(|p| p.w <= 0.0)
                {
                    continue;
                }
                let color = color.clamp(Vec4::ZERO, Vec4::ONE).to_array();
                for index in [0, 1, 2, 0, 2, 3] {
                    output.push(HelperVertex {
                        position: clip[index].to_array(),
                        color,
                    });
                }
                continue;
            }
            HelperPrimitive::Line {
                start,
                end,
                color,
                width,
            } => {
                if !width.is_finite() || width <= 0.0 {
                    continue;
                }
                let Some((a, b)) = view.clip_segment_padded(start, end, width.min(256.0) * 0.5)
                else {
                    continue;
                };
                let Some(direction) = (b - a).truncate().try_normalize() else {
                    continue;
                };
                let offset = Vec3::new(-direction.y, direction.x, 0.0) * width.min(256.0) * 0.5;
                ([a - offset, a + offset, b + offset, b - offset], color)
            }
            HelperPrimitive::Point {
                position,
                color,
                radius,
            } => {
                if !radius.is_finite() || radius <= 0.0 {
                    continue;
                }
                let Some(p) = view.project(position) else {
                    continue;
                };
                let r = radius.min(256.0);
                if p.x < -r || p.y < -r || p.x > view.viewport.x + r || p.y > view.viewport.y + r {
                    continue;
                }
                (
                    [
                        p + Vec3::new(-r, -r, 0.0),
                        p + Vec3::new(r, -r, 0.0),
                        p + Vec3::new(r, r, 0.0),
                        p + Vec3::new(-r, r, 0.0),
                    ],
                    color,
                )
            }
        };
        if !color.is_finite() || color.w <= 0.0 {
            continue;
        }
        let color = color.clamp(Vec4::ZERO, Vec4::ONE).to_array();
        for index in [0, 1, 2, 0, 2, 3] {
            output.push(HelperVertex {
                position: view.pixel_to_ndc(corners[index]),
                color,
            });
        }
    }
}

fn valid_quad(corners: [Vec3; 4]) -> bool {
    if corners.iter().any(|p| !p.is_finite()) {
        return false;
    }
    let edges: [Vec3; 4] = std::array::from_fn(|i| corners[(i + 1) % 4] - corners[i]);
    let extent = edges.iter().map(|e| e.length()).fold(0.0_f32, f32::max);
    if !extent.is_finite() || extent <= 0.0 {
        return false;
    }
    // Scale first to avoid area overflow/underflow for valid world-space sizes.
    let edges = edges.map(|e| e / extent);
    let Some(normal) = edges[0].cross(edges[1]).try_normalize() else {
        return false;
    };
    edges
        .iter()
        .all(|e| e.is_finite() && e.dot(normal).abs() <= 1e-5)
        && (0..4).all(|i| edges[i].cross(edges[(i + 1) % 4]).dot(normal) > 0.0)
}
