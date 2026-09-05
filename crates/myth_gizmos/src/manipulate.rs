use crate::view::segment_distance;
use crate::{AXIS_COLORS, HIGHLIGHT_COLOR, HelperBatch, HelperPrimitive, HelperView};
use glam::{Mat4, Quat, Vec2, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoMode {
    Translate,
    Rotate,
    Scale,
    Bounds,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoSpace {
    World,
    Local,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GizmoHandle {
    Axis(u8),
    Plane(u8),
    Ring(u8),
    UniformScale,
    Face { axis: u8, maximum: bool },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoTransform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}
impl Default for GizmoTransform {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}
impl GizmoTransform {
    #[must_use]
    pub fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
    #[must_use]
    pub fn is_valid(self) -> bool {
        self.translation.is_finite()
            && self.rotation.is_finite()
            && (self.rotation.length_squared() - 1.0).abs() < 1e-3
            && self.scale.is_finite()
            && self.scale.min_element() > 0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoBounds {
    pub minimum: Vec3,
    pub maximum: Vec3,
}
impl GizmoBounds {
    #[must_use]
    pub fn is_valid(self) -> bool {
        self.minimum.is_finite()
            && self.maximum.is_finite()
            && self.minimum.cmplt(self.maximum).all()
    }
    #[must_use]
    pub fn center(self) -> Vec3 {
        self.minimum * 0.5 + self.maximum * 0.5
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoStyle {
    /// Physical pixels per logical point. Both drawing and hits use this.
    pub pixels_per_point: f32,
    pub radius_points: f32,
    pub line_width_points: f32,
    pub hit_radius_points: f32,
    pub translation_snap: f32,
    pub rotation_snap_radians: f32,
    pub scale_snap: f32,
    /// Bounds face alpha for idle, hovered and dragged faces respectively.
    /// Zero disables a fill; outlines and center-handle hit regions are unaffected.
    pub bounds_face_opacity: [f32; 3],
}
impl Default for GizmoStyle {
    fn default() -> Self {
        Self {
            pixels_per_point: 1.0,
            radius_points: 80.0,
            line_width_points: 2.5,
            hit_radius_points: 9.0,
            translation_snap: 0.1,
            rotation_snap_radians: std::f32::consts::PI / 12.0,
            scale_snap: 0.1,
            bounds_face_opacity: [0.04, 0.12, 0.18],
        }
    }
}
impl GizmoStyle {
    fn valid(self) -> bool {
        [
            self.pixels_per_point,
            self.radius_points,
            self.line_width_points,
            self.hit_radius_points,
            self.translation_snap,
            self.rotation_snap_radians,
            self.scale_snap,
        ]
        .into_iter()
        .all(|v| v.is_finite() && v > 0.0)
            && self.pixels_per_point <= 16.0
            && self.radius_points <= 1024.0
            && self.line_width_points <= 16.0
            && self.hit_radius_points <= 64.0
            && self
                .bounds_face_opacity
                .into_iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(&v))
    }
}

/// World-space pivot is explicitly independent of the transform origin.
/// Bounds remain in target-local space, including non-uniform positive scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoConfig {
    pub target_id: u64,
    pub mode: GizmoMode,
    pub space: GizmoSpace,
    pub transform: GizmoTransform,
    pub pivot: Vec3,
    pub bounds: Option<GizmoBounds>,
    pub style: GizmoStyle,
}
impl GizmoConfig {
    #[must_use]
    pub fn is_valid(self) -> bool {
        self.transform.is_valid()
            && self.pivot.is_finite()
            && self.style.valid()
            && self.bounds.is_none_or(GizmoBounds::is_valid)
            && (self.mode != GizmoMode::Bounds || self.bounds.is_some())
    }
    fn axis(self, index: usize) -> Vec3 {
        let basis = [Vec3::X, Vec3::Y, Vec3::Z][index];
        if self.space == GizmoSpace::Local || self.mode == GizmoMode::Bounds {
            self.transform.rotation * basis
        } else {
            basis
        }
    }
}

/// Left-composed rigid + positive uniform-scale delta from the frozen start,
/// never an incremental mutation. The host decides which scene objects follow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoDelta {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: f32,
    pub pivot: Vec3,
    pub bounds: Option<GizmoBounds>,
}
impl GizmoDelta {
    fn identity(config: GizmoConfig) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: 1.0,
            pivot: config.pivot,
            bounds: config.bounds,
        }
    }
    #[must_use]
    pub fn transform_point(self, point: Vec3) -> Vec3 {
        self.pivot + self.translation + self.rotation * (point - self.pivot) * self.scale
    }
    #[must_use]
    pub fn apply_transform(self, original: GizmoTransform) -> GizmoTransform {
        GizmoTransform {
            translation: self.transform_point(original.translation),
            rotation: (self.rotation * original.rotation).normalize(),
            scale: original.scale * self.scale,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoPhase {
    Begin,
    Update,
    Commit,
    Cancel,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoEvent {
    pub target_id: u64,
    pub phase: GizmoPhase,
    pub handle: GizmoHandle,
    pub delta: GizmoDelta,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoConfigError {
    Invalid,
    DragActive,
}

#[derive(Debug, Clone)]
struct Drag {
    view: HelperView,
    handle: GizmoHandle,
    pointer: Vec2,
    pivot: Vec3,
    normal: Vec3,
    start: Vec3,
    delta: GizmoDelta,
    previous_angle: f32,
    accumulated_angle: f32,
}

/// One active manipulator. Does not own platform input or an undo stack.
/// Once `begin` succeeds, consume pointer/camera input until `finish`.
#[derive(Debug, Clone)]
pub struct Gizmo {
    config: GizmoConfig,
    drag: Option<Drag>,
}

impl Gizmo {
    #[must_use]
    pub fn new(config: GizmoConfig) -> Option<Self> {
        config.is_valid().then_some(Self { config, drag: None })
    }
    #[must_use]
    pub const fn config(&self) -> &GizmoConfig {
        &self.config
    }
    pub fn set_config(&mut self, config: GizmoConfig) -> Result<(), GizmoConfigError> {
        if self.drag.is_some() {
            return Err(GizmoConfigError::DragActive);
        }
        if !config.is_valid() {
            return Err(GizmoConfigError::Invalid);
        }
        self.config = config;
        Ok(())
    }
    #[must_use]
    pub const fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }
    #[must_use]
    pub fn active_handle(&self) -> Option<GizmoHandle> {
        self.drag.as_ref().map(|d| d.handle)
    }

    /// Projection and hit regions derive from the same native primitives.
    #[must_use]
    pub fn draw(&self, view: &HelperView, hover: Option<GizmoHandle>) -> HelperBatch {
        let mut batch = HelperBatch::default();
        for (_, mut geometry) in self.geometry(view, self.active_handle().or(hover)) {
            batch.primitives.append(&mut geometry.primitives);
        }
        batch
    }
    #[must_use]
    pub fn hit_test(&self, view: &HelperView, point: Vec2) -> Option<GizmoHandle> {
        if !point.is_finite()
            || point.min_element() < 0.0
            || point.x > view.viewport.x
            || point.y > view.viewport.y
        {
            return None;
        }
        let radius = self.config.style.hit_radius_points * self.config.style.pixels_per_point;
        let mut nearest = None;
        let mut distance = radius;
        for (handle, batch) in self.geometry(view, None) {
            let Some(handle) = handle else {
                continue;
            };
            for primitive in batch.primitives {
                let d = match primitive {
                    HelperPrimitive::Quad { .. } => None,
                    HelperPrimitive::Line {
                        start, end, width, ..
                    } => view
                        .clip_segment_padded(start, end, width.min(256.0) * 0.5)
                        .map(|(a, b)| segment_distance(point, a.truncate(), b.truncate())),
                    HelperPrimitive::Point {
                        position, radius, ..
                    } => view
                        .project(position)
                        .map(|p| (point - p.truncate()).abs().max_element() - radius),
                };
                if let Some(d) = d
                    && d < distance
                {
                    distance = d;
                    nearest = Some(handle);
                }
            }
        }
        nearest
    }
    pub fn begin(&mut self, view: HelperView, point: Vec2) -> Option<GizmoEvent> {
        if self.drag.is_some() {
            return None;
        }
        let handle = self.hit_test(&view, point)?;
        let config = self.config;
        let pivot = match handle {
            GizmoHandle::Face { axis, maximum } => self.face_pivot(axis as usize, maximum),
            _ => config.pivot,
        };
        let ray = view.ray(point)?;
        let normal = match handle {
            GizmoHandle::Ring(axis) | GizmoHandle::Plane(axis) => config.axis(axis as usize),
            GizmoHandle::Axis(axis) | GizmoHandle::Face { axis, .. } => {
                let axis = config.axis(axis as usize);
                axis.cross(ray.direction.cross(axis)).try_normalize()?
            }
            GizmoHandle::UniformScale => ray.direction,
        };
        let start = ray.intersect_plane(pivot, normal)?;
        let delta = GizmoDelta::identity(config);
        self.drag = Some(Drag {
            view,
            handle,
            pointer: point,
            pivot,
            normal,
            start,
            delta,
            previous_angle: 0.0,
            accumulated_angle: 0.0,
        });
        Some(GizmoEvent {
            target_id: config.target_id,
            phase: GizmoPhase::Begin,
            handle,
            delta,
        })
    }
    pub fn update(&mut self, point: Vec2, snap: bool) -> Option<GizmoEvent> {
        if !point.is_finite() {
            return None;
        }
        let config = self.config;
        let drag = self.drag.as_mut()?;
        let mut delta = GizmoDelta::identity(config);
        let quantize = |value: f32, step: f32| {
            if snap {
                (value / step).round() * step
            } else {
                value
            }
        };
        match drag.handle {
            GizmoHandle::UniformScale => {
                let displacement = (point.x - drag.pointer.x) - (point.y - drag.pointer.y);
                delta.scale = quantize(
                    (displacement / (160.0 * config.style.pixels_per_point))
                        .clamp(-6.9, 6.9)
                        .exp(),
                    config.style.scale_snap,
                )
                .clamp(0.001, 1000.0);
            }
            handle => {
                let current = drag
                    .view
                    .ray(point)?
                    .intersect_plane(drag.pivot, drag.normal)?;
                match handle {
                    GizmoHandle::Axis(axis) => {
                        let axis = config.axis(axis as usize);
                        delta.translation = axis
                            * quantize(
                                (current - drag.start).dot(axis),
                                config.style.translation_snap,
                            );
                    }
                    GizmoHandle::Plane(normal) => {
                        for index in 0..3 {
                            if index != normal as usize {
                                let axis = config.axis(index);
                                delta.translation += axis
                                    * quantize(
                                        (current - drag.start).dot(axis),
                                        config.style.translation_snap,
                                    );
                            }
                        }
                    }
                    GizmoHandle::Ring(axis) => {
                        let a = (drag.start - drag.pivot).try_normalize()?;
                        let b = (current - drag.pivot).try_normalize()?;
                        let axis = config.axis(axis as usize);
                        let angle = axis.dot(a.cross(b)).atan2(a.dot(b));
                        let step = angle - drag.previous_angle;
                        drag.accumulated_angle += (step + std::f32::consts::PI)
                            .rem_euclid(std::f32::consts::TAU)
                            - std::f32::consts::PI;
                        drag.previous_angle = angle;
                        delta.rotation = Quat::from_axis_angle(
                            axis,
                            quantize(drag.accumulated_angle, config.style.rotation_snap_radians),
                        );
                    }
                    GizmoHandle::Face { axis, maximum } => {
                        let index = axis as usize;
                        let mut bounds = config.bounds?;
                        let base = if maximum {
                            bounds.maximum[index]
                        } else {
                            bounds.minimum[index]
                        };
                        let value = quantize(
                            base + (current - drag.start).dot(config.axis(index))
                                / config.transform.scale[index],
                            config.style.translation_snap,
                        );
                        let gap = (value.abs() * 1e-6).max(1e-5);
                        if maximum {
                            bounds.maximum[index] = value.max(bounds.minimum[index] + gap);
                        } else {
                            bounds.minimum[index] = value.min(bounds.maximum[index] - gap);
                        }
                        if !bounds.is_valid() {
                            return None;
                        }
                        delta.bounds = Some(bounds);
                    }
                    GizmoHandle::UniformScale => unreachable!(),
                }
            }
        }
        if !delta.translation.is_finite()
            || !delta.rotation.is_finite()
            || !delta.apply_transform(config.transform).is_valid()
            || !delta.transform_point(config.pivot).is_finite()
        {
            return None;
        }
        drag.delta = delta;
        Some(GizmoEvent {
            target_id: config.target_id,
            phase: GizmoPhase::Update,
            handle: drag.handle,
            delta,
        })
    }
    /// Cancel restores identity/original bounds, so the host can restore its
    /// snapshot. After commit, explicitly configure the resulting target.
    pub fn finish(&mut self, commit: bool) -> Option<GizmoEvent> {
        let drag = self.drag.take()?;
        Some(GizmoEvent {
            target_id: self.config.target_id,
            phase: if commit {
                GizmoPhase::Commit
            } else {
                GizmoPhase::Cancel
            },
            handle: drag.handle,
            delta: if commit {
                drag.delta
            } else {
                GizmoDelta::identity(self.config)
            },
        })
    }

    fn display_config(&self) -> GizmoConfig {
        let mut config = self.config;
        if let Some(drag) = &self.drag {
            config.pivot = drag.delta.transform_point(config.pivot);
            config.transform = drag.delta.apply_transform(config.transform);
            config.bounds = drag.delta.bounds;
        }
        config
    }
    fn face_pivot(&self, axis: usize, maximum: bool) -> Vec3 {
        let bounds = self.config.bounds.expect("validated bounds mode");
        let mut point = bounds.center();
        point[axis] = if maximum {
            bounds.maximum[axis]
        } else {
            bounds.minimum[axis]
        };
        self.config.transform.matrix().transform_point3(point)
    }
    fn geometry(
        &self,
        view: &HelperView,
        highlight: Option<GizmoHandle>,
    ) -> Vec<(Option<GizmoHandle>, HelperBatch)> {
        let config = self.display_config();
        let width = config.style.line_width_points * config.style.pixels_per_point;
        let mut output = Vec::new();
        let mut add = |handle: Option<GizmoHandle>, mut batch: HelperBatch| {
            if handle.is_some() && handle == highlight {
                for primitive in &mut batch.primitives {
                    match primitive {
                        HelperPrimitive::Line { color, .. }
                        | HelperPrimitive::Point { color, .. } => *color = HIGHLIGHT_COLOR,
                        HelperPrimitive::Quad { .. } => {}
                    }
                }
            }
            output.push((handle, batch));
        };
        if config.mode == GizmoMode::Bounds {
            let bounds = config.bounds.expect("validated bounds");
            let transform = config.transform.matrix();
            let mut faces = Vec::with_capacity(6);
            for axis in 0..3 {
                for maximum in [false, true] {
                    let corners = [(false, false), (true, false), (true, true), (false, true)].map(
                        |(a, b)| {
                            let mut point = bounds.minimum;
                            point[axis] = if maximum {
                                bounds.maximum[axis]
                            } else {
                                bounds.minimum[axis]
                            };
                            for (index, high) in [((axis + 1) % 3, a), ((axis + 2) % 3, b)] {
                                point[index] = if high {
                                    bounds.maximum[index]
                                } else {
                                    bounds.minimum[index]
                                };
                            }
                            transform.transform_point3(point)
                        },
                    );
                    let handle = GizmoHandle::Face {
                        axis: axis as u8,
                        maximum,
                    };
                    let selected = highlight == Some(handle);
                    let state = if self.active_handle() == Some(handle) {
                        2
                    } else {
                        usize::from(selected)
                    };
                    // A restrained common tint avoids six saturated overlapping
                    // axis colors changing the apparent appearance of the asset.
                    let color = if selected {
                        HIGHLIGHT_COLOR.truncate()
                    } else {
                        Vec3::new(0.9, 0.78, 0.55)
                    }
                    .extend(config.style.bounds_face_opacity[state]);
                    let center = corners.iter().map(|p| *p * 0.25).sum::<Vec3>();
                    let clip = view.view_projection * center.extend(1.0);
                    let depth = if clip.w > 0.0 {
                        clip.z / clip.w
                    } else {
                        f32::NEG_INFINITY
                    };
                    let front = view.plane_faces_viewer(
                        center,
                        config.axis(axis) * if maximum { 1.0 } else { -1.0 },
                    );
                    faces.push((front, depth, corners, color, selected));
                }
            }
            // Every ray through a convex box meets an entry/front face before
            // an exit/back face. Group backs first: center-depth sorting alone
            // is incorrect for elongated boxes. Reverse-Z breaks ties stably.
            faces.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            for (_, _, corners, color, _) in &faces {
                let mut fill = HelperBatch::default();
                fill.quad(*corners, *color);
                add(None, fill);
            }
            let mut wire = HelperBatch::default();
            wire.wire_box(
                bounds.minimum,
                bounds.maximum,
                config.transform.matrix(),
                HIGHLIGHT_COLOR,
                width,
            );
            add(None, wire);
            for (_, _, corners, _, selected) in &faces {
                if *selected {
                    let mut outline = HelperBatch::default();
                    for i in 0..4 {
                        outline.line(
                            corners[i],
                            corners[(i + 1) % 4],
                            HIGHLIGHT_COLOR,
                            width * 1.5,
                        );
                    }
                    add(None, outline);
                }
            }
            for axis in 0..3 {
                for maximum in [false, true] {
                    let mut point = bounds.center();
                    point[axis] = if maximum {
                        bounds.maximum[axis]
                    } else {
                        bounds.minimum[axis]
                    };
                    let pivot = config.transform.matrix().transform_point3(point);
                    let Some(projected) = view.project(pivot) else {
                        continue;
                    };
                    let Some(ray) = view.ray(projected.truncate()) else {
                        continue;
                    };
                    if ray.direction.dot(config.axis(axis)).abs() > 0.985 {
                        continue;
                    }
                    let mut batch = HelperBatch::default();
                    batch.point(pivot, HIGHLIGHT_COLOR, 7.0 * config.style.pixels_per_point);
                    add(
                        Some(GizmoHandle::Face {
                            axis: axis as u8,
                            maximum,
                        }),
                        batch,
                    );
                }
            }
            return output;
        }
        let Some(size) = view.world_units_per_pixel(config.pivot) else {
            return output;
        };
        let radius = size * config.style.radius_points * config.style.pixels_per_point;
        if config.mode == GizmoMode::Scale {
            let Some(center) = view.project(config.pivot) else {
                return output;
            };
            let offset =
                Vec2::new(0.7, -0.7) * config.style.radius_points * config.style.pixels_per_point;
            if let Some(tip) = view.unproject(center.truncate() + offset, center.z) {
                let mut batch = HelperBatch::default();
                batch.line(config.pivot, tip, HIGHLIGHT_COLOR, width).point(
                    tip,
                    HIGHLIGHT_COLOR,
                    7.0 * config.style.pixels_per_point,
                );
                add(Some(GizmoHandle::UniformScale), batch);
            }
            return output;
        }
        for (index, color) in AXIS_COLORS.into_iter().enumerate() {
            let axis = config.axis(index);
            let mut batch = HelperBatch::default();
            if config.mode == GizmoMode::Rotate {
                batch.circle(config.pivot, axis, radius, color, width, 64);
                let face = view
                    .project(config.pivot)
                    .and_then(|p| view.ray(p.truncate()))
                    .map_or(0.0, |ray| ray.direction.dot(axis).abs());
                add(
                    (face >= 0.08).then_some(GizmoHandle::Ring(index as u8)),
                    batch,
                );
            } else {
                let tip = config.pivot + axis * radius;
                let axis_visible = match (view.project(config.pivot), view.project(tip)) {
                    (Some(a), Some(b)) => {
                        a.truncate().distance(b.truncate()) >= 10.0 * config.style.pixels_per_point
                    }
                    _ => true,
                };
                if axis_visible {
                    batch.line(config.pivot, tip, color, width).point(
                        tip,
                        color,
                        4.0 * config.style.pixels_per_point,
                    );
                    add(Some(GizmoHandle::Axis(index as u8)), batch);
                }
                let a = config.axis((index + 1) % 3) * radius;
                let b = config.axis((index + 2) % 3) * radius;
                let center = config.pivot + (a + b) * 0.28;
                let mut plane = HelperBatch::default();
                let corners = [
                    center - a * 0.08 - b * 0.08,
                    center + a * 0.08 - b * 0.08,
                    center + a * 0.08 + b * 0.08,
                    center - a * 0.08 + b * 0.08,
                ];
                for i in 0..4 {
                    plane.line(corners[i], corners[(i + 1) % 4], color, width);
                }
                // A nearly edge-on plane cannot be dragged reliably; it must
                // not steal hits from the useful axis drawn underneath it.
                let facing = view
                    .project(config.pivot)
                    .and_then(|p| view.ray(p.truncate()))
                    .map_or(0.0, |ray| ray.direction.dot(axis).abs());
                add(
                    (facing >= 0.08).then_some(GizmoHandle::Plane(index as u8)),
                    plane,
                );
            }
        }
        output
    }
}
