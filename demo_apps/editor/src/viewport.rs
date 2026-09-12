//! Editor-owned camera and native manipulation. No authored camera is modified.
//!
//! The scene still renders to the full window. A clip-space transform maps a
//! camera with the center panel's aspect into that panel; opaque egui panels
//! cover the surrounding pixels. Picking and helpers use that same full-window
//! projection, so changing a panel's size does not stretch or offset the view.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use egui::{Context, PointerButton, Rect};
use glam::{Affine3A, Mat4, Quat, Vec2, Vec3, Vec4};
use myth::gizmos::{
    Gizmo, GizmoConfig, GizmoMode, GizmoPhase, GizmoSpace, GizmoStyle, GizmoTransform, HelperBatch,
    HelperView,
};
use myth::prelude::{Camera, NodeHandle, SceneRaycastOptions, Transform};
use myth::resources::{AntiAliasingMode, BoundingBox, Ray3};
use myth::scene::{Frustum, RenderCamera};
use myth::scene_io::{LoadedScene, NodeId, SceneDocument, TransformDocument};

/// One gesture produces Begin, zero or more Update events, then Commit/Cancel.
/// Only Commit should create an undo entry. Cancel has already restored runtime.
#[derive(Debug, Clone)]
pub struct TransformEdit {
    pub node: NodeId,
    pub before: TransformDocument,
    pub after: TransformDocument,
    pub phase: GizmoPhase,
}

#[derive(Default)]
pub struct ViewportOutput {
    /// Outer None means no selection event; Some(None) clears selection.
    pub selection: Option<Option<NodeId>>,
    pub transform: Option<TransformEdit>,
    pub status: Option<String>,
}

struct Drag {
    node: NodeId,
    handle: NodeHandle,
    scene_id: u32,
    before: TransformDocument,
    after: TransformDocument,
    world_start: GizmoTransform,
    parent_inverse: Mat4,
    view: HelperView,
}

#[derive(Clone, Copy)]
enum Navigation {
    Orbit,
    Pan(PointerButton),
}

pub struct Viewport {
    camera: Camera,
    pose: Transform,
    target: Vec3,
    distance: f32,
    yaw: f32,
    pitch: f32,
    render_snapshot: Option<RenderCamera>,
    view: Option<HelperView>,
    gizmo: Option<Gizmo>,
    drag: Option<Drag>,
    navigation: Option<Navigation>,
}

impl Default for Viewport {
    fn default() -> Self {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.05);
        // Jitter is deliberately disabled for the first editor viewport.
        camera.set_aa_mode(AntiAliasingMode::None);
        Self {
            camera,
            pose: Transform::new(),
            target: Vec3::new(0.0, 0.5, 0.0),
            distance: 8.0,
            yaw: 0.6,
            pitch: 0.35,
            render_snapshot: None,
            view: None,
            gizmo: None,
            drag: None,
            navigation: None,
        }
    }
}

impl Viewport {
    pub fn render_camera(&mut self) -> Option<RenderCamera> {
        self.render_snapshot.take()
    }

    #[must_use]
    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// `bounds` is in world space. Orientation stays at the user's current view.
    pub fn frame_bounds(&mut self, bounds: &BoundingBox) {
        if bounds.is_finite() && bounds.min.cmple(bounds.max).all() {
            self.target = bounds.center();
            let radius = bounds.size().length() * 0.5;
            self.distance = (radius / (self.camera.fov() * 0.5).sin() * 1.3).clamp(0.2, 1.0e7);
        }
    }

    pub fn cancel(&mut self, loaded: &mut LoadedScene) -> Option<TransformEdit> {
        if let Some(gizmo) = &mut self.gizmo {
            let _ = gizmo.finish(false);
        }
        self.navigation = None;
        let drag = self.drag.take()?;
        if loaded.scene.id() == drag.scene_id {
            apply_local(loaded, drag.handle, &drag.before);
        }
        Some(TransformEdit {
            node: drag.node,
            before: drag.before.clone(),
            after: drag.before,
            phase: GizmoPhase::Cancel,
        })
    }

    /// Call once after egui layout, outside its potentially repeated run closure.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        loaded: &mut LoadedScene,
        selected: Option<&str>,
        document: &SceneDocument,
        ctx: &Context,
        rect: Rect,
        physical_size: [u32; 2],
        pixels_per_point: f32,
        mode: GizmoMode,
        space: GizmoSpace,
        interactive: bool,
    ) -> ViewportOutput {
        let mut output = ViewportOutput::default();
        let input = ctx.input(|input| {
            (
                input.pointer.clone(),
                input.modifiers,
                input.smooth_scroll_delta.y,
                input.focused,
                input.key_pressed(egui::Key::Escape),
            )
        });
        let (pointer, modifiers, scroll, focused, escape) = input;
        let position = pointer.latest_pos();
        let inside = position.is_some_and(|point| rect.contains(point));
        let pixel = position.map(|point| Vec2::new(point.x, point.y) * pixels_per_point);
        let primary_down = pointer.button_down(PointerButton::Primary);
        let primary_pressed = pointer.button_pressed(PointerButton::Primary);
        let primary_released = pointer.button_released(PointerButton::Primary);

        self.refresh_camera(rect, physical_size, pixels_per_point);
        let invalid_drag = self.drag.as_ref().is_some_and(|drag| {
            selected != Some(drag.node.as_str())
                || drag.scene_id != loaded.scene.id()
                || Some(drag.view) != self.view
        });
        if !interactive
            || !focused
            || escape
            || invalid_drag
            || (self.drag.is_some() && position.is_none())
        {
            output.transform = self.cancel(loaded);
            self.draw_helpers(loaded, selected, pixel, pixels_per_point, mode, space);
            return output;
        }
        if self.view.is_none() {
            output.transform = self.cancel(loaded);
            loaded.scene.clear_helper_batches();
            return output;
        }
        loaded.scene.update_matrix_world();

        if self.drag.is_some() {
            if let Some(point) = pixel {
                let event = self
                    .gizmo
                    .as_mut()
                    .and_then(|gizmo| gizmo.update(point, modifiers.shift));
                if let Some(event) = event {
                    let drag = self.drag.as_mut().expect("active gesture");
                    let desired_world = event.delta.apply_transform(drag.world_start).matrix();
                    if let Some(after) = local_from_world(drag.parent_inverse, desired_world) {
                        apply_local(loaded, drag.handle, &after);
                        drag.after = after;
                        output.transform = Some(drag.edit(GizmoPhase::Update));
                    } else {
                        output.status = Some("This transform would introduce shear or a singular scale; the gesture was cancelled.".into());
                        output.transform = self.cancel(loaded);
                    }
                }
            }
            if self.drag.is_some() && primary_released {
                if let Some(gizmo) = &mut self.gizmo {
                    let _ = gizmo.finish(true);
                }
                let drag = self.drag.take().expect("active gesture");
                output.transform = Some(drag.edit(GizmoPhase::Commit));
            } else if self.drag.is_some() && !primary_down {
                // Focus/capture discontinuities must never leave a half gesture.
                output.transform = self.cancel(loaded);
            }
        } else {
            self.navigate(&pointer, modifiers.alt, scroll, inside, rect.height());
            self.refresh_camera(rect, physical_size, pixels_per_point);
            self.configure_gizmo(loaded, selected, pixels_per_point, mode, space);
            if inside
                && primary_pressed
                && !modifiers.alt
                && self.navigation.is_none()
                && let (Some(point), Some(view)) = (pixel, self.view)
            {
                let began = self
                    .gizmo
                    .as_mut()
                    .and_then(|gizmo| gizmo.begin(view, point));
                if began.is_some() {
                    if let Some(drag) = Self::begin_drag(loaded, selected, document, view) {
                        output.transform = Some(drag.edit(GizmoPhase::Begin));
                        self.drag = Some(drag);
                    } else {
                        if let Some(gizmo) = &mut self.gizmo {
                            let _ = gizmo.finish(false);
                        }
                        output.status = Some("The selected transform cannot be manipulated without losing its authored TRS.".into());
                    }
                } else if let Some(ray) = view
                    .ray(point)
                    .and_then(|ray| Ray3::new(ray.origin, ray.direction))
                {
                    let mut options = SceneRaycastOptions::default();
                    options.allow_bounds = true;
                    let hit = loaded.scene.raycast(ray, &loaded.assets, options);
                    output.selection = Some(hit.hit.and_then(|hit| {
                        loaded
                            .bindings
                            .nodes
                            .iter()
                            .find_map(|(id, &handle)| (handle == hit.node).then(|| id.clone()))
                    }));
                    if !hit.limitations.is_empty() {
                        output.status = Some("Selection used CPU geometry; deformed meshes may use approximate bounds.".into());
                    }
                }
            }
        }
        self.draw_helpers(loaded, selected, pixel, pixels_per_point, mode, space);
        output
    }

    fn refresh_camera(&mut self, rect: Rect, size: [u32; 2], ppp: f32) {
        self.view = None;
        self.render_snapshot = None;
        let Some(mapping) = panel_clip_transform(rect, size, ppp) else {
            return;
        };
        let direction = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        );
        self.pose.position = self.target + direction * self.distance;
        self.pose.look_at(self.target, Vec3::Y);
        self.camera
            .set_viewport_size(rect.width() * ppp, rect.height() * ppp);
        self.camera
            .update_view_projection(&Affine3A::from_scale_rotation_translation(
                Vec3::ONE,
                self.pose.rotation,
                self.pose.position,
            ));
        let mut snapshot = self.camera.extract_render_camera();
        snapshot.projection_matrix = mapping * snapshot.projection_matrix;
        snapshot.unjittered_projection = mapping * snapshot.unjittered_projection;
        snapshot.view_projection_matrix = snapshot.projection_matrix * snapshot.view_matrix;
        snapshot.frustum = Frustum::from_matrix(snapshot.view_projection_matrix);
        self.view = HelperView::new(
            snapshot.view_projection_matrix,
            Vec2::new(size[0] as f32, size[1] as f32),
        );
        self.render_snapshot = Some(snapshot);
    }

    fn navigate(
        &mut self,
        pointer: &egui::PointerState,
        alt: bool,
        scroll: f32,
        inside: bool,
        height: f32,
    ) {
        if inside && self.navigation.is_none() {
            if alt && pointer.button_pressed(PointerButton::Primary) {
                self.navigation = Some(Navigation::Orbit);
            } else if pointer.button_pressed(PointerButton::Middle) {
                self.navigation = Some(Navigation::Pan(PointerButton::Middle));
            } else if pointer.button_pressed(PointerButton::Secondary) {
                self.navigation = Some(Navigation::Pan(PointerButton::Secondary));
            }
        }
        let delta = pointer.delta();
        match self.navigation {
            Some(Navigation::Orbit) if pointer.button_down(PointerButton::Primary) => {
                self.yaw -= delta.x * 0.008;
                self.pitch = (self.pitch + delta.y * 0.008).clamp(-1.54, 1.54);
            }
            Some(Navigation::Pan(button)) if pointer.button_down(button) => {
                let units = 2.0 * self.distance * (self.camera.fov() * 0.5).tan() / height.max(1.0);
                self.target += self.pose.rotation * Vec3::new(-delta.x, delta.y, 0.0) * units;
            }
            Some(_) => self.navigation = None,
            None => {}
        }
        if inside && scroll.is_finite() {
            self.distance =
                (self.distance * (-scroll * 0.003).clamp(-2.0, 2.0).exp()).clamp(0.05, 1.0e7);
        }
    }

    fn configure_gizmo(
        &mut self,
        loaded: &LoadedScene,
        selected: Option<&str>,
        ppp: f32,
        mode: GizmoMode,
        space: GizmoSpace,
    ) {
        if self.drag.is_some() {
            return;
        }
        self.gizmo = selected.and_then(|id| {
            let handle = loaded.node(id)?;
            let transform =
                strict_gizmo_transform(Mat4::from(loaded.scene.world_transform(handle)?))?;
            let mut hash = DefaultHasher::new();
            id.hash(&mut hash);
            Gizmo::new(GizmoConfig {
                target_id: hash.finish(),
                mode,
                space,
                transform,
                pivot: transform.translation,
                bounds: None,
                style: GizmoStyle {
                    pixels_per_point: ppp,
                    ..Default::default()
                },
            })
        });
    }

    fn begin_drag(
        loaded: &LoadedScene,
        selected: Option<&str>,
        document: &SceneDocument,
        view: HelperView,
    ) -> Option<Drag> {
        let id = selected?;
        let handle = loaded.node(id)?;
        let node = loaded.scene.node(handle)?;
        let before = document
            .nodes
            .iter()
            .find(|node| node.id == id)?
            .transform
            .clone();
        let world_start = strict_gizmo_transform(Mat4::from(node.transform.world_matrix))?;
        let parent = node
            .parent()
            .and_then(|parent| loaded.scene.world_transform(parent))
            .map_or(Mat4::IDENTITY, Mat4::from);
        let determinant = parent.determinant();
        if !determinant.is_finite() || determinant.abs() < 1.0e-9 {
            return None;
        }
        Some(Drag {
            node: id.into(),
            handle,
            scene_id: loaded.scene.id(),
            after: before.clone(),
            before,
            world_start,
            parent_inverse: parent.inverse(),
            view,
        })
    }

    fn draw_helpers(
        &mut self,
        loaded: &mut LoadedScene,
        selected: Option<&str>,
        pixel: Option<Vec2>,
        ppp: f32,
        mode: GizmoMode,
        space: GizmoSpace,
    ) {
        loaded.scene.update_matrix_world();
        self.configure_gizmo(loaded, selected, ppp, mode, space);
        let mut reference = HelperBatch::default();
        reference.grid(
            Mat4::IDENTITY,
            20,
            1.0,
            Vec4::new(0.25, 0.3, 0.36, 0.3),
            ppp,
        );
        if let Some(handle) = selected.and_then(|id| loaded.node(id))
            && let Some(bounds) = loaded.scene.subtree_world_bounds(handle, &loaded.assets)
            && bounds.is_finite()
        {
            reference.wire_box(
                bounds.min,
                bounds.max,
                Mat4::IDENTITY,
                Vec4::new(1.0, 0.65, 0.1, 0.85),
                1.5 * ppp,
            );
        }
        let mut batches = vec![reference];
        if let (Some(gizmo), Some(view)) = (&self.gizmo, self.view) {
            let hover = pixel.and_then(|point| gizmo.hit_test(&view, point));
            batches.push(gizmo.draw(&view, hover));
        }
        loaded.scene.replace_helper_batches(batches);
    }
}

impl Drag {
    fn edit(&self, phase: GizmoPhase) -> TransformEdit {
        TransformEdit {
            node: self.node.clone(),
            before: self.before.clone(),
            after: self.after.clone(),
            phase,
        }
    }
}

fn apply_local(loaded: &mut LoadedScene, handle: NodeHandle, value: &TransformDocument) {
    let _ = loaded.scene.edit_node_transform(handle, |transform| {
        transform.position = Vec3::from_array(value.translation);
        transform.rotation = Quat::from_array(value.rotation);
        transform.scale = Vec3::from_array(value.scale);
    });
}

/// Map local panel NDC into full render-target NDC. Z/W remain unchanged.
fn panel_clip_transform(rect: Rect, size: [u32; 2], ppp: f32) -> Option<Mat4> {
    if size.contains(&0)
        || !rect.is_finite()
        || rect.width() < 1.0
        || rect.height() < 1.0
        || !ppp.is_finite()
        || ppp <= 0.0
    {
        return None;
    }
    let full = Vec2::new(size[0] as f32, size[1] as f32);
    let extent = Vec2::new(rect.width(), rect.height()) * ppp / full;
    let center = Vec2::new(rect.center().x, rect.center().y) * ppp / full;
    Some(Mat4::from_cols(
        Vec4::new(extent.x, 0.0, 0.0, 0.0),
        Vec4::new(0.0, extent.y, 0.0, 0.0),
        Vec4::Z,
        Vec4::new(2.0 * center.x - 1.0, 1.0 - 2.0 * center.y, 0.0, 1.0),
    ))
}

/// glam decomposition alone does not reject shear; require a TRS round trip.
fn strict_gizmo_transform(matrix: Mat4) -> Option<GizmoTransform> {
    if !matrix.is_finite() || matrix.determinant().abs() < 1.0e-9 {
        return None;
    }
    let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
    let result = GizmoTransform {
        scale,
        rotation: rotation.normalize(),
        translation,
    };
    if !result.is_valid() {
        return None;
    }
    // Translation magnitude must not loosen the shear tolerance: a node far
    // from the origin needs the same basis accuracy as one close to it.
    let tolerance = matrix.to_cols_array()[..12]
        .iter()
        .copied()
        .map(f32::abs)
        .fold(1.0_f32, f32::max)
        * 2.0e-5;
    matrix
        .to_cols_array()
        .into_iter()
        .zip(result.matrix().to_cols_array())
        .all(|(a, b)| (a - b).abs() <= tolerance)
        .then_some(result)
}

fn local_from_world(parent_inverse: Mat4, desired_world: Mat4) -> Option<TransformDocument> {
    let local = strict_gizmo_transform(parent_inverse * desired_world)?;
    Some(TransformDocument {
        translation: local.translation.to_array(),
        rotation: local.rotation.to_array(),
        scale: local.scale.to_array(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_center_and_corners_map_to_physical_pixels() {
        let rect = Rect::from_min_max(egui::pos2(200.0, 40.0), egui::pos2(850.0, 600.0));
        let mapping = panel_clip_transform(rect, [2000, 1400], 2.0).unwrap();
        let view = HelperView::new(mapping, Vec2::new(2000.0, 1400.0)).unwrap();
        let center = view.project(Vec3::new(0.0, 0.0, 0.5)).unwrap();
        assert!((center.truncate() - Vec2::new(1050.0, 640.0)).length() < 0.001);
        let corner = view.project(Vec3::new(-1.0, 1.0, 0.5)).unwrap();
        assert!((corner.truncate() - Vec2::new(400.0, 80.0)).length() < 0.001);
    }

    #[test]
    fn panel_center_ray_matches_camera_forward_and_has_correct_aspect() {
        let rect = Rect::from_min_max(egui::pos2(250.0, 30.0), egui::pos2(900.0, 620.0));
        let projection = Mat4::perspective_infinite_reverse_rh(
            45_f32.to_radians(),
            rect.width() / rect.height(),
            0.1,
        );
        let mapping = panel_clip_transform(rect, [1200, 800], 1.0).unwrap();
        let view = HelperView::new(mapping * projection, Vec2::new(1200.0, 800.0)).unwrap();
        let ray = view
            .ray(Vec2::new(rect.center().x, rect.center().y))
            .unwrap();
        assert!(ray.direction.dot(-Vec3::Z) > 0.99999);
        let x = view.project(Vec3::new(1.0, 0.0, -5.0)).unwrap();
        let y = view.project(Vec3::new(0.0, 1.0, -5.0)).unwrap();
        assert!(((x.x - rect.center().x) - (rect.center().y - y.y)).abs() < 0.001);
    }

    #[test]
    fn world_edit_round_trips_through_rotated_parent() {
        let parent = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::from_rotation_y(0.7),
            Vec3::new(4.0, 0.0, 2.0),
        );
        let local = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_x(0.2),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let desired = Mat4::from_translation(Vec3::new(3.0, -1.0, 2.0)) * parent * local;
        let saved = local_from_world(parent.inverse(), desired).unwrap();
        let restored = Mat4::from_scale_rotation_translation(
            Vec3::from_array(saved.scale),
            Quat::from_array(saved.rotation),
            Vec3::from_array(saved.translation),
        );
        assert!(desired.abs_diff_eq(parent * restored, 0.0001));
    }

    #[test]
    fn shear_and_singular_or_reflected_scales_are_rejected() {
        let mut shear = Mat4::IDENTITY;
        shear.y_axis.x = 0.3;
        assert!(strict_gizmo_transform(shear).is_none());
        assert!(strict_gizmo_transform(Mat4::from_scale(Vec3::new(0.0, 1.0, 1.0))).is_none());
        assert!(strict_gizmo_transform(Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0))).is_none());
        let parent = Mat4::from_scale(Vec3::new(3.0, 1.0, 1.0));
        let world_rotation = Mat4::from_rotation_z(0.5) * parent;
        assert!(local_from_world(parent.inverse(), world_rotation).is_none());
    }
}
