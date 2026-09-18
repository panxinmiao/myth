//! Editor-owned camera and native manipulation. No authored camera is modified.
//!
//! The scene still renders to the full window. A clip-space transform maps a
//! camera with the center panel's aspect into that panel; opaque egui panels
//! cover the surrounding pixels. Picking and helpers use that same full-window
//! projection, so changing a panel's size does not stretch or offset the view.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::viewport::camera::CameraAspect;
use crate::viewport::camera::CameraView;
use crate::viewport::camera::camera_rect;
use egui::{Context, PointerButton, Rect};
use glam::{Affine3A, Mat4, Quat, Vec2, Vec3, Vec4};
use myth::gizmos::{
    Gizmo, GizmoConfig, GizmoMode, GizmoPhase, GizmoSpace, GizmoStyle, GizmoTransform, HelperBatch,
    HelperDepthMode, HelperView,
};
use myth::prelude::{Camera, NodeHandle, SceneRaycastOptions, Transform};
use myth::renderer::{PreparedViewCamera, ViewInstance};
use myth::resources::{AntiAliasingMode, BoundingBox, Ray3};
use myth::scene::{CameraProjectionFit, CameraSample, Frustum, RenderCamera};
use myth::scene_io::{CameraDocument, LoadedScene, NodeId, SceneDocument, TransformDocument};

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
    /// A primary press is selection until egui decides it is a drag. Deferring
    /// picking also prevents orbiting over a mesh from changing the selection.
    PendingOrbit,
    Orbit,
    Pan(PointerButton),
}

#[derive(Default)]
struct NavigationOutput {
    click: bool,
    moved: bool,
}

#[derive(PartialEq)]
struct SceneCameraKey {
    scene_id: u32,
    node: NodeHandle,
    settings: CameraDocument,
    rect: Rect,
    size: [u32; 2],
    pixels_per_point: f32,
}

#[derive(Clone, Copy)]
struct ViewInput {
    camera: CameraSample,
    scene_id: u32,
    size: (u32, u32),
    mapping: Mat4,
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "independent helper visibility toggles"
)]
pub struct Viewport {
    camera: Camera,
    pose: Transform,
    target: Vec3,
    distance: f32,
    yaw: f32,
    pitch: f32,
    render_snapshot: Option<RenderCamera>,
    render_input: Option<ViewInput>,
    render_view: ViewInstance,
    view: Option<HelperView>,
    gizmo: Option<Gizmo>,
    drag: Option<Drag>,
    navigation: Option<Navigation>,
    camera_view: CameraView,
    camera_aspect: CameraAspect,
    content_rect: Option<Rect>,
    camera_status: Option<String>,
    scene_camera: Option<SceneCameraKey>,
    editor_settings: crate::viewport::settings::EditorCameraSettings,
    editor_configuration: Option<(u32, CameraDocument)>,
    editor_layout: Option<(Rect, [u32; 2], f32)>,
    helpers_visible: bool,
    show_grid: bool,
    show_bounds: bool,
    show_cameras: bool,
    show_lights: bool,
    camera_path: Option<std::sync::Arc<super::camera_path::CameraMotionPath>>,
    node_policy: Option<crate::scene::node_policy::PolicyIndex>,
    node_policy_error: Option<String>,
    policy_revision: Option<u64>,
    next_policy_revision: Option<u64>,
    group_scope: Option<String>,
}

impl Default for Viewport {
    fn default() -> Self {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.05);
        // The effective navigation AA is resolved against the active camera at update.
        camera.set_aa_mode(AntiAliasingMode::None);
        Self {
            camera,
            pose: Transform::new(),
            target: Vec3::new(0.0, 0.5, 0.0),
            distance: 8.0,
            yaw: 0.6,
            pitch: 0.35,
            render_snapshot: None,
            render_input: None,
            render_view: ViewInstance::new(),
            view: None,
            gizmo: None,
            drag: None,
            navigation: None,
            camera_view: CameraView::Editor,
            camera_aspect: CameraAspect::Fixed,
            content_rect: None,
            camera_status: None,
            scene_camera: None,
            editor_settings: crate::viewport::settings::EditorCameraSettings::default(),
            editor_configuration: None,
            editor_layout: None,
            helpers_visible: true,
            show_grid: true,
            show_bounds: true,
            show_cameras: true,
            show_lights: true,
            camera_path: None,
            node_policy: None,
            node_policy_error: None,
            policy_revision: None,
            next_policy_revision: None,
            group_scope: None,
        }
    }
}

impl Viewport {
    /// The desktop host supplies the authored revision to reuse the selection
    /// index across idle frames. Callers without revisions get a fresh index.
    pub fn set_authoring_context(&mut self, revision: u64, group_scope: Option<&str>) {
        self.next_policy_revision = Some(revision);
        self.group_scope = group_scope.map(str::to_owned);
    }

    /// Candidate documents have no authored revision. Do not cache their policy
    /// under the live session's revision, including on return to that session.
    pub fn set_temporary_authoring_context(&mut self, group_scope: Option<&str>) {
        self.next_policy_revision = None;
        self.group_scope = group_scope.map(str::to_owned);
    }

    pub fn invalidate_node_policy(&mut self) {
        self.policy_revision = None;
    }

    fn refresh_node_policy(&mut self, document: &SceneDocument) {
        let revision = self.next_policy_revision.take();
        if revision.is_some() && revision == self.policy_revision {
            return;
        }
        self.policy_revision = revision;
        self.node_policy = None;
        self.node_policy_error = None;
        if document
            .editor_metadata
            .contains_key(crate::scene::node_policy::METADATA_KEY)
        {
            match crate::scene::node_policy::PolicyIndex::new(document) {
                Ok(policy) => self.node_policy = Some(policy),
                Err(error) => self.node_policy_error = Some(error.to_string()),
            }
        }
    }

    fn can_transform(&self, node: &str) -> bool {
        self.node_policy_error.is_none()
            && self.node_policy.as_ref().is_none_or(|policy| {
                policy.transform_lock_source(node).is_none()
                    && policy.selection_target(node, self.group_scope.as_deref()) == node
            })
    }

    fn selection_target(&self, node: String) -> String {
        self.node_policy.as_ref().map_or_else(
            || node.clone(),
            |policy| policy.selection_target(&node, self.group_scope.as_deref()),
        )
    }

    /// Presentation preferences are independent of the authored scene and its
    /// camera. Play and material previews temporarily hide all editing helpers.
    pub fn set_helper_visibility(&mut self, visible: bool, grid: bool, bounds: bool) {
        self.helpers_visible = visible;
        self.show_grid = grid;
        self.show_bounds = bounds;
    }

    pub fn set_scene_helper_visibility(&mut self, cameras: bool, lights: bool) {
        self.show_cameras = cameras;
        self.show_lights = lights;
    }

    pub fn set_camera_path(
        &mut self,
        path: Option<std::sync::Arc<super::camera_path::CameraMotionPath>>,
    ) {
        self.camera_path = path;
    }

    pub fn set_camera_view(&mut self, view: CameraView) {
        if self.camera_view != view {
            self.camera_view = view;
            self.navigation = None;
            self.scene_camera = None;
            self.render_view.invalidate();
            self.camera.mark_camera_cut();
        }
    }

    #[must_use]
    pub fn camera_view(&self) -> &CameraView {
        &self.camera_view
    }

    pub fn set_camera_aspect(&mut self, aspect: CameraAspect) {
        if self.camera_aspect != aspect {
            self.camera_aspect = aspect;
            self.scene_camera = None;
            self.render_view.invalidate();
        }
    }

    #[must_use]
    pub fn camera_aspect(&self) -> CameraAspect {
        self.camera_aspect
    }

    /// Reject temporal history on the next scene-view update after a discrete
    /// seek or authored edit. Keep the preview camera's identity and Halton
    /// sequence; normal playback and paused redraws must not call this.
    pub fn invalidate_scene_history(&mut self) {
        self.camera.mark_camera_cut();
        self.render_view.invalidate();
        // A missing preview already requests a cut when initialized. The
        // authored camera's pending cut and temporal state remain untouched.
    }

    #[must_use]
    pub fn content_rect(&self) -> Option<Rect> {
        self.content_rect
    }

    pub fn set_editor_camera_settings(
        &mut self,
        settings: crate::viewport::settings::EditorCameraSettings,
    ) {
        if settings.validate().is_ok() {
            self.editor_settings = settings;
        }
    }

    fn prepare_editor_camera(&mut self, loaded: &LoadedScene) {
        let active = loaded
            .scene
            .active_camera
            .and_then(|handle| loaded.scene.cameras.get(handle))
            .and_then(|camera| CameraDocument::from_runtime(camera).ok());
        let settings = self.editor_settings.effective(active.as_ref());
        let key = (loaded.scene.id(), settings);
        if self.editor_configuration.as_ref() != Some(&key) {
            // Lens/AA edits are discontinuities; navigation never replaces this camera.
            if let Ok(camera) = key.1.to_runtime() {
                self.camera = camera;
                self.editor_configuration = Some(key);
                self.editor_layout = None;
            }
        }
    }

    #[must_use]
    pub fn camera_status(&self) -> Option<&str> {
        self.camera_status.as_deref()
    }

    /// Independent editor pose, retained while looking through a scene camera.
    #[must_use]
    pub fn editor_world_transform(&self) -> Mat4 {
        let direction = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        );
        Mat4::look_at_rh(
            self.target + direction * self.distance,
            self.target,
            Vec3::Y,
        )
        .inverse()
    }

    pub fn render_camera(&mut self) -> Option<RenderCamera> {
        self.render_snapshot.take()
    }

    /// Binds GPU history only when rendering. Repeated CPU layout/input
    /// preparation never advances jitter; submission owns that transition.
    pub fn prepare_render_camera(
        &mut self,
        renderer: &myth::Renderer,
    ) -> Option<PreparedViewCamera> {
        let input = self.render_input?;
        self.prepare_render_camera_for_scene(renderer, input.scene_id)
    }

    pub fn prepare_render_camera_for_scene(
        &mut self,
        renderer: &myth::Renderer,
        scene_id: u32,
    ) -> Option<PreparedViewCamera> {
        let input = self.render_input?;
        let mut snapshot = renderer.prepare_view_camera(
            &mut self.render_view,
            &input.camera,
            scene_id,
            input.size,
        )?;
        *snapshot.camera_mut() = map_camera(*snapshot.camera(), input.mapping);
        Some(snapshot)
    }

    pub fn render_view_mut(&mut self) -> &mut ViewInstance {
        &mut self.render_view
    }

    #[must_use]
    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// `bounds` is in world space. Orientation stays at the user's current view.
    pub fn frame_bounds(&mut self, bounds: &BoundingBox) {
        if bounds.is_finite() && bounds.min.cmple(bounds.max).all() {
            self.camera.mark_camera_cut();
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
        self.refresh_node_policy(document);
        let input = ctx.input(|input| {
            (
                input.pointer.clone(),
                input.modifiers,
                input.smooth_scroll_delta.y,
                input.focused,
                input.key_pressed(egui::Key::Escape),
                [
                    PointerButton::Primary,
                    PointerButton::Middle,
                    PointerButton::Secondary,
                ]
                .map(|requested| {
                    input.events.iter().find_map(|event| match event {
                        egui::Event::PointerButton {
                            pos,
                            button,
                            pressed: true,
                            ..
                        } if *button == requested => Some(*pos),
                        _ => None,
                    })
                }),
            )
        });
        let (pointer, modifiers, scroll, focused, escape, presses) = input;
        let position = pointer.latest_pos();
        let inside = position.is_some_and(|point| rect.contains(point));
        let pixel = position.map(|point| Vec2::new(point.x, point.y) * pixels_per_point);
        let primary_down = pointer.button_down(PointerButton::Primary);
        let primary_pressed = pointer.button_pressed(PointerButton::Primary);
        let primary_released = pointer.button_released(PointerButton::Primary);

        self.camera_status = None;
        if self.camera_view != CameraView::Editor {
            output.transform = self.cancel(loaded);
            loaded.scene.clear_helper_batches();
            self.gizmo = None;
            if self.refresh_scene_camera(loaded, rect, physical_size, pixels_per_point) {
                return output;
            }
            self.camera_status = Some("Scene camera unavailable; showing the editor view.".into());
        }
        self.prepare_editor_camera(loaded);
        self.refresh_camera(rect, physical_size, pixels_per_point);
        let invalid_drag = self.drag.as_ref().is_some_and(|drag| {
            selected != Some(drag.node.as_str())
                || !self.can_transform(&drag.node)
                || drag.scene_id != loaded.scene.id()
                || Some(drag.view) != self.view
        });
        if !interactive
            || !focused
            || escape
            || invalid_drag
            || ((self.drag.is_some() || self.navigation.is_some()) && position.is_none())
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
            let camera_cut = self
                .render_snapshot
                .as_ref()
                .map_or(0, |camera| camera.camera_cut);
            // The transform handle owns a plain primary press before camera
            // navigation gets a chance to capture it. Alt remains an explicit
            // orbit override, including when the pointer is over a handle.
            self.configure_gizmo(loaded, selected, pixels_per_point, mode, space);
            if primary_pressed
                && self.navigation.is_none()
                && let (Some(press), Some(view)) = (presses[0], self.view)
                && rect.contains(press)
            {
                let point = Vec2::new(press.x, press.y) * pixels_per_point;
                let began = if modifiers.alt {
                    None
                } else {
                    self.gizmo
                        .as_mut()
                        .and_then(|gizmo| gizmo.begin(view, point))
                };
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
                } else {
                    self.navigation = Some(if modifiers.alt {
                        Navigation::Orbit
                    } else {
                        Navigation::PendingOrbit
                    });
                }
            }
            if self.drag.is_none() {
                let navigation = self.navigate(
                    &pointer,
                    scroll,
                    inside,
                    [presses[1], presses[2]]
                        .map(|press| press.is_some_and(|point| rect.contains(point))),
                    rect.height(),
                );
                if navigation.moved {
                    self.camera.mark_next_view_update_continuous();
                }
                self.refresh_camera(rect, physical_size, pixels_per_point);
                if let Some(camera) = &mut self.render_snapshot {
                    camera.camera_cut |= camera_cut;
                }
                if navigation.click
                    && let (Some(point), Some(view)) = (pixel, self.view)
                {
                    self.pick_selection(loaded, view, point, pixels_per_point, &mut output);
                }
            }
        }
        self.draw_helpers(loaded, selected, pixel, pixels_per_point, mode, space);
        output
    }

    fn refresh_camera(&mut self, rect: Rect, size: [u32; 2], ppp: f32) {
        // Returning to the scene view after a fallback must reject old history.
        self.scene_camera = None;
        self.view = None;
        self.render_snapshot = None;
        self.render_input = None;
        self.content_rect = None;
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
        let layout = (rect, size, ppp);
        if self.editor_layout != Some(layout) {
            self.render_view.invalidate();
            self.editor_layout = Some(layout);
        }
        let Some(sample) =
            self.camera
                .sample_for_world(&Affine3A::from_scale_rotation_translation(
                    Vec3::ONE,
                    self.pose.rotation,
                    self.pose.position,
                ))
        else {
            return;
        };
        self.render_view.camera_settings.projection_fit = CameraProjectionFit::MatchOutput;
        let scene_id = self.editor_configuration.as_ref().map_or(0, |key| key.0);
        let output_size = (
            (rect.width() * ppp).round().max(1.0) as u32,
            (rect.height() * ppp).round().max(1.0) as u32,
        );
        let Some(snapshot) =
            self.render_view
                .prepare(&sample, scene_id, output_size.0, output_size.1)
        else {
            return;
        };
        let snapshot = map_camera(snapshot, mapping);
        self.render_input = Some(ViewInput {
            camera: sample,
            scene_id,
            size: output_size,
            mapping,
        });
        self.view = HelperView::new(
            snapshot.unjittered_projection * snapshot.view_matrix,
            Vec2::new(size[0] as f32, size[1] as f32),
        );
        self.render_snapshot = Some(snapshot);
        self.content_rect = Some(rect);
    }

    fn refresh_scene_camera(
        &mut self,
        loaded: &mut LoadedScene,
        panel: Rect,
        size: [u32; 2],
        ppp: f32,
    ) -> bool {
        self.view = None;
        self.render_snapshot = None;
        self.render_input = None;
        self.content_rect = None;
        loaded.scene.update_matrix_world();
        let handle = match &self.camera_view {
            CameraView::Editor => {
                self.scene_camera = None;
                return false;
            }
            CameraView::ActiveScene => loaded.scene.active_camera,
            CameraView::Camera(id) => loaded.node(id),
        };
        let Some(handle) = handle else {
            self.scene_camera = None;
            return false;
        };
        let Some(source) = loaded.scene.cameras.get(handle) else {
            self.scene_camera = None;
            return false;
        };
        let Some(world) = crate::viewport::camera::valid_camera_world(loaded, handle) else {
            self.scene_camera = None;
            return false;
        };
        let Some(rect) = (match self.camera_aspect {
            CameraAspect::Fixed => camera_rect(panel, source.aspect()),
            CameraAspect::Viewport => Some(panel),
        }) else {
            self.scene_camera = None;
            return false;
        };
        let Some(mapping) = panel_clip_transform(rect, size, ppp) else {
            self.scene_camera = None;
            return false;
        };
        let Ok(settings) = CameraDocument::from_runtime(source) else {
            self.scene_camera = None;
            return false;
        };
        let key = SceneCameraKey {
            scene_id: loaded.scene.id(),
            node: handle,
            settings,
            rect,
            size,
            pixels_per_point: ppp,
        };
        if self
            .scene_camera
            .as_ref()
            .is_none_or(|previous| *previous != key)
        {
            self.render_view.invalidate();
            self.scene_camera = Some(key);
        }
        let Some(sample) = source.sample_for_world(&world) else {
            return false;
        };
        self.render_view.camera_settings.projection_fit = match self.camera_aspect {
            CameraAspect::Fixed => CameraProjectionFit::PreserveAspect,
            CameraAspect::Viewport => CameraProjectionFit::MatchOutput,
        };
        let output_size = (
            (rect.width() * ppp).round().max(1.0) as u32,
            (rect.height() * ppp).round().max(1.0) as u32,
        );
        let Some(snapshot) =
            self.render_view
                .prepare(&sample, loaded.scene.id(), output_size.0, output_size.1)
        else {
            return false;
        };
        let snapshot = map_camera(snapshot, mapping);
        self.render_input = Some(ViewInput {
            camera: sample,
            scene_id: loaded.scene.id(),
            size: output_size,
            mapping,
        });
        self.view = HelperView::new(
            snapshot.unjittered_projection * snapshot.view_matrix,
            Vec2::new(size[0] as f32, size[1] as f32),
        );
        self.render_snapshot = Some(snapshot);
        self.content_rect = Some(rect);
        true
    }

    fn navigate(
        &mut self,
        pointer: &egui::PointerState,
        scroll: f32,
        inside: bool,
        pan_pressed_inside: [bool; 2],
        height: f32,
    ) -> NavigationOutput {
        let mut output = NavigationOutput::default();
        if self.navigation.is_none() {
            if pan_pressed_inside[0] && pointer.button_pressed(PointerButton::Middle) {
                self.navigation = Some(Navigation::Pan(PointerButton::Middle));
            } else if pan_pressed_inside[1] && pointer.button_pressed(PointerButton::Secondary) {
                self.navigation = Some(Navigation::Pan(PointerButton::Secondary));
            }
        }
        if matches!(self.navigation, Some(Navigation::PendingOrbit)) {
            if pointer.is_decidedly_dragging() {
                self.navigation = Some(Navigation::Orbit);
            } else if pointer.button_released(PointerButton::Primary) {
                output.click = inside && pointer.button_clicked(PointerButton::Primary);
                self.navigation = None;
            } else if !pointer.button_down(PointerButton::Primary) {
                self.navigation = None;
            }
        }
        let delta = pointer.delta();
        match self.navigation {
            Some(Navigation::Orbit)
                if pointer.button_down(PointerButton::Primary)
                    || pointer.button_released(PointerButton::Primary) =>
            {
                // Pointer movement before the press belongs to the preceding
                // hover, not this gesture. Never jump on the first Alt-press.
                if !pointer.button_pressed(PointerButton::Primary) {
                    self.yaw -= delta.x * 0.008;
                    self.pitch = (self.pitch + delta.y * 0.008).clamp(-1.54, 1.54);
                    output.moved |= delta != egui::Vec2::ZERO;
                }
                if pointer.button_released(PointerButton::Primary) {
                    self.navigation = None;
                }
            }
            Some(Navigation::Pan(button))
                if pointer.button_down(button) || pointer.button_released(button) =>
            {
                if !pointer.button_pressed(button) {
                    let units =
                        2.0 * self.distance * (self.camera.fov() * 0.5).tan() / height.max(1.0);
                    self.target += self.pose.rotation * Vec3::new(-delta.x, delta.y, 0.0) * units;
                    output.moved |= delta != egui::Vec2::ZERO;
                }
                if pointer.button_released(button) {
                    self.navigation = None;
                }
            }
            Some(Navigation::PendingOrbit) | None => {}
            Some(_) => self.navigation = None,
        }
        if inside && scroll.is_finite() {
            self.distance =
                (self.distance * (-scroll * 0.003).clamp(-2.0, 2.0).exp()).clamp(0.05, 1.0e7);
            output.moved |= scroll != 0.0;
        }
        output
    }

    fn pick_selection(
        &self,
        loaded: &LoadedScene,
        view: HelperView,
        point: Vec2,
        ppp: f32,
        output: &mut ViewportOutput,
    ) {
        let Some(ray) = view
            .ray(point)
            .and_then(|ray| Ray3::new(ray.origin, ray.direction))
        else {
            return;
        };
        let mut options = SceneRaycastOptions::default();
        options.allow_bounds = true;
        let hit = loaded.scene.raycast(ray, &loaded.assets, options);
        if self.helpers_visible {
            let helpers = super::scene_helpers::build_scene_helpers(
                loaded,
                view,
                None,
                self.show_cameras,
                self.show_lights,
                ppp,
            );
            if let Some(helper) = helpers.hit_test(view, point)
                && hit
                    .hit
                    .as_ref()
                    .is_none_or(|mesh| helper.ray_distance <= mesh.distance + 0.001)
            {
                output.selection = Some(Some(self.selection_target(helper.node)));
                return;
            }
        }
        output.selection = Some(hit.hit.and_then(|hit| {
            loaded.bindings.nodes.iter().find_map(|(id, &handle)| {
                (handle == hit.node).then(|| self.selection_target(id.clone()))
            })
        }));
        if !hit.limitations.is_empty() {
            output.status = Some(
                "Selection used CPU geometry; deformed meshes may use approximate bounds.".into(),
            );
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
        self.gizmo = selected.filter(|id| self.can_transform(id)).and_then(|id| {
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
        if !self.helpers_visible {
            loaded.scene.clear_helper_batches();
            self.gizmo = None;
            return;
        }
        loaded.scene.update_matrix_world();
        self.configure_gizmo(loaded, selected, ppp, mode, space);
        let mut grid = HelperBatch {
            depth_mode: HelperDepthMode::Scene,
            ..HelperBatch::default()
        };
        if self.show_grid {
            grid.grid(
                Mat4::IDENTITY,
                20,
                1.0,
                Vec4::new(0.25, 0.3, 0.36, 0.3),
                ppp,
            );
        }
        let mut reference = HelperBatch::default();
        if self.show_bounds
            && let Some(handle) = selected.and_then(|id| loaded.node(id))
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
        let mut batches = vec![grid, reference];
        if let Some(path) = &self.camera_path
            && selected == Some(path.camera.as_str())
        {
            batches.push(path.draw(Vec4::new(0.45, 0.85, 1.0, 0.9), ppp));
        }
        if let Some(view) = self.view {
            batches.push(
                super::scene_helpers::build_scene_helpers(
                    loaded,
                    view,
                    selected,
                    self.show_cameras,
                    self.show_lights,
                    ppp,
                )
                .batch,
            );
        }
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
fn map_camera(mut snapshot: RenderCamera, mapping: Mat4) -> RenderCamera {
    snapshot.projection_matrix = mapping * snapshot.projection_matrix;
    snapshot.unjittered_projection = mapping * snapshot.unjittered_projection;
    // The source view resolves jitter in panel pixels; the backend consumes
    // full-target NDC, exactly like the mapped rasterization projection.
    snapshot.jitter *= Vec2::new(mapping.x_axis.x, mapping.y_axis.y);
    snapshot.view_projection_matrix = snapshot.projection_matrix * snapshot.view_matrix;
    snapshot.frustum = Frustum::from_matrix(snapshot.view_projection_matrix);
    snapshot
}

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

pub(crate) fn local_from_world(
    parent_inverse: Mat4,
    desired_world: Mat4,
) -> Option<TransformDocument> {
    let local = strict_gizmo_transform(parent_inverse * desired_world)?;
    Some(TransformDocument {
        translation: local.translation.to_array(),
        rotation: local.rotation.to_array(),
        scale: local.scale.to_array(),
    })
}

#[cfg(test)]
mod tests {
    fn submitted_camera(viewport: &mut super::Viewport) -> super::RenderCamera {
        let camera = viewport.render_camera().unwrap();
        assert!(viewport.render_view.commit());
        camera
    }

    use super::*;

    struct NavigationHarness {
        viewport: Viewport,
        loaded: LoadedScene,
        document: SceneDocument,
        context: Context,
        selected: Option<String>,
        frame: u32,
        rect: Rect,
    }

    impl NavigationHarness {
        async fn new() -> Self {
            let document = crate::scene::session::EditorSession::new(std::path::PathBuf::from("."))
                .unwrap()
                .document;
            let loaded =
                crate::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
                    .await
                    .unwrap();
            let mut harness = Self {
                viewport: Viewport::default(),
                loaded,
                document,
                context: Context::default(),
                selected: None,
                frame: 0,
                rect: Rect::from_min_size(egui::pos2(100.0, 80.0), egui::vec2(800.0, 600.0)),
            };
            harness.step(Vec::new());
            harness
        }

        fn step(&mut self, events: Vec<egui::Event>) -> ViewportOutput {
            self.step_with(events, true, true, egui::Modifiers::NONE)
        }

        fn step_with(
            &mut self,
            events: Vec<egui::Event>,
            interactive: bool,
            focused: bool,
            modifiers: egui::Modifiers,
        ) -> ViewportOutput {
            self.frame += 1;
            let _ = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1200.0, 900.0),
                    )),
                    focused,
                    time: Some(f64::from(self.frame) / 60.0),
                    events,
                    modifiers,
                    ..Default::default()
                },
                |_| {},
            );
            self.viewport.update(
                &mut self.loaded,
                self.selected.as_deref(),
                &self.document,
                &self.context,
                self.rect,
                [1200, 900],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                interactive,
            )
        }

        fn box_id(&self) -> String {
            self.document
                .nodes
                .iter()
                .find(|node| node.name.as_deref() == Some("Box"))
                .unwrap()
                .id
                .clone()
        }

        fn box_point(&self) -> egui::Pos2 {
            let handle = self.loaded.node(&self.box_id()).unwrap();
            let bounds = self
                .loaded
                .scene
                .subtree_world_bounds(handle, &self.loaded.assets)
                .unwrap();
            let pixel = self
                .viewport
                .view
                .unwrap()
                .project(bounds.center())
                .unwrap();
            egui::pos2(pixel.x, pixel.y)
        }
    }

    fn button_at(pos: egui::Pos2, button: PointerButton, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: egui::Modifiers::NONE,
        }
    }

    async fn grouped_harness() -> NavigationHarness {
        let mut harness = NavigationHarness::new().await;
        let child = harness.box_id();
        let mut inner = myth_scene_io::NodeDocument::new("inner-group");
        inner.children.push(child.clone());
        let mut outer = myth_scene_io::NodeDocument::new("outer-group");
        outer.children.push(inner.id.clone());
        harness.document.roots.retain(|id| id != &child);
        harness.document.roots.push(outer.id.clone());
        harness.document.nodes.extend([inner, outer]);
        for id in ["inner-group", "outer-group"] {
            crate::scene::node_policy::set_select_as_unit(&mut harness.document, id, true).unwrap();
        }
        harness.loaded = crate::scene::workflow::instantiate_document(
            &harness.document,
            std::path::Path::new("."),
        )
        .await
        .unwrap();
        harness.step(vec![]);
        harness
    }

    #[tokio::test]
    async fn viewport_picks_whole_groups_and_enters_nested_scopes_without_mutating_nodes() {
        let mut harness = grouped_harness().await;
        let before = harness.document.clone();
        for (scope, expected) in [
            (None, "outer-group".into()),
            (Some("outer-group"), "inner-group".into()),
            (Some("inner-group"), harness.box_id()),
        ] {
            harness.viewport.set_authoring_context(1, scope);
            harness.step(vec![]);
            let point = harness.box_point();
            harness.step(vec![
                egui::Event::PointerMoved(point),
                button_at(point, PointerButton::Primary, true),
            ]);
            let picked = harness.step(vec![button_at(point, PointerButton::Primary, false)]);
            assert_eq!(picked.selection, Some(Some(expected)));
        }
        assert_eq!(harness.loaded.snapshot().unwrap(), before);
    }

    #[tokio::test]
    async fn locked_groups_remain_pickable_but_have_no_gizmo_even_inside_the_group() {
        let mut harness = grouped_harness().await;
        crate::scene::node_policy::set_locked(&mut harness.document, "outer-group", true).unwrap();
        harness
            .viewport
            .set_authoring_context(2, Some("inner-group"));
        let child = harness.box_id();
        harness.selected = Some(child.clone());
        harness.step(vec![]);
        assert!(harness.viewport.gizmo.is_none());
        let point = harness.box_point();
        harness.step(vec![
            egui::Event::PointerMoved(point),
            button_at(point, PointerButton::Primary, true),
        ]);
        let picked = harness.step(vec![button_at(point, PointerButton::Primary, false)]);
        assert_eq!(picked.selection, Some(Some(child.clone())));
        assert!(picked.transform.is_none());
        // A locked descendant also protects a parent's transform.
        crate::scene::node_policy::set_locked(&mut harness.document, "outer-group", false).unwrap();
        crate::scene::node_policy::set_locked(&mut harness.document, &child, true).unwrap();
        harness.selected = Some("outer-group".into());
        harness.step(vec![]);
        assert!(harness.viewport.gizmo.is_none());
        crate::scene::node_policy::set_locked(&mut harness.document, &child, false).unwrap();
        harness.step(vec![]);
        assert!(harness.viewport.gizmo.is_some());
    }

    #[tokio::test]
    async fn group_and_lock_revision_changes_refresh_the_cached_viewport_policy() {
        let mut harness = grouped_harness().await;
        let child = harness.box_id();
        harness.selected = Some(child.clone());
        harness.viewport.set_authoring_context(10, None);
        harness.step(vec![]);
        assert!(
            harness.viewport.gizmo.is_none(),
            "closed group member is not manipulated"
        );
        harness
            .viewport
            .set_authoring_context(10, Some("inner-group"));
        harness.step(vec![]);
        assert!(
            harness.viewport.gizmo.is_some(),
            "scope changes need no authored revision"
        );
        crate::scene::node_policy::set_locked(&mut harness.document, &child, true).unwrap();
        harness
            .viewport
            .set_authoring_context(11, Some("inner-group"));
        harness.step(vec![]);
        assert!(
            harness.viewport.gizmo.is_none(),
            "new lock revision invalidates cached policy"
        );
    }

    #[tokio::test]
    async fn temporary_candidate_and_replaced_scene_do_not_reuse_live_selection_policy() {
        let mut harness = grouped_harness().await;
        let child = harness.box_id();
        harness.selected = Some(child);
        harness.viewport.set_authoring_context(0, None);
        harness.step(vec![]);
        assert!(harness.viewport.gizmo.is_none());
        let grouped_metadata = harness.document.editor_metadata.clone();
        harness.document.editor_metadata.clear();
        harness.viewport.set_temporary_authoring_context(None);
        harness.step(vec![]);
        assert!(harness.viewport.gizmo.is_some());
        harness.document.editor_metadata = grouped_metadata;
        harness.viewport.set_authoring_context(0, None);
        harness.step(vec![]);
        assert!(
            harness.viewport.gizmo.is_none(),
            "discard restores live group boundary"
        );
        harness.document.editor_metadata.clear();
        harness.viewport.invalidate_node_policy();
        harness.viewport.set_authoring_context(0, None);
        harness.step(vec![]);
        assert!(
            harness.viewport.gizmo.is_some(),
            "another scene can also start at revision zero"
        );
    }

    #[tokio::test]
    async fn primary_click_picks_on_release_and_small_motion_does_not_orbit() {
        let mut harness = NavigationHarness::new().await;
        let point = harness.box_point();
        let camera = harness.viewport.editor_world_transform();
        harness.step(vec![egui::Event::PointerMoved(point)]);
        let press = harness.step(vec![button_at(point, PointerButton::Primary, true)]);
        assert!(press.selection.is_none() && press.transform.is_none());
        assert!(matches!(
            harness.viewport.navigation,
            Some(Navigation::PendingOrbit)
        ));
        let slight = point + egui::vec2(2.0, 1.0);
        let movement = harness.step(vec![egui::Event::PointerMoved(slight)]);
        assert!(movement.selection.is_none() && movement.transform.is_none());
        assert_eq!(harness.viewport.editor_world_transform(), camera);
        let release = harness.step(vec![button_at(slight, PointerButton::Primary, false)]);
        assert_eq!(release.selection, Some(Some(harness.box_id())));
        assert!(harness.viewport.navigation.is_none());
        assert_eq!(harness.viewport.editor_world_transform(), camera);
        assert_eq!(harness.loaded.snapshot().unwrap(), harness.document);

        // Input backends may coalesce a quick click into a single frame.
        let click = harness.step(vec![
            button_at(point, PointerButton::Primary, true),
            button_at(point, PointerButton::Primary, false),
        ]);
        assert_eq!(click.selection, Some(Some(harness.box_id())));
    }

    #[tokio::test]
    async fn primary_drag_orbits_without_alt_and_never_selects_on_release() {
        let mut harness = NavigationHarness::new().await;
        let point = harness.box_point();
        let camera = harness.viewport.editor_world_transform();
        harness.step(vec![egui::Event::PointerMoved(point)]);
        harness.step(vec![button_at(point, PointerButton::Primary, true)]);
        let moved = point + egui::vec2(30.0, 15.0);
        let movement = harness.step(vec![egui::Event::PointerMoved(moved)]);
        assert!(movement.selection.is_none() && movement.transform.is_none());
        assert!(matches!(
            harness.viewport.navigation,
            Some(Navigation::Orbit)
        ));
        assert_ne!(harness.viewport.editor_world_transform(), camera);
        // Returning to the click origin is still an orbit, never a selection.
        harness.step(vec![egui::Event::PointerMoved(point)]);
        let release = harness.step(vec![button_at(point, PointerButton::Primary, false)]);
        assert!(release.selection.is_none() && release.transform.is_none());
        assert!(harness.viewport.navigation.is_none());
        let settled = harness.viewport.editor_world_transform();
        harness.step(vec![egui::Event::PointerMoved(moved)]);
        assert_eq!(harness.viewport.editor_world_transform(), settled);
        assert_eq!(harness.loaded.snapshot().unwrap(), harness.document);
    }

    #[tokio::test]
    async fn viewport_gestures_ignore_outside_and_panel_captured_presses() {
        for button in [
            PointerButton::Primary,
            PointerButton::Middle,
            PointerButton::Secondary,
        ] {
            for coalesced in [false, true] {
                let mut harness = NavigationHarness::new().await;
                let point = harness.box_point();
                let outside = egui::pos2(20.0, point.y);
                let camera = harness.viewport.editor_world_transform();
                if coalesced {
                    harness.step(vec![
                        button_at(outside, button, true),
                        egui::Event::PointerMoved(point),
                    ]);
                } else {
                    harness.step(vec![button_at(outside, button, true)]);
                    harness.step(vec![egui::Event::PointerMoved(point)]);
                }
                let release = harness.step(vec![button_at(point, button, false)]);
                assert!(release.selection.is_none() && release.transform.is_none());
                assert!(harness.viewport.navigation.is_none());
                assert_eq!(harness.viewport.editor_world_transform(), camera);

                // An overlapping panel reports interactive=false even though
                // its screen coordinates are within the viewport rectangle.
                harness.step_with(
                    vec![button_at(point, button, true)],
                    false,
                    true,
                    egui::Modifiers::NONE,
                );
                let moved = point + egui::vec2(40.0, 10.0);
                harness.step(vec![egui::Event::PointerMoved(moved)]);
                let release = harness.step(vec![button_at(moved, button, false)]);
                assert!(release.selection.is_none() && release.transform.is_none());
                assert_eq!(harness.viewport.editor_world_transform(), camera);
            }
        }
    }

    #[tokio::test]
    async fn navigation_cancels_for_escape_focus_capture_and_pointer_loss() {
        for orbit in [false, true] {
            for cancellation in 0..4 {
                let mut harness = NavigationHarness::new().await;
                let point = harness.box_point();
                harness.step(vec![egui::Event::PointerMoved(point)]);
                harness.step(vec![button_at(point, PointerButton::Primary, true)]);
                let point = if orbit {
                    let moved = point + egui::vec2(40.0, 10.0);
                    harness.step(vec![egui::Event::PointerMoved(moved)]);
                    moved
                } else {
                    point
                };
                let camera = harness.viewport.editor_world_transform();
                let events = match cancellation {
                    0 => vec![egui::Event::Key {
                        key: egui::Key::Escape,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    }],
                    3 => vec![egui::Event::PointerGone],
                    _ => Vec::new(),
                };
                let cancel = harness.step_with(
                    events,
                    cancellation != 2,
                    cancellation != 1,
                    egui::Modifiers::NONE,
                );
                assert!(cancel.selection.is_none() && cancel.transform.is_none());
                assert!(harness.viewport.navigation.is_none());
                let moved = point + egui::vec2(30.0, 0.0);
                harness.step(vec![egui::Event::PointerMoved(moved)]);
                let release = harness.step(vec![button_at(moved, PointerButton::Primary, false)]);
                assert!(release.selection.is_none() && release.transform.is_none());
                assert_eq!(harness.viewport.editor_world_transform(), camera);
            }
        }
    }

    #[tokio::test]
    async fn gizmo_owns_plain_primary_press_and_alt_explicitly_orbits_over_it() {
        for alt in [false, true] {
            let mut harness = NavigationHarness::new().await;
            harness.selected = Some(harness.box_id());
            harness.step(Vec::new());
            let center = harness.box_point();
            let view = harness.viewport.view.unwrap();
            let gizmo = harness.viewport.gizmo.as_ref().unwrap();
            let point = (-100..100)
                .step_by(4)
                .flat_map(|x| (-100..100).step_by(4).map(move |y| (x, y)))
                .find_map(|(x, y)| {
                    let point = Vec2::new(center.x + x as f32, center.y + y as f32);
                    gizmo
                        .hit_test(&view, point)
                        .is_some()
                        .then(|| egui::pos2(point.x, point.y))
                })
                .expect("selected box has a hittable transform handle");
            let camera = harness.viewport.editor_world_transform();
            let modifiers = egui::Modifiers {
                alt,
                ..egui::Modifiers::NONE
            };
            // A large hover jump on the press frame must never turn into a
            // large camera jump, including for the explicit Alt gesture.
            harness.step(vec![egui::Event::PointerMoved(egui::pos2(10.0, 10.0))]);
            let mut press = button_at(point, PointerButton::Primary, true);
            if let egui::Event::PointerButton {
                modifiers: value, ..
            } = &mut press
            {
                *value = modifiers;
            }
            let begin = harness.step_with(vec![press], true, true, modifiers);
            assert_eq!(harness.viewport.editor_world_transform(), camera);
            assert!(begin.selection.is_none());
            if alt {
                assert!(begin.transform.is_none());
                assert!(matches!(
                    harness.viewport.navigation,
                    Some(Navigation::Orbit)
                ));
            } else {
                assert!(matches!(begin.transform.unwrap().phase, GizmoPhase::Begin));
                assert!(harness.viewport.drag.is_some());
                assert!(harness.viewport.navigation.is_none());
            }
            let moved = point + egui::vec2(30.0, 20.0);
            harness.step_with(
                vec![egui::Event::PointerMoved(moved)],
                true,
                true,
                modifiers,
            );
            let release = harness.step_with(
                vec![button_at(moved, PointerButton::Primary, false)],
                true,
                true,
                modifiers,
            );
            assert!(release.selection.is_none());
            assert!(harness.viewport.drag.is_none() && harness.viewport.navigation.is_none());
            if alt {
                assert_ne!(harness.viewport.editor_world_transform(), camera);
                assert_eq!(harness.loaded.snapshot().unwrap(), harness.document);
            } else {
                assert!(matches!(
                    release.transform.unwrap().phase,
                    GizmoPhase::Commit
                ));
                assert_eq!(harness.viewport.editor_world_transform(), camera);
            }
        }
    }

    #[tokio::test]
    async fn middle_and_secondary_pan_and_scene_camera_view_remains_read_only() {
        for button in [PointerButton::Middle, PointerButton::Secondary] {
            let mut harness = NavigationHarness::new().await;
            let point = harness.box_point();
            let target = harness.viewport.target;
            let orientation = (harness.viewport.yaw, harness.viewport.pitch);
            harness.step(vec![egui::Event::PointerMoved(point)]);
            harness.step(vec![button_at(point, button, true)]);
            let moved = point + egui::vec2(25.0, 10.0);
            harness.step(vec![egui::Event::PointerMoved(moved)]);
            let release = harness.step(vec![button_at(moved, button, false)]);
            assert!(release.selection.is_none() && release.transform.is_none());
            assert_ne!(harness.viewport.target, target);
            assert_eq!((harness.viewport.yaw, harness.viewport.pitch), orientation);
            assert!(harness.viewport.navigation.is_none());
        }
        let mut harness = NavigationHarness::new().await;
        harness.viewport.set_camera_view(CameraView::ActiveScene);
        let camera = harness.viewport.editor_world_transform();
        let point = harness.rect.center();
        harness.step(vec![egui::Event::PointerMoved(point)]);
        let press = harness.step(vec![button_at(point, PointerButton::Primary, true)]);
        let moved = point + egui::vec2(35.0, 25.0);
        harness.step(vec![egui::Event::PointerMoved(moved)]);
        let release = harness.step(vec![button_at(moved, PointerButton::Primary, false)]);
        assert!(press.selection.is_none() && press.transform.is_none());
        assert!(release.selection.is_none() && release.transform.is_none());
        assert_eq!(harness.viewport.editor_world_transform(), camera);
        assert_eq!(harness.loaded.snapshot().unwrap(), harness.document);
        assert!(harness.loaded.scene.helper_batches().is_empty());
    }

    #[tokio::test]
    async fn helper_visibility_is_reversible_and_does_not_edit_the_scene() {
        let session =
            crate::scene::session::EditorSession::new(std::path::PathBuf::from(".")).unwrap();
        let document = session.document;
        let mut loaded =
            crate::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
                .await
                .unwrap();
        let selected = document
            .nodes
            .iter()
            .find(|node| node.name.as_deref() == Some("Box"))
            .map(|node| node.id.as_str())
            .unwrap();
        let mut viewport = Viewport::default();
        let context = Context::default();
        let rect = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        for (visible, grid, bounds) in [
            (true, true, true),
            (true, false, true),
            (true, true, false),
            (false, true, true),
            (true, true, true),
        ] {
            viewport.set_helper_visibility(visible, grid, bounds);
            viewport.update(
                &mut loaded,
                Some(selected),
                &document,
                &context,
                rect,
                [800, 600],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                false,
            );
            let batches = loaded.scene.helper_batches();
            if visible {
                assert_eq!(!batches[0].primitives.is_empty(), grid);
                assert_eq!(batches[0].depth_mode, HelperDepthMode::Scene);
                assert_eq!(!batches[1].primitives.is_empty(), bounds);
                assert!(
                    batches.len() > 2,
                    "helper toggles must keep the transform gizmo"
                );
            } else {
                assert!(
                    batches.is_empty(),
                    "Play must clear previously rendered helpers"
                );
            }
            assert_eq!(loaded.snapshot().unwrap(), document);
        }
    }

    #[tokio::test]
    async fn editor_camera_inherits_aa_with_independent_pose_and_continuous_taa() {
        let mut authored = Camera::new_perspective(30.0, 2.0, 0.3);
        authored.set_aa_mode(AntiAliasingMode::taa());
        let mut loaded = camera_scene(&authored).await;
        let document = loaded.snapshot().unwrap();
        let mut viewport = Viewport::default();
        let pose = viewport.editor_world_transform();
        let rect = Rect::from_min_size(egui::pos2(200.0, 80.0), egui::vec2(800.0, 600.0));
        let context = Context::default();
        let mut camera_id = None;
        let mut jitters = std::collections::BTreeSet::new();
        let mut ray = None;
        for frame in 0..8 {
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1200.0, 900.0),
                    )),
                    focused: true,
                    time: Some(f64::from(frame) / 60.0),
                    ..Default::default()
                },
                |_| {},
            );
            viewport.update(
                &mut loaded,
                None,
                &document,
                &context,
                rect,
                [1200, 900],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                true,
            );
            let snapshot = submitted_camera(&mut viewport);
            assert!(snapshot.aa_mode.is_taa());
            assert_eq!(snapshot.camera_cut, u32::from(frame == 0));
            if let Some(previous) = camera_id {
                assert_eq!(snapshot.camera_id, previous);
            }
            camera_id = Some(snapshot.camera_id);
            jitters.insert((snapshot.jitter.x.to_bits(), snapshot.jitter.y.to_bits()));
            let current_ray = viewport.view.unwrap().ray(Vec2::new(600.0, 380.0)).unwrap();
            if let Some(previous) = ray {
                assert_eq!(current_ray, previous);
            }
            ray = Some(current_ray);
            assert_eq!(viewport.editor_world_transform(), pose);
            assert!((snapshot.near - 0.05).abs() < f32::EPSILON);
        }
        assert_eq!(jitters.len(), 8);
        assert_eq!(loaded.snapshot().unwrap(), document);
        let settings = crate::viewport::settings::EditorCameraSettings {
            inherit_scene_aa: false,
            anti_aliasing: myth_scene_io::AntiAliasingDocument::Msaa { samples: 4 },
            fov_degrees: 60.0,
            near: 0.2,
        };
        viewport.set_editor_camera_settings(settings);
        viewport.update(
            &mut loaded,
            None,
            &document,
            &context,
            rect,
            [1200, 900],
            1.0,
            GizmoMode::Translate,
            GizmoSpace::World,
            true,
        );
        let snapshot = submitted_camera(&mut viewport);
        assert_eq!(snapshot.aa_mode.msaa_sample_count(), 4);
        assert!(!snapshot.aa_mode.is_taa());
        assert_eq!(snapshot.camera_cut, 1);
        assert_eq!(viewport.editor_world_transform(), pose);
        assert_eq!(loaded.snapshot().unwrap(), document);
    }

    async fn camera_scene(camera: &Camera) -> LoadedScene {
        let mut node = myth::scene_io::NodeDocument::new("camera");
        node.camera = Some(CameraDocument::from_runtime(camera).unwrap());
        let document = SceneDocument {
            nodes: vec![node],
            roots: vec!["camera".into()],
            active_camera: Some("camera".into()),
            ..SceneDocument::default()
        };
        crate::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn scene_preview_advances_taa_history_with_correct_full_window_jitter_and_stable_picking()
    {
        for mut camera in [
            Camera::new_perspective(60.0, 2.0, 0.1),
            Camera::new_orthographic(2.0, 2.0, 0.1, 100.0),
        ] {
            camera.set_aa_mode(AntiAliasingMode::taa_fxaa());
            let mut loaded = camera_scene(&camera).await;
            let handle = loaded.node("camera").unwrap();
            let untouched = format!("{:?}", loaded.scene.cameras[handle]);
            let panel = Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(400.0, 300.0));
            let mut viewport = Viewport::default();
            viewport.set_camera_view(CameraView::ActiveScene);
            let mut previous_jitter = None;
            let mut previous_ray: Option<myth::gizmos::HelperRay> = None;
            let mut camera_id = None;
            for frame in 0..6 {
                assert!(viewport.refresh_scene_camera(&mut loaded, panel, [1200, 900], 1.5));
                let snapshot = submitted_camera(&mut viewport);
                assert_eq!(snapshot.camera_cut, u32::from(frame == 0));
                assert!(snapshot.aa_mode.is_taa() && snapshot.aa_mode.is_fxaa());
                if let Some(previous) = previous_jitter {
                    assert_ne!(snapshot.jitter, previous);
                }
                previous_jitter = Some(snapshot.jitter);
                if let Some(previous) = camera_id {
                    assert_eq!(snapshot.camera_id, previous);
                }
                camera_id = Some(snapshot.camera_id);
                // Projection and renderer jitter must use the same full-window
                // coordinate system, including letterboxing and Retina scale.
                let point = Vec4::new(0.3, -0.2, -5.0, 1.0);
                let raster = snapshot.projection_matrix * point;
                let clean = snapshot.unjittered_projection * point;
                let observed = (raster / raster.w - clean / clean.w).truncate().truncate();
                assert!(observed.abs_diff_eq(snapshot.jitter, 2.0e-7));
                let pixel_jitter = snapshot.jitter * Vec2::new(1200.0, 900.0) * 0.5;
                assert!(pixel_jitter.abs().cmple(Vec2::splat(0.5)).all());
                let content = viewport.content_rect().unwrap();
                let point = Vec2::new(content.center().x + 30.0, content.center().y) * 1.5;
                let ray = viewport.view.unwrap().ray(point).unwrap();
                if let Some(previous) = previous_ray {
                    assert!(ray.origin.abs_diff_eq(previous.origin, 1.0e-6));
                    assert!(ray.direction.abs_diff_eq(previous.direction, 1.0e-6));
                }
                previous_ray = Some(ray);
            }
            // Includes the source's private temporal/cut/matrix state as well
            // as authored lens settings: editor extraction consumes none of it.
            assert_eq!(format!("{:?}", loaded.scene.cameras[handle]), untouched);
        }
    }

    #[tokio::test]
    async fn repeated_viewport_preparation_does_not_advance_unsubmitted_camera() {
        let mut camera = Camera::new_perspective(60.0, 2.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        let mut loaded = camera_scene(&camera).await;
        let panel = Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(400.0, 300.0));
        let mut viewport = Viewport::default();
        viewport.set_camera_view(CameraView::ActiveScene);
        assert!(viewport.refresh_scene_camera(&mut loaded, panel, [1200, 900], 1.5));
        let first = viewport.render_camera().unwrap();
        assert!(viewport.refresh_scene_camera(&mut loaded, panel, [1200, 900], 1.5));
        let retried = viewport.render_camera().unwrap();
        assert_eq!(first.jitter, retried.jitter);
        assert_eq!(retried.camera_cut, 1);
        assert_eq!(viewport.render_view.submission_serial(), 0);
        assert!(viewport.render_view.commit());
        assert!(viewport.refresh_scene_camera(&mut loaded, panel, [1200, 900], 1.5));
        let after_submission = viewport.render_camera().unwrap();
        assert_ne!(after_submission.jitter, retried.jitter);
        assert_eq!(after_submission.camera_cut, 0);
    }

    #[tokio::test]
    async fn scene_preview_resets_history_for_layout_lens_aa_and_camera_changes() {
        let mut camera = Camera::new_perspective(60.0, 2.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        let mut loaded = camera_scene(&camera).await;
        let handle = loaded.node("camera").unwrap();
        let panel = Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(400.0, 300.0));
        let mut viewport = Viewport::default();
        viewport.set_camera_view(CameraView::ActiveScene);
        let sample = |viewport: &mut Viewport, loaded: &mut LoadedScene, panel, size, ppp| {
            assert!(viewport.refresh_scene_camera(loaded, panel, size, ppp));
            submitted_camera(viewport)
        };
        assert_eq!(
            sample(&mut viewport, &mut loaded, panel, [1200, 900], 1.5).camera_cut,
            1
        );
        assert_eq!(
            sample(&mut viewport, &mut loaded, panel, [1200, 900], 1.5).camera_cut,
            0
        );
        let moved = panel.translate(egui::vec2(10.0, 0.0));
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1200, 900], 1.5).camera_cut,
            1
        );
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1200, 900], 1.5).camera_cut,
            0
        );
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.5).camera_cut,
            1
        );
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_cut,
            1
        );
        viewport.set_camera_aspect(CameraAspect::Viewport);
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_cut,
            1
        );
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_cut,
            0
        );
        loaded
            .scene
            .cameras
            .get_mut(handle)
            .unwrap()
            .set_fov(45.0_f32.to_radians());
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_cut,
            1
        );
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_cut,
            0
        );
        for mode in [
            AntiAliasingMode::msaa(),
            AntiAliasingMode::fxaa(),
            AntiAliasingMode::msaa_fxaa(),
            AntiAliasingMode::taa_fxaa(),
        ] {
            loaded
                .scene
                .cameras
                .get_mut(handle)
                .unwrap()
                .set_aa_mode(mode);
            let snapshot = sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0);
            assert_eq!(snapshot.camera_cut, 1);
            assert_eq!(
                snapshot.aa_mode.msaa_sample_count(),
                mode.msaa_sample_count()
            );
            assert_eq!(snapshot.aa_mode.is_fxaa(), mode.is_fxaa());
            assert_eq!(snapshot.aa_mode.is_taa(), mode.is_taa());
            if !mode.is_taa() {
                assert_eq!(snapshot.jitter, Vec2::ZERO);
            }
            assert_eq!(
                sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_cut,
                0
            );
        }
        // Returning after editor view or temporarily missing cameras must not
        // reuse a history that was rendered through another projection.
        viewport.set_camera_view(CameraView::Editor);
        viewport.set_camera_view(CameraView::ActiveScene);
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_cut,
            1
        );
        viewport.set_camera_view(CameraView::Camera("missing".into()));
        assert!(!viewport.refresh_scene_camera(&mut loaded, moved, [1400, 900], 1.0));
        viewport.set_camera_view(CameraView::ActiveScene);
        assert_eq!(
            sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_cut,
            1
        );
        let mut replacement = camera_scene(&camera).await;
        let old_id = sample(&mut viewport, &mut loaded, moved, [1400, 900], 1.0).camera_id;
        let snapshot = sample(&mut viewport, &mut replacement, moved, [1400, 900], 1.0);
        assert_eq!(snapshot.camera_cut, 1);
        assert_eq!(
            snapshot.camera_id, old_id,
            "the same view keeps its identity across scene changes"
        );
    }

    #[tokio::test]
    async fn explicit_seek_invalidation_cuts_once_without_changing_camera_identity_or_source() {
        let mut camera = Camera::new_perspective(60.0, 2.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        let mut loaded = camera_scene(&camera).await;
        let handle = loaded.node("camera").unwrap();
        let untouched = format!("{:?}", loaded.scene.cameras[handle]);
        let authored_settings =
            CameraDocument::from_runtime(&loaded.scene.cameras[handle]).unwrap();
        let panel = Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(400.0, 300.0));
        let mut viewport = Viewport::default();
        viewport.set_camera_view(CameraView::ActiveScene);
        let sample = |viewport: &mut Viewport, loaded: &mut LoadedScene| {
            assert!(viewport.refresh_scene_camera(loaded, panel, [1200, 900], 1.5));
            assert_eq!(
                CameraDocument::from_runtime(&loaded.scene.cameras[handle]).unwrap(),
                authored_settings
            );
            submitted_camera(viewport)
        };
        let first = sample(&mut viewport, &mut loaded);
        assert_eq!(first.camera_cut, 1);
        assert_eq!(sample(&mut viewport, &mut loaded).camera_cut, 0);

        // A seek can change animated objects while this camera stays still.
        viewport.invalidate_scene_history();
        let static_seek = sample(&mut viewport, &mut loaded);
        assert_eq!(static_seek.camera_cut, 1);
        assert_eq!(static_seek.camera_id, first.camera_id);
        assert_eq!(static_seek.view_matrix, first.view_matrix);
        let settled = sample(&mut viewport, &mut loaded);
        assert_eq!(settled.camera_cut, 0);
        assert_ne!(settled.jitter, static_seek.jitter);
        assert_eq!(format!("{:?}", loaded.scene.cameras[handle]), untouched);

        // A discontinuous seek smaller than Camera's teleport threshold must
        // also discard history. Ordinary small movements remain continuous.
        loaded
            .scene
            .edit_node_transform(handle, |transform| transform.position.x = 0.1);
        // Scene's transform synchronization updates the source camera's world
        // matrices normally. Compare the fully synchronized source around only
        // viewport refresh/invalidation, not around the deliberate scene edit.
        loaded.scene.update_matrix_world();
        let after_move = format!("{:?}", loaded.scene.cameras[handle]);
        assert_eq!(sample(&mut viewport, &mut loaded).camera_cut, 0);
        assert_eq!(format!("{:?}", loaded.scene.cameras[handle]), after_move);
        loaded
            .scene
            .edit_node_transform(handle, |transform| transform.position.x = 0.2);
        loaded.scene.update_matrix_world();
        let after_seek = format!("{:?}", loaded.scene.cameras[handle]);
        viewport.invalidate_scene_history();
        let moved_seek = sample(&mut viewport, &mut loaded);
        assert_eq!(moved_seek.camera_cut, 1);
        assert_eq!(moved_seek.camera_id, first.camera_id);
        assert_eq!(sample(&mut viewport, &mut loaded).camera_cut, 0);
        assert_eq!(format!("{:?}", loaded.scene.cameras[handle]), after_seek);
    }

    #[test]
    fn repeated_camera_view_selection_does_not_interrupt_editor_navigation() {
        let mut viewport = Viewport {
            navigation: Some(Navigation::Orbit),
            ..Viewport::default()
        };
        viewport.set_camera_view(CameraView::Editor);
        assert!(matches!(viewport.navigation, Some(Navigation::Orbit)));
        viewport.set_camera_view(CameraView::ActiveScene);
        assert!(viewport.navigation.is_none());
    }

    #[tokio::test]
    async fn scene_camera_tracks_runtime_parent_and_preserves_editor_pose_and_lens() {
        use myth::scene_io::{CameraDocument, NodeDocument};
        let mut document = SceneDocument::default();
        let mut parent = NodeDocument::new("parent");
        parent.children.push("camera".into());
        let mut node = NodeDocument::new("camera");
        node.transform.translation = [0.0, 0.0, 5.0];
        node.camera =
            Some(CameraDocument::from_runtime(&Camera::new_perspective(60.0, 2.0, 0.2)).unwrap());
        document.nodes = vec![parent, node];
        document.roots = vec!["parent".into()];
        document.active_camera = Some("camera".into());
        let mut loaded =
            crate::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
                .await
                .unwrap();
        let mut viewport = Viewport::default();
        let original_pose = viewport.editor_world_transform();
        let panel = Rect::from_min_size(egui::pos2(100.0, 80.0), egui::vec2(600.0, 600.0));
        let ctx = Context::default();
        viewport.set_camera_view(CameraView::ActiveScene);
        let update = |viewport: &mut Viewport, loaded: &mut LoadedScene| {
            viewport.update(
                loaded,
                Some("camera"),
                &document,
                &ctx,
                panel,
                [1600, 1600],
                2.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                true,
            )
        };
        let event = update(&mut viewport, &mut loaded);
        assert!(event.transform.is_none() && event.selection.is_none());
        assert!(loaded.scene.helper_batches().is_empty());
        let first = submitted_camera(&mut viewport);
        assert!(
            first
                .position
                .abs_diff_eq(glam::Vec3A::new(0.0, 0.0, 5.0), 1.0e-5)
        );
        assert_eq!(
            viewport.content_rect().unwrap().size(),
            egui::vec2(600.0, 300.0)
        );
        let center = viewport.content_rect().unwrap().center();
        let ray = viewport
            .view
            .unwrap()
            .ray(Vec2::new(center.x, center.y) * 2.0)
            .unwrap();
        assert!(ray.direction.dot(-Vec3::Z) > 0.99999);
        let parent = loaded.node("parent").unwrap();
        loaded.scene.edit_node_transform(parent, |value| {
            value.position.x = 7.0;
        });
        update(&mut viewport, &mut loaded);
        let moved = submitted_camera(&mut viewport);
        assert!(
            moved
                .position
                .abs_diff_eq(glam::Vec3A::new(7.0, 0.0, 5.0), 1.0e-5)
        );
        let handle = loaded.node("camera").unwrap();
        assert_eq!(
            CameraDocument::from_runtime(&loaded.scene.cameras[handle]).unwrap(),
            document.nodes[1].camera.clone().unwrap()
        );
        viewport.set_camera_aspect(CameraAspect::Viewport);
        update(&mut viewport, &mut loaded);
        assert_eq!(viewport.content_rect(), Some(panel));
        viewport.set_camera_view(CameraView::Editor);
        update(&mut viewport, &mut loaded);
        assert!(
            viewport
                .editor_world_transform()
                .abs_diff_eq(original_pose, 1.0e-5)
        );
        assert_eq!(
            loaded.scene.helper_batches()[0].depth_mode,
            HelperDepthMode::Scene
        );
        assert_eq!(
            loaded.scene.helper_batches()[1].depth_mode,
            HelperDepthMode::Overlay
        );
        viewport.set_camera_view(CameraView::Camera("missing".into()));
        update(&mut viewport, &mut loaded);
        assert!(viewport.camera_status().is_some());
        assert!(viewport.render_camera().is_some());
    }

    #[tokio::test]
    async fn orthographic_scene_camera_preview_preserves_parallel_rays_and_clipping_planes() {
        use myth::scene_io::{CameraDocument, NodeDocument};
        let mut document = SceneDocument::default();
        let mut node = NodeDocument::new("camera");
        node.transform.translation = [0.0, 0.0, 5.0];
        node.camera = Some(
            CameraDocument::from_runtime(&Camera::new_orthographic(2.0, 2.0, 0.25, 100.0)).unwrap(),
        );
        document.nodes.push(node);
        document.roots.push("camera".into());
        document.active_camera = Some("camera".into());
        let mut loaded =
            crate::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
                .await
                .unwrap();
        let mut viewport = Viewport::default();
        viewport.set_camera_view(CameraView::ActiveScene);
        let panel = Rect::from_min_size(egui::pos2(80.0, 50.0), egui::vec2(600.0, 500.0));
        assert!(viewport.refresh_scene_camera(&mut loaded, panel, [800, 700], 1.0));
        let view = viewport.view.unwrap();
        let content = viewport.content_rect().unwrap();
        let center = Vec2::new(content.center().x, content.center().y);
        let a = view.ray(center).unwrap();
        let b = view.ray(center + Vec2::new(100.0, 0.0)).unwrap();
        assert!(a.direction.abs_diff_eq(b.direction, 1.0e-5));
        assert!((b.origin.x - a.origin.x).abs() > 0.1);
        let snapshot = submitted_camera(&mut viewport);
        assert!((snapshot.near - 0.25).abs() < f32::EPSILON);
        assert!((snapshot.far - 100.0).abs() < f32::EPSILON);
        assert!(
            snapshot
                .position
                .abs_diff_eq(glam::Vec3A::new(0.0, 0.0, 5.0), 1.0e-5)
        );
    }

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
