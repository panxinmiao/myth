//! Native Mesh helper/manipulation demo; no external assets or Gaussian feature.
//!
//! Run: cargo run --example gizmo_helpers --no-default-features --features winit
//! W/E/R/B: translate / rotate / uniform scale / local box bounds.
//! L: world/local axes. Shift: snap. Esc: cancel. Ctrl+Z / Ctrl+Y: undo/redo
//! (Ctrl+Shift+Z also redoes). Drag empty space to orbit; right drag pans;
//! wheel zooms. Focus loss, cursor exit, resize, and lifecycle changes cancel.
//!
//! The host owns a transform and local bounds. It maps an ordinary unit-box
//! Mesh into those bounds, so B visibly resizes the box without a crop shader.
//! Each drag owns one before/after history entry. Every preview applies the
//! absolute gizmo delta to the frozen host snapshot; cancel restores it exactly.

use myth::gizmos::*;
use myth::prelude::*;
use myth::resources::input::{Input, Key};
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

const TARGET_ID: u64 = 1;
const HISTORY_LIMIT: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Snapshot {
    transform: GizmoTransform,
    bounds: GizmoBounds,
}

impl Snapshot {
    fn preview(self, delta: GizmoDelta) -> Self {
        Self {
            transform: if delta.translation == Vec3::ZERO
                && delta.rotation == Quat::IDENTITY
                && delta.scale == 1.0
            {
                self.transform
            } else {
                delta.apply_transform(self.transform)
            },
            bounds: delta.bounds.unwrap_or(self.bounds),
        }
    }

    fn config(self, mode: GizmoMode, space: GizmoSpace, dpr: f32) -> GizmoConfig {
        GizmoConfig {
            target_id: TARGET_ID,
            mode,
            space,
            transform: self.transform,
            pivot: self
                .transform
                .matrix()
                .transform_point3(self.bounds.center()),
            bounds: Some(self.bounds),
            style: GizmoStyle {
                pixels_per_point: dpr,
                radius_points: 110.0,
                ..GizmoStyle::default()
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Edit {
    before: Snapshot,
    after: Snapshot,
}

/// Application transaction state, deliberately separate from scene and gizmo.
struct History {
    current: Snapshot,
    before: Option<Snapshot>,
    undo: Vec<Edit>,
    redo: Vec<Edit>,
}

impl History {
    fn accept(&mut self, event: GizmoEvent) {
        assert_eq!(event.target_id, TARGET_ID);
        match event.phase {
            GizmoPhase::Begin => self.before = Some(self.current),
            GizmoPhase::Update => {
                if let Some(before) = self.before {
                    self.current = before.preview(event.delta);
                }
            }
            GizmoPhase::Commit => {
                if let Some(before) = self.before.take() {
                    let after = before.preview(event.delta);
                    self.current = after;
                    if before != after {
                        if self.undo.len() == HISTORY_LIMIT {
                            self.undo.remove(0);
                        }
                        self.undo.push(Edit { before, after });
                        self.redo.clear();
                    }
                }
            }
            GizmoPhase::Cancel => {
                if let Some(before) = self.before.take() {
                    // Restore the host snapshot, including exact quaternion
                    // bits and original bounds; do not accumulate inverse edits.
                    self.current = before;
                }
            }
        }
    }

    fn step(&mut self, redo: bool) {
        if self.before.is_some() {
            return;
        }
        if redo {
            if let Some(edit) = self.redo.pop() {
                self.current = edit.after;
                self.undo.push(edit);
            }
        } else if let Some(edit) = self.undo.pop() {
            self.current = edit.before;
            self.redo.push(edit);
        }
    }
}

struct GizmoHelpers {
    mesh: NodeHandle,
    orbit: OrbitControls,
    history: History,
    gizmo: Gizmo,
    mode: GizmoMode,
    space: GizmoSpace,
    pointer: Vec2,
    drag_view: Option<HelperView>,
    block_until_release: bool,
    block_orbit_frame: bool,
}

impl GizmoHelpers {
    fn configure(&mut self, window: &dyn Window) {
        if !self.gizmo.is_dragging() {
            self.gizmo
                .set_config(self.history.current.config(
                    self.mode,
                    self.space,
                    window.scale_factor(),
                ))
                .expect("host supplies a valid idle configuration");
        }
    }

    fn apply_to_scene(&self, engine: &mut Engine) {
        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            let state = self.history.current;
            // The box Mesh and camera are root nodes, so these TRS values are
            // world-space. A parented host would convert through its parent.
            let _ = scene.edit_node_transform(self.mesh, |transform| {
                transform.position = state
                    .transform
                    .matrix()
                    .transform_point3(state.bounds.center());
                transform.rotation = state.transform.rotation;
                transform.scale =
                    state.transform.scale * (state.bounds.maximum - state.bounds.minimum);
            });
        }
    }

    fn helper_view(engine: &Engine, window: &dyn Window) -> Option<HelperView> {
        let scene = engine.scene_manager.active_scene()?;
        let (transform, camera) = scene.main_camera_bundle()?;
        // Read fresh root-camera TRS: AppHandler::update precedes the engine's
        // world-matrix flush, so the cached camera view can be a frame stale.
        let world = Affine3A::from_scale_rotation_translation(
            transform.scale,
            transform.rotation,
            transform.position,
        );
        HelperView::new(
            camera.unjittered_view_projection_for_world(&world)?,
            window.inner_size(),
        )
    }

    fn accept(&mut self, event: GizmoEvent, engine: &mut Engine) {
        self.history.accept(event);
        self.apply_to_scene(engine);
    }

    fn cancel(&mut self, engine: &mut Engine, window: &dyn Window) {
        if let Some(event) = self.gizmo.finish(false) {
            self.accept(event, engine);
            self.block_until_release = true;
            self.block_orbit_frame = true;
        }
        self.drag_view = None;
        self.configure(window);
    }

    fn snap(input: &Input) -> bool {
        input.get_key(Key::ShiftLeft) || input.get_key(Key::ShiftRight)
    }

    fn update_drag(&mut self, engine: &mut Engine) {
        if let Some(event) = self.gizmo.update(self.pointer, Self::snap(&engine.input)) {
            self.accept(event, engine);
        }
    }

    fn refresh_title(&self, window: &dyn Window) {
        window.set_title(&format!(
            "Mesh gizmos | {:?} / {:?} | W/E/R/B tools, L space, Shift snap, Esc cancel | Ctrl+Z/Y ({}/{})",
            self.mode, self.space, self.history.undo.len(), self.history.redo.len(),
        ));
    }
}

impl AppHandler for GizmoHelpers {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let state = Snapshot {
            transform: GizmoTransform {
                translation: Vec3::ZERO,
                rotation: Quat::from_rotation_y(0.35) * Quat::from_rotation_z(0.15),
                scale: Vec3::new(1.3, 0.8, 1.0),
            },
            bounds: GizmoBounds {
                minimum: -Vec3::ONE,
                maximum: Vec3::ONE,
            },
        };
        let image = engine.assets.images.add(Image::checkerboard(256, 256, 32));
        let texture = engine
            .assets
            .textures
            .add(Texture::new_2d(Some("gizmo checker"), image));
        let scene = engine.scene_manager.create_active();
        let mesh = scene.spawn_box(
            1.0,
            1.0,
            1.0,
            UnlitMaterial::new(Vec4::new(0.55, 0.8, 1.0, 1.0)).with_map(texture),
            &engine.assets,
        );
        let size = window.inner_size();
        let camera = scene.add_camera(Camera::new_perspective(45.0, size.x / size.y.max(1.0), 0.1));
        let eye = Vec3::new(5.0, 3.5, 7.0);
        scene
            .edit_node(camera)
            .set_position(eye.x, eye.y, eye.z)
            .look_at(Vec3::ZERO);
        scene.active_camera = Some(camera);
        let mut orbit = OrbitControls::new(eye, Vec3::ZERO);
        // Suppressing Orbit calls must also suppress residual camera motion.
        orbit.enable_damping = false;
        let mode = GizmoMode::Translate;
        let space = GizmoSpace::World;
        let app = Self {
            mesh,
            orbit,
            history: History {
                current: state,
                before: None,
                undo: Vec::new(),
                redo: Vec::new(),
            },
            gizmo: Gizmo::new(state.config(mode, space, window.scale_factor())).unwrap(),
            mode,
            space,
            pointer: Vec2::splat(-1.0),
            drag_view: None,
            block_until_release: false,
            block_orbit_frame: false,
        };
        app.apply_to_scene(engine);
        app.refresh_title(window);
        println!("W move | E rotate | R uniform scale | B box bounds | L world/local | Shift snap");
        println!(
            "Left drag a handle to edit; empty-space drag orbits; right drag pans; wheel zooms."
        );
        println!("Esc cancels; Ctrl+Z undoes; Ctrl+Y / Ctrl+Shift+Z redoes. Focus/resize cancels.");
        app
    }

    fn on_event(
        &mut self,
        engine: &mut Engine,
        window: &dyn Window,
        event: &dyn std::any::Any,
    ) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        match event {
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => {
                self.cancel(engine, window);
                // The backend releases held buttons on these boundaries.
                self.block_until_release = false;
                self.pointer = Vec2::splat(-1.0);
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.cancel(engine, window);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.pointer = Vec2::new(position.x as f32, position.y as f32);
                // Process every cursor event so rotation can cross +/-pi more
                // than once between rendered frames. Keep engine cursor input
                // current; the captured left press never reaches Orbit.
                if self.gizmo.is_dragging() {
                    self.update_drag(engine);
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                if *state == ElementState::Released {
                    let captured = self.gizmo.is_dragging() || self.block_until_release;
                    if self.gizmo.is_dragging() {
                        self.update_drag(engine);
                        if let Some(event) = self.gizmo.finish(true) {
                            self.accept(event, engine);
                        }
                        self.drag_view = None;
                        self.configure(window);
                    }
                    self.block_until_release = false;
                    self.block_orbit_frame |= captured;
                    self.refresh_title(window);
                    return captured;
                }
                if self.block_until_release {
                    return true;
                }
                self.configure(window);
                if let Some(view) = Self::helper_view(engine, window)
                    && let Some(event) = self.gizmo.begin(view, self.pointer)
                {
                    self.drag_view = Some(view);
                    self.block_orbit_frame = true;
                    self.accept(event, engine);
                    // Arbitration happens before the backend injects a left
                    // press into engine.input and before Orbit's frame update.
                    return true;
                }
            }
            WindowEvent::MouseWheel { .. }
                if self.gizmo.is_dragging() || self.block_until_release =>
            {
                return true;
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return false;
                };
                if code == KeyCode::Escape {
                    self.cancel(engine, window);
                    self.refresh_title(window);
                    return true;
                }
                let control = engine.input.get_key(Key::ControlLeft)
                    || engine.input.get_key(Key::ControlRight);
                // Tool/space/history changes wait for the current transaction
                // to finish; the engine also rejects configuration while busy.
                if self.gizmo.is_dragging() {
                    return matches!(
                        code,
                        KeyCode::KeyW
                            | KeyCode::KeyE
                            | KeyCode::KeyR
                            | KeyCode::KeyB
                            | KeyCode::KeyL
                            | KeyCode::KeyZ
                            | KeyCode::KeyY
                    );
                }
                match code {
                    KeyCode::KeyZ if control => self.history.step(Self::snap(&engine.input)),
                    KeyCode::KeyY if control => self.history.step(true),
                    KeyCode::KeyW => self.mode = GizmoMode::Translate,
                    KeyCode::KeyE => self.mode = GizmoMode::Rotate,
                    KeyCode::KeyR => self.mode = GizmoMode::Scale,
                    KeyCode::KeyB => self.mode = GizmoMode::Bounds,
                    KeyCode::KeyL => {
                        self.space = if self.space == GizmoSpace::World {
                            GizmoSpace::Local
                        } else {
                            GizmoSpace::World
                        }
                    }
                    _ => return false,
                }
                self.apply_to_scene(engine);
                self.configure(window);
                self.refresh_title(window);
                return true;
            }
            _ => {}
        }
        false
    }

    fn on_lifecycle_changed(
        &mut self,
        engine: &mut Engine,
        window: &dyn Window,
        event: AppLifecycleEvent,
    ) {
        if event.current != AppLifecycleState::Active {
            self.cancel(engine, window);
            self.block_until_release = false;
            self.pointer = Vec2::splat(-1.0);
        }
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        if !engine.input.is_focused() || engine.input.focus_lost_this_frame() {
            self.cancel(engine, window);
        }
        let view = Self::helper_view(engine, window);
        if self.drag_view.is_some() && self.drag_view != view {
            // Frozen-view drags cannot be silently rebased onto a new camera.
            self.cancel(engine, window);
        }
        if self.gizmo.is_dragging() {
            // Also responds to Shift press/release without cursor movement.
            self.update_drag(engine);
        }
        let block_this_frame = std::mem::take(&mut self.block_orbit_frame);
        let suppress_orbit = self.gizmo.is_dragging()
            || self.block_until_release
            || block_this_frame
            || !engine.input.is_focused();
        if !suppress_orbit && let Some(scene) = engine.scene_manager.active_scene_mut() {
            let _ = scene.edit_main_camera_bundle(|transform, camera| {
                self.orbit
                    .update(transform, &engine.input, camera.fov(), frame.dt);
            });
        }
        self.configure(window);
        let Some(view) = Self::helper_view(engine, window) else {
            if let Some(scene) = engine.scene_manager.active_scene_mut() {
                scene.clear_helper_batches();
            }
            return;
        };
        let hover = self.gizmo.hit_test(&view, self.pointer);
        let mut reference = HelperBatch::default();
        reference.grid(
            Mat4::from_translation(Vec3::new(0.0, -1.4, 0.0)),
            8,
            0.5,
            Vec4::new(0.35, 0.45, 0.55, 0.2),
            window.scale_factor(),
        );
        if self.mode != GizmoMode::Bounds {
            let state = self.history.current;
            reference.wire_box(
                state.bounds.minimum,
                state.bounds.maximum,
                state.transform.matrix(),
                Vec4::new(0.9, 0.7, 0.25, 0.7),
                1.5 * window.scale_factor(),
            );
        }
        if let Some(scene) = engine.scene_manager.active_scene_mut() {
            scene.replace_helper_batches(vec![reference, self.gizmo.draw(&view, hover)]);
        }
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    let app = App::new().with_title("Native Mesh gizmos");
    #[cfg(not(target_arch = "wasm32"))]
    let app = app.with_inner_size(1280, 800);
    app.run::<GizmoHelpers>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history() -> History {
        History {
            current: Snapshot {
                transform: GizmoTransform {
                    rotation: Quat::from_rotation_y(0.35) * Quat::from_rotation_z(0.15),
                    scale: Vec3::new(1.3, 0.8, 1.0),
                    ..GizmoTransform::default()
                },
                bounds: GizmoBounds {
                    minimum: -Vec3::ONE,
                    maximum: Vec3::ONE,
                },
            },
            before: None,
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }

    fn event(phase: GizmoPhase, translation: f32) -> GizmoEvent {
        GizmoEvent {
            target_id: TARGET_ID,
            phase,
            handle: GizmoHandle::Axis(0),
            delta: GizmoDelta {
                translation: Vec3::X * translation,
                rotation: Quat::IDENTITY,
                scale: 1.0,
                pivot: Vec3::ZERO,
                bounds: None,
            },
        }
    }

    #[test]
    fn many_previews_commit_one_transaction_and_undo_redo_restore_snapshots() {
        let mut history = history();
        let original = history.current;
        history.accept(event(GizmoPhase::Begin, 0.0));
        for amount in [0.2, 0.5, 0.3] {
            history.accept(event(GizmoPhase::Update, amount));
            assert_eq!(history.current.transform.translation, Vec3::X * amount);
        }
        assert!(history.undo.is_empty());
        history.step(false);
        assert_eq!(history.current.transform.translation, Vec3::X * 0.3);
        history.accept(event(GizmoPhase::Commit, 0.3));
        let committed = history.current;
        assert_eq!(history.undo.len(), 1);
        history.step(false);
        assert_eq!(history.current, original);
        history.step(true);
        assert_eq!(history.current, committed);
    }

    #[test]
    fn cancel_restores_original_bounds_and_rotation_without_a_history_entry() {
        let mut history = history();
        let original = history.current;
        history.accept(event(GizmoPhase::Begin, 0.0));
        let mut update = event(GizmoPhase::Update, 0.5);
        update.delta.rotation = Quat::from_rotation_x(0.73);
        update.delta.scale = 1.25;
        update.delta.bounds = Some(GizmoBounds {
            minimum: -Vec3::ONE,
            maximum: Vec3::new(1.5, 1.0, 1.0),
        });
        history.accept(update);
        assert_ne!(history.current, original);
        history.accept(event(GizmoPhase::Cancel, 0.0));
        assert_eq!(history.current, original);
        assert!(history.undo.is_empty());
        assert!(history.redo.is_empty());
    }

    #[test]
    fn no_op_and_canceled_edits_preserve_redo_but_new_commit_replaces_it() {
        let mut history = history();
        let original = history.current;
        history.accept(event(GizmoPhase::Begin, 0.0));
        history.accept(event(GizmoPhase::Commit, 0.0));
        assert!(history.undo.is_empty());
        assert_eq!(history.current, original);
        history.accept(event(GizmoPhase::Begin, 0.0));
        history.accept(event(GizmoPhase::Commit, 0.5));
        history.step(false);
        assert_eq!(history.redo.len(), 1);
        history.accept(event(GizmoPhase::Begin, 0.0));
        history.accept(event(GizmoPhase::Update, 0.3));
        history.accept(event(GizmoPhase::Cancel, 0.0));
        assert_eq!(history.redo.len(), 1);
        history.accept(event(GizmoPhase::Begin, 0.0));
        history.accept(event(GizmoPhase::Commit, 0.0));
        assert_eq!(history.redo.len(), 1);
        history.accept(event(GizmoPhase::Begin, 0.0));
        history.accept(event(GizmoPhase::Commit, -0.2));
        assert!(history.redo.is_empty());
        assert_eq!(history.undo.len(), 1);
    }
}
