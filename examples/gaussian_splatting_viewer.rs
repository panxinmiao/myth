//! [gallery]
//! name = "3D Gaussian Splatting Viewer"
//! category = "Gaussian Splatting"
//! description = "Interactive 3DGS viewer with optional voxel collision and Walk navigation."
//! order = 520
//! features = ["3dgs-full"]
//!

#![allow(clippy::doc_link_with_quotes)] // Gallery metadata is parsed from this doc block.

use std::any::Any;
#[cfg(target_arch = "wasm32")]
use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};

use myth::prelude::*;
use myth::{GaussianAsset, GaussianCloudHandle, VoxelCollisionHandle};
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
use winit::event::WindowEvent;

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

const DEFAULT_CLOUD_NAME: &str = "point_cloud.npz";
const WALK_PICK_MAX_DISTANCE: f32 = 10_000.0;
const WALK_CLICK_DRAG_THRESHOLD: f32 = 6.0;
const WALK_FOV: f32 = 90.0_f32.to_radians();
const WALK_SPAWN_POLICY: VoxelWalkSpawnPolicy = VoxelWalkSpawnPolicy {
    search_radius: 1.0,
    max_search_samples: 10_000,
};

#[cfg(not(target_arch = "wasm32"))]
const CLOUD_PICKER_LABEL: &str = "Open .npz / .ply / .spz / .sog / lod-meta.json...";
#[cfg(target_arch = "wasm32")]
const CLOUD_PICKER_LABEL: &str = "Open .npz / .ply / .spz / .sog...";

#[cfg(not(target_arch = "wasm32"))]
const CLOUD_FILTER_EXTENSIONS: &[&str] = &["npz", "ply", "spz", "sog", "json"];
#[cfg(target_arch = "wasm32")]
const CLOUD_FILTER_EXTENSIONS: &[&str] = &["npz", "ply", "spz", "sog"];
#[cfg(not(target_arch = "wasm32"))]
const VOXEL_FILTER_EXTENSIONS: &[&str] = &["json", "zip"];
#[cfg(target_arch = "wasm32")]
const VOXEL_FILTER_EXTENSIONS: &[&str] = &["zip"];

#[derive(Debug, Clone)]
enum LoadingState {
    Idle,
    Loading(String),
    Error(String),
}

#[derive(Debug, Clone, Copy)]
enum CloudFormat {
    Npz,
    Ply,
    Spz,
    Sog,
}

impl CloudFormat {
    fn from_name(name: &str) -> Option<Self> {
        match name
            .rsplit('.')
            .next()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("npz") => Some(Self::Npz),
            Some("ply") => Some(Self::Ply),
            Some("spz") => Some(Self::Spz),
            Some("sog") => Some(Self::Sog),
            _ => None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn from_path(path: &Path) -> Option<Self> {
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("lod-meta.json"))
        {
            return Some(Self::Sog);
        }
        path.extension()
            .and_then(|ext| ext.to_str())
            .and_then(Self::from_name)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_from_path(self, assets: &AssetServer, path: String) -> GaussianCloudHandle {
        match self {
            Self::Npz => assets.load_gaussian_npz(path),
            Self::Ply => assets.load_gaussian_ply(path),
            Self::Spz => assets.load_gaussian_spz(path),
            Self::Sog => assets.load_gaussian_sog(path),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn load_from_bytes(
        self,
        assets: &AssetServer,
        data: Vec<u8>,
    ) -> myth::Result<GaussianCloudHandle> {
        let cloud = match self {
            Self::Npz => myth::load_gaussian_npz(Cursor::new(data))?,
            Self::Ply => myth::load_gaussian_ply(Cursor::new(data))?,
            Self::Spz => myth::load_gaussian_spz(Cursor::new(data))?,
            Self::Sog => myth::load_gaussian_sog(Cursor::new(data))?,
        };
        Ok(assets.gaussian_clouds.add(cloud))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NavigationMode {
    Orbit,
    Walk,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WalkInteractionMode {
    PointAndGo,
    Direct,
}

#[derive(Debug, Clone, Copy)]
enum NavigationAction {
    Toggle,
    PickSpawn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CursorCaptureState {
    Released,
    Captured,
    ReleaseFailed,
}

impl CursorCaptureState {
    const fn is_captured(self) -> bool {
        !matches!(self, Self::Released)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VoxelRequest {
    id: u64,
    cloud_dependency: Option<u64>,
}

#[derive(Clone)]
struct PendingCloud {
    request_id: u64,
    name: String,
    handle: GaussianCloudHandle,
}

#[derive(Clone)]
struct PendingVoxel {
    request: VoxelRequest,
    name: String,
    handle: VoxelCollisionHandle,
}

enum ViewerEvent {
    CloudQueued {
        request_id: u64,
        name: String,
        handle: GaussianCloudHandle,
    },
    CloudLoadError {
        request_id: u64,
        error: String,
    },
    CloudCancelled {
        request_id: u64,
    },
    VoxelQueued {
        request: VoxelRequest,
        name: String,
        handle: VoxelCollisionHandle,
    },
    VoxelLoadError {
        request: VoxelRequest,
        error: String,
    },
    VoxelCancelled {
        request: VoxelRequest,
    },
}

struct GaussianSplattingDemo {
    ui_pass: UiPass,
    controls: OrbitControls,
    fps_counter: FpsCounter,
    cloud_node: NodeHandle,
    event_tx: Sender<ViewerEvent>,
    event_rx: Receiver<ViewerEvent>,
    request_serial: u64,
    cloud_request: Option<u64>,
    voxel_request: Option<VoxelRequest>,
    pending_cloud: Option<PendingCloud>,
    current_cloud_name: Option<String>,
    cloud_loading_state: LoadingState,
    pending_voxel: Option<PendingVoxel>,
    voxel_collision: Option<VoxelCollisionHandle>,
    current_voxel_name: Option<String>,
    voxel_loading_state: LoadingState,
    navigation_mode: NavigationMode,
    walk_interaction: WalkInteractionMode,
    walk_controls: Option<WalkControls>,
    walk_target: WalkTargetNavigator,
    walk_click_origin: Option<Vec2>,
    walk_click_motion: f32,
    pick_spawn_active: bool,
    pending_navigation_action: Option<NavigationAction>,
    navigation_invalidated: bool,
    cursor_capture: CursorCaptureState,
    orbit_fov: f32,
    walk_ready: bool,
    collision_transform_error: Option<String>,
    walk_feedback: Option<String>,
}

impl AppHandler for GaussianSplattingDemo {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let wgpu_ctx = engine
            .renderer
            .wgpu_ctx()
            .expect("Renderer not initialized");
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("Expected winit window backend");
        let ui_pass = UiPass::new(&wgpu_ctx.device, wgpu_ctx.surface_view_format, winit_window);

        let scene = engine.scene_manager.create_active();
        let default_path = format!("{ASSET_PATH}3dgs/{DEFAULT_CLOUD_NAME}");
        let cloud_handle = engine.assets.load_gaussian_npz(default_path);
        let cloud_node = scene.add_gaussian_cloud("gaussian_cloud", cloud_handle);

        let camera_pos = Vec3::new(0.0, 2.0, 2.5);
        let target = Vec3::ZERO;
        let cam_node = scene.add_camera(Camera::new_perspective(45.0, 1280.0 / 720.0, 0.1));
        scene
            .edit_node(cam_node)
            .set_position(camera_pos.x, camera_pos.y, camera_pos.z)
            .look_at(target);
        scene.active_camera = Some(cam_node);

        let (event_tx, event_rx) = channel();
        Self {
            ui_pass,
            controls: OrbitControls::new(camera_pos, target),
            fps_counter: FpsCounter::new(),
            cloud_node,
            event_tx,
            event_rx,
            request_serial: 0,
            cloud_request: Some(0),
            voxel_request: None,
            pending_cloud: Some(PendingCloud {
                request_id: 0,
                name: DEFAULT_CLOUD_NAME.to_string(),
                handle: cloud_handle,
            }),
            current_cloud_name: None,
            cloud_loading_state: LoadingState::Loading(DEFAULT_CLOUD_NAME.to_string()),
            pending_voxel: None,
            voxel_collision: None,
            current_voxel_name: None,
            voxel_loading_state: LoadingState::Idle,
            navigation_mode: NavigationMode::Orbit,
            walk_interaction: WalkInteractionMode::PointAndGo,
            walk_controls: None,
            walk_target: WalkTargetNavigator::new(),
            walk_click_origin: None,
            walk_click_motion: 0.0,
            pick_spawn_active: false,
            pending_navigation_action: None,
            navigation_invalidated: false,
            cursor_capture: CursorCaptureState::Released,
            orbit_fov: 45.0_f32.to_radians(),
            walk_ready: false,
            collision_transform_error: None,
            walk_feedback: None,
        }
    }

    fn on_event(&mut self, _engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("Expected winit window backend");

        if let WindowEvent::Resized(size) = event {
            self.ui_pass
                .resize(size.width, size.height, window.scale_factor());
        }

        // Consumed egui events never enter Myth's input adapter, so buttons do
        // not become scene picks, Orbit drags, or Direct-mode capture requests.
        self.ui_pass.handle_input(winit_window, event)
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };

        self.process_load_results(scene, &engine.assets);
        if self.navigation_invalidated {
            self.exit_walk(scene, window);
            self.navigation_invalidated = false;
        }

        let voxel_asset = self
            .voxel_collision
            .and_then(|handle| engine.assets.voxel_collisions.get(handle));
        let voxel_to_world = scene.world_transform(self.cloud_node).map(|node_to_world| {
            node_to_world * playcanvas_voxel_to_gaussian_render_local_transform()
        });
        let walk_query =
            voxel_asset
                .as_deref()
                .zip(voxel_to_world)
                .and_then(
                    |(asset, transform)| match TransformedCollision::new(asset, transform) {
                        Ok(query) => {
                            self.collision_transform_error = None;
                            Some(query)
                        }
                        Err(error) => {
                            self.collision_transform_error = Some(error.to_string());
                            None
                        }
                    },
                );
        self.walk_ready =
            walk_query.is_some() && self.cloud_request.is_none() && self.voxel_request.is_none();

        let pending_navigation_action = self.pending_navigation_action.take();
        let toggle_navigation = engine.input.get_key_down(myth::resources::Key::Tab)
            || matches!(pending_navigation_action, Some(NavigationAction::Toggle));
        let reset_walk = engine.input.get_key_down(myth::resources::Key::R);
        let escape_walk = engine.input.get_key_down(myth::resources::Key::Escape);
        let walk_lost_focus = engine.input.focus_lost_this_frame() || !engine.input.is_focused();
        let cursor_captured_at_frame_start = self.cursor_capture.is_captured();

        if matches!(pending_navigation_action, Some(NavigationAction::PickSpawn)) {
            self.exit_walk(scene, window);
            self.pick_spawn_active = true;
            self.walk_feedback = Some(
                "Spawn selection: click a walkable collision surface; Escape cancels.".to_string(),
            );
        }

        if escape_walk {
            if self.navigation_mode == NavigationMode::Walk {
                self.walk_target.cancel();
                self.enter_point_and_go();
            } else if self.pick_spawn_active {
                self.pick_spawn_active = false;
                self.clear_scene_click();
                self.walk_feedback = Some("Walk spawn selection cancelled.".to_string());
            }
        }
        if self.navigation_mode == NavigationMode::Walk && walk_lost_focus {
            self.walk_target.cancel();
            self.enter_point_and_go();
        }

        if toggle_navigation {
            match self.navigation_mode {
                NavigationMode::Orbit => {
                    if self.walk_ready
                        && let Some(query) = walk_query.as_ref()
                    {
                        let origin = scene
                            .active_camera
                            .and_then(|handle| scene.node(handle))
                            .map(|camera| camera.transform.position);
                        if let Some(origin) = origin
                            && let Err(error) = self.enter_walk(scene, query, origin)
                        {
                            self.pick_spawn_active = true;
                            self.walk_feedback = Some(format!(
                                "No valid Walk spawn near the camera ({error}). Click a collision surface to choose one."
                            ));
                        }
                    } else {
                        self.walk_feedback = Some(self.walk_unavailable_message());
                    }
                }
                NavigationMode::Walk => self.exit_walk(scene, window),
            }
        }

        if self.navigation_mode == NavigationMode::Walk
            && !reset_walk
            && !escape_walk
            && !walk_lost_focus
            && engine
                .input
                .get_mouse_button_down(myth::resources::MouseButton::Right)
        {
            let entering_direct = self.walk_interaction != WalkInteractionMode::Direct;
            if (entering_direct || !self.cursor_capture.is_captured())
                && self.capture_walk_cursor(window)
            {
                self.walk_target.cancel();
                self.clear_scene_click();
                self.walk_interaction = WalkInteractionMode::Direct;
                self.walk_feedback = Some(
                    "Direct mode: WASD/Space and mouse look; Escape releases the pointer."
                        .to_string(),
                );
            }
        }

        let accepts_scene_click = !self.cursor_capture.is_captured()
            && ((self.navigation_mode == NavigationMode::Orbit && self.pick_spawn_active)
                || (self.navigation_mode == NavigationMode::Walk
                    && self.walk_interaction == WalkInteractionMode::PointAndGo));
        let click_pixel = self.collect_scene_click(&engine.input, accepts_scene_click);

        if let Some(pixel) = click_pixel {
            let mut ray = None;
            let viewport = window.inner_size();
            let _ = scene.edit_main_camera_bundle(|_, camera| {
                ray = camera.screen_ray(pixel, viewport);
            });
            let hit = walk_query.as_ref().and_then(|query| {
                ray.and_then(|ray| {
                    query.raycast_occupied(ray.origin, ray.direction, WALK_PICK_MAX_DISTANCE)
                })
            });

            match self.navigation_mode {
                NavigationMode::Orbit if self.pick_spawn_active => {
                    if let (Some(query), Some(hit)) = (walk_query.as_ref(), hit) {
                        let eye_height = WalkControlsConfig::default().eye_height;
                        let origin = hit.position + Vec3::Y * eye_height;
                        match self.enter_walk(scene, query, origin) {
                            Ok(_) => self.pick_spawn_active = false,
                            Err(error) => {
                                self.walk_feedback = Some(format!(
                                    "The selected surface has no valid capsule placement nearby: {error}"
                                ));
                            }
                        }
                    } else {
                        self.walk_feedback = Some(
                            "The click missed occupied collision data; choose a visible surface."
                                .to_string(),
                        );
                    }
                }
                NavigationMode::Walk
                    if self.walk_interaction == WalkInteractionMode::PointAndGo =>
                {
                    // A new gesture always replaces the old target, including a miss.
                    self.walk_target.cancel();
                    if let (Some(hit), Some(walk)) = (hit, self.walk_controls.as_ref()) {
                        let config = walk.config();
                        let sprint = engine.input.get_key(myth::resources::Key::ShiftLeft)
                            || engine.input.get_key(myth::resources::Key::ShiftRight);
                        let slow = engine.input.get_key(myth::resources::Key::ControlLeft)
                            || engine.input.get_key(myth::resources::Key::ControlRight);
                        let speed_multiplier = if sprint {
                            config.sprint_multiplier
                        } else if slow {
                            config.slow_multiplier
                        } else {
                            1.0
                        };
                        match self.walk_target.navigate_to(hit.position, speed_multiplier) {
                            Ok(()) => {
                                self.walk_feedback = Some(format!(
                                    "Walking to selected surface ({speed_multiplier:.2}x)."
                                ));
                            }
                            Err(error) => {
                                self.walk_feedback = Some(format!("Walk target rejected: {error}"));
                            }
                        }
                    } else {
                        self.walk_feedback =
                            Some("Point-and-Go click missed occupied collision data.".to_string());
                    }
                }
                NavigationMode::Orbit | NavigationMode::Walk => {}
            }
        }

        if reset_walk && self.navigation_mode == NavigationMode::Walk {
            self.walk_target.cancel();
            self.enter_point_and_go();
        }

        let mut walk_error = None;
        let mut walk_query_missing = false;
        match self.navigation_mode {
            NavigationMode::Walk => {
                if reset_walk {
                    if let Some(walk) = self.walk_controls.as_mut() {
                        let _ = scene.edit_main_camera_bundle(|transform, _| {
                            if let Some(eye) = walk.reset_to_spawn() {
                                walk.apply_camera(transform);
                                self.walk_feedback = Some(format!("Walk reset to {eye:?}."));
                            }
                        });
                    } else {
                        walk_query_missing = true;
                    }
                } else if let (Some(walk), Some(query)) =
                    (self.walk_controls.as_mut(), walk_query.as_ref())
                {
                    let manual_command = WalkCommand::from_input(
                        &engine.input,
                        self.walk_interaction == WalkInteractionMode::Direct
                            && cursor_captured_at_frame_start
                            && self.cursor_capture.is_captured(),
                        walk.config(),
                    );
                    let manual_locomotion_requested = [
                        myth::resources::Key::W,
                        myth::resources::Key::A,
                        myth::resources::Key::S,
                        myth::resources::Key::D,
                        myth::resources::Key::Space,
                    ]
                    .into_iter()
                    .any(|key| engine.input.get_key(key));
                    let command = if manual_locomotion_requested {
                        self.walk_target.cancel();
                        manual_command
                    } else {
                        match self.walk_interaction {
                            WalkInteractionMode::Direct => manual_command,
                            WalkInteractionMode::PointAndGo => match self.walk_target.update(
                                walk.eye_position(),
                                walk.view_forward(),
                                walk.config(),
                                frame.dt,
                            ) {
                                Ok(update) => {
                                    match update.status {
                                        WalkTargetStatus::Arrived => {
                                            self.walk_feedback =
                                                Some("Walk target reached.".to_string());
                                        }
                                        WalkTargetStatus::Blocked => {
                                            self.walk_feedback = Some(
                                                "Walk target is blocked; WASD remains available."
                                                    .to_string(),
                                            );
                                        }
                                        WalkTargetStatus::Idle | WalkTargetStatus::Navigating => {}
                                    }
                                    update.command
                                }
                                Err(error) => {
                                    self.walk_target.cancel();
                                    self.walk_feedback =
                                        Some(format!("Walk target cancelled: {error}"));
                                    WalkCommand::default()
                                }
                            },
                        }
                    };
                    let _ = scene.edit_main_camera_bundle(|transform, _| {
                        if let Err(error) = walk.advance(query, command, frame.dt) {
                            walk_error = Some(error);
                        }
                        walk.apply_camera(transform);
                    });
                } else {
                    walk_query_missing = true;
                }
            }
            NavigationMode::Orbit => {
                if !self.pick_spawn_active {
                    let _ = scene.edit_main_camera_bundle(|transform, camera| {
                        self.controls
                            .update(transform, &engine.input, camera.fov(), frame.dt);
                    });
                }
            }
        }

        if let Some(error) = walk_error {
            let restored = self
                .walk_controls
                .as_mut()
                .and_then(WalkControls::reset_to_spawn);
            if let Some(eye) = restored {
                self.walk_target.cancel();
                self.enter_point_and_go();
                if let Some(walk) = self.walk_controls.as_ref() {
                    let _ = scene.edit_main_camera_bundle(|transform, _| {
                        walk.apply_camera(transform);
                    });
                }
                self.walk_feedback = Some(format!(
                    "Collision recovery restored the Walk spawn at {eye:?}: {error}"
                ));
            } else {
                walk_query_missing = true;
            }
        }
        if walk_query_missing {
            self.walk_feedback =
                Some("Walk stopped because its collision query became unavailable.".to_string());
            self.exit_walk(scene, window);
        }

        let cursor_capture_desired = self.navigation_mode == NavigationMode::Walk
            && self.walk_interaction == WalkInteractionMode::Direct
            && engine.input.is_focused()
            && !engine.input.focus_lost_this_frame();
        if self.cursor_capture.is_captured() && !cursor_capture_desired {
            self.release_walk_cursor(window);
        }

        if let Some(fps) = self.fps_counter.update() {
            window.set_title(&format!(
                "3D Gaussian Splatting - {} | {} | FPS: {:.2}",
                self.display_name(),
                self.navigation_label(),
                fps
            ));
        }

        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("Expected winit window backend");
        self.ui_pass.begin_frame(winit_window);
        let egui_ctx = self.ui_pass.context().clone();
        self.handle_drag_and_drop(&egui_ctx, &engine.assets);
        self.render_ui(&egui_ctx, &engine.assets);
        self.ui_pass.end_frame(winit_window);
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        use myth::renderer::graph::core::{GraphBlackboard, HookStage};

        let Some(composer) = engine.compose_frame() else {
            return;
        };
        self.ui_pass
            .resolve_textures(composer.device(), composer.resource_manager());
        let ui_pass_ref = &mut self.ui_pass;
        composer
            .add_custom_pass(HookStage::AfterPostProcess, move |rdg, bb| {
                let new_surface = rdg.add_pass("UI_Pass", |builder| {
                    let out = builder.mutate_texture(bb.surface_out, "Surface_With_UI");
                    let node = UiPassNode {
                        pass: ui_pass_ref,
                        target_tex: out,
                    };
                    (node, out)
                });
                GraphBlackboard {
                    surface_out: new_surface,
                    ..bb
                }
            })
            .render();
    }
}

impl GaussianSplattingDemo {
    fn display_name(&self) -> &str {
        self.current_cloud_name
            .as_deref()
            .or_else(|| {
                self.pending_cloud
                    .as_ref()
                    .map(|pending| pending.name.as_str())
            })
            .unwrap_or(DEFAULT_CLOUD_NAME)
    }

    fn navigation_label(&self) -> &'static str {
        match self.navigation_mode {
            NavigationMode::Orbit if self.pick_spawn_active => "Orbit / Pick Walk spawn",
            NavigationMode::Orbit => "Orbit",
            NavigationMode::Walk => match self.walk_interaction {
                WalkInteractionMode::PointAndGo => "Walk Point-and-Go",
                WalkInteractionMode::Direct => "Walk Direct",
            },
        }
    }

    fn next_request_id(&mut self) -> u64 {
        self.request_serial = self
            .request_serial
            .checked_add(1)
            .expect("viewer asset request id overflowed");
        self.request_serial
    }

    fn start_cloud_request(&mut self, label: String) -> u64 {
        self.invalidate_navigation();
        let request_id = self.next_request_id();
        self.cloud_request = Some(request_id);
        self.pending_cloud = None;

        // Any older sidecar request belongs to the currently displayed cloud.
        // A sidecar selected after this point records this cloud request as its
        // dependency and cannot be activated unless the cloud succeeds.
        if self.voxel_request.take().is_some() {
            self.pending_voxel = None;
            self.voxel_loading_state = LoadingState::Idle;
        }
        self.cloud_loading_state = LoadingState::Loading(label);
        request_id
    }

    fn start_voxel_request(&mut self, label: String) -> VoxelRequest {
        self.invalidate_navigation();
        let request = VoxelRequest {
            id: self.next_request_id(),
            cloud_dependency: self.cloud_request,
        };
        self.voxel_request = Some(request);
        self.pending_voxel = None;
        self.voxel_loading_state = LoadingState::Loading(label);
        self.walk_feedback = Some("Loading Walk collision sidecar...".to_string());
        request
    }

    fn begin_loading_cloud(&mut self, request_id: u64, name: String, handle: GaussianCloudHandle) {
        if self.cloud_request != Some(request_id) {
            return;
        }
        self.pending_cloud = Some(PendingCloud {
            request_id,
            name: name.clone(),
            handle,
        });
        self.cloud_loading_state = LoadingState::Loading(name);
    }

    fn begin_loading_voxel(
        &mut self,
        request: VoxelRequest,
        name: String,
        handle: VoxelCollisionHandle,
    ) {
        if self.voxel_request != Some(request) {
            return;
        }
        self.pending_voxel = Some(PendingVoxel {
            request,
            name: name.clone(),
            handle,
        });
        self.voxel_loading_state = LoadingState::Loading(name);
    }

    fn finish_cloud_failure(&mut self, request_id: u64, error: &str) {
        if self.cloud_request != Some(request_id) {
            return;
        }
        self.cloud_request = None;
        self.pending_cloud = None;
        self.cloud_loading_state = LoadingState::Error(error.to_string());

        if self
            .voxel_request
            .is_some_and(|request| request.cloud_dependency == Some(request_id))
        {
            self.voxel_request = None;
            self.pending_voxel = None;
            self.voxel_loading_state = LoadingState::Error(format!(
                "Collision was not activated because its Gaussian cloud failed: {error}"
            ));
        }
    }

    fn finish_voxel_failure(&mut self, request: VoxelRequest, error: String) {
        if self.voxel_request != Some(request) {
            return;
        }
        self.voxel_request = None;
        self.pending_voxel = None;
        self.voxel_loading_state = LoadingState::Error(error);
    }

    fn invalidate_navigation(&mut self) {
        self.navigation_invalidated = true;
        self.pick_spawn_active = false;
        self.walk_target.cancel();
        self.clear_scene_click();
    }

    fn process_load_results(&mut self, scene: &mut Scene, assets: &AssetServer) {
        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                ViewerEvent::CloudQueued {
                    request_id,
                    name,
                    handle,
                } => {
                    self.begin_loading_cloud(request_id, name, handle);
                }
                ViewerEvent::CloudLoadError { request_id, error } => {
                    if self.cloud_request == Some(request_id) {
                        log::error!("{error}");
                        self.finish_cloud_failure(request_id, &error);
                    }
                }
                ViewerEvent::CloudCancelled { request_id } => {
                    if self.cloud_request == Some(request_id) {
                        self.finish_cloud_failure(
                            request_id,
                            "Gaussian file selection was cancelled.",
                        );
                        self.cloud_loading_state = LoadingState::Idle;
                    }
                }
                ViewerEvent::VoxelQueued {
                    request,
                    name,
                    handle,
                } => {
                    self.begin_loading_voxel(request, name, handle);
                }
                ViewerEvent::VoxelLoadError { request, error } => {
                    if self.voxel_request == Some(request) {
                        log::error!("{error}");
                        self.finish_voxel_failure(request, error);
                    }
                }
                ViewerEvent::VoxelCancelled { request } => {
                    if self.voxel_request == Some(request) {
                        self.finish_voxel_failure(
                            request,
                            "Voxel collision file selection was cancelled.".to_string(),
                        );
                        self.voxel_loading_state = LoadingState::Idle;
                    }
                }
            }
        }

        if let Some(pending) = self.pending_cloud.clone() {
            if let Some(asset) = assets.gaussian_clouds.get(pending.handle) {
                self.pending_cloud = None;
                self.cloud_request = None;
                self.cloud_loading_state = LoadingState::Idle;
                self.apply_loaded_cloud(scene, pending.name, pending.handle, &asset);
            } else if let Some(error) = assets.gaussian_clouds.get_error(pending.handle) {
                let error = format!("Failed to load '{}': {error}", pending.name);
                log::error!("{error}");
                self.finish_cloud_failure(pending.request_id, &error);
            }
        }

        if self.cloud_request.is_none()
            && let Some(pending) = self.pending_voxel.clone()
        {
            if assets.voxel_collisions.get(pending.handle).is_some() {
                self.pending_voxel = None;
                self.voxel_request = None;
                self.voxel_collision = Some(pending.handle);
                self.current_voxel_name = Some(pending.name.clone());
                self.voxel_loading_state = LoadingState::Idle;
                self.walk_feedback = Some(format!(
                    "Collision '{}' is ready. Press Tab near the floor or choose a Walk spawn surface.",
                    pending.name
                ));
            } else if let Some(error) = assets.voxel_collisions.get_error(pending.handle) {
                let error = format!("Failed to load '{}': {error}", pending.name);
                log::error!("{error}");
                self.finish_voxel_failure(pending.request, error);
            }
        }
    }

    fn apply_loaded_cloud(
        &mut self,
        scene: &mut Scene,
        name: String,
        handle: GaussianCloudHandle,
        asset: &GaussianAsset,
    ) {
        scene.set_gaussian_cloud(self.cloud_node, handle);
        let target = myth::gaussian_source_to_render_local_point(asset.center());
        let radius = asset.scene_extent().max(0.1);
        let camera_position = target + Vec3::new(0.0, radius * 0.15, radius * 2.8);
        if let Some(camera_node) = scene.active_camera {
            scene
                .edit_node(camera_node)
                .set_position(camera_position.x, camera_position.y, camera_position.z)
                .look_at(target);
            self.controls = OrbitControls::new(camera_position, target);
        }
        self.current_cloud_name = Some(name);

        // Collision sidecars are tied to one Gaussian asset and must never be
        // silently reused after a successful cloud replacement.
        self.voxel_collision = None;
        self.current_voxel_name = None;
        self.collision_transform_error = None;
        if self.voxel_request.is_none() {
            self.voxel_loading_state = LoadingState::Idle;
        }
        self.walk_ready = false;
        self.walk_feedback =
            Some("Cloud changed; load its matching .voxel sidecar for Walk.".into());
    }

    fn enter_walk(
        &mut self,
        scene: &mut Scene,
        query: &TransformedCollision<'_, VoxelCollisionAsset>,
        spawn_origin: Vec3,
    ) -> Result<Vec3, WalkControlsError> {
        let Some(camera) = scene.active_camera.and_then(|handle| scene.node(handle)) else {
            return Err(WalkControlsError::InvalidPose);
        };
        let eye = camera.transform.position;
        let target = eye + camera.transform.rotation * Vec3::NEG_Z;
        let mut walk = WalkControls::new(eye, target);
        let spawn = walk.spawn_near_voxel(query, spawn_origin, WALK_SPAWN_POLICY)?;

        let mut orbit_fov = None;
        let _ = scene.edit_main_camera_bundle(|_, camera| {
            orbit_fov = Some(camera.fov());
            camera.set_fov(WALK_FOV);
        });
        if let Some(fov) = orbit_fov {
            self.orbit_fov = fov;
        }
        let _ = scene.edit_main_camera_bundle(|transform, _| walk.apply_camera(transform));

        self.walk_controls = Some(walk);
        self.navigation_mode = NavigationMode::Walk;
        self.walk_target.cancel();
        self.enter_point_and_go();
        self.pick_spawn_active = false;
        self.walk_feedback = Some(format!(
            "Walk enabled at {spawn:?}. Left click or WASD to move; right click enters Direct mode."
        ));
        Ok(spawn)
    }

    fn exit_walk(&mut self, scene: &mut Scene, window: &dyn Window) {
        if self.navigation_mode == NavigationMode::Walk {
            self.reset_orbit_from_camera(scene);
        }
        self.navigation_mode = NavigationMode::Orbit;
        self.walk_controls = None;
        self.walk_target.cancel();
        self.enter_point_and_go();
        self.release_walk_cursor(window);
    }

    fn enter_point_and_go(&mut self) {
        self.walk_interaction = WalkInteractionMode::PointAndGo;
        self.clear_scene_click();
    }

    fn reset_orbit_from_camera(&mut self, scene: &mut Scene) {
        let Some(camera) = scene.active_camera.and_then(|handle| scene.node(handle)) else {
            return;
        };
        let position = camera.transform.position;
        let target = position + camera.transform.rotation * Vec3::NEG_Z;
        self.controls = OrbitControls::new(position, target);
        let orbit_fov = self.orbit_fov;
        let _ = scene.edit_main_camera_bundle(|_, camera| camera.set_fov(orbit_fov));
    }

    fn capture_walk_cursor(&mut self, window: &dyn Window) -> bool {
        if self.cursor_capture.is_captured() {
            return true;
        }
        match window.set_cursor_capture(CursorCaptureMode::Locked) {
            Ok(()) => {
                window.set_cursor_visible(false);
                self.cursor_capture = CursorCaptureState::Captured;
                true
            }
            Err(error) => {
                self.walk_feedback = Some(format!(
                    "Pointer lock failed; keyboard movement remains available: {error}"
                ));
                false
            }
        }
    }

    fn release_walk_cursor(&mut self, window: &dyn Window) {
        if !self.cursor_capture.is_captured() {
            return;
        }
        match window.set_cursor_capture(CursorCaptureMode::None) {
            Ok(()) => {
                window.set_cursor_visible(true);
                self.cursor_capture = CursorCaptureState::Released;
            }
            Err(error) => {
                if self.cursor_capture != CursorCaptureState::ReleaseFailed {
                    log::warn!("Walk pointer release failed and will be retried: {error}");
                }
                self.cursor_capture = CursorCaptureState::ReleaseFailed;
            }
        }
    }

    fn clear_scene_click(&mut self) {
        self.walk_click_origin = None;
        self.walk_click_motion = 0.0;
    }

    fn collect_scene_click(
        &mut self,
        input: &myth::resources::Input,
        enabled: bool,
    ) -> Option<Vec2> {
        use myth::resources::MouseButton;

        if !enabled {
            self.clear_scene_click();
            return None;
        }
        let mouse_position = input.mouse_position();
        if input.get_mouse_button_down(MouseButton::Left) {
            self.walk_click_origin = Some(mouse_position);
            self.walk_click_motion = 0.0;
        }
        if let Some(origin) = self.walk_click_origin
            && input.get_mouse_button(MouseButton::Left)
        {
            self.walk_click_motion = self.walk_click_motion.max(mouse_position.distance(origin));
        }
        if input.get_mouse_button_up(MouseButton::Left) {
            let origin = self.walk_click_origin.take();
            self.walk_click_motion = self.walk_click_motion.max(input.mouse_delta().length());
            let is_click = origin.is_some() && self.walk_click_motion <= WALK_CLICK_DRAG_THRESHOLD;
            self.walk_click_motion = 0.0;
            return is_click.then_some(mouse_position);
        }
        None
    }

    fn walk_unavailable_message(&self) -> String {
        if self.cloud_request.is_some() {
            "The Gaussian cloud is still loading.".to_string()
        } else if self.voxel_request.is_some() {
            "Walk collision is still loading.".to_string()
        } else if let Some(error) = &self.collision_transform_error {
            format!("Walk collision transform is incompatible: {error}")
        } else if self.voxel_collision.is_none() {
            "Walk requires a matching .voxel.json or .voxel.zip collision sidecar.".to_string()
        } else {
            "Walk collision is not ready yet.".to_string()
        }
    }

    fn remove_collision(&mut self) {
        self.invalidate_navigation();
        self.voxel_request = None;
        self.pending_voxel = None;
        self.voxel_collision = None;
        self.current_voxel_name = None;
        self.voxel_loading_state = LoadingState::Idle;
        self.walk_ready = false;
        self.collision_transform_error = None;
        self.walk_feedback = Some("Walk collision removed.".to_string());
    }

    fn render_ui(&mut self, ctx: &egui::Context, assets: &AssetServer) {
        egui::Window::new("3DGS Viewer")
            .default_pos([10.0, 10.0])
            .default_width(390.0)
            .show(ctx, |ui| {
                ui.label("Bundled startup cloud: examples/assets/3dgs/point_cloud.npz");
                if ui.button(CLOUD_PICKER_LABEL).clicked() {
                    self.open_cloud_file(assets.clone());
                }
                Self::render_loading_state(ui, "Cloud", &self.cloud_loading_state);
                ui.label(format!("Current cloud: {}", self.display_name()));

                ui.separator();
                if ui
                    .button("Open matching .voxel.json / .voxel.zip...")
                    .clicked()
                {
                    self.open_voxel_file(assets.clone());
                }
                Self::render_loading_state(ui, "Collision", &self.voxel_loading_state);
                if let Some(name) = self.current_voxel_name.clone() {
                    ui.horizontal(|ui| {
                        ui.label(format!("Active collision: {name}"));
                        if ui.small_button("Remove").clicked() {
                            self.remove_collision();
                        }
                    });
                } else {
                    ui.label("Active collision: none");
                }
                if let Some(error) = &self.collision_transform_error {
                    ui.colored_label(
                        egui::Color32::RED,
                        format!("Collision transform rejected: {error}"),
                    );
                }

                ui.separator();
                ui.label(format!("Navigation: {}", self.navigation_label()));
                match self.navigation_mode {
                    NavigationMode::Orbit => {
                        if ui
                            .add_enabled(
                                self.walk_ready,
                                egui::Button::new("Enter Walk near camera (Tab)"),
                            )
                            .clicked()
                        {
                            self.pending_navigation_action = Some(NavigationAction::Toggle);
                        }
                        if ui
                            .add_enabled(
                                self.walk_ready,
                                egui::Button::new("Choose Walk spawn on surface"),
                            )
                            .clicked()
                        {
                            self.pending_navigation_action = Some(NavigationAction::PickSpawn);
                        }
                        if self.pick_spawn_active && ui.button("Cancel spawn selection").clicked() {
                            self.pick_spawn_active = false;
                            self.clear_scene_click();
                        }
                    }
                    NavigationMode::Walk => {
                        if ui.button("Return to Orbit (Tab)").clicked() {
                            self.pending_navigation_action = Some(NavigationAction::Toggle);
                        }
                    }
                }

                if let Some(message) = &self.walk_feedback {
                    ui.label(message);
                } else if !self.walk_ready {
                    ui.label(self.walk_unavailable_message());
                }

                ui.separator();
                match self.navigation_mode {
                    NavigationMode::Orbit => {
                        ui.label("Orbit: drag mouse; zoom with wheel / touchpad.");
                        if self.pick_spawn_active {
                            ui.label("Click a collision surface to enter Walk there; Escape cancels.");
                        }
                    }
                    NavigationMode::Walk => {
                        ui.label("Point-and-Go: left click a collision surface.");
                        ui.label("WASD moves continuously; Space jumps; Shift/Ctrl changes speed.");
                        ui.label("Right click: Direct mouse-look. Escape: release to Point-and-Go.");
                        ui.label("R: reset to spawn. Tab: return to Orbit.");
                    }
                }

                #[cfg(not(target_arch = "wasm32"))]
                ui.label("Drop a Gaussian asset, lod-meta.json, .voxel.json, or .voxel.zip into the window.");
                #[cfg(target_arch = "wasm32")]
                ui.label("Web Walk collision loading uses a self-contained .voxel.zip archive.");
            });
    }

    fn render_loading_state(ui: &mut egui::Ui, label: &str, state: &LoadingState) {
        match state {
            LoadingState::Idle => {}
            LoadingState::Loading(name) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(format!("{label}: loading {name}..."));
                });
            }
            LoadingState::Error(error) => {
                ui.colored_label(egui::Color32::RED, error);
            }
        }
    }

    fn open_cloud_file(&mut self, assets: AssetServer) {
        let request_id = self.start_cloud_request("file selection".to_string());
        let tx = self.event_tx.clone();
        execute_future(async move {
            let file = rfd::AsyncFileDialog::new()
                .add_filter("3D Gaussian Splatting", CLOUD_FILTER_EXTENSIONS)
                .pick_file()
                .await;
            let Some(file_handle) = file else {
                let _ = tx.send(ViewerEvent::CloudCancelled { request_id });
                return;
            };
            #[cfg(not(target_arch = "wasm32"))]
            send_cloud_from_path(file_handle.path(), &assets, &tx, request_id);
            #[cfg(target_arch = "wasm32")]
            {
                let name = file_handle.file_name();
                let data = file_handle.read().await;
                send_cloud_from_bytes(name, data, &assets, &tx, request_id);
            }
        });
    }

    fn open_voxel_file(&mut self, assets: AssetServer) {
        let request = self.start_voxel_request("file selection".to_string());
        let tx = self.event_tx.clone();
        execute_future(async move {
            let file = rfd::AsyncFileDialog::new()
                .add_filter("Voxel collision", VOXEL_FILTER_EXTENSIONS)
                .pick_file()
                .await;
            let Some(file_handle) = file else {
                let _ = tx.send(ViewerEvent::VoxelCancelled { request });
                return;
            };
            #[cfg(not(target_arch = "wasm32"))]
            send_voxel_from_path(file_handle.path().to_path_buf(), &assets, &tx, request);
            #[cfg(target_arch = "wasm32")]
            {
                let name = file_handle.file_name();
                let data = file_handle.read().await;
                send_voxel_from_bytes(name, data, &assets, &tx, request);
            }
        });
    }

    fn handle_drag_and_drop(&mut self, ctx: &egui::Context, assets: &AssetServer) {
        if ctx.input(|input| !input.raw.hovered_files.is_empty()) {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("gaussian_asset_drop_overlay"),
            ));
            let screen_rect = ctx.content_rect();
            painter.rect_filled(screen_rect, 0.0, egui::Color32::from_black_alpha(120));
            painter.text(
                screen_rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop a Gaussian asset or voxel collision sidecar",
                egui::FontId::proportional(28.0),
                egui::Color32::WHITE,
            );
        }

        let mut dropped_files = ctx.input(|input| input.raw.dropped_files.clone());
        // Apply a cloud selection before its explicitly dropped sidecar so the
        // successful cloud replacement cannot invalidate the new collision.
        dropped_files.sort_by_key(|file| {
            let name = file
                .path
                .as_ref()
                .and_then(|path| path.file_name())
                .map_or_else(
                    || file.name.clone(),
                    |name| name.to_string_lossy().into_owned(),
                );
            is_voxel_name(&name)
        });
        for file in dropped_files {
            self.process_dropped_file(&file, assets);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn process_dropped_file(&mut self, file: &egui::DroppedFile, assets: &AssetServer) {
        if let Some(path) = &file.path {
            self.queue_asset_from_path(path, assets);
        } else {
            self.cloud_loading_state =
                LoadingState::Error("Dropped file did not include a filesystem path.".to_string());
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn process_dropped_file(&mut self, file: &egui::DroppedFile, assets: &AssetServer) {
        if let Some(bytes) = &file.bytes {
            let name = if file.name.is_empty() {
                "dropped_asset".to_string()
            } else {
                file.name.clone()
            };
            let tx = self.event_tx.clone();
            let assets = assets.clone();
            let data = bytes.to_vec();
            if is_voxel_name(&name) || is_voxel_binary_name(&name) {
                let request = self.start_voxel_request(name.clone());
                execute_future(async move {
                    send_voxel_from_bytes(name, data, &assets, &tx, request);
                });
            } else {
                let request_id = self.start_cloud_request(name.clone());
                execute_future(async move {
                    send_cloud_from_bytes(name, data, &assets, &tx, request_id);
                });
            }
        } else {
            self.cloud_loading_state = LoadingState::Error(
                "Dropped file did not include browser-readable bytes.".to_string(),
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn queue_asset_from_path(&mut self, path: &Path, assets: &AssetServer) {
        let name = display_name_from_path(path);
        if is_voxel_name(&name) {
            let request = self.start_voxel_request(name.clone());
            let handle = assets.load_voxel_collision(path.to_path_buf());
            self.begin_loading_voxel(request, name, handle);
        } else if is_voxel_binary_name(&name) {
            self.walk_feedback = Some(
                "The .voxel.bin companion is resolved through its .voxel.json; drop the JSON file instead."
                    .to_string(),
            );
        } else if let Some(format) = CloudFormat::from_path(path) {
            let request_id = self.start_cloud_request(name.clone());
            let handle = format.load_from_path(assets, path.to_string_lossy().to_string());
            self.begin_loading_cloud(request_id, name, handle);
        } else {
            self.cloud_loading_state =
                LoadingState::Error(format!("Unsupported file type: {}", path.display()));
        }
    }
}

fn is_voxel_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".voxel.json") || lower.ends_with(".voxel.zip")
}

fn is_voxel_binary_name(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(".voxel.bin")
}

#[cfg(not(target_arch = "wasm32"))]
fn display_name_from_path(path: &Path) -> String {
    path.file_name().map_or_else(
        || "asset".to_string(),
        |name| name.to_string_lossy().to_string(),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn send_cloud_from_path(
    path: &Path,
    assets: &AssetServer,
    tx: &Sender<ViewerEvent>,
    request_id: u64,
) {
    let name = display_name_from_path(path);
    if let Some(format) = CloudFormat::from_path(path) {
        let handle = format.load_from_path(assets, path.to_string_lossy().to_string());
        let _ = tx.send(ViewerEvent::CloudQueued {
            request_id,
            name,
            handle,
        });
    } else {
        let _ = tx.send(ViewerEvent::CloudLoadError {
            request_id,
            error: format!("Unsupported Gaussian file type: {}", path.display()),
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn send_voxel_from_path(
    path: PathBuf,
    assets: &AssetServer,
    tx: &Sender<ViewerEvent>,
    request: VoxelRequest,
) {
    let name = display_name_from_path(&path);
    if is_voxel_name(&name) {
        let handle = assets.load_voxel_collision(path);
        let _ = tx.send(ViewerEvent::VoxelQueued {
            request,
            name,
            handle,
        });
    } else {
        let _ = tx.send(ViewerEvent::VoxelLoadError {
            request,
            error: format!(
                "Unsupported voxel collision file '{}'; choose .voxel.json or .voxel.zip",
                path.display()
            ),
        });
    }
}

#[cfg(target_arch = "wasm32")]
fn send_cloud_from_bytes(
    name: String,
    data: Vec<u8>,
    assets: &AssetServer,
    tx: &Sender<ViewerEvent>,
    request_id: u64,
) {
    let Some(format) = CloudFormat::from_name(&name) else {
        let _ = tx.send(ViewerEvent::CloudLoadError {
            request_id,
            error: format!("Unsupported Gaussian file type: {name}"),
        });
        return;
    };
    match format.load_from_bytes(&assets, data) {
        Ok(handle) => {
            let _ = tx.send(ViewerEvent::CloudQueued {
                request_id,
                name,
                handle,
            });
        }
        Err(error) => {
            let _ = tx.send(ViewerEvent::CloudLoadError {
                request_id,
                error: format!("Failed to load '{name}': {error}"),
            });
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn send_voxel_from_bytes(
    name: String,
    data: Vec<u8>,
    assets: &AssetServer,
    tx: &Sender<ViewerEvent>,
    request: VoxelRequest,
) {
    if !name.to_ascii_lowercase().ends_with(".voxel.zip") {
        let _ = tx.send(ViewerEvent::VoxelLoadError {
            request,
            error: format!(
                "Web loading cannot resolve the .voxel.bin sibling for '{name}'; choose a self-contained .voxel.zip archive"
            ),
        });
        return;
    }
    match myth::decode_voxel_collision_archive(Cursor::new(data)) {
        Ok(collision) => {
            let handle = assets.voxel_collisions.add(collision);
            let _ = tx.send(ViewerEvent::VoxelQueued {
                request,
                name,
                handle,
            });
        }
        Err(error) => {
            let _ = tx.send(ViewerEvent::VoxelLoadError {
                request,
                error: format!("Failed to load '{name}': {error}"),
            });
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn execute_future<F: std::future::Future<Output = ()> + Send + 'static>(future: F) {
    tokio::spawn(future);
}

#[cfg(target_arch = "wasm32")]
fn execute_future<F: std::future::Future<Output = ()> + 'static>(future: F) {
    wasm_bindgen_futures::spawn_local(future);
}

#[myth::main]
fn main() -> myth::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to create Tokio Runtime");

    #[cfg(not(target_arch = "wasm32"))]
    let _enter = rt.enter();

    App::new()
        .with_title("Myth Engine — 3D Gaussian Splatting")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: false,
            ..Default::default()
        })
        .run::<GaussianSplattingDemo>()
}
