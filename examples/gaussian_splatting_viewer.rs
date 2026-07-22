//! [gallery]
//! name = "3D Gaussian Splatting Viewer"
//! category = "Gaussian Splatting"
//! description = "Interactive 3DGS viewer with Free Flight and optional voxel collision navigation."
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

#[cfg(target_arch = "wasm32")]
use myth::assets::{asset_diagnostic_for_log, asset_source_for_log, validate_http_asset_source};
use myth::prelude::*;
use myth::{
    GaussianAsset, GaussianCloudHandle, SpzLoadOptions, SpzUntaggedSourceFrame,
    VoxelCollisionHandle,
};
use myth_dev_utils::FpsCounter;
use myth_egui::{UiPass, UiPassNode, egui};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::{JsCast, closure::Closure};
use winit::event::WindowEvent;
#[cfg(target_arch = "wasm32")]
use winit::platform::web::WindowExtWebSys;

const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

const DEFAULT_CLOUD_NAME: &str = "point_cloud.npz";
const WALK_PICK_MAX_DISTANCE: f32 = 10_000.0;
const WALK_CLICK_DRAG_THRESHOLD: f32 = 10.0;
const WALK_FOV: f32 = 90.0_f32.to_radians();
#[cfg(target_arch = "wasm32")]
const WEB_POINTER_LOCK_FAILURE_GRACE_SECONDS: f32 = 1.0;
const WALK_SPAWN_POLICY: VoxelWalkSpawnPolicy = VoxelWalkSpawnPolicy {
    search_radius: 1.0,
    max_search_samples: 10_000,
};

fn render_pixels_per_point(engine: &Engine, window: &dyn Window) -> f32 {
    let logical_width = window.inner_size().x / window.scale_factor().max(f32::EPSILON);
    engine.size().0 as f32 / logical_width.max(1.0)
}

fn bytes_to_mib(bytes: u64) -> u64 {
    bytes / (1024 * 1024)
}

fn format_splat_count(splats: impl Into<u64>) -> String {
    let splats = splats.into();
    if splats >= 1_000_000 {
        format!("{:.1}M", splats as f64 / 1_000_000.0)
    } else {
        splats.to_string()
    }
}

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
        let filename = source_filename(name);
        if filename.eq_ignore_ascii_case("lod-meta.json") {
            return Some(Self::Sog);
        }
        match filename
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
        path.file_name()
            .and_then(|name| name.to_str())
            .and_then(Self::from_name)
    }

    fn load_from_source(
        self,
        assets: &AssetServer,
        source: String,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    ) -> GaussianCloudHandle {
        match self {
            Self::Npz => assets.load_gaussian_npz(source),
            Self::Ply => assets.load_gaussian_ply(source),
            Self::Spz => {
                log_spz_source_frame(&source, spz_untagged_source_frame);
                assets.load_gaussian_spz_with_options(
                    source,
                    SpzLoadOptions {
                        untagged_source_frame: spz_untagged_source_frame,
                    },
                )
            }
            Self::Sog => assets.load_gaussian_sog(source),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn load_from_bytes(
        self,
        assets: &AssetServer,
        data: Vec<u8>,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    ) -> myth::Result<GaussianCloudHandle> {
        let cloud = match self {
            Self::Npz => myth::load_gaussian_npz(Cursor::new(data))?,
            Self::Ply => myth::load_gaussian_ply(Cursor::new(data))?,
            Self::Spz => myth::load_gaussian_spz_with_options(
                Cursor::new(data),
                SpzLoadOptions {
                    untagged_source_frame: spz_untagged_source_frame,
                },
            )?,
            Self::Sog => myth::load_gaussian_sog(Cursor::new(data))?,
        };
        Ok(assets.gaussian_clouds.add(cloud))
    }
}

const fn spz_source_frame_key(frame: SpzUntaggedSourceFrame) -> &'static str {
    match frame {
        SpzUntaggedSourceFrame::OfficialRub => "official-rub",
        SpzUntaggedSourceFrame::SplatTransformRawRdf => "splat-transform-raw-rdf",
    }
}

fn log_spz_source_frame(source: &str, frame: SpzUntaggedSourceFrame) {
    log::info!(
        "Loading SPZ '{}' with explicit untagged source frame '{}'",
        source_filename(source),
        spz_source_frame_key(frame)
    );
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SceneClickMode {
    VisualSelection,
    WalkSpawn,
    WalkTarget,
    Disabled,
}

#[derive(Debug, Clone, Copy)]
enum NavigationAction {
    Toggle,
    PickSpawn,
    ToggleCollision,
    ReturnToCollisionSpawn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CursorCaptureState {
    Released,
    #[cfg(target_arch = "wasm32")]
    LockPending,
    CapturedFresh,
    Captured,
    ReleasePending,
}

impl CursorCaptureState {
    const fn is_captured(self) -> bool {
        matches!(self, Self::CapturedFresh | Self::Captured)
    }

    const fn is_active(self) -> bool {
        !matches!(self, Self::Released)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VoxelRequest {
    id: u64,
    cloud_dependency: Option<u64>,
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy)]
enum WebPointerLockEvent {
    Changed { locked: bool },
    Error,
}

#[cfg(target_arch = "wasm32")]
struct WebPointerLock {
    document: web_sys::Document,
    canvas: web_sys::Element,
    event_rx: Receiver<WebPointerLockEvent>,
    change_listener: Closure<dyn FnMut()>,
    error_listener: Closure<dyn FnMut()>,
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WebStreamObservation {
    cache_revision: u64,
    coarse_ready: bool,
    requested: u32,
    queued: u32,
    loading: u32,
    ready: u32,
    failed: u32,
    retries: u64,
    cache_bytes: u64,
    evictions: u64,
    settled: bool,
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy)]
struct WebGpuReadyGate {
    handle: GaussianCloudHandle,
    baseline_submitted_frame: Option<u64>,
    emitted: bool,
}

#[cfg(target_arch = "wasm32")]
impl WebPointerLock {
    fn install(window: &winit::window::Window) -> Result<Self, String> {
        let document = web_sys::window()
            .and_then(|window| window.document())
            .ok_or_else(|| "browser document is unavailable".to_string())?;
        let canvas = window
            .canvas()
            .ok_or_else(|| "winit Web window has no canvas".to_string())?
            .unchecked_into::<web_sys::Element>();
        let (event_tx, event_rx) = channel();

        let change_document = document.clone();
        let change_canvas = canvas.clone();
        let change_tx = event_tx.clone();
        let change_listener = Closure::<dyn FnMut()>::new(move || {
            let locked = change_document
                .pointer_lock_element()
                .is_some_and(|element| element == change_canvas);
            let _ = change_tx.send(WebPointerLockEvent::Changed { locked });
        });
        document
            .add_event_listener_with_callback(
                "pointerlockchange",
                change_listener.as_ref().unchecked_ref(),
            )
            .map_err(|error| format!("failed to observe pointerlockchange: {error:?}"))?;

        let error_listener = Closure::<dyn FnMut()>::new(move || {
            let _ = event_tx.send(WebPointerLockEvent::Error);
        });
        if let Err(error) = document.add_event_listener_with_callback(
            "pointerlockerror",
            error_listener.as_ref().unchecked_ref(),
        ) {
            let _ = document.remove_event_listener_with_callback(
                "pointerlockchange",
                change_listener.as_ref().unchecked_ref(),
            );
            return Err(format!("failed to observe pointerlockerror: {error:?}"));
        }

        Ok(Self {
            document,
            canvas,
            event_rx,
            change_listener,
            error_listener,
        })
    }

    fn is_locked(&self) -> bool {
        self.document
            .pointer_lock_element()
            .is_some_and(|element| element == self.canvas)
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for WebPointerLock {
    fn drop(&mut self) {
        let _ = self.document.remove_event_listener_with_callback(
            "pointerlockchange",
            self.change_listener.as_ref().unchecked_ref(),
        );
        let _ = self.document.remove_event_listener_with_callback(
            "pointerlockerror",
            self.error_listener.as_ref().unchecked_ref(),
        );
    }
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
    #[cfg(not(target_arch = "wasm32"))]
    CloudPathSelected {
        request_id: u64,
        path: PathBuf,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    },
    #[cfg(target_arch = "wasm32")]
    CloudBytesSelected {
        request_id: u64,
        name: String,
        data: Vec<u8>,
        spz_untagged_source_frame: SpzUntaggedSourceFrame,
    },
    #[cfg(target_arch = "wasm32")]
    CloudQueued {
        request_id: u64,
        name: String,
        handle: GaussianCloudHandle,
    },
    #[cfg(target_arch = "wasm32")]
    CloudLoadError {
        request_id: u64,
        error: String,
    },
    CloudCancelled {
        request_id: u64,
    },
    #[cfg(not(target_arch = "wasm32"))]
    VoxelPathSelected {
        request: VoxelRequest,
        path: PathBuf,
    },
    #[cfg(target_arch = "wasm32")]
    VoxelBytesSelected {
        request: VoxelRequest,
        name: String,
        data: Vec<u8>,
    },
    #[cfg(target_arch = "wasm32")]
    VoxelQueued {
        request: VoxelRequest,
        name: String,
        handle: VoxelCollisionHandle,
    },
    #[cfg(target_arch = "wasm32")]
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
    runtime_preset: GaussianRuntimePreset,
    spz_untagged_source_frame: SpzUntaggedSourceFrame,
    cloud_node: NodeHandle,
    active_cloud: GaussianCloudHandle,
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
    visual_pick_request: Option<VisualPickRequestId>,
    selected_visual_hit: Option<SceneHit>,
    visual_selection_feedback: Option<String>,
    pending_navigation_action: Option<NavigationAction>,
    navigation_invalidated: bool,
    cursor_capture: CursorCaptureState,
    #[cfg(target_arch = "wasm32")]
    web_pointer_lock: WebPointerLock,
    #[cfg(target_arch = "wasm32")]
    web_pointer_lock_failure_since: Option<f32>,
    #[cfg(target_arch = "wasm32")]
    web_content_source: String,
    #[cfg(target_arch = "wasm32")]
    web_voxel_source: Option<String>,
    #[cfg(target_arch = "wasm32")]
    web_stream_handle: Option<GaussianCloudHandle>,
    #[cfg(target_arch = "wasm32")]
    web_stream_observation: Option<WebStreamObservation>,
    #[cfg(target_arch = "wasm32")]
    web_gpu_ready_gate: Option<WebGpuReadyGate>,
    #[cfg(target_arch = "wasm32")]
    web_walk_ready_observation: Option<VoxelCollisionHandle>,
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
        let mut ui_pass = UiPass::new(&wgpu_ctx.device, wgpu_ctx.surface_view_format, winit_window);
        let (render_width, render_height) = engine.size();
        ui_pass.resize(
            render_width,
            render_height,
            render_pixels_per_point(engine, window),
        );

        let scene = engine.scene_manager.create_active();
        let default_path = format!("{ASSET_PATH}3dgs/{DEFAULT_CLOUD_NAME}");
        #[cfg(target_arch = "wasm32")]
        let initial_web_launch = web_launch_sources();
        #[cfg(target_arch = "wasm32")]
        let initial_spz_untagged_source_frame = initial_web_launch.as_ref().map_or_else(
            |_| SpzUntaggedSourceFrame::default(),
            |launch| launch.spz_frame,
        );
        #[cfg(target_arch = "wasm32")]
        let initial_web_cloud = initial_web_launch
            .as_ref()
            .ok()
            .and_then(|launch| launch.content.clone())
            .and_then(|content| CloudFormat::from_name(&content).map(|format| (content, format)));
        #[cfg(target_arch = "wasm32")]
        let (initial_cloud_source, initial_cloud_name, cloud_handle) =
            if let Some((content, format)) = initial_web_cloud {
                let name = source_filename(&content).to_string();
                let handle = format.load_from_source(
                    &engine.assets,
                    content.clone(),
                    initial_spz_untagged_source_frame,
                );
                (content, name, handle)
            } else {
                let handle = engine.assets.load_gaussian_npz(default_path.clone());
                (default_path.clone(), DEFAULT_CLOUD_NAME.to_string(), handle)
            };
        #[cfg(not(target_arch = "wasm32"))]
        let (initial_cloud_name, cloud_handle) = (
            DEFAULT_CLOUD_NAME.to_string(),
            engine.assets.load_gaussian_npz(default_path.clone()),
        );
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
        #[cfg(target_arch = "wasm32")]
        let web_pointer_lock = WebPointerLock::install(winit_window)
            .expect("failed to install the browser pointer-lock lifecycle");
        let demo = Self {
            ui_pass,
            controls: OrbitControls::new(camera_pos, target),
            fps_counter: FpsCounter::new(),
            runtime_preset: GaussianRuntimePreset::Balanced,
            #[cfg(target_arch = "wasm32")]
            spz_untagged_source_frame: initial_spz_untagged_source_frame,
            #[cfg(not(target_arch = "wasm32"))]
            spz_untagged_source_frame: SpzUntaggedSourceFrame::default(),
            cloud_node,
            active_cloud: cloud_handle,
            event_tx,
            event_rx,
            request_serial: 0,
            cloud_request: Some(0),
            voxel_request: None,
            pending_cloud: Some(PendingCloud {
                request_id: 0,
                name: initial_cloud_name.clone(),
                handle: cloud_handle,
            }),
            current_cloud_name: None,
            cloud_loading_state: LoadingState::Loading(initial_cloud_name),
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
            visual_pick_request: None,
            selected_visual_hit: None,
            visual_selection_feedback: None,
            pending_navigation_action: None,
            navigation_invalidated: false,
            cursor_capture: CursorCaptureState::Released,
            #[cfg(target_arch = "wasm32")]
            web_pointer_lock,
            #[cfg(target_arch = "wasm32")]
            web_pointer_lock_failure_since: None,
            #[cfg(target_arch = "wasm32")]
            web_content_source: initial_cloud_source,
            #[cfg(target_arch = "wasm32")]
            web_voxel_source: None,
            #[cfg(target_arch = "wasm32")]
            web_stream_handle: None,
            #[cfg(target_arch = "wasm32")]
            web_stream_observation: None,
            #[cfg(target_arch = "wasm32")]
            web_gpu_ready_gate: None,
            #[cfg(target_arch = "wasm32")]
            web_walk_ready_observation: None,
            orbit_fov: 45.0_f32.to_radians(),
            walk_ready: false,
            collision_transform_error: None,
            walk_feedback: None,
        };

        #[cfg(target_arch = "wasm32")]
        let mut demo = demo;
        #[cfg(target_arch = "wasm32")]
        demo.load_web_launch_sources(&engine.assets);

        demo
    }

    fn on_lifecycle_changed(
        &mut self,
        engine: &mut Engine,
        window: &dyn Window,
        event: AppLifecycleEvent,
    ) {
        if event.current == AppLifecycleState::Active {
            return;
        }
        self.cancel_visual_selection(engine, true);
        self.walk_target.cancel();
        self.clear_scene_click();
        self.pending_navigation_action = None;
        self.pick_spawn_active = false;
        self.enter_point_and_go();
        self.release_walk_cursor(window);
    }

    fn on_event(&mut self, engine: &mut Engine, window: &dyn Window, event: &dyn Any) -> bool {
        let Some(event) = event.downcast_ref::<WindowEvent>() else {
            return false;
        };
        let winit_window = window
            .as_any()
            .downcast_ref::<winit::window::Window>()
            .expect("Expected winit window backend");

        if let WindowEvent::Resized(_) = event {
            let (width, height) = engine.size();
            self.ui_pass
                .resize(width, height, render_pixels_per_point(engine, window));
        }
        if matches!(event, WindowEvent::Focused(false)) {
            // A platform may stop scheduling frames immediately after focus
            // leaves, so do not defer Direct release to update().
            self.walk_target.cancel();
            self.enter_point_and_go();
            self.release_walk_cursor(window);
        }

        // Consumed egui events never enter Myth's input adapter, so buttons do
        // not become scene picks, Orbit drags, or Direct-mode capture requests.
        let consumed = self.ui_pass.handle_input(winit_window, event);

        if let WindowEvent::MouseInput {
            state,
            button: winit::event::MouseButton::Right,
            ..
        } = event
        {
            match state {
                winit::event::ElementState::Pressed
                    if !consumed
                        && self.navigation_mode == NavigationMode::Walk
                        && engine.lifecycle_state() == AppLifecycleState::Active
                        && engine.input.is_focused() =>
                {
                    // Browsers require pointer lock to be requested in the
                    // originating user-activation event. Native uses the same
                    // path so Direct consistently means "hold right button".
                    self.begin_direct_hold(window);
                }
                winit::event::ElementState::Released
                    if self.walk_interaction == WalkInteractionMode::Direct
                        || self.cursor_capture.is_active() =>
                {
                    // Handle release even when UI state changed while the
                    // button was held. It belongs to the Direct gesture that
                    // began outside UI and must never turn into a scene click.
                    self.end_direct_hold(window);
                }
                _ => {}
            }
        }

        consumed
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        #[cfg(target_arch = "wasm32")]
        self.process_web_pointer_lock_events(&mut engine.input, window, frame.time);
        self.poll_visual_selection(engine);
        let gaussian_gpu_stats = (
            engine.renderer.gaussian_residency_stats(),
            engine.renderer.gaussian_workset_stats(),
        );
        #[cfg(target_arch = "wasm32")]
        let web_gpu_stats = gaussian_gpu_stats;
        let render_extent = engine.size();
        let click_drag_threshold =
            WALK_CLICK_DRAG_THRESHOLD * render_pixels_per_point(engine, window);

        let Some(scene) = engine.scene_manager.active_scene_mut() else {
            return;
        };

        let selection_cloud_before_load = self.active_cloud;
        self.process_load_results(scene, &engine.assets);
        let selection_cloud_changed = self.active_cloud != selection_cloud_before_load;
        #[cfg(target_arch = "wasm32")]
        {
            let cloud = scene.gaussian_cloud(self.cloud_node);
            self.log_web_stream_state(cloud, &engine.assets);
            self.log_web_gpu_state(cloud, web_gpu_stats.0, web_gpu_stats.1);
        }
        if self.navigation_invalidated {
            if self.navigation_mode == NavigationMode::Walk {
                self.degrade_to_free_flight(
                    scene,
                    "Collision data changed; continuing in Free Flight without the previous collision spawn.",
                );
            }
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
        self.walk_ready = walk_query.as_ref().is_some_and(walk_query_is_usable)
            && self.cloud_request.is_none()
            && self.voxel_request.is_none();
        #[cfg(target_arch = "wasm32")]
        self.log_web_walk_readiness(walk_query.as_ref());

        let pending_navigation_action = self.pending_navigation_action.take();
        let toggle_navigation = engine.input.get_key_down(myth::resources::Key::Tab)
            || matches!(pending_navigation_action, Some(NavigationAction::Toggle));
        let toggle_collision = engine.input.get_key_down(myth::resources::Key::N)
            || matches!(
                pending_navigation_action,
                Some(NavigationAction::ToggleCollision)
            );
        let return_to_collision_spawn = matches!(
            pending_navigation_action,
            Some(NavigationAction::ReturnToCollisionSpawn)
        );
        let reset_walk = engine.input.get_key_down(myth::resources::Key::R);
        let escape_walk = engine.input.get_key_down(myth::resources::Key::Escape);
        let interaction_focus_ready =
            engine.input.is_focused() && !engine.input.focus_lost_this_frame();
        let walk_lost_focus = !interaction_focus_ready;
        let cursor_capture_continuous = match self.cursor_capture {
            CursorCaptureState::CapturedFresh => {
                self.cursor_capture = CursorCaptureState::Captured;
                false
            }
            CursorCaptureState::Captured => true,
            _ => false,
        };

        if matches!(pending_navigation_action, Some(NavigationAction::PickSpawn)) {
            self.exit_walk(scene, &mut engine.input, window);
            self.pick_spawn_active = true;
            self.walk_feedback = Some(
                "Spawn selection: click a walkable collision surface; Escape cancels.".to_string(),
            );
        }

        if escape_walk {
            if self.navigation_mode == NavigationMode::Walk {
                if self.walk_interaction == WalkInteractionMode::Direct
                    || self.cursor_capture.is_active()
                {
                    // Escape is a continuity break rather than the normal
                    // right-button release. Platforms may omit matching input
                    // releases when pointer lock ends.
                    engine.input.release_all_inputs();
                }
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
                            match self.enter_free_flight(scene) {
                                Ok(eye) => {
                                    self.walk_feedback = Some(format!(
                                        "No valid collision spawn near the camera ({error}); entered Free Flight at {eye:?}."
                                    ));
                                }
                                Err(free_error) => {
                                    self.walk_feedback = Some(format!(
                                        "First Person could not start: collision spawn failed ({error}) and Free Flight failed ({free_error})."
                                    ));
                                }
                            }
                        }
                    } else {
                        match self.enter_free_flight(scene) {
                            Ok(eye) => {
                                self.walk_feedback = Some(format!(
                                    "Free Flight enabled at {eye:?}; collision is unavailable. Hold right mouse for Direct movement."
                                ));
                            }
                            Err(error) => {
                                self.walk_feedback =
                                    Some(format!("First Person could not start: {error}."));
                            }
                        }
                    }
                }
                NavigationMode::Walk => self.exit_walk(scene, &mut engine.input, window),
            }
        }

        if toggle_collision && self.navigation_mode == NavigationMode::Walk {
            let constraint = self.walk_controls.as_ref().map(WalkControls::constraint);
            match constraint {
                Some(FirstPersonConstraint::Collision) => {
                    if let Some(walk) = self.walk_controls.as_mut() {
                        walk.enter_free_flight();
                    }
                    self.walk_target.cancel();
                    self.walk_feedback = Some(
                        "No-clip enabled. Hold right mouse and use WASD; Space/Q move up/down. Press N to retry collision."
                            .to_string(),
                    );
                }
                Some(FirstPersonConstraint::FreeFlight) => {
                    if !self.walk_ready {
                        self.walk_feedback = Some(format!(
                            "Collision remains disabled: {}",
                            self.walk_unavailable_message()
                        ));
                    } else if let (Some(walk), Some(query)) =
                        (self.walk_controls.as_mut(), walk_query.as_ref())
                    {
                        match walk.try_enable_collision(query) {
                            Ok(true) => {
                                self.walk_feedback =
                                    Some("Collision enabled at the current position.".to_string());
                            }
                            Ok(false) => {
                                self.walk_feedback = Some(
                                    "Collision was not enabled because the character capsule overlaps solid space. Continue in No-clip or return to the safe spawn."
                                        .to_string(),
                                );
                            }
                            Err(error) => {
                                self.walk_feedback = Some(format!(
                                    "Collision could not be enabled ({error}); Free Flight remains active."
                                ));
                            }
                        }
                    }
                }
                None => {}
            }
        }

        if return_to_collision_spawn && self.navigation_mode == NavigationMode::Walk {
            if self.walk_ready {
                let restored = self
                    .walk_controls
                    .as_mut()
                    .and_then(WalkControls::reset_to_collision_spawn);
                if let Some(eye) = restored {
                    self.walk_target.cancel();
                    self.enter_point_and_go();
                    if let Some(walk) = self.walk_controls.as_ref() {
                        let _ = scene.edit_main_camera_bundle(|transform, _| {
                            walk.apply_camera(transform);
                        });
                    }
                    self.walk_feedback = Some(format!(
                        "Returned to the safe spawn at {eye:?}; collision is enabled."
                    ));
                } else {
                    self.walk_feedback =
                        Some("This First Person session has no safe collision spawn.".to_string());
                }
            } else {
                self.walk_feedback =
                    Some("The original safe collision spawn is no longer available.".to_string());
            }
        }

        let scene_click_mode = self.scene_click_mode();
        let accepts_scene_click = interaction_focus_ready
            && !self.cursor_capture.is_active()
            && scene_click_mode != SceneClickMode::Disabled;
        let click_pixel =
            self.collect_scene_click(&engine.input, accepts_scene_click, click_drag_threshold);
        let mut visual_selection_pixel = None;

        if let Some(pixel) = click_pixel {
            match scene_click_mode {
                SceneClickMode::VisualSelection => {
                    visual_selection_pixel = Some(pixel);
                }
                SceneClickMode::WalkSpawn | SceneClickMode::WalkTarget => {
                    let mut ray = None;
                    let (width, height) = render_extent;
                    let viewport = Vec2::new(width as f32, height as f32);
                    let _ = scene.edit_main_camera_bundle(|_, camera| {
                        ray = camera.screen_ray(pixel, viewport);
                    });
                    let hit = walk_query.as_ref().and_then(|query| {
                        ray.and_then(|ray| {
                            query.raycast_occupied(
                                ray.origin,
                                ray.direction,
                                WALK_PICK_MAX_DISTANCE,
                            )
                        })
                    });

                    if scene_click_mode == SceneClickMode::WalkSpawn {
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
                    } else {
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
                                    self.walk_feedback =
                                        Some(format!("Walk target rejected: {error}"));
                                }
                            }
                        } else {
                            self.walk_feedback = Some(
                                "Point-and-Go click missed occupied collision data.".to_string(),
                            );
                        }
                    }
                }
                SceneClickMode::Disabled => {}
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
                                self.walk_feedback = Some(format!(
                                    "First Person reset to {eye:?}; the spawn's saved collision mode was restored."
                                ));
                            }
                        });
                    } else {
                        walk_query_missing = true;
                    }
                } else if let Some(walk) = self.walk_controls.as_mut() {
                    let constraint = walk.constraint();
                    if constraint == FirstPersonConstraint::Collision && walk_query.is_none() {
                        walk_query_missing = true;
                    } else {
                        let manual_command = WalkCommand::from_input(
                            &engine.input,
                            self.walk_interaction == WalkInteractionMode::Direct
                                && cursor_capture_continuous
                                && self.cursor_capture.is_captured(),
                            walk.config(),
                        );
                        let manual_locomotion_requested = [
                            myth::resources::Key::W,
                            myth::resources::Key::A,
                            myth::resources::Key::S,
                            myth::resources::Key::D,
                            myth::resources::Key::Space,
                            myth::resources::Key::Q,
                        ]
                        .into_iter()
                        .any(|key| engine.input.get_key(key));
                        let command = match constraint {
                            FirstPersonConstraint::FreeFlight => {
                                self.walk_target.cancel();
                                if self.walk_interaction == WalkInteractionMode::Direct {
                                    manual_command
                                } else {
                                    WalkCommand::default()
                                }
                            }
                            FirstPersonConstraint::Collision if manual_locomotion_requested => {
                                self.walk_target.cancel();
                                manual_command
                            }
                            FirstPersonConstraint::Collision => match self.walk_interaction {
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
                                            WalkTargetStatus::Idle
                                            | WalkTargetStatus::Navigating => {}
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
                            },
                        };
                        let _ = scene.edit_main_camera_bundle(|transform, _| {
                            let result = match constraint {
                                FirstPersonConstraint::Collision => walk.advance_colliding(
                                    walk_query
                                        .as_ref()
                                        .expect("collision constraint checked the query above"),
                                    command,
                                    frame.dt,
                                ),
                                FirstPersonConstraint::FreeFlight => {
                                    walk.advance_free_flight(command, frame.dt)
                                }
                            };
                            if let Err(error) = result {
                                walk_error = Some(error);
                            }
                            walk.apply_camera(transform);
                        });
                    }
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
                    "First Person reset to its spawn at {eye:?} after a controller error: {error}"
                ));
            } else {
                walk_query_missing = true;
            }
        }
        if walk_query_missing {
            self.degrade_to_free_flight(
                scene,
                "Collision became unavailable; continuing in Free Flight.",
            );
        }

        let cursor_capture_desired = self.navigation_mode == NavigationMode::Walk
            && self.walk_interaction == WalkInteractionMode::Direct
            && interaction_focus_ready;
        if self.cursor_capture.is_active() && !cursor_capture_desired {
            self.release_walk_cursor(window);
        }

        if selection_cloud_changed {
            self.cancel_visual_selection(engine, false);
        } else if self.scene_click_mode() != SceneClickMode::VisualSelection {
            if self.cancel_visual_selection(engine, false) {
                self.visual_selection_feedback = Some(
                    "Pending visual selection cancelled by the active navigation interaction."
                        .to_string(),
                );
            }
        } else if let Some(pixel) = visual_selection_pixel {
            self.request_visual_selection(engine, pixel, render_extent);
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
        let preset_changed = self.render_ui(
            &egui_ctx,
            &engine.assets,
            engine.renderer.settings(),
            gaussian_gpu_stats.0,
            gaussian_gpu_stats.1,
        );
        self.ui_pass.end_frame(winit_window);
        if preset_changed {
            engine.apply_gaussian_runtime_preset(self.runtime_preset);
        }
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
            NavigationMode::Walk => match (
                self.walk_controls.as_ref().map(WalkControls::constraint),
                self.walk_interaction,
            ) {
                (Some(FirstPersonConstraint::Collision), WalkInteractionMode::PointAndGo) => {
                    "First Person / Collision / Point-and-Go"
                }
                (Some(FirstPersonConstraint::Collision), WalkInteractionMode::Direct) => {
                    "First Person / Collision / Direct"
                }
                (Some(FirstPersonConstraint::FreeFlight), WalkInteractionMode::PointAndGo) => {
                    "First Person / Free Flight / Selection"
                }
                (Some(FirstPersonConstraint::FreeFlight), WalkInteractionMode::Direct) => {
                    "First Person / Free Flight / Direct"
                }
                (None, _) => "First Person",
            },
        }
    }

    fn free_flight_active(&self) -> bool {
        self.walk_controls
            .as_ref()
            .is_some_and(|walk| walk.constraint() == FirstPersonConstraint::FreeFlight)
    }

    fn passive_interaction_label(&self) -> &'static str {
        if self.free_flight_active() {
            "Gaussian visual selection is active."
        } else {
            "Point-and-Go is active."
        }
    }

    fn scene_click_mode(&self) -> SceneClickMode {
        match self.navigation_mode {
            NavigationMode::Orbit if self.pick_spawn_active => SceneClickMode::WalkSpawn,
            NavigationMode::Orbit => SceneClickMode::VisualSelection,
            NavigationMode::Walk
                if self.walk_interaction == WalkInteractionMode::PointAndGo
                    && self.walk_controls.as_ref().is_some_and(|walk| {
                        walk.constraint() == FirstPersonConstraint::Collision
                    }) =>
            {
                SceneClickMode::WalkTarget
            }
            NavigationMode::Walk if self.walk_interaction == WalkInteractionMode::PointAndGo => {
                SceneClickMode::VisualSelection
            }
            NavigationMode::Walk => SceneClickMode::Disabled,
        }
    }

    fn scene_click_mode_label(&self) -> &'static str {
        match self.scene_click_mode() {
            SceneClickMode::VisualSelection => "Selection (rendered Gaussian)",
            SceneClickMode::WalkSpawn => "Walk spawn (voxel collision)",
            SceneClickMode::WalkTarget => "Walk target (voxel collision)",
            SceneClickMode::Disabled => "Direct navigation (scene clicks disabled)",
        }
    }

    fn poll_visual_selection(&mut self, engine: &Engine) {
        let Some(request) = self.visual_pick_request else {
            return;
        };
        match engine.try_resolve_visual_pick(request) {
            Ok(VisualPickStatus::Ready(result)) => {
                self.visual_pick_request = None;
                self.selected_visual_hit = result.hit;
                self.visual_selection_feedback = Some(match result.hit {
                    Some(_) => format!(
                        "Visual selection ready ({:?}); it is not used as a Walk target.",
                        result.coverage
                    ),
                    None => format!(
                        "Selection missed {:?}; voxel collision was not queried.",
                        result.coverage
                    ),
                });
            }
            Ok(_) => {}
            Err(error) => {
                self.visual_pick_request = None;
                self.selected_visual_hit = None;
                self.visual_selection_feedback =
                    Some(format!("Visual selection did not complete: {error}."));
            }
        }
    }

    fn cancel_visual_selection(&mut self, engine: &Engine, clear_result: bool) -> bool {
        let cancelled = if let Some(request) = self.visual_pick_request.take() {
            let _ = engine.cancel_visual_pick(request);
            true
        } else {
            false
        };
        if clear_result {
            self.selected_visual_hit = None;
            self.visual_selection_feedback = None;
        }
        cancelled
    }

    fn request_visual_selection(
        &mut self,
        engine: &Engine,
        pixel: Vec2,
        render_extent: (u32, u32),
    ) {
        let _ = self.cancel_visual_selection(engine, false);
        self.selected_visual_hit = None;
        let extent = Vec2::new(render_extent.0 as f32, render_extent.1 as f32);
        if !pixel.is_finite()
            || pixel.x < 0.0
            || pixel.y < 0.0
            || pixel.x >= extent.x
            || pixel.y >= extent.y
        {
            self.visual_selection_feedback =
                Some("Selection click fell outside the render target.".to_string());
            return;
        }

        let physical_pixel = pixel.floor().as_uvec2();
        match engine.request_visual_pick(physical_pixel, VisualPickOptions::default()) {
            Ok(request) => {
                self.visual_pick_request = Some(request);
                self.visual_selection_feedback = None;
            }
            Err(error) => {
                self.visual_selection_feedback =
                    Some(format!("Unable to start visual selection: {error}."));
            }
        }
    }

    fn next_request_id(&mut self) -> u64 {
        self.request_serial = self
            .request_serial
            .checked_add(1)
            .expect("viewer asset request id overflowed");
        self.request_serial
    }

    #[cfg(target_arch = "wasm32")]
    fn load_web_launch_sources(&mut self, assets: &AssetServer) {
        let launch = match web_launch_sources() {
            Ok(launch) => launch,
            Err(error) => {
                log::error!(
                    "GAUSSIAN_WEB_VIEWER {}",
                    serde_json::json!({ "version": 1, "event": "launch_error", "error": error })
                );
                self.cloud_loading_state = LoadingState::Error(error);
                return;
            }
        };
        self.spz_untagged_source_frame = launch.spz_frame;

        if let Some(content) = launch.content {
            let already_queued = content == self.web_content_source && self.pending_cloud.is_some();
            if !already_queued {
                self.web_content_source.clone_from(&content);
                let name = source_filename(&content).to_string();
                let request_id = self.start_cloud_request(assets, name.clone());
                if let Some(format) = CloudFormat::from_name(&content) {
                    let handle =
                        format.load_from_source(assets, content, self.spz_untagged_source_frame);
                    self.begin_loading_cloud(assets, request_id, name, handle);
                } else {
                    let error = "content must end in .npz, .ply, .spz, .sog, or lod-meta.json";
                    self.log_web_asset_error("cloud", error);
                    self.finish_cloud_failure(assets, request_id, error);
                }
            }
        }

        if let Some(voxel) = launch.voxel {
            match normalize_voxel_source(voxel) {
                Ok(source) => {
                    self.web_voxel_source = Some(source.clone());
                    let name = source_filename(&source).to_string();
                    let request = self.start_voxel_request(assets, name.clone());
                    let handle = assets.load_voxel_collision(source);
                    self.begin_loading_voxel(assets, request, name, handle);
                }
                Err(error) => {
                    self.log_web_asset_error("voxel", &error);
                    self.voxel_loading_state = LoadingState::Error(error.clone());
                    self.walk_feedback = Some(error);
                }
            }
        }

        let content = web_source_display(&self.web_content_source);
        let voxel = self.web_voxel_source.as_deref().map(web_source_display);
        log::info!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "launch",
                "content": content,
                "voxel": voxel,
                "spz_frame": spz_source_frame_key(self.spz_untagged_source_frame),
            })
        );
    }

    #[cfg(target_arch = "wasm32")]
    fn log_web_stream_state(&mut self, handle: Option<GaussianCloudHandle>, assets: &AssetServer) {
        if self.web_stream_handle != handle {
            self.web_stream_handle = handle;
            self.web_stream_observation = None;
        }
        let Some(handle) = handle else {
            return;
        };
        let Some(snapshot) = assets.gaussian_stream_snapshot(handle) else {
            return;
        };
        let stats = snapshot.stats();
        let settled =
            snapshot.coarse_ready() && stats.queued == 0 && stats.loading == 0 && stats.failed == 0;
        let observation = WebStreamObservation {
            cache_revision: snapshot.cache_revision(),
            coarse_ready: snapshot.coarse_ready(),
            requested: stats.requested,
            queued: stats.queued,
            loading: stats.loading,
            ready: stats.ready,
            failed: stats.failed,
            retries: stats.retries,
            cache_bytes: stats.cache_bytes,
            evictions: stats.evictions,
            settled,
        };
        if self.web_stream_observation == Some(observation) {
            return;
        }

        let previous = self.web_stream_observation.replace(observation);
        let content = web_source_display(&self.web_content_source);
        log::info!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "stream_stats",
                "content": content,
                "cache_revision": observation.cache_revision,
                "coarse_ready": observation.coarse_ready,
                "settled": observation.settled,
                "requested": observation.requested,
                "queued": observation.queued,
                "loading": observation.loading,
                "ready": observation.ready,
                "failed": observation.failed,
                "retries": observation.retries,
                "cache_bytes": observation.cache_bytes,
                "evictions": observation.evictions,
            })
        );
        if observation.coarse_ready && !previous.is_some_and(|value| value.coarse_ready) {
            let content = web_source_display(&self.web_content_source);
            log::info!(
                "GAUSSIAN_WEB_VIEWER {}",
                serde_json::json!({
                    "version": 1,
                    "event": "coarse_ready",
                    "content": content,
                    "cache_revision": observation.cache_revision,
                })
            );
        }
        if observation.settled && !previous.is_some_and(|value| value.settled) {
            let content = web_source_display(&self.web_content_source);
            log::info!(
                "GAUSSIAN_WEB_VIEWER {}",
                serde_json::json!({
                    "version": 1,
                    "event": "settled",
                    "content": content,
                    "cache_revision": observation.cache_revision,
                    "ready": observation.ready,
                    "failed": observation.failed,
                    "cache_bytes": observation.cache_bytes,
                })
            );
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn log_web_gpu_state(
        &mut self,
        handle: Option<GaussianCloudHandle>,
        residency: Option<myth::GaussianResidencyStats>,
        workset: Option<myth::GaussianWorksetStats>,
    ) {
        let Some(handle) = handle else {
            self.web_gpu_ready_gate = None;
            return;
        };

        if self.web_gpu_ready_gate.map(|gate| gate.handle) != Some(handle) {
            self.web_gpu_ready_gate = Some(WebGpuReadyGate {
                handle,
                baseline_submitted_frame: workset.map(GaussianWorksetStats::submitted_frame),
                emitted: false,
            });
            // Renderer telemetry belongs to the previously submitted scene.
            // A newly installed cloud must produce a later submission before
            // this gate can attribute residency/workset state to its handle.
            return;
        }
        let gate = self
            .web_gpu_ready_gate
            .as_ref()
            .expect("Web GPU gate was initialized for the current handle");
        if gate.emitted {
            return;
        }
        let (Some(residency), Some(workset)) = (residency, workset) else {
            return;
        };
        if residency.submitted_frame() != workset.submitted_frame()
            || gate
                .baseline_submitted_frame
                .is_some_and(|baseline| workset.submitted_frame() <= baseline)
            || residency.resident_units() == 0
            || residency.resident_source_bytes() == 0
            || workset.workset_count() == 0
            || workset.candidate_splats() == 0
            || workset.selected_splats() == 0
            || self
                .web_stream_observation
                .is_some_and(|observation| !observation.coarse_ready)
        {
            return;
        }

        self.web_gpu_ready_gate
            .as_mut()
            .expect("Web GPU gate was initialized for the current handle")
            .emitted = true;
        let content = web_source_display(&self.web_content_source);
        log::info!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "gpu_ready",
                "content": content,
                "submitted_frame": workset.submitted_frame(),
                "resident_units": residency.resident_units(),
                "resident_source_bytes": residency.resident_source_bytes(),
                "worksets": workset.workset_count(),
                "candidate_splats": workset.candidate_splats(),
                "selected_splats": workset.selected_splats(),
            })
        );
    }

    #[cfg(target_arch = "wasm32")]
    fn log_web_walk_readiness(
        &mut self,
        query: Option<&TransformedCollision<'_, VoxelCollisionAsset>>,
    ) {
        if !self.walk_ready {
            self.web_walk_ready_observation = None;
            return;
        }
        if self.web_walk_ready_observation == self.voxel_collision {
            return;
        }
        let Some(query) = query else {
            return;
        };
        let descriptor = query.local_query().descriptor();
        let voxel = self.web_voxel_source.as_deref().map(web_source_display);
        log::info!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "walk_ready",
                "voxel": voxel,
                "node_count": descriptor.node_count,
                "leaf_data_count": descriptor.leaf_data_count,
            })
        );
        self.web_walk_ready_observation = self.voxel_collision;
    }

    #[cfg(target_arch = "wasm32")]
    fn log_web_asset_error(&self, asset: &'static str, error: &str) {
        let content = web_source_display(&self.web_content_source);
        let voxel = self.web_voxel_source.as_deref().map(web_source_display);
        let error = self.redact_web_log_text(error);
        log::error!(
            "GAUSSIAN_WEB_VIEWER {}",
            serde_json::json!({
                "version": 1,
                "event": "asset_error",
                "asset": asset,
                "content": content,
                "voxel": voxel,
                "error": error,
            })
        );
    }

    #[cfg(target_arch = "wasm32")]
    fn redact_web_log_text(&self, text: &str) -> String {
        let mut redacted = asset_diagnostic_for_log(text, &self.web_content_source);
        if let Some(source) = self.web_voxel_source.as_deref() {
            redacted = asset_diagnostic_for_log(&redacted, source);
        }
        redacted
    }

    // `self` supplies the URL redaction context on Web; native intentionally
    // keeps the same call path while preserving its complete local diagnostic.
    #[cfg_attr(not(target_arch = "wasm32"), allow(clippy::unused_self))]
    fn log_asset_diagnostic(&self, error: &str) {
        #[cfg(target_arch = "wasm32")]
        {
            let error = self.redact_web_log_text(error);
            log::error!("{error}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        log::error!("{error}");
    }

    fn discard_pending_cloud(&mut self, assets: &AssetServer, retain_active: bool) {
        if let Some(pending) = self.pending_cloud.take()
            && (!retain_active || pending.handle != self.active_cloud)
        {
            assets.gaussian_clouds.remove(pending.handle);
        }
    }

    fn discard_pending_voxel(&mut self, assets: &AssetServer, retain_active: bool) {
        if let Some(pending) = self.pending_voxel.take()
            && (!retain_active || Some(pending.handle) != self.voxel_collision)
        {
            assets.voxel_collisions.remove(pending.handle);
        }
    }

    fn start_cloud_request(&mut self, assets: &AssetServer, label: String) -> u64 {
        let request_id = self.next_request_id();
        self.cloud_request = Some(request_id);
        self.discard_pending_cloud(assets, true);

        // Any older sidecar request belongs to the currently displayed cloud.
        // A sidecar selected after this point records this cloud request as its
        // dependency and cannot be activated unless the cloud succeeds.
        if self.voxel_request.take().is_some() {
            self.discard_pending_voxel(assets, true);
            self.voxel_loading_state = LoadingState::Idle;
        }
        self.cloud_loading_state = LoadingState::Loading(label);
        request_id
    }

    fn start_voxel_request(&mut self, assets: &AssetServer, label: String) -> VoxelRequest {
        let request = VoxelRequest {
            id: self.next_request_id(),
            cloud_dependency: self.cloud_request,
        };
        self.voxel_request = Some(request);
        self.discard_pending_voxel(assets, true);
        self.voxel_loading_state = LoadingState::Loading(label);
        self.walk_feedback = Some("Loading Walk collision sidecar...".to_string());
        request
    }

    fn begin_loading_cloud(
        &mut self,
        assets: &AssetServer,
        request_id: u64,
        name: String,
        handle: GaussianCloudHandle,
    ) {
        if self.cloud_request != Some(request_id) {
            let retained_by_current_request = self
                .pending_cloud
                .as_ref()
                .is_some_and(|pending| pending.handle == handle);
            if handle != self.active_cloud && !retained_by_current_request {
                assets.gaussian_clouds.remove(handle);
            }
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
        assets: &AssetServer,
        request: VoxelRequest,
        name: String,
        handle: VoxelCollisionHandle,
    ) {
        if self.voxel_request != Some(request) {
            let retained_by_current_request = self
                .pending_voxel
                .as_ref()
                .is_some_and(|pending| pending.handle == handle);
            if Some(handle) != self.voxel_collision && !retained_by_current_request {
                assets.voxel_collisions.remove(handle);
            }
            return;
        }
        self.pending_voxel = Some(PendingVoxel {
            request,
            name: name.clone(),
            handle,
        });
        self.voxel_loading_state = LoadingState::Loading(name);
    }

    fn finish_cloud_failure(&mut self, assets: &AssetServer, request_id: u64, error: &str) {
        if self.cloud_request != Some(request_id) {
            return;
        }
        self.cloud_request = None;
        let retain_loaded_active = assets.gaussian_clouds.get(self.active_cloud).is_some();
        self.discard_pending_cloud(assets, retain_loaded_active);
        self.cloud_loading_state = LoadingState::Error(error.to_string());

        if self
            .voxel_request
            .is_some_and(|request| request.cloud_dependency == Some(request_id))
        {
            self.voxel_request = None;
            self.discard_pending_voxel(assets, true);
            self.voxel_loading_state = LoadingState::Error(format!(
                "Collision was not activated because its Gaussian cloud failed: {error}"
            ));
        }
    }

    fn finish_voxel_failure(&mut self, assets: &AssetServer, request: VoxelRequest, error: String) {
        if self.voxel_request != Some(request) {
            return;
        }
        self.voxel_request = None;
        self.discard_pending_voxel(assets, true);
        self.voxel_loading_state = LoadingState::Error(error);
    }

    fn cancel_navigation_interaction(&mut self) {
        self.pick_spawn_active = false;
        self.walk_target.cancel();
        self.clear_scene_click();
    }

    fn invalidate_navigation(&mut self) {
        self.navigation_invalidated = true;
        self.cancel_navigation_interaction();
    }

    fn process_load_results(&mut self, scene: &mut Scene, assets: &AssetServer) {
        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                #[cfg(not(target_arch = "wasm32"))]
                ViewerEvent::CloudPathSelected {
                    request_id,
                    path,
                    spz_untagged_source_frame,
                } => {
                    if self.cloud_request == Some(request_id) {
                        let name = display_name_from_path(&path);
                        if let Some(format) = CloudFormat::from_path(&path) {
                            let handle = format.load_from_source(
                                assets,
                                path.to_string_lossy().into_owned(),
                                spz_untagged_source_frame,
                            );
                            self.begin_loading_cloud(assets, request_id, name, handle);
                        } else {
                            let error =
                                format!("Unsupported Gaussian file type: {}", path.display());
                            self.finish_cloud_failure(assets, request_id, &error);
                        }
                    }
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::CloudBytesSelected {
                    request_id,
                    name,
                    data,
                    spz_untagged_source_frame,
                } => {
                    if self.cloud_request == Some(request_id) {
                        let assets = assets.clone();
                        let tx = self.event_tx.clone();
                        execute_future(async move {
                            send_cloud_from_bytes(
                                name,
                                data,
                                &assets,
                                &tx,
                                request_id,
                                spz_untagged_source_frame,
                            );
                        });
                    }
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::CloudQueued {
                    request_id,
                    name,
                    handle,
                } => {
                    self.begin_loading_cloud(assets, request_id, name, handle);
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::CloudLoadError { request_id, error } => {
                    if self.cloud_request == Some(request_id) {
                        self.log_asset_diagnostic(&error);
                        #[cfg(target_arch = "wasm32")]
                        self.log_web_asset_error("cloud", &error);
                        self.finish_cloud_failure(assets, request_id, &error);
                    }
                }
                ViewerEvent::CloudCancelled { request_id } => {
                    if self.cloud_request == Some(request_id) {
                        self.finish_cloud_failure(
                            assets,
                            request_id,
                            "Gaussian file selection was cancelled.",
                        );
                        self.cloud_loading_state = LoadingState::Idle;
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                ViewerEvent::VoxelPathSelected { request, path } => {
                    if self.voxel_request == Some(request) {
                        let name = display_name_from_path(&path);
                        if is_voxel_name(&name) {
                            let handle = assets.load_voxel_collision(path);
                            self.begin_loading_voxel(assets, request, name, handle);
                        } else {
                            let error = format!(
                                "Unsupported voxel collision file '{}'; choose .voxel.json or .voxel.zip",
                                path.display()
                            );
                            self.finish_voxel_failure(assets, request, error);
                        }
                    }
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::VoxelBytesSelected {
                    request,
                    name,
                    data,
                } => {
                    if self.voxel_request == Some(request) {
                        let assets = assets.clone();
                        let tx = self.event_tx.clone();
                        execute_future(async move {
                            send_voxel_from_bytes(name, data, &assets, &tx, request);
                        });
                    }
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::VoxelQueued {
                    request,
                    name,
                    handle,
                } => {
                    self.begin_loading_voxel(assets, request, name, handle);
                }
                #[cfg(target_arch = "wasm32")]
                ViewerEvent::VoxelLoadError { request, error } => {
                    if self.voxel_request == Some(request) {
                        self.log_asset_diagnostic(&error);
                        #[cfg(target_arch = "wasm32")]
                        self.log_web_asset_error("voxel", &error);
                        self.finish_voxel_failure(assets, request, error);
                    }
                }
                ViewerEvent::VoxelCancelled { request } => {
                    if self.voxel_request == Some(request) {
                        self.finish_voxel_failure(
                            assets,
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
                self.apply_loaded_cloud(scene, assets, pending.name, pending.handle, &asset);
                #[cfg(target_arch = "wasm32")]
                {
                    let content = web_source_display(&self.web_content_source);
                    log::info!(
                        "GAUSSIAN_WEB_VIEWER {}",
                        serde_json::json!({
                            "version": 1,
                            "event": "cloud_ready",
                            "content": content,
                            "streamed": assets.gaussian_stream_snapshot(pending.handle).is_some(),
                            "points": asset.num_points(),
                        })
                    );
                }
            } else if let Some(error) = assets.gaussian_clouds.get_error(pending.handle) {
                let error = format!("Failed to load '{}': {error}", pending.name);
                self.log_asset_diagnostic(&error);
                #[cfg(target_arch = "wasm32")]
                self.log_web_asset_error("cloud", &error);
                self.finish_cloud_failure(assets, pending.request_id, &error);
            }
        }

        if self.cloud_request.is_none()
            && let Some(pending) = self.pending_voxel.clone()
        {
            if assets.voxel_collisions.get(pending.handle).is_some() {
                self.pending_voxel = None;
                self.voxel_request = None;
                let previous = self.voxel_collision.replace(pending.handle);
                let collision_changed = previous != Some(pending.handle);
                if let Some(previous) = previous
                    && collision_changed
                {
                    assets.voxel_collisions.remove(previous);
                }
                if collision_changed {
                    self.cancel_navigation_interaction();
                    if self.navigation_mode == NavigationMode::Walk
                        && self.walk_controls.as_ref().is_some_and(|walk| {
                            walk.constraint() == FirstPersonConstraint::Collision
                                || walk.has_collision_spawn()
                        })
                    {
                        self.navigation_invalidated = true;
                    }
                }
                self.current_voxel_name = Some(pending.name.clone());
                self.voxel_loading_state = LoadingState::Idle;
                self.walk_feedback = Some(if self.navigation_mode == NavigationMode::Walk {
                    format!(
                        "Collision '{}' is ready. Move to clear space and press N to enable it, or return to Orbit and choose a safe spawn.",
                        pending.name
                    )
                } else {
                    format!(
                        "Collision '{}' is ready. Press Tab near the floor or choose a Walk spawn surface.",
                        pending.name
                    )
                });
                #[cfg(target_arch = "wasm32")]
                {
                    let voxel = self.web_voxel_source.as_deref().map(web_source_display);
                    log::info!(
                        "GAUSSIAN_WEB_VIEWER {}",
                        serde_json::json!({
                            "version": 1,
                            "event": "voxel_ready",
                            "voxel": voxel,
                        })
                    );
                }
            } else if let Some(error) = assets.voxel_collisions.get_error(pending.handle) {
                let error = format!("Failed to load '{}': {error}", pending.name);
                self.log_asset_diagnostic(&error);
                #[cfg(target_arch = "wasm32")]
                self.log_web_asset_error("voxel", &error);
                self.finish_voxel_failure(assets, pending.request, error);
            }
        }
    }

    fn apply_loaded_cloud(
        &mut self,
        scene: &mut Scene,
        assets: &AssetServer,
        name: String,
        handle: GaussianCloudHandle,
        asset: &GaussianAsset,
    ) {
        scene.set_gaussian_cloud(self.cloud_node, handle);
        let previous_cloud = std::mem::replace(&mut self.active_cloud, handle);
        let cloud_changed = previous_cloud != handle;
        if cloud_changed {
            assets.gaussian_clouds.remove(previous_cloud);
        }
        let target = asset.source_to_render_local_point(asset.center());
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

        if cloud_changed {
            // A completed cloud replacement is the transaction boundary for
            // navigation. Picker cancellation and load failure leave the
            // previous controller untouched; a successful replacement starts
            // Free Flight from the new asset's framed camera instead of
            // reapplying a pose expressed in the old asset's coordinates.
            self.navigation_invalidated = false;
            self.cancel_navigation_interaction();
            if self.navigation_mode == NavigationMode::Walk {
                let walk = WalkControls::new_free_flight(camera_position, target);
                let _ = scene.edit_main_camera_bundle(|transform, camera| {
                    camera.set_fov(WALK_FOV);
                    walk.apply_camera(transform);
                });
                self.walk_controls = Some(walk);
                self.enter_point_and_go();
            }
            self.selected_visual_hit = None;
            self.visual_selection_feedback =
                Some("Cloud changed; the previous visual selection was cleared.".to_string());
            // Collision sidecars are tied to one Gaussian asset and must never
            // be silently reused after a successful cloud replacement. A new
            // request may intentionally deduplicate to the old handle, so keep
            // that storage allocation alive until the pending request settles.
            if let Some(previous) = self.voxel_collision.take()
                && self
                    .pending_voxel
                    .as_ref()
                    .is_none_or(|pending| pending.handle != previous)
            {
                assets.voxel_collisions.remove(previous);
            }
            self.current_voxel_name = None;
            self.collision_transform_error = None;
            if self.voxel_request.is_none() {
                self.voxel_loading_state = LoadingState::Idle;
            }
            self.walk_ready = false;
            self.walk_feedback = Some(
                "Cloud changed; Free Flight remains available. Load its matching .voxel sidecar only for collision and Point-and-Go."
                    .into(),
            );
        }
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
            "First Person collision enabled at {spawn:?}. Left click or WASD to move; hold right mouse for Direct look."
        ));
        Ok(spawn)
    }

    fn enter_free_flight(&mut self, scene: &mut Scene) -> Result<Vec3, WalkControlsError> {
        let Some(camera) = scene.active_camera.and_then(|handle| scene.node(handle)) else {
            return Err(WalkControlsError::InvalidPose);
        };
        let eye = camera.transform.position;
        let target = eye + camera.transform.rotation * Vec3::NEG_Z;
        let walk = WalkControls::new_free_flight(eye, target);
        let spawn = walk.eye_position();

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
        Ok(spawn)
    }

    fn degrade_to_free_flight(&mut self, scene: &mut Scene, message: &str) {
        let Some(walk) = self.walk_controls.as_mut() else {
            return;
        };
        let collision_spawn_became_invalid =
            walk.constraint() == FirstPersonConstraint::Collision || walk.has_collision_spawn();
        walk.enter_free_flight();
        if collision_spawn_became_invalid {
            // The previous collision spawn belongs to the unavailable query.
            // Make the current pose the new reset destination instead of
            // retaining a misleading collision recovery path. An existing
            // Free Flight session keeps its original reset pose.
            walk.commit_free_flight_spawn();
        }
        let _ = scene.edit_main_camera_bundle(|transform, _| walk.apply_camera(transform));
        self.walk_target.cancel();
        self.enter_point_and_go();
        self.walk_feedback = Some(message.to_string());
    }

    fn exit_walk(
        &mut self,
        scene: &mut Scene,
        input: &mut myth::resources::Input,
        window: &dyn Window,
    ) {
        if self.walk_interaction == WalkInteractionMode::Direct || self.cursor_capture.is_active() {
            input.release_all_inputs();
        }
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
        #[cfg(target_arch = "wasm32")]
        {
            self.web_pointer_lock_failure_since = None;
        }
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

    fn begin_direct_hold(&mut self, window: &dyn Window) {
        let entering_direct = self.walk_interaction != WalkInteractionMode::Direct;
        if (entering_direct || !self.cursor_capture.is_active()) && self.capture_walk_cursor(window)
        {
            self.walk_target.cancel();
            self.clear_scene_click();
            self.walk_interaction = WalkInteractionMode::Direct;
            self.walk_feedback = Some(if self.cursor_capture.is_captured() {
                if self.free_flight_active() {
                    "Free Flight Direct: WASD moves, Space/Q rises/falls; release right mouse for visual selection."
                        .to_string()
                } else {
                    "Walk Direct: WASD moves, Space jumps; release right mouse for Point-and-Go."
                        .to_string()
                }
            } else {
                "Waiting for browser pointer lock...".to_string()
            });
        }
    }

    fn end_direct_hold(&mut self, window: &dyn Window) {
        let was_direct =
            self.walk_interaction == WalkInteractionMode::Direct || self.cursor_capture.is_active();
        self.enter_point_and_go();
        self.release_walk_cursor(window);
        if was_direct && self.navigation_mode == NavigationMode::Walk {
            self.walk_feedback = Some(format!(
                "Direct hold released; {}",
                self.passive_interaction_label()
            ));
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn process_web_pointer_lock_events(
        &mut self,
        input: &mut myth::resources::Input,
        window: &dyn Window,
        frame_time: f32,
    ) {
        if self.cursor_capture == CursorCaptureState::ReleasePending
            && !self.web_pointer_lock.is_locked()
        {
            // Browsers can omit pointerlockchange while a page is hidden.
            // Reconcile against the authoritative DOM state so a stale
            // ReleasePending cannot permanently suppress scene input.
            self.cursor_capture = CursorCaptureState::Released;
            window.set_cursor_visible(true);
        }
        while let Ok(event) = self.web_pointer_lock.event_rx.try_recv() {
            match event {
                WebPointerLockEvent::Changed { locked: true } => {
                    if !self.web_pointer_lock.is_locked() {
                        // The corresponding unlock can already have happened
                        // before this queued browser event reaches the frame.
                        continue;
                    }
                    let capture_desired = self.navigation_mode == NavigationMode::Walk
                        && self.walk_interaction == WalkInteractionMode::Direct
                        && input.is_focused();
                    if capture_desired {
                        if !self.cursor_capture.is_captured() {
                            self.cursor_capture = CursorCaptureState::CapturedFresh;
                        }
                        self.web_pointer_lock_failure_since = None;
                        window.set_cursor_visible(false);
                        self.walk_feedback = Some(if self.free_flight_active() {
                            "Free Flight Direct: WASD moves, Space/Q rises/falls; release right mouse for visual selection."
                                .to_string()
                        } else {
                            "Walk Direct: WASD moves, Space jumps; release right mouse for Point-and-Go."
                                .to_string()
                        });
                    } else {
                        // A pending browser request can complete after Escape,
                        // focus loss, or a mode transition. Never accept that
                        // stale acquisition as a new Direct-mode session.
                        let _ = window.set_cursor_capture(CursorCaptureMode::None);
                        self.cursor_capture = if self.web_pointer_lock.is_locked() {
                            CursorCaptureState::ReleasePending
                        } else {
                            CursorCaptureState::Released
                        };
                    }
                }
                WebPointerLockEvent::Changed { locked: false } => {
                    if self.web_pointer_lock.is_locked() {
                        // A newer hold acquired the lock before this queued
                        // release event was observed. Preserve the new owner.
                        continue;
                    }
                    let pending_direct_hold = self.cursor_capture
                        == CursorCaptureState::LockPending
                        && self.walk_interaction == WalkInteractionMode::Direct
                        && input.get_mouse_button(myth::resources::MouseButton::Right);
                    if pending_direct_hold {
                        // The unlock edge can belong to the preceding hold.
                        // Give the current acquisition time to produce its own
                        // change/error, but never leave LockPending immortal if
                        // the browser coalesced both edges without an error.
                        self.web_pointer_lock_failure_since
                            .get_or_insert(frame_time);
                        continue;
                    }
                    if self.cursor_capture.is_active()
                        || self.walk_interaction == WalkInteractionMode::Direct
                    {
                        let direct_button_held =
                            input.get_mouse_button(myth::resources::MouseButton::Right);
                        self.cursor_capture = CursorCaptureState::Released;
                        window.set_cursor_visible(true);
                        if direct_button_held {
                            // Escape and browser/platform lock cancellation may
                            // omit matching button/key releases. An expected
                            // right-button release has already reached Input and
                            // must not discard other buttons still being held.
                            input.release_all_inputs();
                        }
                        self.walk_target.cancel();
                        self.enter_point_and_go();
                        if direct_button_held && self.navigation_mode == NavigationMode::Walk {
                            self.walk_feedback = Some(format!(
                                "Pointer lock ended; {}",
                                self.passive_interaction_label()
                            ));
                        }
                    }
                }
                WebPointerLockEvent::Error => {
                    if self.web_pointer_lock.is_locked() {
                        // Do not let an error from an older request tear down a
                        // newer pointer-lock acquisition.
                        continue;
                    }
                    let pending_direct_hold = self.cursor_capture
                        == CursorCaptureState::LockPending
                        && self.walk_interaction == WalkInteractionMode::Direct
                        && input.get_mouse_button(myth::resources::MouseButton::Right);
                    if pending_direct_hold {
                        // pointerlockerror has no request identity. Give a
                        // newer request time to acquire before treating this
                        // potentially stale error as its rejection.
                        self.web_pointer_lock_failure_since
                            .get_or_insert(frame_time);
                        continue;
                    }
                    if self.cursor_capture.is_active() {
                        self.cursor_capture = CursorCaptureState::Released;
                        window.set_cursor_visible(true);
                        input.release_all_inputs();
                        self.walk_target.cancel();
                        self.enter_point_and_go();
                        self.walk_feedback = Some(format!(
                            "Browser pointer lock was denied; {}",
                            self.passive_interaction_label()
                        ));
                    }
                }
            }
        }

        let pending_direct_hold = self.cursor_capture == CursorCaptureState::LockPending
            && self.walk_interaction == WalkInteractionMode::Direct
            && input.get_mouse_button(myth::resources::MouseButton::Right);
        if pending_direct_hold && self.web_pointer_lock.is_locked() {
            // Reconcile from the authoritative DOM state even if a browser
            // coalesces or delays pointerlockchange delivery.
            self.cursor_capture = CursorCaptureState::CapturedFresh;
            self.web_pointer_lock_failure_since = None;
            window.set_cursor_visible(false);
        } else if pending_direct_hold
            && self
                .web_pointer_lock_failure_since
                .is_some_and(|failure_time| {
                    frame_time - failure_time >= WEB_POINTER_LOCK_FAILURE_GRACE_SECONDS
                })
        {
            self.cursor_capture = CursorCaptureState::Released;
            window.set_cursor_visible(true);
            input.release_all_inputs();
            self.walk_target.cancel();
            self.enter_point_and_go();
            self.walk_feedback = Some(format!(
                "Browser pointer lock was denied; {}",
                self.passive_interaction_label()
            ));
        }
    }

    fn capture_walk_cursor(&mut self, window: &dyn Window) -> bool {
        if self.cursor_capture.is_captured() {
            return true;
        }
        #[cfg(target_arch = "wasm32")]
        {
            if self.cursor_capture == CursorCaptureState::LockPending {
                return true;
            }
            if !self.web_pointer_lock.is_locked() {
                // Events already queued before this activation cannot belong
                // to the request about to be issued. Drain them now so an old
                // unlock/error cannot consume this user gesture.
                while self.web_pointer_lock.event_rx.try_recv().is_ok() {}
                if self.cursor_capture == CursorCaptureState::ReleasePending {
                    self.cursor_capture = CursorCaptureState::Released;
                    window.set_cursor_visible(true);
                }
            }
        }
        if self.cursor_capture == CursorCaptureState::ReleasePending {
            return false;
        }
        match window.set_cursor_capture(CursorCaptureMode::Locked) {
            Ok(()) => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    window.set_cursor_visible(false);
                    self.cursor_capture = CursorCaptureState::CapturedFresh;
                }
                #[cfg(target_arch = "wasm32")]
                {
                    self.cursor_capture = CursorCaptureState::LockPending;
                    self.web_pointer_lock_failure_since = None;
                }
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
        if self.cursor_capture == CursorCaptureState::Released {
            return;
        }
        match window.set_cursor_capture(CursorCaptureMode::None) {
            Ok(()) => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    window.set_cursor_visible(true);
                    self.cursor_capture = CursorCaptureState::Released;
                }
                #[cfg(target_arch = "wasm32")]
                {
                    if self.cursor_capture.is_captured() || self.web_pointer_lock.is_locked() {
                        self.cursor_capture = CursorCaptureState::ReleasePending;
                    } else {
                        // This also covers cancelling a request that had not
                        // acquired the lock yet. A late acquisition is rejected
                        // by process_web_pointer_lock_events().
                        self.cursor_capture = CursorCaptureState::Released;
                        window.set_cursor_visible(true);
                    }
                }
            }
            Err(error) => {
                if self.cursor_capture != CursorCaptureState::ReleasePending {
                    log::warn!("Walk pointer release failed and will be retried: {error}");
                }
                self.cursor_capture = CursorCaptureState::ReleasePending;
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
        drag_threshold: f32,
    ) -> Option<Vec2> {
        use myth::resources::MouseButton;

        if !enabled {
            self.clear_scene_click();
            return None;
        }
        if let Some(tap) = input.touch_tap() {
            self.clear_scene_click();
            return (tap.max_travel() <= drag_threshold).then_some(tap.position());
        }
        if input.touch_mouse_changed_this_frame() {
            // Input still synthesizes mouse edges for legacy Orbit controls,
            // but Walk consumes the explicit touch lifecycle so a two-finger
            // gesture cannot turn its compatibility mouse-up into a scene tap.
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
        if input.get_mouse_button_up(MouseButton::Left)
            && !input.get_mouse_button(MouseButton::Left)
        {
            let origin = self.walk_click_origin.take();
            self.walk_click_motion = self.walk_click_motion.max(input.mouse_delta().length());
            let is_click = origin.is_some() && self.walk_click_motion <= drag_threshold;
            self.walk_click_motion = 0.0;
            return is_click.then_some(mouse_position);
        }
        None
    }

    fn walk_unavailable_message(&self) -> String {
        if self.cloud_request.is_some() {
            "Collision entry is paused while the Gaussian cloud is loading; Free Flight remains available."
                .to_string()
        } else if self.voxel_request.is_some() {
            "Walk collision is still loading; Free Flight remains available.".to_string()
        } else if let Some(error) = &self.collision_transform_error {
            format!(
                "Walk collision transform is incompatible ({error}); Free Flight remains available"
            )
        } else if self.voxel_collision.is_none() {
            "No collision sidecar is active; First Person uses Free Flight.".to_string()
        } else {
            "Walk collision is not ready yet; Free Flight remains available.".to_string()
        }
    }

    fn remove_collision(&mut self, assets: &AssetServer) {
        self.invalidate_navigation();
        self.voxel_request = None;
        self.discard_pending_voxel(assets, false);
        if let Some(handle) = self.voxel_collision.take() {
            assets.voxel_collisions.remove(handle);
        }
        self.current_voxel_name = None;
        self.voxel_loading_state = LoadingState::Idle;
        self.walk_ready = false;
        self.collision_transform_error = None;
        self.walk_feedback = Some("Collision removed; Free Flight remains available.".to_string());
    }

    fn render_ui(
        &mut self,
        ctx: &egui::Context,
        assets: &AssetServer,
        renderer_settings: &RendererSettings,
        residency_stats: Option<GaussianResidencyStats>,
        workset_stats: Option<GaussianWorksetStats>,
    ) -> bool {
        let previous_preset = self.runtime_preset;
        let residency = renderer_settings.gaussian_residency;
        let workset = renderer_settings.gaussian_workset;
        let streaming = renderer_settings.gaussian_streaming;
        let asset_stream = assets.gaussian_stream_policy();
        let available = ctx.content_rect().size();
        let panel_width = (available.x - 20.0).clamp(160.0, 390.0);
        let panel_height = (available.y - 20.0).max(120.0);

        egui::Window::new("3DGS Viewer")
            .default_pos([10.0, 10.0])
            .default_width(panel_width)
            .max_width(panel_width)
            .max_height(panel_height)
            .vscroll(true)
            .show(ctx, |ui| {
                ui.label("Bundled startup cloud: examples/assets/3dgs/point_cloud.npz");
                let previous_spz_frame = self.spz_untagged_source_frame;
                egui::ComboBox::from_label("Untagged SPZ source frame")
                    .selected_text(match self.spz_untagged_source_frame {
                        SpzUntaggedSourceFrame::OfficialRub => "Official RUB",
                        SpzUntaggedSourceFrame::SplatTransformRawRdf => {
                            "SplatTransform raw RDF"
                        }
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.spz_untagged_source_frame,
                            SpzUntaggedSourceFrame::OfficialRub,
                            "Official RUB",
                        );
                        ui.selectable_value(
                            &mut self.spz_untagged_source_frame,
                            SpzUntaggedSourceFrame::SplatTransformRawRdf,
                            "SplatTransform raw RDF",
                        );
                    });
                if self.spz_untagged_source_frame != previous_spz_frame {
                    log::info!(
                        "Untagged SPZ source frame set to '{}' for subsequent loads",
                        spz_source_frame_key(self.spz_untagged_source_frame)
                    );
                }
                ui.weak("Used only when an SPZ file has no concrete coordinate-system tag.");
                if ui.button(CLOUD_PICKER_LABEL).clicked() {
                    self.open_cloud_file(assets);
                }
                Self::render_loading_state(ui, "Cloud", &self.cloud_loading_state);
                ui.label(format!("Current cloud: {}", self.display_name()));

                ui.separator();
                egui::ComboBox::from_label("Runtime preset")
                    .selected_text(self.runtime_preset.to_string())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.runtime_preset,
                            GaussianRuntimePreset::Performance,
                            "Performance",
                        );
                        ui.selectable_value(
                            &mut self.runtime_preset,
                            GaussianRuntimePreset::Balanced,
                            "Balanced",
                        );
                        ui.selectable_value(
                            &mut self.runtime_preset,
                            GaussianRuntimePreset::Quality,
                            "Quality",
                        );
                    });
                ui.label(format!(
                    "GPU source / upload: {} MiB / {} MiB per frame",
                    bytes_to_mib(residency.gpu_source_budget_bytes),
                    bytes_to_mib(residency.upload_budget_bytes_per_frame),
                ));
                ui.label(format!(
                    "Workset / CPU cache: {} splats / {} MiB",
                    format_splat_count(workset.max_active_splats),
                    bytes_to_mib(asset_stream.cpu_cache_budget_bytes),
                ));
                let scene_budget = if streaming.scene_splat_budget == 0 {
                    "device-derived".to_string()
                } else {
                    format_splat_count(streaming.scene_splat_budget)
                };
                ui.label(format!(
                    "Stream cap / requests: {scene_budget} / {}",
                    asset_stream.max_concurrent_chunk_requests,
                ));
                if let Some(stats) = workset_stats
                    && stats.capacity_splats() > 0
                {
                    ui.label(format!(
                        "Device workset: {} capacity / {} selected",
                        format_splat_count(stats.capacity_splats()),
                        format_splat_count(stats.selected_splats()),
                    ));
                    if stats.dropped_splats() > 0 {
                        ui.colored_label(
                            egui::Color32::YELLOW,
                            format!(
                                "Workset limited: {} splats dropped",
                                format_splat_count(stats.dropped_splats()),
                            ),
                        );
                    }
                }
                if let Some(stats) = residency_stats {
                    let suffix = if stats.over_budget() {
                        " (protected workset exceeds soft budget)"
                    } else {
                        ""
                    };
                    ui.label(format!(
                        "Resident Gaussian source: {} MiB{suffix}",
                        bytes_to_mib(stats.resident_source_bytes()),
                    ));
                }

                ui.separator();
                if ui
                    .button("Open matching .voxel.json / .voxel.zip...")
                    .clicked()
                {
                    self.open_voxel_file(assets);
                }
                Self::render_loading_state(ui, "Collision", &self.voxel_loading_state);
                if let Some(name) = self.current_voxel_name.clone() {
                    ui.horizontal(|ui| {
                        ui.label(format!("Active collision: {name}"));
                        if ui.small_button("Remove").clicked() {
                            self.remove_collision(assets);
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
                ui.label(format!(
                    "Scene click mode: {}",
                    self.scene_click_mode_label()
                ));
                match self.scene_click_mode() {
                    SceneClickMode::VisualSelection => {
                        ui.label(
                            "Click selects the rendered Gaussian surface; it does not move First Person.",
                        );
                        ui.label(
                            "Coverage is Gaussian-only: opaque meshes can occlude a hit but are not returned yet.",
                        );
                    }
                    SceneClickMode::WalkSpawn | SceneClickMode::WalkTarget => {
                        ui.label(
                            "Clicks query only the matching voxel sidecar; visual hits are not navigation fallbacks.",
                        );
                    }
                    SceneClickMode::Disabled => {
                        ui.label("Release Direct mode to restore selection or collision target clicks.");
                    }
                }
                if self.visual_pick_request.is_some() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Resolving visual selection...");
                    });
                }
                if let Some(hit) = self.selected_visual_hit {
                    ui.label(format!(
                        "Selected {:?} node {:?} at ({:.3}, {:.3}, {:.3}), {:?}",
                        hit.domain,
                        hit.node,
                        hit.world_position.x,
                        hit.world_position.y,
                        hit.world_position.z,
                        hit.quality,
                    ));
                }
                if let Some(message) = &self.visual_selection_feedback {
                    ui.label(message);
                }

                ui.separator();
                ui.label(format!("Navigation: {}", self.navigation_label()));
                match self.navigation_mode {
                    NavigationMode::Orbit => {
                        if ui.button("Enter First Person (Tab)").clicked() {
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
                        let constraint = self
                            .walk_controls
                            .as_ref()
                            .map(WalkControls::constraint);
                        let toggle_label = match constraint {
                            Some(FirstPersonConstraint::Collision) => Some("Enable No-clip (N)"),
                            Some(FirstPersonConstraint::FreeFlight) => {
                                Some("Try enabling collision (N)")
                            }
                            None => None,
                        };
                        if toggle_label.is_some_and(|label| ui.button(label).clicked()) {
                            self.pending_navigation_action =
                                Some(NavigationAction::ToggleCollision);
                        }
                        if constraint == Some(FirstPersonConstraint::FreeFlight)
                            && ui.button("Return to safe spawn + collision").clicked()
                        {
                            self.pending_navigation_action =
                                Some(NavigationAction::ReturnToCollisionSpawn);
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
                        match self.walk_controls.as_ref().map(WalkControls::constraint) {
                            Some(FirstPersonConstraint::Collision) => {
                                ui.label("Point-and-Go: left click a collision surface.");
                                ui.label(
                                    "WASD moves continuously; Space jumps; Shift/Ctrl changes speed.",
                                );
                                ui.label(
                                    "Hold right mouse: Direct look; release: Point-and-Go.",
                                );
                            }
                            Some(FirstPersonConstraint::FreeFlight) => {
                                ui.label("No-clip: collision, gravity, and Point-and-Go are disabled.");
                                ui.label(
                                    "Hold right mouse: WASD moves; Space/Q rises/falls; Shift/Ctrl changes speed.",
                                );
                                ui.label(
                                    "Release right mouse to stop movement and restore Gaussian selection.",
                                );
                            }
                            None => {}
                        }
                        ui.label("N: toggle collision. Escape: release Direct mode.");
                        ui.label(
                            "R: reset to the session spawn and its saved collision mode. Tab: return to Orbit.",
                        );
                    }
                }

                #[cfg(not(target_arch = "wasm32"))]
                ui.label("Drop a Gaussian asset, lod-meta.json, .voxel.json, or .voxel.zip into the window.");
                #[cfg(target_arch = "wasm32")]
                {
                    ui.label("URL launch: ?content=<asset URL>&voxel=<sidecar URL>.");
                    ui.label(
                        "Untagged SPZ: &spz-frame=official-rub (default) or splat-transform-raw-rdf.",
                    );
                    ui.label(
                        "URL sidecars accept .voxel.json/.voxel.bin pairs or .voxel.zip; the browser file picker remains ZIP-only.",
                    );
                }
            });

        self.runtime_preset != previous_preset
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

    fn open_cloud_file(&mut self, assets: &AssetServer) {
        let request_id = self.start_cloud_request(assets, "file selection".to_string());
        let spz_untagged_source_frame = self.spz_untagged_source_frame;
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
            {
                let _ = tx.send(ViewerEvent::CloudPathSelected {
                    request_id,
                    path: file_handle.path().to_path_buf(),
                    spz_untagged_source_frame,
                });
            }
            #[cfg(target_arch = "wasm32")]
            {
                let name = file_handle.file_name();
                let data = file_handle.read().await;
                let _ = tx.send(ViewerEvent::CloudBytesSelected {
                    request_id,
                    name,
                    data,
                    spz_untagged_source_frame,
                });
            }
        });
    }

    fn open_voxel_file(&mut self, assets: &AssetServer) {
        let request = self.start_voxel_request(assets, "file selection".to_string());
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
            {
                let _ = tx.send(ViewerEvent::VoxelPathSelected {
                    request,
                    path: file_handle.path().to_path_buf(),
                });
            }
            #[cfg(target_arch = "wasm32")]
            {
                let name = file_handle.file_name();
                let data = file_handle.read().await;
                let _ = tx.send(ViewerEvent::VoxelBytesSelected {
                    request,
                    name,
                    data,
                });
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
                let request = self.start_voxel_request(&assets, name.clone());
                execute_future(async move {
                    send_voxel_from_bytes(name, data, &assets, &tx, request);
                });
            } else {
                let request_id = self.start_cloud_request(&assets, name.clone());
                let spz_untagged_source_frame = self.spz_untagged_source_frame;
                execute_future(async move {
                    send_cloud_from_bytes(
                        name,
                        data,
                        &assets,
                        &tx,
                        request_id,
                        spz_untagged_source_frame,
                    );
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
            let request = self.start_voxel_request(assets, name.clone());
            let handle = assets.load_voxel_collision(path.to_path_buf());
            self.begin_loading_voxel(assets, request, name, handle);
        } else if is_voxel_binary_name(&name) {
            self.walk_feedback = Some(
                "The .voxel.bin companion is resolved through its .voxel.json; drop the JSON file instead."
                    .to_string(),
            );
        } else if let Some(format) = CloudFormat::from_path(path) {
            let request_id = self.start_cloud_request(assets, name.clone());
            let handle = format.load_from_source(
                assets,
                path.to_string_lossy().to_string(),
                self.spz_untagged_source_frame,
            );
            self.begin_loading_cloud(assets, request_id, name, handle);
        } else {
            self.cloud_loading_state =
                LoadingState::Error(format!("Unsupported file type: {}", path.display()));
        }
    }
}

fn walk_query_is_usable(query: &TransformedCollision<'_, VoxelCollisionAsset>) -> bool {
    let descriptor = query.local_query().descriptor();
    if descriptor.node_count == 0 {
        return false;
    }

    // Exercise one real tree lookup after the asset and transform validators
    // have succeeded. This keeps `walk_ready` stronger than decode completion:
    // an empty collision tree is a valid container, but cannot support Walk.
    let local_probe = descriptor.grid_bounds.center();
    let world_probe = query.local_to_world().transform_point3(local_probe);
    let _ = query.is_solid_at(world_probe);
    true
}

fn source_filename(source: &str) -> &str {
    let path = if cfg!(target_arch = "wasm32")
        || source.starts_with("http://")
        || source.starts_with("https://")
    {
        source.split(['?', '#']).next().unwrap_or(source)
    } else {
        source
    };
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

#[cfg(target_arch = "wasm32")]
fn web_source_display(source: &str) -> String {
    asset_source_for_log(source)
}

fn is_voxel_name(name: &str) -> bool {
    let lower = source_filename(name).to_ascii_lowercase();
    lower.ends_with(".voxel.json") || lower.ends_with(".voxel.zip")
}

fn is_voxel_binary_name(name: &str) -> bool {
    source_filename(name)
        .to_ascii_lowercase()
        .ends_with(".voxel.bin")
}

#[cfg(target_arch = "wasm32")]
fn normalize_voxel_source(mut source: String) -> Result<String, String> {
    if is_voxel_name(&source) {
        return Ok(source);
    }
    if !is_voxel_binary_name(&source) {
        return Err(format!(
            "voxel must end in .voxel.json, .voxel.bin, or .voxel.zip: {}",
            web_source_display(&source)
        ));
    }

    // A voxel binary has no descriptor of its own. Treating a BIN URL as the
    // pair's identity lets the bounded loader fetch the same-stem JSON first,
    // validate its declared sizes, then stream the BIN into final form.
    let path_end = source.find(['?', '#']).unwrap_or(source.len());
    let suffix_start = path_end
        .checked_sub(".voxel.bin".len())
        .expect("is_voxel_binary_name proved the suffix exists");
    source.replace_range(suffix_start..path_end, ".voxel.json");
    Ok(source)
}

#[cfg(target_arch = "wasm32")]
struct WebLaunchSources {
    content: Option<String>,
    voxel: Option<String>,
    spz_frame: SpzUntaggedSourceFrame,
}

#[cfg(target_arch = "wasm32")]
fn web_launch_sources() -> Result<WebLaunchSources, String> {
    let location = web_sys::window()
        .ok_or_else(|| "browser window is unavailable".to_string())?
        .location();
    let search = location
        .search()
        .map_err(|error| format!("failed to read viewer URL query: {error:?}"))?;
    let hash = location
        .hash()
        .map_err(|error| format!("failed to read viewer URL fragment: {error:?}"))?;
    let href = location
        .href()
        .map_err(|error| format!("failed to read viewer URL: {error:?}"))?;
    let fragment_params =
        web_sys::UrlSearchParams::new_with_str(hash.strip_prefix('#').unwrap_or(&hash))
            .map_err(|error| format!("failed to parse viewer URL fragment: {error:?}"))?;
    let query_params = web_sys::UrlSearchParams::new_with_str(&search)
        .map_err(|error| format!("failed to parse viewer URL query: {error:?}"))?;
    let non_empty = |params: &web_sys::UrlSearchParams, name: &str| {
        params.get(name).filter(|value| !value.trim().is_empty())
    };
    let fragment_content = non_empty(&fragment_params, "content");
    let fragment_voxel = non_empty(&fragment_params, "voxel");
    // Unlike optional asset URLs, a present policy value must be explicit:
    // an empty/whitespace value is invalid instead of silently selecting the
    // default frame.
    let fragment_spz_frame = fragment_params.get("spz-frame");
    let from_query =
        fragment_content.is_none() && fragment_voxel.is_none() && fragment_spz_frame.is_none();
    let (content, voxel, spz_frame) = if from_query {
        (
            non_empty(&query_params, "content"),
            non_empty(&query_params, "voxel"),
            query_params.get("spz-frame"),
        )
    } else {
        (fragment_content, fragment_voxel, fragment_spz_frame)
    };
    let spz_frame = match spz_frame.as_deref() {
        None | Some("official-rub") => SpzUntaggedSourceFrame::OfficialRub,
        Some("splat-transform-raw-rdf") => SpzUntaggedSourceFrame::SplatTransformRawRdf,
        Some(value) => {
            return Err(format!(
                "invalid spz-frame '{value}'; expected official-rub or splat-transform-raw-rdf"
            ));
        }
    };
    let validate = |name: &str,
                    source: Option<String>|
     -> std::result::Result<Option<String>, String> {
        source
                .map(|source| {
                    if from_query && source.contains(['?', '#']) {
                        return Err(format!(
                            "page-query {name} cannot contain an asset query or fragment; use the URL-fragment launch form for signed sources"
                        ));
                    }
                    validate_http_asset_source(&source, &href)
                        .map_err(|error| format!("invalid {name} asset URL: {error}"))?;
                    Ok(source)
                })
                .transpose()
    };
    Ok(WebLaunchSources {
        content: validate("content", content)?,
        voxel: validate("voxel", voxel)?,
        spz_frame,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn display_name_from_path(path: &Path) -> String {
    path.file_name().map_or_else(
        || "asset".to_string(),
        |name| name.to_string_lossy().to_string(),
    )
}

#[cfg(target_arch = "wasm32")]
fn send_cloud_from_bytes(
    name: String,
    data: Vec<u8>,
    assets: &AssetServer,
    tx: &Sender<ViewerEvent>,
    request_id: u64,
    spz_untagged_source_frame: SpzUntaggedSourceFrame,
) {
    let Some(format) = CloudFormat::from_name(&name) else {
        let _ = tx.send(ViewerEvent::CloudLoadError {
            request_id,
            error: format!("Unsupported Gaussian file type: {name}"),
        });
        return;
    };
    if matches!(format, CloudFormat::Spz) {
        log_spz_source_frame(&name, spz_untagged_source_frame);
    }
    match format.load_from_bytes(assets, data, spz_untagged_source_frame) {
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
