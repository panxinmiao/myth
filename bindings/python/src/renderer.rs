//! MythRenderer — GUI-agnostic engine wrapper.
//!
//! `Renderer` exposes the Myth engine without coupling it to a windowing
//! toolkit. The host application can drive rendering on its GUI thread.
//!
//! # Window-handle protocol
//!
//! `init_with_handle` accepts a Win32 HWND, an AppKit NSView pointer, or an
//! X11 Window ID on Linux. Linux callers can also supply their Xlib Display
//! pointer as `display_handle`. Otherwise the renderer connects using `DISPLAY`.
//! Keep borrowed handles valid until the renderer is disposed.

use std::cell::RefCell;
#[cfg(target_os = "windows")]
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WindowHandle,
};

use myth_engine::{ClusteredShadingMode, Engine, RendererInitConfig, RendererSettings};

use crate::advanced::{self, FullscreenPostPassState, PyFullscreenPostPass};
use crate::context::RendererEngine;
use crate::{EngineId, SceneRef};

#[cfg(target_os = "linux")]
mod x11;

// ---------------------------------------------------------------------------
// RawWindow — platform wrapper that implements raw-window-handle traits
// ---------------------------------------------------------------------------

/// A thin wrapper holding raw platform handles so that wgpu can create a
/// surface for an externally-owned window.
struct RawWindow {
    raw_window: RawWindowHandle,
    raw_display: RawDisplayHandle,
    // wgpu keeps the window provider until after destroying the surface.
    #[cfg(target_os = "linux")]
    _x11_connection: Option<x11rb::xcb_ffi::XCBConnection>,
}

// SAFETY: An owned XCB connection is thread-safe. The raw handles themselves
// contain only identifiers. The caller must keep the host window and any
// borrowed display valid until disposal and use the renderer on the GUI thread.
unsafe impl Send for RawWindow {}
unsafe impl Sync for RawWindow {}

impl HasWindowHandle for RawWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: the handle was constructed from a valid platform window
        Ok(unsafe { WindowHandle::borrow_raw(self.raw_window) })
    }
}

impl HasDisplayHandle for RawWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        // SAFETY: the display handle was constructed from valid platform data
        Ok(unsafe { DisplayHandle::borrow_raw(self.raw_display) })
    }
}

// ---------------------------------------------------------------------------
// Platform-specific constructors
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
fn build_raw_window(window_handle: isize) -> PyResult<RawWindow> {
    use raw_window_handle::{Win32WindowHandle, WindowsDisplayHandle};

    let hwnd = NonZero::new(window_handle).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>("window_handle must be a non-zero HWND")
    })?;
    let mut wh = Win32WindowHandle::new(hwnd);

    // Attempt to fill hinstance via GetModuleHandleW(NULL)
    let hinstance = unsafe { GetModuleHandleW(std::ptr::null()) };
    if !hinstance.is_null() {
        wh.hinstance = NonZero::new(hinstance as isize);
    }

    Ok(RawWindow {
        raw_window: RawWindowHandle::Win32(wh),
        raw_display: RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
    })
}

#[cfg(target_os = "windows")]
unsafe extern "system" {
    fn GetModuleHandleW(lpModuleName: *const u16) -> *mut std::ffi::c_void;
}

#[cfg(target_os = "macos")]
fn build_raw_window(window_handle: isize) -> PyResult<RawWindow> {
    use raw_window_handle::{AppKitDisplayHandle, AppKitWindowHandle};

    // On macOS the handle is an NSView pointer
    let ns_view =
        std::ptr::NonNull::new(window_handle as *mut std::ffi::c_void).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "window_handle must be a non-null NSView pointer",
            )
        })?;
    let wh = AppKitWindowHandle::new(ns_view);

    Ok(RawWindow {
        raw_window: RawWindowHandle::AppKit(wh),
        raw_display: RawDisplayHandle::AppKit(AppKitDisplayHandle::new()),
    })
}

// Fallback for unsupported platforms (compile-time error avoidance)
#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
fn build_raw_window(_window_handle: isize) -> PyResult<RawWindow> {
    Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
        "Raw window handle init is not supported on this platform",
    ))
}

// ---------------------------------------------------------------------------
// RenderPath enum (Python-facing)
// ---------------------------------------------------------------------------

/// Render pipeline path.
///
/// - ``RenderPath.BASIC``: Forward LDR + MSAA.
/// - ``RenderPath.HIGH_FIDELITY``: HDR + post-processing (bloom, SSAO, tone mapping, …).
#[pyclass(name = "RenderPath", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyRenderPath {
    /// Forward LDR + MSAA
    #[pyo3(name = "BASIC")]
    Basic = 0,
    /// HDR + post-processing (bloom, SSAO, tone mapping, etc.)
    #[pyo3(name = "HIGH_FIDELITY")]
    HighFidelity = 1,
}

#[pymethods]
impl PyRenderPath {
    fn __repr__(&self) -> &'static str {
        match self {
            Self::Basic => "RenderPath.BASIC",
            Self::HighFidelity => "RenderPath.HIGH_FIDELITY",
        }
    }
}

// ---------------------------------------------------------------------------
// ClusteredShadingMode (Python-facing)
// ---------------------------------------------------------------------------

/// Runtime routing policy for clustered forward lighting.
#[pyclass(name = "ClusteredShadingMode", frozen, skip_from_py_object)]
#[derive(Clone, Copy)]
pub struct PyClusteredShadingMode {
    mode: ClusteredShadingMode,
}

impl PyClusteredShadingMode {
    #[must_use]
    pub const fn from_mode(mode: ClusteredShadingMode) -> Self {
        Self { mode }
    }
}

pub(crate) fn clustered_shading_repr(mode: ClusteredShadingMode) -> String {
    match mode {
        ClusteredShadingMode::ForceOff => "ClusteredShadingMode.force_off()".to_string(),
        ClusteredShadingMode::ForceOn => "ClusteredShadingMode.force_on()".to_string(),
        ClusteredShadingMode::Auto { threshold } => {
            format!("ClusteredShadingMode.auto(threshold={threshold})")
        }
    }
}

#[pymethods]
impl PyClusteredShadingMode {
    #[staticmethod]
    fn force_off() -> Self {
        Self::from_mode(ClusteredShadingMode::ForceOff)
    }

    #[staticmethod]
    fn force_on() -> Self {
        Self::from_mode(ClusteredShadingMode::ForceOn)
    }

    #[staticmethod]
    #[pyo3(signature = (threshold = 16))]
    fn auto(threshold: u32) -> Self {
        Self::from_mode(ClusteredShadingMode::Auto { threshold })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.mode {
            ClusteredShadingMode::ForceOff => "force_off",
            ClusteredShadingMode::ForceOn => "force_on",
            ClusteredShadingMode::Auto { .. } => "auto",
        }
    }

    #[getter]
    fn threshold(&self) -> Option<u32> {
        match self.mode {
            ClusteredShadingMode::Auto { threshold } => Some(threshold),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        clustered_shading_repr(self.mode)
    }
}

/// Parse a render path from either a `PyRenderPath` enum or a legacy string.
pub(crate) fn parse_render_path(obj: &Bound<'_, pyo3::PyAny>) -> PyResult<String> {
    // Try enum first
    if let Ok(e) = obj.extract::<PyRenderPath>() {
        return Ok(match e {
            PyRenderPath::Basic => "basic".to_string(),
            PyRenderPath::HighFidelity => "high_fidelity".to_string(),
        });
    }
    // Fall back to string
    if let Ok(s) = obj.extract::<String>() {
        return Ok(s);
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "render_path must be a RenderPath enum (e.g. myth.RenderPath.HIGH_FIDELITY) or a string",
    ))
}

/// Parse clustered shading mode from a `ClusteredShadingMode` object or a legacy string.
pub(crate) fn parse_clustered_shading_value(
    obj: &Bound<'_, pyo3::PyAny>,
) -> PyResult<ClusteredShadingMode> {
    if let Ok(cfg) = obj.extract::<PyRef<'_, PyClusteredShadingMode>>() {
        return Ok(cfg.mode);
    }

    if let Ok(s) = obj.extract::<String>() {
        return match s.as_str() {
            "force_off" | "off" | "disabled" => Ok(ClusteredShadingMode::ForceOff),
            "force_on" | "on" | "enabled" => Ok(ClusteredShadingMode::ForceOn),
            "auto" => Ok(ClusteredShadingMode::default()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "clustered_shading must be ClusteredShadingMode.force_off(), force_on(), auto(threshold), or one of: 'force_off', 'force_on', 'auto'",
            )),
        };
    }

    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "clustered_shading must be a ClusteredShadingMode object or a string",
    ))
}

pub(crate) fn parse_clustered_shading(
    obj: Option<&Bound<'_, pyo3::PyAny>>,
) -> PyResult<ClusteredShadingMode> {
    match obj {
        Some(value) => parse_clustered_shading_value(value),
        None => Ok(ClusteredShadingMode::default()),
    }
}

// ---------------------------------------------------------------------------
// build_settings (shared with app.rs)
// ---------------------------------------------------------------------------

pub(crate) fn build_settings(
    render_path: &str,
    vsync: bool,
    clustered_shading: ClusteredShadingMode,
) -> RendererSettings {
    let path = match render_path {
        "hdr" | "high" | "high_fidelity" | "HighFidelity" => myth_engine::RenderPath::HighFidelity,
        _ => myth_engine::RenderPath::BasicForward,
    };
    RendererSettings {
        path,
        vsync,
        clustered_shading,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// MythRenderer Python class
// ---------------------------------------------------------------------------

/// A low-level renderer for offscreen use or embedding in a native host window.
///
/// Example with GLFW on Windows:
///
/// ```python
/// import myth
/// import glfw
///
/// renderer = myth.Renderer(render_path="high_fidelity")
///
/// glfw.init()
/// glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
/// window = glfw.create_window(1280, 720, "Hello", None, None)
/// hwnd = glfw.get_win32_window(window)
///
/// renderer.init_with_handle(hwnd, 1280, 720)
///
/// scene = renderer.create_scene()
/// # … setup scene …
///
/// while not glfw.window_should_close(window):
///     glfw.poll_events()
///     renderer.update(1.0 / 60.0)
///     renderer.render()
///
/// renderer.dispose()
/// glfw.terminate()
/// ```
#[pyclass(unsendable, name = "Renderer")]
pub struct PyMythRenderer {
    engine: Option<RendererEngine>,
    render_path: String,
    vsync: bool,
    clustered_shading: ClusteredShadingMode,
    start_time: std::time::Instant,
    last_frame_time: std::time::Instant,
    /// Internal stream for the simple recording API.
    active_stream: Option<myth_engine::render::core::ReadbackStream>,
    post_passes: Vec<Rc<RefCell<FullscreenPostPassState>>>,
}

#[pymethods]
impl PyMythRenderer {
    #[new]
    #[pyo3(signature = (
        render_path = None,
        vsync = true,
        clustered_shading = None,
    ))]
    fn new(
        render_path: Option<&Bound<'_, PyAny>>,
        vsync: bool,
        clustered_shading: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let rp = match render_path {
            Some(obj) => parse_render_path(obj)?,
            None => "basic".to_string(),
        };
        let clustered_shading = parse_clustered_shading(clustered_shading)?;
        Ok(Self {
            engine: None,
            render_path: rp,
            vsync,
            clustered_shading,
            start_time: std::time::Instant::now(),
            last_frame_time: std::time::Instant::now(),
            active_stream: None,
            post_passes: Vec::new(),
        })
    }

    /// Initialize the renderer with a raw platform window handle.
    ///
    /// Args:
    ///     window_handle: Platform-specific integer handle
    ///         - **Windows**: HWND (from ``glfw.get_win32_window()``, ``int(widget.winId())``, etc.)
    ///         - **macOS**: NSView pointer on the application main thread
    ///         - **Linux/X11**: X11 Window ID
    ///     width: Initial framebuffer width in pixels.
    ///     height: Initial framebuffer height in pixels.
    ///     display_handle: On Linux/X11, an Xlib ``Display*`` from the host toolkit.
    ///         If omitted, the renderer opens an X11 connection using ``DISPLAY``.
    ///
    /// Keep the window and any supplied display alive until ``dispose()``.
    /// Use the renderer on the same thread as the window toolkit.
    #[pyo3(signature = (window_handle, width, height, *, display_handle=None))]
    fn init_with_handle(
        &mut self,
        window_handle: isize,
        width: u32,
        height: u32,
        display_handle: Option<usize>,
    ) -> PyResult<()> {
        if self.engine.is_some() {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Renderer already initialized",
            ));
        }

        #[cfg(target_os = "linux")]
        let raw_window = x11::build_raw_window(window_handle, display_handle)?;
        #[cfg(not(target_os = "linux"))]
        let raw_window = {
            if display_handle.is_some() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "display_handle is supported only for Linux X11 windows",
                ));
            }
            build_raw_window(window_handle)?
        };
        let settings = build_settings(&self.render_path, self.vsync, self.clustered_shading);

        let mut engine = Engine::new(RendererInitConfig::default(), settings);
        pollster::block_on(engine.init(raw_window, width, height)).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "Renderer initialization failed: {e}"
            ))
        })?;

        // Set the initial screen size so that OrbitControls (and anything else
        // that queries Input::screen_size) works correctly from the first frame.
        // Engine::init does NOT call inject_resize, so we do it here.
        engine.resize(width, height);

        self.engine = Some(RendererEngine::new(engine));

        let now = std::time::Instant::now();
        self.start_time = now;
        self.last_frame_time = now;

        Ok(())
    }

    /// Notify the renderer that the window has been resized.
    ///
    /// Call this from the host GUI library's resize callback.
    /// A zero width or height pauses rendering until the next nonzero size.
    #[pyo3(signature = (width, height))]
    fn resize(&mut self, width: u32, height: u32) -> PyResult<()> {
        let mut engine = self.engine_mut()?;
        if width > 0
            && height > 0
            && engine.renderer.is_headless()
            && let Some(device) = engine.renderer.device()
        {
            let limit = device.limits().max_texture_dimension_2d;
            if width > limit || height > limit {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Offscreen view dimensions must be between 1 and {limit}, got {width}x{height}"
                )));
            }
        }
        engine.resize(width, height);
        Ok(())
    }

    /// Advance the engine state by one frame.
    ///
    /// If ``dt`` is ``None``, the renderer calculates delta time automatically
    /// from wall-clock time.
    #[pyo3(signature = (dt=None))]
    fn update(&mut self, dt: Option<f32>) -> PyResult<()> {
        let now = std::time::Instant::now();
        let delta = dt.unwrap_or_else(|| now.duration_since(self.last_frame_time).as_secs_f32());
        self.last_frame_time = now;

        let mut engine = self.engine_mut()?;
        engine.update(delta);
        Ok(())
    }

    /// Render one frame.
    ///
    /// This calls the engine's full render pipeline (extract → prepare →
    /// queue → render) and presents to the surface.
    fn render(&mut self) -> PyResult<()> {
        let post_passes = self.post_passes.clone();
        let mut engine = self.engine_mut()?;
        let _ = advanced::render_engine_with_post_passes(&mut engine, &post_passes);
        engine.renderer.maybe_prune();
        Ok(())
    }

    /// Convenience: call ``update()`` + ``render()`` in one shot.
    #[pyo3(signature = (dt=None))]
    fn frame(&mut self, dt: Option<f32>) -> PyResult<()> {
        self.update(dt)?;
        self.render()
    }

    // ----------------------------------------------------------------
    // Scene / Asset management (mirrors PyEngine API)
    // ----------------------------------------------------------------

    /// Create a new scene and set it as the active scene.
    fn create_scene(&mut self) -> PyResult<crate::scene::PyScene> {
        let id = self.engine_id()?;
        Ok(crate::scene::PyScene::new(SceneRef::create(
            id,
            &mut *self.engine_mut()?,
        )))
    }

    /// Get the currently active scene.
    fn active_scene(&self) -> PyResult<Option<crate::scene::PyScene>> {
        let id = self.engine_id()?;
        Ok(SceneRef::active(id, &*self.engine_ref()?).map(crate::scene::PyScene::new))
    }

    /// Activate an existing scene owned by this renderer.
    fn set_active_scene(&self, scene: &crate::scene::PyScene) -> PyResult<()> {
        scene.scene.set_active_for(self.engine_id()?)
    }

    /// Remove a scene and invalidate its handles. Removing the active scene clears it.
    fn remove_scene(&self, scene: &crate::scene::PyScene) -> PyResult<()> {
        scene.scene.remove_from(self.engine_id()?)
    }

    /// Load an editor scene and activate it once all required assets are resolved.
    /// The scene and its asset files are opened for reading.
    fn load_scene(&self, py: Python<'_>, path: PathBuf) -> PyResult<crate::scene::PyScene> {
        let id = self.engine_id()?;
        let loaded = py.detach(|| load_scene_document(&path)).map_err(|e| {
            PyRuntimeError::new_err(format!("Failed to load scene '{}': {e}", path.display()))
        })?;
        let mut engine = self.engine_mut()?;
        let manager = &mut engine.scene_manager;
        let handle = manager.insert_scene_with_assets(loaded.scene, loaded.assets);
        manager.set_active(handle);
        Ok(crate::scene::PyScene::new(SceneRef { engine: id, handle }))
    }

    /// Load a 2D texture from a file path.
    #[pyo3(signature = (path, color_space="srgb", generate_mipmaps=true))]
    fn load_texture(
        &mut self,
        path: &str,
        color_space: &str,
        generate_mipmaps: bool,
    ) -> PyResult<crate::texture::PyTextureHandle> {
        let cs = crate::texture::parse_color_space(color_space);
        let id = self.engine_id()?;
        let engine = self.engine_ref()?;
        engine
            .assets
            .load_texture_blocking(path, cs, generate_mipmaps)
            .map(|handle| crate::texture::PyTextureHandle::from_handle(id, handle))
            .map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "Failed to load texture '{path}': {e}"
                ))
            })
    }

    /// Create a dynamic RGBA8 texture that can be updated in place.
    #[pyo3(signature = (name, width, height, data, color_space="srgb", generate_mipmaps=false))]
    fn create_dynamic_texture(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        data: &Bound<'_, PyAny>,
        color_space: &str,
        generate_mipmaps: bool,
    ) -> PyResult<crate::texture::PyTextureHandle> {
        crate::texture::create_dynamic_texture_for_engine(
            self.engine_id()?,
            name,
            width,
            height,
            data,
            color_space,
            generate_mipmaps,
        )
    }

    /// Load an HDR environment texture.
    fn load_hdr_texture(&mut self, path: &str) -> PyResult<crate::texture::PyTextureHandle> {
        let id = self.engine_id()?;
        let engine = self.engine_ref()?;
        engine
            .assets
            .load_hdr_texture_blocking(path)
            .map(|handle| crate::texture::PyTextureHandle::from_handle(id, handle))
            .map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "Failed to load HDR texture '{path}': {e}"
                ))
            })
    }

    /// Load a glTF/GLB model and add it to the active scene.
    fn load_gltf(&mut self, path: &str) -> PyResult<crate::scene::PyObject3D> {
        crate::engine_proxy::load_gltf(self.engine_id()?, path)
    }

    /// Load a resident 3D Gaussian Splatting asset from PLY.
    fn load_gaussian_ply(&self, path: &str) -> PyResult<crate::gaussian::PyGaussianAsset> {
        crate::gaussian::load_gaussian_ply_impl(self.engine_id()?, path)
    }

    /// Load a resident 3D Gaussian Splatting asset from compressed NPZ.
    #[cfg(feature = "3dgs-npz")]
    fn load_gaussian_npz(&self, path: &str) -> PyResult<crate::gaussian::PyGaussianAsset> {
        crate::gaussian::load_gaussian_npz_impl(self.engine_id()?, path)
    }

    /// Load a resident 3D Gaussian Splatting asset from SPZ v4.
    ///
    /// Set ``untagged_source_frame`` to ``"splat_transform_raw_rdf"`` for untagged
    /// files from splat-transform's raw right-down-forward writer.
    #[cfg(feature = "3dgs-spz")]
    #[pyo3(signature = (path, *, untagged_source_frame="official_rub"))]
    fn load_gaussian_spz(
        &self,
        path: &str,
        untagged_source_frame: &str,
    ) -> PyResult<crate::gaussian::PyGaussianAsset> {
        crate::gaussian::load_gaussian_spz_impl(self.engine_id()?, path, untagged_source_frame)
    }

    /// Load a resident PlayCanvas / SuperSplat SOG v2 asset from a bundled SOG file.
    #[cfg(feature = "3dgs-sog")]
    fn load_gaussian_sog(&self, path: &str) -> PyResult<crate::gaussian::PyGaussianAsset> {
        crate::gaussian::load_gaussian_sog_impl(self.engine_id()?, path)
    }

    /// Register a named WGSL shader template on this renderer.
    fn register_shader_template(&mut self, name: &str, source: &str) -> PyResult<()> {
        let mut engine = self.engine_mut()?;
        engine.renderer.register_shader_template(name, source);
        Ok(())
    }

    /// Add a reusable fullscreen post-process pass that runs every render.
    fn add_fullscreen_post_pass(&mut self, pass: &PyFullscreenPostPass) {
        let shared = pass.shared_state();
        shared.borrow_mut().reset();
        if !self
            .post_passes
            .iter()
            .any(|existing| Rc::ptr_eq(existing, &shared))
        {
            self.post_passes.push(shared);
        }
    }

    /// Remove all registered fullscreen post-process passes.
    fn clear_fullscreen_post_passes(&mut self) {
        self.post_passes.clear();
    }

    // ----------------------------------------------------------------
    // Input forwarding
    // ----------------------------------------------------------------

    /// Inject a key-down event.
    fn inject_key_down(&mut self, key: &str) -> PyResult<()> {
        let mut engine = self.engine_mut()?;
        if let Some(k) = crate::input::parse_key(key) {
            engine
                .input
                .inject_key(k, myth_engine::resources::input::ButtonState::Pressed);
        }
        Ok(())
    }

    /// Inject a key-up event.
    fn inject_key_up(&mut self, key: &str) -> PyResult<()> {
        let mut engine = self.engine_mut()?;
        if let Some(k) = crate::input::parse_key(key) {
            engine
                .input
                .inject_key(k, myth_engine::resources::input::ButtonState::Released);
        }
        Ok(())
    }

    /// Inject mouse movement (position in pixels).
    fn inject_mouse_move(&mut self, x: f32, y: f32) -> PyResult<()> {
        let mut engine = self.engine_mut()?;
        engine.input.inject_mouse_position(x, y);
        Ok(())
    }

    /// Inject a mouse button press.
    ///
    /// Args:
    ///     button: 0 = left, 1 = middle, 2 = right
    fn inject_mouse_down(&mut self, button: u32) -> PyResult<()> {
        let mut engine = self.engine_mut()?;
        let btn = match button {
            0 => myth_engine::resources::input::MouseButton::Left,
            1 => myth_engine::resources::input::MouseButton::Middle,
            2 => myth_engine::resources::input::MouseButton::Right,
            _ => myth_engine::resources::input::MouseButton::Other(button as u16),
        };
        engine
            .input
            .inject_mouse_button(btn, myth_engine::resources::input::ButtonState::Pressed);
        Ok(())
    }

    /// Inject a mouse button release.
    ///
    /// Args:
    ///     button: 0 = left, 1 = middle, 2 = right
    fn inject_mouse_up(&mut self, button: u32) -> PyResult<()> {
        let mut engine = self.engine_mut()?;
        let btn = match button {
            0 => myth_engine::resources::input::MouseButton::Left,
            1 => myth_engine::resources::input::MouseButton::Middle,
            2 => myth_engine::resources::input::MouseButton::Right,
            _ => myth_engine::resources::input::MouseButton::Other(button as u16),
        };
        engine
            .input
            .inject_mouse_button(btn, myth_engine::resources::input::ButtonState::Released);
        Ok(())
    }

    /// Inject scroll wheel input.
    fn inject_scroll(&mut self, dx: f32, dy: f32) -> PyResult<()> {
        let mut engine = self.engine_mut()?;
        engine.input.inject_scroll(dx, dy);
        Ok(())
    }

    // ----------------------------------------------------------------
    // Headless / Readback
    // ----------------------------------------------------------------

    /// Initialize the renderer in headless (offscreen) mode.
    ///
    /// No window or surface is created. An offscreen render target of the
    /// specified dimensions is allocated, suitable for server-side rendering
    /// and GPU readback.
    ///
    /// Args:
    ///     width: Positive render target width in pixels.
    ///     height: Positive render target height in pixels.
    ///     format: Pixel format string (``"rgba8"`` or ``"rgba16float"``).
    ///         Defaults to ``"rgba8"``.
    #[pyo3(signature = (width, height, format=None))]
    fn init_headless(&mut self, width: u32, height: u32, format: Option<&str>) -> PyResult<()> {
        if self.engine.is_some() {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Renderer already initialized",
            ));
        }
        if width == 0 || height == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Offscreen view dimensions must be positive, got {width}x{height}"
            )));
        }

        let target_format = match format {
            Some("rgba16float" | "rgba16" | "hdr") => {
                Some(myth_engine::resources::PixelFormat::Rgba16Float)
            }
            Some("rgba8") | None => None,
            Some(other) => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "unsupported format: {other} (use 'rgba8' or 'rgba16float')"
                )));
            }
        };

        let settings = build_settings(&self.render_path, self.vsync, self.clustered_shading);
        let mut engine = Engine::new(RendererInitConfig::default(), settings);
        pollster::block_on(engine.init_headless(width, height, target_format)).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "Headless initialization failed: {e}"
            ))
        })?;

        self.engine = Some(RendererEngine::new(engine));

        let now = std::time::Instant::now();
        self.start_time = now;
        self.last_frame_time = now;

        Ok(())
    }

    /// Read back the current render target as raw bytes.
    ///
    /// Returns:
    ///     ``bytes``: Tightly-packed pixel data (RGBA8 = 4 bytes/px,
    ///     RGBA16Float = 8 bytes/px). Row order is top-to-bottom.
    fn readback_pixels<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let mut engine = self.engine_mut()?;
        let pixels = engine.readback_pixels().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("readback failed: {e}"))
        })?;
        Ok(pyo3::types::PyBytes::new(py, &pixels))
    }

    /// Create a :class:`ReadbackStream` for non-blocking, high-throughput
    /// GPU→CPU readback.
    ///
    /// Args:
    ///     buffer_count: Number of ring-buffer slots (default 3).
    ///
    /// Returns:
    ///     A :class:`ReadbackStream` instance.
    #[pyo3(signature = (buffer_count=3, max_stash_size=64))]
    fn create_readback_stream(
        &self,
        buffer_count: usize,
        max_stash_size: usize,
    ) -> PyResult<crate::readback::PyReadbackStream> {
        let engine = self.engine_ref()?;
        let stream = engine
            .renderer
            .create_readback_stream(buffer_count, max_stash_size)
            .map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "failed to create readback stream: {e}"
                ))
            })?;
        Ok(crate::readback::PyReadbackStream::new(
            self.engine_id()?,
            stream,
        ))
    }

    /// Drive pending GPU callbacks without blocking.
    ///
    /// Call this once per frame in a readback-stream loop so that
    /// ``map_async`` callbacks fire and frames become available via
    /// :meth:`ReadbackStream.try_recv`.
    fn poll_device(&self) -> PyResult<()> {
        let engine = self.engine_ref()?;
        engine.renderer.poll_device();
        Ok(())
    }

    // ----------------------------------------------------------------
    // Simple Recording API
    // ----------------------------------------------------------------

    /// Begin a recording session with the given number of ring-buffer slots.
    ///
    /// This is the **simple mode** counterpart to
    /// :meth:`create_readback_stream`. It creates an internal stream and
    /// enables :meth:`render_and_record` / :meth:`try_pull_frame` /
    /// :meth:`flush_recording`.
    ///
    /// Args:
    ///     buffer_count: Number of ring-buffer slots (default 3).
    ///
    /// Raises:
    ///     RuntimeError: If a recording session is already active.
    #[pyo3(signature = (buffer_count=3, max_stash_size=64))]
    fn start_recording(&mut self, buffer_count: usize, max_stash_size: usize) -> PyResult<()> {
        if self.active_stream.is_some() {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "recording session already active — call flush_recording() first",
            ));
        }
        let engine = self.engine_ref()?;
        let stream = engine
            .renderer
            .create_readback_stream(buffer_count, max_stash_size)
            .map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "failed to create readback stream: {e}"
                ))
            })?;
        drop(engine);
        self.active_stream = Some(stream);
        Ok(())
    }

    /// Update, render, and record one frame — all in a single call.
    ///
    /// Only a frame submitted by this call is enqueued and assigned a recording index.
    /// Pull completed frames with :meth:`try_pull_frame`.
    /// To record at a new size, flush this session and start another.
    ///
    /// Args:
    ///     dt: Delta time in seconds. If ``None``, computed from wall-clock.
    ///
    /// Raises:
    ///     RuntimeError: If no session is active, no frame was submitted, or the
    ///         output no longer matches the recording dimensions or format.
    #[pyo3(signature = (dt=None))]
    fn render_and_record(&mut self, dt: Option<f32>) -> PyResult<()> {
        let stream = self.active_stream.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("no active recording — call start_recording() first")
        })?;

        // ---- update + render ----
        let now = std::time::Instant::now();
        let delta = dt.unwrap_or_else(|| now.duration_since(self.last_frame_time).as_secs_f32());
        self.last_frame_time = now;

        let mut engine = self
            .engine
            .as_ref()
            .ok_or_else(renderer_uninitialized)?
            .borrow_mut()?;
        engine.update(delta);
        let output = advanced::render_engine_with_post_passes(&mut engine, &self.post_passes)
            .ok_or_else(|| PyRuntimeError::new_err("no frame was submitted for recording"))?;

        // ---- submit ----
        let texture = engine
            .renderer
            .headless_texture()
            .filter(|_| engine.renderer.is_output_current(output))
            .ok_or_else(|| {
                PyRuntimeError::new_err("submitted frame is not the current headless output")
            })?;
        if stream.dimensions() != (output.width, output.height)
            || stream.format() != texture.format()
        {
            return Err(PyRuntimeError::new_err(
                "submitted output does not match the recording dimensions or format",
            ));
        }
        let device = engine
            .renderer
            .device()
            .ok_or_else(|| PyRuntimeError::new_err("device not available"))?;
        let queue = engine
            .renderer
            .queue()
            .ok_or_else(|| PyRuntimeError::new_err("queue not available"))?;
        stream
            .submit_blocking(device, queue, texture)
            .map_err(|e| PyRuntimeError::new_err(format!("submit failed: {e}")))?;

        // ---- poll ----
        engine.renderer.poll_device();

        Ok(())
    }

    /// Return the next completed frame as ``dict``, or ``None``.
    ///
    /// The returned dict has:
    ///   - ``"pixels"``: ``bytes`` — tightly-packed pixel data.
    ///   - ``"frame_index"``: ``int`` — zero-based index.
    ///
    /// Raises:
    ///     RuntimeError: If no recording session is active.
    fn try_pull_frame<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let stream = self.active_stream.as_mut().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "no active recording — call start_recording() first",
            )
        })?;
        match stream.try_recv() {
            Ok(Some(frame)) => {
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("pixels", pyo3::types::PyBytes::new(py, &frame.pixels))?;
                dict.set_item("frame_index", frame.frame_index)?;
                Ok(Some(dict))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                e.to_string(),
            )),
        }
    }

    /// Block until all in-flight frames are received, then end the session.
    ///
    /// Returns:
    ///     ``list[dict]``: All remaining frames. Each dict has ``"pixels"``
    ///     (``bytes``) and ``"frame_index"`` (``int``).
    fn flush_recording<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        let mut stream = self.active_stream.take().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "no active recording — call start_recording() first",
            )
        })?;
        let engine = self.engine_ref()?;
        let device = engine.renderer.device().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("device not available")
        })?;

        let result = pyo3::types::PyList::empty(py);

        let flush_result = stream.flush(device).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("flush failed: {e}"))
        })?;

        for frame in flush_result {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("pixels", pyo3::types::PyBytes::new(py, &frame.pixels))?;
            dict.set_item("frame_index", frame.frame_index)?;
            result.append(dict)?;
        }

        Ok(result)
    }

    // ----------------------------------------------------------------
    // Timing
    // ----------------------------------------------------------------

    #[getter]
    fn get_time(&self) -> PyResult<f32> {
        Ok(self.engine_ref()?.time())
    }

    #[getter]
    fn get_frame_count(&self) -> PyResult<u64> {
        Ok(self.engine_ref()?.frame_count())
    }

    #[getter]
    fn get_input(&self) -> PyResult<crate::input::PyInput> {
        Ok(crate::input::PyInput::new(self.engine_id()?))
    }

    // ----------------------------------------------------------------
    // Context manager & cleanup
    // ----------------------------------------------------------------

    /// End any recording session and release all GPU resources.
    fn dispose(&mut self) {
        self.active_stream = None;
        self.engine = None;
        self.post_passes.clear();
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.dispose();
        false
    }

    // ----------------------------------------------------------------
    // Properties
    // ----------------------------------------------------------------

    #[getter]
    fn get_render_path(&self) -> &str {
        &self.render_path
    }

    #[getter]
    fn get_clustered_shading(&self) -> PyClusteredShadingMode {
        PyClusteredShadingMode::from_mode(self.clustered_shading)
    }

    #[setter]
    fn set_clustered_shading(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let mode = parse_clustered_shading_value(value)?;
        self.clustered_shading = mode;
        if let Some(engine) = &self.engine {
            engine
                .borrow_mut()?
                .renderer
                .set_clustered_shading_mode(mode);
        }
        Ok(())
    }

    #[getter]
    fn get_vsync(&self) -> bool {
        self.vsync
    }

    fn __repr__(&self) -> String {
        let init = if self.engine.is_some() {
            "initialized"
        } else {
            "not initialized"
        };
        format!(
            "Renderer(render_path='{}', vsync={}, clustered_shading={}, {})",
            self.render_path,
            self.vsync,
            clustered_shading_repr(self.clustered_shading),
            init
        )
    }
}

// ---------------------------------------------------------------------------
// Engine access helpers (for use within Renderer methods)
// ---------------------------------------------------------------------------

impl PyMythRenderer {
    pub(crate) fn engine_id(&self) -> PyResult<EngineId> {
        Ok(self
            .engine
            .as_ref()
            .ok_or_else(renderer_uninitialized)?
            .id())
    }

    pub(crate) fn engine_ref(&self) -> PyResult<std::cell::Ref<'_, Engine>> {
        self.engine
            .as_ref()
            .ok_or_else(renderer_uninitialized)?
            .borrow()
    }

    fn engine_mut(&self) -> PyResult<std::cell::RefMut<'_, Engine>> {
        self.engine
            .as_ref()
            .ok_or_else(renderer_uninitialized)?
            .borrow_mut()
    }
}

fn renderer_uninitialized() -> PyErr {
    PyRuntimeError::new_err(
        "Renderer not initialized. Call init_headless() or init_with_handle() first.",
    )
}

fn load_scene_document(
    path: &Path,
) -> myth_engine::scene_io::Result<myth_engine::scene_io::LoadedScene> {
    use myth_engine::scene_io::{SceneFileDocument, SceneRegistries};

    let path = std::path::absolute(path)?;
    let base = path.parent().unwrap_or(Path::new("."));
    let file = SceneFileDocument::read_from_file(&path)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let document = file.hydrate_async(base).await?;
        document
            .instantiate_for_editing(base, &SceneRegistries::default())
            .await
    })
}
