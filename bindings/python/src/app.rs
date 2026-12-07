//! PyApp — Application entry point and Python ↔ Engine bridge.

use std::cell::RefCell;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use myth_engine::Engine;
use myth_engine::app::{AppHandler, Window};
use myth_engine::engine::FrameState;

use crate::EngineId;
use crate::context::with_app_engine;
use crate::engine_proxy::PyEngine;
use crate::scene::PyFrameState;

// ---------------------------------------------------------------------------
// Pending callbacks (collected during compose_frame, called with GIL)
// ---------------------------------------------------------------------------

type BoxCb = Box<dyn FnOnce() + Send>;

thread_local! {
    static PENDING_CALLBACKS: RefCell<Vec<BoxCb>> = RefCell::new(Vec::new());
}

#[allow(dead_code)]
pub fn push_callback(cb: BoxCb) {
    PENDING_CALLBACKS.with(|v| v.borrow_mut().push(cb));
}

fn drain_callbacks() {
    PENDING_CALLBACKS.with(|v| {
        let cbs: Vec<BoxCb> = v.borrow_mut().drain(..).collect();
        for cb in cbs {
            cb();
        }
    });
}

// ---------------------------------------------------------------------------
// App run state, accessed by callbacks on the event loop thread.
// ---------------------------------------------------------------------------

struct RunningApp {
    init_fn: Option<Py<PyAny>>,
    update_fn: Option<Py<PyAny>>,
    clear_color: [f32; 4],
    callback_error: Option<PyErr>,
}

thread_local! {
    static RUNNING_APP: RefCell<Option<RunningApp>> = const { RefCell::new(None) };
}

struct AppRunGuard;

impl AppRunGuard {
    fn start(app: &PyApp, py: Python<'_>) -> PyResult<Self> {
        RUNNING_APP.with(|state| {
            let mut state = state.borrow_mut();
            if state.is_some() {
                return Err(PyRuntimeError::new_err(
                    "An App is already running on this thread",
                ));
            }
            *state = Some(RunningApp {
                init_fn: app.init_fn.as_ref().map(|f| f.clone_ref(py)),
                update_fn: app.update_fn.as_ref().map(|f| f.clone_ref(py)),
                clear_color: app.clear_color,
                callback_error: None,
            });
            Ok(())
        })?;
        crate::advanced::clear_app_post_passes();
        Ok(Self)
    }
}

impl Drop for AppRunGuard {
    fn drop(&mut self) {
        crate::advanced::clear_app_post_passes();
        drop(PENDING_CALLBACKS.with(RefCell::take));
        drop(RUNNING_APP.with(RefCell::take));
    }
}

struct CallbackWindowGuard;

impl Drop for CallbackWindowGuard {
    fn drop(&mut self) {
        crate::clear_window_context();
    }
}

struct PythonHandler {
    engine: EngineId,
}

impl PythonHandler {
    fn call_callback(&self, engine: &mut Engine, window: &dyn Window, frame: Option<&FrameState>) {
        let result = Python::attach(|py| {
            let callback = RUNNING_APP.with(|state| {
                let state = state.borrow();
                let state = state.as_ref()?;
                if state.callback_error.is_some() {
                    return None;
                }
                let callback = if frame.is_some() {
                    state.update_fn.as_ref()
                } else {
                    state.init_fn.as_ref()
                };
                callback.map(|callback| (callback.clone_ref(py), state.clear_color))
            });
            let Some((callback, clear_color)) = callback else {
                return Ok(());
            };

            crate::set_window_context(window);
            let _window_guard = CallbackWindowGuard;
            with_app_engine(self.engine, engine, || {
                let ctx = Py::new(py, PyEngine::new(self.engine, clear_color))?;
                if let Some(frame) = frame {
                    let py_frame = Py::new(
                        py,
                        PyFrameState::new(frame.time, frame.dt, frame.frame_count),
                    )?;
                    callback.call1(py, (ctx, py_frame))?;
                } else {
                    callback.call1(py, (ctx,))?;
                }
                drain_callbacks();
                Ok(())
            })
        });

        if let Err(error) = result {
            RUNNING_APP.with(|state| {
                if let Some(state) = state.borrow_mut().as_mut() {
                    state.callback_error = Some(error);
                }
            });
        }
    }
}

impl AppHandler for PythonHandler {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let handler = Self {
            engine: EngineId::new(),
        };
        handler.call_callback(engine, window, None);
        handler
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        self.call_callback(engine, window, Some(frame));
    }

    fn should_exit(&self) -> bool {
        RUNNING_APP.with(|state| {
            state
                .borrow()
                .as_ref()
                .is_some_and(|state| state.callback_error.is_some())
        })
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        if !self.should_exit() {
            crate::advanced::render_engine_with_registered_post_passes(engine);
        }
    }
}

// ---------------------------------------------------------------------------
// build_settings (delegated to renderer module)
// ---------------------------------------------------------------------------

use crate::renderer::build_settings;

// ---------------------------------------------------------------------------
// PyApp — the Python-facing application class
// ---------------------------------------------------------------------------

/// The main myth application.
///
/// Register `@app.init` and `@app.update` callbacks, then call `app.run()`.
///
/// Example:
/// ```python
/// import myth
///
/// app = myth.App(title="My App", render_path="hdr")
///
/// @app.init
/// def init(ctx):
///     scene = ctx.create_scene()
///     ...
///
/// @app.update
/// def update(ctx, frame):
///     ...
///
/// app.run()
/// ```
#[pyclass(name = "App")]
pub struct PyApp {
    title: String,
    render_path: String,
    vsync: bool,
    clustered_shading: myth_engine::ClusteredShadingMode,
    clear_color: [f32; 4],
    init_fn: Option<Py<PyAny>>,
    update_fn: Option<Py<PyAny>>,
}

#[pymethods]
impl PyApp {
    #[new]
    #[pyo3(signature = (
        title = "Myth Engine",
        render_path = None,
        vsync = true,
        clustered_shading = None,
        clear_color = [0.1, 0.1, 0.1, 1.0],
    ))]
    fn new(
        title: &str,
        render_path: Option<&Bound<'_, PyAny>>,
        vsync: bool,
        clustered_shading: Option<&Bound<'_, PyAny>>,
        clear_color: [f32; 4],
    ) -> PyResult<Self> {
        let rp = match render_path {
            Some(obj) => crate::renderer::parse_render_path(obj)?,
            None => "basic".to_string(),
        };
        let clustered_shading = crate::renderer::parse_clustered_shading(clustered_shading)?;
        Ok(Self {
            title: title.to_string(),
            render_path: rp,
            vsync,
            clustered_shading,
            clear_color,
            init_fn: None,
            update_fn: None,
        })
    }

    /// Register an init callback. Used as a decorator: `@app.init`.
    fn init(&mut self, py: Python<'_>, func: Py<PyAny>) -> Py<PyAny> {
        self.init_fn = Some(func.clone_ref(py));
        func
    }

    /// Register a per-frame update callback. Used as a decorator: `@app.update`.
    fn update(&mut self, py: Python<'_>, func: Py<PyAny>) -> Py<PyAny> {
        self.update_fn = Some(func.clone_ref(py));
        func
    }

    /// Run the application until the window closes or a callback raises.
    ///
    /// Callback exceptions are re-raised after the event loop exits.
    fn run(&self, py: Python<'_>) -> PyResult<()> {
        let _app_run = AppRunGuard::start(self, py)?;
        let settings = build_settings(&self.render_path, self.vsync, self.clustered_shading);
        let title = self.title.clone();

        let result = py.detach(|| {
            myth_engine::App::new()
                .with_title(title)
                .with_settings(settings)
                .run::<PythonHandler>()
        });

        let callback_error = RUNNING_APP.with(|state| {
            state
                .borrow_mut()
                .as_mut()
                .and_then(|state| state.callback_error.take())
        });
        if let Some(error) = callback_error {
            return Err(error);
        }

        result.map_err(|e| PyRuntimeError::new_err(format!("Engine error: {e}")))
    }

    #[getter]
    fn get_title(&self) -> &str {
        &self.title
    }
    #[setter]
    fn set_title(&mut self, val: String) {
        self.title = val;
    }

    #[getter]
    fn get_render_path(&self) -> &str {
        &self.render_path
    }
    #[setter]
    fn set_render_path(&mut self, val: &Bound<'_, PyAny>) -> PyResult<()> {
        self.render_path = crate::renderer::parse_render_path(val)?;
        Ok(())
    }

    #[getter]
    fn get_clustered_shading(&self) -> crate::renderer::PyClusteredShadingMode {
        crate::renderer::PyClusteredShadingMode::from_mode(self.clustered_shading)
    }

    #[setter]
    fn set_clustered_shading(&mut self, val: &Bound<'_, PyAny>) -> PyResult<()> {
        self.clustered_shading = crate::renderer::parse_clustered_shading_value(val)?;
        Ok(())
    }

    #[getter]
    fn get_vsync(&self) -> bool {
        self.vsync
    }
    #[setter]
    fn set_vsync(&mut self, val: bool) {
        self.vsync = val;
    }

    /// Default RGBA background for scenes created by the callback's Engine.
    #[getter]
    fn get_clear_color(&self) -> [f32; 4] {
        self.clear_color
    }
    #[setter]
    fn set_clear_color(&mut self, val: [f32; 4]) {
        self.clear_color = val;
    }

    fn __repr__(&self) -> String {
        format!(
            "App(title='{}', render_path='{}', vsync={}, clustered_shading={})",
            self.title,
            self.render_path,
            self.vsync,
            crate::renderer::clustered_shading_repr(self.clustered_shading)
        )
    }
}
