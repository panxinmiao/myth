//! PyApp — Application entry point and Python ↔ Engine bridge.

use std::cell::RefCell;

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
// Stored Python callbacks (set before run, used by PythonHandler)
// ---------------------------------------------------------------------------

thread_local! {
    static INIT_FN: RefCell<Option<Py<PyAny>>> = const { RefCell::new(None) };
    static UPDATE_FN: RefCell<Option<Py<PyAny>>> = const { RefCell::new(None) };
}

// ---------------------------------------------------------------------------
// PythonHandler — implements myth_engine::AppHandler
// ---------------------------------------------------------------------------

struct PythonHandler {
    engine: EngineId,
}

impl AppHandler for PythonHandler {
    fn init(engine: &mut Engine, window: &dyn Window) -> Self {
        let id = EngineId::new();
        INIT_FN.with(|cell| {
            let borrow = cell.borrow();
            if let Some(ref init_fn) = *borrow {
                crate::set_window_context(window);

                with_app_engine(id, engine, || {
                    Python::attach(|py| {
                        let ctx = Py::new(py, PyEngine::new(id)).unwrap();
                        let result = init_fn.call1(py, (ctx,));

                        if let Err(e) = result {
                            e.print(py);
                            // If init callback fails, we can't continue — exit immediately.
                            std::process::exit(1);
                        }

                        drain_callbacks();
                    })
                });

                crate::clear_window_context();
            }
        });

        Self { engine: id }
    }

    fn update(&mut self, engine: &mut Engine, window: &dyn Window, frame: &FrameState) {
        UPDATE_FN.with(|cell| {
            let borrow = cell.borrow();
            if let Some(ref update_fn) = *borrow {
                crate::set_window_context(window);

                with_app_engine(self.engine, engine, || {
                    Python::attach(|py| {
                        let ctx = Py::new(py, PyEngine::new(self.engine)).unwrap();
                        let py_frame = Py::new(
                            py,
                            PyFrameState::new(frame.time, frame.dt, frame.frame_count),
                        )
                        .unwrap();

                        let result = update_fn.call1(py, (ctx, py_frame));

                        if let Err(e) = result {
                            e.print(py);
                            // If update callback fails, we can't continue — exit immediately.
                            // todo: make sure this is correct.
                            std::process::exit(1);
                        }

                        drain_callbacks();
                    })
                });

                crate::clear_window_context();
            }
        });
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        crate::advanced::render_engine_with_registered_post_passes(engine);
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

    /// Run the application (blocking).
    fn run(&self, py: Python<'_>) -> PyResult<()> {
        let settings = build_settings(&self.render_path, self.vsync, self.clustered_shading);

        crate::advanced::clear_app_post_passes();

        // Store callbacks in thread-locals so PythonHandler can access them.
        if let Some(ref f) = self.init_fn {
            INIT_FN.with(|cell| *cell.borrow_mut() = Some(f.clone_ref(py)));
        }
        if let Some(ref f) = self.update_fn {
            UPDATE_FN.with(|cell| *cell.borrow_mut() = Some(f.clone_ref(py)));
        }

        let title = self.title.clone();

        let result = py.detach(|| {
            myth_engine::App::new()
                .with_title(title)
                .with_settings(settings)
                .run::<PythonHandler>()
        });

        // Clean up thread-locals.
        INIT_FN.with(|cell| *cell.borrow_mut() = None);
        UPDATE_FN.with(|cell| *cell.borrow_mut() = None);
        crate::advanced::clear_app_post_passes();

        result.map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Engine error: {e}"))
        })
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
    fn set_render_path(&mut self, val: String) {
        self.render_path = val;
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
