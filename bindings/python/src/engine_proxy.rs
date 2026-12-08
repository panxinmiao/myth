//! PyEngine — The engine context proxy passed to Python callbacks.

use pyo3::prelude::*;

use crate::advanced::PyFullscreenPostPass;
use crate::scene::PyScene;
use crate::texture::{self, PyTextureHandle};
use crate::{EngineId, SceneRef};
use myth_engine::SceneExt;
use myth_engine::math::Vec4;
use myth_engine::scene::background::BackgroundMode;

/// Engine context, available inside `@app.init` and `@app.update` callbacks.
#[pyclass(name = "Engine")]
pub struct PyEngine {
    engine: EngineId,
    clear_color: Vec4,
}

impl PyEngine {
    pub(crate) fn new(engine: EngineId, clear_color: [f32; 4]) -> Self {
        Self {
            engine,
            clear_color: Vec4::from_array(clear_color),
        }
    }
}

#[pymethods]
impl PyEngine {
    // ---- Scene Management ----

    /// Create and activate a scene with the App's default RGBA background.
    fn create_scene(&self) -> PyResult<PyScene> {
        self.engine.with_engine(|engine| {
            let scene = SceneRef::create(self.engine, engine);
            scene
                .get_mut(&mut engine.scene_manager)?
                .background
                .set_mode(BackgroundMode::Color(self.clear_color));
            Ok(PyScene::new(scene))
        })?
    }

    /// Get the currently active scene.
    fn active_scene(&self) -> PyResult<Option<PyScene>> {
        self.engine
            .with_engine(|engine| SceneRef::active(self.engine, engine).map(PyScene::new))
    }

    /// Activate an existing scene owned by this engine.
    fn set_active_scene(&self, scene: &PyScene) -> PyResult<()> {
        scene.scene.set_active_for(self.engine)
    }

    /// Remove a scene and invalidate its handles. Removing the active scene clears it.
    fn remove_scene(&self, scene: &PyScene) -> PyResult<()> {
        scene.scene.remove_from(self.engine)
    }

    // ---- Asset Loading ----

    /// Load a 2D texture from a file path.
    #[pyo3(signature = (path, color_space="srgb", generate_mipmaps=true))]
    fn load_texture(
        &self,
        path: &str,
        color_space: &str,
        generate_mipmaps: bool,
    ) -> PyResult<PyTextureHandle> {
        let cs = texture::parse_color_space(color_space);

        self.engine.with_engine(|engine| {
            engine
                .assets
                .load_texture_blocking(path, cs, generate_mipmaps)
                .map(|handle| PyTextureHandle::from_handle(self.engine, handle))
                .map_err(|e| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "Failed to load texture '{path}': {e}"
                    ))
                })
        })?
    }

    /// Create a dynamic RGBA8 texture that can be updated in place.
    #[pyo3(signature = (name, width, height, data, color_space="srgb", generate_mipmaps=false))]
    fn create_dynamic_texture(
        &self,
        name: &str,
        width: u32,
        height: u32,
        data: &Bound<'_, PyAny>,
        color_space: &str,
        generate_mipmaps: bool,
    ) -> PyResult<PyTextureHandle> {
        texture::create_dynamic_texture_for_engine(
            self.engine,
            name,
            width,
            height,
            data,
            color_space,
            generate_mipmaps,
        )
    }

    /// Load an HDR environment texture.
    fn load_hdr_texture(&self, path: &str) -> PyResult<PyTextureHandle> {
        self.engine.with_engine(|engine| {
            engine
                .assets
                .load_hdr_texture_blocking(path)
                .map(|handle| PyTextureHandle::from_handle(self.engine, handle))
                .map_err(|e| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "Failed to load HDR texture '{path}': {e}"
                    ))
                })
        })?
    }

    /// Load a glTF/GLB model and add it to the active scene.
    fn load_gltf(&self, path: &str) -> PyResult<crate::scene::PyObject3D> {
        load_gltf(self.engine, path)
    }

    /// Register a named WGSL shader template on the active renderer.
    fn register_shader_template(&self, name: &str, source: &str) -> PyResult<()> {
        self.engine.with_engine(|engine| {
            engine.renderer.register_shader_template(name, source);
        })?;
        Ok(())
    }

    /// Add a reusable fullscreen post-process pass to the built-in App render loop.
    fn add_fullscreen_post_pass(&self, pass: &PyFullscreenPostPass) -> PyResult<()> {
        self.engine.with_engine(|_| ())?;
        crate::advanced::register_app_post_pass(pass);
        Ok(())
    }

    /// Remove all fullscreen post-process passes registered for the current App.
    fn clear_fullscreen_post_passes(&self) -> PyResult<()> {
        self.engine.with_engine(|_| ())?;
        crate::advanced::clear_app_post_passes();
        Ok(())
    }

    // ---- Timing ----

    #[getter]
    fn get_time(&self) -> PyResult<f32> {
        self.engine.with_engine(|engine| engine.time())
    }

    #[getter]
    fn get_frame_count(&self) -> PyResult<u64> {
        self.engine.with_engine(|engine| engine.frame_count())
    }

    // ---- Input ----

    #[getter]
    fn get_input(&self) -> crate::input::PyInput {
        crate::input::PyInput::new(self.engine)
    }

    // ---- Window ----

    /// Set the window title.
    ///
    /// Only works inside `@app.init` / `@app.update` callbacks when using
    /// the built-in `App` window.  Silently ignored when no window is
    /// available (e.g. `Renderer` mode).
    fn set_title(&self, title: &str) -> PyResult<()> {
        self.engine.with_engine(|_| ())?;
        crate::with_window(|window| {
            window.set_title(title);
        });
        Ok(())
    }

    // ---- Gaussian Splatting ----

    /// Load a ``.ply`` file containing 3D Gaussian Splatting data.
    ///
    /// Returns a ``GaussianAsset`` object that can be added to a scene.
    fn load_gaussian_ply(&self, path: &str) -> PyResult<crate::gaussian::PyGaussianAsset> {
        crate::gaussian::load_gaussian_ply_impl(self.engine, path)
    }

    /// Load a compressed ``.npz`` file containing 3D Gaussian Splatting data.
    ///
    /// Returns a ``GaussianAsset`` object that can be added to a scene.
    #[cfg(feature = "3dgs-npz")]
    fn load_gaussian_npz(&self, path: &str) -> PyResult<crate::gaussian::PyGaussianAsset> {
        crate::gaussian::load_gaussian_npz_impl(self.engine, path)
    }

    /// Load an SPZ v4 compressed ``.spz`` file containing 3D Gaussian Splatting data.
    ///
    /// ``untagged_source_frame`` is ``"official_rub"`` by default. Use
    /// ``"splat_transform_raw_rdf"`` only for known untagged SplatTransform
    /// output; a concrete coordinate tag in the file takes precedence.
    ///
    /// Returns a ``GaussianAsset`` object that can be added to a scene.
    #[cfg(feature = "3dgs-spz")]
    #[pyo3(signature = (path, *, untagged_source_frame="official_rub"))]
    fn load_gaussian_spz(
        &self,
        path: &str,
        untagged_source_frame: &str,
    ) -> PyResult<crate::gaussian::PyGaussianAsset> {
        crate::gaussian::load_gaussian_spz_impl(self.engine, path, untagged_source_frame)
    }

    /// Load a bundled PlayCanvas / SuperSplat SOG v2 ``.sog`` asset.
    ///
    /// Returns a ``GaussianAsset`` object that can be added to a scene.
    #[cfg(feature = "3dgs-sog")]
    fn load_gaussian_sog(&self, path: &str) -> PyResult<crate::gaussian::PyGaussianAsset> {
        crate::gaussian::load_gaussian_sog_impl(self.engine, path)
    }
}

pub(crate) fn load_gltf(id: EngineId, path: &str) -> PyResult<crate::scene::PyObject3D> {
    use pyo3::exceptions::PyRuntimeError;

    id.with_engine(|engine| {
        let scene_ref = SceneRef::active(id, engine)
            .ok_or_else(|| PyRuntimeError::new_err("No active scene"))?;
        let assets = engine
            .scene_manager
            .scene_assets(scene_ref.handle)
            .unwrap_or(&engine.assets);
        let prefab = myth_engine::assets::GltfLoader::load(path, assets.clone())
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to load glTF '{path}': {e}")))?;
        let scene = scene_ref.get_mut(&mut engine.scene_manager)?;
        Ok(crate::scene::PyObject3D::from_handle(
            scene_ref,
            scene.instantiate(&prefab),
        ))
    })?
}
