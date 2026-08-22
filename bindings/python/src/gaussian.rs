//! Python bindings for 3D Gaussian Splatting — asset loading, scene integration,
//! and per-asset rendering settings.

use pyo3::prelude::*;

use crate::scene::PyObject3D;
use crate::{with_active_scene, with_engine};

// ============================================================================
// PyGaussianAsset — opaque wrapper around a GaussianAssetHandle
// ============================================================================

/// A loaded Gaussian Splatting asset.
///
/// Create one via an ``engine.load_gaussian_*`` method and add it to a scene
/// with ``scene.add_gaussian_asset(name, asset)``.
#[pyclass(name = "GaussianAsset")]
pub struct PyGaussianAsset {
    pub(crate) handle: myth_engine::GaussianAssetHandle,
}

#[pymethods]
impl PyGaussianAsset {
    /// Number of Gaussian primitives in the asset.
    #[getter]
    fn count(&self) -> PyResult<usize> {
        self.num_points()
    }

    /// Number of Gaussian primitives in the asset.
    #[getter]
    fn num_points(&self) -> PyResult<usize> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .map(|asset| asset.num_points())
                .unwrap_or(0)
        })
    }

    /// Spherical-harmonics degree (0–4).
    #[getter]
    fn sh_degree(&self) -> PyResult<u32> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .map(|asset| asset.sh_degree())
                .unwrap_or(0)
        })
    }

    /// Axis-aligned bounding box minimum corner ``[x, y, z]``.
    #[getter]
    fn aabb_min(&self) -> PyResult<[f32; 3]> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .map(|asset| asset.aabb_min().to_array())
                .unwrap_or([0.0; 3])
        })
    }

    /// Axis-aligned bounding box maximum corner ``[x, y, z]``.
    #[getter]
    fn aabb_max(&self) -> PyResult<[f32; 3]> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .map(|asset| asset.aabb_max().to_array())
                .unwrap_or([0.0; 3])
        })
    }

    /// Center of the axis-aligned bounds ``[x, y, z]``.
    #[getter]
    fn center(&self) -> PyResult<[f32; 3]> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .map(|asset| asset.center().to_array())
                .unwrap_or([0.0; 3])
        })
    }

    /// Scene extent (half-diagonal of the bounding box).
    #[getter]
    fn scene_extent(&self) -> PyResult<f32> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .map(|asset| asset.scene_extent())
                .unwrap_or(0.0)
        })
    }

    /// KHR color space of the reconstructed Gaussian appearance values.
    #[getter]
    fn color_space(&self) -> PyResult<&'static str> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .map(|asset| match asset.settings().color_space {
                    myth_engine::GaussianColorSpace::SrgbRec709Display => "srgb_rec709_display",
                    myth_engine::GaussianColorSpace::LinRec709Display => "lin_rec709_display",
                })
                .unwrap_or("srgb_rec709_display")
        })
    }

    #[setter]
    fn set_color_space(&self, value: &str) -> PyResult<()> {
        let color_space = match value.to_lowercase().as_str() {
            "srgb_rec709_display" => myth_engine::GaussianColorSpace::SrgbRec709Display,
            "lin_rec709_display" => myth_engine::GaussianColorSpace::LinRec709Display,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "color_space must be 'srgb_rec709_display' or 'lin_rec709_display'",
                ));
            }
        };

        with_engine(|engine| {
            let asset = engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("GaussianAsset not found")
                })?;

            let updated_asset = asset.with_color_space(color_space);

            engine
                .assets
                .gaussian_assets
                .update(self.handle, updated_asset)
                .ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("GaussianAsset not loaded")
                })?;
            Ok(())
        })?
    }

    fn __repr__(&self) -> PyResult<String> {
        with_engine(|engine| {
            if let Some(asset) = engine.assets.gaussian_assets.get(self.handle) {
                format!(
                    "GaussianAsset(count={}, sh_degree={})",
                    asset.num_points(),
                    asset.sh_degree()
                )
            } else {
                "GaussianAsset(<released>)".to_string()
            }
        })
    }
}

// ============================================================================
// PyEngine extensions (PLY / NPZ / SPZ / SOG)
// ============================================================================

/// Load a ``.ply`` file containing 3D Gaussian Splatting data.
///
/// Returns a ``GaussianAsset`` object.
pub fn load_gaussian_ply_impl(path: &str) -> PyResult<PyGaussianAsset> {
    let asset = myth_engine::load_gaussian_ply_from_source(path).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Failed to load Gaussian PLY '{path}': {e}"
        ))
    })?;
    let handle = with_engine(|engine| engine.assets.gaussian_assets.add(asset))?;
    Ok(PyGaussianAsset { handle })
}

/// Load a ``.npz`` file containing compressed 3D Gaussian Splatting data.
///
/// Returns a ``GaussianAsset`` object.
#[cfg(feature = "3dgs-npz")]
pub fn load_gaussian_npz_impl(path: &str) -> PyResult<PyGaussianAsset> {
    let asset = myth_engine::load_gaussian_npz_from_source(path).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Failed to load Gaussian NPZ '{path}': {e}"
        ))
    })?;
    let handle = with_engine(|engine| engine.assets.gaussian_assets.add(asset))?;
    Ok(PyGaussianAsset { handle })
}

/// Load a ``.spz`` file containing SPZ v4 compressed 3D Gaussian Splatting data.
///
/// Returns a ``GaussianAsset`` object.
#[cfg(feature = "3dgs-spz")]
pub fn load_gaussian_spz_impl(
    path: &str,
    untagged_source_frame: &str,
) -> PyResult<PyGaussianAsset> {
    let untagged_source_frame = match untagged_source_frame {
        "official_rub" => myth_engine::SpzUntaggedSourceFrame::OfficialRub,
        "splat_transform_raw_rdf" => myth_engine::SpzUntaggedSourceFrame::SplatTransformRawRdf,
        value => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "untagged_source_frame must be 'official_rub' or 'splat_transform_raw_rdf', got '{value}'"
            )));
        }
    };
    let options = myth_engine::SpzLoadOptions {
        untagged_source_frame,
    };
    let asset =
        myth_engine::load_gaussian_spz_from_source_with_options(path, options).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to load Gaussian SPZ '{path}': {e}"
            ))
        })?;
    let handle = with_engine(|engine| engine.assets.gaussian_assets.add(asset))?;
    Ok(PyGaussianAsset { handle })
}

/// Load a bundled PlayCanvas / SuperSplat SOG v2 ``.sog`` asset.
///
/// Returns a ``GaussianAsset`` object.
#[cfg(feature = "3dgs-sog")]
pub fn load_gaussian_sog_impl(path: &str) -> PyResult<PyGaussianAsset> {
    let asset = myth_engine::load_gaussian_sog_from_source(path).map_err(|error| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Failed to load Gaussian SOG '{path}': {error}"
        ))
    })?;
    let handle = with_engine(|engine| engine.assets.gaussian_assets.add(asset))?;
    Ok(PyGaussianAsset { handle })
}

// ============================================================================
// PyScene extensions (add_gaussian_asset)
// ============================================================================

/// Add a Gaussian splatting asset to the active scene.
///
/// Returns an ``Object3D`` handle for positioning the asset.
pub fn add_gaussian_asset_impl(name: &str, asset: &PyGaussianAsset) -> PyResult<PyObject3D> {
    let handle = asset.handle;
    let node = with_active_scene(|scene| scene.add_gaussian_asset(name, handle))?;
    Ok(PyObject3D::from_handle(node))
}
