//! Python bindings for 3D Gaussian Splatting — cloud loading, scene integration,
//! and per-cloud rendering settings.

use pyo3::prelude::*;

use crate::scene::PyObject3D;
use crate::{with_active_scene, with_engine};

// ============================================================================
// PyGaussianCloud — opaque wrapper around a GaussianCloudHandle
// ============================================================================

/// A loaded Gaussian Splatting point cloud.
///
/// Create one via an ``engine.load_gaussian_*`` method and add it to a scene
/// with ``scene.add_gaussian_cloud(name, cloud)``.
#[pyclass(name = "GaussianCloud")]
pub struct PyGaussianCloud {
    pub(crate) handle: myth_engine::GaussianCloudHandle,
}

#[pymethods]
impl PyGaussianCloud {
    /// Number of Gaussian primitives in the cloud.
    #[getter]
    fn count(&self) -> PyResult<usize> {
        self.num_points()
    }

    /// Number of Gaussian primitives in the cloud.
    #[getter]
    fn num_points(&self) -> PyResult<usize> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_clouds
                .get(self.handle)
                .map(|c| c.num_points())
                .unwrap_or(0)
        })
    }

    /// Spherical-harmonics degree (0–3).
    #[getter]
    fn sh_degree(&self) -> PyResult<u32> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_clouds
                .get(self.handle)
                .map(|c| c.sh_degree())
                .unwrap_or(0)
        })
    }

    /// Axis-aligned bounding box minimum corner ``[x, y, z]``.
    #[getter]
    fn aabb_min(&self) -> PyResult<[f32; 3]> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_clouds
                .get(self.handle)
                .map(|c| c.aabb_min().to_array())
                .unwrap_or([0.0; 3])
        })
    }

    /// Axis-aligned bounding box maximum corner ``[x, y, z]``.
    #[getter]
    fn aabb_max(&self) -> PyResult<[f32; 3]> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_clouds
                .get(self.handle)
                .map(|c| c.aabb_max().to_array())
                .unwrap_or([0.0; 3])
        })
    }

    /// Center of the axis-aligned bounds ``[x, y, z]``.
    #[getter]
    fn center(&self) -> PyResult<[f32; 3]> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_clouds
                .get(self.handle)
                .map(|c| c.center().to_array())
                .unwrap_or([0.0; 3])
        })
    }

    /// Scene extent (half-diagonal of the bounding box).
    #[getter]
    fn scene_extent(&self) -> PyResult<f32> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_clouds
                .get(self.handle)
                .map(|c| c.scene_extent())
                .unwrap_or(0.0)
        })
    }

    /// Numeric encoding of the fitted Gaussian appearance values.
    #[getter]
    fn appearance_encoding(&self) -> PyResult<&'static str> {
        with_engine(|engine| {
            engine
                .assets
                .gaussian_clouds
                .get(self.handle)
                .map(|c| match c.settings().appearance_encoding {
                    myth_engine::GaussianAppearanceEncoding::Gamma22 => "gamma22",
                    myth_engine::GaussianAppearanceEncoding::Linear => "linear",
                })
                .unwrap_or("gamma22")
        })
    }

    #[setter]
    fn set_appearance_encoding(&self, value: &str) -> PyResult<()> {
        let appearance_encoding = match value.to_lowercase().as_str() {
            "gamma22" => myth_engine::GaussianAppearanceEncoding::Gamma22,
            "linear" => myth_engine::GaussianAppearanceEncoding::Linear,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "appearance_encoding must be 'gamma22' or 'linear'",
                ));
            }
        };

        with_engine(|engine| {
            let cloud = engine
                .assets
                .gaussian_clouds
                .get(self.handle)
                .ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("GaussianCloud asset not found")
                })?;

            let updated_cloud = cloud.with_appearance_encoding(appearance_encoding);

            engine
                .assets
                .gaussian_clouds
                .update(self.handle, updated_cloud)
                .ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("GaussianCloud asset not loaded")
                })?;
            Ok(())
        })?
    }

    fn __repr__(&self) -> PyResult<String> {
        with_engine(|engine| {
            if let Some(c) = engine.assets.gaussian_clouds.get(self.handle) {
                format!(
                    "GaussianCloud(count={}, sh_degree={})",
                    c.num_points(),
                    c.sh_degree()
                )
            } else {
                "GaussianCloud(<released>)".to_string()
            }
        })
    }
}

// ============================================================================
// PyEngine extensions (PLY / NPZ / SPZ / SOG)
// ============================================================================

/// Load a ``.ply`` file containing 3D Gaussian Splatting data.
///
/// Returns a ``GaussianCloud`` object.
pub fn load_gaussian_ply_impl(path: &str) -> PyResult<PyGaussianCloud> {
    let cloud = myth_engine::load_gaussian_ply_from_source(path).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Failed to load Gaussian PLY '{path}': {e}"
        ))
    })?;
    let handle = with_engine(|engine| engine.assets.gaussian_assets().add(cloud))?;
    Ok(PyGaussianCloud { handle })
}

/// Load a ``.npz`` file containing compressed 3D Gaussian Splatting data.
///
/// Returns a ``GaussianCloud`` object.
#[cfg(feature = "3dgs-npz")]
pub fn load_gaussian_npz_impl(path: &str) -> PyResult<PyGaussianCloud> {
    let cloud = myth_engine::load_gaussian_npz_from_source(path).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Failed to load Gaussian NPZ '{path}': {e}"
        ))
    })?;
    let handle = with_engine(|engine| engine.assets.gaussian_assets().add(cloud))?;
    Ok(PyGaussianCloud { handle })
}

/// Load a ``.spz`` file containing SPZ v4 compressed 3D Gaussian Splatting data.
///
/// Returns a ``GaussianCloud`` object.
#[cfg(feature = "3dgs-spz")]
pub fn load_gaussian_spz_impl(
    path: &str,
    untagged_source_frame: &str,
) -> PyResult<PyGaussianCloud> {
    let untagged_source_frame = match untagged_source_frame {
        "official_rub" => myth_engine::SpzUntaggedSourceFrame::OfficialRub,
        "splat_transform_raw_rdf" => {
            myth_engine::SpzUntaggedSourceFrame::SplatTransformRawRdf
        }
        value => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "untagged_source_frame must be 'official_rub' or 'splat_transform_raw_rdf', got '{value}'"
            )));
        }
    };
    let options = myth_engine::SpzLoadOptions {
        untagged_source_frame,
    };
    let cloud = myth_engine::load_gaussian_spz_from_source_with_options(path, options).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Failed to load Gaussian SPZ '{path}': {e}"
        ))
    })?;
    let handle = with_engine(|engine| engine.assets.gaussian_assets().add(cloud))?;
    Ok(PyGaussianCloud { handle })
}

/// Load a bundled PlayCanvas / SuperSplat SOG v2 ``.sog`` asset.
///
/// Returns a ``GaussianCloud`` object.
#[cfg(feature = "3dgs-sog")]
pub fn load_gaussian_sog_impl(path: &str) -> PyResult<PyGaussianCloud> {
    let asset = myth_engine::load_gaussian_sog_from_source(path).map_err(|error| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Failed to load Gaussian SOG '{path}': {error}"
        ))
    })?;
    let handle = with_engine(|engine| engine.assets.gaussian_assets().add(asset))?;
    Ok(PyGaussianCloud { handle })
}

// ============================================================================
// PyScene extensions (add_gaussian_cloud)
// ============================================================================

/// Add a Gaussian splatting cloud to the active scene.
///
/// Returns an ``Object3D`` handle for positioning the cloud.
pub fn add_gaussian_cloud_impl(name: &str, cloud: &PyGaussianCloud) -> PyResult<PyObject3D> {
    let handle = cloud.handle;
    let node = with_active_scene(|scene| scene.add_gaussian_cloud(name, handle))?;
    Ok(PyObject3D::from_handle(node))
}
