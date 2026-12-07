//! Python bindings for 3D Gaussian Splatting asset loading and settings.

use myth_engine::{GaussianAsset, GaussianAssetHandle};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::EngineId;

// ============================================================================
// PyGaussianAsset — opaque wrapper around a GaussianAssetHandle
// ============================================================================

/// A loaded Gaussian Splatting asset.
///
/// Load one with ``Renderer.load_gaussian_*`` or ``Engine.load_gaussian_*``
/// and call ``scene.add_gaussian_asset(name, asset)`` on a scene in the same engine.
#[pyclass(name = "GaussianAsset")]
pub struct PyGaussianAsset {
    owner: EngineId,
    handle: GaussianAssetHandle,
}

impl PyGaussianAsset {
    fn register(owner: EngineId, asset: GaussianAsset) -> PyResult<Self> {
        let handle = owner.with_engine(|engine| engine.assets.gaussian_assets.add(asset))?;
        Ok(Self { owner, handle })
    }

    pub(crate) fn handle_for(&self, destination: EngineId) -> PyResult<GaussianAssetHandle> {
        self.owner.require_owner(destination, "GaussianAsset")?;
        Ok(self.handle)
    }

    fn with_asset<R>(&self, f: impl FnOnce(&GaussianAsset) -> R) -> PyResult<R> {
        self.owner.with_engine(|engine| {
            let asset = engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .ok_or_else(|| PyRuntimeError::new_err("GaussianAsset not found"))?;
            Ok(f(&asset))
        })?
    }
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
        self.with_asset(GaussianAsset::num_points)
    }

    /// Spherical-harmonics degree (0–4).
    #[getter]
    fn sh_degree(&self) -> PyResult<u32> {
        self.with_asset(GaussianAsset::sh_degree)
    }

    /// Axis-aligned bounding box minimum corner ``[x, y, z]``.
    #[getter]
    fn aabb_min(&self) -> PyResult<[f32; 3]> {
        self.with_asset(|asset| asset.aabb_min().to_array())
    }

    /// Axis-aligned bounding box maximum corner ``[x, y, z]``.
    #[getter]
    fn aabb_max(&self) -> PyResult<[f32; 3]> {
        self.with_asset(|asset| asset.aabb_max().to_array())
    }

    /// Center of the axis-aligned bounds ``[x, y, z]``.
    #[getter]
    fn center(&self) -> PyResult<[f32; 3]> {
        self.with_asset(|asset| asset.center().to_array())
    }

    /// Scene extent (half-diagonal of the bounding box).
    #[getter]
    fn scene_extent(&self) -> PyResult<f32> {
        self.with_asset(GaussianAsset::scene_extent)
    }

    /// KHR color space of the reconstructed Gaussian appearance values.
    #[getter]
    fn color_space(&self) -> PyResult<&'static str> {
        self.with_asset(|asset| match asset.settings().color_space {
            myth_engine::GaussianColorSpace::SrgbRec709Display => "srgb_rec709_display",
            myth_engine::GaussianColorSpace::LinRec709Display => "lin_rec709_display",
        })
    }

    #[setter]
    fn set_color_space(&self, value: &str) -> PyResult<()> {
        let color_space = match value.to_lowercase().as_str() {
            "srgb_rec709_display" => myth_engine::GaussianColorSpace::SrgbRec709Display,
            "lin_rec709_display" => myth_engine::GaussianColorSpace::LinRec709Display,
            _ => {
                return Err(PyValueError::new_err(
                    "color_space must be 'srgb_rec709_display' or 'lin_rec709_display'",
                ));
            }
        };

        self.owner.with_engine(|engine| {
            let asset = engine
                .assets
                .gaussian_assets
                .get(self.handle)
                .ok_or_else(|| PyRuntimeError::new_err("GaussianAsset not found"))?;

            let updated_asset = asset.with_color_space(color_space);

            engine
                .assets
                .gaussian_assets
                .update(self.handle, updated_asset)
                .ok_or_else(|| PyRuntimeError::new_err("GaussianAsset not loaded"))?;
            Ok(())
        })?
    }

    fn __repr__(&self) -> String {
        self.with_asset(|asset| {
            format!(
                "GaussianAsset(count={}, sh_degree={})",
                asset.num_points(),
                asset.sh_degree()
            )
        })
        .unwrap_or_else(|_| "GaussianAsset(<released>)".to_owned())
    }
}

// ============================================================================
// Shared Engine and Renderer loaders (PLY / NPZ / SPZ / SOG)
// ============================================================================

/// Load a ``.ply`` file containing 3D Gaussian Splatting data.
///
/// Returns a ``GaussianAsset`` object.
pub(crate) fn load_gaussian_ply_impl(owner: EngineId, path: &str) -> PyResult<PyGaussianAsset> {
    let asset = myth_engine::load_gaussian_ply_from_source(path).map_err(|e| {
        PyRuntimeError::new_err(format!("Failed to load Gaussian PLY '{path}': {e}"))
    })?;
    PyGaussianAsset::register(owner, asset)
}

/// Load a ``.npz`` file containing compressed 3D Gaussian Splatting data.
///
/// Returns a ``GaussianAsset`` object.
#[cfg(feature = "3dgs-npz")]
pub(crate) fn load_gaussian_npz_impl(owner: EngineId, path: &str) -> PyResult<PyGaussianAsset> {
    let asset = myth_engine::load_gaussian_npz_from_source(path).map_err(|e| {
        PyRuntimeError::new_err(format!("Failed to load Gaussian NPZ '{path}': {e}"))
    })?;
    PyGaussianAsset::register(owner, asset)
}

/// Load a ``.spz`` file containing SPZ v4 compressed 3D Gaussian Splatting data.
///
/// Returns a ``GaussianAsset`` object.
#[cfg(feature = "3dgs-spz")]
pub(crate) fn load_gaussian_spz_impl(
    owner: EngineId,
    path: &str,
    untagged_source_frame: &str,
) -> PyResult<PyGaussianAsset> {
    let untagged_source_frame = match untagged_source_frame {
        "official_rub" => myth_engine::SpzUntaggedSourceFrame::OfficialRub,
        "splat_transform_raw_rdf" => myth_engine::SpzUntaggedSourceFrame::SplatTransformRawRdf,
        value => {
            return Err(PyValueError::new_err(format!(
                "untagged_source_frame must be 'official_rub' or 'splat_transform_raw_rdf', got '{value}'"
            )));
        }
    };
    let options = myth_engine::SpzLoadOptions {
        untagged_source_frame,
    };
    let asset =
        myth_engine::load_gaussian_spz_from_source_with_options(path, options).map_err(|e| {
            PyRuntimeError::new_err(format!("Failed to load Gaussian SPZ '{path}': {e}"))
        })?;
    PyGaussianAsset::register(owner, asset)
}

/// Load a bundled PlayCanvas / SuperSplat SOG v2 ``.sog`` asset.
///
/// Returns a ``GaussianAsset`` object.
#[cfg(feature = "3dgs-sog")]
pub(crate) fn load_gaussian_sog_impl(owner: EngineId, path: &str) -> PyResult<PyGaussianAsset> {
    let asset = myth_engine::load_gaussian_sog_from_source(path).map_err(|error| {
        PyRuntimeError::new_err(format!("Failed to load Gaussian SOG '{path}': {error}"))
    })?;
    PyGaussianAsset::register(owner, asset)
}
