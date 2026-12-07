//! # Myth Engine — Python Bindings
//!
//! Provides a friendly, Three.js-style Python API for the Myth 3D rendering
//! engine. Handles resolve through their owning engine, which is available
//! during App callbacks or while its Renderer is initialized.

use pyo3::prelude::*;

mod advanced;
mod animation;
mod app;
mod camera;
mod context;
mod controls;
mod engine_proxy;
mod gaussian;
mod geometry;
mod input;
mod light;
mod material;
mod readback;
mod renderer;
mod scene;
mod texture;

pub(crate) use context::{EngineId, SceneRef};

// ---------------------------------------------------------------------------
// Window pointer
// ---------------------------------------------------------------------------
//
// We store a raw `*const dyn Window` in a `RefCell`.  The pointer is set
// before each callback and cleared after, so it is only dereferenced while
// the referent is live on the callstack.  No `transmute` is involved.

thread_local! {
    static WINDOW_PTR: std::cell::RefCell<Option<*const dyn myth_engine::app::Window>>
        = const { std::cell::RefCell::new(None) };
}

pub(crate) fn set_window_context(window: &dyn myth_engine::app::Window) {
    let ptr = window as *const (dyn myth_engine::app::Window + '_);
    // SAFETY: We erase the borrow lifetime from the fat pointer.  The pointer
    // is only stored for the duration of the callback (set before, cleared
    // after), so it never outlives the referent.
    let ptr: *const (dyn myth_engine::app::Window + 'static) = unsafe { std::mem::transmute(ptr) };
    WINDOW_PTR.with(|cell| {
        *cell.borrow_mut() = Some(ptr);
    });
}

pub(crate) fn clear_window_context() {
    WINDOW_PTR.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// Execute a closure with access to the Window trait object.
/// Returns `None` if called outside an init/update callback.
pub(crate) fn with_window<R>(f: impl FnOnce(&dyn myth_engine::app::Window) -> R) -> Option<R> {
    WINDOW_PTR.with(|cell| {
        let borrow = cell.borrow();
        (*borrow).map(|ptr| unsafe { f(&*ptr) })
    })
}

// ============================================================================
// Helper: extract geometry / material handles via duck-typing
// ============================================================================
//
// Instead of a rigid if-let downcast chain for every concrete type, we use
// PyO3's dynamic attribute access: any Python object that exposes a
// `_get_handle()` method (returning an integer index) is
// accepted.  The built-in geometry/material classes provide this attribute
// automatically.

pub(crate) fn extract_geometry_handle(
    geo: &Bound<'_, PyAny>,
) -> PyResult<myth_engine::GeometryHandle> {
    let bits = extract_handle_bits(geo, "Geometry")?;
    Ok(myth_engine::GeometryHandle::from(
        slotmap::KeyData::from_ffi(bits),
    ))
}

pub(crate) fn extract_material_handle(
    mat: &Bound<'_, PyAny>,
) -> PyResult<myth_engine::MaterialHandle> {
    let bits = extract_handle_bits(mat, "Material")?;
    Ok(myth_engine::MaterialHandle::from(
        slotmap::KeyData::from_ffi(bits),
    ))
}

fn extract_handle_bits(object: &Bound<'_, PyAny>, kind: &str) -> PyResult<u64> {
    if !object.hasattr("_get_handle")? {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "Expected a {kind} object"
        )));
    }
    object.call_method0("_get_handle")?.extract()
}

// ============================================================================
// Python Module Registration
// ============================================================================

/// The `myth` Python module.
#[pymodule]
fn myth_binding(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Core
    m.add_class::<app::PyApp>()?;
    m.add_class::<renderer::PyMythRenderer>()?;
    m.add_class::<engine_proxy::PyEngine>()?;
    m.add_class::<scene::PyScene>()?;
    m.add_class::<scene::PyObject3D>()?;
    m.add_class::<scene::PyFrameState>()?;

    // Geometry
    m.add_class::<geometry::PyBoxGeometry>()?;
    m.add_class::<geometry::PySphereGeometry>()?;
    m.add_class::<geometry::PyPlaneGeometry>()?;
    m.add_class::<geometry::PyCylinderGeometry>()?;
    m.add_class::<geometry::PyConeGeometry>()?;
    m.add_class::<geometry::PyTorusGeometry>()?;
    m.add_class::<geometry::PyCustomGeometry>()?;

    // Material
    m.add_class::<material::PyUnlitMaterial>()?;
    m.add_class::<material::PyPhongMaterial>()?;
    m.add_class::<material::PyPhysicalMaterial>()?;
    m.add_class::<advanced::PyShaderMaterial>()?;
    m.add_class::<advanced::PyFullscreenPostPass>()?;

    // Camera & Light
    m.add_class::<camera::PyAntiAliasing>()?;
    m.add_class::<camera::PyPerspectiveCamera>()?;
    m.add_class::<camera::PyOrthographicCamera>()?;
    m.add_class::<light::PyShadowFilter>()?;
    m.add_class::<light::PyShadowConfig>()?;
    m.add_class::<light::PyDirectionalLight>()?;
    m.add_class::<light::PyPointLight>()?;
    m.add_class::<light::PySpotLight>()?;
    m.add_class::<light::PyRectAreaLight>()?;

    // Component Proxies
    m.add_class::<camera::PyPerspectiveCameraComponent>()?;
    m.add_class::<camera::PyOrthographicCameraComponent>()?;
    m.add_class::<light::PyDirectionalLightComponent>()?;
    m.add_class::<light::PyPointLightComponent>()?;
    m.add_class::<light::PySpotLightComponent>()?;
    m.add_class::<light::PyRectAreaLightComponent>()?;
    m.add_class::<scene::PyMeshComponent>()?;

    // Texture
    m.add_class::<texture::PyTextureHandle>()?;

    // Controls
    m.add_class::<controls::PyOrbitControls>()?;

    // Input
    m.add_class::<input::PyInput>()?;

    // Animation
    m.add_class::<animation::PyAnimationMixer>()?;

    // Enums
    m.add_class::<renderer::PyRenderPath>()?;
    m.add_class::<renderer::PyClusteredShadingMode>()?;

    // Readback
    m.add_class::<readback::PyReadbackStream>()?;

    // Gaussian Splatting
    m.add_class::<gaussian::PyGaussianAsset>()?;

    Ok(())
}
