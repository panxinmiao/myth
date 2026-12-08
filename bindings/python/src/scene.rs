//! Scene, Object3D, MeshComponent, FrameState — high-level wrappers around
//! `myth_engine::Scene`.

use myth_engine::assets::AssetServer;
use myth_engine::math::{Quat, Vec3};
use myth_engine::resources::tone_mapping::AgxLook;
use myth_engine::resources::{SsgiQuality, SsrQuality};
use myth_engine::{NodeHandle, Scene, Transform};
use pyo3::exceptions::{PyReferenceError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use myth_engine::ToneMappingMode;
use myth_engine::resources::mesh::Mesh;
use myth_engine::scene::{Node, camera::Camera};

use crate::animation::PyAnimationMixer;
use crate::camera::{PyOrthographicCamera, PyPerspectiveCamera, get_camera_component};
use crate::light::{
    PyDirectionalLight, PyPointLight, PyRectAreaLight, PySpotLight, get_light_component,
};
use crate::texture::PyTextureHandle;
use crate::{SceneRef, extract_geometry_handle, extract_material_handle};

fn parse_ssgi_quality(quality: &str) -> PyResult<SsgiQuality> {
    match quality.to_lowercase().as_str() {
        "low" => Ok(SsgiQuality::Low),
        "medium" => Ok(SsgiQuality::Medium),
        "high" => Ok(SsgiQuality::High),
        "ultra" => Ok(SsgiQuality::Ultra),
        "custom" => Ok(SsgiQuality::Custom),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unsupported SSGI quality: {quality} (use 'low', 'medium', 'high', 'ultra', or 'custom')"
        ))),
    }
}

fn parse_ssr_quality(quality: &str) -> PyResult<SsrQuality> {
    match quality.to_lowercase().as_str() {
        "low" => Ok(SsrQuality::Low),
        "medium" => Ok(SsrQuality::Medium),
        "high" => Ok(SsrQuality::High),
        "ultra" => Ok(SsrQuality::Ultra),
        "custom" => Ok(SsrQuality::Custom),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unsupported SSR quality: {quality} (use 'low', 'medium', 'high', 'ultra', or 'custom')"
        ))),
    }
}

// ============================================================================
// PyScene — A reference to a scene in its owning engine.
// ============================================================================

/// A scene object that holds all objects, lights, and cameras for rendering.
///
/// Obtained via `engine.create_scene()`, `renderer.create_scene()` or
/// `renderer.load_scene()`.
/// A Scene keeps referring to the same scene when another scene becomes active.
#[pyclass(name = "Scene")]
pub struct PyScene {
    pub(crate) scene: SceneRef,
}

impl PyScene {
    pub(crate) fn new(scene: SceneRef) -> Self {
        Self { scene }
    }

    fn with_renderer_assets<R>(
        &self,
        f: impl FnOnce(&mut Scene, &AssetServer) -> PyResult<R>,
    ) -> PyResult<R> {
        self.scene.engine.with_engine(|engine| {
            let manager = &mut engine.scene_manager;
            if manager.scene_assets(self.scene.handle).is_some() {
                return Err(PyValueError::new_err(
                    "Renderer-owned assets cannot be attached to a scene with its own asset storage",
                ));
            }
            f(self.scene.get_mut(manager)?, &engine.assets)
        })?
    }

    fn viewport_aspect(&self) -> PyResult<f32> {
        let (width, height) = self.scene.engine.with_engine(|engine| engine.size())?;
        Ok(if height > 0 {
            width as f32 / height as f32
        } else {
            1.0
        })
    }
}

#[pymethods]
impl PyScene {
    // ----------------------------------------------------------------
    // Mesh
    // ----------------------------------------------------------------

    /// Add a mesh to the scene from geometry + material.
    ///
    /// Returns an `Object3D` handle that can be used to move, rotate, scale the mesh.
    ///
    /// # Arguments
    /// * `geometry` — BoxGeometry, SphereGeometry, PlaneGeometry, CylinderGeometry, ConeGeometry, TorusGeometry ...
    /// * `material` — BasicMaterial, PhongMaterial, PhysicalMaterial ...
    fn add_mesh(
        &self,
        geometry: &Bound<'_, PyAny>,
        material: &Bound<'_, PyAny>,
    ) -> PyResult<PyObject3D> {
        self.with_renderer_assets(|_, _| Ok(()))?;
        let (geo_h, mat_h) = {
            let _current = self.scene.engine.make_current();
            (
                extract_geometry_handle(geometry)?,
                extract_material_handle(material)?,
            )
        };
        let handle = self.with_renderer_assets(|scene, assets| {
            if !assets.geometries.is_loaded(geo_h) {
                return Err(PyReferenceError::new_err("Geometry is no longer available"));
            }
            if !assets.materials.is_loaded(mat_h) {
                return Err(PyReferenceError::new_err("Material is no longer available"));
            }
            Ok(scene.add_mesh(Mesh::new(geo_h, mat_h)))
        })?;
        Ok(PyObject3D::from_handle(self.scene, handle))
    }

    // ----------------------------------------------------------------
    // Camera
    // ----------------------------------------------------------------

    /// Add a camera to the scene.
    ///
    /// Args:
    ///     camera: A PerspectiveCamera or OrthographicCamera.
    ///
    /// Returns an Object3D node handle. Set `scene.active_camera = node` to render from it.
    fn add_camera(&self, camera: &Bound<'_, PyAny>) -> PyResult<PyObject3D> {
        if let Ok(persp) = camera.extract::<PyPerspectiveCamera>() {
            let aspect = if persp.aspect > 0.0 {
                persp.aspect
            } else {
                self.viewport_aspect()?
            };
            let handle = self.scene.with_scene(|scene| {
                let mut cam = Camera::new_perspective(persp.fov, aspect, persp.near);
                cam.set_aa_mode(persp.anti_aliasing.mode);
                let h = scene.add_camera(cam);
                if let Some(node) = scene.node_mut(h) {
                    node.transform.position =
                        Vec3::new(persp.position[0], persp.position[1], persp.position[2]);
                }
                h
            })?;
            return Ok(PyObject3D::from_handle(self.scene, handle));
        }
        if let Ok(ortho) = camera.extract::<PyOrthographicCamera>() {
            let aspect = self.viewport_aspect()?;
            let handle = self.scene.with_scene(|scene| {
                let mut cam = Camera::new_orthographic(ortho.size, aspect, ortho.near, ortho.far);
                cam.set_aa_mode(ortho.anti_aliasing.mode);
                let h = scene.add_camera(cam);
                if let Some(node) = scene.node_mut(h) {
                    node.transform.position =
                        Vec3::new(ortho.position[0], ortho.position[1], ortho.position[2]);
                }
                h
            })?;
            return Ok(PyObject3D::from_handle(self.scene, handle));
        }
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "Expected PerspectiveCamera or OrthographicCamera",
        ))
    }

    // ----------------------------------------------------------------
    // Light
    // ----------------------------------------------------------------

    /// Add a light to the scene.
    ///
    /// Args:
    ///     light: A DirectionalLight, PointLight, SpotLight, or RectAreaLight.
    fn add_light(&self, light: &Bound<'_, PyAny>) -> PyResult<PyObject3D> {
        if let Ok(dir) = light.extract::<PyDirectionalLight>() {
            let handle = self
                .scene
                .with_scene(|scene| scene.add_light(dir.to_myth_light()))?;
            return Ok(PyObject3D::from_handle(self.scene, handle));
        }
        if let Ok(pt) = light.extract::<PyPointLight>() {
            let handle = self
                .scene
                .with_scene(|scene| scene.add_light(pt.to_myth_light()))?;
            return Ok(PyObject3D::from_handle(self.scene, handle));
        }
        if let Ok(sp) = light.extract::<PySpotLight>() {
            let handle = self
                .scene
                .with_scene(|scene| scene.add_light(sp.to_myth_light()))?;
            return Ok(PyObject3D::from_handle(self.scene, handle));
        }
        if let Ok(area) = light.extract::<PyRectAreaLight>() {
            let handle = self
                .scene
                .with_scene(|scene| scene.add_light(area.to_myth_light()))?;
            return Ok(PyObject3D::from_handle(self.scene, handle));
        }
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "Expected DirectionalLight, PointLight, SpotLight, or RectAreaLight",
        ))
    }

    // ----------------------------------------------------------------
    // Gaussian Splatting
    // ----------------------------------------------------------------

    /// Add a Gaussian splatting asset to the scene.
    ///
    /// Args:
    ///     name: Display name for the scene node.
    ///     asset: A ``GaussianAsset`` loaded by this scene's Engine or Renderer.
    ///
    /// Returns an ``Object3D`` handle for positioning the asset.
    fn add_gaussian_asset(
        &self,
        name: &str,
        asset: &crate::gaussian::PyGaussianAsset,
    ) -> PyResult<PyObject3D> {
        let asset = asset.handle_for(self.scene.engine)?;
        let handle =
            self.with_renderer_assets(|scene, _| Ok(scene.add_gaussian_asset(name, asset)))?;
        Ok(PyObject3D::from_handle(self.scene, handle))
    }

    // ----------------------------------------------------------------
    // Hierarchy
    // ----------------------------------------------------------------

    /// Create an empty root node, optionally with a name.
    #[pyo3(signature = (name=None))]
    fn create_node(&self, name: Option<&str>) -> PyResult<PyObject3D> {
        let handle = self.scene.with_scene(|scene| {
            let handle = scene.add_node(Node::new());
            if let Some(name) = name {
                scene.set_name(handle, name);
            }
            handle
        })?;
        Ok(PyObject3D::from_handle(self.scene, handle))
    }

    /// Remove a node and all its descendants from this scene.
    fn remove_node(&self, node: &PyObject3D) -> PyResult<()> {
        let handle = node.handle_for(self.scene)?;
        self.scene.with_scene(|scene| scene.remove_node(handle))
    }

    /// Attach a child node to a parent node.
    fn attach(&self, child: &PyObject3D, parent: &PyObject3D) -> PyResult<()> {
        let child = child.handle_for(self.scene)?;
        let parent = parent.handle_for(self.scene)?;
        self.scene.with_scene(|scene| scene.attach(child, parent))
    }

    /// Find a node by name. Returns None if not found.
    fn find_node_by_name(&self, name: &str) -> PyResult<Option<PyObject3D>> {
        let result = self.scene.with_scene(|scene| {
            scene
                .find_node_by_name(name)
                .map(|handle| PyObject3D::from_handle(self.scene, handle))
        })?;
        Ok(result)
    }

    // ----------------------------------------------------------------
    // Active Camera
    // ----------------------------------------------------------------

    /// Set the active camera for rendering, or pass `None` to clear it.
    #[setter]
    fn set_active_camera(&self, cam: Option<PyRef<'_, PyObject3D>>) -> PyResult<()> {
        let handle = cam.map(|cam| cam.handle_for(self.scene)).transpose()?;
        self.scene.with_scene(|scene| {
            if handle.is_some_and(|handle| scene.camera(handle).is_none()) {
                return Err(PyTypeError::new_err("Object3D has no camera component"));
            }
            scene.active_camera = handle;
            Ok(())
        })?
    }

    #[getter]
    fn get_active_camera(&self) -> PyResult<Option<PyObject3D>> {
        let result = self.scene.with_scene(|scene| {
            scene
                .active_camera
                .map(|handle| PyObject3D::from_handle(self.scene, handle))
        })?;
        Ok(result)
    }

    // ----------------------------------------------------------------
    // Background
    // ----------------------------------------------------------------

    /// Set the background to a solid color (r, g, b in 0..1).
    fn set_background_color(&self, r: f32, g: f32, b: f32) -> PyResult<()> {
        self.scene.with_scene(|scene| {
            scene.set_background_color(r, g, b);
        })?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // Environment (IBL / Skybox)
    // ----------------------------------------------------------------

    /// Set the environment map for IBL lighting.
    fn set_environment_map(&self, tex: &PyTextureHandle) -> PyResult<()> {
        let th = tex.handle_for(self.scene.engine)?;
        self.with_renderer_assets(|scene, _| {
            scene.environment.set_env_map(Some(th));
            Ok(())
        })
    }

    /// Set the environment map intensity.
    fn set_environment_intensity(&self, intensity: f32) -> PyResult<()> {
        self.scene.with_scene(|scene| {
            scene.environment.set_intensity(intensity);
        })?;
        Ok(())
    }

    /// Set the ambient light color for environment lighting.
    fn set_ambient_light(&self, r: f32, g: f32, b: f32) -> PyResult<()> {
        self.scene.with_scene(|scene| {
            scene.environment.set_ambient_light(Vec3::new(r, g, b));
        })?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // Bloom
    // ----------------------------------------------------------------

    /// Convenience: enable/disable bloom with optional strength and radius.
    #[pyo3(signature = (enabled, strength=None, radius=None))]
    fn set_bloom(&self, enabled: bool, strength: Option<f32>, radius: Option<f32>) -> PyResult<()> {
        self.scene.with_scene(|scene| {
            scene.bloom.set_enabled(enabled);
            if let Some(s) = strength {
                scene.bloom.set_strength(s);
            }
            if let Some(r) = radius {
                scene.bloom.set_radius(r);
            }
        })?;
        Ok(())
    }

    fn set_bloom_enabled(&self, enabled: bool) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.bloom.set_enabled(enabled))?;
        Ok(())
    }

    fn set_bloom_strength(&self, strength: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.bloom.set_strength(strength))?;
        Ok(())
    }

    fn set_bloom_radius(&self, radius: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.bloom.set_radius(radius))?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // SSAO
    // ----------------------------------------------------------------

    fn set_ssao_enabled(&self, enabled: bool) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssao.set_enabled(enabled))?;
        Ok(())
    }

    fn set_ssao_radius(&self, radius: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssao.set_radius(radius))?;
        Ok(())
    }

    fn set_ssao_bias(&self, bias: f32) -> PyResult<()> {
        self.scene.with_scene(|scene| scene.ssao.set_bias(bias))?;
        Ok(())
    }

    fn set_ssao_intensity(&self, intensity: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssao.set_intensity(intensity))?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // SSGI
    // ----------------------------------------------------------------

    /// Convenience: enable/disable SSGI with optional quality and core tuning.
    #[pyo3(signature = (enabled, quality=None, intensity=None, max_distance=None, thickness=None))]
    fn set_ssgi(
        &self,
        enabled: bool,
        quality: Option<&str>,
        intensity: Option<f32>,
        max_distance: Option<f32>,
        thickness: Option<f32>,
    ) -> PyResult<()> {
        let quality = quality.map(parse_ssgi_quality).transpose()?;
        self.scene.with_scene(|scene| {
            scene.ssgi.set_enabled(enabled);
            if let Some(q) = quality {
                scene.ssgi.set_quality(q);
            }
            if let Some(v) = intensity {
                scene.ssgi.set_intensity(v);
            }
            if let Some(v) = max_distance {
                scene.ssgi.set_max_distance(v);
            }
            if let Some(v) = thickness {
                scene.ssgi.set_thickness(v);
            }
        })?;
        Ok(())
    }

    fn set_ssgi_enabled(&self, enabled: bool) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssgi.set_enabled(enabled))?;
        Ok(())
    }

    fn set_ssgi_quality(&self, quality: &str) -> PyResult<()> {
        let quality = parse_ssgi_quality(quality)?;
        self.scene
            .with_scene(|scene| scene.ssgi.set_quality(quality))?;
        Ok(())
    }

    fn set_ssgi_intensity(&self, intensity: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssgi.set_intensity(intensity))?;
        Ok(())
    }

    fn set_ssgi_max_distance(&self, max_distance: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssgi.set_max_distance(max_distance))?;
        Ok(())
    }

    fn set_ssgi_thickness(&self, thickness: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssgi.set_thickness(thickness))?;
        Ok(())
    }

    fn set_ssgi_max_steps(&self, max_steps: u32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssgi.set_max_steps(max_steps))?;
        Ok(())
    }

    fn set_ssgi_atrous_passes(&self, passes: u32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssgi.set_atrous_passes(passes))?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // SSR
    // ----------------------------------------------------------------

    /// Convenience: enable/disable SSR with optional quality and core tuning.
    #[pyo3(signature = (enabled, quality=None, intensity=None, max_distance=None, thickness=None, spatial_radius=None))]
    fn set_ssr(
        &self,
        enabled: bool,
        quality: Option<&str>,
        intensity: Option<f32>,
        max_distance: Option<f32>,
        thickness: Option<f32>,
        spatial_radius: Option<u32>,
    ) -> PyResult<()> {
        let quality = quality.map(parse_ssr_quality).transpose()?;
        self.scene.with_scene(|scene| {
            scene.ssr.set_enabled(enabled);
            if let Some(q) = quality {
                scene.ssr.set_quality(q);
            }
            if let Some(v) = intensity {
                scene.ssr.set_intensity(v);
            }
            if let Some(v) = max_distance {
                scene.ssr.set_max_distance(v);
            }
            if let Some(v) = thickness {
                scene.ssr.set_thickness(v);
            }
            if let Some(v) = spatial_radius {
                scene.ssr.set_spatial_radius(v);
            }
        })?;
        Ok(())
    }

    fn set_ssr_enabled(&self, enabled: bool) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssr.set_enabled(enabled))?;
        Ok(())
    }

    fn set_ssr_quality(&self, quality: &str) -> PyResult<()> {
        let quality = parse_ssr_quality(quality)?;
        self.scene
            .with_scene(|scene| scene.ssr.set_quality(quality))?;
        Ok(())
    }

    fn set_ssr_intensity(&self, intensity: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssr.set_intensity(intensity))?;
        Ok(())
    }

    fn set_ssr_max_distance(&self, max_distance: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssr.set_max_distance(max_distance))?;
        Ok(())
    }

    fn set_ssr_thickness(&self, thickness: f32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssr.set_thickness(thickness))?;
        Ok(())
    }

    fn set_ssr_max_steps(&self, max_steps: u32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssr.set_max_steps(max_steps))?;
        Ok(())
    }

    fn set_ssr_spatial_radius(&self, radius: u32) -> PyResult<()> {
        self.scene
            .with_scene(|scene| scene.ssr.set_spatial_radius(radius))?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // Tone Mapping
    // ----------------------------------------------------------------

    /// Convenience: set tone mapping mode (and optionally exposure).
    ///
    /// Supported modes: "linear", "neutral", "reinhard", "cineon", "aces", "agx"
    #[pyo3(signature = (mode, exposure=None, gamma=None))]
    fn set_tone_mapping(
        &self,
        mode: &str,
        exposure: Option<f32>,
        gamma: Option<f32>,
    ) -> PyResult<()> {
        let tm = match mode.to_lowercase().as_str() {
            "linear" => ToneMappingMode::Linear,
            "neutral" => ToneMappingMode::Neutral,
            "reinhard" => ToneMappingMode::Reinhard,
            "cineon" => ToneMappingMode::Cineon,
            "aces" | "aces_filmic" | "acesfilmic" => ToneMappingMode::ACESFilmic,
            "agx" => ToneMappingMode::AgX(AgxLook::None),
            "agx_punchy" => ToneMappingMode::AgX(AgxLook::Punchy),
            _ => {
                log::warn!("Unknown tone mapping mode '{mode}', using Neutral");
                ToneMappingMode::Neutral
            }
        };
        self.scene.with_scene(|scene| {
            scene.tone_mapping.mode = tm;
            scene.tone_mapping.set_exposure(exposure.unwrap_or(1.0));
            scene.tone_mapping.set_gamma(gamma.unwrap_or(1.0));
        })?;
        Ok(())
    }

    /// Set the tone mapping mode.
    ///
    /// Supported modes: "linear", "neutral", "reinhard", "cineon", "aces", "agx"
    fn set_tone_mapping_mode(&self, mode: &str) -> PyResult<()> {
        self.set_tone_mapping(mode, None, None)
    }

    // ----------------------------------------------------------------
    // Animation
    // ----------------------------------------------------------------

    /// Play a named animation clip on a node.
    fn play_animation(&self, node: &PyObject3D, name: &str) -> PyResult<()> {
        let handle = node.handle_for(self.scene)?;
        self.scene.with_scene(|scene| {
            scene.play_animation(handle, name);
        })
    }

    /// Play any available animation on a node (simple convenience).
    fn play_if_any_animation(&self, node: &PyObject3D) -> PyResult<()> {
        let handle = node.handle_for(self.scene)?;
        self.scene.with_scene(|scene| {
            scene.play_if_any_animation(handle);
        })
    }

    /// Alias: play any available animation.
    fn play_any_animation(&self, node: &PyObject3D) -> PyResult<()> {
        self.play_if_any_animation(node)
    }

    /// List animation clip names available on a node.
    fn list_animations(&self, node: &PyObject3D) -> PyResult<Vec<String>> {
        let handle = node.handle_for(self.scene)?;
        let result = self.scene.with_scene(|scene| {
            scene
                .animation_mixers
                .get(handle)
                .map(|m| m.list_animations())
                .unwrap_or_default()
        })?;
        Ok(result)
    }

    /// Get the animation mixer for a node (for advanced control).
    fn get_animation_mixer(&self, node: &PyObject3D) -> PyResult<Option<PyAnimationMixer>> {
        let handle = node.handle_for(self.scene)?;
        self.scene.with_scene(|scene| {
            scene
                .animation_mixers
                .get(handle)
                .map(|_| PyAnimationMixer::from_node(node.node))
        })
    }

    fn __repr__(&self) -> String {
        format!("Scene(handle={:?})", self.scene.handle)
    }
}

/// A node handle paired with the scene that issued it.
#[derive(Clone, Copy)]
pub(crate) struct NodeRef {
    pub(crate) scene: SceneRef,
    pub(crate) handle: NodeHandle,
}

impl NodeRef {
    pub(crate) fn with_scene<R>(self, f: impl FnOnce(&mut Scene) -> R) -> PyResult<R> {
        self.scene.with_scene(|scene| {
            self.validate(scene)?;
            Ok(f(scene))
        })?
    }

    pub(crate) fn validate(self, scene: &Scene) -> PyResult<()> {
        scene
            .node(self.handle)
            .map(|_| ())
            .ok_or_else(|| Self::unavailable("Object3D"))
    }

    pub(crate) fn unavailable(component: &str) -> PyErr {
        PyReferenceError::new_err(format!("{component} is no longer available"))
    }

    fn read<R>(self, f: impl FnOnce(&Node) -> R) -> PyResult<R> {
        self.scene.with_scene(|scene| {
            scene
                .node(self.handle)
                .map(f)
                .ok_or_else(|| Self::unavailable("Object3D"))
        })?
    }

    pub(crate) fn edit_transform<R>(
        self,
        scene: &mut Scene,
        edit: impl FnOnce(&mut Transform) -> R,
    ) -> PyResult<R> {
        scene
            .edit_node_transform(self.handle, edit)
            .ok_or_else(|| Self::unavailable("Object3D"))
    }
}

// ============================================================================
// PyObject3D — A node reference
// ============================================================================

/// A 3D object in the scene — references a scene node by handle.
///
/// Provides position, rotation, scale, look_at, and other common operations.
#[pyclass(name = "Object3D", from_py_object)]
#[derive(Clone)]
pub struct PyObject3D {
    pub(crate) node: NodeRef,
}

impl PyObject3D {
    pub(crate) fn from_handle(scene: SceneRef, handle: NodeHandle) -> Self {
        Self {
            node: NodeRef { scene, handle },
        }
    }

    pub(crate) fn handle_for(&self, scene: SceneRef) -> PyResult<NodeHandle> {
        if self.node.scene != scene {
            return Err(PyValueError::new_err(
                "Object3D belongs to a different scene",
            ));
        }
        scene.with_scene(|scene| self.node.validate(scene))??;
        Ok(self.node.handle)
    }

    fn edit_transform(&self, edit: impl FnOnce(&mut Transform)) -> PyResult<()> {
        self.node
            .scene
            .with_scene(|scene| self.node.edit_transform(scene, edit))?
    }
}

#[pymethods]
impl PyObject3D {
    // ----------------------------------------------------------------
    // Position
    // ----------------------------------------------------------------

    #[getter]
    fn get_position(&self) -> PyResult<[f32; 3]> {
        self.node.read(|n| n.transform.position.to_array())
    }

    #[setter]
    fn set_position(&self, pos: [f32; 3]) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.position = Vec3::new(pos[0], pos[1], pos[2]);
        })
    }

    // ----------------------------------------------------------------
    // Rotation (Euler angles in radians)
    // ----------------------------------------------------------------

    #[getter]
    fn get_rotation(&self) -> PyResult<[f32; 3]> {
        self.node.read(|node| {
            let (x, y, z) = node
                .transform
                .rotation
                .to_euler(myth_engine::math::EulerRot::XYZ);
            [x, y, z]
        })
    }

    #[setter]
    fn set_rotation(&self, rot: [f32; 3]) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.rotation =
                Quat::from_euler(myth_engine::math::EulerRot::XYZ, rot[0], rot[1], rot[2]);
        })
    }

    // ----------------------------------------------------------------
    // Scale
    // ----------------------------------------------------------------

    #[getter]
    fn get_scale(&self) -> PyResult<[f32; 3]> {
        self.node.read(|n| n.transform.scale.to_array())
    }

    #[setter]
    fn set_scale(&self, s: [f32; 3]) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.scale = Vec3::new(s[0], s[1], s[2]);
        })
    }

    // ----------------------------------------------------------------
    // Rotation convenience (Euler degrees)
    // ----------------------------------------------------------------

    /// Get rotation as Euler angles in degrees [x, y, z].
    #[getter]
    fn get_rotation_euler(&self) -> PyResult<[f32; 3]> {
        let r = self.get_rotation()?;
        Ok([r[0].to_degrees(), r[1].to_degrees(), r[2].to_degrees()])
    }

    /// Set rotation from Euler angles in degrees [x, y, z].
    #[setter]
    fn set_rotation_euler(&self, deg: [f32; 3]) -> PyResult<()> {
        self.set_rotation([
            deg[0].to_radians(),
            deg[1].to_radians(),
            deg[2].to_radians(),
        ])?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // Incremental rotation helpers
    // ----------------------------------------------------------------

    /// Rotate around the local X axis by `angle` radians.
    fn rotate_x(&self, angle: f32) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.rotation *= Quat::from_rotation_x(angle);
        })
    }

    /// Rotate around the local Y axis by `angle` radians.
    fn rotate_y(&self, angle: f32) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.rotation *= Quat::from_rotation_y(angle);
        })
    }

    /// Rotate around the local Z axis by `angle` radians.
    fn rotate_z(&self, angle: f32) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.rotation *= Quat::from_rotation_z(angle);
        })
    }

    /// Rotate around the **world** X axis by `angle` radians.
    fn rotate_world_x(&self, angle: f32) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.rotation = Quat::from_rotation_x(angle) * transform.rotation;
        })
    }

    /// Rotate around the **world** Y axis by `angle` radians.
    fn rotate_world_y(&self, angle: f32) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.rotation = Quat::from_rotation_y(angle) * transform.rotation;
        })
    }

    /// Rotate around the **world** Z axis by `angle` radians.
    fn rotate_world_z(&self, angle: f32) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.rotation = Quat::from_rotation_z(angle) * transform.rotation;
        })
    }

    // ----------------------------------------------------------------
    // Uniform Scale Helper
    // ----------------------------------------------------------------

    /// Set uniform scale (single float).
    fn set_uniform_scale(&self, s: f32) -> PyResult<()> {
        self.edit_transform(|transform| {
            transform.scale = Vec3::splat(s);
        })
    }

    // ----------------------------------------------------------------
    // Visibility
    // ----------------------------------------------------------------

    #[getter]
    fn get_visible(&self) -> PyResult<bool> {
        self.node.read(|node| node.visible)
    }

    #[setter]
    fn set_visible(&self, v: bool) -> PyResult<()> {
        self.node.scene.with_scene(|scene| {
            let node = scene
                .node_mut(self.node.handle)
                .ok_or_else(|| NodeRef::unavailable("Object3D"))?;
            node.visible = v;
            Ok(())
        })?
    }

    // ----------------------------------------------------------------
    // Cast / Receive Shadows
    // ----------------------------------------------------------------

    #[getter]
    fn get_cast_shadows(&self) -> PyResult<bool> {
        let result = self.node.with_scene(|scene| {
            scene
                .meshes
                .get(self.node.handle)
                .is_some_and(|m| m.cast_shadows)
        })?;
        Ok(result)
    }

    #[setter]
    fn set_cast_shadows(&self, val: bool) -> PyResult<()> {
        self.node.with_scene(|scene| {
            if let Some(mesh) = scene.meshes.get_mut(self.node.handle) {
                mesh.cast_shadows = val;
            }
        })?;
        Ok(())
    }

    #[getter]
    fn get_receive_shadows(&self) -> PyResult<bool> {
        let result = self.node.with_scene(|scene| {
            scene
                .meshes
                .get(self.node.handle)
                .is_some_and(|m| m.receive_shadows)
        })?;
        Ok(result)
    }

    #[setter]
    fn set_receive_shadows(&self, val: bool) -> PyResult<()> {
        self.node.with_scene(|scene| {
            if let Some(mesh) = scene.meshes.get_mut(self.node.handle) {
                mesh.receive_shadows = val;
            }
        })?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // Look At
    // ----------------------------------------------------------------

    /// Rotate this node to look at a world-space target position.
    fn look_at(&self, target: [f32; 3]) -> PyResult<()> {
        self.edit_transform(|transform| {
            let pos = transform.position;
            let tgt = Vec3::new(target[0], target[1], target[2]);
            let dir = (tgt - pos).normalize_or_zero();
            if dir.length_squared() > 0.0 {
                transform.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, dir);
            }
        })
    }

    // ----------------------------------------------------------------
    // Name
    // ----------------------------------------------------------------

    #[getter]
    fn get_name(&self) -> PyResult<Option<String>> {
        let result = self
            .node
            .with_scene(|scene| scene.name(self.node.handle).map(String::from))?;
        Ok(result)
    }

    #[setter]
    fn set_name(&self, name: &str) -> PyResult<()> {
        self.node.with_scene(|scene| {
            scene.set_name(self.node.handle, name);
        })?;
        Ok(())
    }

    // ----------------------------------------------------------------
    // Component Proxies
    // ----------------------------------------------------------------

    /// Access the light component on this node, if any.
    ///
    /// Returns a typed proxy (`DirectionalLightComponent`,
    /// `PointLightComponent`, `SpotLightComponent`, or `RectAreaLightComponent`) depending on the
    /// light kind, or `None` if this node has no light.
    #[getter]
    fn get_light(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        get_light_component(py, self.node)
    }

    /// Access the camera component on this node, if any.
    ///
    /// Returns a typed proxy (`PerspectiveCameraComponent` or
    /// `OrthographicCameraComponent`) depending on the projection type,
    /// or `None` if this node has no camera.
    #[getter]
    fn get_camera(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        get_camera_component(py, self.node)
    }

    /// Access the mesh component on this node, if any.
    ///
    /// Returns a `MeshComponent` proxy, or `None` if this node has no mesh.
    #[getter]
    fn get_mesh(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        get_mesh_component(py, self.node)
    }

    fn __repr__(&self) -> PyResult<String> {
        let name = self.node.with_scene(|scene| {
            scene
                .name(self.node.handle)
                .map(String::from)
                .unwrap_or_else(|| format!("{:?}", self.node.handle))
        })?;
        Ok(format!("Object3D(name='{name}')"))
    }
}

// ============================================================================
// PyFrameState — Read-only frame timing information
// ============================================================================

/// Per-frame state information (delta_time, elapsed, dimensions).
#[pyclass(name = "FrameState")]
pub struct PyFrameState {
    /// Time elapsed since last frame (seconds).
    #[pyo3(get)]
    pub delta_time: f32,

    /// Total time since application start (seconds).
    #[pyo3(get)]
    pub elapsed: f32,

    /// Total frame count since start.
    #[pyo3(get)]
    pub frame_count: u64,
}

impl PyFrameState {
    pub fn new(elapsed: f32, dt: f32, frame_count: u64) -> Self {
        Self {
            delta_time: dt,
            elapsed,
            frame_count,
        }
    }
}

#[pymethods]
impl PyFrameState {
    /// Alias for `delta_time`.
    #[getter]
    fn get_dt(&self) -> f32 {
        self.delta_time
    }

    /// Alias for `elapsed`.
    #[getter]
    fn get_time(&self) -> f32 {
        self.elapsed
    }

    fn __repr__(&self) -> String {
        format!(
            "FrameState(dt={:.4}, elapsed={:.2}, frame={})",
            self.delta_time, self.elapsed, self.frame_count
        )
    }
}

// ============================================================================
// MeshComponent — live proxy for mesh data on a scene node
// ============================================================================

/// Runtime proxy for a mesh component attached to a scene node.
///
/// Obtained via ``node.mesh``. Allows reading/writing per-instance mesh
/// properties such as shadow flags and render order.
#[pyclass(name = "MeshComponent")]
pub struct PyMeshComponent {
    node: NodeRef,
}

impl PyMeshComponent {
    fn read<R>(&self, f: impl FnOnce(&Mesh) -> R) -> PyResult<R> {
        self.node.with_scene(|scene| {
            scene
                .mesh(self.node.handle)
                .map(f)
                .ok_or_else(|| NodeRef::unavailable("MeshComponent"))
        })?
    }

    fn edit<R>(&self, f: impl FnOnce(&mut Mesh) -> R) -> PyResult<R> {
        self.node.with_scene(|scene| {
            scene
                .mesh_mut(self.node.handle)
                .map(f)
                .ok_or_else(|| NodeRef::unavailable("MeshComponent"))
        })?
    }
}

#[pymethods]
impl PyMeshComponent {
    #[getter]
    fn get_visible(&self) -> PyResult<bool> {
        self.read(|mesh| mesh.visible)
    }

    #[setter]
    fn set_visible(&self, val: bool) -> PyResult<()> {
        self.edit(|mesh| mesh.visible = val)
    }

    #[getter]
    fn get_cast_shadows(&self) -> PyResult<bool> {
        self.read(|mesh| mesh.cast_shadows)
    }

    #[setter]
    fn set_cast_shadows(&self, val: bool) -> PyResult<()> {
        self.edit(|mesh| mesh.cast_shadows = val)
    }

    #[getter]
    fn get_receive_shadows(&self) -> PyResult<bool> {
        self.read(|mesh| mesh.receive_shadows)
    }

    #[setter]
    fn set_receive_shadows(&self, val: bool) -> PyResult<()> {
        self.edit(|mesh| mesh.receive_shadows = val)
    }

    #[getter]
    fn get_render_order(&self) -> PyResult<i32> {
        self.read(|mesh| mesh.render_order)
    }

    #[setter]
    fn set_render_order(&self, val: i32) -> PyResult<()> {
        self.edit(|mesh| mesh.render_order = val)
    }

    #[setter]
    fn set_morph_target_influences(&self, influences: Vec<f32>) -> PyResult<()> {
        self.node.with_scene(|scene| {
            let mesh = scene
                .mesh_mut(self.node.handle)
                .ok_or_else(|| NodeRef::unavailable("MeshComponent"))?;
            mesh.set_morph_target_influences(&influences);
            scene.set_morph_weights(self.node.handle, influences);
            Ok(())
        })?
    }

    #[getter]
    fn get_morph_target_influences(&self) -> PyResult<Vec<f32>> {
        self.node.with_scene(|scene| {
            let mesh = scene
                .mesh(self.node.handle)
                .ok_or_else(|| NodeRef::unavailable("MeshComponent"))?;
            Ok(scene
                .morph_weights(self.node.handle)
                .unwrap_or_else(|| mesh.morph_target_influences())
                .to_vec())
        })?
    }

    fn __repr__(&self) -> String {
        format!("MeshComponent(handle={:?})", self.node.handle)
    }
}

/// Return a `MeshComponent` proxy if the node has a mesh, else `None`.
fn get_mesh_component(py: Python<'_>, node: NodeRef) -> PyResult<Option<Py<PyAny>>> {
    if node.with_scene(|scene| scene.mesh(node.handle).is_some())? {
        Ok(Some(
            PyMeshComponent { node }
                .into_pyobject(py)?
                .into_any()
                .unbind(),
        ))
    } else {
        Ok(None)
    }
}
