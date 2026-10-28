//! Render View Abstraction
//!
//! Defines [`RenderView`], a unified abstraction for any rendering viewpoint.
//!
//! # "Everything is a View" Architecture
//!
//! All rendering tasks are expressed as `RenderView` instances:
//!
//! - **Main Camera**: 1 view
//! - **Spot Light Shadow**: 1 view
//! - **Directional Light (CSM)**: N views (one per cascade)
//! - **Point Light (future)**: 6 views (one per cubemap face)
//!
//! This enables unified culling: each view carries a frustum, and the
//! cull pass tests every renderable against every view's frustum.
//!
//! # Data Flow
//!
//! ```text
//! CPU draw-intent collection
//!     ├── build main camera RenderView
//!     ├── build shadow RenderViews (via shadow_utils)
//!     └── per-view frustum culling → RenderLists
//!
//! ShadowPass::prepare()
//!     └── read active_views → upload VP matrices to GPU
//!
//! ShadowPass::run()
//!     └── iterate shadow views → draw per-view commands
//! ```

use std::borrow::Cow;

use glam::{Mat4, Vec3};

use myth_scene::camera::Frustum;

/// Identifies what a [`RenderView`] is rendering for.
///
/// Used as a key to index per-view command queues in [`RenderLists`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewTarget {
    /// The main camera view.
    MainCamera,
    /// A shadow map view for a specific light and layer.
    ///
    /// - For directional lights (CSM): `layer_index` = cascade index (0..N).
    /// - For spot lights: `layer_index` = 0.
    /// - For point lights (future): `layer_index` = cubemap face (0..5).
    ShadowLight { light_id: u64, layer_index: u32 },
}

/// Decomposed raster-camera facts for a projected view.
///
/// Gaussian covariance projection cannot recover the view matrix, projection
/// matrix, or eye position from a combined VP matrix without losing the exact
/// projection contract. Shadow views therefore retain these facts explicitly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterProjectionView {
    /// World-to-view transform.
    pub view: Mat4,
    /// View-to-clip transform.
    pub projection: Mat4,
    /// Projection origin in world space.
    pub eye: Vec3,
    /// Authored projection extent in pixels.
    ///
    /// A shadow array can allocate every layer at the family's maximum
    /// resolution. Raster work that targets that array must use the family
    /// attachment extent retained by `ShadowSnapshot`, while this value records
    /// the resolution used to construct/snap the individual view projection.
    pub viewport_size: (u32, u32),
    /// `true` for conventional near=0/far=1 depth, `false` for reverse-Z.
    pub standard_z: bool,
}

impl RasterProjectionView {
    #[inline]
    #[must_use]
    pub fn view_projection(self) -> Mat4 {
        self.projection * self.view
    }
}

/// A unified rendering viewpoint.
///
/// Contains all data needed for CPU-side culling and GPU-side rendering
/// from a single viewpoint.
pub struct RenderView {
    /// Identifies this view's purpose (main camera, shadow cascade, etc.).
    pub target: ViewTarget,

    /// Debug class name. Exact light/layer identity lives in [`ViewTarget`].
    pub name: Cow<'static, str>,

    /// View-Projection matrix, uploaded to the GPU for vertex transformation.
    pub view_projection: Mat4,

    /// Frustum extracted from `view_projection`, used for CPU frustum culling.
    pub frustum: Frustum,

    /// Size of the render target for this view (width, height).
    ///
    /// For shadow atlas: the region within the atlas.
    /// For shadow array: typically `(map_size, map_size)`.
    pub viewport_size: (u32, u32),

    /// For CSM cascades: the far split distance in view space.
    /// `None` for non-CSM views.
    pub csm_split: Option<f32>,

    /// Index into the GPU light storage buffer.
    /// Only meaningful for shadow views.
    pub light_buffer_index: usize,

    /// Exact decomposed projection facts when this view is used for raster
    /// projection outside the ordinary mesh vertex path. Main-camera Gaussian
    /// planning already owns a [`myth_scene::camera::RenderCamera`]. Engine-built
    /// main and shadow views retain it so view-dependent material coverage can
    /// use the main camera consistently while rasterizing a light's depth map.
    pub raster_projection: Option<RasterProjectionView>,
}

impl RenderView {
    /// Create a new render view with the given parameters.
    ///
    /// The frustum is automatically extracted from `view_projection`.
    #[must_use]
    pub fn new_main_camera(vp: Mat4, frustum: Frustum, size: (u32, u32)) -> Self {
        Self {
            target: ViewTarget::MainCamera,
            name: Cow::Borrowed("MainCamera"),
            view_projection: vp,
            frustum,
            viewport_size: size,
            csm_split: None,
            light_buffer_index: 0,
            raster_projection: None,
        }
    }

    /// Create a shadow view from pre-computed view-projection matrix and frustum.
    #[must_use]
    pub fn new_shadow(
        light_id: u64,
        layer_index: u32,
        light_buffer_index: usize,
        name: impl Into<Cow<'static, str>>,
        vp: Mat4,
        frustum: Frustum,
        size: (u32, u32),
        csm_split: Option<f32>,
    ) -> Self {
        Self {
            target: ViewTarget::ShadowLight {
                light_id,
                layer_index,
            },
            name: name.into(),
            view_projection: vp,
            frustum,
            viewport_size: size,
            csm_split,
            light_buffer_index,
            raster_projection: None,
        }
    }

    /// Attach the exact decomposed projection used to build this view.
    ///
    /// The combined VP must match the existing view because mesh and Gaussian
    /// shadow casters share one culling/raster contract.
    #[must_use]
    pub fn with_raster_projection(mut self, projection: RasterProjectionView) -> Self {
        debug_assert!(
            projection
                .view_projection()
                .abs_diff_eq(self.view_projection, 1.0e-4),
            "decomposed raster projection drifted from RenderView VP"
        );
        debug_assert_eq!(projection.viewport_size, self.viewport_size);
        self.raster_projection = Some(projection);
        self
    }

    /// Returns `true` if this is a shadow view.
    #[inline]
    #[must_use]
    pub fn is_shadow(&self) -> bool {
        matches!(self.target, ViewTarget::ShadowLight { .. })
    }
}
