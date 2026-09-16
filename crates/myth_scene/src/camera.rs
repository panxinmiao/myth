use glam::{Affine3A, Mat4, Vec2, Vec3, Vec3A, Vec4};
use std::borrow::Cow;
use uuid::Uuid;

use myth_resources::{AntiAliasingMode, BoundingBox, Ray3};

mod view;
pub use view::{CameraProjectionFit, CameraSample, CameraViewSettings, CameraViewState};

// ─── Debug View Types (compile-time gated) ──────────────────────────────

/// Semantic identifier for the debug visualisation mode.
///
/// Modes 1–9 are **post-process** overlays (read transient screen-space
/// textures). Modes 10–12 are **material attribute** visualisations
/// (short-circuit the PBR lighting via shader defines).
#[cfg(feature = "debug_view")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum DebugViewMode {
    #[default]
    None = 0,
    // Post-process modes (read transient textures)
    SSAO = 1,
    Normal = 2,
    Velocity = 3,
    Depth = 4,
    ClusterHeatmap = 5,
    SsgiRaw = 6,
    SsgiDenoised = 7,
    SsrRaw = 8,
    SsrResolved = 9,
    SsrTraceDiagnostic = 13,
    SsrTraceState = 14,
    // Material attribute modes (shader override)
    Albedo = 10,
    Roughness = 11,
    Metalness = 12,
}

#[cfg(feature = "debug_view")]
impl DebugViewMode {
    /// Display label for UI combo boxes.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "Final Image",
            Self::SSAO => "SSAO",
            Self::Normal => "Scene Normal",
            Self::Velocity => "Velocity Buffer",
            Self::Depth => "Scene Depth",
            Self::ClusterHeatmap => "Cluster Heatmap",
            Self::SsgiRaw => "SSGI Raw Indirect",
            Self::SsgiDenoised => "SSGI Denoised Indirect",
            Self::SsrRaw => "SSR Raw Reflection",
            Self::SsrResolved => "SSR Resolved Reflection",
            Self::SsrTraceDiagnostic => "SSR Trace Consistency Diagnostic",
            Self::SsrTraceState => "SSR Trace State Diagnostic",
            Self::Albedo => "Albedo (Material)",
            Self::Roughness => "Roughness (Material)",
            Self::Metalness => "Metalness (Material)",
        }
    }

    /// Returns `true` for modes that use the post-process debug overlay pass.
    #[inline]
    #[must_use]
    pub const fn is_post_process(self) -> bool {
        matches!(
            self,
            Self::SSAO
                | Self::Normal
                | Self::Velocity
                | Self::Depth
                | Self::ClusterHeatmap
                | Self::SsgiRaw
                | Self::SsgiDenoised
                | Self::SsrRaw
                | Self::SsrResolved
                | Self::SsrTraceDiagnostic
                | Self::SsrTraceState
        )
    }

    /// WGSL `view_mode` value for post-process debug overlays.
    #[inline]
    #[must_use]
    pub const fn post_process_view_mode(self) -> Option<u32> {
        match self {
            Self::SSAO => Some(1),
            Self::Normal => Some(2),
            Self::Velocity => Some(3),
            Self::Depth => Some(4),
            Self::ClusterHeatmap => Some(5),
            Self::SsgiRaw => Some(6),
            Self::SsgiDenoised => Some(7),
            Self::SsrRaw => Some(8),
            Self::SsrResolved => Some(9),
            Self::SsrTraceDiagnostic => Some(10),
            Self::SsrTraceState => Some(11),
            _ => None,
        }
    }

    /// Returns `true` for modes that use shader-override (material attribute) visualisation.
    #[inline]
    #[must_use]
    pub const fn is_material_override(self) -> bool {
        matches!(self, Self::Albedo | Self::Roughness | Self::Metalness)
    }

    /// All available modes for UI enumeration.
    pub const ALL: &'static [DebugViewMode] = &[
        Self::None,
        Self::SSAO,
        Self::Normal,
        Self::Velocity,
        Self::Depth,
        Self::ClusterHeatmap,
        Self::SsgiRaw,
        Self::SsgiDenoised,
        Self::SsrRaw,
        Self::SsrResolved,
        Self::SsrTraceDiagnostic,
        Self::SsrTraceState,
        Self::Albedo,
        Self::Roughness,
        Self::Metalness,
    ];
}

/// Per-camera debug visualisation settings.
///
/// Mounted on [`Camera`] so that each camera can independently select a
/// debug view mode.  The renderer reads this during the extract phase and
/// either injects a post-process overlay or activates shader defines for
/// material attribute visualisation. A persistent renderer-wide override, when
/// configured, supersedes only `mode` on the copied render snapshot; clearing
/// that override restores per-camera authority without mutating this value.
/// Post-process overlays require the high-fidelity render path, while material
/// attribute modes remain path-independent.
#[cfg(feature = "debug_view")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebugViewSettings {
    pub mode: DebugViewMode,
    /// Scale factor for amplifying small values (e.g. velocity vectors).
    pub custom_scale: f32,
}

#[cfg(feature = "debug_view")]
impl Default for DebugViewSettings {
    fn default() -> Self {
        Self {
            mode: DebugViewMode::None,
            custom_scale: 100.0,
        }
    }
}

/// Generates a value from the Halton low-discrepancy sequence.
///
/// Used to produce sub-pixel jitter offsets for TAA.  The sequence
/// distributes samples more evenly than simple random noise, reducing
/// visible patterns across frames.
#[inline]
#[must_use]
pub fn halton(index: u32, base: u32) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        r += f * (current % base) as f32;
        current /= base;
    }
    r
}

/// Pure stack-based render camera snapshot (POD).
///
/// Resolved by [`CameraViewState`] (or the legacy [`Camera`] extraction API)
/// for one rendering attempt and consumed by the renderer.
/// Contains both the (potentially jittered) matrices for rasterization and
/// the unjittered projection needed for UI / raycasting.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RenderCamera {
    /// Effective identity used to partition rendering history.
    ///
    /// Legacy camera extraction uses the camera source UUID. A persistent
    /// rendering view replaces it with that view's identity through
    /// [`Self::with_view_identity`], allowing one source to serve several views.
    pub camera_id: u128,
    pub view_matrix: Mat4,
    /// Projection matrix — may contain TAA sub-pixel jitter.
    pub projection_matrix: Mat4,
    /// View-projection matrix — may contain TAA sub-pixel jitter.
    pub view_projection_matrix: Mat4,
    /// Clean projection without jitter.  Use for UI overlay, picking, etc.
    pub unjittered_projection: Mat4,
    /// World-space camera position (for lighting calculations).
    pub position: Vec3A,
    /// Frustum planes (for culling).
    pub frustum: Frustum,
    /// Current-frame TAA jitter in NDC space.
    pub jitter: Vec2,
    /// Single-frame history rejection hint for temporal effects.
    pub camera_cut: u32,
    pub near: f32,
    pub far: f32,

    /// Anti-aliasing mode (MSAA sample count, TAA feedback weight, etc.).
    pub aa_mode: AntiAliasingMode,

    /// Per-camera debug view settings (compile-time gated).
    #[cfg(feature = "debug_view")]
    pub debug_view: DebugViewSettings,
}

#[derive(Debug, Clone)]
pub struct Camera {
    uuid: Uuid,
    pub name: Cow<'static, str>,

    // === Projection Properties ===
    projection_type: ProjectionType,
    fov: f32,
    aspect: f32,
    near: f32,
    far: f32,
    ortho_size: f32,

    // === Anti-Aliasing ===
    /// Per-camera anti-aliasing mode carrying its own payload.
    pub aa_mode: AntiAliasingMode,

    // === Debug View (compile-time gated) ===
    #[cfg(feature = "debug_view")]
    pub debug_view: DebugViewSettings,

    // === TAA temporal state ===
    frame_index: u32,
    viewport_size: Vec2,

    // Cached matrices (read-only for renderer)
    pub(crate) world_matrix: Affine3A,
    pub(crate) view_matrix: Mat4,
    pub(crate) unjittered_projection: Mat4,
    /// Final projection matrix fed to the pipeline (may include TAA jitter).
    pub(crate) projection_matrix: Mat4,
    pub(crate) view_projection_matrix: Mat4,
    pub(crate) frustum: Frustum,
    pub(crate) jitter: Vec2,
    view_state_initialized: bool,
    next_view_update_is_continuous: bool,
    pending_camera_cut: bool,
    // Unlike the legacy pending bit, this is never consumed by a renderer.
    cut_epoch: u64,
}

const CAMERA_CUT_POSITION_THRESHOLD_SQ: f32 = 4.0;
const CAMERA_CUT_FORWARD_DOT_THRESHOLD: f32 = 0.8;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ProjectionType {
    Perspective,
    Orthographic,
}

impl Camera {
    /// Returns the unique identifier for this camera.
    #[inline]
    #[must_use]
    pub fn uuid(&self) -> Uuid {
        self.uuid
    }

    // ========================================================================
    // Projection property getters
    // ========================================================================

    /// Returns the projection type (perspective or orthographic).
    #[inline]
    #[must_use]
    pub fn projection_type(&self) -> ProjectionType {
        self.projection_type
    }

    /// Returns the field of view in radians (perspective only).
    #[inline]
    #[must_use]
    pub fn fov(&self) -> f32 {
        self.fov
    }

    /// Returns the aspect ratio (width / height).
    #[inline]
    #[must_use]
    pub fn aspect(&self) -> f32 {
        self.aspect
    }

    /// Returns the near clipping plane distance.
    #[inline]
    #[must_use]
    pub fn near(&self) -> f32 {
        self.near
    }

    /// Returns the far clipping plane distance.
    #[inline]
    #[must_use]
    pub fn far(&self) -> f32 {
        self.far
    }

    /// Returns the orthographic size (half-height).
    #[inline]
    #[must_use]
    pub fn ortho_size(&self) -> f32 {
        self.ortho_size
    }

    // ========================================================================
    // Projection property setters (auto-update projection matrix)
    // ========================================================================

    /// Sets the projection type and updates the projection matrix.
    pub fn set_projection_type(&mut self, projection_type: ProjectionType) {
        self.projection_type = projection_type;
        self.mark_camera_cut();
        self.update_projection_matrix();
    }

    /// Sets the field of view in radians and updates the projection matrix.
    pub fn set_fov(&mut self, fov: f32) {
        self.fov = fov;
        self.mark_camera_cut();
        self.update_projection_matrix();
    }

    /// Sets the field of view in degrees and updates the projection matrix.
    pub fn set_fov_degrees(&mut self, fov_degrees: f32) {
        self.fov = fov_degrees.to_radians();
        self.update_projection_matrix();
    }

    /// Animates the field of view in degrees without marking a camera cut.
    ///
    /// This preserves temporal history for a continuous camera trajectory.
    /// Call [`Self::mark_camera_cut`] separately when the change is
    /// discontinuous.
    pub fn set_fov_degrees_continuous(&mut self, fov_degrees: f32) {
        self.fov = fov_degrees.to_radians();
        self.update_projection_matrix();
    }

    /// Sets the aspect ratio and updates the projection matrix.
    pub fn set_aspect(&mut self, aspect: f32) {
        self.aspect = aspect;
        self.mark_camera_cut();
        self.update_projection_matrix();
    }

    /// Sets the near clipping plane and updates the projection matrix.
    pub fn set_near(&mut self, near: f32) {
        self.near = near;
        self.mark_camera_cut();
        self.update_projection_matrix();
    }

    /// Sets the far clipping plane and updates the projection matrix.
    pub fn set_far(&mut self, far: f32) {
        self.far = far;
        self.mark_camera_cut();
        self.update_projection_matrix();
    }

    /// Sets the orthographic size and updates the projection matrix.
    pub fn set_ortho_size(&mut self, ortho_size: f32) {
        self.ortho_size = ortho_size;
        self.mark_camera_cut();
        self.update_projection_matrix();
    }

    /// Animates the orthographic half-height without marking a camera cut.
    ///
    /// This is the orthographic counterpart to
    /// [`Self::set_fov_degrees_continuous`]. Call [`Self::mark_camera_cut`]
    /// separately when the change is discontinuous.
    pub fn set_ortho_size_continuous(&mut self, ortho_size: f32) {
        self.ortho_size = ortho_size;
        self.update_projection_matrix();
    }

    #[must_use]
    pub fn new_perspective(fov_degrees: f32, aspect: f32, near: f32) -> Self {
        let mut cam = Self {
            uuid: Uuid::new_v4(),
            name: Cow::Owned("Camera".to_string()),
            projection_type: ProjectionType::Perspective,
            fov: fov_degrees.to_radians(),
            aspect,
            near,
            far: f32::INFINITY,
            ortho_size: 10.0,

            aa_mode: AntiAliasingMode::default(),
            #[cfg(feature = "debug_view")]
            debug_view: DebugViewSettings::default(),
            frame_index: 0,
            viewport_size: Vec2::new(1.0, 1.0),

            world_matrix: Affine3A::IDENTITY,
            unjittered_projection: Mat4::IDENTITY,
            projection_matrix: Mat4::IDENTITY,
            view_matrix: Mat4::IDENTITY,
            view_projection_matrix: Mat4::IDENTITY,
            frustum: Frustum::default(),
            jitter: Vec2::ZERO,
            view_state_initialized: false,
            next_view_update_is_continuous: false,
            pending_camera_cut: false,
            cut_epoch: 0,
        };

        cam.update_projection_matrix();
        cam
    }

    #[must_use]
    pub fn new_orthographic(ortho_size: f32, aspect: f32, near: f32, far: f32) -> Self {
        let mut cam = Self {
            uuid: Uuid::new_v4(),
            name: Cow::Owned("Camera".to_string()),
            projection_type: ProjectionType::Orthographic,
            fov: std::f32::consts::FRAC_PI_3,
            aspect,
            near,
            far,
            ortho_size,

            aa_mode: AntiAliasingMode::default(),
            #[cfg(feature = "debug_view")]
            debug_view: DebugViewSettings::default(),
            frame_index: 0,
            viewport_size: Vec2::new(1.0, 1.0),

            world_matrix: Affine3A::IDENTITY,
            unjittered_projection: Mat4::IDENTITY,
            projection_matrix: Mat4::IDENTITY,
            view_matrix: Mat4::IDENTITY,
            view_projection_matrix: Mat4::IDENTITY,
            frustum: Frustum::default(),
            jitter: Vec2::ZERO,
            view_state_initialized: false,
            next_view_update_is_continuous: false,
            pending_camera_cut: false,
            cut_epoch: 0,
        };

        cam.update_projection_matrix();
        cam
    }

    // ========================================================================
    // Anti-Aliasing helpers
    // ========================================================================

    /// Sets the viewport dimensions.  TAA needs the true pixel resolution to
    /// convert Halton offsets into precise NDC-space sub-pixel jitter.
    pub fn set_viewport_size(&mut self, width: f32, height: f32) {
        self.viewport_size = Vec2::new(width.max(1.0), height.max(1.0));
        self.mark_camera_cut();
        self.set_aspect(width / height.max(1.0));
    }

    pub fn mark_camera_cut(&mut self) {
        self.pending_camera_cut = true;
        self.cut_epoch = self
            .cut_epoch
            .checked_add(1)
            .expect("camera cut epoch overflow");
    }

    /// Treats the next world-pose update as part of a continuous trajectory.
    ///
    /// The camera normally detects large translations and rotations as cuts
    /// so temporal render state cannot smear across a teleport. Animation
    /// systems that deliberately sample a continuous path may call this once
    /// before the corresponding [`Self::update_view_projection`] update. The
    /// exemption is consumed by that update and never clears an explicit cut
    /// already requested through [`Self::mark_camera_cut`].
    pub fn mark_next_view_update_continuous(&mut self) {
        self.next_view_update_is_continuous = true;
    }

    /// Returns `true` when the current AA mode is TAA.
    #[inline]
    #[must_use]
    pub fn is_taa_enabled(&self) -> bool {
        self.aa_mode.is_taa()
    }

    /// Returns the MSAA sample count implied by the current AA mode.
    #[inline]
    #[must_use]
    pub fn msaa_samples(&self) -> u32 {
        self.aa_mode.msaa_sample_count()
    }

    /// Replaces the current anti-aliasing mode.
    ///
    /// When switching away from TAA the jitter is cleared and the
    /// projection matrix reverts to the clean (unjittered) version.
    pub fn set_aa_mode(&mut self, mode: AntiAliasingMode) {
        let was_taa = self.aa_mode.is_taa();
        let is_taa = mode.is_taa();
        self.aa_mode = mode;
        self.mark_camera_cut();

        if was_taa && !is_taa {
            self.frame_index = 0;
            self.update_projection_matrix();
        } else if !was_taa && is_taa {
            self.update_projection_matrix();
        }
    }

    /// Advances the TAA frame counter.  **Must** be called once per frame
    /// before rendering so the Halton jitter sequence progresses.
    pub fn step_frame(&mut self) {
        if self.aa_mode.is_taa() {
            self.frame_index = (self.frame_index + 1) % 16;
            self.update_projection_matrix();
        }
    }

    // ========================================================================
    // Matrix update core
    // ========================================================================

    pub fn update_projection_matrix(&mut self) {
        // 1. Compute the clean (unjittered) projection.
        self.unjittered_projection = match self.projection_type {
            ProjectionType::Perspective => {
                Mat4::perspective_infinite_reverse_rh(self.fov, self.aspect, self.near)
            }
            ProjectionType::Orthographic => {
                let w = self.ortho_size * self.aspect;
                let h = self.ortho_size;
                Mat4::orthographic_rh(-w, w, -h, h, self.far, self.near)
            }
        };

        // 2. Apply sub-pixel jitter when TAA is active.
        if self.aa_mode.is_taa() {
            let jitter_x = halton(self.frame_index + 1, 2) - 0.5;
            let jitter_y = halton(self.frame_index + 1, 3) - 0.5;

            self.jitter = Vec2::new(
                jitter_x * 2.0 / self.viewport_size.x,
                jitter_y * 2.0 / self.viewport_size.y,
            );

            let mut jittered = self.unjittered_projection;
            match self.projection_type {
                ProjectionType::Perspective => {
                    // For perspective projection, we apply jitter by modifying the projection center.
                    // Reverse-Z projection maps NDC z=1 to the near plane.
                    jittered.z_axis.x -= self.jitter.x;
                    jittered.z_axis.y -= self.jitter.y;
                }
                ProjectionType::Orthographic => {
                    jittered.w_axis.x += self.jitter.x;
                    jittered.w_axis.y += self.jitter.y;
                }
            }
            self.projection_matrix = jittered;
        } else {
            self.jitter = Vec2::ZERO;
            self.projection_matrix = self.unjittered_projection;
        }

        // 3. Recompute VP and frustum.
        self.view_projection_matrix = self.projection_matrix * self.view_matrix;
        self.frustum = Frustum::from_matrix(self.view_projection_matrix);
    }

    pub fn update_view_projection(&mut self, world_transform: &Affine3A) {
        let continuous = std::mem::take(&mut self.next_view_update_is_continuous);
        if self.view_state_initialized && !continuous {
            let prev_world = Mat4::from(self.world_matrix);
            let curr_world = Mat4::from(*world_transform);
            let position_delta_sq =
                (world_transform.translation - self.world_matrix.translation).length_squared();
            let prev_forward = (-prev_world.z_axis.truncate()).normalize_or_zero();
            let curr_forward = (-curr_world.z_axis.truncate()).normalize_or_zero();
            let forward_dot = prev_forward.dot(curr_forward);

            if position_delta_sq > CAMERA_CUT_POSITION_THRESHOLD_SQ
                || forward_dot < CAMERA_CUT_FORWARD_DOT_THRESHOLD
            {
                self.mark_camera_cut();
            }
        }

        self.world_matrix = *world_transform;
        self.view_state_initialized = true;

        // 1. View Matrix = World Inverse
        self.view_matrix = Mat4::from(*world_transform).inverse();

        // 2. VP
        self.view_projection_matrix = self.projection_matrix * self.view_matrix;

        // 3. Frustum
        self.frustum = Frustum::from_matrix(self.view_projection_matrix);
    }

    /// Returns the cached clean (non-TAA-jittered) view-projection matrix used
    /// by the most recent camera transform update.
    ///
    /// Unlike [`Self::extract_render_camera`], this read-only snapshot does
    /// not consume the pending camera-cut bit.  Input systems may therefore
    /// project native overlays against the visible/cached frame before the
    /// next transform-system flush.
    #[inline]
    #[must_use]
    pub fn unjittered_view_projection_matrix(&self) -> Mat4 {
        self.unjittered_projection * self.view_matrix
    }

    /// Computes a clean view-projection snapshot for an explicit camera world
    /// transform without mutating temporal state or consuming camera-cut.
    ///
    /// This is useful when an input system owns a newly sampled pose which has
    /// not yet reached [`Self::update_view_projection`].  Returns `None` for a
    /// non-finite or singular transform.
    #[must_use]
    pub fn unjittered_view_projection_for_world(&self, world_transform: &Affine3A) -> Option<Mat4> {
        let world = Mat4::from(*world_transform);
        if !world.is_finite() || world.determinant().abs() <= f32::EPSILON {
            return None;
        }
        let view_projection = self.unjittered_projection * world.inverse();
        view_projection.is_finite().then_some(view_projection)
    }

    /// Builds an unjittered world-space ray through a point in the viewport.
    ///
    /// `physical_pixel` is expressed in physical pixels relative to the
    /// viewport's top-left corner: +X points right and +Y points down.
    /// `physical_viewport_size` is the viewport extent in the same physical
    /// pixel units. Callers with an offset viewport must subtract its physical
    /// origin before calling this method; logical/DPI-independent coordinates
    /// must be converted to physical pixels first.
    ///
    /// The returned direction is normalized. Perspective rays originate at
    /// the camera position; orthographic rays originate on the near plane.
    /// The clean projection is used even while TAA jitter is active. Returns
    /// `None` for non-finite values, a non-positive viewport, a point outside
    /// the viewport, or a singular/non-finite camera transform.
    #[must_use]
    pub fn screen_ray(&self, physical_pixel: Vec2, physical_viewport_size: Vec2) -> Option<Ray3> {
        if !physical_pixel.is_finite()
            || !physical_viewport_size.is_finite()
            || physical_viewport_size.cmple(Vec2::ZERO).any()
            || physical_pixel.cmplt(Vec2::ZERO).any()
            || physical_pixel.cmpgt(physical_viewport_size).any()
        {
            return None;
        }

        let ndc = Vec2::new(
            physical_pixel
                .x
                .mul_add(2.0 / physical_viewport_size.x, -1.0),
            physical_pixel
                .y
                .mul_add(-2.0 / physical_viewport_size.y, 1.0),
        );
        let unjittered_view_projection = self.unjittered_projection * self.view_matrix;
        if !unjittered_view_projection.is_finite() {
            return None;
        }
        let inverse = unjittered_view_projection.inverse();
        if !inverse.is_finite() {
            return None;
        }

        let near = unproject_webgpu_point(inverse, ndc.extend(1.0))?;
        match self.projection_type {
            ProjectionType::Perspective => {
                let origin: Vec3 = self.world_matrix.translation.into();
                Ray3::new(origin, near - origin)
            }
            ProjectionType::Orthographic => {
                let far = unproject_webgpu_point(inverse, ndc.extend(0.0))?;
                Ray3::new(near, far - near)
            }
        }
    }

    #[must_use]
    pub fn extract_render_camera(&mut self) -> RenderCamera {
        let camera_cut = u32::from(self.pending_camera_cut);
        self.pending_camera_cut = false;

        RenderCamera {
            camera_id: self.uuid.as_u128(),
            view_matrix: self.view_matrix,
            projection_matrix: self.projection_matrix,
            view_projection_matrix: self.view_projection_matrix,
            unjittered_projection: self.unjittered_projection,
            position: self.world_matrix.translation,
            frustum: self.frustum,
            jitter: self.jitter,
            camera_cut,
            near: self.near,
            far: self.far,
            aa_mode: self.aa_mode,
            #[cfg(feature = "debug_view")]
            debug_view: self.debug_view,
        }
    }

    /// Fits the camera to view a bounding box.
    ///
    /// Adjusts the near plane and camera position so the bounding box
    /// is fully visible at a comfortable distance.
    pub fn fit_to_bbox(&mut self, bbox: &BoundingBox) {
        let center = bbox.center();
        let radius = bbox.size().length() * 0.5;
        self.near = radius / 100.0;
        self.mark_camera_cut();
        self.update_projection_matrix();

        // Position the camera at a distance proportional to the bounding sphere radius
        let distance = radius * 2.5;
        self.update_view_projection(&Affine3A::from_translation(
            center + Vec3::new(0.0, 0.0, distance),
        ));
    }
}

fn unproject_webgpu_point(inverse_view_projection: Mat4, ndc: Vec3) -> Option<Vec3> {
    let homogeneous = inverse_view_projection * ndc.extend(1.0);
    if !homogeneous.is_finite() || homogeneous.w.abs() <= f32::EPSILON {
        return None;
    }

    let point = homogeneous.truncate() / homogeneous.w;
    point.is_finite().then_some(point)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Frustum {
    planes: [Vec4; 6], // Left, Right, Bottom, Top, Near, Far
}

impl Frustum {
    /// Returns the normalized plane equations used by CPU culling.
    ///
    /// GPU-driven culling consumes this exact snapshot so CPU reference tests
    /// and compute visibility cannot silently diverge in plane extraction or
    /// infinite-far handling.
    #[inline]
    #[must_use]
    pub const fn planes(&self) -> &[Vec4; 6] {
        &self.planes
    }

    /// Extract frustum planes from a **reverse-Z, infinite-far** VP matrix.
    ///
    /// This is the default for the main camera (using `perspective_infinite_reverse_rh`).
    /// Far plane is set to zero (disabled) since the camera has infinite far.
    #[must_use]
    pub fn from_matrix(m: Mat4) -> Self {
        let rows = [m.row(0), m.row(1), m.row(2), m.row(3)];

        let mut planes = [Vec4::ZERO; 6];
        // Extraction formula: https://www.gamedevs.org/uploads/fast-extraction-viewing-frustum-planes-from-world-view-projection-matrix.pdf
        // Gribb-Hartmann method

        // Left:   row4 + row1
        planes[0] = rows[3] + rows[0];
        // Right:  row4 - row1
        planes[1] = rows[3] - rows[0];
        // Bottom: row4 + row2
        planes[2] = rows[3] + rows[1];
        // Top:    row4 - row2
        planes[3] = rows[3] - rows[1];

        // [Reverse-Z] Near Plane corresponds to NDC z = 1.0
        // Cull condition: z_c / w_c > 1.0 (closer than near plane)
        // Keep condition: z_c <= w_c => w_c - z_c >= 0
        planes[4] = rows[3] - rows[2]; // Near

        // Infinite far — disabled
        planes[5] = Vec4::ZERO;

        Self::normalize_planes(&mut planes);
        Self { planes }
    }

    /// Extract frustum planes from a **standard-Z [0, 1]** VP matrix.
    ///
    /// Use this for shadow projection matrices (both orthographic and perspective)
    /// where the depth range is standard (near → 0, far → 1).
    /// Both near and far planes are active.
    #[must_use]
    pub fn from_matrix_standard_z(m: Mat4) -> Self {
        let rows = [m.row(0), m.row(1), m.row(2), m.row(3)];

        let mut planes = [Vec4::ZERO; 6];

        // Left/Right/Bottom/Top: identical to reverse-Z
        planes[0] = rows[3] + rows[0];
        planes[1] = rows[3] - rows[0];
        planes[2] = rows[3] + rows[1];
        planes[3] = rows[3] - rows[1];

        // Standard Z [0, 1]:
        // Near:  z_ndc >= 0 → z_c >= 0 → row3
        // Far:   z_ndc <= 1 → w_c - z_c >= 0 → row4 - row3
        planes[4] = rows[2];
        planes[5] = rows[3] - rows[2];

        Self::normalize_planes(&mut planes);
        Self { planes }
    }

    /// Extract frustum planes for shadow caster culling from a **standard-Z** VP matrix.
    ///
    /// Like [`Self::from_matrix_standard_z`] but disables the near plane so that
    /// shadow casters towards the light source are never clipped.
    /// The Left/Right/Bottom/Top/Far planes still provide tight XY and depth culling.
    #[must_use]
    pub fn from_matrix_shadow_caster(m: Mat4) -> Self {
        let mut f = Self::from_matrix_standard_z(m);
        // Disable near plane — include all casters towards the light
        f.planes[4] = Vec4::ZERO;
        f
    }

    /// Normalize all planes, setting degenerate planes to zero.
    fn normalize_planes(planes: &mut [Vec4; 6]) {
        for plane in planes.iter_mut() {
            let length = Vec3::new(plane.x, plane.y, plane.z).length();
            if length > 1e-6 {
                *plane /= length;
            } else {
                *plane = Vec4::ZERO;
            }
        }
    }

    // Simple sphere intersection test
    #[must_use]
    #[inline]
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        for plane in &self.planes {
            // Zero-normal planes are disabled (e.g. infinite far, or disabled near for shadow casters)
            if plane.x == 0.0 && plane.y == 0.0 && plane.z == 0.0 {
                continue;
            }

            let dist = plane.x * center.x + plane.y * center.y + plane.z * center.z + plane.w;
            if dist < -radius {
                return false;
            }
        }
        true
    }

    /// AABB vs frustum intersection test
    /// Uses plane-AABB test, returns false if AABB is completely outside any plane
    #[must_use]
    #[inline]
    pub fn intersects_box(&self, min: Vec3, max: Vec3) -> bool {
        for plane in &self.planes {
            // Zero-normal planes are disabled (e.g. infinite far, or disabled near for shadow casters)
            if plane.x == 0.0 && plane.y == 0.0 && plane.z == 0.0 {
                continue;
            }

            // Find the point on AABB closest to the plane (p-vertex)
            // If this point is outside the plane, the entire AABB is outside
            let p = Vec3::new(
                if plane.x >= 0.0 { max.x } else { min.x },
                if plane.y >= 0.0 { max.y } else { min.y },
                if plane.z >= 0.0 { max.z } else { min.z },
            );

            let dist = plane.x * p.x + plane.y * p.y + plane.z * p.z + plane.w;
            if dist < 0.0 {
                return false;
            }
        }
        true
    }

    /// AABB vs frustum intersection test
    #[must_use]
    #[inline]
    pub fn intersects_aabb(&self, aabb: &BoundingBox) -> bool {
        self.intersects_box(aabb.min, aabb.max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn screen_ray_respects_projection_viewport_and_unjittered_camera_contract() {
        let viewport = Vec2::new(800.0, 400.0);
        let pixel = Vec2::new(600.0, 100.0);
        let rotation = Quat::from_rotation_y(0.4);
        let position = Vec3::new(3.0, 2.0, 5.0);
        let world = Affine3A::from_rotation_translation(rotation, position);

        let mut perspective = Camera::new_perspective(90.0, 2.0, 0.1);
        perspective.update_view_projection(&world);
        let expected_direction = rotation * Vec3::new(1.0, 0.5, -1.0).normalize();
        let clean_ray = perspective.screen_ray(pixel, viewport).unwrap();
        assert!(clean_ray.origin.abs_diff_eq(position, 1e-5));
        assert!(clean_ray.direction.abs_diff_eq(expected_direction, 1e-5));
        assert!((clean_ray.direction.length() - 1.0).abs() < 1e-6);

        perspective.set_viewport_size(viewport.x, viewport.y);
        perspective.set_aa_mode(AntiAliasingMode::taa());
        perspective.step_frame();
        let jittered_frame_ray = perspective.screen_ray(pixel, viewport).unwrap();
        assert!(
            jittered_frame_ray
                .origin
                .abs_diff_eq(clean_ray.origin, 1e-6)
        );
        assert!(
            jittered_frame_ray
                .direction
                .abs_diff_eq(clean_ray.direction, 1e-6)
        );

        let mut orthographic = Camera::new_orthographic(2.0, 2.0, 0.5, 20.0);
        orthographic.update_view_projection(&world);
        let orthographic_ray = orthographic.screen_ray(pixel, viewport).unwrap();
        let expected_origin = world.transform_point3(Vec3::new(2.0, 1.0, -0.5));
        assert!(orthographic_ray.origin.abs_diff_eq(expected_origin, 1e-5));
        assert!(
            orthographic_ray
                .direction
                .abs_diff_eq(rotation * Vec3::NEG_Z, 1e-5)
        );

        assert!(
            perspective
                .screen_ray(Vec2::new(-1.0, 0.0), viewport)
                .is_none()
        );
        assert!(
            perspective
                .screen_ray(Vec2::ZERO, Vec2::new(0.0, 400.0))
                .is_none()
        );
        assert!(
            perspective
                .screen_ray(Vec2::new(f32::NAN, 0.0), viewport)
                .is_none()
        );
    }

    #[test]
    fn continuous_projection_animation_preserves_temporal_history() {
        let mut perspective = Camera::new_perspective(60.0, 1.0, 0.1);
        perspective.set_fov_degrees_continuous(48.0);
        assert!((perspective.fov().to_degrees() - 48.0).abs() < f32::EPSILON);
        assert_eq!(perspective.extract_render_camera().camera_cut, 0);

        perspective.set_fov_degrees(42.0);
        assert!((perspective.fov().to_degrees() - 42.0).abs() < f32::EPSILON);
        assert_eq!(perspective.extract_render_camera().camera_cut, 0);

        let mut orthographic = Camera::new_orthographic(2.0, 1.0, 0.1, 100.0);
        orthographic.set_ortho_size_continuous(1.25);
        assert!((orthographic.ortho_size() - 1.25).abs() < f32::EPSILON);
        assert_eq!(orthographic.extract_render_camera().camera_cut, 0);

        orthographic.set_ortho_size(0.75);
        assert_eq!(orthographic.extract_render_camera().camera_cut, 1);
    }

    #[test]
    fn continuous_pose_exemption_is_explicit_one_shot_and_does_not_clear_a_cut() {
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        camera.update_view_projection(&Affine3A::IDENTITY);
        assert_eq!(camera.extract_render_camera().camera_cut, 0);

        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(3.0, 0.0, 0.0)));
        assert_eq!(camera.extract_render_camera().camera_cut, 1);

        camera.mark_next_view_update_continuous();
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(6.0, 0.0, 0.0)));
        assert_eq!(camera.extract_render_camera().camera_cut, 0);

        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(9.0, 0.0, 0.0)));
        assert_eq!(camera.extract_render_camera().camera_cut, 1);

        camera.mark_camera_cut();
        camera.mark_next_view_update_continuous();
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(12.0, 0.0, 0.0)));
        assert_eq!(camera.extract_render_camera().camera_cut, 1);
    }

    #[test]
    fn projection_only_animation_does_not_suppress_the_next_pose_cut() {
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        camera.update_view_projection(&Affine3A::IDENTITY);
        assert_eq!(camera.extract_render_camera().camera_cut, 0);

        camera.set_fov_degrees_continuous(48.0);
        assert_eq!(camera.extract_render_camera().camera_cut, 0);

        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(3.0, 0.0, 0.0)));
        assert_eq!(camera.extract_render_camera().camera_cut, 1);
    }

    #[test]
    fn unjittered_overlay_snapshots_do_not_consume_camera_cut() {
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let cached_world = Affine3A::from_translation(Vec3::new(0.0, 0.0, 3.0));
        camera.update_view_projection(&cached_world);
        camera.mark_camera_cut();

        let cached = camera.unjittered_view_projection_matrix();
        let explicit = camera
            .unjittered_view_projection_for_world(&cached_world)
            .unwrap();
        assert!(cached.abs_diff_eq(explicit, 1.0e-6));
        assert_eq!(camera.extract_render_camera().camera_cut, 1);

        assert!(
            camera
                .unjittered_view_projection_for_world(&Affine3A::from_scale(Vec3::ZERO))
                .is_none()
        );
    }
}
