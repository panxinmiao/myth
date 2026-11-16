//! Render State
//!
//! Manages per-frame render state (camera, time, and other global uniforms).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use myth_resources::buffer::CpuBuffer;
use myth_resources::uniforms::RenderStateUniforms;
use myth_scene::camera::RenderCamera;
use rustc_hash::FxHashMap;

use crate::graph::core::TemporalDomainKey;
use crate::graph::core::persistent::TEMPORAL_DOMAIN_TTL_FRAMES;
use crate::renderer::FrameTime;

// ─── Debug View Target (compile-time gated) ─────────────────────────────────

/// Semantic identifier for an intermediate render texture to visualise.
///
/// This enum lives in the **render state layer** — it carries no frame-specific
/// physical IDs (`TextureNodeId`).  The [`FrameComposer`] resolves it each
/// frame into a concrete RDG resource, safely handling cases where the
/// target texture was not produced (e.g. SSAO disabled).
///
/// Derived from [`DebugViewMode`](myth_scene::camera::DebugViewMode) during
/// the extract phase.  Material-override modes (Albedo, Roughness, Metalness)
/// do not use this target resolution — they are handled via shader defines.
#[cfg(feature = "debug_view")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DebugViewTarget {
    #[default]
    None,
    SceneDepth,
    SceneNormal,
    Velocity,
    SsaoRaw,
    ClusterHeatmap,
    SsgiRaw,
    SsgiDenoised,
    SsrRaw,
    SsrResolved,
    SsrTraceDebug,
}

#[cfg(feature = "debug_view")]
impl DebugViewTarget {
    /// Maps a logical [`DebugViewMode`] to the render-layer target.
    ///
    /// Material-override modes return `None` since they bypass the
    /// post-process debug overlay entirely.
    #[must_use]
    pub fn from_mode(mode: myth_scene::camera::DebugViewMode) -> Self {
        use myth_scene::camera::DebugViewMode;
        match mode {
            DebugViewMode::SSAO => Self::SsaoRaw,
            DebugViewMode::Normal => Self::SceneNormal,
            DebugViewMode::Velocity => Self::Velocity,
            DebugViewMode::Depth => Self::SceneDepth,
            DebugViewMode::ClusterHeatmap => Self::ClusterHeatmap,
            DebugViewMode::SsgiRaw => Self::SsgiRaw,
            DebugViewMode::SsgiDenoised => Self::SsgiDenoised,
            DebugViewMode::SsrRaw => Self::SsrRaw,
            DebugViewMode::SsrResolved => Self::SsrResolved,
            DebugViewMode::SsrTraceDiagnostic | DebugViewMode::SsrTraceState => Self::SsrTraceDebug,
            _ => Self::None,
        }
    }

    /// Returns `true` when the source texture is a depth attachment.
    #[must_use]
    pub const fn is_depth(self) -> bool {
        matches!(self, Self::SceneDepth | Self::ClusterHeatmap)
    }
}

static NEXT_RENDER_STATE_ID: AtomicU32 = AtomicU32::new(0);

#[derive(Debug, Clone, Copy)]
struct TemporalViewState {
    view_projection: glam::Mat4,
    jitter: glam::Vec2,
    unjittered_view_projection: glam::Mat4,
    unjittered_projection_inverse: glam::Mat4,
    serial: u64,
    last_used_frame: u64,
}

pub struct RenderState {
    pub id: u32,
    uniforms: CpuBuffer<RenderStateUniforms>,
    /// Previous matrices and local frame sequence, partitioned by temporal
    /// render domain so interleaved scene/camera rendering cannot cross-talk.
    temporal_views: FxHashMap<TemporalDomainKey, TemporalViewState>,
    pending_temporal_view: Option<(TemporalDomainKey, TemporalViewState)>,
    submitted: AtomicBool,
    current_temporal_serial: u64,
    /// Diagnostic mirror of the most recently extracted frame's resolved
    /// debug-view mode.
    ///
    /// Frame rendering consumes the resolved [`RenderCamera`] directly; this
    /// field is retained for inspection and source compatibility, not as a
    /// second configuration authority.
    #[cfg(feature = "debug_view")]
    pub debug_view_mode: myth_scene::camera::DebugViewMode,
    /// Diagnostic mirror of the most recently extracted frame's resolved
    /// debug-view scale.
    ///
    /// The resolved [`RenderCamera`] remains authoritative for feature
    /// extraction (for example, velocity amplification).
    #[cfg(feature = "debug_view")]
    pub debug_view_scale: f32,
}

impl Default for RenderState {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderState {
    pub fn new() -> Self {
        Self {
            id: NEXT_RENDER_STATE_ID.fetch_add(1, Ordering::Relaxed),
            uniforms: CpuBuffer::new(
                RenderStateUniforms::default(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Some("RenderState Uniforms"),
            ),
            temporal_views: FxHashMap::default(),
            pending_temporal_view: None,
            submitted: AtomicBool::new(false),
            current_temporal_serial: 0,
            #[cfg(feature = "debug_view")]
            debug_view_mode: myth_scene::camera::DebugViewMode::None,
            #[cfg(feature = "debug_view")]
            debug_view_scale: 100.0,
        }
    }

    pub fn uniforms(&self) -> &CpuBuffer<RenderStateUniforms> {
        &self.uniforms
    }

    pub fn uniforms_mut(&mut self) -> myth_resources::buffer::BufferGuard<'_, RenderStateUniforms> {
        self.uniforms.write()
    }

    /// Sequence number of the current `(scene, camera)` temporal domain.
    /// The pending serial advances only relative to successfully submitted
    /// work. Abandoned attempts reuse the same serial.
    #[must_use]
    pub const fn temporal_serial(&self) -> u64 {
        self.current_temporal_serial
    }

    pub fn update(
        &mut self,
        scene_id: u32,
        camera: &RenderCamera,
        frame_time: FrameTime,
        renderer_frame: u64,
        viewport_size: (u32, u32),
    ) {
        self.settle_submission();
        #[cfg(feature = "debug_view")]
        {
            self.debug_view_mode = camera.debug_view.mode;
            self.debug_view_scale = camera.debug_view.custom_scale;
        }

        let key = TemporalDomainKey::new(scene_id, camera.camera_id);
        if self.temporal_views.get(&key).is_some_and(|state| {
            renderer_frame.saturating_sub(state.last_used_frame) > TEMPORAL_DOMAIN_TTL_FRAMES
        }) {
            self.temporal_views.remove(&key);
        }
        let previous = self.temporal_views.get_mut(&key).map(|state| {
            // Liveness follows attempts, just like the effect-history caches;
            // the committed matrices and serial remain untouched on failure.
            state.last_used_frame = renderer_frame;
            *state
        });
        let continuous = previous.filter(|_| camera.camera_cut == 0);
        let prev_vp =
            continuous.map_or(camera.view_projection_matrix, |state| state.view_projection);
        let prev_j = continuous.map_or(camera.jitter, |state| state.jitter);
        let prev_unjittered_vp = continuous
            .map_or(camera.unjittered_projection * camera.view_matrix, |state| {
                state.unjittered_view_projection
            });
        let temporal_serial = previous.map_or(1, |state| {
            state
                .serial
                .checked_add(1)
                .expect("temporal view serial overflow")
        });

        let unjittered_projection_inverse = camera.unjittered_projection.inverse();
        let prev_projection_inverse = continuous.map_or(unjittered_projection_inverse, |state| {
            state.unjittered_projection_inverse
        });
        let unjittered_vp = camera.unjittered_projection * camera.view_matrix;
        let focal_x = (camera.projection_matrix.x_axis.x * viewport_size.0 as f32 * 0.5).abs();
        let focal_y = (camera.projection_matrix.y_axis.y * viewport_size.1 as f32 * 0.5).abs();

        let mut u = self.uniforms_mut();
        u.view_projection = camera.view_projection_matrix;
        u.view_projection_inverse = camera.view_projection_matrix.inverse();
        u.projection_matrix = camera.projection_matrix;
        u.projection_inverse = camera.projection_matrix.inverse();
        u.unjittered_projection_matrix = camera.unjittered_projection;
        u.unjittered_projection_inverse = unjittered_projection_inverse;
        u.view_matrix = camera.view_matrix;
        u.prev_view_projection = prev_vp;
        u.unjittered_view_projection = unjittered_vp;
        u.unjittered_view_projection_inverse = unjittered_vp.inverse();
        u.prev_unjittered_view_projection = prev_unjittered_vp;
        u.prev_unjittered_projection_inverse = prev_projection_inverse;
        u.camera_position = camera.position.into();
        u.viewport = glam::Vec2::new(viewport_size.0 as f32, viewport_size.1 as f32);
        u.focal = glam::Vec2::new(focal_x, focal_y);
        u.time = frame_time.time % 7200.0; // Wrap time to avoid precision issues in shaders
        u.time_cycle_2pi = frame_time.time % std::f32::consts::PI * 2.0;
        u.delta_time = frame_time.delta_time;
        u.jitter = camera.jitter;
        u.prev_jitter = prev_j;
        u.camera_near = camera.near;
        u.camera_far = camera.far;
        drop(u);

        // Stage this attempt. The queue-submit boundary publishes acceptance;
        // extraction and composition alone must not advance rendered history.
        self.pending_temporal_view = Some((
            key,
            TemporalViewState {
                view_projection: camera.view_projection_matrix,
                jitter: camera.jitter,
                unjittered_view_projection: unjittered_vp,
                unjittered_projection_inverse,
                serial: temporal_serial,
                last_used_frame: renderer_frame,
            },
        ));
        self.current_temporal_serial = temporal_serial;
    }

    /// Called only after this attempt's command buffers entered the GPU queue.
    /// The immutable marker avoids extending mutable borrows through RDG's
    /// arena. No allocation or lock is needed on the submission path.
    pub(crate) fn mark_submitted(&self) {
        self.submitted.store(true, Ordering::Release);
    }

    /// Read a fresh domain's queue marker before another attempt can settle it.
    pub(crate) fn was_submitted(&self) -> bool {
        self.submitted.load(Ordering::Acquire)
    }

    fn settle_submission(&mut self) {
        if self.submitted.swap(false, Ordering::AcqRel) {
            if let Some((key, state)) = self.pending_temporal_view.take() {
                self.temporal_views.insert(key, state);
            }
        } else {
            self.pending_temporal_view = None;
        }
    }

    /// Drop previous-view state for scene/camera domains that have not been
    /// extracted within `ttl` renderer frames.
    pub(crate) fn garbage_collect_temporal_views(&mut self, current_frame: u64, ttl: u64) -> usize {
        self.settle_submission();
        let before = self.temporal_views.len();
        self.temporal_views
            .retain(|_, state| current_frame.saturating_sub(state.last_used_frame) <= ttl);
        before - self.temporal_views.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene::camera::Camera;

    fn camera(camera_id: u128) -> RenderCamera {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        let mut render_camera = camera.extract_render_camera();
        render_camera.camera_id = camera_id;
        render_camera
    }

    fn frame_time() -> FrameTime {
        FrameTime {
            time: 0.0,
            delta_time: 1.0 / 60.0,
            frame_count: 0,
        }
    }

    fn submit(state: &mut RenderState, scene: u32, camera: &RenderCamera, frame: u64) {
        state.update(scene, camera, frame_time(), frame, (64, 64));
        state.mark_submitted();
        state.settle_submission();
    }

    #[test]
    fn temporal_serial_and_previous_state_are_partitioned_by_scene_and_camera() {
        let mut state = RenderState::new();
        let camera_a = camera(1);
        let camera_b = camera(2);

        submit(&mut state, 10, &camera_a, 1);
        assert_eq!(state.temporal_serial(), 1);
        submit(&mut state, 10, &camera_b, 2);
        assert_eq!(state.temporal_serial(), 1);
        submit(&mut state, 10, &camera_a, 3);
        assert_eq!(state.temporal_serial(), 2);
        submit(&mut state, 11, &camera_a, 4);
        assert_eq!(state.temporal_serial(), 1);
        assert_eq!(state.temporal_views.len(), 3);
    }

    #[test]
    fn temporal_view_gc_preserves_boundary_and_restarts_an_abandoned_domain() {
        let mut state = RenderState::new();
        let camera_a = camera(1);
        let camera_b = camera(2);

        submit(&mut state, 10, &camera_a, 10);
        submit(&mut state, 10, &camera_b, 10);
        submit(&mut state, 10, &camera_a, 12);

        assert_eq!(state.garbage_collect_temporal_views(12, 2), 0);
        assert_eq!(state.garbage_collect_temporal_views(13, 2), 1);
        assert_eq!(state.temporal_views.len(), 1);

        state.update(10, &camera_b, frame_time(), 13, (64, 64));
        assert_eq!(state.temporal_serial(), 1);
        assert_eq!(
            state.uniforms.read().prev_view_projection,
            camera_b.view_projection_matrix
        );

        state.update(10, &camera_a, frame_time(), 14, (64, 64));
        assert_eq!(state.temporal_serial(), 3);
    }

    #[test]
    fn reentry_restarts_stale_view_state_even_without_a_periodic_sweep() {
        let mut state = RenderState::new();
        let camera = camera(1);

        submit(&mut state, 10, &camera, 1);
        state.update(
            10,
            &camera,
            frame_time(),
            TEMPORAL_DOMAIN_TTL_FRAMES + 2,
            (64, 64),
        );

        assert_eq!(state.temporal_serial(), 1);
        assert_eq!(
            state.uniforms.read().prev_view_projection,
            camera.view_projection_matrix
        );
        assert_eq!(state.temporal_views.len(), 0);
    }

    #[test]
    fn failed_attempts_keep_the_last_submitted_camera_and_serial_live() {
        let mut state = RenderState::new();
        let mut first = camera(9);
        first.camera_cut = 0;
        submit(&mut state, 1, &first, 1);
        let mut moved = first;
        moved.view_projection_matrix = glam::Mat4::from_translation(glam::Vec3::X);
        for frame in 2..TEMPORAL_DOMAIN_TTL_FRAMES * 2 {
            state.update(1, &moved, frame_time(), frame, (64, 64));
            assert_eq!(state.temporal_serial(), 2);
            assert_eq!(
                state.uniforms.read().prev_view_projection,
                first.view_projection_matrix
            );
            state.garbage_collect_temporal_views(frame, TEMPORAL_DOMAIN_TTL_FRAMES);
        }
        state.update(1, &moved, frame_time(), 300, (64, 64));
        state.mark_submitted();
        state.update(1, &first, frame_time(), 301, (64, 64));
        assert_eq!(state.temporal_serial(), 3);
        assert_eq!(
            state.uniforms.read().prev_view_projection,
            moved.view_projection_matrix
        );
    }

    #[test]
    fn cut_resets_velocity_without_committing_an_abandoned_attempt() {
        let mut state = RenderState::new();
        let first = camera(9);
        submit(&mut state, 1, &first, 1);
        let mut cut = first;
        cut.camera_cut = 1;
        cut.view_projection_matrix = glam::Mat4::from_translation(glam::Vec3::Y);
        state.update(1, &cut, frame_time(), 2, (64, 64));
        assert_eq!(
            state.uniforms.read().prev_view_projection,
            cut.view_projection_matrix
        );
        let mut retry = first;
        retry.camera_cut = 0;
        state.update(1, &retry, frame_time(), 3, (64, 64));
        assert_eq!(
            state.uniforms.read().prev_view_projection,
            first.view_projection_matrix
        );
        assert_eq!(state.temporal_serial(), 2);
    }
    #[test]
    fn previous_projection_tracks_submitted_view_not_abandoned_attempts() {
        let mut state = RenderState::new();
        let mut first = camera(81);
        first.unjittered_projection = glam::Mat4::perspective_infinite_reverse_rh(0.8, 1.4, 0.2);
        submit(&mut state, 7, &first, 1);
        let mut changed = first;
        changed.unjittered_projection =
            glam::Mat4::orthographic_rh(-2.0, 2.0, -1.0, 1.0, 50.0, 0.3);
        state.update(7, &changed, frame_time(), 2, (64, 64));
        assert_eq!(
            state.uniforms.read().prev_unjittered_projection_inverse,
            first.unjittered_projection.inverse()
        );
        // No mark_submitted: a failed/abandoned render must not become history.
        state.update(7, &changed, frame_time(), 3, (64, 64));
        assert_eq!(
            state.uniforms.read().prev_unjittered_projection_inverse,
            first.unjittered_projection.inverse()
        );
        state.mark_submitted();
        state.settle_submission();
        state.update(7, &first, frame_time(), 4, (64, 64));
        assert_eq!(
            state.uniforms.read().prev_unjittered_projection_inverse,
            changed.unjittered_projection.inverse()
        );
        first.camera_cut = 1;
        state.update(7, &first, frame_time(), 5, (64, 64));
        assert_eq!(
            state.uniforms.read().prev_unjittered_projection_inverse,
            first.unjittered_projection.inverse()
        );
    }
}
