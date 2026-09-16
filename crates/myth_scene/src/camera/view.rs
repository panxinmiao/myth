//! Read-only camera inputs and allocation-free, submission-owned view state.

use glam::{Affine3A, Mat4, Vec2};
use myth_resources::AntiAliasingMode;

use super::{Camera, Frustum, ProjectionType, RenderCamera, halton};

/// A read-only sample of a camera source, independent of any output or view.
///
/// Sampling does not advance jitter, consume a cut, or change the authored
/// aspect ratio. The pose must come from the scene frame being rendered (or
/// from an explicitly external camera). `source_id` identifies that source;
/// renderers additionally partition history by scene and persistent view.
#[derive(Debug, Clone, Copy)]
pub struct CameraSample {
    pub source_id: u128,
    /// Discontinuity version observed independently by every rendering view.
    pub cut_epoch: u64,
    world_matrix: Affine3A,
    view_matrix: Mat4,
    pub projection_type: ProjectionType,
    /// Vertical field of view, in radians.
    pub fov: f32,
    /// Authored width/height ratio, never overwritten by output resizing.
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
    /// Orthographic half-height.
    pub ortho_size: f32,
    pub aa_mode: AntiAliasingMode,
    #[cfg(feature = "debug_view")]
    pub debug_view: super::DebugViewSettings,
}

impl CameraSample {
    /// The sampled world pose; changing pose requires a new source sample.
    #[must_use]
    pub const fn world_matrix(&self) -> Affine3A {
        self.world_matrix
    }

    /// Cached inverse of the sampled world pose. Reusing a sample does not
    /// perform another matrix inversion for every rendering view.
    #[must_use]
    pub const fn view_matrix(&self) -> Mat4 {
        self.view_matrix
    }
}

/// How a rendering view resolves the camera's projection aspect ratio.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CameraProjectionFit {
    /// Derive the projection aspect from this view's output extent.
    #[default]
    MatchOutput,
    /// Keep the authored aspect. This only resolves the projection: a caller
    /// that needs letterboxing must also fit its raster/presentation region.
    PreserveAspect,
}

/// Per-view camera overrides. These settings never modify the camera source.
#[derive(Debug, Clone, Copy)]
pub struct CameraViewSettings {
    pub width: u32,
    pub height: u32,
    pub projection_fit: CameraProjectionFit,
    /// `None` inherits the sampled camera's AA defaults.
    pub aa_mode: Option<AntiAliasingMode>,
}

impl CameraViewSettings {
    /// Uses output aspect and inherits camera AA defaults.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            projection_fit: CameraProjectionFit::MatchOutput,
            aa_mode: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Continuity {
    source_id: u128,
    cut_epoch: u64,
    width: u32,
    height: u32,
    projection_fit: CameraProjectionFit,
    projection_type: ProjectionType,
    // No heap allocation or hashing is needed for the small effective AA key.
    aa_key: [u32; 5],
}

#[derive(Debug, Clone, Copy)]
struct Attempt {
    continuity: Continuity,
    frame_index: u32,
}

/// Camera continuity and jitter owned by one persistent rendering view.
///
/// Call [`Self::prepare`] before encoding, then [`Self::commit`] only after
/// successful GPU queue submission. Dropping/abandoning an attempt does not
/// advance the view. A second prepare replaces the outstanding attempt. This
/// state deliberately does not own a scene, window, output texture, or input.
/// Previous matrices and effect histories remain in the renderer's view state.
#[derive(Debug, Default)]
pub struct CameraViewState {
    committed: Option<Continuity>,
    pending: Option<Attempt>,
    frame_index: u32,
    committed_frames: u64,
    invalidated: bool,
}

impl CameraViewState {
    /// Resolves a render sample without advancing committed history.
    ///
    /// Returns `None` for an empty output, invalid lens, or singular/non-finite
    /// pose. Failure clears the pending attempt so `commit` cannot accidentally
    /// accept an earlier prepare. The returned identity is the camera source;
    /// a renderer with explicit views should use
    /// [`RenderCamera::with_view_identity`] before rendering it.
    #[must_use]
    pub fn prepare(
        &mut self,
        sample: &CameraSample,
        settings: CameraViewSettings,
    ) -> Option<RenderCamera> {
        self.pending = None;
        if settings.width == 0 || settings.height == 0 {
            return None;
        }
        if !sample.view_matrix.is_finite() {
            return None;
        }
        let aspect = match settings.projection_fit {
            CameraProjectionFit::MatchOutput => settings.width as f32 / settings.height as f32,
            CameraProjectionFit::PreserveAspect => sample.aspect,
        };
        if !aspect.is_finite() || aspect <= 0.0 || !sample.near.is_finite() {
            return None;
        }
        let unjittered_projection = match sample.projection_type {
            ProjectionType::Perspective => {
                if !sample.fov.is_finite()
                    || sample.fov <= 0.0
                    || sample.fov >= std::f32::consts::PI
                    || sample.near <= 0.0
                    || sample.far.is_nan()
                    || sample.far <= sample.near
                {
                    return None;
                }
                Mat4::perspective_infinite_reverse_rh(sample.fov, aspect, sample.near)
            }
            ProjectionType::Orthographic => {
                if !sample.ortho_size.is_finite()
                    || sample.ortho_size <= 0.0
                    || !sample.far.is_finite()
                    || sample.far <= sample.near
                {
                    return None;
                }
                let width = sample.ortho_size * aspect;
                Mat4::orthographic_rh(
                    -width,
                    width,
                    -sample.ortho_size,
                    sample.ortho_size,
                    sample.far,
                    sample.near,
                )
            }
        };
        let aa_mode = settings.aa_mode.unwrap_or(sample.aa_mode);
        let continuity = Continuity {
            source_id: sample.source_id,
            cut_epoch: sample.cut_epoch,
            width: settings.width,
            height: settings.height,
            projection_fit: settings.projection_fit,
            projection_type: sample.projection_type,
            aa_key: aa_key(aa_mode),
        };
        let camera_cut = self.invalidated || self.committed != Some(continuity);
        // Match the existing convenience path's first step_frame (Halton 2).
        // A failed attempt retries the same index; a paused scene can still
        // converge because only successful view submissions advance it.
        let frame_index = if aa_mode.is_taa() {
            (self.frame_index + 1) % 16
        } else {
            0
        };
        let mut projection_matrix = unjittered_projection;
        let jitter = if aa_mode.is_taa() {
            let jitter = Vec2::new(
                (halton(frame_index + 1, 2) - 0.5) * 2.0 / settings.width as f32,
                (halton(frame_index + 1, 3) - 0.5) * 2.0 / settings.height as f32,
            );
            match sample.projection_type {
                ProjectionType::Perspective => {
                    projection_matrix.z_axis.x -= jitter.x;
                    projection_matrix.z_axis.y -= jitter.y;
                }
                ProjectionType::Orthographic => {
                    projection_matrix.w_axis.x += jitter.x;
                    projection_matrix.w_axis.y += jitter.y;
                }
            }
            jitter
        } else {
            Vec2::ZERO
        };
        let view_matrix = sample.view_matrix;
        let view_projection_matrix = projection_matrix * view_matrix;
        if !view_projection_matrix.is_finite() {
            return None;
        }
        self.pending = Some(Attempt {
            continuity,
            frame_index,
        });
        Some(RenderCamera {
            camera_id: sample.source_id,
            view_matrix,
            projection_matrix,
            view_projection_matrix,
            unjittered_projection,
            position: sample.world_matrix.translation,
            frustum: Frustum::from_matrix(view_projection_matrix),
            jitter,
            camera_cut: u32::from(camera_cut),
            near: sample.near,
            far: sample.far,
            aa_mode,
            #[cfg(feature = "debug_view")]
            debug_view: sample.debug_view,
        })
    }

    /// Accepts the prepared camera after successful queue submission.
    /// Returns `false` when no valid attempt is pending.
    pub fn commit(&mut self) -> bool {
        let Some(attempt) = self.pending.take() else {
            return false;
        };
        self.committed = Some(attempt.continuity);
        self.frame_index = attempt.frame_index;
        self.committed_frames = self.committed_frames.saturating_add(1);
        self.invalidated = false;
        true
    }

    /// Discards an attempt without changing jitter or observed source epochs.
    pub fn abandon(&mut self) {
        self.pending = None;
    }

    /// Rejects history on the next successful submission. Use when rebinding
    /// a scene, replacing the device, or invalidating an output's history.
    pub fn invalidate(&mut self) {
        self.pending = None;
        self.invalidated = true;
    }

    /// Starts a reproducible jitter accumulation sequence, preserving the
    /// monotonically increasing submission count used by output identities.
    pub fn restart_sequence(&mut self) {
        let committed_frames = self.committed_frames;
        *self = Self {
            committed_frames,
            ..Self::default()
        };
    }

    /// Number of successful submissions, independent of scene simulation ticks.
    #[must_use]
    pub const fn committed_frames(&self) -> u64 {
        self.committed_frames
    }

    /// Source used by the last successful submission, independent of view ID.
    #[must_use]
    pub fn camera_source_id(&self) -> Option<u128> {
        self.committed.map(|state| state.source_id)
    }
}

fn aa_key(mode: AntiAliasingMode) -> [u32; 5] {
    match mode {
        AntiAliasingMode::None => [0; 5],
        AntiAliasingMode::FXAA(fxaa) => [1, fxaa.quality as u32, 0, 0, 0],
        AntiAliasingMode::MSAA(samples) => [2, samples, 0, 0, 0],
        AntiAliasingMode::MSAA_FXAA(samples, fxaa) => [3, samples, fxaa.quality as u32, 0, 0],
        AntiAliasingMode::TAA(taa) => [
            4,
            taa.feedback_weight.to_bits(),
            taa.sharpen_intensity.to_bits(),
            0,
            0,
        ],
        AntiAliasingMode::TAA_FXAA(taa, fxaa) => [
            5,
            taa.feedback_weight.to_bits(),
            taa.sharpen_intensity.to_bits(),
            fxaa.quality as u32,
            0,
        ],
    }
}

impl Camera {
    /// Samples the cached source pose and authored lens without changing any
    /// camera or view state. Legacy extraction cannot consume this cut epoch.
    #[must_use]
    pub fn sample(&self) -> CameraSample {
        CameraSample {
            source_id: self.uuid.as_u128(),
            cut_epoch: self.cut_epoch,
            world_matrix: self.world_matrix,
            view_matrix: self.view_matrix,
            projection_type: self.projection_type,
            fov: self.fov,
            aspect: self.aspect,
            near: self.near,
            far: self.far,
            ortho_size: self.ortho_size,
            aa_mode: self.aa_mode,
            #[cfg(feature = "debug_view")]
            debug_view: self.debug_view,
        }
    }

    /// Samples an explicitly resolved pose without updating the camera.
    /// Discontinuous external pose changes should also advance the source's
    /// epoch through [`Self::mark_camera_cut`]. Invalid poses return `None`.
    #[must_use]
    pub fn sample_for_world(&self, world_transform: &Affine3A) -> Option<CameraSample> {
        // Scene transform publication already synchronized this usual path.
        // Avoid repeating a determinant/inversion for the single-view API.
        if *world_transform == self.world_matrix {
            return self.view_matrix.is_finite().then(|| self.sample());
        }
        let world = Mat4::from(*world_transform);
        if !world.is_finite() || world.determinant().abs() <= f32::EPSILON {
            return None;
        }
        let mut sample = self.sample();
        sample.world_matrix = *world_transform;
        sample.view_matrix = world.inverse();
        Some(sample)
    }
}

impl RenderCamera {
    /// Assigns a persistent rendering identity independently of camera source.
    #[must_use]
    pub const fn with_view_identity(mut self, view_id: u128) -> Self {
        self.camera_id = view_id;
        self
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    #[test]
    fn independent_sizes_and_aa_never_mutate_authored_camera() {
        let mut camera = Camera::new_perspective(60.0, 1.5, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 1.0, 3.0)));
        let authored = camera.sample();
        let viewport = camera.viewport_size;
        let mut wide = CameraViewState::default();
        let mut tall = CameraViewState::default();
        let wide_frame = wide
            .prepare(&authored, CameraViewSettings::new(800, 400))
            .unwrap();
        let mut tall_settings = CameraViewSettings::new(300, 600);
        tall_settings.aa_mode = Some(AntiAliasingMode::None);
        let tall_frame = tall.prepare(&authored, tall_settings).unwrap();
        assert!(
            (wide_frame.unjittered_projection.y_axis.y / wide_frame.unjittered_projection.x_axis.x
                - 2.0)
                .abs()
                < 1e-6
        );
        assert!(
            (tall_frame.unjittered_projection.y_axis.y / tall_frame.unjittered_projection.x_axis.x
                - 0.5)
                .abs()
                < 1e-6
        );
        assert_ne!(wide_frame.jitter, Vec2::ZERO);
        assert_eq!(tall_frame.jitter, Vec2::ZERO);
        assert_eq!(camera.viewport_size, viewport);
        assert!((camera.aspect() - authored.aspect).abs() < f32::EPSILON);
        assert_eq!(camera.frame_index, 0);
        assert_eq!(camera.sample().cut_epoch, authored.cut_epoch);
        assert!(wide.commit());
        assert_eq!(tall.committed_frames(), 0);
    }

    #[test]
    fn abort_retries_jitter_and_cuts_until_successful_submission() {
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        let mut view = CameraViewState::default();
        let settings = CameraViewSettings::new(640, 480);
        let first = view.prepare(&camera.sample(), settings).unwrap();
        assert_eq!(first.camera_cut, 1);
        view.abandon();
        assert!(!view.commit());
        let retried = view.prepare(&camera.sample(), settings).unwrap();
        assert_eq!(retried.jitter, first.jitter);
        assert_eq!(retried.camera_cut, 1);
        assert!(view.commit());
        assert!(!view.commit());
        let next = view.prepare(&camera.sample(), settings).unwrap();
        assert_ne!(next.jitter, first.jitter);
        assert_eq!(next.camera_cut, 0);
        view.abandon();
        assert_eq!(view.committed_frames(), 1);
        camera.mark_camera_cut();
        let cut = view.prepare(&camera.sample(), settings).unwrap();
        assert_eq!(cut.camera_cut, 1);
        view.abandon();
        let retried_cut = view.prepare(&camera.sample(), settings).unwrap();
        assert_eq!(retried_cut.jitter, cut.jitter);
        assert_eq!(retried_cut.camera_cut, 1);
    }

    #[test]
    fn every_view_observes_source_cuts_even_after_legacy_extraction() {
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let mut fast = CameraViewState::default();
        let mut slow = CameraViewState::default();
        let settings = CameraViewSettings::new(64, 64);
        let _ = fast.prepare(&camera.sample(), settings).unwrap();
        let _ = slow.prepare(&camera.sample(), settings).unwrap();
        assert!(fast.commit());
        assert!(slow.commit());
        camera.mark_camera_cut();
        assert_eq!(camera.extract_render_camera().camera_cut, 1);
        assert_eq!(camera.extract_render_camera().camera_cut, 0);
        assert_eq!(
            fast.prepare(&camera.sample(), settings).unwrap().camera_cut,
            1
        );
        assert!(fast.commit());
        assert_eq!(
            fast.prepare(&camera.sample(), settings).unwrap().camera_cut,
            0
        );
        assert!(fast.commit());
        assert_eq!(
            slow.prepare(&camera.sample(), settings).unwrap().camera_cut,
            1
        );
    }

    #[test]
    fn resize_rebind_aa_and_explicit_invalidation_reject_only_affected_view() {
        let camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let mut a = CameraViewState::default();
        let mut b = CameraViewState::default();
        let settings = CameraViewSettings::new(64, 64);
        let _ = a.prepare(&camera.sample(), settings).unwrap();
        let _ = b.prepare(&camera.sample(), settings).unwrap();
        assert!(a.commit());
        assert!(b.commit());
        assert_eq!(
            a.prepare(&camera.sample(), CameraViewSettings::new(128, 64))
                .unwrap()
                .camera_cut,
            1
        );
        a.abandon();
        assert_eq!(a.prepare(&camera.sample(), settings).unwrap().camera_cut, 0);
        let mut aa = settings;
        aa.aa_mode = Some(AntiAliasingMode::taa());
        assert_eq!(a.prepare(&camera.sample(), aa).unwrap().camera_cut, 1);
        assert!(a.commit());
        a.invalidate();
        assert_eq!(a.prepare(&camera.sample(), aa).unwrap().camera_cut, 1);
        assert_eq!(b.prepare(&camera.sample(), settings).unwrap().camera_cut, 0);
        let other = Camera::new_perspective(60.0, 1.0, 0.1);
        assert_eq!(b.prepare(&other.sample(), settings).unwrap().camera_cut, 1);
    }

    #[test]
    fn authored_projection_and_external_pose_are_read_only() {
        let camera = Camera::new_orthographic(2.0, 1.5, 0.1, 100.0);
        let world = Affine3A::from_translation(Vec3::new(1.0, 2.0, 3.0));
        let sample = camera.sample_for_world(&world).unwrap();
        let mut settings = CameraViewSettings::new(800, 400);
        settings.projection_fit = CameraProjectionFit::PreserveAspect;
        let mut view = CameraViewState::default();
        let rendered = view.prepare(&sample, settings).unwrap();
        assert!(
            rendered
                .unjittered_projection
                .abs_diff_eq(camera.unjittered_projection, 1e-6)
        );
        assert_eq!(rendered.position, world.translation);
        assert_eq!(camera.world_matrix, Affine3A::IDENTITY);
        assert!(
            camera
                .sample_for_world(&Affine3A::from_scale(Vec3::ZERO))
                .is_none()
        );
        assert_eq!(rendered.with_view_identity(123).camera_id, 123);
        assert_eq!(sample.source_id, camera.uuid().as_u128());
    }

    #[test]
    fn invalid_prepare_cannot_commit_an_earlier_attempt() {
        let camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let mut view = CameraViewState::default();
        let settings = CameraViewSettings::new(64, 64);
        let _ = view.prepare(&camera.sample(), settings).unwrap();
        assert!(
            view.prepare(&camera.sample(), CameraViewSettings::new(0, 64))
                .is_none()
        );
        assert!(!view.commit());
        let mut invalid = camera.sample();
        invalid.view_matrix = Mat4::NAN;
        assert!(view.prepare(&invalid, settings).is_none());
        invalid = camera.sample();
        invalid.fov = f32::NAN;
        assert!(view.prepare(&invalid, settings).is_none());
        assert_eq!(view.committed_frames(), 0);
    }

    #[test]
    fn continuous_lens_animation_and_paused_scene_preserve_view_progress() {
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        let mut view = CameraViewState::default();
        let settings = CameraViewSettings::new(64, 64);
        let first = view.prepare(&camera.sample(), settings).unwrap();
        assert!(view.commit());
        camera.set_fov_degrees_continuous(55.0);
        let second = view.prepare(&camera.sample(), settings).unwrap();
        assert_eq!(second.camera_cut, 0);
        assert!(view.commit());
        let third = view.prepare(&camera.sample(), settings).unwrap();
        assert_eq!(third.camera_cut, 0);
        assert_ne!(third.jitter, second.jitter);
        assert_ne!(first.jitter, second.jitter);
        assert_eq!(camera.frame_index, 0);
    }

    #[test]
    fn published_parent_pose_is_shared_without_recomputing_or_consuming_camera_state() {
        let mut scene = crate::Scene::new();
        let parent = scene.add_node(crate::Node::new());
        let camera_node =
            scene.add_camera_to_parent(Camera::new_perspective(60.0, 1.0, 0.1), parent);
        scene.edit_node(parent).set_position(1.0, 2.0, 3.0);
        scene.edit_node(camera_node).set_position(0.0, 0.0, 4.0);
        let first_epoch = {
            let frame = scene.publish_frame();
            let camera = frame.scene().camera(camera_node).unwrap();
            let sample = camera.sample();
            let world = frame.scene().world_transform(camera_node).unwrap();
            assert_eq!(sample.world_matrix(), world);
            assert!((sample.view_matrix() * Mat4::from(world)).abs_diff_eq(Mat4::IDENTITY, 1e-6));
            let explicit = camera.sample_for_world(&world).unwrap();
            assert_eq!(sample.view_matrix(), explicit.view_matrix());
            let mut first = CameraViewState::default();
            let mut second = CameraViewState::default();
            let _ = first.prepare(&sample, CameraViewSettings::new(800, 400));
            let _ = second.prepare(&sample, CameraViewSettings::new(400, 800));
            assert_eq!(camera.sample().cut_epoch, sample.cut_epoch);
            sample.cut_epoch
        };
        scene.edit_node(parent).set_position(20.0, 2.0, 3.0);
        let frame = scene.publish_frame();
        let source = frame.scene().camera(camera_node).unwrap();
        assert!(source.sample().cut_epoch > first_epoch);
    }
}
