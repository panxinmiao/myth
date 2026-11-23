//! Persistent rendering views and window-independent output presentation.
//!
//! A view chooses a camera and scene frame for an output. It neither advances
//! simulation nor owns a native window. Presenting an existing [`ViewOutput`]
//! in another region does not prepare or render the view again.

use glam::Vec2;
use myth_resources::AntiAliasingMode;
use myth_scene::{
    CameraProjectionFit, CameraSample, CameraViewSettings, CameraViewState, RenderCamera,
    SceneFrameId,
};
use uuid::Uuid;

/// One renderer-bound preparation attempt, including its adjustable camera.
///
/// Obtain this from [`crate::Renderer::prepare_view_camera`] and move it into
/// [`crate::Renderer::begin_prepared_view`]. Its private identity prevents an
/// older camera from committing a newer preparation's history. A new prepare,
/// abandonment, backend replacement, or target replacement invalidates it.
///
/// Camera access permits presentation-specific clip-space mapping. Preserve
/// its `camera_id` and the sampled camera/AA semantics; changing the source,
/// lens, or AA configuration requires preparing a new attempt. This value is
/// intentionally neither `Clone` nor `Copy`. Dropping it does not submit or
/// advance history; call [`ViewInstance::abandon`] to explicitly cancel it.
#[derive(Debug)]
#[must_use = "a prepared camera must be submitted or its view attempt abandoned"]
pub struct PreparedViewCamera {
    camera: RenderCamera,
    view_id: ViewId,
    scene_id: u32,
    backend: u64,
    target_generation: u64,
    attempt: u64,
}

impl PreparedViewCamera {
    #[must_use]
    pub const fn camera(&self) -> &RenderCamera {
        &self.camera
    }

    /// Adjusts raster mapping without discarding the opaque attempt identity.
    pub fn camera_mut(&mut self) -> &mut RenderCamera {
        &mut self.camera
    }
}

impl std::ops::Deref for PreparedViewCamera {
    type Target = RenderCamera;

    fn deref(&self) -> &Self::Target {
        self.camera()
    }
}

impl std::ops::DerefMut for PreparedViewCamera {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.camera_mut()
    }
}

/// Process-local identity of a persistent rendering view, independent of its
/// camera source, scene binding, output target, and presentation window.
///
/// IDs are allocated once, never once per frame. UUID entropy with a reserved
/// non-v4 version nibble ensures new view identities cannot alias the legacy
/// camera UUIDs used by older rendering entry points. They are runtime state,
/// not a scene-document identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ViewId(u128);

impl ViewId {
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::new_v4().as_u128() & !(0xf_u128 << 76))
    }

    /// Effective render-history key, including the explicit view namespace.
    #[must_use]
    pub const fn as_u128(self) -> u128 {
        self.0
    }
}

impl Default for ViewId {
    fn default() -> Self {
        Self::new()
    }
}

/// Camera overrides owned by a view. Output size belongs to its target and is
/// supplied at preparation time, so a window resize cannot edit camera data.
#[derive(Debug, Clone, Copy, Default)]
pub struct ViewCameraSettings {
    pub projection_fit: CameraProjectionFit,
    /// `None` inherits the camera source's defaults.
    pub aa_mode: Option<AntiAliasingMode>,
}

/// One persistent rendering view with its own camera submission history.
///
/// The backend keeps GPU resources and previous object/effect state under
/// [`Self::id`]. This type is deliberately not `Clone`: a newly created view
/// receives a new identity and new history, even when it shares a camera.
#[derive(Debug)]
pub struct ViewInstance {
    id: ViewId,
    camera: CameraViewState,
    pub camera_settings: ViewCameraSettings,
    pub show_helpers: bool,
    committed_scene: Option<u32>,
    pending_scene: Option<u32>,
    // Independent of successful submission count: even an abandoned or invalid
    // prepare supersedes every previously issued PreparedViewCamera token.
    attempt: u64,
    backend: Option<u64>,
    last_output: Option<ViewOutput>,
    // Unlike a transient surface receipt, this frontier survives attempts
    // that acquire no image or abandon submission.
    last_submitted_scene_frame: Option<SceneFrameId>,
}

impl Default for ViewInstance {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewInstance {
    #[must_use]
    pub fn new() -> Self {
        Self {
            id: ViewId::new(),
            camera: CameraViewState::default(),
            camera_settings: ViewCameraSettings::default(),
            show_helpers: true,
            committed_scene: None,
            pending_scene: None,
            attempt: 0,
            backend: None,
            last_output: None,
            last_submitted_scene_frame: None,
        }
    }

    #[must_use]
    pub const fn id(&self) -> ViewId {
        self.id
    }

    /// Resolves an attempt from a sampled source and target extent. Neither
    /// this call nor output presentation advances the referenced scene.
    ///
    /// `scene_id` is the identity of the published scene frame. Only commit
    /// changes the successful scene binding; aborted rebinds preserve it.
    #[must_use]
    pub fn prepare(
        &mut self,
        sample: &CameraSample,
        scene_id: u32,
        width: u32,
        height: u32,
    ) -> Option<RenderCamera> {
        self.pending_scene = None;
        self.attempt = self.attempt.checked_add(1).expect("view attempt exhausted");
        // A Surface image belongs only to its presentation frame. Retained
        // images remain available if this new attempt fails before submission.
        if self
            .last_output
            .is_some_and(|output| output.kind == ViewOutputKind::SurfaceTransient)
        {
            self.last_output = None;
        }
        let settings = CameraViewSettings {
            width,
            height,
            projection_fit: self.camera_settings.projection_fit,
            aa_mode: self.camera_settings.aa_mode,
        };
        let mut camera = self.camera.prepare(sample, settings)?;
        if self.committed_scene != Some(scene_id) {
            camera.camera_cut = 1;
        }
        self.pending_scene = Some(scene_id);
        Some(camera.with_view_identity(self.id.as_u128()))
    }

    pub(crate) fn prepare_for_backend(
        &mut self,
        sample: &CameraSample,
        scene_id: u32,
        size: (u32, u32),
        backend: u64,
        target_generation: u64,
    ) -> Option<PreparedViewCamera> {
        self.bind_backend(backend);
        let camera = self.prepare(sample, scene_id, size.0, size.1)?;
        Some(PreparedViewCamera {
            camera,
            view_id: self.id,
            scene_id,
            backend,
            target_generation,
            attempt: self.attempt,
        })
    }

    /// Consume an opaque preparation before borrowing this view for encoding.
    /// Rejection of an older attempt must not cancel a newer pending camera.
    #[allow(clippy::needless_pass_by_value)] // Single-use capability; borrowing would permit replay.
    pub(crate) fn accept_prepared(
        &mut self,
        prepared: PreparedViewCamera,
        scene_id: u32,
        backend: u64,
        target_generation: u64,
    ) -> Option<RenderCamera> {
        let current_attempt = prepared.view_id == self.id
            && prepared.attempt == self.attempt
            && self.is_prepared_for(prepared.scene_id);
        if current_attempt
            && prepared.scene_id == scene_id
            && prepared.backend == backend
            && self.backend_matches(backend)
            && prepared.target_generation == target_generation
            && prepared.camera.camera_id == self.id.as_u128()
        {
            Some(prepared.camera)
        } else {
            if current_attempt {
                self.abandon();
            }
            None
        }
    }

    /// Called only after this attempt was successfully submitted to the GPU.
    pub fn commit(&mut self) -> bool {
        let Some(scene_id) = self.pending_scene.take() else {
            return false;
        };
        if !self.camera.commit() {
            return false;
        }
        self.committed_scene = Some(scene_id);
        true
    }

    /// Drops an unsubmitted attempt. Camera jitter and scene binding remain
    /// at their last successfully submitted values.
    pub fn abandon(&mut self) {
        self.pending_scene = None;
        self.camera.abandon();
    }

    /// Invalidates history, for example after a device or target replacement.
    pub fn invalidate(&mut self) {
        self.pending_scene = None;
        self.camera.invalidate();
        self.last_output = None;
        self.last_submitted_scene_frame = None;
    }

    /// Restarts jitter accumulation for reproducible offline images. The next
    /// attempt rejects GPU history. View/backend identity and the monotonic
    /// submission serial survive, so old output tokens cannot become current
    /// again when rendering the same published scene result.
    pub fn restart_sequence(&mut self) {
        self.camera.restart_sequence();
        self.committed_scene = None;
        self.pending_scene = None;
        self.last_output = None;
        self.last_submitted_scene_frame = None;
    }

    /// Associates this view with the backend that owns its GPU histories.
    /// Moving presentation regions does not change this binding. Call before
    /// preparing an attempt; moving to another backend rejects missing history.
    pub(crate) fn bind_backend(&mut self, identity: u64) {
        if self.backend != Some(identity) {
            self.invalidate();
            self.backend = Some(identity);
        }
    }

    pub(crate) fn backend_matches(&self, identity: u64) -> bool {
        self.backend == Some(identity)
    }

    pub(crate) fn is_prepared_for(&self, scene_id: u32) -> bool {
        self.pending_scene == Some(scene_id)
    }

    #[must_use]
    pub const fn committed_scene(&self) -> Option<u32> {
        self.committed_scene
    }

    /// Camera source used by the last successfully submitted view frame.
    #[must_use]
    pub fn camera_source_id(&self) -> Option<u128> {
        self.camera.camera_source_id()
    }

    #[must_use]
    pub const fn submission_serial(&self) -> u64 {
        self.camera.committed_frames()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) const fn last_submitted_scene_frame(&self) -> Option<SceneFrameId> {
        self.last_submitted_scene_frame
    }

    /// Last published output descriptor; it does not retain the GPU resource.
    #[must_use]
    pub const fn output(&self) -> Option<ViewOutput> {
        self.last_output
    }

    /// Publishes metadata for the submission just accepted by [`Self::commit`].
    /// The backend remains responsible for output ownership and generation.
    pub(crate) fn publish_output(
        &mut self,
        frame: SceneFrameId,
        generation: u64,
        width: u32,
        height: u32,
        kind: ViewOutputKind,
    ) {
        assert!(self.pending_scene.is_none() && self.submission_serial() > 0);
        assert_eq!(self.committed_scene, Some(frame.scene_id()));
        assert!(width > 0 && height > 0);
        self.last_submitted_scene_frame = Some(frame);
        self.last_output = Some(ViewOutput {
            view_id: self.id,
            scene_frame: frame,
            target_generation: generation,
            submission_serial: self.submission_serial(),
            width,
            height,
            kind,
        });
    }
}

/// Lifetime policy of the resource described by a [`ViewOutput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewOutputKind {
    /// Valid only while its acquired native Surface frame is being presented.
    SurfaceTransient,
    /// An image retained by the backend, potentially shared by presentations.
    /// Copying its descriptor alone does not extend the image's GPU lifetime.
    RetainedTexture,
}

/// Identity and dimensions of an already-submitted logical output.
///
/// This descriptor does not allocate a texture or add a rendering pass. A
/// direct Surface output is frame-local; retained image outputs may be shared
/// by several presentation regions. The backend owns those resource lifetimes
/// and increments `target_generation` on replacement, including same-size
/// replacement. Asynchronous input must match the view/target/submission and
/// validate its source scene publication before applying a result to a scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewOutput {
    pub view_id: ViewId,
    pub scene_frame: SceneFrameId,
    pub target_generation: u64,
    pub submission_serial: u64,
    pub width: u32,
    pub height: u32,
    pub kind: ViewOutputKind,
}

impl ViewOutput {
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.submission_serial > 0 && self.width > 0 && self.height > 0
    }

    /// Rejects stale output observations across resize/recreation or re-render.
    #[must_use]
    pub fn same_frame(self, other: Self) -> bool {
        self == other && self.is_valid()
    }
}

/// A rectangle in the presentation container's coordinate system. It may use
/// physical pixels or logical UI points; input must use the same units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportRect {
    pub min: Vec2,
    pub size: Vec2,
}

impl ViewportRect {
    #[must_use]
    pub const fn new(min: Vec2, size: Vec2) -> Self {
        Self { min, size }
    }

    #[must_use]
    pub fn is_valid(self) -> bool {
        self.min.is_finite() && self.size.is_finite() && self.size.cmpgt(Vec2::ZERO).all()
    }

    #[must_use]
    pub fn contains(self, position: Vec2) -> bool {
        self.is_valid()
            && position.is_finite()
            && position.cmpge(self.min).all()
            && position.cmplt(self.min + self.size).all()
    }
}

/// How an existing rendered image is placed in a presentation region.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PresentationFit {
    /// Preserve image aspect, leaving letterbox/pillarbox regions uncovered.
    #[default]
    Contain,
    /// Preserve aspect, crop to fill the region.
    Cover,
    /// Fill the region without preserving image aspect.
    Stretch,
}

/// A window-independent placement of an existing output, with input mapping.
/// Moving/resizing this rectangle never changes the view, camera or scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PresentationViewport {
    pub rect: ViewportRect,
    pub fit: PresentationFit,
}

impl PresentationViewport {
    #[must_use]
    pub const fn new(rect: ViewportRect, fit: PresentationFit) -> Self {
        Self { rect, fit }
    }

    /// The full image rectangle before clipping to the presentation region.
    /// `Contain` returns its inset image; `Cover` may extend outside the region.
    #[must_use]
    pub fn content_rect(self, output: ViewOutput) -> Option<ViewportRect> {
        if !self.rect.is_valid() || !output.is_valid() {
            return None;
        }
        let source_size = Vec2::new(output.width as f32, output.height as f32);
        let size = match self.fit {
            PresentationFit::Contain | PresentationFit::Cover => {
                let scale = self.rect.size / source_size;
                let scale = match self.fit {
                    PresentationFit::Contain => scale.min_element(),
                    _ => scale.max_element(),
                };
                source_size * scale
            }
            PresentationFit::Stretch => self.rect.size,
        };
        let rect = ViewportRect {
            min: self.rect.min + (self.rect.size - size) * 0.5,
            size,
        };
        rect.is_valid().then_some(rect)
    }

    /// Maps container coordinates to continuous output-pixel coordinates.
    /// Rejects letterbox regions, clipped pixels, invalid outputs, and input
    /// outside the presentation region. Pixel selection may floor the result.
    #[must_use]
    pub fn map_to_output(self, position: Vec2, output: ViewOutput) -> Option<Vec2> {
        let image = self.content_rect(output)?;
        if !self.rect.contains(position) || !image.contains(position) {
            return None;
        }
        Some(
            (position - image.min) / image.size
                * Vec2::new(output.width as f32, output.height as f32),
        )
    }
}

#[cfg(test)]
mod tests {
    use myth_scene::Camera;

    use super::*;

    fn frame_id() -> SceneFrameId {
        let mut scene = myth_scene::Scene::new();
        let frame = scene.publish_frame();
        frame.id()
    }

    fn output() -> ViewOutput {
        ViewOutput {
            view_id: ViewId::new(),
            scene_frame: frame_id(),
            target_generation: 1,
            submission_serial: 1,
            width: 800,
            height: 400,
            kind: ViewOutputKind::RetainedTexture,
        }
    }

    #[test]
    fn view_identity_is_independent_of_source_and_legacy_namespace() {
        let camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let mut a = ViewInstance::new();
        let mut b = ViewInstance::new();
        let ar = a.prepare(&camera.sample(), 1, 800, 400).unwrap();
        let br = b.prepare(&camera.sample(), 1, 400, 800).unwrap();
        assert_ne!(a.id(), b.id());
        assert_ne!(ar.camera_id, br.camera_id);
        assert_ne!(ar.camera_id, camera.uuid().as_u128());
    }

    #[test]
    fn superseded_preparation_cannot_commit_the_latest_camera_and_preserves_clip_mapping() {
        let first_camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let second_camera = Camera::new_perspective(40.0, 1.0, 0.1);
        let mut view = ViewInstance::new();
        let first = view
            .prepare_for_backend(&first_camera.sample(), 1, (64, 64), 10, 3)
            .unwrap();
        let mut second = view
            .prepare_for_backend(&second_camera.sample(), 1, (64, 64), 10, 3)
            .unwrap();
        let mapped =
            glam::Mat4::from_scale(glam::Vec3::new(0.5, 0.75, 1.0)) * second.projection_matrix;
        second.camera_mut().projection_matrix = mapped;

        assert!(view.accept_prepared(first, 1, 10, 3).is_none());
        assert!(view.is_prepared_for(1), "rejecting A must not cancel B");
        assert_eq!(view.submission_serial(), 0);
        let accepted = view.accept_prepared(second, 1, 10, 3).unwrap();
        assert_eq!(accepted.projection_matrix, mapped);
        assert!(view.commit());
        assert_eq!(
            view.camera_source_id(),
            Some(second_camera.uuid().as_u128())
        );
        assert_eq!(view.submission_serial(), 1);
    }

    #[test]
    fn cancellation_restart_and_invalid_preparation_do_not_revive_older_tokens() {
        let camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let sample = camera.sample();
        let mut view = ViewInstance::new();
        for cancellation in 0..5 {
            let token = view
                .prepare_for_backend(&sample, 1, (64, 64), 10, 3)
                .unwrap();
            match cancellation {
                0 => view.abandon(),
                1 => view.invalidate(),
                2 => view.restart_sequence(),
                3 => {
                    assert!(view.prepare(&sample, 1, 0, 64).is_none());
                }
                _ => {
                    view.bind_backend(20);
                    view.bind_backend(10);
                }
            }
            assert!(view.accept_prepared(token, 1, 10, 3).is_none());
            assert!(!view.commit());
            assert_eq!(view.submission_serial(), 0);
        }

        let old = view
            .prepare_for_backend(&sample, 1, (64, 64), 10, 3)
            .unwrap();
        view.restart_sequence();
        let new = view
            .prepare_for_backend(&sample, 1, (64, 64), 10, 3)
            .unwrap();
        assert!(view.accept_prepared(old, 1, 10, 3).is_none());
        assert!(view.accept_prepared(new, 1, 10, 3).is_some());
        assert!(view.commit());
    }

    #[test]
    fn prepared_camera_rejects_other_views_scenes_and_changed_render_identity() {
        let sample = Camera::new_perspective(60.0, 1.0, 0.1).sample();
        let mut first = ViewInstance::new();
        let mut second = ViewInstance::new();
        let a = first
            .prepare_for_backend(&sample, 1, (64, 64), 10, 3)
            .unwrap();
        let b = second
            .prepare_for_backend(&sample, 1, (64, 64), 10, 3)
            .unwrap();
        assert!(first.accept_prepared(b, 1, 10, 3).is_none());
        assert!(first.accept_prepared(a, 1, 10, 3).is_some());
        assert!(first.commit());

        let wrong_scene = first
            .prepare_for_backend(&sample, 1, (64, 64), 10, 3)
            .unwrap();
        assert!(first.accept_prepared(wrong_scene, 2, 10, 3).is_none());
        assert!(!first.commit());
        let mut changed_id = first
            .prepare_for_backend(&sample, 1, (64, 64), 10, 3)
            .unwrap();
        changed_id.camera_id = second.id().as_u128();
        assert!(first.accept_prepared(changed_id, 1, 10, 3).is_none());
        assert!(!first.commit());
        assert_eq!(first.submission_serial(), 1);
    }

    #[test]
    fn aborted_scene_rebind_and_failed_output_do_not_commit_view_state() {
        let camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let mut view = ViewInstance::new();
        let _ = view.prepare(&camera.sample(), 1, 64, 64).unwrap();
        assert!(view.commit());
        assert_eq!(
            view.prepare(&camera.sample(), 2, 64, 64)
                .unwrap()
                .camera_cut,
            1
        );
        view.abandon();
        assert_eq!(view.committed_scene(), Some(1));
        assert_eq!(view.submission_serial(), 1);
        assert_eq!(
            view.prepare(&camera.sample(), 1, 64, 64)
                .unwrap()
                .camera_cut,
            0
        );
        assert!(view.prepare(&camera.sample(), 2, 0, 64).is_none());
        assert!(!view.commit());
        assert_eq!(view.submission_serial(), 1);
    }

    #[test]
    fn backend_changes_reject_history_and_invalidate_output() {
        let camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let mut view = ViewInstance::new();
        let frame = frame_id();
        let scene_id = frame.scene_id();
        view.bind_backend(10);
        let _ = view.prepare(&camera.sample(), scene_id, 64, 64).unwrap();
        assert!(view.commit());
        view.publish_output(frame, 1, 64, 64, ViewOutputKind::RetainedTexture);
        let retained = view.output().unwrap();
        view.bind_backend(10);
        assert_eq!(
            view.prepare(&camera.sample(), scene_id, 64, 64)
                .unwrap()
                .camera_cut,
            0
        );
        view.abandon();
        assert_eq!(view.output(), Some(retained));
        view.bind_backend(20);
        assert!(view.output().is_none());
        assert_eq!(
            view.prepare(&camera.sample(), scene_id, 64, 64)
                .unwrap()
                .camera_cut,
            1
        );
        assert!(view.commit());
        view.publish_output(frame, 2, 64, 64, ViewOutputKind::RetainedTexture);
        assert!(!view.output().unwrap().same_frame(retained));
    }

    #[test]
    fn surface_output_is_not_retained_across_rendering_attempts() {
        let camera = Camera::new_perspective(60.0, 1.0, 0.1);
        let mut view = ViewInstance::new();
        let frame = frame_id();
        let scene_id = frame.scene_id();
        let _ = view.prepare(&camera.sample(), scene_id, 64, 64).unwrap();
        assert!(view.commit());
        view.publish_output(frame, 1, 64, 64, ViewOutputKind::SurfaceTransient);
        assert!(view.output().is_some());
        let _ = view.prepare(&camera.sample(), scene_id, 64, 64).unwrap();
        view.abandon();
        assert!(view.output().is_none());
        assert_eq!(view.submission_serial(), 1);
        assert_eq!(view.last_submitted_scene_frame, Some(frame));
        view.restart_sequence();
        assert!(view.last_submitted_scene_frame.is_none());
        assert_eq!(view.submission_serial(), 1);
    }

    #[test]
    fn offline_restart_repeats_jitter_without_reusing_output_identity() {
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::taa());
        let mut view = ViewInstance::new();
        let identity = view.id();
        view.bind_backend(10);
        let frame = frame_id();
        let first = view
            .prepare(&camera.sample(), frame.scene_id(), 64, 64)
            .unwrap();
        assert!(view.commit());
        view.publish_output(frame, 1, 64, 64, ViewOutputKind::RetainedTexture);
        let first_output = view.output().unwrap();
        let second = view
            .prepare(&camera.sample(), frame.scene_id(), 64, 64)
            .unwrap();
        assert_ne!(first.jitter, second.jitter);
        assert!(view.commit());
        view.restart_sequence();
        assert_eq!(view.id(), identity);
        assert!(view.backend_matches(10));
        assert!(!view.is_prepared_for(frame.scene_id()));
        assert!(view.committed_scene().is_none());
        assert!(view.output().is_none());
        let restarted = view
            .prepare(&camera.sample(), frame.scene_id(), 64, 64)
            .unwrap();
        assert_eq!(restarted.jitter, first.jitter);
        assert_eq!(restarted.camera_cut, 1);
        assert!(view.commit());
        assert_eq!(view.submission_serial(), 3);
        view.publish_output(frame, 1, 64, 64, ViewOutputKind::RetainedTexture);
        assert!(!view.output().unwrap().same_frame(first_output));
    }

    #[test]
    fn two_presentations_reuse_output_and_reject_letterbox_input() {
        let image = output();
        let first = PresentationViewport::new(
            ViewportRect::new(Vec2::ZERO, Vec2::splat(400.0)),
            PresentationFit::Contain,
        );
        let second = PresentationViewport::new(
            ViewportRect::new(Vec2::new(20.0, 40.0), Vec2::new(200.0, 100.0)),
            PresentationFit::Contain,
        );
        assert!(first.map_to_output(Vec2::new(200.0, 50.0), image).is_none());
        assert_eq!(
            first.map_to_output(Vec2::new(200.0, 200.0), image),
            Some(Vec2::new(400.0, 200.0))
        );
        assert_eq!(
            second.map_to_output(Vec2::new(120.0, 90.0), image),
            Some(Vec2::new(400.0, 200.0))
        );
        assert!(image.same_frame(image));
        let stale = ViewOutput {
            target_generation: 2,
            ..image
        };
        assert!(!image.same_frame(stale));
        let another_scene = ViewOutput {
            scene_frame: frame_id(),
            ..image
        };
        assert!(!image.same_frame(another_scene));
    }

    #[test]
    fn crop_and_stretch_input_respect_the_actual_image_mapping() {
        let image = output();
        let rect = ViewportRect::new(Vec2::new(10.0, 20.0), Vec2::splat(400.0));
        let cover = PresentationViewport::new(rect, PresentationFit::Cover);
        assert_eq!(
            cover.map_to_output(rect.min, image),
            Some(Vec2::new(200.0, 0.0))
        );
        assert!(cover.map_to_output(Vec2::new(0.0, 200.0), image).is_none());
        let stretch = PresentationViewport::new(rect, PresentationFit::Stretch);
        assert_eq!(
            stretch.map_to_output(Vec2::new(210.0, 120.0), image),
            Some(Vec2::new(400.0, 100.0))
        );
        assert!(stretch.map_to_output(rect.min + rect.size, image).is_none());
        assert!(
            stretch
                .map_to_output(Vec2::splat(f32::NAN), image)
                .is_none()
        );
        let invalid = ViewOutput {
            submission_serial: 0,
            ..image
        };
        assert!(stretch.content_rect(invalid).is_none());
    }
}
