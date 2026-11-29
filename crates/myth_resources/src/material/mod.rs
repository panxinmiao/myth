mod phong;
mod physical;
#[cfg(feature = "terrain")]
mod terrain;
mod unlit;
use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};

pub use phong::{PhongMaterial, PhongUniforms};
pub use physical::{PhysicalFeatures, PhysicalMaterial, PhysicalUniforms};
#[cfg(feature = "terrain")]
pub use terrain::{TerrainMaterial, TerrainMaterialTextures, TerrainPbrUniforms};
pub use unlit::{UnlitMaterial, UnlitUniforms};

use std::{
    any::Any,
    borrow::Cow,
    ops::Deref,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::TextureHandle;
use crate::buffer::BufferRef;
use crate::builder::ResourceBuilder;
use crate::shader_defines::ShaderDefines;
use crate::texture::TextureSource;
use crate::uniforms::Mat3Uniform;
use glam::{Vec2, Vec4};
use uuid::Uuid;

// ============================================================================
// TextureSlot Architecture
// ============================================================================

/// UV texture transformation parameters.
///
/// Defines offset, rotation, and scale transformations applied to
/// texture coordinates before sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextureTransform {
    /// UV offset (translation)
    pub offset: Vec2,
    /// Rotation angle in radians
    pub rotation: f32,
    /// UV scale factor
    pub scale: Vec2,
}

impl Default for TextureTransform {
    #[inline]
    fn default() -> Self {
        Self {
            offset: Vec2::ZERO,
            rotation: 0.0,
            scale: Vec2::ONE,
        }
    }
}

/// A texture slot that holds a texture reference and its UV transformation.
///
/// This is the primary way materials reference textures. Each slot can optionally
/// contain a texture handle and UV transformation parameters.
///
/// # Example
///
/// ```rust,ignore
/// // Create a slot with a texture
/// let slot = TextureSlot::new(texture_handle);
///
/// // Create a slot with custom transform
/// let slot = TextureSlot::with_transform(texture_handle, TextureTransform {
///     offset: Vec2::new(0.5, 0.0),
///     rotation: 0.0,
///     scale: Vec2::ONE,
/// });
/// ```
#[derive(Clone, Debug, Default)]
pub struct TextureSlot {
    /// The texture handle (None if no texture is assigned)
    pub texture: Option<TextureHandle>,
    /// UV transformation applied to this texture
    pub transform: TextureTransform,
    /// UV channel index (for meshes with multiple UV sets)
    pub channel: u8,
}

impl TextureSlot {
    /// Creates a new texture slot with default transform.
    #[inline]
    #[must_use]
    pub fn new(handle: TextureHandle) -> Self {
        Self {
            texture: Some(handle),
            transform: TextureTransform::default(),
            channel: 0,
        }
    }

    /// Creates a new texture slot with a custom transform.
    #[inline]
    #[must_use]
    pub fn with_transform(handle: TextureHandle, transform: TextureTransform) -> Self {
        Self {
            texture: Some(handle),
            transform,
            channel: 0,
        }
    }

    /// Computes the UV transformation matrix (3x3).
    ///
    /// Transform order: Translate * Rotate * Scale
    ///
    /// The resulting matrix is in column-major order for WGSL compatibility.
    #[inline]
    #[must_use]
    pub fn compute_matrix(&self) -> Mat3Uniform {
        let (s, c) = (-self.transform.rotation).sin_cos();
        let sx = self.transform.scale.x;
        let sy = self.transform.scale.y;

        // Column-major matrix:
        // | sx*c   -sy*s   tx |
        // | sx*s    sy*c   ty |
        // |  0       0      1 |
        Mat3Uniform::from_cols_array(&[
            sx * c,
            sx * s,
            0.0,
            -sy * s,
            sy * c,
            0.0,
            self.transform.offset.x,
            self.transform.offset.y,
            1.0,
        ])
    }

    #[inline]
    #[must_use]
    pub fn is_some(&self) -> bool {
        self.texture.is_some()
    }

    #[inline]
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.texture.is_none()
    }

    /// Sets the texture handle.
    #[inline]
    pub fn set_texture(&mut self, handle: Option<TextureHandle>) {
        self.texture = handle;
    }
}

// ============================================================================
// TextureSlotGuard - Texture Slot Modification Guard
// ============================================================================

/// RAII guard for texture slot modifications.
///
/// When the texture presence state changes (affecting shader macros),
/// automatically increments the material version number.
///
/// This ensures pipeline cache invalidation when textures are added or removed.
pub struct TextureSlotGuard<'a> {
    slot: &'a mut TextureSlot,
    version: &'a mut u64,
    was_some: bool,
}

impl<'a> TextureSlotGuard<'a> {
    /// Creates a new texture slot guard.
    #[inline]
    pub fn new(slot: &'a mut TextureSlot, version: &'a mut u64) -> Self {
        let was_some = slot.texture.is_some();
        Self {
            slot,
            version,
            was_some,
        }
    }
}

impl std::ops::Deref for TextureSlotGuard<'_> {
    type Target = TextureSlot;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.slot
    }
}

impl std::ops::DerefMut for TextureSlotGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slot
    }
}

impl Drop for TextureSlotGuard<'_> {
    fn drop(&mut self) {
        let is_some = self.slot.texture.is_some();
        if self.was_some != is_some {
            *self.version = self.version.wrapping_add(1);
        }
    }
}

impl From<TextureHandle> for TextureSlot {
    #[inline]
    fn from(handle: TextureHandle) -> Self {
        Self::new(handle)
    }
}

impl From<Option<TextureHandle>> for TextureSlot {
    #[inline]
    fn from(opt: Option<TextureHandle>) -> Self {
        Self {
            texture: opt,
            transform: TextureTransform::default(),
            channel: 0,
        }
    }
}

impl From<TextureSource> for TextureSlot {
    #[inline]
    fn from(source: TextureSource) -> Self {
        match source {
            TextureSource::Asset(handle) => Self::new(handle),
            TextureSource::Attachment(_, _) => Self::default(),
        }
    }
}

impl From<Option<TextureSource>> for TextureSlot {
    #[inline]
    fn from(opt: Option<TextureSource>) -> Self {
        match opt {
            Some(TextureSource::Asset(handle)) => Self::new(handle),
            _ => Self::default(),
        }
    }
}

// ============================================================================
// Material publication protocol
// ============================================================================

type MaterialRegistration =
    std::sync::Weak<crate::asset_changes::AssetRegistration<crate::MaterialHandle>>;

/// Per-material gate that makes a render snapshot coherent across the
/// material's independently locked settings, texture, feature, and uniform
/// state.
///
/// Mutation APIs take the write side before touching any component lock. The
/// renderer takes the read side only while copying the immutable CPU recipe it
/// needs for a frame, and must release it before performing GPU work. Keeping
/// this gate on each material avoids a resource-manager-wide lock and lets
/// unrelated materials publish concurrently.
///
/// Custom [`RenderableMaterialTrait`] implementations must store exactly one
/// gate per material instance. Every operation that can affect rendering must
/// take [`Self::write`] before acquiring its component locks. A completed
/// topology or pipeline-state change must publish its epoch with
/// [`MaterialPublicationWriteGuard::publish_epoch`]. Readers pair that Release
/// with [`MaterialPublicationReadGuard::acquire_epoch`]. `Clone` and `Default`
/// implementations must create a fresh gate for the new logical material;
/// separate material instances must never share a publication domain.
#[derive(Default)]
pub struct MaterialPublicationGate {
    lock: RwLock<()>,
    registrations: std::sync::OnceLock<parking_lot::Mutex<Vec<MaterialRegistration>>>,
    // Even values identify completed publication windows; odd values mean a
    // writer may be changing any component, including uniform-only state.
    revision: AtomicU64,
}

impl std::fmt::Debug for MaterialPublicationGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never try to acquire the gate from Debug: formatting a material from
        // inside one of its mutation transactions must remain non-reentrant.
        f.debug_struct("MaterialPublicationGate")
            .finish_non_exhaustive()
    }
}

impl MaterialPublicationGate {
    /// Creates an independent publication domain for one material instance.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            lock: RwLock::new(()),
            registrations: std::sync::OnceLock::new(),
            revision: AtomicU64::new(0),
        }
    }

    /// Bind a live storage registration without taking a material component lock.
    pub fn observe(&self, slot: MaterialRegistration) {
        let mut slots = self.registrations.get_or_init(Default::default).lock();
        slots.retain(|old| old.strong_count() != 0);
        slots.push(slot);
    }

    fn notify_registrations(&self) {
        if let Some(slots) = self.registrations.get() {
            slots.lock().retain(|slot| {
                if let Some(slot) = slot.upgrade() {
                    slot.changed();
                    true
                } else {
                    false
                }
            });
        }
    }

    /// Observes a completed publication revision without acquiring a lock.
    ///
    /// `None` means a writer is active. A later writer can invalidate a `Some`
    /// observation immediately; use it only to revalidate a cache whose values
    /// and revision were captured together under [`Self::read`]. The revision
    /// covers every write transaction, even one that leaves values unchanged,
    /// and is independent of the material's pipeline epoch.
    #[inline]
    #[must_use]
    pub fn idle_revision(&self) -> Option<u64> {
        let revision = self.revision.load(Ordering::Acquire);
        (revision & 1 == 0).then_some(revision)
    }

    /// Waits for any in-flight mutation and enters a coherent read window.
    #[inline]
    #[must_use]
    pub fn read(&self) -> MaterialPublicationReadGuard<'_> {
        MaterialPublicationReadGuard {
            _guard: self.lock.read(),
            revision: &self.revision,
        }
    }

    /// Enters a coherent read window without blocking a render worker.
    ///
    /// A `None` result means a writer is publishing and the caller should
    /// fail closed or retry at a higher-level scheduling boundary.
    #[inline]
    #[must_use]
    pub fn try_read(&self) -> Option<MaterialPublicationReadGuard<'_>> {
        self.lock
            .try_read()
            .map(|guard| MaterialPublicationReadGuard {
                _guard: guard,
                revision: &self.revision,
            })
    }

    /// Begins one material mutation transaction.
    ///
    /// Component locks must always be acquired after this guard. Mutation
    /// code must not call another public material mutator while it is held;
    /// composite operations should instead mutate their component state
    /// directly inside this single transaction.
    #[inline]
    #[must_use]
    pub fn write(&self) -> MaterialPublicationWriteGuard<'_> {
        let guard = self.lock.write();
        let completed_revision = self
            .revision
            .load(Ordering::Relaxed)
            .checked_add(2)
            .expect("material publication revision exhausted");
        // Acquire prevents component work from moving before the active-writer
        // marker. The exclusive lock serializes all revision transitions.
        self.revision.fetch_add(1, Ordering::AcqRel);
        self.notify_registrations();
        MaterialPublicationWriteGuard {
            _guard: guard,
            gate: self,
            completed_revision,
        }
    }
}

/// Read side of a coherent material publication window.
pub struct MaterialPublicationReadGuard<'a> {
    _guard: RwLockReadGuard<'a, ()>,
    revision: &'a AtomicU64,
}

impl MaterialPublicationReadGuard<'_> {
    /// Revision corresponding to component values read while this guard is held.
    #[inline]
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    /// Acquires the epoch paired with a writer's Release publication.
    #[inline]
    #[must_use]
    pub fn acquire_epoch(&self, epoch: &AtomicU64) -> u64 {
        epoch.load(Ordering::Acquire)
    }
}

/// Write side of a coherent material publication transaction.
pub struct MaterialPublicationWriteGuard<'a> {
    _guard: RwLockWriteGuard<'a, ()>,
    gate: &'a MaterialPublicationGate,
    completed_revision: u64,
}

impl MaterialPublicationWriteGuard<'_> {
    /// Publishes a completed topology or pipeline-state mutation.
    #[inline]
    pub fn publish_epoch(&self, epoch: &AtomicU64) {
        epoch.fetch_add(1, Ordering::Release);
    }
}

impl Drop for MaterialPublicationWriteGuard<'_> {
    fn drop(&mut self) {
        // Component guards must finalize before this guard. Publish the new
        // revision before unlocking so the next writer always starts from an
        // even revision; the component state is already complete at this point.
        self.gate
            .revision
            .store(self.completed_revision, Ordering::Release);
        self.gate.notify_registrations();
    }
}

/// Publication-aware uniform guard returned by generated material APIs.
///
/// Field order is intentional: the CPU buffer guard (and therefore its
/// content-version update) is dropped before the outer publication guard.
#[doc(hidden)]
pub struct MaterialUniformGuard<'a, T>
where
    T: crate::buffer::GpuData + Clone + PartialEq,
{
    guard: crate::buffer::CheckedBufferGuard<'a, T>,
    _publication: MaterialPublicationWriteGuard<'a>,
}

impl<'a, T> MaterialUniformGuard<'a, T>
where
    T: crate::buffer::GpuData + Clone + PartialEq,
{
    #[doc(hidden)]
    #[inline]
    pub fn new(
        publication: MaterialPublicationWriteGuard<'a>,
        guard: crate::buffer::CheckedBufferGuard<'a, T>,
    ) -> Self {
        Self {
            guard,
            _publication: publication,
        }
    }
}

impl<T> std::ops::Deref for MaterialUniformGuard<'_, T>
where
    T: crate::buffer::GpuData + Clone + PartialEq,
{
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl<T> std::ops::DerefMut for MaterialUniformGuard<'_, T>
where
    T: crate::buffer::GpuData + Clone + PartialEq,
{
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

#[cfg(test)]
mod publication_tests {
    use super::*;

    #[test]
    fn publication_gate_fails_fast_while_writing_and_acquires_epoch_after_publish() {
        let gate = MaterialPublicationGate::new();
        let epoch = AtomicU64::new(7);
        let initial_revision = gate.idle_revision().expect("new gate is idle");

        let writer = gate.write();
        assert!(gate.try_read().is_none());
        assert_eq!(gate.idle_revision(), None);
        writer.publish_epoch(&epoch);
        drop(writer);

        let reader = gate
            .try_read()
            .expect("published material should be readable");
        assert_eq!(reader.acquire_epoch(&epoch), 8);
        assert_eq!(reader.revision(), initial_revision + 2);
        assert_eq!(gate.idle_revision(), Some(reader.revision()));
    }

    #[test]
    fn material_uniform_guard_releases_after_buffer_version_is_committed() {
        let gate = MaterialPublicationGate::new();
        let uniforms = crate::buffer::CpuBuffer::new(
            vec![1_u32],
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            Some("publication guard drop-order test"),
        );

        let publication = gate.write();
        let buffer = uniforms.write_checked();
        let mut guard = MaterialUniformGuard::new(publication, buffer);
        guard[0] = 2;
        assert!(gate.try_read().is_none());
        assert_eq!(gate.idle_revision(), None);
        drop(guard);

        let reader = gate
            .try_read()
            .expect("publication gate must release after the buffer guard");
        assert_eq!(uniforms.version(), 1);
        assert_eq!(uniforms.read()[0], 2);
        assert_eq!(reader.revision(), 2);
        assert_eq!(gate.idle_revision(), Some(reader.revision()));
    }

    #[test]
    fn cloned_generated_material_owns_an_independent_gate() {
        let source = UnlitMaterial::default();
        let cloned = source.clone();
        let _source_writer = source.publication_gate().write();

        assert!(source.publication_gate().try_read().is_none());
        assert!(cloned.publication_gate().try_read().is_some());
    }

    #[test]
    fn publication_gate_debug_does_not_reenter_its_lock() {
        let gate = std::sync::Arc::new(MaterialPublicationGate::new());
        let writer = gate.write();
        let debug_gate = std::sync::Arc::clone(&gate);
        let (completed, completion) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            let _formatted = format!("{debug_gate:?}");
            completed
                .send(())
                .expect("Debug completion receiver disappeared");
        });

        let result = completion.recv_timeout(std::time::Duration::from_secs(5));
        // Release before joining so a Debug implementation that waits on the
        // gate can finish and report a failure instead of hanging the suite.
        drop(writer);
        worker.join().expect("Debug worker panicked");
        result.expect("Debug must complete while the publication writer is held");
    }

    #[test]
    fn generated_try_configure_commits_only_a_successful_candidate() {
        let material = UnlitMaterial::default();
        let texture = TextureHandle::system_reserved(7);
        let initial_epoch = material.version();

        let failed: std::result::Result<(), ()> = material.try_configure_map(|slot| {
            slot.texture = Some(texture);
            Err(())
        });
        assert!(failed.is_err());
        assert_eq!(material.map(), None);
        assert_eq!(material.version(), initial_epoch);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: std::result::Result<(), ()> = material.try_configure_map(|slot| {
                slot.texture = Some(texture);
                panic!("candidate mutation must not leak");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(material.map(), None);
        assert_eq!(material.version(), initial_epoch);

        material
            .try_configure_map(|slot| {
                slot.texture = Some(texture);
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(material.map(), Some(texture));
        assert_eq!(material.version(), initial_epoch + 1);
    }
}

/// Base trait for all material types.
///
/// This is the user-facing interface for materials. For everyday use,
/// simply treat materials as `dyn Material`.
///
/// # Note
///
/// Users typically don't need to implement this trait directly.
/// Use the built-in material types or implement [`RenderableMaterialTrait`]
/// for custom materials.
pub trait MaterialTrait: Any + Send + Sync + std::fmt::Debug {
    /// Returns self as `Any` for downcasting.
    fn as_any(&self) -> &dyn Any;
    /// Returns mutable self as `Any` for downcasting.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Selects how a material-provided shader source is composed by the renderer.
#[derive(PartialEq, Eq, Clone, Debug, Copy, Default, Hash)]
pub enum ShaderTemplateMode {
    /// The embedded source is a complete WGSL template and is rendered as-is.
    #[default]
    Template,
    /// The embedded source is only the material-specific body.
    ///
    /// The renderer wraps it with the standard geometry-material template prelude,
    /// including vertex input, bindings, and core vertex/fragment outputs.
    MaterialBody,
}

/// Exact warm-path stamp for the canonical binding shape generated by
/// [`myth_material`](myth_macros::myth_material).
///
/// Hand-written material implementations return `None` by default and retain
/// the fully generic binding-discovery path. Generated materials contain only
/// their canonical uniform plus texture slots, so the renderer can prove a
/// resident bind group current from this stamp and exact texture tokens
/// without rebuilding a [`ResourceBuilder`] every frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CanonicalMaterialBindingStamp {
    pub topology_epoch: u64,
    pub uniform: crate::buffer::CpuBufferStamp,
}

/// Opt-in binding shape: the primary uniform, visited textures, then these
/// ordered shared storage buffers. Names, layout and binding order must remain
/// fixed for the topology epoch. Shared content generations may advance alone.
/// Snapshots retain immutable payloads only for the render attempt.
#[derive(Clone)]
pub struct SharedStorageMaterialBindingSnapshot {
    pub primary: CanonicalMaterialBindingStamp,
    pub storage: smallvec::SmallVec<[crate::SharedBufferSnapshot; 2]>,
}

impl SharedStorageMaterialBindingSnapshot {
    #[must_use]
    pub fn new(
        primary: CanonicalMaterialBindingStamp,
        storage: impl IntoIterator<Item = crate::SharedBufferSnapshot>,
    ) -> Self {
        Self {
            primary,
            storage: storage.into_iter().collect(),
        }
    }
}

/// Ordered storage-buffer owners bound by a material. Until its publication
/// revision changes, only these owners may independently update binding data.
/// Each owner supplies its current generation at view extraction.
pub struct SharedStorageMaterialSources<'a> {
    pub primary: CanonicalMaterialBindingStamp,
    pub storage: smallvec::SmallVec<[&'a crate::SharedBuffer; 2]>,
}

impl<'a> SharedStorageMaterialSources<'a> {
    #[must_use]
    pub fn new(
        primary: CanonicalMaterialBindingStamp,
        storage: impl IntoIterator<Item = &'a crate::SharedBuffer>,
    ) -> Self {
        Self {
            primary,
            storage: storage.into_iter().collect(),
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> SharedStorageMaterialBindingSnapshot {
        SharedStorageMaterialBindingSnapshot::new(
            self.primary,
            self.storage.iter().map(|owner| owner.snapshot()),
        )
    }
}

/// Advanced rendering interface for materials.
///
/// This trait is for internal use by the rendering system and for implementing
/// custom material types. Regular users don't need to import it directly.
///
/// # Implementing custom materials
///
/// 1. Implement [`MaterialTrait`] for basic type support.
/// 2. Implement this trait for rendering capabilities.
/// 3. Store one [`MaterialPublicationGate`] and return it from
///    [`RenderableMaterialTrait::publication_gate`].
/// 4. Put every rendering-relevant mutation behind the gate's write side.
/// 5. Define the uniform struct with `#[repr(C)]` and `bytemuck`.
/// 6. Create a corresponding shader template.
///
/// See `PhysicalMaterial` for a reference implementation.
///
/// # Read-callback locking contract
///
/// The renderer invokes this trait's state-reading callbacks while it already
/// owns `publication_gate().try_read()`. Implementations may take their private
/// component locks, but must not acquire the publication gate again, enter
/// AssetStorage, or invoke unrelated user callbacks. In particular, a recursive
/// publication read can deadlock when a writer is queued. `visit_textures` and
/// `with_uniform_bytes` must invoke only the renderer-provided visitor while the
/// component borrow is valid.
pub trait RenderableMaterialTrait: MaterialTrait {
    /// Creates a material from its generated defaults.
    #[must_use]
    fn new() -> Self
    where
        Self: Default + Sized,
    {
        Self::default()
    }

    /// Returns the shader template name.
    fn shader_name(&self) -> &'static str;
    /// Returns an embedded shader template for lazy registration.
    ///
    /// Built-in materials use engine-managed templates and therefore return `None`.
    fn shader_template(&self) -> Option<&'static str> {
        None
    }
    /// Describes how the embedded shader source should be interpreted.
    fn shader_template_mode(&self) -> ShaderTemplateMode {
        ShaderTemplateMode::Template
    }
    /// Optional full shader template for depth, shadow and outline coverage.
    ///
    /// The template receives the same material bindings and defines as the
    /// color pass, plus `IS_PREPASS` or `SHADOW_PASS`. It must implement the
    /// standard depth-prepass output contract (including optional normal,
    /// feature-ID and velocity targets). This keeps procedural or multi-map
    /// cutouts identical in every pass. `None` uses the built-in depth shader.
    fn depth_shader_template(&self) -> Option<&'static str> {
        None
    }
    /// Both shader paths produce identical vertex positions, fragment depths and
    /// coverage for opaque single-sample rendering. Custom materials opt in;
    /// blending, color masks and depth state are checked independently.
    fn supports_forward_opaque_depth(&self) -> bool {
        false
    }
    /// Opts a custom material into independent view extraction for supported
    /// opaque and blended draws.
    ///
    /// Its complete material state must be captured through this trait under
    /// the publication gate. Bindings may use the material's owned primary
    /// uniform, asset textures, and read-only shared storage. For shared
    /// storage, report the exact ordered tail via
    /// [`Self::shared_storage_binding_snapshot`]. Publish correlated shared
    /// buffers together before extracting views. The renderer validates the
    /// binding shape and rejects mixed generations of a shared owner in a batch.
    fn supports_extracted_rendering(&self) -> bool {
        false
    }
    /// The opaque shader only emits depth 0 (the reverse-Z far plane). A
    /// non-writing GreaterEqual background can be drawn amid depth producers.
    fn is_opaque_far_background(&self) -> bool {
        false
    }
    /// Returns this material's publication gate.
    ///
    /// Custom materials must return the same per-instance gate for their
    /// entire lifetime. All rendering-relevant mutation must hold its write
    /// side; the renderer uses `try_read()` to capture a coherent immutable
    /// recipe without blocking.
    fn publication_gate(&self) -> &MaterialPublicationGate;
    /// Returns the material version (used for cache invalidation).
    ///
    /// This must be a non-blocking Acquire epoch read. The
    /// renderer may call it while holding a bounded asset-publication read
    /// guard, so implementations must not acquire locks, re-enter asset
    /// storage, or run user callbacks here.
    fn version(&self) -> u64;
    /// Returns shader macro definitions based on current material state.
    fn shader_defines(&self) -> ShaderDefines;
    /// Returns material rendering settings.
    fn settings(&self) -> MaterialSettings;

    /// Optional main-view raster/order policy. Capture and mutation obey the
    /// same publication gate and epoch as settings; existing implementations
    /// retain the ordinary reverse-Z and radial-distance ordering defaults.
    fn pipeline_overrides(&self) -> MaterialPipelineOverrides {
        MaterialPipelineOverrides::default()
    }

    /// Visits all textures used by this material.
    fn visit_textures(&self, visitor: &mut dyn FnMut(&TextureSource));
    /// Defines GPU resource bindings for this material.
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>);
    /// Returns a reference to the uniform buffer.
    fn uniform_buffer(&self) -> BufferRef;
    /// Provides uniform data bytes to the callback.
    fn with_uniform_bytes(&self, f: &mut dyn FnMut(&[u8]));

    /// Returns an exact canonical binding stamp when this implementation's
    /// complete buffer topology is the generated material uniform followed by
    /// the texture sequence reported by [`Self::visit_textures`].
    ///
    /// Custom implementations deliberately default to `None`: additional
    /// buffers may change independently and must be rediscovered through the
    /// generic recipe on every live preparation.
    fn canonical_binding_stamp(&self) -> Option<CanonicalMaterialBindingStamp> {
        None
    }

    /// Independent opt-in for the shared-storage shape. Returning a snapshot
    /// does not opt into or weaken the original canonical binding contract.
    fn shared_storage_binding_snapshot(&self) -> Option<SharedStorageMaterialBindingSnapshot> {
        self.shared_storage_sources()
            .map(|sources| sources.snapshot())
    }

    /// Declares all external storage owners in binding order. Changing any
    /// owner, the primary uniform, or the binding layout requires publishing a
    /// material edit. Storage content and length are published by each owner.
    fn shared_storage_sources(&self) -> Option<SharedStorageMaterialSources<'_>> {
        None
    }

    /// Opt into deduplicating immutable primary uniforms and physical bindings
    /// between recognized shared-storage materials. Logical owners, publication
    /// gates and versions remain independent; other binding shapes stay private.
    ///
    /// Initial captures can share immediately. An edit first tries an existing
    /// exact value, otherwise it uses a private writable range. A settled private
    /// owner is later recaptured once under its publication gate to rejoin the
    /// immutable pool. The settling interval is renderer policy, not an API
    /// guarantee. This hint does not change material mutation or drawing order.
    fn share_material_binding_snapshot(&self) -> bool {
        false
    }

    fn extra_defines(&self, _defines: &mut ShaderDefines) {
        // Default implementation does nothing
    }
}

/// Face culling mode for rendering.
#[derive(PartialEq, Eq, Clone, Debug, Copy)]
pub enum Side {
    /// Render only front faces (counter-clockwise winding)
    Front,
    /// Render only back faces (clockwise winding)
    Back,
    /// Render both faces (no culling)
    Double,
}

/// Alpha blending mode for transparency handling.
#[derive(PartialEq, Clone, Debug, Copy)]
pub enum AlphaMode {
    /// Fully opaque, no transparency
    Opaque,
    /// Alpha cutoff (discard pixels below threshold)
    Mask,
    /// Standard alpha blending
    Blend,
    /// Blend with alpha cutoff (discard pixels below threshold)
    BlendMask,
}

/// Material render state settings.
///
/// These settings affect the GPU pipeline configuration and may
/// cause pipeline cache misses when changed.
#[derive(PartialEq, Clone, Debug, Copy)]
pub struct MaterialSettings {
    /// Alpha blending mode
    pub alpha_mode: AlphaMode,
    /// Explicit color/alpha blend factors. `None` derives blending from
    /// `alpha_mode`; set `alpha_mode` to `Blend` for transparent ordering.
    pub blend_state: Option<wgpu::BlendState>,
    /// Whether to enable alpha-to-coverage (MSAA only, typically derived from alpha_mode)
    pub alpha_to_coverage: bool, // Whether to enable alpha-to-coverage (MSAA only, typically derived from alpha_mode)
    /// Whether to write to depth buffer
    pub depth_write: bool,
    /// Whether to perform depth testing
    pub depth_test: bool,
    /// Face culling mode
    pub side: Side,
}

impl Default for MaterialSettings {
    fn default() -> Self {
        Self {
            alpha_mode: AlphaMode::Opaque,
            blend_state: None,
            alpha_to_coverage: false,
            depth_write: true,
            depth_test: true,
            side: Side::Front,
        }
    }
}

impl MaterialSettings {
    /// Whether this surface can populate the ordinary scene depth prepass.
    /// A color pass may use an Equal depth comparison only for such surfaces.
    #[must_use]
    pub fn writes_scene_depth(&self) -> bool {
        self.depth_test
            && self.depth_write
            && matches!(self.alpha_mode, AlphaMode::Opaque | AlphaMode::Mask)
    }

    /// Resolves the optional override without changing the render-queue policy.
    #[must_use]
    pub fn resolved_blend_state(&self) -> Option<wgpu::BlendState> {
        self.blend_state.or_else(|| {
            matches!(self.alpha_mode, AlphaMode::Blend | AlphaMode::BlendMask)
                .then_some(wgpu::BlendState::ALPHA_BLENDING)
        })
    }

    /// Generates shader macro definitions from settings.
    ///
    /// This is called internally by the rendering system to configure
    /// shader compilation based on material settings.
    pub fn generate_shader_defines(&self, defines: &mut ShaderDefines) {
        // Alpha Mode
        match self.alpha_mode {
            AlphaMode::Opaque => {
                defines.set("ALPHA_MODE", "OPAQUE");
            }
            AlphaMode::Mask => {
                defines.set("ALPHA_MODE", "MASK");
            }
            AlphaMode::Blend => {
                defines.set("ALPHA_MODE", "BLEND");
            }
            AlphaMode::BlendMask => {
                defines.set("ALPHA_MODE", "BLEND_MASK");
            }
        }
    }
}

/// Optional main-view policy, separate from the source-compatible settings
/// struct. Shadow views keep their own light-space depth comparison.
#[derive(PartialEq, Clone, Debug, Copy, Default)]
pub struct MaterialPipelineOverrides {
    /// Main color target write mask; None preserves all channels. This supports
    /// depth-only copies in a sorted transparent stream without a new shader.
    pub color_write_mask: Option<wgpu::ColorWrites>,
    /// Main color comparison when depth testing is enabled. Reverse-Z Greater
    /// and GreaterEqual can share the scene prepass when depth writes are on;
    /// non-writing sky surfaces never enter it. Other comparisons bypass it.
    pub depth_compare: Option<wgpu::CompareFunction>,
    /// Transparent sort key is view-space mesh-origin Z plus this bias,
    /// ascending (camera forward is negative Z). This affects ordering only,
    /// never clip-space depth. None keeps radial back-to-front ordering.
    /// Non-finite values are treated as unset.
    pub transparent_sort_bias: Option<f32>,
    /// Main-view raster depth bias. None preserves the unbiased pipeline.
    /// Non-finite float members are rejected as a whole; shadow views keep
    /// their own bias policy. This changes rasterization, not vertex positions.
    pub raster_depth_bias: Option<wgpu::DepthBiasState>,
}

impl MaterialPipelineOverrides {
    #[must_use]
    pub fn resolved_raster_depth_bias(&self) -> wgpu::DepthBiasState {
        self.raster_depth_bias
            .filter(|bias| bias.slope_scale.is_finite() && bias.clamp.is_finite())
            .unwrap_or_default()
    }
    #[must_use]
    pub fn main_depth_compare(
        &self,
        settings: &MaterialSettings,
        equal_prepass: bool,
    ) -> wgpu::CompareFunction {
        if !settings.depth_test {
            wgpu::CompareFunction::Always
        } else if equal_prepass && self.depth_compare == Some(wgpu::CompareFunction::Greater) {
            // The strict test already elected this fragment in the prepass.
            wgpu::CompareFunction::Equal
        } else if let Some(compare) = self.depth_compare {
            compare
        } else if equal_prepass {
            wgpu::CompareFunction::Equal
        } else {
            wgpu::CompareFunction::Greater
        }
    }

    #[must_use]
    pub fn writes_scene_depth(&self, settings: &MaterialSettings) -> bool {
        settings.writes_scene_depth()
            && matches!(
                self.depth_compare,
                None | Some(wgpu::CompareFunction::Greater | wgpu::CompareFunction::GreaterEqual)
            )
    }

    /// The compatible reverse-Z test used by both direct and GPU scene
    /// prepasses. This preserves custom fragment depth (e.g. a distant hull)
    /// in the declared scene-depth producer instead of a read-only color pass.
    #[must_use]
    pub fn prepass_depth_compare(&self) -> wgpu::CompareFunction {
        if self.depth_compare == Some(wgpu::CompareFunction::GreaterEqual) {
            wgpu::CompareFunction::GreaterEqual
        } else {
            wgpu::CompareFunction::Greater
        }
    }
}

/// Publication-safe guard for optional raster/order policy. Drop before any
/// other mutation or renderer capture of the same material.
pub struct PipelineOverridesGuard<'a> {
    guard: RwLockWriteGuard<'a, MaterialPipelineOverrides>,
    publication: MaterialPublicationWriteGuard<'a>,
    version: &'a AtomicU64,
    initial: MaterialPipelineOverrides,
}
impl<'a> PipelineOverridesGuard<'a> {
    #[doc(hidden)]
    pub fn new(
        publication: MaterialPublicationWriteGuard<'a>,
        guard: RwLockWriteGuard<'a, MaterialPipelineOverrides>,
        version: &'a AtomicU64,
    ) -> Self {
        let initial = *guard;
        Self {
            guard,
            publication,
            version,
            initial,
        }
    }
}
impl std::ops::Deref for PipelineOverridesGuard<'_> {
    type Target = MaterialPipelineOverrides;
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}
impl std::ops::DerefMut for PipelineOverridesGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}
impl Drop for PipelineOverridesGuard<'_> {
    fn drop(&mut self) {
        if *self.guard != self.initial {
            self.publication.publish_epoch(self.version);
        }
    }
}
/// RAII guard for material settings modifications.
///
/// Automatically increments the material version when settings change,
/// triggering pipeline cache invalidation.
pub struct SettingsGuard<'a> {
    guard: RwLockWriteGuard<'a, MaterialSettings>,
    publication: MaterialPublicationWriteGuard<'a>,
    version: &'a AtomicU64,
    initial_settings: MaterialSettings,
}

impl<'a> SettingsGuard<'a> {
    #[doc(hidden)]
    pub fn new(
        publication: MaterialPublicationWriteGuard<'a>,
        guard: RwLockWriteGuard<'a, MaterialSettings>,
        version: &'a AtomicU64,
    ) -> Self {
        // Save snapshot (MaterialSettings must implement Clone)
        let initial_settings = *guard;
        Self {
            guard,
            publication,
            version,
            initial_settings,
        }
    }
}

impl std::ops::Deref for SettingsGuard<'_> {
    type Target = MaterialSettings;
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl std::ops::DerefMut for SettingsGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl Drop for SettingsGuard<'_> {
    fn drop(&mut self) {
        if *self.guard != self.initial_settings {
            self.publication.publish_epoch(self.version);
        }
    }
}

// ============================================================================
// Core Material Enum (Material Data Enum)
// ============================================================================

/// Material data enum with hybrid dispatch strategy.
///
/// Uses "static dispatch + dynamic escape hatch" approach:
/// - Built-in materials (Unlit/Phong/Physical) use static dispatch for performance
/// - Custom variant allows user-defined materials via dynamic dispatch
///
/// # Built-in Materials
///
/// - [`UnlitMaterial`]: Unlit, flat-shaded material
/// - [`PhongMaterial`]: Classic Blinn-Phong shading
/// - [`PhysicalMaterial`]: PBR material with metallic-roughness workflow, clearcoat, transmission, etc.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum MaterialType {
    /// Unlit material (no lighting calculations)
    Unlit(UnlitMaterial),
    /// Classic Blinn-Phong shading model
    Phong(PhongMaterial),
    /// Advanced PBR material with additional features
    Physical(PhysicalMaterial),
    /// User-defined custom material
    Custom(Box<dyn RenderableMaterialTrait>),
}

impl MaterialTrait for MaterialType {
    fn as_any(&self) -> &dyn Any {
        match self {
            Self::Unlit(m) => m.as_any(),
            Self::Phong(m) => m.as_any(),
            Self::Physical(m) => m.as_any(),
            Self::Custom(m) => m.as_any(),
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        match self {
            Self::Unlit(m) => m.as_any_mut(),
            Self::Phong(m) => m.as_any_mut(),
            Self::Physical(m) => m.as_any_mut(),
            Self::Custom(m) => m.as_any_mut(),
        }
    }
}

impl RenderableMaterialTrait for MaterialType {
    fn supports_extracted_rendering(&self) -> bool {
        match self {
            Self::Custom(material) => material.supports_extracted_rendering(),
            Self::Unlit(_) | Self::Phong(_) | Self::Physical(_) => true,
        }
    }

    fn supports_forward_opaque_depth(&self) -> bool {
        match self {
            Self::Custom(material) => material.supports_forward_opaque_depth(),
            Self::Unlit(_) | Self::Phong(_) | Self::Physical(_) => true,
        }
    }
    fn is_opaque_far_background(&self) -> bool {
        matches!(self, Self::Custom(material) if material.is_opaque_far_background())
    }

    fn depth_shader_template(&self) -> Option<&'static str> {
        match self {
            Self::Unlit(m) => m.depth_shader_template(),
            Self::Phong(m) => m.depth_shader_template(),
            Self::Physical(m) => m.depth_shader_template(),
            Self::Custom(m) => m.depth_shader_template(),
        }
    }

    fn publication_gate(&self) -> &MaterialPublicationGate {
        match self {
            Self::Unlit(m) => m.publication_gate(),
            Self::Phong(m) => m.publication_gate(),
            Self::Physical(m) => m.publication_gate(),
            Self::Custom(m) => m.publication_gate(),
        }
    }

    fn shader_name(&self) -> &'static str {
        match self {
            Self::Unlit(m) => m.shader_name(),
            Self::Phong(m) => m.shader_name(),
            Self::Physical(m) => m.shader_name(),
            Self::Custom(m) => m.shader_name(),
        }
    }

    fn shader_template(&self) -> Option<&'static str> {
        match self {
            Self::Unlit(m) => m.shader_template(),
            Self::Phong(m) => m.shader_template(),
            Self::Physical(m) => m.shader_template(),
            Self::Custom(m) => m.shader_template(),
        }
    }

    fn shader_template_mode(&self) -> ShaderTemplateMode {
        match self {
            Self::Unlit(m) => m.shader_template_mode(),
            Self::Phong(m) => m.shader_template_mode(),
            Self::Physical(m) => m.shader_template_mode(),
            Self::Custom(m) => m.shader_template_mode(),
        }
    }

    fn version(&self) -> u64 {
        match self {
            Self::Unlit(m) => m.version(),
            Self::Phong(m) => m.version(),
            Self::Physical(m) => m.version(),
            Self::Custom(m) => m.version(),
        }
    }

    fn shader_defines(&self) -> ShaderDefines {
        match self {
            Self::Unlit(m) => m.shader_defines(),
            Self::Phong(m) => m.shader_defines(),
            Self::Physical(m) => m.shader_defines(),
            Self::Custom(m) => m.shader_defines(),
        }
    }

    fn settings(&self) -> MaterialSettings {
        match self {
            Self::Unlit(m) => m.settings(),
            Self::Phong(m) => m.settings(),
            Self::Physical(m) => m.settings(),
            Self::Custom(m) => m.settings(),
        }
    }

    fn pipeline_overrides(&self) -> MaterialPipelineOverrides {
        match self {
            Self::Unlit(m) => m.pipeline_overrides(),
            Self::Phong(m) => m.pipeline_overrides(),
            Self::Physical(m) => m.pipeline_overrides(),
            Self::Custom(m) => m.pipeline_overrides(),
        }
    }

    fn visit_textures(&self, visitor: &mut dyn FnMut(&TextureSource)) {
        match self {
            Self::Unlit(m) => m.visit_textures(visitor),
            Self::Phong(m) => m.visit_textures(visitor),
            Self::Physical(m) => m.visit_textures(visitor),
            Self::Custom(m) => m.visit_textures(visitor),
        }
    }

    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        match self {
            Self::Unlit(m) => m.define_bindings(builder),
            Self::Phong(m) => m.define_bindings(builder),
            Self::Physical(m) => m.define_bindings(builder),
            Self::Custom(m) => m.define_bindings(builder),
        }
    }

    fn uniform_buffer(&self) -> BufferRef {
        match self {
            Self::Unlit(m) => m.uniform_buffer(),
            Self::Phong(m) => m.uniform_buffer(),
            Self::Physical(m) => m.uniform_buffer(),
            Self::Custom(m) => m.uniform_buffer(),
        }
    }

    fn with_uniform_bytes(&self, visitor: &mut dyn FnMut(&[u8])) {
        match self {
            Self::Unlit(m) => m.with_uniform_bytes(visitor),
            Self::Phong(m) => m.with_uniform_bytes(visitor),
            Self::Physical(m) => m.with_uniform_bytes(visitor),
            Self::Custom(m) => m.with_uniform_bytes(visitor),
        }
    }

    fn canonical_binding_stamp(&self) -> Option<CanonicalMaterialBindingStamp> {
        match self {
            Self::Unlit(m) => m.canonical_binding_stamp(),
            Self::Phong(m) => m.canonical_binding_stamp(),
            Self::Physical(m) => m.canonical_binding_stamp(),
            Self::Custom(m) => m.canonical_binding_stamp(),
        }
    }

    fn share_material_binding_snapshot(&self) -> bool {
        matches!(self, Self::Custom(material) if material.share_material_binding_snapshot())
    }

    fn shared_storage_binding_snapshot(&self) -> Option<SharedStorageMaterialBindingSnapshot> {
        match self {
            Self::Custom(material) => material.shared_storage_binding_snapshot(),
            _ => None,
        }
    }

    fn shared_storage_sources(&self) -> Option<SharedStorageMaterialSources<'_>> {
        match self {
            Self::Custom(material) => material.shared_storage_sources(),
            _ => None,
        }
    }
}

impl MaterialType {
    /// Tries to downcast to a concrete type (for Custom materials)
    pub fn as_custom<T: MaterialTrait + 'static>(&self) -> Option<&T> {
        match self {
            Self::Custom(m) => m.as_any().downcast_ref::<T>(),
            _ => None,
        }
    }

    /// Tries to downcast to a mutable reference of concrete type (for Custom materials)
    pub fn as_custom_mut<T: MaterialTrait + 'static>(&mut self) -> Option<&mut T> {
        match self {
            Self::Custom(m) => m.as_any_mut().downcast_mut::<T>(),
            _ => None,
        }
    }
}

// ============================================================================
// Material Main Struct (Material Wrapper)
// ============================================================================

#[derive(Debug)]
pub struct Material {
    uuid: Uuid,
    pub name: Option<Cow<'static, str>>,
    pub data: MaterialType,
}

impl Material {
    /// Returns the unique identifier for this material.
    #[inline]
    #[must_use]
    pub fn uuid(&self) -> Uuid {
        self.uuid
    }

    pub fn new(data: MaterialType) -> Self {
        Self {
            uuid: Uuid::new_v4(),
            name: None,
            data,
        }
    }

    /// Creates a Material from a custom material
    pub fn new_custom<T: RenderableMaterialTrait + 'static>(custom_material: T) -> Self {
        Self::new(MaterialType::Custom(Box::new(custom_material)))
    }

    // Helper constructors
    #[must_use]
    pub fn new_unlit(color: Vec4) -> Self {
        Self::from(UnlitMaterial::new(color))
    }

    #[must_use]
    pub fn new_phong(color: Vec4) -> Self {
        Self::from(PhongMaterial::new(color))
    }

    #[must_use]
    pub fn new_physical(color: Vec4) -> Self {
        Self::from(PhysicalMaterial::new(color))
    }

    /// Exposes the rendering behavior interface
    #[inline]
    pub fn as_renderable(&self) -> &dyn RenderableMaterialTrait {
        &self.data
    }

    /// Returns this material's per-instance publication gate.
    #[inline]
    pub fn publication_gate(&self) -> &MaterialPublicationGate {
        self.data.publication_gate()
    }

    /// Attempts to enter a coherent render-read window without blocking.
    #[inline]
    pub fn try_read_publication(&self) -> Option<MaterialPublicationReadGuard<'_>> {
        self.publication_gate().try_read()
    }

    /// Gets a reference to the custom material
    pub fn as_custom<T: MaterialTrait + 'static>(&self) -> Option<&T> {
        self.data.as_custom::<T>()
    }

    /// Gets a mutable reference to the custom material
    pub fn as_custom_mut<T: MaterialTrait + 'static>(&mut self) -> Option<&mut T> {
        self.data.as_custom_mut::<T>()
    }

    // Type conversion helper methods
    pub fn as_unlit(&self) -> Option<&UnlitMaterial> {
        match &self.data {
            MaterialType::Unlit(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_unlit_mut(&mut self) -> Option<&mut UnlitMaterial> {
        match &mut self.data {
            MaterialType::Unlit(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_phong(&self) -> Option<&PhongMaterial> {
        match &self.data {
            MaterialType::Phong(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_phong_mut(&mut self) -> Option<&mut PhongMaterial> {
        match &mut self.data {
            MaterialType::Phong(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_physical(&self) -> Option<&PhysicalMaterial> {
        match &self.data {
            MaterialType::Physical(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_physical_mut(&mut self) -> Option<&mut PhysicalMaterial> {
        match &mut self.data {
            MaterialType::Physical(m) => Some(m),
            _ => None,
        }
    }

    pub fn uniforms(&self) -> &dyn Any {
        self.data.as_any()
    }

    pub fn as_any(&self) -> &dyn Any {
        self.data.as_any()
    }

    pub fn as_any_mut(&mut self) -> &mut dyn Any {
        self.data.as_any_mut()
    }

    // Proxy methods
    #[inline]
    pub fn shader_name(&self) -> &'static str {
        self.data.shader_name()
    }

    #[inline]
    pub fn shader_defines(&self) -> ShaderDefines {
        self.data.shader_defines()
    }

    #[inline]
    pub fn settings(&self) -> MaterialSettings {
        self.data.settings()
    }

    #[inline]
    pub fn pipeline_overrides(&self) -> MaterialPipelineOverrides {
        self.data.pipeline_overrides()
    }

    // Convenience accessors
    #[inline]
    pub fn alpha_mode(&self) -> AlphaMode {
        self.settings().alpha_mode
    }

    #[inline]
    pub fn alpha_to_coverage(&self) -> bool {
        self.settings().alpha_to_coverage
    }

    #[inline]
    pub fn is_transparent(&self) -> bool {
        matches!(
            self.settings().alpha_mode,
            AlphaMode::Blend | AlphaMode::BlendMask
        )
    }

    #[inline]
    pub fn depth_write(&self) -> bool {
        self.settings().depth_write
    }

    #[inline]
    pub fn depth_test(&self) -> bool {
        self.settings().depth_test
    }

    #[inline]
    pub fn side(&self) -> Side {
        self.settings().side
    }

    /// Defines GPU resource bindings (delegates to internal data)
    #[inline]
    pub fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        self.data.define_bindings(builder);
    }

    #[inline]
    pub fn auto_sync_texture_to_uniforms(&self) -> bool {
        match &self.data {
            MaterialType::Unlit(m) => m.auto_sync_texture_to_uniforms(),
            MaterialType::Phong(m) => m.auto_sync_texture_to_uniforms(),
            MaterialType::Physical(m) => m.auto_sync_texture_to_uniforms(),
            MaterialType::Custom(_) => false,
        }
    }

    #[inline]
    pub fn visit_textures(&self, visitor: &mut dyn FnMut(&TextureSource)) {
        self.data.visit_textures(visitor);
    }

    #[inline]
    pub fn uniform_buffer(&self) -> BufferRef {
        self.data.uniform_buffer()
    }

    #[inline]
    pub fn with_uniform_bytes(&self, f: &mut dyn FnMut(&[u8])) {
        self.data.with_uniform_bytes(f);
    }

    #[inline]
    pub fn use_transmission(&self) -> bool {
        match &self.data {
            MaterialType::Physical(m) => m.has_feature(PhysicalFeatures::TRANSMISSION),
            _ => false,
        }
    }
}

// ============================================================================
// Syntax Sugar: Allows direct conversion from concrete material to generic Material
// ============================================================================

impl From<UnlitMaterial> for Material {
    fn from(data: UnlitMaterial) -> Self {
        Material::new(MaterialType::Unlit(data))
    }
}

impl From<PhongMaterial> for Material {
    fn from(data: PhongMaterial) -> Self {
        Material::new(MaterialType::Phong(data))
    }
}

impl From<PhysicalMaterial> for Material {
    fn from(data: PhysicalMaterial) -> Self {
        Material::new(MaterialType::Physical(data))
    }
}

impl Deref for Material {
    type Target = MaterialType;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}
