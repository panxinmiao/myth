use std::marker::PhantomData;
use std::num::NonZeroU64;

use crate::core::gpu::Tracked;

use super::asset_texture::AssetTextureImportId;
use super::persistent::PersistentTextureId;
use super::persistent_buffer::PersistentBufferId;
use super::scene_buffer::SceneBufferImportId;

mod private {
    pub trait Sealed {}
}

/// Marker implemented only by RDG's built-in logical resource classes.
///
/// Sealing this trait prevents downstream code from manufacturing a typed ID
/// whose class the graph cannot validate.
pub trait GraphResourceType: private::Sealed + 'static + Send + Sync + Copy + Clone {
    const CLASS: ResourceClass;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Texture;

impl private::Sealed for Texture {}

impl GraphResourceType for Texture {
    const CLASS: ResourceClass = ResourceClass::Texture;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer;

impl private::Sealed for Buffer {}

impl GraphResourceType for Buffer {
    const CLASS: ResourceClass = ResourceClass::Buffer;
}

/// Process-unique identity of one logical graph construction attempt.
///
/// The packed resource ID reserves 44 bits for this value. Exhaustion is a
/// terminal invariant failure rather than an opportunity to recycle stale
/// identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GraphAttemptId(NonZeroU64);

impl GraphAttemptId {
    pub(crate) const MAX: u64 = (1_u64 << ErasedResourceNodeId::ATTEMPT_BITS) - 1;

    #[inline]
    #[must_use]
    pub(crate) const fn new(raw: u64) -> Self {
        assert!(
            raw > 0 && raw <= Self::MAX,
            "RDG graph-attempt ID is out of range"
        );
        let Some(raw) = NonZeroU64::new(raw) else {
            unreachable!()
        };
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn get(self) -> u64 {
        self.0.get()
    }
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ErasedResourceNodeId(NonZeroU64);

impl ErasedResourceNodeId {
    pub(crate) const INDEX_BITS: u32 = 20;
    pub(crate) const ATTEMPT_BITS: u32 = 64 - Self::INDEX_BITS;
    const INDEX_MASK: u64 = (1_u64 << Self::INDEX_BITS) - 1;
    /// Largest zero-based resource index representable after reserving zero
    /// in the packed index field for the `NonZeroU64` niche.
    pub(crate) const MAX_INDEX: u32 = (Self::INDEX_MASK - 1) as u32;

    #[inline]
    #[must_use]
    pub(crate) const fn from_parts(attempt: GraphAttemptId, index: u32) -> Self {
        assert!(
            index <= Self::MAX_INDEX,
            "RDG resource-node index space exhausted"
        );
        let packed = (attempt.get() << Self::INDEX_BITS) | (index as u64 + 1);
        let Some(packed) = NonZeroU64::new(packed) else {
            unreachable!()
        };
        Self(packed)
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        ((self.0.get() & Self::INDEX_MASK) - 1) as u32
    }

    #[inline]
    #[must_use]
    pub(crate) const fn attempt(self) -> GraphAttemptId {
        GraphAttemptId::new(self.0.get() >> Self::INDEX_BITS)
    }
}

/// Typed logical handle owned by exactly one graph-construction attempt.
///
/// The packed identity deliberately excludes SSA metadata: aliases receive a
/// distinct node index, while their semantic generation lives on the
/// corresponding [`ResourceRecord`]. Keeping the handle to one non-zero word
/// also preserves the null niche for `Option<ResourceNodeId<_>>`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceNodeId<T: GraphResourceType> {
    raw: ErasedResourceNodeId,
    _marker: PhantomData<fn() -> T>,
}

impl<T: GraphResourceType> ResourceNodeId<T> {
    #[inline]
    #[must_use]
    pub(crate) const fn from_erased(raw: ErasedResourceNodeId) -> Self {
        Self {
            raw,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub const fn erase(self) -> ErasedResourceNodeId {
        self.raw
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.raw.index()
    }

    /// Test-only fabrication for isolated ID-store tests. Runtime graph code
    /// cannot construct an ID without the current attempt token.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn for_test(index: u32, attempt_discriminator: u32) -> Self {
        Self::from_erased(ErasedResourceNodeId::from_parts(
            GraphAttemptId::new(attempt_discriminator as u64 + 1),
            index,
        ))
    }
}

impl<T: GraphResourceType> From<ResourceNodeId<T>> for ErasedResourceNodeId {
    #[inline]
    fn from(value: ResourceNodeId<T>) -> Self {
        value.erase()
    }
}

impl<T: GraphResourceType> PartialEq<ResourceNodeId<T>> for ErasedResourceNodeId {
    #[inline]
    fn eq(&self, other: &ResourceNodeId<T>) -> bool {
        *self == (*other).erase()
    }
}

impl<T: GraphResourceType> PartialEq<ErasedResourceNodeId> for ResourceNodeId<T> {
    #[inline]
    fn eq(&self, other: &ErasedResourceNodeId) -> bool {
        (*self).erase() == *other
    }
}

pub type TextureNodeId = ResourceNodeId<Texture>;
pub type BufferNodeId = ResourceNodeId<Buffer>;

/// Describes the initial load behaviour for an RDG color attachment.
///
/// Unlike the raw `Option<wgpu::Color>` convention, this enum makes the
/// caller's **intent** explicit and enables compile-time and runtime
/// validation by the render graph framework.
///
/// # Variants
///
/// | Variant    | GPU Effect                | When to Use |
/// |------------|---------------------------|-------------|
/// | `Clear(c)` | `LoadOp::Clear(c)`       | Passes that need a known background colour. |
/// | `Load`     | `LoadOp::Load`            | Imported backing or an explicit SSA alias with defined contents. |
/// | `DontCare` | `LoadOp::DontCare`        | Full-screen replace shaders that overwrite every pixel. |
///
/// `DontCare` explicitly permits the backend to discard prior contents and
/// avoids an unnecessary attachment read when every pixel will be replaced.
#[derive(Debug, Clone, Copy)]
pub enum RenderTargetOps {
    /// Clear the attachment to a specific colour (maps to `LoadOp::Clear`).
    Clear(wgpu::Color),
    /// Preserve existing content (maps to `LoadOp::Load`).
    ///
    /// Only legal when the backing's contents are already defined, such as an
    /// imported external/persistent resource or an SSA alias produced by
    /// `mutate_texture`. The RDG panics if this is used on a freshly created
    /// transient resource that has never been written.
    Load,
    /// Fully initialize every pixel and channel before any read or blend.
    /// A fullscreen overwrite should use `ColorTargetState::blend = None`.
    ///
    /// Maps to `LoadOp::DontCare` to avoid TBDR read-back overhead
    /// while conveying the semantic that initial content does not matter.
    DontCare,
}

impl RenderTargetOps {
    /// Convert to the corresponding `wgpu::LoadOp`.
    #[inline]
    #[must_use]
    pub fn to_wgpu_load_op(self) -> wgpu::LoadOp<wgpu::Color> {
        match self {
            Self::Clear(c) => wgpu::LoadOp::Clear(c),
            Self::Load => wgpu::LoadOp::Load,
            Self::DontCare => {
                // SAFETY: `RenderTargetOps::DontCare` is an explicit caller opt-in
                // for attachments whose prior contents are irrelevant.
                wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() })
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    pub size: wgpu::Extent3d,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: wgpu::TextureDimension,
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
}

impl TextureDesc {
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        depth_or_array_layers: u32,
        mip_level_count: u32,
        sample_count: u32,
        dimension: wgpu::TextureDimension,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        Self {
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers,
            },
            mip_level_count,
            sample_count,
            dimension,
            format,
            usage,
        }
    }

    #[must_use]
    pub fn new_2d(
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        Self {
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferDesc {
    /// Addressable bytes in the logical RDG resource.
    ///
    /// A pooled physical allocation may be larger due to power-of-two sizing;
    /// that padding never extends bindings, slices, or prepare uploads.
    pub logical_size: u64,
    /// Capabilities declared by the logical RDG resource.
    ///
    /// A reused physical allocation may contain additional usage bits. Those
    /// bits are allocator compatibility metadata, not permissions granted to
    /// this logical resource.
    pub usage: wgpu::BufferUsages,
}

impl BufferDesc {
    pub const MIN_ALLOCATION_SIZE: u64 = 256;

    #[inline]
    #[must_use]
    pub const fn new(logical_size: u64, usage: wgpu::BufferUsages) -> Self {
        Self {
            logical_size,
            usage,
        }
    }

    #[inline]
    #[must_use]
    pub fn physical_allocation_size(&self) -> u64 {
        self.logical_size
            .max(1)
            .next_power_of_two()
            .max(Self::MIN_ALLOCATION_SIZE)
    }

    #[inline]
    #[must_use]
    pub fn logical_binding_size(&self) -> Option<wgpu::BufferSize> {
        wgpu::BufferSize::new(self.logical_size)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceClass {
    Texture,
    Buffer,
}

// External-resource ownership decision:
// Keep eager and late external backings non-owning while the built-in frame
// path has only a few imports and the pointer representation remains the
// measured minimum-overhead option. A GraphStorage-owned, typed dense-ID
// owner store has been evaluated but is deliberately deferred. Reconsider it
// if external-import cardinality grows, this explicit lifetime boundary causes
// maintenance defects, or an import/resolve/drop benchmark demonstrates that
// handle ownership and indexed resolution fit the frame CPU budget.
#[derive(Debug, Clone, Copy)]
pub enum TextureBacking {
    Transient,
    /// External output whose physical view is deliberately attached only
    /// after topology compilation has completed.
    ///
    /// This lets a windowed frame build and DPE-compile its logical graph
    /// before waiting for the next swap-chain image.  The placeholder must be
    /// bound before transient materialization or any prepare/execute resolver
    /// is allowed to observe it.
    UnboundExternal,
    /// Non-owning frame-lifetime pointer installed by external import/binding.
    ///
    /// Normal graph users should create this backing through
    /// `RenderGraph::import_external_texture`, not construct or dereference the
    /// pointer directly. It must remain valid until the graph and every
    /// prepare/execute resolver that can observe it have been dropped.
    External(*const Tracked<wgpu::TextureView>),
    Persistent(PersistentTextureId),
    /// Frame-scoped logical import of one exact asset-texture snapshot.
    ///
    /// The physical view is filled into GraphStorage by the post-DPE lazy
    /// materialization barrier when the compiled root has a use. This root is
    /// read-only and never seeds DPE liveness like an external output.
    Asset(AssetTextureImportId),
}

#[derive(Debug, Clone, Copy)]
pub enum BufferBacking {
    Transient,
    /// Non-owning frame-lifetime pointer installed by an external import.
    ///
    /// Normal graph users should create this backing through
    /// `RenderGraph::import_external_buffer`, not construct or dereference the
    /// pointer directly. It must remain valid until the graph and every
    /// prepare/execute resolver that can observe it have been dropped.
    External(*const Tracked<wgpu::Buffer>),
    /// Cross-frame logical backing owned by the RDG persistent-buffer
    /// registry. The physical buffer is materialized only after DPE leaves a
    /// consumer or producer alive.
    Persistent(PersistentBufferId),
    /// Frame-scoped logical import of one exact scene-buffer stamp.
    ///
    /// Its physical handle is filled into GraphStorage only when DPE leaves a
    /// consumer alive. Like Asset Texture roots, this is read-only and never
    /// seeds liveness by itself.
    Scene(SceneBufferImportId),
}

#[derive(Debug, Clone, Copy)]
pub enum ResourceKind {
    Texture {
        desc: TextureDesc,
        backing: TextureBacking,
    },
    Buffer {
        desc: BufferDesc,
        backing: BufferBacking,
    },
}

impl ResourceKind {
    #[inline]
    #[must_use]
    pub const fn texture(desc: TextureDesc) -> Self {
        Self::Texture {
            desc,
            backing: TextureBacking::Transient,
        }
    }

    #[inline]
    #[must_use]
    /// Constructs the internal non-owning representation of an external view.
    ///
    /// Prefer `RenderGraph::import_external_texture`, whose frame lifetime
    /// guarantees that `external_view_ptr` stays valid. This value must not be
    /// resolved after the pointed-to `Tracked` view is dropped.
    pub const fn external_texture(
        desc: TextureDesc,
        external_view_ptr: *const Tracked<wgpu::TextureView>,
    ) -> Self {
        Self::Texture {
            desc,
            backing: TextureBacking::External(external_view_ptr),
        }
    }

    #[inline]
    #[must_use]
    pub const fn unbound_external_texture(desc: TextureDesc) -> Self {
        Self::Texture {
            desc,
            backing: TextureBacking::UnboundExternal,
        }
    }

    #[inline]
    /// Attaches a non-owning physical view to a late external placeholder.
    ///
    /// # Safety
    ///
    /// `external_view` must remain alive until every graph resolver that can
    /// observe this backing has been dropped. The owning graph is responsible
    /// for making that lifetime boundary explicit.
    pub(crate) unsafe fn bind_external_texture(
        &mut self,
        external_view: &Tracked<wgpu::TextureView>,
    ) {
        match self {
            Self::Texture { backing, .. } => {
                assert!(
                    matches!(backing, TextureBacking::UnboundExternal),
                    "only an unbound external texture placeholder can be late-bound"
                );
                *backing = TextureBacking::External(std::ptr::from_ref(external_view));
            }
            Self::Buffer { .. } => panic!("cannot bind a texture view to a buffer resource"),
        }
    }

    #[inline]
    #[must_use]
    pub const fn persistent_texture(desc: TextureDesc, id: PersistentTextureId) -> Self {
        Self::Texture {
            desc,
            backing: TextureBacking::Persistent(id),
        }
    }

    #[inline]
    #[must_use]
    pub const fn asset_texture(desc: TextureDesc, id: AssetTextureImportId) -> Self {
        Self::Texture {
            desc,
            backing: TextureBacking::Asset(id),
        }
    }

    #[inline]
    #[must_use]
    pub const fn buffer(desc: BufferDesc) -> Self {
        Self::Buffer {
            desc,
            backing: BufferBacking::Transient,
        }
    }

    #[inline]
    #[must_use]
    /// Constructs the internal non-owning representation of an external buffer.
    ///
    /// Prefer `RenderGraph::import_external_buffer`, whose frame lifetime
    /// guarantees that `external_buffer_ptr` stays valid. This value must not
    /// be resolved after the pointed-to `Tracked` buffer is dropped.
    pub const fn external_buffer(
        desc: BufferDesc,
        external_buffer_ptr: *const Tracked<wgpu::Buffer>,
    ) -> Self {
        Self::Buffer {
            desc,
            backing: BufferBacking::External(external_buffer_ptr),
        }
    }

    #[inline]
    #[must_use]
    pub const fn persistent_buffer(desc: BufferDesc, id: PersistentBufferId) -> Self {
        Self::Buffer {
            desc,
            backing: BufferBacking::Persistent(id),
        }
    }

    #[inline]
    #[must_use]
    pub const fn scene_buffer(desc: BufferDesc, id: SceneBufferImportId) -> Self {
        Self::Buffer {
            desc,
            backing: BufferBacking::Scene(id),
        }
    }

    #[inline]
    #[must_use]
    pub const fn class(&self) -> ResourceClass {
        match self {
            Self::Texture { .. } => ResourceClass::Texture,
            Self::Buffer { .. } => ResourceClass::Buffer,
        }
    }

    /// Whether this resource enters the graph with physical contents supplied
    /// outside graph-pass execution.
    ///
    /// `ResourceRecord::is_external` is intentionally not used for this
    /// decision: transient output roots carry that flag as DPE metadata, but
    /// they still have no physical input contents until a pass writes them.
    #[inline]
    #[must_use]
    pub(crate) const fn has_imported_input_contents(&self) -> bool {
        matches!(
            self,
            Self::Texture {
                backing: TextureBacking::External(_)
                    | TextureBacking::UnboundExternal
                    | TextureBacking::Persistent(_)
                    | TextureBacking::Asset(_),
                ..
            } | Self::Buffer {
                backing: BufferBacking::External(_)
                    | BufferBacking::Persistent(_)
                    | BufferBacking::Scene(_),
                ..
            }
        )
    }

    #[inline]
    #[must_use]
    pub const fn without_external_binding(self) -> Self {
        match self {
            Self::Texture { desc, .. } => Self::texture(desc),
            Self::Buffer { desc, .. } => Self::buffer(desc),
        }
    }

    #[inline]
    #[must_use]
    pub const fn texture_desc(&self) -> Option<TextureDesc> {
        match self {
            Self::Texture { desc, .. } => Some(*desc),
            Self::Buffer { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn buffer_desc(&self) -> Option<BufferDesc> {
        match self {
            Self::Texture { .. } => None,
            Self::Buffer { desc, .. } => Some(*desc),
        }
    }

    #[inline]
    #[must_use]
    pub const fn external_texture_ptr(&self) -> Option<*const Tracked<wgpu::TextureView>> {
        match self {
            Self::Texture {
                backing: TextureBacking::External(ptr),
                ..
            } => Some(*ptr),
            Self::Texture { .. } | Self::Buffer { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_unbound_external_texture(&self) -> bool {
        matches!(
            self,
            Self::Texture {
                backing: TextureBacking::UnboundExternal,
                ..
            }
        )
    }

    #[inline]
    #[must_use]
    pub const fn persistent_texture_id(&self) -> Option<PersistentTextureId> {
        match self {
            Self::Texture {
                backing: TextureBacking::Persistent(id),
                ..
            } => Some(*id),
            Self::Texture { .. } | Self::Buffer { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn asset_texture_import_id(&self) -> Option<AssetTextureImportId> {
        match self {
            Self::Texture {
                backing: TextureBacking::Asset(id),
                ..
            } => Some(*id),
            Self::Texture { .. } | Self::Buffer { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn external_buffer_ptr(&self) -> Option<*const Tracked<wgpu::Buffer>> {
        match self {
            Self::Buffer {
                backing: BufferBacking::External(ptr),
                ..
            } => Some(*ptr),
            Self::Texture { .. } | Self::Buffer { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn persistent_buffer_id(&self) -> Option<PersistentBufferId> {
        match self {
            Self::Buffer {
                backing: BufferBacking::Persistent(id),
                ..
            } => Some(*id),
            Self::Texture { .. } | Self::Buffer { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn scene_buffer_import_id(&self) -> Option<SceneBufferImportId> {
        match self {
            Self::Buffer {
                backing: BufferBacking::Scene(id),
                ..
            } => Some(*id),
            Self::Texture { .. } | Self::Buffer { .. } => None,
        }
    }
}

pub struct ResourceRecord {
    pub name: &'static str,
    /// Logical external/terminal metadata, not proof of imported GPU backing.
    ///
    /// Imported resources set this bit, but transient terminal outputs and
    /// their derived aliases may set it as well. Follow `alias_of` and inspect
    /// the canonical root's `kind`/backing when physical input ownership
    /// matters. Whether a logical version has defined prior contents also
    /// depends on its SSA operation and producer, never on this bit alone.
    pub is_external: bool,

    /// Whether writing this logical terminal root seeds DPE liveness.
    ///
    /// Persistent history backing and derived aliases may carry
    /// `is_external` while intentionally leaving this bit false.
    pub is_output_root: bool,

    /// Whether this alias starts with the immediately preceding logical
    /// version's contents.
    ///
    /// `mutate` sets this bit because the producing pass declares a read of
    /// the predecessor. `replace` leaves it clear: the versions still share
    /// physical memory, but the new logical version must not load whatever
    /// happened to be stored there. Roots also leave it clear; their
    /// attachment-specific first-use policy remains separate.
    pub(crate) preserves_predecessor_contents: bool,

    // 在严格 SSA 下，一个资源最多只能有一个生产者
    pub producer: Option<usize>,
    /// Number of logical read edges that currently target this resource.
    ///
    /// Consumer identities are derived from GraphStorage's canonical flat
    /// pass-read table. Keeping only the count avoids a per-resource heap spill
    /// when one resource fans out to many passes. Repeated reads by the same
    /// pass intentionally count as distinct edges.
    pub(crate) consumer_edge_count: usize,

    pub first_use: usize,
    pub last_use: usize,
    pub physical_index: Option<usize>,

    /// Logical SSA generation. Node identity deliberately excludes this
    /// semantic metadata so the hot handle remains one packed machine word.
    pub(crate) ssa_version: u32,

    pub kind: ResourceKind,

    /// If this resource is a versioned alias produced by a mutate/replace
    /// operation, points to the root (non-alias) resource. Aliased resources
    /// share the same physical GPU memory as their root ancestor, enabling
    /// in-place relay rendering (e.g. Opaque → Skybox → Transparent) without
    /// ambiguous read-write edges.
    pub alias_of: Option<ErasedResourceNodeId>,
}

impl ResourceRecord {
    #[inline]
    #[must_use]
    pub const fn ssa_version(&self) -> u32 {
        self.ssa_version
    }

    /// Number of logical read edges that currently target this resource.
    ///
    /// This is an edge count, not a unique-pass count: repeated reads declared
    /// by one pass are represented independently in the canonical topology.
    #[inline]
    #[must_use]
    pub const fn consumer_edge_count(&self) -> usize {
        self.consumer_edge_count
    }

    /// Whether this logical version can be read without a graph pass that
    /// produces it.
    ///
    /// Only genuine external/lazy/persistent roots enter the graph with
    /// pre-existing physical contents. A transient output may carry
    /// `is_external` for DPE, and a derived alias may inherit that flag, but
    /// neither case supplies input contents for that logical version.
    #[inline]
    #[must_use]
    pub(crate) const fn is_producer_free_input_root(&self) -> bool {
        self.alias_of.is_none() && self.kind.has_imported_input_contents()
    }

    #[inline]
    pub(crate) fn add_consumer_edge(&mut self) {
        self.consumer_edge_count = self
            .consumer_edge_count
            .checked_add(1)
            .expect("RDG resource consumer-edge count overflowed");
    }

    #[inline]
    pub(crate) fn remove_consumer_edge(&mut self) {
        self.consumer_edge_count = self
            .consumer_edge_count
            .checked_sub(1)
            .expect("RDG resource consumer-edge count underflowed");
    }

    #[inline]
    #[must_use]
    pub const fn class(&self) -> ResourceClass {
        self.kind.class()
    }

    #[inline]
    #[must_use]
    pub fn texture_desc(&self) -> TextureDesc {
        match self.kind {
            ResourceKind::Texture { desc, .. } => desc,
            ResourceKind::Buffer { .. } => {
                panic!("Resource '{}' is not a texture", self.name)
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn buffer_desc(&self) -> BufferDesc {
        match self.kind {
            ResourceKind::Buffer { desc, .. } => desc,
            ResourceKind::Texture { .. } => {
                panic!("Resource '{}' is not a buffer", self.name)
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn external_texture_ptr(&self) -> Option<*const Tracked<wgpu::TextureView>> {
        self.kind.external_texture_ptr()
    }

    #[inline]
    #[must_use]
    pub const fn is_unbound_external_texture(&self) -> bool {
        self.kind.is_unbound_external_texture()
    }

    #[inline]
    #[must_use]
    pub const fn persistent_texture_id(&self) -> Option<PersistentTextureId> {
        self.kind.persistent_texture_id()
    }

    #[inline]
    #[must_use]
    pub const fn asset_texture_import_id(&self) -> Option<AssetTextureImportId> {
        self.kind.asset_texture_import_id()
    }

    #[inline]
    #[must_use]
    pub const fn external_buffer_ptr(&self) -> Option<*const Tracked<wgpu::Buffer>> {
        self.kind.external_buffer_ptr()
    }

    #[inline]
    #[must_use]
    pub const fn persistent_buffer_id(&self) -> Option<PersistentBufferId> {
        self.kind.persistent_buffer_id()
    }

    #[inline]
    #[must_use]
    pub const fn scene_buffer_import_id(&self) -> Option<SceneBufferImportId> {
        self.kind.scene_buffer_import_id()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_resource_node_id_enforces_attempt_and_index_limits() {
        let attempt = GraphAttemptId::new(GraphAttemptId::MAX);
        let id = ErasedResourceNodeId::from_parts(attempt, ErasedResourceNodeId::MAX_INDEX);
        assert_eq!(id.attempt(), attempt);
        assert_eq!(id.index(), ErasedResourceNodeId::MAX_INDEX);

        assert!(
            std::panic::catch_unwind(|| {
                let _ =
                    ErasedResourceNodeId::from_parts(attempt, ErasedResourceNodeId::MAX_INDEX + 1);
            })
            .is_err(),
            "the 20-bit index field must fail fast instead of wrapping"
        );
    }

    #[test]
    fn test_buffer_desc_rounds_to_power_of_two() {
        let desc = BufferDesc::new(4097, wgpu::BufferUsages::STORAGE);
        assert_eq!(desc.physical_allocation_size(), 8192);

        let tiny = BufferDesc::new(1, wgpu::BufferUsages::COPY_DST);
        assert_eq!(
            tiny.physical_allocation_size(),
            BufferDesc::MIN_ALLOCATION_SIZE
        );
    }

    #[test]
    fn test_buffer_desc_binding_size_tracks_logical_size() {
        let desc = BufferDesc::new(1024, wgpu::BufferUsages::UNIFORM);
        assert_eq!(
            desc.logical_binding_size().map(wgpu::BufferSize::get),
            Some(1024)
        );

        let empty = BufferDesc::new(0, wgpu::BufferUsages::STORAGE);
        assert!(empty.logical_binding_size().is_none());
    }
}
